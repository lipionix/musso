"""Local web UI (``musso-ui``): upload a track, pick a reference fragment,
generate the ambient loop on that fragment, listen to the result.

Stdlib-only by design (no new runtime dependency): a
:class:`http.server.ThreadingHTTPServer` bound to loopback serves one
embedded page. The browser never receives the original upload — playback
uses a preview WAV rendered from the decoded PCM, so any ffmpeg-decodable
format works. Generation runs staged on a custom segment
(:func:`musso.single.prepare_track` with ``segment=``) in one worker
thread; progress lines stream back through a polling endpoint. Uploads,
previews and results live in a per-run temporary directory.
"""

import argparse
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import traceback
import uuid
import wave
import webbrowser
from collections.abc import Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

from musso.analysis import WHOLE_FILE_MAX_S
from musso.constants import SAMPLE_RATE
from musso.decode import DecodeError, decode_once
from musso.plan import AUDIO_EXTENSIONS
from musso.single import USER_SEGMENT_MIN_S, prepare_track, run_single_track

__all__ = ["create_server", "main"]

MAX_UPLOAD_BYTES = 256 * 1024 * 1024
_MAX_JSON_BYTES = 64 * 1024
_PEAK_LIMIT = 2000
_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
_DOWNLOAD_NAME_RE = re.compile(r"[^A-Za-z0-9._-]")


@dataclass(frozen=True)
class _Track:
    track_id: str
    path: Path
    preview_path: Path
    duration_s: float
    display_name: str
    pcm_hash: str


@dataclass
class _Job:
    job_id: str
    track_id: str
    start_s: float
    end_s: float
    result_path: Path
    status: str = "running"
    error: str | None = None
    _lines: list[str] = field(init=False, repr=False)
    _lock: threading.Lock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._lines = []
        self._lock = threading.Lock()

    def append_line(self, line: str) -> None:
        with self._lock:
            self._lines.append(line)

    def lines_snapshot(self) -> list[str]:
        with self._lock:
            return [*self._lines]


class _LineWriter(io.StringIO):
    """TextIO sink splitting writes into whole lines on a job."""

    def __init__(self, job: _Job) -> None:
        super().__init__()
        self._job = job
        self._buffer = ""

    def write(self, s: str) -> int:
        self._buffer += s
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._job.append_line(line)
        return len(s)

    def flush(self) -> None:
        if self._buffer:
            self._job.append_line(self._buffer)
            self._buffer = ""


def _downsample_peaks(peaks: np.ndarray, limit: int = _PEAK_LIMIT) -> list[list[float]]:
    """Envelope-preserving downsample (min of mins / max of maxes) for the canvas."""
    arr = np.asarray(peaks, dtype=np.float64)
    if arr.size == 0:
        return []
    count = cast(int, arr.shape[0])
    if count <= limit:
        return [[round(float(row[0]), 3), round(float(row[1]), 3)] for row in arr]
    group = int(math.ceil(count / limit))
    out: list[list[float]] = []
    for start in range(0, count, group):
        chunk = arr[start : start + group]
        out.append([round(float(chunk[:, 0].min()), 3), round(float(chunk[:, 1].max()), 3)])
    return out


def _transcode_preview_wav(source: Path, path: Path) -> bool:
    """Stereo 44.1 kHz WAV preview via ffmpeg (source fidelity for audition).

    The decoded analysis PCM is mono 22050 Hz — fine for analysis, muffled
    and imageless for listening. ``False`` on any ffmpeg failure so the
    caller falls back to the PCM-derived preview.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(path),
    ]
    try:
        proc = subprocess.run(argv, capture_output=True, check=False, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and path.is_file()


def _write_preview_wav_from_pcm(path: Path, pcm: np.ndarray) -> None:
    """Mono int16 WAV preview from decoded float PCM (uniformly seekable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ints = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(ints.tobytes())


def _parse_range(value: str, size: int) -> tuple[int, int] | None:
    """Single-range ``Range`` parse; ``None`` means answer 416."""
    match = _RANGE_RE.fullmatch(value.strip())
    if match is None or size <= 0:
        return None
    first, last = match.group(1), match.group(2)
    if first == "" and last == "":
        return None
    if first == "":
        suffix = int(last)
        if suffix <= 0:
            return None
        return max(0, size - suffix), size - 1
    start = int(first)
    end = int(last) if last else size - 1
    if start >= size or end < start:
        return None
    return start, min(end, size - 1)


def _validate_ui_segment(start: float, end: float, duration: float) -> tuple[float, float]:
    """Mirror of the backend envelope; returns clamped bounds or raises ValueError."""
    if start < -1e-6 or end > duration + 1e-6 or end <= start:
        raise ValueError(f"invalid segment {start:.2f}-{end:.2f}s for a {duration:.2f}s track")
    start = min(max(start, 0.0), duration)
    end = min(max(end, 0.0), duration)
    min_len = min(USER_SEGMENT_MIN_S, duration)
    max_len = min(WHOLE_FILE_MAX_S, duration)
    if end - start < min_len - 1e-9 or end - start > max_len + 1e-9:
        raise ValueError(
            f"invalid segment {start:.2f}-{end:.2f}s: length must be "
            f"{min_len:.1f}-{max_len:.1f}s for a {duration:.2f}s track"
        )
    return start, end


def _run_job(server: "_UIServer", job: _Job, track: _Track) -> None:
    writer = _LineWriter(job)
    try:
        prepared = prepare_track(
            track.path,
            report=writer,
            progress=job.append_line,
            segment=(job.start_s, job.end_s),
        )
        run_single_track(track.path, job.result_path, force=True, report=writer, prepared=prepared)
        writer.flush()
        job.status = "done"
        with server.lock:
            server.results[(track.pcm_hash, round(job.start_s, 6), round(job.end_s, 6))] = (
                job.result_path
            )
    except Exception as exc:
        traceback.print_exc()
        writer.flush()
        job.error = str(exc) or exc.__class__.__name__
        job.status = "error"
    finally:
        writer.flush()
        server.job_lock.release()


class _UIServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: object, client_address: object) -> None:
        # Browsers abort in-flight requests on seek; that is not an error.
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)  # type: ignore[arg-type]

    def __init__(self, server_address: tuple[str, int], work_dir: Path) -> None:
        self.work_dir = work_dir
        self.track_dir = work_dir / "tracks"
        self.jobs_dir = work_dir / "jobs"
        self.track_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.tracks: dict[str, _Track] = {}
        self.jobs: dict[str, _Job] = {}
        self.results: dict[tuple[str, float, float], Path] = {}
        self.lock = threading.Lock()
        self.job_lock: threading.Lock = threading.Lock()
        super().__init__(server_address, _Handler)


def create_server(server_address: tuple[str, int], *, work_dir: Path) -> _UIServer:
    """Build the UI server on ``server_address`` (loopback in practice)."""
    return _UIServer(server_address, work_dir)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def _ui(self) -> _UIServer:
        return cast(_UIServer, self.server)

    # -- plumbing ---------------------------------------------------------
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip()
        name = host.rsplit(":", 1)[0].strip("[]")
        return name in ("127.0.0.1", "localhost", "::1")

    def _send_json(
        self, status: int, payload: dict[str, object], *, head_only: bool = False
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _send_error(self, status: int, message: str, *, head_only: bool = False) -> None:
        self._send_json(status, {"error": message}, head_only=head_only)

    def _serve_file(
        self,
        path: Path,
        *,
        head_only: bool = False,
        download_name: str | None = None,
    ) -> None:
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        range_header = self.headers.get("Range")
        if range_header is not None:
            parsed = _parse_range(range_header, size)
            if parsed is None:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = parsed
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        if download_name is not None:
            safe = _DOWNLOAD_NAME_RE.sub("-", download_name) or "loop.wav"
            self.send_header("Content-Disposition", f'attachment; filename="{safe}"')
        self.end_headers()
        if head_only:
            return
        remaining = end - start + 1
        try:
            with path.open("rb") as handle:
                handle.seek(start)
                while remaining > 0:
                    chunk = handle.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # -- routes ------------------------------------------------------------
    def do_GET(self) -> None:
        self._dispatch(head_only=False)

    def do_HEAD(self) -> None:
        self._dispatch(head_only=True)

    def _dispatch(self, *, head_only: bool) -> None:
        if not self._host_ok():
            self._send_error(403, "forbidden host", head_only=head_only)
            return
        parsed = urlparse(self.path)
        parts = [part for part in parsed.path.split("/") if part]
        if parsed.path in ("/", "/index.html"):
            body = PAGE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return
        if len(parts) == 4 and parts[:2] == ["api", "tracks"] and parts[3] == "audio":
            with self._ui.lock:
                track = self._ui.tracks.get(parts[2])
            if track is None:
                self._send_error(404, "unknown track", head_only=head_only)
                return
            self._serve_file(track.preview_path, head_only=head_only)
            return
        if parts[:2] == ["api", "jobs"] and len(parts) >= 3:
            job_id = parts[2]
            with self._ui.lock:
                job = self._ui.jobs.get(job_id)
            if job is None:
                self._send_error(404, "unknown job", head_only=head_only)
                return
            if len(parts) == 3:
                payload: dict[str, object] = {
                    "job_id": job.job_id,
                    "track_id": job.track_id,
                    "status": job.status,
                    "lines": job.lines_snapshot(),
                    "error": job.error,
                    "segment": [job.start_s, job.end_s],
                }
                if job.status == "done":
                    payload["result_url"] = f"/api/jobs/{job.job_id}/result.wav"
                self._send_json(200, payload, head_only=head_only)
                return
            if len(parts) == 4 and parts[3] == "result.wav":
                if job.status == "running":
                    self._send_error(409, "job still running", head_only=head_only)
                    return
                if job.status != "done" or not job.result_path.is_file():
                    self._send_error(404, "no result", head_only=head_only)
                    return
                download_name = None
                if parse_qs(parsed.query).get("dl") == ["1"]:
                    with self._ui.lock:
                        track = self._ui.tracks.get(job.track_id)
                    stem = Path(track.display_name).stem if track is not None else "loop"
                    download_name = f"{stem}.musso.wav"
                self._serve_file(job.result_path, head_only=head_only, download_name=download_name)
                return
        self._send_error(404, "not found", head_only=head_only)

    def do_POST(self) -> None:
        if not self._host_ok():
            self._send_error(403, "forbidden host")
            return
        path = urlparse(self.path).path
        if path == "/api/upload":
            self._handle_upload()
        elif path == "/api/generate":
            self._handle_generate()
        else:
            self._send_error(404, "not found")

    def _handle_upload(self) -> None:
        filename_header = self.headers.get("X-Filename")
        content_type = self.headers.get("Content-Type") or ""
        if not filename_header or not content_type.startswith("application/octet-stream"):
            self._send_error(400, "expected raw audio upload with X-Filename header")
            return
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else -1
        except ValueError:
            length = -1
        if length < 0:
            self._send_error(400, "missing or invalid Content-Length")
            return
        if length > MAX_UPLOAD_BYTES:
            self._send_error(413, "upload too large")
            return
        display_name = Path(unquote(filename_header)).name[:200] or "track"
        suffix = Path(display_name).suffix.lower()
        if suffix not in AUDIO_EXTENSIONS:
            self._send_error(415, f"unsupported audio extension: {suffix or '(none)'}")
            return
        track_id = uuid.uuid4().hex
        track_upload_dir = self._ui.track_dir / track_id
        track_upload_dir.mkdir(parents=True, exist_ok=True)
        path = track_upload_dir / display_name
        written = 0
        with path.open("wb") as out:
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                written += len(chunk)
                out.write(chunk)
                remaining -= len(chunk)
        if written == 0:
            path.unlink(missing_ok=True)
            self._send_error(400, "empty upload")
            return
        if written > MAX_UPLOAD_BYTES:
            path.unlink(missing_ok=True)
            self._send_error(413, "upload too large")
            return
        try:
            decoded = decode_once(path)
        except DecodeError as exc:
            path.unlink(missing_ok=True)
            self._send_error(400, str(exc))
            return
        except Exception as exc:
            traceback.print_exc()
            path.unlink(missing_ok=True)
            self._send_error(500, str(exc) or exc.__class__.__name__)
            return
        preview_path = self._ui.track_dir / f"{track_id}-preview.wav"
        if not _transcode_preview_wav(path, preview_path):
            _write_preview_wav_from_pcm(preview_path, decoded.pcm)
        track = _Track(
            track_id=track_id,
            path=path,
            preview_path=preview_path,
            duration_s=decoded.duration_s,
            display_name=display_name,
            pcm_hash=decoded.pcm_hash,
        )
        with self._ui.lock:
            self._ui.tracks[track_id] = track
        self._send_json(
            200,
            {
                "track_id": track_id,
                "filename": display_name,
                "duration_s": decoded.duration_s,
                "peaks": _downsample_peaks(decoded.peaks),
            },
        )

    def _handle_generate(self) -> None:
        content_type = self.headers.get("Content-Type") or ""
        if not content_type.startswith("application/json"):
            self._send_error(400, "expected application/json body")
            return
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else -1
        except ValueError:
            length = -1
        if length < 0 or length > _MAX_JSON_BYTES:
            self._send_error(400, "missing or invalid Content-Length")
            return
        try:
            payload_obj: object = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error(400, "invalid JSON body")
            return
        if not isinstance(payload_obj, dict):
            self._send_error(400, "JSON body must be an object")
            return
        payload = cast(dict[str, object], payload_obj)
        track_id = payload.get("track_id")
        start_raw = payload.get("start_s")
        end_raw = payload.get("end_s")
        if not isinstance(track_id, str) or not track_id:
            self._send_error(400, "track_id must be a non-empty string")
            return
        numbers: list[float] = []
        for name, value in (("start_s", start_raw), ("end_s", end_raw)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                self._send_error(400, f"{name} must be a number")
                return
            if not math.isfinite(float(value)):
                self._send_error(400, f"{name} must be finite")
                return
            numbers.append(float(value))
        with self._ui.lock:
            track = self._ui.tracks.get(track_id)
        if track is None:
            self._send_error(404, "unknown track")
            return
        try:
            start_s, end_s = _validate_ui_segment(numbers[0], numbers[1], track.duration_s)
        except ValueError as exc:
            self._send_error(400, str(exc))
            return
        cache_key = (track.pcm_hash, round(start_s, 6), round(end_s, 6))
        job_id = uuid.uuid4().hex
        with self._ui.lock:
            cached_result = self._ui.results.get(cache_key)
            if cached_result is not None and cached_result.is_file():
                job = _Job(
                    job_id=job_id,
                    track_id=track.track_id,
                    start_s=start_s,
                    end_s=end_s,
                    result_path=cached_result,
                    status="done",
                )
                job.append_line("cache: rendered loop reused")
                self._ui.jobs[job_id] = job
                self._send_json(202, {"job_id": job_id, "status": "done"})
                return
        if not self._ui.job_lock.acquire(blocking=False):
            self._send_error(409, "a generation is already running")
            return
        job = _Job(
            job_id=job_id,
            track_id=track.track_id,
            start_s=start_s,
            end_s=end_s,
            result_path=self._ui.jobs_dir / f"{job_id}.wav",
        )
        with self._ui.lock:
            self._ui.jobs[job_id] = job
        try:
            threading.Thread(target=_run_job, args=(self._ui, job, track), daemon=True).start()
        except Exception:
            self._ui.job_lock.release()
            raise
        self._send_json(202, {"job_id": job_id, "status": "running"})


def main(argv: Sequence[str] | None = None) -> int:
    """Serve the local UI on an ephemeral loopback port until Ctrl-C."""
    parser = argparse.ArgumentParser(
        prog="musso-ui",
        description="Local web UI: upload a track, pick a fragment, generate and play the loop.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="loopback port to bind (default: ephemeral)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="do not open the default browser",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    exit_code = 0
    with tempfile.TemporaryDirectory(prefix="musso-ui-") as tmp:
        server = create_server(("127.0.0.1", args.port), work_dir=Path(tmp))
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        print(url)
        if not args.no_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Interrupted.", file=sys.stderr)
            exit_code = 130
        finally:
            server.server_close()
    return exit_code


PAGE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>musso ui</title>
<style>
  :root{
    --bg:#0b0e13; --card:#141922; --card-border:#232b36; --wave-bg:#0d1118;
    --orange:#f5a623; --teal:#1fc8b4; --bar:#69707d; --text:#e8ecf1;
    --muted:#8b94a3; --err:#fda4af;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);
    font-family:system-ui,-apple-system,"Segoe UI",sans-serif;padding:28px 16px 40px}
  main{max-width:920px;margin:0 auto}
  .topbar{display:flex;align-items:center;justify-content:space-between;margin-bottom:14px}
  .brand{font-size:15px;font-weight:600;letter-spacing:.02em}
  .btn{display:inline-flex;align-items:center;gap:8px;border-radius:8px;padding:9px 16px;
    font-size:13.5px;font-weight:600;border:1px solid #303a47;background:#1d242f;color:var(--text);
    cursor:pointer;text-decoration:none}
  .btn:hover{background:#242d3a}
  .btn:focus-visible,.play-btn:focus-visible,.handle:focus-visible,
  .time-input:focus-visible,label.btn:focus-visible{
    outline:2px solid var(--orange);outline-offset:2px}
  .btn.primary{background:var(--orange);border-color:var(--orange);color:#171106}
  .btn.primary:hover{background:#ffb93e}
  .btn[disabled]{opacity:.45;cursor:default}
  .card{background:var(--card);border:1px solid var(--card-border);border-radius:14px;
    padding:14px 16px 10px}
  .card.over{border-color:var(--orange)}
  .card-head{display:flex;align-items:center;gap:12px;min-width:0}
  .play-btn{position:relative;width:36px;height:36px;flex:none;border-radius:9px;
    border:1px solid #303a47;background:#1d242f;color:#fff;display:grid;
    place-items:center;cursor:pointer;padding:0}
  .play-btn .ic{position:absolute;inset:0;margin:auto;width:14px;height:14px;fill:currentColor;
    transition:opacity .22s ease,transform .22s ease}
  .play-btn .ic-pause{opacity:0;transform:rotate(90deg) scale(.5)}
  .play-btn.playing{border-color:var(--orange);color:var(--orange)}
  .play-btn.playing .ic-play{opacity:0;transform:rotate(-90deg) scale(.5)}
  .play-btn.playing .ic-pause{opacity:1;transform:rotate(0deg) scale(1)}
  .play-btn:hover{background:#242d3a}
  .play-btn[disabled]{opacity:.45;cursor:default}
  .play-btn svg{width:14px;height:14px;fill:currentColor}
  .track-text{min-width:0}
  .track-title{font-size:15px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .track-meta{font-size:12px;color:var(--muted);margin-top:2px}
  .readout{margin-left:auto;flex:none;font-size:13px;color:#c7cfda;font-variant-numeric:tabular-nums}
  .wave-wrap{position:relative;height:124px;margin-top:20px;touch-action:none;user-select:none;-webkit-user-select:none}
  .wave-wrap canvas{position:absolute;left:0;right:0;top:16px;width:100%;height:108px;display:block;
    background:var(--wave-bg);border-radius:8px}
  .wave-wrap{cursor:crosshair}
  .wave-wrap.dragging,.wave-wrap.dragging *{cursor:grabbing !important}
  .sel{position:absolute;top:16px;bottom:0;border:2px solid var(--orange);border-bottom:none;
    border-radius:8px 8px 0 0;background:rgba(31,200,180,.05);z-index:2;cursor:grab}
  .handle{position:absolute;top:0;bottom:0;width:14px;transform:translateX(-50%);cursor:ew-resize;z-index:3}
  .handle::before{content:"";position:absolute;top:0;bottom:0;left:50%;width:6px;
    transform:translateX(-50%);background:var(--orange)}
  .handle.left{left:0}.handle.right{right:0;transform:translateX(50%)}
  .chip{position:absolute;top:0;transform:translateX(-50%);background:var(--orange);color:#171106;
    font-size:11px;font-weight:700;line-height:1;padding:4px 7px;border-radius:5px;
    font-variant-numeric:tabular-nums;z-index:4;pointer-events:none;white-space:nowrap}
  .card-foot{display:flex;align-items:baseline;margin-top:8px;font-size:11.5px;color:var(--muted);
    font-variant-numeric:tabular-nums}
  .hint{flex:1;text-align:center}
  .controls{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-top:14px}
  .controls .spacer{flex:1}
  .lab{font-size:12px;color:var(--muted)}
  .time-input{width:72px;background:#10141b;border:1px solid #2a3340;color:var(--text);
    border-radius:7px;padding:7px 8px;font-size:13px;font-variant-numeric:tabular-nums}
  .check-lab{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;color:var(--muted);cursor:pointer}
  .log{margin-top:14px;background:var(--wave-bg);border:1px solid var(--card-border);
    border-radius:10px;padding:10px 12px;
    font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;line-height:1.55;
    color:#9aa5b5;max-height:160px;overflow:auto;white-space:pre-wrap;word-break:break-word}
  .err-text{color:var(--err);font-size:13px;margin:10px 0 0}
  .result{margin-top:14px;background:var(--card);border:1px solid var(--card-border);
    border-radius:12px;padding:12px 16px}
  .result-head{display:flex;align-items:baseline;gap:10px}
  .result-head h2{font-size:13px;font-weight:600;margin:0}
  .result-head span{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums}
  .result-controls{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-top:12px}
  .result-time{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums;
    min-width:96px;text-align:center}
  .icon-btn{width:32px;height:32px;flex:none;border-radius:8px;border:1px solid #303a47;
    background:#1d242f;color:var(--muted);display:grid;place-items:center;cursor:pointer;padding:0}
  .icon-btn svg{width:16px;height:16px}
  .icon-btn[aria-pressed="true"]{color:var(--orange);border-color:var(--orange)}
  .icon-btn:focus-visible{outline:2px solid var(--orange);outline-offset:2px}
  .slider{-webkit-appearance:none;appearance:none;height:4px;border-radius:999px;
    background:#39424f;cursor:pointer;padding:0}
  .slider:focus-visible{outline:2px solid var(--orange);outline-offset:4px}
  .slider::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;border-radius:50%;
    background:var(--orange);border:2px solid #171106}
  .slider::-moz-range-thumb{width:12px;height:12px;border-radius:50%;
    background:var(--orange);border:2px solid #171106}
  .slider::-moz-range-track{height:4px;border-radius:999px;background:#39424f}
  .slider::-moz-range-progress{height:4px;border-radius:999px;background:var(--orange)}
  .slider.vol{width:110px}
  .slider.seek{flex:1;min-width:140px}
  .result .btn{margin-top:12px}
  [hidden]{display:none !important}
</style>
</head>
<body>
<main>
  <div class="topbar">
    <div class="brand">musso ui</div>
    <label class="btn" for="fileInput" tabindex="0">Upload track</label>
    <input type="file" id="fileInput" hidden
      accept=".aac,.aif,.aiff,.flac,.m4a,.mp3,.ogg,.opus,.wav">
  </div>

  <section class="card" id="card">
    <div class="card-head">
      <button class="play-btn" id="playBtn" type="button" data-label-play="Play selected fragment"
        aria-label="Play selected fragment" disabled>
        <svg class="ic ic-play" viewBox="0 0 16 16" aria-hidden="true">
          <path d="M4 2.5v11l9-5.5z"/></svg>
        <svg class="ic ic-pause" viewBox="0 0 16 16" aria-hidden="true">
          <path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z"/></svg>
      </button>
      <div class="track-text">
        <div class="track-title" id="trackTitle">No track loaded</div>
        <div class="track-meta" id="trackMeta">Upload an audio file to begin</div>
      </div>
      <div class="readout" id="readout">--:-- / --:--</div>
    </div>

    <div class="wave-wrap" id="waveWrap">
      <canvas id="wave"></canvas>
      <div class="sel" id="sel" hidden>
        <div class="handle left" id="handleL" tabindex="0" role="slider"
          aria-label="Fragment start"></div>
        <div class="handle right" id="handleR" tabindex="0" role="slider"
          aria-label="Fragment end"></div>
      </div>
      <div class="chip" id="chipL" hidden>00:00</div>
      <div class="chip" id="chipR" hidden>00:00</div>
    </div>

    <div class="card-foot">
      <span id="footStart">00:00</span>
      <span class="hint" id="hint">Drag handles to adjust 8–32s loop</span>
      <span id="footEnd">--:--</span>
    </div>
  </section>

  <p class="err-text" id="errorText" hidden></p>

  <div class="controls">
    <label class="lab" for="startInput">Start</label>
    <input class="time-input" id="startInput" type="text" inputmode="numeric" value="0:00" disabled>
    <label class="lab" for="endInput">End</label>
    <input class="time-input" id="endInput" type="text" inputmode="numeric" value="0:00" disabled>
    <label class="check-lab"><input type="checkbox" id="loopCheck" checked> Loop fragment</label>
    <label class="lab" for="fragVol">Volume</label>
    <input class="slider vol" id="fragVol" type="range" min="0" max="100" value="100"
      aria-label="Fragment volume">
    <span class="spacer"></span>
    <button class="btn primary" id="genBtn" type="button" disabled>Generate ambient</button>
  </div>

  <section class="result" id="resultBox" hidden>
    <div class="result-head"><h2>Generated loop</h2><span id="resultMeta"></span></div>
    <audio id="resultAudio" loop hidden></audio>
    <div class="result-controls">
      <button class="play-btn" id="resultPlayBtn" type="button"
        data-label-play="Play generated loop"
        aria-label="Play generated loop">
        <svg class="ic ic-play" viewBox="0 0 16 16" aria-hidden="true">
          <path d="M4 2.5v11l9-5.5z"/></svg>
        <svg class="ic ic-pause" viewBox="0 0 16 16" aria-hidden="true">
          <path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z"/></svg>
      </button>
      <input class="slider seek" id="resultSeek" type="range" min="0" max="0" step="0.1" value="0"
        aria-label="Seek">
      <span class="result-time" id="resultTime">00:00 / 00:00</span>
      <button class="icon-btn" id="resultLoopBtn" type="button" aria-pressed="true"
        aria-label="Loop generated loop">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
          stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M17 1l4 4-4 4"/><path d="M3 11V9a4 4 0 014-4h14"/>
          <path d="M7 23l-4-4 4-4"/><path d="M21 13v2a4 4 0 01-4 4H3"/></svg>
      </button>
      <label class="lab" for="resultVol">Volume</label>
      <input class="slider vol" id="resultVol" type="range" min="0" max="100" value="100"
        aria-label="Result volume">
    </div>
    <a class="btn" id="downloadBtn" href="#" download>Download WAV</a>
  </section>

  <div class="log" id="log" hidden></div>
  <audio id="srcAudio" preload="metadata" hidden></audio>
</main>

<script>
"use strict";
const $ = (id) => document.getElementById(id);
const els = {
  card: $("card"), waveWrap: $("waveWrap"), canvas: $("wave"),
  sel: $("sel"), chipL: $("chipL"), chipR: $("chipR"),
  handleL: $("handleL"), handleR: $("handleR"),
  title: $("trackTitle"), meta: $("trackMeta"), readout: $("readout"),
  footStart: $("footStart"), footEnd: $("footEnd"), hint: $("hint"),
  playBtn: $("playBtn"),
  src: $("srcAudio"), startInput: $("startInput"), endInput: $("endInput"),
  loopCheck: $("loopCheck"), genBtn: $("genBtn"), fragVol: $("fragVol"),
  resultBox: $("resultBox"), resultAudio: $("resultAudio"),
  resultMeta: $("resultMeta"), downloadBtn: $("downloadBtn"),
  resultPlayBtn: $("resultPlayBtn"), resultSeek: $("resultSeek"),
  resultTime: $("resultTime"), resultVol: $("resultVol"),
  resultLoopBtn: $("resultLoopBtn"),
  log: $("log"), errorText: $("errorText"), fileInput: $("fileInput"),
};
const state = {
  trackId: null, duration: 0, peaks: [],
  start: 0, end: 0, generated: null, busy: false,
};
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const minLen = () => Math.min(8, state.duration);
const maxLen = () => Math.min(32, state.duration);
function fmt(t) {
  if (!isFinite(t)) return "--:--";
  const m = Math.floor(t / 60), s = Math.floor(t % 60);
  return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
}
function fmtInput(t) {
  const m = Math.floor(t / 60);
  const s = (t % 60).toFixed(1);
  return m + ":" + s.padStart(4, "0");
}
function parseTime(str) {
  const text = String(str).trim();
  let m = text.match(/^(\\d+):([0-5]?\\d(?:\\.\\d+)?)$/);
  if (m) return Number(m[1]) * 60 + Number(m[2]);
  m = text.match(/^(\\d+(?:\\.\\d+)?)$/);
  if (m) return Number(m[1]);
  return NaN;
}
function showError(msg) {
  els.errorText.textContent = msg || "";
  els.errorText.hidden = !msg;
}
function appendLog(line) {
  els.log.hidden = false;
  els.log.textContent += (els.log.textContent ? "\\n" : "") + line;
  els.log.scrollTop = els.log.scrollHeight;
}
function clearLog() {
  els.log.textContent = "";
  els.log.hidden = true;
}
function clearResult() {
  state.generated = null;
  els.resultBox.hidden = true;
  els.resultAudio.pause();
  els.resultAudio.removeAttribute("src");
  els.downloadBtn.href = "#";
  els.resultSeek.value = "0";
  els.resultSeek.max = "0";
  els.resultTime.textContent = "00:00 / 00:00";
}
function clearResultIfChanged() {
  const g = state.generated;
  if (g && (Math.abs(g.start - state.start) > 1e-6 || Math.abs(g.end - state.end) > 1e-6)) {
    clearResult();
  }
}
function execCtx() {
  const rect = els.canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (els.canvas.width !== w || els.canvas.height !== h) {
    els.canvas.width = w;
    els.canvas.height = h;
  }
  const ctx = els.canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}
function columnRange(x, w) {
  const n = state.peaks.length;
  const i0 = Math.floor((x / w) * n);
  const i1 = Math.max(i0 + 1, Math.ceil(((x + 1) / w) * n));
  return [clamp(i0, 0, n - 1), clamp(i1, 1, n)];
}
function draw() {
  const { ctx, w, h } = execCtx();
  ctx.clearRect(0, 0, w, h);
  const mid = h / 2, half = h / 2 - 4;
  if (!state.peaks.length) {
    ctx.fillStyle = "#69707d";
    ctx.fillRect(0, mid, w, 1);
    return;
  }
  const cols = Math.max(1, Math.round(w));
  const passes = [
    { color: "#69707d", inside: false },
    { color: "#1fc8b4", inside: true },
  ];
  for (const pass of passes) {
    ctx.fillStyle = pass.color;
    for (let x = 0; x < cols; x++) {
      const t = ((x + 0.5) / cols) * state.duration;
      const inside = t >= state.start && t <= state.end;
      if (inside !== pass.inside) continue;
      const [i0, i1] = columnRange(x, cols);
      let mn = Infinity, mx = -Infinity;
      for (let i = i0; i < i1; i++) {
        mn = Math.min(mn, state.peaks[i][0]);
        mx = Math.max(mx, state.peaks[i][1]);
      }
      const y1 = mid - clamp(mx, -1, 1) * half;
      const y2 = mid - clamp(mn, -1, 1) * half;
      ctx.fillRect(x, y1, 1, Math.max(1, y2 - y1));
    }
  }
  const cur = els.src.currentTime;
  if (state.trackId && cur > 0 && cur <= state.duration) {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(Math.round((cur / state.duration) * w), 0, 1, h);
  }
}
function syncUI() {
  const has = Boolean(state.trackId);
  els.sel.hidden = !has;
  els.chipL.hidden = !has;
  els.chipR.hidden = !has;
  els.playBtn.disabled = !has;
  els.genBtn.disabled = !has || state.busy;
  els.startInput.disabled = !has;
  els.endInput.disabled = !has;
  els.footEnd.textContent = has ? fmt(state.duration) : "--:--";
  els.hint.textContent = has && maxLen() < 8
    ? "Drag handles to adjust loop"
    : "Drag handles to adjust 8–32s loop";
  if (has) {
    const wrapW = Math.max(1, els.waveWrap.clientWidth);
    els.sel.style.left = (state.start / state.duration * 100) + "%";
    els.sel.style.width = ((state.end - state.start) / state.duration * 100) + "%";
    const cs = clamp(state.start / state.duration * wrapW, 30, wrapW - 30);
    const ce = clamp(state.end / state.duration * wrapW, 30, wrapW - 30);
    els.chipL.style.left = cs + "px";
    els.chipR.style.left = ce + "px";
    els.chipL.textContent = fmt(state.start);
    els.chipR.textContent = fmt(state.end);
    els.handleL.setAttribute("aria-valuetext", fmt(state.start));
    els.handleR.setAttribute("aria-valuetext", fmt(state.end));
    if (document.activeElement !== els.startInput) els.startInput.value = fmtInput(state.start);
    if (document.activeElement !== els.endInput) els.endInput.value = fmtInput(state.end);
    if (els.src.paused) els.readout.textContent = fmt(state.start) + " / " + fmt(state.end);
  }
  ensurePlayheadInSelection();
  draw();
}
function ensurePlayheadInSelection() {
  if (els.src.paused || !state.trackId) return;
  const cur = els.src.currentTime;
  if (cur < state.start - 0.02 || cur >= state.end) els.src.currentTime = state.start;
}
function pxToTime(clientX) {
  const rect = els.canvas.getBoundingClientRect();
  return clamp(((clientX - rect.left) / rect.width) * state.duration, 0, state.duration);
}
function timeToPx(t) {
  const rect = els.canvas.getBoundingClientRect();
  return (t / state.duration) * rect.width;
}
function finalizeSelection() {
  if (!state.trackId) return;
  let len = state.end - state.start;
  if (len > maxLen()) state.end = state.start + maxLen();
  len = state.end - state.start;
  if (len < minLen()) {
    state.end = Math.min(state.duration, state.start + minLen());
    if (state.end - state.start < minLen()) state.start = state.end - minLen();
  }
  state.start = clamp(state.start, 0, state.duration);
  state.end = clamp(state.end, 0, state.duration);
  clearResultIfChanged();
  syncUI();
}
let drag = null;
els.waveWrap.addEventListener("pointerdown", (ev) => {
  if (!state.trackId) return;
  try { els.waveWrap.setPointerCapture(ev.pointerId); } catch (err) { /* synthetic pointer */ }
  const rect = els.canvas.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const t = pxToTime(ev.clientX);
  if (Math.abs(x - timeToPx(state.start)) <= 10) drag = { mode: "l" };
  else if (Math.abs(x - timeToPx(state.end)) <= 10) drag = { mode: "r" };
  else if (t > state.start && t < state.end) drag = { mode: "move", offset: t - state.start };
  else { drag = { mode: "new", anchor: t }; state.start = t; state.end = t; }
  els.waveWrap.classList.add("dragging");
  ev.preventDefault();
  syncUI();
});
els.waveWrap.addEventListener("pointermove", (ev) => {
  if (!drag) return;
  const t = pxToTime(ev.clientX);
  if (drag.mode === "l") {
    state.start = clamp(t, Math.max(0, state.end - maxLen()), state.end - minLen());
  } else if (drag.mode === "r") {
    state.end = clamp(t, state.start + minLen(), Math.min(state.duration, state.start + maxLen()));
  } else if (drag.mode === "move") {
    const len = state.end - state.start;
    const s = clamp(t - drag.offset, 0, state.duration - len);
    state.start = s; state.end = s + len;
  } else {
    state.start = Math.min(drag.anchor, t);
    state.end = Math.max(drag.anchor, t);
  }
  clearResultIfChanged();
  syncUI();
});
function endDrag() {
  if (!drag) return;
  drag = null;
  els.waveWrap.classList.remove("dragging");
  finalizeSelection();
}
els.waveWrap.addEventListener("pointerup", endDrag);
els.waveWrap.addEventListener("pointercancel", endDrag);
function keyAdjust(which, delta) {
  if ((which === "l" && delta < 0) || (which === "r" && delta > 0)) {
    const t = (which === "l" ? state.start : state.end) + delta;
    if (which === "l") {
      state.start = clamp(t, Math.max(0, state.end - maxLen()), state.end - minLen());
    } else {
      state.end = clamp(t, state.start + minLen(),
        Math.min(state.duration, state.start + maxLen()));
    }
  } else {
    const len = state.end - state.start;
    const edge = which === "l" ? state.start : state.end - len;
    const s = clamp(edge + delta, 0, state.duration - len);
    state.start = s; state.end = s + len;
  }
  clearResultIfChanged();
  syncUI();
}
for (const [handle, which] of [[els.handleL, "l"], [els.handleR, "r"]]) {
  handle.addEventListener("keydown", (ev) => {
    const step = ev.shiftKey ? 0.1 : 1;
    if (ev.key === "ArrowLeft") { ev.preventDefault(); keyAdjust(which, -step); }
    if (ev.key === "ArrowRight") { ev.preventDefault(); keyAdjust(which, step); }
  });
}
function inputChanged(which) {
  const input = which === "l" ? els.startInput : els.endInput;
  const value = parseTime(input.value);
  if (!isFinite(value)) { syncUI(); return; }
  if (which === "l") {
    state.start = clamp(value, Math.max(0, state.end - maxLen()), state.end - minLen());
  } else {
    state.end = clamp(value, state.start + minLen(),
      Math.min(state.duration, state.start + maxLen()));
  }
  clearResultIfChanged();
  syncUI();
}
els.startInput.addEventListener("change", () => inputChanged("l"));
els.endInput.addEventListener("change", () => inputChanged("r"));
window.addEventListener("resize", draw);

function setPlaying(btn, playing) {
  btn.classList.toggle("playing", playing);
  btn.setAttribute("aria-label", playing ? "Pause" : btn.dataset.labelPlay || "Play");
}
function playTick() {
  const cur = els.src.currentTime;
  if (cur >= state.end) {
    if (els.loopCheck.checked) {
      els.src.currentTime = state.start;
      els.src.play().catch(() => {});
    } else { els.src.pause(); draw(); return; }
  }
  draw();
  if (!els.src.paused) requestAnimationFrame(playTick);
}
els.src.addEventListener("play", () => {
  setPlaying(els.playBtn, true);
  requestAnimationFrame(playTick);
});
els.src.addEventListener("pause", () => { setPlaying(els.playBtn, false); syncUI(); });
// Selection end == file end: the media "ended" pause would eat the loop.
els.src.addEventListener("ended", () => {
  if (els.loopCheck.checked && state.trackId) {
    els.src.currentTime = state.start;
    els.src.play().catch(() => {});
  }
});
els.src.addEventListener("timeupdate", () => {
  if (!els.src.paused) {
    els.readout.textContent = fmt(els.src.currentTime) + " / " + fmt(state.end);
  }
});
els.playBtn.addEventListener("click", () => {
  if (!state.trackId) return;
  if (!els.src.paused) { els.src.pause(); return; }
  const cur = els.src.currentTime;
  if (cur < state.start - 0.05 || cur >= state.end - 0.05) els.src.currentTime = state.start;
  els.resultAudio.pause();
  els.src.play().catch(() => showError("Browser refused to play the preview"));
});

async function loadFile(file) {
  if (!file) return;
  showError("");
  appendLog("Uploading " + file.name + " …");
  try {
    const res = await fetch("/api/upload", {
      method: "POST",
      headers: {
        "X-Filename": encodeURIComponent(file.name),
        "Content-Type": "application/octet-stream",
      },
      body: file,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || res.statusText);
    state.trackId = data.track_id;
    state.duration = Number(data.duration_s);
    state.peaks = data.peaks || [];
    state.start = 0;
    state.end = state.duration <= 32 ? state.duration : 24;
    clearResult();
    clearLog();
    appendLog("Loaded " + file.name);
    els.title.textContent = file.name.replace(/\\.[^.]+$/, "");
    const extMatch = file.name.match(/\\.([^.]+)$/);
    const ext = extMatch ? extMatch[1].toUpperCase() : "audio";
    els.meta.textContent = ext + " · " + fmt(state.duration);
    els.src.src = "/api/tracks/" + state.trackId + "/audio";
    els.src.load();
    syncUI();
  } catch (err) {
    showError(err.message || String(err));
  }
}
els.fileInput.addEventListener("change", () => loadFile(els.fileInput.files[0]));
for (const evt of ["dragenter", "dragover"]) {
  window.addEventListener(evt, (ev) => { ev.preventDefault(); els.card.classList.add("over"); });
}
window.addEventListener("dragleave", () => els.card.classList.remove("over"));
window.addEventListener("drop", (ev) => {
  ev.preventDefault();
  els.card.classList.remove("over");
  const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
  loadFile(file);
});

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
els.genBtn.addEventListener("click", async () => {
  if (state.busy || !state.trackId) return;
  showError("");
  clearLog();
  clearResult();
  state.busy = true;
  syncUI();
  let shown = 0;
  try {
    appendLog("Generating fragment " + fmt(state.start) + "–" + fmt(state.end) + " …");
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ track_id: state.trackId, start_s: state.start, end_s: state.end }),
    });
    const created = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(created.error || res.statusText);
    let data = created;
    while (data.status === "running") {
      await sleep(500);
      const poll = await fetch("/api/jobs/" + created.job_id);
      data = await poll.json().catch(() => ({}));
      if (!poll.ok) throw new Error(data.error || poll.statusText);
    }
    const lines = data.lines || [];
    for (; shown < lines.length; shown++) appendLog(lines[shown]);
    if (data.status !== "done") throw new Error(data.error || "Generation failed");
    state.generated = { start: state.start, end: state.end };
    els.resultAudio.src = data.result_url;
    els.resultAudio.load();
    els.downloadBtn.href = data.result_url + "?dl=1";
    els.resultMeta.textContent =
      fmt(state.start) + "–" + fmt(state.end) + " · " + (state.end - state.start).toFixed(1) + "s";
    els.resultBox.hidden = false;
    appendLog("Loop ready");
  } catch (err) {
    showError(err.message || String(err));
  } finally {
    state.busy = false;
    syncUI();
  }
});

/* Custom result player + volume sliders */
function setFill(input) {
  const max = Number(input.max) || 0;
  const min = Number(input.min) || 0;
  const pct = max > min ? ((Number(input.value) - min) / (max - min)) * 100 : 0;
  input.style.background =
    "linear-gradient(to right, var(--orange) " + pct + "%, #39424f " + pct + "%)";
}
function initVolume(input, audio, storageKey) {
  let saved = 100;
  try {
    const raw = Number(localStorage.getItem(storageKey));
    if (isFinite(raw) && raw >= 0 && raw <= 100) saved = raw;
  } catch (err) { /* storage unavailable */ }
  input.value = String(saved);
  audio.volume = saved / 100;
  setFill(input);
  input.addEventListener("input", () => {
    audio.volume = Number(input.value) / 100;
    setFill(input);
    try { localStorage.setItem(storageKey, input.value); } catch (err) { /* ignore */ }
  });
}
initVolume(els.fragVol, els.src, "musso-ui-frag-vol");
initVolume(els.resultVol, els.resultAudio, "musso-ui-result-vol");
let resultScrubbing = false;
function resultClock() {
  const cur = els.resultAudio.currentTime || 0;
  const dur = els.resultAudio.duration || 0;
  els.resultTime.textContent = fmt(cur) + " / " + fmt(dur);
}
els.resultAudio.addEventListener("loadedmetadata", () => {
  els.resultSeek.max = String(els.resultAudio.duration || 0);
  if (!resultScrubbing) els.resultSeek.value = "0";
  setFill(els.resultSeek);
  resultClock();
});
els.resultAudio.addEventListener("timeupdate", () => {
  if (!resultScrubbing) {
    els.resultSeek.value = String(els.resultAudio.currentTime || 0);
    setFill(els.resultSeek);
  }
  resultClock();
});
els.resultSeek.addEventListener("input", () => {
  resultScrubbing = true;
  els.resultAudio.currentTime = Number(els.resultSeek.value);
  setFill(els.resultSeek);
  resultClock();
});
els.resultSeek.addEventListener("change", () => { resultScrubbing = false; });
els.resultPlayBtn.addEventListener("click", () => {
  if (!els.resultAudio.paused) { els.resultAudio.pause(); return; }
  els.src.pause();
  els.resultAudio.play().catch(() => showError("Browser refused to play the loop"));
});
els.resultAudio.addEventListener("play", () => setPlaying(els.resultPlayBtn, true));
els.resultAudio.addEventListener("pause", () => setPlaying(els.resultPlayBtn, false));
els.resultLoopBtn.addEventListener("click", () => {
  const next = !els.resultAudio.loop;
  els.resultAudio.loop = next;
  els.resultLoopBtn.setAttribute("aria-pressed", String(next));
});
setFill(els.resultSeek);
syncUI();
</script>
</body>
</html>
"""
