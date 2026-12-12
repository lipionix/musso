"""``musso-ui`` HTTP layer over a real loopback socket (port 0).

Upload/decode/peaks/Range run for real on synthetic tmp WAVs; generation
is stubbed at the ``musso.ui`` prepare/render seam (the pipeline itself
is covered by ``test_custom_segment.py``).
"""

import hashlib
import io
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave as wave_mod
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TextIO, cast

import numpy as np
import pytest
from _pytest.monkeypatch import MonkeyPatch
from helpers import read_wav_pcm, write_tone_wav

import musso.ui as ui

_RATE = 22050


@pytest.fixture
def ui_server(tmp_path: Path, monkeypatch: MonkeyPatch) -> Iterator[tuple[str, object]]:
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(tmp_path / "cache"))
    server = ui.create_server(("127.0.0.1", 0), work_dir=tmp_path / "work")
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def song20(tmp_path: Path) -> Path:
    return write_tone_wav(tmp_path / "song.wav", 440.0, seconds=20.0, sample_rate=_RATE)


class _StubGen:
    """Fake prepare/run pair; rendered tone frequency encodes the segment."""

    def __init__(self) -> None:
        self.calls: list[tuple[float, float]] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.block = False

    def prepare(
        self,
        path: Path,
        *,
        report: TextIO | None = None,
        progress: object = None,
        segment: tuple[float, float] | None = None,
    ) -> tuple[str, tuple[float, float]]:
        assert segment is not None
        self.calls.append(segment)
        self.started.set()
        if self.block:
            self.release.wait(timeout=10)
        return ("prepared", segment)

    def run(
        self,
        path: Path,
        out: Path,
        *,
        force: bool = False,
        report: TextIO | None = None,
        prepared: tuple[str, tuple[float, float]] | None = None,
    ) -> Path:
        assert prepared is not None
        print("fake render done", file=report if report is not None else io.StringIO())
        freq = 200.0 + int(prepared[1][0] * 10)
        return write_tone_wav(Path(out), freq, seconds=1.0, sample_rate=_RATE)


def _install_stub(monkeypatch: MonkeyPatch, stub: _StubGen) -> None:
    monkeypatch.setattr(ui, "prepare_track", stub.prepare)
    monkeypatch.setattr(ui, "run_single_track", stub.run)


def _request(
    url: str,
    *,
    data: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    method: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, headers=dict(headers or {}), method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _json_dict(body: bytes) -> dict[str, object]:
    payload = json.loads(body.decode("utf-8"))
    assert isinstance(payload, dict)
    return cast(dict[str, object], payload)


def _upload(base: str, source: Path, name: str | None = None) -> tuple[int, dict[str, object]]:
    status, _, body = _request(
        base + "/api/upload",
        data=source.read_bytes(),
        headers={
            "X-Filename": urllib.parse.quote(name or source.name),
            "Content-Type": "application/octet-stream",
        },
        method="POST",
    )
    return status, _json_dict(body)


def _upload_track(base: str, source: Path) -> str:
    status, payload = _upload(base, source)
    assert status == 200, payload
    track_id = payload["track_id"]
    assert isinstance(track_id, str)
    return track_id


def _generate(base: str, track_id: str, start: float, end: float) -> tuple[int, dict[str, object]]:
    status, _, body = _request(
        base + "/api/generate",
        data=json.dumps({"track_id": track_id, "start_s": start, "end_s": end}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return status, _json_dict(body)


def _wait_job(base: str, job_id: str) -> dict[str, object]:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        status, _, body = _request(f"{base}/api/jobs/{job_id}")
        assert status == 200
        payload = _json_dict(body)
        if payload["status"] != "running":
            return payload
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} still running after deadline")


def test_upload_returns_id_peaks_and_range_preview(
    ui_server: tuple[str, object], song20: Path, tmp_path: Path
) -> None:
    base, _ = ui_server
    status, payload = _upload(base, song20)
    assert status == 200, payload
    track_id = payload["track_id"]
    assert isinstance(track_id, str)
    assert abs(float(payload["duration_s"]) - 20.0) < 0.1  # type: ignore[arg-type]
    peaks = payload["peaks"]
    assert isinstance(peaks, list)
    assert 900 < len(cast(list[object], peaks)) <= 2000

    status, headers, body = _request(
        f"{base}/api/tracks/{track_id}/audio", headers={"Range": "bytes=0-99"}
    )
    assert status == 206
    assert headers["content-range"].startswith("bytes 0-99/")
    assert len(body) == 100


def test_preview_is_stereo_44k(ui_server: tuple[str, object], tmp_path: Path) -> None:
    base, _ = ui_server
    stereo = tmp_path / "stereo.wav"
    rate = 44100
    t = np.arange(rate * 12) / rate
    left = (0.4 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    right = (0.2 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2")
    interleaved = np.empty(left.size * 2, dtype="<i2")
    interleaved[0::2] = left
    interleaved[1::2] = right
    with wave_mod.open(str(stereo), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(interleaved.tobytes())

    track_id = _upload_track(base, stereo)
    status, _, body = _request(f"{base}/api/tracks/{track_id}/audio")
    assert status == 200
    with wave_mod.open(io.BytesIO(body)) as wav:
        assert wav.getnchannels() == 2
        assert wav.getframerate() == 44100
        assert wav.getsampwidth() == 2


def test_page_has_custom_result_player(ui_server: tuple[str, object]) -> None:
    base, _ = ui_server
    status, _, body = _request(base + "/")
    assert status == 200
    for marker in (
        b'id="resultPlayBtn"',
        b'id="resultSeek"',
        b'id="resultTime"',
        b'id="resultVol"',
        b'id="resultLoopBtn"',
        b'id="fragVol"',
    ):
        assert marker in body, marker
    assert b'<audio id="resultAudio" controls' not in body


def test_upload_corrupt_is_400(ui_server: tuple[str, object], tmp_path: Path) -> None:
    base, _ = ui_server
    garbage = tmp_path / "garbage.mp3"
    garbage.write_bytes(b"not audio at all" * 64)
    status, payload = _upload(base, garbage)
    assert status == 400
    assert "error" in payload
    assert "Traceback" not in json.dumps(payload)


def test_job_custom_segment_roundtrip(
    ui_server: tuple[str, object],
    song20: Path,
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    base, _ = ui_server
    stub = _StubGen()
    _install_stub(monkeypatch, stub)
    track_id = _upload_track(base, song20)

    status, created = _generate(base, track_id, 2.0, 10.0)
    assert status == 202, created
    job_id = created["job_id"]
    assert isinstance(job_id, str)
    job = _wait_job(base, job_id)
    assert job["status"] == "done", job
    assert stub.calls == [(2.0, 10.0)]
    assert job["segment"] == [2.0, 10.0]

    status, headers, body = _request(base + str(job["result_url"]))
    assert status == 200
    assert headers["content-type"] == "audio/wav"
    out = tmp_path / "result.wav"
    out.write_bytes(body)
    pcm, sr = read_wav_pcm(out)
    assert sr == _RATE
    assert pcm.size > 0

    status, headers, _ = _request(base + str(job["result_url"]) + "?dl=1")
    assert status == 200
    assert "attachment" in headers["content-disposition"]


def test_two_segment_jobs_distinct_audio(
    ui_server: tuple[str, object],
    song20: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    base, _ = ui_server
    stub = _StubGen()
    _install_stub(monkeypatch, stub)
    track_id = _upload_track(base, song20)

    bodies: list[bytes] = []
    for start, end in ((2.0, 10.0), (10.0, 18.0)):
        status, created = _generate(base, track_id, start, end)
        assert status == 202, created
        job_id = created["job_id"]
        assert isinstance(job_id, str)
        job = _wait_job(base, job_id)
        assert job["status"] == "done", job
        status, _, body = _request(base + str(job["result_url"]))
        assert status == 200
        bodies.append(body)
    assert hashlib.sha256(bodies[0]).hexdigest() != hashlib.sha256(bodies[1]).hexdigest()
    assert stub.calls == [(2.0, 10.0), (10.0, 18.0)]


@pytest.mark.parametrize("start,end", [(10.0, 5.0), (0.0, 7.0), (0.0, 21.0), (15.0, 15.0)])
def test_job_invalid_segment_400_render_not_called(
    ui_server: tuple[str, object],
    song20: Path,
    monkeypatch: MonkeyPatch,
    start: float,
    end: float,
) -> None:
    base, _ = ui_server
    stub = _StubGen()
    _install_stub(monkeypatch, stub)
    track_id = _upload_track(base, song20)

    status, payload = _generate(base, track_id, start, end)

    assert status == 400
    assert "error" in payload
    assert stub.calls == []


def test_unknown_ids_404(ui_server: tuple[str, object], monkeypatch: MonkeyPatch) -> None:
    base, _ = ui_server
    _install_stub(monkeypatch, _StubGen())
    for url in ("/api/tracks/nope/audio", "/api/jobs/nope", "/api/jobs/nope/result.wav"):
        status, _, _ = _request(base + url)
        assert status == 404, url
    status, _ = _generate(base, "nope", 0.0, 10.0)
    assert status == 404


def test_second_job_while_running_is_409(
    ui_server: tuple[str, object],
    song20: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    base, _ = ui_server
    stub = _StubGen()
    stub.block = True
    stub.release.clear()
    _install_stub(monkeypatch, stub)
    track_id = _upload_track(base, song20)
    try:
        status, created = _generate(base, track_id, 2.0, 10.0)
        assert status == 202, created
        assert stub.started.wait(timeout=5)
        status, payload = _generate(base, track_id, 10.0, 18.0)
        assert status == 409, payload
    finally:
        stub.release.set()
    job_id = created["job_id"]
    assert isinstance(job_id, str)
    assert _wait_job(base, job_id)["status"] == "done"
