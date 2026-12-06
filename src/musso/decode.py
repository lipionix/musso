"""Decode-once pipe + PCM identity (F3, issue #11).

One ffmpeg invocation turns an input file into a mono float32 PCM stream
at 22050 Hz on stdout — no temp WAV, no second decoder. Identity is
``pcm_hash = sha256(f32le byte stream)`` (DESIGN H3), so retagging a
container without touching its samples yields the same identity.

Refusals (all :class:`DecodeError` subclasses): duration < 6 s
(:class:`DecodeTooShortError`), near-silence i.e. full-file RMS below
``SILENCE_RMS_DBFS`` (:class:`DecodeSilenceError`), and
corrupt/undecodable input (:class:`DecodeCorruptError`). Accepted PCM is
kept raw/untrimmed; the relative-energy trim in DESIGN applies to
analysis windows only, not here.

Peaks: per-20 ms-bucket ``(min, max)`` from the same PCM, returned as a
``float32`` array of shape ``(ceil(len(pcm) / PEAK_BUCKET_SAMPLES), 2)``
(≈ duration × 50 rows). F4 (#12) stores them inline in the sidecar
``peaks`` field.

Cache (interim layout, owned later by ``cache.py`` in #12/F4 — #13
refines it): ``decode_once`` stats the file and consults an index file
``decode-index.json`` in the cache dir mapping
``(abspath, size, mtime_ns) -> pcm_hash`` (+ probed duration). On an
index hit whose PCM cache file ``by-pcm-hash/<pcm_hash>.f32le`` exists
and verifies against the indexed hash, ffprobe+ffmpeg are skipped
entirely and the PCM comes from the cache file. On a miss (or a missing
or mismatching PCM cache file) the file is decoded, then both the PCM
cache file and the index are populated. Cache dir resolution:
``MUSSO_CACHE_DIR`` override, else ``$XDG_CACHE_HOME/musso``, else
``~/.cache/musso``.
"""

import hashlib
import json
import math
import os
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

import numpy as np

__all__ = [
    "MIN_DURATION_S",
    "PEAK_BUCKET_SAMPLES",
    "SAMPLE_RATE",
    "SILENCE_RMS_DBFS",
    "DecodeCorruptError",
    "DecodeError",
    "DecodeResult",
    "DecodeSilenceError",
    "DecodeTooShortError",
    "compute_peaks",
    "decode_once",
    "resolve_cache_dir",
]

SAMPLE_RATE = 22050
SILENCE_RMS_DBFS = -60.0
MIN_DURATION_S = 6.0
PEAK_BUCKET_SAMPLES = SAMPLE_RATE * 20 // 1000  # 441 samples = 20 ms

_INDEX_FILENAME = "decode-index.json"
_PCM_CACHE_DIRNAME = "by-pcm-hash"


class DecodeError(ValueError):
    """Base class for decode refusals/failures (no tracebacks upstream)."""


class DecodeTooShortError(DecodeError):
    """Input duration is below ``MIN_DURATION_S``."""


class DecodeSilenceError(DecodeError):
    """Full-file RMS is below ``SILENCE_RMS_DBFS`` (near-silence)."""


class DecodeCorruptError(DecodeError):
    """Input is corrupt/undecodable, or no PCM could be produced."""


@dataclass(frozen=True, eq=False)
class DecodeResult:
    """Result of one decode: identity, PCM, duration, and peaks."""

    pcm: np.ndarray
    pcm_hash: str
    duration_s: float
    peaks: np.ndarray
    sample_rate: int = SAMPLE_RATE
    path: str = ""


class _IndexEntry(TypedDict):
    path: str
    size: int
    mtime_ns: int
    pcm_hash: str
    duration_s: float


def resolve_cache_dir() -> Path:
    """Cache dir: ``MUSSO_CACHE_DIR``, else ``$XDG_CACHE_HOME/musso``,
    else ``~/.cache/musso``. Interim: ownership moves to cache.py in #12."""
    override = os.environ.get("MUSSO_CACHE_DIR", "")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    if xdg:
        return Path(xdg).expanduser() / "musso"
    return Path.home() / ".cache" / "musso"


def compute_peaks(pcm: np.ndarray) -> np.ndarray:
    """Min/max per 20 ms bucket (441 samples) over ``pcm``.

    Returns a ``float32`` array of shape ``(ceil(len(pcm)/441), 2)``;
    the last partial bucket covers the remaining samples. An empty
    input yields shape ``(0, 2)``.
    """
    count = -(-pcm.shape[0] // PEAK_BUCKET_SAMPLES) if pcm.shape[0] else 0
    peaks = np.empty((count, 2), dtype=np.float32)
    for index in range(count):
        start = index * PEAK_BUCKET_SAMPLES
        segment = pcm[start : start + PEAK_BUCKET_SAMPLES]
        peaks[index, 0] = np.min(segment)
        peaks[index, 1] = np.max(segment)
    return peaks


def _stderr_snippet(stderr: bytes) -> str:
    text = stderr.decode("utf-8", errors="replace").strip()
    return text[:300] if text else "(no stderr output)"


def _probe_duration_s(abspath: str) -> float:
    argv = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        abspath,
    ]
    try:
        proc = subprocess.run(argv, capture_output=True, check=False)
    except FileNotFoundError as exc:
        raise DecodeError("ffprobe not found on PATH (ffmpeg is required)") from exc
    except OSError as exc:
        raise DecodeError(f"failed to run ffprobe for {abspath}: {exc}") from exc
    if proc.returncode != 0:
        raise DecodeCorruptError(
            "corrupt or undecodable input: ffprobe failed "
            f"for {abspath}: {_stderr_snippet(proc.stderr)}"
        )
    duration_obj: object = None
    try:
        parsed: object = json.loads(proc.stdout.decode("utf-8"))
        if isinstance(parsed, dict):
            format_obj: object = cast(dict[str, object], parsed).get("format")
            if isinstance(format_obj, dict):
                duration_obj = cast(dict[str, object], format_obj).get("duration")
    except (UnicodeDecodeError, json.JSONDecodeError):
        duration_obj = None
    duration: float | None = None
    if isinstance(duration_obj, str):
        try:
            duration = float(duration_obj)
        except ValueError:
            duration = None
    elif isinstance(duration_obj, (int, float)) and not isinstance(duration_obj, bool):
        duration = float(duration_obj)
    if duration is None or not math.isfinite(duration) or duration < 0:
        raise DecodeCorruptError(
            f"corrupt or undecodable input: no usable duration from ffprobe for {abspath}"
        )
    return duration


def _decode_pcm_bytes(abspath: str) -> bytes:
    argv = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        abspath,
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-",
    ]
    try:
        proc = subprocess.run(argv, capture_output=True, check=False)
    except FileNotFoundError as exc:
        raise DecodeError("ffmpeg not found on PATH (ffmpeg is required)") from exc
    except OSError as exc:
        raise DecodeError(f"failed to run ffmpeg for {abspath}: {exc}") from exc
    if proc.returncode != 0 or not proc.stdout:
        raise DecodeCorruptError(
            "corrupt or undecodable input: ffmpeg failed "
            f"for {abspath}: {_stderr_snippet(proc.stderr)}"
        )
    return proc.stdout


def _rms_dbfs(pcm: np.ndarray) -> float:
    if pcm.size == 0:
        return float("-inf")
    values = pcm.astype(np.float64, copy=False)
    rms = float(np.sqrt(np.mean(values * values)))
    if rms <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(rms)


def _index_path(cache_dir: Path) -> Path:
    return cache_dir / _INDEX_FILENAME


def _pcm_cache_path(cache_dir: Path, pcm_hash: str) -> Path:
    return cache_dir / _PCM_CACHE_DIRNAME / f"{pcm_hash}.f32le"


def _load_index(cache_dir: Path) -> list[_IndexEntry]:
    index_path = _index_path(cache_dir)
    if not index_path.is_file():
        return []
    try:
        parsed: object = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return []
    if not isinstance(parsed, dict):
        return []
    entries_obj: object = cast(dict[str, object], parsed).get("entries")
    if not isinstance(entries_obj, list):
        return []
    entries: list[_IndexEntry] = []
    for item_obj in cast(list[object], entries_obj):
        if not isinstance(item_obj, dict):
            continue
        item_map = cast(dict[str, object], item_obj)
        path_obj: object = item_map.get("path")
        size_obj: object = item_map.get("size")
        mtime_obj: object = item_map.get("mtime_ns")
        hash_obj: object = item_map.get("pcm_hash")
        duration_obj: object = item_map.get("duration_s")
        if (
            isinstance(path_obj, str)
            and isinstance(size_obj, int)
            and not isinstance(size_obj, bool)
            and isinstance(mtime_obj, int)
            and not isinstance(mtime_obj, bool)
            and isinstance(hash_obj, str)
            and isinstance(duration_obj, (int, float))
            and not isinstance(duration_obj, bool)
        ):
            entries.append(
                _IndexEntry(
                    path=path_obj,
                    size=size_obj,
                    mtime_ns=mtime_obj,
                    pcm_hash=hash_obj,
                    duration_s=float(duration_obj),
                )
            )
    return entries


def _save_index(cache_dir: Path, entries: list[_IndexEntry]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {"entries": [dict(entry) for entry in entries]}
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    index_path = _index_path(cache_dir)
    tmp_path = index_path.with_name(index_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, index_path)


def _find_entry(
    entries: list[_IndexEntry], abspath: str, size: int, mtime_ns: int
) -> _IndexEntry | None:
    for entry in entries:
        if entry["path"] == abspath and entry["size"] == size and entry["mtime_ns"] == mtime_ns:
            return entry
    return None


def _load_cached_pcm(cache_dir: Path, entry: _IndexEntry) -> np.ndarray | None:
    pcm_path = _pcm_cache_path(cache_dir, entry["pcm_hash"])
    if not pcm_path.is_file():
        return None
    try:
        raw = pcm_path.read_bytes()
    except OSError:
        return None
    if not raw or len(raw) % 4 != 0 or hashlib.sha256(raw).hexdigest() != entry["pcm_hash"]:
        return None
    return np.array(np.frombuffer(raw, dtype="<f4"), dtype=np.float32, copy=True)


def _store_cache(
    cache_dir: Path,
    entries: list[_IndexEntry],
    entry: _IndexEntry,
    raw_pcm: bytes,
) -> None:
    try:
        pcm_path = _pcm_cache_path(cache_dir, entry["pcm_hash"])
        pcm_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = pcm_path.with_name(pcm_path.name + ".tmp")
        tmp_path.write_bytes(raw_pcm)
        os.replace(tmp_path, pcm_path)
        kept = [
            existing
            for existing in entries
            if not (
                existing["path"] == entry["path"]
                and existing["size"] == entry["size"]
                and existing["mtime_ns"] == entry["mtime_ns"]
            )
        ]
        kept.append(entry)
        _save_index(cache_dir, kept)
    except OSError as exc:
        raise DecodeError(f"failed to write decode cache in {cache_dir}: {exc}") from exc


def decode_once(
    path: str | Path,
    *,
    cache_dir: str | Path | None = None,
) -> DecodeResult:
    """Decode ``path`` once to mono float32 PCM at 22050 Hz.

    Consults/populates the cache described in the module docstring: an
    index hit with a verifying PCM cache file skips ffprobe+ffmpeg.
    Raises :class:`DecodeTooShortError`, :class:`DecodeSilenceError`,
    or :class:`DecodeCorruptError` (all :class:`DecodeError`) on refusal.
    """
    abspath = os.path.abspath(str(path))
    try:
        file_stat = os.stat(abspath)
    except OSError as exc:
        raise DecodeError(f"cannot stat input {abspath}: {exc.strerror or exc}") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise DecodeError(f"input is not a regular file: {abspath}")

    resolved_cache = Path(cache_dir) if cache_dir is not None else resolve_cache_dir()
    entries = _load_index(resolved_cache)
    entry = _find_entry(entries, abspath, file_stat.st_size, file_stat.st_mtime_ns)
    if entry is not None:
        cached_pcm = _load_cached_pcm(resolved_cache, entry)
        if cached_pcm is not None:
            return DecodeResult(
                pcm=cached_pcm,
                pcm_hash=entry["pcm_hash"],
                duration_s=entry["duration_s"],
                peaks=compute_peaks(cached_pcm),
                sample_rate=SAMPLE_RATE,
                path=abspath,
            )

    duration_s = _probe_duration_s(abspath)
    if duration_s < MIN_DURATION_S:
        raise DecodeTooShortError(
            f"input too short: {duration_s:.3f}s < {MIN_DURATION_S:.1f}s minimum ({abspath})"
        )

    raw_pcm = _decode_pcm_bytes(abspath)
    if len(raw_pcm) % 4 != 0:
        raise DecodeCorruptError(
            f"corrupt or undecodable input: ffmpeg produced {len(raw_pcm)} bytes, "
            f"not a multiple of 4, for {abspath}"
        )
    pcm = np.array(np.frombuffer(raw_pcm, dtype="<f4"), dtype=np.float32, copy=True)
    if pcm.size == 0:
        raise DecodeCorruptError(f"corrupt or undecodable input: no PCM decoded from {abspath}")

    rms_dbfs = _rms_dbfs(pcm)
    if rms_dbfs < SILENCE_RMS_DBFS:
        raise DecodeSilenceError(
            f"near-silence refused: full-file RMS {rms_dbfs:.1f} dBFS "
            f"< {SILENCE_RMS_DBFS:.1f} dBFS ({abspath})"
        )

    pcm_hash = hashlib.sha256(raw_pcm).hexdigest()
    _store_cache(
        resolved_cache,
        entries,
        _IndexEntry(
            path=abspath,
            size=file_stat.st_size,
            mtime_ns=file_stat.st_mtime_ns,
            pcm_hash=pcm_hash,
            duration_s=duration_s,
        ),
        raw_pcm,
    )
    return DecodeResult(
        pcm=pcm,
        pcm_hash=pcm_hash,
        duration_s=duration_s,
        peaks=compute_peaks(pcm),
        sample_rate=SAMPLE_RATE,
        path=abspath,
    )
