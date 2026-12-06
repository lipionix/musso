"""Tests for decode-once pipe + PCM identity (F3, issue #11).

WAV fixtures are synthesized in-code via tests/helpers.py into
tmp_path; the decode cache is redirected into tmp_path via
MUSSO_CACHE_DIR for every test.
"""

import hashlib
import json
import math
import os
import struct
import wave
from pathlib import Path

import numpy as np
import pytest
from _pytest.monkeypatch import MonkeyPatch
from helpers import write_tone_wav

from musso.decode import (
    PEAK_BUCKET_SAMPLES,
    SAMPLE_RATE,
    DecodeCorruptError,
    DecodeError,
    DecodeSilenceError,
    DecodeTooShortError,
    decode_once,
    resolve_cache_dir,
)


@pytest.fixture(autouse=True)
def cache_dir(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(cache))
    return cache


def _wav_pcm_bytes(path: Path) -> bytes:
    """Raw PCM payload of the WAV ``data`` chunk."""
    raw = path.read_bytes()
    (riff,) = struct.unpack("<I", raw[4:8])
    assert riff <= len(raw) - 8
    offset = 12
    while offset + 8 <= len(raw):
        chunk_id = raw[offset : offset + 4]
        chunk_size = struct.unpack("<I", raw[offset + 4 : offset + 8])[0]
        payload_start = offset + 8
        if chunk_id == b"data":
            return raw[payload_start : payload_start + chunk_size]
        offset = payload_start + chunk_size + (chunk_size % 2)
    raise AssertionError(f"no data chunk in {path}")


def _wav_rms_dbfs(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        frames = wav.readframes(wav.getnframes())
        width = wav.getsampwidth()
    assert width == 2
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    return 20.0 * math.log10(rms)


def _append_metadata_chunk(original: bytes, payload: bytes) -> bytes:
    """Append a valid LIST metadata RIFF chunk without touching PCM bytes.

    Updates the RIFF size to cover the new chunk; every other byte of
    the original file (including the whole data chunk) is unchanged.
    """
    chunk = b"LIST" + struct.pack("<I", len(payload)) + payload
    if len(payload) % 2:
        chunk += b"\x00"
    retagged = bytearray(original)
    struct.pack_into("<I", retagged, 4, len(original) - 8 + len(chunk))
    return bytes(retagged) + chunk


def test_decode_twice_identical_hash(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    src = write_tone_wav(tmp_path / "tone.wav", seconds=7.0, sample_rate=SAMPLE_RATE)

    first = decode_once(src)
    assert first.pcm.dtype == np.float32
    assert first.sample_rate == SAMPLE_RATE
    assert first.duration_s == pytest.approx(7.0, abs=0.1)
    assert first.pcm_hash == hashlib.sha256(first.pcm.tobytes()).hexdigest()

    # Fresh cache dir forces a real second decode: hashes must match.
    fresh_cache = tmp_path / "cache-fresh"
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(fresh_cache))
    second = decode_once(src)
    assert second.pcm_hash == first.pcm_hash
    np.testing.assert_array_equal(second.pcm, first.pcm)


def test_retagged_copy_same_pcm_hash(tmp_path: Path) -> None:
    src = write_tone_wav(tmp_path / "tone.wav", seconds=7.0, sample_rate=SAMPLE_RATE)
    original_bytes = src.read_bytes()
    original_pcm = _wav_pcm_bytes(src)

    retagged = tmp_path / "tone-retagged.wav"
    retagged.write_bytes(_append_metadata_chunk(original_bytes, b"INAMmusso-test-tag"))
    # Fixture invariant: PCM bytes unchanged, only RIFF size + appended chunk.
    assert _wav_pcm_bytes(retagged) == original_pcm
    assert retagged.read_bytes()[8 : len(original_bytes)] == original_bytes[8:]
    assert len(retagged.read_bytes()) > len(original_bytes)

    assert decode_once(retagged).pcm_hash == decode_once(src).pcm_hash


def test_too_short_refused(tmp_path: Path) -> None:
    src = write_tone_wav(tmp_path / "short.wav", seconds=3.0, sample_rate=SAMPLE_RATE)
    with pytest.raises(DecodeTooShortError, match="too short"):
        decode_once(src)
    with pytest.raises(DecodeError, match="too short"):
        decode_once(src)


def test_silent_refused(tmp_path: Path) -> None:
    # Sine whose RMS is -70 dBFS: amplitude = sqrt(2) * 10^(-70/20).
    amplitude = math.sqrt(2.0) * 10.0 ** (-70.0 / 20.0)
    src = write_tone_wav(
        tmp_path / "silent.wav",
        seconds=7.0,
        sample_rate=SAMPLE_RATE,
        amplitude=amplitude,
    )
    fixture_rms_dbfs = _wav_rms_dbfs(src)
    assert fixture_rms_dbfs == pytest.approx(-70.0, abs=2.0)
    assert fixture_rms_dbfs < -60.0
    with pytest.raises(DecodeSilenceError, match="near-silence"):
        decode_once(src)


def test_corrupt_refused(tmp_path: Path) -> None:
    src = tmp_path / "garbage.wav"
    src.write_bytes(b"this is not a wav file at all" * 64)
    with pytest.raises(DecodeCorruptError, match="corrupt or undecodable"):
        decode_once(src)


def test_missing_input_refused(tmp_path: Path) -> None:
    with pytest.raises(DecodeError, match="cannot stat input"):
        decode_once(tmp_path / "does-not-exist.wav")


def test_peaks_match_numpy_per_bucket(tmp_path: Path) -> None:
    src = write_tone_wav(tmp_path / "tone.wav", seconds=7.021, sample_rate=SAMPLE_RATE)
    result = decode_once(src)

    expected_count = -(-result.pcm.shape[0] // PEAK_BUCKET_SAMPLES)
    assert result.peaks.shape == (expected_count, 2)
    assert result.peaks.dtype == np.float32
    assert abs(expected_count - result.duration_s * 50) <= 1

    expected = np.empty((expected_count, 2), dtype=np.float64)
    for index in range(expected_count):
        segment = result.pcm[index * PEAK_BUCKET_SAMPLES : (index + 1) * PEAK_BUCKET_SAMPLES]
        expected[index, 0] = np.min(segment)
        expected[index, 1] = np.max(segment)
    np.testing.assert_allclose(result.peaks, expected, atol=1e-6)


def test_index_hit_skips_ffmpeg(tmp_path: Path, cache_dir: Path, monkeypatch: MonkeyPatch) -> None:
    src = write_tone_wav(tmp_path / "tone.wav", seconds=7.0, sample_rate=SAMPLE_RATE)
    first = decode_once(src)

    index_path = cache_dir / "decode-index.json"
    assert index_path.is_file()
    index = json.loads(index_path.read_text(encoding="utf-8"))
    entries = index["entries"]
    assert len(entries) == 1
    entry = entries[0]
    file_stat = src.stat()
    assert entry["path"] == os.path.abspath(str(src))
    assert entry["size"] == file_stat.st_size
    assert entry["mtime_ns"] == file_stat.st_mtime_ns
    assert entry["pcm_hash"] == first.pcm_hash

    pcm_cache_path = cache_dir / "by-pcm-hash" / f"{first.pcm_hash}.f32le"
    assert pcm_cache_path.is_file()
    assert pcm_cache_path.read_bytes() == first.pcm.tobytes()

    # No ffmpeg/ffprobe on PATH: the index + PCM cache hit must still succeed.
    empty_bin = tmp_path / "no-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    second = decode_once(src)
    assert second.pcm_hash == first.pcm_hash
    assert second.duration_s == first.duration_s
    np.testing.assert_array_equal(second.pcm, first.pcm)
    np.testing.assert_array_equal(second.peaks, first.peaks)


def test_dash_leading_filename(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    write_tone_wav(tmp_path / "-tone.wav", seconds=7.0, sample_rate=SAMPLE_RATE)
    monkeypatch.chdir(tmp_path)
    result = decode_once("-tone.wav")
    assert result.pcm_hash


def test_resolve_cache_dir_prefers_xdg(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.delenv("MUSSO_CACHE_DIR")
    xdg = tmp_path / "xdg-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert resolve_cache_dir() == xdg / "musso"
