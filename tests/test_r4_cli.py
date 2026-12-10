"""R4 (#46): single-track CLI thin slice end-to-end.

Runtime-generated synthetic audio in ``tmp_path`` only (never committed);
the decode/sidecar/artifact cache is redirected there too. Assertions
target plumbing + the DESIGN gates (refusals, stderr report, hook label,
cache-hit rerun), never musical quality.
"""

import hashlib
import os
import re
import statistics
import time
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from _pytest.monkeypatch import MonkeyPatch
from helpers import LOOP_TARGET_ENV, write_melody_wav, write_tone_wav

from musso.cli import main
from musso.loudness import measure_loudness

_RATE = 22050


@pytest.fixture(autouse=True)
def _short_loops(monkeypatch: MonkeyPatch, request: pytest.FixtureRequest) -> None:
    # 8 s loop target instead of 64 s: assertions here are loop-length
    # relative (plumbing, rung suffixes, cache-hit byte identity);
    # full-length renders dominated suite wall time (#164). The clean-path
    # test pins the production 32 s loop floor itself, so it stays exempt.
    if request.node.name == "test_clean_path_report_and_metrics":
        return
    monkeypatch.setenv(LOOP_TARGET_ENV, "8")


def _song10(path: Path) -> Path:
    """10 s chord bed + melody (whole-file segment, <32 s)."""
    notes: list[tuple[float, float, int]] = []
    chords = ((45, 57, 60, 64), (41, 53, 57, 60), (43, 55, 59, 62), (45, 57, 60, 64))
    for bar, chord in enumerate(chords):
        for midi in chord:
            notes.append((2.0 * bar, 2.0 * bar + 2.0, midi))
    for index, midi in enumerate((69, 72, 74, 72, 69, 67, 69, 72)):
        notes.append((0.5 * index, 0.5 * index + 0.45, midi))
    return write_melody_wav(path, notes, sample_rate=_RATE, amplitude=0.15, total_seconds=10.0)


def _song30(path: Path) -> Path:
    """30 s chord bed + melody (the cache-gate fixture duration, #46)."""
    notes: list[tuple[float, float, int]] = []
    chords = (
        (45, 57, 60, 64),
        (41, 53, 57, 60),
        (43, 55, 59, 62),
        (45, 57, 60, 64),
        (48, 55, 60, 64),
    )
    melody = (69, 72, 74, 72, 69, 67, 69, 72)
    for rep in range(3):
        base = rep * 10.0
        for bar, chord in enumerate(chords):
            for midi in chord:
                notes.append((base + 2.0 * bar, base + 2.0 * bar + 2.0, midi))
        for index, midi in enumerate(melody):
            notes.append((base + 0.5 * index, base + 0.5 * index + 0.45, midi))
    return write_melody_wav(path, notes, sample_rate=_RATE, amplitude=0.15, total_seconds=30.0)


def _noise10(path: Path) -> Path:
    """Seeded noise bursts + random short tones: no pitched line -> low rung."""
    rng = np.random.default_rng(7)
    sig = np.zeros(_RATE * 10)
    for t0 in np.arange(0.0, 10.0, 0.37):
        start = int(t0 * _RATE)
        count = min(int(0.08 * _RATE), sig.shape[0] - start)
        envelope = np.exp(-np.arange(count) / (0.02 * _RATE))
        sig[start : start + count] += 0.3 * rng.standard_normal(count) * envelope
        freq = float(rng.uniform(200.0, 3000.0))
        tone = np.sin(2.0 * np.pi * freq * np.arange(count) / _RATE)
        sig[start : start + count] += 0.2 * tone * envelope
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(_RATE)
        wav.writeframes(pcm.tobytes())
    return path


def _read_wav(path: Path) -> tuple[np.ndarray, int, int, int]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.getnframes()
        pcm = np.frombuffer(wav.readframes(frames), dtype="<i2")
    return pcm, channels, width, rate


@pytest.fixture(autouse=True)
def cache_dir(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(cache))
    return cache


def test_clean_path_report_and_metrics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = _song10(tmp_path / "song.wav")
    target = tmp_path / "out.wav"

    assert main([str(source), "-o", str(target)]) == 0

    captured = capsys.readouterr()
    assert captured.out.strip() == str(target)
    err = captured.err
    assert "segment: 00:00:00" in err and "(0.00-10.00 s, whole file)" in err
    assert "transpose: +0 st" in err
    assert "grid melody=" in err and "rung=" in err
    assert "hook sketch" in err
    assert "seam passed=True" in err
    assert "Traceback" not in err

    pcm, channels, width, rate = _read_wav(target)
    assert (channels, width, rate) == (1, 2, _RATE)
    samples = pcm.astype(np.float64)
    assert np.all(np.isfinite(samples))
    assert np.any(pcm != 0)
    duration_s = pcm.shape[0] / rate
    assert duration_s >= 32.0  # loop floor (DESIGN C-22)
    measured = measure_loudness(samples / 32767.0, rate)
    assert measured.true_peak_dbfs <= -1.0
    assert abs(measured.integrated_lufs - (-18.0)) <= 1.0


def test_recovery_line_matches_effective_rung(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _song10(tmp_path / "song.wav")
    assert main([str(source), "-o", str(tmp_path / "out.wav")]) == 0
    err = capsys.readouterr().err
    match = re.search(r"rung: (L[012])\b", err)
    assert match is not None
    effective = match.group(1)
    expect_recovery = effective != "L2" or "recall low" in err or "low tempo confidence" in err
    assert ("re-run on a trimmed copy containing the hook" in err) == expect_recovery


def test_recovery_line_on_low_rung(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = _noise10(tmp_path / "noise.wav")
    assert main([str(source), "-o", str(tmp_path / "out.wav")]) == 0
    err = capsys.readouterr().err
    assert "rung=L1" in err or "rung=L0" in err
    assert (
        "re-run on a trimmed copy containing the hook (00:00:00–00:00:10) "
        "for a different segment" in err
    )
    assert "hook sketch" in err


def test_default_output_name_carries_rung_suffix(
    tmp_path: Path, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _song10(tmp_path / "song.wav")
    monkeypatch.chdir(tmp_path)

    assert main([str(source)]) == 0

    captured = capsys.readouterr()
    written = Path(captured.out.strip())
    assert written.parent == tmp_path
    assert written.name.startswith("song.musso")
    assert written.name.endswith(".wav")
    assert written.is_file()
    match = re.search(r"rung: (L[012])\b", captured.err)
    assert match is not None
    rung = match.group(1)
    expected_suffix = "" if rung == "L2" else f"-{rung}"
    assert written.name == f"song.musso{expected_suffix}.wav"


def _short_tone(path: Path) -> Path:
    return write_tone_wav(path, 440.0, 3.0, _RATE, 0.5)


def _silent_tone(path: Path) -> Path:
    return write_tone_wav(path, 440.0, 10.0, _RATE, 0.0)


@pytest.mark.parametrize(
    ("kind", "make", "needle"),
    [
        ("short", _short_tone, "too short"),
        ("silent", _silent_tone, "silence"),
    ],
)
def test_refuses_short_or_silent(
    kind: str,
    make: Callable[[Path], Path],
    needle: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = make(tmp_path / f"{kind}.wav")
    target = tmp_path / "out.wav"

    assert main([str(source), "-o", str(target)]) == 1

    captured = capsys.readouterr()
    assert captured.out.strip() == ""
    assert needle in captured.err
    assert "Traceback" not in captured.err
    assert not target.exists()


def test_refuses_corrupt(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "bad.wav"
    source.write_bytes(b"not audio at all" * 100)
    target = tmp_path / "out.wav"

    assert main([str(source), "-o", str(target)]) == 1

    captured = capsys.readouterr()
    assert captured.out.strip() == ""
    assert "corrupt" in captured.err
    assert "Traceback" not in captured.err
    assert not target.exists()


def test_cache_rerun_identical_file(
    tmp_path: Path, cache_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _song10(tmp_path / "song.wav")
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"

    assert main([str(source), "-o", str(first)]) == 0
    capsys.readouterr()
    assert main([str(source), "-o", str(second)]) == 0
    err = capsys.readouterr().err

    assert "cache: sidecar hit" in err
    assert (
        hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()
    )
    cached = list((cache_dir / "by-pcm-hash").glob("*"))
    assert any(p.suffix == ".json" for p in cached)  # sidecar
    assert any(p.suffix == ".f32le" for p in cached)  # decoded PCM cache
    assert any(p.suffix == ".wav" for p in cached)  # rendered artifact cache


def _at_or_above_p01_floor() -> bool:
    """DESIGN hardware floor: >=6 cores, >=16 GiB RAM class."""
    if (os.cpu_count() or 0) < 6:
        return False
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                kib = int(line.split()[1])
                return kib >= 16 * 1024 * 1024
    except (OSError, ValueError, IndexError):
        return False
    return False


def test_cache_hit_timing_gate_30s(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Cache-hit gate (DESIGN R4 row): rerun median-of-3 <10% of cold
    median-of-3 on the same 30 s fixture; record-only below the P0.1 floor
    (medians printed either way)."""
    source = _song30(tmp_path / "song30.wav")

    def timed(cache: Path, out: Path) -> float:
        monkeypatch.setenv("MUSSO_CACHE_DIR", str(cache))
        start = time.perf_counter()
        assert main([str(source), "-o", str(out)]) == 0
        return time.perf_counter() - start

    cold = [timed(tmp_path / f"cold-cache-{i}", tmp_path / f"cold-{i}.wav") for i in range(3)]
    warm_cache = tmp_path / "warm-cache"
    timed(warm_cache, tmp_path / "warmup.wav")  # populate; excluded from median
    warm_times = [timed(warm_cache, tmp_path / f"warm-{i}.wav") for i in range(3)]
    cold_median = statistics.median(cold)
    warm_median = statistics.median(warm_times)
    print(
        f"cache gate: cold median-of-3={cold_median:.3f}s "
        f"warm median-of-3={warm_median:.3f}s ratio={warm_median / cold_median:.4f} "
        f"at_or_above_floor={_at_or_above_p01_floor()}"
    )
    assert warm_median < cold_median
    if _at_or_above_p01_floor():
        assert warm_median < 0.10 * cold_median
