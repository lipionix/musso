"""V0 audible vertical slice (issue #106): CLI end-to-end preview.

The fixture is generated in-code into ``tmp_path``; the decode cache is
redirected there too. Assertions target plumbing (format, duration,
audibility, determinism, exit codes), never musical quality.
"""

import hashlib
import wave
from pathlib import Path

import numpy as np
import pytest
from _pytest.monkeypatch import MonkeyPatch
from helpers import write_melody_wav

from musso.cli import main

# V0 internals are tested directly to pin the pad/lead length invariant.
from musso.preview import (  # pyright: ignore[reportPrivateUsage]
    SR,
    _arpeggio,  # pyright: ignore[reportPrivateUsage]
    _chord_midis,  # pyright: ignore[reportPrivateUsage]
    _lead_voice,  # pyright: ignore[reportPrivateUsage]
    _render_pad,  # pyright: ignore[reportPrivateUsage]
)

_FIXTURE_RATE = 22050


def _generated_song(path: Path) -> Path:
    """10 s chord bed + melody, int16 mono WAV via the shared helper."""
    notes: list[tuple[float, float, int]] = []
    chords = ((45, 57, 60, 64), (41, 53, 57, 60), (43, 55, 59, 62), (45, 57, 60, 64))
    for bar, chord in enumerate(chords):
        start = 2.0 * bar
        for midi in chord:
            notes.append((start, start + 2.0, midi))
    for index, midi in enumerate((69, 72, 74, 72, 69, 67, 69, 72)):
        start = 0.5 * index
        notes.append((start, start + 0.45, midi))
    return write_melody_wav(
        path, notes, sample_rate=_FIXTURE_RATE, amplitude=0.15, total_seconds=10.0
    )


def _read_wav(path: Path) -> tuple[np.ndarray, int, int, int, int]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.getnframes()
        pcm = np.frombuffer(wav.readframes(frames), dtype="<i2")
    return pcm, channels, width, rate, frames


@pytest.fixture(autouse=True)
def cache_dir(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(cache))
    return cache


def test_renders_audible_preview(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = _generated_song(tmp_path / "song.wav")
    target = tmp_path / "preview.wav"

    assert main([str(source), "-o", str(target)]) == 0

    captured = capsys.readouterr()
    assert captured.out.strip() == str(target)
    for needle in ("segment:", "tonic:", "tempo:", "loop:", "output:"):
        assert needle in captured.err

    pcm, channels, width, rate, frames = _read_wav(target)
    assert channels == 1
    assert width == 2
    assert rate == SR == 22050
    # R4 (#46) replaced the V0 preview as the CLI default path: the loop is
    # now units repeated to >=32 s (closest to 64 s, DESIGN C-22), not the
    # preview's 8-16 s excerpt. preview.py itself is untouched (#106 gate).
    assert 32.0 <= frames / rate <= 128.0
    assert np.all(np.isfinite(pcm.astype(np.float64)))
    assert np.any(pcm != 0)
    peak = int(np.max(np.abs(pcm.astype(np.int32))))
    assert 1000 < peak < 32767  # audible, not full-scale clipping


def test_render_is_deterministic(tmp_path: Path) -> None:
    source = _generated_song(tmp_path / "song.wav")
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"

    assert main([str(source), "-o", str(first)]) == 0
    assert main([str(source), "-o", str(second)]) == 0
    assert (
        hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()
    )


def test_usage_errors_for_zero_inputs_and_output_flag(tmp_path: Path) -> None:
    # C5 (#51) supersedes the R4 exactly-one-input usage error: two
    # plain inputs now dispatch (deduped here), but -o with >= 2
    # INPUTS remains a usage error at parse time.
    source = _generated_song(tmp_path / "song.wav")
    out = tmp_path / "out.wav"
    assert main([]) == 2
    assert main([str(source), str(source), "-o", str(out)]) == 2
    assert not out.exists()


def test_existing_output_requires_force(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = _generated_song(tmp_path / "song.wav")
    target = tmp_path / "preview.wav"
    target.write_bytes(b"occupied")

    assert main([str(source), "-o", str(target)]) == 1
    assert "exists" in capsys.readouterr().err
    assert main([str(source), "-o", str(target), "-f"]) == 0
    _, channels, width, rate, frames = _read_wav(target)
    assert (channels, width, rate) == (1, 2, SR)
    assert frames > 0


@pytest.mark.parametrize("bar_s", [1.5, 1.7033333333, 2.0083333333, 3.7])
def test_pad_and_lead_buffers_share_one_length(bar_s: float) -> None:
    """Fractional bar sample counts must not desync pad and lead buffers."""
    chords = _chord_midis(0, "major")
    pad = np.tile(_render_pad(chords, bar_s), 2)
    total_samples = pad.shape[0]
    lead = _lead_voice(_arpeggio(chords, bar_s, total_samples / SR), total_samples)
    assert lead.shape == pad.shape
    assert (pad + lead).shape == pad.shape
