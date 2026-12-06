"""Shared test-fixture synthesis (F1).

Every later test synthesizes WAV fixtures through here — no per-test
ad-hoc generators, and writers only ever target test-owned paths
(typically pytest ``tmp_path``); never repo audio.
"""

import os
import time
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

SLOW_STAGE_ENV = "MUSSO_TEST_SLOW_STAGE"
DEFAULT_SAMPLE_RATE = 44100

# A melody note spec: (start_s, end_s, midi). Times are seconds from
# the start of the file; midi is a MIDI note number (69 = A4 = 440 Hz).
NoteSpec = tuple[float, float, int]


def midi_to_freq(midi: float) -> float:
    """Convert a MIDI note number to frequency in Hz."""
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def _sine(freq_hz: float, seconds: float, sample_rate: int, amplitude: float) -> np.ndarray:
    count = int(round(seconds * sample_rate))
    t = np.arange(count, dtype=np.float64) / sample_rate
    return amplitude * np.sin(2.0 * np.pi * freq_hz * t)


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return path


def write_tone_wav(
    path: Path,
    freq_hz: float = 440.0,
    seconds: float = 1.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    amplitude: float = 0.5,
) -> Path:
    """Write a mono int16 sine tone WAV; return ``path``."""
    return _write_wav(path, _sine(freq_hz, seconds, sample_rate, amplitude), sample_rate)


def write_chord_wav(
    path: Path,
    midis: Sequence[int],
    seconds: float = 1.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    amplitude: float = 0.5,
) -> Path:
    """Write a mono int16 chord WAV from MIDI notes; return ``path``.

    Each note gets ``amplitude / len(midis)`` so the mix cannot clip
    from summation alone.
    """
    if not midis:
        raise ValueError("midis must not be empty")
    per_note = amplitude / len(midis)
    samples = np.zeros(int(round(seconds * sample_rate)), dtype=np.float64)
    for midi in midis:
        samples += _sine(midi_to_freq(midi), seconds, sample_rate, per_note)
    return _write_wav(path, samples, sample_rate)


def write_melody_wav(
    path: Path,
    notes: Sequence[NoteSpec],
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    amplitude: float = 0.5,
    total_seconds: float | None = None,
) -> Path:
    """Write a mono int16 melody WAV from note specs; return ``path``.

    Each spec is ``(start_s, end_s, midi)``. Duration defaults to the
    latest note end. Overlapping notes sum (clipped on write).
    """
    if total_seconds is None:
        total_seconds = max((end for _, end, _ in notes), default=0.0)
    samples = np.zeros(int(round(total_seconds * sample_rate)), dtype=np.float64)
    for start_s, end_s, midi in notes:
        start = int(round(start_s * sample_rate))
        tone = _sine(midi_to_freq(midi), end_s - start_s, sample_rate, amplitude)
        samples[start : start + tone.shape[0]] += tone[: samples.shape[0] - start]
    return _write_wav(path, samples, sample_rate)


def apply_slow_stage_hook() -> float:
    """Sleep for ``MUSSO_TEST_SLOW_STAGE`` seconds if set, else no-op.

    Returns the seconds slept (0.0 when unset/empty/zero). For the
    later C6 kill test: set the env var to a float number of seconds
    to make a stage artificially slow. Raises ``ValueError`` on a
    non-numeric value so typos fail loudly.
    """
    raw = os.environ.get(SLOW_STAGE_ENV, "").strip()
    if not raw:
        return 0.0
    seconds = float(raw)
    if seconds > 0:
        time.sleep(seconds)
    return max(seconds, 0.0)
