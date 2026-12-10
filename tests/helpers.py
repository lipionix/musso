"""Shared test-fixture synthesis (F1).

Every later test synthesizes WAV fixtures through here — no per-test
ad-hoc generators, and writers only ever target test-owned paths
(typically pytest ``tmp_path``); never repo audio.
"""

import hashlib
import json
import os
import time
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from musso.constants import SAMPLE_RATE
from musso.plan import PlannedTrack
from musso.schedule import Gains, Key, Segment, SegmentSchedule, Slot, Tempo
from musso.transcription import NoteEvent

if TYPE_CHECKING:  # noqa: E402
    from musso.outputs import CollectionOutputs  # noqa: E402

SLOW_STAGE_ENV = "MUSSO_TEST_SLOW_STAGE"
LOOP_TARGET_ENV = "MUSSO_TEST_LOOP_TARGET_S"  # schedule._loop_durations_s twin (#164)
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


def write_pcm_wav(
    path: Path,
    samples: Sequence[float] | np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Write a mono int16 WAV from a 1-D float PCM array; return ``path``.

    Samples clip to [-1, 1] on write (via :func:`_write_wav`).
    """
    pcm = np.asarray(samples, dtype=np.float64)
    if pcm.ndim != 1:
        raise ValueError(f"samples must be 1-D mono, got shape {pcm.shape}")
    return _write_wav(path, pcm, sample_rate)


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


def _rich_tone(freq_hz: float, seconds: float, sample_rate: int, waveform: str) -> np.ndarray:
    """Harmonically rich tone (never a pure sine): saw/pulse harmonic stack."""
    count = int(round(seconds * sample_rate))
    t = np.arange(count, dtype=np.float64) / sample_rate
    phase = 2.0 * np.pi * freq_hz * t
    tone: np.ndarray
    if waveform == "saw":
        tone = sum((np.sin(k * phase) / k for k in range(1, 9)), np.zeros(count, dtype=np.float64))
    elif waveform == "pulse":
        tone = np.where((t * freq_hz) % 1.0 < 0.25, 1.0, -1.0 / 3.0)
    else:
        raise ValueError(f"waveform must be 'saw' or 'pulse', got {waveform!r}")
    peak = float(np.max(np.abs(tone))) if count else 0.0
    return tone / peak if peak > 0 else tone


def rich_melody_pcm(
    notes: Sequence[NoteSpec],
    sample_rate: int = 22050,
    waveform: str = "saw",
    amplitude: float = 0.5,
    total_seconds: float | None = None,
) -> np.ndarray:
    """Float32 PCM of a harmonically rich melody from ``(start_s, end_s, midi)`` specs.

    Saw/pulse tones via :func:`_rich_tone` with a 5 ms attack and release
    ramps so note onsets stay clean for the transcription fixture.
    """
    if total_seconds is None:
        total_seconds = max((end for _, end, _ in notes), default=0.0)
    samples = np.zeros(int(round(total_seconds * sample_rate)), dtype=np.float64)
    for start_s, end_s, midi in notes:
        start = int(round(start_s * sample_rate))
        tone = _rich_tone(midi_to_freq(midi), end_s - start_s, sample_rate, waveform) * amplitude
        attack = min(tone.shape[0], int(round(0.005 * sample_rate)))
        release = min(tone.shape[0], int(round(0.02 * sample_rate)))
        if attack > 1:
            tone[:attack] *= np.linspace(0.0, 1.0, attack)
        if release > 1:
            tone[-release:] *= np.linspace(1.0, 0.0, release)
        samples[start : start + tone.shape[0]] += tone[: samples.shape[0] - start]
    return samples.astype(np.float32)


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


# --- exact-duplicate pure helpers shared across test modules ----------------


def iou(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    """Intersection-over-union of two time spans (0.0 when union is empty)."""
    overlap = max(0.0, min(end_a, end_b) - max(start_a, start_b))
    union = max(end_a, end_b) - min(start_a, start_b)
    return overlap / union if union > 0.0 else 0.0


def phase_error(phase_s: float, expected_s: float, bpm: float) -> float:
    """Signed distance from ``phase_s`` to ``expected_s`` on a 4/4 bar grid."""
    bar_s = 4.0 * 60.0 / bpm
    return (phase_s - expected_s + bar_s / 2.0) % bar_s - bar_s / 2.0


def chord_pcm(
    notes: Sequence[tuple[int, float]],
    seconds: float,
    sample_rate: int = 22050,
) -> np.ndarray:
    """Float32 PCM of weighted sine partials: ``(midi, weight)`` per note."""
    count = int(round(seconds * sample_rate))
    t = np.arange(count, dtype=np.float64) / sample_rate
    samples = np.zeros(count, dtype=np.float64)
    for midi, weight in notes:
        samples += weight * np.sin(2.0 * np.pi * midi_to_freq(midi) * t)
    return samples.astype(np.float32)


def note_event(start: float, duration: float, midi: int, confidence: float = 0.9) -> NoteEvent:
    """``NoteEvent`` shorthand with the tests' usual 0.9 confidence."""
    return NoteEvent(start=start, duration=duration, midi=midi, confidence=confidence)


def pitch_class_f1(
    truth: Sequence[tuple[float, int]],
    predicted: Sequence[tuple[float, int]],
    tol_s: float = 0.05,
) -> tuple[float, float, float]:
    """Precision/recall/F1 for pitch-class note matching (mir_eval-style).

    ``truth``/``predicted`` are ``(start_s, midi)`` pairs. Greedy by truth
    onset (sorted); a prediction matches when its onset is within
    ``tol_s`` and pitch class (``midi % 12``) is equal. Register folded.
    Single canonical implementation (successor to tools/note_f1.py).
    """
    if not truth and not predicted:
        return (1.0, 1.0, 1.0)
    if not truth or not predicted:
        return (0.0, 0.0, 0.0)
    used = [False] * len(predicted)
    matches = 0
    for start_s, midi in sorted(truth):
        best_index: int | None = None
        best_dt = tol_s + 1e-9
        for index, (pred_start, pred_midi) in enumerate(predicted):
            if used[index] or pred_midi % 12 != midi % 12:
                continue
            dt = abs(pred_start - start_s)
            if dt <= tol_s + 1e-9 and (best_index is None or dt < best_dt):
                best_index = index
                best_dt = dt
        if best_index is not None:
            used[best_index] = True
            matches += 1
    precision = matches / len(predicted)
    recall = matches / len(truth)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return (precision, recall, f1)


# --- collection-outputs factories shared by the C4 suites (#165) --------------
# Supersets of the former per-file copies in test_outputs.py /
# test_collection_outputs.py (identical melody/bassline/keys; the schedule
# factory's repeats tiling covers both shapes).

C_MAJ = Key(0, "major")
G_MAJ = Key(7, "major")
F_MAJ = Key(5, "major")

MELODY: tuple[NoteEvent, ...] = (
    NoteEvent(0.0, 0.4, 72, 1.0),
    NoteEvent(0.5, 0.4, 74, 1.0),
    NoteEvent(1.0, 0.4, 76, 1.0),
    NoteEvent(1.5, 0.4, 79, 1.0),
    NoteEvent(3.5, 0.5, 79, 1.0),
)
BASSLINE: tuple[NoteEvent, ...] = (
    NoteEvent(0.5, 1.0, 48, 1.0),
    NoteEvent(2.5, 0.5, 43, 1.0),
)


def outputs_pcm_hash(tag: str) -> str:
    return hashlib.sha256(f"collection-outputs-{tag}".encode()).hexdigest()


def make_schedule(
    key: Key,
    *,
    tag: str,
    roots: tuple[int, int] = (0, 7),
    melody_source: str = "transcribed",
    harmony_source: str = "fitted",
    repeats: int = 1,
) -> SegmentSchedule:
    unit_bars, bars = 2, 2 * repeats
    melody = tuple(
        NoteEvent(n.start + 4.0 * unit, n.duration, n.midi, n.confidence)
        for unit in range(repeats)
        for n in MELODY
        if n.start + 4.0 * unit < 4.0 * repeats
    )
    return SegmentSchedule(
        pcm_hash=outputs_pcm_hash(tag),
        segment=Segment(0.0, 4.0 * repeats, False, 0),
        key=key,
        tempo=Tempo(unit_bars, 0.0, tempo_bpm=120.0),
        slots=tuple(Slot(i, 1, roots[i % 2], "major") for i in range(bars)),
        density_target=0.5,
        register_centre=69.0,
        melody=melody,
        bassline=BASSLINE,
        gains=Gains(pad=1.0, lead=0.4, bass=0.6, hiss=0.8),
        melody_source=melody_source,
        harmony_source=harmony_source,
        loop_repeats=repeats,
        sr=SAMPLE_RATE,
    )


def make_planned(
    input_index: int,
    schedule: SegmentSchedule,
    *,
    path: str | Path | None,
    fits: bool = True,
    reason: str | None = None,
    source_key: Key | None = None,
    shift_st: int = 0,
) -> PlannedTrack:
    return PlannedTrack(
        input_index=input_index,
        path=Path(path) if path is not None else None,
        schedule=schedule,
        source_key=source_key if source_key is not None else schedule.key,
        target_key=schedule.key,
        shift_st=shift_st,
        fits=fits,
        reason=reason,
    )


def read_wav_pcm(path: Path) -> tuple[np.ndarray, int]:
    """``(pcm int16 samples, sample_rate)`` of a mono 16-bit WAV."""
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        sr = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    return np.frombuffer(frames, dtype="<i2").copy(), sr


def read_manifest(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


def manifest_from_result(result: "CollectionOutputs") -> dict[str, object]:
    data = read_manifest(result.manifest_path)
    assert data == result.manifest
    return data


def manifest_tracks(manifest: dict[str, object]) -> list[dict[str, object]]:
    tracks = manifest["tracks"]
    assert isinstance(tracks, list)
    return [cast(dict[str, object], track) for track in cast(list[object], tracks)]


def manifest_sub(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return cast(dict[str, object], value)


def manifest_subs(value: object) -> list[dict[str, object]]:
    assert isinstance(value, list)
    return [cast(dict[str, object], v) for v in cast(list[object], value)]
