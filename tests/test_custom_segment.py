"""User-segment path: staged reference fragment -> plan -> render.

Synthetic runtime audio only; transcription is stubbed at the
``musso.single`` import seam (one real-model gate at the end). The
on-disk sidecar must stay untouched by custom prepares.
"""

import hashlib
import io
import wave
from pathlib import Path
from typing import TextIO

import numpy as np
import pytest
from _pytest.monkeypatch import MonkeyPatch
from helpers import LOOP_TARGET_ENV, write_melody_wav

import musso.single as single
from musso.cache import by_pcm_hash_dir, cache_dir
from musso.single import SingleTrackError, prepare_track, run_single_track
from musso.transcription import NoteEvent, Transcription

_RATE = 22050


@pytest.fixture(autouse=True)
def _short_loops(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv(LOOP_TARGET_ENV, "8")


@pytest.fixture(autouse=True)
def cache_dir_fixture(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(cache))
    return cache


def _song40(path: Path, *, chords: bool = True) -> Path:
    """40 s: chord bed + melody region A (0-8 s, midi 60), region B (20-28 s, midi 67)."""
    notes: list[tuple[float, float, int]] = []
    if chords:
        for bar in range(20):
            for midi in (45, 57, 60, 64):
                notes.append((2.0 * bar, 2.0 * bar + 2.0, midi))
    for index in range(16):
        notes.append((0.5 * index, 0.5 * index + 0.45, 60))
    for index in range(16):
        notes.append((20.0 + 0.5 * index, 20.0 + 0.5 * index + 0.45, 67))
    amplitude = 0.15 if chords else 0.5
    return write_melody_wav(path, notes, sample_rate=_RATE, amplitude=amplitude, total_seconds=40.0)


class _FakeTranscribe:
    """Returns fixed segment-local notes; records every chunk it sees."""

    def __init__(self, midi: int) -> None:
        self.midi = midi
        self.chunk_lengths: list[int] = []

    def __call__(self, chunk: np.ndarray, sr: int, report: object = None) -> Transcription:
        self.chunk_lengths.append(int(chunk.shape[0]))
        frames = int(chunk.shape[0] * 86 // sr)
        notes = (
            NoteEvent(start=0.5, duration=0.4, midi=self.midi, confidence=0.9),
            NoteEvent(start=1.5, duration=0.4, midi=self.midi, confidence=0.8),
            NoteEvent(start=2.5, duration=0.4, midi=self.midi, confidence=0.7),
        )
        return Transcription(
            notes=notes,
            posteriorgram=np.zeros((frames, 264), dtype=np.float32),
            note_frames=np.zeros((frames, 88), dtype=np.float32),
            onset_frames=np.zeros((frames, 88), dtype=np.float32),
            contour_f0=np.zeros((frames,), dtype=np.float32),
        )


def _no_rmvpe(chunk: np.ndarray, sr: int, report: TextIO | None = None) -> None:
    return None


def _no_transcribe(chunk: np.ndarray, sr: int, report: TextIO | None = None) -> None:
    return None


def _stub_transcribe(monkeypatch: MonkeyPatch, fake: _FakeTranscribe) -> None:
    monkeypatch.setattr(single, "transcribe", fake)
    monkeypatch.setattr(single, "transcribe_rmvpe", _no_rmvpe)


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        raw = wav.readframes(wav.getnframes())
    return np.frombuffer(raw, dtype="<i2")


@pytest.mark.parametrize(
    "segment", [(-1.0, 10.0), (5.0, 5.0), (5.0, 41.0), (0.0, 7.0), (0.0, 33.0)]
)
def test_custom_segment_invalid_bounds(
    tmp_path: Path, monkeypatch: MonkeyPatch, segment: tuple[float, float]
) -> None:
    fake = _FakeTranscribe(67)
    _stub_transcribe(monkeypatch, fake)
    source = _song40(tmp_path / "song.wav")
    with pytest.raises(SingleTrackError):
        prepare_track(source, report=io.StringIO(), segment=segment)
    assert fake.chunk_lengths == []


def test_custom_segment_plan_identity(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    fake = _FakeTranscribe(67)
    _stub_transcribe(monkeypatch, fake)
    source = _song40(tmp_path / "song.wav")

    prepared = prepare_track(source, report=io.StringIO(), segment=(20.0, 28.0))

    assert fake.chunk_lengths == [8 * _RATE]
    assert (prepared.record.start_s, prepared.record.end_s) == (20.0, 28.0)
    assert prepared.record.source == "user"
    assert prepared.sidecar.segments[0] is prepared.record
    assert (prepared.schedule.segment.start_s, prepared.schedule.segment.end_s) == (20.0, 28.0)
    chosen = prepared.sidecar.chosen["chosen_segment"]
    assert isinstance(chosen, dict)
    assert (chosen["start_s"], chosen["end_s"]) == (20.0, 28.0)
    assert prepared.phrase.notes
    # postprocess octave-folds the line; pitch class is the invariant.
    assert all(note.midi % 12 == 67 % 12 for note in prepared.phrase.notes)
    assert all(0.0 <= note.start < 8.0 for note in prepared.phrase.notes)


def test_custom_segment_leaves_disk_sidecar_untouched(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    fake = _FakeTranscribe(60)
    _stub_transcribe(monkeypatch, fake)
    source = _song40(tmp_path / "song.wav")

    auto = prepare_track(source, report=io.StringIO())
    sidecar_file = by_pcm_hash_dir(cache_dir()) / f"{auto.pcm_hash}.json"
    before = sidecar_file.read_bytes()

    fake.midi = 67
    custom = prepare_track(source, report=io.StringIO(), segment=(20.0, 28.0))
    assert custom.record.start_s == 20.0
    assert sidecar_file.read_bytes() == before

    fake.midi = 60
    again = prepare_track(source, report=io.StringIO())
    assert (again.record.start_s, again.record.end_s) == (auto.record.start_s, auto.record.end_s)
    assert again.phrase.notes
    assert all(note.midi % 12 == 60 % 12 for note in again.phrase.notes)


def test_custom_segment_render_end_to_end(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    fake = _FakeTranscribe(67)
    _stub_transcribe(monkeypatch, fake)
    source = _song40(tmp_path / "song.wav")
    target = tmp_path / "out.wav"
    report = io.StringIO()

    result = run_single_track(source, target, report=report, segment=(20.0, 28.0), force=True)

    assert result == target
    pcm = _read_wav(target)
    assert pcm.size > 0
    assert np.any(pcm != 0)
    err = report.getvalue()
    assert "segment: 00:00:20" in err
    assert "whole file" not in err


def test_two_custom_segments_distinct_artifacts(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    fake = _FakeTranscribe(60)
    _stub_transcribe(monkeypatch, fake)
    source = _song40(tmp_path / "song.wav")
    out_a = tmp_path / "a.wav"
    out_b = tmp_path / "b.wav"

    run_single_track(source, out_a, report=io.StringIO(), segment=(0.0, 8.0), force=True)
    fake.midi = 67
    run_single_track(source, out_b, report=io.StringIO(), segment=(20.0, 28.0), force=True)

    hash_a = hashlib.sha256(out_a.read_bytes()).hexdigest()
    assert hashlib.sha256(out_b.read_bytes()).hexdigest() != hash_a
    wav_artifacts = sorted(by_pcm_hash_dir(cache_dir()).glob("*.wav"))
    assert len(wav_artifacts) == 2

    out_a2 = tmp_path / "a2.wav"
    run_single_track(source, out_a2, report=io.StringIO(), segment=(0.0, 8.0), force=True)
    assert hashlib.sha256(out_a2.read_bytes()).hexdigest() == hash_a


def test_custom_segment_degraded_without_transcription(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setattr(single, "transcribe", _no_transcribe)
    monkeypatch.setattr(single, "transcribe_rmvpe", _no_rmvpe)
    source = _song40(tmp_path / "song.wav")

    prepared = prepare_track(source, report=io.StringIO(), segment=(20.0, 28.0))

    assert prepared.phrase.notes == ()
    assert (prepared.record.start_s, prepared.record.end_s) == (20.0, 28.0)


@pytest.mark.model
@pytest.mark.gate
def test_custom_segment_real_transcription_region(tmp_path: Path) -> None:
    source = _song40(tmp_path / "melody.wav", chords=False)

    prepared = prepare_track(source, report=io.StringIO(), segment=(20.0, 28.0))

    assert prepared.phrase.notes
    pitch_classes = [note.midi % 12 for note in prepared.phrase.notes]
    assert pitch_classes.count(67 % 12) > len(pitch_classes) / 2
