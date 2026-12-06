"""A4b tempo refinement from transcription note onsets (issue #20)."""

import logging
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from musso.analysis import (
    SAMPLE_RATE,
    estimate_tempo_from_pcm,
    refine_tempo,
    store_refined_tempo,
)
from musso.sidecar import FIELD_REGISTRY, Segment, Sidecar, SidecarValidationError
from musso.transcription import NoteEvent, Transcription

SR = SAMPLE_RATE
TRUE_BPM = 126.0
TRUE_PHASE_S = 0.3
SECONDS = 16.0


def _clicks(
    bpm: float,
    *,
    seconds: float = SECONDS,
    phase: float = TRUE_PHASE_S,
    amp: float = 1.0,
    accent: bool = False,
) -> np.ndarray:
    """Short percussive bursts on the beat (unpitched: BP emits no notes)."""
    count = int(round(seconds * SR))
    samples = np.zeros(count, dtype=np.float64)
    period = 60.0 / bpm
    dur = int(round(0.05 * SR))
    burst_t = np.arange(dur, dtype=np.float64) / SR
    burst = np.sin(2.0 * np.pi * 880.0 * burst_t) * np.exp(-burst_t / 0.015) * 0.8 * amp
    t = phase
    index = 0
    while t < seconds:
        start = int(round(t * SR))
        stop = min(count, start + dur)
        if stop > start:
            samples[start:stop] += burst[: stop - start] * (
                1.0 if not accent or index % 4 == 0 else 0.45
            )
        t += period
        index += 1
    return samples.astype(np.float32)


def _melody_pcm(amp: float = 0.12) -> np.ndarray:
    """Quiet pitched tones on every 126 bpm beat (what BP transcribes)."""
    samples = np.zeros(int(round(SECONDS * SR)), dtype=np.float64)
    dur = int(round(0.45 * SR))
    burst_t = np.arange(dur, dtype=np.float64) / SR
    envelope = np.exp(-burst_t / 0.18) * np.minimum(1.0, burst_t / 0.01)
    scale = (57, 60, 64, 67)
    t = TRUE_PHASE_S
    index = 0
    while t < SECONDS:
        freq = 440.0 * 2.0 ** ((scale[index % 4] - 69) / 12.0)
        tone = np.sin(2.0 * np.pi * freq * burst_t) * envelope * amp
        start = int(round(t * SR))
        stop = min(samples.shape[0], start + dur)
        if stop > start:
            samples[start:stop] += tone[: stop - start]
        t += 60.0 / TRUE_BPM
        index += 1
    return samples.astype(np.float32)


def _melody_notes(
    bpm: float = TRUE_BPM,
    *,
    phase: float = TRUE_PHASE_S,
    seconds: float = SECONDS,
    confidence: float = 0.55,
) -> tuple[NoteEvent, ...]:
    """BP-style notes for the melody line; downbeats carry confidence 1.0."""
    scale = (57, 60, 64, 67)
    notes: list[NoteEvent] = []
    t = phase
    index = 0
    while t < seconds:
        notes.append(
            NoteEvent(
                start=t,
                duration=0.4,
                midi=scale[index % 4],
                confidence=1.0 if index % 4 == 0 else confidence,
            )
        )
        t += 60.0 / bpm
        index += 1
    return tuple(notes)


def _phase_error(phase_s: float, expected_s: float, bpm: float) -> float:
    bar_s = 4.0 * 60.0 / bpm
    return (phase_s - expected_s + bar_s / 2.0) % bar_s - bar_s / 2.0


def _wrong_flux_fixture() -> np.ndarray:
    """Strong 90 bpm clicks swamp the flux onset envelope; the quiet
    126 bpm melody is what BP hears. Construction: spectral flux is
    dominated by the percussive bursts, so A4 alone lands on the click
    tempo (90 bpm, low confidence), while the pitched-note train sits
    cleanly at 126 bpm. The bursts are unpitched, so the accompanying
    BP notes contain only the melody line.
    """
    return (_clicks(90.0, amp=1.0) + _melody_pcm()).astype(np.float32)


def test_notes_refine_where_flux_wrong(caplog: pytest.LogCaptureFixture) -> None:
    # Acceptance: 126 bpm melody, flux-only wrong -> refined within +-2%.
    flux = estimate_tempo_from_pcm(_wrong_flux_fixture())
    assert flux.tempo_bpm == pytest.approx(90.0, rel=0.02)  # flux-only is wrong
    assert flux.tempo_bpm != pytest.approx(TRUE_BPM, rel=0.02)

    with caplog.at_level(logging.INFO, logger="musso.analysis"):
        refined = refine_tempo(flux, _melody_notes(), duration_s=SECONDS)

    assert refined.source == "notes"
    assert refined.tempo_bpm == pytest.approx(TRUE_BPM, rel=0.02)
    assert abs(_phase_error(refined.bar_phase_s, TRUE_PHASE_S, TRUE_BPM)) <= (
        0.10 * 4.0 * 60.0 / TRUE_BPM
    )
    assert refined.unit_bars == 4
    assert not refined.low_confidence
    # Disagreement logged, and both estimates are recorded on the wrapper.
    assert "using notes" in caplog.text
    assert refined.flux_estimate == flux
    assert refined.notes_estimate is not None
    assert refined.notes_estimate.tempo_bpm == pytest.approx(TRUE_BPM, rel=0.02)
    assert refined.estimate == refined.notes_estimate
    assert refined.notes_estimate.tempo_confidence > flux.tempo_confidence
    # The flux estimate itself is never mutated.
    assert flux.tempo_bpm == pytest.approx(90.0, rel=0.02)


def test_agreement_keeps_flux_phase() -> None:
    flux = estimate_tempo_from_pcm(_clicks(TRUE_BPM, accent=True))
    assert flux.tempo_bpm == pytest.approx(TRUE_BPM, rel=0.02)

    refined = refine_tempo(flux, _melody_notes(), duration_s=SECONDS)

    assert refined.source == "flux"
    assert refined.estimate == flux
    assert refined.bar_phase_s == flux.bar_phase_s
    assert refined.notes_estimate is not None
    assert refined.notes_estimate.tempo_bpm == pytest.approx(TRUE_BPM, rel=0.02)


def test_no_notes_keeps_flux() -> None:
    flux = estimate_tempo_from_pcm(_clicks(TRUE_BPM, accent=True))
    silent = tuple(
        NoteEvent(start=note.start, duration=note.duration, midi=note.midi, confidence=0.0)
        for note in _melody_notes()
    )
    empty: list[NoteEvent] = []
    for notes in ((), empty, silent):
        refined = refine_tempo(flux, notes, duration_s=SECONDS)
        assert refined.source == "flux"
        assert refined.estimate == flux
        assert refined.notes_estimate is None
        assert refined.flux_estimate == flux


def test_transcription_object_accepted() -> None:
    flux = estimate_tempo_from_pcm(_clicks(TRUE_BPM, accent=True))
    transcription = Transcription(
        notes=_melody_notes(),
        posteriorgram=np.empty((0, 264), dtype=np.float32),
        note_frames=np.empty((0, 88), dtype=np.float32),
        onset_frames=np.empty((0, 88), dtype=np.float32),
        contour_f0=np.empty(0, dtype=np.float32),
    )

    refined = refine_tempo(flux, transcription, duration_s=SECONDS)

    assert refined.source == "flux"
    assert refined.estimate == flux
    assert refined.notes_estimate is not None


def test_sidecar_refined_provenance_roundtrip(tmp_path: Path) -> None:
    for name in ("segments.tempo_source", "segments.flux_tempo_bpm", "segments.notes_tempo_bpm"):
        assert FIELD_REGISTRY[name] == ("A4b (#20)", "analysis")

    flux = estimate_tempo_from_pcm(_wrong_flux_fixture())
    refined = refine_tempo(flux, _melody_notes(), duration_s=SECONDS)
    segment = store_refined_tempo(Segment(start_s=0.0, end_s=SECONDS, source="auto"), refined)
    assert segment.tempo_source == "notes"
    assert segment.flux_tempo_bpm == pytest.approx(90.0, rel=0.02)
    assert segment.notes_tempo_bpm == pytest.approx(TRUE_BPM, rel=0.02)
    assert segment.tempo_bpm == pytest.approx(TRUE_BPM, rel=0.02)

    sidecar = Sidecar(pcm_hash="a" * 64, duration_s=SECONDS, segments=[segment])
    assert Sidecar.from_dict(sidecar.to_dict()) == sidecar
    disk = sidecar.dump(tmp_path / "sidecar.json")
    assert Sidecar.load(disk) == sidecar

    # Legacy segment dicts without the A4b keys load as None.
    legacy = cast(dict[str, Any], sidecar.to_dict())
    legacy_segment = cast(dict[str, Any], legacy["segments"][0])
    for key in ("tempo_source", "flux_tempo_bpm", "notes_tempo_bpm"):
        del legacy_segment[key]
    legacy_loaded = Sidecar.from_dict(legacy)
    assert legacy_loaded.segments[0].tempo_source is None
    assert legacy_loaded.segments[0].flux_tempo_bpm is None
    assert legacy_loaded.segments[0].notes_tempo_bpm is None

    bad = cast(dict[str, Any], sidecar.to_dict())
    cast(dict[str, Any], bad["segments"][0])["tempo_source"] = "guess"
    with pytest.raises(SidecarValidationError, match="tempo_source"):
        Sidecar.from_dict(bad)
