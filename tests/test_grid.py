"""A6 2-D confidence grid (issue #22).

All inputs are raw scores / note-list specs -- no audio, no model.
Thresholds are starters (TBD:P0.8/V2); boundary assertions pin the
inclusive/exclusive semantics, not the calibration.
"""

import math
from typing import Any, cast

import numpy as np
import pytest

from musso.analysis import (
    GRID_BASS_AGREEMENT_DETECTED_MIN,
    GRID_BASS_AGREEMENT_FITTED_MIN,
    GRID_CONTOUR_VOICED_MIN,
    GRID_MELODY_TRANSCRIBED_MIN,
    GRID_TEMPO_LOW_CONFIDENCE_MAX,
    GRID_TONIC_DETECTED_MARGIN_MIN,
    GRID_TONIC_FITTED_MARGIN_MIN,
    GRID_TUNING_OFFSET_FLAG_CENTS,
    bass_hint_agreement_from_hints,
    classify_harmony_source,
    classify_melody_source,
    confidence_grid,
    contour_voiced_fraction,
    rung_filename_suffix,
    rung_for,
    store_confidence_grid,
)
from musso.sidecar import FIELD_REGISTRY, Sidecar, SidecarValidationError
from musso.transcription import (
    N_FREQ_BINS_CONTOURS,
    N_FREQ_BINS_NOTES,
    NoteEvent,
    Transcription,
    melody_confidence,
)

CELLS = [
    ("transcribed", "fitted", "L2", ""),
    ("transcribed", "detected", "L2", ""),
    ("transcribed", "drone", "L1", "-L1"),
    ("contour", "fitted", "L2", ""),
    ("contour", "detected", "L2", ""),
    ("contour", "drone", "L1", "-L1"),
    ("chord-tone", "fitted", "L1", "-L1"),
    ("chord-tone", "detected", "L1", "-L1"),
    ("chord-tone", "drone", "L0", "-L0"),
]

# Raw-score combos that land in each source class (used with confidence_grid).
MELODY_SCORES = {
    "transcribed": {"melody_confidence": 0.9, "contour_voiced_fraction": 0.0},
    "contour": {"melody_confidence": 0.1, "contour_voiced_fraction": 0.9},
    "chord-tone": {"melody_confidence": 0.1, "contour_voiced_fraction": 0.1},
}
HARMONY_SCORES = {
    "fitted": {"tonic_margin": 0.4, "bass_hint_agreement": 1.0},
    "detected": {"tonic_margin": 0.1, "bass_hint_agreement": 0.0},
    "drone": {"tonic_margin": 0.0, "bass_hint_agreement": 0.0},
}


@pytest.mark.parametrize(("melody_source", "harmony_source", "rung", "suffix"), CELLS)
def test_all_nine_cells_rung_and_suffix(
    melody_source: str, harmony_source: str, rung: str, suffix: str
) -> None:
    assert rung_for(melody_source, harmony_source) == rung
    assert rung_filename_suffix(rung) == suffix
    grid = confidence_grid(
        **MELODY_SCORES[melody_source],  # type: ignore[arg-type]
        **HARMONY_SCORES[harmony_source],  # type: ignore[arg-type]
    )
    assert grid.melody_source == melody_source
    assert grid.harmony_source == harmony_source
    assert grid.rung == rung


def test_melody_classifier_boundaries_inclusive() -> None:
    eps = 1e-9
    assert classify_melody_source(GRID_MELODY_TRANSCRIBED_MIN, 0.0) == "transcribed"
    assert classify_melody_source(GRID_MELODY_TRANSCRIBED_MIN - eps, 0.0) == "chord-tone"
    assert classify_melody_source(0.0, GRID_CONTOUR_VOICED_MIN) == "contour"
    assert classify_melody_source(0.0, GRID_CONTOUR_VOICED_MIN - eps) == "chord-tone"
    # Absent upstream evidence classifies as the fallback, never raises.
    assert classify_melody_source(None, None) == "chord-tone"
    assert classify_melody_source(None, 1.0) == "contour"


def test_harmony_classifier_boundaries_inclusive() -> None:
    eps = 1e-9
    fitted_scores = {
        "tonic_margin": GRID_TONIC_FITTED_MARGIN_MIN,
        "bass_hint_agreement": GRID_BASS_AGREEMENT_FITTED_MIN,
    }
    assert classify_harmony_source(**fitted_scores) == "fitted"  # type: ignore[arg-type]
    assert (
        classify_harmony_source(
            tonic_margin=GRID_TONIC_FITTED_MARGIN_MIN - eps,
            bass_hint_agreement=GRID_BASS_AGREEMENT_FITTED_MIN,
        )
        == "detected"
    )
    assert (
        classify_harmony_source(
            tonic_margin=GRID_TONIC_FITTED_MARGIN_MIN,
            bass_hint_agreement=GRID_BASS_AGREEMENT_FITTED_MIN - eps,
        )
        == "detected"
    )
    # Key disagreement demotes fitted -> detected (evidence present, fit unproven).
    assert classify_harmony_source(**fitted_scores, key_disagreement=True) == "detected"  # type: ignore[arg-type]
    # Detected floors: either evidence alone suffices.
    assert classify_harmony_source(tonic_margin=GRID_TONIC_DETECTED_MARGIN_MIN) == "detected"
    assert (
        classify_harmony_source(bass_hint_agreement=GRID_BASS_AGREEMENT_DETECTED_MIN) == "detected"
    )
    assert classify_harmony_source(tonic_margin=GRID_TONIC_DETECTED_MARGIN_MIN - eps) == "drone"
    assert classify_harmony_source() == "drone"


def test_flag_boundaries_deterministic() -> None:
    at_tuning = confidence_grid(tuning_cents=GRID_TUNING_OFFSET_FLAG_CENTS)
    assert at_tuning.tuning_offset is True
    assert confidence_grid(tuning_cents=-GRID_TUNING_OFFSET_FLAG_CENTS).tuning_offset is True
    assert confidence_grid(tuning_cents=GRID_TUNING_OFFSET_FLAG_CENTS - 1e-9).tuning_offset is False
    assert confidence_grid().tuning_offset is False
    # Tempo flag is strict: exactly at the A4 scale point is NOT low.
    assert (
        confidence_grid(tempo_confidence=GRID_TEMPO_LOW_CONFIDENCE_MAX).low_tempo_confidence
        is False
    )
    assert (
        confidence_grid(tempo_confidence=GRID_TEMPO_LOW_CONFIDENCE_MAX - 1e-9).low_tempo_confidence
        is True
    )
    assert confidence_grid(edge=True).edge is True
    assert confidence_grid().edge is False


def test_score_helpers_exact_values() -> None:
    assert contour_voiced_fraction(None) is None
    assert contour_voiced_fraction(()) is None
    assert contour_voiced_fraction((True, False, True, True)) == pytest.approx(0.75)
    assert contour_voiced_fraction([False, False]) == 0.0
    with pytest.raises(ValueError, match="bools"):
        contour_voiced_fraction([True, 1])  # type: ignore[list-item]

    assert bass_hint_agreement_from_hints((9, 9, 5, 5, 0, 0)) == 1.0
    assert bass_hint_agreement_from_hints((9, 5, 5, 9)) == 0.0
    assert bass_hint_agreement_from_hints((9, None, 5, 5)) == 0.5
    # Trailing unpaired hint ignored; a lone hint has no complete pair.
    assert bass_hint_agreement_from_hints((9, 9, 5)) == 1.0
    assert bass_hint_agreement_from_hints((9,)) is None
    assert bass_hint_agreement_from_hints(()) is None
    with pytest.raises(ValueError, match="bass_root_hints"):
        bass_hint_agreement_from_hints((12, 12))


def test_invalid_scores_and_vocabulary_raise() -> None:
    with pytest.raises(ValueError, match="melody_confidence"):
        classify_melody_source(1.5, 0.0)
    with pytest.raises(ValueError, match="contour_voiced_fraction"):
        classify_melody_source(0.0, math.nan)
    with pytest.raises(ValueError, match="tonic_margin"):
        classify_harmony_source(tonic_margin=math.inf)
    with pytest.raises(ValueError, match="bass_hint_agreement"):
        classify_harmony_source(bass_hint_agreement=-0.1)
    with pytest.raises(ValueError, match="melody_source"):
        rung_for("sung", "fitted")
    with pytest.raises(ValueError, match="harmony_source"):
        rung_for("transcribed", "guessed")
    with pytest.raises(ValueError, match="rung"):
        rung_filename_suffix("L3")


def _fake_transcription(notes: tuple[NoteEvent, ...]) -> Transcription:
    return Transcription(
        notes=notes,
        posteriorgram=np.zeros((1, N_FREQ_BINS_CONTOURS), dtype=np.float32),
        note_frames=np.zeros((1, N_FREQ_BINS_NOTES), dtype=np.float32),
        onset_frames=np.zeros((1, N_FREQ_BINS_NOTES), dtype=np.float32),
        contour_f0=np.zeros(1, dtype=np.float32),
    )


def test_rap_like_fixture_not_auto_l0_when_melody_confidence_passes() -> None:
    # Note-list rap spec (issue #22 acceptance): speech-like fast IOIs
    # (80-180 ms) with clear pitch classes, starts on a beat grid
    # (150 bpm: 16th = 0.10 s, starts on the 0.05 s subdivision grid),
    # contiguous high-confidence notes. There is no speech gate: the
    # grid sees only the resulting melody_confidence score.
    iois = [0.10, 0.15, 0.10, 0.15, 0.10, 0.15, 0.10, 0.10, 0.15, 0.10, 0.15, 0.10]
    midis = [69, 72, 74, 76, 74, 72, 69, 67, 69, 72, 74, 72]
    notes: list[NoteEvent] = []
    start = 0.0
    for ioi, midi in zip(iois, midis, strict=True):
        assert 0.08 <= ioi <= 0.18
        assert start == pytest.approx(round(start / 0.05) * 0.05)
        notes.append(NoteEvent(start=start, duration=ioi, midi=midi, confidence=0.95))
        start += ioi
    segment_s = start
    raw = melody_confidence(_fake_transcription(tuple(notes)), segment_s)
    assert raw >= GRID_MELODY_TRANSCRIBED_MIN

    # Even with the weakest harmony evidence the fast line lands L1,
    # never auto-L0; with detected harmony it is a plain L2.
    drone = confidence_grid(melody_confidence=raw, tonic_margin=0.0, bass_hint_agreement=0.0)
    assert drone.melody_source == "transcribed"
    assert drone.rung == "L1"
    assert drone.rung != "L0"
    detected = confidence_grid(melody_confidence=raw, tonic_margin=0.1)
    assert detected.rung == "L2"
    assert rung_filename_suffix(detected.rung) == ""


def test_sidecar_grid_roundtrip_registry_and_validation() -> None:
    for name in (
        "segments.melody_source",
        "segments.harmony_source",
        "segments.rung",
        "segments.contour_voiced_fraction",
        "segments.tonic_margin",
        "segments.bass_hint_agreement",
        "segments.tuning_offset",
        "segments.low_tempo_confidence",
    ):
        # Segment-local derivation from stored upstream products, like
        # A5 -- hence segment_stats, not analysis/transcription.
        assert FIELD_REGISTRY[name] == ("A6 (#22)", "segment_stats")

    grid = confidence_grid(
        melody_confidence=0.8,
        contour_voiced_fraction=0.6,
        tonic_margin=0.4,
        bass_hint_agreement=1.0,
        edge=True,
        tuning_cents=40.0,
        tempo_confidence=0.1,
    )
    sidecar = Sidecar(pcm_hash="d" * 64, duration_s=8.0)
    segment = sidecar.append_segment(0.0, 8.0, source="auto")
    # A6 must not overwrite fields owned by earlier stages.
    segment.melody_confidence = 0.8
    segment.edge = True
    store_confidence_grid(sidecar, segment, grid)
    assert segment.melody_source == "transcribed"
    assert segment.harmony_source == "fitted"
    assert segment.rung == "L2"
    assert segment.contour_voiced_fraction == 0.6
    assert segment.tonic_margin == 0.4
    assert segment.bass_hint_agreement == 1.0
    assert segment.tuning_offset is True
    assert segment.low_tempo_confidence is True
    assert segment.melody_confidence == 0.8
    assert segment.edge is True

    loaded = Sidecar.from_dict(sidecar.to_dict())
    assert loaded == sidecar

    foreign = Sidecar(pcm_hash="e" * 64, duration_s=8.0)
    with pytest.raises(ValueError, match="not a record"):
        store_confidence_grid(foreign, segment, grid)

    legacy = cast(dict[str, Any], sidecar.to_dict())
    legacy_segment = cast(dict[str, Any], legacy["segments"][0])
    for key in (
        "melody_source",
        "harmony_source",
        "rung",
        "contour_voiced_fraction",
        "tonic_margin",
        "bass_hint_agreement",
        "tuning_offset",
        "low_tempo_confidence",
    ):
        del legacy_segment[key]
    legacy_loaded = Sidecar.from_dict(legacy)
    loaded_segment = legacy_loaded.segments[0]
    assert loaded_segment.melody_source is None
    assert loaded_segment.harmony_source is None
    assert loaded_segment.rung is None
    assert loaded_segment.contour_voiced_fraction is None
    assert loaded_segment.tonic_margin is None
    assert loaded_segment.bass_hint_agreement is None
    assert loaded_segment.tuning_offset is False
    assert loaded_segment.low_tempo_confidence is False

    def mutated(**changes: object) -> dict[str, Any]:
        bad = cast(dict[str, Any], sidecar.to_dict())
        cast(dict[str, Any], bad["segments"][0]).update(changes)
        return bad

    for changes, message in [
        ({"melody_source": "sung"}, "melody_source"),
        ({"harmony_source": "guessed"}, "harmony_source"),
        ({"rung": "L3"}, "rung"),
        ({"contour_voiced_fraction": 1.5}, "contour_voiced_fraction"),
        ({"bass_hint_agreement": -0.1}, "bass_hint_agreement"),
        ({"tuning_offset": "yes"}, "tuning_offset"),
        ({"low_tempo_confidence": 1}, "low_tempo_confidence"),
    ]:
        with pytest.raises(SidecarValidationError, match=message):
            Sidecar.from_dict(mutated(**changes))
