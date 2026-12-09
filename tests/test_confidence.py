"""T2.6 (#28): melody confidence + BP contour persistence for the grid."""

import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from helpers import note_event, rich_melody_pcm

from musso.sidecar import FIELD_REGISTRY, Segment, Sidecar, SidecarValidationError
from musso.transcription import (
    ANNOTATIONS_FPS,
    CONTOUR_VOICED_THRESHOLD,
    FRAME_THRESHOLD,
    N_FREQ_BINS_CONTOURS,
    N_FREQ_BINS_NOTES,
    NoteEvent,
    Transcription,
    contour_from_sidecar,
    contour_to_sidecar,
    melody_confidence,
    postprocess,
    transcribe,
)

SR = 22050


def _transcription(
    notes: tuple[NoteEvent, ...] = (),
    posteriorgram: np.ndarray | None = None,
    contour_f0: np.ndarray | None = None,
) -> Transcription:
    frames = 1 if posteriorgram is None else int(posteriorgram.shape[0])
    return Transcription(
        notes=notes,
        posteriorgram=(
            np.zeros((frames, N_FREQ_BINS_CONTOURS), dtype=np.float32)
            if posteriorgram is None
            else posteriorgram
        ),
        note_frames=np.zeros((frames, N_FREQ_BINS_NOTES), dtype=np.float32),
        onset_frames=np.zeros((frames, N_FREQ_BINS_NOTES), dtype=np.float32),
        contour_f0=(np.zeros(frames, dtype=np.float32) if contour_f0 is None else contour_f0),
    )


# TODO(R3 #45): replace this test-local contour->transcription derivation
# with the production contour->notes path once R3 implements it.
def _contour_transcription(
    rows: list[tuple[int, float, float]],
    notes: tuple[NoteEvent, ...] = (),
) -> Transcription:
    """Transcription from (peak_bin, peak_value, f0_hz) posteriorgram rows."""
    posteriorgram = np.zeros((len(rows), N_FREQ_BINS_CONTOURS), dtype=np.float32)
    contour_f0 = np.zeros(len(rows), dtype=np.float32)
    for index, (peak_bin, peak_value, f0_value) in enumerate(rows):
        posteriorgram[index, peak_bin] = peak_value
        contour_f0[index] = f0_value
    return _transcription(notes=notes, posteriorgram=posteriorgram, contour_f0=contour_f0)


# Clear synthetic melody: dense, high-confidence, near-full coverage.
_CLEAR_NOTES = tuple(
    note_event(0.5 * i, 0.45, midi, 0.9) for i, midi in enumerate([72, 74, 76, 79, 76, 74, 72, 74])
)
# Weak/noise synthetic: sparse, low-confidence notes buried under
# competing simultaneous notes (low dominant-line share).
_WEAK_NOTES = (
    note_event(0.0, 0.1, 60, 0.15),
    note_event(0.0, 0.1, 67, 0.12),
    note_event(0.0, 0.1, 72, 0.1),
    note_event(0.5, 0.1, 62, 0.14),
    note_event(0.5, 0.1, 69, 0.11),
    note_event(0.5, 0.1, 74, 0.1),
    note_event(3.5, 0.1, 64, 0.13),
    note_event(3.5, 0.1, 71, 0.1),
    note_event(3.5, 0.1, 76, 0.09),
)


def test_voiced_threshold_borrows_wheel_frame_threshold() -> None:
    # Starter rationale: the wheel's own "frame carries pitch" scale
    # point (inference.py:418), not a number invented for the contour head.
    assert CONTOUR_VOICED_THRESHOLD == FRAME_THRESHOLD == 0.3


def test_clear_melody_confidence_exceeds_weak_fixture_ordering() -> None:
    segment_s = 4.0
    clear_raw = melody_confidence(_transcription(notes=_CLEAR_NOTES), segment_s)
    weak_raw = melody_confidence(_transcription(notes=_WEAK_NOTES), segment_s)
    assert clear_raw > weak_raw
    # Same ordering through the ProcessedLine input path (share = 1.0
    # there by construction; confidence/coverage still separate them).
    clear_processed = melody_confidence(postprocess(_CLEAR_NOTES), segment_s)
    weak_processed = melody_confidence(postprocess(_WEAK_NOTES), segment_s)
    assert clear_processed > weak_processed
    assert 0.0 <= weak_raw <= clear_raw <= 1.0


def test_melody_confidence_formula_exact_values() -> None:
    # Dominant line: three 1 s notes at conf 0.8 over a 4 s segment;
    # one competing 3 s harmony note.
    #   mean conf (dominant) = 0.8
    #   coverage = 3 s union / 4 s = 0.75
    #   share = 3 s / (3 s + 3 s) = 0.5   ->  0.8 * 0.75 * 0.5 = 0.3
    notes = (
        note_event(0.0, 3.0, 48, 0.4),
        note_event(0.0, 1.0, 72, 0.8),
        note_event(1.0, 1.0, 74, 0.8),
        note_event(2.0, 1.0, 76, 0.8),
    )
    assert melody_confidence(_transcription(notes=notes), 4.0) == pytest.approx(0.3)
    # ProcessedLine: notes already are the dominant line, share = 1.0
    # -> 0.8 * 0.75 * 1.0 = 0.6.
    assert melody_confidence(postprocess(notes), 4.0) == pytest.approx(0.6)


def test_melody_confidence_empty_and_clamped() -> None:
    assert melody_confidence(_transcription(), 4.0) == 0.0
    zero_duration = (note_event(0.0, 0.0, 72, 0.9),)
    assert melody_confidence(_transcription(notes=zero_duration), 4.0) == 0.0
    overconfident = (note_event(0.0, 1.0, 72, 1.5),)
    assert melody_confidence(_transcription(notes=overconfident), 1.0) == 1.0


def test_melody_confidence_invalid_inputs_raise() -> None:
    transcription = _transcription(notes=_CLEAR_NOTES)
    for segment_s in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="segment_duration_s"):
            melody_confidence(transcription, segment_s)
    bad_confidence = _transcription(notes=(note_event(0.0, 1.0, 72, -0.1),))
    with pytest.raises(ValueError, match="melody_confidence expects"):
        melody_confidence(bad_confidence, 4.0)
    bad_duration = _transcription(notes=(note_event(0.0, -1.0, 72, 0.5),))
    with pytest.raises(ValueError, match="melody_confidence expects"):
        melody_confidence(bad_duration, 4.0)
    with pytest.raises(TypeError, match="expects Transcription or ProcessedLine"):
        melody_confidence("nope", 4.0)  # type: ignore[arg-type]


@pytest.mark.model
def test_real_clear_melody_confidence_exceeds_noise_fixture() -> None:
    generated = [
        (round(0.3 + 0.55 * i, 3), round(0.75 + 0.55 * i, 3), midi)
        for i, midi in enumerate([60, 62, 64, 67, 69, 67, 64, 62, 60, 64])
    ]
    clear_pcm = rich_melody_pcm(generated, waveform="saw", total_seconds=6.0)
    rng = np.random.default_rng(7)
    noise_pcm = (rng.standard_normal(6 * SR) * 0.3).astype(np.float32)
    clear = transcribe(clear_pcm, SR)
    noise = transcribe(noise_pcm, SR)
    assert clear is not None
    assert noise is not None
    # Threshold-free ordering assert (issue #28 acceptance).
    assert melody_confidence(clear, 6.0) > melody_confidence(noise, 6.0)


def test_contour_to_sidecar_exact_values_and_voicing() -> None:
    # (peak_bin, posteriorgram peak, raw f0 Hz) per frame.
    transcription = _contour_transcription(
        [
            (108, 0.9, 220.04),  # voiced -> 220.0
            (108, 0.85, 220.37),  # voiced -> 220.4
            (120, CONTOUR_VOICED_THRESHOLD, 261.626),  # boundary: voiced -> 261.6
            (96, 0.29, 174.96),  # just below: unvoiced, f0 still persisted -> 175.0
            (185, 0.1, 999.99),  # unvoiced -> 1000.0
        ]
    )
    sidecar_contour = contour_to_sidecar(transcription)
    assert sidecar_contour == {
        "f0_hz": [220.0, 220.4, 261.6, 175.0, 1000.0],
        "voiced": [True, True, True, False, False],
    }
    f0_hz, voiced = contour_from_sidecar(sidecar_contour)
    assert f0_hz == (220.0, 220.4, 261.6, 175.0, 1000.0)
    assert voiced == (True, True, True, False, False)


def test_contour_helpers_empty_and_invalid() -> None:
    empty = _contour_transcription([])
    assert contour_to_sidecar(empty) == {"f0_hz": [], "voiced": []}
    assert contour_from_sidecar({"f0_hz": [], "voiced": []}) == ((), ())

    mismatched = _transcription(
        posteriorgram=np.zeros((2, N_FREQ_BINS_CONTOURS), dtype=np.float32),
        contour_f0=np.zeros(3, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="contour_f0"):
        contour_to_sidecar(mismatched)
    negative = _contour_transcription([(108, 0.9, -1.0)])
    with pytest.raises(ValueError, match="contour_to_sidecar"):
        contour_to_sidecar(negative)

    for bad, message in [
        ({"f0_hz": [220.0]}, "exactly 'f0_hz' and 'voiced'"),
        ({"f0_hz": [220.0], "voiced": [True, False]}, "length mismatch"),
        ({"f0_hz": [-1.0], "voiced": [True]}, "contour f0_hz"),
        ({"f0_hz": [True], "voiced": [True]}, "contour f0_hz"),
        ({"f0_hz": [220.0], "voiced": ["yes"]}, "contour voiced"),
    ]:
        with pytest.raises(ValueError, match=message):
            contour_from_sidecar(cast(dict[str, object], bad))


def _sidecar_with_contour(tmp_path: Path | None = None) -> Sidecar:
    transcription = _contour_transcription(
        [
            (108, 0.9, 220.04),
            (108, 0.85, 220.37),
            (120, 0.9, 261.626),
            (96, 0.29, 174.96),
        ],
        notes=_CLEAR_NOTES,
    )
    contour = contour_to_sidecar(transcription)
    f0_hz, voiced = contour_from_sidecar(contour)
    segment = Segment(
        start_s=0.0,
        end_s=5.0,
        source="auto",
        melody_confidence=melody_confidence(transcription, 5.0),
        contour_f0_hz=list(f0_hz),
        contour_voiced=list(voiced),
    )
    sidecar = Sidecar(pcm_hash="a" * 64, duration_s=5.0, segments=[segment])
    if tmp_path is not None:
        path = sidecar.dump(tmp_path / "sidecar.json")
        return Sidecar.load(path)
    return sidecar


def test_sidecar_contour_registry_and_exact_roundtrip(tmp_path: Path) -> None:
    for name in (
        "segments.melody_confidence",
        "segments.contour_f0_hz",
        "segments.contour_voiced",
    ):
        assert FIELD_REGISTRY[name] == ("T2.6 (#28)", "transcription")

    sidecar = _sidecar_with_contour()
    assert Sidecar.from_dict(sidecar.to_dict()) == sidecar

    loaded = _sidecar_with_contour(tmp_path)
    assert loaded == sidecar
    segment = loaded.segments[0]
    # Exact roundtrip: 1-decimal f0 values and voiced flags preserved.
    assert segment.contour_f0_hz == [220.0, 220.4, 261.6, 175.0]
    assert segment.contour_voiced == [True, True, True, False]
    assert segment.contour_f0_hz is not None
    assert all(value == round(value, 1) for value in segment.contour_f0_hz)
    assert segment.melody_confidence == pytest.approx(
        melody_confidence(_transcription(notes=_CLEAR_NOTES), 5.0)
    )


def test_sidecar_t26_fields_legacy_none_and_invalid() -> None:
    sidecar = _sidecar_with_contour()
    legacy = cast(dict[str, Any], sidecar.to_dict())
    legacy_segment = cast(dict[str, Any], legacy["segments"][0])
    for key in ("melody_confidence", "contour_f0_hz", "contour_voiced"):
        del legacy_segment[key]
    legacy_loaded = Sidecar.from_dict(legacy)
    assert legacy_loaded.segments[0].melody_confidence is None
    assert legacy_loaded.segments[0].contour_f0_hz is None
    assert legacy_loaded.segments[0].contour_voiced is None

    def mutated(**changes: object) -> dict[str, Any]:
        bad = cast(dict[str, Any], sidecar.to_dict())
        bad_segment = cast(dict[str, Any], bad["segments"][0])
        bad_segment.update(changes)
        return bad

    cases = [
        ({"melody_confidence": 1.5}, "melody_confidence"),
        ({"contour_voiced": [True]}, "contour"),
        ({"contour_voiced": None}, "contour"),
        ({"contour_f0_hz": [-1.0, 220.4, 261.6, 175.0]}, "contour_f0_hz"),
        ({"contour_voiced": ["yes", True, True, False]}, "contour_voiced"),
    ]
    for changes, message in cases:
        with pytest.raises(SidecarValidationError, match=message):
            Sidecar.from_dict(mutated(**changes))

    # Object-side validation (not just JSON parsing) rejects asymmetry too.
    asymmetric = Sidecar(
        pcm_hash="b" * 64,
        duration_s=1.0,
        segments=[Segment(start_s=0.0, end_s=1.0, contour_f0_hz=[220.0], contour_voiced=[])],
    )
    with pytest.raises(SidecarValidationError, match="contour"):
        asymmetric.validate()


def _notes_from_contour_only(
    f0_hz: list[float], voiced: list[bool]
) -> list[tuple[float, int, float]]:
    """Minimal contour -> notes derivation (test-local, R3 not built here).

    Uses ONLY the persisted arrays: voiced runs of >= 8 frames become
    notes at the run's median f0 (MIDI-rounded), timed at ANNOTATIONS_FPS.
    """
    notes: list[tuple[float, int, float]] = []
    index = 0
    while index < len(f0_hz):
        if not voiced[index]:
            index += 1
            continue
        run_start = index
        while index < len(f0_hz) and voiced[index]:
            index += 1
        run = f0_hz[run_start:index]
        if len(run) < 8:
            continue
        median_f0 = float(np.median(np.asarray(run, dtype=np.float64)))
        midi = int(round(69 + 12 * math.log2(median_f0 / 440.0)))
        notes.append((run_start / ANNOTATIONS_FPS, midi, len(run) / ANNOTATIONS_FPS))
    return notes


def test_l2_contour_rung_derivable_from_persisted_contour_alone(tmp_path: Path) -> None:
    # Three voiced notes (MIDI 60/64/67) separated by unvoiced gaps whose
    # persisted f0 is garbage that a contour-only derivation must ignore.
    rows: list[tuple[int, float, float]] = []
    for f0_value in (261.6, 329.6, 392.0):
        rows.extend([(120, 0.9, f0_value)] * 43)
        rows.extend([(185, 0.1, 999.9)] * 10)
    transcription = _contour_transcription(rows)
    f0_hz, voiced = contour_from_sidecar(contour_to_sidecar(transcription))
    segment = Segment(
        start_s=0.0,
        end_s=len(rows) / ANNOTATIONS_FPS,
        source="auto",
        contour_f0_hz=list(f0_hz),
        contour_voiced=list(voiced),
    )
    sidecar = Sidecar(
        pcm_hash="c" * 64,
        duration_s=segment.end_s,
        segments=[segment],
    )
    path = sidecar.dump(tmp_path / "sidecar.json")
    loaded_segment = Sidecar.load(path).segments[0]

    # Feed ONLY the persisted sidecar contour (no Transcription, no
    # posteriorgram) into the test-local derivation: the persisted
    # format alone must be sufficient for the L2 contour rung.
    assert loaded_segment.contour_f0_hz is not None
    assert loaded_segment.contour_voiced is not None
    derived = _notes_from_contour_only(loaded_segment.contour_f0_hz, loaded_segment.contour_voiced)
    assert [midi for _, midi, _ in derived] == [60, 64, 67]
    assert [start for start, _, _ in derived] == pytest.approx(
        [0.0, 53 / ANNOTATIONS_FPS, 106 / ANNOTATIONS_FPS]
    )
    assert [duration for _, _, duration in derived] == pytest.approx([43 / ANNOTATIONS_FPS] * 3)
