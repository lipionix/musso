"""R2b (#44): per-track recall check -> rung downgrade on fail.

Acceptance (issue #44): a fixture with intentionally corrupted schedule
notes (shifted +2 st) scores F1 < 0.5 and yields the downgraded filename
suffix + the stderr ``recall low: F1=...`` line; a clean fixture yields
no downgrade. Both are asserted here against synthetic schedules (no
audio fixtures; the two render cases go through ``render_track`` from
``musso.synth`` read-only, the rest exercise the pure note-list check).
The source line is a synthetic T2.3 ``ProcessedLine`` phrase.
"""

import io

import pytest

from musso.analysis import (
    RECALL_F1_MIN,
    RECALL_ONSET_TOL_S,
    pitch_class_f1,
    recall_check,
)
from musso.schedule import Gains, Key, Segment, SegmentSchedule, Slot, Tempo
from musso.synth import render_track
from musso.transcription import NoteEvent, ProcessedLine

SOURCE = ProcessedLine(
    notes=(
        NoteEvent(0.0, 0.4, 69, 1.0),
        NoteEvent(1.0, 0.4, 72, 1.0),
        NoteEvent(2.0, 0.4, 74, 1.0),
        NoteEvent(3.0, 0.4, 76, 1.0),
    ),
    phrase_len_s=3.4,
    transpose_st=0,
    min_gap_s=0.3,
)
# Clean schedule melody: the R1 placement of the phrase -- identical
# phrase at each unit start (unit = 2 bars @ 120 bpm = 4 s), loop-local.
CLEAN_MELODY: tuple[NoteEvent, ...] = tuple(
    NoteEvent(note.start + 4.0 * unit, 0.4, note.midi, 1.0)
    for unit in range(2)
    for note in SOURCE.notes
)
CORRUPTED_MELODY: tuple[NoteEvent, ...] = tuple(
    NoteEvent(note.start, note.duration, note.midi + 2, note.confidence) for note in CLEAN_MELODY
)


def _schedule(**kw: object) -> SegmentSchedule:
    base: dict[str, object] = {
        "pcm_hash": "cd" * 32,
        "segment": Segment(0.0, 8.0, False, 0),
        "key": Key(9, "minor"),
        "tempo": Tempo(2, 0.0, tempo_bpm=120.0),
        "slots": (Slot(0, 1, 9, "minor"), Slot(1, 1, 5, "major")),
        "density_target": 0.5,
        "register_centre": 69.0,
        "melody": CLEAN_MELODY,
        "loop_repeats": 2,
        "gains": Gains(pad=1.2, lead=0.4, bass=0.8, hiss=1.0),
    }
    base.update(kw)
    return SegmentSchedule(**base)  # pyright: ignore[reportArgumentType]


def test_clean_render_no_downgrade() -> None:
    schedule = _schedule()
    rendered = render_track(schedule)  # R2b runs after the render (#43 API)
    assert rendered.pcm.size == schedule.loop_length_samples
    err = io.StringIO()
    result = recall_check(schedule, SOURCE.notes, "L2", report=err)
    print(f"recall clean: {result.to_dict()}")
    assert result.f1 == 1.0
    assert result.passed
    assert not result.downgraded
    assert result.original_rung == result.effective_rung == "L2"
    assert result.filename_suffix == ""
    assert result.report_line is None
    assert err.getvalue() == ""
    assert result.expected_notes == result.rendered_notes == 8


def test_corrupted_schedule_downgrades_with_suffix_and_stderr_line() -> None:
    schedule = _schedule(melody=CORRUPTED_MELODY)
    rendered = render_track(schedule)
    assert rendered.pcm.size == schedule.loop_length_samples
    err = io.StringIO()
    result = recall_check(schedule, SOURCE.notes, "L2", report=err)
    print(f"recall corrupted: {result.to_dict()} stderr={err.getvalue().strip()!r}")
    assert result.f1 == 0.0
    assert result.f1 is not None and result.f1 < RECALL_F1_MIN
    assert not result.passed
    assert result.downgraded
    assert result.original_rung == "L2"
    assert result.effective_rung == "L1"
    assert result.filename_suffix == "-L1"
    assert "recall low: F1=0.00" in err.getvalue()
    assert result.report_line is not None
    assert result.report_line.startswith("recall low: F1=0.00")
    # Label-only effect: the schedule (and its corrupted notes) is
    # untouched -- never a silent re-render with different notes.
    assert schedule.melody is CORRUPTED_MELODY
    # Manifest/sidecar-ready payload records the downgrade; the grid
    # rung itself is unchanged.
    record = result.to_dict()
    assert record["recall_f1"] == 0.0
    assert record["rung_original"] == "L2"
    assert record["rung_effective"] == "L1"
    assert record["filename_suffix"] == "-L1"


def test_downgrade_ladder_and_l0_floor() -> None:
    schedule = _schedule(melody=CORRUPTED_MELODY)
    from_l1 = recall_check(schedule, SOURCE.notes, "L1")
    assert from_l1.effective_rung == "L0"
    assert from_l1.filename_suffix == "-L0"
    assert from_l1.downgraded
    err = io.StringIO()
    from_l0 = recall_check(schedule, SOURCE.notes, "L0", report=err)
    assert not from_l0.passed
    assert from_l0.effective_rung == "L0"  # floored: no step below L0
    assert not from_l0.downgraded
    assert from_l0.filename_suffix == "-L0"
    assert "recall low: F1=0.00" in err.getvalue()


def test_f1_exactly_at_threshold_passes() -> None:
    # Fail is F1 < 0.5 (DESIGN row): exactly 0.5 passes. 2 of 4 rendered
    # notes match by pitch class at the expected onsets.
    half = (
        NoteEvent(0.0, 0.4, 69, 1.0),
        NoteEvent(1.0, 0.4, 72, 1.0),
        NoteEvent(2.0, 0.4, 75, 1.0),  # source: 74
        NoteEvent(3.0, 0.4, 77, 1.0),  # source: 76
    )
    schedule = _schedule(melody=half, loop_repeats=1)
    result = recall_check(schedule, SOURCE.notes, "L2")
    assert result.f1 == 0.5
    assert result.passed
    assert not result.downgraded


def test_empty_source_skips_and_missing_melody_fails() -> None:
    schedule = _schedule()
    skipped = recall_check(schedule, (), "L2", report=io.StringIO())
    assert skipped.f1 is None
    assert skipped.passed
    assert skipped.effective_rung == "L2"
    assert skipped.expected_notes == 0
    assert skipped.rendered_notes == 8

    err = io.StringIO()
    missing = recall_check(_schedule(melody=None), SOURCE.notes, "L2", report=err)
    assert missing.f1 == 0.0
    assert not missing.passed
    assert missing.effective_rung == "L1"
    assert "recall low: F1=0.00" in err.getvalue()


def test_transposed_clean_schedule_passes() -> None:
    # Collection planning already shifted the schedule notes (and set
    # transpose_st); the expected PCs must follow that shift.
    shifted = tuple(
        NoteEvent(note.start, note.duration, note.midi + 3, note.confidence)
        for note in SOURCE.notes
    )
    schedule = _schedule(melody=shifted, loop_repeats=1, transpose_st=3)
    result = recall_check(schedule, SOURCE.notes, "L2")
    assert result.f1 == 1.0
    assert result.passed
    assert not result.downgraded


def test_tiling_over_multiple_units() -> None:
    tripled = tuple(
        NoteEvent(note.start + 4.0 * unit, 0.4, note.midi, 1.0)
        for unit in range(3)
        for note in SOURCE.notes
    )
    schedule = _schedule(melody=tripled, loop_repeats=3)
    result = recall_check(schedule, SOURCE.notes, "L2")
    assert result.f1 == 1.0
    assert result.expected_notes == result.rendered_notes == 12


def test_invalid_rung_and_tolerance_raise() -> None:
    with pytest.raises(ValueError, match="rung must be one of"):
        recall_check(_schedule(), SOURCE.notes, "L3")
    with pytest.raises(ValueError, match="tol_s"):
        pitch_class_f1((), (), tol_s=-0.01)
    with pytest.raises(ValueError, match="tol_s"):
        pitch_class_f1((), (), tol_s=float("nan"))


def test_pitch_class_f1_note_list_semantics() -> None:
    def n(start: float, midi: int) -> NoteEvent:
        return NoteEvent(start, 0.4, midi, 1.0)

    assert pitch_class_f1([], []) == 1.0
    assert pitch_class_f1([n(0.0, 60)], []) == 0.0
    assert pitch_class_f1([], [n(0.0, 60)]) == 0.0
    # Register folded: pitch class only.
    assert pitch_class_f1([n(0.0, 60)], [n(0.0, 72)]) == 1.0
    assert pitch_class_f1([n(0.0, 60)], [n(0.0, 61)]) == 0.0
    # Onset window is +-50 ms (RECALL_ONSET_TOL_S), boundary inclusive.
    assert RECALL_ONSET_TOL_S == 0.05
    assert pitch_class_f1([n(1.0, 60)], [n(1.05, 60)]) == 1.0
    assert pitch_class_f1([n(1.0, 60)], [n(0.95, 60)]) == 1.0
    assert pitch_class_f1([n(1.0, 60)], [n(1.051, 60)]) == 0.0
    # Greedy matching never double-counts one rendered note.
    f1 = pitch_class_f1([n(0.0, 60), n(0.0, 60)], [n(0.0, 60)])
    assert f1 == pytest.approx(2 * 1.0 * 0.5 / 1.5)
