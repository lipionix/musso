"""T2.3 (#25): note post-processing -> loop-ready melody line (pure logic)."""

import math

import pytest
from helpers import note_event

from musso.transcription import (
    LEAD_BAND_HIGH_MIDI,
    LEAD_BAND_LOW_MIDI,
    MIN_GAP_FLOOR_S,
    MIN_GAP_MEDIAN_IOI_FRACTION,
    NoteEvent,
    postprocess,
)


def _intervals(notes: tuple[NoteEvent, ...]) -> list[int]:
    return [notes[i + 1].midi - notes[i].midi for i in range(len(notes) - 1)]


def _iois(notes: tuple[NoteEvent, ...]) -> list[float]:
    return [notes[i + 1].start - notes[i].start for i in range(len(notes) - 1)]


def test_fast_16ths_at_140bpm_survive_and_intervals_preserved() -> None:
    ioi = 60.0 / 140.0 / 4.0  # 16th at 140 bpm
    pattern = [72, 74, 76, 77, 76, 74, 72, 74]
    notes = tuple(note_event(i * ioi, 0.09, pattern[i % len(pattern)]) for i in range(32))
    result = postprocess(notes)
    assert len(result.notes) >= math.ceil(0.8 * len(notes))
    assert len(result.notes) == len(notes)
    assert result.min_gap_s == pytest.approx(
        max(MIN_GAP_FLOOR_S, MIN_GAP_MEDIAN_IOI_FRACTION * ioi)
    )
    assert _intervals(result.notes) == _intervals(notes)
    assert _iois(result.notes) == pytest.approx(_iois(notes))
    assert result.notes[0].start == 0.0
    assert result.transpose_st % 12 == 0


def test_repeated_note_hook_survives_thinning() -> None:
    notes = (
        note_event(0.0, 0.4, 72),
        note_event(0.5, 0.4, 74),
        note_event(1.0, 0.4, 76),
        note_event(1.5, 0.07, 79),
        note_event(1.58, 0.07, 79),
        note_event(1.66, 0.07, 79),
        note_event(1.74, 0.07, 79),
        note_event(2.5, 0.4, 76),
        note_event(3.0, 0.4, 74),
        note_event(3.5, 0.4, 72),
    )
    result = postprocess(notes)
    # Median IOI 0.5 s -> min-gap 0.15 s > the run's 0.08 s IOIs, yet the
    # repeated-note run is protected and survives intact.
    assert result.min_gap_s == pytest.approx(0.15)
    assert [note.midi for note in result.notes] == [72, 74, 76, 79, 79, 79, 79, 76, 74, 72]


def test_close_low_salience_note_is_thinned() -> None:
    notes = (
        note_event(0.0, 0.4, 72, 0.95),
        note_event(0.06, 0.05, 73, 0.1),
        note_event(0.5, 0.4, 74, 0.95),
        note_event(1.0, 0.4, 76, 0.95),
        note_event(1.5, 0.4, 77, 0.95),
        note_event(2.0, 0.4, 76, 0.95),
    )
    result = postprocess(notes)
    assert [note.midi for note in result.notes] == [72, 74, 76, 77, 76]
    assert all(ioi >= result.min_gap_s for ioi in _iois(result.notes))


def test_min_gap_has_no_upper_cap() -> None:
    notes = tuple(note_event(4.0 * i, 0.5, midi) for i, midi in enumerate([72, 74, 76]))
    result = postprocess(notes)
    assert result.min_gap_s == pytest.approx(1.2)  # 0.3 x 4 s, old 0.35 s cap banned
    assert result.min_gap_s > 0.35


def test_whole_line_octave_transpose_into_band() -> None:
    notes = tuple(note_event(0.5 * i, 0.3, midi) for i, midi in enumerate([48, 50, 52, 55]))
    result = postprocess(notes)
    assert result.transpose_st == 24
    assert [note.midi for note in result.notes] == [72, 74, 76, 79]
    assert _intervals(result.notes) == [2, 2, 3]


def test_wide_line_is_never_per_note_folded() -> None:
    notes = tuple(note_event(0.5 * i, 0.3, midi) for i, midi in enumerate([60, 72, 84]))
    result = postprocess(notes)
    assert result.transpose_st == 0
    assert [note.midi for note in result.notes] == [60, 72, 84]
    assert _intervals(result.notes) == [12, 12]
    assert max(note.midi for note in result.notes) > LEAD_BAND_HIGH_MIDI


def test_no_chord_snapping_pitch_classes_preserved() -> None:
    midis = [61, 66, 70, 73]
    notes = tuple(note_event(0.5 * i, 0.3, midi) for i, midi in enumerate(midis))
    result = postprocess(notes)
    assert [note.midi % 12 for note in result.notes] == [midi % 12 for midi in midis]
    assert [note.midi - midi for note, midi in zip(result.notes, midis, strict=True)] == [
        result.transpose_st
    ] * len(midis)
    assert all(LEAD_BAND_LOW_MIDI <= note.midi <= LEAD_BAND_HIGH_MIDI for note in result.notes[:2])


def test_dominant_line_picks_melody_over_harmony_and_bass() -> None:
    melody = [72, 74, 76, 77]
    notes: list[NoteEvent] = []
    for i, midi in enumerate(melody):
        start = 0.5 * i
        notes.append(note_event(start, 0.4, 48, 0.45))  # bass
        notes.append(note_event(start, 0.4, midi, 0.95))  # melody
        notes.append(note_event(start, 0.4, midi + 12, 0.4))  # octave harmonic
    result = postprocess(tuple(notes))
    assert [note.midi % 12 for note in result.notes] == [midi % 12 for midi in melody]
    assert len(result.notes) == len(melody)


def _two_phrases(offset: float = 0.0) -> tuple[NoteEvent, ...]:
    starts = [0.0, 0.5, 1.0, 1.5, 4.0, 4.5, 5.0, 5.5]
    midis = [72, 74, 76, 74, 74, 76, 77, 76]
    return tuple(
        note_event(offset + start, 0.4, midi) for start, midi in zip(starts, midis, strict=True)
    )


def test_phrase_cut_at_gap_near_target_and_loop_local_time() -> None:
    result = postprocess(_two_phrases(offset=10.0), target_phrase_len_s=1.9)
    assert [note.midi for note in result.notes] == [72, 74, 76, 74]
    assert result.phrase_len_s == pytest.approx(1.9)
    assert result.notes[0].start == 0.0
    assert _iois(result.notes) == pytest.approx([0.5, 0.5, 0.5])


def test_phrase_cut_with_bar_grid() -> None:
    result = postprocess(
        _two_phrases(offset=10.0),
        target_phrase_len_s=2.0,
        bar_period_s=2.0,
        bar_phase_s=10.0,
    )
    assert [note.midi for note in result.notes] == [72, 74, 76, 74]
    assert result.phrase_len_s == pytest.approx(1.9)


def test_no_target_keeps_whole_line_as_phrase() -> None:
    result = postprocess(_two_phrases(offset=3.25))
    assert len(result.notes) == 8
    assert result.notes[0].start == 0.0
    assert result.phrase_len_s == pytest.approx(5.9)


def test_empty_and_singlenote_event() -> None:
    empty = postprocess(())
    assert empty.notes == ()
    assert empty.phrase_len_s == 0.0
    assert empty.transpose_st == 0
    assert empty.min_gap_s == MIN_GAP_FLOOR_S

    single = postprocess((note_event(2.0, 0.5, 60, 0.8),))
    assert single.notes[0].start == 0.0
    assert single.notes[0].midi == 72
    assert single.phrase_len_s == pytest.approx(0.5)


def test_invalid_inputs_raise() -> None:
    notes = (note_event(0.0, 0.4, 72), note_event(0.5, 0.4, 74))
    with pytest.raises(ValueError, match="target_phrase_len_s"):
        postprocess(notes, target_phrase_len_s=0.0)
    with pytest.raises(ValueError, match="together"):
        postprocess(notes, bar_period_s=2.0)
    with pytest.raises(ValueError, match="finite"):
        postprocess((note_event(float("nan"), 0.4, 72),))
    with pytest.raises(ValueError, match="finite"):
        postprocess((note_event(0.0, -0.1, 72),))
