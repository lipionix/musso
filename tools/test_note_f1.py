"""Unit tests for tools/note_f1.py on synthetic note lists."""

from note_f1 import Note, note_f1


def n(start: float, midi: int, end: float | None = None) -> Note:
    return Note(start_s=start, end_s=start + 0.25 if end is None else end, midi=midi)


def test_identical_lists_score_perfect() -> None:
    notes = [n(0.0, 60), n(0.5, 64), n(1.0, 67)]
    assert note_f1(notes, list(notes)) == (1.0, 1.0, 1.0)


def test_pitch_class_only_register_folded() -> None:
    assert note_f1([n(0.0, 60)], [n(0.0, 72)]) == (1.0, 1.0, 1.0)
    assert note_f1([n(0.0, 60)], [n(0.0, 61)]) == (0.0, 0.0, 0.0)


def test_onset_tolerance_boundary() -> None:
    assert note_f1([n(1.0, 60)], [n(1.05, 60)])[2] == 1.0
    assert note_f1([n(1.0, 60)], [n(0.95, 60)])[2] == 1.0
    assert note_f1([n(1.0, 60)], [n(1.051, 60)]) == (0.0, 0.0, 0.0)


def test_greedy_match_never_double_counts() -> None:
    truth = [n(0.0, 60), n(0.0, 60)]
    precision, recall, _ = note_f1(truth, [n(0.0, 60)])
    assert precision == 1.0
    assert recall == 0.5


def test_greedy_prefers_nearest_onset() -> None:
    truth = [n(0.0, 60), n(0.04, 60)]
    predicted = [n(0.03, 60), n(0.04, 60)]
    assert note_f1(truth, predicted) == (1.0, 1.0, 1.0)


def test_extra_and_missing_notes_lower_scores() -> None:
    truth = [n(0.0, 60), n(0.5, 62), n(1.0, 64), n(1.5, 65)]
    predicted = [n(0.0, 60), n(0.5, 62), n(2.0, 67)]
    precision, recall, f1 = note_f1(truth, predicted)
    assert precision == 2 / 3
    assert recall == 0.5
    assert abs(f1 - 2 * precision * recall / (precision + recall)) < 1e-12


def test_empty_inputs() -> None:
    assert note_f1([], []) == (1.0, 1.0, 1.0)
    assert note_f1([n(0.0, 60)], []) == (0.0, 0.0, 0.0)
    assert note_f1([], [n(0.0, 60)]) == (0.0, 0.0, 0.0)
