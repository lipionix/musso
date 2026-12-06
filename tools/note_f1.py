"""Pitch-class note F1: own mir_eval-style matcher (docs/DESIGN.md, Benchmarks).

Match rule: greedy by truth onset; a prediction matches if its onset is
within +-50 ms and its pitch class (midi % 12) is equal. Register folded.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Note:
    start_s: float
    end_s: float
    midi: int


def note_f1(
    truth: list[Note], predicted: list[Note], tol_s: float = 0.05
) -> tuple[float, float, float]:
    """Return (precision, recall, f1) for pitch-class-only note matching."""
    if not truth and not predicted:
        return (1.0, 1.0, 1.0)
    if not truth or not predicted:
        return (0.0, 0.0, 0.0)

    used = [False] * len(predicted)
    matches = 0
    for note in sorted(truth, key=lambda n: n.start_s):
        best_index: int | None = None
        best_dt = tol_s + 1e-9
        for index, pred in enumerate(predicted):
            if used[index] or pred.midi % 12 != note.midi % 12:
                continue
            dt = abs(pred.start_s - note.start_s)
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
