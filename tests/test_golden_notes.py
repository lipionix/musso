"""T2.4 (#26): glue regression against synthetic ground-truth melody specs."""

import json
import math
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import write_melody_wav

from musso.transcription import NoteEvent, transcribe

FIXTURE = Path(__file__).parent / "fixtures" / "bp_golden.json"
ONSET_TOL_S = 0.050


def _load() -> dict[str, Any]:
    # Missing fixture raises -> collection/test FAILS (never skip-pass).
    return json.loads(FIXTURE.read_text())


def _match(expected: Sequence[Sequence[float]], notes: Sequence[NoteEvent]) -> int:
    """Greedy match: onset ±50 ms, pitch EXACT."""
    used: set[int] = set()
    hits = 0
    for start, _end, midi in expected:
        for idx, note in enumerate(notes):
            if idx not in used and note.midi == midi and abs(note.start - start) <= ONSET_TOL_S:
                used.add(idx)
                hits += 1
                break
    return hits


def test_fixture_header_and_no_audio() -> None:
    data = _load()
    assert data["header"]["generator"] and data["header"]["date"]
    assert set(data) == {"header", "cases"}  # JSON text only, no blobs


@pytest.mark.parametrize("case", _load()["cases"], ids=lambda c: str(c["name"]))
@pytest.mark.model
@pytest.mark.gate
def test_golden_notes(case: dict[str, Any], tmp_path: Path) -> None:
    expected: list[list[float]] = case["notes"]
    wav = write_melody_wav(
        tmp_path / "m.wav",
        [(s, e, int(m)) for s, e, m in expected],
        sample_rate=22050,
        total_seconds=float(case["total_seconds"]),
    )
    with wave.open(str(wav)) as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32)
    pcm /= 32768.0
    result = transcribe(pcm, 22050)
    assert result is not None
    assert _match(expected, result.notes) == len(expected)
    assert abs(len(result.notes) - len(expected)) <= max(1, math.ceil(0.10 * len(expected)))
