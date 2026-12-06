"""A2 segment candidates (issue #16): recurrence search on aggregated chroma."""

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pytest
from helpers import midi_to_freq

from musso.analysis import (
    SAMPLE_RATE,
    SegmentCandidate,
    analyze_coarse,
    chosen_segment,
    segment_candidates,
    segment_candidates_from_chroma,
    store_segment_candidates,
)
from musso.sidecar import FIELD_REGISTRY, Sidecar, SidecarValidationError

SR = SAMPLE_RATE


def _chord(root_midi: int, seconds: float = 2.0) -> np.ndarray:
    """Root-weighted triad (root dominates the chroma) at ``root_midi``."""
    count = int(round(seconds * SR))
    t = np.arange(count, dtype=np.float64) / SR
    samples = np.sin(2.0 * np.pi * midi_to_freq(root_midi) * t)
    for interval in (4, 7):
        samples += 0.35 * np.sin(2.0 * np.pi * midi_to_freq(root_midi + interval) * t)
    return samples.astype(np.float32)


def _section(roots: Sequence[int]) -> np.ndarray:
    """4 bars of 2 s chords (8 s section at 120 bpm)."""
    return np.concatenate([_chord(root) for root in roots])


# Verse/chorus blocks of 8 bars (V+C), separated by unique sections. Repeat
# starts are 24 s apart, inside the 2-32 s lag window.
VERSE = [57, 53, 48, 55]  # Am F C G
CHORUS = [50, 58, 46, 53]  # Dm Bb Bb F
UNIQUE_1 = [52, 56, 59, 54]
UNIQUE_2 = [49, 61, 47, 51]
UNIQUE_3 = [56, 59, 52, 54]
CHORUS_INTERVALS = [(8.0, 16.0), (32.0, 40.0), (56.0, 64.0)]


def _verse_chorus_song() -> np.ndarray:
    verse, chorus = _section(VERSE), _section(CHORUS)
    return np.concatenate(
        [
            verse,
            chorus,
            _section(UNIQUE_1),
            verse,
            chorus,
            _section(UNIQUE_2),
            verse,
            chorus,
            _section(UNIQUE_3),
        ]
    )


def _iou(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    overlap = max(0.0, min(end_a, end_b) - max(start_a, start_b))
    union = max(end_a, end_b) - min(start_a, start_b)
    return overlap / union if union > 0.0 else 0.0


def test_repeated_section_ranks_top3() -> None:
    candidates = segment_candidates(analyze_coarse(_verse_chorus_song()))
    assert len(candidates) == 3
    scores = [c.score for c in candidates]
    assert scores == sorted(scores, reverse=True)
    assert all(c.score > 0.0 for c in candidates)
    assert all(c.centroid_hz > 0.0 for c in candidates)
    # A chorus occurrence (ground truth) is hit at IoU >= 0.5 by a top-3 pick.
    assert any(
        _iou(c.start_s, c.end_s, start, end) >= 0.5
        for c in candidates
        for start, end in CHORUS_INTERVALS
    )
    # Rank 1 is a repeated 8-bar verse+chorus block occurrence.
    assert _iou(candidates[0].start_s, candidates[0].end_s, 24.0, 40.0) >= 0.5


def test_pure_loop_top1_top2_ratio() -> None:
    loop = _section(VERSE)
    pcm = np.tile(loop, 16)  # identical 4 bars throughout, 128 s
    candidates = segment_candidates(analyze_coarse(pcm))
    assert len(candidates) >= 2
    assert candidates[0].score > 0.0
    assert candidates[1].score / candidates[0].score >= 0.8
    for candidate in candidates:
        assert 8.0 - 1e-6 <= candidate.duration_s <= 32.0 + 1e-6


def test_short_file_yields_single_whole_file_candidate() -> None:
    pcm = np.concatenate([_section(VERSE), _section(CHORUS)])  # 16 s < 32 s
    candidates = segment_candidates(analyze_coarse(pcm))
    assert len(candidates) == 1
    only = candidates[0]
    assert only.start_s == pytest.approx(0.0)
    assert only.end_s == pytest.approx(len(pcm) / SR)
    assert only.centroid_hz > 0.0


def test_edge_candidate_kept_and_flagged() -> None:
    candidates = segment_candidates(analyze_coarse(_verse_chorus_song()))
    at_start = [c for c in candidates if c.start_s < 1.0]
    assert at_start, "expected a candidate starting at the file head"
    assert at_start[0].edge
    interior = [c for c in candidates if c.start_s >= 0.07 * 72.0 and c.end_s <= 0.93 * 72.0]
    assert all(not c.edge for c in interior)


def test_determinism_run_twice_identical() -> None:
    analysis = analyze_coarse(_verse_chorus_song())
    first = segment_candidates(analysis)
    second = segment_candidates(analysis)
    assert first == second
    assert chosen_segment(first) == first[0]


def test_grown_window_uses_seconds_not_frames() -> None:
    # One-hot chroma, 1.0 s aggregated frames (a grown window): P/Q patterns
    # repeat 24 s apart. Candidate times must follow seconds/window_s.
    pattern_p = [0, 1, 2, 3, 4, 5, 6, 7]
    pattern_q = [8, 9, 10, 11, 8, 9, 10, 11]
    unique_1 = [0, 0, 1, 1, 2, 2, 3, 3]
    unique_2 = [4, 4, 5, 5, 6, 6, 7, 7]
    sequence = pattern_p + pattern_q + unique_1 + pattern_p + pattern_q + unique_2
    sequence += pattern_p + pattern_q + unique_1
    chroma = np.zeros((len(sequence), 12), dtype=np.float64)
    chroma[np.arange(len(sequence)), sequence] = 1.0
    centroid = np.full(len(sequence), 500.0)
    candidates = segment_candidates_from_chroma(
        chroma, centroid, window_s=1.0, duration_s=float(len(sequence))
    )
    assert candidates
    top = candidates[0]
    assert top.start_s == pytest.approx(top.start_frame * 1.0)
    assert top.end_s == pytest.approx(top.end_frame * 1.0)
    assert 8.0 <= top.duration_s <= 32.0
    assert top.score > 0.0


def test_matrix_cap_shape_pure_loop() -> None:
    # 2400 aggregated frames (the A1 cap): SSM is 2400^2, must not crash and
    # the pure-loop ambiguity ratio must hold at chroma level too.
    cycle = np.array([0, 5, 7, 9])
    pcs = cycle[np.arange(2400) % 4]
    chroma = np.zeros((2400, 12), dtype=np.float64)
    chroma[np.arange(2400), pcs] = 1.0
    centroid = np.full(2400, 1000.0)
    candidates = segment_candidates_from_chroma(chroma, centroid, window_s=0.5, duration_s=1200.0)
    assert len(candidates) >= 2
    assert candidates[1].score / candidates[0].score >= 0.8


def test_empty_analysis_returns_no_candidates() -> None:
    assert segment_candidates(analyze_coarse(np.zeros(100, dtype=np.float32))) == ()


def test_score_edge_registry_and_sidecar_roundtrip() -> None:
    assert FIELD_REGISTRY["segments.score"] == ("A2 (#16)", "analysis")
    assert FIELD_REGISTRY["segments.edge"] == ("A2 (#16)", "analysis")

    candidates = segment_candidates(analyze_coarse(_verse_chorus_song()))
    sidecar = Sidecar(pcm_hash="b" * 64, duration_s=72.0)
    chosen = store_segment_candidates(sidecar, candidates)
    assert chosen is not None
    assert chosen == candidates[0]
    assert chosen_segment(candidates) == chosen
    assert len(sidecar.segments) == 3
    first = sidecar.segments[0]
    assert first.source == "auto"
    assert first.start_s == pytest.approx(candidates[0].start_s)
    assert first.end_s == pytest.approx(candidates[0].end_s)
    assert first.score == pytest.approx(candidates[0].score)
    assert first.edge == candidates[0].edge
    assert first.centroid_hz == pytest.approx(candidates[0].centroid_hz)
    chosen_record = cast(dict[str, Any], sidecar.chosen["chosen_segment"])
    assert chosen_record["start_s"] == pytest.approx(chosen.start_s)
    assert chosen_record["score"] == pytest.approx(chosen.score)

    loaded = Sidecar.from_dict(sidecar.to_dict())
    assert loaded.segments == sidecar.segments
    assert loaded.chosen == sidecar.chosen

    legacy = cast(dict[str, Any], sidecar.to_dict())
    legacy_segments = cast(list[dict[str, Any]], legacy["segments"])
    for segment in legacy_segments:
        del segment["score"]
        del segment["edge"]
    legacy_loaded = Sidecar.from_dict(legacy)
    assert legacy_loaded.segments[0].score is None
    assert legacy_loaded.segments[0].edge is False

    bad_score = cast(dict[str, Any], sidecar.to_dict())
    bad_segments = cast(list[dict[str, Any]], bad_score["segments"])
    bad_segments[0]["score"] = -1.0
    with pytest.raises(SidecarValidationError, match="score"):
        Sidecar.from_dict(bad_score)

    bad_edge = cast(dict[str, Any], sidecar.to_dict())
    bad_edge_segments = cast(list[dict[str, Any]], bad_edge["segments"])
    bad_edge_segments[0]["edge"] = 1
    with pytest.raises(SidecarValidationError, match="edge"):
        Sidecar.from_dict(bad_edge)


def test_chosen_segment_empty() -> None:
    assert chosen_segment(()) is None
    typed_empty: tuple[SegmentCandidate, ...] = ()
    sidecar = Sidecar(pcm_hash="c" * 64, duration_s=72.0)
    assert store_segment_candidates(sidecar, typed_empty) is None
    assert sidecar.segments == []
    assert "chosen_segment" not in sidecar.chosen
