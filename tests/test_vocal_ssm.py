"""A2b vocal SSM term (issue #21): RMVPE contour rescoring of A2 candidates.

Acceptance scope, stated precisely:

- Pure semantics (no model): F0 -> pitch-class rows on the A2 0.5 s grid,
  repeated-contour counting reusing A2's run constants, term scaling, and
  the rescoring wrapper's breakdown/ranking -- exercised on synthetic F0
  tracks and on the generated fixture below.
- Model acceptance: synthetic loop-beat fixture (uniform beat bed +
  wandering-bass decoy sections whose *instrumental* chroma repeats but
  whose sung/RMVPE contour does not) plus sung-contour chorus sections
  (formant melody, identical hook ×3). The chorus candidate ranks top1
  WITH the vocal term via real RMVPE on generated 22050 Hz audio, while
  the recorded no-term (base A2) ranking puts a decoy block top1. The
  decoy sections are pitched pads with a wandering bass line that differs
  per occurrence: aggregated chroma (A2) still repeats (cosine >=0.87 in
  the fixture design), but the RMVPE pitch-class sequence does not, so
  their vocal term stays 0.

Fixture layout (8 s units): D16(0-16) C(16-24) D16(24-40) C(40-48)
U(48-56) C(56-64). Base A2 top-3 is [D+C 0-24, D+C 24-48, C 40-48];
with the vocal term the C candidate at 40-48 (2 distinct repeats:
16-24 backward at lag 24 s, 56-64 forward at lag 16 s) wins.

Model tests skip (with a visible skip count) when the 361 MB XDG-cache
weights are absent; they never pass silently over a missing model.
"""

import math
from pathlib import Path

import numpy as np
import pytest
from helpers import midi_to_freq

from musso.analysis import (
    VOCAL_TERM_WEIGHT,
    CoarseAnalysis,
    VocalSegmentCandidate,
    analyze_coarse,
    segment_candidates,
    segment_candidates_with_vocal,
    segment_candidates_with_vocal_from_pcm,
    vocal_chroma_from_f0,
    vocal_repeat_count,
    vocal_repeat_term,
)
from musso.transcription import RmvpeContour, RmvpeTranscription, rmvpe_contour, rmvpe_model_path

SR = 22050
HOOK = [69, 72, 76, 79, 81, 79, 76, 72]
CHORUS_INTERVALS = [(16.0, 24.0), (40.0, 48.0), (56.0, 64.0)]


def _pad_prog(roots: list[int], amp: float) -> np.ndarray:
    """Root-weighted triad pad, 2 s per chord."""
    out: list[np.ndarray] = []
    for root in roots:
        count = int(2.0 * SR)
        t = np.arange(count, dtype=np.float64) / SR
        samples = np.sin(2.0 * np.pi * midi_to_freq(root) * t)
        for interval in (4, 7):
            samples += 0.35 * np.sin(2.0 * np.pi * midi_to_freq(root + interval) * t)
        out.append(amp * samples)
    return np.concatenate(out)


def _bass_line(midis: list[int], amp: float = 0.2) -> np.ndarray:
    """Constant sine per 2 s note (the decoys' wandering bass)."""
    out = np.zeros(int(2.0 * len(midis) * SR))
    for index, midi in enumerate(midis):
        count = int(2.0 * SR)
        t = np.arange(count, dtype=np.float64) / SR
        out[index * count : (index + 1) * count] = amp * np.sin(
            2.0 * np.pi * midi_to_freq(midi) * t
        )
    return out


def _beat(total_s: float, seed: int, amp: float = 0.15) -> np.ndarray:
    """Sparse offbeat noise bursts: the uniform loop-beat bed."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(total_s * SR))
    burst = int(0.06 * SR)
    decay = np.exp(-np.arange(burst) / (0.02 * SR))
    for tick in range(int(total_s * 2)):
        start = int((tick * 0.5 + 0.25) * SR)
        if start + burst <= out.shape[0]:
            out[start : start + burst] = rng.standard_normal(burst) * amp * decay
    return out


def _melody(midis: list[int], amp: float = 0.5) -> np.ndarray:
    """Formant-ish sung line: harmonic stack, 1 s notes, fixed vibrato."""
    out = np.zeros(int(1.0 * len(midis) * SR))
    for index, midi in enumerate(midis):
        count = int(1.0 * SR)
        t = np.arange(count, dtype=np.float64) / SR
        f0 = midi_to_freq(midi)
        inst_freq = f0 * (1.0 + 0.006 * np.sin(2.0 * np.pi * 5.5 * t))
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / SR
        tone = np.zeros(count)
        for harmonic in range(1, 25):
            freq = harmonic * f0
            if freq > 8000:
                break
            envelope = sum(
                amp_h * math.exp(-0.5 * ((freq - centre) / width) ** 2)
                for centre, width, amp_h in (
                    (500.0, 250.0, 1.0),
                    (1500.0, 400.0, 0.7),
                    (2500.0, 500.0, 0.4),
                )
            )
            tone += (envelope / math.sqrt(harmonic)) * np.sin(harmonic * phase)
        tone *= amp / max(float(np.max(np.abs(tone))), 1e-9)
        attack = int(0.01 * SR)
        release = int(0.03 * SR)
        tone[:attack] *= np.linspace(0.0, 1.0, attack)
        tone[-release:] *= np.linspace(1.0, 0.0, release)
        out[index * count : (index + 1) * count] = tone
    return out


_DECOY_PROG = [57, 53, 48, 55, 50, 58, 46, 53]  # 16 s, 8 chords
_CHORUS_PROG = [52, 56, 59, 54]
_UNIQUE_PROG = [49, 61, 47, 51]
_BASS_A = [36, 41, 38, 43, 36, 41, 38, 43]
_BASS_B = [43, 38, 41, 36, 43, 38, 41, 36]


def _fixture_pcm() -> np.ndarray:
    """D16 C8 D16 C8 U8 C8 (64 s): decoy blocks win base A2, chorus wins vocal."""
    decoy_a = (_pad_prog(_DECOY_PROG, 0.3) + _bass_line(_BASS_A) + _beat(16.0, 1)).astype(
        np.float32
    )
    decoy_b = (_pad_prog(_DECOY_PROG, 0.3) + _bass_line(_BASS_B) + _beat(16.0, 3)).astype(
        np.float32
    )
    chorus = [
        (_pad_prog(_CHORUS_PROG, 0.12) + _beat(8.0, seed) + _melody(HOOK)).astype(np.float32)
        for seed in (2, 4, 6)
    ]
    unique = (_pad_prog(_UNIQUE_PROG, 0.2) + _beat(8.0, 5)).astype(np.float32)
    return np.concatenate([decoy_a, chorus[0], decoy_b, chorus[1], unique, chorus[2]])


def _synthetic_f0() -> np.ndarray:
    """100 fps F0: hook at chorus sections, differing bass lines at decoys."""
    f0 = np.zeros(int(64 * 100))
    sections: list[tuple[int, list[int], float]] = [
        (16, HOOK, 1.0),
        (40, HOOK, 1.0),
        (56, HOOK, 1.0),
        (0, _BASS_A, 2.0),
        (24, _BASS_B, 2.0),
    ]
    for section_start, midis, note_s in sections:
        for index, midi in enumerate(midis):
            start = int((section_start + index * note_s) * 100)
            stop = int((section_start + (index + 1) * note_s) * 100)
            f0[start:stop] = midi_to_freq(midi)
    return f0


def _iou(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    overlap = max(0.0, min(end_a, end_b) - max(start_a, start_b))
    union = max(end_a, end_b) - min(start_a, start_b)
    return overlap / union if union > 0.0 else 0.0


@pytest.fixture(scope="module")
def fixture_pcm() -> np.ndarray:
    return _fixture_pcm()


@pytest.fixture(scope="module")
def fixture_analysis(fixture_pcm: np.ndarray) -> CoarseAnalysis:
    return analyze_coarse(fixture_pcm)


# --- pure F0 -> chroma aggregation ----------------------------------------


def test_vocal_chroma_aggregation_and_voicing() -> None:
    track = np.array([440.0] * 50 + [261.63] * 50 + [0.0] * 50 + [880.0] * 50)
    rows = vocal_chroma_from_f0(track)
    assert rows.shape == (4, 12)
    assert rows[0, 9] == pytest.approx(1.0)  # A4, whole 0.5 s window voiced
    assert rows[1, 0] == pytest.approx(1.0)  # C4
    assert rows[2].sum() == pytest.approx(0.0)  # unvoiced window stays zero
    assert rows[3, 9] == pytest.approx(1.0)  # A5 folds by pitch class to 9

    # Mixed window: histogram over voiced frames only, normalised to sum 1.
    mixed = np.array([440.0] * 25 + [261.63] * 25)
    mixed_rows = vocal_chroma_from_f0(mixed)
    assert mixed_rows[0, 9] == pytest.approx(0.5)
    assert mixed_rows[0, 0] == pytest.approx(0.5)

    # Explicit voiced mask ANDs with f0 > 0.
    mask = np.zeros(200, dtype=bool)
    mask[:50] = True
    masked = vocal_chroma_from_f0(track, voiced=mask)
    assert masked[0, 9] == pytest.approx(1.0)
    assert masked[1:].sum() == pytest.approx(0.0)

    # Out-of-band pitches (MIDI <21 / >108) are gated like A1 chroma.
    assert vocal_chroma_from_f0(np.array([20.0] * 50 + [5000.0] * 50)).sum() == 0.0

    # n_windows pads with zero rows / truncates (grid alignment control).
    assert vocal_chroma_from_f0(track, n_windows=6).shape == (6, 12)
    assert vocal_chroma_from_f0(track, n_windows=2).shape == (2, 12)
    assert vocal_chroma_from_f0(np.empty(0)).shape == (0, 12)


def test_vocal_chroma_validation() -> None:
    with pytest.raises(ValueError, match="1-D"):
        vocal_chroma_from_f0(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="non-finite"):
        vocal_chroma_from_f0(np.array([np.nan]))
    with pytest.raises(ValueError, match=">= 0"):
        vocal_chroma_from_f0(np.array([-220.0]))
    with pytest.raises(ValueError, match="voiced shape"):
        vocal_chroma_from_f0(np.full(20, 220.0), voiced=np.zeros(3, dtype=bool))
    with pytest.raises(ValueError, match="frame_dt_s"):
        vocal_chroma_from_f0(np.array([220.0]), frame_dt_s=0.0)
    with pytest.raises(ValueError, match="window_s"):
        vocal_chroma_from_f0(np.array([220.0]), window_s=-1.0)
    with pytest.raises(ValueError, match="n_windows"):
        vocal_chroma_from_f0(np.array([220.0]), n_windows=-1)


# --- pure repeated-contour counting ----------------------------------------


_PATTERN = [0, 2, 4, 7, 9, 11, 7, 4, 0, 2, 4, 7, 9, 11, 9, 7]


def _pattern_chroma(broken: bool = False) -> np.ndarray:
    """112 windows: one-hot pattern (16 windows = 8 s) at starts 0, 32, 64."""
    chroma = np.zeros((112, 12), dtype=np.float64)
    for start in (0, 32, 64):
        for offset, pc in enumerate(_PATTERN):
            chroma[start + offset, pc] = 1.0
    if broken:
        chroma[32 + 5, (_PATTERN[5] + 1) % 12] = 1.0
        chroma[32 + 5, _PATTERN[5]] = 0.0
    return chroma


def test_vocal_repeat_count_runs_and_thinning() -> None:
    chroma = _pattern_chroma()
    # Repeats at lag 16 s (32w) and 32 s (64w), thinned >=16 s apart: both kept.
    assert vocal_repeat_count(chroma, 0, 16) == 2
    # Backward side counts symmetrically.
    assert vocal_repeat_count(chroma, 64, 80) == 2
    # One mismatched window breaks the lag-16 s repeat's full-span run.
    assert vocal_repeat_count(_pattern_chroma(broken=True), 0, 16) == 1
    # Unvoiced (all-zero) span never repeats; sub-minimum-run span counts 0.
    assert vocal_repeat_count(chroma, 80, 96) == 0
    assert vocal_repeat_count(chroma, 0, 8) == 0


def test_vocal_repeat_count_validation() -> None:
    chroma = _pattern_chroma()
    with pytest.raises(ValueError, match="shape"):
        vocal_repeat_count(np.zeros((10, 6)), 0, 2)
    with pytest.raises(ValueError, match="non-finite"):
        vocal_repeat_count(np.full((20, 12), np.inf), 0, 16)
    with pytest.raises(ValueError, match="start_frame < end_frame"):
        vocal_repeat_count(chroma, 8, 8)
    with pytest.raises(ValueError, match="start_frame < end_frame"):
        vocal_repeat_count(chroma, 0, 999)
    with pytest.raises(ValueError, match="window_s"):
        vocal_repeat_count(chroma, 0, 16, window_s=0.0)


def test_vocal_repeat_term_scaling() -> None:
    assert VOCAL_TERM_WEIGHT == pytest.approx(1.0)
    f0 = np.zeros(112 * 50)
    for start_window in (0, 32, 64):
        for offset, pc in enumerate(_PATTERN):
            lo = (start_window + offset) * 50
            f0[lo : lo + 50] = midi_to_freq(60 + pc)
    # 2 distinct repeats x min(8 s, 32 s) at weight 1.0 (A2-score units).
    assert vocal_repeat_term(f0, 0, 16) == pytest.approx(16.0)
    assert vocal_repeat_term(f0, 0, 16, weight=2.5) == pytest.approx(40.0)
    assert vocal_repeat_term(f0, 0, 16, weight=0.0) == pytest.approx(0.0)
    # Unvoiced span: no repeats, no term.
    assert vocal_repeat_term(f0, 80, 96) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="weight"):
        vocal_repeat_term(f0, 0, 16, weight=-1.0)


# --- rescoring wrapper (synthetic F0, no model) ----------------------------


def test_fixture_base_ranking_recorded(fixture_analysis: CoarseAnalysis) -> None:
    """No-term ranking: decoy D+C blocks beat the pure chorus candidate."""
    base = segment_candidates(fixture_analysis)
    assert [(c.start_s, c.score) for c in base] == [(0.0, 24.0), (24.0, 24.0), (40.0, 16.0)]
    # Rank-1 base span is a decoy block, not a chorus occurrence.
    assert (
        max(_iou(base[0].start_s, base[0].end_s, start, end) for start, end in CHORUS_INTERVALS)
        < 0.5
    )


def test_with_vocal_synthetic_f0_flips_rank1(fixture_analysis: CoarseAnalysis) -> None:
    f0 = _synthetic_f0()
    scored = segment_candidates_with_vocal(fixture_analysis, f0)
    assert [item.start_s for item in scored] == [40.0, 0.0, 24.0]
    top = scored[0]
    assert (top.start_s, top.end_s) == pytest.approx((40.0, 48.0))
    assert max(
        _iou(top.start_s, top.end_s, start, end) for start, end in CHORUS_INTERVALS
    ) == pytest.approx(1.0)
    # Breakdown: base + vocal term (2 repeats x 8 s), decoys repeat 0 vocally.
    assert top.base_score == pytest.approx(16.0)
    assert top.vocal_repeats == 2
    assert top.vocal_term == pytest.approx(16.0)
    assert top.score == pytest.approx(top.base_score + top.vocal_term)
    assert [(item.vocal_repeats, item.vocal_term) for item in scored[1:]] == [(0, 0.0), (0, 0.0)]
    # Ordering differs from the recorded no-term ranking; weight 0 restores it.
    base = segment_candidates(fixture_analysis)
    assert [item.start_s for item in scored] != [c.start_s for c in base]
    zero = segment_candidates_with_vocal(fixture_analysis, f0, weight=0.0)
    assert [item.start_s for item in zero] == [c.start_s for c in base]
    assert all(item.vocal_term == 0.0 for item in zero)


def test_with_vocal_contour_duck_types(fixture_analysis: CoarseAnalysis) -> None:
    f0 = _synthetic_f0()
    contour = RmvpeContour(f0_hz=f0, voicing=np.ones_like(f0))
    via_contour = segment_candidates_with_vocal(fixture_analysis, contour)
    via_track = segment_candidates_with_vocal(fixture_analysis, f0)
    assert via_contour == via_track
    transcription = RmvpeTranscription(notes=(), contour=contour)
    assert segment_candidates_with_vocal(fixture_analysis, transcription) == via_track


def test_with_vocal_validation_and_empty(fixture_analysis: CoarseAnalysis) -> None:
    f0 = _synthetic_f0()
    with pytest.raises(TypeError, match="f0_source"):
        segment_candidates_with_vocal(fixture_analysis, "not-f0")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 0"):
        segment_candidates_with_vocal(fixture_analysis, np.array([-1.0, 220.0]))
    with pytest.raises(ValueError, match="weight"):
        segment_candidates_with_vocal(fixture_analysis, f0, weight=-0.5)
    with pytest.raises(ValueError, match="voiced shape"):
        segment_candidates_with_vocal(fixture_analysis, f0, voiced=np.zeros(3, dtype=bool))
    empty = analyze_coarse(np.zeros(100, dtype=np.float32))
    assert segment_candidates_with_vocal(empty, f0) == ()
    with pytest.raises(ValueError, match="sample_rate must be 22050"):
        segment_candidates_with_vocal_from_pcm(fixture_analysis, f0, sample_rate=44100)


def test_vocal_candidate_record_fields(fixture_analysis: CoarseAnalysis) -> None:
    scored = segment_candidates_with_vocal(fixture_analysis, _synthetic_f0())
    top: VocalSegmentCandidate = scored[0]
    assert top.duration_s == pytest.approx(top.end_s - top.start_s)
    assert top.candidate.score == pytest.approx(top.base_score)


# --- model-backed acceptance (skip loudly when weights absent) -------------


@pytest.fixture(scope="module")
def rmvpe_path() -> Path:
    path = rmvpe_model_path()
    if not path.is_file():
        pytest.skip(
            f"RMVPE weights absent at {path} (361 MB XDG-cache fetch; "
            "see THIRD_PARTY.md) — skipping RMVPE model tests"
        )
    return path


@pytest.fixture(scope="module")
def fixture_contour(fixture_pcm: np.ndarray, rmvpe_path: Path) -> RmvpeContour:
    _ = rmvpe_path  # skip gate: shared module tests skip together without weights
    contour = rmvpe_contour(fixture_pcm, SR)
    assert contour is not None
    return contour


def test_rmvpe_chorus_ranks_top1_with_vocal_term(
    fixture_analysis: CoarseAnalysis, fixture_contour: RmvpeContour
) -> None:
    base = segment_candidates(fixture_analysis)
    # No-term ranking recorded: decoy block top1 (same as the synthetic-F0 run).
    assert [(c.start_s, c.score) for c in base] == [(0.0, 24.0), (24.0, 24.0), (40.0, 16.0)]

    scored = segment_candidates_with_vocal(fixture_analysis, fixture_contour)
    assert [item.start_s for item in scored] != [c.start_s for c in base]
    top = scored[0]
    assert (top.start_s, top.end_s) == pytest.approx((40.0, 48.0))
    assert max(
        _iou(top.start_s, top.end_s, start, end) for start, end in CHORUS_INTERVALS
    ) == pytest.approx(1.0)
    assert top.base_score == pytest.approx(16.0)
    assert top.vocal_repeats == 2
    assert top.vocal_term == pytest.approx(16.0)
    assert top.score == pytest.approx(32.0)
    assert [(item.vocal_repeats, item.vocal_term) for item in scored[1:]] == [(0, 0.0), (0, 0.0)]


def test_rmvpe_weight_zero_reproduces_base_ranking(
    fixture_analysis: CoarseAnalysis, fixture_contour: RmvpeContour
) -> None:
    base = segment_candidates(fixture_analysis)
    zero = segment_candidates_with_vocal(fixture_analysis, fixture_contour, weight=0.0)
    assert [item.start_s for item in zero] == [c.start_s for c in base]
    assert all(item.vocal_term == 0.0 for item in zero)


def test_from_pcm_end_to_end(
    fixture_pcm: np.ndarray,
    fixture_analysis: CoarseAnalysis,
    rmvpe_path: Path,
) -> None:
    _ = rmvpe_path
    scored = segment_candidates_with_vocal_from_pcm(fixture_analysis, fixture_pcm)
    assert scored[0].start_s == pytest.approx(40.0)
    assert scored[0].vocal_repeats == 2


def test_from_pcm_model_failure_keeps_base_ranking(
    fixture_pcm: np.ndarray,
    fixture_analysis: CoarseAnalysis,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("RMVPE_MODEL_PATH", "/nonexistent/rmvpe.onnx")
    base = segment_candidates(fixture_analysis)
    scored = segment_candidates_with_vocal_from_pcm(fixture_analysis, fixture_pcm[:SR])
    assert [item.start_s for item in scored] == [c.start_s for c in base]
    assert all(item.vocal_term == 0.0 and item.vocal_repeats == 0 for item in scored)
    assert "vocal term is 0" in caplog.text
