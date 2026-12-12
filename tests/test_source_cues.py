"""Post-v1 source-cue: syllable segmentation, PCM velocities, bend/velocity
rendering, tempo-true pad timing, source percussion, full-segment unit.

Synthetic only (no audio files, no model weights): contours and PCM are
generated in-code, mirroring the bench_syllable_beat spike fixture.
"""

import hashlib
import math
from typing import cast

import numpy as np
import pytest

from musso.analysis import segment_percussion, store_segment_percussion
from musso.schedule import Key, PercEvent, Segment, SegmentSchedule, Slot, Tempo, plan_track
from musso.sidecar import Segment as SidecarSegment
from musso.sidecar import Sidecar, Tonic, TonicCandidate
from musso.single import _phrase_from_chosen, _phrase_to_chosen  # pyright: ignore[reportPrivateUsage]
from musso.synth import SynthState, render_hiss, render_lead, render_percussion
from musso.synth.render import _bar_seconds, render_range  # pyright: ignore[reportPrivateUsage]
from musso.transcription import (
    NoteEvent,
    ProcessedLine,
    notes_from_rmvpe_syllables,
    postprocess,
    velocities_from_pcm,
)

SR = 22050
H = hashlib.sha256(b"source-cue-fixture-pcm").hexdigest()


def _midi_hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def _contour(length_frames: int, voiced_ranges: list[tuple[int, int, object]]) -> np.ndarray:
    """F0 track (100 fps) from (start_frame, end_frame, midi_or_array) ranges."""
    f0 = np.zeros(length_frames, dtype=np.float64)
    for start, end, spec in voiced_ranges:
        if isinstance(spec, np.ndarray):
            f0[start:end] = spec
        else:
            f0[start:end] = _midi_hz(float(spec))  # type: ignore[arg-type]
    return f0


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2))) if len(x) else 0.0


# --- syllable segmentation ---------------------------------------------------


def test_syllables_split_on_voicing_gaps_not_pitch() -> None:
    f0 = _contour(
        120,
        [
            (10, 20, 69),  # syllable at A4, 100 ms
            (25, 35, 69),  # same pitch again after a 50 ms gap: separate syllable
            (70, 74, 74),  # short 40 ms syllable (below the 80 ms note floor)
        ],
    )
    voicing = np.where(f0 > 0, 0.9, 0.0)
    notes = notes_from_rmvpe_syllables(f0, voicing)
    assert [round(n.start, 2) for n in notes] == [0.10, 0.25, 0.70]
    assert [n.midi for n in notes] == [69, 69, 74]
    assert notes[2].duration == pytest.approx(0.04)


def test_syllable_glide_becomes_bend() -> None:
    glide = np.array([_midi_hz(69.0 + 2.0 * i / 19) for i in range(20)])
    f0 = _contour(40, [(10, 30, glide)])
    notes = notes_from_rmvpe_syllables(f0)
    assert len(notes) == 1
    (note,) = notes
    assert note.midi == 70
    assert note.bend_start_st == pytest.approx(-1.0, abs=0.15)
    assert note.bend_end_st == pytest.approx(1.0, abs=0.15)


def test_syllable_micro_gap_merges() -> None:
    f0 = _contour(60, [(10, 20, 69), (22, 32, 69)])  # 20 ms unvoiced dip inside a syllable
    notes = notes_from_rmvpe_syllables(f0)
    assert len(notes) == 1
    assert notes[0].duration == pytest.approx(0.22)


# --- PCM velocities ------------------------------------------------------------


def test_velocities_from_pcm_loud_vs_quiet() -> None:
    sr = SR
    t = np.arange(sr) / sr
    pcm = np.where(t < 0.5, 0.9 * np.sin(2 * np.pi * 220 * t), 0.09 * np.sin(2 * np.pi * 220 * t))
    notes = (NoteEvent(0.0, 0.3, 69, 0.9), NoteEvent(0.5, 0.3, 69, 0.9))
    vels = velocities_from_pcm(notes, pcm, sr)
    assert vels[0] == pytest.approx(1.0)
    assert 0.3 <= vels[1] < 0.5


def test_postprocess_preserves_velocity_and_bend() -> None:
    notes = (
        NoteEvent(0.0, 0.4, 69, 0.9, velocity=0.5, bend_start_st=-1.0, bend_end_st=1.0),
        NoteEvent(0.8, 0.4, 72, 0.9),
    )
    line = postprocess(notes)
    assert line.notes[0].velocity == pytest.approx(0.5)
    assert (line.notes[0].bend_start_st, line.notes[0].bend_end_st) == (-1.0, 1.0)
    assert line.notes[1].velocity == 1.0


def test_phrase_serialization_roundtrip_and_legacy_rows() -> None:
    phrase = ProcessedLine(
        notes=(
            NoteEvent(0.0, 0.4, 69, 0.9, velocity=0.5, bend_start_st=-1.0, bend_end_st=2.0),
            NoteEvent(0.8, 0.4, 72, 0.8),
        ),
        phrase_len_s=1.2,
        transpose_st=0,
        min_gap_s=0.1,
    )
    chosen = _phrase_to_chosen(phrase)
    rows_obj = chosen["notes"]
    assert isinstance(rows_obj, list)
    rows = cast(list[list[object]], rows_obj)
    assert len(rows[0]) == 7  # extended row
    assert len(rows[1]) == 4  # plain row stays legacy-shaped
    back = _phrase_from_chosen({"r4_phrase": chosen})
    assert back is not None
    assert back.notes == phrase.notes
    legacy = _phrase_from_chosen(
        {
            "r4_phrase": {
                "notes": [[0.0, 0.4, 69, 0.9]],
                "phrase_len_s": 0.4,
                "transpose_st": 0,
                "min_gap_s": 0.1,
            }
        }
    )
    assert legacy is not None
    assert legacy.notes[0].velocity == 1.0 and legacy.notes[0].bend_start_st == 0.0


# --- lead bend/velocity rendering ----------------------------------------------


def _lead_render(notes: tuple[NoteEvent, ...], total: int) -> np.ndarray:
    state = SynthState(seed=7, sr=SR)
    return render_lead(state, notes, total_samples=total)


def test_lead_bend_and_velocity_change_render() -> None:
    total = int(0.6 * SR)
    flat = (NoteEvent(0.0, 0.4, 69, 0.9),)
    bent = (NoteEvent(0.0, 0.4, 69, 0.9, bend_start_st=-2.0, bend_end_st=2.0),)
    quiet = (NoteEvent(0.0, 0.4, 69, 0.9, velocity=0.5),)
    out_flat = _lead_render(flat, total)
    out_bent = _lead_render(bent, total)
    out_quiet = _lead_render(quiet, total)
    assert _rms(out_flat) > 0.01 and _rms(out_bent) > 0.01
    assert not np.allclose(out_flat, out_bent)
    assert _rms(out_quiet) == pytest.approx(0.5 * _rms(out_flat), rel=0.05)


def test_lead_bend_split_invariance() -> None:
    total = int(0.6 * SR)
    split = int(0.25 * SR)
    notes = (NoteEvent(0.0, 0.4, 69, 0.9, bend_start_st=-1.0, bend_end_st=2.0),)
    whole = _lead_render(notes, total)
    state = SynthState(seed=7, sr=SR)
    part1 = render_lead(state, notes, total_samples=split)
    state.t_samples = split
    part2 = render_lead(state, notes, total_samples=total - split, start_sample=split)
    assert np.allclose(np.concatenate([part1, part2]), whole, atol=1e-9)


def test_lead_invalid_velocity_rejected() -> None:
    bad = (NoteEvent(0.0, 0.4, 69, 0.9, velocity=1.5),)
    with pytest.raises(ValueError, match="velocity"):
        _lead_render(bad, int(0.2 * SR))


# --- percussion detection + rendering ------------------------------------------


def _perc_pcm() -> np.ndarray:
    sr = SR
    t = np.arange(4 * sr) / sr
    pcm = 0.05 * np.sin(2 * np.pi * 220 * t)
    for start in (0.0, 1.0, 2.0, 3.0):  # low thumps on beat steps 0,2,4,6 (120 bpm)
        i0 = int(start * sr)
        seg = np.arange(int(0.09 * sr)) / sr
        pcm[i0 : i0 + len(seg)] += 0.9 * np.sin(2 * np.pi * 60 * seg) * np.exp(-seg / 0.03)
    rng = np.random.default_rng(1234)
    for start in (0.5, 1.5, 2.5, 3.5):  # high ticks on off-steps 1,3,5,7
        i0 = int(start * sr)
        seg_len = int(0.03 * sr)
        pcm[i0 : i0 + seg_len] += 0.7 * rng.standard_normal(seg_len)
    return pcm.astype(np.float64)


def test_segment_percussion_finds_bands_on_grid() -> None:
    events = segment_percussion(_perc_pcm(), sr=SR, tempo_bpm=120.0, bar_phase_s=0.0)
    low_starts = [round(e.start, 2) for e in events if e.kind == "low"]
    high_starts = [round(e.start, 2) for e in events if e.kind == "high"]
    assert len(low_starts) >= 3
    assert len(high_starts) >= 2
    for start in low_starts:
        assert math.isclose(start / 0.5, round(start / 0.5), abs_tol=1e-6)  # 16th grid
    assert all(0.25 <= e.velocity <= 1.0 for e in events)


def test_high_band_capped_per_bar_on_dense_hats() -> None:
    # Produced tracks repeat identical hat samples on every 16th, so a
    # peak threshold alone keeps them all (#174). The per-bar cap must
    # thin high cues to the strongest few per bar.
    sr = SR
    pcm = 0.05 * np.sin(2 * np.pi * 220 * np.arange(4 * sr) / sr)
    rng = np.random.default_rng(7)
    for step in range(32):  # every 16th at 120 bpm (0.125 s steps), equal amp
        i0 = int(step * 0.125 * sr)
        seg_len = int(0.03 * sr)
        pcm[i0 : i0 + seg_len] += 0.7 * rng.standard_normal(seg_len)
    events = segment_percussion(pcm, sr=sr, tempo_bpm=120.0, bar_phase_s=0.0)
    high = [e.start for e in events if e.kind == "high"]
    assert high
    assert sum(1 for s in high if s < 2.0) <= 6
    assert sum(1 for s in high if 2.0 <= s < 4.0) <= 6


def test_percussion_sidecar_roundtrip() -> None:
    segment = SidecarSegment(start_s=0.0, end_s=4.0)
    events = store_segment_percussion(
        segment,
        segment_percussion(_perc_pcm(), sr=SR, tempo_bpm=120.0, bar_phase_s=0.0, duration_s=4.0),
    ).percussion
    assert events
    tonic = Tonic(
        tonic_pc=0,
        mode="major",
        top2=(
            TonicCandidate(tonic_pc=0, mode="major", correlation=0.9),
            TonicCandidate(tonic_pc=7, mode="major", correlation=0.5),
        ),
        margin=0.4,
    )
    sidecar = Sidecar(pcm_hash=H, duration_s=4.0, segments=[segment], tonic=tonic)
    sidecar.validate()  # exercises _check_percussion on the stored rows
    assert segment.to_dict()["percussion"] == events


@pytest.mark.parametrize("kind", ["low", "mid", "high"])
def test_render_percussion_kinds_and_velocity(kind: str) -> None:
    total = int(0.25 * SR)
    full = render_percussion(
        SynthState(seed=11, sr=SR), (PercEvent(0.0, kind, 1.0),), total_samples=total
    )
    half = render_percussion(
        SynthState(seed=11, sr=SR), (PercEvent(0.0, kind, 0.5),), total_samples=total
    )
    assert _rms(full) > 0.005
    assert _rms(half) == pytest.approx(0.5 * _rms(full), rel=0.05)


def test_render_percussion_split_invariance() -> None:
    total = int(0.5 * SR)
    split = int(0.21 * SR)
    events = (
        PercEvent(0.0, "low", 1.0),
        PercEvent(0.0, "high", 0.8),
        PercEvent(0.15, "mid", 0.9),
        PercEvent(0.3, "low", 0.7),
        PercEvent(0.32, "mid", 0.6),
    )
    whole = render_percussion(SynthState(seed=3, sr=SR), events, total_samples=total)
    state = SynthState(seed=3, sr=SR)
    part1 = render_percussion(state, events, total_samples=split)
    part2 = render_percussion(state, events, total_samples=total - split, start_sample=split)
    assert np.allclose(np.concatenate([part1, part2]), whole, atol=1e-9)


# --- hiss drift ------------------------------------------------------------------


def test_hiss_drift_changes_level_and_splits_exactly() -> None:
    total = int(1.0 * SR)
    period = float(SR // 2)
    plain = render_hiss(SynthState(seed=5, sr=SR), total)
    drifted = render_hiss(
        SynthState(seed=5, sr=SR), total, drift_period_samples=period, drift_depth=0.22
    )
    assert _rms(drifted) > _rms(plain)
    state = SynthState(seed=5, sr=SR)
    split = total // 2
    p1 = render_hiss(state, split, drift_period_samples=period, drift_depth=0.22)
    state.t_samples = split
    p2 = render_hiss(state, total - split, drift_period_samples=period, drift_depth=0.22)
    assert np.allclose(np.concatenate([p1, p2]), drifted, atol=1e-9)


# --- tempo-true pad timing ---------------------------------------------------------


def _hand_schedule(tempo_bpm: float | None, segment_end: float = 3.0) -> SegmentSchedule:
    return SegmentSchedule(
        pcm_hash="a" * 64,
        segment=Segment(start_s=0.0, end_s=segment_end, edge=False, rank=0),
        key=Key(tonic_pc=0, mode="major"),
        tempo=Tempo(unit_bars=2, bar_phase_s=0.0, tempo_bpm=tempo_bpm),
        slots=(Slot(0, 1, 0, "maj"), Slot(1, 1, 7, "maj")),
        density_target=0.0,
        register_centre=60.0,
        loop_repeats=1,
    )


def test_bar_seconds_uses_tempo_not_segment_span() -> None:
    # Segment span 3 s over 2 slots would tile 1.5 s bars (legacy); at
    # 60 bpm a bar is 4 s and the pad must follow the tempo grid.
    assert _bar_seconds(_hand_schedule(60.0)) == pytest.approx(4.0)
    assert _bar_seconds(_hand_schedule(None)) == pytest.approx(1.5)  # legacy fallback


def test_pad_range_renders_at_tempo_bars() -> None:
    schedule = _hand_schedule(60.0)
    state = SynthState(seed=9, sr=SR)
    pcm, _ = render_range(
        schedule,
        state,
        0.0,
        8.0,
        gain_overrides={"lead": 0.0, "bass": 0.0, "hiss": 0.0, "perc": 0.0},
    )
    assert len(pcm) == 8 * SR
    assert _rms(pcm) > 0.01


# --- full-segment unit + centroid timbre in plan_track -------------------------------


def _plan_sidecar(*, centroid_hz: float | None = None) -> Sidecar:
    hints: list[int | None] = [9, 9, 5, 5, 0, 0, 7, 7] * 2  # 8 bars of half-bar hints
    segment = SidecarSegment(
        start_s=0.0,
        end_s=16.0,
        source="auto",
        centroid_hz=centroid_hz,
        tempo_bpm=120.0,
        bar_phase_s=0.0,
        unit_bars=4,
        bass_root_hints=hints,
        percussion=[[0.0, "low", 1.0], [4.0, "high", 0.8], [12.0, "low", 0.9]],
    )
    tonic = Tonic(
        tonic_pc=9,
        mode="minor",
        top2=(
            TonicCandidate(tonic_pc=9, mode="minor", correlation=0.9),
            TonicCandidate(tonic_pc=2, mode="minor", correlation=0.5),
        ),
        margin=0.4,
    )
    return Sidecar(pcm_hash=H, duration_s=16.0, segments=[segment], tonic=tonic)


def test_plan_track_uses_full_segment_unit() -> None:
    schedule = plan_track(_plan_sidecar(), sr=SR)
    assert schedule.tempo.unit_bars == 8  # 16 s at 120 bpm (2 s bars), not the 4-bar sidecar unit
    assert [slot.root_pc for slot in schedule.slots[:8]] == [9, 5, 0, 7, 9, 5, 0, 7]
    assert schedule.percussion is not None
    starts = [round(e.start, 2) for e in schedule.percussion]
    assert 12.0 in starts  # beyond the old first unit's 8 s reach
    assert 28.0 in starts  # repeated at the next 16 s unit


def test_plan_track_centroid_timbre_and_defaults() -> None:
    bright = plan_track(_plan_sidecar(centroid_hz=3000.0), sr=SR)
    assert bright.lead_duty == 0.5
    assert bright.lead_darkness == pytest.approx(0.95)
    assert bright.hiss_drift_depth == pytest.approx(0.22)
    plain = plan_track(_plan_sidecar(), sr=SR)
    assert plain.lead_duty == 0.25
    assert plain.lead_darkness == pytest.approx(0.6)
