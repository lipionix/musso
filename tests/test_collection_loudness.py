"""C3 (#49): two-pass loudness levelling.

Acceptance (issue #49): synthetic 3-track collection post-level —
adjacent per-track integrated LU diffs <=1.0 LU, full-set range
<=1.0 LU, TP <=-1.0 dBTP; boundary step (integrated LUFS over
[join-3s, join] vs [join, join+3s]) <=3 LU at every join; no post-crush
gain anywhere (gains only in schedule/render params pre-crush).
Synthetic seconds-scale schedules only (shortened units, as #48's
Verify allows); the three fitted tracks differ by +-3 dB overall gain
so pass 1 shows ~6 LU of range to level away.
"""

import hashlib

import numpy as np
import pytest

import musso.synth as synth_pkg
from musso.constants import SAMPLE_RATE
from musso.loudness import true_peak_dbfs
from musso.plan import CollectionPlan, PlannedTrack
from musso.schedule import Gains, Key, Segment, SegmentSchedule, Slot, Tempo
from musso.synth import (
    LEVEL_ADJACENT_MAX_LU,
    LEVEL_BOUNDARY_MAX_LU,
    LEVEL_COMMON_MAX_DB,
    LEVEL_RANGE_MAX_LU,
    LEVEL_TRIM_MAX_DB,
    LevelledCollection,
    LevellingReport,
    finalize,
    level_collection,
    level_master,
    render_master,
)
from musso.transcription import NoteEvent

SR = SAMPLE_RATE

C_MAJ = Key(0, "major")
F_MAJ = Key(5, "major")


def _schedule(
    key: Key,
    *,
    tag: str,
    factor: float = 1.0,
    roots: tuple[int, int] = (0, 7),
    repeats: int = 2,
    tempo_bpm: float = 120.0,
    gains: Gains | None = None,
) -> SegmentSchedule:
    unit_s = 2 * (4.0 * 60.0 / tempo_bpm)  # 2-bar unit (as the #48 fixture)
    loop_s = unit_s * repeats
    melody: list[NoteEvent] = []
    bassline: list[NoteEvent] = []
    for unit in range(repeats):
        for offset, midi in ((0.0, 72), (0.5, 74), (1.0, 76), (1.5, 79)):
            start = unit * unit_s + offset
            if start < loop_s:
                melody.append(NoteEvent(start, 0.4, midi, 1.0))
        for offset, dur, midi in ((0.5, 1.0, 48), (2.5, 0.5, 43)):
            start = unit * unit_s + offset
            if start < loop_s:
                bassline.append(NoteEvent(start, dur, midi, 1.0))
    return SegmentSchedule(
        pcm_hash=hashlib.sha256(f"collection-loudness-{tag}".encode()).hexdigest(),
        segment=Segment(0.0, loop_s, False, 0),
        key=key,
        tempo=Tempo(2, 0.0, tempo_bpm=tempo_bpm),
        slots=tuple(Slot(i, 1, roots[i % 2], "major") for i in range(2 * repeats)),
        density_target=0.5,
        register_centre=69.0,
        melody=tuple(melody),
        bassline=tuple(bassline),
        gains=gains
        if gains is not None
        else Gains(pad=1.0 * factor, lead=0.4 * factor, bass=0.6 * factor, hiss=0.8 * factor),
        loop_repeats=repeats,
        sr=SR,
    )


def _planned(
    input_index: int,
    schedule: SegmentSchedule,
    *,
    fits: bool = True,
    reason: str | None = None,
) -> PlannedTrack:
    return PlannedTrack(
        input_index=input_index,
        path=None,
        schedule=schedule,
        source_key=schedule.key,
        target_key=schedule.key,
        shift_st=0,
        fits=fits,
        reason=reason,
    )


def _print_table(report: LevellingReport) -> None:
    print(
        f"levelling: common presafety={report.common_presafety_db:+.2f} dB "
        f"safety={report.tp_safety_gain_db:+.2f} dB final={report.common_db:+.2f} dB | "
        f"master I {report.master_integrated_before_lufs:.2f} -> "
        f"{report.master_integrated_after_lufs:.2f} LUFS, TP "
        f"{report.master_true_peak_before_dbtp:.2f} -> "
        f"{report.master_true_peak_after_dbtp:.2f} dBTP | "
        f"adjacent {report.adjacent_before_lu:.2f} -> {report.adjacent_after_lu:.2f} LU, "
        f"range {report.range_before_lu:.2f} -> {report.range_after_lu:.2f} LU"
    )
    for track in report.tracks:
        print(
            f"  track[{track.input_index}] I {track.integrated_before_lufs:.2f} -> "
            f"{track.integrated_after_lufs:.2f} LUFS (trim {track.trim_db:+.2f} dB), "
            f"TP {track.true_peak_before_dbtp:.2f} -> {track.true_peak_after_dbtp:.2f} dBTP"
        )
    for step in report.boundary_steps:
        print(
            f"  join[{step.join_index}]@{step.at_sample} step "
            f"{step.before_step_lu:+.2f} -> {step.after_step_lu:+.2f} LU"
        )
    print(
        f"  gates adj<={LEVEL_ADJACENT_MAX_LU}LU:{report.adjacent_pass} "
        f"range<={LEVEL_RANGE_MAX_LU}LU:{report.range_pass} "
        f"boundary<={LEVEL_BOUNDARY_MAX_LU}LU:{report.boundary_pass} "
        f"TP<=-1.0dBTP:{report.true_peak_pass} passed={report.passed}"
    )


@pytest.fixture(scope="module")
def levelled_main() -> LevelledCollection:
    """3 fitted +-3 dB tracks (8 s loops) + 1 standalone-only outlier."""
    db3 = 10.0 ** (3.0 / 20.0)
    plan = CollectionPlan(
        (
            _planned(0, _schedule(C_MAJ, tag="a", factor=1.0, roots=(0, 7))),
            _planned(1, _schedule(C_MAJ, tag="b", factor=1.0 / db3, roots=(7, 5))),
            _planned(2, _schedule(C_MAJ, tag="c", factor=db3, roots=(5, 0))),
            _planned(
                3,
                _schedule(F_MAJ, tag="outlier", roots=(4, 11), repeats=1),
                fits=False,
                reason="standalone only (fixture outlier)",
            ),
        )
    )
    return level_collection(plan)


def test_all_three_gates_and_tp_after_levelling(levelled_main: LevelledCollection) -> None:
    result = levelled_main
    assert result.master is not None and result.report is not None
    report = result.report
    _print_table(report)
    # Before: ~6 LU of range exists to level away (the fixture is real).
    assert report.range_before_lu > 4.0
    assert report.adjacent_before_lu > 4.0
    # All three C3 gates asserted, not just adjacent (issue #49).
    assert LEVEL_ADJACENT_MAX_LU == 1.0 and LEVEL_RANGE_MAX_LU == 1.0
    assert LEVEL_BOUNDARY_MAX_LU == 3.0
    assert report.adjacent_pass and report.adjacent_after_lu <= 1.0
    assert report.range_pass and report.range_after_lu <= 1.0
    # Recomputed independently from the per-track figures.
    after = [t.integrated_after_lufs for t in report.tracks]
    assert max(abs(after[i + 1] - after[i]) for i in range(len(after) - 1)) <= 1.0
    assert max(after) - min(after) <= 1.0
    # Boundary step at every join, wrap included.
    assert len(report.boundary_steps) == 3
    assert report.boundary_steps[-1].at_sample == result.master.pcm.size
    assert report.boundary_pass
    for step in report.boundary_steps:
        assert abs(step.after_step_lu) <= 3.0
    # True peak: master and every per-track slice at/below -1.0 dBTP,
    # measured here straight off the pass-2 PCM (not just the report).
    assert report.true_peak_pass
    assert report.master_true_peak_after_dbtp <= -1.0
    assert true_peak_dbfs(result.master.pcm, SR) <= -1.0
    assert all(t.true_peak_after_dbtp <= -1.0 for t in report.tracks)
    assert report.passed


def test_formula_trims_common_and_timeline_fields(levelled_main: LevelledCollection) -> None:
    result = levelled_main
    assert result.report is not None and result.master is not None
    report = result.report
    _print_table(report)
    # Issue formula on default-zero baselines: trim = clamp(median - I_i, +/-4).
    before = sorted(t.integrated_before_lufs for t in report.tracks)
    median_i = before[len(before) // 2]
    assert report.median_integrated_before_lufs == pytest.approx(median_i)
    for track in report.tracks:
        expected = max(
            -LEVEL_TRIM_MAX_DB, min(LEVEL_TRIM_MAX_DB, median_i - track.integrated_before_lufs)
        )
        assert track.trim_db == pytest.approx(expected, abs=1e-9)
        assert -LEVEL_TRIM_MAX_DB <= track.trim_db <= LEVEL_TRIM_MAX_DB
    # Common: clamp(-1 - medianTP_posttrim, +/-6) before safety; safety
    # is a (non-positive) attenuation folded in, still within +/-6.
    post_trim_tps = sorted(t.true_peak_before_dbtp + t.trim_db for t in report.tracks)
    median_tp = post_trim_tps[len(post_trim_tps) // 2]
    expected_common = max(-LEVEL_COMMON_MAX_DB, min(LEVEL_COMMON_MAX_DB, -1.0 - median_tp))
    print(f"medianTP post-trim={median_tp:.2f} -> formula common {expected_common:+.2f} dB")
    assert report.common_presafety_db == pytest.approx(expected_common, abs=1e-9)
    assert report.tp_safety_gain_db <= 0.0
    assert report.common_db == pytest.approx(
        report.common_presafety_db + report.tp_safety_gain_db, abs=1e-9
    )
    assert -LEVEL_COMMON_MAX_DB <= report.common_db <= LEVEL_COMMON_MAX_DB
    # The levelled plan schedules + pass-2 timeline carry exactly these.
    by_index = {t.input_index: t for t in report.tracks}
    for entry in result.master.timeline:
        assert entry.trim_db == pytest.approx(by_index[entry.input_index].trim_db)
        assert entry.common_db == pytest.approx(report.common_db)
    for planned in result.plan.master_tracks:
        gains = planned.schedule.gains
        assert gains.trim_db == pytest.approx(by_index[planned.input_index].trim_db)
        assert gains.common_db == pytest.approx(report.common_db)


def test_no_post_crush_gain_gains_live_in_schedule_params(
    levelled_main: LevelledCollection,
) -> None:
    result = levelled_main
    assert result.master is not None
    # Code assertion (issue #49): the levelled master is bit-identical to
    # a plain C2 render of the levelled plan — every gain sits in the
    # schedule/render params applied pre-crush; nothing was gained after
    # the render, and finalize (the caller's single global crush) is the
    # only step left. Pre-crush float32 proves no finalize ran here.
    plain = render_master(result.plan)
    assert result.master.pcm.dtype == np.float32
    np.testing.assert_array_equal(result.master.pcm, plain.pcm)
    crushed = finalize(result.master.pcm)
    assert crushed.dtype == np.int16 and crushed.size == result.master.pcm.size
    print(
        f"no post-crush gain: master == render_master(levelled_plan) bitwise "
        f"({result.master.pcm.size} float32 samples); finalize -> int16 {crushed.size} samples"
    )


def test_standalone_loops_get_same_trims_common(levelled_main: LevelledCollection) -> None:
    result = levelled_main
    assert result.report is not None
    report = result.report
    _print_table(report)
    assert len(result.loops) == 4  # outlier loop included, plan order
    by_index = {t.input_index: t for t in report.tracks}
    for loop in result.loops:
        assert loop.label == synth_pkg.HOOK_SKETCH_LABEL
    for input_index, track in by_index.items():
        loop = result.loops[input_index]
        assert loop.trim_db == pytest.approx(track.trim_db)
        assert loop.common_db == pytest.approx(report.common_db)
    # Outlier: no master slice -> unchanged trim, common constant applies.
    assert result.loops[3].trim_db == 0.0
    assert result.loops[3].common_db == pytest.approx(report.common_db)


def test_trim_clamp_reports_failure_not_silence() -> None:
    # +-6 dB tracks: corrections exceed the +/-4 dB clamp, so a residual
    # remains and the report must say so (gates reported, never raised).
    plan = CollectionPlan(
        (
            _planned(0, _schedule(C_MAJ, tag="lo", factor=0.5, repeats=1)),
            _planned(1, _schedule(C_MAJ, tag="mid", factor=1.0, repeats=1)),
            _planned(2, _schedule(C_MAJ, tag="hi", factor=2.0, repeats=1)),
        )
    )
    report = level_master(plan).report
    _print_table(report)
    assert [t.trim_db for t in report.tracks] == pytest.approx([4.0, 0.0, -4.0])
    assert LEVEL_TRIM_MAX_DB == 4.0 and LEVEL_COMMON_MAX_DB == 6.0
    assert report.range_after_lu > LEVEL_RANGE_MAX_LU
    assert not report.range_pass and not report.passed


def test_silent_track_fails_loud() -> None:
    silent = Gains(pad=0.0, lead=0.0, bass=0.0, hiss=0.0)
    plan = CollectionPlan(
        (
            _planned(0, _schedule(C_MAJ, tag="a", repeats=1)),
            _planned(1, _schedule(C_MAJ, tag="silent", repeats=1, gains=silent)),
        )
    )
    with pytest.raises(ValueError, match="silent"):
        level_master(plan)


def test_short_track_boundary_window_fails_loud() -> None:
    # 2 s loop (240 bpm): the 3 s boundary window would cross a second
    # join, so levelling refuses instead of measuring the wrong join.
    plan = CollectionPlan(
        (
            _planned(0, _schedule(C_MAJ, tag="short", repeats=1, tempo_bpm=240.0)),
            _planned(1, _schedule(C_MAJ, tag="long", repeats=1)),
        )
    )
    with pytest.raises(ValueError, match="boundary-step"):
        level_master(plan)


def test_not_master_ready_loops_unlevelled() -> None:
    plan = CollectionPlan(
        (
            _planned(0, _schedule(C_MAJ, tag="a", repeats=1)),
            _planned(
                1,
                _schedule(F_MAJ, tag="out", repeats=1),
                fits=False,
                reason="standalone only (fixture)",
            ),
        )
    )
    result = level_collection(plan)
    assert result.master is None and result.report is None
    assert len(result.loops) == 2
    assert all(loop.trim_db == 0.0 and loop.common_db == 0.0 for loop in result.loops)


def test_shim_reexports_levelling() -> None:
    import musso.synth.render as render_mod

    assert synth_pkg.level_master is render_mod.level_master
    assert synth_pkg.level_collection is render_mod.level_collection
    assert synth_pkg.LevellingReport is render_mod.LevellingReport
    assert synth_pkg.LevelledMaster is render_mod.LevelledMaster
    assert synth_pkg.LevelledCollection is render_mod.LevelledCollection
    assert synth_pkg.TrackLevelling is render_mod.TrackLevelling
    assert synth_pkg.BoundaryStep is render_mod.BoundaryStep
    assert synth_pkg.LEVEL_TRIM_MAX_DB == 4.0
    assert synth_pkg.LEVEL_COMMON_MAX_DB == 6.0
    assert synth_pkg.LEVEL_BOUNDARY_MAX_LU == 3.0
