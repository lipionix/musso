"""C2 (#48): collection timeline render (single-pass continuous).

Acceptance (issue #48): master audio join seam metrics pass the S7
metric at every join, no lead onset <2 s before a join (schedule
assertion over the effective master schedules), duration = sum of
track lengths exact, outlier loop exists while outlier audio is
absent from the master (schedule timeline accounting). Synthetic
seconds-scale schedules only (shortened units, as #48's Verify
allows): segment span == loop length so bar timing is exact.
"""

import hashlib
import math
from dataclasses import replace

import numpy as np
import pytest

import musso.synth as synth_pkg
from musso.constants import SAMPLE_RATE
from musso.plan import CollectionPlan, PlannedTrack
from musso.schedule import Gains, Key, Segment, SegmentSchedule, Slot, Tempo
from musso.synth import (
    JOIN_DIP_DB,
    JOIN_LEAD_GATE_S,
    JOIN_MORPH_S,
    SeamMetrics,
    SynthState,
    hiss_seed,
    render_collection,
    render_master,
    render_range,
    seam_metrics,
)
from musso.transcription import NoteEvent

SR = SAMPLE_RATE

C_MAJ = Key(0, "major")
G_MAJ = Key(7, "major")
F_MAJ = Key(5, "major")
A_MIN = Key(9, "minor")

# 4 s fixture loop: 2 bars at 120 bpm (unit = 2 bars = 4 s), segment
# 0-4 s, slots tile the segment (bar_s = 2 s). The 3.5 s lead note is
# inside the 2 s gate window before the join (its span also ends
# before the join once dropped); bass notes end by 3.25 s. Lead
# attacks every 0.5 s in the first 2 s keep the internal-window seam
# reference lively (the #37 fixture makes the same gain/activity
# choice so its wrap passes the p99 clause deterministically).
MELODY: tuple[NoteEvent, ...] = (
    NoteEvent(0.0, 0.4, 72, 1.0),
    NoteEvent(0.5, 0.4, 74, 1.0),
    NoteEvent(1.0, 0.4, 76, 1.0),
    NoteEvent(1.5, 0.4, 79, 1.0),
    NoteEvent(3.5, 0.5, 79, 1.0),
)
BASSLINE: tuple[NoteEvent, ...] = (
    NoteEvent(0.5, 1.0, 48, 1.0),
    NoteEvent(2.5, 0.5, 43, 1.0),
)
LOOP_SAMPLES = 4 * SR


def _hash(tag: str) -> str:
    # Tag-fixed (order-independent) seeds: the same tag yields the same
    # PCM hash/seed in every test and run order. Tests needing matched
    # seeds across variants reuse the same tag deliberately.
    return hashlib.sha256(f"collection-render-{tag}".encode()).hexdigest()


def _schedule(
    key: Key,
    *,
    tag: str,
    roots: tuple[int, int] = (0, 7),
    qualities: tuple[str, str] = ("major", "major"),
    melody: tuple[NoteEvent, ...] | None = MELODY,
    bassline: tuple[NoteEvent, ...] | None = BASSLINE,
    gains: Gains | None = None,
    loop_repeats: int = 1,
    sr: int = SR,
) -> SegmentSchedule:
    return SegmentSchedule(
        pcm_hash=_hash(tag),
        segment=Segment(0.0, 4.0 * loop_repeats, False, 0),
        key=key,
        tempo=Tempo(2, 0.0, tempo_bpm=120.0),
        slots=(
            Slot(0, 1, roots[0], qualities[0]),
            Slot(1, 1, roots[1], qualities[1]),
        )
        if loop_repeats == 1
        else tuple(Slot(i, 1, roots[i % 2], qualities[i % 2]) for i in range(2 * loop_repeats)),
        density_target=0.5,
        register_centre=69.0,
        melody=melody,
        bassline=bassline,
        gains=gains if gains is not None else Gains(pad=1.0, lead=0.4, bass=0.6, hiss=0.8),
        loop_repeats=loop_repeats,
        sr=sr,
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


def _plan(*tracks: PlannedTrack) -> CollectionPlan:
    return CollectionPlan(tuple(tracks))


def _rms_db(x0: np.ndarray, x1: np.ndarray) -> float:
    def rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))

    return 20.0 * math.log10(rms(x1) / rms(x0))


def _print_seam(tag: str, m: SeamMetrics) -> None:
    print(
        f"seam[{tag}] (a) wrap={m.second_diff_wrap:.6g} p99={m.second_diff_internal_p99:.6g} "
        f"pass={m.second_diff_pass}; (b) wrap={m.band_rms_wrap_dbfs:.2f} dBFS "
        f"p99={m.band_rms_internal_p99_dbfs:.2f} dBFS pass={m.band_pass}; passed={m.passed}"
    )


def test_master_exact_length_timeline_and_wrap_seam() -> None:
    a = _schedule(C_MAJ, tag="a")
    c = _schedule(G_MAJ, tag="c", roots=(7, 5))
    master = render_master(_plan(_planned(0, a), _planned(1, c)))
    expected = a.loop_length_samples + c.loop_length_samples
    print(f"master samples={master.pcm.size} expected={expected} sr={master.sr}")
    assert master.pcm.size == expected == master.length_samples
    assert master.pcm.dtype == np.float32 and master.sr == SR
    assert np.all(np.isfinite(master.pcm))
    assert [(t.input_index, t.start_sample, t.length_samples) for t in master.timeline] == [
        (0, 0, a.loop_length_samples),
        (1, a.loop_length_samples, c.loop_length_samples),
    ]
    assert master.timeline[1].end_sample == expected
    _print_seam("master wrap", master.wrap_seam)
    assert master.wrap_seam.passed
    # The reported wrap seam is the one S7 metric on the final PCM.
    assert master.wrap_seam == seam_metrics(master.pcm, SR)


def test_join_seam_passes_s7_at_every_join() -> None:
    a = _schedule(C_MAJ, tag="a")
    b = _schedule(A_MIN, tag="b", roots=(9, 7), qualities=("minor", "major"))
    c = _schedule(G_MAJ, tag="c", roots=(7, 5))
    master = render_master(_plan(_planned(0, a), _planned(1, b), _planned(2, c)))
    assert master.pcm.size == 3 * LOOP_SAMPLES
    for entry in master.timeline[:-1]:
        assert entry.join_seam is not None
        _print_seam(f"join after input {entry.input_index}", entry.join_seam)
        assert entry.join_seam.passed
    assert master.timeline[-1].join_seam is None
    _print_seam("wrap (3-track)", master.wrap_seam)
    assert master.wrap_seam.passed


def test_lead_gate_schedule_assertion() -> None:
    a = _schedule(C_MAJ, tag="a")
    c = _schedule(G_MAJ, tag="c", roots=(7, 5))
    master = render_master(_plan(_planned(0, a), _planned(1, c)))
    for entry, sched in zip(master.timeline, (a, c), strict=True):
        loop_s = sched.loop_length_samples / SR
        print(
            f"track {entry.input_index}: kept={entry.lead_onsets_s} "
            f"dropped={entry.lead_notes_dropped} loop_s={loop_s}"
        )
        assert entry.lead_notes_dropped == 1  # the 3.5 s onset
        assert entry.lead_onsets_s == (0.0, 0.5, 1.0, 1.5)
        for onset in entry.lead_onsets_s:
            assert loop_s - onset >= JOIN_LEAD_GATE_S - 1e-9
    # The gate applies to the wrap join too (last track, wrap to first).
    assert JOIN_LEAD_GATE_S == 2.0


def test_outlier_loop_exists_master_excludes_outlier() -> None:
    a = _schedule(C_MAJ, tag="a")
    outlier = _schedule(F_MAJ, tag="outlier", roots=(4, 4))
    c = _schedule(G_MAJ, tag="c", roots=(7, 5))
    plan = _plan(
        _planned(0, a),
        _planned(
            1,
            outlier,
            fits=False,
            reason="root-histogram L1 distance 1.200 > 0.8 vs previous fitted track; "
            "standalone only",
        ),
        _planned(2, c),
    )
    collection = render_collection(plan)
    assert collection.master is not None
    # Timeline accounting: master holds fitted tracks only, exact length.
    assert [t.input_index for t in collection.master.timeline] == [0, 2]
    assert collection.master.pcm.size == a.loop_length_samples + c.loop_length_samples
    # Standalone loops: every planned track incl. the outlier, plan order.
    assert len(collection.loops) == 3
    assert collection.loops[1].label == synth_pkg.HOOK_SKETCH_LABEL
    assert collection.loops[1].pcm.size == outlier.loop_length_samples
    assert collection.loops[1].pcm.dtype == np.int16
    print(
        f"outlier loop samples={collection.loops[1].pcm.size} "
        f"master samples={collection.master.pcm.size} "
        f"(outlier would make it {collection.master.pcm.size + outlier.loop_length_samples})"
    )


def test_distant_join_dips_pad_same_key_does_not() -> None:
    # Identical audio schedules; only the second track's key differs, so
    # the masters differ solely by the pad dip at the join morph.
    gains = Gains(pad=1.0, lead=0.4, bass=0.0, hiss=0.0)
    a = _schedule(C_MAJ, tag="a", gains=gains)
    # Same tag -> same pcm hash/seed and identical slots/notes; only the
    # key field (hence dip classification) differs between variants.
    same = _schedule(C_MAJ, tag="b", gains=gains)
    distant = replace(same, key=G_MAJ)
    m_same = render_master(_plan(_planned(0, a), _planned(1, same)))
    m_dip = render_master(_plan(_planned(0, a), _planned(1, distant)))
    assert m_same.timeline[0].dip_applied is False
    assert m_dip.timeline[0].dip_applied is True
    # Mode-change join (C major -> A minor) also dips.
    rel = replace(same, key=A_MIN)
    m_rel = render_master(_plan(_planned(0, a), _planned(1, rel)))
    assert m_rel.timeline[0].dip_applied is True

    # RMS around the morph midpoint (join - 0.5 s, +-50 ms): pad only
    # sounds there (lead gated, bass/hiss gains 0), so the ratio
    # isolates the dip envelope.
    join = LOOP_SAMPLES
    mid = join - SR // 2
    lo, hi = mid - SR // 20, mid + SR // 20
    ratio_db = _rms_db(m_same.pcm[lo:hi], m_dip.pcm[lo:hi])
    print(f"dip midpoint RMS ratio distant/same = {ratio_db:.2f} dB (expect ~-6)")
    assert ratio_db == pytest.approx(JOIN_DIP_DB, abs=0.75)
    # Away from the join morph the masters are identical.
    np.testing.assert_array_equal(m_same.pcm[:SR], m_dip.pcm[:SR])


def test_trim_ramp_applied_pre_crush() -> None:
    a = _schedule(C_MAJ, tag="a")
    c0 = _schedule(G_MAJ, tag="c", roots=(7, 5))
    c_trim = replace(c0, gains=Gains(pad=1.0, lead=0.4, bass=0.6, hiss=0.8, trim_db=-6.0))
    m0 = render_master(_plan(_planned(0, a), _planned(1, c0)))
    m1 = render_master(_plan(_planned(0, a), _planned(1, c_trim)))
    assert m1.timeline[1].trim_db == -6.0 and m1.timeline[1].common_db == 0.0
    join = LOOP_SAMPLES
    # Track 2 body (away from both morph windows): full -6 dB.
    body = _rms_db(m0.pcm[join + SR : join + 2 * SR], m1.pcm[join + SR : join + 2 * SR])
    # Track 1 head (before the ramp window): unchanged.
    head = _rms_db(m0.pcm[:SR], m1.pcm[:SR])
    # Inside the ramp window (first quarter of the morph): partial cut.
    ramp = _rms_db(m0.pcm[join - SR : join - 3 * SR // 4], m1.pcm[join - SR : join - 3 * SR // 4])
    print(f"trim ratios: body={body:.2f} dB head={head:.2f} dB ramp-quarter={ramp:.2f} dB")
    assert body == pytest.approx(-6.0, abs=0.3)
    assert head == pytest.approx(0.0, abs=0.1)
    assert -2.0 < ramp < -0.1


def test_state_threaded_across_tracks_and_deterministic() -> None:
    a = _schedule(C_MAJ, tag="a")
    c = _schedule(G_MAJ, tag="c", roots=(7, 5))
    plan = _plan(_planned(0, a), _planned(1, c))
    m1 = render_master(plan)
    m2 = render_master(plan)
    np.testing.assert_array_equal(m1.pcm, m2.pcm)  # deterministic
    # Track 2 in the master is NOT its fresh-state render: wow/LFSR/LP/
    # pad phases threaded from track 1.
    assert c.seed is not None
    fresh = SynthState(seed=hiss_seed(c.seed), sr=SR)
    fresh_pcm, _state = render_range(c, fresh, 0.0, 1.0)
    master_slice = m1.pcm[LOOP_SAMPLES : LOOP_SAMPLES + SR]
    assert not np.array_equal(master_slice, fresh_pcm)
    diff = float(np.max(np.abs(master_slice.astype(np.float64) - fresh_pcm.astype(np.float64))))
    print(f"track2 master-vs-fresh max abs diff (first 1 s) = {diff:.6g}")
    assert diff > 1e-4


def test_varied_track_lengths_exact_sum() -> None:
    a = _schedule(C_MAJ, tag="a")  # 4 s
    long = _schedule(
        G_MAJ,
        tag="long",
        roots=(7, 5),
        melody=(
            NoteEvent(0.0, 0.5, 74, 1.0),
            NoteEvent(5.0, 0.5, 76, 1.0),
            NoteEvent(7.5, 0.5, 79, 1.0),  # gated: cutoff is 8-2=6 s
        ),
        loop_repeats=2,
    )  # 8 s
    master = render_master(_plan(_planned(0, a), _planned(1, long)))
    assert long.loop_length_samples == 8 * SR
    assert master.pcm.size == a.loop_length_samples + long.loop_length_samples == 12 * SR
    assert master.timeline[1].start_sample == 4 * SR
    assert master.timeline[1].lead_onsets_s == (0.0, 5.0)
    assert master.timeline[1].lead_notes_dropped == 1
    assert master.wrap_seam.passed


def test_master_not_ready_loops_still_render() -> None:
    a = _schedule(C_MAJ, tag="a")
    outlier = _schedule(F_MAJ, tag="outlier", roots=(4, 4))
    plan = _plan(
        _planned(0, a),
        _planned(1, outlier, fits=False, reason="standalone only"),
    )
    assert not plan.master_ready
    with pytest.raises(ValueError, match="master_ready"):
        render_master(plan)
    collection = render_collection(plan)
    assert collection.master is None
    assert len(collection.loops) == 2


def test_sr_mismatch_and_missing_bpm_fail_loud() -> None:
    a = _schedule(C_MAJ, tag="a")
    odd = _schedule(G_MAJ, tag="odd", roots=(7, 5), sr=8000)
    with pytest.raises(ValueError, match=r"schedule\.sr"):
        render_master(_plan(_planned(0, a), _planned(1, odd)))
    no_bpm = replace(_schedule(G_MAJ, tag="nb", roots=(7, 5)), tempo=Tempo(2, 0.0))
    with pytest.raises(ValueError, match="tempo_bpm"):
        render_master(_plan(_planned(0, a), _planned(1, no_bpm)))


def test_shim_reexports_collection() -> None:
    import musso.synth.render as render_mod

    assert synth_pkg.render_master is render_mod.render_master
    assert synth_pkg.render_collection is render_mod.render_collection
    assert synth_pkg.render_collection_loops is render_mod.render_collection_loops
    assert synth_pkg.RenderedMaster is render_mod.RenderedMaster
    assert synth_pkg.RenderedCollection is render_mod.RenderedCollection
    assert synth_pkg.TrackTimeline is render_mod.TrackTimeline
    assert JOIN_MORPH_S == 1.0
    assert JOIN_DIP_DB == -6.0
    assert JOIN_LEAD_GATE_S == 2.0
