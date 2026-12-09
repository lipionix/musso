"""S7 (#37): seam method (minimal, per 08 M7) + seam metric gate.

Acceptance (issue #37): a fixture loop passes both seam metrics (a)
max |2nd difference| and (b) 5-10 kHz band RMS vs same-render internal
windows — numbers printed; a deliberately hard-cut control render
(truncate the extended render, no blend) FAILS (a) — gate validity
check inside the test. Also pins the blend itself: equal-power weights,
no tail fade (loop tail untouched), truncate to len, and that the
master wrap (``apply_seam`` over an extended render) is the same method
as ``render_loop``.
"""

import math

import numpy as np
import pytest
from numpy.typing import NDArray

import musso.synth as synth_pkg
from musso.constants import SAMPLE_RATE
from musso.schedule import Gains, Key, Segment, SegmentSchedule, Slot, Tempo
from musso.synth import (
    SEAM_MAX_BAND_DBFS,
    SEAM_MAX_SECOND_DIFF_FS,
    SEAM_XF_S,
    SeamMetrics,
    SynthState,
    apply_seam,
    hiss_seed,
    render_loop,
    render_range,
    seam_metrics,
)
from musso.transcription import NoteEvent

SR = SAMPLE_RATE
# JS-round (synth-spec Primitives) of the 80 ms seam width at SR.
XF = int(math.floor(SEAM_XF_S * SR + 0.5))

# Fixture loop (8 s = one 4-bar unit at 120 bpm): last slot Eb major vs
# first slot A minor, so a hard cut at the loop point jumps between
# different chords with no morph (pad morphs only into a contiguous
# next slot); the lead note at 7.9 s straddles the loop point (span
# into the extended render, folded back by the blend). Gains keep the
# blended wrap under the starter -40 dBFS band ceiling while internal
# windows stay lively enough to define the 99th-pct reference.
MELODY: tuple[NoteEvent, ...] = (
    NoteEvent(0.0, 0.5, 69, 1.0),
    NoteEvent(1.0, 0.5, 72, 1.0),
    NoteEvent(2.5, 0.5, 74, 1.0),
    NoteEvent(4.0, 0.5, 76, 1.0),
    NoteEvent(6.0, 0.5, 72, 1.0),
    NoteEvent(7.9, 0.5, 79, 1.0),
)
BASSLINE: tuple[NoteEvent, ...] = (
    NoteEvent(0.5, 1.5, 45, 1.0),
    NoteEvent(3.0, 1.0, 41, 1.0),
    NoteEvent(7.5, 1.0, 43, 1.0),
)


def _schedule(**kw: object) -> SegmentSchedule:
    base: dict[str, object] = {
        "pcm_hash": "cd" * 32,
        "segment": Segment(0.0, 8.0, False, 0),
        "key": Key(9, "minor"),
        "tempo": Tempo(4, 0.0, tempo_bpm=120.0),
        "slots": (
            Slot(0, 1, 9, "minor"),
            Slot(1, 1, 5, "major"),
            Slot(2, 1, 0, "major"),
            Slot(3, 1, 3, "major"),
        ),
        "density_target": 0.5,
        "register_centre": 69.0,
        "melody": MELODY,
        "bassline": BASSLINE,
        "gains": Gains(pad=1.2, lead=0.4, bass=0.8, hiss=1.0),
    }
    base.update(kw)
    return SegmentSchedule(**base)  # pyright: ignore[reportArgumentType]


def _fresh_state(schedule: SegmentSchedule) -> SynthState:
    assert schedule.seed is not None  # derived in __post_init__ when None
    return SynthState(seed=hiss_seed(schedule.seed), sr=schedule.sr)


def _extended(schedule: SegmentSchedule) -> NDArray[np.float32]:
    pcm, _state = render_range(
        schedule, _fresh_state(schedule), 0.0, (schedule.loop_length_samples + XF) / schedule.sr
    )
    return pcm


def _print_metrics(tag: str, m: SeamMetrics) -> None:
    print(
        f"seam[{tag}] (a) wrap={m.second_diff_wrap:.6g} "
        f"internal_p99={m.second_diff_internal_p99:.6g} "
        f"(ceiling {SEAM_MAX_SECOND_DIFF_FS:g} FS) pass={m.second_diff_pass}; "
        f"(b) wrap={m.band_rms_wrap_dbfs:.2f} dBFS "
        f"internal_p99={m.band_rms_internal_p99_dbfs:.2f} dBFS "
        f"(ceiling {SEAM_MAX_BAND_DBFS:g} dBFS) pass={m.band_pass}; passed={m.passed}"
    )


def test_fixture_loop_passes_both_metrics() -> None:
    schedule = _schedule()
    loop, _state = render_loop(schedule, _fresh_state(schedule))
    assert loop.shape == (schedule.loop_length_samples,)
    assert loop.dtype == np.float32
    m = seam_metrics(loop, SR)
    _print_metrics("blended fixture loop", m)
    assert m.second_diff_pass, f"(a) failed: {m}"
    assert m.band_pass, f"(b) failed: {m}"
    assert m.passed
    # Absolute starter ceilings explicitly (P0.8 owns, #37).
    assert m.second_diff_wrap <= SEAM_MAX_SECOND_DIFF_FS
    assert m.band_rms_wrap_dbfs <= SEAM_MAX_BAND_DBFS


def test_hard_cut_control_fails_second_difference() -> None:
    schedule = _schedule()
    hard = _extended(schedule)[: schedule.loop_length_samples]  # truncate, NO blend
    m = seam_metrics(hard, SR)
    _print_metrics("hard-cut control", m)
    assert not m.second_diff_pass, f"hard-cut control must FAIL (a): {m}"
    # Validity rests on the internal-distribution clause, not the
    # absolute 1.0 FS ceiling.
    assert m.second_diff_wrap > m.second_diff_internal_p99


def test_render_loop_is_extend_blend_truncate() -> None:
    schedule = _schedule()
    state = _fresh_state(schedule)
    loop, state_out = render_loop(schedule, state)
    # Master wrap = apply_seam over an extended render: identical path.
    expected = apply_seam(_extended(schedule), schedule.loop_length_samples, XF)
    np.testing.assert_array_equal(loop, expected)
    # Extended render ran len+xf with states running; input untouched.
    assert state_out.t_samples == schedule.loop_length_samples + XF
    assert state.t_samples == 0


def test_apply_seam_weights_and_untouched_tail() -> None:
    loop_len, xf = 1000, 100
    extended = np.arange(loop_len + xf, dtype=np.float64)
    extended[:xf] = 0.0  # head
    extended[loop_len:] = 1.0  # tail segment (constant)
    out = apply_seam(extended, loop_len, xf)
    assert out.shape == (loop_len,) and out.dtype == np.float32
    # Equal-power: tail weight cos falls ~1 -> ~0, head weight sin rises.
    assert out[0] > 0.999  # cos(pi/2 * 0.5/xf) ~ 1 - 3e-5
    assert out[xf - 1] < 0.01  # cos(pi/2 * (xf-0.5)/xf) ~ 0.0079
    assert abs(float(out[xf // 2]) - math.cos(0.5 * math.pi * (xf // 2 + 0.5) / xf)) < 1e-6
    assert np.all(np.diff(out[:xf].astype(np.float64)) < 0.0)  # monotone tail->head morph
    # No tail fade / no body touch: [xf, len) is the extended render verbatim.
    np.testing.assert_array_equal(out[xf:], extended[xf:loop_len].astype(np.float32))
    np.testing.assert_array_equal(
        out[loop_len - xf :], extended[loop_len - xf : loop_len].astype(np.float32)
    )


def test_apply_seam_validation() -> None:
    good = np.zeros(1100)
    with pytest.raises(ValueError, match="loop_len_samples"):
        apply_seam(good, 0, 100)
    with pytest.raises(ValueError, match="xf_samples"):
        apply_seam(good, 1000, 0)
    with pytest.raises(ValueError, match="xf_samples"):
        apply_seam(good, 100, 101)
    with pytest.raises(ValueError, match="extended"):
        apply_seam(good[:1099], 1000, 100)
    with pytest.raises(ValueError, match="finite"):
        apply_seam(np.full(1100, np.nan), 1000, 100)
    with pytest.raises(ValueError, match="1-D"):
        apply_seam(np.zeros((1100, 1)), 1000, 100)


def test_seam_metrics_silence_passes_and_validation() -> None:
    m = seam_metrics(np.zeros(2 * SR), SR)  # 2 s of silence
    _print_metrics("silence", m)
    assert m.passed
    with pytest.raises(ValueError, match="sr"):
        seam_metrics(np.zeros(2 * SR), 0)
    with pytest.raises(ValueError, match="finite"):
        seam_metrics(np.full(2 * SR, math.inf), SR)
    with pytest.raises(ValueError, match="1-D"):
        seam_metrics(np.zeros((2 * SR, 1)), SR)
    with pytest.raises(ValueError, match="internal windows"):
        seam_metrics(np.zeros(int(0.15 * SR)), SR)  # too short for 2 internal windows


def test_render_loop_requires_tempo_bpm() -> None:
    schedule = _schedule(tempo=Tempo(4, 0.0))  # hand-built I1 shape, no bpm
    with pytest.raises(ValueError, match="tempo_bpm"):
        render_loop(schedule, _fresh_state(schedule))


def test_shim_reexports_seam() -> None:
    import musso.synth.render as render_mod

    assert synth_pkg.render_loop is render_mod.render_loop
    assert synth_pkg.apply_seam is render_mod.apply_seam
    assert synth_pkg.seam_metrics is render_mod.seam_metrics
    assert synth_pkg.SeamMetrics is render_mod.SeamMetrics
    # Starter constants pinned by #37 / DESIGN Appendix (P0.8 owns tuning).
    assert SEAM_XF_S == 0.08
    assert SEAM_MAX_SECOND_DIFF_FS == 1.0
    assert SEAM_MAX_BAND_DBFS == -40.0
