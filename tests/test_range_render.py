"""S6 (#36): range-render core — the split-vs-whole invariance gate.

Acceptance (issue #36): render full vs two halves concatenated =
sample-identical pre-crush (exact float equality) and identical
post-finalize int16; state_out of split == state_out of full.
"""

import math

import numpy as np
import pytest

import musso.synth as synth_pkg
from musso.constants import SAMPLE_RATE
from musso.schedule import Gains, Key, Segment, SegmentSchedule, Slot, Tempo
from musso.synth import SynthState, finalize, hiss_seed, render_range
from musso.synth.primitives import bitcrush, js_round
from musso.transcription import NoteEvent

SR = SAMPLE_RATE

# Fixture timeline (4 s): segment 4 s over 2 slot-bars -> bar_s = 2 s
# (musso-cleanup derivation in synth/render.py). Slot 0 morphs into
# slot 1 over [1 s, 2 s); the 1.5 s split lands mid-morph, mid-note-span
# (lead note at 1.25 s, bass note at 0.5 s spanning the split) and
# between lead echoes.
MELODY: tuple[NoteEvent, ...] = (
    NoteEvent(0.0, 0.5, 69, 1.0),
    NoteEvent(0.75, 0.5, 72, 1.0),
    NoteEvent(1.25, 1.0, 76, 1.0),
    NoteEvent(2.75, 0.5, 74, 1.0),
)
BASSLINE: tuple[NoteEvent, ...] = (
    NoteEvent(0.5, 1.5, 45, 1.0),
    NoteEvent(2.5, 0.5, 41, 1.0),
)


def _schedule(**kw: object) -> SegmentSchedule:
    base: dict[str, object] = {
        "pcm_hash": "ab" * 32,
        "segment": Segment(0.0, 4.0, False, 0),
        "key": Key(0, "major"),
        "tempo": Tempo(4, 0.0),
        "slots": (Slot(0, 1, 0, "major"), Slot(1, 1, 5, "minor")),
        "density_target": 0.5,
        "register_centre": 60.0,
        "melody": MELODY,
        "bassline": BASSLINE,
        "gains": Gains(pad=0.8, lead=0.9, bass=0.7, hiss=1.2),
    }
    base.update(kw)
    return SegmentSchedule(**base)  # pyright: ignore[reportArgumentType]


def _fresh_state(schedule: SegmentSchedule) -> SynthState:
    assert schedule.seed is not None  # derived in __post_init__ when None
    return SynthState(seed=hiss_seed(schedule.seed), sr=schedule.sr)


def _assert_state_equal(a: SynthState, b: SynthState) -> None:
    assert a.seed == b.seed and a.sr == b.sr
    assert a.t_samples == b.t_samples
    assert (a.lfsr_state.reg, a.lfsr_state.acc, a.lfsr_state.out, a.lfsr_state.tap) == (
        b.lfsr_state.reg,
        b.lfsr_state.acc,
        b.lfsr_state.out,
        b.lfsr_state.tap,
    )
    assert set(a.lp_zi) == set(b.lp_zi)
    for bus, zi in a.lp_zi.items():
        np.testing.assert_array_equal(zi, b.lp_zi[bus])
    assert a.pad_phases == b.pad_phases
    assert a.bell_index == b.bell_index and a.drift_phase == b.drift_phase


def _check_invariance(split_s: float) -> None:
    schedule = _schedule()
    whole, whole_state = render_range(schedule, _fresh_state(schedule), 0.0, 4.0)
    first, mid_state = render_range(schedule, _fresh_state(schedule), 0.0, split_s)
    second, split_state = render_range(schedule, mid_state, split_s, 4.0)

    joined = np.concatenate([first, second])
    assert whole.dtype == np.float32 and joined.dtype == np.float32
    assert joined.shape == whole.shape == (4 * SR,)
    np.testing.assert_array_equal(joined, whole)  # exact float equality, pre-crush
    np.testing.assert_array_equal(finalize(joined), finalize(whole))
    assert finalize(whole).dtype == np.int16
    _assert_state_equal(split_state, whole_state)
    assert whole_state.t_samples == 4 * SR
    assert np.all(np.isfinite(whole))


def test_invariance_split_mid_morph_and_note() -> None:
    _check_invariance(1.5)


def test_invariance_split_early() -> None:
    _check_invariance(0.3)


def test_invariance_split_at_bar() -> None:
    _check_invariance(2.0)


def test_input_state_never_mutated() -> None:
    schedule = _schedule()
    state = _fresh_state(schedule)
    snapshot = state.clone()
    _pcm, out_state = render_range(schedule, state, 0.0, 1.0)
    _assert_state_equal(state, snapshot)
    assert state.t_samples == 0 and out_state is not state
    assert out_state.t_samples == SR


def test_gain_overrides_hiss_zero_matches_zero_gain_schedule() -> None:
    schedule = _schedule()
    quiet_hiss = _schedule(gains=Gains(pad=0.8, lead=0.9, bass=0.7, hiss=0.0))
    normal, normal_state = render_range(schedule, _fresh_state(schedule), 0.0, 4.0)
    overridden, overridden_state = render_range(
        schedule, _fresh_state(schedule), 0.0, 4.0, gain_overrides={"hiss": 0.0}
    )
    expected, _ = render_range(quiet_hiss, _fresh_state(quiet_hiss), 0.0, 4.0)
    np.testing.assert_array_equal(overridden, expected)
    assert not np.array_equal(overridden, normal)  # hiss really removed
    # State still advances identically (LFSR/LP run at gain 0).
    _assert_state_equal(overridden_state, normal_state)


def test_no_melody_or_bassline_is_pad_plus_hiss_only() -> None:
    silent_buses = _schedule(
        melody=None,
        bassline=None,
        gains=Gains(pad=0.0, lead=0.9, bass=0.7, hiss=0.0),
    )
    pcm, _state = render_range(silent_buses, _fresh_state(silent_buses), 0.0, 1.0)
    np.testing.assert_array_equal(pcm, np.zeros(SR, dtype=np.float32))


def test_empty_range_returns_clone() -> None:
    schedule = _schedule()
    state = _fresh_state(schedule)
    pcm, out_state = render_range(schedule, state, 0.0, 0.0)
    assert pcm.shape == (0,) and pcm.dtype == np.float32
    _assert_state_equal(out_state, state)
    _one, mid_state = render_range(schedule, state, 0.0, 1.0)
    pcm2, out2 = render_range(schedule, mid_state, 1.0, 1.0)
    assert pcm2.shape == (0,)
    _assert_state_equal(out2, mid_state)


def test_finalize_is_bitcrush10_plus_clamp() -> None:
    x = np.array([2.0, 1.0, 0.5, 0.0, -0.25, -1.0, -3.0], dtype=np.float32)
    expected = np.clip(js_round(np.clip(bitcrush(x, 10), -1.0, 1.0) * 32767), -32768, 32767).astype(
        np.int16
    )
    np.testing.assert_array_equal(finalize(x), expected)
    assert finalize(np.zeros(4))[0] == 0
    assert finalize(np.array([1.0]))[0] == 32767
    # Negative extreme is asymmetric in the verbatim primitive: js_round(-511.5) = -511,
    # so the lowest crushed level is -511/511.5, not -1.0.
    assert finalize(np.array([-1.0]))[0] == -32735
    with pytest.raises(ValueError, match="finite"):
        finalize(np.array([math.nan]))


def test_shim_reexports_range_render() -> None:
    import musso.synth.render as render_mod

    assert synth_pkg.render_range is render_mod.render_range
    assert synth_pkg.finalize is render_mod.finalize
    assert synth_pkg.FINALIZE_BITS == 10


def test_validation() -> None:
    schedule = _schedule()
    state = _fresh_state(schedule)
    with pytest.raises(ValueError, match=r"t1: must be >= t0"):
        render_range(schedule, state, 2.0, 1.0)
    with pytest.raises(ValueError, match=r"t0: must be >= 0"):
        render_range(schedule, state, -1.0, 1.0)
    with pytest.raises(ValueError, match=r"t1: must be a finite number"):
        render_range(schedule, state, 0.0, math.inf)
    with pytest.raises(ValueError, match=r"state\.sr"):
        render_range(schedule, SynthState(seed=1, sr=8000), 0.0, 1.0)
    with pytest.raises(ValueError, match=r"state\.t_samples"):
        render_range(schedule, _fresh_state(schedule), 1.0, 2.0)  # fresh clock behind t0
    with pytest.raises(ValueError, match=r"gain_overrides\.bell"):
        render_range(schedule, state, 0.0, 1.0, gain_overrides={"bell": 0.0})
    with pytest.raises(ValueError, match=r"gain_overrides\.hiss"):
        render_range(schedule, state, 0.0, 1.0, gain_overrides={"hiss": -1.0})


def test_darkness_narrowing_surfaces() -> None:
    schedule = _schedule(lead_darkness=0.1)  # I1 allows 0..1; S5 narrows to [0.3, 1.0]
    with pytest.raises(ValueError, match="darkness"):
        render_range(schedule, _fresh_state(schedule), 0.0, 1.0)


def test_unsupported_slot_quality_fails_loud() -> None:
    schedule = _schedule(slots=(Slot(0, 1, 0, "lydian"),))
    with pytest.raises(ValueError, match=r"slots\[0\]\.quality"):
        render_range(schedule, _fresh_state(schedule), 0.0, 1.0)
