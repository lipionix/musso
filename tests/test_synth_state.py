"""S3 (#32): SynthState clone/reset isolation + LP vs analytic response."""

import math

import numpy as np
import pytest

from musso.synth import (
    BELL_LP_HZ,
    HISS_LP_HZ,
    LP_BUSES,
    PAD_LP_HZ,
    SynthState,
    apply_lp,
    lp_alpha,
)

SR = 22050.0


def test_lp_impulse_response_matches_analytic() -> None:
    # Acceptance: impulse response a(1-a)^n, atol 1e-12, for each frozen bus fc.
    n = 256
    impulse = np.zeros(n)
    impulse[0] = 1.0
    for fc in (PAD_LP_HZ, BELL_LP_HZ, HISS_LP_HZ):
        a = 1.0 - math.exp(-2.0 * math.pi * fc / SR)
        expected = a * (1.0 - a) ** np.arange(n)
        y, _zi = apply_lp(impulse, fc, SR, np.zeros(1))
        np.testing.assert_allclose(y, expected, atol=1e-12, rtol=0)
        assert lp_alpha(fc, SR) == pytest.approx(a, abs=1e-15)


def test_lp_impulse_via_state_buses() -> None:
    state = SynthState(seed=7331)
    impulse = np.zeros(128)
    impulse[0] = 1.0
    for bus, fc in (
        ("pad", PAD_LP_HZ),
        ("bell", BELL_LP_HZ),
        ("hiss", HISS_LP_HZ),
        ("lead", 1900.0),
    ):
        a = 1.0 - math.exp(-2.0 * math.pi * fc / SR)
        expected = a * (1.0 - a) ** np.arange(128)
        np.testing.assert_allclose(state.lp(bus, impulse, fc, SR), expected, atol=1e-12, rtol=0)


def test_lp_state_carries_across_blocks() -> None:
    rng = np.random.default_rng(32)
    x = rng.standard_normal(512)
    whole_state = SynthState(seed=1)
    whole = whole_state.lp("pad", x, PAD_LP_HZ, SR)
    split_state = SynthState(seed=1)
    split = np.concatenate(
        [
            split_state.lp("pad", x[:200], PAD_LP_HZ, SR),
            split_state.lp("pad", x[200:], PAD_LP_HZ, SR),
        ]
    )
    np.testing.assert_allclose(split, whole, atol=1e-12, rtol=0)
    assert not np.array_equal(split_state.lp_zi["pad"], np.zeros(1))


def _advanced(seed: int) -> SynthState:
    state = SynthState(seed=seed)
    state.t_samples = 22050
    state.lfsr_state.generate(64, 7500.0, SR)
    state.lp("pad", np.ones(32), PAD_LP_HZ, SR)
    state.lp("hiss", np.ones(32), HISS_LP_HZ, SR)
    state.pad_phases = {0: 0.25, 2: 0.75}
    state.bell_index = 3
    state.drift_phase = 0.5
    return state


def test_clone_independence() -> None:
    original = _advanced(seed=4242)
    snapshot = (
        original.t_samples,
        original.lfsr_state.reg,
        original.lfsr_state.acc,
        original.lfsr_state.out,
        {bus: zi.copy() for bus, zi in original.lp_zi.items()},
        dict(original.pad_phases),
        original.bell_index,
        original.drift_phase,
    )
    clone = original.clone()
    # Advance every field of the clone; the original must not move.
    clone.t_samples += 4096
    clone.lfsr_state.generate(128, 7500.0, SR)
    clone.lp("pad", np.ones(64), PAD_LP_HZ, SR)
    clone.lp("bell", np.ones(64), BELL_LP_HZ, SR)
    clone.pad_phases[0] = 0.9
    clone.pad_phases[5] = 0.1
    clone.bell_index += 7
    clone.drift_phase += 0.25

    assert clone.lfsr_state is not original.lfsr_state
    assert clone.lp_zi["pad"] is not original.lp_zi["pad"]
    assert clone.pad_phases is not original.pad_phases
    assert original.t_samples == snapshot[0]
    assert (original.lfsr_state.reg, original.lfsr_state.acc, original.lfsr_state.out) == snapshot[
        1:4
    ]
    for bus in LP_BUSES:
        np.testing.assert_array_equal(original.lp_zi[bus], snapshot[4][bus])
    assert original.pad_phases == snapshot[5]
    assert original.bell_index == snapshot[6]
    assert original.drift_phase == snapshot[7]


def test_initial_state_and_unknown_bus() -> None:
    state = SynthState(seed=7331)
    assert state.t_samples == 0
    assert state.lfsr_state.reg == 7331
    assert state.lfsr_state.acc == 0.0
    assert state.lfsr_state.out == 1.0
    assert set(state.lp_zi) == set(LP_BUSES)
    for zi in state.lp_zi.values():
        np.testing.assert_array_equal(zi, np.zeros(1))
    assert state.pad_phases == {}
    assert state.bell_index == 0
    assert state.drift_phase == 0.0
    with pytest.raises(ValueError, match="unknown lp bus"):
        state.lp("bass", np.ones(4), 440.0, SR)


def test_reset_restores_initial_state() -> None:
    state = _advanced(seed=99)
    state.reset()
    fresh = SynthState(seed=99)
    assert state.t_samples == fresh.t_samples == 0
    assert state.lfsr_state.reg == fresh.lfsr_state.reg
    assert state.lfsr_state.acc == fresh.lfsr_state.acc == 0.0
    assert state.lfsr_state.out == fresh.lfsr_state.out == 1.0
    for bus in LP_BUSES:
        np.testing.assert_array_equal(state.lp_zi[bus], fresh.lp_zi[bus])
    assert state.pad_phases == fresh.pad_phases == {}
    assert state.bell_index == fresh.bell_index == 0
    assert state.drift_phase == fresh.drift_phase == 0.0
    # Behavioural equivalence after reset: hiss stream restarts identically.
    np.testing.assert_array_equal(
        state.lfsr_state.generate(64, 7500.0, SR), fresh.lfsr_state.generate(64, 7500.0, SR)
    )
