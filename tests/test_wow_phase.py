"""S4 (#33): wow factor + integrated phases (closed form, split-invariant)."""

import math
from itertools import pairwise

import numpy as np
import pytest
from numpy.typing import NDArray

from musso.synth import (
    WOW_DEPTH_1,
    WOW_DEPTH_2,
    WOW_PERIOD_S,
    SynthState,
    integrated_phase,
    wow,
    wow_at_samples,
)

SR = 22050.0


def _literal_cumsum(idx: np.ndarray, hz: float, sr: float, phase0: float) -> np.ndarray:
    """Spec definition: phase0 at idx[0], then exclusive cumsum of hz*wow/sr."""
    increments = hz * wow_at_samples(idx, sr) / sr
    return phase0 + np.concatenate(([0.0], np.cumsum(increments)))[:-1]


def test_wow_formula_endpoints_and_period() -> None:
    assert float(wow(0.0)) == 1.0
    # Endpoint check: 0.25 Hz and 1.125 Hz complete 2 and 9 cycles per 8 s.
    assert abs(float(wow(WOW_PERIOD_S)) - 1.0) < 1e-12
    assert abs(float(wow(2 * WOW_PERIOD_S)) - 1.0) < 1e-12
    t = np.linspace(0.0, 3.7, 501)
    np.testing.assert_allclose(wow(t + WOW_PERIOD_S), wow(t), atol=1e-12, rtol=0)
    for tt in (0.3, 1.7, 5.25):
        expected = (
            1.0
            + 0.0045 * math.sin(2 * math.pi * 0.25 * tt)
            + 0.0018 * math.sin(2 * math.pi * 1.125 * tt)
        )
        assert float(wow(tt)) == pytest.approx(expected, abs=1e-15)
    dense = np.linspace(0.0, WOW_PERIOD_S, 200001)
    assert np.max(np.abs(wow(dense) - 1.0)) <= WOW_DEPTH_1 + WOW_DEPTH_2


def test_wow_at_samples() -> None:
    for sr in (22050.0, 44100.0):
        idx = np.array([0, 1, 7, 22050, 176400])
        np.testing.assert_array_equal(wow_at_samples(idx, sr), wow(idx / sr))
    assert float(wow_at_samples(0, SR)) == 1.0
    with pytest.raises(ValueError, match="sr must be positive"):
        wow_at_samples([0], 0.0)


def test_integrated_phase_closed_form_vs_cumsum() -> None:
    # Acceptance: closed-form integrated phase, atol 1e-7 cycles.
    cases = [
        (440.0, 22050.0, 0, 0.0, 44100),
        (110.0, 22050.0, 12345, 0.37, 5000),
        (880.0, 44100.0, 999, 0.9, 20000),
        (440.0, 22050.0, 0, 0.25, 176400),  # one full 8 s wow period
    ]
    for hz, sr, start, phase0, count in cases:
        idx = np.arange(start, start + count)
        got = integrated_phase(idx, hz, sr, phase0=phase0, start=start)
        np.testing.assert_allclose(got, _literal_cumsum(idx, hz, sr, phase0), atol=1e-7, rtol=0)


def test_integrated_phase_explicit_small_sum() -> None:
    hz, sr, phase0 = 440.0, SR, 0.13
    idx = np.arange(10)
    expected = np.array(
        [
            phase0
            + sum(
                hz
                * (
                    1.0
                    + 0.0045 * math.sin(2 * math.pi * 0.25 * i / sr)
                    + 0.0018 * math.sin(2 * math.pi * 1.125 * i / sr)
                )
                / sr
                for i in range(k)
            )
            for k in range(10)
        ]
    )
    np.testing.assert_allclose(
        integrated_phase(idx, hz, sr, phase0=phase0), expected, atol=1e-7, rtol=0
    )


def test_integrated_phase_endpoint_integer_cycles() -> None:
    # Over any whole 8 s wow period the advance is exactly hz*8 cycles.
    for sr in (22050.0, 44100.0):
        period = int(WOW_PERIOD_S * sr)
        for start in (0, 1, 12345):
            for hz in (110.0, 440.0):
                for periods in (1, 2):
                    end = integrated_phase(
                        np.array([start + periods * period]),
                        hz,
                        sr,
                        phase0=0.37,
                        start=start,
                    )
                    assert float(end[0]) - 0.37 == pytest.approx(
                        hz * WOW_PERIOD_S * periods, abs=1e-7
                    )


def test_integrated_phase_anchor_and_increments() -> None:
    sr, hz, phase0, start = SR, 440.0, 0.37, 12345
    idx = np.arange(start, start + 1000)
    got = integrated_phase(idx, hz, sr, phase0=phase0, start=start)
    assert got[0] == phase0
    expected_inc = hz * wow_at_samples(idx[:-1], sr) / sr
    np.testing.assert_allclose(np.diff(got), expected_inc, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(
        integrated_phase(idx, 0.0, sr, phase0=phase0, start=start),
        np.full(1000, phase0),
    )


def test_integrated_phase_split_invariance_exact() -> None:
    # S6 gate feeder: slicing must not change a single bit.
    sr, hz, phase0 = SR, 440.0, 0.2
    for start in (0, 12345):
        idx = np.arange(start, start + 40000)
        whole = integrated_phase(idx, hz, sr, phase0=phase0, start=start)
        bounds = [0, 0, 1, 2, 7, 100, 21999, 22050, 40000]
        split = np.concatenate(
            [
                integrated_phase(idx[a:b], hz, sr, phase0=phase0, start=start)
                for a, b in pairwise(bounds)
            ]
        )
        np.testing.assert_array_equal(split, whole)
    idx = np.arange(40000)
    whole_wow = wow_at_samples(idx, sr)
    split_wow = np.concatenate([wow_at_samples(idx[:7], sr), wow_at_samples(idx[7:], sr)])
    np.testing.assert_array_equal(split_wow, whole_wow)


def test_integrated_phase_validation() -> None:
    with pytest.raises(ValueError, match="sr must be positive"):
        integrated_phase([0], 440.0, 0.0)
    with pytest.raises(ValueError, match="start must be >= 0"):
        integrated_phase([0], 440.0, SR, start=-1)
    with pytest.raises(ValueError, match="sample indices must be >= 0"):
        integrated_phase([3, -1], 440.0, SR)


def test_synthstate_wow_phase_threading_reset_clone() -> None:
    state = SynthState(seed=7)
    # Fresh state: anchor defaults to the wow clock at t_samples == 0.
    fresh = state.wow_phase(440.0, SR, 64, phase0=0.2)
    np.testing.assert_array_equal(
        fresh, integrated_phase(np.arange(64), 440.0, SR, phase0=0.2, start=0)
    )
    assert state.t_samples == 0  # pure read: the clock is not advanced

    # Threaded blocks (anchor fixed at the voice onset) match the whole render.
    state.t_samples = 1000
    blocks: list[NDArray[np.float64]] = []
    for count in (37, 963, 5000):
        blocks.append(state.wow_phase(440.0, SR, count, phase0=0.2, start=1000))
        state.t_samples += count
    whole = integrated_phase(np.arange(1000, 7000), 440.0, SR, phase0=0.2, start=1000)
    np.testing.assert_array_equal(np.concatenate(blocks), whole)

    before = state.wow_phase(440.0, SR, 64, phase0=0.2, start=1000)
    clone = state.clone()
    clone.t_samples = 999999
    clone.wow_phase(440.0, SR, 64, phase0=0.2, start=1000)
    after = state.wow_phase(440.0, SR, 64, phase0=0.2, start=1000)
    np.testing.assert_array_equal(after, before)
    assert state.t_samples == 7000

    state.reset()
    assert state.t_samples == 0
    np.testing.assert_array_equal(state.wow_phase(440.0, SR, 64, phase0=0.2), fresh)

    assert state.wow_phase(440.0, SR, 0).shape == (0,)
    with pytest.raises(ValueError, match="count must be >= 0"):
        state.wow_phase(440.0, SR, -1)
    with pytest.raises(ValueError, match="start must be >= 0"):
        state.wow_phase(440.0, SR, 4, start=-1)
