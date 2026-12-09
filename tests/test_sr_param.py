"""S4b (#34): SR parameterisation.

Single-home ``SAMPLE_RATE`` (leaf ``musso.constants``; historical public
aliases in analysis/decode/schedule kept), ``SynthState.sr`` threaded from
the schedule, and the same voice rendered at 22050/44100 Hz: equal
durations in seconds, equal pitches.
"""

import inspect
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

import musso.synth as synth
from musso import analysis, decode
from musso.constants import SAMPLE_RATE
from musso.schedule import DEFAULT_SR, SegmentSchedule
from musso.synth import (
    PAD_LP_HZ,
    SynthState,
    integrated_phase,
    lp_alpha,
    tri4,
    wow_at_samples,
)


def test_sample_rate_single_home() -> None:
    assert SAMPLE_RATE == 22050
    assert analysis.SAMPLE_RATE == SAMPLE_RATE
    assert decode.SAMPLE_RATE == SAMPLE_RATE
    assert DEFAULT_SR == SAMPLE_RATE
    sr_field = next(f for f in fields(SegmentSchedule) if f.name == "sr")
    assert sr_field.default == SAMPLE_RATE


def test_no_hardcoded_22050_in_synth_source() -> None:
    src = Path(synth.__file__ or "").read_text()
    assert "22050" not in src


def test_synth_defaults_are_sample_rate() -> None:
    for fn in (wow_at_samples, integrated_phase, lp_alpha):
        assert inspect.signature(fn).parameters["sr"].default == SAMPLE_RATE
    for fn in (synth.LfsrState.sample, synth.LfsrState.generate):
        assert inspect.signature(fn).parameters["sr"].default == SAMPLE_RATE
    assert SynthState(seed=1).sr == SAMPLE_RATE
    assert lp_alpha(PAD_LP_HZ) == lp_alpha(PAD_LP_HZ, 22050.0)


@pytest.mark.parametrize("bad_sr", [0, -44100, 22050.0, True])
def test_synthstate_sr_validation(bad_sr: object) -> None:
    with pytest.raises(ValueError, match="sr must be a positive int"):
        SynthState(seed=1, sr=bad_sr)  # pyright: ignore[reportArgumentType]


def test_state_default_sr_matches_explicit() -> None:
    x = np.arange(64, dtype=np.float64)
    for sr in (22050, 44100):
        via_default = SynthState(seed=1, sr=sr)
        via_explicit = SynthState(seed=1, sr=sr)
        np.testing.assert_array_equal(
            via_default.lp("pad", x, PAD_LP_HZ), via_explicit.lp("pad", x, PAD_LP_HZ, float(sr))
        )
        np.testing.assert_array_equal(
            SynthState(seed=1, sr=sr).wow_phase(440.0, count=128),
            SynthState(seed=1, sr=sr).wow_phase(440.0, float(sr), 128),
        )


def _render_pad(sr: int, *, hz: float = 440.0, seconds: float = 2.0) -> tuple[np.ndarray, float]:
    state = SynthState(seed=7331, sr=sr)
    n = int(round(seconds * sr))
    y = state.lp("pad", tri4(state.wow_phase(hz, count=n)), PAD_LP_HZ)
    hiss = state.lfsr_state.generate(n, 7500.0, state.sr)
    assert hiss.shape == (n,)
    return y, n / sr


def _fft_peak_hz(x: np.ndarray, sr: int) -> float:
    mag = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    mag[freqs < 50.0] = 0.0
    return float(freqs[int(np.argmax(mag))])


def test_render_equal_duration_and_pitch_at_both_rates() -> None:
    durations: list[float] = []
    peaks: list[float] = []
    for sr in (22050, 44100):
        y, duration_s = _render_pad(sr)
        durations.append(duration_s)
        peaks.append(_fft_peak_hz(y, sr))
    assert durations[0] == durations[1] == 2.0
    assert abs(peaks[0] - 440.0) < 5.0
    assert abs(peaks[1] - 440.0) < 5.0
    assert abs(peaks[0] - peaks[1]) <= 2.0


def test_lp_alpha_and_lfsr_clocking_derive_from_sr() -> None:
    assert lp_alpha(PAD_LP_HZ, 22050.0) > lp_alpha(PAD_LP_HZ, 44100.0)

    def transitions_per_second(sr: int) -> float:
        hiss = SynthState(seed=7331, sr=sr).lfsr_state.generate(2 * sr, 7500.0, float(sr))
        return float(np.count_nonzero(np.diff(hiss))) / 2.0

    slow = transitions_per_second(22050)
    fast = transitions_per_second(44100)
    assert fast == pytest.approx(slow, rel=0.15)
