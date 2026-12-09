"""S10 (#40): reverb spike numeric gate + decision pins.

Spike-only reading: production ``SegmentSchedule.reverb_wet`` keeps its
I1 default 0.0 and no render path consumes it (see
``tools/spikes/reverb_spike.py`` docstring). The gate below pins the
spike's candidate wet (0.10) PASSING the issue's -20 dB gate and the
band top (0.15) FAILING it — the numeric basis for keeping default OFF.
"""

import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "spikes"))
import reverb_spike as _spike_module  # pyright: ignore[reportMissingImports]  # noqa: E402

from musso.constants import SAMPLE_RATE  # noqa: E402
from musso.loudness import measure_loudness  # noqa: E402
from musso.schedule import Key, Segment, SegmentSchedule, Slot, Tempo  # noqa: E402
from musso.synth import seam_metrics  # noqa: E402
from musso.transcription import NoteEvent  # noqa: E402


class _Spike(Protocol):
    """Typed view of tools/spikes/reverb_spike.py (outside pyright include)."""

    CANDIDATE_WET: float
    MAX_WET: float
    GATE_DB: float
    COMB_FEEDBACK: float
    COMB_DAMP: float

    def bell_loop(self) -> tuple[NDArray[np.float64], tuple[NoteEvent, ...]]: ...
    def fast_bells(self) -> tuple[NDArray[np.float64], tuple[NoteEvent, ...]]: ...
    def apply_reverb(
        self,
        pcm: NDArray[np.float64],
        sr: int,
        onsets_s: Sequence[float],
        wet: float,
        *,
        ioi_gated: bool = True,
        cyclic: bool = False,
    ) -> NDArray[np.float64]: ...
    def echo_ratios_db(
        self,
        dry: NDArray[np.float64],
        wet_sig: NDArray[np.float64],
        sr: int,
        onsets_s: Sequence[float],
    ) -> list[float]: ...
    def freeverb_return(self, pcm: NDArray[np.float64], sr: int) -> NDArray[np.float64]: ...
    def ioi_scales(
        self, n_samples: int, onset_samples: Sequence[int], sr: int
    ) -> NDArray[np.float64]: ...
    def damped_comb(self, x: NDArray[np.float64], delay: int) -> NDArray[np.float64]: ...


spike: _Spike = cast(_Spike, _spike_module)

SR = SAMPLE_RATE


@pytest.fixture(scope="module")
def bell_fixture() -> tuple[np.ndarray, list[float]]:
    dry, notes = spike.bell_loop()
    return dry, [n.start for n in notes]


def test_candidate_wet_passes_gate_and_band_top_fails(
    bell_fixture: tuple[np.ndarray, list[float]],
) -> None:
    dry, onsets = bell_fixture
    cand = spike.apply_reverb(dry, SR, onsets, spike.CANDIDATE_WET, cyclic=True)
    ratios = spike.echo_ratios_db(dry, cand, SR, onsets)
    print(f"candidate wet {spike.CANDIDATE_WET}: primary echo ratios dB = {ratios}")
    assert ratios and max(ratios) <= spike.GATE_DB

    top = spike.apply_reverb(dry, SR, onsets, spike.MAX_WET, cyclic=True)
    top_ratios = spike.echo_ratios_db(dry, top, SR, onsets)
    print(f"max wet {spike.MAX_WET}: primary echo ratios dB = {top_ratios}")
    assert max(top_ratios) > spike.GATE_DB

    off = spike.apply_reverb(dry, SR, onsets, 0.0, cyclic=True)
    np.testing.assert_array_equal(off, dry)


def test_schedule_reverb_wet_default_stays_off() -> None:
    schedule = SegmentSchedule(
        pcm_hash="ab" * 32,
        segment=Segment(0.0, 8.0, False, 0),
        key=Key(9, "minor"),
        tempo=Tempo(4, 0.0, tempo_bpm=120.0),
        slots=(Slot(0, 1, 9, "minor"),),
        density_target=0.5,
        register_centre=69.0,
    )
    assert schedule.reverb_wet == 0.0


def test_damped_comb_matches_naive_sample_loop() -> None:
    rng = np.random.default_rng(40)
    x = rng.standard_normal(500)
    delay = 7
    got = spike.damped_comb(x, delay)
    want = np.zeros_like(x)
    lp = np.zeros_like(x)
    for n in range(x.size):
        delayed = lp[n - delay] if n >= delay else 0.0
        want[n] = x[n] + spike.COMB_FEEDBACK * delayed
        prev = lp[n - 1] if n > 0 else 0.0
        lp[n] = spike.COMB_DAMP * prev + (1.0 - spike.COMB_DAMP) * want[n]
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_freeverb_deterministic_and_silent_on_silence() -> None:
    impulse = np.zeros(SR)
    impulse[0] = 1.0
    a = spike.freeverb_return(impulse, SR)
    b = spike.freeverb_return(impulse, SR)
    np.testing.assert_array_equal(a, b)
    assert np.all(np.isfinite(a))
    assert float(np.max(np.abs(a))) > 0.05  # audible return, not a no-op
    np.testing.assert_array_equal(spike.freeverb_return(np.zeros(SR), SR), np.zeros(SR))


def test_ioi_gating_scales_fast_fixture_down() -> None:
    dry, notes = spike.fast_bells()
    onsets = [n.start for n in notes]
    gated = spike.apply_reverb(dry, SR, onsets, spike.CANDIDATE_WET, ioi_gated=True)
    ungated = spike.apply_reverb(dry, SR, onsets, spike.CANDIDATE_WET, ioi_gated=False)
    g_rms = float(np.sqrt(np.mean((gated - dry) ** 2)))
    u_rms = float(np.sqrt(np.mean((ungated - dry) ** 2)))
    print(f"fast IOI return RMS gated={g_rms:.5f} ungated={u_rms:.5f}")
    assert 0.0 < g_rms < 0.75 * u_rms

    slow_onsets = [int(t * SR) for t in (0.0, 1.2, 2.4)]
    scales = spike.ioi_scales(int(3.6 * SR), slow_onsets, SR)
    np.testing.assert_array_equal(scales, np.ones(int(3.6 * SR)))


def test_wet_cap_and_validation(bell_fixture: tuple[np.ndarray, list[float]]) -> None:
    dry, onsets = bell_fixture
    with pytest.raises(ValueError, match="wet"):
        spike.apply_reverb(dry, SR, onsets, spike.MAX_WET + 0.01)
    with pytest.raises(ValueError, match="wet"):
        spike.apply_reverb(dry, SR, onsets, -0.01)
    with pytest.raises(ValueError, match="sr"):
        spike.freeverb_return(dry, 0)
    bad = dry.copy()
    bad[0] = math.inf
    with pytest.raises(ValueError, match="finite"):
        spike.apply_reverb(bad, SR, onsets, spike.CANDIDATE_WET)


def test_cyclic_preroll_seam_and_loudness(
    bell_fixture: tuple[np.ndarray, list[float]],
) -> None:
    dry, onsets = bell_fixture
    cand = spike.apply_reverb(dry, SR, onsets, spike.CANDIDATE_WET, cyclic=True)
    zero_state = spike.apply_reverb(dry, SR, onsets, spike.CANDIDATE_WET, cyclic=False)
    # Sparse fixture: the wrap tail has decayed for ~2 s by the loop
    # point, so cyclic vs zero-state differ only slightly (recorded);
    # both must keep the seam gate and stay within 0.5 LU of dry.
    max_diff = float(np.max(np.abs(cand - zero_state)))
    print(f"cyclic vs zero-state max abs diff = {max_diff:.3g}")
    assert max_diff < 1e-3
    ret_head_rms = float(np.sqrt(np.mean((cand - dry)[: _head(SR)] ** 2)))
    assert ret_head_rms > 0.005  # return present from the loop start

    for sig in (dry, cand):
        assert seam_metrics(sig, SR).passed
    delta = measure_loudness(cand, SR).integrated_lufs - measure_loudness(dry, SR).integrated_lufs
    print(f"loudness delta wet-dry = {delta:+.2f} LU")
    assert abs(delta) < 0.5


def _head(sr: int) -> int:
    return int(math.floor(0.1 * sr + 0.5))
