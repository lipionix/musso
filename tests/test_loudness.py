"""S8 loudness meter tests (issue #38; DESIGN §12).

PRIMARY analytic gate (always runs): a −20 dBFS 1 kHz sine must read
≈ −23 LUFS ±0.3, with the expected value computed here from first
principles (biquad frequency response at 1 kHz × sine mean-square ×
−0.691 offset), independent of the module's time-domain filtering.

SECONDARY: ``ffmpeg ebur128=peak=true`` as dev-test reference only,
within ±0.2 LU integrated / ±0.3 dB true-peak on synthetic fixtures.
If ffmpeg is unavailable the test SKIPS explicitly (visible in the
pytest skip count) and the analytic gate alone decides pass/fail.
"""

import math
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from musso.loudness import (
    gain_reduction_db,
    integrated_lufs,
    k_weighting_coefficients,
    measure_loudness,
    peak_dbfs,
    true_peak_dbfs,
)

SR = 22050  # musso render rate


def _recipe_biquads(sr: int) -> tuple[tuple[tuple[float, ...], tuple[float, ...]], ...]:
    """BS.1770-4 recipes re-derived in-test (DESIGN constants appendix)."""
    out: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
    # Shelf (pre-filter).
    fc, q, g = 1681.974450955533, 0.7071752369554196, 3.99984385397
    k = math.tan(math.pi * fc / sr)
    vh = 10.0 ** (g / 20.0)
    vb = vh**0.499666774155
    a0 = 1.0 + k / q + k * k
    out.append(
        (
            (
                (vh + vb * k / q + k * k) / a0,
                2.0 * (k * k - vh) / a0,
                (vh - vb * k / q + k * k) / a0,
            ),
            (1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0),
        )
    )
    # High-pass (RLB).
    fc, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * fc / sr)
    a0 = 1.0 + k / q + k * k
    out.append(
        (
            (1.0 / a0, -2.0 / a0, 1.0 / a0),
            (1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0),
        )
    )
    return tuple(out)


def _expected_sine_lufs(amp_peak: float, freq: float, sr: int) -> float:
    """First-principles LUFS for a constant sine: −0.691 + 10·log10(mean-square · |H(f)|²)."""
    gain2 = 1.0
    w = 2.0 * math.pi * freq / sr
    z1 = complex(math.cos(w), -math.sin(w))
    z2 = z1 * z1
    for b, a in _recipe_biquads(sr):
        h = (b[0] + b[1] * z1 + b[2] * z2) / (a[0] + a[1] * z1 + a[2] * z2)
        gain2 *= abs(h) ** 2
    return -0.691 + 10.0 * math.log10((amp_peak**2 / 2.0) * gain2)


def _sine(amp: float, freq: float, sr: int, seconds: float) -> np.ndarray:
    t = np.arange(int(round(seconds * sr))) / sr
    return amp * np.sin(2.0 * np.pi * freq * t)


@pytest.mark.gate
@pytest.mark.parametrize("sr", [22050, 48000])
def test_analytic_gate_minus20dbfs_1khz(sr: int) -> None:
    """PRIMARY: −20 dBFS 1 kHz constant sine ≈ −23 LUFS (expected from first principles)."""
    amp = 10.0 ** (-20.0 / 20.0)
    x = _sine(amp, 1000.0, sr, 5.0)
    expected = _expected_sine_lufs(amp, 1000.0, sr)
    assert abs(expected - (-23.0)) <= 0.3  # acceptance anchor itself
    measured = integrated_lufs(x, sr)
    assert abs(measured - expected) <= 0.3
    assert abs(measured - (-23.0)) <= 0.3


@pytest.mark.gate
def test_coefficients_computed_per_sr() -> None:
    """Coefficients are computed per-sr (never a copied 48 k table)."""
    for sr in (22050, 44100, 48000):
        assert k_weighting_coefficients(sr) == _recipe_biquads(sr)
    assert k_weighting_coefficients(22050) != k_weighting_coefficients(48000)
    # At 48 k the formulas reproduce the published BS.1770 table values.
    (shelf_b, shelf_a), (hp_b, hp_a) = k_weighting_coefficients(48000)
    assert shelf_b == pytest.approx(
        (1.53512485958697, -2.69169618940638, 1.19839281085285), abs=1e-9
    )
    assert shelf_a == pytest.approx((1.0, -1.69065929318241, 0.73248077421585), abs=1e-9)
    # HP stage reproduces the 48 k table to ~1e-6 (DESIGN recipe constants).
    assert hp_b == pytest.approx(
        (0.995030928572689, -1.99006185714538, 0.995030928572689), abs=1e-5
    )
    assert hp_a == pytest.approx((1.0, -1.99004745483398, 0.99007225036621), abs=1e-5)


def test_silence_and_below_absolute_gate() -> None:
    assert integrated_lufs(np.zeros(SR * 2), SR) == float("-inf")
    assert true_peak_dbfs(np.zeros(SR)) == float("-inf")
    assert peak_dbfs(np.zeros(SR)) == float("-inf")
    # −75 dBFS constant tone: every block below the −70 LUFS absolute gate.
    assert integrated_lufs(_sine(10.0 ** (-75.0 / 20.0), 1000.0, SR, 2.0), SR) == float("-inf")


def test_relative_gate_excludes_quiet_tail() -> None:
    loud = _sine(0.2, 440.0, SR, 4.0)
    mixed = np.concatenate([loud, np.zeros(SR * 4)])
    # Silent blocks gated out absolutely → same reading as the loud part alone.
    assert abs(integrated_lufs(mixed, SR) - integrated_lufs(loud, SR)) <= 0.3


def test_stereo_dual_mono_sums_channels() -> None:
    mono = _sine(0.1, 1000.0, SR, 3.0)
    dual = np.column_stack([mono, mono])
    assert (
        abs(integrated_lufs(dual, SR) - integrated_lufs(mono, SR) - 10.0 * math.log10(2.0)) <= 0.05
    )


def test_short_signal_single_block() -> None:
    x = _sine(0.1, 1000.0, SR, 0.1)  # < one 400 ms block
    expected = _expected_sine_lufs(0.1, 1000.0, SR)
    assert abs(integrated_lufs(x, SR) - expected) <= 0.5


def test_true_peak_recovers_intersample_peak() -> None:
    # 5.5 kHz at 22050 Hz: ~4 samples/cycle, sample peak misses the true peak.
    amp = 0.5
    x = amp * np.sin(2.0 * np.pi * 5500.0 * (np.arange(SR * 2) / SR) + 0.7)
    expected_tp = 20.0 * math.log10(amp)
    assert abs(true_peak_dbfs(x) - expected_tp) <= 0.2
    assert true_peak_dbfs(x) >= peak_dbfs(x) - 0.05


def test_gain_reduction_definition() -> None:
    before = _sine(0.8, 440.0, SR, 1.0)
    after = 0.5 * before  # −6.02 dB
    assert abs(gain_reduction_db(before, after) - 20.0 * math.log10(2.0)) <= 1e-9
    assert gain_reduction_db(np.zeros(SR), np.zeros(SR)) == 0.0
    assert gain_reduction_db(before, np.zeros_like(before)) == float("inf")


def test_measure_loudness_fields() -> None:
    m = measure_loudness(_sine(0.1, 1000.0, SR, 3.0), SR)
    assert abs(m.integrated_lufs - (-23.0)) <= 0.3
    assert abs(m.true_peak_dbfs - (-20.0)) <= 0.3
    assert abs(m.sample_peak_dbfs - (-20.0)) <= 0.1
    assert m.integrated == m.integrated_lufs
    assert m.true_peak == m.true_peak_dbfs


def test_validation() -> None:
    x = _sine(0.1, 1000.0, SR, 1.0)
    with pytest.raises(ValueError):
        integrated_lufs(x, 0)
    with pytest.raises(ValueError):
        integrated_lufs(np.array([]), SR)
    with pytest.raises(ValueError):
        integrated_lufs(np.zeros((10, 2, 2)), SR)
    with pytest.raises(ValueError):
        integrated_lufs(np.array([np.nan, 0.0]), SR)
    with pytest.raises(ValueError):
        true_peak_dbfs(x, -1)


def _ffmpeg_ebur128(path: str) -> tuple[float, float]:
    proc = subprocess.run(
        [
            shutil.which("ffmpeg") or "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            path,
            "-filter_complex",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    integrated = true_peak = None
    section = ""
    for line in proc.stderr.splitlines():
        s = line.strip()
        if s.startswith("Integrated loudness"):
            section = "I"
        elif s.startswith("True peak"):
            section = "TP"
        elif section == "I" and s.startswith("I:"):
            integrated = float(s.split()[1])
            section = ""
        elif section == "TP" and s.startswith("Peak:"):
            true_peak = float(s.split()[1])
            section = ""
    assert integrated is not None and true_peak is not None, proc.stderr[-2000:]
    return integrated, true_peak


def _fixtures() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    t = np.arange(SR * 6) / SR
    sine = 0.1 * np.sin(2.0 * np.pi * 1000.0 * t)
    tone440 = 0.2 * np.sin(2.0 * np.pi * 440.0 * np.arange(SR * 2) / SR)
    return {
        "sine1k_mono": sine,
        "sine1k_stereo_dual": np.column_stack([sine, sine]),
        "noise_mono": np.clip(rng.standard_normal(len(t)) * 0.08, -0.9, 0.9),
        "burst_mono": np.concatenate([tone440, np.zeros(SR), 0.25 * tone440, np.zeros(SR * 2)]),
        "chirp_mono": 0.15 * np.sin(2.0 * np.pi * (200.0 + 800.0 * t / 6.0) * t),
    }


def test_ffmpeg_ebur128_cross_check(tmp_path: Path) -> None:
    """SECONDARY: vs ffmpeg ebur128 within ±0.2 LU / ±0.3 dB; explicit SKIP if absent."""
    if shutil.which("ffmpeg") is None:
        pytest.skip(
            "ffmpeg unavailable: ebur128 cross-check skipped (analytic gate still decisive)"
        )
    for name, x in _fixtures().items():
        xi = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
        wav = tmp_path / f"{name}.wav"
        with wave.open(str(wav), "wb") as wf:
            wf.setnchannels(1 if xi.ndim == 1 else xi.shape[1])
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(xi.tobytes())
        ff_i, ff_tp = _ffmpeg_ebur128(str(wav))
        xf = xi.astype(np.float64) / 32768.0  # exactly what ffmpeg decodes
        assert abs(integrated_lufs(xf, SR) - ff_i) <= 0.2, name
        assert abs(true_peak_dbfs(xf, SR) - ff_tp) <= 0.3, name
