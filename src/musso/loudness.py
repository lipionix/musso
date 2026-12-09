"""Single in-memory loudness meter (S8, issue #38; DESIGN §12).

BS.1770 K-weighted gated integrated loudness + 4x true peak over PCM in
memory — no file IO, no ffmpeg at runtime (ffmpeg ``ebur128=peak=true``
is a dev-test reference only, see ``tests/test_loudness.py``). One meter
for the CLI and the future GUI (single-engine principle, DESIGN §12;
resolves conflict C-18).

Everything is computed from the frozen standard, never copied 48 k
tables: the shelf + high-pass biquad coefficients are derived per
sample rate from the BS.1770-4 recipes in the DESIGN constants
appendix ("BS.1770-4 K-weighting coefficient recipes"), and gating is
the standard two-stage scheme (400 ms blocks, 75% overlap, −70 LUFS
absolute gate, −10 LU relative gate, −0.691 offset).

PCM convention: float samples, full scale 1.0 = 0 dBFS. ``(n,)`` is
mono; ``(n, channels)`` sums per-channel mean squares with weight 1.0
per channel (the DESIGN-pinned mono weight). Silence measures −inf.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "ABS_GATE_LUFS",
    "BLOCK_S",
    "HOP_S",
    "HPF_FC_HZ",
    "HPF_Q",
    "LOUDNESS_OFFSET",
    "REL_GATE_LU",
    "SHELF_FC_HZ",
    "SHELF_GAIN_DB",
    "SHELF_Q",
    "TRUE_PEAK_OVERSAMPLE",
    "LoudnessMeasurement",
    "gain_reduction_db",
    "integrated_lufs",
    "k_weighting_coefficients",
    "measure_loudness",
    "peak_dbfs",
    "true_peak_dbfs",
]

F64 = NDArray[np.float64]

# K-weighting shelf (pre-filter) — DESIGN constants appendix (BS.1770-4).
SHELF_FC_HZ = 1681.974450955533
SHELF_Q = 0.7071752369554196
SHELF_GAIN_DB = 3.99984385397
# K-weighting high-pass / RLB — DESIGN constants appendix (BS.1770-4).
HPF_FC_HZ = 38.13547087602444
HPF_Q = 0.5003270373238773

# Gating (BS.1770-4; DESIGN constants appendix, pinned by #38).
BLOCK_S = 0.4  # 400 ms blocks
HOP_S = 0.1  # 75% overlap → 100 ms hop
ABS_GATE_LUFS = -70.0
REL_GATE_LU = -10.0
LOUDNESS_OFFSET = -0.691

# True peak: max|resample_poly(x, 4, 1)| — frozen definition (DESIGN §12).
TRUE_PEAK_OVERSAMPLE = 4


@dataclass(frozen=True)
class LoudnessMeasurement:
    """One-shot meter reading over a PCM buffer (DESIGN §12).

    ``integrated_lufs`` is the BS.1770 gated integrated loudness,
    ``true_peak_dbfs`` the 4x-oversampled true peak and
    ``sample_peak_dbfs`` the plain sample peak (all dBFS/LUFS; −inf for
    silence).
    """

    integrated_lufs: float
    true_peak_dbfs: float
    sample_peak_dbfs: float

    @property
    def integrated(self) -> float:
        """Alias for :attr:`integrated_lufs`."""
        return self.integrated_lufs

    @property
    def true_peak(self) -> float:
        """Alias for :attr:`true_peak_dbfs`."""
        return self.true_peak_dbfs


def _validate_sr(sr: int) -> None:
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"sr must be a positive int, got {sr!r}")


def _as_pcm(pcm: ArrayLike) -> F64:
    """Float64 PCM as ``(n,)`` mono or ``(n, channels)``; refuses junk."""
    x = np.asarray(pcm, dtype=np.float64)
    if x.ndim not in (1, 2) or x.shape[0] == 0 or (x.ndim == 2 and x.shape[1] == 0):
        raise ValueError(
            f"pcm must be a non-empty (n,) or (n, channels) array, got shape {x.shape}"
        )
    if not np.all(np.isfinite(x)):
        raise ValueError("pcm contains non-finite samples")
    return x


def _dbfs(peak: float) -> float:
    return 20.0 * math.log10(peak) if peak > 0.0 else float("-inf")


def k_weighting_coefficients(
    sr: int,
) -> tuple[
    tuple[tuple[float, float, float], tuple[float, float, float]],
    tuple[tuple[float, float, float], tuple[float, float, float]],
]:
    """BS.1770 K-weighting biquads at ``sr``, computed from the standard
    formulas (DESIGN constants appendix; never copied 48 k tables).

    Returns ``((shelf_b, shelf_a), (hp_b, hp_a))`` with ``a`` in the
    normalised form ``[1, a1, a2]``, shelf first (the pre-filter), then
    the high-pass/RLB stage.
    """
    _validate_sr(sr)

    def _stage(fc: float, q: float) -> tuple[float, float, float, float]:
        k = math.tan(math.pi * fc / sr)
        a0 = 1.0 + k / q + k * k
        return k, a0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0

    k, a0, a1, a2 = _stage(SHELF_FC_HZ, SHELF_Q)
    vh = 10.0 ** (SHELF_GAIN_DB / 20.0)
    vb = vh**0.499666774155
    shelf_b = (
        (vh + vb * k / SHELF_Q + k * k) / a0,
        2.0 * (k * k - vh) / a0,
        (vh - vb * k / SHELF_Q + k * k) / a0,
    )
    shelf_a = (1.0, a1, a2)

    k, a0, a1, a2 = _stage(HPF_FC_HZ, HPF_Q)
    hp_b = (1.0 / a0, -2.0 / a0, 1.0 / a0)
    hp_a = (1.0, a1, a2)
    return (shelf_b, shelf_a), (hp_b, hp_a)


def _loudness_from_z(z: NDArray[np.float64]) -> float:
    """Two-stage BS.1770 gating over per-block mean squares ``z_j``."""
    with np.errstate(divide="ignore"):
        block_lufs = LOUDNESS_OFFSET + 10.0 * np.log10(z)
    abs_keep = block_lufs > ABS_GATE_LUFS
    if not np.any(abs_keep):
        return float("-inf")
    ungated = LOUDNESS_OFFSET + 10.0 * math.log10(float(np.mean(z[abs_keep])))
    rel_keep = abs_keep & (block_lufs > ungated + REL_GATE_LU)
    return LOUDNESS_OFFSET + 10.0 * math.log10(float(np.mean(z[rel_keep])))


def integrated_lufs(pcm: ArrayLike, sr: int) -> float:
    """BS.1770 gated integrated loudness in LUFS (DESIGN §12, BS.1770-4).

    K-weight (shelf → high-pass, coefficients computed at ``sr``), then
    per-block gated mean-square including the −0.691 offset: 400 ms
    blocks at 100 ms hop, blocks above −70 LUFS kept, then blocks above
    (ungated −10 LU) kept. Mono channel weight 1.0; multichannel sums
    per-channel mean squares at weight 1.0 each. Silence → −inf.
    Signals shorter than one block use a single whole-signal block
    (the standard leaves sub-block signals undefined); a trailing
    partial block is otherwise discarded.
    """
    from scipy.signal import lfilter  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]  # lazy

    _validate_sr(sr)
    x = _as_pcm(pcm)
    (shelf_b, shelf_a), (hp_b, hp_a) = k_weighting_coefficients(sr)
    y = np.asarray(
        lfilter(hp_b, hp_a, lfilter(shelf_b, shelf_a, x, axis=0), axis=0), dtype=np.float64
    )  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]

    block = max(1, int(round(BLOCK_S * sr)))
    hop = max(1, int(round(HOP_S * sr)))
    n = y.shape[0]
    if n < block:
        z = np.array([float(np.sum(np.mean(y * y, axis=0)))])
    else:
        z = np.array(
            [
                float(np.sum(np.mean(y[start : start + block] * y[start : start + block], axis=0)))
                for start in range(0, n - block + 1, hop)
            ]
        )
    return _loudness_from_z(z)


def peak_dbfs(pcm: ArrayLike) -> float:
    """Sample-peak level in dBFS (max |sample| across channels); silence → −inf."""
    x = _as_pcm(pcm)
    return _dbfs(float(np.max(np.abs(x))))


def true_peak_dbfs(pcm: ArrayLike, sr: int | None = None) -> float:
    """True peak in dBFS: ``max|resample_poly(x, 4, 1)|`` (DESIGN §12).

    Oversampling factor 4 is part of the frozen definition and does not
    depend on ``sr``; ``sr`` is accepted (and validated) only for call
    symmetry with :func:`integrated_lufs`. Silence → −inf.
    """
    from scipy.signal import resample_poly  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]  # lazy

    if sr is not None:
        _validate_sr(sr)
    x = _as_pcm(pcm)
    up = resample_poly(x, TRUE_PEAK_OVERSAMPLE, 1, axis=0)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    return _dbfs(float(np.max(np.abs(up))))


def gain_reduction_db(before: ArrayLike, after: ArrayLike) -> float:
    """Tanh-ceiling gain reduction in dB (definition owned here, #38).

    Peak-level reduction measured on the actual signal: peak dBFS
    before the waveshaper minus peak dBFS after it. Both silent → 0.0;
    signal → silence → +inf. R2/C3 consume this per-render figure.
    """
    peak_before = peak_dbfs(before)
    peak_after = peak_dbfs(after)
    if math.isinf(peak_before) and math.isinf(peak_after):
        return 0.0
    return peak_before - peak_after


def measure_loudness(pcm: ArrayLike, sr: int) -> LoudnessMeasurement:
    """Full meter reading (integrated LUFS + true/sample peak) in one call."""
    _validate_sr(sr)
    return LoudnessMeasurement(
        integrated_lufs=integrated_lufs(pcm, sr),
        true_peak_dbfs=true_peak_dbfs(pcm, sr),
        sample_peak_dbfs=peak_dbfs(pcm),
    )
