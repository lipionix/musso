"""Librosa-backed A1 chroma behind the optional ``[analysis]`` extra (#83).

Hand-rolled :func:`musso.analysis.analyze_coarse` stays the runtime
default. This module is the A1b fallback/oracle created when the
#15 parity trigger fired (histogram corr < 0.95): with
``uv sync --extra analysis`` (librosa pinned ``1.0.1``) A1 chroma can
be produced by librosa ``chroma_stft`` interchangeably, and
:func:`chroma_parity` scores agreement against the DESIGN threshold
``PARITY_CORR_THRESHOLD`` (0.95). Importing this module never imports
librosa; the import is lazy and guarded, so a default install works
without the extra.

Matched definition (decided here, re-running the #15 comparison):
librosa's default path uses a power spectrogram + L_inf norm, A1 a
magnitude sum over nearest-MIDI bins + L2/frame. The matched target is
magnitude + L2: feed ``|STFT|`` (same frozen grid — ``n_fft=4096``,
``hop=1024``, Hann, ``center=False``, ``tuning=0.0``) to
``chroma_stft`` as ``S`` with ``norm=2`` instead of letting librosa
square it internally. On the three synthetic fixtures this reaches
the trigger (histogram Pearson r / aggregated-cosine mean):

- synth-chord-seq (8 s): 0.974 / 0.964
- synth-tone-seq (14 s): 0.983 / 0.970
- synth-harmonic-prog (12 s): 0.986 / 0.975

Real tracks do not reach 0.95 under any tested variant (#83 evidence:
magnitude+L2 hist r 0.557 / -0.228 while histogram cosine was
0.988/0.986). The gap is A1's fixed per-PC bin-count bias (every FFT
bin weights 1.0, so pitch classes own unequal bin counts; librosa
equalises per semitone) dominating Pearson on near-uniform
12-bin histograms — irreducible without changing A1's runtime bin
assignment. That is why librosa is adopted as a dev/parity extra
only, not promoted to the runtime default (see docs/DECISIONS.md).

Librosa's unnormalised STFT magnitude is exactly ``NPERSEG / 2`` x
scipy's on the frozen grid, so dividing by 2048 makes the librosa
``CoarseAnalysis`` interchangeable including magnitude scale.
"""

from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Any

import numpy as np

from musso.analysis import (
    FLATNESS_MAX_HZ,
    FLATNESS_MIN_HZ,
    HOP_SAMPLES,
    NPERSEG,
    SAMPLE_RATE,
    CoarseAnalysis,
    aggregate_frames,
)

__all__ = [
    "PARITY_CORR_THRESHOLD",
    "ChromaParity",
    "LibrosaUnavailableError",
    "analyze_coarse_librosa",
    "chroma_parity",
    "librosa_available",
    "librosa_chroma",
]

PARITY_CORR_THRESHOLD = 0.95

_EPS = 1e-12
_MAGNITUDE_SCALE = NPERSEG / 2.0  # librosa |STFT| = 2048 x scipy on this grid


class LibrosaUnavailableError(RuntimeError):
    """Raised when the ``[analysis]`` extra (librosa) is not installed."""


@dataclass(frozen=True)
class ChromaParity:
    """Agreement between two aggregated chroma arrays (see #83)."""

    hist_corr: float  # Pearson r of the 12-bin PC histograms
    aggregated_cosine_mean: float  # mean per-window cosine (common windows)

    @property
    def meets_threshold(self) -> bool:
        """True when ``hist_corr`` reaches the DESIGN A1b trigger."""
        return self.hist_corr >= PARITY_CORR_THRESHOLD


def librosa_available() -> bool:
    """True when librosa is importable (i.e. the extra is installed)."""
    return find_spec("librosa") is not None


def _require_librosa() -> Any:
    try:
        return import_module("librosa")
    except ImportError as exc:
        raise LibrosaUnavailableError(
            "librosa is not installed; the librosa analysis fallback is "
            "optional — install it with `uv sync --extra analysis` "
            "(or `pip install musso[analysis]`)"
        ) from exc


def _validate_pcm(pcm: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"sample_rate must be {SAMPLE_RATE}, got {sample_rate}")
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"pcm must be 1-D mono, got shape {arr.shape}")
    if arr.size and not np.all(np.isfinite(arr)):
        raise ValueError("pcm contains non-finite samples")
    return arr


def _empty_analysis(n_samples: int) -> CoarseAnalysis:
    freqs = np.fft.rfftfreq(NPERSEG, d=1.0 / SAMPLE_RATE)
    empty = np.empty(0, dtype=np.float64)
    return CoarseAnalysis(
        freqs=freqs,
        times=empty.copy(),
        magnitude=np.empty((freqs.shape[0], 0), dtype=np.float32),
        chroma=np.empty((0, 12), dtype=np.float64),
        log_energy=empty.copy(),
        flatness=empty.copy(),
        centroid_hz=empty.copy(),
        aggregated=aggregate_frames(np.empty((0, 12)), empty, empty, empty, empty),
        n_samples=n_samples,
    )


def _magnitude_and_chroma(pcm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scaled magnitude ``(freqs, frames)`` + matched chroma ``(frames, 12)``."""
    librosa = _require_librosa()
    spectrum: Any = librosa.stft(
        pcm, n_fft=NPERSEG, hop_length=HOP_SAMPLES, window="hann", center=False
    )
    raw_magnitude = np.abs(np.asarray(spectrum))
    magnitude = (raw_magnitude / _MAGNITUDE_SCALE).astype(np.float32)
    chromagram: Any = librosa.feature.chroma_stft(
        S=raw_magnitude,
        sr=SAMPLE_RATE,
        n_fft=NPERSEG,
        hop_length=HOP_SAMPLES,
        center=False,
        tuning=0.0,
        norm=2,
    )
    chroma = np.transpose(np.asarray(chromagram, dtype=np.float64))
    return magnitude, chroma


def librosa_chroma(pcm: np.ndarray, *, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Per-STFT-frame matched-definition chroma, ``(n_frames, 12)``, L2 rows.

    Same frozen grid and empty-input semantics as
    :func:`musso.analysis.analyze_coarse`. Raises
    :class:`LibrosaUnavailableError` when the extra is absent.
    """
    arr = _validate_pcm(pcm, sample_rate)
    if arr.shape[0] < NPERSEG:
        return np.empty((0, 12), dtype=np.float64)
    _, chroma = _magnitude_and_chroma(arr)
    return chroma


def analyze_coarse_librosa(pcm: np.ndarray, *, sample_rate: int = SAMPLE_RATE) -> CoarseAnalysis:
    """A1 coarse analysis with librosa chroma, drop-in for ``analyze_coarse``.

    Magnitude is rescaled to scipy's (see module docstring), so every
    ``CoarseAnalysis`` field is comparable; only the chroma producer
    differs (matched magnitude+L2 definition).
    """
    arr = _validate_pcm(pcm, sample_rate)
    if arr.shape[0] < NPERSEG:
        return _empty_analysis(int(arr.shape[0]))
    magnitude, chroma = _magnitude_and_chroma(arr)
    freqs = np.fft.rfftfreq(NPERSEG, d=1.0 / SAMPLE_RATE)
    times = (
        np.arange(magnitude.shape[1], dtype=np.float64) * HOP_SAMPLES + NPERSEG / 2.0
    ) / SAMPLE_RATE
    # Log-energy/flatness/centroid mirror musso.analysis formulas exactly.
    power = magnitude.astype(np.float64) ** 2
    log_energy = np.log(np.sum(power, axis=0, dtype=np.float64) + _EPS)
    band = (freqs >= FLATNESS_MIN_HZ) & (freqs <= FLATNESS_MAX_HZ)
    floored = power[band] + _EPS
    flatness = np.exp(np.mean(np.log(floored), axis=0)) / np.mean(floored, axis=0)
    denominator = np.sum(magnitude, axis=0, dtype=np.float64)
    centroid_hz = np.divide(
        freqs.astype(magnitude.dtype, copy=False) @ magnitude,
        denominator,
        out=np.zeros(magnitude.shape[1], dtype=np.float64),
        where=denominator > 0.0,
    )
    aggregated = aggregate_frames(chroma, log_energy, flatness, centroid_hz, times)
    return CoarseAnalysis(
        freqs=freqs,
        times=times,
        magnitude=magnitude,
        chroma=chroma,
        log_energy=log_energy,
        flatness=flatness,
        centroid_hz=centroid_hz,
        aggregated=aggregated,
        n_samples=int(arr.shape[0]),
    )


def chroma_parity(reference: np.ndarray, candidate: np.ndarray) -> ChromaParity:
    """Histogram Pearson r + mean aggregated cosine between two chromas.

    Inputs are aggregated chroma arrays of identical ``(n_windows, 12)``
    shape. A constant histogram has no Pearson r: identical inputs
    score 1.0, differing constant histograms 0.0.
    """
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape or ref.ndim != 2 or ref.shape[1] != 12:
        raise ValueError(
            f"reference and candidate must be matching (n_windows, 12) arrays, "
            f"got {ref.shape} and {cand.shape}"
        )
    if ref.shape[0] == 0:
        return ChromaParity(hist_corr=0.0, aggregated_cosine_mean=0.0)
    ref_hist = np.sum(ref, axis=0)
    cand_hist = np.sum(cand, axis=0)
    if float(np.std(ref_hist)) == 0.0 or float(np.std(cand_hist)) == 0.0:
        hist_corr = 1.0 if np.array_equal(ref_hist, cand_hist) else 0.0
    else:
        corr = float(np.corrcoef(ref_hist, cand_hist)[0, 1])
        hist_corr = corr if np.isfinite(corr) else 0.0
    ref_norms = np.linalg.norm(ref, axis=1)
    cand_norms = np.linalg.norm(cand, axis=1)
    live = (ref_norms > 0.0) & (cand_norms > 0.0)
    if not np.any(live):
        cosine_mean = 0.0
    else:
        dots = np.sum(ref[live] * cand[live], axis=1)
        cosine_mean = float(np.mean(dots / (ref_norms[live] * cand_norms[live])))
    return ChromaParity(hist_corr=hist_corr, aggregated_cosine_mean=cosine_mean)
