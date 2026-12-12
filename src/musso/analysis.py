"""Coarse whole-track analysis (A1, issue #14).

Pure array-in/dataclass-out DSP: one STFT pass feeds every feature, so
later stages (A2 candidates, A3 tuning peaks, A4 onset envelope) reuse
the retained magnitude instead of recomputing an STFT. The complex
spectrum is consumed once to derive magnitude/chroma/etc. and then
dropped (phase is unused downstream; retaining it would double the
~80 MB/track footprint at 5 min).
No mutable module state -> safe to call from worker threads/processes.

Frozen recipe (DESIGN appendix A1-A3): ``scipy.signal.stft`` with
``fs=22050, window="hann", nperseg=4096, noverlap=3072,
boundary=None, padded=False`` (hop 1024). Chroma sums magnitude over
bins whose nearest MIDI note is 21-108, folded to pitch class,
L2-normalised per STFT frame, and emitted UNMAPPED (no tuning
correction — A3 estimates tuning, A5 applies it). STFT frames are
mean-aggregated onto a 0.5 s grid (grown, with a warning, only when
the ~2400-frame cap would be exceeded).

Inputs shorter than one STFT window (< 4096 samples) return empty
feature arrays rather than raising: the decode stage already refuses
inputs < 6 s, so this is only a defensive edge for direct callers.

Consumers: A2 works on ``aggregated.chroma`` and averages
``aggregated.centroid_hz`` over candidate windows (stored as sidecar
``segments.centroid_hz``); A3 reads per-frame peaks via
:func:`spectral_peaks` plus ``flatness``; A4 reads
``log_magnitude`` for onset diffs.
"""

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TextIO, cast

import numpy as np
import scipy.signal  # pyright: ignore[reportMissingTypeStubs]  # scipy ships no stubs

from musso.constants import SAMPLE_RATE

__all__ = [
    "AGGREGATION_WINDOW_S",
    "CHROMA_MIDI_HIGH",
    "CHROMA_MIDI_LOW",
    "FLATNESS_MAX_HZ",
    "FLATNESS_MIN_HZ",
    "HOP_SAMPLES",
    "MAX_AGGREGATED_FRAMES",
    "NOVERLAP",
    "NPERSEG",
    "SAMPLE_RATE",
    "AggregatedFrames",
    "CoarseAnalysis",
    "SpectralPeak",
    "aggregate_frames",
    "analyze_coarse",
    "frame_spectral_peaks",
    "mean_centroid_hz",
    "spectral_peaks",
]

logger = logging.getLogger(__name__)

NPERSEG = 4096
NOVERLAP = 3072
HOP_SAMPLES = NPERSEG - NOVERLAP
AGGREGATION_WINDOW_S = 0.5
MAX_AGGREGATED_FRAMES = 2400
CHROMA_MIDI_LOW = 21
CHROMA_MIDI_HIGH = 108
FLATNESS_MIN_HZ = 50.0
FLATNESS_MAX_HZ = 8000.0

_EPS = 1e-12


@dataclass(frozen=True)
class AggregatedFrames:
    """Per-aggregation-window means of the per-STFT-frame features."""

    chroma: np.ndarray  # (n_windows, 12) unmapped pitch classes
    log_energy: np.ndarray  # (n_windows,)
    flatness: np.ndarray  # (n_windows,) diagnostic only
    centroid_hz: np.ndarray  # (n_windows,)
    times: np.ndarray  # (n_windows,) nominal window centres (s)
    window_s: float


@dataclass(frozen=True)
class CoarseAnalysis:
    """One STFT pass + every feature derived from it (never recomputed)."""

    freqs: np.ndarray  # (n_freqs,) Hz, from the STFT call
    times: np.ndarray  # (n_frames,) STFT frame centre times (s)
    magnitude: np.ndarray  # |S| of the single STFT pass, (n_freqs, n_frames)
    chroma: np.ndarray  # (n_frames, 12) per-frame, L2-normalised, unmapped
    log_energy: np.ndarray  # (n_frames,) ln(sum |S|^2 + eps)
    flatness: np.ndarray  # (n_frames,) geometric/arithmetic mean power, 50-8000 Hz
    centroid_hz: np.ndarray  # (n_frames,) magnitude-weighted mean freq
    aggregated: AggregatedFrames
    n_samples: int

    @property
    def log_magnitude(self) -> np.ndarray:
        """``ln(magnitude + eps)`` for A4 onset diffs; call once, reuse."""
        return np.log(self.magnitude + _EPS)


@dataclass(frozen=True)
class SpectralPeak:
    """One local magnitude peak with parabolic-interpolated frequency."""

    freq_hz: float
    magnitude: float
    bin_index: int


def _pitch_class_matrix(freqs: np.ndarray, dtype: np.dtype) -> np.ndarray:
    matrix = np.zeros((freqs.shape[0], 12), dtype=dtype)
    positive = freqs > 0.0
    midi_float = 69.0 + 12.0 * np.log2(freqs[positive] / 440.0)
    midi = np.rint(midi_float).astype(np.int64)
    valid = (midi >= CHROMA_MIDI_LOW) & (midi <= CHROMA_MIDI_HIGH)
    rows = np.flatnonzero(positive)[valid]
    matrix[rows, midi[valid] % 12] = 1.0
    return matrix


def _chroma(magnitude: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    folded = _pitch_class_matrix(freqs, magnitude.dtype).T @ magnitude
    chroma = np.transpose(folded)  # (n_frames, 12)
    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    return np.divide(chroma, norms, out=np.zeros_like(chroma), where=norms > 0.0)


def _flatness(power: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    band = (freqs >= FLATNESS_MIN_HZ) & (freqs <= FLATNESS_MAX_HZ)
    floored = power[band] + _EPS
    geometric = np.exp(np.mean(np.log(floored), axis=0))
    arithmetic = np.mean(floored, axis=0)
    return geometric / arithmetic


def _centroid(magnitude: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    weights = freqs.astype(magnitude.dtype, copy=False)
    numerator = weights @ magnitude
    denominator = np.sum(magnitude, axis=0, dtype=np.float64)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros(magnitude.shape[1], dtype=np.float64),
        where=denominator > 0.0,
    )


def aggregate_frames(
    chroma: np.ndarray,
    log_energy: np.ndarray,
    flatness: np.ndarray,
    centroid_hz: np.ndarray,
    times: np.ndarray,
    *,
    window_s: float = AGGREGATION_WINDOW_S,
    max_frames: int = MAX_AGGREGATED_FRAMES,
) -> AggregatedFrames:
    """Mean-aggregate per-STFT-frame features onto a time grid.

    Window ``i`` covers ``[i*window_s, (i+1)*window_s)`` by frame
    centre time; ``AggregatedFrames.times`` holds window centres.
    When the frame count would exceed ``max_frames``, the window is
    grown by an integer multiplier (and a warning logged) so the
    result stays at/under the cap. Empty input -> empty output.
    """
    if window_s <= 0.0:
        raise ValueError(f"window_s must be positive, got {window_s}")
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    n_frames = int(times.shape[0])
    for name, arr in (
        ("chroma", chroma),
        ("log_energy", log_energy),
        ("flatness", flatness),
        ("centroid_hz", centroid_hz),
    ):
        if arr.shape[0] != n_frames:
            raise ValueError(f"{name} has {arr.shape[0]} frames, times has {n_frames}")
    if chroma.ndim != 2 or chroma.shape[1] != 12:
        raise ValueError(f"chroma must have shape (n_frames, 12), got {chroma.shape}")
    if n_frames == 0:
        return AggregatedFrames(
            chroma=np.empty((0, 12), dtype=np.float64),
            log_energy=np.empty(0, dtype=np.float64),
            flatness=np.empty(0, dtype=np.float64),
            centroid_hz=np.empty(0, dtype=np.float64),
            times=np.empty(0, dtype=np.float64),
            window_s=float(window_s),
        )

    def bins_for(win: float) -> tuple[np.ndarray, int]:
        bins = np.floor(times / win).astype(np.int64)
        return bins, int(bins[-1]) + 1 if n_frames else 0

    bins, n_windows = bins_for(window_s)
    if n_windows > max_frames:
        multiplier = math.ceil(n_windows / max_frames)
        grown = window_s * multiplier
        logger.warning(
            "aggregation window grown %.3g s -> %.3g s to cap aggregated "
            "frames at %d (would have been %d)",
            window_s,
            grown,
            max_frames,
            n_windows,
        )
        window_s = grown
        bins, n_windows = bins_for(window_s)

    counts = np.bincount(bins, minlength=n_windows).astype(np.float64)

    def mean_rows(arr: np.ndarray) -> np.ndarray:
        sums = np.zeros((n_windows, arr.shape[1]), dtype=np.float64)
        np.add.at(sums, bins, arr)
        return np.divide(sums, counts[:, None], out=sums, where=counts[:, None] > 0.0)

    def mean_cols(arr: np.ndarray) -> np.ndarray:
        sums = np.zeros(n_windows, dtype=np.float64)
        np.add.at(sums, bins, arr)
        return np.divide(sums, counts, out=sums, where=counts > 0.0)

    centres = (np.arange(n_windows, dtype=np.float64) + 0.5) * window_s
    return AggregatedFrames(
        chroma=mean_rows(chroma),
        log_energy=mean_cols(log_energy),
        flatness=mean_cols(flatness),
        centroid_hz=mean_cols(centroid_hz),
        times=centres,
        window_s=float(window_s),
    )


def analyze_coarse(pcm: np.ndarray, *, sample_rate: int = SAMPLE_RATE) -> CoarseAnalysis:
    """Run the single frozen STFT pass and derive all A1 features.

    ``pcm`` is mono float audio at 22050 Hz (as produced by decode).
    """
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"sample_rate must be {SAMPLE_RATE}, got {sample_rate}")
    pcm = np.asarray(pcm, dtype=np.float32)
    if pcm.ndim != 1:
        raise ValueError(f"pcm must be 1-D mono, got shape {pcm.shape}")
    if pcm.size and not np.all(np.isfinite(pcm)):
        raise ValueError("pcm contains non-finite samples")

    freqs = np.fft.rfftfreq(NPERSEG, d=1.0 / SAMPLE_RATE)
    if pcm.shape[0] < NPERSEG:
        empty_frames = np.empty(0, dtype=np.float64)
        return CoarseAnalysis(
            freqs=freqs,
            times=empty_frames.copy(),
            magnitude=np.empty((freqs.shape[0], 0), dtype=np.float32),
            chroma=np.empty((0, 12), dtype=np.float64),
            log_energy=empty_frames.copy(),
            flatness=empty_frames.copy(),
            centroid_hz=empty_frames.copy(),
            aggregated=aggregate_frames(
                np.empty((0, 12)), empty_frames, empty_frames, empty_frames, empty_frames
            ),
            n_samples=int(pcm.shape[0]),
        )

    freqs, times, spectrum = cast(
        "tuple[np.ndarray, np.ndarray, np.ndarray]",
        scipy.signal.stft(  # pyright: ignore[reportUnknownMemberType]
            pcm,
            fs=SAMPLE_RATE,
            window="hann",
            nperseg=NPERSEG,
            noverlap=NOVERLAP,
            boundary=None,  # pyright: ignore[reportArgumentType]  # stub too narrow
            padded=False,
        ),
    )
    magnitude = np.abs(spectrum)
    power = magnitude * magnitude
    chroma = _chroma(magnitude, freqs)
    log_energy = np.log(np.sum(power, axis=0, dtype=np.float64) + _EPS)
    flatness = _flatness(power, freqs)
    centroid_hz = _centroid(magnitude, freqs)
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
        n_samples=int(pcm.shape[0]),
    )


def frame_spectral_peaks(
    magnitude_frame: np.ndarray,
    freqs: np.ndarray,
    *,
    top_n: int = 5,
    fmin_hz: float = 100.0,
    fmax_hz: float = 2000.0,
) -> tuple[SpectralPeak, ...]:
    """Strongest local magnitude peaks of one frame, magnitude-descending.

    Frequencies are parabolic-interpolated on log-magnitude, as A3's
    tuning estimate needs sub-bin peak locations. A3 detail (which
    frames/peaks qualify) stays in A3; this only supplies the peaks.
    """
    if magnitude_frame.ndim != 1 or magnitude_frame.shape[0] != freqs.shape[0]:
        raise ValueError("magnitude_frame and freqs must be matching 1-D arrays")
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}")
    if not fmin_hz < fmax_hz:
        raise ValueError(f"need fmin_hz < fmax_hz, got {fmin_hz} !< {fmax_hz}")
    mag = magnitude_frame.astype(np.float64, copy=False)
    if mag.shape[0] < 3:
        return ()
    is_peak = np.zeros(mag.shape[0], dtype=bool)
    is_peak[1:-1] = (mag[1:-1] >= mag[:-2]) & (mag[1:-1] >= mag[2:])
    in_band = (freqs >= fmin_hz) & (freqs <= fmax_hz)
    candidates = np.flatnonzero(is_peak & in_band & (mag > 0.0))
    if candidates.size == 0:
        return ()
    order = candidates[np.argsort(-mag[candidates], kind="stable")][:top_n]
    peaks: list[SpectralPeak] = []
    for index in order:
        i = int(index)
        alpha, beta, gamma = (
            np.log(mag[i - 1] + _EPS),
            np.log(mag[i] + _EPS),
            np.log(mag[i + 1] + _EPS),
        )
        denom = alpha - 2.0 * beta + gamma
        delta = 0.5 * (alpha - gamma) / denom if denom != 0.0 else 0.0
        delta = float(np.clip(delta, -1.0, 1.0))
        spacing = 0.5 * (freqs[i + 1] - freqs[i - 1])
        peaks.append(
            SpectralPeak(
                freq_hz=float(freqs[i] + delta * spacing),
                magnitude=float(mag[i]),
                bin_index=i,
            )
        )
    return tuple(peaks)


def spectral_peaks(
    analysis: CoarseAnalysis,
    frame_index: int,
    *,
    top_n: int = 5,
    fmin_hz: float = 100.0,
    fmax_hz: float = 2000.0,
) -> tuple[SpectralPeak, ...]:
    """Strongest peaks of STFT frame ``frame_index`` (A3 entry point)."""
    n_frames = int(analysis.magnitude.shape[1])
    if not -n_frames <= frame_index < n_frames:
        raise IndexError(f"frame_index {frame_index} out of range for {n_frames} frames")
    return frame_spectral_peaks(
        analysis.magnitude[:, frame_index],
        analysis.freqs,
        top_n=top_n,
        fmin_hz=fmin_hz,
        fmax_hz=fmax_hz,
    )


def mean_centroid_hz(centroid_hz: np.ndarray, start: int, end: int) -> float:
    """Mean centroid over ``centroid_hz[start:end]`` (A2 candidate windows)."""
    if not 0 <= start < end <= centroid_hz.shape[0]:
        raise ValueError(f"need 0 <= start < end <= {centroid_hz.shape[0]}, got [{start}, {end})")
    return float(np.mean(centroid_hz[start:end], dtype=np.float64))


# ---------------------------------------------------------------------------
# A3 (issue #17): whole-track tonic + tuning. Appended section; the A1
# coarse pass above is untouched and its chroma stays UNMAPPED here --
# estimating tuning is A3's job, applying it remains A5's.
# ---------------------------------------------------------------------------

__all__ += [
    "KS_MAJOR_PROFILE",
    "KS_MINOR_PROFILE",
    "TUNING_FMAX_HZ",
    "TUNING_FMIN_HZ",
    "TUNING_MAX_FLATNESS",
    "TUNING_MIN_REL_MAGNITUDE",
    "TUNING_TOP_N",
    "KeyCandidate",
    "TonicEstimate",
    "WholeTrackKeyAnalysis",
    "analyze_tonic_tuning",
    "correlate_key_templates",
    "estimate_tonic",
    "estimate_tuning_cents",
    "key_disagreement",
    "ks_template",
    "pc_histogram",
]

# Krumhansl-Kessler key profiles (DESIGN appendix "KS templates (A3)",
# frozen published values; index = pitch class relative to tonic).
KS_MAJOR_PROFILE: tuple[float, ...] = (
    6.35,
    2.23,
    3.48,
    2.33,
    4.38,
    4.09,
    2.52,
    5.19,
    2.39,
    3.66,
    2.29,
    2.88,
)
KS_MINOR_PROFILE: tuple[float, ...] = (
    6.33,
    2.68,
    3.52,
    5.38,
    2.60,
    3.53,
    2.54,
    4.75,
    3.98,
    2.69,
    3.34,
    3.17,
)

# Tuning estimate (DESIGN appendix A1-A3): median signed cents distance
# to the nearest semitone grid over strong peaks. "Strong" = among the
# top-`TUNING_TOP_N` peaks of a frame and at least
# `TUNING_MIN_REL_MAGNITUDE` x that frame's strongest peak -- the
# relative floor keeps Hann sidelobe maxima (about -31 dB, i.e. ~0.03x)
# out of a median that pure tones would otherwise dominate with
# off-grid artifacts. Starter values; V2/V6 calibrate.
TUNING_TOP_N = 5
TUNING_FMIN_HZ = 100.0
TUNING_FMAX_HZ = 2000.0
TUNING_MAX_FLATNESS = 0.3
TUNING_MIN_REL_MAGNITUDE = 0.1


@dataclass(frozen=True)
class KeyCandidate:
    """One tonic/mode candidate and its KS correlation in [-1, 1]."""

    tonic_pc: int  # 0..11, C=0
    mode: str  # "major" | "minor"
    correlation: float


@dataclass(frozen=True)
class TonicEstimate:
    """Whole-track tonic estimate from the duration-weighted PC histogram.

    Undefined (silence / empty / flat histogram): ``tonic_pc`` and
    ``mode`` are ``None``, ``top2`` is empty, ``margin`` 0.0, and every
    correlation 0.0 -- defined values, never NaN. ``correlations`` holds
    all 24 template correlations in ``_KEY_TEMPLATES`` order (major
    tonics pc 0-11, then minor tonics pc 0-11) for downstream posterior
    use. ``margin`` is top1 minus top2 correlation.
    """

    tonic_pc: int | None
    mode: str | None
    top2: tuple[KeyCandidate, ...]
    margin: float
    pc_histogram: np.ndarray  # (12,) duration-weighted, unnormalised
    correlations: np.ndarray  # (24,) in template order


@dataclass(frozen=True)
class WholeTrackKeyAnalysis:
    """A3 output bundle: tonic estimate + global tuning offset."""

    tonic: TonicEstimate
    tuning_cents: float | None  # None when no frame/peak qualifies


def ks_template(tonic_pc: int, mode: str) -> np.ndarray:
    """24-vector KS template for ``tonic_pc``/``mode`` (DESIGN rotation rule)."""
    if type(tonic_pc) is not int or not 0 <= tonic_pc <= 11:
        raise ValueError(f"tonic_pc must be an int in 0..11, got {tonic_pc!r}")
    if mode == "major":
        base = np.asarray(KS_MAJOR_PROFILE, dtype=np.float64)
    elif mode == "minor":
        base = np.asarray(KS_MINOR_PROFILE, dtype=np.float64)
    else:
        raise ValueError(f"mode must be 'major' or 'minor', got {mode!r}")
    return np.roll(base, tonic_pc)


_KEY_TEMPLATES: tuple[tuple[int, str, np.ndarray], ...] = tuple(
    (pc, mode, ks_template(pc, mode)) for mode in ("major", "minor") for pc in range(12)
)
_KEY_TEMPLATE_CENTRED: tuple[np.ndarray, ...] = tuple(
    vector - float(np.mean(vector)) for _, _, vector in _KEY_TEMPLATES
)


def correlate_key_templates(histogram: np.ndarray) -> tuple[KeyCandidate, ...]:
    """All 24 KS correlations for a 12-bin PC histogram, best first.

    Pearson correlation per template; a zero-norm or zero-variance
    histogram yields 0.0 for every template (never NaN). Ties keep
    template order (major pc 0-11, then minor pc 0-11).
    """
    hist = np.asarray(histogram, dtype=np.float64)
    if hist.shape != (12,):
        raise ValueError(f"histogram must have shape (12,), got {hist.shape}")
    if not np.all(np.isfinite(hist)):
        raise ValueError("histogram contains non-finite values")
    correlations = _template_correlations(hist)
    order = np.argsort(-correlations, kind="stable")
    return tuple(
        KeyCandidate(
            tonic_pc=_KEY_TEMPLATES[int(index)][0],
            mode=_KEY_TEMPLATES[int(index)][1],
            correlation=float(correlations[int(index)]),
        )
        for index in order
    )


def _template_correlations(hist: np.ndarray) -> np.ndarray:
    """24 Pearson correlations in template order; zeros if hist is flat."""
    centred = hist - float(np.mean(hist))
    hist_norm = float(np.sqrt(np.dot(centred, centred)))
    correlations = np.zeros(24, dtype=np.float64)
    if hist_norm == 0.0:
        return correlations
    for index, template in enumerate(_KEY_TEMPLATE_CENTRED):
        denom = hist_norm * float(np.sqrt(np.dot(template, template)))
        correlations[index] = float(np.dot(centred, template) / denom)
    return np.clip(correlations, -1.0, 1.0)


def pc_histogram(analysis: CoarseAnalysis) -> np.ndarray:
    """Duration-weighted whole-track PC histogram from aggregated chroma.

    Each aggregated window contributes its (mean) chroma row times the
    window duration; silent windows contribute a zero row. Computed on
    the UNMAPPED A1 chroma -- tuning correction is applied downstream
    (A5), never here.
    """
    aggregated = analysis.aggregated
    if aggregated.chroma.shape[0] == 0:
        return np.zeros(12, dtype=np.float64)
    return np.sum(aggregated.chroma, axis=0, dtype=np.float64) * float(aggregated.window_s)


def estimate_tonic(analysis: CoarseAnalysis) -> TonicEstimate:
    """Whole-track tonic/mode via KS correlation of the PC histogram."""
    histogram = pc_histogram(analysis)
    centred = histogram - float(np.mean(histogram))
    if float(np.dot(centred, centred)) == 0.0:
        return TonicEstimate(
            tonic_pc=None,
            mode=None,
            top2=(),
            margin=0.0,
            pc_histogram=histogram,
            correlations=np.zeros(24, dtype=np.float64),
        )
    correlations = _template_correlations(histogram)
    order = np.argsort(-correlations, kind="stable")
    top2 = tuple(
        KeyCandidate(
            tonic_pc=_KEY_TEMPLATES[int(index)][0],
            mode=_KEY_TEMPLATES[int(index)][1],
            correlation=float(correlations[int(index)]),
        )
        for index in order[:2]
    )
    return TonicEstimate(
        tonic_pc=top2[0].tonic_pc,
        mode=top2[0].mode,
        top2=top2,
        margin=float(top2[0].correlation - top2[1].correlation),
        pc_histogram=histogram,
        correlations=correlations,
    )


def estimate_tuning_cents(
    analysis: CoarseAnalysis,
    *,
    top_n: int = TUNING_TOP_N,
    fmin_hz: float = TUNING_FMIN_HZ,
    fmax_hz: float = TUNING_FMAX_HZ,
    max_flatness: float = TUNING_MAX_FLATNESS,
    min_rel_magnitude: float = TUNING_MIN_REL_MAGNITUDE,
) -> float | None:
    """Median signed cents offset of strong peaks from the semitone grid.

    Per frame with ``flatness < max_flatness``: the top-``top_n`` peaks
    in ``[fmin_hz, fmax_hz]`` whose magnitude is at least
    ``min_rel_magnitude`` x the frame's strongest peak. Each peak's
    signed distance to its nearest semitone, in cents. ``None`` when
    no peak qualifies (silence / empty input).
    """
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}")
    if not fmin_hz < fmax_hz:
        raise ValueError(f"need fmin_hz < fmax_hz, got {fmin_hz} !< {fmax_hz}")
    if not 0.0 < min_rel_magnitude <= 1.0:
        raise ValueError(f"min_rel_magnitude must be in (0, 1], got {min_rel_magnitude}")
    cents: list[float] = []
    for frame_index in range(int(analysis.magnitude.shape[1])):
        if float(analysis.flatness[frame_index]) >= max_flatness:
            continue
        peaks = frame_spectral_peaks(
            analysis.magnitude[:, frame_index],
            analysis.freqs,
            top_n=top_n,
            fmin_hz=fmin_hz,
            fmax_hz=fmax_hz,
        )
        if not peaks:
            continue
        floor = min_rel_magnitude * peaks[0].magnitude
        for peak in peaks:
            if peak.magnitude < floor or peak.freq_hz <= 0.0:
                continue
            midi_float = 69.0 + 12.0 * math.log2(peak.freq_hz / 440.0)
            cents.append(float((midi_float - round(midi_float)) * 100.0))
    if not cents:
        return None
    return float(np.median(np.asarray(cents, dtype=np.float64)))


def analyze_tonic_tuning(analysis: CoarseAnalysis) -> WholeTrackKeyAnalysis:
    """A3 bundle: whole-track tonic estimate + global tuning offset."""
    return WholeTrackKeyAnalysis(
        tonic=estimate_tonic(analysis),
        tuning_cents=estimate_tuning_cents(analysis),
    )


def key_disagreement(first: TonicEstimate, second: TonicEstimate) -> bool:
    """True when both estimates are defined and differ in tonic PC or mode.

    Flag only: segment-local stats overriding the whole-track tonic
    need strong evidence, and that policy (thresholds included) is
    owned by A5 -- this helper merely records that they disagree.
    """
    if first.tonic_pc is None or second.tonic_pc is None:
        return False
    return first.tonic_pc != second.tonic_pc or first.mode != second.mode


# A2 segment candidates (issue #16) — appended section; the A1 code above is
# untouched so parallel A3/A4 sections can land in this file independently.
#
# Semantics (starter constants, DESIGN appendix A2/A2b; calibration V2/V6):
# cosine self-similarity over aggregated chroma (zero rows score 0 against
# everything); diagonal runs are maximal lag diagonals whose every step is
# >= RECURRENCE_THRESHOLD, lag 2-32 s, run length >= 8 s. Frame counts are
# derived from ``window_s`` so second-based meanings survive a grown
# aggregation window (at the default 0.5 s these are exactly lag 4-64
# frames and min run 16 frames). Every frame covered by a run on either
# side proposes a candidate starting there; its length is the longest
# remaining run context from that frame, capped at 32 s. Score =
# distinct-repeat count x min(duration, 32 s), repeats being run-aligned
# occurrences of the full candidate thinned greedily (ascending) to starts
# >= 16 s apart; no energy/slope terms (dropped, DESIGN C-32). Candidates
# starting in the first 7% or ending in the last 7% are kept, edge=True.
# Ranking is (-score, start_s, start_frame); NMS suppresses starts closer
# than max(candidate lengths)/2 to a kept start (exactly at the radius is
# kept); top-3 survive. Files < 32 s skip the search: exactly one
# whole-file candidate, score = min(duration, 32 s) (repeat count 1 by
# convention). The SSM is n x n over aggregated frames (n <= 2400 by the
# A1 aggregation cap, so the matrix stays <= 2400^2).
# ---------------------------------------------------------------------------

from typing import TYPE_CHECKING  # noqa: E402

if TYPE_CHECKING:  # noqa: E402
    from musso.sidecar import Sidecar  # noqa: E402

RECURRENCE_THRESHOLD = 0.80
RECURRENCE_LAG_MIN_S = 2.0
RECURRENCE_LAG_MAX_S = 32.0
MIN_RUN_S = 8.0
MAX_CANDIDATE_S = 32.0
REPEAT_MIN_SEPARATION_S = 16.0
EDGE_FRACTION = 0.07
WHOLE_FILE_MAX_S = 32.0
MAX_SEGMENT_CANDIDATES = 3


@dataclass(frozen=True)
class SegmentCandidate:
    """One A2 segment candidate (sidecar ``segments[]`` fields plus frames)."""

    start_s: float
    end_s: float
    edge: bool
    score: float
    centroid_hz: float
    start_frame: int
    end_frame: int

    @property
    def duration_s(self) -> float:
        """Candidate span in seconds (``end_s - start_s``)."""
        return self.end_s - self.start_s


def _ceil_frame_count(seconds: float, window_s: float) -> int:
    return max(1, math.ceil(seconds / window_s - 1e-9))


def _floor_frame_count(seconds: float, window_s: float) -> int:
    return max(1, math.floor(seconds / window_s + 1e-9))


def _is_edge_candidate(start_s: float, end_s: float, duration_s: float) -> bool:
    return start_s < EDGE_FRACTION * duration_s or end_s > (1.0 - EDGE_FRACTION) * duration_s


def _diagonal_runs(ssm: np.ndarray, lag: int, min_run_frames: int) -> list[tuple[int, int]]:
    """Maximal ``(start, length)`` runs of ``ssm[i, i+lag] >= threshold``."""
    n_frames = int(ssm.shape[0])
    if lag >= n_frames or n_frames - lag < min_run_frames:
        return []
    above = np.diagonal(ssm, offset=lag) >= RECURRENCE_THRESHOLD
    padded = np.concatenate(([False], above, [False])).astype(np.int8)
    changes = np.flatnonzero(np.diff(padded))
    runs: list[tuple[int, int]] = []
    for index in range(0, changes.shape[0] - 1, 2):
        start = int(changes[index])
        length = int(changes[index + 1]) - start
        if length >= min_run_frames:
            runs.append((start, length))
    return runs


def _rank_candidates(
    candidates: tuple[SegmentCandidate, ...],
) -> tuple[SegmentCandidate, ...]:
    """Deterministic rank order: score desc, then earlier start/frame."""
    return tuple(sorted(candidates, key=lambda c: (-c.score, c.start_s, c.start_frame)))


def segment_candidates_from_chroma(
    chroma: np.ndarray,
    centroid_hz: np.ndarray,
    *,
    window_s: float,
    duration_s: float,
    times: np.ndarray | None = None,
) -> tuple[SegmentCandidate, ...]:
    """Top-3 A2 segment candidates from aggregated chroma (pure arrays in).

    ``chroma`` is ``(n_frames, 12)`` aggregated chroma (A1 output, means of
    per-frame L2 chroma); ``centroid_hz`` the matching aggregated centroid.
    ``times`` holds aggregated window centres when available (A1 grid:
    window ``i`` covers ``[i*window_s, (i+1)*window_s)``); otherwise the
    grid is derived from ``window_s``. All second-based thresholds are
    converted through ``window_s``, never a hardcoded 0.5 s. Returns fewer
    than three candidates when fewer survive (none when no diagonal run
    qualifies on a >= 32 s file, or when there are no frames at all).
    """
    chroma_arr = np.asarray(chroma, dtype=np.float64)
    centroid_arr = np.asarray(centroid_hz, dtype=np.float64)
    if not math.isfinite(window_s) or window_s <= 0.0:
        raise ValueError(f"window_s must be positive and finite, got {window_s}")
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError(f"duration_s must be positive and finite, got {duration_s}")
    if chroma_arr.ndim != 2 or chroma_arr.shape[1] != 12:
        raise ValueError(f"chroma must have shape (n_frames, 12), got {chroma_arr.shape}")
    n_frames = int(chroma_arr.shape[0])
    if centroid_arr.ndim != 1 or centroid_arr.shape[0] != n_frames:
        raise ValueError(f"centroid_hz must have shape ({n_frames},), got {centroid_arr.shape}")
    if times is not None:
        times_arr = np.asarray(times, dtype=np.float64)
        if times_arr.ndim != 1 or times_arr.shape[0] != n_frames:
            raise ValueError(f"times must have shape ({n_frames},), got {times_arr.shape}")
    else:
        times_arr = (np.arange(n_frames, dtype=np.float64) + 0.5) * window_s
    if n_frames == 0:
        return ()

    if duration_s < WHOLE_FILE_MAX_S:
        candidate = SegmentCandidate(
            start_s=0.0,
            end_s=float(duration_s),
            edge=_is_edge_candidate(0.0, float(duration_s), float(duration_s)),
            score=float(min(duration_s, MAX_CANDIDATE_S)),
            centroid_hz=float(np.mean(centroid_arr, dtype=np.float64)),
            start_frame=0,
            end_frame=n_frames,
        )
        return (candidate,)

    norms = np.linalg.norm(chroma_arr, axis=1, keepdims=True)
    unit = np.divide(chroma_arr, norms, out=np.zeros_like(chroma_arr), where=norms > 0.0)
    ssm = unit @ unit.T

    lag_min_frames = _ceil_frame_count(RECURRENCE_LAG_MIN_S, window_s)
    lag_max_frames = _floor_frame_count(RECURRENCE_LAG_MAX_S, window_s)
    min_run_frames = _ceil_frame_count(MIN_RUN_S, window_s)
    max_candidate_frames = _floor_frame_count(MAX_CANDIDATE_S, window_s)

    # Per start frame: (repeat start frame, longest run context from here).
    supports: dict[int, list[tuple[int, int]]] = {}
    for lag in range(lag_min_frames, lag_max_frames + 1):
        if lag >= n_frames:
            break
        for run_start, run_length in _diagonal_runs(ssm, lag, min_run_frames):
            run_end = run_start + run_length
            for start in range(run_start, run_end):
                remaining = min(run_end - start, max_candidate_frames)
                supports.setdefault(start, []).append((start + lag, remaining))
            for start in range(run_start + lag, run_end + lag):
                remaining = min(run_end + lag - start, max_candidate_frames)
                supports.setdefault(start, []).append((start - lag, remaining))

    proposed: list[SegmentCandidate] = []
    for start_frame in sorted(supports):
        entries = supports[start_frame]
        candidate_len = max(max_len for _, max_len in entries)
        if candidate_len < min_run_frames:
            continue
        end_frame = min(start_frame + candidate_len, n_frames)
        if end_frame - start_frame < min_run_frames:
            continue
        repeat_starts = sorted(
            {
                repeat
                for repeat, max_len in entries
                if max_len >= candidate_len and repeat != start_frame
            }
        )
        distinct = 0
        last_kept: int | None = None
        for repeat in repeat_starts:
            if last_kept is None or (
                (repeat - last_kept) * window_s >= REPEAT_MIN_SEPARATION_S - 1e-9
            ):
                distinct += 1
                last_kept = repeat
        start_s = max(0.0, float(times_arr[start_frame] - window_s / 2.0))
        end_s = min(float(duration_s), float(times_arr[end_frame - 1] + window_s / 2.0))
        if end_s <= start_s:
            continue
        duration = end_s - start_s
        proposed.append(
            SegmentCandidate(
                start_s=start_s,
                end_s=end_s,
                edge=_is_edge_candidate(start_s, end_s, float(duration_s)),
                score=float(distinct * min(duration, MAX_CANDIDATE_S)),
                centroid_hz=mean_centroid_hz(centroid_arr, start_frame, end_frame),
                start_frame=start_frame,
                end_frame=end_frame,
            )
        )

    kept: list[SegmentCandidate] = []
    for candidate in _rank_candidates(tuple(proposed)):
        suppressed = any(
            abs(candidate.start_frame - other.start_frame) * window_s
            < max(candidate.duration_s, other.duration_s) / 2.0 - 1e-9
            for other in kept
        )
        if not suppressed:
            kept.append(candidate)
    return tuple(kept[:MAX_SEGMENT_CANDIDATES])


def segment_candidates(analysis: CoarseAnalysis) -> tuple[SegmentCandidate, ...]:
    """Top-3 A2 candidates for one coarse analysis (rank order).

    Duration comes from ``analysis.n_samples / SAMPLE_RATE`` so the
    < 32 s whole-file rule measures real audio seconds, not frame-grid
    span. Empty analyses (no aggregated frames) return ``()``.
    """
    aggregated = analysis.aggregated
    if aggregated.chroma.shape[0] == 0 or analysis.n_samples == 0:
        return ()
    return segment_candidates_from_chroma(
        aggregated.chroma,
        aggregated.centroid_hz,
        window_s=aggregated.window_s,
        duration_s=analysis.n_samples / SAMPLE_RATE,
        times=aggregated.times,
    )


def chosen_segment(
    candidates: tuple[SegmentCandidate, ...],
) -> SegmentCandidate | None:
    """Rank-1 candidate (A2's selection policy), or ``None`` when empty.

    Ranking is applied here so callers need not pass pre-sorted input:
    highest score, then earlier start, then lower frame index.
    """
    ranked = _rank_candidates(candidates)
    return ranked[0] if ranked else None


def store_segment_candidates(
    sidecar: "Sidecar",
    candidates: tuple[SegmentCandidate, ...],
    *,
    presorted: bool = False,
) -> SegmentCandidate | None:
    """Append top-3 candidates to ``sidecar.segments``; set rank-1 chosen.

    Appends ``source="auto"`` records (never overwrites existing, e.g.
    user, records — call on a freshly built sidecar per analysis run) and
    writes ``sidecar.chosen["chosen_segment"]`` as the rank-1 candidate's
    plain fields (removed when there are no candidates). Returns the
    chosen candidate or ``None``. ``presorted=True`` trusts the caller's
    order instead of re-ranking by base score — for the A2b vocal
    rescoring (#157), whose rank order exists only in the combined score.
    """
    ranked = (candidates if presorted else _rank_candidates(candidates))[:MAX_SEGMENT_CANDIDATES]
    for candidate in ranked:
        sidecar.append_segment(
            candidate.start_s,
            candidate.end_s,
            source="auto",
            centroid_hz=candidate.centroid_hz,
            score=candidate.score,
            edge=candidate.edge,
        )
    chosen = ranked[0] if ranked else None
    if chosen is None:
        sidecar.chosen.pop("chosen_segment", None)
    else:
        sidecar.chosen["chosen_segment"] = {
            "start_s": chosen.start_s,
            "end_s": chosen.end_s,
            "edge": chosen.edge,
            "score": chosen.score,
            "centroid_hz": chosen.centroid_hz,
        }
    return chosen


# --- A4: tempo + bar phase (issue #18) -------------------------------------
# Appended after A1; A1 above is unchanged and reused as-is. A4 owns
# tempo_bpm / bar_phase_s / unit_bars ONLY (phrase bounds are T2.3's, loop
# length is R1's). Refinement from transcription note onsets is A4b (#20).

__all__ += [
    "FALLBACK_TEMPO_BPM",
    "LOW_CONFIDENCE_UNIT_BARS",
    "TEMPO_PREFERRED_MAX_BPM",
    "TEMPO_PREFERRED_MIN_BPM",
    "TEMPO_SEARCH_MAX_BPM",
    "TEMPO_SEARCH_MIN_BPM",
    "UNIT_BARS",
    "TempoEstimate",
    "estimate_tempo",
    "estimate_tempo_from_pcm",
    "onset_envelope",
]

TEMPO_SEARCH_MIN_BPM = 60.0
TEMPO_SEARCH_MAX_BPM = 200.0
TEMPO_PREFERRED_MIN_BPM = 70.0
TEMPO_PREFERRED_MAX_BPM = 180.0
FALLBACK_TEMPO_BPM = 100.0
UNIT_BARS = 4
LOW_CONFIDENCE_UNIT_BARS = 8

_FRAME_RATE_HZ = SAMPLE_RATE / HOP_SAMPLES  # STFT frames per second (hop 1024)
# Starter confidence thresholds (DESIGN A4, calibration V2/V6): seed
# autocorrelation below the first -> treat as no periodicity (fallback);
# chosen-tempo autocorrelation below the second -> low confidence.
_NO_PERIODICITY_AUTOCORR = 0.20
_TEMPO_LOW_CONFIDENCE_THRESHOLD = 0.30
# Octave candidates within this relative quality of the best are a tie,
# broken toward 100 bpm (starter, calibration V2/V6).
_TIE_REL_TOLERANCE = 0.05
_REFINE_REL_WINDOW = 0.04
_REFINE_STEP_BPM = 0.1


@dataclass(frozen=True)
class TempoEstimate:
    """A4 tempo/bar-grid estimate for one analysed window (segment-local).

    ``bar_phase_s`` is the offset within the analysed window at which bar
    starts fall (``0 <= bar_phase_s < 4 * 60 / tempo_bpm``): relative to
    ``start_s`` for a time range, to the first STFT frame's window start
    for a frame range, and to the window start (``0``) for a whole-track
    analysis. Add the segment's track-absolute start for absolute phase.
    ``tempo_confidence`` is the autocorr score at the chosen tempo
    (interpolated, clipped to ``[0, 1]``; ``0`` on fallback).
    ``tempo_alternates_bpm`` holds the other octave-family candidates
    considered, best quality first. On the no-periodicity fallback
    (``low_confidence`` set): 100 bpm, ``bar_phase_s`` 0, 4-bar unit,
    no alternates.
    """

    tempo_bpm: float
    bar_phase_s: float
    unit_bars: int
    tempo_confidence: float
    low_confidence: bool
    tempo_alternates_bpm: tuple[float, ...] = ()


def _check_frame_index(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer frame index, got {value!r}")
    return int(cast(int, value))


def _select_window(
    analysis: CoarseAnalysis,
    *,
    start_s: float | None,
    end_s: float | None,
    frame_start: int | None,
    frame_end: int | None,
) -> tuple[int, int, float]:
    """Resolve a time/frame range to STFT frames ``[f0, f1)`` + window start.

    Times are frame-centre times in ``[start_s, end_s)``; the returned
    start is ``start_s`` itself (segment-local phase origin). Frame
    ranges return the first frame's window start (``f0 * hop / sr``).
    Defaults cover the whole analysis. Time and frame forms are mutually
    exclusive.
    """
    times = analysis.times
    n_frames = int(times.shape[0])
    has_time = start_s is not None or end_s is not None
    has_frame = frame_start is not None or frame_end is not None
    if has_time and has_frame:
        raise ValueError("pass either a time range or a frame range, not both")
    if has_time:
        duration_s = analysis.n_samples / SAMPLE_RATE
        start = 0.0 if start_s is None else float(start_s)
        end = duration_s if end_s is None else float(end_s)
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"time range must be finite, got [{start}, {end})")
        if start < 0.0:
            raise ValueError(f"start_s must be >= 0, got {start}")
        if end <= start:
            raise ValueError(f"need start_s < end_s, got [{start}, {end})")
        if end > duration_s + 1e-9:
            raise ValueError(f"end_s {end} beyond duration {duration_s} s")
        f0 = int(np.searchsorted(times, start, side="left"))
        f1 = int(np.searchsorted(times, end, side="left"))
        return f0, f1, start
    if has_frame:
        f0 = 0 if frame_start is None else _check_frame_index(frame_start, "frame_start")
        f1 = n_frames if frame_end is None else _check_frame_index(frame_end, "frame_end")
        if not 0 <= f0 < f1 <= n_frames:
            raise ValueError(f"need 0 <= frame_start < frame_end <= {n_frames}, got [{f0}, {f1})")
        return f0, f1, f0 * HOP_SAMPLES / SAMPLE_RATE
    return 0, n_frames, 0.0


def _onset_for_window(
    analysis: CoarseAnalysis,
    *,
    start_s: float | None,
    end_s: float | None,
    frame_start: int | None,
    frame_end: int | None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """(window start s, onset times s, onset envelope) for a window."""
    if analysis.magnitude.ndim != 2 or analysis.magnitude.shape[1] != analysis.times.shape[0]:
        raise ValueError(
            f"magnitude must have shape (n_freqs, n_frames), got {analysis.magnitude.shape} "
            f"for {analysis.times.shape[0]} times"
        )
    f0, f1, t_start = _select_window(
        analysis, start_s=start_s, end_s=end_s, frame_start=frame_start, frame_end=frame_end
    )
    n_frames = int(analysis.times.shape[0])
    if n_frames < 2 or f1 - max(f0, 1) < 1:
        return t_start, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    # Frozen definition: sum over bins of positive diffs of log-magnitude.
    # Diff index k is attributed to frame k+1 (its centre time); a window
    # starting at frame f0>0 keeps the onset at f0 (diff vs f0-1).
    diffs = np.diff(analysis.log_magnitude, axis=1)
    env_full = np.sum(np.maximum(diffs, 0.0), axis=0)
    first = max(f0, 1)
    return t_start, analysis.times[first:f1].copy(), env_full[first - 1 : f1 - 1]


def onset_envelope(
    analysis: CoarseAnalysis,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    frame_start: int | None = None,
    frame_end: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Onset envelope of a window: ``(times_s, envelope)``.

    Envelope value at a frame is the sum over frequency bins of the
    positive (half-wave-rectified) diff of ``log_magnitude`` into that
    frame (A1 STFT frames, hop 1024). Window selection is as in
    :func:`estimate_tempo`: ``[start_s, end_s)`` by frame-centre time or
    ``[frame_start, frame_end)`` by STFT frame index, not both.
    """
    _, times, env = _onset_for_window(
        analysis, start_s=start_s, end_s=end_s, frame_start=frame_start, frame_end=frame_end
    )
    return times, env


def _fold_profile(
    rel_times: np.ndarray, env: np.ndarray, period_s: float
) -> tuple[np.ndarray, float]:
    """Onset envelope folded at ``period_s`` (circular, 3-bin smoothed).

    Bins are ~1 STFT frame wide (exactly ``period_s / n_bins`` so the
    profile wraps exactly); env mass is linearly splatted to the two
    nearest bins. Returns ``(profile, bin_width_s)``.
    """
    n_bins = max(1, int(round(period_s * _FRAME_RATE_HZ)))
    width = period_s / n_bins
    profile = np.zeros(n_bins, dtype=np.float64)
    if env.size == 0 or float(np.sum(env)) <= 0.0:
        return profile, width
    pos = np.mod(rel_times, period_s) / width
    base = np.floor(pos)
    frac = pos - base
    left = base.astype(np.int64) % n_bins
    np.add.at(profile, left, env * (1.0 - frac))
    np.add.at(profile, (left + 1) % n_bins, env * frac)
    if n_bins >= 3:
        profile = 0.25 * np.roll(profile, 1) + 0.5 * profile + 0.25 * np.roll(profile, -1)
    return profile, width


def _fold_beat_score(rel_times: np.ndarray, env: np.ndarray, bpm: float) -> float:
    """Fraction of onset mass in the strongest beat-period phase bin."""
    total = float(np.sum(env))
    if total <= 0.0:
        return 0.0
    profile, _ = _fold_profile(rel_times, env, 60.0 / bpm)
    return float(np.max(profile)) / total


def _refine_bpm(rel_times: np.ndarray, env: np.ndarray, seed_bpm: float) -> float | None:
    """Sub-frame tempo refinement around ``seed_bpm`` (+/-4 %, 0.1 bpm grid).

    Maximises the folded beat profile score, which (unlike integer-lag
    autocorr at 21.5 fps) resolves periods between frame lags: at the
    true period every beat lands in one phase bin over the whole
    window, off-period candidates smear. Parabolic on the bpm grid.
    """
    lo = max(TEMPO_SEARCH_MIN_BPM, seed_bpm * (1.0 - _REFINE_REL_WINDOW))
    hi = min(TEMPO_SEARCH_MAX_BPM, seed_bpm * (1.0 + _REFINE_REL_WINDOW))
    if hi < lo:
        return None
    grid = np.arange(lo, hi + 1e-9, _REFINE_STEP_BPM)
    if grid.size == 0 or grid[-1] < hi:
        grid = np.append(grid, hi)
    scores = np.array([_fold_beat_score(rel_times, env, float(bpm)) for bpm in grid])
    index = int(np.argmax(scores))
    best = float(grid[index])
    if 0 < index < grid.size - 1:
        left, mid, right = float(scores[index - 1]), float(scores[index]), float(scores[index + 1])
        denom = left - 2.0 * mid + right
        if denom < 0.0:
            step = float(grid[index + 1] - grid[index])
            best += float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0)) * step
    return float(np.clip(best, lo, hi))


def _bar_phase_s(rel_times: np.ndarray, env: np.ndarray, bpm: float) -> float:
    """Bar phase: argmax of the onset envelope folded at the bar period."""
    period_s = 4.0 * 60.0 / bpm
    profile, width = _fold_profile(rel_times, env, period_s)
    index = int(np.argmax(profile))
    delta = 0.0
    if profile.shape[0] >= 3:
        left = float(profile[index - 1])
        mid = float(profile[index])
        right = float(profile[(index + 1) % profile.shape[0]])
        denom = left - 2.0 * mid + right
        if denom < 0.0:
            delta = float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
    return float(((index + 0.5 + delta) * width) % period_s)


def _fallback(confidence: float) -> TempoEstimate:
    return TempoEstimate(
        tempo_bpm=FALLBACK_TEMPO_BPM,
        bar_phase_s=0.0,
        unit_bars=UNIT_BARS,
        tempo_confidence=float(np.clip(confidence, 0.0, 1.0)),
        low_confidence=True,
        tempo_alternates_bpm=(),
    )


@dataclass(frozen=True)
class _TempoCandidate:
    bpm: float
    quality: float
    autocorr: float


def estimate_tempo(
    analysis: CoarseAnalysis,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    frame_start: int | None = None,
    frame_end: int | None = None,
) -> TempoEstimate:
    """Tempo + bar phase for a window of ``analysis`` (A4, issue #18).

    Designed to run on A2's chosen segment: pass the whole-track
    :class:`CoarseAnalysis` (one STFT pass, reused) plus either a time
    range ``[start_s, end_s)`` (s, by frame-centre time) or an STFT
    frame range ``[frame_start, frame_end)``; omit both for the whole
    track. Exactly one form may be given. ``bar_phase_s`` is relative
    to the window start (see :class:`TempoEstimate`).

    Method (DESIGN A4; starters calibration V2/V6): onset envelope =
    sum over bins of positive diffs of ``log_magnitude``; biased
    autocorrelation (FFT, zero-lag normalised) over lags for
    60-200 bpm seeds the tempo. The seed's octave family (x/>/÷ 2,
    x/>/÷ 4 checked) is refined sub-frame by maximising the folded
    beat profile (+/-4 %) — integer lags alone miss ±2 % at high bpm
    (140 bpm = 9.23 frames). Each refined candidate is scored as
    folded-beat-score x max(interpolated autocorr at its lag, 0);
    near-ties (within 5 % of the best quality) prefer the 70-180 bpm
    band, then break toward 100 bpm, then quality, then lower bpm.
    Alternates are the remaining octave candidates, best quality first.

    Confidence is the interpolated autocorr at the chosen tempo.
    Below ``_TEMPO_LOW_CONFIDENCE_THRESHOLD`` the estimate is flagged
    low-confidence and ``unit_bars`` is 8 (else 4). No periodicity
    (silent/flat envelope, too few frames, or seed autocorr below
    ``_NO_PERIODICITY_AUTOCORR``) falls back to a nominal 100 bpm,
    4-bar unit, ``bar_phase_s`` 0, low-confidence flagged.
    """
    t_start, times, env = _onset_for_window(
        analysis, start_s=start_s, end_s=end_s, frame_start=frame_start, frame_end=frame_end
    )
    n = int(env.shape[0])
    lag_min = int(math.ceil(60.0 * _FRAME_RATE_HZ / TEMPO_SEARCH_MAX_BPM))
    lag_max = int(math.floor(60.0 * _FRAME_RATE_HZ / TEMPO_SEARCH_MIN_BPM))
    if n <= lag_max or float(np.sum(env)) <= 0.0:
        return _fallback(0.0)
    centred = env - float(np.mean(env))
    energy = float(np.dot(centred, centred))
    if energy <= 0.0 or not math.isfinite(energy):
        return _fallback(0.0)
    spectrum = np.fft.rfft(centred, n=2 * n)
    autocorr = np.fft.irfft(spectrum * np.conjugate(spectrum))[:n] / energy
    lags = np.arange(lag_min, lag_max + 1)
    seed_lag = int(lags[int(np.argmax(autocorr[lags]))])
    seed_ac = float(autocorr[seed_lag])
    if seed_ac < _NO_PERIODICITY_AUTOCORR:
        return _fallback(seed_ac)
    refined_lag = float(seed_lag)
    if 0 < seed_lag < n - 1:
        left, mid, right = float(autocorr[seed_lag - 1]), seed_ac, float(autocorr[seed_lag + 1])
        denom = left - 2.0 * mid + right
        if denom < 0.0:
            refined_lag += float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
    seed_bpm = 60.0 * _FRAME_RATE_HZ / refined_lag

    rel_times = times - t_start
    candidates: list[_TempoCandidate] = []
    for factor in (0.25, 0.5, 1.0, 2.0, 4.0):
        bpm = _refine_bpm(rel_times, env, seed_bpm * factor)
        if bpm is None:
            continue
        ac = float(np.interp(60.0 * _FRAME_RATE_HZ / bpm, np.arange(n, dtype=np.float64), autocorr))
        quality = _fold_beat_score(rel_times, env, bpm) * max(ac, 0.0)
        candidates.append(_TempoCandidate(bpm=bpm, quality=quality, autocorr=ac))
    # De-duplicate refined candidates landing on (nearly) the same tempo.
    deduped: list[_TempoCandidate] = []
    for cand in sorted(candidates, key=lambda c: -c.quality):
        if all(abs(cand.bpm - kept.bpm) > 0.5 for kept in deduped):
            deduped.append(cand)
    if not deduped:
        return _fallback(seed_ac)
    # Preferred-band preference applies among near-ties only: a strong
    # candidate outside 70-180 (e.g. a true 60 bpm) is not displaced by
    # a weak in-band octave relative (its half-period autocorr ~0).
    best_quality = max(c.quality for c in deduped)
    if best_quality <= 0.0:
        return _fallback(seed_ac)
    ties = [c for c in deduped if c.quality >= best_quality * (1.0 - _TIE_REL_TOLERANCE)]
    preferred = [c for c in ties if TEMPO_PREFERRED_MIN_BPM <= c.bpm <= TEMPO_PREFERRED_MAX_BPM]
    if preferred:
        ties = preferred
    chosen = min(ties, key=lambda c: (abs(c.bpm - 100.0), -c.quality, c.bpm))
    confidence = float(np.clip(chosen.autocorr, 0.0, 1.0))
    low = confidence < _TEMPO_LOW_CONFIDENCE_THRESHOLD
    alternates = tuple(
        c.bpm for c in sorted(deduped, key=lambda c: (-c.quality, c.bpm)) if c is not chosen
    )
    return TempoEstimate(
        tempo_bpm=float(chosen.bpm),
        bar_phase_s=_bar_phase_s(rel_times, env, float(chosen.bpm)),
        unit_bars=LOW_CONFIDENCE_UNIT_BARS if low else UNIT_BARS,
        tempo_confidence=confidence,
        low_confidence=low,
        tempo_alternates_bpm=alternates,
    )


def estimate_tempo_from_pcm(
    pcm: np.ndarray,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> TempoEstimate:
    """Convenience: :func:`estimate_tempo` on a raw PCM slice.

    ``[start_s, end_s)`` slices ``pcm`` first, then runs the single A1
    STFT pass on the slice alone, so ``bar_phase_s`` is relative to
    ``start_s``. Callers already holding a whole-track
    :class:`CoarseAnalysis` should prefer :func:`estimate_tempo` with
    a time/frame range (no second STFT; edge frames differ slightly).
    """
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"sample_rate must be {SAMPLE_RATE}, got {sample_rate}")
    samples = np.asarray(pcm, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError(f"pcm must be 1-D mono, got shape {samples.shape}")
    if samples.size and not np.all(np.isfinite(samples)):
        raise ValueError("pcm contains non-finite samples")
    duration_s = samples.shape[0] / SAMPLE_RATE
    start = 0.0 if start_s is None else float(start_s)
    end = duration_s if end_s is None else float(end_s)
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError(f"time range must be finite, got [{start}, {end})")
    if start < 0.0 or end <= start or end > duration_s + 1e-9:
        raise ValueError(f"need 0 <= start_s < end_s <= {duration_s} s, got [{start}, {end})")
    lo = int(round(start * SAMPLE_RATE))
    hi = int(round(end * SAMPLE_RATE))
    return estimate_tempo(analyze_coarse(samples[lo:hi]))


# --- A4b: tempo refinement from note onsets (issue #20) --------------------
# Appended after A4; A4 code above is untouched and reused as-is (fold /
# refine / phase helpers and confidence thresholds). A4's flux estimate is
# the pre-transcription fallback; once BP notes exist for the chosen
# segment, their onset train is the R08-C1 tempo source. Refinement never
# mutates the flux estimate: it returns a RefinedTempo wrapper carrying
# both estimates and which one won.

if TYPE_CHECKING:  # noqa: E402
    from collections.abc import Iterable  # noqa: E402

    from musso.sidecar import Segment  # noqa: E402
    from musso.transcription import NoteEvent, Transcription  # noqa: E402

__all__ += [
    "RefinedTempo",
    "refine_tempo",
    "store_refined_tempo",
]

# Note-onset train grid: BP annotates at SAMPLE_RATE // 256 fps
# (transcription.ANNOTATIONS_FPS), so binning finer than that only adds
# zero bins. The A4 STFT grid (~21.5 fps) is too coarse for note-train
# autocorr at high bpm (a 126 bpm beat is 10.25 STFT frames and smears).
_NOTE_TRAIN_GRID_HZ = float(SAMPLE_RATE // 256)
# Agreement window (DESIGN A4b): notes tempo within this relative distance
# of the flux tempo keeps the flux estimate (phase included).
_REFINE_AGREE_REL = 0.02


@dataclass(frozen=True)
class RefinedTempo:
    """A4b outcome: the winning estimate plus both candidates.

    ``estimate`` is the final tempo/bar grid (the flux estimate when it
    wins, else the notes estimate built by A4b). ``source`` is ``"flux"``
    or ``"notes"`` -- which estimate won. ``flux_estimate`` is the A4
    estimate passed in, ``notes_estimate`` the estimate derived from
    note onsets (``None`` when there were no usable notes / no
    periodicity). Tempo-estimate fields delegate to ``estimate`` for
    callers that treat the wrapper like a :class:`TempoEstimate`.
    """

    estimate: TempoEstimate
    source: str  # "flux" | "notes"
    flux_estimate: TempoEstimate
    notes_estimate: TempoEstimate | None = None

    @property
    def tempo_bpm(self) -> float:
        return self.estimate.tempo_bpm

    @property
    def bar_phase_s(self) -> float:
        return self.estimate.bar_phase_s

    @property
    def unit_bars(self) -> int:
        return self.estimate.unit_bars

    @property
    def tempo_confidence(self) -> float:
        return self.estimate.tempo_confidence

    @property
    def low_confidence(self) -> bool:
        return self.estimate.low_confidence

    @property
    def tempo_alternates_bpm(self) -> tuple[float, ...]:
        return self.estimate.tempo_alternates_bpm


def _note_onsets(
    notes: "Iterable[NoteEvent] | Transcription",
    duration_s: float | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Segment-local ``(onset times s, weights, duration s)`` from notes.

    Weights are note confidences clipped to ``[0, 1]``. Notes at/after
    ``duration_s`` (when given) are dropped; when ``duration_s`` is
    omitted the span ends at the last onset.
    """
    seq = cast("Iterable[NoteEvent]", getattr(notes, "notes", notes))
    starts: list[float] = []
    weights: list[float] = []
    for note in seq:
        start = float(note.start)
        confidence = float(note.confidence)
        if not (math.isfinite(start) and math.isfinite(confidence)):
            raise ValueError("note start/confidence must be finite")
        if start < 0.0:
            raise ValueError(f"note starts are segment-local (>= 0), got {start}")
        starts.append(start)
        weights.append(min(max(confidence, 0.0), 1.0))
    if duration_s is None:
        duration = max(starts) if starts else 0.0
    else:
        duration = float(duration_s)
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError(f"duration_s must be positive and finite, got {duration_s!r}")
    times = np.asarray(starts, dtype=np.float64)
    env = np.asarray(weights, dtype=np.float64)
    if duration_s is not None and times.size:
        inside = times < duration
        times, env = times[inside], env[inside]
    return times, env, duration


def _notes_tempo_estimate(
    times: np.ndarray, env: np.ndarray, duration_s: float
) -> TempoEstimate | None:
    """Tempo/bar grid from a note-onset train, A4's rules on notes.

    Autocorrelation (biased, zero-lag normalised, FFT) of the onset
    train binned at the BP annotations rate seeds the tempo; the seed's
    octave family (x/>/÷ 2, x/>/÷ 4 checked) is refined sub-frame by
    maximising the folded beat profile (+/-4 %, via A4's
    :func:`_refine_bpm` on the exact onset times), scored and
    tie-broken exactly as A4 (quality = folded score x max(interpolated
    autocorr, 0); near-ties prefer 70-180 bpm, then toward 100 bpm).
    Confidence / low-confidence / unit follow A4's thresholds. Bar
    phase is A4's folded-at-bar-period argmax on the note onsets
    (confidence-weighted), segment-local. ``None`` when the train has
    no usable periodicity (too short, silent, or seed autocorr below
    A4's no-periodicity threshold).
    """
    grid_hz = _NOTE_TRAIN_GRID_HZ
    n = int(math.ceil(duration_s * grid_hz))
    lag_min = int(math.ceil(60.0 * grid_hz / TEMPO_SEARCH_MAX_BPM))
    lag_max = int(math.floor(60.0 * grid_hz / TEMPO_SEARCH_MIN_BPM))
    if n <= lag_max or env.shape[0] == 0 or float(np.sum(env)) <= 0.0:
        return None
    train = np.zeros(n, dtype=np.float64)
    bins = np.round(times * grid_hz).astype(np.int64)
    inside = (bins >= 0) & (bins < n)
    np.add.at(train, bins[inside], env[inside])
    centred = train - float(np.mean(train))
    energy = float(np.dot(centred, centred))
    if energy <= 0.0 or not math.isfinite(energy):
        return None
    spectrum = np.fft.rfft(centred, n=2 * n)
    autocorr = np.fft.irfft(spectrum * np.conjugate(spectrum))[:n] / energy
    lags = np.arange(lag_min, lag_max + 1)
    seed_lag = int(lags[int(np.argmax(autocorr[lags]))])
    seed_ac = float(autocorr[seed_lag])
    if seed_ac < _NO_PERIODICITY_AUTOCORR:
        return None
    refined_lag = float(seed_lag)
    if 0 < seed_lag < n - 1:
        left, mid, right = float(autocorr[seed_lag - 1]), seed_ac, float(autocorr[seed_lag + 1])
        denom = left - 2.0 * mid + right
        if denom < 0.0:
            refined_lag += float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
    seed_bpm = 60.0 * grid_hz / refined_lag

    candidates: list[_TempoCandidate] = []
    for factor in (0.25, 0.5, 1.0, 2.0, 4.0):
        bpm = _refine_bpm(times, env, seed_bpm * factor)
        if bpm is None:
            continue
        ac = float(np.interp(60.0 * grid_hz / bpm, np.arange(n, dtype=np.float64), autocorr))
        quality = _fold_beat_score(times, env, bpm) * max(ac, 0.0)
        candidates.append(_TempoCandidate(bpm=bpm, quality=quality, autocorr=ac))
    deduped: list[_TempoCandidate] = []
    for cand in sorted(candidates, key=lambda c: -c.quality):
        if all(abs(cand.bpm - kept.bpm) > 0.5 for kept in deduped):
            deduped.append(cand)
    if not deduped:
        return None
    best_quality = max(c.quality for c in deduped)
    if best_quality <= 0.0:
        return None
    # Same near-tie preference as A4 (see estimate_tempo).
    ties = [c for c in deduped if c.quality >= best_quality * (1.0 - _TIE_REL_TOLERANCE)]
    preferred = [c for c in ties if TEMPO_PREFERRED_MIN_BPM <= c.bpm <= TEMPO_PREFERRED_MAX_BPM]
    if preferred:
        ties = preferred
    chosen = min(ties, key=lambda c: (abs(c.bpm - 100.0), -c.quality, c.bpm))
    confidence = float(np.clip(chosen.autocorr, 0.0, 1.0))
    low = confidence < _TEMPO_LOW_CONFIDENCE_THRESHOLD
    alternates = tuple(
        c.bpm for c in sorted(deduped, key=lambda c: (-c.quality, c.bpm)) if c is not chosen
    )
    return TempoEstimate(
        tempo_bpm=float(chosen.bpm),
        bar_phase_s=_bar_phase_s(times, env, float(chosen.bpm)),
        unit_bars=LOW_CONFIDENCE_UNIT_BARS if low else UNIT_BARS,
        tempo_confidence=confidence,
        low_confidence=low,
        tempo_alternates_bpm=alternates,
    )


def refine_tempo(
    flux: TempoEstimate,
    notes: "Iterable[NoteEvent] | Transcription",
    *,
    duration_s: float | None = None,
) -> RefinedTempo:
    """Refine an A4 flux tempo with BP note onsets (A4b, issue #20).

    ``flux`` is the A4 estimate for the chosen segment; ``notes`` are
    that segment's segment-local BP notes (a
    :class:`~musso.transcription.Transcription` or an iterable of its
    ``NoteEvent``s). ``duration_s`` is the segment span; it defaults to
    the last onset.

    Rule (DESIGN A4b): derive a notes tempo from the onset train
    (autocorr + A4's octave folding). Notes within 2 % of flux agree --
    the flux estimate (phase included) is kept. Notes that disagree
    replace flux only with stronger periodicity (notes autocorr
    confidence above flux's ``tempo_confidence``); the winner's phase
    is then the note-onset folded bar phase and its unit follows A4's
    confidence rule. No notes / no notes periodicity keeps flux. The
    input estimate is never mutated; both estimates and the winning
    ``source`` (``"flux"`` | ``"notes"``) are returned, and a
    replacement is logged.
    """
    times, env, duration = _note_onsets(notes, duration_s)
    notes_estimate = _notes_tempo_estimate(times, env, duration) if times.size else None
    if notes_estimate is None:
        return RefinedTempo(estimate=flux, source="flux", flux_estimate=flux, notes_estimate=None)
    agree = abs(notes_estimate.tempo_bpm - flux.tempo_bpm) <= _REFINE_AGREE_REL * flux.tempo_bpm
    if agree or notes_estimate.tempo_confidence <= flux.tempo_confidence:
        return RefinedTempo(
            estimate=flux, source="flux", flux_estimate=flux, notes_estimate=notes_estimate
        )
    logger.info(
        "tempo refinement: note onsets %.2f bpm (confidence %.3f) disagree with "
        "flux %.2f bpm (confidence %.3f); using notes",
        notes_estimate.tempo_bpm,
        notes_estimate.tempo_confidence,
        flux.tempo_bpm,
        flux.tempo_confidence,
    )
    return RefinedTempo(
        estimate=notes_estimate,
        source="notes",
        flux_estimate=flux,
        notes_estimate=notes_estimate,
    )


def store_refined_tempo(segment: "Segment", refined: RefinedTempo) -> "Segment":
    """Write a refined tempo onto a sidecar segment record (in place).

    Stores the winning estimate in the A4 segment fields
    (``tempo_bpm`` ... ``tempo_alternates_bpm``) plus A4b provenance:
    ``tempo_source`` (``"flux"`` | ``"notes"``) and both candidate
    tempi, ``flux_tempo_bpm`` / ``notes_tempo_bpm`` (the latter
    ``None`` when no notes estimate existed). Returns the segment.
    """
    estimate = refined.estimate
    segment.tempo_bpm = estimate.tempo_bpm
    segment.bar_phase_s = estimate.bar_phase_s
    segment.unit_bars = estimate.unit_bars
    segment.tempo_confidence = estimate.tempo_confidence
    segment.tempo_alternates_bpm = list(estimate.tempo_alternates_bpm)
    segment.tempo_source = refined.source
    segment.flux_tempo_bpm = refined.flux_estimate.tempo_bpm
    segment.notes_tempo_bpm = (
        refined.notes_estimate.tempo_bpm if refined.notes_estimate is not None else None
    )
    return segment


# --- A5: segment stats from BP posteriorgram (issue #19) -------------------
# Appended after A4; A1-A4 above are unchanged. A5 consumes T2.2's
# Transcription (contour posteriorgram, 3 bins/semitone x 88 semitones
# from MIDI 21 / 27.5 Hz at 86 fps; note list) on ONE chosen segment
# plus A4's bar grid (segment-local) and A3's tuning/tonic. It emits
# half-bar bass-root hints only: R1 (#42) owns merging half-bars into
# bar slots, so no final slots are produced here. Grid indexing: half-
# bar (and bar) intervals are phase-aligned to ``bar_phase_s``; the
# first interval is the one containing t=0 and may start before 0.
# Its start is reconstructable from tempo+phase. Slot weights are the
# PC change-strength at each bar boundary (first slot: 0.0, no prior
# half-bar inside the segment); slot energy is the mean per-frame
# posteriorgram maximum inside the slot. Calibrations are starters
# (DESIGN A5 appendix; V2/V6 own tuning).

if TYPE_CHECKING:  # noqa: E402
    from musso.sidecar import Segment, Sidecar  # noqa: E402
    from musso.transcription import NoteEvent, Transcription  # noqa: E402

__all__ += [
    "BASS_LINE_MIN_BARS",
    "BASS_SALIENCE_REL_THRESHOLD",
    "BASS_TRANSITION_DIATONIC",
    "BASS_TRANSITION_OTHER",
    "BASS_TRANSITION_SAME",
    "CHROMATIC_OVERRIDE_MARGIN",
    "PRESET_ANDALUSIAN_OFFSETS",
    "PRESET_MAJOR_OFFSETS",
    "PRESET_MINOR_OFFSETS",
    "SEGMENT_STATS_BINS_PER_SEMITONE",
    "SEGMENT_STATS_POSTERIORGRAM_BINS",
    "SegmentStats",
    "bass_transition_weight",
    "posteriorgram_pc_histogram",
    "segment_stats",
    "shift_posteriorgram",
    "smooth_bass_roots",
    "store_segment_stats",
]

# Starter calibrations (DESIGN appendix A5/A6; P0.8 owns, V2/V6 calibrate).
BASS_TRANSITION_SAME = 0.6
BASS_TRANSITION_DIATONIC = 0.3
BASS_TRANSITION_OTHER = 0.1
CHROMATIC_OVERRIDE_MARGIN = 0.15
BASS_SALIENCE_REL_THRESHOLD = 0.5
BASS_LINE_MIN_BARS = 0.5

# BP contour-head geometry (mirrors musso.transcription constants,
# wheel-derived; duplicated here so analysis stays import-light).
SEGMENT_STATS_POSTERIORGRAM_BINS = 264
SEGMENT_STATS_BINS_PER_SEMITONE = 3
_BP_BASE_MIDI = 21
_BP_FPS = 86.0
_BP_NOTE_BINS = SEGMENT_STATS_POSTERIORGRAM_BINS // SEGMENT_STATS_BINS_PER_SEMITONE
# Interval max mean salience below this counts as silent (hint None).
_BASS_SILENCE_SALIENCE = 0.05
_VITERBI_EMISSION_EPS = 0.01

# Preset progressions as semitone offsets from the tonic PC, cyclic
# (DESIGN A5): minor [1,6,3,7], major [6,4,1,5], Andalusian
# [1,b7,b6,5] in scale degrees.
PRESET_MINOR_OFFSETS: tuple[int, ...] = (0, 8, 3, 10)
PRESET_MAJOR_OFFSETS: tuple[int, ...] = (9, 5, 0, 7)
PRESET_ANDALUSIAN_OFFSETS: tuple[int, ...] = (0, 10, 8, 7)
_MAJOR_SCALE_OFFSETS: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE_OFFSETS: tuple[int, ...] = (0, 2, 3, 5, 7, 8, 10)
# Semitone index -> pitch class (bin 0 = MIDI 21).
_NOTE_PC = np.asarray([(_BP_BASE_MIDI + i) % 12 for i in range(_BP_NOTE_BINS)])


@dataclass(frozen=True)
class SegmentStats:
    """A5 stats for one segment (segment-local times, seconds).

    ``pc_hist`` is the tuning-shifted posteriorgram PC histogram
    (12,). ``bass_root_hints`` holds one PC (0-11) or ``None``
    (silent) per phase-aligned half-bar interval, first interval
    containing t=0. ``bassline`` holds ``(start_s, duration_s, midi)``
    per selected slot, or ``None`` when no note qualifies.
    ``slot_weights``/``slot_energy`` are per phase-aligned bar slot
    (first slot contains t=0; boundaries reconstructable from the
    A4 grid). ``tonic_pc``/``mode`` are the segment-local KS estimate;
    ``key_disagreement`` flags it against the whole-track A3 tonic
    (flag only — the A3 tonic stays the transition prior).
    """

    pc_hist: np.ndarray
    bass_root_hints: tuple[int | None, ...]
    bassline: tuple[tuple[float, float, int], ...] | None
    slot_weights: tuple[float, ...]
    slot_energy: tuple[float, ...]
    tonic_pc: int | None
    mode: str | None
    key_disagreement: bool
    tuning_cents: float


def _check_posteriorgram(posteriorgram: object) -> np.ndarray:
    pg = np.asarray(posteriorgram, dtype=np.float64)
    if pg.ndim != 2 or pg.shape[1] != SEGMENT_STATS_POSTERIORGRAM_BINS:
        raise ValueError(
            f"posteriorgram must have shape (frames, {SEGMENT_STATS_POSTERIORGRAM_BINS}), "
            f"got {pg.shape}"
        )
    if not np.all(np.isfinite(pg)):
        raise ValueError("posteriorgram contains non-finite values")
    if pg.size and float(np.min(pg)) < 0.0:
        raise ValueError("posteriorgram contains negative values")
    return pg


def shift_posteriorgram(posteriorgram: np.ndarray, tuning_cents: float) -> np.ndarray:
    """Shift posteriorgram bins by ``-tuning_cents`` (linear splat).

    A3's ``tuning_cents`` is how sharp the audio is, so mass moves
    down by ``3 * tuning_cents / 100`` bins (3 bins/semitone). Mass
    splatted outside ``[0, 264)`` is dropped. Zero tuning returns a
    float64 copy.
    """
    pg = _check_posteriorgram(posteriorgram)
    tuning = float(tuning_cents)
    if not math.isfinite(tuning):
        raise ValueError(f"tuning_cents must be finite, got {tuning_cents!r}")
    if tuning == 0.0 or pg.shape[0] == 0:
        return pg.copy()
    shift = -SEGMENT_STATS_BINS_PER_SEMITONE * tuning / 100.0
    out = np.zeros_like(pg)
    positions = np.arange(SEGMENT_STATS_POSTERIORGRAM_BINS, dtype=np.float64) + shift
    lo = np.floor(positions).astype(np.int64)
    frac = positions - lo
    for index in range(SEGMENT_STATS_POSTERIORGRAM_BINS):
        column = pg[:, index]
        if 0 <= lo[index] < SEGMENT_STATS_POSTERIORGRAM_BINS:
            out[:, lo[index]] += column * (1.0 - frac[index])
        if 0 <= lo[index] + 1 < SEGMENT_STATS_POSTERIORGRAM_BINS:
            out[:, lo[index] + 1] += column * frac[index]
    return out


def _fold_to_notes(pg: np.ndarray) -> np.ndarray:
    """(frames, 264) -> (frames, 88) note salience (sum sub-bins)."""
    if pg.shape[0] == 0:
        return np.zeros((0, _BP_NOTE_BINS), dtype=np.float64)
    return pg.reshape(pg.shape[0], _BP_NOTE_BINS, SEGMENT_STATS_BINS_PER_SEMITONE).sum(axis=2)


def _fold_to_pc_frames(pg: np.ndarray) -> np.ndarray:
    """(frames, 264) -> (frames, 12) PC mass per frame."""
    notes = _fold_to_notes(pg)
    if notes.shape[0] == 0:
        return np.zeros((0, 12), dtype=np.float64)
    out = np.zeros((notes.shape[0], 12), dtype=np.float64)
    for pc in range(12):
        out[:, pc] = notes[:, _NOTE_PC == pc].sum(axis=1)
    return out


def posteriorgram_pc_histogram(posteriorgram: np.ndarray, tuning_cents: float = 0.0) -> np.ndarray:
    """Tuning-shifted (12,) PC histogram of a BP posteriorgram."""
    shifted = shift_posteriorgram(posteriorgram, tuning_cents)
    return _fold_to_pc_frames(shifted).sum(axis=0)


def _preset_steps(tonic_pc: int, mode: str) -> tuple[tuple[int, int], ...]:
    if mode == "major":
        sequences = (PRESET_MAJOR_OFFSETS,)
    else:
        sequences = (PRESET_MINOR_OFFSETS, PRESET_ANDALUSIAN_OFFSETS)
    steps: set[tuple[int, int]] = set()
    for sequence in sequences:
        pcs = tuple((tonic_pc + offset) % 12 for offset in sequence)
        for index, pc in enumerate(pcs):
            steps.add((pc, pcs[(index + 1) % len(pcs)]))
    return tuple(sorted(steps))


def bass_transition_weight(
    prev_pc: int,
    next_pc: int,
    *,
    tonic_pc: int | None = None,
    mode: str | None = None,
) -> float:
    """Starter transition weight between consecutive half-bar roots.

    Same root ``0.6``; ``0.3`` when the step follows a preset
    progression (minor/major/Andalusian relative to the tonic) or is
    a diatonic neighbour step in the tonic's scale; else ``0.1``.
    Without a tonic/mode prior only same/other apply. The presets
    bias transitions only — they never force a root (see the
    chromatic override in :func:`smooth_bass_roots`).
    """
    for value, name in ((prev_pc, "prev_pc"), (next_pc, "next_pc")):
        if type(value) is not int or not 0 <= value <= 11:
            raise ValueError(f"{name} must be an int PC in 0..11, got {value!r}")
    if prev_pc == next_pc:
        return BASS_TRANSITION_SAME
    if tonic_pc is not None and mode in ("major", "minor"):
        if (prev_pc, next_pc) in _preset_steps(tonic_pc, mode):
            return BASS_TRANSITION_DIATONIC
        scale = _MAJOR_SCALE_OFFSETS if mode == "major" else _MINOR_SCALE_OFFSETS
        degrees = {offset: index for index, offset in enumerate(scale)}
        prev_off = (prev_pc - tonic_pc) % 12
        next_off = (next_pc - tonic_pc) % 12
        if prev_off in degrees and next_off in degrees:
            if (degrees[next_off] - degrees[prev_off]) % len(scale) in (1, len(scale) - 1):
                return BASS_TRANSITION_DIATONIC
    return BASS_TRANSITION_OTHER


def smooth_bass_roots(
    salience: np.ndarray,
    *,
    tonic_pc: int | None = None,
    mode: str | None = None,
) -> tuple[int | None, ...]:
    """Viterbi-smooth per-step PC bass salience ``(steps, 12)``.

    Emission score is ``log(salience + eps)``; transitions use
    :func:`bass_transition_weight`. Afterwards the chromatic
    override applies per step: when the best-emission PC beats the
    smoothed PC's emission by more than
    ``CHROMATIC_OVERRIDE_MARGIN``, the data PC wins (presets never
    straitjacket strong data). All-zero rows yield ``None``.
    """
    sal = np.asarray(salience, dtype=np.float64)
    if sal.ndim != 2 or sal.shape[1] != 12:
        raise ValueError(f"salience must have shape (steps, 12), got {sal.shape}")
    if not np.all(np.isfinite(sal)):
        raise ValueError("salience contains non-finite values")
    if sal.size and float(np.min(sal)) < 0.0:
        raise ValueError("salience contains negative values")
    if sal.shape[0] == 0:
        return ()
    log_trans = np.log(
        np.array(
            [
                [bass_transition_weight(p, n, tonic_pc=tonic_pc, mode=mode) for n in range(12)]
                for p in range(12)
            ],
            dtype=np.float64,
        )
    )
    log_emit = np.log(sal + _VITERBI_EMISSION_EPS)
    scores = log_emit[0].copy()
    backpointers: list[np.ndarray] = []
    for step in range(1, sal.shape[0]):
        candidates = scores[:, None] + log_trans
        best_prev = np.argmax(candidates, axis=0)
        backpointers.append(best_prev)
        scores = log_emit[step] + candidates[best_prev, np.arange(12)]
    path = [0] * sal.shape[0]
    path[-1] = int(np.argmax(scores))
    for step in range(sal.shape[0] - 1, 0, -1):
        path[step - 1] = int(backpointers[step - 1][path[step]])
    hints: list[int | None] = []
    for step, pc in enumerate(path):
        if float(np.max(sal[step])) <= 0.0:
            hints.append(None)
            continue
        best_pc = int(np.argmax(sal[step]))
        if float(sal[step, best_pc] - sal[step, pc]) > CHROMATIC_OVERRIDE_MARGIN:
            pc = best_pc
        hints.append(pc)
    return tuple(hints)


def _bass_emissions(note_salience: np.ndarray) -> np.ndarray:
    """(12,) bass emissions from one half-bar's mean note salience (88,).

    The lowest salient pitch (mean salience >= ``0.5 x`` interval max)
    anchors the register: each PC's emission is the salience of its
    lowest qualifying note, decayed by ``1 / (1 + semitones above the
    lowest salient pitch)`` (starter) so chord tones above the bass
    do not outvote the bass note. Silent intervals are all-zero.
    """
    emissions = np.zeros(12, dtype=np.float64)
    peak = float(np.max(note_salience)) if note_salience.size else 0.0
    if peak < _BASS_SILENCE_SALIENCE:
        return emissions
    threshold = BASS_SALIENCE_REL_THRESHOLD * peak
    qualifying = np.flatnonzero(note_salience >= threshold)
    lowest = int(qualifying[0])
    for pc in range(12):
        candidates = [int(i) for i in qualifying if _NOTE_PC[i] == pc]
        if not candidates:
            continue
        first = candidates[0]
        emissions[pc] = float(note_salience[first]) / (1.0 + (first - lowest))
    return emissions


def _segment_tonic_estimate(histogram: np.ndarray) -> TonicEstimate:
    centred = histogram - float(np.mean(histogram))
    if float(np.dot(centred, centred)) == 0.0:
        return TonicEstimate(
            tonic_pc=None,
            mode=None,
            top2=(),
            margin=0.0,
            pc_histogram=histogram,
            correlations=np.zeros(24, dtype=np.float64),
        )
    correlations = _template_correlations(histogram)
    order = np.argsort(-correlations, kind="stable")
    top2 = tuple(
        KeyCandidate(
            tonic_pc=_KEY_TEMPLATES[int(index)][0],
            mode=_KEY_TEMPLATES[int(index)][1],
            correlation=float(correlations[int(index)]),
        )
        for index in order[:2]
    )
    return TonicEstimate(
        tonic_pc=top2[0].tonic_pc,
        mode=top2[0].mode,
        top2=top2,
        margin=float(top2[0].correlation - top2[1].correlation),
        pc_histogram=histogram,
        correlations=correlations,
    )


def _grid_starts(first_start: float, step_s: float, duration_s: float) -> list[float]:
    starts: list[float] = []
    start = first_start
    while start < duration_s:
        starts.append(float(start))
        start += step_s
    return starts


def _extract_bassline(
    notes: tuple["NoteEvent", ...], bar_starts: list[float], bar_s: float
) -> tuple[tuple[float, float, int], ...] | None:
    events: list[tuple[float, float, int, float]] = []
    for note in notes:
        start = float(note.start)
        duration = float(note.duration)
        if math.isfinite(start) and math.isfinite(duration) and duration > 0.0:
            events.append((start, duration, int(note.midi), float(note.confidence)))
    min_duration = BASS_LINE_MIN_BARS * bar_s
    selected: list[tuple[float, float, int]] = []
    seen: set[tuple[float, float, int]] = set()
    for bar_start in bar_starts:
        bar_end = bar_start + bar_s
        candidates = [
            event
            for event in events
            if event[1] >= min_duration
            and min(event[0] + event[1], bar_end) - max(event[0], bar_start) >= min_duration
        ]
        if not candidates:
            continue
        candidates.sort(key=lambda e: (e[2], -e[3], e[0]))
        chosen = (candidates[0][0], candidates[0][1], candidates[0][2])
        if chosen not in seen:
            seen.add(chosen)
            selected.append(chosen)
    selected.sort(key=lambda item: (item[0], item[2]))
    return tuple(selected) if selected else None


def segment_stats(
    transcription: "Transcription",
    tempo: TempoEstimate,
    *,
    tuning_cents: float | None = None,
    tonic: TonicEstimate | None = None,
    duration_s: float | None = None,
) -> SegmentStats:
    """A5 segment stats from a T2.2 transcription on one segment.

    ``transcription`` and ``tempo`` are segment-local (tempo's
    ``bar_phase_s`` relative to the segment start, as A4 emits for a
    segment window). ``tuning_cents`` (A3) shifts the posteriorgram
    before PC folding; ``None`` means no shift. Bass roots are the
    lowest salient pitch per phase-aligned half-bar, Viterbi-smoothed
    with the A3 whole-track tonic (else the segment-local estimate)
    as transition-prior reference only; a segment-local tonic that
    disagrees with A3 is flagged via ``key_disagreement``, never
    silently substituted. ``duration_s`` defaults to
    ``frames / 86``. Raises ``ValueError`` on bad shapes/grids.
    """
    pg = _check_posteriorgram(transcription.posteriorgram)
    if not math.isfinite(tempo.tempo_bpm) or tempo.tempo_bpm <= 0.0:
        raise ValueError(f"tempo_bpm must be positive, got {tempo.tempo_bpm!r}")
    if not math.isfinite(tempo.bar_phase_s) or tempo.bar_phase_s < 0.0:
        raise ValueError(f"bar_phase_s must be >= 0, got {tempo.bar_phase_s!r}")
    applied_tuning = 0.0 if tuning_cents is None else float(tuning_cents)
    if not math.isfinite(applied_tuning):
        raise ValueError(f"tuning_cents must be finite, got {tuning_cents!r}")
    duration = pg.shape[0] / _BP_FPS if duration_s is None else float(duration_s)
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError(f"duration_s must be >= 0, got {duration_s!r}")

    shifted = shift_posteriorgram(pg, applied_tuning)
    pc_frames = _fold_to_pc_frames(shifted)
    pc_hist = pc_frames.sum(axis=0)
    segment_tonic = _segment_tonic_estimate(pc_hist)
    disagree = tonic is not None and key_disagreement(tonic, segment_tonic)
    prior_pc = tonic.tonic_pc if tonic is not None else segment_tonic.tonic_pc
    prior_mode = tonic.mode if tonic is not None else segment_tonic.mode

    bar_s = 4.0 * 60.0 / tempo.tempo_bpm
    half_s = bar_s / 2.0
    phase = tempo.bar_phase_s
    first_half = phase - math.ceil(phase / half_s) * half_s if phase > 0.0 else 0.0
    first_bar = phase - math.ceil(phase / bar_s) * bar_s if phase > 0.0 else 0.0
    half_starts = _grid_starts(first_half, half_s, duration)
    bar_starts = _grid_starts(first_bar, bar_s, duration)
    frame_times = np.arange(pg.shape[0], dtype=np.float64) / _BP_FPS
    note_frames = _fold_to_notes(shifted)

    emissions = np.zeros((len(half_starts), 12), dtype=np.float64)
    half_pc_hist: list[np.ndarray] = []
    for index, start in enumerate(half_starts):
        mask = (frame_times >= start) & (frame_times < start + half_s)
        if mask.any():
            emissions[index] = _bass_emissions(note_frames[mask].mean(axis=0))
            row = pc_frames[mask].sum(axis=0)
        else:
            row = np.zeros(12, dtype=np.float64)
        total = float(row.sum())
        half_pc_hist.append(row / total if total > 0.0 else row)
    hints = smooth_bass_roots(emissions, tonic_pc=prior_pc, mode=prior_mode)

    changes = [0.0]
    for index in range(1, len(half_pc_hist)):
        changes.append(float(0.5 * np.abs(half_pc_hist[index] - half_pc_hist[index - 1]).sum()))
    half_offset = int(round((first_bar - first_half) / half_s)) if half_starts else 0
    slot_weights: list[float] = []
    slot_energy: list[float] = []
    frame_peak = shifted.max(axis=1) if pg.shape[0] else np.zeros(0, dtype=np.float64)
    for bar_index, start in enumerate(bar_starts):
        half_index = half_offset + 2 * bar_index
        slot_weights.append(changes[half_index] if 0 <= half_index < len(changes) else 0.0)
        mask = (frame_times >= start) & (frame_times < start + bar_s)
        slot_energy.append(float(frame_peak[mask].mean()) if mask.any() else 0.0)

    return SegmentStats(
        pc_hist=pc_hist,
        bass_root_hints=hints,
        bassline=_extract_bassline(transcription.notes, bar_starts, bar_s),
        slot_weights=tuple(slot_weights),
        slot_energy=tuple(slot_energy),
        tonic_pc=segment_tonic.tonic_pc,
        mode=segment_tonic.mode,
        key_disagreement=disagree,
        tuning_cents=applied_tuning,
    )


def store_segment_stats(sidecar: "Sidecar", segment: "Segment", stats: SegmentStats) -> None:
    """Write ``stats`` onto an existing sidecar segment record (in place).

    Fields land on the segment (segment-local, like A4's tempo
    fields); callers keep the segment record A2 appended. Raises
    ``ValueError`` if ``segment`` is not in ``sidecar.segments``.
    """
    if not any(record is segment for record in sidecar.segments):
        raise ValueError("segment is not a record of this sidecar")
    segment.pc_hist = [float(value) for value in stats.pc_hist]
    segment.bass_root_hints = list(stats.bass_root_hints)
    segment.bassline = (
        [[float(start), float(dur), int(midi)] for start, dur, midi in stats.bassline]
        if stats.bassline is not None
        else None
    )
    segment.slot_weights = [float(value) for value in stats.slot_weights]
    segment.slot_energy = [float(value) for value in stats.slot_energy]


# --- A6: 2-D confidence grid (issue #22) ------------------------------------
# Appended after A5; A1-A5 above are unchanged. A6 consumes ONLY raw
# scores already produced upstream -- T2.6 melody confidence + BP
# contour voiced flags, A3 tonic margin, A5 bass-root hints (+ A3/A5
# key disagreement), A2 edge, A3 tuning, A4 tempo confidence -- and
# maps them onto melody_source x harmony_source -> rung. There is NO
# speech gate and no IOI/rate input anywhere below: classifiers see
# scores, not note timings, so a fast syllabic line with clear PCs is
# judged by its melody confidence/contour coverage alone (DESIGN
# C-28). The 9-cell mapping and filename suffixes are FROZEN (DESIGN
# A5/A6 appendix); only thresholds may be re-tuned, by calibration.

if TYPE_CHECKING:  # noqa: E402
    from musso.sidecar import Segment, Sidecar  # noqa: E402

__all__ += [
    "GRID_BASS_AGREEMENT_DETECTED_MIN",
    "GRID_BASS_AGREEMENT_FITTED_MIN",
    "GRID_CONTOUR_VOICED_MIN",
    "GRID_MELODY_TRANSCRIBED_MIN",
    "GRID_RUNGS",
    "GRID_SUFFIXES",
    "GRID_TEMPO_LOW_CONFIDENCE_MAX",
    "GRID_TONIC_DETECTED_MARGIN_MIN",
    "GRID_TONIC_FITTED_MARGIN_MIN",
    "GRID_TUNING_OFFSET_FLAG_CENTS",
    "HARMONY_SOURCES",
    "MELODY_SOURCES",
    "RUNGS",
    "ConfidenceGrid",
    "bass_hint_agreement_from_hints",
    "classify_harmony_source",
    "classify_melody_source",
    "confidence_grid",
    "contour_voiced_fraction",
    "rung_filename_suffix",
    "rung_for",
    "store_confidence_grid",
]

# Starter thresholds (DESIGN A5/A6), frozen as v1 defaults at V6 (#60)
# after V2/V2b measured them unchanged. Every
# grid threshold lives in this block; no other module redefines one.
# Derivations from the raw scores' scales:
# - melody confidence (T2.6) is a [0, 1] product (mean note conf x
#   coverage x dominant share): 0.50 demands e.g. 0.8-mean-conf notes
#   covering ~2/3 of the segment as the dominant line -- clear
#   evidence a note head, not a guess, carries the melody.
# - contour voiced fraction: BP contour frames are uniform-time, so
#   the voiced fraction IS the contour's segment coverage; 0.30
#   (a line present for ~1/3 of frames, rests excluded) is the
#   lowest coverage from which contour notes are derivable at all.
# - tonic margin (A3) is a correlation gap in [0, 2]: 0.15 = a
#   clearly separated KS winner, 0.05 = any weak separation.
# - bass-hint agreement (below) is a [0, 1] within-bar stability
#   share: 0.75 = at least 3/4 of bars have a stable root,
#   0.50 = at least half. Boundaries are inclusive (>= passes),
#   except the tempo flag, which is strict (< passes as low).
GRID_MELODY_TRANSCRIBED_MIN = 0.50
GRID_CONTOUR_VOICED_MIN = 0.30
GRID_TONIC_FITTED_MARGIN_MIN = 0.15
GRID_TONIC_DETECTED_MARGIN_MIN = 0.05
GRID_BASS_AGREEMENT_FITTED_MIN = 0.75
GRID_BASS_AGREEMENT_DETECTED_MIN = 0.50
# |tuning| >= 25 cents puts audio a quarter-tone toward the neighbour
# pitch class, where PC folding gets unreliable -- flag only, the
# rung mapping itself does not consume tuning.
GRID_TUNING_OFFSET_FLAG_CENTS = 25.0
# Same scale point A4 uses for its low-confidence unit (0.30).
GRID_TEMPO_LOW_CONFIDENCE_MAX = _TEMPO_LOW_CONFIDENCE_THRESHOLD

MELODY_SOURCES: tuple[str, ...] = ("transcribed", "contour", "chord-tone")
HARMONY_SOURCES: tuple[str, ...] = ("fitted", "detected", "drone")
RUNGS: tuple[str, ...] = ("L2", "L1", "L0")

# Frozen 9-cell table (DESIGN section 8 / A5-A6 appendix): re-tuning
# thresholds must never remap a cell without a Decision.
GRID_RUNGS: dict[tuple[str, str], str] = {
    ("transcribed", "fitted"): "L2",
    ("transcribed", "detected"): "L2",
    ("transcribed", "drone"): "L1",
    ("contour", "fitted"): "L2",
    ("contour", "detected"): "L2",
    ("contour", "drone"): "L1",
    ("chord-tone", "fitted"): "L1",
    ("chord-tone", "detected"): "L1",
    ("chord-tone", "drone"): "L0",
}
GRID_SUFFIXES: dict[str, str] = {"L2": "", "L1": "-L1", "L0": "-L0"}


@dataclass(frozen=True)
class ConfidenceGrid:
    """A6 result for one segment: sources, rung, raw scores, flags.

    ``melody_confidence`` echoes the T2.6 raw score (already persisted
    by the transcription stage; A6 does not duplicate it in the
    sidecar). ``edge`` snapshots the A2 segment edge flag (persisted
    as ``segments.edge``, owned by A2); ``tuning_offset`` /
    ``low_tempo_confidence`` are A6 flag snapshots taken at grid
    time. ``None`` raw scores mean upstream had not run; they
    classify as absent evidence, never as an error.
    """

    melody_source: str
    harmony_source: str
    rung: str
    melody_confidence: float | None
    contour_voiced_fraction: float | None
    tonic_margin: float | None
    bass_hint_agreement: float | None
    edge: bool
    tuning_offset: bool
    low_tempo_confidence: bool


def _grid_unit_score(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite or None, got {value!r}")
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return result


def _grid_margin(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"tonic_margin must be finite or None, got {value!r}")
    return float(value)


def contour_voiced_fraction(voiced: list[bool] | tuple[bool, ...] | None) -> float | None:
    """Contour coverage: voiced share of BP contour frames, or ``None``.

    ``None``/empty input (T2.6 contour not persisted) yields ``None``.
    Frames are uniform-time, so this share is the contour's coverage
    of the segment -- the raw score :func:`classify_melody_source`
    thresholds.
    """
    if not voiced:
        return None
    flags = cast("list[object] | tuple[object, ...]", voiced)  # object view: runtime guard
    for flag in flags:
        if not isinstance(flag, bool):
            raise ValueError(f"contour voiced flags must be bools, got {type(flag).__name__}")
    return sum(1 for flag in voiced if flag) / len(voiced)


def bass_hint_agreement_from_hints(
    hints: tuple[int | None, ...] | list[int | None],
) -> float | None:
    """Within-bar bass-hint agreement in [0, 1], or ``None`` if unusable.

    Hints are per half-bar (A5), paired into bars as (0, 1), (2, 3),
    ...; agreement is the share of complete pairs whose halves are
    both present and equal (a stable bar root R1 can merge). A pair
    touching a silent (``None``) half-bar disagrees. Fewer than one
    complete pair yields ``None``; a trailing unpaired hint is
    ignored by this score.
    """
    for hint in hints:
        if hint is not None and (type(hint) is not int or not 0 <= hint <= 11):
            raise ValueError(f"bass_root_hints must be PCs in 0..11 or None, got {hint!r}")
    pairs = [(hints[i], hints[i + 1]) for i in range(0, len(hints) - 1, 2)]
    if not pairs:
        return None
    agreeing = sum(1 for first, second in pairs if first is not None and first == second)
    return agreeing / len(pairs)


def classify_melody_source(
    melody_confidence: float | None,
    contour_voiced_fraction: float | None,
) -> str:
    """Melody source from raw scores (pure; boundaries inclusive).

    ``"transcribed"`` at/above ``GRID_MELODY_TRANSCRIBED_MIN``;
    else ``"contour"`` at/above ``GRID_CONTOUR_VOICED_MIN`` voiced
    coverage; else ``"chord-tone"`` (no usable line -- downstream
    falls back to chord tones). ``None`` scores count as absent
    evidence (0.0), never an error.
    """
    melody = _grid_unit_score(melody_confidence, "melody_confidence")
    contour = _grid_unit_score(contour_voiced_fraction, "contour_voiced_fraction")
    if melody is not None and melody >= GRID_MELODY_TRANSCRIBED_MIN:
        return "transcribed"
    if contour is not None and contour >= GRID_CONTOUR_VOICED_MIN:
        return "contour"
    return "chord-tone"


def classify_harmony_source(
    *,
    tonic_margin: float | None = None,
    bass_hint_agreement: float | None = None,
    key_disagreement: bool = False,
) -> str:
    """Harmony source from raw scores (pure; boundaries inclusive).

    ``"fitted"`` requires BOTH evidences at fitted level (tonic
    margin and bass-hint agreement) and no A3-vs-A5 key disagreement
    -- a fitted progression claim needs a separated tonic AND stable
    detected roots agreeing with it. ``"detected"`` needs EITHER
    evidence at detected level (roots/tonic found, fit unproven).
    Otherwise ``"drone"``. ``None`` scores count as absent evidence.
    """
    margin = _grid_margin(tonic_margin)
    agreement = _grid_unit_score(bass_hint_agreement, "bass_hint_agreement")
    if (
        not key_disagreement
        and margin is not None
        and margin >= GRID_TONIC_FITTED_MARGIN_MIN
        and agreement is not None
        and agreement >= GRID_BASS_AGREEMENT_FITTED_MIN
    ):
        return "fitted"
    if (margin is not None and margin >= GRID_TONIC_DETECTED_MARGIN_MIN) or (
        agreement is not None and agreement >= GRID_BASS_AGREEMENT_DETECTED_MIN
    ):
        return "detected"
    return "drone"


def rung_for(melody_source: str, harmony_source: str) -> str:
    """Frozen 9-cell rung for a source pair; ``ValueError`` off-vocabulary."""
    if melody_source not in MELODY_SOURCES:
        raise ValueError(f"melody_source must be one of {MELODY_SOURCES}, got {melody_source!r}")
    if harmony_source not in HARMONY_SOURCES:
        raise ValueError(f"harmony_source must be one of {HARMONY_SOURCES}, got {harmony_source!r}")
    return GRID_RUNGS[(melody_source, harmony_source)]


def rung_filename_suffix(rung: str) -> str:
    """Filename suffix for a rung: L2 ``""``, L1 ``"-L1"``, L0 ``"-L0"``."""
    if rung not in GRID_SUFFIXES:
        raise ValueError(f"rung must be one of {RUNGS}, got {rung!r}")
    return GRID_SUFFIXES[rung]


def confidence_grid(
    *,
    melody_confidence: float | None = None,
    contour_voiced_fraction: float | None = None,
    tonic_margin: float | None = None,
    bass_hint_agreement: float | None = None,
    key_disagreement: bool = False,
    edge: bool = False,
    tuning_cents: float | None = None,
    tempo_confidence: float | None = None,
) -> ConfidenceGrid:
    """Run both classifiers + the frozen table; snapshot the flags.

    Flags are snapshots, not rung inputs: ``tuning_offset`` when
    ``|tuning_cents| >= GRID_TUNING_OFFSET_FLAG_CENTS`` (``False``
    when tuning is unknown), ``low_tempo_confidence`` when
    ``tempo_confidence < GRID_TEMPO_LOW_CONFIDENCE_MAX`` (strict;
    ``False`` when unknown). ``edge`` echoes the A2 segment flag.
    """
    melody = _grid_unit_score(melody_confidence, "melody_confidence")
    contour = _grid_unit_score(contour_voiced_fraction, "contour_voiced_fraction")
    margin = _grid_margin(tonic_margin)
    agreement = _grid_unit_score(bass_hint_agreement, "bass_hint_agreement")
    tempo = _grid_unit_score(tempo_confidence, "tempo_confidence")
    tuning: float | None = None
    if tuning_cents is not None:
        if isinstance(tuning_cents, bool) or not math.isfinite(tuning_cents):
            raise ValueError(f"tuning_cents must be finite or None, got {tuning_cents!r}")
        tuning = float(tuning_cents)
    melody_source = classify_melody_source(melody, contour)
    harmony_source = classify_harmony_source(
        tonic_margin=margin,
        bass_hint_agreement=agreement,
        key_disagreement=key_disagreement,
    )
    return ConfidenceGrid(
        melody_source=melody_source,
        harmony_source=harmony_source,
        rung=rung_for(melody_source, harmony_source),
        melody_confidence=melody,
        contour_voiced_fraction=contour,
        tonic_margin=margin,
        bass_hint_agreement=agreement,
        edge=bool(edge),
        tuning_offset=tuning is not None and abs(tuning) >= GRID_TUNING_OFFSET_FLAG_CENTS,
        low_tempo_confidence=tempo is not None and tempo < GRID_TEMPO_LOW_CONFIDENCE_MAX,
    )


def store_confidence_grid(sidecar: "Sidecar", segment: "Segment", grid: ConfidenceGrid) -> None:
    """Write ``grid`` onto an existing sidecar segment record (in place).

    Writes the A6-owned fields only (sources, rung, raw contour /
    margin / agreement scores, and the tuning/tempo flag snapshots).
    ``segments.melody_confidence`` stays owned by the transcription
    stage and ``segments.edge`` by A2 -- run/store those first; this
    function neither overwrites nor duplicates them. Raises
    ``ValueError`` if ``segment`` is not in ``sidecar.segments``.
    """
    if not any(record is segment for record in sidecar.segments):
        raise ValueError("segment is not a record of this sidecar")
    segment.melody_source = grid.melody_source
    segment.harmony_source = grid.harmony_source
    segment.rung = grid.rung
    segment.contour_voiced_fraction = grid.contour_voiced_fraction
    segment.tonic_margin = grid.tonic_margin
    segment.bass_hint_agreement = grid.bass_hint_agreement
    segment.tuning_offset = grid.tuning_offset
    segment.low_tempo_confidence = grid.low_tempo_confidence


# --- R2b: per-track recall check (issue #44) --------------------------------
# Appended after A6; the A6 grid above is untouched -- the grid cell itself
# never changes here. R2b runs AFTER a track's loop is rendered
# (:func:`musso.synth.render_track`): it compares the schedule's lead
# melody (what was rendered) against the source segment's T2.3 line
# (what was intended) as loop-local pitch-class sequences. This checks
# the render realised the plan, not transcription quality -- that is
# V2's gate. On failure the effective rung LABEL drops one step
# (filename suffix + stderr line); the schedule is never mutated and
# nothing is ever re-rendered with different notes.

if TYPE_CHECKING:  # noqa: E402
    from musso.schedule import SegmentSchedule  # noqa: E402
    from musso.transcription import NoteEvent  # noqa: E402

__all__ += [
    "RECALL_F1_MIN",
    "RECALL_ONSET_TOL_S",
    "RecallResult",
    "pitch_class_f1",
    "recall_check",
]

# DESIGN constants table, "Recall check (R2b)" row (#44): starter
# threshold, calibration owner V2/V6 (same status as the TARGET_I_LUFS
# starter in synth R2).
RECALL_F1_MIN = 0.5  # fail iff pitch-class F1 < 0.5 on present notes
RECALL_ONSET_TOL_S = 0.05  # onset match window +-50 ms, loop-local
_RECALL_DOWNGRADE: dict[str, str] = {"L2": "L1", "L1": "L0", "L0": "L0"}


@dataclass(frozen=True)
class RecallResult:
    """R2b outcome for one rendered track (issue #44).

    ``f1`` is ``None`` when the source line had no notes -- nothing was
    intended, so nothing can be recalled and the check passes by
    definition. ``effective_rung`` is the LABEL rung after the one-step
    downgrade on failure (floored at L0); ``original_rung`` is the A6
    grid rung, unchanged. :meth:`to_dict` is the recordable payload: no
    manifest/sidecar writer exists yet and ``segments.rung`` stays the
    grid rung, so the calling render orchestration records this dict
    (sidecar/manifest) rather than overwriting the grid cell.
    """

    f1: float | None
    passed: bool
    original_rung: str
    effective_rung: str
    expected_notes: int
    rendered_notes: int

    def __post_init__(self) -> None:
        rung_filename_suffix(self.original_rung)
        rung_filename_suffix(self.effective_rung)
        if self.f1 is not None and (not math.isfinite(self.f1) or not 0.0 <= self.f1 <= 1.0):
            raise ValueError(f"recall f1 must be in [0, 1] or None, got {self.f1!r}")
        if self.expected_notes < 0 or self.rendered_notes < 0:
            raise ValueError("recall note counts must be >= 0")

    @property
    def downgraded(self) -> bool:
        """True iff the effective rung sits below the grid rung."""
        return self.effective_rung != self.original_rung

    @property
    def filename_suffix(self) -> str:
        """Output filename suffix for the EFFECTIVE rung (L2 ``""``)."""
        return rung_filename_suffix(self.effective_rung)

    @property
    def report_line(self) -> str | None:
        """The stderr line on failure (``None`` on pass/skip)."""
        if self.passed or self.f1 is None:
            return None
        return (
            f"recall low: F1={self.f1:.2f} (min {RECALL_F1_MIN:.2f}) "
            f"rung {self.original_rung}->{self.effective_rung}"
        )

    def to_dict(self) -> dict[str, object]:
        """Manifest/sidecar-ready record of this check."""
        return {
            "recall_f1": self.f1,
            "recall_passed": self.passed,
            "rung_original": self.original_rung,
            "rung_effective": self.effective_rung,
            "filename_suffix": self.filename_suffix,
            "recall_expected_notes": self.expected_notes,
            "recall_rendered_notes": self.rendered_notes,
        }


def _check_note_list(notes: Sequence["NoteEvent"], name: str) -> None:
    for i, note in enumerate(notes):
        start: object = note.start
        if (
            isinstance(start, bool)
            or not isinstance(start, int | float)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not math.isfinite(start)
            or start < 0.0
        ):
            raise ValueError(f"{name}[{i}].start must be finite and >= 0, got {note.start!r}")
        midi: object = note.midi
        if (
            isinstance(midi, bool)
            or not isinstance(midi, int)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not 0 <= midi <= 127
        ):
            raise ValueError(f"{name}[{i}].midi must be an int in [0, 127], got {note.midi!r}")


def _pair_f1(
    expected: list[tuple[float, int]], rendered: list[tuple[float, int]], tol_s: float
) -> float:
    """Greedy pitch-class F1 over ``(start_s, pc)`` pairs (mir_eval-style).

    Ported from the ``tools/note_f1.py`` machinery (canonical successor:
    ``tests/helpers.pitch_class_f1``): greedy by expected onset (sorted),
    a rendered note matches when its onset is within ``tol_s`` and its
    pitch class is equal; each rendered note matches at most once, and
    the nearest onset wins. Both lists empty scores 1.0; exactly one
    empty scores 0.0.
    """
    if not expected and not rendered:
        return 1.0
    if not expected or not rendered:
        return 0.0
    used = [False] * len(rendered)
    matches = 0
    for start_s, pc in sorted(expected):
        best_index: int | None = None
        best_dt = tol_s + 1e-9  # musso-cleanup: epsilon keeps the +-50 ms boundary inclusive
        for index, (pred_start, pred_pc) in enumerate(rendered):
            if used[index] or pred_pc != pc:
                continue
            dt = abs(pred_start - start_s)
            if dt <= tol_s + 1e-9 and (best_index is None or dt < best_dt):
                best_index = index
                best_dt = dt
        if best_index is not None:
            used[best_index] = True
            matches += 1
    precision = matches / len(rendered)
    recall = matches / len(expected)
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def pitch_class_f1(
    expected: Sequence["NoteEvent"],
    rendered: Sequence["NoteEvent"],
    *,
    tol_s: float = RECALL_ONSET_TOL_S,
) -> float:
    """Pitch-class F1 between two note lists (issue #44).

    Pitch class is ``midi % 12`` (register folded); matching is greedy
    by expected onset with no double-counting (see :func:`_pair_f1`).
    Raises ``ValueError`` on a negative/non-finite tolerance or on
    notes with non-finite/negative starts or out-of-range MIDIs.
    """
    if isinstance(tol_s, bool) or not math.isfinite(tol_s) or tol_s < 0.0:
        raise ValueError(f"tol_s must be finite and >= 0, got {tol_s!r}")
    _check_note_list(expected, "expected")
    _check_note_list(rendered, "rendered")
    return _pair_f1(
        [(note.start, note.midi % 12) for note in expected],
        [(note.start, note.midi % 12) for note in rendered],
        float(tol_s),
    )


def _expected_pairs(
    schedule: "SegmentSchedule", source_notes: Sequence["NoteEvent"]
) -> list[tuple[float, int]]:
    """Loop-local expected ``(start_s, pc)`` pairs for the source line.

    The source phrase is tiled identically at every unit start -- the
    same placement rule R1 uses for ``schedule.melody``
    (``schedule._repeat_per_unit``: identical phrase each unit, notes
    starting at/after the loop end dropped; musso-cleanup: the six-line
    rule is mirrored here rather than importing R1's private helper).
    Expected pitch classes are shifted by ``schedule.transpose_st``
    because planning already applied that transpose to the schedule
    notes themselves, so an unshifted comparison would fail every
    cleanly transposed collection schedule.
    """
    shift = schedule.transpose_st
    if schedule.loop_repeats == 1:
        return [(note.start, (note.midi + shift) % 12) for note in source_notes]
    bpm = schedule.tempo.tempo_bpm
    if bpm is None:
        raise ValueError(
            "schedule.tempo.tempo_bpm: required to tile source notes over "
            "the loop when loop_repeats > 1"
        )
    unit_s = schedule.tempo.unit_bars * (4.0 * 60.0 / bpm)
    loop_s = schedule.loop_repeats * unit_s
    pairs: list[tuple[float, int]] = []
    for unit_index in range(schedule.loop_repeats):
        offset = unit_index * unit_s
        for note in source_notes:
            start = offset + note.start
            if start >= loop_s:
                continue
            pairs.append((start, (note.midi + shift) % 12))
    return pairs


def recall_check(
    schedule: "SegmentSchedule",
    source_notes: Sequence["NoteEvent"],
    rung: str,
    *,
    report: TextIO | None = None,
) -> RecallResult:
    """Per-track recall check (R2b, issue #44): rendered plan vs intention.

    Call AFTER the track's loop has been rendered from ``schedule``
    (e.g. ``render_track(schedule)``); this function itself renders
    nothing, mutates nothing and never re-renders with different notes.
    ``source_notes`` is the source segment's T2.3 line
    (``ProcessedLine.notes``), ``rung`` the A6 grid rung. The schedule's
    lead melody (``schedule.melody``, ``None`` counts as no notes) is
    matched against the loop-local expected notes (source tiled per
    unit, transpose-shifted; see :func:`_expected_pairs`) by
    pitch-class F1 at onset ``+-RECALL_ONSET_TOL_S``.

    Failure (F1 < ``RECALL_F1_MIN`` on present source notes) downgrades
    the effective rung one step (L2->L1->L0, floored at L0) for LABELS
    only -- ``result.filename_suffix`` / ``result.report_line`` -- and
    prints the ``recall low: F1=...`` line to ``report`` when given
    (the CLI passes its stderr stream). An empty source line means
    nothing was intended: ``f1`` is ``None``, the check passes and no
    line prints. Raises ``ValueError`` on an off-vocabulary rung, on
    invalid source notes, or when tiling a multi-unit loop whose
    schedule carries no ``tempo_bpm``.
    """
    if rung not in RUNGS:
        raise ValueError(f"rung must be one of {RUNGS}, got {rung!r}")
    _check_note_list(source_notes, "source_notes")
    rendered_notes = schedule.melody or ()
    if not source_notes:
        return RecallResult(
            f1=None,
            passed=True,
            original_rung=rung,
            effective_rung=rung,
            expected_notes=0,
            rendered_notes=len(rendered_notes),
        )
    expected = _expected_pairs(schedule, source_notes)
    f1 = _pair_f1(
        expected,
        [(note.start, note.midi % 12) for note in rendered_notes],
        RECALL_ONSET_TOL_S,
    )
    passed = f1 >= RECALL_F1_MIN
    result = RecallResult(
        f1=f1,
        passed=passed,
        original_rung=rung,
        effective_rung=rung if passed else _RECALL_DOWNGRADE[rung],
        expected_notes=len(expected),
        rendered_notes=len(rendered_notes),
    )
    if not passed and report is not None:
        line = result.report_line
        if line is not None:
            print(line, file=report)
    return result


# --- A2b: vocal self-similarity term (issue #21) ---------------------------
# Appended after A5; A2 scoring above is untouched. A2b is a rescoring
# wrapper (refactor-free composition): run A2, then add a vocal term per
# candidate. It proposes no new spans and re-runs no NMS, so a span A2 did
# not propose cannot be promoted (documented starter limitation; P0.8/V2/V6
# own the weight and any proposal-stage change).
#
# Vocal sequence: an RMVPE F0 track (T2.5 ``rmvpe_contour``: median-filtered
# F0 at 100 fps, 0 Hz = unvoiced) -> chroma-like pitch-class rows on the A2
# aggregation grid. Window ``i`` covers ``[i*window_s, (i+1)*window_s)`` --
# the same grid as ``AggregatedFrames`` -- and its row is the pitch-class
# histogram (nearest MIDI, gated to the A1 MIDI 21-108 band, folded to PC)
# over voiced frames only, normalised to sum 1. Windows with no voiced
# frame are zero rows. ``voiced`` defaults to ``f0 > 0`` (RMVPE decode
# already thresholds salience into 0 Hz); an explicit mask ANDs with it.
#
# Repeated-contour count (precise starter definition, reusing A2's run
# machinery and constants so the vocal term is commensurate with the base
# score): cosine SSM over the vocal rows (zero rows score 0 against
# everything); diagonal runs are maximal lag diagonals with every step
# >= ``RECURRENCE_THRESHOLD``, lag ``RECURRENCE_LAG_MIN_S``-
# ``RECURRENCE_LAG_MAX_S``, run length >= ``MIN_RUN_S`` (frame counts via
# ``window_s``, exactly as A2). A repeat of candidate ``[s, e)`` is a start
# ``r != s`` aligned by such a run whose remaining run context from ``s``
# covers the full candidate length ``e - s`` (forward side) or from
# ``r = s - lag`` (backward side). Distinct repeats are thinned greedily
# ascending to starts >= ``REPEAT_MIN_SEPARATION_S`` apart, as in A2. The
# term added is ``weight x distinct_repeats x min(duration_s,
# MAX_CANDIDATE_S)`` with starter ``weight`` 1.0 (DESIGN A2b; calibration
# owner V2/V6, weight owner P0.8) -- the same units as the A2 base score,
# where a raw count would be negligible beside base scores in the tens.
# A candidate span containing an unvoiced window cannot repeat in full
# (every step must pass), which is the intended chorus signature: sung
# spans repeat, instrumental/unvoiced spans do not. Ranking after rescoring
# is A2's (-score, start_s, start_frame); each result records its breakdown
# (``base_score``, ``vocal_repeats``, ``vocal_term``).

if TYPE_CHECKING:  # noqa: E402
    from musso.transcription import RmvpeContour, RmvpeTranscription  # noqa: E402

__all__ += [
    "VOCAL_TERM_WEIGHT",
    "VocalSegmentCandidate",
    "segment_candidates_with_vocal",
    "segment_candidates_with_vocal_from_pcm",
    "vocal_chroma_from_f0",
    "vocal_repeat_count",
    "vocal_repeat_term",
]

VOCAL_TERM_WEIGHT = 1.0  # starter, DESIGN A2b (P0.8 owns, V2/V6 calibrate)
_VOCAL_FRAME_DT_S = 0.01  # RMVPE hop 160/16000 s; duplicated, import-light (A5 precedent)


@dataclass(frozen=True)
class VocalSegmentCandidate:
    """One A2 candidate plus its A2b vocal breakdown.

    ``candidate`` is the untouched A2 record (its ``score`` is the base
    score); ``score`` here is the rescored total
    ``base_score + vocal_term``.
    """

    candidate: SegmentCandidate
    base_score: float
    vocal_repeats: int  # distinct repeated contours aligned to the span
    vocal_term: float  # weight x vocal_repeats x min(duration_s, 32 s)

    @property
    def score(self) -> float:
        """Rescored total: base A2 score plus the vocal term."""
        return self.base_score + self.vocal_term

    @property
    def start_s(self) -> float:
        return self.candidate.start_s

    @property
    def end_s(self) -> float:
        return self.candidate.end_s

    @property
    def duration_s(self) -> float:
        return self.candidate.duration_s


def _check_vocal_weight(weight: float) -> float:
    value = float(weight)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"weight must be finite and >= 0, got {weight!r}")
    return value


def vocal_chroma_from_f0(
    f0_hz: np.ndarray,
    *,
    voiced: np.ndarray | None = None,
    frame_dt_s: float = _VOCAL_FRAME_DT_S,
    window_s: float = AGGREGATION_WINDOW_S,
    n_windows: int | None = None,
) -> np.ndarray:
    """Pitch-class rows ``(n_windows, 12)`` from an F0 track (0 = unvoiced).

    Frame ``k`` starts at ``k * frame_dt_s`` and lands in window
    ``floor(k * frame_dt_s / window_s)`` -- the A2 aggregation grid, so
    window ``i`` aligns with ``AggregatedFrames`` row ``i``. Only voiced
    frames contribute (``f0 > 0``, ANDed with ``voiced`` when given, and
    gated to MIDI 21-108 as in A1); each non-empty row is normalised to
    sum 1 and empty windows stay zero. ``n_windows`` defaults to the track
    span; a larger value zero-pads, a smaller one truncates (the rescoring
    wrapper passes the analysis row count to force grid alignment).
    """
    track = np.asarray(f0_hz, dtype=np.float64)
    if track.ndim != 1:
        raise ValueError(f"f0_hz must be 1-D, got shape {track.shape}")
    if not np.all(np.isfinite(track)):
        raise ValueError("f0_hz contains non-finite values")
    if track.size and float(np.min(track)) < 0.0:
        raise ValueError("f0_hz must be >= 0 (0 = unvoiced)")
    dt = float(frame_dt_s)
    win = float(window_s)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"frame_dt_s must be positive and finite, got {frame_dt_s!r}")
    if not math.isfinite(win) or win <= 0.0:
        raise ValueError(f"window_s must be positive and finite, got {window_s!r}")
    mask = track > 0.0
    if voiced is not None:
        voice = np.asarray(voiced)
        if voice.shape != track.shape:
            raise ValueError(f"voiced shape {voice.shape} != f0 shape {track.shape}")
        if np.issubdtype(voice.dtype, np.floating) and not np.all(np.isfinite(voice)):
            raise ValueError("voiced contains non-finite values")
        mask &= voice.astype(bool, copy=False)
    if n_windows is None:
        span = int(track.shape[0]) * dt
        rows = int(math.ceil(span / win - 1e-9)) if span > 0.0 else 0
    else:
        if isinstance(n_windows, bool) or int(n_windows) != n_windows or int(n_windows) < 0:
            raise ValueError(f"n_windows must be a non-negative int, got {n_windows!r}")
        rows = int(n_windows)
    counts = np.zeros((rows, 12), dtype=np.float64)
    if rows and np.any(mask):
        midi_float = 69.0 + 12.0 * np.log2(track[mask] / 440.0)
        midi = np.rint(midi_float).astype(np.int64)
        in_band = (midi >= CHROMA_MIDI_LOW) & (midi <= CHROMA_MIDI_HIGH)
        frame_index = np.flatnonzero(mask)[in_band]
        windows = np.floor(frame_index.astype(np.float64) * dt / win).astype(np.int64)
        inside = windows < rows
        np.add.at(counts, (windows[inside], midi[in_band][inside] % 12), 1.0)
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0.0)


def _vocal_ssm(vocal_chroma: np.ndarray) -> np.ndarray:
    """Cosine SSM over vocal rows (zero rows score 0 against everything)."""
    norms = np.linalg.norm(vocal_chroma, axis=1, keepdims=True)
    unit = np.divide(vocal_chroma, norms, out=np.zeros_like(vocal_chroma), where=norms > 0.0)
    return unit @ unit.T


def _vocal_repeats_from_ssm(
    ssm: np.ndarray, start_frame: int, end_frame: int, window_s: float
) -> int:
    """Distinct run-aligned repeats of ``[start_frame, end_frame)``.

    See the section header for the precise definition (A2 constants,
    full-candidate-length run context, >=16 s thinning of repeat starts).
    """
    length = end_frame - start_frame
    min_run_frames = _ceil_frame_count(MIN_RUN_S, window_s)
    if length < min_run_frames:
        return 0
    lag_min = _ceil_frame_count(RECURRENCE_LAG_MIN_S, window_s)
    lag_max = _floor_frame_count(RECURRENCE_LAG_MAX_S, window_s)
    repeats: set[int] = set()
    for lag in range(lag_min, lag_max + 1):
        for run_start, run_length in _diagonal_runs(ssm, lag, min_run_frames):
            run_end = run_start + run_length
            # Forward: candidate start lies in the run with >= length
            # context remaining; its repeat starts one lag later.
            if run_start <= start_frame <= run_end - length:
                repeats.add(start_frame + lag)
            # Backward: candidate is the run's right side (its repeat
            # starts one lag earlier, at >= run_start, with >= length of
            # run context remaining from that repeat start).
            if run_start + lag <= start_frame <= run_end - length + lag:
                repeats.add(start_frame - lag)
    distinct = 0
    last_kept: int | None = None
    for repeat in sorted(repeats):
        if last_kept is None or ((repeat - last_kept) * window_s >= REPEAT_MIN_SEPARATION_S - 1e-9):
            distinct += 1
            last_kept = repeat
    return distinct


def vocal_repeat_count(
    vocal_chroma: np.ndarray,
    start_frame: int,
    end_frame: int,
    *,
    window_s: float = AGGREGATION_WINDOW_S,
) -> int:
    """Distinct repeated contours aligned to a candidate span.

    ``vocal_chroma`` is ``(n_windows, 12)`` on the A2 grid (see
    :func:`vocal_chroma_from_f0`); ``[start_frame, end_frame)`` indexes it.
    Returns 0 when the span is shorter than the A2 minimum run (8 s).
    """
    chroma = np.asarray(vocal_chroma, dtype=np.float64)
    if chroma.ndim != 2 or chroma.shape[1] != 12:
        raise ValueError(f"vocal_chroma must have shape (n_windows, 12), got {chroma.shape}")
    if not np.all(np.isfinite(chroma)):
        raise ValueError("vocal_chroma contains non-finite values")
    win = float(window_s)
    if not math.isfinite(win) or win <= 0.0:
        raise ValueError(f"window_s must be positive and finite, got {window_s!r}")
    start = _check_frame_index(start_frame, "start_frame")
    end = _check_frame_index(end_frame, "end_frame")
    if not 0 <= start < end <= int(chroma.shape[0]):
        raise ValueError(
            f"need 0 <= start_frame < end_frame <= {chroma.shape[0]}, got [{start}, {end})"
        )
    return _vocal_repeats_from_ssm(_vocal_ssm(chroma), start, end, win)


def vocal_repeat_term(
    f0_hz: np.ndarray,
    start_frame: int,
    end_frame: int,
    *,
    voiced: np.ndarray | None = None,
    frame_dt_s: float = _VOCAL_FRAME_DT_S,
    window_s: float = AGGREGATION_WINDOW_S,
    weight: float = VOCAL_TERM_WEIGHT,
) -> float:
    """Weighted vocal term for one span: ``weight x repeats x min(dur, 32)``.

    Pure F0-in/term-out form of the A2b definition (section header);
    ``vocal_repeat_count`` on :func:`vocal_chroma_from_f0` output.
    """
    value = _check_vocal_weight(weight)
    win = float(window_s)
    chroma = vocal_chroma_from_f0(f0_hz, voiced=voiced, frame_dt_s=frame_dt_s, window_s=win)
    repeats = vocal_repeat_count(chroma, start_frame, end_frame, window_s=win)
    start = _check_frame_index(start_frame, "start_frame")
    end = _check_frame_index(end_frame, "end_frame")
    return float(value * repeats * min((end - start) * win, MAX_CANDIDATE_S))


def _f0_source_parts(source: object, frame_dt_s: float | None) -> tuple[np.ndarray, float]:
    """``(f0 track, frame_dt_s)`` from an ndarray or RMVPE contour result."""
    source_name = type(source).__name__
    contour: object = getattr(source, "contour", source)
    f0: Any = getattr(contour, "f0_hz", None)
    if f0 is None and isinstance(source, np.ndarray):
        f0 = np.asarray(source, dtype=np.float64)  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]  # duck-typed source
    if f0 is None:
        raise TypeError(
            "f0_source must be an F0 track array or an RMVPE contour/"
            f"transcription result, got {source_name}"
        )
    if frame_dt_s is not None:
        dt = float(frame_dt_s)
    else:
        dt = float(getattr(contour, "frame_dt_s", _VOCAL_FRAME_DT_S))
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"frame_dt_s must be positive and finite, got {dt!r}")
    return np.asarray(f0, dtype=np.float64), dt


def segment_candidates_with_vocal(
    analysis: CoarseAnalysis,
    f0_source: "np.ndarray | RmvpeContour | RmvpeTranscription",
    *,
    voiced: np.ndarray | None = None,
    frame_dt_s: float | None = None,
    weight: float = VOCAL_TERM_WEIGHT,
) -> tuple[VocalSegmentCandidate, ...]:
    """A2 candidates rescored with the A2b vocal term (rank order).

    Composition only: runs :func:`segment_candidates` unchanged, builds
    the vocal pitch-class sequence from ``f0_source`` (an F0 track array
    at ``frame_dt_s`` -- default 0.01 s, the RMVPE hop -- or a T2.5
    ``RmvpeContour``/``RmvpeTranscription``, whose own ``frame_dt_s`` is
    then used) on the analysis aggregation grid, and adds
    ``weight`` x the span's vocal term (section header) to each base
    score. ``weight=0`` reproduces the base ranking exactly. Empty A2
    output stays empty. Results carry the breakdown
    (``base_score``/``vocal_repeats``/``vocal_term``); ranking is
    (-score, start_s, start_frame) as in A2.
    """
    value = _check_vocal_weight(weight)
    base = segment_candidates(analysis)
    if not base:
        return ()
    f0, dt = _f0_source_parts(f0_source, frame_dt_s)
    aggregated = analysis.aggregated
    vocal = vocal_chroma_from_f0(
        f0,
        voiced=voiced,
        frame_dt_s=dt,
        window_s=aggregated.window_s,
        n_windows=int(aggregated.chroma.shape[0]),
    )
    ssm = _vocal_ssm(vocal)
    scored: list[VocalSegmentCandidate] = []
    for candidate in base:
        repeats = _vocal_repeats_from_ssm(
            ssm, candidate.start_frame, candidate.end_frame, aggregated.window_s
        )
        term = value * repeats * min(candidate.duration_s, MAX_CANDIDATE_S)
        scored.append(
            VocalSegmentCandidate(
                candidate=candidate,
                base_score=float(candidate.score),
                vocal_repeats=repeats,
                vocal_term=float(term),
            )
        )
    return tuple(
        sorted(
            scored,
            key=lambda item: (-item.score, item.candidate.start_s, item.candidate.start_frame),
        )
    )


def segment_candidates_with_vocal_from_pcm(
    analysis: CoarseAnalysis,
    pcm: np.ndarray,
    *,
    weight: float = VOCAL_TERM_WEIGHT,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[VocalSegmentCandidate, ...]:
    """A2 candidates rescored from raw PCM via the T2.5 RMVPE contour.

    Runs :func:`musso.transcription.rmvpe_contour` (lazy import; model
    failure there prints one stderr line and returns ``None``) and feeds
    its contour to :func:`segment_candidates_with_vocal`. On model
    failure every vocal term is 0 -- the base ranking is kept and a
    warning is logged -- mirroring the transcription failure policy.
    Bad PCM/sample-rate input raises, as in ``rmvpe_contour``.
    """
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"sample_rate must be {SAMPLE_RATE}, got {sample_rate}")
    value = _check_vocal_weight(weight)
    from musso.transcription import rmvpe_contour  # noqa: E402  # lazy, see header

    contour = rmvpe_contour(pcm, sample_rate)
    if contour is None:
        logger.warning(
            "RMVPE contour unavailable; vocal term is 0 for every candidate (base ranking kept)"
        )
        return segment_candidates_with_vocal(analysis, np.empty(0), weight=value)
    return segment_candidates_with_vocal(analysis, contour, weight=value)


# --- Vocal-led producer (issue #157; wires A2b + dual-source into the CLI) ---
#
# Starter rule, calibrated on the synthetic suites only (P0.2 f01-f10 +
# long-form L01-L10, #158): per sampled STFT frame, take the two strongest
# spectral peaks in 100-2000 Hz (A3 helper) and their magnitude ratio
# p2/p1. Median ratio separates the three synthetic timbres cleanly:
# harmonic (vocal-like stack) 0.38-0.45, sine 0.01-0.12, pulse 0.69-0.73.
# The producer fires inside the harmonic band [0.25, 0.55] — mid-band
# because a sung line over accompaniment is neither a lone partial nor a
# maximally rich buzz. Calibration owner: post-v1 (#157); revisit-if
# real-track evidence exists (synthetic timbres are not voices — this is
# a starter gate, not a vocal detector claim).

__all__ += [
    "VOCAL_LED_RATIO_MAX",
    "VOCAL_LED_RATIO_MIN",
    "VocalLedEstimate",
    "detect_vocal_led",
]

VOCAL_LED_RATIO_MIN = 0.25  # starter band, #157 (synthetic separation margins above)
VOCAL_LED_RATIO_MAX = 0.55  # starter band, #157
_VOCAL_LED_FRAME_STEP = 16  # sampled STFT frames: every 16th, as probed


@dataclass(frozen=True)
class VocalLedEstimate:
    """Producer verdict for one track: fired flag + measured median ratio."""

    fired: bool
    median_peak_ratio: float  # median p2/p1 over sampled frames with >=2 peaks; 0.0 if none
    frames_sampled: int  # STFT frames examined (every _VOCAL_LED_FRAME_STEP-th)


def detect_vocal_led(analysis: CoarseAnalysis) -> VocalLedEstimate:
    """Classify a whole track as vocal-led from coarse spectral-peak ratios.

    Pure function of the A1 analysis (no model, no audio): samples every
    ``_VOCAL_LED_FRAME_STEP``-th STFT frame, takes the top-2 peaks via
    :func:`spectral_peaks`, and fires when the median magnitude ratio
    ``p2/p1`` lands in [VOCAL_LED_RATIO_MIN, VOCAL_LED_RATIO_MAX]. Frames
    with fewer than two peaks (or a zero strongest peak) are skipped; no
    usable frames means not fired with ratio 0.0.
    """
    magnitude = analysis.magnitude
    if magnitude.ndim != 2:
        raise ValueError(f"magnitude must be 2-D (freqs, frames), got shape {magnitude.shape}")
    n_frames = int(magnitude.shape[1])
    ratios: list[float] = []
    sampled = 0
    for frame_index in range(0, n_frames, _VOCAL_LED_FRAME_STEP):
        sampled += 1
        peaks = spectral_peaks(analysis, frame_index, top_n=2)
        if len(peaks) < 2 or peaks[0].magnitude <= 0.0:
            continue
        ratios.append(float(peaks[1].magnitude / peaks[0].magnitude))
    if not ratios:
        return VocalLedEstimate(fired=False, median_peak_ratio=0.0, frames_sampled=sampled)
    median_ratio = float(np.median(np.asarray(ratios, dtype=np.float64)))
    return VocalLedEstimate(
        fired=bool(VOCAL_LED_RATIO_MIN <= median_ratio <= VOCAL_LED_RATIO_MAX),
        median_peak_ratio=median_ratio,
        frames_sampled=sampled,
    )


# --- A7 (post-v1 source-cue): source-derived percussion cues -------------------
# Band-split onset energy folded onto the 16th-note grid from the A4
# tempo/bar phase. Bands are detection bands, never claimed drum
# identities. Starter pins; calibration owner: post-v1 syllable-beat fixture.
__all__ += [
    "PERC_BANDS_HZ",
    "PERC_HIGH_MAX_PER_BAR",
    "PERC_REF_PERCENTILE",
    "PERC_THRESHOLD_FRAC",
    "PERC_VELOCITY_FLOOR",
    "PercussionEvent",
    "segment_percussion",
    "store_segment_percussion",
]

PERC_BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("low", 40.0, 180.0),
    ("mid", 300.0, 3000.0),
    ("high", 4500.0, 10000.0),
)
PERC_NPERSEG = 1024
PERC_NOVERLAP = 768
PERC_REF_PERCENTILE = 90.0
PERC_THRESHOLD_FRAC = 0.5
PERC_VELOCITY_FLOOR = 0.25
# Hat thinning (issue #174): produced tracks repeat identical hat
# samples, so a peak-fraction threshold alone keeps every step. Cap
# high-band cues to the strongest few per bar (ties -> earlier step).
PERC_HIGH_MAX_PER_BAR = 6


@dataclass(frozen=True)
class PercussionEvent:
    """One detected transient: segment-local ``start`` (seconds, on the
    16th-note grid), spectral ``kind`` band, ``velocity`` in [0, 1]."""

    start: float
    kind: str
    velocity: float


def segment_percussion(
    pcm: np.ndarray,
    *,
    sr: int = SAMPLE_RATE,
    tempo_bpm: float,
    bar_phase_s: float,
    duration_s: float | None = None,
) -> tuple[PercussionEvent, ...]:
    """Detect per-band transient cues on the 16th-note grid of a segment.

    STFT (n_fft 1024, hop 256) magnitude is diffed in log domain per
    band (positive diffs summed — the A4 onset definition per band).
    Frame times fold to the nearest 16th step of the tempo grid
    anchored at ``bar_phase_s`` (segment-local); each (band, step)
    keeps its peak band-onset. A step fires when its peak reaches
    ``PERC_THRESHOLD_FRAC`` of the band's ``PERC_REF_PERCENTILE``
    step peak; velocity is that ratio mapped into
    ``[PERC_VELOCITY_FLOOR, 1.0]``. Event starts are the grid step
    times clipped to [0, duration). High-band cues are additionally
    capped to ``PERC_HIGH_MAX_PER_BAR`` strongest per bar (#174).
    Silent/short input returns ().
    """
    if sr != SAMPLE_RATE:
        raise ValueError(f"segment_percussion expects sr={SAMPLE_RATE}, got sr={sr!r}")
    if not math.isfinite(tempo_bpm) or tempo_bpm <= 0.0:
        raise ValueError(f"tempo_bpm must be positive and finite, got {tempo_bpm!r}")
    if not math.isfinite(bar_phase_s) or bar_phase_s < 0.0:
        raise ValueError(f"bar_phase_s must be finite and >= 0, got {bar_phase_s!r}")
    signal = np.asarray(pcm, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(f"pcm expects a 1-D mono array, got shape {signal.shape}")
    if not np.isfinite(signal).all():
        raise ValueError("pcm expects finite samples")
    duration = len(signal) / float(sr) if duration_s is None else float(duration_s)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError(f"duration_s must be positive and finite, got {duration_s!r}")
    if len(signal) < PERC_NPERSEG:
        return ()
    freqs, times, zxx = cast(
        "tuple[np.ndarray, np.ndarray, np.ndarray]",
        scipy.signal.stft(  # pyright: ignore[reportUnknownMemberType]
            signal,
            fs=float(sr),
            window="hann",
            nperseg=PERC_NPERSEG,
            noverlap=PERC_NOVERLAP,
            boundary=None,  # pyright: ignore[reportArgumentType]  # stub too narrow
            padded=False,
        ),
    )
    magnitude = np.abs(zxx)
    if magnitude.ndim != 2 or magnitude.shape[1] < 2:
        return ()
    log_mag = np.log(np.maximum(magnitude, 1e-12))
    diffs = np.maximum(np.diff(log_mag, axis=1), 0.0)
    frame_times = np.asarray(times, dtype=np.float64)[1:]
    bar_s = 4.0 * 60.0 / tempo_bpm
    step_s = bar_s / 4.0
    events: list[PercussionEvent] = []
    for kind, lo_hz, hi_hz in PERC_BANDS_HZ:
        band_mask = (freqs >= lo_hz) & (freqs <= hi_hz)
        if not band_mask.any():
            continue
        band_onset = diffs[band_mask].sum(axis=0)
        step_peak: dict[int, float] = {}
        for t, value in zip(frame_times, band_onset, strict=True):
            step_index = int(round((float(t) - bar_phase_s) / step_s))
            if step_index not in step_peak or float(value) > step_peak[step_index]:
                step_peak[step_index] = float(value)
        if not step_peak:
            continue
        peaks = np.asarray(list(step_peak.values()), dtype=np.float64)
        ref = float(np.percentile(peaks, PERC_REF_PERCENTILE))
        if not math.isfinite(ref) or ref <= 0.0:
            continue
        threshold = PERC_THRESHOLD_FRAC * ref
        for step_index in sorted(step_peak):
            value = step_peak[step_index]
            if value < threshold:
                continue
            start = bar_phase_s + step_index * step_s
            if start < 0.0 or start >= duration:
                continue
            velocity = float(
                np.clip(
                    PERC_VELOCITY_FLOOR + (1.0 - PERC_VELOCITY_FLOOR) * (value / ref),
                    PERC_VELOCITY_FLOOR,
                    1.0,
                )
            )
            events.append(PercussionEvent(start=float(start), kind=kind, velocity=velocity))
    kind_order = {kind: i for i, (kind, _, _) in enumerate(PERC_BANDS_HZ)}
    events.sort(key=lambda e: (e.start, kind_order.get(e.kind, 99)))
    high_by_bar: dict[int, list[PercussionEvent]] = {}
    kept: list[PercussionEvent] = []
    for event in events:
        if event.kind == "high":
            bar_index = math.floor((event.start - bar_phase_s) / bar_s)
            high_by_bar.setdefault(bar_index, []).append(event)
        else:
            kept.append(event)
    for group in high_by_bar.values():
        kept.extend(sorted(group, key=lambda e: (-e.velocity, e.start))[:PERC_HIGH_MAX_PER_BAR])
    kept.sort(key=lambda e: (e.start, kind_order.get(e.kind, 99)))
    return tuple(kept)


def store_segment_percussion(segment: "Segment", events: tuple[PercussionEvent, ...]) -> "Segment":
    """Write percussion cues onto a segment record as
    ``[[start_s, kind, velocity], ...]`` rows (sidecar A7 field)."""
    segment.percussion = [[float(e.start), e.kind, float(e.velocity)] for e in events]
    return segment
