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
from dataclasses import dataclass
from typing import cast

import numpy as np
import scipy.signal  # pyright: ignore[reportMissingTypeStubs]  # scipy ships no stubs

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

SAMPLE_RATE = 22050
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
            fs=22050,
            window="hann",
            nperseg=4096,
            noverlap=3072,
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
