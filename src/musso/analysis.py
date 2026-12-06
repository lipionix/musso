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
    sidecar: "Sidecar", candidates: tuple[SegmentCandidate, ...]
) -> SegmentCandidate | None:
    """Append top-3 candidates to ``sidecar.segments``; set rank-1 chosen.

    Appends ``source="auto"`` records (never overwrites existing, e.g.
    user, records — call on a freshly built sidecar per analysis run) and
    writes ``sidecar.chosen["chosen_segment"]`` as the rank-1 candidate's
    plain fields (removed when there are no candidates). Returns the
    chosen candidate or ``None``.
    """
    ranked = _rank_candidates(candidates)[:MAX_SEGMENT_CANDIDATES]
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
