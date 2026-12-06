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
