"""S10 reverb spike (issue #40): Freeverb-style return, default OFF.

Scope reading (recorded here because the issue is ambiguous): this is a
SPIKE under ``tools/spikes/`` only. ``SegmentSchedule.reverb_wet`` stays
frozen at its I1 default 0.0 and the production render path is NOT wired
to it — the issue never requires a production path, only the numeric
gate + decision. Bells/lead bus only; pad/bass/hiss never enter the
return. Chorus: skipped outright (issue #40).

Candidate: send-style wet (``out = dry + wet_gain(t) * return``) at
``CANDIDATE_WET`` = 0.10 (bottom of the DESIGN 10-15% band), Freeverb
return = 8 damped feedback combs averaged, through 4 series allpasses,
fixed output gain 0.5 (headroom; comb sums peak well above input).
IOI gating: wet scaled by ``min(1, IOI/0.9s)`` per inter-onset interval
(0.9 s = the frozen bell-echo floor, ``BELL_ECHO_MIN_IOI_S``).
Cyclic pre-roll: for loop fixtures the return is rendered over two
concatenated cycles and the second cycle kept, so the loop-start tail
is the steady-state wrap tail, not a zero-state start.

Numeric gate (issue #40), primary definition pinned here: for each
onset, echo energy = energy of the RETURN ONLY (``wet - dry``) in
``(onset, onset+IOI)``; direct energy = energy of the DRY signal in
the SAME window; gate = worst onset <= -20 dB. A secondary diagnostic
(return mean power in the window vs dry mean power in the first
100 ms after onset) is printed but does not gate.

Run: ``uv run python tools/spikes/reverb_spike.py``
Numbers only — no audio is written or committed.
"""

import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter  # pyright: ignore[reportMissingTypeStubs]  # lazy-ish: spike only

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from musso.constants import SAMPLE_RATE  # noqa: E402
from musso.loudness import measure_loudness  # noqa: E402
from musso.synth import BELL_ECHO_MIN_IOI_S, SynthState, render_bell, seam_metrics  # noqa: E402
from musso.transcription import NoteEvent  # noqa: E402

SR = SAMPLE_RATE
MAX_WET = 0.15
CANDIDATE_WET = 0.10
GATE_DB = -20.0
IOI_GATE_S = BELL_ECHO_MIN_IOI_S  # 0.9 s frozen bell-echo floor

COMB_DELAYS_44100 = (1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617)
ALLPASS_DELAYS_44100 = (225, 556, 441, 341)
COMB_FEEDBACK = 0.78
COMB_DAMP = 0.25  # one-pole LP state coefficient inside each comb loop
ALLPASS_FEEDBACK = 0.5
FREEVERB_OUT_GAIN = 0.5

F64 = NDArray[np.float64]


def _js_round(x: float) -> int:
    return int(math.floor(x + 0.5))


def _scaled_delay(delay_44100: int, sr: int) -> int:
    return max(1, _js_round(delay_44100 * sr / 44100.0))


def damped_comb(x: F64, delay: int) -> F64:
    """One Freeverb comb: ``y[n] = x[n] + g*s[n-D]``, ``s`` = 1-pole LP of ``y``.

    Block-exact in chunks of ``D`` (the delayed LP block is already known),
    with the LP itself applied via ``scipy.signal.lfilter`` per block.
    """
    y = np.empty_like(x)
    lp = np.empty_like(x)
    zi = np.zeros(1, dtype=np.float64)
    for start in range(0, x.size, delay):
        end = min(x.size, start + delay)
        prev = lp[start - delay : end - delay] if start >= delay else np.zeros(end - start)
        block = x[start:end] + COMB_FEEDBACK * prev
        y[start:end] = block
        lp_block, zi = lfilter([1.0 - COMB_DAMP], [1.0, -COMB_DAMP], block, zi=zi)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        lp[start:end] = lp_block
    return y


def _allpass(x: F64, delay: int) -> F64:
    """Series allpass ``y[n] = -g*x[n] + x[n-D] + g*y[n-D]`` via ``lfilter``."""
    b = np.zeros(delay + 1, dtype=np.float64)
    b[0] = -ALLPASS_FEEDBACK
    b[delay] = 1.0
    a = np.zeros(delay + 1, dtype=np.float64)
    a[0] = 1.0
    a[delay] = -ALLPASS_FEEDBACK
    return np.asarray(lfilter(b, a, x), dtype=np.float64)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]


def freeverb_return(pcm: Sequence[float] | NDArray[np.float64], sr: int) -> F64:
    """Freeverb-style return (before wet) for mono ``pcm`` at ``sr``."""
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"sr must be a positive int, got {sr!r}")
    x = np.asarray(pcm, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError(f"pcm must be a non-empty finite 1-D array, got shape {x.shape}")
    acc = np.zeros_like(x)
    for delay_44100 in COMB_DELAYS_44100:
        acc += damped_comb(x, _scaled_delay(delay_44100, sr))
    acc *= FREEVERB_OUT_GAIN / len(COMB_DELAYS_44100)
    for delay_44100 in ALLPASS_DELAYS_44100:
        acc = _allpass(acc, _scaled_delay(delay_44100, sr))
    return acc


def ioi_scales(n_samples: int, onset_samples: Sequence[int], sr: int) -> F64:
    """Per-sample IOI scale in [0, 1]: interval i uses ``min(1, IOI_i/0.9)``.

    The last interval wraps cyclically (``onset_0 + n - onset_last``);
    samples before the first onset take the last interval's scale.
    """
    if not onset_samples:
        return np.ones(n_samples, dtype=np.float64)
    onsets = np.asarray(onset_samples, dtype=np.int64)
    iois = np.empty(onsets.shape, dtype=np.float64)
    iois[:-1] = np.diff(onsets)
    iois[-1] = onsets[0] + n_samples - onsets[-1]
    scales_arr = np.minimum(1.0, iois / float(_js_round(IOI_GATE_S * sr)))
    idx = np.searchsorted(onsets, np.arange(n_samples), side="right") - 1
    idx = np.where(idx < 0, len(onsets) - 1, idx)
    return scales_arr[idx]


def apply_reverb(
    pcm: NDArray[np.float64],
    sr: int,
    onsets_s: Sequence[float],
    wet: float,
    *,
    ioi_gated: bool = True,
    cyclic: bool = False,
) -> F64:
    """``dry + wet_gain(t) * freeverb_return(dry)``; wet=0 returns dry exactly.

    ``wet`` is capped at ``MAX_WET`` (0.15, issue #40 scope). ``cyclic``
    renders two concatenated cycles and keeps the second return cycle.
    """
    if not (0.0 <= wet <= MAX_WET):
        raise ValueError(f"wet must be in [0, {MAX_WET}], got {wet!r}")
    x = np.asarray(pcm, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError(f"pcm must be a non-empty finite 1-D array, got shape {x.shape}")
    if wet == 0.0:
        return x.copy()
    onset_samples = [_js_round(float(t) * sr) for t in onsets_s]
    driven = np.concatenate((x, x)) if cyclic else x
    ret = freeverb_return(driven, sr)
    if cyclic:
        ret = ret[x.size :]
    scales = ioi_scales(x.size, onset_samples, sr) if ioi_gated else np.ones(x.size)
    return x + (wet * scales) * ret


def _energy_db(num: float, den: float) -> float:
    return 10.0 * math.log10(num / den) if num > 0.0 and den > 0.0 else -math.inf


def echo_ratios_db(
    dry: NDArray[np.float64], wet_sig: NDArray[np.float64], sr: int, onsets_s: Sequence[float]
) -> list[float]:
    """Primary gate ratios (dB), one per onset except the last.

    Return-only energy in ``(onset, onset+IOI)`` vs dry energy in the
    same window. ``-inf`` when the return is silent in a window.
    """
    ret = np.asarray(wet_sig, dtype=np.float64) - np.asarray(dry, dtype=np.float64)
    dry = np.asarray(dry, dtype=np.float64)
    ratios = []
    for start_s, end_s in zip(onsets_s, onsets_s[1:], strict=False):
        lo, hi = _js_round(float(start_s) * sr), _js_round(float(end_s) * sr)
        ratios.append(_energy_db(float(np.sum(ret[lo:hi] ** 2)), float(np.sum(dry[lo:hi] ** 2))))
    return ratios


def direct_power_ratios_db(
    dry: NDArray[np.float64], wet_sig: NDArray[np.float64], sr: int, onsets_s: Sequence[float]
) -> list[float]:
    """Secondary diagnostic: return mean power in window vs dry mean power
    in the first 100 ms after the onset (does not gate)."""
    ret = np.asarray(wet_sig, dtype=np.float64) - np.asarray(dry, dtype=np.float64)
    dry = np.asarray(dry, dtype=np.float64)
    head = _js_round(0.1 * sr)
    ratios = []
    for start_s, end_s in zip(onsets_s, onsets_s[1:], strict=False):
        lo, hi = _js_round(float(start_s) * sr), _js_round(float(end_s) * sr)
        head_hi = min(dry.size, lo + head)
        ret_pow = float(np.mean(ret[lo:hi] ** 2)) if hi > lo else 0.0
        dry_pow = float(np.mean(dry[lo:head_hi] ** 2)) if head_hi > lo else 0.0
        ratios.append(_energy_db(ret_pow, dry_pow))
    return ratios


def bell_loop() -> tuple[F64, tuple[NoteEvent, ...]]:
    """Deterministic 8 s bell fixture: IOI 1.2 s (above the 0.9 s gate)."""
    notes = tuple(
        NoteEvent(start=t, duration=0.5, midi=m, confidence=1.0)
        for t, m in ((0.0, 69), (1.2, 72), (2.4, 74), (3.6, 76), (4.8, 79), (6.0, 77))
    )
    dry = render_bell(SynthState(seed=7331, sr=SR), notes, total_samples=8 * SR)
    return np.asarray(dry, dtype=np.float64), notes


def fast_bells() -> tuple[F64, tuple[NoteEvent, ...]]:
    """Deterministic fast fixture: IOI 0.45 s (IOI gate must halve wet)."""
    notes = tuple(
        NoteEvent(start=0.45 * i, duration=0.3, midi=69 + (i % 5), confidence=1.0) for i in range(8)
    )
    dry = render_bell(SynthState(seed=7331, sr=SR), notes, total_samples=int(4.5 * SR))
    return np.asarray(dry, dtype=np.float64), notes


def _fmt_db(x: float) -> str:
    return "-inf" if math.isinf(x) else f"{x:.1f}"


def main() -> int:
    dry, notes = bell_loop()
    onsets = [n.start for n in notes]
    print("S10 reverb spike (#40) — bell fixture 8 s, IOI 1.2 s, sr", SR)
    print("wet | primary echo/dry worst (dB) | secondary direct-100ms-power worst (dB)")
    for wet in (0.0, 0.05, CANDIDATE_WET, MAX_WET):
        wet_sig = apply_reverb(dry, SR, onsets, wet, cyclic=True)
        prim = echo_ratios_db(dry, wet_sig, SR, onsets)
        sec = direct_power_ratios_db(dry, wet_sig, SR, onsets)
        verdict = "PASS" if wet == CANDIDATE_WET and max(prim) <= GATE_DB else ""
        print(f"{wet:.2f} | {_fmt_db(max(prim))} | {_fmt_db(max(sec))} {verdict}".rstrip())

    cand = apply_reverb(dry, SR, onsets, CANDIDATE_WET, cyclic=True)
    zero_state = apply_reverb(dry, SR, onsets, CANDIDATE_WET, cyclic=False)
    for tag, sig in (("dry", dry), ("wet-cyclic", cand), ("wet-zero-state", zero_state)):
        loud = measure_loudness(sig, SR)
        seam = seam_metrics(sig, SR)
        print(
            f"{tag}: LUFS {loud.integrated_lufs:.2f} TP {loud.true_peak_dbfs:.2f} dBTP "
            f"peak {loud.sample_peak_dbfs:.2f} dBFS | seam wrap2nd {seam.second_diff_wrap:.4g} "
            f"band {seam.band_rms_wrap_dbfs:.1f} dBFS pass={seam.passed}"
        )
    delta = measure_loudness(cand, SR).integrated_lufs - measure_loudness(dry, SR).integrated_lufs
    print(f"loudness delta wet-dry: {delta:+.2f} LU")

    fdry, fnotes = fast_bells()
    fonsets = [n.start for n in fnotes]
    gated = apply_reverb(fdry, SR, fonsets, CANDIDATE_WET, ioi_gated=True)
    ungated = apply_reverb(fdry, SR, fonsets, CANDIDATE_WET, ioi_gated=False)
    g_rms = float(np.sqrt(np.mean((gated - fdry) ** 2)))
    u_rms = float(np.sqrt(np.mean((ungated - fdry) ** 2)))
    ratio = g_rms / u_rms
    print(
        f"IOI-gated fast (0.45 s): return RMS gated/ungated = {ratio:.3f} "
        f"({20 * math.log10(ratio):.1f} dB)"
    )

    ret = cand - dry
    bins = []
    for start_s in (6.0, 6.3, 6.6, 6.9, 7.2, 7.5):
        lo, hi = _js_round(start_s * SR), min(dry.size, _js_round((start_s + 0.3) * SR))
        rms = float(np.sqrt(np.mean(ret[lo:hi] ** 2))) if hi > lo else 0.0
        bins.append(
            f"{start_s:.1f}s:{20 * math.log10(rms):.1f}dBFS"
            if rms > 0
            else f"{start_s:.1f}s:silent"
        )
    print("return tail RMS after last onset:", " ".join(bins))
    print(f"gate: primary worst at candidate wet {CANDIDATE_WET} must be <= {GATE_DB:g} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
