"""Retro synth voices and range render. Synth stage (issue #1, 05-synth)."""

import copy
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from musso.constants import SAMPLE_RATE

F64 = NDArray[np.float64]


def js_round(x: ArrayLike) -> F64:
    """JS ``Math.round``: ``floor(x + 0.5)``, never bankers rounding."""
    return np.floor(np.asarray(x, dtype=np.float64) + 0.5)


def _frac(phase: ArrayLike) -> F64:
    p = np.asarray(phase, dtype=np.float64)
    return p - np.floor(p)


def tri4(phase: ArrayLike) -> F64:
    """4-bit-style triangle over phase in cycles; levels k/7.5, max 8/7.5."""
    return js_round((4.0 * np.abs(_frac(phase) - 0.5) - 1.0) * 7.5) / 7.5


def pulse(phase: ArrayLike, duty: float) -> F64:
    """Zero-mean pulse: ``(+1 if frac < duty else -1) - (2·duty − 1)``."""
    raw = np.where(_frac(phase) < duty, 1.0, -1.0)
    return raw - (2.0 * duty - 1.0)


def exp_decay(t: ArrayLike, tau: float) -> F64:
    """Exponential envelope ``exp(-t / tau)`` for ``t`` in seconds."""
    return np.exp(-np.asarray(t, dtype=np.float64) / tau)


def midi_hz(midi: ArrayLike) -> F64:
    """``440 · 2^((m − 69) / 12)``."""
    return 440.0 * np.exp2((np.asarray(midi, dtype=np.float64) - 69.0) / 12.0)


def bitcrush(x: ArrayLike, bits: int) -> F64:
    """Clamp to [-1, 1] first, then quantise to ``s = 2^max(1, bits−1) − 0.5``; no dither."""
    s = 2.0 ** max(1, bits - 1) - 0.5
    return js_round(np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0) * s) / s


# Frozen wow recipe (DESIGN Synth, issue #33): two sinusoids, 2 and 9 whole
# cycles per 8 s period, so wow and its integral are periodic with period 8 s.
WOW_DEPTH_1 = 0.0045
WOW_HZ_1 = 0.25
WOW_DEPTH_2 = 0.0018
WOW_HZ_2 = 1.125
WOW_PERIOD_S = 8.0


def wow(t: ArrayLike) -> F64:
    """Tape wow factor at time(s) ``t`` in seconds (DESIGN Synth, verbatim):
    ``1 + 0.0045·sin(2π·0.25t) + 0.0018·sin(2π·1.125t)``."""
    tt = np.asarray(t, dtype=np.float64)
    return (
        1.0
        + WOW_DEPTH_1 * np.sin(2.0 * np.pi * WOW_HZ_1 * tt)
        + WOW_DEPTH_2 * np.sin(2.0 * np.pi * WOW_HZ_2 * tt)
    )


def wow_at_samples(n: ArrayLike, sr: float = SAMPLE_RATE) -> F64:
    """Wow at absolute sample indices ``n``: ``wow(n / sr)`` (issue #33)."""
    if sr <= 0:
        raise ValueError(f"sr must be positive, got {sr!r}")
    return wow(np.asarray(n, dtype=np.float64) / sr)


def _sin_prefix(n: F64, freq: float, sr: float) -> F64:
    """``sum_{i=0}^{n-1} sin(2π·freq·i/sr)`` in closed form (geometric series)."""
    half = np.pi * freq / sr  # θ / 2, θ = 2π·freq/sr
    return np.sin(n * half) * np.sin((n - 1.0) * half) / np.sin(half)


def integrated_phase(
    n: ArrayLike, hz: float, sr: float = SAMPLE_RATE, *, phase0: float = 0.0, start: int = 0
) -> F64:
    """Voice phase in cycles at absolute sample indices ``n`` (issue #33):
    ``phase0 + sum_{i=start}^{n-1} hz·wow(i/sr)/sr`` — the cumsum definition,
    evaluated in float64 in closed form per absolute index (the sine sums
    telescope), so each sample's phase is independent of render slicing:
    whole and split renders agree bit-for-bit. At ``n == start`` the phase
    is exactly ``phase0``; over any whole 8 s wow period the advance is
    exactly ``hz·8`` cycles. ``hz`` is one voice's (constant) frequency.
    """
    if sr <= 0:
        raise ValueError(f"sr must be positive, got {sr!r}")
    if start < 0:
        raise ValueError(f"start must be >= 0, got {start!r}")
    idx = np.asarray(n, dtype=np.float64)
    if np.any(idx < 0):
        raise ValueError("sample indices must be >= 0")
    start_f = np.asarray(float(start), dtype=np.float64)
    samples = (
        (idx - start_f)
        + WOW_DEPTH_1 * (_sin_prefix(idx, WOW_HZ_1, sr) - _sin_prefix(start_f, WOW_HZ_1, sr))
        + WOW_DEPTH_2 * (_sin_prefix(idx, WOW_HZ_2, sr) - _sin_prefix(start_f, WOW_HZ_2, sr))
    )
    return phase0 + hz * samples / sr


@dataclass
class LfsrState:
    """Stateful sequential LFSR (DESIGN Synth; issue #31).

    15-bit register in both modes; ``acc``/``out`` carried between calls so
    streams continue seamlessly across blocks. Generation is a plain
    sequential loop — no vectorised cumsum (clock-placement drift risk).
    """

    reg: int
    acc: float
    out: float
    tap: int

    def clock(self) -> float:
        """One raw shift; feedback into bit 14, output sampled AFTER the shift."""
        fb = (self.reg ^ (self.reg >> self.tap)) & 1
        self.reg = (self.reg >> 1) | (fb << 14)
        self.out = 1.0 if self.reg & 1 else -1.0
        return self.out

    def sample(self, hz: float, sr: float = SAMPLE_RATE) -> float:
        """Advance the float clock accumulator by ``max(1, hz)/sr`` for one
        output sample; clock while ``acc >= 1``, hold ``out`` between clocks."""
        self.acc += max(1.0, hz) / sr
        while self.acc >= 1.0:
            self.acc -= 1.0
            self.clock()
        return self.out

    def generate(self, n: int, hz: float, sr: float = SAMPLE_RATE) -> F64:
        """``n`` clocked samples at ``hz``/``sr``, sequentially (state carried)."""
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            out[i] = self.sample(hz, sr)
        return out

    def generate_raw(self, n: int) -> F64:
        """``n`` raw-clock outputs, sequentially (state carried)."""
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            out[i] = self.clock()
        return out


def create_lfsr(mode: int, seed: int) -> LfsrState:
    """Create LFSR state: mode 15 (tap bit 1) or 7 (tap bit 6).

    ``reg = seed & 0x7fff || 1``, ``acc = 0``, ``out = +1``.
    """
    if mode not in (15, 7):
        raise ValueError(f"lfsr mode must be 15 or 7, got {mode!r}")
    return LfsrState(reg=(seed & 0x7FFF) or 1, acc=0.0, out=1.0, tap=1 if mode == 15 else 6)


# Frozen bus LP cutoffs (DESIGN Synth); lead fc is per-note (#35 recipe).
PAD_LP_HZ = 780.0
BELL_LP_HZ = 1800.0
HISS_LP_HZ = 2400.0
LP_BUSES: tuple[str, ...] = ("pad", "bell", "hiss", "lead")


def lp_alpha(fc: float, sr: float = SAMPLE_RATE) -> float:
    """1-pole LP coefficient ``a = 1 - exp(-2π·fc/sr)`` (DESIGN Synth)."""
    return 1.0 - math.exp(-2.0 * math.pi * fc / sr)


def apply_lp(x: ArrayLike, fc: float, sr: float, zi: F64) -> tuple[F64, F64]:
    """One 1-pole LP block via ``scipy.signal.lfilter(zi=)``; returns ``(y, zi_out)``.

    Filter ``b=[a]``, ``a_den=[1, -(1-a)]``, so ``y[n] = a·x[n] + (1-a)·y[n-1]``
    and ``zi`` (length 1) carries that state across blocks.
    """
    from scipy.signal import lfilter  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]  # lazy

    alpha = lp_alpha(fc, sr)
    y, zi_out = lfilter(  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        [alpha], [1.0, -(1.0 - alpha)], np.asarray(x, dtype=np.float64), zi=zi
    )
    return np.asarray(y, dtype=np.float64), np.asarray(zi_out, dtype=np.float64)


def _zero_lp_zi() -> dict[str, F64]:
    return {bus: np.zeros(1, dtype=np.float64) for bus in LP_BUSES}


@dataclass
class SynthState:
    """Threaded render state (DESIGN §11; issue #32): wow clock, hiss LFSR,
    per-bus LP ``zi``, pad phases, bell index and drift phase.

    Plain mutable dataclass. ``seed`` is retained so :meth:`reset` re-seeds
    the hiss LFSR (mode 15) identically; the schedule-seed derivation is
    owned by the hiss voice (#35). ``sr`` carries the schedule render rate
    (default :data:`musso.constants.SAMPLE_RATE`; issue #34) and is the
    fallback for :meth:`lp`/:meth:`wow_phase` when no per-call ``sr`` is
    given; ``fc`` stays a per-call parameter of :meth:`lp`.
    """

    seed: int
    sr: int = SAMPLE_RATE
    t_samples: int = 0
    lfsr_state: LfsrState = field(init=False)
    # Post-v1 source-cue: separate deterministic noise streams for the
    # percussion bus (seeded from ``seed`` in __post_init__/reset), so
    # percussion never perturbs the hiss stream's sequence. One stream
    # per noise kind keeps chronological generation order (and thus
    # split-render invariance) when kinds overlap in time.
    perc_mid_lfsr_state: LfsrState = field(init=False)
    perc_high_lfsr_state: LfsrState = field(init=False)
    lp_zi: dict[str, F64] = field(default_factory=_zero_lp_zi)
    pad_phases: dict[int, float] = field(default_factory=dict[int, float])
    bell_index: int = 0
    drift_phase: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.sr, bool) or not isinstance(self.sr, int) or self.sr <= 0:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"sr must be a positive int, got {self.sr!r}")
        self.lfsr_state = create_lfsr(15, self.seed)
        self.perc_mid_lfsr_state = create_lfsr(15, self.seed ^ 0x5EED)
        self.perc_high_lfsr_state = create_lfsr(15, self.seed ^ 0xBEEF)

    def reset(self) -> None:
        """Restore initial state in place (standalone loops reset per track)."""
        self.t_samples = 0
        self.lfsr_state = create_lfsr(15, self.seed)
        self.perc_mid_lfsr_state = create_lfsr(15, self.seed ^ 0x5EED)
        self.perc_high_lfsr_state = create_lfsr(15, self.seed ^ 0xBEEF)
        self.lp_zi = _zero_lp_zi()
        self.pad_phases = {}
        self.bell_index = 0
        self.drift_phase = 0.0

    def clone(self) -> "SynthState":
        """Deep copy for preview-vs-render isolation: advancing the clone
        never touches the original (including LP arrays and pad phases)."""
        return copy.deepcopy(self)

    def lp(self, bus: str, x: ArrayLike, fc: float, sr: float | None = None) -> F64:
        """Run one LP block on ``bus``, carrying its ``zi`` in this state.

        ``sr=None`` (default) uses the state's schedule ``sr``.
        """
        if bus not in self.lp_zi:
            raise ValueError(f"unknown lp bus {bus!r}, expected one of {LP_BUSES}")
        y, zi = apply_lp(x, fc, self.sr if sr is None else sr, self.lp_zi[bus])
        self.lp_zi[bus] = zi
        return y

    def wow_phase(
        self,
        hz: float,
        sr: float | None = None,
        count: int = 0,
        phase0: float = 0.0,
        start: int | None = None,
    ) -> F64:
        """Phases for the next ``count`` samples from the wow clock (issue #33):
        ``integrated_phase(t_samples .. t_samples+count-1, hz, sr, ...)`` with
        anchor ``start`` defaulting to ``t_samples``. ``sr=None`` (default)
        uses the state's schedule ``sr``. Pure read — advancing
        ``t_samples`` between blocks (by ``count``) keeps split renders
        bit-identical to whole renders; ``reset()`` rewinds the clock to 0.
        """
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count!r}")
        anchor = self.t_samples if start is None else start
        idx = self.t_samples + np.arange(count)
        return integrated_phase(idx, hz, self.sr if sr is None else sr, phase0=phase0, start=anchor)
