"""Retro synth voices and range render. Synth stage (issue #1, 05-synth)."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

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
