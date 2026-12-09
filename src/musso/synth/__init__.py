"""Synth package (S1-S5): primitives, voices, range render (S6).

Re-export shim: every public ``musso.synth`` name from the pre-package
module stays importable here so existing imports in preview/tests keep
working untouched until preview is deleted by R1-R4 (issue #35 plan note).
"""

from musso.synth.primitives import (
    BELL_LP_HZ,
    F64,
    HISS_LP_HZ,
    LP_BUSES,
    PAD_LP_HZ,
    WOW_DEPTH_1,
    WOW_DEPTH_2,
    WOW_HZ_1,
    WOW_HZ_2,
    WOW_PERIOD_S,
    LfsrState,
    SynthState,
    apply_lp,
    bitcrush,
    create_lfsr,
    exp_decay,
    integrated_phase,
    js_round,
    lp_alpha,
    midi_hz,
    pulse,
    tri4,
    wow,
    wow_at_samples,
)

__all__ = [
    "BELL_LP_HZ",
    "F64",
    "HISS_LP_HZ",
    "LP_BUSES",
    "PAD_LP_HZ",
    "WOW_DEPTH_1",
    "WOW_DEPTH_2",
    "WOW_HZ_1",
    "WOW_HZ_2",
    "WOW_PERIOD_S",
    "LfsrState",
    "SynthState",
    "apply_lp",
    "bitcrush",
    "create_lfsr",
    "exp_decay",
    "integrated_phase",
    "js_round",
    "lp_alpha",
    "midi_hz",
    "pulse",
    "tri4",
    "wow",
    "wow_at_samples",
]
