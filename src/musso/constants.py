"""Shared sample-rate constant (leaf module: imports nothing from musso).

Single home for the default rate (issue #34/S4b): analysis and decode run
at this rate frozen (DESIGN C-30), and it is the synth/render default —
rendering at other rates threads an explicit ``sr`` instead. Modules that
historically defined their own copy re-export this as a public alias.
"""

SAMPLE_RATE = 22050
