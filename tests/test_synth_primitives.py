"""S1 (#30): exact synth primitives vs P0.4 goldens."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from musso.synth import bitcrush, exp_decay, js_round, midi_hz, pulse, tri4

GOLDEN: dict[str, Any] = json.loads(
    (Path(__file__).parent / "fixtures" / "golden" / "primitives.json").read_text()
)


def test_js_round_ties() -> None:
    x = [c["input"] for c in GOLDEN["js_round"]]
    np.testing.assert_array_equal(js_round(x), [c["output"] for c in GOLDEN["js_round"]])


def test_tri4_sweep_exact() -> None:
    ph = [c["phase"] for c in GOLDEN["tri4"]]
    assert len(ph) == 4096
    np.testing.assert_array_equal(tri4(ph), [c["output"] for c in GOLDEN["tri4"]])
    assert tri4(0.0) == 8 / 7.5


def test_pulse_zero_meaned() -> None:
    for g in GOLDEN["pulse"]:
        fr = [c["frac"] for c in g["cases"]]
        np.testing.assert_array_equal(pulse(fr, g["duty"]), [c["zero_meaned"] for c in g["cases"]])
        # bounds: raw ±1 shifted by the mean
        assert pulse(0.0, g["duty"]) == 1.0 - (2 * g["duty"] - 1)
        assert pulse(0.999, g["duty"]) == -1.0 - (2 * g["duty"] - 1)
    ph = (np.arange(8000) + 0.5) / 8000
    assert abs(pulse(ph, 0.25).mean()) < 1e-3


def test_bitcrush_tie_battery() -> None:
    for g in GOLDEN["bitcrush"]:
        got = bitcrush([c["input"] for c in g["cases"]], g["bits"])
        np.testing.assert_allclose(
            got, [c["output"] for c in g["cases"]], rtol=2 * np.finfo(float).eps, atol=0
        )


def test_bitcrush_clamps_before_rounding() -> None:
    s = 2.0**9 - 0.5  # 10 bits
    np.testing.assert_array_equal(bitcrush([5.0, -5.0], 10), [js_round(s) / s, js_round(-s) / s])


def test_midi_hz_and_exp_decay() -> None:
    assert midi_hz(69) == 440.0
    assert abs(midi_hz(81) - 880.0) < 1e-9
    np.testing.assert_allclose(exp_decay([0.0, 0.5], 0.5), [1.0, np.exp(-1.0)], atol=1e-15)
