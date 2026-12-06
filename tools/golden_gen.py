"""Primitive golden-vector generator (issue #5, P0.4).

Independent reference implementation written ONLY from the synth
Primitives section of docs/DESIGN.md (lines 204-220, as amended by
PR #67). No JS, no node, no external sources. Seeds below are explicit
golden-vector generator inputs recorded in the JSON (hiss 7331 @7500 Hz,
surface 3133+126 @3800 Hz, per issue #31 acceptance); the schedule-seed
derivation stays TBD:S2/P0.8 and is out of scope here.

Output: tests/fixtures/golden/primitives.json (deterministic:
sort_keys, no timestamps, no randomness -> byte-identical reruns).
"""

import json
import math
from pathlib import Path

SR = 22050
RAW_CLOCK_STEPS = 128
CLOCKED_SAMPLES = 512
LFSR_SEEDS = (7331, 3133 + 126, 0)
LFSR_MODES = (15, 7)
CLOCKED_RECIPES = (
    {"hz": 7500, "seed": 7331, "seed_expr": "7331"},
    {"hz": 3800, "seed": 3133 + 126, "seed_expr": "3133+126"},
)
PULSE_DUTIES = (0.125, 0.25, 0.5)
BITCRUSH_BITS = (9, 10)


def js_round(x: float) -> int:
    """DESIGN: JS-rounding everywhere (`floor(x+0.5)`, never bankers)."""
    return math.floor(x + 0.5)


def frac(ph: float) -> float:
    return ph - math.floor(ph)


def tri4(ph: float) -> float:
    """DESIGN: `round((4*|frac(ph)-0.5|-1)*7.5)/7.5`, round = js_round."""
    return js_round((4 * abs(frac(ph) - 0.5) - 1) * 7.5) / 7.5


def pulse_raw(ph: float, duty: float) -> float:
    """DESIGN: pulse raw `frac(ph) < duty ? +1 : -1`."""
    return 1.0 if frac(ph) < duty else -1.0


def pulse(ph: float, duty: float) -> float:
    """DESIGN: raw pulse zero-meaned by subtracting `(2*duty-1)`."""
    return pulse_raw(ph, duty) - (2 * duty - 1)


def bitcrush(x: float, bits: int) -> float:
    """DESIGN: s = 2^max(1,bits-1) - 0.5; js_round(clamp(x,-1,1)*s)/s."""
    s = 2 ** max(1, bits - 1) - 0.5
    clamped = min(1.0, max(-1.0, x))
    return js_round(clamped * s) / s


def lfsr_tap(mode: int) -> int:
    """DESIGN: tap = 1 (mode 15) / 6 (mode 7)."""
    return 1 if mode == 15 else 6


def lfsr_init_reg(seed: int) -> int:
    """DESIGN: `reg = seed & 0x7fff || 1`."""
    return (seed & 0x7FFF) or 1


def lfsr_clock(reg: int, tap: int) -> tuple[int, int]:
    """DESIGN: fb=(reg^(reg>>tap))&1; reg=(reg>>1)|(fb<<14); out after shift."""
    fb = (reg ^ (reg >> tap)) & 1
    reg = (reg >> 1) | (fb << 14)
    out = 1 if reg & 1 else -1
    return reg, out


def lfsr_raw_clock(seed: int, mode: int, steps: int) -> dict[str, object]:
    tap = lfsr_tap(mode)
    reg = lfsr_init_reg(seed)
    outputs: list[int] = []
    regs: list[int] = []
    for _ in range(steps):
        reg, out = lfsr_clock(reg, tap)
        outputs.append(out)
        regs.append(reg)
    return {
        "init_out": 1,
        "init_reg": lfsr_init_reg(seed),
        "mode": mode,
        "outputs": outputs,
        "regs": regs,
        "seed": seed,
        "steps": steps,
        "tap": tap,
    }


def lfsr_clocked(seed: int, mode: int, hz: int, sr: int, samples: int) -> dict[str, object]:
    """DESIGN: acc=0, out=+1; per sample acc += max(1,hz)/sr, then while
    acc >= 1: clock once; output held between clocks."""
    tap = lfsr_tap(mode)
    reg = lfsr_init_reg(seed)
    acc = 0.0
    out = 1
    outputs: list[int] = []
    for _ in range(samples):
        acc += max(1, hz) / sr
        while acc >= 1:
            acc -= 1
            reg, out = lfsr_clock(reg, tap)
        outputs.append(out)
    return {
        "hz": hz,
        "init_out": 1,
        "init_reg": lfsr_init_reg(seed),
        "mode": mode,
        "outputs": outputs,
        "samples": samples,
        "seed": seed,
        "sr": sr,
        "tap": tap,
    }


def tie_battery() -> list[dict[str, float]]:
    """js_round ties k+0.5, each with its +-1ulp neighbours."""
    cases: list[dict[str, float]] = []
    ties = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 0.4, 0.6, -0.4, -0.6, 0.0]
    for tie in ties:
        for x in (math.nextafter(tie, -math.inf), tie, math.nextafter(tie, math.inf)):
            cases.append({"input": x, "output": float(js_round(x))})
    return cases


def bitcrush_cases(bits: int) -> dict[str, object]:
    s = 2 ** max(1, bits - 1) - 0.5
    inputs: list[float] = []
    for k in (-3, -2, -1, 0, 1, 2, 3):
        tie = (k + 0.5) / s
        inputs.extend([math.nextafter(tie, -math.inf), tie, math.nextafter(tie, math.inf)])
    inputs.extend([-1.5, -1.0, 0.0, 1.0, 1.5])
    cases = [{"input": x, "output": bitcrush(x, bits)} for x in inputs]
    return {"bits": bits, "cases": cases, "s": s}


def pulse_cases() -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for duty in PULSE_DUTIES:
        fracs = [
            0.0,
            math.nextafter(duty, -math.inf),
            duty,
            math.nextafter(duty, math.inf),
            math.nextafter(1.0, -math.inf),
        ]
        cases = [
            {"frac": f, "raw": pulse_raw(f, duty), "zero_meaned": pulse(f, duty)} for f in fracs
        ]
        result.append({"cases": cases, "duty": duty})
    return result


def build() -> dict[str, object]:
    return {
        "bitcrush": [bitcrush_cases(bits) for bits in BITCRUSH_BITS],
        "js_round": tie_battery(),
        "lfsr": {
            "clocked": [
                {
                    **lfsr_clocked(recipe["seed"], mode, recipe["hz"], SR, CLOCKED_SAMPLES),
                    "seed_expr": recipe["seed_expr"],
                }
                for recipe in CLOCKED_RECIPES
                for mode in LFSR_MODES
            ],
            "raw_clock": [
                lfsr_raw_clock(seed, mode, RAW_CLOCK_STEPS)
                for seed in LFSR_SEEDS
                for mode in LFSR_MODES
            ],
        },
        "pulse": pulse_cases(),
        "tri4": [{"output": tri4(i / 4096), "phase": i / 4096} for i in range(4096)],
    }


def main() -> None:
    out = (
        Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "golden" / "primitives.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(build(), indent=2, sort_keys=True) + "\n"
    out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
