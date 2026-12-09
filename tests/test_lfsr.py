"""S2 (#31): exact sequential LFSR vs P0.4 goldens."""

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from musso.synth import create_lfsr

GOLDEN: dict[str, Any] = json.loads(
    (Path(__file__).parent / "fixtures" / "golden" / "primitives.json").read_text()
)


def test_lfsr_raw_clock_matches_goldens() -> None:
    for g in GOLDEN["lfsr"]["raw_clock"]:
        state = create_lfsr(g["mode"], g["seed"])
        assert state.reg == g["init_reg"]
        assert state.out == float(g["init_out"])
        assert state.acc == 0.0
        assert state.tap == g["tap"]
        np.testing.assert_array_equal(state.generate_raw(g["steps"]), g["outputs"])
        assert state.reg == g["regs"][-1]


def test_lfsr_clocked_matches_goldens() -> None:
    # Acceptance recipes: 7500@22050 seed 7331; 3800@22050 seed 3133+126.
    for g in GOLDEN["lfsr"]["clocked"]:
        state = create_lfsr(g["mode"], g["seed"])
        assert state.reg == g["init_reg"]
        assert state.out == float(g["init_out"])
        assert state.acc == 0.0
        np.testing.assert_array_equal(
            state.generate(g["samples"], float(g["hz"]), float(g["sr"])), g["outputs"]
        )


def test_lfsr_state_carries_across_blocks() -> None:
    whole = create_lfsr(15, 7331).generate(512, 7500.0, 22050.0)
    state = create_lfsr(15, 7331)
    split = np.concatenate(
        [state.generate(200, 7500.0, 22050.0), state.generate(312, 7500.0, 22050.0)]
    )
    np.testing.assert_array_equal(split, whole)

    raw_whole = create_lfsr(7, 3133 + 126).generate_raw(128)
    raw_state = create_lfsr(7, 3133 + 126)
    raw_split = np.concatenate([raw_state.generate_raw(37), raw_state.generate_raw(91)])
    np.testing.assert_array_equal(raw_split, raw_whole)

    per_sample = create_lfsr(15, 7331)
    stepped = np.array([per_sample.sample(7500.0, 22050.0) for _ in range(512)])
    np.testing.assert_array_equal(stepped, whole)


def test_lfsr_seed_mask_and_mode_validation() -> None:
    assert create_lfsr(15, 0).reg == 1
    assert create_lfsr(7, 0xFFFF).reg == 0x7FFF
    assert create_lfsr(15, 7331).tap == 1
    assert create_lfsr(7, 7331).tap == 6
    with pytest.raises(ValueError, match="mode must be 15 or 7"):
        create_lfsr(9, 7331)


def test_lfsr_clone_independence() -> None:
    original = create_lfsr(15, 7331)
    original.generate(17, 7500.0, 22050.0)
    snapshot = (original.reg, original.acc, original.out)
    clone = copy.deepcopy(original)
    clone.generate(64, 7500.0, 22050.0)
    assert (original.reg, original.acc, original.out) == snapshot
