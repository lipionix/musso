"""S5 (#35): voices vs committed RMS/peak refs + recipe-level properties.

Refs (tests/fixtures/voice_refs.json) must exist: a missing table FAILS
these tests, never skips. Provenance lives in the JSON itself.
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import musso.synth as synth_pkg
from musso.constants import SAMPLE_RATE
from musso.schedule import SEED_NS, Key, Segment, SegmentSchedule, Slot, Tempo, splitmix64
from musso.synth import (
    PAD_PHASE_WEIGHT_MIN,
    SynthState,
    hiss_seed,
    midi_hz,
    render_bass,
    render_bell,
    render_hiss,
    render_lead,
    render_pad,
    wow_at_samples,
)
from musso.synth.voices import _bell_echo_allowed  # pyright: ignore[reportPrivateUsage]
from musso.transcription import NoteEvent

SR = SAMPLE_RATE
REF_PATH = Path(__file__).parent / "fixtures" / "voice_refs.json"

FIXED_MELODY: tuple[NoteEvent, ...] = (
    NoteEvent(0.0, 0.5, 69, 1.0),
    NoteEvent(0.5, 0.25, 72, 1.0),
    NoteEvent(1.0, 1.0, 76, 1.0),
)
FIXED_BASS: tuple[NoteEvent, ...] = (
    NoteEvent(0.0, 1.0, 45, 1.0),
    NoteEvent(1.0, 0.5, 41, 1.0),
)
FIXED_BELLS: tuple[NoteEvent, ...] = (
    NoteEvent(0.0, 0.5, 81, 1.0),
    NoteEvent(2.0, 0.5, 79, 1.0),
)
FIXED_CHORDS: tuple[tuple[int, ...], ...] = ((48, 52, 55), (53, 57, 60))
SLOT_SAMPLES = 2 * SR


def _fixed_schedule() -> SegmentSchedule:
    return SegmentSchedule(
        pcm_hash="ab" * 32,
        segment=Segment(0.0, 8.0, False, 0),
        key=Key(0, "major"),
        tempo=Tempo(4, 0.0),
        slots=(Slot(0, 2, 0, "major"), Slot(2, 2, 5, "minor")),
        density_target=0.5,
        register_centre=60.0,
        melody=FIXED_MELODY,
        bassline=FIXED_BASS,
    )


def _fixture_renders() -> dict[str, np.ndarray]:
    """The exact fixed renders the refs table pins (fresh state per voice)."""
    schedule = _fixed_schedule()
    sr = schedule.sr
    assert schedule.seed is not None  # derived in __post_init__ when None
    seed = hiss_seed(schedule.seed)

    def fresh() -> SynthState:
        return SynthState(seed=seed, sr=sr)

    assert schedule.melody is not None and schedule.bassline is not None
    return {
        "pad": render_pad(fresh(), FIXED_CHORDS, slot_samples=2 * sr, gain=schedule.gains.pad),
        "lead": render_lead(
            fresh(),
            schedule.melody,
            total_samples=int(2.5 * sr),
            darkness=schedule.lead_darkness,
            gain=schedule.gains.lead,
        ),
        "bass": render_bass(
            fresh(), schedule.bassline, total_samples=2 * sr, gain=schedule.gains.bass
        ),
        "bell": render_bell(fresh(), FIXED_BELLS, total_samples=4 * sr),
        "hiss": render_hiss(fresh(), 2 * sr, gain=schedule.gains.hiss),
    }


def _fixture_provenance() -> dict[str, Any]:
    schedule = _fixed_schedule()
    assert schedule.seed is not None

    def notes(ns: tuple[NoteEvent, ...]) -> list[dict[str, Any]]:
        return [
            {"start": n.start, "duration": n.duration, "midi": n.midi, "confidence": n.confidence}
            for n in ns
        ]

    return {
        "generated_by": (
            "tools/voice_refs_gen.py: deterministic renders from this "
            "implementation (musso.synth.voices, issue #35) at the fixed "
            "schedule/fixtures below. No JS voice harness exists in repo "
            "(tools/golden_gen.py is P0.4 primitives only), so refs are "
            "self-generated per the issue fallback and recorded as such."
        ),
        "sr": schedule.sr,
        "schedule": {
            "pcm_hash": schedule.pcm_hash,
            "seed": schedule.seed,
            "lead_darkness": schedule.lead_darkness,
            "gains": {
                "pad": schedule.gains.pad,
                "lead": schedule.gains.lead,
                "bass": schedule.gains.bass,
                "hiss": schedule.gains.hiss,
            },
            "hiss_seed_derivation": (
                "splitmix64(SEED_NS, schedule.seed) via musso.synth.voices.hiss_seed"
            ),
            "hiss_seed": hiss_seed(schedule.seed),
        },
        "fixtures": {
            "pad_chords": [list(c) for c in FIXED_CHORDS],
            "pad_slot_samples": SLOT_SAMPLES,
            "lead_notes": notes(FIXED_MELODY),
            "lead_total_samples": int(2.5 * schedule.sr),
            "bass_notes": notes(FIXED_BASS),
            "bass_total_samples": 2 * schedule.sr,
            "bell_notes": notes(FIXED_BELLS),
            "bell_total_samples": 4 * schedule.sr,
            "hiss_total_samples": 2 * schedule.sr,
        },
    }


def _load_refs() -> dict[str, Any]:
    assert REF_PATH.is_file(), (
        f"missing voice refs: {REF_PATH} (regenerate: uv run python tools/voice_refs_gen.py)"
    )
    return json.loads(REF_PATH.read_text())


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


@pytest.mark.parametrize("voice", ["pad", "lead", "bass", "bell", "hiss"])
def test_voice_refs_match(voice: str) -> None:
    refs = _load_refs()
    assert set(refs["voices"]) == {"pad", "lead", "bass", "bell", "hiss"}
    y = _fixture_renders()[voice]
    assert np.all(np.isfinite(y)), f"{voice}: non-finite samples"
    peak = float(np.max(np.abs(y)))
    assert peak < 1.0, f"{voice}: peak {peak} >= 1.0 pre-crush"
    ref = refs["voices"][voice]
    assert abs(_rms(y) - ref["rms"]) / ref["rms"] <= 0.01
    assert abs(peak - ref["peak"]) <= 1e-3


def test_refs_provenance_matches_fixed_schedule() -> None:
    refs = _load_refs()
    schedule = _fixed_schedule()
    assert refs["provenance"] == _fixture_provenance()
    assert refs["provenance"]["sr"] == schedule.sr == SR
    assert refs["provenance"]["schedule"]["seed"] == schedule.seed
    assert refs["provenance"]["schedule"]["lead_darkness"] == schedule.lead_darkness
    assert "musso.synth.voices" in refs["provenance"]["generated_by"]


def test_shim_reexports_voices_and_primitives() -> None:
    import musso.synth.primitives as primitives
    import musso.synth.voices as voices

    assert synth_pkg.tri4 is primitives.tri4
    assert synth_pkg.render_pad is voices.render_pad
    assert synth_pkg.render_lead is voices.render_lead
    assert synth_pkg.SynthState is primitives.SynthState


@pytest.mark.parametrize("bad", [0.29, 1.01, -1.0, math.nan, math.inf, True])
def test_darkness_range_validation(bad: object) -> None:
    with pytest.raises(ValueError, match="darkness"):
        render_lead(SynthState(seed=1), FIXED_MELODY, total_samples=SR, darkness=bad)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("ok", [0.3, 1.0])
def test_darkness_boundaries_accepted(ok: float) -> None:
    y = render_lead(SynthState(seed=1), FIXED_MELODY, total_samples=2 * SR, darkness=ok)
    assert np.all(np.isfinite(y))


def test_darkness_default_matches_explicit_0p6() -> None:
    default = render_lead(SynthState(seed=1), FIXED_MELODY, total_samples=2 * SR)
    explicit = render_lead(SynthState(seed=1), FIXED_MELODY, total_samples=2 * SR, darkness=0.6)
    np.testing.assert_array_equal(default, explicit)


def test_darkness_raises_rms_monotonically() -> None:
    rms = {
        d: _rms(
            render_lead(SynthState(seed=1), FIXED_MELODY, total_samples=int(2.5 * SR), darkness=d)
        )
        for d in (0.4, 0.6, 1.0)
    }
    assert rms[0.4] < rms[0.6] < rms[1.0]


def test_pad_morph_phase_advance_threshold() -> None:
    slot = SLOT_SAMPLES
    morph = SR  # 1.0 s at synth-spec Pad
    state = SynthState(seed=1, sr=SR)
    render_pad(state, ((60, 64, 67), (62, 65, 69)), slot_samples=slot)
    progress = (np.arange(morph, dtype=np.float64) + 0.5) / morph
    w_old = np.cos(0.5 * np.pi * progress)
    w_new = np.sin(0.5 * np.pi * progress)

    def advance(midi: int, segments: Sequence[tuple[int, int, np.ndarray | None]]) -> float:
        total = 0.0
        for lo, hi, weights in segments:
            inc = float(midi_hz(midi)) * wow_at_samples(np.arange(lo, hi), float(SR)) / SR
            if weights is not None:
                inc = np.where(weights > PAD_PHASE_WEIGHT_MIN, inc, 0.0)
            total += float(np.sum(inc))
        return total

    cases = [
        # midi, expected segments (lo, hi, weights-or-None), naive segments
        (
            60,
            [(0, slot - morph, None), (slot - morph, slot, w_old)],
            [(0, slot, None)],
        ),
        (
            62,
            [(slot - morph, slot, w_new), (slot, 2 * slot, None)],
            [(slot - morph, 2 * slot, None)],
        ),
    ]
    for midi, expected_segs, naive_segs in cases:
        expected = advance(midi, expected_segs)
        naive = advance(midi, naive_segs)
        assert state.pad_phases[midi] == pytest.approx(expected, abs=1e-6)
        # The 0.001 floor must actually bite (not a vacuous equality).
        assert abs(state.pad_phases[midi] - naive) > 0.01


def test_pad_shared_note_phase_continues() -> None:
    state = SynthState(seed=1, sr=SR)
    render_pad(state, ((48, 52, 55), (48, 53, 57)), slot_samples=SLOT_SAMPLES)
    seconds = state.pad_phases[48] / float(midi_hz(48))
    assert seconds == pytest.approx(4.0, abs=0.05)  # 2 slots, no double-advance


def test_bell_echo_suppression() -> None:
    assert _bell_echo_allowed(0.5) is False
    assert _bell_echo_allowed(0.9) is True
    assert _bell_echo_allowed(1.2) is True
    assert _bell_echo_allowed(None) is True
    a, b = int(0.45 * SR), int(0.5 * SR)  # first note's echo window
    single = render_bell(SynthState(seed=1), FIXED_BELLS[:1], total_samples=2 * SR)
    fast = render_bell(
        SynthState(seed=1),
        (FIXED_BELLS[0], NoteEvent(0.5, 0.5, 79, 1.0)),
        total_samples=2 * SR,
    )
    slow = render_bell(SynthState(seed=1), FIXED_BELLS, total_samples=4 * SR)
    # IOI 2.0 s: echo present -> segment identical to the single-note render (causal LP).
    np.testing.assert_array_equal(slow[a:b], single[a:b])
    # IOI 0.5 s (< 0.9): echo suppressed -> segment differs and is quieter.
    assert not np.array_equal(fast[a:b], single[a:b])
    assert _rms(fast[a:b]) < 0.75 * _rms(single[a:b])


def test_hiss_seed_dependence_and_continuity() -> None:
    whole = render_hiss(SynthState(seed=hiss_seed(7)), 4096)
    again = render_hiss(SynthState(seed=hiss_seed(7)), 4096)
    other = render_hiss(SynthState(seed=hiss_seed(8)), 4096)
    np.testing.assert_array_equal(whole, again)
    assert not np.array_equal(whole, other)
    assert len({hiss_seed(s) for s in (1, 2, 3, 42)}) == 4  # never one shared-fixed seed
    assert hiss_seed(42) == splitmix64(SEED_NS, 42)
    state = SynthState(seed=hiss_seed(7))
    split = np.concatenate([render_hiss(state, 2048), render_hiss(state, 2048)])
    np.testing.assert_array_equal(split, whole)
    assert float(np.max(np.abs(whole))) < 1.0
    assert np.all(np.isfinite(whole))


def test_empty_note_voices_are_silent_and_pad_validates() -> None:
    for render in (render_lead, render_bass, render_bell):
        y = render(SynthState(seed=1), (), total_samples=64)
        np.testing.assert_array_equal(y, np.zeros(64))
    with pytest.raises(ValueError, match="chords"):
        render_pad(SynthState(seed=1), (), slot_samples=SR)
    with pytest.raises(ValueError, match="chords"):
        render_pad(SynthState(seed=1), ((60, 60),), slot_samples=SR)
