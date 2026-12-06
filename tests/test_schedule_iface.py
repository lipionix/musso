"""I1 (#29): SegmentSchedule validation + seed vector."""

import hashlib
from typing import Any

import pytest

from musso.schedule import (
    Gains,
    Journal,
    Key,
    Overrides,
    Segment,
    SegmentSchedule,
    Slot,
    Tempo,
    TrackAdded,
    derive_seed,
)
from musso.transcription import NoteEvent

H = hashlib.sha256(b"fixture").hexdigest()


def make(**kw: Any) -> SegmentSchedule:
    base: dict[str, Any] = {
        "pcm_hash": H,
        "segment": Segment(0.0, 32.0, False, 0),
        "key": Key(9, "minor"),
        "tempo": Tempo(4, 0.25),
        "slots": (Slot(0, 1, 9, "min", ("7",)),),
        "density_target": 0.5,
        "register_centre": 72.0,
    }
    return SegmentSchedule(**(base | kw))


def test_seed_vector() -> None:
    assert derive_seed("00" * 32) == 17836082337396979537
    assert derive_seed("ab" * 32) == 3640100121626758137
    assert make().seed == derive_seed(H)


def test_defaults() -> None:
    s = make()
    assert s.sr == 22050 and s.reverb_wet == 0.0 and s.transpose_st == 0
    assert s.gains.trim_db == 0.0 and s.gains.common_db == 0.0
    assert s.overrides == Overrides() and s.melody is None and s.bassline is None


def test_explicit_seed_kept() -> None:
    assert make(seed=5).seed == 5


@pytest.mark.parametrize(
    ("kw", "path"),
    [
        ({"pcm_hash": "xyz"}, "pcm_hash"),
        ({"sr": 0}, "sr"),
        ({"sr": 22050.0}, "sr"),
        ({"slots": ()}, "slots"),
        ({"melody": (NoteEvent(0.0, 0.5, 200, 0.5),)}, "melody[0].midi"),
        ({"bassline": (NoteEvent(0.0, 0.5, 40, 2.0),)}, "bassline[0].confidence"),
        ({"density_target": 1.5}, "density_target"),
        ({"register_centre": float("nan")}, "register_centre"),
        ({"seed": -1}, "seed"),
        ({"reverb_wet": 1.1}, "reverb_wet"),
        ({"lead_darkness": -0.1}, "lead_darkness"),
        ({"transpose_st": 99}, "transpose_st"),
        ({"contour_ref": ""}, "contour_ref"),
        ({"overrides": Overrides(segment_override=Segment(1.0, 2.0, False, 0))}, ""),
    ],
)
def test_bad_fields_rejected_with_path(kw: dict[str, Any], path: str) -> None:
    if path == "":  # valid override accepted
        assert make(**kw).overrides.segment_override is not None
        return
    with pytest.raises(ValueError, match=rf"^{path.replace('[', r'\[').replace(']', r'\]')}"):
        make(**kw)


@pytest.mark.parametrize(
    ("factory", "path"),
    [
        (lambda: Segment(5.0, 5.0, False, 0), "segment.end_s"),
        (lambda: Segment(-1.0, 5.0, False, 0), "segment.start_s"),
        (lambda: Segment(0.0, 5.0, False, -1), "segment.rank"),
        (lambda: Key(12, "major"), "key.tonic_pc"),
        (lambda: Key(0, "dorian"), "key.mode"),  # pyright: ignore[reportArgumentType]
        (lambda: Tempo(0, 0.0), "tempo.unit_bars"),
        (lambda: Slot(0, 0, 0, "maj"), "slot.dur_bars"),
        (lambda: Slot(0, 1, 12, "maj"), "slot.root_pc"),
        (lambda: Slot(0, 1, 0, "maj", ("",)), r"slot.extensions\[0\]"),
        (lambda: Gains(pad=-1.0), "gains.pad"),
        (lambda: Overrides(seed_override=-3), "overrides.seed_override"),
        (lambda: TrackAdded("x", H, 0.0, 0, 0.0), "events.pcm_hash"),
        (lambda: TrackAdded(H, H, 0.0, 0, float("inf")), "events.gain_db"),
    ],
)
def test_nested_field_paths(factory: Any, path: str) -> None:
    with pytest.raises(ValueError, match=f"^{path}"):
        factory()


def test_journal_event_schema() -> None:
    e = TrackAdded(H, H, 12.5, -2, -1.5)
    assert e.type == "track_added"
    j = Journal((e,))
    assert j.events == (e,)
