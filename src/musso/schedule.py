"""SegmentSchedule (I1) interface. Synth stage (issue #1, 05-synth).

The ONLY interface S5/S6/R1/C1 share. R1 populates it; synth reads only
these fields. Every dataclass validates itself on construction and raises
``ValueError("<field.path>: <reason>")``.
"""

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Literal

from musso.constants import SAMPLE_RATE
from musso.transcription import NoteEvent

SEED_NS = 0x4D5553534F31
DEFAULT_SR = SAMPLE_RATE
_M64 = 0xFFFFFFFFFFFFFFFF
_HEX64 = re.compile(r"[0-9a-f]{64}")


def splitmix64(ns: int, x: int) -> int:
    """One standard splitmix64 step from state ``ns ^ x`` (both 64-bit)."""
    z = (((ns ^ x) & _M64) + 0x9E3779B97F4A7C15) & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


def derive_seed(pcm_hash: str) -> int:
    """``splitmix64(NS, first 8 bytes LE of sha256(bytes.fromhex(pcm_hash)))``."""
    digest = hashlib.sha256(bytes.fromhex(pcm_hash)).digest()
    return splitmix64(SEED_NS, int.from_bytes(digest[:8], "little"))


def _fail(path: str, msg: str) -> ValueError:
    return ValueError(f"{path}: {msg}")


def _num(path: str, v: object, lo: float = -math.inf, hi: float = math.inf) -> None:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise _fail(path, f"must be a finite number, got {v!r}")
    if not lo <= v <= hi:
        raise _fail(path, f"must be in [{lo}, {hi}], got {v!r}")


def _int(path: str, v: object, lo: int, hi: int | None = None) -> None:
    if isinstance(v, bool) or not isinstance(v, int):
        raise _fail(path, f"must be an int, got {v!r}")
    if v < lo or (hi is not None and v > hi):
        raise _fail(path, f"must be in [{lo}, {hi}], got {v!r}")


def _hex64(path: str, v: object) -> None:
    if not isinstance(v, str) or not _HEX64.fullmatch(v):
        raise _fail(path, f"must be 64 lowercase hex chars, got {v!r}")


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    edge: bool
    rank: int

    def __post_init__(self) -> None:
        self.validate("segment")

    def validate(self, p: str) -> None:
        _num(f"{p}.start_s", self.start_s, 0.0)
        _num(f"{p}.end_s", self.end_s, 0.0)
        if self.end_s <= self.start_s:
            raise _fail(f"{p}.end_s", f"must be > start_s ({self.start_s}), got {self.end_s}")
        if not isinstance(self.edge, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail(f"{p}.edge", f"must be a bool, got {self.edge!r}")
        _int(f"{p}.rank", self.rank, 0)


@dataclass(frozen=True)
class Key:
    tonic_pc: int
    mode: Literal["major", "minor"]

    def __post_init__(self) -> None:
        self.validate("key")

    def validate(self, p: str) -> None:
        _int(f"{p}.tonic_pc", self.tonic_pc, 0, 11)
        if self.mode not in ("major", "minor"):
            raise _fail(f"{p}.mode", f"must be 'major' or 'minor', got {self.mode!r}")


@dataclass(frozen=True)
class Tempo:
    unit_bars: int
    bar_phase_s: float

    def __post_init__(self) -> None:
        self.validate("tempo")

    def validate(self, p: str) -> None:
        _int(f"{p}.unit_bars", self.unit_bars, 1)
        _num(f"{p}.bar_phase_s", self.bar_phase_s, 0.0)


@dataclass(frozen=True)
class Slot:
    start_bar: int
    dur_bars: int
    root_pc: int
    quality: str
    extensions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.validate("slot")

    def validate(self, p: str) -> None:
        _int(f"{p}.start_bar", self.start_bar, 0)
        _int(f"{p}.dur_bars", self.dur_bars, 1)
        _int(f"{p}.root_pc", self.root_pc, 0, 11)
        if not isinstance(self.quality, str) or not self.quality:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail(f"{p}.quality", f"must be a non-empty str, got {self.quality!r}")
        for i, e in enumerate(self.extensions):
            if not isinstance(e, str) or not e:  # pyright: ignore[reportUnnecessaryIsInstance]
                raise _fail(f"{p}.extensions[{i}]", f"must be a non-empty str, got {e!r}")


@dataclass(frozen=True)
class Gains:
    pad: float = 1.0
    lead: float = 1.0
    bass: float = 1.0
    hiss: float = 1.0
    trim_db: float = 0.0
    common_db: float = 0.0

    def __post_init__(self) -> None:
        self.validate("gains")

    def validate(self, p: str) -> None:
        for name in ("pad", "lead", "bass", "hiss"):
            _num(f"{p}.{name}", getattr(self, name), 0.0)
        _num(f"{p}.trim_db", self.trim_db)
        _num(f"{p}.common_db", self.common_db)


@dataclass(frozen=True)
class Overrides:
    """Future-GUI overrides; all None in the CLI."""

    segment_override: Segment | None = None
    style: str | None = None
    seed_override: int | None = None

    def __post_init__(self) -> None:
        self.validate("overrides")

    def validate(self, p: str) -> None:
        if self.segment_override is not None:
            self.segment_override.validate(f"{p}.segment_override")
        if self.style is not None and not self.style:
            raise _fail(f"{p}.style", "must be non-empty or None")
        if self.seed_override is not None:
            _int(f"{p}.seed_override", self.seed_override, 0, _M64)


@dataclass(frozen=True)
class TrackAdded:
    """Journal event (schema frozen now; recording is future work)."""

    pcm_hash: str
    params_sha256: str
    timeline_s: float
    transpose_st: int
    gain_db: float
    type: Literal["track_added"] = "track_added"

    def __post_init__(self) -> None:
        self.validate("events")

    def validate(self, p: str) -> None:
        if self.type != "track_added":
            raise _fail(f"{p}.type", f"must be 'track_added', got {self.type!r}")
        _hex64(f"{p}.pcm_hash", self.pcm_hash)
        _hex64(f"{p}.params_sha256", self.params_sha256)
        _num(f"{p}.timeline_s", self.timeline_s, 0.0)
        _int(f"{p}.transpose_st", self.transpose_st, -48, 48)
        _num(f"{p}.gain_db", self.gain_db)


@dataclass(frozen=True)
class Journal:
    """Future-GUI export journal schema (frozen now; recording is future work)."""

    events: tuple[TrackAdded, ...] = ()

    def __post_init__(self) -> None:
        for i, ev in enumerate(self.events):
            ev.validate(f"events[{i}]")


def _check_notes(p: str, notes: tuple[NoteEvent, ...] | None) -> None:
    if notes is None:
        return
    for i, n in enumerate(notes):
        _num(f"{p}[{i}].start", n.start, 0.0)
        _num(f"{p}[{i}].duration", n.duration, 0.0)
        _int(f"{p}[{i}].midi", n.midi, 0, 127)
        _num(f"{p}[{i}].confidence", n.confidence, 0.0, 1.0)


@dataclass(frozen=True)
class SegmentSchedule:
    pcm_hash: str
    segment: Segment
    key: Key
    tempo: Tempo
    slots: tuple[Slot, ...]
    density_target: float
    register_centre: float
    sr: int = DEFAULT_SR
    melody: tuple[NoteEvent, ...] | None = None
    bassline: tuple[NoteEvent, ...] | None = None
    contour_ref: str | None = None
    seed: int | None = None  # None -> derive_seed(pcm_hash)
    gains: Gains = field(default_factory=Gains)
    reverb_wet: float = 0.0
    lead_darkness: float = 0.6
    transpose_st: int = 0
    overrides: Overrides = field(default_factory=Overrides)

    def __post_init__(self) -> None:
        _hex64("pcm_hash", self.pcm_hash)
        _int("sr", self.sr, 1)
        self.segment.validate("segment")
        self.key.validate("key")
        self.tempo.validate("tempo")
        if not self.slots:
            raise _fail("slots", "must be non-empty")
        for i, s in enumerate(self.slots):
            s.validate(f"slots[{i}]")
        _check_notes("melody", self.melody)
        _check_notes("bassline", self.bassline)
        if self.contour_ref is not None and not self.contour_ref:
            raise _fail("contour_ref", "must be non-empty or None")
        _num("density_target", self.density_target, 0.0, 1.0)
        _num("register_centre", self.register_centre, 0.0, 127.0)
        if self.seed is None:
            object.__setattr__(self, "seed", derive_seed(self.pcm_hash))
        else:
            _int("seed", self.seed, 0, _M64)
        self.gains.validate("gains")
        _num("reverb_wet", self.reverb_wet, 0.0, 1.0)
        _num("lead_darkness", self.lead_darkness, 0.0, 1.0)
        _int("transpose_st", self.transpose_st, -48, 48)
        self.overrides.validate("overrides")
