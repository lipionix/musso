"""SegmentSchedule (I1) interface. Synth stage (issue #1, 05-synth).

The ONLY interface S5/S6/R1/C1 share. R1 populates it; synth reads only
these fields. Every dataclass validates itself on construction and raises
``ValueError("<field.path>: <reason>")``.
"""

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

from musso.constants import SAMPLE_RATE
from musso.transcription import NoteEvent, ProcessedLine

if TYPE_CHECKING:  # noqa: E402
    from musso.sidecar import Sidecar  # noqa: E402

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
    # Added by R1 (#42): seconds conversion via tempo is impossible
    # without the bpm, and S6/R2 read ONLY schedule fields (#29).
    # Hand-built I1 schedules may leave it None (loop-length
    # properties then raise); plan_track always sets it.
    tempo_bpm: float | None = None

    def __post_init__(self) -> None:
        self.validate("tempo")

    def validate(self, p: str) -> None:
        _int(f"{p}.unit_bars", self.unit_bars, 1)
        _num(f"{p}.bar_phase_s", self.bar_phase_s, 0.0)
        if self.tempo_bpm is not None:
            _num(f"{p}.tempo_bpm", self.tempo_bpm, 0.0)
            if self.tempo_bpm <= 0.0:
                raise _fail(f"{p}.tempo_bpm", f"must be > 0, got {self.tempo_bpm!r}")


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
    # Added by R1 (#42): loop length and drift periods are R1-owned
    # (DESIGN §9/Synth Drift) and S6/R2 read ONLY schedule fields
    # (#29), so they must live here, not in a side channel.
    loop_repeats: int = 1  # n: loop = loop_repeats x unit
    drift_cycles: int = 1  # LP drift cycles per loop; hiss runs at 2x
    breath_gap_s: float = 0.0  # phrase's last IOI gap (R1 placement)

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
        _int("loop_repeats", self.loop_repeats, 1)
        _int("drift_cycles", self.drift_cycles, 1)
        _num("breath_gap_s", self.breath_gap_s, 0.0)

    @property
    def unit_length_samples(self) -> int:
        """Samples in one unit: JS-round(``unit_bars`` bars at tempo)."""
        if self.tempo.tempo_bpm is None:
            raise _fail("tempo.tempo_bpm", "required to derive loop length in samples")
        unit_s = self.tempo.unit_bars * (4.0 * 60.0 / self.tempo.tempo_bpm)
        return int(math.floor(unit_s * self.sr + 0.5))

    @property
    def loop_length_samples(self) -> int:
        """Exact loop length: ``loop_repeats`` x unit, in samples."""
        return self.loop_repeats * self.unit_length_samples

    @property
    def drift_period_samples(self) -> float:
        """LP-drift period: ``drift_cycles`` integer cycles per loop."""
        return self.loop_length_samples / self.drift_cycles

    @property
    def hiss_drift_period_samples(self) -> float:
        """Hiss-gain drift period: twice the LP-drift cycle count."""
        return self.drift_period_samples / 2.0


# --- R1 (issue #42): plan_track ------------------------------------------------
# Pure planning over one sidecar (+ an already post-processed phrase):
# no audio, no mutation of the sidecar. Slot conversion, loop length,
# melody placement/repetition, register centre, gains defaults and
# drift pinning are owned HERE (DESIGN §9, Synth Drift, C-22).

LOOP_MIN_DURATION_S = 32.0  # loop total floor (DESIGN C-22)
LOOP_TARGET_DURATION_S = 64.0  # loop total target, closest feasible
# LP drift cycles per loop (hiss gain runs at 2x). DESIGN left k
# unpinned, owned by R1/S5 at implementation; pinned here as the
# starter (calibration V2/V6).
DRIFT_CYCLES_PER_LOOP = 1
_TONIC_REGISTER_CENTRE_MIDI = 74.0  # lead band (69..79) centre, fallback

_MAJOR_QUALITIES: dict[int, tuple[str, tuple[str, ...]]] = {
    0: ("maj", ()),
    2: ("min", ()),
    4: ("min", ()),
    5: ("maj", ()),
    7: ("maj", ("7",)),
    9: ("min", ()),
    11: ("dim", ()),
}
_MINOR_QUALITIES: dict[int, tuple[str, tuple[str, ...]]] = {
    0: ("min", ()),
    2: ("dim", ()),
    3: ("maj", ()),
    5: ("min", ()),
    7: ("maj", ("7",)),
    8: ("maj", ()),
    10: ("maj", ()),
}


def _js_round(x: float) -> int:
    return int(math.floor(x + 0.5))


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _tonic_register_centre(tonic_pc: int) -> float:
    """Fallback register centre: MIDI with ``tonic_pc`` nearest 74."""
    for distance in range(0, 13):
        for candidate in (74 + distance, 74 - distance):
            if candidate % 12 == tonic_pc:
                return float(candidate)
    return _TONIC_REGISTER_CENTRE_MIDI  # unreachable: every pc hits <= 6


def _quality_for(root_pc: int, tonic_pc: int, mode: str) -> tuple[str, tuple[str, ...]]:
    """Chord quality/extensions from the preset (diatonic) prior.

    Diatonic roots take their scale chord quality (dominant root gets
    a ``"7"`` extension); non-diatonic roots fall back to the tonic
    quality with no extensions. Preset roots are diatonic, so a root
    matching the preset expectation gets its preset chord quality.
    """
    table = _MAJOR_QUALITIES if mode == "major" else _MINOR_QUALITIES
    offset = (root_pc - tonic_pc) % 12
    if offset in table:
        return table[offset]
    return ("maj" if mode == "major" else "min", ())


def _preset_sequences(mode: str) -> tuple[tuple[int, ...], ...]:
    from musso.analysis import (
        PRESET_ANDALUSIAN_OFFSETS,
        PRESET_MAJOR_OFFSETS,
        PRESET_MINOR_OFFSETS,
    )

    if mode == "major":
        return (PRESET_MAJOR_OFFSETS,)
    return (PRESET_MINOR_OFFSETS, PRESET_ANDALUSIAN_OFFSETS)


def _unit_roots(
    segment_start_s: float,
    segment_end_s: float,
    *,
    tempo_bpm: float,
    bar_phase_s: float,
    unit_bars: int,
    bass_root_hints: list[int | None] | None,
    pc_hist: list[float] | None,
    tonic_pc: int,
    mode: str,
) -> tuple[int, ...]:
    """Bar roots for one unit: dominant half-bar root per bar.

    Half-bar hints merge per bar by salience x duration, where
    salience is the segment ``pc_hist`` mass of the root (1.0 when no
    histogram was stored) and duration is the hint interval's overlap
    with the segment. Ties break toward the preset-progression root
    at the best-matching preset rotation, then toward the previous
    bar's root, then the lower pitch class. Silent/missing bars take
    the preset root at that rotation (tonic drone when nothing was
    detected at all).
    """
    bar_s = 4.0 * 60.0 / tempo_bpm
    half_s = bar_s / 2.0
    seg_len = segment_end_s - segment_start_s
    # Mirror A5's grid (musso.analysis.segment_stats): first half/bar
    # interval starts at or before t=0 and contains it.
    first_half = (
        bar_phase_s - math.ceil(bar_phase_s / half_s) * half_s if bar_phase_s > 0.0 else 0.0
    )
    first_bar = bar_phase_s - math.ceil(bar_phase_s / bar_s) * bar_s if bar_phase_s > 0.0 else 0.0
    half_offset = int(round((first_bar - first_half) / half_s))
    hints = bass_root_hints or []

    def salience(pc: int) -> float:
        if pc_hist is not None and len(pc_hist) == 12:
            return float(pc_hist[pc])
        return 1.0

    per_bar: list[dict[int, float]] = []
    for bar_index in range(unit_bars):
        scores: dict[int, float] = {}
        for half_index in (half_offset + 2 * bar_index, half_offset + 2 * bar_index + 1):
            if not 0 <= half_index < len(hints):
                continue
            root = hints[half_index]
            if root is None:
                continue
            start = first_half + half_index * half_s
            overlap = min(start + half_s, seg_len) - max(start, 0.0)
            scores[root] = scores.get(root, 0.0) + salience(root) * max(0.0, overlap)
        per_bar.append(scores)

    # Pass A: score-only dominant root per bar (ties -> lower pc).
    provisional: list[int | None] = [
        max(scores, key=lambda pc: (scores[pc], -pc)) if scores else None for scores in per_bar
    ]

    # Best preset rotation: most matches against pass-A roots over
    # bars with evidence; ties -> earlier sequence, smaller rotation.
    sequences = _preset_sequences(mode)
    best_seq, best_rotation, best_matches = sequences[0], 0, -1
    for sequence in sequences:
        for rotation in range(len(sequence)):
            matches = sum(
                1
                for index, root in enumerate(provisional)
                if root is not None
                and root == (tonic_pc + sequence[(index + rotation) % len(sequence)]) % 12
            )
            if matches > best_matches:
                best_seq, best_rotation, best_matches = sequence, rotation, matches
    expected = tuple(
        (tonic_pc + best_seq[(index + best_rotation) % len(best_seq)]) % 12
        for index in range(unit_bars)
    )

    roots: list[int] = []
    previous: int | None = None
    for index, scores in enumerate(per_bar):
        if scores:
            root = max(
                scores,
                key=lambda pc: (
                    scores[pc],
                    1 if pc == expected[index] else 0,
                    1 if pc == previous else 0,
                    -pc,
                ),
            )
        else:
            root = expected[index]
        roots.append(root)
        previous = root
    return tuple(roots)


def _select_segment(sidecar: "Sidecar") -> tuple[int, int]:
    """(index, rank) of the segment to plan from.

    The A2 ``chosen_segment`` record wins when present and matching a
    segment record; otherwise rank-1 by score (descending, ``None``
    last), then earlier start, then lower index — A2's policy.
    """
    segments = sidecar.segments
    chosen = sidecar.chosen.get("chosen_segment")
    if isinstance(chosen, dict):
        chosen_map = cast(dict[str, object], chosen)
        start = chosen_map.get("start_s")
        end = chosen_map.get("end_s")
        if (
            isinstance(start, (int, float))
            and not isinstance(start, bool)
            and isinstance(end, (int, float))
            and not isinstance(end, bool)
        ):
            for index, segment in enumerate(segments):
                if (
                    abs(segment.start_s - float(start)) < 1e-9
                    and abs(segment.end_s - float(end)) < 1e-9
                ):
                    return index, _segment_rank(sidecar, index)
    ranked = min(range(len(segments)), key=lambda i: _rank_key(sidecar, i))
    return ranked, _segment_rank(sidecar, ranked)


def _rank_key(sidecar: "Sidecar", index: int) -> tuple[int, float, float, int]:
    segment = sidecar.segments[index]
    if segment.score is None:
        return (1, 0.0, segment.start_s, index)
    return (0, -segment.score, segment.start_s, index)


def _segment_rank(sidecar: "Sidecar", index: int) -> int:
    order = sorted(range(len(sidecar.segments)), key=lambda i: _rank_key(sidecar, i))
    return order.index(index)


def _repeat_per_unit(
    notes: tuple[NoteEvent, ...],
    *,
    unit_s: float,
    repeats: int,
    loop_s: float,
) -> tuple[NoteEvent, ...]:
    """Identical phrase each unit, at unit starts (no stretch/fold)."""
    out: list[NoteEvent] = []
    for unit_index in range(repeats):
        offset = unit_index * unit_s
        for note in notes:
            start = offset + note.start
            if start >= loop_s:
                continue
            out.append(
                NoteEvent(
                    start=start,
                    duration=note.duration,
                    midi=note.midi,
                    confidence=note.confidence,
                )
            )
    return tuple(out)


def _phrase_density(phrase: tuple[NoteEvent, ...], unit_s: float) -> float:
    """Occupancy: union of phrase-note durations clipped to one unit."""
    intervals = sorted(
        (max(note.start, 0.0), min(note.end, unit_s))
        for note in phrase
        if min(note.end, unit_s) > max(note.start, 0.0)
    )
    covered = 0.0
    cur_start: float | None = None
    cur_end = 0.0
    for start, end in intervals:
        if cur_start is None:
            cur_start, cur_end = start, end
        elif start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            covered += cur_end - cur_start
            cur_start, cur_end = start, end
    if cur_start is not None:
        covered += cur_end - cur_start
    return min(1.0, covered / unit_s) if unit_s > 0.0 else 0.0


def plan_track(
    sidecar: "Sidecar",
    melody: ProcessedLine | None = None,
    *,
    sr: int = SAMPLE_RATE,
) -> SegmentSchedule:
    """Plan one track's loop schedule from its sidecar (R1, #42).

    Pure: no audio, no sidecar mutation. ``melody`` is T2.3's
    already-folded phrase (:class:`musso.transcription.ProcessedLine`);
    ``None`` plans pad/bass only and R3 owns the contour path.

    Segment: A2's chosen record when present, else rank-1 by score.
    Slots: A5 half-bar hints merged to 1-bar slots (dominant root by
    salience x duration; preset-prior/rotation tie-breaks) for the
    first A4b unit, repeated over the whole loop at ``start_bar``
    0, 1, 2, ... Loop: unit repeated ``n`` times, total >= 32 s,
    closest to 64 s; exact length ``n`` x unit samples via
    :attr:`SegmentSchedule.loop_length_samples`. Melody/bassline:
    identical phrase at each unit start (never stretched, notes kept
    only when starting inside the loop); ``breath_gap_s`` records the
    phrase's last IOI gap. Register centre: median MIDI of the folded
    phrase, else the tonic-PC fallback nearest the lead band centre.
    Density target: phrase occupancy of one unit (contour voiced
    fraction / melody confidence / 0.0 fallbacks). Gains: I1 defaults
    (pad/lead/bass/hiss 1.0, trim/common 0.0 — C3 overwrites the
    latter); drift pinned at ``DRIFT_CYCLES_PER_LOOP`` cycles/loop
    (hiss 2x). Seed derives from ``pcm_hash`` only (I1), so it is
    stable across replans and changes iff the PCM hash changes.

    Raises ``ValueError`` with a field path when the sidecar lacks
    tonic/tempo/unit data for the chosen segment.
    """
    sidecar.validate()
    if not sidecar.segments:
        raise _fail("sidecar.segments", "must be non-empty for plan_track")
    if sidecar.tonic is None:
        raise _fail("sidecar.tonic", "required for plan_track (A3 estimate)")
    tonic_pc = sidecar.tonic.tonic_pc
    mode = sidecar.tonic.mode
    index, rank = _select_segment(sidecar)
    segment = sidecar.segments[index]
    base = f"sidecar.segments[{index}]"
    if segment.tempo_bpm is None:
        raise _fail(f"{base}.tempo_bpm", "required for plan_track (A4)")
    if segment.bar_phase_s is None:
        raise _fail(f"{base}.bar_phase_s", "required for plan_track (A4)")
    if segment.unit_bars is None:
        raise _fail(f"{base}.unit_bars", "required for plan_track (A4)")
    tempo_bpm = float(segment.tempo_bpm)
    unit_bars = segment.unit_bars

    bar_s = 4.0 * 60.0 / tempo_bpm
    unit_s = unit_bars * bar_s
    unit_samples = _js_round(unit_s * sr)
    if unit_samples <= 0:
        raise _fail(f"{base}.tempo_bpm", f"unit rounds to zero samples at sr={sr}")
    min_samples = int(LOOP_MIN_DURATION_S * sr)
    target_samples = int(LOOP_TARGET_DURATION_S * sr)
    n_min = -(-min_samples // unit_samples)
    n_star = (2 * target_samples + unit_samples) // (2 * unit_samples)
    repeats = max(n_min, n_star)
    loop_s = repeats * unit_s

    unit_roots = _unit_roots(
        segment.start_s,
        segment.end_s,
        tempo_bpm=tempo_bpm,
        bar_phase_s=float(segment.bar_phase_s),
        unit_bars=unit_bars,
        bass_root_hints=segment.bass_root_hints,
        pc_hist=segment.pc_hist,
        tonic_pc=tonic_pc,
        mode=mode,
    )
    unit_qualities = tuple(_quality_for(root, tonic_pc, mode) for root in unit_roots)
    slots = tuple(
        Slot(
            start_bar=unit_index * unit_bars + bar_index,
            dur_bars=1,
            root_pc=unit_roots[bar_index],
            quality=unit_qualities[bar_index][0],
            extensions=unit_qualities[bar_index][1],
        )
        for unit_index in range(repeats)
        for bar_index in range(unit_bars)
    )

    phrase = melody.notes if melody is not None else ()
    if len(phrase) >= 2:
        breath_gap_s = max(0.0, phrase[-1].start - phrase[-2].start)
    elif phrase:
        breath_gap_s = phrase[-1].duration
    else:
        breath_gap_s = 0.0
    repeated_melody = (
        _repeat_per_unit(phrase, unit_s=unit_s, repeats=repeats, loop_s=loop_s) if phrase else ()
    )

    bass_notes: tuple[NoteEvent, ...] = ()
    if segment.bassline:
        within_unit = tuple(
            NoteEvent(start=float(row[0]), duration=float(row[1]), midi=int(row[2]), confidence=1.0)
            for row in segment.bassline
            if float(row[0]) < unit_s
        )
        bass_notes = _repeat_per_unit(within_unit, unit_s=unit_s, repeats=repeats, loop_s=loop_s)

    if phrase:
        density_target = _phrase_density(phrase, unit_s)
        register_centre = _median([float(note.midi) for note in phrase])
    else:
        register_centre = _tonic_register_centre(tonic_pc)
        if segment.contour_voiced:
            density_target = sum(1 for voiced in segment.contour_voiced if voiced) / len(
                segment.contour_voiced
            )
        elif segment.melody_confidence is not None:
            density_target = float(segment.melody_confidence)
        else:
            density_target = 0.0

    return SegmentSchedule(
        pcm_hash=sidecar.pcm_hash,
        segment=Segment(
            start_s=float(segment.start_s),
            end_s=float(segment.end_s),
            edge=bool(segment.edge),
            rank=rank,
        ),
        key=Key(tonic_pc=tonic_pc, mode=mode),  # pyright: ignore[reportArgumentType]
        tempo=Tempo(
            unit_bars=unit_bars,
            bar_phase_s=float(segment.bar_phase_s),
            tempo_bpm=tempo_bpm,
        ),
        slots=slots,
        density_target=density_target,
        register_centre=register_centre,
        sr=sr,
        melody=repeated_melody if repeated_melody else None,
        bassline=bass_notes if bass_notes else None,
        gains=Gains(),
        loop_repeats=repeats,
        drift_cycles=DRIFT_CYCLES_PER_LOOP,
        breath_gap_s=breath_gap_s,
    )
