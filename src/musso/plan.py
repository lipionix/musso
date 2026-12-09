"""Collection plan (C1, issue #47): pure planning, no audio.

Consumes per-track :class:`musso.schedule.SegmentSchedule` objects
(plan_track outputs) plus sidecar brightness, and returns ordered,
transposed schedule copies for C2/C3. Nothing here decodes or renders
audio and no loudness exists at plan time, so ΔLUFS is excluded from
the ordering cost (DESIGN C-13). The caller expands argv inputs with
:func:`expand_inputs` (dirs alpha-sorted inline), builds one
:class:`CollectionInput` per expanded input in that order (anchor =
first), and dedupes exact-content duplicates by PCM hash upstream:
dedup needs decode identity, which pure planning must not do.

Rules (DESIGN §10, C-09/C-13/C-01, constants appendix; starter values
uncalibrated, P0.8/V2 owns tightening):

- Ordering: greedy nearest-neighbour + 2-opt, anchor fixed at
  position 0, cost ``3·keydist + 1.5·|Δdensity|/3 + 0.5·|Δbrightness|``
  (density = ``density_target``; brightness = segment ``centroid_hz``
  in kHz so the 0.5 weight is comparable to the key term — raw Hz
  would swamp it; a missing centroid contributes 0).
- Walk: each next fitted track's target key is in {same, relative
  major/minor, ±1 fifth (same mode)} of the current tail key, chosen
  closest to the track's own key; ``shift_st`` is the minimal circular
  shift ``((target_pc − current_pc + 6) mod 12) − 6`` (−6..+5, so a
  fifth move is ∓5 st circular). The planned copy bakes the shift into
  key, slot roots and note midis (render applies transpose at planning
  time) and records it in ``transpose_st``.
- Density: generic-tier densities are compressed toward the set median
  (rank-preserving band of ratio ≤1.8); hook density is preserved.
  The generic formula applies only above 14 notes/unit (explicit or
  melody-derived; unknown notes/unit does not block it).
- Register: the track's own folded centre, shifted by its transpose
  (no cross-track centroid-rank remapping, DESIGN C-03).
- Outlier: post-transpose root histogram relative to each track's
  target tonic (interval histogram), L1 distance to the previous
  fitted track > 0.8 → ``fits=False`` + reason, standalone-only (the
  planned loop is still produced by C2); outliers do not become the
  walk tail. Relative (not raw pitch-class) histograms are compared
  because adjacent neighbour keys would otherwise always differ.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from musso.schedule import Key, SegmentSchedule, Slot
from musso.transcription import NoteEvent

if TYPE_CHECKING:  # noqa: E402
    from musso.sidecar import Sidecar  # noqa: E402

__all__ = [
    "AUDIO_EXTENSIONS",
    "CAMELOT_WHEEL",
    "GENERIC_DENSITY_MAX_MIN_RATIO",
    "GENERIC_DENSITY_NOTES_PER_UNIT_CAP",
    "KEYDIST_NEAR",
    "KEYDIST_OTHER",
    "KEYDIST_SAME",
    "ORDER_BRIGHTNESS_WEIGHT",
    "ORDER_DENSITY_WEIGHT",
    "ORDER_KEY_WEIGHT",
    "OUTLIER_ROOT_HISTOGRAM_L1_THRESHOLD",
    "CollectionInput",
    "CollectionPlan",
    "PlannedTrack",
    "camelot_position",
    "circular_shift_st",
    "expand_inputs",
    "keydist",
    "neighbour_targets",
    "ordering_cost",
    "plan_collection",
    "root_histogram",
]

# Audio-only directory expansion (DESIGN Product); explicit file argv
# inputs pass through unfiltered (ffmpeg decides decodability).
AUDIO_EXTENSIONS = frozenset(
    {".aac", ".aif", ".aiff", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav"}
)

# Camelot wheel (DESIGN appendix, frozen): 12 positions, each
# (major tonic pc, relative minor tonic pc), C major = position 1.
CAMELOT_WHEEL: tuple[tuple[Key, Key], ...] = tuple(
    (Key(major_pc, "major"), Key(minor_pc, "minor"))
    for major_pc, minor_pc in (
        (0, 9),
        (7, 4),
        (2, 11),
        (9, 6),
        (4, 1),
        (11, 8),
        (6, 3),
        (1, 10),
        (8, 5),
        (3, 0),
        (10, 7),
        (5, 2),
    )
)
_CAMELOT_POSITION: dict[tuple[int, str], int] = {
    (pitch_class, mode): position
    for position, pair in enumerate(CAMELOT_WHEEL, start=1)
    for pitch_class, mode in ((pair[0].tonic_pc, "major"), (pair[1].tonic_pc, "minor"))
}

KEYDIST_SAME = 0
KEYDIST_NEAR = 1  # relative major/minor or ±1 fifth (same mode)
KEYDIST_OTHER = 12

# Ordering-cost starter weights (DESIGN C-13, uncalibrated; P0.8/V2).
ORDER_KEY_WEIGHT = 3.0
ORDER_DENSITY_WEIGHT = 1.5
ORDER_BRIGHTNESS_WEIGHT = 0.5

GENERIC_DENSITY_NOTES_PER_UNIT_CAP = 14.0  # starter, P0.8 owns
GENERIC_DENSITY_MAX_MIN_RATIO = 1.8  # starter, P0.8 owns
OUTLIER_ROOT_HISTOGRAM_L1_THRESHOLD = 0.8  # starter, P0.8 owns


def _fail(path: str, msg: str) -> ValueError:
    return ValueError(f"{path}: {msg}")


def _num(path: str, v: object, lo: float = -math.inf, hi: float = math.inf) -> None:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise _fail(path, f"must be a finite number, got {v!r}")
    if not lo <= v <= hi:
        raise _fail(path, f"must be in [{lo}, {hi}], got {v!r}")


def _int(path: str, v: object, lo: int, hi: int) -> None:
    if isinstance(v, bool) or not isinstance(v, int):
        raise _fail(path, f"must be an int, got {v!r}")
    if not lo <= v <= hi:
        raise _fail(path, f"must be in [{lo}, {hi}], got {v!r}")


def _coerce_path(value: object, path: str) -> Path | None:
    if value is None or isinstance(value, Path):
        return value
    if isinstance(value, str):
        return Path(value)
    raise _fail(path, f"must be a Path, str, or None, got {value!r}")


def camelot_position(key: Key) -> int:
    """Camelot wheel position (1..12) of ``key``."""
    return _CAMELOT_POSITION[(key.tonic_pc, key.mode)]


def keydist(a: Key, b: Key) -> int:
    """Wheel steps between keys: same 0, neighbour/relative 1, else 12."""
    if a == b:
        return KEYDIST_SAME
    pos_a, pos_b = camelot_position(a), camelot_position(b)
    if pos_a == pos_b:  # relative major/minor
        return KEYDIST_NEAR
    if a.mode == b.mode and (pos_b - pos_a) % 12 in (1, 11):  # ±1 fifth
        return KEYDIST_NEAR
    return KEYDIST_OTHER


def neighbour_targets(key: Key) -> tuple[Key, ...]:
    """Admissible walk targets from ``key``: same, relative, +fifth, −fifth."""
    position = camelot_position(key)
    same_pos = CAMELOT_WHEEL[position - 1]
    mode_index = 0 if key.mode == "major" else 1
    relative = same_pos[1 - mode_index]
    fifth_up = CAMELOT_WHEEL[position % 12][mode_index]
    fifth_down = CAMELOT_WHEEL[position - 2][mode_index]
    return (key, relative, fifth_up, fifth_down)


def circular_shift_st(current_pc: int, target_pc: int) -> int:
    """``((target_pc − current_pc + 6) mod 12) − 6``, range −6..+5."""
    _int("current_pc", current_pc, 0, 11)
    _int("target_pc", target_pc, 0, 11)
    return ((target_pc - current_pc + 6) % 12) - 6


@dataclass(frozen=True)
class CollectionInput:
    """One expanded input's planning facts (schedule + sidecar facts).

    ``generic_tier=None`` derives from the schedule (melody present =
    hook, absent = generic — contour-led tracks are indistinguishable
    schedule-only and need :meth:`from_sidecar` or an explicit flag);
    ``notes_per_unit=None`` derives from the schedule melody count
    per loop unit when present.
    """

    schedule: SegmentSchedule
    path: Path | None = None
    brightness_hz: float | None = None
    generic_tier: bool | None = None
    notes_per_unit: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.schedule, SegmentSchedule):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail("schedule", f"must be a SegmentSchedule, got {self.schedule!r}")
        object.__setattr__(self, "path", _coerce_path(self.path, "path"))
        if self.brightness_hz is not None:
            _num("brightness_hz", self.brightness_hz, 0.0)
        if self.generic_tier is not None and not isinstance(self.generic_tier, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail("generic_tier", f"must be a bool or None, got {self.generic_tier!r}")
        if self.notes_per_unit is not None:
            _num("notes_per_unit", self.notes_per_unit, 0.0)

    @property
    def is_generic(self) -> bool:
        if self.generic_tier is not None:
            return self.generic_tier
        return self.schedule.melody is None

    @property
    def effective_notes_per_unit(self) -> float | None:
        if self.notes_per_unit is not None:
            return float(self.notes_per_unit)
        if self.schedule.melody is None:
            return None
        return len(self.schedule.melody) / self.schedule.loop_repeats

    @classmethod
    def from_sidecar(
        cls,
        schedule: SegmentSchedule,
        sidecar: "Sidecar",
        *,
        path: Path | str | None = None,
        brightness_hz: float | None = None,
        generic_tier: bool | None = None,
        notes_per_unit: float | None = None,
    ) -> "CollectionInput":
        """Fill brightness/tier from the sidecar segment the schedule plans.

        The segment matching ``schedule.segment`` (start/end) supplies
        ``centroid_hz`` (brightness, when not given explicitly) and
        tier (generic bells only for ``chord-tone``; transcribed and
        contour-led tracks keep their density, contour thinning is
        R3's); explicit arguments win, otherwise schedule-derived
        defaults apply.
        """
        matched = None
        for segment in sidecar.segments:
            if (
                abs(segment.start_s - schedule.segment.start_s) < 1e-9
                and abs(segment.end_s - schedule.segment.end_s) < 1e-9
            ):
                matched = segment
                break
        if matched is not None:
            if brightness_hz is None:
                brightness_hz = matched.centroid_hz
            if generic_tier is None and matched.melody_source is not None:
                generic_tier = matched.melody_source == "chord-tone"
        return cls(
            schedule=schedule,
            path=Path(path) if isinstance(path, str) else path,
            brightness_hz=brightness_hz,
            generic_tier=generic_tier,
            notes_per_unit=notes_per_unit,
        )


@dataclass(frozen=True)
class PlannedTrack:
    """One planned track: transposed schedule copy + walk/outlier facts."""

    input_index: int
    path: Path | None
    schedule: SegmentSchedule
    source_key: Key
    target_key: Key
    shift_st: int
    fits: bool
    reason: str | None = None

    def __post_init__(self) -> None:
        _int("input_index", self.input_index, 0, 1 << 62)
        object.__setattr__(self, "path", _coerce_path(self.path, "path"))
        if not isinstance(self.schedule, SegmentSchedule):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail("schedule", f"must be a SegmentSchedule, got {self.schedule!r}")
        self.source_key.validate("source_key")
        self.target_key.validate("target_key")
        _int("shift_st", self.shift_st, -6, 5)
        if self.target_key.tonic_pc != (self.source_key.tonic_pc + self.shift_st) % 12:
            raise _fail(
                "target_key.tonic_pc",
                f"inconsistent with source_key + shift_st ({self.shift_st})",
            )
        if self.schedule.key != self.target_key:
            raise _fail("schedule.key", "must equal target_key on the planned copy")
        if not isinstance(self.fits, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail("fits", f"must be a bool, got {self.fits!r}")
        if self.fits and self.reason is not None:
            raise _fail("reason", "must be None when fits is True")
        if not self.fits and not (isinstance(self.reason, str) and self.reason):
            raise _fail("reason", "must be a non-empty str when fits is False")


@dataclass(frozen=True)
class CollectionPlan:
    """Planned tracks in play order; anchor (input 0) is first."""

    tracks: tuple[PlannedTrack, ...]

    def __post_init__(self) -> None:
        if not self.tracks:
            raise _fail("tracks", "must be non-empty")
        for i, track in enumerate(self.tracks):
            if not isinstance(track, PlannedTrack):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise _fail(f"tracks[{i}]", f"must be a PlannedTrack, got {track!r}")
        indices = [track.input_index for track in self.tracks]
        if sorted(indices) != list(range(len(self.tracks))):
            raise _fail("tracks", "input_index values must be a permutation of 0..n-1")
        if self.tracks[0].input_index != 0:
            raise _fail("tracks[0].input_index", "anchor (first input) must be first")

    @property
    def anchor(self) -> PlannedTrack:
        return self.tracks[0]

    @property
    def master_tracks(self) -> tuple[PlannedTrack, ...]:
        """Fitted tracks in play order (the master timeline, C2)."""
        return tuple(track for track in self.tracks if track.fits)

    @property
    def master_ready(self) -> bool:
        """Master needs ≥2 fitted tracks (DESIGN §10); loops always planned."""
        return len(self.master_tracks) >= 2


def expand_inputs(inputs: Sequence[str | Path]) -> tuple[Path, ...]:
    """Expand argv inputs in order; dirs alpha-sorted inline, audio only.

    Directory entries are direct files (non-recursive) whose suffix is
    in :data:`AUDIO_EXTENSIONS`, sorted by name. Explicit file inputs
    pass through regardless of suffix. Metadata listing only — no
    audio is read.
    """
    out: list[Path] = []
    for i, raw in enumerate(inputs):
        if not isinstance(raw, str | Path):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail(f"inputs[{i}]", f"must be a str or Path, got {raw!r}")
        path = Path(raw)
        if path.is_dir():
            entries = [
                child
                for child in path.iterdir()
                if child.is_file() and child.suffix.lower() in AUDIO_EXTENSIONS
            ]
            out.extend(sorted(entries, key=lambda child: child.name))
        elif path.is_file():
            out.append(path)
        else:
            raise _fail(
                f"inputs[{i}]",
                f"input does not exist or is not a file/directory: {path}",
            )
    return tuple(out)


def ordering_cost(a: CollectionInput, b: CollectionInput) -> float:
    """Starter pair cost (DESIGN C-13); symmetric, ΔLUFS excluded."""
    key_part = ORDER_KEY_WEIGHT * keydist(a.schedule.key, b.schedule.key)
    density_part = (
        ORDER_DENSITY_WEIGHT * abs(a.schedule.density_target - b.schedule.density_target) / 3.0
    )
    if a.brightness_hz is None or b.brightness_hz is None:
        brightness_part = 0.0
    else:
        brightness_part = ORDER_BRIGHTNESS_WEIGHT * abs(a.brightness_hz - b.brightness_hz) / 1000.0
    return key_part + density_part + brightness_part


def root_histogram(schedule: SegmentSchedule, *, shift_st: int = 0) -> tuple[float, ...]:
    """Normalised slot-root histogram (12 pcs), weighted by slot bars."""
    _int("shift_st", shift_st, -48, 48)
    counts = [0.0] * 12
    total = 0.0
    for slot in schedule.slots:
        counts[(slot.root_pc + shift_st) % 12] += slot.dur_bars
        total += slot.dur_bars
    return tuple(count / total for count in counts)


def _relative_root_histogram(schedule: SegmentSchedule, tonic_pc: int) -> tuple[float, ...]:
    hist = root_histogram(schedule)
    return tuple(hist[(tonic_pc + rel) % 12] for rel in range(12))


def _cost_matrix(inputs: Sequence[CollectionInput]) -> list[list[float]]:
    n = len(inputs)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            matrix[i][j] = matrix[j][i] = ordering_cost(inputs[i], inputs[j])
    return matrix


def _greedy_order(matrix: list[list[float]]) -> list[int]:
    remaining = set(range(1, len(matrix)))
    order = [0]
    current = 0
    while remaining:
        current = min(remaining, key=lambda idx: (matrix[current][idx], idx))
        order.append(current)
        remaining.discard(current)
    return order


def _two_opt(order: list[int], matrix: list[list[float]]) -> list[int]:
    """Best-improvement 2-opt on the path; position 0 (anchor) never moves."""
    n = len(order)

    def edge(i: int, j: int) -> float:
        return matrix[order[i]][order[j]]

    improved = True
    while improved:
        improved = False
        best_delta, best_pair = -1e-12, None
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                delta = edge(i - 1, j) - edge(i - 1, i)
                if j + 1 < n:
                    delta += edge(i, j + 1) - edge(j, j + 1)
                if delta < best_delta:
                    best_delta, best_pair = delta, (i, j)
        if best_pair is not None:
            i, j = best_pair
            order[i : j + 1] = reversed(order[i : j + 1])
            improved = True
    return order


def _compressed_densities(inputs: Sequence[CollectionInput]) -> tuple[float, ...]:
    densities = [item.schedule.density_target for item in inputs]
    centre = float(median(densities))
    if centre <= 0.0:
        return tuple(densities)
    band = math.sqrt(GENERIC_DENSITY_MAX_MIN_RATIO)
    lo, hi = centre / band, min(1.0, centre * band)
    out: list[float] = []
    for item, density in zip(inputs, densities, strict=True):
        notes = item.effective_notes_per_unit
        eligible = item.is_generic and (notes is None or notes > GENERIC_DENSITY_NOTES_PER_UNIT_CAP)
        out.append(min(max(density, lo), hi) if eligible else density)
    return tuple(out)


def _choose_target(tail: Key, source: Key) -> Key:
    def score(candidate: Key) -> tuple[int, int, int, int, int]:
        return (
            abs(circular_shift_st(source.tonic_pc, candidate.tonic_pc)),
            keydist(source, candidate),
            0 if candidate.mode == source.mode else 1,
            candidate.tonic_pc,
            0 if candidate.mode == "major" else 1,
        )

    return min(neighbour_targets(tail), key=score)


def _shifted_notes(
    notes: tuple[NoteEvent, ...] | None, shift_st: int, path: str
) -> tuple[NoteEvent, ...] | None:
    if notes is None:
        return None
    out: list[NoteEvent] = []
    for i, note in enumerate(notes):
        midi = note.midi + shift_st
        if not 0 <= midi <= 127:
            raise _fail(f"{path}[{i}].midi", f"transposed midi {midi} out of range 0..127")
        out.append(NoteEvent(note.start, note.duration, midi, note.confidence))
    return tuple(out)


def _transposed_schedule(
    schedule: SegmentSchedule,
    *,
    target: Key,
    shift_st: int,
    density_target: float,
    path: str,
) -> SegmentSchedule:
    register = schedule.register_centre + shift_st
    if not 0.0 <= register <= 127.0:
        raise _fail(f"{path}.register_centre", f"transposed register {register} out of range")
    slots = tuple(
        Slot(
            slot.start_bar,
            slot.dur_bars,
            (slot.root_pc + shift_st) % 12,
            slot.quality,
            slot.extensions,
        )
        for slot in schedule.slots
    )
    return replace(
        schedule,
        key=target,
        slots=slots,
        melody=_shifted_notes(schedule.melody, shift_st, f"{path}.melody"),
        bassline=_shifted_notes(schedule.bassline, shift_st, f"{path}.bassline"),
        bells=_shifted_notes(schedule.bells, shift_st, f"{path}.bells"),
        density_target=density_target,
        register_centre=register,
        transpose_st=schedule.transpose_st + shift_st,
    )


def plan_collection(inputs: Sequence[CollectionInput]) -> CollectionPlan:
    """Plan a collection from expanded inputs in argv order (anchor first).

    Pure: inputs are not mutated; planned copies carry the walk
    transpose, compressed generic density and the unchanged own
    (transposed) register centre. See the module docstring for the
    ordering, walk, density and outlier rules.
    """
    if not inputs:
        raise _fail("inputs", "must be non-empty")
    for i, item in enumerate(inputs):
        if not isinstance(item, CollectionInput):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail(f"inputs[{i}]", f"must be a CollectionInput, got {item!r}")

    matrix = _cost_matrix(inputs)
    order = _two_opt(_greedy_order(matrix), matrix)
    densities = _compressed_densities(inputs)

    planned: list[PlannedTrack] = []
    tail_key = inputs[order[0]].schedule.key
    tail_hist = _relative_root_histogram(inputs[order[0]].schedule, tail_key.tonic_pc)
    for position, index in enumerate(order):
        item = inputs[index]
        source_key = item.schedule.key
        if position == 0:
            target_key, shift_st = source_key, 0
        else:
            target_key = _choose_target(tail_key, source_key)
            shift_st = circular_shift_st(source_key.tonic_pc, target_key.tonic_pc)
        schedule = _transposed_schedule(
            item.schedule,
            target=target_key,
            shift_st=shift_st,
            density_target=densities[index],
            path=f"inputs[{index}].schedule",
        )
        hist = _relative_root_histogram(schedule, target_key.tonic_pc)
        if position == 0:
            fits, reason = True, None
        else:
            distance = sum(abs(a - b) for a, b in zip(hist, tail_hist, strict=True))
            fits = distance <= OUTLIER_ROOT_HISTOGRAM_L1_THRESHOLD
            reason = (
                None
                if fits
                else (
                    f"root-histogram L1 distance {distance:.3f} > "
                    f"{OUTLIER_ROOT_HISTOGRAM_L1_THRESHOLD} vs previous fitted track; "
                    "standalone only"
                )
            )
        planned.append(
            PlannedTrack(
                input_index=index,
                path=item.path,
                schedule=schedule,
                source_key=source_key,
                target_key=target_key,
                shift_st=shift_st,
                fits=fits,
                reason=reason,
            )
        )
        if fits:
            tail_key, tail_hist = target_key, hist
    return CollectionPlan(tuple(planned))
