"""Minimal sidecar schema v0 + atomic persistence (F4, issue #12).

The sidecar is the sole schema owner for per-track cached analysis. It
lives in the XDG cache keyed by PCM hash:
``<cache_dir>/by-pcm-hash/<pcm_hash>.json`` (see :mod:`musso.cache`).

Schema v0 carries ONLY fields later stages read (DESIGN C-29): ``schema``,
``stage_versions`` (one key per substage — ``core``, ``analysis``,
``segment_stats``, ``transcription`` — bumped independently, so a
transcription bump never invalidates analysis results and vice versa),
``pcm_hash``, ``duration_s``, decode ``peaks`` inline, ``segments[]`` and
``chosen`` defaults. Field additions are owned by #13/F4b (registry below).

Field registry (F4b/#13; machine-readable source is ``FIELD_REGISTRY``
below, mirrored as a table in ``docs/DESIGN.md`` appendix "Sidecar field
registry"). Fields are added ONLY by their owning task updating this
registry in the same change (``FIELD_REGISTRY`` + docstring table +
DESIGN appendix together):

    field               owning task     stage_version key
    ------------------  --------------  -----------------
    schema              F4 (#12)        core
    stage_versions      F4 (#12)        core
    pcm_hash            F3 (#11)        core
    duration_s          F3 (#11)        core
    peaks               F3 (#11)        core
    segments            A2 (#16)        analysis
    segments.start_s    A2 (#16)        analysis
    segments.end_s      A2 (#16)        analysis
    segments.source     A2 (#16)        analysis
    segments.centroid_hz A1 (#14)       analysis
    tuning_cents        A3 (#17)        analysis
    tonic               A3 (#17)        analysis
    segments.score      A2 (#16)        analysis
    segments.edge       A2 (#16)        analysis
    segments.tempo_bpm  A4 (#18)        analysis
    segments.bar_phase_s A4 (#18)       analysis
    segments.unit_bars  A4 (#18)        analysis
    segments.tempo_confidence A4 (#18)  analysis
    segments.tempo_alternates_bpm A4 (#18) analysis
    segments.tempo_source A4b (#20)     analysis
    segments.flux_tempo_bpm A4b (#20)   analysis
    segments.notes_tempo_bpm A4b (#20)  analysis
    segments.pc_hist    A5 (#19)        segment_stats
    segments.bass_root_hints A5 (#19)   segment_stats
    segments.bassline   A5 (#19)        segment_stats
    segments.percussion A7 (post-v1)    segment_stats
    segments.slot_weights A5 (#19)      segment_stats
    segments.slot_energy A5 (#19)       segment_stats
    segments.melody_confidence T2.6 (#28) transcription
    segments.contour_f0_hz T2.6 (#28)   transcription
    segments.contour_voiced T2.6 (#28)  transcription
    segments.melody_source A6 (#22)     segment_stats
    segments.harmony_source A6 (#22)    segment_stats
    segments.rung           A6 (#22)    segment_stats
    segments.contour_voiced_fraction A6 (#22) segment_stats
    segments.tonic_margin   A6 (#22)    segment_stats
    segments.bass_hint_agreement A6 (#22) segment_stats
    segments.tuning_offset  A6 (#22)    segment_stats
    segments.low_tempo_confidence A6 (#22) segment_stats
    chosen              R1 (#42)        core

``stage_versions`` itself is the registered field; its subkeys are
``STAGE_VERSION_KEYS`` (``core``, ``analysis``, ``segment_stats``,
``transcription``), not separate registry fields. Nested segment fields
use dotted names (``segments.start_s`` etc.). ``segments.source``:
user-appended records use the same field with ``source="user"``.
``segments.centroid_hz`` (registered by A1/#14): per-candidate mean
spectral centroid in Hz, written by A2 by averaging A1's per-frame
centroid over the candidate window; ``None`` when not yet computed
(old files without the key load as ``None``). ``tuning_cents`` and
``tonic`` (registered by A3/#17, analysis stage): the whole-track
tuning offset in cents (signed distance to the nearest semitone
grid, hence in [-50, 50]) and the KS whole-track tonic estimate.
Both are ``None`` when A3 has not run or could not define them
(silence/empty input); files predating A3 load as ``None``. Like
``stage_versions``, ``tonic`` itself is the registered field; its
subkeys -- ``tonic_pc``, ``mode``, ``top2`` (two
``{tonic_pc, mode, correlation}`` candidates, best first) and
``margin`` (top1 minus top2 correlation) -- are not separate
registry fields.
(old files without the key load as ``None``).
``segments.score`` / ``segments.edge`` (registered by A2/#16):
per-candidate recurrence score and first/last-7% edge flag written by
A2's candidate search; ``None`` / ``False`` when not computed (old
files without the keys load as ``None`` / ``False``).
``segments.tempo_bpm`` / ``bar_phase_s`` / ``unit_bars`` /
``tempo_confidence`` / ``tempo_alternates_bpm`` (registered by
A4/#18): the segment-local tempo + bar grid from
:func:`musso.analysis.estimate_tempo` run on that segment —
``bar_phase_s`` is relative to the segment start (``start_s``),
``unit_bars`` is 4 (8 when confidence is low; the no-periodicity
fallback is 100 bpm / 4 bars / low confidence), ``tempo_confidence``
is in ``[0, 1]`` and ``tempo_alternates_bpm`` lists octave-alternate
tempi. All ``None`` / ``[]`` when not yet computed (old files without
the keys load as ``None`` / ``[]``).
``segments.tempo_source`` / ``flux_tempo_bpm`` / ``notes_tempo_bpm``
(registered by A4b/#20): refinement provenance written by
:func:`musso.analysis.store_refined_tempo` -- which estimate won
(``"flux"`` = A4 flux, ``"notes"`` = note-onset refinement replacing
tempo/unit/phase) and both candidate tempi (``notes_tempo_bpm`` is
``None`` when no notes estimate existed). All ``None`` when A4b has
not run (old files without the keys load as ``None``).
``segments.pc_hist`` / ``bass_root_hints`` / ``bassline`` /
``slot_weights`` / ``slot_energy`` (registered by A5/#19,
``segment_stats`` stage): segment-local stats from
:func:`musso.analysis.segment_stats` — tuning-shifted PC histogram
(12 values), per-half-bar bass-root PC hints (``null`` when silent;
R1 merges these into bar slots), extracted bassline
``[[start_s, duration_s, midi], ...]``, and per-bar-slot
change-strength weights / mean posteriorgram energy. All ``None``
when not yet computed (old files without the keys load as ``None``).
``segments.melody_confidence`` / ``segments.contour_f0_hz`` /
``segments.contour_voiced`` (registered by T2.6/#28, transcription
stage): per-segment melody confidence in [0, 1]
(:func:`musso.transcription.melody_confidence`) and the persisted BP
contour head (:func:`musso.transcription.contour_to_sidecar`) — f0
per frame rounded to 1 decimal Hz plus a voiced flag per frame
(~86 fps x 32 s ~ 2.8k values per list). The stage key is
``transcription``, not ``segment_stats``: both fields are direct
products of the BP transcription stage (T2.6 consumes
``Transcription`` output), so bumping ``transcription`` invalidates
exactly them; ``segment_stats`` is A5/#19's stage, which derives
statistics FROM the posteriorgram later and does not own the raw
contour or its confidence. ``melody_confidence`` is ``None``, and
the contour pair ``None``, when T2.6 has not run (old files without
the keys load as ``None``); the contour pair is both-or-neither
with equal lengths.
``segments.melody_source`` / ``harmony_source`` / ``rung`` and the
raw-score/flag snapshots ``contour_voiced_fraction`` /
``tonic_margin`` / ``bass_hint_agreement`` / ``tuning_offset`` /
``low_tempo_confidence`` (registered by A6/#22, ``segment_stats``
stage): the 2-D confidence grid output from
:func:`musso.analysis.confidence_grid`. The stage key is
``segment_stats``, not ``analysis``: like A5 the grid is a
segment-local derivation FROM already-stored upstream products
(T2.6 confidence/contour, A3 tonic margin, A5 bass hints), so
bumping ``segment_stats`` invalidates exactly it, while bumping
``analysis`` would needlessly discard whole-track A1-A4 work and
bumping ``transcription`` would discard the BP products the grid
merely reads. Vocabularies: melody_source in {transcribed,
contour, chord-tone}, harmony_source in {fitted, detected, drone},
rung in {L2, L1, L0}; raw scores are None when their upstream
stage has not run. ``tuning_offset`` / ``low_tempo_confidence``
are grid-time flag snapshots (defaults False on old files); the
edge flag snapshot stays in the pre-existing ``segments.edge``
(A2) and the raw melody score in ``segments.melody_confidence``
(T2.6) -- A6 duplicates neither.

Segments are append-only records keyed, with the sidecar-level
``pcm_hash``, by ``(pcm_hash, start_s, end_s, source)``: a future GUI's
user-dragged subsegment APPENDS a new record flagged ``source="user"``
(via :func:`append_segment`) and never overwrites whole-track results —
no cache collisions.

No migration framework: a schema mismatch or invalid file is discarded
and recomputed. :func:`load_or_discard` is the caller-facing trigger —
it returns ``None`` and warns on stderr. Beside-source sidecars are out
of scope.

All validation failures raise :class:`SidecarValidationError` (a
``ValueError``) with field-path messages (``sidecar.peaks[3][1]: ...``).
NaN/Inf are rejected everywhere: as JSON tokens on load, and as float
values on validate/dump (``allow_nan=False``).
"""

import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO, cast

from musso.cache import by_pcm_hash_dir, cache_dir

__all__ = [
    "FIELD_REGISTRY",
    "SCHEMA_VERSION",
    "STAGE_VERSION_KEYS",
    "Segment",
    "Sidecar",
    "SidecarValidationError",
    "Tonic",
    "TonicCandidate",
    "append_segment",
    "load",
    "load_for_hash",
    "load_or_discard",
    "save",
    "sidecar_path",
    "validate",
]

SCHEMA_VERSION = 0
STAGE_VERSION_KEYS: tuple[str, ...] = (
    "core",
    "analysis",
    "segment_stats",
    "transcription",
)

_SIDECAR_FIELDS = frozenset(
    {
        "schema",
        "stage_versions",
        "pcm_hash",
        "duration_s",
        "peaks",
        "segments",
        "chosen",
        "tuning_cents",
        "tonic",
    }
)
_TONIC_MODES = frozenset({"major", "minor"})
_TEMPO_SOURCES = frozenset({"flux", "notes"})
_MELODY_SOURCES = frozenset({"transcribed", "contour", "chord-tone"})
_HARMONY_SOURCES = frozenset({"fitted", "detected", "drone"})
_RUNGS = frozenset({"L2", "L1", "L0"})
_PERC_KINDS = frozenset({"low", "mid", "high"})
_SEGMENT_FIELDS = frozenset(
    {
        "start_s",
        "end_s",
        "source",
        "centroid_hz",
        "score",
        "edge",
        "tempo_bpm",
        "bar_phase_s",
        "unit_bars",
        "tempo_confidence",
        "tempo_alternates_bpm",
        "tempo_source",
        "flux_tempo_bpm",
        "notes_tempo_bpm",
        "pc_hist",
        "bass_root_hints",
        "bassline",
        "percussion",
        "slot_weights",
        "slot_energy",
        "melody_confidence",
        "contour_f0_hz",
        "contour_voiced",
        "melody_source",
        "harmony_source",
        "rung",
        "contour_voiced_fraction",
        "tonic_margin",
        "bass_hint_agreement",
        "tuning_offset",
        "low_tempo_confidence",
    }
)

# Single machine-readable source for the field registry (see module
# docstring table / DESIGN appendix): field -> (owning task, stage_version key).
# Fields are added ONLY by their owning task updating this registry in
# the same change.
FIELD_REGISTRY: dict[str, tuple[str, str]] = {
    "schema": ("F4 (#12)", "core"),
    "stage_versions": ("F4 (#12)", "core"),
    "pcm_hash": ("F3 (#11)", "core"),
    "duration_s": ("F3 (#11)", "core"),
    "peaks": ("F3 (#11)", "core"),
    "segments": ("A2 (#16)", "analysis"),
    "segments.start_s": ("A2 (#16)", "analysis"),
    "segments.end_s": ("A2 (#16)", "analysis"),
    "segments.source": ("A2 (#16)", "analysis"),
    "segments.centroid_hz": ("A1 (#14)", "analysis"),
    "tuning_cents": ("A3 (#17)", "analysis"),
    "tonic": ("A3 (#17)", "analysis"),
    "segments.score": ("A2 (#16)", "analysis"),
    "segments.edge": ("A2 (#16)", "analysis"),
    "segments.tempo_bpm": ("A4 (#18)", "analysis"),
    "segments.bar_phase_s": ("A4 (#18)", "analysis"),
    "segments.unit_bars": ("A4 (#18)", "analysis"),
    "segments.tempo_confidence": ("A4 (#18)", "analysis"),
    "segments.tempo_alternates_bpm": ("A4 (#18)", "analysis"),
    "segments.tempo_source": ("A4b (#20)", "analysis"),
    "segments.flux_tempo_bpm": ("A4b (#20)", "analysis"),
    "segments.notes_tempo_bpm": ("A4b (#20)", "analysis"),
    "segments.pc_hist": ("A5 (#19)", "segment_stats"),
    "segments.bass_root_hints": ("A5 (#19)", "segment_stats"),
    "segments.bassline": ("A5 (#19)", "segment_stats"),
    "segments.percussion": ("A7 (post-v1 source-cue)", "segment_stats"),
    "segments.slot_weights": ("A5 (#19)", "segment_stats"),
    "segments.slot_energy": ("A5 (#19)", "segment_stats"),
    "segments.melody_confidence": ("T2.6 (#28)", "transcription"),
    "segments.contour_f0_hz": ("T2.6 (#28)", "transcription"),
    "segments.contour_voiced": ("T2.6 (#28)", "transcription"),
    "segments.melody_source": ("A6 (#22)", "segment_stats"),
    "segments.harmony_source": ("A6 (#22)", "segment_stats"),
    "segments.rung": ("A6 (#22)", "segment_stats"),
    "segments.contour_voiced_fraction": ("A6 (#22)", "segment_stats"),
    "segments.tonic_margin": ("A6 (#22)", "segment_stats"),
    "segments.bass_hint_agreement": ("A6 (#22)", "segment_stats"),
    "segments.tuning_offset": ("A6 (#22)", "segment_stats"),
    "segments.low_tempo_confidence": ("A6 (#22)", "segment_stats"),
    "chosen": ("R1 (#42)", "core"),
}


class SidecarValidationError(ValueError):
    """Sidecar data failed validation (message carries a field path)."""


def _fail(path: str, message: str) -> SidecarValidationError:
    return SidecarValidationError(f"{path}: {message}")


def _check_number(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(path, f"expected a finite number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise _fail(path, "non-finite number (NaN/Inf not allowed)")
    return result


def _check_str(value: object, path: str) -> str:
    if not isinstance(value, str):
        raise _fail(path, f"expected a string, got {type(value).__name__}")
    if value == "":
        raise _fail(path, "expected a non-empty string")
    return value


def _check_hash_name(value: object, path: str) -> str:
    text = _check_str(value, path)
    if "/" in text or "\\" in text or ".." in text or "\x00" in text:
        raise _fail(
            path,
            f"invalid pcm_hash {text!r}: must be a bare hash name without path separators",
        )
    return text


def _check_tonic_pc(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(path, f"expected int pitch class, got {type(value).__name__}")
    if not 0 <= value <= 11:
        raise _fail(path, f"pitch class {value} out of range 0..11")
    return value


def _check_tonic_mode(value: object, path: str) -> str:
    mode = _check_str(value, path)
    if mode not in _TONIC_MODES:
        raise _fail(path, f"mode {mode!r} must be 'major' or 'minor'")
    return mode


def _check_correlation(value: object, path: str) -> float:
    correlation = _check_number(value, path)
    if not -1.0 <= correlation <= 1.0:
        raise _fail(path, f"correlation {correlation} out of range [-1, 1]")
    return correlation


def _check_nonneg_float_list(value: object, path: str) -> list[float]:
    if not isinstance(value, (list, tuple)):
        raise _fail(path, f"expected list, got {type(value).__name__}")
    items = cast("tuple[object, ...] | list[object]", value)
    out: list[float] = []
    for index, item in enumerate(items):
        checked = _check_number(item, f"{path}[{index}]")
        if checked < 0.0:
            raise _fail(f"{path}[{index}]", "negative value")
        out.append(checked)
    return out


def _check_pc_hist(value: object, path: str) -> list[float]:
    checked = _check_nonneg_float_list(value, path)
    if len(checked) != 12:
        raise _fail(path, f"pc_hist must have 12 values, got {len(checked)}")
    return checked


def _check_bass_hints(value: object, path: str) -> list[int | None]:
    if not isinstance(value, (list, tuple)):
        raise _fail(path, f"expected list, got {type(value).__name__}")
    items = cast("tuple[object, ...] | list[object]", value)
    out: list[int | None] = []
    for index, item in enumerate(items):
        if item is None:
            out.append(None)
            continue
        out.append(_check_tonic_pc(item, f"{path}[{index}]"))
    return out


def _check_bassline(value: object, path: str) -> list[list[float | int]]:
    if not isinstance(value, (list, tuple)):
        raise _fail(path, f"expected list, got {type(value).__name__}")
    rows = cast("tuple[object, ...] | list[object]", value)
    out: list[list[float | int]] = []
    for index, row in enumerate(rows):
        row_path = f"{path}[{index}]"
        if not isinstance(row, (list, tuple)):
            raise _fail(row_path, "expected [start_s, duration_s, midi] triple")
        triple = cast("tuple[object, ...] | list[object]", row)
        if len(triple) != 3:
            raise _fail(row_path, "expected [start_s, duration_s, midi] triple")
        start = _check_number(triple[0], f"{row_path}[0]")
        duration = _check_number(triple[1], f"{row_path}[1]")
        midi_obj: object = triple[2]
        if isinstance(midi_obj, bool) or not isinstance(midi_obj, int):
            raise _fail(f"{row_path}[2]", f"expected int midi, got {type(midi_obj).__name__}")
        if start < 0.0:
            raise _fail(f"{row_path}[0]", "negative start_s")
        if duration <= 0.0:
            raise _fail(f"{row_path}[1]", "duration_s must be positive")
        if not 0 <= midi_obj <= 127:
            raise _fail(f"{row_path}[2]", "midi out of range 0..127")
        out.append([start, duration, midi_obj])
    return out


def _check_percussion(value: object, path: str) -> list[list[float | str]]:
    """Validate A7 rows ``[start_s, kind, velocity]``; return clean copies."""
    if not isinstance(value, (list, tuple)):
        raise _fail(path, f"expected list, got {type(value).__name__}")
    rows = cast("tuple[object, ...] | list[object]", value)
    out: list[list[float | str]] = []
    for index, row in enumerate(rows):
        row_path = f"{path}[{index}]"
        if not isinstance(row, (list, tuple)):
            raise _fail(row_path, "expected [start_s, kind, velocity] triple")
        triple = cast("tuple[object, ...] | list[object]", row)
        if len(triple) != 3:
            raise _fail(row_path, "expected [start_s, kind, velocity] triple")
        start = _check_number(triple[0], f"{row_path}[0]")
        if start < 0.0:
            raise _fail(f"{row_path}[0]", "negative start_s")
        kind = _check_str(triple[1], f"{row_path}[1]")
        if kind not in _PERC_KINDS:
            raise _fail(f"{row_path}[1]", f"must be one of {sorted(_PERC_KINDS)}, got {kind!r}")
        velocity = _check_number(triple[2], f"{row_path}[2]")
        if not 0.0 <= velocity <= 1.0:
            raise _fail(f"{row_path}[2]", "velocity outside [0, 1]")
        out.append([start, kind, velocity])
    return out


def _check_json_value(value: object, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _fail(path, "non-finite number (NaN/Inf not allowed)")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(cast("tuple[object, ...] | list[object]", value)):
            _check_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in cast(dict[object, object], value).items():
            if not isinstance(key, str):
                raise _fail(path, "object keys must be strings")
            _check_json_value(item, f"{path}.{key}")
        return
    raise _fail(path, f"unsupported JSON value type {type(value).__name__}")


def _validate_segment_contour(
    f0_obj: object, voiced_obj: object, base: str
) -> tuple[list[float], list[bool]]:
    """Validate a T2.6 contour pair; return clean list copies."""
    if not isinstance(f0_obj, (list, tuple)):
        raise _fail(f"{base}.contour_f0_hz", f"expected list, got {type(f0_obj).__name__}")
    if not isinstance(voiced_obj, (list, tuple)):
        raise _fail(f"{base}.contour_voiced", f"expected list, got {type(voiced_obj).__name__}")
    f0_items = cast("tuple[object, ...] | list[object]", f0_obj)
    voiced_items = cast("tuple[object, ...] | list[object]", voiced_obj)
    if len(f0_items) != len(voiced_items):
        raise _fail(
            base,
            f"contour_f0_hz/contour_voiced length mismatch: {len(f0_items)} != {len(voiced_items)}",
        )
    f0_hz: list[float] = []
    for index, value in enumerate(f0_items):
        number = _check_number(value, f"{base}.contour_f0_hz[{index}]")
        if number < 0.0:
            raise _fail(f"{base}.contour_f0_hz[{index}]", "negative contour f0")
        f0_hz.append(number)
    voiced: list[bool] = []
    for index, value in enumerate(voiced_items):
        if not isinstance(value, bool):
            raise _fail(
                f"{base}.contour_voiced[{index}]",
                f"expected bool, got {type(value).__name__}",
            )
        voiced.append(value)
    return (f0_hz, voiced)


def _default_stage_versions() -> dict[str, str]:
    return {key: "0" for key in STAGE_VERSION_KEYS}


def _empty_tempos() -> list[float]:
    return []


@dataclass
class Segment:
    """One segment record inside a sidecar.

    Keyed (with the sidecar-level ``pcm_hash``) by
    ``(pcm_hash, start_s, end_s, source)``. ``source`` is ``"auto"`` for
    engine-found segments, ``"user"`` for future-GUI user-dragged ones.
    """

    start_s: float
    end_s: float
    source: str = "auto"
    centroid_hz: float | None = None
    score: float | None = None
    edge: bool = False
    # A4 (#18) segment-local tempo/bar grid; None/[] until computed.
    tempo_bpm: float | None = None
    bar_phase_s: float | None = None
    unit_bars: int | None = None
    tempo_confidence: float | None = None
    tempo_alternates_bpm: list[float] = field(default_factory=_empty_tempos)
    # A4b (#20) refinement provenance; None until refinement ran.
    tempo_source: str | None = None
    flux_tempo_bpm: float | None = None
    notes_tempo_bpm: float | None = None
    # A5 (#19) segment stats; None until computed.
    pc_hist: list[float] | None = None
    bass_root_hints: list[int | None] | None = None
    bassline: list[list[float | int]] | None = None
    # A7 (post-v1 source-cue) percussion cues; None until computed.
    percussion: list[list[float | str]] | None = None
    slot_weights: list[float] | None = None
    slot_energy: list[float] | None = None
    # T2.6 (#28) BP-transcription products; None until computed. The
    # contour pair is both-or-neither (see module docstring).
    melody_confidence: float | None = None
    contour_f0_hz: list[float] | None = None
    contour_voiced: list[bool] | None = None
    # A6 (#22) 2-D confidence grid; None/False until computed.
    melody_source: str | None = None
    harmony_source: str | None = None
    rung: str | None = None
    contour_voiced_fraction: float | None = None
    tonic_margin: float | None = None
    bass_hint_agreement: float | None = None
    tuning_offset: bool = False
    low_tempo_confidence: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "start_s": self.start_s,
            "end_s": self.end_s,
            "source": self.source,
            "centroid_hz": self.centroid_hz,
            "score": self.score,
            "edge": self.edge,
            "tempo_bpm": self.tempo_bpm,
            "bar_phase_s": self.bar_phase_s,
            "unit_bars": self.unit_bars,
            "tempo_confidence": self.tempo_confidence,
            "tempo_alternates_bpm": list(self.tempo_alternates_bpm),
            "tempo_source": self.tempo_source,
            "flux_tempo_bpm": self.flux_tempo_bpm,
            "notes_tempo_bpm": self.notes_tempo_bpm,
            "pc_hist": list(self.pc_hist) if self.pc_hist is not None else None,
            "bass_root_hints": (
                list(self.bass_root_hints) if self.bass_root_hints is not None else None
            ),
            "bassline": (
                [list(row) for row in self.bassline] if self.bassline is not None else None
            ),
            "percussion": (
                [list(row) for row in self.percussion] if self.percussion is not None else None
            ),
            "slot_weights": (list(self.slot_weights) if self.slot_weights is not None else None),
            "slot_energy": list(self.slot_energy) if self.slot_energy is not None else None,
            "melody_confidence": self.melody_confidence,
            "contour_f0_hz": (list(self.contour_f0_hz) if self.contour_f0_hz is not None else None),
            "contour_voiced": (
                list(self.contour_voiced) if self.contour_voiced is not None else None
            ),
            "melody_source": self.melody_source,
            "harmony_source": self.harmony_source,
            "rung": self.rung,
            "contour_voiced_fraction": self.contour_voiced_fraction,
            "tonic_margin": self.tonic_margin,
            "bass_hint_agreement": self.bass_hint_agreement,
            "tuning_offset": self.tuning_offset,
            "low_tempo_confidence": self.low_tempo_confidence,
        }


@dataclass
class TonicCandidate:
    """One KS tonic candidate (A3/#17): pitch class, mode, correlation."""

    tonic_pc: int
    mode: str
    correlation: float

    def to_dict(self) -> dict[str, object]:
        return {
            "tonic_pc": self.tonic_pc,
            "mode": self.mode,
            "correlation": self.correlation,
        }


@dataclass
class Tonic:
    """Whole-track tonic estimate (A3/#17) stored under ``tonic``.

    ``top2`` holds the best two KS candidates, best first; the
    top-level ``tonic_pc``/``mode`` duplicate ``top2[0]`` and
    ``margin`` is top1 minus top2 correlation.
    """

    tonic_pc: int
    mode: str
    top2: tuple[TonicCandidate, TonicCandidate]
    margin: float

    def to_dict(self) -> dict[str, object]:
        return {
            "tonic_pc": self.tonic_pc,
            "mode": self.mode,
            "top2": [candidate.to_dict() for candidate in self.top2],
            "margin": self.margin,
        }


def _validate_tonic(value: object, path: str) -> Tonic:
    """Validate a :class:`Tonic` held in an ``object`` view; return a clean copy."""
    if not isinstance(value, Tonic):
        raise _fail(path, f"expected Tonic, got {type(value).__name__}")
    tonic_pc = _check_tonic_pc(cast(object, value.tonic_pc), f"{path}.tonic_pc")
    mode = _check_tonic_mode(cast(object, value.mode), f"{path}.mode")
    raw_top2: object = cast(object, value.top2)
    if not isinstance(raw_top2, (list, tuple)):
        raise _fail(f"{path}.top2", "expected exactly two candidates")
    top2_items = cast("tuple[object, ...] | list[object]", raw_top2)
    if len(top2_items) != 2:
        raise _fail(f"{path}.top2", "expected exactly two candidates")
    candidates: list[TonicCandidate] = []
    for index, item in enumerate(top2_items):
        item_path = f"{path}.top2[{index}]"
        if not isinstance(item, TonicCandidate):
            raise _fail(item_path, f"expected TonicCandidate, got {type(item).__name__}")
        candidates.append(
            TonicCandidate(
                tonic_pc=_check_tonic_pc(cast(object, item.tonic_pc), f"{item_path}.tonic_pc"),
                mode=_check_tonic_mode(cast(object, item.mode), f"{item_path}.mode"),
                correlation=_check_correlation(
                    cast(object, item.correlation), f"{item_path}.correlation"
                ),
            )
        )
    if candidates[0].correlation < candidates[1].correlation:
        raise _fail(f"{path}.top2", "candidates must be ordered best first")
    if (candidates[0].tonic_pc, candidates[0].mode) != (tonic_pc, mode):
        raise _fail(path, "tonic_pc/mode must match top2[0]")
    margin = _check_number(cast(object, value.margin), f"{path}.margin")
    expected_margin = candidates[0].correlation - candidates[1].correlation
    if margin < 0.0 or abs(margin - expected_margin) > 1e-9:
        raise _fail(
            f"{path}.margin",
            f"margin {margin} must equal top1-top2 correlation {expected_margin}",
        )
    return Tonic(
        tonic_pc=tonic_pc,
        mode=mode,
        top2=(candidates[0], candidates[1]),
        margin=margin,
    )


def _parse_tonic(value: object, path: str) -> Tonic:
    """Parse + validate a ``tonic`` JSON object (strict keys)."""
    if not isinstance(value, dict):
        raise _fail(path, f"expected JSON object, got {type(value).__name__}")
    mapping = cast(dict[object, object], value)
    for key in mapping:
        if not isinstance(key, str):
            raise _fail(path, "field names must be strings")
    tonic_map = cast(dict[str, object], mapping)
    for key in sorted(tonic_map):
        if key not in {"tonic_pc", "mode", "top2", "margin"}:
            raise _fail(f"{path}.{key}", "unknown field (schema v0)")
    for name in ("tonic_pc", "mode", "top2", "margin"):
        if name not in tonic_map:
            raise _fail(f"{path}.{name}", "missing required field")
    raw_top2 = tonic_map["top2"]
    if not isinstance(raw_top2, list) or len(cast(list[object], raw_top2)) != 2:
        raise _fail(f"{path}.top2", "expected a list of exactly two candidates")
    candidates: list[TonicCandidate] = []
    for index, item in enumerate(cast(list[object], raw_top2)):
        item_path = f"{path}.top2[{index}]"
        if not isinstance(item, dict):
            raise _fail(item_path, f"expected JSON object, got {type(item).__name__}")
        item_map_obj = cast(dict[object, object], item)
        for key in item_map_obj:
            if not isinstance(key, str):
                raise _fail(item_path, "field names must be strings")
        item_map = cast(dict[str, object], item_map_obj)
        for key in sorted(item_map):
            if key not in {"tonic_pc", "mode", "correlation"}:
                raise _fail(f"{item_path}.{key}", "unknown field (schema v0)")
        for name in ("tonic_pc", "mode", "correlation"):
            if name not in item_map:
                raise _fail(f"{item_path}.{name}", "missing required field")
        candidates.append(
            TonicCandidate(
                tonic_pc=_check_tonic_pc(item_map["tonic_pc"], f"{item_path}.tonic_pc"),
                mode=_check_tonic_mode(item_map["mode"], f"{item_path}.mode"),
                correlation=_check_correlation(item_map["correlation"], f"{item_path}.correlation"),
            )
        )
    return _validate_tonic(
        Tonic(
            tonic_pc=_check_tonic_pc(tonic_map["tonic_pc"], f"{path}.tonic_pc"),
            mode=_check_tonic_mode(tonic_map["mode"], f"{path}.mode"),
            top2=(candidates[0], candidates[1]),
            margin=_check_number(tonic_map["margin"], f"{path}.margin"),
        ),
        path,
    )


def _empty_peaks() -> list[tuple[float, float]]:
    return []


def _empty_segments() -> list[Segment]:
    return []


def _empty_chosen() -> dict[str, object]:
    return {}


@dataclass
class Sidecar:
    """Schema v0 sidecar record (see module docstring).

    ``chosen`` holds chosen-defaults populated by later stages (DESIGN:
    rank-1 segment chosen by default); v0 keeps it a plain dict,
    defaulting to ``{}`` — no nested schema is invented here.
    """

    schema: int = SCHEMA_VERSION
    stage_versions: dict[str, str] = field(default_factory=_default_stage_versions)
    pcm_hash: str = ""
    duration_s: float = 0.0
    peaks: list[tuple[float, float]] = field(default_factory=_empty_peaks)
    segments: list[Segment] = field(default_factory=_empty_segments)
    chosen: dict[str, object] = field(default_factory=_empty_chosen)
    tuning_cents: float | None = None
    tonic: Tonic | None = None

    def append_segment(
        self,
        start_s: float,
        end_s: float,
        source: str = "user",
        centroid_hz: float | None = None,
        score: float | None = None,
        edge: bool = False,
    ) -> Segment:
        """Append a segment record; never overwrites existing segments.

        The new record's field path (for errors) uses the index it will
        occupy. Returns the appended :class:`Segment`.
        """
        base = f"sidecar.segments[{len(self.segments)}]"
        start = _check_number(start_s, f"{base}.start_s")
        end = _check_number(end_s, f"{base}.end_s")
        if start < 0.0:
            raise _fail(f"{base}.start_s", "negative segment start")
        if end < start:
            raise _fail(f"{base}.end_s", "segment end before start")
        source_text = _check_str(source, f"{base}.source")
        centroid_value: float | None = None
        if centroid_hz is not None:
            centroid_value = _check_number(centroid_hz, f"{base}.centroid_hz")
            if centroid_value < 0.0:
                raise _fail(f"{base}.centroid_hz", "negative centroid_hz")
        score_value: float | None = None
        if score is not None:
            score_value = _check_number(score, f"{base}.score")
            if score_value < 0.0:
                raise _fail(f"{base}.score", "negative score")
        edge_value: object = cast(object, edge)
        if not isinstance(edge_value, bool):
            raise _fail(f"{base}.edge", f"expected bool, got {type(edge_value).__name__}")
        segment = Segment(
            start_s=start,
            end_s=end,
            source=source_text,
            centroid_hz=centroid_value,
            score=score_value,
            edge=edge_value,
        )
        self.segments.append(segment)
        return segment

    def validate(self) -> None:
        """Raise :class:`SidecarValidationError` (field-path message) if invalid.

        Fields are read through ``object`` views so the runtime type
        guards also hold for values smuggled past the typed constructors.
        """
        schema_value: object = cast(object, self.schema)
        if isinstance(schema_value, bool) or not isinstance(schema_value, int):
            raise _fail("sidecar.schema", f"expected int, got {type(schema_value).__name__}")
        if schema_value != SCHEMA_VERSION:
            raise _fail(
                "sidecar.schema",
                f"unsupported schema {schema_value} (expected {SCHEMA_VERSION})",
            )

        stage_versions: object = cast(object, self.stage_versions)
        if not isinstance(stage_versions, dict):
            raise _fail(
                "sidecar.stage_versions",
                f"expected object, got {type(stage_versions).__name__}",
            )
        versions = cast(dict[object, object], stage_versions)
        for key in STAGE_VERSION_KEYS:
            if key not in versions:
                raise _fail(f"sidecar.stage_versions.{key}", "missing required stage version")
        for key, value in versions.items():
            if key not in STAGE_VERSION_KEYS:
                raise _fail(f"sidecar.stage_versions.{key}", "unknown stage version key")
            _check_str(value, f"sidecar.stage_versions.{key}")

        _check_hash_name(self.pcm_hash, "sidecar.pcm_hash")

        duration = _check_number(self.duration_s, "sidecar.duration_s")
        if duration < 0.0:
            raise _fail("sidecar.duration_s", "negative duration")

        peaks: object = cast(object, self.peaks)
        if not isinstance(peaks, list):
            raise _fail("sidecar.peaks", f"expected list, got {type(peaks).__name__}")
        for index, row in enumerate(cast(list[object], peaks)):
            row_path = f"sidecar.peaks[{index}]"
            if not isinstance(row, (list, tuple)):
                raise _fail(row_path, "expected [min, max] pair")
            pair = cast("tuple[object, ...] | list[object]", row)
            if len(pair) != 2:
                raise _fail(row_path, "expected [min, max] pair")
            _check_number(pair[0], f"{row_path}[0]")
            _check_number(pair[1], f"{row_path}[1]")

        segments: object = cast(object, self.segments)
        if not isinstance(segments, list):
            raise _fail("sidecar.segments", f"expected list, got {type(segments).__name__}")
        for index, segment_obj in enumerate(cast(list[object], segments)):
            base = f"sidecar.segments[{index}]"
            if not isinstance(segment_obj, Segment):
                raise _fail(base, f"expected Segment, got {type(segment_obj).__name__}")
            start = _check_number(segment_obj.start_s, f"{base}.start_s")
            end = _check_number(segment_obj.end_s, f"{base}.end_s")
            if start < 0.0:
                raise _fail(f"{base}.start_s", "negative segment start")
            if end < start:
                raise _fail(f"{base}.end_s", "segment end before start")
            _check_str(segment_obj.source, f"{base}.source")
            if segment_obj.centroid_hz is not None:
                centroid = _check_number(segment_obj.centroid_hz, f"{base}.centroid_hz")
                if centroid < 0.0:
                    raise _fail(f"{base}.centroid_hz", "negative centroid_hz")
            if segment_obj.score is not None:
                score = _check_number(segment_obj.score, f"{base}.score")
                if score < 0.0:
                    raise _fail(f"{base}.score", "negative score")
            edge_obj: object = cast(object, segment_obj.edge)
            if not isinstance(edge_obj, bool):
                raise _fail(f"{base}.edge", f"expected bool, got {type(edge_obj).__name__}")
            if segment_obj.tempo_bpm is not None:
                tempo = _check_number(segment_obj.tempo_bpm, f"{base}.tempo_bpm")
                if tempo <= 0.0:
                    raise _fail(f"{base}.tempo_bpm", "tempo_bpm must be positive")
            if segment_obj.bar_phase_s is not None:
                phase = _check_number(segment_obj.bar_phase_s, f"{base}.bar_phase_s")
                if phase < 0.0:
                    raise _fail(f"{base}.bar_phase_s", "negative bar_phase_s")
            if segment_obj.unit_bars is not None:
                unit: object = cast(object, segment_obj.unit_bars)
                if isinstance(unit, bool) or not isinstance(unit, int):
                    raise _fail(f"{base}.unit_bars", f"expected int, got {type(unit).__name__}")
                if unit <= 0:
                    raise _fail(f"{base}.unit_bars", "unit_bars must be positive")
            if segment_obj.tempo_confidence is not None:
                confidence = _check_number(segment_obj.tempo_confidence, f"{base}.tempo_confidence")
                if not 0.0 <= confidence <= 1.0:
                    raise _fail(f"{base}.tempo_confidence", "tempo_confidence outside [0, 1]")
            alternates: object = cast(object, segment_obj.tempo_alternates_bpm)
            if not isinstance(alternates, (list, tuple)):
                raise _fail(
                    f"{base}.tempo_alternates_bpm",
                    f"expected list, got {type(alternates).__name__}",
                )
            for alt_index, alt_value in enumerate(
                cast("tuple[object, ...] | list[object]", alternates)
            ):
                alt_path = f"{base}.tempo_alternates_bpm[{alt_index}]"
                if _check_number(alt_value, alt_path) <= 0.0:
                    raise _fail(alt_path, "alternate tempo must be positive")
            if segment_obj.tempo_source is not None:
                source_text = _check_str(segment_obj.tempo_source, f"{base}.tempo_source")
                if source_text not in _TEMPO_SOURCES:
                    raise _fail(
                        f"{base}.tempo_source",
                        f"tempo_source must be 'flux' or 'notes', got {source_text!r}",
                    )
            for tempo_name, tempo_value in (
                ("flux_tempo_bpm", segment_obj.flux_tempo_bpm),
                ("notes_tempo_bpm", segment_obj.notes_tempo_bpm),
            ):
                if tempo_value is not None:
                    checked = _check_number(tempo_value, f"{base}.{tempo_name}")
                    if checked <= 0.0:
                        raise _fail(f"{base}.{tempo_name}", f"{tempo_name} must be positive")
            if segment_obj.pc_hist is not None:
                _check_pc_hist(segment_obj.pc_hist, f"{base}.pc_hist")
            if segment_obj.bass_root_hints is not None:
                _check_bass_hints(segment_obj.bass_root_hints, f"{base}.bass_root_hints")
            if segment_obj.bassline is not None:
                _check_bassline(segment_obj.bassline, f"{base}.bassline")
            if segment_obj.percussion is not None:
                _check_percussion(segment_obj.percussion, f"{base}.percussion")
            if segment_obj.slot_weights is not None:
                _check_nonneg_float_list(segment_obj.slot_weights, f"{base}.slot_weights")
            if segment_obj.slot_energy is not None:
                _check_nonneg_float_list(segment_obj.slot_energy, f"{base}.slot_energy")
            if segment_obj.melody_confidence is not None:
                melody_confidence = _check_number(
                    segment_obj.melody_confidence, f"{base}.melody_confidence"
                )
                if not 0.0 <= melody_confidence <= 1.0:
                    raise _fail(
                        f"{base}.melody_confidence",
                        "melody_confidence outside [0, 1]",
                    )
            contour_f0_obj: object = cast(object, segment_obj.contour_f0_hz)
            contour_voiced_obj: object = cast(object, segment_obj.contour_voiced)
            if (contour_f0_obj is None) != (contour_voiced_obj is None):
                raise _fail(
                    base,
                    "contour_f0_hz and contour_voiced must be both set or both None",
                )
            if contour_f0_obj is not None and contour_voiced_obj is not None:
                _validate_segment_contour(contour_f0_obj, contour_voiced_obj, base)
            for vocab_name, vocab_value, vocab in (
                ("melody_source", segment_obj.melody_source, _MELODY_SOURCES),
                ("harmony_source", segment_obj.harmony_source, _HARMONY_SOURCES),
                ("rung", segment_obj.rung, _RUNGS),
            ):
                if vocab_value is not None:
                    vocab_text = _check_str(vocab_value, f"{base}.{vocab_name}")
                    if vocab_text not in vocab:
                        raise _fail(
                            f"{base}.{vocab_name}",
                            f"{vocab_name} must be one of {sorted(vocab)}, got {vocab_text!r}",
                        )
            for score_name, score_value in (
                ("contour_voiced_fraction", segment_obj.contour_voiced_fraction),
                ("bass_hint_agreement", segment_obj.bass_hint_agreement),
            ):
                if score_value is not None:
                    checked_score = _check_number(score_value, f"{base}.{score_name}")
                    if not 0.0 <= checked_score <= 1.0:
                        raise _fail(f"{base}.{score_name}", f"{score_name} outside [0, 1]")
            if segment_obj.tonic_margin is not None:
                _check_number(segment_obj.tonic_margin, f"{base}.tonic_margin")
            for flag_name, flag_value in (
                ("tuning_offset", segment_obj.tuning_offset),
                ("low_tempo_confidence", segment_obj.low_tempo_confidence),
            ):
                flag_obj: object = cast(object, flag_value)
                if not isinstance(flag_obj, bool):
                    raise _fail(
                        f"{base}.{flag_name}",
                        f"expected bool, got {type(flag_obj).__name__}",
                    )

        chosen: object = cast(object, self.chosen)
        if not isinstance(chosen, dict):
            raise _fail("sidecar.chosen", f"expected object, got {type(chosen).__name__}")
        for key, value in cast(dict[object, object], chosen).items():
            if not isinstance(key, str):
                raise _fail("sidecar.chosen", "object keys must be strings")
            _check_json_value(value, f"sidecar.chosen.{key}")

        if self.tuning_cents is not None:
            tuning = _check_number(self.tuning_cents, "sidecar.tuning_cents")
            if not -50.0 <= tuning <= 50.0:
                raise _fail("sidecar.tuning_cents", f"tuning_cents {tuning} out of range [-50, 50]")

        tonic_value: object = cast(object, self.tonic)
        if tonic_value is not None:
            _validate_tonic(tonic_value, "sidecar.tonic")

    def to_dict(self) -> dict[str, object]:
        """Plain JSON types only (peaks as ``[[min, max], ...]``)."""
        return {
            "schema": self.schema,
            "stage_versions": dict(self.stage_versions),
            "pcm_hash": self.pcm_hash,
            "duration_s": self.duration_s,
            "peaks": [list(row) for row in self.peaks],
            "segments": [segment.to_dict() for segment in self.segments],
            "chosen": dict(self.chosen),
            "tuning_cents": self.tuning_cents,
            "tonic": self.tonic.to_dict() if self.tonic is not None else None,
        }

    @classmethod
    def from_dict(cls, data: object) -> "Sidecar":
        """Build + validate from plain JSON types; field-path errors on bad input."""
        if not isinstance(data, dict):
            raise _fail("sidecar", f"expected JSON object, got {type(data).__name__}")
        mapping = cast(dict[object, object], data)
        for key in mapping:
            if not isinstance(key, str):
                raise _fail("sidecar", "field names must be strings")
        fields = cast(dict[str, object], mapping)
        for key in sorted(fields):
            if key not in _SIDECAR_FIELDS:
                raise _fail(f"sidecar.{key}", "unknown field (schema v0)")

        def required(name: str) -> object:
            if name not in fields:
                raise _fail(f"sidecar.{name}", "missing required field")
            return fields[name]

        schema_value = required("schema")
        if isinstance(schema_value, bool) or not isinstance(schema_value, int):
            raise _fail("sidecar.schema", f"expected int, got {type(schema_value).__name__}")
        if schema_value != SCHEMA_VERSION:
            raise _fail(
                "sidecar.schema",
                f"unsupported schema {schema_value} (expected {SCHEMA_VERSION})",
            )

        versions_value = required("stage_versions")
        if not isinstance(versions_value, dict):
            raise _fail(
                "sidecar.stage_versions",
                f"expected object, got {type(versions_value).__name__}",
            )
        raw_versions = cast(dict[object, object], versions_value)
        for key in STAGE_VERSION_KEYS:
            if key not in raw_versions:
                raise _fail(f"sidecar.stage_versions.{key}", "missing required stage version")
        stage_versions: dict[str, str] = {}
        for key, value in raw_versions.items():
            if key not in STAGE_VERSION_KEYS:
                raise _fail(f"sidecar.stage_versions.{key}", "unknown stage version key")
            stage_versions[cast(str, key)] = _check_str(value, f"sidecar.stage_versions.{key}")

        pcm_hash = _check_hash_name(required("pcm_hash"), "sidecar.pcm_hash")

        duration = _check_number(required("duration_s"), "sidecar.duration_s")
        if duration < 0.0:
            raise _fail("sidecar.duration_s", "negative duration")

        peaks_value = required("peaks")
        if not isinstance(peaks_value, list):
            raise _fail("sidecar.peaks", f"expected list, got {type(peaks_value).__name__}")
        peaks: list[tuple[float, float]] = []
        for index, row in enumerate(cast(list[object], peaks_value)):
            row_path = f"sidecar.peaks[{index}]"
            if not isinstance(row, (list, tuple)):
                raise _fail(row_path, "expected [min, max] pair")
            pair = cast("tuple[object, ...] | list[object]", row)
            if len(pair) != 2:
                raise _fail(row_path, "expected [min, max] pair")
            peaks.append(
                (
                    _check_number(pair[0], f"{row_path}[0]"),
                    _check_number(pair[1], f"{row_path}[1]"),
                )
            )

        segments_value = required("segments")
        if not isinstance(segments_value, list):
            raise _fail("sidecar.segments", f"expected list, got {type(segments_value).__name__}")
        segments: list[Segment] = []
        for index, item in enumerate(cast(list[object], segments_value)):
            base = f"sidecar.segments[{index}]"
            if not isinstance(item, dict):
                raise _fail(base, f"expected object, got {type(item).__name__}")
            seg_fields = cast(dict[object, object], item)
            for key in seg_fields:
                if not isinstance(key, str):
                    raise _fail(base, "field names must be strings")
            seg_map = cast(dict[str, object], seg_fields)
            for key in sorted(seg_map):
                if key not in _SEGMENT_FIELDS:
                    raise _fail(f"{base}.{key}", "unknown field (schema v0)")
            for name in ("start_s", "end_s"):
                if name not in seg_map:
                    raise _fail(f"{base}.{name}", "missing required field")
            centroid_raw: object = seg_map.get("centroid_hz")
            centroid_value: float | None = None
            if centroid_raw is not None:
                centroid_value = _check_number(centroid_raw, f"{base}.centroid_hz")
                if centroid_value < 0.0:
                    raise _fail(f"{base}.centroid_hz", "negative centroid_hz")
            score_raw: object = seg_map.get("score")
            score_value: float | None = None
            if score_raw is not None:
                score_value = _check_number(score_raw, f"{base}.score")
                if score_value < 0.0:
                    raise _fail(f"{base}.score", "negative score")
            edge_raw: object = seg_map.get("edge", False)
            if not isinstance(edge_raw, bool):
                raise _fail(f"{base}.edge", f"expected bool, got {type(edge_raw).__name__}")
            tempo_raw: object = seg_map.get("tempo_bpm")
            tempo_value: float | None = None
            if tempo_raw is not None:
                tempo_value = _check_number(tempo_raw, f"{base}.tempo_bpm")
                if tempo_value <= 0.0:
                    raise _fail(f"{base}.tempo_bpm", "tempo_bpm must be positive")
            phase_raw: object = seg_map.get("bar_phase_s")
            phase_value: float | None = None
            if phase_raw is not None:
                phase_value = _check_number(phase_raw, f"{base}.bar_phase_s")
                if phase_value < 0.0:
                    raise _fail(f"{base}.bar_phase_s", "negative bar_phase_s")
            unit_raw: object = seg_map.get("unit_bars")
            unit_value: int | None = None
            if unit_raw is not None:
                if isinstance(unit_raw, bool) or not isinstance(unit_raw, int):
                    raise _fail(f"{base}.unit_bars", f"expected int, got {type(unit_raw).__name__}")
                if unit_raw <= 0:
                    raise _fail(f"{base}.unit_bars", "unit_bars must be positive")
                unit_value = unit_raw
            confidence_raw: object = seg_map.get("tempo_confidence")
            confidence_value: float | None = None
            if confidence_raw is not None:
                confidence_value = _check_number(confidence_raw, f"{base}.tempo_confidence")
                if not 0.0 <= confidence_value <= 1.0:
                    raise _fail(f"{base}.tempo_confidence", "tempo_confidence outside [0, 1]")
            alternates_raw: object = seg_map.get("tempo_alternates_bpm", [])
            if not isinstance(alternates_raw, list):
                raise _fail(
                    f"{base}.tempo_alternates_bpm",
                    f"expected list, got {type(alternates_raw).__name__}",
                )
            alternates_value: list[float] = []
            for alt_index, alt_value in enumerate(cast(list[object], alternates_raw)):
                alt_path = f"{base}.tempo_alternates_bpm[{alt_index}]"
                checked_alt = _check_number(alt_value, alt_path)
                if checked_alt <= 0.0:
                    raise _fail(alt_path, "alternate tempo must be positive")
                alternates_value.append(checked_alt)
            tempo_source_raw: object = seg_map.get("tempo_source")
            tempo_source_value: str | None = None
            if tempo_source_raw is not None:
                tempo_source_value = _check_str(tempo_source_raw, f"{base}.tempo_source")
                if tempo_source_value not in _TEMPO_SOURCES:
                    raise _fail(
                        f"{base}.tempo_source",
                        f"tempo_source must be 'flux' or 'notes', got {tempo_source_value!r}",
                    )
            candidate_tempos: dict[str, float | None] = {}
            for tempo_name in ("flux_tempo_bpm", "notes_tempo_bpm"):
                tempo_raw: object = seg_map.get(tempo_name)
                tempo_candidate: float | None = None
                if tempo_raw is not None:
                    tempo_candidate = _check_number(tempo_raw, f"{base}.{tempo_name}")
                    if tempo_candidate <= 0.0:
                        raise _fail(f"{base}.{tempo_name}", f"{tempo_name} must be positive")
                candidate_tempos[tempo_name] = tempo_candidate
            pc_hist_raw: object = seg_map.get("pc_hist")
            pc_hist_value: list[float] | None = (
                _check_pc_hist(pc_hist_raw, f"{base}.pc_hist") if pc_hist_raw is not None else None
            )
            hints_raw: object = seg_map.get("bass_root_hints")
            hints_value: list[int | None] | None = (
                _check_bass_hints(hints_raw, f"{base}.bass_root_hints")
                if hints_raw is not None
                else None
            )
            bassline_raw: object = seg_map.get("bassline")
            bassline_value: list[list[float | int]] | None = (
                _check_bassline(bassline_raw, f"{base}.bassline")
                if bassline_raw is not None
                else None
            )
            percussion_raw: object = seg_map.get("percussion")
            percussion_value: list[list[float | str]] | None = (
                _check_percussion(percussion_raw, f"{base}.percussion")
                if percussion_raw is not None
                else None
            )
            weights_raw: object = seg_map.get("slot_weights")
            weights_value: list[float] | None = (
                _check_nonneg_float_list(weights_raw, f"{base}.slot_weights")
                if weights_raw is not None
                else None
            )
            energy_raw: object = seg_map.get("slot_energy")
            energy_value: list[float] | None = (
                _check_nonneg_float_list(energy_raw, f"{base}.slot_energy")
                if energy_raw is not None
                else None
            )
            melody_confidence_raw: object = seg_map.get("melody_confidence")
            melody_confidence_value: float | None = None
            if melody_confidence_raw is not None:
                melody_confidence_value = _check_number(
                    melody_confidence_raw, f"{base}.melody_confidence"
                )
                if not 0.0 <= melody_confidence_value <= 1.0:
                    raise _fail(
                        f"{base}.melody_confidence",
                        "melody_confidence outside [0, 1]",
                    )
            contour_f0_raw: object = seg_map.get("contour_f0_hz")
            contour_voiced_raw: object = seg_map.get("contour_voiced")
            contour_f0_value: list[float] | None = None
            contour_voiced_value: list[bool] | None = None
            if (contour_f0_raw is None) != (contour_voiced_raw is None):
                raise _fail(
                    base,
                    "contour_f0_hz and contour_voiced must be both present/null or both present",
                )
            if contour_f0_raw is not None and contour_voiced_raw is not None:
                contour_f0_value, contour_voiced_value = _validate_segment_contour(
                    contour_f0_raw, contour_voiced_raw, base
                )
            grid_vocab: dict[str, str | None] = {}
            for vocab_name, vocab in (
                ("melody_source", _MELODY_SOURCES),
                ("harmony_source", _HARMONY_SOURCES),
                ("rung", _RUNGS),
            ):
                vocab_raw: object = seg_map.get(vocab_name)
                vocab_text: str | None = None
                if vocab_raw is not None:
                    vocab_text = _check_str(vocab_raw, f"{base}.{vocab_name}")
                    if vocab_text not in vocab:
                        raise _fail(
                            f"{base}.{vocab_name}",
                            f"{vocab_name} must be one of {sorted(vocab)}, got {vocab_text!r}",
                        )
                grid_vocab[vocab_name] = vocab_text
            grid_scores: dict[str, float | None] = {}
            for score_name in ("contour_voiced_fraction", "bass_hint_agreement"):
                grid_score_raw: object = seg_map.get(score_name)
                grid_score: float | None = None
                if grid_score_raw is not None:
                    grid_score = _check_number(grid_score_raw, f"{base}.{score_name}")
                    if not 0.0 <= grid_score <= 1.0:
                        raise _fail(f"{base}.{score_name}", f"{score_name} outside [0, 1]")
                grid_scores[score_name] = grid_score
            margin_raw: object = seg_map.get("tonic_margin")
            margin_value: float | None = (
                _check_number(margin_raw, f"{base}.tonic_margin")
                if margin_raw is not None
                else None
            )
            grid_flags: dict[str, bool] = {}
            for flag_name in ("tuning_offset", "low_tempo_confidence"):
                flag_raw: object = seg_map.get(flag_name, False)
                if not isinstance(flag_raw, bool):
                    raise _fail(
                        f"{base}.{flag_name}",
                        f"expected bool, got {type(flag_raw).__name__}",
                    )
                grid_flags[flag_name] = flag_raw
            segments.append(
                Segment(
                    start_s=_check_number(seg_map["start_s"], f"{base}.start_s"),
                    end_s=_check_number(seg_map["end_s"], f"{base}.end_s"),
                    source=cast(str, seg_map.get("source", "auto")),
                    centroid_hz=centroid_value,
                    score=score_value,
                    edge=edge_raw,
                    tempo_bpm=tempo_value,
                    bar_phase_s=phase_value,
                    unit_bars=unit_value,
                    tempo_confidence=confidence_value,
                    tempo_alternates_bpm=alternates_value,
                    tempo_source=tempo_source_value,
                    flux_tempo_bpm=candidate_tempos["flux_tempo_bpm"],
                    notes_tempo_bpm=candidate_tempos["notes_tempo_bpm"],
                    pc_hist=pc_hist_value,
                    bass_root_hints=hints_value,
                    bassline=bassline_value,
                    percussion=percussion_value,
                    slot_weights=weights_value,
                    slot_energy=energy_value,
                    melody_confidence=melody_confidence_value,
                    contour_f0_hz=contour_f0_value,
                    contour_voiced=contour_voiced_value,
                    melody_source=grid_vocab["melody_source"],
                    harmony_source=grid_vocab["harmony_source"],
                    rung=grid_vocab["rung"],
                    contour_voiced_fraction=grid_scores["contour_voiced_fraction"],
                    tonic_margin=margin_value,
                    bass_hint_agreement=grid_scores["bass_hint_agreement"],
                    tuning_offset=grid_flags["tuning_offset"],
                    low_tempo_confidence=grid_flags["low_tempo_confidence"],
                )
            )

        chosen_value = fields.get("chosen", {})
        if not isinstance(chosen_value, dict):
            raise _fail("sidecar.chosen", f"expected object, got {type(chosen_value).__name__}")
        chosen = cast(dict[str, object], dict(cast(dict[object, object], chosen_value)))

        # A3 fields are optional on load: files predating #17 (or with
        # explicit nulls) load as None.
        tuning_raw: object = fields.get("tuning_cents")
        tuning_cents: float | None = None
        if tuning_raw is not None:
            tuning_cents = _check_number(tuning_raw, "sidecar.tuning_cents")
            if not -50.0 <= tuning_cents <= 50.0:
                raise _fail(
                    "sidecar.tuning_cents", f"tuning_cents {tuning_cents} out of range [-50, 50]"
                )
        tonic_raw: object = fields.get("tonic")
        tonic: Tonic | None = None
        if tonic_raw is not None:
            tonic = _parse_tonic(tonic_raw, "sidecar.tonic")

        sidecar = cls(
            schema=SCHEMA_VERSION,
            stage_versions=stage_versions,
            pcm_hash=pcm_hash,
            duration_s=duration,
            peaks=peaks,
            segments=segments,
            chosen=chosen,
            tuning_cents=tuning_cents,
            tonic=tonic,
        )
        sidecar.validate()
        return sidecar

    def dump(self, path: str | Path) -> Path:
        """Validate and write JSON atomically (tmp file in same dir + ``os.replace``).

        NaN/Inf values are rejected via ``allow_nan=False`` (wrapped as
        :class:`SidecarValidationError`). Returns the written path.
        """
        self.validate()
        target = Path(path)
        try:
            text = json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)
        except ValueError as exc:
            raise SidecarValidationError(f"sidecar: not JSON-serializable: {exc}") from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(target.name + ".tmp")
        try:
            tmp_path.write_text(text + "\n", encoding="utf-8")
            os.replace(tmp_path, target)
        except OSError as exc:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise SidecarValidationError(f"sidecar: failed to write {target}: {exc}") from exc
        return target

    @classmethod
    def load(cls, path: str | Path) -> "Sidecar":
        """Load + validate from ``path`` (see module-level :func:`load`)."""
        return load(path)


def validate(sidecar: Sidecar) -> None:
    """Module-level form of :meth:`Sidecar.validate`."""
    sidecar.validate()


def append_segment(
    sidecar: Sidecar,
    start_s: float,
    end_s: float,
    source: str = "user",
    centroid_hz: float | None = None,
    score: float | None = None,
    edge: bool = False,
) -> Segment:
    """Append a segment to ``sidecar`` (never overwrites); returns it."""
    return sidecar.append_segment(
        start_s, end_s, source=source, centroid_hz=centroid_hz, score=score, edge=edge
    )


def _reject_constant(token: str) -> object:
    raise SidecarValidationError(
        f"sidecar: invalid JSON constant {token!r} (NaN/Infinity tokens not allowed)"
    )


def load(path: str | Path) -> Sidecar:
    """Read, parse (rejecting NaN/Infinity tokens) and validate a sidecar file.

    Truncated/invalid JSON, unreadable files and validation failures all
    raise :class:`SidecarValidationError` — raw ``JSONDecodeError`` never
    escapes.
    """
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise SidecarValidationError(f"sidecar: cannot read {target}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise SidecarValidationError(f"sidecar: {target} is not valid UTF-8: {exc}") from exc
    try:
        parsed: object = json.loads(text, parse_constant=_reject_constant)
    except SidecarValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise SidecarValidationError(f"sidecar: invalid JSON in {target}: {exc}") from exc
    return Sidecar.from_dict(parsed)


def load_or_discard(path: str | Path, *, report: TextIO | None = None) -> Sidecar | None:
    """Load, or discard + warn (stderr when ``report`` is ``None``), else ``None``.

    This is the recompute trigger: schema mismatch / invalid content →
    caller recomputes the sidecar from scratch (no migration).
    """
    try:
        return load(path)
    except SidecarValidationError as exc:
        print(
            f"warning: discarding sidecar {path}: {exc}",
            file=report if report is not None else sys.stderr,
        )
        return None


def sidecar_path(cache_base: Path | str, pcm_hash: str) -> Path:
    """``<cache_base>/by-pcm-hash/<pcm_hash>.json``, hash-escape checked."""
    checked = _check_hash_name(pcm_hash, "pcm_hash")
    return by_pcm_hash_dir(Path(cache_base)) / f"{checked}.json"


def save(sidecar: Sidecar, base: Path | str | None = None) -> Path:
    """Validate + atomically write under ``by-pcm-hash/``; returns the path.

    ``base`` defaults to :func:`musso.cache.cache_dir`.
    """
    resolved = Path(base) if base is not None else cache_dir()
    path = sidecar_path(resolved, sidecar.pcm_hash)
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar.dump(path)
    return path


def load_for_hash(pcm_hash: str, base: Path | str | None = None) -> Sidecar:
    """Load the sidecar for ``pcm_hash`` from the cache (``base`` defaults
    to :func:`musso.cache.cache_dir`)."""
    resolved = Path(base) if base is not None else cache_dir()
    return load(sidecar_path(resolved, pcm_hash))
