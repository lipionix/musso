"""Collection outputs (C4, issue #50): loop/master WAVs + manifest.

Consumes a C2/C3 collection render (:class:`~musso.synth.render.RenderedCollection`
or the levelled :class:`~musso.synth.render.LevelledCollection`; the
latter additionally carries the C3 levelling report) and writes the
collection output directory (issue #50 scope)::

    <collection>.musso/
        master.wav                  (only when plan.master_ready)
        master.flac                 (only when master.wav >= threshold)
        loops/<stem>.musso[-rung].wav
        manifest.json

Finalize-at-write semantics: standalone loops arrive int16 (R2 staging
already finalized them) and are written verbatim; the master arrives
pre-crush float32 and is finalized exactly once, globally, here via
:func:`musso.synth.render.finalize` (bitcrush-10 + clamp, no gain) —
per-track finalize of the master would crush twice at the joins.

No-clobber preflight: every target (loops, master, flac when triggered,
manifest) is checked before anything is written; without force any
existing target refuses the whole group with
:class:`OutputExistsError` listing the clobber targets.
:func:`output_targets` + :func:`preflight_outputs` expose the same
layout/check from a bare plan so the CLI (C5, #51) can refuse before
rendering anything. With force the group is replaced via per-file
staging (``<name>.tmp`` + ``os.replace``), manifest last, and a stale
``master.flac`` from a previously triggered run is removed when this
run does not trigger it.

Manifest v0 (deterministic: sorted keys, no timestamps; output paths
are relative to the collection dir; the per-track input path is
recorded exactly as the caller supplied it on the planned track)::

    {kind: "collection", manifest_version: 0, version: 0,
     created_by: {name: "musso", version: <__version__>},
     collection: <name>, sample_rate: <int|null>, master: {...}|null,
     tracks: [...]}

Per rendered track, in play order: ``input_index``, ``path``/``source``
(the caller-supplied input path), ``pcm_hash``, ``stem`` (the
disambiguated file stem), ``status`` (``"ok"``), ``reason`` (outlier
reason or null), ``segment{start_s,end_s,edge,rank}``,
``grid{melody_source,harmony_source,rung,effective_rung,
filename_suffix}`` (effective rung/suffix honour a supplied
:class:`~musso.analysis.RecallResult`, else the grid rung),
``source_key``/``target_key`` and the nested ``key{source,target}``,
``shift_st`` (the C1 walk shift), ``transpose_st`` (the planned
schedule's total baked transpose), ``unit_bars``, ``tempo_bpm``,
``trim_db``, ``common_db``, ``gain_db`` (= trim + common, per I1),
``fits``, ``in_master``, ``recall`` (the ``RecallResult.to_dict()``
payload or null), ``loudness`` (loop pre/post-crush LUFS, true peak,
crush shift, plus the C3 ``master_integrated_after_lufs`` /
``master_true_peak_after_dbtp`` for levelled fitted tracks), ``seam``
(the S7 loop seam metrics), ``length_samples``/``loop_samples``,
``sample_rate`` and ``output``/``output_filename``
(``loops/<file>``). Outliers are ``status: "ok"`` with
``fits: false`` (loop delivered, excluded from the master).
Caller-supplied ``skipped``/``failed`` inputs (:class:`UnrenderedTrack`;
C5 owns producing them) are appended after the played tracks in
``input_index`` order. Non-finite metric values (silent windows)
serialize as null so the JSON stays strict.

The master entry records ``file``/``filename``, ``samples``/
``length_samples``, ``track_input_indices``/
``timeline_input_indices``, per-track ``timeline`` (start/length,
trims, dip, lead drops, join seam), ``wrap_seam``, ``integrated_lufs``
measured on the finalized int16 master, the C3 ``levelling`` report
when present, and the FLAC decision both flat (``flac_triggered``,
``flac_filename``, ``flac_threshold_bytes``, ``wav_bytes``) and nested
(``flac{file,triggered,threshold_bytes}``).
"""

import json
import math
import os
import re
import subprocess
import wave
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from musso import __version__
from musso.analysis import RecallResult, rung_filename_suffix
from musso.loudness import measure_loudness
from musso.plan import CollectionPlan, PlannedTrack
from musso.schedule import Key
from musso.synth.render import (
    LevelledCollection,
    RenderedCollection,
    RenderedTrack,
    SeamMetrics,
    finalize,
)

__all__ = [
    "FLAC_TRIGGER_BYTES",
    "LOOPS_DIRNAME",
    "MANIFEST_FILENAME",
    "MANIFEST_VERSION",
    "MASTER_FILENAME",
    "MASTER_FLAC_FILENAME",
    "CollectionOutputs",
    "ExcludedTrack",
    "OutputError",
    "OutputExistsError",
    "OutputsError",
    "UnrenderedTrack",
    "collection_dir_name",
    "collection_output_targets",
    "derive_collection_name",
    "output_targets",
    "preflight_outputs",
    "sanitize_collection_name",
    "write_collection_outputs",
]

MANIFEST_VERSION = 0
MANIFEST_FILENAME = "manifest.json"
MASTER_FILENAME = "master.wav"
MASTER_FLAC_FILENAME = "master.flac"
LOOPS_DIRNAME = "loops"
# FLAC trigger (R08 M8 / DESIGN D-01): ALSO write master.flac once the
# WAV master reaches this size; the decision is recorded in the manifest.
FLAC_TRIGGER_BYTES = 100_000_000

_WAV_HEADER_BYTES = 44  # stdlib wave PCM16 mono header (verified in tests)
_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]")


class OutputsError(Exception):
    """Refusal or runtime failure writing collection outputs (C4).

    The CLI maps this to exit 1 without a traceback (C5, #51).
    """


OutputError = OutputsError


class OutputExistsError(OutputsError):
    """No-clobber preflight refusal: ``targets`` already exist."""

    targets: tuple[Path, ...]

    def __init__(self, targets: Sequence[Path]) -> None:
        self.targets = tuple(targets)
        listing = "\n".join(str(target) for target in self.targets)
        super().__init__(f"output exists (refusing to overwrite; use -f):\n{listing}")


def _fail(path: str, msg: str) -> OutputsError:
    return OutputsError(f"{path}: {msg}")


@dataclass(frozen=True)
class UnrenderedTrack:
    """One skipped/failed input for the manifest (issue #50 statuses).

    ``skipped`` = refused pre-analysis (corrupt/silent/<6 s); ``failed``
    = analysis/render exception after acceptance. C5 (#51) owns
    producing these; C4 only records them, appended after the played
    tracks in ``input_index`` order.
    """

    input_index: int
    status: str
    reason: str
    path: Path | None = None
    pcm_hash: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.input_index, bool) or not isinstance(self.input_index, int):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail("input_index", f"must be an int, got {self.input_index!r}")
        if self.input_index < 0:
            raise _fail("input_index", f"must be >= 0, got {self.input_index}")
        if self.status not in ("skipped", "failed"):
            raise _fail("status", f"must be 'skipped' or 'failed', got {self.status!r}")
        if not isinstance(self.reason, str) or not self.reason:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail("reason", f"must be a non-empty str, got {self.reason!r}")
        if self.path is not None and not isinstance(self.path, Path | str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail("path", f"must be a Path, str, or None, got {self.path!r}")
        object.__setattr__(
            self, "path", Path(self.path) if isinstance(self.path, str) else self.path
        )


ExcludedTrack = UnrenderedTrack


@dataclass(frozen=True)
class CollectionOutputs:
    """Result of :func:`write_collection_outputs`: paths + manifest."""

    collection_name: str
    output_dir: Path
    manifest_path: Path
    master_path: Path | None
    flac_path: Path | None
    loop_paths: tuple[Path, ...]
    manifest: dict[str, object]

    @property
    def master_flac_path(self) -> Path | None:
        """The written ``master.flac`` path (``None`` when not triggered)."""
        return self.flac_path


def _sanitize_soft(name: str) -> str:
    return _SANITIZE_RE.sub("-", name).strip("._-")


def sanitize_collection_name(name: str) -> str:
    """Sanitize a collection name to ``[A-Za-z0-9._-]`` (issue #50).

    Disallowed characters become ``-`` and edge ``._-`` characters are
    trimmed, so the result is always a safe single path component.
    Raises :class:`OutputsError` when nothing usable remains.
    """
    if not isinstance(name, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise _fail("collection_name", f"must be a str, got {name!r}")
    cleaned = _sanitize_soft(name)
    if not cleaned:
        raise _fail("collection_name", f"{name!r} sanitizes to empty")
    return cleaned


def derive_collection_name(inputs: Sequence[str | Path]) -> str:
    """Collection name from the argv inputs (issue #50).

    The first input decides: a directory contributes its (sanitized)
    name, a file contributes ``<stem>-set``. Raises
    :class:`OutputsError` on an empty input list or an unsanitizable
    name.
    """
    if not inputs:
        raise _fail("inputs", "must be non-empty to derive a collection name")
    first = inputs[0]
    if not isinstance(first, str | Path):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise _fail("inputs[0]", f"must be a str or Path, got {first!r}")
    path = Path(first)
    if path.is_dir():
        return sanitize_collection_name(path.name)
    stem = _sanitize_soft(path.stem)
    if not stem:
        raise _fail("inputs[0]", f"{str(path)!r} stem sanitizes to empty")
    return f"{stem}-set"


def collection_dir_name(collection_name: str) -> str:
    """Output directory name for a collection (``<name>.musso``, idempotent)."""
    cleaned = sanitize_collection_name(collection_name)
    return cleaned if cleaned.endswith(".musso") else f"{cleaned}.musso"


def _stem_for(track: PlannedTrack) -> str:
    if track.path is not None and track.path.stem:
        return track.path.stem
    return f"track-{track.input_index}"


def _file_stem(track: PlannedTrack) -> str:
    cleaned = _sanitize_soft(_stem_for(track))
    return cleaned or f"track-{track.input_index}"


def _check_recalls(
    plan: CollectionPlan, recalls: Mapping[int, RecallResult] | None
) -> dict[int, RecallResult]:
    if recalls is None:
        return {}
    indices = {track.input_index for track in plan.tracks}
    out: dict[int, RecallResult] = {}
    for key, recall in recalls.items():
        if isinstance(key, bool) or not isinstance(key, int):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail("recalls", f"keys must be input_index ints, got {key!r}")
        if key not in indices:
            raise _fail("recalls", f"input_index {key} is not a planned track")
        if not isinstance(recall, RecallResult):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail(f"recalls[{key}]", f"must be a RecallResult, got {recall!r}")
        out[key] = recall
    return out


def _check_threshold(flac_threshold_bytes: int) -> int:
    if isinstance(flac_threshold_bytes, bool) or not isinstance(flac_threshold_bytes, int):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise _fail("flac_threshold_bytes", f"must be an int, got {flac_threshold_bytes!r}")
    if flac_threshold_bytes < 0:
        raise _fail("flac_threshold_bytes", f"must be >= 0, got {flac_threshold_bytes}")
    return flac_threshold_bytes


def _effective(grid_rung: str | None, recall: RecallResult | None) -> tuple[str | None, str]:
    """(effective rung, filename suffix) honouring a recall downgrade."""
    if recall is not None:
        if grid_rung is not None and recall.original_rung != grid_rung:
            raise _fail(
                "recall.original_rung",
                f"{recall.original_rung!r} != grid rung {grid_rung!r} for this track",
            )
        return recall.effective_rung, recall.filename_suffix
    return grid_rung, rung_filename_suffix(grid_rung) if grid_rung is not None else ""


def _loop_layout(
    plan: CollectionPlan,
    recalls: Mapping[int, RecallResult],
    grid_rungs: Sequence[str | None],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(loop filenames, disambiguated file stems) in play order.

    Repeated stems gain occurrence suffixes: the second ``same`` stem
    becomes ``same-2``, the third ``same-3``.
    """
    counts: dict[str, int] = {}
    used: set[str] = set()
    names: list[str] = []
    stems: list[str] = []
    for track, grid_rung in zip(plan.tracks, grid_rungs, strict=True):
        _effective_rung, suffix = _effective(grid_rung, recalls.get(track.input_index))
        base = _file_stem(track)
        occurrence = counts.get(base, 0) + 1
        stem = base if occurrence == 1 else f"{base}-{occurrence}"
        name = f"{stem}.musso{suffix}.wav"
        while name in used:  # cross-collision with a literal "<stem>-2" input
            occurrence += 1
            stem = f"{base}-{occurrence}"
            name = f"{stem}.musso{suffix}.wav"
        counts[base] = occurrence
        used.add(name)
        names.append(name)
        stems.append(stem)
    return tuple(names), tuple(stems)


@dataclass(frozen=True)
class _Layout:
    collection_name: str
    output_dir: Path
    loop_paths: tuple[Path, ...]
    loop_stems: tuple[str, ...]
    master_path: Path | None
    flac_path: Path | None
    manifest_path: Path


def _resolve_layout(
    plan: CollectionPlan,
    output_dir: str | Path | None,
    collection_name: str | None,
    recalls: Mapping[int, RecallResult],
    grid_rungs: Sequence[str | None],
    *,
    master_expected: bool,
) -> _Layout:
    if output_dir is not None and not isinstance(output_dir, str | Path):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise _fail("output_dir", f"must be a str, Path, or None, got {output_dir!r}")
    name = _sanitize_soft(collection_name) if collection_name is not None else ""
    out = Path(output_dir) if output_dir is not None else None
    if not name and out is not None:
        name = _sanitize_soft(out.name.removesuffix(".musso"))
    if not name:
        anchor = plan.tracks[0]
        name = _sanitize_soft(f"{_stem_for(anchor)}-set") or "collection"
    if out is None:
        out = Path.cwd() / f"{name}.musso"
    filenames, stems = _loop_layout(plan, recalls, grid_rungs)
    loop_paths = tuple(out / LOOPS_DIRNAME / fn for fn in filenames)
    master_path = out / MASTER_FILENAME if master_expected else None
    return _Layout(
        collection_name=name,
        output_dir=out,
        loop_paths=loop_paths,
        loop_stems=stems,
        master_path=master_path,
        flac_path=out / MASTER_FLAC_FILENAME if master_expected else None,
        manifest_path=out / MANIFEST_FILENAME,
    )


def output_targets(
    plan: CollectionPlan,
    output_dir: str | Path | None = None,
    *,
    collection_name: str | None = None,
    recalls: Mapping[int, RecallResult] | None = None,
    flac_threshold_bytes: int = FLAC_TRIGGER_BYTES,
) -> tuple[Path, ...]:
    """All C4 targets for ``plan`` (the no-clobber preflight list).

    Pure layout computation — no audio is rendered or read — so the CLI
    can refuse on existing outputs before rendering (issue #50
    Acceptance). Loop filenames honour recall-effective rungs when
    ``recalls`` is given. The FLAC target is included when the master
    WAV size expected from the plan reaches ``flac_threshold_bytes``.
    """
    if not isinstance(plan, CollectionPlan):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise _fail("plan", f"must be a CollectionPlan, got {plan!r}")
    checked = _check_recalls(plan, recalls)
    threshold = _check_threshold(flac_threshold_bytes)
    layout = _resolve_layout(
        plan,
        output_dir,
        collection_name,
        checked,
        [track.schedule.rung for track in plan.tracks],
        master_expected=plan.master_ready,
    )
    targets: list[Path] = list(layout.loop_paths)
    if layout.master_path is not None and layout.flac_path is not None:
        targets.append(layout.master_path)
        expected = sum(
            _WAV_HEADER_BYTES + 2 * track.schedule.loop_length_samples
            for track in plan.master_tracks
        )
        if expected >= threshold:
            targets.append(layout.flac_path)
    targets.append(layout.manifest_path)
    return tuple(targets)


collection_output_targets = output_targets


def preflight_outputs(targets: Sequence[Path], force: bool = False) -> None:
    """Refuse when any of ``targets`` exists (unless ``force``).

    Raises :class:`OutputExistsError` listing every existing target.
    """
    if force:
        return
    existing = [Path(target) for target in targets if Path(target).exists()]
    if existing:
        raise OutputExistsError(existing)


def _json_float(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _key_dict(key: Key) -> dict[str, object]:
    return {"tonic_pc": int(key.tonic_pc), "mode": key.mode}


def _seam_dict(seam: SeamMetrics) -> dict[str, object]:
    return {
        "second_diff_wrap": _json_float(seam.second_diff_wrap),
        "second_diff_internal_p99": _json_float(seam.second_diff_internal_p99),
        "band_rms_wrap_dbfs": _json_float(seam.band_rms_wrap_dbfs),
        "band_rms_internal_p99_dbfs": _json_float(seam.band_rms_internal_p99_dbfs),
        "second_diff_pass": bool(seam.second_diff_pass),
        "band_pass": bool(seam.band_pass),
        "passed": bool(seam.passed),
    }


def _stage_wav(target: Path, pcm: NDArray[np.int16], sr: int) -> Path:
    """Write int16 mono PCM to ``<target>.tmp``; caller replaces/cleans."""
    arr = np.asarray(pcm)
    if arr.dtype != np.int16 or arr.ndim != 1:
        raise OutputsError(
            f"{target}: loop/master PCM must be 1-D int16, got {arr.dtype}{arr.shape}"
        )
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise OutputsError(f"{target}: sample rate must be a positive int, got {sr!r}")
    tmp = target.with_name(target.name + ".tmp")
    with wave.open(str(tmp), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(arr.tobytes())
    return tmp


def _encode_flac(wav_tmp: Path, flac_tmp: Path) -> None:
    """Lossless FLAC encode of the staged master WAV via ffmpeg."""
    argv = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        str(wav_tmp),
        "-c:a",
        "flac",
        "-f",
        "flac",  # explicit: the staged name ends in .tmp, format uninferable
        str(flac_tmp),
    ]
    try:
        proc = subprocess.run(argv, capture_output=True, check=False)
    except FileNotFoundError as exc:
        raise OutputsError("ffmpeg not found on PATH (required for master.flac)") from exc
    except OSError as exc:
        raise OutputsError(f"failed to run ffmpeg for {wav_tmp}: {exc}") from exc
    if proc.returncode != 0 or not flac_tmp.exists():
        snippet = proc.stderr.decode("utf-8", errors="replace").strip()[:500]
        raise OutputsError(f"ffmpeg failed to encode {flac_tmp}: {snippet}")


def _master_entry(
    collection: LevelledCollection | RenderedCollection,
    *,
    flac_triggered: bool,
    flac_threshold_bytes: int,
    wav_bytes: int,
    master_pcm16: NDArray[np.int16],
) -> dict[str, object]:
    master = collection.master
    assert master is not None  # writer checks consistency before calling
    measured = measure_loudness(master_pcm16.astype(np.float64) / 32767.0, master.sr)
    report = collection.report if isinstance(collection, LevelledCollection) else None
    levelling: dict[str, object] | None = None
    if report is not None:
        levelling = {
            "common_db": _json_float(report.common_db),
            "common_presafety_db": _json_float(report.common_presafety_db),
            "tp_safety_gain_db": _json_float(report.tp_safety_gain_db),
            "master_integrated_before_lufs": _json_float(report.master_integrated_before_lufs),
            "master_integrated_after_lufs": _json_float(report.master_integrated_after_lufs),
            "master_true_peak_before_dbtp": _json_float(report.master_true_peak_before_dbtp),
            "master_true_peak_after_dbtp": _json_float(report.master_true_peak_after_dbtp),
            "adjacent_before_lu": _json_float(report.adjacent_before_lu),
            "adjacent_after_lu": _json_float(report.adjacent_after_lu),
            "range_before_lu": _json_float(report.range_before_lu),
            "range_after_lu": _json_float(report.range_after_lu),
            "adjacent_pass": bool(report.adjacent_pass),
            "range_pass": bool(report.range_pass),
            "boundary_pass": bool(report.boundary_pass),
            "true_peak_pass": bool(report.true_peak_pass),
            "passed": bool(report.passed),
            "boundary_steps": [
                {
                    "join_index": int(step.join_index),
                    "at_sample": int(step.at_sample),
                    "before_step_lu": _json_float(step.before_step_lu),
                    "after_step_lu": _json_float(step.after_step_lu),
                }
                for step in report.boundary_steps
            ],
        }
    timeline_indices = [int(entry.input_index) for entry in master.timeline]
    return {
        "file": MASTER_FILENAME,
        "filename": MASTER_FILENAME,
        "flac": {
            "file": MASTER_FLAC_FILENAME if flac_triggered else None,
            "triggered": bool(flac_triggered),
            "threshold_bytes": int(flac_threshold_bytes),
        },
        "flac_filename": MASTER_FLAC_FILENAME if flac_triggered else None,
        "flac_triggered": bool(flac_triggered),
        "flac_threshold_bytes": int(flac_threshold_bytes),
        "wav_bytes": int(wav_bytes),
        "sample_rate": int(master.sr),
        "samples": int(master.pcm.size),
        "length_samples": int(master.pcm.size),
        "track_input_indices": timeline_indices,
        "timeline_input_indices": timeline_indices,
        "timeline": [
            {
                "input_index": int(entry.input_index),
                "key": _key_dict(entry.key),
                "start_sample": int(entry.start_sample),
                "length_samples": int(entry.length_samples),
                "end_sample": int(entry.end_sample),
                "trim_db": _json_float(entry.trim_db),
                "common_db": _json_float(entry.common_db),
                "dip_applied": bool(entry.dip_applied),
                "lead_notes_dropped": int(entry.lead_notes_dropped),
                "join_seam": _seam_dict(entry.join_seam) if entry.join_seam is not None else None,
            }
            for entry in master.timeline
        ],
        "wrap_seam": _seam_dict(master.wrap_seam),
        "integrated_lufs": _json_float(measured.integrated_lufs),
        "loudness": {
            "integrated_lufs": _json_float(measured.integrated_lufs),
            "true_peak_dbfs": _json_float(measured.true_peak_dbfs),
            "sample_peak_dbfs": _json_float(measured.sample_peak_dbfs),
        },
        "levelling": levelling,
    }


def _build_manifest(
    collection: LevelledCollection | RenderedCollection,
    layout: _Layout,
    recalls: Mapping[int, RecallResult],
    unrendered: Sequence[UnrenderedTrack],
    *,
    flac_triggered: bool,
    flac_threshold_bytes: int,
    wav_bytes: int,
    master_pcm16: NDArray[np.int16] | None,
) -> dict[str, object]:
    plan = collection.plan
    report = collection.report if isinstance(collection, LevelledCollection) else None
    levelled_by_index = (
        {entry.input_index: entry for entry in report.tracks} if report is not None else {}
    )
    in_master: set[int] = (
        {entry.input_index for entry in collection.master.timeline}
        if collection.master is not None
        else set()
    )
    tracks: list[dict[str, object]] = []
    for track, loop, loop_path, file_stem in zip(
        plan.tracks, collection.loops, layout.loop_paths, layout.loop_stems, strict=True
    ):
        recall = recalls.get(track.input_index)
        grid_rung = loop.rung if loop.rung is not None else track.schedule.rung
        effective_rung, suffix = _effective(grid_rung, recall)
        schedule = track.schedule
        loudness: dict[str, object] = {
            "pre_crush_lufs": _json_float(loop.pre_crush_lufs),
            "loop_pre_crush_lufs": _json_float(loop.pre_crush_lufs),
            "post_crush_lufs": _json_float(loop.post_crush_lufs),
            "loop_post_crush_lufs": _json_float(loop.post_crush_lufs),
            "post_crush_true_peak_dbfs": _json_float(loop.post_crush_true_peak_dbfs),
            "crush_shift_lu": _json_float(loop.crush_shift_lu),
        }
        levelled_entry = levelled_by_index.get(track.input_index)
        if levelled_entry is not None:
            loudness["master_integrated_after_lufs"] = _json_float(
                levelled_entry.integrated_after_lufs
            )
            loudness["master_true_peak_after_dbtp"] = _json_float(
                levelled_entry.true_peak_after_dbtp
            )
            loudness["master_integrated_before_lufs"] = _json_float(
                levelled_entry.integrated_before_lufs
            )
        source = str(track.path) if track.path is not None else None
        output = f"{LOOPS_DIRNAME}/{loop_path.name}"
        tracks.append(
            {
                "input_index": int(track.input_index),
                "path": source,
                "source": source,
                "pcm_hash": schedule.pcm_hash,
                "stem": file_stem,
                "status": "ok",
                "reason": track.reason,
                "segment": {
                    "start_s": _json_float(schedule.segment.start_s),
                    "end_s": _json_float(schedule.segment.end_s),
                    "edge": bool(schedule.segment.edge),
                    "rank": int(schedule.segment.rank),
                },
                "grid": {
                    "melody_source": schedule.melody_source,
                    "harmony_source": schedule.harmony_source,
                    "rung": grid_rung,
                    "effective_rung": effective_rung,
                    "filename_suffix": suffix,
                },
                "key": {
                    "source": _key_dict(track.source_key),
                    "target": _key_dict(track.target_key),
                },
                "source_key": _key_dict(track.source_key),
                "target_key": _key_dict(track.target_key),
                "shift_st": int(track.shift_st),
                "transpose_st": int(schedule.transpose_st),
                "unit_bars": int(schedule.tempo.unit_bars),
                "tempo_bpm": _json_float(schedule.tempo.tempo_bpm)
                if schedule.tempo.tempo_bpm is not None
                else None,
                "trim_db": _json_float(loop.trim_db),
                "common_db": _json_float(loop.common_db),
                "gain_db": _json_float(loop.trim_db + loop.common_db),
                "fits": bool(track.fits),
                "in_master": track.input_index in in_master,
                "recall": recall.to_dict() if recall is not None else None,
                "loudness": loudness,
                "seam": _seam_dict(loop.seam),
                "length_samples": int(loop.pcm.size),
                "loop_samples": int(loop.pcm.size),
                "sample_rate": int(loop.sr),
                "output": output,
                "output_filename": output,
            }
        )
    for item in sorted(unrendered, key=lambda entry: entry.input_index):
        source = str(item.path) if item.path is not None else None
        tracks.append(
            {
                "input_index": int(item.input_index),
                "path": source,
                "source": source,
                "pcm_hash": item.pcm_hash,
                "stem": item.path.stem
                if item.path is not None and item.path.stem
                else f"track-{item.input_index}",
                "status": item.status,
                "reason": item.reason,
                "fits": False,
                "in_master": False,
                "output": None,
                "output_filename": None,
            }
        )
    master_entry: dict[str, object] | None = None
    if collection.master is not None:
        assert master_pcm16 is not None  # writer finalizes before building
        master_entry = _master_entry(
            collection,
            flac_triggered=flac_triggered,
            flac_threshold_bytes=flac_threshold_bytes,
            wav_bytes=wav_bytes,
            master_pcm16=master_pcm16,
        )
    sample_rate: int | None = None
    if collection.master is not None:
        sample_rate = int(collection.master.sr)
    elif collection.loops:
        sample_rate = int(collection.loops[0].sr)
    manifest: dict[str, object] = {
        "kind": "collection",
        "manifest_version": MANIFEST_VERSION,
        "version": MANIFEST_VERSION,
        "created_by": {"name": "musso", "version": __version__},
        "collection": layout.collection_name,
        "sample_rate": sample_rate,
        "master": master_entry,
        "tracks": tracks,
    }
    return manifest


def write_collection_outputs(
    collection: LevelledCollection | RenderedCollection,
    output_dir: str | Path | None = None,
    *,
    collection_name: str | None = None,
    force: bool = False,
    overwrite: bool | None = None,
    recalls: Mapping[int, RecallResult] | None = None,
    excluded: Sequence[UnrenderedTrack] = (),
    unrendered: Sequence[UnrenderedTrack] = (),
    flac_threshold_bytes: int = FLAC_TRIGGER_BYTES,
) -> CollectionOutputs:
    """Write loops + master (when ready) + manifest for a C2/C3 collection.

    ``output_dir`` defaults to ``<cwd>/<collection>.musso``; the
    collection name defaults to ``collection_name`` (sanitized), else
    the output dir's name minus ``.musso``, else
    ``<first-stem>-set`` — the CLI passes :func:`derive_collection_name`
    of its argv inputs for the directory-input case (issue #50).
    Refuses the whole group before writing anything when a target
    exists and neither ``force`` nor ``overwrite`` is set
    (:class:`OutputExistsError`); with force every target is staged to
    ``<name>.tmp`` and ``os.replace``d, manifest last, and a stale
    ``master.flac`` from a previously triggered run is removed when
    this run does not trigger it. Raises :class:`OutputsError` on
    staging/ffmpeg failure (staged ``.tmp`` files are cleaned up;
    already-replaced files stay replaced — atomically-ish per #50).
    """
    if not isinstance(collection, LevelledCollection | RenderedCollection):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise _fail(
            "collection",
            f"must be a LevelledCollection or RenderedCollection, got {collection!r}",
        )
    if not isinstance(force, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise _fail("force", f"must be a bool, got {force!r}")
    if overwrite is not None and not isinstance(overwrite, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise _fail("overwrite", f"must be a bool or None, got {overwrite!r}")
    effective_force = bool(force or overwrite)
    threshold = _check_threshold(flac_threshold_bytes)
    plan = collection.plan
    if len(collection.loops) != len(plan.tracks):
        raise _fail(
            "collection.loops",
            f"must align with plan.tracks ({len(plan.tracks)}), got {len(collection.loops)}",
        )
    if (collection.master is None) != (not plan.master_ready):
        raise OutputsError(
            "collection.master is inconsistent with plan.master_ready "
            f"({plan.master_ready}); pass the render/level_collection output through"
        )
    for track, loop in zip(plan.tracks, collection.loops, strict=True):
        if not isinstance(loop, RenderedTrack):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail("collection.loops", f"must be RenderedTrack, got {loop!r}")
        if loop.sr != track.schedule.sr:
            raise OutputsError(
                f"input {track.input_index}: loop sr {loop.sr} != schedule sr {track.schedule.sr}"
            )
    checked_recalls = _check_recalls(plan, recalls)
    unrendered_list = [*excluded, *unrendered]
    seen_indices: set[int] = set()
    planned_indices = {track.input_index for track in plan.tracks}
    for item in unrendered_list:
        if not isinstance(item, UnrenderedTrack):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise _fail("unrendered", f"must be UnrenderedTrack, got {item!r}")
        if item.input_index in seen_indices or item.input_index in planned_indices:
            raise _fail("unrendered", f"input_index {item.input_index} duplicates a planned track")
        seen_indices.add(item.input_index)

    layout = _resolve_layout(
        plan,
        output_dir,
        collection_name,
        checked_recalls,
        [
            loop.rung if loop.rung is not None else track.schedule.rung
            for track, loop in zip(plan.tracks, collection.loops, strict=True)
        ],
        master_expected=collection.master is not None,
    )

    # No-clobber preflight of ALL targets before writing anything.
    targets: list[Path] = list(layout.loop_paths)
    if (
        layout.master_path is not None
        and layout.flac_path is not None
        and collection.master is not None
    ):
        targets.append(layout.master_path)
        if _WAV_HEADER_BYTES + 2 * int(collection.master.pcm.size) >= threshold:
            targets.append(layout.flac_path)
    targets.append(layout.manifest_path)
    if layout.output_dir.exists() and not layout.output_dir.is_dir():
        raise OutputsError(f"output dir exists and is not a directory: {layout.output_dir}")
    preflight_outputs(targets, force=effective_force)

    layout.output_dir.mkdir(parents=True, exist_ok=True)
    (layout.output_dir / LOOPS_DIRNAME).mkdir(parents=True, exist_ok=True)

    staged: list[tuple[Path, Path]] = []
    tmp_paths: list[Path] = []
    manifest: dict[str, object] = {}
    flac_triggered = False
    try:
        for loop, target in zip(collection.loops, layout.loop_paths, strict=True):
            tmp = _stage_wav(target, loop.pcm, loop.sr)
            tmp_paths.append(tmp)
            staged.append((tmp, target))

        master_pcm16: NDArray[np.int16] | None = None
        wav_bytes = 0
        if (
            collection.master is not None
            and layout.master_path is not None
            and layout.flac_path is not None
        ):
            master_pcm16 = finalize(collection.master.pcm)  # once, globally, at write
            master_tmp = _stage_wav(layout.master_path, master_pcm16, collection.master.sr)
            tmp_paths.append(master_tmp)
            staged.append((master_tmp, layout.master_path))
            wav_bytes = master_tmp.stat().st_size
            flac_triggered = wav_bytes >= threshold
            if flac_triggered:
                flac_tmp = layout.flac_path.with_name(layout.flac_path.name + ".tmp")
                tmp_paths.append(flac_tmp)
                _encode_flac(master_tmp, flac_tmp)
                staged.append((flac_tmp, layout.flac_path))

        manifest = _build_manifest(
            collection,
            layout,
            checked_recalls,
            unrendered_list,
            flac_triggered=flac_triggered,
            flac_threshold_bytes=threshold,
            wav_bytes=wav_bytes,
            master_pcm16=master_pcm16,
        )
        manifest_tmp = layout.manifest_path.with_name(layout.manifest_path.name + ".tmp")
        tmp_paths.append(manifest_tmp)
        manifest_tmp.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        staged.append((manifest_tmp, layout.manifest_path))

        for tmp, target in staged:
            os.replace(tmp, target)
        if (
            effective_force
            and collection.master is not None
            and not flac_triggered
            and layout.flac_path is not None
            and layout.flac_path.exists()
        ):
            layout.flac_path.unlink()
    except BaseException:
        for tmp in tmp_paths:
            tmp.unlink(missing_ok=True)
        raise

    return CollectionOutputs(
        collection_name=layout.collection_name,
        output_dir=layout.output_dir,
        manifest_path=layout.manifest_path,
        master_path=layout.master_path,
        flac_path=layout.flac_path if (collection.master is not None and flac_triggered) else None,
        loop_paths=layout.loop_paths,
        manifest=manifest,
    )
