"""Single-track pipeline (R4, issue #46): the thin ``musso FILE`` slice.

``decode_once`` (F3 cache) -> sidecar cache lookup (F4) -> on a miss,
whole-track analysis A1-A6 as available (missing transcription degrades
per the A6 grid, never fatal) -> ``plan_track`` (R1/R3) -> ``render_track``
(R2, stderr report) -> ``recall_check`` (R2b) -> atomic WAV write.

Refusals (too short / silent / corrupt, existing output without ``-f``)
raise :class:`SingleTrackError`; the CLI maps it to exit 1 with no
traceback. The rendered loop's plan comes from a sidecar keyed by PCM
hash, so an immediate re-run reuses analysis and transcription wholesale
(no re-analysis, same seed, identical bytes). The rendered WAV is also
cached beside the sidecar, so a cache-hit re-run skips the render too
(the DESIGN cache-hit gate measures the whole re-run).

Whole-file rule (C-11): inputs < 32 s are the segment, no search; at
>= 32 s the A2 rank-1 candidate wins (first-24 s fallback when the
search is empty, the V0 preview's wiring). The loop-ready phrase is
persisted in ``sidecar.chosen`` (the plain-dict extension point R1
reserved) so a cache hit can re-plan without re-transcribing.
Collection dispatch (multiple inputs, directories) is C5's (#51); this
module handles exactly one track. :func:`prepare_track` exposes the
decode -> analysis -> plan stages for that reuse, and
:func:`run_single_track` renders from a prepared track unchanged.
:func:`prepare_tracks` (C6, #52) runs those stages over many tracks in
a process pool with identical, input-ordered outcomes.
"""

import fcntl
import io
import json
import math
import os
import sys
import threading
import time
import wave
from collections.abc import Callable, Generator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TextIO, cast

import numpy as np

from musso import cache as cache_mod
from musso.analysis import (
    EDGE_FRACTION,
    WHOLE_FILE_MAX_S,
    CoarseAnalysis,
    RefinedTempo,
    WholeTrackKeyAnalysis,
    analyze_coarse,
    analyze_tonic_tuning,
    bass_hint_agreement_from_hints,
    confidence_grid,
    contour_voiced_fraction,
    detect_vocal_led,
    estimate_tempo_from_pcm,
    recall_check,
    refine_tempo,
    segment_candidates,
    segment_candidates_with_vocal_from_pcm,
    segment_percussion,
    segment_stats,
    store_confidence_grid,
    store_refined_tempo,
    store_segment_candidates,
    store_segment_percussion,
    store_segment_stats,
)
from musso.decode import (
    DecodeCorruptError,
    DecodeError,
    DecodeResult,
    DecodeSilenceError,
    DecodeTooShortError,
    decode_once,
)
from musso.schedule import SegmentSchedule, plan_track
from musso.sidecar import (
    Segment as SidecarSegment,
)
from musso.sidecar import (
    Sidecar,
    Tonic,
    TonicCandidate,
    load_or_discard,
    sidecar_path,
)
from musso.sidecar import (
    save as save_sidecar,
)
from musso.synth import HOOK_SKETCH_LABEL, TARGET_I_LUFS, render_track
from musso.synth.render import RenderedTrack
from musso.transcription import (
    RMVPE_SOURCE_TYPE,
    NoteEvent,
    ProcessedLine,
    contour_from_sidecar,
    contour_to_sidecar,
    dual_source_agreement,
    notes_from_rmvpe_syllables,
    postprocess,
    rmvpe_model_path,
    select_dual_source,
    transcribe,
    transcribe_rmvpe,
    velocities_from_pcm,
)
from musso.transcription import (
    melody_confidence as melody_confidence_score,
)

__all__ = [
    "PrepareOutcome",
    "PreparedTrack",
    "SingleTrackError",
    "prepare_track",
    "prepare_tracks",
    "run_single_track",
]

FALLBACK_SEGMENT_S = 24.0  # >=32 s with an empty A2 search: first 24 s (V0 wiring)
# Post-v1 (#174) RMVPE-confirmation gate for tracks the spectral
# producer missed: accept the syllable line only with contour
# evidence (starter pins).
VOCAL_GATE_VOICED_MIN = 0.30
VOCAL_GATE_AGREEMENT_MIN = 0.25
VOCAL_GATE_MIN_SYLLABLES = 4
VOCAL_GATE_RATIO_MIN = 0.12  # above the #157 pure-sine zone (<=0.12)
USER_SEGMENT_MIN_S = 8.0  # DESIGN segment span floor; short tracks clamp to whole file
_PHRASE_KEY = "r4_phrase"
_PITCH_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_SKIPPED_DECODE = (DecodeCorruptError, DecodeSilenceError, DecodeTooShortError)
_HEARTBEAT_INTERVAL_S = 1.0  # <= 2 s budget (C6): one line per track per second while a stage runs
_SLOW_STAGE_ENV = "MUSSO_TEST_SLOW_STAGE"  # F1 test hook (helpers.apply_slow_stage_hook twin)


@contextmanager
def _file_lock(path: Path) -> Generator[None, None, None]:
    """Exclusive ``flock`` on ``path`` (released on exit / process death).

    Serializes cache writes across pool workers: the decode index +
    PCM tmp files (decode phase) and the per-PCM-hash sidecar (analysis
    phase). A same-hash duplicate waits, then sees the finished
    sidecar as a cache hit instead of racing the atomic replace.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


@contextmanager
def _stage(
    progress: Callable[[str], None] | None, stem: str, stage: str
) -> Generator[None, None, None]:
    """One progress stage: start line, per-second heartbeats, done line.

    Format: ``progress <stem>: <stage> elapsed=<s>s`` (heartbeat lines
    repeat the same shape with growing elapsed; stage end re-emits it
    as ``<stage> done elapsed=<s>s``). No-op when ``progress`` is None.
    """
    if progress is None:
        yield
        return
    started = time.perf_counter()
    progress(f"progress {stem}: {stage} elapsed=0.0s")
    stopped = threading.Event()

    def heartbeat() -> None:
        while not stopped.wait(_HEARTBEAT_INTERVAL_S):
            progress(f"progress {stem}: {stage} elapsed={time.perf_counter() - started:.1f}s")

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()
        progress(f"progress {stem}: {stage} done elapsed={time.perf_counter() - started:.1f}s")


def _slow_stage_hook() -> None:
    """Sleep ``MUSSO_TEST_SLOW_STAGE`` seconds when set (F1 helper hook).

    Production twin of ``tests/helpers.apply_slow_stage_hook``: lets the
    C6 kill test hang the transcription stage deterministically. Only
    the cache-miss build path calls it, so cache hits stay fast.
    """
    raw = os.environ.get(_SLOW_STAGE_ENV, "").strip()
    if not raw:
        return
    seconds = float(raw)
    if seconds > 0:
        time.sleep(seconds)


class SingleTrackError(Exception):
    """Refusal or pipeline failure the CLI reports without a traceback."""


@dataclass(frozen=True)
class PreparedTrack:
    """One track through decode -> analysis -> single-track plan (C5 reuse).

    ``schedule`` is the pre-collection ``plan_track`` output; ``phrase``
    is the source line recall checks compare against. ``from_cache``
    marks a sidecar cache hit (the rendered-artifact fast path may then
    apply in :func:`run_single_track`).
    """

    input_path: Path
    pcm_hash: str
    duration_s: float
    sidecar: Sidecar
    record: SidecarSegment
    phrase: ProcessedLine
    schedule: SegmentSchedule
    from_cache: bool = False


@dataclass(frozen=True)
class PrepareOutcome:
    """One ``prepare_tracks`` slot: a prepared track or its per-track failure.

    ``status`` is ``"ok"`` (``prepared`` set) or ``"skipped"`` (decode
    refusal) / ``"failed"`` (any later exception) with ``reason`` —
    the same classification the sequential CLI loop applies, computed
    in the worker so a failure never aborts the batch. ``elapsed_s``
    is the worker's own wall time for the track (verbose timing).
    """

    status: str  # "ok" | "skipped" | "failed"
    prepared: PreparedTrack | None = None
    reason: str = ""
    elapsed_s: float = 0.0


def _validate_custom_segment(
    segment: tuple[float, float], duration_s: float
) -> tuple[float, float]:
    """Clamp/validate a user segment against the proven 8-32 s envelope.

    Short tracks (< 8 s, decode floor is 6 s) admit only the whole file.
    Bounds within 1e-6 s of the edges clamp instead of refusing.
    """
    raw_start, raw_end = segment
    for name, value in (("start_s", raw_start), ("end_s", raw_end)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise SingleTrackError(f"invalid segment: {name} must be a number, got {value!r}")
        if not math.isfinite(float(value)):
            raise SingleTrackError(f"invalid segment: {name} must be finite, got {value!r}")
    start = float(raw_start)
    end = float(raw_end)
    if start < -1e-6 or end > duration_s + 1e-6 or end <= start:
        raise SingleTrackError(
            f"invalid segment {start:.2f}-{end:.2f}s for a {duration_s:.2f}s track"
        )
    start = min(max(start, 0.0), duration_s)
    end = min(max(end, 0.0), duration_s)
    min_len = min(USER_SEGMENT_MIN_S, duration_s)
    max_len = min(WHOLE_FILE_MAX_S, duration_s)
    length = end - start
    if length < min_len - 1e-9 or length > max_len + 1e-9:
        raise SingleTrackError(
            f"invalid segment {start:.2f}-{end:.2f}s: length must be "
            f"{min_len:.1f}-{max_len:.1f}s for a {duration_s:.2f}s track"
        )
    return start, end


def _load_scaffold(
    decoded: DecodeResult, resolved_cache: Path, *, report: TextIO | None = None
) -> Sidecar | None:
    """Loose cached-sidecar loader for staging: tonic + duration match only."""
    path = sidecar_path(resolved_cache, decoded.pcm_hash)
    if not path.is_file():
        return None
    sidecar = load_or_discard(path, report=report)
    if sidecar is None or sidecar.tonic is None:
        return None
    if abs(sidecar.duration_s - decoded.duration_s) > 1e-6:
        return None
    return sidecar


def _build_custom_segment(
    decoded: DecodeResult,
    resolved_cache: Path,
    say: Callable[[str], None],
    *,
    start_s: float,
    end_s: float,
    progress: Callable[[str], None] | None = None,
    stem: str = "",
    report_stream: TextIO | None = None,
) -> tuple[Sidecar, SidecarSegment, ProcessedLine, bool]:
    """Stage a user segment on an in-memory sidecar copy; never saves it.

    Whole-track scaffold comes from the cache when usable (loose loader),
    else a cold head; coarse/key/vocal-led are always recomputed because
    the sidecar stores neither the analysis tonic estimate nor vocal flag.
    The user record leads the staging segment list so ``plan_track``
    first-match selection picks it over an identical auto record.
    """
    scaffold = _load_scaffold(decoded, resolved_cache, report=report_stream)
    if scaffold is not None:
        say(f"cache: sidecar scaffold hit ({decoded.pcm_hash[:16]}...), computing user segment")
    else:
        say("cache: sidecar miss, computing analysis")
    head = _whole_track_head(
        decoded.pcm,
        decoded.sample_rate,
        decoded.pcm_hash,
        decoded.duration_s,
        decoded.peaks,
        say,
    )
    base = scaffold if scaffold is not None else head.sidecar
    staging = replace(base, segments=[*base.segments], chosen=dict(base.chosen))
    duration = decoded.duration_s
    edge = start_s < EDGE_FRACTION * duration or end_s > (1.0 - EDGE_FRACTION) * duration
    record = staging.append_segment(start_s, end_s, source="user", edge=edge)
    staging.segments.pop()
    staging.segments.insert(0, record)
    phrase = _segment_tail(
        decoded.pcm,
        decoded.sample_rate,
        staging,
        record,
        key=head.key,
        vocal_led_fired=head.vocal_led_fired,
        vocal_led_ratio=head.vocal_led_ratio,
        say=say,
        report_stream=report_stream,
        progress=progress,
        stem=stem,
    )
    staging.chosen["chosen_segment"] = {
        "start_s": start_s,
        "end_s": end_s,
        "edge": edge,
        "score": None,
        "centroid_hz": None,
    }
    staging.chosen[_PHRASE_KEY] = _phrase_to_chosen(phrase)
    if scaffold is None and head.tonic_fallback:
        say("warning: tonic undetermined; assuming C major")
    return staging, record, phrase, scaffold is not None


def prepare_track(
    input_path: str | Path,
    *,
    report: TextIO | None = None,
    cache_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
    segment: tuple[float, float] | None = None,
) -> PreparedTrack:
    """Decode once, reuse/build the sidecar analysis, plan one track.

    Decode refusals propagate as :class:`musso.decode.DecodeError`
    subtypes (the multi-input caller classifies skipped vs failed);
    analysis/planning failures propagate unchanged. Nothing renders.

    ``progress``, when given, receives one ``progress <stem>: <stage>
    elapsed=<s>s`` line at stage start, a heartbeat at least every
    ``_HEARTBEAT_INTERVAL_S`` seconds while the stage runs, a
    ``<stage> done elapsed=<s>s`` line at stage end, and a final
    ``progress <stem>: done elapsed=<s>s`` per track. Cache writes are
    flock-serialized (decode index, then per-PCM-hash sidecar) so pool
    workers — including same-hash duplicates — never race a tmp file.
    ORT sessions are per-process (created inside each worker), with
    ``intra_op_num_threads=1`` already pinned in transcription.

    ``segment=(start_s, end_s)`` stages a user-selected reference fragment
    on an in-memory copy of the sidecar (``source="user"`` record, segment
    tail recomputed for those bounds): the on-disk sidecar and the auto
    choice are never touched. Invalid bounds raise
    :class:`SingleTrackError` before any analysis runs.
    """
    stream = sys.stderr if report is None else report

    def say(line: str) -> None:
        print(line, file=stream)

    resolved_cache = cache_dir if cache_dir is not None else cache_mod.cache_dir()
    resolved_cache.mkdir(parents=True, exist_ok=True)
    stem = Path(input_path).stem or Path(input_path).name
    track_started = time.perf_counter()
    with _stage(progress, stem, "decode"), _file_lock(resolved_cache / "decode.lock"):
        decoded = decode_once(input_path, cache_dir=cache_dir)
    validated_segment = (
        _validate_custom_segment(segment, decoded.duration_s) if segment is not None else None
    )
    hash_lock = cache_mod.by_pcm_hash_dir(resolved_cache) / f"{decoded.pcm_hash}.lock"
    from_cache = False
    with _file_lock(hash_lock):
        if validated_segment is not None:
            seg_start, seg_end = validated_segment
            with _stage(progress, stem, "analysis"):
                sidecar, record, phrase, from_cache = _build_custom_segment(
                    decoded,
                    resolved_cache,
                    say,
                    start_s=seg_start,
                    end_s=seg_end,
                    progress=progress,
                    stem=stem,
                    report_stream=stream,
                )
        else:
            cached = _load_cached(decoded, resolved_cache, report=stream)
            if cached is not None:
                sidecar, record, phrase = cached
                from_cache = True
                say(f"cache: sidecar hit ({decoded.pcm_hash[:16]}...), reusing analysis")
            else:
                say("cache: sidecar miss, computing analysis")
                with _stage(progress, stem, "analysis"):
                    sidecar, record, phrase = _build_sidecar(
                        decoded,
                        resolved_cache,
                        say,
                        progress=progress,
                        stem=stem,
                        report_stream=stream,
                    )
    with _stage(progress, stem, "plan"):
        schedule = plan_track(sidecar, phrase)
    if progress is not None:
        progress(f"progress {stem}: done elapsed={time.perf_counter() - track_started:.1f}s")
    return PreparedTrack(
        input_path=Path(input_path),
        pcm_hash=decoded.pcm_hash,
        duration_s=decoded.duration_s,
        sidecar=sidecar,
        record=record,
        phrase=phrase,
        schedule=schedule,
        from_cache=from_cache,
    )


def _prepare_worker(task: tuple[str, str | None, bool]) -> PrepareOutcome:
    """Pool worker: prepare one PATH (decodes itself, F3 path shared).

    Runs in a child process: report/progress go to the inherited
    stderr fd (``os.write(2, ...)`` keeps lines whole under
    concurrency), suppressed entirely when ``quiet``. Failures are
    classified here (decode refusal -> skipped, anything else ->
    failed) and returned as data, so the batch continues and results
    stay picklable plain values.
    """
    path_str, cache_str, quiet = task
    started = time.perf_counter()

    def progress(line: str) -> None:
        if not quiet:
            os.write(2, (line + "\n").encode())

    try:
        prepared = prepare_track(
            path_str,
            report=None if not quiet else io.StringIO(),
            cache_dir=Path(cache_str) if cache_str is not None else None,
            progress=None if quiet else progress,
        )
    except _SKIPPED_DECODE as exc:
        return PrepareOutcome(
            "skipped", reason=str(exc) or exc.__class__.__name__, elapsed_s=_elapsed(started)
        )
    except Exception as exc:
        return PrepareOutcome(
            "failed", reason=str(exc) or exc.__class__.__name__, elapsed_s=_elapsed(started)
        )
    return PrepareOutcome("ok", prepared=prepared, elapsed_s=_elapsed(started))


def _elapsed(started: float) -> float:
    return time.perf_counter() - started


def prepare_tracks(
    input_paths: list[Path],
    *,
    workers: int = 1,
    report: TextIO | None = None,
    cache_dir: Path | None = None,
    quiet: bool = False,
) -> list[PrepareOutcome]:
    """Prepare many tracks, optionally in a ``ProcessPoolExecutor``.

    Outcomes align 1:1 with ``input_paths`` (input order preserved
    regardless of completion order → collection planning, manifest
    indices and failure entries identical to sequential execution).
    Exact duplicate paths are dispatched once and share the first
    outcome; same-hash duplicates from different paths are serialized
    by the per-hash flock in :func:`prepare_track` (the second sees a
    cache hit). Each worker decodes its own PATH and writes its
    sidecar atomically as it finishes (crash-safe incremental).

    ``workers <= 1`` runs sequentially in-process (``report`` honored
    for progress lines). With a pool, workers write report/progress
    to the inherited stderr fd — a custom in-process ``report``
    stream cannot cross the process boundary; ``quiet=True``
    suppresses worker output entirely.
    """
    unique_index: dict[str, int] = {}
    order: list[int] = []
    for index, path in enumerate(input_paths):
        first = unique_index.setdefault(str(path), index)
        if first == index:
            order.append(index)

    def run_one(index: int) -> PrepareOutcome:
        stream = report
        if quiet:
            stream = io.StringIO()

        def say_progress(line: str) -> None:
            if not quiet:
                print(line, file=stream if stream is not None else sys.stderr)

        started = time.perf_counter()
        try:
            prepared = prepare_track(
                input_paths[index],
                report=stream,
                cache_dir=cache_dir,
                progress=None if quiet else say_progress,
            )
        except _SKIPPED_DECODE as exc:
            return PrepareOutcome(
                "skipped", reason=str(exc) or exc.__class__.__name__, elapsed_s=_elapsed(started)
            )
        except Exception as exc:
            return PrepareOutcome(
                "failed", reason=str(exc) or exc.__class__.__name__, elapsed_s=_elapsed(started)
            )
        return PrepareOutcome("ok", prepared=prepared, elapsed_s=_elapsed(started))

    if workers <= 1 or len(order) <= 1:
        by_index: dict[int, PrepareOutcome] = {index: run_one(index) for index in order}
    else:
        tasks = [
            (
                str(input_paths[index]),
                str(cache_dir) if cache_dir is not None else None,
                quiet,
            )
            for index in order
        ]
        with ProcessPoolExecutor(max_workers=min(workers, len(order))) as pool:
            futures = [pool.submit(_prepare_worker, task) for task in tasks]
            by_index = {
                index: future.result() for index, future in zip(order, futures, strict=True)
            }
    outcomes: list[PrepareOutcome] = []
    for path in input_paths:
        outcomes.append(by_index[unique_index[str(path)]])
    return outcomes


def _fmt_hms(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _chosen_record(sidecar: Sidecar) -> SidecarSegment | None:
    """The segment ``plan_track`` will plan from (chosen record, else rank-1)."""
    chosen = sidecar.chosen.get("chosen_segment")
    if isinstance(chosen, dict):
        chosen_map = cast(dict[str, object], chosen)
        start = chosen_map.get("start_s")
        end = chosen_map.get("end_s")
        if (
            isinstance(start, (int, float))
            and not isinstance(start, bool)
            and (isinstance(end, (int, float)) and not isinstance(end, bool))
        ):
            for record in sidecar.segments:
                if (
                    abs(record.start_s - float(start)) < 1e-9
                    and abs(record.end_s - float(end)) < 1e-9
                ):
                    return record

    def rank_key(record: SidecarSegment) -> tuple[int, float, float]:
        if record.score is None:
            return (1, 0.0, record.start_s)
        return (0, -record.score, record.start_s)

    return min(sidecar.segments, key=rank_key) if sidecar.segments else None


def _phrase_note_row(note: NoteEvent) -> list[object]:
    row: list[object] = [note.start, note.duration, note.midi, note.confidence]
    if note.velocity != 1.0 or note.bend_start_st != 0.0 or note.bend_end_st != 0.0:
        row.extend([note.velocity, note.bend_start_st, note.bend_end_st])
    return row


def _phrase_to_chosen(phrase: ProcessedLine) -> dict[str, object]:
    return {
        "notes": [_phrase_note_row(note) for note in phrase.notes],
        "phrase_len_s": phrase.phrase_len_s,
        "transpose_st": phrase.transpose_st,
        "min_gap_s": phrase.min_gap_s,
    }


def _phrase_from_chosen(chosen: dict[str, object]) -> ProcessedLine | None:
    """Rebuild the persisted phrase, or ``None`` when absent/malformed."""
    raw_obj: object = chosen.get(_PHRASE_KEY)
    if not isinstance(raw_obj, dict):
        return None
    raw = cast(dict[str, object], raw_obj)
    notes_raw = raw.get("notes")
    phrase_len = raw.get("phrase_len_s")
    transpose = raw.get("transpose_st")
    min_gap = raw.get("min_gap_s")
    if not isinstance(notes_raw, list):
        return None
    if (
        isinstance(phrase_len, bool)
        or not isinstance(phrase_len, (int, float))
        or not math.isfinite(float(phrase_len))
        or float(phrase_len) < 0.0
    ):
        return None
    if isinstance(transpose, bool) or not isinstance(transpose, int):
        return None
    if (
        isinstance(min_gap, bool)
        or not isinstance(min_gap, (int, float))
        or not math.isfinite(float(min_gap))
        or float(min_gap) < 0.0
    ):
        return None
    notes: list[NoteEvent] = []
    for row in cast(list[object], notes_raw):
        if not isinstance(row, list) or len(cast(list[object], row)) not in (4, 7):
            return None
        values = cast(list[object], row)
        start, duration, midi, confidence = values[:4]
        velocity: object = values[4] if len(values) == 7 else 1.0
        bend_start: object = values[5] if len(values) == 7 else 0.0
        bend_end: object = values[6] if len(values) == 7 else 0.0
        if (
            isinstance(start, bool)
            or isinstance(duration, bool)
            or isinstance(confidence, bool)
            or isinstance(velocity, bool)
            or isinstance(bend_start, bool)
            or isinstance(bend_end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(duration, (int, float))
            or not isinstance(confidence, (int, float))
            or not isinstance(velocity, (int, float))
            or not isinstance(bend_start, (int, float))
            or not isinstance(bend_end, (int, float))
            or isinstance(midi, bool)
            or not isinstance(midi, int)
            or not 0 <= midi <= 127
            or not math.isfinite(float(start))
            or float(start) < 0.0
            or not math.isfinite(float(duration))
            or float(duration) < 0.0
            or not math.isfinite(float(confidence))
            or float(confidence) < 0.0
            or not math.isfinite(float(velocity))
            or not 0.0 <= float(velocity) <= 1.0
            or not math.isfinite(float(bend_start))
            or not -12.0 <= float(bend_start) <= 12.0
            or not math.isfinite(float(bend_end))
            or not -12.0 <= float(bend_end) <= 12.0
        ):
            return None
        notes.append(
            NoteEvent(
                start=float(start),
                duration=float(duration),
                midi=int(midi),
                confidence=float(confidence),
                velocity=float(velocity),
                bend_start_st=float(bend_start),
                bend_end_st=float(bend_end),
            )
        )
    return ProcessedLine(
        notes=tuple(notes),
        phrase_len_s=float(phrase_len),
        transpose_st=int(transpose),
        min_gap_s=float(min_gap),
    )


def _load_cached(
    decoded: DecodeResult, resolved_cache: Path, *, report: TextIO | None = None
) -> tuple[Sidecar, SidecarSegment, ProcessedLine] | None:
    """Sidecar + chosen record + phrase on a usable cache hit, else ``None``."""
    path = sidecar_path(resolved_cache, decoded.pcm_hash)
    if not path.is_file():
        return None
    sidecar = load_or_discard(path, report=report)
    if sidecar is None or sidecar.tonic is None:
        return None
    if abs(sidecar.duration_s - decoded.duration_s) > 1e-6:
        return None
    record = _chosen_record(sidecar)
    if record is None or record.rung is None:
        return None
    if record.tempo_bpm is None or record.bar_phase_s is None or record.unit_bars is None:
        return None
    phrase = _phrase_from_chosen(sidecar.chosen)
    if phrase is None:
        return None
    return sidecar, record, phrase


@dataclass(frozen=True)
class _WholeTrackHead:
    """Whole-track scaffold + analysis projections shared by both paths."""

    sidecar: Sidecar
    coarse: CoarseAnalysis
    key: WholeTrackKeyAnalysis
    vocal_led_fired: bool
    vocal_led_ratio: float
    tonic_fallback: bool


def _whole_track_head(
    pcm: np.ndarray,
    sr: int,
    pcm_hash: str,
    duration_s: float,
    peaks: np.ndarray,
    say: Callable[[str], None],
) -> _WholeTrackHead:
    """Coarse analysis, tonic/tuning, vocal-led flag, empty segment scaffold."""
    coarse = analyze_coarse(pcm, sample_rate=sr)
    key = analyze_tonic_tuning(coarse)

    # Vocal-led producer (#157): when it fires, segment scoring gains the
    # A2b vocal term and the melody line becomes the dual-source selection.
    # Pure read of the coarse analysis — silent tracks keep the v1 path.
    vocal_led = detect_vocal_led(coarse)
    if vocal_led.fired:
        say(
            f"vocal-led track detected (median peak ratio "
            f"{vocal_led.median_peak_ratio:.3f}); dual-source transcription "
            f"+ vocal-term segment scoring"
        )

    tonic: Tonic
    tonic_fallback = False
    if key.tonic.tonic_pc is None or key.tonic.mode is None or len(key.tonic.top2) < 2:
        tonic_fallback = True
        tonic = Tonic(
            tonic_pc=0,
            mode="major",
            top2=(
                TonicCandidate(tonic_pc=0, mode="major", correlation=0.0),
                TonicCandidate(tonic_pc=0, mode="minor", correlation=0.0),
            ),
            margin=0.0,
        )
    else:
        top1, top2 = key.tonic.top2[0], key.tonic.top2[1]
        tonic = Tonic(
            tonic_pc=key.tonic.tonic_pc,
            mode=key.tonic.mode,
            top2=(
                TonicCandidate(
                    tonic_pc=top1.tonic_pc, mode=top1.mode, correlation=top1.correlation
                ),
                TonicCandidate(
                    tonic_pc=top2.tonic_pc, mode=top2.mode, correlation=top2.correlation
                ),
            ),
            margin=key.tonic.margin,
        )

    sidecar = Sidecar(
        pcm_hash=pcm_hash,
        duration_s=duration_s,
        peaks=[(float(row[0]), float(row[1])) for row in peaks],
        tuning_cents=key.tuning_cents,
        tonic=tonic,
    )
    return _WholeTrackHead(
        sidecar=sidecar,
        coarse=coarse,
        key=key,
        vocal_led_fired=vocal_led.fired,
        vocal_led_ratio=vocal_led.median_peak_ratio,
        tonic_fallback=tonic_fallback,
    )


def _build_sidecar(
    decoded: DecodeResult,
    resolved_cache: Path,
    say: Callable[[str], None],
    *,
    progress: Callable[[str], None] | None = None,
    stem: str = "",
    report_stream: TextIO | None = None,
) -> tuple[Sidecar, SidecarSegment, ProcessedLine]:
    """Cold path: whole-track head, auto segment choice, segment tail.

    Persists the result to the sidecar cache (the only save site). The
    segment-local work itself lives in :func:`_segment_tail`, shared with
    the staged user-segment path in :func:`prepare_track`.
    """
    pcm = decoded.pcm
    sr = decoded.sample_rate
    head = _whole_track_head(pcm, sr, decoded.pcm_hash, decoded.duration_s, decoded.peaks, say)
    sidecar = head.sidecar
    coarse = head.coarse

    # Segment choice (C-11 whole-file rule, else A2 rank-1).
    if decoded.duration_s < WHOLE_FILE_MAX_S:
        record = sidecar.append_segment(0.0, decoded.duration_s, source="auto")
        sidecar.chosen["chosen_segment"] = {
            "start_s": 0.0,
            "end_s": decoded.duration_s,
            "edge": False,
            "score": None,
            "centroid_hz": None,
        }
    else:
        if head.vocal_led_fired:
            ranked_vocal = segment_candidates_with_vocal_from_pcm(coarse, pcm, sample_rate=sr)
            chosen = store_segment_candidates(
                sidecar,
                tuple(item.candidate for item in ranked_vocal),
                presorted=True,
            )
        else:
            chosen = store_segment_candidates(sidecar, segment_candidates(coarse))
        if chosen is None:
            record = sidecar.append_segment(
                0.0, min(FALLBACK_SEGMENT_S, decoded.duration_s), source="auto"
            )
            sidecar.chosen["chosen_segment"] = {
                "start_s": record.start_s,
                "end_s": record.end_s,
                "edge": False,
                "score": None,
                "centroid_hz": None,
            }
        else:
            record = next(
                item
                for item in sidecar.segments
                if item.start_s == chosen.start_s and item.end_s == chosen.end_s
            )
    phrase = _segment_tail(
        pcm,
        sr,
        sidecar,
        record,
        key=head.key,
        vocal_led_fired=head.vocal_led_fired,
        vocal_led_ratio=head.vocal_led_ratio,
        say=say,
        report_stream=report_stream,
        progress=progress,
        stem=stem,
    )
    sidecar.chosen[_PHRASE_KEY] = _phrase_to_chosen(phrase)
    if head.tonic_fallback:
        say("warning: tonic undetermined; assuming C major")
    save_sidecar(sidecar, base=resolved_cache)
    return sidecar, record, phrase


def _segment_tail(
    pcm: np.ndarray,
    sr: int,
    sidecar: Sidecar,
    record: SidecarSegment,
    *,
    key: WholeTrackKeyAnalysis,
    vocal_led_fired: bool,
    vocal_led_ratio: float = 0.0,
    say: Callable[[str], None],
    report_stream: TextIO | None = None,
    progress: Callable[[str], None] | None = None,
    stem: str = "",
) -> ProcessedLine:
    """Segment-local A4-A6 tail for one appended record; returns the phrase.

    Mutates ``record`` (and identity-checked stores on ``sidecar``) exactly
    as the auto path always did. Phrase storage and saving stay with the
    caller so a staged user segment never reaches the on-disk sidecar.
    """
    segment_duration_s = record.end_s - record.start_s

    # A4 flux tempo on the segment, then A4b refinement from BP notes.
    flux = estimate_tempo_from_pcm(pcm, start_s=record.start_s, end_s=record.end_s, sample_rate=sr)
    lo = int(round(record.start_s * sr))
    hi = int(round(record.end_s * sr))
    chunk = pcm[lo:hi]
    if chunk.size == 0:
        raise SingleTrackError(f"empty segment {record.start_s}-{record.end_s} s has no audio")
    selection_confidence: float | None = None
    with _stage(progress, stem, "transcription"):
        _slow_stage_hook()
        transcription = transcribe(chunk, sr, report=report_stream)
        if transcription is not None and (vocal_led_fired or rmvpe_model_path().is_file()):
            # Dual-source selection (#157/#27): BP posteriorgram/stats stay
            # (DESIGN §7 shared inference); only the note line is replaced
            # by the selection. RMVPE unavailable -> empty line -> selection
            # falls back to the BP notes unchanged. Post-v1 source-cue: the
            # RMVPE line is segmented into syllables (voicing-gap splits +
            # per-syllable bends) instead of pitch-jump notes, so same-pitch
            # flow keeps its syllable onsets instead of merging into bars.
            # Post-v1 (#174): when the spectral producer did not fire but
            # RMVPE weights are present, the syllable line must pass an
            # evidence gate (voiced fraction + BP agreement + syllable
            # count) before it replaces the BP line.
            rmvpe = transcribe_rmvpe(chunk, sr, report=report_stream)
            if rmvpe is None:
                rm_notes = ()
            else:
                rm_notes = notes_from_rmvpe_syllables(rmvpe.contour.f0_hz, rmvpe.contour.voicing)
            accepted = rmvpe is not None and bool(rm_notes)
            if accepted and not vocal_led_fired:
                assert rmvpe is not None
                f0_track = rmvpe.contour.f0_hz
                voiced_frac = float(np.mean(f0_track > 0.0)) if f0_track.size else 0.0
                gate_agreement = dual_source_agreement(transcription.notes, rm_notes)
                accepted = (
                    voiced_frac >= VOCAL_GATE_VOICED_MIN
                    and gate_agreement >= VOCAL_GATE_AGREEMENT_MIN
                    and len(rm_notes) >= VOCAL_GATE_MIN_SYLLABLES
                    and vocal_led_ratio > VOCAL_GATE_RATIO_MIN
                )
                if not accepted:
                    say(
                        "vocal gate: RMVPE syllable line rejected "
                        f"(voiced {voiced_frac:.2f}, agreement {gate_agreement:.2f}, "
                        f"syllables {len(rm_notes)}, ratio {vocal_led_ratio:.2f}); "
                        "keeping Basic Pitch line"
                    )
            if accepted or vocal_led_fired:
                selection = select_dual_source(
                    transcription.notes, rm_notes if accepted else (), vocal_led=True
                )
                transcription = replace(transcription, notes=selection.notes)
                selection_confidence = (
                    selection.confidence
                    if selection.notes and selection.source == RMVPE_SOURCE_TYPE
                    else None
                )
                say(
                    f"dual-source selection: {selection.source} "
                    f"(agreement {selection.agreement:.3f})"
                )

    if transcription is not None and transcription.notes:
        # Post-v1 source-cue: per-note rendered velocity from source PCM
        # onset energy (segment-local chunk), preserving syllable/BP
        # accent patterns the lead/bass voices previously ignored.
        vels = velocities_from_pcm(transcription.notes, chunk, sr)
        transcription = replace(
            transcription,
            notes=tuple(
                replace(note, velocity=vel)
                for note, vel in zip(transcription.notes, vels, strict=True)
            ),
        )

    bass_agreement: float | None = None
    key_disagreement = False
    if transcription is not None:
        refined = refine_tempo(flux, transcription.notes, duration_s=segment_duration_s)
        store_refined_tempo(record, refined)
        winner = refined.estimate
        stats = segment_stats(
            transcription,
            winner,
            tuning_cents=key.tuning_cents,
            tonic=key.tonic if key.tonic.tonic_pc is not None else None,
        )
        store_segment_stats(sidecar, record, stats)
        phrase = postprocess(
            transcription.notes,
            bar_period_s=4.0 * 60.0 / winner.tempo_bpm,
            bar_phase_s=winner.bar_phase_s,
        )
        record.melody_confidence = melody_confidence_score(transcription, segment_duration_s)
        if selection_confidence is not None:
            # Post-v1 source-cue: the BP-shaped score penalises a monophonic
            # RMVPE syllable line twice over (coverage: syllables are
            # legitimately sparse; dominant share: BP polyphony terms do
            # not apply), collapsing syllabic vocal lines to chord-tone even when
            # the syllable line is strong. The dual-source selection
            # confidence (duration-weighted voicing boosted by BP
            # agreement) is the right estimator for this line.
            record.melody_confidence = selection_confidence
        contour_f0, contour_voiced = contour_from_sidecar(contour_to_sidecar(transcription))
        record.contour_f0_hz = list(contour_f0)
        record.contour_voiced = list(contour_voiced)
        bass_agreement = bass_hint_agreement_from_hints(stats.bass_root_hints)
        key_disagreement = stats.key_disagreement
    else:
        say("warning: transcription unavailable; degrading per confidence grid")
        store_refined_tempo(
            record,
            RefinedTempo(estimate=flux, source="flux", flux_estimate=flux),
        )
        winner = flux
        phrase = postprocess(())

    # Post-v1 source-cue: source-derived percussion cues on the winner's
    # tempo grid (works for both transcription branches).
    store_segment_percussion(
        record,
        segment_percussion(
            chunk,
            sr=sr,
            tempo_bpm=winner.tempo_bpm,
            bar_phase_s=winner.bar_phase_s,
            duration_s=segment_duration_s,
        ),
    )

    grid = confidence_grid(
        melody_confidence=record.melody_confidence,
        contour_voiced_fraction=contour_voiced_fraction(record.contour_voiced),
        tonic_margin=key.tonic.margin,
        bass_hint_agreement=bass_agreement,
        key_disagreement=key_disagreement,
        edge=record.edge,
        tuning_cents=key.tuning_cents,
        tempo_confidence=winner.tempo_confidence,
    )
    store_confidence_grid(sidecar, record, grid)
    return phrase


def _write_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    """Atomic mono int16 WAV write (tmp beside the target, then replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with wave.open(str(tmp), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(pcm.astype("<i2", copy=False).tobytes())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _artifact_paths(
    cache_base: Path, pcm_hash: str, segment_key: str | None = None
) -> tuple[Path, Path]:
    """Rendered-WAV + report-meta cache paths beside the sidecar.

    Auto records keep the legacy ``<pcm_hash>`` key; user records carry a
    segment-suffixed key so two fragments of one track never share a WAV.
    """
    directory = cache_mod.by_pcm_hash_dir(cache_base)
    key = segment_key if segment_key is not None else pcm_hash
    return directory / f"{key}.wav", directory / f"{key}.render.json"


def _segment_artifact_key(pcm_hash: str, record: SidecarSegment, sr: int) -> str | None:
    """Segment-suffixed artifact key for user records, else ``None`` (legacy)."""
    if record.source != "user":
        return None
    lo = int(round(record.start_s * sr))
    hi = int(round(record.end_s * sr))
    return f"{pcm_hash}-{lo}-{hi}"


def _read_wav_pcm(path: Path, expected_sr: int) -> np.ndarray | None:
    try:
        with wave.open(str(path), "rb") as wav:
            if (
                wav.getnchannels() != 1
                or wav.getsampwidth() != 2
                or wav.getframerate() != expected_sr
                or wav.getnframes() == 0
            ):
                return None
            raw = wav.readframes(wav.getnframes())
    except (wave.Error, OSError):
        return None
    pcm = np.frombuffer(raw, dtype="<i2")
    return pcm.copy() if pcm.size else None


def _load_artifact(
    cache_base: Path,
    pcm_hash: str,
    *,
    sr: int,
    segment_key: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
) -> tuple[np.ndarray, str] | None:
    """Cached render on a valid hit: ``(pcm, hook report line)`` else ``None``."""
    wav_path, meta_path = _artifact_paths(cache_base, pcm_hash, segment_key)
    if not wav_path.is_file() or not meta_path.is_file():
        return None
    try:
        meta_obj: object = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta_obj, dict):
        return None
    meta = cast(dict[str, object], meta_obj)
    if meta.get("sr") != sr:
        return None
    if segment_key is not None:
        if meta.get("source") != "user":
            return None
        for field, expected in (("start_s", start_s), ("end_s", end_s)):
            value = meta.get(field)
            if (
                expected is None
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
                or abs(float(value) - expected) > 1e-6
            ):
                return None
    grid_label = meta.get("grid_label")
    if grid_label is not None and not isinstance(grid_label, str):
        return None
    numbers: dict[str, float] = {}
    for field in ("bus_before", "bus_after", "hiss_db", "gr_db", "tp_db"):
        value = meta.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(float(value)):
            return None
        numbers[field] = float(value)
    seam_passed = meta.get("seam_passed")
    if not isinstance(seam_passed, bool):
        return None
    pcm = _read_wav_pcm(wav_path, sr)
    if pcm is None:
        return None
    prefix = f"{grid_label} | " if isinstance(grid_label, str) and grid_label else ""
    line = (
        f"{prefix}{HOOK_SKETCH_LABEL} | bus {numbers['bus_before']:.2f} -> "
        f"{numbers['bus_after']:.2f} LUFS (target {TARGET_I_LUFS:.2f}), "
        f"GR {numbers['gr_db']:.2f} dB, seam passed={seam_passed}"
    )
    return pcm, line


def _store_artifact(
    cache_base: Path,
    pcm_hash: str,
    rendered: RenderedTrack,
    *,
    segment_key: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
) -> None:
    """Cache the rendered WAV + the fields its stderr report line needs."""
    wav_path, meta_path = _artifact_paths(cache_base, pcm_hash, segment_key)
    sr = rendered.sr
    _write_wav(wav_path, rendered.pcm, sr)
    meta: dict[str, object] = {
        "sr": sr,
        "grid_label": rendered.grid_label,
        "bus_before": float(rendered.bus_lufs_before_db),
        "bus_after": float(rendered.bus_lufs_after_db),
        "hiss_db": float(rendered.hiss_rms_db_re_bus),
        "gr_db": float(rendered.gain_reduction_db),
        "tp_db": float(rendered.post_crush_true_peak_dbfs),
        "seam_passed": bool(rendered.seam.passed),
        "source": "user" if segment_key is not None else "auto",
        "start_s": float(start_s) if start_s is not None else None,
        "end_s": float(end_s) if end_s is not None else None,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = meta_path.with_name(meta_path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp, meta_path)
    finally:
        if tmp.exists():
            tmp.unlink()


def run_single_track(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    force: bool = False,
    report: TextIO | None = None,
    cache_dir: Path | None = None,
    prepared: PreparedTrack | None = None,
    segment: tuple[float, float] | None = None,
) -> Path:
    """Render one input file to its standalone loop; return the output path.

    ``output_path=None`` defaults to ``<stem>.musso<suffix>.wav`` in the
    current directory, the suffix from the effective (post-recall) rung.
    Raises :class:`SingleTrackError` on refusal; decode failures surface
    with their decode message verbatim. ``prepared`` (from
    :func:`prepare_track`) skips the decode/analysis/plan stages; the
    render/recall/report/write tail is identical either way.
    """
    stream = sys.stderr if report is None else report

    def say(line: str) -> None:
        print(line, file=stream)

    explicit_target = Path(output_path) if output_path is not None else None
    if explicit_target is not None and explicit_target.exists() and not force:
        raise SingleTrackError(f"output exists: {explicit_target} (use -f to overwrite)")

    if prepared is None:
        try:
            prepared = prepare_track(
                input_path, report=stream, cache_dir=cache_dir, segment=segment
            )
        except DecodeError as exc:
            raise SingleTrackError(str(exc)) from exc

    sidecar, record, phrase = prepared.sidecar, prepared.record, prepared.phrase
    schedule = prepared.schedule
    resolved_cache = cache_dir if cache_dir is not None else cache_mod.cache_dir()
    segment_key = _segment_artifact_key(prepared.pcm_hash, prepared.record, schedule.sr)
    artifact = (
        _load_artifact(
            resolved_cache,
            prepared.pcm_hash,
            sr=schedule.sr,
            segment_key=segment_key,
            start_s=prepared.record.start_s,
            end_s=prepared.record.end_s,
        )
        if prepared.from_cache or segment_key is not None
        else None
    )
    rendered_pcm: np.ndarray
    rendered_sr: int
    if artifact is not None:
        rendered_pcm, hook_line = artifact
        rendered_sr = schedule.sr
        say("cache: rendered artifact hit, reusing WAV")
        say(hook_line)
    else:
        rendered = render_track(schedule, report=stream)
        rendered_pcm = rendered.pcm
        rendered_sr = rendered.sr
        try:
            _store_artifact(
                resolved_cache,
                prepared.pcm_hash,
                rendered,
                segment_key=segment_key,
                start_s=prepared.record.start_s,
                end_s=prepared.record.end_s,
            )
        except OSError as exc:
            say(f"warning: could not cache rendered artifact: {exc}")
    rung = schedule.rung if schedule.rung is not None else "L2"
    recall = recall_check(schedule, phrase.notes, rung, report=stream)

    if explicit_target is not None:
        target = explicit_target
    else:
        target = Path.cwd() / f"{Path(input_path).stem}.musso{recall.filename_suffix}.wav"
    if target.exists() and not force:
        raise SingleTrackError(f"output exists: {target} (use -f to overwrite)")

    tonic = sidecar.tonic
    tonic_name = _PITCH_NAMES[tonic.tonic_pc] if tonic is not None else "?"
    tonic_mode = tonic.mode if tonic is not None else "?"
    whole = record.start_s == 0.0 and abs(record.end_s - prepared.duration_s) < 1e-9
    say(
        f"segment: {_fmt_hms(record.start_s)}–{_fmt_hms(record.end_s)} "
        f"({record.start_s:.2f}-{record.end_s:.2f} s{', whole file' if whole else ''})  "
        f"tonic: {tonic_name} {tonic_mode}"
    )
    plan_line = (
        f"rung: {recall.effective_rung} "
        f"(grid melody={schedule.melody_source} harmony={schedule.harmony_source} "
        f"rung={rung}) transpose: {schedule.transpose_st:+d} st"
    )
    if schedule.tempo.tempo_bpm is not None:
        plan_line += (
            f"  tempo: {schedule.tempo.tempo_bpm:.1f} bpm, "
            f"unit {schedule.tempo.unit_bars} bars, phase {schedule.tempo.bar_phase_s:.3f} s"
        )
    plan_line += f"  loop: {schedule.loop_length_samples / rendered_sr:.2f} s"
    say(plan_line)
    if record.tuning_offset:
        say("musso: warning: tuning offset beyond grid threshold")
    if record.low_tempo_confidence:
        say("musso: warning: low tempo confidence")
    if record.edge:
        say("musso: warning: chosen segment touches a track edge")
    if recall.effective_rung in ("L0", "L1") or recall.downgraded or record.low_tempo_confidence:
        say(
            "recovery: re-run on a trimmed copy containing the hook "
            f"({_fmt_hms(record.start_s)}–{_fmt_hms(record.end_s)}) "
            "for a different segment"
        )
    _write_wav(target, rendered_pcm, rendered_sr)
    return target
