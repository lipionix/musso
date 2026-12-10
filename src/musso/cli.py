"""Musso command-line entry point (C5 dispatch, issue #51).

``musso INPUT [INPUT...] [-o OUT] [-f] [-v] [-q]`` expands inputs in
argv order (directories alpha-sorted, audio extensions only, inline),
prepares each track through :func:`musso.single.prepare_track`
(decode -> sidecar cache/analysis -> plan; >= 2 expanded inputs run
that preparation in the C6 process pool, #52, with input-ordered
outcomes identical to sequential execution), dedupes exact duplicates
by PCM hash, then dispatches on the usable count:

- 0 usable -> exit 1 (every skipped/failed reason on stderr);
- exactly 1 usable -> the single-track loop (``run_single_track``
  tail, unchanged from R4), exit 0 even when other inputs were
  skipped, with each reason explained on stderr;
- >= 2 usable -> :func:`musso.plan.plan_collection` ->
  :func:`musso.synth.render.level_collection`, with the C4
  no-clobber preflight (:func:`musso.outputs.output_targets` +
  :func:`preflight_outputs`) *before* any collection rendering, then
  :func:`musso.outputs.write_collection_outputs`. Per-input
  failures ride along as ``UnrenderedTrack`` manifest entries:
  decode refusals (corrupt/silent/too short) and exact duplicates
  are ``skipped``, later analysis/plan exceptions are ``failed``.
  Their manifest ``input_index`` values compact-continue after the
  planned tracks (planned indices are the compact usable order
  ``plan_collection`` validates); path + reason keep identity.

stdout carries output paths only; reports go to stderr. ``-q``
suppresses the stderr report (stdout kept; error lines for a failed
run still print), ``-v`` adds per-stage ``timing:`` lines.
``-o`` with >= 2 argv INPUTS is a usage error at parse time, and
with >= 2 expanded inputs likewise (a directory is not one input
for ``-o`` purposes). The mandatory collection summary (one
``pos N ...`` line per played track, excluded/skipped/failed lines
with reasons, recovery lines for L0/L1/outlier tracks) prints on
every successful collection unless ``-q``.

Exit codes: 0 rendered / 1 runtime or refusal / 2 usage /
130 interrupt. No tracebacks.
"""

import argparse
import io
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from musso import __version__
from musso.analysis import RecallResult, recall_check
from musso.decode import (
    DecodeCorruptError,
    DecodeError,
    DecodeSilenceError,
    DecodeTooShortError,
)
from musso.doctor import run_doctor
from musso.outputs import (
    OutputExistsError,
    OutputsError,
    UnrenderedTrack,
    derive_collection_name,
    output_targets,
    preflight_outputs,
    write_collection_outputs,
)
from musso.plan import CollectionInput, CollectionPlan, expand_inputs, plan_collection
from musso.single import (
    PreparedTrack,
    SingleTrackError,
    prepare_track,
    prepare_tracks,
    run_single_track,
)
from musso.synth.render import level_collection

_SKIPPED_DECODE = (DecodeCorruptError, DecodeSilenceError, DecodeTooShortError)


def _fmt_hms(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _reason(exc: BaseException) -> str:
    return str(exc) or exc.__class__.__name__


def _parallel_workers(count: int) -> int:
    """C6 pool size: ``min(4, cpu-1)``, at least 1, never above ``count``."""
    return max(1, min(4, (os.cpu_count() or 2) - 1, count))


@dataclass(frozen=True)
class _Failure:
    """One non-rendered input: manifest entry (or expansion note)."""

    path: Path
    status: str  # "skipped" (pre-analysis refusal) | "failed" (later exception)
    reason: str
    pcm_hash: str | None = None
    in_manifest: bool = True


def _stem(track_path: Path | None, input_index: int) -> str:
    if track_path is not None and track_path.stem:
        return track_path.stem
    return f"track-{input_index}"


def _failure_lines(failures: Sequence[_Failure]) -> list[str]:
    return [f"{failure.status} {failure.path}: {failure.reason}" for failure in failures]


def _summary_lines(
    plan: CollectionPlan,
    recalls: dict[int, RecallResult],
    usable: Sequence[PreparedTrack],
    failures: Sequence[_Failure],
) -> list[str]:
    """Mandatory collection stderr summary (issue #51, R07 §6)."""
    lines: list[str] = []
    stems = [_stem(track.path, track.input_index) for track in plan.tracks]
    width = max((len(stem) for stem in stems), default=0)
    for position, track in enumerate(plan.tracks, start=1):
        schedule = track.schedule
        stem = stems[position - 1]
        recall = recalls.get(track.input_index)
        rung = recall.effective_rung if recall is not None else (schedule.rung or "L2")
        grid = f"{schedule.melody_source or '?'}/{schedule.harmony_source or '?'}"
        segment = f"{_fmt_hms(schedule.segment.start_s)}-{_fmt_hms(schedule.segment.end_s)}"
        lines.append(
            f"pos {position} {stem:<{width}} segment={segment} rung={rung} "
            f"transpose={schedule.transpose_st:+d}st grid={grid}"
        )
        if not track.fits:
            lines.append(f"excluded {stem}: {track.reason}")
        prepared = usable[track.input_index]
        downgraded = recall.downgraded if recall is not None else False
        if (
            rung in ("L0", "L1")
            or downgraded
            or not track.fits
            or prepared.record.low_tempo_confidence
        ):
            span = f"{_fmt_hms(schedule.segment.start_s)}–{_fmt_hms(schedule.segment.end_s)}"
            lines.append(
                f"recovery {stem}: re-run on a trimmed copy containing the hook "
                f"({span}) for a different segment"
            )
    lines.extend(_failure_lines(failures))
    skipped = sum(1 for failure in failures if failure.status == "skipped")
    failed = sum(1 for failure in failures if failure.status == "failed")
    lines.append(f"musso: {len(plan.tracks)} rendered, {skipped} skipped, {failed} failed")
    return lines


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="musso",
        description="Generate ambient retro loops from favorite tracks.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"musso {__version__}",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="check the environment (python, ffmpeg, packages, model, cache) and exit",
    )
    parser.add_argument(
        "inputs", nargs="*", metavar="INPUT", help="audio files or directories to process"
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="OUT",
        help="output WAV path (single input only; default: <stem>.musso[-L1|-L0].wav in cwd)",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="overwrite existing output files",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="add per-stage timing lines to the stderr report",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="suppress the stderr report (stdout output paths are kept)",
    )
    return parser


def _dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    report_stream = io.StringIO() if args.quiet else sys.stderr

    def say(line: str) -> None:
        print(line, file=report_stream)

    def timing(label: str, started: float) -> None:
        if args.verbose:
            say(f"timing: {label} {time.perf_counter() - started:.3f}s")

    # Expand in argv order (dirs alpha-sorted inline). A per-argv
    # failure (missing / not a file-or-dir) is collected like a
    # skipped track instead of aborting the remaining inputs.
    expanded: list[Path] = []
    failures: list[_Failure] = []
    for raw in args.inputs:
        try:
            paths = expand_inputs([raw])
        except (ValueError, OSError) as exc:
            failures.append(_Failure(Path(raw), "skipped", _reason(exc)))
            continue
        if not paths:
            failures.append(
                _Failure(
                    Path(raw),
                    "skipped",
                    f"directory contains no audio files: {raw}",
                    in_manifest=False,
                )
            )
        expanded.extend(paths)

    if args.output is not None and len(expanded) >= 2:
        parser.error("-o/--output is valid only with a single input")

    if (
        args.output is not None
        and len(expanded) == 1
        and Path(args.output).exists()
        and not args.force
    ):
        print(
            f"musso: error: output exists: {args.output} (use -f to overwrite)",
            file=sys.stderr,
        )
        return 1

    usable: list[PreparedTrack] = []
    seen_hashes: dict[str, Path] = {}

    def accept(path: Path, prepared: PreparedTrack) -> None:
        first = seen_hashes.get(prepared.pcm_hash)
        if first is not None:
            failures.append(
                _Failure(
                    path,
                    "skipped",
                    f"duplicate of {first} (same PCM hash {prepared.pcm_hash[:16]}...)",
                    pcm_hash=prepared.pcm_hash,
                )
            )
        else:
            seen_hashes[prepared.pcm_hash] = path
            usable.append(prepared)

    if len(expanded) == 1:
        # Single expanded input: sequential prepare (unchanged #51 path).
        path = expanded[0]
        started = time.perf_counter()
        try:
            prepared_one = prepare_track(path, report=report_stream)
        except _SKIPPED_DECODE as exc:
            failures.append(_Failure(path, "skipped", _reason(exc)))
        except DecodeError as exc:
            failures.append(_Failure(path, "failed", _reason(exc)))
        except Exception as exc:  # analysis/plan failure: never abort the run
            failures.append(_Failure(path, "failed", _reason(exc)))
        else:
            accept(path, prepared_one)
        timing(f"prepare {path.stem}", started)
    else:
        # C6 (#52): parallel prepare. Outcomes align with `expanded`
        # (input order), so usable order, failure entries and manifest
        # indices are identical to the sequential loop above; per-track
        # failures ride along as data, the batch always continues.
        outcomes = prepare_tracks(
            expanded,
            workers=_parallel_workers(len(expanded)),
            report=report_stream,
            quiet=args.quiet,
        )
        for path, outcome in zip(expanded, outcomes, strict=True):
            if outcome.prepared is None:
                failures.append(_Failure(path, outcome.status, outcome.reason))
            else:
                accept(path, outcome.prepared)
            if args.verbose:
                say(f"timing: prepare {path.stem} {outcome.elapsed_s:.3f}s")

    if not usable:
        for line in _failure_lines(failures):
            print(line, file=sys.stderr)
        print("musso: error: no usable inputs", file=sys.stderr)
        return 1

    if len(usable) == 1:
        prepared = usable[0]
        if failures:
            say(f"warning: only 1 usable input ({prepared.input_path}); rendering a single loop")
            for line in _failure_lines(failures):
                say(line)
        started = time.perf_counter()
        target = run_single_track(
            prepared.input_path,
            args.output,
            force=args.force,
            report=report_stream,
            prepared=prepared,
        )
        timing(f"render {prepared.input_path.stem}", started)
        print(target)
        return 0

    started = time.perf_counter()
    plan = plan_collection(
        [
            CollectionInput.from_sidecar(prep.schedule, prep.sidecar, path=prep.input_path)
            for prep in usable
        ]
    )
    timing("plan", started)

    recalls: dict[int, RecallResult] = {}
    for track in plan.tracks:
        rung = track.schedule.rung or "L2"
        recalls[track.input_index] = recall_check(
            track.schedule, usable[track.input_index].phrase.notes, rung
        )

    try:
        collection_name: str | None = derive_collection_name(list(args.inputs))
    except OutputsError:
        collection_name = None  # unsanitizable argv stem: fall back to anchor name

    # No-clobber preflight BEFORE any collection rendering: level_collection
    # renders in memory, so refusing here starts no render at all.
    targets = output_targets(plan, collection_name=collection_name, recalls=recalls)
    try:
        preflight_outputs(targets, force=args.force)
    except OutputExistsError:
        for line in _failure_lines(failures):
            print(line, file=sys.stderr)
        raise

    started = time.perf_counter()
    rendered = level_collection(plan)
    timing("level", started)

    unrendered = [
        UnrenderedTrack(
            input_index=len(plan.tracks) + offset,
            status=failure.status,
            reason=failure.reason,
            path=failure.path,
            pcm_hash=failure.pcm_hash,
        )
        for offset, failure in enumerate(f for f in failures if f.in_manifest)
    ]
    started = time.perf_counter()
    outputs = write_collection_outputs(
        rendered,
        collection_name=collection_name,
        force=args.force,
        recalls=recalls,
        unrendered=unrendered,
    )
    timing("write", started)

    for line in _summary_lines(plan, recalls, usable, failures):
        say(line)

    for loop_path in outputs.loop_paths:
        print(loop_path)
    if outputs.master_path is not None:
        print(outputs.master_path)
    if outputs.flac_path is not None:
        print(outputs.flac_path)
    print(outputs.manifest_path)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        if args.doctor:
            return run_doctor()
        if not args.inputs:
            parser.error("expected at least one INPUT")
        if args.output is not None and len(args.inputs) >= 2:
            parser.error("-o/--output is valid only with a single INPUT")
        return _dispatch(args, parser)
    except SystemExit as exc:
        # argparse raises SystemExit for --help/--version (0) and
        # usage errors (2); convert the code instead of propagating.
        code = exc.code
        if isinstance(code, int):
            return code
        return 0 if code is None else 2
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except (OutputExistsError, OutputsError, SingleTrackError) as exc:
        print(f"musso: error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # CLI must never print a traceback
        print(f"musso: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
