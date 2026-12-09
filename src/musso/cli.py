"""Musso command-line entry point (R4 single-track path, issue #46).

``musso FILE`` runs the single-track pipeline in :mod:`musso.single`
(decode -> cache -> analysis -> transcription -> plan -> render ->
recall -> atomic WAV write); stdout carries the output path only.
Refusals exit 1 with no traceback. Multiple inputs (collections) are
C5's (#51) thin-slice boundary: exactly one INPUT is accepted here.

Exit codes: 2 usage, 1 error/refusal, 130 interrupt.
"""

import argparse
import sys
from collections.abc import Sequence

from musso import __version__
from musso.doctor import run_doctor
from musso.single import SingleTrackError, run_single_track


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
    parser.add_argument("inputs", nargs="*", metavar="INPUT", help="audio file to process")
    parser.add_argument(
        "-o",
        "--output",
        metavar="OUT",
        help="output WAV path (default: <stem>.musso[-L1|-L0].wav in cwd)",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="overwrite an existing output file",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        if args.doctor:
            return run_doctor()
        inputs: list[str] = args.inputs
        if len(inputs) != 1:
            parser.error("expected exactly one INPUT file")
        print(run_single_track(inputs[0], args.output, force=args.force))
        return 0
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
    except SingleTrackError as exc:
        print(f"musso: error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # CLI must never print a traceback
        print(f"musso: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
