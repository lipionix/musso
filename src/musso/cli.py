"""Musso command-line entry point (F1 skeleton + V0 preview, issue #106).

Exit-code numbers: 2 usage, 1 error/refusal, 130 interrupt. The full exit
matrix is owned by C5 and finalised there; V0 only needs these four.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from musso import __version__
from musso.doctor import run_doctor
from musso.preview import PreviewError, run_preview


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
    parser.add_argument("inputs", nargs="*", metavar="INPUT", help="audio file to preview")
    parser.add_argument(
        "-o",
        "--output",
        metavar="OUT",
        help="output WAV path (default: <stem>.musso-v0.wav in cwd)",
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
        output = args.output
        if output is None:
            output = f"{Path(inputs[0]).stem}.musso-v0.wav"
        print(run_preview(inputs[0], output, force=args.force))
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
    except PreviewError as exc:
        print(f"musso: error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI must never print a traceback
        print(f"musso: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
