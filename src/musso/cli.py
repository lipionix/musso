"""Musso command-line entry point (F1 skeleton).

Exit-code numbers are stubbed here (2 usage, 1 error, 130 interrupt);
the full exit matrix is owned by C5 and finalised there.
"""

import argparse
import sys
from collections.abc import Sequence

from musso import __version__
from musso.doctor import run_doctor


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args_list = list(argv) if argv is not None else None
        args = _build_parser().parse_args(args_list)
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

    try:
        if args.doctor:
            return run_doctor()
        # No subcommands or algorithms yet (F1 skeleton only).
        return 0
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - skeleton no-traceback wrapper
        print(f"musso: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
