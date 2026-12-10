"""Long-form hook calibration (#158): bench_ref gates on >=32 s fixtures.

Generates the >=32 s fixtures from ``gen_longform.py`` (unless ``--no-generate``),
runs the production pipeline via ``bench_ref.run_benchmark`` (BP transcription
on, dual-source off — report-only columns skip RMVPE), and prints the gate
table plus the A2 candidate-generation diagnostics the <32 s suites could
not measure: production candidate count, rank-1 hook IoU, and the top-3
oracle IoU (best candidate vs GT hook). Oracle >= 0.5 with rank-1 < 0.5
means selection is the bottleneck; oracle < 0.5 means generation is.

This is a measurement tool: exit 0 when the measurement completed (gate
PASS/FAIL printed for the record), 2 on usage/IO errors. The disposition
vs the V6 hook waiver is recorded in docs/DECISIONS.md, not encoded here.

Run: ``uv run python tools/spikes/bench_longform.py [--csv OUT] [--md OUT]``
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_ref  # noqa: E402
import gen_longform  # noqa: E402


def oracle_lines(rows: Sequence[bench_ref.FixtureRow]) -> list[str]:
    """Per-fixture candidate/oracle diagnostics + oracle >=0.5 count."""
    lines = ["A2 candidates (production): fid candidates rank1-IoU oracle-IoU"]
    oracle_hits = 0
    for row in rows:
        oracle = row.hook_oracle_iou
        oracle_hits += 1 if oracle is not None and oracle >= bench_ref.HOOK_IOU_MIN else 0
        oracle_s = f"{oracle:.3f}" if oracle is not None else "n/a"
        lines.append(
            f"{row.fid} candidates={row.candidate_count} rank1={row.hook_iou:.3f} oracle={oracle_s}"
        )
    lines.append(f"top-3 oracle >=0.5: {oracle_hits}/{len(rows)} (need >=8/10 scaled)")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench_longform.py",
        description="#158: production gates + A2 oracle on >=32 s fixtures.",
    )
    parser.add_argument(
        "--dir",
        metavar="DIR",
        default=None,
        help="longform fixture dir (default: gen_longform.longform_dir())",
    )
    parser.add_argument(
        "--no-generate",
        action="store_true",
        help="require existing fixtures in DIR instead of generating them",
    )
    parser.add_argument("--csv", metavar="OUT.csv", help="write per-track CSV here")
    parser.add_argument("--md", metavar="OUT.md", help="write Markdown evidence table here")
    args = parser.parse_args(list(argv) if argv is not None else None)

    directory = Path(args.dir) if args.dir else gen_longform.longform_dir()
    try:
        if not args.no_generate:
            gen_longform.write_fixtures(directory)
        elif not directory.is_dir():
            print(f"error: {directory} missing and --no-generate set", file=sys.stderr)
            return 2
        rows = bench_ref.run_benchmark(directory, with_dual=False)
        if len(rows) != len(gen_longform.SPECS_L):
            print(
                f"error: expected {len(gen_longform.SPECS_L)} fixtures in {directory}, "
                f"found {len(rows)}",
                file=sys.stderr,
            )
            return 2
        summary = bench_ref.assess_rows(rows)
        if args.csv:
            Path(args.csv).write_text(bench_ref.render_csv(rows), encoding="utf-8")
        if args.md:
            Path(args.md).write_text(bench_ref.render_markdown(rows, summary), encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"bench_longform: error: {exc}", file=sys.stderr)
        return 2
    print(bench_ref.render_markdown(rows, summary), end="")
    print("\n".join(oracle_lines(rows)))
    print(bench_ref.summarize(rows, summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
