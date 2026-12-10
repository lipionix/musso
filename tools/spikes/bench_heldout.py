"""V2b held-out benchmark (issue #55): #54 gates on the held-out set.

Thin runner over ``bench_ref.py`` (issue #54): same production
pipeline, same four pre-registered gates unchanged (hook IoU >= 0.5,
note pitch-class F1 >= 0.5 on the production Basic Pitch line,
BPM/bar within +-2%), scaled needs via ``bench_ref.assess_rows``
(``ceil(0.8n)`` / ``ceil(0.7n)``; at n=48: 39 / 34 / 39 / 39). Tonic
PC/mode is report-only, exactly as in #54. No metric or threshold is
redefined here; this tool only joins each measured row back to its
ground-truth cell (tempo band x mode x texture x style) and reports
per-cell and per-stratum counts.

BP-on-mix vs BP-on-stem A/B: N/A — no separation/stem source has been
adopted (the production pipeline transcribes the decoded mix;
``musso.single``/``musso.transcription`` consume mix PCM), so there
is no stem to run BP on. Recorded per issue #55 scope; revisit if a
separation source is ever adopted.

Verdict routing is inherited from #54: a gate miss is routed to the
existing conditional task (V2c #56), not waived here. The full
48-fixture run (Basic Pitch; dual-source RMVPE columns opt-in via
``--dual``) is the manual/PR-evidence path; pytest covers cell
arithmetic and single-fixture integrations only
(``tests/test_heldout.py``).

Run: ``uv run python tools/spikes/gen_heldout.py`` first, then
``uv run python tools/spikes/bench_heldout.py [--dir DIR] [--csv FILE]
[--md FILE] [--no-transcription] [--dual]``. Exit 0 when every gate
passes, 1 on any gate failure, 2 on usage/IO errors. Generated audio
lives in the bench cache only, never committed.
"""

import argparse
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_ref  # noqa: E402
import gen_heldout  # noqa: E402

from musso.decode import decode_once  # noqa: E402

STEM_AB_NA_REASON = (
    "BP-on-mix vs BP-on-stem A/B: N/A — no separation/stem source adopted "
    "(production transcribes the decoded mix); revisit if one is adopted"
)

# (tempo_band, mode, texture, style) — gen_heldout.Cell.
Cell = gen_heldout.Cell

# Stratum label per gate dimension, for the marginal table.
_DIMENSIONS = ("tempo_band", "mode", "texture", "style")


@dataclass(frozen=True)
class HeldoutPair:
    """One held-out fixture: ground truth joined with its measured row."""

    gt: dict[str, object]
    row: bench_ref.FixtureRow

    @property
    def cell(self) -> Cell:
        return cell_of_gt(self.gt)


def cell_of_gt(gt: dict[str, object]) -> Cell:
    """Stratification cell from a held-out ground-truth dict."""
    for key in ("mode", "texture", "style"):
        if key not in gt:
            raise ValueError(f"{gt.get('id', '?')}: ground truth missing {key!r}")
    return (
        gen_heldout.tempo_band(float(cast(float | int, gt["bpm"]))),
        str(gt["mode"]),
        str(gt["texture"]),
        str(gt["style"]),
    )


def run_heldout(
    directory: Path, *, with_transcription: bool = True, with_dual: bool = False
) -> tuple[HeldoutPair, ...]:
    """Benchmark every held-out fixture in ``directory`` (GT-joined rows)."""
    pairs: list[HeldoutPair] = []
    for gt in bench_ref.load_fixtures(directory):
        cell_of_gt(gt)  # raises early on a non-held-out ground-truth dict
        decoded = decode_once(directory / f"{gt['id']}.wav")
        row = bench_ref.benchmark_pcm(
            gt,
            decoded.pcm,
            decoded.sample_rate,
            with_transcription=with_transcription,
            with_dual=with_dual,
        )
        pairs.append(HeldoutPair(gt=gt, row=row))
    return tuple(pairs)


def cell_summaries(pairs: Sequence[HeldoutPair]) -> dict[Cell, bench_ref.GateSummary]:
    """Per-cell gate counts (scaled needs at the cell's own n)."""
    by_cell: dict[Cell, list[bench_ref.FixtureRow]] = defaultdict(list)
    for pair in pairs:
        by_cell[pair.cell].append(pair.row)
    return {cell: bench_ref.assess_rows(rows) for cell, rows in sorted(by_cell.items())}


def _stratum_value(pair: HeldoutPair, dimension: str) -> str:
    cell = pair.cell
    return {
        "tempo_band": cell[0],
        "mode": cell[1],
        "texture": cell[2],
        "style": cell[3],
    }[dimension]


def stratum_summaries(
    pairs: Sequence[HeldoutPair], dimension: str
) -> dict[str, bench_ref.GateSummary]:
    """Marginal gate counts for one dimension (e.g. all sparse fixtures)."""
    if dimension not in _DIMENSIONS:
        raise ValueError(f"dimension: need one of {_DIMENSIONS}, got {dimension!r}")
    by_value: dict[str, list[bench_ref.FixtureRow]] = defaultdict(list)
    for pair in pairs:
        by_value[_stratum_value(pair, dimension)].append(pair.row)
    return {value: bench_ref.assess_rows(rows) for value, rows in sorted(by_value.items())}


def _gate_counts(summary: bench_ref.GateSummary) -> str:
    return (
        f"hook {summary.hook_count}/{summary.n} | "
        f"F1 {summary.note_f1_count}/{summary.n} | "
        f"bpm {summary.bpm_count}/{summary.n} | "
        f"bar {summary.bar_count}/{summary.n} | "
        f"tonic {summary.tonic_match_count}/{summary.n}"
    )


def _fmt_opt(value: float | None, spec: str = ".3f") -> str:
    return format(value, spec) if value is not None else "n/a"


def render_markdown(
    pairs: Sequence[HeldoutPair],
    summary: bench_ref.GateSummary,
    cells: dict[Cell, bench_ref.GateSummary],
) -> str:
    """Per-fixture table + overall gates + per-cell/stratum counts (#55)."""
    lines = [
        "| fid | tempo/mode/texture/style | bpm gt→est (err%) | bar err% | "
        "tonic gt→est | hook IoU (search) | BP F1 | cues |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for pair in pairs:
        row = pair.row
        band, mode, texture, style = pair.cell
        lines.append(
            f"| {row.fid} | {band}/{mode}/{texture}/{style} | "
            f"{row.bpm_gt:g}→{row.bpm_refined:.1f} ({row.bpm_err_pct:.1f}%) | "
            f"{row.bar_err_pct:.1f}% | {row.tonic_gt}→{row.tonic_est} | "
            f"{row.hook_iou:.3f} ({_fmt_opt(row.hook_search_iou)}) | "
            f"{_fmt_opt(row.note_f1_bp)} | "
            f"{'+'.join(row.cues) if row.cues else '-'} |"
        )
    lines += [
        "",
        bench_ref.summarize([pair.row for pair in pairs], summary),
        "",
        "| cell (tempo/mode/texture/style) | n | gate counts (hook/F1/bpm/bar/tonic) |",
        "|---|---|---|",
    ]
    for cell, cell_summary in cells.items():
        lines.append(f"| {'/'.join(cell)} | {cell_summary.n} | {_gate_counts(cell_summary)} |")
    lines += ["", "| stratum | gate counts (hook/F1/bpm/bar/tonic) |", "|---|---|"]
    for dimension in _DIMENSIONS:
        for value, stratum in stratum_summaries(pairs, dimension).items():
            lines.append(f"| {dimension}={value} (n={stratum.n}) | {_gate_counts(stratum)} |")
    counts = Counter(pair.cell for pair in pairs)
    lines += [
        "",
        f"Cells covered: {len(counts)}/{len(gen_heldout.all_cells())}; "
        f"per-cell n: {sorted(set(counts.values()))}.",
        STEM_AB_NA_REASON + ".",
    ]
    return "\n".join(lines) + "\n"


def render_csv(pairs: Sequence[HeldoutPair]) -> str:
    """CSV evidence: bench_ref columns plus the fixture's cell columns."""
    lines = bench_ref.render_csv([pair.row for pair in pairs]).splitlines()
    header = "tempo_band,mode,texture,style," + lines[0]
    body = [",".join(pair.cell) + "," + line for pair, line in zip(pairs, lines[1:], strict=True)]
    return "\n".join([header, *body]) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench_heldout.py",
        description="V2b (#55): #54 gates on the 48 held-out fixtures, per cell.",
    )
    parser.add_argument(
        "--dir",
        metavar="DIR",
        default=None,
        help=f"gen_heldout output dir (default: {gen_heldout.heldout_dir()})",
    )
    parser.add_argument(
        "--no-transcription",
        action="store_true",
        help="skip Basic Pitch (analysis-only; note-F1 reads n/a and gates fail)",
    )
    parser.add_argument(
        "--dual",
        action="store_true",
        help="add report-only dual-source (RMVPE) columns",
    )
    parser.add_argument("--csv", metavar="OUT.csv", help="write per-fixture CSV here")
    parser.add_argument("--md", metavar="OUT.md", help="write Markdown evidence here")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    directory = Path(args.dir) if args.dir else gen_heldout.heldout_dir()
    try:
        if not directory.is_dir():
            print(
                f"error: {directory} missing; run tools/spikes/gen_heldout.py first",
                file=sys.stderr,
            )
            return 2
        found = bench_ref.load_fixtures(directory)
        if len(found) != gen_heldout.EXPECTED_COUNT:
            print(
                f"error: expected {gen_heldout.EXPECTED_COUNT} fixtures in {directory}, "
                f"found {len(found)}",
                file=sys.stderr,
            )
            return 2
        pairs = run_heldout(
            directory,
            with_transcription=not args.no_transcription,
            with_dual=args.dual,
        )
        summary = bench_ref.assess_rows([pair.row for pair in pairs])
        cells = cell_summaries(pairs)
        if args.csv:
            Path(args.csv).write_text(render_csv(pairs), encoding="utf-8")
        if args.md:
            Path(args.md).write_text(render_markdown(pairs, summary, cells), encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"bench_heldout: error: {exc}", file=sys.stderr)
        return 2
    print(render_markdown(pairs, summary, cells), end="")
    return 0 if summary.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
