"""V2 full reference benchmark (issue #54): P0.2 metrics through the real pipeline.

Reruns the pre-registered P0.2 gates (DESIGN Benchmarks, inherited
from 08 C3) on the 10 generated fixtures (``gen_fixtures.py`` ground
truth) through production code paths, per track:

- decode (``decode_once``) -> A1 coarse analysis -> tonic (A1/A3,
  reported separately, no gate) and A2 segment candidates;
- hook-hit: rank-1 ``chosen_segment`` IoU vs the ground-truth hook
  interval. Production policy matters here and is measured, not
  hidden: fixtures are <32 s, so ``segment_candidates`` applies the
  C-11 whole-file rule and the IoU against the 2-bar hook is ~0.25
  by construction. A diagnostic column runs the same A2 search
  machinery with only that whole-file branch bypassed (duration
  floored at 32 s; every other production parameter unchanged) —
  on these fixtures it finds no candidates at all (the hook repeat
  is 3.4-5.8 s, under the 8 s minimum run). Both figures are
  reported; the gate counts the production chosen segment.
- note pitch-class F1 >= 0.5: production Basic Pitch notes
  (``transcribe``, the line ``musso.single`` consumes) on the whole
  fixture vs all ground-truth notes (bass + melody), matched by the
  production ``pitch_class_f1`` (onset tol 50 ms, pitch-class only).
  The dual-source lines (BP / RMVPE / selected, ``vocal_led`` from
  the fixture's GT style) are reported as secondary columns when
  RMVPE weights are available; they never gate. ``--no-dual`` skips
  them.
- BPM/bar within +-2% (octave = fail): the production A4b winner
  (flux tempo refined from the BP notes, exactly as
  ``musso.single`` stores it); flux figures are in the CSV. Bar
  length is ``240 / bpm`` vs the GT mean bar (duration / 8 bars;
  the drift fixture's bars vary around the same mean).

Gates (scaled denominators per DESIGN constants: need
``ceil(0.8n)`` / ``ceil(0.7n)``, which at n=10 are the issue's
8/10 and 7/10): hook IoU >= 0.5 on >= 8/10, note-F1 >= 0.5 on
>= 7/10, BPM +-2% on >= 8/10, bar +-2% on >= 8/10. Tonic PC/mode
is reported per track with no gate. Per-track failure cues name
the failing cue: ``segment`` (hook), ``tempo`` (BPM/bar), ``vocal``
or ``instrumental`` (note-F1, by GT style).

Verdict routing (issue #54 acceptance): a gate miss is routed to
the existing conditional task (V2c #56: top-3 salience pick /
SongFormer / beat_this spikes), not silently waived — and a
routed-but-unresolved miss does not close V2 for V6, which needs
a pass or an explicit waiver. This tool measures and reports; it
changes no production code, metric, or threshold. The full
10-fixture run (with BP + RMVPE models) is the manual/PR-evidence
path (~30 s); pytest covers the gate arithmetic, cue
classification, rendering, and single-fixture integrations only
(``tests/test_bench_ref.py``).

Run: ``uv run python tools/spikes/gen_fixtures.py`` first, then
``uv run python tools/spikes/bench_ref.py [--dir DIR] [--csv FILE]
[--md FILE] [--no-dual]``. Exit 0 when every gate passes, 1 on
any gate failure, 2 on usage/IO errors. Generated audio lives in
the bench cache only, never committed.
"""

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_fixtures import bench_dir  # noqa: E402

from musso.analysis import (  # noqa: E402
    analyze_coarse,
    chosen_segment,
    estimate_tempo,
    estimate_tonic,
    pitch_class_f1,
    refine_tempo,
    segment_candidates,
    segment_candidates_from_chroma,
)
from musso.decode import decode_once  # noqa: E402
from musso.transcription import NoteEvent, transcribe, transcribe_dual_source  # noqa: E402

REQUIRED_KEYS = ("notes", "bpm", "hook_interval_s", "tonic")
GATES = [
    ("hook-hit IoU>=0.5", 8),
    ("note-F1>=0.5", 7),
    ("bpm within 2% (octave=fail)", 8),
    ("bar-length within 2%", 8),
]
EXPECTED_COUNT = 10

HOOK_IOU_MIN = 0.5  # DESIGN Benchmarks: hook-hit IoU >= 0.5
NOTE_F1_MIN = 0.5  # DESIGN Benchmarks: pitch-class F1 >= 0.5
BPM_TOL_PCT = 2.0  # DESIGN Benchmarks: BPM within +-2% (octave = fail)
BAR_TOL_PCT = 2.0  # DESIGN Benchmarks: bar-length error +-2%
HOOK_FRACTION = 0.8  # >= ceil(0.8n) fixtures (DESIGN constants table)
NOTE_F1_FRACTION = 0.7  # >= ceil(0.7n) fixtures (DESIGN constants table)
GT_BARS = 8  # gen_fixtures.BARS: 8 bars per fixture (mean-bar GT below)
SEARCH_DURATION_FLOOR_S = 32.0  # diagnostic only: bypasses the <32 s whole-file branch

_TONIC_PC = {
    "C": 0,
    "C#": 1,
    "D": 2,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "G": 7,
    "Ab": 8,
    "A": 9,
    "Bb": 10,
    "B": 11,
}
_PC_NAME = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

CSV_FIELDS = (
    "fid",
    "style",
    "wave",
    "duration_s",
    "bpm_gt",
    "bpm_flux",
    "bpm_refined",
    "bpm_err_pct",
    "bpm_pass",
    "bar_gt_s",
    "bar_err_pct",
    "bar_pass",
    "tonic_gt",
    "tonic_est",
    "tonic_match",
    "hook_iou",
    "hook_search_iou",
    "candidate_count",
    "hook_oracle_iou",
    "hook_pass",
    "note_f1_bp",
    "note_f1_pass",
    "note_f1_dual_bp",
    "note_f1_dual_rmvpe",
    "note_f1_dual_selected",
    "dual_source",
    "failure_cues",
)


def iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Intersection-over-union of two time spans (0.0 when union empty)."""
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    union = max(a[1], b[1]) - min(a[0], b[0])
    overlap = max(0.0, hi - lo)
    return overlap / union if union > 0 else 0.0


def scaled_needed(n: int, fraction: float) -> int:
    """Fixtures needed at ``fraction`` of ``n`` (DESIGN ceil scaling)."""
    if n < 1:
        raise ValueError(f"n: need >= 1, got {n}")
    return math.ceil(fraction * n - 1e-9)


def failure_cues(
    style: str,
    *,
    hook_pass: bool,
    bpm_pass: bool,
    bar_pass: bool,
    note_f1_pass: bool | None,
) -> tuple[str, ...]:
    """Per-track failure-notes cue names (issue #54): segment / tempo /
    vocal / instrumental. ``note_f1_pass=None`` (transcription
    skipped) names no vocal/instrumental cue."""
    cues: list[str] = []
    if not hook_pass:
        cues.append("segment")
    if not bpm_pass or not bar_pass:
        cues.append("tempo")
    if note_f1_pass is False:
        cues.append("vocal" if style == "vocal-like" else "instrumental")
    return tuple(cues)


@dataclass(frozen=True)
class FixtureRow:
    """One fixture's measured figures vs ground truth (issue #54)."""

    fid: str
    style: str
    wave: str
    duration_s: float
    bpm_gt: float
    bpm_flux: float
    bpm_refined: float
    bpm_err_pct: float
    bpm_pass: bool
    bar_gt_s: float
    bar_err_pct: float
    bar_pass: bool
    tonic_gt: str  # "<name>:<mode>", e.g. "Bb:major"
    tonic_est: str  # "<name>:<mode>" or "none"
    tonic_match: bool  # report-only: PC and mode both exact (no gate)
    hook_iou: float  # production chosen segment vs GT hook
    hook_search_iou: float | None  # diagnostic: A2 search, whole-file bypassed
    hook_pass: bool
    note_f1_bp: float | None  # production BP line; None = transcription skipped
    note_f1_pass: bool | None
    note_f1_dual_bp: float | None = None  # report-only secondary lines
    note_f1_dual_rmvpe: float | None = None
    note_f1_dual_selected: float | None = None
    dual_source: str | None = None
    # A2 candidate-generation diagnostics (#158): how many production
    # candidates were returned and the best IoU among them (top-3 oracle).
    # oracle >= rank-1 always; oracle < 0.5 means generation, not
    # selection, is the bottleneck. Defaults keep older rows/tests valid.
    candidate_count: int = 0
    hook_oracle_iou: float | None = None

    @property
    def cues(self) -> tuple[str, ...]:
        """Failing-cue names for this row (see :func:`failure_cues`)."""
        return failure_cues(
            self.style,
            hook_pass=self.hook_pass,
            bpm_pass=self.bpm_pass,
            bar_pass=self.bar_pass,
            note_f1_pass=self.note_f1_pass,
        )


@dataclass(frozen=True)
class GateSummary:
    """Gate counts vs scaled needs over a benchmark run (issue #54)."""

    n: int
    hook_count: int
    hook_needed: int
    note_f1_count: int
    note_f1_needed: int
    bpm_count: int
    bpm_needed: int
    bar_count: int
    bar_needed: int
    tonic_match_count: int  # report-only (tonic has no gate)

    @property
    def hook_passed(self) -> bool:
        return self.hook_count >= self.hook_needed

    @property
    def note_f1_passed(self) -> bool:
        return self.note_f1_count >= self.note_f1_needed

    @property
    def bpm_passed(self) -> bool:
        return self.bpm_count >= self.bpm_needed

    @property
    def bar_passed(self) -> bool:
        return self.bar_count >= self.bar_needed

    @property
    def passed(self) -> bool:
        """True iff all four pre-registered gates pass."""
        return self.hook_passed and self.note_f1_passed and self.bpm_passed and self.bar_passed


def assess_rows(rows: Sequence[FixtureRow]) -> GateSummary:
    """Count gate passes over rows (``None`` note-F1 counts as not passing)."""
    if not rows:
        raise ValueError("rows: need at least one fixture row")
    n = len(rows)
    return GateSummary(
        n=n,
        hook_count=sum(1 for r in rows if r.hook_pass),
        hook_needed=scaled_needed(n, HOOK_FRACTION),
        note_f1_count=sum(1 for r in rows if r.note_f1_pass),
        note_f1_needed=scaled_needed(n, NOTE_F1_FRACTION),
        bpm_count=sum(1 for r in rows if r.bpm_pass),
        bpm_needed=scaled_needed(n, HOOK_FRACTION),
        bar_count=sum(1 for r in rows if r.bar_pass),
        bar_needed=scaled_needed(n, HOOK_FRACTION),
        tonic_match_count=sum(1 for r in rows if r.tonic_match),
    )


def _gt_float(gt: dict[str, object], key: str) -> float:
    return float(cast(float | int, gt[key]))


def _gt_notes(gt: dict[str, object]) -> tuple[NoteEvent, ...]:
    raw = cast(list[dict[str, object]], gt["notes"])
    return tuple(
        NoteEvent(
            start=float(note["start_s"]),
            duration=float(note["end_s"]) - float(note["start_s"]),
            midi=int(cast(int, note["midi"])),
            confidence=1.0,
        )
        for note in raw
    )


def benchmark_pcm(
    gt: dict[str, object],
    pcm: np.ndarray,
    sr: int,
    *,
    with_transcription: bool = True,
    with_dual: bool = False,
) -> FixtureRow:
    """Run the production pipeline on one fixture's PCM vs its ground truth.

    ``gt`` is a ``gen_fixtures`` ground-truth dict (id/bpm/tonic/mode/
    style/wave/duration_s/hook_interval_s/notes). ``with_transcription``
    False skips the BP model (flux tempo stands in for the refined
    winner; note-F1 fields read ``None``). ``with_dual`` adds the
    report-only dual-source lines when RMVPE weights are available.
    """
    samples = np.asarray(pcm, dtype=np.float32)
    duration_s = float(samples.size) / sr
    hook_raw = cast(list[float], gt["hook_interval_s"])
    hook = (float(hook_raw[0]), float(hook_raw[1]))

    coarse = analyze_coarse(samples, sample_rate=sr)
    tonic = estimate_tonic(coarse)
    flux = estimate_tempo(coarse)

    prod_candidates = segment_candidates(coarse)
    chosen = chosen_segment(prod_candidates)
    hook_iou = iou((chosen.start_s, chosen.end_s), hook) if chosen is not None else 0.0
    hook_oracle_iou = (
        max(iou((c.start_s, c.end_s), hook) for c in prod_candidates) if prod_candidates else None
    )
    aggregated = coarse.aggregated
    search = segment_candidates_from_chroma(
        aggregated.chroma,
        aggregated.centroid_hz,
        window_s=aggregated.window_s,
        duration_s=max(SEARCH_DURATION_FLOOR_S, duration_s),
        times=aggregated.times,
    )
    search_chosen = chosen_segment(search)
    hook_search_iou = (
        iou((search_chosen.start_s, search_chosen.end_s), hook)
        if search_chosen is not None
        else None
    )

    gt_notes = _gt_notes(gt)
    style = str(gt["style"])
    bpm_refined = float(flux.tempo_bpm)
    bp_notes: tuple[NoteEvent, ...] | None = None
    if with_transcription:
        transcription = transcribe(samples, sr)
        bp_notes = transcription.notes if transcription is not None else ()
        refined = refine_tempo(flux, bp_notes, duration_s=duration_s)
        bpm_refined = float(refined.estimate.tempo_bpm)
    note_f1 = pitch_class_f1(gt_notes, bp_notes) if bp_notes is not None else None

    dual_bp: float | None = None
    dual_rmvpe: float | None = None
    dual_selected: float | None = None
    dual_source: str | None = None
    if with_dual:
        dual = transcribe_dual_source(samples, sr, vocal_led=(style == "vocal-like"))
        if dual is not None:
            dual_bp = pitch_class_f1(gt_notes, dual.bp_notes)
            dual_rmvpe = pitch_class_f1(gt_notes, dual.rmvpe_notes)
            dual_selected = pitch_class_f1(gt_notes, dual.selection.notes)
            dual_source = dual.selection.source

    bpm_gt = _gt_float(gt, "bpm")
    bpm_err_pct = abs(bpm_refined - bpm_gt) / bpm_gt * 100.0 if bpm_gt > 0 else math.inf
    # Octave errors are >=100% off, so the +-2% band already fails them.
    bpm_pass = bpm_err_pct <= BPM_TOL_PCT
    gt_bars_raw = gt.get("bars", GT_BARS)  # long-form fixtures carry their bar count (#158)
    gt_bars = int(gt_bars_raw) if isinstance(gt_bars_raw, int) and gt_bars_raw > 0 else GT_BARS
    bar_gt_s = _gt_float(gt, "duration_s") / gt_bars
    bar_est_s = 240.0 / bpm_refined if bpm_refined > 0 else math.inf
    bar_err_pct = abs(bar_est_s - bar_gt_s) / bar_gt_s * 100.0 if bar_gt_s > 0 else math.inf
    bar_pass = bar_err_pct <= BAR_TOL_PCT

    tonic_gt_pc = _TONIC_PC[str(gt["tonic"])]
    tonic_gt_mode = str(gt["mode"])
    if tonic.tonic_pc is None or tonic.mode is None:
        tonic_est = "none"
        tonic_match = False
    else:
        tonic_est = f"{_PC_NAME[tonic.tonic_pc]}:{tonic.mode}"
        tonic_match = tonic.tonic_pc == tonic_gt_pc and tonic.mode == tonic_gt_mode

    return FixtureRow(
        fid=str(gt["id"]),
        style=style,
        wave=str(gt["wave"]),
        duration_s=duration_s,
        bpm_gt=bpm_gt,
        bpm_flux=float(flux.tempo_bpm),
        bpm_refined=bpm_refined,
        bpm_err_pct=float(bpm_err_pct),
        bpm_pass=bool(bpm_pass),
        bar_gt_s=float(bar_gt_s),
        bar_err_pct=float(bar_err_pct),
        bar_pass=bool(bar_pass),
        tonic_gt=f"{gt['tonic']}:{tonic_gt_mode}",
        tonic_est=tonic_est,
        tonic_match=bool(tonic_match),
        hook_iou=float(hook_iou),
        hook_search_iou=float(hook_search_iou) if hook_search_iou is not None else None,
        candidate_count=len(prod_candidates),
        hook_oracle_iou=float(hook_oracle_iou) if hook_oracle_iou is not None else None,
        hook_pass=bool(hook_iou >= HOOK_IOU_MIN),
        note_f1_bp=float(note_f1) if note_f1 is not None else None,
        note_f1_pass=bool(note_f1 >= NOTE_F1_MIN) if note_f1 is not None else None,
        note_f1_dual_bp=dual_bp,
        note_f1_dual_rmvpe=dual_rmvpe,
        note_f1_dual_selected=dual_selected,
        dual_source=dual_source,
    )


def load_fixtures(directory: Path) -> list[dict[str, object]]:
    """Load ground-truth dicts from a ``gen_fixtures`` output directory."""
    paths = sorted(directory.glob("*.json"))
    fixtures: list[dict[str, object]] = []
    for path in paths:
        data = cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))
        missing = [key for key in REQUIRED_KEYS if key not in data]
        if missing:
            raise ValueError(f"{path.name}: ground truth missing keys {missing}")
        fixtures.append(data)
    return fixtures


def run_benchmark(
    directory: Path, *, with_transcription: bool = True, with_dual: bool = True
) -> tuple[FixtureRow, ...]:
    """Benchmark every fixture in ``gen_fixtures`` output dir ``directory``."""
    rows: list[FixtureRow] = []
    for gt in load_fixtures(directory):
        wav_path = directory / f"{gt['id']}.wav"
        decoded = decode_once(wav_path)
        rows.append(
            benchmark_pcm(
                gt,
                decoded.pcm,
                decoded.sample_rate,
                with_transcription=with_transcription,
                with_dual=with_dual,
            )
        )
    return tuple(rows)


def render_csv(rows: Sequence[FixtureRow]) -> str:
    """Serialize rows to CSV text (issue #54 evidence artifact)."""

    def fmt(value: float | bool | int | str | None) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            return f"{value:.6g}"
        return value

    lines = [",".join(CSV_FIELDS)]
    for r in rows:
        values: list[float | bool | int | str | None] = [
            r.fid,
            r.style,
            r.wave,
            r.duration_s,
            r.bpm_gt,
            r.bpm_flux,
            r.bpm_refined,
            r.bpm_err_pct,
            r.bpm_pass,
            r.bar_gt_s,
            r.bar_err_pct,
            r.bar_pass,
            r.tonic_gt,
            r.tonic_est,
            r.tonic_match,
            r.hook_iou,
            r.hook_search_iou,
            r.candidate_count,
            r.hook_oracle_iou,
            r.hook_pass,
            r.note_f1_bp,
            r.note_f1_pass,
            r.note_f1_dual_bp,
            r.note_f1_dual_rmvpe,
            r.note_f1_dual_selected,
            r.dual_source,
            "+".join(r.cues) if r.cues else "-",
        ]
        lines.append(",".join(fmt(v) for v in values))
    return "\n".join(lines) + "\n"


def _fmt_opt(value: float | None, spec: str = ".3f") -> str:
    return format(value, spec) if value is not None else "n/a"


def render_markdown(rows: Sequence[FixtureRow], summary: GateSummary) -> str:
    """Per-track evidence table + gate verdicts as Markdown (issue #54)."""
    lines = [
        "| fid | style/wave | bpm gt→est (err%) | bar err% | tonic gt→est | "
        "hook IoU (search) | BP F1 (dual sel) | cues |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.fid} | {r.style}/{r.wave} | "
            f"{r.bpm_gt:g}→{r.bpm_refined:.1f} ({r.bpm_err_pct:.1f}%) | "
            f"{r.bar_err_pct:.1f}% | {r.tonic_gt}→{r.tonic_est} | "
            f"{r.hook_iou:.3f} ({_fmt_opt(r.hook_search_iou)}) | "
            f"{_fmt_opt(r.note_f1_bp)} ({_fmt_opt(r.note_f1_dual_selected)}) | "
            f"{'+'.join(r.cues) if r.cues else '-'} |"
        )
    lines += [
        "",
        f"Gates at n={summary.n}: "
        f"hook {summary.hook_count}/{summary.n} (need >={summary.hook_needed}) "
        f"{'PASS' if summary.hook_passed else 'FAIL'}; "
        f"note-F1 {summary.note_f1_count}/{summary.n} (need >={summary.note_f1_needed}) "
        f"{'PASS' if summary.note_f1_passed else 'FAIL'}; "
        f"BPM {summary.bpm_count}/{summary.n} (need >={summary.bpm_needed}) "
        f"{'PASS' if summary.bpm_passed else 'FAIL'}; "
        f"bar {summary.bar_count}/{summary.n} (need >={summary.bar_needed}) "
        f"{'PASS' if summary.bar_passed else 'FAIL'}. "
        f"Tonic exact (report-only): {summary.tonic_match_count}/{summary.n}.",
    ]
    return "\n".join(lines) + "\n"


def summarize(rows: Sequence[FixtureRow], summary: GateSummary) -> str:
    """Human gate lines (stdout) mirroring the Markdown verdicts."""
    parts = [
        f"hook {summary.hook_count}/{summary.n} (need >={summary.hook_needed}) "
        f"passed={summary.hook_passed}",
        f"note-F1 {summary.note_f1_count}/{summary.n} (need >={summary.note_f1_needed}) "
        f"passed={summary.note_f1_passed}",
        f"bpm {summary.bpm_count}/{summary.n} (need >={summary.bpm_needed}) "
        f"passed={summary.bpm_passed}",
        f"bar {summary.bar_count}/{summary.n} (need >={summary.bar_needed}) "
        f"passed={summary.bar_passed}",
        f"tonic exact (report-only) {summary.tonic_match_count}/{summary.n}",
        f"benchmark passed={summary.passed}",
    ]
    return "\n".join(parts)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench_ref.py",
        description="V2 (#54): P0.2 gates through the production pipeline on generated fixtures.",
    )
    parser.add_argument(
        "--dir",
        metavar="DIR",
        default=None,
        help=f"gen_fixtures output dir (default: {bench_dir()})",
    )
    parser.add_argument(
        "--no-dual",
        action="store_true",
        help="skip report-only dual-source (RMVPE) columns",
    )
    parser.add_argument("--csv", metavar="OUT.csv", help="write per-track CSV here")
    parser.add_argument("--md", metavar="OUT.md", help="write Markdown evidence table here")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    directory = Path(args.dir) if args.dir else bench_dir()
    try:
        if not directory.is_dir():
            print(
                f"error: {directory} missing; run tools/spikes/gen_fixtures.py first",
                file=sys.stderr,
            )
            return 2
        rows = run_benchmark(directory, with_dual=not args.no_dual)
        if len(rows) != EXPECTED_COUNT:
            print(
                f"error: expected {EXPECTED_COUNT} fixtures in {directory}, found {len(rows)}",
                file=sys.stderr,
            )
            return 2
        summary = assess_rows(rows)
        if args.csv:
            Path(args.csv).write_text(render_csv(rows), encoding="utf-8")
        if args.md:
            Path(args.md).write_text(render_markdown(rows, summary), encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"bench_ref: error: {exc}", file=sys.stderr)
        return 2
    print(render_markdown(rows, summary), end="")
    print(summarize(rows, summary))
    return 0 if summary.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
