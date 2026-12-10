"""V2c conditional spikes (issue #56): verdicts on the #54 hook miss.

Run ONLY because V2 (#54) missed the hook gate (0/10, IoU ~0.25; see
``bench_ref.py`` / DECISIONS 2026-12-10 V2 line). Sub-spikes in issue
order; each gets an A/B table on the same 10 ``gen_fixtures`` fixtures
(deterministic seeds; WAVs generated in a tmp dir and read back via
production ``decode_once``, exactly the #54 path — float in-memory PCM
flips f02's flux octave fold, 199.5 vs decoded 100.1 bpm, so the
decode step is load-bearing for the bar figures) through production
functions (``analyze_coarse`` -> A2
``segment_candidates`` / ``chosen_segment``, Basic Pitch
``transcribe`` per candidate slice, T2.6 ``melody_confidence``):

1. Top-3 salience pick: transcribe top-2/3 A2 candidates, pick by
   melody salience (T2.6). Two candidate sets are scored: the
   production set (``segment_candidates``; on <32 s fixtures the C-11
   whole-file rule makes it a single whole-track candidate) and the
   #54 search diagnostic (whole-file branch bypassed via a 32 s
   duration floor, every other production parameter unchanged). The
   oracle-best IoU in each set bounds what ANY selection policy
   (including salience) can achieve. A labelled relaxed diagnostic
   (SSM diagonal runs at a 2 s minimum run instead of production
   8 s) probes whether shorter repeats exist at all; it generates no
   production candidates and tunes no production threshold.
2. SongFormer: LICENSE verification FIRST (issue rule: unverifiable
   license = reject recorded). Evidence fetched 2026-12-10 from the
   GitHub/HuggingFace repos named in ``SONGFORMER_EVIDENCE``; no
   SongFormer code or weights were downloaded or run here, so its
   table is a license/availability A/B, not a numeric hook A/B.
3. beat_this tempo spike: ONLY if the bar-length gate is the failing
   metric (>2/10 wrong bar length, DESIGN D-08). This tool recomputes
   the bar gate through the production refined tempo; the spike is
   attempted iff the trigger fires.

Verdicts (numbers from the recorded run, PR #56): (1) REJECT as a
hook-gate fix — production oracle IoU is the whole-file ~0.25 and the
search set is empty on all 10 fixtures, so salience has nothing to
re-pick; no production A2-selection change. (2) REJECT license-first
— SongFormer's own checkpoint weights carry no stated license and a
required MuQ weights component is CC-BY-NC-4.0, on top of a
python-3.10/torch stack this project forbids. (3) NOT TRIGGERED —
bar length wrong on 1/10 (drift f10), trigger needs >2/10. The hook
gate therefore stays routed-but-unresolved for V6 (#60 pass-or-
waiver); nothing here redefines a gate, metric, or threshold.

Run: ``uv run python tools/spikes/v2c_spikes.py [--no-transcription]
[--csv FILE] [--md FILE]``. Exit 0 when the evaluation completes
(a reject/defer verdict is a successful spike outcome), 2 on usage/
IO errors. The full 10-fixture BP run is the manual/PR-evidence path;
pytest pins only the pure pick/trigger/license logic and one
analysis-only fixture (``tests/test_v2c_spikes.py``).
"""

import argparse
import math
import sys
import tempfile
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_ref import (  # noqa: E402
    BAR_TOL_PCT,
    GT_BARS,
    HOOK_IOU_MIN,
    SEARCH_DURATION_FLOOR_S,
    iou,
    scaled_needed,
)
from gen_fixtures import SPECS, render  # noqa: E402

from musso.analysis import (  # noqa: E402
    RECURRENCE_THRESHOLD,
    SegmentCandidate,
    analyze_coarse,
    chosen_segment,
    estimate_tempo,
    refine_tempo,
    segment_candidates,
    segment_candidates_from_chroma,
)
from musso.decode import decode_once  # noqa: E402
from musso.transcription import (  # noqa: E402
    Transcription,
    melody_confidence,
    transcribe,
)

HOOK_FRACTION = 0.8  # DESIGN constants: hook gate needs ceil(0.8n)
BEAT_THIS_TRIGGER_WRONG = 2  # DESIGN D-08: spike only if >2/10 wrong bar
RELAXED_MIN_RUN_S = 2.0  # diagnostic only (sub-spike 1 probe), never production


@dataclass(frozen=True)
class CandidateScore:
    """One A2 candidate with its T2.6 salience and GT hook IoU."""

    candidate: SegmentCandidate
    salience: float | None  # None = transcription unavailable/skipped
    hook_iou: float


@dataclass(frozen=True)
class FixtureEval:
    """Per-fixture V2c A/B figures vs the ground-truth hook."""

    fid: str
    n_prod: int
    baseline_iou: float  # production rank-1 chosen vs GT hook
    prod_pick_iou: float  # salience pick over production candidates
    prod_oracle_iou: float  # best IoU available in production set
    n_search: int
    search_pick_iou: float | None  # salience pick over search-diagnostic set
    search_oracle_iou: float | None
    relaxed_runs: int  # diagnostic only (2 s min-run SSM runs)
    relaxed_best_iou: float | None
    bpm_est: float
    bpm_err_pct: float
    bar_err_pct: float
    bar_pass: bool
    prod_pick_salience: float | None = None  # T2.6 score of the salience pick


@dataclass(frozen=True)
class V2cSummary:
    """Gate counts over a V2c run (issue #56)."""

    n: int
    hook_needed: int
    baseline_pass: int
    prod_pick_pass: int
    search_pick_pass: int
    prod_oracle_pass: int
    search_candidate_fixtures: int
    bar_pass_count: int

    @property
    def bar_wrong(self) -> int:
        return self.n - self.bar_pass_count


def pick_by_salience(
    scored: Sequence[CandidateScore],
) -> CandidateScore | None:
    """Highest-salience candidate; ties -> earlier start, then frame.

    Candidates with ``salience=None`` (transcription unavailable) are
    only eligible when every candidate is ``None``, in which case the
    input rank order (rank-1 first) stands — the production fallback.
    """
    if not scored:
        return None
    eligible = [s for s in scored if s.salience is not None]
    if not eligible:
        return scored[0]
    return sorted(
        eligible,
        key=lambda s: (-(s.salience or 0.0), s.candidate.start_s, s.candidate.start_frame),
    )[0]


def beat_this_triggered(bar_wrong: int) -> bool:
    """DESIGN D-08 trigger: spike only if >2 fixtures have wrong bar length."""
    return bar_wrong > BEAT_THIS_TRIGGER_WRONG


def assess_evals(evals: Sequence[FixtureEval]) -> V2cSummary:
    """Count hook-gate passes per selection policy plus the bar gate."""
    if not evals:
        raise ValueError("evals: need at least one fixture evaluation")
    n = len(evals)
    return V2cSummary(
        n=n,
        hook_needed=scaled_needed(n, HOOK_FRACTION),
        baseline_pass=sum(1 for e in evals if e.baseline_iou >= HOOK_IOU_MIN),
        prod_pick_pass=sum(1 for e in evals if e.prod_pick_iou >= HOOK_IOU_MIN),
        search_pick_pass=sum(
            1 for e in evals if e.search_pick_iou is not None and e.search_pick_iou >= HOOK_IOU_MIN
        ),
        prod_oracle_pass=sum(1 for e in evals if e.prod_oracle_iou >= HOOK_IOU_MIN),
        search_candidate_fixtures=sum(1 for e in evals if e.n_search > 0),
        bar_pass_count=sum(1 for e in evals if e.bar_pass),
    )


def relaxed_run_diagnostic(
    chroma: np.ndarray,
    centroid_hz: np.ndarray,
    times: np.ndarray,
    *,
    window_s: float,
    duration_s: float,
    hook: tuple[float, float],
) -> tuple[int, float | None]:
    """Labelled probe: SSM diagonal runs at ``RELAXED_MIN_RUN_S``.

    Same 0.80 recurrence threshold and 2-32 s lag window as production
    A2, only the minimum run is shortened, to test whether the 2-bar
    hook repeat (3.4-5.8 s) shows up at all. Returns (run count, best
    run-span IoU vs the GT hook); spans derive from the run start frame.
    """
    del centroid_hz  # spans need chroma frames only; signature mirrors A2 inputs
    arr = np.asarray(chroma, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return 0, None
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    unit = np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 0.0)
    ssm = unit @ unit.T
    lag_min = max(1, math.ceil(2.0 / window_s - 1e-9))
    lag_max = math.floor(32.0 / window_s + 1e-9)
    min_run = max(1, math.ceil(RELAXED_MIN_RUN_S / window_s - 1e-9))
    runs = 0
    best: float | None = None
    for lag in range(lag_min, lag_max + 1):
        if lag >= arr.shape[0]:
            break
        above = np.diagonal(ssm, offset=lag) >= RECURRENCE_THRESHOLD
        padded = np.concatenate(([False], above, [False])).astype(np.int8)
        changes = np.flatnonzero(np.diff(padded))
        for index in range(0, changes.shape[0] - 1, 2):
            start = int(changes[index])
            length = int(changes[index + 1]) - start
            if length < min_run:
                continue
            runs += 1
            span = (
                max(0.0, float(times[start]) - window_s / 2.0),
                min(float(duration_s), float(times[start + length - 1]) + window_s / 2.0),
            )
            value = iou(span, hook)
            best = value if best is None else max(best, value)
    return runs, best


def _transcription_for_span(
    pcm: np.ndarray,
    sr: int,
    start_s: float,
    end_s: float,
    cache: dict[tuple[int, int], Transcription | None],
) -> Transcription | None:
    lo = max(0, int(round(start_s * sr)))
    hi = min(pcm.size, max(lo, int(round(end_s * sr))))
    key = (lo, hi)
    if key not in cache:
        cache[key] = transcribe(pcm[lo:hi], sr)
    return cache[key]


def _score_candidates(
    candidates: Sequence[SegmentCandidate],
    pcm: np.ndarray,
    sr: int,
    hook: tuple[float, float],
    *,
    with_transcription: bool,
    cache: dict[tuple[int, int], Transcription | None],
) -> tuple[CandidateScore, ...]:
    scored: list[CandidateScore] = []
    for cand in candidates:
        salience: float | None = None
        if with_transcription and cand.duration_s > 0:
            tr = _transcription_for_span(pcm, sr, cand.start_s, cand.end_s, cache)
            salience = melody_confidence(tr, cand.duration_s) if tr is not None else None
        scored.append(CandidateScore(cand, salience, iou((cand.start_s, cand.end_s), hook)))
    return tuple(scored)


def evaluate_fixture(
    fid: str,
    hook: tuple[float, float],
    pcm: np.ndarray,
    sr: int,
    *,
    bpm_gt: float,
    with_transcription: bool = True,
) -> FixtureEval:
    """Run production A2 + salience re-pick + bar gate on one fixture's PCM."""
    samples = np.asarray(pcm, dtype=np.float32)
    duration_s = float(samples.size) / sr
    coarse = analyze_coarse(samples, sample_rate=sr)
    cache: dict[tuple[int, int], Transcription | None] = {}

    prod = segment_candidates(coarse)
    chosen = chosen_segment(prod)
    baseline = iou((chosen.start_s, chosen.end_s), hook) if chosen is not None else 0.0
    prod_scored = _score_candidates(
        prod, samples, sr, hook, with_transcription=with_transcription, cache=cache
    )
    prod_pick = pick_by_salience(prod_scored)

    aggregated = coarse.aggregated
    search = segment_candidates_from_chroma(
        aggregated.chroma,
        aggregated.centroid_hz,
        window_s=aggregated.window_s,
        duration_s=max(SEARCH_DURATION_FLOOR_S, duration_s),
        times=aggregated.times,
    )
    search_scored = _score_candidates(
        search, samples, sr, hook, with_transcription=with_transcription, cache=cache
    )
    search_pick = pick_by_salience(search_scored)

    relaxed_runs, relaxed_best = relaxed_run_diagnostic(
        aggregated.chroma,
        aggregated.centroid_hz,
        aggregated.times,
        window_s=aggregated.window_s,
        duration_s=duration_s,
        hook=hook,
    )

    flux = estimate_tempo(coarse)
    bpm_est = float(flux.tempo_bpm)
    if with_transcription:
        whole = _transcription_for_span(samples, sr, 0.0, duration_s, cache)
        notes = whole.notes if whole is not None else ()
        bpm_est = float(refine_tempo(flux, notes, duration_s=duration_s).estimate.tempo_bpm)
    bpm_err = abs(bpm_est - bpm_gt) / bpm_gt * 100.0 if bpm_gt > 0 else math.inf
    bar_gt_s = duration_s / GT_BARS
    bar_est_s = 240.0 / bpm_est if bpm_est > 0 else math.inf
    bar_err = abs(bar_est_s - bar_gt_s) / bar_gt_s * 100.0 if bar_gt_s > 0 else math.inf

    return FixtureEval(
        fid=fid,
        n_prod=len(prod),
        baseline_iou=float(baseline),
        prod_pick_iou=float(prod_pick.hook_iou) if prod_pick is not None else 0.0,
        prod_oracle_iou=float(max((s.hook_iou for s in prod_scored), default=0.0)),
        n_search=len(search),
        search_pick_iou=float(search_pick.hook_iou) if search_pick is not None else None,
        search_oracle_iou=(
            float(max((s.hook_iou for s in search_scored), default=0.0)) if search_scored else None
        ),
        relaxed_runs=relaxed_runs,
        relaxed_best_iou=relaxed_best,
        bpm_est=bpm_est,
        bpm_err_pct=float(bpm_err),
        bar_err_pct=float(bar_err),
        bar_pass=bool(bar_err <= BAR_TOL_PCT),
        prod_pick_salience=float(prod_pick.salience)
        if prod_pick is not None and prod_pick.salience is not None
        else None,
    )


# --- sub-spike 2: SongFormer license gate (evidence fetched 2026-12-10) ----


@dataclass(frozen=True)
class LicenseComponent:
    """One SongFormer-stack component's license evidence."""

    component: str
    license_id: str | None  # None = no license stated for this component
    source: str
    weights: bool  # True when a weights artifact is part of the component


SONGFORMER_EVIDENCE: tuple[LicenseComponent, ...] = (
    LicenseComponent(
        "SongFormer code (ASLP-lab/SongFormer)",
        "CC-BY-4.0",
        "repo LICENSE text + README License section; GitHub API spdx_id=NOASSERTION",
        False,
    ),
    LicenseComponent(
        "SongFormer checkpoint weights (SongFormer.safetensors, 104468437 B)",
        None,
        "HF ASLP-lab/SongFormer cardData has no license field; README covers code only",
        True,
    ),
    LicenseComponent(
        "MusicFM code (minzwon/musicfm submodule)",
        "MIT / Apache-2.0 (dual per file)",
        "LICENSE bundled on HF ASLP-lab/SongFormer musicfm/ copy",
        False,
    ),
    LicenseComponent(
        "MusicFM weights (pretrained_msd.pt, 1316802088 B)",
        "MIT",
        "HF minzwon/MusicFM cardData license=mit",
        True,
    ),
    LicenseComponent(
        "MuQ code (tencent-ailab/MuQ submodule)",
        "MIT",
        "GitHub LICENSE + README License section",
        False,
    ),
    LicenseComponent(
        "MuQ weights (OpenMuQ/MuQ-large-msd-iter, fetched at runtime)",
        "CC-BY-NC-4.0",
        "HF cardData license=cc-by-nc-4.0; GitHub LICENSE_weights",
        True,
    ),
)

SONGFORMER_AVAILABILITY = (
    "README environment: conda python=3.10, torch==2.4.0 + triton et al. "
    "(requirements.txt); project stack is python>=3.12,<3.15 with no torch "
    "(DESIGN Architecture). Weights by download: MusicFM 1316802088 B + "
    "SongFormer 104468437 B + MuQ fetched from HF at runtime; never vendored."
)


def songformer_decision(components: Sequence[LicenseComponent]) -> str:
    """License-first gate: unverifiable or noncommercial weights = reject."""
    for comp in components:
        if comp.license_id is None:
            return (
                f"REJECT (license-first): {comp.component} has no stated license "
                f"({comp.source}); unverifiable license = reject per issue #56"
            )
        if "NC" in comp.license_id.upper():
            return (
                f"REJECT (license-first): {comp.component} is {comp.license_id}, "
                "noncommercial weights a required component would carry into adoption"
            )
    return "LICENSE OK: every component carries a stated license; a numeric trial is licensed"


# --- rendering (manual/PR evidence path) ------------------------------------

CSV_FIELDS = (
    "fid",
    "n_prod",
    "baseline_iou",
    "prod_pick_iou",
    "prod_oracle_iou",
    "n_search",
    "search_pick_iou",
    "search_oracle_iou",
    "relaxed_runs",
    "relaxed_best_iou",
    "bpm_est",
    "bpm_err_pct",
    "bar_err_pct",
    "bar_pass",
    "prod_pick_salience",
)


def render_csv(evals: Sequence[FixtureEval]) -> str:
    """Serialize evaluations to CSV text (issue #56 evidence artifact)."""

    def fmt(value: float | bool | int | None) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    lines = [",".join(CSV_FIELDS)]
    for e in evals:
        values: list[float | bool | int | None] = [
            e.n_prod,
            e.baseline_iou,
            e.prod_pick_iou,
            e.prod_oracle_iou,
            e.n_search,
            e.search_pick_iou,
            e.search_oracle_iou,
            e.relaxed_runs,
            e.relaxed_best_iou,
            e.bpm_est,
            e.bpm_err_pct,
            e.bar_err_pct,
            e.bar_pass,
            e.prod_pick_salience,
        ]
        lines.append(",".join([e.fid, *[fmt(v) for v in values]]))
    return "\n".join(lines) + "\n"


def _fmt_opt(value: float | None, spec: str = ".3f") -> str:
    return format(value, spec) if value is not None else "n/a"


def render_markdown(
    evals: Sequence[FixtureEval],
    summary: V2cSummary,
    *,
    components: Sequence[LicenseComponent] = SONGFORMER_EVIDENCE,
    refined_bar: bool = True,
) -> str:
    """A/B tables + per-sub-spike Decision lines (issue #56 evidence).

    ``refined_bar=False`` (``--no-transcription`` diagnostic run): the
    D-08 trigger line is withheld, because the production bar gate
    counts the BP-refined tempo (#54), not the flux fallback.
    """
    lines = [
        "| fid | prod n | baseline IoU | salience-pick IoU (prod/search) | "
        "oracle IoU (prod/search) | relaxed runs/best (diag) | bar err% |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in evals:
        lines.append(
            f"| {e.fid} | {e.n_prod} | {e.baseline_iou:.3f} | "
            f"{e.prod_pick_iou:.3f}/{_fmt_opt(e.search_pick_iou)} | "
            f"{e.prod_oracle_iou:.3f}/{_fmt_opt(e.search_oracle_iou)} | "
            f"{e.relaxed_runs}/{_fmt_opt(e.relaxed_best_iou)} | {e.bar_err_pct:.1f}% |"
        )
    if not refined_bar:
        trigger_word = "NOT EVALUABLE (flux-only run)"
        beat_decision = (
            "NOT EVALUABLE on this flux-only diagnostic run; the production "
            "bar gate uses the BP-refined tempo (#54) — rerun with transcription."
        )
    elif beat_this_triggered(summary.bar_wrong):
        trigger_word = "MET"
        beat_decision = "TRIGGERED — beat_this trial required as a follow-up task."
    else:
        trigger_word = "NOT MET"
        beat_decision = "NOT TRIGGERED — spike not attempted (torch tax unjustified per D-08)."
    lines += [
        "",
        f"Sub-spike 1 (top-3 salience pick) at n={summary.n} (hook gate "
        f"needs >={summary.hook_needed}): baseline rank-1 "
        f"{summary.baseline_pass}/{summary.n} PASS; salience pick over "
        f"production candidates {summary.prod_pick_pass}/{summary.n}; "
        f"production oracle {summary.prod_oracle_pass}/{summary.n}; search "
        f"diagnostic yielded candidates on {summary.search_candidate_fixtures}/"
        f"{summary.n} fixtures (salience pick {summary.search_pick_pass}/{summary.n}). "
        "Decision: REJECT as a hook-gate fix — the oracle bound shows no "
        "selection policy can reach the gate from these candidate sets; "
        "no production A2-selection change, no follow-up adoption task.",
        "",
        f"Sub-spike 3 (beat_this): bar gate {summary.bar_pass_count}/{summary.n} "
        f"PASS, wrong bar length on {summary.bar_wrong}/{summary.n}; D-08 trigger "
        f"(> {BEAT_THIS_TRIGGER_WRONG}/{summary.n} wrong) "
        f"{trigger_word}. "
        f"Decision: {beat_decision}",
        "",
        "Sub-spike 2 (SongFormer, license-first; no weights downloaded or run):",
        "| component | license found | source |",
        "|---|---|---|",
    ]
    for comp in components:
        lines.append(f"| {comp.component} | {comp.license_id or 'NOT STATED'} | {comp.source} |")
    lines += [
        f"Availability: {SONGFORMER_AVAILABILITY}",
        f"Decision: {songformer_decision(components)} No numeric A/B attempted; "
        "a trial was not licensed to run under the issue order.",
        "",
        "Hook gate overall: still FAIL, routed-but-unresolved to V6 (#60) "
        "pass-or-waiver per #54; no gate, metric, or threshold redefined here.",
    ]
    return "\n".join(lines) + "\n"


def _write_fixture_wav(path: Path, audio: np.ndarray) -> None:
    """Write one ``gen_fixtures`` render as 16-bit mono WAV (its format)."""
    pcm = np.round(audio * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(22050)
        handle.writeframes(pcm.tobytes())


def run_all(*, with_transcription: bool = True) -> tuple[tuple[FixtureEval, ...], V2cSummary]:
    """Evaluate all 10 fixtures via tmp WAVs + production ``decode_once``.

    The WAV round-trip is the #54 path and is load-bearing (see module
    docstring: f02's flux octave fold flips on float PCM). Generated
    audio lives in the tmp dir only, never committed.
    """
    evals: list[FixtureEval] = []
    with tempfile.TemporaryDirectory(prefix="musso-v2c-") as tmp:
        for spec in SPECS:
            audio, beats, _notes = render(spec)
            wav_path = Path(tmp) / f"{spec.fid}.wav"
            _write_fixture_wav(wav_path, audio)
            decoded = decode_once(wav_path)
            hook = (round(beats[16], 6), round(beats[24], 6))  # GT hook (bars 4-5)
            evals.append(
                evaluate_fixture(
                    spec.fid,
                    hook,
                    decoded.pcm,
                    decoded.sample_rate,
                    bpm_gt=float(spec.bpm),
                    with_transcription=with_transcription,
                )
            )
    return tuple(evals), assess_evals(evals)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="v2c_spikes.py",
        description="V2c (#56): conditional spikes on the V2 hook miss.",
    )
    parser.add_argument(
        "--no-transcription",
        action="store_true",
        help="skip Basic Pitch (salience unavailable; flux tempo stands in)",
    )
    parser.add_argument("--csv", metavar="OUT.csv", help="write per-fixture CSV here")
    parser.add_argument("--md", metavar="OUT.md", help="write Markdown evidence table here")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        evals, summary = run_all(with_transcription=not args.no_transcription)
        markdown = render_markdown(evals, summary, refined_bar=not args.no_transcription)
        if args.csv:
            Path(args.csv).write_text(render_csv(evals), encoding="utf-8")
        if args.md:
            Path(args.md).write_text(markdown, encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"v2c_spikes: error: {exc}", file=sys.stderr)
        return 2
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
