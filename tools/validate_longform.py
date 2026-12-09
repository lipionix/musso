"""V5 long-form metrics check (issue #59): >=20-min master + loop repeats.

Renders the deterministic #57 fixture collection scaled to >=20 min
(10 tracks x 128 s = 1280 s by default, local files only, never
committed) through C3 two-pass levelling (``level_master``), plus one
single loop rendered 5x, and measures with the S8 meter
(``musso.loudness``) and the one S7 seam definition
(``musso.synth.seam_metrics`` via ``tools/validate_seam.py``):

- Sliding 60 s integrated LUFS across the whole pre-crush master
  (hop pinned below); gate: range <= 2.0 LU (#59 acceptance, R05#9).
- Per-track crest factor (true peak minus integrated LUFS, post-
  levelling master slices) and its range — reported only: no DESIGN
  or #59 threshold exists for crest (musso-cleanup definition,
  the TP-minus-LUFS usage of #43).
- S7 seam metrics (a)+(b) at every join and the wrap, reusing
  ``validate_seam.validate_master`` row-for-row.
- Loop-to-loop identicality: 5 independent ``render_track`` renders
  of one track schedule must be byte-identical int16 (determinism).

Gate vs report (residuals carried from #57, DECISIONS 2026-12-10):
the exit gate is sliding-60s range, the S7 *absolute* ceilings
(``SEAM_MAX_SECOND_DIFF_FS`` / ``SEAM_MAX_BAND_DBFS``, synth-spec
starter ceilings) at every join/wrap, and repeat identicality. The
seam(a) internal-99th-percentile clause, the hiss-band (3-8 kHz)
+-1.0 dB reading (conflated by the >=2 s lead gate before joins,
#57 finding) and the DESIGN C-05 <=1.0 LU per-join step (reconciliation
with the C3 <=3 LU gate owned by V2/V6) are measured and reported
per join, never gated here — gating V5 on them would re-litigate
#57 findings with no production change in scope.

Modes:

- Fixture: ``validate_longform.py --fixture DIR [--tracks N]
  [--loop-repeats R] [--window-s S] [--hop-s S]`` renders the fixture
  master + loop, writes ``master.wav`` (finalized), ``loop.wav``
  (first repeat) and ``joins.csv`` (join spec for
  ``validate_seam.py``) into DIR, prints the evidence summary to
  stdout. Validate the written master standalone with
  ``uv run python tools/validate_seam.py master.wav --joins
  joins.csv`` (its own exit gates hiss + C3, per #57).

Exit code: 0 when every gated item passes, 1 on any gate failure,
2 on usage/IO errors. A scaled fixture (master < 1200 s) warns on
stderr; tests use seconds-scale multiples of the same recipe.

musso-cleanup pins (issue #59 pins window/gate/repeats, not hop or
estimators): sliding hop 1.0 s; sliding windows are literal
``integrated_lufs`` calls on ``[t, t+window)`` slices of the master
(no wrap, no padding — a window that does not fit simply does not
exist); crest factor = per-track ``true_peak_after_dbtp -
integrated_after_lufs`` from the C3 levelling report.
"""

import argparse
import hashlib
import importlib.util
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np

from musso.constants import SAMPLE_RATE
from musso.loudness import integrated_lufs
from musso.schedule import SegmentSchedule
from musso.synth import (
    SEAM_MAX_BAND_DBFS,
    SEAM_MAX_SECOND_DIFF_FS,
    LevellingReport,
    finalize,
    render_track,
)

SR = SAMPLE_RATE

MIN_MASTER_S = 1200.0  # #59: >=20-min collection master
SLIDING_WINDOW_S = 60.0  # #59: sliding 60 s integrated LUFS
SLIDING_HOP_S = 1.0  # musso-cleanup: 1 s hop between sliding windows
SLIDING_MAX_RANGE_LU = 2.0  # #59 acceptance (R05#9): sliding-60s range <= 2.0 LU
REPEAT_COUNT = 5  # #59: one single loop repeated 5x
# #57 fixture recipe (key walk, +-3 dB gains) at V5 scale: 2-bar unit
# @120bpm = 4 s; 32 repeats = 128 s/track; 10 tracks = 1280 s >= 20 min.
FIXTURE_TRACK_COUNT = 10  # V5 (#59): 10 tracks
FIXTURE_LOOP_REPEATS = 32  # V5 (#59): 32 x 4 s units = 128 s per track


def _load_validate_seam() -> ModuleType:
    """Load the sibling #57 tool (script-dir import would break test loads)."""
    path = Path(__file__).resolve().parent / "validate_seam.py"
    spec = importlib.util.spec_from_file_location("musso_validate_seam_tool", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load sibling tool {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


validate_seam = _load_validate_seam()
JoinRow = validate_seam.JoinRow


@dataclass(frozen=True)
class SlidingResult:
    """Sliding-window integrated LUFS over a master (issue #59)."""

    window_s: float
    hop_s: float
    values_lufs: tuple[float, ...]
    range_lu: float  # max-min over finite windows; inf if any window is silent
    min_lufs: float
    max_lufs: float
    min_start_s: float
    max_start_s: float

    @property
    def passed(self) -> bool:
        """True iff the sliding range meets the #59 <=2.0 LU gate."""
        return self.range_lu <= SLIDING_MAX_RANGE_LU


@dataclass(frozen=True)
class CrestResult:
    """Per-track crest factors in LU (TP minus integrated), post-levelling."""

    per_track_lu: tuple[float, ...]
    range_lu: float


@dataclass(frozen=True)
class RepeatResult:
    """Determinism check: N independent renders of one loop schedule."""

    hashes: tuple[str, ...]
    length_samples: int

    @property
    def identical(self) -> bool:
        """True iff every repeat is byte-identical int16 to the first."""
        return len(set(self.hashes)) <= 1


@dataclass(frozen=True)
class LongFormReport:
    """V5 evidence bundle: gated figures + reported residuals (#59).

    ``passed`` gates only sliding-60s range, S7 absolute ceilings at
    every join/wrap, and repeat identicality (see module docstring);
    the p99-clause / hiss / C-05 counts and the crest range are
    reported residuals, carried from #57 for V2/V6.
    """

    master_s: float
    track_count: int
    sliding: SlidingResult
    crest: CrestResult
    repeats: RepeatResult
    seam_a_worst_fs: float
    seam_b_worst_dbfs: float
    seam_ceiling_pass: bool
    seam_p99_fail_count: int
    hiss_fail_count: int
    boundary_c3_fail_count: int
    boundary_c05_fail_count: int
    boundary_worst_abs_lu: float

    @property
    def passed(self) -> bool:
        """True iff all gated #59 items pass (residuals excluded)."""
        return self.sliding.passed and self.seam_ceiling_pass and self.repeats.identical


def sliding_loudness(
    pcm: np.ndarray, sr: int, *, window_s: float = SLIDING_WINDOW_S, hop_s: float = SLIDING_HOP_S
) -> SlidingResult:
    """Sliding-window S8 integrated LUFS + range over ``pcm`` (#59).

    Windows start at 0 and step ``hop_s``; only full ``window_s``
    windows inside the signal exist (no wrap, no padding). Each window
    is a literal :func:`musso.loudness.integrated_lufs` call. A silent
    window (-inf LUFS) makes the range infinite (gate fails) rather
    than being silently dropped.
    """
    x = np.asarray(pcm, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("pcm: must be a non-empty finite 1-D render")
    if not (math.isfinite(window_s) and window_s > 0.0):
        raise ValueError(f"window_s: must be positive, got {window_s!r}")
    if not (math.isfinite(hop_s) and hop_s > 0.0):
        raise ValueError(f"hop_s: must be positive, got {hop_s!r}")
    window = int(round(window_s * sr))
    hop = int(round(hop_s * sr))
    if window < 1 or window > x.size:
        raise ValueError(f"window_s: {window_s} s ({window} samples) does not fit {x.size} samples")
    if hop < 1:
        raise ValueError(f"hop_s: {hop_s} s rounds to {hop} samples at sr={sr}")
    starts = list(range(0, x.size - window + 1, hop))
    values = tuple(float(integrated_lufs(x[start : start + window], sr)) for start in starts)
    finite = [
        (value, start / sr)
        for value, start in zip(values, starts, strict=True)
        if math.isfinite(value)
    ]
    if not finite:
        raise ValueError("pcm: every sliding window is silent (integrated -inf LUFS)")
    lo_value, lo_at = min(finite)
    hi_value, hi_at = max(finite)
    silent = len(values) - len(finite)
    return SlidingResult(
        window_s=float(window_s),
        hop_s=float(hop_s),
        values_lufs=values,
        range_lu=math.inf if silent else float(hi_value - lo_value),
        min_lufs=float(lo_value),
        max_lufs=float(hi_value),
        min_start_s=float(lo_at),
        max_start_s=float(hi_at),
    )


def crest_factors(report: LevellingReport) -> CrestResult:
    """Per-track crest (TP - integrated LUFS, LU) from a C3 report (#59).

    musso-cleanup definition (no DESIGN/#59 formula): the post-
    levelling master-slice true peak minus integrated loudness, the
    TP-minus-LUFS crest usage of #43. Reported only — no threshold.
    """
    per_track = tuple(
        float(track.true_peak_after_dbtp - track.integrated_after_lufs) for track in report.tracks
    )
    if not per_track:
        raise ValueError("report.tracks: need at least one track")
    return CrestResult(per_track_lu=per_track, range_lu=float(max(per_track) - min(per_track)))


def int16_hashes(arrays: Sequence[np.ndarray]) -> tuple[str, ...]:
    """SHA-256 (hex) of each int16 array's little-endian bytes."""
    return tuple(hashlib.sha256(np.asarray(a, dtype="<i2").tobytes()).hexdigest() for a in arrays)


def render_loop_repeats(
    schedule: SegmentSchedule, *, repeats: int = REPEAT_COUNT
) -> tuple[RepeatResult, np.ndarray]:
    """Render one loop ``repeats`` times independently; hash int16s (#59).

    Each repeat is a fresh ``render_track`` (state reset per track, the
    production standalone-loop path), finalized int16. Returns the
    hashes/length plus the first repeat's int16 PCM (for ``loop.wav``).
    """
    if repeats < 1:
        raise ValueError(f"repeats: need >= 1, got {repeats}")
    rendered = tuple(render_track(schedule) for _ in range(repeats))
    lengths = {int(track.pcm.size) for track in rendered}
    if len(lengths) != 1:
        raise ValueError(f"pcm: repeat lengths differ {sorted(lengths)}")
    first = np.asarray(rendered[0].pcm, dtype=np.int16)
    return RepeatResult(
        hashes=int16_hashes([track.pcm for track in rendered]), length_samples=int(first.size)
    ), first


def assess_longform(
    *,
    master_pcm: np.ndarray,
    sr: int,
    report: LevellingReport,
    rows: Sequence[JoinRow],
    sliding: SlidingResult,
    repeats: RepeatResult,
) -> LongFormReport:
    """Assemble the V5 report from meter + seam + repeat evidence (#59).

    ``rows`` are ``validate_seam.validate_master`` rows over the same
    pre-crush master. The seam gate here is the S7 absolute ceilings
    only; the p99 clause of ``seam_a_pass``/``seam_b_pass`` is counted
    as a reported residual (module docstring).
    """
    x = np.asarray(master_pcm, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("master_pcm: must be a non-empty 1-D render")
    if not rows:
        raise ValueError("rows: need at least one join row (the wrap counts)")
    ceiling_pass = all(
        row.seam_a_wrap <= SEAM_MAX_SECOND_DIFF_FS and row.seam_b_wrap_dbfs <= SEAM_MAX_BAND_DBFS
        for row in rows
    )
    return LongFormReport(
        master_s=float(x.size) / sr,
        track_count=len(rows),
        sliding=sliding,
        crest=crest_factors(report),
        repeats=repeats,
        seam_a_worst_fs=float(max(row.seam_a_wrap for row in rows)),
        seam_b_worst_dbfs=float(max(row.seam_b_wrap_dbfs for row in rows)),
        seam_ceiling_pass=bool(ceiling_pass),
        seam_p99_fail_count=sum(1 for row in rows if not (row.seam_a_pass and row.seam_b_pass)),
        hiss_fail_count=sum(1 for row in rows if not row.hiss_pass),
        boundary_c3_fail_count=sum(1 for row in rows if not row.boundary_c3_pass),
        boundary_c05_fail_count=sum(1 for row in rows if not row.boundary_c05_pass),
        boundary_worst_abs_lu=float(max(abs(row.boundary_step_lu) for row in rows)),
    )


def summarize(rep: LongFormReport) -> str:
    """Human evidence lines (stdout): gates headline, residuals after."""
    sliding = rep.sliding
    lines = [
        f"master_s={rep.master_s:.1f} tracks={rep.track_count} "
        f"sliding_window_s={sliding.window_s:g} hop_s={sliding.hop_s:g} "
        f"windows={len(sliding.values_lufs)}",
        f"sliding LUFS min={sliding.min_lufs:.3f} LUFS at {sliding.min_start_s:.0f}s "
        f"max={sliding.max_lufs:.3f} LUFS at {sliding.max_start_s:.0f}s "
        f"range={sliding.range_lu:.3f} LU (gate <= {SLIDING_MAX_RANGE_LU:g} LU) "
        f"pass={sliding.passed}",
        f"crest per-track LU={[round(c, 3) for c in rep.crest.per_track_lu]} "
        f"range={rep.crest.range_lu:.3f} LU (report-only, no gate)",
        f"seam(a) worst={rep.seam_a_worst_fs:.6g} FS (ceiling {SEAM_MAX_SECOND_DIFF_FS:g} FS); "
        f"seam(b) worst={rep.seam_b_worst_dbfs:.2f} dBFS (ceiling {SEAM_MAX_BAND_DBFS:g} dBFS); "
        f"absolute-ceiling pass={rep.seam_ceiling_pass}",
        f"residuals (reported, not gated): seam p99-clause fails={rep.seam_p99_fail_count}"
        f"/{rep.track_count}; hiss-band fails={rep.hiss_fail_count}/{rep.track_count}; "
        f"boundary C3 fails={rep.boundary_c3_fail_count}/{rep.track_count}; "
        f"C-05 fails={rep.boundary_c05_fail_count}/{rep.track_count}; "
        f"worst |boundary step|={rep.boundary_worst_abs_lu:.3f} LU",
        f"repeats={len(rep.repeats.hashes)} identical={rep.repeats.identical} "
        f"length_samples={rep.repeats.length_samples} "
        f"sha256={[h[:12] for h in rep.repeats.hashes]}",
        f"longform passed={rep.passed} (sliding + seam ceilings + repeats)",
    ]
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="validate_longform.py",
        description="V5 (#59): >=20-min long-form metrics (sliding LUFS, crest, seams, repeats).",
    )
    parser.add_argument(
        "--fixture",
        metavar="DIR",
        help="render the deterministic fixture into DIR (master.wav, loop.wav, joins.csv)",
    )
    parser.add_argument(
        "--tracks",
        type=int,
        default=FIXTURE_TRACK_COUNT,
        help=f"fixture track count (default {FIXTURE_TRACK_COUNT})",
    )
    parser.add_argument(
        "--loop-repeats",
        type=int,
        default=FIXTURE_LOOP_REPEATS,
        help=f"fixture 4 s repeats per track (default {FIXTURE_LOOP_REPEATS} = 128 s)",
    )
    parser.add_argument(
        "--window-s",
        type=float,
        default=SLIDING_WINDOW_S,
        help=f"sliding window seconds (default {SLIDING_WINDOW_S:g})",
    )
    parser.add_argument(
        "--hop-s",
        type=float,
        default=SLIDING_HOP_S,
        help=f"sliding hop seconds (default {SLIDING_HOP_S:g})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    if not args.fixture:
        _build_parser().error("--fixture DIR is required")
    out_dir = Path(args.fixture)
    try:
        levelled = validate_seam.render_fixture_master(
            track_count=args.tracks, loop_repeats=args.loop_repeats
        )
        pcm = levelled.master.pcm.astype(np.float64)
        sr = int(levelled.master.sr)
        master_s = float(pcm.size) / sr
        if master_s < MIN_MASTER_S:
            print(
                f"validate_longform: scaled fixture {master_s:.1f}s < {MIN_MASTER_S:g}s "
                "issue #59 floor (seconds-scale unit multiples; defaults are full scale)",
                file=sys.stderr,
            )
        joins = validate_seam.joins_from_levelled(levelled)
        rows = validate_seam.validate_master(pcm, sr, joins)
        sliding = sliding_loudness(pcm, sr, window_s=args.window_s, hop_s=args.hop_s)
        schedule = levelled.plan.master_tracks[0].schedule
        repeats, loop_pcm16 = render_loop_repeats(schedule)
        rep = assess_longform(
            master_pcm=pcm,
            sr=sr,
            report=levelled.report,
            rows=rows,
            sliding=sliding,
            repeats=repeats,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        validate_seam.write_wav_mono16(out_dir / "master.wav", finalize(levelled.master.pcm), sr)
        validate_seam.write_wav_mono16(out_dir / "loop.wav", loop_pcm16, sr)
        (out_dir / "joins.csv").write_text(
            "at_sample,from_key,to_key\n"
            + "".join(
                f"{j.at_sample},{validate_seam.format_key(j.from_key)},"
                f"{validate_seam.format_key(j.to_key)}\n"
                for j in joins
            ),
            encoding="utf-8",
        )
    except (OSError, ValueError) as exc:
        print(f"validate_longform: error: {exc}", file=sys.stderr)
        return 2
    print(summarize(rep))
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
