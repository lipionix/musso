"""V3 seam + boundary validation (issue #57): per-join CSV evidence.

Validates a rendered collection master at every join plus the master
wrap: S7 seam metrics (a) second-difference and (b) 5-10 kHz band RMS
(one definition, ``musso.synth.seam_metrics``, rotated at each join
exactly as ``render_master`` scores internal joins) vs the internal
99th percentile and the frozen ``SEAM_MAX_*`` ceilings; hiss-band
(3-8 kHz) RMS last-2s vs first-2s across the join (both windows cyclic
at the wrap); boundary-step loudness (integrated LUFS over
[join, join+3s) minus [join-3s, join), cyclic at the wrap) against both
readings of the thresholds: the C3 gate ``LEVEL_BOUNDARY_MAX_LU``
(<=3 LU, asserted by #49) and the DESIGN C-05 per-join step (<=1.0 LU,
informational here — DESIGN assigns reconciliation of the two to
V2/V6, so this tool reports both and gates on C3 only). Each row also
carries its key-distance class (``keydist``: same-key / neighbour-key /
other) so same-key and neighbour-key joins separate in the CSV.

Modes:

- Fixture: ``validate_seam.py --fixture MASTER.wav [--csv OUT.csv]``
  renders the deterministic >=10 min fixture collection through
  ``level_master`` (C3 two-pass levelling, pre-crush), writes the
  finalized WAV artifact (never committed), and validates the
  pre-crush float master — the same signal production scores.
- Existing master: ``validate_seam.py MASTER.wav --joins JOINS.csv``
  validates a 16-bit mono WAV against a join spec with columns
  ``at_sample,from_key,to_key`` (keys ``<tonic_pc>:<major|minor>``;
  ``at_sample == len(pcm)`` — or any join at sample 0 — is the wrap).

Exit code: 0 when every row passes (seam a+b, hiss band, C3 boundary),
1 on any failure, 2 on usage/IO errors. A summary (per-class counts,
seam fail rates, worst values) goes to stderr; the CSV goes to stdout
unless ``--csv`` names a file.

musso-cleanup derivations (issue #57 pins bands/windows/thresholds,
not estimators): band RMS reuses the S7 rectangular-FFT Parseval
estimator (``render._band_rms`` recipe) parametrised to 3-8 kHz; the
C-05 1.0 LU reading is a DESIGN row value with no production constant,
pinned here as ``C05_BOUNDARY_MAX_LU``.
"""

import argparse
import csv
import hashlib
import math
import sys
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from musso.constants import SAMPLE_RATE
from musso.loudness import integrated_lufs
from musso.plan import CollectionPlan, PlannedTrack, keydist
from musso.schedule import Gains, Key, Segment, SegmentSchedule, Slot, Tempo
from musso.synth import (
    LEVEL_BOUNDARY_MAX_LU,
    LEVEL_BOUNDARY_WINDOW_S,
    SEAM_MAX_BAND_DBFS,
    SEAM_MAX_SECOND_DIFF_FS,
    LevelledMaster,
    finalize,
    level_master,
    seam_metrics,
)
from musso.transcription import NoteEvent

SR = SAMPLE_RATE

HISS_BAND_LO_HZ = 3000.0  # V3 (#57): hiss-band low edge 3 kHz
HISS_BAND_HI_HZ = 8000.0  # V3 (#57): hiss-band high edge 8 kHz
HISS_WINDOW_S = 2.0  # V3 (#57): last-2s vs first-2s across the join
HISS_MAX_DELTA_DB = 1.0  # V3 (#57): |hiss delta| <= 1.0 dB across a join
C05_BOUNDARY_MAX_LU = 1.0  # DESIGN C-05: per-join step <= 1.0 LU (informational, V2/V6 reconciles)

CSV_FIELDS = (
    "join_index",
    "kind",
    "at_sample",
    "at_seconds",
    "from_key",
    "to_key",
    "keydist",
    "key_class",
    "seam_a_wrap",
    "seam_a_internal_p99",
    "seam_a_ceiling",
    "seam_a_pass",
    "seam_b_wrap_dbfs",
    "seam_b_internal_p99_dbfs",
    "seam_b_ceiling_dbfs",
    "seam_b_pass",
    "hiss_band_before_dbfs",
    "hiss_band_after_dbfs",
    "hiss_delta_db",
    "hiss_max_delta_db",
    "hiss_pass",
    "boundary_before_lufs",
    "boundary_after_lufs",
    "boundary_step_lu",
    "boundary_c3_max_lu",
    "boundary_c3_pass",
    "boundary_c05_max_lu",
    "boundary_c05_pass",
    "passed",
)


@dataclass(frozen=True)
class JoinSpec:
    """One join to score: sample position + keys either side (#57)."""

    at_sample: int
    from_key: Key
    to_key: Key


@dataclass(frozen=True)
class JoinRow:
    """Per-join validation figures + pass flags (issue #57)."""

    join_index: int
    kind: str  # "join" | "wrap"
    at_sample: int
    at_seconds: float
    from_key: Key
    to_key: Key
    keydist: int
    key_class: str  # "same-key" | "neighbour-key" | "other"
    seam_a_wrap: float
    seam_a_internal_p99: float
    seam_a_pass: bool
    seam_b_wrap_dbfs: float
    seam_b_internal_p99_dbfs: float
    seam_b_pass: bool
    hiss_band_before_dbfs: float
    hiss_band_after_dbfs: float
    hiss_delta_db: float
    hiss_pass: bool
    boundary_before_lufs: float
    boundary_after_lufs: float
    boundary_step_lu: float
    boundary_c3_pass: bool
    boundary_c05_pass: bool

    @property
    def passed(self) -> bool:
        """True iff seam (a)+(b), hiss band and the C3 boundary gate pass.

        The C-05 <=1.0 LU reading is reported per row but informational:
        DESIGN assigns reconciling it with the C3 <=3 LU gate to V2/V6.
        """
        return self.seam_a_pass and self.seam_b_pass and self.hiss_pass and self.boundary_c3_pass


def format_key(key: Key) -> str:
    """``<tonic_pc>:<mode>`` spelling used in CSVs and join specs."""
    return f"{key.tonic_pc}:{key.mode}"


def parse_key(text: str) -> Key:
    """Inverse of :func:`format_key`; raises ``ValueError`` on junk."""
    pc, sep, mode = text.strip().partition(":")
    if not sep or mode not in ("major", "minor"):
        raise ValueError(f"key: expected '<tonic_pc>:major|minor', got {text!r}")
    try:
        tonic_pc = int(pc)
    except ValueError:
        raise ValueError(f"key: tonic_pc must be an int, got {text!r}") from None
    return Key(tonic_pc, mode)


def key_class(dist: int) -> str:
    """CSV class for a ``keydist`` value (issue #57 separation)."""
    if dist == 0:
        return "same-key"
    if dist == 1:
        return "neighbour-key"
    return "other"


def _band_rms_dbfs(x: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> float:
    """Band RMS in dBFS via rectangular FFT (S7 estimator, #37 recipe).

    Parseval weights double positive-frequency bins (DC/Nyquist
    single); an empty band reads -inf.
    """
    size = x.size
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(size, d=1.0 / sr)
    band = (freqs >= lo_hz) & (freqs <= hi_hz)
    if not np.any(band):
        return -math.inf
    weights = np.full(freqs.shape, 2.0, dtype=np.float64)
    weights[0] = 1.0
    if size % 2 == 0:
        weights[-1] = 1.0
    power = float(np.sum(weights[band] * np.abs(spectrum[band]) ** 2)) / float(size * size)
    return 20.0 * math.log10(math.sqrt(power)) if power > 0.0 else -math.inf


def _cyclic_window(pcm: np.ndarray, end: int, start: int) -> np.ndarray:
    """``pcm[start:end]`` with wraparound when the range crosses 0/len."""
    if start >= 0 and end <= pcm.size and start < end:
        return pcm[start:end]
    return np.concatenate((pcm[start % pcm.size :], pcm[: end % pcm.size]))


def validate_master(pcm: np.ndarray, sr: int, joins: Sequence[JoinSpec]) -> tuple[JoinRow, ...]:
    """Score ``pcm`` at every join in ``joins`` (wrap included) -> rows.

    A join at ``at_sample == len(pcm)`` (or 0) is the wrap. Raises
    ``ValueError`` for junk specifications: no joins, out-of-range or
    duplicate joins, or joins closer than the 3 s boundary window
    (windows would cross a neighbouring join and stop measuring the
    join they name).
    """
    x = np.asarray(pcm, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("pcm: must be a non-empty finite 1-D render")
    if not joins:
        raise ValueError("joins: need at least one join (the wrap counts)")
    n = int(x.size)
    at_points = [0 if j.at_sample in (0, n) else j.at_sample for j in joins]
    for j, at in zip(joins, at_points, strict=True):
        if at != 0 and not 0 < at < n:
            raise ValueError(f"joins: at_sample {j.at_sample} outside [0, {n}]")
    if len(set(at_points)) != len(at_points):
        raise ValueError("joins: duplicate join positions")
    window = int(round(LEVEL_BOUNDARY_WINDOW_S * sr))
    ordered = sorted(at_points)
    gaps = [b - a for a, b in zip(ordered, ordered[1:], strict=False)]
    if ordered:
        gaps.append(ordered[0] + n - ordered[-1])
    if gaps and min(gaps) < window:
        raise ValueError(
            f"joins: nearest joins are {min(gaps)} samples apart (< the "
            f"{LEVEL_BOUNDARY_WINDOW_S} s boundary window); the boundary step "
            "would cross a neighbouring join"
        )
    hiss_n = int(round(HISS_WINDOW_S * sr))
    rows: list[JoinRow] = []
    for index, (spec, at) in enumerate(zip(joins, at_points, strict=True)):
        wrap = at == 0
        rotated = x if wrap else np.concatenate((x[at:], x[:at]))
        seam = seam_metrics(rotated, sr)
        hiss_before = _band_rms_dbfs(
            _cyclic_window(x, at, at - hiss_n), sr, HISS_BAND_LO_HZ, HISS_BAND_HI_HZ
        )
        hiss_after = _band_rms_dbfs(
            _cyclic_window(x, at + hiss_n, at), sr, HISS_BAND_LO_HZ, HISS_BAND_HI_HZ
        )
        hiss_delta = hiss_after - hiss_before
        boundary_before = integrated_lufs(_cyclic_window(x, at, at - window), sr)
        boundary_after = integrated_lufs(_cyclic_window(x, at + window, at), sr)
        step = boundary_after - boundary_before
        dist = keydist(spec.from_key, spec.to_key)
        rows.append(
            JoinRow(
                join_index=index,
                kind="wrap" if wrap else "join",
                at_sample=n if wrap else at,
                at_seconds=(n if wrap else at) / sr,
                from_key=spec.from_key,
                to_key=spec.to_key,
                keydist=dist,
                key_class=key_class(dist),
                seam_a_wrap=seam.second_diff_wrap,
                seam_a_internal_p99=seam.second_diff_internal_p99,
                seam_a_pass=seam.second_diff_pass,
                seam_b_wrap_dbfs=seam.band_rms_wrap_dbfs,
                seam_b_internal_p99_dbfs=seam.band_rms_internal_p99_dbfs,
                seam_b_pass=seam.band_pass,
                hiss_band_before_dbfs=float(hiss_before),
                hiss_band_after_dbfs=float(hiss_after),
                hiss_delta_db=float(hiss_delta),
                hiss_pass=bool(abs(hiss_delta) <= HISS_MAX_DELTA_DB),
                boundary_before_lufs=float(boundary_before),
                boundary_after_lufs=float(boundary_after),
                boundary_step_lu=float(step),
                boundary_c3_pass=bool(abs(step) <= LEVEL_BOUNDARY_MAX_LU),
                boundary_c05_pass=bool(abs(step) <= C05_BOUNDARY_MAX_LU),
            )
        )
    return tuple(rows)


def render_csv(rows: Sequence[JoinRow]) -> str:
    """Serialize rows to the per-join CSV text (issue #57 output)."""

    def fmt(value: float) -> str:
        return f"{value:.6g}" if math.isfinite(value) else ("inf" if value > 0 else "-inf")

    lines = [",".join(CSV_FIELDS)]
    for r in rows:
        lines.append(
            ",".join(
                [
                    str(r.join_index),
                    r.kind,
                    str(r.at_sample),
                    f"{r.at_seconds:.3f}",
                    format_key(r.from_key),
                    format_key(r.to_key),
                    str(r.keydist),
                    r.key_class,
                    fmt(r.seam_a_wrap),
                    fmt(r.seam_a_internal_p99),
                    fmt(SEAM_MAX_SECOND_DIFF_FS),
                    str(r.seam_a_pass).lower(),
                    fmt(r.seam_b_wrap_dbfs),
                    fmt(r.seam_b_internal_p99_dbfs),
                    fmt(SEAM_MAX_BAND_DBFS),
                    str(r.seam_b_pass).lower(),
                    fmt(r.hiss_band_before_dbfs),
                    fmt(r.hiss_band_after_dbfs),
                    fmt(r.hiss_delta_db),
                    fmt(HISS_MAX_DELTA_DB),
                    str(r.hiss_pass).lower(),
                    fmt(r.boundary_before_lufs),
                    fmt(r.boundary_after_lufs),
                    fmt(r.boundary_step_lu),
                    fmt(LEVEL_BOUNDARY_MAX_LU),
                    str(r.boundary_c3_pass).lower(),
                    fmt(C05_BOUNDARY_MAX_LU),
                    str(r.boundary_c05_pass).lower(),
                    str(r.passed).lower(),
                ]
            )
        )
    return "\n".join(lines) + "\n"


def seam_fail_rate(rows: Sequence[JoinRow], cls: str) -> tuple[int, int, float]:
    """(joins, seam failures, rate) for one key class (0.0 when empty)."""
    subset = [r for r in rows if r.key_class == cls]
    fails = sum(1 for r in subset if not (r.seam_a_pass and r.seam_b_pass))
    return len(subset), fails, (fails / len(subset) if subset else 0.0)


def neighbour_fail_rate_over_2x(rows: Sequence[JoinRow]) -> bool:
    """Issue #57 trigger: neighbour-key seam fail rate > 2x same-key rate."""
    _n_same, _f_same, rate_same = seam_fail_rate(rows, "same-key")
    _n_near, _f_near, rate_near = seam_fail_rate(rows, "neighbour-key")
    return rate_near > 2.0 * rate_same


def summarize(rows: Sequence[JoinRow]) -> str:
    """Human summary lines (stderr): per-class rates + worst values."""
    lines = [f"joins={len(rows)} passed={sum(1 for r in rows if r.passed)}"]
    for cls in ("same-key", "neighbour-key", "other"):
        total, fails, rate = seam_fail_rate(rows, cls)
        if total:
            lines.append(f"{cls}: joins={total} seam_fail={fails} rate={rate:.3f}")
    lines.append(
        "neighbour seam fail rate >2x same-key (revert-task trigger): "
        f"{neighbour_fail_rate_over_2x(rows)}"
    )
    if rows:
        worst_a = max(rows, key=lambda r: r.seam_a_wrap)
        worst_b = max(rows, key=lambda r: r.seam_b_wrap_dbfs)
        worst_hiss = max(rows, key=lambda r: abs(r.hiss_delta_db))
        worst_step = max(rows, key=lambda r: abs(r.boundary_step_lu))
        lines.append(
            f"worst seam(a)={worst_a.seam_a_wrap:.6g} FS at join {worst_a.join_index} "
            f"(ceiling {SEAM_MAX_SECOND_DIFF_FS:g} FS); "
            f"worst seam(b)={worst_b.seam_b_wrap_dbfs:.2f} dBFS at join "
            f"{worst_b.join_index} (ceiling {SEAM_MAX_BAND_DBFS:g} dBFS); "
            f"worst |hiss delta|={abs(worst_hiss.hiss_delta_db):.2f} dB at join "
            f"{worst_hiss.join_index} (gate +-{HISS_MAX_DELTA_DB:g} dB); "
            f"worst |boundary step|={abs(worst_step.boundary_step_lu):.2f} LU at join "
            f"{worst_step.join_index} (C3 gate {LEVEL_BOUNDARY_MAX_LU:g} LU, "
            f"C-05 reading {C05_BOUNDARY_MAX_LU:g} LU)"
        )
    return "\n".join(lines)


# --- Deterministic fixture master (issue #57: >=10 min, fixture tracks) -----
# Key walk cycles same-key and neighbour-key joins (incl. the wrap):
# C C G G Emin Emin Amin Amin C G -> joins same,neigh,same,neigh,same,
# neigh,same,neigh,neigh, wrap neigh. Gains alternate +-3 dB across
# tracks so C3 levelling has real range to remove (the #49 recipe).
KEY_WALK: tuple[Key, ...] = (
    Key(0, "major"),
    Key(0, "major"),
    Key(7, "major"),
    Key(7, "major"),
    Key(4, "minor"),
    Key(4, "minor"),
    Key(9, "minor"),
    Key(9, "minor"),
    Key(0, "major"),
    Key(7, "major"),
)
FIXTURE_GAIN_FACTORS: tuple[float, ...] = (
    1.0,
    10.0 ** (-3.0 / 20.0),
    10.0 ** (3.0 / 20.0),
    1.0,
    10.0 ** (-3.0 / 20.0),
    10.0 ** (3.0 / 20.0),
    1.0,
    10.0 ** (-3.0 / 20.0),
    10.0 ** (3.0 / 20.0),
    1.0,
)
FIXTURE_LOOP_REPEATS = 16  # 2-bar unit @120bpm = 4 s; 16 repeats = 64 s/track
FIXTURE_TRACK_COUNT = 10  # 10 x 64 s = 640 s >= 10 min


def build_fixture_plan(
    *, track_count: int = FIXTURE_TRACK_COUNT, loop_repeats: int = FIXTURE_LOOP_REPEATS
) -> CollectionPlan:
    """Deterministic seconds-scale-or-larger fixture collection (#57).

    2-bar units at 120 bpm tile the segment exactly (the #48/#49
    fixture recipe); melody/bassline patterns repeat per unit.
    """
    if track_count < 2:
        raise ValueError("track_count: fixture master needs >= 2 tracks")
    unit_s = 4.0
    loop_s = unit_s * loop_repeats
    tracks: list[PlannedTrack] = []
    for i in range(track_count):
        key = KEY_WALK[i % len(KEY_WALK)]
        factor = FIXTURE_GAIN_FACTORS[i % len(FIXTURE_GAIN_FACTORS)]
        melody: list[NoteEvent] = []
        bassline: list[NoteEvent] = []
        for unit in range(loop_repeats):
            for offset, midi in ((0.0, 72), (0.5, 74), (1.0, 76), (1.5, 79)):
                melody.append(NoteEvent(unit * unit_s + offset, 0.4, midi, 1.0))
            for offset, dur, midi in ((0.5, 1.0, 48), (2.5, 0.5, 43)):
                bassline.append(NoteEvent(unit * unit_s + offset, dur, midi, 1.0))
        roots = tuple((key.tonic_pc + 7 * j) % 12 for j in range(2 * loop_repeats))
        schedule = SegmentSchedule(
            pcm_hash=hashlib.sha256(f"validate-seam-{i}".encode()).hexdigest(),
            segment=Segment(0.0, loop_s, False, 0),
            key=key,
            tempo=Tempo(2, 0.0, tempo_bpm=120.0),
            slots=tuple(Slot(j, 1, roots[j], key.mode) for j in range(2 * loop_repeats)),
            density_target=0.5,
            register_centre=69.0,
            melody=tuple(melody),
            bassline=tuple(bassline),
            gains=Gains(
                pad=1.0 * factor,
                lead=0.4 * factor,
                bass=0.6 * factor,
                hiss=0.8 * factor,
            ),
            loop_repeats=loop_repeats,
            sr=SR,
        )
        tracks.append(PlannedTrack(i, None, schedule, key, key, 0, True, None))
    return CollectionPlan(tuple(tracks))


def joins_from_levelled(levelled: LevelledMaster) -> tuple[JoinSpec, ...]:
    """Join specs (incl. wrap) from a levelled master's timeline."""
    planned = levelled.plan.master_tracks
    master = levelled.master
    specs: list[JoinSpec] = []
    for idx, entry in enumerate(master.timeline):
        nxt = planned[(idx + 1) % len(planned)]
        specs.append(
            JoinSpec(
                at_sample=int(entry.end_sample),
                from_key=entry.key,
                to_key=nxt.target_key,
            )
        )
    return tuple(specs)


def render_fixture_master(
    *, track_count: int = FIXTURE_TRACK_COUNT, loop_repeats: int = FIXTURE_LOOP_REPEATS
) -> LevelledMaster:
    """Levelled fixture master: C3 definitions are what V3 measures."""
    return level_master(build_fixture_plan(track_count=track_count, loop_repeats=loop_repeats))


# --- WAV + join-spec IO -------------------------------------------------------


def read_wav_mono16(path: Path) -> tuple[np.ndarray, int]:
    """Read 16-bit PCM mono WAV -> float64 in [-1, 1) + sample rate."""
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(
                f"{path}: expected mono 16-bit WAV, got {wav.getnchannels()} channel(s), "
                f"{wav.getsampwidth() * 8}-bit"
            )
        sr = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    return pcm, sr


def write_wav_mono16(path: Path, pcm16: np.ndarray, sr: int) -> None:
    """Write int16 mono WAV (fixture artifact; never committed)."""
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(np.asarray(pcm16, dtype="<i2").tobytes())


def read_join_spec(path: Path) -> tuple[JoinSpec, ...]:
    """Parse ``at_sample,from_key,to_key`` CSV (header row optional)."""
    specs: list[JoinSpec] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row or row[0].strip() == "at_sample":
                continue
            if len(row) != 3:
                raise ValueError(f"{path}: join rows need 3 columns, got {row!r}")
            specs.append(
                JoinSpec(
                    at_sample=int(row[0]),
                    from_key=parse_key(row[1]),
                    to_key=parse_key(row[2]),
                )
            )
    return tuple(specs)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="validate_seam.py",
        description="V3 (#57): per-join seam/boundary validation CSV for a rendered master.",
    )
    parser.add_argument(
        "master",
        help="master WAV to validate, or (with --fixture) the WAV path to write",
    )
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="render the deterministic fixture master first (>=10 min by default)",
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
        help=f"fixture repeats per 64 s loop (default {FIXTURE_LOOP_REPEATS})",
    )
    parser.add_argument(
        "--joins",
        metavar="JOINS.csv",
        help="join spec for an existing master: at_sample,from_key,to_key",
    )
    parser.add_argument("--csv", metavar="OUT.csv", help="write CSV here (default stdout)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    master_path = Path(args.master)
    try:
        if args.fixture:
            if args.joins:
                _build_parser().error("--joins does not apply with --fixture")
            levelled = render_fixture_master(
                track_count=args.tracks, loop_repeats=args.loop_repeats
            )
            pcm = levelled.master.pcm.astype(np.float64)
            sr = levelled.master.sr
            write_wav_mono16(master_path, finalize(levelled.master.pcm), sr)
            joins = joins_from_levelled(levelled)
        else:
            if not args.joins:
                _build_parser().error("--joins JOINS.csv is required without --fixture")
            pcm, sr = read_wav_mono16(master_path)
            joins = read_join_spec(Path(args.joins))
        rows = validate_master(pcm, sr, joins)
    except (OSError, ValueError, wave.Error) as exc:
        print(f"validate_seam: error: {exc}", file=sys.stderr)
        return 2
    text = render_csv(rows)
    if args.csv:
        Path(args.csv).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    print(summarize(rows), file=sys.stderr)
    return 0 if all(r.passed for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
