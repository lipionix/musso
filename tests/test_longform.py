"""V5 (#59): long-form metrics check (tools/validate_longform.py).

Acceptance (issue #59): on a >=20-min fixture master, sliding-60s
LUFS range <=2.0 LU, S7 seam metrics pass at every join/wrap, and 5
repeats of one loop are byte-identical int16. The tool defaults render
the full 1280 s fixture (#57 recipe at V5 scale); these tests use the
seconds-scale multiple (6 tracks x 8 s) plus synthetic sliding units,
the #57 scaled-fixture precedent. Gate vs residual follows the tool
docstring: absolute S7 ceilings gate; the seam(a) p99 clause, hiss
band (fails every join — #57 pinned conflation) and C-05 step are
reported residuals, pinned as such below; crest range is report-only
(no threshold exists).
"""

import csv
import importlib.util
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from musso.constants import SAMPLE_RATE
from musso.loudness import integrated_lufs
from musso.synth import SEAM_MAX_BAND_DBFS, SEAM_MAX_SECOND_DIFF_FS

SR = SAMPLE_RATE
ROOT = Path(__file__).resolve().parent.parent


def _tool() -> Any:
    """Load tools/validate_longform.py (precedent: test_validate_seam)."""
    spec = importlib.util.spec_from_file_location(
        "musso_validate_longform_tool", ROOT / "tools" / "validate_longform.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lf = _tool()
vs = lf.validate_seam


@pytest.fixture(scope="module")
def levelled() -> Any:
    """6 tracks x 8 s (tool fixture recipe, seconds-scale multiple)."""
    return vs.render_fixture_master(track_count=6, loop_repeats=2)


@pytest.fixture(scope="module")
def pcm(levelled: Any) -> np.ndarray:
    return levelled.master.pcm.astype(np.float64)


@pytest.fixture(scope="module")
def rows(levelled: Any, pcm: np.ndarray) -> tuple[Any, ...]:
    return vs.validate_master(pcm, SR, vs.joins_from_levelled(levelled))


@pytest.fixture(scope="module")
def repeats(levelled: Any) -> Any:
    schedule = levelled.plan.master_tracks[0].schedule
    result, first_pcm = lf.render_loop_repeats(schedule)
    return result, first_pcm


@pytest.fixture(scope="module")
def report(levelled: Any, pcm: np.ndarray, rows: tuple[Any, ...], repeats: Any) -> Any:
    sliding = lf.sliding_loudness(pcm, SR, window_s=10.0, hop_s=2.0)
    return lf.assess_longform(
        master_pcm=pcm,
        sr=SR,
        report=levelled.report,
        rows=rows,
        sliding=sliding,
        repeats=repeats[0],
    )


def test_pinned_constants_defaults_meet_floor() -> None:
    assert lf.MIN_MASTER_S == 1200.0  # #59: >=20 min
    assert lf.SLIDING_WINDOW_S == 60.0  # #59: sliding 60 s
    assert lf.SLIDING_MAX_RANGE_LU == 2.0  # #59 acceptance (R05#9)
    assert lf.SLIDING_HOP_S == 1.0  # musso-cleanup pin
    assert lf.REPEAT_COUNT == 5  # #59: repeated 5x
    # Default fixture: 10 tracks x 32 repeats x 4 s unit = 1280 s >= floor.
    assert lf.FIXTURE_TRACK_COUNT * lf.FIXTURE_LOOP_REPEATS * 4.0 >= lf.MIN_MASTER_S


def test_sliding_loudness_synthetic_step() -> None:
    # Two steady sine segments 12.04 dB apart; full windows inside each
    # segment read the amplitude ratio, crossing windows land between.
    t = np.arange(12 * SR, dtype=np.float64) / SR
    amps = np.where(t < 6.0, 0.1, 0.4)
    sig = amps * np.sin(2.0 * np.pi * 440.0 * t)
    result = lf.sliding_loudness(sig, SR, window_s=4.0, hop_s=1.0)
    assert len(result.values_lufs) == 9  # starts 0..8 s at 1 s hop
    assert result.range_lu == pytest.approx(
        max(result.values_lufs) - min(result.values_lufs), abs=1e-9
    )
    assert result.range_lu == pytest.approx(20.0 * math.log10(4.0), abs=0.25)
    assert result.min_lufs == pytest.approx(min(result.values_lufs))
    assert result.passed is False  # 12 LU range breaches the #59 gate
    vals = [round(v, 2) for v in result.values_lufs]
    print(f"synthetic step range={result.range_lu:.3f} LU values={vals}")


def test_sliding_loudness_validation() -> None:
    sig = np.full(4 * SR, 0.1)
    with pytest.raises(ValueError, match="does not fit"):
        lf.sliding_loudness(sig, SR, window_s=10.0)
    with pytest.raises(ValueError, match="window_s"):
        lf.sliding_loudness(sig, SR, window_s=0.0)
    with pytest.raises(ValueError, match="hop_s"):
        lf.sliding_loudness(sig, SR, window_s=2.0, hop_s=0.0)
    with pytest.raises(ValueError, match="silent"):
        lf.sliding_loudness(np.zeros(4 * SR), SR, window_s=2.0)
    junk = sig.copy()
    junk[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        lf.sliding_loudness(junk, SR, window_s=2.0)


def test_sliding_on_fixture_master(levelled: Any, pcm: np.ndarray, report: Any) -> None:
    sliding = report.sliding
    assert sliding.window_s == 10.0 and sliding.hop_s == 2.0
    assert len(sliding.values_lufs) == 20  # (48-10)/2 + 1 windows
    # Independent recomputation: literal S8 calls on the same slices.
    first = integrated_lufs(pcm[: 10 * SR], SR)
    last_at = 38 * SR
    last = integrated_lufs(pcm[last_at : last_at + 10 * SR], SR)
    assert sliding.values_lufs[0] == pytest.approx(first, abs=1e-9)
    assert sliding.values_lufs[-1] == pytest.approx(last, abs=1e-9)
    assert sliding.min_lufs == pytest.approx(min(sliding.values_lufs))
    assert sliding.max_lufs == pytest.approx(max(sliding.values_lufs))
    assert sliding.range_lu == pytest.approx(sliding.max_lufs - sliding.min_lufs, abs=1e-9)
    assert sliding.passed  # scaled fixture sits inside the #59 2.0 LU gate
    assert report.track_count == 6
    print(
        f"sliding10 range={sliding.range_lu:.3f} LU min={sliding.min_lufs:.3f} "
        f"at {sliding.min_start_s:.0f}s max={sliding.max_lufs:.3f} at {sliding.max_start_s:.0f}s"
    )


def test_crest_factors_match_levelling_report(levelled: Any, report: Any) -> None:
    expected = tuple(
        track.true_peak_after_dbtp - track.integrated_after_lufs for track in levelled.report.tracks
    )
    assert report.crest.per_track_lu == pytest.approx(expected, abs=1e-12)
    assert report.crest.range_lu == pytest.approx(max(expected) - min(expected), abs=1e-12)
    assert all(math.isfinite(c) for c in expected)
    print(
        "crest: "
        + ", ".join(f"t{i}={c:.3f}" for i, c in enumerate(expected))
        + f" range={report.crest.range_lu:.3f} LU (report-only)"
    )


def test_seam_ceilings_gate_and_residuals_pinned(rows: tuple[Any, ...], report: Any) -> None:
    assert len(rows) == 6  # 5 joins + wrap
    for row in rows:
        print(
            f"join{row.join_index} seam(a)={row.seam_a_wrap:.6g} p99={row.seam_a_internal_p99:.6g} "
            f"a_pass={row.seam_a_pass}; seam(b)={row.seam_b_wrap_dbfs:.2f} "
            f"b_pass={row.seam_b_pass}; "
            f"hiss={row.hiss_delta_db:+.2f} pass={row.hiss_pass}; step={row.boundary_step_lu:+.3f} "
            f"C3={row.boundary_c3_pass} C05={row.boundary_c05_pass}"
        )
        # Gated: frozen absolute S7 ceilings hold at every join/wrap.
        assert row.seam_a_wrap <= SEAM_MAX_SECOND_DIFF_FS
        assert row.seam_b_wrap_dbfs <= SEAM_MAX_BAND_DBFS
        # Production pass rule recomputed (p99 clause included there).
        assert row.seam_a_pass == (
            row.seam_a_wrap <= row.seam_a_internal_p99
            and row.seam_a_wrap <= SEAM_MAX_SECOND_DIFF_FS
        )
        # Residuals pinned from #57: hiss gate fails at every join on
        # the realistic fixture; C3 boundary passes, C-05 is reported.
        assert row.hiss_delta_db > vs.HISS_MAX_DELTA_DB
        assert not row.hiss_pass
        assert row.boundary_c3_pass
    assert report.seam_ceiling_pass
    assert report.seam_a_worst_fs == pytest.approx(max(r.seam_a_wrap for r in rows))
    assert report.seam_b_worst_dbfs == pytest.approx(max(r.seam_b_wrap_dbfs for r in rows))
    assert report.seam_p99_fail_count == sum(
        1 for r in rows if not (r.seam_a_pass and r.seam_b_pass)
    )
    assert report.hiss_fail_count == len(rows)
    assert report.boundary_c3_fail_count == 0
    assert report.boundary_c05_fail_count == sum(1 for r in rows if not r.boundary_c05_pass)
    assert report.boundary_worst_abs_lu == pytest.approx(max(abs(r.boundary_step_lu) for r in rows))
    print(lf.summarize(report))


def test_repeats_byte_identical_and_mutation_detected(
    levelled: Any, repeats: Any, report: Any
) -> None:
    result, first_pcm = repeats
    schedule = levelled.plan.master_tracks[0].schedule
    assert len(result.hashes) == lf.REPEAT_COUNT == 5
    assert result.identical
    assert len(set(result.hashes)) == 1
    assert result.length_samples == first_pcm.size == schedule.loop_length_samples
    assert report.repeats.identical
    # Negative control: one flipped sample must change the hash.
    mutated = first_pcm.copy()
    mutated[0] = int(mutated[0]) + 1 if int(mutated[0]) < 32767 else int(mutated[0]) - 1
    hashes = lf.int16_hashes([first_pcm, mutated])
    assert hashes[0] != hashes[1]
    assert not lf.RepeatResult(hashes=hashes, length_samples=int(first_pcm.size)).identical
    print(f"repeat sha256={result.hashes[0]} samples={result.length_samples}")


def test_assess_gates_each_fail_independently(
    levelled: Any, pcm: np.ndarray, rows: tuple[Any, ...], report: Any
) -> None:
    assert report.passed  # scaled fixture: every gated item passes
    sliding = report.sliding
    # Sliding-range breach alone fails the gate.
    wide = replace(sliding, range_lu=lf.SLIDING_MAX_RANGE_LU + 0.1)
    assert not lf.assess_longform(
        master_pcm=pcm,
        sr=SR,
        report=levelled.report,
        rows=rows,
        sliding=wide,
        repeats=report.repeats,
    ).passed
    # One absolute-ceiling breach at any join fails the gate.
    clicked = tuple(
        replace(r, seam_a_wrap=SEAM_MAX_SECOND_DIFF_FS + 1.0) if i == 2 else r
        for i, r in enumerate(rows)
    )
    breached = lf.assess_longform(
        master_pcm=pcm,
        sr=SR,
        report=levelled.report,
        rows=clicked,
        sliding=sliding,
        repeats=report.repeats,
    )
    assert not breached.seam_ceiling_pass and not breached.passed
    # Non-identical repeats alone fail the gate.
    split = replace(report.repeats, hashes=("a" * 64, "b" * 64))
    assert not lf.assess_longform(
        master_pcm=pcm,
        sr=SR,
        report=levelled.report,
        rows=rows,
        sliding=sliding,
        repeats=split,
    ).passed


def test_cli_fixture_mode_writes_local_files(tmp_path: Path) -> None:
    out = tmp_path / "longform"
    code = lf.main(
        [
            "--fixture",
            str(out),
            "--tracks",
            "3",
            "--loop-repeats",
            "2",
            "--window-s",
            "4",
            "--hop-s",
            "2",
        ]
    )
    master_wav, loop_wav, joins_csv = out / "master.wav", out / "loop.wav", out / "joins.csv"
    assert master_wav.exists() and loop_wav.exists() and joins_csv.exists()
    back, sr = vs.read_wav_mono16(master_wav)
    assert sr == SR and back.size == 24 * SR  # 3 tracks x 8 s
    loop_back, _sr = vs.read_wav_mono16(loop_wav)
    assert loop_back.size == 8 * SR  # one 2-repeat loop schedule
    parsed = list(csv.reader(joins_csv.read_text(encoding="utf-8").splitlines()))
    assert parsed[0] == ["at_sample", "from_key", "to_key"] and len(parsed) == 4
    print(f"cli fixture exit={code} master_samples={back.size} loop_samples={loop_back.size}")
    # Issue #59 Verify reuse: the #57 tool scores the written master.
    out_csv = tmp_path / "seam.csv"
    seam_code = vs.main([str(master_wav), "--joins", str(joins_csv), "--csv", str(out_csv)])
    seam_rows = list(csv.DictReader(out_csv.read_text(encoding="utf-8").splitlines()))
    assert len(seam_rows) == 3  # 2 joins + wrap
    print(f"validate_seam reuse exit={seam_code} rows={len(seam_rows)}")


# --- #158 long-form hook calibration (gen_longform / bench oracle) ---


def _load_tool_158(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen158 = _load_tool_158("musso_gen_longform_tool", ROOT / "tools" / "spikes" / "gen_longform.py")
bench158 = _load_tool_158("musso_bench_ref_tool_158", ROOT / "tools" / "spikes" / "bench_ref.py")
runner158 = _load_tool_158(
    "musso_bench_longform_tool", ROOT / "tools" / "spikes" / "bench_longform.py"
)


def test_longform_specs_geometry_and_hook_range() -> None:
    assert len(gen158.SPECS_L) == 10
    seeds = {spec.seed for spec in gen158.SPECS_L}
    assert seeds.isdisjoint(range(1101, 1111))
    assert seeds.isdisjoint(range(2101, 2149))
    for spec in gen158.SPECS_L:
        beats = gen158.beat_times(spec)
        hook_s = (
            beats[(gen158.HOOK_START_BAR + gen158.HOOK_BARS) * 4] - beats[gen158.HOOK_START_BAR * 4]
        )
        assert beats[-1] >= 32.0, spec.fid
        assert 8.0 <= hook_s <= 32.0, spec.fid


def test_longform_hook_repeat_is_exact_copy() -> None:
    for spec in (gen158.SPECS_L[0], gen158.SPECS_L[4]):
        bars = gen158.melody_bars(spec)
        assert len(bars) == gen158.LONG_BARS
        assert (
            bars[gen158.HOOK_REPEAT_BAR : gen158.HOOK_REPEAT_BAR + gen158.HOOK_BARS]
            == bars[gen158.HOOK_START_BAR : gen158.HOOK_START_BAR + gen158.HOOK_BARS]
        )


def test_longform_render_deterministic_and_gt_shape() -> None:
    spec = gen158.SPECS_L[4]  # fastest bpm: shortest render
    audio_a, beats, notes = gen158.render(spec)
    audio_b, _, _ = gen158.render(spec)
    assert np.array_equal(audio_a, audio_b)
    gt = gen158.ground_truth(spec, beats, notes)
    assert gt["bars"] == gen158.LONG_BARS
    assert gt["duration_s"] >= 32.0
    hook_start, hook_end = gt["hook_interval_s"]
    assert 8.0 <= hook_end - hook_start <= 32.0
    assert gt["notes"] == notes


def test_bench_row_carries_candidate_oracle_fields() -> None:
    spec = gen158.SPECS_L[4]
    audio, beats, notes = gen158.render(spec)
    gt = gen158.ground_truth(spec, beats, notes)
    row = bench158.benchmark_pcm(gt, audio, gen158.SAMPLE_RATE, with_transcription=False)
    assert row.bar_gt_s == pytest.approx(row.duration_s / gen158.LONG_BARS)
    assert row.candidate_count >= 0
    if row.candidate_count == 0:
        assert row.hook_oracle_iou is None
    else:
        assert row.hook_oracle_iou is not None
        assert row.hook_oracle_iou >= row.hook_iou
    assert "candidate_count" in bench158.CSV_FIELDS
    assert "hook_oracle_iou" in bench158.CSV_FIELDS
    lines = runner158.oracle_lines((row,))
    assert lines[-1].startswith(("top-3 oracle >=0.5: 0/1", "top-3 oracle >=0.5: 1/1"))
