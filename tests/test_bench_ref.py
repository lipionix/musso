"""V2 (#54) benchmark tool (tools/spikes/bench_ref.py): gate arithmetic,
cue classification, rendering, and single-fixture pipeline integrations.

The full 10-fixture run (BP + RMVPE models, ~30 s) is the manual /
PR-evidence path, never default pytest time. Pinned #54 findings
from that run (PR #54 evidence): note-F1 10/10 PASS, BPM/bar 9/10
PASS (only drift fixture f10 misses), hook 0/10 FAIL routed to
V2c (#56) — production C-11 whole-file policy gives IoU ~0.25 on
every <32 s fixture and the A2 search diagnostic finds no
candidates (hook repeat 3.4-5.8 s < 8 s min run). Tonic exact
4/10 is report-only (no gate). No thresholds are redefined here.
"""

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SR = 22050


def _load(name: str, path: Path) -> Any:
    """Load a tools script as a module (precedent: test_validate_seam)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _load("musso_bench_ref_tool", ROOT / "tools" / "spikes" / "bench_ref.py")
gen = _load("musso_gen_fixtures_tool", ROOT / "tools" / "spikes" / "gen_fixtures.py")


def _row(**overrides: Any) -> Any:
    """A passing FixtureRow with per-test overrides."""
    fields: dict[str, Any] = {
        "fid": "f01",
        "style": "vocal-like",
        "wave": "harmonic",
        "duration_s": 20.0,
        "bpm_gt": 100.0,
        "bpm_flux": 100.0,
        "bpm_refined": 100.0,
        "bpm_err_pct": 0.0,
        "bpm_pass": True,
        "bar_gt_s": 2.4,
        "bar_err_pct": 0.0,
        "bar_pass": True,
        "tonic_gt": "C:major",
        "tonic_est": "C:major",
        "tonic_match": True,
        "hook_iou": 0.9,
        "hook_search_iou": 0.9,
        "hook_pass": True,
        "note_f1_bp": 0.9,
        "note_f1_pass": True,
    }
    fields.update(overrides)
    return bench.FixtureRow(**fields)


def _gt_for(spec: Any) -> dict[str, Any]:
    """Ground-truth dict for one spec, shaped like gen_fixtures JSON."""
    _audio, beats, notes = gen.render(spec)
    gt: dict[str, Any] = {
        "id": spec.fid,
        "bpm": spec.bpm,
        "tonic": spec.tonic,
        "mode": spec.mode,
        "style": spec.style,
        "wave": spec.wave_kind,
        "seed": spec.seed,
        "tempo_drift": spec.drift,
        "duration_s": round(beats[-1], 6),
        "hook_interval_s": [round(beats[16], 6), round(beats[24], 6)],
        "notes": notes,
    }
    return gt


# --- pinned gates + scaling ---------------------------------------------------


def test_gates_pinned_to_issue_values() -> None:
    assert bench.GATES == [
        ("hook-hit IoU>=0.5", 8),
        ("note-F1>=0.5", 7),
        ("bpm within 2% (octave=fail)", 8),
        ("bar-length within 2%", 8),
    ]
    assert bench.EXPECTED_COUNT == 10
    assert bench.HOOK_IOU_MIN == 0.5 and bench.NOTE_F1_MIN == 0.5
    assert bench.BPM_TOL_PCT == 2.0 and bench.BAR_TOL_PCT == 2.0
    # DESIGN scaled denominators: ceil(0.8n) / ceil(0.7n); n=10 = issue text.
    assert bench.scaled_needed(10, bench.HOOK_FRACTION) == 8
    assert bench.scaled_needed(10, bench.NOTE_F1_FRACTION) == 7
    assert bench.scaled_needed(3, bench.HOOK_FRACTION) == 3
    assert bench.scaled_needed(4, bench.NOTE_F1_FRACTION) == 3
    with pytest.raises(ValueError, match="n:"):
        bench.scaled_needed(0, bench.HOOK_FRACTION)


def test_iou() -> None:
    assert bench.iou((0.0, 10.0), (0.0, 10.0)) == pytest.approx(1.0)
    assert bench.iou((0.0, 10.0), (10.0, 20.0)) == 0.0
    assert bench.iou((0.0, 8.0), (4.0, 8.0)) == pytest.approx(0.5)
    assert bench.iou((2.0, 2.0), (2.0, 2.0)) == 0.0


# --- gate counting + cue classification ---------------------------------------


def test_assess_rows_counts_and_scaling() -> None:
    rows = [_row(fid=f"f{i:02d}") for i in range(1, 11)]
    rows[0] = _row(fid="f01", hook_pass=False, hook_iou=0.25)
    rows[1] = _row(fid="f02", bpm_pass=False, bar_pass=False, bpm_err_pct=3.0, bar_err_pct=3.0)
    rows[2] = _row(fid="f03", note_f1_bp=0.4, note_f1_pass=False, style="instrumental")
    summary = bench.assess_rows(rows)
    assert (summary.hook_count, summary.hook_needed) == (9, 8)
    assert (summary.note_f1_count, summary.note_f1_needed) == (9, 7)
    assert (summary.bpm_count, summary.bpm_needed) == (9, 8)
    assert (summary.bar_count, summary.bar_needed) == (9, 8)
    assert summary.passed
    # Skipped transcription (None) counts as not passing, never a pass.
    skipped = bench.assess_rows([_row(note_f1_bp=None, note_f1_pass=None)])
    assert skipped.note_f1_count == 0 and not skipped.passed
    with pytest.raises(ValueError, match="rows:"):
        bench.assess_rows([])


def test_failure_cues_name_the_failing_cue() -> None:
    assert _row().cues == ()
    assert _row(hook_pass=False).cues == ("segment",)
    assert _row(bpm_pass=False).cues == ("tempo",)
    assert _row(bar_pass=False).cues == ("tempo",)
    assert _row(note_f1_pass=False).cues == ("vocal",)
    assert _row(style="instrumental", note_f1_pass=False).cues == ("instrumental",)
    assert _row(note_f1_bp=None, note_f1_pass=None).cues == ()
    assert _row(hook_pass=False, bpm_pass=False, note_f1_pass=False).cues == (
        "segment",
        "tempo",
        "vocal",
    )


# --- rendering ------------------------------------------------------------------


def test_csv_and_markdown_rendering() -> None:
    rows = (
        _row(fid="f01"),
        _row(
            fid="f02",
            style="instrumental",
            hook_pass=False,
            hook_iou=0.25,
            hook_search_iou=None,
            tonic_match=False,
            tonic_est="A:minor",
        ),
    )
    parsed = list(csv.DictReader(bench.render_csv(rows).splitlines()))
    assert [r["fid"] for r in parsed] == ["f01", "f02"]
    assert parsed[0]["hook_pass"] == "true" and parsed[0]["failure_cues"] == "-"
    assert parsed[1]["hook_search_iou"] == "" and parsed[1]["failure_cues"] == "segment"
    assert parsed[1]["tonic_match"] == "false"
    summary = bench.assess_rows(rows)
    markdown = bench.render_markdown(rows, summary)
    assert "| f01 |" in markdown and "n/a" in markdown  # empty search IoU
    assert "hook 1/2 (need >=2) FAIL" in markdown
    assert "Tonic exact (report-only): 1/2" in markdown
    assert "benchmark passed=False" in bench.summarize(rows, summary)


def test_load_fixtures_rejects_incomplete_ground_truth(tmp_path: Path) -> None:
    (tmp_path / "f01.json").write_text(json.dumps({"id": "f01"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        bench.load_fixtures(tmp_path)


def test_main_missing_dir_is_usage_error(tmp_path: Path) -> None:
    assert bench.main(["--dir", str(tmp_path / "nope")]) == 2


# --- single-fixture pipeline integrations (CI-sane scale) ------------------------


def test_analysis_only_fixture_hook_policy_pinned() -> None:
    spec = gen.SPECS[0]  # f01: vocal-like harmonic, 94 bpm, <32 s
    gt = _gt_for(spec)
    audio, _beats, _notes = gen.render(spec)
    row = bench.benchmark_pcm(gt, audio.astype("float32"), SR, with_transcription=False)
    print(
        f"f01 analysis-only: hook={row.hook_iou:.3f} search={row.hook_search_iou} "
        f"bpm_flux={row.bpm_flux:.1f} tonic={row.tonic_gt}->{row.tonic_est}"
    )
    # C-11 whole-file policy on a <32 s fixture: chosen = whole track,
    # so IoU vs the 2-bar hook is ~2/8 bars — the pinned #54 hook miss.
    assert row.hook_iou == pytest.approx(0.25, abs=0.02)
    assert not row.hook_pass
    # A2 search diagnostic (whole-file branch bypassed): hook repeat
    # (5.1 s) is under the 8 s min run, so no candidate survives.
    assert row.hook_search_iou is None
    assert "segment" in row.cues
    assert row.note_f1_bp is None and row.note_f1_pass is None
    assert row.bpm_flux == pytest.approx(94.0, rel=0.02)


@pytest.mark.gate
def test_bp_transcription_fixture_note_f1_gate() -> None:
    spec = gen.SPECS[3]  # f04: vocal-like harmonic, 126 bpm
    gt = _gt_for(spec)
    audio, _beats, _notes = gen.render(spec)
    row = bench.benchmark_pcm(gt, audio.astype("float32"), SR, with_transcription=True)
    print(
        f"f04 BP: note_f1={row.note_f1_bp} bpm_refined={row.bpm_refined:.1f} "
        f"err={row.bpm_err_pct:.2f}% tonic={row.tonic_gt}->{row.tonic_est}"
    )
    # Verbatim note-F1 gate at n=1 scale (full-set evidence: PR #54 run,
    # BP F1 0.754-0.881 on all 10 fixtures through decode_once).
    assert row.note_f1_bp is not None and row.note_f1_bp >= bench.NOTE_F1_MIN
    assert row.note_f1_pass
    assert row.bpm_pass and row.bar_pass
