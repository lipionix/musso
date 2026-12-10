"""V2c (#56) spike tool (tools/spikes/v2c_spikes.py): pure decision logic
(pick tie-breaks, beat_this trigger, SongFormer license gate, gate
counting) plus single-fixture integrations at CI-sane scale.

The full 10-fixture BP run is the manual / PR-evidence path (~6 s),
never default pytest time. Pinned #56 findings from that run (PR #56
evidence, via tmp WAVs + decode_once, the #54 path): production
candidates = 1 whole-file candidate per fixture (IoU 0.250, f10
0.254), search diagnostic = 0 candidates on 10/10, so the salience
pick and the oracle both stay at the baseline 0/10 hook gate; bar
gate 9/10 (f10 only), so the beat_this trigger (>2/10 wrong) is not
met; SongFormer rejected license-first (checkpoint weights unstated,
MuQ weights CC-BY-NC-4.0). No thresholds are redefined here.
"""

import csv
import importlib.util
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SR = 22050


def _load(name: str, path: Path) -> Any:
    """Load a tools script as a module (precedent: test_bench_ref)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v2c = _load("musso_v2c_spikes_tool", ROOT / "tools" / "spikes" / "v2c_spikes.py")
gen = _load("musso_gen_fixtures_tool_v2c", ROOT / "tools" / "spikes" / "gen_fixtures.py")
from musso.analysis import SegmentCandidate  # noqa: E402


def _cand(start: float, end: float, score: float = 1.0) -> Any:
    return SegmentCandidate(
        start_s=start,
        end_s=end,
        edge=False,
        score=score,
        centroid_hz=1000.0,
        start_frame=int(start * 2),
        end_frame=int(end * 2),
    )


def _scored(start: float, end: float, salience: float | None, iou_value: float = 0.0) -> Any:
    return v2c.CandidateScore(_cand(start, end), salience, iou_value)


def _eval(**overrides: Any) -> Any:
    fields: dict[str, Any] = {
        "fid": "f01",
        "n_prod": 1,
        "baseline_iou": 0.25,
        "prod_pick_iou": 0.25,
        "prod_oracle_iou": 0.25,
        "n_search": 0,
        "search_pick_iou": None,
        "search_oracle_iou": None,
        "relaxed_runs": 0,
        "relaxed_best_iou": None,
        "bpm_est": 100.0,
        "bpm_err_pct": 0.0,
        "bar_err_pct": 0.0,
        "bar_pass": True,
    }
    fields.update(overrides)
    return v2c.FixtureEval(**fields)


# --- salience pick ------------------------------------------------------------


def test_pick_by_salience_max_and_tiebreaks() -> None:
    scored = [_scored(8.0, 16.0, 0.4), _scored(0.0, 8.0, 0.7), _scored(16.0, 24.0, 0.7)]
    picked = v2c.pick_by_salience(scored)
    assert picked is not None and picked.candidate.start_s == 0.0  # tie -> earlier start
    later_wins = v2c.pick_by_salience([_scored(0.0, 8.0, 0.1), _scored(16.0, 24.0, 0.9)])
    assert later_wins is not None and later_wins.candidate.start_s == 16.0


def test_pick_by_salience_fallbacks() -> None:
    assert v2c.pick_by_salience([]) is None
    scored = [_scored(0.0, 8.0, None), _scored(8.0, 16.0, None)]
    picked = v2c.pick_by_salience(scored)  # all None -> input rank order stands
    assert picked is not None and picked.candidate.start_s == 0.0
    mixed = v2c.pick_by_salience([_scored(0.0, 8.0, None), _scored(8.0, 16.0, 0.0)])
    assert mixed is not None and mixed.candidate.start_s == 8.0  # None never beats scored 0.0


# --- beat_this trigger + gate counting ---------------------------------------


def test_beat_this_trigger_boundary() -> None:
    assert v2c.BEAT_THIS_TRIGGER_WRONG == 2
    assert not v2c.beat_this_triggered(0)
    assert not v2c.beat_this_triggered(1)  # #56 recorded run: 1/10 wrong (f10)
    assert not v2c.beat_this_triggered(2)  # trigger is strictly >2
    assert v2c.beat_this_triggered(3)


def test_assess_evals_counts_policies() -> None:
    evals = [_eval(fid=f"f{i:02d}") for i in range(1, 11)]
    evals[0] = _eval(fid="f01", baseline_iou=0.9, prod_pick_iou=0.9, prod_oracle_iou=0.9)
    evals[1] = _eval(
        fid="f02",
        n_search=2,
        search_pick_iou=0.8,
        search_oracle_iou=0.8,
        bar_pass=False,
        bar_err_pct=3.0,
    )
    summary = v2c.assess_evals(evals)
    assert (summary.baseline_pass, summary.prod_pick_pass, summary.prod_oracle_pass) == (1, 1, 1)
    assert (summary.search_pick_pass, summary.search_candidate_fixtures) == (1, 1)
    assert summary.hook_needed == 8 and summary.bar_pass_count == 9 and summary.bar_wrong == 1
    assert not v2c.beat_this_triggered(summary.bar_wrong)
    with pytest.raises(ValueError, match="evals:"):
        v2c.assess_evals([])


def test_csv_and_markdown_rendering() -> None:
    evals = (_eval(), _eval(fid="f02", prod_pick_salience=0.35, bar_pass=False, bar_err_pct=2.9))
    rows = list(csv.DictReader(v2c.render_csv(evals).splitlines()))
    assert [r["fid"] for r in rows] == ["f01", "f02"]
    assert rows[0]["search_pick_iou"] == "" and rows[1]["prod_pick_salience"] == "0.35"
    assert rows[1]["bar_pass"] == "false"
    markdown = v2c.render_markdown(evals, v2c.assess_evals(evals))
    assert "REJECT as a hook-gate fix" in markdown
    assert "NOT TRIGGERED" in markdown
    assert "REJECT (license-first)" in markdown
    assert "NOT STATED" in markdown


def test_flux_only_run_withholds_trigger_decision() -> None:
    evals = tuple(_eval(fid=f"f{i:02d}", bar_pass=False) for i in range(1, 11))
    markdown = v2c.render_markdown(evals, v2c.assess_evals(evals), refined_bar=False)
    assert "NOT EVALUABLE" in markdown
    assert "TRIGGERED — beat_this trial required" not in markdown


# --- SongFormer license gate ---------------------------------------------------


def _comp(license_id: str | None, name: str = "x") -> Any:
    return v2c.LicenseComponent(
        component=name, license_id=license_id, source="test source", weights=True
    )


def test_songformer_decision_gates() -> None:
    assert v2c.songformer_decision([_comp("MIT")]).startswith("LICENSE OK")
    assert v2c.songformer_decision([_comp(None)]).startswith("REJECT (license-first)")
    assert v2c.songformer_decision([_comp("CC-BY-NC-4.0")]).startswith("REJECT (license-first)")
    # Recorded #56 evidence rejects on the first failing component.
    decision = v2c.songformer_decision(v2c.SONGFORMER_EVIDENCE)
    assert decision.startswith("REJECT (license-first)")
    assert "SongFormer checkpoint weights" in decision
    assert any(c.license_id is None for c in v2c.SONGFORMER_EVIDENCE)
    assert any(c.license_id == "CC-BY-NC-4.0" for c in v2c.SONGFORMER_EVIDENCE)


# --- single-fixture integrations (CI-sane scale) -------------------------------


def _hook_for(spec: Any, beats: Any) -> tuple[float, float]:
    return (round(beats[16], 6), round(beats[24], 6))


def test_analysis_only_fixture_salience_fallback_pinned() -> None:
    spec = gen.SPECS[0]  # f01: vocal-like harmonic, 94 bpm, <32 s
    audio, beats, _notes = gen.render(spec)
    ev = v2c.evaluate_fixture(
        spec.fid,
        _hook_for(spec, beats),
        audio.astype("float32"),
        SR,
        bpm_gt=float(spec.bpm),
        with_transcription=False,
    )
    print(
        f"f01 analysis-only: prod_n={ev.n_prod} baseline={ev.baseline_iou:.3f} "
        f"pick={ev.prod_pick_iou:.3f} search_n={ev.n_search} salience={ev.prod_pick_salience}"
    )
    # C-11 whole-file policy: one production candidate, pick == baseline,
    # search diagnostic empty — the pinned #56 oracle bound at n=1.
    assert ev.n_prod == 1 and ev.n_search == 0
    assert ev.baseline_iou == pytest.approx(0.25, abs=0.02)
    assert ev.prod_pick_iou == pytest.approx(ev.baseline_iou)
    assert ev.prod_oracle_iou == pytest.approx(ev.baseline_iou)
    assert ev.search_pick_iou is None and ev.prod_pick_salience is None


@pytest.mark.gate
def test_bp_transcription_fixture_salience_pick_gate() -> None:
    spec = gen.SPECS[4]  # f05: instrumental pulse, 140 bpm
    audio, beats, _notes = gen.render(spec)
    ev = v2c.evaluate_fixture(
        spec.fid,
        _hook_for(spec, beats),
        audio.astype("float32"),
        SR,
        bpm_gt=float(spec.bpm),
        with_transcription=True,
    )
    print(
        f"f05 BP: salience={ev.prod_pick_salience} pick_iou={ev.prod_pick_iou:.3f} "
        f"search_n={ev.n_search} bar_pass={ev.bar_pass}"
    )
    # Verbatim mechanism at n=1: BP ran, T2.6 salience is a real score in
    # (0, 1], and the pick is still the whole-file candidate (IoU ~0.25)
    # because the production set has exactly one member.
    assert ev.prod_pick_salience is not None and 0.0 < ev.prod_pick_salience <= 1.0
    assert ev.n_prod == 1 and ev.n_search == 0
    assert ev.prod_pick_iou == pytest.approx(0.25, abs=0.02)
    assert ev.bar_pass
