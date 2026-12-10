"""V2b held-out secondary set (issue #55): stratified inventory, seed
disjointness, cell arithmetic, and single-fixture integrations.

Generated audio only (in-memory renders; the generator tool writes to
the bench cache, never the repo). The full 48-fixture run with Basic
Pitch is the manual/PR-evidence path (``tools/spikes/bench_heldout.py``),
never default pytest time. Gates are the #54 gates unchanged, scaled
by ``ceil(0.8n)`` / ``ceil(0.7n)`` (at n=48: 39 / 34).
"""

import importlib.util
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from _pytest.monkeypatch import MonkeyPatch

ROOT = Path(__file__).resolve().parent.parent
SR = 22050


def _load(name: str, path: Path) -> Any:
    """Load a tools script as a module (precedent: test_bench_ref)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _load("musso_bench_ref_tool_h", ROOT / "tools" / "spikes" / "bench_ref.py")
gen = _load("musso_gen_fixtures_tool_h", ROOT / "tools" / "spikes" / "gen_fixtures.py")
held = _load("musso_gen_heldout_tool", ROOT / "tools" / "spikes" / "gen_heldout.py")
heldbench = _load("musso_bench_heldout_tool", ROOT / "tools" / "spikes" / "bench_heldout.py")


def _spec(fid: str) -> Any:
    matches = [spec for spec in held.SPECS if spec.fid == fid]
    assert len(matches) == 1
    return matches[0]


def _gt_for(spec: Any) -> dict[str, Any]:
    """Ground-truth dict for one held-out spec, via the generator builder."""
    _audio, beats, notes = held.render(spec)
    return held.ground_truth(spec, beats, notes)


def _row(**overrides: Any) -> Any:
    """A passing FixtureRow with per-test overrides (test_bench_ref pattern)."""
    fields: dict[str, Any] = {
        "fid": "h01",
        "style": "vocal-like",
        "wave": "harmonic",
        "duration_s": 20.0,
        "bpm_gt": 78.0,
        "bpm_flux": 78.0,
        "bpm_refined": 78.0,
        "bpm_err_pct": 0.0,
        "bpm_pass": True,
        "bar_gt_s": 3.1,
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


def _pair(fid: str, bpm: float, mode: str, texture: str, style: str, **row_over: Any) -> Any:
    gt: dict[str, Any] = {
        "id": fid,
        "bpm": bpm,
        "mode": mode,
        "texture": texture,
        "style": style,
    }
    return heldbench.HeldoutPair(gt=gt, row=_row(fid=fid, style=style, bpm_gt=bpm, **row_over))


# --- inventory, stratification, seed disjointness ------------------------------


def test_heldout_inventory_stratified_seeds_disjoint() -> None:
    specs = held.SPECS
    assert len(specs) == 48 and len(specs) >= 30
    assert held.EXPECTED_COUNT == 48
    assert [spec.fid for spec in specs] == [f"h{index:02d}" for index in range(1, 49)]

    # Deterministic seeds, disjoint from the primary P0.2 set (1101-1110).
    heldout_seeds = [spec.seed for spec in specs]
    primary_seeds = [spec.seed for spec in gen.SPECS]
    assert primary_seeds == list(range(1101, 1111))
    assert heldout_seeds == list(range(2101, 2149))
    assert set(heldout_seeds).isdisjoint(primary_seeds)
    assert len(set(heldout_seeds)) == len(heldout_seeds)

    # Full factorial: 3 tempo bands x 2 modes x 2 textures x 2 styles, n=2 each.
    cells = Counter(held.cell_of(spec) for spec in specs)
    assert len(cells) == 24
    assert dict(cells) == {cell: 2 for cell in held.all_cells()}
    bands = Counter(held.tempo_band(spec.bpm) for spec in specs)
    assert dict(bands) == {"slow": 16, "mid": 16, "fast": 16}
    for dimension, values in (
        ("mode", held.MODES),
        ("texture", held.TEXTURES),
        ("style", held.STYLES),
    ):
        counts = Counter(getattr(spec, dimension) for spec in specs)
        assert dict(counts) == {value: 24 for value in values}
    assert {spec.drift for spec in specs} == {False}

    # Tempo-band boundaries and the per-band bpm values (pre-registered).
    assert held.tempo_band(99) == "slow" and held.tempo_band(100) == "mid"
    assert held.tempo_band(124) == "mid" and held.tempo_band(125) == "fast"
    for band, bpms in (("slow", {78.0, 88.0}), ("mid", {106.0, 118.0}), ("fast", {132.0, 144.0})):
        assert {spec.bpm for spec in specs if held.tempo_band(spec.bpm) == band} == bpms


def test_primary_specs_stay_standard_texture() -> None:
    # The held-out texture dimension must not perturb the P0.2 set.
    assert gen.TEXTURE_SKIP == {"sparse": 0.55, "standard": 0.25, "dense": 0.05}
    assert {spec.texture for spec in gen.SPECS} == {"standard"}


def test_texture_controls_melody_density_deterministically() -> None:
    base = _spec("h01")
    sparse = replace(base, texture="sparse")
    dense = replace(base, texture="dense")
    _a, _b, sparse_notes = held.render(sparse)
    _a2, _b2, dense_notes = held.render(dense)
    _a3, _b3, sparse_again = held.render(sparse)
    assert sparse_notes == sparse_again  # same spec -> identical notes
    assert len(dense_notes) > len(sparse_notes)
    # 24 bass notes are texture-independent; the gap is melody density.
    assert len(dense_notes) - len(sparse_notes) >= 8


def test_cell_of_gt_rejects_non_heldout_ground_truth() -> None:
    gt = {"id": "f01", "bpm": 94, "mode": "major", "style": "vocal-like"}
    with pytest.raises(ValueError, match="texture"):
        heldbench.cell_of_gt(gt)


# --- gate arithmetic at held-out scale ------------------------------------------


def test_scaled_needs_at_n48() -> None:
    # #54 gates unchanged; only the denominator scales (ceil(0.8n)/ceil(0.7n)).
    assert bench.HOOK_FRACTION == 0.8 and bench.NOTE_F1_FRACTION == 0.7
    assert bench.scaled_needed(48, bench.HOOK_FRACTION) == 39
    assert bench.scaled_needed(48, bench.NOTE_F1_FRACTION) == 34
    rows = [_row(fid=f"h{index:02d}") for index in range(1, 49)]
    summary = bench.assess_rows(rows)
    assert (summary.n, summary.hook_needed, summary.note_f1_needed) == (48, 39, 34)
    assert (summary.bpm_needed, summary.bar_needed) == (39, 39) and summary.passed


def test_cell_and_stratum_summaries() -> None:
    pairs = (
        _pair("h01", 78.0, "major", "sparse", "vocal-like"),
        _pair("h02", 88.0, "major", "sparse", "vocal-like", hook_pass=False, hook_iou=0.25),
        _pair("h47", 132.0, "minor", "dense", "instrumental", bpm_pass=False, bpm_err_pct=9.0),
        _pair("h48", 144.0, "minor", "dense", "instrumental", note_f1_bp=0.4, note_f1_pass=False),
    )
    cells = heldbench.cell_summaries(pairs)
    sparse_cell = ("slow", "major", "sparse", "vocal-like")
    dense_cell = ("fast", "minor", "dense", "instrumental")
    assert cells[sparse_cell].n == 2 and cells[sparse_cell].hook_count == 1
    assert cells[dense_cell].bpm_count == 1 and cells[dense_cell].note_f1_count == 1
    sparse = heldbench.stratum_summaries(pairs, "texture")["sparse"]
    assert sparse.n == 2 and sparse.hook_count == 1
    instrumental = heldbench.stratum_summaries(pairs, "style")["instrumental"]
    assert instrumental.n == 2 and instrumental.note_f1_count == 1
    with pytest.raises(ValueError, match="dimension:"):
        heldbench.stratum_summaries(pairs, "genre")


def test_csv_and_markdown_include_cells_and_stem_na() -> None:
    pairs = (
        _pair("h01", 78.0, "major", "sparse", "vocal-like", hook_pass=False, hook_iou=0.25),
        _pair("h47", 132.0, "minor", "dense", "instrumental"),
    )
    summary = bench.assess_rows([pair.row for pair in pairs])
    markdown = heldbench.render_markdown(pairs, summary, heldbench.cell_summaries(pairs))
    assert "| h01 | slow/major/sparse/vocal-like |" in markdown
    assert "Cells covered: 2/24" in markdown
    assert "texture=sparse (n=1)" in markdown
    # BP-on-stem A/B is N/A until a separation source is adopted.
    assert heldbench.STEM_AB_NA_REASON in markdown
    assert "no separation/stem source adopted" in markdown

    csv_text = heldbench.render_csv(pairs)
    header, *body = csv_text.splitlines()
    assert header.startswith("tempo_band,mode,texture,style,fid,")
    assert len(body) == 2 and body[0].startswith("slow,major,sparse,vocal-like,h01,")


# --- generator / runner entry points (tmp only) ----------------------------------


def test_gen_heldout_main_writes_subset(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(held, "SPECS", held.SPECS[:2])
    assert held.main(["--dir", str(tmp_path)]) == 0
    for spec in held.SPECS:
        assert (tmp_path / f"{spec.fid}.wav").is_file()
        gt = json.loads((tmp_path / f"{spec.fid}.json").read_text(encoding="utf-8"))
        assert gt["id"] == spec.fid and gt["seed"] == spec.seed
        assert gt["texture"] == spec.texture
        assert gt["tempo_band"] == held.tempo_band(spec.bpm)
        assert gt["notes"]


def test_bench_heldout_main_errors(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    assert heldbench.main(["--dir", str(tmp_path / "nope")]) == 2
    # A subset dir is a usage error (expected 48), caught before any run.
    monkeypatch.setattr(held, "SPECS", held.SPECS[:2])
    assert held.main(["--dir", str(tmp_path)]) == 0
    assert heldbench.main(["--dir", str(tmp_path)]) == 2


# --- single-fixture pipeline integrations (CI-sane scale) ------------------------


def test_analysis_only_heldout_fixture_hook_policy_pinned() -> None:
    spec = _spec("h01")  # slow/major/sparse/vocal-like, 78 bpm, <32 s
    gt = _gt_for(spec)
    audio, _beats, _notes = held.render(spec)
    row = bench.benchmark_pcm(gt, audio.astype("float32"), SR, with_transcription=False)
    print(
        f"h01 analysis-only: hook={row.hook_iou:.3f} search={row.hook_search_iou} "
        f"bpm_flux={row.bpm_flux:.1f} tonic={row.tonic_gt}->{row.tonic_est}"
    )
    # Same C-11 whole-file policy as #54: chosen = whole track -> IoU ~0.25.
    assert row.hook_iou == pytest.approx(0.25, abs=0.02)
    assert not row.hook_pass and row.hook_search_iou is None
    assert row.cues == ("segment",)
    assert row.note_f1_bp is None and row.note_f1_pass is None
    assert row.bpm_flux == pytest.approx(78.0, rel=0.02)


@pytest.mark.gate
def test_bp_heldout_fixture_note_f1_gate() -> None:
    spec = _spec("h47")  # fast/minor/dense/instrumental, 132 bpm
    gt = _gt_for(spec)
    audio, _beats, _notes = held.render(spec)
    row = bench.benchmark_pcm(gt, audio.astype("float32"), SR, with_transcription=True)
    print(
        f"h47 BP: note_f1={row.note_f1_bp} bpm_refined={row.bpm_refined:.1f} "
        f"err={row.bpm_err_pct:.2f}% tonic={row.tonic_gt}->{row.tonic_est}"
    )
    # Verbatim note-F1 gate at n=1 scale (full-set evidence: PR #55 run,
    # BP F1 >= 0.5 on all 48 held-out fixtures through decode_once).
    assert row.note_f1_bp is not None and row.note_f1_bp >= bench.NOTE_F1_MIN
    assert row.note_f1_pass
    assert row.bpm_pass and row.bar_pass
