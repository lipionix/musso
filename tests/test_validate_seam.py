"""V3 (#57): seam + boundary validation tool (tools/validate_seam.py).

Acceptance (issue #57): on synthetic collection renders, per-join CSV
with S7 metrics (a)+(b) at every join/wrap vs internal 99th pct +
frozen ceilings, hiss-band (3-8 kHz) RMS last2s-vs-first2s ≤±1.0 dB,
loudness steps per C3 definitions, key-distance classes separated;
neighbour-key seam fail rate >2× same-key → revert task (trigger
predicate asserted here on fabricated rows). Boundary steps are
reported against both readings: C3 ≤3 LU (gate) and C-05 ≤1.0 LU
(informational; DESIGN assigns reconciliation to V2/V6).

Known V3 findings (pinned below, reported in PR #57 evidence): on
the realistic fixture the hiss-band gate fails at every join
(+2.2…+4.1 dB, after-side louder) because production gates lead
onsets ≥2 s before a join, so the last-2s band lacks lead energy the
first-2s band has — the metric conflates the gate asymmetry with a
hiss discontinuity (the equal-gain pad+hiss-only positive control
passes, isolating the cause). Seam metric (a)'s internal-p99 clause
also fails at some joins (absolute 1.0 FS ceiling passes by ~9x): the
wrap window's max |2nd diff| sits at/above the internal 99th pct even
where the join is same-key. No production behaviour changes here.
"""

import csv
import importlib.util
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from musso.constants import SAMPLE_RATE
from musso.loudness import integrated_lufs
from musso.plan import CollectionPlan
from musso.schedule import Gains, Key
from musso.synth import (
    LEVEL_BOUNDARY_MAX_LU,
    SEAM_MAX_SECOND_DIFF_FS,
    finalize,
    render_master,
    seam_metrics,
)

SR = SAMPLE_RATE
ROOT = Path(__file__).resolve().parent.parent


def _tool() -> Any:
    """Load tools/validate_seam.py (precedent: test_sr_ab loads fixtures)."""
    spec = importlib.util.spec_from_file_location(
        "musso_validate_seam_tool", ROOT / "tools" / "validate_seam.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vs = _tool()


@pytest.fixture(scope="module")
def levelled() -> Any:
    """6 tracks x 8 s (tool fixture recipe, seconds-scale): keys
    C C G G Emin Emin → same, neighbour, same, neighbour, same
    joins + other wrap (Emin→C is no Camelot neighbour)."""
    return vs.render_fixture_master(track_count=6, loop_repeats=2)


@pytest.fixture(scope="module")
def rows(levelled: Any) -> tuple[Any, ...]:
    pcm = levelled.master.pcm.astype(np.float64)
    return vs.validate_master(pcm, SR, vs.joins_from_levelled(levelled))


def test_every_join_and_wrap_scored(levelled: Any, rows: tuple[Any, ...]) -> None:
    master = levelled.master
    assert len(rows) == len(master.timeline) == 6
    assert [r.kind for r in rows] == ["join"] * 5 + ["wrap"]
    planned = levelled.plan.master_tracks
    for idx, (row, entry) in enumerate(zip(rows, master.timeline, strict=True)):
        assert row.join_index == idx
        assert row.at_sample == entry.end_sample
        assert row.at_seconds == pytest.approx(entry.end_sample / SR)
        assert row.from_key == entry.key
        assert row.to_key == planned[(idx + 1) % len(planned)].target_key
    assert [r.key_class for r in rows] == [
        "same-key",
        "neighbour-key",
        "same-key",
        "neighbour-key",
        "same-key",
        "other",
    ]
    assert [r.keydist for r in rows] == [0, 1, 0, 1, 0, 12]
    print(
        "classes: " + ", ".join(f"join{r.join_index}={r.key_class}(kd={r.keydist})" for r in rows)
    )


def test_boundary_steps_match_c3_report_and_gate(levelled: Any, rows: tuple[Any, ...]) -> None:
    report = levelled.report
    assert LEVEL_BOUNDARY_MAX_LU == 3.0 and vs.C05_BOUNDARY_MAX_LU == 1.0
    for row, step in zip(rows, report.boundary_steps, strict=True):
        print(
            f"join{row.join_index} boundary tool={row.boundary_step_lu:+.4f} "
            f"report={step.after_step_lu:+.4f} LU C3pass={row.boundary_c3_pass} "
            f"C05pass={row.boundary_c05_pass}"
        )
        # Tool recomputes from PCM; C3 report is the independent path.
        assert row.boundary_step_lu == pytest.approx(step.after_step_lu, abs=1e-6)
        assert row.boundary_c3_pass == (abs(step.after_step_lu) <= LEVEL_BOUNDARY_MAX_LU)
        assert row.boundary_c05_pass == (abs(step.after_step_lu) <= 1.0)
        assert row.boundary_c3_pass  # C3 gate passes at every join on this fixture
    # Independent recomputation of one wrap step straight off the PCM.
    pcm = levelled.master.pcm.astype(np.float64)
    wrap_step = integrated_lufs(pcm[: 3 * SR], SR) - integrated_lufs(pcm[-3 * SR :], SR)
    assert rows[-1].boundary_step_lu == pytest.approx(wrap_step, abs=1e-9)


def test_seam_metrics_recomputed_independently(levelled: Any, rows: tuple[Any, ...]) -> None:
    pcm = levelled.master.pcm.astype(np.float64)
    # Wrap row is seam_metrics on the master itself; one internal join
    # is seam_metrics on the PCM rotated at the join (render_master's
    # own join_seam accounting, recomputed here from the raw PCM).
    assert rows[-1].seam_a_wrap == pytest.approx(seam_metrics(pcm, SR).second_diff_wrap)
    at = int(rows[1].at_sample)
    rotated = np.concatenate((pcm[at:], pcm[:at]))
    m = seam_metrics(rotated, SR)
    assert rows[1].seam_a_wrap == pytest.approx(m.second_diff_wrap)
    assert rows[1].seam_b_wrap_dbfs == pytest.approx(m.band_rms_wrap_dbfs)
    for row in rows:
        print(
            f"join{row.join_index} seam(a)={row.seam_a_wrap:.6g}/{row.seam_a_internal_p99:.6g} "
            f"pass={row.seam_a_pass}; seam(b)={row.seam_b_wrap_dbfs:.2f}/"
            f"{row.seam_b_internal_p99_dbfs:.2f} dBFS pass={row.seam_b_pass}"
        )
        # Absolute frozen ceilings hold with wide margins on this fixture.
        assert row.seam_a_wrap <= SEAM_MAX_SECOND_DIFF_FS
        assert row.seam_b_pass
        assert row.seam_a_pass == (
            row.seam_a_wrap <= row.seam_a_internal_p99
            and row.seam_a_wrap <= SEAM_MAX_SECOND_DIFF_FS
        )


def test_hiss_band_conflation_pinned_and_positive_control(levelled: Any, rows: Any) -> None:
    # V3 finding: with lead present (gated before joins by design) the
    # after-window band is systematically hotter; every join breaches
    # the ±1.0 dB hiss gate on the realistic fixture.
    for row in rows:
        print(
            f"join{row.join_index} hiss before={row.hiss_band_before_dbfs:.2f} "
            f"after={row.hiss_band_after_dbfs:.2f} delta={row.hiss_delta_db:+.2f} dB"
        )
        assert row.hiss_delta_db > vs.HISS_MAX_DELTA_DB
        assert not row.hiss_pass
    # Positive control: pad+hiss only (lead/bass gains 0), equal
    # gains on every track and no levelling (levelling trim steps
    # would themselves step the hiss level at a join) — the band
    # then carries the threaded hiss stream symmetrically and the
    # gate passes, isolating the lead-gate asymmetry as the cause.
    plan = vs.build_fixture_plan(track_count=3, loop_repeats=2)
    quiet_tracks = tuple(
        replace(
            track,
            schedule=replace(
                track.schedule,
                gains=Gains(pad=1.0, lead=0.0, bass=0.0, hiss=0.8),
            ),
        )
        for track in plan.tracks
    )
    control_plan = CollectionPlan(quiet_tracks)
    control_master = render_master(control_plan)
    control_pcm = control_master.pcm.astype(np.float64)
    planned = control_plan.master_tracks
    specs = tuple(
        vs.JoinSpec(
            at_sample=int(entry.end_sample),
            from_key=entry.key,
            to_key=planned[(idx + 1) % len(planned)].target_key,
        )
        for idx, entry in enumerate(control_master.timeline)
    )
    control_rows = vs.validate_master(control_pcm, SR, specs)
    for row in control_rows:
        print(f"control join{row.join_index} hiss delta={row.hiss_delta_db:+.2f} dB")
        assert row.hiss_pass


def test_click_at_join_fails_seam_a(levelled: Any, rows: tuple[Any, ...]) -> None:
    pcm = levelled.master.pcm.astype(np.float64).copy()
    at = int(rows[2].at_sample)
    pcm[at] += 0.5  # synthetic click exactly on the join boundary
    clicked = vs.validate_master(pcm, SR, vs.joins_from_levelled(levelled))
    print(
        f"click join2 seam(a) {rows[2].seam_a_wrap:.6g} -> {clicked[2].seam_a_wrap:.6g} "
        f"pass={clicked[2].seam_a_pass}"
    )
    assert not clicked[2].seam_a_pass
    assert clicked[2].seam_a_wrap > rows[2].seam_a_wrap * 5


def test_csv_serialization(rows: tuple[Any, ...]) -> None:
    text = vs.render_csv(rows)
    parsed = list(csv.reader(text.splitlines()))
    assert parsed[0] == list(vs.CSV_FIELDS)
    assert len(parsed) == 1 + len(rows)
    assert parsed[0].index("key_class") > parsed[0].index("from_key")
    classes = [r[parsed[0].index("key_class")] for r in parsed[1:]]
    assert classes == [r.key_class for r in rows]
    for name in (
        "seam_a_wrap",
        "seam_b_wrap_dbfs",
        "boundary_step_lu",
        "boundary_c3_pass",
        "boundary_c05_pass",
        "hiss_delta_db",
    ):
        assert name in parsed[0]
    print(text)


def test_wav_mode_roundtrip(levelled: Any, rows: tuple[Any, ...], tmp_path: Path) -> None:
    pcm16 = finalize(levelled.master.pcm)
    wav_path = tmp_path / "master.wav"
    vs.write_wav_mono16(wav_path, pcm16, SR)
    joins_path = tmp_path / "joins.csv"
    joins_path.write_text(
        "at_sample,from_key,to_key\n"
        + "".join(
            f"{s.at_sample},{vs.format_key(s.from_key)},{vs.format_key(s.to_key)}\n"
            for s in vs.joins_from_levelled(levelled)
        ),
        encoding="utf-8",
    )
    out_csv = tmp_path / "out.csv"
    code = vs.main([str(wav_path), "--joins", str(joins_path), "--csv", str(out_csv)])
    # Exit 1: rows still fail the hiss-band gate (pinned V3 finding);
    # the CSV is the deliverable either way.
    assert code == 1
    wav_rows = list(csv.DictReader(out_csv.read_text(encoding="utf-8").splitlines()))
    assert len(wav_rows) == len(rows)
    for wrow, row in zip(wav_rows, rows, strict=True):
        # 10-bit crush + int16 scaling shifts figures slightly, never
        # across a gate on this fixture (boundary tolerance generous).
        assert float(wrow["boundary_step_lu"]) == pytest.approx(row.boundary_step_lu, abs=0.1)
        assert wrow["boundary_c3_pass"] == str(row.boundary_c3_pass).lower()
        assert wrow["key_class"] == row.key_class
    read_back, sr = vs.read_wav_mono16(wav_path)
    assert sr == SR and read_back.size == pcm16.size
    print(f"wav roundtrip: {len(wav_rows)} rows, exit={code}")


def test_fixture_cli_mode(tmp_path: Path) -> None:
    wav_path = tmp_path / "fixture.wav"
    out_csv = tmp_path / "fixture.csv"
    code = vs.main(
        [
            "--fixture",
            str(wav_path),
            "--tracks",
            "3",
            "--loop-repeats",
            "2",
            "--csv",
            str(out_csv),
        ]
    )
    assert wav_path.exists() and out_csv.exists()
    parsed = list(csv.reader(out_csv.read_text(encoding="utf-8").splitlines()))
    assert len(parsed) == 4  # header + 2 joins + wrap
    print(f"fixture cli exit={code} rows={len(parsed) - 1}")


def test_fail_rate_trigger_predicate(rows: tuple[Any, ...]) -> None:
    # Fabricate: neighbour joins fail seam, same-key joins pass.
    same = [r for r in rows if r.key_class == "same-key"]
    neigh = [r for r in rows if r.key_class == "neighbour-key"]
    assert same and neigh
    doctored = tuple(replace(r, seam_a_pass=(r.key_class == "same-key")) for r in rows)
    total, fails, rate = vs.seam_fail_rate(doctored, "neighbour-key")
    assert (total, fails) == (len(neigh), len(neigh)) and rate == 1.0
    assert vs.seam_fail_rate(doctored, "same-key") == (len(same), 0, 0.0)
    assert vs.neighbour_fail_rate_over_2x(doctored)  # 1.0 > 2x 0.0
    # Same-key 1/3 fail vs neighbour 1/2 fail: 0.5 is not > 2x(1/3).
    seen = {"same-key": 0, "neighbour-key": 0}

    def _doctor(row: Any) -> Any:
        if row.key_class not in seen:
            return row
        seen[row.key_class] += 1
        return replace(row, seam_a_pass=seen[row.key_class] > 1)

    assert not vs.neighbour_fail_rate_over_2x(tuple(_doctor(r) for r in rows))
    # Real fixture rows: seam failure counts are whatever they are —
    # the summary must agree with the predicate either way.
    assert vs.neighbour_fail_rate_over_2x(rows) == (
        vs.seam_fail_rate(rows, "neighbour-key")[2] > 2.0 * vs.seam_fail_rate(rows, "same-key")[2]
    )
    print(vs.summarize(rows))


def test_join_spec_and_key_validation(levelled: Any) -> None:
    pcm = levelled.master.pcm.astype(np.float64)
    specs = vs.joins_from_levelled(levelled)
    with pytest.raises(ValueError, match="duplicate"):
        vs.validate_master(pcm, SR, (specs[0], specs[0]))
    too_close = (specs[0], vs.JoinSpec(specs[0].at_sample + SR, specs[0].from_key, specs[0].to_key))
    with pytest.raises(ValueError, match="boundary window"):
        vs.validate_master(pcm, SR, too_close)
    with pytest.raises(ValueError, match="outside"):
        vs.validate_master(
            pcm, SR, (vs.JoinSpec(pcm.size + 1, specs[0].from_key, specs[0].to_key),)
        )
    with pytest.raises(ValueError, match="at least one join"):
        vs.validate_master(pcm, SR, ())
    assert vs.parse_key("9:minor") == Key(9, "minor")
    assert vs.format_key(Key(0, "major")) == "0:major"
    for junk in ("major", "0:Major", "x:major", "0:dorian"):
        with pytest.raises(ValueError, match="key"):
            vs.parse_key(junk)
