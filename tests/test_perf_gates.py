"""V4 (#58): performance gates tool (tools/perf_gates.py).

CI-sane by construction (existing repo timing-test patterns,
tests/test_parallel.py + tests/test_r4_cli.py): gate arithmetic,
floor classification, report rendering and the cProfile plumbing
are unit-tested structurally; the live pipeline runs use a
seconds-scale fixture with record-only assertions (rep counts,
byte-identical outputs, printed medians) — absolute wall-time
budgets are never asserted in CI. The full 5-min/10-min/20-track
measurement is the tool's default manual run (``--reps 3``),
whose table lands in PR/issue evidence.
"""

import hashlib
import importlib.util
import json
import statistics
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
GIB = 1024**3


def _tool() -> Any:
    """Load tools/perf_gates.py (precedent: test_longform)."""
    spec = importlib.util.spec_from_file_location(
        "musso_perf_gates_tool", ROOT / "tools" / "perf_gates.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pg = _tool()


def test_issue_budgets_and_reps_pinned() -> None:
    """#58 gates verbatim: warm <=10s/5-min, cold <=20s, 10-min <=60s."""
    assert pg.WARM_5MIN_BUDGET_S == 10.0
    assert pg.COLD_5MIN_BUDGET_S == 20.0
    assert pg.TEN_MIN_BUDGET_S == 60.0
    assert pg.REPS == 3
    assert pg.TRACK_5MIN_S == 300.0
    assert pg.TRACK_10MIN_S == 600.0
    assert pg.COLLECTION_TRACKS == 20


def test_p01_floor_classification() -> None:
    """DESIGN C-10 floor: >=6 cores and >=16 GiB, unknowns below floor."""
    assert pg.FLOOR_MIN_CORES == 6
    assert pg.FLOOR_MIN_RAM_BYTES == 16 * GIB
    assert pg.classify_floor(6, 16 * GIB)
    assert pg.classify_floor(16, 64 * GIB)
    assert not pg.classify_floor(6, 16 * GIB - 1024)
    assert not pg.classify_floor(5, 64 * GIB)
    assert not pg.classify_floor(None, 64 * GIB)
    assert not pg.classify_floor(8, None)
    assert not pg.classify_floor(None, None)


def test_summarize_times_median_of_3() -> None:
    summary = pg.summarize_times([3.0, 1.0, 2.0])
    assert summary.count == 3
    assert summary.median_s == 2.0 == statistics.median([3.0, 1.0, 2.0])
    assert summary.max_s == 3.0
    assert summary.min_s == 1.0
    with pytest.raises(ValueError):
        pg.summarize_times([])
    with pytest.raises(ValueError):
        pg.summarize_times([1.0, -0.5])
    with pytest.raises(ValueError):
        pg.summarize_times([float("inf")])


def test_gate_dispositions_at_and_below_floor() -> None:
    """At floor: budget decides. Below floor: record-only, exit stays ok."""
    under = pg.assess_gate("g", "f", "warm", [1.0, 2.0, 3.0], budget_s=10.0)
    over = pg.assess_gate("g", "f", "warm", [11.0, 12.0, 13.0], budget_s=10.0)
    assert under.within_budget and under.disposition(at_or_above_floor=True) == "pass"
    assert under.exit_ok(at_or_above_floor=True)
    assert not over.within_budget
    assert over.disposition(at_or_above_floor=True) == "fail"
    assert not over.exit_ok(at_or_above_floor=True)
    # Below-floor machine: numbers recorded, gate not applied (#58).
    assert over.disposition(at_or_above_floor=False) == "record-only"
    assert over.exit_ok(at_or_above_floor=False)
    assert under.disposition(at_or_above_floor=False) == "record-only"


def test_ten_min_never_exceed_median_and_max() -> None:
    """10-min gate: median fits but max busts -> fail (issue #58)."""
    spiky = pg.assess_gate(
        "10-min", "f", "warm", [10.0, 59.0, 61.0], budget_s=60.0, never_exceed=True
    )
    assert spiky.summary.median_s <= 60.0
    assert not spiky.within_budget
    assert spiky.disposition(at_or_above_floor=True) == "fail"
    # Same reps without never-exceed would pass on the median alone.
    median_only = pg.assess_gate("10-min", "f", "warm", [10.0, 59.0, 61.0], budget_s=60.0)
    assert median_only.within_budget
    steady = pg.assess_gate(
        "10-min", "f", "warm", [50.0, 55.0, 60.0], budget_s=60.0, never_exceed=True
    )
    assert steady.within_budget
    assert steady.disposition(at_or_above_floor=True) == "pass"


def test_collection_row_is_recorded_no_gate() -> None:
    row = pg.assess_gate("coll", "f", "warm", [999.0, 999.0, 999.0], budget_s=None)
    assert row.within_budget
    assert row.disposition(at_or_above_floor=True) == "recorded (no gate)"
    assert row.exit_ok(at_or_above_floor=True)


def _report(at_floor: bool, *, within: bool = True) -> str:
    times = [1.0, 2.0, 3.0] if within else [11.0, 12.0, 13.0]
    results = pg.assess_all(
        warm_5min=pg.summarize_times(times),
        cold_5min=pg.summarize_times(times),
        warm_10min=pg.summarize_times(times),
        collection=pg.summarize_times([100.0, 110.0, 120.0]),
    )
    return pg.render_report(results, at_or_above_floor=at_floor)


def test_report_table_names_floor_class_and_dispositions() -> None:
    text = _report(at_floor=False)
    assert "machine-id: P0.1 hardware floor class (>=6 cores, >=16 GiB RAM)" in text
    assert "below floor (record-only mode)" in text
    assert "median-of-3" in text
    assert (
        "| warm 5-min | 5-min synthetic (300 s) | warm | 3 | 2.000 | 3.000 | 10 | record-only |"
        in text
    )
    assert "recorded (no gate)" in text
    assert "all gated rows within budget" in text

    text_floor = _report(at_floor=True)
    assert "at-or-above floor (gates apply)" in text_floor
    assert "| pass |" in text_floor

    text_miss = _report(at_floor=True, within=False)
    assert "| fail |" in text_miss
    assert "misses:" in text_miss
    assert "not silent acceptance" in text_miss

    profiled = pg.render_report(
        pg.assess_all(
            warm_5min=pg.summarize_times([11.0, 12.0, 13.0]),
            cold_5min=pg.summarize_times([1.0, 2.0, 3.0]),
            warm_10min=pg.summarize_times([1.0, 2.0, 3.0]),
            collection=pg.summarize_times([1.0, 2.0, 3.0]),
        ),
        at_or_above_floor=True,
        profile_rows=(("analysis.py:42(analyze_coarse)", 3.25),),
    )
    assert "cProfile top stages" in profiled
    assert "analysis.py:42(analyze_coarse): 3.250" in profiled


def test_cold_command_is_fresh_uv_run_musso() -> None:
    cmd = pg.cold_command(Path("/tmp/x.wav"), Path("/tmp/y.wav"))
    assert cmd[:3] == ["uv", "run", "musso"]
    assert "/tmp/x.wav" in cmd and "/tmp/y.wav" in cmd


def test_profile_callable_returns_sorted_top_stages() -> None:
    rows = pg.profile_callable(lambda: time.sleep(0.01), top=3)
    assert rows
    assert len(rows) <= 3
    assert all(name and cum >= 0.0 for name, cum in rows)
    assert [cum for _, cum in rows] == sorted((cum for _, cum in rows), reverse=True)


def test_make_song_scaled_fixture_duration(tmp_path: Path) -> None:
    """F1-helper fixture at an exact duration, non-silent (structural)."""
    source = pg.make_song(tmp_path / "song10.wav", 10.0)
    with wave.open(str(source), "rb") as wav:
        assert wav.getframerate() == pg.SAMPLE_RATE
        assert wav.getnframes() == pg.SAMPLE_RATE * 10
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    assert np.any(pcm != 0)


@pytest.mark.slow
@pytest.mark.gate
def test_warm_median_of_3_scaled_record_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Scaled smoke: warm pipeline median-of-3 on a 10 s fixture.

    Record-only in CI: asserts rep count, finiteness and deterministic
    outputs only (never the 5-min budget); the measured median is
    printed with the floor disposition, per the repo timing pattern.
    """
    source = pg.make_song(tmp_path / "song10.wav", 10.0)
    work = tmp_path / "warm"
    summary = pg.measure_warm(source, work, reps=3)
    capsys.readouterr()  # drain pipeline report lines

    assert summary.count == 3
    assert summary.median_s == statistics.median(summary.times_s)
    assert all(t > 0.0 for t in summary.times_s)
    outputs = [work / f"out-rep{i}.wav" for i in range(3)]
    digests = {hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs}
    assert len(digests) == 1  # deterministic render across reps
    print(
        f"V4 warm scaled: median-of-3={summary.median_s:.3f}s "
        f"max={summary.max_s:.3f}s at_or_above_floor={pg.detect_at_or_above_floor()} "
        "(10 s fixture — record-only, not the 5-min gate)"
    )


@pytest.mark.slow
@pytest.mark.gate
def test_collection_scaled_record_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Scaled smoke: 2-track collection wall-time measured, no gate."""
    sources = [pg.make_song(tmp_path / f"coll{k}.wav", 10.0, shift=k) for k in range(2)]
    summary = pg.measure_collection(sources, tmp_path / "coll", reps=1)
    capsys.readouterr()

    assert summary.count == 1
    assert summary.median_s > 0.0
    manifest = json.loads(
        next((tmp_path / "coll" / "rep0").glob("*.musso/manifest.json")).read_text(encoding="utf-8")
    )
    assert len(manifest["tracks"]) == 2
    print(
        f"V4 collection scaled: wall={summary.median_s:.3f}s tracks=2 "
        "(record-only baseline shape; full gate is the 20-track manual run)"
    )
