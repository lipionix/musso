"""S11 calibration (issue #41, ex-P0.6): fixture render at sr=22050.

Procedure (issue Scope, as amended by owner decision): render the fixed
fixture schedule (``tests/fixtures/calibration_schedule.json``) with musso
TWICE at sr=22050 -> byte-identical int16; S7 seam metrics pass; S8
loudness within the frozen thresholds in ``self_golden.json``; primitive
agreement recomputed against ``tests/fixtures/golden/primitives.json``
(the DESIGN-spec reference from ``tools/golden_gen.py``, issue #5).
No external/JS reference implementation is involved (removed by owner
decision; no JS voice/loop harness exists in this repo). The int16
sha256 of the fixture render is frozen in ``self_golden.json`` — regen
with ``uv run python tools/calibration_gen.py`` (deliberate re-freeze
only; a hash change means the render changed).

Loudness thresholds: DESIGN pins no absolute LUFS target for S11 (the
-18 LUFS bus target belongs to R2/#43), so the loudness asserts are the
S8 meter reading the fixture deterministically (frozen value, 0.05 LU
freeze tolerance — far tighter than the S8 analytic +-0.3 LU gate) plus
a frozen true-peak ceiling with ~1 dB headroom over the freeze value.
These are freeze thresholds, not spec targets; P0.8/V2 retune.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from musso.loudness import ABS_GATE_LUFS, measure_loudness
from musso.schedule import Gains, Key, Segment, SegmentSchedule, Slot, Tempo
from musso.synth import (
    SEAM_MAX_BAND_DBFS,
    SEAM_MAX_SECOND_DIFF_FS,
    SynthState,
    bitcrush,
    create_lfsr,
    finalize,
    hiss_seed,
    js_round,
    pulse,
    render_loop,
    seam_metrics,
    tri4,
)
from musso.transcription import NoteEvent

FIXTURES = Path(__file__).parent / "fixtures"
SCHEDULE_JSON: dict[str, Any] = json.loads(
    (FIXTURES / "calibration_schedule.json").read_text(encoding="utf-8")
)


def _self_golden() -> dict[str, Any]:
    """Lazy: tools/calibration_gen.py imports this module to (re)freeze."""
    return json.loads((FIXTURES / "self_golden.json").read_text(encoding="utf-8"))


SELF_GOLDEN: dict[str, Any] = _self_golden() if (FIXTURES / "self_golden.json").exists() else {}
PRIMITIVES: dict[str, Any] = json.loads(
    (FIXTURES / "golden" / "primitives.json").read_text(encoding="utf-8")
)
SR = 22050


def _notes(rows: list[dict[str, Any]]) -> tuple[NoteEvent, ...]:
    return tuple(
        NoteEvent(float(r["start"]), float(r["duration"]), int(r["midi"]), float(r["confidence"]))
        for r in rows
    )


def load_schedule() -> SegmentSchedule:
    """Build the fixture schedule from the fixed JSON (sr pinned 22050)."""
    s = SCHEDULE_JSON["segment"]
    k = SCHEDULE_JSON["key"]
    t = SCHEDULE_JSON["tempo"]
    g = SCHEDULE_JSON["gains"]
    assert SCHEDULE_JSON["sr"] == SR
    return SegmentSchedule(
        pcm_hash=str(SCHEDULE_JSON["pcm_hash"]),
        segment=Segment(float(s["start_s"]), float(s["end_s"]), bool(s["edge"]), int(s["rank"])),
        key=Key(int(k["tonic_pc"]), cast(Literal["major", "minor"], str(k["mode"]))),
        tempo=Tempo(int(t["unit_bars"]), float(t["bar_phase_s"]), float(t["tempo_bpm"])),
        slots=tuple(
            Slot(
                int(r["start_bar"]),
                int(r["dur_bars"]),
                int(r["root_pc"]),
                str(r["quality"]),
                tuple(str(e) for e in r["extensions"]),
            )
            for r in SCHEDULE_JSON["slots"]
        ),
        density_target=float(SCHEDULE_JSON["density_target"]),
        register_centre=float(SCHEDULE_JSON["register_centre"]),
        sr=SR,
        melody=_notes(SCHEDULE_JSON["melody"]),
        bassline=_notes(SCHEDULE_JSON["bassline"]),
        gains=Gains(
            pad=float(g["pad"]),
            lead=float(g["lead"]),
            bass=float(g["bass"]),
            hiss=float(g["hiss"]),
            trim_db=float(g["trim_db"]),
            common_db=float(g["common_db"]),
        ),
        lead_darkness=float(SCHEDULE_JSON["lead_darkness"]),
        loop_repeats=int(SCHEDULE_JSON["loop_repeats"]),
    )


def render_fixture(schedule: SegmentSchedule) -> tuple[np.ndarray, np.ndarray]:
    """(pre-crush float loop, int16) from a fresh state — the S11 render."""
    assert schedule.seed is not None
    state = SynthState(seed=hiss_seed(schedule.seed), sr=SR)
    loop, _state_out = render_loop(schedule, state)
    return loop, finalize(loop)


def int16_sha256(pcm_int16: np.ndarray) -> str:
    """sha256 of little-endian int16 bytes (platform-stable freeze form)."""
    return hashlib.sha256(pcm_int16.astype("<i2").tobytes()).hexdigest()


def test_schedule_fixture_matches_self_golden_params() -> None:
    schedule = load_schedule()
    frozen = SELF_GOLDEN["schedule"]
    assert SELF_GOLDEN["name"] == SCHEDULE_JSON["name"]
    assert SELF_GOLDEN["sr"] == schedule.sr == SR
    assert frozen["seed"] == schedule.seed
    assert frozen["loop_length_samples"] == schedule.loop_length_samples
    assert frozen["pcm_hash"] == schedule.pcm_hash
    assert frozen["tempo_bpm"] == schedule.tempo.tempo_bpm


def test_fixture_render_deterministic_and_self_golden_hash() -> None:
    schedule = load_schedule()
    _loop_a, int_a = render_fixture(schedule)
    _loop_b, int_b = render_fixture(schedule)
    # Byte-identical int16 across two fresh-state renders (determinism).
    assert int_a.tobytes() == int_b.tobytes()
    np.testing.assert_array_equal(int_a, int_b)
    digest = int16_sha256(int_a)
    print(f"calibration int16 samples={int_a.size} sha256={digest}")
    assert int_a.size == SELF_GOLDEN["int16"]["samples"]
    assert digest == SELF_GOLDEN["int16"]["sha256"]


def test_fixture_seam_and_loudness_within_frozen_thresholds() -> None:
    schedule = load_schedule()
    loop, int16 = render_fixture(schedule)
    thresholds = SELF_GOLDEN["thresholds"]
    # Frozen ceilings are the S7 starter constants (P0.8 owns tuning).
    assert thresholds["seam_second_diff_max_fs"] == SEAM_MAX_SECOND_DIFF_FS
    assert thresholds["seam_band_max_dbfs"] == SEAM_MAX_BAND_DBFS
    seam = seam_metrics(loop, SR)
    print(
        f"calibration seam (a) wrap={seam.second_diff_wrap:.6g} FS "
        f"(ceiling {thresholds['seam_second_diff_max_fs']:g}, "
        f"internal_p99={seam.second_diff_internal_p99:.6g}) pass={seam.second_diff_pass}; "
        f"(b) wrap={seam.band_rms_wrap_dbfs:.2f} dBFS "
        f"(ceiling {thresholds['seam_band_max_dbfs']:g}, "
        f"internal_p99={seam.band_rms_internal_p99_dbfs:.2f}) pass={seam.band_pass}"
    )
    assert seam.passed
    assert seam.second_diff_wrap <= thresholds["seam_second_diff_max_fs"]
    assert seam.band_rms_wrap_dbfs <= thresholds["seam_band_max_dbfs"]
    # S8 loudness on the delivered int16 signal (FS = 1.0 at 32768).
    loud = measure_loudness(int16.astype(np.float64) / 32768.0, SR)
    frozen_loud = SELF_GOLDEN["metrics"]["loudness_post_finalize"]
    tol = float(thresholds["loudness_tolerance_lu"])
    print(
        f"calibration loudness post-finalize I={loud.integrated_lufs:.4f} LUFS "
        f"(frozen {frozen_loud['integrated_lufs']:.4f}, tol {tol:g}); "
        f"TP={loud.true_peak_dbfs:.4f} dBFS (frozen {frozen_loud['true_peak_dbfs']:.4f}, "
        f"ceiling {thresholds['loudness_true_peak_max_dbfs']:g}); "
        f"SP={loud.sample_peak_dbfs:.4f} dBFS"
    )
    assert loud.integrated_lufs > ABS_GATE_LUFS  # finite, above the -70 gate
    assert abs(loud.integrated_lufs - frozen_loud["integrated_lufs"]) <= tol
    assert abs(loud.true_peak_dbfs - frozen_loud["true_peak_dbfs"]) <= tol
    assert loud.true_peak_dbfs <= thresholds["loudness_true_peak_max_dbfs"]


def _max_abs_diff(got: Any, want: Any) -> float:
    return float(np.max(np.abs(np.asarray(got, float) - np.asarray(want, float))))


def test_primitive_agreement_vs_golden() -> None:
    """Numeric diff vs primitives.json (S1 golden): musso value - golden value."""
    rows: list[tuple[str, int, float]] = []

    def check(name: str, got: Any, want: Any, tol: float) -> None:
        diff = _max_abs_diff(got, want)
        rows.append((name, int(np.asarray(want).size), diff))
        assert diff <= tol, f"{name}: max abs diff {diff:g} > {tol:g}"

    check(
        "js_round",
        js_round([c["input"] for c in PRIMITIVES["js_round"]]),
        [c["output"] for c in PRIMITIVES["js_round"]],
        0.0,
    )
    check(
        "tri4",
        tri4([c["phase"] for c in PRIMITIVES["tri4"]]),
        [c["output"] for c in PRIMITIVES["tri4"]],
        0.0,
    )
    for group in PRIMITIVES["pulse"]:
        check(
            f"pulse duty={group['duty']}",
            pulse([c["frac"] for c in group["cases"]], group["duty"]),
            [c["zero_meaned"] for c in group["cases"]],
            0.0,
        )
    for group in PRIMITIVES["bitcrush"]:
        # S1 semantics: allclose rtol=2*eps, atol=0.
        check(
            f"bitcrush bits={group['bits']}",
            bitcrush([c["input"] for c in group["cases"]], group["bits"]),
            [c["output"] for c in group["cases"]],
            2 * np.finfo(float).eps,
        )
    for group in PRIMITIVES["lfsr"]["raw_clock"]:
        state = create_lfsr(group["mode"], group["seed"])
        check(
            f"lfsr_raw mode={group['mode']} seed={group['seed']}",
            state.generate_raw(group["steps"]),
            group["outputs"],
            0.0,
        )
        assert state.reg == group["regs"][-1]
    for group in PRIMITIVES["lfsr"]["clocked"]:
        state = create_lfsr(group["mode"], group["seed"])
        check(
            f"lfsr_clocked mode={group['mode']} hz={group['hz']} seed_expr={group['seed_expr']}",
            state.generate(group["samples"], float(group["hz"]), float(group["sr"])),
            group["outputs"],
            0.0,
        )
    for name, count, diff in rows:
        print(f"calibration primitive {name}: n={count} max_abs_diff={diff:g}")


def test_voice_refs_agreement_vs_self_generated_table() -> None:
    """Per-voice numeric diff vs voice_refs.json (self-generated in #35).

    Same gates as test_voices (peak abs <= 1e-3, RMS rel <= 1%); the refs
    are musso-generated (provenance in the JSON), NOT an independent or
    JS reference — recorded here only as a calibration diff row.
    """
    spec = importlib.util.spec_from_file_location(
        "musso_voice_fixtures", Path(__file__).parent / "test_voices.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    refs: dict[str, Any] = json.loads((FIXTURES / "voice_refs.json").read_text(encoding="utf-8"))
    renders = module._fixture_renders()  # pyright: ignore[reportAttributeAccessIssue]
    for voice in ("pad", "lead", "bass", "bell", "hiss"):
        y = np.asarray(renders[voice], dtype=np.float64)
        peak = float(np.max(np.abs(y)))
        rms = float(np.sqrt(np.mean(np.square(y))))
        ref = refs["voices"][voice]
        peak_diff = abs(peak - ref["peak"])
        rms_rel = abs(rms - ref["rms"]) / ref["rms"]
        print(
            f"calibration voice {voice}: peak musso={peak:.10g} ref={ref['peak']:.10g} "
            f"abs_diff={peak_diff:.3g}; rms musso={rms:.10g} ref={ref['rms']:.10g} "
            f"rel_diff={rms_rel:.3g}"
        )
        assert peak_diff <= 1e-3, voice
        assert rms_rel <= 0.01, voice
