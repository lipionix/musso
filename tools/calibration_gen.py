"""S11 self-golden generator (issue #41): freeze the fixture render.

Renders the fixed calibration schedule (via tests/test_calibration.py,
the single computation path) and writes tests/fixtures/self_golden.json
(sort_keys, no timestamps -> byte-identical reruns): int16 sha256,
schedule params, seam + loudness metrics, frozen thresholds. Run only
for a deliberate re-freeze; a hash change means the render changed.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

from musso.loudness import measure_loudness
from musso.synth import seam_metrics

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "self_golden.json"
SR = 22050


def _load_test_module() -> object:
    spec = importlib.util.spec_from_file_location(
        "musso_calibration_fixtures", ROOT / "tests" / "test_calibration.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build() -> dict[str, object]:
    fx = _load_test_module()
    schedule = fx.load_schedule()  # pyright: ignore[reportAttributeAccessIssue]
    loop, int16 = fx.render_fixture(schedule)  # pyright: ignore[reportAttributeAccessIssue]
    seam = seam_metrics(loop, SR)
    loud_pre = measure_loudness(loop, SR)
    loud_post = measure_loudness(int16.astype(np.float64) / 32768.0, SR)
    digest = fx.int16_sha256(int16)  # pyright: ignore[reportAttributeAccessIssue]
    return {
        "issue": 41,
        "name": fx.SCHEDULE_JSON["name"],  # pyright: ignore[reportAttributeAccessIssue]
        "sr": SR,
        "schedule_file": "tests/fixtures/calibration_schedule.json",
        "schedule": {
            "seed": schedule.seed,
            "pcm_hash": schedule.pcm_hash,
            "loop_length_samples": schedule.loop_length_samples,
            "tempo_bpm": schedule.tempo.tempo_bpm,
            "segment": {
                "start_s": schedule.segment.start_s,
                "end_s": schedule.segment.end_s,
                "edge": schedule.segment.edge,
                "rank": schedule.segment.rank,
            },
            "key": {"tonic_pc": schedule.key.tonic_pc, "mode": schedule.key.mode},
            "tempo": {
                "unit_bars": schedule.tempo.unit_bars,
                "bar_phase_s": schedule.tempo.bar_phase_s,
                "tempo_bpm": schedule.tempo.tempo_bpm,
            },
            "density_target": schedule.density_target,
            "register_centre": schedule.register_centre,
            "lead_darkness": schedule.lead_darkness,
            "loop_repeats": schedule.loop_repeats,
            "gains": {
                "pad": schedule.gains.pad,
                "lead": schedule.gains.lead,
                "bass": schedule.gains.bass,
                "hiss": schedule.gains.hiss,
                "trim_db": schedule.gains.trim_db,
                "common_db": schedule.gains.common_db,
            },
        },
        "int16": {
            "samples": int(int16.size),
            "sha256": digest,
            "encoding": "sha256 of little-endian int16 bytes of finalize(render_loop(fixture))",
        },
        "metrics": {
            "seam": {
                "second_diff_wrap_fs": seam.second_diff_wrap,
                "second_diff_internal_p99_fs": seam.second_diff_internal_p99,
                "band_rms_wrap_dbfs": seam.band_rms_wrap_dbfs,
                "band_rms_internal_p99_dbfs": seam.band_rms_internal_p99_dbfs,
                "second_diff_pass": seam.second_diff_pass,
                "band_pass": seam.band_pass,
                "passed": seam.passed,
            },
            "loudness_pre_crush": {
                "integrated_lufs": loud_pre.integrated_lufs,
                "true_peak_dbfs": loud_pre.true_peak_dbfs,
                "sample_peak_dbfs": loud_pre.sample_peak_dbfs,
            },
            "loudness_post_finalize": {
                "integrated_lufs": loud_post.integrated_lufs,
                "true_peak_dbfs": loud_post.true_peak_dbfs,
                "sample_peak_dbfs": loud_post.sample_peak_dbfs,
            },
        },
        "thresholds": {
            "seam_second_diff_max_fs": 1.0,
            "seam_band_max_dbfs": -40.0,
            "loudness_true_peak_max_dbfs": 1.0,
            "loudness_tolerance_lu": 0.05,
        },
        "provenance": {
            "generated_by": "tools/calibration_gen.py via tests/test_calibration.py (issue #41)",
            "reference_artifacts": {
                "tests/fixtures/golden/primitives.json": (
                    "DESIGN-spec primitive goldens from tools/golden_gen.py (#5); "
                    "the only independent-spec reference in repo"
                ),
                "tests/fixtures/voice_refs.json": (
                    "self-generated musso voice refs (#35); NOT a JS harness"
                ),
                "js_harness": (
                    "none in repo (no .js/.ts files); external reference removed "
                    "by owner decision recorded in issue #41 Scope"
                ),
            },
            "threshold_notes": (
                "Seam ceilings are the SEAM_MAX_* starter constants (P0.8 owns). "
                "Loudness tolerance/ceiling are freeze thresholds around the "
                "measured fixture values, not DESIGN spec targets (#43 owns -18 LUFS)."
            ),
            "rerun": "uv run pytest tests/test_calibration.py",
            "regen": "uv run python tools/calibration_gen.py (deliberate re-freeze only)",
        },
    }


def main() -> None:
    data = build()
    OUT.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} sha256={data['int16']['sha256']}")  # pyright: ignore[reportAttributeAccessIssue]


if __name__ == "__main__":
    main()
