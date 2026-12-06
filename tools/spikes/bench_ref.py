"""Benchmark harness skeleton (P0.2, #3): reads generated fixtures + ground truth.

Metrics only, no pipeline run here (P0.7, #7 runs the pipeline). Prints the
pre-registered gates from docs/DESIGN.md (Benchmarks) at n=10 scale; with no
predictions yet every gate reports 0/10.

Run gen_fixtures.py first, then: uv run python tools/spikes/bench_ref.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_fixtures import bench_dir  # noqa: E402

REQUIRED_KEYS = ("notes", "bpm", "hook_interval_s", "tonic")
GATES = [
    ("hook-hit IoU>=0.5", 8),
    ("note-F1>=0.5", 7),
    ("bpm within 2% (octave=fail)", 8),
    ("bar-length within 2%", 8),
]
EXPECTED_COUNT = 10


def iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    union = max(a[1], b[1]) - min(a[0], b[0])
    overlap = max(0.0, hi - lo)
    return overlap / union if union > 0 else 0.0


def load_fixtures(directory: Path) -> list[dict]:
    paths = sorted(directory.glob("*.json"))
    fixtures = []
    for path in paths:
        data = json.loads(path.read_text())
        missing = [key for key in REQUIRED_KEYS if key not in data]
        if missing:
            raise ValueError(f"{path.name}: ground truth missing keys {missing}")
        fixtures.append(data)
    return fixtures


def main() -> int:
    directory = bench_dir()
    if not directory.is_dir():
        print(
            f"error: {directory} missing; run tools/spikes/gen_fixtures.py first", file=sys.stderr
        )
        return 1
    fixtures = load_fixtures(directory)
    if len(fixtures) != EXPECTED_COUNT:
        print(
            f"error: expected {EXPECTED_COUNT} fixtures in {directory}, found {len(fixtures)}",
            file=sys.stderr,
        )
        return 1

    for item in fixtures:
        hook = item["hook_interval_s"]
        print(
            f"{item['id']} bpm={item['bpm']:g} tonic={item['tonic']} "
            f"notes={len(item['notes'])} hook=[{hook[0]:.2f}, {hook[1]:.2f}]"
        )
    print(f"fixtures: {len(fixtures)}/{EXPECTED_COUNT}")
    for name, need in GATES:
        print(
            f"gate {name}: 0/{EXPECTED_COUNT} (need >={need}/{EXPECTED_COUNT})"
            " - no predictions yet (P0.7)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
