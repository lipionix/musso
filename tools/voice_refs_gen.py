"""Voice reference-table generator (issue #35, S5).

Deterministic: renders the fixed fixtures defined in
``tests/test_voices.py`` (_fixture_renders/_fixture_provenance) from this
implementation and writes tests/fixtures/voice_refs.json (sort_keys, no
timestamps -> byte-identical reruns). No JS voice harness exists in this
repo (tools/golden_gen.py covers P0.4 primitives only), so the table is
self-generated from musso.synth.voices per the issue fallback; the JSON
provenance block records exactly that plus the fixed schedule/fixtures.
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "voice_refs.json"


def _load_test_module() -> object:
    spec = importlib.util.spec_from_file_location(
        "musso_voice_fixtures", ROOT / "tests" / "test_voices.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    fx = _load_test_module()
    renders = fx._fixture_renders()  # pyright: ignore[reportAttributeAccessIssue]
    voices = {
        name: {
            "peak": float(abs(y).max()) if y.size else 0.0,
            "rms": float((y * y).mean() ** 0.5) if y.size else 0.0,
        }
        for name, y in renders.items()
    }
    data = {"provenance": fx._fixture_provenance(), "voices": voices}  # pyright: ignore[reportAttributeAccessIssue]
    OUT.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
