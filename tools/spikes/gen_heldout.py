"""Generate the V2b held-out secondary set (issue #55), pre-registered.

48 fixtures = 24 cells x 2 replicas, cells =
tempo band x mode x texture x style:

- tempo band: slow (bpm < 100) / mid (100 <= bpm < 125) / fast (>= 125);
- mode: major / minor;
- texture: sparse / dense (melody rest probability, ``gen_fixtures``);
- style: vocal-like (harmonic wave) / instrumental (sine on replica 0,
  pulse on replica 1).

Seeds 2101-2148 are disjoint from the primary P0.2 seeds 1101-1110;
``build_specs()`` proves it (raises on any overlap, duplicate seed/id,
missing cell, or replica-count mismatch). ids h01-h48. No drift
fixtures (the drift cell is already covered by primary f10), no
external data: ground truth is known by construction, exactly as in
``gen_fixtures.py``, whose ``Spec``/``render`` this reuses.

Audio (WAV) + ground-truth JSON are written to the bench-cache sibling
``bench-heldout/`` ($MUSSO_CACHE_DIR/bench-heldout, fallback
$XDG_CACHE_HOME/musso/bench-heldout) — local cache only, never
committed. Same seeds -> identical sha256 on rerun.

Run: ``uv run python tools/spikes/gen_heldout.py [--dir DIR]``, then
``uv run python tools/spikes/bench_heldout.py``.
"""

import argparse
import hashlib
import json
import sys
import wave
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_fixtures import SAMPLE_RATE, Spec, bench_dir, render  # noqa: E402
from gen_fixtures import SPECS as PRIMARY_SPECS  # noqa: E402

TEMPO_BANDS = ("slow", "mid", "fast")
MODES = ("major", "minor")
TEXTURES = ("sparse", "dense")
STYLES = ("vocal-like", "instrumental")
REPLICAS = 2
SEED_BASE = 2101

# One bpm per (tempo band, replica); bands defined by the bounds below.
_BPM_BY_BAND_REPLICA = {"slow": (78.0, 88.0), "mid": (106.0, 118.0), "fast": (132.0, 144.0)}
_MAJOR_TONICS = (("C", 60), ("G", 55), ("D", 62), ("Bb", 58), ("F", 53), ("Eb", 63))
_MINOR_TONICS = (("A", 57), ("E", 52), ("D", 50), ("G", 55), ("C", 60), ("B", 59))

# A cell is (tempo_band, mode, texture, style); one tuple per fixture.
Cell = tuple[str, str, str, str]


def tempo_band(bpm: float) -> str:
    """Tempo band for a bpm: slow <100, mid <125, else fast."""
    if bpm < 100:
        return "slow"
    if bpm < 125:
        return "mid"
    return "fast"


def cell_of(spec: Spec) -> Cell:
    """Stratification cell of a held-out spec."""
    return (tempo_band(spec.bpm), spec.mode, spec.texture, spec.style)


def all_cells() -> tuple[Cell, ...]:
    """All 24 pre-registered cells, in generation order."""
    return tuple(
        (band, mode, texture, style)
        for band in TEMPO_BANDS
        for mode in MODES
        for texture in TEXTURES
        for style in STYLES
    )


def build_specs() -> tuple[Spec, ...]:
    """The 48 held-out specs (2 replicas per cell), seeds 2101-2148."""
    specs: list[Spec] = []
    index = 0
    for band in TEMPO_BANDS:
        for mode in MODES:
            tonics = _MAJOR_TONICS if mode == "major" else _MINOR_TONICS
            for texture in TEXTURES:
                for style in STYLES:
                    for replica in range(REPLICAS):
                        tonic, tonic_midi = tonics[index % len(tonics)]
                        wave_kind = (
                            "harmonic"
                            if style == "vocal-like"
                            else ("sine" if replica == 0 else "pulse")
                        )
                        specs.append(
                            Spec(
                                fid=f"h{index + 1:02d}",
                                bpm=_BPM_BY_BAND_REPLICA[band][replica],
                                tonic=tonic,
                                tonic_midi=tonic_midi,
                                mode=mode,
                                style=style,
                                wave_kind=wave_kind,
                                seed=SEED_BASE + index,
                                drift=False,
                                texture=texture,
                            )
                        )
                        index += 1
    validate_specs(specs)
    return tuple(specs)


def validate_specs(specs: Sequence[Spec]) -> None:
    """Prove the pre-registration invariants; raise on any violation."""
    seeds = [spec.seed for spec in specs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("held-out seeds contain duplicates")
    primary_seeds = {spec.seed for spec in PRIMARY_SPECS}
    overlap = sorted(set(seeds) & primary_seeds)
    if overlap:
        raise ValueError(f"held-out seeds overlap primary P0.2 seeds {overlap}")
    if [spec.seed for spec in specs] != list(range(SEED_BASE, SEED_BASE + len(specs))):
        raise ValueError(f"held-out seeds must be {SEED_BASE}.. consecutive")
    fids = [spec.fid for spec in specs]
    if len(set(fids)) != len(fids):
        raise ValueError("held-out fixture ids contain duplicates")
    counts = Counter(cell_of(spec) for spec in specs)
    expected = {cell: REPLICAS for cell in all_cells()}
    if dict(counts) != expected:
        raise ValueError(f"held-out cells must be {REPLICAS} per cell; got {dict(counts)}")


SPECS = build_specs()
EXPECTED_COUNT = len(SPECS)  # 48


def heldout_dir() -> Path:
    """Bench-cache held-out dir (sibling of ``bench_dir()``)."""
    return bench_dir().parent / "bench-heldout"


def ground_truth(spec: Spec, beats: list[float], notes: list[dict]) -> dict[str, object]:
    """Ground-truth JSON dict for one held-out fixture (by construction)."""
    return {
        "id": spec.fid,
        "bpm": spec.bpm,
        "tonic": spec.tonic,
        "mode": spec.mode,
        "style": spec.style,
        "wave": spec.wave_kind,
        "seed": spec.seed,
        "texture": spec.texture,
        "tempo_band": tempo_band(spec.bpm),
        "tempo_drift": spec.drift,
        "duration_s": round(beats[-1], 6),
        "hook_interval_s": [round(beats[16], 6), round(beats[24], 6)],
        "notes": notes,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gen_heldout.py",
        description="V2b (#55): generate the 48 held-out fixtures (cache only).",
    )
    parser.add_argument(
        "--dir",
        metavar="DIR",
        default=None,
        help=f"output dir (default: {heldout_dir()})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    out_dir = Path(args.dir) if args.dir else heldout_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        audio, beats, notes = render(spec)
        pcm = np.round(audio * 32767).astype("<i2")
        wav_path = out_dir / f"{spec.fid}.wav"
        with wave.open(str(wav_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(SAMPLE_RATE)
            handle.writeframes(pcm.tobytes())
        (out_dir / f"{spec.fid}.json").write_text(
            json.dumps(ground_truth(spec, beats, notes), indent=1, sort_keys=True) + "\n"
        )
        sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()
        band, mode, texture, style = cell_of(spec)
        print(
            f"{spec.fid} cell={band}/{mode}/{texture}/{style} bpm={spec.bpm:g} "
            f"seed={spec.seed} notes={len(notes)} sha256={sha}"
        )
    counts = Counter(cell_of(spec) for spec in SPECS)
    for cell in all_cells():
        band, mode, texture, style = cell
        print(f"cell {band}/{mode}/{texture}/{style} n={counts[cell]}")
    print(f"wrote {len(SPECS)} held-out fixtures to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
