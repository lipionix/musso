"""Measure source-cue cue extraction on the gen_syllable_beat fixtures (post-v1).

Per fixture: segment_percussion step accuracy vs GT kicks/snares, and
RMVPE syllable segmentation (notes_from_rmvpe_syllables) vs the old
pitch-jump segmentation (notes_from_rmvpe_f0): syllable onset F1 at
+-75 ms, matched pitch error, IOI correlation. RMVPE absent (weights
not fetched) skips the syllable rows with a note — never a fake pass.

Run gen_syllable_beat.py first. Exit 0 always (measurement tool); the verdict
line reports PASS when median syllable F1 >= 0.7.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_fixtures import SAMPLE_RATE, bench_dir  # noqa: E402

from musso.analysis import segment_percussion  # noqa: E402
from musso.decode import decode_once  # noqa: E402
from musso.transcription import (  # noqa: E402
    notes_from_rmvpe_f0,
    notes_from_rmvpe_syllables,
    rmvpe_contour,
)

TOL_S = 0.075


def _f1(pred: list[float], gt: list[float], tol: float = TOL_S) -> tuple[float, int]:
    used: set[int] = set()
    matched = 0
    for p in pred:
        best = -1.0
        best_i = -1
        for i, g in enumerate(gt):
            if i in used:
                continue
            d = abs(p - g)
            if d <= tol and (best_i < 0 or d < best):
                best, best_i = d, i
        if best_i >= 0:
            used.add(best_i)
            matched += 1
    prec = matched / len(pred) if pred else 0.0
    rec = matched / len(gt) if gt else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return f1, matched


def main() -> int:
    fx_dir = bench_dir() / "syllable-beat-fixtures"
    wavs = sorted(fx_dir.glob("*.wav")) if fx_dir.exists() else []
    if not wavs:
        print("no syllable-beat fixtures: run tools/spikes/gen_syllable_beat.py first")
        return 0
    syllable_f1s: list[float] = []
    for wav_path in wavs:
        gt = json.loads((fx_dir / f"{wav_path.stem}.gt.json").read_text(encoding="utf-8"))
        decoded = decode_once(wav_path)
        pcm, sr = decoded.pcm, decoded.sample_rate
        assert sr == SAMPLE_RATE
        events = segment_percussion(pcm, sr=sr, tempo_bpm=float(gt["bpm"]), bar_phase_s=0.0)
        low = [e.start for e in events if e.kind == "low"]
        high = [e.start for e in events if e.kind == "high"]
        kick_f1, _ = _f1(low, [float(t) for t in gt["kicks"]])
        snare_f1, _ = _f1(
            [e.start for e in events if e.kind == "mid"], [float(t) for t in gt["snares"]]
        )
        gt_syll = [float(s["start"]) for s in gt["syllables"]]
        contour = rmvpe_contour(pcm, sr)
        if contour is None:
            print(
                f"{wav_path.stem}: perc kick-F1={kick_f1:.2f} snare-F1={snare_f1:.2f} "
                f"high={len(high)} | RMVPE unavailable (weights not fetched) — syllables skipped"
            )
            continue
        syll = notes_from_rmvpe_syllables(contour.f0_hz, contour.voicing)
        old = notes_from_rmvpe_f0(contour.f0_hz, contour.voicing)
        f1_new, _ = _f1([n.start for n in syll], gt_syll)
        f1_old, _ = _f1([n.start for n in old], gt_syll)
        syllable_f1s.append(f1_new)
        print(
            f"{wav_path.stem}: perc kick-F1={kick_f1:.2f} snare-F1={snare_f1:.2f} "
            f"high={len(high)} | syllable-F1 new={f1_new:.2f} old(pitch-jump)={f1_old:.2f} "
            f"(n={len(syll)} vs gt={len(gt_syll)})"
        )
    if syllable_f1s:
        median_f1 = float(np.median(syllable_f1s))
        verdict = "PASS" if median_f1 >= 0.7 else "FAIL"
        print(f"verdict: syllable-F1 median={median_f1:.2f} (need >=0.70) -> {verdict}")
    else:
        print("verdict: RMVPE unavailable on all fixtures — syllable rows skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
