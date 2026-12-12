"""Generate synthetic source-cue fixtures (post-v1 source-cue calibration).

The P0.2/long-form suites use sustained tones: no syllabic flow, no
swung 16ths, no monotone-pitch verses — the exact cues the source-cue
pipeline (syllable segmentation, PCM velocities, band percussion)
must preserve. These fixtures fix that measurement gap:

- 8 bars at 90/100/120/140 bpm, Am-F-C-G twice (one bar per chord).
- Vocal-like syllables: harmonic stack, 60-140 ms, mostly monotone
  pitch around A3 with +-2 st inflections gliding inside the syllable,
  placed on 16th steps with swing (odd 16ths delayed 18% of a step).
- Beat: kick (sine drop) on quarter steps, snare noise on 4/12,
  hats every 2 steps, sine bass roots per bar.
- Ground truth (syllable onsets/pitches + kick/snare steps) as JSON.

Audio + GT go to ``<bench_dir>/syllable-beat-fixtures`` (local cache only,
never committed). Run: ``uv run python tools/spikes/gen_syllable_beat.py``
Measure: ``uv run python tools/spikes/bench_syllable_beat.py``
"""

import json
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_fixtures import SAMPLE_RATE, bench_dir  # noqa: E402

SR = SAMPLE_RATE
BARS = 8
PROG = [45, 41, 48, 43]  # A2 F2 C3 G2 roots (MIDI), one bar each, x2
INFLECTIONS = [0, 0, 2, 0, -1, 0, 1, 0, 0, 2, -2, 0, 0, 1, 0, -1]
SWING = 0.18


@dataclass(frozen=True)
class SyllableBeatSpec:
    fid: str
    bpm: float
    seed: int


SPECS = (
    SyllableBeatSpec("s01", 90.0, 4101),
    SyllableBeatSpec("s02", 100.0, 4102),
    SyllableBeatSpec("s03", 120.0, 4103),
    SyllableBeatSpec("s04", 140.0, 4104),
)


def _env(n: int, attack_s: float = 0.005) -> np.ndarray:
    t = np.arange(n) / SR
    return np.minimum(t / attack_s, 1.0) * np.exp(-t / 0.09)


def render_fixture(spec: SyllableBeatSpec) -> tuple[np.ndarray, dict[str, object]]:
    rng = np.random.default_rng(spec.seed)
    bar_s = 4.0 * 60.0 / spec.bpm
    step_s = bar_s / 16.0
    total_s = BARS * bar_s
    pcm = np.zeros(int(total_s * SR), dtype=np.float64)
    syllables: list[dict[str, float]] = []
    kicks: list[float] = []
    snares: list[float] = []

    def add(start_s: float, sig: np.ndarray) -> None:
        i0 = int(round(start_s * SR))
        i1 = min(len(pcm), i0 + len(sig))
        if i1 > i0:
            pcm[i0:i1] += sig[: i1 - i0]

    def swung_step(bar: int, step: int) -> float:
        t = (bar * 16 + step) * step_s
        if step % 2 == 1:
            t += SWING * step_s
        return t

    for bar in range(BARS):
        root = PROG[bar % 4]
        # Bass root: sine eighth notes under the bar.
        for step in range(0, 16, 2):
            seg = np.arange(int(0.9 * step_s * 2 * SR)) / SR
            f0 = 440.0 * 2 ** ((root - 69) / 12)
            add(swung_step(bar, step), 0.35 * np.sin(2 * np.pi * f0 * seg) * np.exp(-seg / 0.18))
        # Drums.
        for step in (0, 4, 8, 12):
            t0 = swung_step(bar, step)
            seg = np.arange(int(0.12 * SR)) / SR
            freq = 46.0 + 82.0 * np.exp(-seg / 0.024)
            phase = np.cumsum(freq) / SR
            add(t0, 0.8 * np.sin(2 * np.pi * phase) * np.exp(-seg / 0.045))
            kicks.append(t0)
        for step in (4, 12):
            t0 = swung_step(bar, step)
            seg_len = int(0.08 * SR)
            add(t0, 0.5 * rng.standard_normal(seg_len) * np.exp(-np.arange(seg_len) / SR / 0.03))
            snares.append(t0)
        for step in range(0, 16, 2):
            seg_len = int(0.03 * SR)
            add(
                swung_step(bar, step),
                0.15 * rng.standard_normal(seg_len) * np.exp(-np.arange(seg_len) / SR / 0.012),
            )
        # Vocal syllables: 8 per bar on even steps, monotone + inflections.
        for k in range(8):
            step = k * 2
            t0 = swung_step(bar, step)
            dur_s = float(rng.uniform(0.06, 0.14))
            base = 57 + INFLECTIONS[(bar * 8 + k) % len(INFLECTIONS)]
            end_off = INFLECTIONS[(bar * 8 + k + 1) % len(INFLECTIONS)]
            velocity = float(rng.uniform(0.4, 1.0))
            n = int(dur_s * SR)
            tt = np.arange(n) / SR
            # Glide from this syllable's inflection to the next within the note.
            start_off = base - 57
            glide = start_off + (end_off - start_off) * (tt / max(dur_s, 1e-9))
            f0_t = 440.0 * 2 ** ((57 + glide - 69) / 12)
            phase = np.cumsum(f0_t) / SR
            sig = np.zeros(n)
            for harm, amp in ((1, 1.0), (2, 0.5), (3, 0.25), (4, 0.12)):
                sig += amp * np.sin(2 * np.pi * harm * phase)
            add(t0, 0.5 * velocity * sig * _env(n))
            syllables.append(
                {
                    "start": round(t0, 4),
                    "duration": round(dur_s, 4),
                    "midi_start": float(base),
                    "midi_end": float(57 + end_off),
                    "velocity": round(velocity, 4),
                }
            )
    pcm = np.clip(pcm, -0.95, 0.95)
    gt: dict[str, object] = {
        "bpm": spec.bpm,
        "duration_s": total_s,
        "syllables": syllables,
        "kicks": [round(t, 4) for t in kicks],
        "snares": [round(t, 4) for t in snares],
    }
    return pcm, gt


def main() -> int:
    out_dir = bench_dir() / "syllable-beat-fixtures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        pcm, gt = render_fixture(spec)
        wav_path = out_dir / f"{spec.fid}.wav"
        with wave.open(str(wav_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SR)
            wav.writeframes((pcm * 32767).astype("<i2").tobytes())
        (out_dir / f"{spec.fid}.gt.json").write_text(json.dumps(gt, indent=1), encoding="utf-8")
        print(f"{spec.fid}: {wav_path} ({gt['duration_s']}s, {len(gt['syllables'])} syllables)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
