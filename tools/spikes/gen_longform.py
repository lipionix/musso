"""Generate >=32 s synthetic fixtures for the long-form hook calibration (#158).

Sibling of ``gen_fixtures.py`` (P0.2, #3): same synth primitives, imported
from there. The P0.2/V2/V2b suites are all <32 s, so production A2 always
took the C-11 whole-file branch and the hook gate was waived at V6
(0/10 + 0/48, DECISIONS #60) without ever measuring the >=32 s search
regime real tracks live in. These fixtures fix that measurement gap:

- 32 bars total (verse 8 / hook 8 / verse 8 / hook repeat 8) at every
  spec bpm, so duration is 55-86 s (>=32 s always) and the GT hook is
  the first 8-bar hook occurrence (13.7-21.3 s, inside the 8-32 s
  A2 candidate range). The repeat is an exact copy of the hook bars.
- Deterministic seeds 3101-3110 (disjoint from 1101-1110 / 2101-2148),
  spec variety mirrors the P0.2 cells (bpm x mode x style x wave).
- Audio + ground-truth JSON go to ``<bench_dir>/longform-fixtures``
  (local cache only, never committed), same GT keys as gen_fixtures
  plus ``bars``.

Run: ``uv run python tools/spikes/gen_longform.py``
Measure: ``uv run python tools/spikes/bench_longform.py``
"""

import hashlib
import json
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_fixtures import (  # noqa: E402
    MAJOR,
    MAJOR_PROG,
    MINOR,
    MINOR_PROG,
    SAMPLE_RATE,
    TEXTURE_SKIP,
    bass_midi,
    bench_dir,
    synth_tone,
    time_at,
)

LONG_BARS = 32
HOOK_START_BAR = 8
HOOK_BARS = 8
HOOK_REPEAT_BAR = 24


@dataclass(frozen=True)
class LongSpec:
    fid: str
    bpm: float
    tonic: str
    tonic_midi: int
    mode: str  # "major" | "minor"
    style: str  # "vocal-like" | "instrumental"
    wave_kind: str  # "harmonic" | "sine" | "pulse"
    seed: int
    texture: str = "standard"


SPECS_L = [
    LongSpec("L01", 94, "C", 60, "major", "vocal-like", "harmonic", 3101),
    LongSpec("L02", 100, "A", 57, "minor", "instrumental", "sine", 3102),
    LongSpec("L03", 120, "G", 55, "major", "instrumental", "pulse", 3103),
    LongSpec("L04", 126, "F", 53, "major", "vocal-like", "harmonic", 3104),
    LongSpec("L05", 140, "D", 50, "minor", "instrumental", "pulse", 3105),
    LongSpec("L06", 90, "E", 52, "minor", "vocal-like", "harmonic", 3106),
    LongSpec("L07", 105, "Bb", 58, "major", "instrumental", "sine", 3107),
    LongSpec("L08", 112, "C", 60, "minor", "vocal-like", "harmonic", 3108),
    LongSpec("L09", 132, "G", 55, "minor", "instrumental", "pulse", 3109),
    LongSpec("L10", 98, "A", 57, "major", "vocal-like", "harmonic", 3110),
]


def longform_dir() -> Path:
    return bench_dir() / "longform-fixtures"


def beat_times(spec: LongSpec) -> list[float]:
    """Cumulative beat boundary times over LONG_BARS bars (no drift)."""
    times = [0.0]
    for _ in range(LONG_BARS * 4):
        times.append(times[-1] + 60.0 / spec.bpm)
    return times


def melody_bars(spec: LongSpec) -> list[list[tuple[float, float, int]]]:
    """Per-bar (beat_offset, duration_beats, midi) over LONG_BARS bars.

    Same random-walk generator as gen_fixtures.melody_bars, then the
    last 8 bars are replaced by an exact copy of the hook bars
    (bars 8-15 repeated at bars 24-31) — the recurrence A2 must find.
    """
    if spec.texture not in TEXTURE_SKIP:
        raise ValueError(f"texture: need one of {sorted(TEXTURE_SKIP)}, got {spec.texture!r}")
    skip_p = TEXTURE_SKIP[spec.texture]
    rng = np.random.default_rng(spec.seed)
    scale = MAJOR if spec.mode == "major" else MINOR
    degree = 7
    bars: list[list[tuple[float, float, int]]] = []
    for _ in range(LONG_BARS):
        events: list[tuple[float, float, int]] = []
        slot = 0
        while slot < 8:
            if rng.random() < skip_p:
                slot += 1
                continue
            length = 1 if rng.random() < 0.7 else 2
            length = min(length, 8 - slot)
            midi = spec.tonic_midi + scale[degree % 7] + 12 * (degree // 7)
            events.append((slot * 0.5, length * 0.5, midi))
            slot += length
            degree = int(np.clip(degree + int(rng.integers(-2, 3)), 0, 14))
        bars.append(events)
    for offset in range(HOOK_BARS):
        bars[HOOK_REPEAT_BAR + offset] = list(bars[HOOK_START_BAR + offset])
    return bars


def render(spec: LongSpec) -> tuple[np.ndarray, list[float], list[dict]]:
    """Synthesize one long fixture: bass + melody + beat click (as gen_fixtures)."""
    beats = beat_times(spec)
    audio = np.zeros(int(round(beats[-1] * SAMPLE_RATE)))
    notes: list[dict] = []

    def place(start_s: float, end_s: float, midi: int, kind: str, gain: float) -> None:
        freq = 440.0 * 2 ** ((midi - 69) / 12)
        i0 = int(round(start_s * SAMPLE_RATE))
        i1 = min(len(audio), int(round(end_s * SAMPLE_RATE)))
        if i1 <= i0:
            return
        audio[i0:i1] += gain * synth_tone(freq, i1 - i0, kind)
        notes.append({"start_s": round(start_s, 6), "end_s": round(end_s, 6), "midi": int(midi)})

    prog = MAJOR_PROG if spec.mode == "major" else MINOR_PROG
    for bar in range(LONG_BARS):
        root = bass_midi(spec.tonic_midi - 24 + prog[bar % 4])
        for beat_off, dur, midi in (
            (0.0, 0.9, root),
            (2.0, 0.9, root),
            (3.0, 0.9, root if bar % 2 else root + 7),
        ):
            place(
                time_at(beats, bar * 4 + beat_off),
                time_at(beats, bar * 4 + beat_off + dur),
                midi,
                "sine",
                0.35,
            )
    for bar, events in enumerate(melody_bars(spec)):
        for off, dur, midi in events:
            place(
                time_at(beats, bar * 4 + off),
                time_at(beats, bar * 4 + off + dur),
                midi,
                spec.wave_kind,
                0.5,
            )

    click_n = int(0.03 * SAMPLE_RATE)
    click_t = np.arange(click_n) / SAMPLE_RATE
    for index, beat_s in enumerate(beats[:-1]):
        freq, gain = (1200.0, 0.30) if index % 4 == 0 else (1800.0, 0.18)
        i0 = int(round(beat_s * SAMPLE_RATE))
        burst = gain * np.sin(2 * np.pi * freq * click_t) * np.exp(-click_t * 120)
        audio[i0 : i0 + click_n] += burst[: len(audio) - i0]

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio *= 0.89 / peak
    notes.sort(key=lambda item: (item["start_s"], item["midi"]))
    return audio, beats, notes


def ground_truth(spec: LongSpec, beats: list[float], notes: list[dict]) -> dict:
    hook_start = beats[HOOK_START_BAR * 4]
    hook_end = beats[(HOOK_START_BAR + HOOK_BARS) * 4]
    return {
        "id": spec.fid,
        "bpm": spec.bpm,
        "tonic": spec.tonic,
        "mode": spec.mode,
        "style": spec.style,
        "wave": spec.wave_kind,
        "seed": spec.seed,
        "texture": spec.texture,
        "tempo_drift": False,
        "bars": LONG_BARS,
        "duration_s": round(beats[-1], 6),
        "hook_interval_s": [round(hook_start, 6), round(hook_end, 6)],
        "notes": notes,
    }


def write_fixtures(out_dir: Path) -> list[str]:
    """Write every long fixture (WAV + GT JSON) to ``out_dir``; return clip ids."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for spec in SPECS_L:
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
        print(f"{spec.fid} bpm={spec.bpm:g} dur={beats[-1]:.1f}s sha256={sha}")
        written.append(spec.fid)
    return written


def main() -> int:
    out_dir = longform_dir()
    written = write_fixtures(out_dir)
    print(f"wrote {len(written)} fixtures to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
