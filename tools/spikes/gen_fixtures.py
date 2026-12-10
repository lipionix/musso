"""Generate the 10 synthetic benchmark fixtures (P0.2, #3) in-code, deterministically.

Audio (WAV) + ground-truth JSON are written to $MUSSO_CACHE_DIR/bench-fixtures/
(fallback $XDG_CACHE_HOME/musso/bench-fixtures) — local cache only, never committed.
Same seeds -> identical sha256 on rerun. No reference audio, no external files.

Run: uv run python tools/spikes/gen_fixtures.py
"""

import hashlib
import json
import os
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 22050
BARS = 8
MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]
MAJOR_PROG = [0, 7, -3, 5]  # I V vi IV (root offsets in semitones)
MINOR_PROG = [0, -4, 3, -2]  # i VI III VII


@dataclass(frozen=True)
class Spec:
    fid: str
    bpm: float
    tonic: str
    tonic_midi: int
    mode: str  # "major" | "minor"
    style: str  # "vocal-like" | "instrumental"
    wave_kind: str  # "harmonic" | "sine" | "pulse"
    seed: int
    drift: bool = False
    # Melody density (V2b held-out, #55). "standard" keeps the P0.2
    # fixtures byte-identical; held-out specs use "sparse" / "dense".
    texture: str = "standard"


# Per-8th-slot melody rest probability by texture (melody_bars).
TEXTURE_SKIP = {"sparse": 0.55, "standard": 0.25, "dense": 0.05}


SPECS = [
    Spec("f01", 94, "C", 60, "major", "vocal-like", "harmonic", 1101),
    Spec("f02", 100, "A", 57, "minor", "instrumental", "sine", 1102),
    Spec("f03", 120, "G", 55, "major", "instrumental", "pulse", 1103),
    Spec("f04", 126, "F", 53, "major", "vocal-like", "harmonic", 1104),
    Spec("f05", 140, "D", 50, "minor", "instrumental", "pulse", 1105),
    Spec("f06", 90, "E", 52, "minor", "vocal-like", "harmonic", 1106),
    Spec("f07", 105, "Bb", 58, "major", "instrumental", "sine", 1107),
    Spec("f08", 112, "C", 60, "minor", "vocal-like", "harmonic", 1108),
    Spec("f09", 132, "G", 55, "minor", "instrumental", "pulse", 1109),
    Spec("f10", 84, "A", 57, "major", "vocal-like", "harmonic", 1110, drift=True),
]


def bench_dir() -> Path:
    override = os.environ.get("MUSSO_CACHE_DIR")
    if override:
        return Path(override) / "bench-fixtures"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "musso" / "bench-fixtures"


def beat_times(spec: Spec) -> list[float]:
    """Cumulative beat boundary times; drift fixture stretches intervals linearly."""
    count = BARS * 4 + 1
    times = [0.0]
    for i in range(count - 1):
        factor = 0.94 + 0.12 * (i / (count - 2)) if spec.drift else 1.0
        times.append(times[-1] + (60.0 / spec.bpm) * factor)
    return times


def time_at(beats: list[float], beat: float) -> float:
    whole = int(beat)
    if whole >= len(beats) - 1:
        return beats[-1]
    frac = beat - whole
    return beats[whole] + frac * (beats[whole + 1] - beats[whole])


def bass_midi(root: int) -> int:
    midi = root
    while midi < 36:
        midi += 12
    while midi > 47:
        midi -= 12
    return midi


def melody_bars(spec: Spec) -> list[list[tuple[float, float, int]]]:
    """Per-bar (beat_offset, duration_beats, midi); bars 6-7 repeat the hook (bars 4-5)."""
    if spec.texture not in TEXTURE_SKIP:
        raise ValueError(f"texture: need one of {sorted(TEXTURE_SKIP)}, got {spec.texture!r}")
    skip_p = TEXTURE_SKIP[spec.texture]
    rng = np.random.default_rng(spec.seed)
    scale = MAJOR if spec.mode == "major" else MINOR
    degree = 7
    bars: list[list[tuple[float, float, int]]] = []
    for _ in range(BARS):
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
    bars[6] = list(bars[4])
    bars[7] = list(bars[5])
    return bars


def synth_tone(freq: float, n: int, kind: str) -> np.ndarray:
    t = np.arange(n) / SAMPLE_RATE
    phase = 2 * np.pi * freq * t
    if kind == "sine":
        tone = np.sin(phase)
    elif kind == "pulse":
        tone = np.where((t * freq) % 1.0 < 0.25, 1.0, -0.33)
    else:  # harmonic (vocal-like stack)
        tone = sum(np.sin(k * phase) / k**1.3 for k in range(1, 7))
        tone = tone / np.max(np.abs(tone))
    envelope = np.ones(n)
    attack = max(
        1, min(n // 4, int(0.08 * SAMPLE_RATE) if kind == "harmonic" else int(0.01 * n) + 1)
    )
    release = max(1, int(0.15 * n))
    envelope[:attack] = np.linspace(0.0, 1.0, attack)
    envelope[-release:] *= np.linspace(1.0, 0.0, release)
    return tone * envelope


def render(spec: Spec) -> tuple[np.ndarray, list[float], list[dict]]:
    beats = beat_times(spec)
    total_s = beats[-1]
    audio = np.zeros(int(round(total_s * SAMPLE_RATE)))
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
    for bar in range(BARS):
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


def main() -> int:
    out_dir = bench_dir()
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
        ground_truth = {
            "id": spec.fid,
            "bpm": spec.bpm,
            "tonic": spec.tonic,
            "mode": spec.mode,
            "style": spec.style,
            "wave": spec.wave_kind,
            "seed": spec.seed,
            "texture": spec.texture,
            "tempo_drift": spec.drift,
            "duration_s": round(beats[-1], 6),
            "hook_interval_s": [round(beats[16], 6), round(beats[24], 6)],
            "notes": notes,
        }
        (out_dir / f"{spec.fid}.json").write_text(
            json.dumps(ground_truth, indent=1, sort_keys=True) + "\n"
        )
        sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()
        print(f"{spec.fid} bpm={spec.bpm:g} notes={len(notes)} sha256={sha}")
    print(f"wrote {len(SPECS)} fixtures to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
