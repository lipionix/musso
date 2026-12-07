"""V0 temporary preview; replace by R1-R4 (issue #106).

Audible vertical slice only: decode -> coarse analysis -> tonic -> segment
-> tempo -> transcription -> a crude 4-bar preview. No sidecar writes, no
seam, no loudness meter, no hiss, no collection. This module is deliberately
throwaway; R1-R4 own the real plan/render path and will delete it.
"""

import math
import os
import sys
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np

from musso.analysis import (
    CoarseAnalysis,
    SegmentCandidate,
    analyze_coarse,
    analyze_tonic_tuning,
    chosen_segment,
    estimate_tempo_from_pcm,
    segment_candidates,
)
from musso.decode import decode_once
from musso.synth import bitcrush, exp_decay, midi_hz, pulse, tri4
from musso.transcription import NoteEvent, postprocess, transcribe

SR = 22050
PREVIEW_MIN_S = 8.0
PREVIEW_MAX_S = 16.0
FALLBACK_SEGMENT_S = 24.0
WHOLE_FILE_MAX_S = 32.0
TARGET_PEAK = 0.7
PAD_THIRD = 0.65
PAD_PULSE = 0.14
PAD_GAIN = 0.6
LEAD_TRI = 0.22
LEAD_PULSE = 0.56
LEAD_GAIN = 0.55
LEAD_ATTACK_S = 0.008
LEAD_SPAN_S = 0.25
BITCRUSH_BITS = 10
FADE_S = 0.015
BREATH_GAP_S = 0.25

_PITCH_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_MAJOR_STEPS = (0, 2, 4, 5, 7, 9, 11)
_MINOR_STEPS = (0, 2, 3, 5, 7, 8, 10)
# Diatonic scale-degree indices (0-based) starting on the tonic: I-vi-IV-V
# for major, i-VI-III-VII for natural minor.
_MAJOR_DEGREES = (0, 5, 3, 4)
_MINOR_DEGREES = (0, 5, 2, 6)


class PreviewError(Exception):
    """Refusal or runtime failure the CLI reports without a traceback."""


@dataclass(frozen=True)
class SegmentChoice:
    """Chosen source span for the preview, plus how it was chosen."""

    start_s: float
    end_s: float
    reason: str


def _repeat_count(loop_s: float) -> int:
    """Smallest repetition count that reaches 8 s, never beyond 16 s."""
    count = max(1, math.ceil(PREVIEW_MIN_S / loop_s - 1e-9))
    while count > 1 and count * loop_s > PREVIEW_MAX_S + 1e-9:
        count -= 1
    return count


def _choose_segment(analysis: CoarseAnalysis, duration_s: float) -> SegmentChoice:
    if duration_s < WHOLE_FILE_MAX_S:
        return SegmentChoice(0.0, duration_s, "whole file (<32 s)")
    candidate: SegmentCandidate | None = chosen_segment(segment_candidates(analysis))
    if candidate is None:
        return SegmentChoice(
            0.0, min(FALLBACK_SEGMENT_S, duration_s), "segment search empty; first 24 s"
        )
    return SegmentChoice(candidate.start_s, candidate.end_s, "A2 rank-1 candidate")


def _chord_midis(tonic_pc: int, mode: str) -> tuple[tuple[int, ...], ...]:
    steps = _MINOR_STEPS if mode == "minor" else _MAJOR_STEPS
    degrees = _MINOR_DEGREES if mode == "minor" else _MAJOR_DEGREES
    tonic_midi = 45 + (tonic_pc - 45) % 12
    chords: list[tuple[int, ...]] = []
    for degree in degrees:
        chord = tuple(
            tonic_midi + steps[(degree + interval) % 7] + 12 * ((degree + interval) // 7)
            for interval in (0, 2, 4)
        )
        chords.append(chord)
    return tuple(chords)


def _render_pad(chords: Sequence[tuple[int, ...]], bar_s: float) -> np.ndarray:
    bar_samples = int(round(bar_s * SR))
    pad = np.zeros(bar_samples * len(chords), dtype=np.float64)
    for index, chord in enumerate(chords):
        t = np.arange(bar_samples, dtype=np.float64) / SR
        bar = np.zeros(bar_samples, dtype=np.float64)
        for voice_index, midi in enumerate(chord):
            phase = midi_hz(midi) * t
            bar += tri4(phase) * PAD_THIRD
            if voice_index > 0:  # pulse skipped on the root (DESIGN pad)
                bar += pulse(phase, 0.25) * PAD_PULSE
        bar /= float(len(chord))
        fade = min(int(round(FADE_S * SR)), bar_samples // 2)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade)
            bar[:fade] *= ramp
            bar[-fade:] *= ramp[::-1]
        pad[index * bar_samples : (index + 1) * bar_samples] = bar
    return pad


def _lead_voice(notes: Sequence[NoteEvent], total_samples: int) -> np.ndarray:
    lead = np.zeros(total_samples, dtype=np.float64)
    for note in notes:
        start = int(round(note.start * SR))
        if start >= total_samples:
            continue
        span = max(note.duration, 0.0) + LEAD_SPAN_S
        count = min(int(round(span * SR)), total_samples - start)
        if count <= 0:
            continue
        t = np.arange(count, dtype=np.float64) / SR
        phase = midi_hz(note.midi) * t
        attack = np.clip(t / LEAD_ATTACK_S, 0.0, 1.0)
        decay = exp_decay(np.maximum(t - LEAD_ATTACK_S, 0.0), max(0.22, note.duration * 0.85))
        envelope = attack * decay
        voice = (pulse(phase, 0.25) * LEAD_PULSE + tri4(phase) * LEAD_TRI) * envelope
        lead[start : start + count] += voice
    return lead


def _tile_melody(
    notes: Sequence[NoteEvent], phrase_len_s: float, total_s: float
) -> list[NoteEvent]:
    period_s = max(phrase_len_s, 0.0) + BREATH_GAP_S
    tiled: list[NoteEvent] = []
    offset_s = 0.0
    while offset_s < total_s - 1e-9:
        for note in notes:
            start = offset_s + note.start
            if start >= total_s - 1e-9:
                break
            tiled.append(
                NoteEvent(
                    start=start,
                    duration=min(note.duration, total_s - start),
                    midi=note.midi,
                    confidence=note.confidence,
                )
            )
        offset_s += period_s
    return tiled


def _arpeggio(chords: Sequence[tuple[int, ...]], bar_s: float, total_s: float) -> list[NoteEvent]:
    step_s = bar_s / 8.0
    pattern = (0, 1, 2, 1)
    notes: list[NoteEvent] = []
    index = 0
    moment_s = 0.0
    while moment_s < total_s - 1e-9:
        chord = chords[int(moment_s / bar_s) % len(chords)]
        midi = chord[pattern[index % len(pattern)]] + 12
        notes.append(
            NoteEvent(
                start=moment_s,
                duration=min(step_s * 0.9, total_s - moment_s),
                midi=midi,
                confidence=1.0,
            )
        )
        moment_s += step_s
        index += 1
    return notes


def _write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    try:
        with wave.open(str(tmp), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SR)
            wav.writeframes(pcm.tobytes())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def run_preview(
    input_path: str,
    output_path: str,
    *,
    force: bool = False,
    report: TextIO | None = None,
) -> Path:
    """Render the V0 preview and return the written path.

    Raises :class:`PreviewError` on refusal or a pipeline failure; the CLI
    maps it to exit 1 without a traceback.
    """
    stream = sys.stderr if report is None else report

    def say(line: str) -> None:
        print(line, file=stream)

    target = Path(output_path)
    if target.exists() and not force:
        raise PreviewError(f"output exists: {target} (use -f to overwrite)")

    say("musso v0 preview (not a loop; replaced by R1-R4)")
    try:
        decoded = decode_once(input_path)
    except Exception as exc:  # decode refusals are already user-facing
        raise PreviewError(str(exc)) from exc
    say(f"input: {decoded.path}")
    say(f"pcm: {decoded.pcm_hash[:16]}... {decoded.duration_s:.2f} s at {decoded.sample_rate} Hz")

    coarse = analyze_coarse(decoded.pcm, sample_rate=decoded.sample_rate)
    key = analyze_tonic_tuning(coarse)
    if key.tonic.tonic_pc is None:
        tonic_pc = 0
        mode = "major"
        say("tonic: undetermined; assuming C major")
    else:
        tonic_pc = key.tonic.tonic_pc
        mode = key.tonic.mode if key.tonic.mode in ("major", "minor") else "major"
        tuning = "unknown" if key.tuning_cents is None else f"{key.tuning_cents:+.1f} cents"
        say(f"tonic: {_PITCH_NAMES[tonic_pc]} {mode} (tuning {tuning})")

    segment = _choose_segment(coarse, decoded.duration_s)
    say(f"segment: {segment.start_s:.2f}-{segment.end_s:.2f} s ({segment.reason})")

    tempo = estimate_tempo_from_pcm(
        decoded.pcm,
        start_s=segment.start_s,
        end_s=segment.end_s,
        sample_rate=decoded.sample_rate,
    )
    bar_s = 4.0 * 60.0 / tempo.tempo_bpm
    say(
        f"tempo: {tempo.tempo_bpm:.1f} bpm, bar {bar_s:.2f} s, "
        f"unit {tempo.unit_bars} bars, phase {tempo.bar_phase_s:.3f} s"
    )

    start_sample = int(round(segment.start_s * SR))
    end_sample = int(round(segment.end_s * SR))
    chunk = decoded.pcm[start_sample:end_sample]
    transcription = transcribe(chunk, SR)
    melody: tuple[NoteEvent, ...] | None = None
    phrase_len_s = 0.0
    if transcription is not None and transcription.notes:
        processed = postprocess(
            transcription.notes,
            bar_period_s=bar_s,
            bar_phase_s=tempo.bar_phase_s,
        )
        melody = processed.notes
        phrase_len_s = processed.phrase_len_s
    note_count = 0 if transcription is None else len(transcription.notes)
    lead_source = "transcribed melody" if melody else "deterministic arpeggio fallback"
    say(f"transcription: {note_count} notes; lead: {lead_source}")

    chords = _chord_midis(tonic_pc, mode)
    loop_s = 4.0 * bar_s
    repeats = _repeat_count(loop_s)
    pad = np.tile(_render_pad(chords, bar_s), repeats)
    total_samples = min(pad.shape[0], int(round(PREVIEW_MAX_S * SR)))
    pad = pad[:total_samples]
    total_s = total_samples / SR
    say(f"loop: {repeats} x 4 bars = {total_s:.2f} s, progression {len(chords)} chords")

    if melody:
        lead = _lead_voice(_tile_melody(melody, phrase_len_s, total_s), total_samples)
    else:
        lead = _lead_voice(_arpeggio(chords, bar_s, total_s), total_samples)
    mix = pad * PAD_GAIN + lead * LEAD_GAIN
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.0:
        mix *= TARGET_PEAK / peak
    out = np.clip(bitcrush(mix, BITCRUSH_BITS), -1.0, 1.0)
    _write_wav(target, out)

    rms = float(np.sqrt(np.mean(np.square(out)))) if out.size else 0.0
    say(f"level: peak {float(np.max(np.abs(out))):.3f} FS, rms {rms:.3f} FS")
    say(f"output: {target}")
    return target
