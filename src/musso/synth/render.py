"""S6 range-render core (issue #36): ``render_range`` + ``finalize``.

``render_range(schedule, state, t0, t1, gain_overrides=None)`` renders
schedule time ``[t0, t1)`` seconds (converted to absolute sample indices
at ``schedule.sr``) by mixing the S5 voices — pad from the schedule
slots, lead from ``melody``, bass from ``bassline``, hiss from the state
LFSR — at the schedule bus gains (any bus replaceable per call via
``gain_overrides``, e.g. ``{"hiss": 0.0}`` for the R2 bus-excluded
loudness measurement; the single mechanism, no separate bus path).
Note spans, echoes and pad morphs are computed from schedule-local
time, so a note straddling ``t0`` contributes its continuation; LP/LFSR/
wow/pad-phase state threads through the returned ``state_out`` (the
input state is never mutated). Rendering ``[0, t1)`` then ``[t1, t2)``
with the threaded state is sample-identical to rendering ``[0, t2)``
(the #36 invariance gate). ``finalize`` is the only post-crush step:
bitcrush-10 + clamp to int16; all gains are applied before it by the
caller (R-level rules).

Contract: ``state`` must be the state at ``t0`` — a fresh state with
``t0 == 0``, or the ``state_out`` of a render ending at ``t0`` — with
``state.sr == schedule.sr`` and its hiss LFSR seeded from the schedule
seed (``SynthState(seed=hiss_seed(schedule.seed), sr=schedule.sr)`` for
a standalone loop; collection renders thread one state across
schedules). ``trim_db``/``common_db`` are NOT applied here (pre-crush
caller gains, #43); ``transpose_st`` is applied at planning time (#42/
#47) to the loop-local notes; bells have no I1 schedule field yet (R3
placement, #45) so no bell bus is rendered; note spans are not wrapped
modulo a loop length (no I1 field carries it — wrap belongs to the S7
seam blend, #37).

musso-cleanup derivations (DESIGN leaves these unpinned; each is named
where it lives): pad bar duration and chord voicing (below), pad phases
as a sequential fold over wow increments (split-exact by construction),
and the int16 full-scale mapping in ``finalize``.
"""

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from musso.schedule import SegmentSchedule, Slot
from musso.synth.primitives import (
    PAD_LP_HZ,
    SynthState,
    bitcrush,
    js_round,
    midi_hz,
    pulse,
    tri4,
    wow_at_samples,
)
from musso.synth.voices import (
    PAD_LP_GAIN,
    PAD_MORPH_S,
    PAD_PHASE_WEIGHT_MIN,
    PAD_PULSE_DUTY,
    PAD_PULSE_GAIN,
    PAD_TRI_GAIN,
    render_bass,
    render_hiss,
    render_lead,
)

F64 = NDArray[np.float64]

# synth-spec S6/range-render (DESIGN §11 table, #36): finalize = bitcrush-10 + clamp only.
FINALIZE_BITS = 10
# musso-cleanup: int16 full-scale mapping (DESIGN pins bitcrush+clamp, not the int16 scale).
_INT16_FULL_SCALE = 32767  # musso-cleanup: int16 max positive level
_INT16_MIN = -32768  # musso-cleanup: int16 range low bound

_BUS_GAINS = ("pad", "lead", "bass", "hiss")  # schedule Gains bus fields (I1, #29)


def _check_seconds(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"{name}: must be a finite number, got {value!r}")
    if value < 0.0:
        raise ValueError(f"{name}: must be >= 0, got {value!r}")
    return float(value)


def _effective_gains(
    schedule: SegmentSchedule, gain_overrides: Mapping[str, float] | None
) -> dict[str, float]:
    gains = {bus: float(getattr(schedule.gains, bus)) for bus in _BUS_GAINS}
    if gain_overrides is None:
        return gains
    for key, value in gain_overrides.items():
        if key not in _BUS_GAINS:
            raise ValueError(f"gain_overrides.{key}: unknown bus, expected one of {_BUS_GAINS}")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))  # pyright: ignore[reportUnnecessaryIsInstance]
            or not math.isfinite(value)
            or value < 0.0
        ):
            raise ValueError(f"gain_overrides.{key}: must be a finite number >= 0, got {value!r}")
        gains[key] = float(value)
    return gains


def _bar_seconds(schedule: SegmentSchedule) -> float:
    """Pad bar duration in seconds.

    musso-cleanup: I1 freezes no tempo-in-seconds field (Tempo carries
    ``unit_bars``/``bar_phase_s`` only), so slots are assumed to tile
    the segment span: ``bar_s = segment_duration / total_slot_bars``
    with bar 0 at schedule time 0. Revisit when R1 (#42) pins how bar
    timing is stored in the schedule.
    """
    total_bars = max(slot.start_bar + slot.dur_bars for slot in schedule.slots)
    segment_s = schedule.segment.end_s - schedule.segment.start_s
    return segment_s / total_bars


def _slot_chord_midis(slot: Slot, index: int) -> tuple[int, ...]:
    """Chord MIDIs (root first) for one slot.

    musso-cleanup: DESIGN Pad pins voicing ranges (root 41-50, prefer
    45-50; upper voices 48-64) and a DP, but no penalty weights or
    quality vocabulary, so S6 pins a fixed window: root at the smallest
    MIDI >= 45 with the slot's pitch class (the preview tonic formula),
    triad intervals by quality family, 7th from extensions. Unknown
    quality/extension strings fail loud instead of guessing harmony.
    """
    root = 45 + (slot.root_pc - 45) % 12  # musso-cleanup: root window 45..56 (above)
    quality = slot.quality.strip()
    lowered = quality.lower()
    if "dim" in lowered:
        third, fifth, seventh = 3, 6, 10  # musso-cleanup: diminished triad + minor 7th
    elif "aug" in lowered or quality == "+":
        third, fifth, seventh = 4, 8, 10  # musso-cleanup: augmented triad + minor 7th
    elif lowered.startswith("maj") or quality == "M":
        third, fifth, seventh = 4, 7, 11  # musso-cleanup: major triad + major 7th
    elif lowered.startswith("m"):  # "min"/"minor"/"m...": minor family
        third, fifth, seventh = 3, 7, 10  # musso-cleanup: minor triad + minor 7th
    else:
        raise ValueError(
            f"slots[{index}].quality: unsupported quality {slot.quality!r} "
            "(expected major/minor family, dim or aug)"
        )
    notes = [root, root + third, root + fifth]
    for ext in slot.extensions:
        lowered_ext = ext.strip().lower()
        if lowered_ext == "7":
            notes.append(root + seventh)
        elif lowered_ext == "maj7":
            notes.append(root + 11)  # musso-cleanup: major 7th extension
        else:
            raise ValueError(
                f"slots[{index}].extensions: unsupported extension {ext!r} (expected '7' or 'maj7')"
            )
    return tuple(sorted(set(notes)))


def _render_pad_range(
    state: SynthState, schedule: SegmentSchedule, n0: int, n1: int, gain: float
) -> F64:
    """Pad over schedule samples ``[n0, n1)`` from the slot progression.

    Same recipe as :func:`musso.synth.voices.render_pad` (synth-spec
    Pad: tri4/pulse averaged over the chord, LP 780 Hz *0.78 via the
    state bus, cos/sin morph over the last 1.0 s before a contiguous
    next slot, phases advancing only while a source weight exceeds
    0.001), walked over the schedule's variable-duration slots and
    clipped to the window. musso-cleanup: phases are a sequential fold
    (``cumsum`` seeded with the carried phase) over per-sample wow
    increments, so a split render continues the exact addition
    sequence of the whole render.
    """
    sr = schedule.sr
    count = n1 - n0
    bar_s = _bar_seconds(schedule)

    def bar_sample(bar: int) -> int:
        return int(round(bar * bar_s * sr))

    ordered = sorted(enumerate(schedule.slots), key=lambda pair: pair[1].start_bar)
    intervals: list[tuple[int, int, tuple[int, ...]]] = [
        (
            bar_sample(slot.start_bar),
            bar_sample(slot.start_bar + slot.dur_bars),
            _slot_chord_midis(slot, index),
        )
        for index, slot in ordered
    ]

    # Sources: (lo, hi, chord, weights) in schedule samples, clipped to the window.
    sources: list[tuple[int, int, tuple[int, ...], F64]] = []
    for idx, (lo, hi, chord) in enumerate(intervals):
        has_next = idx + 1 < len(intervals) and intervals[idx + 1][0] == hi
        morph_n = min(int(round(PAD_MORPH_S * sr)), hi - lo) if has_next else 0
        main_hi = hi - morph_n
        if main_hi > lo:
            seg_lo, seg_hi = max(lo, n0), min(main_hi, n1)
            if seg_hi > seg_lo:
                sources.append((seg_lo, seg_hi, chord, np.ones(seg_hi - seg_lo, dtype=np.float64)))
        if morph_n > 0:
            morph_lo = hi - morph_n
            seg_lo, seg_hi = max(morph_lo, n0), min(hi, n1)
            if seg_hi > seg_lo:
                progress = (np.arange(seg_lo, seg_hi, dtype=np.float64) - morph_lo + 0.5) / morph_n
                sources.append((seg_lo, seg_hi, chord, np.cos(0.5 * np.pi * progress)))
                sources.append(
                    (
                        seg_lo,
                        seg_hi,
                        intervals[idx + 1][2],
                        np.sin(0.5 * np.pi * progress),
                    )
                )

    raw = np.zeros(count, dtype=np.float64)
    if not sources:
        return state.lp("pad", raw, PAD_LP_HZ) * PAD_LP_GAIN * gain

    origin_clock = state.t_samples - n0
    abs_indices = origin_clock + np.arange(n0, n1)
    midis = sorted({midi for _lo, _hi, chord, _w in sources for midi in chord})
    phases: dict[int, F64] = {}
    end_phases: dict[int, float] = {}
    for midi in midis:
        active = np.zeros(count, dtype=bool)
        for lo, hi, chord, weights in sources:
            if midi in chord:
                active[lo - n0 : hi - n0] |= weights > PAD_PHASE_WEIGHT_MIN
        inc = np.where(
            active, float(midi_hz(midi)) * wow_at_samples(abs_indices, float(sr)) / sr, 0.0
        )
        fold = np.cumsum(np.concatenate(([state.pad_phases.get(midi, 0.0)], inc)))
        phases[midi] = fold[:-1]
        end_phases[midi] = float(fold[-1])

    for lo, hi, chord, weights in sources:
        seg = raw[lo - n0 : hi - n0]
        for voice_idx, midi in enumerate(chord):
            phase = phases[midi][lo - n0 : hi - n0]
            voice = tri4(phase) * PAD_TRI_GAIN
            if voice_idx > 0:  # pulse skipped on the root (synth-spec Pad)
                voice = voice + pulse(phase, PAD_PULSE_DUTY) * PAD_PULSE_GAIN
            seg += weights * voice / float(len(chord))  # averaged over notes (synth-spec Pad)

    state.pad_phases.update(end_phases)
    return state.lp("pad", raw, PAD_LP_HZ) * PAD_LP_GAIN * gain


def render_range(
    schedule: SegmentSchedule,
    state: SynthState,
    t0: float,
    t1: float,
    gain_overrides: Mapping[str, float] | None = None,
) -> tuple[NDArray[np.float32], SynthState]:
    """Render schedule time ``[t0, t1)`` seconds -> ``(pcm_f32, state_out)``.

    Pre-crush mix (float32) of pad/lead/bass/hiss at the effective bus
    gains at absolute sample indices ``round(t0*sr) .. round(t1*sr)``
    (``sr = schedule.sr``); ``state_out`` is a clone of ``state``
    advanced by the rendered samples (input never mutated). See the
    module docstring for the state contract. Chunking is internal:
    any split of a range, rendered sequentially with the threaded
    state, is sample-identical to the whole render (issue #36 gate).
    """
    if state.sr != schedule.sr:
        raise ValueError(
            f"state.sr: schedule.sr is {schedule.sr}, state.sr is {state.sr}; "
            "render with a state carrying the schedule sample rate"
        )
    t0 = _check_seconds("t0", t0)
    t1 = _check_seconds("t1", t1)
    if t1 < t0:
        raise ValueError(f"t1: must be >= t0 ({t0}), got {t1}")
    gains = _effective_gains(schedule, gain_overrides)

    sr = schedule.sr
    n0, n1 = int(round(t0 * sr)), int(round(t1 * sr))
    if state.t_samples < n0:
        raise ValueError(
            f"state.t_samples: clock at {state.t_samples} is behind t0 sample {n0}; "
            "pass a fresh state for t0=0 or thread the state_out of the preceding range"
        )
    out = state.clone()
    count = n1 - n0
    if count == 0:
        return np.zeros(0, dtype=np.float32), out

    mix = _render_pad_range(out, schedule, n0, n1, gains["pad"])
    mix = mix + render_lead(
        out,
        schedule.melody if schedule.melody is not None else (),
        total_samples=count,
        darkness=schedule.lead_darkness,
        gain=gains["lead"],
        start_sample=n0,
    )
    mix = mix + render_bass(
        out,
        schedule.bassline if schedule.bassline is not None else (),
        total_samples=count,
        gain=gains["bass"],
        start_sample=n0,
    )
    mix = mix + render_hiss(out, count, gain=gains["hiss"])
    out.t_samples += count
    return np.asarray(mix, dtype=np.float32), out


def finalize(pcm: ArrayLike) -> NDArray[np.int16]:
    """Pre-crush float mix -> int16: bitcrush-10 + clamp ONLY (issue #36).

    All gains must already be applied by the caller (R-level rules);
    this function applies no gain, dither or limiting.
    """
    x = np.asarray(pcm, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("pcm: must be finite to finalize")
    crushed = bitcrush(x, FINALIZE_BITS)  # clamp to [-1, 1], then quantise (synth-spec)
    scaled = js_round(np.clip(crushed, -1.0, 1.0) * _INT16_FULL_SCALE)
    return np.clip(scaled, _INT16_MIN, _INT16_FULL_SCALE).astype(np.int16)


__all__ = ["FINALIZE_BITS", "finalize", "render_range"]
