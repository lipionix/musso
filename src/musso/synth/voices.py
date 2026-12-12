"""S5 voices (issue #35): pad, VINYL lead, bass, bells, hiss bus.

Every recipe constant carries its DESIGN.md provenance: ``synth-spec
<section>`` for frozen Synth-section values, ``musso-cleanup:`` where
DESIGN leaves a choice unpinned and this module pins it (the choice is
named at the constant/helper, never silent):

- lead pulse ``duty`` is not numeric in DESIGN Hook lead; ``0.25`` reuses
  the Pad pulse duty, and LP ``dutyIdx`` is read as that duty (no duty
  table exists in DESIGN/repo);
- lead echo ``step`` = median IOI of the input notes (DESIGN names
  "+1.5 steps" without defining a step; echo IOI gating is carried
  post-v1 in DESIGN, so no gating is applied to the lead echo — the
  explicit v1 default frozen at V6/#60);
- bass envelope reuses the lead gated shape (DESIGN pins no bass
  envelope); bass LP ``zi`` is carried in ``state.lp_zi["bass"]``
  (the frozen ``LP_BUSES`` has no bass bus, so the key is created
  on first use and dropped by ``SynthState.reset``);
- bell echo suppression keys on IOI to the *next* onset and the echo
  restarts the bell envelope at its delay (DESIGN pins delay/gain only);
- hiss seed derivation is pinned here (frozen at V6/#60):
  ``splitmix64(SEED_NS, schedule_seed)`` via schedule's
  frozen NS/step -- never a shared-fixed seed across tracks.

Voices render isolated blocks into float64 arrays. ``SynthState.t_samples``
is the caller's render clock: voices read it (wow phase anchor) but never
advance it -- S6 threads it between blocks. LP ``zi`` (pad/lead/bell/
hiss), the hiss LFSR and pad phases live in the state and carry across
calls. Outputs are pre-crush; bitcrush stays S6/render's job.
"""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from musso.schedule import PERC_KINDS, SEED_NS, PercEvent, splitmix64
from musso.synth.primitives import (
    BELL_LP_HZ,
    HISS_LP_HZ,
    PAD_LP_HZ,
    SynthState,
    apply_lp,
    exp_decay,
    integrated_phase,
    midi_hz,
    pulse,
    tri4,
    wow_at_samples,
)
from musso.transcription import NoteEvent

F64 = NDArray[np.float64]

# --- Pad (synth-spec Pad) ---------------------------------------------------
PAD_TRI_GAIN = 0.65  # synth-spec Pad: tri4*0.65
PAD_PULSE_GAIN = 0.14  # synth-spec Pad: pulse(0.25)*0.14, skipped on root
PAD_PULSE_DUTY = 0.25  # synth-spec Pad: pulse(0.25)
PAD_LP_GAIN = 0.78  # synth-spec Pad: LP 780 Hz *0.78 (780 = PAD_LP_HZ, primitives)
PAD_MORPH_S = 1.0  # synth-spec Pad: crossfade the last 1.0 s, cos/sin weights
PAD_PHASE_WEIGHT_MIN = 0.001  # synth-spec Pad: phases advance only while weight >0.001

# --- Hook lead / VINYL recipe (synth-spec Hook lead) ------------------------
LEAD_PULSE_GAIN = 0.56  # synth-spec Hook lead: pulse(duty)*0.56
LEAD_TRI_GAIN = 0.22  # synth-spec Hook lead: tri4*0.22
LEAD_PULSE_DUTY = 0.25  # musso-cleanup: duty unpinned in DESIGN; Pad duty reused
LEAD_ATTACK_S = 0.008  # synth-spec Hook lead: attack 8 ms
LEAD_DECAY_TAU_MIN_S = 0.22  # synth-spec Hook lead: tau = max(0.22, dur*0.85)
LEAD_DECAY_DUR_FRAC = 0.85  # synth-spec Hook lead: dur*0.85
LEAD_RELEASE_TAU_S = 0.075  # synth-spec Hook lead: release tau 0.075
LEAD_SPAN_EXTRA_S = 0.25  # synth-spec Hook lead: span dur+0.25 s
LEAD_LP_BASE_HZ = 2200.0  # synth-spec Hook lead: LP (2200 - 300*dutyIdx)
LEAD_LP_PER_DUTY_HZ = 300.0  # synth-spec Hook lead: 300*dutyIdx (dutyIdx==duty, musso-cleanup)
LEAD_LP_GAIN = 0.6  # synth-spec Hook lead: *(0.6) in the frozen table
LEAD_ECHO_GAIN = 0.16  # synth-spec Hook lead: echo pulse-only *0.16
LEAD_ECHO_TAU_S = 0.14  # synth-spec Hook lead: echo tau 0.14
LEAD_ECHO_STEP_FACTOR = (
    1.5  # synth-spec Hook lead: echo +1.5 steps (step = median IOI, musso-cleanup)
)
# Lead darkness (synth-spec Lead darkness): schedule field narrowed by S5.
LEAD_DARKNESS_MIN = 0.3  # synth-spec Lead darkness: field in [0.3..1.0]
LEAD_DARKNESS_MAX = 1.0  # synth-spec Lead darkness: field in [0.3..1.0]
LEAD_DARKNESS_DEFAULT = 0.6  # synth-spec Lead darkness: default 0.6 (schedule.lead_darkness, #29)

# --- Bass (synth-spec Bass; vinyl bass under the pad) -----------------------
BASS_TRI_GAIN = 0.65  # synth-spec Bass: tri4*0.65
BASS_HARM_GAIN = 0.16  # synth-spec Bass: tri4(1.5f)*0.16
BASS_HARM_MULT = 1.5  # synth-spec Bass: 1.5f harmonic
BASS_LP_HZ = 440.0  # synth-spec Bass: LP 440 Hz (no LP gain pinned -> x1.0)

# --- Bells, generic/L1 tier only (synth-spec Bells) -------------------------
BELL_TRI_GAIN = 0.7  # synth-spec Bells: tri4*0.7
BELL_PULSE_GAIN = 0.2  # synth-spec Bells: pulse(0.125)*0.2
BELL_PULSE_DUTY = 0.125  # synth-spec Bells: pulse(0.125)
BELL_ATTACK_S = 0.015  # synth-spec Bells: attack 15 ms
BELL_TAU_S = 0.42  # synth-spec Bells: tau 0.42
BELL_SPAN_S = 1.8  # synth-spec Bells: span 1.8 s
BELL_ECHO_DELAY_S = 0.45  # synth-spec Bells: echo +0.45 s
BELL_ECHO_GAIN = 0.28  # synth-spec Bells: echo tri-only *0.28
BELL_LP_GAIN = 0.65  # synth-spec Bells: LP 1800 Hz *0.65 (1800 = BELL_LP_HZ, primitives)
BELL_ECHO_MIN_IOI_S = 0.9  # synth-spec Bells: echo suppressed when IOI <0.9 s

# --- Hiss bus (synth-spec Hiss) ---------------------------------------------
HISS_CLOCK_HZ = 7500.0  # synth-spec Hiss: LFSR15 clocked 7500 Hz (mode 15 in SynthState)
HISS_GAIN = 0.025  # synth-spec Hiss: LP 2400 *0.025 (2400 = HISS_LP_HZ, primitives)
# Post-v1 source-cue hiss drift depth (DESIGN sketched +-22%; wired here as
# the starter pin, applied only when a schedule sets hiss_drift_depth > 0
# via render_range — direct render_hiss calls stay undrifted by default).
HISS_DRIFT_DEPTH = 0.22

# --- Percussion bus (post-v1 source-cue; recipes adapted from the griptape
# vinyl drum formulas, MIT / same author) -----------------------------------
PERC_ATTACK_S = 0.002
PERC_LOW_SPAN_S = 0.14
PERC_LOW_F_END_HZ = 46.0
PERC_LOW_F_SWEEP_HZ = 82.0
PERC_LOW_SWEEP_TAU_S = 0.024
PERC_LOW_TAU_S = 0.045
PERC_LOW_GAIN = 0.55
PERC_MID_SPAN_S = 0.10
PERC_MID_NOISE_HZ = 8200.0
PERC_MID_NOISE_GAIN = 0.28
PERC_MID_BODY_HZ = 185.0
PERC_MID_BODY_GAIN = 0.15
PERC_MID_TAU_S = 0.03
PERC_MID_LP_HZ = 3000.0
PERC_HIGH_SPAN_S = 0.06
# Softer hat recipe (#174 listening feedback: the 13000 Hz / LP7500 /
# gain-0.30 tick was sharp and cut through the texture).
PERC_HIGH_NOISE_HZ = 9000.0
PERC_HIGH_GAIN = 0.14
PERC_HIGH_TAU_S = 0.012
PERC_HIGH_LP_HZ = 5500.0
PERC_SPAN_S = {"low": PERC_LOW_SPAN_S, "mid": PERC_MID_SPAN_S, "high": PERC_HIGH_SPAN_S}


def _check_gain(gain: float) -> float:
    if isinstance(gain, bool) or not math.isfinite(gain) or gain < 0.0:
        raise ValueError(f"gain: must be a finite number >= 0, got {gain!r}")
    return float(gain)


def _check_notes(notes: Sequence[NoteEvent]) -> list[NoteEvent]:
    out: list[NoteEvent] = []
    for i, n in enumerate(notes):
        for field_name, value in (("start", n.start), ("duration", n.duration)):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
                raise ValueError(f"notes[{i}].{field_name}: must be finite and >= 0, got {value!r}")
        if isinstance(n.midi, bool) or not isinstance(n.midi, int) or not 0 <= n.midi <= 127:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"notes[{i}].midi: must be an int in [0, 127], got {n.midi!r}")
        if (
            isinstance(n.velocity, bool)
            or not math.isfinite(n.velocity)
            or not 0.0 <= n.velocity <= 1.0
        ):
            raise ValueError(f"notes[{i}].velocity: must be in [0, 1], got {n.velocity!r}")
        for bend_name, bend_value in (
            ("bend_start_st", n.bend_start_st),
            ("bend_end_st", n.bend_end_st),
        ):
            if (
                isinstance(bend_value, bool)
                or not math.isfinite(bend_value)
                or not -12.0 <= bend_value <= 12.0
            ):
                raise ValueError(
                    f"notes[{i}].{bend_name}: must be in [-12, 12], got {bend_value!r}"
                )
        out.append(n)
    return sorted(out, key=lambda n: (n.start, n.midi))


def _check_darkness(darkness: float) -> float:
    if (
        isinstance(darkness, bool)
        or not math.isfinite(darkness)
        or not LEAD_DARKNESS_MIN <= darkness <= LEAD_DARKNESS_MAX
    ):
        raise ValueError(
            f"darkness: must be in [{LEAD_DARKNESS_MIN}, {LEAD_DARKNESS_MAX}], got {darkness!r}"
        )
    return float(darkness)


def _check_total(total_samples: int) -> int:
    if isinstance(total_samples, bool) or not isinstance(total_samples, int) or total_samples < 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"total_samples: must be an int >= 0, got {total_samples!r}")
    return total_samples


def _attack_decay(t: F64, attack_s: float, tau_s: float) -> F64:
    """Linear attack ramp then exponential decay from the attack point."""
    attack = np.clip(t / attack_s, 0.0, 1.0)
    return attack * exp_decay(np.maximum(t - attack_s, 0.0), tau_s)


def _gated_envelope(
    t: F64, dur_s: float, attack_s: float, tau_decay: float, release_tau: float
) -> F64:
    """Attack + gated decay while the note is on; release tail after ``dur_s``.

    musso-cleanup: release is continuous from the envelope value at
    ``dur_s`` (DESIGN pins the release tau, not the boundary rule; a
    discontinuous restart would click).
    """
    during = _attack_decay(t, attack_s, tau_decay)
    at_dur = min(dur_s / attack_s, 1.0) * math.exp(-max(dur_s - attack_s, 0.0) / tau_decay)
    after = at_dur * exp_decay(np.maximum(t - dur_s, 0.0), release_tau)
    return np.where(t <= dur_s, during, after)


def _check_start_sample(start_sample: int) -> int:
    if isinstance(start_sample, bool) or not isinstance(start_sample, int) or start_sample < 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"start_sample: must be an int >= 0, got {start_sample!r}")
    return start_sample


def _note_phases(
    state: SynthState,
    first_sample: int,
    count: int,
    hz: float,
    *,
    origin_clock: int,
    anchor_sample: int | None = None,
) -> F64:
    """Cumsum-equivalent phases (closed form, primitives) at schedule samples.

    musso-cleanup: cumsum phase for all voices (DESIGN Primitives). The
    wow integral is anchored at schedule sample ``anchor_sample`` (default
    ``first_sample``) so a delayed echo continues the note's phase.
    ``origin_clock`` is the wow clock at schedule sample 0
    (``state.t_samples - start_sample`` for a windowed block), so phases
    are pure functions of absolute position: whole and split renders
    agree bit-for-bit (issue #33 closed form).
    """
    sr = float(state.sr)
    abs_start = origin_clock + first_sample
    anchor = abs_start if anchor_sample is None else origin_clock + anchor_sample
    return integrated_phase(abs_start + np.arange(count), hz, sr, phase0=0.0, start=anchor)


def _bend_cycles(t: F64, hz0: float, bend_start_st: float, bend_end_st: float, dur_s: float) -> F64:
    """Phase cycles at note-local times ``t`` (seconds) for a linear
    semitone glide from ``bend_start_st`` to ``bend_end_st`` (relative
    to ``hz0``) over ``dur_s``, holding the end bend afterwards.

    Closed-form integral of ``hz0 * 2**((a + k t)/12)``; wow is ignored
    inside glided notes (its +-0.6% wobble is inaudible on a percussive
    syllable and the closed form keeps split renders exact: phase is a
    pure function of note-local time).
    """
    tt = np.maximum(np.asarray(t, dtype=np.float64), 0.0)
    slope = (bend_end_st - bend_start_st) / dur_s if dur_s > 0.0 else 0.0
    c = math.log(2.0) * slope / 12.0
    f_start = hz0 * (2.0 ** (bend_start_st / 12.0))
    if abs(c) < 1e-12:
        during = f_start * tt
        dur_cycles = f_start * max(dur_s, 0.0)
    else:
        during = f_start * (np.exp(c * tt) - 1.0) / c
        dur_cycles = f_start * (math.exp(c * max(dur_s, 0.0)) - 1.0) / c
    f_end = hz0 * (2.0 ** (bend_end_st / 12.0))
    after = dur_cycles + f_end * np.maximum(tt - dur_s, 0.0)
    return np.asarray(np.where(tt <= dur_s, during, after), dtype=np.float64)  # pyright: ignore[reportUnknownArgumentType]


def _window_overlap(onset: int, span: int, lo: int, hi: int) -> tuple[int, int]:
    """``[onset, onset+span)`` intersected with window ``[lo, hi)`` (schedule samples)."""
    return max(onset, lo), min(onset + span, hi)


def _span_samples(seconds: float, sr: float) -> int:
    return int(round(seconds * sr))


# --- Pad --------------------------------------------------------------------


def render_pad(
    state: SynthState,
    chords: Sequence[Sequence[int]],
    *,
    slot_samples: int,
    gain: float = 1.0,
) -> F64:
    """Pad for ``chords`` (root first per chord), one slot each.

    Raw voice per note: ``tri4*0.65 + pulse(0.25)*0.14`` with the pulse
    skipped on the root, averaged over the chord's notes (synth-spec
    Pad), then LP 780 Hz *0.78 via ``state.lp("pad", ...)``. The last
    1.0 s of each slot preceding a next chord morphs with cos/sin
    weights; per source, phases (``state.pad_phases``, keyed by MIDI)
    advance only while that source's weight exceeds 0.001. Phase
    increments are wow-modulated cumsum steps (musso-cleanup: cumsum
    phase, DESIGN Primitives). ``gain`` is the schedule pad gain.
    """
    gain = _check_gain(gain)
    if isinstance(slot_samples, bool) or not isinstance(slot_samples, int) or slot_samples <= 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"slot_samples: must be a positive int, got {slot_samples!r}")
    if not chords:
        raise ValueError("chords: must be non-empty")
    checked: list[tuple[int, ...]] = []
    for ci, chord in enumerate(chords):
        if not chord:
            raise ValueError(f"chords[{ci}]: must be non-empty")
        for mi, midi in enumerate(chord):
            if isinstance(midi, bool) or not isinstance(midi, int) or not 0 <= midi <= 127:  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError(f"chords[{ci}][{mi}]: must be an int in [0, 127], got {midi!r}")
        if len(set(chord)) != len(chord):
            raise ValueError(f"chords[{ci}]: duplicate MIDI notes")
        checked.append(tuple(chord))

    sr = float(state.sr)
    morph = min(_span_samples(PAD_MORPH_S, sr), slot_samples)
    total = slot_samples * len(checked)
    raw = np.zeros(total, dtype=np.float64)
    phases: dict[int, float] = dict(state.pad_phases)

    def trajectory(
        midi: int, active: NDArray[np.bool_], offset: int, count: int
    ) -> tuple[F64, float]:
        phase0 = phases.get(midi, 0.0)
        wow = wow_at_samples(state.t_samples + offset + np.arange(count), sr)
        # musso-cleanup: cumsum phase; advance only on active samples.
        active_inc = np.where(active, float(midi_hz(midi)) * wow / sr, 0.0)
        return phase0 + (np.cumsum(active_inc) - active_inc), phase0 + float(np.sum(active_inc))

    def add_source(
        chord: tuple[int, ...],
        weights: F64,
        offset: int,
        shared: dict[int, tuple[F64, float]] | None = None,
    ) -> None:
        seg = raw[offset : offset + weights.size]
        for voice_idx, midi in enumerate(chord):
            if shared is not None:
                phase = shared[midi][0]
            else:
                phase, phases[midi] = trajectory(
                    midi, weights > PAD_PHASE_WEIGHT_MIN, offset, weights.size
                )
            voice = tri4(phase) * PAD_TRI_GAIN
            if voice_idx > 0:  # pulse skipped on the root (synth-spec Pad)
                voice = voice + pulse(phase, PAD_PULSE_DUTY) * PAD_PULSE_GAIN
            seg += weights * voice / float(len(chord))  # averaged over notes (synth-spec Pad)

    for slot_idx, chord in enumerate(checked):
        base = slot_idx * slot_samples
        has_next = slot_idx + 1 < len(checked)
        morph_n = morph if has_next else 0
        main_n = slot_samples - morph_n
        if main_n > 0:
            add_source(chord, np.ones(main_n, dtype=np.float64), base)
        if morph_n > 0:
            nxt = checked[slot_idx + 1]
            # musso-cleanup: weights sampled at segment midpoints. A MIDI
            # present in both chords shares one morph trajectory (active
            # while either source's weight clears the floor) so its phase
            # never double-advances; disjoint midis follow their source.
            progress = (np.arange(morph_n, dtype=np.float64) + 0.5) / morph_n
            w_old = np.cos(0.5 * np.pi * progress)
            w_new = np.sin(0.5 * np.pi * progress)
            shared: dict[int, tuple[F64, float]] = {}
            for midi in dict.fromkeys((*chord, *nxt)):
                masks: list[NDArray[np.bool_]] = []
                if midi in chord:
                    masks.append(w_old > PAD_PHASE_WEIGHT_MIN)
                if midi in nxt:
                    masks.append(w_new > PAD_PHASE_WEIGHT_MIN)
                active: NDArray[np.bool_] = masks[0] if len(masks) == 1 else (masks[0] | masks[1])
                shared[midi] = trajectory(midi, active, base + main_n, morph_n)
            add_source(chord, w_old, base + main_n, shared)
            add_source(nxt, w_new, base + main_n, shared)
            for midi, (_phase, end_phase) in shared.items():
                phases[midi] = end_phase

    state.pad_phases = phases
    return state.lp("pad", raw, PAD_LP_HZ) * PAD_LP_GAIN * gain


# --- Lead (hook melody voices only; bells never carry the hook) ---------


def render_lead(
    state: SynthState,
    notes: Sequence[NoteEvent],
    *,
    total_samples: int,
    darkness: float = LEAD_DARKNESS_DEFAULT,
    gain: float = 1.0,
    start_sample: int = 0,
    duty: float = LEAD_PULSE_DUTY,
) -> F64:
    """VINYL lead (synth-spec Hook lead): ``pulse(duty)*0.56 + tri4*0.22``,
    attack 8 ms, gated decay ``tau = max(0.22, dur*0.85)``, release tau
    0.075, span ``dur+0.25`` s, pulse-only echo ``+1.5 steps`` *0.16 with
    tau 0.14, through LP ``(2200-300*duty)*darkness`` at *0.6 (no drums).

    ``darkness`` is ``schedule.lead_darkness`` narrowed to [0.3..1.0]
    (synth-spec Lead darkness). musso-cleanup: echo step = median IOI of
    ``notes`` (no echo with fewer than 2 distinct onsets) and the echo
    restarts an attack/decay envelope at its onset over the note span.

    ``start_sample`` (musso-cleanup, issue #36): this block covers
    schedule samples ``[start_sample, start_sample+total_samples)``;
    note onsets/spans/echoes are schedule-local, so a note straddling
    the block start contributes its continuation (envelope/phase at
    note-local position) and the result is the matching slice of the
    whole render. ``state.t_samples`` is the wow clock at the block
    start. Default 0 reproduces the pre-#36 isolated render exactly.
    """
    darkness = _check_darkness(darkness)
    gain = _check_gain(gain)
    total_samples = _check_total(total_samples)
    start_sample = _check_start_sample(start_sample)
    if float(duty) not in (0.125, 0.25, 0.5):
        raise ValueError(f"duty: must be one of (0.125, 0.25, 0.5), got {duty!r}")
    ordered = _check_notes(notes)
    sr = float(state.sr)
    fc = (LEAD_LP_BASE_HZ - LEAD_LP_PER_DUTY_HZ * float(duty)) * darkness
    origin_clock = state.t_samples - start_sample
    win_lo, win_hi = start_sample, start_sample + total_samples

    diffs = np.diff([n.start for n in ordered]) if len(ordered) > 1 else np.empty(0)
    positive = diffs[diffs > 0.0]
    echo_delay_s = LEAD_ECHO_STEP_FACTOR * float(np.median(positive)) if positive.size else None

    raw = np.zeros(total_samples, dtype=np.float64)
    for note in ordered:
        onset = _span_samples(note.start, sr)
        span = _span_samples(note.duration + LEAD_SPAN_EXTRA_S, sr)
        seg_lo, seg_hi = _window_overlap(onset, span, win_lo, win_hi)
        count = seg_hi - seg_lo
        if count > 0:
            t = (np.arange(seg_lo, seg_hi, dtype=np.float64) - onset) / sr
            if note.bend_start_st != 0.0 or note.bend_end_st != 0.0:
                phase = _bend_cycles(
                    t,
                    float(midi_hz(note.midi)),
                    note.bend_start_st,
                    note.bend_end_st,
                    note.duration,
                )
            else:
                phase = _note_phases(
                    state,
                    seg_lo,
                    count,
                    float(midi_hz(note.midi)),
                    origin_clock=origin_clock,
                    anchor_sample=onset,
                )
            tau = max(LEAD_DECAY_TAU_MIN_S, note.duration * LEAD_DECAY_DUR_FRAC)
            env = _gated_envelope(t, note.duration, LEAD_ATTACK_S, tau, LEAD_RELEASE_TAU_S)
            raw[seg_lo - win_lo : seg_hi - win_lo] += (
                (pulse(phase, float(duty)) * LEAD_PULSE_GAIN + tri4(phase) * LEAD_TRI_GAIN)
                * env
                * note.velocity
            )
        # Echo is independent of the main segment: it can extend into a
        # window the note's own span no longer reaches.
        if echo_delay_s is not None:
            echo_onset = onset + _span_samples(echo_delay_s, sr)
            echo_lo, echo_hi = _window_overlap(echo_onset, span, win_lo, win_hi)
            echo_count = echo_hi - echo_lo
            if echo_count > 0:
                echo_t = (np.arange(echo_lo, echo_hi, dtype=np.float64) - echo_onset) / sr
                if note.bend_start_st != 0.0 or note.bend_end_st != 0.0:
                    echo_phase = _bend_cycles(
                        echo_delay_s + echo_t,
                        float(midi_hz(note.midi)),
                        note.bend_start_st,
                        note.bend_end_st,
                        note.duration,
                    )
                else:
                    echo_phase = _note_phases(
                        state,
                        echo_lo,
                        echo_count,
                        float(midi_hz(note.midi)),
                        origin_clock=origin_clock,
                        anchor_sample=onset,
                    )
                echo_env = _attack_decay(echo_t, LEAD_ATTACK_S, LEAD_ECHO_TAU_S)
                raw[echo_lo - win_lo : echo_hi - win_lo] += (
                    pulse(echo_phase, float(duty)) * LEAD_ECHO_GAIN * echo_env * note.velocity
                )
    return state.lp("lead", raw, fc) * LEAD_LP_GAIN * gain


# --- Bass (optional transcribed bassline, vinyl bass voice) ---------------


def render_bass(
    state: SynthState,
    notes: Sequence[NoteEvent],
    *,
    total_samples: int,
    gain: float = 1.0,
    start_sample: int = 0,
) -> F64:
    """Bass: ``tri4*0.65 + tri4(1.5f)*0.16`` through LP 440 Hz (synth-spec
    Bass; no LP gain pinned, so x1.0).

    musso-cleanup: DESIGN pins no bass envelope, so the lead gated shape
    (attack/decay/release/span constants) is reused. The LP ``zi`` is
    carried in ``state.lp_zi["bass"]`` (created on first use, dropped by
    ``reset``) because the frozen ``LP_BUSES`` has no bass bus and
    ``SynthState.lp`` must reject unknown buses; a first call on a fresh
    state therefore matches the pre-#36 stateless render exactly.
    ``start_sample`` windows the block as in :func:`render_lead`.
    """
    gain = _check_gain(gain)
    total_samples = _check_total(total_samples)
    start_sample = _check_start_sample(start_sample)
    ordered = _check_notes(notes)
    sr = float(state.sr)
    origin_clock = state.t_samples - start_sample
    win_lo, win_hi = start_sample, start_sample + total_samples
    raw = np.zeros(total_samples, dtype=np.float64)
    for note in ordered:
        onset = _span_samples(note.start, sr)
        span = _span_samples(note.duration + LEAD_SPAN_EXTRA_S, sr)
        seg_lo, seg_hi = _window_overlap(onset, span, win_lo, win_hi)
        count = seg_hi - seg_lo
        if count <= 0:
            continue
        t = (np.arange(seg_lo, seg_hi, dtype=np.float64) - onset) / sr
        if note.bend_start_st != 0.0 or note.bend_end_st != 0.0:
            phase = _bend_cycles(
                t,
                float(midi_hz(note.midi)),
                note.bend_start_st,
                note.bend_end_st,
                note.duration,
            )
        else:
            phase = _note_phases(
                state,
                seg_lo,
                count,
                float(midi_hz(note.midi)),
                origin_clock=origin_clock,
                anchor_sample=onset,
            )
        tau = max(LEAD_DECAY_TAU_MIN_S, note.duration * LEAD_DECAY_DUR_FRAC)
        env = _gated_envelope(t, note.duration, LEAD_ATTACK_S, tau, LEAD_RELEASE_TAU_S)
        raw[seg_lo - win_lo : seg_hi - win_lo] += (
            (tri4(phase) * BASS_TRI_GAIN + tri4(phase * BASS_HARM_MULT) * BASS_HARM_GAIN)
            * env
            * note.velocity
        )
    zi = state.lp_zi.get("bass", np.zeros(1, dtype=np.float64))
    y, zi_out = apply_lp(raw, BASS_LP_HZ, sr, zi)
    state.lp_zi["bass"] = zi_out
    return y * gain


# --- Bells (generic/L1 tier only) ------------------------------------------


def _bell_echo_allowed(next_ioi_s: float | None) -> bool:
    """Echo unless the next onset is closer than the frozen IOI floor.

    musso-cleanup: "IOI" read as onset-to-next-onset (the echo lands
    0.45 s after onset, inside the next note when IOI is short).
    """
    return next_ioi_s is None or next_ioi_s >= BELL_ECHO_MIN_IOI_S  # synth-spec Bells: <0.9 s


def render_bell(
    state: SynthState,
    notes: Sequence[NoteEvent],
    *,
    total_samples: int,
    gain: float = 1.0,
    start_sample: int = 0,
    amps: Sequence[float] | None = None,
) -> F64:
    """Ambient bell (synth-spec Bells): ``tri4*0.7 + pulse(0.125)*0.2``,
    attack 15 ms, tau 0.42, span 1.8 s, tri-only echo +0.45 s *0.28,
    through LP 1800 Hz *0.65. Echo suppressed when the IOI to the next
    onset is <0.9 s. The hook melody never uses this voice (08 H1).

    musso-cleanup: the echo restarts the bell envelope at +0.45 s and is
    truncated at the note's 1.8 s span. ``start_sample`` windows the
    block as in :func:`render_lead`. Additive R3 parameter (issue
    #45): ``amps`` gives a per-note amplitude aligned with ``notes``
    as passed (before the internal sort); each bell and its echo are
    scaled by it. ``amps=None`` (the default) scales every note by
    exactly 1.0, reproducing the pre-#45 render bit-identically.
    """
    gain = _check_gain(gain)
    total_samples = _check_total(total_samples)
    start_sample = _check_start_sample(start_sample)
    ordered = _check_notes(notes)
    if amps is None:
        note_amps = [1.0] * len(ordered)
    else:
        amp_values = list(amps)
        if len(amp_values) != len(notes):
            raise ValueError(
                f"amps: expected {len(notes)} values (one per note), got {len(amp_values)}"
            )
        for i, amp in enumerate(amp_values):
            if isinstance(amp, bool) or not math.isfinite(amp) or amp < 0.0:  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError(f"amps[{i}]: must be a finite number >= 0, got {amp!r}")
        order = sorted(range(len(notes)), key=lambda i: (notes[i].start, notes[i].midi))
        note_amps = [float(amp_values[i]) for i in order]
    sr = float(state.sr)
    origin_clock = state.t_samples - start_sample
    win_lo, win_hi = start_sample, start_sample + total_samples
    span = _span_samples(BELL_SPAN_S, sr)
    raw = np.zeros(total_samples, dtype=np.float64)
    for idx, note in enumerate(ordered):
        onset = _span_samples(note.start, sr)
        seg_lo, seg_hi = _window_overlap(onset, span, win_lo, win_hi)
        count = seg_hi - seg_lo
        if count <= 0:
            continue
        t = (np.arange(seg_lo, seg_hi, dtype=np.float64) - onset) / sr
        phase = _note_phases(
            state,
            seg_lo,
            count,
            float(midi_hz(note.midi)),
            origin_clock=origin_clock,
            anchor_sample=onset,
        )
        env = _attack_decay(t, BELL_ATTACK_S, BELL_TAU_S)
        raw[seg_lo - win_lo : seg_hi - win_lo] += (
            (tri4(phase) * BELL_TRI_GAIN + pulse(phase, BELL_PULSE_DUTY) * BELL_PULSE_GAIN)
            * env
            * note_amps[idx]
        )
        next_ioi = ordered[idx + 1].start - note.start if idx + 1 < len(ordered) else None
        if _bell_echo_allowed(next_ioi):
            echo_onset = onset + _span_samples(BELL_ECHO_DELAY_S, sr)
            # Echo truncated at the note's span end (onset+span), not echo_onset+span.
            echo_lo = max(echo_onset, win_lo)
            echo_hi = min(onset + span, win_hi)
            echo_count = echo_hi - echo_lo
            if echo_count > 0:
                echo_t = (np.arange(echo_lo, echo_hi, dtype=np.float64) - echo_onset) / sr
                echo_phase = _note_phases(
                    state,
                    echo_lo,
                    echo_count,
                    float(midi_hz(note.midi)),
                    origin_clock=origin_clock,
                    anchor_sample=onset,
                )
                echo_env = _attack_decay(echo_t, BELL_ATTACK_S, BELL_TAU_S)
                raw[echo_lo - win_lo : echo_hi - win_lo] += (
                    tri4(echo_phase) * BELL_ECHO_GAIN * echo_env * note_amps[idx]
                )
    return state.lp("bell", raw, BELL_LP_HZ) * BELL_LP_GAIN * gain


# --- Hiss bus ---------------------------------------------------------------


def _check_perc_events(events: Sequence[PercEvent]) -> list[PercEvent]:
    out: list[PercEvent] = []
    for i, e in enumerate(events):
        if isinstance(e.start, bool) or not math.isfinite(e.start) or e.start < 0.0:
            raise ValueError(f"events[{i}].start: must be finite and >= 0, got {e.start!r}")
        if e.kind not in PERC_KINDS:
            raise ValueError(f"events[{i}].kind: must be one of {PERC_KINDS}, got {e.kind!r}")
        if (
            isinstance(e.velocity, bool)
            or not math.isfinite(e.velocity)
            or not 0.0 <= e.velocity <= 1.0
        ):
            raise ValueError(f"events[{i}].velocity: must be in [0, 1], got {e.velocity!r}")
        out.append(e)
    return sorted(out, key=lambda e: (e.start, e.kind))


def render_percussion(
    state: SynthState,
    events: Sequence[PercEvent],
    *,
    total_samples: int,
    gain: float = 1.0,
    start_sample: int = 0,
) -> F64:
    """Source-derived percussion cues by spectral band (post-v1 source-cue).

    Kinds are detection bands, not claimed drum identities: "low" is a
    pitch-dropping tri4 thump (128->46 Hz sweep), "mid" is clocked
    LFSR noise plus a 185 Hz tri4 body through LP 3000 Hz, "high" is
    clocked LFSR noise through LP 5500 Hz at reduced gain (#174).
    Each event's span truncates
    at the next same-kind onset (no same-kind overlap), noise streams
    are per-kind, and LP filtering runs over the whole window block —
    together these keep split renders sample-identical to whole
    renders under the threaded-state contract. ``velocity`` scales
    each event. LP zi for mid/high lives in ``state.lp_zi`` under
    ``perc_mid``/``perc_high`` (created on first use, dropped by
    ``reset``; the bass-bus precedent).
    """
    gain = _check_gain(gain)
    total_samples = _check_total(total_samples)
    start_sample = _check_start_sample(start_sample)
    ordered = _check_perc_events(events)
    sr = float(state.sr)
    win_lo, win_hi = start_sample, start_sample + total_samples
    low_raw = np.zeros(total_samples, dtype=np.float64)
    mid_raw = np.zeros(total_samples, dtype=np.float64)
    high_raw = np.zeros(total_samples, dtype=np.float64)
    for idx, event in enumerate(ordered):
        span_s = PERC_SPAN_S[event.kind]
        for later in ordered[idx + 1 :]:
            if later.kind == event.kind:
                span_s = min(span_s, later.start - event.start)
                break
        if span_s <= 0.0:
            continue
        onset = _span_samples(event.start, sr)
        span = _span_samples(span_s, sr)
        seg_lo, seg_hi = _window_overlap(onset, span, win_lo, win_hi)
        count = seg_hi - seg_lo
        if count <= 0:
            continue
        t = (np.arange(seg_lo, seg_hi, dtype=np.float64) - onset) / sr
        attack = np.clip(t / PERC_ATTACK_S, 0.0, 1.0)
        if event.kind == "low":
            cycles = PERC_LOW_F_END_HZ * t + PERC_LOW_F_SWEEP_HZ * PERC_LOW_SWEEP_TAU_S * (
                1.0 - np.exp(-t / PERC_LOW_SWEEP_TAU_S)
            )
            sig = tri4(cycles) * PERC_LOW_GAIN * exp_decay(t, PERC_LOW_TAU_S)
            target = low_raw
        elif event.kind == "mid":
            noise = state.perc_mid_lfsr_state.generate(count, PERC_MID_NOISE_HZ, sr)
            sig = (
                noise * PERC_MID_NOISE_GAIN + tri4(t * PERC_MID_BODY_HZ) * PERC_MID_BODY_GAIN
            ) * exp_decay(t, PERC_MID_TAU_S)
            target = mid_raw
        else:
            noise = state.perc_high_lfsr_state.generate(count, PERC_HIGH_NOISE_HZ, sr)
            sig = noise * PERC_HIGH_GAIN * exp_decay(t, PERC_HIGH_TAU_S)
            target = high_raw
        target[seg_lo - win_lo : seg_hi - win_lo] += sig * attack * event.velocity
    zi_mid = state.lp_zi.get("perc_mid", np.zeros(1, dtype=np.float64))
    mid_filt, zi_mid_out = apply_lp(mid_raw, PERC_MID_LP_HZ, sr, zi_mid)
    state.lp_zi["perc_mid"] = zi_mid_out
    zi_high = state.lp_zi.get("perc_high", np.zeros(1, dtype=np.float64))
    high_filt, zi_high_out = apply_lp(high_raw, PERC_HIGH_LP_HZ, sr, zi_high)
    state.lp_zi["perc_high"] = zi_high_out
    return (low_raw + mid_filt + high_filt) * gain


def hiss_seed(schedule_seed: int) -> int:
    """Derive the hiss LFSR seed from a schedule seed (never fixed/shared).

    musso-cleanup: DESIGN pins "seeded from the schedule seed"; pinned
    here as one splitmix64 step over the schedule's frozen ``SEED_NS``
    (#29), reusing ``musso.schedule`` (frozen at V6/#60).
    """
    if isinstance(schedule_seed, bool) or not isinstance(schedule_seed, int) or schedule_seed < 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"schedule_seed: must be an int >= 0, got {schedule_seed!r}")
    return splitmix64(SEED_NS, schedule_seed)


def render_hiss(
    state: SynthState,
    n_samples: int,
    *,
    gain: float = 1.0,
    drift_period_samples: float | None = None,
    drift_depth: float = 0.0,
) -> F64:
    """Hiss bus: state LFSR15 @7500 -> LP 2400 *0.025 (synth-spec Hiss),
    one continuous state-threaded stream. ``gain`` is the schedule hiss
    gain; the *0.025 recipe level always applies.

    Post-v1 drift: when ``drift_period_samples`` is given and
    ``drift_depth`` > 0, the bus gain is modulated by
    ``1 + depth*sin(2*pi*abs_sample/period)`` (absolute sample index
    from ``state.t_samples``, so split renders stay exact and a whole
    number of drift cycles per loop wraps seamlessly). Defaults
    (no period / depth 0) reproduce the pre-drift render exactly.
    """
    gain = _check_gain(gain)
    n_samples = _check_total(n_samples)
    if drift_depth < 0.0 or not math.isfinite(drift_depth):
        raise ValueError(f"drift_depth: must be finite and >= 0, got {drift_depth!r}")
    if drift_period_samples is not None and (
        not math.isfinite(drift_period_samples) or drift_period_samples <= 0.0
    ):
        raise ValueError(
            f"drift_period_samples: must be positive and finite, got {drift_period_samples!r}"
        )
    raw = state.lfsr_state.generate(n_samples, HISS_CLOCK_HZ, float(state.sr))
    out = state.lp("hiss", raw, HISS_LP_HZ) * HISS_GAIN * gain
    if drift_period_samples is not None and drift_depth > 0.0 and n_samples > 0:
        idx = state.t_samples + np.arange(n_samples, dtype=np.float64)
        env = 1.0 + drift_depth * np.sin(2.0 * math.pi * idx / drift_period_samples)
        out = out * env
    return out
