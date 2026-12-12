"""S6 range-render core (issue #36) + S7 seam (issue #37):
``render_range``, ``finalize``, ``render_loop``/``apply_seam`` and the
seam metric (``seam_metrics``).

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

S7 seam (minimal M7 method, DESIGN Synth Seam; verbatim copying of the
old 80 ms post-crush crossfade is FORBIDDEN — it ghosts/repeats audio
and hides a time jump): ``render_loop`` renders ``len+xf`` samples with
states running (``len`` = ``schedule.loop_length_samples``, #42),
``apply_seam`` equal-power blends the tail segment ``[len, len+xf)``
into the head ``[0, xf)`` — tail weight ``cos`` falling from ~1, head
weight ``sin`` rising to ~1 — truncates to ``len`` and applies NO fade
to the loop tail itself (samples ``[xf, len)`` pass through untouched),
then ``seam_metrics`` scores the result with the one gate definition
reused by C2/R2/V3. Standalone loops (``render_loop``) and the master
wrap (``apply_seam`` over an extended master render, loop point =
master length) use the same blend. Note spans straddling ``len`` are
heard via the extended render folded into the head blend (no discard
at ``len``; span audio past ``len+xf`` is outside the loop by
definition of the method).

R2 single-track render (issue #43): ``render_track(schedule)`` resets
state per track and runs the full staging — hiss=0 variant render
measured with the S8 meter and normalised to ``TARGET_I_LUFS`` excl.
hiss, hiss component (full minus bus variant) rescaled to
``HISS_REL_RMS_DB`` re the normalised bus RMS times the schedule hiss
gain, schedule ``trim_db``/``common_db`` applied pre-crush, true-peak
anchored at ``TRUE_PEAK_CEILING_DBTP`` (tanh safety ceiling only when
the excess is within ``GR_MAX_DB``, linear attenuation instead beyond
that), THEN ``finalize``. The returned :class:`RenderedTrack` carries
the int16 loop plus every staging/metric figure (loudness before/
after, GR per the S8 definition, hiss level, seam metrics) and the
``HOOK_SKETCH_LABEL`` that every output carries.

Contract: ``state`` must be the state at ``t0`` — a fresh state with
``t0 == 0``, or the ``state_out`` of a render ending at ``t0`` — with
``state.sr == schedule.sr`` and its hiss LFSR seeded from the schedule
seed (``SynthState(seed=hiss_seed(schedule.seed), sr=schedule.sr)`` for
a standalone loop; collection renders thread one state across
schedules). ``trim_db``/``common_db`` are NOT applied here (pre-crush
caller gains, #43); ``transpose_st`` is applied at planning time (#42/
#47) to the loop-local notes; bells render only when the schedule
carries R3 ``bells`` (#45, chord-tone tier), on the lead bus gain
(I1 gains are frozen {pad, lead, bass, hiss}) with per-note amps
from each bell note's confidence, so schedules without bells render
bit-identically; ``render_range`` itself
renders schedule-local spans without loop wrapping — wrapping is the
S7 seam blend (``render_loop``/``apply_seam``, #37) over the loop
length carried by the schedule (#42).

C2 collection timeline (issue #48): ``render_master`` range-renders
each fitted track's schedule in sequence with ONE threaded
``SynthState`` (wow/LFSR/LP/pad phases continuous across joins),
seeded from the anchor (first master) track's schedule seed
(musso-cleanup: DESIGN pins "seeded from the schedule seed" for the
one continuous hiss stream; a collection has many seeds, so the
anchor's pins the master stream). Joins fall at track (loop)
boundaries: the outgoing track's effective schedule gains an appended
slot carrying the next track's first chord (segment span scaled to
keep the bar duration), so the ordinary 1 s pad morph (synth-spec
Pad) runs into the incoming chord and pad phases carry across the
boundary through the threaded state. Mode/key-distance joins (target
keys differ: mode change or tonic move) additionally dip the pad by
6 dB at the morph midpoint (pad isolated as full-minus-rest; the mix
is linear in bus gains and gain overrides do not affect state
evolution, so both renders share one state trajectory). Lead
(melody) notes with onsets <2 s before a join are dropped from the
effective master schedule (schedule-level gating; bells have no I1
note field yet (#36/#45), so bell gating is vacuous until R3 adds
one). Schedule ``trim_db + common_db`` gains are applied pre-crush
per track, ramping linearly in dB across the 1 s morph window into
the next track's gain (musso-cleanup: DESIGN pins "gain ramps"
without window/shape; C3 fills the trim values, C2 hardcodes no
no-trim semantics). The master wrap is treated as a join (last ->
first) for morph/gate/dip/ramp, and the loop point itself gets the
S7 method at master scale exactly as ``render_loop`` does per
track: the render is extended by xf by continuing the last track's
effective schedule past its loop end under the threaded state (its
appended wrap slot carries the first chord's pad into the tail;
gated lead is silent there), ``apply_seam`` blends/truncates.
``render_collection_loops`` renders
every planned track (INCLUDING ``fits: false`` outliers, which the
master excludes) through the R2 staging (``render_track``): state
reset per track, S7 seam, constant (unramped) trims. The master PCM
is pre-crush float32 (:func:`finalize` once, globally, by the caller;
C3 levelling re-renders with filled trims pre-crush).

C3 two-pass levelling (issue #49): :func:`level_master` pass-1 renders
the C2 master pre-crush float, measures per-track integrated LUFS/true
peak on the timeline slices, fills per-track ``trim_db`` (median-relative,
clamped) and one constant ``common_db`` (true-peak anchored, clamped) in
copied schedules, then pass-2 re-renders exactly that levelled plan — the
returned master is ``render_master(levelled_plan)`` bit-for-bit, so every
levelling gain is a schedule/render parameter applied pre-crush (C2 trim
ramps included) and :func:`finalize` still runs once, globally, by the
caller. No master limiter/tanh runs (issue #49); a true-peak safety
attenuation, when needed, is folded into ``common_db`` itself and
reported. Standalone loops in :func:`level_collection` are the R2 staging
over the same levelled schedules (same trims/common, constant not ramped;
their existing R2 tanh safety is the only waveshaper). The C3 boundary
gate asserted here is <=3 LU over 3 s windows per issue #49; the DESIGN
C-05 <=1.0 LU per-join step reading is report-only in v1 (reconciled at
V6/#60 as a waived gate, DESIGN appendix C3 row) — this module asserts
only the C3 gate.

musso-cleanup derivations (DESIGN leaves these unpinned; each is named
where it lives): pad bar duration and chord voicing (below), pad phases
as a sequential fold over wow increments (split-exact by construction),
and the int16 full-scale mapping in ``finalize``.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from statistics import median
from typing import TextIO

import numpy as np
from numpy.typing import ArrayLike, NDArray

from musso.loudness import (
    gain_reduction_db,
    integrated_lufs,
    measure_loudness,
    true_peak_dbfs,
)
from musso.plan import CollectionPlan, PlannedTrack
from musso.schedule import Key, SegmentSchedule, Slot, grid_label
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
    hiss_seed,
    render_bass,
    render_bell,
    render_hiss,
    render_lead,
    render_percussion,
)
from musso.transcription import NoteEvent

F64 = NDArray[np.float64]

# synth-spec S6/range-render (DESIGN §11 table, #36): finalize = bitcrush-10 + clamp only.
FINALIZE_BITS = 10
# A6 filename suffixes by rung (frozen table in musso.analysis.GRID_SUFFIXES,
# mirrored here import-light for RenderedTrack.filename_suffix, R3 #45).
_RUNG_FILENAME_SUFFIXES = {"L2": "", "L1": "-L1", "L0": "-L0"}

# musso-cleanup: int16 full-scale mapping (DESIGN pins bitcrush+clamp, not the int16 scale).
_INT16_FULL_SCALE = 32767  # musso-cleanup: int16 max positive level
_INT16_MIN = -32768  # musso-cleanup: int16 range low bound

# --- S7 seam (issue #37; DESIGN Synth Seam + Appendix S6-S11) -------------
SEAM_XF_S = 0.08  # synth-spec Seam: extend-and-blend width xf = 80 ms
SEAM_WRAP_HALF_S = 0.05  # synth-spec Seam: metric wrap window ±50 ms
SEAM_INTERNAL_WINDOW_S = 0.1  # synth-spec Seam: internal windows are 100 ms
SEAM_INTERNAL_PERCENTILE = 99.0  # synth-spec Seam: internal-window 99th pct (#37)
SEAM_MAX_SECOND_DIFF_FS = 1.0  # synth-spec Seam: (a) absolute ceiling 1.0 FS, starter (P0.8 owns)
SEAM_BAND_LO_HZ = 5000.0  # synth-spec Seam: metric band (b) low edge 5 kHz (#37)
SEAM_BAND_HI_HZ = 10000.0  # synth-spec Seam: metric band (b) high edge 10 kHz (#37)
SEAM_MAX_BAND_DBFS = -40.0  # synth-spec Seam: (b) ceiling -40 dBFS, starter (P0.8 owns)

_BUS_GAINS = (
    "pad",
    "lead",
    "bass",
    "hiss",
    "perc",
)  # schedule Gains bus fields (I1, #29; perc post-v1)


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

    Post-v1 source-cue (supersedes the #36 segment-tiling derivation):
    when the schedule carries ``tempo_bpm`` (R1 #42 made every planned
    schedule carry it), bar duration is tempo-true —
    ``240 / tempo_bpm`` — so chord slots, melody units and the loop
    length all share one bar grid. Hand-built legacy schedules
    without a bpm keep the #36 fallback: slots tile the segment span
    (``segment_duration / total_slot_bars``), bar 0 at schedule time 0.
    """
    bpm = schedule.tempo.tempo_bpm
    if bpm is not None and bpm > 0.0:
        return 240.0 / bpm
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

    Pre-crush mix (float32) of pad/lead/bass/hiss (plus bells on the
    lead bus when ``schedule.bells`` is present, R3 #45) at the
    effective bus gains at absolute sample indices ``round(t0*sr) .. round(t1*sr)``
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
        duty=schedule.lead_duty,
    )
    mix = mix + render_bass(
        out,
        schedule.bassline if schedule.bassline is not None else (),
        total_samples=count,
        gain=gains["bass"],
        start_sample=n0,
    )
    # R3 (#45) additive bell bus: only when bells are planned, so the
    # no-bells path above stays bit-identical (bell LP state untouched).
    if schedule.bells:
        mix = mix + render_bell(
            out,
            schedule.bells,
            total_samples=count,
            gain=gains["lead"],
            start_sample=n0,
            amps=[note.confidence for note in schedule.bells],
        )
    if schedule.percussion:
        mix = mix + render_percussion(
            out,
            schedule.percussion,
            total_samples=count,
            gain=gains["perc"],
            start_sample=n0,
        )
    drift_period: float | None = None
    if schedule.tempo.tempo_bpm is not None and schedule.hiss_drift_depth > 0.0:
        drift_period = schedule.hiss_drift_period_samples
    mix = mix + render_hiss(
        out,
        count,
        gain=gains["hiss"],
        drift_period_samples=drift_period,
        drift_depth=schedule.hiss_drift_depth,
    )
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


# --- S7 seam blend + loop render + seam metric (issue #37) ----------------


def _js_round_samples(seconds: float, sr: int) -> int:
    """JS-round (``floor(x + 0.5)``) a duration in seconds to samples.

    synth-spec Primitives: JS-rounding everywhere, never bankers rounding.
    """
    return int(math.floor(seconds * sr + 0.5))


def apply_seam(extended: ArrayLike, loop_len_samples: int, xf_samples: int) -> NDArray[np.float32]:
    """Extend-and-blend seam over an extended render (issue #37, M7).

    ``extended`` must hold at least ``loop_len_samples + xf_samples``
    samples rendered with states running past the loop point. The head
    ``[0, xf)`` is replaced by the equal-power blend of head and tail
    segment ``[loop_len, loop_len+xf)`` sampled at segment midpoints
    ``p = (i + 0.5) / xf``: ``sin(pi/2 * p) * head + cos(pi/2 * p) * tail``
    — the tail (true continuation past the loop point) starts at weight
    ~1, so the loop boundary continues the extended render, and the head
    reaches weight ~1 at ``xf``. Samples ``[xf, loop_len)`` pass through
    untouched (NO tail fade). Returns the first ``loop_len_samples`` as
    float32. Same method for standalone loops and the master wrap
    (master: extended master render, ``loop_len_samples`` = master
    length). Verbatim copying of the old post-crush crossfade is
    FORBIDDEN (DESIGN Synth Seam).
    """
    if (
        isinstance(loop_len_samples, bool)
        or not isinstance(loop_len_samples, int)  # pyright: ignore[reportUnnecessaryIsInstance]
        or loop_len_samples <= 0
    ):
        raise ValueError(f"loop_len_samples: must be a positive int, got {loop_len_samples!r}")
    if (
        isinstance(xf_samples, bool)
        or not isinstance(xf_samples, int)  # pyright: ignore[reportUnnecessaryIsInstance]
        or xf_samples <= 0
        or xf_samples > loop_len_samples
    ):
        raise ValueError(
            f"xf_samples: must be an int in [1, loop_len_samples={loop_len_samples}], "
            f"got {xf_samples!r}"
        )
    x = np.asarray(extended, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"extended: must be 1-D, got shape {x.shape}")
    if x.size < loop_len_samples + xf_samples:
        raise ValueError(
            f"extended: need at least loop_len_samples + xf_samples = "
            f"{loop_len_samples + xf_samples} samples, got {x.size}"
        )
    if not np.all(np.isfinite(x)):
        raise ValueError("extended: must be finite to seam")
    progress = (np.arange(xf_samples, dtype=np.float64) + 0.5) / xf_samples
    blended = (
        np.sin(0.5 * np.pi * progress) * x[:xf_samples]
        + np.cos(0.5 * np.pi * progress) * x[loop_len_samples : loop_len_samples + xf_samples]
    )
    out = np.concatenate((blended, x[xf_samples:loop_len_samples]))
    return np.asarray(out, dtype=np.float32)


def render_loop(
    schedule: SegmentSchedule,
    state: SynthState,
    gain_overrides: Mapping[str, float] | None = None,
) -> tuple[NDArray[np.float32], SynthState]:
    """Render one standalone loop: ``len + xf`` samples, seam-blended (#37).

    ``len`` is ``schedule.loop_length_samples`` (``loop_repeats`` x unit,
    #42; raises ``ValueError`` naming ``tempo.tempo_bpm`` when the
    schedule carries no bpm) and ``xf`` is ``SEAM_XF_S`` at
    ``schedule.sr``. The extended render runs ``render_range`` from
    schedule time 0 with states running past ``len`` (note spans
    straddling ``len`` are captured, not discarded), then
    :func:`apply_seam` blends/truncates to ``len``. Returns
    ``(pcm_f32, state_out)`` with ``state_out`` advanced by the extended
    ``len + xf`` samples (standalone callers reset/discard it; the
    input state is never mutated — see :func:`render_range` for the
    state contract). Pre-crush float32; ``finalize`` afterwards.
    """
    loop_len = schedule.loop_length_samples
    xf = _js_round_samples(SEAM_XF_S, schedule.sr)
    extended, state_out = render_range(
        schedule, state, 0.0, (loop_len + xf) / schedule.sr, gain_overrides
    )
    if extended.size != loop_len + xf:
        raise ValueError(
            f"pcm: extended render has {extended.size} samples, expected {loop_len + xf}"
        )
    return apply_seam(extended, loop_len, xf), state_out


@dataclass(frozen=True)
class SeamMetrics:
    """One seam-gate scoring (issue #37): wrap values vs internal 99th pct.

    ``band_pass``/``second_diff_pass`` already include the absolute
    starter ceilings (``SEAM_MAX_*``); :attr:`passed` requires both.
    """

    second_diff_wrap: float
    second_diff_internal_p99: float
    band_rms_wrap_dbfs: float
    band_rms_internal_p99_dbfs: float
    second_diff_pass: bool
    band_pass: bool

    @property
    def passed(self) -> bool:
        """True iff both (a) and (b) pass (issue #37 gate)."""
        return self.second_diff_pass and self.band_pass


def _band_rms(x: F64, sr: int) -> float:
    """5-10 kHz band RMS (linear) of one window via rectangular FFT (#37).

    musso-cleanup: no taper is specified by #37, so the FFT is taken over
    the raw window; Parseval weights double positive-frequency bins
    (DC/Nyquist single). Empty band (sr too low for 5-10 kHz) reads 0.0.
    """
    size = x.size
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(size, d=1.0 / sr)
    band = (freqs >= SEAM_BAND_LO_HZ) & (freqs <= SEAM_BAND_HI_HZ)
    if not np.any(band):
        return 0.0
    weights = np.full(freqs.shape, 2.0, dtype=np.float64)
    weights[0] = 1.0
    if size % 2 == 0:
        weights[-1] = 1.0
    power = float(np.sum(weights[band] * np.abs(spectrum[band]) ** 2)) / float(size * size)
    return math.sqrt(power)


def _dbfs(rms: float) -> float:
    return 20.0 * math.log10(rms) if rms > 0.0 else -math.inf


def seam_metrics(pcm: ArrayLike, sr: int) -> SeamMetrics:
    """Score a loop render at its wrap point — THE seam metric (#37).

    One definition, reused by C2/R2/V3 (no separate click detector):

    - Wrap window: the ``2 * SEAM_WRAP_HALF_S`` samples straddling the
      loop point, cyclically ``pcm[-half:] ++ pcm[:half]``.
    - (a) ``max |2nd difference|`` over the wrap window with cyclic
      neighbours (includes the loop-boundary triple).
    - (b) 5-10 kHz band RMS of the wrap window via FFT (:func:`_band_rms`).
    - Internal windows: all non-overlapping full 100 ms windows tiling
      ``pcm`` from sample 0, excluding any window overlapping the wrap
      region ``[0, half)``/``[n-half, n)`` (musso-cleanup: partial tail
      windows are not tiled). (a) per internal window uses linear
      (non-cyclic) second differences; (b) per window as above.
    - Pass (a) iff wrap (a) <= internal-window 99th pct (numpy linear
      percentile) AND <= ``SEAM_MAX_SECOND_DIFF_FS`` (1.0 FS, starter,
      P0.8 owns). Pass (b) iff wrap band RMS <= internal 99th pct AND
      <= ``SEAM_MAX_BAND_DBFS`` (-40 dBFS, starter, P0.8 owns); band
      comparisons are in linear RMS, reported values in dBFS re 1.0.

    ``pcm`` is pre-crush float (FS = 1.0). Raises ``ValueError`` for a
    non-finite/non-1-D render or one too short to hold at least two
    internal windows.
    """
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"sr: must be a positive int, got {sr!r}")
    x = np.asarray(pcm, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"pcm: must be a non-empty 1-D render, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("pcm: must be finite to score")
    n = int(x.size)
    half = _js_round_samples(SEAM_WRAP_HALF_S, sr)
    win = _js_round_samples(SEAM_INTERNAL_WINDOW_S, sr)
    if half < 1 or win < 4 or 2 * half > n:
        raise ValueError(f"pcm: {n} samples too short for the ±50 ms wrap window at sr={sr}")
    internal = [
        (start, start + win)
        for start in range(0, n - win + 1, win)
        if start >= half and start + win <= n - half
    ]
    if len(internal) < 2:
        raise ValueError(
            f"pcm: {n} samples leave {len(internal)} internal windows, need at least 2"
        )

    wrap_idx = np.concatenate((np.arange(n - half, n), np.arange(0, half)))
    a_wrap = float(
        np.max(np.abs(x[(wrap_idx - 1) % n] - 2.0 * x[wrap_idx] + x[(wrap_idx + 1) % n]))
    )
    d2 = np.zeros(n, dtype=np.float64)
    d2[1:-1] = x[:-2] - 2.0 * x[1:-1] + x[2:]
    a_vals: list[float] = []
    b_vals: list[float] = []
    for start, end in internal:
        a_vals.append(float(np.max(np.abs(d2[start:end]))))
        b_vals.append(_band_rms(x[start:end], sr))
    a_p99 = float(np.percentile(a_vals, SEAM_INTERNAL_PERCENTILE))
    b_p99 = float(np.percentile(b_vals, SEAM_INTERNAL_PERCENTILE))
    b_wrap = _band_rms(np.concatenate((x[n - half :], x[:half])), sr)
    b_wrap_db = _dbfs(b_wrap)
    return SeamMetrics(
        second_diff_wrap=a_wrap,
        second_diff_internal_p99=a_p99,
        band_rms_wrap_dbfs=b_wrap_db,
        band_rms_internal_p99_dbfs=_dbfs(b_p99),
        second_diff_pass=bool(a_wrap <= a_p99 and a_wrap <= SEAM_MAX_SECOND_DIFF_FS),
        band_pass=bool(b_wrap <= b_p99 and b_wrap_db <= SEAM_MAX_BAND_DBFS),
    )


# --- R2 single-track render (issue #43) -------------------------------------
# Staging constants: synth-spec R2 values (DESIGN Appendix I1/R1-R4 rows,
# starter, P0.8 owns tuning / V2 calibrates). The target lives here, not in
# musso.loudness: loudness.py is the frozen S8 meter, this is R2 staging policy.
TARGET_I_LUFS = -18.0  # synth-spec R2: bus integrated target excl. hiss, starter (P0.8 owns)
HISS_REL_RMS_DB = (
    -30.0
)  # synth-spec R2: hiss RMS re normalised-bus RMS, starter (x schedule hiss gain)
TRUE_PEAK_CEILING_DBTP = -1.0  # synth-spec R2: post-finalize true-peak anchor, starter
GR_MAX_DB = 1.5  # synth-spec C-04/R2: tanh GR ceiling; excess attenuates instead, starter
HOOK_SKETCH_LABEL = "hook sketch — contour/rhythm kept, harmony/tempo/timbre approximated"
# synth-spec R2: label every output carries (R07 §6 generalised, #43).
_POST_CRUSH_TP_MARGIN_DB = (
    0.05  # musso-cleanup: 10-bit crush moves TP <~0.01 dB; margin + retry loop guarantee the anchor
)
_POST_CRUSH_TP_RETRIES = 3  # musso-cleanup: bounded post-finalize TP backstop iterations
_LUFS_CONVERGE_TOL_LU = (
    0.01  # musso-cleanup: re-measure loop tolerance (absolute gate can shift a large boost)
)


def _lin(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _rms(x: F64) -> float:
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def _tanh_ceiling(x: F64, ceiling_lin: float) -> F64:
    """Gentle tanh safety ceiling (musso-cleanup formula, issue #43).

    DESIGN names a tanh ceiling but pins no formula, and the naive
    ``tanh(x)`` already drops ~1.9 dB of GR at the -1.0 dBTP ceiling —
    past the ``GR_MAX_DB`` budget for any nonzero excess. Used instead:
    ``y = A*tanh(x/A)`` with unit small-signal gain (identity tangent at
    0, so quiet material is untouched) and asymptote ``A`` solved by
    bisection so the sample peak lands exactly on ``ceiling_lin``.
    ``A*tanh(peak/A)`` increases monotonically from ``ceiling_lin`` (at
    ``A = ceiling_lin``) toward ``peak`` (as ``A`` grows), so one root
    exists whenever ``peak > ceiling_lin``.
    """
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= ceiling_lin:
        return x.copy()
    lo, hi = ceiling_lin, peak * 1024.0  # musso-cleanup: hi bracket, f(hi) ~ peak > ceiling
    for _ in range(80):  # musso-cleanup: bisection, bracket shrinks below float resolution
        mid = 0.5 * (lo + hi)
        if mid * math.tanh(peak / mid) < ceiling_lin:
            lo = mid
        else:
            hi = mid
    return hi * np.tanh(x / hi)


def _anchor_true_peak(mix: F64, sr: int) -> tuple[F64, float, bool, float]:
    """TP anchor stage (issue #43): ``(out, gain_db, ceiling_applied, gr_db)``.

    No-op (gain 0, no waveshaper) when the S8 true peak already meets
    ``TRUE_PEAK_CEILING_DBTP``. Excess within ``GR_MAX_DB`` (incl. the
    crush margin) takes the tanh safety ceiling; larger excess
    attenuates linearly by the excess (+margin) instead and reports
    GR 0.0 (no waveshaper ran) — the #43 fail rule.
    """
    tp = true_peak_dbfs(mix, sr)
    if not math.isfinite(tp) or tp <= TRUE_PEAK_CEILING_DBTP:
        return mix.copy(), 0.0, False, 0.0
    needed_db = tp - TRUE_PEAK_CEILING_DBTP
    if needed_db + _POST_CRUSH_TP_MARGIN_DB <= GR_MAX_DB:
        target_lin = _lin(TRUE_PEAK_CEILING_DBTP - _POST_CRUSH_TP_MARGIN_DB)
        out = _tanh_ceiling(mix, target_lin)
        gr_db = gain_reduction_db(mix, out)  # S8 definition: sample peak before - after
        if gr_db <= GR_MAX_DB:
            return out, 0.0, True, float(gr_db)
    gain_db = -(needed_db + _POST_CRUSH_TP_MARGIN_DB)
    return mix * _lin(gain_db), float(gain_db), False, 0.0


@dataclass(frozen=True)
class RenderedTrack:
    """One R2 standalone-loop render (issue #43): int16 loop + staging report.

    ``bus_lufs_after_db`` is the normalised bus excl. hiss measured
    pre-trim/pre-ceiling (``TARGET_I_LUFS`` by construction);
    ``pre_crush_lufs`` is the full mix (hiss incl.) after every
    pre-crush gain; ``post_crush_lufs`` re-measures the final int16
    loop with the S8 meter, so ``crush_shift_lu`` documents the crush
    shift. ``gain_reduction_db`` is the S8 tanh-ceiling figure (0.0
    when no waveshaper ran — attenuation is not GR). ``seam`` scores
    the final pre-crush mix with the one S7 metric. ``rung``/
    ``grid_label`` copy the schedule's R3 A6 cell (issue #45;
    ``filename_suffix`` derives the A6 suffix from ``rung``).
    """

    pcm: NDArray[np.int16]
    label: str
    sr: int
    bus_lufs_before_db: float
    bus_lufs_after_db: float
    normalization_gain_db: float
    hiss_rms_db_re_bus: float
    hiss_scale_db: float
    trim_db: float
    common_db: float
    tp_anchor_gain_db: float
    post_crush_gain_db: float
    ceiling_applied: bool
    gain_reduction_db: float
    pre_crush_lufs: float
    post_crush_lufs: float
    post_crush_true_peak_dbfs: float
    seam: SeamMetrics
    # R3 (#45): A6 cell copied from the schedule (None on legacy
    # schedules); `label` stays HOOK_SKETCH_LABEL regardless.
    rung: str | None = None
    grid_label: str | None = None

    @property
    def filename_suffix(self) -> str:
        """A6 output filename suffix for ``rung`` (``""`` when unset/L2)."""
        if self.rung is None:
            return ""
        return _RUNG_FILENAME_SUFFIXES[self.rung]

    @property
    def loop_length_samples(self) -> int:
        """Exact loop length in samples (``len(pcm)``)."""
        return int(self.pcm.size)

    @property
    def crush_shift_lu(self) -> float:
        """Post-crush minus pre-crush integrated loudness (LU)."""
        return self.post_crush_lufs - self.pre_crush_lufs


def render_track(
    schedule: SegmentSchedule,
    *,
    target_lufs: float = TARGET_I_LUFS,
    report: TextIO | None = None,
) -> RenderedTrack:
    """Render one standalone loop (R2, issue #43) -> :class:`RenderedTrack`.

    Staging, in order (state reset per track, DESIGN §11):

    1. Bus variant: ``render_loop`` with ``gain_overrides={"hiss": 0.0}``
       (the single S6 mechanism) measured with the S8 meter excl. hiss
       and normalised to ``target_lufs`` (default ``TARGET_I_LUFS``),
       re-measuring after the gain (the BS.1770 absolute gate can
       shift a large boost; offline re-render is allowed, DESIGN §12).
    2. Hiss: the full-gain variant minus the bus variant isolates the
       hiss component (the mix is linear); it is rescaled so its RMS
       sits at ``HISS_REL_RMS_DB`` re the normalised-bus RMS times the
       schedule hiss gain (default 1.0), then added.
    3. Schedule ``trim_db + common_db`` applied pre-crush (the caller
       gains #36 deliberately left to R2; 0 by default single-track).
    4. True-peak anchor at ``TRUE_PEAK_CEILING_DBTP``: tanh safety
       ceiling only when the excess fits ``GR_MAX_DB``, linear
       attenuation instead beyond that (see :func:`_anchor_true_peak`).
    5. ``finalize`` (bitcrush-10, absolutely last, no dither), then a
       bounded post-finalize TP backstop: if the crush moved the S8
       true peak back over the ceiling, attenuate and re-finalize.

    The result always carries ``label == HOOK_SKETCH_LABEL``; when
    ``report`` is given (the CLI passes its stderr stream) one line
    with the label and headline metrics is printed there too. When
    the schedule carries an R3 A6 cell (#45), that report line is
    prefixed with ``grid melody=... harmony=... rung=...`` and the
    result copies ``rung``/``grid_label`` (legacy schedules print
    the pre-#45 line unchanged).

    Raises ``ValueError`` for a non-finite target, a missing schedule
    seed/tempo (via ``render_loop``), or a silent bus (LUFS -inf:
    nothing to normalise). Non-finite renders raise in the S6/S7 path.
    """
    if (
        isinstance(target_lufs, bool)
        or not isinstance(target_lufs, (int, float))  # pyright: ignore[reportUnnecessaryIsInstance]
        or not math.isfinite(target_lufs)
    ):
        raise ValueError(f"target_lufs: must be a finite number, got {target_lufs!r}")
    target = float(target_lufs)
    seed = schedule.seed
    if seed is None:
        raise ValueError(
            "schedule.seed: required for render_track (derived in SegmentSchedule normally)"
        )
    sr = schedule.sr

    def fresh_state() -> SynthState:
        return SynthState(seed=hiss_seed(seed), sr=sr)

    bus = render_loop(schedule, fresh_state(), gain_overrides={"hiss": 0.0})[0].astype(np.float64)
    before_db = measure_loudness(bus, sr).integrated_lufs
    if not math.isfinite(before_db):
        raise ValueError(
            "schedule: bus excl. hiss is silent (integrated -inf LUFS); "
            "cannot normalise to target_lufs"
        )
    norm_gain_db = target - before_db
    bus_norm = bus * _lin(norm_gain_db)
    after_db = measure_loudness(bus_norm, sr).integrated_lufs
    for _ in range(2):  # musso-cleanup: at most two correction passes (see docstring step 1)
        error_db = target - after_db
        if abs(error_db) <= _LUFS_CONVERGE_TOL_LU:
            break
        norm_gain_db += error_db
        bus_norm = bus * _lin(norm_gain_db)
        after_db = measure_loudness(bus_norm, sr).integrated_lufs

    full = render_loop(schedule, fresh_state())[0].astype(np.float64)
    hiss_raw = full - bus
    hiss_gain = float(schedule.gains.hiss)
    rms_bus = _rms(bus_norm)
    rms_hiss_raw = _rms(hiss_raw)
    if hiss_gain == 0.0 or rms_hiss_raw == 0.0 or rms_bus == 0.0:
        hiss = np.zeros_like(bus_norm)
        hiss_scale_db = -math.inf
        hiss_rms_db = -math.inf
    else:
        target_rms = rms_bus * _lin(HISS_REL_RMS_DB) * hiss_gain
        scale = target_rms / rms_hiss_raw
        hiss = hiss_raw * scale
        hiss_scale_db = 20.0 * math.log10(scale)
        hiss_rms_db = 20.0 * math.log10(_rms(hiss) / rms_bus)

    mix = bus_norm + hiss
    trim_db = float(schedule.gains.trim_db)
    common_db = float(schedule.gains.common_db)
    if trim_db + common_db != 0.0:
        mix = mix * _lin(trim_db + common_db)
    mix, anchor_gain_db, ceiling_applied, gr_db = _anchor_true_peak(mix, sr)

    def finalize_and_measure(pre: F64) -> tuple[NDArray[np.int16], float]:
        pcm16 = finalize(pre)
        # int16 FS mapping mirrors finalize (32767 = 1.0); meter reads float FS.
        return pcm16, true_peak_dbfs(pcm16.astype(np.float64) / 32767.0, sr)

    pcm, post_tp_db = finalize_and_measure(mix)
    post_gain_db = 0.0
    retries = 0
    while post_tp_db > TRUE_PEAK_CEILING_DBTP and retries < _POST_CRUSH_TP_RETRIES:
        cut_db = post_tp_db - TRUE_PEAK_CEILING_DBTP + _POST_CRUSH_TP_MARGIN_DB
        mix = mix * _lin(-cut_db)
        post_gain_db -= cut_db
        retries += 1
        pcm, post_tp_db = finalize_and_measure(mix)
    if post_tp_db > TRUE_PEAK_CEILING_DBTP:
        raise ValueError(
            f"pcm: true-peak anchor did not converge to <= {TRUE_PEAK_CEILING_DBTP} dBTP "
            f"after {_POST_CRUSH_TP_RETRIES} retries (still {post_tp_db} dBTP)"
        )

    pre_crush_db = measure_loudness(mix, sr).integrated_lufs
    post_crush_db = measure_loudness(pcm.astype(np.float64) / 32767.0, sr).integrated_lufs
    result = RenderedTrack(
        pcm=pcm,
        label=HOOK_SKETCH_LABEL,
        sr=sr,
        bus_lufs_before_db=float(before_db),
        bus_lufs_after_db=float(after_db),
        normalization_gain_db=float(norm_gain_db),
        hiss_rms_db_re_bus=float(hiss_rms_db),
        hiss_scale_db=float(hiss_scale_db),
        trim_db=trim_db,
        common_db=common_db,
        tp_anchor_gain_db=float(anchor_gain_db),
        post_crush_gain_db=float(post_gain_db),
        ceiling_applied=ceiling_applied,
        gain_reduction_db=float(gr_db),
        pre_crush_lufs=float(pre_crush_db),
        post_crush_lufs=float(post_crush_db),
        post_crush_true_peak_dbfs=float(post_tp_db),
        seam=seam_metrics(mix, sr),
        rung=schedule.rung,
        grid_label=grid_label(schedule),
    )
    if report is not None:
        grid_prefix = f"{result.grid_label} | " if result.grid_label is not None else ""
        print(
            f"{grid_prefix}{HOOK_SKETCH_LABEL} | bus {before_db:.2f} -> {after_db:.2f} LUFS "
            f"(target {target:.2f}), GR {gr_db:.2f} dB, seam passed={result.seam.passed}",
            file=report,
        )
    return result


# --- C2 collection timeline (issue #48) ------------------------------------
# Join treatment constants (synth-spec Join, DESIGN §11 + Appendix C1-C6
# row "Join treatment (C2)"/"Chord-morph duration at joins": 1 s starter,
# C2 owns the morph-duration choice — pinned here, V2/V6 calibration owns
# tuning). All starter values.
JOIN_MORPH_S = (
    PAD_MORPH_S  # synth-spec Join: 1 s chord morph at joins (= synth-spec Pad morph width)
)
JOIN_DIP_DB = -6.0  # synth-spec Join: -6 dB pad dip at morph midpoint, mode/key-distance joins
JOIN_LEAD_GATE_S = 2.0  # synth-spec Join: lead/bells gated >= 2 s before a join


def _join_distant(prev: PlannedTrack, nxt: PlannedTrack) -> bool:
    """True iff the join is a mode/key-distance join (issue #48).

    The C1 walk guarantees consecutive target keys are same/relative/
    ±fifth, so any target-key difference here is a mode change and/or a
    tonic move; identical target keys are same-key joins.
    """
    return prev.target_key != nxt.target_key


def _join_dip_envelope(n_samples: int, sr: int) -> F64:
    """Pad dip gain envelope over the last ``JOIN_MORPH_S`` samples.

    musso-cleanup shape (DESIGN pins -6 dB at the midpoint, not the
    curve): raised-cosine ``JOIN_DIP_DB * sin^2(pi * progress)`` in dB —
    exactly -6 dB at the morph midpoint, 0 dB with zero slope at both
    morph ends, 1.0 (unity) before the morph window.
    """
    envelope = np.ones(n_samples, dtype=np.float64)
    morph_n = min(_js_round_samples(JOIN_MORPH_S, sr), n_samples)
    if morph_n <= 0:
        return envelope
    progress = (np.arange(morph_n, dtype=np.float64) + 0.5) / morph_n
    dip_db = JOIN_DIP_DB * np.square(np.sin(np.pi * progress))  # musso-cleanup: sin^2 dip shape
    envelope[n_samples - morph_n :] = np.power(10.0, dip_db / 20.0)
    return envelope


def _gated_schedule(
    schedule: SegmentSchedule,
) -> tuple[SegmentSchedule, tuple[float, ...], int]:
    """Drop lead onsets < ``JOIN_LEAD_GATE_S`` before the loop end (#48).

    Returns ``(effective_schedule, kept_onsets_s, dropped_count)`` with
    onsets schedule-local. An onset exactly ``JOIN_LEAD_GATE_S`` before
    the end is kept (not < 2 s before). Bells have no I1 note field yet
    (#36), so only the lead (melody) bus is gated here; R3 (#45) bell
    notes must pass through the same filter when they exist.
    """
    loop_s = schedule.loop_length_samples / schedule.sr
    cutoff = loop_s - JOIN_LEAD_GATE_S
    kept: list[NoteEvent] = []
    onsets: list[float] = []
    dropped = 0
    for note in schedule.melody or ():
        if note.start <= cutoff + 1e-9:  # musso-cleanup: boundary-inclusive gate (see docstring)
            kept.append(note)
            onsets.append(float(note.start))
        else:
            dropped += 1
    if dropped == 0:
        return schedule, tuple(onsets), 0
    effective = replace(schedule, melody=tuple(kept) if kept else None)
    return effective, tuple(onsets), dropped


def _with_join_slot(schedule: SegmentSchedule, next_schedule: SegmentSchedule) -> SegmentSchedule:
    """Append the next track's first slot so the pad morphs into its chord.

    Bar timing is tempo-derived (``_bar_seconds``), so appending the
    slot leaves every existing slot's sample timing unchanged and the
    outgoing track's last slot morphs (ordinary synth-spec Pad morph)
    into the incoming chord over its final ``PAD_MORPH_S``. Only the
    first slot (lowest ``start_bar``) of ``next_schedule`` is borrowed.
    """
    total_bars = max(slot.start_bar + slot.dur_bars for slot in schedule.slots)
    first = min(next_schedule.slots, key=lambda slot: slot.start_bar)
    appended = Slot(total_bars, first.dur_bars, first.root_pc, first.quality, first.extensions)
    # Post-v1: bar timing is tempo-derived (see _bar_seconds), so the
    # appended slot needs no segment-span rescaling to keep existing
    # slot timings unchanged.
    return replace(schedule, slots=(*schedule.slots, appended))


def _render_master_segment(
    schedule: SegmentSchedule, state: SynthState, *, dip: bool
) -> tuple[F64, SynthState]:
    """One master track segment (pre-crush float64) + threaded state out.

    With ``dip``, the pad component (full mix minus pad-muted rest,
    both rendered from the same input state; gain overrides scale
    post-LP outputs only, so state evolution is gain-independent and
    both renders share one trajectory) is dipped by
    :func:`_join_dip_envelope` over the join morph window.
    """
    loop_len = schedule.loop_length_samples
    t1 = loop_len / schedule.sr
    full, state_out = render_range(schedule, state, 0.0, t1)
    full64 = full.astype(np.float64)
    if full64.size != loop_len:
        raise ValueError(
            f"pcm: track render has {full64.size} samples, expected loop length {loop_len}"
        )
    if not dip:
        return full64, state_out
    rest, _rest_state = render_range(schedule, state, 0.0, t1, gain_overrides={"pad": 0.0})
    rest64 = rest.astype(np.float64)
    pad = full64 - rest64
    return rest64 + pad * _join_dip_envelope(full64.size, schedule.sr), state_out


@dataclass(frozen=True)
class TrackTimeline:
    """One master track's place in the timeline (issue #48 accounting).

    ``lead_onsets_s`` are the kept lead onsets of the effective
    (gated) master schedule, schedule-local seconds; every one is
    >= ``JOIN_LEAD_GATE_S`` before the track end (the wrap join
    included). ``join_seam`` scores the outgoing internal join with
    the one S7 metric (``None`` on the last track, whose outgoing
    seam is the master wrap seam). ``dip_applied`` marks a
    mode/key-distance outgoing join (wrap included for the last).
    """

    input_index: int
    key: Key
    start_sample: int
    length_samples: int
    lead_onsets_s: tuple[float, ...]
    lead_notes_dropped: int
    trim_db: float
    common_db: float
    dip_applied: bool
    join_seam: SeamMetrics | None

    @property
    def end_sample(self) -> int:
        """Exclusive end sample in the master timeline."""
        return self.start_sample + self.length_samples


@dataclass(frozen=True)
class RenderedMaster:
    """C2 master timeline render (issue #48): pre-crush float + accounting.

    ``pcm`` is the seam-blended master (float32, FS = 1.0 pre-crush;
    :func:`finalize` once, globally, by the caller — C3 re-renders
    this float render with filled trims). ``wrap_seam`` scores the
    master loop point with the one S7 metric.
    """

    pcm: NDArray[np.float32]
    sr: int
    timeline: tuple[TrackTimeline, ...]
    wrap_seam: SeamMetrics
    label: str = HOOK_SKETCH_LABEL

    @property
    def length_samples(self) -> int:
        """Exact master length in samples (``len(pcm)`` = sum of track loops)."""
        return int(self.pcm.size)


def render_master(plan: CollectionPlan) -> RenderedMaster:
    """Render the collection master timeline (C2, issue #48).

    Range-renders each fitted track (``plan.master_tracks``, play
    order) in sequence under one threaded state (anchor-seeded) with
    join morph/dip, lead gating, pre-crush trim ramps and the S7
    master wrap (see the module docstring). Duration is exactly the
    sum of the fitted tracks' ``loop_length_samples``.

    Raises ``ValueError`` when the plan is not master-ready (<2 fitted
    tracks), when master tracks disagree on ``sr``, or via the S6/S7
    path (missing ``tempo_bpm``, non-finite audio, a master too short
    to score). Seam metrics are reported (``wrap_seam`` /
    per-track ``join_seam``), never raised on failure.
    """
    tracks = plan.master_tracks
    if len(tracks) < 2:
        raise ValueError(f"plan.master_ready: master needs >= 2 fitted tracks, got {len(tracks)}")
    sr = tracks[0].schedule.sr
    for track in tracks:
        if track.schedule.sr != sr:
            raise ValueError(
                f"plan.tracks[{track.input_index}].schedule.sr: {track.schedule.sr} "
                f"!= master sr {sr}; collection tracks must share a sample rate"
            )
    seed = tracks[0].schedule.seed
    if seed is None:
        raise ValueError("schedule.seed: required for render_master (anchor track)")
    state = SynthState(seed=hiss_seed(seed), sr=sr)

    # Effective schedules: lead-gated, then join-slot appended toward the
    # next master track (the wrap joins the last track back to the first).
    effective: list[SegmentSchedule] = []
    gate_facts: list[tuple[tuple[float, ...], int]] = []
    for idx, track in enumerate(tracks):
        nxt = tracks[idx + 1] if idx + 1 < len(tracks) else tracks[0]
        gated, onsets, dropped = _gated_schedule(track.schedule)
        gate_facts.append((onsets, dropped))
        effective.append(_with_join_slot(gated, nxt.schedule))

    segments: list[F64] = []
    for idx, track in enumerate(tracks):
        nxt = tracks[idx + 1] if idx + 1 < len(tracks) else tracks[0]
        segment, state = _render_master_segment(
            effective[idx], state, dip=_join_distant(track, nxt)
        )
        segments.append(segment)
    raw = np.concatenate(segments) if segments else np.zeros(0, dtype=np.float64)

    # Pre-crush trim gains: constant per track, linear-in-dB ramp across
    # each join morph window into the next track's gain (wrap included).
    gains_db = [
        float(track.schedule.gains.trim_db + track.schedule.gains.common_db) for track in tracks
    ]
    envelope_db = np.zeros(raw.size, dtype=np.float64)
    pos = 0
    for idx, track in enumerate(tracks):
        length = track.schedule.loop_length_samples
        envelope_db[pos : pos + length] = gains_db[idx]
        morph_n = min(_js_round_samples(JOIN_MORPH_S, sr), length)
        if morph_n > 0:
            nxt_db = gains_db[idx + 1] if idx + 1 < len(tracks) else gains_db[0]
            progress = (np.arange(morph_n, dtype=np.float64) + 0.5) / morph_n
            envelope_db[pos + length - morph_n : pos + length] = (
                gains_db[idx] + (nxt_db - gains_db[idx]) * progress
            )  # musso-cleanup: linear-in-dB ramp over the morph window
        pos += length
    gained = raw * np.power(10.0, envelope_db / 20.0)

    # S7 master wrap (render_loop semantics): extend by xf by continuing
    # the last track's effective schedule past its loop end under the
    # threaded state, blend, truncate. The extension is rendered at the
    # last track's trim-ramp endpoint gain (gains_db[0]: the ramp over
    # the wrap morph already landed on the first track's gain).
    xf = _js_round_samples(SEAM_XF_S, sr)
    last_len = tracks[-1].schedule.loop_length_samples
    extension, _state_out = render_range(effective[-1], state, last_len / sr, (last_len + xf) / sr)
    if extension.size != xf:
        raise ValueError(f"pcm: wrap extension has {extension.size} samples, expected {xf}")
    extended = np.concatenate((gained, extension.astype(np.float64) * _lin(gains_db[0])))
    pcm = apply_seam(extended, int(gained.size), xf)

    timeline: list[TrackTimeline] = []
    pos = 0
    for idx, track in enumerate(tracks):
        length = track.schedule.loop_length_samples
        nxt = tracks[idx + 1] if idx + 1 < len(tracks) else tracks[0]
        join_seam: SeamMetrics | None = None
        if idx + 1 < len(tracks):
            join_at = pos + length
            rotated = np.concatenate((pcm[join_at:], pcm[:join_at]))
            join_seam = seam_metrics(rotated, sr)
        onsets, dropped = gate_facts[idx]
        timeline.append(
            TrackTimeline(
                input_index=track.input_index,
                key=track.target_key,
                start_sample=pos,
                length_samples=length,
                lead_onsets_s=onsets,
                lead_notes_dropped=dropped,
                trim_db=float(track.schedule.gains.trim_db),
                common_db=float(track.schedule.gains.common_db),
                dip_applied=_join_distant(track, nxt),
                join_seam=join_seam,
            )
        )
        pos += length
    return RenderedMaster(
        pcm=pcm,
        sr=sr,
        timeline=tuple(timeline),
        wrap_seam=seam_metrics(pcm, sr),
    )


def render_collection_loops(plan: CollectionPlan) -> tuple[RenderedTrack, ...]:
    """Standalone loops for ALL planned tracks (C2, issue #48), plan order.

    Includes ``fits: false`` outliers (master excludes them; loops
    include them). Each loop is the R2 staging (``render_track``):
    state reset per track, S7 seam, constant ``trim_db + common_db``.
    """
    return tuple(render_track(track.schedule) for track in plan.tracks)


@dataclass(frozen=True)
class RenderedCollection:
    """C2 collection render (issue #48): master (if ready) + all loops.

    ``master`` is ``None`` when <2 tracks fit (``plan.master_ready``
    false; loops are still delivered, DESIGN §10). ``loops`` aligns
    with ``plan.tracks`` (play order, outliers included).
    """

    plan: CollectionPlan
    master: RenderedMaster | None
    loops: tuple[RenderedTrack, ...]


def render_collection(plan: CollectionPlan) -> RenderedCollection:
    """Render master timeline + standalone loops for a collection (#48).

    The master is rendered only when ``plan.master_ready`` (>=2 fitted
    tracks); standalone loops (R2 staging) are rendered for every
    planned track regardless. See :func:`render_master` and
    :func:`render_collection_loops`.
    """
    master = render_master(plan) if plan.master_ready else None
    return RenderedCollection(plan=plan, master=master, loops=render_collection_loops(plan))


# --- C3 two-pass loudness levelling (issue #49) ------------------------------
# Starter constants (synth-spec C3, DESIGN §12 + Appendix C3 rows; V2/V6
# calibration owns tuning). The TP ceiling reuses the R2 anchor value.
LEVEL_TRIM_MAX_DB = 4.0  # synth-spec C3: per-track trim clamp(median - I_i, +/-4 dB)
LEVEL_COMMON_MAX_DB = 6.0  # synth-spec C3: common gain clamp(-1 - medianTP, +/-6 dB)
LEVEL_ADJACENT_MAX_LU = 1.0  # synth-spec C3 gate: adjacent per-track integrated diffs
LEVEL_RANGE_MAX_LU = 1.0  # synth-spec C3 gate (loosened per 08 H6): full-set range
LEVEL_BOUNDARY_WINDOW_S = 3.0  # synth-spec C3: boundary-step windows are 3 s each side
LEVEL_BOUNDARY_MAX_LU = 3.0  # synth-spec C3 gate: boundary step at every join (see the
# module docstring: C-05 <=1.0 LU reading is report-only since V6/#60)
_LEVEL_TP_SAFETY_RETRIES = 2  # musso-cleanup: bounded pass-2 TP safety corrections


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass(frozen=True)
class TrackLevelling:
    """One master track's levelling account (issue #49).

    Integrated/true-peak figures are measured on the timeline slices of
    the pass-1 / pass-2 pre-crush master renders (join morphs, dips and
    trim ramps included, exactly as heard in the master). ``trim_db`` is
    the final schedule trim in the levelled plan; the single ``common_db``
    for every track lives on :class:`LevellingReport`.
    """

    input_index: int
    integrated_before_lufs: float
    true_peak_before_dbtp: float
    trim_db: float
    integrated_after_lufs: float
    true_peak_after_dbtp: float


@dataclass(frozen=True)
class BoundaryStep:
    """Loudness step at one master join (issue #49), wrap join included.

    ``before_step_lu`` / ``after_step_lu`` are signed:
    integrated LUFS over ``[join, join+3s)`` minus ``[join-3s, join)``
    (cyclic at the wrap), pass-1 vs pass-2 audio. The C3 gate is
    ``abs(step) <= LEVEL_BOUNDARY_MAX_LU``.
    """

    join_index: int
    at_sample: int
    before_step_lu: float
    after_step_lu: float


@dataclass(frozen=True)
class LevellingReport:
    """C3 levelling outcome (issue #49): figures + the three gates + TP.

    ``common_presafety_db`` is the issue-formula common gain before the
    true-peak safety attenuation; ``common_db`` is the final schedule
    constant actually rendered (``common_presafety_db + tp_safety_gain_db``,
    the safety term being <= 0 and folded into the schedule gain, never a
    post-render gain). Gates are reported, never raised (as with seam
    metrics); :attr:`passed` requires all of them.
    """

    tracks: tuple[TrackLevelling, ...]
    common_db: float
    common_presafety_db: float
    tp_safety_gain_db: float
    median_integrated_before_lufs: float
    median_true_peak_before_dbtp: float
    master_integrated_before_lufs: float
    master_integrated_after_lufs: float
    master_true_peak_before_dbtp: float
    master_true_peak_after_dbtp: float
    adjacent_before_lu: float
    adjacent_after_lu: float
    range_before_lu: float
    range_after_lu: float
    boundary_steps: tuple[BoundaryStep, ...]

    @property
    def adjacent_pass(self) -> bool:
        """Adjacent per-track diffs <= ``LEVEL_ADJACENT_MAX_LU`` (C3 gate)."""
        return self.adjacent_after_lu <= LEVEL_ADJACENT_MAX_LU

    @property
    def range_pass(self) -> bool:
        """Full-set per-track range <= ``LEVEL_RANGE_MAX_LU`` (C3 gate)."""
        return self.range_after_lu <= LEVEL_RANGE_MAX_LU

    @property
    def boundary_pass(self) -> bool:
        """Every boundary step <= ``LEVEL_BOUNDARY_MAX_LU`` LU (C3 gate)."""
        return all(abs(step.after_step_lu) <= LEVEL_BOUNDARY_MAX_LU for step in self.boundary_steps)

    @property
    def true_peak_pass(self) -> bool:
        """Pass-2 master TP <= ``TRUE_PEAK_CEILING_DBTP`` (-1.0 dBTP)."""
        return self.master_true_peak_after_dbtp <= TRUE_PEAK_CEILING_DBTP

    @property
    def passed(self) -> bool:
        """True iff all three C3 gates and the TP ceiling pass."""
        return self.adjacent_pass and self.range_pass and self.boundary_pass and self.true_peak_pass


@dataclass(frozen=True)
class LevelledMaster:
    """C3 levelled master (issue #49): pass-2 render + levelled plan + report.

    ``master.pcm`` is exactly ``render_master(plan).pcm`` (pre-crush
    float32; caller finalizes once, globally) — every levelling gain
    lives in ``plan`` schedule gains / timeline fields, applied pre-crush.
    """

    master: RenderedMaster
    plan: CollectionPlan
    report: LevellingReport


@dataclass(frozen=True)
class LevelledCollection:
    """C3 levelled collection (issue #49): levelled plan + master + loops.

    ``master``/``report`` are ``None`` when the plan is not master-ready
    (<2 fitted tracks): loops are then the unlevelled R2 staging, exactly
    as :func:`render_collection` delivers them. Standalone loops of a
    levelled collection carry the same trim/common constants as the
    master schedules (constant, unramped — the R2 path); tracks excluded
    from the master (``fits: false`` outliers) receive the common
    constant only, their trim unchanged (they have no master slice to
    level against the set median).
    """

    plan: CollectionPlan
    master: RenderedMaster | None
    loops: tuple[RenderedTrack, ...]
    report: LevellingReport | None


def _slice_measurement(
    pcm: NDArray[np.float32], entry: TrackTimeline, sr: int
) -> tuple[float, float]:
    """(integrated LUFS, true peak dBTP) of one master timeline slice."""
    measured = measure_loudness(pcm[entry.start_sample : entry.end_sample], sr)
    return float(measured.integrated_lufs), float(measured.true_peak_dbfs)


def _adjacent_and_range(values: tuple[float, ...]) -> tuple[float, float]:
    """(max adjacent abs diff, full range) of per-track integrated LUFS."""
    adjacent = max(abs(values[i + 1] - values[i]) for i in range(len(values) - 1))
    return float(adjacent), float(max(values) - min(values))


def _boundary_step_pair(
    before_pcm: NDArray[np.float32],
    after_pcm: NDArray[np.float32],
    timeline: tuple[TrackTimeline, ...],
    sr: int,
) -> tuple[BoundaryStep, ...]:
    """Signed 3 s boundary steps at every join incl. wrap (issue #49).

    musso-cleanup: windows are the literal 3 s either side of the join,
    so every track must be at least ``LEVEL_BOUNDARY_WINDOW_S`` long —
    a shorter track would put a second join inside the window and the
    step would stop measuring the join it names.
    """
    window = _js_round_samples(LEVEL_BOUNDARY_WINDOW_S, sr)
    steps: list[BoundaryStep] = []
    for join_index, entry in enumerate(timeline):
        if entry.length_samples < window:
            raise ValueError(
                f"plan.tracks[{entry.input_index}]: track is "
                f"{entry.length_samples} samples < the {LEVEL_BOUNDARY_WINDOW_S} s "
                "boundary-step window; the C3 boundary gate is undefined for it"
            )
        join_at = entry.end_sample
        pair: list[float] = []
        for pcm in (before_pcm, after_pcm):
            if join_at >= pcm.size:  # wrap join: last track -> first
                before_w = pcm[pcm.size - window :]
                after_w = pcm[:window]
            else:
                before_w = pcm[join_at - window : join_at]
                after_w = pcm[join_at : join_at + window]
            pair.append(integrated_lufs(after_w, sr) - integrated_lufs(before_w, sr))
        steps.append(
            BoundaryStep(
                join_index=join_index,
                at_sample=int(join_at),
                before_step_lu=float(pair[0]),
                after_step_lu=float(pair[1]),
            )
        )
    return tuple(steps)


def _with_level_gains(
    plan: CollectionPlan, master_trims: Mapping[int, float], common_db: float
) -> CollectionPlan:
    """Copy ``plan`` with C3 gains in the schedules (the only gain site)."""
    tracks: list[PlannedTrack] = []
    for track in plan.tracks:
        gains = replace(
            track.schedule.gains,
            trim_db=master_trims.get(track.input_index, float(track.schedule.gains.trim_db)),
            common_db=float(common_db),
        )
        tracks.append(replace(track, schedule=replace(track.schedule, gains=gains)))
    return CollectionPlan(tuple(tracks))


def level_master(plan: CollectionPlan) -> LevelledMaster:
    """Two-pass loudness levelling of the master timeline (C3, issue #49).

    Pass 1 renders :func:`render_master` on ``plan`` as given (pre-crush
    float) and measures each timeline slice with the S8 meter. Per-track
    trim (the issue formula, verbatim on the default-zero plans the
    pipeline produces): ``clamp(median - I_i, +/-4 dB)`` — with a nonzero
    baseline trim the correction is added to it and the final field
    clamped (musso-cleanup). Common gain:
    ``clamp(-1 - medianTP, +/-6 dB)`` anchored at
    ``TRUE_PEAK_CEILING_DBTP``, where ``medianTP`` is the median of the
    *trim-corrected* per-track true peaks (musso-cleanup: the issue does
    not say pre/post trim; post-trim anchors the signal pass 2 actually
    renders), relative to the median existing ``common_db``. Pass 2
    re-renders the levelled plan; if the measured master true peak still
    exceeds -1.0 dBTP (crest spread above the median anchor), a linear
    safety attenuation (``excess + _POST_CRUSH_TP_MARGIN_DB``, the R2
    crush margin) is folded into ``common_db`` — bounded by the +/-6 dB
    clamp, at most ``_LEVEL_TP_SAFETY_RETRIES`` corrections — and pass 2
    re-renders, so the returned master is always exactly
    ``render_master(levelled_plan)``. No limiter and no tanh run on the
    master (issue #49: "limiter: none if attenuated instead (report);
    tanh safety GR only" — tanh safety remains the standalone R2 path);
    if the +/-6 dB clamp cannot reach the ceiling the breach is reported
    via ``report.true_peak_pass``, not hidden by a waveshaper.

    Raises ``ValueError`` for a non-master-ready plan (via
    ``render_master``), a silent master track (integrated -inf: nothing
    to level), or a track shorter than the 3 s boundary window. Gate
    failures after levelling (e.g. a trim clamped at +/-4 dB leaving a
    residual) are reported on the :class:`LevellingReport`, not raised.
    """
    pass1 = render_master(plan)
    sr = pass1.sr
    before: list[tuple[float, float]] = []
    for entry in pass1.timeline:
        integrated, true_peak = _slice_measurement(pass1.pcm, entry, sr)
        if not math.isfinite(integrated):
            raise ValueError(
                f"plan.tracks[{entry.input_index}]: master track is silent "
                "(integrated -inf LUFS); cannot level it"
            )
        before.append((integrated, true_peak))
    tracks = plan.master_tracks
    existing_trims = [float(track.schedule.gains.trim_db) for track in tracks]
    existing_commons = [float(track.schedule.gains.common_db) for track in tracks]
    median_i = median([integrated for integrated, _tp in before])
    final_trims: dict[int, float] = {}
    post_trim_tps: list[float] = []
    for track, existing_trim, (integrated, true_peak) in zip(
        tracks, existing_trims, before, strict=True
    ):
        final_trim = _clamp(
            existing_trim + (median_i - integrated), -LEVEL_TRIM_MAX_DB, LEVEL_TRIM_MAX_DB
        )
        final_trims[track.input_index] = float(final_trim)
        post_trim_tps.append(true_peak + (final_trim - existing_trim))
    common_formula_delta = _clamp(
        TRUE_PEAK_CEILING_DBTP - median(post_trim_tps), -LEVEL_COMMON_MAX_DB, LEVEL_COMMON_MAX_DB
    )
    common_db = _clamp(
        median(existing_commons) + common_formula_delta,
        -LEVEL_COMMON_MAX_DB,
        LEVEL_COMMON_MAX_DB,
    )
    common_presafety_db = common_db

    # Pass 2 (plus bounded TP-safety corrections folded into common_db).
    tp_safety_gain_db = 0.0
    pass2 = render_master(_with_level_gains(plan, final_trims, common_db))
    for _retry in range(_LEVEL_TP_SAFETY_RETRIES):
        master_tp = measure_loudness(pass2.pcm, sr).true_peak_dbfs
        if master_tp <= TRUE_PEAK_CEILING_DBTP:
            break
        excess_db = master_tp - TRUE_PEAK_CEILING_DBTP + _POST_CRUSH_TP_MARGIN_DB
        cut_db = min(excess_db, common_db + LEVEL_COMMON_MAX_DB)
        if cut_db <= 0.0:
            break
        common_db -= cut_db
        tp_safety_gain_db -= cut_db
        pass2 = render_master(_with_level_gains(plan, final_trims, common_db))

    after: list[tuple[float, float]] = [
        _slice_measurement(pass2.pcm, entry, sr) for entry in pass2.timeline
    ]
    master_before = measure_loudness(pass1.pcm, sr)
    master_after = measure_loudness(pass2.pcm, sr)
    adjacent_before, range_before = _adjacent_and_range(
        tuple(integrated for integrated, _tp in before)
    )
    adjacent_after, range_after = _adjacent_and_range(
        tuple(integrated for integrated, _tp in after)
    )
    report = LevellingReport(
        tracks=tuple(
            TrackLevelling(
                input_index=track.input_index,
                integrated_before_lufs=float(integrated_before),
                true_peak_before_dbtp=float(tp_before),
                trim_db=float(final_trims[track.input_index]),
                integrated_after_lufs=float(integrated_after),
                true_peak_after_dbtp=float(tp_after),
            )
            for track, (integrated_before, tp_before), (integrated_after, tp_after) in zip(
                tracks, before, after, strict=True
            )
        ),
        common_db=float(common_db),
        common_presafety_db=float(common_presafety_db),
        tp_safety_gain_db=float(tp_safety_gain_db),
        median_integrated_before_lufs=float(median_i),
        median_true_peak_before_dbtp=float(median([tp for _i, tp in before])),
        master_integrated_before_lufs=float(master_before.integrated_lufs),
        master_integrated_after_lufs=float(master_after.integrated_lufs),
        master_true_peak_before_dbtp=float(master_before.true_peak_dbfs),
        master_true_peak_after_dbtp=float(master_after.true_peak_dbfs),
        adjacent_before_lu=adjacent_before,
        adjacent_after_lu=adjacent_after,
        range_before_lu=range_before,
        range_after_lu=range_after,
        boundary_steps=_boundary_step_pair(pass1.pcm, pass2.pcm, pass2.timeline, sr),
    )
    return LevelledMaster(
        master=pass2, plan=_with_level_gains(plan, final_trims, common_db), report=report
    )


def level_collection(plan: CollectionPlan) -> LevelledCollection:
    """Level a collection (C3, issue #49): levelled master + standalones.

    Master-ready plans go through :func:`level_master`; standalone loops
    are then the R2 staging over the levelled plan, so every fitted
    track's loop carries the same trim/common constants as its master
    schedule (constant, unramped) and outliers carry the common constant
    (see :class:`LevelledCollection`). Non-master-ready plans return
    unlevelled loops with ``master``/``report`` ``None``.
    """
    if not plan.master_ready:
        return LevelledCollection(
            plan=plan, master=None, loops=render_collection_loops(plan), report=None
        )
    levelled = level_master(plan)
    return LevelledCollection(
        plan=levelled.plan,
        master=levelled.master,
        loops=render_collection_loops(levelled.plan),
        report=levelled.report,
    )


__all__ = [
    "FINALIZE_BITS",
    "GR_MAX_DB",
    "HISS_REL_RMS_DB",
    "HOOK_SKETCH_LABEL",
    "JOIN_DIP_DB",
    "JOIN_LEAD_GATE_S",
    "JOIN_MORPH_S",
    "LEVEL_ADJACENT_MAX_LU",
    "LEVEL_BOUNDARY_MAX_LU",
    "LEVEL_BOUNDARY_WINDOW_S",
    "LEVEL_COMMON_MAX_DB",
    "LEVEL_RANGE_MAX_LU",
    "LEVEL_TRIM_MAX_DB",
    "SEAM_BAND_HI_HZ",
    "SEAM_BAND_LO_HZ",
    "SEAM_INTERNAL_PERCENTILE",
    "SEAM_INTERNAL_WINDOW_S",
    "SEAM_MAX_BAND_DBFS",
    "SEAM_MAX_SECOND_DIFF_FS",
    "SEAM_WRAP_HALF_S",
    "SEAM_XF_S",
    "TARGET_I_LUFS",
    "TRUE_PEAK_CEILING_DBTP",
    "BoundaryStep",
    "LevelledCollection",
    "LevelledMaster",
    "LevellingReport",
    "RenderedCollection",
    "RenderedMaster",
    "RenderedTrack",
    "SeamMetrics",
    "TrackLevelling",
    "TrackTimeline",
    "apply_seam",
    "finalize",
    "level_collection",
    "level_master",
    "render_collection",
    "render_collection_loops",
    "render_loop",
    "render_master",
    "render_range",
    "render_track",
    "seam_metrics",
]
