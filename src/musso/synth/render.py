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

Contract: ``state`` must be the state at ``t0`` — a fresh state with
``t0 == 0``, or the ``state_out`` of a render ending at ``t0`` — with
``state.sr == schedule.sr`` and its hiss LFSR seeded from the schedule
seed (``SynthState(seed=hiss_seed(schedule.seed), sr=schedule.sr)`` for
a standalone loop; collection renders thread one state across
schedules). ``trim_db``/``common_db`` are NOT applied here (pre-crush
caller gains, #43); ``transpose_st`` is applied at planning time (#42/
#47) to the loop-local notes; bells have no I1 schedule field yet (R3
placement, #45) so no bell bus is rendered; ``render_range`` itself
renders schedule-local spans without loop wrapping — wrapping is the
S7 seam blend (``render_loop``/``apply_seam``, #37) over the loop
length carried by the schedule (#42).

musso-cleanup derivations (DESIGN leaves these unpinned; each is named
where it lives): pad bar duration and chord voicing (below), pad phases
as a sequential fold over wow increments (split-exact by construction),
and the int16 full-scale mapping in ``finalize``.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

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

# --- S7 seam (issue #37; DESIGN Synth Seam + Appendix S6-S11) -------------
SEAM_XF_S = 0.08  # synth-spec Seam: extend-and-blend width xf = 80 ms
SEAM_WRAP_HALF_S = 0.05  # synth-spec Seam: metric wrap window ±50 ms
SEAM_INTERNAL_WINDOW_S = 0.1  # synth-spec Seam: internal windows are 100 ms
SEAM_INTERNAL_PERCENTILE = 99.0  # synth-spec Seam: internal-window 99th pct (#37)
SEAM_MAX_SECOND_DIFF_FS = 1.0  # synth-spec Seam: (a) absolute ceiling 1.0 FS, starter (P0.8 owns)
SEAM_BAND_LO_HZ = 5000.0  # synth-spec Seam: metric band (b) low edge 5 kHz (#37)
SEAM_BAND_HI_HZ = 10000.0  # synth-spec Seam: metric band (b) high edge 10 kHz (#37)
SEAM_MAX_BAND_DBFS = -40.0  # synth-spec Seam: (b) ceiling -40 dBFS, starter (P0.8 owns)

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


__all__ = [
    "FINALIZE_BITS",
    "SEAM_BAND_HI_HZ",
    "SEAM_BAND_LO_HZ",
    "SEAM_INTERNAL_PERCENTILE",
    "SEAM_INTERNAL_WINDOW_S",
    "SEAM_MAX_BAND_DBFS",
    "SEAM_MAX_SECOND_DIFF_FS",
    "SEAM_WRAP_HALF_S",
    "SEAM_XF_S",
    "SeamMetrics",
    "apply_seam",
    "finalize",
    "render_loop",
    "render_range",
    "seam_metrics",
]
