"""Own Basic Pitch ONNX inference glue (T2.2, issue #24).

Rewritten from the upstream ``basic_pitch`` 0.4.0 wheel sources
(``basic_pitch/inference.py`` + ``basic_pitch/note_creation.py`` +
``basic_pitch/constants.py``, wheel sha256 recorded in ``THIRD_PARTY.md``);
the P0.7 spike glue was promoted by rewrite only, never copied. Every
ported threshold is a named constant carrying a ``wheel ...:<line>``
source comment — no value here is invented or tuned.

Model I/O metadata, dumped from an ``InferenceSession`` built on the
vendored ``nmp.onnx`` (``get_inputs()`` / ``get_outputs()``; shapes come
from the model, never invented):

- input  ``serving_default_input_2:0``: shape ``['unk__749', 43844, 1]``,
  type ``tensor(float)``
- output ``StatefulPartitionedCall:2``: shape ``['unk__750', 172, 88]``,
  type ``tensor(float)`` — onset head (wheel ``inference.py:171-176`` maps
  ``:1``/``:2``/``:0`` to note/onset/contour)
- output ``StatefulPartitionedCall:1``: shape ``['unk__751', 172, 88]``,
  type ``tensor(float)`` — note (frame) head
- output ``StatefulPartitionedCall:0``: shape ``['unk__752', 172, 264]``,
  type ``tensor(float)`` — contour head

Per 2 s window the session therefore returns 172 frames: note and onset
heads at 1 bin/semitone x 88 semitones, contour head at 3 bins/semitone
x 88 semitones (264 bins). After windowing/unwrap (see below) the
returned arrays are trimmed to ``floor(n_samples * 86 / 22050)`` frames.

Melodia-trick decision (owed by DESIGN T2.x): **ON**, ported verbatim.
Wheel ``predict`` defaults ``melodia_trick=True``
(``wheel basic_pitch/inference.py:423``) and ``model_output_to_notes``
defaults it on likewise (``wheel basic_pitch/note_creation.py:56``);
T2.2 keeps the wheel default. The P0.7 spike did not use it — that was
spike code, not evidence. Revisit only on benchmark evidence (V2).

Failure policy: model load / inference errors -> ``None`` plus one
stderr line (the CLI never dies here; callers fall back to contour).
Programming errors (wrong sample rate, bad array shape/dtype, non-finite
samples, unexpected model output shapes) raise — no blanket swallow.
``onnxruntime`` and ``scipy`` are imported lazily inside the functions
that need them, so importing this module stays cheap.
"""

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from musso.model import load_model_path, verify_model

# --- wheel basic_pitch/constants.py -----------------------------------
FFT_HOP = 256  # wheel basic_pitch/constants.py:22
ANNOTATIONS_BASE_FREQUENCY = 27.5  # wheel basic_pitch/constants.py:29
ANNOTATIONS_N_SEMITONES = 88  # wheel basic_pitch/constants.py:30
AUDIO_SAMPLE_RATE = 22050  # wheel basic_pitch/constants.py:31
NOTES_BINS_PER_SEMITONE = 1  # wheel basic_pitch/constants.py:25
CONTOURS_BINS_PER_SEMITONE = 3  # wheel basic_pitch/constants.py:26
N_FREQ_BINS_NOTES = (
    ANNOTATIONS_N_SEMITONES * NOTES_BINS_PER_SEMITONE
)  # wheel basic_pitch/constants.py:33
N_FREQ_BINS_CONTOURS = (
    ANNOTATIONS_N_SEMITONES * CONTOURS_BINS_PER_SEMITONE
)  # wheel basic_pitch/constants.py:34
ANNOTATIONS_FPS = AUDIO_SAMPLE_RATE // FFT_HOP  # wheel basic_pitch/constants.py:38
ANNOT_N_FRAMES = ANNOTATIONS_FPS * 2  # wheel basic_pitch/constants.py:36,42 (2 s window)
AUDIO_N_SAMPLES = AUDIO_SAMPLE_RATE * 2 - FFT_HOP  # wheel basic_pitch/constants.py:45

# --- wheel basic_pitch/inference.py -----------------------------------
N_OVERLAPPING_FRAMES = 30  # wheel basic_pitch/inference.py:287
OVERLAP_SAMPLES = N_OVERLAPPING_FRAMES * FFT_HOP  # wheel basic_pitch/inference.py:288
HOP_SIZE = AUDIO_N_SAMPLES - OVERLAP_SAMPLES  # wheel basic_pitch/inference.py:289
LEADING_PAD_SAMPLES = OVERLAP_SAMPLES // 2  # wheel basic_pitch/inference.py:232
UNWRAP_TRIM_FRAMES = N_OVERLAPPING_FRAMES // 2  # wheel basic_pitch/inference.py:255
ONSET_THRESHOLD = 0.5  # wheel basic_pitch/inference.py:417
FRAME_THRESHOLD = 0.3  # wheel basic_pitch/inference.py:418
MINIMUM_NOTE_LENGTH_MS = 127.70  # wheel basic_pitch/inference.py:419
MELODIA_TRICK = True  # wheel basic_pitch/inference.py:423 (see module docstring)

# --- wheel basic_pitch/note_creation.py --------------------------------
MIDI_OFFSET = 21  # wheel basic_pitch/note_creation.py:40
MAX_FREQ_IDX = 87  # wheel basic_pitch/note_creation.py:43
ENERGY_TOL = 11  # wheel basic_pitch/note_creation.py:357
INFER_ONSETS_N_DIFF = 2  # wheel basic_pitch/note_creation.py:281

MIN_NOTE_LEN_FRAMES = int(
    round(MINIMUM_NOTE_LENGTH_MS / 1000 * (AUDIO_SAMPLE_RATE / FFT_HOP))
)  # wheel basic_pitch/inference.py:452

# ONNX output wiring (wheel basic_pitch/inference.py:167-181).
_ONNX_INPUT_NAME = "serving_default_input_2:0"
_ONNX_OUTPUT_NAMES = (
    "StatefulPartitionedCall:1",
    "StatefulPartitionedCall:2",
    "StatefulPartitionedCall:0",
)

_SESSION_CACHE: dict[str, Any] = {}


class _UnexpectedModelShapeError(RuntimeError):
    """Model ran but returned shapes we did not dump — a programming error."""


@dataclass(frozen=True)
class NoteEvent:
    """One decoded note: ``(start, duration, midi, confidence)``.

    Post-v1 source-cue additions (additive, defaults keep every legacy
    construction bit-identical): ``velocity`` in [0, 1] is the rendered
    amplitude of this note (1.0 = unaccented; assigned from source PCM
    onset energy by ``single`` — never from transcription confidence),
    and ``bend_start_st``/``bend_end_st`` are semitone pitch offsets at
    the note's start/end relative to ``midi`` (0.0 = no bend; a linear
    glide between them is rendered by the lead voice). Ranges are
    validated at the schedule/voice trust boundaries.
    """

    start: float
    duration: float
    midi: int
    confidence: float
    velocity: float = 1.0
    bend_start_st: float = 0.0
    bend_end_st: float = 0.0

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass(frozen=True)
class Transcription:
    """Basic Pitch result for one chunk at 22050 Hz.

    Shapes (frames = ``floor(n_samples * ANNOTATIONS_FPS / 22050)``,
    all ``float32``):

    - ``posteriorgram``: ``(frames, 264)`` — contour head, 3 bins/semitone
      x 88 semitones starting at 27.5 Hz. This is the posteriorgram A5
      (#19) consumes for its 3-bins-per-semitone pitch-class histogram.
    - ``note_frames``: ``(frames, 88)`` — note/frame head, 1 bin/semitone
      x 88, bin 0 = MIDI 21.
    - ``onset_frames``: ``(frames, 88)`` — onset head, same layout.
    - ``contour_f0``: ``(frames,)`` float32 Hz — per-frame argmax contour
      bin mapped through ``27.5 * 2**(bin/36)`` (unvoiced frames still
      carry their argmax; threshold on ``posteriorgram`` max to voice).
    - ``notes``: decoded notes sorted by ``(start, midi)``.
    """

    notes: tuple[NoteEvent, ...]
    posteriorgram: np.ndarray
    note_frames: np.ndarray
    onset_frames: np.ndarray
    contour_f0: np.ndarray

    @property
    def contour_posteriorgram(self) -> np.ndarray:
        """Alias for :attr:`posteriorgram` (the 264-bin contour head)."""
        return self.posteriorgram

    @property
    def note_posteriorgram(self) -> np.ndarray:
        """Alias for :attr:`note_frames` (the 88-bin note head)."""
        return self.note_frames


def _model_frames_to_time(n_frames: int) -> np.ndarray:
    """Frame index -> seconds. Ported from wheel note_creation.py:333-344."""
    original_times = np.arange(n_frames, dtype=np.float64) * FFT_HOP / AUDIO_SAMPLE_RATE
    window_numbers = np.floor(np.arange(n_frames) / ANNOT_N_FRAMES)
    window_offset = (FFT_HOP / AUDIO_SAMPLE_RATE) * (
        ANNOT_N_FRAMES - (AUDIO_N_SAMPLES / FFT_HOP)
    ) + 0.0018
    return original_times - window_offset * window_numbers


def _get_inferred_onsets(onsets: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Ported from wheel note_creation.py:281-303 (``n_diff=2``, :281)."""
    diffs: list[np.ndarray] = []
    for n in range(1, INFER_ONSETS_N_DIFF + 1):
        frames_appended = np.concatenate([np.zeros((n, frames.shape[1])), frames])
        diffs.append(frames_appended[n:, :] - frames_appended[:-n, :])
    frame_diff = np.min(diffs, axis=0)
    frame_diff[frame_diff < 0] = 0
    frame_diff[:INFER_ONSETS_N_DIFF, :] = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        frame_diff = np.max(onsets) * frame_diff / np.max(frame_diff)
    return np.max([onsets, frame_diff], axis=0)


def _output_to_notes_polyphonic(
    frames: np.ndarray,
    onsets: np.ndarray,
) -> list[tuple[int, int, int, float]]:
    """Decode heads to ``(start_frame, end_frame, midi, amplitude)``.

    Ported from wheel note_creation.py:347-498 with the wheel defaults:
    ``infer_onsets=True``, no min/max frequency constraint (the
    ``constrain_frequency`` step at :306-330 is a no-op for ``None``),
    ``min_note_len`` from :452, melodia trick per :436-496.
    """
    from scipy.signal import argrelmax  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]  # wheel :386 (lazy)

    n_frames = frames.shape[0]
    onsets = _get_inferred_onsets(onsets, frames)

    peak_thresh_mat = np.zeros(onsets.shape)
    peaks = argrelmax(onsets, axis=0)
    peak_thresh_mat[peaks] = onsets[peaks]

    onset_idx = np.where(peak_thresh_mat >= ONSET_THRESHOLD)
    onset_time_idx = onset_idx[0][::-1]
    onset_freq_idx = onset_idx[1][::-1]

    remaining_energy = frames.copy()

    note_events: list[tuple[int, int, int, float]] = []
    for note_start_idx, freq_idx in zip(onset_time_idx, onset_freq_idx, strict=True):
        if note_start_idx >= n_frames - 1:
            continue
        i = note_start_idx + 1
        k = 0
        while i < n_frames - 1 and k < ENERGY_TOL:
            if remaining_energy[i, freq_idx] < FRAME_THRESHOLD:
                k += 1
            else:
                k = 0
            i += 1
        i -= k
        if i - note_start_idx <= MIN_NOTE_LEN_FRAMES:
            continue
        remaining_energy[note_start_idx:i, freq_idx] = 0
        if freq_idx < MAX_FREQ_IDX:
            remaining_energy[note_start_idx:i, freq_idx + 1] = 0
        if freq_idx > 0:
            remaining_energy[note_start_idx:i, freq_idx - 1] = 0
        amplitude = float(np.mean(frames[note_start_idx:i, freq_idx]))
        note_events.append((int(note_start_idx), int(i), int(freq_idx + MIDI_OFFSET), amplitude))

    if MELODIA_TRICK:
        energy_shape = remaining_energy.shape
        while np.max(remaining_energy) > FRAME_THRESHOLD:
            i_mid, freq_idx = np.unravel_index(np.argmax(remaining_energy), energy_shape)
            remaining_energy[i_mid, freq_idx] = 0
            i = i_mid + 1
            k = 0
            while i < n_frames - 1 and k < ENERGY_TOL:
                if remaining_energy[i, freq_idx] < FRAME_THRESHOLD:
                    k += 1
                else:
                    k = 0
                remaining_energy[i, freq_idx] = 0
                if freq_idx < MAX_FREQ_IDX:
                    remaining_energy[i, freq_idx + 1] = 0
                if freq_idx > 0:
                    remaining_energy[i, freq_idx - 1] = 0
                i += 1
            i_end = i - 1 - k
            i = i_mid - 1
            k = 0
            while i > 0 and k < ENERGY_TOL:
                if remaining_energy[i, freq_idx] < FRAME_THRESHOLD:
                    k += 1
                else:
                    k = 0
                remaining_energy[i, freq_idx] = 0
                if freq_idx < MAX_FREQ_IDX:
                    remaining_energy[i, freq_idx + 1] = 0
                if freq_idx > 0:
                    remaining_energy[i, freq_idx - 1] = 0
                i -= 1
            i_start = i + 1 + k
            if i_end - i_start <= MIN_NOTE_LEN_FRAMES:
                continue
            amplitude = float(np.mean(frames[i_start:i_end, freq_idx]))
            note_events.append((int(i_start), int(i_end), int(freq_idx + MIDI_OFFSET), amplitude))

    return note_events


def _load_session(path: Path) -> Any:
    import onnxruntime as ort  # pyright: ignore[reportMissingTypeStubs]  # lazy import

    key = str(path)
    cached = _SESSION_CACHE.get(key)
    if cached is not None:
        return cached
    options = ort.SessionOptions()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(  # pyright: ignore[reportUnknownMemberType]
        str(path),
        sess_options=options,  # pyright: ignore[reportUnknownArgumentType]
        providers=["CPUExecutionProvider"],
    )
    _SESSION_CACHE[key] = session
    return session


def _run_windows(session: Any, pcm: np.ndarray) -> dict[str, np.ndarray]:
    """Window, run, and unwrap. Ported from wheel inference.py:184-298."""
    original_length = pcm.shape[0]
    padded = np.concatenate([np.zeros(LEADING_PAD_SAMPLES, dtype=np.float32), pcm])
    collected: dict[str, list[np.ndarray]] = {"note": [], "onset": [], "contour": []}
    for start in range(0, padded.shape[0], HOP_SIZE):
        window = padded[start : start + AUDIO_N_SAMPLES]
        if window.shape[0] < AUDIO_N_SAMPLES:
            window = np.pad(window, (0, AUDIO_N_SAMPLES - window.shape[0]))
        batch = window.reshape(1, AUDIO_N_SAMPLES, 1).astype(np.float32, copy=False)
        results = session.run(list(_ONNX_OUTPUT_NAMES), {_ONNX_INPUT_NAME: batch})
        for key, value in zip(("note", "onset", "contour"), results, strict=True):
            collected[key].append(np.asarray(value))

    unwrapped: dict[str, np.ndarray] = {}
    n_frames_original = int(np.floor(original_length * (ANNOTATIONS_FPS / AUDIO_SAMPLE_RATE)))
    for key, parts in collected.items():
        output = np.concatenate(parts)
        if UNWRAP_TRIM_FRAMES > 0:
            output = output[:, UNWRAP_TRIM_FRAMES:-UNWRAP_TRIM_FRAMES, :]
        unwrapped[key] = np.ascontiguousarray(
            output.reshape(output.shape[0] * output.shape[1], output.shape[2])[
                :n_frames_original, :
            ],
            dtype=np.float32,
        )
    return unwrapped


def transcribe(
    pcm_chunk22050: np.ndarray,
    sr: int,
    *,
    model_path: Path | None = None,
    report: TextIO | None = None,
) -> Transcription | None:
    """Transcribe one mono chunk at 22050 Hz; ``None`` on model failure.

    ``model_path`` overrides the vendored model (still sha256-verified
    against the pin); it exists so the bad-path failure mode is testable.
    Load/inference errors print one line to ``report`` (stderr when
    ``None``) and return ``None``.
    Bad caller input (sample rate, shape, dtype, non-finite samples)
    raises ``TypeError``/``ValueError``.
    """
    if sr != AUDIO_SAMPLE_RATE:
        raise ValueError(f"transcribe expects sr={AUDIO_SAMPLE_RATE}, got sr={sr!r}")
    if not isinstance(pcm_chunk22050, np.ndarray):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"transcribe expects a numpy array, got {type(pcm_chunk22050).__name__}")
    if pcm_chunk22050.ndim != 1:
        raise ValueError(f"transcribe expects a 1-D mono chunk, got shape {pcm_chunk22050.shape}")
    if pcm_chunk22050.size == 0:
        raise ValueError("transcribe expects a non-empty chunk")
    if np.iscomplexobj(pcm_chunk22050) or pcm_chunk22050.dtype == object:
        raise TypeError(
            f"transcribe expects real numeric samples, got dtype {pcm_chunk22050.dtype}"
        )
    pcm = pcm_chunk22050.astype(np.float32, copy=False)
    if not np.isfinite(pcm).all():
        raise ValueError("transcribe expects finite samples")

    try:
        path = load_model_path() if model_path is None else verify_model(model_path)
        session = _load_session(path)
        outputs = _run_windows(session, pcm)
        note_frames = outputs["note"]
        onset_frames = outputs["onset"]
        contour = outputs["contour"]
        if (
            note_frames.ndim != 2
            or note_frames.shape[1] != N_FREQ_BINS_NOTES
            or onset_frames.shape != note_frames.shape
            or contour.ndim != 2
            or contour.shape[1] != N_FREQ_BINS_CONTOURS
            or contour.shape[0] != note_frames.shape[0]
        ):
            raise _UnexpectedModelShapeError(
                f"unexpected model output shapes: note={note_frames.shape} "
                f"onset={onset_frames.shape} contour={contour.shape}"
            )
    except _UnexpectedModelShapeError:
        raise
    except Exception as exc:  # load/inference failure: never kill the CLI here
        print(f"transcription failed: {exc}", file=report if report is not None else sys.stderr)
        return None

    if note_frames.shape[0] > 0:
        contour_bins = np.argmax(contour, axis=1)
        contour_f0 = (
            ANNOTATIONS_BASE_FREQUENCY * 2.0 ** (contour_bins / (12 * CONTOURS_BINS_PER_SEMITONE))
        ).astype(np.float32)
    else:
        contour_f0 = np.zeros(0, dtype=np.float32)

    # Note decode is our glue over the heads: a decode programming error
    # must raise, so it stays outside the load/inference try above.
    frame_events = (
        _output_to_notes_polyphonic(note_frames, onset_frames) if note_frames.shape[0] else []
    )
    times = _model_frames_to_time(contour.shape[0])
    notes = tuple(
        sorted(
            (
                NoteEvent(
                    start=float(times[start_idx]),
                    duration=float(times[end_idx] - times[start_idx]),
                    midi=midi,
                    confidence=confidence,
                )
                for start_idx, end_idx, midi, confidence in frame_events
            ),
            key=lambda note: (note.start, note.midi),
        )
    )

    return Transcription(
        notes=notes,
        posteriorgram=contour,
        note_frames=note_frames,
        onset_frames=onset_frames,
        contour_f0=contour_f0,
    )


# --- T2.3 (issue #25): note post-processing -> loop-ready melody line -----
# Everything below is appended by #25; the #24 inference glue above is
# untouched. Starter values here are calibrated by V2/V6 (DESIGN T2.x).

LEAD_BAND_LOW_MIDI = 69  # lead register band, starter (#25; DESIGN T2.x)
LEAD_BAND_HIGH_MIDI = 79  # lead register band, starter (#25; DESIGN T2.x)
MIN_GAP_FLOOR_S = 0.03  # min-gap floor, seconds (#25)
MIN_GAP_MEDIAN_IOI_FRACTION = 0.3  # min-gap = max(floor, fraction x median IOI) (#25)
DOMINANT_LINE_PREDECESSOR_WINDOW = 8  # DP predecessor window k, O(n x k) (#25)


@dataclass(frozen=True)
class ProcessedLine:
    """Loop-ready melody line produced by :func:`postprocess`.

    - ``notes``: dominant-line notes in loop-local time (first phrase
      note at t=0), whole-line octave-transposed, min-gap thinned.
      Same ``NoteEvent`` shape as the input.
    - ``phrase_len_s``: seconds from the first phrase note's onset to
      the last phrase note's end (loop-local). Bounds only: repetition
      to fill a loop, breath gaps and placement are R1's (#42).
    - ``transpose_st``: the single whole-line octave shift applied to
      every note's MIDI (always a multiple of 12).
    - ``min_gap_s``: the min-gap actually enforced,
      ``max(0.03, 0.3 x median IOI)`` with NO upper cap.
    """

    notes: tuple[NoteEvent, ...]
    phrase_len_s: float
    transpose_st: int
    min_gap_s: float


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _dominant_line(notes: tuple[NoteEvent, ...]) -> tuple[NoteEvent, ...]:
    """Dominant melodic line via a conf x dur x continuity DP, O(n x k).

    Nodes are the notes sorted by (start, midi). An edge i -> j needs
    ``j.start > i.start`` (strict, so polyphony at one onset contributes
    one line note) and i among the ``DOMINANT_LINE_PREDECESSOR_WINDOW``
    nearest predecessors of j. Continuity(i, j) in (0, 1] discounts
    pitch leaps (per octave) and idle gaps (per median IOI); overlapping
    predecessors get no time penalty (legato BP durations overlap).
    ``dp[j] = conf_j x dur_j + max_i(dp[i] x continuity(i, j))``; the
    line is the backtrack from the best chain ending at the
    latest-starting note (among notes at that start, the highest dp).
    Ending at the segment tail — not the global dp argmax, which
    saturates under the continuity discount — keeps trailing notes.
    Starter weights; calibration V2/V6.
    """
    import math

    n = len(notes)
    if n <= 1:
        return notes
    positive_iois = [
        notes[i + 1].start - notes[i].start
        for i in range(n - 1)
        if notes[i + 1].start > notes[i].start
    ]
    scale = _median(positive_iois) if positive_iois else 0.0
    if scale <= 0.0:
        scale = _median([note.duration for note in notes])
    if scale <= 0.0:
        scale = 1.0

    salience = [note.confidence * note.duration for note in notes]
    scores = [0.0] * n
    previous = [-1] * n
    for j in range(n):
        # -1.0 (below any attainable value): always link to the best
        # predecessor when one exists, even at zero salience upstream.
        best_value = -1.0
        best_index = -1
        considered = 0
        for i in range(j - 1, -1, -1):
            if notes[i].start >= notes[j].start:
                continue
            considered += 1
            gap = notes[j].start - notes[i].end
            continuity = math.exp(-abs(notes[j].midi - notes[i].midi) / 12.0) * math.exp(
                -max(0.0, gap) / scale
            )
            value = scores[i] * continuity
            if value > best_value:
                best_value = value
                best_index = i
            if considered >= DOMINANT_LINE_PREDECESSOR_WINDOW:
                break
        scores[j] = salience[j] + (best_value if best_index != -1 else 0.0)
        previous[j] = best_index

    end_index = max(range(n), key=lambda idx: (notes[idx].start, scores[idx], idx))
    line: list[NoteEvent] = []
    cursor = end_index
    while cursor != -1:
        line.append(notes[cursor])
        cursor = previous[cursor]
    line.reverse()
    return tuple(line)


def _protected_line_indices(line: tuple[NoteEvent, ...]) -> set[int]:
    """Indices thinning must not drop: repeated-note runs and phrase peaks.

    Protected: every note of a run of >=3 consecutive same-MIDI notes;
    the first pitch climax (max MIDI); the first salience climax
    (max conf x dur); and interior local salience maxima.
    """
    protected: set[int] = set()
    run_start = 0
    for idx in range(1, len(line) + 1):
        if idx == len(line) or line[idx].midi != line[run_start].midi:
            if idx - run_start >= 3:
                protected.update(range(run_start, idx))
            run_start = idx
    if line:
        protected.add(max(range(len(line)), key=lambda idx: (line[idx].midi, -idx)))
        protected.add(
            max(
                range(len(line)),
                key=lambda idx: (line[idx].confidence * line[idx].duration, -idx),
            )
        )
    salience = [note.confidence * note.duration for note in line]
    for idx in range(1, len(line) - 1):
        if salience[idx] >= salience[idx - 1] and salience[idx] >= salience[idx + 1]:
            protected.add(idx)
    return protected


def _thin_to_min_gap(line: tuple[NoteEvent, ...], min_gap_s: float) -> tuple[NoteEvent, ...]:
    """Salience thinning: enforce onset-to-onset IOI >= ``min_gap_s``.

    Repeatedly drop the lowest conf x dur note of any violating
    adjacent pair (ties drop the later note), never dropping a
    protected note (see :func:`_protected_line_indices`) while the
    other note is droppable; pairs of two protected notes are exempt.
    Onset-to-onset (not end-to-onset) is the reading that keeps fast
    legato 16ths alive: their silence gap is ~0 by construction.
    """
    if len(line) <= 1:
        return line
    protected = _protected_line_indices(line)
    kept = list(enumerate(line))  # (line index, note)
    while True:
        victim_pos: int | None = None
        victim_key: tuple[float, float, int] | None = None
        for pos in range(len(kept) - 1):
            left_idx, left = kept[pos]
            right_idx, right = kept[pos + 1]
            if right.start - left.start >= min_gap_s:
                continue
            if left_idx in protected and right_idx in protected:
                continue
            if left_idx in protected:
                victim = pos + 1
            elif right_idx in protected:
                victim = pos
            elif left.confidence * left.duration < right.confidence * right.duration:
                victim = pos
            else:
                victim = pos + 1
            note = kept[victim][1]
            key = (note.confidence * note.duration, note.start, kept[victim][0])
            if victim_key is None or key < victim_key:
                victim_key = key
                victim_pos = victim
        if victim_pos is None:
            return tuple(note for _, note in kept)
        del kept[victim_pos]


def _whole_line_octave_shift(notes: tuple[NoteEvent, ...]) -> int:
    """One whole-line octave shift minimising total movement.

    Candidates are octave shifts k x 12 for k in -4..4 plus the
    octave-rounded band-fit shifts that would align the line's min,
    max, or median MIDI with the band edges/centre. Cost of a shift is
    the summed distance of shifted notes outside the band,
    ``sum(|m - clamp(m, 69, 79)|)``: minimising it puts as much of the
    line inside the lead register as one shift allows, without ever
    folding notes individually (intervals and pitch classes are
    preserved exactly). Ties go to the smaller |shift|, then the
    smaller shift. Octave-only because register folding must not
    retune the melody's key; key shifts are planning's job (C1).
    """
    import math

    if not notes:
        return 0
    midis = [note.midi for note in notes]
    candidates = {12 * k for k in range(-4, 5)}
    for target in (
        LEAD_BAND_LOW_MIDI - min(midis),
        LEAD_BAND_HIGH_MIDI - max(midis),
        (LEAD_BAND_LOW_MIDI + LEAD_BAND_HIGH_MIDI) // 2 - _median([float(m) for m in midis]),
    ):
        candidates.add(12 * math.floor(target / 12 + 0.5))

    def cost(shift: int) -> int:
        return sum(
            abs(midi + shift - min(max(midi + shift, LEAD_BAND_LOW_MIDI), LEAD_BAND_HIGH_MIDI))
            for midi in midis
        )

    return min(candidates, key=lambda shift: (cost(shift), abs(shift), shift))


def _phrase_prefix_length(
    line: tuple[NoteEvent, ...],
    *,
    target_phrase_len_s: float | None,
    bar_period_s: float | None,
    bar_phase_s: float | None,
) -> int:
    """Number of leading notes forming the phrase (bounds only).

    Without a target the whole line is the phrase. With one, each cut
    after note ``i`` (or no cut) is scored by |phrase_len - target|
    plus, when a bar grid is supplied, the distance from the phrase
    end to the nearest downbeat; ties go to the candidate preceded by
    the largest IOI gap (notes[j].start - notes[j-1].end), then to the
    earliest cut. R1 (#42) owns repetition/placement/breath gaps and
    #18 owns bar-grid estimation, so the grid arrives as parameters.
    """
    if target_phrase_len_s is None or len(line) <= 1:
        return len(line)
    origin = line[0].start

    def downbeat_distance(moment: float) -> float:
        if bar_period_s is None or bar_phase_s is None:
            return 0.0
        rel = (moment - bar_phase_s) % bar_period_s
        return min(rel, bar_period_s - rel)

    best_count = len(line)
    best_key: tuple[float, float, int] | None = None
    for count in range(1, len(line) + 1):
        phrase_end = line[count - 1].end
        length = phrase_end - origin
        gap_after = line[count].start - phrase_end if count < len(line) else 0.0
        score = abs(length - target_phrase_len_s) + downbeat_distance(phrase_end)
        key = (score, -gap_after, count)
        if best_key is None or key < best_key:
            best_key = key
            best_count = count
    return best_count


def postprocess(
    notes: list[NoteEvent] | tuple[NoteEvent, ...],
    *,
    target_phrase_len_s: float | None = None,
    bar_period_s: float | None = None,
    bar_phase_s: float | None = None,
) -> ProcessedLine:
    """Note post-processing -> loop-ready melody line (T2.3, issue #25).

    Pipeline, in order: sort by (start, midi); dominant-line DP
    (conf x dur x continuity, O(n x k)); min-gap salience thinning
    with ``min_gap = max(0.03, 0.3 x median IOI)`` and NO upper cap;
    ONE whole-line octave transpose into the MIDI 69-79 lead band
    minimising total movement (per-note folding forbidden); phrase
    cut near ``target_phrase_len_s`` (largest IOI gap / downbeat when
    a bar grid is supplied). Output notes are loop-local (first phrase
    note at t=0); IOIs and durations of kept notes are preserved
    exactly and pitches change only by the single transpose shift.

    Deferred, by design: repetition to fill / breath gaps / loop
    assembly are R1's (#42) — this task owns phrase BOUNDS only, and
    never time-stretches. No chord snapping happens here: the input
    is the transcribed melody (``melody_source=transcribed``), and
    snapping belongs only to the contour->chord-tone fallback path.
    Bar-grid estimation is #18's; pass ``bar_period_s``/``bar_phase_s``
    (both or neither) to let the phrase cut favour downbeats.

    Raises ``ValueError`` on non-finite/negative note fields or a
    non-positive target/bar period.
    """
    import math

    for note in notes:
        if (
            not math.isfinite(note.start)
            or not math.isfinite(note.duration)
            or not math.isfinite(note.confidence)
            or note.duration < 0.0
            or note.confidence < 0.0
        ):
            raise ValueError(f"postprocess expects finite start/duration/confidence >= 0: {note!r}")
    if target_phrase_len_s is not None and (
        not math.isfinite(target_phrase_len_s) or target_phrase_len_s <= 0.0
    ):
        raise ValueError(
            f"target_phrase_len_s must be positive and finite: {target_phrase_len_s!r}"
        )
    if (bar_period_s is None) != (bar_phase_s is None):
        raise ValueError("bar_period_s and bar_phase_s must be given together")
    if bar_period_s is not None and (not math.isfinite(bar_period_s) or bar_period_s <= 0.0):
        raise ValueError(f"bar_period_s must be positive and finite: {bar_period_s!r}")
    if bar_phase_s is not None and not math.isfinite(bar_phase_s):
        raise ValueError(f"bar_phase_s must be finite: {bar_phase_s!r}")

    ordered = tuple(sorted(notes, key=lambda note: (note.start, note.midi)))
    if not ordered:
        return ProcessedLine(notes=(), phrase_len_s=0.0, transpose_st=0, min_gap_s=MIN_GAP_FLOOR_S)

    line = _dominant_line(ordered)
    iois = [line[i + 1].start - line[i].start for i in range(len(line) - 1)]
    min_gap_s = (
        max(MIN_GAP_FLOOR_S, MIN_GAP_MEDIAN_IOI_FRACTION * _median(iois))
        if iois
        else MIN_GAP_FLOOR_S
    )
    kept = _thin_to_min_gap(line, min_gap_s)
    transpose_st = _whole_line_octave_shift(kept)
    phrase_count = _phrase_prefix_length(
        kept,
        target_phrase_len_s=target_phrase_len_s,
        bar_period_s=bar_period_s,
        bar_phase_s=bar_phase_s,
    )
    phrase = kept[:phrase_count]
    origin = phrase[0].start
    loop_notes = tuple(
        NoteEvent(
            start=note.start - origin,
            duration=note.duration,
            midi=note.midi + transpose_st,
            confidence=note.confidence,
            velocity=note.velocity,
            bend_start_st=note.bend_start_st,
            bend_end_st=note.bend_end_st,
        )
        for note in phrase
    )
    return ProcessedLine(
        notes=loop_notes,
        phrase_len_s=phrase[-1].end - origin,
        transpose_st=transpose_st,
        min_gap_s=min_gap_s,
    )


# ==============================================================
# RMVPE dual-source promotion (T2.5, issue #27) — appended section.
#
# Own production rewrite of the P0.5 spike glue
# (P0.5 spike, #6; spike file deleted after this promotion); no
# spike code was copied. The recipe parameters replicate the RVC
# reference RMVPE implementation (``infer/lib/rmvpe.py``:
# MelSpectrogram + decode) as recorded in the spike header, rebuilt
# here with numpy/scipy only. #24 Basic Pitch glue above is untouched.
#
# Pipeline: 22050 Hz input -> resample to 16000 Hz with
# ``scipy.signal.resample_poly(pcm, 320, 441)`` (320/441 = 16000/22050
# in lowest terms; the spike's resampling method, retained) -> centred
# STFT magnitude (periodic Hann, win 1024, hop 160, reflect pad 512)
# -> HTK mel filterbank (128 bins, 30-8000 Hz, Slaney norm) ->
# ``log(max(mel, 1e-5))``, time padded to a multiple of 32 frames ->
# ONNX session (input ``[1, 128, time]`` float, output
# ``[_, _, 360]`` float salience, dumped from the real session) ->
# local-average cents decode (see ``_rmvpe_decode_f0``) at 100 fps
# (frame dt 160/16000 = 10 ms), 0 Hz = unvoiced.
#
# Median filter: the width was unpinned in the spike (DESIGN T2.x
# row); the spike's recorded choice is pinned here as the starter —
# per voiced frame, the median of voiced F0 within +-2 frames
# (``RMVPE_MEDIAN_HALF_WIDTH``; calibration owner V2/V6).
#
# Note segmentation: contiguous voiced runs of the median-filtered
# track, split where consecutive frames jump >= 0.7 st, runs shorter
# than 80 ms dropped (DESIGN starter, #6); note pitch = median frame
# pitch of the run, rounded.
#
# Dual-source selection (P0.5 Decision, PR #72): vocal-led segments
# take the RMVPE line, instrumental segments take the Basic Pitch
# line; if the preferred line is empty the other line is used (its
# source tag is reported). Agreement between the two lines boosts the
# reported confidence (see ``select_dual_source`` for the exact
# metric and boost formula). ``vocal_led`` is a caller input — no
# vocal/instrumental classifier exists in this issue's scope.
#
# Cache key: results persisted by future callers MUST be keyed by
# ``transcription_cache_key(pcm_hash, source_type, stage_version)``
# so the same PCM hash under different source types or transcription
# stage versions never collides. No new sidecar field is registered
# by #27: nothing persists RMVPE/dual-source results yet, and the
# minimal-schema rule (DESIGN C-29) forbids speculative fields; the
# owning writer task registers a field when it first persists one.
#
# Failure policy mirrors ``transcribe``: model load/inference errors
# -> ``None`` plus one stderr line; programming errors raise.
# ==============================================================
# Weights provenance (verified at fetch time by P0.5/#6 and re-verified
# for #27; full record in THIRD_PARTY.md). Never vendored into the repo.
RMVPE_MODEL_URL = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.onnx"
RMVPE_MODEL_SHA256 = "5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd"
RMVPE_MODEL_SIZE_BYTES = 361688443
RMVPE_MODEL_FILENAME = "rmvpe.onnx"

RMVPE_SOURCE_TYPE = "rmvpe"
BASIC_PITCH_SOURCE_TYPE = "basic-pitch"

# Reference-recipe constants (RVC ``infer/lib/rmvpe.py`` via the P0.5
# spike header). Calibration owner: V2/V6.
RMVPE_SAMPLE_RATE = 16000
RMVPE_HOP = 160
RMVPE_WIN = 1024
RMVPE_N_MELS = 128
RMVPE_FMIN_HZ = 30.0
RMVPE_FMAX_HZ = 8000.0
RMVPE_LOG_CLAMP = 1e-5
RMVPE_N_PITCH_BINS = 360
RMVPE_CENTS_OFFSET = 1997.3794084376191
RMVPE_CENTS_STEP = 20.0
RMVPE_CENTS_HALF_WIDTH = 4
RMVPE_VOICING_THRESHOLD = 0.03
RMVPE_FRAME_DT_S = RMVPE_HOP / RMVPE_SAMPLE_RATE  # 0.01 s (100 fps)

# Production-pinned starter (was unpinned in the spike; see section
# header). Owner: V2/V6.
RMVPE_MEDIAN_HALF_WIDTH = 2
RMVPE_SPLIT_ST = 0.7
RMVPE_MIN_NOTE_S = 0.08
RMVPE_MIN_NOTE_FRAMES = int(round(RMVPE_MIN_NOTE_S / RMVPE_FRAME_DT_S))  # 8

DUAL_SOURCE_AGREEMENT_TOLERANCE_S = 0.05

_RMVPE_SESSION_CACHE: dict[str, Any] = {}
_rmvpe_mel_filterbank_cache: np.ndarray | None = None
# str(path) -> (size, mtime_ns) already sha256-verified this process,
# so repeated calls do not re-hash 361 MB; a replaced file changes
# size/mtime and is re-verified.
_RMVPE_VERIFIED_CACHE: dict[str, tuple[int, int]] = {}


def rmvpe_model_path() -> Path:
    """Resolve the cached RMVPE weights path (never inside the repo).

    ``$RMVPE_MODEL_PATH`` wins; otherwise
    ``<musso cache dir>/models/rmvpe.onnx`` via
    :func:`musso.cache.cache_dir` (``$MUSSO_CACHE_DIR``, else
    ``$XDG_CACHE_HOME/musso``, else ``~/.cache/musso``).
    """
    import os

    override = os.environ.get("RMVPE_MODEL_PATH", "")
    if override:
        return Path(override).expanduser()
    from musso.cache import cache_dir

    return cache_dir() / "models" / RMVPE_MODEL_FILENAME


def verify_rmvpe_model(path: Path | None = None) -> Path:
    """Verify RMVPE weights at ``path`` against the pinned sha256.

    Raises :class:`musso.model.ModelError` when the file is missing,
    empty, or fails the pinned hash; returns the verified path.
    """
    from musso.model import ModelError, sha256_file

    target = rmvpe_model_path() if path is None else path
    if not target.is_file():
        raise ModelError(
            f"RMVPE model not found: {target} (fetch {RMVPE_MODEL_URL} "
            f"to that path; see THIRD_PARTY.md)"
        )
    if target.stat().st_size == 0:
        raise ModelError(f"RMVPE model is empty: {target}")
    stamp = (target.stat().st_size, target.stat().st_mtime_ns)
    if _RMVPE_VERIFIED_CACHE.get(str(target)) == stamp:
        return target
    actual = sha256_file(target)
    if actual != RMVPE_MODEL_SHA256:
        raise ModelError(
            f"RMVPE model sha256 mismatch: {target} "
            f"expected {RMVPE_MODEL_SHA256}, got {actual} "
            "(file is corrupt or was replaced)"
        )
    _RMVPE_VERIFIED_CACHE[str(target)] = stamp
    return target


@dataclass(frozen=True)
class RmvpeContour:
    """RMVPE F0 track at 100 fps for one 22050 Hz chunk.

    - ``f0_hz``: ``(frames,)`` float64 Hz, median-filtered; 0 = unvoiced.
    - ``voicing``: ``(frames,)`` float64 max salience per frame.
    """

    f0_hz: np.ndarray
    voicing: np.ndarray
    frame_dt_s: float = RMVPE_FRAME_DT_S
    analysis_sample_rate: int = RMVPE_SAMPLE_RATE

    @property
    def n_frames(self) -> int:
        return int(self.f0_hz.shape[0])


@dataclass(frozen=True)
class RmvpeTranscription:
    """RMVPE result: monophonic notes plus the F0 contour they came from."""

    notes: tuple[NoteEvent, ...]
    contour: RmvpeContour

    @property
    def f0_hz(self) -> np.ndarray:
        return self.contour.f0_hz

    @property
    def voicing(self) -> np.ndarray:
        return self.contour.voicing


def _validate_rmvpe_pcm(pcm_chunk22050: np.ndarray, sr: int) -> np.ndarray:
    """Shared caller-input validation for the RMVPE entry points."""
    if sr != AUDIO_SAMPLE_RATE:
        raise ValueError(f"RMVPE expects sr={AUDIO_SAMPLE_RATE}, got sr={sr!r}")
    if not isinstance(pcm_chunk22050, np.ndarray):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"RMVPE expects a numpy array, got {type(pcm_chunk22050).__name__}")
    if pcm_chunk22050.ndim != 1:
        raise ValueError(f"RMVPE expects a 1-D mono chunk, got shape {pcm_chunk22050.shape}")
    if pcm_chunk22050.size == 0:
        raise ValueError("RMVPE expects a non-empty chunk")
    if np.iscomplexobj(pcm_chunk22050) or pcm_chunk22050.dtype == object:
        raise TypeError(f"RMVPE expects real numeric samples, got dtype {pcm_chunk22050.dtype}")
    pcm = pcm_chunk22050.astype(np.float32, copy=False)
    if not np.isfinite(pcm).all():
        raise ValueError("RMVPE expects finite samples")
    return pcm


def _rmvpe_mel_filterbank() -> np.ndarray:
    """HTK mel filterbank (128 x 513), Slaney-normed, own implementation."""
    global _rmvpe_mel_filterbank_cache
    if _rmvpe_mel_filterbank_cache is not None:
        return _rmvpe_mel_filterbank_cache

    def hz_to_mel(freq: float) -> float:
        return 2595.0 * float(np.log10(1.0 + freq / 700.0))

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(RMVPE_FMIN_HZ), hz_to_mel(RMVPE_FMAX_HZ), RMVPE_N_MELS + 2)
    hz_points = np.array([mel_to_hz(float(m)) for m in mel_points])
    bin_freqs = np.fft.rfftfreq(RMVPE_WIN, d=1.0 / RMVPE_SAMPLE_RATE)
    left = hz_points[:-2, None]
    centre = hz_points[1:-1, None]
    right = hz_points[2:, None]
    up = (bin_freqs - left) / (centre - left)
    down = (right - bin_freqs) / (right - centre)
    weights = np.maximum(0.0, np.minimum(up, down))
    enorm = 2.0 / (hz_points[2:] - hz_points[:-2])
    _rmvpe_mel_filterbank_cache = (weights * enorm[:, None]).astype(np.float32)
    return _rmvpe_mel_filterbank_cache


def _rmvpe_stft_magnitude(audio16k: np.ndarray) -> np.ndarray:
    """Centred STFT magnitude (513 x T): reflect pad WIN/2, periodic Hann."""
    if audio16k.size < RMVPE_WIN:
        audio16k = np.pad(audio16k, (0, RMVPE_WIN - audio16k.size))
    padded = np.pad(audio16k, RMVPE_WIN // 2, mode="reflect")
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(RMVPE_WIN, dtype=np.float64) / RMVPE_WIN)
    frames = np.lib.stride_tricks.sliding_window_view(padded, RMVPE_WIN)[::RMVPE_HOP]
    spec = np.fft.rfft(frames * window, axis=1)
    return np.abs(spec).T.astype(np.float32)


def _rmvpe_decode_f0(salience: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local-average cents decode. ``salience``: (T, 360).

    Per frame: argmax pitch bin, weighted-average the cents grid over
    the +-4 bins around it (salience-weighted); frame is unvoiced when
    max salience <= 0.03. ``f0 = 10 * 2**(cents/1200)`` Hz, 0 when
    unvoiced. Returns ``(f0_hz, voicing)`` float64 arrays.
    """
    n_frames = int(salience.shape[0])
    if n_frames == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    voicing = salience.max(axis=1)
    best = np.argmax(salience, axis=1)
    half = RMVPE_CENTS_HALF_WIDTH
    width = 2 * half + 1
    # Padded salience edge bins are zero-weight; the cents grid is
    # extrapolated linearly so padded-bin indices map consistently.
    padded = np.pad(salience, ((0, 0), (half, half)))
    cents_grid = RMVPE_CENTS_OFFSET + RMVPE_CENTS_STEP * (
        np.arange(RMVPE_N_PITCH_BINS + 2 * half, dtype=np.float64) - half
    )
    starts = best  # padded coords: window is [best, best + width)
    frame_idx = np.arange(n_frames)
    gathered = np.stack([padded[frame_idx, starts + k] for k in range(width)], axis=1)  # (T, width)
    weights = gathered.sum(axis=1)
    weighted = (gathered * cents_grid[starts[:, None] + np.arange(width)]).sum(axis=1)
    cents = np.where(weights > 0, weighted / np.maximum(weights, 1e-12), 0.0)
    voiced = (voicing > RMVPE_VOICING_THRESHOLD) & (weights > 0)
    f0 = np.where(voiced, 10.0 * (2.0 ** (cents / 1200.0)), 0.0)
    return f0.astype(np.float64), voicing.astype(np.float64)


def _load_rmvpe_session(path: Path) -> Any:
    import onnxruntime as ort  # pyright: ignore[reportMissingTypeStubs]  # lazy import

    key = str(path)
    cached = _RMVPE_SESSION_CACHE.get(key)
    if cached is not None:
        return cached
    options = ort.SessionOptions()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(  # pyright: ignore[reportUnknownMemberType]
        str(path),
        sess_options=options,  # pyright: ignore[reportUnknownArgumentType]
        providers=["CPUExecutionProvider"],
    )
    _RMVPE_SESSION_CACHE[key] = session
    return session


def rmvpe_contour(
    pcm_chunk22050: np.ndarray,
    sr: int,
    *,
    model_path: Path | None = None,
    report: TextIO | None = None,
) -> RmvpeContour | None:
    """RMVPE F0 contour for one mono chunk at 22050 Hz; ``None`` on failure.

    Median-filtered F0 at 100 fps (0 = unvoiced) plus per-frame voicing
    (max salience). Model load/inference errors print one line to
    ``report`` (stderr when ``None``) and return ``None``; bad caller
    input raises, as in ``transcribe``.
    """
    from scipy.signal import resample_poly  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]  # lazy

    pcm = _validate_rmvpe_pcm(pcm_chunk22050, sr)
    audio16k = resample_poly(pcm, 320, 441).astype(np.float32)
    mel = _rmvpe_mel_filterbank() @ _rmvpe_stft_magnitude(audio16k)
    log_mel = np.log(np.maximum(mel, RMVPE_LOG_CLAMP))
    n_frames = int(log_mel.shape[1])
    n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
    if n_pad > 0:
        log_mel = np.pad(log_mel, ((0, 0), (0, n_pad)))

    try:
        path = verify_rmvpe_model(model_path)
        session = _load_rmvpe_session(path)
        input_name = str(session.get_inputs()[0].name)
        hidden = np.asarray(session.run(None, {input_name: log_mel[None, :, :]})[0])
        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[2] != RMVPE_N_PITCH_BINS:
            raise _UnexpectedModelShapeError(
                f"unexpected RMVPE model output shape: {hidden.shape} "
                f"(expected (1, time, {RMVPE_N_PITCH_BINS}))"
            )
        salience = hidden[0][:n_frames].astype(np.float64)
    except _UnexpectedModelShapeError:
        raise
    except Exception as exc:  # load/inference failure: never kill the CLI here
        print(
            f"rmvpe transcription failed: {exc}",
            file=report if report is not None else sys.stderr,
        )
        return None

    f0_raw, voicing = _rmvpe_decode_f0(salience)
    return RmvpeContour(
        f0_hz=median_filter_rmvpe_f0(f0_raw),
        voicing=voicing,
    )


def rmvpe_f0_track(
    pcm_chunk22050: np.ndarray,
    sr: int,
    *,
    model_path: Path | None = None,
) -> np.ndarray | None:
    """Median-filtered RMVPE F0 track (100 fps, 0 = unvoiced), or ``None``."""
    contour = rmvpe_contour(pcm_chunk22050, sr, model_path=model_path)
    return None if contour is None else contour.f0_hz


def median_filter_rmvpe_f0(
    f0_hz: np.ndarray,
    *,
    half_width: int = RMVPE_MEDIAN_HALF_WIDTH,
) -> np.ndarray:
    """Median of voiced F0 within +-``half_width`` frames, per voiced frame.

    Unvoiced frames (0 Hz) stay 0 and never enter a window's median.
    """
    if half_width < 0:
        raise ValueError(f"half_width must be a non-negative int, got {half_width!r}")
    track = np.asarray(f0_hz, dtype=np.float64)
    if track.ndim != 1:
        raise ValueError(f"median_filter_rmvpe_f0 expects a 1-D track, got {track.shape}")
    if not np.isfinite(track).all():
        raise ValueError("median_filter_rmvpe_f0 expects finite samples")
    if (track < 0).any():
        raise ValueError("median_filter_rmvpe_f0 expects F0 >= 0 (0 = unvoiced)")
    out = np.zeros_like(track)
    for i, value in enumerate(track):
        if value <= 0:
            continue
        window = track[max(0, i - half_width) : i + half_width + 1]
        out[i] = float(np.median(window[window > 0]))
    return out


def notes_from_rmvpe_f0(
    f0_hz: np.ndarray,
    voicing: np.ndarray | None = None,
    *,
    offset_s: float = 0.0,
) -> tuple[NoteEvent, ...]:
    """Segment a median-filtered RMVPE F0 track into monophonic notes.

    Contiguous voiced runs split where consecutive frames jump
    >= ``RMVPE_SPLIT_ST`` semitones; runs shorter than
    ``RMVPE_MIN_NOTE_FRAMES`` frames (80 ms) are dropped. Note pitch
    is the run's median MIDI, rounded. Confidence is the run's mean
    voicing clipped to [0, 1] when ``voicing`` is given, else 1.0.
    ``offset_s`` shifts all note times (e.g. a segment's start).
    """
    track = np.asarray(f0_hz, dtype=np.float64)
    if track.ndim != 1:
        raise ValueError(f"notes_from_rmvpe_f0 expects a 1-D track, got {track.shape}")
    if not np.isfinite(track).all():
        raise ValueError("notes_from_rmvpe_f0 expects finite samples")
    if (track < 0).any():
        raise ValueError("notes_from_rmvpe_f0 expects F0 >= 0 (0 = unvoiced)")
    voice: np.ndarray | None = None
    if voicing is not None:
        voice = np.asarray(voicing, dtype=np.float64)
        if voice.shape != track.shape:
            raise ValueError(f"voicing shape {voice.shape} != f0 shape {track.shape}")
        if not np.isfinite(voice).all():
            raise ValueError("notes_from_rmvpe_f0 expects finite voicing")
    offset = float(offset_s)
    if not np.isfinite(offset):
        raise ValueError("notes_from_rmvpe_f0 expects a finite offset_s")

    notes: list[NoteEvent] = []
    run_start: int | None = None

    def flush(run_end: int) -> None:
        if run_start is None or run_end - run_start < RMVPE_MIN_NOTE_FRAMES:
            return
        run_f0 = track[run_start:run_end]
        midis = 69.0 + 12.0 * np.log2(run_f0 / 440.0)
        confidence = 1.0
        if voice is not None:
            confidence = float(np.clip(np.mean(voice[run_start:run_end]), 0.0, 1.0))
        notes.append(
            NoteEvent(
                start=offset + run_start * RMVPE_FRAME_DT_S,
                duration=(run_end - run_start) * RMVPE_FRAME_DT_S,
                midi=int(round(float(np.median(midis)))),
                confidence=confidence,
            )
        )

    prev_cents: float | None = None
    for i, value in enumerate(track):
        if value <= 0:
            flush(i)
            run_start, prev_cents = None, None
            continue
        cents = 1200.0 * float(np.log2(value / 440.0))
        if (
            run_start is not None
            and prev_cents is not None
            and abs(cents - prev_cents) >= RMVPE_SPLIT_ST * 100.0
        ):
            flush(i)
            run_start = i
        if run_start is None:
            run_start = i
        prev_cents = cents
    flush(int(track.shape[0]))
    return tuple(notes)


# --- Post-v1 source-cue: syllable segmentation + PCM velocities ---------------
# notes_from_rmvpe_f0 segments by pitch jumps, which merges a bar of
# same-pitch syllabic flow into one long note. Syllable segmentation instead
# splits the RMVPE contour on voicing gaps (consonants/breaths), abrupt
# pitch jumps (>= RMVPE_SYLLABLE_SPLIT_ST), and optional caller onsets
# (BP), keeping each syllable's edge pitch as a bend relative to its
# median pitch. Starter pins; calibration owner: post-v1 syllable-beat fixture.
RMVPE_SYLLABLE_GAP_S = 0.03
RMVPE_SYLLABLE_MIN_DUR_S = 0.03
RMVPE_SYLLABLE_SPLIT_ST = 1.5
RMVPE_SYLLABLE_EDGE_FRAMES = 3
RMVPE_SYLLABLE_BEND_MAX_ST = 6.0
# Mean-voicing floor per syllable (starter, bench_syllable_beat-calibrated): below
# this RMVPE is mostly tracking accompaniment (bass roots) between
# syllables, not the voice.
RMVPE_SYLLABLE_MIN_VOICING = 0.15

# Per-note rendered velocity from source PCM onset energy (starter pins):
# RMS over the first VELOCITY_WINDOW_S of the note, normalised by the
# 90th-percentile note RMS of the set, floored so quiet notes stay audible.
VELOCITY_WINDOW_S = 0.12
VELOCITY_FLOOR = 0.3


def notes_from_rmvpe_syllables(
    f0_hz: np.ndarray,
    voicing: np.ndarray | None = None,
    *,
    offset_s: float = 0.0,
    gap_s: float = RMVPE_SYLLABLE_GAP_S,
    min_dur_s: float = RMVPE_SYLLABLE_MIN_DUR_S,
    split_st: float = RMVPE_SYLLABLE_SPLIT_ST,
    min_voicing: float = RMVPE_SYLLABLE_MIN_VOICING,
    onsets_s: tuple[float, ...] | list[float] = (),
) -> tuple[NoteEvent, ...]:
    """Segment an RMVPE F0 track into syllable notes (source-cue path).

    Contiguous voiced runs merge across unvoiced gaps shorter than
    ``gap_s``, then split at caller onsets (segment-local seconds) and
    at sustained pitch jumps (median of the next up-to-3 voiced frames
    vs the previous up-to-3, >= ``split_st`` semitones — single-frame
    octave flicker does not split). Runs shorter than ``min_dur_s``
    drop, as do runs whose mean voicing is below ``min_voicing``.
    Each syllable's pitch is its
    median MIDI (rounded); ``bend_start_st``/``bend_end_st`` are the
    median edge-frame pitches (up to ``RMVPE_SYLLABLE_EDGE_FRAMES``
    voiced frames) minus that MIDI, clamped to
    ``+-RMVPE_SYLLABLE_BEND_MAX_ST``. Confidence (and, until the caller
    reassigns it from PCM energy, velocity) is the run's mean voicing
    clipped to [0, 1], else 1.0. ``offset_s`` shifts all note times.
    """
    track = np.asarray(f0_hz, dtype=np.float64)
    if track.ndim != 1:
        raise ValueError(f"voiced track expects a 1-D track, got {track.shape}")
    if not np.isfinite(track).all():
        raise ValueError("voiced track expects finite samples")
    if (track < 0).any():
        raise ValueError("voiced track expects F0 >= 0 (0 = unvoiced)")
    voice: np.ndarray | None = None
    if voicing is not None:
        voice = np.asarray(voicing, dtype=np.float64)
        if voice.shape != track.shape:
            raise ValueError(f"voicing shape {voice.shape} != f0 shape {track.shape}")
        if not np.isfinite(voice).all():
            raise ValueError("voicing expects finite samples")
    offset = float(offset_s)
    if not math.isfinite(offset) or offset < 0.0:
        raise ValueError(f"offset_s must be finite and >= 0, got {offset_s!r}")
    for name, value in (("gap_s", gap_s), ("min_dur_s", min_dur_s), ("split_st", split_st)):
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    if not math.isfinite(float(min_voicing)) or not 0.0 <= float(min_voicing) <= 1.0:
        raise ValueError(f"min_voicing must be in [0, 1], got {min_voicing!r}")
    dt = RMVPE_FRAME_DT_S
    gap_frames = int(round(float(gap_s) / dt))
    min_frames = max(1, int(round(float(min_dur_s) / dt)))
    n = int(track.shape[0])
    midis = np.where(track > 0.0, 69.0 + 12.0 * np.log2(np.maximum(track, 1e-12) / 440.0), 0.0)

    voiced_runs: list[tuple[int, int]] = []
    start: int | None = None
    for i in range(n):
        if track[i] > 0.0:
            if start is None:
                start = i
        elif start is not None:
            voiced_runs.append((start, i))
            start = None
    if start is not None:
        voiced_runs.append((start, n))
    merged: list[tuple[int, int]] = []
    for run_start, run_end in voiced_runs:
        if merged and run_start - merged[-1][1] <= gap_frames:
            merged[-1] = (merged[-1][0], run_end)
        else:
            merged.append((run_start, run_end))

    onset_frames = [
        int(round((float(o) - offset) / dt)) for o in onsets_s if math.isfinite(float(o))
    ]
    notes: list[NoteEvent] = []
    for run_start, run_end in merged:
        splits = {run_start, run_end}
        for frame in onset_frames:
            if run_start + min_frames <= frame <= run_end - min_frames:
                splits.add(frame)
        run_voiced = [i for i in range(run_start, run_end) if track[i] > 0.0]
        for pos in range(1, len(run_voiced)):
            i = run_voiced[pos]
            prev_midis = [float(midis[j]) for j in run_voiced[max(0, pos - 3) : pos]]
            next_midis = [float(midis[j]) for j in run_voiced[pos : pos + 3]]
            if (
                abs(float(np.median(next_midis)) - float(np.median(prev_midis))) >= float(split_st)
                and i - run_start >= min_frames
                and run_end - i >= min_frames
            ):
                splits.add(i)
        bounds = sorted(splits)
        for seg_start, seg_end in zip(bounds, bounds[1:], strict=False):
            if seg_end - seg_start < min_frames:
                continue
            voiced_idx = [i for i in range(seg_start, seg_end) if track[i] > 0.0]
            if len(voiced_idx) < min_frames:
                continue
            seg_midis = [float(midis[i]) for i in voiced_idx]
            midi = int(round(float(np.median(seg_midis))))
            if not 0 <= midi <= 127:
                continue
            edge_n = min(RMVPE_SYLLABLE_EDGE_FRAMES, len(seg_midis))
            bend_start = float(np.median(seg_midis[:edge_n])) - midi
            bend_end = float(np.median(seg_midis[-edge_n:])) - midi
            confidence = 1.0
            if voice is not None:
                confidence = float(np.clip(np.mean(voice[seg_start:seg_end]), 0.0, 1.0))
                if confidence < float(min_voicing):
                    continue
            notes.append(
                NoteEvent(
                    start=offset + seg_start * dt,
                    duration=(seg_end - seg_start) * dt,
                    midi=midi,
                    confidence=confidence,
                    velocity=confidence if voice is not None else 1.0,
                    bend_start_st=float(
                        np.clip(bend_start, -RMVPE_SYLLABLE_BEND_MAX_ST, RMVPE_SYLLABLE_BEND_MAX_ST)
                    ),
                    bend_end_st=float(
                        np.clip(bend_end, -RMVPE_SYLLABLE_BEND_MAX_ST, RMVPE_SYLLABLE_BEND_MAX_ST)
                    ),
                )
            )
    return tuple(notes)


def velocities_from_pcm(
    notes: tuple[NoteEvent, ...] | list[NoteEvent],
    pcm: np.ndarray,
    sr: int,
    *,
    window_s: float = VELOCITY_WINDOW_S,
) -> tuple[float, ...]:
    """Per-note velocities from source PCM onset energy (starter pins).

    Velocity of a note is its RMS over the first ``window_s`` seconds
    (clipped to the note and the buffer), normalised by the
    90th-percentile RMS across ``notes`` and mapped into
    ``[VELOCITY_FLOOR, 1.0]``. Note times are PCM-local seconds. An
    all-silent set returns 1.0 per note (no accent information).
    """
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"sr must be a positive int, got {sr!r}")
    if not math.isfinite(float(window_s)) or float(window_s) <= 0.0:
        raise ValueError(f"window_s must be positive and finite, got {window_s!r}")
    signal = np.asarray(pcm, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(f"pcm expects a 1-D mono array, got shape {signal.shape}")
    if not np.isfinite(signal).all():
        raise ValueError("pcm expects finite samples")
    ordered = tuple(notes)
    if not ordered:
        return ()
    rms_values: list[float] = []
    for i, note in enumerate(ordered):
        if not math.isfinite(note.start) or not math.isfinite(note.duration):
            raise ValueError(f"notes[{i}] start/duration must be finite")
        if note.start < 0.0 or note.duration < 0.0:
            raise ValueError(f"notes[{i}] start/duration must be >= 0")
        lo = min(len(signal), max(0, int(round(note.start * sr))))
        hi = min(len(signal), int(round(min(note.end, note.start + float(window_s)) * sr)))
        if hi <= lo:
            rms_values.append(0.0)
        else:
            window = signal[lo:hi]
            rms_values.append(float(np.sqrt(np.mean(window * window))))
    ref = float(np.percentile(np.asarray(rms_values, dtype=np.float64), 90))
    if not math.isfinite(ref) or ref <= 0.0:
        return tuple(1.0 for _ in ordered)
    return tuple(
        float(np.clip(VELOCITY_FLOOR + (1.0 - VELOCITY_FLOOR) * (rms / ref), VELOCITY_FLOOR, 1.0))
        for rms in rms_values
    )


def transcribe_rmvpe(
    pcm_chunk22050: np.ndarray,
    sr: int,
    *,
    model_path: Path | None = None,
    report: TextIO | None = None,
) -> RmvpeTranscription | None:
    """RMVPE notes + contour for one mono chunk at 22050 Hz; ``None`` on failure."""
    contour = rmvpe_contour(pcm_chunk22050, sr, model_path=model_path, report=report)
    if contour is None:
        return None
    return RmvpeTranscription(
        notes=notes_from_rmvpe_f0(contour.f0_hz, contour.voicing),
        contour=contour,
    )


def dual_source_agreement(
    bp_notes: tuple[NoteEvent, ...] | list[NoteEvent],
    rmvpe_notes: tuple[NoteEvent, ...] | list[NoteEvent],
    *,
    tolerance_s: float = DUAL_SOURCE_AGREEMENT_TOLERANCE_S,
) -> float:
    """Pitch-class onset agreement between the BP and RMVPE note lines.

    Greedy match in Basic Pitch onset order: a BP note matches the
    closest still-unused RMVPE note with the same pitch class and
    onset within +-``tolerance_s`` (50 ms). Agreement is
    ``matched / max(len(bp_notes), len(rmvpe_notes))`` — 1.0 when both
    lines are empty (vacuous), 0.0 when exactly one is empty.
    """
    tolerance = float(tolerance_s)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError(f"tolerance_s must be finite and >= 0, got {tolerance_s!r}")
    bp = tuple(bp_notes)
    rm = tuple(rmvpe_notes)
    if not bp and not rm:
        return 1.0
    if not bp or not rm:
        return 0.0
    used: set[int] = set()
    matched = 0
    for note in sorted(bp, key=lambda n: (n.start, n.midi)):
        best_index: int | None = None
        best_dt = tolerance + 1e-9
        for index, candidate in enumerate(rm):
            if index in used or candidate.midi % 12 != note.midi % 12:
                continue
            dt = abs(candidate.start - note.start)
            if dt <= tolerance + 1e-9 and (best_index is None or dt < best_dt):
                best_index = index
                best_dt = dt
        if best_index is not None:
            used.add(best_index)
            matched += 1
    return matched / max(len(bp), len(rm))


@dataclass(frozen=True)
class DualSourceSelection:
    """Chosen note line for one segment under the dual-source rule."""

    notes: tuple[NoteEvent, ...]
    source: str
    agreement: float
    confidence: float
    vocal_led: bool

    @property
    def source_type(self) -> str:
        """Alias for :attr:`source` (``"rmvpe"`` or ``"basic-pitch"``)."""
        return self.source


def select_dual_source(
    bp_notes: tuple[NoteEvent, ...] | list[NoteEvent],
    rmvpe_notes: tuple[NoteEvent, ...] | list[NoteEvent],
    agreement: float | None = None,
    *,
    vocal_led: bool,
) -> DualSourceSelection:
    """Pure dual-source selection (P0.5 rule): vocal-led -> RMVPE line,
    instrumental -> Basic Pitch line; empty preferred line falls back
    to the other line (reported via ``source``).

    ``agreement`` is the metric defined by :func:`dual_source_agreement`
    (computed internally when ``None``). Confidence: the chosen line's
    duration-weighted mean note confidence ``base``, boosted toward 1
    by agreement — ``confidence = base + 0.5 * agreement * (1 - base)``
    (starter formula, calibration owner V2/V6); 0.0 when no notes.
    """
    bp = tuple(bp_notes)
    rm = tuple(rmvpe_notes)
    if agreement is None:
        score = dual_source_agreement(bp, rm)
    else:
        score = float(agreement)
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"agreement must be finite and in [0, 1], got {agreement!r}")
    preferred_source = RMVPE_SOURCE_TYPE if vocal_led else BASIC_PITCH_SOURCE_TYPE
    fallback_source = BASIC_PITCH_SOURCE_TYPE if vocal_led else RMVPE_SOURCE_TYPE
    preferred = rm if vocal_led else bp
    fallback = bp if vocal_led else rm
    if preferred:
        chosen, source = preferred, preferred_source
    elif fallback:
        chosen, source = fallback, fallback_source
    else:
        chosen, source = (), preferred_source
    total_duration = sum(note.duration for note in chosen)
    if chosen and total_duration > 0:
        base = (
            sum(note.duration * float(np.clip(note.confidence, 0.0, 1.0)) for note in chosen)
            / total_duration
        )
        confidence = float(base + 0.5 * score * (1.0 - base))
    else:
        confidence = 0.0
    return DualSourceSelection(
        notes=chosen,
        source=source,
        agreement=float(score),
        confidence=confidence,
        vocal_led=bool(vocal_led),
    )


@dataclass(frozen=True)
class DualSourceTranscription:
    """Both note lines for one chunk plus the dual-source selection over them."""

    selection: DualSourceSelection
    bp_notes: tuple[NoteEvent, ...]
    rmvpe_notes: tuple[NoteEvent, ...]

    @property
    def notes(self) -> tuple[NoteEvent, ...]:
        return self.selection.notes

    @property
    def source(self) -> str:
        return self.selection.source

    @property
    def agreement(self) -> float:
        return self.selection.agreement

    @property
    def confidence(self) -> float:
        return self.selection.confidence


def transcribe_dual_source(
    pcm_chunk22050: np.ndarray,
    sr: int,
    *,
    vocal_led: bool,
    bp_model_path: Path | None = None,
    rmvpe_model_path: Path | None = None,
    report: TextIO | None = None,
) -> DualSourceTranscription | None:
    """Run Basic Pitch and RMVPE on one chunk and select per the P0.5 rule.

    Returns ``None`` only when both models fail; a single failure
    leaves that line empty and selection falls back to the other.
    Bad caller input raises via the underlying entry points.
    """
    bp_result = transcribe(pcm_chunk22050, sr, model_path=bp_model_path, report=report)
    rm_result = transcribe_rmvpe(pcm_chunk22050, sr, model_path=rmvpe_model_path, report=report)
    if bp_result is None and rm_result is None:
        return None
    bp_notes = () if bp_result is None else bp_result.notes
    rm_notes = () if rm_result is None else rm_result.notes
    agreement = dual_source_agreement(bp_notes, rm_notes)
    selection = select_dual_source(bp_notes, rm_notes, agreement, vocal_led=vocal_led)
    return DualSourceTranscription(
        selection=selection,
        bp_notes=bp_notes,
        rmvpe_notes=rm_notes,
    )


def transcription_cache_key(pcm_hash: str, source_type: str, stage_version: str) -> str:
    """Cache key for a persisted transcription result.

    Format: ``transcription:<source_type>:v<stage_version>:<pcm_hash>``
    (pass ``stage_version`` bare, e.g. ``"1"``). Including the source
    type (``"rmvpe"`` / ``"basic-pitch"``) and the transcription stage
    version keeps dual-source results from colliding across sources
    or glue/threshold changes; bump ``stage_version`` whenever the
    producing glue changes (see the section header above).
    """
    for name, value in (
        ("pcm_hash", pcm_hash),
        ("source_type", source_type),
        ("stage_version", stage_version),
    ):
        if not value.strip():
            raise ValueError(f"transcription_cache_key expects non-empty {name}, got {value!r}")
    return f"transcription:{source_type}:v{stage_version}:{pcm_hash}"


# --- T2.6 (issue #28): melody confidence + contour persistence -----------
# Everything below is appended by #28; the #24 glue and #25 post-processing
# above are untouched. Starter values are calibrated by V2/V6 (DESIGN T2.x).

CONTOUR_VOICED_THRESHOLD = FRAME_THRESHOLD  # 0.3; rationale in contour_to_sidecar


def _check_notes_for_confidence(notes: tuple[NoteEvent, ...]) -> None:
    import math

    for note in notes:
        if (
            not math.isfinite(note.start)
            or not math.isfinite(note.duration)
            or not math.isfinite(note.confidence)
            or note.duration < 0.0
            or note.confidence < 0.0
        ):
            raise ValueError(
                f"melody_confidence expects finite start/duration/confidence "
                f"with duration/confidence >= 0: {note!r}"
            )


def _union_clipped_duration(notes: tuple[NoteEvent, ...], segment_duration_s: float) -> float:
    """Total time covered by ``notes`` (union, clipped to the segment)."""
    intervals: list[tuple[float, float]] = []
    for note in notes:
        start = min(max(note.start, 0.0), segment_duration_s)
        end = min(max(note.end, 0.0), segment_duration_s)
        if end > start:
            intervals.append((start, end))
    intervals.sort()
    total = 0.0
    current_start: float | None = None
    current_end = 0.0
    for start, end in intervals:
        if current_start is None:
            current_start, current_end = start, end
        elif start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    if current_start is not None:
        total += current_end - current_start
    return total


def melody_confidence(source: Transcription | ProcessedLine, segment_duration_s: float) -> float:
    """Melody confidence in [0, 1] per segment (T2.6, issue #28).

    Starter formula (DESIGN T2.x, melody confidence row), recorded here
    as the owning task requires — thresholds for the A6 grid are NOT
    pinned here (they are #22's, frozen at V6/#60), and the formula has
    no tunable constants beyond the definitional clamps below::

        melody_confidence = duration-weighted mean note confidence
                            x line-coverage
                            x dominant-line share

    - duration-weighted mean note confidence:
      ``sum(conf * dur) / sum(dur)`` over the dominant-line notes.
    - line-coverage: union time covered by the dominant-line notes
      (intervals clipped to ``[0, segment_duration_s]``, overlaps
      counted once) divided by ``segment_duration_s``.
    - dominant-line share: ``sum(dur of dominant notes) /
      sum(dur of all notes)``. For a :class:`ProcessedLine` input
      the notes already ARE the dominant line (selected by
      :func:`postprocess`, #25), so the share is 1.0 by
      construction; pass a raw :class:`Transcription` to penalise
      competing harmony/bass/noise note time. The dominant line
      for a ``Transcription`` is the same DP :func:`postprocess`
      uses (:func:`_dominant_line`).

    Empty or zero-duration notes score 0.0. The result is clamped
    to [0, 1] (BP confidences are frame means already in [0, 1];
    the clamp only guards out-of-range synthetic confidences).

    Raises ``TypeError`` for other input types and ``ValueError``
    on a non-positive/non-finite ``segment_duration_s`` or on
    non-finite/negative-duration/negative-confidence notes.
    Calibration: starter, V2 tightens / V6 freezes.
    """
    import math
    from typing import cast

    if not math.isfinite(segment_duration_s) or segment_duration_s <= 0.0:
        raise ValueError(f"segment_duration_s must be positive and finite: {segment_duration_s!r}")
    source_obj = cast(object, source)  # object view: runtime guard for untyped callers
    if isinstance(source_obj, Transcription):
        all_notes = source_obj.notes
        _check_notes_for_confidence(all_notes)
        dominant = _dominant_line(tuple(sorted(all_notes, key=lambda n: (n.start, n.midi))))
    elif isinstance(source_obj, ProcessedLine):
        all_notes = source_obj.notes
        _check_notes_for_confidence(all_notes)
        dominant = all_notes
    else:
        raise TypeError(
            f"melody_confidence expects Transcription or ProcessedLine, got {type(source).__name__}"
        )
    if not dominant:
        return 0.0
    dominant_duration = sum(note.duration for note in dominant)
    if dominant_duration <= 0.0:
        return 0.0
    weighted_mean_confidence = (
        sum(note.confidence * note.duration for note in dominant) / dominant_duration
    )
    coverage = _union_clipped_duration(dominant, segment_duration_s) / segment_duration_s
    all_duration = sum(note.duration for note in all_notes)
    dominant_share = dominant_duration / all_duration if all_duration > 0.0 else 0.0
    result = weighted_mean_confidence * coverage * dominant_share
    return min(1.0, max(0.0, result))


def _round_1dp_hz(value: float) -> float:
    """Round positive Hz to 1 decimal, JS-style half-up (DESIGN Synth)."""
    import math

    return math.floor(value * 10.0 + 0.5) / 10.0


def contour_to_sidecar(transcription: Transcription) -> dict[str, object]:
    """Persist a transcription's BP contour head as sidecar-ready lists.

    Returns ``{"f0_hz": [...], "voiced": [...]}`` — plain JSON types
    sized ``frames`` (~86 fps x 32 s ~ 2.8k values per segment,
    acceptable JSON; DESIGN T2.x contour persistence row):

    - ``f0_hz``: ``transcription.contour_f0`` per frame (the raw
      argmax contour-bin frequency, unvoiced frames included),
      rounded to 1 decimal Hz (JS-style half-up).
    - ``voiced``: per frame, ``posteriorgram`` frame max >=
      ``CONTOUR_VOICED_THRESHOLD``.

    Voicing rationale (starter, calibration V2/V6): posteriorgram
    bins are model probabilities in [0, 1], and ``FRAME_THRESHOLD``
    (0.3, wheel ``inference.py:418``) is the probability the wheel
    itself treats as "this frame carries pitch" when sustaining
    notes. Borrowing that scale point for the contour head avoids
    inventing a new magic number; it is a starter, not frozen,
    because the contour head (3 bins/semitone) is not the note
    head the wheel threshold was written for — V2 calibrates it
    against the synthetic benchmark.

    Raises ``ValueError`` on mismatched/non-finite/negative inputs.
    """
    posteriorgram = transcription.posteriorgram
    contour_f0 = transcription.contour_f0
    if posteriorgram.ndim != 2 or posteriorgram.shape[1] != N_FREQ_BINS_CONTOURS:
        raise ValueError(
            f"contour_to_sidecar expects posteriorgram (frames, {N_FREQ_BINS_CONTOURS}), "
            f"got shape {posteriorgram.shape}"
        )
    if contour_f0.ndim != 1 or contour_f0.shape[0] != posteriorgram.shape[0]:
        raise ValueError(
            f"contour_to_sidecar expects contour_f0 (frames,) matching posteriorgram "
            f"frames {posteriorgram.shape[0]}, got shape {contour_f0.shape}"
        )
    if posteriorgram.shape[0] == 0:
        return {"f0_hz": [], "voiced": []}
    if not np.isfinite(posteriorgram).all() or not np.isfinite(contour_f0).all():
        raise ValueError("contour_to_sidecar expects finite posteriorgram/contour_f0")
    if bool((contour_f0 < 0).any()):
        raise ValueError("contour_to_sidecar expects contour_f0 >= 0")
    frame_maxima = posteriorgram.max(axis=1)
    voiced: list[bool] = [bool(value >= CONTOUR_VOICED_THRESHOLD) for value in frame_maxima]
    f0_hz: list[float] = [_round_1dp_hz(float(value)) for value in contour_f0]
    return {"f0_hz": f0_hz, "voiced": voiced}


def contour_from_sidecar(
    data: dict[str, object],
) -> tuple[tuple[float, ...], tuple[bool, ...]]:
    """Validate + unpack a fragment produced by :func:`contour_to_sidecar`.

    Strict inverse: exactly the ``f0_hz``/``voiced`` keys, equal
    lengths, finite non-negative f0 values (ints accepted, bools
    rejected) and bool voiced flags. Returns immutable tuples so
    callers cannot mutate the persisted lists by accident. This is
    the read path R3's contour fallback (#45/A6) consumes — the
    persisted pair alone is sufficient to derive contour notes.
    """
    import math
    from typing import cast

    if set(data) != {"f0_hz", "voiced"}:
        raise ValueError(
            f"contour sidecar fragment must have exactly 'f0_hz' and 'voiced' keys, "
            f"got {sorted(data)!r}"
        )
    raw_f0 = data["f0_hz"]
    raw_voiced = data["voiced"]
    if not isinstance(raw_f0, (list, tuple)) or not isinstance(raw_voiced, (list, tuple)):
        raise ValueError("contour sidecar f0_hz/voiced must be lists")
    f0_items = cast("list[object] | tuple[object, ...]", raw_f0)
    voiced_items = cast("list[object] | tuple[object, ...]", raw_voiced)
    if len(f0_items) != len(voiced_items):
        raise ValueError(
            f"contour sidecar f0_hz/voiced length mismatch: {len(f0_items)} != {len(voiced_items)}"
        )
    f0_hz: list[float] = []
    for value in f0_items:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"contour f0_hz expects numbers, got {type(value).__name__}")
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"contour f0_hz expects finite values >= 0, got {number!r}")
        f0_hz.append(number)
    voiced: list[bool] = []
    for value in voiced_items:
        if not isinstance(value, bool):
            raise ValueError(f"contour voiced expects bools, got {type(value).__name__}")
        voiced.append(value)
    return (tuple(f0_hz), tuple(voiced))
