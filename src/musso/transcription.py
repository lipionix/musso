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

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    """One decoded note: ``(start, duration, midi, confidence)``."""

    start: float
    duration: float
    midi: int
    confidence: float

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
) -> Transcription | None:
    """Transcribe one mono chunk at 22050 Hz; ``None`` on model failure.

    ``model_path`` overrides the vendored model (still sha256-verified
    against the pin); it exists so the bad-path failure mode is testable.
    Load/inference errors print one stderr line and return ``None``.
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
        print(f"transcription failed: {exc}", file=sys.stderr)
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
