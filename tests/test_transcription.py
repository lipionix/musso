"""T2.2 (#24): own BP inference glue -> notes + posteriorgram + contour."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import NoteSpec, rich_melody_pcm

from musso.model import load_model_path
from musso.transcription import (
    ANNOTATIONS_FPS,
    AUDIO_N_SAMPLES,
    FRAME_THRESHOLD,
    HOP_SIZE,
    LEADING_PAD_SAMPLES,
    MIN_NOTE_LEN_FRAMES,
    MINIMUM_NOTE_LENGTH_MS,
    N_FREQ_BINS_CONTOURS,
    N_FREQ_BINS_NOTES,
    N_OVERLAPPING_FRAMES,
    ONSET_THRESHOLD,
    OVERLAP_SAMPLES,
    UNWRAP_TRIM_FRAMES,
    NoteEvent,
    transcribe,
)

SR = 22050

# Generated melody: 10 notes, 0.45 s each on a 0.55 s grid from 0.3 s.
GENERATED: list[NoteSpec] = [
    (round(0.3 + 0.55 * i, 3), round(0.75 + 0.55 * i, 3), midi)
    for i, midi in enumerate([60, 62, 64, 67, 69, 67, 64, 62, 60, 64])
]
TOTAL_S = 0.3 + 0.55 * 9 + 0.45 + 0.3


def _pitch_class_recall(generated: list[NoteSpec], notes: tuple[NoteEvent, ...]) -> float:
    """Greedy match: onset ±50 ms + pitch class; denominator = generated notes."""
    predicted = list(notes)
    used: set[int] = set()
    hits = 0
    for start_s, _end_s, midi in generated:
        for idx, note in enumerate(predicted):
            if idx in used:
                continue
            if note.midi % 12 == midi % 12 and abs(note.start - start_s) <= 0.050:
                used.add(idx)
                hits += 1
                break
    return hits / len(generated)


@pytest.fixture(scope="module")
def saw_pcm() -> np.ndarray:
    return rich_melody_pcm(GENERATED, waveform="saw", total_seconds=TOTAL_S)


@pytest.fixture(scope="module")
def pulse_pcm() -> np.ndarray:
    return rich_melody_pcm(GENERATED, waveform="pulse", total_seconds=TOTAL_S)


def test_ported_constants_match_wheel_defaults() -> None:
    assert AUDIO_N_SAMPLES == 43844
    assert OVERLAP_SAMPLES == 7680
    assert HOP_SIZE == 36164
    assert LEADING_PAD_SAMPLES == 3840
    assert UNWRAP_TRIM_FRAMES == 15
    assert N_OVERLAPPING_FRAMES == 30
    assert ANNOTATIONS_FPS == 86
    assert N_FREQ_BINS_NOTES == 88
    assert N_FREQ_BINS_CONTOURS == 264
    assert ONSET_THRESHOLD == 0.5
    assert FRAME_THRESHOLD == 0.3
    assert MINIMUM_NOTE_LENGTH_MS == 127.70
    assert MIN_NOTE_LEN_FRAMES == 11


@pytest.mark.model
def test_model_metadata_matches_dumped_shapes() -> None:
    """Shapes come from the real session, recorded in the PR body."""
    onnxruntime = pytest.importorskip("onnxruntime")
    session = onnxruntime.InferenceSession(
        str(load_model_path()), providers=["CPUExecutionProvider"]
    )
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    assert len(inputs) == 1
    assert inputs[0].name == "serving_default_input_2:0"
    assert inputs[0].shape[1:] == [43844, 1]  # batch dim is symbolic ('unk__749')
    assert inputs[0].type == "tensor(float)"
    by_name = {meta.name: meta for meta in outputs}
    assert by_name["StatefulPartitionedCall:1"].shape[1:] == [172, 88]
    assert by_name["StatefulPartitionedCall:2"].shape[1:] == [172, 88]
    assert by_name["StatefulPartitionedCall:0"].shape[1:] == [172, 264]
    assert all(meta.type == "tensor(float)" for meta in outputs)


@pytest.mark.parametrize("fixture_name", ["saw_pcm", "pulse_pcm"])
@pytest.mark.model
@pytest.mark.gate
def test_pitch_class_recall_at_least_90_percent(
    fixture_name: str, request: pytest.FixtureRequest
) -> None:
    pcm: np.ndarray = request.getfixturevalue(fixture_name)
    result = transcribe(pcm, SR)
    assert result is not None
    recall = _pitch_class_recall(GENERATED, result.notes)
    assert recall >= 0.90, (
        f"{fixture_name}: pitch-class recall {recall:.2f} < 0.90 (never threshold-tune)"
    )


@pytest.mark.model
def test_output_shapes_and_dtypes(pulse_pcm: np.ndarray) -> None:
    result = transcribe(pulse_pcm, SR)
    assert result is not None
    expected_frames = int(np.floor(pulse_pcm.shape[0] * ANNOTATIONS_FPS / SR))
    assert result.posteriorgram.shape == (expected_frames, 264)
    assert result.posteriorgram.dtype == np.float32
    assert result.note_frames.shape == (expected_frames, 88)
    assert result.onset_frames.shape == (expected_frames, 88)
    assert result.contour_f0.shape == (expected_frames,)
    assert result.contour_posteriorgram.shape == result.posteriorgram.shape
    assert result.note_posteriorgram.shape == result.note_frames.shape
    assert result.notes
    for note in result.notes:
        assert 21 <= note.midi <= 108
        assert note.duration > 0
        assert 0.0 <= note.confidence <= 1.0
    # Contour F0 agrees with the generated C4 (MIDI 60) during the first note.
    frame_at_half_second = int(0.5 * ANNOTATIONS_FPS)
    if frame_at_half_second < result.contour_f0.shape[0]:
        assert result.contour_f0[frame_at_half_second] == pytest.approx(261.63, rel=0.05)


def test_bad_model_path_returns_none_with_stderr(
    pulse_pcm: np.ndarray, capsys: pytest.CaptureFixture[str]
) -> None:
    result = transcribe(pulse_pcm, SR, model_path=Path("/nonexistent/nmp.onnx"))
    assert result is None
    captured = capsys.readouterr()
    assert "transcription failed" in captured.err
    assert "Traceback" not in captured.err


def test_programming_errors_raise(pulse_pcm: np.ndarray) -> None:
    with pytest.raises(ValueError, match="sr=22050"):
        transcribe(pulse_pcm, 44100)
    with pytest.raises(ValueError, match="1-D"):
        transcribe(pulse_pcm.reshape(2, -1), SR)
    with pytest.raises(ValueError, match="non-empty"):
        transcribe(np.zeros(0, dtype=np.float32), SR)
    with pytest.raises(ValueError, match="finite"):
        transcribe(np.full(22050, np.nan, dtype=np.float32), SR)
    with pytest.raises(TypeError, match="numpy array"):
        transcribe([0.0] * 22050, SR)  # type: ignore[arg-type]


@pytest.mark.model
def test_silence_yields_no_notes() -> None:
    result = transcribe(np.zeros(SR, dtype=np.float32), SR)
    assert result is not None
    assert result.notes == ()
    assert result.posteriorgram.shape == (86, 264)


def test_onnxruntime_and_scipy_imports_are_lazy() -> None:
    code = (
        "import sys; import musso.transcription; "
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime imported eagerly'; "
        "assert 'scipy' not in sys.modules, 'scipy imported eagerly'; print('lazy-ok')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "lazy-ok" in proc.stdout
