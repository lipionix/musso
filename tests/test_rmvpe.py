"""T2.5 (#27): production RMVPE glue + dual-source selection.

Acceptance scope, stated precisely:

- The four P0.5 gates are reproduced *verbatim as gate functions*
  (hook IoU>=0.5 on >=ceil(0.8n); pitch-class F1>=0.5 on >=ceil(0.7n);
  BPM within +-2% on >=ceil(0.8n); bar length within +-2%) and applied
  via the production path on short generated equivalents (this module
  runs RMVPE inference on short fixtures only):
  - pitch-class F1: dual-source notes vs generated notes, onset
    +-50 ms pitch-class matcher (same definition as tools/note_f1.py),
    on a vocal-like fixture (RMVPE line) and an instrumental fixture
    (Basic Pitch line);
  - BPM/bar: production A4 ``estimate_tempo_from_pcm`` on the vocal
    fixture, whose generated grid is exactly 0.55 s per beat;
  - hook IoU: production A2 on a <32 s fixture returns the whole file
    by frozen DESIGN policy, so the IoU gate is inapplicable at this
    scale; the test asserts that policy fact. The full-track gate run
    on the ten P0.2 generated fixtures is recorded in the PR body.
- Generated vocal-like fixture (formant-ish synth melody + noise bed):
  pitch-class recall >= 80% at onset +-50 ms (the #27 acceptance gate).

Model tests skip (with a visible skip count) when the 361 MB XDG-cache
weights are absent; they never pass silently over a missing model.
"""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import NoteSpec, rich_melody_pcm

from musso.analysis import (
    analyze_coarse,
    chosen_segment,
    estimate_tempo_from_pcm,
    segment_candidates,
)
from musso.model import ModelError
from musso.transcription import (
    AUDIO_SAMPLE_RATE,
    BASIC_PITCH_SOURCE_TYPE,
    RMVPE_CENTS_OFFSET,
    RMVPE_FRAME_DT_S,
    RMVPE_HOP,
    RMVPE_LOG_CLAMP,
    RMVPE_MEDIAN_HALF_WIDTH,
    RMVPE_MIN_NOTE_FRAMES,
    RMVPE_MODEL_SHA256,
    RMVPE_MODEL_SIZE_BYTES,
    RMVPE_MODEL_URL,
    RMVPE_N_MELS,
    RMVPE_N_PITCH_BINS,
    RMVPE_SAMPLE_RATE,
    RMVPE_SPLIT_ST,
    RMVPE_VOICING_THRESHOLD,
    RMVPE_WIN,
    DualSourceTranscription,
    NoteEvent,
    RmvpeContour,
    RmvpeTranscription,
    dual_source_agreement,
    median_filter_rmvpe_f0,
    notes_from_rmvpe_f0,
    rmvpe_contour,
    rmvpe_model_path,
    select_dual_source,
    transcribe_dual_source,
    transcribe_rmvpe,
    transcription_cache_key,
    verify_rmvpe_model,
)

SR = 22050

# Generated vocal-like melody: 10 notes, 0.45 s each on a 0.55 s grid.
VOCAL_NOTES: list[NoteSpec] = [
    (round(0.3 + 0.55 * i, 3), round(0.75 + 0.55 * i, 3), midi)
    for i, midi in enumerate([57, 60, 62, 64, 67, 69, 67, 64, 62, 60])
]
VOCAL_TOTAL_S = 6.0
VOCAL_BPM = 60.0 / 0.55  # generated grid: one beat per note slot


def _formant_vocal_pcm(
    notes: list[NoteSpec],
    total_seconds: float,
    *,
    noise_std: float = 0.03,
    seed: int = 7,
) -> np.ndarray:
    """Formant-ish synth melody + noise bed (no committed audio).

    Each note is a harmonic stack whose harmonic amplitudes follow a
    fixed vocal-tract formant envelope (Gaussian resonances at
    500/1500/2500 Hz over a 1/sqrt(k) rolloff), with 5.5 Hz vibrato
    (+-0.6%) phase-integrated, 10 ms attack / 30 ms release ramps,
    plus a white-noise bed at ``noise_std`` RMS.
    """
    pcm = np.zeros(int(round(total_seconds * SR)))
    for start_s, end_s, midi in notes:
        count = int(round((end_s - start_s) * SR))
        t = np.arange(count) / SR
        f0 = 440.0 * 2.0 ** ((midi - 69) / 12.0)
        inst_freq = f0 * (1.0 + 0.006 * np.sin(2.0 * np.pi * 5.5 * t))
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / SR
        tone = np.zeros(count)
        for k in range(1, 40):
            freq = k * f0
            if freq > 8000:
                break
            envelope = sum(
                amp * math.exp(-0.5 * ((freq - centre) / width) ** 2)
                for centre, width, amp in (
                    (500.0, 250.0, 1.0),
                    (1500.0, 400.0, 0.7),
                    (2500.0, 500.0, 0.4),
                )
            )
            tone += (envelope / math.sqrt(k)) * np.sin(k * phase)
        tone *= 0.5 / float(np.max(np.abs(tone)))
        attack = int(0.01 * SR)
        release = int(0.03 * SR)
        tone[:attack] *= np.linspace(0.0, 1.0, attack)
        tone[-release:] *= np.linspace(1.0, 0.0, release)
        index = int(round(start_s * SR))
        pcm[index : index + count] += tone[: pcm.shape[0] - index]
    rng = np.random.default_rng(seed)
    pcm += noise_std * rng.standard_normal(pcm.shape[0])
    return pcm.astype(np.float32)


def _match_count(generated: list[NoteSpec], notes: tuple[NoteEvent, ...]) -> int:
    """Greedy best-onset pitch-class matches (onset +-50 ms), as in tools/note_f1.py."""
    used: set[int] = set()
    hits = 0
    for start_s, _end_s, midi in generated:
        best: int | None = None
        best_dt = 0.050 + 1e-9
        for index, note in enumerate(notes):
            if index in used or note.midi % 12 != midi % 12:
                continue
            dt = abs(note.start - start_s)
            if dt <= 0.050 + 1e-9 and (best is None or dt < best_dt):
                best = index
                best_dt = dt
        if best is not None:
            used.add(best)
            hits += 1
    return hits


def _pitch_class_recall(generated: list[NoteSpec], notes: tuple[NoteEvent, ...]) -> float:
    return _match_count(generated, notes) / len(generated)


def _pitch_class_f1(generated: list[NoteSpec], notes: tuple[NoteEvent, ...]) -> float:
    if not generated and not notes:
        return 1.0
    if not generated or not notes:
        return 0.0
    hits = _match_count(generated, notes)
    precision = hits / len(notes)
    recall = hits / len(generated)
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def _gate_count(values: list[float], threshold: float) -> int:
    return sum(1 for value in values if value >= threshold)


def _required(n: int, fraction: float) -> int:
    return math.ceil(fraction * n)


def _note(start: float, duration: float, midi: int, confidence: float = 0.9) -> NoteEvent:
    return NoteEvent(start=start, duration=duration, midi=midi, confidence=confidence)


# --- pure glue: constants, median filter, segmentation ----------------


def test_rmvpe_constants_pinned() -> None:
    assert RMVPE_MODEL_SHA256 == "5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd"
    assert RMVPE_MODEL_SIZE_BYTES == 361688443
    assert RMVPE_MODEL_URL == (
        "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.onnx"
    )
    assert RMVPE_SAMPLE_RATE == 16000
    assert RMVPE_HOP == 160
    assert RMVPE_WIN == 1024
    assert RMVPE_N_MELS == 128
    assert RMVPE_N_PITCH_BINS == 360
    assert RMVPE_LOG_CLAMP == 1e-5
    assert RMVPE_CENTS_OFFSET == pytest.approx(1997.3794084376191)
    assert RMVPE_VOICING_THRESHOLD == 0.03
    assert RMVPE_FRAME_DT_S == pytest.approx(0.01)
    # Starter pins recorded in the transcription.py append header.
    assert RMVPE_MEDIAN_HALF_WIDTH == 2
    assert RMVPE_SPLIT_ST == 0.7
    assert RMVPE_MIN_NOTE_FRAMES == 8


def test_median_filter_voiced_only() -> None:
    track = np.array([0.0, 100.0, 300.0, 200.0, 0.0])
    out = median_filter_rmvpe_f0(track, half_width=1)
    assert out == pytest.approx([0.0, 200.0, 200.0, 250.0, 0.0])
    assert median_filter_rmvpe_f0(track, half_width=0) == pytest.approx(track)
    wider = median_filter_rmvpe_f0(np.array([100.0, 0.0, 1000.0]), half_width=1)
    assert wider == pytest.approx([100.0, 0.0, 1000.0])


def test_median_filter_validation() -> None:
    with pytest.raises(ValueError, match="half_width"):
        median_filter_rmvpe_f0(np.array([220.0]), half_width=-1)
    with pytest.raises(ValueError, match="1-D"):
        median_filter_rmvpe_f0(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="finite"):
        median_filter_rmvpe_f0(np.array([np.nan]))
    with pytest.raises(ValueError, match=">= 0"):
        median_filter_rmvpe_f0(np.array([-1.0]))


def test_notes_from_rmvpe_f0_segmentation() -> None:
    constant = notes_from_rmvpe_f0(np.full(100, 220.0))
    assert len(constant) == 1
    assert constant[0].midi == 57
    assert constant[0].start == pytest.approx(0.0)
    assert constant[0].duration == pytest.approx(1.0)
    assert constant[0].confidence == 1.0

    step = notes_from_rmvpe_f0(np.array([220.0] * 50 + [330.0] * 50))
    assert [note.midi for note in step] == [57, 64]
    assert step[1].start == pytest.approx(0.5)

    # 220 -> 226 Hz is ~0.47 st over the run: below the 0.7 st split.
    glide = notes_from_rmvpe_f0(np.array([220.0] * 50 + [226.0] * 50))
    assert len(glide) == 1
    # 220 -> 230 Hz is ~0.77 st: splits.
    leap = notes_from_rmvpe_f0(np.array([220.0] * 50 + [230.0] * 50))
    assert [note.midi for note in leap] == [57, 58]

    # An unvoiced gap ends the run; a 7-frame run is dropped (<80 ms).
    gapped = notes_from_rmvpe_f0(np.array([220.0] * 20 + [0.0] * 5 + [220.0] * 20))
    assert len(gapped) == 2
    short = notes_from_rmvpe_f0(np.array([220.0] * 7 + [0.0] * 20 + [220.0] * 8))
    assert len(short) == 1
    assert short[0].start == pytest.approx(0.27)
    assert short[0].duration == pytest.approx(0.08)

    voiced = notes_from_rmvpe_f0(np.full(20, 220.0), np.full(20, 0.4))
    assert voiced[0].confidence == pytest.approx(0.4)
    shifted = notes_from_rmvpe_f0(np.full(20, 220.0), offset_s=2.0)
    assert shifted[0].start == pytest.approx(2.0)


def test_notes_from_rmvpe_f0_validation() -> None:
    with pytest.raises(ValueError, match="1-D"):
        notes_from_rmvpe_f0(np.zeros((2, 2)))
    with pytest.raises(ValueError, match=">= 0"):
        notes_from_rmvpe_f0(np.array([-220.0] * 20))
    with pytest.raises(ValueError, match="voicing shape"):
        notes_from_rmvpe_f0(np.full(20, 220.0), np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        notes_from_rmvpe_f0(np.full(20, np.inf))


# --- pure dual-source selection ---------------------------------------


def test_dual_source_agreement_metric() -> None:
    bp = (_note(0.0, 0.4, 60), _note(0.5, 0.4, 62))
    assert dual_source_agreement(bp, bp) == pytest.approx(1.0)
    # Pitch-class match folds register: 72 matches 60.
    assert dual_source_agreement(bp[:1], (_note(0.0, 0.4, 72),)) == pytest.approx(1.0)
    # 60 ms off exceeds the +-50 ms tolerance; widening it matches.
    late = (_note(0.06, 0.4, 60),)
    assert dual_source_agreement(bp[:1], late) == 0.0
    assert dual_source_agreement(bp[:1], late, tolerance_s=0.1) == pytest.approx(1.0)
    # Denominator is max(len(bp), len(rmvpe)).
    many = (_note(0.0, 0.4, 60), _note(1.0, 0.4, 62), _note(2.0, 0.4, 64), _note(3.0, 0.4, 65))
    assert dual_source_agreement(bp[:1], many) == pytest.approx(0.25)
    assert dual_source_agreement((), ()) == 1.0
    assert dual_source_agreement(bp, ()) == 0.0
    with pytest.raises(ValueError, match="tolerance_s"):
        dual_source_agreement(bp, bp, tolerance_s=-1.0)


def test_select_dual_source_prefers_line_by_vocal_led() -> None:
    bp = (_note(0.0, 0.4, 60, 0.8),)
    rm = (_note(0.0, 0.4, 64, 0.7),)
    vocal = select_dual_source(bp, rm, 0.25, vocal_led=True)
    assert vocal.notes == rm
    assert vocal.source == "rmvpe"
    assert vocal.source_type == "rmvpe"
    assert vocal.agreement == pytest.approx(0.25)
    instrumental = select_dual_source(bp, rm, 0.25, vocal_led=False)
    assert instrumental.notes == bp
    assert instrumental.source == BASIC_PITCH_SOURCE_TYPE


def test_select_dual_source_confidence_boost() -> None:
    line = (_note(0.0, 1.0, 60, 0.5), _note(1.0, 1.0, 62, 0.5))
    plain = select_dual_source(line, (), 0.0, vocal_led=False)
    assert plain.confidence == pytest.approx(0.5)
    boosted = select_dual_source(line, (), 1.0, vocal_led=False)
    assert boosted.confidence == pytest.approx(0.75)  # base + 0.5*1*(1-base)
    weighted = select_dual_source(
        (_note(0.0, 3.0, 60, 1.0), _note(3.0, 1.0, 62, 0.0)), (), 0.0, vocal_led=False
    )
    assert weighted.confidence == pytest.approx(0.75)  # duration-weighted base


def test_select_dual_source_fallback_and_empty() -> None:
    bp = (_note(0.0, 0.4, 60),)
    fallback = select_dual_source(bp, (), vocal_led=True)
    assert fallback.notes == bp
    assert fallback.source == BASIC_PITCH_SOURCE_TYPE
    assert fallback.agreement == 0.0
    empty_vocal = select_dual_source((), (), vocal_led=True)
    assert empty_vocal.notes == ()
    assert empty_vocal.source == "rmvpe"
    assert empty_vocal.confidence == 0.0
    assert empty_vocal.agreement == 1.0  # vacuous agreement, documented
    empty_instr = select_dual_source((), (), vocal_led=False)
    assert empty_instr.source == BASIC_PITCH_SOURCE_TYPE
    # Computed agreement when not supplied: identical lines agree fully.
    assert select_dual_source(bp, bp, vocal_led=True).agreement == pytest.approx(1.0)
    with pytest.raises(ValueError, match="agreement"):
        select_dual_source(bp, bp, 1.5, vocal_led=True)


def test_transcription_cache_key_includes_source_and_version() -> None:
    key = transcription_cache_key("abc123", "rmvpe", "1")
    assert key == "transcription:rmvpe:v1:abc123"
    assert transcription_cache_key("abc123", "basic-pitch", "1") != key
    assert transcription_cache_key("abc123", "rmvpe", "2") != key
    assert transcription_cache_key("def456", "rmvpe", "1") != key
    with pytest.raises(ValueError, match="pcm_hash"):
        transcription_cache_key("", "rmvpe", "1")
    with pytest.raises(ValueError, match="stage_version"):
        transcription_cache_key("abc123", "rmvpe", " ")


def test_rmvpe_model_path_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RMVPE_MODEL_PATH", "/tmp/custom/rmvpe.onnx")
    assert rmvpe_model_path() == Path("/tmp/custom/rmvpe.onnx")
    monkeypatch.delenv("RMVPE_MODEL_PATH")
    monkeypatch.setenv("MUSSO_CACHE_DIR", "/tmp/musso-cache")
    assert rmvpe_model_path() == Path("/tmp/musso-cache/models/rmvpe.onnx")
    monkeypatch.delenv("MUSSO_CACHE_DIR")
    monkeypatch.setenv("XDG_CACHE_HOME", "/tmp/xdg")
    assert rmvpe_model_path() == Path("/tmp/xdg/musso/models/rmvpe.onnx")


def test_verify_rmvpe_model_missing_and_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="not found"):
        verify_rmvpe_model(tmp_path / "rmvpe.onnx")
    fake = tmp_path / "rmvpe.onnx"
    fake.write_bytes(b"not the pinned weights")
    with pytest.raises(ModelError, match="sha256 mismatch"):
        verify_rmvpe_model(fake)


def test_rmvpe_bad_model_path_returns_none_with_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    tone = (0.5 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR)).astype(np.float32)
    result = transcribe_rmvpe(tone, SR, model_path=Path("/nonexistent/rmvpe.onnx"))
    assert result is None
    captured = capsys.readouterr()
    assert "rmvpe transcription failed" in captured.err
    assert "Traceback" not in captured.err


def test_rmvpe_programming_errors_raise() -> None:
    tone = np.zeros(SR, dtype=np.float32)
    with pytest.raises(ValueError, match="sr=22050"):
        transcribe_rmvpe(tone, 44100)
    with pytest.raises(ValueError, match="1-D"):
        transcribe_rmvpe(tone.reshape(2, -1), SR)
    with pytest.raises(ValueError, match="non-empty"):
        transcribe_rmvpe(np.zeros(0, dtype=np.float32), SR)
    with pytest.raises(ValueError, match="finite"):
        transcribe_rmvpe(np.full(SR, np.nan, dtype=np.float32), SR)
    with pytest.raises(TypeError, match="numpy array"):
        transcribe_rmvpe([0.0] * SR, SR)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sr=22050"):
        rmvpe_contour(tone, 16000)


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


# --- model-backed tests (skip loudly when weights are absent) ---------


@pytest.fixture(scope="module")
def rmvpe_path() -> Path:
    path = rmvpe_model_path()
    if not path.is_file():
        pytest.skip(
            f"RMVPE weights absent at {path} (361 MB XDG-cache fetch; "
            "see THIRD_PARTY.md) — skipping RMVPE model tests"
        )
    return path


@pytest.fixture(scope="module")
def vocal_pcm() -> np.ndarray:
    return _formant_vocal_pcm(VOCAL_NOTES, VOCAL_TOTAL_S)


@pytest.fixture(scope="module")
def vocal_rmvpe(vocal_pcm: np.ndarray, rmvpe_path: Path) -> RmvpeTranscription:
    result = transcribe_rmvpe(vocal_pcm, SR)
    assert result is not None
    return result


@pytest.fixture(scope="module")
def vocal_dual(vocal_pcm: np.ndarray, rmvpe_path: Path) -> DualSourceTranscription:
    result = transcribe_dual_source(vocal_pcm, SR, vocal_led=True)
    assert result is not None
    return result


@pytest.fixture(scope="module")
def instrumental_pcm() -> np.ndarray:
    return rich_melody_pcm(VOCAL_NOTES, waveform="pulse", total_seconds=VOCAL_TOTAL_S)


@pytest.fixture(scope="module")
def instrumental_dual(instrumental_pcm: np.ndarray, rmvpe_path: Path) -> DualSourceTranscription:
    result = transcribe_dual_source(instrumental_pcm, SR, vocal_led=False)
    assert result is not None
    return result


def test_rmvpe_weights_verify_against_pin(rmvpe_path: Path) -> None:
    assert verify_rmvpe_model(rmvpe_path) == rmvpe_path
    assert rmvpe_path.stat().st_size == RMVPE_MODEL_SIZE_BYTES


def test_pure_tone_contour_and_note(rmvpe_path: Path) -> None:
    tone = (0.5 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR)).astype(np.float32)
    contour = rmvpe_contour(tone, SR)
    assert contour is not None
    assert isinstance(contour, RmvpeContour)
    voiced = contour.f0_hz[contour.f0_hz > 0]
    assert voiced.size > 0
    assert float(np.median(voiced)) == pytest.approx(220.0, rel=0.02)
    result = transcribe_rmvpe(tone, SR)
    assert result is not None
    assert [note.midi for note in result.notes] == [57]


def test_step_tone_splits_into_two_notes(rmvpe_path: Path) -> None:
    first = np.sin(2 * np.pi * 220 * np.arange(SR) / SR)
    second = np.sin(2 * np.pi * 330 * np.arange(SR) / SR)
    pcm = (0.5 * np.concatenate([first, second])).astype(np.float32)
    result = transcribe_rmvpe(pcm, SR)
    assert result is not None
    assert [note.midi for note in result.notes] == [57, 64]


def test_silence_and_noise_yield_no_notes(rmvpe_path: Path) -> None:
    silence = transcribe_rmvpe(np.zeros(SR, dtype=np.float32), SR)
    assert silence is not None
    assert silence.notes == ()
    rng = np.random.default_rng(0)
    noise = (0.3 * rng.standard_normal(2 * SR)).astype(np.float32)
    noisy = transcribe_rmvpe(noise, SR)
    assert noisy is not None
    assert noisy.notes == ()


def test_vocal_like_fixture_recall_at_least_80_percent(
    vocal_rmvpe: RmvpeTranscription,
) -> None:
    recall = _pitch_class_recall(VOCAL_NOTES, vocal_rmvpe.notes)
    assert recall >= 0.80, f"pitch-class recall {recall:.2f} < 0.80 (never threshold-tune)"


def test_dual_source_gate_f1_on_generated_equivalents(
    vocal_dual: DualSourceTranscription,
    instrumental_dual: DualSourceTranscription,
) -> None:
    # Vocal-led -> RMVPE line; instrumental -> Basic Pitch line.
    assert vocal_dual.source == "rmvpe"
    assert instrumental_dual.source == BASIC_PITCH_SOURCE_TYPE
    f1s = [
        _pitch_class_f1(VOCAL_NOTES, vocal_dual.notes),
        _pitch_class_f1(VOCAL_NOTES, instrumental_dual.notes),
    ]
    # P0.5 F1 gate verbatim at this scale: >=ceil(0.7n) of n fixtures.
    assert _gate_count(f1s, 0.5) >= _required(len(f1s), 0.7), f"F1s={f1s}"


def test_tempo_and_bar_gates_via_production_a4(vocal_pcm: np.ndarray, rmvpe_path: Path) -> None:
    # rmvpe_path unused: gate runs on the same generated fixture as the
    # model tests, so it skips together with them when weights absent.
    _ = rmvpe_path
    estimate = estimate_tempo_from_pcm(vocal_pcm)
    bpm_err = abs(estimate.tempo_bpm - VOCAL_BPM) / VOCAL_BPM * 100.0
    gt_bar_s = 4 * 0.55
    bar_err = abs(4 * 60.0 / estimate.tempo_bpm - gt_bar_s) / gt_bar_s * 100.0
    # P0.5 BPM/bar gates verbatim at n=1: within +-2% on >=ceil(0.8*1).
    assert bpm_err <= 2.0, f"BPM err {bpm_err:.2f}% > 2% (est {estimate.tempo_bpm:.2f})"
    assert bar_err <= 2.0, f"bar err {bar_err:.2f}% > 2%"


def test_hook_gate_inapplicable_under_32s_policy(vocal_pcm: np.ndarray, rmvpe_path: Path) -> None:
    # Production A2 policy (DESIGN): files <32 s skip the hook search
    # and yield exactly one whole-file candidate, so a hook-IoU gate
    # against a sub-interval is inapplicable to short fixtures. The
    # verbatim gate is exercised on full P0.2 fixtures in the PR run.
    _ = rmvpe_path
    candidate = chosen_segment(segment_candidates(analyze_coarse(vocal_pcm)))
    assert candidate is not None
    assert candidate.start_s == pytest.approx(0.0)
    assert candidate.end_s == pytest.approx(vocal_pcm.shape[0] / SR)
    assert AUDIO_SAMPLE_RATE == SR


def test_vocal_dual_agreement_boosts_confidence(
    vocal_dual: DualSourceTranscription,
) -> None:
    assert 0.0 <= vocal_dual.agreement <= 1.0
    assert 0.0 < vocal_dual.confidence <= 1.0
    assert vocal_dual.bp_notes
    assert vocal_dual.rmvpe_notes
