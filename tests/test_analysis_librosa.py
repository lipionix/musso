"""A1b librosa fallback behind the [analysis] extra (issue #83).

Synthetic fixtures only, mirroring the #15 comparison: 8 s chord
sequence, 14 s tone sequence, 12 s harmonic progression. Librosa-backed
tests skip cleanly when the extra is absent (CI installs no extra);
guard/parity-helper tests run in every environment.
"""

from importlib.util import find_spec

import numpy as np
import pytest
from helpers import chord_pcm, midi_to_freq

from musso.analysis import SAMPLE_RATE, analyze_coarse
from musso.analysis_librosa import (
    LibrosaUnavailableError,
    analyze_coarse_librosa,
    chroma_parity,
    librosa_available,
    librosa_chroma,
)

SR = SAMPLE_RATE
HAS_LIBROSA = find_spec("librosa") is not None
pytestmark_librosa = pytest.mark.skipif(
    not HAS_LIBROSA, reason="librosa absent (install extra: uv sync --extra analysis)"
)


def _tone(freq_hz: float, seconds: float, amplitude: float = 0.5) -> np.ndarray:
    count = int(round(seconds * SR))
    t = np.arange(count, dtype=np.float64) / SR
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _harmonic_chord(notes: list[tuple[int, float]], seconds: float) -> np.ndarray:
    count = int(round(seconds * SR))
    t = np.arange(count, dtype=np.float64) / SR
    samples = np.zeros(count, dtype=np.float64)
    for midi, weight in notes:
        freq = midi_to_freq(midi)
        for harmonic in range(1, 5):
            samples += (weight / harmonic) * np.sin(2.0 * np.pi * freq * harmonic * t)
    return samples.astype(np.float32)


def _chord_sequence() -> np.ndarray:
    return np.concatenate(
        [
            chord_pcm([(60, 1.0), (64, 0.35), (67, 0.35)], 2.0),
            chord_pcm([(65, 1.0), (69, 0.35), (72, 0.35)], 2.0),
            chord_pcm([(67, 1.0), (71, 0.35), (74, 0.35)], 2.0),
            chord_pcm([(57, 1.0), (60, 0.35), (64, 0.35)], 2.0),
        ]
    )


def _tone_sequence() -> np.ndarray:
    return np.concatenate([_tone(midi_to_freq(midi), 2.0) for midi in (57, 60, 64, 69, 72, 76, 79)])


def _harmonic_progression() -> np.ndarray:
    return np.concatenate(
        [
            _harmonic_chord([(60, 1.0), (64, 0.4), (67, 0.4)], 3.0),
            _harmonic_chord([(65, 1.0), (69, 0.4), (72, 0.4)], 3.0),
            _harmonic_chord([(67, 1.0), (71, 0.4), (74, 0.4)], 3.0),
            _harmonic_chord([(69, 1.0), (72, 0.4), (76, 0.4)], 3.0),
        ]
    )


def test_librosa_availability_matches_environment() -> None:
    assert librosa_available() is HAS_LIBROSA


def test_librosa_guard_without_extra() -> None:
    pcm = _tone(440.0, 1.0)
    if HAS_LIBROSA:
        result = analyze_coarse_librosa(pcm)
        assert result.aggregated.chroma.shape == (2, 12)
    else:
        with pytest.raises(LibrosaUnavailableError, match=r"\[analysis\]"):
            analyze_coarse_librosa(pcm)
        with pytest.raises(LibrosaUnavailableError, match=r"\[analysis\]"):
            librosa_chroma(pcm)


def test_invalid_inputs_rejected_without_librosa() -> None:
    with pytest.raises(ValueError, match="1-D"):
        librosa_chroma(np.zeros((2, 100), dtype=np.float32))
    bad = _tone(440.0, 1.0)
    bad[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        librosa_chroma(bad)
    with pytest.raises(ValueError, match="sample_rate"):
        analyze_coarse_librosa(_tone(440.0, 1.0), sample_rate=44100)


def test_short_input_returns_empty_without_librosa() -> None:
    assert librosa_chroma(np.zeros(100, dtype=np.float32)).shape == (0, 12)
    result = analyze_coarse_librosa(np.zeros(100, dtype=np.float32))
    assert result.chroma.shape == (0, 12)
    assert result.n_samples == 100


def test_chroma_parity_identical_and_threshold() -> None:
    chroma = np.zeros((4, 12))
    chroma[:, 0] = 0.9
    chroma[:, 4] = 0.3
    parity = chroma_parity(chroma, chroma.copy())
    assert parity.hist_corr == pytest.approx(1.0)
    assert parity.aggregated_cosine_mean == pytest.approx(1.0)
    assert parity.meets_threshold

    shifted = np.zeros((4, 12))
    shifted[:, 1] = 0.9
    shifted[:, 4] = 0.3
    assert not chroma_parity(chroma, shifted).meets_threshold


def test_chroma_parity_constant_and_empty() -> None:
    constant = np.full((3, 12), 0.25)
    assert chroma_parity(constant, constant.copy()).hist_corr == pytest.approx(1.0)
    assert chroma_parity(constant, np.zeros((3, 12))).hist_corr == 0.0
    empty = chroma_parity(np.empty((0, 12)), np.empty((0, 12)))
    assert empty.hist_corr == 0.0
    assert empty.aggregated_cosine_mean == 0.0
    with pytest.raises(ValueError, match="matching"):
        chroma_parity(np.zeros((3, 12)), np.zeros((4, 12)))


@pytestmark_librosa
def test_librosa_silence_is_zero_and_finite() -> None:
    result = analyze_coarse_librosa(np.zeros(SR, dtype=np.float32))
    assert float(np.abs(result.chroma).max()) == 0.0
    assert np.all(np.isfinite(result.aggregated.chroma))


@pytestmark_librosa
@pytest.mark.parametrize(
    ("fixture", "expected_windows"),
    [
        (_chord_sequence(), 16),
        (_tone_sequence(), 28),
        (_harmonic_progression(), 24),
    ],
    ids=["synth-chord-seq", "synth-tone-seq", "synth-harmonic-prog"],
)
def test_matched_definition_parity_reaches_threshold(
    fixture: np.ndarray, expected_windows: int
) -> None:
    reference = analyze_coarse(fixture)
    candidate = analyze_coarse_librosa(fixture)
    assert candidate.aggregated.chroma.shape == (expected_windows, 12)
    assert candidate.aggregated.chroma.shape == reference.aggregated.chroma.shape
    assert np.allclose(candidate.times, reference.times)
    assert float(np.abs(candidate.magnitude - reference.magnitude).max()) <= 2e-7

    parity = chroma_parity(reference.aggregated.chroma, candidate.aggregated.chroma)
    assert parity.hist_corr >= 0.95, (
        f"matched-definition hist corr {parity.hist_corr:.4f} below 0.95 trigger"
    )
    assert parity.meets_threshold
    assert parity.aggregated_cosine_mean >= 0.95


@pytestmark_librosa
def test_librosa_argmax_matches_handrolled_on_chords() -> None:
    candidate = analyze_coarse_librosa(_chord_sequence())
    argmax = np.argmax(candidate.aggregated.chroma, axis=1)
    expected = [0, 5, 7, 9]
    correct = 0
    total = 0
    for index, pc in enumerate(argmax):
        if index % 4 == 0:
            continue
        total += 1
        correct += int(pc) == expected[index // 4]
    assert total > 0
    assert correct / total >= 0.95


@pytestmark_librosa
def test_librosa_chroma_rows_l2_normalised() -> None:
    chroma = librosa_chroma(_tone_sequence())
    norms = np.linalg.norm(chroma[30:40], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
