"""A1 coarse STFT + chroma + aggregation (issue #14)."""

import logging
import os
import time
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pytest
import scipy.signal  # pyright: ignore[reportMissingTypeStubs]  # scipy ships no stubs
from _pytest.monkeypatch import MonkeyPatch
from helpers import midi_to_freq

from musso.analysis import (
    AGGREGATION_WINDOW_S,
    MAX_AGGREGATED_FRAMES,
    SAMPLE_RATE,
    aggregate_frames,
    analyze_coarse,
    frame_spectral_peaks,
    mean_centroid_hz,
    spectral_peaks,
)
from musso.sidecar import FIELD_REGISTRY, Segment, Sidecar, SidecarValidationError

SR = SAMPLE_RATE


def _tone(freq_hz: float, seconds: float, amplitude: float = 0.5) -> np.ndarray:
    count = int(round(seconds * SR))
    t = np.arange(count, dtype=np.float64) / SR
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _chord(notes: Sequence[tuple[int, float]], seconds: float) -> np.ndarray:
    count = int(round(seconds * SR))
    t = np.arange(count, dtype=np.float64) / SR
    samples = np.zeros(count, dtype=np.float64)
    for midi, weight in notes:
        samples += weight * np.sin(2.0 * np.pi * midi_to_freq(midi) * t)
    return samples.astype(np.float32)


def _interior_argmax_fraction(
    chroma: np.ndarray, expected_pcs: Sequence[int], segment_frames: int = 4
) -> float:
    """Fraction of interior aggregated frames whose argmax PC is expected.

    The first aggregated frame of each segment is excluded: its STFT
    windows straddle the previous segment's audio.
    """
    argmax = np.argmax(chroma, axis=1)
    correct = 0
    total = 0
    for index, pc in enumerate(argmax):
        if index % segment_frames == 0:
            continue
        total += 1
        correct += int(pc) == expected_pcs[index // segment_frames]
    assert total > 0
    return correct / total


def test_single_exact_stft_call(monkeypatch: MonkeyPatch) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    original = cast(Any, scipy.signal.stft)  # pyright: ignore[reportUnknownMemberType]

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(scipy.signal, "stft", counting)
    analyze_coarse(_tone(440.0, 1.0))
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert len(args) == 1
    assert kwargs == {
        "fs": 22050,
        "window": "hann",
        "nperseg": 4096,
        "noverlap": 3072,
        "boundary": None,
        "padded": False,
    }


def test_chord_sequence_argmax_pc() -> None:
    # Root-weighted chords, 2 s each: C, F, G, Am.
    sequence = np.concatenate(
        [
            _chord([(60, 1.0), (64, 0.35), (67, 0.35)], 2.0),
            _chord([(65, 1.0), (69, 0.35), (72, 0.35)], 2.0),
            _chord([(67, 1.0), (71, 0.35), (74, 0.35)], 2.0),
            _chord([(57, 1.0), (60, 0.35), (64, 0.35)], 2.0),
        ]
    )
    result = analyze_coarse(sequence)
    assert result.aggregated.window_s == pytest.approx(AGGREGATION_WINDOW_S)
    assert result.aggregated.chroma.shape == (16, 12)
    assert np.allclose(result.aggregated.times, (np.arange(16) + 0.5) * 0.5)
    fraction = _interior_argmax_fraction(result.aggregated.chroma, [0, 5, 7, 9])
    assert fraction >= 0.95


def test_tone_sequence_argmax_pc() -> None:
    sequence = np.concatenate([_tone(midi_to_freq(midi), 2.0) for midi in (57, 60, 64, 69, 72)])
    result = analyze_coarse(sequence)
    fraction = _interior_argmax_fraction(result.aggregated.chroma, [9, 0, 4, 9, 0])
    assert fraction >= 0.95
    norms = np.linalg.norm(result.chroma[30:40], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


@pytest.mark.parametrize(
    ("cents", "expected_pc"),
    [(40.0, 9), (140.0, 10)],
)
def test_detuned_tone_unmapped_argmax(cents: float, expected_pc: int) -> None:
    # +40c still falls on the A grid; +140c falls on A#'s grid. A1 emits
    # unmapped bins either way (tuning correction is A3/A5's job).
    freq = midi_to_freq(69) * 2.0 ** (cents / 1200.0)
    result = analyze_coarse(_tone(freq, 2.0))
    argmax = np.argmax(result.aggregated.chroma, axis=1)
    assert np.all(argmax == expected_pc)
    peaks = spectral_peaks(result, 20)
    assert peaks
    cents_error = 1200.0 * np.log2(peaks[0].freq_hz / freq)
    assert abs(cents_error) <= 15.0


def test_flatness_and_centroid_sanity() -> None:
    sine = analyze_coarse(_tone(440.0, 2.0))
    rng = np.random.default_rng(0)
    noise = analyze_coarse((rng.standard_normal(2 * SR) * 0.3).astype(np.float32))
    sine_flatness = float(np.median(sine.flatness[10:30]))
    noise_flatness = float(np.median(noise.flatness[10:30]))
    assert sine_flatness < 0.05
    assert noise_flatness > 0.3
    assert noise_flatness > 10.0 * sine_flatness
    assert float(np.median(sine.centroid_hz[10:30])) == pytest.approx(440.0, rel=0.1)
    assert float(np.median(noise.centroid_hz[10:30])) > 2000.0
    assert mean_centroid_hz(sine.aggregated.centroid_hz, 1, 3) == pytest.approx(440.0, rel=0.1)


def test_log_energy_tone_above_silence() -> None:
    tone = analyze_coarse(_tone(440.0, 1.0))
    silence = analyze_coarse(np.zeros(SR, dtype=np.float32))
    assert float(np.median(tone.log_energy)) > float(np.median(silence.log_energy))


def test_silence_frames_are_finite_and_zero() -> None:
    result = analyze_coarse(np.zeros(SR, dtype=np.float32))
    assert result.chroma.shape == (18, 12)
    assert float(result.chroma.max()) == 0.0
    assert np.all(result.centroid_hz == 0.0)
    assert np.all(np.isfinite(result.flatness))
    assert np.all(result.flatness > 0.99)
    assert np.all(np.isfinite(result.log_energy))
    assert np.all(np.isfinite(result.log_magnitude))
    aggregated = result.aggregated
    assert aggregated.chroma.shape == (2, 12)
    assert float(np.abs(aggregated.chroma).max()) == 0.0


@pytest.mark.parametrize("samples", [0, 1, 100, 4095])
def test_very_short_inputs_return_empty_frames(samples: int) -> None:
    result = analyze_coarse(np.zeros(samples, dtype=np.float32))
    assert result.spectrum.shape == (2049, 0)
    assert result.magnitude.shape == (2049, 0)
    assert result.chroma.shape == (0, 12)
    assert result.log_energy.shape == (0,)
    assert result.aggregated.chroma.shape == (0, 12)
    assert result.n_samples == samples


def test_exactly_one_window_is_one_frame() -> None:
    result = analyze_coarse(_tone(440.0, 4096 / SR))
    assert result.times.shape == (1,)
    assert result.aggregated.chroma.shape == (1, 12)


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError, match="1-D"):
        analyze_coarse(np.zeros((2, 100), dtype=np.float32))
    bad = _tone(440.0, 1.0)
    bad[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        analyze_coarse(bad)
    with pytest.raises(ValueError, match="sample_rate"):
        analyze_coarse(_tone(440.0, 1.0), sample_rate=44100)


def test_aggregation_cap_grows_window_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    n_frames = 2600
    times = (np.arange(n_frames, dtype=np.float64) + 0.5) * 0.5
    chroma = np.zeros((n_frames, 12), dtype=np.float64)
    chroma[:, 0] = 1.0
    ones = np.ones(n_frames)
    with caplog.at_level(logging.WARNING, logger="musso.analysis"):
        result = aggregate_frames(chroma, ones, ones, ones, times)
    assert result.window_s == pytest.approx(1.0)
    assert result.chroma.shape == (1300, 12)
    assert result.chroma.shape[0] <= MAX_AGGREGATED_FRAMES
    assert "aggregation window grown" in caplog.text

    with caplog.at_level(logging.WARNING, logger="musso.analysis"):
        caplog.clear()
        under = aggregate_frames(chroma[:10], ones[:10], ones[:10], ones[:10], times[:10])
    assert under.window_s == pytest.approx(AGGREGATION_WINDOW_S)
    assert "aggregation window grown" not in caplog.text


def test_spectral_peaks_chord_and_band() -> None:
    result = analyze_coarse(_chord([(60, 1.0), (64, 0.35), (67, 0.35)], 2.0))
    peaks = spectral_peaks(result, 20, top_n=3)
    assert [round(p.freq_hz) for p in peaks] == [
        round(midi_to_freq(60)),
        round(midi_to_freq(67)),
        round(midi_to_freq(64)),
    ]
    assert peaks[0].magnitude >= peaks[1].magnitude >= peaks[2].magnitude
    assert all(100.0 <= p.freq_hz <= 2000.0 for p in peaks)
    # 55 Hz fundamental sits below the default band.
    low = analyze_coarse(_tone(55.0, 1.0))
    assert all(p.freq_hz >= 100.0 for p in spectral_peaks(low, 10))
    assert frame_spectral_peaks(np.zeros(2049), result.freqs) == ()


def test_centroid_hz_registry_and_sidecar_roundtrip() -> None:
    assert FIELD_REGISTRY["segments.centroid_hz"] == ("A1 (#14)", "analysis")
    segment = Segment(start_s=1.0, end_s=9.0, source="auto", centroid_hz=1234.5)
    sidecar = Sidecar(pcm_hash="a" * 64, duration_s=12.5, segments=[segment])
    loaded = Sidecar.from_dict(sidecar.to_dict())
    assert loaded.segments[0].centroid_hz == pytest.approx(1234.5)

    legacy = cast(dict[str, Any], sidecar.to_dict())
    legacy_segments = cast(list[dict[str, Any]], legacy["segments"])
    del legacy_segments[0]["centroid_hz"]
    assert Sidecar.from_dict(legacy).segments[0].centroid_hz is None

    bad = cast(dict[str, Any], sidecar.to_dict())
    bad_segments = cast(list[dict[str, Any]], bad["segments"])
    bad_segments[0]["centroid_hz"] = -1.0
    with pytest.raises(SidecarValidationError, match="centroid_hz"):
        Sidecar.from_dict(bad)


def test_five_minute_stage_timing_median_of_3() -> None:
    # Acceptance gate: median-of-3 < 2 s on the DESIGN hardware-floor
    # class (>=6 cores, >=16 GiB RAM). Below that class the number is
    # recorded only (PR evidence), never a failure.
    pcm = _tone(440.0, 300.0)
    result = analyze_coarse(pcm)  # untimed warm-up (warm stage timing)
    durations: list[float] = []
    for _ in range(3):
        start = time.perf_counter()
        result = analyze_coarse(pcm)
        durations.append(time.perf_counter() - start)
    assert result.aggregated.chroma.shape == (600, 12)
    median = float(np.median(durations))
    at_floor = (os.cpu_count() or 0) >= 6 and (
        os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") >= 16 * 2**30
    )
    if at_floor:
        assert median < 2.0, f"5-min stage median-of-3 {median:.2f}s >= 2s gate"
