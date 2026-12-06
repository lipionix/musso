"""A4 tempo + bar phase from onset envelope (issue #18)."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from musso.analysis import (
    FALLBACK_TEMPO_BPM,
    HOP_SAMPLES,
    SAMPLE_RATE,
    AggregatedFrames,
    CoarseAnalysis,
    analyze_coarse,
    estimate_tempo,
    estimate_tempo_from_pcm,
    onset_envelope,
)
from musso.sidecar import FIELD_REGISTRY, Segment, Sidecar, SidecarValidationError

SR = SAMPLE_RATE


def _clicks(
    bpm: float,
    *,
    seconds: float = 16.0,
    phase: float = 0.3,
    accent: bool = True,
) -> np.ndarray:
    """Decaying-burst clicks on every beat; beat 1 of each bar accented.

    With ``accent`` the bar-start clicks are full amplitude and the
    other beats 0.45x, so the folded-at-bar-period argmax must land on
    ``phase`` (mod bar), not on an arbitrary beat.
    """
    count = int(round(seconds * SR))
    samples = np.zeros(count, dtype=np.float64)
    period = 60.0 / bpm
    dur = int(round(0.05 * SR))
    burst_t = np.arange(dur, dtype=np.float64) / SR
    burst = np.sin(2.0 * np.pi * 880.0 * burst_t) * np.exp(-burst_t / 0.015) * 0.8
    t = phase
    index = 0
    while t < seconds:
        amp = 1.0 if not accent or index % 4 == 0 else 0.45
        start = int(round(t * SR))
        stop = min(count, start + dur)
        if stop > start:
            samples[start:stop] += burst[: stop - start] * amp
        t += period
        index += 1
    return samples.astype(np.float32)


def _phase_error(phase_s: float, expected_s: float, bpm: float) -> float:
    bar_s = 4.0 * 60.0 / bpm
    return (phase_s - expected_s + bar_s / 2.0) % bar_s - bar_s / 2.0


def _assert_tempo_and_phase(
    estimate_bpm: float, bar_phase_s: float, bpm: float, phase: float
) -> None:
    assert estimate_bpm == pytest.approx(bpm, rel=0.02)
    bar_s = 4.0 * 60.0 / bpm
    assert abs(_phase_error(bar_phase_s, phase, bpm)) <= 0.10 * bar_s


@pytest.mark.parametrize("bpm", [94.0, 126.0, 140.0])
def test_click_tempo_and_bar_phase(bpm: float) -> None:
    # Acceptance: within +-2% tempo, phase within 10% of a bar. Integer
    # frame lags alone cannot do this at 140 bpm (9.23 frames/beat).
    estimate = estimate_tempo(analyze_coarse(_clicks(bpm)))
    _assert_tempo_and_phase(estimate.tempo_bpm, estimate.bar_phase_s, bpm, 0.3)
    assert estimate.tempo_confidence >= 0.30
    assert not estimate.low_confidence
    assert estimate.unit_bars == 4


def test_tempo_from_pcm_convenience() -> None:
    estimate = estimate_tempo_from_pcm(_clicks(140.0))
    _assert_tempo_and_phase(estimate.tempo_bpm, estimate.bar_phase_s, 140.0, 0.3)
    with pytest.raises(ValueError, match="sample_rate"):
        estimate_tempo_from_pcm(_clicks(140.0), sample_rate=44100)
    with pytest.raises(ValueError, match="start_s < end_s"):
        estimate_tempo_from_pcm(_clicks(140.0, seconds=4.0), start_s=3.0, end_s=99.0)


def test_onset_envelope_definition() -> None:
    # Frozen definition: per frame, sum over bins of positive log-mag diffs.
    magnitude = np.array(
        [
            [1.0, np.exp(2.0), np.exp(1.0), np.exp(1.0)],
            [1.0, 1.0, np.exp(3.0), np.exp(2.0)],
            [2.0, 1.0, 1.0, 4.0],
        ]
    )
    times = np.array([0.0, 0.05, 0.10, 0.15])
    empty2d = np.empty((0, 12))
    empty1d = np.empty(0)
    analysis = CoarseAnalysis(
        freqs=np.array([0.0, 100.0, 200.0]),
        times=times,
        magnitude=magnitude,
        chroma=np.zeros((4, 12)),
        log_energy=np.zeros(4),
        flatness=np.zeros(4),
        centroid_hz=np.zeros(4),
        aggregated=AggregatedFrames(
            chroma=empty2d,
            log_energy=empty1d,
            flatness=empty1d,
            centroid_hz=empty1d,
            times=empty1d,
            window_s=0.5,
        ),
        n_samples=4000,
    )
    env_times, env = onset_envelope(analysis)
    assert env_times == pytest.approx(times[1:])
    assert env == pytest.approx([2.0, 3.0, np.log(4.0)])
    # A frame slice keeps the onset at its first frame (diff vs previous).
    slice_times, slice_env = onset_envelope(analysis, frame_start=2, frame_end=4)
    assert slice_times == pytest.approx(times[2:])
    assert slice_env == pytest.approx([3.0, np.log(4.0)])
    time_times, time_env = onset_envelope(analysis, start_s=0.05, end_s=0.15)
    assert time_times == pytest.approx(times[1:3])
    assert time_env == pytest.approx([2.0, 3.0])


def test_segment_range_api_honoured() -> None:
    # 94 bpm clicks, then (sample-exact at 10 s) 126 bpm clicks whose
    # bar starts sit at segment-local 0.4 s. Estimates on the second
    # window must return 126 and a segment-local phase, via every API.
    pcm = np.concatenate([_clicks(94.0, seconds=10.0), _clicks(126.0, seconds=10.0, phase=0.4)])
    analysis = analyze_coarse(pcm)

    by_time = estimate_tempo(analysis, start_s=10.0, end_s=20.0)
    _assert_tempo_and_phase(by_time.tempo_bpm, by_time.bar_phase_s, 126.0, 0.4)

    frame_start = int(np.searchsorted(analysis.times, 10.0, side="left"))
    frame_end = int(np.searchsorted(analysis.times, 20.0, side="left"))
    by_frame = estimate_tempo(analysis, frame_start=frame_start, frame_end=frame_end)
    window_start = frame_start * HOP_SAMPLES / SAMPLE_RATE
    expected_phase = (10.4 - window_start) % (4.0 * 60.0 / 126.0)
    _assert_tempo_and_phase(by_frame.tempo_bpm, by_frame.bar_phase_s, 126.0, expected_phase)

    by_pcm = estimate_tempo_from_pcm(pcm, start_s=10.0, end_s=20.0)
    _assert_tempo_and_phase(by_pcm.tempo_bpm, by_pcm.bar_phase_s, 126.0, 0.4)

    env_times, env = onset_envelope(analysis, start_s=10.0, end_s=20.0)
    assert env.shape == env_times.shape
    assert float(env_times[0]) >= 10.0
    assert float(env_times[-1]) < 20.0

    with pytest.raises(ValueError, match="either a time range or a frame range"):
        estimate_tempo(analysis, start_s=0.0, frame_start=0)
    with pytest.raises(ValueError, match="start_s < end_s"):
        estimate_tempo(analysis, start_s=5.0, end_s=5.0)
    with pytest.raises(ValueError, match="beyond duration"):
        estimate_tempo(analysis, start_s=10.0, end_s=99.0)
    with pytest.raises(ValueError, match="frame_start < frame_end"):
        estimate_tempo(analysis, frame_start=-1, frame_end=10)


def test_no_periodicity_fallback_flagged() -> None:
    silence = np.zeros(8 * SR, dtype=np.float32)
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal(8 * SR) * 0.3).astype(np.float32)
    # Randomly placed clicks: onsets exist, beat periodicity does not.
    rng = np.random.default_rng(2)
    sparse = np.zeros(16 * SR, dtype=np.float64)
    dur = int(round(0.05 * SR))
    burst_t = np.arange(dur, dtype=np.float64) / SR
    burst = np.sin(2.0 * np.pi * 880.0 * burst_t) * np.exp(-burst_t / 0.015) * 0.8
    for centre in rng.uniform(0.3, 15.7, size=40):
        start = int(round(float(centre) * SR))
        sparse[start : start + dur] += burst
    random_clicks = sparse.astype(np.float32)

    for label, pcm in [
        ("silence", silence),
        ("noise", noise),
        ("random clicks", random_clicks),
        ("too short", _clicks(126.0, seconds=1.0)),
    ]:
        estimate = estimate_tempo_from_pcm(pcm)
        assert estimate.tempo_bpm == pytest.approx(FALLBACK_TEMPO_BPM), label
        assert estimate.bar_phase_s == 0.0, label
        assert estimate.unit_bars == 4, label
        assert estimate.low_confidence, label
        assert estimate.tempo_alternates_bpm == (), label

    short = estimate_tempo(analyze_coarse(np.zeros(100, dtype=np.float32)))
    assert short.tempo_bpm == pytest.approx(FALLBACK_TEMPO_BPM)
    assert short.low_confidence


def test_weak_periodicity_low_confidence_unit8() -> None:
    # Real 126 bpm clicks buried in stationary noise (sigma 0.12): the
    # beat is still found, but autocorrelation confidence drops below
    # the low-confidence threshold, so the unit widens to 8 bars.
    rng = np.random.default_rng(3)
    pcm = (_clicks(126.0) + rng.standard_normal(16 * SR) * 0.12).astype(np.float32)
    estimate = estimate_tempo_from_pcm(pcm)
    _assert_tempo_and_phase(estimate.tempo_bpm, estimate.bar_phase_s, 126.0, 0.3)
    assert 0.0 < estimate.tempo_confidence < 0.30
    assert estimate.low_confidence
    assert estimate.unit_bars == 8


@pytest.mark.parametrize(("bpm", "alternate"), [(140.0, 70.0), (70.0, 140.0)])
def test_octave_fold_documented_by_construction(bpm: float, alternate: float) -> None:
    """Octave relatives are stored as alternates; autocorr quality decides.

    Construction: accented clicks exactly on beats. At 140 bpm the
    2-beat lag (70 bpm) also aligns every second beat, so 70 is a
    genuine periodicity of the pattern — but the beat lag's autocorr
    peak is stronger, quality picks 140, and 70 is kept as alternate.
    At 70 bpm the 140 candidate is the half-period lag, which lands
    between beats (autocorr ~0), so 70 wins and 140 is the alternate.
    Both tempi sit in the preferred 70-180 band, so the preference
    band does not decide either case; quality weighting does.
    """
    estimate = estimate_tempo_from_pcm(_clicks(bpm, seconds=20.0))
    _assert_tempo_and_phase(estimate.tempo_bpm, estimate.bar_phase_s, bpm, 0.3)
    assert any(alt == pytest.approx(alternate, rel=0.02) for alt in estimate.tempo_alternates_bpm)


def test_sidecar_tempo_fields_registry_and_roundtrip(tmp_path: Path) -> None:
    for name in (
        "segments.tempo_bpm",
        "segments.bar_phase_s",
        "segments.unit_bars",
        "segments.tempo_confidence",
        "segments.tempo_alternates_bpm",
    ):
        assert FIELD_REGISTRY[name] == ("A4 (#18)", "analysis")

    estimate = estimate_tempo_from_pcm(_clicks(126.0))
    segment = Segment(
        start_s=10.0,
        end_s=20.0,
        source="auto",
        tempo_bpm=estimate.tempo_bpm,
        bar_phase_s=estimate.bar_phase_s,
        unit_bars=estimate.unit_bars,
        tempo_confidence=estimate.tempo_confidence,
        tempo_alternates_bpm=list(estimate.tempo_alternates_bpm),
    )
    sidecar = Sidecar(pcm_hash="a" * 64, duration_s=20.0, segments=[segment])
    loaded = Sidecar.from_dict(sidecar.to_dict())
    assert loaded == sidecar
    disk = sidecar.dump(tmp_path / "sidecar.json")
    assert Sidecar.load(disk) == sidecar

    # Legacy segment dicts without the A4 keys load as None / [].
    legacy = cast(dict[str, Any], sidecar.to_dict())
    legacy_segment = cast(dict[str, Any], legacy["segments"][0])
    for key in (
        "tempo_bpm",
        "bar_phase_s",
        "unit_bars",
        "tempo_confidence",
        "tempo_alternates_bpm",
    ):
        del legacy_segment[key]
    legacy_loaded = Sidecar.from_dict(legacy)
    assert legacy_loaded.segments[0].tempo_bpm is None
    assert legacy_loaded.segments[0].bar_phase_s is None
    assert legacy_loaded.segments[0].unit_bars is None
    assert legacy_loaded.segments[0].tempo_confidence is None
    assert legacy_loaded.segments[0].tempo_alternates_bpm == []

    for mutation, message in [
        ({"tempo_bpm": -1.0}, "tempo_bpm"),
        ({"bar_phase_s": -0.5}, "bar_phase_s"),
        ({"unit_bars": True}, "unit_bars"),
        ({"tempo_confidence": 1.5}, "tempo_confidence"),
        ({"tempo_alternates_bpm": [-70.0]}, "tempo_alternates_bpm"),
    ]:
        bad = cast(dict[str, Any], sidecar.to_dict())
        bad_segment = cast(dict[str, Any], bad["segments"][0])
        bad_segment.update(mutation)
        with pytest.raises(SidecarValidationError, match=message):
            Sidecar.from_dict(bad)
