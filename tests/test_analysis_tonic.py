"""A3 whole-track tonic + tuning (issue #17)."""

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pytest
from helpers import midi_to_freq

from musso.analysis import (
    SAMPLE_RATE,
    TonicEstimate,
    analyze_coarse,
    analyze_tonic_tuning,
    correlate_key_templates,
    estimate_tonic,
    estimate_tuning_cents,
    key_disagreement,
    ks_template,
    pc_histogram,
)
from musso.sidecar import FIELD_REGISTRY, Sidecar, SidecarValidationError, Tonic, TonicCandidate

SR = SAMPLE_RATE


def _tone(midi: int, seconds: float, cents: float = 0.0) -> np.ndarray:
    count = int(round(seconds * SR))
    t = np.arange(count, dtype=np.float64) / SR
    freq = midi_to_freq(midi) * 2.0 ** (cents / 1200.0)
    return (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _chord(notes: Sequence[tuple[int, float]], seconds: float) -> np.ndarray:
    count = int(round(seconds * SR))
    t = np.arange(count, dtype=np.float64) / SR
    samples = np.zeros(count, dtype=np.float64)
    for midi, weight in notes:
        samples += weight * np.sin(2.0 * np.pi * midi_to_freq(midi) * t)
    return samples.astype(np.float32)


def _sequence(parts: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts)


def _c_major_track() -> np.ndarray:
    # Root-weighted triads C - F - G - Am, 2 s each.
    return _sequence(
        [
            _chord([(60, 1.0), (64, 0.35), (67, 0.35)], 2.0),
            _chord([(65, 1.0), (69, 0.35), (72, 0.35)], 2.0),
            _chord([(67, 1.0), (71, 0.35), (74, 0.35)], 2.0),
            _chord([(57, 1.0), (60, 0.35), (64, 0.35)], 2.0),
        ]
    )


def _a_minor_track() -> np.ndarray:
    # Am - F - C - G with the tonic chord held twice as long.
    return _sequence(
        [
            _chord([(57, 1.0), (60, 0.35), (64, 0.35)], 4.0),
            _chord([(65, 1.0), (69, 0.35), (72, 0.35)], 2.0),
            _chord([(60, 1.0), (64, 0.35), (67, 0.35)], 2.0),
            _chord([(67, 1.0), (71, 0.35), (74, 0.35)], 2.0),
        ]
    )


def _f_sharp_major_track() -> np.ndarray:
    # F# - C# - G# - D#m with the tonic chord held twice as long.
    return _sequence(
        [
            _chord([(66, 1.0), (70, 0.35), (73, 0.35)], 4.0),
            _chord([(61, 1.0), (65, 0.35), (68, 0.35)], 2.0),
            _chord([(68, 1.0), (72, 0.35), (75, 0.35)], 2.0),
            _chord([(63, 1.0), (66, 0.35), (70, 0.35)], 2.0),
        ]
    )


def _d_dorian_track() -> np.ndarray:
    # D dorian melody with tonic emphasis (KS has no dorian template;
    # the D-long tones carry the tonic PC to top-1).
    return _sequence(
        [_tone(62, 2.0)]
        + [_tone(midi, 1.0) for midi in (64, 65, 67, 69, 71, 72, 74)]
        + [_tone(62, 2.0)]
    )


def _melody(cents: float) -> np.ndarray:
    return _sequence([_tone(midi, 1.0, cents=cents) for midi in (60, 64, 67, 72)])


def _to_sidecar_tonic(estimate: TonicEstimate) -> Tonic | None:
    if estimate.tonic_pc is None or estimate.mode is None or len(estimate.top2) != 2:
        return None
    first, second = estimate.top2
    return Tonic(
        tonic_pc=estimate.tonic_pc,
        mode=estimate.mode,
        top2=(
            TonicCandidate(tonic_pc=first.tonic_pc, mode=first.mode, correlation=first.correlation),
            TonicCandidate(
                tonic_pc=second.tonic_pc, mode=second.mode, correlation=second.correlation
            ),
        ),
        margin=estimate.margin,
    )


def test_ks_template_vectors_match_design_table() -> None:
    # Vectors copied from docs/DESIGN.md appendix "KS templates (A3)".
    assert tuple(ks_template(0, "major")) == (
        6.35,
        2.23,
        3.48,
        2.33,
        4.38,
        4.09,
        2.52,
        5.19,
        2.39,
        3.66,
        2.29,
        2.88,
    )
    assert tuple(ks_template(9, "minor")) == (
        5.38,
        2.60,
        3.53,
        2.54,
        4.75,
        3.98,
        2.69,
        3.34,
        3.17,
        6.33,
        2.68,
        3.52,
    )
    assert tuple(ks_template(6, "major")) == (
        2.52,
        5.19,
        2.39,
        3.66,
        2.29,
        2.88,
        6.35,
        2.23,
        3.48,
        2.33,
        4.38,
        4.09,
    )
    with pytest.raises(ValueError, match="tonic_pc"):
        ks_template(12, "major")
    with pytest.raises(ValueError, match="mode"):
        ks_template(0, "dorian")


def test_correlate_perfect_profile_histogram() -> None:
    ranked = correlate_key_templates(ks_template(0, "major"))
    assert len(ranked) == 24
    assert (ranked[0].tonic_pc, ranked[0].mode) == (0, "major")
    assert ranked[0].correlation == pytest.approx(1.0)


def test_correlate_flat_histogram_is_defined_zero() -> None:
    ranked = correlate_key_templates(np.ones(12))
    assert len(ranked) == 24
    assert all(candidate.correlation == 0.0 for candidate in ranked)
    with pytest.raises(ValueError, match="shape"):
        correlate_key_templates(np.ones(6))


@pytest.mark.parametrize(
    ("track", "expected_pc", "expected_mode"),
    [
        (_c_major_track, 0, "major"),
        (_a_minor_track, 9, "minor"),
        (_f_sharp_major_track, 6, "major"),
        (_d_dorian_track, 2, "minor"),
    ],
)
def test_synthetic_tracks_correct_tonic_top1(
    track: Any, expected_pc: int, expected_mode: str
) -> None:
    estimate = estimate_tonic(analyze_coarse(track()))
    assert estimate.tonic_pc == expected_pc
    assert estimate.mode == expected_mode
    assert len(estimate.top2) == 2
    assert (estimate.top2[0].tonic_pc, estimate.top2[0].mode) == (expected_pc, expected_mode)
    assert estimate.top2[0].correlation >= estimate.top2[1].correlation
    assert estimate.margin == pytest.approx(
        estimate.top2[0].correlation - estimate.top2[1].correlation
    )
    assert estimate.margin >= 0.0
    assert estimate.correlations.shape == (24,)
    assert np.all(np.isfinite(estimate.correlations))
    assert np.all(np.abs(estimate.correlations) <= 1.0)


def test_pc_histogram_is_duration_weighted() -> None:
    pcm = _sequence([_tone(60, 3.0), _tone(65, 1.0)])
    analysis = analyze_coarse(pcm)
    histogram = pc_histogram(analysis)
    expected = np.sum(analysis.aggregated.chroma, axis=0) * analysis.aggregated.window_s
    assert np.allclose(histogram, expected)
    # 3 s of C vs 1 s of F: C bin dominates by duration.
    assert histogram[0] > 2.0 * histogram[5]


@pytest.mark.parametrize(("cents", "expected"), [(40.0, 40.0), (-35.0, -35.0), (0.0, 0.0)])
def test_tuning_estimate_detuned(cents: float, expected: float) -> None:
    analysis = analyze_coarse(_melody(cents))
    estimate = estimate_tuning_cents(analysis)
    assert estimate is not None
    # Acceptance gate: detuned-by-+40c fixture within +-15c (others same gate).
    assert abs(estimate - expected) <= 15.0


def test_tuning_rejects_bad_parameters() -> None:
    analysis = analyze_coarse(_tone(69, 1.0))
    with pytest.raises(ValueError, match="top_n"):
        estimate_tuning_cents(analysis, top_n=0)
    with pytest.raises(ValueError, match="fmin_hz"):
        estimate_tuning_cents(analysis, fmin_hz=2000.0, fmax_hz=100.0)
    with pytest.raises(ValueError, match="min_rel_magnitude"):
        estimate_tuning_cents(analysis, min_rel_magnitude=0.0)


def test_silence_is_defined_without_nan() -> None:
    result = analyze_tonic_tuning(analyze_coarse(np.zeros(2 * SR, dtype=np.float32)))
    assert result.tonic.tonic_pc is None
    assert result.tonic.mode is None
    assert result.tonic.top2 == ()
    assert result.tonic.margin == 0.0
    assert np.all(result.tonic.pc_histogram == 0.0)
    assert np.all(result.tonic.correlations == 0.0)
    assert np.all(np.isfinite(result.tonic.correlations))
    assert result.tuning_cents is None


def test_empty_input_is_defined_without_nan() -> None:
    result = analyze_tonic_tuning(analyze_coarse(np.zeros(100, dtype=np.float32)))
    assert result.tonic.tonic_pc is None
    assert result.tonic.top2 == ()
    assert result.tuning_cents is None


def test_key_disagreement_flag() -> None:
    c_estimate = estimate_tonic(analyze_coarse(_c_major_track()))
    a_estimate = estimate_tonic(analyze_coarse(_a_minor_track()))
    silence = estimate_tonic(analyze_coarse(np.zeros(SR, dtype=np.float32)))
    assert key_disagreement(c_estimate, a_estimate)
    assert not key_disagreement(c_estimate, c_estimate)
    assert not key_disagreement(c_estimate, silence)
    assert not key_disagreement(silence, a_estimate)


def test_sidecar_registry_and_roundtrip() -> None:
    assert FIELD_REGISTRY["tuning_cents"] == ("A3 (#17)", "analysis")
    assert FIELD_REGISTRY["tonic"] == ("A3 (#17)", "analysis")

    result = analyze_tonic_tuning(analyze_coarse(_c_major_track()))
    tonic = _to_sidecar_tonic(result.tonic)
    assert tonic is not None
    assert result.tuning_cents is not None
    sidecar = Sidecar(
        pcm_hash="b" * 64,
        duration_s=8.0,
        tuning_cents=result.tuning_cents,
        tonic=tonic,
    )
    loaded = Sidecar.from_dict(sidecar.to_dict())
    assert loaded == sidecar
    assert loaded.tonic is not None
    assert (loaded.tonic.tonic_pc, loaded.tonic.mode) == (0, "major")
    assert loaded.tuning_cents == pytest.approx(result.tuning_cents)

    # Files predating A3 (no keys) load as None.
    legacy = cast(dict[str, Any], sidecar.to_dict())
    del legacy["tuning_cents"]
    del legacy["tonic"]
    loaded_legacy = Sidecar.from_dict(legacy)
    assert loaded_legacy.tuning_cents is None
    assert loaded_legacy.tonic is None

    # Explicit nulls (silence) also load as None.
    silent = Sidecar(pcm_hash="b" * 64, duration_s=8.0)
    assert Sidecar.from_dict(silent.to_dict()) == silent


def test_sidecar_rejects_invalid_a3_fields() -> None:
    result = analyze_tonic_tuning(analyze_coarse(_c_major_track()))
    tonic = _to_sidecar_tonic(result.tonic)
    assert tonic is not None
    assert result.tuning_cents is not None
    sidecar = Sidecar(
        pcm_hash="b" * 64,
        duration_s=8.0,
        tuning_cents=result.tuning_cents,
        tonic=tonic,
    )

    def mutated() -> dict[str, Any]:
        return cast(dict[str, Any], sidecar.to_dict())

    bad_tuning = mutated()
    bad_tuning["tuning_cents"] = 999.0
    with pytest.raises(SidecarValidationError, match="tuning_cents"):
        Sidecar.from_dict(bad_tuning)

    bad_mode = mutated()
    cast(dict[str, Any], bad_mode["tonic"])["mode"] = "dorian"
    with pytest.raises(SidecarValidationError, match="mode"):
        Sidecar.from_dict(bad_mode)

    bad_margin = mutated()
    cast(dict[str, Any], bad_margin["tonic"])["margin"] = 0.5
    with pytest.raises(SidecarValidationError, match="margin"):
        Sidecar.from_dict(bad_margin)

    bad_correlation = mutated()
    bad_top2 = cast(list[dict[str, Any]], cast(dict[str, Any], bad_correlation["tonic"])["top2"])
    bad_top2[0]["correlation"] = 1.5
    with pytest.raises(SidecarValidationError, match="correlation"):
        Sidecar.from_dict(bad_correlation)

    bad_pc = mutated()
    cast(dict[str, Any], bad_pc["tonic"])["tonic_pc"] = 12
    with pytest.raises(SidecarValidationError, match="tonic_pc"):
        Sidecar.from_dict(bad_pc)
