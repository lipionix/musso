"""A5 segment stats from BP posteriorgram (issue #19).

Unit tests run on synthetic posteriorgrams / salience arrays (fast,
no model). Real-BP tests generate small audio fixtures and run the
pinned Basic Pitch model; when the model is absent they skip with
the skipped-test count in the reason, never silently.
"""

from typing import Any, cast

import numpy as np
import pytest
from helpers import rich_melody_pcm

from musso.analysis import (
    BASS_TRANSITION_DIATONIC,
    BASS_TRANSITION_OTHER,
    BASS_TRANSITION_SAME,
    KeyCandidate,
    TempoEstimate,
    TonicEstimate,
    analyze_coarse,
    bass_transition_weight,
    estimate_tuning_cents,
    posteriorgram_pc_histogram,
    segment_stats,
    shift_posteriorgram,
    smooth_bass_roots,
    store_segment_stats,
)
from musso.model import load_model_path
from musso.sidecar import FIELD_REGISTRY, Sidecar, SidecarValidationError
from musso.transcription import NoteEvent, Transcription, transcribe

SR = 22050
FPS = 86
MODEL_TEST_COUNT = 3
TEMPO_120 = TempoEstimate(
    tempo_bpm=120.0, bar_phase_s=0.0, unit_bars=4, tempo_confidence=1.0, low_confidence=False
)


def _bin(midi: int) -> int:
    """Centre contour bin (middle sub-bin) for a MIDI note."""
    return (midi - 21) * 3 + 1


def _fake_transcription(
    posteriorgram: np.ndarray, notes: tuple[NoteEvent, ...] = ()
) -> Transcription:
    frames = posteriorgram.shape[0]
    return Transcription(
        notes=notes,
        posteriorgram=posteriorgram.astype(np.float32),
        note_frames=np.zeros((frames, 88), dtype=np.float32),
        onset_frames=np.zeros((frames, 88), dtype=np.float32),
        contour_f0=np.zeros(frames, dtype=np.float32),
    )


def _progression_posteriorgram(
    bars: list[tuple[int, list[int]]], bar_s: float = 2.0, bass_amp: float = 0.9
) -> np.ndarray:
    frames = int(round(len(bars) * bar_s * FPS))
    pg = np.zeros((frames, 264), dtype=np.float64)
    for bar_index, (bass, chord) in enumerate(bars):
        f0 = int(bar_index * bar_s * FPS)
        f1 = int((bar_index + 1) * bar_s * FPS)
        pg[f0:f1, _bin(bass)] = bass_amp
        for midi in chord:
            pg[f0:f1, _bin(midi)] = 0.6
    return pg


def _tonic(pc: int, mode: str) -> TonicEstimate:
    top2 = (
        KeyCandidate(tonic_pc=pc, mode=mode, correlation=0.9),
        KeyCandidate(tonic_pc=(pc + 7) % 12, mode=mode, correlation=0.5),
    )
    return TonicEstimate(
        tonic_pc=pc,
        mode=mode,
        top2=top2,
        margin=0.4,
        pc_histogram=np.zeros(12),
        correlations=np.zeros(24),
    )


def test_tuning_shift_moves_bins_before_pc_folding() -> None:
    pg = np.zeros((4, 264))
    pg[:, 120] = 1.0  # first bin of MIDI 61 (C#)
    assert int(np.argmax(posteriorgram_pc_histogram(pg))) == 1
    # +40 cents of sharpness -> shift down 1.2 bins -> C (pc 0).
    assert int(np.argmax(posteriorgram_pc_histogram(pg, tuning_cents=40.0))) == 0
    assert np.array_equal(shift_posteriorgram(pg, 0.0), pg)
    shifted = shift_posteriorgram(pg, 100.0)  # -3 bins exactly
    assert shifted[0, 117] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="posteriorgram"):
        posteriorgram_pc_histogram(np.zeros((2, 88)))


def test_transition_prior_matrix_and_presets() -> None:
    assert bass_transition_weight(9, 9, tonic_pc=9, mode="minor") == BASS_TRANSITION_SAME
    # Minor preset A-F and Andalusian A-G are preset steps (0.3).
    assert bass_transition_weight(9, 5, tonic_pc=9, mode="minor") == BASS_TRANSITION_DIATONIC
    assert bass_transition_weight(9, 7, tonic_pc=9, mode="minor") == BASS_TRANSITION_DIATONIC
    # Diatonic neighbour in C major: C-D.
    assert bass_transition_weight(0, 2, tonic_pc=0, mode="major") == BASS_TRANSITION_DIATONIC
    # Non-diatonic leap C-F#; C-D without any prior.
    assert bass_transition_weight(0, 6, tonic_pc=0, mode="major") == BASS_TRANSITION_OTHER
    assert bass_transition_weight(0, 2) == BASS_TRANSITION_OTHER
    with pytest.raises(ValueError, match="prev_pc"):
        bass_transition_weight(12, 0)


def test_viterbi_smoothing_resists_weak_flicker_and_marks_silence() -> None:
    salience = np.zeros((4, 12))
    salience[0, 9] = 0.9
    salience[1, 9] = 0.45
    salience[1, 0] = 0.50  # flicker, margin 0.05 < 0.15 override
    salience[3, 9] = 0.9
    hints = smooth_bass_roots(salience, tonic_pc=9, mode="minor")
    assert hints == (9, 9, None, 9)


def test_chromatic_override_lets_strong_data_win_over_prior() -> None:
    salience = np.zeros((2, 12))
    salience[0, 9] = 0.9
    salience[1, 9] = 0.50
    salience[1, 2] = 0.95  # margin 0.45 > 0.15: chromatic D wins
    assert smooth_bass_roots(salience, tonic_pc=9, mode="minor") == (9, 2)
    with pytest.raises(ValueError, match="salience"):
        smooth_bass_roots(np.zeros((2, 11)))


def test_segment_stats_synthetic_grid_weights_energy_bassline() -> None:
    bars = [(45, [52, 57, 60]), (41, [53, 57, 60]), (48, [55, 60, 64]), (43, [55, 59, 62])]
    pg = _progression_posteriorgram(bars)
    notes = tuple(
        NoteEvent(start=bar_index * 2.0, duration=2.0, midi=bass, confidence=0.9)
        for bar_index, (bass, _) in enumerate(bars)
    ) + (NoteEvent(start=0.0, duration=0.2, midi=36, confidence=0.9),)
    stats = segment_stats(_fake_transcription(pg, notes), TEMPO_120, tonic=_tonic(9, "minor"))
    # Half-bar hints; R1 owns merging, A5 must not emit slots.
    assert stats.bass_root_hints == (9, 9, 5, 5, 0, 0, 7, 7)
    assert stats.slot_weights[0] == 0.0
    assert all(weight > 0.2 for weight in stats.slot_weights[1:])
    assert len(stats.slot_weights) == len(stats.slot_energy) == 4
    assert all(energy > 0.8 for energy in stats.slot_energy)
    assert stats.bassline is not None
    assert [midi for _, _, midi in stats.bassline] == [45, 41, 48, 43]
    assert stats.key_disagreement is False or stats.tonic_pc is not None


def test_segment_stats_phase_offset_grid() -> None:
    pg = _progression_posteriorgram([(45, [57]), (41, [53])])
    tempo = TempoEstimate(
        tempo_bpm=120.0, bar_phase_s=0.5, unit_bars=4, tempo_confidence=1.0, low_confidence=False
    )
    stats = segment_stats(_fake_transcription(pg), tempo, duration_s=4.0)
    # First half-bar starts at -0.5 s, so 4.0 s spans 5 half-bars;
    # first bar starts at -1.5 s, so bars start at -1.5, 0.5, 2.5.
    assert len(stats.bass_root_hints) == 5
    assert len(stats.slot_weights) == 3


def test_segment_stats_silence_and_disagreement_flag() -> None:
    silence = _fake_transcription(np.zeros((FPS, 264)))
    stats = segment_stats(silence, TEMPO_120, tonic=_tonic(9, "minor"))
    assert stats.bass_root_hints == (None,)
    assert stats.bassline is None
    assert stats.tonic_pc is None
    assert stats.key_disagreement is False
    assert float(stats.pc_hist.sum()) == 0.0

    pg = _progression_posteriorgram([(48, [64, 67]), (48, [64, 67])], bar_s=2.0)
    stats = segment_stats(_fake_transcription(pg), TEMPO_120, tonic=_tonic(9, "minor"))
    assert stats.tonic_pc == 0
    assert stats.key_disagreement is True  # flagged, prior not overridden
    assert stats.bass_root_hints == (0, 0, 0, 0)

    with pytest.raises(ValueError, match="tempo_bpm"):
        segment_stats(
            silence,
            TempoEstimate(
                tempo_bpm=0.0,
                bar_phase_s=0.0,
                unit_bars=4,
                tempo_confidence=0.0,
                low_confidence=True,
            ),
        )


def test_sidecar_segment_stats_roundtrip_registry_and_validation() -> None:
    for name in (
        "segments.pc_hist",
        "segments.bass_root_hints",
        "segments.bassline",
        "segments.slot_weights",
        "segments.slot_energy",
    ):
        assert FIELD_REGISTRY[name] == ("A5 (#19)", "segment_stats")

    pg = _progression_posteriorgram([(45, [57]), (41, [53])])
    stats = segment_stats(_fake_transcription(pg), TEMPO_120)
    sidecar = Sidecar(pcm_hash="b" * 64, duration_s=4.0)
    segment = sidecar.append_segment(0.0, 4.0, source="auto")
    store_segment_stats(sidecar, segment, stats)
    assert segment.bass_root_hints == list(stats.bass_root_hints)
    assert segment.pc_hist is not None and len(segment.pc_hist) == 12
    loaded = Sidecar.from_dict(sidecar.to_dict())
    assert loaded == sidecar

    foreign = Sidecar(pcm_hash="c" * 64, duration_s=4.0)
    with pytest.raises(ValueError, match="not a record"):
        store_segment_stats(foreign, segment, stats)

    legacy = cast(dict[str, Any], sidecar.to_dict())
    legacy_segment = cast(dict[str, Any], legacy["segments"][0])
    for key in ("pc_hist", "bass_root_hints", "bassline", "slot_weights", "slot_energy"):
        del legacy_segment[key]
    legacy_loaded = Sidecar.from_dict(legacy)
    assert legacy_loaded.segments[0].pc_hist is None
    assert legacy_loaded.segments[0].bass_root_hints is None
    assert legacy_loaded.segments[0].bassline is None
    assert legacy_loaded.segments[0].slot_weights is None
    assert legacy_loaded.segments[0].slot_energy is None

    for mutation, message in [
        ({"pc_hist": [0.0] * 11}, "pc_hist"),
        ({"bass_root_hints": [12]}, "bass_root_hints"),
        ({"bassline": [[0.0, 1.0, 200]]}, "bassline"),
        ({"slot_weights": [-1.0]}, "slot_weights"),
        ({"slot_energy": [-0.5]}, "slot_energy"),
    ]:
        bad = cast(dict[str, Any], sidecar.to_dict())
        cast(dict[str, Any], bad["segments"][0]).update(mutation)
        with pytest.raises(SidecarValidationError, match=message):
            Sidecar.from_dict(bad)


@pytest.fixture(scope="module")
def require_bp_model() -> None:
    try:
        load_model_path()
    except Exception as exc:
        pytest.skip(
            f"BP model absent ({exc}); {MODEL_TEST_COUNT} real-BP segment-stats "
            "tests skipped (count reported, never silent)"
        )


def _real_stats(pcm: np.ndarray, *, tonic: TonicEstimate | None = None) -> Any:
    transcription = transcribe(pcm, SR)
    assert transcription is not None
    return segment_stats(transcription, TEMPO_120, tonic=tonic)


def _progression_pcm(bars: list[tuple[int, list[int]]]) -> np.ndarray:
    notes: list[tuple[float, float, int]] = []
    for index, (bass, chord) in enumerate(bars):
        start = index * 2.0
        notes.append((start, start + 2.0, bass))
        notes.extend((start, start + 2.0, midi) for midi in chord)
    return rich_melody_pcm(notes, total_seconds=len(bars) * 2.0, waveform="saw", amplitude=0.35)


def _slot_matches(hints: tuple[int | None, ...], roots: list[int]) -> int:
    return sum(1 for bar, root in enumerate(roots) if root in hints[2 * bar : 2 * bar + 2])


@pytest.mark.model
@pytest.mark.gate
def test_real_bp_am_f_c_g_roots(require_bp_model: None) -> None:
    # Acceptance: synthetic Am-F-C-G -> roots correct >= 3/4 slots.
    pcm = _progression_pcm(
        [(45, [52, 57, 60]), (41, [53, 57, 60]), (48, [55, 60, 64]), (43, [55, 59, 62])]
    )
    stats = _real_stats(pcm, tonic=_tonic(9, "minor"))
    assert _slot_matches(stats.bass_root_hints, [9, 5, 0, 7]) >= 3
    assert stats.bass_root_hints == (9, 9, 5, 5, 0, 0, 7, 7)


@pytest.mark.model
def test_real_bp_dorian_follows_data_not_preset(require_bp_model: None) -> None:
    # D Dorian roots D-E-F-G under an A-minor whole-track prior:
    # the preset prior must not drag roots onto A-minor presets.
    pcm = _progression_pcm(
        [(38, [50, 57, 62]), (40, [52, 59, 64]), (41, [53, 60, 65]), (43, [55, 62, 67])]
    )
    stats = _real_stats(pcm, tonic=_tonic(9, "minor"))
    assert _slot_matches(stats.bass_root_hints, [2, 4, 5, 7]) >= 3
    assert stats.bass_root_hints == (2, 2, 4, 4, 5, 5, 7, 7)


def _detuned_saw(midi_float: float, seconds: float = 4.0) -> np.ndarray:
    count = int(round(seconds * SR))
    t = np.arange(count, dtype=np.float64) / SR
    freq = 440.0 * 2.0 ** ((midi_float - 69) / 12.0)
    phase = 2.0 * np.pi * freq * t
    tone = sum(np.sin(k * phase) / k for k in range(1, 9))
    tone = tone / float(np.max(np.abs(tone))) * 0.5
    gate = (t >= 0.2) & (t <= 3.8)
    return np.where(gate, tone, 0.0).astype(np.float32)


@pytest.mark.model
def test_real_bp_detuned40_pc_argmax_after_tuning(require_bp_model: None) -> None:
    # Acceptance: +40c detuned A -> PC argmax still A after A3 tuning.
    pcm = _detuned_saw(69.4)
    tuning = estimate_tuning_cents(analyze_coarse(pcm))
    assert tuning is not None and tuning == pytest.approx(40.0, abs=15.0)
    transcription = transcribe(pcm, SR)
    assert transcription is not None
    plain = segment_stats(transcription, TEMPO_120)
    corrected = segment_stats(transcription, TEMPO_120, tuning_cents=tuning)
    assert int(np.argmax(corrected.pc_hist)) == 9
    assert float(corrected.pc_hist[9] / corrected.pc_hist.sum()) > float(
        plain.pc_hist[9] / plain.pc_hist.sum()
    )
