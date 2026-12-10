"""Vocal-led producer (#157): starter peak-ratio rule + CLI-path wiring.

Producer separation is calibrated on the synthetic timbres (harmonic
vocal-like stack vs sine vs pulse; see analysis.py #157 header): fires on
harmonic fixtures, silent on sine/pulse. The integration test drives the
real single-track cold path on a harmonic fixture and asserts the fired
report lines (dual-source selection falls back to the BP line when RMVPE
weights are absent, so no model download is required here).
"""

import importlib.util
import io
import wave
from pathlib import Path
from typing import Any

import numpy as np

from musso.analysis import (
    SegmentCandidate,
    analyze_coarse,
    detect_vocal_led,
    store_segment_candidates,
)
from musso.constants import SAMPLE_RATE
from musso.sidecar import Sidecar
from musso.single import prepare_track

ROOT = Path(__file__).resolve().parent.parent
SR = SAMPLE_RATE


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load("musso_gen_fixtures_tool_157", ROOT / "tools" / "spikes" / "gen_fixtures.py")
SPECS = {spec.fid: spec for spec in gen.SPECS}


def _detect(fid: str) -> Any:
    audio, _beats, _notes = gen.render(SPECS[fid])
    return detect_vocal_led(analyze_coarse(audio.astype(np.float32), sample_rate=SR))


def test_producer_fires_on_harmonic_not_sine_or_pulse() -> None:
    harmonic = _detect("f01")  # vocal-like / harmonic
    sine = _detect("f02")  # instrumental / sine
    pulse = _detect("f03")  # instrumental / pulse
    assert harmonic.fired
    assert 0.25 <= harmonic.median_peak_ratio <= 0.55
    assert not sine.fired
    assert sine.median_peak_ratio < 0.25
    assert not pulse.fired
    assert pulse.median_peak_ratio > 0.55
    assert harmonic.frames_sampled > 0


def test_producer_silent_on_silence() -> None:
    estimate = detect_vocal_led(analyze_coarse(np.zeros(SR * 2, dtype=np.float32)))
    assert not estimate.fired
    assert estimate.median_peak_ratio == 0.0


def _candidate(start_s: float, score: float) -> SegmentCandidate:
    return SegmentCandidate(
        start_s=start_s,
        end_s=start_s + 10.0,
        edge=False,
        score=score,
        centroid_hz=1000.0,
        start_frame=int(start_s * 2),
        end_frame=int(start_s * 2) + 20,
    )


def test_store_segment_candidates_presorted_keeps_caller_order() -> None:
    candidates = (_candidate(0.0, 1.0), _candidate(20.0, 9.0), _candidate(40.0, 5.0))
    sidecar = Sidecar(pcm_hash="d" * 64, duration_s=120.0)
    chosen = store_segment_candidates(sidecar, candidates, presorted=True)
    assert chosen is not None and chosen.start_s == 0.0
    assert [seg.start_s for seg in sidecar.segments] == [0.0, 20.0, 40.0]

    plain = Sidecar(pcm_hash="e" * 64, duration_s=120.0)
    chosen_plain = store_segment_candidates(plain, candidates)
    assert chosen_plain is not None and chosen_plain.start_s == 20.0


def _write_wav(path: Path, audio: np.ndarray) -> Path:
    # Pad to whole seconds: sidecar rounds segment ends to 6dp, which can
    # exceed estimate_tempo_from_pcm's 1e-9 duration tolerance by ~1e-7.
    whole = int(np.ceil(len(audio) / SR)) * SR
    if whole > len(audio):
        audio = np.concatenate([audio, np.zeros(whole - len(audio))])
    pcm = np.round(np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())
    return path


def test_single_path_fires_dual_source_on_harmonic_track(tmp_path: Path) -> None:
    audio, _beats, _notes = gen.render(SPECS["f01"])  # harmonic, <32 s whole-file
    source = _write_wav(tmp_path / "harmonic.wav", audio)
    report = io.StringIO()
    prepared = prepare_track(source, report=report, cache_dir=tmp_path / "cache")
    assert prepared.schedule is not None
    text = report.getvalue()
    assert "vocal-led track detected" in text
    assert "dual-source selection:" in text


def test_single_path_stays_bp_only_on_sine_track(tmp_path: Path) -> None:
    audio, _beats, _notes = gen.render(SPECS["f02"])  # sine, <32 s whole-file
    source = _write_wav(tmp_path / "sine.wav", audio)
    report = io.StringIO()
    prepared = prepare_track(source, report=report, cache_dir=tmp_path / "cache")
    assert prepared.schedule is not None
    text = report.getvalue()
    assert "vocal-led track detected" not in text
    assert "dual-source selection:" not in text
