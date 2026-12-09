"""V1 synthetic fixture suite (issue #53): machinery checks, not quality claims.

Generated audio only (written under tmp_path; no committed audio, no
external corpora). Deterministic: every generator is a pure function of
its spec constants, so re-rendering yields byte-identical PCM.

Strata (one test family each):
- silence refuse + <6 s refuse, through decode_once (F3);
- click-track tempo at 94/126/140 bpm (A4 pattern, +/-2% + phase);
- chord-sequence key + per-half-bar roots (A1/A3: whole-track tonic
  exact, measured root PC per half-bar slice, hint agreement 1.0);
- transcode pair wav->mp3(libmp3lame)->wav: same grid cell + tonic,
  chosen-segment IoU >= 0.5. The schedule seed derives from pcm_hash
  (derive_seed), so the post-transcode seed MAY differ -- documented,
  never asserted equal. If ffmpeg's libmp3lame encoder is absent the
  test SKIPS with the reason printed in pytest's skip summary (-rs),
  never a silent pass;
- retag pair: same PCM + LIST metadata chunk -> same pcm_hash, same
  seed, and a decode-index cache hit on the retagged path;
- 32 s+ candidate sanity, asserted numerically: non-empty, <= 3, all
  within track bounds, chosen_segment present in the sidecar.

The P0.2 spike generator (tools/spikes/gen_fixtures.py, consumed by
issue #54 via tools/spikes/bench_ref.py) keeps its path and specs;
test_p02_generator_path_pinned guards that contract.
"""

import hashlib
import importlib.util
import json
import shutil
import struct
import subprocess
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from _pytest.monkeypatch import MonkeyPatch
from helpers import chord_pcm, iou, phase_error, write_pcm_wav, write_tone_wav

from musso.analysis import (
    SAMPLE_RATE,
    ConfidenceGrid,
    SegmentCandidate,
    TonicEstimate,
    analyze_coarse,
    bass_hint_agreement_from_hints,
    chosen_segment,
    confidence_grid,
    estimate_tempo,
    estimate_tonic,
    pc_histogram,
    segment_candidates,
    store_segment_candidates,
)
from musso.decode import (
    DecodeSilenceError,
    DecodeTooShortError,
    decode_once,
)
from musso.schedule import derive_seed
from musso.sidecar import Sidecar

SR = SAMPLE_RATE

CLICK_BPMS = (94.0, 126.0, 140.0)
CLICK_SECONDS = 16.0
CLICK_PHASE_S = 0.3
SHORT_SECONDS = (3.0, 5.5)
CHORD_SECONDS = 2.0
HALF_BAR_SECONDS = CHORD_SECONDS / 2.0


@dataclass(frozen=True)
class ChordSpec:
    """One chord: root midi, third interval (semitones), repeat count."""

    root_midi: int
    third: int
    reps: int


@dataclass(frozen=True)
class ChordSequenceSpec:
    name: str
    chords: tuple[ChordSpec, ...]
    tonic_pc: int
    mode: str


CHORD_SEQUENCES = (
    ChordSequenceSpec(
        "c-major",
        (ChordSpec(60, 4, 1), ChordSpec(65, 4, 1), ChordSpec(67, 4, 1), ChordSpec(57, 3, 1)),
        tonic_pc=0,
        mode="major",
    ),
    ChordSequenceSpec(
        "a-minor",
        (ChordSpec(57, 3, 2), ChordSpec(65, 4, 1), ChordSpec(60, 4, 1), ChordSpec(67, 4, 1)),
        tonic_pc=9,
        mode="minor",
    ),
)


@pytest.fixture(autouse=True)
def cache_dir(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(cache))
    return cache


def click_track_pcm(
    bpm: float, *, seconds: float = CLICK_SECONDS, phase: float = CLICK_PHASE_S
) -> np.ndarray:
    """Decaying-burst clicks per beat; bar-start beats accented (A4 pattern)."""
    count = int(round(seconds * SR))
    samples = np.zeros(count, dtype=np.float64)
    period = 60.0 / bpm
    dur = int(round(0.05 * SR))
    burst_t = np.arange(dur, dtype=np.float64) / SR
    burst = np.sin(2.0 * np.pi * 880.0 * burst_t) * np.exp(-burst_t / 0.015) * 0.8
    t = phase
    index = 0
    while t < seconds:
        amp = 1.0 if index % 4 == 0 else 0.45
        start = int(round(t * SR))
        stop = min(count, start + dur)
        if stop > start:
            samples[start:stop] += burst[: stop - start] * amp
        t += period
        index += 1
    return samples.astype(np.float32)


def _root_weighted_chord(root_midi: int, third: int, seconds: float) -> np.ndarray:
    return chord_pcm([(root_midi, 1.0), (root_midi + third, 0.35), (root_midi + 7, 0.35)], seconds)


def _expanded_chords(spec: ChordSequenceSpec) -> tuple[ChordSpec, ...]:
    return tuple(chord for chord in spec.chords for _ in range(chord.reps))


def chord_sequence_pcm(spec: ChordSequenceSpec) -> np.ndarray:
    """Root-weighted triad sequence; tonic chord weighted by its reps."""
    return np.concatenate(
        [_root_weighted_chord(c.root_midi, c.third, CHORD_SECONDS) for c in _expanded_chords(spec)]
    )


def _measured_half_bar_roots(spec: ChordSequenceSpec) -> tuple[int, ...]:
    """Root PC per 1 s half-bar slice: argmax of the slice PC histogram."""
    pcm = chord_sequence_pcm(spec)
    half = int(round(HALF_BAR_SECONDS * SR))
    measured: list[int] = []
    for start in range(0, pcm.shape[0], half):
        histogram = pc_histogram(analyze_coarse(pcm[start : start + half]))
        measured.append(int(np.argmax(histogram)) % 12)
    return tuple(measured)


# 72 s song: 8 s sections (4 root-weighted triads x 2 s), verse/chorus
# blocks repeat 24 s apart (the A2 candidates pattern). Roots numeric.
SONG_SECTIONS = (
    (57, 53, 48, 55),
    (50, 58, 46, 53),
    (52, 56, 59, 54),
    (57, 53, 48, 55),
    (50, 58, 46, 53),
    (49, 61, 47, 51),
    (57, 53, 48, 55),
    (50, 58, 46, 53),
    (56, 59, 52, 54),
)
SONG_SECONDS = 72.0


def song_pcm() -> np.ndarray:
    """The 72 s repeated-section track (deterministic, seed-free sines)."""
    return np.concatenate(
        [
            _root_weighted_chord(root, 4, CHORD_SECONDS)
            for section in SONG_SECTIONS
            for root in section
        ]
    )


def _summary(
    pcm: np.ndarray,
) -> tuple[TonicEstimate, ConfidenceGrid, tuple[SegmentCandidate, ...]]:
    """One A1 pass -> tonic, confidence grid cell, segment candidates.

    No transcription stage runs in V1, so melody evidence is absent
    (None) on both sides of any pair; the grid cell compared is
    (melody_source, harmony_source, rung) -- flags are snapshots, not
    cell inputs.
    """
    analysis = analyze_coarse(pcm)
    tonic = estimate_tonic(analysis)
    tempo = estimate_tempo(analysis)
    grid = confidence_grid(
        melody_confidence=None,
        tonic_margin=tonic.margin,
        bass_hint_agreement=None,
        edge=False,
        tuning_cents=None,
        tempo_confidence=tempo.tempo_confidence,
    )
    return tonic, grid, segment_candidates(analysis)


def _grid_cell(grid: ConfidenceGrid) -> tuple[str, str, str]:
    return (grid.melody_source, grid.harmony_source, grid.rung)


def _wav_pcm_bytes(path: Path) -> bytes:
    raw = path.read_bytes()
    offset = 12
    while offset + 8 <= len(raw):
        chunk_id = raw[offset : offset + 4]
        chunk_size = struct.unpack("<I", raw[offset + 4 : offset + 8])[0]
        payload_start = offset + 8
        if chunk_id == b"data":
            return raw[payload_start : payload_start + chunk_size]
        offset = payload_start + chunk_size + (chunk_size % 2)
    raise AssertionError(f"no data chunk in {path}")


def _append_metadata_chunk(original: bytes, payload: bytes) -> bytes:
    chunk = b"LIST" + struct.pack("<I", len(payload)) + payload
    if len(payload) % 2:
        chunk += b"\x00"
    retagged = bytearray(original)
    struct.pack_into("<I", retagged, 4, len(original) - 8 + len(chunk))
    return bytes(retagged) + chunk


def _require_libmp3lame() -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip(
            "ffmpeg absent on PATH: libmp3lame transcode pair unavailable "
            "(counted skip, never a silent pass)"
        )
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False
    )
    if "libmp3lame" not in proc.stdout:
        pytest.skip(
            "ffmpeg libmp3lame encoder absent: transcode pair unavailable "
            "(counted skip, never a silent pass)"
        )
    return Path(ffmpeg)


def _run_ffmpeg(argv: list[str]) -> None:
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"ffmpeg failed rc={proc.returncode}: {proc.stderr.strip()[:300]}"


# --- inventory + determinism -------------------------------------------------


def test_suite_inventory_and_determinism() -> None:
    half_bars = sum(2 * len(_expanded_chords(spec)) for spec in CHORD_SEQUENCES)
    inventory = {
        "silence_refusals": 1,
        "too_short_refusals": len(SHORT_SECONDS),
        "click_tempo_tracks": len(CLICK_BPMS),
        "chord_sequences": len(CHORD_SEQUENCES),
        "chord_half_bar_roots": half_bars,
        "transcode_pairs": 1,
        "retag_pairs": 1,
        "long_tracks": 1,
        "p02_generator_specs": 10,
    }
    assert inventory == {
        "silence_refusals": 1,
        "too_short_refusals": 2,
        "click_tempo_tracks": 3,
        "chord_sequences": 2,
        "chord_half_bar_roots": 18,
        "transcode_pairs": 1,
        "retag_pairs": 1,
        "long_tracks": 1,
        "p02_generator_specs": 10,
    }
    # Durations are exact multiples of the spec constants.
    assert len(song_pcm()) / SR == pytest.approx(SONG_SECONDS, abs=0.05)
    assert len(click_track_pcm(126.0)) / SR == pytest.approx(CLICK_SECONDS, abs=0.05)
    # Re-rendering any generator is byte-identical (deterministic seeds).
    for render in (
        lambda: click_track_pcm(126.0),
        lambda: chord_sequence_pcm(CHORD_SEQUENCES[0]),
        song_pcm,
    ):
        first = render()
        second = render()
        np.testing.assert_array_equal(first, second)
        assert (
            hashlib.sha256(first.tobytes()).hexdigest()
            == hashlib.sha256(second.tobytes()).hexdigest()
        )


def test_p02_generator_path_pinned() -> None:
    """tools/spikes/gen_fixtures.py (issue #54 path) stays put, specs intact."""
    path = Path(__file__).resolve().parent.parent / "tools" / "spikes" / "gen_fixtures.py"
    assert path.is_file()
    loaded = importlib.util.spec_from_file_location("musso_v1_gen_fixtures", path)
    assert loaded is not None and loaded.loader is not None
    module = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(module)
    namespace = vars(module)
    specs = cast(list[object], namespace["SPECS"])
    assert len(specs) == 10
    assert [cast(int, vars(spec)["seed"]) for spec in specs] == list(range(1101, 1111))
    assert [cast(str, vars(spec)["fid"]) for spec in specs] == [
        f"f{index:02d}" for index in range(1, 11)
    ]
    bench_dir = cast(Callable[[], Path], namespace["bench_dir"])
    assert bench_dir().name == "bench-fixtures"


# --- decode refusals ---------------------------------------------------------


def test_silence_refused(tmp_path: Path) -> None:
    src = write_pcm_wav(tmp_path / "silence.wav", np.zeros(8 * SR, dtype=np.float32), SR)
    with wave.open(str(src), "rb") as wav:
        assert wav.getnframes() == 8 * SR
    with pytest.raises(DecodeSilenceError, match="near-silence"):
        decode_once(src)


@pytest.mark.parametrize("seconds", SHORT_SECONDS)
def test_too_short_refused(tmp_path: Path, seconds: float) -> None:
    src = write_tone_wav(tmp_path / "short.wav", seconds=seconds, sample_rate=SR)
    with pytest.raises(DecodeTooShortError, match="too short"):
        decode_once(src)


# --- click-track tempo -------------------------------------------------------


@pytest.mark.parametrize("bpm", CLICK_BPMS)
def test_click_track_tempo(bpm: float) -> None:
    estimate = estimate_tempo(analyze_coarse(click_track_pcm(bpm)))
    assert estimate.tempo_bpm == pytest.approx(bpm, rel=0.02)
    bar_s = 4.0 * 60.0 / bpm
    assert abs(phase_error(estimate.bar_phase_s, CLICK_PHASE_S, bpm)) <= 0.10 * bar_s
    assert estimate.tempo_confidence >= 0.30
    assert not estimate.low_confidence


# --- chord-sequence key/roots ------------------------------------------------


@pytest.mark.parametrize("spec", CHORD_SEQUENCES, ids=[s.name for s in CHORD_SEQUENCES])
def test_chord_sequence_key_and_roots(spec: ChordSequenceSpec) -> None:
    tonic = estimate_tonic(analyze_coarse(chord_sequence_pcm(spec)))
    assert (tonic.tonic_pc, tonic.mode) == (spec.tonic_pc, spec.mode)
    assert tonic.margin > 0.0

    expected_roots = tuple(
        chord.root_midi % 12 for chord in _expanded_chords(spec) for _ in range(2)
    )
    measured = _measured_half_bar_roots(spec)
    assert measured == expected_roots
    assert bass_hint_agreement_from_hints(measured) == pytest.approx(1.0)


# --- transcode pair ----------------------------------------------------------


def test_transcode_pair(tmp_path: Path) -> None:
    ffmpeg = _require_libmp3lame()

    src = write_pcm_wav(tmp_path / "song.wav", song_pcm(), SR)
    pre = decode_once(src)
    pre_tonic, pre_grid, pre_candidates = _summary(pre.pcm)
    pre_chosen = chosen_segment(pre_candidates)
    assert pre_chosen is not None

    mp3_path = tmp_path / "song.mp3"
    _run_ffmpeg(
        [
            str(ffmpeg),
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-codec:a",
            "libmp3lame",
            "-q:a",
            "2",
            str(mp3_path),
        ]
    )
    roundtrip = tmp_path / "song-roundtrip.wav"
    _run_ffmpeg(
        [
            str(ffmpeg),
            "-y",
            "-v",
            "error",
            "-i",
            str(mp3_path),
            "-ac",
            "1",
            "-ar",
            str(SR),
            str(roundtrip),
        ]
    )
    post = decode_once(roundtrip)
    assert post.pcm_hash != pre.pcm_hash
    # Seed derives from pcm_hash (module docstring): it may differ here.

    post_tonic, post_grid, post_candidates = _summary(post.pcm)
    post_chosen = chosen_segment(post_candidates)
    assert post_chosen is not None
    assert (post_tonic.tonic_pc, post_tonic.mode) == (pre_tonic.tonic_pc, pre_tonic.mode)
    assert _grid_cell(post_grid) == _grid_cell(pre_grid)
    assert iou(pre_chosen.start_s, pre_chosen.end_s, post_chosen.start_s, post_chosen.end_s) >= 0.5


# --- retag pair --------------------------------------------------------------


def test_retag_pair_same_hash_seed_and_cache_hit(
    tmp_path: Path, cache_dir: Path, monkeypatch: MonkeyPatch
) -> None:
    src = write_pcm_wav(tmp_path / "seq.wav", chord_sequence_pcm(CHORD_SEQUENCES[0]), SR)
    original_bytes = src.read_bytes()
    original_pcm = _wav_pcm_bytes(src)

    retagged = tmp_path / "seq-retagged.wav"
    retagged.write_bytes(_append_metadata_chunk(original_bytes, b"INAMmusso-v1-fixture-suite"))
    assert _wav_pcm_bytes(retagged) == original_pcm
    assert retagged.read_bytes() != original_bytes

    first = decode_once(src)
    second = decode_once(retagged)
    assert second.pcm_hash == first.pcm_hash
    assert derive_seed(second.pcm_hash) == derive_seed(first.pcm_hash)
    np.testing.assert_array_equal(second.pcm, first.pcm)

    # Both paths index the same PCM identity in the decode cache.
    index = json.loads((cache_dir / "decode-index.json").read_text(encoding="utf-8"))
    entries = cast(list[dict[str, object]], index["entries"])
    assert len(entries) == 2
    assert {entry["pcm_hash"] for entry in entries} == {first.pcm_hash}
    assert (cache_dir / "by-pcm-hash" / f"{first.pcm_hash}.f32le").is_file()

    # Cache hit: with no ffmpeg/ffprobe on PATH the retagged path still
    # decodes from the index + PCM cache entry.
    empty_bin = tmp_path / "no-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    cached = decode_once(retagged)
    assert cached.pcm_hash == first.pcm_hash
    np.testing.assert_array_equal(cached.pcm, first.pcm)


# --- 32 s+ candidate sanity --------------------------------------------------


def test_long_track_candidate_sanity() -> None:
    pcm = song_pcm()
    duration_s = len(pcm) / SR
    assert duration_s == pytest.approx(SONG_SECONDS, abs=0.05)
    assert duration_s >= 32.0

    candidates = segment_candidates(analyze_coarse(pcm))
    assert candidates
    assert len(candidates) <= 3
    scores = [candidate.score for candidate in candidates]
    assert scores == sorted(scores, reverse=True)
    for candidate in candidates:
        assert candidate.score > 0.0
        assert 0.0 <= candidate.start_s < candidate.end_s <= duration_s + 1e-6
        assert 8.0 - 1e-6 <= candidate.duration_s <= 32.0 + 1e-6

    chosen = chosen_segment(candidates)
    assert chosen is not None
    assert chosen in candidates
    assert chosen.score == max(candidate.score for candidate in candidates)

    sidecar = Sidecar(pcm_hash="b" * 64, duration_s=duration_s)
    stored = store_segment_candidates(sidecar, candidates)
    assert stored == chosen
    assert "chosen_segment" in sidecar.chosen
    record = cast(dict[str, object], sidecar.chosen["chosen_segment"])
    assert record["start_s"] == pytest.approx(chosen.start_s)
    assert record["end_s"] == pytest.approx(chosen.end_s)
