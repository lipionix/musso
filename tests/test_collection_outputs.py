"""C4 (#50): collection outputs + manifest (library level).

Acceptance (issue #50): fresh dir run creates the structure; rerun
without -f refuses before any write (existing targets listed, files
untouched); with -f succeeds; manifest parses and matches the actual
files. Synthetic seconds-scale schedules only (the #48 fixture shape:
4 s loops, segment == loop). The CLI exit-code mapping is C5 (#51).
"""

import hashlib
import json
import shutil
import subprocess
import wave
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from musso import __version__
from musso.analysis import RecallResult
from musso.constants import SAMPLE_RATE
from musso.outputs import (
    FLAC_TRIGGER_BYTES,
    CollectionOutputs,
    ExcludedTrack,
    OutputExistsError,
    OutputsError,
    collection_output_targets,
    sanitize_collection_name,
    write_collection_outputs,
)
from musso.plan import CollectionPlan, PlannedTrack
from musso.schedule import Gains, Key, Segment, SegmentSchedule, Slot, Tempo
from musso.synth import finalize, level_collection
from musso.synth.render import LevelledCollection
from musso.transcription import NoteEvent

SR = SAMPLE_RATE
C_MAJ = Key(0, "major")
F_MAJ = Key(5, "major")
G_MAJ = Key(7, "major")

MELODY: tuple[NoteEvent, ...] = (
    NoteEvent(0.0, 0.4, 72, 1.0),
    NoteEvent(0.5, 0.4, 74, 1.0),
    NoteEvent(1.0, 0.4, 76, 1.0),
    NoteEvent(1.5, 0.4, 79, 1.0),
    NoteEvent(3.5, 0.5, 79, 1.0),
)
BASSLINE: tuple[NoteEvent, ...] = (
    NoteEvent(0.5, 1.0, 48, 1.0),
    NoteEvent(2.5, 0.5, 43, 1.0),
)
LOOP_SAMPLES = 4 * SR


def _hash(tag: str) -> str:
    return hashlib.sha256(f"collection-outputs-{tag}".encode()).hexdigest()


def _schedule(
    key: Key,
    *,
    tag: str,
    roots: tuple[int, int] = (0, 7),
    melody_source: str = "transcribed",
    harmony_source: str = "fitted",
) -> SegmentSchedule:
    return SegmentSchedule(
        pcm_hash=_hash(tag),
        segment=Segment(0.0, 4.0, False, 0),
        key=key,
        tempo=Tempo(2, 0.0, tempo_bpm=120.0),
        slots=(Slot(0, 1, roots[0], "major"), Slot(1, 1, roots[1], "major")),
        density_target=0.5,
        register_centre=69.0,
        melody=MELODY,
        bassline=BASSLINE,
        gains=Gains(pad=1.0, lead=0.4, bass=0.6, hiss=0.8),
        melody_source=melody_source,
        harmony_source=harmony_source,
    )


def _planned(
    input_index: int,
    schedule: SegmentSchedule,
    *,
    path: str | None,
    fits: bool = True,
    reason: str | None = None,
    source_key: Key | None = None,
    shift_st: int = 0,
) -> PlannedTrack:
    return PlannedTrack(
        input_index=input_index,
        path=Path(path) if path is not None else None,
        schedule=schedule,
        source_key=source_key if source_key is not None else schedule.key,
        target_key=schedule.key,
        shift_st=shift_st,
        fits=fits,
        reason=reason,
    )


def _main_plan() -> CollectionPlan:
    """alpha (L2 fitted) + beta (L1 outlier) + gamma (L2 fitted, shifted)."""
    alpha = _schedule(C_MAJ, tag="alpha")
    beta = _schedule(
        F_MAJ, tag="beta", roots=(4, 4), melody_source="chord-tone", harmony_source="fitted"
    )
    gamma = _schedule(
        G_MAJ, tag="gamma", roots=(7, 5), melody_source="contour", harmony_source="detected"
    )
    return CollectionPlan(
        (
            _planned(0, alpha, path="alpha.wav"),
            _planned(
                1,
                beta,
                path="beta.wav",
                fits=False,
                reason="root-histogram L1 distance 1.200 > 0.8; standalone only",
            ),
            # C -> G walk shift is -5 st circular ((7-0+6)%12)-6.
            _planned(2, gamma, path="gamma.wav", source_key=C_MAJ, shift_st=-5),
        )
    )


@pytest.fixture(scope="module")
def levelled() -> LevelledCollection:
    return level_collection(_main_plan())


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        frames = wav.getnframes()
        sr = wav.getframerate()
        raw = wav.readframes(frames)
    return np.frombuffer(raw, dtype=np.int16).copy(), sr


def _manifest(result: CollectionOutputs) -> dict[str, object]:
    data = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert data == result.manifest
    return cast(dict[str, object], data)


def _tracks(manifest: dict[str, object]) -> list[dict[str, object]]:
    raw = manifest["tracks"]
    assert isinstance(raw, list)
    return [cast(dict[str, object], t) for t in cast(list[object], raw)]


def _sub(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return cast(dict[str, object], value)


def _subs(value: object) -> list[dict[str, object]]:
    assert isinstance(value, list)
    return [cast(dict[str, object], v) for v in cast(list[object], value)]


def test_fresh_write_structure_lengths_and_manifest(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    out_dir = tmp_path / "alpha-set.musso"
    result = write_collection_outputs(levelled, out_dir)
    assert result.collection_name == "alpha-set"
    assert result.output_dir == out_dir
    assert result.master_path == out_dir / "master.wav"
    assert result.flac_path is None
    assert [p.name for p in result.loop_paths] == [
        "alpha.musso.wav",
        "beta.musso-L1.wav",
        "gamma.musso.wav",
    ]
    assert sorted(p.name for p in out_dir.iterdir()) == ["loops", "manifest.json", "master.wav"]
    assert not list(out_dir.rglob("*.tmp"))

    # Exact lengths: loops verbatim int16, master finalized once at write.
    for loop, path in zip(levelled.loops, result.loop_paths, strict=True):
        pcm, sr = _read_wav(path)
        assert sr == SR and pcm.size == LOOP_SAMPLES
        np.testing.assert_array_equal(pcm, loop.pcm)
    master_pcm, sr = _read_wav(out_dir / "master.wav")
    assert sr == SR and master_pcm.size == 2 * LOOP_SAMPLES  # outlier excluded
    assert levelled.master is not None
    np.testing.assert_array_equal(master_pcm, finalize(levelled.master.pcm))

    manifest = _manifest(result)
    assert manifest["kind"] == "collection"
    assert manifest["version"] == 0
    assert manifest["manifest_version"] == 0
    assert manifest["created_by"] == {"name": "musso", "version": __version__}
    assert manifest["collection"] == "alpha-set"
    assert manifest["sample_rate"] == SR
    # Deterministic content: no machine absolutes, no timestamps.
    text = result.manifest_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    assert "created_at" not in text and "timestamp" not in text

    tracks = _tracks(manifest)
    assert len(tracks) == 3
    paths = [t["path"] for t in tracks]
    assert paths == ["alpha.wav", "beta.wav", "gamma.wav"]
    assert [t["input_index"] for t in tracks] == [0, 1, 2]
    assert [t["pcm_hash"] for t in tracks] == [_hash("alpha"), _hash("beta"), _hash("gamma")]
    assert [t["stem"] for t in tracks] == ["alpha", "beta", "gamma"]
    assert [t["status"] for t in tracks] == ["ok", "ok", "ok"]
    assert [t["fits"] for t in tracks] == [True, False, True]
    assert tracks[1]["reason"] is not None and "standalone only" in str(tracks[1]["reason"])
    assert [t["segment"] for t in tracks] == [
        {"start_s": 0.0, "end_s": 4.0, "edge": False, "rank": 0}
    ] * 3
    assert [_sub(t["grid"])["rung"] for t in tracks] == ["L2", "L1", "L2"]
    assert [_sub(t["grid"])["effective_rung"] for t in tracks] == ["L2", "L1", "L2"]
    assert [_sub(t["grid"])["filename_suffix"] for t in tracks] == ["", "-L1", ""]
    assert _sub(tracks[0]["grid"])["melody_source"] == "transcribed"
    assert _sub(tracks[1]["grid"])["melody_source"] == "chord-tone"
    assert tracks[2]["source_key"] == {"tonic_pc": 0, "mode": "major"}
    assert tracks[2]["target_key"] == {"tonic_pc": 7, "mode": "major"}
    assert tracks[2]["shift_st"] == -5
    assert [t["transpose_st"] for t in tracks] == [0, 0, 0]
    assert [t["unit_bars"] for t in tracks] == [2, 2, 2]
    assert [t["tempo_bpm"] for t in tracks] == [120.0, 120.0, 120.0]
    for track_entry, loop in zip(tracks, levelled.loops, strict=True):
        assert track_entry["trim_db"] == pytest.approx(loop.trim_db)
        assert track_entry["common_db"] == pytest.approx(loop.common_db)
        assert track_entry["gain_db"] == pytest.approx(loop.trim_db + loop.common_db)
        assert track_entry["length_samples"] == LOOP_SAMPLES
        assert _sub(track_entry["loudness"])["post_crush_lufs"] == pytest.approx(
            loop.post_crush_lufs
        )
        assert _sub(track_entry["seam"])["passed"] == loop.seam.passed
        # Manifest matches the actual files on disk.
        actual = out_dir / str(track_entry["output_filename"])
        assert actual == result.loop_paths[cast(int, track_entry["input_index"])]
        pcm, _sr = _read_wav(actual)
        assert pcm.size == track_entry["length_samples"]

    master = _sub(manifest["master"])
    assert master["filename"] == "master.wav"
    assert master["flac_triggered"] is False
    assert master["flac_filename"] is None
    assert master["flac_threshold_bytes"] == FLAC_TRIGGER_BYTES
    assert master["wav_bytes"] == (out_dir / "master.wav").stat().st_size
    assert master["length_samples"] == 2 * LOOP_SAMPLES
    assert master["track_input_indices"] == [0, 2]
    assert [e["input_index"] for e in _subs(master["timeline"])] == [0, 2]
    assert [e["length_samples"] for e in _subs(master["timeline"])] == [LOOP_SAMPLES] * 2
    assert _sub(master["wrap_seam"])["passed"] is True
    assert _sub(master["loudness"])["integrated_lufs"] is not None
    assert levelled.report is not None
    assert _sub(master["levelling"])["passed"] == levelled.report.passed


def test_rerun_without_overwrite_refuses_and_preserves(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    out_dir = tmp_path / "alpha-set.musso"
    result = write_collection_outputs(levelled, out_dir)
    before = {
        p: p.read_bytes()
        for p in [
            result.manifest_path,
            *(result.master_path and [result.master_path] or []),
            *result.loop_paths,
        ]
    }
    with pytest.raises(OutputExistsError) as excinfo:
        write_collection_outputs(levelled, out_dir)
    listed = set(excinfo.value.targets)
    assert listed == {result.manifest_path, result.master_path, *result.loop_paths}
    for path, data in before.items():
        assert path.read_bytes() == data
    assert not list(out_dir.rglob("*.tmp"))


def test_overwrite_rerun_is_byte_deterministic(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    dir_a = tmp_path / "a" / "alpha-set.musso"
    dir_b = tmp_path / "b" / "alpha-set.musso"
    first = write_collection_outputs(levelled, dir_a)
    assert first.master_path is not None
    snapshot = {
        p.relative_to(dir_a): p.read_bytes()
        for p in [first.manifest_path, first.master_path, *first.loop_paths]
    }
    second = write_collection_outputs(levelled, dir_a, overwrite=True)
    assert second.manifest_path.read_bytes() == snapshot[Path("manifest.json")]
    other = write_collection_outputs(levelled, dir_b)
    # Same manifest bytes in a different parent dir: no absolutes/timestamps.
    assert other.manifest_path.read_bytes() == snapshot[Path("manifest.json")]
    for rel, data in snapshot.items():
        if rel.name == "manifest.json":
            continue
        assert (dir_a / rel).read_bytes() == data == (dir_b / rel).read_bytes()


def test_preflight_only_manifest_blocks_before_any_write(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    out_dir = tmp_path / "alpha-set.musso"
    out_dir.mkdir(parents=True)
    (out_dir / "manifest.json").write_text("{}\n", encoding="utf-8")
    targets = collection_output_targets(levelled.plan, out_dir)
    assert out_dir / "manifest.json" in targets
    assert out_dir / "master.wav" in targets
    assert out_dir / "master.flac" not in targets
    with pytest.raises(OutputExistsError) as excinfo:
        write_collection_outputs(levelled, out_dir)
    assert excinfo.value.targets == (out_dir / "manifest.json",)
    assert not (out_dir / "master.wav").exists()
    assert not (out_dir / "loops").exists()


def test_no_master_when_not_ready_still_writes_loops(tmp_path: Path) -> None:
    alpha = _schedule(C_MAJ, tag="solo-a")
    beta = _schedule(F_MAJ, tag="solo-b", roots=(4, 4))
    plan = CollectionPlan(
        (
            _planned(0, alpha, path="one.wav"),
            _planned(1, beta, path="two.wav", fits=False, reason="standalone only"),
        )
    )
    collection = level_collection(plan)
    assert collection.master is None and collection.report is None
    result = write_collection_outputs(collection, tmp_path / "pair.musso")
    assert result.master_path is None and result.flac_path is None
    assert not (tmp_path / "pair.musso" / "master.wav").exists()
    assert len(result.loop_paths) == 2
    for path in result.loop_paths:
        pcm, _sr = _read_wav(path)
        assert pcm.size == LOOP_SAMPLES
    manifest = _manifest(result)
    assert manifest["master"] is None
    assert [t["status"] for t in _tracks(manifest)] == ["ok", "ok"]


def test_recall_downgrade_controls_suffix_and_payload(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    recall = RecallResult(
        f1=0.4,
        passed=False,
        original_rung="L2",
        effective_rung="L1",
        expected_notes=5,
        rendered_notes=4,
    )
    result = write_collection_outputs(levelled, tmp_path / "r.musso", recalls={0: recall})
    assert result.loop_paths[0].name == "alpha.musso-L1.wav"
    assert result.loop_paths[1].name == "beta.musso-L1.wav"
    manifest = _manifest(result)
    track0 = _tracks(manifest)[0]
    assert _sub(track0["grid"])["rung"] == "L2"
    assert _sub(track0["grid"])["effective_rung"] == "L1"
    assert _sub(track0["grid"])["filename_suffix"] == "-L1"
    assert track0["recall"] == recall.to_dict()
    assert _tracks(manifest)[1]["recall"] is None


def test_excluded_tracks_appended_with_reasons(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    result = write_collection_outputs(
        levelled,
        tmp_path / "x.musso",
        excluded=(
            ExcludedTrack(4, "failed", "analysis exploded", path=Path("epsilon.wav")),
            ExcludedTrack(3, "skipped", "corrupt or undecodable input", path=Path("delta.mp3")),
        ),
    )
    manifest = _manifest(result)
    tracks = _tracks(manifest)
    assert [t["input_index"] for t in tracks] == [0, 1, 2, 3, 4]
    assert tracks[3]["status"] == "skipped"
    assert tracks[3]["reason"] == "corrupt or undecodable input"
    assert tracks[3]["stem"] == "delta"
    assert tracks[3]["fits"] is False
    assert tracks[3]["output_filename"] is None
    assert tracks[4]["status"] == "failed"
    assert tracks[4]["stem"] == "epsilon"
    assert len(result.loop_paths) == 3


def test_flac_trigger_records_decision_and_is_lossless(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    out_dir = tmp_path / "alpha-set.musso"
    threshold = 44 + 2 * 2 * LOOP_SAMPLES  # exactly the master WAV size
    result = write_collection_outputs(levelled, out_dir, flac_threshold_bytes=threshold)
    assert result.flac_path == out_dir / "master.flac"
    assert result.flac_path is not None and result.flac_path.exists()
    manifest = _manifest(result)
    master = _sub(manifest["master"])
    assert master["flac_triggered"] is True
    assert master["flac_filename"] == "master.flac"
    assert master["wav_bytes"] == threshold

    def decode_s16(path: Path) -> bytes:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-f",
                "s16le",
                "-ac",
                "1",
                "-ar",
                str(SR),
                "-",
            ],
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode()
        return proc.stdout

    wav_pcm = decode_s16(out_dir / "master.wav")
    flac_pcm = decode_s16(out_dir / "master.flac")
    assert flac_pcm == wav_pcm
    assert len(wav_pcm) == 2 * 2 * LOOP_SAMPLES

    # Overwrite rerun below the trigger removes the stale FLAC as a group.
    again = write_collection_outputs(levelled, out_dir, overwrite=True)
    assert again.flac_path is None
    assert not (out_dir / "master.flac").exists()
    assert _sub(_manifest(again)["master"])["flac_triggered"] is False


def test_default_dir_and_sanitized_name(
    levelled: LevelledCollection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = write_collection_outputs(levelled)
    assert result.collection_name == "alpha-set"
    assert result.output_dir == tmp_path / "alpha-set.musso"
    assert (tmp_path / "alpha-set.musso" / "manifest.json").exists()

    assert sanitize_collection_name("My Set!") == "My-Set"
    with pytest.raises(OutputsError):
        sanitize_collection_name("...")
    named = write_collection_outputs(levelled, tmp_path / "whatever", collection_name="My Set!")
    assert named.collection_name == "My-Set"
    assert _manifest(named)["collection"] == "My-Set"


def test_same_stem_inputs_disambiguated(levelled: LevelledCollection, tmp_path: Path) -> None:
    # Rebuild the plan with colliding stems (same schedule objects/files).
    tracks = tuple(replace(track, path=Path("same.wav")) for track in levelled.plan.tracks)
    # Levelled loops/master stay valid: only the recorded paths change.
    collection = replace(levelled, plan=CollectionPlan(tracks))
    result = write_collection_outputs(collection, tmp_path / "s.musso")
    # Occurrence numbering on the repeated stem: same, same-2, same-3.
    assert [p.name for p in result.loop_paths] == [
        "same.musso.wav",
        "same-2.musso-L1.wav",
        "same-3.musso.wav",
    ]
    assert all(p.exists() for p in result.loop_paths)
