"""C4 (#50): collection outputs + manifest (library level).

Acceptance (issue #50), library form (CLI dispatch is C5/#51):
fresh write creates ``<collection>.musso/{master.wav,
loops/<stem>.musso[-rung].wav, manifest.json}``; a rerun without
force refuses before any file is written, listing the conflicting
targets; with force it overwrites the group; the manifest parses
and matches the actual files. Outliers (fits=False) get a loop but
no master slice; the master float is finalized once at write.

Synthetic seconds-scale schedules only, mirroring the #48 fixtures
(4 s loops: 2 bars at 120 bpm, segment == loop span).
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
    MANIFEST_VERSION,
    OutputExistsError,
    OutputsError,
    UnrenderedTrack,
    collection_dir_name,
    derive_collection_name,
    output_targets,
    preflight_outputs,
    sanitize_collection_name,
    write_collection_outputs,
)
from musso.plan import CollectionPlan, PlannedTrack
from musso.schedule import Gains, Key, Segment, SegmentSchedule, Slot, Tempo
from musso.synth import (
    LevelledCollection,
    RenderedCollection,
    SeamMetrics,
    finalize,
    level_collection,
    render_collection,
)
from musso.transcription import NoteEvent

SR = SAMPLE_RATE

C_MAJ = Key(0, "major")
G_MAJ = Key(7, "major")
F_MAJ = Key(5, "major")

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


def _hash(tag: str) -> str:
    return hashlib.sha256(f"collection-outputs-{tag}".encode()).hexdigest()


def _schedule(
    key: Key,
    *,
    tag: str,
    roots: tuple[int, int] = (0, 7),
    melody_source: str = "transcribed",
    harmony_source: str = "fitted",
    repeats: int = 1,
) -> SegmentSchedule:
    unit_bars, bars = 2, 2 * repeats
    melody = tuple(
        NoteEvent(n.start + 4.0 * unit, n.duration, n.midi, n.confidence)
        for unit in range(repeats)
        for n in MELODY
        if n.start + 4.0 * unit < 4.0 * repeats
    )
    return SegmentSchedule(
        pcm_hash=_hash(tag),
        segment=Segment(0.0, 4.0 * repeats, False, 0),
        key=key,
        tempo=Tempo(unit_bars, 0.0, tempo_bpm=120.0),
        slots=tuple(Slot(i, 1, roots[i % 2], "major") for i in range(bars)),
        density_target=0.5,
        register_centre=69.0,
        melody=melody,
        bassline=BASSLINE,
        gains=Gains(pad=1.0, lead=0.4, bass=0.6, hiss=0.8),
        melody_source=melody_source,
        harmony_source=harmony_source,
        loop_repeats=repeats,
        sr=SR,
    )


def _planned(
    input_index: int,
    schedule: SegmentSchedule,
    *,
    path: Path | None,
    fits: bool = True,
    reason: str | None = None,
) -> PlannedTrack:
    return PlannedTrack(
        input_index=input_index,
        path=path,
        schedule=schedule,
        source_key=schedule.key,
        target_key=schedule.key,
        shift_st=0,
        fits=fits,
        reason=reason,
    )


def _three_track_plan(*, outlier_repeats: int = 1) -> CollectionPlan:
    alpha = _schedule(C_MAJ, tag="alpha")
    beta = _schedule(
        G_MAJ, tag="beta", roots=(7, 5), melody_source="chord-tone", harmony_source="fitted"
    )
    outlier = _schedule(F_MAJ, tag="outlier", roots=(4, 4), repeats=outlier_repeats)
    return CollectionPlan(
        (
            _planned(0, alpha, path=Path("alpha.wav")),
            _planned(1, beta, path=Path("beta.flac")),
            _planned(
                2,
                outlier,
                path=Path("gamma.wav"),
                fits=False,
                reason="root-histogram L1 distance 1.200 > 0.8 vs previous fitted track; "
                "standalone only",
            ),
        )
    )


def _read_wav(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        sr = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    return sr, np.frombuffer(frames, dtype="<i2").copy()


def _manifest_dict(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


def _tracks(manifest: dict[str, object]) -> list[dict[str, object]]:
    tracks = manifest["tracks"]
    assert isinstance(tracks, list)
    return [cast(dict[str, object], track) for track in cast(list[object], tracks)]


def _sub(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return cast(dict[str, object], value)


def _no_tmps(root: Path) -> None:
    assert list(root.rglob("*.tmp")) == []


def test_fresh_write_structure_lengths_and_manifest(tmp_path: Path) -> None:
    plan = _three_track_plan()
    collection: LevelledCollection = level_collection(plan)
    assert collection.master is not None
    out = tmp_path / "alpha-set.musso"

    result = write_collection_outputs(collection, out)

    # Structure + exact lengths (outlier loop present, master excludes it).
    fitted_samples = sum(t.schedule.loop_length_samples for t in plan.tracks if t.fits)
    sr, master_pcm = _read_wav(out / "master.wav")
    assert sr == SR
    assert master_pcm.size == fitted_samples == collection.master.pcm.size
    np.testing.assert_array_equal(master_pcm, finalize(collection.master.pcm))
    expected_loops = ["alpha.musso.wav", "beta.musso-L1.wav", "gamma.musso.wav"]
    for track, loop, name in zip(plan.tracks, collection.loops, expected_loops, strict=True):
        loop_sr, loop_pcm = _read_wav(out / "loops" / name)
        assert loop_sr == SR
        assert loop_pcm.size == track.schedule.loop_length_samples
        np.testing.assert_array_equal(loop_pcm, loop.pcm)
    assert not (out / "master.flac").exists()
    _no_tmps(tmp_path)

    manifest = _manifest_dict(out / "manifest.json")
    assert manifest == result.manifest
    assert manifest["kind"] == "collection"
    assert manifest["manifest_version"] == MANIFEST_VERSION
    assert _sub(manifest["created_by"]) == {"name": "musso", "version": __version__}
    assert manifest["collection"] == "alpha-set"

    tracks = _tracks(manifest)
    assert [t["input_index"] for t in tracks] == [0, 1, 2]
    assert [t["status"] for t in tracks] == ["ok", "ok", "ok"]
    assert [t["fits"] for t in tracks] == [True, True, False]
    assert [t["in_master"] for t in tracks] == [True, True, False]
    assert [t["stem"] for t in tracks] == ["alpha", "beta", "gamma"]
    assert [t["source"] for t in tracks] == ["alpha.wav", "beta.flac", "gamma.wav"]
    assert [t["output"] for t in tracks] == [f"loops/{name}" for name in expected_loops]
    for track_entry, planned in zip(tracks, plan.tracks, strict=True):
        assert track_entry["pcm_hash"] == planned.schedule.pcm_hash
        assert track_entry["gain_db"] == cast(float, track_entry["trim_db"]) + cast(
            float, track_entry["common_db"]
        )
        segment = _sub(track_entry["segment"])
        assert segment["start_s"] == planned.schedule.segment.start_s
        assert segment["end_s"] == planned.schedule.segment.end_s
        assert segment["edge"] == planned.schedule.segment.edge
        key = _sub(track_entry["key"])
        assert _sub(key["target"])["tonic_pc"] == planned.target_key.tonic_pc
        assert _sub(key["source"])["mode"] == planned.source_key.mode
        assert track_entry["transpose_st"] == planned.schedule.transpose_st
        assert track_entry["unit_bars"] == planned.schedule.tempo.unit_bars
        assert track_entry["tempo_bpm"] == planned.schedule.tempo.tempo_bpm
        loudness = _sub(track_entry["loudness"])
        assert "loop_post_crush_lufs" in loudness
        assert "passed" in _sub(track_entry["seam"])
    assert tracks[0]["reason"] is None
    assert "standalone only" in cast(str, tracks[2]["reason"])
    grid0, grid1 = _sub(tracks[0]["grid"]), _sub(tracks[1]["grid"])
    assert (grid0["rung"], grid0["effective_rung"], grid0["filename_suffix"]) == ("L2", "L2", "")
    assert (grid1["rung"], grid1["effective_rung"], grid1["filename_suffix"]) == ("L1", "L1", "-L1")
    # Levelling accounting rode along for the fitted tracks.
    assert "master_integrated_after_lufs" in _sub(tracks[0]["loudness"])
    assert "master_integrated_after_lufs" not in _sub(tracks[2]["loudness"])

    master = _sub(manifest["master"])
    assert master["file"] == "master.wav"
    assert master["samples"] == fitted_samples
    assert master["timeline_input_indices"] == [0, 1]
    assert master["flac"] == {
        "file": None,
        "triggered": False,
        "threshold_bytes": FLAC_TRIGGER_BYTES,
    }
    assert FLAC_TRIGGER_BYTES == 100_000_000


def test_no_clobber_refuses_before_write_then_force_overwrites(tmp_path: Path) -> None:
    out = tmp_path / "alpha-set.musso"
    write_collection_outputs(level_collection(_three_track_plan()), out)
    before = {
        p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()
    }

    collection2 = level_collection(_three_track_plan())
    with pytest.raises(OutputExistsError) as excinfo:
        write_collection_outputs(collection2, out)
    listed = {Path(line) for line in str(excinfo.value).splitlines()[1:]}
    assert listed == {
        out / parts
        for parts in (
            "loops/alpha.musso.wav",
            "loops/beta.musso-L1.wav",
            "loops/gamma.musso.wav",
            "master.wav",
            "manifest.json",
        )
    }
    assert excinfo.value.targets == tuple(
        Path(line) for line in str(excinfo.value).splitlines()[1:]
    )
    after = {
        p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()
    }
    assert after == before  # nothing written, nothing replaced
    _no_tmps(tmp_path)

    # Force with a longer outlier loop: the group is replaced wholesale.
    bigger = level_collection(_three_track_plan(outlier_repeats=2))
    result = write_collection_outputs(bigger, out, force=True)
    assert result.master_path is not None and result.master_path.is_file()
    _, outlier_pcm = _read_wav(out / "loops" / "gamma.musso.wav")
    assert outlier_pcm.size == 8 * SR
    manifest = _manifest_dict(out / "manifest.json")
    assert _tracks(manifest)[2]["loop_samples"] == 8 * SR
    _no_tmps(tmp_path)


def test_master_not_ready_writes_loops_only(tmp_path: Path) -> None:
    plan = CollectionPlan(
        (
            _planned(0, _schedule(C_MAJ, tag="solo"), path=Path("solo.wav")),
            _planned(
                1,
                _schedule(F_MAJ, tag="odd", roots=(4, 4)),
                path=Path("odd.wav"),
                fits=False,
                reason="standalone only",
            ),
        )
    )
    assert not plan.master_ready
    out = tmp_path / "solo-set.musso"
    result = write_collection_outputs(level_collection(plan), out)
    assert result.master_path is None
    assert not (out / "master.wav").exists()
    assert (out / "loops" / "solo.musso.wav").is_file()
    assert (out / "loops" / "odd.musso.wav").is_file()
    assert _manifest_dict(out / "manifest.json")["master"] is None


def test_recall_downgrade_renames_loop_and_records_payload(tmp_path: Path) -> None:
    plan = _three_track_plan()
    collection = level_collection(plan)
    recall = RecallResult(
        f1=0.2,
        passed=False,
        original_rung="L2",
        effective_rung="L1",
        expected_notes=4,
        rendered_notes=4,
    )
    out = tmp_path / "alpha-set.musso"
    write_collection_outputs(collection, out, recalls={0: recall})
    assert (out / "loops" / "alpha.musso-L1.wav").is_file()
    assert not (out / "loops" / "alpha.musso.wav").exists()
    track0 = _tracks(_manifest_dict(out / "manifest.json"))[0]
    assert track0["recall"] == recall.to_dict()
    grid = _sub(track0["grid"])
    assert grid["rung"] == "L2"
    assert grid["effective_rung"] == "L1"
    assert grid["filename_suffix"] == "-L1"
    assert track0["output"] == "loops/alpha.musso-L1.wav"

    mismatched = RecallResult(
        f1=1.0,
        passed=True,
        original_rung="L0",
        effective_rung="L0",
        expected_notes=0,
        rendered_notes=0,
    )
    out2 = tmp_path / "other.musso"
    with pytest.raises(OutputsError, match="original_rung"):
        write_collection_outputs(collection, out2, recalls={0: mismatched})
    assert not out2.exists()


def test_unrendered_tracks_recorded_without_files(tmp_path: Path) -> None:
    out = tmp_path / "alpha-set.musso"
    unrendered = (
        UnrenderedTrack(
            input_index=4,
            status="failed",
            reason="analysis blew up",
            path=Path("delta.wav"),
        ),
        UnrenderedTrack(
            input_index=3,
            status="skipped",
            reason="input is 4.2 s (< 6 s minimum)",
            path=Path("epsilon.wav"),
            pcm_hash=_hash("epsilon"),
        ),
    )
    write_collection_outputs(level_collection(_three_track_plan()), out, unrendered=unrendered)
    tracks = _tracks(_manifest_dict(out / "manifest.json"))
    assert [t["input_index"] for t in tracks] == [0, 1, 2, 3, 4]  # unrendered sorted by index
    skipped, failed = tracks[3], tracks[4]
    assert skipped["status"] == "skipped" and skipped["output"] is None
    assert skipped["pcm_hash"] == _hash("epsilon")
    assert failed["status"] == "failed" and failed["reason"] == "analysis blew up"
    assert not list((out / "loops").glob("*epsilon*"))
    assert not list((out / "loops").glob("*delta*"))

    with pytest.raises(OutputsError, match="status"):
        UnrenderedTrack(input_index=9, status="lost", reason="nope")
    with pytest.raises(OutputsError, match="reason"):
        UnrenderedTrack(input_index=9, status="skipped", reason="")
    with pytest.raises(OutputsError, match="duplicates a planned"):
        write_collection_outputs(
            level_collection(_three_track_plan()),
            tmp_path / "dup.musso",
            unrendered=(UnrenderedTrack(input_index=1, status="skipped", reason="x"),),
        )


def test_flac_trigger_and_lossless_decode_compare(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg absent")
    out = tmp_path / "alpha-set.musso"
    result = write_collection_outputs(
        level_collection(_three_track_plan()), out, flac_threshold_bytes=10
    )
    assert result.master_flac_path == out / "master.flac"
    master = _sub(_manifest_dict(out / "manifest.json")["master"])
    assert master["flac"] == {"file": "master.flac", "triggered": True, "threshold_bytes": 10}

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
            check=True,
        )
        return proc.stdout

    assert decode_s16(out / "master.flac") == decode_s16(out / "master.wav")
    _no_tmps(tmp_path)


def test_manifest_bytes_deterministic_across_dirs(tmp_path: Path) -> None:
    collection = level_collection(_three_track_plan())
    out_a, out_b = tmp_path / "a" / "alpha-set.musso", tmp_path / "b" / "alpha-set.musso"
    write_collection_outputs(collection, out_a)
    write_collection_outputs(collection, out_b)
    assert (out_a / "manifest.json").read_bytes() == (out_b / "manifest.json").read_bytes()
    assert (out_a / "master.wav").read_bytes() == (out_b / "master.wav").read_bytes()


def test_rendered_collection_measures_master_and_sanitizes_nonfinite(tmp_path: Path) -> None:
    plan = _three_track_plan()
    rendered: RenderedCollection = render_collection(plan)
    assert rendered.master is not None
    silent_seam = SeamMetrics(
        second_diff_wrap=0.0,
        second_diff_internal_p99=0.0,
        band_rms_wrap_dbfs=float("-inf"),
        band_rms_internal_p99_dbfs=float("-inf"),
        second_diff_pass=False,
        band_pass=False,
    )
    loops = (replace(rendered.loops[0], seam=silent_seam), *rendered.loops[1:])
    patched = RenderedCollection(plan=rendered.plan, master=rendered.master, loops=loops)
    out = tmp_path / "alpha-set.musso"
    write_collection_outputs(patched, out)

    text = (out / "manifest.json").read_text(encoding="utf-8")
    assert "Infinity" not in text and "NaN" not in text

    def reject_constant(value: str) -> object:
        raise AssertionError(f"non-strict JSON constant: {value}")

    manifest = cast(dict[str, object], json.loads(text, parse_constant=reject_constant))
    master = _sub(manifest["master"])
    assert isinstance(master["integrated_lufs"], float)
    track0 = _tracks(manifest)[0]
    assert "master_integrated_after_lufs" not in _sub(track0["loudness"])  # no levelling report
    assert _sub(track0["seam"])["band_rms_wrap_dbfs"] is None


def test_duplicate_stems_disambiguated(tmp_path: Path) -> None:
    plan = CollectionPlan(
        (
            _planned(0, _schedule(C_MAJ, tag="one"), path=Path("a/same.wav")),
            _planned(1, _schedule(G_MAJ, tag="two", roots=(7, 5)), path=Path("b/same.wav")),
        )
    )
    out = tmp_path / "same-set.musso"
    result = write_collection_outputs(render_collection(plan), out)
    assert [p.name for p in result.loop_paths] == ["same.musso.wav", "same-2.musso.wav"]
    tracks = _tracks(_manifest_dict(out / "manifest.json"))
    assert [t["stem"] for t in tracks] == ["same", "same-2"]
    assert [t["source"] for t in tracks] == ["a/same.wav", "b/same.wav"]


def test_output_targets_and_preflight(tmp_path: Path) -> None:
    plan = _three_track_plan()
    out = tmp_path / "alpha-set.musso"
    targets = output_targets(plan, out)
    assert [t.relative_to(out).as_posix() for t in targets] == [
        "loops/alpha.musso.wav",
        "loops/beta.musso-L1.wav",
        "loops/gamma.musso.wav",
        "master.wav",
        "manifest.json",
    ]
    preflight_outputs(targets)  # nothing exists yet: no raise
    write_collection_outputs(level_collection(plan), out)
    with pytest.raises(OutputExistsError) as excinfo:
        preflight_outputs(targets)
    assert excinfo.value.targets == targets
    preflight_outputs(targets, force=True)  # forced: no raise


def test_collection_naming_helpers(tmp_path: Path) -> None:
    music = tmp_path / "My Set"
    music.mkdir()
    assert derive_collection_name([music]) == "My-Set"
    assert derive_collection_name([Path("my song.mp3")]) == "my-song-set"
    assert derive_collection_name(["plain.wav", music]) == "plain-set"
    assert sanitize_collection_name("a/b c!d") == "a-b-c-d"
    assert collection_dir_name("alpha set") == "alpha-set.musso"
    assert collection_dir_name("alpha.musso") == "alpha.musso"
    with pytest.raises(OutputsError):
        sanitize_collection_name("   ")
    with pytest.raises(OutputsError):
        derive_collection_name([])
