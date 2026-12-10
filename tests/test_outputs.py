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

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from helpers import (
    C_MAJ,
    F_MAJ,
    G_MAJ,
    make_planned,
    make_schedule,
    manifest_sub,
    manifest_tracks,
    outputs_pcm_hash,
    read_manifest,
    read_wav_pcm,
)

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
from musso.plan import CollectionPlan
from musso.synth import (
    LevelledCollection,
    RenderedCollection,
    SeamMetrics,
    finalize,
    level_collection,
    render_collection,
)

SR = SAMPLE_RATE


def _three_track_plan(*, outlier_repeats: int = 1) -> CollectionPlan:
    alpha = make_schedule(C_MAJ, tag="alpha")
    beta = make_schedule(
        G_MAJ, tag="beta", roots=(7, 5), melody_source="chord-tone", harmony_source="fitted"
    )
    outlier = make_schedule(F_MAJ, tag="outlier", roots=(4, 4), repeats=outlier_repeats)
    return CollectionPlan(
        (
            make_planned(0, alpha, path=Path("alpha.wav")),
            make_planned(1, beta, path=Path("beta.flac")),
            make_planned(
                2,
                outlier,
                path=Path("gamma.wav"),
                fits=False,
                reason="root-histogram L1 distance 1.200 > 0.8 vs previous fitted track; "
                "standalone only",
            ),
        )
    )


@pytest.fixture(scope="module")
def levelled() -> LevelledCollection:
    # Shared across this file's write tests (precedent: test_collection_outputs);
    # write_collection_outputs does not mutate the collection (#165).
    return level_collection(_three_track_plan())


def _no_tmps(root: Path) -> None:
    assert list(root.rglob("*.tmp")) == []


def test_fresh_write_structure_lengths_and_manifest(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    plan = levelled.plan
    collection = levelled
    assert collection.master is not None
    out = tmp_path / "alpha-set.musso"

    result = write_collection_outputs(collection, out)

    # Structure + exact lengths (outlier loop present, master excludes it).
    fitted_samples = sum(t.schedule.loop_length_samples for t in plan.tracks if t.fits)
    master_pcm, sr = read_wav_pcm(out / "master.wav")
    assert sr == SR
    assert master_pcm.size == fitted_samples == collection.master.pcm.size
    np.testing.assert_array_equal(master_pcm, finalize(collection.master.pcm))
    expected_loops = ["alpha.musso.wav", "beta.musso-L1.wav", "gamma.musso.wav"]
    for track, loop, name in zip(plan.tracks, collection.loops, expected_loops, strict=True):
        loop_pcm, loop_sr = read_wav_pcm(out / "loops" / name)
        assert loop_sr == SR
        assert loop_pcm.size == track.schedule.loop_length_samples
        np.testing.assert_array_equal(loop_pcm, loop.pcm)
    assert not (out / "master.flac").exists()
    _no_tmps(tmp_path)

    manifest = read_manifest(out / "manifest.json")
    assert manifest == result.manifest
    assert manifest["kind"] == "collection"
    assert manifest["manifest_version"] == MANIFEST_VERSION
    assert manifest_sub(manifest["created_by"]) == {"name": "musso", "version": __version__}
    assert manifest["collection"] == "alpha-set"

    tracks = manifest_tracks(manifest)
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
        segment = manifest_sub(track_entry["segment"])
        assert segment["start_s"] == planned.schedule.segment.start_s
        assert segment["end_s"] == planned.schedule.segment.end_s
        assert segment["edge"] == planned.schedule.segment.edge
        key = manifest_sub(track_entry["key"])
        assert manifest_sub(key["target"])["tonic_pc"] == planned.target_key.tonic_pc
        assert manifest_sub(key["source"])["mode"] == planned.source_key.mode
        assert track_entry["transpose_st"] == planned.schedule.transpose_st
        assert track_entry["unit_bars"] == planned.schedule.tempo.unit_bars
        assert track_entry["tempo_bpm"] == planned.schedule.tempo.tempo_bpm
        loudness = manifest_sub(track_entry["loudness"])
        assert "loop_post_crush_lufs" in loudness
        assert "passed" in manifest_sub(track_entry["seam"])
    assert tracks[0]["reason"] is None
    assert "standalone only" in cast(str, tracks[2]["reason"])
    grid0, grid1 = manifest_sub(tracks[0]["grid"]), manifest_sub(tracks[1]["grid"])
    assert (grid0["rung"], grid0["effective_rung"], grid0["filename_suffix"]) == ("L2", "L2", "")
    assert (grid1["rung"], grid1["effective_rung"], grid1["filename_suffix"]) == ("L1", "L1", "-L1")
    # Levelling accounting rode along for the fitted tracks.
    assert "master_integrated_after_lufs" in manifest_sub(tracks[0]["loudness"])
    assert "master_integrated_after_lufs" not in manifest_sub(tracks[2]["loudness"])

    master = manifest_sub(manifest["master"])
    assert master["file"] == "master.wav"
    assert master["samples"] == fitted_samples
    assert master["timeline_input_indices"] == [0, 1]
    assert master["flac"] == {
        "file": None,
        "triggered": False,
        "threshold_bytes": FLAC_TRIGGER_BYTES,
    }
    assert FLAC_TRIGGER_BYTES == 100_000_000


def test_no_clobber_refuses_before_write_then_force_overwrites(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    out = tmp_path / "alpha-set.musso"
    write_collection_outputs(levelled, out)
    before = {
        p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()
    }

    collection2 = levelled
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
    outlier_pcm, _ = read_wav_pcm(out / "loops" / "gamma.musso.wav")
    assert outlier_pcm.size == 8 * SR
    manifest = read_manifest(out / "manifest.json")
    assert manifest_tracks(manifest)[2]["loop_samples"] == 8 * SR
    _no_tmps(tmp_path)


def test_master_not_ready_writes_loops_only(tmp_path: Path) -> None:
    plan = CollectionPlan(
        (
            make_planned(0, make_schedule(C_MAJ, tag="solo"), path=Path("solo.wav")),
            make_planned(
                1,
                make_schedule(F_MAJ, tag="odd", roots=(4, 4)),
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
    assert read_manifest(out / "manifest.json")["master"] is None


def test_recall_downgrade_renames_loop_and_records_payload(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    collection = levelled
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
    track0 = manifest_tracks(read_manifest(out / "manifest.json"))[0]
    assert track0["recall"] == recall.to_dict()
    grid = manifest_sub(track0["grid"])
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


def test_unrendered_tracks_recorded_without_files(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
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
            pcm_hash=outputs_pcm_hash("epsilon"),
        ),
    )
    write_collection_outputs(levelled, out, unrendered=unrendered)
    tracks = manifest_tracks(read_manifest(out / "manifest.json"))
    assert [t["input_index"] for t in tracks] == [0, 1, 2, 3, 4]  # unrendered sorted by index
    skipped, failed = tracks[3], tracks[4]
    assert skipped["status"] == "skipped" and skipped["output"] is None
    assert skipped["pcm_hash"] == outputs_pcm_hash("epsilon")
    assert failed["status"] == "failed" and failed["reason"] == "analysis blew up"
    assert not list((out / "loops").glob("*epsilon*"))
    assert not list((out / "loops").glob("*delta*"))

    with pytest.raises(OutputsError, match="status"):
        UnrenderedTrack(input_index=9, status="lost", reason="nope")
    with pytest.raises(OutputsError, match="reason"):
        UnrenderedTrack(input_index=9, status="skipped", reason="")
    with pytest.raises(OutputsError, match="duplicates a planned"):
        write_collection_outputs(
            levelled,
            tmp_path / "dup.musso",
            unrendered=(UnrenderedTrack(input_index=1, status="skipped", reason="x"),),
        )


def test_flac_trigger_and_lossless_decode_compare(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg absent")
    out = tmp_path / "alpha-set.musso"
    result = write_collection_outputs(levelled, out, flac_threshold_bytes=10)
    assert result.master_flac_path == out / "master.flac"
    master = manifest_sub(read_manifest(out / "manifest.json")["master"])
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


def test_manifest_bytes_deterministic_across_dirs(
    levelled: LevelledCollection, tmp_path: Path
) -> None:
    collection = levelled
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
    master = manifest_sub(manifest["master"])
    assert isinstance(master["integrated_lufs"], float)
    track0 = manifest_tracks(manifest)[0]
    assert "master_integrated_after_lufs" not in manifest_sub(
        track0["loudness"]
    )  # no levelling report
    assert manifest_sub(track0["seam"])["band_rms_wrap_dbfs"] is None


def test_duplicate_stems_disambiguated(tmp_path: Path) -> None:
    plan = CollectionPlan(
        (
            make_planned(0, make_schedule(C_MAJ, tag="one"), path=Path("a/same.wav")),
            make_planned(1, make_schedule(G_MAJ, tag="two", roots=(7, 5)), path=Path("b/same.wav")),
        )
    )
    out = tmp_path / "same-set.musso"
    result = write_collection_outputs(render_collection(plan), out)
    assert [p.name for p in result.loop_paths] == ["same.musso.wav", "same-2.musso.wav"]
    tracks = manifest_tracks(read_manifest(out / "manifest.json"))
    assert [t["stem"] for t in tracks] == ["same", "same-2"]
    assert [t["source"] for t in tracks] == ["a/same.wav", "b/same.wav"]


def test_output_targets_and_preflight(levelled: LevelledCollection, tmp_path: Path) -> None:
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
    write_collection_outputs(levelled, out)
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
