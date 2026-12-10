"""C5 (#51): CLI dispatch + exit-semantics matrix, end to end via ``main``.

Runtime-generated synthetic WAVs in ``tmp_path`` only; the decode /
sidecar cache is redirected there too. Covers the issue matrix:
0/1/2/N inputs x {ok, corrupt, silent} (plus short + duplicates),
directory expansion order/anchor, no-clobber preflight before any
collection render, ``-f`` rerun, stdout paths-only, manifest-vs-files,
and the mandatory collection stderr summary (position + transpose +
excluded-reason lines) on a 3-track run with one outlier. The
outlier flag is forced on the last played track (the C1 heuristic
itself is covered deterministically in test_plan.py; real-analysis
root histograms are not stable enough to pin it through the CLI).
"""

import hashlib
import json
import re
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from _pytest.monkeypatch import MonkeyPatch
from helpers import LOOP_TARGET_ENV, write_melody_wav, write_tone_wav

import musso.cli as cli_module
from musso.cli import main
from musso.plan import CollectionInput, CollectionPlan

_RATE = 22050


@pytest.fixture(autouse=True)
def _short_loops(monkeypatch: MonkeyPatch) -> None:
    # 8 s loop target instead of 64 s: assertions here are loop-length
    # relative (manifest<->files, exit codes); full-length renders
    # dominated suite wall time (#164).
    monkeypatch.setenv(LOOP_TARGET_ENV, "8")


def _song(path: Path, shift: int = 0) -> Path:
    """10 s chord bed + melody (whole-file segment), transposed by ``shift``."""
    notes: list[tuple[float, float, int]] = []
    chords = ((45, 57, 60, 64), (41, 53, 57, 60), (43, 55, 59, 62), (45, 57, 60, 64))
    for bar, chord in enumerate(chords):
        for midi in chord:
            notes.append((2.0 * bar, 2.0 * bar + 2.0, midi + shift))
    for index, midi in enumerate((69, 72, 74, 72, 69, 67, 69, 72)):
        notes.append((0.5 * index, 0.5 * index + 0.45, midi + shift))
    return write_melody_wav(path, notes, sample_rate=_RATE, amplitude=0.15, total_seconds=10.0)


def _corrupt(path: Path) -> Path:
    path.write_bytes(b"not audio at all" * 100)
    return path


def _silent(path: Path) -> Path:
    return write_tone_wav(path, 440.0, 10.0, _RATE, 0.0)


def _short(path: Path) -> Path:
    return write_tone_wav(path, 440.0, 3.0, _RATE, 0.5)


@pytest.fixture(autouse=True)
def cache_dir(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(cache))
    return cache


def _manifest(collection_dir: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads((collection_dir / "manifest.json").read_text()))


def _tracks(manifest: dict[str, object]) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], manifest["tracks"])


def test_no_inputs_is_usage_exit2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    captured = capsys.readouterr()
    assert captured.out.strip() == ""
    assert "expected at least one INPUT" in captured.err
    assert "Traceback" not in captured.err


def test_output_flag_with_two_inputs_is_usage_exit2(tmp_path: Path) -> None:
    out = tmp_path / "out.wav"
    # Parse-time check on argv input count: paths need not even exist.
    assert main(["a.wav", "b.wav", "-o", str(out)]) == 2
    assert not out.exists()
    # A single directory expanding to >= 2 files is also not one input.
    directory = tmp_path / "dir"
    directory.mkdir()
    write_tone_wav(directory / "one.wav", 440.0, 1.0, _RATE, 0.5)
    write_tone_wav(directory / "two.wav", 440.0, 1.0, _RATE, 0.5)
    assert main([str(directory), "-o", str(out)]) == 2
    assert not out.exists()


@pytest.mark.parametrize(
    ("kind", "make", "needle"),
    [
        ("corrupt", _corrupt, "corrupt"),
        ("silent", _silent, "silence"),
        ("short", _short, "too short"),
    ],
)
def test_single_refusal_exit1(
    kind: str,
    make: Callable[[Path], Path],
    needle: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = make(tmp_path / f"{kind}.wav")
    target = tmp_path / "out.wav"

    assert main([str(source), "-o", str(target)]) == 1

    captured = capsys.readouterr()
    assert captured.out.strip() == ""
    assert needle in captured.err
    assert "no usable inputs" in captured.err
    assert "Traceback" not in captured.err
    assert not target.exists()


def test_single_ok_paths_only_quiet_and_verbose(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _song(tmp_path / "song.wav")
    target = tmp_path / "out.wav"

    assert main([str(source), "-o", str(target)]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == str(target)  # stdout: paths only
    assert target.is_file()
    assert "segment: 00:00:00" in captured.err

    quiet_out = tmp_path / "quiet.wav"
    assert main([str(source), "-o", str(quiet_out), "-q"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == str(quiet_out)
    assert captured.err == ""  # report suppressed, stdout kept

    verbose_out = tmp_path / "verbose.wav"
    assert main([str(source), "-o", str(verbose_out), "-v"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == str(verbose_out)
    assert "timing: prepare song" in captured.err
    assert "timing: render song" in captured.err


def test_single_existing_explicit_output_refused_before_analysis(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _song(tmp_path / "song.wav")
    target = tmp_path / "out.wav"
    target.write_bytes(b"already here")

    assert main([str(source), "-o", str(target)]) == 1

    captured = capsys.readouterr()
    assert captured.out.strip() == ""
    assert f"output exists: {target}" in captured.err
    assert target.read_bytes() == b"already here"


def test_zero_usable_exit1(
    tmp_path: Path, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    corrupt = _corrupt(tmp_path / "bad.wav")
    silent = _silent(tmp_path / "hush.wav")

    assert main([str(corrupt), str(silent)]) == 1

    captured = capsys.readouterr()
    assert captured.out.strip() == ""
    assert "corrupt" in captured.err
    assert "silence" in captured.err
    assert "no usable inputs" in captured.err
    assert list(work.iterdir()) == []  # nothing rendered or written


def test_empty_directory_exit1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    directory = tmp_path / "empty"
    directory.mkdir()
    (directory / "notes.txt").write_text("no audio here")

    assert main([str(directory)]) == 1

    captured = capsys.readouterr()
    assert captured.out.strip() == ""
    assert "no audio files" in captured.err
    assert "no usable inputs" in captured.err


def test_one_usable_fallback_renders_single(
    tmp_path: Path, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    song = _song(tmp_path / "keep.wav")
    corrupt = _corrupt(tmp_path / "bad.wav")
    silent = _silent(tmp_path / "hush.wav")

    assert main([str(song), str(corrupt), str(silent)]) == 0

    captured = capsys.readouterr()
    lines = captured.out.strip().splitlines()
    assert len(lines) == 1  # exactly one single-loop path on stdout
    target = Path(lines[0])
    assert target.is_file()
    assert target.parent == work
    assert target.name.startswith("keep.musso") and target.name.endswith(".wav")
    assert "only 1 usable input" in captured.err
    assert f"skipped {corrupt}: " in captured.err and "corrupt" in captured.err
    assert f"skipped {silent}: " in captured.err and "silence" in captured.err
    assert not any(p.is_dir() for p in work.glob("*.musso"))  # no collection dir


def test_collection_mixed_skipped_entries_manifest_matches_files(
    tmp_path: Path, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    ok_a = _song(tmp_path / "alpha.wav", 0)
    corrupt = _corrupt(tmp_path / "bad.wav")
    silent = _silent(tmp_path / "hush.wav")
    short = _short(tmp_path / "tiny.wav")
    dup_a = tmp_path / "alpha-copy.wav"
    shutil.copyfile(ok_a, dup_a)
    ok_b = _song(tmp_path / "beta.wav", 2)

    assert main([str(ok_a), str(corrupt), str(silent), str(short), str(dup_a), str(ok_b)]) == 0

    captured = capsys.readouterr()
    err = captured.err
    out_lines = [line for line in captured.out.strip().splitlines() if line]
    assert out_lines  # paths only, one per produced file
    for line in out_lines:
        assert Path(line).is_file(), line

    collection_dir = work / "alpha-set.musso"
    assert collection_dir.is_dir()
    manifest = _manifest(collection_dir)
    tracks = _tracks(manifest)
    ok_tracks = [t for t in tracks if t["status"] == "ok"]
    skipped_tracks = [t for t in tracks if t["status"] == "skipped"]
    assert [Path(str(t["path"])).name for t in ok_tracks] == ["alpha.wav", "beta.wav"]
    assert [Path(str(t["path"])).name for t in skipped_tracks] == [
        "bad.wav",
        "hush.wav",
        "tiny.wav",
        "alpha-copy.wav",
    ]
    reasons = {Path(str(t["path"])).name: str(t["reason"]) for t in skipped_tracks}
    assert "corrupt" in reasons["bad.wav"]
    assert "silence" in reasons["hush.wav"]
    assert "too short" in reasons["tiny.wav"]
    assert "duplicate" in reasons["alpha-copy.wav"]
    for track in ok_tracks:
        assert track["output"] is not None
        assert (collection_dir / str(track["output"])).is_file()
        assert track["output_filename"] == track["output"]
    for track in skipped_tracks:
        assert track["output"] is None
    # Manifest master <-> file on disk must agree.
    assert (manifest["master"] is not None) == (collection_dir / "master.wav").is_file()
    assert out_lines[-1] == str(collection_dir / "manifest.json")

    # Mandatory stderr summary: positions, transpose, skipped reasons.
    assert re.search(
        r"pos 1 alpha\s+segment=\d\d:\d\d:\d\d-\d\d:\d\d:\d\d rung=L\d transpose=[+-]\d+st grid=",
        err,
    )
    assert re.search(r"pos 2 beta\s+segment=", err)
    for stem_path, needle in (
        (corrupt, "corrupt"),
        (silent, "silence"),
        (short, "too short"),
        (dup_a, "duplicate"),
    ):
        assert f"skipped {stem_path}: " in err
        assert needle in err


def test_directory_expansion_anchor_and_outlier_summary(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    # Created out of order on purpose: expansion must alpha-sort a,b,c inline.
    _song(recordings / "c.wav", 4)
    _song(recordings / "b.wav", 2)
    _song(recordings / "a.wav", 0)
    (recordings / "notes.txt").write_text("ignored: not audio")
    nested = recordings / "nested"
    nested.mkdir()
    _song(nested / "zz.wav", 6)  # non-recursive: never expanded

    real_plan_collection = cli_module.plan_collection

    def fake_plan_collection(inputs: object) -> CollectionPlan:
        plan = real_plan_collection(cast(list[CollectionInput], inputs))
        tracks = list(plan.tracks)
        tracks[-1] = replace(
            tracks[-1],
            fits=False,
            reason=(
                "root-histogram L1 distance 9.999 > 0.8 vs previous fitted track; standalone only"
            ),
        )
        return CollectionPlan(tuple(tracks))

    monkeypatch.setattr(cli_module, "plan_collection", fake_plan_collection)

    assert main([str(recordings)]) == 0

    captured = capsys.readouterr()
    err = captured.err
    collection_dir = work / "recordings.musso"
    manifest = _manifest(collection_dir)
    tracks = _tracks(manifest)
    ok_tracks = [t for t in tracks if t["status"] == "ok"]
    assert len(ok_tracks) == 3
    # Anchor = first expanded input (a.wav), played first despite creation order.
    assert Path(str(ok_tracks[0]["path"])).name == "a.wav"
    assert ok_tracks[0]["input_index"] == 0
    assert not any("nested" in str(t["path"]) or "zz.wav" in str(t["path"]) for t in tracks)
    for track in ok_tracks:
        assert (collection_dir / str(track["output"])).is_file()

    outlier = ok_tracks[-1]
    assert outlier["fits"] is False
    assert outlier["in_master"] is False
    assert "standalone only" in str(outlier["reason"])

    # Summary substrings: position + transpose on every played track,
    # an excluded line with the outlier reason, and a recovery line.
    for position in (1, 2, 3):
        assert re.search(rf"pos {position} \w+ segment=", err)
    assert "transpose=" in err
    assert re.search(r"transpose=[+-]\d+st", err)
    assert "pos 1 a segment=" in err
    outlier_stem = str(outlier["stem"])
    assert f"excluded {outlier_stem}: " in err
    assert "standalone only" in err
    assert f"recovery {outlier_stem}: re-run on a trimmed copy containing the hook" in err


def test_collection_no_clobber_preflight_then_force(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    ok_a = _song(tmp_path / "alpha.wav", 0)
    ok_b = _song(tmp_path / "beta.wav", 2)
    argv = [str(ok_a), str(ok_b)]

    assert main(argv) == 0
    capsys.readouterr()
    collection_dir = work / "alpha-set.musso"
    before = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(collection_dir.rglob("*"))
        if p.is_file()
    }
    assert before

    renders: list[str] = []

    def exploding_level(plan: object) -> object:
        renders.append("level called")
        raise AssertionError("collection render started")

    with monkeypatch.context() as mp:
        mp.setattr(cli_module, "level_collection", exploding_level)
        assert main(argv) == 1
    captured = capsys.readouterr()
    assert renders == []  # preflight refused BEFORE rendering anything
    assert captured.out.strip() == ""
    assert "output exists" in captured.err
    assert str(collection_dir / "manifest.json") in captured.err
    assert any("loops" in line for line in captured.err.splitlines())
    after = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(collection_dir.rglob("*"))
        if p.is_file()
    }
    assert after == before  # untouched

    assert main(argv + ["-f"]) == 0
    captured = capsys.readouterr()
    assert (collection_dir / "manifest.json").is_file()
    for line in captured.out.strip().splitlines():
        assert Path(line).is_file()
