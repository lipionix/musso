"""C6 (#52): parallel analysis + incremental progress, end to end.

Covers the issue acceptance:
- 6 synthetic 30 s tracks: median-of-3 wall-time parallel vs
  sequential (gate < x0.7 on >= P0.1-floor hardware: >=6 cores,
  >=16 GiB RAM class; record-only below the floor), outcomes
  (hashes + sidecars) identical to sequential;
- heartbeat/progress lines in captured stderr (>= 1 per 2 s while
  the slow transcription stage runs, per-track done lines);
- kill test: subprocess CLI with ``MUSSO_TEST_SLOW_STAGE=2``, SIGKILL
  (process group) after the first sidecar appears -> completed
  sidecars parse valid, rerun completes from cache without
  re-analysing them (bytes unchanged, sidecar-hit lines);
- CLI parallel run byte-identical (manifest + outputs) to a
  sequential reference run; failure isolation + duplicate handling
  unchanged under the pool.

Synthetic runtime-generated WAVs in ``tmp_path`` only.
"""

import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import cast

import pytest
from _pytest.monkeypatch import MonkeyPatch
from helpers import LOOP_TARGET_ENV, write_melody_wav

import musso.cli as cli_module
from musso.cli import (
    _parallel_workers,  # pyright: ignore[reportPrivateUsage]
    main,
)
from musso.sidecar import load as load_sidecar
from musso.single import prepare_tracks

_RATE = 22050
_PROGRESS_RE = re.compile(r"^progress (\S+): (\S+)( done)? elapsed=([0-9.]+)s$")


@pytest.fixture(autouse=True)
def _short_loops(monkeypatch: MonkeyPatch) -> None:
    # 8 s loop target instead of 64 s (env inherits into pool workers and
    # CLI subprocesses): assertions here are loop-length relative
    # (seq-vs-par equality, sidecar survival); full-length renders
    # dominated suite wall time (#164).
    monkeypatch.setenv(LOOP_TARGET_ENV, "8")


def _song(path: Path, shift: int = 0, seconds: float = 10.0) -> Path:
    """Chord bed + melody repeated to fill ``seconds`` (whole-file < 32 s)."""
    notes: list[tuple[float, float, int]] = []
    chords = ((45, 57, 60, 64), (41, 53, 57, 60), (43, 55, 59, 62), (45, 57, 60, 64))
    melody = (69, 72, 74, 72, 69, 67, 69, 72)
    reps = int(seconds // 10.0) or 1
    for rep in range(reps):
        base = rep * 10.0
        for bar, chord in enumerate(chords):
            for midi in chord:
                notes.append((base + 2.0 * bar, base + 2.0 * bar + 2.0, midi + shift))
        for index, midi in enumerate(melody):
            notes.append((base + 0.5 * index, base + 0.5 * index + 0.45, midi + shift))
    return write_melody_wav(path, notes, sample_rate=_RATE, amplitude=0.15, total_seconds=seconds)


def _at_or_above_p01_floor() -> bool:
    """DESIGN hardware floor: >=6 cores, >=16 GiB RAM class."""
    if (os.cpu_count() or 0) < 6:
        return False
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                kib = int(line.split()[1])
                return kib >= 16 * 1024 * 1024
    except (OSError, ValueError, IndexError):
        return False
    return False


@pytest.fixture(autouse=True)
def cache_dir(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(cache))
    return cache


def _one_worker(count: int) -> int:
    return 1


def test_parallel_worker_count_formula() -> None:
    """C6: workers = min(4, cpu-1), floored at 1, capped by input count."""
    cpu = os.cpu_count() or 2
    assert _parallel_workers(99) == max(1, min(4, cpu - 1))
    assert _parallel_workers(2) <= 2
    assert _parallel_workers(1) == 1


@pytest.mark.slow  # 36 prepare-only analyses of 30 s tracks; loop shrink N/A (#164)
def test_timing_median_of_3_and_determinism(tmp_path: Path) -> None:
    """6 x 30 s fixtures: median-of-3 parallel < sequential x0.7 at floor.

    Medians printed either way (record-only below the floor). Outcomes
    must be identical to sequential: same hashes, same sidecars, same
    planned segment/tempo, in input order.
    """
    paths = [_song(tmp_path / f"t{k}.wav", shift=k, seconds=30.0) for k in range(6)]
    workers = _parallel_workers(len(paths))

    seq_times: list[float] = []
    par_times: list[float] = []
    seq_outcomes = None
    par_outcomes = None
    for rep in range(3):
        start = time.perf_counter()
        seq_outcomes = prepare_tracks(
            paths, workers=1, cache_dir=tmp_path / f"seq{rep}", quiet=True
        )
        seq_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        par_outcomes = prepare_tracks(
            paths, workers=workers, cache_dir=tmp_path / f"par{rep}", quiet=True
        )
        par_times.append(time.perf_counter() - start)

    assert seq_outcomes is not None and par_outcomes is not None
    assert [o.status for o in par_outcomes] == ["ok"] * 6
    for seq, par in zip(seq_outcomes, par_outcomes, strict=True):
        assert seq.prepared is not None and par.prepared is not None
        assert par.prepared.input_path == seq.prepared.input_path
        assert par.prepared.pcm_hash == seq.prepared.pcm_hash
        assert par.prepared.sidecar.to_dict() == seq.prepared.sidecar.to_dict()
        assert par.prepared.schedule.segment.start_s == seq.prepared.schedule.segment.start_s
        assert par.prepared.schedule.segment.end_s == seq.prepared.schedule.segment.end_s
        assert par.prepared.schedule.tempo.tempo_bpm == seq.prepared.schedule.tempo.tempo_bpm

    seq_median = statistics.median(seq_times)
    par_median = statistics.median(par_times)
    print(
        f"C6 timing: seq median-of-3={seq_median:.3f}s par median-of-3={par_median:.3f}s "
        f"ratio={par_median / seq_median:.4f} workers={workers} "
        f"at_or_above_floor={_at_or_above_p01_floor()}"
    )
    if _at_or_above_p01_floor():
        assert workers >= 2
        assert par_median < 0.7 * seq_median


def _tree_bytes(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_cli_parallel_byte_identical_to_sequential(
    tmp_path: Path, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Parallel CLI outputs (manifest + WAVs) == sequential reference run."""
    tracks = [_song(tmp_path / f"s{k}.wav", shift=k) for k in range(3)]
    argv = [str(t) for t in tracks]

    real_workers = _parallel_workers
    work_seq = tmp_path / "work-seq"
    work_seq.mkdir()
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(tmp_path / "cache-seq"))
    monkeypatch.setattr(cli_module, "_parallel_workers", _one_worker)
    monkeypatch.chdir(work_seq)
    assert main(argv) == 0
    capsys.readouterr()  # drain sequential run's report

    work_par = tmp_path / "work-par"
    work_par.mkdir()
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(tmp_path / "cache-par"))
    monkeypatch.setattr(cli_module, "_parallel_workers", real_workers)
    monkeypatch.chdir(work_par)
    assert main(argv) == 0

    assert _tree_bytes(work_par) == _tree_bytes(work_seq)

    manifest = cast(
        dict[str, object],
        json.loads(next(work_par.glob("*.musso/manifest.json")).read_text(encoding="utf-8")),
    )
    rows = cast(list[dict[str, object]], manifest["tracks"])
    assert [row["status"] for row in rows] == ["ok"] * 3
    # Play order is the planner's; every input rendered exactly once.
    assert sorted(int(cast(int, row["input_index"])) for row in rows) == [0, 1, 2]
    captured = capsys.readouterr()
    assert "pos 1 s0" in captured.err  # anchor track plays first
    assert len(re.findall(r"^pos [123] ", captured.err, flags=re.MULTILINE)) == 3


def test_failure_isolation_and_duplicates_under_pool(
    tmp_path: Path, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Corrupt input + exact duplicate stay per-track skipped entries."""
    ok1 = _song(tmp_path / "ok1.wav", shift=0)
    ok2 = _song(tmp_path / "ok2.wav", shift=2)
    corrupt = tmp_path / "bad.wav"
    corrupt.write_bytes(b"not audio at all" * 100)

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert main([str(ok1), str(corrupt), str(ok2), str(ok1)]) == 0

    manifest = cast(
        dict[str, object],
        json.loads(next(work.glob("*.musso/manifest.json")).read_text(encoding="utf-8")),
    )
    rows = cast(list[dict[str, object]], manifest["tracks"])
    by_index = {int(cast(int, row["input_index"])): row for row in rows}
    assert sorted(by_index) == [0, 1, 2, 3]
    # Rendered rows in play order first; unrendered compact-continue after
    # them (planned indices 0..1 = usable order ok1, ok2; corrupt=2, dup=3).
    assert [row["status"] for row in rows] == ["ok", "ok", "skipped", "skipped"]
    assert [int(cast(int, row["input_index"])) for row in rows[2:]] == [2, 3]
    assert "corrupt" in str(by_index[2]["reason"]).lower()
    assert "duplicate of" in str(by_index[3]["reason"])
    captured = capsys.readouterr()
    assert f"skipped {corrupt}: " in captured.err


def _cli_env(cache: Path, slow: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["MUSSO_CACHE_DIR"] = str(cache)
    if slow is None:
        env.pop("MUSSO_TEST_SLOW_STAGE", None)
    else:
        env["MUSSO_TEST_SLOW_STAGE"] = slow
    return env


def test_heartbeat_lines_during_slow_stage(tmp_path: Path) -> None:
    """Subprocess stderr: >= 1 heartbeat per 2 s per track in the slow stage."""
    work = tmp_path / "work"
    work.mkdir()
    tracks = [_song(tmp_path / f"h{k}.wav", shift=k) for k in range(2)]
    proc = subprocess.run(
        [sys.executable, "-m", "musso.cli", *[str(t) for t in tracks]],
        cwd=work,
        env=_cli_env(tmp_path / "cache", slow="3"),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    beats: dict[str, list[float]] = {}
    done: set[str] = set()
    for line in proc.stderr.splitlines():
        match = _PROGRESS_RE.match(line)
        if match is None:
            continue
        stem, stage, is_done, elapsed = (
            match.group(1),
            match.group(2),
            match.group(3),
            match.group(4),
        )
        if stage == "transcription" and is_done is None:
            beats.setdefault(stem, []).append(float(elapsed))
        if stage == "done":
            done.add(stem)
    assert done == {"h0", "h1"}  # per-track completion lines streamed
    assert beats, proc.stderr
    for stem, elapsed_values in beats.items():
        values = sorted(elapsed_values)
        assert len(values) >= 3, f"{stem}: heartbeats {values}"
        gaps = [b - a for a, b in zip(values, values[1:], strict=False)]
        assert max(gaps) <= 2.5, f"{stem}: heartbeat gap > 2s in {values}"


@pytest.mark.slow  # subprocess SIGKILL + rerun; heaviest remaining parallel test (#164)
def test_kill_test_completed_sidecars_survive(tmp_path: Path) -> None:
    """SIGKILL after first sidecar: completed sidecars valid + reused on rerun."""
    work = tmp_path / "work"
    work.mkdir()
    cache = tmp_path / "cache"
    tracks = [_song(tmp_path / f"k{k}.wav", shift=k) for k in range(6)]
    argv = [sys.executable, "-m", "musso.cli", *[str(t) for t in tracks]]

    proc = subprocess.Popen(
        argv,
        cwd=work,
        env=_cli_env(cache, slow="2"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    sidecar_dir = cache / "by-pcm-hash"
    deadline = time.perf_counter() + 120
    completed: dict[str, bytes] = {}
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            break
        if sidecar_dir.is_dir():
            completed = {p.name: p.read_bytes() for p in sorted(sidecar_dir.glob("*.json"))}
            if completed:
                break
        time.sleep(0.05)
    assert completed, "no sidecar appeared before deadline"
    os.killpg(proc.pid, signal.SIGKILL)  # whole group: parent + pool workers
    proc.communicate(timeout=60)

    for name, data in completed.items():
        path = sidecar_dir / name
        assert path.read_bytes() == data  # untouched by the kill
        load_sidecar(path)  # parses valid

    rerun = subprocess.run(
        argv,
        cwd=work,
        env=_cli_env(cache),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert rerun.returncode == 0, rerun.stderr
    for name, data in completed.items():
        assert (sidecar_dir / name).read_bytes() == data  # not re-analysed
    hits = rerun.stderr.count("cache: sidecar hit")
    assert hits >= len(completed), rerun.stderr
    final = sorted(sidecar_dir.glob("*.json"))
    assert len(final) == len(tracks)
    for path in final:
        load_sidecar(path)
    assert "pos 1" in rerun.stderr and "pos 6" in rerun.stderr
