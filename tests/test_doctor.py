import io
import shutil
from pathlib import Path

import pytest

from musso.cli import main
from musso.doctor import run_doctor


def test_doctor_missing_ffmpeg_fails_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_dir = tmp_path / "empty-path"
    empty_dir.mkdir()
    monkeypatch.setenv("PATH", str(empty_dir))
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(tmp_path / "cache"))

    exit_code = main(["--doctor"])

    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert exit_code == 1
    assert "FAIL ffmpeg:" in combined
    assert "FAIL ffprobe:" in combined
    assert "pacman -S ffmpeg" in combined
    assert "Traceback" not in combined


def test_doctor_happy_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not on PATH")
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(tmp_path / "cache"))

    exit_code = main(["--doctor"])

    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert exit_code == 0
    assert "PASS python:" in combined
    assert "PASS ffmpeg:" in combined
    assert "PASS ffprobe:" in combined
    assert "PASS numpy:" in combined
    assert "PASS scipy:" in combined
    assert "PASS onnxruntime:" in combined
    assert "PASS cache dir:" in combined
    assert "INFO cpu:" in combined
    assert "INFO ram:" in combined
    assert "Traceback" not in combined


def test_doctor_model_pending_warns_not_fails(tmp_path: Path) -> None:
    out = io.StringIO()
    missing_model = tmp_path / "no-such-model.onnx"

    run_doctor(model_path=missing_model, cache_dir=tmp_path / "cache", out=out)

    text = out.getvalue()
    assert "WARN model pending T2.1" in text
    assert "FAIL model" not in text
    assert "Traceback" not in text
