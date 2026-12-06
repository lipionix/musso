"""T2.1 (#23): vendored model resolution + pinned-sha verification."""

import shutil
from pathlib import Path

import onnxruntime  # pyright: ignore[reportMissingTypeStubs] - ORT ships no stubs
import pytest

from musso.model import (
    MODEL_SHA256,
    ModelError,
    load_model_path,
    model_path,
    sha256_file,
    verify_model,
)

PINNED_SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
MODEL_SIZE = 230444


def test_pinned_sha_matches_design_pin() -> None:
    assert MODEL_SHA256 == PINNED_SHA256


def test_model_path_resolves_packaged_model() -> None:
    path = model_path()
    assert path.name == "nmp.onnx"
    assert path.parent.name == "models"
    assert path.is_file()
    assert path.stat().st_size == MODEL_SIZE


def test_verify_model_accepts_vendored_model() -> None:
    assert verify_model() == model_path()
    assert load_model_path() == model_path()
    assert sha256_file(model_path()) == PINNED_SHA256


def test_model_loads_into_onnxruntime_session() -> None:
    session = onnxruntime.InferenceSession(
        str(load_model_path()), providers=["CPUExecutionProvider"]
    )
    assert session.get_inputs()  # pyright: ignore[reportUnknownMemberType]
    assert session.get_outputs()  # pyright: ignore[reportUnknownMemberType]


def test_corrupt_copy_fails_cleanly(tmp_path: Path) -> None:
    corrupt = tmp_path / "nmp.onnx"
    shutil.copyfile(model_path(), corrupt)
    data = corrupt.read_bytes()
    corrupt.write_bytes(bytes([data[0] ^ 0xFF]) + data[1:])

    with pytest.raises(ModelError, match="sha256 mismatch") as excinfo:
        verify_model(corrupt)

    message = str(excinfo.value)
    assert PINNED_SHA256 in message
    assert sha256_file(corrupt) in message


def test_missing_model_fails_cleanly(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="not found"):
        verify_model(tmp_path / "no-such-model.onnx")


def test_empty_model_fails_cleanly(tmp_path: Path) -> None:
    empty = tmp_path / "nmp.onnx"
    empty.write_bytes(b"")

    with pytest.raises(ModelError, match="empty"):
        verify_model(empty)
