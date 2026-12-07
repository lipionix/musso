"""Shared pytest fixtures."""

from pathlib import Path

import pytest

from musso.transcription import rmvpe_model_path


@pytest.fixture(scope="module")
def rmvpe_path() -> Path:
    path = rmvpe_model_path()
    if not path.is_file():
        pytest.skip(
            f"RMVPE weights absent at {path} (361 MB XDG-cache fetch; "
            "see THIRD_PARTY.md) — skipping RMVPE model tests"
        )
    return path
