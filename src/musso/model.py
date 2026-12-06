"""Vendored Basic Pitch model loader (T2.1, issue #23).

Resolves the package-data model path and verifies its sha256 against the
pinned constant before any inference. T2.2 (#24) reuses
:func:`load_model_path` / :func:`verify_model` and then builds its own
onnxruntime session; this module does no inference glue.
"""

import hashlib
from importlib.resources import files
from pathlib import Path

MODEL_FILENAME = "nmp.onnx"
MODEL_SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"


class ModelError(RuntimeError):
    """Vendored model is missing, empty, or fails the pinned sha256 check."""


def model_path() -> Path:
    """Return the package-data path of the vendored model (may not exist)."""
    resource = files("musso").joinpath("models", MODEL_FILENAME)
    if isinstance(resource, Path):
        return resource
    return Path(__file__).resolve().parent / "models" / MODEL_FILENAME


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(
    path: Path | None = None,
    *,
    expected_sha256: str = MODEL_SHA256,
) -> Path:
    """Verify ``path`` (default: package-data model) against the pinned sha256.

    Returns the verified path; raises :class:`ModelError` with a clear
    message when the file is missing, empty, or corrupt (hash mismatch).
    """
    target = model_path() if path is None else path
    if not target.is_file():
        raise ModelError(f"vendored model not found: {target}")
    if target.stat().st_size == 0:
        raise ModelError(f"vendored model is empty: {target}")
    actual = sha256_file(target)
    if actual != expected_sha256:
        raise ModelError(
            f"vendored model sha256 mismatch: {target} "
            f"expected {expected_sha256}, got {actual} "
            "(file is corrupt or was replaced)"
        )
    return target


def load_model_path() -> Path:
    """Resolve and verify the vendored model; the path entry point for #24."""
    return verify_model()
