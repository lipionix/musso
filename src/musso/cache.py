"""XDG cache dir resolution (F4, issue #12).

Single canonical resolver for the musso cache directory:

1. ``$MUSSO_CACHE_DIR`` override (``expanduser`` applied),
2. else ``$XDG_CACHE_HOME/musso``,
3. else ``~/.cache/musso``.

Content addressed by PCM hash lives under ``by-pcm-hash/`` in this dir
(PCM bytes from decode, sidecar JSON from :mod:`musso.sidecar`). The
decode fast-index format inside the cache dir is interim, refined by
#13/F4b — not owned here.
"""

import os
from pathlib import Path

__all__ = [
    "by_pcm_hash_dir",
    "cache_dir",
    "ensure_cache_dir",
    "resolve_cache_dir",
]

_BY_PCM_HASH_DIRNAME = "by-pcm-hash"


def cache_dir() -> Path:
    """Resolve the musso cache dir (see module docstring for precedence)."""
    override = os.environ.get("MUSSO_CACHE_DIR", "")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    if xdg:
        return Path(xdg).expanduser() / "musso"
    return Path.home() / ".cache" / "musso"


def resolve_cache_dir() -> Path:
    """Alias for :func:`cache_dir` (kept for existing callers/tests)."""
    return cache_dir()


def ensure_cache_dir(base: Path | None = None) -> Path:
    """Return the cache dir (``base`` or :func:`cache_dir`), creating it."""
    resolved = base if base is not None else cache_dir()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def by_pcm_hash_dir(base: Path | None = None) -> Path:
    """Dir holding PCM-hash-keyed entries under the cache dir."""
    resolved = base if base is not None else cache_dir()
    return resolved / _BY_PCM_HASH_DIRNAME
