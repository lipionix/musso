"""XDG cache dir resolution + decode index ownership (F4/#12, F4b/#13).

Single canonical resolver for the musso cache directory:

1. ``$MUSSO_CACHE_DIR`` override (``expanduser`` applied),
2. else ``$XDG_CACHE_HOME/musso``,
3. else ``~/.cache/musso``.

Content addressed by PCM hash lives under ``by-pcm-hash/`` in this dir
(PCM bytes from decode, sidecar JSON from :mod:`musso.sidecar`).

Decode index (owned here; F3 writes via this API only — one layout,
one owner): file ``decode-index.json`` in the cache dir, JSON
``{"entries": [{"path", "size", "mtime_ns", "pcm_hash", "duration_s"}]}``
keyed by ``(abspath, size, mtime_ns)``. :func:`save_decode_index`
writes atomically (tmp file in same dir + ``os.replace``); a missing
or corrupt index loads as empty (:func:`load_decode_index`).

Cache eviction: none in MVP (documented). Sidecars are KBs and PCM
cache files are likewise retained in MVP; no eviction policy exists
yet.
"""

import json
import os
from pathlib import Path
from typing import TypedDict, cast

__all__ = [
    "DecodeIndexEntry",
    "by_pcm_hash_dir",
    "cache_dir",
    "decode_index_path",
    "ensure_cache_dir",
    "find_decode_entry",
    "load_decode_index",
    "resolve_cache_dir",
    "save_decode_index",
    "upsert_decode_entry",
]

_BY_PCM_HASH_DIRNAME = "by-pcm-hash"
_DECODE_INDEX_FILENAME = "decode-index.json"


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


class DecodeIndexEntry(TypedDict):
    """One decode-index record (see module docstring for the format)."""

    path: str
    size: int
    mtime_ns: int
    pcm_hash: str
    duration_s: float


def decode_index_path(base: Path | str | None = None) -> Path:
    """``<base>/decode-index.json`` (``base`` defaults to :func:`cache_dir`)."""
    resolved = Path(base) if base is not None else cache_dir()
    return resolved / _DECODE_INDEX_FILENAME


def load_decode_index(base: Path | str | None = None) -> list[DecodeIndexEntry]:
    """Load decode-index entries; missing/corrupt index loads as empty."""
    index_path = decode_index_path(base)
    if not index_path.is_file():
        return []
    try:
        parsed: object = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return []
    if not isinstance(parsed, dict):
        return []
    entries_obj: object = cast(dict[str, object], parsed).get("entries")
    if not isinstance(entries_obj, list):
        return []
    entries: list[DecodeIndexEntry] = []
    for item_obj in cast(list[object], entries_obj):
        if not isinstance(item_obj, dict):
            continue
        item_map = cast(dict[str, object], item_obj)
        path_obj: object = item_map.get("path")
        size_obj: object = item_map.get("size")
        mtime_obj: object = item_map.get("mtime_ns")
        hash_obj: object = item_map.get("pcm_hash")
        duration_obj: object = item_map.get("duration_s")
        if (
            isinstance(path_obj, str)
            and isinstance(size_obj, int)
            and not isinstance(size_obj, bool)
            and isinstance(mtime_obj, int)
            and not isinstance(mtime_obj, bool)
            and isinstance(hash_obj, str)
            and isinstance(duration_obj, (int, float))
            and not isinstance(duration_obj, bool)
        ):
            entries.append(
                DecodeIndexEntry(
                    path=path_obj,
                    size=size_obj,
                    mtime_ns=mtime_obj,
                    pcm_hash=hash_obj,
                    duration_s=float(duration_obj),
                )
            )
    return entries


def save_decode_index(base: Path | str | None, entries: list[DecodeIndexEntry]) -> None:
    """Atomically write ``entries`` as the decode index under ``base``."""
    resolved = Path(base) if base is not None else cache_dir()
    resolved.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {"entries": [dict(entry) for entry in entries]}
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    index_path = decode_index_path(resolved)
    tmp_path = index_path.with_name(index_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, index_path)


def find_decode_entry(
    entries: list[DecodeIndexEntry], abspath: str, size: int, mtime_ns: int
) -> DecodeIndexEntry | None:
    """Exact ``(path, size, mtime_ns)`` lookup, or ``None`` on any mismatch."""
    for entry in entries:
        if entry["path"] == abspath and entry["size"] == size and entry["mtime_ns"] == mtime_ns:
            return entry
    return None


def upsert_decode_entry(
    entries: list[DecodeIndexEntry], entry: DecodeIndexEntry
) -> list[DecodeIndexEntry]:
    """New list with ``entry`` replacing any same-key entry (never duplicates)."""
    kept = [
        existing
        for existing in entries
        if not (
            existing["path"] == entry["path"]
            and existing["size"] == entry["size"]
            and existing["mtime_ns"] == entry["mtime_ns"]
        )
    ]
    kept.append(entry)
    return kept
