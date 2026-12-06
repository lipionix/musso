"""Tests for XDG cache resolution + minimal sidecar schema v0 (F4, issue #12)."""

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest
from _pytest.monkeypatch import MonkeyPatch

from musso import sidecar as sidecar_module
from musso.cache import (
    DecodeIndexEntry,
    cache_dir,
    decode_index_path,
    ensure_cache_dir,
    find_decode_entry,
    load_decode_index,
    save_decode_index,
    upsert_decode_entry,
)
from musso.decode import resolve_cache_dir
from musso.sidecar import (
    FIELD_REGISTRY,
    SCHEMA_VERSION,
    STAGE_VERSION_KEYS,
    Segment,
    Sidecar,
    SidecarValidationError,
    append_segment,
    load,
    load_for_hash,
    load_or_discard,
    save,
    sidecar_path,
)

PCM_HASH = hashlib.sha256(b"musso-f4-fixture").hexdigest()


def valid_sidecar() -> Sidecar:
    return Sidecar(
        pcm_hash=PCM_HASH,
        duration_s=12.5,
        peaks=[(-0.5, 0.25), (0.0, 0.75)],
        segments=[Segment(start_s=1.0, end_s=9.0, source="auto")],
        stage_versions={
            "core": "1",
            "analysis": "1",
            "segment_stats": "2",
            "transcription": "3",
        },
    )


def test_roundtrip_write_read_equal(tmp_path: Path) -> None:
    sidecar = valid_sidecar()
    path = save(sidecar, base=tmp_path / "cache")
    assert path == tmp_path / "cache" / "by-pcm-hash" / f"{PCM_HASH}.json"
    assert load_for_hash(PCM_HASH, base=tmp_path / "cache") == sidecar
    assert load(path) == sidecar
    assert Sidecar.from_dict(sidecar.to_dict()) == sidecar
    # Stage version keys are per-substage and independent.
    assert sidecar.stage_versions["analysis"] != sidecar.stage_versions["transcription"]


def test_defaults_are_schema_v0() -> None:
    sidecar = Sidecar(pcm_hash=PCM_HASH)
    assert sidecar.schema == SCHEMA_VERSION == 0
    assert sidecar.chosen == {}
    assert sidecar.peaks == []
    assert sidecar.segments == []
    sidecar.validate()


def test_truncated_json_clean_error(tmp_path: Path) -> None:
    path = tmp_path / "truncated.json"
    text = json.dumps(valid_sidecar().to_dict())
    path.write_text(text[:20], encoding="utf-8")
    with pytest.raises(SidecarValidationError) as excinfo:
        load(path)
    assert "invalid json" in str(excinfo.value).lower()
    assert not isinstance(excinfo.value, json.JSONDecodeError)


def test_garbage_json_clean_error(tmp_path: Path) -> None:
    path = tmp_path / "garbage.json"
    path.write_text("this is not json at all {{{", encoding="utf-8")
    with pytest.raises(SidecarValidationError) as excinfo:
        load(path)
    assert "invalid json" in str(excinfo.value).lower()
    assert not isinstance(excinfo.value, json.JSONDecodeError)


def test_schema999_rejected_and_discarded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = valid_sidecar().to_dict()
    data["schema"] = 999
    path = tmp_path / "future.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SidecarValidationError, match=r"sidecar\.schema:.*999"):
        load(path)

    assert load_or_discard(path) is None
    assert "discarding sidecar" in capsys.readouterr().err


def test_nan_token_rejected_on_load(tmp_path: Path) -> None:
    text = json.dumps(valid_sidecar().to_dict()).replace('"duration_s": 12.5', '"duration_s": NaN')
    assert "NaN" in text
    path = tmp_path / "nan.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SidecarValidationError, match="NaN"):
        load(path)


def test_infinity_token_rejected_on_load(tmp_path: Path) -> None:
    text = json.dumps(valid_sidecar().to_dict()).replace(
        '"duration_s": 12.5', '"duration_s": Infinity'
    )
    assert "Infinity" in text
    path = tmp_path / "inf.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SidecarValidationError, match="Infinity"):
        load(path)


def test_dump_nan_float_rejected(tmp_path: Path) -> None:
    sidecar = valid_sidecar()
    sidecar.duration_s = float("nan")
    with pytest.raises(SidecarValidationError, match="duration_s"):
        sidecar.dump(tmp_path / "nan.json")
    assert not (tmp_path / "nan.json").exists()


def test_field_path_bad_peaks_row() -> None:
    sidecar = valid_sidecar()
    sidecar.peaks = cast(list[tuple[float, float]], [[-0.5, 0.25], [1.0]])
    with pytest.raises(SidecarValidationError, match=r"sidecar\.peaks\[1\]"):
        sidecar.validate()


def test_field_path_missing_stage_version() -> None:
    sidecar = valid_sidecar()
    del sidecar.stage_versions["analysis"]
    with pytest.raises(SidecarValidationError, match="stage_versions\\.analysis"):
        sidecar.validate()


def test_bool_duration_rejected() -> None:
    sidecar = valid_sidecar()
    sidecar.duration_s = cast(float, True)
    with pytest.raises(SidecarValidationError, match="sidecar\\.duration_s"):
        sidecar.validate()


def test_append_segment_preserves_existing() -> None:
    sidecar = valid_sidecar()
    original = sidecar.segments[0]
    added = append_segment(sidecar, 20.0, 28.0)
    assert added.source == "user"
    assert sidecar.segments == [original, Segment(start_s=20.0, end_s=28.0, source="user")]
    # Whole-track (auto) record untouched by the user append.
    assert sidecar.segments[0] == Segment(start_s=1.0, end_s=9.0, source="auto")
    sidecar.validate()


def test_append_segment_invalid_does_not_append() -> None:
    sidecar = valid_sidecar()
    with pytest.raises(SidecarValidationError, match=r"segments\[1\]"):
        append_segment(sidecar, 9.0, 1.0)
    assert len(sidecar.segments) == 1


def test_save_respects_musso_cache_dir(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    override = tmp_path / "musso-cache-override"
    monkeypatch.setenv("MUSSO_CACHE_DIR", str(override))
    path = save(valid_sidecar())
    assert path == override / "by-pcm-hash" / f"{PCM_HASH}.json"
    assert path.is_file()
    assert load_for_hash(PCM_HASH) == valid_sidecar()


def test_xdg_fallback_when_override_unset(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.delenv("MUSSO_CACHE_DIR", raising=False)
    xdg = tmp_path / "xdg-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert cache_dir() == xdg / "musso"
    # decode's public resolver delegates to the same canonical resolver.
    assert resolve_cache_dir() == cache_dir()
    path = save(valid_sidecar())
    assert path == xdg / "musso" / "by-pcm-hash" / f"{PCM_HASH}.json"
    assert path.is_file()


def test_cache_dir_override_expanduser(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("MUSSO_CACHE_DIR", "~/musso-expand-user")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cache_dir() == tmp_path / "musso-expand-user"
    created = ensure_cache_dir()
    assert created.is_dir()


def test_atomic_dump_leaves_no_tmp_files(tmp_path: Path) -> None:
    save(valid_sidecar(), base=tmp_path / "cache")
    assert list((tmp_path / "cache").rglob("*.tmp")) == []
    names = sorted(p.name for p in (tmp_path / "cache" / "by-pcm-hash").iterdir())
    assert names == [f"{PCM_HASH}.json"]


def test_pcm_hash_with_separator_rejected(tmp_path: Path) -> None:
    with pytest.raises(SidecarValidationError, match="pcm_hash"):
        sidecar_path(tmp_path / "cache", "../escape")
    with pytest.raises(SidecarValidationError, match="pcm_hash"):
        sidecar_path(tmp_path / "cache", "abc/def")
    with pytest.raises(SidecarValidationError, match="pcm_hash"):
        save(Sidecar(pcm_hash="abc/def", duration_s=1.0), base=tmp_path / "cache")


def test_field_registry_covers_schema_fields() -> None:
    module_vars = vars(sidecar_module)
    sidecar_fields = cast(frozenset[str], module_vars["_SIDECAR_FIELDS"])
    segment_fields = cast(frozenset[str], module_vars["_SEGMENT_FIELDS"])
    derived = set(sidecar_fields) | {f"segments.{name}" for name in segment_fields}
    assert set(Sidecar(pcm_hash=PCM_HASH).to_dict()) == set(sidecar_fields)
    assert set(valid_sidecar().segments[0].to_dict()) == set(segment_fields)
    assert set(FIELD_REGISTRY) == derived


def test_field_registry_entries_valid() -> None:
    for field_name, (owning_task, stage_key) in FIELD_REGISTRY.items():
        assert owning_task.strip(), field_name
        assert stage_key in STAGE_VERSION_KEYS, field_name


def test_field_registry_matches_design_appendix() -> None:
    design = (Path(__file__).resolve().parents[1] / "docs" / "DESIGN.md").read_text(
        encoding="utf-8"
    )
    heading = "## Appendix: Sidecar field registry (F4b/#13)"
    assert heading in design
    appendix = design.split(heading, 1)[1]
    for field_name in FIELD_REGISTRY:
        assert field_name in appendix, field_name


def _index_entry(mtime_ns: int = 456, pcm_hash: str = PCM_HASH) -> DecodeIndexEntry:
    return DecodeIndexEntry(
        path="/tmp/tone.wav",
        size=12345,
        mtime_ns=mtime_ns,
        pcm_hash=pcm_hash,
        duration_s=7.0,
    )


def test_decode_index_roundtrip_and_lookup(tmp_path: Path) -> None:
    cache_base = tmp_path / "cache"
    entry = _index_entry()
    entries = upsert_decode_entry([], entry)
    save_decode_index(cache_base, entries)
    loaded = load_decode_index(cache_base)
    assert loaded == entries
    assert find_decode_entry(loaded, entry["path"], entry["size"], entry["mtime_ns"]) == entry
    assert find_decode_entry(loaded, entry["path"], entry["size"], entry["mtime_ns"] + 1) is None
    assert load_decode_index(tmp_path / "missing") == []


def test_decode_index_upsert_replaces_same_key() -> None:
    entries = upsert_decode_entry([], _index_entry())
    other_hash = hashlib.sha256(b"other").hexdigest()
    replaced = _index_entry(pcm_hash=other_hash)
    entries = upsert_decode_entry(entries, replaced)
    assert entries == [replaced]


def test_decode_index_corrupt_loads_empty(tmp_path: Path) -> None:
    cache_base = tmp_path / "cache"
    cache_base.mkdir(parents=True)
    decode_index_path(cache_base).write_text("{not json", encoding="utf-8")
    assert load_decode_index(cache_base) == []
