# Changelog

All notable changes to musso are recorded here. Format:
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
the GitHub milestone naming (`vX.Y.Z — Phase N: ...`).

Maintenance (manual, per version — no release automation yet):

1. In the PR that changes user-visible behaviour, add entries under
   `## [Unreleased]` (grouped Added / Changed / Docs).
2. In the version-bump PR, rename `## [Unreleased]` to
   `## [X.Y.Z] - YYYY-MM-DD` and add a fresh empty `[Unreleased]`.
3. After merge: `git tag -a vX.Y.Z -m "vX.Y.Z — Phase N: ..."` on the
   merge commit, `git push origin vX.Y.Z`, then create the GitHub
   Release (this is what shows on the Versions page) with the section
   text as `--notes-file`:
   `gh release create vX.Y.Z --title "vX.Y.Z — Phase N: ..." --notes-file <section>`

## [Unreleased]

## [0.1.0] - 2026-12-06

Phase 1: Foundation (milestone v0.1.0, issues #10–#13).

### Added

- `musso --doctor` environment checks (#10, PR #75): Python range,
  ffmpeg/ffprobe path + version (with Arch install hint),
  numpy/scipy/onnxruntime imports, model-file check (WARN
  `model pending T2.1` while absent, never FAIL), cache-dir writable
  probe, CPU/RAM summary lines; per-item FAIL lines with exit 1,
  never a traceback
- Decode-once pipe + PCM identity (#11, PR #76): ffprobe duration,
  pinned ffmpeg argv to mono f32le at 22050 Hz (no temp WAV),
  `pcm_hash` = sha256 of the PCM byte stream, typed refusals
  (<6 s, RMS < −60 dBFS near-silence, corrupt/undecodable),
  20 ms min/max peaks from the same PCM, and a
  `(path, size, mtime_ns) → pcm_hash` cache index + PCM cache
  that skips re-decode on hits
- XDG cache + minimal sidecar schema v0 (#12, PR #77): cache-dir
  resolution in `cache.py` (`MUSSO_CACHE_DIR`, else
  `$XDG_CACHE_HOME/musso`, else `~/.cache/musso`), sidecar
  dataclasses with field-path validation, NaN/Inf token rejection,
  atomic dump, `by-pcm-hash/<hash>.json` keying, per-substage
  `stage_versions` keys, append-only segment records
  (`source="user"`), discard-and-recompute on schema mismatch
- Sidecar field registry + cache index ownership (#13, PR #78):
  `FIELD_REGISTRY` in `sidecar.py` (mirrored in its docstring and
  a DESIGN.md appendix) mapping every field to owning task and
  stage_version key, lint-style registry tests, decode-index
  format owned by `cache.py`, no cache eviction in MVP

### Changed

- CI installs ffmpeg before running tests (#76): `ubuntu-latest`
  runners ship without ffmpeg/ffprobe, which the decode-once
  tests require
- Package version bumped `0.0.1` → `0.1.0` (this PR)

## [0.0.1] - 2026-12-06

Phase 0: Spec & Spikes (milestone v0.0.1, issues #2–#9).

### Added

- Consolidated current spec in `docs/DESIGN.md` (#2)
- Synthetic benchmark harness, deterministic generated fixtures, and
  pitch-class note-F1 matcher (#3)
- Lockfile + Basic Pitch model smoke spike; pinned `nmp.onnx` staged
  in `src/musso/models/` (#4)
- Primitive golden vectors + generator from the synth spec (#5)
- Project skeleton (F1): uv packaging, `musso` CLI entry point, module
  stubs, shared fixture helpers (#9)
- Throwaway P0.7 prototype pipeline spike: BP-only baseline on the
  fixtures — hook-hit 9/10 PASS, note-F1 1/10 FAIL (#7)
- P0.5 RMVPE spike A/B vs Basic Pitch on identical metrics (#6, PR #72):
  RMVPE wins the isolated-transcription diagnostic 8/10 vs 1/10.
  Decision: adopt dual-source, feeds T2.5 production gates
  (revisit-if: T2.5 production-path gates fail)
- P0.8 constants inventory appendix in `docs/DESIGN.md`: every A/T/S/R/C
  constant with source and calibration owner (#8)

### Changed

- Package version read from importlib.metadata; version bumped to
  `0.0.1` (#62, #73)

### Docs

- Git workflow/conventional-commit guidelines, issue/PR templates,
  dead-reference cleanup, hardware-floor class wording in evidence (#69, #70)
