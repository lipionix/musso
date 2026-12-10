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

## [1.0.0] - 2026-12-10

Phases 4–7 (milestones v0.4.0, v0.5.0, v0.6.0, v1.0.0; issues #29–#60),
the librosa A1b fallback (#83), and post-v1 work (#152, #153, #157, #158)
ship together in this release — no intermediate tags were cut after
0.3.0, so the package still reported 0.3.0 until this bump. The
intermediate milestones are closed by this release (same
cross-referencing as 0.3.0 closing work shipped in 0.2.0).

### Added

Phase 4 — Synth Engine (#29–#41):

- `SegmentSchedule` interface I1 (#29): frozen `SegmentSchedule` and nested
  dataclasses (`Segment`, `Key`, `Tempo`, `Slot`, `Gains`, `Overrides`,
  `Journal`/`TrackAdded`) with field-path validation and `derive_seed`
  (`splitmix64` with `NS=0x4D5553534F31`) in `schedule.py`
- Exact synth primitives S1 (#30): `js_round`, `tri4`, `pulse` (zero-mean),
  `exp_decay`, `midi_hz`, `bitcrush`, tested exact against the P0.4 goldens;
  exact LFSR S2 (#31); `SynthState` + LP states S3 (#32); wow + integrated
  phases S4 (#33); SR parameterisation S4b (#34); synth voices S5 (#35)
- Range-render core S6 (#36) and seam method S7 (#37); single in-memory
  loudness meter S8 (#38); SR decision A/B keeps the 22050 Hz default S9
  (#39); reverb spike S10 (#40) shipped default OFF; JS-vs-musso
  calibration diff S11 (#41) at 22050 before any SR flip

Phase 5 — Single-Track Slice (#42–#46):

- `plan_track` over `SegmentSchedule` R1 (#42); single-loop render,
  hook-led default R2 (#43); per-track recall check → rung downgrade on
  fail R2b (#44); generic tier + 2-D ladder behaviour R3 (#45);
  single-track CLI path (`musso FILE`, thin slice complete) R4 (#46)

Phase 6 — Collection & CLI (#47–#52):

- Pure collection plan C1 (#47); single-pass continuous collection
  timeline render C2 (#48); two-pass loudness levelling C3 (#49);
  outputs + manifest C4 (#50); CLI dispatch + exit semantics C5 (#51);
  parallel analysis + incremental progress C6 (#52)

Phase 7 — Validation & Freeze (#53–#60):

- Synthetic fixture suite V1 (#53); full reference benchmark (C3 gate)
  V2 (#54) with pinned verdicts (note-F1/BPM/bar PASS, hook waived);
  generated held-out set, ≥30 stratified V2b (#55); conditional spikes
  on V2 miss V2c (#56 — SongFormer rejected license-first, no trial);
  seam + boundary validation V3 (#57); performance gates on named
  hardware V4 (#58); long-form metrics check V5 (#59, agent-only);
  decision review + defaults freeze at V6 (#60)

- Librosa A1b fallback (#83): optional `[analysis]` extra pins
  `librosa==1.0.1`; `analysis_librosa` produces A1 chroma via
  `chroma_stft` under the matched definition (magnitude + L2,
  tuning 0.0) and scores parity vs hand-rolled A1. Synthetic fixtures
  reach hist corr >=0.95 (0.974-0.986); real-track histogram Pearson
  stays below it due to A1's bin-count bias (#83 evidence), so the
  hand-rolled path remains the runtime default. Default install is
  unchanged and imports without librosa.
- Vocal-led producer (#157): starter peak-ratio producer wires RMVPE
  dual-source note selection + the A2b vocal term into the single-track
  path when it fires; the BP-only v1 path is unchanged otherwise
- Long-form fixtures + A2 oracle bench (#158): ≥32 s generated fixtures
  with per-fixture candidate / oracle-IoU reporting; verdict — the hook
  miss sits in candidate generation, not rank-1 selection (waiver
  stands, threshold unchanged)

### Changed

- Package version bumped `0.3.0` → `1.0.0` (this PR)

### Removed

- v0 preview path (#153): `src/musso/preview.py` and its tests deleted;
  the single-track path is the only preview

### Docs

- Agent reading map, evidence-once workflow and converge checklist
  (#152); repository cleanup and workflow wiring (#117, #119); module
  INDEX + test-gate wiring (#112)

## [0.3.0] - 2026-12-06

Phase 3: Transcription (milestone v0.3.0, issues #23–#28). #23–#25, #27
and #28 shipped in 0.2.0 (see below); this release closes the milestone
with #26.

### Added

- Golden-notes regression T2.4 (#26): `tests/fixtures/bp_golden.json` holds
  synthetic melody specs (expected notes = input spec, no audio);
  `tests/test_golden_notes.py` checks `transcribe` with onset ±50 ms,
  pitch exact, count diff ≤ max(1, ceil(0.10 × golden)); missing fixture fails.

## [0.2.0] - 2026-12-06

Phase 2: Analysis (milestone v0.2.0, issues #14–#22 plus transcription
prerequisites #23–#25, #27, #28).

### Added

- Coarse whole-track analysis A1 (#14, PR #81): single frozen STFT pass
  (`scipy.signal.stft`, n_fft 4096, hop 1024) reused for all features;
  magnitude-sum chroma (MIDI 21–108 → pitch class, per-frame
  L2-normalised, unmapped — tuning applied later), mean aggregation to
  0.5 s frames with a ~2400-frame cap that grows the window and logs,
  per-frame log-energy, spectral flatness (diagnostic only) and
  spectral centroid; parabolic-interpolated spectral-peak helpers for A3
- Segment candidates A2 (#16, PR #95): cosine self-similarity on the
  aggregated chroma, diagonal runs at 0.80 similarity (lag 2–32 s, min
  run 8 s), score = distinct repeats (≥16 s apart) × min(duration, 32 s),
  edge candidates (first/last 7%) kept and flagged, NMS, top-3 stored in
  the sidecar with rank-1 as `chosen_segment`; files <32 s yield exactly
  one whole-file candidate
- Whole-track tonic + tuning A3 (#17, PR #94): duration-weighted pitch-
  class histogram correlated against the 24 Krumhansl–Schmuckler
  templates (top-2 + margin stored); `tuning_cents` = median signed
  distance of strong STFT peaks (≥0.1× frame max, flatness <0.3) to the
  nearest semitone grid
- Tempo + bar phase A4 (#18, PR #96): onset envelope from positive
  log-magnitude diffs, autocorrelation tempo search (60–200 bpm) with
  octave folding toward 70–180 bpm and sub-frame refinement, bar phase
  from the envelope folded at the bar period, `unit_bars` 4 (8 on low
  confidence), nominal-100 bpm low-confidence fallback; segment-range
  API for running on the A2-chosen segment
- Tempo refinement A4b (#20, PR #99): note-onset autocorrelation at the
  Basic Pitch annotations rate; agreement within 2% keeps the A4 grid,
  stronger note periodicity replaces tempo/unit/phase; flux/notes
  source and both estimates persisted
- Segment stats A5 (#19, PR #99): Basic Pitch posteriorgram with the A3
  tuning offset applied, pitch-class histogram, per-half-bar bass roots
  (lowest salient pitch, Viterbi-smoothed with preset progressions as
  transition priors only, chromatic override on salience margin),
  bassline extraction, bar-boundary slot weights and slot energy;
  segment-local tonic only flags disagreement with the whole-track tonic
- 2-D confidence grid A6 (#22, PR #99): melody source
  {transcribed, contour, chord-tone} × harmony source
  {fitted, detected, drone} → rung L2/L1/L0 via the frozen 9-cell table
  (filename suffixes: none / `-L1` / `-L0`); raw scores (melody
  confidence, contour voiced fraction, tonic margin, bass-hint
  agreement) and flags (edge, tuning offset, low tempo confidence)
  persisted; no speech gate
- Vocal self-similarity term A2b (#21, PR #99): RMVPE F0 contour folded
  to pitch classes on the A2 grid, repeated-contour count (weight 1.0
  starter) rescoring the A2 top-3 — sung choruses rank above loop-beat
  decoys
- Vendored Basic Pitch model T2.1 (#23, PR #80): pinned `nmp.onnx`
  (sha256 checked at load), Apache-2.0 `LICENSE` + `THIRD_PARTY.md`
- Own Basic Pitch inference glue T2.2 (#24, PR #97): 2 s windows with
  upstream overlap/unwrap, wheel thresholds as named constants; notes,
  264-bin contour posteriorgram, note/onset heads and per-frame contour
  F0; load/inference failures return `None` + stderr, never traceback
- Note post-processing T2.3 (#25, PR #98): dominant-line DP
  (conf×dur×continuity), whole-line octave transpose once into MIDI
  69–79, min-gap `max(0.03, 0.3 × median IOI)` salience thinning that
  keeps repeated-note runs and phrase peaks, phrase cut at downbeat /
  largest IOI gap; output is loop-local phrase bounds for R1
- RMVPE dual-source promotion T2.5 (#27, PR #99): production RMVPE glue
  (weights fetched once to the XDG cache, sha256-pinned, never vendored;
  provenance in `THIRD_PARTY.md`); vocal-led segments take the RMVPE
  line, instrumental the Basic Pitch line, agreement boosts confidence.
  Transcription gates pass (vocal-like recall 100%, pitch-class F1
  9/10); hook/BPM gate misses on the P0.2 fixtures are owned by A2/A4
  and tracked for V2
- Melody confidence + contour persistence T2.6 (#28, PR #99):
  duration-weighted mean note confidence × line coverage × dominant-line
  share; contour F0 (1-decimal Hz) + voiced flags persisted per segment
  in the sidecar
- Librosa parity oracle A1b (#15): disposable dev-only comparison —
  histogram correlation vs librosa 1.0.1 mean 0.90 (trigger ≥0.95 not
  met; definitions differ by design and A1's own argmax gate passes at
  100%), so a librosa-behind-`[analysis]`-extra fallback task was filed
  (#83) instead of widening scope

### Changed

- `--doctor` model check is now a hard FAIL/PASS on the pinned sha256
  instead of a pending-T2.1 WARN (#23, PR #80); 0.30 voiced threshold
  for contour persistence borrows the wheel frame threshold (#28)
- Package version bumped `0.1.0` → `0.2.0` (this PR)

### Docs

- Stacked-PR merge protocol in `AGENTS.md` (#100): GitHub auto-closes a
  PR whose base branch is deleted, so retarget children and merge
  `main` in before deleting any base branch; recovery via recreating
  the base at its old SHA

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
