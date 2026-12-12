# Musso — current spec (P0.1 consolidation)

Status: single current spec; sole spec source for this repo.

Owner decisions in GitHub issue #1 (protocol, invariants, glossary) override
this file where they differ; in particular benchmarks use generated synthetic
fixtures only (no reference audio, no local corpora).

V6 freeze (#60, 2026-12-10): the numeric values below are the v1 defaults,
audited decision-by-decision against the code constants (grep audit in
PR #60). P0.8 (#8) inventoried them as starters; V2/V2b/V3/V4/V5 (#54–#59)
measured them on synthetic fixtures and moved none of them — where a
benchmark or gate task recorded a different disposition, the frozen text
below says so explicitly (hook gate waived, V3/C-05 residuals report-only;
see Benchmarks). Starter pins are therefore confirmed unchanged as v1
defaults, not re-tuned. The only remaining unpinned items are listed at
the end of Appendix: Constants with a named owner and revisit trigger;
nothing else is silently TBD. Post-v1 changes to any frozen default need
a new issue and a Decision line (forward-only rule in DECISIONS.md).

## Product and CLI surface

Generate-only CLI. No tuning/selection flags in the MVP; a future GUI owns
segment/style/key/seed/order selection. TUI is retired — GUI-only (see
conflict row C-25). Internal APIs stay testable headless.

```
musso INPUT [INPUT...] [-o OUT] [-f] [-v] [-q]
musso --doctor | --version | --help
```

- No `make`/`analyze`/`render` verbs in user UX. Modules are internal.
- `-o` valid for a single input only; with ≥2 inputs it is a usage error.
- Inputs expand in argv order; a directory input expands alpha-sorted
  (audio extensions only, non-recursive) inline at its argv position.
- Exact-content duplicates deduped by PCM hash + warning.
- Collection name automatic: directory input name, else `<first-stem>-set`.
- Exit codes: 0 rendered (incl. low-confidence with warnings) / 1 runtime
  or refusal / 2 usage. No tracebacks; KeyboardInterrupt → 130.
- stdout: output paths only. Reports, warnings, assumptions → stderr.
- Mandatory stderr plan report per track: segment start–end, rung,
  transpose applied, play position, excluded tracks + reason. (Failure
  honesty is a spec requirement, not a nicety.)

Outputs (chosen defaults; conflict rows C-06/C-07):

- Single track: `<stem>.musso.wav` (rung L2), `-L1` / `-L0` suffixes below
  L2 (conflict row C-21 defines rungs). `-o` overrides the file path.
- Collection (≥2 inputs): one output directory `./<collection>.musso/`
  containing `master.wav` (continuous timeline), one standalone loop per
  usable track at `loops/<stem>.musso[-L1|-L0].wav`, and `manifest.json`
  inside the same directory (C4/#50 layout, DECISIONS 2026-12-10; this
  supersedes the earlier flat-layout + `<collection>.musso.json` name).
  Master + loops both produced by default; the master itself requires
  ≥2 fitted tracks (C-07). `master.flac` is additionally written iff the
  staged `master.wav` is ≥100_000_000 bytes (D-01).
- No-clobber preflight over all targets before rendering; `-f` overwrites
  the set as a group.
- Delivery: mono 16-bit WAV at 22050 Hz (sample-rate decision row C-30).

## Pipeline (final, amended)

1. **Decode once.** ffmpeg (system prerequisite, `-nostdin -v error`,
   absolute path) pipes f32le 22050 Hz mono to stdout → numpy. No temp WAV,
   no second decode (06 #6, kept). Identity = sha256 of the decoded PCM
   stream (not container bytes); a `(path, size, mtime) → pcm_hash` index
   skips the decode on cache hit (08 H3). Refuse inputs < 6 s, near-digital
   silence (pre-decode RMS gate), and corrupt/undecodable files — exit 1,
   manifest status `skipped`/`failed` per C-07. Inputs < 32 s: whole file
   is the segment, no search (08 M2). Format/bitrate never gates (source
   audio is never rendered).
2. **Whole-track analysis (hand-rolled numpy/scipy, no analysis library at
   runtime).** Coarse STFT (n_fft 4096, hop 1024) aggregated to 0.5 s hops
   for whole-track self-similarity (recurrence) and the tonic prior only.
   Segment candidates: distinct-repeat count + section structure from the
   coarse chroma; energy dominance and duration-slope penalties dropped;
   edge candidates kept and flagged (05 #3). Top-3 candidates stored in the
   sidecar; CLI MVP uses rank-1 automatically — frozen at V6: the V2c
   top-3 salience-pick spike (#56) was rejected on the oracle bound
   (production candidates are 1 whole-file candidate per fixture, search
   diagnostic 0/10, so salience pick = baseline 0/10; candidate
   generation, not rank-1 selection, is the bottleneck) and no
   production A2-selection change was made. Old energy ranking and
   frame cap: conflict rows C-32/C-20.
3. **Segment candidates → hook.** 8–32 s spans. Scoring adds a
   vocal-melody self-similarity term **conditionally** (08 C2): loop-based
   beats make instrumental recurrence near-uniform, so repeated sung
   contour is the chorus signal. The vocal term activates only if the
   RMVPE spike (row D-07) triggers; the A2b rescoring functions are
   production code (weight 1.0, `musso.analysis`) but the v1 CLI path
   does not call them (see step 7) — frozen at V6. Post-v1 (#157): a
   starter vocal-led producer (median p2/p1 spectral-peak ratio band,
   Appendix A2b) wires the term into the CLI path when it fires;
   silent tracks keep the v1 ranking. Revisit-if: real-track evidence
   for the producer band, or candidate generation yields a top-3 with
   oracle ≥0.5 on ≥32 s fixtures (#56; measured #158: generation is
   still the bottleneck, selection exonerated).
4. **Segment-local stats from the transcription posteriorgram** (08 H4):
   PC histogram, bass root = lowest salient pitch per half-bar, and the
   contour head doubles as the contour-only fallback rung. STFT chroma is
   **not** used for segment stats (frequency resolution at 50–90 Hz is
   insufficient at n_fft 4096); whole-track tonic posterior (05 #15) +
   segment chord roots replace segment-only key fit. Tuning estimation is
   enabled (tape-speed drift shifts bins; wow is ≪ one chroma bin).
5. **Harmony.** Per-slot roots from bass + chroma/posteriorgram,
   Viterbi-smoothed; preset progressions are transition priors only, never
   a coverage straitjacket (05 #1). Krumhansl–Schmuckler template
   cross-check in pure numpy (24 templates, P0.8 owns the table). Slot
   roots feed the pad voicing DP.
6. **Tempo and bar grid — first-class render input** (08 C1). Estimated on
   the chosen segment from transcription note-onset autocorrelation (no
   new dependency); octave fold to candidates; bar phase from the
   strongest periodic onset. **Slot = exactly 1 bar.** Unit = 4 bars
   (8 when tempo confidence is low). Chord slots land on bar or half-bar
   boundaries only. `beat_this` spike trigger: >2 of 10 benchmark fixtures
   with wrong bar length (08 C1) — row D-08. V6 disposition (#56): not
   triggered (bar gate 9/10 through the production refined tempo, 1/10
   wrong ≤ the >2/10 trigger); no torch spike attempted. Revisit-if: a
   benchmark run shows >2/10 fixtures with wrong bar length.
7. **Transcription (segment only).** Basic Pitch via vendored ONNX +
   onnxruntime, own inference/postprocess glue (06 #3; vendoring and
   `THIRD_PARTY.md` owned by T2.1/#23). The BP inference on the chosen
   segment is shared: its posteriorgram feeds step 4 stats and its note
   head feeds transcription, so there is no separate "skip transcription
   for weak tracks" saving to claim (08 H4 supersedes the 05 trigger
   order — cheap gates now decide *which candidates* get BP, not whether
   a chosen segment's stats exist). Post-processing (05 #2, as
   amended by 08 C1/H4): preserve inter-onset intervals; whole-line
   transpose once (per-note octave folding forbidden); register-fold the
   whole line by octaves into the lead register band instead (band
   MIDI 69–79, pinned by T2.3/#25 at `musso.transcription.LEAD_BAND_*`,
   frozen at V6); min-gap =
   `max(0.03 s, 0.3 × median IOI)` (same pin); loop cut at phrase boundary
   + repetition to fill, never time-stretch; no chord-snapping when
   melody confidence is high (snap contour fallback only). Dual-source:
   RMVPE vocal F0 (08 C2) enters only on its trigger — BP-only recall
   <8/10 on the benchmark → RMVPE before any torch spike; weights fetched
   once, sha256-pinned into the XDG cache, never vendored (361 MB).
   V6 freeze: the trigger was met at P0.7 (note-F1 1/10 FAIL) and the
   dual-source line was productionized (#27: `transcribe_dual_source`),
   but `vocal_led` had no producer yet, so the v1 CLI path transcribes
   with Basic Pitch only (`musso.single` calls `transcribe()`); RMVPE
   remained a caller-driven library path, not a CLI default. Post-v1
   (#157): the starter producer (step 3) supplies `vocal_led`;
   `musso.single` then runs dual-source selection (BP posteriorgram
   kept for stats, note line replaced by the selection; RMVPE absent
   falls back to the BP line). Silent tracks stay BP-only.
   V2 production evidence is consistent with BP-only: note-F1 10/10
   PASS and 48/48 PASS on held-out (#54/#55).
8. **Confidence: 2-D grid** (05 #4), replacing the 1-D ladder and its
   histogram-share gate (row C-21): melody source
   {transcribed | contour | chord-tone} × harmony source
   {fitted | detected | drone} → rung L2 / L1 / L0 (filename suffix +
   sidecar). No speech gate (rap is a core genre). Thresholds are the
   starter block in `musso.analysis` (A6, #22), confirmed as v1 defaults
   at V6 unchanged, versioned in the sidecar. Per-track recall check on
   the rendered loop vs
   the source segment downgrades the rung label on failure (07 §6).
9. **Scheduling.** `SegmentSchedule` is the timeline unit (fields owned by
   I1/#29; includes bus gains {pad, lead, bass, hiss}, `trim_db`,
   `common_db` defaulting 0 — collection fills them, nothing hardcodes
   no-trim). Loop length: `n × unit`, n chosen for total ≥32 s, closest
   to 64 s. The old exactly-64 s rule is superseded (row C-22). Seed =
   `splitmix64(constant_NS, pcm_hash)`, content-derived only, never
   set-derived (08 H3; row C-08). Constant `NS = 0x4D5553534F31`, frozen
   by I1 (#29; `musso.schedule.SEED_NS`).
10. **Collection plan (pure function, no audio).** Camelot-neighbour walk
    (08 H2; row C-09): each next track's target key ∈ {same, relative
    major/minor, ±1 fifth} of the current tail key; shifts are the
    minimal circular shift. Anchor = first expanded input. Ordering =
    greedy nearest-neighbour + 2-opt, anchor fixed at position 0, cost =
    starter weights (row C-13), confirmed at V6. Density: generic-tier
    bells rank-compressed toward the set median (max/min ≤1.8, code
    `musso.plan.GENERIC_DENSITY_MAX_MIN_RATIO`; generic formula applies
    only above 14 notes/unit, `GENERIC_DENSITY_NOTES_PER_UNIT_CAP`);
    hook density preserved (row C-01). Register =
    track's own folded centre (row C-03). Outlier rule: post-transpose
    root-histogram L1 distance > 0.8 (`musso.plan` starter, confirmed
    at V6) → standalone
    loop only, `fits:false` + reason, never in the master. Corrupt/
    unusable inputs: `skipped`/`failed` per C-07. Master needs ≥2 fitted
    tracks, else exit 1 (loops still delivered).
11. **Render.** Core API is a **range render**:
    `render(schedule, state, t0, t1) -> (pcm, state_out)` (08 M1).
    `SynthState` threads wow clock, hiss stream, LP states, pad phases,
    drift phases, bell index. Voice recipes in the Synth section below.
    Collection master = range-render each track's schedule in sequence
    with threaded state; joins at bar boundaries = ordinary 1 s chord
    morphs (mode/key-distance joins add a −6 dB pad dip at midpoint),
    lead/bells gated ≥2 s before a join, gain ramps from schedule gains
    applied pre-crush. Master loop wrap: extend past the end by the seam
    width, blend straddling the loop point, truncate (Synth section).
    Standalone loops = same schedules, state reset per track.
12. **Loudness.** One in-memory meter for both offline and (future) live
    paths (08 H6): K-weighting (2 biquads via `scipy.signal.lfilter`) +
    gated mean-square integrated loudness; true peak =
    `max|resample_poly(x, 4, 1)|`. Validated once against ffmpeg
    `ebur128=peak=true` (±0.2 LU dev test); deviation >0.3 LU on fixtures
    reopens the ffmpeg-as-meter option. Median-relative levelling, trims
    applied **pre-crush**, offline re-render allowed (cheap); hiss bus
    excluded from trim normalisation (fixed relative level). Clamps,
     confirmed at V6: per-track trim ±4 dB, common gain ±6 dB
     (`musso.synth.render.LEVEL_*_MAX_DB`, C3/#49). Single-track bus
     level target (pad+lead/bass bus excl. hiss, R2/#43): −18.0 LUFS
     integrated (`TARGET_I_LUFS`), confirmed at V6 — note this is the
     R2 staging target, not an absolute delivery loudness mandate.
     Production levelling gates (C3/#49): full-set range ≤1.0 LU,
    adjacent ≤1.0 LU, boundary step ≤3 LU over 3 s windows at every
    join. The C-05 ≤1.0 LU per-join reading is measured report-only
    in v1 (V6 waiver, DECISIONS #60; V3/V5 evidence: worst steps
    2.55 LU / 1.83 LU pass ≤3 and fail ≤1 on 5/10 joins). GR rules are
    per-path (row C-04): single-track tanh ceiling only; the
    collection path has no master limiter/tanh (residual true-peak
    excess is folded into `common_db`, DECISIONS #49).
13. **Outputs.** Atomic writes (tmp + `os.replace`), last-writer-wins.
    Manifest = ordered `tracks[]` in play order (the event log is a live-
    mode extension, not MVP): per track input/PCM hashes, sidecar ref,
    segment + rung, source key, transpose, tempo/bar phase (render
    input, C-27), progression, density target, register centre, seed,
    `gain_db = trim_db + common_db`,
    `fits` flag, status/reason (C-07). Freshness: hash mismatch → automatic
    replan/re-analysis with stderr warning; no silent stale render.
14. **Performance gates (testable form).** Reference floor (hardware
    class, not a specific machine): ≥6 cores, ≥16 GiB RAM. *Warm* =
    in-process stage timings excluding imports/JIT; *cold* = fresh
    `musso` process wall time. Gates on
    ≥floor hardware (starter thresholds, `calibration: V4`): warm ≤10 s
    per 5-min track, cold ≤20 s, 10-min track <60 s. Below-floor machines
    record numbers without gating. Process pool 2–4 workers;
    `intra_op_num_threads=1` per worker (08 LOW). V4 (#58) ran these
    gates in record-only mode below the floor class (warm 5-min median
    4.465 s ≤10, cold 5.202 s ≤20, 10-min 5.214 s ≤60; 20-track
    collection recorded with no gate) — thresholds frozen unchanged.

## Synth (renderer spec; musso-owned)

Frozen timbre fingerprints (deviations only via the named fixes):

- **Primitives.** JS-rounding everywhere (`floor(x+0.5)`, never
  bankers rounding); tri4 asymmetric levels kept verbatim
  (`round((4*|frac(ph)−0.5|−1)*7.5)/7.5`); pulse raw
  `frac(ph) < duty ? +1 : −1`, zero-meaned per duty by
  subtracting `(2·duty−1)` (spectrum-transparent fix for DC offset;
  harmonic magnitudes unchanged); bitcrush
  `s = 2^max(1,bits−1) − 0.5`, `js_round(clamp(x,−1,1)·s)/s` (clamp
  before rounding, no dither); phases integrated by cumsum
  for **all** voices (pad and lead/bells — the old bell chirp bug);
  1-pole LP `a = 1−exp(−2π·fc/sr)` with carried state; LFSR exact
  algorithm (`createLfsr`, 15-bit register both modes):
  `reg = seed & 0x7fff || 1`, `acc = 0`, `out = +1`, tap = 1 (mode 15)
  / 6 (mode 7); per sample `acc += max(1,hz)/sr`, then while
  `acc >= 1`: `acc -= 1`, `fb = (reg ^ (reg >> tap)) & 1`,
  `reg = (reg >> 1) | (fb << 14)`, `out = (reg & 1) ? +1 : −1` —
  output sampled AFTER the shift and held between clocks;
  `midiHz = 440·2^((m−69)/12)`. Golden policy: exact primitive vectors
  committed with their generator (06 #8); one Phase-0 full-render
  calibration diff at 22050 Hz before any sample-rate change, then musso
  self-goldens freeze (row C-30).
- **Wow (verbatim).** `1 + 0.0045·sin(2π·0.25t) + 0.0018·sin(2π·1.125t)`
  on all pitches (~±11 cents peak combined).
- **Pad.** Notes from the per-slot progression. V1 voicing is the
  fixed-window triad pinned by S6 (#36, DECISIONS 2026-12-10): root at
  the smallest MIDI ≥45 carrying the slot pitch class (45–56), triad
  intervals by quality family, 7ths from extensions — no DP penalty
  weights exist in the v1 range render (the DP sketched here earlier
  was never implemented; revisit-if: a voicing-DP issue is adopted
  post-v1). Slot timing in the v1 range render tiles the segment span
  over the total slot bars (`_bar_seconds`, #36 musso-cleanup), not
  tempo-derived bar seconds; R1 (#42) stores `tempo_bpm` on the
  schedule, but migrating slot timing to it is not in v1 (revisit-if:
  same post-v1 issue, with a new self-golden). Voice =
  `tri4·0.65 + pulse(0.25)·0.14` (pulse skipped on root), averaged over
  notes, through LP 780 Hz ×0.78. Chord changes crossfade the last
  1.0 s with cos/sin weights; slot length = 1 bar (C1/C-02), old
  seconds-grid superseded.
- **Hook lead (default).** Vinyl lead recipe reused (08 H1): 
  `pulse(duty)·0.56 + tri4·0.22`, attack 8 ms, gated decay
  `tau = max(0.22, dur·0.85)`, release tau 0.075, span dur+0.25 s; echo
  +1.5 steps pulse-only ×0.16 tau 0.14 (echo gating at short IOIs is a
  starter decision — the old bell-echo IOI patch dissolved
  with H1 and does not carry over); through LP
  `2200−300·dutyIdx` dropped toward bed darkness, at bed level, no drums.
  V6 freeze of the S5 musso-cleanup pins (#35): lead `duty = 0.25` (the
  Pad pulse duty reused; `dutyIdx` read as that duty), echo step =
  median IOI of the input notes, and no lead-echo IOI gate is applied
  in v1 (explicit default, not an omission — carried unpinned-waived
  with owner post-v1 calibration; bell echo keeps its ≥0.9 s gate).
  Optional transcribed bassline on the vinyl bass voice
  (`tri4·0.65 + tri4(1.5f)·0.16`, LP 440) under the pad.
- **Bells (generic/L1 tier only).** Ambient bell recipe:
  `tri4·0.7 + pulse(0.125)·0.2`, attack 15 ms, tau 0.42, span 1.8 s, echo
  +0.45 s tri-only ×0.28; LP 1800 Hz ×0.65. Density per C-01.
- **Hiss.** LFSR15 clocked 7500 Hz → LP 2400 ×0.025, one continuous
  stream per render (state-threaded across joins), seeded from the
  schedule seed (05 #16: seed per schedule; derivation pinned by S5/#35
  as `splitmix64(SEED_NS, schedule_seed)`, `musso.synth.voices.hiss_seed`
  — never a shared-fixed seed across tracks; frozen at V6). No added
  dither anywhere (row D-06).
- **Reverb.** Default-OFF spike only (bells-only wet 10–15 %, IOI-gated);
  chorus rejected outright (07 §4, unreversed by 08).
- **Mix chain (order binding).** Pad + lead/bass buses levelled, hiss
  fixed relative → schedule trims → **bitcrush 10-bit once, absolutely
  last** → clamp. Single-track ceiling: gentle tanh only, GR ≤1.5 dB,
  flagged in sidecar (row C-04).
- **Seam (minimal method, 08 M7).** Render `len+xf` samples with states
  running; equal-power blend `tail[len:len+xf]` into `head[0:xf]`;
  truncate to `len`; no tail fade. Note spans wrap modulo the loop.
  Verbatim copying of the old 80 ms post-crush crossfade is FORBIDDEN
  (it ghosts/repeats audio and hides a time jump). Master loop: same
  method straddling the master loop point. Seam gate = HF-delta vs
  internal distribution (C3/V3 tasks), not a click detector alone.
- **Drift/variation.** Periods derived from the actual loop length
  (07 §4), wow/LFSR states continuous — variation never breaks the seam.
  V6 audit correction: only the periods are wired in v1 — LP drift
  k=1 cycle/loop and hiss-gain drift at 2k, pinned by R1 (#42,
  `schedule.DRIFT_CYCLES_PER_LOOP`, `drift_period_samples` /
  `hiss_drift_period_samples`). The ±14 % LP / ±22 % hiss-gain deviation
  amplitudes sketched here earlier are **not applied** by the v1 range
  render (`drift_phase` is carried on `SynthState` but never modulated
  into any bus; effective deviation 0 %), and no deviation-budget
  constant exists in code. Carried post-v1 with owner = first post-v1
  calibration/GUI issue set; revisit-if: a drift-wiring issue is
  adopted, which must refreeze the S11 self-golden (#41).

Rejected synth paths (do not re-litigate without new evidence): source-
audio extraction as renderer, whole-song transcription, exact-melody hard
quantisation, recognizability slider, spin-up/web gains baked into files,
stereo widening as default (row D-04), oversample×4 as default (08 M4 —
22050 foldover is part of the fingerprint until the A/B says otherwise).

## Architecture and stack

Modules (internal; `src/musso/`): `decode` (ffmpeg pipe + PCM hash),
`cache` (XDG content-addressed store `~/.cache/musso/by-pcm-hash/<hash>.json`
+ `(path,size,mtime)` fast index), `sidecar` (sole schema owner; per-stage
version keys — analysis and transcription bump independently), `analysis`
(hand-rolled DSP, pure array-in/dict-out, thread-safe), `transcription`
(lazy, isolated behind `transcribe(pcm, sr) -> notes | None`; failure →
contour fallback, never CLI death), `synth` (pure numpy + lazy
`scipy.signal`), `schedule` (SegmentSchedule + range render), `plan`
(pure collection planning), `loudness` (in-memory meter), `report`
(stderr plan report), `cli` (orchestration only, `main() -> int`).

Sidecar v0 contains only fields the renderer/plan actually read (07 §4);
fields are added on demand. It carries ~50–100/s min/max peaks from decode
(future GUI waveform; 1 Hz energy is too coarse). Schema ownership:
F4/F4b tasks (#12/#13); minimal schema principle is binding here. Analysis
is a pure function callable in a worker process; the audio path never
touches scheduler locks (future live mode).

Stack (binding floor):

- Python `>=3.12,<3.15`, resolved 3.14 (08 LOW: 3.13 is security-only;
  onnxruntime has no cp315 wheel, which validates the `<3.15` bound).
- Runtime deps: numpy, scipy (`scipy.signal` only), onnxruntime +
  vendored Basic Pitch ONNX (0.23 MB, Apache-2.0, sha256-pinned; T2.1/#23
  vendors it and solely writes `THIRD_PARTY.md`). ffmpeg = system
  prerequisite (`--doctor` checks). No torch, no runtime analysis/LUFS
  libraries (rows C-17/C-18), no TensorFlow-class package.
- Packaging: `uv` / `uv tool install --python 3.14` kept (row D-03).
- Future GUI (separate issue set, not this plan): PySide6 only +
  `QAudioSink` producer-thread ring, QML UI (08 M6); preview = range
  render of one schedule (preview ≡ exported audio). Engine stays
  UI-agnostic.
- Determinism: byte-identical given pinned lockfile **and same CPU ISA**
  (08 LOW — ORT kernels differ across ISAs); otherwise within the numeric
  seam/loudness tolerances, never "musically equivalent" without a number.

## Benchmarks and gates

Synthetic fixtures only, generated in-code deterministically (owner
invariant, issue #1): no reference audio, no local corpora, generated
audio never committed. Metric definitions are inherited from 08 C3
(pre-registered thresholds, named metric + threshold per gate; no human
sign-offs block any task):

- Hook-hit: IoU ≥0.5 vs ground-truth hook interval, ≥8/10 fixtures.
- Note pitch-class F1 ≥0.5 on ≥7/10 (mir_eval-style matcher, own
  implementation, onset tol 50 ms, pitch-class only — register is folded).
- BPM within ±2 % (octave = fail) ≥8/10; bar-length error ±2 % ≥8/10.
- RMVPE trigger: BP-only recall <8/10 against the hook gate above →
  RMVPE spike first, before any torch spike (08 C2).
- Seam/loudness/perf gates per C-05, C-14, V-tasks (#53–#60).
- V2 (#54) verdict through the production pipeline
  (`tools/spikes/bench_ref.py`, gates above unchanged): note-F1
  10/10 PASS, BPM/bar 9/10 PASS (drift fixture f10 the only miss),
  hook 0/10 FAIL — the C-11 <32 s whole-file rule yields IoU ≈0.25
  against the 2-bar GT hook, and the A2 search diagnostic finds no
  candidates (hook repeat 3.4–5.8 s < 8 s min run). The hook miss
  was routed to V2c (#56); its spikes recorded no fix (top-3
  salience pick rejected on the oracle bound 0/10, SongFormer
  rejected license-first, beat_this trigger not met at bar 9/10 —
  DECISIONS 2026-12-10 V2c lines), so it remains routed-but-
  unresolved and does not close V2 for V6, which needs a pass or
  an explicit waiver. Tonic exact
  4/10, reported separately with no gate.
- V2b (#55) held-out verdict (`tools/spikes/gen_heldout.py` +
  `tools/spikes/bench_heldout.py`, #54 gates unchanged): 48
  generated fixtures (24 cells ×2 — tempo band × major/minor ×
  sparse/dense × vocal-like/instrumental; seeds 2101–2148, disjoint
  from primary 1101–1110): note-F1 48/48 PASS (BP 0.581–0.945),
  BPM/bar 39/48 PASS exactly at the scaled need (9 misses, all
  instrumental), hook 0/48 FAIL — same C-11 <32 s whole-file cause
  as V2 (IoU 0.250, search diagnostic none), routed to V2c (#56);
  V2b ran (not waived), but the hook pass/waiver is still
  outstanding for V6. Tonic exact 23/48, report-only. BP-on-mix vs
  BP-on-stem A/B: N/A — no separation source adopted.
- V1 (#53, PR #144) synthetic fixture suite: PASS — 13 generated-audio
  machinery tests through the real pipeline stages (silence/<6 s
  refusals, click-track tempo, chord-sequence roots, transcode/retag
  pairs, 32 s+ candidate sanity). Machinery checks only, no quality
  claim (per #53 refs).
- V3 (#57, PR #140) seam/boundary validation on a 640 s fixture master:
  seam (b) 10/10 PASS, seam (a) absolute 1.0 FS ceiling 10/10 PASS,
  C3 boundary ≤3 LU 10/10 PASS; internal-p99 clause 7/10 and hiss-band
  ±1.0 dB 0/10 FAIL as written (hiss measure conflates the designed
  ≥2 s lead gate before joins; pad+hiss-only control passes ±1.0 dB).
  Neighbour-key seam fail rate 2/6 vs same-key 1/4 → the >2× C-09
  signature-revert trigger is NOT met; no revert task created.
- V4 (#58, PR #150) performance gates: PASS in record-only mode below
  the floor class (warm 5-min 4.465 s ≤10 s, cold 5.202 s ≤20 s,
  10-min 5.214 s ≤60 s, all median-of-3; 20-track collection 266.8 s
  recorded, no gate). No gated misses; no fix tasks created.
- V5 (#59, PR #143) long-form check on a 1280 s master: PASS under the
  DECISIONS #59 gate definition — sliding-60s LUFS range 0.165 LU
  (≤2.0), S7 absolute ceilings at every join/wrap (worst (a) 0.117 FS
  vs 1.0, worst (b) −47.13 dBFS vs −40), 5× single-loop renders
  byte-identical. Seam(a) p99 clause, hiss-band ±1 dB and C-05 ≤1.0 LU
  carried report-only (same findings as V3).
- V6 (#60) close-out dispositions, in writing: the hook-hit gate
  (V2 0/10, V2b 0/48, V2c spikes rejected/not-triggered) is WAIVED for
  the v1 freeze — production A2/C-11 behaviour (rank-1, 8 s min-run,
  <32 s whole-file) is unchanged; see the waiver Decision line in
  DECISIONS.md. The V3 residuals (seam(a) internal-p99 clause and the
  hiss-band ±1 dB measure as definitional gates, and C-05 ≤1.0 LU) are
  likewise WAIVED/report-only for v1; the production `seam_metrics`
  definition (both clauses, #37) and the C3 ≤3 LU boundary gate are
  unchanged. Revisit triggers are named on those Decision lines.
- Post-v1 long-form calibration (#158, `tools/spikes/gen_longform.py` +
  `bench_longform.py`): 10 generated ≥32 s fixtures (32 bars, exact
  8-bar hook repeat, seeds 3101–3110) through the production pipeline.
  Hook 4/10 FAIL (need ≥8) — waiver confirmed in substance, but the
  gate is no longer unsatisfiable by construction: where candidates
  exist, rank-1 IoU 0.857–0.991 equals the top-3 oracle (selection
  exonerated); 6/10 yield zero candidates (pulse 3/3 found, sine 0/2,
  harmonic 1/5) even though a probed fixture's hook-diagonal cosine
  (mean 0.949, min 0.852) clears the 0.80 run threshold — the
  bottleneck is candidate-generation filtering/scoring. note-F1 10/10
  PASS, BPM/bar 10/10 PASS, tonic 8/10 report-only. No production
  A2/C-11 change (measurement issue; DECISIONS #158 line).
- V6 non-goals/triggers, frozen for v1 (each row also lives in the
  conflict table): vinyl mode — phase-2 discrete preset only (D-09);
  `beat_this` — spike only if >2/10 fixtures get wrong bar length,
  not triggered at V2 9/10 (D-08, #56); Demucs/RoFormer — no separation
  source adopted in v1, BP-on-stem A/B owed only if one is adopted
  (#55); Essentia — only on a key/perf gate miss, none recorded (D-07);
  SongFormer — rejected license-first, no trial run (#56); mt3 — no
  trigger met, not in v1 runtime (D-07); FLAC >100 MB — implemented
  trigger at ≥100_000_000 bytes alongside WAV, not a deferral (D-01,
  C4/#50); Opus — phase-2 export wrapper only, never default delivery
  (D-02); synth-stereo — gated spike only, mono is the v1 fingerprint
  (D-04); tty prompt on low rung — deferred-no, the future GUI owns
  selection/prompts (D-05); hiss-not-dither — resolved, no TPDF
  anywhere, hiss is the decorrelator (D-06).

## Legal scope (08 M3)

Personal listening use. Outputs are derivative re-performances of the
source compositions (melody, harmony, rhythm); zero source audio avoids
recording rights only, not composition rights. No share/upload/
export-to-third-party features are in scope. Sidecars store transcribed
melodies (derivative data) in the local XDG cache only. Model weights
carry attribution duties: Basic Pitch ONNX Apache-2.0 (`THIRD_PARTY.md`,
T2.1 sole writer); RMVPE fetched to the XDG cache under T2.5 (#27) —
reference code Apache-2.0, weights MIT-tagged — provenance recorded in
`THIRD_PARTY.md`, never vendored.

## Conflict table (every 07 §2 item + superseded terms + deferrals)

`chosen` = current spec value. `historical/superseded` rows are the only
places the banned legacy terms appear as current-rule text; each is
classified. Owners use task IDs from GitHub issues.

| ID | Item | Chosen value (current) | Superseded / historical | Owner |
|---|---|---|---|---|
| C-01 | Generic + hook bell density bands | Generic tier: rank-compressed toward set median, max/min ≤1.8 (`musso.plan.GENERIC_DENSITY_MAX_MIN_RATIO`), generic formula only above 14 notes/unit (`GENERIC_DENSITY_NOTES_PER_UNIT_CAP`); hook density preserved | 5–10/16s (04) vs 6–10/16s (04 notes) — neither frozen | v1 defaults frozen at V6 (#60); caps beyond 14/unit + ratio carried post-v1 (see Appendix unpinned list) |
| C-02 | Slot durations | **Slot = 1 bar** (unit 4 bars, 8 low-confidence); chord changes on bar/half-bar boundaries | 3.0–5.5 s ratio ≤1.8 (03) and 2.5–6.0 s ratio ≤2 mean 3.6–4.4 s (04) — superseded | resolved by 08 C1 |
| C-03 | Register rule | Track's own folded centre | Centroid-rank mapping to 70–74 (04 §Pipeline) — superseded (05 #12) | resolved |
| C-04 | GR / ceiling rules (per path) | Single: tanh ceiling GR ≤1.5 dB flagged (`GR_MAX_DB`, R2/#43 unit-slope recipe). Collection: **no master limiter/tanh** — median-anchored common gain, residual TP≤−1.0 dBTP excess removed by linear safety attenuation folded into `common_db` within the ±6 dB clamp (C3/#49) | One-rule-fits-all readings of any single row — superseded; earlier collection-limiter wording superseded by DECISIONS #49 | frozen at V6 (#60); revisit-if DECISIONS #49 trigger |
| C-05 | Loudness gates | Production (C3): range ≤1.0 LU; adjacent ≤1.0 LU; boundary step ≤3 LU (3 s windows). C-05 ≤1.0 LU per-join step: report-only in v1 (waived as a gate at V6) | Adjacent ≤0.7 LU and 3 s boundary step ≤3 LU (04) — superseded loosened/removed (08 H6) | frozen at V6 (#60); revisit-if DECISIONS #49/#60 trigger |
| C-06 | Collection output filenames | `./<collection>.musso/` dir: `master.wav`, `loops/<stem>.musso[-L1\|-L0].wav`, `manifest.json` inside (C4/#50) | Unspecified (07 §2) — now specified; flat layout + `<collection>.musso.json` name superseded by DECISIONS #50 | resolved by C4 (#50); frozen at V6 |
| C-07 | skipped / failed semantics | `skipped` = refused pre-analysis (too short/silence/corrupt); `failed` = analysis/render error after acceptance; both warn + manifest reason. Master needs ≥2 fitted; `<2 usable` → batch exit 1 (loops still delivered) | Undefined (07 §2); bare "skip+warn" (04 H) — superseded | resolved |
| C-08 | Seed derivation | `splitmix64(NS, pcm_hash)` content-only; set-independent (`NS = 0x4D5553534F31`, I1/#29) | Set-derived shared seed (04 manifest) and file-byte hash identity — superseded (08 H3) | frozen by I1 (#29); confirmed at V6 |
| C-09 | Collection key strategy | Camelot-neighbour walk vs current tail (same / relative / ±1 fifth); shift ≤±3 st typical | Global locked signature + session lock (04 A, 04 FUTURE §5) — superseded (08 H2). Revert trigger: neighbour-key joins fail seam metrics at >2× the same-key rate → signature returns via C1 amendment | resolved; trigger evaluated at V3 (#57): 33 % vs 25 % (V5: 50 % vs 50 %) — NOT met, no revert task; frozen at V6 |
| C-10 | Hardware floor | Reference class: ≥6 cores, ≥16 GiB RAM; warm = in-process excl. imports/JIT; cold = fresh-process wall | Unnamed floor (07 §2) — now defined as a class | resolved; gates V4 |
| C-11 | Refuse duration | Refuse <6 s; <32 s input = whole-file segment | <20 s (03) vs <15–20 s (03 ladder) — superseded (08 M2) | resolved |
| C-12 | Anchor definition | First expanded input in argv order (dirs alpha-sorted inline) | "First input" vs alpha-sort ambiguity (07 §2) — resolved | resolved |
| C-13 | Ordering cost | Starter: `3·keydist + 1.5·|Δdensity|/3 + 0.5·|Δbrightness|`; ΔLUFS excluded at plan time (not yet measured); keydist = Camelot wheel steps (same 0, neighbour/relative 1) | 04 G weights incl. plan-time LUFS and boundary-root terms — superseded starter (05 #12: weights were invented) | v1 default frozen at V6 (#60), uncalibrated starter confirmed unchanged |
| C-14 | Perf gates | Warm ≤10 s / cold ≤20 s per 5-min; 10-min <60 s; median-of-3, hardware class named | Ungated thresholds without floor/definition (07 §2) — superseded | V4 (#58) ran record-only within budget; frozen at V6 |
| C-15 | Transcode invariance wording | PCM-hash identity: retag/re-encode of same decode → same identity/seed; cross-codec transcodes may differ — stated honestly, cache masks per machine | "Byte-identical" without ISA/identity caveats (03) — superseded wording (08 H3/LOW) | resolved |
| C-16 | Signature lock timing | No global lock in either mode: batch = walk at plan; live = walk vs current tail at enqueue | Plan-vote (batch) vs first-track (live) lock (07 §2) — superseded by C-09 | resolved |
| C-17 | Analysis library | **Historical/superseded:** hand-rolled numpy/scipy DSP is the runtime; a dev-parity oracle venv (librosa 1.0.1) may check parity in spikes only (corr ≥0.95 trigger, 06 #2/H5) | "analysis.py (ONLY librosa import)" (03) — superseded (06 #2, 08 H5) | resolved |
| C-18 | Loudness measurement library | **Historical/superseded:** one in-memory meter (K-weighting + 4× true peak), validated vs ffmpeg ebur128 ±0.2 LU | pyloudnorm (05 stack) and ffmpeg-loudnorm-on-file (06 #5) — both superseded (08 H6) | resolved |
| C-19 | Render core API | **Historical/superseded:** range render `render(schedule, state, t0, t1)` | render_blocks block iterator, whole-buffer forbidden (04 FUTURE §1) — superseded (08 M1) | resolved |
| C-20 | Frame-count cap | **Historical/superseded:** 0.5 s aggregated frames (~600 per 5-min track); aggregation cap pinned by A1 at 2400 (`MAX_AGGREGATED_FRAMES`) | 9000-frame adaptive cap (03) — superseded; it conflated STFT frames with aggregated frames (05 #8) | A1 (#14); confirmed at V6 |
| C-21 | Confidence gate + ladder | **Historical/superseded:** 2-D confidence grid → rungs L2/L1/L0 | 0.17 histogram-share gate and 1-D ladder (03) — superseded (05 #4) | thresholds are the A6 starter block (#22), frozen as v1 defaults at V6 (#60) |
| C-22 | Loop length rule | `n × unit` (unit = 4 or 8 bars), total ≥32 s closest to 64 s; collection lengths may differ per track | Exactly 64 s everywhere, multiples of 8 s (04 D) — superseded (08 C1) | resolved |
| C-23 | Hook voice | Vinyl lead recipe (H1); bells only for generic/L1 tier | Transcribed melody on ambient bells with improvised tau patch (03/05 #2) — superseded (08 H1) | resolved; A/B trigger in H1 |
| C-24 | Seam method | Minimal M7 method (extend + equal-power blend + truncate, states running) | 80 ms post-crush crossfadePcm (01/03) — superseded, verbatim copy FORBIDDEN (08 M7) | resolved |
| C-25 | TUI vs GUI | GUI-only future; TUI retired. CLI generate-only; all selection moves to GUI | "future TUI/GUI" (03/04/README) — retired (07 §1) | resolved |
| C-26 | Winner rule | `08 > 07 > 06 > 05 > 04/03 > 01/02` — 07 explicitly ranked above 06 | 07 §1's self-unranked `06 > 05 > 04/03` — fixed here per 08 header | resolved |
| C-27 | Tempo role | First-class render input: bar grid, slot boundaries, unit length | "Tempo diagnostic-only, never a flag" as render-passivity (03/05 #13, 07 §4 drop) — superseded (08 C1) | resolved |
| C-28 | Speech handling | No speech gate; speech-like sources degrade via the 2-D grid, never refused for speechiness | Speech → L0 gate (03 ladder) — superseded (05 #4) | resolved |
| C-29 | Sidecar location/schema | XDG cache by PCM hash, per-stage version keys, v0 = only consumed fields + decode peaks | Beside-source sidecars, single analyzer_version, ~20-field v1 (03/04) — superseded (05 #14, 07 §4) | schema owned F4/F4b |
| C-30 | Sample rate | 22050 mono default until listening A/B; calibration diff must run at 22050 before any flip; 44100 = resample_poly upsample if a player needs it | "REPLACE 22050 with 44100" (07 §3) — superseded premature (08 M4) | S9 decision (#39): 22050 pinned; no resample_poly wrapper in v1 |
| C-31 | Stereo chroma | Mono 22050 decode is the only analysis input; stereo-channel chroma amendment (05 #15) explicitly dropped, not silently (07 §2). Whole-track tonic posterior (the kept half of 05 #15) applies on the mono stream | Stereo chroma pre-mixdown (05 #15) — superseded by 06 mono decode, made explicit here | resolved |
| C-32 | Hook candidate scoring | Distinct-repeat count + section structure; energy dominance and duration-slope penalties dropped; edge candidates kept and flagged (05 #3) | Energy-rank score + slope penalty + first/last-7% exclusion (03 §Pipeline step 2) — superseded (05 #3) | resolved; calibration V2 |
| D-01 | FLAC master | Implemented trigger (C4/#50): `master.flac` (ffmpeg lossless) additionally written iff staged `master.wav` ≥100_000_000 bytes; decision recorded in manifest. WAV always written | — | frozen at V6 (#60); revisit-if DECISIONS #50 trigger |
| D-02 | Opus | Phase-2 export wrapper only; never default delivery (07 §4) | — | trigger phase-2 |
| D-03 | Packaging | `uv tool install --python 3.14` kept; no pipx/AUR/frozen binary in MVP (06 #7) | — | resolved |
| D-04 | Synth stereo | Demoted to spike (decorrelated hiss + slight bell pan, mono-compat check); mono default fingerprint (07 §3) | — | spike, gated |
| D-05 | tty prompt on low rung | Deferred to GUI; default NO in CLI. User decision needed before any CLI prompt (07 §6) | Optional tty prompt (07 §6 proposal) — deferred-no | GUI issue set |
| D-06 | Dither | **Hiss-not-dither:** no TPDF anywhere; hiss (several LSB rms at 10-bit) is the decorrelator; truncation-tones trigger adds hiss, not dither (08 M5) | "+1-LSB TPDF dither" (05 #11) — superseded | resolved |
| D-07 | RMVPE / Demucs / RoFormer / Essentia / SongFormer / mt3 spikes | RMVPE: trigger met at P0.7, productionized (#27) as a caller-driven library path; not wired into the v1 CLI (BP-only there, no `vocal_led` producer) — post-v1 (#157): starter producer wired, dual-source selection + A2b term fire only when it fires (DECISIONS #157 line). SongFormer: REJECTED license-first, no trial (#56). Demucs/RoFormer: no separation source adopted; stem A/B owed only if one is adopted (#55). Essentia: only on key/perf gate miss — none recorded. mt3: no trigger met. None are v1 CLI defaults beyond the RMVPE library path | — | frozen at V6 (#60); triggers per row above |
| D-08 | beat_this | Spike only if >2/10 fixtures get wrong bar length (08 C1); torch tax otherwise unjustified. V2c disposition (#56): NOT TRIGGERED (bar 9/10 PASS) | — | trigger recorded at V6 (#60); revisit-if a benchmark shows >2/10 wrong bar length |
| D-09 | Vinyl mode | Phase-2 discrete preset (9-bit crush, its wow), no extraction rendering, no recognizability slider (03 phase order, kept) | — | phase-2 |

## Appendix: Camelot wheel (P0.1-owned; consumed by C1/#47)

12 positions around the circle of fifths, numbered by major tonic
starting at C = 1. Each position holds one major key and its relative
minor (pitch-class set identical). Neighbourhood (C-09): same key,
relative (same position, other mode), or ±1 position (fifth) same mode
are admissible targets; `keydist` = wheel steps (same 0,
neighbour/relative 1). Shift between keys = minimal circular
pitch-class difference of the tonics, range −6..+5 st by construction
of the formula — neighbour targets never need the full range.

| Pos | Major tonic (pc) | Relative minor (pc) |
|---|---|---|
| 1 | C (0) | A minor (9) |
| 2 | G (7) | E minor (4) |
| 3 | D (2) | B minor (11) |
| 4 | A (9) | F# minor (6) |
| 5 | E (4) | C# minor (1) |
| 6 | B (11) | G# minor (8) |
| 7 | F# (6) | Eb/D# minor (3) |
| 8 | C#/Db (1) | Bb/A# minor (10) |
| 9 | G#/Ab (8) | F minor (5) |
| 10 | D#/Eb (3) | C minor (0) |
| 11 | A#/Bb (10) | G minor (7) |
| 12 | F (5) | D minor (2) |

## Appendix: Constants (P0.8 inventory)

Inventory plus V6 freeze record. Every row: value | source | calibration
owner. `starter` = numeric value exists but no benchmark evidence yet;
`frozen` = recipe/model-derived, changes only via a named Decision;
`unpinned` = no numeric value exists anywhere yet — the named owner must
pin it before use, never invent it mid-task. V6 (#60) audited every row
against the code constants: starter pins are confirmed unchanged as the
v1 defaults (V2–V5 measured them and moved none), `V2/V6` owners below
read as "frozen at V6; revisit only via a post-v1 calibration issue +
Decision". Rows corrected at V6 to match governing Decisions/code are
marked in their Value text. Superseded historical values in the conflict
table (C-02 slot seconds, C-20 9000-frame cap, C-21 0.17 histogram gate)
are not re-inventoried as live constants.

### A1–A3: decode-facing analysis

| Constant | Value | Source | Calibration owner |
|---|---|---|---|
| Analysis sample rate | 22050 Hz, mono (synth SR parameterised separately, S4b) | DESIGN §1/§2; #14, #34 | V2/V6 |
| Refuse duration (decode) | refuse inputs <6 s (`musso.decode.MIN_DURATION_S = 6.0`), exit 1 / `skipped` | #46; DESIGN C-11 | frozen |
| Silence gate (decode) | pre-decode RMS gate: refuse near-digital silence at <−60 dBFS (`musso.decode.SILENCE_RMS_DBFS`), exit 1 / `skipped` | #46 (V1 suite #53); DESIGN §1 | frozen at V6 (#60) |
| STFT call | `scipy.signal.stft(pcm, fs=22050, window="hann", nperseg=4096, noverlap=3072, boundary=None, padded=False)` (hop 1024) — frozen recipe | #14 exact call; DESIGN §2 | V6 |
| Chroma mapping | sum magnitude over bins mapped MIDI 21–108 → pitch class, per-frame L2-normalised, output UNMAPPED pc bins (tuning applied in A5) — frozen | #14 | V6 |
| Aggregation | mean over frames → 0.5 s frames; cap 2400 aggregated frames (`MAX_AGGREGATED_FRAMES`) by growing the aggregation window for very long files, logged — starter cap confirmed at V6 | #14; DESIGN C-20 | frozen at V6 (#60) |
| Spectral flatness | geometric/arithmetic mean of power over 50–8000 Hz, diagnostic only (not a penalty until calibrated) | #14 | V2/V6 |
| Spectral centroid | magnitude-weighted mean freq per frame, averaged over candidate window → sidecar `segments.centroid_hz` | #14 | V2/V6 |
| A1 acceptance gates | argmax pc correct ≥95% of 0.5 s frames; 5-min fixture stage wall-time median-of-3 <2 s (record-only below hardware floor) — test gates | #14 | V2 |
| A1b parity trigger | corr ≥0.95 chroma vs librosa 1.0.1 → hand-rolled confirmed; <0.95 → fallback-extra task; hand-rolled DSP >~300 lines → re-evaluate — dev-only triggers | #15; DESIGN C-17 | V6 |
| Tuning estimate | median over strong peaks (top-5 per frame, 100–2000 Hz, frames flatness <0.3) of signed distance to nearest semitone grid → `tuning_cents` — starter | #17 | V2/V6 |
| Tuning peak strength | peaks ≥0.1× the frame's strongest peak (excludes ~−31 dB Hann sidelobe maxima that would poison the median on pure tones) — starter | #17 | V2/V6 |
| Whole-track tonic | duration-weighted PC histogram from A1 aggregated (unmapped) chroma correlated against the 24 KS templates (appendix below); top-2 + margin stored under sidecar `tonic` — frozen templates, starter estimator | #17 | V2/V6 |
| Tuning acceptance | detuned +40c fixture → estimate within ±15c — test gate | #17 | V2 |

### A2/A2b: segment candidates

| Constant | Value | Source | Calibration owner |
|---|---|---|---|
| Recurrence threshold | cosine self-similarity diagonal runs at 0.80 — starter | #16 | V2/V6 |
| Lag window | 4–64 aggregated frames (2–32 s) — starter | #16 | V2/V6 |
| Min run / max candidate | min run 16 frames (8 s); max candidate 32 s; segment range 8–32 s — starter | #16; DESIGN §3 | V2/V6 |
| Candidate score | distinct-repeat count (run starts ≥16 s apart) × min(duration, 32 s) — starter | #16 | V2/V6 |
| Edge zone | first/last 7% of track kept, flagged `edge:true` — starter | #16; DESIGN C-32 | V2/V6 |
| NMS radius | ≥ candidate length/2 — starter | #16 | V2/V6 |
| Candidates kept | top-3 stored in sidecar; rank-1 chosen by default; files <32 s = whole file, no search — frozen policy | #16; DESIGN §2–3 | V6 |
| Pure-loop ambiguity gate | top1/top2 score ratio ≥0.8 asserted on identical-4-bar loop (sim matrix ≤2400²) — test gate | #16 | V2 |
| Vocal term weight (A2b) | 1.0 added to candidate score — starter, CONDITIONAL on P0.5 Decision = adopt RMVPE | #21 | V2/V6 |
| Vocal-led producer band (#157) | median p2/p1 spectral-peak ratio (top-2 peaks, 100–2000 Hz, every 16th STFT frame) in [0.25, 0.55] → fired; synthetic calibration: harmonic 0.38–0.45, sine ≤0.12, pulse ≥0.69 (10/10 vocal-like fired, 0/10 instrumental across P0.2 + longform) — starter, post-v1 | #157 | post-v1 calibration; revisit-if real-track evidence |

### A4/A4b: tempo + bar grid

| Constant | Value | Source | Calibration owner |
|---|---|---|---|
| Onset envelope | sum over bins of positive (half-wave-rectified) diffs of log-magnitude from A1 STFT — frozen definition | #18 | V6 |
| Tempo search range | autocorrelation lags 60–200 bpm; octave fold prefers 70–180 bpm, weighted by autocorr peak, tie-break closer to 100 bpm; alternates stored — starter | #18 | V2/V6 |
| Unit bars | 4 bars (8 when tempo confidence low); no-periodicity fallback nominal 100 bpm, 4-bar unit, low-confidence flag — starter | #18; DESIGN §6 | V2/V6 |
| Tempo refinement | octave family of the autocorr seed refined sub-frame by maximising the folded beat profile over ±4% (0.1 bpm grid, parabolic); quality = folded score × max(interpolated autocorr, 0); near-ties (5%) prefer 70–180, then toward 100 bpm — starter | #18 | V2/V6 |
| Confidence thresholds | seed autocorr <0.20 → no-periodicity fallback; chosen-tempo autocorr <0.30 → low confidence (8-bar unit); confidence = interpolated autocorr at chosen tempo — starter | #18 | V2/V6 |
| Bar phase | argmax of onset envelope folded at bar period → `bar_phase_s` — frozen definition | #18 | V6 |
| A4 acceptance gates | tempo ±2%, phase within 10% of a bar — test gates | #18 | V2 |
| A4b refinement rule | agree with A4 within 2% → keep A4 phase; disagree with stronger periodicity → replace tempo/unit, recompute phase from note onsets — starter | #20 | V2/V6 |
| beat_this trigger | spike only if >2/10 benchmark fixtures get wrong bar length | #18; DESIGN D-08 | V2 |

### A5/A6: segment stats + confidence grid

| Constant | Value | Source | Calibration owner |
|---|---|---|---|
| PC histogram resolution | 3 bins/semitone → pitch class (BP posteriorgram bins) — frozen (model shape) | #19; T2.2 dumps shapes | V6 |
| Bass-root hints | lowest salient pitch per half-bar, Viterbi-smoothed; R1 merges half-bar hints → bar slots — frozen structure | #19; DESIGN §4–5 | V6 |
| Preset progressions (transition prior only) | minor [1,6,3,7], major [6,4,1,5], Andalusian [1,♭7,♭6,5] (scale degrees) | #19 | V2/V6 |
| Transition prior matrix | same-root 0.6 / diatonic neighbour 0.3 / other 0.1 — starter | #19 (P0.8 owns) | V2/V6 |
| Chromatic override margin | bass salience margin >0.15 overrides prior — starter | #19 (P0.8 owns) | V2/V6 |
| Bassline extraction | lowest salient BP notes (salience ≥0.5× slot max, `BASS_SALIENCE_REL_THRESHOLD` code pin) sustained ≥0.5 bar per slot → bassline notes or None | #19 | V2/V6 |
| A5 acceptance gate | synthetic Am–F–C–G → roots correct ≥3/4 slots — test gate | #19 | V2 |
| Confidence grid mapping | 9-cell table frozen: transcribed+fitted→L2, transcribed+detected→L2, transcribed+drone→L1, contour+fitted→L2, contour+detected→L2, contour+drone→L1, chord-tone+fitted→L1, chord-tone+detected→L1, chord-tone+drone→L0; filename L2 no suffix, L1 `-L1`, L0 `-L0` — frozen (V6 may re-tune thresholds, not remap cells, without a Decision) | #22; DESIGN C-21 | V6 |
| Grid thresholds | starter constants in `musso.analysis` A6 section (one block), confirmed as v1 defaults at V6 unchanged: melody transcribed ≥0.50, contour voiced ≥0.30, tonic fitted ≥0.15 / detected ≥0.05, bass agreement fitted ≥0.75 / detected ≥0.50, tuning flag \|cents\| ≥25, tempo flag <0.30 | #22; DESIGN §8 | frozen at V6 (#60) |
| Speech-like test spec | IOI pattern 80–180 ms with clear pitch classes on a beat grid must not auto-L0 — test fixture only, not a runtime gate | #22 acceptance | V2 |

### T2.x: transcription (Basic Pitch) + RMVPE conditionals

| Constant | Value | Source | Calibration owner |
|---|---|---|---|
| Vendored model | `nmp.onnx` 0.23 MB, sha256 `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec` — frozen | #23; wheel 0.4.0 member (sha verified identical) | V6 |
| BP audio window | 2 s windows; `AUDIO_N_SAMPLES` 43844 @22050 (22050×2 − 256), 3840-sample leading pad (overlap/2) — frozen (model/wheel) | wheel `constants.py:36,45`, `inference.py:232` (basic-pitch 0.4.0) | V6 |
| BP constants | `FFT_HOP` 256, `ANNOTATIONS_FPS` 86 (22050//256), notes bins 1/semitone ×88, contour bins 3/semitone ×88, base frequency 27.5 Hz — frozen (model) | wheel `constants.py:22–45` | V6 |
| BP window overlap | 30 frames = 7680 samples, hop 36164, unwrap trims 15 frames per edge — frozen (wheel) | wheel `inference.py:255,286–289` | V6 |
| BP onset threshold | 0.5 — frozen wheel default | wheel `inference.py:417` (also :500 `predict2` path) | V6 |
| BP frame threshold | 0.3 — frozen wheel default | wheel `inference.py:418` | V6 |
| BP minimum note length | 127.70 ms (= 11 frames at 86 fps) — frozen wheel default | wheel `inference.py:419,452` | V6 |
| BP melodia trick | `True` (wheel `predict` default) — pinned by T2.2/#24 as `MELODIA_TRICK = True` in `musso.transcription` (P0.7 spike glue did NOT use it; production does) | wheel `inference.py:423`; #24 | frozen (wheel default) |
| ORT threads | `intra_op_num_threads` 1 (worker and CLI) — frozen policy | #24; DESIGN §14 | V6 |
| T2.2 acceptance recall | ≥90% pitch-class recall on generated-note fixture (onset ±50 ms); below → recorded-recall + blocked-spike, never threshold-tuned — test gate | #24 | V2 |
| Lead register fold band | whole-line transpose ONCE into MIDI 69–79 (`LEAD_BAND_LOW/HIGH_MIDI`), minimising total movement; per-note folding forbidden — starter band confirmed at V6 | #25; DESIGN §7 | frozen at V6 (#60) |
| Min-gap rule | `max(0.03, 0.3 × median IOI)` seconds, NO upper cap (old 0.35 s cap banned) — starter | #25 | V2/V6 |
| T2.3 acceptance | fast 16ths @140 bpm: ≥80% notes kept — test gate | #25 | V2 |
| T2.4 golden tolerance | onset ±50 ms, pitch EXACT, count abs diff ≤ max(1, ceil(0.10 × golden_count)) — test tolerance, frozen | #26 | V6 |
| Melody confidence formula | duration-weighted mean note conf × line-coverage (notes time / segment time) × dominant-line share — starter formula, definitions pinned in `transcription.melody_confidence` docstring (mean/share over dominant line vs all notes; coverage = dominant union time clipped to segment); no further numeric constants pinned, grid thresholds frozen at V6 (#60) | #28 | frozen at V6 (#60) |
| Contour persistence | f0 per frame rounded to 1 decimal Hz + voiced flag (~86 fps × 32 s ≈ 2.8k values) — frozen format | #28 | V6 |
| Contour voiced rule | frame voiced iff BP posteriorgram frame max ≥ `CONTOUR_VOICED_THRESHOLD` = wheel `FRAME_THRESHOLD` 0.3 (`inference.py:418` scale borrowed for contour head) — starter, rationale in `transcription.contour_to_sidecar` | #28 | V2/V6 |
| RMVPE spike segmentation (P0.5) | split at pitch jumps ≥0.7 st, min note dur 80 ms, median-filter half-width 2 (`RMVPE_MEDIAN_HALF_WIDTH`, pinned at productionization) — starter pins confirmed at V6 | #6, #27 | frozen at V6 (#60) |
| RMVPE weights (P0.5/T2.5) | 361688443 bytes to XDG cache `~/.cache/musso/models/rmvpe.onnx`, NEVER repo; sha256 `5370e71a…660fd` (full value in `musso.transcription.RMVPE_MODEL_SHA256` + THIRD_PARTY.md), source HF `lj1995/VoiceConversionWebUI` — frozen path; trigger met (#6), productionized (#27), not CLI-wired in v1 (see §7) | #6, #27 | frozen |
| RMVPE trigger | BP-only hook recall <ceil(0.8n) OR note-F1 gate fails on P0.7/P0.2 fixtures; P0.7 result: hook 9/10 PASS, note-F1 1/10 FAIL → trigger MET | #6; PR #66 (P0.7) | V6 |
| T2.5 promotion gates | hook IoU≥0.5 ≥ceil(0.8n); pitch-class F1≥0.5 ≥ceil(0.7n); BPM ±2% ≥ceil(0.8n); bar ±2%; vocal-like fixture recall ≥80% pitch-class (onset ±50 ms) — test gates, CONDITIONAL | #27 | V2 |

### S1–S4b: synth primitives (frozen recipes)

| Constant | Value | Source | Calibration owner |
|---|---|---|---|
| js_round | `floor(x + 0.5)` everywhere, never bankers rounding — frozen | DESIGN Synth; #30 | V6 |
| tri4 | `round((4·\|frac(ph)−0.5\| − 1)·7.5)/7.5` (asymmetric levels, 8/7.5 max) — frozen verbatim | DESIGN Synth; #30, #5 goldens | V6 |
| Pulse | raw `frac(ph) < duty ? +1 : −1`, zero-meaned by subtracting `(2·duty − 1)` — frozen | DESIGN Synth; #30 | V6 |
| Bitcrush | `s = 2^max(1,bits−1) − 0.5`, `js_round(clamp(x,−1,1)·s)/s`, clamp before rounding, no dither; delivery 10-bit, applied once, absolutely last — frozen | DESIGN Synth; #30 | V6 |
| midiHz | `440 · 2^((m−69)/12)` — frozen | DESIGN Synth; #30 | V6 |
| expDecay | envelope primitive per P0.4 golden vectors (`tools/golden_gen.py`) — frozen | #30, #5 | V6 |
| 1-pole LP | `a = 1 − exp(−2π·fc/sr)`, state carried — frozen | DESIGN Synth; #32 | V6 |
| Phase integration | cumsum for ALL voices; wow-modulated phases in float64 from absolute sample indices (range-split invariant) — frozen | #33; DESIGN Synth | V6 |
| LFSR | 15-bit register both modes; `reg = seed & 0x7fff \|\| 1`; tap bit 1 (mode 15) / bit 6 (mode 7); feedback into bit 14; output sampled AFTER shift, held between clocks; init `out = +1`, `acc = 0` — frozen verbatim | DESIGN Synth; #31, #5 goldens | V6 |
| LFSR golden vectors (test) | clocked 7500 Hz @22050 seed 7331; 3800 Hz @22050 seed 3133+126 — test inputs | #31 | V6 |
| Wow | `1 + 0.0045·sin(2π·0.25t) + 0.0018·sin(2π·1.125t)` (~±11 cents peak combined), 8 s period — frozen verbatim | DESIGN Synth; #33 | V6 |
| Phase/LP test tolerances | integrated-phase closed-form atol 1e-7 cycles; LP step response vs analytic atol 1e-12 — test tolerances | #33, #32 | V6 |
| Render SR default | 22050 default everywhere; 44100 must render mechanically (S4b parameterisation; ship decision S9 (#39): 22050) | #34, #39; DESIGN C-30 | V6 |

### S5: voices (frozen timbre recipes)

| Constant | Value | Source | Calibration owner |
|---|---|---|---|
| Pad voicing | **V6 correction to code/#36:** fixed-window triad — root = smallest MIDI ≥45 with the slot pc (45–56), quality-family intervals, extensions for 7ths (`_slot_chord_midis`). No DP / penalty weights in v1 (the DP recipe sketched in earlier text was never implemented) | #36 (DECISIONS); #35 | frozen at V6 (#60) as implemented |
| Pad voice | `tri4·0.65 + pulse(0.25)·0.14` (pulse skipped on root), averaged over notes, LP 780 Hz ×0.78; chord crossfade last 1.0 s, cos/sin weights; phases advance only while weight >0.001 — frozen | DESIGN Synth; #35 | V6 |
| Lead voice (hook) | `pulse(duty)·0.56 + tri4·0.22`; attack 8 ms; gated decay `tau = max(0.22, dur·0.85)`; release tau 0.075; span dur+0.25 s; echo +1.5 steps pulse-only ×0.16 tau 0.14; LP `(2200 − 300·dutyIdx)` ×0.6 scaled by `lead_darkness` — frozen. V6 pins for the formerly unpinned choices (#35 musso-cleanup): `duty = dutyIdx = 0.25`, echo step = median IOI, and **no lead-echo IOI gate in v1** (explicit waived default; owner post-v1 calibration) | DESIGN Synth Hook lead; #35 | frozen at V6 (#60) except lead-echo IOI gate (carried, see unpinned list) |
| Lead darkness | schedule field ∈ [0.3..1.0] (declared 0..1 in I1), default 0.6; A/B at {0.4, 0.6, 1.0} numeric table; V6 confirms default — starter | #35; #29 | V6 |
| Bass voice | `tri4·0.65 + tri4(1.5f)·0.16`, LP 440 Hz — frozen | DESIGN Synth; #35 | V6 |
| Bell voice (generic/L1 only) | `tri4·0.7 + pulse(0.125)·0.2`; attack 15 ms; tau 0.42; span 1.8 s; echo +0.45 s tri-only ×0.28; LP 1800 Hz ×0.65; echo suppressed when IOI <0.9 s — frozen | DESIGN Synth Bells; #35 | V6 |
| Hiss bus | LFSR15 @7500 Hz → LP 2400 Hz ×0.025, one continuous state-threaded stream per render, seeded `splitmix64(SEED_NS, schedule_seed)` (#35 pin, `hiss_seed`); never shared-fixed 7331 across tracks | DESIGN Synth Hiss; #35 | frozen at V6 (#60) |
| Voice acceptance | isolated voice: no NaN, peak <1.0 pre-crush; RMS rel. error ≤1% and peak abs diff ≤1e-3 vs `voice_refs.json` — test gates | #35 | V2 |

### S6–S11: range render, seam, loudness meter core, SR/reverb/calibration

| Constant | Value | Source | Calibration owner |
|---|---|---|---|
| Range-render core | `render_range(schedule, state, t0, t1)` in seconds by absolute sample indices; `finalize()` = bitcrush-10 + clamp only; hiss=0 via `gain_overrides` is the single bus-measurement mechanism — frozen | #36; DESIGN §11, C-19 | V6 |
| Seam width xf | 80 ms extend-and-blend (equal-power `tail[len:len+xf]` into `head[0:xf]`, truncate, no tail fade) — starter; verbatim 80 ms post-crush crossfade FORBIDDEN | #37; DESIGN Synth Seam, C-24 | V2/V6 |
| Seam metric window | wrap window ±50 ms; internal windows = non-overlapping 100 ms windows of same render excluding seam window — frozen definition | #37 | V6 |
| Seam ceiling (a) | max \|2nd difference\| ≤ internal-window 99th pct AND ≤1.0 FS (absolute ceiling) — starter | #37 (P0.8 owns) | V2/V6 |
| Seam ceiling (b) | 5–10 kHz band RMS (FFT of wrap window) ≤ internal 99th pct AND ≤−40 dBFS — starter; dedicated alias gate at same −40 dB in S9 | #37 (P0.8 owns); #39 | V2/V6 |
| BS.1770 K-weighting | shelf + high-pass biquads, coefficients COMPUTED per-sr from BS.1770 formulas (recipes below), never copied 48 k tables — frozen formulas | #38; DESIGN §12 | V6 |
| BS.1770 gating | 400 ms blocks, 75% overlap (100 ms hop), absolute gate −70 LUFS, relative gate −10 LU (two-stage), offset −0.691, mono channel weight 1.0 — frozen standard | #38; BS.1770-4 | V6 |
| True peak | `max\|resample_poly(x, 4, 1)\|` — frozen definition | #38; DESIGN §12 | V6 |
| Loudness analytic gate | −20 dBFS 1 kHz sine → ≈−23 LUFS ±0.3 LU — test gate | #38 | V2 |
| ffmpeg cross-check | integrated ±0.2 LU / true-peak ±0.3 dB vs `ebur128=peak=true`; deviation >0.3 LU on fixtures reopens ffmpeg-as-meter Decision — starter tolerances | #38; DESIGN §12 | V2/V6 |
| GR definition | tanh-ceiling gain reduction = (peak dBFS before waveshaper − after), reported per render — frozen definition | #38 | V6 |
| GR ceilings | single-track tanh GR ≤1.5 dB (flagged). Collection: no master limiter/tanh — residual TP excess attenuates linearly folded into `common_db` (C3/#49); standalone loops keep the R2 tanh path only. **V6 correction:** earlier collection-limiter wording superseded by DECISIONS #49 | DESIGN C-04; #43, #49 | frozen at V6 (#60) |
| SR decision rule (S9) | ship SR flips from 22050 only if a numeric gate (alias ≤−40 dB, seam, wall-time median-of-3) FAILS at 22050 while passing at 44100; S11 calibration at 22050 first — frozen rule; #39 outcome: no flip, 22050 pinned | #39; DESIGN C-30 | V6 |
| Reverb spike (S10) | Freeverb-style 8 combs + 4 allpasses, bells/lead only; wet ≤15%, schedule default 0.0; IOI-gated (scaled down <0.9 s); cyclic pre-roll ≤−20 dB rel. direct onset — starter spike bounds, default OFF | #40; DESIGN Synth Reverb | V2/V6 |
| Calibration diff (S11) | fixture render @22050 twice → byte-identical int16; self-golden sha256 frozen — frozen procedure | #41 | V6 |

BS.1770-4 K-weighting coefficient recipes (S8 computes these at the render
sr; the normalised form `[b0,b1,b2]`, `[1,a1,a2]` applied via
`scipy.signal.lfilter`). Shelf (pre-filter): `fc = 1681.974450955533` Hz,
`Q = 0.7071752369554196`, `G = 3.99984385397` dB; `K = tan(π·fc/sr)`,
`Vh = 10^(G/20)`, `Vb = Vh^0.499666774155`;
`a0 = 1 + K/Q + K²`; `b0 = (Vh + Vb·K/Q + K²)/a0`, `b1 = 2(K² − Vh)/a0`,
`b2 = (Vh − Vb·K/Q + K²)/a0`, `a1 = 2(K² − 1)/a0`, `a2 = (1 − K/Q + K²)/a0`.
High-pass (RLB): `fc = 38.13547087602444` Hz, `Q = 0.5003270373238773`;
`K = tan(π·fc/sr)`; `b = (1, −2, 1)/a0`, `a1 = 2(K² − 1)/a0`,
`a2 = (1 − K/Q + K²)/a0` with `a0 = 1 + K/Q + K²`. Integrated loudness:
per 400 ms block `z_j` = weight-1.0 mean square (post K-weighting); keep
blocks above −70 LUFS absolute gate, then above (ungated mean −10 LU)
relative gate; `L = −0.691 + 10·log10(mean of kept z_j)`.

### I1/R1–R4: schedule + single-track render

| Constant | Value | Source | Calibration owner |
|---|---|---|---|
| Seed splitmix NS | `NS = 0x4D5553534F31`; `seed = splitmix64(NS, first-8-bytes-LE of sha256(pcm_hash bytes))` — frozen here (supersedes DESIGN §9/C-08 `TBD:P0.8` wording) | #29 (frozen HERE) | V6 |
| Schedule gains defaults | `trim_db`, `common_db` default 0 (collection fills them); `reverb_wet` default 0.0; `lead_darkness` 0..1 (S5 narrows); `transpose_st` 0 single-track — frozen fields | #29; DESIGN §9/§11 | V6 |
| Loop length | `n × unit` (unit 4 or 8 bars), total ≥32 s, closest to 64 s — frozen rule | #42; DESIGN C-22 | V6 |
| Register centre | median MIDI of folded melody (A3 tonic register fallback) — frozen definition | #42; DESIGN C-03 | V6 |
| Breath gap | last IOI gap of phrase reused at unit boundary — frozen rule | #42 | V6 |
| Drift periods | derived from actual loop length, integer cycles: LP drift k cycles/loop, hiss 2k; k=1 pinned starter by R1 (#42, schedule.DRIFT_CYCLES_PER_LOOP) | #42; DESIGN Synth Drift | V2/V6 |
| Deviation budget | — NOT WIRED in v1 (V6 audit): periods frozen (LP k=1 cycle/loop, hiss 2k, #42), but the ±14 %/±22 % amplitudes are never applied by the range render (effective 0 %); no code constant exists. Carried post-v1, owner = first post-v1 calibration/GUI issue set; wiring requires a new S11 self-golden | DESIGN Synth Drift; #42 | carried (waived for v1, DECISIONS #60) |
| TARGET_I_LUFS | −18.0 LUFS integrated, pad+lead/bass bus EXCLUDING hiss — starter | #43 (P0.8 owns tuning) | V2/V6 |
| Hiss relative level | fixed −30 dB re bus RMS (schedule hiss gain default) — starter | #43 | V2/V6 |
| True-peak anchor | TP ≤−1.0 dBTP post-finalize — starter | #43; #49 | V2/V6 |
| R2 acceptance tolerances | bus-excl-hiss within ±0.5 LU of TARGET_I_LUFS; post-crush re-measure within ±0.7 LU; GR >1.5 dB = fail → attenuate — test gates | #43 | V2 |
| Recall check (R2b) | render-vs-source pitch-class F1 (onset ±50 ms, loop-local) <0.5 on present notes → rung label downgraded one step — starter threshold | #44 | V2/V6 |
| Generic-tier bells (R3) | density from slot-energy quota, gaps ≥1.5 s, amps rank-clamped; quota pinned starter by R3 (#45, `musso.schedule`): per unit `js_round(0.4/s × unit_s × mean(e/max e))` capped at `floor(unit_s/1.5)`, highest-energy slots win, amps `0.35 + 0.65×(e/max e)` (note confidence), register floor MIDI 72; contour rung lead thinned to top-0.5 by salience (`musso.schedule.CONTOUR_THIN_KEEP_FRACTION`) | #45 | V2/V6 |
| Refuse duration (R4) | refuse inputs <6 s / silent / corrupt, exit 1; <32 s = whole-file segment | #46; DESIGN C-11 | V6 |
| Cache-hit gate (R4) | rerun median-of-3 wall-time <10% of cold median-of-3 on same 30 s fixture (record-only below floor) — test gate | #46 | V2 |

### C1–C6: collection

| Constant | Value | Source | Calibration owner |
|---|---|---|---|
| Camelot wheel | 24-entry table in Appendix: Camelot wheel below (target key ∈ {same, relative major/minor, ±1 fifth} of current tail) — frozen table | DESIGN Appendix; C-09 | V6 |
| keydist | same 0, neighbour/relative 1, else 12 (wheel steps) — frozen | #47; DESIGN Appendix | V6 |
| Transpose shift formula | `((target_pc − current_pc + 6) mod 12) − 6`, range −6..+5 st; constructed-case acceptance ≤3 st — frozen formula | #47 | V6 |
| Ordering cost | `3·keydist + 1.5·\|Δdensity\|/3 + 0.5·Δbrightness\|` (ΔLUFS excluded at plan time) — starter, uncalibrated | #47; DESIGN C-13 | V2/V6 |
| Density compression | generic tier rank-compressed toward set median, max/min ≤1.8; hook density preserved; generic formula applies only above 14 notes/unit — starter cap | #47; DESIGN C-01 | V2/V6 |
| Density extreme caps | — unpinned beyond the 14 notes/unit cap and ≤1.8 ratio; carried post-v1 (no v1 code path consumes values beyond those two caps) | DESIGN C-01 | post-v1 calibration (owner/trigger in unpinned list below) |
| Outlier rule | post-transpose root-histogram L1 distance >0.8 → standalone-only (`fits:false` + reason) — starter | #47; DESIGN §10 | V2/V6 |
| Join treatment (C2) | joins at bar boundaries; chord morph 1 s (same-key); mode/key-distance joins add −6 dB pad dip at midpoint; lead/bells gated ≥2 s before a join; gain ramps pre-crush — starter | #48; DESIGN §11 | V2/V6 |
| Chord-morph duration at joins | 1 s pinned by C2 (`JOIN_MORPH_S = PAD_MORPH_S = 1.0`, appended next-track slot reusing the ordinary pad morph) | #48; DESIGN §11 | frozen at V6 (#60) |
| Levelling trims (C3) | per-track trim `clamp(median − I_i, ±4 dB)`; common gain `clamp(−1 − medianTP, ±6 dB)` — starter clamps | #49; DESIGN §12 | V2/V6 |
| Levelling gates (C3) | adjacent per-track diffs ≤1.0 LU; full-set range ≤1.0 LU; boundary step (LUFS over [join−3 s, join] vs [join, join+3 s]) ≤3 LU at every join — production gates, frozen at V6. C-05 ≤1.0 LU per-join reading: report-only in v1 (reconciled at V6 as waived gate, DECISIONS #60; evidence #57/#59 worst steps 2.55/1.83 LU) | #49; DESIGN C-05 | frozen at V6 (#60) |
| FLAC trigger (C4) | if staged `master.wav` ≥100_000_000 bytes, ALSO write `master.flac` (ffmpeg lossless); WAV always written; decision in manifest | #50; DESIGN D-01 | frozen |
| Manifest gain | `gain_db = trim_db + common_db` — frozen definition | #50; DESIGN §13 | V6 |
| Exit codes (C5) | 0 rendered / 1 runtime or refusal / 2 usage (`-o` with ≥2 inputs); KeyboardInterrupt → 130 — frozen | #51; DESIGN Product | V6 |
| Parallel workers (C6) | `min(4, cpu−1)` workers; ORT threads 1/worker; heartbeat stderr line ≥ every 2 s per track — starter | #52; DESIGN §14 | V2/V6 |
| Parallel acceptance (C6) | median-of-3 wall-time < sequential ×0.7 on ≥floor hardware (6 × 30 s fixtures) — test gate | #52 | V2 |

### Benchmark + performance gates (referenced by A/T/S/R/C tasks)

| Constant | Value | Source | Calibration owner |
|---|---|---|---|
| Hook-hit gate | IoU ≥0.5 vs GT hook interval, ≥8/10 fixtures (≥ceil(0.8n) scaled) — starter gate | DESIGN Benchmarks; #27 | V2 |
| Note-F1 gate | pitch-class F1 ≥0.5 (onset tol 50 ms, pitch-class only), ≥7/10 (≥ceil(0.7n)) — starter gate | DESIGN Benchmarks; #27 | V2 |
| BPM / bar gates | within ±2% (octave = fail), ≥8/10 each — starter gates | DESIGN Benchmarks | V2 |
| Hardware floor | ≥6 cores, ≥16 GiB RAM class; warm = in-process excl. imports/JIT, cold = fresh-process wall — frozen definition | DESIGN §14, C-10 | V6 |
| Performance gates | warm ≤10 s per 5-min track; cold ≤20 s; 10-min track <60 s; median-of-3 — starter | DESIGN §14, C-14 | V4 → V6 |
| Process pool size | 2–4 workers (C6: `min(4, cpu−1)`) — starter | DESIGN §14; #52 | V4 → V6 |
| Runtime stack pins | Python `>=3.12,<3.15` (resolved 3.14); runtime deps numpy, scipy, onnxruntime; ffmpeg system prerequisite — frozen | DESIGN Stack; #4 (P0.3) | V6 |

### KS templates (A3; 24 vectors)

Krumhansl–Kessler key profiles (Krumhansl & Kessler 1982, probe-tone
ratings; as reproduced in Krumhansl 1990, *Cognitive Foundations of
Musical Pitch*). Two C-relative base vectors — major `6.35, 2.23, 3.48,
2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88`, minor `6.33, 2.68,
3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17` (index = pitch
class relative to tonic) — rotated per tonic: `vector[pc] =
base[(pc − tonic_pc) mod 12]`. All 24 vectors, ordered pc 0–11 (C, C#, D,
Eb, E, F, F#, G, Ab, A, Bb, B). Frozen published values; A3 correlates the
whole-track pc histogram against each (top-2 stored with margins).
Calibration owner: V6 (published constants, not tuned).

| Tonic | Mode | Vector (pc 0–11) |
|---|---|---|
| C | major | 6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88 |
| C# | major | 2.88, 6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29 |
| D | major | 2.29, 2.88, 6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66 |
| Eb | major | 3.66, 2.29, 2.88, 6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39 |
| E | major | 2.39, 3.66, 2.29, 2.88, 6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19 |
| F | major | 5.19, 2.39, 3.66, 2.29, 2.88, 6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52 |
| F# | major | 2.52, 5.19, 2.39, 3.66, 2.29, 2.88, 6.35, 2.23, 3.48, 2.33, 4.38, 4.09 |
| G | major | 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88, 6.35, 2.23, 3.48, 2.33, 4.38 |
| Ab | major | 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88, 6.35, 2.23, 3.48, 2.33 |
| A | major | 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88, 6.35, 2.23, 3.48 |
| Bb | major | 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88, 6.35, 2.23 |
| B | major | 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88, 6.35 |
| C | minor | 6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17 |
| C# | minor | 3.17, 6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34 |
| D | minor | 3.34, 3.17, 6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69 |
| Eb | minor | 2.69, 3.34, 3.17, 6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98 |
| E | minor | 3.98, 2.69, 3.34, 3.17, 6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75 |
| F | minor | 4.75, 3.98, 2.69, 3.34, 3.17, 6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54 |
| F# | minor | 2.54, 4.75, 3.98, 2.69, 3.34, 3.17, 6.33, 2.68, 3.52, 5.38, 2.60, 3.53 |
| G | minor | 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17, 6.33, 2.68, 3.52, 5.38, 2.60 |
| Ab | minor | 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17, 6.33, 2.68, 3.52, 5.38 |
| A | minor | 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17, 6.33, 2.68, 3.52 |
| Bb | minor | 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17, 6.33, 2.68 |
| B | minor | 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17, 6.33 |

V6 freeze (#60) disposition of the formerly unpinned gaps — closed as
v1 defaults (value in code, confirmed unchanged): A6 grid thresholds
(A6 row above), hiss seed derivation (S5 pin), join morph duration
(C2 pin, 1 s). Carried post-v1 with named owner + trigger (no v1 code
path consumes them, so nothing ships on an invented value): lead-echo
IOI cutoff (v1 default = no gate applied; owner post-v1 calibration,
trigger = calibration evidence for a gate), deviation budget/amplitudes
(v1 effective 0 %; owner first post-v1 calibration/GUI issue set,
trigger = drift-wiring issue + new self-golden), density extreme caps
beyond the 14 notes/unit cap and ≤1.8 ratio (owner post-v1 calibration,
trigger = benchmark evidence on generic-tier density). The C3 ≤3 LU
production boundary gate vs C-05 ≤1.0 LU conflict is reconciled at V6
as a waived/report-only C-05 reading (DECISIONS #60; C3 row above).


## Glossary (binding; mirrors issue #1)

- **bar**: one tempo bar at the track's measured tempo. All musical
  durations are defined in bars; seconds conversion only via tempo.
- **slot**: exactly 1 bar. Half-bar root hints merge to bar slots
  (dominant root).
- **unit**: unit_bars × bar duration (unit_bars = 4, or 8 at low tempo
  confidence).
- **loop**: n × unit, n chosen so total ≥32 s, closest to 64 s.
- **segment**: span of SOURCE audio (8–32 s candidates; whole file <32 s).
- **chunk/block**: internal range-render slice; never in APIs, filenames,
  or sidecars.
- **schedule**: one track's render plan (`SegmentSchedule`, I1-owned
  fields incl. gains, `trim_db`, `common_db`).
- **rung**: 2-D grid output — L2 (no suffix), L1 (`-L1`), L0 (`-L0`).
- **preview**: range render of one schedule ≡ exported audio.

## Open calibration inventory (no silent TBDs)

All starter/frozen/unpinned constants are inventoried in Appendix:
Constants (P0.8) above, each with its calibration owner. As of the V6
freeze (#60) every starter pin is confirmed as the v1 default and the
only still-unpinned items are the three carried gaps at the end of that
appendix (lead-echo IOI cutoff, deviation amplitudes, density extreme
caps beyond 14/unit + ≤1.8), each with a named post-v1 owner and
trigger; none is consumed by a v1 code path. A value without an owner
is a spec bug — file it against P0.8, never invent it mid-task.

## Appendix: Sidecar field registry (F4b/#13)

Every sidecar field → owning task → stage_version key. Machine-readable
source is `FIELD_REGISTRY` in `src/musso/sidecar.py` (mirrored in its
module docstring). Fields are added ONLY by their owning task updating
this registry in the same change. `stage_versions` itself is the
registered field; its subkeys are the stage version keys, not separate
registry fields. Nested segment fields use dotted names;
user-appended segment records use `segments.source` with `source="user"`.

| Field | Owning task | Stage_version key |
|---|---|---|
| schema | F4 (#12) | core |
| stage_versions | F4 (#12) | core |
| pcm_hash | F3 (#11) | core |
| duration_s | F3 (#11) | core |
| peaks | F3 (#11) | core |
| segments | A2 (#16) | analysis |
| segments.start_s | A2 (#16) | analysis |
| segments.end_s | A2 (#16) | analysis |
| segments.source | A2 (#16) | analysis |
| segments.centroid_hz | A1 (#14) | analysis |
| tuning_cents | A3 (#17) | analysis |
| tonic | A3 (#17) | analysis |
| segments.score | A2 (#16) | analysis |
| segments.edge | A2 (#16) | analysis |
| segments.tempo_bpm | A4 (#18) | analysis |
| segments.bar_phase_s | A4 (#18) | analysis |
| segments.unit_bars | A4 (#18) | analysis |
| segments.tempo_confidence | A4 (#18) | analysis |
| segments.tempo_alternates_bpm | A4 (#18) | analysis |
| segments.tempo_source | A4b (#20) | analysis |
| segments.flux_tempo_bpm | A4b (#20) | analysis |
| segments.notes_tempo_bpm | A4b (#20) | analysis |
| segments.pc_hist | A5 (#19) | segment_stats |
| segments.bass_root_hints | A5 (#19) | segment_stats |
| segments.bassline | A5 (#19) | segment_stats |
| segments.percussion | A7 (post-v1 source-cue) | segment_stats |
| segments.slot_weights | A5 (#19) | segment_stats |
| segments.slot_energy | A5 (#19) | segment_stats |
| segments.melody_confidence | T2.6 (#28) | transcription |
| segments.contour_f0_hz | T2.6 (#28) | transcription |
| segments.contour_voiced | T2.6 (#28) | transcription |
| segments.melody_source | A6 (#22) | segment_stats |
| segments.harmony_source | A6 (#22) | segment_stats |
| segments.rung | A6 (#22) | segment_stats |
| segments.contour_voiced_fraction | A6 (#22) | segment_stats |
| segments.tonic_margin | A6 (#22) | segment_stats |
| segments.bass_hint_agreement | A6 (#22) | segment_stats |
| segments.tuning_offset | A6 (#22) | segment_stats |
| segments.low_tempo_confidence | A6 (#22) | segment_stats |
| chosen | R1 (#42) | core |

`segments.melody_confidence` / `segments.contour_f0_hz` /
`segments.contour_voiced` (T2.6/#28) are direct products of the BP
transcription stage, hence stage key `transcription` (not A5's
`segment_stats`, which derives statistics from the posteriorgram
later): per-segment melody confidence and the persisted contour
head (f0/frame 1-decimal Hz + voiced flag, ~86 fps × 32 s ≈ 2.8k
values per list). Contour pair is both-or-neither, equal lengths;
`None` until T2.6 runs.

`segments.melody_source` / `harmony_source` / `rung` + raw scores
`contour_voiced_fraction` / `tonic_margin` / `bass_hint_agreement` +
flag snapshots `tuning_offset` / `low_tempo_confidence` (A6/#22) are
segment-local derivations FROM stored upstream products (like A5),
hence stage key `segment_stats` (not `analysis`, whose bump would
discard whole-track A1–A4 work, and not `transcription`, whose bump
would discard the BP products the grid merely reads). Raw melody
score stays in `segments.melody_confidence` (T2.6) and the edge
snapshot in `segments.edge` (A2); A6 duplicates neither. `None` /
`false` until A6 runs.
