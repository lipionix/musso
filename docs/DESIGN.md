# Musso — current spec (P0.1 consolidation)

Status: single current spec. Supersedes `.research/` 03 and 04 in full; amends
them per 05, 06, 07, 08. `.research/` is a local-only dossier (gitignored) and
is not shipped; this file is the sole spec source from here on.

Winner rule (binding, resolves all conflicts between sources):

```
08 > 07 > 06 > 05 > 04/03 > 01/02 > README
```

Explicit fix of the 07-ranks-itself defect: 07 §1 ranked only
`06 > 05 > 04/03` and never ranked 07 itself, even though 07 amends 05
(tempo, onsets, sample rate, reverb). 08's header restated the rule as
`07 > 06 > 05 > 04/03`. Consolidated rule: **08 > 07 > 06 > 05 > 04/03** —
07 outranks 06 where they conflict, and 08 outranks both. Owner decisions in
GitHub issue #1 (protocol, invariants, glossary) override this file where
they differ; in particular benchmarks use generated synthetic fixtures only
(no reference audio, no local corpora), which replaces 08 C3's local-audio
benchmark with the same metric definitions applied to synthetic fixtures.

Every numeric value below is a starter unless marked frozen. Starters carry
an owner (`TBD:<task>`) and are marked `calibration: P0.8/V2 owns
tightening` where P0.8 (#8) inventories them and V2 (#54) tightens them
against the synthetic benchmark. Nothing numeric freezes before fixtures.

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
  usable track `<stem>.musso[-L1|-L0].wav`, and the manifest
  `<collection>.musso.json`. Master + loops both produced by default;
  the master itself requires ≥2 fitted tracks (C-07).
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
   sidecar; CLI MVP uses rank-1 automatically. Old energy ranking and
   frame cap: conflict rows C-32/C-20.
3. **Segment candidates → hook.** 8–32 s spans. Scoring adds a
   vocal-melody self-similarity term **conditionally** (08 C2): loop-based
   beats make instrumental recurrence near-uniform, so repeated sung
   contour is the chorus signal. The vocal term activates only if the
   RMVPE spike (row D-07) triggers. Cheap lever first (07 §5): the
   engine may transcribe the top-3 candidates and re-pick by melody
   salience instead of rank-1; whether salience-pick replaces rank-1 as
   default is decided by P0.7/V2 benchmark evidence, not at runtime.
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
   with wrong bar length (08 C1) — row D-08.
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
   numeric limits `TBD:T2.3`); min-gap =
   fraction of median IOI (starter TBD:P0.8); loop cut at phrase boundary
   + repetition to fill, never time-stretch; no chord-snapping when
   melody confidence is high (snap contour fallback only). Dual-source:
   RMVPE vocal F0 (08 C2) enters only on its trigger — BP-only recall
   <8/10 on the benchmark → RMVPE before any torch spike; weights fetched
   once, sha256-pinned into the XDG cache, never vendored (361 MB).
8. **Confidence: 2-D grid** (05 #4), replacing the 1-D ladder and its
   histogram-share gate (row C-21): melody source
   {transcribed | contour | chord-tone} × harmony source
   {fitted | detected | drone} → rung L2 / L1 / L0 (filename suffix +
   sidecar). No speech gate (rap is a core genre). Thresholds are
   calibrated on the synthetic benchmark, versioned in the sidecar,
   starter `TBD:P0.8/V2`. Per-track recall check on the rendered loop vs
   the source segment downgrades the rung label on failure (07 §6).
9. **Scheduling.** `SegmentSchedule` is the timeline unit (fields owned by
   I1/#29; includes bus gains {pad, lead, bass, hiss}, `trim_db`,
   `common_db` defaulting 0 — collection fills them, nothing hardcodes
   no-trim). Loop length: `n × unit`, n chosen for total ≥32 s, closest
   to 64 s. The old exactly-64 s rule is superseded (row C-22). Seed =
   `splitmix64(constant_NS, pcm_hash)`, content-derived only, never
   set-derived (08 H3; row C-08). Constant `NS` starter `TBD:P0.8`.
10. **Collection plan (pure function, no audio).** Camelot-neighbour walk
    (08 H2; row C-09): each next track's target key ∈ {same, relative
    major/minor, ±1 fifth} of the current tail key; shifts are the
    minimal circular shift. Anchor = first expanded input. Ordering =
    greedy nearest-neighbour + 2-opt, anchor fixed at position 0, cost =
    starter weights (row C-13). Density: generic-tier bells rank-
    compressed toward the set median (max/min ≤1.8); hook density
    preserved, extreme caps starter `TBD:P0.8` (row C-01). Register =
    track's own folded centre (row C-03). Outlier rule: post-transpose
    root-histogram L1 distance > 0.8 (starter `TBD:P0.8`) → standalone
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
    excluded from trim normalisation (fixed relative level). Starter
     clamps: per-track trim ±4 dB, common gain ±6 dB (`TBD:P0.8`,
     calibration V2). Single-track bus level target (pad+lead bus
     excl. hiss, 05 #11): numeric target `TBD:P0.8/V2` — no source
     freezes one (absolute LUFS targeting remains rejected). Gates
    (starter, `calibration: V2`): inter-file range ≤1.0 LU, adjacent
    ≤1.0 LU, per-join step ≤1.0 LU post-ramps (row C-05). GR rules are
    per-path (row C-04).
13. **Outputs.** Atomic writes (tmp + `os.replace`), last-writer-wins.
    Manifest = ordered `tracks[]` in play order (the event log is a live-
    mode extension, not MVP): per track input/PCM hashes, sidecar ref,
    segment + rung, source key, transpose, tempo/bar phase (render
    input, C-27), progression, density target, register centre, seed,
    `gain_db = trim_db + common_db`,
    `fits` flag, status/reason (C-07). Freshness: hash mismatch → automatic
    replan/re-analysis with stderr warning; no silent stale render.
14. **Performance gates (testable form).** Hardware floor recorded for this
    machine: `Intel(R) Core(TM) i5-9600KF CPU @ 3.70GHz`, 6 cores,
    15912 MiB RAM. *Warm* = in-process stage timings excluding
    imports/JIT; *cold* = fresh `musso` process wall time. Gates on
    ≥floor hardware (starter thresholds, `calibration: V4`): warm ≤10 s
    per 5-min track, cold ≤20 s, 10-min track <60 s. Below-floor machines
    record numbers without gating. Process pool 2–4 workers;
    `intra_op_num_threads=1` per worker (08 LOW).

## Synth (renderer spec; musso-owned, ported from staged recipes + audit corrections)

Frozen timbre fingerprints (deviations only via the named fixes):

- **Primitives.** JS-rounding everywhere (`floor(x+0.5)`, never
  bankers rounding); tri4 asymmetric levels kept verbatim
  (`round((4*|frac(ph)−0.5|−1)*7.5)/7.5`); pulse raw
  `frac(ph) < duty ? +1 : −1` (synth.ts), zero-meaned per duty by
  subtracting `(2·duty−1)` (spectrum-transparent fix for DC offset;
  harmonic magnitudes unchanged); bitcrush (synth.ts)
  `s = 2^max(1,bits−1) − 0.5`, `js_round(clamp(x,−1,1)·s)/s` (clamp
  before rounding, no dither); phases integrated by cumsum
  for **all** voices (pad and lead/bells — the old bell chirp bug);
  1-pole LP `a = 1−exp(−2π·fc/sr)` with carried state; LFSR exact
  algorithm (synth.ts `createLfsr`, 15-bit register both modes):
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
- **Pad.** Notes from the per-slot progression; voicing by DP (root
  MIDI 41–50, prefer 45–50 when jump ≤7 st; upper voices 48–64; minimal
  movement + leap/wrap penalties). Voice = `tri4·0.65 + pulse(0.25)·0.14`
  (pulse skipped on root), averaged over notes, through LP 780 Hz ×0.78.
  Chord changes crossfade the last 1.0 s with cos/sin weights; slot
  length = 1 bar (C1/C-02), old seconds-grid superseded.
- **Hook lead (default).** Vinyl lead recipe reused (08 H1): 
  `pulse(duty)·0.56 + tri4·0.22`, attack 8 ms, gated decay
  `tau = max(0.22, dur·0.85)`, release tau 0.075, span dur+0.25 s; echo
  +1.5 steps pulse-only ×0.16 tau 0.14 (echo gating at short IOIs is a
  starter decision, `TBD:P0.8` — the old bell-echo IOI patch dissolved
  with H1 and does not carry over); through LP
  `2200−300·dutyIdx` dropped toward bed darkness, at bed level, no drums.
  Optional transcribed bassline on the vinyl bass voice
  (`tri4·0.65 + tri4(1.5f)·0.16`, LP 440) under the pad.
- **Bells (generic/L1 tier only).** Ambient bell recipe:
  `tri4·0.7 + pulse(0.125)·0.2`, attack 15 ms, tau 0.42, span 1.8 s, echo
  +0.45 s tri-only ×0.28; LP 1800 Hz ×0.65. Density per C-01.
- **Hiss.** LFSR15 clocked 7500 Hz → LP 2400 ×0.025, one continuous
  stream per render (state-threaded across joins), seeded from the
  schedule seed (05 #16: seed per schedule; exact derivation
  `TBD:S2/P0.8`). No added dither anywhere (row D-06).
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
- **Drift/variation.** LP drift ±14 % and hiss-gain ±22 % over the
  superloop, periods derived from the actual loop length (07 §4), wow/LFSR
  states continuous — variation never breaks the seam. Deviation budget
  is a starter constant owned by P0.8.

Rejected synth paths (do not re-litigate without new evidence): source-
audio extraction as renderer, whole-song transcription, exact-melody hard
quantisation, recognizability slider, spin-up/web gains baked into files,
stereo widening as default (row D-04), oversample×4 as default (08 M4 —
22050 foldover is part of the fingerprint until the A/B says otherwise).

## Architecture and stack

Modules (internal; `src/musso/`): `decode` (ffmpeg pipe + PCM hash),
`cache` (XDG content-addressed store `~/.cache/musso/by-sha256/<hash>.json`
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

## Legal scope (08 M3)

Personal listening use. Outputs are derivative re-performances of the
source compositions (melody, harmony, rhythm); zero source audio avoids
recording rights only, not composition rights. No share/upload/
export-to-third-party features are in scope. Sidecars store transcribed
melodies (derivative data) in the local XDG cache only. Model weights
carry attribution duties: Basic Pitch ONNX Apache-2.0 (`THIRD_PARTY.md`,
T2.1 sole writer); RMVPE if ever fetched — code Apache-2.0, weights
MIT-tagged — provenance recorded at fetch time, never vendored.

## Conflict table (every 07 §2 item + superseded terms + deferrals)

`chosen` = current spec value. `historical/superseded` rows are the only
places the banned legacy terms appear as current-rule text; each is
classified. Owners use task IDs from GitHub issues.

| ID | Item | Chosen value (current) | Superseded / historical | Owner |
|---|---|---|---|---|
| C-01 | Generic + hook bell density bands | Generic tier: rank-compressed toward set median, max/min ≤1.8; hook density preserved, extreme caps starter | 5–10/16s (04) vs 6–10/16s (04 notes) — neither frozen | `TBD:P0.8` bands; calibration V2 |
| C-02 | Slot durations | **Slot = 1 bar** (unit 4 bars, 8 low-confidence); chord changes on bar/half-bar boundaries | 3.0–5.5 s ratio ≤1.8 (03) and 2.5–6.0 s ratio ≤2 mean 3.6–4.4 s (04) — superseded | resolved by 08 C1 |
| C-03 | Register rule | Track's own folded centre | Centroid-rank mapping to 70–74 (04 §Pipeline) — superseded (05 #12) | resolved |
| C-04 | GR / ceiling rules (per path) | Single: tanh ceiling GR ≤1.5 dB flagged. Collection: limiter GR ≤1 dB on ≥90 % segments; excess >2 dB → attenuate + flag, never widen | One-rule-fits-all readings of any single row — superseded | starter; calibration V2 |
| C-05 | Loudness gates | Range ≤1.0 LU; adjacent ≤1.0 LU; per-join step ≤1.0 LU post-ramps | Adjacent ≤0.7 LU and 3 s boundary step ≤3 LU (04) — superseded loosened/removed (08 H6) | starter; calibration V2 |
| C-06 | Collection output filenames | `./<collection>.musso/` dir: `master.wav`, `<stem>.musso[-L1\|-L0].wav`, `<collection>.musso.json` manifest inside | Unspecified (07 §2) — now specified | resolved by 08 M8 + this table |
| C-07 | skipped / failed semantics | `skipped` = refused pre-analysis (too short/silence/corrupt); `failed` = analysis/render error after acceptance; both warn + manifest reason. Master needs ≥2 fitted; `<2 usable` → batch exit 1 (loops still delivered) | Undefined (07 §2); bare "skip+warn" (04 H) — superseded | resolved |
| C-08 | Seed derivation | `splitmix64(NS, pcm_hash)` content-only; set-independent | Set-derived shared seed (04 manifest) and file-byte hash identity — superseded (08 H3) | `NS` starter `TBD:P0.8` |
| C-09 | Collection key strategy | Camelot-neighbour walk vs current tail (same / relative / ±1 fifth); shift ≤±3 st typical | Global locked signature + session lock (04 A, 04 FUTURE §5) — superseded (08 H2). Revert trigger: neighbour-key joins blind-detected >30 % vs same-key <30 % → signature returns via C1 amendment | resolved; trigger owned by V3 |
| C-10 | Hardware floor | i5-9600KF, 6 cores, 15912 MiB; warm = in-process excl. imports/JIT; cold = fresh-process wall | Unnamed floor (07 §2) — now recorded | resolved; gates V4 |
| C-11 | Refuse duration | Refuse <6 s; <32 s input = whole-file segment | <20 s (03) vs <15–20 s (03 ladder) — superseded (08 M2) | resolved |
| C-12 | Anchor definition | First expanded input in argv order (dirs alpha-sorted inline) | "First input" vs alpha-sort ambiguity (07 §2) — resolved | resolved |
| C-13 | Ordering cost | Starter: `3·keydist + 1.5·|Δdensity|/3 + 0.5·|Δbrightness|`; ΔLUFS excluded at plan time (not yet measured); keydist = Camelot wheel steps (same 0, neighbour/relative 1) | 04 G weights incl. plan-time LUFS and boundary-root terms — superseded starter (05 #12: weights were invented) | starter `TBD:P0.8`; calibration V2 |
| C-14 | Perf gates | Warm ≤10 s / cold ≤20 s per 5-min; 10-min <60 s; median-of-3, machine named | Ungated thresholds without floor/definition (07 §2) — superseded | starter; calibration V4 |
| C-15 | Transcode invariance wording | PCM-hash identity: retag/re-encode of same decode → same identity/seed; cross-codec transcodes may differ — stated honestly, cache masks per machine | "Byte-identical" without ISA/identity caveats (03) — superseded wording (08 H3/LOW) | resolved |
| C-16 | Signature lock timing | No global lock in either mode: batch = walk at plan; live = walk vs current tail at enqueue | Plan-vote (batch) vs first-track (live) lock (07 §2) — superseded by C-09 | resolved |
| C-17 | Analysis library | **Historical/superseded:** hand-rolled numpy/scipy DSP is the runtime; a dev-parity oracle venv (librosa 1.0.1) may check parity in spikes only (corr ≥0.95 trigger, 06 #2/H5) | "analysis.py (ONLY librosa import)" (03) — superseded (06 #2, 08 H5) | resolved |
| C-18 | Loudness measurement library | **Historical/superseded:** one in-memory meter (K-weighting + 4× true peak), validated vs ffmpeg ebur128 ±0.2 LU | pyloudnorm (05 stack) and ffmpeg-loudnorm-on-file (06 #5) — both superseded (08 H6) | resolved |
| C-19 | Render core API | **Historical/superseded:** range render `render(schedule, state, t0, t1)` | render_blocks block iterator, whole-buffer forbidden (04 FUTURE §1) — superseded (08 M1) | resolved |
| C-20 | Frame-count cap | **Historical/superseded:** 0.5 s aggregated frames (~600 per 5-min track); aggregation cap starter owned by A1 | 9000-frame adaptive cap (03) — superseded; it conflated STFT frames with aggregated frames (05 #8) | `TBD:A1` |
| C-21 | Confidence gate + ladder | **Historical/superseded:** 2-D confidence grid → rungs L2/L1/L0 | 0.17 histogram-share gate and 1-D ladder (03) — superseded (05 #4) | thresholds `TBD:P0.8/V2` |
| C-22 | Loop length rule | `n × unit` (unit = 4 or 8 bars), total ≥32 s closest to 64 s; collection lengths may differ per track | Exactly 64 s everywhere, multiples of 8 s (04 D) — superseded (08 C1) | resolved |
| C-23 | Hook voice | Vinyl lead recipe (H1); bells only for generic/L1 tier | Transcribed melody on ambient bells with improvised tau patch (03/05 #2) — superseded (08 H1) | resolved; A/B trigger in H1 |
| C-24 | Seam method | Minimal M7 method (extend + equal-power blend + truncate, states running) | 80 ms post-crush crossfadePcm (01/03) — superseded, verbatim copy FORBIDDEN (08 M7) | resolved |
| C-25 | TUI vs GUI | GUI-only future; TUI retired. CLI generate-only; all selection moves to GUI | "future TUI/GUI" (03/04/README) — retired (07 §1) | resolved |
| C-26 | Winner rule | `08 > 07 > 06 > 05 > 04/03 > 01/02` — 07 explicitly ranked above 06 | 07 §1's self-unranked `06 > 05 > 04/03` — fixed here per 08 header | resolved |
| C-27 | Tempo role | First-class render input: bar grid, slot boundaries, unit length | "Tempo diagnostic-only, never a flag" as render-passivity (03/05 #13, 07 §4 drop) — superseded (08 C1) | resolved |
| C-28 | Speech handling | No speech gate; speech-like sources degrade via the 2-D grid, never refused for speechiness | Speech → L0 gate (03 ladder) — superseded (05 #4) | resolved |
| C-29 | Sidecar location/schema | XDG cache by PCM hash, per-stage version keys, v0 = only consumed fields + decode peaks | Beside-source sidecars, single analyzer_version, ~20-field v1 (03/04) — superseded (05 #14, 07 §4) | schema owned F4/F4b |
| C-30 | Sample rate | 22050 mono default until listening A/B; calibration diff must run at 22050 before any flip; 44100 = resample_poly upsample if a player needs it | "REPLACE 22050 with 44100" (07 §3) — superseded premature (08 M4) | A/B owned S9 |
| C-31 | Stereo chroma | Mono 22050 decode is the only analysis input; stereo-channel chroma amendment (05 #15) explicitly dropped, not silently (07 §2). Whole-track tonic posterior (the kept half of 05 #15) applies on the mono stream | Stereo chroma pre-mixdown (05 #15) — superseded by 06 mono decode, made explicit here | resolved |
| C-32 | Hook candidate scoring | Distinct-repeat count + section structure; energy dominance and duration-slope penalties dropped; edge candidates kept and flagged (05 #3) | Energy-rank score + slope penalty + first/last-7% exclusion (03 §Pipeline step 2) — superseded (05 #3) | resolved; calibration V2 |
| D-01 | FLAC master | Deferral: WAV until master >100 MB, then FLAC (ffmpeg present) is the trigger (08 M8, C4/#50) | — | trigger C4 |
| D-02 | Opus | Phase-2 export wrapper only; never default delivery (07 §4) | — | trigger phase-2 |
| D-03 | Packaging | `uv tool install --python 3.14` kept; no pipx/AUR/frozen binary in MVP (06 #7) | — | resolved |
| D-04 | Synth stereo | Demoted to spike (decorrelated hiss + slight bell pan, mono-compat check); mono default fingerprint (07 §3) | — | spike, gated |
| D-05 | tty prompt on low rung | Deferred to GUI; default NO in CLI. User decision needed before any CLI prompt (07 §6) | Optional tty prompt (07 §6 proposal) — deferred-no | GUI issue set |
| D-06 | Dither | **Hiss-not-dither:** no TPDF anywhere; hiss (several LSB rms at 10-bit) is the decorrelator; truncation-tones trigger adds hiss, not dither (08 M5) | "+1-LSB TPDF dither" (05 #11) — superseded | resolved |
| D-07 | RMVPE / Demucs / RoFormer / Essentia / SongFormer / mt3 spikes | All gated spikes with named triggers (08 C2/component table); none in MVP runtime. RMVPE first on BP recall miss; Essentia only on key/perf gate miss (+3.14 already resolved, no bump event) | — | triggers per 08 table |
| D-08 | beat_this | Spike only if >2/10 fixtures get wrong bar length (08 C1); torch tax otherwise unjustified | — | trigger V2 |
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

Starter-only values awaiting P0.8 inventory / V2 tightening: density bands
(C-01), ordering weights (C-13), outlier L1 threshold 0.8, min-gap fraction
of median IOI, seed constant NS, loudness gates (C-05), trim/common clamps
(§12), single-track bus level target (§12), GR starter limits
(C-04), perf gates (C-14), hook echo IOI cutoff, deviation-budget constants,
STFT aggregation cap (C-20), confidence-grid thresholds (C-21), chord-morph
duration at bar joins (§11; 1 s starter vs bar-proportional `TBD:C2`),
seam blend width xf (Synth §Seam; `TBD:S7`), hiss seeding derivation
(Synth §Hiss; `TBD:S2`), lead register band limits (pipeline step 7
post-processing fold target; `TBD:T2.3`). Each names
its owner above; a value without an owner is a spec bug — file it against
P0.8, never invent it mid-task.
