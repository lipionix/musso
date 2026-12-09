# Decisions (forward-only)

Append one line when a PR changes a dependency, an architecture boundary
in `docs/DESIGN.md`, or supersedes a prior decision. No backfill — older
decisions live in their issues/PRs and `docs/DESIGN.md` conflict table.

Format: `YYYY-MM-DD | decision | evidence link | revisit-if trigger`

- 2026-12-10 | Native `blocked_by` edges are the picker source of truth (zero open blockers = ready); text `Depends:` kept as human record | issue #119 | revisit-if: edges drift from text Depends on audit
- 2026-12-10 | Adopt librosa 1.0.1 behind optional `[analysis]` extra as dev/parity oracle (matched definition: magnitude spectrogram + L2 norm, tuning 0.0); hand-rolled A1 remains the runtime default, librosa not promoted | issue #83 | revisit-if: a bias-aware parity metric replaces histogram Pearson, or A1 bin assignment changes so real-track hist corr can reach >=0.95
- 2026-12-10 | R1 extends I1 SegmentSchedule with tempo_bpm/loop_repeats/drift_cycles/breath_gap_s (defaults keep I1 constructions valid) and pins LP drift k=1 cycle/loop (hiss 2k), because #29 forbids side-channel params for S6/R2 and loop length/drift are R1-owned | issue #42 | revisit-if: V2/V6 calibration moves k, or S6 range render needs loop timing not derivable from these fields
- 2026-12-10 | S6 pad timing/voicing derived in synth/render.py (bar_s = segment span / total slot bars, fixed-window triad voicing) and bass LP zi carried in lp_zi["bass"] (frozen LP_BUSES unchanged), because I1 stores no tempo-in-seconds, chord MIDIs or bass bus | issue #36 | revisit-if: R1 (#42) stores bar duration/loop length or chord MIDIs in SegmentSchedule
- 2026-12-10 | Keep `SegmentSchedule.reverb_wet` default 0.0 (OFF, never default-on in this plan) and keep the S10 Freeverb spike tools-only, not wired into the render path: candidate wet 0.10 passes the numeric gate (primary return/dry worst -22.8 dB <= -20 dB) but band-top wet 0.15 fails (-19.3 dB); chorus skipped outright | issue #40 | revisit-if: V2/V6 calibration wants an audible >=0.15 wet reverb, or the echo gate definition is redefined with new evidence
- 2026-12-10 | R2 tanh safety ceiling pinned (musso-cleanup, no DESIGN formula) as unit-slope `A*tanh(x/A)` with asymptote A solved so the sample peak lands on the -1.0 dBTP ceiling, used only when TP excess fits the 1.5 dB GR budget (larger excess attenuates linearly, GR reported 0), because naive `tanh(x)` overshoots the GR budget at that ceiling | issue #43 | revisit-if: V2 calibration or listening A/B replaces the ceiling recipe
