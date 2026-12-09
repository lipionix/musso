# Decisions (forward-only)

Append one line when a PR changes a dependency, an architecture boundary
in `docs/DESIGN.md`, or supersedes a prior decision. No backfill — older
decisions live in their issues/PRs and `docs/DESIGN.md` conflict table.

Format: `YYYY-MM-DD | decision | evidence link | revisit-if trigger`

- 2026-12-10 | Native `blocked_by` edges are the picker source of truth (zero open blockers = ready); text `Depends:` kept as human record | issue #119 | revisit-if: edges drift from text Depends on audit
- 2026-12-10 | Adopt librosa 1.0.1 behind optional `[analysis]` extra as dev/parity oracle (matched definition: magnitude spectrogram + L2 norm, tuning 0.0); hand-rolled A1 remains the runtime default, librosa not promoted | issue #83 | revisit-if: a bias-aware parity metric replaces histogram Pearson, or A1 bin assignment changes so real-track hist corr can reach >=0.95
