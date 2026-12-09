# Decisions (forward-only)

Append one line when a PR changes a dependency, an architecture boundary
in `docs/DESIGN.md`, or supersedes a prior decision. No backfill — older
decisions live in their issues/PRs and `docs/DESIGN.md` conflict table.

Format: `YYYY-MM-DD | decision | evidence link | revisit-if trigger`

- 2026-12-10 | Native `blocked_by` edges are the picker source of truth (zero open blockers = ready); text `Depends:` kept as human record | issue #119 | revisit-if: edges drift from text Depends on audit
