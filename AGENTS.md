# AGENTS.md

## Project
Musso: Python CLI that turns favorite tracks into ambient retro loops. Python 3.12+, `uv`, ffmpeg (system).
Work is tracked as GitHub issues; issue #1 holds the development plan, protocol, invariants and glossary. Read its Protocol section only for workflow tasks — code tasks start from the reading map below.

## Commands
- Setup: `uv sync`
- Test: `uv run pytest`
- Lint: `uv run ruff check .` / format check: `uv run ruff format --check .`
- Types: `uv run pyright`
- All four must pass before a PR (CI runs the same).
- Local iteration: run the targeted test file only
  (`uv run pytest tests/<file>.py`); run all four once before opening the PR.
  Pyright on a subset of files misses dependent callers — always the full run.
- Retry budget: 3 honest attempts at a failing Verify, then block with the
  last outputs pasted on the issue. Do not loop forever, do not block first try.

## Layout
- `src/musso/`: package. `tests/`: pytest. Spec: `docs/DESIGN.md`.
- `docs/INDEX.md`: generated module map — regenerate with
  `uv run python tools/gen_index.py` after adding/renaming modules or
  public symbols (CI fails on a stale INDEX).

## Reading map (load only the row you touch)
- decode/cache/doctor → `src/musso/{decode,cache,doctor}.py` + cli dispatch; `tests/test_{decode,doctor}.py`; DESIGN §1.
- analysis coarse/tonic/segments → `analysis.py` banner sections A1/A3/A2; `tests/test_analysis_*.py`.
- tempo/bar → `analysis.py` A4/A4b + `schedule.Tempo`; DESIGN §6; `tests/test_tempo*.py`.
- segment stats / confidence grid → `analysis.py` A5/A6; DESIGN §8; `tests/test_grid.py`, `test_segment_stats.py`.
- transcription / Basic Pitch / RMVPE → `transcription.py` (+`model.py`); DESIGN §7; `tests/test_transcription.py`, `test_rmvpe.py`.
- synth voices / seam / levelling → `synth/{primitives,voices,render}.py` banners (S5–S7/R2/C2/C3); DESIGN Synth; `tests/test_{voices,seam,collection_*}.py`.
- plan / collection order → `plan.py` + `schedule.plan_track`; DESIGN §10; `tests/test_plan.py`.
- sidecar / schema → `sidecar.py` `FIELD_REGISTRY` + DESIGN Sidecar appendix; `tests/test_sidecar.py`.
- CLI / outputs / single → `cli.py`, `single.py`, `outputs.py`; DESIGN Product/§13; `tests/test_cli_matrix.py`, `test_outputs.py`.
- frozen constants → grep the code constant; DESIGN Appendix row only for disposition/owner.
Grep the symbol + read section banners first; whole-file reads only when editing the monolith itself.

## Issue workflow
- One issue → one branch (`<issue-number>-<slug>`) → one PR whose body has `Closes #N`.
- Implement only the issue's Scope. Out-of-scope work belongs to other issues.
- Check every Acceptance item and paste evidence in the PR — written once,
  in the PR body only; do not duplicate it as Done lines on the issue.
  Blocked? Comment
  evidence on the issue (attempts used / last failing command verbatim /
  next single step), stop.
- Converge pass: before opening the PR, re-read every Acceptance item
  against the diff; anything missing is appended to the issue as a gap
  task — gap count must be 0 before the PR.
- Pick an issue labelled `agent-ready` with zero open native `blocked_by`
  issues (edges set at creation via `gh issue create --blocked-by N`; the
  text `Depends:` line stays as the human-readable record). The label means
  *ready now*: apply it only when no blocker is open, remove it when a new
  blocker is filed.
- Decisions (forward-only, no backfill): if a PR changes a dependency, an
  architecture boundary in DESIGN.md, or supersedes a prior decision, add
  one line to `docs/DECISIONS.md`
  (`YYYY-MM-DD | decision | evidence link | revisit-if trigger`).

## Guardrails
- Never commit audio (`*.wav`, `*.flac`, `*.mp3`) or model weights, except the pinned model path in `.gitignore`.
- Evidence lines name only the DESIGN.md hardware-floor class — never hostname, username, or personal machine specs.
- New runtime dependency needs its own issue first.
- Do not edit `.github/` or this file unless the issue says so.
- Never push to `main`; never force-push.

## Git Workflow & Commits (Conventional Commits 1.0.0)
- Create small, atomic commits—one logical change per commit. Never bundle unrelated fixes and features.
- Format authored, non-merge commit messages strictly per Conventional Commits 1.0.0 (`https://www.conventionalcommits.org/en/v1.0.0/`):
  `<type>[optional scope][!]: <imperative lowercase summary>`
- Allowed `<type>` values: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.
- Scope: lowercase kebab-case; omit if repo-wide. E.g. `feat(parser): add trailing comma support`, `docs: add agent git guidelines`.
- Keep the header line under 72 characters with no trailing period.
- Use the optional body (separated by one blank line, wrapped at 72 chars) to explain *why* the change was made, not *what* changed in the diff.
- Mark breaking changes with `!` before `:` AND a `BREAKING CHANGE: <migration details>` footer.
- Never amend, rebase, or rewrite already-pushed commits unless explicitly asked; inspect the diff before committing.
- Do NOT add default tool marketing footers (e.g., `Generated with...`) to commit messages unless configured in git hooks.
- Do not add commit hooks or commitlint unless explicitly asked.
- Commit and push only when explicitly asked. Being assigned an issue counts as asking: commit and push its branch and open a PR.

### PR target: main, always
- Every PR targets `main` from creation — no stacked PRs, no integration
  branches. (The Phase-2 stack auto-closed PRs #82/#84–87 when base branches
  merged and forced duplicate PRs; PR-to-main avoids that cycle.)
- After merge, delete the head branch (repo auto-delete is on).
- GitHub auto-closes a PR whose base branch is deleted and it cannot be
  retargeted while closed — with PR-to-main there is no base branch to lose.

