Closes #

## Acceptance evidence
<!-- One line per Acceptance item: command → result -->

## Checks
- [ ] `uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest`
- [ ] Only the issue's Scope changed
- [ ] Converge re-read done; gap count 0 (any gap appended to the issue before this PR)
