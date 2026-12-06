# AGENTS.md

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
- Commit and push only when explicitly asked.

