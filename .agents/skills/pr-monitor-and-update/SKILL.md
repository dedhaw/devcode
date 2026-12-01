---
name: pr-monitor-and-update
description: Monitor GitHub PR CI checks, diagnose failing runs, push follow-up fixes to an existing PR, and merge once green. Use whenever the user asks to check PR status, fix failing CI on a PR, push updates to an existing PR, or monitor and merge when ready.
---

# PR Monitor & Update Skill

Use this workflow whenever updating an existing Pull Request or monitoring its CI checks.

## Tools

- **`pr_checks`**: Inspect CI check statuses for the current branch's PR (or a specific PR number). Set `wait: true` to poll up to 120s until checks complete; set `include_failed_logs: true` (default) to automatically pull failing GitHub Actions logs.
- **`update_pr`**: Stage & commit pending edits on the current feature branch, push them to `origin`, and optionally edit the PR title/body (`gh pr edit`). Never runs on `main`/`master`.
- **`bash`**: Run local verification (`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo test --workspace --locked`) or `gh pr merge` when requested.

## Procedure

1. **Inspect PR CI status**:
   - Call `pr_checks` (with `pr: "<number>"` if specified, otherwise omit for the current branch).
   - If checks are still running, call `pr_checks` with `wait: true`.
2. **Diagnose failures**:
   - Read the failed job log returned by `pr_checks` (or run `gh run view <run_id> --log-failed` if needed).
   - Reproduce locally before pushing:
     - Formatting failures → run `cargo fmt --all` and verify `cargo fmt --all -- --check`.
     - Clippy failures → fix the lint and verify `cargo clippy --workspace --all-targets --locked -- -D warnings`.
     - Test failures → fix the code/test and verify `cargo test --workspace --locked`.
3. **Push updates to the same PR**:
   - Call `update_pr` with a clear `commit_message` (and optional `title`/`body`).
   - Do **not** open a duplicate PR when updating an existing open PR.
4. **Re-monitor until green**:
   - Call `pr_checks` with `wait: true` after pushing.
   - Repeat steps 2–4 if another check fails.
5. **Merge (only if requested by the user)**:
   - Once all checks report `COMPLETED / SUCCESS` and `Mergeable: MERGEABLE`, run `gh pr merge <number> --squash --delete-branch` (or report the green status if the user did not ask to merge).
