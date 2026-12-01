use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result};
use devcode_core::{ReadTracker, ToolCall, ToolDefinition};
use devcode_ox::{CodeQueryKind, OxCodeOutcome, OxRuntime};
use ignore::WalkBuilder;
use regex::RegexBuilder;
use serde_json::{json, Value};
use tokio::process::Command;

#[derive(Debug, Clone)]
pub struct ToolOutcome {
    pub output: String,
    pub is_error: bool,
    pub is_verification_failure: bool,
}

#[derive(Debug, Clone)]
pub struct ToolExecutor {
    pub repo_root: PathBuf,
    pub read_tracker: ReadTracker,
    pub ox: OxRuntime,
    pub sandbox_bash: bool,
}

impl ToolExecutor {
    #[must_use]
    pub fn new(repo_root: PathBuf, ox: OxRuntime, sandbox_bash: bool) -> Self {
        Self {
            repo_root,
            read_tracker: ReadTracker::new(),
            ox,
            sandbox_bash,
        }
    }

    /// Minimal (<600 tokens) read-only schema set for Scout (`inkling-2-mini-64k` @ `think: low`).
    #[must_use]
    pub fn scout_definitions() -> Vec<ToolDefinition> {
        vec![
            def_list_files(),
            def_search_code(),
            def_read_file(),
            def_load_skill(),
        ]
    }

    /// Lean tool schema set for Builder (`inkling-2-mini-64k` @ `think: high`).
    #[must_use]
    pub fn builder_definitions() -> Vec<ToolDefinition> {
        vec![
            def_list_files(),
            def_search_code(),
            def_read_file(),
            def_edit_file(),
            def_write_file(),
            def_bash(),
            def_create_pr(),
            def_update_pr(),
            def_pr_checks(),
            def_ask_user(),
            def_load_skill(),
        ]
    }

    pub async fn execute(&self, call: &ToolCall) -> ToolOutcome {
        let res = match call.name.as_str() {
            "list_files" => self.exec_list_files(&call.arguments).map(|s| (s, false)),
            "read_file" => self.exec_read_file(&call.arguments).map(|s| (s, false)),
            "write_file" => self.exec_write_file(&call.arguments).map(|s| (s, false)),
            "edit_file" => self.exec_edit_file(&call.arguments).map(|s| (s, false)),
            "search_code" => self
                .exec_search_code(&call.arguments)
                .await
                .map(|s| (s, false)),
            "bash" => self.exec_bash(&call.arguments).await,
            "create_pr" => self
                .exec_create_pr(&call.arguments)
                .await
                .map(|s| (s, false)),
            "update_pr" => self
                .exec_update_pr(&call.arguments)
                .await
                .map(|s| (s, false)),
            "pr_checks" => self
                .exec_pr_checks(&call.arguments)
                .await
                .map(|s| (s, false)),
            "load_skill" => self.exec_load_skill(&call.arguments).map(|s| (s, false)),
            "ask_user" => Ok((
                "Interactive prompting is unavailable in non-interactive mode — make a reasonable default choice and proceed."
                    .to_string(),
                false,
            )),
            other => Err(anyhow::anyhow!("unknown tool `{other}`")),
        };

        match res {
            Ok((output, is_verif_fail)) => ToolOutcome {
                output,
                is_error: is_verif_fail,
                is_verification_failure: is_verif_fail,
            },
            Err(err) => ToolOutcome {
                output: format!("ERROR: {err:#}"),
                is_error: true,
                is_verification_failure: false,
            },
        }
    }

    fn resolve_scoped_path(&self, raw: &str) -> Result<PathBuf> {
        let candidate = Path::new(raw);
        let joined = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            self.repo_root.join(candidate)
        };

        let normalized = normalize_lexically(&joined);
        let root_norm = normalize_lexically(&self.repo_root);
        if !normalized.starts_with(&root_norm) {
            anyhow::bail!(
                "path `{}` escapes repository root `{}`",
                normalized.display(),
                root_norm.display()
            );
        }
        Ok(normalized)
    }

    fn exec_load_skill(&self, args: &Value) -> Result<String> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let registry = devcode_core::skills::SkillRegistry::discover(&self.repo_root);
        if name.is_empty() {
            return Ok(registry.format_list_table());
        }
        let Some(skill) = registry.resolve(name) else {
            let names: Vec<&str> = registry.list().iter().map(|s| s.name.as_str()).collect();
            anyhow::bail!(
                "skill `{name}` not found. Available skills: {}",
                if names.is_empty() {
                    "(none)".to_string()
                } else {
                    names.join(", ")
                }
            );
        };
        let body = registry.load_body(skill)?;
        Ok(format!(
            "Skill `{}` ({})\n\n{}",
            skill.name, skill.display_path, body
        ))
    }

    fn exec_list_files(&self, args: &Value) -> Result<String> {
        let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
        let path_str = if raw_path.trim().is_empty() {
            "."
        } else {
            raw_path.trim()
        };
        let target = self.resolve_scoped_path(path_str)?;
        if target.is_file() {
            return self.exec_read_file(&json!({ "path": path_str }));
        }
        if !target.exists() {
            anyhow::bail!("directory `{path_str}` does not exist");
        }

        let max_depth = args
            .get("max_depth")
            .and_then(Value::as_u64)
            .and_then(|d| usize::try_from(d).ok())
            .unwrap_or(3)
            .clamp(1, 6);

        let mut items = Vec::new();
        let walker = WalkBuilder::new(&target)
            .hidden(false)
            .git_ignore(true)
            .max_depth(Some(max_depth))
            .filter_entry(|e| {
                let name = e.file_name().to_string_lossy();
                name != ".git" && name != "target" && name != ".refs" && name != "node_modules"
            })
            .build();

        for entry in walker.flatten() {
            if entry.path() == target {
                continue;
            }
            let rel = entry
                .path()
                .strip_prefix(&self.repo_root)
                .unwrap_or_else(|_| entry.path());
            let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
            if is_dir {
                items.push(format!("{}/", rel.display()));
            } else {
                items.push(rel.display().to_string());
            }
        }

        items.sort();
        let total = items.len();
        let cap = 200usize;
        let shown: Vec<String> = items.into_iter().take(cap).collect();
        if shown.is_empty() {
            return Ok(format!("Directory `{path_str}` is empty."));
        }
        let header = if total > cap {
            format!(
                "Directory `{path_str}` (showing {cap} of {total} entries, max_depth={max_depth}):"
            )
        } else {
            format!("Directory `{path_str}` ({total} entries, max_depth={max_depth}):")
        };
        Ok(format!("{header}\n{}", shown.join("\n")))
    }

    fn exec_read_file(&self, args: &Value) -> Result<String> {
        const MAX_READ_LINES: usize = 220;
        const MAX_READ_CHARS: usize = 9_500;

        let path_str = args
            .get("path")
            .and_then(Value::as_str)
            .context("missing `path`")?;
        let path = self.resolve_scoped_path(path_str)?;
        if path.is_dir() {
            return self.exec_list_files(&json!({ "path": path_str, "max_depth": 2 }));
        }
        let meta =
            fs::metadata(&path).with_context(|| format!("failed stating `{}`", path.display()))?;
        let mtime_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed reading `{}`", path.display()))?;

        self.read_tracker.record_read(&path);

        let lines: Vec<&str> = raw.lines().collect();
        if lines.is_empty() {
            return Ok("(empty file)".to_string());
        }
        let start = args
            .get("start_line")
            .and_then(Value::as_u64)
            .map(|n| usize::try_from(n).unwrap_or(1).max(1))
            .unwrap_or(1);
        if start > lines.len() {
            return Ok(format!("File has only {} lines.", lines.len()));
        }

        let requested_end = args
            .get("end_line")
            .and_then(Value::as_u64)
            .map(|n| usize::try_from(n).unwrap_or(lines.len()))
            .unwrap_or_else(|| (start + MAX_READ_LINES - 1).min(lines.len()))
            .clamp(start, lines.len());
        let line_capped_end = requested_end.min(start + MAX_READ_LINES - 1);

        if self
            .read_tracker
            .check_and_record_turn_slice(&path, start, line_capped_end, mtime_ms)
        {
            return Ok(format!(
                "File: {} (lines {start}-{line_capped_end} of {}) — already in context above and unchanged.",
                path_str,
                lines.len()
            ));
        }

        let mut body = String::new();
        let mut actual_end = start - 1;
        let mut hit_char_cap = false;
        for (idx, line) in lines[(start - 1)..line_capped_end].iter().enumerate() {
            let formatted = format!("{:>4} | {}\n", start + idx, line);
            if body.len() + formatted.len() > MAX_READ_CHARS && actual_end >= start {
                hit_char_cap = true;
                break;
            }
            body.push_str(&formatted);
            actual_end = start + idx;
        }

        let mut out = format!(
            "File: {} (lines {start}-{actual_end} of {})\n{body}",
            path_str,
            lines.len()
        );
        if actual_end < lines.len() && (actual_end < requested_end || hit_char_cap) {
            out.push_str(&format!(
                "[capped to preserve context budget — pass start_line={} if more lines are needed]\n",
                actual_end + 1
            ));
        }
        Ok(out)
    }

    fn exec_write_file(&self, args: &Value) -> Result<String> {
        let path_str = args
            .get("path")
            .and_then(Value::as_str)
            .context("missing `path`")?;
        let content = args
            .get("content")
            .and_then(Value::as_str)
            .context("missing `content`")?;
        let path = self.resolve_scoped_path(path_str)?;

        if path.exists() && !self.read_tracker.has_read(&path) {
            anyhow::bail!(
                "refusing to overwrite existing file `{path_str}` before calling `read_file` on it"
            );
        }

        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, content)?;
        self.read_tracker.record_read(&path);
        Ok(format!("Wrote {} bytes to `{path_str}`.", content.len()))
    }

    fn exec_edit_file(&self, args: &Value) -> Result<String> {
        let path_str = args
            .get("path")
            .and_then(Value::as_str)
            .context("missing `path`")?;
        let target = args
            .get("target")
            .and_then(Value::as_str)
            .context("missing `target`")?;
        let replacement = args
            .get("replacement")
            .and_then(Value::as_str)
            .context("missing `replacement`")?;
        let path = self.resolve_scoped_path(path_str)?;

        if !self.read_tracker.has_read(&path) {
            anyhow::bail!("must call `read_file` on `{path_str}` before calling `edit_file`");
        }

        let existing = fs::read_to_string(&path)?;
        let count = existing.matches(target).count();
        if count == 0 {
            anyhow::bail!("`target` snippet not found in `{path_str}`");
        }
        if count > 1 {
            anyhow::bail!(
                "`target` matched {count} locations in `{path_str}`; include more surrounding context lines"
            );
        }

        let updated = existing.replacen(target, replacement, 1);
        fs::write(&path, updated)?;
        Ok(format!("Updated `{path_str}` (1 replacement applied)."))
    }

    async fn exec_search_code(&self, args: &Value) -> Result<String> {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let mode_str = args.get("mode").and_then(Value::as_str).unwrap_or("search");

        let kind = match mode_str {
            "defs" => CodeQueryKind::Defs,
            "callers" => CodeQueryKind::Callers,
            "callees" => CodeQueryKind::Callees,
            "refs" => CodeQueryKind::Refs,
            "insights" => CodeQueryKind::Insights,
            _ => CodeQueryKind::Search,
        };

        // 1. For exact text/definition queries, collect live working-tree matches first (<5ms)
        //    so uncommitted edits and exact multi-word signatures always have exact line numbers.
        let live_hits =
            if !query.is_empty() && matches!(kind, CodeQueryKind::Search | CodeQueryKind::Defs) {
                ripgrep_collect_hits(&self.repo_root, query, 25).unwrap_or_default()
            } else {
                Vec::new()
            };

        // 2. Try SageOx CodeDB when `OxMode::Active` and fuse with live working-tree hits.
        if self.ox.is_active() {
            match self.ox.code_query(kind, query).await {
                OxCodeOutcome::Hits(hits) => {
                    if !live_hits.is_empty() {
                        let seen: std::collections::HashSet<&str> =
                            live_hits.iter().map(String::as_str).collect();
                        let extra: Vec<&str> = hits
                            .lines()
                            .filter(|l| !l.trim().is_empty() && !seen.contains(*l))
                            .take(20)
                            .collect();
                        let mut combined = format!(
                            "[source: working-tree exact ({} matches)]\n{}",
                            live_hits.len(),
                            live_hits.join("\n")
                        );
                        if !extra.is_empty() {
                            combined.push_str(&format!(
                                "\n[source: SageOx CodeDB ({mode_str})]\n{}",
                                extra.join("\n")
                            ));
                        }
                        return Ok(combined);
                    }

                    let mut combined = format!("[source: SageOx CodeDB ({mode_str})]\n{hits}");
                    if !query.is_empty() && kind != CodeQueryKind::Insights {
                        if let Some(untracked) =
                            search_untracked_files(&self.repo_root, query).await
                        {
                            combined.push_str("\n[untracked working-tree matches]\n");
                            combined.push_str(&untracked);
                        }
                    }
                    return Ok(combined);
                }
                OxCodeOutcome::FallbackNeeded { .. } => {}
            }
        }

        // 3. Clean in-process ripgrep-style fallback via `ignore` + `regex`.
        if query.is_empty() {
            return Ok("No query provided.".to_string());
        }
        if !live_hits.is_empty() {
            return Ok(format!(
                "[source: local-search ({} matches)]\n{}",
                live_hits.len(),
                live_hits.join("\n")
            ));
        }
        ripgrep_fallback(&self.repo_root, query)
    }

    async fn exec_bash(&self, args: &Value) -> Result<(String, bool)> {
        let cmd_str = args
            .get("command")
            .and_then(Value::as_str)
            .context("missing `command`")?;

        validate_safe_shell_command(cmd_str)?;

        let mut command = if self.sandbox_bash
            && cfg!(target_os = "macos")
            && Path::new("/usr/bin/sandbox-exec").exists()
        {
            let profile = build_macos_seatbelt_profile(&self.repo_root);
            let mut c = Command::new("/usr/bin/sandbox-exec");
            c.arg("-p")
                .arg(profile)
                .arg("/bin/zsh")
                .arg("-lc")
                .arg(cmd_str);
            c
        } else {
            let mut c = Command::new("/bin/zsh");
            c.arg("-lc").arg(cmd_str);
            c
        };

        let child_fut = command
            .current_dir(&self.repo_root)
            .kill_on_drop(true)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output();

        let output = tokio::time::timeout(Duration::from_secs(90), child_fut)
            .await
            .context("command timed out after 90s")??;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let code = output.status.code().unwrap_or(-1);

        let mut combined = format!("exit_code: {code}\n");
        if !stdout.trim().is_empty() {
            combined.push_str("stdout:\n");
            combined.push_str(&truncate_middle(&stdout, 12_000));
            combined.push('\n');
        }
        if !stderr.trim().is_empty() {
            combined.push_str("stderr:\n");
            combined.push_str(&truncate_middle(&stderr, 8_000));
            combined.push('\n');
        }

        let is_verif_cmd = is_verification_command(cmd_str);
        let is_verif_fail = code != 0 && is_verif_cmd;
        Ok((combined, is_verif_fail))
    }

    async fn exec_create_pr(&self, args: &Value) -> Result<String> {
        let title = args
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .context("missing non-empty `title`")?;
        let raw_body = args
            .get("body")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        let base = args
            .get("base")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("main");
        let requested_branch = args
            .get("branch")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let commit_message = args
            .get("commit_message")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(title);
        let draft = args.get("draft").and_then(Value::as_bool).unwrap_or(false);

        let mut branch = run_cmd_capture(
            &self.repo_root,
            "git",
            &["rev-parse", "--abbrev-ref", "HEAD"],
        )
        .await
        .context("failed resolving current git branch")?;

        // Never push or open a PR directly from the base/default branch
        if branch == "main" || branch == "master" || branch == "HEAD" || branch == base {
            let new_branch = requested_branch
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("devcode/pr-{}", slugify_branch_name(title)));
            run_cmd_capture(&self.repo_root, "git", &["checkout", "-b", &new_branch])
                .await
                .with_context(|| format!("failed creating feature branch `{new_branch}`"))?;
            branch = new_branch;
        }

        // Stage & commit any pending changes in the repository/worktree
        let status = run_cmd_capture(&self.repo_root, "git", &["status", "--porcelain"]).await?;
        let mut commit_note = String::new();
        if !status.is_empty() {
            run_cmd_capture(&self.repo_root, "git", &["add", "-A"]).await?;
            run_cmd_capture(&self.repo_root, "git", &["commit", "-m", commit_message]).await?;
            let sha = run_cmd_capture(&self.repo_root, "git", &["rev-parse", "--short", "HEAD"])
                .await
                .unwrap_or_default();
            commit_note = format!("Committed changes ({sha}) on `{branch}`.\n");
        }

        // Verify there is at least 1 commit ahead of the target base branch
        let ahead_range = format!("{base}..HEAD");
        let ahead_count = run_cmd_capture(
            &self.repo_root,
            "git",
            &["rev-list", "--count", &ahead_range],
        )
        .await
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
        if ahead_count == 0 {
            anyhow::bail!(
                "branch `{branch}` has 0 commits ahead of `{base}`; make edits before calling `create_pr`"
            );
        }

        run_cmd_capture(&self.repo_root, "git", &["push", "-u", "origin", &branch])
            .await
            .with_context(|| format!("failed pushing `{branch}` to origin"))?;

        let ox_header = if self.ox.is_active() {
            self.ox.pr_header().await
        } else {
            None
        };
        let full_body = compose_pr_body(ox_header.as_deref(), raw_body, self.ox.session_url());

        let body_file = std::env::temp_dir().join(format!(
            "devcode-pr-body-{}-{}.md",
            std::process::id(),
            slugify_branch_name(title)
        ));
        fs::write(&body_file, &full_body)?;
        let body_path_str = body_file.to_string_lossy().into_owned();

        let mut gh_args = vec![
            "pr",
            "create",
            "--base",
            base,
            "--head",
            &branch,
            "--title",
            title,
            "--body-file",
            &body_path_str,
        ];
        if draft {
            gh_args.push("--draft");
        }

        let pr_res = run_cmd_capture(&self.repo_root, "gh", &gh_args).await;
        let _ = fs::remove_file(&body_file);
        let pr_url = pr_res.context("failed creating pull request via `gh pr create`")?;

        Ok(format!(
            "{commit_note}Created PR ({branch} -> {base}): {pr_url}"
        ))
    }

    async fn exec_update_pr(&self, args: &Value) -> Result<String> {
        let commit_message = args
            .get("commit_message")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("fix: update PR changes");
        let pr_target = args
            .get("pr")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let new_title = args
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let new_body = args
            .get("body")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let branch = run_cmd_capture(
            &self.repo_root,
            "git",
            &["rev-parse", "--abbrev-ref", "HEAD"],
        )
        .await
        .context("failed resolving current git branch")?;

        if branch == "main" || branch == "master" || branch == "HEAD" {
            anyhow::bail!(
                "refusing to run `update_pr` on `{branch}`; switch to a PR feature branch first"
            );
        }

        let status = run_cmd_capture(&self.repo_root, "git", &["status", "--porcelain"]).await?;
        let mut notes = Vec::new();
        if !status.is_empty() {
            run_cmd_capture(&self.repo_root, "git", &["add", "-A"]).await?;
            run_cmd_capture(&self.repo_root, "git", &["commit", "-m", commit_message]).await?;
            let sha = run_cmd_capture(&self.repo_root, "git", &["rev-parse", "--short", "HEAD"])
                .await
                .unwrap_or_default();
            notes.push(format!("Committed changes ({sha}) on `{branch}`."));
        } else {
            notes.push(format!("No uncommitted edits; pushing `{branch}`."));
        }

        run_cmd_capture(&self.repo_root, "git", &["push", "-u", "origin", &branch])
            .await
            .with_context(|| format!("failed pushing `{branch}` to origin"))?;
        notes.push(format!("Pushed `{branch}` to origin."));

        if new_title.is_some() || new_body.is_some() {
            let mut edit_args: Vec<String> = vec!["pr".to_string(), "edit".to_string()];
            if let Some(pr) = pr_target {
                edit_args.push(pr.to_string());
            }
            if let Some(t) = new_title {
                edit_args.push("--title".to_string());
                edit_args.push(t.to_string());
            }
            let mut tmp_body: Option<PathBuf> = None;
            if let Some(b) = new_body {
                let p =
                    std::env::temp_dir().join(format!("devcode-pr-edit-{}.md", std::process::id()));
                fs::write(&p, b)?;
                edit_args.push("--body-file".to_string());
                edit_args.push(p.to_string_lossy().into_owned());
                tmp_body = Some(p);
            }
            let arg_refs: Vec<&str> = edit_args.iter().map(String::as_str).collect();
            let edit_res = run_cmd_capture(&self.repo_root, "gh", &arg_refs).await;
            if let Some(p) = tmp_body {
                let _ = fs::remove_file(p);
            }
            edit_res.context("failed updating PR metadata via `gh pr edit`")?;
            notes.push("Updated PR title/body.".to_string());
        }

        let mut view_args = vec!["pr", "view"];
        if let Some(pr) = pr_target {
            view_args.push(pr);
        }
        view_args.extend(["--json", "number,url", "-q", "\"#\\(.number) \\(.url)\""]);
        if let Ok(pr_info) = run_cmd_capture(&self.repo_root, "gh", &view_args).await {
            if !pr_info.is_empty() {
                notes.push(format!("PR: {pr_info}"));
            }
        }

        Ok(notes.join("\n"))
    }

    async fn exec_pr_checks(&self, args: &Value) -> Result<String> {
        let pr_target = args
            .get("pr")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
        let timeout_secs = args
            .get("timeout_secs")
            .and_then(Value::as_u64)
            .unwrap_or(90)
            .clamp(10, 120);
        let include_failed_logs = args
            .get("include_failed_logs")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);
        let last_json: Value = loop {
            let mut view_args = vec!["pr", "view"];
            if let Some(pr) = pr_target {
                view_args.push(pr);
            }
            view_args.extend([
                "--json",
                "number,title,state,mergeable,url,statusCheckRollup",
            ]);
            let raw = run_cmd_capture(&self.repo_root, "gh", &view_args)
                .await
                .context("failed querying PR checks via `gh pr view`")?;
            let parsed: Value =
                serde_json::from_str(&raw).context("failed parsing `gh pr view` JSON")?;

            let checks = parsed
                .get("statusCheckRollup")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let any_pending = checks.is_empty()
                || checks.iter().any(|c| {
                    let st = c.get("status").and_then(Value::as_str).unwrap_or("");
                    !st.eq_ignore_ascii_case("COMPLETED")
                });

            if !wait || !any_pending || tokio::time::Instant::now() >= deadline {
                break parsed;
            }
            tokio::time::sleep(Duration::from_secs(10)).await;
        };

        let number = last_json.get("number").and_then(Value::as_u64).unwrap_or(0);
        let title = last_json.get("title").and_then(Value::as_str).unwrap_or("");
        let state = last_json.get("state").and_then(Value::as_str).unwrap_or("");
        let mergeable = last_json
            .get("mergeable")
            .and_then(Value::as_str)
            .unwrap_or("");
        let url = last_json.get("url").and_then(Value::as_str).unwrap_or("");

        let mut out =
            format!("PR #{number}: {title}\nState: {state} · Mergeable: {mergeable}\nURL: {url}\n");
        let checks = last_json
            .get("statusCheckRollup")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        if checks.is_empty() {
            out.push_str("Checks: none reported yet.\n");
            return Ok(out);
        }

        let mut failed_run_id: Option<String> = None;
        out.push_str("Checks:\n");
        for c in &checks {
            let name = c.get("name").and_then(Value::as_str).unwrap_or("check");
            let st = c.get("status").and_then(Value::as_str).unwrap_or("UNKNOWN");
            let conc = c
                .get("conclusion")
                .and_then(Value::as_str)
                .unwrap_or("PENDING");
            let details = c.get("detailsUrl").and_then(Value::as_str).unwrap_or("");
            out.push_str(&format!("- {name}: {st} / {conc}\n"));
            if failed_run_id.is_none()
                && conc.eq_ignore_ascii_case("FAILURE")
                && !details.is_empty()
            {
                failed_run_id = extract_github_run_id(details);
            }
        }

        if include_failed_logs {
            if let Some(run_id) = failed_run_id {
                if let Ok(logs) = run_cmd_capture(
                    &self.repo_root,
                    "gh",
                    &["run", "view", &run_id, "--log-failed"],
                )
                .await
                {
                    if !logs.is_empty() {
                        out.push_str(&format!(
                            "\nFailed CI log (run {run_id}):\n{}\n",
                            truncate_middle(&logs, 6_000)
                        ));
                    }
                }
            }
        }

        Ok(out)
    }
}

fn def_list_files() -> ToolDefinition {
    ToolDefinition {
        name: "list_files".to_string(),
        description: "List files and directories inside the repository (respects .gitignore). Prefer this over `ls` or `find` in bash.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Repo-relative directory path (default: \".\")." },
                "max_depth": { "type": "integer", "description": "Maximum directory traversal depth 1-6 (default: 3)." }
            }
        }),
    }
}

fn def_search_code() -> ToolDefinition {
    ToolDefinition {
        name: "search_code".to_string(),
        description: "Search symbols, call graph, or text across the repository (uses SageOx CodeDB first when active, falling back to regex search).".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "Symbol name, regex, or CodeDB query." },
                "mode": {
                    "type": "string",
                    "enum": ["search", "defs", "callers", "callees", "refs", "insights"],
                    "description": "Query mode (default: search)."
                }
            },
            "required": ["query"]
        }),
    }
}

fn def_read_file() -> ToolDefinition {
    ToolDefinition {
        name: "read_file".to_string(),
        description: "Read line-numbered contents of a file inside the repository.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Repo-relative file path." },
                "start_line": { "type": "integer", "description": "1-indexed start line." },
                "end_line": { "type": "integer", "description": "1-indexed inclusive end line." }
            },
            "required": ["path"]
        }),
    }
}

fn def_edit_file() -> ToolDefinition {
    ToolDefinition {
        name: "edit_file".to_string(),
        description: "Replace a unique exact snippet in a previously read file.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Repo-relative file path." },
                "target": { "type": "string", "description": "Exact existing text to replace." },
                "replacement": { "type": "string", "description": "Replacement text." }
            },
            "required": ["path", "target", "replacement"]
        }),
    }
}

fn def_write_file() -> ToolDefinition {
    ToolDefinition {
        name: "write_file".to_string(),
        description: "Create a new file or overwrite a previously read file.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Repo-relative file path." },
                "content": { "type": "string", "description": "Full file contents." }
            },
            "required": ["path", "content"]
        }),
    }
}

fn def_bash() -> ToolDefinition {
    ToolDefinition {
        name: "bash".to_string(),
        description: "Execute a shell command in the repository root (used for cargo/npm builds, tests, git status).".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "Shell command line." }
            },
            "required": ["command"]
        }),
    }
}

fn def_create_pr() -> ToolDefinition {
    ToolDefinition {
        name: "create_pr".to_string(),
        description: "Commit pending changes if needed, push the current feature branch (auto-branching off main/master), attach SageOx PR credit metadata when active, and open a GitHub PR via `gh pr create`.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "title": { "type": "string", "description": "Concise PR title." },
                "body": { "type": "string", "description": "Markdown PR description (summary and verification steps)." },
                "base": { "type": "string", "description": "Target base branch (default: \"main\")." },
                "branch": { "type": "string", "description": "Optional feature branch name if currently on main/master." },
                "commit_message": { "type": "string", "description": "Optional commit message if working tree has uncommitted changes." },
                "draft": { "type": "boolean", "description": "Open as a draft pull request (default: false)." }
            },
            "required": ["title", "body"]
        }),
    }
}

fn def_update_pr() -> ToolDefinition {
    ToolDefinition {
        name: "update_pr".to_string(),
        description: "Stage & commit pending changes on the current PR branch, push updates to origin, and optionally edit PR title/body via `gh pr edit`.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "commit_message": { "type": "string", "description": "Commit message for pending edits (default: \"fix: update PR changes\")." },
                "pr": { "type": "string", "description": "Optional PR number or branch (defaults to current branch's PR)." },
                "title": { "type": "string", "description": "Optional updated PR title." },
                "body": { "type": "string", "description": "Optional updated Markdown PR description." }
            }
        }),
    }
}

fn def_pr_checks() -> ToolDefinition {
    ToolDefinition {
        name: "pr_checks".to_string(),
        description: "Inspect GitHub PR CI check status (optionally waiting up to 120s for completion) and automatically fetch failing CI job logs when a check fails.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "pr": { "type": "string", "description": "Optional PR number or branch (defaults to current branch's PR)." },
                "wait": { "type": "boolean", "description": "Poll until checks finish or timeout_secs elapses (default: false)." },
                "timeout_secs": { "type": "integer", "description": "Max seconds to wait when wait=true (10-120, default: 90)." },
                "include_failed_logs": { "type": "boolean", "description": "Fetch failing GitHub Actions logs automatically (default: true)." }
            }
        }),
    }
}

fn def_ask_user() -> ToolDefinition {
    ToolDefinition {
        name: "ask_user".to_string(),
        description: "Ask the user 1–4 short clarifying questions using an interactive slide-based option selector (with custom text input and cancel support). Use ONLY when a requirement is genuinely ambiguous — never ask about things you can verify in code.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "description": "Ordered list of 1–4 concise questions.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "header": { "type": "string", "description": "Short 1–3 word tab label (e.g., \"Exit key\")." },
                            "question": { "type": "string", "description": "Clear, concise question text." },
                            "multi_select": { "type": "boolean", "description": "Allow selecting multiple options (default: false)." },
                            "options": {
                                "type": "array",
                                "description": "2–4 concrete choices (a custom 'Other' option is added automatically by the UI).",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "label": { "type": "string", "description": "Short option label." },
                                        "description": { "type": "string", "description": "Optional brief explanation." }
                                    },
                                    "required": ["label"]
                                }
                            }
                        },
                        "required": ["question", "options"]
                    }
                }
            },
            "required": ["questions"]
        }),
    }
}

fn def_load_skill() -> ToolDefinition {
    ToolDefinition {
        name: "load_skill".to_string(),
        description: "Load the full SKILL.md instructions for an installed Agent Skill by canonical name or alias (e.g., `ox-cli-plan`, `ox-plan`, `pr-monitor-and-update`). Pass an empty name to list all available skills.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Skill name or alias (e.g. \"ox-plan\", \"ox-cli-plan\", \"pr-monitor-and-update\"). Omit or leave empty to list installed skills."
                }
            }
        }),
    }
}

async fn run_cmd_capture(cwd: &Path, program: &str, args: &[&str]) -> Result<String> {
    let output = tokio::time::timeout(
        Duration::from_secs(60),
        Command::new(program)
            .args(args)
            .current_dir(cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output(),
    )
    .await
    .with_context(|| format!("`{program} {}` timed out after 60s", args.join(" ")))?
    .with_context(|| format!("failed spawning `{program}`"))?;

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if !output.status.success() {
        let detail = if !stderr.is_empty() { stderr } else { stdout };
        anyhow::bail!("`{program} {}` failed: {detail}", args.join(" "));
    }
    Ok(stdout)
}

#[must_use]
pub fn compose_pr_body(ox_header: Option<&str>, body: &str, session_url: Option<&str>) -> String {
    let mut parts = Vec::new();
    if let Some(hdr) = ox_header.map(str::trim).filter(|s| !s.is_empty()) {
        parts.push(hdr.to_string());
    }
    let clean_body = body.trim();
    if !clean_body.is_empty() {
        parts.push(clean_body.to_string());
    }
    if let Some(url) = session_url.map(str::trim).filter(|s| !s.is_empty()) {
        let trailer = format!("SageOx-Session: {url}");
        if !clean_body.contains(&trailer) {
            parts.push(trailer);
        }
    }
    parts.join("\n\n")
}

#[must_use]
pub fn slugify_branch_name(raw: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !slug.is_empty() {
            slug.push('-');
            last_dash = true;
        }
        if slug.len() >= 40 {
            break;
        }
    }
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "changes".to_string()
    } else {
        trimmed.to_string()
    }
}

fn ripgrep_collect_hits(repo_root: &Path, query: &str, max_hits: usize) -> Result<Vec<String>> {
    let re = RegexBuilder::new(query)
        .case_insensitive(true)
        .build()
        .or_else(|_| {
            RegexBuilder::new(&regex::escape(query))
                .case_insensitive(true)
                .build()
        })?;

    let mut hits = Vec::new();
    let walker = WalkBuilder::new(repo_root)
        .hidden(false)
        .git_ignore(true)
        .filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            name != ".git"
                && name != "target"
                && name != ".refs"
                && name != "node_modules"
                && name != ".claw"
        })
        .build();

    for entry in walker.flatten() {
        if hits.len() >= max_hits {
            break;
        }
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let Ok(content) = fs::read_to_string(entry.path()) else {
            continue;
        };
        let rel = entry
            .path()
            .strip_prefix(repo_root)
            .unwrap_or_else(|_| entry.path());
        for (idx, line) in content.lines().enumerate() {
            if re.is_match(line) {
                let snippet: String = line.chars().take(160).collect();
                hits.push(format!("{}:{}: {}", rel.display(), idx + 1, snippet));
                if hits.len() >= max_hits {
                    break;
                }
            }
        }
    }

    Ok(hits)
}

fn ripgrep_fallback(repo_root: &Path, query: &str) -> Result<String> {
    let hits = ripgrep_collect_hits(repo_root, query, 60)?;
    if hits.is_empty() {
        Ok(format!("[source: local-search] 0 matches for `{query}`."))
    } else {
        Ok(format!(
            "[source: local-search ({} matches)]\n{}",
            hits.len(),
            hits.join("\n")
        ))
    }
}

async fn search_untracked_files(repo_root: &Path, query: &str) -> Option<String> {
    let output = Command::new("git")
        .args(["ls-files", "--others", "--exclude-standard"])
        .current_dir(repo_root)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .await
        .ok()?;
    if !output.status.success() {
        return None;
    }

    let raw_paths = String::from_utf8_lossy(&output.stdout);
    let untracked: Vec<&str> = raw_paths
        .lines()
        .map(str::trim)
        .filter(|p| !p.is_empty() && !p.starts_with(".claw/") && !p.starts_with(".refs/"))
        .collect();
    if untracked.is_empty() {
        return None;
    }

    let re = RegexBuilder::new(query)
        .case_insensitive(true)
        .build()
        .or_else(|_| {
            RegexBuilder::new(&regex::escape(query))
                .case_insensitive(true)
                .build()
        })
        .ok()?;

    let mut hits = Vec::new();
    for rel in untracked {
        if hits.len() >= 25 {
            break;
        }
        let Ok(content) = fs::read_to_string(repo_root.join(rel)) else {
            continue;
        };
        for (idx, line) in content.lines().enumerate() {
            if re.is_match(line) {
                let snippet: String = line.chars().take(160).collect();
                hits.push(format!("{rel}:{}: {snippet}", idx + 1));
                if hits.len() >= 25 {
                    break;
                }
            }
        }
    }

    (!hits.is_empty()).then(|| hits.join("\n"))
}

fn validate_safe_shell_command(cmd: &str) -> Result<()> {
    let blocked = [
        "git reset --hard",
        "git push --force",
        "git push -f",
        "rm -rf /",
        "sudo ",
    ];
    let lower = cmd.to_ascii_lowercase();
    for pat in blocked {
        if lower.contains(pat) {
            anyhow::bail!("blocked potentially destructive command pattern `{pat}`");
        }
    }
    Ok(())
}

fn is_verification_command(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    [
        "cargo check",
        "cargo test",
        "cargo clippy",
        "cargo build",
        "pytest",
        "npm test",
        "go test",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn extract_github_run_id(details_url: &str) -> Option<String> {
    let (_, after) = details_url.split_once("/actions/runs/")?;
    let id: String = after.chars().take_while(char::is_ascii_digit).collect();
    (!id.is_empty()).then_some(id)
}

/// Resolves extra `.git` directories needed for git writes when `repo_root` is a linked worktree
/// (where `.git` is a file containing `gitdir: /path/to/main/.git/worktrees/<name>`).
fn resolve_worktree_git_dirs(repo_root: &Path) -> Vec<PathBuf> {
    let dot_git = repo_root.join(".git");
    if !dot_git.is_file() {
        return Vec::new();
    }
    let Ok(raw) = fs::read_to_string(&dot_git) else {
        return Vec::new();
    };
    let Some(gitdir_raw) = raw
        .lines()
        .find_map(|l| l.trim().strip_prefix("gitdir:"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Vec::new();
    };

    let gitdir_path = {
        let p = PathBuf::from(gitdir_raw);
        let joined = if p.is_absolute() {
            p
        } else {
            repo_root.join(p)
        };
        joined.canonicalize().unwrap_or(joined)
    };

    let mut dirs = vec![gitdir_path.clone()];

    // Linked worktrees write objects/refs/logs into the shared common `.git` dir.
    let commondir_file = gitdir_path.join("commondir");
    if let Ok(common_raw) = fs::read_to_string(&commondir_file) {
        let trimmed = common_raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            let joined = if p.is_absolute() {
                p
            } else {
                gitdir_path.join(p)
            };
            let resolved = joined.canonicalize().unwrap_or(joined);
            if !dirs.contains(&resolved) {
                dirs.push(resolved);
            }
        }
    } else if let Some(parent) = gitdir_path.parent().and_then(Path::parent) {
        let resolved = parent
            .canonicalize()
            .unwrap_or_else(|_| parent.to_path_buf());
        if !dirs.contains(&resolved) {
            dirs.push(resolved);
        }
    }

    dirs
}

fn build_macos_seatbelt_profile(repo_root: &Path) -> String {
    let root = repo_root
        .canonicalize()
        .unwrap_or_else(|_| repo_root.to_path_buf());
    let home = std::env::var("HOME").unwrap_or_else(|_| "/Users".to_string());
    let extra_git_rules: String = resolve_worktree_git_dirs(repo_root)
        .into_iter()
        .map(|d| format!("  (subpath \"{}\")\n", d.display()))
        .collect();
    format!(
        r#"(version 1)
(allow default)
(deny file-write* (subpath "/"))
(allow file-write*
  (subpath "{root}")
{extra_git_rules}  (subpath "/tmp")
  (subpath "/private/tmp")
  (subpath "/var/folders")
  (subpath "/private/var/folders")
  (subpath "{home}/.cargo")
  (subpath "{home}/.rustup")
  (subpath "{home}/.cache")
  (subpath "{home}/.local/share/sageox")
  (subpath "{home}/.config/sageox")
  (subpath "{home}/Library/Application Support/sageox")
  (literal "/dev/null")
  (literal "/dev/tty"))"#,
        root = root.display(),
        extra_git_rules = extra_git_rules,
        home = home,
    )
}

fn normalize_lexically(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn truncate_middle(s: &str, max_chars: usize) -> String {
    let total_chars = s.chars().count();
    if total_chars <= max_chars {
        return s.to_string();
    }
    let half = max_chars / 2;
    let omitted = total_chars.saturating_sub(half * 2);
    let head: String = s.chars().take(half).collect();
    let tail: String = s
        .chars()
        .rev()
        .take(half)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("{head}\n...[truncated {omitted} chars]...\n{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn enforces_read_before_edit_and_path_scope() {
        let tmp = std::env::temp_dir().join(format!("devcode-tools-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let sample = tmp.join("hello.txt");
        fs::write(&sample, "hello world\n").unwrap();

        let ox = OxRuntime::detect(&tmp, false).await;
        let exec = ToolExecutor::new(tmp.clone(), ox, false);

        // Edit before read MUST fail
        let bad_edit = ToolCall {
            id: "1".to_string(),
            name: "edit_file".to_string(),
            arguments: json!({
                "path": "hello.txt",
                "target": "world",
                "replacement": "rust"
            }),
        };
        let res1 = exec.execute(&bad_edit).await;
        assert!(res1.is_error);
        assert!(res1.output.contains("read_file"));

        // Read then edit MUST succeed
        let read_call = ToolCall {
            id: "2".to_string(),
            name: "read_file".to_string(),
            arguments: json!({ "path": "hello.txt" }),
        };
        assert!(!exec.execute(&read_call).await.is_error);

        let res2 = exec.execute(&bad_edit).await;
        assert!(!res2.is_error);
        assert_eq!(fs::read_to_string(&sample).unwrap(), "hello rust\n");

        // `list_files` and `read_file` on a directory list entries cleanly
        let list_res = exec
            .execute(&ToolCall {
                id: "3".to_string(),
                name: "list_files".to_string(),
                arguments: json!({ "path": "." }),
            })
            .await;
        assert!(!list_res.is_error);
        assert!(list_res.output.contains("hello.txt"));

        let dir_read = exec
            .execute(&ToolCall {
                id: "4".to_string(),
                name: "read_file".to_string(),
                arguments: json!({ "path": "." }),
            })
            .await;
        assert!(!dir_read.is_error);
        assert!(dir_read.output.contains("hello.txt"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn clamps_large_reads_and_deduplicates_unchanged_rereads() {
        let tmp =
            std::env::temp_dir().join(format!("devcode-tools-cap-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let big = tmp.join("big.rs");
        let content: String = (1..=400)
            .map(|i| format!("let line_{i} = {i};\n"))
            .collect();
        fs::write(&big, content).unwrap();

        let ox = OxRuntime::detect(&tmp, false).await;
        let exec = ToolExecutor::new(tmp.clone(), ox, false);

        let call = ToolCall {
            id: "1".to_string(),
            name: "read_file".to_string(),
            arguments: json!({ "path": "big.rs", "start_line": 1, "end_line": 400 }),
        };
        let first = exec.execute(&call).await;
        assert!(!first.is_error);
        assert!(first.output.contains("lines 1-220 of 400"));
        assert!(first.output.contains("capped to preserve context budget"));

        let second = exec.execute(&call).await;
        assert!(!second.is_error);
        assert!(second
            .output
            .contains("already in context above and unchanged"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn create_pr_tool_schema_and_body_composition() {
        let defs = ToolExecutor::builder_definitions();
        assert!(defs.iter().any(|d| d.name == "create_pr"));
        assert!(defs.iter().any(|d| d.name == "update_pr"));
        assert!(defs.iter().any(|d| d.name == "pr_checks"));

        assert_eq!(
            slugify_branch_name("feat(cli): Add /clear command!"),
            "feat-cli-add-clear-command"
        );
        assert_eq!(
            extract_github_run_id(
                "https://github.com/dedhaw/devcode/actions/runs/46735774588/job/142959102007"
            )
            .as_deref(),
            Some("46735774588")
        );

        let composed = compose_pr_body(
            Some("<!-- sageox:pr-header v2 -->"),
            "## Summary\nAdds /clear.",
            Some("https://sageox.ai/c/ses_123"),
        );
        assert!(composed.starts_with("<!-- sageox:pr-header v2 -->"));
        assert!(composed.ends_with("SageOx-Session: https://sageox.ai/c/ses_123"));
    }

    #[test]
    fn seatbelt_profile_grants_write_access_to_linked_worktree_git_dirs() {
        let base = std::env::temp_dir().join(format!("devcode-sb-test-{}", std::process::id()));
        let common_git = base.join("main/.git");
        let wt_git = common_git.join("worktrees/wt1");
        let wt_root = base.join("wt1");
        let _ = fs::create_dir_all(&wt_git);
        let _ = fs::create_dir_all(&wt_root);
        fs::write(wt_git.join("commondir"), "../..\n").unwrap();
        fs::write(
            wt_root.join(".git"),
            format!("gitdir: {}\n", wt_git.display()),
        )
        .unwrap();

        let profile = build_macos_seatbelt_profile(&wt_root);
        let canonical_common = common_git.canonicalize().unwrap_or(common_git);
        assert!(
            profile.contains(&canonical_common.display().to_string()),
            "expected seatbelt profile to include common .git dir: {profile}"
        );
        assert!(
            profile.contains("/.local/share/sageox"),
            "expected seatbelt profile to allow SageOx ledger writes: {profile}"
        );
        assert!(
            profile.contains("/.config/sageox"),
            "expected seatbelt profile to allow SageOx config writes: {profile}"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn load_skill_tool_resolves_canonical_names_and_aliases() {
        let tmp =
            std::env::temp_dir().join(format!("devcode-load-skill-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let skill_dir = tmp.join(".agents/skills/ox-cli-plan");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: ox-cli-plan\ndescription: Author rich HTML plans.\n---\n\nRun `ox plan enrich` first.\n",
        )
        .unwrap();

        let ox = OxRuntime::detect(&tmp, false).await;
        let exec = ToolExecutor::new(tmp.clone(), ox, false);

        let res = exec
            .execute(&ToolCall {
                id: "s1".to_string(),
                name: "load_skill".to_string(),
                arguments: json!({ "name": "ox-plan" }),
            })
            .await;
        assert!(!res.is_error, "unexpected error: {}", res.output);
        assert!(res.output.contains("Skill `ox-cli-plan`"));
        assert!(res.output.contains("Run `ox plan enrich` first."));

        let missing = exec
            .execute(&ToolCall {
                id: "s2".to_string(),
                name: "load_skill".to_string(),
                arguments: json!({ "name": "nonexistent-skill-xyz" }),
            })
            .await;
        assert!(missing.is_error);
        assert!(missing.output.contains("not found"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
