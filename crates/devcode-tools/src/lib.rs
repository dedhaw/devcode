use std::collections::VecDeque;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use devcode_core::process::{terminate_process_group, NONINTERACTIVE_ENV};
use devcode_core::{ReadTracker, ToolCall, ToolDefinition};
use devcode_ox::{CodeQueryKind, OxCodeOutcome, OxRuntime};
use ignore::WalkBuilder;
use regex::RegexBuilder;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

mod pr_staging;
use pr_staging::PendingBaseline;

const BASH_DEFAULT_TIMEOUT_SECS: u64 = 120;
/// Session worktrees start without `target/` / `node_modules`, so the first build is cold.
const BASH_VERIFICATION_TIMEOUT_SECS: u64 = 300;
const BASH_MAX_TIMEOUT_SECS: u64 = 600;
/// Per-stream capture cap (head + tail kept) so a runaway command cannot exhaust memory.
const CAPTURE_CAP_BYTES: usize = 256 * 1024;
/// How long to keep draining pipes after the process exits; background jobs may hold them open.
const PIPE_DRAIN_GRACE: Duration = Duration::from_millis(400);
const SEARCH_DEADLINE: Duration = Duration::from_secs(10);
const SEARCH_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
const SEARCH_LIVE_HITS: usize = 25;
const SEARCH_MAX_HITS: usize = 60;
const READ_MAX_FILE_BYTES: u64 = 8 * 1024 * 1024;
const READ_MAX_LINE_CHARS: usize = 1_000;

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
    pending_baseline: Arc<PendingBaseline>,
}

impl ToolExecutor {
    #[must_use]
    pub fn new(repo_root: PathBuf, ox: OxRuntime, sandbox_bash: bool) -> Self {
        Self {
            repo_root,
            read_tracker: ReadTracker::new(),
            ox,
            sandbox_bash,
            pending_baseline: Arc::default(),
        }
    }

    /// Remembers the files that are pending right now as the user's own, so `create_pr` and
    /// `update_pr` leave them out. Call once at session start, before any tool runs.
    #[must_use]
    pub fn with_pending_baseline(mut self) -> Self {
        self.pending_baseline = Arc::new(PendingBaseline::capture(&self.repo_root));
        self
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
        if call.name == "bash" {
            return self
                .exec_bash(&call.arguments)
                .await
                .unwrap_or_else(|err| ToolOutcome {
                    output: format!("ERROR: {err:#}"),
                    is_error: true,
                    is_verification_failure: false,
                });
        }
        let res = match call.name.as_str() {
            "list_files" => self
                .run_blocking(&call.arguments, Self::exec_list_files)
                .await
                .map(|s| (s, false)),
            "read_file" => self
                .run_blocking(&call.arguments, Self::exec_read_file)
                .await
                .map(|s| (s, false)),
            "write_file" => self
                .run_blocking(&call.arguments, Self::exec_write_file)
                .await
                .map(|s| (s, false)),
            "edit_file" => self
                .run_blocking(&call.arguments, Self::exec_edit_file)
                .await
                .map(|s| (s, false)),
            "search_code" => self
                .exec_search_code(&call.arguments)
                .await
                .map(|s| (s, false)),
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
            "load_skill" => self
                .run_blocking(&call.arguments, Self::exec_load_skill)
                .await
                .map(|s| (s, false)),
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

    /// Runs a synchronous filesystem tool off the async task: the CLI polls the turn
    /// future in the same loop as key and animation events, so blocking here would
    /// freeze the spinner and Ctrl+C.
    async fn run_blocking(
        &self,
        args: &Value,
        f: fn(&Self, &Value) -> Result<String>,
    ) -> Result<String> {
        let this = self.clone();
        let args = args.clone();
        tokio::task::spawn_blocking(move || f(&this, &args))
            .await
            .context("tool task failed")?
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
        if meta.len() > READ_MAX_FILE_BYTES {
            anyhow::bail!(
                "`{path_str}` is {} bytes — too large for read_file; use search_code to locate the relevant lines",
                meta.len()
            );
        }
        let bytes =
            fs::read(&path).with_context(|| format!("failed reading `{}`", path.display()))?;
        if looks_binary(&bytes) {
            anyhow::bail!(
                "`{path_str}` looks like a binary file ({} bytes); read_file only returns text",
                bytes.len()
            );
        }
        let raw = String::from_utf8(bytes)
            .map_err(|_| anyhow::anyhow!("`{path_str}` is not valid UTF-8 text"))?;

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
                "File: {} (lines {start}-{line_capped_end} of {}) — already in context above and unchanged. If that earlier output was compacted or is no longer visible, repeat this exact read_file call to get the content.",
                path_str,
                lines.len()
            ));
        }

        let mut body = String::new();
        let mut actual_end = start - 1;
        let mut hit_char_cap = false;
        for (idx, line) in lines[(start - 1)..line_capped_end].iter().enumerate() {
            // Cap each line so a minified / generated one-liner cannot blow the budget.
            let formatted = if line.chars().nth(READ_MAX_LINE_CHARS).is_some() {
                let shown: String = line.chars().take(READ_MAX_LINE_CHARS).collect();
                format!(
                    "{:>4} | {shown}...[line truncated: {} chars total]\n",
                    start + idx,
                    line.chars().count()
                )
            } else {
                format!("{:>4} | {}\n", start + idx, line)
            };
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

        // 1. For exact text/definition queries, collect live working-tree matches first so
        //    uncommitted edits and exact multi-word signatures always have exact line numbers.
        //    One bounded walk serves both the CodeDB fusion and the local fallback.
        let wants_live =
            !query.is_empty() && matches!(kind, CodeQueryKind::Search | CodeQueryKind::Defs);
        let local = if wants_live {
            Some(run_local_search(&self.repo_root, query).await)
        } else {
            None
        };
        let live_hits: &[String] = local
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .map_or(&[], |l| &l.hits[..l.hits.len().min(SEARCH_LIVE_HITS)]);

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
        let local = match local {
            Some(res) => res?,
            None => run_local_search(&self.repo_root, query).await?,
        };
        Ok(format_local_search(query, &local))
    }

    async fn exec_bash(&self, args: &Value) -> Result<ToolOutcome> {
        let cmd_str = args
            .get("command")
            .and_then(Value::as_str)
            .context("missing `command`")?;

        validate_safe_shell_command(cmd_str)?;

        // `verify: true` lets a caller that knows the command is a verification step
        // (swarm's final_verify) get exit-code pass/fail whatever the command looks like.
        let is_verif_cmd = args.get("verify").and_then(Value::as_bool).unwrap_or(false)
            || is_verification_command(cmd_str);
        let limit_secs = bash_timeout_secs(args.get("timeout_secs"), is_verif_cmd);

        // pipefail: `cargo test 2>&1 | tail` must report the test failure, not tail's success.
        let script = bash_script(cmd_str, is_verif_cmd);
        let (shell, flags) = shell_invocation();
        let mut shell_args: Vec<&str> = flags.to_vec();
        shell_args.push(script.as_str());
        let sandboxed = self.sandbox_bash
            && cfg!(target_os = "macos")
            && Path::new("/usr/bin/sandbox-exec").exists();
        let mut command = if sandboxed {
            let profile = build_macos_seatbelt_profile(&self.repo_root);
            let mut c = Command::new("/usr/bin/sandbox-exec");
            c.arg("-p").arg(profile).arg(shell).args(&shell_args);
            c
        } else {
            let mut c = Command::new(shell);
            c.args(&shell_args);
            c
        };
        command.current_dir(&self.repo_root);

        let captured = run_captured(command, Duration::from_secs(limit_secs))
            .await
            .context("failed spawning shell")?;
        Ok(format_bash_outcome(
            &captured,
            limit_secs,
            is_verif_cmd,
            sandboxed,
        ))
    }

    /// Commits the pending changes that belong to this session. Returns the new commit's
    /// short sha (`None` when there was nothing to commit) and a note on files left out.
    async fn commit_session_changes(
        &self,
        args: &Value,
        message: &str,
    ) -> Result<(Option<String>, Option<String>)> {
        let include: Vec<String> = args
            .get("include_files")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let baseline = Arc::clone(&self.pending_baseline);
        let root = self.repo_root.clone();
        let plan = tokio::task::spawn_blocking(move || baseline.split(&root, &include))
            .await
            .context("staging task failed")?
            .context("failed listing pending changes via `git status`")?;
        let note = plan.left_out_note();
        if plan.commit.is_empty() {
            return Ok((None, note));
        }

        if plan.left_out.is_empty() {
            run_cmd_capture(&self.repo_root, "git", &["add", "-A"]).await?;
            run_cmd_capture(&self.repo_root, "git", &["commit", "-m", message]).await?;
        } else {
            // Naming the paths on `commit` too keeps out anything the user had staged.
            let specs: Vec<String> = plan
                .commit
                .iter()
                .map(|path| format!(":(top,literal){path}"))
                .collect();
            let mut add = vec!["add", "-A", "--"];
            add.extend(specs.iter().map(String::as_str));
            run_cmd_capture(&self.repo_root, "git", &add).await?;
            let mut commit = vec!["commit", "-m", message, "--only", "--"];
            commit.extend(specs.iter().map(String::as_str));
            run_cmd_capture(&self.repo_root, "git", &commit).await?;
        }
        let sha = run_cmd_capture(&self.repo_root, "git", &["rev-parse", "--short", "HEAD"])
            .await
            .unwrap_or_default();
        Ok((Some(sha), note))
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

        let (committed, left_out) = self.commit_session_changes(args, commit_message).await?;
        let mut commit_note = String::new();
        if let Some(sha) = committed {
            commit_note = format!("Committed changes ({sha}) on `{branch}`.\n");
        }
        if let Some(note) = &left_out {
            commit_note.push_str(note);
            commit_note.push('\n');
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
                "branch `{branch}` has 0 commits ahead of `{base}`; make edits before calling `create_pr`{}",
                left_out.map(|note| format!(". {note}")).unwrap_or_default()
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

        let (committed, left_out) = self.commit_session_changes(args, commit_message).await?;
        let mut notes = vec![match committed {
            Some(sha) => format!("Committed changes ({sha}) on `{branch}`."),
            None => format!("No new edits to commit; pushing `{branch}`."),
        }];
        notes.extend(left_out);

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

        let started = tokio::time::Instant::now();
        let deadline = started + Duration::from_secs(timeout_secs);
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
            // An empty rollup usually means the repo has no CI at all: allow a short grace
            // period for checks to register instead of sitting out the whole timeout.
            let any_pending = if checks.is_empty() {
                started.elapsed() < EMPTY_ROLLUP_GRACE
            } else {
                checks.iter().any(|c| !summarize_check(c).done)
            };

            let now = tokio::time::Instant::now();
            if !wait || !any_pending || now >= deadline {
                break parsed;
            }
            tokio::time::sleep(Duration::from_secs(10).min(deadline - now)).await;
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
            out.push_str("Checks: none reported (this repository may have no CI configured).\n");
            return Ok(out);
        }

        let mut failed_run_id: Option<String> = None;
        out.push_str("Checks:\n");
        for c in &checks {
            let check = summarize_check(c);
            out.push_str(&format!("- {}: {}\n", check.name, check.label));
            if failed_run_id.is_none() && check.failed {
                failed_run_id = extract_github_run_id(&check.details_url);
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
        description: "Execute a non-interactive shell command in the repository root (used for cargo/npm builds, tests, git status). Start servers in the background with output redirected (`cmd > /tmp/out.log 2>&1 &`).".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "Shell command line." },
                "timeout_secs": { "type": "integer", "description": "Seconds before the command is killed (default 120; 300 for build/test commands; max 600)." }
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
                "include_files": { "type": "array", "items": { "type": "string" }, "description": "Files that were already changed before this session and should be committed too. They are left out by default." },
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
                "include_files": { "type": "array", "items": { "type": "string" }, "description": "Files that were already changed before this session and should be committed too. They are left out by default." },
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

/// Bounded head + tail byte buffer for a child's output stream.
struct CappedBuf {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    dropped: usize,
    half: usize,
}

impl CappedBuf {
    fn new(cap: usize) -> Self {
        Self {
            head: Vec::new(),
            tail: VecDeque::new(),
            dropped: 0,
            half: (cap / 2).max(1),
        }
    }

    fn push(&mut self, chunk: &[u8]) {
        let room = self.half.saturating_sub(self.head.len()).min(chunk.len());
        let (to_head, rest) = chunk.split_at(room);
        self.head.extend_from_slice(to_head);
        self.tail.extend(rest);
        if self.tail.len() > self.half {
            let over = self.tail.len() - self.half;
            self.tail.drain(..over);
            self.dropped += over;
        }
    }

    fn into_string(self) -> String {
        let mut out = String::from_utf8_lossy(&self.head).into_owned();
        if self.dropped > 0 {
            out.push_str(&format!(
                "\n...[dropped {} bytes of output]...\n",
                self.dropped
            ));
        }
        let tail: Vec<u8> = self.tail.into();
        out.push_str(&String::from_utf8_lossy(&tail));
        out
    }
}

async fn pump<R: AsyncRead + Unpin>(reader: Option<R>, buf: &mut CappedBuf) {
    let Some(mut reader) = reader else {
        return;
    };
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => buf.push(&chunk[..n]),
        }
    }
}

/// Terminates the child's whole process group unless disarmed. Lives in `Drop` because
/// a turn is cancelled (Ctrl+C) by dropping its future mid-await.
struct ProcessGroupGuard(Option<u32>);

impl ProcessGroupGuard {
    fn disarm(&mut self) {
        self.0 = None;
    }

    fn terminate(&mut self) {
        if let Some(pgid) = self.0.take() {
            terminate_process_group(pgid);
        }
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.terminate();
    }
}

/// `status` is `None` when the command hit its deadline and was killed.
struct Captured {
    status: Option<std::process::ExitStatus>,
    stdout: String,
    stderr: String,
}

/// Runs `command` non-interactively in its own process group, capturing bounded output
/// incrementally so a timeout still returns what was printed. Waits for the process to
/// exit rather than for pipe EOF, so a backgrounded job holding the pipes cannot stall
/// the step; on timeout or cancellation the whole group is terminated.
async fn run_captured(mut command: Command, limit: Duration) -> std::io::Result<Captured> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .envs(NONINTERACTIVE_ENV.iter().copied())
        // On unix the group guard does the killing (SIGTERM first so git can drop its locks).
        .kill_on_drop(cfg!(not(unix)));
    #[cfg(unix)]
    command.process_group(0);

    let mut child = command.spawn()?;
    let mut guard = ProcessGroupGuard(child.id());
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let mut out_buf = CappedBuf::new(CAPTURE_CAP_BYTES);
    let mut err_buf = CappedBuf::new(CAPTURE_CAP_BYTES);

    let status = {
        let read_out = pump(stdout_pipe, &mut out_buf);
        let read_err = pump(stderr_pipe, &mut err_buf);
        let deadline = tokio::time::sleep(limit);
        tokio::pin!(read_out, read_err, deadline);
        let (mut out_done, mut err_done) = (false, false);

        let waited = loop {
            tokio::select! {
                res = child.wait() => break Some(res),
                () = &mut read_out, if !out_done => out_done = true,
                () = &mut read_err, if !err_done => err_done = true,
                () = &mut deadline => break None,
            }
        };

        let status = match waited {
            Some(res) => {
                guard.disarm();
                Some(res?)
            }
            None => {
                guard.terminate();
                let _ = tokio::time::timeout(Duration::from_secs(3), child.wait()).await;
                let _ = child.start_kill();
                None
            }
        };

        let _ = tokio::time::timeout(PIPE_DRAIN_GRACE, async {
            tokio::join!(
                async {
                    if !out_done {
                        (&mut read_out).await;
                    }
                },
                async {
                    if !err_done {
                        (&mut read_err).await;
                    }
                }
            )
        })
        .await;
        status
    };

    Ok(Captured {
        status,
        stdout: out_buf.into_string(),
        stderr: err_buf.into_string(),
    })
}

/// Accepts the integer the schema asks for plus the float / string forms local models emit.
fn bash_timeout_secs(raw: Option<&Value>, is_verification: bool) -> u64 {
    let requested = raw.and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_f64().filter(|f| *f >= 1.0).map(|f| f as u64))
            .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
    });
    requested
        .unwrap_or(if is_verification {
            BASH_VERIFICATION_TIMEOUT_SECS
        } else {
            BASH_DEFAULT_TIMEOUT_SECS
        })
        .clamp(1, BASH_MAX_TIMEOUT_SECS)
}

/// With pipefail, `cargo test | head -5` fails although every test passed: head exits
/// early and the test binary (Rust ignores SIGPIPE) dies of EPIPE with 101. This `head`
/// reads the rest of the pipe after printing, so the upstream stage ends on its own.
/// `function` form: an alias for `head` in the user's profile must not expand here.
const HEAD_DRAIN_PRELUDE: &str = "function head { command head \"$@\"; local rc=$?; [[ -p /dev/stdin ]] && cat >/dev/null; return $rc; }; ";

/// The shell the `bash` tool runs and the flags placed before the script. zsh where it
/// exists (macOS), else bash; both take `-o pipefail`. Plain `sh` is the last resort and
/// gets no pipefail, which dash does not reliably accept.
fn shell_invocation() -> (&'static str, &'static [&'static str]) {
    const PIPEFAIL: &[&str] = &["-o", "pipefail", "-lc"];
    for shell in ["/bin/zsh", "/usr/bin/zsh", "/bin/bash", "/usr/bin/bash"] {
        if Path::new(shell).exists() {
            return (shell, PIPEFAIL);
        }
    }
    ("/bin/sh", &["-c"])
}

fn bash_script(cmd: &str, is_verification: bool) -> String {
    if is_verification && cmd.contains("head") {
        format!("{HEAD_DRAIN_PRELUDE}{cmd}")
    } else {
        cmd.to_string()
    }
}

/// Exit status zsh reports (with pipefail) when an upstream stage died of SIGPIPE
/// because a downstream `head` closed the pipe; says nothing about success.
const SIGPIPE_EXIT_CODE: i32 = 141;

fn format_bash_outcome(
    captured: &Captured,
    limit_secs: u64,
    is_verification: bool,
    sandboxed: bool,
) -> ToolOutcome {
    let code = captured.status.map(|s| s.code().unwrap_or(-1));
    let mut combined = match code {
        Some(SIGPIPE_EXIT_CODE) => format!(
            "exit_code: {SIGPIPE_EXIT_CODE} (a pipeline stage was cut off by SIGPIPE, e.g. by `| head`; not a failure by itself)\n"
        ),
        Some(code) => format!("exit_code: {code}\n"),
        None => format!("exit_code: timeout (killed after {limit_secs}s)\n"),
    };
    if !captured.stdout.trim().is_empty() {
        combined.push_str("stdout:\n");
        combined.push_str(&truncate_middle(&captured.stdout, 12_000));
        combined.push('\n');
    }
    if !captured.stderr.trim().is_empty() {
        combined.push_str("stderr:\n");
        combined.push_str(&truncate_middle(&captured.stderr, 8_000));
        combined.push('\n');
    }
    if code.is_none() {
        combined.push_str(&format!(
            "[timed out after {limit_secs}s; the command and its child processes were killed. Partial output is above. If it needs longer, call bash again with a larger `timeout_secs` (max {BASH_MAX_TIMEOUT_SECS}), or run a narrower command.]\n"
        ));
    }
    if sandboxed
        && code != Some(0)
        && [&captured.stdout, &captured.stderr]
            .iter()
            .any(|s| s.contains("peration not permitted") || s.contains("EPERM"))
    {
        combined.push_str(
            "[devcode sandbox: bash may only write inside the repository, temp dirs and common tool caches, and may not read stored credentials (~/.ssh keys, ~/.aws, ...) or install programs into ~/.cargo/bin and similar. If this command needs that, the user can set `sandbox_bash = false` in the devcode config.]\n",
        );
    }

    let failed = !matches!(code, Some(0 | SIGPIPE_EXIT_CODE));
    ToolOutcome {
        output: combined,
        is_error: code.is_none() || (failed && is_verification),
        is_verification_failure: failed && is_verification,
    }
}

/// Commits (hooks), pushes and log downloads legitimately run long; plain queries do not.
fn cmd_capture_timeout(program: &str, args: &[&str]) -> Duration {
    let slow = match (program, args.first().copied()) {
        ("git", Some("commit" | "push")) => true,
        ("gh", Some("run")) => true,
        ("gh", Some("pr")) => args.get(1) == Some(&"create"),
        _ => false,
    };
    Duration::from_secs(if slow { 180 } else { 60 })
}

async fn run_cmd_capture(cwd: &Path, program: &str, args: &[&str]) -> Result<String> {
    let limit = cmd_capture_timeout(program, args);
    let mut command = Command::new(program);
    command.args(args).current_dir(cwd);
    let captured = run_captured(command, limit)
        .await
        .with_context(|| format!("failed spawning `{program}`"))?;

    let stdout = captured.stdout.trim().to_string();
    let stderr = captured.stderr.trim().to_string();
    let Some(status) = captured.status else {
        let detail = if stderr.is_empty() { &stdout } else { &stderr };
        anyhow::bail!(
            "`{program} {}` timed out after {}s and was killed{}",
            args.join(" "),
            limit.as_secs(),
            if detail.is_empty() {
                String::new()
            } else {
                format!(": {}", truncate_middle(detail, 2_000))
            }
        );
    };
    if !status.success() {
        let detail = if !stderr.is_empty() { stderr } else { stdout };
        anyhow::bail!("`{program} {}` failed: {detail}", args.join(" "));
    }
    Ok(stdout)
}

const EMPTY_ROLLUP_GRACE: Duration = Duration::from_secs(30);

struct CheckSummary {
    name: String,
    label: String,
    details_url: String,
    done: bool,
    failed: bool,
}

/// `statusCheckRollup` mixes Actions check runs (`status` / `conclusion`) with legacy
/// commit statuses (`context` / `state`); the latter never carry `status`.
fn summarize_check(check: &Value) -> CheckSummary {
    let text = |key: &str| {
        check
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    };
    let name = text("name").or_else(|| text("context")).unwrap_or("check");
    let details_url = text("detailsUrl")
        .or_else(|| text("targetUrl"))
        .unwrap_or("");

    let (label, done, failed) = match (text("status"), text("state")) {
        (None, Some(state)) => {
            let state = state.to_ascii_uppercase();
            let done = !matches!(state.as_str(), "PENDING" | "EXPECTED");
            let failed = matches!(state.as_str(), "FAILURE" | "ERROR");
            (state, done, failed)
        }
        (status, _) => {
            let status = status.unwrap_or("UNKNOWN");
            let conclusion = text("conclusion").unwrap_or("PENDING");
            (
                format!("{status} / {conclusion}"),
                status.eq_ignore_ascii_case("COMPLETED"),
                conclusion.eq_ignore_ascii_case("FAILURE"),
            )
        }
    };

    CheckSummary {
        name: name.to_string(),
        label,
        details_url: details_url.to_string(),
        done,
        failed,
    }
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

#[derive(Debug, Default)]
struct LocalSearch {
    hits: Vec<String>,
    /// The walk stopped at its deadline, so `hits` may be incomplete.
    timed_out: bool,
}

fn build_search_regex(query: &str) -> Result<regex::Regex> {
    Ok(RegexBuilder::new(query)
        .case_insensitive(true)
        .build()
        .or_else(|_| {
            RegexBuilder::new(&regex::escape(query))
                .case_insensitive(true)
                .build()
        })?)
}

fn looks_binary(bytes: &[u8]) -> bool {
    bytes[..bytes.len().min(8192)].contains(&0)
}

/// Returns the file's text, or `None` for anything not worth grepping (oversized
/// assets and data dumps, binaries, non-UTF-8).
fn read_searchable_text(path: &Path) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > SEARCH_MAX_FILE_BYTES {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    if looks_binary(&bytes) {
        return None;
    }
    String::from_utf8(bytes).ok()
}

fn collect_file_hits(
    path: &Path,
    rel: &str,
    re: &regex::Regex,
    max_hits: usize,
    hits: &mut Vec<String>,
) {
    let Some(content) = read_searchable_text(path) else {
        return;
    };
    for (idx, line) in content.lines().enumerate() {
        if hits.len() >= max_hits {
            break;
        }
        if re.is_match(line) {
            let snippet: String = line.chars().take(160).collect();
            hits.push(format!("{rel}:{}: {snippet}", idx + 1));
        }
    }
}

/// Stops a blocking search when its deadline passes or the awaiting future is dropped.
struct SearchBudget {
    deadline: Instant,
    cancelled: Arc<AtomicBool>,
}

impl SearchBudget {
    fn exhausted(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed) || Instant::now() >= self.deadline
    }
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn ripgrep_collect_hits(
    repo_root: &Path,
    query: &str,
    max_hits: usize,
    budget: &SearchBudget,
) -> Result<LocalSearch> {
    let re = build_search_regex(query)?;

    let mut out = LocalSearch::default();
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
                && name != ".devcode"
        })
        .build();

    for entry in walker.flatten() {
        if out.hits.len() >= max_hits {
            break;
        }
        if budget.exhausted() {
            out.timed_out = true;
            break;
        }
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let rel = entry
            .path()
            .strip_prefix(repo_root)
            .unwrap_or_else(|_| entry.path())
            .display()
            .to_string();
        collect_file_hits(entry.path(), &rel, &re, max_hits, &mut out.hits);
    }

    Ok(out)
}

/// Walks the working tree on the blocking pool with a hard deadline so a large
/// repository can never freeze the UI task.
async fn run_local_search(repo_root: &Path, query: &str) -> Result<LocalSearch> {
    let cancelled = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancelled));
    let budget = SearchBudget {
        deadline: Instant::now() + SEARCH_DEADLINE,
        cancelled,
    };
    let root = repo_root.to_path_buf();
    let query = query.to_string();
    tokio::task::spawn_blocking(move || {
        ripgrep_collect_hits(&root, &query, SEARCH_MAX_HITS, &budget)
    })
    .await
    .context("local search task failed")?
}

fn format_local_search(query: &str, local: &LocalSearch) -> String {
    let note = if local.timed_out {
        format!(
            "\n[search stopped after {}s — results may be incomplete; narrow the query]",
            SEARCH_DEADLINE.as_secs()
        )
    } else {
        String::new()
    };
    if local.hits.is_empty() {
        format!("[source: local-search] 0 matches for `{query}`.{note}")
    } else {
        format!(
            "[source: local-search ({} matches)]\n{}{note}",
            local.hits.len(),
            local.hits.join("\n")
        )
    }
}

async fn search_untracked_files(repo_root: &Path, query: &str) -> Option<String> {
    let mut ls_files = Command::new("git");
    ls_files
        .args(["ls-files", "--others", "--exclude-standard"])
        .current_dir(repo_root);
    let listing = run_captured(ls_files, Duration::from_secs(10)).await.ok()?;
    if !listing.status.is_some_and(|s| s.success()) {
        return None;
    }

    let untracked: Vec<String> = listing
        .stdout
        .lines()
        .map(str::trim)
        .filter(|p| {
            !p.is_empty()
                && !p.starts_with(".claw/")
                && !p.starts_with(".refs/")
                && !p.starts_with(".devcode/")
        })
        .map(ToString::to_string)
        .collect();
    if untracked.is_empty() {
        return None;
    }

    let re = build_search_regex(query).ok()?;
    let cancelled = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancelled));
    let budget = SearchBudget {
        deadline: Instant::now() + SEARCH_DEADLINE,
        cancelled,
    };
    let root = repo_root.to_path_buf();
    let hits = tokio::task::spawn_blocking(move || {
        let mut hits = Vec::new();
        for rel in &untracked {
            if hits.len() >= SEARCH_LIVE_HITS || budget.exhausted() {
                break;
            }
            collect_file_hits(&root.join(rel), rel, &re, SEARCH_LIVE_HITS, &mut hits);
        }
        hits
    })
    .await
    .ok()?;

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
    if let Some(what) = destructive_git_command(cmd) {
        anyhow::bail!("blocked potentially destructive command: {what}");
    }
    Ok(())
}

/// Finds a force push or hard reset however its arguments are ordered or spelled
/// (`git push origin main --force`, `git -C dir push -uf`, `git push origin +main`).
/// This catches mistakes; it is not a boundary against a command built to hide itself.
fn destructive_git_command(cmd: &str) -> Option<&'static str> {
    let joined = cmd.replace("\\\n", "");
    split_shell_segments(&joined).iter().find_map(|segment| {
        let words = shell_words(segment);
        let program = |word: &str| {
            let word = word.trim_start_matches(['(', '{', '$', '`']);
            word.rsplit('/').next().unwrap_or(word).to_ascii_lowercase()
        };
        // `bash -c '...'` / `eval '...'`: check the script that is run.
        if words
            .iter()
            .any(|w| matches!(program(w).as_str(), "sh" | "bash" | "zsh" | "dash" | "eval"))
        {
            let nested = words
                .iter()
                .filter(|w| w.len() < segment.len() && w.contains(char::is_whitespace))
                .find_map(|script| destructive_git_command(script));
            if nested.is_some() {
                return nested;
            }
        }
        words
            .iter()
            .enumerate()
            .filter(|(_, w)| program(w) == "git")
            .find_map(|(i, _)| destructive_git_args(&words[i + 1..]))
    })
}

fn destructive_git_args(args: &[String]) -> Option<&'static str> {
    let mut args = args
        .iter()
        .map(|a| a.trim_end_matches([')', '}', '`']))
        .filter(|a| !a.is_empty());
    let subcommand = loop {
        match args.next()? {
            "-C" | "-c" | "--git-dir" | "--work-tree" | "--namespace" => {
                args.next();
            }
            option if option.starts_with('-') => {}
            word => break word,
        }
    };
    // git accepts any unambiguous prefix of a long option, hence `--for` and `--ha`.
    match subcommand {
        "push" => args
            .any(|a| {
                a.starts_with("--for")
                    || a.starts_with("--mi")
                    || (a.starts_with('+') && a.len() > 1)
                    || is_short_force_flag(a)
            })
            .then_some("`git push` that overwrites remote history"),
        "reset" => args
            .any(|a| a.starts_with("--ha"))
            .then_some("`git reset --hard`"),
        _ => None,
    }
}

/// `-f` alone or bundled (`-uf`). What follows `o` in a bundle is that option's value.
fn is_short_force_flag(arg: &str) -> bool {
    arg.strip_prefix('-')
        .filter(|rest| !rest.starts_with('-'))
        .is_some_and(|rest| rest.chars().take_while(|c| *c != 'o').any(|c| c == 'f'))
}

/// Splits a shell line into simple commands at `;`, `&`, `|` and newlines outside quotes.
fn split_shell_segments(cmd: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for ch in cmd.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            continue;
        }
        match (quote, ch) {
            (None | Some('"'), '\\') => {
                escaped = true;
                current.push(ch);
            }
            (None, '\'' | '"') => {
                quote = Some(ch);
                current.push(ch);
            }
            (Some(q), c) if c == q => {
                quote = None;
                current.push(ch);
            }
            (None, ';' | '&' | '|' | '\n') => segments.push(std::mem::take(&mut current)),
            _ => current.push(ch),
        }
    }
    segments.push(current);
    segments
}

/// True when one simple command of the line *runs* a build / test tool. Matching on the
/// leading command (not a substring) keeps `grep "cargo test" .` from counting.
pub fn is_verification_command(cmd: &str) -> bool {
    split_shell_segments(&cmd.to_ascii_lowercase())
        .iter()
        .any(|segment| segment_is_verification(segment))
}

/// Splits one simple command into words: quotes group and are removed, backslash escapes.
fn shell_words(segment: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut in_word = false;
    let mut quote: Option<char> = None;
    let mut chars = segment.chars();
    while let Some(ch) = chars.next() {
        match (quote, ch) {
            (None | Some('"'), '\\') => {
                if let Some(next) = chars.next() {
                    current.push(next);
                    in_word = true;
                }
            }
            (None, '\'' | '"') => {
                quote = Some(ch);
                in_word = true;
            }
            (Some(q), c) if c == q => quote = None,
            (None, c) if c.is_whitespace() => {
                if in_word {
                    words.push(std::mem::take(&mut current));
                    in_word = false;
                }
            }
            _ => {
                current.push(ch);
                in_word = true;
            }
        }
    }
    if in_word {
        words.push(current);
    }
    words
}

fn segment_is_verification(segment: &str) -> bool {
    let words = shell_words(segment);
    let mut tokens: Vec<&str> = words
        .iter()
        .map(|t| {
            t.trim_start_matches(['(', '{'])
                .trim_end_matches([')', '}'])
        })
        .filter(|t| !t.is_empty())
        .collect();

    // Strip env assignments, harmless wrappers and package-runner prefixes.
    loop {
        match tokens.as_slice() {
            [first, ..] if first.contains('=') && !first.starts_with('-') => {
                tokens.remove(0);
            }
            ["time" | "env" | "nice" | "command" | "exec" | "nohup" | "npx" | "bunx", ..] => {
                tokens.remove(0);
            }
            ["timeout" | "gtimeout", ..] => {
                tokens.remove(0);
                while tokens.first().is_some_and(|t| t.starts_with('-')) {
                    let takes_value = matches!(tokens[0], "-k" | "-s");
                    tokens.drain(..(1 + usize::from(takes_value)).min(tokens.len()));
                }
                // The duration.
                if !tokens.is_empty() {
                    tokens.remove(0);
                }
            }
            ["uv" | "poetry" | "pipenv" | "pdm" | "hatch", "run", ..]
            | ["python" | "python3", "-m", ..] => {
                tokens.drain(..2);
            }
            _ => break,
        }
    }

    let Some((&program, rest)) = tokens.split_first() else {
        return false;
    };
    let program = program.rsplit('/').next().unwrap_or(program);
    if matches!(program, "sh" | "bash" | "zsh" | "dash") {
        // `bash -c 'cargo test'`, `zsh -lc "..."`: classify the script that is run.
        return rest
            .iter()
            .position(|t| t.starts_with('-') && !t.starts_with("--") && t.ends_with('c'))
            .and_then(|i| rest.get(i + 1))
            .is_some_and(|script| is_verification_command(script));
    }
    let mut words = rest
        .iter()
        .copied()
        .filter(|t| !t.starts_with('-') && !t.starts_with('+'));
    match program {
        "cargo" => match words.next() {
            Some("check" | "test" | "clippy" | "build" | "nextest") => true,
            Some("fmt") => rest.contains(&"--check"),
            _ => false,
        },
        "pytest" | "unittest" | "tsc" | "jest" | "vitest" => true,
        "go" => matches!(words.next(), Some("test" | "build" | "vet")),
        "swift" => matches!(words.next(), Some("test" | "build")),
        "make" | "gmake" | "just" => {
            matches!(words.next(), Some("test" | "check" | "build" | "lint"))
        }
        "npm" | "pnpm" | "yarn" | "bun" => match words.next() {
            Some("test") => true,
            Some("run") => words.next().is_some_and(is_verification_script),
            _ => false,
        },
        _ => false,
    }
}

/// `npm run <script>` names that build, test or lint (`test:unit`, `lint:fix`, ...).
fn is_verification_script(script: &str) -> bool {
    let name = script.split(':').next().unwrap_or(script);
    name.starts_with("test") || matches!(name, "build" | "lint" | "typecheck" | "check")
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

/// Bash may write broadly but must not read stored credentials or plant a program that
/// runs outside the sandbox later. The network stays open: builds download packages.
/// The last matching rule wins in a profile, so these must follow the `allow` rules.
fn seatbelt_protection_rules(home: &str) -> String {
    let vault = devcode_core::config::DevcodeConfig::config_dir().join("auth.json");
    format!(
        r##"
(deny file-read-data
  (subpath "{home}/.ssh")
  (subpath "{home}/.aws")
  (subpath "{home}/.azure")
  (subpath "{home}/.config/gcloud")
  (subpath "{home}/.gnupg")
  (subpath "{home}/.kube")
  (literal "{home}/.netrc")
  (literal "{home}/.git-credentials")
  (literal "{home}/.cargo/credentials")
  (literal "{home}/.cargo/credentials.toml")
  (literal "{home}/.config/devcode/auth.json")
  (literal "{vault}"))
(allow file-read-data
  (literal "{home}/.ssh/config")
  (literal "{home}/.ssh/known_hosts"))
(deny file-write*
  (subpath "{home}/.cargo/bin")
  (literal "{home}/.cargo/env")
  (literal "{home}/.cargo/config")
  (literal "{home}/.cargo/config.toml")
  (subpath "{home}/.bun/bin")
  (subpath "{home}/.deno/bin")
  (subpath "{home}/go/bin"))"##,
        vault = vault.display(),
    )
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
        r##"(version 1)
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
  (subpath "{home}/Library/Caches")
  (subpath "{home}/.npm")
  (subpath "{home}/.pnpm-store")
  (subpath "{home}/Library/pnpm")
  (subpath "{home}/.local/share/pnpm")
  (subpath "{home}/.yarn")
  (subpath "{home}/.bun")
  (subpath "{home}/.deno")
  (subpath "{home}/go")
  (subpath "{home}/.gradle")
  (subpath "{home}/.m2")
  (subpath "{home}/.local/share/uv")
  (subpath "{home}/.local/share/sageox")
  (subpath "{home}/.config/sageox")
  (subpath "{home}/Library/Application Support/sageox")
  (literal "/dev/null")
  (literal "/dev/stdout")
  (literal "/dev/stderr")
  (regex #"^/dev/fd/[0-9]+$")
  (literal "/dev/ptmx")
  (regex #"^/dev/ttys[0-9]+$")
  (literal "/dev/dtracehelper")){protection}"##,
        protection = seatbelt_protection_rules(&home),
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

        // The stub is one-shot: the earlier output may have been compacted away, so an
        // immediate repeat must return the real content instead of refusing forever.
        let third = exec.execute(&call).await;
        assert!(third.output.contains("let line_1 = 1;"), "{}", third.output);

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

    fn test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "devcode-tools-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn bash_call(args: Value) -> ToolCall {
        ToolCall {
            id: "b".to_string(),
            name: "bash".to_string(),
            arguments: args,
        }
    }

    #[cfg(unix)]
    fn pid_alive(pid: &str) -> bool {
        std::process::Command::new("/bin/sh")
            .args(["-c", "kill -0 \"$0\" 2>/dev/null", pid])
            .status()
            .is_ok_and(|s| s.success())
    }

    #[cfg(unix)]
    async fn wait_until_dead(pid: &str) -> bool {
        for _ in 0..80 {
            if !pid_alive(pid) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        false
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bash_timeout_returns_partial_output_and_marks_verification_failure() {
        let tmp = test_dir("bash-timeout");
        let ox = OxRuntime::detect(&tmp, false).await;
        let exec = ToolExecutor::new(tmp.clone(), ox, false);

        let started = Instant::now();
        let out = exec
            .execute(&bash_call(json!({
                "command": "echo begin; echo warn >&2; sleep 30",
                "timeout_secs": 1
            })))
            .await;
        assert!(started.elapsed() < Duration::from_secs(15));
        assert!(out.is_error);
        assert!(!out.is_verification_failure);
        assert!(out.output.contains("exit_code: timeout"), "{}", out.output);
        assert!(out.output.contains("begin"), "{}", out.output);
        assert!(out.output.contains("warn"), "{}", out.output);
        assert!(out.output.contains("timeout_secs"), "{}", out.output);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bash_does_not_wait_for_background_jobs_and_propagates_pipeline_failures() {
        let tmp = test_dir("bash-bg");
        let ox = OxRuntime::detect(&tmp, false).await;
        let exec = ToolExecutor::new(tmp.clone(), ox, false);

        let started = Instant::now();
        let out = exec
            .execute(&bash_call(json!({ "command": "sleep 20 & echo started" })))
            .await;
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "step waited on the background job's pipe"
        );
        assert!(!out.is_error);
        assert!(out.output.starts_with("exit_code: 0"), "{}", out.output);
        assert!(out.output.contains("started"));

        let piped = exec
            .execute(&bash_call(
                json!({ "command": "(echo boom; exit 3) | tail -5" }),
            ))
            .await;
        assert!(piped.output.starts_with("exit_code: 3"), "{}", piped.output);
        assert!(piped.output.contains("boom"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_and_cancellation_kill_the_whole_process_group() {
        let tmp = test_dir("group-kill");

        // Timeout: the grandchild `sleep` must die with the shell.
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "sleep 60 & echo $!; wait"]);
        let captured = run_captured(cmd, Duration::from_millis(400)).await.unwrap();
        assert!(captured.status.is_none());
        let grandchild = captured.stdout.trim().to_string();
        assert!(!grandchild.is_empty());
        assert!(
            wait_until_dead(&grandchild).await,
            "grandchild survived timeout"
        );

        // Cancellation: dropping the future (how Ctrl+C cancels a turn) must do the same.
        let pid_file = tmp.join("pid");
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg("sleep 60 & echo $! > \"$0\"; wait")
            .arg(&pid_file);
        let cancelled = tokio::time::timeout(
            Duration::from_millis(500),
            run_captured(cmd, Duration::from_secs(60)),
        )
        .await;
        assert!(cancelled.is_err());
        let grandchild = fs::read_to_string(&pid_file).unwrap().trim().to_string();
        assert!(!grandchild.is_empty());
        assert!(
            wait_until_dead(&grandchild).await,
            "grandchild survived cancellation"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn child_processes_get_a_non_interactive_environment() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args([
            "-c",
            "echo $GIT_TERMINAL_PROMPT/$GIT_EDITOR/$GH_PROMPT_DISABLED/$PAGER",
        ]);
        let captured = run_captured(cmd, Duration::from_secs(10)).await.unwrap();
        assert_eq!(captured.stdout.trim(), "0/true/1/cat");
    }

    #[cfg(unix)]
    #[test]
    fn bash_outcome_classifies_exit_codes() {
        use std::os::unix::process::ExitStatusExt;
        let with = |raw: Option<i32>, stderr: &str| Captured {
            status: raw.map(|code| std::process::ExitStatus::from_raw(code << 8)),
            stdout: String::new(),
            stderr: stderr.to_string(),
        };

        let failed = format_bash_outcome(&with(Some(101), "test failed"), 300, true, false);
        assert!(failed.is_verification_failure && failed.is_error);

        // `cargo test | head` killing cargo with SIGPIPE says nothing about the tests.
        let sigpipe = format_bash_outcome(&with(Some(141), ""), 300, true, false);
        assert!(!sigpipe.is_verification_failure && !sigpipe.is_error);

        let timed_out = format_bash_outcome(&with(None, "Compiling foo"), 300, true, false);
        assert!(timed_out.is_verification_failure);
        assert!(timed_out.output.contains("Compiling foo"));

        let plain = format_bash_outcome(&with(Some(1), ""), 120, false, false);
        assert!(!plain.is_error && !plain.is_verification_failure);

        let denied = with(Some(1), "open /Users/x/.foo: Operation not permitted");
        assert!(format_bash_outcome(&denied, 120, false, true)
            .output
            .contains("devcode sandbox"));
        assert!(!format_bash_outcome(&denied, 120, false, false)
            .output
            .contains("devcode sandbox"));
    }

    #[tokio::test]
    async fn verification_piped_into_head_keeps_the_upstream_status() {
        // Stands in for a Rust test binary: ignores SIGPIPE and exits 101 on a failed write.
        let noisy = |code: u8| {
            format!("(trap '' PIPE; for i in {{1..30000}}; do print line$i || exit 101; done; exit {code}) 2>&1 | head -2")
        };
        if !Path::new("/bin/zsh").exists() {
            return; // the producer below is written in zsh
        }
        let run = |script: String| async move {
            let mut cmd = Command::new("/bin/zsh");
            cmd.args(["-o", "pipefail", "-lc", script.as_str()]);
            let captured = run_captured(cmd, Duration::from_secs(30)).await.unwrap();
            (captured.status.and_then(|s| s.code()), captured.stdout)
        };

        let (code, stdout) = run(bash_script(&noisy(0), true)).await;
        assert_eq!(code, Some(0), "{stdout}");
        assert_eq!(stdout, "line1\nline2\n");
        assert_eq!(run(bash_script(&noisy(3), true)).await.0, Some(3));
        // `head FILE` with no pipe must not wait on stdin.
        let (code, _) = run(bash_script("head -1 /etc/hosts", true)).await;
        assert_eq!(code, Some(0));

        assert_eq!(bash_script("yes | head -1", false), "yes | head -1");
    }

    #[tokio::test]
    async fn bash_verify_flag_makes_any_failing_command_a_verification_failure() {
        let tmp = test_dir("verify-flag");
        let exec = ToolExecutor::new(tmp.clone(), OxRuntime::detect(&tmp, false).await, false);
        let plain = exec
            .execute(&bash_call(json!({ "command": "exit 1" })))
            .await;
        assert!(!plain.is_error && !plain.is_verification_failure);
        let failed = exec
            .execute(&bash_call(json!({ "command": "exit 1", "verify": true })))
            .await;
        assert!(failed.is_error && failed.is_verification_failure);
        let passed = exec
            .execute(&bash_call(json!({ "command": "true", "verify": true })))
            .await;
        assert!(!passed.is_error && !passed.is_verification_failure);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bash_timeout_defaults_and_clamps() {
        assert_eq!(bash_timeout_secs(None, false), BASH_DEFAULT_TIMEOUT_SECS);
        assert_eq!(
            bash_timeout_secs(None, true),
            BASH_VERIFICATION_TIMEOUT_SECS
        );
        assert_eq!(bash_timeout_secs(Some(&json!(45)), true), 45);
        assert_eq!(bash_timeout_secs(Some(&json!("240")), false), 240);
        assert_eq!(bash_timeout_secs(Some(&json!(90.0)), false), 90);
        assert_eq!(
            bash_timeout_secs(Some(&json!(99_999)), false),
            BASH_MAX_TIMEOUT_SECS
        );
        assert_eq!(bash_timeout_secs(Some(&json!(0)), false), 1);
        assert_eq!(
            bash_timeout_secs(Some(&json!("soon")), false),
            BASH_DEFAULT_TIMEOUT_SECS
        );
    }

    #[test]
    fn verification_detection_matches_leading_commands_only() {
        for cmd in [
            "cargo test",
            "cd crates/x && cargo test -p foo 2>&1 | tail -30",
            "RUSTFLAGS=-Dwarnings cargo +nightly clippy --all-targets",
            "cargo -q build",
            "(cd web && npm run test:unit)",
            "uv run pytest -x",
            "python3 -m pytest tests/",
            "go test ./...",
            "git status; pnpm test",
            "(cd crates/x && cargo test)",
            "{ cargo build; }",
            "RUSTFLAGS=\"-D warnings\" cargo build",
            "timeout 300 cargo test",
            "timeout -k 5 --signal=KILL 10m cargo check",
            "bash -c 'cargo test'",
            "/bin/zsh -lc \"cd web && npm test\"",
            "make test",
            "python -m unittest",
            "npm run build",
            "npm run lint",
            "cargo fmt --check",
            "npx tsc --noEmit",
            "swift test",
        ] {
            assert!(is_verification_command(cmd), "expected verification: {cmd}");
        }
        for cmd in [
            "grep -rn \"cargo test\" .",
            "rg pytest",
            "echo 'run cargo build; then go test'",
            "cat docs/npm test.md",
            "cargo fmt",
            "cargo run -- test",
            "git log --grep='go test'",
            "bash -c 'echo cargo test'",
            "bash scripts/cargo test",
            "timeout 5 sleep 1",
            "npm run dev",
            "make install",
        ] {
            assert!(
                !is_verification_command(cmd),
                "unexpected verification: {cmd}"
            );
        }
    }

    #[test]
    fn capped_buffer_keeps_head_and_tail() {
        let mut buf = CappedBuf::new(8);
        buf.push(b"abcdef");
        buf.push(b"ghijklmnop");
        let text = buf.into_string();
        assert!(text.starts_with("abcd"), "{text}");
        assert!(text.ends_with("mnop"), "{text}");
        assert!(text.contains("dropped 8 bytes"), "{text}");

        let mut small = CappedBuf::new(64);
        small.push(b"hello ");
        small.push(b"world");
        assert_eq!(small.into_string(), "hello world");
    }

    #[tokio::test]
    async fn read_file_caps_giant_lines_and_refuses_binaries() {
        let tmp = test_dir("read-caps");
        fs::write(
            tmp.join("bundle.min.js"),
            format!("{}\nsecond line\n", "x".repeat(300_000)),
        )
        .unwrap();
        fs::write(tmp.join("blob.bin"), [0u8, 159, 146, 150, 0, 1, 2]).unwrap();

        let ox = OxRuntime::detect(&tmp, false).await;
        let exec = ToolExecutor::new(tmp.clone(), ox, false);
        let read = |path: &str| ToolCall {
            id: "r".to_string(),
            name: "read_file".to_string(),
            arguments: json!({ "path": path }),
        };

        let out = exec.execute(&read("bundle.min.js")).await;
        assert!(!out.is_error);
        assert!(out.output.len() < 2_000, "got {} bytes", out.output.len());
        assert!(out.output.contains("line truncated: 300000 chars total"));
        assert!(out.output.contains("second line"));

        let bin = exec.execute(&read("blob.bin")).await;
        assert!(bin.is_error);
        assert!(bin.output.contains("binary"), "{}", bin.output);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn local_search_skips_binary_and_oversized_files_and_honours_its_budget() {
        let tmp = test_dir("search");
        fs::write(tmp.join("a.rs"), "fn needle_fn() {}\n").unwrap();
        fs::write(tmp.join("blob.bin"), b"\0\0needle_fn\0").unwrap();
        let mut huge = "needle_fn\n".repeat(10);
        huge.push_str(&"pad\n".repeat(usize::try_from(SEARCH_MAX_FILE_BYTES).unwrap() / 4 + 1));
        fs::write(tmp.join("dump.txt"), huge).unwrap();

        let local = run_local_search(&tmp, "needle_fn").await.unwrap();
        assert_eq!(local.hits, vec!["a.rs:1: fn needle_fn() {}".to_string()]);
        assert!(!local.timed_out);

        let spent = SearchBudget {
            deadline: Instant::now(),
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        let stopped = ripgrep_collect_hits(&tmp, "needle_fn", 60, &spent).unwrap();
        assert!(stopped.timed_out);
        assert!(stopped.hits.is_empty());
        assert!(format_local_search("needle_fn", &stopped).contains("may be incomplete"));

        let exec = ToolExecutor::new(tmp.clone(), OxRuntime::detect(&tmp, false).await, false);
        let miss = exec
            .execute(&ToolCall {
                id: "s".to_string(),
                name: "search_code".to_string(),
                arguments: json!({ "query": "no_such_symbol_anywhere" }),
            })
            .await;
        assert!(miss.output.contains("0 matches"), "{}", miss.output);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn pr_check_summary_handles_check_runs_and_legacy_statuses() {
        let run = summarize_check(&json!({
            "__typename": "CheckRun", "name": "build", "status": "COMPLETED",
            "conclusion": "FAILURE",
            "detailsUrl": "https://github.com/o/r/actions/runs/42/job/7"
        }));
        assert!(run.done && run.failed);
        assert_eq!(run.label, "COMPLETED / FAILURE");
        assert_eq!(
            extract_github_run_id(&run.details_url).as_deref(),
            Some("42")
        );

        let queued =
            summarize_check(&json!({ "name": "lint", "status": "IN_PROGRESS", "conclusion": "" }));
        assert!(!queued.done && !queued.failed);
        assert_eq!(queued.label, "IN_PROGRESS / PENDING");

        let legacy_ok = summarize_check(&json!({
            "__typename": "StatusContext", "context": "ci/circleci", "state": "SUCCESS",
            "targetUrl": "https://circleci.com/x"
        }));
        assert!(legacy_ok.done && !legacy_ok.failed);
        assert_eq!(legacy_ok.name, "ci/circleci");
        assert_eq!(legacy_ok.label, "SUCCESS");

        assert!(summarize_check(&json!({ "context": "ci", "state": "ERROR" })).failed);
        assert!(!summarize_check(&json!({ "context": "ci", "state": "PENDING" })).done);
    }

    #[test]
    fn seatbelt_profile_allows_tool_caches_but_not_the_terminal() {
        let profile = build_macos_seatbelt_profile(Path::new("/tmp"));
        for cache in ["/Library/Caches", "/.npm", "/go\"", "/.gradle"] {
            assert!(profile.contains(cache), "missing {cache}: {profile}");
        }
        // Pseudo-terminals and the std streams are fine; the controlling terminal is not.
        assert!(!profile.contains("\"/dev/tty\""), "{profile}");
        for dev in ["/dev/stderr", "/dev/fd/", "/dev/ptmx"] {
            assert!(profile.contains(dev), "missing {dev}: {profile}");
        }
    }

    #[test]
    fn slow_git_and_gh_commands_get_a_longer_budget() {
        assert_eq!(
            cmd_capture_timeout("git", &["push", "-u", "origin", "x"]).as_secs(),
            180
        );
        assert_eq!(
            cmd_capture_timeout("git", &["commit", "-m", "x"]).as_secs(),
            180
        );
        assert_eq!(cmd_capture_timeout("gh", &["pr", "create"]).as_secs(), 180);
        assert_eq!(cmd_capture_timeout("gh", &["pr", "view"]).as_secs(), 60);
        assert_eq!(
            cmd_capture_timeout("git", &["status", "--porcelain"]).as_secs(),
            60
        );
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn sandboxed_bash_writes_in_repo_and_explains_denials_outside_it() {
        let tmp = test_dir("sandbox");
        let exec = ToolExecutor::new(tmp.clone(), OxRuntime::detect(&tmp, false).await, true);

        let inside = exec
            .execute(&bash_call(
                json!({ "command": "echo hi > note.txt && cat note.txt" }),
            ))
            .await;
        if inside.output.contains("sandbox_apply") {
            // Already inside another seatbelt sandbox, which cannot be nested.
            let _ = fs::remove_dir_all(&tmp);
            return;
        }
        assert!(
            inside.output.starts_with("exit_code: 0"),
            "{}",
            inside.output
        );

        let streams = exec
            .execute(&bash_call(
                json!({ "command": "echo e > /dev/stderr && echo o > /dev/stdout" }),
            ))
            .await;
        assert!(
            streams.output.starts_with("exit_code: 0"),
            "{}",
            streams.output
        );

        let outside = exec
            .execute(&bash_call(json!({
                "command": "echo hi > \"$HOME/.devcode-sandbox-probe-$$\""
            })))
            .await;
        assert!(
            !outside.output.starts_with("exit_code: 0"),
            "{}",
            outside.output
        );
        assert!(
            outside.output.contains("devcode sandbox"),
            "{}",
            outside.output
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn force_pushes_and_hard_resets_are_blocked_however_they_are_spelled() {
        for cmd in [
            "git push --force",
            "git push origin main --force",
            "git push origin main --force-with-lease",
            "git push origin -f",
            "git push -uf origin main",
            "git push origin +main",
            "git push --mirror",
            "git -C sub -c a.b=c push origin main --force",
            "cargo test && git  push origin main --force",
            "(git push origin main --force)",
            "git push origin main \\\n  --force",
            "GIT_TRACE=1 /usr/bin/git push origin main -f",
            "bash -c 'git push origin main --force'",
            "git reset HEAD~1 --hard",
            "git -C sub reset --hard",
        ] {
            assert!(validate_safe_shell_command(cmd).is_err(), "allowed: {cmd}");
        }
        for cmd in [
            "git push -u origin feature-f",
            "git push --follow-tags origin main",
            "git push -o ci.fast origin main",
            "git reset --soft HEAD~1",
            "git commit -m 'explain push origin --force'",
            "git log -f --oneline",
            "git push origin main && rm -f note.txt",
        ] {
            assert!(validate_safe_shell_command(cmd).is_ok(), "blocked: {cmd}");
        }
    }

    fn git(dir: &Path, args: &[&str]) -> String {
        let out = std::process::Command::new("git")
            .args(["-c", "user.name=t", "-c", "user.email=t@example.com"])
            .args(args)
            .current_dir(dir)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    #[tokio::test]
    async fn pr_commits_leave_out_files_that_were_pending_before_the_session() {
        let tmp = test_dir("pr-staging");
        git(&tmp, &["init", "-b", "main"]);
        git(&tmp, &["config", "user.name", "t"]);
        git(&tmp, &["config", "user.email", "t@example.com"]);
        git(&tmp, &["config", "commit.gpgsign", "false"]);
        for name in ["a.txt", "gone.txt", "mine.txt"] {
            fs::write(tmp.join(name), "one\n").unwrap();
        }
        git(&tmp, &["add", "-A"]);
        git(&tmp, &["commit", "-m", "init"]);

        // The user's own pending work: staged, untracked in a folder, and one devcode edits.
        fs::write(tmp.join("mine.txt"), "user edit\n").unwrap();
        git(&tmp, &["add", "mine.txt"]);
        fs::create_dir_all(tmp.join("notes")).unwrap();
        fs::write(tmp.join("notes/draft.md"), "draft\n").unwrap();
        fs::write(tmp.join("shared.txt"), "user\n").unwrap();

        let exec = ToolExecutor::new(tmp.clone(), OxRuntime::detect(&tmp, false).await, false)
            .with_pending_baseline();

        fs::write(tmp.join("a.txt"), "devcode\n").unwrap();
        fs::write(tmp.join("notes/new [1].md"), "devcode\n").unwrap();
        fs::write(tmp.join("shared.txt"), "user and devcode\n").unwrap();
        fs::remove_file(tmp.join("gone.txt")).unwrap();

        let (sha, note) = exec
            .commit_session_changes(&json!({}), "work")
            .await
            .unwrap();
        assert!(sha.is_some());
        let note = note.unwrap();
        assert!(
            note.contains("mine.txt") && note.contains("notes/draft.md"),
            "{note}"
        );
        let committed = git(&tmp, &["show", "--name-only", "--format=", "HEAD"]);
        assert_eq!(
            committed.lines().collect::<Vec<_>>(),
            ["a.txt", "gone.txt", "notes/new [1].md", "shared.txt"]
        );
        assert_eq!(git(&tmp, &["diff", "--cached", "--name-only"]), "mine.txt");

        // Nothing of the session's is left, so nothing is committed.
        let (sha, note) = exec
            .commit_session_changes(&json!({}), "again")
            .await
            .unwrap();
        assert!(sha.is_none() && note.is_some());

        // Named files and folders go in on request.
        let (sha, note) = exec
            .commit_session_changes(
                &json!({ "include_files": ["mine.txt", "./notes/"] }),
                "theirs",
            )
            .await
            .unwrap();
        assert!(sha.is_some() && note.is_none());
        assert_eq!(git(&tmp, &["status", "--porcelain"]), "");

        let _ = fs::remove_dir_all(&tmp);
    }

    /// Runs the real protection rules against a stand-in home directory.
    #[cfg(target_os = "macos")]
    #[test]
    fn sandbox_hides_credentials_and_protects_installed_programs() {
        let home = test_dir("sandbox-home").canonicalize().unwrap();
        for dir in [".ssh", ".aws", ".cargo/bin", ".cargo/registry"] {
            fs::create_dir_all(home.join(dir)).unwrap();
        }
        for file in [
            ".ssh/id_ed25519",
            ".ssh/config",
            ".aws/credentials",
            ".cargo/credentials.toml",
        ] {
            fs::write(home.join(file), "x\n").unwrap();
        }
        let profile = format!(
            "(version 1)\n(allow default){}",
            seatbelt_protection_rules(&home.display().to_string())
        );
        let run = |script: &str| {
            std::process::Command::new("/usr/bin/sandbox-exec")
                .args(["-p", &profile, "/bin/sh", "-c", script])
                .current_dir(&home)
                .output()
                .unwrap()
        };
        let probe = run("true");
        if String::from_utf8_lossy(&probe.stderr).contains("sandbox_apply") {
            // Already inside another seatbelt sandbox, which cannot be nested.
            let _ = fs::remove_dir_all(&home);
            return;
        }
        assert!(
            probe.status.success(),
            "{}",
            String::from_utf8_lossy(&probe.stderr)
        );
        for script in [
            "cat .ssh/id_ed25519",
            "cat .aws/credentials",
            "cat .cargo/credentials.toml",
            "echo x > .cargo/bin/cargo",
            "echo x > .cargo/config.toml",
        ] {
            assert!(!run(script).status.success(), "allowed: {script}");
        }
        for script in ["cat .ssh/config", "echo x > .cargo/registry/index"] {
            assert!(run(script).status.success(), "denied: {script}");
        }
        let _ = fs::remove_dir_all(&home);
    }
}
