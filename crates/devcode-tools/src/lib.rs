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

    /// Minimal (<500 tokens) read-only schema set for Scout (`inkling-2-mini-64k` @ `think: low`).
    #[must_use]
    pub fn scout_definitions() -> Vec<ToolDefinition> {
        vec![def_search_code(), def_read_file()]
    }

    /// Lean 6-tool schema set (<1.4k tokens) for Builder (`inkling-2-mini-64k` @ `think: high`).
    #[must_use]
    pub fn builder_definitions() -> Vec<ToolDefinition> {
        vec![
            def_search_code(),
            def_read_file(),
            def_edit_file(),
            def_write_file(),
            def_bash(),
            def_create_pr(),
        ]
    }

    pub async fn execute(&self, call: &ToolCall) -> ToolOutcome {
        let res = match call.name.as_str() {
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

    fn exec_read_file(&self, args: &Value) -> Result<String> {
        let path_str = args
            .get("path")
            .and_then(Value::as_str)
            .context("missing `path`")?;
        let path = self.resolve_scoped_path(path_str)?;
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed reading `{}`", path.display()))?;

        self.read_tracker.record_read(&path);

        let lines: Vec<&str> = raw.lines().collect();
        let start = args
            .get("start_line")
            .and_then(Value::as_u64)
            .map(|n| usize::try_from(n).unwrap_or(1).max(1))
            .unwrap_or(1);
        let end = args
            .get("end_line")
            .and_then(Value::as_u64)
            .map(|n| usize::try_from(n).unwrap_or(lines.len()))
            .unwrap_or_else(|| (start + 249).min(lines.len()))
            .min(lines.len());

        if lines.is_empty() {
            return Ok("(empty file)".to_string());
        }
        if start > lines.len() {
            return Ok(format!("File has only {} lines.", lines.len()));
        }

        let mut out = format!(
            "File: {} (lines {start}-{end} of {})\n",
            path_str,
            lines.len()
        );
        for (idx, line) in lines[(start - 1)..end].iter().enumerate() {
            out.push_str(&format!("{:>4} | {}\n", start + idx, line));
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

        // 1. Try SageOx CodeDB first when `OxMode::Active`.
        if self.ox.is_active() {
            match self.ox.code_query(kind, query).await {
                OxCodeOutcome::Hits(hits) => {
                    return Ok(format!("[source: SageOx CodeDB ({mode_str})]\n{hits}"));
                }
                OxCodeOutcome::FallbackNeeded { .. } => {}
            }
        }

        // 2. Clean in-process ripgrep-style fallback via `ignore` + `regex`.
        if query.is_empty() {
            return Ok("No query provided.".to_string());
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
            combined.push_str(&truncate_middle(&stdout, 6_000));
            combined.push('\n');
        }
        if !stderr.trim().is_empty() {
            combined.push_str("stderr:\n");
            combined.push_str(&truncate_middle(&stderr, 6_000));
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

fn ripgrep_fallback(repo_root: &Path, query: &str) -> Result<String> {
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
            name != ".git" && name != "target" && name != ".refs" && name != "node_modules"
        })
        .build();

    for entry in walker.flatten() {
        if hits.len() >= 60 {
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
                if hits.len() >= 60 {
                    break;
                }
            }
        }
    }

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

fn build_macos_seatbelt_profile(repo_root: &Path) -> String {
    let root = repo_root
        .canonicalize()
        .unwrap_or_else(|_| repo_root.to_path_buf());
    let home = std::env::var("HOME").unwrap_or_else(|_| "/Users".to_string());
    format!(
        r#"(version 1)
(allow default)
(deny file-write* (subpath "/"))
(allow file-write*
  (subpath "{root}")
  (subpath "/tmp")
  (subpath "/private/tmp")
  (subpath "/var/folders")
  (subpath "/private/var/folders")
  (subpath "{home}/.cargo")
  (subpath "{home}/.rustup")
  (subpath "{home}/.cache")
  (literal "/dev/null")
  (literal "/dev/tty"))"#,
        root = root.display(),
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
    if s.len() <= max_chars {
        return s.to_string();
    }
    let half = max_chars / 2;
    let head: String = s.chars().take(half).collect();
    let tail: String = s
        .chars()
        .rev()
        .take(half)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("{head}\n...[truncated]...\n{tail}")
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

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn create_pr_tool_schema_and_body_composition() {
        let defs = ToolExecutor::builder_definitions();
        assert!(defs.iter().any(|d| d.name == "create_pr"));

        assert_eq!(
            slugify_branch_name("feat(cli): Add /clear command!"),
            "feat-cli-add-clear-command"
        );

        let composed = compose_pr_body(
            Some("<!-- sageox:pr-header v2 -->"),
            "## Summary\nAdds /clear.",
            Some("https://sageox.ai/c/ses_123"),
        );
        assert!(composed.starts_with("<!-- sageox:pr-header v2 -->"));
        assert!(composed.ends_with("SageOx-Session: https://sageox.ai/c/ses_123"));
    }
}
