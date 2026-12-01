use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};

/// Manages an isolated git worktree + session branch (`devcode/<session>`) so local
/// agent edits never collide with uncommitted work in the user's primary checkout and
/// every Builder turn can be checkpoint-committed cleanly.
#[derive(Debug, Clone)]
pub struct SessionWorktree {
    pub origin_repo: PathBuf,
    pub worktree_path: PathBuf,
    pub branch_name: String,
    pub base_ref: String,
}

impl SessionWorktree {
    /// Creates a clean git worktree under `.devcode/worktrees/devcode-<short_id>` on a
    /// fresh branch `devcode/<short_id>` branched from `HEAD`.
    pub fn create_isolated(repo_root: &Path, session_id: &str) -> Result<Self> {
        let base_ref = git_stdout(repo_root, &["rev-parse", "--short", "HEAD"])
            .context("repository has no commits yet; cannot create isolated worktree")?;

        let short_id = sanitize_branch_token(session_id);
        let branch_name = format!("devcode/{short_id}");
        let worktrees_dir = repo_root.join(".devcode").join("worktrees");
        fs::create_dir_all(&worktrees_dir)?;
        ensure_git_info_exclude(repo_root, ".devcode/worktrees/")?;

        let worktree_path = worktrees_dir.join(format!("devcode-{short_id}"));
        let path_str = worktree_path
            .to_str()
            .context("worktree path is not valid UTF-8")?;

        run_git(
            repo_root,
            &["worktree", "add", "-b", &branch_name, path_str, "HEAD"],
        )
        .with_context(|| {
            format!(
                "failed creating isolated worktree `{}` on branch `{branch_name}`",
                worktree_path.display()
            )
        })?;

        Ok(Self {
            origin_repo: repo_root.to_path_buf(),
            worktree_path,
            branch_name,
            base_ref,
        })
    }

    /// Stages all changes in the isolated worktree and creates a checkpoint commit if
    /// anything changed. Returns `Ok(None)` when the worktree is clean.
    pub fn auto_commit_turn(&self, prompt_summary: &str) -> Result<Option<String>> {
        let status = git_stdout(&self.worktree_path, &["status", "--porcelain"])?;
        if status.trim().is_empty() {
            return Ok(None);
        }

        run_git(&self.worktree_path, &["add", "-A"])?;
        let subject = format_commit_subject(prompt_summary);
        run_git(
            &self.worktree_path,
            &["commit", "--no-verify", "-m", &subject],
        )?;
        let sha = git_stdout(&self.worktree_path, &["rev-parse", "--short", "HEAD"])?;
        Ok(Some(sha))
    }

    /// Returns how many commits this isolated session branch has ahead of `base_ref`.
    #[must_use]
    pub fn commit_count_ahead(&self) -> usize {
        let range = format!("{}..HEAD", self.base_ref);
        git_stdout(&self.worktree_path, &["rev-list", "--count", &range])
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0)
    }

    /// Removes the worktree directory registration cleanly from the origin repository.
    pub fn remove(&self) -> Result<()> {
        let path_str = self
            .worktree_path
            .to_str()
            .context("worktree path is not valid UTF-8")?;
        run_git(
            &self.origin_repo,
            &["worktree", "remove", "--force", path_str],
        )
    }
}

fn format_commit_subject(raw: &str) -> String {
    let single_line: String = raw
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(64)
        .collect();
    if single_line.is_empty() {
        "devcode: checkpoint agent changes".to_string()
    } else {
        format!("devcode: {single_line}")
    }
}

fn sanitize_branch_token(raw: &str) -> String {
    let clean: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = clean.trim_matches('-');
    if trimmed.is_empty() {
        "session".to_string()
    } else {
        trimmed.chars().take(32).collect()
    }
}

fn ensure_git_info_exclude(repo_root: &Path, pattern: &str) -> Result<()> {
    let git_dir_raw = git_stdout(repo_root, &["rev-parse", "--git-common-dir"])?;
    let git_dir = PathBuf::from(&git_dir_raw);
    let resolved = if git_dir.is_absolute() {
        git_dir
    } else {
        repo_root.join(git_dir)
    };
    let info_dir = resolved.join("info");
    fs::create_dir_all(&info_dir)?;
    let exclude_path = info_dir.join("exclude");
    let existing = fs::read_to_string(&exclude_path).unwrap_or_default();
    if existing.lines().any(|l| l.trim() == pattern) {
        return Ok(());
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&exclude_path)?;
    if !existing.is_empty() && !existing.ends_with('\n') {
        writeln!(f)?;
    }
    writeln!(f, "{pattern}")?;
    Ok(())
}

fn run_git(cwd: &Path, args: &[&str]) -> Result<()> {
    let output = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .with_context(|| format!("failed spawning git {:?}", args))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("git {:?} failed: {}", args, stderr.trim());
    }
    Ok(())
}

fn git_stdout(cwd: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .with_context(|| format!("failed spawning git {:?}", args))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("git {:?} failed: {}", args, stderr.trim());
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_isolated_worktree_and_auto_commits_without_dirtying_origin() {
        let tmp = std::env::temp_dir().join(format!(
            "devcode-wt-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&tmp).unwrap();

        run_git(&tmp, &["init", "-b", "main"]).unwrap();
        run_git(&tmp, &["config", "user.email", "test@devcode.local"]).unwrap();
        run_git(&tmp, &["config", "user.name", "Devcode Test"]).unwrap();
        fs::write(tmp.join("README.md"), "# demo\n").unwrap();
        run_git(&tmp, &["add", "-A"]).unwrap();
        run_git(&tmp, &["commit", "-m", "initial commit"]).unwrap();

        let wt = SessionWorktree::create_isolated(&tmp, "20261201T100000Z-abcd1234").unwrap();
        assert!(wt.worktree_path.is_dir());
        assert!(wt.branch_name.starts_with("devcode/"));
        assert_eq!(wt.commit_count_ahead(), 0);

        // Origin repo stays completely clean (`.devcode/worktrees/` is excluded)
        let origin_status = git_stdout(&tmp, &["status", "--porcelain"]).unwrap();
        assert!(origin_status.is_empty(), "origin dirty: {origin_status}");

        // Clean worktree yields no commit
        assert_eq!(wt.auto_commit_turn("noop").unwrap(), None);

        // Editing inside worktree auto-commits cleanly on the session branch
        fs::write(wt.worktree_path.join("hello.rs"), "fn main() {}\n").unwrap();
        let sha = wt.auto_commit_turn("Add hello.rs entrypoint").unwrap();
        assert!(sha.is_some());
        assert_eq!(wt.commit_count_ahead(), 1);
        assert!(!tmp.join("hello.rs").exists());

        wt.remove().unwrap();
        let _ = fs::remove_dir_all(&tmp);
    }
}
