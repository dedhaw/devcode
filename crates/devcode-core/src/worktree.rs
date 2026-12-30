use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result};

use crate::process::run_sync_with_timeout;

/// Unused session worktrees older than this are removed when a new session starts.
const STALE_WORKTREE_AGE: Duration = Duration::from_secs(14 * 24 * 60 * 60);
/// Upper bound on removals per startup so pruning cannot noticeably delay a session.
const MAX_PRUNED_PER_RUN: usize = 4;
const MAX_PRUNE_CANDIDATES_PER_RUN: usize = 12;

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

        if let Err(err) = run_git(
            repo_root,
            &["worktree", "add", "-b", &branch_name, path_str, "HEAD"],
        ) {
            // A checkout killed at the deadline leaves a half-populated tree and a
            // branch that this call created; a non-timeout failure may mean the
            // branch pre-existed, so only clean up after a timeout.
            if err.downcast_ref::<GitTimedOut>().is_some() {
                let _ = run_git(repo_root, &["worktree", "remove", "--force", path_str]);
                let _ = run_git(repo_root, &["branch", "-D", &branch_name]);
            }
            return Err(err.context(format!(
                "failed creating isolated worktree `{}` on branch `{branch_name}`",
                worktree_path.display()
            )));
        }

        let _ = Self::prune_stale(repo_root, STALE_WORKTREE_AGE);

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

    /// Removes this worktree and its session branch when the session left nothing behind
    /// (no commits ahead of `base_ref`, no uncommitted or untracked files). Returns
    /// `Ok(true)` when it was removed. Call on session exit so idle sessions do not
    /// accumulate checkouts and `devcode/*` branches.
    pub fn remove_if_unused(&self) -> Result<bool> {
        let range = format!("{}..HEAD", self.base_ref);
        let ahead = git_stdout(&self.worktree_path, &["rev-list", "--count", &range])?;
        if ahead.trim() != "0" {
            return Ok(false);
        }
        if !git_stdout(&self.worktree_path, &["status", "--porcelain"])?
            .trim()
            .is_empty()
        {
            return Ok(false);
        }
        let path_str = self
            .worktree_path
            .to_str()
            .context("worktree path is not valid UTF-8")?;
        // No --force / -D: git itself refuses if anything would be lost.
        run_git(&self.origin_repo, &["worktree", "remove", path_str])?;
        let _ = run_git(&self.origin_repo, &["branch", "-d", &self.branch_name]);
        Ok(true)
    }

    /// Removes session worktrees under `.devcode/worktrees/` that have not been touched
    /// for `max_age`, are clean, and whose `devcode/*` branch has no commits that are
    /// missing from the origin checkout's `HEAD`. Returns how many were removed.
    pub fn prune_stale(repo_root: &Path, max_age: Duration) -> usize {
        let worktrees_dir = repo_root.join(".devcode").join("worktrees");
        let Ok(entries) = fs::read_dir(&worktrees_dir) else {
            return 0;
        };
        let now = SystemTime::now();
        let mut candidates: Vec<PathBuf> = entries
            .flatten()
            .filter(|entry| {
                entry.file_name().to_string_lossy().starts_with("devcode-")
                    && entry.path().join(".git").is_file()
                    && entry
                        .metadata()
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|mtime| now.duration_since(mtime).ok())
                        .is_some_and(|age| age >= max_age)
            })
            .map(|entry| entry.path())
            .collect();
        if candidates.is_empty() {
            return 0;
        }
        // Each check costs git calls on the startup path, so look at a bounded window and
        // move it every run: old dirty worktrees must not hide the removable ones for good.
        candidates.sort();
        let start = now
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as usize)
            % candidates.len();
        candidates.rotate_left(start);
        let mut removed = 0usize;
        for path in candidates.iter().take(MAX_PRUNE_CANDIDATES_PER_RUN) {
            if removed >= MAX_PRUNED_PER_RUN {
                break;
            }
            if prune_one(repo_root, path).unwrap_or(false) {
                removed += 1;
            }
        }
        removed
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

fn prune_one(repo_root: &Path, worktree_path: &Path) -> Result<bool> {
    if !git_stdout(worktree_path, &["status", "--porcelain"])?
        .trim()
        .is_empty()
    {
        return Ok(false);
    }
    let branch = git_stdout(worktree_path, &["rev-parse", "--abbrev-ref", "HEAD"])?;
    if !branch.starts_with("devcode/") {
        return Ok(false);
    }
    if run_git(repo_root, &["merge-base", "--is-ancestor", &branch, "HEAD"]).is_err() {
        return Ok(false);
    }
    let path_str = worktree_path
        .to_str()
        .context("worktree path is not valid UTF-8")?;
    run_git(repo_root, &["worktree", "remove", path_str])?;
    let _ = run_git(repo_root, &["branch", "-d", &branch]);
    Ok(true)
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

/// Marker error so callers can tell a killed-at-deadline git call from an ordinary failure.
#[derive(Debug)]
struct GitTimedOut;

impl std::fmt::Display for GitTimedOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("git timed out")
    }
}

impl std::error::Error for GitTimedOut {}

/// Checkout / staging / commit scale with the repository; everything else is a quick query.
fn git_timeout(args: &[&str]) -> Duration {
    match args.first().copied() {
        Some("worktree") if args.get(1) == Some(&"add") => Duration::from_secs(180),
        Some("add") => Duration::from_secs(120),
        Some("commit") => Duration::from_secs(90),
        _ => Duration::from_secs(30),
    }
}

fn git_stdout_within(cwd: &Path, args: &[&str], limit: Duration) -> Result<String> {
    let mut command = Command::new("git");
    command.args(args).current_dir(cwd);
    let output = run_sync_with_timeout(&mut command, limit)
        .with_context(|| format!("failed spawning git {:?}", args))?;
    let Some(status) = output.status else {
        return Err(anyhow::Error::new(GitTimedOut).context(format!(
            "git {:?} timed out after {}s and was killed",
            args,
            limit.as_secs()
        )));
    };
    if !status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("git {:?} failed: {}", args, stderr.trim());
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn run_git(cwd: &Path, args: &[&str]) -> Result<()> {
    git_stdout_within(cwd, args, git_timeout(args)).map(|_| ())
}

fn git_stdout(cwd: &Path, args: &[&str]) -> Result<String> {
    git_stdout_within(cwd, args, git_timeout(args))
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

    fn init_repo(tag: &str) -> PathBuf {
        let tmp = std::env::temp_dir().join(format!(
            "devcode-wt-{tag}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&tmp).unwrap();
        run_git(&tmp, &["init", "-b", "main"]).unwrap();
        run_git(&tmp, &["config", "user.email", "test@devcode.local"]).unwrap();
        run_git(&tmp, &["config", "user.name", "Devcode Test"]).unwrap();
        run_git(&tmp, &["config", "commit.gpgsign", "false"]).unwrap();
        fs::write(tmp.join("README.md"), "# demo\n").unwrap();
        run_git(&tmp, &["add", "-A"]).unwrap();
        run_git(&tmp, &["commit", "-m", "initial commit"]).unwrap();
        tmp
    }

    fn branch_exists(repo: &Path, branch: &str) -> bool {
        run_git(repo, &["rev-parse", "--verify", "--quiet", branch]).is_ok()
    }

    #[test]
    fn remove_if_unused_only_removes_sessions_that_left_nothing_behind() {
        let tmp = init_repo("unused");

        let idle = SessionWorktree::create_isolated(&tmp, "idle-session").unwrap();
        assert!(idle.remove_if_unused().unwrap());
        assert!(!idle.worktree_path.exists());
        assert!(!branch_exists(&tmp, &idle.branch_name));

        let dirty = SessionWorktree::create_isolated(&tmp, "dirty-session").unwrap();
        fs::write(dirty.worktree_path.join("wip.rs"), "fn wip() {}\n").unwrap();
        assert!(!dirty.remove_if_unused().unwrap());
        assert!(dirty.worktree_path.is_dir());

        dirty.auto_commit_turn("add wip").unwrap();
        assert!(!dirty.remove_if_unused().unwrap());
        assert!(dirty.worktree_path.is_dir());
        assert!(branch_exists(&tmp, &dirty.branch_name));

        dirty.remove().unwrap();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn prune_stale_skips_recent_dirty_and_unmerged_worktrees() {
        let tmp = init_repo("prune");

        let clean = SessionWorktree::create_isolated(&tmp, "clean-old").unwrap();
        let dirty = SessionWorktree::create_isolated(&tmp, "dirty-old").unwrap();
        fs::write(dirty.worktree_path.join("wip.rs"), "fn wip() {}\n").unwrap();
        let committed = SessionWorktree::create_isolated(&tmp, "committed-old").unwrap();
        fs::write(committed.worktree_path.join("done.rs"), "fn done() {}\n").unwrap();
        committed.auto_commit_turn("add done").unwrap();

        // Nothing is old enough yet.
        assert_eq!(
            SessionWorktree::prune_stale(&tmp, Duration::from_secs(3600)),
            0
        );
        assert!(clean.worktree_path.is_dir());

        // With a zero age threshold only the clean, fully merged worktree goes.
        assert_eq!(SessionWorktree::prune_stale(&tmp, Duration::ZERO), 1);
        assert!(!clean.worktree_path.exists());
        assert!(!branch_exists(&tmp, &clean.branch_name));
        assert!(dirty.worktree_path.is_dir());
        assert!(committed.worktree_path.is_dir());
        assert!(branch_exists(&tmp, &committed.branch_name));

        let _ = dirty.remove();
        let _ = committed.remove();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn prune_stale_examines_a_bounded_number_of_worktrees_per_run() {
        let tmp = init_repo("prune-cap");
        let total = MAX_PRUNE_CANDIDATES_PER_RUN + 3;
        let dirty: Vec<_> = (0..total)
            .map(|i| {
                let wt = SessionWorktree::create_isolated(&tmp, &format!("dirty-{i}")).unwrap();
                fs::write(wt.worktree_path.join("wip.rs"), "fn wip() {}\n").unwrap();
                wt
            })
            .collect();
        // Committing in the origin makes every later `git status` in a worktree observable:
        // an examined worktree gets its index refreshed.
        let index_of = |wt: &SessionWorktree| {
            let git_dir = git_stdout(&wt.worktree_path, &["rev-parse", "--git-dir"]).unwrap();
            PathBuf::from(git_dir).join("index")
        };
        let indexes: Vec<_> = dirty.iter().map(index_of).collect();
        let before: Vec<_> = indexes
            .iter()
            .map(|p| fs::metadata(p).unwrap().modified().unwrap())
            .collect();
        for wt in &dirty {
            // Same content, new mtime: status must rewrite the index to record it.
            fs::write(wt.worktree_path.join("README.md"), "# demo\n").unwrap();
        }
        std::thread::sleep(Duration::from_millis(1100));

        assert_eq!(SessionWorktree::prune_stale(&tmp, Duration::ZERO), 0);
        let examined = indexes
            .iter()
            .zip(&before)
            .filter(|(p, old)| fs::metadata(p).unwrap().modified().unwrap() != **old)
            .count();
        assert_eq!(examined, MAX_PRUNE_CANDIDATES_PER_RUN);

        for wt in &dirty {
            let _ = wt.remove();
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn git_calls_are_killed_at_their_deadline() {
        let tmp = init_repo("deadline");
        // An alias that sleeps stands in for a hung checkout / signing prompt.
        run_git(&tmp, &["config", "alias.hang", "!sleep 30"]).unwrap();
        let started = std::time::Instant::now();
        let err = git_stdout_within(&tmp, &["hang"], Duration::from_millis(300)).unwrap_err();
        assert!(err.downcast_ref::<GitTimedOut>().is_some(), "{err:#}");
        assert!(started.elapsed() < Duration::from_secs(8));
        let _ = fs::remove_dir_all(&tmp);
    }
}
