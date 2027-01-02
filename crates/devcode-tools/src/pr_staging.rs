//! Decides which pending files `create_pr` / `update_pr` may commit.
//!
//! Without an isolated worktree devcode works in the user's own checkout, where files may
//! already be modified or untracked when the session starts. Those are the user's, so they
//! stay out of the commit unless their content changed since, or the caller names them.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

use devcode_core::process::run_sync_with_timeout;

const STATUS_TIMEOUT: Duration = Duration::from_secs(30);

/// Size and mtime; `None` for a path that does not exist (a deletion).
type Fingerprint = Option<(u64, SystemTime)>;

fn fingerprint(path: &Path) -> Fingerprint {
    let meta = fs::symlink_metadata(path).ok()?;
    Some((meta.len(), meta.modified().ok()?))
}

fn git_raw(cwd: &Path, args: &[&str]) -> Option<String> {
    let mut command = Command::new("git");
    command.args(args).current_dir(cwd);
    let output = run_sync_with_timeout(&mut command, STATUS_TIMEOUT).ok()?;
    output
        .status
        .is_some_and(|s| s.success())
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

fn toplevel(repo_root: &Path) -> Option<PathBuf> {
    let raw = git_raw(repo_root, &["rev-parse", "--show-toplevel"])?;
    Some(PathBuf::from(raw.trim_end_matches(['\n', '\r'])))
}

/// Pending paths relative to the top of the checkout. Untracked directories are listed
/// file by file, and a rename shows as its deletion plus its addition.
fn pending_paths(repo_root: &Path) -> Option<Vec<String>> {
    let raw = git_raw(
        repo_root,
        &[
            "status",
            "--porcelain",
            "-z",
            "--no-renames",
            "--untracked-files=all",
        ],
    )?;
    Some(
        raw.split('\0')
            .filter_map(|entry| entry.get(3..))
            .filter(|path| !path.is_empty())
            .map(ToString::to_string)
            .collect(),
    )
}

/// The files that were already pending when the session started.
#[derive(Debug, Clone, Default)]
pub struct PendingBaseline {
    files: HashMap<String, Fingerprint>,
}

impl PendingBaseline {
    /// Empty outside a git repository.
    #[must_use]
    pub fn capture(repo_root: &Path) -> Self {
        let files = toplevel(repo_root)
            .zip(pending_paths(repo_root))
            .map(|(top, paths)| {
                paths
                    .into_iter()
                    .map(|path| {
                        let print = fingerprint(&top.join(&path));
                        (path, print)
                    })
                    .collect()
            })
            .unwrap_or_default();
        Self { files }
    }

    /// Splits what is pending now into files to commit and files to leave alone.
    /// `None` when git cannot report the pending files.
    pub(crate) fn split(&self, repo_root: &Path, include: &[String]) -> Option<StagingPlan> {
        let top = toplevel(repo_root)?;
        let (left_out, commit) = pending_paths(repo_root)?.into_iter().partition(|path| {
            let untouched = self
                .files
                .get(path)
                .is_some_and(|before| *before == fingerprint(&top.join(path)));
            untouched && !include.iter().any(|wanted| names_path(wanted, path))
        });
        Some(StagingPlan { commit, left_out })
    }
}

/// True when `wanted` is `path` itself or a directory above it.
fn names_path(wanted: &str, path: &str) -> bool {
    let wanted = wanted.trim();
    let wanted = wanted
        .strip_prefix("./")
        .unwrap_or(wanted)
        .trim_end_matches('/');
    !wanted.is_empty()
        && path
            .strip_prefix(wanted)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

#[derive(Debug)]
pub(crate) struct StagingPlan {
    pub commit: Vec<String>,
    pub left_out: Vec<String>,
}

impl StagingPlan {
    /// Tells the model (and through it the user) what was not committed, and how to add it.
    pub fn left_out_note(&self) -> Option<String> {
        const SHOWN: usize = 10;
        if self.left_out.is_empty() {
            return None;
        }
        let mut names = self
            .left_out
            .iter()
            .take(SHOWN)
            .map(|p| format!("`{p}`"))
            .collect::<Vec<_>>()
            .join(", ");
        if self.left_out.len() > SHOWN {
            names.push_str(&format!(" and {} more", self.left_out.len() - SHOWN));
        }
        Some(format!(
            "Not committed, because they were already pending when this session started: {names}. To add any of them, pass their paths in `include_files` to `create_pr` / `update_pr`."
        ))
    }
}
