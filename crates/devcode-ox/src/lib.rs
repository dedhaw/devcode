pub mod plan;
pub mod prime;

use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{Context, Result};
use devcode_core::scrub_secrets;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::process::Command;

use crate::prime::{parse_ox_prime_xml, OxPrimeData};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SageOxRepoConfig {
    #[serde(default)]
    pub repo_id: String,
    #[serde(default)]
    pub team_id: String,
    #[serde(default)]
    pub team_name: String,
    #[serde(default)]
    pub endpoint: String,
}

#[derive(Debug, Clone)]
pub struct OxActiveState {
    pub ox_bin: PathBuf,
    pub repo_root: PathBuf,
    pub config: SageOxRepoConfig,
    pub prime: Option<OxPrimeData>,
}

/// Runtime-enforced SageOx state machine.
/// Every planning, search, session, and redaction workflow branches on `OxMode`.
#[derive(Debug, Clone)]
pub enum OxMode {
    /// `.sageox/` is initialized in this repository and `ox` binary is available.
    Active(Box<OxActiveState>),
    /// `ox` binary exists on the machine, but `ox init` has not been run on this repo.
    AvailableUninitialized { ox_bin: PathBuf, repo_root: PathBuf },
    /// Neither `.sageox/` nor `ox` is active; 100% standalone local fallback.
    Standalone { repo_root: PathBuf },
}

#[derive(Debug, Clone)]
pub struct OxRuntime {
    pub mode: OxMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeQueryKind {
    Search,
    Defs,
    Callers,
    Callees,
    Refs,
    Insights,
}

#[derive(Debug, Clone)]
pub enum OxCodeOutcome {
    Hits(String),
    FallbackNeeded { reason: String },
}

impl OxRuntime {
    /// Walks up from `cwd` to locate `.sageox/` and resolves the `ox` binary across
    /// standard installation paths (`PATH`, `~/go/bin/ox`, `/opt/homebrew/bin/ox`, `~/.local/bin/ox`).
    pub async fn detect(cwd: &Path, run_prime: bool) -> Self {
        let repo_root = find_repo_root(cwd).unwrap_or_else(|| cwd.to_path_buf());
        let ox_bin = locate_ox_binary();
        let sageox_dir = repo_root.join(".sageox");

        match (sageox_dir.is_dir(), ox_bin) {
            (true, Some(bin)) => {
                let cfg_path = sageox_dir.join("config.json");
                let config = std::fs::read_to_string(&cfg_path)
                    .ok()
                    .and_then(|s| serde_json::from_str::<SageOxRepoConfig>(&s).ok())
                    .unwrap_or(SageOxRepoConfig {
                        repo_id: String::new(),
                        team_id: String::new(),
                        team_name: String::new(),
                        endpoint: "https://sageox.ai".to_string(),
                    });

                let prime = if run_prime {
                    run_ox_prime(&bin, &repo_root).await.ok()
                } else {
                    None
                };

                Self {
                    mode: OxMode::Active(Box::new(OxActiveState {
                        ox_bin: bin,
                        repo_root,
                        config,
                        prime,
                    })),
                }
            }
            (false, Some(bin)) => Self {
                mode: OxMode::AvailableUninitialized {
                    ox_bin: bin,
                    repo_root,
                },
            },
            _ => Self {
                mode: OxMode::Standalone { repo_root },
            },
        }
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        matches!(self.mode, OxMode::Active(_))
    }

    #[must_use]
    pub fn repo_root(&self) -> &Path {
        match &self.mode {
            OxMode::Active(state) => &state.repo_root,
            OxMode::AvailableUninitialized { repo_root, .. } | OxMode::Standalone { repo_root } => {
                repo_root
            }
        }
    }

    #[must_use]
    pub fn active_state(&self) -> Option<&OxActiveState> {
        match &self.mode {
            OxMode::Active(state) => Some(state),
            _ => None,
        }
    }

    #[must_use]
    pub fn agent_id(&self) -> Option<&str> {
        self.active_state()
            .and_then(|s| s.prime.as_ref())
            .and_then(|p| p.agent_id.as_deref())
    }

    #[must_use]
    pub fn session_url(&self) -> Option<&str> {
        self.active_state()
            .and_then(|s| s.prime.as_ref())
            .and_then(|p| p.session_url.as_deref())
    }

    /// Generates the SageOx PR credit header (`ox pr header`) when `OxMode::Active`.
    pub async fn pr_header(&self) -> Option<String> {
        let state = self.active_state()?;
        let args = vec!["pr".to_string(), "header".to_string()];
        let out = self
            .exec_ox(&state.ox_bin, &state.repo_root, &args)
            .await
            .ok()?;
        let trimmed = out.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    }

    #[must_use]
    pub fn worker_digest(&self) -> Option<String> {
        self.active_state()
            .and_then(|s| s.prime.as_ref())
            .map(|p| p.worker_digest.clone())
    }

    #[must_use]
    pub fn full_architect_context(&self) -> Option<String> {
        self.active_state()
            .and_then(|s| s.prime.as_ref())
            .map(|p| p.architect_context.clone())
    }

    #[must_use]
    pub fn status_line(&self) -> String {
        match &self.mode {
            OxMode::Active(state) => {
                let agent = state
                    .prime
                    .as_ref()
                    .and_then(|p| p.agent_id.as_deref())
                    .unwrap_or("unprimed");
                let team = if state.config.team_name.is_empty() {
                    "SageOx Team"
                } else {
                    &state.config.team_name
                };
                format!("OxMode::Active ({team} · agent={agent} · ox plan enabled)")
            }
            OxMode::AvailableUninitialized { .. } => {
                "OxMode::Uninitialized (ox binary found, no .sageox/ — using local Markdown plans; run `/ox init` to enable SageOx)".to_string()
            }
            OxMode::Standalone { .. } => {
                "OxMode::Standalone (local Markdown plans & ripgrep fallback)".to_string()
            }
        }
    }

    /// CodeDB-first search when `OxMode::Active`, signaling clean fallback when indexing/empty.
    pub async fn code_query(&self, kind: CodeQueryKind, query: &str) -> OxCodeOutcome {
        let Some(state) = self.active_state() else {
            return OxCodeOutcome::FallbackNeeded {
                reason: "OxMode is not active".to_string(),
            };
        };

        let mut args: Vec<String> = vec!["code".to_string()];
        match kind {
            CodeQueryKind::Search => {
                args.push("search".to_string());
                args.push(query.to_string());
            }
            CodeQueryKind::Defs => {
                args.push("defs".to_string());
                args.push(query.to_string());
            }
            CodeQueryKind::Callers => {
                args.push("callers".to_string());
                args.push(query.to_string());
            }
            CodeQueryKind::Callees => {
                args.push("callees".to_string());
                args.push(query.to_string());
            }
            CodeQueryKind::Refs => {
                args.push("refs".to_string());
                args.push(query.to_string());
            }
            CodeQueryKind::Insights => {
                args.push("insights".to_string());
            }
        }
        args.push("--json".to_string());

        let Ok(out) = self.exec_ox(&state.ox_bin, &state.repo_root, &args).await else {
            return OxCodeOutcome::FallbackNeeded {
                reason: "ox code invocation failed".to_string(),
            };
        };

        let trimmed = out.trim();
        if trimmed.is_empty() || trimmed == "null" || trimmed == "[]" {
            return OxCodeOutcome::FallbackNeeded {
                reason: "ox code returned 0 results".to_string(),
            };
        }

        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            if let Some(status) = val.get("status").and_then(Value::as_str) {
                if status == "indexing" || status == "not_indexed" {
                    return OxCodeOutcome::FallbackNeeded {
                        reason: format!("CodeDB status={status}"),
                    };
                }
            }
            if val.as_array().is_some_and(Vec::is_empty) {
                return OxCodeOutcome::FallbackNeeded {
                    reason: "ox code array empty".to_string(),
                };
            }
        }

        OxCodeOutcome::Hits(trimmed.chars().take(6_000).collect())
    }

    /// Consult-first pre-turn lookup for prior team discussions, recent sessions, or ADRs.
    pub async fn consult_team_memory(&self, query: &str) -> Option<String> {
        let state = self.active_state()?;
        let args = vec![
            "query".to_string(),
            query.to_string(),
            "--local".to_string(),
            "--limit".to_string(),
            "5".to_string(),
            "--json".to_string(),
        ];
        let out = self
            .exec_ox(&state.ox_bin, &state.repo_root, &args)
            .await
            .ok()?;
        let trimmed = out.trim();
        if trimmed.is_empty() || trimmed == "null" || trimmed == "[]" {
            None
        } else {
            Some(trimmed.chars().take(3_000).collect())
        }
    }

    /// Publishes a short WIP coordination murmur (≤500 bytes) to teammates on the ledger.
    pub async fn publish_murmur(&self, topic: &str, message: &str, files: &[String]) -> Result<()> {
        let Some(state) = self.active_state() else {
            return Ok(());
        };
        let capped: String = message.chars().take(480).collect();
        let mut args = vec!["murmur".to_string(), format!("--topic={topic}")];
        if let Some(id) = self.agent_id() {
            args.push("--agent-id".to_string());
            args.push(id.to_string());
        }
        if !files.is_empty() {
            args.push("--files".to_string());
            args.push(files.join(","));
        }
        args.push(capped);
        let _ = self.exec_ox(&state.ox_bin, &state.repo_root, &args).await?;
        Ok(())
    }

    /// Sends a heartbeat during multi-step work and returns any pending coworker whispers.
    pub async fn heartbeat(&self) -> Option<String> {
        let state = self.active_state()?;
        let agent_id = self.agent_id()?;
        let args = vec![
            "agent".to_string(),
            agent_id.to_string(),
            "heartbeat".to_string(),
        ];
        let out = self
            .exec_ox(&state.ox_bin, &state.repo_root, &args)
            .await
            .ok()?;
        let trimmed = out.trim();
        if trimmed.contains("<entry") || trimmed.contains("whisper") {
            Some(trimmed.to_string())
        } else {
            None
        }
    }

    /// Pre-flight redaction firewall executed before any prompt/context leaves the machine
    /// for a cloud subscription model.
    pub async fn redact_before_cloud(&self, text: &str) -> String {
        let (scrubbed, _) = scrub_secrets(text);
        let Some(state) = self.active_state() else {
            return scrubbed;
        };

        // Also run `ox agent redact test` on bounded payloads when active.
        if scrubbed.len() <= 8_000 {
            let args = vec![
                "agent".to_string(),
                "redact".to_string(),
                "test".to_string(),
                scrubbed.clone(),
                "--json".to_string(),
            ];
            if let Ok(out) = self.exec_ox(&state.ox_bin, &state.repo_root, &args).await {
                if let Ok(val) = serde_json::from_str::<Value>(out.trim()) {
                    if let Some(redacted_str) = val.get("redacted").and_then(Value::as_str) {
                        return redacted_str.to_string();
                    }
                }
            }
        }

        scrubbed
    }

    pub(crate) async fn exec_ox(&self, bin: &Path, cwd: &Path, args: &[String]) -> Result<String> {
        exec_ox_cmd(bin, cwd, args).await
    }
}

pub(crate) async fn exec_ox_cmd(bin: &Path, cwd: &Path, args: &[String]) -> Result<String> {
    let output = Command::new(bin)
        .args(args)
        .current_dir(cwd)
        .env("CI", "true")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .with_context(|| format!("failed to spawn {}", bin.display()))?;

    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.status.success() && stdout.trim().is_empty() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!(
            "ox {:?} exited with {}: {}",
            args,
            output.status,
            stderr.trim()
        );
    }
    Ok(stdout)
}

async fn run_ox_prime(bin: &Path, repo_root: &Path) -> Result<OxPrimeData> {
    let raw = exec_ox_cmd(bin, repo_root, &["agent".to_string(), "prime".to_string()]).await?;
    Ok(parse_ox_prime_xml(&raw))
}

#[must_use]
pub fn find_repo_root(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        if dir.join(".sageox").is_dir() || dir.join(".git").exists() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

#[must_use]
pub fn locate_ox_binary() -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for entry in std::env::split_paths(&path_var) {
            let candidate = entry.join("ox");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    let mut fallbacks = vec![
        PathBuf::from("/opt/homebrew/bin/ox"),
        PathBuf::from("/usr/local/bin/ox"),
    ];
    if let Some(home) = dirs::home_dir() {
        fallbacks.insert(0, home.join("go/bin/ox"));
        fallbacks.insert(1, home.join(".local/bin/ox"));
    }

    fallbacks.into_iter().find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn standalone_when_no_sageox_dir() {
        let tmp = std::env::temp_dir().join(format!("devcode-ox-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let rt = OxRuntime::detect(&tmp, false).await;
        assert!(!rt.is_active());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
