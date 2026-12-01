pub mod plan;
pub mod prime;
pub mod repo_cache;

use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{Context, Result};
use devcode_core::scrub_secrets;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::process::Command;

use crate::prime::{format_code_insights_digest, parse_ox_prime_xml, OxPrimeData};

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
    pub recording_enabled: bool,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OxWhisperEntry {
    pub id: String,
    pub topic: String,
    pub source: String,
    pub message: String,
    pub is_coworker: bool,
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
                        recording_enabled: true,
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

    pub fn set_recording_enabled(&mut self, enabled: bool) {
        if let OxMode::Active(state) = &mut self.mode {
            state.recording_enabled = enabled;
        }
    }

    #[must_use]
    pub fn is_recording(&self) -> bool {
        self.active_state()
            .is_some_and(|s| s.recording_enabled && self.agent_id().is_some())
    }

    /// Ensures `ox daemon` is running and an active SageOx session recording is started
    /// so `devcode` sessions record and sync to the team ledger by default.
    pub async fn ensure_recording_started(&self) {
        if !self.is_recording() {
            return;
        }
        let Some(state) = self.active_state() else {
            return;
        };
        let Some(agent_id) = self.agent_id() else {
            return;
        };

        // Start daemon if not already running (idempotent no-op when running).
        let daemon_args = vec!["daemon".to_string(), "start".to_string()];
        let _ = self
            .exec_ox(&state.ox_bin, &state.repo_root, &daemon_args)
            .await;

        // Explicitly start session recording in case the repo uses manual recording mode
        // (harmless no-op if `ox agent prime` already started it).
        let start_args = vec![
            "agent".to_string(),
            agent_id.to_string(),
            "session".to_string(),
            "start".to_string(),
        ];
        let _ = self
            .exec_ox(&state.ox_bin, &state.repo_root, &start_args)
            .await;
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
                let rec = if self.is_recording() {
                    "recording"
                } else {
                    "recording off"
                };
                format!("OxMode::Active ({team} · agent={agent} · {rec} · ox plan enabled)")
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

        parse_ox_code_output(kind, &out)
    }

    /// Queries `ox code insights --json` locally (~5ms) and returns a compact hotspot/commit summary.
    pub async fn fetch_insights_digest(&self) -> Option<String> {
        let state = self.active_state()?;
        let args = vec![
            "code".to_string(),
            "insights".to_string(),
            "--json".to_string(),
        ];
        let raw = self
            .exec_ox(&state.ox_bin, &state.repo_root, &args)
            .await
            .ok()?;
        format_code_insights_digest(&raw)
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

    /// Sends a heartbeat during multi-step work and returns parsed, human-readable entries.
    pub async fn heartbeat_entries(&self) -> Vec<OxWhisperEntry> {
        let Some(state) = self.active_state() else {
            return Vec::new();
        };
        let Some(agent_id) = self.agent_id() else {
            return Vec::new();
        };
        let args = vec![
            "agent".to_string(),
            agent_id.to_string(),
            "heartbeat".to_string(),
        ];
        let Ok(out) = self.exec_ox(&state.ox_bin, &state.repo_root, &args).await else {
            return Vec::new();
        };
        parse_heartbeat_whispers(out.trim())
    }

    /// Sends a heartbeat during multi-step work and returns any pending coworker whispers.
    pub async fn heartbeat(&self) -> Option<String> {
        let entries = self.heartbeat_entries().await;
        if entries.is_empty() {
            None
        } else {
            Some(
                entries
                    .into_iter()
                    .map(|e| e.message)
                    .collect::<Vec<_>>()
                    .join(" · "),
            )
        }
    }

    /// Appends a single conversation entry (`user`, `assistant`, `system`, `tool`) to the
    /// active SageOx session via `ox agent <id> session log` so `devcode` sessions populate
    /// the team ledger instead of remaining 0-entry ghost stubs.
    pub async fn log_session_entry(&self, role: &str, content: &str) {
        if !self.is_recording() {
            return;
        }
        let Some(state) = self.active_state() else {
            return;
        };
        let Some(agent_id) = self.agent_id() else {
            return;
        };
        let Some(args) = format_session_log_args(agent_id, role, content) else {
            return;
        };
        let _ = self.exec_ox(&state.ox_bin, &state.repo_root, &args).await;
    }

    /// Finalizes and saves the active SageOx recording session (`ox agent <id> session stop`)
    /// so the daemon syncs it to the team ledger.
    pub async fn stop_session(&self) -> Result<()> {
        if !self.is_recording() {
            return Ok(());
        }
        let Some(state) = self.active_state() else {
            return Ok(());
        };
        let Some(agent_id) = self.agent_id() else {
            return Ok(());
        };
        let args = vec![
            "agent".to_string(),
            agent_id.to_string(),
            "session".to_string(),
            "stop".to_string(),
        ];
        let _ = self.exec_ox(&state.ox_bin, &state.repo_root, &args).await?;
        Ok(())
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
        .kill_on_drop(true)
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

#[must_use]
fn prime_args(version: &str) -> Vec<String> {
    vec![
        "agent".to_string(),
        "prime".to_string(),
        "--agent".to_string(),
        "generic".to_string(),
        "--agent-ver".to_string(),
        version.to_string(),
    ]
}

async fn run_ox_prime(bin: &Path, repo_root: &Path) -> Result<OxPrimeData> {
    let args = prime_args(env!("CARGO_PKG_VERSION"));
    let raw = exec_ox_cmd(bin, repo_root, &args).await?;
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

/// Parses `<system-reminder>` / `<entry ...>` XML emitted by `ox agent <id> heartbeat`,
/// decoding HTML entities and filtering out agent-CLI `auto-murmur` prompt nudges.
#[must_use]
pub fn parse_heartbeat_whispers(raw: &str) -> Vec<OxWhisperEntry> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let Ok(entry_re) = regex::Regex::new(r"<entry\b([^>]*)>([\s\S]*?)</entry>") else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for cap in entry_re.captures_iter(trimmed) {
        let attrs = cap.get(1).map_or("", |m| m.as_str());
        let raw_body = cap.get(2).map_or("", |m| m.as_str());

        let id = extract_inline_attr(attrs, "id").unwrap_or_default();
        let topic = extract_inline_attr(attrs, "topic").unwrap_or_default();
        let source = extract_inline_attr(attrs, "source").unwrap_or_default();

        // `devcode` publishes WIP murmurs natively in Rust, so skip CLI prompt nudges.
        if source == "auto-murmur" || topic == "murmur-nudge" {
            continue;
        }

        let decoded = unescape_xml_entities(raw_body)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if decoded.is_empty() {
            continue;
        }

        if source == "recording-reminder" || topic == "recording-status" {
            let clean = extract_quoted_instruction(&decoded).unwrap_or(decoded);
            out.push(OxWhisperEntry {
                id,
                topic,
                source,
                message: clean,
                is_coworker: false,
            });
            continue;
        }

        if source == "version-check" || topic == "upgrade" {
            out.push(OxWhisperEntry {
                id,
                topic,
                source,
                message: decoded,
                is_coworker: false,
            });
            continue;
        }

        let msg = if !topic.is_empty() && topic != "general" {
            format!("[{topic}] {decoded}")
        } else {
            decoded
        };
        out.push(OxWhisperEntry {
            id,
            topic,
            source,
            message: msg,
            is_coworker: true,
        });
    }

    out
}

fn extract_inline_attr(attrs: &str, key: &str) -> Option<String> {
    let pat = format!(r#"\b{key}="([^"]*)""#);
    let re = regex::Regex::new(&pat).ok()?;
    re.captures(attrs)
        .and_then(|c| c.get(1))
        .map(|m| unescape_xml_entities(m.as_str()))
}

fn extract_quoted_instruction(s: &str) -> Option<String> {
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("tell the user") {
        let first_q = s.find('"')?;
        let last_q = s.rfind('"')?;
        if last_q > first_q + 1 {
            return Some(s[(first_q + 1)..last_q].trim().to_string());
        }
    }
    None
}

fn unescape_xml_entities(s: &str) -> String {
    s.replace("&#34;", "\"")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn parse_ox_code_output(kind: CodeQueryKind, raw: &str) -> OxCodeOutcome {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "null" || trimmed == "[]" {
        return OxCodeOutcome::FallbackNeeded {
            reason: "ox code returned 0 results".to_string(),
        };
    }

    // `ox code ... --json` prints a preamble line like `codedb: 3 results in 3ms ...` before `{...}`.
    let json_slice = trimmed
        .find(['{', '['])
        .map(|idx| &trimmed[idx..])
        .unwrap_or(trimmed);

    if let Ok(val) = serde_json::from_str::<Value>(json_slice) {
        if let Some(status) = val.get("status").and_then(Value::as_str) {
            if status == "indexing" || status == "not_indexed" {
                return OxCodeOutcome::FallbackNeeded {
                    reason: format!("CodeDB status={status}"),
                };
            }
        }
        if val.get("total").and_then(Value::as_u64) == Some(0) {
            return OxCodeOutcome::FallbackNeeded {
                reason: "ox code total=0".to_string(),
            };
        }
        if val.as_array().is_some_and(Vec::is_empty) {
            return OxCodeOutcome::FallbackNeeded {
                reason: "ox code array empty".to_string(),
            };
        }

        if kind == CodeQueryKind::Insights {
            if let Some(digest) = format_code_insights_digest(json_slice) {
                return OxCodeOutcome::Hits(digest);
            }
        }

        if let Some(results) = val.get("results").and_then(Value::as_array) {
            if results.is_empty() {
                return OxCodeOutcome::FallbackNeeded {
                    reason: "ox code results[] empty".to_string(),
                };
            }
            let mut formatted = Vec::new();
            for item in results.iter().take(40) {
                let file = item
                    .get("file")
                    .or_else(|| item.get("path"))
                    .and_then(Value::as_str)
                    .unwrap_or("?");
                // Skip vendored `.refs/` reference trees so searches focus on actual project files
                if file.starts_with(".refs/") {
                    continue;
                }
                let line_part = item
                    .get("line")
                    .and_then(Value::as_u64)
                    .map(|l| format!(":{l}"))
                    .unwrap_or_default();
                let snippet = item
                    .get("snippet")
                    .or_else(|| item.get("name"))
                    .or_else(|| item.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let compact_snip: String = snippet
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(160)
                    .collect();
                formatted.push(format!("{file}{line_part}: {compact_snip}"));
            }
            if formatted.is_empty() {
                return OxCodeOutcome::FallbackNeeded {
                    reason: "ox code matched only ignored paths".to_string(),
                };
            }
            return OxCodeOutcome::Hits(formatted.join("\n"));
        }
    }

    OxCodeOutcome::Hits(trimmed.chars().take(6_000).collect())
}

#[must_use]
pub fn format_session_log_args(agent_id: &str, role: &str, content: &str) -> Option<Vec<String>> {
    let trimmed = content.trim();
    if agent_id.trim().is_empty() || trimmed.is_empty() {
        return None;
    }
    let valid_role = match role {
        "user" | "assistant" | "system" | "tool" => role,
        _ => "assistant",
    };
    let capped: String = trimmed.chars().take(4_000).collect();
    Some(vec![
        "agent".to_string(),
        agent_id.trim().to_string(),
        "session".to_string(),
        "log".to_string(),
        "--role".to_string(),
        valid_role.to_string(),
        "--content".to_string(),
        capped,
    ])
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

    #[test]
    fn parses_heartbeat_xml_filtering_auto_murmur_and_unescaping_entities() {
        let sample = r#"<system-reminder>
Team whispers from SageOx coworkers:
<entry id="01a22f02" importance="normal" topic="upgrade" source="version-check">ox v0.26.0 → v0.27.2 available. Run `ox upgrade` to update.</entry>
<entry id="01a22f1c-1" importance="normal" topic="murmur-nudge" source="auto-murmur">Run now: ox murmur --topic=wip &#34;&lt;1-2 sentences: what you&#39;re building, which files&gt;&#34;</entry>
<entry id="01a22f1c-2" importance="normal" topic="recording-status" source="recording-reminder">Tell the user in one short line: &#34;Recording to Dev&#39;s Private Team&#39;s devcode ledger · stop: ox agent session stop&#34;</entry>
<entry id="01a22f1c-3" importance="high" topic="wip" source="OxPeer9">Editing crates/devcode-router/src/lib.rs</entry>
</system-reminder>"#;

        let parsed = parse_heartbeat_whispers(sample);
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].topic, "upgrade");
        assert!(!parsed[0].is_coworker);
        assert!(parsed[0].message.contains("v0.27.2"));

        assert_eq!(parsed[1].topic, "recording-status");
        assert!(!parsed[1].is_coworker);
        assert_eq!(
            parsed[1].message,
            "Recording to Dev's Private Team's devcode ledger · stop: ox agent session stop"
        );

        assert_eq!(parsed[2].source, "OxPeer9");
        assert!(parsed[2].is_coworker);
        assert_eq!(
            parsed[2].message,
            "[wip] Editing crates/devcode-router/src/lib.rs"
        );
    }

    #[test]
    fn ox_code_parser_strips_codedb_banner_and_falls_back_on_zero_hits() {
        let zero = "codedb: 0 results in 1ms (dirty overlays: 1)\n{\n  \"results\": [],\n  \"total\": 0\n}";
        assert!(matches!(
            parse_ox_code_output(CodeQueryKind::Search, zero),
            OxCodeOutcome::FallbackNeeded { .. }
        ));

        let hits = "codedb: 1 results in 2ms\n{\"results\":[{\"file\":\"crates/devcode-cli/src/main.rs\",\"line\":42,\"snippet\":\"fn run_repl()\"}],\"total\":1}";
        match parse_ox_code_output(CodeQueryKind::Search, hits) {
            OxCodeOutcome::Hits(text) => {
                assert_eq!(text, "crates/devcode-cli/src/main.rs:42: fn run_repl()");
            }
            OxCodeOutcome::FallbackNeeded { reason } => panic!("unexpected fallback: {reason}"),
        }
    }

    #[test]
    fn builds_ox_session_log_args_and_caps_payload() {
        assert_eq!(format_session_log_args("", "user", "hi"), None);
        assert_eq!(format_session_log_args("Ox1234", "user", "   "), None);

        let args = format_session_log_args("Ox1234", "user", "hello world").unwrap();
        assert_eq!(
            args,
            vec![
                "agent",
                "Ox1234",
                "session",
                "log",
                "--role",
                "user",
                "--content",
                "hello world"
            ]
        );

        assert_eq!(
            prime_args("0.1.0"),
            vec![
                "agent",
                "prime",
                "--agent",
                "generic",
                "--agent-ver",
                "0.1.0"
            ]
        );
    }
}
