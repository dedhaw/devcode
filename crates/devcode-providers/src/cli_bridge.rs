use std::path::PathBuf;
use std::process::Stdio;

use anyhow::{Context, Result};
use async_trait::async_trait;
use devcode_core::{CompletionResponse, Message, Role, TokenUsage};
use serde_json::Value;
use tokio::process::Command;

use crate::{CompletionRequest, ModelProvider};

/// Sanctioned, policy-compliant cloud subscription bridge that delegates Architect / Escalation
/// reasoning turns to official unmodified vendor CLIs (`claude`, `codex`, `gemini`) in
/// non-interactive JSON output mode—avoiding unauthorized OAuth token scraping or account bans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliSubscriptionKind {
    ClaudeCode,
    CodexCli,
    GeminiCli,
}

impl CliSubscriptionKind {
    #[must_use]
    pub fn binary_name(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claude",
            Self::CodexCli => "codex",
            Self::GeminiCli => "gemini",
        }
    }

    #[must_use]
    pub fn provider_label(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claude-subscription-cli",
            Self::CodexCli => "codex-subscription-cli",
            Self::GeminiCli => "gemini-subscription-cli",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CliBridgeProvider {
    pub kind: CliSubscriptionKind,
    pub binary_path: PathBuf,
    pub model_override: Option<String>,
}

impl CliBridgeProvider {
    #[must_use]
    pub fn detect(kind: CliSubscriptionKind, model_override: Option<String>) -> Option<Self> {
        locate_in_path(kind.binary_name()).map(|binary_path| Self {
            kind,
            binary_path,
            model_override,
        })
    }
}

#[must_use]
pub fn discover_cli_bridges(model_override: Option<String>) -> Vec<CliBridgeProvider> {
    [
        CliSubscriptionKind::ClaudeCode,
        CliSubscriptionKind::CodexCli,
        CliSubscriptionKind::GeminiCli,
    ]
    .into_iter()
    .filter_map(|k| CliBridgeProvider::detect(k, model_override.clone()))
    .collect()
}

#[async_trait]
impl ModelProvider for CliBridgeProvider {
    fn name(&self) -> &str {
        self.kind.provider_label()
    }

    fn model_id(&self) -> &str {
        self.model_override
            .as_deref()
            .unwrap_or_else(|| self.kind.binary_name())
    }

    fn is_cloud(&self) -> bool {
        true
    }

    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        let prompt = flatten_messages_for_headless_cli(&req.messages);
        let mut cmd = Command::new(&self.binary_path);

        match self.kind {
            CliSubscriptionKind::ClaudeCode => {
                cmd.arg("-p")
                    .arg(&prompt)
                    .arg("--output-format")
                    .arg("json");
                if let Some(m) = &self.model_override {
                    cmd.arg("--model").arg(m);
                }
            }
            CliSubscriptionKind::CodexCli => {
                cmd.arg("exec").arg("--json");
                if let Some(m) = &self.model_override {
                    cmd.arg("--model").arg(m);
                }
                cmd.arg(&prompt);
            }
            CliSubscriptionKind::GeminiCli => {
                cmd.arg("-p")
                    .arg(&prompt)
                    .arg("--output-format")
                    .arg("json");
                if let Some(m) = &self.model_override {
                    cmd.arg("--model").arg(m);
                }
            }
        }

        let output = cmd
            .kill_on_drop(true)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await
            .with_context(|| format!("failed to run {}", self.binary_path.display()))?;

        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        if !output.status.success() && stdout.trim().is_empty() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!(
                "{} exited with {}: {}",
                self.kind.provider_label(),
                output.status,
                stderr.trim()
            );
        }

        let content = extract_headless_cli_text(&stdout);
        Ok(CompletionResponse {
            content,
            thinking: None,
            tool_calls: Vec::new(),
            usage: TokenUsage::default(),
            model: self.model_id().to_string(),
            provider: self.name().to_string(),
        })
    }
}

fn flatten_messages_for_headless_cli(messages: &[Message]) -> String {
    let mut parts = Vec::new();
    for m in messages {
        let tag = match m.role {
            Role::System => "SYSTEM",
            Role::User => "USER",
            Role::Assistant => "ASSISTANT",
            Role::Tool => "TOOL_RESULT",
        };
        if !m.content.trim().is_empty() {
            parts.push(format!("[{tag}]\n{}", m.content.trim()));
        }
    }
    parts.join("\n\n")
}

fn extract_headless_cli_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        for key in ["result", "response", "content", "output", "text"] {
            if let Some(s) = val.get(key).and_then(Value::as_str) {
                return s.to_string();
            }
        }
    }

    // Handle NDJSON (`codex exec --json` or `stream-json` lines)
    let mut collected = Vec::new();
    for line in trimmed.lines() {
        if let Ok(val) = serde_json::from_str::<Value>(line) {
            if let Some(s) = val
                .get("result")
                .or_else(|| val.get("delta"))
                .or_else(|| val.get("text"))
                .and_then(Value::as_str)
            {
                collected.push(s.to_string());
            } else if let Some(item_text) = val
                .get("item")
                .and_then(|i| i.get("text"))
                .and_then(Value::as_str)
            {
                collected.push(item_text.to_string());
            }
        }
    }

    if collected.is_empty() {
        trimmed.to_string()
    } else {
        collected.join("\n")
    }
}

fn locate_in_path(bin_name: &str) -> Option<PathBuf> {
    let path_var = std::env::var("PATH").ok()?;
    for dir in std::env::split_paths(&path_var) {
        let full = dir.join(bin_name);
        if full.is_file() {
            return Some(full);
        }
    }
    None
}
