use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use devcode_core::{CompletionResponse, Message, Role, TokenUsage};
use serde_json::Value;
use tokio::process::Command;

use crate::{CompletionRequest, ModelProvider};

/// Wall-clock budget for one headless CLI turn; override (in seconds) with
/// `DEVCODE_CLI_BRIDGE_TIMEOUT_SECS`.
const DEFAULT_CLI_TIMEOUT: Duration = Duration::from_secs(900);
const CLI_TIMEOUT_ENV: &str = "DEVCODE_CLI_BRIDGE_TIMEOUT_SECS";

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

        let label = self.kind.provider_label();
        let output = run_with_timeout(cmd, label, cli_timeout())
            .await
            .with_context(|| format!("failed to run {}", self.binary_path.display()))?;

        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let extracted = extract_headless_cli_text(&stdout);
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let detail = match &extracted {
                Err(reported) => reported.to_string(),
                Ok(_) if !stderr.trim().is_empty() => excerpt(stderr.trim()),
                Ok(text) => excerpt(text),
            };
            anyhow::bail!("{label} exited with {}: {detail}", output.status);
        }
        let content =
            extracted.map_err(|reported| anyhow::anyhow!("{label} failed: {reported}"))?;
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

fn cli_timeout() -> Duration {
    std::env::var(CLI_TIMEOUT_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|secs| *secs > 0)
        .map_or(DEFAULT_CLI_TIMEOUT, Duration::from_secs)
}

/// Runs `cmd` to completion with stdin closed. On expiry the pending wait is
/// dropped, which kills the child (`kill_on_drop`), so a CLI stuck on login or
/// the network cannot hold the turn open forever.
async fn run_with_timeout(
    mut cmd: Command,
    label: &str,
    timeout: Duration,
) -> Result<std::process::Output> {
    cmd.kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    match tokio::time::timeout(timeout, cmd.output()).await {
        Ok(output) => Ok(output?),
        Err(_) => anyhow::bail!(
            "{label} did not finish within {}s and was stopped; check that the CLI is signed in and online (set {CLI_TIMEOUT_ENV} to allow longer runs)",
            timeout.as_secs()
        ),
    }
}

fn excerpt(text: &str) -> String {
    const MAX_CHARS: usize = 600;
    if text.chars().count() <= MAX_CHARS {
        return text.to_string();
    }
    let head: String = text.chars().take(MAX_CHARS).collect();
    format!("{head}…")
}

fn error_message(val: &Value) -> Option<String> {
    let err = val.get("error")?;
    err.as_str()
        .or_else(|| err.get("message").and_then(Value::as_str))
        .map(str::to_string)
        .or_else(|| Some(err.to_string()))
}

fn item_kind(item: &Value) -> Option<&str> {
    item.get("type")
        .or_else(|| item.get("item_type"))
        .and_then(Value::as_str)
}

/// Extracts the assistant's answer from a headless CLI's stdout. `Err` carries
/// a failure the CLI reported in-band (these CLIs often exit 0 or print the
/// failure as JSON on stdout), so it is never handed on as model output.
fn extract_headless_cli_text(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("the CLI produced no output");
    }

    if let Some(val) = serde_json::from_str::<Value>(trimmed)
        .ok()
        .filter(|v| v.is_object() || v.is_array())
    {
        // `claude -p --output-format json` prints one result object (an array
        // of messages ending in it under `--verbose`).
        let result = match &val {
            Value::Array(items) => items
                .iter()
                .rev()
                .find(|v| v.get("type").and_then(Value::as_str) == Some("result")),
            other => Some(other),
        };
        if let Some(result) = result.filter(|v| v.is_object()) {
            let text = ["result", "response", "content", "output", "text"]
                .iter()
                .find_map(|key| result.get(*key).and_then(Value::as_str));
            let failed = result.get("is_error").and_then(Value::as_bool) == Some(true)
                || result
                    .get("subtype")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.starts_with("error"));
            if failed {
                anyhow::bail!(
                    "{}",
                    text.map(str::to_string)
                        .or_else(|| error_message(result))
                        .unwrap_or_else(|| excerpt(trimmed))
                );
            }
            if let Some(text) = text {
                return Ok(text.to_string());
            }
            if let Some(message) = error_message(result) {
                anyhow::bail!("{message}");
            }
        }
        anyhow::bail!("no assistant text in CLI output: {}", excerpt(trimmed));
    }

    // NDJSON (`codex exec --json` or `stream-json` lines). Only the agent's
    // final message is the answer; reasoning and command items are not.
    let mut answer: Option<String> = None;
    let mut loose = Vec::new();
    let mut reported: Option<String> = None;
    let mut saw_json = false;
    for line in trimmed.lines() {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        saw_json = true;
        match val.get("type").and_then(Value::as_str) {
            Some("turn.failed") => {
                anyhow::bail!("{}", error_message(&val).unwrap_or_else(|| excerpt(line)));
            }
            Some("error") => {
                reported = val
                    .get("message")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| error_message(&val));
                continue;
            }
            _ => {}
        }
        if let Some(item) = val.get("item") {
            let is_answer = matches!(
                item_kind(item),
                None | Some("agent_message" | "assistant_message")
            );
            if let (true, Some(text)) = (is_answer, item.get("text").and_then(Value::as_str)) {
                answer = Some(text.to_string());
            }
        } else if let Some(s) = val
            .get("result")
            .or_else(|| val.get("delta"))
            .or_else(|| val.get("text"))
            .and_then(Value::as_str)
        {
            loose.push(s.to_string());
        }
    }

    if let Some(answer) = answer {
        return Ok(answer);
    }
    if !loose.is_empty() {
        return Ok(loose.join("\n"));
    }
    // Codex also emits `error` events for retries it recovers from, so one
    // only counts as the outcome when no answer followed.
    if let Some(reported) = reported {
        anyhow::bail!("{reported}");
    }
    if saw_json {
        anyhow::bail!("no assistant text in CLI output: {}", excerpt(trimmed));
    }
    Ok(trimmed.to_string())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[tokio::test]
    async fn hung_cli_is_stopped_at_the_timeout() {
        let mut cmd = Command::new("sleep");
        cmd.arg("30");
        let started = std::time::Instant::now();
        let err = run_with_timeout(cmd, "claude-subscription-cli", Duration::from_millis(200))
            .await
            .unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(err.to_string().contains("did not finish within"));
    }

    #[test]
    fn claude_error_result_is_not_returned_as_model_output() {
        let raw = r#"{"type":"result","subtype":"success","is_error":true,"result":"Claude AI usage limit reached|1767225600"}"#;
        let err = extract_headless_cli_text(raw).unwrap_err();
        assert!(err.to_string().contains("usage limit reached"));

        let raw = r#"{"type":"result","subtype":"error_max_turns","is_error":false}"#;
        assert!(extract_headless_cli_text(raw).is_err());

        let raw = r#"{"type":"result","subtype":"success","is_error":false,"result":"the plan"}"#;
        assert_eq!(extract_headless_cli_text(raw).unwrap(), "the plan");
    }

    #[test]
    fn gemini_json_response_and_error_shapes() {
        let ok = r#"{"response":"the plan","stats":{}}"#;
        assert_eq!(extract_headless_cli_text(ok).unwrap(), "the plan");

        let failed =
            r#"{"error":{"type":"Error","message":"Please set an Auth method","code":41}}"#;
        let err = extract_headless_cli_text(failed).unwrap_err();
        assert!(err.to_string().contains("Please set an Auth method"));
    }

    #[test]
    fn codex_ndjson_keeps_only_the_final_agent_message() {
        let raw = concat!(
            "{\"type\":\"thread.started\",\"thread_id\":\"t1\"}\n",
            "{\"type\":\"item.completed\",\"item\":{\"id\":\"i0\",\"type\":\"reasoning\",\"text\":\"**Thinking about files**\"}}\n",
            "{\"type\":\"error\",\"message\":\"Reconnecting... 1/5\"}\n",
            "{\"type\":\"item.completed\",\"item\":{\"id\":\"i1\",\"type\":\"agent_message\",\"text\":\"{\\\"steps\\\":[]}\"}}\n",
            "{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":1,\"output_tokens\":2}}\n",
        );
        assert_eq!(extract_headless_cli_text(raw).unwrap(), "{\"steps\":[]}");
    }

    #[test]
    fn codex_failures_and_empty_output_are_errors() {
        let failed = concat!(
            "{\"type\":\"thread.started\",\"thread_id\":\"t1\"}\n",
            "{\"type\":\"turn.failed\",\"error\":{\"message\":\"You've hit your usage limit.\"}}\n",
        );
        let err = extract_headless_cli_text(failed).unwrap_err();
        assert!(err.to_string().contains("usage limit"));

        let no_answer = concat!(
            "{\"type\":\"thread.started\",\"thread_id\":\"t1\"}\n",
            "{\"type\":\"error\",\"message\":\"stream disconnected\"}\n",
        );
        let err = extract_headless_cli_text(no_answer).unwrap_err();
        assert!(err.to_string().contains("stream disconnected"));

        assert!(extract_headless_cli_text("  \n").is_err());
        assert_eq!(
            extract_headless_cli_text("plain answer").unwrap(),
            "plain answer"
        );
    }
}
