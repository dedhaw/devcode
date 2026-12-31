pub mod config;
pub mod events;
pub mod process;
pub mod prompt;
pub mod session;
pub mod skills;
pub mod worktree;

pub use events::{EventSink, NoopEventSink, TurnEvent};

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Native thinking levels supported by `inkling-2-mini-64k` (`inkling2` renderer in Ollama)
/// and mapped onto reasoning effort for cloud frontier models when applicable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ThinkLevel {
    None,
    Minimal,
    Low,
    Medium,
    #[default]
    High,
    XHigh,
    Max,
}

impl ThinkLevel {
    #[must_use]
    pub fn as_ollama_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "false" | "none" | "off" => Some(Self::None),
            "minimal" | "min" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "true" | "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// Optional base64-encoded images for multimodal local models (`inkling-2-mini-64k`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
}

impl Message {
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    #[must_use]
    pub fn assistant(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            images: Vec::new(),
            tool_calls,
            tool_call_id: None,
            tool_name: None,
        }
    }

    #[must_use]
    pub fn tool_result(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            tool_name: Some(tool_name.into()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Milliseconds spent generating `output_tokens`. Zero when the provider
    /// does not report timing (everything but local Ollama).
    #[serde(default)]
    pub generation_ms: u64,
    /// Milliseconds spent reading the prompt before the first output token.
    /// Near zero when the runner reused its prompt cache.
    #[serde(default)]
    pub prompt_ms: u64,
    /// Milliseconds spent loading the model into memory.
    #[serde(default)]
    pub load_ms: u64,
}

impl TokenUsage {
    /// Adds `other` into `self`, timing included.
    pub fn accumulate(&mut self, other: &TokenUsage) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.generation_ms += other.generation_ms;
        self.prompt_ms += other.prompt_ms;
        self.load_ms += other.load_ms;
    }

    /// Output tokens per second of generation time; `None` when no generation
    /// time was recorded. On a sum of calls this is the per-request average,
    /// not the combined throughput of requests that ran at the same time.
    #[must_use]
    pub fn tokens_per_second(&self) -> Option<f64> {
        if self.generation_ms == 0 || self.output_tokens == 0 {
            return None;
        }
        Some(self.output_tokens as f64 * 1000.0 / self.generation_ms as f64)
    }

    /// Short human summary such as `1.3k tok @ 61 tok/s, prompt 6.5s`. Parts
    /// that are zero (or under 0.05s) are left out; empty when all are.
    #[must_use]
    pub fn timing_summary(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.output_tokens > 0 {
            let mut generated = format!("{} tok", format_token_count(self.output_tokens));
            if let Some(rate) = self.tokens_per_second() {
                generated.push_str(&format!(" @ {rate:.0} tok/s"));
            }
            parts.push(generated);
        }
        for (label, ms) in [("prompt", self.prompt_ms), ("load", self.load_ms)] {
            if ms >= 50 {
                parts.push(format!("{label} {:.1}s", ms as f64 / 1000.0));
            }
        }
        parts.join(", ")
    }
}

fn format_token_count(tokens: u64) -> String {
    if tokens < 1_000 {
        tokens.to_string()
    } else if tokens < 99_950 {
        format!("{:.1}k", tokens as f64 / 1000.0)
    } else {
        format!("{:.0}k", tokens as f64 / 1000.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub content: String,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub usage: TokenUsage,
    pub model: String,
    pub provider: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct QuestionOption {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<String>,
    pub question: String,
    #[serde(default)]
    pub options: Vec<QuestionOption>,
    #[serde(default)]
    pub multi_select: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct QuestionAnswer {
    pub question: String,
    pub selected: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuestionResponse {
    Answered(Vec<QuestionAnswer>),
    Cancelled,
}

type ReadSliceKey = (PathBuf, usize, usize, u64);

/// Enforces Claude-Code / Claw-Code style read-before-edit discipline across tools
/// and tracks per-turn read slices to avoid duplicating unchanged file reads into context.
#[derive(Debug, Clone, Default)]
pub struct ReadTracker {
    read_paths: Arc<RwLock<HashSet<PathBuf>>>,
    turn_slices: Arc<RwLock<HashSet<ReadSliceKey>>>,
}

impl ReadTracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_read(&self, path: &Path) {
        let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        if let Ok(mut guard) = self.read_paths.write() {
            guard.insert(canonical);
        }
    }

    #[must_use]
    pub fn has_read(&self, path: &Path) -> bool {
        if !path.exists() {
            return true;
        }
        let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        self.read_paths
            .read()
            .map(|guard| guard.contains(&canonical))
            .unwrap_or(false)
    }

    /// Returns `true` if this exact `(path, start_line, end_line, mtime_ms)` slice was
    /// already returned in the current turn; otherwise records it and returns `false`.
    ///
    /// A hit is one-shot: it forgets the slice, so repeating the read returns the real
    /// content. The earlier output may have been compacted out of the model's context
    /// (or read by a different agent), and a permanent refusal would loop the model.
    #[must_use]
    pub fn check_and_record_turn_slice(
        &self,
        path: &Path,
        start_line: usize,
        end_line: usize,
        mtime_ms: u64,
    ) -> bool {
        let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let key = (canonical, start_line, end_line, mtime_ms);
        if let Ok(mut guard) = self.turn_slices.write() {
            if guard.remove(&key) {
                true
            } else {
                guard.insert(key);
                false
            }
        } else {
            false
        }
    }

    pub fn clear_turn_slices(&self) {
        if let Ok(mut guard) = self.turn_slices.write() {
            guard.clear();
        }
    }

    #[must_use]
    pub fn read_count(&self) -> usize {
        self.read_paths.read().map(|g| g.len()).unwrap_or(0)
    }
}

/// Deterministic secret scrubber used before sending local context to cloud subscriptions
/// when `ox agent redact` is unavailable or as a defense-in-depth first pass.
#[must_use]
pub fn scrub_secrets(input: &str) -> (String, usize) {
    let patterns = [
        r"sk-[A-Za-z0-9_\-]{20,}",
        r"gh[pousr]_[A-Za-z0-9_]{20,}",
        r"github_pat_[A-Za-z0-9_]{20,}",
        r"AIza[0-9A-Za-z\-_]{35}",
        r"xox[baprs]-[A-Za-z0-9\-]{10,}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
    ];

    let mut current = input.to_string();
    let mut redactions = 0usize;

    for pat in patterns {
        if let Ok(re) = regex::Regex::new(pat) {
            let matches = re.find_iter(&current).count();
            if matches > 0 {
                redactions += matches;
                current = re.replace_all(&current, "[REDACTED_SECRET]").into_owned();
            }
        }
    }

    (current, redactions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn think_level_roundtrip() {
        assert_eq!(ThinkLevel::from_label("xhigh"), Some(ThinkLevel::XHigh));
        assert_eq!(ThinkLevel::Minimal.as_ollama_str(), "minimal");
    }

    #[test]
    fn token_usage_without_timing_still_parses_and_reports_no_rate() {
        let old: TokenUsage =
            serde_json::from_str(r#"{"input_tokens":120,"output_tokens":42}"#).unwrap();
        assert_eq!(old.input_tokens, 120);
        assert_eq!(old.generation_ms, 0);
        assert_eq!(old.tokens_per_second(), None);
        assert_eq!(old.timing_summary(), "42 tok");
        assert_eq!(TokenUsage::default().timing_summary(), "");
    }

    #[test]
    fn token_usage_accumulates_timing_and_summarises_it() {
        let mut total = TokenUsage::default();
        total.accumulate(&TokenUsage {
            input_tokens: 6_000,
            output_tokens: 800,
            generation_ms: 13_000,
            prompt_ms: 6_400,
            load_ms: 20,
        });
        total.accumulate(&TokenUsage {
            input_tokens: 6_200,
            output_tokens: 500,
            generation_ms: 8_311,
            prompt_ms: 100,
            load_ms: 0,
        });
        assert_eq!(total.input_tokens, 12_200);
        assert_eq!(total.output_tokens, 1_300);
        assert_eq!(total.generation_ms, 21_311);
        let rate = total.tokens_per_second().unwrap();
        assert!((rate - 61.0).abs() < 0.01, "{rate}");
        assert_eq!(total.timing_summary(), "1.3k tok @ 61 tok/s, prompt 6.5s");

        total.load_ms = 2_140;
        total.output_tokens = 123_456;
        total.generation_ms = 0;
        assert_eq!(total.timing_summary(), "123k tok, prompt 6.5s, load 2.1s");
    }

    #[test]
    fn repeated_slice_read_is_refused_only_once() {
        let tracker = ReadTracker::new();
        let path = Path::new("/nonexistent/devcode-read-tracker.rs");
        assert!(!tracker.check_and_record_turn_slice(path, 1, 220, 7));
        assert!(tracker.check_and_record_turn_slice(path, 1, 220, 7));
        assert!(!tracker.check_and_record_turn_slice(path, 1, 220, 7));
        assert!(tracker.check_and_record_turn_slice(path, 1, 220, 7));
        tracker.clear_turn_slices();
        assert!(!tracker.check_and_record_turn_slice(path, 1, 220, 7));
    }

    #[test]
    fn secret_scrubber_redacts_tokens() {
        let sample = "Authorization: Bearer ghp_1234567890abcdefghijklmnopqrstuvwx";
        let (scrubbed, count) = scrub_secrets(sample);
        assert_eq!(count, 1);
        assert!(scrubbed.contains("[REDACTED_SECRET]"));
        assert!(!scrubbed.contains("ghp_123456"));
    }
}
