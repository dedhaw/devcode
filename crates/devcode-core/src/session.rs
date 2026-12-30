use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{config::DevcodeConfig, Message, Role};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionEntry {
    pub seq: usize,
    pub ts: DateTime<Utc>,
    pub model: Option<String>,
    pub message: Message,
}

#[derive(Debug, Clone)]
pub struct LocalSessionRecorder {
    pub session_id: String,
    pub path: PathBuf,
    seq: usize,
}

impl LocalSessionRecorder {
    pub fn create() -> Result<Self> {
        let session_id = format!(
            "{}-{}",
            Utc::now().format("%Y%m%dT%H%M%SZ"),
            &Uuid::new_v4().to_string()[..8]
        );
        let dir = DevcodeConfig::data_dir().join("sessions");
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{session_id}.jsonl"));
        Ok(Self {
            session_id,
            path,
            seq: 0,
        })
    }

    pub fn append(&mut self, message: &Message, model: Option<&str>) -> Result<()> {
        self.seq += 1;
        let entry = SessionEntry {
            seq: self.seq,
            ts: Utc::now(),
            model: model.map(ToString::to_string),
            message: message.clone(),
        };
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(file, "{}", serde_json::to_string(&entry)?)?;
        Ok(())
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Keeps the static system prompt pinned at index 0 (preserving Ollama KV cache)
/// while compacting older tool outputs when conversation length grows large.
#[must_use]
pub fn compact_messages(messages: &[Message], keep_recent: usize) -> Vec<Message> {
    if messages.len() <= keep_recent + 2 {
        return messages.to_vec();
    }

    let mut result = Vec::new();
    let start_idx = if messages.first().map(|m| m.role) == Some(Role::System) {
        result.push(messages[0].clone());
        1
    } else {
        0
    };

    let mut split_at = messages.len().saturating_sub(keep_recent);
    // Never start the kept tail on a tool result whose originating assistant
    // tool-call message would be summarized away (backends reject orphan results).
    while split_at > start_idx && messages[split_at].role == Role::Tool {
        split_at -= 1;
    }
    if split_at > start_idx {
        let mut summary_lines = Vec::new();
        for msg in &messages[start_idx..split_at] {
            let role_tag = match msg.role {
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
                Role::System => "system",
            };
            let mut preview: String = msg
                .content
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("")
                .chars()
                .take(140)
                .collect();
            if preview.is_empty() && !msg.tool_calls.is_empty() {
                let names: Vec<&str> = msg.tool_calls.iter().map(|tc| tc.name.as_str()).collect();
                preview = format!("(called {})", names.join(", "));
            }
            if !preview.is_empty() {
                summary_lines.push(format!("- [{role_tag}] {preview}"));
            }
        }
        result.push(Message::user(format!(
            "[Compacted {} earlier turns]\n{}",
            split_at - start_idx,
            summary_lines.join("\n")
        )));
    }

    result.extend_from_slice(&messages[split_at..]);
    result
}

/// Fast heuristic token estimate (~3.5 chars/token + per-message framing overhead)
/// for live context telemetry and auto-compaction triggers.
#[must_use]
pub fn estimate_history_tokens(messages: &[Message]) -> u64 {
    let mut total_chars = 0usize;
    for msg in messages {
        total_chars += msg.content.len() + 24;
        for tc in &msg.tool_calls {
            total_chars += tc.name.len() + tc.arguments.to_string().len() + 16;
        }
    }
    u64::try_from((total_chars * 2) / 7).unwrap_or(u64::MAX)
}

/// Compacts bulky `Role::Tool` outputs older than the `keep_recent_tools` most recent tool
/// messages while keeping `messages[0]` (system prompt) and all recent turns verbatim.
/// Returns `(compacted_messages, count_of_compacted_tool_outputs)`.
#[must_use]
pub fn compact_stale_tool_outputs(
    messages: &[Message],
    keep_recent_tools: usize,
) -> (Vec<Message>, usize) {
    let tool_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (m.role == Role::Tool).then_some(i))
        .collect();

    if tool_indices.len() <= keep_recent_tools {
        return (messages.to_vec(), 0);
    }

    let compact_cutoff = tool_indices.len() - keep_recent_tools;
    let compact_set: std::collections::HashSet<usize> =
        tool_indices[..compact_cutoff].iter().copied().collect();

    let mut out = Vec::with_capacity(messages.len());
    let mut compacted = 0usize;

    for (idx, msg) in messages.iter().enumerate() {
        if compact_set.contains(&idx)
            && msg.content.len() > 600
            && !msg.content.contains("[compacted stale tool output")
        {
            let first_line = msg
                .content
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("(tool output)")
                .chars()
                .take(160)
                .collect::<String>();
            let line_count = msg.content.lines().count();
            let orig_bytes = msg.content.len();
            let mut shrunk = msg.clone();
            shrunk.content = format!(
                "{first_line}\n[compacted stale tool output: {line_count} lines / {orig_bytes} bytes — re-read targeted line range if needed]"
            );
            out.push(shrunk);
            compacted += 1;
        } else {
            out.push(msg.clone());
        }
    }

    (out, compacted)
}

/// Loads a local session JSONL file and returns the replayed messages (in order).
/// Malformed lines are skipped.
#[must_use]
pub fn load_session(path: &Path) -> Vec<Message> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(entry) = serde_json::from_str::<SessionEntry>(line) {
            out.push(entry.message);
        }
    }
    out
}

/// Lists local session files (id, path, mtime) in the data dir, newest first.
#[must_use]
pub fn list_local_sessions() -> Vec<(String, PathBuf, std::time::SystemTime)> {
    let dir = DevcodeConfig::data_dir().join("sessions");
    let Ok(rd) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        out.push((id, path, mtime));
    }
    out.sort_by_key(|a| std::cmp::Reverse(a.2));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_messages_keeps_tool_results_with_their_tool_call() {
        let call = |id: &str| crate::ToolCall {
            id: id.to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({ "path": "a.rs" }),
        };
        let mut msgs = vec![Message::system("sys"), Message::user("do the thing")];
        for i in 0..4 {
            msgs.push(Message::assistant(
                "",
                vec![call(&format!("a{i}")), call(&format!("b{i}"))],
            ));
            msgs.push(Message::tool_result(format!("a{i}"), "read_file", "out a"));
            msgs.push(Message::tool_result(format!("b{i}"), "read_file", "out b"));
        }

        // keep_recent=4 would naively start the tail on the second tool result of a pair.
        for keep in 1..=8 {
            let out = compact_messages(&msgs, keep);
            assert_eq!(out[0].role, Role::System);
            let mut open: std::collections::HashSet<String> = std::collections::HashSet::new();
            for m in &out {
                match m.role {
                    Role::Assistant => open.extend(m.tool_calls.iter().map(|tc| tc.id.clone())),
                    Role::Tool => {
                        let id = m.tool_call_id.clone().unwrap_or_default();
                        assert!(
                            open.contains(&id),
                            "orphan tool result {id} with keep={keep}"
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn compacts_stale_tool_outputs_preserving_system_and_recent_tools() {
        let big = format!(
            "File: src/lib.rs (lines 1-200 of 500)\n{}",
            "x\n".repeat(500)
        );
        let msgs = vec![
            Message::system("static system prompt"),
            Message::user("implement feature"),
            Message::tool_result("c1", "read_file", big.clone()),
            Message::tool_result("c2", "read_file", big.clone()),
            Message::tool_result("c3", "read_file", big.clone()),
            Message::tool_result("c4", "read_file", big.clone()),
            Message::tool_result("c5", "read_file", big.clone()),
        ];

        let before = estimate_history_tokens(&msgs);
        let (compacted, count) = compact_stale_tool_outputs(&msgs, 3);
        let after = estimate_history_tokens(&compacted);

        assert_eq!(count, 2);
        assert_eq!(compacted[0].role, Role::System);
        assert_eq!(compacted[0].content, "static system prompt");
        assert!(compacted[2]
            .content
            .contains("[compacted stale tool output"));
        assert!(compacted[3]
            .content
            .contains("[compacted stale tool output"));
        assert_eq!(compacted[4].content, big);
        assert_eq!(compacted[5].content, big);
        assert_eq!(compacted[6].content, big);
        assert!(after < before);
    }
}
