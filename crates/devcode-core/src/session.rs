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

    let split_at = messages.len().saturating_sub(keep_recent);
    if split_at > start_idx {
        let mut summary_lines = Vec::new();
        for msg in &messages[start_idx..split_at] {
            let role_tag = match msg.role {
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
                Role::System => "system",
            };
            let preview: String = msg
                .content
                .lines()
                .next()
                .unwrap_or("")
                .chars()
                .take(140)
                .collect();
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
