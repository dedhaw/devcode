use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::ThinkLevel;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DevcodeConfig {
    #[serde(default = "default_ollama_url")]
    pub ollama_base_url: String,
    #[serde(default = "default_local_model")]
    pub local_model: String,
    #[serde(default = "default_num_ctx")]
    pub local_num_ctx: usize,
    #[serde(default = "default_local_temperature")]
    pub local_temperature: f32,
    #[serde(default = "default_scout_think")]
    pub scout_think: ThinkLevel,
    #[serde(default = "default_builder_think")]
    pub builder_think: ThinkLevel,
    /// Preferred cloud subscription backend: "auto", "claude-cli", "codex-cli", "gemini-cli", "copilot", "openai-compat"
    #[serde(default = "default_cloud_backend")]
    pub cloud_backend: String,
    #[serde(default)]
    pub cloud_model: Option<String>,
    #[serde(default = "default_max_local_retries")]
    pub max_local_retries: usize,
    #[serde(default = "default_scout_max_steps")]
    pub scout_max_steps: usize,
    #[serde(default = "default_builder_max_steps")]
    pub builder_max_steps: usize,
    #[serde(default = "default_local_step_timeout_secs")]
    pub local_step_timeout_secs: u64,
    #[serde(default = "default_local_max_thinking_chars")]
    pub local_max_thinking_chars: usize,
    #[serde(default = "default_sandbox_bash")]
    pub sandbox_bash: bool,
    /// Isolate agent edits onto a clean `devcode/<session>` git worktree when in a git repo
    #[serde(default = "default_auto_worktree")]
    pub auto_worktree: bool,
    /// Automatically create checkpoint commits on the isolated session branch after Builder edits
    #[serde(default = "default_auto_commit")]
    pub auto_commit: bool,
    /// Automatically record turns to the active SageOx team ledger when `.sageox/` is present
    #[serde(default = "default_ox_record")]
    pub ox_record: bool,
}

fn default_ollama_url() -> String {
    std::env::var("OLLAMA_HOST").unwrap_or_else(|_| "http://127.0.0.1:11434".to_string())
}

fn default_local_model() -> String {
    "inkling-2-mini-64k:latest".to_string()
}

fn default_num_ctx() -> usize {
    98_304
}

fn default_local_temperature() -> f32 {
    1.0
}

fn default_scout_think() -> ThinkLevel {
    ThinkLevel::Low
}

fn default_builder_think() -> ThinkLevel {
    ThinkLevel::High
}

fn default_cloud_backend() -> String {
    "auto".to_string()
}

fn default_max_local_retries() -> usize {
    2
}

fn default_scout_max_steps() -> usize {
    8
}

fn default_builder_max_steps() -> usize {
    28
}

fn default_local_step_timeout_secs() -> u64 {
    180
}

fn default_local_max_thinking_chars() -> usize {
    16_000
}

fn default_sandbox_bash() -> bool {
    cfg!(target_os = "macos")
}

fn default_auto_worktree() -> bool {
    true
}

fn default_auto_commit() -> bool {
    true
}

fn default_ox_record() -> bool {
    true
}

impl Default for DevcodeConfig {
    fn default() -> Self {
        Self {
            ollama_base_url: default_ollama_url(),
            local_model: default_local_model(),
            local_num_ctx: default_num_ctx(),
            local_temperature: default_local_temperature(),
            scout_think: default_scout_think(),
            builder_think: default_builder_think(),
            cloud_backend: default_cloud_backend(),
            cloud_model: None,
            max_local_retries: default_max_local_retries(),
            scout_max_steps: default_scout_max_steps(),
            builder_max_steps: default_builder_max_steps(),
            local_step_timeout_secs: default_local_step_timeout_secs(),
            local_max_thinking_chars: default_local_max_thinking_chars(),
            sandbox_bash: default_sandbox_bash(),
            auto_worktree: default_auto_worktree(),
            auto_commit: default_auto_commit(),
            ox_record: default_ox_record(),
        }
    }
}

impl DevcodeConfig {
    #[must_use]
    pub fn config_dir() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("devcode")
    }

    #[must_use]
    pub fn data_dir() -> PathBuf {
        dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("devcode")
    }

    pub fn load(repo_root: Option<&Path>) -> Result<Self> {
        if let Some(root) = repo_root {
            let repo_cfg = root.join(".devcode").join("config.toml");
            if repo_cfg.exists() {
                let raw = std::fs::read_to_string(&repo_cfg)?;
                return Ok(toml::from_str(&raw)?);
            }
        }
        let global_cfg = Self::config_dir().join("config.toml");
        if global_cfg.exists() {
            let raw = std::fs::read_to_string(&global_cfg)?;
            return Ok(toml::from_str(&raw)?);
        }
        Ok(Self::default())
    }
}
