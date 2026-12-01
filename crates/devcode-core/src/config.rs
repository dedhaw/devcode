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
    #[serde(default = "default_sandbox_bash")]
    pub sandbox_bash: bool,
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

fn default_sandbox_bash() -> bool {
    cfg!(target_os = "macos")
}

impl Default for DevcodeConfig {
    fn default() -> Self {
        Self {
            ollama_base_url: default_ollama_url(),
            local_model: default_local_model(),
            local_num_ctx: default_num_ctx(),
            scout_think: default_scout_think(),
            builder_think: default_builder_think(),
            cloud_backend: default_cloud_backend(),
            cloud_model: None,
            max_local_retries: default_max_local_retries(),
            scout_max_steps: default_scout_max_steps(),
            builder_max_steps: default_builder_max_steps(),
            sandbox_bash: default_sandbox_bash(),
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
