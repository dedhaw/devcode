pub mod cli_bridge;
pub mod copilot_and_api;
pub mod ollama;

use anyhow::Result;
use async_trait::async_trait;
use devcode_core::{
    config::DevcodeConfig, CompletionResponse, Message, ThinkLevel, ToolDefinition,
};

use crate::cli_bridge::{discover_cli_bridges, CliBridgeProvider, CliSubscriptionKind};
use crate::copilot_and_api::{AuthStore, CopilotOrApiProvider};
use crate::ollama::OllamaProvider;

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub messages: Vec<Message>,
    pub tools: Vec<ToolDefinition>,
    pub think: ThinkLevel,
    pub temperature: Option<f32>,
}

#[async_trait]
pub trait ModelProvider: Send + Sync {
    fn name(&self) -> &str;
    fn model_id(&self) -> &str;
    fn is_cloud(&self) -> bool;
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse>;
}

/// Resolves the best available cloud subscription provider according to user config,
/// stored OAuth credentials (`~/.config/devcode/auth.json`), env API keys, and installed
/// official subscription CLIs (`claude`, `codex`, `gemini`).
pub fn resolve_cloud_provider(cfg: &DevcodeConfig) -> Option<Box<dyn ModelProvider>> {
    let pref = cfg.cloud_backend.trim().to_ascii_lowercase();
    let auth_store = AuthStore::load().unwrap_or_default();

    match pref.as_str() {
        "claude-cli" | "claude" => {
            CliBridgeProvider::detect(CliSubscriptionKind::ClaudeCode, cfg.cloud_model.clone())
                .map(|p| Box::new(p) as Box<dyn ModelProvider>)
        }
        "codex-cli" | "codex" => {
            CliBridgeProvider::detect(CliSubscriptionKind::CodexCli, cfg.cloud_model.clone())
                .map(|p| Box::new(p) as Box<dyn ModelProvider>)
        }
        "gemini-cli" | "gemini" => {
            CliBridgeProvider::detect(CliSubscriptionKind::GeminiCli, cfg.cloud_model.clone())
                .map(|p| Box::new(p) as Box<dyn ModelProvider>)
        }
        "copilot" => CopilotOrApiProvider::from_copilot_store(&auth_store, cfg.cloud_model.clone())
            .map(|p| Box::new(p) as Box<dyn ModelProvider>),
        "openai-compat" | "api" => CopilotOrApiProvider::from_env(cfg.cloud_model.clone())
            .map(|p| Box::new(p) as Box<dyn ModelProvider>),
        _ => {
            // Auto priority:
            // 1. GitHub Copilot OAuth if logged in via `/login copilot`
            // 2. Official installed CLI subscriptions (`claude`, `codex`, `gemini`)
            // 3. Environment API keys (`OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`)
            if let Some(p) =
                CopilotOrApiProvider::from_copilot_store(&auth_store, cfg.cloud_model.clone())
            {
                return Some(Box::new(p));
            }
            if let Some(first_cli) = discover_cli_bridges(cfg.cloud_model.clone())
                .into_iter()
                .next()
            {
                return Some(Box::new(first_cli));
            }
            if let Some(p) = CopilotOrApiProvider::from_env(cfg.cloud_model.clone()) {
                return Some(Box::new(p));
            }
            None
        }
    }
}

#[must_use]
pub fn build_local_ollama_provider(cfg: &DevcodeConfig) -> OllamaProvider {
    OllamaProvider::new(&cfg.ollama_base_url, &cfg.local_model, cfg.local_num_ctx)
}
