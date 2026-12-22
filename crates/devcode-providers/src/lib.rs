pub mod anthropic;
pub mod auth;
pub mod cli_bridge;
pub mod codex_api;
pub mod copilot_and_api;
pub mod gemini;
pub mod ollama;

use anyhow::Result;
use async_trait::async_trait;
use devcode_core::{
    config::DevcodeConfig, CompletionResponse, EventSink, Message, ThinkLevel, ToolDefinition,
    TurnEvent,
};

use crate::{
    anthropic::AnthropicApiProvider,
    auth::store::{CredentialVault, ProviderId},
    cli_bridge::{discover_cli_bridges, CliBridgeProvider, CliSubscriptionKind},
    codex_api::OpenAiCodexProvider,
    copilot_and_api::OpenAiCompatibleCloudProvider,
    gemini::GeminiApiProvider,
    ollama::OllamaProvider,
};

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

    async fn complete_streaming(
        &self,
        req: CompletionRequest,
        sink: &dyn EventSink,
    ) -> Result<CompletionResponse> {
        let resp = self.complete(req).await?;
        if let Some(thinking) = &resp.thinking {
            if !thinking.is_empty() {
                sink.on_event(TurnEvent::ThinkingDelta(thinking.clone()));
            }
        }
        if !resp.content.is_empty() && resp.tool_calls.is_empty() {
            sink.on_event(TurnEvent::ContentDelta(resp.content.clone()));
        }
        Ok(resp)
    }
}

/// Instantiates a specific `ProviderId` when explicitly requested via `--cloud` or `/provider`.
#[must_use]
pub fn instantiate_provider(
    provider_id: ProviderId,
    model_override: Option<String>,
) -> Option<Box<dyn ModelProvider>> {
    match provider_id {
        ProviderId::OpenaiCodex => Some(Box::new(OpenAiCodexProvider::new(model_override))),
        ProviderId::Anthropic => Some(Box::new(AnthropicApiProvider::new(model_override))),
        ProviderId::Gemini => Some(Box::new(GeminiApiProvider::new(model_override))),
        ProviderId::Copilot
        | ProviderId::Openrouter
        | ProviderId::Meta
        | ProviderId::Openai
        | ProviderId::OllamaCloud => Some(Box::new(OpenAiCompatibleCloudProvider::new(
            provider_id,
            model_override,
        ))),
        ProviderId::ClaudeCli => {
            CliBridgeProvider::detect(CliSubscriptionKind::ClaudeCode, model_override)
                .map(|p| Box::new(p) as Box<dyn ModelProvider>)
        }
        ProviderId::CodexCli => {
            CliBridgeProvider::detect(CliSubscriptionKind::CodexCli, model_override)
                .map(|p| Box::new(p) as Box<dyn ModelProvider>)
        }
        ProviderId::GeminiCli => {
            CliBridgeProvider::detect(CliSubscriptionKind::GeminiCli, model_override)
                .map(|p| Box::new(p) as Box<dyn ModelProvider>)
        }
    }
}

/// Resolves the active Cloud Lead provider from user configuration, OAuth/Keychain vault,
/// environment variables, or installed official Subscription CLIs (`claude`, `codex`, `gemini`).
#[must_use]
pub fn resolve_cloud_provider(cfg: &DevcodeConfig) -> Option<Box<dyn ModelProvider>> {
    // Setup-assigned orchestrator takes precedence over the legacy flat field.
    let pref = cfg.orchestrator_backend().trim();
    if !pref.is_empty() && !pref.eq_ignore_ascii_case("auto") && !pref.eq_ignore_ascii_case("local")
    {
        if let Some(pid) = ProviderId::parse(pref) {
            let model = cfg
                .agents
                .orchestrator
                .model
                .clone()
                .or_else(|| cfg.cloud_model.clone());
            return instantiate_provider(pid, model);
        }
    }
    if cfg
        .agents
        .orchestrator
        .backend
        .eq_ignore_ascii_case("local")
    {
        return None;
    }
    let pref = cfg.cloud_backend.trim();
    if !pref.is_empty() && !pref.eq_ignore_ascii_case("auto") {
        if let Some(pid) = ProviderId::parse(pref) {
            return instantiate_provider(pid, cfg.cloud_model.clone());
        }
    }

    let vault = CredentialVault::load().ok();

    // 1. Prefer native OAuth subscriptions stored in Vault or env (`openai-codex`, `copilot`, `openrouter`, `meta`)
    for pid in [
        ProviderId::OpenaiCodex,
        ProviderId::Copilot,
        ProviderId::Openrouter,
        ProviderId::Meta,
        ProviderId::Anthropic,
        ProviderId::Gemini,
        ProviderId::Openai,
        ProviderId::OllamaCloud,
    ] {
        let has_env = pid
            .env_var_candidates()
            .iter()
            .any(|k| std::env::var(k).is_ok_and(|v| !v.trim().is_empty()));
        let has_vault = vault.as_ref().and_then(|v| v.get(pid)).is_some();
        if has_env || has_vault {
            return instantiate_provider(pid, cfg.cloud_model.clone());
        }
    }

    // 2. Fallback to auto-discovered official Subscription CLIs (`claude`, `codex`, `gemini`)
    if let Some(first_cli) = discover_cli_bridges(cfg.cloud_model.clone())
        .into_iter()
        .next()
    {
        return Some(Box::new(first_cli));
    }

    None
}

#[must_use]
pub fn build_local_ollama_provider(cfg: &DevcodeConfig) -> OllamaProvider {
    build_agent_ollama_provider(cfg, cfg.coding_model())
}

/// Builds an Ollama provider for one setup-assigned agent (coding/research).
#[must_use]
pub fn build_agent_ollama_provider(cfg: &DevcodeConfig, model: &str) -> OllamaProvider {
    OllamaProvider::new(&cfg.ollama_base_url, model, cfg.local_num_ctx).with_guards(
        std::time::Duration::from_secs(cfg.local_step_timeout_secs),
        cfg.local_max_thinking_chars,
    )
}
