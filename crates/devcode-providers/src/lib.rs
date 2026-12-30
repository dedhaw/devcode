pub mod anthropic;
pub mod auth;
pub mod cli_bridge;
pub mod codex_api;
pub mod copilot_and_api;
pub mod gemini;
pub mod ollama;

use std::time::Duration;

use anyhow::{Context, Result};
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
        emit_single_shot(&resp, sink);
        Ok(resp)
    }
}

/// Replays a non-streamed response into `sink` as one thinking/content delta.
pub(crate) fn emit_single_shot(resp: &CompletionResponse, sink: &dyn EventSink) {
    if let Some(thinking) = &resp.thinking {
        if !thinking.is_empty() {
            sink.on_event(TurnEvent::ThinkingDelta(thinking.clone()));
        }
    }
    if !resp.content.is_empty() && resp.tool_calls.is_empty() {
        sink.on_event(TurnEvent::ContentDelta(resp.content.clone()));
    }
}

const CLOUD_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
/// Whole-request budget for single-shot cloud calls (reasoning + generation).
const CLOUD_TOTAL_TIMEOUT: Duration = Duration::from_secs(600);
/// Longest silence tolerated on a streamed cloud response; a healthy stream
/// may run far longer than this in total.
const CLOUD_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_SEND_ATTEMPTS: u32 = 4;
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

/// HTTP client for cloud providers. Streaming clients are bounded by idleness
/// only; single-shot clients get a total deadline because the response headers
/// only arrive once generation has finished.
pub(crate) fn cloud_http_client(streaming: bool) -> reqwest::Client {
    let builder = reqwest::Client::builder().connect_timeout(CLOUD_CONNECT_TIMEOUT);
    let builder = if streaming {
        builder.read_timeout(CLOUD_STREAM_IDLE_TIMEOUT)
    } else {
        builder.timeout(CLOUD_TOTAL_TIMEOUT)
    };
    builder.build().unwrap_or_else(|_| reqwest::Client::new())
}

fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 429 | 500 | 502 | 503 | 504 | 529)
}

/// Failures before any response arrived. A request that already ran into the
/// total deadline is not retried: that would multiply a ten-minute wait.
fn is_retryable_send_error(err: &reqwest::Error) -> bool {
    err.is_connect() || (err.is_request() && !err.is_timeout())
}

fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
}

/// Backoff before retry number `attempt` (1-based). `None` means the server
/// asked for a longer wait than is worth holding the turn open for.
fn retry_delay(attempt: u32, retry_after: Option<Duration>) -> Option<Duration> {
    let jitter = Duration::from_millis(u64::try_from(uuid::Uuid::new_v4().as_u128() % 500).ok()?);
    match retry_after {
        Some(wait) if wait > MAX_RETRY_AFTER => None,
        Some(wait) => Some(wait + jitter),
        None => Some(Duration::from_secs(1 << attempt.saturating_sub(1).min(4)) + jitter),
    }
}

/// Sends `req`, retrying transient failures (connection errors and
/// 408/429/5xx/529) with backoff that honours `Retry-After`. Any other
/// response, success or not, is returned for the caller to interpret.
pub(crate) async fn send_with_retry(
    req: reqwest::RequestBuilder,
    label: &str,
    sink: Option<&dyn EventSink>,
) -> Result<reqwest::Response> {
    let mut current = req;
    let mut attempt = 1u32;
    loop {
        let spare = if attempt < MAX_SEND_ATTEMPTS {
            current.try_clone()
        } else {
            None
        };
        let outcome = current.send().await;
        let retry = match &outcome {
            Ok(resp) if is_retryable_status(resp.status()) => Some((
                format!("returned {}", resp.status()),
                parse_retry_after(resp.headers()),
            )),
            Err(err) if is_retryable_send_error(err) => Some((format!("failed ({err})"), None)),
            _ => None,
        };
        let plan = retry.and_then(|(reason, retry_after)| {
            Some((reason, retry_delay(attempt, retry_after)?, spare?))
        });
        let Some((reason, delay, next)) = plan else {
            return outcome.with_context(|| format!("failed calling {label}"));
        };
        if let Some(sink) = sink {
            sink.on_event(TurnEvent::PhaseStarted {
                label: format!(
                    "{label} {reason} - retrying in {}s (attempt {}/{MAX_SEND_ATTEMPTS})",
                    delay.as_secs().max(1),
                    attempt + 1
                ),
            });
        }
        tokio::time::sleep(delay).await;
        current = next;
        attempt += 1;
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

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    struct RecordingSink(Mutex<Vec<TurnEvent>>);
    impl EventSink for RecordingSink {
        fn on_event(&self, ev: TurnEvent) {
            self.0.lock().unwrap().push(ev);
        }
    }

    /// Serves one canned HTTP response per accepted connection, in order.
    async fn serve_canned(responses: Vec<&'static str>) -> String {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for raw in responses {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let _ = stream.read(&mut buf).await;
                let _ = stream.write_all(raw.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        });
        format!("http://{addr}/")
    }

    #[tokio::test]
    async fn retries_transient_status_then_returns_success() {
        let url = serve_canned(vec![
            "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
        ])
        .await;
        let sink = RecordingSink(Mutex::new(Vec::new()));
        let resp = send_with_retry(reqwest::Client::new().post(&url), "test API", Some(&sink))
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let events = sink.0.lock().unwrap();
        assert!(matches!(
            events.as_slice(),
            [TurnEvent::PhaseStarted { label }] if label.contains("returned 503") && label.contains("attempt 2/4")
        ));
    }

    #[tokio::test]
    async fn does_not_retry_client_errors() {
        let url = serve_canned(vec![
            "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        ])
        .await;
        let resp = send_with_retry(reqwest::Client::new().post(&url), "test API", None)
            .await
            .unwrap();
        assert_eq!(resp.status(), 401);
    }

    #[test]
    fn retry_delay_honours_retry_after_and_gives_up_on_long_waits() {
        assert_eq!(retry_delay(1, Some(Duration::from_secs(600))), None);
        let waited = retry_delay(1, Some(Duration::from_secs(7))).unwrap();
        assert!(waited >= Duration::from_secs(7) && waited < Duration::from_secs(8));
        let third = retry_delay(3, None).unwrap();
        assert!(third >= Duration::from_secs(4) && third < Duration::from_secs(5));
    }
}
