use anyhow::{Context, Result};
use async_trait::async_trait;
use devcode_core::{
    CompletionResponse, EventSink, Message, Role, TokenUsage, ToolCall, ToolDefinition,
};
use reqwest::Client;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::{
    auth::{
        copilot_oauth::{infer_copilot_initiator, parse_copilot_base_url},
        resolve_fresh_credential,
        store::{ProviderId, StoredCredential},
    },
    cloud_http_client, emit_single_shot, send_with_retry, CompletionRequest, ModelProvider,
};

#[derive(Debug, Clone)]
pub struct OpenAiCompatibleCloudProvider {
    client: Client,
    provider_id: ProviderId,
    model: String,
}

impl OpenAiCompatibleCloudProvider {
    #[must_use]
    pub fn new(provider_id: ProviderId, model_override: Option<String>) -> Self {
        let default_model = match provider_id {
            ProviderId::Copilot => "claude-sonnet-4",
            ProviderId::Openrouter => "anthropic/claude-sonnet-4",
            ProviderId::Meta => "llama-4-maverick",
            ProviderId::Openai => "gpt-5",
            ProviderId::OllamaCloud => "qwen3-coder",
            _ => "gpt-5",
        };
        Self {
            client: cloud_http_client(false),
            provider_id,
            model: model_override.unwrap_or_else(|| default_model.to_string()),
        }
    }
}

#[async_trait]
impl ModelProvider for OpenAiCompatibleCloudProvider {
    fn name(&self) -> &str {
        self.provider_id.as_str()
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn is_cloud(&self) -> bool {
        true
    }

    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.request(req, None).await
    }

    async fn complete_streaming(
        &self,
        req: CompletionRequest,
        sink: &dyn EventSink,
    ) -> Result<CompletionResponse> {
        let resp = self.request(req, Some(sink)).await?;
        emit_single_shot(&resp, sink);
        Ok(resp)
    }
}

impl OpenAiCompatibleCloudProvider {
    async fn request(
        &self,
        req: CompletionRequest,
        sink: Option<&dyn EventSink>,
    ) -> Result<CompletionResponse> {
        let (cred, _) = resolve_fresh_credential(self.provider_id, true)
            .await?
            .with_context(|| {
                format!(
                    "`{}` credentials not configured; run `devcode auth login {}`",
                    self.provider_id.as_str(),
                    self.provider_id.as_str()
                )
            })?;

        let (base_url, bearer) = resolve_endpoint(&cred, self.provider_id)?;

        let messages: Vec<Value> = req.messages.iter().map(to_openai_msg).collect();
        let tools: Vec<Value> = req.tools.iter().map(to_openai_tool).collect();

        let mut payload = json!({
            "model": self.model,
            "messages": messages,
        });
        if !tools.is_empty() {
            payload["tools"] = json!(tools);
        }

        let mut http_req = self
            .client
            .post(format!(
                "{}/chat/completions",
                base_url.trim_end_matches('/')
            ))
            .bearer_auth(bearer)
            .json(&payload);

        if self.provider_id == ProviderId::Copilot {
            let initiator = infer_copilot_initiator(&req.messages);
            let has_images = req.messages.iter().any(|m| !m.images.is_empty());
            http_req = http_req
                .header("User-Agent", "GitHubCopilotChat/0.35.0")
                .header("Editor-Version", "vscode/1.107.0")
                .header("Copilot-Integration-Id", "vscode-chat")
                .header("Openai-Intent", "conversation-edits")
                .header("X-Initiator", initiator);
            if has_images {
                http_req = http_req.header("Copilot-Vision-Request", "true");
            }
        }

        let label = format!("{} API", self.provider_id.as_str());
        let resp = send_with_retry(http_req, &label, sink).await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "{} returned {status}: {err_text}",
                self.provider_id.as_str()
            );
        }

        let val: Value = resp
            .json()
            .await
            .with_context(|| format!("failed reading {} response", self.provider_id.as_str()))?;
        parse_chat_completion(&val, &self.model, self.name())
    }
}

const COPILOT_SESSION_MISSING: &str =
    "GitHub Copilot session token unavailable; run `devcode auth login copilot` to sign in again";

/// Picks the chat-completions base URL and bearer for `cred`. A GitHub token is
/// only ever sent to Copilot's own endpoint, never to another vendor's host.
fn resolve_endpoint(cred: &StoredCredential, provider_id: ProviderId) -> Result<(String, String)> {
    Ok(match (cred, provider_id) {
        (
            StoredCredential::OAuth {
                enterprise_domain,
                cached_session_token: Some(sess_tok),
                ..
            },
            ProviderId::Copilot,
        ) => (
            parse_copilot_base_url(sess_tok, enterprise_domain.as_deref()),
            sess_tok.clone(),
        ),
        (_, ProviderId::Copilot) => anyhow::bail!(COPILOT_SESSION_MISSING),
        (StoredCredential::ApiKey { api_key, base_url }, p) => {
            let default_url = match p {
                ProviderId::Openrouter => "https://openrouter.ai/api/v1",
                ProviderId::Meta => "https://api.llama.com/compat/v1",
                ProviderId::OllamaCloud => "https://ollama.com/v1",
                _ => "https://api.openai.com/v1",
            };
            (
                base_url.clone().unwrap_or_else(|| default_url.to_string()),
                api_key.clone(),
            )
        }
        (StoredCredential::OAuth { access_token, .. }, ProviderId::Meta) => (
            "https://api.llama.com/compat/v1".to_string(),
            access_token.clone(),
        ),
        _ => (
            "https://api.openai.com/v1".to_string(),
            cred.primary_secret().to_string(),
        ),
    })
}

fn parse_chat_completion(val: &Value, model: &str, provider: &str) -> Result<CompletionResponse> {
    let choice = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .context("empty choices in OpenAI-compatible response")?;

    let msg = choice.get("message").context("missing message in choice")?;
    let content = msg
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();

    let tool_calls: Vec<ToolCall> = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|tc| {
                    let func = tc.get("function")?;
                    let name = func.get("name")?.as_str()?.to_string();
                    let raw_args = func.get("arguments")?;
                    let args = match raw_args {
                        Value::String(s) => {
                            serde_json::from_str(s).unwrap_or(Value::String(s.clone()))
                        }
                        other => other.clone(),
                    };
                    let id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                        .unwrap_or_else(|| format!("call_{}", &Uuid::new_v4().to_string()[..8]));
                    Some(ToolCall {
                        id,
                        name,
                        arguments: args,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let input_tokens = val
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output_tokens = val
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let finish_reason = choice.get("finish_reason").and_then(Value::as_str);
    match finish_reason {
        Some("length") => anyhow::bail!(
            "{provider} response was cut off at the output token limit (finish_reason: length)"
        ),
        Some("content_filter") => {
            anyhow::bail!("{provider} response was blocked (finish_reason: content_filter)")
        }
        _ => {}
    }
    if tool_calls.is_empty() && content.trim().is_empty() {
        anyhow::bail!(
            "{provider} returned an empty response (finish_reason: {})",
            finish_reason.unwrap_or("none")
        );
    }

    Ok(CompletionResponse {
        content,
        thinking: None,
        tool_calls,
        usage: TokenUsage {
            input_tokens,
            output_tokens,
            ..TokenUsage::default()
        },
        model: model.to_string(),
        provider: provider.to_string(),
    })
}

fn to_openai_msg(m: &Message) -> Value {
    match m.role {
        Role::System => json!({ "role": "system", "content": m.content }),
        Role::User => json!({ "role": "user", "content": m.content }),
        Role::Assistant => {
            if m.tool_calls.is_empty() {
                json!({ "role": "assistant", "content": m.content })
            } else {
                let calls: Vec<Value> = m
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments.to_string()
                            }
                        })
                    })
                    .collect();
                json!({ "role": "assistant", "content": m.content, "tool_calls": calls })
            }
        }
        Role::Tool => json!({
            "role": "tool",
            "tool_call_id": m.tool_call_id.clone().unwrap_or_default(),
            "content": m.content,
        }),
    }
}

fn to_openai_tool(def: &ToolDefinition) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": def.name,
            "description": def.description,
            "parameters": def.parameters,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn github_oauth(session: Option<&str>) -> StoredCredential {
        StoredCredential::OAuth {
            access_token: "gho_exampletoken".to_string(),
            refresh_token: String::new(),
            expires_at_ms: None,
            account_id: None,
            enterprise_domain: None,
            cached_session_token: session.map(str::to_string),
            cached_session_expires_ms: None,
        }
    }

    #[test]
    fn copilot_without_session_token_never_falls_back_to_another_host() {
        let err = resolve_endpoint(&github_oauth(None), ProviderId::Copilot).unwrap_err();
        assert!(err.to_string().contains("session token unavailable"));

        let (url, bearer) =
            resolve_endpoint(&github_oauth(Some("tid=1;exp=2")), ProviderId::Copilot).unwrap();
        assert!(!url.contains("api.openai.com"));
        assert_eq!(bearer, "tid=1;exp=2");
    }

    #[test]
    fn rejects_truncated_filtered_and_empty_completions() {
        let truncated = json!({
            "choices": [{ "message": { "content": "{\"steps\": [" }, "finish_reason": "length" }]
        });
        let err = parse_chat_completion(&truncated, "m", "openrouter").unwrap_err();
        assert!(err.to_string().contains("finish_reason: length"));

        let empty = json!({
            "choices": [{ "message": { "content": null }, "finish_reason": "stop" }]
        });
        let err = parse_chat_completion(&empty, "m", "openrouter").unwrap_err();
        assert!(err.to_string().contains("empty response"));

        let ok = json!({
            "choices": [{
                "message": {
                    "content": "",
                    "tool_calls": [{ "id": "c1", "function": { "name": "read_file", "arguments": "{\"path\":\"a\"}" } }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let resp = parse_chat_completion(&ok, "m", "openrouter").unwrap();
        assert_eq!(resp.tool_calls[0].arguments["path"], "a");
    }
}
