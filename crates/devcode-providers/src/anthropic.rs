use anyhow::{Context, Result};
use async_trait::async_trait;
use devcode_core::{CompletionResponse, EventSink, Role, TokenUsage, ToolCall, ToolDefinition};
use reqwest::Client;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::{
    auth::{resolve_fresh_credential, store::ProviderId},
    cloud_http_client, emit_single_shot, send_with_retry, CompletionRequest, ModelProvider,
};

#[derive(Debug, Clone)]
pub struct AnthropicApiProvider {
    client: Client,
    model: String,
}

impl AnthropicApiProvider {
    #[must_use]
    pub fn new(model_override: Option<String>) -> Self {
        Self {
            client: cloud_http_client(false),
            model: model_override.unwrap_or_else(|| "claude-sonnet-4-20250514".to_string()),
        }
    }
}

#[async_trait]
impl ModelProvider for AnthropicApiProvider {
    fn name(&self) -> &str {
        "anthropic-api"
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

impl AnthropicApiProvider {
    async fn request(
        &self,
        req: CompletionRequest,
        sink: Option<&dyn EventSink>,
    ) -> Result<CompletionResponse> {
        let (cred, _) = resolve_fresh_credential(ProviderId::Anthropic, false)
            .await?
            .context(
                "Anthropic API key not configured; run `devcode auth login anthropic --api-key`",
            )?;
        let api_key = cred.primary_secret().to_string();

        let mut system_parts = Vec::new();
        let mut wire_msgs = Vec::new();
        for m in &req.messages {
            match m.role {
                Role::System => system_parts.push(m.content.clone()),
                Role::User => wire_msgs.push(json!({ "role": "user", "content": m.content })),
                Role::Assistant => {
                    let mut blocks = Vec::new();
                    if !m.content.trim().is_empty() {
                        blocks.push(json!({ "type": "text", "text": m.content }));
                    }
                    for tc in &m.tool_calls {
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments
                        }));
                    }
                    wire_msgs.push(json!({ "role": "assistant", "content": blocks }));
                }
                Role::Tool => wire_msgs.push(json!({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": m.tool_call_id.clone().unwrap_or_default(),
                        "content": m.content
                    }]
                })),
            }
        }

        let tools: Vec<Value> = req.tools.iter().map(to_anthropic_tool).collect();
        let max_tokens = max_output_tokens(&self.model);
        let mut payload = json!({
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": wire_msgs,
        });
        if !system_parts.is_empty() {
            payload["system"] = json!(system_parts.join("\n\n"));
        }
        if !tools.is_empty() {
            payload["tools"] = json!(tools);
        }

        let http_req = self
            .client
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&payload);
        let resp = send_with_retry(http_req, "Anthropic API", sink).await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("Anthropic API returned {status}: {body}");
        }

        let val: Value = resp
            .json()
            .await
            .context("failed reading Anthropic /v1/messages response")?;
        parse_messages_response(&val, max_tokens, &self.model, self.name())
    }
}

/// Output cap sent as `max_tokens`. Claude 3.x models reject more than 8,192;
/// newer models get room for a full multi-file plan.
fn max_output_tokens(model: &str) -> u64 {
    if model.contains("claude-3") {
        8_192
    } else {
        16_384
    }
}

fn parse_messages_response(
    val: &Value,
    max_tokens: u64,
    model: &str,
    provider: &str,
) -> Result<CompletionResponse> {
    let mut text_parts = Vec::new();
    let mut tool_calls = Vec::new();

    if let Some(blocks) = val.get("content").and_then(Value::as_array) {
        for b in blocks {
            match b.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(t) = b.get("text").and_then(Value::as_str) {
                        text_parts.push(t.to_string());
                    }
                }
                Some("tool_use") => {
                    if let Some(name) = b.get("name").and_then(Value::as_str) {
                        let id = b
                            .get("id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                            .unwrap_or_else(|| {
                                format!("toolu_{}", &Uuid::new_v4().to_string()[..8])
                            });
                        let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                        tool_calls.push(ToolCall {
                            id,
                            name: name.to_string(),
                            arguments: input,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    let input_tokens = val
        .get("usage")
        .and_then(|u| u.get("input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output_tokens = val
        .get("usage")
        .and_then(|u| u.get("output_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let stop_reason = val.get("stop_reason").and_then(Value::as_str);
    if stop_reason == Some("max_tokens") {
        anyhow::bail!(
            "Anthropic response was cut off at max_tokens ({max_tokens}) before it finished"
        );
    }
    if tool_calls.is_empty() && text_parts.iter().all(|t| t.trim().is_empty()) {
        anyhow::bail!(
            "Anthropic returned an empty response (stop_reason: {})",
            stop_reason.unwrap_or("none")
        );
    }

    Ok(CompletionResponse {
        content: text_parts.join("\n"),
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

fn to_anthropic_tool(def: &ToolDefinition) -> Value {
    json!({
        "name": def.name,
        "description": def.description,
        "input_schema": def.parameters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_truncated_and_empty_responses() {
        let truncated = json!({
            "content": [{ "type": "text", "text": "{\"steps\": [" }],
            "stop_reason": "max_tokens"
        });
        let err = parse_messages_response(&truncated, 16_384, "m", "anthropic-api").unwrap_err();
        assert!(err.to_string().contains("cut off at max_tokens"));

        let empty = json!({ "content": [], "stop_reason": "refusal" });
        let err = parse_messages_response(&empty, 16_384, "m", "anthropic-api").unwrap_err();
        assert!(err
            .to_string()
            .contains("empty response (stop_reason: refusal)"));

        let ok = json!({
            "content": [
                { "type": "text", "text": "plan" },
                { "type": "tool_use", "id": "toolu_1", "name": "read_file", "input": { "path": "a" } }
            ],
            "stop_reason": "tool_use",
            "usage": { "input_tokens": 3, "output_tokens": 5 }
        });
        let resp = parse_messages_response(&ok, 16_384, "m", "anthropic-api").unwrap();
        assert_eq!(resp.content, "plan");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.usage.output_tokens, 5);
    }
}
