use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use devcode_core::{CompletionResponse, Role, TokenUsage, ToolCall, ToolDefinition};
use reqwest::Client;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::{
    auth::{resolve_fresh_credential, store::ProviderId},
    CompletionRequest, ModelProvider,
};

#[derive(Debug, Clone)]
pub struct AnthropicApiProvider {
    client: Client,
    model: String,
}

impl AnthropicApiProvider {
    #[must_use]
    pub fn new(model_override: Option<String>) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            client,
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
        let mut payload = json!({
            "model": self.model,
            "max_tokens": 8192,
            "messages": wire_msgs,
        });
        if !system_parts.is_empty() {
            payload["system"] = json!(system_parts.join("\n\n"));
        }
        if !tools.is_empty() {
            payload["tools"] = json!(tools);
        }

        let resp = self
            .client
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&payload)
            .send()
            .await
            .context("failed calling Anthropic /v1/messages")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("Anthropic API returned {status}: {body}");
        }

        let val: Value = resp.json().await?;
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

        Ok(CompletionResponse {
            content: text_parts.join("\n"),
            thinking: None,
            tool_calls,
            usage: TokenUsage {
                input_tokens,
                output_tokens,
            },
            model: self.model.clone(),
            provider: self.name().to_string(),
        })
    }
}

fn to_anthropic_tool(def: &ToolDefinition) -> Value {
    json!({
        "name": def.name,
        "description": def.description,
        "input_schema": def.parameters,
    })
}
