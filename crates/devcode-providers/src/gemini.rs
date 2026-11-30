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
pub struct GeminiApiProvider {
    client: Client,
    model: String,
}

impl GeminiApiProvider {
    #[must_use]
    pub fn new(model_override: Option<String>) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            client,
            model: model_override.unwrap_or_else(|| "gemini-2.5-pro".to_string()),
        }
    }
}

#[async_trait]
impl ModelProvider for GeminiApiProvider {
    fn name(&self) -> &str {
        "gemini-api"
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn is_cloud(&self) -> bool {
        true
    }

    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        let (cred, _) = resolve_fresh_credential(ProviderId::Gemini, false)
            .await?
            .context("Gemini API key not configured; run `devcode auth login gemini --api-key`")?;
        let api_key = cred.primary_secret().to_string();

        let mut system_parts = Vec::new();
        let mut contents = Vec::new();
        for m in &req.messages {
            match m.role {
                Role::System => system_parts.push(m.content.clone()),
                Role::User => contents.push(json!({
                    "role": "user",
                    "parts": [{ "text": m.content }]
                })),
                Role::Assistant => {
                    let mut parts = Vec::new();
                    if !m.content.trim().is_empty() {
                        parts.push(json!({ "text": m.content }));
                    }
                    for tc in &m.tool_calls {
                        parts.push(json!({
                            "functionCall": {
                                "name": tc.name,
                                "args": tc.arguments
                            }
                        }));
                    }
                    contents.push(json!({ "role": "model", "parts": parts }));
                }
                Role::Tool => contents.push(json!({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": m.tool_name.clone().unwrap_or_else(|| "tool".to_string()),
                            "response": { "output": m.content }
                        }
                    }]
                })),
            }
        }

        let mut payload = json!({ "contents": contents });
        if !system_parts.is_empty() {
            payload["systemInstruction"] = json!({
                "parts": [{ "text": system_parts.join("\n\n") }]
            });
        }
        if !req.tools.is_empty() {
            let decls: Vec<Value> = req.tools.iter().map(to_gemini_tool).collect();
            payload["tools"] = json!([{ "functionDeclarations": decls }]);
        }

        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            self.model
        );
        let resp = self
            .client
            .post(&url)
            .header("x-goog-api-key", api_key)
            .json(&payload)
            .send()
            .await
            .context("failed calling Gemini generateContent API")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("Gemini API returned {status}: {body}");
        }

        let val: Value = resp.json().await?;
        let mut text_parts = Vec::new();
        let mut tool_calls = Vec::new();

        if let Some(parts) = val
            .get("candidates")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(|c| c.get("content"))
            .and_then(|c| c.get("parts"))
            .and_then(Value::as_array)
        {
            for p in parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    text_parts.push(t.to_string());
                }
                if let Some(fc) = p.get("functionCall") {
                    if let Some(name) = fc.get("name").and_then(Value::as_str) {
                        let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                        tool_calls.push(ToolCall {
                            id: format!("call_{}", &Uuid::new_v4().to_string()[..8]),
                            name: name.to_string(),
                            arguments: args,
                        });
                    }
                }
            }
        }

        let input_tokens = val
            .get("usageMetadata")
            .and_then(|u| u.get("promptTokenCount"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let output_tokens = val
            .get("usageMetadata")
            .and_then(|u| u.get("candidatesTokenCount"))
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

fn to_gemini_tool(def: &ToolDefinition) -> Value {
    json!({
        "name": def.name,
        "description": def.description,
        "parameters": def.parameters,
    })
}
