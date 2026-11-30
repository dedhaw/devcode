use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use devcode_core::{CompletionResponse, Message, Role, TokenUsage, ToolCall, ToolDefinition};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use crate::{CompletionRequest, ModelProvider};

/// First-class native Ollama `/api/chat` provider built specifically around
/// `inkling-2-mini-64k` (`inkling2` renderer/parser):
/// - Preserves granular `think` level strings (`none` .. `max`)
/// - Pins `num_ctx` (default 98,304 on 48GB Apple Silicon) and `keep_alive: "30m"`
/// - Supports multimodal `images` and native JSON tool calls
#[derive(Debug, Clone)]
pub struct OllamaProvider {
    client: Client,
    base_url: String,
    model: String,
    num_ctx: usize,
}

#[derive(Debug, Serialize)]
struct OllamaChatRequest<'a> {
    model: &'a str,
    messages: Vec<OllamaWireMessage>,
    stream: bool,
    think: &'a str,
    keep_alive: &'a str,
    options: Value,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<Value>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OllamaWireMessage {
    role: String,
    content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    images: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<OllamaWireToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_name: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OllamaWireToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    function: OllamaWireFunction,
}

#[derive(Debug, Serialize, Deserialize)]
struct OllamaWireFunction {
    name: String,
    arguments: Value,
}

#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    model: String,
    message: OllamaWireMessage,
    #[serde(default)]
    prompt_eval_count: u64,
    #[serde(default)]
    eval_count: u64,
}

impl OllamaProvider {
    #[must_use]
    pub fn new(base_url: &str, model: &str, num_ctx: usize) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            model: model.to_string(),
            num_ctx,
        }
    }

    pub async fn list_local_models(&self) -> Result<Vec<String>> {
        let url = format!("{}/api/tags", self.base_url);
        let resp: Value = self
            .client
            .get(&url)
            .timeout(Duration::from_secs(4))
            .send()
            .await
            .with_context(|| format!("failed to reach Ollama at {url}"))?
            .error_for_status()?
            .json()
            .await?;

        let names = resp
            .get("models")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| {
                        m.get("name")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(names)
    }

    #[must_use]
    pub fn build_wire_payload<'a>(&'a self, req: &'a CompletionRequest) -> Value {
        let wire_messages: Vec<OllamaWireMessage> =
            req.messages.iter().map(to_ollama_message).collect();
        let wire_tools: Vec<Value> = req.tools.iter().map(to_ollama_tool).collect();

        let mut opts = json!({
            "num_ctx": self.num_ctx,
        });
        if let Some(temp) = req.temperature {
            opts["temperature"] = json!(temp);
        }

        let payload = OllamaChatRequest {
            model: &self.model,
            messages: wire_messages,
            stream: false,
            think: req.think.as_ollama_str(),
            keep_alive: "30m",
            options: opts,
            tools: wire_tools,
        };
        serde_json::to_value(payload).unwrap_or_else(|_| json!({}))
    }
}

#[async_trait]
impl ModelProvider for OllamaProvider {
    fn name(&self) -> &str {
        "ollama-local"
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn is_cloud(&self) -> bool {
        false
    }

    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        let url = format!("{}/api/chat", self.base_url);
        let body = self.build_wire_payload(&req);

        let raw_resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .with_context(|| format!("failed calling Ollama /api/chat at {url}"))?;

        if !raw_resp.status().is_success() {
            let status = raw_resp.status();
            let err_text = raw_resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama returned {status}: {err_text}");
        }

        let parsed: OllamaChatResponse = raw_resp
            .json()
            .await
            .context("failed decoding Ollama /api/chat response")?;

        let mut tool_calls: Vec<ToolCall> = parsed
            .message
            .tool_calls
            .into_iter()
            .map(|tc| {
                let args = match tc.function.arguments {
                    Value::String(s) => serde_json::from_str(&s).unwrap_or(Value::String(s)),
                    other => other,
                };
                ToolCall {
                    id: tc
                        .id
                        .unwrap_or_else(|| format!("call_{}", &Uuid::new_v4().to_string()[..8])),
                    name: tc.function.name,
                    arguments: args,
                }
            })
            .collect();

        // Fallback parser if an open-weights model emits a fenced JSON tool_call block in text.
        if tool_calls.is_empty() && !req.tools.is_empty() {
            if let Some(fallback_call) =
                try_parse_inline_tool_call(&parsed.message.content, &req.tools)
            {
                tool_calls.push(fallback_call);
            }
        }

        Ok(CompletionResponse {
            content: parsed.message.content,
            thinking: parsed.message.thinking,
            tool_calls,
            usage: TokenUsage {
                input_tokens: parsed.prompt_eval_count,
                output_tokens: parsed.eval_count,
            },
            model: parsed.model,
            provider: "ollama-local".to_string(),
        })
    }
}

fn to_ollama_message(msg: &Message) -> OllamaWireMessage {
    let role = match msg.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
    .to_string();

    let tool_calls = msg
        .tool_calls
        .iter()
        .map(|tc| OllamaWireToolCall {
            id: Some(tc.id.clone()),
            function: OllamaWireFunction {
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            },
        })
        .collect();

    OllamaWireMessage {
        role,
        content: msg.content.clone(),
        thinking: None,
        images: msg.images.clone(),
        tool_calls,
        tool_name: msg.tool_name.clone(),
    }
}

fn to_ollama_tool(def: &ToolDefinition) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": def.name,
            "description": def.description,
            "parameters": def.parameters,
        }
    })
}

fn try_parse_inline_tool_call(content: &str, declared: &[ToolDefinition]) -> Option<ToolCall> {
    let trimmed = content.trim();
    let candidate = if trimmed.starts_with('{') && trimmed.ends_with('}') {
        trimmed
    } else if let Some(start) = trimmed.find("```json") {
        let rest = &trimmed[start + 7..];
        let end = rest.find("```")?;
        rest[..end].trim()
    } else {
        return None;
    };

    let val: Value = serde_json::from_str(candidate).ok()?;
    let name = val.get("name")?.as_str()?;
    if !declared.iter().any(|d| d.name == name) {
        return None;
    }
    let arguments = val.get("arguments").cloned().unwrap_or_else(|| json!({}));

    Some(ToolCall {
        id: format!("call_{}", &Uuid::new_v4().to_string()[..8]),
        name: name.to_string(),
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use devcode_core::ThinkLevel;

    #[test]
    fn serializes_native_inkling2_think_and_num_ctx() {
        let provider = OllamaProvider::new(
            "http://127.0.0.1:11434",
            "inkling-2-mini-64k:latest",
            98_304,
        );
        let req = CompletionRequest {
            messages: vec![Message::user("Inspect Cargo.toml")],
            tools: Vec::new(),
            think: ThinkLevel::XHigh,
            temperature: Some(0.1),
        };
        let payload = provider.build_wire_payload(&req);
        assert_eq!(payload["think"], "xhigh");
        assert_eq!(payload["options"]["num_ctx"], 98_304);
        assert_eq!(payload["model"], "inkling-2-mini-64k:latest");
    }
}
