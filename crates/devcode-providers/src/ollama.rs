use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use devcode_core::{
    CompletionResponse, Message, Role, ThinkLevel, TokenUsage, ToolCall, ToolDefinition,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use crate::{CompletionRequest, ModelProvider};

const DEFAULT_MAX_STEP_DURATION: Duration = Duration::from_secs(120);
const DEFAULT_MAX_THINKING_CHARS: usize = 16_000;

/// First-class native Ollama `/api/chat` provider built specifically around
/// `inkling-2-mini-64k` (`inkling2` renderer/parser):
/// - Preserves granular `think` level strings (`none` .. `max`)
/// - Pins `num_ctx` (default 98,304 on 48GB Apple Silicon) and `keep_alive: "30m"`
/// - Applies `num_predict`, wall-clock step timeout, and reasoning-loop guards
/// - Supports multimodal `images` and native JSON tool calls
#[derive(Debug, Clone)]
pub struct OllamaProvider {
    client: Client,
    base_url: String,
    model: String,
    num_ctx: usize,
    max_step_duration: Duration,
    max_thinking_chars: usize,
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
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            model: model.to_string(),
            num_ctx,
            max_step_duration: DEFAULT_MAX_STEP_DURATION,
            max_thinking_chars: DEFAULT_MAX_THINKING_CHARS,
        }
    }

    #[must_use]
    pub fn with_guards(mut self, max_step_duration: Duration, max_thinking_chars: usize) -> Self {
        if !max_step_duration.is_zero() {
            self.max_step_duration = max_step_duration;
        }
        if max_thinking_chars > 0 {
            self.max_thinking_chars = max_thinking_chars;
        }
        self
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
            "num_predict": num_predict_for_think(req.think),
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
        let deadline = self.max_step_duration;

        let raw_resp = tokio::time::timeout(deadline, self.client.post(&url).json(&body).send())
            .await
            .with_context(|| {
                format!(
                    "Ollama generation exceeded step guard timeout ({}s) — try lowering /think or narrowing the prompt",
                    deadline.as_secs()
                )
            })?
            .with_context(|| format!("failed calling Ollama /api/chat at {url}"))?;

        if !raw_resp.status().is_success() {
            let status = raw_resp.status();
            let err_text = raw_resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama returned {status}: {err_text}");
        }

        let parsed: OllamaChatResponse = tokio::time::timeout(deadline, raw_resp.json())
            .await
            .with_context(|| {
                format!(
                    "Ollama response body exceeded step guard timeout ({}s)",
                    deadline.as_secs()
                )
            })?
            .context("failed decoding Ollama /api/chat response")?;

        if parsed.message.tool_calls.is_empty() && parsed.message.content.trim().is_empty() {
            if let Some(thinking) = parsed.message.thinking.as_deref() {
                if let Some(reason) = detect_thinking_loop(thinking, self.max_thinking_chars) {
                    anyhow::bail!(
                        "local model aborted by thinking guard ({reason}); lower /think or clarify the task"
                    );
                }
            }
        }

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
    } else {
        let start = trimmed.find("```json")?;
        let rest = &trimmed[start + 7..];
        let end = rest.find("```")?;
        rest[..end].trim()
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

/// Caps Ollama `num_predict` per thinking tier so a single reasoning step cannot
/// generate unbounded monologues when stuck on an ambiguous task.
#[must_use]
pub fn num_predict_for_think(think: ThinkLevel) -> usize {
    match think {
        ThinkLevel::None | ThinkLevel::Minimal => 1_536,
        ThinkLevel::Low => 2_048,
        ThinkLevel::Medium => 3_584,
        ThinkLevel::High => 6_144,
        ThinkLevel::XHigh | ThinkLevel::Max => 10_240,
    }
}

/// Detects runaway reasoning monologues: either exceeding `max_chars` or repeating
/// the same 64-character phrase 4+ times inside the recent thinking window.
#[must_use]
pub fn detect_thinking_loop(thinking: &str, max_chars: usize) -> Option<&'static str> {
    if max_chars > 0 && thinking.chars().count() > max_chars {
        return Some("thinking character ceiling exceeded");
    }

    let tail: String = thinking
        .chars()
        .rev()
        .take(2_400)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let normalized: String = tail.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = normalized.chars().collect();
    let window = 64usize;
    if chars.len() < window * 4 {
        return None;
    }

    for start in (0..=chars.len() - window).step_by(32) {
        let needle: String = chars[start..start + window].iter().collect();
        if normalized.matches(&needle).count() >= 4 {
            return Some("repetitive thinking loop detected");
        }
    }

    None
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
        assert_eq!(payload["options"]["num_predict"], 10_240);
        assert_eq!(payload["model"], "inkling-2-mini-64k:latest");
    }

    #[test]
    fn scales_num_predict_by_think_level() {
        assert_eq!(num_predict_for_think(ThinkLevel::Low), 2_048);
        assert_eq!(num_predict_for_think(ThinkLevel::Medium), 3_584);
        assert_eq!(num_predict_for_think(ThinkLevel::High), 6_144);
        assert_eq!(num_predict_for_think(ThinkLevel::XHigh), 10_240);
    }

    #[test]
    fn detects_runaway_and_repetitive_thinking_loops() {
        let normal = "First I check Cargo.toml, then inspect main.rs, then run cargo test.";
        assert_eq!(detect_thinking_loop(normal, 16_000), None);

        let too_long = "a".repeat(500);
        assert_eq!(
            detect_thinking_loop(&too_long, 200),
            Some("thinking character ceiling exceeded")
        );

        let repeated = "Wait if I stage only the clear hunks then composer.rs is untracked so maybe I should stash first. ".repeat(6);
        assert_eq!(
            detect_thinking_loop(&repeated, 16_000),
            Some("repetitive thinking loop detected")
        );
    }
}
