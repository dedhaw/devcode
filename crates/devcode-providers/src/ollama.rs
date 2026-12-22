use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use async_trait::async_trait;
use devcode_core::{
    CompletionResponse, EventSink, Message, Role, ThinkLevel, TokenUsage, ToolCall, ToolDefinition,
    TurnEvent,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use crate::{CompletionRequest, ModelProvider};

const DEFAULT_MAX_STEP_DURATION: Duration = Duration::from_secs(300);
const DEFAULT_MAX_THINKING_CHARS: usize = 32_000;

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
    #[serde(default)]
    message: Option<OllamaWireMessage>,
    #[serde(default)]
    prompt_eval_count: u64,
    #[serde(default)]
    eval_count: u64,
}

/// One locally installed Ollama model, as reported by `ollama ls` / `/api/tags`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledModel {
    pub name: String,
    pub size_bytes: u64,
    pub parameter_size: Option<String>,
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
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Pulls `model` via streaming `POST /api/pull`, printing progress.
    /// Returns once Ollama reports `status: done`.
    pub async fn pull_model(&self, model: &str) -> Result<()> {
        let url = format!("{}/api/pull", self.base_url);
        let resp = self
            .client
            .post(&url)
            .json(&serde_json::json!({ "model": model, "stream": true }))
            .send()
            .await
            .with_context(|| {
                format!("failed to reach Ollama at {url} (is `ollama serve` running?)")
            })?;
        let bytes = resp
            .error_for_status()?
            .bytes()
            .await
            .context("Ollama pull error")?;
        let text = String::from_utf8_lossy(&bytes);
        if text.contains("\"error\"") {
            anyhow::bail!("Ollama pull failed: {text}");
        }
        eprintln!("  pulled {model}");
        Ok(())
    }

    /// True if `GET /api/tags` answers — i.e. `ollama serve` is up.
    pub async fn is_reachable(&self) -> bool {
        self.list_local_models().await.is_ok()
    }

    /// Spawns a detached `ollama serve` (null stdio) and polls until reachable.
    /// Returns `Ok(true)` if the server is up afterwards, `Ok(false)` if the
    /// `ollama` binary is missing or the server did not come up in 10s.
    pub async fn ensure_server_running(&self) -> bool {
        if self.is_reachable().await {
            return true;
        }
        if std::process::Command::new("ollama")
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_err()
        {
            return false;
        }
        let _ = std::process::Command::new("ollama")
            .arg("serve")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();
        for _ in 0..20 {
            tokio::time::sleep(Duration::from_millis(500)).await;
            if self.is_reachable().await {
                return true;
            }
        }
        false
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

    /// One row of `ollama ls` (from `GET /api/tags`).
    pub async fn list_installed_models(&self) -> Result<Vec<InstalledModel>> {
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
        Ok(resp
            .get("models")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| {
                        m.get("name")
                            .and_then(Value::as_str)
                            .map(|name| InstalledModel {
                                name: name.to_string(),
                                size_bytes: m.get("size").and_then(Value::as_u64).unwrap_or(0),
                                parameter_size: m
                                    .get("details")
                                    .and_then(|d| d.get("parameter_size"))
                                    .and_then(Value::as_str)
                                    .map(str::to_string),
                            })
                    })
                    .collect()
            })
            .unwrap_or_default())
    }

    pub async fn list_local_models(&self) -> Result<Vec<String>> {
        Ok(self
            .list_installed_models()
            .await?
            .into_iter()
            .map(|m| m.name)
            .collect())
    }

    #[must_use]
    pub fn build_wire_payload<'a>(&'a self, req: &'a CompletionRequest) -> Value {
        self.build_wire_payload_with_stream(req, false)
    }

    #[must_use]
    pub fn build_wire_payload_with_stream<'a>(
        &'a self,
        req: &'a CompletionRequest,
        stream: bool,
    ) -> Value {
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
            stream,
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

        let wire_msg = parsed.message.unwrap_or(OllamaWireMessage {
            role: "assistant".to_string(),
            content: String::new(),
            thinking: None,
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_name: None,
        });

        if wire_msg.tool_calls.is_empty() && wire_msg.content.trim().is_empty() {
            if let Some(thinking) = wire_msg.thinking.as_deref() {
                if let Some(reason) = detect_thinking_loop(thinking, self.max_thinking_chars) {
                    anyhow::bail!(
                        "local model aborted by thinking guard ({reason}); lower /think or clarify the task"
                    );
                }
            }
        }

        let mut tool_calls = convert_wire_tool_calls(wire_msg.tool_calls);

        // Fallback parser if an open-weights model emits a fenced JSON tool_call block in text.
        if tool_calls.is_empty() && !req.tools.is_empty() {
            if let Some(fallback_call) = try_parse_inline_tool_call(&wire_msg.content, &req.tools) {
                tool_calls.push(fallback_call);
            }
        }

        Ok(CompletionResponse {
            content: wire_msg.content,
            thinking: wire_msg.thinking,
            tool_calls,
            usage: TokenUsage {
                input_tokens: parsed.prompt_eval_count,
                output_tokens: parsed.eval_count,
            },
            model: parsed.model,
            provider: "ollama-local".to_string(),
        })
    }

    async fn complete_streaming(
        &self,
        req: CompletionRequest,
        sink: &dyn EventSink,
    ) -> Result<CompletionResponse> {
        let url = format!("{}/api/chat", self.base_url);
        let body = self.build_wire_payload_with_stream(&req, true);
        let started = Instant::now();
        let deadline = self.max_step_duration;

        let mut raw_resp =
            tokio::time::timeout(deadline, self.client.post(&url).json(&body).send())
                .await
                .with_context(|| {
                    format!(
                        "Ollama stream exceeded step guard timeout ({}s)",
                        deadline.as_secs()
                    )
                })?
                .with_context(|| format!("failed calling Ollama /api/chat at {url}"))?;

        if !raw_resp.status().is_success() {
            let status = raw_resp.status();
            let err_text = raw_resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama returned {status}: {err_text}");
        }

        let mut assembler = NdjsonStreamAssembler::with_thinking_limit(
            &self.model,
            !req.tools.is_empty(),
            self.max_thinking_chars,
        );
        // Idle timeout, not a total deadline: a 98k-context prefill on a
        // contended GPU can take most of `deadline` before the first chunk,
        // and a healthy stream may legitimately run longer than `deadline`
        // in total. Abort only when no chunk arrives for `deadline`; the
        // `num_predict` cap still bounds total generation. (`started` is kept
        // for the initial `send` timeout above.)
        let _ = started;
        let mut last_activity = Instant::now();
        loop {
            let remaining = deadline.saturating_sub(last_activity.elapsed());
            if remaining.is_zero() {
                anyhow::bail!(
                    "Ollama stream idle for step guard timeout ({}s) — local model may be stuck reasoning",
                    deadline.as_secs()
                );
            }
            let next_chunk = tokio::time::timeout(remaining, raw_resp.chunk())
                .await
                .with_context(|| {
                    format!(
                        "Ollama stream idle for step guard timeout ({}s)",
                        deadline.as_secs()
                    )
                })?
                .context("failed reading Ollama NDJSON stream chunk")?;
            let Some(chunk) = next_chunk else {
                break;
            };
            last_activity = Instant::now();
            assembler.push_bytes(&chunk, sink)?;
        }

        Ok(assembler.finish(&req.tools, sink)?)
    }
}

fn convert_wire_tool_calls(wire_calls: Vec<OllamaWireToolCall>) -> Vec<ToolCall> {
    wire_calls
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
        .collect()
}

struct NdjsonStreamAssembler {
    buf: Vec<u8>,
    model: String,
    has_declared_tools: bool,
    max_thinking_chars: usize,
    last_loop_check_len: usize,
    full_content: String,
    full_thinking: String,
    pending_content: String,
    content_unlocked: bool,
    tool_calls: Vec<ToolCall>,
    prompt_eval_count: u64,
    eval_count: u64,
}

impl NdjsonStreamAssembler {
    #[cfg(test)]
    fn new(default_model: &str, has_declared_tools: bool) -> Self {
        Self::with_thinking_limit(
            default_model,
            has_declared_tools,
            DEFAULT_MAX_THINKING_CHARS,
        )
    }

    fn with_thinking_limit(
        default_model: &str,
        has_declared_tools: bool,
        max_thinking_chars: usize,
    ) -> Self {
        Self {
            buf: Vec::new(),
            model: default_model.to_string(),
            has_declared_tools,
            max_thinking_chars,
            last_loop_check_len: 0,
            full_content: String::new(),
            full_thinking: String::new(),
            pending_content: String::new(),
            content_unlocked: !has_declared_tools,
            tool_calls: Vec::new(),
            prompt_eval_count: 0,
            eval_count: 0,
        }
    }

    fn push_bytes(&mut self, bytes: &[u8], sink: &dyn EventSink) -> Result<()> {
        self.buf.extend_from_slice(bytes);
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            self.process_line(line.trim(), sink)?;
        }
        Ok(())
    }

    fn process_line(&mut self, trimmed_line: &str, sink: &dyn EventSink) -> Result<()> {
        if trimmed_line.is_empty() {
            return Ok(());
        }
        let frame: OllamaChatResponse = serde_json::from_str(trimmed_line)
            .with_context(|| "failed decoding Ollama NDJSON stream frame")?;

        if !frame.model.is_empty() {
            self.model = frame.model;
        }
        if frame.prompt_eval_count > 0 {
            self.prompt_eval_count = frame.prompt_eval_count;
        }
        if frame.eval_count > 0 {
            self.eval_count = frame.eval_count;
        }

        if let Some(msg) = frame.message {
            if let Some(t_delta) = msg.thinking {
                if !t_delta.is_empty() {
                    self.full_thinking.push_str(&t_delta);
                    sink.on_event(TurnEvent::ThinkingDelta(t_delta));
                    if self.tool_calls.is_empty()
                        && self.full_content.trim().is_empty()
                        && self
                            .full_thinking
                            .len()
                            .saturating_sub(self.last_loop_check_len)
                            >= 256
                    {
                        self.last_loop_check_len = self.full_thinking.len();
                        if let Some(reason) =
                            detect_thinking_loop(&self.full_thinking, self.max_thinking_chars)
                        {
                            anyhow::bail!(
                                "local model aborted mid-stream by thinking guard ({reason})"
                            );
                        }
                    }
                }
            }
            if !msg.tool_calls.is_empty() {
                self.tool_calls
                    .extend(convert_wire_tool_calls(msg.tool_calls));
            }
            if !msg.content.is_empty() {
                self.full_content.push_str(&msg.content);
                if self.content_unlocked {
                    sink.on_event(TurnEvent::ContentDelta(msg.content));
                } else {
                    self.pending_content.push_str(&msg.content);
                    let lead = self.pending_content.trim_start();
                    if !lead.is_empty() && !looks_like_potential_json_tool_call(lead) {
                        self.content_unlocked = true;
                        let flushed = std::mem::take(&mut self.pending_content);
                        sink.on_event(TurnEvent::ContentDelta(flushed));
                    }
                }
            }
        }
        Ok(())
    }

    fn finish(
        mut self,
        declared_tools: &[ToolDefinition],
        sink: &dyn EventSink,
    ) -> Result<CompletionResponse> {
        if !self.buf.is_empty() {
            let tail = String::from_utf8_lossy(&self.buf).to_string();
            self.buf.clear();
            self.process_line(tail.trim(), sink)?;
        }

        if self.tool_calls.is_empty() && self.has_declared_tools {
            if let Some(fallback_call) =
                try_parse_inline_tool_call(&self.full_content, declared_tools)
            {
                self.tool_calls.push(fallback_call);
                self.pending_content.clear();
            }
        }

        if !self.pending_content.is_empty() && self.tool_calls.is_empty() {
            sink.on_event(TurnEvent::ContentDelta(std::mem::take(
                &mut self.pending_content,
            )));
        }

        Ok(CompletionResponse {
            content: self.full_content,
            thinking: (!self.full_thinking.is_empty()).then_some(self.full_thinking),
            tool_calls: self.tool_calls,
            usage: TokenUsage {
                input_tokens: self.prompt_eval_count,
                output_tokens: self.eval_count,
            },
            model: self.model,
            provider: "ollama-local".to_string(),
        })
    }
}

fn looks_like_potential_json_tool_call(lead: &str) -> bool {
    lead.starts_with('{') || "```json".starts_with(lead) || lead.starts_with("```json")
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
        ThinkLevel::None | ThinkLevel::Minimal => 2_048,
        ThinkLevel::Low => 4_096,
        ThinkLevel::Medium => 8_192,
        ThinkLevel::High => 16_384,
        ThinkLevel::XHigh | ThinkLevel::Max => 32_768,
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
        assert_eq!(payload["options"]["num_predict"], 32_768);
        assert_eq!(payload["model"], "inkling-2-mini-64k:latest");
        assert_eq!(payload["stream"], false);

        let stream_payload = provider.build_wire_payload_with_stream(&req, true);
        assert_eq!(stream_payload["stream"], true);
    }

    #[test]
    fn assembles_split_ndjson_thinking_and_content_chunks() {
        use std::sync::Mutex;

        struct RecordingSink(Mutex<Vec<TurnEvent>>);
        impl EventSink for RecordingSink {
            fn on_event(&self, ev: TurnEvent) {
                self.0.lock().unwrap().push(ev);
            }
        }

        let ndjson = concat!(
            "{\"model\":\"inkling-2-mini-64k:latest\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"thinking\":\"Checking \"}}\n",
            "{\"model\":\"inkling-2-mini-64k:latest\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"thinking\":\"OxRuntime…\"}}\n",
            "{\"model\":\"inkling-2-mini-64k:latest\",\"message\":{\"role\":\"assistant\",\"content\":\"Here is \"}}\n",
            "{\"model\":\"inkling-2-mini-64k:latest\",\"message\":{\"role\":\"assistant\",\"content\":\"the fix.\"},\"prompt_eval_count\":120,\"eval_count\":42}\n"
        );

        let sink = RecordingSink(Mutex::new(Vec::new()));
        let mut assembler = NdjsonStreamAssembler::new("inkling-2-mini-64k:latest", true);

        // Feed across arbitrary 19-byte boundaries (splitting UTF-8 `…` and JSON frames)
        for chunk in ndjson.as_bytes().chunks(19) {
            assembler.push_bytes(chunk, &sink).unwrap();
        }
        let resp = assembler.finish(&[], &sink).unwrap();

        assert_eq!(resp.thinking.as_deref(), Some("Checking OxRuntime…"));
        assert_eq!(resp.content, "Here is the fix.");
        assert_eq!(resp.usage.input_tokens, 120);
        assert_eq!(resp.usage.output_tokens, 42);

        let events = sink.0.lock().unwrap();
        assert_eq!(events.len(), 4);
        assert!(matches!(&events[0], TurnEvent::ThinkingDelta(s) if s == "Checking "));
        assert!(matches!(&events[1], TurnEvent::ThinkingDelta(s) if s == "OxRuntime…"));
        assert!(matches!(&events[2], TurnEvent::ContentDelta(s) if s == "Here is "));
        assert!(matches!(&events[3], TurnEvent::ContentDelta(s) if s == "the fix."));
    }

    #[test]
    fn holds_back_inline_json_tool_call_from_content_stream() {
        use std::sync::Mutex;

        struct RecordingSink(Mutex<Vec<TurnEvent>>);
        impl EventSink for RecordingSink {
            fn on_event(&self, ev: TurnEvent) {
                self.0.lock().unwrap().push(ev);
            }
        }

        let declared = vec![ToolDefinition {
            name: "read_file".to_string(),
            description: "Read file".to_string(),
            parameters: json!({"type": "object"}),
        }];

        let ndjson = "{\"model\":\"inkling-2-mini-64k:latest\",\"message\":{\"role\":\"assistant\",\"content\":\"{\\\"name\\\":\\\"read_file\\\",\\\"arguments\\\":{\\\"path\\\":\\\"Cargo.toml\\\"}}\"}}\n";
        let sink = RecordingSink(Mutex::new(Vec::new()));
        let mut assembler = NdjsonStreamAssembler::new("inkling-2-mini-64k:latest", true);
        assembler.push_bytes(ndjson.as_bytes(), &sink).unwrap();
        let resp = assembler.finish(&declared, &sink).unwrap();

        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].name, "read_file");
        assert!(sink.0.lock().unwrap().is_empty());
    }

    #[test]
    fn scales_num_predict_by_think_level() {
        assert_eq!(num_predict_for_think(ThinkLevel::Low), 4_096);
        assert_eq!(num_predict_for_think(ThinkLevel::Medium), 8_192);
        assert_eq!(num_predict_for_think(ThinkLevel::High), 16_384);
        assert_eq!(num_predict_for_think(ThinkLevel::XHigh), 32_768);
        // Thinking and tool-call content share this budget: a cap below the
        // thinking-guard ceiling would truncate steps before any tool call.
        assert!(num_predict_for_think(ThinkLevel::High) > 16_000 / 4);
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

    #[test]
    fn streaming_assembler_aborts_mid_stream_on_thinking_ceiling() {
        use devcode_core::NoopEventSink;

        let mut assembler =
            NdjsonStreamAssembler::with_thinking_limit("inkling-2-mini-64k:latest", true, 300);
        let chunk = format!(
            "{{\"model\":\"inkling-2-mini-64k:latest\",\"message\":{{\"role\":\"assistant\",\"content\":\"\",\"thinking\":\"{}\"}}}}\n",
            "x".repeat(350)
        );
        let err = assembler
            .push_bytes(chunk.as_bytes(), &NoopEventSink)
            .unwrap_err();
        assert!(format!("{err:#}").contains("thinking guard"));
    }
}
