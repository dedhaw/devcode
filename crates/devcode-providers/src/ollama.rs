use std::time::Duration;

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
/// Ollama sends response headers with the first token, so model load and
/// prompt prefill are spent waiting for headers. They get this multiple of the
/// step timeout before the request is given up on.
const FIRST_BYTE_TIMEOUT_FACTOR: u32 = 3;
/// Extra `num_predict` when tools are declared: tool-call arguments (whole
/// file bodies) need room that thinking must not be able to use up.
const TOOL_CALL_OUTPUT_RESERVE: usize = 4_096;
const PULL_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
/// Lines in the prompt-cache probe prompt (about 17 tokens each). Some runners reuse
/// a short prompt but not a long one, so the probe has to be the size of a real
/// agent prompt (about 4k tokens).
const CACHE_PROBE_LINES: usize = 250;
/// A first prompt read faster than this says nothing about caching.
const CACHE_PROBE_MIN_FIRST: Duration = Duration::from_millis(150);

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
    first_byte_timeout: Option<Duration>,
    /// Set once Ollama rejects a granular think level for this model: only
    /// `low | medium | high | max | true | false` are sent afterwards.
    basic_think_only: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

#[derive(Debug, Serialize)]
struct OllamaChatRequest<'a> {
    model: &'a str,
    messages: Vec<OllamaWireMessage>,
    stream: bool,
    think: Value,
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
    #[serde(default)]
    model: String,
    #[serde(default)]
    message: Option<OllamaWireMessage>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    done_reason: Option<String>,
    #[serde(default)]
    prompt_eval_count: u64,
    #[serde(default)]
    eval_count: u64,
    /// Durations are nanoseconds, sent in the final (`done`) frame only.
    #[serde(default)]
    eval_duration: u64,
    #[serde(default)]
    prompt_eval_duration: u64,
    #[serde(default)]
    load_duration: u64,
}

fn nanos_to_ms(nanos: u64) -> u64 {
    nanos.saturating_add(500_000) / 1_000_000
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
            first_byte_timeout: None,
            basic_think_only: std::sync::Arc::default(),
        }
    }

    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Pulls `model` via streaming `POST /api/pull`, printing progress.
    /// Returns once Ollama reports `status: success`.
    pub async fn pull_model(&self, model: &str) -> Result<()> {
        let url = format!("{}/api/pull", self.base_url);
        let mut resp = self
            .client
            .post(&url)
            .json(&serde_json::json!({ "model": model, "stream": true }))
            .send()
            .await
            .with_context(|| {
                format!("failed to reach Ollama at {url} (is `ollama serve` running?)")
            })?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama pull failed ({status}): {err_text}");
        }

        let mut progress = PullProgress::default();
        let mut buf: Vec<u8> = Vec::new();
        loop {
            let chunk = tokio::time::timeout(PULL_IDLE_TIMEOUT, resp.chunk())
                .await
                .with_context(|| {
                    format!(
                        "Ollama pull stalled: no progress for {}s",
                        PULL_IDLE_TIMEOUT.as_secs()
                    )
                })?
                .context("Ollama pull error")?;
            let Some(chunk) = chunk else {
                break;
            };
            buf.extend_from_slice(&chunk);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
                if let Some(update) = progress.on_line(&String::from_utf8_lossy(&line_bytes))? {
                    eprintln!("  {update}");
                }
            }
        }
        if let Some(update) = progress.on_line(&String::from_utf8_lossy(&buf))? {
            eprintln!("  {update}");
        }
        if !progress.succeeded {
            anyhow::bail!("Ollama pull of {model} ended before reporting success");
        }
        eprintln!("  pulled {model}");
        Ok(())
    }

    /// True if `GET /api/tags` answers — i.e. `ollama serve` is up.
    pub async fn is_reachable(&self) -> bool {
        self.list_local_models().await.is_ok()
    }

    /// Spawns a detached `ollama serve` (null stdio) and polls until reachable.
    /// Returns `true` if the server is up afterwards, `false` if the `ollama`
    /// binary is missing or the server did not come up in 10s.
    pub async fn ensure_server_running(&self) -> bool {
        !matches!(
            self.ensure_server_with_parallel(0).await,
            ParallelSlots::Unreachable
        )
    }

    /// Makes sure a local Ollama server is up that serves `want` requests per model at
    /// once (`OLLAMA_NUM_PARALLEL`); `0` only starts the server when it is down.
    ///
    /// - Not running: starts `ollama serve` with the variable set.
    /// - Running with the variable set to anything: left alone (the user's choice wins).
    /// - Running without it (the macOS app, a system service): that server is not
    ///   touched. devcode starts, or reuses, its own `ollama serve` on the next port with
    ///   the same model store, and the caller talks to that one.
    pub async fn ensure_server_with_parallel(&self, want: usize) -> ParallelSlots {
        let ollama_host = std::env::var("OLLAMA_HOST").ok();
        let manageable = local_serve_can_answer(&self.base_url, ollama_host.as_deref());
        if !self.is_reachable().await {
            if !manageable || !ollama_binary_exists() {
                return ParallelSlots::Unreachable;
            }
            let inherited = env_parallel();
            let slots = (want > 0 && inherited.is_none()).then_some(want);
            spawn_serve(None, slots, None);
            if !self.wait_reachable(Duration::from_secs(10)).await {
                return ParallelSlots::Unreachable;
            }
            return ParallelSlots::Started(inherited.unwrap_or(want));
        }
        if want == 0 || !manageable {
            return ParallelSlots::Unmanaged;
        }
        let Some(port) = url::Url::parse(&self.base_url)
            .ok()
            .and_then(|u| u.port_or_known_default())
        else {
            return ParallelSlots::Unmanaged;
        };
        let main = find_serve_process(port);
        if let Some(current) = main.as_ref().and_then(|m| m.num_parallel) {
            return ParallelSlots::Already(current);
        }

        let Some(side_port) = port.checked_add(1) else {
            return ParallelSlots::Unmanaged;
        };
        let side_host = format!("127.0.0.1:{side_port}");
        let side_url = format!("http://{side_host}");
        let side = OllamaProvider::new(&side_url, &self.model, self.num_ctx);
        let needs_restart = |why: &str| {
            ParallelSlots::NeedsRestart {
            want,
            how: format!(
                "{why}; restart Ollama with `{NUM_PARALLEL_VAR}={want}` (macOS app: `launchctl setenv {NUM_PARALLEL_VAR} {want}`, then quit and reopen it)"
            ),
        }
        };
        if side.is_reachable().await {
            return match find_serve_process(side_port).and_then(|p| p.num_parallel) {
                Some(slots) => ParallelSlots::Side {
                    base_url: side_url,
                    slots,
                    started: false,
                },
                None => needs_restart(&format!(
                    "port {side_port} is taken by another server, so devcode could not start its own"
                )),
            };
        }
        if !ollama_binary_exists() {
            return needs_restart(
                "the `ollama` command is not on PATH, so devcode could not start its own server",
            );
        }
        let models_dir = main.and_then(|m| m.models_dir);
        spawn_serve(Some(&side_host), Some(want), models_dir.as_deref());
        if side.wait_reachable(Duration::from_secs(10)).await {
            ParallelSlots::Side {
                base_url: side_url,
                slots: want,
                started: true,
            }
        } else {
            needs_restart(&format!(
                "devcode's own server did not come up on port {side_port}"
            ))
        }
    }

    /// `OLLAMA_NUM_PARALLEL` of the running local server, when it belongs to this user
    /// and has the variable set. Read-only.
    #[must_use]
    pub fn server_num_parallel(&self) -> Option<usize> {
        let port = url::Url::parse(&self.base_url)
            .ok()?
            .port_or_known_default()?;
        find_serve_process(port)?.num_parallel
    }

    async fn wait_reachable(&self, limit: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + limit;
        loop {
            if self.is_reachable().await {
                return true;
            }
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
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

    /// Overrides how long a request may wait for Ollama to start responding
    /// (model load + prompt prefill). Defaults to 3x the step timeout.
    #[must_use]
    pub fn with_first_byte_timeout(mut self, timeout: Duration) -> Self {
        if !timeout.is_zero() {
            self.first_byte_timeout = Some(timeout);
        }
        self
    }

    fn first_byte_timeout(&self) -> Duration {
        self.first_byte_timeout
            .unwrap_or(self.max_step_duration * FIRST_BYTE_TIMEOUT_FACTOR)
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

    /// Capabilities Ollama reports for `model` (`tools`, `thinking`, `vision`, ...).
    /// Empty when the model is unknown or the server does not report them.
    pub async fn model_capabilities(&self, model: &str) -> Vec<String> {
        let url = format!("{}/api/show", self.base_url);
        let Ok(resp) = self
            .client
            .post(&url)
            .timeout(Duration::from_secs(6))
            .json(&json!({ "model": model }))
            .send()
            .await
        else {
            return Vec::new();
        };
        let body: Value = resp.json().await.unwrap_or(Value::Null);
        body.get("capabilities")
            .and_then(Value::as_array)
            .map(|caps| {
                caps.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Models currently loaded in memory with their resident size in bytes (`ollama ps`).
    pub async fn loaded_models(&self) -> Vec<(String, u64)> {
        let url = format!("{}/api/ps", self.base_url);
        let Ok(resp) = self
            .client
            .get(&url)
            .timeout(Duration::from_secs(4))
            .send()
            .await
        else {
            return Vec::new();
        };
        let body: Value = resp.json().await.unwrap_or(Value::Null);
        body.get("models")
            .and_then(Value::as_array)
            .map(|models| {
                models
                    .iter()
                    .filter_map(|m| {
                        Some((
                            m.get("name")?.as_str()?.to_string(),
                            m.get("size").and_then(Value::as_u64).unwrap_or(0),
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    pub async fn list_local_models(&self) -> Result<Vec<String>> {
        Ok(self
            .list_installed_models()
            .await?
            .into_iter()
            .map(|m| m.name)
            .collect())
    }

    /// Measures whether Ollama's runner for `model` reuses its prompt cache the way an
    /// agent loop needs: `Some(true)` when the follow-up request is read much faster
    /// than the first, `Some(false)` when it is re-read in full, `None` when a call
    /// fails or the timings do not settle it.
    ///
    /// The follow-up is what a tool loop sends: the same conversation, then an
    /// assistant turn that is NOT the text the model just generated (devcode drops
    /// thinking and re-serialises tool calls), then a new user turn. A runner that
    /// can only continue from exactly what it generated re-reads everything here,
    /// even though it would pass a "send the same prompt twice" test.
    ///
    /// Two requests with this provider's `num_ctx`, so the model is loaded if it was
    /// not. The prompt starts with a fresh id, so an earlier probe cannot answer it.
    pub async fn prompt_cache_probe(&self, model: &str) -> Option<bool> {
        let mut messages = cache_probe_messages(&Uuid::new_v4().to_string());
        let first = self.cache_probe_call(model, &messages, 16).await?;
        messages.push(json!({
            "role": "assistant",
            "content": "Understood, continuing with the next request.",
        }));
        messages.push(json!({ "role": "user", "content": "Reply with the single word OK." }));
        let follow_up = self.cache_probe_call(model, &messages, 1).await?;
        judge_prompt_cache(first, follow_up)
    }

    /// Prompt read time of one non-streaming probe request; `None` on any failure.
    async fn cache_probe_call(
        &self,
        model: &str,
        messages: &[Value],
        num_predict: usize,
    ) -> Option<Duration> {
        let url = format!("{}/api/chat", self.base_url);
        let body = json!({
            "model": model,
            "messages": messages,
            "stream": false,
            "think": false,
            "keep_alive": "30m",
            "options": { "num_ctx": self.num_ctx, "num_predict": num_predict, "temperature": 0 },
        });
        let resp = self
            .client
            .post(&url)
            .timeout(self.first_byte_timeout())
            .json(&body)
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let parsed: OllamaChatResponse = resp.json().await.ok()?;
        if parsed.error.is_some() {
            return None;
        }
        Some(Duration::from_nanos(parsed.prompt_eval_duration))
    }

    /// Most Ollama models accept only `low | medium | high | max | true | false`
    /// for `think`; the granular levels are downgraded once a model rejects them.
    fn wire_think(&self, think: ThinkLevel) -> Value {
        if !self
            .basic_think_only
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return json!(think.as_ollama_str());
        }
        match think {
            ThinkLevel::None => json!(false),
            ThinkLevel::Minimal => json!("low"),
            ThinkLevel::XHigh => json!("high"),
            other => json!(other.as_ollama_str()),
        }
    }

    /// True when `err_text` is Ollama rejecting the think level and re-sending
    /// would use a different one. Decided from what this request sent, so
    /// concurrent requests rejected together all retry (once each).
    fn should_retry_with_basic_think(
        &self,
        err_text: &str,
        sent_body: &Value,
        think: ThinkLevel,
    ) -> bool {
        if !err_text.contains("invalid think value") {
            return false;
        }
        self.basic_think_only
            .store(true, std::sync::atomic::Ordering::Relaxed);
        sent_body.get("think") != Some(&self.wire_think(think))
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
            "num_predict": num_predict_for_request(req.think, !req.tools.is_empty()),
        });
        if let Some(temp) = req.temperature {
            opts["temperature"] = json!(temp);
        }

        let payload = OllamaChatRequest {
            model: &self.model,
            messages: wire_messages,
            stream,
            think: self.wire_think(req.think),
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
            if self.should_retry_with_basic_think(&err_text, &body, req.think) {
                return self.complete(req).await;
            }
            if is_truncated_tool_call_error(&err_text) {
                anyhow::bail!(tool_call_truncation_error());
            }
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
        if let Some(msg) = parsed.error.as_deref() {
            if is_truncated_tool_call_error(msg) {
                anyhow::bail!(tool_call_truncation_error());
            }
            anyhow::bail!("Ollama error: {msg}");
        }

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

        if tool_calls.is_empty()
            && is_truncated_before_output(
                parsed.done_reason.as_deref(),
                &wire_msg.content,
                !req.tools.is_empty()
                    && looks_like_potential_json_tool_call(wire_msg.content.trim_start()),
            )
        {
            anyhow::bail!(truncation_error(parsed.eval_count));
        }

        Ok(CompletionResponse {
            content: wire_msg.content,
            thinking: wire_msg.thinking,
            tool_calls,
            usage: TokenUsage {
                input_tokens: parsed.prompt_eval_count,
                output_tokens: parsed.eval_count,
                generation_ms: nanos_to_ms(parsed.eval_duration),
                prompt_ms: nanos_to_ms(parsed.prompt_eval_duration),
                load_ms: nanos_to_ms(parsed.load_duration),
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
        let first_byte = self.first_byte_timeout();
        let idle = self.max_step_duration;

        // Deliberately not worded as a guard timeout: the model has not
        // generated anything yet, so lowering think or compacting (which
        // forces another full prefill) would only make this worse.
        let mut raw_resp =
            tokio::time::timeout(first_byte, self.client.post(&url).json(&body).send())
                .await
                .with_context(|| {
                    format!(
                        "Ollama did not start responding within {}s (model load / prompt prefill) — check `ollama ps` for a competing model or a stalled runner, then retry",
                        first_byte.as_secs()
                    )
                })?
                .with_context(|| format!("failed calling Ollama /api/chat at {url}"))?;

        if !raw_resp.status().is_success() {
            let status = raw_resp.status();
            let err_text = raw_resp.text().await.unwrap_or_default();
            if self.should_retry_with_basic_think(&err_text, &body, req.think) {
                return self.complete_streaming(req, sink).await;
            }
            if is_truncated_tool_call_error(&err_text) {
                anyhow::bail!(tool_call_truncation_error());
            }
            anyhow::bail!("Ollama returned {status}: {err_text}");
        }

        let mut assembler = NdjsonStreamAssembler::with_thinking_limit(
            &self.model,
            !req.tools.is_empty(),
            self.max_thinking_chars,
        );
        // Idle timeout, not a total deadline: a healthy stream may run longer
        // than the step timeout in total (`num_predict` bounds it). The
        // allowance stays generous because Ollama buffers a tool call until
        // it is complete, so a large edit is silent while it is generated.
        loop {
            let next_chunk = tokio::time::timeout(idle, raw_resp.chunk())
                .await
                .with_context(|| {
                    format!(
                        "Ollama stream idle for step guard timeout ({}s) — local model may be stuck reasoning",
                        idle.as_secs()
                    )
                })?
                .context("failed reading Ollama NDJSON stream chunk")?;
            let Some(chunk) = next_chunk else {
                break;
            };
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
    eval_duration: u64,
    prompt_eval_duration: u64,
    load_duration: u64,
    done_reason: Option<String>,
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
            eval_duration: 0,
            prompt_eval_duration: 0,
            load_duration: 0,
            done_reason: None,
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

        // Ollama reports a mid-stream failure (runner crash, out of memory)
        // as a bare `{"error": "..."}` line.
        if let Some(msg) = frame.error.as_deref() {
            if is_truncated_tool_call_error(msg) {
                anyhow::bail!(tool_call_truncation_error());
            }
            anyhow::bail!("Ollama error: {msg}");
        }
        if frame.done_reason.is_some() {
            self.done_reason = frame.done_reason;
        }
        if !frame.model.is_empty() {
            self.model = frame.model;
        }
        if frame.prompt_eval_count > 0 {
            self.prompt_eval_count = frame.prompt_eval_count;
        }
        if frame.eval_count > 0 {
            self.eval_count = frame.eval_count;
        }
        if frame.eval_duration > 0 {
            self.eval_duration = frame.eval_duration;
        }
        if frame.prompt_eval_duration > 0 {
            self.prompt_eval_duration = frame.prompt_eval_duration;
        }
        if frame.load_duration > 0 {
            self.load_duration = frame.load_duration;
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

        if self.tool_calls.is_empty()
            && is_truncated_before_output(
                self.done_reason.as_deref(),
                &self.full_content,
                self.has_declared_tools && !self.content_unlocked,
            )
        {
            anyhow::bail!(truncation_error(self.eval_count));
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
                generation_ms: nanos_to_ms(self.eval_duration),
                prompt_ms: nanos_to_ms(self.prompt_eval_duration),
                load_ms: nanos_to_ms(self.load_duration),
            },
            model: self.model,
            provider: "ollama-local".to_string(),
        })
    }
}

/// The prompt of the prompt-cache probe: a long system text that opens with `id`
/// (so no earlier probe's cache matches it) and a user turn that makes the model
/// generate a few tokens.
fn cache_probe_messages(id: &str) -> Vec<Value> {
    const ADJECTIVES: [&str; 5] = ["amber", "copper", "silver", "cobalt", "ivory"];
    const PARTS: [&str; 7] = [
        "valve", "pump", "sensor", "relay", "filter", "gauge", "switch",
    ];
    const PLACES: [&str; 4] = ["north", "south", "east", "west"];
    let mut text =
        format!("Reference notes {id} for a water plant. Read them, then answer the user.\n");
    for i in 0..CACHE_PROBE_LINES {
        text.push_str(&format!(
            "Note {}: the {} {} feeds the {} tank before the {} {} opens.\n",
            i + 1,
            ADJECTIVES[i % ADJECTIVES.len()],
            PARTS[i % PARTS.len()],
            PLACES[i % PLACES.len()],
            ADJECTIVES[(i + 2) % ADJECTIVES.len()],
            PARTS[(i + 3) % PARTS.len()],
        ));
    }
    vec![
        json!({ "role": "system", "content": text }),
        json!({ "role": "user", "content": "Count from one to twenty in words." }),
    ]
}

/// Verdict of the prompt-cache probe from the two prompt read times. `None` when
/// the first read is too fast to compare against, or when the follow-up falls
/// between "clearly cached" and "clearly re-read".
fn judge_prompt_cache(first: Duration, follow_up: Duration) -> Option<bool> {
    if first < CACHE_PROBE_MIN_FIRST {
        return None;
    }
    if follow_up < first / 4 {
        Some(true)
    } else if follow_up >= first / 2 {
        Some(false)
    } else {
        None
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

fn num_predict_for_request(think: ThinkLevel, has_tools: bool) -> usize {
    let reserve = if has_tools {
        TOOL_CALL_OUTPUT_RESERVE
    } else {
        0
    };
    num_predict_for_think(think) + reserve
}

/// True when generation stopped at `num_predict` (`done_reason: "length"`)
/// with nothing usable: either the whole budget went to thinking, or the cut
/// landed inside a tool call (`partial_tool_call`: tools were declared and
/// the content so far is an unfinished inline JSON call). A truncated prose
/// answer is still returned as-is.
fn is_truncated_before_output(
    done_reason: Option<&str>,
    content: &str,
    partial_tool_call: bool,
) -> bool {
    done_reason == Some("length") && (content.trim().is_empty() || partial_tool_call)
}

/// Worded as a thinking-guard failure on purpose: callers that retry on the
/// guard re-issue the step with less thinking, which frees the budget.
fn truncation_error(eval_count: u64) -> String {
    format!(
        "local model hit the thinking guard: output truncated at num_predict after {eval_count} tokens before a tool call or answer was produced; lower /think or ask for smaller edits"
    )
}

/// Ollama reports a native tool call cut off by `num_predict` as an error
/// (a stream frame, or HTTP 500 when not streaming) instead of
/// `done_reason: "length"`.
fn is_truncated_tool_call_error(err_text: &str) -> bool {
    err_text.contains("invalid tool call arguments")
        && err_text.contains("unexpected end of JSON input")
}

/// Guard-worded like `truncation_error` so callers correct the model instead
/// of re-sending the identical request.
fn tool_call_truncation_error() -> String {
    "local model hit the thinking guard: output truncated at num_predict inside a tool call's arguments; lower /think or split the edit into smaller tool calls".to_string()
}

/// True when a locally spawned `ollama serve` (which binds `OLLAMA_HOST`, or
/// port 11434 by default) would answer on `base_url`.
fn local_serve_can_answer(base_url: &str, ollama_host: Option<&str>) -> bool {
    let Ok(url) = url::Url::parse(base_url) else {
        return false;
    };
    let is_local = match url.host() {
        Some(url::Host::Domain(name)) => name.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback() || ip.is_unspecified(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback() || ip.is_unspecified(),
        None => false,
    };
    let serve_port = ollama_host
        .and_then(|host| host.trim().trim_end_matches('/').rsplit_once(':'))
        .and_then(|(_, port)| port.parse::<u16>().ok())
        .unwrap_or(11434);
    is_local && url.port_or_known_default() == Some(serve_port)
}

const NUM_PARALLEL_VAR: &str = "OLLAMA_NUM_PARALLEL";

/// Outcome of [`OllamaProvider::ensure_server_with_parallel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParallelSlots {
    /// The server was already running with this many slots configured.
    Already(usize),
    /// devcode started `ollama serve` with this many slots.
    Started(usize),
    /// The configured server runs without the setting; use devcode's own server at
    /// `base_url` instead. `started` is false when an earlier session's was reused.
    Side {
        base_url: String,
        slots: usize,
        started: bool,
    },
    /// The server runs without the setting and devcode could not provide its own.
    NeedsRestart {
        want: usize,
        how: String,
    },
    /// Remote server, disabled (`0`), or a server whose settings cannot be read.
    Unmanaged,
    Unreachable,
}

fn env_parallel() -> Option<usize> {
    std::env::var(NUM_PARALLEL_VAR)
        .ok()
        .and_then(|v| v.trim().parse().ok())
}

fn ollama_binary_exists() -> bool {
    std::process::Command::new("ollama")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok()
}

/// Detached `ollama serve` with null stdio. Only the given variables are added to the
/// inherited environment.
fn spawn_serve(host: Option<&str>, slots: Option<usize>, models_dir: Option<&str>) {
    let mut serve = std::process::Command::new("ollama");
    serve
        .arg("serve")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    if let Some(host) = host {
        serve.env("OLLAMA_HOST", host);
    }
    if let Some(slots) = slots {
        serve.env(NUM_PARALLEL_VAR, slots.to_string());
    }
    if let Some(dir) = models_dir {
        serve.env("OLLAMA_MODELS", dir);
    }
    let _ = serve.spawn();
}

#[derive(Debug, PartialEq, Eq)]
struct ServeProcess {
    num_parallel: Option<usize>,
    /// `OLLAMA_MODELS` of that server, so a second one can share its model store.
    models_dir: Option<String>,
}

/// The `ollama serve` process of this user that listens on `port`, read from `ps`
/// (`e` prints the environment of the caller's own processes). `None` when there is no
/// such process or it belongs to another user (a system service).
fn find_serve_process(port: u16) -> Option<ServeProcess> {
    if !cfg!(unix) {
        return None;
    }
    let user = std::env::var("USER").ok()?;
    let out = std::process::Command::new("ps")
        .args(["eww", "-U", &user, "-o", "command="])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    pick_serve_process(&String::from_utf8_lossy(&out.stdout), port)
}

fn pick_serve_process(ps_output: &str, port: u16) -> Option<ServeProcess> {
    ps_output.lines().find_map(|line| {
        let (_, env) = split_serve_line(line.trim())?;
        let var = |name: &str| {
            env.split_whitespace()
                .find_map(|kv| kv.strip_prefix(name)?.strip_prefix('='))
        };
        let listens_on = var("OLLAMA_HOST")
            .and_then(|host| host.trim_end_matches('/').rsplit_once(':'))
            .and_then(|(_, p)| p.parse::<u16>().ok())
            .unwrap_or(11434);
        (listens_on == port).then(|| ServeProcess {
            num_parallel: var(NUM_PARALLEL_VAR).and_then(|v| v.parse().ok()),
            models_dir: var("OLLAMA_MODELS").map(str::to_string),
        })
    })
}

/// Splits `<path>/ollama serve ENV=...` into the command and its environment.
fn split_serve_line(line: &str) -> Option<(&str, &str)> {
    let marker = "ollama serve";
    let at = line.find(marker)?;
    let (command, rest) = line.split_at(at + marker.len());
    // The program itself, not a mention of it in another command's arguments.
    let dir = &command[..at];
    let is_binary = dir.is_empty() || (dir.ends_with('/') && !dir.contains(' '));
    (is_binary && (rest.is_empty() || rest.starts_with(' '))).then_some((command, rest))
}

const LOOP_WINDOW_CHARS: usize = 160;
const LOOP_MIN_REPEATS: usize = 4;

/// Detects runaway reasoning monologues: either exceeding `max_chars` or repeating
/// the same 160-character passage 4+ times inside the recent thinking window.
/// The passage is long enough that prose which merely re-uses a long path
/// prefix or sentence stem (listing files in one directory) does not match.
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
    if chars.len() < LOOP_WINDOW_CHARS {
        return None;
    }

    for start in (0..=chars.len() - LOOP_WINDOW_CHARS).step_by(32) {
        let needle = &chars[start..start + LOOP_WINDOW_CHARS];
        // Overlapping occurrences count, so a short sentence repeated back to
        // back is caught as soon as it fills a few windows.
        let repeats = chars
            .windows(LOOP_WINDOW_CHARS)
            .filter(|w| *w == needle)
            .take(LOOP_MIN_REPEATS)
            .count();
        if repeats >= LOOP_MIN_REPEATS {
            return Some("repetitive thinking loop detected");
        }
    }

    None
}

/// Tracks `POST /api/pull` NDJSON progress and decides which lines are worth
/// printing (a new stage, or another 5% of the current download).
#[derive(Debug, Default)]
struct PullProgress {
    last_status: String,
    last_percent: u64,
    succeeded: bool,
}

impl PullProgress {
    fn on_line(&mut self, line: &str) -> Result<Option<String>> {
        let Ok(val) = serde_json::from_str::<Value>(line.trim()) else {
            return Ok(None);
        };
        if let Some(err) = val.get("error") {
            anyhow::bail!(
                "Ollama pull failed: {}",
                err.as_str().map_or_else(|| err.to_string(), str::to_string)
            );
        }
        let Some(status) = val.get("status").and_then(Value::as_str) else {
            return Ok(None);
        };
        if status == "success" {
            self.succeeded = true;
        }
        let percent = match (
            val.get("completed").and_then(Value::as_u64),
            val.get("total").and_then(Value::as_u64),
        ) {
            (Some(done), Some(total)) if total > 0 => Some(done.saturating_mul(100) / total),
            _ => None,
        };
        let new_stage = status != self.last_status;
        if new_stage {
            self.last_status = status.to_string();
            self.last_percent = 0;
        }
        match percent {
            Some(pct) if new_stage || pct >= self.last_percent + 5 => {
                self.last_percent = pct;
                Ok(Some(format!("{status} {pct}%")))
            }
            None if new_stage => Ok(Some(status.to_string())),
            _ => Ok(None),
        }
    }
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
        assert_eq!(resp.usage.generation_ms, 0);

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
    fn serve_process_is_matched_by_port_and_reports_its_parallel_setting() {
        let ps = "\
/bin/zsh -c ollama serve --help HOME=/Users/u
/Applications/Ollama.app/Contents/MacOS/Ollama HOME=/Users/u
/Applications/Ollama.app/Contents/Resources/ollama serve HOME=/Users/u OLLAMA_MODELS=/Users/u/.ollama/models
ollama serve OLLAMA_HOST=127.0.0.1:11500 OLLAMA_NUM_PARALLEL=4 HOME=/Users/u
";
        assert_eq!(
            pick_serve_process(ps, 11434),
            Some(ServeProcess {
                num_parallel: None,
                models_dir: Some("/Users/u/.ollama/models".to_string())
            })
        );
        assert_eq!(
            pick_serve_process(ps, 11500),
            Some(ServeProcess {
                num_parallel: Some(4),
                models_dir: None
            })
        );
        assert_eq!(pick_serve_process(ps, 9999), None);
        assert_eq!(pick_serve_process("grep ollama server.log", 11434), None);
    }

    #[test]
    fn downgrades_think_levels_after_a_rejection() {
        let provider = OllamaProvider::new("http://localhost:11434", "ornith-1.5:9b", 8192);
        assert_eq!(provider.wire_think(ThinkLevel::None), json!("none"));
        let rejected = "{\"error\":\"invalid think value: \\\"none\\\"\"}";
        // Two requests sent before the downgrade are rejected together.
        let first = json!({ "think": provider.wire_think(ThinkLevel::None) });
        let second = json!({ "think": provider.wire_think(ThinkLevel::XHigh) });
        assert!(!provider.should_retry_with_basic_think(
            "model not found",
            &first,
            ThinkLevel::None
        ));
        assert!(provider.should_retry_with_basic_think(rejected, &first, ThinkLevel::None));
        assert!(provider.should_retry_with_basic_think(rejected, &second, ThinkLevel::XHigh));
        // A request already sent with the basic level is not retried again.
        let resent = json!({ "think": provider.wire_think(ThinkLevel::None) });
        assert!(!provider.should_retry_with_basic_think(rejected, &resent, ThinkLevel::None));
        assert_eq!(provider.wire_think(ThinkLevel::None), json!(false));
        assert_eq!(provider.wire_think(ThinkLevel::Minimal), json!("low"));
        assert_eq!(provider.wire_think(ThinkLevel::XHigh), json!("high"));
        assert_eq!(provider.wire_think(ThinkLevel::Max), json!("max"));
    }

    #[test]
    fn truncated_native_tool_call_error_is_a_guard_error() {
        let mut asm = NdjsonStreamAssembler::new("m", true);
        let err = asm
            .push_bytes(
                b"{\"error\":\"llama-server returned invalid tool call arguments for \\\"write_file\\\": unexpected end of JSON input\"}\n",
                &devcode_core::NoopEventSink,
            )
            .unwrap_err();
        let text = format!("{err:#}");
        assert!(text.contains("thinking guard"), "{text}");
        assert!(text.contains("truncated at num_predict"), "{text}");
        // The HTTP 500 body carries the same text, JSON-escaped.
        assert!(is_truncated_tool_call_error(
            "{\"error\":\"llama-server returned invalid tool call arguments for \\\"write_file\\\": unexpected end of JSON input\"}"
        ));
        assert!(!is_truncated_tool_call_error(
            "invalid tool call arguments for \"write_file\": invalid character 'x'"
        ));
    }

    #[test]
    fn serve_is_only_spawned_for_a_url_it_would_answer() {
        assert!(local_serve_can_answer("http://localhost:11434", None));
        assert!(local_serve_can_answer("http://127.0.0.1:11434/", None));
        assert!(!local_serve_can_answer("http://127.0.0.1:9", None));
        assert!(!local_serve_can_answer("http://gpu-box.lan:11434", None));
        assert!(!local_serve_can_answer("not a url", None));
        assert!(local_serve_can_answer(
            "http://127.0.0.1:9000",
            Some("0.0.0.0:9000")
        ));
        assert!(!local_serve_can_answer(
            "http://127.0.0.1:11434",
            Some("0.0.0.0:9000")
        ));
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
    fn shared_path_prefixes_are_not_a_thinking_loop() {
        let root = "/Users/dev/Documents/GitHub/devcode/.devcode/worktrees/session-4f2a/crates/devcode-providers/src";
        let thinking = format!(
            "The stall fixes touch several providers. I need to read {root}/ollama.rs for the stream loop, \
             then I need to read {root}/codex_api.rs for the SSE parser, \
             then I need to read {root}/cli_bridge.rs for the subprocess wait, \
             then I need to read {root}/anthropic.rs for the stop reason, \
             then I need to read {root}/gemini.rs for the finish reason, \
             and finally I need to read {root}/auth/callback_server.rs for the login wait."
        );
        assert_eq!(detect_thinking_loop(&thinking, 32_000), None);

        let short_loop = "I should check the file. ".repeat(12);
        assert_eq!(
            detect_thinking_loop(&short_loop, 32_000),
            Some("repetitive thinking loop detected")
        );
    }

    #[test]
    fn reserves_tool_call_room_on_top_of_the_think_budget() {
        let provider = OllamaProvider::new("http://127.0.0.1:11434", "m", 8_192);
        let tool = ToolDefinition {
            name: "write_file".to_string(),
            description: "Write file".to_string(),
            parameters: json!({"type": "object"}),
        };
        let mut req = CompletionRequest {
            messages: vec![Message::user("edit")],
            tools: vec![tool],
            think: ThinkLevel::None,
            temperature: None,
        };
        let with_tools = provider.build_wire_payload(&req);
        assert_eq!(with_tools["options"]["num_predict"], 2_048 + 4_096);
        req.tools.clear();
        let without_tools = provider.build_wire_payload(&req);
        assert_eq!(without_tools["options"]["num_predict"], 2_048);
    }

    #[test]
    fn length_truncation_without_output_is_a_guard_error_not_a_final_answer() {
        use devcode_core::NoopEventSink;

        let declared = vec![ToolDefinition {
            name: "write_file".to_string(),
            description: "Write file".to_string(),
            parameters: json!({"type": "object"}),
        }];

        // Whole budget spent thinking (or inside a buffered native tool call).
        let mut assembler = NdjsonStreamAssembler::new("m", true);
        assembler
            .push_bytes(
                concat!(
                    "{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"thinking\":\"Writing the file\"}}\n",
                    "{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"length\",\"eval_count\":6144}\n",
                )
                .as_bytes(),
                &NoopEventSink,
            )
            .unwrap();
        let err = format!(
            "{:#}",
            assembler.finish(&declared, &NoopEventSink).unwrap_err()
        );
        assert!(err.contains("thinking guard"));
        assert!(err.contains("output truncated at num_predict after 6144 tokens"));

        // Cut inside an inline JSON tool call.
        let mut assembler = NdjsonStreamAssembler::new("m", true);
        assembler
            .push_bytes(
                "{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"{\\\"name\\\":\\\"write_file\\\",\\\"arguments\\\":{\\\"content\\\":\\\"fn main\"},\"done\":true,\"done_reason\":\"length\"}\n"
                    .as_bytes(),
                &NoopEventSink,
            )
            .unwrap();
        assert!(assembler.finish(&declared, &NoopEventSink).is_err());

        // A truncated prose answer is still an answer.
        let mut assembler = NdjsonStreamAssembler::new("m", true);
        assembler
            .push_bytes(
                "{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"The fix is to\"},\"done\":true,\"done_reason\":\"length\"}\n"
                    .as_bytes(),
                &NoopEventSink,
            )
            .unwrap();
        let resp = assembler.finish(&declared, &NoopEventSink).unwrap();
        assert_eq!(resp.content, "The fix is to");

        // A normal stop with a tool call is untouched.
        let mut assembler = NdjsonStreamAssembler::new("m", true);
        assembler
            .push_bytes(
                "{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":{\"name\":\"write_file\",\"arguments\":{\"path\":\"a\"}}}]},\"done\":true,\"done_reason\":\"stop\"}\n"
                    .as_bytes(),
                &NoopEventSink,
            )
            .unwrap();
        assert_eq!(
            assembler
                .finish(&declared, &NoopEventSink)
                .unwrap()
                .tool_calls
                .len(),
            1
        );
    }

    #[test]
    fn mid_stream_error_frame_surfaces_ollamas_own_message() {
        use devcode_core::NoopEventSink;

        let mut assembler = NdjsonStreamAssembler::new("m", true);
        let err = assembler
            .push_bytes(
                b"{\"error\":\"llama runner process has terminated: signal: killed\"}\n",
                &NoopEventSink,
            )
            .unwrap_err();
        let text = format!("{err:#}");
        assert!(text.contains("Ollama error: llama runner process has terminated"));
        assert!(!text.contains("guard"));
    }

    #[test]
    fn pull_progress_reports_stages_and_stops_on_error() {
        let mut progress = PullProgress::default();
        assert_eq!(
            progress
                .on_line("{\"status\":\"pulling manifest\"}")
                .unwrap()
                .as_deref(),
            Some("pulling manifest")
        );
        let layer = |done: u64| {
            format!("{{\"status\":\"pulling abc\",\"total\":1000,\"completed\":{done}}}")
        };
        assert_eq!(
            progress.on_line(&layer(10)).unwrap().as_deref(),
            Some("pulling abc 1%")
        );
        assert_eq!(progress.on_line(&layer(30)).unwrap(), None);
        assert_eq!(
            progress.on_line(&layer(500)).unwrap().as_deref(),
            Some("pulling abc 50%")
        );
        assert!(!progress.succeeded);
        progress.on_line("{\"status\":\"success\"}").unwrap();
        assert!(progress.succeeded);

        let err = progress
            .on_line("{\"error\":\"pull model manifest: file does not exist\"}")
            .unwrap_err();
        assert!(err.to_string().contains("file does not exist"));
    }

    /// Accepts one connection, reads the request, writes `response`, then
    /// holds the socket open without sending anything more.
    async fn serve_then_stall(response: &'static str) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 65_536];
            let _ = stream.read(&mut buf).await;
            let _ = stream.write_all(response.as_bytes()).await;
            let _ = stream.flush().await;
            tokio::time::sleep(Duration::from_secs(60)).await;
        });
        format!("http://{addr}")
    }

    /// Answers each request in turn with the next JSON body, and hands back
    /// the request bodies it received.
    async fn serve_json_replies(
        replies: Vec<String>,
    ) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = seen.clone();
        tokio::spawn(async move {
            for reply in replies {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut raw: Vec<u8> = Vec::new();
                let mut buf = vec![0u8; 16_384];
                let body = loop {
                    let n = stream.read(&mut buf).await.unwrap();
                    raw.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&raw);
                    if let Some((head, body)) = text.split_once("\r\n\r\n") {
                        let want = head
                            .lines()
                            .find_map(|l| {
                                let (name, value) = l.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        if body.len() >= want {
                            break body.to_string();
                        }
                    }
                    assert!(n > 0, "client closed before sending a full request");
                };
                recorded
                    .lock()
                    .unwrap()
                    .push(serde_json::from_str(&body).unwrap());
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                );
                let _ = stream.write_all(response.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        });
        (format!("http://{addr}"), seen)
    }

    fn probe_reply(prompt_ms: u64) -> String {
        json!({
            "model": "m",
            "message": { "role": "assistant", "content": "OK" },
            "done": true,
            "prompt_eval_count": 1_700,
            "prompt_eval_duration": prompt_ms * 1_000_000,
            "eval_count": 1,
        })
        .to_string()
    }

    #[test]
    fn prompt_cache_verdict_follows_the_follow_up_timing() {
        let ms = Duration::from_millis;
        // Measured: ornith (llama.cpp) 2.44s then 0.11s; muse-glimmer (MLX) 6.57s then 6.65s.
        assert_eq!(judge_prompt_cache(ms(2_440), ms(110)), Some(true));
        assert_eq!(judge_prompt_cache(ms(6_570), ms(6_650)), Some(false));
        assert_eq!(judge_prompt_cache(ms(1_700), ms(1_240)), Some(false));
        // Between a quarter and a half: not settled either way.
        assert_eq!(judge_prompt_cache(ms(2_400), ms(700)), None);
        assert_eq!(judge_prompt_cache(ms(2_400), ms(599)), Some(true));
        // Too fast to compare against.
        assert_eq!(judge_prompt_cache(ms(149), ms(1)), None);
    }

    #[test]
    fn cache_probe_prompt_is_agent_sized_and_unique_per_probe() {
        let messages = cache_probe_messages("a");
        assert_eq!(messages, cache_probe_messages("a"));
        assert_ne!(messages, cache_probe_messages("b"));
        let text = messages[0]["content"].as_str().unwrap();
        // About 17 tokens a line (13 words, a number, punctuation, newline): ~4k tokens.
        assert_eq!(text.lines().count(), CACHE_PROBE_LINES + 1);
        let words = text.split_whitespace().count();
        assert!((3_100..=3_600).contains(&words), "{words}");
    }

    #[tokio::test]
    async fn prompt_cache_probe_sends_a_tool_loop_shaped_follow_up() {
        let (base, seen) = serve_json_replies(vec![probe_reply(2_400), probe_reply(35)]).await;
        let provider = OllamaProvider::new(&base, "configured", 16_384);
        assert_eq!(provider.prompt_cache_probe("probed").await, Some(true));

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        for body in seen.iter() {
            assert_eq!(body["model"], "probed");
            assert_eq!(body["stream"], false);
            assert_eq!(body["think"], false);
            assert_eq!(body["options"]["num_ctx"], 16_384);
            assert_eq!(body["options"]["temperature"], 0);
        }
        // The first call generates a few tokens, so the runner's cache runs past the prompt.
        assert_eq!(seen[0]["options"]["num_predict"], 16);
        assert_eq!(seen[1]["options"]["num_predict"], 1);
        let base_turns = seen[0]["messages"].as_array().unwrap();
        let follow_up = seen[1]["messages"].as_array().unwrap();
        assert_eq!(&follow_up[..base_turns.len()], &base_turns[..]);
        assert_eq!(follow_up[base_turns.len()]["role"], "assistant");
        assert_eq!(follow_up.last().unwrap()["role"], "user");
    }

    #[tokio::test]
    async fn prompt_cache_probe_reports_no_reuse_and_failure() {
        let (base, _) = serve_json_replies(vec![probe_reply(900), probe_reply(880)]).await;
        let provider = OllamaProvider::new(&base, "m", 8_192);
        assert_eq!(provider.prompt_cache_probe("m").await, Some(false));

        let (base, _) = serve_json_replies(vec![
            probe_reply(900),
            "{\"error\":\"model runner has unexpectedly stopped\"}".to_string(),
        ])
        .await;
        let provider = OllamaProvider::new(&base, "m", 8_192);
        assert_eq!(provider.prompt_cache_probe("m").await, None);
    }

    #[tokio::test]
    async fn non_streaming_completion_carries_ollama_timing() {
        let (base, _) = serve_json_replies(vec![json!({
            "model": "m",
            "message": { "role": "assistant", "content": "done" },
            "done": true,
            "total_duration": 12_000_000_000u64,
            "load_duration": 2_100_400_000u64,
            "prompt_eval_count": 6_000,
            "prompt_eval_duration": 8_000_600_000u64,
            "eval_count": 120,
            "eval_duration": 1_500_000_000u64,
        })
        .to_string()])
        .await;
        let provider = OllamaProvider::new(&base, "m", 8_192);
        let resp = provider.complete(user_request()).await.unwrap();
        assert_eq!(
            resp.usage,
            TokenUsage {
                input_tokens: 6_000,
                output_tokens: 120,
                generation_ms: 1_500,
                prompt_ms: 8_001,
                load_ms: 2_100,
            }
        );
        assert_eq!(resp.usage.tokens_per_second(), Some(80.0));
    }

    #[test]
    fn streaming_assembler_takes_timing_from_the_final_frame() {
        use devcode_core::NoopEventSink;

        let ndjson = concat!(
            "{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"Hi\"},\"done\":false}\n",
            "{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"stop\",",
            "\"total_duration\":7000000000,\"load_duration\":30000000,\"prompt_eval_count\":12000,",
            "\"prompt_eval_duration\":6000000000,\"eval_count\":67,\"eval_duration\":1000000000}\n"
        );
        let mut assembler = NdjsonStreamAssembler::new("m", false);
        assembler
            .push_bytes(ndjson.as_bytes(), &NoopEventSink)
            .unwrap();
        let usage = assembler.finish(&[], &NoopEventSink).unwrap().usage;
        assert_eq!(usage.output_tokens, 67);
        assert_eq!(usage.generation_ms, 1_000);
        assert_eq!(usage.prompt_ms, 6_000);
        assert_eq!(usage.load_ms, 30);
        assert_eq!(usage.timing_summary(), "67 tok @ 67 tok/s, prompt 6.0s");
    }

    fn user_request() -> CompletionRequest {
        CompletionRequest {
            messages: vec![Message::user("hi")],
            tools: Vec::new(),
            think: ThinkLevel::None,
            temperature: None,
        }
    }

    #[tokio::test]
    async fn slow_first_byte_is_reported_as_load_not_as_a_guard_timeout() {
        use devcode_core::NoopEventSink;

        let base = serve_then_stall("").await;
        let provider = OllamaProvider::new(&base, "m", 8_192)
            .with_guards(Duration::from_secs(30), 0)
            .with_first_byte_timeout(Duration::from_millis(200));
        let err = provider
            .complete_streaming(user_request(), &NoopEventSink)
            .await
            .unwrap_err();
        let text = format!("{err:#}");
        assert!(text.contains("did not start responding"));
        assert!(!text.contains("step guard timeout") && !text.contains("thinking guard"));
    }

    #[tokio::test]
    async fn stream_that_goes_silent_hits_the_idle_step_guard() {
        use devcode_core::NoopEventSink;

        let base = serve_then_stall(concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\n\r\n",
            "54\r\n",
            "{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"thinking\":\"Let me think\"}}\n\r\n",
        ))
        .await;
        let provider =
            OllamaProvider::new(&base, "m", 8_192).with_guards(Duration::from_millis(200), 0);
        let err = provider
            .complete_streaming(user_request(), &NoopEventSink)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("step guard timeout"));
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
