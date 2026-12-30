use anyhow::{Context, Result};
use async_trait::async_trait;
use devcode_core::{
    CompletionResponse, EventSink, NoopEventSink, Role, TokenUsage, ToolCall, ToolDefinition,
    TurnEvent,
};
use reqwest::Client;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::{
    auth::{
        pkce::extract_chatgpt_account_id,
        resolve_fresh_credential,
        store::{ProviderId, StoredCredential},
    },
    cloud_http_client, send_with_retry, CompletionRequest, ModelProvider,
};

const CODEX_RESPONSES_URL: &str = "https://chatgpt.com/backend-api/codex/responses";

/// Native OpenAI Codex Responses client authenticated via ChatGPT Plus / Pro / Team OAuth.
#[derive(Debug, Clone)]
pub struct OpenAiCodexProvider {
    client: Client,
    model: String,
}

impl OpenAiCodexProvider {
    #[must_use]
    pub fn new(model_override: Option<String>) -> Self {
        Self {
            client: cloud_http_client(true),
            model: model_override.unwrap_or_else(|| "gpt-5-codex".to_string()),
        }
    }
}

#[async_trait]
impl ModelProvider for OpenAiCodexProvider {
    fn name(&self) -> &str {
        "openai-codex-oauth"
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn is_cloud(&self) -> bool {
        true
    }

    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_streaming(req, &NoopEventSink).await
    }

    async fn complete_streaming(
        &self,
        req: CompletionRequest,
        sink: &dyn EventSink,
    ) -> Result<CompletionResponse> {
        let (cred, _) = resolve_fresh_credential(ProviderId::OpenaiCodex, true)
            .await?
            .context("OpenAI Codex OAuth not configured; run `devcode auth login openai-codex`")?;

        let (access_token, account_id) = match cred {
            StoredCredential::OAuth {
                access_token,
                account_id,
                ..
            } => {
                let acct = account_id
                    .or_else(|| extract_chatgpt_account_id(&access_token))
                    .context("missing chatgpt_account_id in Codex OAuth token")?;
                (access_token, acct)
            }
            StoredCredential::ApiKey { api_key, .. } => {
                let acct = extract_chatgpt_account_id(&api_key)
                    .context("OPENAI_CODEX_ACCESS_TOKEN must be a valid ChatGPT OAuth JWT")?;
                (api_key, acct)
            }
        };

        let mut instructions = String::new();
        let mut input_items = Vec::new();
        for msg in &req.messages {
            match msg.role {
                Role::System => {
                    if !instructions.is_empty() {
                        instructions.push_str("\n\n");
                    }
                    instructions.push_str(&msg.content);
                }
                Role::User => input_items.push(json!({
                    "role": "user",
                    "content": msg.content
                })),
                Role::Assistant => input_items.push(json!({
                    "role": "assistant",
                    "content": msg.content
                })),
                Role::Tool => input_items.push(json!({
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id.clone().unwrap_or_default(),
                    "output": msg.content
                })),
            }
        }

        let tools: Vec<Value> = req.tools.iter().map(to_responses_tool).collect();
        let mut body = json!({
            "model": self.model,
            "stream": true,
            "store": false,
            "instructions": instructions,
            "input": input_items,
            "reasoning": { "effort": req.think.as_ollama_str() },
        });
        if !tools.is_empty() {
            body["tools"] = json!(tools);
        }

        let session_id = Uuid::new_v4().to_string();
        let http_req = self
            .client
            .post(CODEX_RESPONSES_URL)
            .bearer_auth(&access_token)
            .header("chatgpt-account-id", &account_id)
            .header("OpenAI-Beta", "responses=experimental")
            .header("originator", "devcode")
            .header("session-id", &session_id)
            .header("Accept", "text/event-stream")
            .json(&body);
        // Retries happen only here, before any SSE byte has been consumed.
        let mut resp = send_with_retry(http_req, "OpenAI Codex API", Some(sink)).await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            anyhow::bail!("OpenAI Codex API returned {status}: {err_body}");
        }

        let mut buf = Vec::new();
        let mut text = String::new();
        let mut thinking = String::new();
        let mut calls = Vec::new();
        let mut usage = TokenUsage::default();
        let mut outcome = CodexStreamOutcome::default();

        while let Some(chunk) = resp.chunk().await.context(
            "failed reading OpenAI Codex SSE chunk (stream went silent or the connection dropped)",
        )? {
            buf.extend_from_slice(&chunk);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                process_codex_sse_line(
                    line.trim_end_matches(['\r', '\n']),
                    &mut text,
                    &mut thinking,
                    &mut calls,
                    &mut usage,
                    &mut outcome,
                    sink,
                );
            }
        }
        if !buf.is_empty() {
            let tail = String::from_utf8_lossy(&buf);
            process_codex_sse_line(
                tail.trim_end_matches(['\r', '\n']),
                &mut text,
                &mut thinking,
                &mut calls,
                &mut usage,
                &mut outcome,
                sink,
            );
        }
        outcome.into_result()?;

        Ok(CompletionResponse {
            content: text,
            thinking: (!thinking.is_empty()).then_some(thinking),
            tool_calls: calls,
            usage,
            model: self.model.clone(),
            provider: self.name().to_string(),
        })
    }
}

fn to_responses_tool(def: &ToolDefinition) -> Value {
    json!({
        "type": "function",
        "name": def.name,
        "description": def.description,
        "parameters": def.parameters,
    })
}

/// How the SSE stream ended. Failures arrive in-band with HTTP 200, so the
/// stream only counts as a success once `response.completed` was seen.
#[derive(Debug, Default)]
struct CodexStreamOutcome {
    completed: bool,
    failure: Option<String>,
}

impl CodexStreamOutcome {
    fn into_result(self) -> Result<()> {
        if let Some(failure) = self.failure {
            anyhow::bail!("OpenAI Codex stream failed: {failure}");
        }
        if !self.completed {
            anyhow::bail!(
                "OpenAI Codex stream ended before response.completed (connection dropped or response cut off)"
            );
        }
        Ok(())
    }
}

fn codex_error_text(ev: &Value) -> String {
    let nested = ev.get("response").unwrap_or(ev);
    [
        nested.get("error").and_then(|e| e.get("message")),
        nested
            .get("incomplete_details")
            .and_then(|d| d.get("reason")),
        ev.get("error").and_then(|e| e.get("message")),
        ev.get("message"),
    ]
    .into_iter()
    .flatten()
    .find_map(Value::as_str)
    .map_or_else(|| ev.to_string(), str::to_string)
}

fn process_codex_sse_line(
    line: &str,
    text: &mut String,
    thinking: &mut String,
    calls: &mut Vec<ToolCall>,
    usage: &mut TokenUsage,
    outcome: &mut CodexStreamOutcome,
    sink: &dyn EventSink,
) {
    let Some(data) = line.strip_prefix("data:") else {
        return;
    };
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return;
    }
    let Ok(ev) = serde_json::from_str::<Value>(data) else {
        return;
    };

    match ev.get("type").and_then(Value::as_str) {
        Some("response.reasoning_summary_text.delta" | "response.reasoning_text.delta") => {
            if let Some(delta) = ev.get("delta").and_then(Value::as_str) {
                if !delta.is_empty() {
                    thinking.push_str(delta);
                    sink.on_event(TurnEvent::ThinkingDelta(delta.to_string()));
                }
            }
        }
        Some("response.output_text.delta") => {
            if let Some(delta) = ev.get("delta").and_then(Value::as_str) {
                if !delta.is_empty() {
                    text.push_str(delta);
                    sink.on_event(TurnEvent::ContentDelta(delta.to_string()));
                }
            }
        }
        Some("response.output_item.done") => {
            if let Some(item) = ev.get("item") {
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    if let Some(name) = item.get("name").and_then(Value::as_str) {
                        let args_str = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}");
                        let arguments =
                            serde_json::from_str(args_str).unwrap_or_else(|_| json!({}));
                        let id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                            .unwrap_or_else(|| {
                                format!("call_{}", &Uuid::new_v4().to_string()[..8])
                            });
                        calls.push(ToolCall {
                            id,
                            name: name.to_string(),
                            arguments,
                        });
                    }
                }
            }
        }
        Some(kind @ ("response.failed" | "response.incomplete" | "error")) => {
            outcome
                .failure
                .get_or_insert_with(|| format!("{kind}: {}", codex_error_text(&ev)));
        }
        Some("response.completed") => {
            outcome.completed = true;
            if let Some(u) = ev.get("response").and_then(|r| r.get("usage")) {
                usage.input_tokens = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                usage.output_tokens = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_stream(sse: &str) -> (String, Result<()>) {
        let (mut text, mut thinking, mut calls) = (String::new(), String::new(), Vec::new());
        let mut usage = TokenUsage::default();
        let mut outcome = CodexStreamOutcome::default();
        for line in sse.lines() {
            process_codex_sse_line(
                line,
                &mut text,
                &mut thinking,
                &mut calls,
                &mut usage,
                &mut outcome,
                &NoopEventSink,
            );
        }
        (text, outcome.into_result())
    }

    #[test]
    fn completed_stream_succeeds_with_or_without_space_after_data() {
        let (text, result) = run_stream(concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"plan \"}\n",
            "data:{\"type\":\"response.output_text.delta\",\"delta\":\"done\"}\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":1,\"output_tokens\":2}}}\n",
            "data: [DONE]\n",
        ));
        assert_eq!(text, "plan done");
        result.unwrap();
    }

    #[test]
    fn in_stream_failure_is_reported_with_the_server_message() {
        let (_, result) = run_stream(
            "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"usage_limit_reached\",\"message\":\"You have hit your usage limit.\"}}}\n",
        );
        let err = result.unwrap_err().to_string();
        assert!(err.contains("response.failed: You have hit your usage limit."));

        let (_, result) = run_stream(
            "data: {\"type\":\"response.incomplete\",\"response\":{\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n",
        );
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("max_output_tokens"));
    }

    #[test]
    fn stream_that_ends_early_is_not_a_success() {
        let (text, result) =
            run_stream("data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n");
        assert_eq!(text, "partial");
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("ended before response.completed"));
    }
}
