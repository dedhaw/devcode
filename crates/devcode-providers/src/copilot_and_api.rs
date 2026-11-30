use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use devcode_core::{
    config::DevcodeConfig, CompletionResponse, Message, Role, TokenUsage, ToolCall, ToolDefinition,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use crate::{CompletionRequest, ModelProvider};

// GitHub Copilot public OAuth client ID (same device-code flow used in Pi / VS Code Chat).
const COPILOT_CLIENT_ID_B64: &str = "SXYxLmI1MDdhMDhjODdlY2ZlOTg=";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AuthStore {
    #[serde(default)]
    pub github_oauth_token: Option<String>,
    #[serde(default)]
    pub openrouter_api_key: Option<String>,
    #[serde(default)]
    pub openai_api_key: Option<String>,
}

impl AuthStore {
    #[must_use]
    pub fn path() -> PathBuf {
        DevcodeConfig::config_dir().join("auth.json")
    }

    pub fn load() -> Result<Self> {
        let p = Self::path();
        if !p.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&p)?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn save(&self) -> Result<()> {
        let p = Self::path();
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        let serialized = serde_json::to_string_pretty(self)?;
        fs::write(&p, serialized)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&p, fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
pub struct DeviceCodePrompt {
    pub device_code: String,
    pub user_code: String,
    pub verification_uri: String,
    #[serde(default = "default_interval")]
    pub interval: u64,
    pub expires_in: u64,
}

fn default_interval() -> u64 {
    5
}

pub async fn start_github_copilot_device_flow() -> Result<DeviceCodePrompt> {
    let client_id_bytes = STANDARD.decode(COPILOT_CLIENT_ID_B64)?;
    let client_id = String::from_utf8(client_id_bytes)?;
    let client = Client::new();
    let resp = client
        .post("https://github.com/login/device/code")
        .header("Accept", "application/json")
        .json(&json!({
            "client_id": client_id,
            "scope": "read:user"
        }))
        .send()
        .await?
        .error_for_status()?
        .json::<DeviceCodePrompt>()
        .await?;
    Ok(resp)
}

pub async fn poll_github_copilot_device_flow(prompt: &DeviceCodePrompt) -> Result<String> {
    let client_id_bytes = STANDARD.decode(COPILOT_CLIENT_ID_B64)?;
    let client_id = String::from_utf8(client_id_bytes)?;
    let client = Client::new();
    let mut interval = prompt.interval.max(5);
    let max_polls = (prompt.expires_in / interval).max(12);

    for _ in 0..max_polls {
        tokio::time::sleep(Duration::from_secs(interval)).await;
        let val: Value = client
            .post("https://github.com/login/oauth/access_token")
            .header("Accept", "application/json")
            .json(&json!({
                "client_id": client_id,
                "device_code": prompt.device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code"
            }))
            .send()
            .await?
            .json()
            .await?;

        if let Some(tok) = val.get("access_token").and_then(Value::as_str) {
            return Ok(tok.to_string());
        }
        match val.get("error").and_then(Value::as_str) {
            Some("authorization_pending") => continue,
            Some("slow_down") => {
                interval += 5;
            }
            Some(other) => anyhow::bail!("GitHub OAuth error: {other}"),
            None => {}
        }
    }
    anyhow::bail!("GitHub device authorization timed out")
}

#[derive(Debug, Clone)]
enum CloudAuthKind {
    GitHubCopilot {
        github_oauth_token: String,
    },
    BearerApi {
        base_url: String,
        api_key: String,
        label: &'static str,
    },
}

#[derive(Debug, Clone)]
pub struct CopilotOrApiProvider {
    client: Client,
    auth: CloudAuthKind,
    model: String,
}

impl CopilotOrApiProvider {
    #[must_use]
    pub fn from_copilot_store(store: &AuthStore, model_override: Option<String>) -> Option<Self> {
        let tok = store
            .github_oauth_token
            .clone()
            .or_else(|| std::env::var("GITHUB_COPILOT_OAUTH_TOKEN").ok())?;
        Some(Self {
            client: Client::builder()
                .timeout(Duration::from_secs(180))
                .build()
                .unwrap_or_else(|_| Client::new()),
            auth: CloudAuthKind::GitHubCopilot {
                github_oauth_token: tok,
            },
            model: model_override.unwrap_or_else(|| "claude-sonnet-4".to_string()),
        })
    }

    #[must_use]
    pub fn from_env(model_override: Option<String>) -> Option<Self> {
        let client = Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .unwrap_or_else(|_| Client::new());

        if let Ok(key) = std::env::var("OPENROUTER_API_KEY") {
            if !key.trim().is_empty() {
                return Some(Self {
                    client,
                    auth: CloudAuthKind::BearerApi {
                        base_url: "https://openrouter.ai/api/v1".to_string(),
                        api_key: key,
                        label: "openrouter-api",
                    },
                    model: model_override
                        .unwrap_or_else(|| "anthropic/claude-sonnet-4".to_string()),
                });
            }
        }
        if let Ok(key) = std::env::var("OLLAMA_API_KEY") {
            if !key.trim().is_empty() {
                return Some(Self {
                    client,
                    auth: CloudAuthKind::BearerApi {
                        base_url: "https://ollama.com/v1".to_string(),
                        api_key: key,
                        label: "ollama-cloud",
                    },
                    model: model_override.unwrap_or_else(|| "qwen3-coder".to_string()),
                });
            }
        }
        if let Ok(key) = std::env::var("OPENAI_API_KEY") {
            if !key.trim().is_empty() {
                return Some(Self {
                    client,
                    auth: CloudAuthKind::BearerApi {
                        base_url: "https://api.openai.com/v1".to_string(),
                        api_key: key,
                        label: "openai-api",
                    },
                    model: model_override.unwrap_or_else(|| "gpt-5".to_string()),
                });
            }
        }
        None
    }

    async fn exchange_copilot_bearer(&self, github_oauth_token: &str) -> Result<(String, String)> {
        let val: Value = self
            .client
            .get("https://api.github.com/copilot_internal/v2/token")
            .header("Authorization", format!("token {github_oauth_token}"))
            .header("User-Agent", "GitHubCopilotChat/0.35.0")
            .header("Editor-Version", "vscode/1.107.0")
            .header("Editor-Plugin-Version", "copilot-chat/0.35.0")
            .send()
            .await
            .context("failed exchanging GitHub Copilot session token")?
            .error_for_status()?
            .json()
            .await?;

        let token = val
            .get("token")
            .and_then(Value::as_str)
            .context("missing Copilot session token")?
            .to_string();

        let base_url = parse_copilot_base_url(&token)
            .unwrap_or_else(|| "https://api.individual.githubcopilot.com".to_string());
        Ok((base_url, token))
    }
}

fn parse_copilot_base_url(token: &str) -> Option<String> {
    for part in token.split(';') {
        if let Some(proxy_host) = part.strip_prefix("proxy-ep=") {
            let api_host = proxy_host.replacen("proxy.", "api.", 1);
            return Some(format!("https://{api_host}"));
        }
    }
    None
}

#[async_trait]
impl ModelProvider for CopilotOrApiProvider {
    fn name(&self) -> &str {
        match &self.auth {
            CloudAuthKind::GitHubCopilot { .. } => "github-copilot-oauth",
            CloudAuthKind::BearerApi { label, .. } => label,
        }
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn is_cloud(&self) -> bool {
        true
    }

    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        let (base_url, bearer, is_copilot) = match &self.auth {
            CloudAuthKind::GitHubCopilot { github_oauth_token } => {
                let (url, tok) = self.exchange_copilot_bearer(github_oauth_token).await?;
                (url, tok, true)
            }
            CloudAuthKind::BearerApi {
                base_url, api_key, ..
            } => (base_url.clone(), api_key.clone(), false),
        };

        let messages: Vec<Value> = req.messages.iter().map(to_openai_msg).collect();
        let tools: Vec<Value> = req.tools.iter().map(to_openai_tool).collect();

        let mut payload = json!({
            "model": self.model,
            "messages": messages,
        });
        if !tools.is_empty() {
            payload["tools"] = json!(tools);
        }

        let mut request = self
            .client
            .post(format!(
                "{}/chat/completions",
                base_url.trim_end_matches('/')
            ))
            .bearer_auth(bearer)
            .json(&payload);

        if is_copilot {
            request = request
                .header("User-Agent", "GitHubCopilotChat/0.35.0")
                .header("Editor-Version", "vscode/1.107.0")
                .header("Copilot-Integration-Id", "vscode-chat");
        }

        let val: Value = request.send().await?.error_for_status()?.json().await?;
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

        let tool_calls = msg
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
                            .unwrap_or_else(|| {
                                format!("call_{}", &Uuid::new_v4().to_string()[..8])
                            });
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

        Ok(CompletionResponse {
            content,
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

    #[test]
    fn parses_copilot_proxy_ep_into_api_host() {
        let tok = "tid=abc;exp=999999;proxy-ep=proxy.individual.githubcopilot.com;sku=plus";
        assert_eq!(
            parse_copilot_base_url(tok).as_deref(),
            Some("https://api.individual.githubcopilot.com")
        );
    }
}
