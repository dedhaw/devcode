use std::time::Duration;

use anyhow::{Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use chrono::Utc;
use devcode_core::{Message, Role};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use url::Url;

use crate::auth::{pkce::try_open_browser, store::StoredCredential};

const COPILOT_CLIENT_ID_B64: &str = "SXYxLmI1MDdhMDhjODdlY2ZlOTg=";

#[derive(Debug, Deserialize)]
struct CopilotDeviceCodeResponse {
    device_code: String,
    user_code: String,
    verification_uri: String,
    #[serde(default = "default_interval")]
    interval: u64,
    expires_in: u64,
}

fn default_interval() -> u64 {
    5
}

pub fn normalize_github_domain(raw: Option<&str>) -> String {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return "github.com".to_string();
    };
    if let Ok(parsed) = Url::parse(s) {
        if let Some(host) = parsed.host_str() {
            return host.to_string();
        }
    }
    s.trim_end_matches('/').to_string()
}

pub async fn login_github_copilot(
    enterprise_domain: Option<&str>,
    open_browser: bool,
) -> Result<StoredCredential> {
    let domain = normalize_github_domain(enterprise_domain);
    let client_id_bytes = STANDARD.decode(COPILOT_CLIENT_ID_B64)?;
    let client_id = String::from_utf8(client_id_bytes)?;

    let client = Client::builder().timeout(Duration::from_secs(30)).build()?;

    let device_url = format!("https://{domain}/login/device/code");
    let prompt: CopilotDeviceCodeResponse = client
        .post(&device_url)
        .header("Accept", "application/json")
        .json(&json!({
            "client_id": client_id,
            "scope": "read:user"
        }))
        .send()
        .await
        .with_context(|| format!("failed contacting {device_url}"))?
        .error_for_status()?
        .json()
        .await?;

    println!(
        "\nOpen {} and enter code: {}\nWaiting for GitHub Copilot authorization...",
        prompt.verification_uri, prompt.user_code
    );
    if open_browser {
        let _ = try_open_browser(&prompt.verification_uri);
    }

    let token_url = format!("https://{domain}/login/oauth/access_token");
    let mut interval = prompt.interval.max(5);
    let max_polls = (prompt.expires_in / interval).max(12);

    let mut oauth_token: Option<String> = None;
    for _ in 0..max_polls {
        tokio::time::sleep(Duration::from_secs(interval)).await;
        let val: Value = client
            .post(&token_url)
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
            oauth_token = Some(tok.to_string());
            break;
        }
        match val.get("error").and_then(Value::as_str) {
            Some("authorization_pending") => continue,
            Some("slow_down") => interval += 5,
            Some(other) => anyhow::bail!("GitHub Copilot OAuth error: {other}"),
            None => {}
        }
    }

    let github_oauth_token =
        oauth_token.context("GitHub Copilot device authorization timed out")?;
    let ent_opt = (domain != "github.com").then_some(domain);
    let (session_tok, session_exp_ms) =
        exchange_copilot_session_token(&github_oauth_token, ent_opt.as_deref()).await?;

    Ok(StoredCredential::OAuth {
        access_token: github_oauth_token,
        refresh_token: String::new(),
        expires_at_ms: None,
        account_id: None,
        enterprise_domain: ent_opt,
        cached_session_token: Some(session_tok),
        cached_session_expires_ms: Some(session_exp_ms),
    })
}

/// Exchanges a long-lived GitHub OAuth token for a short-lived Copilot API bearer token (`tid=...;exp=...`).
pub async fn exchange_copilot_session_token(
    github_oauth_token: &str,
    enterprise_domain: Option<&str>,
) -> Result<(String, i64)> {
    let domain = normalize_github_domain(enterprise_domain);
    let url = format!("https://api.{domain}/copilot_internal/v2/token");
    let client = Client::builder().timeout(Duration::from_secs(20)).build()?;

    let val: Value = client
        .get(&url)
        .header("Authorization", format!("token {github_oauth_token}"))
        .header("User-Agent", "GitHubCopilotChat/0.35.0")
        .header("Editor-Version", "vscode/1.107.0")
        .header("Editor-Plugin-Version", "copilot-chat/0.35.0")
        .header("Copilot-Integration-Id", "vscode-chat")
        .send()
        .await
        .context("failed exchanging GitHub Copilot session token")?
        .error_for_status()?
        .json()
        .await?;

    let token = val
        .get("token")
        .and_then(Value::as_str)
        .context("Copilot response missing `token`")?
        .to_string();

    let expires_at_secs = val
        .get("expires_at")
        .and_then(Value::as_i64)
        .or_else(|| parse_token_field_i64(&token, "exp"))
        .unwrap_or_else(|| Utc::now().timestamp() + 1_500);

    Ok((token, expires_at_secs * 1000))
}

#[must_use]
pub fn parse_copilot_base_url(session_token: &str, enterprise_domain: Option<&str>) -> String {
    for part in session_token.split(';') {
        if let Some(proxy_host) = part.strip_prefix("proxy-ep=") {
            let api_host = proxy_host.replacen("proxy.", "api.", 1);
            return format!("https://{api_host}");
        }
    }
    if let Some(ent) = enterprise_domain {
        return format!("https://copilot-api.{ent}");
    }
    "https://api.individual.githubcopilot.com".to_string()
}

/// Infers `X-Initiator` (`user` vs `agent`) so follow-up tool turns do not consume extra
/// GitHub Copilot user-initiated request quota.
#[must_use]
pub fn infer_copilot_initiator(messages: &[Message]) -> &'static str {
    match messages.last().map(|m| m.role) {
        Some(Role::User) | None => "user",
        Some(Role::Assistant | Role::Tool | Role::System) => "agent",
    }
}

fn parse_token_field_i64(token: &str, key: &str) -> Option<i64> {
    let prefix = format!("{key}=");
    for part in token.split(';') {
        if let Some(v) = part.strip_prefix(&prefix) {
            if let Ok(parsed) = v.parse::<i64>() {
                return Some(parsed);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_copilot_proxy_ep_and_initiator() {
        let tok = "tid=abc;exp=1890000000;proxy-ep=proxy.business.githubcopilot.com";
        assert_eq!(
            parse_copilot_base_url(tok, None),
            "https://api.business.githubcopilot.com"
        );
        assert_eq!(parse_token_field_i64(tok, "exp"), Some(1_890_000_000));

        let msgs = vec![
            Message::user("fix bug"),
            Message::tool_result("call_1", "read_file", "contents"),
        ];
        assert_eq!(infer_copilot_initiator(&msgs), "agent");
    }
}
