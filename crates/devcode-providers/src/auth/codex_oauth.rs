use std::time::Duration;

use anyhow::{Context, Result};
use chrono::Utc;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use url::Url;

use crate::auth::{
    callback_server::{race_callback_or_manual_paste, LoopbackCallbackServer},
    pkce::{extract_chatgpt_account_id, generate_pkce, try_open_browser},
    store::StoredCredential,
};

const CODEX_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
const AUTH_BASE_URL: &str = "https://auth.openai.com";
const AUTHORIZE_URL: &str = "https://auth.openai.com/oauth/authorize";
const TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
const BROWSER_REDIRECT_URI: &str = "http://localhost:1455/auth/callback";
const DEVICE_USER_CODE_URL: &str = "https://auth.openai.com/api/accounts/deviceauth/usercode";
const DEVICE_TOKEN_URL: &str = "https://auth.openai.com/api/accounts/deviceauth/token";
const DEVICE_VERIFICATION_URI: &str = "https://auth.openai.com/codex/device";
const DEVICE_REDIRECT_URI: &str = "https://auth.openai.com/deviceauth/callback";
const CODEX_SCOPE: &str = "openid profile email offline_access";

#[derive(Debug, Deserialize)]
struct TokenExchangeResponse {
    access_token: String,
    refresh_token: String,
    expires_in: i64,
}

/// Interactive browser PKCE login for OpenAI Codex (ChatGPT Plus / Pro / Team).
/// Binds port 1455 when free and simultaneously accepts manual redirect URL paste for SSH sessions.
pub async fn login_codex_browser(open_browser: bool) -> Result<StoredCredential> {
    let pkce = generate_pkce();
    let server = LoopbackCallbackServer::bind(1455, "/auth/callback", "localhost", false)
        .await
        .ok();

    let mut auth_url = Url::parse(AUTHORIZE_URL)?;
    auth_url
        .query_pairs_mut()
        .append_pair("response_type", "code")
        .append_pair("client_id", CODEX_CLIENT_ID)
        .append_pair("redirect_uri", BROWSER_REDIRECT_URI)
        .append_pair("scope", CODEX_SCOPE)
        .append_pair("code_challenge", &pkce.challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", &pkce.state)
        .append_pair("id_token_add_organizations", "true")
        .append_pair("codex_cli_simplified_flow", "true")
        .append_pair("originator", "devcode");

    println!(
        "\nOpen this URL to sign in with your ChatGPT Plus/Pro account:\n  {}\n",
        auth_url
    );
    if open_browser {
        let _ = try_open_browser(auth_url.as_str());
    }

    let code = race_callback_or_manual_paste(
        server,
        "OpenAI Codex",
        Some(&pkce.state),
        Duration::from_secs(300),
    )
    .await?;

    exchange_codex_code(&code, &pkce.verifier, BROWSER_REDIRECT_URI).await
}

/// Headless device-code login for OpenAI Codex (`--device-code` or `--no-browser`).
pub async fn login_codex_device_code() -> Result<StoredCredential> {
    let client = Client::builder().timeout(Duration::from_secs(30)).build()?;

    let resp = client
        .post(DEVICE_USER_CODE_URL)
        .json(&json!({ "client_id": CODEX_CLIENT_ID }))
        .send()
        .await
        .context("failed requesting OpenAI Codex device code")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("OpenAI Codex device code request failed ({status}): {body}");
    }

    let payload: Value = resp.json().await?;
    let device_auth_id = payload
        .get("device_auth_id")
        .and_then(Value::as_str)
        .context("missing device_auth_id")?
        .to_string();
    let user_code = payload
        .get("user_code")
        .and_then(Value::as_str)
        .context("missing user_code")?
        .to_string();
    let interval_secs = payload
        .get("interval")
        .and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
        })
        .unwrap_or(5)
        .max(4);

    println!(
        "\nOpen {} and enter code: {}\nWaiting for ChatGPT authorization...",
        DEVICE_VERIFICATION_URI, user_code
    );

    let mut poll_interval = interval_secs;
    for _ in 0..(900 / poll_interval).max(20) {
        tokio::time::sleep(Duration::from_secs(poll_interval)).await;
        let poll_resp = client
            .post(DEVICE_TOKEN_URL)
            .json(&json!({
                "device_auth_id": device_auth_id,
                "user_code": user_code,
            }))
            .send()
            .await?;

        let status = poll_resp.status();
        if status.is_success() {
            let tok_val: Value = poll_resp.json().await?;
            let auth_code = tok_val
                .get("authorization_code")
                .and_then(Value::as_str)
                .context("missing authorization_code")?;
            let verifier = tok_val
                .get("code_verifier")
                .and_then(Value::as_str)
                .context("missing code_verifier")?;
            return exchange_codex_code(auth_code, verifier, DEVICE_REDIRECT_URI).await;
        }

        if status.as_u16() == 403 || status.as_u16() == 404 {
            continue;
        }

        let err_text = poll_resp.text().await.unwrap_or_default();
        if err_text.contains("deviceauth_authorization_pending") {
            continue;
        }
        if err_text.contains("slow_down") {
            poll_interval += 5;
            continue;
        }
        anyhow::bail!("OpenAI Codex device auth failed ({status}): {err_text}");
    }

    let _ = AUTH_BASE_URL;
    anyhow::bail!("OpenAI Codex device authorization timed out")
}

async fn exchange_codex_code(
    code: &str,
    verifier: &str,
    redirect_uri: &str,
) -> Result<StoredCredential> {
    let client = Client::builder().timeout(Duration::from_secs(30)).build()?;

    let resp = client
        .post(TOKEN_URL)
        .form(&[
            ("grant_type", "authorization_code"),
            ("client_id", CODEX_CLIENT_ID),
            ("code", code),
            ("code_verifier", verifier),
            ("redirect_uri", redirect_uri),
        ])
        .send()
        .await
        .context("OpenAI Codex token exchange failed")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("OpenAI Codex token exchange failed ({status}): {body}");
    }

    let tok: TokenExchangeResponse = resp.json().await?;
    build_codex_credential(tok)
}

/// Renews an expiring OpenAI Codex access token using its refresh token.
pub async fn refresh_codex_credential(refresh_token: &str) -> Result<StoredCredential> {
    let client = Client::builder().timeout(Duration::from_secs(30)).build()?;

    let resp = client
        .post(TOKEN_URL)
        .form(&[
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token),
            ("client_id", CODEX_CLIENT_ID),
        ])
        .send()
        .await
        .context("OpenAI Codex token refresh failed")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("OpenAI Codex token refresh failed ({status}): {body}");
    }

    let tok: TokenExchangeResponse = resp.json().await?;
    build_codex_credential(tok)
}

fn build_codex_credential(tok: TokenExchangeResponse) -> Result<StoredCredential> {
    let account_id = extract_chatgpt_account_id(&tok.access_token)
        .context("failed extracting chatgpt_account_id from OpenAI Codex token")?;
    let expires_at_ms = Utc::now().timestamp_millis() + (tok.expires_in * 1000);

    Ok(StoredCredential::OAuth {
        access_token: tok.access_token,
        refresh_token: tok.refresh_token,
        expires_at_ms: Some(expires_at_ms),
        account_id: Some(account_id),
        enterprise_domain: None,
        cached_session_token: None,
        cached_session_expires_ms: None,
    })
}
