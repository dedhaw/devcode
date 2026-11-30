use std::time::Duration;

use anyhow::{Context, Result};
use chrono::Utc;
use reqwest::Client;
use serde_json::Value;

use crate::auth::{pkce::try_open_browser, store::StoredCredential};

const META_CLIENT_ID: &str = "1031625952748946";
const META_DEVICE_AUTH_URL: &str = "https://auth.meta.com/oidc/device/authorization/";
const META_DEVICE_TOKEN_URL: &str = "https://auth.meta.com/oidc/device/token/";
const META_KEY_MINT_URL: &str = "https://api.meta.ai/muse-code/key";
const KEY_LIFETIME_MS: i64 = 24 * 60 * 60 * 1000;

/// RFC 8628 Device Authorization flow for Meta (Muse subscription) + 24-hour key minting.
pub async fn login_meta_device_code(open_browser: bool) -> Result<StoredCredential> {
    let client = Client::builder().timeout(Duration::from_secs(30)).build()?;

    let resp = client
        .post(META_DEVICE_AUTH_URL)
        .header("Accept", "application/json")
        .form(&[("client_id", META_CLIENT_ID)])
        .send()
        .await
        .context("Meta device authorization failed")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("Meta device authorization failed ({status}): {body}");
    }

    let val: Value = resp.json().await?;
    let device_code = val
        .get("device_code")
        .and_then(Value::as_str)
        .context("missing Meta device_code")?;
    let user_code = val
        .get("user_code")
        .and_then(Value::as_str)
        .context("missing Meta user_code")?;
    let verify_uri = val
        .get("verification_uri_complete")
        .or_else(|| val.get("verification_uri"))
        .and_then(Value::as_str)
        .context("missing Meta verification_uri")?;
    let mut interval = val
        .get("interval")
        .and_then(Value::as_u64)
        .unwrap_or(5)
        .max(4);
    let expires_in = val.get("expires_in").and_then(Value::as_u64).unwrap_or(600);

    println!(
        "\nOpen {} and confirm code: {}\nWaiting for Meta authorization...",
        verify_uri, user_code
    );
    if open_browser {
        let _ = try_open_browser(verify_uri);
    }

    let mut identity_token: Option<String> = None;
    for _ in 0..(expires_in / interval).max(15) {
        tokio::time::sleep(Duration::from_secs(interval)).await;
        let poll = client
            .post(META_DEVICE_TOKEN_URL)
            .header("Accept", "application/json")
            .form(&[
                ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                ("device_code", device_code),
                ("client_id", META_CLIENT_ID),
            ])
            .send()
            .await?;

        let status = poll.status();
        let body: Value = poll.json().await.unwrap_or(Value::Null);
        if status.is_success() {
            if let Some(tok) = body.get("access_token").and_then(Value::as_str) {
                identity_token = Some(tok.to_string());
                break;
            }
        }
        match body.get("error").and_then(Value::as_str) {
            Some("authorization_pending") => continue,
            Some("slow_down") => interval += 5,
            Some(err) => anyhow::bail!("Meta device login error: {err}"),
            None => {}
        }
    }

    let id_tok = identity_token.context("Meta device login timed out")?;
    mint_meta_api_key(&id_tok).await
}

/// Exchanges a stored Meta `identity_token` (held in `refresh_token`) for a fresh 24-hour API key.
pub async fn mint_meta_api_key(identity_token: &str) -> Result<StoredCredential> {
    let client = Client::builder().timeout(Duration::from_secs(30)).build()?;

    let resp = client
        .post(META_KEY_MINT_URL)
        .header("Accept", "application/json")
        .header("x-api-version", "1.0.0")
        .bearer_auth(identity_token)
        .body("{}")
        .header("Content-Type", "application/json")
        .send()
        .await
        .context("Meta API key mint request failed")?;

    if resp.status().as_u16() == 401 || resp.status().as_u16() == 403 {
        anyhow::bail!("Meta session expired. Run `devcode auth login meta` to sign in again.");
    }
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("Meta API key mint failed ({status}): {body}");
    }

    let val: Value = resp.json().await?;
    let api_key = val
        .get("api_key")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .context("Meta response missing `api_key`")?
        .to_string();

    Ok(StoredCredential::OAuth {
        access_token: api_key,
        refresh_token: identity_token.to_string(),
        expires_at_ms: Some(Utc::now().timestamp_millis() + KEY_LIFETIME_MS),
        account_id: None,
        enterprise_domain: None,
        cached_session_token: None,
        cached_session_expires_ms: None,
    })
}
