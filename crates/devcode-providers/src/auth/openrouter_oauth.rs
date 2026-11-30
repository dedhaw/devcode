use std::time::Duration;

use anyhow::{Context, Result};
use reqwest::Client;
use serde_json::{json, Value};
use url::Url;
use uuid::Uuid;

use crate::auth::{
    callback_server::{race_callback_or_manual_paste, LoopbackCallbackServer},
    pkce::{generate_pkce, try_open_browser},
    store::StoredCredential,
};

const OPENROUTER_AUTH_URL: &str = "https://openrouter.ai/auth";
const OPENROUTER_KEYS_URL: &str = "https://openrouter.ai/api/v1/auth/keys";

/// Performs OpenRouter PKCE OAuth, exchanging the authorization code for a permanent,
/// user-managed OpenRouter API key.
pub async fn login_openrouter_pkce(open_browser: bool) -> Result<StoredCredential> {
    let pkce = generate_pkce();
    let random_path = format!("/oauth/callback/{}", Uuid::new_v4());
    let server = LoopbackCallbackServer::bind(0, &random_path, "127.0.0.1", true)
        .await
        .ok();
    let callback_url = server
        .as_ref()
        .map(|s| s.redirect_uri.clone())
        .unwrap_or_else(|| "http://127.0.0.1:3000/oauth/callback".to_string());

    let mut auth_url = Url::parse(OPENROUTER_AUTH_URL)?;
    auth_url
        .query_pairs_mut()
        .append_pair("callback_url", &callback_url)
        .append_pair("code_challenge", &pkce.challenge)
        .append_pair("code_challenge_method", "S256");

    println!(
        "\nOpen this URL to sign in with OpenRouter:\n  {}\n",
        auth_url
    );
    if open_browser {
        let _ = try_open_browser(auth_url.as_str());
    }

    let code =
        race_callback_or_manual_paste(server, "OpenRouter", None, Duration::from_secs(300)).await?;

    let client = Client::builder().timeout(Duration::from_secs(30)).build()?;

    let resp = client
        .post(OPENROUTER_KEYS_URL)
        .header("Accept", "application/json")
        .json(&json!({
            "code": code,
            "code_verifier": pkce.verifier,
            "code_challenge_method": "S256"
        }))
        .send()
        .await
        .context("failed exchanging OpenRouter authorization code")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("OpenRouter key exchange failed ({status}): {body}");
    }

    let val: Value = resp.json().await?;
    let key = val
        .get("key")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .context("OpenRouter OAuth response missing `key`")?
        .to_string();

    Ok(StoredCredential::ApiKey {
        api_key: key,
        base_url: Some("https://openrouter.ai/api/v1".to_string()),
    })
}
