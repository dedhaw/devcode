pub mod callback_server;
pub mod codex_oauth;
pub mod copilot_oauth;
pub mod meta_oauth;
pub mod openrouter_oauth;
pub mod pkce;
pub mod store;

use std::io::{self, Write};
use std::process::Command;
use std::sync::Mutex;

use anyhow::{Context, Result};
use chrono::Utc;
use serde::Serialize;

use crate::auth::{
    codex_oauth::{login_codex_browser, login_codex_device_code, refresh_codex_credential},
    copilot_oauth::{exchange_copilot_session_token, login_github_copilot},
    meta_oauth::{login_meta_device_code, mint_meta_api_key},
    openrouter_oauth::login_openrouter_pkce,
    store::{
        lock_for_refresh, mask_secret, CredentialVault, ProviderId, StorageBackend,
        StoredCredential,
    },
};
use crate::cli_bridge::{CliBridgeProvider, CliSubscriptionKind};

const REFRESH_SKEW_MS: i64 = 5 * 60 * 1000;

/// Copilot session minted from an env-supplied GitHub token, kept for its
/// lifetime: (GitHub token, session token, session expiry in ms).
static COPILOT_ENV_SESSION: Mutex<Option<(String, String, i64)>> = Mutex::new(None);

/// A GitHub OAuth token is not accepted by the Copilot API; it has to be
/// exchanged for a short-lived session token first.
async fn copilot_env_session(github_token: &str) -> Result<(String, i64)> {
    let now_ms = Utc::now().timestamp_millis();
    let cached = COPILOT_ENV_SESSION
        .lock()
        .ok()
        .and_then(|slot| slot.clone());
    if let Some((token, session, expires_ms)) = cached {
        if token == github_token && now_ms + 60_000 < expires_ms {
            return Ok((session, expires_ms));
        }
    }
    let (session, expires_ms) = exchange_copilot_session_token(github_token, None).await?;
    if let Ok(mut slot) = COPILOT_ENV_SESSION.lock() {
        *slot = Some((github_token.to_string(), session.clone(), expires_ms));
    }
    Ok((session, expires_ms))
}

/// Refreshes an expiring OAuth credential under the cross-process refresh
/// lock. Another session may have refreshed while this one waited for the
/// lock, so the vault is re-read first; and if the refresh call fails while
/// the current token is still inside its lifetime, that token is used.
async fn refresh_expiring_credential(
    provider: ProviderId,
    source_label: &str,
) -> Result<(StoredCredential, String)> {
    let _lock = tokio::task::spawn_blocking(lock_for_refresh)
        .await
        .ok()
        .flatten();
    let mut vault = CredentialVault::load()?;
    let current = vault
        .get(provider)
        .cloned()
        .with_context(|| format!("`{}` credentials were removed", provider.as_str()))?;
    if !current.needs_refresh(REFRESH_SKEW_MS) {
        return Ok((current, format!("{source_label} (refreshed)")));
    }
    let StoredCredential::OAuth { refresh_token, .. } = &current else {
        return Ok((current, source_label.to_string()));
    };

    let refreshed = if provider == ProviderId::Meta {
        mint_meta_api_key(refresh_token).await
    } else {
        refresh_codex_credential(refresh_token).await
    };
    match refreshed {
        Ok(fresh) => {
            let use_kc = vault.backend == StorageBackend::Keychain;
            vault.set(provider, fresh.clone(), use_kc)?;
            Ok((fresh, format!("{source_label} (refreshed)")))
        }
        Err(_) if !current.needs_refresh(0) => Ok((
            current,
            format!("{source_label} (refresh failed; current token still valid)"),
        )),
        Err(err) => Err(err),
    }
}

#[derive(Debug, Clone, Default)]
pub struct LoginOptions {
    pub api_key: Option<String>,
    pub prompt_api_key: bool,
    pub no_browser: bool,
    pub device_code: bool,
    pub use_keychain: bool,
    pub enterprise_domain: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadinessState {
    Ready,
    NotConfigured,
    ExpiredOrInvalid,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderAuthStatus {
    pub provider: String,
    pub display_name: String,
    pub state: ReadinessState,
    pub source: String,
    pub detail: String,
    pub expires_in_minutes: Option<i64>,
}

/// Interactive or flag-driven sign-in across OAuth subscriptions, API keys, and official CLIs.
pub async fn login_provider(provider: ProviderId, opts: &LoginOptions) -> Result<String> {
    // 1. Explicit `--api-key` or pure API-key providers
    let force_api_key = opts.api_key.is_some()
        || opts.prompt_api_key
        || matches!(
            provider,
            ProviderId::Anthropic
                | ProviderId::Openai
                | ProviderId::Gemini
                | ProviderId::OllamaCloud
        );

    if force_api_key {
        let key = match &opts.api_key {
            Some(k) if !k.trim().is_empty() => k.trim().to_string(),
            _ => prompt_secret_line(&format!(
                "Enter API key for {} ({}): ",
                provider.display_name(),
                provider.as_str()
            ))?,
        };
        let mut vault = CredentialVault::load()?;
        let preview = mask_secret(&key);
        vault.set(
            provider,
            StoredCredential::ApiKey {
                api_key: key,
                base_url: None,
            },
            opts.use_keychain,
        )?;
        let loc = match vault.backend {
            StorageBackend::Keychain => "macOS Keychain".to_string(),
            StorageBackend::File => CredentialVault::file_path().display().to_string(),
        };
        return Ok(format!(
            "Saved API key ({preview}) for `{}` in {loc}.",
            provider.as_str()
        ));
    }

    // 2. Official Subscription CLI bridges (compliant delegation—never scrapes consumer OAuth tokens)
    match provider {
        ProviderId::ClaudeCli => {
            return run_official_cli_login("claude", &["login"], "Claude Code subscription CLI");
        }
        ProviderId::CodexCli => {
            return run_official_cli_login("codex", &["login"], "OpenAI Codex official CLI");
        }
        ProviderId::GeminiCli => {
            return Ok(
                "Gemini consumer subscriptions are bound to the official `gemini` CLI (Google ToS).\n\
Run `gemini` once in an interactive terminal to sign in with your Google account, or run `devcode auth login gemini --api-key` to use a Google AI Studio API key."
                    .to_string(),
            );
        }
        _ => {}
    }

    // 3. Native OAuth Subscription Flows
    let open_browser = !opts.no_browser;
    let cred = match provider {
        ProviderId::OpenaiCodex => {
            if opts.device_code || opts.no_browser {
                login_codex_device_code().await?
            } else {
                login_codex_browser(open_browser).await?
            }
        }
        ProviderId::Copilot => {
            login_github_copilot(opts.enterprise_domain.as_deref(), open_browser).await?
        }
        ProviderId::Openrouter => login_openrouter_pkce(open_browser).await?,
        ProviderId::Meta => login_meta_device_code(open_browser).await?,
        _ => unreachable!(),
    };

    let preview = cred.masked_preview();
    let mut vault = CredentialVault::load()?;
    vault.set(provider, cred, opts.use_keychain)?;
    let loc = match vault.backend {
        StorageBackend::Keychain => "macOS Keychain".to_string(),
        StorageBackend::File => CredentialVault::file_path().display().to_string(),
    };

    Ok(format!(
        "Authenticated `{}` ({preview}) and stored credentials in {loc}.",
        provider.as_str()
    ))
}

pub fn logout_provider(provider: ProviderId) -> Result<String> {
    if matches!(
        provider,
        ProviderId::ClaudeCli | ProviderId::CodexCli | ProviderId::GeminiCli
    ) {
        return Ok(format!(
            "`{}` uses its official CLI session. Run `{} logout` directly if you want to sign out globally.",
            provider.as_str(),
            provider.as_str().trim_end_matches("-cli")
        ));
    }

    let mut vault = CredentialVault::load()?;
    if vault.remove(provider)? {
        Ok(format!(
            "Removed stored credentials for `{}`.",
            provider.as_str()
        ))
    } else {
        Ok(format!(
            "No stored credentials found for `{}` (environment variables, if set, are untouched).",
            provider.as_str()
        ))
    }
}

/// Resolves a ready-to-use credential for `provider` (checking env vars first, then `CredentialVault`,
/// automatically refreshing expiring OAuth tokens when `allow_refresh` is true).
pub async fn resolve_fresh_credential(
    provider: ProviderId,
    allow_refresh: bool,
) -> Result<Option<(StoredCredential, String)>> {
    // 1. Environment variable override
    for &env_key in provider.env_var_candidates() {
        if let Ok(val) = std::env::var(env_key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                let cred = if provider == ProviderId::Copilot {
                    let session = if allow_refresh {
                        Some(copilot_env_session(trimmed).await?)
                    } else {
                        None
                    };
                    StoredCredential::OAuth {
                        access_token: trimmed.to_string(),
                        refresh_token: String::new(),
                        expires_at_ms: None,
                        account_id: None,
                        enterprise_domain: None,
                        cached_session_token: session.as_ref().map(|(tok, _)| tok.clone()),
                        cached_session_expires_ms: session.map(|(_, exp)| exp),
                    }
                } else {
                    StoredCredential::ApiKey {
                        api_key: trimmed.to_string(),
                        base_url: None,
                    }
                };
                return Ok(Some((cred, format!("env:{env_key}"))));
            }
        }
    }

    // 2. Stored Vault credential (+ automatic OAuth refresh)
    let mut vault = CredentialVault::load()?;
    let Some(existing) = vault.get(provider).cloned() else {
        return Ok(None);
    };
    let source_label = match vault.backend {
        StorageBackend::Keychain => "keychain".to_string(),
        StorageBackend::File => "auth.json".to_string(),
    };

    match (&existing, provider) {
        (StoredCredential::OAuth { refresh_token, .. }, ProviderId::OpenaiCodex)
            if existing.needs_refresh(REFRESH_SKEW_MS) =>
        {
            if !allow_refresh || refresh_token.is_empty() {
                anyhow::bail!("OpenAI Codex OAuth token is expired");
            }
            Ok(Some(
                refresh_expiring_credential(provider, &source_label).await?,
            ))
        }
        (StoredCredential::OAuth { refresh_token, .. }, ProviderId::Meta)
            if existing.needs_refresh(REFRESH_SKEW_MS) =>
        {
            if !allow_refresh || refresh_token.is_empty() {
                anyhow::bail!("Meta Muse API key is expired");
            }
            Ok(Some(
                refresh_expiring_credential(provider, &source_label).await?,
            ))
        }
        (
            StoredCredential::OAuth {
                access_token,
                enterprise_domain,
                cached_session_token,
                cached_session_expires_ms,
                ..
            },
            ProviderId::Copilot,
        ) => {
            let now_ms = Utc::now().timestamp_millis();
            let session_valid = cached_session_token.is_some()
                && cached_session_expires_ms.is_some_and(|exp| now_ms + 60_000 < exp);
            if session_valid || !allow_refresh {
                return Ok(Some((existing, source_label)));
            }
            let (sess_tok, sess_exp) =
                exchange_copilot_session_token(access_token, enterprise_domain.as_deref()).await?;
            let updated = StoredCredential::OAuth {
                access_token: access_token.clone(),
                refresh_token: String::new(),
                expires_at_ms: None,
                account_id: None,
                enterprise_domain: enterprise_domain.clone(),
                cached_session_token: Some(sess_tok),
                cached_session_expires_ms: Some(sess_exp),
            };
            let use_kc = vault.backend == StorageBackend::Keychain;
            vault.set(provider, updated.clone(), use_kc)?;
            Ok(Some((updated, format!("{source_label} (session cached)"))))
        }
        _ => Ok(Some((existing, source_label))),
    }
}

/// Inspects readiness across all supported OAuth providers, API keys, and Subscription CLIs.
pub async fn inspect_all_providers(allow_refresh: bool) -> Vec<ProviderAuthStatus> {
    let mut statuses = Vec::new();
    for &provider in ProviderId::ALL {
        statuses.push(check_single_provider(provider, allow_refresh).await);
    }
    statuses
}

pub async fn check_single_provider(
    provider: ProviderId,
    allow_refresh: bool,
) -> ProviderAuthStatus {
    if let Some(cli_kind) = match provider {
        ProviderId::ClaudeCli => Some(CliSubscriptionKind::ClaudeCode),
        ProviderId::CodexCli => Some(CliSubscriptionKind::CodexCli),
        ProviderId::GeminiCli => Some(CliSubscriptionKind::GeminiCli),
        _ => None,
    } {
        return match CliBridgeProvider::detect(cli_kind, None) {
            Some(bridge) => ProviderAuthStatus {
                provider: provider.as_str().to_string(),
                display_name: provider.display_name().to_string(),
                state: ReadinessState::Ready,
                source: "cli-binary".to_string(),
                detail: bridge.binary_path.display().to_string(),
                expires_in_minutes: None,
            },
            None => ProviderAuthStatus {
                provider: provider.as_str().to_string(),
                display_name: provider.display_name().to_string(),
                state: ReadinessState::NotConfigured,
                source: "none".to_string(),
                detail: format!("`{}` not found on PATH", cli_kind.binary_name()),
                expires_in_minutes: None,
            },
        };
    }

    match resolve_fresh_credential(provider, allow_refresh).await {
        Ok(Some((cred, source))) => {
            let expires_in_minutes = match &cred {
                StoredCredential::OAuth {
                    expires_at_ms: Some(exp),
                    ..
                } => Some((*exp - Utc::now().timestamp_millis()) / 60_000),
                _ => None,
            };
            let expired = expires_in_minutes.is_some_and(|m| m <= 0);
            ProviderAuthStatus {
                provider: provider.as_str().to_string(),
                display_name: provider.display_name().to_string(),
                state: if expired {
                    ReadinessState::ExpiredOrInvalid
                } else {
                    ReadinessState::Ready
                },
                source,
                detail: cred.masked_preview(),
                expires_in_minutes,
            }
        }
        Ok(None) => ProviderAuthStatus {
            provider: provider.as_str().to_string(),
            display_name: provider.display_name().to_string(),
            state: ReadinessState::NotConfigured,
            source: "none".to_string(),
            detail: "not logged in".to_string(),
            expires_in_minutes: None,
        },
        Err(err) => ProviderAuthStatus {
            provider: provider.as_str().to_string(),
            display_name: provider.display_name().to_string(),
            state: ReadinessState::ExpiredOrInvalid,
            source: "vault".to_string(),
            detail: err.to_string(),
            expires_in_minutes: None,
        },
    }
}

fn prompt_secret_line(prompt: &str) -> Result<String> {
    print!("{prompt}");
    io::stdout().flush()?;
    // Not a direct stdin read: an earlier browser login may have left a reader
    // thread holding the next line.
    let buf = callback_server::read_stdin_line()?;
    let trimmed = buf.trim().to_string();
    if trimmed.is_empty() {
        anyhow::bail!("empty API key aborted");
    }
    Ok(trimmed)
}

fn run_official_cli_login(bin: &str, args: &[&str], label: &str) -> Result<String> {
    let status = Command::new(bin)
        .args(args)
        .status()
        .with_context(|| format!("`{bin}` is not installed or not on PATH"))?;
    if !status.success() {
        anyhow::bail!("{label} login exited with {status}");
    }
    Ok(format!("Completed {label} authentication."))
}
