use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use chrono::Utc;
use devcode_core::config::DevcodeConfig;
use serde::{Deserialize, Serialize};

const KEYCHAIN_SERVICE: &str = "ai.sageox.devcode";
const KEYCHAIN_ACCOUNT: &str = "credentials-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderId {
    OpenaiCodex,
    Copilot,
    Openrouter,
    Meta,
    Anthropic,
    Openai,
    Gemini,
    OllamaCloud,
    ClaudeCli,
    CodexCli,
    GeminiCli,
}

impl ProviderId {
    pub const ALL: &'static [Self] = &[
        Self::OpenaiCodex,
        Self::Copilot,
        Self::Openrouter,
        Self::Meta,
        Self::Anthropic,
        Self::Openai,
        Self::Gemini,
        Self::OllamaCloud,
        Self::ClaudeCli,
        Self::CodexCli,
        Self::GeminiCli,
    ];

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenaiCodex => "openai-codex",
            Self::Copilot => "copilot",
            Self::Openrouter => "openrouter",
            Self::Meta => "meta",
            Self::Anthropic => "anthropic",
            Self::Openai => "openai",
            Self::Gemini => "gemini",
            Self::OllamaCloud => "ollama-cloud",
            Self::ClaudeCli => "claude-cli",
            Self::CodexCli => "codex-cli",
            Self::GeminiCli => "gemini-cli",
        }
    }

    #[must_use]
    pub fn display_name(self) -> &'static str {
        match self {
            Self::OpenaiCodex => "OpenAI Codex (ChatGPT Plus/Pro OAuth)",
            Self::Copilot => "GitHub Copilot (OAuth Subscription)",
            Self::Openrouter => "OpenRouter (PKCE OAuth / API Key)",
            Self::Meta => "Meta Muse Subscription (Device OAuth)",
            Self::Anthropic => "Anthropic API (Console Key)",
            Self::Openai => "OpenAI Platform API (API Key)",
            Self::Gemini => "Google Gemini AI Studio (API Key)",
            Self::OllamaCloud => "Ollama Cloud (Pro/Max API Key)",
            Self::ClaudeCli => "Claude Code Official CLI (Pro/Max Subscription)",
            Self::CodexCli => "Codex Official CLI (ChatGPT Subscription)",
            Self::GeminiCli => "Gemini Official CLI (Google Subscription)",
        }
    }

    #[must_use]
    pub fn env_var_candidates(self) -> &'static [&'static str] {
        match self {
            Self::OpenaiCodex => &["OPENAI_CODEX_ACCESS_TOKEN"],
            Self::Copilot => &["GITHUB_COPILOT_OAUTH_TOKEN"],
            Self::Openrouter => &["OPENROUTER_API_KEY"],
            Self::Meta => &["META_API_KEY"],
            Self::Anthropic => &["ANTHROPIC_API_KEY"],
            Self::Openai => &["OPENAI_API_KEY"],
            Self::Gemini => &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
            Self::OllamaCloud => &["OLLAMA_API_KEY"],
            Self::ClaudeCli | Self::CodexCli | Self::GeminiCli => &[],
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai-codex" | "chatgpt" | "codex-oauth" => Some(Self::OpenaiCodex),
            "copilot" | "github-copilot" | "gh-copilot" => Some(Self::Copilot),
            "openrouter" | "or" => Some(Self::Openrouter),
            "meta" | "muse" => Some(Self::Meta),
            "anthropic" | "anthropic-api" => Some(Self::Anthropic),
            "openai" | "openai-api" => Some(Self::Openai),
            "gemini" | "gemini-api" | "google" => Some(Self::Gemini),
            "ollama-cloud" | "ollama" => Some(Self::OllamaCloud),
            "claude-cli" | "claude" | "claude-code" => Some(Self::ClaudeCli),
            "codex-cli" | "codex" => Some(Self::CodexCli),
            "gemini-cli" => Some(Self::GeminiCli),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StoredCredential {
    OAuth {
        access_token: String,
        #[serde(default)]
        refresh_token: String,
        /// Unix epoch milliseconds when `access_token` expires (`None` = non-expiring).
        #[serde(default)]
        expires_at_ms: Option<i64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        account_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        enterprise_domain: Option<String>,
        /// Optional cached derived session token (used for GitHub Copilot short-lived bearer).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cached_session_token: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cached_session_expires_ms: Option<i64>,
    },
    ApiKey {
        api_key: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        base_url: Option<String>,
    },
}

impl StoredCredential {
    #[must_use]
    pub fn primary_secret(&self) -> &str {
        match self {
            Self::OAuth { access_token, .. } => access_token,
            Self::ApiKey { api_key, .. } => api_key,
        }
    }

    #[must_use]
    pub fn masked_preview(&self) -> String {
        mask_secret(self.primary_secret())
    }

    /// Returns true if an OAuth credential is within `skew_ms` of expiring.
    #[must_use]
    pub fn needs_refresh(&self, skew_ms: i64) -> bool {
        match self {
            Self::OAuth {
                expires_at_ms: Some(exp),
                ..
            } => Utc::now().timestamp_millis() + skew_ms >= *exp,
            _ => false,
        }
    }
}

#[must_use]
pub fn mask_secret(secret: &str) -> String {
    let chars: Vec<char> = secret.chars().collect();
    if chars.len() <= 8 {
        return "****".to_string();
    }
    let prefix: String = chars[..4].iter().collect();
    let suffix: String = chars[chars.len() - 4..].iter().collect();
    format!("{prefix}****...{suffix}")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum StorageBackend {
    #[default]
    File,
    Keychain,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AuthFilePayload {
    #[serde(default)]
    pub credentials: BTreeMap<String, StoredCredential>,
    /// Legacy v0.1 fields migrated transparently on read
    #[serde(default, skip_serializing)]
    github_oauth_token: Option<String>,
    #[serde(default, skip_serializing)]
    openrouter_api_key: Option<String>,
    #[serde(default, skip_serializing)]
    openai_api_key: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CredentialVault {
    pub backend: StorageBackend,
    pub payload: AuthFilePayload,
}

impl CredentialVault {
    #[must_use]
    pub fn file_path() -> PathBuf {
        DevcodeConfig::config_dir().join("auth.json")
    }

    /// Loads credentials from macOS Keychain if present (or requested), otherwise `~/.config/devcode/auth.json`.
    pub fn load() -> Result<Self> {
        if cfg!(target_os = "macos") {
            if let Some(raw) = keychain_read() {
                if let Ok(mut payload) = serde_json::from_str::<AuthFilePayload>(&raw) {
                    migrate_legacy_fields(&mut payload);
                    return Ok(Self {
                        backend: StorageBackend::Keychain,
                        payload,
                    });
                }
            }
        }

        let path = Self::file_path();
        if !path.exists() {
            return Ok(Self {
                backend: StorageBackend::File,
                payload: AuthFilePayload::default(),
            });
        }

        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed reading {}", path.display()))?;
        let mut payload: AuthFilePayload = serde_json::from_str(&raw)
            .with_context(|| format!("malformed JSON in {}", path.display()))?;
        migrate_legacy_fields(&mut payload);

        Ok(Self {
            backend: StorageBackend::File,
            payload,
        })
    }

    pub fn save(&self) -> Result<()> {
        let serialized = serde_json::to_string_pretty(&self.payload)?;
        match self.backend {
            StorageBackend::Keychain if cfg!(target_os = "macos") => {
                keychain_write(&serialized)?;
                Ok(())
            }
            _ => {
                let path = Self::file_path();
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)?;
                }
                write_private_file_atomically(&path, &serialized)
            }
        }
    }

    #[must_use]
    pub fn get(&self, provider: ProviderId) -> Option<&StoredCredential> {
        self.payload.credentials.get(provider.as_str())
    }

    pub fn set(
        &mut self,
        provider: ProviderId,
        cred: StoredCredential,
        use_keychain: bool,
    ) -> Result<()> {
        if use_keychain && cfg!(target_os = "macos") {
            self.backend = StorageBackend::Keychain;
        }
        self.payload
            .credentials
            .insert(provider.as_str().to_string(), cred);
        self.save()
    }

    pub fn remove(&mut self, provider: ProviderId) -> Result<bool> {
        let existed = self.payload.credentials.remove(provider.as_str()).is_some();
        if existed {
            if self.payload.credentials.is_empty() && self.backend == StorageBackend::Keychain {
                let _ = keychain_delete();
            } else {
                self.save()?;
            }
        }
        Ok(existed)
    }
}

/// Writes `contents` to a sibling temp file created owner-only, then renames
/// it over `path`, so a concurrent reader sees the old or the new file and
/// never a half-written one.
fn write_private_file_atomically(path: &Path, contents: &str) -> Result<()> {
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(format!(".tmp-{}", std::process::id()));
    let tmp = PathBuf::from(tmp_name);

    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let written = opts
        .open(&tmp)
        .and_then(|mut file| {
            file.write_all(contents.as_bytes())?;
            file.sync_all()
        })
        .and_then(|()| fs::rename(&tmp, path));
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written.with_context(|| format!("failed writing {}", path.display()))
}

/// Takes the cross-process advisory lock that serialises OAuth token refresh
/// (refresh tokens rotate, so two sessions must not both spend the same one).
/// Blocks until the lock is free; it is released when the file is dropped.
/// `None` means locking is unavailable and the caller proceeds without it.
pub(crate) fn lock_for_refresh() -> Option<fs::File> {
    let path = CredentialVault::file_path().with_extension("lock");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).ok()?;
    }
    let file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .ok()?;
    file.lock().ok()?;
    Some(file)
}

fn migrate_legacy_fields(payload: &mut AuthFilePayload) {
    if let Some(tok) = payload.github_oauth_token.take() {
        payload
            .credentials
            .entry(ProviderId::Copilot.as_str().to_string())
            .or_insert(StoredCredential::OAuth {
                access_token: tok,
                refresh_token: String::new(),
                expires_at_ms: None,
                account_id: None,
                enterprise_domain: None,
                cached_session_token: None,
                cached_session_expires_ms: None,
            });
    }
    if let Some(key) = payload.openrouter_api_key.take() {
        payload
            .credentials
            .entry(ProviderId::Openrouter.as_str().to_string())
            .or_insert(StoredCredential::ApiKey {
                api_key: key,
                base_url: None,
            });
    }
    if let Some(key) = payload.openai_api_key.take() {
        payload
            .credentials
            .entry(ProviderId::Openai.as_str().to_string())
            .or_insert(StoredCredential::ApiKey {
                api_key: key,
                base_url: None,
            });
    }
}

fn keychain_read() -> Option<String> {
    let out = Command::new("/usr/bin/security")
        .args([
            "find-generic-password",
            "-s",
            KEYCHAIN_SERVICE,
            "-a",
            KEYCHAIN_ACCOUNT,
            "-w",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn keychain_write(secret_json: &str) -> Result<()> {
    let status = Command::new("/usr/bin/security")
        .args([
            "add-generic-password",
            "-U",
            "-s",
            KEYCHAIN_SERVICE,
            "-a",
            KEYCHAIN_ACCOUNT,
            "-w",
            secret_json,
        ])
        .status()
        .context("failed invoking macOS `security` CLI for Keychain storage")?;
    if !status.success() {
        anyhow::bail!("macOS Keychain write exited with {status}");
    }
    Ok(())
}

fn keychain_delete() -> Result<()> {
    let _ = Command::new("/usr/bin/security")
        .args([
            "delete-generic-password",
            "-s",
            KEYCHAIN_SERVICE,
            "-a",
            KEYCHAIN_ACCOUNT,
        ])
        .status();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrates_v0_1_auth_json_cleanly() {
        let raw = r#"{"github_oauth_token":"gho_legacy1234567890"}"#;
        let mut parsed: AuthFilePayload = serde_json::from_str(raw).unwrap();
        migrate_legacy_fields(&mut parsed);
        let cred = parsed.credentials.get("copilot").unwrap();
        assert_eq!(cred.primary_secret(), "gho_legacy1234567890");
        assert_eq!(cred.masked_preview(), "gho_****...7890");
    }

    #[test]
    fn atomic_write_replaces_the_file_and_leaves_no_temp_file() {
        let dir = std::env::temp_dir().join(format!("devcode-store-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("auth.json");

        write_private_file_atomically(&path, "{\"credentials\":{}}").unwrap();
        write_private_file_atomically(&path, "{\"credentials\":{\"a\":1}}").unwrap();

        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "{\"credentials\":{\"a\":1}}"
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        fs::remove_dir_all(&dir).unwrap();
    }
}
