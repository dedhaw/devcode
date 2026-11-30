use std::process::Stdio;

use base64::{
    engine::general_purpose::{STANDARD_NO_PAD, URL_SAFE_NO_PAD},
    Engine as _,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use url::Url;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct PkcePair {
    pub verifier: String,
    pub challenge: String,
    pub state: String,
}

/// Generates an RFC 7636 S256 PKCE code_verifier, SHA-256 code_challenge, and CSRF state token.
#[must_use]
pub fn generate_pkce() -> PkcePair {
    let mut raw_verifier = [0u8; 32];
    raw_verifier[..16].copy_from_slice(Uuid::new_v4().as_bytes());
    raw_verifier[16..].copy_from_slice(Uuid::new_v4().as_bytes());

    let verifier = URL_SAFE_NO_PAD.encode(raw_verifier);
    let digest = Sha256::digest(verifier.as_bytes());
    let challenge = URL_SAFE_NO_PAD.encode(digest);
    let state = format!(
        "{}{}",
        Uuid::new_v4().simple(),
        &Uuid::new_v4().simple().to_string()[..8]
    );

    PkcePair {
        verifier,
        challenge,
        state,
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedAuthInput {
    pub code: Option<String>,
    pub state: Option<String>,
}

/// Parses manual user paste during OAuth login:
/// - Full redirect URL (`http://localhost:1455/auth/callback?code=...&state=...`)
/// - `code#state` copy-code format
/// - Query string (`code=...&state=...`)
/// - Raw authorization code
#[must_use]
pub fn parse_authorization_input(input: &str) -> ParsedAuthInput {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return ParsedAuthInput::default();
    }

    if let Ok(parsed_url) = Url::parse(trimmed) {
        let mut out = ParsedAuthInput::default();
        for (k, v) in parsed_url.query_pairs() {
            if k == "code" && !v.is_empty() {
                out.code = Some(v.into_owned());
            } else if k == "state" && !v.is_empty() {
                out.state = Some(v.into_owned());
            }
        }
        if out.code.is_some() {
            return out;
        }
    }

    if let Some((code, state)) = trimmed.split_once('#') {
        return ParsedAuthInput {
            code: (!code.is_empty()).then(|| code.to_string()),
            state: (!state.is_empty()).then(|| state.to_string()),
        };
    }

    if trimmed.contains("code=") {
        let dummy = format!("http://localhost/?{}", trimmed.trim_start_matches('?'));
        if let Ok(parsed_url) = Url::parse(&dummy) {
            let mut out = ParsedAuthInput::default();
            for (k, v) in parsed_url.query_pairs() {
                if k == "code" && !v.is_empty() {
                    out.code = Some(v.into_owned());
                } else if k == "state" && !v.is_empty() {
                    out.state = Some(v.into_owned());
                }
            }
            return out;
        }
    }

    ParsedAuthInput {
        code: Some(trimmed.to_string()),
        state: None,
    }
}

/// Decodes the payload segment of a JWT (without signature verification—used strictly locally
/// to read `https://api.openai.com/auth` -> `chatgpt_account_id` on OpenAI Codex OAuth tokens).
#[must_use]
pub fn decode_jwt_payload(jwt: &str) -> Option<Value> {
    let mut parts = jwt.split('.');
    let _header = parts.next()?;
    let payload_b64 = parts.next()?;
    let _sig = parts.next()?;

    let decoded = URL_SAFE_NO_PAD
        .decode(payload_b64)
        .or_else(|_| STANDARD_NO_PAD.decode(payload_b64.trim_end_matches('=')))
        .ok()?;
    serde_json::from_slice(&decoded).ok()
}

/// Extracts `chatgpt_account_id` from an OpenAI Codex OAuth JWT access token.
#[must_use]
pub fn extract_chatgpt_account_id(access_token: &str) -> Option<String> {
    let payload = decode_jwt_payload(access_token)?;
    payload
        .get("https://api.openai.com/auth")
        .and_then(|claim| claim.get("chatgpt_account_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

/// Best-effort browser launcher (`open` on macOS, `xdg-open` on Linux).
pub fn try_open_browser(url: &str) -> bool {
    let opener = if cfg!(target_os = "macos") {
        "/usr/bin/open"
    } else if cfg!(target_os = "linux") {
        "xdg-open"
    } else {
        return false;
    };

    std::process::Command::new(opener)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn pkce_s256_vector_is_valid() {
        let pair = generate_pkce();
        assert!(pair.verifier.len() >= 43);
        let expected = URL_SAFE_NO_PAD.encode(Sha256::digest(pair.verifier.as_bytes()));
        assert_eq!(pair.challenge, expected);
    }

    #[test]
    fn parses_redirect_urls_and_code_hash_state() {
        let u = parse_authorization_input(
            "http://localhost:1455/auth/callback?code=ac_123&state=st_456",
        );
        assert_eq!(u.code.as_deref(), Some("ac_123"));
        assert_eq!(u.state.as_deref(), Some("st_456"));

        let cs = parse_authorization_input("code_abc#state_xyz");
        assert_eq!(cs.code.as_deref(), Some("code_abc"));
        assert_eq!(cs.state.as_deref(), Some("state_xyz"));
    }

    #[test]
    fn extracts_chatgpt_account_id_from_jwt() {
        let hdr = URL_SAFE_NO_PAD.encode(br#"{"alg":"RS256"}"#);
        let body = URL_SAFE_NO_PAD.encode(
            json!({
                "https://api.openai.com/auth": {
                    "chatgpt_account_id": "acct_test_99"
                }
            })
            .to_string()
            .as_bytes(),
        );
        let fake_jwt = format!("{hdr}.{body}.sig");
        assert_eq!(
            extract_chatgpt_account_id(&fake_jwt).as_deref(),
            Some("acct_test_99")
        );
    }
}
