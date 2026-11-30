use std::time::Duration;

use anyhow::{Context, Result};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use url::Url;

use crate::auth::pkce::{parse_authorization_input, ParsedAuthInput};

#[derive(Debug)]
pub struct LoopbackCallbackServer {
    listener: TcpListener,
    pub port: u16,
    pub path: String,
    pub redirect_uri: String,
}

impl LoopbackCallbackServer {
    /// Binds a local loopback listener (`127.0.0.1:<preferred_port>`, falling back to ephemeral port `0`
    /// if `allow_ephemeral_fallback` is true).
    pub async fn bind(
        preferred_port: u16,
        path: &str,
        redirect_host: &str,
        allow_ephemeral_fallback: bool,
    ) -> Result<Self> {
        let listener = match TcpListener::bind(("127.0.0.1", preferred_port)).await {
            Ok(l) => l,
            Err(_) if allow_ephemeral_fallback && preferred_port != 0 => {
                TcpListener::bind(("127.0.0.1", 0))
                    .await
                    .context("failed binding ephemeral OAuth callback port")?
            }
            Err(e) => return Err(e).context("failed binding OAuth callback port"),
        };

        let port = listener.local_addr()?.port();
        let normalized_path = if path.starts_with('/') {
            path.to_string()
        } else {
            format!("/{path}")
        };
        let redirect_uri = format!("http://{redirect_host}:{port}{normalized_path}");

        Ok(Self {
            listener,
            port,
            path: normalized_path,
            redirect_uri,
        })
    }

    /// Waits for a single valid OAuth redirect `GET <path>?code=...` and serves an HTML confirmation page.
    pub async fn wait_for_code(
        self,
        provider_label: &str,
        expected_state: Option<&str>,
        timeout: Duration,
    ) -> Result<String> {
        let fut = async {
            loop {
                let (mut stream, _) = self.listener.accept().await?;
                let mut buf = vec![0u8; 4096];
                let n = stream.read(&mut buf).await?;
                if n == 0 {
                    continue;
                }
                let req_text = String::from_utf8_lossy(&buf[..n]);
                let first_line = req_text.lines().next().unwrap_or("");
                let mut parts = first_line.split_whitespace();
                let method = parts.next().unwrap_or("");
                let target = parts.next().unwrap_or("/");

                if method != "GET" {
                    let _ =
                        write_html_response(&mut stream, 405, "Method Not Allowed", false).await;
                    continue;
                }

                let full = format!("http://localhost{target}");
                let Ok(parsed) = Url::parse(&full) else {
                    let _ = write_html_response(&mut stream, 400, "Malformed callback URL.", false)
                        .await;
                    continue;
                };

                if parsed.path() != self.path {
                    let _ =
                        write_html_response(&mut stream, 404, "Callback path not found.", false)
                            .await;
                    continue;
                }

                let mut code: Option<String> = None;
                let mut state: Option<String> = None;
                let mut err: Option<String> = None;

                for (k, v) in parsed.query_pairs() {
                    match k.as_ref() {
                        "code" => code = Some(v.into_owned()),
                        "state" => state = Some(v.into_owned()),
                        "error" | "error_description" => err = Some(v.into_owned()),
                        _ => {}
                    }
                }

                if let Some(err_msg) = err {
                    let _ = write_html_response(
                        &mut stream,
                        400,
                        &format!("{provider_label} authorization failed: {err_msg}"),
                        false,
                    )
                    .await;
                    anyhow::bail!("{provider_label} authorization failed: {err_msg}");
                }

                if let Some(exp) = expected_state {
                    if state.as_deref() != Some(exp) {
                        let _ = write_html_response(
                            &mut stream,
                            400,
                            "OAuth state mismatch. Please restart login.",
                            false,
                        )
                        .await;
                        anyhow::bail!("OAuth state mismatch in callback");
                    }
                }

                if let Some(c) = code.filter(|s| !s.is_empty()) {
                    let _ = write_html_response(
                        &mut stream,
                        200,
                        &format!("Signed in to {provider_label}. You can close this tab and return to devcode."),
                        true,
                    )
                    .await;
                    return Ok(c);
                }

                let _ = write_html_response(&mut stream, 400, "Missing authorization code.", false)
                    .await;
            }
        };

        tokio::time::timeout(timeout, fut)
            .await
            .context("timed out waiting for OAuth callback")?
    }
}

/// Races the local loopback HTTP callback server against manual stdin paste so both desktop
/// browser redirects and remote SSH / headless sessions work seamlessly.
pub async fn race_callback_or_manual_paste(
    server: Option<LoopbackCallbackServer>,
    provider_label: &str,
    expected_state: Option<&str>,
    timeout: Duration,
) -> Result<String> {
    println!(
        "  (Waiting for browser callback — or paste the redirect URL / code here and press Enter)"
    );

    let mut stdin_lines = BufReader::new(tokio::io::stdin()).lines();

    match server {
        Some(srv) => {
            tokio::select! {
                cb_res = srv.wait_for_code(provider_label, expected_state, timeout) => {
                    cb_res
                }
                line_res = stdin_lines.next_line() => {
                    let raw = line_res?.unwrap_or_default();
                    validate_manual_input(&raw, expected_state)
                }
            }
        }
        None => {
            let raw = tokio::time::timeout(timeout, stdin_lines.next_line())
                .await
                .context("login timed out waiting for pasted code")??
                .unwrap_or_default();
            validate_manual_input(&raw, expected_state)
        }
    }
}

fn validate_manual_input(raw: &str, expected_state: Option<&str>) -> Result<String> {
    let ParsedAuthInput { code, state } = parse_authorization_input(raw);
    if let (Some(exp), Some(actual)) = (expected_state, state.as_deref()) {
        if exp != actual {
            anyhow::bail!("OAuth state mismatch in pasted URL");
        }
    }
    code.filter(|s| !s.is_empty())
        .context("no authorization code found in input")
}

async fn write_html_response(
    stream: &mut tokio::net::TcpStream,
    status: u16,
    message: &str,
    ok: bool,
) -> Result<()> {
    let status_text = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let accent = if ok { "#99c693" } else { "#e0b26b" };
    let heading = if ok {
        "Authentication Complete"
    } else {
        "Authentication Error"
    };
    let body = format!(
        r#"<!DOCTYPE html><html><head><meta charset="utf-8"><title>devcode Auth</title>
<style>body{{margin:0;background:#0b0d0b;color:#e8ede7;font-family:-apple-system,Inter,sans-serif;display:grid;place-items:center;height:100vh}}
.box{{background:#111411;border:1px solid {accent};border-radius:12px;padding:28px 34px;max-width:460px;text-align:center}}
h1{{font-weight:400;font-size:22px;margin:0 0 10px;color:{accent}}}p{{margin:0;color:#98a497;line-height:1.5}}</style></head>
<body><div class="box"><h1>{heading}</h1><p>{msg}</p></div></body></html>"#,
        accent = accent,
        heading = heading,
        msg = message
            .replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    );
    let http = format!(
        "HTTP/1.1 {status} {status_text}\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(http.as_bytes()).await?;
    stream.flush().await?;
    Ok(())
}
