use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use url::Url;

use crate::auth::pkce::{parse_authorization_input, ParsedAuthInput};

/// How long one browser connection may take to send its request line. Browsers
/// open idle preconnect sockets that never send anything.
const CONNECTION_READ_TIMEOUT: Duration = if cfg!(test) {
    Duration::from_millis(300)
} else {
    Duration::from_secs(5)
};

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
        // Each connection is read on its own task so an idle or reset socket
        // neither blocks nor aborts the real redirect.
        let (ready_tx, mut ready_rx) =
            tokio::sync::mpsc::unbounded_channel::<(TcpStream, String)>();
        let fut = async {
            loop {
                let (mut stream, req_text) = tokio::select! {
                    accepted = self.listener.accept() => {
                        match accepted {
                            Ok((mut stream, _)) => {
                                let ready_tx = ready_tx.clone();
                                tokio::spawn(async move {
                                    let mut buf = vec![0u8; 4096];
                                    let read = tokio::time::timeout(
                                        CONNECTION_READ_TIMEOUT,
                                        stream.read(&mut buf),
                                    )
                                    .await;
                                    if let Ok(Ok(n)) = read {
                                        if n > 0 {
                                            let text = String::from_utf8_lossy(&buf[..n]).into_owned();
                                            let _ = ready_tx.send((stream, text));
                                        }
                                    }
                                });
                            }
                            Err(_) => tokio::time::sleep(Duration::from_millis(50)).await,
                        }
                        continue;
                    }
                    Some(ready) = ready_rx.recv() => ready,
                };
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

/// Receiver for a reader thread that is still blocked on stdin after a login
/// finished through the browser. A blocking stdin read cannot be cancelled, so
/// the thread is kept and its line handed to whoever reads stdin next.
static PENDING_STDIN_LINE: Mutex<Option<Receiver<String>>> = Mutex::new(None);

fn take_pending_stdin_line() -> Option<Receiver<String>> {
    PENDING_STDIN_LINE
        .lock()
        .ok()
        .and_then(|mut slot| slot.take())
}

/// Reads one line from stdin on a plain thread (not tokio's blocking pool, so
/// it cannot hold up runtime shutdown). Nothing is sent on EOF.
fn spawn_stdin_line_reader() -> Receiver<String> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        if matches!(std::io::stdin().read_line(&mut line), Ok(n) if n > 0) {
            let _ = tx.send(line);
        }
    });
    rx
}

/// Reads one line from stdin, first collecting any line already claimed by a
/// login prompt that was answered in the browser instead. Interactive prompts
/// that follow `devcode auth login` flows should read through this, otherwise
/// their first line is consumed by that leftover reader.
pub fn read_stdin_line() -> std::io::Result<String> {
    if let Some(line) = take_pending_stdin_line().and_then(|rx| rx.recv().ok()) {
        return Ok(line);
    }
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    Ok(line)
}

/// Cancellable wait for a pasted line; parks the reader thread for reuse when
/// dropped before a line arrived.
struct PasteReader(Option<Receiver<String>>);

impl PasteReader {
    fn new() -> Self {
        Self(Some(
            take_pending_stdin_line().unwrap_or_else(spawn_stdin_line_reader),
        ))
    }

    /// Next non-blank line, or `None` once stdin is closed. Blank lines and
    /// EOF are not an answer: the browser callback may still arrive.
    async fn next_line(&mut self) -> Option<String> {
        loop {
            match self.0.as_ref()?.try_recv() {
                Ok(line) if !line.trim().is_empty() => {
                    self.0 = None;
                    return Some(line);
                }
                Ok(_) => self.0 = Some(spawn_stdin_line_reader()),
                Err(TryRecvError::Empty) => tokio::time::sleep(Duration::from_millis(100)).await,
                Err(TryRecvError::Disconnected) => {
                    self.0 = None;
                    return None;
                }
            }
        }
    }
}

impl Drop for PasteReader {
    fn drop(&mut self) {
        if let (Some(rx), Ok(mut slot)) = (self.0.take(), PENDING_STDIN_LINE.lock()) {
            *slot = Some(rx);
        }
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

    let mut paste = PasteReader::new();

    match server {
        Some(srv) => {
            let pasted = async {
                match paste.next_line().await {
                    Some(line) => line,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                cb_res = srv.wait_for_code(provider_label, expected_state, timeout) => {
                    cb_res
                }
                raw = pasted => validate_manual_input(&raw, expected_state),
            }
        }
        None => {
            let raw = tokio::time::timeout(timeout, paste.next_line())
                .await
                .context("login timed out waiting for pasted code")?
                .context("stdin closed before an authorization code was pasted")?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn idle_and_reset_connections_do_not_block_the_real_redirect() {
        let server = LoopbackCallbackServer::bind(0, "/callback", "localhost", false)
            .await
            .unwrap();
        let port = server.port;
        let wait = tokio::spawn(async move {
            server
                .wait_for_code("Test", Some("s1"), Duration::from_secs(10))
                .await
        });

        // A preconnect socket that never sends, and one that closes at once.
        let _idle = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        drop(TcpStream::connect(("127.0.0.1", port)).await.unwrap());

        let mut real = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        real.write_all(b"GET /callback?code=abc123&state=s1 HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .unwrap();

        let code = tokio::time::timeout(Duration::from_secs(2), wait)
            .await
            .expect("redirect was held up by the idle connection")
            .unwrap()
            .unwrap();
        assert_eq!(code, "abc123");
    }
}
