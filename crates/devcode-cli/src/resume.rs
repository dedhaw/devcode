//! `/resume` command: resume a local devcode session or view an ox session.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};
use std::time::{Duration, SystemTime};

use anyhow::{anyhow, Context, Result};
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use devcode_core::session::{list_local_sessions, load_session};
use devcode_router::HybridOrchestrator;

const OX_LIST_TIMEOUT: Duration = Duration::from_secs(10);
const OX_VIEW_TIMEOUT: Duration = Duration::from_secs(20);

#[derive(Debug, Clone)]
pub enum ResumeTarget {
    Devcode(String),
    Ox(String),
}

#[derive(Debug, Clone)]
struct OxSessionEntry {
    name: String,
    date: String,
    time: String,
    status: String,
}

/// Everything the `/resume` picker can offer, gathered before the picker takes the terminal.
#[derive(Debug, Default)]
pub struct SessionLists {
    devcode: Vec<(String, PathBuf, SystemTime)>,
    ox: Vec<OxSessionEntry>,
}

impl SessionLists {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.devcode.is_empty() && self.ox.is_empty()
    }
}

/// Runs a child to completion without blocking the async thread; kills it on timeout or drop.
async fn run_with_timeout(
    program: &Path,
    args: &[&str],
    cwd: &Path,
    limit: Duration,
) -> Result<Output> {
    let child = tokio::process::Command::new(program)
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(limit, child).await {
        Ok(out) => out.with_context(|| format!("failed to run `{}`", program.display())),
        Err(_) => Err(anyhow!(
            "`{} {}` timed out after {}s",
            program.display(),
            args.join(" "),
            limit.as_secs()
        )),
    }
}

fn ox_binary() -> PathBuf {
    devcode_ox::locate_ox_binary().unwrap_or_else(|| PathBuf::from("ox"))
}

async fn list_ox_sessions(repo_root: &Path) -> Vec<OxSessionEntry> {
    let Ok(out) = run_with_timeout(
        &ox_binary(),
        &["session", "list", "--json"],
        repo_root,
        OX_LIST_TIMEOUT,
    )
    .await
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout) else {
        return Vec::new();
    };
    let Some(arr) = v.get("sessions").and_then(|s| s.as_array()) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|s| {
            Some(OxSessionEntry {
                name: s.get("name")?.as_str()?.to_string(),
                date: s
                    .get("date")
                    .and_then(|d| d.as_str())
                    .unwrap_or("")
                    .to_string(),
                time: s
                    .get("time")
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .to_string(),
                status: s
                    .get("status")
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .to_string(),
            })
        })
        .collect()
}

pub async fn load_session_lists(repo_root: &Path) -> SessionLists {
    SessionLists {
        devcode: list_local_sessions(),
        ox: list_ox_sessions(repo_root).await,
    }
}

/// Resume a local devcode session by id: replay messages into orchestrator history.
pub fn resume_devcode(orch: &mut HybridOrchestrator, id: &str) -> Result<String> {
    let sessions = list_local_sessions();
    let path = sessions
        .iter()
        .find(|(sid, _, _)| sid == id || sid.starts_with(id))
        .map(|(_, p, _)| p.clone())
        .ok_or_else(|| anyhow!("No local devcode session matching `{id}`"))?;
    let messages = load_session(&path);
    if messages.is_empty() {
        return Err(anyhow!("Session `{id}` is empty"));
    }
    let system = orch
        .history
        .first()
        .filter(|m| m.role == devcode_core::Role::System)
        .cloned();
    let mut new_history = Vec::new();
    if let Some(sys) = system {
        new_history.push(sys);
    }
    new_history.extend(messages.iter().cloned());
    let turns = messages
        .iter()
        .filter(|m| m.role == devcode_core::Role::User)
        .count();
    orch.history = new_history;
    Ok(format!(
        "Resumed session `{id}` ({turns} turns, {} messages)",
        messages.len()
    ))
}

/// View an ox session transcript (read-only).
pub async fn resume_ox(repo_root: &Path, id: &str) -> Result<String> {
    let out = run_with_timeout(
        &ox_binary(),
        &["session", "view", id, "--text"],
        repo_root,
        OX_VIEW_TIMEOUT,
    )
    .await?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(anyhow!("ox session view failed: {}", stderr.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

/// Tabbed session picker. Returns the chosen target or None if cancelled.
///
/// When `interactive`, the terminal must already be in raw mode and nothing else may be reading
/// key events (call through `ReplDock::run_raw_modal`). Raw mode is left as it was found.
pub fn pick_session(lists: &SessionLists, interactive: bool) -> Option<ResumeTarget> {
    if lists.is_empty() {
        return None;
    }
    if !interactive {
        // Non-interactive fallback: pick the most recent devcode session.
        return lists
            .devcode
            .first()
            .map(|(id, _, _)| ResumeTarget::Devcode(id.clone()))
            .or_else(|| lists.ox.first().map(|s| ResumeTarget::Ox(s.name.clone())));
    }
    run_picker(&lists.devcode, &lists.ox)
}

/// First visible index so that `sel` stays inside a window of `visible` rows out of `total`.
fn window_start(sel: usize, total: usize, visible: usize) -> usize {
    if total <= visible {
        return 0;
    }
    sel.saturating_sub(visible / 2).min(total - visible)
}

fn erase_picker(out: &mut impl Write, printed_lines: usize) {
    if printed_lines > 0 {
        let _ = write!(out, "\x1b[{printed_lines}A");
    }
    let _ = write!(out, "\r\x1b[J");
}

fn run_picker(
    devcode_sessions: &[(String, PathBuf, SystemTime)],
    ox_sessions: &[OxSessionEntry],
) -> Option<ResumeTarget> {
    // Open on the tab that has something to show.
    let mut tab = usize::from(devcode_sessions.is_empty()); // 0 = devcode, 1 = ox
    let mut sel = 0usize;
    let mut out = io::stdout();
    let mut printed_lines = 0usize;

    let len = |tab: usize| -> usize {
        if tab == 0 {
            devcode_sessions.len()
        } else {
            ox_sessions.len()
        }
    };

    loop {
        let n = len(tab);
        if sel >= n && n > 0 {
            sel = n - 1;
        }
        let (cols, term_rows) = crossterm::terminal::size()
            .map(|(w, h)| (usize::from(w), usize::from(h)))
            .unwrap_or((80, 24));
        // Header (3) + footer (2) + a spare row; taller output could not be erased again.
        let visible = term_rows.saturating_sub(6).max(3);
        let first = window_start(sel, n, visible);

        erase_picker(&mut out, printed_lines);
        let mut lines: Vec<String> = Vec::new();
        lines.push("  /resume — pick a session".to_string());
        lines.push(format!(
            "  [{}] devcode   [{}] ox",
            if tab == 0 { "●" } else { "○" },
            if tab == 1 { "●" } else { "○" }
        ));
        lines.push(String::new());
        if n == 0 {
            lines.push("  (no sessions)".to_string());
        } else {
            for i in first..(first + visible).min(n) {
                let marker = if i == sel { "▸" } else { " " };
                let line = if tab == 0 {
                    let (id, _, mtime) = &devcode_sessions[i];
                    let age = mtime
                        .elapsed()
                        .map(|d| format!("{}d ago", d.as_secs() / 86400))
                        .unwrap_or_else(|_| "?".to_string());
                    format!("{id}  ({age})")
                } else {
                    let s = &ox_sessions[i];
                    format!("{}  {} {}  [{}]", s.name, s.date, s.time, s.status)
                };
                lines.push(format!("  {marker} {line}"));
            }
        }
        lines.push(if n > visible {
            format!("  ({}/{n})", sel + 1)
        } else {
            String::new()
        });
        lines.push("  Tab/←→ switch tab · ↑↓ move · Enter resume · Esc cancel".to_string());
        for line in &lines {
            // Raw mode: a bare `\n` does not return the carriage.
            let clipped: String = line.chars().take(cols.saturating_sub(1).max(20)).collect();
            let _ = write!(out, "{clipped}\r\n");
        }
        let _ = out.flush();
        printed_lines = lines.len();

        // Poll so a SIGTERM/SIGHUP that arrives while the picker is open is acted on.
        let next = loop {
            if crate::shutdown_requested() {
                break None;
            }
            match event::poll(std::time::Duration::from_millis(200)) {
                Ok(true) => break event::read().ok(),
                Ok(false) => {}
                Err(_) => break None,
            }
        };
        let Some(ev) = next else {
            erase_picker(&mut out, printed_lines);
            let _ = out.flush();
            return None;
        };
        if let Event::Key(k) = ev {
            if k.kind != KeyEventKind::Press {
                continue;
            }
            let ctrl_c =
                k.code == KeyCode::Char('c') && k.modifiers.contains(KeyModifiers::CONTROL);
            match k.code {
                KeyCode::Tab => {
                    tab = (tab + 1) % 2;
                    sel = 0;
                }
                KeyCode::Left => {
                    tab = 0;
                    sel = 0;
                }
                KeyCode::Right => {
                    tab = 1;
                    sel = 0;
                }
                KeyCode::Up => {
                    sel = sel.saturating_sub(1);
                }
                KeyCode::Down => {
                    if sel + 1 < len(tab) {
                        sel += 1;
                    }
                }
                KeyCode::Enter => {
                    let target = if tab == 0 {
                        devcode_sessions
                            .get(sel)
                            .map(|(id, _, _)| ResumeTarget::Devcode(id.clone()))
                    } else {
                        ox_sessions
                            .get(sel)
                            .map(|s| ResumeTarget::Ox(s.name.clone()))
                    };
                    if target.is_some() {
                        erase_picker(&mut out, printed_lines);
                        let _ = out.flush();
                        return target;
                    }
                }
                KeyCode::Esc | KeyCode::Char('q') => {
                    erase_picker(&mut out, printed_lines);
                    let _ = out.flush();
                    return None;
                }
                _ if ctrl_c => {
                    erase_picker(&mut out, printed_lines);
                    let _ = out.flush();
                    return None;
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn hung_child_is_cut_off_by_the_timeout() {
        let started = std::time::Instant::now();
        let res = run_with_timeout(
            Path::new("sleep"),
            &["30"],
            Path::new("."),
            Duration::from_millis(150),
        )
        .await;
        let err = res.expect_err("sleep 30 must time out");
        assert!(err.to_string().contains("timed out"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn picker_window_keeps_selection_visible() {
        assert_eq!(window_start(0, 5, 10), 0);
        assert_eq!(window_start(4, 5, 10), 0);
        for sel in 0..50 {
            let first = window_start(sel, 50, 8);
            assert!(first <= sel && sel < first + 8, "sel={sel} first={first}");
            assert!(first + 8 <= 50);
        }
    }

    #[test]
    fn non_interactive_pick_prefers_latest_devcode_session() {
        let lists = SessionLists {
            devcode: vec![("abc".into(), PathBuf::from("/x"), SystemTime::now())],
            ox: vec![OxSessionEntry {
                name: "ox-1".into(),
                date: String::new(),
                time: String::new(),
                status: String::new(),
            }],
        };
        assert!(matches!(
            pick_session(&lists, false),
            Some(ResumeTarget::Devcode(id)) if id == "abc"
        ));
        assert!(pick_session(&SessionLists::default(), false).is_none());
    }
}
