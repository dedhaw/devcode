//! `/resume` command: resume a local devcode session or view an ox session.

use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process::Command;

use anyhow::{anyhow, Result};
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use devcode_core::session::{list_local_sessions, load_session};
use devcode_router::HybridOrchestrator;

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

fn list_ox_sessions() -> Vec<OxSessionEntry> {
    let out = Command::new("ox")
        .args(["session", "list", "--json"])
        .output();
    let Ok(out) = out else { return Vec::new() };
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
pub fn resume_ox(id: &str) -> Result<String> {
    let out = Command::new("ox")
        .args(["session", "view", id, "--text"])
        .output()
        .map_err(|e| anyhow!("Failed to run `ox session view`: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(anyhow!("ox session view failed: {}", stderr.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

/// Tabbed session picker. Returns the chosen target or None if cancelled.
pub fn pick_session() -> Option<ResumeTarget> {
    let devcode_sessions = list_local_sessions();
    let ox_sessions = list_ox_sessions();

    if devcode_sessions.is_empty() && ox_sessions.is_empty() {
        return None;
    }

    let is_tty = io::stdin().is_terminal() && io::stdout().is_terminal();
    if !is_tty {
        // Non-interactive fallback: pick the most recent devcode session.
        return devcode_sessions
            .first()
            .map(|(id, _, _)| ResumeTarget::Devcode(id.clone()))
            .or_else(|| {
                ox_sessions
                    .first()
                    .map(|s| ResumeTarget::Ox(s.name.clone()))
            });
    }

    if enable_raw_mode().is_err() {
        return None;
    }
    let result = run_picker(&devcode_sessions, &ox_sessions);
    let _ = disable_raw_mode();
    let _ = io::stdout().flush();
    result
}

fn run_picker(
    devcode_sessions: &[(String, PathBuf, std::time::SystemTime)],
    ox_sessions: &[OxSessionEntry],
) -> Option<ResumeTarget> {
    let mut tab = 0usize; // 0 = devcode, 1 = ox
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
        // Move cursor up to the start of the previous render and clear it.
        if printed_lines > 0 {
            let _ = write!(out, "\x1b[{}A", printed_lines);
            for _ in 0..printed_lines {
                let _ = write!(out, "\x1b[2K\x1b[A");
            }
            let _ = write!(out, "\x1b[{}B", printed_lines);
        }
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
            for (i, _) in (0..n).enumerate() {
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
        lines.push(String::new());
        lines.push("  Tab/←→ switch tab · ↑↓ move · Enter resume · Esc cancel".to_string());
        for line in &lines {
            let _ = writeln!(out, "{line}");
        }
        let _ = out.flush();
        printed_lines = lines.len();

        let Ok(ev) = event::read() else { return None };
        if let Event::Key(k) = ev {
            if k.kind != KeyEventKind::Press {
                continue;
            }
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
                    // Clear the picker region.
                    if printed_lines > 0 {
                        let _ = write!(out, "\x1b[{}A", printed_lines);
                        for _ in 0..printed_lines {
                            let _ = write!(out, "\x1b[2K\x1b[A");
                        }
                        let _ = write!(out, "\x1b[{}B", printed_lines);
                    }
                    let _ = out.flush();
                    return target;
                }
                KeyCode::Esc => {
                    if printed_lines > 0 {
                        let _ = write!(out, "\x1b[{}A", printed_lines);
                        for _ in 0..printed_lines {
                            let _ = write!(out, "\x1b[2K\x1b[A");
                        }
                        let _ = write!(out, "\x1b[{}B", printed_lines);
                    }
                    let _ = out.flush();
                    return None;
                }
                _ => {}
            }
        }
    }
}
