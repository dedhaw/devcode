use std::collections::VecDeque;
use std::fmt::Write as FmtWrite;
use std::io::{self, IsTerminal, Write};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event as CtEvent, KeyEvent,
};
use crossterm::execute;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use devcode_core::{EventSink, ThinkLevel, TokenUsage, TurnEvent};
use devcode_router::{TaskRouteKind, TurnReport};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use unicode_width::UnicodeWidthChar;

use crate::composer::{layout_composer_rows, ComposerAction, LineComposer};
use crate::ui::{extract_rolling_preview, format_duration_ms, truncate_visible, TerminalStyle};

const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

#[derive(Debug)]
pub enum TermEvent {
    Key(KeyEvent),
    Paste(String),
    Resize(u16),
    EofLine(Option<String>),
}

#[derive(Debug)]
enum DockStatus {
    Phase {
        label: String,
        started_at: Instant,
    },
    Thinking {
        role_label: String,
        model: String,
        think: ThinkLevel,
        is_cloud: bool,
        step: usize,
        max_steps: usize,
        est_input_tokens: u64,
        max_ctx_tokens: u64,
        started_at: Instant,
        reasoning_buf: String,
        stable_preview: String,
    },
    Tool {
        name: String,
        summary: String,
        started_at: Instant,
    },
}

struct DockShared {
    style: TerminalStyle,
    cols: usize,
    is_tty: bool,
    raw_active: bool,
    think: ThinkLevel,
    agent_busy: bool,
    frame_idx: usize,
    status: Option<DockStatus>,
    queued: VecDeque<String>,
    composer: LineComposer,
    transient_notice: Option<(String, Instant)>,
    streaming_partial: String,
    printed_stream_gap: bool,
    pending_scrollback: Vec<String>,
    dock_drawn: bool,
    cursor_row_in_dock: usize,
    turn_reads: usize,
    turn_edits: usize,
}

impl DockShared {
    fn new(think: ThinkLevel, is_tty: bool) -> Self {
        let style = TerminalStyle::detect();
        let cols = crossterm::terminal::size()
            .map(|(w, _)| usize::from(w))
            .ok()
            .filter(|&c| c >= 30)
            .unwrap_or(style.term_cols);

        Self {
            style,
            cols,
            is_tty,
            raw_active: false,
            think,
            agent_busy: false,
            frame_idx: 0,
            status: None,
            queued: VecDeque::new(),
            composer: LineComposer::new(),
            transient_notice: None,
            streaming_partial: String::new(),
            printed_stream_gap: false,
            pending_scrollback: Vec::new(),
            dock_drawn: false,
            cursor_row_in_dock: 0,
            turn_reads: 0,
            turn_edits: 0,
        }
    }

    fn push_scrollback_block(&mut self, text: &str) {
        let clean = text.replace("\r\n", "\n").replace('\r', "\n");
        for line in clean.split('\n') {
            self.pending_scrollback.push(line.to_string());
        }
    }

    fn flush_streaming_partial_to_scrollback(&mut self) {
        if !self.streaming_partial.is_empty() {
            let line = std::mem::take(&mut self.streaming_partial);
            self.pending_scrollback.push(line);
        }
    }

    fn collapse_thinking_if_active(&mut self) {
        let Some(DockStatus::Thinking {
            role_label,
            think,
            is_cloud,
            step,
            max_steps,
            started_at,
            reasoning_buf,
            stable_preview,
            ..
        }) = self.status.take()
        else {
            return;
        };

        let elapsed_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(0);
        let has_reasoning = !reasoning_buf.trim().is_empty();
        if has_reasoning || elapsed_ms >= 350 {
            self.flush_streaming_partial_to_scrollback();
            let dur = format_duration_ms(elapsed_ms);
            let step_tag = if max_steps > 1 {
                format!("[{step}/{max_steps}] ")
            } else {
                String::new()
            };
            let approx_tok = reasoning_buf.len() / 4;
            let tok_part = if approx_tok >= 8 {
                format!(" · ~{approx_tok} tok")
            } else {
                String::new()
            };
            let detail = if is_cloud {
                format!("{step_tag}Thought {dur} ({role_label}{tok_part})")
            } else {
                format!(
                    "{step_tag}Thought {dur} ({}{tok_part})",
                    think.as_ollama_str()
                )
            };
            let summary_tail = if !stable_preview.is_empty() {
                let avail = self
                    .cols
                    .saturating_sub(detail.chars().count() + 10)
                    .min(78);
                if avail >= 14 {
                    format!(" — {}", truncate_visible(&stable_preview, avail))
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            let glyph = self.paint("35", "✦");
            let text = self.paint("2", &format!("{detail}{summary_tail}"));
            self.pending_scrollback.push(format!("  {glyph} {text}"));
        }
    }

    fn paint(&self, code: &str, text: &str) -> String {
        if self.is_tty && self.style.color_stdout {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    fn erase_dock_into(&mut self, out_buf: &mut String) {
        if !self.dock_drawn {
            return;
        }
        if self.cursor_row_in_dock > 0 {
            let _ = write!(out_buf, "\x1b[{}A", self.cursor_row_in_dock);
        }
        out_buf.push_str("\r\x1b[J");
        self.dock_drawn = false;
        self.cursor_row_in_dock = 0;
    }

    fn render(&mut self) {
        if !self.is_tty || !self.raw_active {
            if !self.pending_scrollback.is_empty() {
                let mut out = io::stdout();
                for line in self.pending_scrollback.drain(..) {
                    let _ = writeln!(out, "{line}");
                }
                let _ = out.flush();
            }
            return;
        }

        if let Some((_, ts)) = &self.transient_notice {
            if ts.elapsed() > Duration::from_secs(3) {
                self.transient_notice = None;
            }
        }

        let cols = self.cols.max(30);
        let mut frame_buf = String::with_capacity(2048);
        frame_buf.push_str("\x1b[?2026h");

        self.erase_dock_into(&mut frame_buf);

        for line in self.pending_scrollback.drain(..) {
            frame_buf.push_str(&line);
            frame_buf.push_str("\r\n");
        }

        let mut dock_rows: Vec<String> = Vec::new();

        // 1. Live partial streamed assistant line (when mid-line before `\n`)
        if !self.streaming_partial.is_empty() {
            for wrapped in wrap_plain_line(&self.streaming_partial, cols.saturating_sub(1)) {
                dock_rows.push(wrapped);
            }
        }

        // 2. Active animated thinking / phase / tool row(s)
        dock_rows.extend(self.format_status_rows(cols));

        // 3. Queued follow-up messages row
        if !self.queued.is_empty() {
            let count = self.queued.len();
            let latest = self.queued.back().map(String::as_str).unwrap_or("");
            let avail = cols.saturating_sub(36);
            let preview = truncate_visible(latest, avail);
            let row = format!(
                "  {} {} {}",
                self.paint("33", &format!("↳ Queued ({count}):")),
                self.paint("2", &format!("\"{preview}\"")),
                self.paint("2", "[↑ edit]")
            );
            dock_rows.push(row);
        }

        // 4. Thin dock separator rule
        let rule_len = cols.saturating_sub(2).min(88);
        dock_rows.push(self.paint("2", &"─".repeat(rule_len)));

        // 5. Persistent composer row(s) — cursor always tracks here!
        let pre_composer_count = dock_rows.len();
        let (comp_rows, comp_cursor_row, comp_cursor_col) =
            layout_composer_rows(self.think, &self.composer, self.style.color_stdout, cols);
        dock_rows.extend(comp_rows);
        let target_cursor_row = pre_composer_count + comp_cursor_row;
        let target_cursor_col = comp_cursor_col;

        // 6. Subtle bottom helper bar
        if let Some((ref msg, _)) = self.transient_notice {
            let clipped = truncate_visible(msg, cols.saturating_sub(4));
            dock_rows.push(format!("  {}", self.paint("33", &clipped)));
        } else if self.agent_busy {
            let counts = if self.turn_reads > 0 || self.turn_edits > 0 {
                format!("Reads: {} · Edits: {} · ", self.turn_reads, self.turn_edits)
            } else {
                String::new()
            };
            let hint = if self.composer.is_empty() {
                format!("{counts}Type + Enter to queue follow-up · Esc to interrupt")
            } else {
                format!("{counts}Press Enter to queue follow-up · Esc to interrupt turn")
            };
            dock_rows.push(format!(
                "  {}",
                self.paint("2", &truncate_visible(&hint, cols.saturating_sub(4)))
            ));
        } else if self.composer.is_empty() {
            let hint = "/help commands · Tab complete · Ctrl+J newline · Ctrl+D quit";
            dock_rows.push(format!(
                "  {}",
                self.paint("2", &truncate_visible(hint, cols.saturating_sub(4)))
            ));
        }

        let total_rows = dock_rows.len();
        frame_buf.push_str(&dock_rows.join("\r\n"));

        let move_up = (total_rows.saturating_sub(1)).saturating_sub(target_cursor_row);
        if move_up > 0 {
            let _ = write!(frame_buf, "\x1b[{move_up}A");
        }
        frame_buf.push('\r');
        if target_cursor_col > 0 {
            let _ = write!(frame_buf, "\x1b[{target_cursor_col}C");
        }
        frame_buf.push_str("\x1b[?25h\x1b[?2026l");

        let mut out = io::stdout();
        let _ = out.write_all(frame_buf.as_bytes());
        let _ = out.flush();

        self.dock_drawn = true;
        self.cursor_row_in_dock = target_cursor_row;
    }

    fn format_status_rows(&self, cols: usize) -> Vec<String> {
        let Some(status) = self.status.as_ref() else {
            return Vec::new();
        };
        let spin = SPINNER_FRAMES[self.frame_idx % SPINNER_FRAMES.len()];
        let max_cols = cols.saturating_sub(18);

        match status {
            DockStatus::Phase { label, started_at } => {
                let dur = format_duration_ms(
                    u64::try_from(started_at.elapsed().as_millis()).unwrap_or(0),
                );
                let plain =
                    truncate_visible(&format!("{label}… ({dur})"), max_cols.saturating_sub(4));
                vec![format!(
                    "  {} {}  {}",
                    self.paint("1;36", spin),
                    self.paint("2", &plain),
                    self.paint("2", "[Esc stop]")
                )]
            }
            DockStatus::Thinking {
                role_label,
                model,
                think,
                is_cloud,
                step,
                max_steps,
                est_input_tokens,
                max_ctx_tokens,
                started_at,
                reasoning_buf,
                stable_preview,
            } => {
                let elapsed_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(0);
                let dur = format_duration_ms(elapsed_ms);
                let approx_tok = reasoning_buf.len() / 4;
                let rate_part = if approx_tok >= 8 && elapsed_ms >= 800 {
                    let tps = (approx_tok as f64) / (elapsed_ms as f64 / 1_000.0);
                    format!(" · ~{approx_tok} tok · {tps:.0} tok/s")
                } else if approx_tok >= 4 {
                    format!(" · ~{approx_tok} tok")
                } else {
                    String::new()
                };

                let step_part = if *max_steps > 1 {
                    format!(" [{step}/{max_steps}]")
                } else {
                    String::new()
                };
                let badge = if *is_cloud {
                    format!("{role_label} · {dur}{rate_part}")
                } else {
                    format!("{} · {dur}{rate_part}", think.as_ollama_str())
                };
                let ctx_part =
                    format_ctx_badge(*est_input_tokens, *max_ctx_tokens, |c, s| self.paint(c, s));
                let spin_col = if *is_cloud { "1;35" } else { "1;36" };
                let header = format!(
                    "  {} {}{} {}{ctx_part}  {}",
                    self.paint(spin_col, spin),
                    self.paint("1;37", role_label),
                    self.paint("2", &step_part),
                    self.paint("2", &format!("({badge})")),
                    self.paint("2", "[Esc stop]")
                );

                let preview_line = if !stable_preview.is_empty() {
                    let clipped = truncate_visible(stable_preview, cols.saturating_sub(10));
                    format!(
                        "    {} {}",
                        self.paint("2", "↳"),
                        self.paint("2;3", &clipped)
                    )
                } else {
                    let dots = match (self.frame_idx / 4) % 4 {
                        0 => "",
                        1 => ".",
                        2 => "..",
                        _ => "...",
                    };
                    let model_short = truncate_visible(model, 32);
                    format!("    {}", self.paint("2", &format!("↳ {model_short}{dots}")))
                };

                vec![header, preview_line]
            }
            DockStatus::Tool {
                name,
                summary,
                started_at,
            } => {
                let dur = format_duration_ms(
                    u64::try_from(started_at.elapsed().as_millis()).unwrap_or(0),
                );
                let avail = max_cols.saturating_sub(name.len() + dur.len() + 10);
                let sum_clip = truncate_visible(summary, avail);
                vec![format!(
                    "  {} {} {} {}  {}",
                    self.paint("1;34", spin),
                    self.paint("1", name),
                    self.paint("2", &sum_clip),
                    self.paint("2", &format!("({dur})")),
                    self.paint("2", "[Esc stop]")
                )]
            }
        }
    }
}

fn wrap_plain_line(s: &str, max_cols: usize) -> Vec<String> {
    let cap = max_cols.max(16);
    let mut rows = Vec::new();
    let mut cur = String::new();
    let mut w = 0usize;
    for ch in s.chars() {
        let cw = UnicodeWidthChar::width(ch).unwrap_or(0);
        if w + cw > cap && !cur.is_empty() {
            rows.push(std::mem::take(&mut cur));
            w = 0;
        }
        cur.push(ch);
        w += cw;
    }
    rows.push(cur);
    rows
}

#[derive(Clone)]
pub struct DockEventSink {
    shared: Arc<Mutex<DockShared>>,
}

impl EventSink for DockEventSink {
    fn on_event(&self, event: TurnEvent) {
        let Ok(mut guard) = self.shared.lock() else {
            return;
        };

        match event {
            TurnEvent::PhaseStarted { label } => {
                guard.collapse_thinking_if_active();
                guard.status = Some(DockStatus::Phase {
                    label,
                    started_at: Instant::now(),
                });
                guard.render();
            }
            TurnEvent::ModelTurnStarted {
                role_label,
                model,
                think,
                is_cloud,
                step,
                max_steps,
                est_input_tokens,
                max_ctx_tokens,
            } => {
                guard.collapse_thinking_if_active();
                guard.printed_stream_gap = false;
                guard.status = Some(DockStatus::Thinking {
                    role_label,
                    model,
                    think,
                    is_cloud,
                    step,
                    max_steps,
                    est_input_tokens,
                    max_ctx_tokens,
                    started_at: Instant::now(),
                    reasoning_buf: String::new(),
                    stable_preview: String::new(),
                });
                guard.render();
            }
            TurnEvent::ThinkingDelta(delta) => {
                if let Some(DockStatus::Thinking {
                    ref mut reasoning_buf,
                    ref mut stable_preview,
                    ..
                }) = guard.status
                {
                    reasoning_buf.push_str(&delta);
                    if let Some(cand) = extract_rolling_preview(reasoning_buf) {
                        *stable_preview = cand;
                    }
                }
            }
            TurnEvent::ContentDelta(delta) => {
                if delta.is_empty() {
                    return;
                }
                guard.collapse_thinking_if_active();
                guard.status = None;
                if !guard.printed_stream_gap {
                    guard.pending_scrollback.push(String::new());
                    guard.printed_stream_gap = true;
                }

                let normalized = delta.replace("\r\n", "\n").replace('\r', "\n");
                let mut parts = normalized.split('\n').peekable();
                while let Some(seg) = parts.next() {
                    guard.streaming_partial.push_str(seg);
                    if parts.peek().is_some() {
                        let completed = std::mem::take(&mut guard.streaming_partial);
                        guard.pending_scrollback.push(completed);
                    }
                }
                guard.render();
            }
            TurnEvent::ModelTurnFinished { .. } => {
                guard.collapse_thinking_if_active();
                guard.flush_streaming_partial_to_scrollback();
                guard.status = None;
                guard.render();
            }
            TurnEvent::ToolStarted { name, summary, .. } => {
                guard.collapse_thinking_if_active();
                guard.flush_streaming_partial_to_scrollback();
                guard.status = Some(DockStatus::Tool {
                    name,
                    summary,
                    started_at: Instant::now(),
                });
                guard.render();
            }
            TurnEvent::ToolFinished {
                name,
                summary,
                elapsed_ms,
                is_error,
                output_bytes,
                output_lines,
                ..
            } => {
                guard.status = None;
                guard.flush_streaming_partial_to_scrollback();
                if matches!(name.as_str(), "read_file" | "list_files" | "search_code") {
                    guard.turn_reads += 1;
                } else if matches!(name.as_str(), "edit_file" | "write_file") && !is_error {
                    guard.turn_edits += 1;
                }
                let icon = if is_error {
                    guard.paint("31", "✘")
                } else {
                    guard.paint("32", "✔")
                };
                let dur = format_duration_ms(elapsed_ms);
                let size_part = format_tool_size(output_lines, output_bytes);
                let suffix = if is_error {
                    format!("failed · {dur}")
                } else if size_part.is_empty() {
                    dur
                } else {
                    format!("{size_part} · {dur}")
                };
                let sum_part = if summary.is_empty() {
                    String::new()
                } else {
                    format!(" {}", guard.paint("2", &summary))
                };
                let line = format!(
                    "  {icon} {}{sum_part} {}",
                    guard.paint("1", &name),
                    guard.paint("2", &format!("({suffix})"))
                );
                guard.pending_scrollback.push(line);
                guard.render();
            }
            TurnEvent::ContextCompacted {
                before_tokens,
                after_tokens,
                compacted_count,
            } => {
                guard.flush_streaming_partial_to_scrollback();
                let icon = guard.paint("33", "⟳");
                let text = guard.paint(
                    "2",
                    &format!(
                        "Compacted {compacted_count} older tool outputs ({} → {} ctx)",
                        format_k_tokens(before_tokens),
                        format_k_tokens(after_tokens)
                    ),
                );
                guard.pending_scrollback.push(format!("  {icon} {text}"));
                guard.render();
            }
            TurnEvent::Escalating {
                reason,
                cloud_provider,
            } => {
                guard.collapse_thinking_if_active();
                guard.flush_streaming_partial_to_scrollback();
                guard.status = None;
                let badge = guard.paint("1;33", "⚡ Escalating");
                let info = guard.paint("2", &format!("to {cloud_provider} ({reason})"));
                guard.pending_scrollback.push(format!("  {badge} {info}"));
                guard.render();
            }
            TurnEvent::Whisper(msg) => {
                guard.flush_streaming_partial_to_scrollback();
                let tag = guard.paint("1;32", "◈ SageOx");
                let body = guard.paint("2", &msg);
                guard.pending_scrollback.push(format!("  {tag} {body}"));
                guard.render();
            }
        }
    }
}

pub struct ReplDock {
    shared: Arc<Mutex<DockShared>>,
    is_tty: bool,
    reader_stop: Arc<AtomicBool>,
    reader_paused: Arc<AtomicBool>,
    reader_thread: Option<JoinHandle<()>>,
    rx: UnboundedReceiver<TermEvent>,
}

impl ReplDock {
    pub fn enter(initial_think: ThinkLevel) -> anyhow::Result<Self> {
        let is_tty =
            io::stdin().is_terminal() && io::stdout().is_terminal() && enable_raw_mode().is_ok();
        let shared = Arc::new(Mutex::new(DockShared::new(initial_think, is_tty)));
        let (tx, rx) = mpsc::unbounded_channel();
        let reader_stop = Arc::new(AtomicBool::new(false));
        let reader_paused = Arc::new(AtomicBool::new(false));

        let reader_thread = if is_tty {
            let _ = execute!(io::stdout(), EnableBracketedPaste);
            if let Ok(mut g) = shared.lock() {
                g.raw_active = true;
                g.render();
            }
            Some(spawn_tty_reader(
                Arc::clone(&reader_stop),
                Arc::clone(&reader_paused),
                tx,
            ))
        } else {
            Some(spawn_pipe_line_reader(Arc::clone(&reader_stop), tx))
        };

        Ok(Self {
            shared,
            is_tty,
            reader_stop,
            reader_paused,
            reader_thread,
            rx,
        })
    }

    #[must_use]
    pub fn sink(&self) -> DockEventSink {
        DockEventSink {
            shared: Arc::clone(&self.shared),
        }
    }

    pub async fn next_event(&mut self) -> Option<TermEvent> {
        self.rx.recv().await
    }

    pub fn set_think_level(&self, think: ThinkLevel) {
        if let Ok(mut g) = self.shared.lock() {
            g.think = think;
            g.render();
        }
    }

    pub fn tick_animation(&self) {
        if let Ok(mut g) = self.shared.lock() {
            if g.agent_busy || g.transient_notice.is_some() {
                g.frame_idx = g.frame_idx.wrapping_add(1);
                g.render();
            }
        }
    }

    pub fn handle_term_event(&self, ev: TermEvent, agent_busy: bool) -> ComposerAction {
        let Ok(mut g) = self.shared.lock() else {
            return ComposerAction::None;
        };
        let has_queued = !g.queued.is_empty();

        match ev {
            TermEvent::Key(key) => {
                let action = g.composer.handle_key(key, agent_busy, has_queued);
                if matches!(action, ComposerAction::Redraw) {
                    g.render();
                } else if matches!(action, ComposerAction::ShowCtrlCHint) {
                    g.transient_notice = Some((
                        "Press Ctrl+D or type /quit to exit devcode".to_string(),
                        Instant::now(),
                    ));
                    g.render();
                }
                action
            }
            TermEvent::Paste(text) => {
                g.composer.insert_str(&text);
                g.render();
                ComposerAction::Redraw
            }
            TermEvent::Resize(w) => {
                g.cols = usize::from(w).max(30);
                g.render();
                ComposerAction::Redraw
            }
            TermEvent::EofLine(Some(line)) => {
                let trimmed = line.trim().to_string();
                if trimmed.is_empty() {
                    ComposerAction::None
                } else {
                    ComposerAction::Submit(trimmed)
                }
            }
            TermEvent::EofLine(None) => ComposerAction::Exit,
        }
    }

    pub fn enqueue_prompt(&self, prompt: String) {
        if let Ok(mut g) = self.shared.lock() {
            g.queued.push_back(prompt);
            g.render();
        }
    }

    pub fn pop_next_queued(&self) -> Option<String> {
        let Ok(mut g) = self.shared.lock() else {
            return None;
        };
        let next = g.queued.pop_front();
        g.render();
        next
    }

    pub fn pop_queued_to_editor(&self) {
        if let Ok(mut g) = self.shared.lock() {
            if let Some(last) = g.queued.pop_back() {
                let merged = if g.composer.is_empty() {
                    last
                } else {
                    format!("{last}\n{}", g.composer.text())
                };
                g.composer.set_text(merged);
                g.render();
            }
        }
    }

    /// Begins a user turn visually: echoes the user's submitted prompt into permanent scrollback
    /// and transitions the dock into `agent_busy = true`.
    pub fn begin_turn(&self, prompt: &str) {
        if let Ok(mut g) = self.shared.lock() {
            let arrow = g.paint("1;32", ">");
            let styled_prompt = g.paint("1", prompt);
            g.pending_scrollback
                .push(format!("{arrow} {styled_prompt}"));
            g.agent_busy = true;
            g.printed_stream_gap = false;
            g.streaming_partial.clear();
            g.turn_reads = 0;
            g.turn_edits = 0;
            g.render();
        }
    }

    pub fn finish_turn(&self, report: &TurnReport) {
        if let Ok(mut g) = self.shared.lock() {
            g.collapse_thinking_if_active();
            g.flush_streaming_partial_to_scrollback();
            g.status = None;
            g.agent_busy = false;

            if !report.streamed_answer && !report.answer.trim().is_empty() {
                g.pending_scrollback.push(String::new());
                g.push_scrollback_block(&report.answer);
            }

            let route_label = match report.route {
                TaskRouteKind::ScoutOnly => "Scout",
                TaskRouteKind::LocalBuilderWithEscalation => "Builder",
                TaskRouteKind::PlanFirst => "Architect Plan",
            };
            let dur = format_duration_ms(report.elapsed_ms);
            let tok = format_token_usage(&report.usage);
            let esc = if report.escalated_to_cloud && report.route != TaskRouteKind::PlanFirst {
                format!(" · {}", g.paint("33", "escalated"))
            } else {
                String::new()
            };
            let meta = format!("─ {route_label} · {} · {dur}{tok}", report.model_used);
            let footer = format!("  {}{esc}", g.paint("2", &meta));
            g.pending_scrollback.push(String::new());
            g.pending_scrollback.push(footer);
            g.pending_scrollback.push(String::new());
            g.render();
        }
    }

    pub fn finish_scout(&self, answer: &str, elapsed_ms: u64, model: &str, think: ThinkLevel) {
        if let Ok(mut g) = self.shared.lock() {
            let was_streamed = g.printed_stream_gap;
            g.collapse_thinking_if_active();
            g.flush_streaming_partial_to_scrollback();
            g.status = None;
            g.agent_busy = false;

            if !was_streamed && !answer.trim().is_empty() {
                g.pending_scrollback.push(String::new());
                g.push_scrollback_block(answer);
            }

            let dur = format_duration_ms(elapsed_ms);
            let meta = format!(
                "─ Scout · {model} (think={}) · {dur}",
                think.as_ollama_str()
            );
            let footer = format!("  {}", g.paint("2", &meta));
            g.pending_scrollback.push(String::new());
            g.pending_scrollback.push(footer);
            g.pending_scrollback.push(String::new());
            g.render();
        }
    }

    /// Marks the active turn interrupted, restores any queued follow-up prompts back into the
    /// composer so nothing fires unexpectedly after an abort, and preserves current draft text.
    pub fn mark_interrupted(&self) {
        if let Ok(mut g) = self.shared.lock() {
            g.flush_streaming_partial_to_scrollback();
            g.status = None;
            g.agent_busy = false;

            if !g.queued.is_empty() {
                let mut restored: Vec<String> = g.queued.drain(..).collect();
                if !g.composer.is_empty() {
                    restored.push(g.composer.text().to_string());
                }
                g.composer.set_text(restored.join("\n"));
            }

            let badge = g.paint("33", "⏹ Interrupted");
            let note = g.paint("2", "(turn cancelled)");
            g.pending_scrollback.push(format!("  {badge} {note}"));
            g.pending_scrollback.push(String::new());
            g.render();
        }
    }

    pub fn print_block(&self, text: &str) {
        if let Ok(mut g) = self.shared.lock() {
            g.push_scrollback_block(text);
            g.render();
        }
    }

    pub fn print_error(&self, err_msg: &str) {
        if let Ok(mut g) = self.shared.lock() {
            g.flush_streaming_partial_to_scrollback();
            g.status = None;
            g.agent_busy = false;
            let prefix = g.paint("1;31", "✘ Error:");
            g.pending_scrollback.push(format!("  {prefix} {err_msg}"));
            g.pending_scrollback.push(String::new());
            g.render();
        }
    }

    /// Temporarily suspends raw mode and dock rendering while running an interactive CLI flow
    /// such as `/login` that reads cooked lines from `stdin`.
    pub async fn run_suspended<F, Fut, T>(&self, f: F) -> T
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = T>,
    {
        if self.is_tty {
            self.reader_paused.store(true, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(50)).await;
            if let Ok(mut g) = self.shared.lock() {
                let mut clear_buf = String::new();
                g.erase_dock_into(&mut clear_buf);
                let _ = io::stdout().write_all(clear_buf.as_bytes());
                let _ = io::stdout().flush();
                g.raw_active = false;
            }
            let _ = execute!(io::stdout(), DisableBracketedPaste);
            let _ = disable_raw_mode();
        }

        let out = f().await;

        if self.is_tty {
            let _ = enable_raw_mode();
            let _ = execute!(io::stdout(), EnableBracketedPaste);
            self.reader_paused.store(false, Ordering::SeqCst);
            if let Ok(mut g) = self.shared.lock() {
                g.raw_active = true;
                g.render();
            }
        }
        out
    }

    fn shutdown(&mut self) {
        self.reader_stop.store(true, Ordering::SeqCst);
        if self.is_tty {
            if let Ok(mut g) = self.shared.lock() {
                if g.raw_active {
                    let mut clear_buf = String::new();
                    g.erase_dock_into(&mut clear_buf);
                    clear_buf.push_str("\x1b[?25h");
                    let _ = io::stdout().write_all(clear_buf.as_bytes());
                    let _ = io::stdout().flush();
                    g.raw_active = false;
                }
            }
            let _ = execute!(io::stdout(), DisableBracketedPaste);
            let _ = disable_raw_mode();
            if let Some(h) = self.reader_thread.take() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for ReplDock {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn spawn_tty_reader(
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    tx: UnboundedSender<TermEvent>,
) -> JoinHandle<()> {
    thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            if paused.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(30));
                continue;
            }
            match event::poll(Duration::from_millis(35)) {
                Ok(true) => {
                    if paused.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
                        continue;
                    }
                    match event::read() {
                        Ok(CtEvent::Key(k)) => {
                            if tx.send(TermEvent::Key(k)).is_err() {
                                break;
                            }
                        }
                        Ok(CtEvent::Paste(s)) => {
                            if tx.send(TermEvent::Paste(s)).is_err() {
                                break;
                            }
                        }
                        Ok(CtEvent::Resize(w, _)) => {
                            if tx.send(TermEvent::Resize(w)).is_err() {
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                Ok(false) => {}
                Err(_) => thread::sleep(Duration::from_millis(35)),
            }
        }
    })
}

fn spawn_pipe_line_reader(stop: Arc<AtomicBool>, tx: UnboundedSender<TermEvent>) -> JoinHandle<()> {
    thread::spawn(move || {
        let stdin = io::stdin();
        while !stop.load(Ordering::Relaxed) {
            let mut line = String::new();
            match stdin.read_line(&mut line) {
                Ok(0) => {
                    let _ = tx.send(TermEvent::EofLine(None));
                    break;
                }
                Ok(_) => {
                    if tx.send(TermEvent::EofLine(Some(line))).is_err() {
                        break;
                    }
                }
                Err(_) => {
                    let _ = tx.send(TermEvent::EofLine(None));
                    break;
                }
            }
        }
    })
}

fn format_token_usage(u: &TokenUsage) -> String {
    if u.input_tokens == 0 && u.output_tokens == 0 {
        String::new()
    } else {
        format!(" · {}→{} tok", u.input_tokens, u.output_tokens)
    }
}

fn format_k_tokens(tokens: u64) -> String {
    if tokens >= 1_000 {
        format!("{:.1}k", tokens as f64 / 1_000.0)
    } else {
        format!("{tokens}")
    }
}

fn format_ctx_badge(est_tokens: u64, max_ctx: u64, paint: impl Fn(&str, &str) -> String) -> String {
    if est_tokens == 0 {
        return String::new();
    }
    if max_ctx == 0 {
        return format!(
            " · {}",
            paint("2", &format!("ctx ~{}", format_k_tokens(est_tokens)))
        );
    }
    let pct = ((est_tokens * 100) / max_ctx).min(100);
    let col = if pct >= 65 {
        "31"
    } else if pct >= 40 {
        "33"
    } else {
        "32"
    };
    let label = format!(
        "ctx {}/{} ({pct}%)",
        format_k_tokens(est_tokens),
        format_k_tokens(max_ctx)
    );
    format!(" · {}", paint(col, &label))
}

fn format_tool_size(lines: usize, bytes: usize) -> String {
    if bytes == 0 {
        return String::new();
    }
    let kb = if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    };
    if lines >= 2 {
        format!("{lines}L · {kb}")
    } else {
        kb
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupt_restores_queued_prompts_and_preserves_draft() {
        let mut shared = DockShared::new(ThinkLevel::High, false);
        shared.agent_busy = true;
        shared
            .queued
            .push_back("first queued follow-up".to_string());
        shared
            .queued
            .push_back("second queued follow-up".to_string());
        shared.composer.set_text("currently typing");

        // Simulate mark_interrupted logic
        let mut restored: Vec<String> = shared.queued.drain(..).collect();
        if !shared.composer.is_empty() {
            restored.push(shared.composer.text().to_string());
        }
        shared.composer.set_text(restored.join("\n"));

        assert!(shared.queued.is_empty());
        assert_eq!(
            shared.composer.text(),
            "first queued follow-up\nsecond queued follow-up\ncurrently typing"
        );
    }
}
