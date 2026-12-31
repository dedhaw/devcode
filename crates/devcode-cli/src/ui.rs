use std::io::{self, IsTerminal, Write};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

use devcode_core::{EventSink, ThinkLevel, TokenUsage, TurnEvent};
use devcode_ox::{OxMode, OxRuntime};
use devcode_router::{HybridOrchestrator, TaskRouteKind, TurnReport};
use tokio::task::JoinHandle;

const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const TICK_INTERVAL: Duration = Duration::from_millis(80);

#[derive(Debug, Clone, Copy)]
pub struct TerminalStyle {
    pub animate_stderr: bool,
    pub color_stdout: bool,
    pub color_stderr: bool,
    pub term_cols: usize,
}

impl TerminalStyle {
    #[must_use]
    pub fn detect() -> Self {
        let allow_ansi = std::env::var_os("NO_COLOR").is_none()
            && std::env::var("TERM")
                .map(|t| !t.eq_ignore_ascii_case("dumb"))
                .unwrap_or(true);
        let stdout_tty = io::stdout().is_terminal();
        let stderr_tty = io::stderr().is_terminal();
        let term_cols = std::env::var("COLUMNS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&c| c >= 40)
            .unwrap_or(96);

        Self {
            animate_stderr: stderr_tty && allow_ansi,
            color_stdout: stdout_tty && allow_ansi,
            color_stderr: stderr_tty && allow_ansi,
            term_cols,
        }
    }

    #[must_use]
    pub fn paint_out(&self, code: &str, text: &str) -> String {
        if self.color_stdout {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    #[must_use]
    pub fn paint_err(&self, code: &str, text: &str) -> String {
        if self.color_stderr {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }
}

/// Lightweight async spinner for one-off operations like startup `ox agent prime` or `auth check`.
pub struct SpinnerTask {
    style: TerminalStyle,
    label: String,
    started_at: Instant,
    stopped: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl SpinnerTask {
    #[must_use]
    pub fn start(label: impl Into<String>) -> Self {
        let style = TerminalStyle::detect();
        let label = label.into();
        let started_at = Instant::now();
        let stopped = Arc::new(AtomicBool::new(false));

        let handle = if style.animate_stderr {
            let mut err = io::stderr();
            let _ = write!(err, "\x1b[?25l");
            let _ = err.flush();

            let flag = Arc::clone(&stopped);
            let lbl = label.clone();
            Some(tokio::spawn(async move {
                let mut frame_idx = 0usize;
                let mut ticker = tokio::time::interval(TICK_INTERVAL);
                loop {
                    ticker.tick().await;
                    if flag.load(Ordering::Relaxed) {
                        break;
                    }
                    let spin = SPINNER_FRAMES[frame_idx % SPINNER_FRAMES.len()];
                    frame_idx = frame_idx.wrapping_add(1);
                    let elapsed = format_duration_ms(
                        u64::try_from(started_at.elapsed().as_millis()).unwrap_or(0),
                    );
                    let line = format!(
                        "\r\x1b[2K  {} {} {}",
                        style.paint_err("1;36", spin),
                        lbl,
                        style.paint_err("2", &format!("({elapsed})"))
                    );
                    let mut err = io::stderr();
                    let _ = write!(err, "{line}");
                    let _ = err.flush();
                }
            }))
        } else {
            None
        };

        Self {
            style,
            label,
            started_at,
            stopped,
            handle,
        }
    }

    pub fn finish_clear(mut self) {
        self.stop_internal();
    }

    pub fn finish_receipt(mut self, summary: &str) {
        let elapsed =
            format_duration_ms(u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(0));
        self.stop_internal();
        if self.style.animate_stderr {
            let mut err = io::stderr();
            let _ = writeln!(
                err,
                "  {} {} {}",
                self.style.paint_err("32", "✔"),
                summary,
                self.style.paint_err("2", &format!("({elapsed})"))
            );
            let _ = err.flush();
        }
        let _ = &self.label;
    }

    fn stop_internal(&mut self) {
        if !self.stopped.swap(true, Ordering::SeqCst) {
            if let Some(h) = self.handle.take() {
                h.abort();
            }
            if self.style.animate_stderr {
                let mut err = io::stderr();
                let _ = write!(err, "\r\x1b[2K\x1b[?25h");
                let _ = err.flush();
            }
        }
    }
}

impl Drop for SpinnerTask {
    fn drop(&mut self) {
        self.stop_internal();
    }
}

#[derive(Debug)]
enum ActiveStatus {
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

struct TurnUiState {
    style: TerminalStyle,
    debug: bool,
    frame_idx: usize,
    active: Option<ActiveStatus>,
    cursor_hidden: bool,
    live_line_drawn: bool,
    stdout_at_line_start: bool,
    printed_stream_header_gap: bool,
    stopped: bool,
    /// Sum of the model steps seen this turn; the footer's timing falls back to it.
    turn_usage: TokenUsage,
}

impl TurnUiState {
    fn new(style: TerminalStyle, debug: bool) -> Self {
        Self {
            style,
            debug,
            frame_idx: 0,
            active: None,
            cursor_hidden: false,
            live_line_drawn: false,
            stdout_at_line_start: true,
            printed_stream_header_gap: false,
            stopped: false,
            turn_usage: TokenUsage::default(),
        }
    }

    fn ensure_cursor_hidden(&mut self, err: &mut impl Write) {
        if self.style.animate_stderr && !self.cursor_hidden {
            let _ = write!(err, "\x1b[?25l");
            self.cursor_hidden = true;
        }
    }

    fn clear_live_line(&mut self, err: &mut impl Write) {
        if self.style.animate_stderr && self.live_line_drawn {
            let _ = write!(err, "\r\x1b[2K");
            let _ = err.flush();
            self.live_line_drawn = false;
        }
    }

    fn ensure_stdout_newline(&mut self) {
        if !self.stdout_at_line_start {
            let mut out = io::stdout();
            let _ = writeln!(out);
            let _ = out.flush();
            self.stdout_at_line_start = true;
        }
    }

    fn collapse_thinking_if_active(&mut self, err: &mut impl Write) {
        let Some(ActiveStatus::Thinking {
            role_label,
            think,
            is_cloud,
            step,
            max_steps,
            started_at,
            reasoning_buf,
            stable_preview,
            ..
        }) = self.active.take()
        else {
            return;
        };

        self.clear_live_line(err);
        let elapsed_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(0);
        let has_reasoning = !reasoning_buf.trim().is_empty();

        if self.style.animate_stderr && (has_reasoning || elapsed_ms >= 350) {
            self.ensure_stdout_newline();
            let dur = format_duration_ms(elapsed_ms);
            let step_tag = if self.debug && max_steps > 1 {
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
            let tail = if !stable_preview.is_empty() {
                format!(" — {}", truncate_visible(&stable_preview, 64))
            } else {
                String::new()
            };
            let glyph = self.style.paint_err("35", "✦");
            let text = self.style.paint_err("2", &format!("{detail}{tail}"));
            let _ = writeln!(err, "  {glyph} {text}");
            let _ = err.flush();
        }
    }

    fn render_tick(&mut self) {
        if self.stopped || !self.style.animate_stderr || self.active.is_none() {
            return;
        }

        self.ensure_stdout_newline();
        let Some(ref status) = self.active else {
            return;
        };
        let spin = SPINNER_FRAMES[self.frame_idx % SPINNER_FRAMES.len()];
        self.frame_idx = self.frame_idx.wrapping_add(1);

        let max_cols = self.style.term_cols.saturating_sub(4);
        let formatted = match status {
            ActiveStatus::Phase { label, started_at } => {
                let dur = format_duration_ms(
                    u64::try_from(started_at.elapsed().as_millis()).unwrap_or(0),
                );
                let plain =
                    truncate_visible(&format!("{label}… ({dur})"), max_cols.saturating_sub(4));
                format!(
                    "  {} {}",
                    self.style.paint_err("1;36", spin),
                    self.style.paint_err("2", &plain)
                )
            }
            ActiveStatus::Thinking {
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
                    format!(" · ~{approx_tok} tok · {tps:.0}t/s")
                } else {
                    String::new()
                };
                let step_part = if self.debug && *max_steps > 1 {
                    format!(" [{step}/{max_steps}]")
                } else {
                    String::new()
                };
                let ctx_part = if *est_input_tokens > 0 && *max_ctx_tokens > 0 {
                    let pct = ((*est_input_tokens * 100) / *max_ctx_tokens).min(100);
                    format!(" · ctx {pct}%")
                } else {
                    String::new()
                };
                let badge = if *is_cloud {
                    format!("{role_label} · {dur}{rate_part}")
                } else {
                    format!("{} · {dur}{rate_part}{ctx_part}", think.as_ollama_str())
                };
                let prefix_plain = format!("  {spin} {role_label}{step_part} ({badge})");
                let prefix_len = prefix_plain.chars().count();

                let spinner_col = if *is_cloud { "1;35" } else { "1;36" };
                let styled_prefix = format!(
                    "  {} {}{} {}",
                    self.style.paint_err(spinner_col, spin),
                    self.style.paint_err("1;37", role_label),
                    self.style.paint_err("2", &step_part),
                    self.style.paint_err("2", &format!("({badge})"))
                );

                if !stable_preview.is_empty() && max_cols > prefix_len + 8 {
                    let avail = max_cols.saturating_sub(prefix_len + 3);
                    let clipped = truncate_visible(stable_preview, avail);
                    format!(
                        "{styled_prefix} {} {}",
                        self.style.paint_err("2", "·"),
                        self.style.paint_err("2;3", &clipped)
                    )
                } else {
                    let dots = match (self.frame_idx / 4) % 4 {
                        0 => "",
                        1 => ".",
                        2 => "..",
                        _ => "...",
                    };
                    let model_short = truncate_visible(model, 28);
                    format!(
                        "{styled_prefix} {}",
                        self.style.paint_err("2", &format!("· {model_short}{dots}"))
                    )
                }
            }
            ActiveStatus::Tool {
                name,
                summary,
                started_at,
            } => {
                let dur = format_duration_ms(
                    u64::try_from(started_at.elapsed().as_millis()).unwrap_or(0),
                );
                let avail_summary = max_cols.saturating_sub(name.len() + dur.len() + 10);
                let sum_clip = truncate_visible(summary, avail_summary);
                format!(
                    "  {} {} {} {}",
                    self.style.paint_err("1;34", spin),
                    self.style.paint_err("1", name),
                    self.style.paint_err("2", &sum_clip),
                    self.style.paint_err("2", &format!("({dur})"))
                )
            }
        };

        let mut err = io::stderr();
        self.ensure_cursor_hidden(&mut err);
        let _ = write!(err, "\r\x1b[2K{formatted}");
        let _ = err.flush();
        self.live_line_drawn = true;
    }

    fn shutdown(&mut self) {
        if self.stopped {
            return;
        }
        self.stopped = true;
        let mut err = io::stderr();
        self.collapse_thinking_if_active(&mut err);
        self.clear_live_line(&mut err);
        if self.cursor_hidden {
            let _ = write!(err, "\x1b[?25h");
            let _ = err.flush();
            self.cursor_hidden = false;
        }
        self.active = None;
    }
}

/// `println!` panics when stdout is a closed pipe (`devcode -p … | head`), which would skip
/// the session finalize that follows the answer; a reader that went away is not an error.
fn say_out(args: std::fmt::Arguments<'_>) {
    let mut out = io::stdout().lock();
    let _ = out.write_fmt(args);
    let _ = out.write_all(b"\n");
    let _ = out.flush();
}

/// Interactive turn UI session driving the 80ms live status/thinking line and streamed output.
pub struct TurnUiSession {
    style: TerminalStyle,
    state: Arc<Mutex<TurnUiState>>,
    ticker_handle: Option<JoinHandle<()>>,
}

impl TurnUiSession {
    #[must_use]
    pub fn start(debug: bool) -> Self {
        let style = TerminalStyle::detect();
        let state = Arc::new(Mutex::new(TurnUiState::new(style, debug)));

        let ticker_handle = if style.animate_stderr {
            let shared = Arc::clone(&state);
            Some(tokio::spawn(async move {
                let mut interval = tokio::time::interval(TICK_INTERVAL);
                loop {
                    interval.tick().await;
                    if let Ok(mut guard) = shared.lock() {
                        if guard.stopped {
                            break;
                        }
                        guard.render_tick();
                    } else {
                        break;
                    }
                }
            }))
        } else {
            None
        };

        Self {
            style,
            state,
            ticker_handle,
        }
    }

    /// Completes the UI session, prints any unstreamed final answer, and renders a compact turn footer.
    pub fn finish_turn(mut self, report: &TurnReport) {
        self.stop_ticker();

        if !report.streamed_answer && !report.answer.trim().is_empty() {
            if self.style.animate_stderr || self.style.color_stdout {
                say_out(format_args!("\n{}", report.answer));
            } else {
                say_out(format_args!("{}", report.answer));
            }
        } else if report.streamed_answer {
            let needs_nl = self
                .state
                .lock()
                .map(|g| !g.stdout_at_line_start)
                .unwrap_or(true);
            if needs_nl {
                say_out(format_args!(""));
            }
        }

        if self.style.animate_stderr || self.style.color_stdout {
            let route_label = match report.route {
                TaskRouteKind::ScoutOnly => "Scout",
                TaskRouteKind::LocalBuilderWithEscalation => "Builder",
                TaskRouteKind::PlanFirst => "Architect Plan",
                TaskRouteKind::Swarm => "Swarm",
            };
            let dur = format_duration_ms(report.elapsed_ms);
            let seen = self
                .state
                .lock()
                .map(|g| g.turn_usage.clone())
                .unwrap_or_default();
            let tok_part = format!(
                "{}{}",
                format_token_usage(&report.usage),
                format_speed(timed_usage(&report.usage, &seen))
            );
            let esc_part = if report.escalated_to_cloud && report.route != TaskRouteKind::PlanFirst
            {
                format!(" · {}", self.style.paint_out("33", "escalated"))
            } else {
                String::new()
            };

            let meta = format!("─ {route_label} · {} · {dur}{tok_part}", report.model_used);
            say_out(format_args!(
                "\n  {}{}\n",
                self.style.paint_out("2", &meta),
                esc_part
            ));
        }
    }

    pub fn finish_scout_only(
        mut self,
        answer: &str,
        elapsed_ms: u64,
        model: &str,
        think: ThinkLevel,
    ) {
        let was_streamed = self
            .state
            .lock()
            .map(|g| g.printed_stream_header_gap)
            .unwrap_or(false);
        let speed = self
            .state
            .lock()
            .map(|g| format_speed(&g.turn_usage))
            .unwrap_or_default();
        self.stop_ticker();

        if !was_streamed && !answer.trim().is_empty() {
            if self.style.animate_stderr || self.style.color_stdout {
                say_out(format_args!("\n{answer}"));
            } else {
                say_out(format_args!("{answer}"));
            }
        } else if was_streamed {
            let needs_nl = self
                .state
                .lock()
                .map(|g| !g.stdout_at_line_start)
                .unwrap_or(true);
            if needs_nl {
                say_out(format_args!(""));
            }
        }

        if self.style.animate_stderr || self.style.color_stdout {
            let dur = format_duration_ms(elapsed_ms);
            let meta = format!(
                "─ Scout · {model} (think={}) · {dur}{speed}",
                think.as_ollama_str()
            );
            say_out(format_args!("\n  {}\n", self.style.paint_out("2", &meta)));
        }
    }

    fn stop_ticker(&mut self) {
        if let Some(h) = self.ticker_handle.take() {
            h.abort();
        }
        if let Ok(mut guard) = self.state.lock() {
            guard.shutdown();
        }
    }
}

impl Drop for TurnUiSession {
    fn drop(&mut self) {
        self.stop_ticker();
    }
}

impl EventSink for TurnUiSession {
    fn on_event(&self, event: TurnEvent) {
        let Ok(mut guard) = self.state.lock() else {
            return;
        };
        if guard.stopped {
            return;
        }

        match event {
            TurnEvent::PhaseStarted { label } => {
                if !guard.style.animate_stderr {
                    // No live status line (piped output): still say what is happening.
                    let _ = writeln!(io::stderr(), "· {label}");
                }
                let mut err = io::stderr();
                guard.collapse_thinking_if_active(&mut err);
                guard.active = Some(ActiveStatus::Phase {
                    label,
                    started_at: Instant::now(),
                });
                guard.render_tick();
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
                let mut err = io::stderr();
                guard.collapse_thinking_if_active(&mut err);
                guard.printed_stream_header_gap = false;
                guard.active = Some(ActiveStatus::Thinking {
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
                guard.render_tick();
            }
            TurnEvent::ThinkingDelta(delta) => {
                if let Some(ActiveStatus::Thinking {
                    ref mut reasoning_buf,
                    ref mut stable_preview,
                    ..
                }) = guard.active
                {
                    reasoning_buf.push_str(&delta);
                    if let Some(candidate) = extract_rolling_preview(reasoning_buf) {
                        *stable_preview = candidate;
                    }
                }
            }
            TurnEvent::ContentDelta(delta) => {
                if delta.is_empty() {
                    return;
                }
                let mut err = io::stderr();
                guard.collapse_thinking_if_active(&mut err);
                guard.clear_live_line(&mut err);
                guard.active = None;

                let mut out = io::stdout();
                if !guard.printed_stream_header_gap {
                    if guard.style.animate_stderr || guard.style.color_stdout {
                        if guard.stdout_at_line_start {
                            let _ = writeln!(out);
                        } else {
                            let _ = write!(out, "\n\n");
                        }
                    }
                    guard.printed_stream_header_gap = true;
                }
                let _ = write!(out, "{delta}");
                let _ = out.flush();
                guard.stdout_at_line_start = delta.ends_with('\n');
            }
            TurnEvent::ModelTurnFinished { usage, .. } => {
                let mut err = io::stderr();
                guard.collapse_thinking_if_active(&mut err);
                guard.clear_live_line(&mut err);
                guard.active = None;
                guard.turn_usage.accumulate(&usage);
                if guard.debug {
                    if let Some(line) = format_step_timing(&usage) {
                        guard.ensure_stdout_newline();
                        let text = guard.style.paint_err("2", &line);
                        let _ = writeln!(err, "    {text}");
                        let _ = err.flush();
                    }
                }
            }
            TurnEvent::ToolStarted { name, summary, .. } => {
                let mut err = io::stderr();
                guard.collapse_thinking_if_active(&mut err);
                guard.clear_live_line(&mut err);
                guard.ensure_stdout_newline();
                guard.active = Some(ActiveStatus::Tool {
                    name,
                    summary,
                    started_at: Instant::now(),
                });
                guard.render_tick();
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
                let mut err = io::stderr();
                guard.clear_live_line(&mut err);
                guard.active = None;
                guard.ensure_stdout_newline();

                if guard.style.animate_stderr {
                    let icon = if is_error {
                        guard.style.paint_err("31", "✘")
                    } else {
                        guard.style.paint_err("32", "✔")
                    };
                    let dur = format_duration_ms(elapsed_ms);
                    let kb = if output_bytes >= 1024 {
                        format!("{:.1} KB", output_bytes as f64 / 1024.0)
                    } else if output_bytes > 0 {
                        format!("{output_bytes} B")
                    } else {
                        String::new()
                    };
                    let status_suffix = if is_error {
                        format!("failed · {dur}")
                    } else if !kb.is_empty() && output_lines >= 2 {
                        format!("{output_lines}L · {kb} · {dur}")
                    } else if !kb.is_empty() {
                        format!("{kb} · {dur}")
                    } else {
                        dur
                    };
                    let sum_part = if summary.is_empty() {
                        String::new()
                    } else {
                        format!(" {}", guard.style.paint_err("2", &summary))
                    };
                    let _ = writeln!(
                        err,
                        "  {icon} {}{sum_part} {}",
                        guard.style.paint_err("1", &name),
                        guard.style.paint_err("2", &format!("({status_suffix})"))
                    );
                    let _ = err.flush();
                }
            }
            TurnEvent::ContextCompacted {
                before_tokens,
                after_tokens,
                compacted_count,
            } => {
                let mut err = io::stderr();
                guard.clear_live_line(&mut err);
                guard.ensure_stdout_newline();
                if guard.style.animate_stderr {
                    let icon = guard.style.paint_err("33", "⟳");
                    let info = guard.style.paint_err(
                        "2",
                        &format!(
                            "Compacted {compacted_count} older tool outputs ({:.1}k → {:.1}k ctx)",
                            before_tokens as f64 / 1_000.0,
                            after_tokens as f64 / 1_000.0
                        ),
                    );
                    let _ = writeln!(err, "  {icon} {info}");
                    let _ = err.flush();
                }
            }
            TurnEvent::Escalating {
                reason,
                cloud_provider,
            } => {
                let mut err = io::stderr();
                guard.collapse_thinking_if_active(&mut err);
                guard.clear_live_line(&mut err);
                guard.ensure_stdout_newline();
                if guard.style.animate_stderr {
                    let badge = guard.style.paint_err("1;33", "⚡ Escalating");
                    let info = guard
                        .style
                        .paint_err("2", &format!("to {cloud_provider} ({reason})"));
                    let _ = writeln!(err, "  {badge} {info}");
                    let _ = err.flush();
                }
            }
            TurnEvent::Whisper(msg) => {
                let mut err = io::stderr();
                guard.clear_live_line(&mut err);
                guard.ensure_stdout_newline();
                let tag = guard.style.paint_err("1;32", "◈ SageOx");
                let body = guard.style.paint_err("2", &msg);
                let _ = writeln!(err, "  {tag} {body}");
                let _ = err.flush();
                guard.render_tick();
            }
        }
    }
}

/// Renders the startup REPL welcome card showing `OxMode`, local Ollama config, and Cloud Lead.
pub fn print_repl_banner(orch: &HybridOrchestrator) {
    let style = TerminalStyle::detect();
    let version = env!("CARGO_PKG_VERSION");

    let (ox_dot, ox_desc) = format_ox_banner_line(&orch.ox, &style);
    let local_dot = style.paint_out("32", "●");
    let local_desc = format!(
        "{} {}",
        orch.config.local_model,
        style.paint_out(
            "2",
            &format!(
                "(scout={} · build={})",
                orch.config.scout_think.as_ollama_str(),
                orch.config.builder_think.as_ollama_str()
            )
        )
    );

    let (cloud_dot, cloud_desc) = if let Some(cloud) = &orch.cloud {
        (
            style.paint_out("36", "●"),
            format!(
                "{} {}",
                cloud.name(),
                style.paint_out("2", &format!("({})", cloud.model_id()))
            ),
        )
    } else {
        (
            style.paint_out("2", "○"),
            style.paint_out("2", "local-only (type `/login` to add a subscription)"),
        )
    };

    let border_top = style.paint_out(
        "2",
        &format!("╭─ devcode v{version} · Ox-First Hybrid Rust Harness"),
    );
    let border_bot = style.paint_out("2", "╰────────────────────────────────────────────────────");
    let pipe = style.paint_out("2", "│");

    let st = orch.repo_cache.last_stats;
    let cache_dot = style.paint_out("32", "●");
    let cache_desc = format!(
        "{} files · {} symbols {}",
        st.total_files,
        st.total_symbols,
        style.paint_out(
            "2",
            &format!("({} disk hits · `/map` to inspect)", st.cache_hits)
        )
    );

    println!("\n{border_top}");
    println!(
        "{pipe}  {:<8} {ox_dot} {ox_desc}",
        style.paint_out("1", "SageOx")
    );
    println!(
        "{pipe}  {:<8} {local_dot} {local_desc}",
        style.paint_out("1", "Local")
    );
    println!(
        "{pipe}  {:<8} {cloud_dot} {cloud_desc}",
        style.paint_out("1", "Cloud")
    );
    println!(
        "{pipe}  {:<8} {cache_dot} {cache_desc}",
        style.paint_out("1", "Cache")
    );
    println!("{border_bot}\n");
}

fn format_ox_banner_line(ox: &OxRuntime, style: &TerminalStyle) -> (String, String) {
    match &ox.mode {
        OxMode::Active(state) => {
            let team = if state.config.team_name.is_empty() {
                "SageOx Team"
            } else {
                &state.config.team_name
            };
            let agent = state
                .prime
                .as_ref()
                .and_then(|p| p.agent_id.as_deref())
                .unwrap_or("unprimed");
            (
                style.paint_out("32", "●"),
                format!(
                    "Active {}",
                    style.paint_out("2", &format!("({team} · agent={agent} · ox plan)"))
                ),
            )
        }
        OxMode::AvailableUninitialized { .. } => (
            style.paint_out("33", "◐"),
            format!(
                "Uninitialized {}",
                style.paint_out("2", "(no .sageox/ — local .devcode/plans/*.md)")
            ),
        ),
        OxMode::Standalone { .. } => (
            style.paint_out("2", "○"),
            style.paint_out("2", "Standalone (local Markdown plans & regex search)"),
        ),
    }
}

/// Extracts the latest meaningful 1-line reasoning snippet from an accumulating thinking buffer.
/// Holds the previous clause briefly when a brand-new line has fewer than 5 characters so the
/// animated thinking line never flickers blank on newlines.
#[must_use]
pub fn extract_rolling_preview(raw_thinking: &str) -> Option<String> {
    let tail_chars = 320usize;
    let total = raw_thinking.chars().count();
    let window: String = if total > tail_chars {
        raw_thinking.chars().skip(total - tail_chars).collect()
    } else {
        raw_thinking.to_string()
    };

    let clauses: Vec<String> = window
        .split('\n')
        .flat_map(|line| line.split(". "))
        .map(|seg| {
            seg.trim()
                .trim_start_matches(['-', '*', '#', '>', '`', ' '])
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|seg| !seg.is_empty())
        .collect();

    if clauses.is_empty() {
        return None;
    }

    let last = &clauses[clauses.len() - 1];
    if last.chars().count() >= 5 || clauses.len() == 1 {
        Some(last.clone())
    } else {
        Some(clauses[clauses.len() - 2].clone())
    }
}

#[must_use]
pub fn truncate_visible(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let clean: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let count = clean.chars().count();
    if count <= max_chars {
        clean
    } else if max_chars == 1 {
        "…".to_string()
    } else {
        let head: String = clean.chars().take(max_chars - 1).collect();
        format!("{head}…")
    }
}

#[must_use]
pub fn format_duration_ms(ms: u64) -> String {
    if ms < 1_000 {
        format!("{ms}ms")
    } else {
        let secs = ms as f64 / 1_000.0;
        format!("{secs:.1}s")
    }
}

pub(crate) fn format_token_usage(u: &TokenUsage) -> String {
    if u.input_tokens == 0 && u.output_tokens == 0 {
        String::new()
    } else {
        format!(" · {}→{} tok", u.input_tokens, u.output_tokens)
    }
}

/// Below this a prompt read or model load is a cache hit, not worth a footer part.
const MIN_SHOWN_MS: u64 = 50;

fn has_timing(u: &TokenUsage) -> bool {
    u.generation_ms > 0 || u.prompt_ms >= MIN_SHOWN_MS || u.load_ms >= MIN_SHOWN_MS
}

/// The turn's reported usage when it carries timing, otherwise the sum of the
/// model steps the UI saw (a report can be totalled from token counts alone).
pub(crate) fn timed_usage<'a>(reported: &'a TokenUsage, seen: &'a TokenUsage) -> &'a TokenUsage {
    if has_timing(reported) || !has_timing(seen) {
        reported
    } else {
        seen
    }
}

/// Footer suffix such as ` · 61 tok/s · prompt 6.5s`; empty without timing
/// data, which is every cloud call.
pub(crate) fn format_speed(u: &TokenUsage) -> String {
    let mut out = String::new();
    if let Some(rate) = u.tokens_per_second() {
        out.push_str(&format!(" · {rate:.0} tok/s"));
    }
    for (label, ms) in [("prompt", u.prompt_ms), ("load", u.load_ms)] {
        if ms >= MIN_SHOWN_MS {
            out.push_str(&format!(" · {label} {:.1}s", ms as f64 / 1_000.0));
        }
    }
    out
}

/// `--debug` line for one model step, e.g. `6012 in · 250 tok @ 67 tok/s, prompt 8.0s`.
pub(crate) fn format_step_timing(u: &TokenUsage) -> Option<String> {
    has_timing(u).then(|| format!("{} in · {}", u.input_tokens, u.timing_summary()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_preview_picks_latest_meaningful_clause_without_newline_flicker() {
        let buf = "First I will inspect Cargo.toml.\nNow checking HybridOrchestrator::run_turn";
        assert_eq!(
            extract_rolling_preview(buf).as_deref(),
            Some("Now checking HybridOrchestrator::run_turn")
        );

        // When a brand-new line has only 2 chars, keep the prior clause until >= 5 chars arrive
        let mid_newline = "Now checking HybridOrchestrator::run_turn\nTh";
        assert_eq!(
            extract_rolling_preview(mid_newline).as_deref(),
            Some("Now checking HybridOrchestrator::run_turn")
        );
    }

    fn usage(input: u64, output: u64, gen_ms: u64, prompt_ms: u64, load_ms: u64) -> TokenUsage {
        TokenUsage {
            input_tokens: input,
            output_tokens: output,
            generation_ms: gen_ms,
            prompt_ms,
            load_ms,
        }
    }

    #[test]
    fn footer_speed_appears_only_with_timing_data() {
        // Cloud usage has token counts and no timing: nothing is added.
        assert_eq!(format_speed(&usage(6_000, 1_300, 0, 0, 0)), "");
        assert_eq!(format_step_timing(&usage(6_000, 1_300, 0, 0, 0)), None);

        let slow_prompt = usage(6_000, 1_300, 21_300, 8_000, 0);
        assert_eq!(format_speed(&slow_prompt), " · 61 tok/s · prompt 8.0s");
        // A cached prompt read (30 ms) is not worth a part; a reload is.
        assert_eq!(
            format_speed(&usage(12_000, 670, 10_000, 30, 2_100)),
            " · 67 tok/s · load 2.1s"
        );
        assert!(!format_speed(&slow_prompt).contains('\n'));
    }

    #[test]
    fn debug_step_line_has_input_size_rate_and_prompt_time() {
        assert_eq!(
            format_step_timing(&usage(6_012, 250, 3_731, 8_000, 0)).as_deref(),
            Some("6012 in · 250 tok @ 67 tok/s, prompt 8.0s")
        );
    }

    #[test]
    fn footer_timing_prefers_the_report_and_falls_back_to_seen_steps() {
        let untimed = usage(6_000, 1_300, 0, 0, 0);
        let seen = usage(6_000, 1_300, 21_300, 8_000, 0);
        let timed = usage(100, 50, 1_000, 0, 0);
        assert_eq!(timed_usage(&untimed, &seen), &seen);
        assert_eq!(timed_usage(&timed, &seen), &timed);
        assert_eq!(timed_usage(&untimed, &TokenUsage::default()), &untimed);
    }

    #[test]
    fn truncate_visible_enforces_single_line_width_cap() {
        let long =
            "inspecting\n  crates/devcode-providers/src/ollama.rs   for streaming NDJSON chunks";
        let clipped = truncate_visible(long, 32);
        assert!(!clipped.contains('\n'));
        assert!(clipped.chars().count() <= 32);
        assert!(clipped.ends_with('…'));
    }
}
