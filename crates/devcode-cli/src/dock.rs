use std::collections::VecDeque;
use std::fmt::Write as FmtWrite;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event as CtEvent, KeyCode, KeyEvent,
    KeyEventKind, KeyModifiers,
};
use crossterm::execute;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use devcode_core::{
    EventSink, QuestionAnswer, QuestionResponse, ThinkLevel, TokenUsage, TurnEvent, UserQuestion,
};
use devcode_router::{TaskRouteKind, TurnReport};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use unicode_width::UnicodeWidthChar;

use crate::composer::{layout_composer_rows, ComposerAction, LineComposer};
use crate::ui::{
    extract_rolling_preview, format_duration_ms, format_speed, format_step_timing,
    format_token_usage, timed_usage, truncate_visible, TerminalStyle,
};

const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

#[derive(Debug)]
pub enum TermEvent {
    Key(KeyEvent),
    Paste(String),
    Resize(u16, u16),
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

struct SlideState {
    cursor: usize,
    selected: Vec<bool>,
    custom_text: String,
    editing_custom: bool,
    answered: bool,
}

enum QuestionAction {
    Redraw,
    Finished(QuestionResponse),
}

struct ActiveQuestionPrompt {
    questions: Vec<UserQuestion>,
    slide_idx: usize,
    slides: Vec<SlideState>,
    respond: Option<Box<dyn FnOnce(QuestionResponse) + Send>>,
}

impl ActiveQuestionPrompt {
    fn new(
        questions: Vec<UserQuestion>,
        respond: Box<dyn FnOnce(QuestionResponse) + Send>,
    ) -> Self {
        let slides = questions
            .iter()
            .map(|q| SlideState {
                cursor: 0,
                selected: vec![false; q.options.len()],
                custom_text: String::new(),
                editing_custom: false,
                answered: false,
            })
            .collect();
        Self {
            questions,
            slide_idx: 0,
            slides,
            respond: Some(respond),
        }
    }

    fn current_answers(&self) -> Vec<QuestionAnswer> {
        self.questions
            .iter()
            .zip(self.slides.iter())
            .map(|(q, s)| {
                let mut selected: Vec<String> = q
                    .options
                    .iter()
                    .zip(s.selected.iter())
                    .filter(|&(_, &checked)| checked)
                    .map(|(opt, _)| opt.label.clone())
                    .collect();
                let custom = if !s.custom_text.trim().is_empty() {
                    Some(s.custom_text.trim().to_string())
                } else {
                    None
                };
                if selected.is_empty() && custom.is_none() {
                    if let Some(opt) = q.options.get(s.cursor) {
                        selected.push(opt.label.clone());
                    }
                }
                QuestionAnswer {
                    question: q.question.clone(),
                    selected,
                    custom,
                }
            })
            .collect()
    }

    fn advance_or_finish(&mut self) -> QuestionAction {
        if self.slide_idx + 1 < self.questions.len() {
            self.slide_idx += 1;
            QuestionAction::Redraw
        } else {
            QuestionAction::Finished(QuestionResponse::Answered(self.current_answers()))
        }
    }

    fn handle_paste(&mut self, text: &str) -> QuestionAction {
        if let Some(slide) = self.slides.get_mut(self.slide_idx) {
            let clean = text.replace(['\r', '\n'], " ");
            if !clean.is_empty() {
                slide.editing_custom = true;
                slide.cursor = self.questions[self.slide_idx].options.len();
                slide.custom_text.push_str(&clean);
            }
        }
        QuestionAction::Redraw
    }

    fn handle_key(&mut self, key: KeyEvent) -> QuestionAction {
        if key.kind == KeyEventKind::Release {
            return QuestionAction::Redraw;
        }
        let Some(q) = self.questions.get(self.slide_idx) else {
            return QuestionAction::Finished(QuestionResponse::Cancelled);
        };
        let other_idx = q.options.len();
        let multi = q.multi_select;
        let slide = &mut self.slides[self.slide_idx];

        if slide.editing_custom {
            match key.code {
                KeyCode::Esc => {
                    slide.editing_custom = false;
                    return QuestionAction::Redraw;
                }
                KeyCode::Backspace => {
                    slide.custom_text.pop();
                    return QuestionAction::Redraw;
                }
                KeyCode::Enter => {
                    slide.editing_custom = false;
                    if !slide.custom_text.trim().is_empty() {
                        if !multi {
                            slide.selected.fill(false);
                        }
                        slide.answered = true;
                        return self.advance_or_finish();
                    }
                    return QuestionAction::Redraw;
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    slide.custom_text.push(c);
                    return QuestionAction::Redraw;
                }
                _ => return QuestionAction::Redraw,
            }
        }

        let total_rows = other_idx + 1;
        match key.code {
            KeyCode::Esc => QuestionAction::Finished(QuestionResponse::Cancelled),
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                QuestionAction::Finished(QuestionResponse::Cancelled)
            }
            KeyCode::Up | KeyCode::Char('k') => {
                slide.cursor = if slide.cursor == 0 {
                    total_rows.saturating_sub(1)
                } else {
                    slide.cursor - 1
                };
                QuestionAction::Redraw
            }
            KeyCode::Down | KeyCode::Char('j') => {
                slide.cursor = (slide.cursor + 1) % total_rows;
                QuestionAction::Redraw
            }
            KeyCode::Left | KeyCode::BackTab => {
                if self.questions.len() > 1 {
                    self.slide_idx = if self.slide_idx == 0 {
                        self.questions.len() - 1
                    } else {
                        self.slide_idx - 1
                    };
                }
                QuestionAction::Redraw
            }
            KeyCode::Right | KeyCode::Tab => {
                if self.questions.len() > 1 {
                    self.slide_idx = (self.slide_idx + 1) % self.questions.len();
                }
                QuestionAction::Redraw
            }
            KeyCode::Char(' ') => {
                if slide.cursor == other_idx {
                    slide.editing_custom = true;
                } else if let Some(slot) = slide.selected.get_mut(slide.cursor) {
                    if multi {
                        *slot = !*slot;
                    } else {
                        slide.selected.fill(false);
                        slide.selected[slide.cursor] = true;
                    }
                    slide.answered = true;
                }
                QuestionAction::Redraw
            }
            KeyCode::Char(d) if d.is_ascii_digit() && d != '0' => {
                let idx = (d as usize) - ('1' as usize);
                if idx < total_rows {
                    slide.cursor = idx;
                    if idx == other_idx {
                        slide.editing_custom = true;
                        return QuestionAction::Redraw;
                    }
                    if multi {
                        slide.selected[idx] = !slide.selected[idx];
                        slide.answered = true;
                        return QuestionAction::Redraw;
                    }
                    slide.selected.fill(false);
                    slide.selected[idx] = true;
                    slide.custom_text.clear();
                    slide.answered = true;
                    return self.advance_or_finish();
                }
                QuestionAction::Redraw
            }
            KeyCode::Enter => {
                if slide.cursor == other_idx {
                    if slide.custom_text.trim().is_empty() {
                        slide.editing_custom = true;
                        return QuestionAction::Redraw;
                    }
                    slide.answered = true;
                    return self.advance_or_finish();
                }
                if !multi {
                    slide.selected.fill(false);
                    if let Some(slot) = slide.selected.get_mut(slide.cursor) {
                        *slot = true;
                    }
                    slide.custom_text.clear();
                } else if !slide.selected.iter().any(|&v| v) {
                    if let Some(slot) = slide.selected.get_mut(slide.cursor) {
                        *slot = true;
                    }
                }
                slide.answered = true;
                self.advance_or_finish()
            }
            _ => QuestionAction::Redraw,
        }
    }
}

/// Bar context supplied once by the orchestrator at REPL startup.
#[derive(Debug, Clone, Default)]
pub struct DockContext {
    pub session_id: String,
    pub cloud_name: Option<String>,
    pub ox_label: String,
    pub agents: Vec<DockAgent>,
    pub worktree: Option<DockWorktree>,
    pub top_bar_template: String,
    pub top_bar_enabled: bool,
    pub bottom_bar_enabled: bool,
}

/// One subagent shown in the top/bottom bars (label = research/coding/orchestrator).
#[derive(Debug, Clone)]
pub struct DockAgent {
    pub label: String,
    pub model: String,
}

/// Git worktree shown in the bottom bar.
#[derive(Debug, Clone)]
pub struct DockWorktree {
    pub branch: String,
    pub path: PathBuf,
    pub base_ref: String,
    pub ahead: usize,
}

impl DockWorktree {
    fn refresh_ahead(&mut self) {
        let range = format!("{}..HEAD", self.base_ref);
        self.ahead = std::process::Command::new("git")
            .args(["rev-list", "--count", &range])
            .current_dir(&self.path)
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
    }
}

struct DockShared {
    style: TerminalStyle,
    top_bar_template: String,
    top_bar_enabled: bool,
    bottom_bar_enabled: bool,
    agents: Vec<DockAgent>,
    worktree: Option<DockWorktree>,
    session_id: String,
    cloud_name: Option<String>,
    ox_label: String,
    ctx_pct: Option<u8>,
    active_agent: Option<String>,
    total_reads: usize,
    total_edits: usize,
    cols: usize,
    /// Terminal height; 0 when unknown (dock is then not clamped).
    rows: usize,
    is_tty: bool,
    raw_active: bool,
    think: ThinkLevel,
    agent_busy: bool,
    frame_idx: usize,
    status: Option<DockStatus>,
    active_question: Option<ActiveQuestionPrompt>,
    queued: VecDeque<String>,
    composer: LineComposer,
    transient_notice: Option<(String, Instant)>,
    streaming_partial: String,
    printed_stream_gap: bool,
    debug: bool,
    show_thinking: bool,
    pending_scrollback: Vec<String>,
    dock_drawn: bool,
    cursor_row_in_dock: usize,
    turn_reads: usize,
    turn_edits: usize,
    turn_usage: TokenUsage,
}

impl DockShared {
    fn new(think: ThinkLevel, is_tty: bool, debug: bool) -> Self {
        let style = TerminalStyle::detect();
        let size = crossterm::terminal::size().ok();
        let cols = size
            .map(|(w, _)| usize::from(w))
            .filter(|&c| c >= 30)
            .unwrap_or(style.term_cols);
        let rows = size.map_or(0, |(_, h)| usize::from(h));

        Self {
            style,
            cols,
            rows,
            is_tty,
            raw_active: false,
            think,
            agent_busy: false,
            frame_idx: 0,
            status: None,
            active_question: None,
            queued: VecDeque::new(),
            composer: LineComposer::new(),
            transient_notice: None,
            streaming_partial: String::new(),
            printed_stream_gap: false,
            debug,
            show_thinking: false,
            pending_scrollback: Vec::new(),
            dock_drawn: false,
            cursor_row_in_dock: 0,
            turn_reads: 0,
            turn_edits: 0,
            turn_usage: TokenUsage::default(),
            top_bar_template: String::new(),
            top_bar_enabled: true,
            bottom_bar_enabled: true,
            agents: Vec::new(),
            worktree: None,
            session_id: String::new(),
            cloud_name: None,
            ox_label: String::new(),
            ctx_pct: None,
            active_agent: None,
            total_reads: 0,
            total_edits: 0,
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

    /// Resets everything that only makes sense while a turn is running. Interrupts and errors
    /// drop the turn future mid-step, so no `ModelTurnFinished` arrives to do it.
    fn end_turn_state(&mut self) {
        self.status = None;
        self.active_agent = None;
        self.active_question = None;
        self.agent_busy = false;
    }

    /// Moves queued follow-ups back into the composer (ahead of any draft) so they do not
    /// auto-run after a turn that was interrupted or failed.
    fn restore_queued_to_composer(&mut self) {
        if self.queued.is_empty() {
            return;
        }
        let mut restored: Vec<String> = self.queued.drain(..).collect();
        if !self.composer.is_empty() {
            restored.push(self.composer.text().to_string());
        }
        self.composer.set_text(restored.join("\n"));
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
            if self.show_thinking {
                for line in reasoning_buf.lines().take(200) {
                    let line =
                        truncate_visible(line.trim_end(), self.cols.saturating_sub(6).max(20));
                    if !line.is_empty() {
                        self.pending_scrollback.push(format!(
                            "  {} {}",
                            self.paint("2", "│"),
                            self.paint("2", &line)
                        ));
                    }
                }
                if reasoning_buf.lines().count() > 200 {
                    self.pending_scrollback
                        .push(self.paint("2", "  … (thinking truncated)"));
                }
            }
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

        // 0. Customizable top bar (above the input box)
        if let Some(row) = self.format_top_bar(cols) {
            dock_rows.push(row);
        }

        // 1. Live partial streamed assistant line (when mid-line before `\n`)
        if !self.streaming_partial.is_empty() {
            let shown = dock_display_text(&self.streaming_partial);
            for wrapped in wrap_plain_line(&shown, cols.saturating_sub(1)) {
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

        // 5. Interactive Question Selector OR Persistent Composer
        let (target_cursor_row, target_cursor_col) = if let Some(ref qp) = self.active_question {
            let q_rows = self.format_question_selector_rows(qp, cols);
            dock_rows.extend(q_rows);
            (dock_rows.len().saturating_sub(1), 0)
        } else {
            let pre_composer_count = dock_rows.len();
            let (comp_rows, comp_cursor_row, comp_cursor_col) =
                layout_composer_rows(self.think, &self.composer, self.style.color_stdout, cols);
            dock_rows.extend(comp_rows);
            let target_cursor_row = pre_composer_count + comp_cursor_row;
            let target_cursor_col = comp_cursor_col;

            // 6. Live `/` slash-command & skill autocomplete dropdown OR subtle bottom helper bar
            if !self.agent_busy {
                if let Some((matches, selected)) = self.composer.active_slash_menu() {
                    let menu_rows = self.format_slash_menu_rows(&matches, selected, cols);
                    dock_rows.extend(menu_rows);
                } else if let Some((ref msg, _)) = self.transient_notice {
                    let clipped = truncate_visible(msg, cols.saturating_sub(4));
                    dock_rows.push(format!("  {}", self.paint("33", &clipped)));
                } else if self.composer.is_empty() {
                    let hint =
                        "/ commands & skills · Tab complete · Ctrl+J newline · Ctrl+C ×2 quit";
                    dock_rows.push(format!(
                        "  {}",
                        self.paint("2", &truncate_visible(hint, cols.saturating_sub(4)))
                    ));
                }
            } else if let Some((ref msg, _)) = self.transient_notice {
                let clipped = truncate_visible(msg, cols.saturating_sub(4));
                dock_rows.push(format!("  {}", self.paint("33", &clipped)));
            } else {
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
            }
            (target_cursor_row, target_cursor_col)
        };

        // 7. Bottom status bar: agents, edits, worktree/branch
        if let Some(row) = self.format_bottom_bar(cols) {
            dock_rows.push(row);
        }

        // A dock taller than the screen cannot be erased with cursor-up: the overflow would be
        // left in scrollback and reprinted on every frame.
        let max_rows = if self.rows == 0 {
            usize::MAX
        } else {
            self.rows.saturating_sub(1).max(3)
        };
        let (mut dock_rows, target_cursor_row, hidden_above) =
            clamp_dock_rows(dock_rows, target_cursor_row, max_rows);
        if hidden_above > 0 && target_cursor_row > 0 {
            dock_rows[0] = self.paint("2", &format!("  … +{hidden_above} rows above"));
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

    fn agent_chip(&self, agent: &DockAgent) -> String {
        let running = self.active_agent.as_deref() == Some(agent.label.as_str());
        let dot = if running {
            self.paint("1;32", "●")
        } else {
            self.paint("2", "○")
        };
        let label = if running {
            self.paint("1;36", &agent.label)
        } else {
            self.paint("2", &agent.label)
        };
        format!("{dot} {label} {}", self.paint("2", &agent.model))
    }

    fn format_top_bar(&self, cols: usize) -> Option<String> {
        if !self.top_bar_enabled || self.top_bar_template.trim().is_empty() {
            return None;
        }
        let agents = self
            .agents
            .iter()
            .map(|a| self.agent_chip(a))
            .collect::<Vec<_>>()
            .join("  ");
        let model = self
            .agents
            .iter()
            .find(|a| a.label == "coding")
            .map_or_else(String::new, |a| a.model.clone());
        let cloud = self
            .cloud_name
            .clone()
            .unwrap_or_else(|| "local only".to_string());
        let rendered = self
            .top_bar_template
            .replace("{agents}", &agents)
            .replace("{session}", &self.session_id)
            .replace("{model}", &model)
            .replace("{think}", self.think.as_ollama_str())
            .replace("{cloud}", &cloud)
            .replace("{ox}", &self.ox_label)
            .replace(
                "{ctx}",
                &self
                    .ctx_pct
                    .map_or_else(|| "—".to_string(), |p| p.to_string()),
            )
            .replace("{debug}", if self.debug { "debug" } else { "" })
            .replace(
                "{thinking}",
                if self.show_thinking {
                    "thinking: on"
                } else {
                    ""
                },
            );
        Some(self.paint(
            "2",
            &format!(
                " {}",
                truncate_visible(rendered.trim(), cols.saturating_sub(2))
            ),
        ))
    }

    fn format_bottom_bar(&self, cols: usize) -> Option<String> {
        if !self.bottom_bar_enabled {
            return None;
        }
        let mut parts: Vec<String> = Vec::new();
        for agent in &self.agents {
            let running = self.active_agent.as_deref() == Some(agent.label.as_str());
            parts.push(if running {
                format!(
                    "{} {}",
                    self.paint("1;32", "●"),
                    self.paint("1;36", &format!("{} running", agent.label))
                )
            } else {
                format!("{} {}", self.paint("2", "○"), self.paint("2", &agent.label))
            });
        }
        if self.total_reads > 0 || self.total_edits > 0 {
            parts.push(format!(
                "reads {} · edits {}",
                self.total_reads, self.total_edits
            ));
        }
        if let Some(wt) = &self.worktree {
            let ahead = if wt.ahead > 0 {
                format!(" +{}", wt.ahead)
            } else {
                String::new()
            };
            parts.push(format!("⎇ {}{}", wt.branch, ahead));
        }
        if self.show_thinking {
            parts.push("thinking: on".to_string());
        }
        if self.debug {
            parts.push("debug".to_string());
        }
        if parts.is_empty() {
            return None;
        }
        Some(self.paint(
            "2",
            &format!(
                " {}",
                truncate_visible(&parts.join("  ·  "), cols.saturating_sub(2))
            ),
        ))
    }

    fn format_slash_menu_rows(
        &self,
        matches: &[crate::composer::SlashMenuEntry],
        selected: usize,
        cols: usize,
    ) -> Vec<String> {
        const MAX_VISIBLE: usize = 8;
        let total = matches.len();
        let window_start = if total <= MAX_VISIBLE {
            0
        } else {
            let half = MAX_VISIBLE / 2;
            selected
                .saturating_sub(half)
                .min(total.saturating_sub(MAX_VISIBLE))
        };
        let window_end = (window_start + MAX_VISIBLE).min(total);

        let cmd_col_w = matches[window_start..window_end]
            .iter()
            .map(|e| e.command.len())
            .max()
            .unwrap_or(10)
            .clamp(12, 26);
        let desc_max = cols.saturating_sub(cmd_col_w + 8).max(16);

        let mut rows = Vec::with_capacity((window_end - window_start) + 1);
        for (idx, entry) in matches
            .iter()
            .enumerate()
            .skip(window_start)
            .take(window_end - window_start)
        {
            let is_sel = idx == selected;
            let padded_cmd = format!("{:<width$}", entry.command, width = cmd_col_w);
            let desc_text = truncate_visible(
                &entry
                    .description
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
                desc_max,
            );
            let row = if is_sel {
                format!(
                    "  {} {}  {}",
                    self.paint("1;36", "▸"),
                    self.paint("1;36", &padded_cmd),
                    self.paint("0", &desc_text)
                )
            } else {
                let cmd_color = if entry.is_skill { "36" } else { "2" };
                format!(
                    "    {}  {}",
                    self.paint(cmd_color, &padded_cmd),
                    self.paint("2", &desc_text)
                )
            };
            rows.push(row);
        }

        let pos_note = if total > MAX_VISIBLE {
            format!("  ({}/{total})", selected + 1)
        } else {
            String::new()
        };
        let footer = format!("↑↓ navigate · Tab insert · Enter run · Esc dismiss{pos_note}");
        rows.push(format!(
            "  {}",
            self.paint("2", &truncate_visible(&footer, cols.saturating_sub(4)))
        ));
        rows
    }

    fn format_question_selector_rows(&self, qp: &ActiveQuestionPrompt, cols: usize) -> Vec<String> {
        let mut rows = Vec::new();
        let max_w = cols.saturating_sub(6);

        // Slide tab bar
        if qp.questions.len() > 1 {
            let tabs: Vec<String> = qp
                .questions
                .iter()
                .enumerate()
                .map(|(i, q)| {
                    let marker = if qp.slides[i].answered { "✓" } else { "○" };
                    let label = q
                        .header
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .map(str::trim)
                        .unwrap_or("Question");
                    let chip = format!(" {}/{} {} {} ", i + 1, qp.questions.len(), marker, label);
                    if i == qp.slide_idx {
                        self.paint("1;36", &format!("[{chip}]"))
                    } else {
                        self.paint("2", &format!(" {chip} "))
                    }
                })
                .collect();
            rows.push(format!("  {}", tabs.join(" ")));
        } else if let Some(hdr) = qp.questions[0].header.as_deref().filter(|s| !s.is_empty()) {
            rows.push(format!("  {}", self.paint("1;36", &format!("[ {hdr} ]"))));
        }

        let q = &qp.questions[qp.slide_idx];
        let slide = &qp.slides[qp.slide_idx];
        rows.push(format!(
            "  {} {}",
            self.paint("1;33", "?"),
            self.paint("1", &truncate_visible(&q.question, max_w))
        ));

        for (idx, opt) in q.options.iter().enumerate() {
            let focused = slide.cursor == idx && !slide.editing_custom;
            let pointer = if focused {
                self.paint("1;36", "❯")
            } else {
                " ".to_string()
            };
            let mark = if q.multi_select {
                if slide.selected[idx] {
                    "[x]"
                } else {
                    "[ ]"
                }
            } else if slide.selected[idx] {
                "●"
            } else {
                "○"
            };
            let num = idx + 1;
            let desc = opt
                .description
                .as_deref()
                .filter(|d| !d.trim().is_empty())
                .map(|d| format!(" — {}", d.trim()))
                .unwrap_or_default();
            let line = truncate_visible(
                &format!("{num}. {mark} {}{desc}", opt.label),
                max_w.saturating_sub(2),
            );
            let styled = if focused {
                self.paint("1;36", &line)
            } else {
                line
            };
            rows.push(format!("  {pointer} {styled}"));
        }

        // Built-in "Other (type custom answer…)" row
        let other_idx = q.options.len();
        let other_focused = slide.cursor == other_idx;
        let pointer = if other_focused {
            self.paint("1;36", "❯")
        } else {
            " ".to_string()
        };
        let other_num = other_idx + 1;
        let other_line = if slide.editing_custom {
            format!("{other_num}. Other: {}▌", slide.custom_text)
        } else if !slide.custom_text.trim().is_empty() {
            format!("{other_num}. ● Other: {}", slide.custom_text.trim())
        } else {
            format!("{other_num}. Other (type custom answer…)")
        };
        let styled_other = if other_focused {
            self.paint(
                "1;36",
                &truncate_visible(&other_line, max_w.saturating_sub(2)),
            )
        } else {
            self.paint("2", &truncate_visible(&other_line, max_w.saturating_sub(2)))
        };
        rows.push(format!("  {pointer} {styled_other}"));

        // Footer controls
        let footer = if slide.editing_custom {
            "Type custom answer · Enter confirm · Esc back"
        } else if qp.questions.len() > 1 {
            if q.multi_select {
                "↑/↓ move · Space toggle · ←/→ slides · Enter confirm · Esc cancel"
            } else {
                "↑/↓ or 1-9 select · ←/→ slides · Enter confirm · Esc cancel"
            }
        } else if q.multi_select {
            "↑/↓ move · Space toggle · Enter confirm · Esc cancel"
        } else {
            "↑/↓ or 1-9 select · Enter confirm · Esc cancel"
        };
        rows.push(format!(
            "  {}",
            self.paint("2", &truncate_visible(footer, cols.saturating_sub(4)))
        ));

        rows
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

                let step_part = if self.debug && *max_steps > 1 {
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

/// Keeps the `max_rows` window of `rows` that contains `cursor_row`, preferring the bottom of
/// the dock. Returns the kept rows, the cursor row inside them, and how many rows were cut above.
fn clamp_dock_rows(
    mut rows: Vec<String>,
    cursor_row: usize,
    max_rows: usize,
) -> (Vec<String>, usize, usize) {
    let max_rows = max_rows.max(1);
    if rows.len() <= max_rows {
        return (rows, cursor_row, 0);
    }
    let cursor_row = cursor_row.min(rows.len() - 1);
    let start = (rows.len() - max_rows).min(cursor_row);
    rows.truncate(start + max_rows);
    rows.drain(..start);
    (rows, cursor_row - start, start)
}

/// Tabs and other control characters have no reliable column width, which breaks the dock's
/// row accounting. Tabs become four spaces and the rest are dropped (display only).
fn dock_display_text(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.contains(char::is_control) {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        if ch == '\t' {
            out.push_str("    ");
        } else if !ch.is_control() {
            out.push(ch);
        }
    }
    std::borrow::Cow::Owned(out)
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
                guard.active_agent = Some(
                    match role_label.as_str() {
                        "Scout" => "research",
                        "Builder" => "coding",
                        "Architect" => "orchestrator",
                        _ => role_label.as_str(),
                    }
                    .to_string(),
                );
                if let Some(pct) = est_input_tokens
                    .checked_mul(100)
                    .and_then(|n| n.checked_div(max_ctx_tokens))
                {
                    guard.ctx_pct = Some(pct.min(100) as u8);
                }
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
            TurnEvent::ModelTurnFinished { usage, .. } => {
                guard.active_agent = None;
                guard.collapse_thinking_if_active();
                guard.flush_streaming_partial_to_scrollback();
                guard.status = None;
                guard.turn_usage.accumulate(&usage);
                if guard.debug {
                    if let Some(line) = format_step_timing(&usage) {
                        let text = guard.paint("2", &line);
                        guard.pending_scrollback.push(format!("    {text}"));
                    }
                }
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
                    guard.total_reads += 1;
                } else if matches!(name.as_str(), "edit_file" | "write_file") && !is_error {
                    guard.turn_edits += 1;
                    guard.total_edits += 1;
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

    fn prompt_user_questions(
        &self,
        questions: Vec<UserQuestion>,
        respond: Box<dyn FnOnce(QuestionResponse) + Send>,
    ) -> bool {
        let Ok(mut guard) = self.shared.lock() else {
            return false;
        };
        if !guard.is_tty || questions.is_empty() {
            return false;
        }
        guard.collapse_thinking_if_active();
        guard.flush_streaming_partial_to_scrollback();
        guard.status = None;
        guard.active_question = Some(ActiveQuestionPrompt::new(questions, respond));
        guard.render();
        true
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
    pub fn enter(initial_think: ThinkLevel, debug: bool) -> anyhow::Result<Self> {
        let is_tty =
            io::stdin().is_terminal() && io::stdout().is_terminal() && enable_raw_mode().is_ok();
        let shared = Arc::new(Mutex::new(DockShared::new(initial_think, is_tty, debug)));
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

    /// A dock with no terminal and no reader thread, for tests.
    #[cfg(test)]
    pub(crate) fn headless() -> Self {
        let (_tx, rx) = mpsc::unbounded_channel();
        Self {
            shared: Arc::new(Mutex::new(DockShared::new(ThinkLevel::High, false, false))),
            is_tty: false,
            reader_stop: Arc::new(AtomicBool::new(false)),
            reader_paused: Arc::new(AtomicBool::new(false)),
            reader_thread: None,
            rx,
        }
    }

    /// Supplies top/bottom-bar context from the orchestrator (agents, worktree, session).
    pub fn set_context(&self, ctx: DockContext) {
        if let Ok(mut g) = self.shared.lock() {
            g.session_id = ctx.session_id;
            g.cloud_name = ctx.cloud_name;
            g.ox_label = ctx.ox_label;
            g.agents = ctx.agents;
            g.worktree = ctx.worktree;
            g.top_bar_template = ctx.top_bar_template;
            g.top_bar_enabled = ctx.top_bar_enabled;
            g.bottom_bar_enabled = ctx.bottom_bar_enabled;
            if let Some(wt) = &mut g.worktree {
                wt.refresh_ahead();
            }
            g.render();
        }
    }

    /// Recomputes the bottom-bar `+N ahead` count (call after a turn commits).
    pub fn refresh_worktree(&self) {
        if let Ok(mut g) = self.shared.lock() {
            if let Some(wt) = &mut g.worktree {
                wt.refresh_ahead();
            }
        }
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

    pub fn set_skills(&self, skills: &[devcode_core::skills::SkillMeta]) {
        if let Ok(mut g) = self.shared.lock() {
            g.composer.set_skills(skills);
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
                if let Some(mut qp) = g.active_question.take() {
                    match qp.handle_key(key) {
                        QuestionAction::Redraw => {
                            g.active_question = Some(qp);
                            g.render();
                        }
                        QuestionAction::Finished(resp) => {
                            let summary = match &resp {
                                QuestionResponse::Answered(ans) => {
                                    let icon = g.paint("32", "✔");
                                    format!("  {icon} Answered {} question(s)", ans.len())
                                }
                                QuestionResponse::Cancelled => {
                                    let icon = g.paint("33", "✕");
                                    format!("  {icon} Cancelled question prompt")
                                }
                            };
                            g.pending_scrollback.push(summary);
                            if let Some(cb) = qp.respond.take() {
                                cb(resp);
                            }
                            g.render();
                        }
                    }
                    return ComposerAction::Redraw;
                }
                if matches!(key.code, KeyCode::Char('o'))
                    && key.modifiers.contains(KeyModifiers::CONTROL)
                {
                    g.show_thinking = !g.show_thinking;
                    g.transient_notice = Some((
                        if g.show_thinking {
                            "Thinking: shown (Ctrl+O to hide)".to_string()
                        } else {
                            "Thinking: hidden (Ctrl+O to show)".to_string()
                        },
                        Instant::now(),
                    ));
                    g.render();
                    return ComposerAction::Redraw;
                }
                let action = g.composer.handle_key(key, agent_busy, has_queued);
                if matches!(action, ComposerAction::Redraw) {
                    g.render();
                } else if matches!(action, ComposerAction::Submit(_)) && g.is_tty {
                    // The composer was cleared; without a redraw the submitted text lingers.
                    g.render();
                } else if matches!(action, ComposerAction::ShowCtrlCHint) {
                    g.transient_notice = Some((
                        "Press Ctrl+C again to exit (or type /quit)".to_string(),
                        Instant::now(),
                    ));
                    g.render();
                }
                action
            }
            TermEvent::Paste(text) => {
                if let Some(ref mut qp) = g.active_question {
                    let _ = qp.handle_paste(&text);
                    g.render();
                    return ComposerAction::Redraw;
                }
                g.composer.insert_str(&text);
                g.render();
                ComposerAction::Redraw
            }
            TermEvent::Resize(w, h) => {
                g.cols = usize::from(w).max(30);
                g.rows = usize::from(h);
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
        if next.is_some() {
            g.render();
        }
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
            g.turn_usage = TokenUsage::default();
            g.render();
        }
    }

    pub fn finish_turn(&self, report: &TurnReport) {
        if let Ok(mut g) = self.shared.lock() {
            g.collapse_thinking_if_active();
            g.flush_streaming_partial_to_scrollback();
            g.end_turn_state();

            if !report.streamed_answer && !report.answer.trim().is_empty() {
                g.pending_scrollback.push(String::new());
                g.push_scrollback_block(&report.answer);
            }

            let route_label = match report.route {
                TaskRouteKind::ScoutOnly => "Scout",
                TaskRouteKind::LocalBuilderWithEscalation => "Builder",
                TaskRouteKind::PlanFirst => "Architect Plan",
                TaskRouteKind::Swarm => "Swarm",
            };
            let dur = format_duration_ms(report.elapsed_ms);
            let seen = std::mem::take(&mut g.turn_usage);
            let tok = format!(
                "{}{}",
                format_token_usage(&report.usage),
                format_speed(timed_usage(&report.usage, &seen))
            );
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
            g.end_turn_state();

            if !was_streamed && !answer.trim().is_empty() {
                g.pending_scrollback.push(String::new());
                g.push_scrollback_block(answer);
            }

            let dur = format_duration_ms(elapsed_ms);
            let speed = format_speed(&std::mem::take(&mut g.turn_usage));
            let meta = format!(
                "─ Scout · {model} (think={}) · {dur}{speed}",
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
            g.collapse_thinking_if_active();
            g.flush_streaming_partial_to_scrollback();
            g.end_turn_state();
            g.restore_queued_to_composer();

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
        self.print_error_inner(err_msg, false);
    }

    /// Reports a failed turn. Unlike `print_error`, queued follow-ups go back to the composer
    /// instead of auto-running into the same failure.
    pub fn print_turn_error(&self, err_msg: &str) {
        self.print_error_inner(err_msg, true);
    }

    fn print_error_inner(&self, err_msg: &str, restore_queued: bool) {
        if let Ok(mut g) = self.shared.lock() {
            g.collapse_thinking_if_active();
            g.flush_streaming_partial_to_scrollback();
            g.end_turn_state();
            // Piped stdin is a script: nothing would ever submit a restored composer.
            if restore_queued && g.is_tty && !g.queued.is_empty() {
                let n = g.queued.len();
                g.restore_queued_to_composer();
                g.transient_notice = Some((
                    format!("{n} queued follow-up(s) moved back to the input (turn failed)"),
                    Instant::now(),
                ));
            }
            let prefix = g.paint("1;31", "✘ Error:");
            g.pending_scrollback.push(format!("  {prefix} {err_msg}"));
            g.pending_scrollback.push(String::new());
            g.render();
        }
    }

    #[must_use]
    pub fn is_tty(&self) -> bool {
        self.is_tty
    }

    /// Shows a spinner row for a slow non-turn operation (e.g. an `ox` call from a slash command).
    pub fn begin_status(&self, label: &str) {
        if let Ok(mut g) = self.shared.lock() {
            g.status = Some(DockStatus::Phase {
                label: label.to_string(),
                started_at: Instant::now(),
            });
            g.agent_busy = true;
            g.render();
        }
    }

    pub fn end_status(&self) {
        if let Ok(mut g) = self.shared.lock() {
            g.end_turn_state();
            g.render();
        }
    }

    /// Runs a blocking full-screen-ish picker that reads keys itself. Raw mode stays on; the
    /// dock is erased and its reader thread paused so the two do not race for key events.
    pub async fn run_raw_modal<T>(&self, f: impl FnOnce() -> T) -> T {
        if !self.is_tty {
            return f();
        }
        self.reader_paused.store(true, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(50)).await;
        if let Ok(mut g) = self.shared.lock() {
            let mut clear_buf = String::new();
            g.erase_dock_into(&mut clear_buf);
            let _ = io::stdout().write_all(clear_buf.as_bytes());
            let _ = io::stdout().flush();
            g.raw_active = false;
        }

        let out = f();

        // A modal may have left raw mode; the dock cannot work without it.
        let _ = enable_raw_mode();
        self.reader_paused.store(false, Ordering::SeqCst);
        if let Ok(mut g) = self.shared.lock() {
            g.raw_active = true;
            g.render();
        }
        out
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
                    let term_ev = match event::read() {
                        Ok(CtEvent::Key(k)) => Some(TermEvent::Key(k)),
                        Ok(CtEvent::Paste(s)) => Some(TermEvent::Paste(s)),
                        Ok(CtEvent::Resize(w, h)) => Some(TermEvent::Resize(w, h)),
                        _ => None,
                    };
                    if term_ev.is_some_and(|ev| tx.send(ev).is_err()) {
                        break;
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
    #[test]
    fn top_bar_renders_template_placeholders() {
        let mut g = super::DockShared::new(ThinkLevel::High, false, false);
        g.top_bar_template = "{agents} | {model} ({think}) | {ox} | ctx {ctx}%".to_string();
        g.agents = vec![
            super::DockAgent {
                label: "research".into(),
                model: "ornith-1.5:9b".into(),
            },
            super::DockAgent {
                label: "coding".into(),
                model: "inkling-2-mini:latest".into(),
            },
            super::DockAgent {
                label: "orchestrator".into(),
                model: "qwen4:35b-a3b".into(),
            },
        ];
        g.ox_label = "OxMode::Active".into();
        g.ctx_pct = Some(42);
        let row = g.format_top_bar(200).unwrap();
        assert!(row.contains("research"), "{row}");
        assert!(row.contains("inkling-2-mini:latest"), "{row}");
        assert!(row.contains("OxMode::Active"), "{row}");
        assert!(row.contains("ctx 42%"), "{row}");
    }

    #[test]
    fn bottom_bar_shows_active_agent_edits_and_branch() {
        let mut g = super::DockShared::new(ThinkLevel::High, false, false);
        g.agents = vec![
            super::DockAgent {
                label: "research".into(),
                model: "ornith-1.5:9b".into(),
            },
            super::DockAgent {
                label: "coding".into(),
                model: "inkling-2-mini:latest".into(),
            },
        ];
        g.active_agent = Some("coding".into());
        g.total_reads = 3;
        g.total_edits = 2;
        g.worktree = Some(super::DockWorktree {
            branch: "devcode/abc123".into(),
            path: std::path::PathBuf::from("/tmp/wt"),
            base_ref: "main".into(),
            ahead: 2,
        });
        let row = g.format_bottom_bar(140).unwrap();
        assert!(row.contains("coding running"), "{row}");
        assert!(row.contains("edits 2"), "{row}");
        assert!(row.contains("devcode/abc123 +2"), "{row}");
    }

    #[test]
    fn empty_template_hides_top_bar() {
        let g = super::DockShared::new(ThinkLevel::High, false, false);
        assert!(g.format_top_bar(80).is_none());
    }

    use super::*;

    #[test]
    fn interrupt_restores_queued_prompts_and_preserves_draft() {
        let mut shared = DockShared::new(ThinkLevel::High, false, false);
        shared.agent_busy = true;
        shared
            .queued
            .push_back("first queued follow-up".to_string());
        shared
            .queued
            .push_back("second queued follow-up".to_string());
        shared.composer.set_text("currently typing");

        shared.restore_queued_to_composer();

        assert!(shared.queued.is_empty());
        assert_eq!(
            shared.composer.text(),
            "first queued follow-up\nsecond queued follow-up\ncurrently typing"
        );
    }

    #[test]
    fn dock_taller_than_screen_is_clamped_around_the_cursor() {
        let rows: Vec<String> = (0..50).map(|i| format!("r{i}")).collect();

        // Cursor near the bottom: keep the bottom window.
        let (kept, cur, hidden) = clamp_dock_rows(rows.clone(), 48, 10);
        assert_eq!(kept.len(), 10);
        assert_eq!((kept[0].as_str(), kept[9].as_str()), ("r40", "r49"));
        assert_eq!((cur, hidden), (8, 40));

        // Cursor far above the bottom window: the window starts at the cursor.
        let (kept, cur, hidden) = clamp_dock_rows(rows.clone(), 5, 10);
        assert_eq!((kept[0].as_str(), kept.len()), ("r5", 10));
        assert_eq!((cur, hidden), (0, 5));

        // Fits: untouched.
        let (kept, cur, hidden) = clamp_dock_rows(rows, 3, 80);
        assert_eq!((kept.len(), cur, hidden), (50, 3, 0));
    }

    #[test]
    fn display_text_expands_tabs_and_drops_control_chars() {
        assert_eq!(dock_display_text("plain"), "plain");
        assert_eq!(dock_display_text("a\tb\x07\x1b[1m"), "a    b[1m");
        let wrapped = wrap_plain_line(&dock_display_text(&"\t".repeat(20)), 40);
        assert!(wrapped.iter().all(|r| r.chars().count() <= 40));
        assert_eq!(wrapped.len(), 2);
    }

    #[test]
    fn interrupt_and_turn_error_clear_running_state() {
        let dock = ReplDock::headless();
        let arm = |dock: &ReplDock| {
            let mut g = dock.shared.lock().unwrap();
            g.agent_busy = true;
            g.active_agent = Some("coding".into());
            g.status = Some(DockStatus::Tool {
                name: "bash".into(),
                summary: String::new(),
                started_at: Instant::now(),
            });
            g.active_question = Some(ActiveQuestionPrompt::new(Vec::new(), Box::new(|_| {})));
            g.queued.push_back("follow-up".into());
        };
        let assert_idle = |dock: &ReplDock, queued_left: usize| {
            let g = dock.shared.lock().unwrap();
            assert!(!g.agent_busy);
            assert!(
                g.active_agent.is_none(),
                "bottom bar would still say `running`"
            );
            assert!(g.status.is_none());
            assert!(g.active_question.is_none());
            assert_eq!(g.queued.len(), queued_left);
        };

        arm(&dock);
        dock.mark_interrupted();
        assert_idle(&dock, 0);

        // Piped stdin: the queue is the rest of the script, and nothing could submit a
        // restored composer, so a failed turn leaves it queued.
        dock.shared.lock().unwrap().composer.clear();
        arm(&dock);
        dock.print_turn_error("ollama went away");
        assert_idle(&dock, 1);
        assert_eq!(dock.pop_next_queued().as_deref(), Some("follow-up"));

        // At a terminal a failed turn must not let queued follow-ups auto-run into the
        // same failure.
        dock.shared.lock().unwrap().is_tty = true;
        arm(&dock);
        dock.print_turn_error("ollama went away");
        assert_idle(&dock, 0);
        assert_eq!(dock.shared.lock().unwrap().composer.text(), "follow-up");
        assert_eq!(dock.pop_next_queued(), None);
        dock.shared.lock().unwrap().is_tty = false;

        // A plain (non-turn) error leaves the queue alone.
        arm(&dock);
        dock.print_error("Unknown think level");
        assert_idle(&dock, 1);
    }

    #[test]
    fn question_selector_supports_slides_options_custom_text_and_cancel() {
        use devcode_core::QuestionOption;

        let questions = vec![
            UserQuestion {
                header: Some("Exit key".to_string()),
                question: "How should Ctrl+C exit?".to_string(),
                options: vec![
                    QuestionOption {
                        label: "Double-press Ctrl+C".to_string(),
                        description: Some("2s window".to_string()),
                    },
                    QuestionOption {
                        label: "Single-press Ctrl+C".to_string(),
                        description: None,
                    },
                ],
                multi_select: false,
            },
            UserQuestion {
                header: Some("Ctrl+D".to_string()),
                question: "What about Ctrl+D?".to_string(),
                options: vec![
                    QuestionOption {
                        label: "Remove entirely".to_string(),
                        description: None,
                    },
                    QuestionOption {
                        label: "Keep as fallback".to_string(),
                        description: None,
                    },
                ],
                multi_select: false,
            },
        ];

        // 1. Multi-slide selection + custom "Other" text on slide 2
        let mut qp = ActiveQuestionPrompt::new(questions.clone(), Box::new(|_| {}));
        assert_eq!(qp.slide_idx, 0);
        // Press '1' to pick option 1 and auto-advance to slide 2
        assert!(matches!(
            qp.handle_key(KeyEvent::new(KeyCode::Char('1'), KeyModifiers::NONE)),
            QuestionAction::Redraw
        ));
        assert_eq!(qp.slide_idx, 1);

        // Press '3' (Other row) to enter custom typing mode, type "keep delete-forward", Enter to submit
        assert!(matches!(
            qp.handle_key(KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE)),
            QuestionAction::Redraw
        ));
        for ch in "keep delete-forward".chars() {
            assert!(matches!(
                qp.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE)),
                QuestionAction::Redraw
            ));
        }
        match qp.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)) {
            QuestionAction::Finished(QuestionResponse::Answered(ans)) => {
                assert_eq!(ans.len(), 2);
                assert_eq!(ans[0].selected, vec!["Double-press Ctrl+C".to_string()]);
                assert_eq!(ans[1].custom.as_deref(), Some("keep delete-forward"));
            }
            other => panic!(
                "expected Answered, got {:?}",
                matches!(other, QuestionAction::Redraw)
            ),
        }

        // 2. Esc cancels immediately
        let mut qp2 = ActiveQuestionPrompt::new(questions, Box::new(|_| {}));
        assert!(matches!(
            qp2.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)),
            QuestionAction::Finished(QuestionResponse::Cancelled)
        ));
    }
}
