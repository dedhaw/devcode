use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use devcode_core::ThinkLevel;
use devcode_providers::auth::store::ProviderId;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

const DOUBLE_CTRL_C_WINDOW: Duration = Duration::from_secs(2);

const SLASH_COMMANDS: [&str; 15] = [
    "/plan ",
    "/scout ",
    "/skills",
    "/think ",
    "/map",
    "/auth",
    "/login ",
    "/logout ",
    "/provider ",
    "/status",
    "/ox",
    "/compact",
    "/clear",
    "/help",
    "/quit",
];

const THINK_ARGS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComposerAction {
    None,
    Redraw,
    Submit(String),
    InterruptTurn,
    PopQueuedToEditor,
    ShowCtrlCHint,
    Exit,
}

#[derive(Debug, Default, Clone)]
pub struct LineComposer {
    buf: String,
    cursor: usize,
    history: Vec<String>,
    history_idx: Option<usize>,
    saved_draft: String,
    last_ctrl_c: Option<Instant>,
    skill_commands: Vec<String>,
}

impl LineComposer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_skill_commands(&mut self, commands: Vec<String>) {
        self.skill_commands = commands;
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.buf
    }

    #[must_use]
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        self.cursor = 0;
        self.history_idx = None;
    }

    pub fn set_text(&mut self, text: impl Into<String>) {
        self.buf = text.into();
        self.cursor = self.buf.len();
        self.history_idx = None;
    }

    pub fn insert_str(&mut self, s: &str) {
        let normalized = s.replace("\r\n", "\n").replace('\r', "\n");
        if normalized.is_empty() {
            return;
        }
        self.buf.insert_str(self.cursor, &normalized);
        self.cursor += normalized.len();
    }

    pub fn insert_char(&mut self, ch: char) {
        self.buf.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
    }

    pub fn handle_key(
        &mut self,
        key: KeyEvent,
        agent_busy: bool,
        has_queued: bool,
    ) -> ComposerAction {
        if key.kind == KeyEventKind::Release {
            return ComposerAction::None;
        }

        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);

        if !(matches!(key.code, KeyCode::Char('c')) && ctrl) {
            self.last_ctrl_c = None;
        }

        match key.code {
            KeyCode::Esc => {
                if agent_busy {
                    ComposerAction::InterruptTurn
                } else if !self.buf.is_empty() {
                    self.clear();
                    ComposerAction::Redraw
                } else {
                    ComposerAction::None
                }
            }
            KeyCode::Char('c') if ctrl => {
                if !self.buf.is_empty() {
                    self.clear();
                    self.last_ctrl_c = None;
                    ComposerAction::Redraw
                } else if agent_busy {
                    self.last_ctrl_c = None;
                    ComposerAction::InterruptTurn
                } else if self
                    .last_ctrl_c
                    .is_some_and(|prev| prev.elapsed() <= DOUBLE_CTRL_C_WINDOW)
                {
                    self.last_ctrl_c = None;
                    ComposerAction::Exit
                } else {
                    self.last_ctrl_c = Some(Instant::now());
                    ComposerAction::ShowCtrlCHint
                }
            }
            KeyCode::Char('j') if ctrl => {
                self.insert_char('\n');
                ComposerAction::Redraw
            }
            KeyCode::Enter if shift || alt => {
                self.insert_char('\n');
                ComposerAction::Redraw
            }
            KeyCode::Enter => {
                let trimmed = self.buf.trim().to_string();
                self.clear();
                if trimmed.is_empty() {
                    ComposerAction::Redraw
                } else {
                    if self.history.last().map(String::as_str) != Some(trimmed.as_str()) {
                        self.history.push(trimmed.clone());
                    }
                    ComposerAction::Submit(trimmed)
                }
            }
            KeyCode::Up if has_queued && (alt || self.buf.is_empty()) => {
                ComposerAction::PopQueuedToEditor
            }
            KeyCode::Up => {
                if self.history_prev() {
                    ComposerAction::Redraw
                } else {
                    ComposerAction::None
                }
            }
            KeyCode::Char('p') if ctrl => {
                if self.history_prev() {
                    ComposerAction::Redraw
                } else {
                    ComposerAction::None
                }
            }
            KeyCode::Down => {
                if self.history_next() {
                    ComposerAction::Redraw
                } else {
                    ComposerAction::None
                }
            }
            KeyCode::Char('n') if ctrl => {
                if self.history_next() {
                    ComposerAction::Redraw
                } else {
                    ComposerAction::None
                }
            }
            KeyCode::Left if alt || ctrl => {
                self.move_word_left();
                ComposerAction::Redraw
            }
            KeyCode::Char('b') if alt => {
                self.move_word_left();
                ComposerAction::Redraw
            }
            KeyCode::Right if alt || ctrl => {
                self.move_word_right();
                ComposerAction::Redraw
            }
            KeyCode::Char('f') if alt => {
                self.move_word_right();
                ComposerAction::Redraw
            }
            KeyCode::Left => {
                self.move_left();
                ComposerAction::Redraw
            }
            KeyCode::Char('b') if ctrl => {
                self.move_left();
                ComposerAction::Redraw
            }
            KeyCode::Right => {
                self.move_right();
                ComposerAction::Redraw
            }
            KeyCode::Char('f') if ctrl => {
                self.move_right();
                ComposerAction::Redraw
            }
            KeyCode::Home => {
                self.cursor = 0;
                ComposerAction::Redraw
            }
            KeyCode::Char('a') if ctrl => {
                self.cursor = 0;
                ComposerAction::Redraw
            }
            KeyCode::End => {
                self.cursor = self.buf.len();
                ComposerAction::Redraw
            }
            KeyCode::Char('e') if ctrl => {
                self.cursor = self.buf.len();
                ComposerAction::Redraw
            }
            KeyCode::Backspace if alt => {
                self.delete_word_back();
                ComposerAction::Redraw
            }
            KeyCode::Char('w') if ctrl => {
                self.delete_word_back();
                ComposerAction::Redraw
            }
            KeyCode::Backspace | KeyCode::Char('h') if ctrl || key.code == KeyCode::Backspace => {
                if self.backspace() {
                    ComposerAction::Redraw
                } else {
                    ComposerAction::None
                }
            }
            KeyCode::Delete => {
                if self.delete_forward() {
                    ComposerAction::Redraw
                } else {
                    ComposerAction::None
                }
            }
            KeyCode::Char('u') if ctrl => {
                if self.cursor > 0 {
                    self.buf.drain(..self.cursor);
                    self.cursor = 0;
                    ComposerAction::Redraw
                } else {
                    ComposerAction::None
                }
            }
            KeyCode::Char('k') if ctrl => {
                if self.cursor < self.buf.len() {
                    self.buf.truncate(self.cursor);
                    ComposerAction::Redraw
                } else {
                    ComposerAction::None
                }
            }
            KeyCode::Tab => {
                if self.complete_tab() {
                    ComposerAction::Redraw
                } else {
                    ComposerAction::None
                }
            }
            KeyCode::Char(ch) if !ctrl => {
                self.insert_char(ch);
                ComposerAction::Redraw
            }
            _ => ComposerAction::None,
        }
    }

    #[must_use]
    pub fn inline_hint(&self) -> Option<String> {
        if self.cursor != self.buf.len() || self.buf.is_empty() || self.buf.contains('\n') {
            return None;
        }
        if !self.buf.starts_with('/') {
            return None;
        }

        if let Some(arg) = self.buf.strip_prefix("/think ") {
            for candidate in THINK_ARGS {
                if candidate.starts_with(arg) && candidate != arg {
                    return Some(candidate[arg.len()..].to_string());
                }
            }
            if arg.is_empty() {
                return Some("<none|minimal|low|medium|high|xhigh|max>".to_string());
            }
            return None;
        }

        for prefix in ["/provider ", "/login ", "/logout "] {
            if let Some(arg) = self.buf.strip_prefix(prefix) {
                for pid in ProviderId::ALL {
                    let s = pid.as_str();
                    if s.starts_with(arg) && s != arg {
                        return Some(s[arg.len()..].to_string());
                    }
                }
                if arg.is_empty() {
                    return Some("<provider-id>".to_string());
                }
                return None;
            }
        }

        let specs: [(&str, &str); 13] = [
            ("/plan", " <topic>"),
            ("/scout", " <question>"),
            ("/think", " <level>"),
            ("/map", " [refresh]"),
            ("/auth", ""),
            ("/login", " [provider]"),
            ("/logout", " <provider>"),
            ("/provider", " <id>"),
            ("/status", ""),
            ("/compact", ""),
            ("/clear", ""),
            ("/help", ""),
            ("/quit", ""),
        ];

        for (cmd, placeholder) in specs {
            if cmd.starts_with(&self.buf) {
                let tail = &cmd[self.buf.len()..];
                let full = format!("{tail}{placeholder}");
                if !full.is_empty() {
                    return Some(full);
                }
            }
        }
        None
    }

    fn move_left(&mut self) {
        if self.cursor == 0 {
            return;
        }
        if let Some((idx, _)) = self.buf[..self.cursor].char_indices().next_back() {
            self.cursor = idx;
        }
    }

    fn move_right(&mut self) {
        if self.cursor >= self.buf.len() {
            return;
        }
        if let Some(ch) = self.buf[self.cursor..].chars().next() {
            self.cursor += ch.len_utf8();
        }
    }

    fn move_word_left(&mut self) {
        while self.cursor > 0 {
            let prev = self.buf[..self.cursor].chars().next_back().unwrap_or(' ');
            if !prev.is_whitespace() {
                break;
            }
            self.move_left();
        }
        while self.cursor > 0 {
            let prev = self.buf[..self.cursor].chars().next_back().unwrap_or(' ');
            if prev.is_whitespace() {
                break;
            }
            self.move_left();
        }
    }

    fn move_word_right(&mut self) {
        while self.cursor < self.buf.len() {
            let next = self.buf[self.cursor..].chars().next().unwrap_or(' ');
            if !next.is_whitespace() {
                break;
            }
            self.move_right();
        }
        while self.cursor < self.buf.len() {
            let next = self.buf[self.cursor..].chars().next().unwrap_or(' ');
            if next.is_whitespace() {
                break;
            }
            self.move_right();
        }
    }

    fn backspace(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        if let Some((idx, _)) = self.buf[..self.cursor].char_indices().next_back() {
            self.buf.remove(idx);
            self.cursor = idx;
            return true;
        }
        false
    }

    fn delete_forward(&mut self) -> bool {
        if self.cursor >= self.buf.len() {
            return false;
        }
        self.buf.remove(self.cursor);
        true
    }

    fn delete_word_back(&mut self) {
        let end = self.cursor;
        self.move_word_left();
        if self.cursor < end {
            self.buf.drain(self.cursor..end);
        }
    }

    fn history_prev(&mut self) -> bool {
        if self.history.is_empty() {
            return false;
        }
        let next_idx = match self.history_idx {
            None => {
                self.saved_draft = self.buf.clone();
                self.history.len() - 1
            }
            Some(0) => return false,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next_idx);
        self.buf = self.history[next_idx].clone();
        self.cursor = self.buf.len();
        true
    }

    fn history_next(&mut self) -> bool {
        let Some(cur) = self.history_idx else {
            return false;
        };
        if cur + 1 < self.history.len() {
            let next_idx = cur + 1;
            self.history_idx = Some(next_idx);
            self.buf = self.history[next_idx].clone();
        } else {
            self.history_idx = None;
            self.buf = std::mem::take(&mut self.saved_draft);
        }
        self.cursor = self.buf.len();
        true
    }

    fn complete_tab(&mut self) -> bool {
        if !self.buf.starts_with('/') || self.buf.contains('\n') {
            return false;
        }

        if let Some(arg) = self.buf.strip_prefix("/think ") {
            if let Some(found) = THINK_ARGS.iter().find(|c| c.starts_with(arg)) {
                self.buf = format!("/think {found}");
                self.cursor = self.buf.len();
                return true;
            }
            return false;
        }

        for prefix in ["/provider ", "/login ", "/logout "] {
            if let Some(arg) = self.buf.strip_prefix(prefix) {
                if let Some(pid) = ProviderId::ALL.iter().find(|p| p.as_str().starts_with(arg)) {
                    self.buf = format!("{prefix}{}", pid.as_str());
                    self.cursor = self.buf.len();
                    return true;
                }
                return false;
            }
        }

        if let Some(found) = SLASH_COMMANDS.iter().find(|c| c.starts_with(&self.buf)) {
            self.buf = (*found).to_string();
            self.cursor = self.buf.len();
            return true;
        }

        if let Some(found) = self
            .skill_commands
            .iter()
            .find(|c| c.starts_with(&self.buf))
        {
            self.buf = found.clone();
            self.cursor = self.buf.len();
            return true;
        }

        false
    }
}

/// Plain-text prompt prefix using pure single-width ASCII `>` so every terminal font and multiplexer
/// agrees 100% on column width (`devcode [high] > ` = 17 columns).
#[must_use]
pub fn plain_prompt_prefix(think: ThinkLevel) -> String {
    format!("devcode [{}] > ", think.as_ollama_str())
}

/// Styled prompt prefix with exact 1:1 visible display width parity to `plain_prompt_prefix`
/// and ZERO `\x01`/`\x02` control bytes.
#[must_use]
pub fn styled_prompt_prefix(think: ThinkLevel, color_enabled: bool) -> String {
    let plain = plain_prompt_prefix(think);
    if !color_enabled {
        return plain;
    }

    let lvl = think.as_ollama_str();
    let badge_code = match think {
        ThinkLevel::None | ThinkLevel::Minimal => "2",
        ThinkLevel::Low | ThinkLevel::Medium => "36",
        ThinkLevel::High => "34",
        ThinkLevel::XHigh | ThinkLevel::Max => "35",
    };

    format!("\x1b[1;36mdevcode\x1b[0m \x1b[{badge_code}m[{lvl}]\x1b[0m \x1b[1;32m>\x1b[0m ")
}

/// Computes physical wrapped lines and exact `(cursor_row, cursor_col)` for the composer line
/// inside a terminal of `cols` columns.
#[must_use]
pub fn layout_composer_rows(
    think: ThinkLevel,
    composer: &LineComposer,
    color_enabled: bool,
    cols: usize,
) -> (Vec<String>, usize, usize) {
    let safe_cols = cols.max(20);
    let plain_prefix = plain_prompt_prefix(think);
    let styled_prefix = styled_prompt_prefix(think, color_enabled);
    let prefix_w = UnicodeWidthStr::width(plain_prefix.as_str());
    let cont_plain = "  ... ";
    let cont_styled = if color_enabled {
        "\x1b[2m  ... \x1b[0m"
    } else {
        cont_plain
    };
    let cont_w = UnicodeWidthStr::width(cont_plain);

    let text = composer.text();
    let target_byte = composer.cursor().min(text.len());
    let hint = composer.inline_hint();

    let mut rows: Vec<String> = Vec::new();
    let mut cur_row = String::new();
    let mut cur_col = prefix_w;
    cur_row.push_str(&styled_prefix);

    let mut cursor_pos: Option<(usize, usize)> = None;

    for (byte_idx, ch) in text.char_indices() {
        if byte_idx == target_byte {
            cursor_pos = Some((rows.len(), cur_col));
        }

        if ch == '\n' {
            rows.push(std::mem::take(&mut cur_row));
            cur_row.push_str(cont_styled);
            cur_col = cont_w;
            continue;
        }

        let cw = UnicodeWidthChar::width(ch).unwrap_or(0);
        if cur_col + cw >= safe_cols {
            rows.push(std::mem::take(&mut cur_row));
            cur_col = 0;
        }
        cur_row.push(ch);
        cur_col += cw;
    }

    let (final_cursor_row, final_cursor_col) = cursor_pos.unwrap_or((rows.len(), cur_col));

    if let Some(h) = hint {
        let avail = safe_cols.saturating_sub(cur_col + 1);
        if avail >= 3 {
            let clipped: String = h.chars().take(avail).collect();
            if color_enabled {
                cur_row.push_str(&format!("\x1b[2m{clipped}\x1b[0m"));
            } else {
                cur_row.push_str(&clipped);
            }
        }
    }

    rows.push(cur_row);
    (rows, final_cursor_row, final_cursor_col)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strip_ansi_sgr(s: &str) -> String {
        let mut out = String::new();
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\x1b' && chars.peek() == Some(&'[') {
                let _ = chars.next();
                for esc_c in chars.by_ref() {
                    if esc_c.is_ascii_alphabetic() {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn prompt_has_exact_17_col_width_and_zero_control_markers() {
        let plain = plain_prompt_prefix(ThinkLevel::High);
        assert_eq!(plain, "devcode [high] > ");
        assert_eq!(UnicodeWidthStr::width(plain.as_str()), 17);

        let styled = styled_prompt_prefix(ThinkLevel::High, true);
        assert!(!styled.contains('\x01'));
        assert!(!styled.contains('\x02'));
        assert_eq!(strip_ansi_sgr(&styled), plain);
    }

    #[test]
    fn composer_cursor_math_tracks_edits_tab_and_history() {
        let mut comp = LineComposer::new();
        let (_, r0, c0) = layout_composer_rows(ThinkLevel::High, &comp, true, 100);
        assert_eq!((r0, c0), (0, 17));

        comp.insert_str("/th");
        assert_eq!(comp.inline_hint().as_deref(), Some("ink <level>"));
        let (_, r1, c1) = layout_composer_rows(ThinkLevel::High, &comp, true, 100);
        assert_eq!((r1, c1), (0, 20));

        // Tab completes `/th` -> `/think `
        let act = comp.handle_key(
            KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
            false,
            false,
        );
        assert_eq!(act, ComposerAction::Redraw);
        assert_eq!(comp.text(), "/think ");

        comp.insert_str("xh");
        let _ = comp.handle_key(
            KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
            false,
            false,
        );
        assert_eq!(comp.text(), "/think xhigh");

        let sub = comp.handle_key(
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            false,
            false,
        );
        assert_eq!(sub, ComposerAction::Submit("/think xhigh".to_string()));
        assert!(comp.is_empty());

        // Up recalls history
        let _ = comp.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE), false, false);
        assert_eq!(comp.text(), "/think xhigh");
    }

    #[test]
    fn esc_and_queue_pop_behave_cleanly_when_agent_busy() {
        let mut comp = LineComposer::new();
        comp.insert_str("draft next prompt");

        // Esc interrupts turn WITHOUT losing current draft text!
        let esc = comp.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), true, true);
        assert_eq!(esc, ComposerAction::InterruptTurn);
        assert_eq!(comp.text(), "draft next prompt");

        // Ctrl+C clears draft text first; second Ctrl+C interrupts turn
        let c1 = comp.handle_key(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            true,
            true,
        );
        assert_eq!(c1, ComposerAction::Redraw);
        assert!(comp.is_empty());

        let c2 = comp.handle_key(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            true,
            true,
        );
        assert_eq!(c2, ComposerAction::InterruptTurn);

        // Up on empty input when queue has items pops the queued prompt for editing
        let up = comp.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE), true, true);
        assert_eq!(up, ComposerAction::PopQueuedToEditor);
    }

    #[test]
    fn double_ctrl_c_exits_when_idle_and_empty_and_resets_on_other_keys() {
        let mut comp = LineComposer::new();
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);

        // First Ctrl+C while idle and empty arms exit and shows hint
        assert_eq!(
            comp.handle_key(ctrl_c, false, false),
            ComposerAction::ShowCtrlCHint
        );
        // Second Ctrl+C within the window exits
        assert_eq!(comp.handle_key(ctrl_c, false, false), ComposerAction::Exit);

        // Any other key resets the double-press window
        assert_eq!(
            comp.handle_key(ctrl_c, false, false),
            ComposerAction::ShowCtrlCHint
        );
        let _ = comp.handle_key(
            KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE),
            false,
            false,
        );
        assert_eq!(
            comp.handle_key(ctrl_c, false, false),
            ComposerAction::Redraw
        );
        assert!(comp.is_empty());
        assert_eq!(
            comp.handle_key(ctrl_c, false, false),
            ComposerAction::ShowCtrlCHint
        );
    }

    #[test]
    fn tab_completes_registered_skill_slash_commands() {
        let mut comp = LineComposer::new();
        comp.set_skill_commands(vec![
            "/ox-cli-plan ".to_string(),
            "/ox-plan ".to_string(),
            "/pr-monitor-and-update ".to_string(),
        ]);
        comp.set_text("/ox-p");
        let _ = comp.handle_key(
            KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
            false,
            false,
        );
        assert_eq!(comp.text(), "/ox-plan ");

        comp.set_text("/sk");
        let _ = comp.handle_key(
            KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
            false,
            false,
        );
        assert_eq!(comp.text(), "/skills");
    }
}
