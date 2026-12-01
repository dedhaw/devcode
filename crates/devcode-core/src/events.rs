use crate::{QuestionResponse, ThinkLevel, TokenUsage, UserQuestion};

#[derive(Debug, Clone)]
pub enum TurnEvent {
    PhaseStarted {
        label: String,
    },
    ModelTurnStarted {
        role_label: String,
        model: String,
        think: ThinkLevel,
        is_cloud: bool,
        step: usize,
        max_steps: usize,
        est_input_tokens: u64,
        max_ctx_tokens: u64,
    },
    ThinkingDelta(String),
    ContentDelta(String),
    ModelTurnFinished {
        thinking_chars: usize,
        elapsed_ms: u64,
        has_tool_calls: bool,
        usage: TokenUsage,
    },
    ToolStarted {
        call_id: String,
        name: String,
        summary: String,
    },
    ToolFinished {
        call_id: String,
        name: String,
        summary: String,
        elapsed_ms: u64,
        is_error: bool,
        is_verification_failure: bool,
        output_bytes: usize,
        output_lines: usize,
    },
    ContextCompacted {
        before_tokens: u64,
        after_tokens: u64,
        compacted_count: usize,
    },
    Escalating {
        reason: String,
        cloud_provider: String,
    },
    Whisper(String),
}

pub trait EventSink: Send + Sync {
    fn on_event(&self, event: TurnEvent);

    /// Interactive user question selector hook.
    /// Return `true` when handled interactively (invoking `respond` once the user submits or cancels);
    /// return `false` in non-interactive modes.
    fn prompt_user_questions(
        &self,
        _questions: Vec<UserQuestion>,
        _respond: Box<dyn FnOnce(QuestionResponse) + Send>,
    ) -> bool {
        false
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NoopEventSink;

impl EventSink for NoopEventSink {
    fn on_event(&self, _event: TurnEvent) {}
}
