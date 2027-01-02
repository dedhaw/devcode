use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use devcode_core::{
    config::DevcodeConfig,
    prompt::{build_system_prompt, AgentRoleProfile, PromptContext},
    scrub_secrets,
    session::{
        compact_messages, compact_stale_tool_outputs, estimate_history_tokens, LocalSessionRecorder,
    },
    skills::SkillRegistry,
    worktree::SessionWorktree,
    EventSink, Message, NoopEventSink, QuestionResponse, Role, ThinkLevel, TokenUsage, ToolCall,
    TurnEvent, UserQuestion,
};
use devcode_ox::{
    plan::{slugify, PlanEnrichment, PlanSpec, SavedPlanReceipt},
    repo_cache::{read_git_head_sha, RepoExplorationCache},
    OxRuntime,
};
use devcode_providers::{
    build_agent_ollama_provider, ollama::OllamaProvider, resolve_cloud_provider, CompletionRequest,
    ModelProvider,
};
use devcode_tools::{is_verification_command, ToolExecutor};
use serde::Deserialize;

mod direct_apply;
mod evidence;

/// Background SageOx telemetry (`session log`, murmurs) must never hold a turn open.
const OX_TELEMETRY_TIMEOUT: Duration = Duration::from_secs(15);
/// SageOx calls whose result the turn needs (consult, redact, heartbeat).
const OX_INLINE_TIMEOUT: Duration = Duration::from_secs(20);
const OX_PLAN_ENRICH_TIMEOUT: Duration = Duration::from_secs(45);
const OX_PLAN_SAVE_TIMEOUT: Duration = Duration::from_secs(90);
/// Backstop above the cloud providers' own budgets (CLI bridge 900s, HTTP idle timeouts).
const CLOUD_CALL_TIMEOUT: Duration = Duration::from_secs(960);
/// A local orchestrator shares the GPU with the coding model, so it gets longer.
const LOCAL_LEAD_TIMEOUT: Duration = Duration::from_secs(900);
const GUARD_STUCK_REASON: &str = "local model hit the thinking/timeout guard while reasoning";

const EDIT_EXECUTION_SPEC: &str = "\n\n<execution_spec>\n\
Execute the request above exactly as specified - do NOT re-plan, re-research, summarize, or ask for confirmation.\n\
1. FIRST tool call: one batched turn of `read_file` for every file you will edit, using the line windows in `<relevant_cached_symbols>` / `<cached_exploration>` above (default +/-25 lines around the target symbol). Never read a file from line 1 to EOF, never `list_files` a directory already in `<repo_map>`.\n\
2. Then `edit_file` per file, in request order: `target` copied verbatim from the read output (unique in the file), `replacement` the minimal change matching surrounding style. Never edit an unread file; `write_file` only for new files.\n\
3. Then verify with `bash` immediately: `cargo check -p <crate>` for the touched crate, then `cargo test -p <crate> <filter>` for the affected test(s) - targeted only, never `cargo test --workspace` unless the request says so. Fix errors with one more edit + re-run.\n\
4. Ambiguity: pick the minimal reading that satisfies the literal request and proceed; `ask_user` only when no safe default exists.\n\
5. Finish with: `Done: <summary>` / `Edited: <path> (<symbol/line>)` per file / `Verified: <exact command> - <result>`.\n\
</execution_spec>";

/// Spec for turns that are not clearly edit tasks (follow-up questions, shell and skill workflows).
const NEUTRAL_EXECUTION_SPEC: &str = "\n\n<execution_spec>\n\
Act on the request above directly - do NOT re-plan or ask for confirmation.\n\
- Question or status check: answer from the conversation and tool output already in context; run a read-only tool only if the answer is not there. Do not edit files.\n\
- Command or skill workflow (run, test, commit, push, save, PR): run the needed `bash`/tool steps and report the result. Do not edit files unless a step requires it.\n\
- Code change: `read_file` the target windows, `edit_file` with `target` copied verbatim from the read output, then verify with the narrowest `cargo check -p <crate>` / `cargo test -p <crate> <filter>`.\n\
Finish with a short direct answer; if you changed files, end with `Done:` / `Edited: <path>` / `Verified: <command> - <result>` lines.\n\
</execution_spec>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskRouteKind {
    /// Quick question or codebase exploration -> `inkling-2-mini-64k` (`think: low`).
    ScoutOnly,
    /// Standard code edit / bugfix / test task -> `inkling-2-mini-64k` (`think: high`) + 2-strike cloud escalation.
    LocalBuilderWithEscalation,
    /// Explicit planning or multi-module architectural design -> Scout (`low`) + Architect (`Subscription` or `inkling:xhigh`).
    PlanFirst,
    /// Orchestrator splits the task into detailed work orders; the coding agent executes
    /// each one in a fresh context, then the orchestrator checks the verification result.
    Swarm,
}

#[must_use]
pub fn classify_prompt(prompt: &str) -> TaskRouteKind {
    let lower = prompt.trim().to_ascii_lowercase();
    if lower.starts_with("/plan")
        || lower.contains("design an architecture")
        || lower.contains("write a plan")
        || lower.contains("create a plan")
        || lower.contains("architectural plan")
    {
        return TaskRouteKind::PlanFirst;
    }

    if has_builder_action_cue(&lower) {
        return TaskRouteKind::LocalBuilderWithEscalation;
    }

    if is_conversational_greeting(&lower) || has_scout_exploration_cue(&lower) {
        TaskRouteKind::ScoutOnly
    } else {
        TaskRouteKind::LocalBuilderWithEscalation
    }
}

fn has_builder_action_cue(lower: &str) -> bool {
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .filter(|w| !w.is_empty())
        .collect();

    let action_verbs = [
        "edit",
        "fix",
        "fixes",
        "fixing",
        "implement",
        "add",
        "create",
        "write",
        "update",
        "modify",
        "refactor",
        "change",
        "remove",
        "delete",
        "rename",
        "replace",
        "patch",
        "port",
        "migrate",
        "install",
        "upgrade",
        "commit",
        "build",
        "compile",
        "debug",
        "resolve",
        "save",
        "saved",
        "run",
        "push",
        "merge",
        "publish",
        "render",
        "author",
        "generate",
        "continue",
        "resume",
        "proceed",
        "finish",
        "complete",
    ];
    if words.iter().any(|w| action_verbs.contains(w)) {
        return true;
    }

    [
        "cargo test",
        "cargo check",
        "cargo clippy",
        "run test",
        "run tests",
        "run cargo",
        "wire up",
        "clean up",
        "make a change",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase))
}

fn is_conversational_greeting(lower: &str) -> bool {
    let clean = lower.trim_matches(|c: char| !c.is_ascii_alphanumeric() && !c.is_whitespace());
    matches!(
        clean,
        "hi" | "hello"
            | "hey"
            | "yo"
            | "sup"
            | "thanks"
            | "thank you"
            | "good morning"
            | "good afternoon"
            | "good evening"
    )
}

fn has_scout_exploration_cue(lower: &str) -> bool {
    if lower.ends_with('?') {
        return true;
    }

    let prefixes = [
        "where ",
        "how ",
        "what ",
        "what's ",
        "whats ",
        "why ",
        "which ",
        "who ",
        "find ",
        "explain",
        "describe",
        "summarize",
        "explore",
        "inspect",
        "list ",
        "show me",
        "tell me",
        "walk me through",
        "review",
    ];
    if prefixes.iter().any(|p| lower.starts_with(p)) {
        return true;
    }

    [
        "take a look",
        "look at",
        "overview of",
        "give me an overview",
        "tell me about",
        "walk me through",
        "explain how",
        "what is in",
        "whats in",
        "what's in",
    ]
    .iter()
    .any(|cue| lower.contains(cue))
}

#[must_use]
pub fn has_consult_cue(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    [
        "did we decide",
        "prior session",
        "earlier session",
        "i just pushed",
        "adr-",
        "decision record",
        "what did we",
    ]
    .iter()
    .any(|cue| lower.contains(cue))
}

pub struct HybridOrchestrator {
    pub config: DevcodeConfig,
    pub ox: OxRuntime,
    pub repo_cache: RepoExplorationCache,
    pub skills: SkillRegistry,
    /// Coding agent (Builder) — setup-assigned `coding` backend.
    pub local: OllamaProvider,
    /// Research agent (Scout) — setup-assigned `research` backend, read-only.
    pub research: OllamaProvider,
    /// Local orchestrator (setup-assigned `orchestrator` with a `local` backend and a
    /// model other than the coding model). Plans, writes swarm work orders and takes
    /// escalations when no cloud lead is configured.
    pub orchestrator_local: Option<OllamaProvider>,
    pub cloud: Option<Box<dyn ModelProvider>>,
    pub tools: ToolExecutor,
    pub prompt_ctx: PromptContext,
    pub session_recorder: LocalSessionRecorder,
    pub worktree: Option<SessionWorktree>,
    /// One-shot route override for the next turn (`/mode`, Shift+Tab). Taken by `run_turn_with_sink`.
    pub next_turn_override: Option<TaskRouteKind>,
    /// Sticky route override for the whole session (`--mode`). Used when no one-shot override is set.
    pub session_mode: Option<TaskRouteKind>,
    /// When true, the CLI shows per-step `[n/max]` badges. Off by default.
    pub debug: bool,
    pub history: Vec<Message>,
    tool_step_counter: usize,
    seen_whisper_ids: HashSet<String>,
    /// Tail of the ordered background SageOx telemetry chain (see `queue_ox_job`).
    ox_telemetry_tail: std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
    /// Progress of the swarm turn in flight. It lives here, not in the turn future,
    /// so an interrupted turn (its future is dropped) can still be closed with a note.
    swarm_in_flight: std::sync::Mutex<Option<SwarmInFlight>>,
}

#[derive(Debug, Clone)]
pub struct TurnReport {
    pub answer: String,
    pub route: TaskRouteKind,
    pub model_used: String,
    pub escalated_to_cloud: bool,
    pub whispers: Vec<String>,
    pub elapsed_ms: u64,
    pub usage: TokenUsage,
    pub streamed_answer: bool,
    pub auto_commit_sha: Option<String>,
}

struct ThinkingOnlySink<'a>(&'a dyn EventSink);

impl EventSink for ThinkingOnlySink<'_> {
    fn on_event(&self, event: TurnEvent) {
        if !matches!(event, TurnEvent::ContentDelta(_)) {
            self.0.on_event(event);
        }
    }
}

/// Hides streamed plan JSON but surfaces coarse progress so a long generation does not look hung.
struct PlanProgressSink<'a> {
    inner: &'a dyn EventSink,
    role_label: &'static str,
    chars: AtomicUsize,
}

impl EventSink for PlanProgressSink<'_> {
    fn on_event(&self, event: TurnEvent) {
        const STEP: usize = 3_000;
        if let TurnEvent::ContentDelta(ref s) = event {
            let before = self.chars.fetch_add(s.len(), Ordering::Relaxed);
            let after = before + s.len();
            if before / STEP != after / STEP {
                self.inner.on_event(TurnEvent::PhaseStarted {
                    label: format!(
                        "{} drafting plan (~{}k chars so far)",
                        self.role_label,
                        after / 1_000
                    ),
                });
            }
        } else {
            self.inner.on_event(event);
        }
    }
}

struct ContentTrackingSink<'a> {
    inner: &'a dyn EventSink,
    emitted_content: AtomicBool,
}

impl<'a> ContentTrackingSink<'a> {
    fn new(inner: &'a dyn EventSink) -> Self {
        Self {
            inner,
            emitted_content: AtomicBool::new(false),
        }
    }

    fn did_emit_content(&self) -> bool {
        self.emitted_content.load(Ordering::Relaxed)
    }
}

impl EventSink for ContentTrackingSink<'_> {
    fn on_event(&self, event: TurnEvent) {
        if let TurnEvent::ContentDelta(ref s) = event {
            if !s.is_empty() {
                self.emitted_content.store(true, Ordering::Relaxed);
            }
        }
        self.inner.on_event(event);
    }
}

/// Sums the usage of every model call finished under it, for callers that only
/// get the answer text back (the Scout brief, the orchestrator's work orders).
struct UsageTapSink<'a> {
    inner: &'a dyn EventSink,
    usage: std::sync::Mutex<TokenUsage>,
}

impl<'a> UsageTapSink<'a> {
    fn new(inner: &'a dyn EventSink) -> Self {
        Self {
            inner,
            usage: std::sync::Mutex::new(TokenUsage::default()),
        }
    }

    fn total(&self) -> TokenUsage {
        self.usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl EventSink for UsageTapSink<'_> {
    fn on_event(&self, event: TurnEvent) {
        if let TurnEvent::ModelTurnFinished { ref usage, .. } = event {
            self.usage
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .accumulate(usage);
        }
        self.inner.on_event(event);
    }
}

impl HybridOrchestrator {
    pub async fn initialize(config: DevcodeConfig, ox: OxRuntime) -> Result<Self> {
        let origin_root = ox.repo_root().to_path_buf();
        let session_recorder = LocalSessionRecorder::create()?;
        let worktree = if config.auto_worktree {
            SessionWorktree::create_isolated(&origin_root, &session_recorder.session_id).ok()
        } else {
            None
        };
        let active_root = worktree
            .as_ref()
            .map_or_else(|| origin_root.clone(), |wt| wt.worktree_path.clone());
        let mut repo_cache = RepoExplorationCache::load_or_refresh(&active_root);
        let local = build_agent_ollama_provider(&config, config.coding_model());
        let research = build_agent_ollama_provider(&config, config.research_model());
        let cloud = resolve_cloud_provider(&config);
        let orchestrator_local = {
            let orch = &config.agents.orchestrator;
            orch.model
                .as_deref()
                .filter(|m| {
                    orch.backend.eq_ignore_ascii_case("local") && *m != config.coding_model()
                })
                .map(|m| build_agent_ollama_provider(&config, m))
        };
        let tools = ToolExecutor::new(active_root.clone(), ox.clone(), config.sandbox_bash)
            .with_pending_baseline();

        let head_sha = read_git_head_sha(&active_root);
        let ox_insights = if let Some(ref sha) = head_sha {
            if let Some(cached) = repo_cache.cached_insights_for_head(sha) {
                Some(cached)
            } else if ox.is_active() {
                let fresh = ox.fetch_insights_digest().await;
                if let Some(ref digest) = fresh {
                    repo_cache.store_insights_for_head(sha.clone(), digest.clone());
                }
                fresh
            } else {
                None
            }
        } else if ox.is_active() {
            ox.fetch_insights_digest().await
        } else {
            None
        };

        let skills = SkillRegistry::discover(&active_root);

        let prompt_ctx = PromptContext {
            cwd: active_root.display().to_string(),
            ox_active: ox.is_active(),
            ox_worker_digest: ox.worker_digest(),
            ox_full_context: ox.full_architect_context(),
            repo_agents_md: PromptContext::load_standalone_agents_md(&active_root),
            repo_map: Some(repo_cache.render_compact_repo_map(3_800)),
            ox_insights,
            available_skills: skills.render_catalog(5_000),
        };

        let builder_sys = build_system_prompt(AgentRoleProfile::Builder, &prompt_ctx);

        Ok(Self {
            config,
            ox,
            repo_cache,
            skills,
            local,
            research,
            orchestrator_local,
            cloud,
            tools,
            prompt_ctx,
            session_recorder,
            worktree,
            next_turn_override: None,
            session_mode: None,
            debug: false,
            history: vec![Message::system(builder_sys)],
            tool_step_counter: 0,
            seen_whisper_ids: HashSet::new(),
            ox_telemetry_tail: std::sync::Mutex::new(None),
            swarm_in_flight: std::sync::Mutex::new(None),
        })
    }

    /// Re-scans skill directories and updates `<available_skills>` in the pinned system prompt.
    pub fn refresh_skills(&mut self) {
        let active_root = self.worktree.as_ref().map_or_else(
            || self.ox.repo_root().to_path_buf(),
            |wt| wt.worktree_path.clone(),
        );
        self.skills = SkillRegistry::discover(&active_root);
        self.prompt_ctx.available_skills = self.skills.render_catalog(5_000);
        if !self.history.is_empty() {
            self.history[0] = Message::system(build_system_prompt(
                AgentRoleProfile::Builder,
                &self.prompt_ctx,
            ));
        }
    }

    /// Explicitly refreshes the structural exploration cache and updates the pinned system map.
    pub fn refresh_repo_map(&mut self) {
        let _ = self.repo_cache.refresh_incremental();
        self.prompt_ctx.repo_map = Some(self.repo_cache.render_compact_repo_map(3_800));
        self.refresh_skills();
    }

    pub fn compact_history(&mut self) {
        self.history = compact_messages(&self.history, 8);
    }

    /// Clears conversation history while preserving the system prompt at index 0.
    pub fn clear_history(&mut self) {
        let system = self
            .history
            .first()
            .filter(|m| m.role == Role::System)
            .cloned();
        self.history.clear();
        if let Some(sys) = system {
            self.history.push(sys);
        }
    }

    #[must_use]
    pub fn estimated_context_tokens(&self) -> u64 {
        estimate_history_tokens(&self.history)
    }

    /// Finalizes the active SageOx recording session (`ox agent <id> session stop`)
    /// so recorded turns sync cleanly to the team ledger on exit.
    /// Flushes telemetry, stops the ox recording and drops a session worktree that
    /// was never used. The error is the recording's: it was not confirmed saved.
    pub async fn finalize_session(&self) -> Result<()> {
        let tail = self
            .ox_telemetry_tail
            .lock()
            .ok()
            .and_then(|mut guard| guard.take());
        if let Some(handle) = tail {
            let _ = tokio::time::timeout(OX_INLINE_TIMEOUT, handle).await;
        }
        let stopped = self.ox.stop_session().await;
        if let Some(wt) = self.worktree.clone() {
            // Refuses anything dirty or with commits, so only idle sessions are dropped.
            let _ = tokio::task::spawn_blocking(move || wt.remove_if_unused()).await;
        }
        stopped
    }

    /// Runs a SageOx telemetry call off the turn's critical path. Jobs run one at a
    /// time in submission order, each bounded by `OX_TELEMETRY_TIMEOUT`.
    fn queue_ox_job<F>(&self, job: F)
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let Ok(mut tail) = self.ox_telemetry_tail.lock() else {
            return;
        };
        let prev = tail.take();
        *tail = Some(tokio::spawn(async move {
            if let Some(prev) = prev {
                let _ = prev.await;
            }
            let _ = tokio::time::timeout(OX_TELEMETRY_TIMEOUT, job).await;
        }));
    }

    fn queue_ox_log(&self, role: &'static str, content: &str) {
        if !self.ox.is_recording() {
            return;
        }
        let ox = self.ox.clone();
        let content = content.to_string();
        self.queue_ox_job(async move {
            ox.log_session_entry(role, &content).await;
        });
    }

    async fn redact_for_cloud(&self, text: &str) -> String {
        match tokio::time::timeout(OX_INLINE_TIMEOUT, self.ox.redact_before_cloud(text)).await {
            Ok(redacted) => redacted,
            Err(_) => scrub_secrets(text).0,
        }
    }

    /// Sets the route override for the next turn only (consumed by the next `run_turn_with_sink`).
    pub fn set_next_turn_override(&mut self, route: Option<TaskRouteKind>) {
        self.next_turn_override = route;
    }

    /// Toggles the next-turn override between PlanFirst and LocalBuilderWithEscalation
    /// and returns the new effective one-shot route.
    pub fn toggle_next_turn_mode(&mut self) -> TaskRouteKind {
        let next = if matches!(self.next_turn_override, Some(TaskRouteKind::PlanFirst)) {
            TaskRouteKind::LocalBuilderWithEscalation
        } else {
            TaskRouteKind::PlanFirst
        };
        self.next_turn_override = Some(next);
        next
    }

    #[must_use]
    pub fn history_checkpoint(&self) -> usize {
        self.history.len()
    }

    /// Settles history after an in-flight turn is cancelled via `Esc` or `Ctrl+C`.
    /// A turn with no completed tool step is dropped entirely; otherwise its request
    /// and completed steps are kept (their side effects are on disk) and closed with a note.
    pub fn rollback_interrupted_turn(&mut self, checkpoint: usize) {
        let flight = self.swarm_flight().take();
        if let Some(flight) = flight {
            self.close_interrupted_swarm(&flight);
            return;
        }
        self.settle_unfinished_turn(checkpoint, "interrupted by the user");
    }

    fn swarm_flight(&self) -> std::sync::MutexGuard<'_, Option<SwarmInFlight>> {
        self.swarm_in_flight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A swarm turn that never started a worker is dropped; otherwise the request is
    /// kept and closed with a note, because the workers' edits are on disk.
    fn close_interrupted_swarm(&mut self, flight: &SwarmInFlight) {
        let Some(note) = flight.interrupt_note() else {
            return;
        };
        let note = Message::assistant(note, Vec::new());
        let _ = self.session_recorder.append(&note, Some("swarm"));
        self.history.push(Message::user(flight.user_input.clone()));
        self.history.push(note);
    }

    fn settle_unfinished_turn(&mut self, checkpoint: usize, cause: &str) {
        let start = checkpoint.max(1).min(self.history.len());
        let Some(note) = settle_unfinished_messages(&mut self.history, start, cause) else {
            return;
        };
        let _ = self.session_recorder.append(&note, None);
        self.history.push(note);
    }

    fn recent_dialogue_context(&self) -> Vec<Message> {
        let mut pairs: Vec<Message> = self
            .history
            .iter()
            .filter(|m| {
                matches!(m.role, Role::User | Role::Assistant)
                    && m.tool_calls.is_empty()
                    && !m.content.trim().is_empty()
            })
            .cloned()
            .collect();
        if pairs.len() > 6 {
            pairs = pairs.split_off(pairs.len() - 6);
        }
        pairs
    }

    /// Runs an isolated, read-only Scout sub-loop on `inkling-2-mini-64k` (`think: low`)
    /// so cloud subscriptions never burn quota hunting through files.
    pub async fn run_scout(&self, question: &str) -> Result<String> {
        self.run_scout_with_sink(question, &NoopEventSink).await
    }

    pub async fn run_scout_with_sink(
        &self,
        question: &str,
        sink: &dyn EventSink,
    ) -> Result<String> {
        let (ans, _, _) = self.run_scout_tracked(question, &[], sink).await?;
        Ok(ans)
    }

    async fn run_scout_tracked(
        &self,
        question: &str,
        prior_dialogue: &[Message],
        sink: &dyn EventSink,
    ) -> Result<(String, TokenUsage, bool)> {
        self.run_scout_call(question, prior_dialogue, &ScoutCall::default(), sink)
            .await
    }

    /// The Scout call swarm mode makes for its orchestrator: the short brief of
    /// [`swarm_brief_request`] under a tighter step budget, then the current text of
    /// the `path:line-line` targets the brief names, read from disk by devcode.
    ///
    /// `seed` is evidence the caller already holds (the failing command and its
    /// output); it goes ahead of the question in the Scout's first message.
    async fn run_swarm_scout(
        &self,
        task: &str,
        seed: Option<&str>,
        sink: &dyn EventSink,
    ) -> Result<String> {
        let seed = seed.map(str::trim).filter(|s| !s.is_empty());
        let call = ScoutCall {
            seed,
            max_steps: Some(SWARM_SCOUT_MAX_STEPS),
            synthesis_request: Some(SWARM_BRIEF_SHAPE),
        };
        let question = swarm_brief_request(task, seed.is_some());
        let (mut brief, _, _) = self.run_scout_call(&question, &[], &call, sink).await?;
        if let Some(windows) = brief_target_windows(&self.tools.repo_root, &brief) {
            brief.push_str("\n\n");
            brief.push_str(&windows);
        }
        Ok(brief)
    }

    /// The Scout loop behind every entry point; `call` holds what swarm mode changes.
    async fn run_scout_call(
        &self,
        question: &str,
        prior_dialogue: &[Message],
        call: &ScoutCall<'_>,
        sink: &dyn EventSink,
    ) -> Result<(String, TokenUsage, bool)> {
        let sys = build_system_prompt(AgentRoleProfile::Scout, &self.prompt_ctx);
        let mut enriched_q = match call.seed {
            Some(seed) => format!(
                "<already_run>\n{}\n</already_run>\n\n{question}",
                clip_middle(seed, SCOUT_SEED_MAX_CHARS)
            ),
            None => question.to_string(),
        };
        if let Some(targets) = self.repo_cache.match_relevant_targets(question, 5) {
            enriched_q.push_str(&format!(
                "\n\n<relevant_cached_symbols>\n{targets}\n</relevant_cached_symbols>"
            ));
        }
        if let Some(notes) = self.repo_cache.render_valid_notes(800) {
            enriched_q.push_str(&format!(
                "\n\n<cached_exploration>\n{notes}\n</cached_exploration>"
            ));
        }

        // The Scout transcript is private to this call, so slices returned in an
        // earlier turn are not "already in context" here.
        self.tools.read_tracker.clear_turn_slices();

        let mut msgs = Vec::with_capacity(prior_dialogue.len() + 2);
        msgs.push(Message::system(sys));
        msgs.extend_from_slice(prior_dialogue);
        msgs.push(Message::user(enriched_q));
        let defs = ToolExecutor::scout_definitions();
        let mut total_usage = TokenUsage::default();
        let max_steps = call
            .max_steps
            .map_or(self.config.scout_max_steps, |cap| {
                cap.min(self.config.scout_max_steps)
            })
            .max(3);
        let scout_think = self.config.research_think();
        let mut asked_for_answer = false;

        let max_ctx_tokens = u64::try_from(self.config.local_num_ctx).unwrap_or(98_304);
        let compact_threshold = 36_000u64.min((max_ctx_tokens * 60) / 100);
        let mut next_compact_at = compact_threshold;
        let mut evidence: Vec<String> = Vec::new();
        let mut last_notes = String::new();

        for step in 0..max_steps {
            let mut est_input_tokens = estimate_history_tokens(&msgs);
            if est_input_tokens > next_compact_at {
                let (compacted, compacted_count) = compact_stale_tool_outputs(&msgs, 6);
                if compacted_count > 0 {
                    let after_tokens = estimate_history_tokens(&compacted);
                    msgs = compacted;
                    self.tools.read_tracker.clear_turn_slices();
                    sink.on_event(TurnEvent::ContextCompacted {
                        before_tokens: est_input_tokens,
                        after_tokens,
                        compacted_count,
                    });
                    est_input_tokens = after_tokens;
                }
                next_compact_at = compact_threshold.max(est_input_tokens + compact_threshold / 4);
            }
            sink.on_event(TurnEvent::ModelTurnStarted {
                role_label: "Scout".to_string(),
                model: self.research.model_id().to_string(),
                think: scout_think,
                is_cloud: false,
                step: step + 1,
                max_steps,
                est_input_tokens,
                max_ctx_tokens,
            });
            let step_start = Instant::now();
            let tracker = ContentTrackingSink::new(sink);
            let first = self
                .research
                .complete_streaming(
                    CompletionRequest {
                        messages: msgs.clone(),
                        tools: defs.clone(),
                        think: scout_think,
                        temperature: Some(self.config.local_temperature),
                    },
                    &tracker,
                )
                .await;
            let resp = match first {
                Ok(r) => r,
                Err(err) => {
                    let retry_think = if is_guard_error(&format!("{err:#}")) {
                        // One retry with thinking off: the cached symbols above
                        // already pinpoint the targets, so a fresh low-effort
                        // pass usually completes instead of cutting the Scout off.
                        sink.on_event(TurnEvent::PhaseStarted {
                            label:
                                "Scout hit the thinking/timeout guard - retrying once with thinking off"
                                    .to_string(),
                        });
                        msgs.push(Message::user(
                            "[System correction: your previous pass was cut off by a thinking/timeout guard. Do not reason at length - call `read_file` on the pinpointed targets now, then answer.]",
                        ));
                        let (compacted, compacted_count) = compact_stale_tool_outputs(&msgs, 2);
                        if compacted_count > 0 {
                            msgs = compacted;
                            self.tools.read_tracker.clear_turn_slices();
                        }
                        ThinkLevel::None
                    } else if let Some(hint) =
                        model_not_installed_hint(&err, self.research.model_id())
                    {
                        return Err(err.context(hint));
                    } else {
                        sink.on_event(TurnEvent::PhaseStarted {
                            label: format!(
                                "Scout model request failed ({}) - retrying once",
                                short_error(&err)
                            ),
                        });
                        tokio::time::sleep(Duration::from_secs(2)).await;
                        scout_think
                    };
                    let retry = self
                        .research
                        .complete_streaming(
                            CompletionRequest {
                                messages: msgs.clone(),
                                tools: defs.clone(),
                                think: retry_think,
                                temperature: Some(self.config.local_temperature),
                            },
                            &tracker,
                        )
                        .await;
                    match retry {
                        Ok(r) => r,
                        Err(retry_err) if !evidence.is_empty() => {
                            let reason = short_error(&retry_err);
                            sink.on_event(TurnEvent::PhaseStarted {
                                label: format!(
                                    "Scout stopped early ({reason}) - returning gathered evidence"
                                ),
                            });
                            return Ok((
                                degraded_scout_answer(&reason, &evidence, &last_notes),
                                total_usage,
                                false,
                            ));
                        }
                        Err(retry_err) => return Err(retry_err),
                    }
                }
            };
            let step_ms = u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX);
            total_usage.accumulate(&resp.usage);

            sink.on_event(TurnEvent::ModelTurnFinished {
                thinking_chars: resp.thinking.as_ref().map_or(0, String::len),
                elapsed_ms: step_ms,
                has_tool_calls: !resp.tool_calls.is_empty(),
                usage: resp.usage.clone(),
            });

            if resp.tool_calls.is_empty() {
                if !resp.content.trim().is_empty() {
                    return Ok((resp.content, total_usage, tracker.did_emit_content()));
                }
                msgs.push(Message::user(call.synthesis_request.map_or_else(
                    || "Summarize your findings clearly and concisely.".to_string(),
                    |shape| format!("Write the brief now. {shape}"),
                )));
                asked_for_answer = true;
                break;
            }

            if !resp.content.trim().is_empty() {
                last_notes.clone_from(&resp.content);
            }
            msgs.push(Message::assistant(
                resp.content.clone(),
                resp.tool_calls.clone(),
            ));
            for (idx, tc) in resp.tool_calls.iter().enumerate() {
                let summary = summarize_tool_call(tc);
                sink.on_event(TurnEvent::ToolStarted {
                    call_id: tc.id.clone(),
                    name: tc.name.clone(),
                    summary: summary.clone(),
                });
                let tool_start = Instant::now();
                let out = self.tools.execute(tc).await;
                let tool_ms = u64::try_from(tool_start.elapsed().as_millis()).unwrap_or(u64::MAX);
                let out_bytes = out.output.len();
                let out_lines = out.output.lines().count();
                if !out.is_error && evidence.len() < 40 {
                    evidence.push(format!("{} {summary}", tc.name));
                }
                sink.on_event(TurnEvent::ToolFinished {
                    call_id: tc.id.clone(),
                    name: tc.name.clone(),
                    summary,
                    elapsed_ms: tool_ms,
                    is_error: out.is_error,
                    is_verification_failure: out.is_verification_failure,
                    output_bytes: out_bytes,
                    output_lines: out_lines,
                });
                let mut tool_output = out.output;
                if step + 2 == max_steps && idx + 1 == resp.tool_calls.len() {
                    tool_output.push_str(
                        "\n[Note: 1 exploration step left — gather only what is strictly needed or answer now.]",
                    );
                }
                msgs.push(Message::tool_result(&tc.id, &tc.name, tool_output));
            }
        }

        // Request final synthesis without tools if step cap reached
        if let (Some(shape), false) = (call.synthesis_request, asked_for_answer) {
            // Many tool outputs back, the format asked for in the first message has
            // lost to the system prompt's long one unless it is repeated here.
            msgs.push(Message::user(format!(
                "[Exploration budget used: no more tool calls.] Write the brief now from what you have read. {shape}"
            )));
        }
        if estimate_history_tokens(&msgs) > compact_threshold {
            let (compacted, compacted_count) = compact_stale_tool_outputs(&msgs, 6);
            if compacted_count > 0 {
                let before_tokens = estimate_history_tokens(&msgs);
                msgs = compacted;
                sink.on_event(TurnEvent::ContextCompacted {
                    before_tokens,
                    after_tokens: estimate_history_tokens(&msgs),
                    compacted_count,
                });
            }
        }
        let synth_est = estimate_history_tokens(&msgs);
        sink.on_event(TurnEvent::ModelTurnStarted {
            role_label: "Scout".to_string(),
            model: self.research.model_id().to_string(),
            think: scout_think,
            is_cloud: false,
            step: max_steps,
            max_steps,
            est_input_tokens: synth_est,
            max_ctx_tokens,
        });
        let step_start = Instant::now();
        let tracker = ContentTrackingSink::new(sink);
        let mut synth = self
            .research
            .complete_streaming(
                CompletionRequest {
                    messages: msgs.clone(),
                    tools: Vec::new(),
                    think: scout_think,
                    temperature: Some(self.config.local_temperature),
                },
                &tracker,
            )
            .await;
        if synth
            .as_ref()
            .is_err_and(|err| is_guard_error(&format!("{err:#}")))
        {
            sink.on_event(TurnEvent::PhaseStarted {
                label: "Scout synthesis hit the thinking/timeout guard - retrying once with thinking off"
                    .to_string(),
            });
            let (compacted, _) = compact_stale_tool_outputs(&msgs, 2);
            synth = self
                .research
                .complete_streaming(
                    CompletionRequest {
                        messages: compacted,
                        tools: Vec::new(),
                        think: ThinkLevel::None,
                        temperature: Some(self.config.local_temperature),
                    },
                    &tracker,
                )
                .await;
        }
        let final_resp = match synth {
            Ok(r) => r,
            Err(err) if !evidence.is_empty() => {
                return Ok((
                    degraded_scout_answer(&short_error(&err), &evidence, &last_notes),
                    total_usage,
                    false,
                ));
            }
            Err(err) => return Err(err),
        };
        let step_ms = u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX);
        total_usage.accumulate(&final_resp.usage);
        sink.on_event(TurnEvent::ModelTurnFinished {
            thinking_chars: final_resp.thinking.as_ref().map_or(0, String::len),
            elapsed_ms: step_ms,
            has_tool_calls: false,
            usage: final_resp.usage,
        });
        if final_resp.content.trim().is_empty() {
            if evidence.is_empty() {
                anyhow::bail!(
                    "Scout model returned no answer text (its output budget may have gone to reasoning) - retry, rephrase, or lower the research think level"
                );
            }
            return Ok((
                degraded_scout_answer("the model returned no answer text", &evidence, &last_notes),
                total_usage,
                false,
            ));
        }
        Ok((final_resp.content, total_usage, tracker.did_emit_content()))
    }

    /// Adaptive Ox-First Plan Creation:
    /// 1. Enriches with `ox plan enrich` (0 LLM cost when `.sageox/` active).
    /// 2. Scouts affected files locally via `inkling-2-mini-64k` (`think: low`).
    /// 3. Synthesizes structured `PlanSpec` via Subscription Architect (after `ox agent redact`),
    ///    or local `inkling-2-mini-64k` (`think: xhigh`) if offline/no cloud provider.
    /// 4. Persists to SageOx Ledger (`plan.html` / `plan.md`) when `OxMode::Active`,
    ///    or `.devcode/plans/<slug>.md` when `Standalone`!
    pub async fn create_adaptive_plan(&self, topic: &str) -> Result<(PlanSpec, SavedPlanReceipt)> {
        self.create_adaptive_plan_with_sink(topic, &NoopEventSink)
            .await
    }

    pub async fn create_adaptive_plan_with_sink(
        &self,
        topic: &str,
        sink: &dyn EventSink,
    ) -> Result<(PlanSpec, SavedPlanReceipt)> {
        if self.ox.is_active() {
            sink.on_event(TurnEvent::PhaseStarted {
                label: "Enriching plan with SageOx team context".to_string(),
            });
        }
        let enrichment: PlanEnrichment =
            tokio::time::timeout(OX_PLAN_ENRICH_TIMEOUT, self.ox.enrich_plan(topic, &[]))
                .await
                .unwrap_or_default();

        let quiet_sink = ThinkingOnlySink(sink);
        let scout_result = self
            .run_scout_with_sink(
                &format!(
                    "Produce a Builder-ready evidence brief for planning: {topic}\n\
\
Return ONLY the Scout output format: ## Answer, ## Evidence, ## Callers / Dependents, ## Edit targets, ## Unknowns.\n\
- For every file the plan will touch: exact repo-relative path, symbol name, and read window (start-end lines, +/-25 around the symbol).\n\
- Quote the exact current text of every snippet the plan will replace (verbatim, from files you actually read) so the Architect can write copy-paste `edit_file` old/new text.\n\
- List all callers/dependents of each changed symbol and the existing test(s) that cover it (path + test name), or state explicitly that none exists.\n\
- State the crate/package name for each file (needed for `cargo check -p <crate>` / `cargo test -p <crate>`).\n\
- Do not propose a design; only report evidence and unknowns."
                ),
                &quiet_sink,
            )
            .await;
        let scout_brief = match scout_result {
            Ok(brief) if !brief.trim().is_empty() => {
                if brief.starts_with(DEGRADED_SCOUT_PREFIX) {
                    sink.on_event(TurnEvent::PhaseStarted {
                        label: "Scout brief is incomplete — planning from partial evidence"
                            .to_string(),
                    });
                }
                brief
            }
            other => {
                let why = match other {
                    Err(err) => short_error(&err),
                    Ok(_) => "empty brief".to_string(),
                };
                sink.on_event(TurnEvent::PhaseStarted {
                    label: format!("Scout failed ({why}) — planning without repository evidence"),
                });
                format!(
                    "(NO SCOUT EVIDENCE - the Scout failed: {why}. Nothing in the repository was read. Do NOT invent file paths, symbols, line numbers or Old/New text. For every step name the read window the Builder must inspect first, use `Old text: (read window above, replace <symbol> only)`, and list everything unverified under `biggest_risk`.)"
                )
            }
        };

        let architect_sys = build_system_prompt(AgentRoleProfile::Architect, &self.prompt_ctx);
        let plan_prompt = format!(
            "Create an engineering plan for: {topic}\n\n\
Scout findings (evidence only - trust only the quoted, read lines):\n{scout_brief}\n\n\
SageOx enrichment guidance:\n{guidance}\n\n\
The Builder executing this plan cannot re-research and must not need to think: every step must be copy-and-apply.\n\
- `files`: every file to touch, repo-relative, in edit order.\n\
- `steps`: one self-contained step per file/change: `<path> - <symbol> (lines <a>-<b>): <exact change, incl. new signatures/names/imports> - verify: <exact cargo command>`. Reject any step that does not name a symbol, a line window, and a verification command.\n\
- `implementation_notes`: one `## Edit spec: <path>` block per file (in edit order) with `Symbol:`, `Read window:`, verbatim `Old text:` / `New text:` blocks when the Scout quoted them (otherwise `Old text: (read window above, replace <symbol> only)` plus exact signature/behaviour), `Do not touch:`, and `Verify: <exact command>`; then `## Verification` (smallest proving command set) and `## Out of scope`.\n\n\
Respond ONLY with a valid JSON object matching this schema:\n\
{{\n  \"title\": \"...\",\n  \"summary\": \"1-2 sentence overview\",\n  \"conclusion\": \"Decision-first core approach\",\n  \"biggest_risk\": \"Primary risk and mitigation\",\n  \"files\": [\"path/a.rs\"],\n  \"steps\": [\"Step 1...\", \"Step 2...\"],\n  \"implementation_notes\": \"Edit specs as specified above\"\n}}",
            guidance = if enrichment.guidance.is_empty() {
                "(none)"
            } else {
                &enrichment.guidance
            }
        );

        let mut plan_dialogue = vec![Message::user(plan_prompt)];
        let raw_plan_json = self
            .architect_complete(&architect_sys, &plan_dialogue, sink)
            .await?;
        let spec = match parse_plan_spec(topic, &raw_plan_json) {
            Ok(spec) => spec,
            Err(parse_err) => {
                sink.on_event(TurnEvent::PhaseStarted {
                    label: format!(
                        "Architect output was not a usable plan ({parse_err}) — retrying once, JSON only"
                    ),
                });
                if !raw_plan_json.trim().is_empty() {
                    plan_dialogue.push(Message::assistant(
                        tail_chars(&raw_plan_json, 6_000),
                        Vec::new(),
                    ));
                }
                plan_dialogue.push(Message::user(format!(
                    "[System correction: your previous reply could not be used ({parse_err}). Respond again with ONLY the complete JSON object in the schema above - no prose, no markdown fences, no reasoning. Keep `implementation_notes` concise enough to finish the object.]"
                )));
                let retry_json = self
                    .architect_complete(&architect_sys, &plan_dialogue, sink)
                    .await?;
                parse_plan_spec(topic, &retry_json).map_err(|err| {
                    anyhow::anyhow!(
                        "Architect did not return a usable plan after one retry ({err}); nothing was saved. Raw output:\n{}",
                        head_chars(&retry_json, 2_000)
                    )
                })?
            }
        };

        sink.on_event(TurnEvent::PhaseStarted {
            label: "Saving plan artifact".to_string(),
        });
        let receipt = tokio::time::timeout(
            OX_PLAN_SAVE_TIMEOUT,
            self.ox.save_adaptive_plan(&spec, Some(&enrichment)),
        )
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "saving the plan timed out after {}s",
                OX_PLAN_SAVE_TIMEOUT.as_secs()
            )
        })?
        .context("failed saving adaptive plan")?;

        Ok((spec, receipt))
    }

    /// One tool-free Architect completion: the cloud Architect when configured,
    /// falling back to the local Architect if the cloud call fails or times out.
    async fn architect_complete(
        &self,
        architect_sys: &str,
        dialogue: &[Message],
        sink: &dyn EventSink,
    ) -> Result<String> {
        self.architect_complete_at(architect_sys, dialogue, None, sink)
            .await
    }

    /// `local_think` overrides the orchestrator's configured thinking level for a local Architect.
    async fn architect_complete_at(
        &self,
        architect_sys: &str,
        dialogue: &[Message],
        local_think: Option<ThinkLevel>,
        sink: &dyn EventSink,
    ) -> Result<String> {
        if let Some(cloud) = &self.cloud {
            if self.ox.is_active() {
                sink.on_event(TurnEvent::PhaseStarted {
                    label: "Redacting secrets before Cloud Architect synthesis".to_string(),
                });
            }
            let mut plan_msgs = vec![Message::system(self.redact_for_cloud(architect_sys).await)];
            for msg in dialogue {
                let mut redacted = msg.clone();
                redacted.content = self.redact_for_cloud(&msg.content).await;
                plan_msgs.push(redacted);
            }
            let plan_est = estimate_history_tokens(&plan_msgs);
            sink.on_event(TurnEvent::ModelTurnStarted {
                role_label: "Architect".to_string(),
                model: format!("{} ({})", cloud.name(), cloud.model_id()),
                think: ThinkLevel::High,
                is_cloud: true,
                step: 1,
                max_steps: 1,
                est_input_tokens: plan_est,
                max_ctx_tokens: 0,
            });
            let step_start = Instant::now();
            let progress = PlanProgressSink {
                inner: sink,
                role_label: "Cloud Architect",
                chars: AtomicUsize::new(0),
            };
            let outcome = tokio::time::timeout(
                CLOUD_CALL_TIMEOUT,
                cloud.complete_streaming(
                    CompletionRequest {
                        messages: plan_msgs,
                        tools: Vec::new(),
                        think: ThinkLevel::High,
                        temperature: Some(0.2),
                    },
                    &progress,
                ),
            )
            .await;
            let failure = match outcome {
                Ok(Ok(resp)) => {
                    sink.on_event(TurnEvent::ModelTurnFinished {
                        thinking_chars: resp.thinking.as_ref().map_or(0, String::len),
                        elapsed_ms: u64::try_from(step_start.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                        has_tool_calls: false,
                        usage: resp.usage,
                    });
                    return Ok(resp.content);
                }
                Ok(Err(err)) => short_error(&err),
                Err(_) => format!("no response after {}s", CLOUD_CALL_TIMEOUT.as_secs()),
            };
            sink.on_event(TurnEvent::PhaseStarted {
                label: format!(
                    "Cloud Architect failed ({failure}) — falling back to the local Architect"
                ),
            });
        }

        let architect = self.orchestrator_local.as_ref().unwrap_or(&self.local);
        let architect_think = local_think
            .or(self.config.agents.orchestrator.think)
            .unwrap_or(ThinkLevel::XHigh);
        let mut plan_msgs = vec![Message::system(architect_sys)];
        plan_msgs.extend_from_slice(dialogue);
        let plan_est = estimate_history_tokens(&plan_msgs);
        let max_ctx_tokens = u64::try_from(self.config.local_num_ctx).unwrap_or(98_304);
        sink.on_event(TurnEvent::ModelTurnStarted {
            role_label: "Architect".to_string(),
            model: architect.model_id().to_string(),
            think: architect_think,
            is_cloud: false,
            step: 1,
            max_steps: 1,
            est_input_tokens: plan_est,
            max_ctx_tokens,
        });
        let step_start = Instant::now();
        let progress = PlanProgressSink {
            inner: sink,
            role_label: "Architect",
            chars: AtomicUsize::new(0),
        };
        let resp = architect
            .complete_streaming(
                CompletionRequest {
                    messages: plan_msgs,
                    tools: Vec::new(),
                    think: architect_think,
                    temperature: Some(self.config.local_temperature),
                },
                &progress,
            )
            .await?;
        sink.on_event(TurnEvent::ModelTurnFinished {
            thinking_chars: resp.thinking.as_ref().map_or(0, String::len),
            elapsed_ms: u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX),
            has_tool_calls: false,
            usage: resp.usage,
        });
        Ok(resp.content)
    }

    /// Executes a user turn through the 3-tier hybrid router with automatic 2-strike cloud escalation.
    pub async fn run_turn(&mut self, user_input: &str) -> Result<TurnReport> {
        self.run_turn_with_sink(user_input, &NoopEventSink).await
    }

    pub async fn run_turn_with_sink(
        &mut self,
        user_input: &str,
        sink: &dyn EventSink,
    ) -> Result<TurnReport> {
        let checkpoint = self.history.len();
        *self.swarm_flight() = None;
        let sticky_swarm = self.session_mode == Some(TaskRouteKind::Swarm)
            && self.next_turn_override.is_none()
            && !user_input.trim_start().starts_with('/');
        let result = match self.take_swarm_request(user_input) {
            SwarmRequest::Task(task) => self.run_swarm_turn(&task, user_input, sink).await,
            SwarmRequest::MissingTask => Err(anyhow::anyhow!(
                "usage: /swarm <task> - describe the change the swarm should make"
            )),
            SwarmRequest::No => {
                if sticky_swarm {
                    sink.on_event(TurnEvent::PhaseStarted {
                        label: "Swarm mode: this does not read as an edit request - answering without the swarm (`/swarm <task>` forces it)".to_string(),
                    });
                }
                self.run_turn_inner(user_input, sink).await
            }
        };
        if let Err(err) = &result {
            // Never leave a dangling request (with its execution spec) or an
            // unanswered tool call for the next turn to trip over.
            self.settle_unfinished_turn(
                checkpoint,
                &format!("aborted by an error ({})", short_error(err)),
            );
        }
        result
    }

    async fn run_turn_inner(
        &mut self,
        user_input: &str,
        sink: &dyn EventSink,
    ) -> Result<TurnReport> {
        let turn_start = Instant::now();
        let invoked_skill = self
            .skills
            .parse_slash_invocation(user_input)
            .map(|(skill, args)| (skill.clone(), args.to_string()));
        let has_prior_builder_activity = self
            .history
            .iter()
            .any(|m| m.role == Role::Tool || !m.tool_calls.is_empty());
        let one_shot = self.next_turn_override.take();
        let route = if invoked_skill.is_some() {
            TaskRouteKind::LocalBuilderWithEscalation
        } else if let Some(override_route) = one_shot {
            override_route
        } else if let Some(session_route) = self.session_mode.filter(|r| *r != TaskRouteKind::Swarm)
        {
            session_route
        } else {
            let base = classify_prompt(user_input);
            // Once a session has active Builder tool history, keep follow-up questions
            // (e.g. "Did you run the save?") on Builder so it retains `bash`/`write_file`
            // tools instead of being silently downgraded to read-only Scout.
            if base == TaskRouteKind::ScoutOnly
                && has_prior_builder_activity
                && !user_input.trim().to_ascii_lowercase().starts_with("/scout")
                && !is_conversational_greeting(&user_input.trim().to_ascii_lowercase())
            {
                TaskRouteKind::LocalBuilderWithEscalation
            } else {
                base
            }
        };
        // Swarm turns are dispatched before this function; a worker is a Builder turn.
        let route = if route == TaskRouteKind::Swarm {
            TaskRouteKind::LocalBuilderWithEscalation
        } else {
            route
        };
        let mut whispers = Vec::new();
        let mut total_usage = TokenUsage::default();

        if route == TaskRouteKind::PlanFirst {
            let clean_topic = user_input.trim_start_matches("/plan").trim();
            let topic = if clean_topic.is_empty() {
                user_input
            } else {
                clean_topic
            };
            let (spec, receipt) = self.create_adaptive_plan_with_sink(topic, sink).await?;
            let formatted = format_plan_receipt(&spec, &receipt);
            let model_used = self
                .cloud
                .as_ref()
                .map(|c| format!("{} ({})", c.name(), c.model_id()))
                .unwrap_or_else(|| {
                    format!(
                        "ollama-local ({})",
                        self.orchestrator_local
                            .as_ref()
                            .unwrap_or(&self.local)
                            .model_id()
                    )
                });

            let u_msg = Message::user(user_input);
            let a_msg = Message::assistant(formatted.clone(), Vec::new());
            let _ = self.session_recorder.append(&u_msg, None);
            let _ = self.session_recorder.append(&a_msg, Some(&model_used));
            self.queue_ox_log("user", user_input);
            self.queue_ox_log("assistant", &formatted);
            self.history.push(u_msg);
            self.history.push(a_msg);

            return Ok(TurnReport {
                answer: formatted,
                route,
                model_used,
                escalated_to_cloud: self.cloud.is_some(),
                whispers,
                elapsed_ms: u64::try_from(turn_start.elapsed().as_millis()).unwrap_or(u64::MAX),
                usage: total_usage,
                streamed_answer: false,
                auto_commit_sha: None,
            });
        }

        if route == TaskRouteKind::ScoutOnly {
            let _ = self.repo_cache.refresh_incremental();
            let prior = self.recent_dialogue_context();
            let (answer, usage, streamed_answer) =
                self.run_scout_tracked(user_input, &prior, sink).await?;
            if !answer.starts_with(DEGRADED_SCOUT_PREFIX) {
                self.repo_cache.record_exploration_note(user_input, &answer);
            }

            let u_msg = Message::user(user_input);
            let a_msg = Message::assistant(answer.clone(), Vec::new());
            let _ = self.session_recorder.append(&u_msg, None);
            let _ = self
                .session_recorder
                .append(&a_msg, Some(self.research.model_id()));
            self.queue_ox_log("user", user_input);
            self.queue_ox_log("assistant", &answer);
            self.history.push(u_msg);
            self.history.push(a_msg);

            return Ok(TurnReport {
                answer,
                route,
                model_used: format!(
                    "{} (think={})",
                    self.research.model_id(),
                    self.config.research_think().as_ollama_str()
                ),
                escalated_to_cloud: false,
                whispers,
                elapsed_ms: u64::try_from(turn_start.elapsed().as_millis()).unwrap_or(u64::MAX),
                usage,
                streamed_answer,
                auto_commit_sha: None,
            });
        }

        // Refresh incremental file/symbol cache (~2ms) and attach matched file+line targets
        let _ = self.repo_cache.refresh_incremental();
        let mut enriched_input = if let Some((ref skill, ref skill_args)) = invoked_skill {
            sink.on_event(TurnEvent::PhaseStarted {
                label: format!("Loading skill `{}` ({})", skill.name, skill.display_path),
            });
            let body = self
                .skills
                .load_body(skill)
                .unwrap_or_else(|e| format!("(failed to read {}: {e:#})", skill.display_path));
            let task_line = if skill_args.is_empty() {
                format!(
                    "Execute the `{}` skill workflow now for the current repository/session.",
                    skill.name
                )
            } else {
                skill_args.clone()
            };
            format!(
                "<active_skill name=\"{}\" path=\"{}\">\n{body}\n</active_skill>\n\nUser request: {task_line}",
                skill.name, skill.display_path
            )
        } else {
            user_input.to_string()
        };
        if let Some(targets) = self.repo_cache.match_relevant_targets(user_input, 6) {
            enriched_input.push_str(&format!(
                "\n\n<relevant_cached_symbols>\n{targets}\n</relevant_cached_symbols>"
            ));
        }
        if let Some(notes) = self.repo_cache.render_valid_notes(800) {
            enriched_input.push_str(&format!(
                "\n\n<cached_exploration>\n{notes}\n</cached_exploration>"
            ));
        }

        // Consult-first pre-turn check when `OxMode::Active`
        if self.ox.is_active() && has_consult_cue(user_input) {
            sink.on_event(TurnEvent::PhaseStarted {
                label: "Consulting SageOx team memory".to_string(),
            });
            let consult =
                tokio::time::timeout(OX_INLINE_TIMEOUT, self.ox.consult_team_memory(user_input))
                    .await;
            if consult.is_err() {
                sink.on_event(TurnEvent::PhaseStarted {
                    label: "SageOx consult timed out — continuing without it".to_string(),
                });
            }
            if let Some(mem_hits) = consult.ok().flatten() {
                enriched_input.push_str(&format!(
                    "\n\n<sageox_consult_hits>\n{mem_hits}\n</sageox_consult_hits>"
                ));
            }
        }

        let prev_assistant_reply: Option<String> = self
            .history
            .iter()
            .rev()
            .find(|m| {
                m.role == Role::Assistant && m.tool_calls.is_empty() && !m.content.trim().is_empty()
            })
            .map(|m| m.content.clone());

        let user_confirmed_approach =
            is_user_confirmation_reply(user_input, prev_assistant_reply.as_deref());
        let lower_input = user_input.trim().to_ascii_lowercase();
        let resumes_edit_turn = is_bare_resume_reply(&lower_input)
            && self.history.iter().any(|m| {
                m.tool_calls
                    .iter()
                    .any(|tc| matches!(tc.name.as_str(), "edit_file" | "write_file"))
            });
        // Edit pressure (the edit spec and the "stop reading, start editing" pacing
        // notes) only applies to turns that actually ask for code changes.
        let edit_task = invoked_skill.is_none()
            && (user_confirmed_approach || resumes_edit_turn || is_edit_request(&lower_input));

        // Detailed execution spec: the Builder applies, it does not re-think.
        // Pre-filled from the cached symbols/notes gathered above so the first
        // tool call can be a batched read_file, not orientation prose.
        enriched_input.push_str(if edit_task {
            EDIT_EXECUTION_SPEC
        } else {
            NEUTRAL_EXECUTION_SPEC
        });
        if user_confirmed_approach {
            enriched_input.push_str(
                "\n\n[Execution directive: The user has confirmed the approach. Do NOT re-summarize findings or ask for confirmation again — proceed directly to implementing the changes with `edit_file`/`write_file` and verifying them.]",
            );
        }

        let user_msg = Message::user(enriched_input);
        let _ = self.session_recorder.append(&user_msg, None);
        self.queue_ox_log("user", user_input);
        let turn_start_idx = self.history.len();
        self.history.push(user_msg);

        // Reset per-turn duplicate-read slice tracker so new turns always read fresh content
        self.tools.read_tracker.clear_turn_slices();

        let defs = ToolExecutor::builder_definitions();
        let mut consecutive_verif_failures = 0usize;
        let mut consecutive_failed_edits = 0usize;
        let mut consecutive_read_steps = 0usize;
        let mut unproductive_steps = 0usize;
        let mut duplicate_tool_calls = 0usize;
        let mut retried_verbatim_repeat = false;
        // Guard and transient-error retries count consecutive failures; a healthy
        // step resets them. `total_guard_retries` is the whole-turn backstop.
        let mut guard_retries = 0usize;
        let mut total_guard_retries = 0usize;
        let mut transient_retries = 0usize;
        let mut empty_response_retries = 0usize;
        let mut force_low_think = false;
        let mut force_none_think = false;
        let mut low_think_until_step = 0usize;
        let mut tool_runs = ToolRunLedger::default();
        let mut stuck_reason: Option<String> = None;
        let mut skip_model_summary = false;
        let mut has_edited = false;
        let mut escalated = false;
        let mut escalation_attempts = 0usize;
        let mut next_escalation_step = 0usize;
        let mut published_wip_murmur = false;
        let mut progress = TurnProgress::default();
        let mut last_step_think = self.config.builder_think;
        let max_steps = self.config.builder_max_steps.max(4);
        let max_ctx_tokens = u64::try_from(self.config.local_num_ctx).unwrap_or(98_304);
        let soft_compact_threshold = 36_000u64.min((max_ctx_tokens * 60) / 100);
        let hard_ctx_limit = (max_ctx_tokens * 80) / 100;
        let mut next_compact_at = soft_compact_threshold;

        for step in 0..max_steps {
            let mut est_tokens = estimate_history_tokens(&self.history);
            // Compact in batches: rewriting history on every step would force Ollama
            // to re-evaluate everything after the rewritten message each time.
            if est_tokens > next_compact_at {
                let (compacted, mut compacted_count) = compact_stale_tool_outputs(&self.history, 8);
                if compacted_count > 0 {
                    self.history = compacted;
                }
                if estimate_history_tokens(&self.history) > hard_ctx_limit {
                    compacted_count += trim_context_hard(&mut self.history, turn_start_idx);
                }
                if compacted_count > 0 {
                    let after_tokens = estimate_history_tokens(&self.history);
                    sink.on_event(TurnEvent::ContextCompacted {
                        before_tokens: est_tokens,
                        after_tokens,
                        compacted_count,
                    });
                    est_tokens = after_tokens;
                    // Compacted output is no longer "already in context".
                    tool_runs.forget_all();
                    self.tools.read_tracker.clear_turn_slices();
                }
                next_compact_at =
                    soft_compact_threshold.max(est_tokens + soft_compact_threshold / 4);
            }

            let mut step_think = if force_none_think {
                ThinkLevel::None
            } else if force_low_think {
                ThinkLevel::Low
            } else {
                let selected = select_builder_step_think(
                    self.config.builder_think,
                    step,
                    has_edited,
                    consecutive_verif_failures,
                    est_tokens,
                );
                if step < low_think_until_step
                    && consecutive_verif_failures == 0
                    && think_rank(selected) > think_rank(ThinkLevel::Low)
                {
                    ThinkLevel::Low
                } else {
                    selected
                }
            };
            // Output budget is tied to think level in the provider, so a step that came
            // back empty (or edits that keep failing) retries at a higher tier.
            let think_floor = builder_think_floor(
                empty_response_retries,
                consecutive_failed_edits,
                force_low_think || force_none_think,
            );
            if let Some(floor) = think_floor {
                if think_rank(step_think) < think_rank(floor) {
                    step_think = floor;
                }
            }
            last_step_think = step_think;

            sink.on_event(TurnEvent::ModelTurnStarted {
                role_label: "Builder".to_string(),
                model: self.local.model_id().to_string(),
                think: step_think,
                is_cloud: false,
                step: step + 1,
                max_steps,
                est_input_tokens: est_tokens,
                max_ctx_tokens,
            });
            let step_start = Instant::now();
            let tracker = ContentTrackingSink::new(sink);
            let resp = match self
                .local
                .complete_streaming(
                    CompletionRequest {
                        messages: self.history.clone(),
                        tools: defs.clone(),
                        think: step_think,
                        temperature: Some(self.config.local_temperature),
                    },
                    &tracker,
                )
                .await
            {
                Ok(r) => r,
                Err(err) => {
                    if is_guard_error(&format!("{err:#}")) {
                        if guard_retries < 2 && total_guard_retries < 6 {
                            guard_retries += 1;
                            total_guard_retries += 1;
                            // First retry: same work at low think. Second: no
                            // thinking at all - the spec above is complete
                            // enough to apply mechanically.
                            if guard_retries == 2 {
                                force_none_think = true;
                            } else {
                                force_low_think = true;
                            }
                            let before = estimate_history_tokens(&self.history);
                            let (compacted, compacted_count) =
                                compact_stale_tool_outputs(&self.history, 2);
                            if compacted_count > 0 {
                                let after = estimate_history_tokens(&compacted);
                                self.history = compacted;
                                tool_runs.forget_all();
                                self.tools.read_tracker.clear_turn_slices();
                                sink.on_event(TurnEvent::ContextCompacted {
                                    before_tokens: before,
                                    after_tokens: after,
                                    compacted_count,
                                });
                                next_compact_at =
                                    soft_compact_threshold.max(after + soft_compact_threshold / 4);
                            }
                            sink.on_event(TurnEvent::PhaseStarted {
                                label: format!("Hit step timeout/thinking guard - compacting context and retrying (attempt {guard_retries}/2)"),
                            });
                            if guard_retries == 1 {
                                self.history.push(Message::user(GUARD_RETRY_CORRECTION));
                            }
                            continue;
                        }
                        stuck_reason = Some(GUARD_STUCK_REASON.to_string());
                        skip_model_summary = true;
                        break;
                    }
                    // A model that is not installed stays missing however often it is asked.
                    let err = match model_not_installed_hint(&err, self.local.model_id()) {
                        Some(hint) => {
                            transient_retries = 2;
                            err.context(hint)
                        }
                        None => err,
                    };
                    // Any other provider error (HTTP 5xx, connection reset, bad
                    // stream chunk) is usually transient: retry before giving up.
                    if transient_retries < 2 {
                        transient_retries += 1;
                        sink.on_event(TurnEvent::PhaseStarted {
                            label: format!(
                                "Local model request failed ({}) - retrying ({transient_retries}/2)",
                                short_error(&err)
                            ),
                        });
                        tokio::time::sleep(Duration::from_secs(if transient_retries == 1 {
                            2
                        } else {
                            5
                        }))
                        .await;
                        continue;
                    }
                    if progress.tool_steps == 0 {
                        return Err(err);
                    }
                    stuck_reason =
                        Some(format!("local model request failed: {}", short_error(&err)));
                    skip_model_summary = true;
                    break;
                }
            };
            if guard_retries > 0 {
                low_think_until_step = step + 4;
            }
            guard_retries = 0;
            transient_retries = 0;
            force_low_think = false;
            force_none_think = false;
            progress.model_steps += 1;

            let step_ms = u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX);
            total_usage.accumulate(&resp.usage);

            sink.on_event(TurnEvent::ModelTurnFinished {
                thinking_chars: resp.thinking.as_ref().map_or(0, String::len),
                elapsed_ms: step_ms,
                has_tool_calls: !resp.tool_calls.is_empty(),
                usage: resp.usage.clone(),
            });

            if resp.tool_calls.is_empty() && resp.content.trim().is_empty() {
                // No tool call and no answer: typically the output cap was spent on
                // reasoning or cut a tool call short. Never treat it (or the raw
                // thinking) as the final answer.
                if empty_response_retries < 2 {
                    empty_response_retries += 1;
                    sink.on_event(TurnEvent::PhaseStarted {
                        label: format!(
                            "Builder returned no tool call or answer - retrying with a larger output budget ({empty_response_retries}/2)"
                        ),
                    });
                    if self.history.last().map(|m| m.content.as_str())
                        != Some(EMPTY_RESPONSE_CORRECTION)
                    {
                        self.history.push(Message::user(EMPTY_RESPONSE_CORRECTION));
                    }
                    continue;
                }
                stuck_reason = Some(
                    "local model returned no tool call or answer 3 times in a row".to_string(),
                );
                skip_model_summary = true;
                break;
            }
            empty_response_retries = 0;

            let assistant_msg = Message::assistant(resp.content.clone(), resp.tool_calls.clone());
            let _ = self
                .session_recorder
                .append(&assistant_msg, Some(&resp.model));
            self.history.push(assistant_msg);

            if resp.tool_calls.is_empty() {
                let streamed = tracker.did_emit_content();
                let answer = resp.content;

                // Detect small-model in-context repetition lock-in where the model copy-pastes
                // its previous question/check-in verbatim, OR re-asks for confirmation after
                // the user already confirmed the approach.
                let repeated_prev_reply = prev_assistant_reply
                    .as_deref()
                    .is_some_and(|prev| is_near_verbatim_repeat(prev, &answer));
                let reasked_confirmation =
                    user_confirmed_approach && looks_like_confirmation_request(&answer);
                if !has_edited && (repeated_prev_reply || reasked_confirmation) {
                    let _ = self.history.pop();
                    if !retried_verbatim_repeat {
                        retried_verbatim_repeat = true;
                        let phase_label = if reasked_confirmation {
                            "Builder asked to confirm again — nudging to start implementing"
                        } else {
                            "Detected repeated reply — nudging Builder to respond to your latest message"
                        };
                        sink.on_event(TurnEvent::PhaseStarted {
                            label: phase_label.to_string(),
                        });
                        let correction = if reasked_confirmation {
                            "[System correction: The user ALREADY confirmed the approach. Do NOT re-summarize findings or ask for confirmation again — immediately call `edit_file`/`write_file` to implement the changes now.]"
                        } else if user_confirmed_approach {
                            "[System correction: Your reply repeated your previous message verbatim without taking action. The user ALREADY answered your questions above. Do NOT repeat those questions — immediately apply the requested code edits with `edit_file` now.]"
                        } else {
                            "[System correction: Your reply repeated your previous message verbatim. Do NOT repeat it. Respond to the user's latest message: answer it directly, or carry out what it asks with tools.]"
                        };
                        self.history.push(Message::user(correction));
                        continue;
                    }
                    let msg = if reasked_confirmation {
                        "Paused: the local model kept asking for confirmation instead of applying edits. Try `/compact` or `/clear`, or switch to a cloud backend with `/cloud`."
                            .to_string()
                    } else {
                        "Paused: the local model repeated its previous reply verbatim instead of acting on your answer. Try `/clear` to reset repetition context, or switch to a cloud backend with `/cloud`."
                            .to_string()
                    };
                    let notice = Message::assistant(msg.clone(), Vec::new());
                    let _ = self.session_recorder.append(&notice, Some(&resp.model));
                    self.queue_ox_log("assistant", &msg);
                    self.history.push(notice);
                    return Ok(TurnReport {
                        answer: msg,
                        route,
                        model_used: format!(
                            "{} (think={})",
                            resp.model,
                            step_think.as_ollama_str()
                        ),
                        escalated_to_cloud: escalated,
                        whispers,
                        elapsed_ms: u64::try_from(turn_start.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                        usage: total_usage,
                        streamed_answer: false,
                        auto_commit_sha: None,
                    });
                }

                let auto_commit_sha = if self.config.auto_commit {
                    self.worktree
                        .as_ref()
                        .and_then(|wt| wt.auto_commit_turn(user_input).ok().flatten())
                } else {
                    None
                };
                self.queue_ox_log("assistant", &answer);
                return Ok(TurnReport {
                    answer,
                    route,
                    model_used: format!("{} (think={})", resp.model, step_think.as_ollama_str()),
                    escalated_to_cloud: escalated,
                    whispers,
                    elapsed_ms: u64::try_from(turn_start.elapsed().as_millis()).unwrap_or(u64::MAX),
                    usage: total_usage,
                    streamed_answer: streamed,
                    auto_commit_sha,
                });
            }

            if !published_wip_murmur && self.ox.is_active() {
                published_wip_murmur = true;
                let summary: String = user_input.chars().take(160).collect();
                let ox = self.ox.clone();
                self.queue_ox_job(async move {
                    let _ = ox
                        .publish_murmur("wip", &format!("devcode working on: {summary}"), &[])
                        .await;
                });
            }

            let mut step_was_productive = false;
            let mut step_had_duplicate = false;
            // Resets the "you have only been reading" pacing counter.
            let mut step_advanced = false;

            let call_count = resp.tool_calls.len();
            for (tc_idx, tc) in resp.tool_calls.iter().enumerate() {
                let sig = format!("{}:{}", tc.name, tc.arguments);
                let is_duplicate = tool_runs.is_duplicate(&sig);
                if is_duplicate {
                    duplicate_tool_calls += 1;
                    step_had_duplicate = true;
                }
                let is_edit_tool = matches!(tc.name.as_str(), "edit_file" | "write_file");
                let bash_cmd = (tc.name == "bash")
                    .then(|| bash_command(&tc.arguments))
                    .flatten();
                let is_verification = bash_cmd.is_some_and(is_verification_command);
                let bash_productive = tc.name == "bash"
                    && (is_verification || is_productive_bash_command(&tc.arguments));
                let summary = summarize_tool_call(tc);
                sink.on_event(TurnEvent::ToolStarted {
                    call_id: tc.id.clone(),
                    name: tc.name.clone(),
                    summary: summary.clone(),
                });
                let tool_start = Instant::now();
                let out = if tc.name == "ask_user" {
                    let result_str = handle_ask_user_tool(&tc.arguments, sink).await;
                    step_advanced = true;
                    devcode_tools::ToolOutcome {
                        output: result_str,
                        is_error: false,
                        is_verification_failure: false,
                    }
                } else if is_duplicate
                    && (tc.name == "search_code" || (tc.name == "bash" && !bash_productive))
                {
                    // Only read-only calls are short-circuited, and only while nothing
                    // has been mutated or compacted since their last run.
                    devcode_tools::ToolOutcome {
                        output: format!(
                            "[Already ran this exact `{}` call and nothing has changed since — use the output already in context and proceed.]",
                            tc.name
                        ),
                        is_error: false,
                        is_verification_failure: false,
                    }
                } else {
                    self.tools.execute(tc).await
                };
                let tool_ms = u64::try_from(tool_start.elapsed().as_millis()).unwrap_or(u64::MAX);
                let out_bytes = out.output.len();
                let out_lines = out.output.lines().count();
                sink.on_event(TurnEvent::ToolFinished {
                    call_id: tc.id.clone(),
                    name: tc.name.clone(),
                    summary,
                    elapsed_ms: tool_ms,
                    is_error: out.is_error,
                    is_verification_failure: out.is_verification_failure,
                    output_bytes: out_bytes,
                    output_lines: out_lines,
                });
                progress.tool_steps += 1;

                let mutated = !out.is_error
                    && (is_edit_tool
                        || (bash_productive
                            && !is_verification
                            && !is_duplicate
                            && !bash_cmd.is_some_and(is_read_only_vcs_command)));
                tool_runs.record(sig, out.is_error, mutated);
                if mutated {
                    duplicate_tool_calls = 0;
                    step_advanced = true;
                }

                let mut edit_failure_nudge = false;
                if is_edit_tool {
                    if out.is_error {
                        consecutive_failed_edits += 1;
                        edit_failure_nudge = consecutive_failed_edits == 2;
                    } else {
                        consecutive_failed_edits = 0;
                        has_edited = true;
                        step_was_productive = true;
                        if let Some(path) = tc.arguments.get("path").and_then(|v| v.as_str()) {
                            progress.record_modified(path);
                        }
                    }
                } else if !is_duplicate
                    && (matches!(
                        tc.name.as_str(),
                        "read_file" | "ask_user" | "load_skill" | "create_pr" | "update_pr"
                    ) || bash_productive)
                {
                    step_was_productive = true;
                }

                if out.is_verification_failure {
                    consecutive_verif_failures += 1;
                } else if is_verification && !out.is_error {
                    // Only a passing verification clears the strike count; `git status`
                    // or `ls` between two failing runs must not.
                    consecutive_verif_failures = 0;
                }
                if is_verification {
                    if let Some(cmd) = bash_cmd {
                        progress.last_verification =
                            Some((collapse_inline(cmd, 120), !out.is_error));
                    }
                }
                if !out.is_error {
                    let edited = is_edit_tool
                        .then(|| tc.arguments.get("path").and_then(serde_json::Value::as_str))
                        .flatten();
                    if let Some(path) = edited {
                        // Exact and O(1); the walk below is throttled and may skip.
                        let _ = self.repo_cache.refresh_paths(&[path]);
                    } else if is_edit_tool || tc.name == "bash" {
                        let _ = self.repo_cache.refresh_incremental();
                    }
                }

                let mut tool_output = out.output;
                if edit_failure_nudge {
                    // Let the re-read below return real content instead of "already in context".
                    self.tools.read_tracker.clear_turn_slices();
                    tool_runs.forget_reads();
                    tool_output.push_str(
                        "\n[Two edits in a row failed. Call `read_file` on the exact line window again, then copy `target` verbatim from that output (whitespace and indentation included) and keep it short and unique. Do not retry from memory.]",
                    );
                }
                if !has_edited && tc.name == "bash" && is_shell_file_read_command(&tc.arguments) {
                    tool_output.push_str(
                        "\n[Tip: Use `read_file(path, start_line, end_line)` instead of `bash` `sed`/`cat`/`head` — `read_file` is required before `edit_file` and avoids the shell-loop guard.]",
                    );
                }

                self.tool_step_counter += 1;
                if self.tool_step_counter.is_multiple_of(10) && self.ox.is_active() {
                    let entries =
                        tokio::time::timeout(OX_INLINE_TIMEOUT, self.ox.heartbeat_entries())
                            .await
                            .unwrap_or_default();
                    let mut coworker_notes = Vec::new();
                    for entry in entries {
                        if !entry.id.is_empty() && !self.seen_whisper_ids.insert(entry.id.clone()) {
                            continue;
                        }
                        sink.on_event(TurnEvent::Whisper(entry.message.clone()));
                        whispers.push(entry.message.clone());
                        if entry.is_coworker {
                            coworker_notes.push(entry.message);
                        }
                    }
                    if !coworker_notes.is_empty() {
                        tool_output.push_str(&format!(
                            "\n[SageOx coworker whisper: {}]",
                            coworker_notes.join(" | ")
                        ));
                    }
                }

                if tc_idx + 1 == call_count {
                    if step_advanced {
                        consecutive_read_steps = 0;
                    } else {
                        consecutive_read_steps += 1;
                    }
                    if edit_task && !has_edited && consecutive_read_steps == 4 {
                        let cur_k = estimate_history_tokens(&self.history) / 1000;
                        tool_output.push_str(&format!(
                            "\n[Builder pacing note: You have spent 4 steps exploring (~{cur_k}k tokens in context). Start applying changes with `edit_file`/`write_file` now, or call `ask_user` ONLY if a requirement is genuinely ambiguous.]"
                        ));
                    } else if edit_task && !has_edited && consecutive_read_steps == 8 {
                        tool_output.push_str(
                            "\n[Builder pacing note: You have spent 8 steps exploring without editing any files. Stop reading and immediately apply your first edit with `edit_file` or `write_file` now.]",
                        );
                    }
                    if step + 2 == max_steps {
                        tool_output.push_str(
                            "\n[Note: 1 tool step remaining in this turn — finish verification or prepare to summarize your progress.]",
                        );
                    }
                }

                let tool_msg = Message::tool_result(&tc.id, &tc.name, tool_output);
                let _ = self.session_recorder.append(&tool_msg, None);
                self.history.push(tool_msg);
            }

            if step_was_productive {
                unproductive_steps = 0;
                if !step_had_duplicate {
                    // Only back-to-back repeats mean "stuck"; stray repeats spread
                    // over a long turn must not add up to a pause.
                    duplicate_tool_calls = 0;
                }
            } else {
                unproductive_steps += 1;
            }

            if consecutive_failed_edits >= 6 {
                stuck_reason = Some(format!(
                    "{consecutive_failed_edits} consecutive `edit_file`/`write_file` attempts failed"
                ));
                break;
            }
            if let Some(reason) =
                detect_stuck_builder_loop(unproductive_steps, has_edited, duplicate_tool_calls)
            {
                stuck_reason = Some(reason.to_string());
                break;
            }

            // 2-Strike Escalation to Cloud Subscription Architect
            let verif_strikes = consecutive_verif_failures >= self.config.max_local_retries;
            let edit_strikes = consecutive_failed_edits >= 3;
            if (verif_strikes || edit_strikes)
                && !escalated
                && escalation_attempts < 2
                && step >= next_escalation_step
            {
                if let Some(cloud_label) = self.lead_label() {
                    escalation_attempts += 1;
                    sink.on_event(TurnEvent::Escalating {
                        reason: if verif_strikes {
                            format!(
                                "{consecutive_verif_failures} consecutive verification failures"
                            )
                        } else {
                            format!("{consecutive_failed_edits} consecutive failed edits")
                        },
                        cloud_provider: cloud_label,
                    });
                    let failure = match self.request_lead_escalation(sink).await {
                        Ok(guidance) if !guidance.trim().is_empty() => {
                            escalated = true;
                            consecutive_verif_failures = 0;
                            self.history.push(Message::user(format!(
                                "[Lead Escalation Guidance]\n{guidance}\n\nApply this fix cleanly and re-run verification."
                            )));
                            None
                        }
                        Ok(_) => Some("empty reply".to_string()),
                        Err(err) => Some(short_error(&err)),
                    };
                    if let Some(failure) = failure {
                        // Back off instead of re-escalating after every step.
                        next_escalation_step = step + 6;
                        sink.on_event(TurnEvent::PhaseStarted {
                            label: format!(
                                "Escalation failed ({failure}) — continuing with the coding model"
                            ),
                        });
                    }
                }
            }
        }

        // Graceful tool-free status summary (if stuck) or final synthesis (if `max_steps` reached).
        let reason_text = stuck_reason
            .clone()
            .unwrap_or_else(|| "tool step limit reached".to_string());
        let (answer, model_name, streamed) = if skip_model_summary {
            // The local model is the thing that is failing: asking it for a summary
            // would only add another full step timeout to the wait.
            sink.on_event(TurnEvent::PhaseStarted {
                label: format!("Agent paused ({reason_text})"),
            });
            (
                render_pause_message(&reason_text, &progress),
                self.local.model_id().to_string(),
                false,
            )
        } else {
            // Compact stale tool outputs first so synthesis never re-hits a prompt-prefill timeout.
            let before = estimate_history_tokens(&self.history);
            if before > soft_compact_threshold {
                let (compacted, synth_compacted) = compact_stale_tool_outputs(&self.history, 2);
                if synth_compacted > 0 {
                    let after = estimate_history_tokens(&compacted);
                    self.history = compacted;
                    sink.on_event(TurnEvent::ContextCompacted {
                        before_tokens: before,
                        after_tokens: after,
                        compacted_count: synth_compacted,
                    });
                }
            }
            let mut synth_msgs = self.history.clone();
            if stuck_reason.is_some() {
                sink.on_event(TurnEvent::PhaseStarted {
                    label: format!("Agent paused ({reason_text}) — summarizing progress"),
                });
                synth_msgs.push(Message::user(format!(
                    "Execution paused automatically because: {reason_text}. Do NOT call any more tools. Do NOT ask the user to confirm an approach they already approved. In 3–5 concise bullets, state only (1) which files you inspected or modified so far and (2) the exact next edit you will make when resumed."
                )));
            } else {
                synth_msgs.push(Message::user(
                    "You have reached the tool step limit for this turn. Do not call any more tools. Clearly summarize what you found or completed so far, citing relevant file paths and any remaining next steps.",
                ));
            }
            let synth_est = estimate_history_tokens(&synth_msgs);
            sink.on_event(TurnEvent::ModelTurnStarted {
                role_label: "Builder".to_string(),
                model: self.local.model_id().to_string(),
                think: ThinkLevel::Low,
                is_cloud: false,
                step: max_steps,
                max_steps,
                est_input_tokens: synth_est,
                max_ctx_tokens,
            });
            let step_start = Instant::now();
            let tracker = ContentTrackingSink::new(sink);
            let synth_timeout =
                Duration::from_secs(self.config.local_step_timeout_secs.clamp(30, 150));
            let synth = tokio::time::timeout(
                synth_timeout,
                self.local.complete_streaming(
                    CompletionRequest {
                        messages: synth_msgs,
                        tools: Vec::new(),
                        think: ThinkLevel::Low,
                        temperature: Some(self.config.local_temperature),
                    },
                    &tracker,
                ),
            )
            .await;
            match synth {
                Ok(Ok(final_resp)) => {
                    let step_ms =
                        u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX);
                    total_usage.accumulate(&final_resp.usage);
                    sink.on_event(TurnEvent::ModelTurnFinished {
                        thinking_chars: final_resp.thinking.as_ref().map_or(0, String::len),
                        elapsed_ms: step_ms,
                        has_tool_calls: false,
                        usage: final_resp.usage,
                    });

                    // Guard against the synthesis call parroting a prior check-in / confirmation prompt.
                    let synth_repeated = prev_assistant_reply
                        .as_deref()
                        .is_some_and(|prev| is_near_verbatim_repeat(prev, &final_resp.content))
                        || (user_confirmed_approach
                            && looks_like_confirmation_request(&final_resp.content));
                    if final_resp.content.trim().is_empty() {
                        (
                            render_pause_message(&reason_text, &progress),
                            final_resp.model,
                            false,
                        )
                    } else if !has_edited && synth_repeated {
                        (
                            format!(
                                "Paused automatically ({reason_text}). Your confirmation is already recorded — run `/compact` to trim context or reply `continue` to resume editing without re-confirming."
                            ),
                            final_resp.model,
                            tracker.did_emit_content(),
                        )
                    } else {
                        (
                            final_resp.content,
                            final_resp.model,
                            tracker.did_emit_content(),
                        )
                    }
                }
                failed => {
                    let why = match failed {
                        Ok(Err(err)) => short_error(&err),
                        _ => format!("no summary after {}s", synth_timeout.as_secs()),
                    };
                    (
                        render_pause_message(
                            &format!("{reason_text}; the summary call also failed: {why}"),
                            &progress,
                        ),
                        self.local.model_id().to_string(),
                        false,
                    )
                }
            }
        };
        let final_assistant = Message::assistant(answer.clone(), Vec::new());
        let _ = self
            .session_recorder
            .append(&final_assistant, Some(&model_name));
        self.queue_ox_log("assistant", &answer);
        self.history.push(final_assistant);

        let auto_commit_sha = if self.config.auto_commit {
            self.worktree
                .as_ref()
                .and_then(|wt| wt.auto_commit_turn(user_input).ok().flatten())
        } else {
            None
        };

        Ok(TurnReport {
            answer,
            route,
            model_used: format!("{model_name} (think={})", last_step_think.as_ollama_str()),
            escalated_to_cloud: escalated,
            whispers,
            elapsed_ms: u64::try_from(turn_start.elapsed().as_millis()).unwrap_or(u64::MAX),
            usage: total_usage,
            streamed_answer: streamed,
            auto_commit_sha,
        })
    }

    /// Points one role at a local Ollama model for the rest of the session.
    pub fn set_local_agent_model(&mut self, kind: devcode_core::config::AgentKind, model: &str) {
        use devcode_core::config::AgentKind;
        let agent = self.config.agents.get_mut(kind);
        if !agent.backend.eq_ignore_ascii_case("local") {
            agent.think = None;
        }
        agent.backend = "local".to_string();
        agent.model = Some(model.to_string());
        if agent.think.is_none() {
            agent.think = Some(match kind {
                AgentKind::Research => ThinkLevel::Low,
                AgentKind::Coding => ThinkLevel::High,
                AgentKind::Orchestrator => ThinkLevel::XHigh,
            });
        }
        if kind == AgentKind::Orchestrator {
            self.cloud = None;
        }
        self.config.sync_legacy_from_agents();
        self.local = build_agent_ollama_provider(&self.config, self.config.coding_model());
        self.research = build_agent_ollama_provider(&self.config, self.config.research_model());
        let orch = &self.config.agents.orchestrator;
        self.orchestrator_local = orch
            .model
            .as_deref()
            .filter(|m| {
                orch.backend.eq_ignore_ascii_case("local") && *m != self.config.coding_model()
            })
            .map(|m| build_agent_ollama_provider(&self.config, m));
    }

    /// Label of whichever lead takes escalations: the cloud lead, else a local orchestrator.
    fn lead_label(&self) -> Option<String> {
        if let Some(cloud) = &self.cloud {
            return Some(format!("{} ({})", cloud.name(), cloud.model_id()));
        }
        self.orchestrator_local
            .as_ref()
            .map(|lead| format!("local orchestrator ({})", lead.model_id()))
    }

    async fn request_lead_escalation(&self, sink: &dyn EventSink) -> Result<String> {
        if let Some(cloud) = &self.cloud {
            return self.request_cloud_escalation(cloud.as_ref(), sink).await;
        }
        let lead = self
            .orchestrator_local
            .as_ref()
            .context("no orchestrator is configured for escalation")?;
        self.request_cloud_escalation(lead, sink).await
    }

    /// The task to run as a swarm, when this turn asks for one: `/swarm <task>`, a
    /// one-shot swarm override, or a sticky swarm session on an edit-style request.
    fn take_swarm_request(&mut self, user_input: &str) -> SwarmRequest {
        let trimmed = user_input.trim();
        if let Some(rest) = trimmed.strip_prefix("/swarm") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                let task = rest.trim();
                if task.is_empty() {
                    return SwarmRequest::MissingTask;
                }
                // `/mode swarm` followed by `/swarm <task>` is one swarm turn, not two.
                if self.next_turn_override == Some(TaskRouteKind::Swarm) {
                    self.next_turn_override = None;
                }
                return SwarmRequest::Task(task.to_string());
            }
        }
        if trimmed.starts_with('/') {
            return SwarmRequest::No;
        }
        if self.next_turn_override == Some(TaskRouteKind::Swarm) {
            self.next_turn_override = None;
            return SwarmRequest::Task(trimmed.to_string());
        }
        if self.next_turn_override.is_none()
            && self.session_mode == Some(TaskRouteKind::Swarm)
            && classify_prompt(trimmed) == TaskRouteKind::LocalBuilderWithEscalation
            && is_swarm_edit_request(&trimmed.to_ascii_lowercase())
        {
            return SwarmRequest::Task(trimmed.to_string());
        }
        SwarmRequest::No
    }

    async fn run_swarm_turn(
        &mut self,
        task: &str,
        user_input: &str,
        sink: &dyn EventSink,
    ) -> Result<TurnReport> {
        let turn_start = Instant::now();
        let u_msg = Message::user(user_input);
        let _ = self.session_recorder.append(&u_msg, None);
        *self.swarm_flight() = Some(SwarmInFlight {
            user_input: user_input.to_string(),
            ..SwarmInFlight::default()
        });
        let run = self.run_swarm_inner(task, sink).await;
        *self.swarm_flight() = None;

        let a_msg = Message::assistant(run.answer.clone(), Vec::new());
        let _ = self.session_recorder.append(&a_msg, Some("swarm"));
        self.queue_ox_log("user", user_input);
        self.queue_ox_log("assistant", &run.answer);
        self.history.push(u_msg);
        self.history.push(a_msg);
        let _ = self.repo_cache.refresh_incremental();

        let auto_commit_sha = if self.config.auto_commit {
            self.worktree
                .as_ref()
                .and_then(|wt| wt.auto_commit_turn(user_input).ok().flatten())
        } else {
            None
        };
        let lead = self
            .lead_label()
            .unwrap_or_else(|| format!("coding model ({}) as its own lead", self.local.model_id()));
        Ok(TurnReport {
            answer: run.answer,
            route: TaskRouteKind::Swarm,
            model_used: format!("{lead} -> {} x{}", self.local.model_id(), run.workers_run),
            escalated_to_cloud: false,
            whispers: Vec::new(),
            elapsed_ms: u64::try_from(turn_start.elapsed().as_millis()).unwrap_or(u64::MAX),
            usage: run.usage,
            streamed_answer: false,
            auto_commit_sha,
        })
    }

    /// Evidence for the orchestrator without a model call: the files the repo cache
    /// matches to the task, inlined with line numbers. `None` when nothing matches.
    fn swarm_context_pack(&self, task: &str) -> Option<String> {
        const MAX_FILE_LINES: usize = SWARM_PACK_MAX_FILE_LINES;
        const MAX_PACK_CHARS: usize = SWARM_PACK_MAX_CHARS;
        let targets = self.repo_cache.match_relevant_targets(task, 8);
        // Files the task names by path come first and are shown further down: the
        // orchestrator can only write an exact edit for text it has in front of it.
        let named = task_named_files(&self.tools.repo_root, task);
        if targets.is_none() && named.is_empty() {
            return None;
        }
        let targets = targets.unwrap_or_default();
        let mut paths: Vec<&str> = named.iter().map(String::as_str).collect();
        for line in targets.lines() {
            if let Some(path) = target_line_path(line) {
                if !paths
                    .iter()
                    .any(|p| order_file_key(p) == order_file_key(path))
                {
                    paths.push(path);
                }
            }
        }
        let mut pack = format!("Files matched to the task:\n{targets}\n");
        let mut inlined = 0usize;
        for (n, path) in paths.into_iter().enumerate() {
            let is_named = n < named.len();
            let Ok(text) = std::fs::read_to_string(self.tools.repo_root.join(path)) else {
                continue;
            };
            let total = text.lines().count();
            let max_lines = if is_named {
                SWARM_PACK_NAMED_FILE_LINES
            } else {
                MAX_FILE_LINES
            };
            // Once the named files are in, the rest only fill a smaller budget: an
            // orchestrator without a prompt cache reads every token before it writes.
            let budget = if named.is_empty() || is_named {
                MAX_PACK_CHARS
            } else {
                SWARM_PACK_NAMED_REST_CHARS
            };
            let mut block = format!("\n=== {path} ({total} lines) ===\n");
            for (n, l) in text.lines().take(max_lines).enumerate() {
                block.push_str(&format!("{:>4} | {l}\n", n + 1));
            }
            if total > max_lines {
                block.push_str(&format!(
                    "... ({} more lines not shown; tell the worker to read the window it needs)\n",
                    total - max_lines
                ));
            }
            if pack.len() + block.len() > budget {
                pack.push_str(&format!("\n=== {path} ({total} lines) === not inlined (size budget); tell the worker which window to read\n"));
                continue;
            }
            pack.push_str(&block);
            inlined += 1;
        }
        (inlined > 0).then_some(pack)
    }

    /// Evidence for a diagnosis task without a model call, built from the output of the
    /// failing command devcode just ran: the failure excerpt, then the current text
    /// around each place it points at, the failing tests and the functions they call,
    /// and the small files involved. `None` when no failure site or test body could
    /// be read from disk, which leaves the investigation to the Scout.
    fn swarm_failure_pack(
        &self,
        task: &str,
        cmd: &str,
        failure: &evidence::FailureEvidence,
    ) -> Option<String> {
        let root = &self.tools.repo_root;
        let mut files: Vec<EvidenceFile> = Vec::new();

        for loc in failure.locations.iter().take(EVIDENCE_MAX_LOCATIONS) {
            let Some(idx) = self
                .resolve_failure_path(&loc.path, cmd)
                .and_then(|rel| evidence_file_index(root, &mut files, &rel))
            else {
                continue;
            };
            let file = &mut files[idx];
            let total = file.text.lines().count();
            if let Some(line) = loc.line.filter(|line| (1..=total).contains(line)) {
                file.windows.push((
                    line.saturating_sub(EVIDENCE_WINDOW_PAD).max(1),
                    (line + EVIDENCE_WINDOW_PAD).min(total),
                ));
                file.marks.push(format!("failure at line {line}"));
            }
        }

        let tests = evidence::test_fn_candidates(failure);
        let mut callees: Vec<String> = Vec::new();
        for name in tests.iter().take(EVIDENCE_MAX_TESTS) {
            let Some((idx, def_line)) = self.locate_fn(&mut files, name, true) else {
                continue;
            };
            let file = &mut files[idx];
            let lines: Vec<&str> = file.text.lines().collect();
            let (start, end) = fn_body_range(&lines, def_line, EVIDENCE_MAX_BODY_LINES);
            // Calls nearest above the failing line first: the value an assertion rejects
            // was produced just before it. Calls after the failure never ran.
            let failed_at = file
                .windows
                .iter()
                .map(|&(lo, hi)| (lo + hi) / 2)
                .filter(|line| (start..=end).contains(line))
                .max()
                .unwrap_or(end);
            let order = (start..=failed_at).rev().chain(failed_at + 1..=end);
            for n in order {
                for callee in called_identifiers(&lines[n - 1..n]) {
                    if !tests.contains(&callee) && !callees.contains(&callee) {
                        callees.push(callee);
                    }
                }
            }
            file.windows.push((start, end));
            file.marks.push(format!("test `{name}` at line {def_line}"));
        }
        // The bug is usually in what the failing test calls, not in the test, and often
        // one call further down (`load` is fine, the helper it calls is not). `callees`
        // is ordered nearest-to-the-failure first; each is followed at once by what it
        // calls, so the chain behind the failing line wins the budget.
        let mut queue: Vec<(String, bool)> = callees
            .iter()
            .rev()
            .map(|name| (name.clone(), false))
            .collect();
        let mut seen: Vec<String> = Vec::new();
        let mut bodies = 0usize;
        while let Some((name, depth_two)) = queue.pop() {
            if bodies == EVIDENCE_MAX_CALLEES {
                break;
            }
            if seen.contains(&name) {
                continue;
            }
            seen.push(name.clone());
            let Some((idx, def_line)) = self.locate_fn(&mut files, &name, false) else {
                continue;
            };
            let file = &mut files[idx];
            let lines: Vec<&str> = file.text.lines().collect();
            let window = fn_body_range(&lines, def_line, EVIDENCE_MAX_BODY_LINES);
            if !depth_two {
                let below = called_identifiers(&lines[window.0 - 1..window.1]);
                for callee in below.into_iter().rev() {
                    if !tests.contains(&callee) && !seen.contains(&callee) {
                        queue.push((callee, true));
                    }
                }
            }
            file.windows.push(window);
            file.marks.push(if depth_two {
                format!("`{name}`, one call below a failing test, at line {def_line}")
            } else {
                format!("`{name}`, called by a failing test, at line {def_line}")
            });
            bodies += 1;
        }

        let mut pack = format!(
            "Gathered by devcode, not by a model: it ran `{cmd}` just now and the command failed. Below are the failure output (progress noise removed) and the current text of the code it points at: the failure sites, the failing tests and the functions they call. Line numbers are the ones on disk now. The root cause is usually in the code under test, not in the test. Work out the root cause yourself from these lines and put the exact fix in the work order (the current text and what replaces it), so the worker only has to apply it. Only if the cause is not in the text shown, tell the worker which file and line window to read first. Use `{cmd}` as `final_verify`.\n\nTask: {task}\n\n$ {cmd}\n{}\n",
            failure.excerpt.trim_end()
        );
        if !failure.failing_tests.is_empty() {
            let shown: Vec<&str> = failure
                .failing_tests
                .iter()
                .take(12)
                .map(String::as_str)
                .collect();
            pack.push_str(&format!("\nFailing tests: {}\n", shown.join(", ")));
        }
        let marked: Vec<String> = files
            .iter()
            .filter(|file| !file.marks.is_empty())
            .map(|file| format!("- {}: {}\n", file.path, file.marks.join("; ")))
            .collect();
        if !marked.is_empty() {
            pack.push_str(&format!("\nWhere to look:\n{}", marked.concat()));
        }

        let mut grounded = false;
        let mut left_out: Vec<String> = Vec::new();
        for file in &files {
            let total = file.text.lines().count();
            let whole = (1..=EVIDENCE_WHOLE_FILE_LINES)
                .contains(&total)
                .then(|| whole_file_block(&file.path, &file.text))
                .filter(|block| pack.len() + block.len() <= EVIDENCE_LEAN_CHARS);
            let windows = window_blocks(&file.path, &file.text, &file.windows);
            match [whole, windows]
                .into_iter()
                .flatten()
                .find(|block| pack.len() + block.len() <= SWARM_PACK_MAX_CHARS)
            {
                Some(block) => {
                    pack.push_str(&block);
                    grounded = true;
                }
                None => left_out.push(format!("{} ({total} lines)", file.path)),
            }
        }
        if !grounded {
            return None;
        }

        // Files that define what the failing tests and the failure text name.
        let query = evidence_query(task, failure, &tests, &callees);
        let targets = if query.is_empty() {
            None
        } else {
            self.repo_cache
                .match_relevant_targets(&query, EVIDENCE_MAX_MATCHED_FILES)
        };
        for line in targets.as_deref().unwrap_or_default().lines() {
            let Some(path) = target_line_path(line) else {
                continue;
            };
            if files
                .iter()
                .any(|file| order_file_key(&file.path) == order_file_key(path))
            {
                continue;
            }
            let Some(text) = read_repo_text(root, path) else {
                continue;
            };
            let total = text.lines().count();
            let block = (1..=EVIDENCE_WHOLE_FILE_LINES)
                .contains(&total)
                .then(|| whole_file_block(path, &text))
                .filter(|block| pack.len() + block.len() <= EVIDENCE_LEAN_CHARS);
            match block {
                Some(block) => pack.push_str(&block),
                None => left_out.push(line.trim().trim_start_matches("- ").to_string()),
            }
        }
        if !left_out.is_empty() {
            pack.push_str(&format!(
                "\nRelated, not inlined (tell the worker which window to read):\n- {}\n",
                left_out.join("\n- ")
            ));
        }
        Some(scrub_secrets(&pack).0)
    }

    /// The repo-relative file a path printed by a failing command means: as printed,
    /// under a directory the command changed into, or the one cached file that ends
    /// with it (Go prints bare file names).
    fn resolve_failure_path(&self, printed: &str, cmd: &str) -> Option<String> {
        let root = &self.tools.repo_root;
        let rel = clean_order_file(root, printed);
        if rel.is_empty() || rel.starts_with("..") {
            return None;
        }
        if root.join(&rel).is_file() {
            return Some(rel);
        }
        let dirs: Vec<&str> = cmd
            .split("&&")
            .filter_map(|part| part.trim().strip_prefix("cd "))
            .map(|dir| dir.trim().trim_end_matches('/'))
            .collect();
        if !dirs.is_empty() {
            let under = format!("{}/{rel}", dirs.join("/"));
            if root.join(&under).is_file() {
                return Some(under);
            }
        }
        let suffix = format!("/{rel}");
        let mut matches = self
            .repo_cache
            .files()
            .keys()
            .filter(|path| path.ends_with(&suffix));
        match (matches.next(), matches.next()) {
            (Some(only), None) => Some(only.clone()),
            _ => None,
        }
    }

    /// Where function `name` is defined, as an index into `files` (loading the file
    /// when needed) and a 1-based line. Looks in the files already loaded, then in
    /// the files whose cached symbols hold the name. `search` adds a bounded read of
    /// the cached source files, for test functions the symbol cache does not index;
    /// without it a name defined in several files is left alone.
    fn locate_fn(
        &self,
        files: &mut Vec<EvidenceFile>,
        name: &str,
        search: bool,
    ) -> Option<(usize, usize)> {
        const MAX_SEARCH_FILES: usize = 600;
        const MAX_SEARCH_BYTES: u64 = 6_000_000;
        const MAX_FILE_BYTES: u64 = 400_000;

        for (idx, file) in files.iter().enumerate() {
            if let Some(line) = find_fn_definition(&file.text, name) {
                return Some((idx, line));
            }
        }
        let root = &self.tools.repo_root;
        let cached = self.repo_cache.files();
        let indexed: Vec<&String> = cached
            .iter()
            .filter(|(_, entry)| entry.symbols.iter().any(|sym| sym.name == name))
            .map(|(path, _)| path)
            .collect();
        if search || indexed.len() == 1 {
            for path in indexed {
                let found = read_repo_text(root, path)
                    .and_then(|text| find_fn_definition(&text, name))
                    .and_then(|line| Some((evidence_file_index(root, files, path)?, line)));
                if found.is_some() {
                    return found;
                }
            }
        }
        if !search {
            return None;
        }
        let mut bytes_left = MAX_SEARCH_BYTES;
        for (path, entry) in cached
            .iter()
            .filter(|(path, entry)| entry.byte_len <= MAX_FILE_BYTES && has_source_extension(path))
            .take(MAX_SEARCH_FILES)
        {
            if entry.byte_len > bytes_left {
                break;
            }
            bytes_left -= entry.byte_len;
            let Some(line) = std::fs::read_to_string(root.join(path))
                .ok()
                .and_then(|text| find_fn_definition(&text, name))
            else {
                continue;
            };
            return Some((evidence_file_index(root, files, path)?, line));
        }
        None
    }

    async fn run_swarm_inner(&mut self, task: &str, sink: &dyn EventSink) -> SwarmRun {
        let mut run = SwarmRun::default();
        let mut timing: Vec<String> = Vec::new();
        let mut scout_usage = TokenUsage::default();
        let mut worker_usage = TokenUsage::default();
        let mut worker_calls = 0usize;
        // Planning returns only the plan, so the orchestrator's usage is read off its events.
        let lead_tap = UsageTapSink::new(sink);
        let _ = self.repo_cache.refresh_incremental();

        let phase = Instant::now();
        let mut seed: Option<String> = None;
        // The command behind a direct evidence pack; fix rounds rebuild the pack from it.
        let mut direct_cmd: Option<String> = None;
        let mut source = "files the repo cache matched to the task".to_string();
        let mut pack = None;
        if !(self.config.swarm_scout || needs_investigation(task)) {
            pack = self.swarm_context_pack(task);
        } else if let Some(cmd) =
            evidence::failing_command(task).filter(|_| self.config.swarm_direct_evidence)
        {
            sink.on_event(TurnEvent::PhaseStarted {
                label: format!("Swarm: running `{cmd}` to see the failure"),
            });
            let outcome = self
                .tools
                .execute(&ToolCall {
                    id: "swarm_evidence".to_string(),
                    name: "bash".to_string(),
                    arguments: serde_json::json!({ "command": cmd, "verify": true }),
                })
                .await;
            if !outcome.is_verification_failure
                && bash_outcome_succeeded(&outcome.output, outcome.is_error)
            {
                seed = Some(format!(
                    "$ {cmd}\n(devcode ran this just now and it PASSED, so it does not show the failure the task describes.)\n{}",
                    tail_chars(&outcome.output, 1_500)
                ));
                source = format!("the Scout (`{cmd}` passed when devcode ran it)");
            } else {
                let failure = evidence::parse_failure_in(
                    &outcome.output,
                    &self.tools.repo_root,
                    EVIDENCE_EXCERPT_CHARS,
                );
                pack = self.swarm_failure_pack(task, &cmd, &failure);
                if pack.is_some() {
                    source =
                        format!("devcode ran `{cmd}` and read the code it points at (no Scout)");
                    direct_cmd = Some(cmd);
                } else {
                    seed = Some(format!("$ {cmd}\n{}", failure.excerpt));
                    source = format!("the Scout, starting from the output of `{cmd}`");
                }
            }
            timing.push(format!(
                "{} {}s",
                if pack.is_some() {
                    "evidence"
                } else {
                    "command"
                },
                phase.elapsed().as_secs()
            ));
        }
        let evidence = match pack {
            Some(pack) => pack,
            None => {
                sink.on_event(TurnEvent::PhaseStarted {
                    label: "Swarm: Scout gathering evidence for the orchestrator".to_string(),
                });
                if seed.is_none() {
                    source = "the Scout".to_string();
                }
                let phase = Instant::now();
                let quiet_sink = ThinkingOnlySink(sink);
                let scout_tap = UsageTapSink::new(&quiet_sink);
                let brief = self
                    .run_swarm_scout(task, seed.as_deref(), &scout_tap)
                    .await;
                scout_usage = scout_tap.total();
                timing.push(format!("scout {}s", phase.elapsed().as_secs()));
                match brief {
                    Ok(brief) if !brief.trim().is_empty() => brief,
                    Ok(_) => "(the Scout returned nothing; name the read window each worker must inspect first)".to_string(),
                    Err(err) => format!(
                        "(the Scout failed: {}; nothing was read. Do not invent paths or text; tell each worker which file to read first.)",
                        short_error(&err)
                    ),
                }
            }
        };

        let max_rounds = self.config.swarm_max_rounds;
        let parallel = self.config.swarm_parallel.max(1);
        let worker_sys = build_system_prompt(AgentRoleProfile::Builder, &self.prompt_ctx);
        let mut report = format!("Evidence: {source}.\n");
        let phase = Instant::now();
        let mut plan = self.plan_swarm(task, &evidence, None, &lead_tap).await;
        timing.push(format!("plan {}s", phase.elapsed().as_secs()));
        if !plan.summary.trim().is_empty() {
            report.push_str(&format!("Swarm plan: {}\n", plan.summary.trim()));
        }
        if let Some(note) = plan.note.take() {
            report.push_str(&format!("{note}\n"));
        }

        for round in 0..=max_rounds {
            if round > 0 {
                report.push_str(&format!("\nFix round {round}:\n"));
            }
            let phase = Instant::now();
            let total = plan.work_orders.len();
            let titles: Vec<String> = plan.work_orders.iter().map(|o| o.title.clone()).collect();
            let mut statuses: Vec<Option<String>> = vec![None; total];
            let mut failed_orders = 0usize;
            let mut waves = 0usize;
            // Orders whose planned edits apply are done here, with no model call, before
            // any wave is built; `apply_failures` holds why for the ones that did not.
            let mut applied = 0usize;
            let mut apply_failures: Vec<Option<String>> = vec![None; total];
            if self.config.swarm_direct_edits {
                for idx in 0..total {
                    let order = &plan.work_orders[idx];
                    if order.edits.is_empty() {
                        continue;
                    }
                    match self.apply_order_edits(idx, order).await {
                        Ok(summary) if !order.remaining.trim().is_empty() => {
                            // The edits were only part of the order: a worker does the rest.
                            sink.on_event(TurnEvent::PhaseStarted {
                                label: format!(
                                    "Swarm: applied the exact edits of order {}/{total}, a worker finishes it",
                                    idx + 1
                                ),
                            });
                            let order = &mut plan.work_orders[idx];
                            order.instructions = format!(
                                "devcode has ALREADY applied this order's exact edits ({summary}); they are on disk, so do not make them again. Still to do, and the only thing you do:\n{}\n\nContext for the whole order: {}",
                                order.remaining.trim(),
                                order.instructions.trim()
                            );
                            order.edits.clear();
                            let _ = self.repo_cache.refresh_incremental();
                        }
                        Ok(summary) => {
                            applied += 1;
                            sink.on_event(TurnEvent::PhaseStarted {
                                label: format!(
                                    "Swarm: applied order {}/{total} directly ({})",
                                    idx + 1,
                                    order.files.join(", ")
                                ),
                            });
                            let status = format!("Applied by devcode: {summary}");
                            if let Some(flight) = self.swarm_flight().as_mut() {
                                flight.finished.push(format!(
                                    "{}. {} - {status}",
                                    idx + 1,
                                    titles[idx]
                                ));
                            }
                            statuses[idx] = Some(status);
                        }
                        Err(why) => apply_failures[idx] = Some(why),
                    }
                }
                if applied > 0 {
                    // Workers of this round, the final command and a fix round read the new text.
                    let _ = self.repo_cache.refresh_incremental();
                    timing.push(format!(
                        "applied {}s ({applied} order{})",
                        phase.elapsed().as_secs(),
                        if applied == 1 { "" } else { "s" }
                    ));
                }
            }
            let phase = Instant::now();
            while let Some(wave) = next_swarm_wave(&plan.work_orders, &statuses, parallel) {
                waves += 1;
                let alone = wave.len() == 1;
                sink.on_event(TurnEvent::PhaseStarted {
                    label: if alone {
                        format!("Swarm worker {}/{total}: {}", wave[0] + 1, titles[wave[0]])
                    } else {
                        format!(
                            "Swarm: {} workers in parallel ({})",
                            wave.len(),
                            wave.iter()
                                .map(|i| (i + 1).to_string())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    },
                });
                let limit = Duration::from_secs(self.config.swarm_worker_timeout_secs.max(1));
                let deadline = tokio::time::Instant::now() + limit;
                if let Some(flight) = self.swarm_flight().as_mut() {
                    flight.workers_started += wave.len();
                }
                let worker_sys = &worker_sys;
                let this = &*self;
                // Read as the wave starts, so an order that waited on another sees its edits.
                let briefs: Vec<(usize, String, Vec<String>)> = wave
                    .iter()
                    .map(|&idx| {
                        let mut order = std::borrow::Cow::Borrowed(&plan.work_orders[idx]);
                        if let Some(why) = &apply_failures[idx] {
                            order.to_mut().instructions.push_str(&format!(
                                "\n\ndevcode tried to apply the planned edits below itself and could not, so none of them were written. {why}"
                            ));
                        }
                        let snapshot = snapshot_order_files(&this.tools.repo_root, &order.files);
                        let input = order.render(
                            idx,
                            &titles,
                            task,
                            alone,
                            snapshot.as_ref().map(|s| s.text.as_str()),
                        );
                        (idx, input, snapshot.map(|s| s.shown).unwrap_or_default())
                    })
                    .collect();
                let results = futures_util::future::join_all(briefs.into_iter().map(
                    |(idx, input, shown)| async move {
                        this.run_swarm_worker(idx, worker_sys, input, &shown, deadline, sink)
                            .await
                    },
                ))
                .await;
                for (&idx, worker) in wave.iter().zip(results) {
                    worker_usage.accumulate(&worker.usage);
                    worker_calls += worker.model_calls;
                    run.workers_run += 1;
                    failed_orders += usize::from(worker.failed);
                    // Recorded per wave so an interrupted turn keeps what already ran.
                    for (msg, model) in &worker.transcript {
                        let _ = self.session_recorder.append(msg, model.as_deref());
                    }
                    if let Some(flight) = self.swarm_flight().as_mut() {
                        flight.finished.push(format!(
                            "{}. {} - {}",
                            idx + 1,
                            titles[idx],
                            worker.status
                        ));
                    }
                    statuses[idx] = Some(worker.status);
                }
            }
            for (idx, status) in statuses.iter().enumerate() {
                report.push_str(&format!(
                    "{}. {} - {}\n",
                    idx + 1,
                    titles[idx],
                    status.as_deref().unwrap_or("not run")
                ));
            }
            if waves > 0 {
                timing.push(format!(
                    "workers {}s ({} in {waves} wave{})",
                    phase.elapsed().as_secs(),
                    total - applied,
                    if waves == 1 { "" } else { "s" }
                ));
            }

            let cmd = plan
                .final_verify
                .as_deref()
                .map(str::trim)
                .filter(|c| !c.is_empty())
                .map(str::to_string);
            // `Some(None)` is a pass; `Some(Some(output))` a failure.
            let mut verify_failure: Option<Option<String>> = None;
            if let Some(cmd) = &cmd {
                sink.on_event(TurnEvent::PhaseStarted {
                    label: format!("Swarm: verifying with `{cmd}`"),
                });
                let phase = Instant::now();
                let outcome = self
                    .tools
                    .execute(&ToolCall {
                        id: format!("swarm_verify_{round}"),
                        name: "bash".to_string(),
                        arguments: serde_json::json!({ "command": cmd, "verify": true }),
                    })
                    .await;
                timing.push(format!("verify {}s", phase.elapsed().as_secs()));
                let passed = !outcome.is_verification_failure
                    && bash_outcome_succeeded(&outcome.output, outcome.is_error);
                verify_failure = Some((!passed).then_some(outcome.output));
            }
            let verify_failed = matches!(verify_failure, Some(Some(_)));
            let last_round = round == max_rounds;

            if failed_orders > 0 {
                report.push_str(&format!(
                    "\nINCOMPLETE: {failed_orders} of {total} work order{} failed.\n",
                    if total == 1 { "" } else { "s" }
                ));
            }
            match (&cmd, &verify_failure) {
                (Some(cmd), Some(None)) if failed_orders == 0 => {
                    report.push_str(&format!("\nVerification: `{cmd}` passed.\n"));
                }
                (Some(cmd), Some(None)) => report.push_str(&format!(
                    "Verification: `{cmd}` passed, but it does not cover the failed work orders above.\n"
                )),
                (Some(cmd), Some(Some(output))) if last_round => report.push_str(&format!(
                    "\nVerification: `{cmd}` still FAILED after {max_rounds} fix round(s). Last output:\n{}\n",
                    tail_chars(output, 1_500)
                )),
                (Some(cmd), Some(Some(_))) => report.push_str(&format!(
                    "\nVerification: `{cmd}` FAILED after {}.\n",
                    if round == 0 {
                        "the first pass".to_string()
                    } else {
                        format!("fix round {round}")
                    }
                )),
                _ => report.push_str("\nVerification: the orchestrator named no final command; nothing was run after the workers.\n"),
            }
            if last_round || (!verify_failed && failed_orders == 0) {
                break;
            }

            sink.on_event(TurnEvent::PhaseStarted {
                label: if verify_failed {
                    "Swarm: verification failed — orchestrator writing fix orders"
                } else {
                    "Swarm: work orders failed — orchestrator writing fix orders"
                }
                .to_string(),
            });
            let review = match (&cmd, &verify_failure) {
                (Some(cmd), Some(Some(output))) => format!(
                    "Work orders already executed:\n{report}\n`{cmd}` failed with:\n{}",
                    tail_chars(output, 6_000)
                ),
                _ => format!(
                    "Work orders already executed:\n{report}\nThe work orders marked FAILED did not finish. Their partial edits are on disk: write orders that complete what is still missing."
                ),
            };
            // The files changed, so fix orders are written against what is on disk now.
            let _ = self.repo_cache.refresh_incremental();
            // After a direct evidence pack, the failed final command is read the same way.
            let reread = match (&direct_cmd, &cmd, &verify_failure) {
                (Some(_), Some(cmd), Some(Some(output))) => {
                    let failure = evidence::parse_failure_in(
                        output,
                        &self.tools.repo_root,
                        EVIDENCE_EXCERPT_CHARS,
                    );
                    self.swarm_failure_pack(task, cmd, &failure)
                }
                _ => None,
            };
            let fresh = reread
                .or_else(|| self.swarm_context_pack(task))
                .unwrap_or_else(|| evidence.clone());
            let phase = Instant::now();
            plan = self
                .plan_swarm(task, &fresh, Some(&review), &lead_tap)
                .await;
            timing.push(format!("review {}s", phase.elapsed().as_secs()));
            // Fix orders rarely repeat the final command; the one that failed still decides.
            if plan
                .final_verify
                .as_deref()
                .is_none_or(|c| c.trim().is_empty())
            {
                plan.final_verify = cmd;
            }
            if let Some(note) = plan.note.take() {
                report.push_str(&format!("{note}\n"));
            }
        }
        report.push_str(&format!("\nTiming: {}\n", timing.join(" · ")));
        let lead_usage = lead_tap.total();
        if let Some(line) =
            swarm_models_line(&lead_usage, &worker_usage, worker_calls, &scout_usage)
        {
            report.push_str(&format!("{line}\n"));
        }
        for usage in [&scout_usage, &lead_usage, &worker_usage] {
            run.usage.accumulate(usage);
        }
        run.answer = report.trim_end().to_string();
        run
    }

    /// One swarm worker: a short tool loop on its own history and its own tool
    /// executor, so several can run at once. It never fails the turn; whatever
    /// went wrong is in the returned status for the orchestrator's review.
    async fn run_swarm_worker(
        &self,
        idx: usize,
        system: &str,
        input: String,
        shown_files: &[String],
        deadline: tokio::time::Instant,
        sink: &dyn EventSink,
    ) -> SwarmWorkerResult {
        const TIMED_OUT: &str =
            "stopped at the worker time limit without finishing (edits it made are on disk)";
        let tag = format!("worker {}", idx + 1);
        let tools = ToolExecutor::new(
            self.tools.repo_root.clone(),
            self.ox.clone(),
            self.config.sandbox_bash,
        );
        // `edit_file` refuses a file that was not read; these are already in `input`.
        for file in shown_files {
            tools.read_tracker.record_read(&tools.repo_root.join(file));
        }
        let defs: Vec<_> = ToolExecutor::builder_definitions()
            .into_iter()
            .filter(|d| {
                matches!(
                    d.name.as_str(),
                    "list_files"
                        | "search_code"
                        | "read_file"
                        | "edit_file"
                        | "write_file"
                        | "bash"
                )
            })
            .collect();
        let model = self.local.model_id().to_string();
        let mut history = vec![Message::system(system), Message::user(input)];
        let mut result = SwarmWorkerResult::default();
        result.transcript.push((history[1].clone(), None));
        let mut think = self.config.swarm_worker_think;
        let mut ledger = ToolRunLedger::default();
        let (mut model_failures, mut empty_replies, mut failed_edits, mut duplicates) =
            (0usize, 0usize, 0usize, 0usize);
        let max_steps = self.config.swarm_worker_max_steps.max(4);

        // A worker applies a written order. Long reasoning means the order was unclear or
        // the model is circling, and either way the retry with thinking off is quicker.
        let llm = self
            .local
            .clone()
            .with_guards(Duration::ZERO, self.config.swarm_worker_max_thinking_chars);
        for _ in 0..max_steps {
            let call = llm.complete_streaming(
                CompletionRequest {
                    messages: history.clone(),
                    tools: defs.clone(),
                    think,
                    temperature: Some(self.config.local_temperature),
                },
                &NoopEventSink,
            );
            let Ok(call) = tokio::time::timeout_at(deadline, call).await else {
                return result.fail(TIMED_OUT);
            };
            let resp = match call {
                Ok(resp) => resp,
                Err(err) => {
                    if let Some(hint) = model_not_installed_hint(&err, &model) {
                        return result.fail(hint);
                    }
                    model_failures += 1;
                    if model_failures > 2 {
                        return result.fail(format!(
                            "the model call failed 3 times ({})",
                            short_error(&err)
                        ));
                    }
                    if is_guard_error(&format!("{err:#}")) {
                        think = ThinkLevel::None;
                        history.push(Message::user(GUARD_RETRY_CORRECTION));
                    }
                    continue;
                }
            };
            model_failures = 0;
            result.usage.accumulate(&resp.usage);
            result.model_calls += 1;
            if resp.tool_calls.is_empty() {
                if resp.content.trim().is_empty() {
                    empty_replies += 1;
                    if empty_replies > 2 {
                        return result.fail("the model kept returning nothing");
                    }
                    history.push(Message::user(EMPTY_RESPONSE_CORRECTION));
                    continue;
                }
                let done = Message::assistant(resp.content.clone(), Vec::new());
                result.transcript.push((done, Some(model)));
                result.status = collapse_inline(&tail_chars(&resp.content, 600), 400);
                return result;
            }
            let assistant = Message::assistant(resp.content.clone(), resp.tool_calls.clone());
            result
                .transcript
                .push((assistant.clone(), Some(model.clone())));
            history.push(assistant);

            for tc in &resp.tool_calls {
                let sig = format!("{}:{}", tc.name, tc.arguments);
                let mutating = matches!(tc.name.as_str(), "edit_file" | "write_file" | "bash");
                let call_id = format!("swarm{}-{}", idx + 1, tc.id);
                let output = if ledger.is_duplicate(&sig) && tc.name != "read_file" {
                    duplicates += 1;
                    format!(
                        "[Already ran this exact `{}` call and nothing has changed since - use that output and move on.]",
                        tc.name
                    )
                } else {
                    sink.on_event(TurnEvent::ToolStarted {
                        call_id: call_id.clone(),
                        name: tc.name.clone(),
                        summary: format!("[{tag}] {}", summarize_tool_call(tc)),
                    });
                    let started = Instant::now();
                    let Ok(outcome) = tokio::time::timeout_at(deadline, tools.execute(tc)).await
                    else {
                        sink.on_event(TurnEvent::ToolFinished {
                            call_id,
                            name: tc.name.clone(),
                            summary: format!("[{tag}] {}", summarize_tool_call(tc)),
                            elapsed_ms: u64::try_from(started.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                            is_error: true,
                            is_verification_failure: false,
                            output_bytes: 0,
                            output_lines: 0,
                        });
                        let cut = Message::tool_result(
                            tc.id.clone(),
                            tc.name.clone(),
                            "ERROR: [No result: the worker time limit ended this tool call.]",
                        );
                        result.transcript.push((cut, None));
                        return result.fail(TIMED_OUT);
                    };
                    sink.on_event(TurnEvent::ToolFinished {
                        call_id,
                        name: tc.name.clone(),
                        summary: format!("[{tag}] {}", summarize_tool_call(tc)),
                        elapsed_ms: u64::try_from(started.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                        is_error: outcome.is_error,
                        is_verification_failure: outcome.is_verification_failure,
                        output_bytes: outcome.output.len(),
                        output_lines: outcome.output.lines().count(),
                    });
                    if matches!(tc.name.as_str(), "edit_file" | "write_file") {
                        failed_edits = if outcome.is_error {
                            failed_edits + 1
                        } else {
                            self.note_swarm_edit(tc);
                            0
                        };
                    }
                    ledger.record(sig, outcome.is_error, mutating && !outcome.is_error);
                    outcome.output
                };
                let tool_msg = Message::tool_result(tc.id.clone(), tc.name.clone(), output);
                result.transcript.push((tool_msg.clone(), None));
                history.push(tool_msg);
            }
            if failed_edits >= 4 {
                return result.fail("4 consecutive edits did not apply");
            }
            if duplicates >= 4 {
                return result.fail("stuck repeating the same tool call");
            }
        }
        result.fail(format!("not finished after {max_steps} steps"))
    }

    /// Writes one order's planned edits without a model call and returns a summary per
    /// file. All of the order's files are computed first and written only if every edit
    /// applies; a write that fails part way puts back what was already written. The
    /// error says which edit failed and why, for the worker that takes the order over.
    async fn apply_order_edits(
        &self,
        idx: usize,
        order: &WorkOrder,
    ) -> std::result::Result<String, String> {
        let root = &self.tools.repo_root;
        // Edit numbers per file, files in the order the edits first name them.
        let mut by_file: Vec<(&str, Vec<usize>)> = Vec::new();
        for (n, edit) in order.edits.iter().enumerate() {
            let key = order_file_key(&edit.file);
            match by_file.iter_mut().find(|(f, _)| order_file_key(f) == key) {
                Some((_, numbers)) => numbers.push(n),
                None => by_file.push((edit.file.as_str(), vec![n])),
            }
        }
        // (file, text before or `None` for a new file, text after)
        let mut staged: Vec<(&str, Option<String>, String)> = Vec::new();
        for (file, numbers) in &by_file {
            let before = direct_edit_source(root, file)
                .map_err(|why| format!("Edit {} (`{file}`): {why}", numbers[0] + 1))?;
            let specs: Vec<direct_apply::EditSpec> = numbers
                .iter()
                .map(|&n| direct_apply::EditSpec {
                    old: &order.edits[n].old,
                    new: &order.edits[n].new,
                })
                .collect();
            let after = direct_apply::apply_edits(before.as_deref(), &specs)
                .map_err(|(i, err)| format!("Edit {} (`{file}`): {err}", numbers[i] + 1))?;
            staged.push((file, before, after));
        }
        for (n, (file, before, after)) in staged.iter().enumerate() {
            let Err(why) = self.write_planned(idx, file, before.is_some(), after).await else {
                continue;
            };
            for (file, before, _) in &staged[..n] {
                match before {
                    Some(text) => {
                        let _ = self.write_planned(idx, file, true, text).await;
                    }
                    None => {
                        let _ = std::fs::remove_file(root.join(file));
                    }
                }
            }
            return Err(format!("Writing `{file}` failed: {why}"));
        }
        let mut summaries = Vec::new();
        for (file, before, after) in &staged {
            summaries.push(direct_apply::summarize(file, before.as_deref(), after));
            if let Some(flight) = self.swarm_flight().as_mut() {
                if !flight.edited.iter().any(|p| p == file) {
                    flight.edited.push((*file).to_string());
                }
            }
        }
        Ok(summaries.join("; "))
    }

    /// One whole-file write through the tool executor, so its path, sandbox and secret
    /// rules hold for direct edits as they do for a worker's.
    async fn write_planned(
        &self,
        idx: usize,
        file: &str,
        existed: bool,
        content: &str,
    ) -> std::result::Result<(), String> {
        // `write_file` refuses to overwrite a file that was not read; devcode just read it.
        if existed {
            self.tools
                .read_tracker
                .record_read(&self.tools.repo_root.join(file));
        }
        let outcome = self
            .tools
            .execute(&ToolCall {
                id: format!("swarm_apply_{}", idx + 1),
                name: "write_file".to_string(),
                arguments: serde_json::json!({ "path": file, "content": content }),
            })
            .await;
        if outcome.is_error {
            return Err(collapse_inline(&outcome.output, 200));
        }
        Ok(())
    }

    fn note_swarm_edit(&self, call: &ToolCall) {
        let Some(path) = call.arguments.get("path").and_then(|v| v.as_str()) else {
            return;
        };
        if let Some(flight) = self.swarm_flight().as_mut() {
            if !flight.edited.iter().any(|p| p == path) {
                flight.edited.push(path.to_string());
            }
        }
    }

    /// Asks the orchestrator for work orders. Never fails the turn: unusable output
    /// degrades to a single work order carrying the original task.
    async fn plan_swarm(
        &self,
        task: &str,
        scout_brief: &str,
        review: Option<&str>,
        sink: &dyn EventSink,
    ) -> SwarmPlan {
        sink.on_event(TurnEvent::PhaseStarted {
            label: if review.is_some() {
                "Swarm: orchestrator reviewing the failure".to_string()
            } else {
                "Swarm: orchestrator writing work orders".to_string()
            },
        });
        let sys = build_system_prompt(AgentRoleProfile::Architect, &self.prompt_ctx);
        let situation = match review {
            Some(review) => format!(
                "The previous pass did not finish cleanly. {review}\n\nWrite ONLY the corrective work orders needed to complete the task and make the final command pass. Repeat the same `final_verify`."
            ),
            None => "Split the task into work orders.".to_string(),
        };
        // Only a pack devcode built itself gets the new heading; every other planning
        // prompt stays word for word what it was.
        let evidence_label = if scout_brief.starts_with(DIRECT_PACK_OPENING) {
            "Evidence gathered before planning (trust only quoted, read lines)"
        } else {
            "Scout findings (evidence only - trust only quoted, read lines)"
        };
        let prompt = swarm_plan_prompt(
            task,
            evidence_label,
            scout_brief,
            &situation,
            self.config.swarm_parallel.max(1),
            self.config.swarm_max_orders.max(1),
            self.config.swarm_direct_edits,
        );
        let mut dialogue = vec![Message::user(prompt)];
        let mut think = self.config.swarm_plan_think;
        let mut failure = String::new();
        for attempt in 0..2 {
            let raw = match self
                .architect_complete_at(&sys, &dialogue, Some(think), sink)
                .await
            {
                Ok(raw) => raw,
                Err(err) => {
                    failure = format!("Orchestrator failed ({})", short_error(&err));
                    sink.on_event(TurnEvent::PhaseStarted {
                        label: format!("Swarm: {failure} — running the task as one work order"),
                    });
                    break;
                }
            };
            match parse_swarm_plan(&raw, self.config.swarm_max_orders.max(1)) {
                Ok(mut plan) => {
                    for order in &mut plan.work_orders {
                        clean_order_paths(&self.tools.repo_root, order);
                    }
                    return plan;
                }
                Err(why) if attempt == 0 => {
                    // The local output budget follows the think level, so a plan that
                    // was cut off mid-JSON gets one level more room on the retry.
                    if why.contains("JSON") {
                        think = think_one_above(think);
                    }
                    sink.on_event(TurnEvent::PhaseStarted {
                        label: format!(
                            "Swarm: work orders unusable ({why}) — retrying once, JSON only"
                        ),
                    });
                    if !raw.trim().is_empty() {
                        dialogue.push(Message::assistant(tail_chars(&raw, 6_000), Vec::new()));
                    }
                    dialogue.push(Message::user(format!(
                        "[System correction: your previous reply could not be used ({why}). Respond again with ONLY the complete JSON object in the schema above - no prose, no markdown fences.]"
                    )));
                }
                Err(why) => {
                    failure = format!("Orchestrator's work orders were unusable ({why})");
                    sink.on_event(TurnEvent::PhaseStarted {
                        label: format!("Swarm: work orders unusable ({why}) — running the task as one work order"),
                    });
                }
            }
        }
        SwarmPlan {
            note: Some(format!(
                "{failure}; ran {} as one work order with no plan.",
                if review.is_some() {
                    "the fix"
                } else {
                    "the task"
                }
            )),
            summary: String::new(),
            work_orders: vec![WorkOrder {
                title: collapse_inline(task, 80),
                files: Vec::new(),
                depends_on: Vec::new(),
                instructions: match review {
                    Some(review) => format!("{task}\n\n{review}"),
                    None => task.to_string(),
                },
                verify: String::new(),
                edits: Vec::new(),
                remaining: String::new(),
            }],
            final_verify: None,
        }
    }

    async fn request_cloud_escalation(
        &self,
        cloud: &dyn ModelProvider,
        sink: &dyn EventSink,
    ) -> Result<String> {
        let sys = build_system_prompt(AgentRoleProfile::Architect, &self.prompt_ctx);
        // Bounded: a failing `cargo` run can otherwise put ~70k chars in the tail.
        let recent_tail: String = self
            .history
            .iter()
            .rev()
            .take(6)
            .rev()
            .map(|m| format!("[{:?}]\n{}", m.role, tail_chars(&m.content, 4_000)))
            .collect::<Vec<_>>()
            .join("\n\n");

        let is_cloud = cloud.is_cloud();
        let (redacted_sys, redacted_tail) = if is_cloud {
            if self.ox.is_active() {
                sink.on_event(TurnEvent::PhaseStarted {
                    label: "Redacting context before Cloud Lead escalation".to_string(),
                });
            }
            (
                self.redact_for_cloud(&sys).await,
                self.redact_for_cloud(&recent_tail).await,
            )
        } else {
            (sys, recent_tail)
        };
        let call_timeout = if is_cloud {
            CLOUD_CALL_TIMEOUT
        } else {
            LOCAL_LEAD_TIMEOUT
        };

        let esc_msgs = vec![
            Message::system(redacted_sys),
            Message::user(format!(
                "The Builder (`{}`) is stuck (repeated verification or edit failures). Diagnose the root cause and provide exact, minimal fix steps:\n\n{redacted_tail}",
                self.local.model_id()
            )),
        ];
        let esc_est = estimate_history_tokens(&esc_msgs);
        let quiet_sink = ThinkingOnlySink(sink);
        sink.on_event(TurnEvent::ModelTurnStarted {
            role_label: if is_cloud {
                "Cloud Lead"
            } else {
                "Orchestrator"
            }
            .to_string(),
            model: format!("{} ({})", cloud.name(), cloud.model_id()),
            think: ThinkLevel::High,
            is_cloud,
            step: 1,
            max_steps: 1,
            est_input_tokens: esc_est,
            max_ctx_tokens: 0,
        });
        let step_start = Instant::now();
        let outcome = tokio::time::timeout(
            call_timeout,
            cloud.complete_streaming(
                CompletionRequest {
                    messages: esc_msgs,
                    tools: Vec::new(),
                    think: ThinkLevel::High,
                    temperature: Some(0.1),
                },
                &quiet_sink,
            ),
        )
        .await;
        let result = match outcome {
            Ok(inner) => inner,
            Err(_) => Err(anyhow::anyhow!(
                "no response after {}s",
                call_timeout.as_secs()
            )),
        };
        sink.on_event(TurnEvent::ModelTurnFinished {
            thinking_chars: result
                .as_ref()
                .ok()
                .and_then(|r| r.thinking.as_ref())
                .map_or(0, String::len),
            elapsed_ms: u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX),
            has_tool_calls: false,
            usage: result.as_ref().map(|r| r.usage.clone()).unwrap_or_default(),
        });

        Ok(result?.content)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum SwarmRequest {
    No,
    Task(String),
    /// `/swarm` with nothing after it.
    MissingTask,
}

#[derive(Debug, Default)]
struct SwarmInFlight {
    user_input: String,
    workers_started: usize,
    /// One `n. title - status` line per worker that returned or order devcode applied.
    finished: Vec<String>,
    /// Paths workers changed with `edit_file` / `write_file`, including workers still running.
    edited: Vec<String>,
}

impl SwarmInFlight {
    /// `None` when no worker had started and no order was applied directly, so nothing
    /// can have changed.
    fn interrupt_note(&self) -> Option<String> {
        if self.workers_started == 0 && self.finished.is_empty() {
            return None;
        }
        let mut note = String::from(
            "[Swarm turn interrupted by the user before it finished. Nothing was rolled back: edits the workers made are on disk.]",
        );
        if !self.finished.is_empty() {
            note.push_str(&format!(
                "\nWork orders that finished:\n{}",
                self.finished.join("\n")
            ));
        }
        let by_workers = self
            .finished
            .iter()
            .filter(|line| !line.contains(" - Applied by devcode: "))
            .count();
        let running = self.workers_started.saturating_sub(by_workers);
        if running > 0 {
            note.push_str(&format!(
                "\n{running} worker(s) were stopped mid-order; their work may be partial."
            ));
        }
        note.push_str(&if self.edited.is_empty() {
            "\nNo files were modified with edit_file/write_file.".to_string()
        } else {
            format!("\nFiles modified: {}", self.edited.join(", "))
        });
        Some(note)
    }
}

#[derive(Debug, Default)]
struct SwarmRun {
    answer: String,
    usage: TokenUsage,
    workers_run: usize,
}

#[derive(Debug, Default)]
struct SwarmWorkerResult {
    status: String,
    failed: bool,
    usage: TokenUsage,
    /// Model calls that returned a response.
    model_calls: usize,
    /// Messages with the model that produced them, for the session transcript.
    transcript: Vec<(Message, Option<String>)>,
}

impl SwarmWorkerResult {
    fn fail(mut self, why: impl AsRef<str>) -> Self {
        self.failed = true;
        self.status = format!("FAILED: {}", why.as_ref());
        self
    }
}

/// Whether a bash tool run exited 0. The tool only flags a non-zero exit as an error
/// for commands it recognises as a build or test, so the exit line decides here.
fn bash_outcome_succeeded(output: &str, is_error: bool) -> bool {
    if is_error {
        return false;
    }
    let code = output
        .lines()
        .next()
        .and_then(|line| line.strip_prefix("exit_code:"))
        .and_then(|rest| rest.split_whitespace().next());
    matches!(code, Some("0" | "141"))
}

/// One spelling per path, relative to the repo, so the same-file guard is not fooled
/// by `./src/a.rs` against `src/a.rs` or an absolute path.
/// Repo-relative files the task text names by path (`src/store.rs`), in the order
/// they appear. A bare file name without a directory does not count.
fn task_named_files(repo_root: &std::path::Path, task: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for word in
        task.split(|c: char| c.is_whitespace() || matches!(c, '`' | '"' | '\'' | '(' | ')' | ','))
    {
        let word = word.trim_end_matches(['.', ':', ';']);
        if !word.contains('/') || word.contains("..") || word.starts_with('/') || word.len() > 200 {
            continue;
        }
        let rel = clean_order_file(repo_root, word);
        if rel.is_empty() || found.contains(&rel) || !repo_root.join(&rel).is_file() {
            continue;
        }
        found.push(rel);
        if found.len() == 4 {
            break;
        }
    }
    found
}

fn clean_order_file(repo_root: &std::path::Path, raw: &str) -> String {
    use std::path::{Component, Path, PathBuf};
    let trimmed = raw
        .trim()
        .trim_matches(|c| matches!(c, '`' | '"' | '\''))
        .trim();
    let path = Path::new(trimmed);
    let mut clean = PathBuf::new();
    for part in path.strip_prefix(repo_root).unwrap_or(path).components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                if !clean.pop() {
                    clean.push("..");
                }
            }
            other => clean.push(other),
        }
    }
    clean.to_string_lossy().into_owned()
}

/// Gives every path of an order the one spelling [`clean_order_file`] produces. A file
/// named only by an edit joins `files`, so the same-file guard and the worker's
/// snapshot cover it too.
fn clean_order_paths(repo_root: &std::path::Path, order: &mut WorkOrder) {
    let mut files: Vec<String> = Vec::new();
    for raw in &order.files {
        let clean = clean_order_file(repo_root, raw);
        if !clean.is_empty() && !files.contains(&clean) {
            files.push(clean);
        }
    }
    for edit in &mut order.edits {
        edit.file = clean_order_file(repo_root, &edit.file);
        if !edit.file.is_empty() && !files.contains(&edit.file) {
            files.push(edit.file.clone());
        }
    }
    order.edits.retain(|edit| !edit.file.is_empty());
    order.files = files;
}

/// The planning prompt. With `direct_edits` the orchestrator returns its changes as
/// data devcode applies itself, so the edit text is written once instead of once in
/// `instructions` and again by a worker. Without it the wording is exactly what it
/// was before direct edits existed: planning is sensitive to prompt changes.
fn swarm_plan_prompt(
    task: &str,
    evidence_label: &str,
    scout_brief: &str,
    situation: &str,
    parallel: usize,
    max_orders: usize,
    direct_edits: bool,
) -> String {
    let rules = if direct_edits {
        format!(
            "devcode applies each order's `edits` itself, exactly as written, before any worker runs. An order whose edits are complete needs no worker. A worker (a small model that starts with an empty context and sees only its own work order) runs only for an order without edits, or one whose edits did not apply. Up to {parallel} run at the same time when their `files` do not overlap. Rules:\n\
- 1 to {max_orders} work orders; one order is one file or one tightly coupled change. Use a single order when the task is small. Two orders must not edit the same file.\n\
- Give every change as an entry of `edits` whenever the current text is in the evidence above. `file` is the repo-relative path. `old` is verbatim text of the file as it is now, indentation included, that occurs exactly once in that file; keep it as small as stays unique. `new` replaces it. An empty `old` appends `new` to the end of the file, or creates the file when it does not exist. Several edits to one file apply in order, each against the result of the one before. If one edit of an order does not apply, none of that order's edits are written.\n\
- When an order has `edits`, its `instructions` are one or two sentences of intent plus the names it relies on. They are read only if an edit fails to apply, so do NOT repeat the edit text there: every changed line is written once, in `edits`.\n\
- Applied edits FINISH an order: nothing else in it gets done. If part of an order cannot be an exact edit (for example it adds to code that is not quoted above), put that part in `remaining` as copy-and-apply instructions; a worker then does only that part after the edits are applied. Leave `remaining` empty when the edits are the whole order. Check before answering that every requirement of the task is covered by some edit or some `remaining` or some worker order.\n\
- An order whose current text is not quoted in the evidence keeps `edits` empty and gets copy-and-apply `instructions` for a worker: the file path, the symbol, the read window, exact new signatures, names and imports, and what must not be touched. State every decision; the worker must not have to design anything. Workers cannot see each other's work, so repeat there the exact names, signatures and types the order relies on from the others.\n\
- `depends_on` (1-based order numbers) is only for orders a worker has to run, when that worker truly has to read what an earlier order wrote; it then waits for it. Orders with complete edits need none.\n\
- List every file an order changes in `files`. A worker is handed their current contents (the first {snapshot_lines} lines of each) and reads anything else itself.\n\
- `verify` is a cheap command that can pass as soon as that single order is done, or an empty string. It is skipped while other orders are in progress, so do not rely on it.\n\
- `final_verify` is the one command that proves the whole task (the full test command).\n\n\
Respond ONLY with a JSON object:\n\
{{\"summary\": \"one sentence\", \"work_orders\": [{{\"title\": \"...\", \"files\": [\"path\"], \"depends_on\": [], \"instructions\": \"...\", \"edits\": [{{\"file\": \"path\", \"old\": \"...\", \"new\": \"...\"}}], \"remaining\": \"\", \"verify\": \"...\"}}], \"final_verify\": \"...\"}}",
            snapshot_lines = SNAPSHOT_FILE_LINES,
        )
    } else {
        format!(
            "The workers are small models that need exact direction. Each one starts with an empty context and sees only its own work order. Up to {parallel} run at the same time when their `files` do not overlap. Rules:\n\
- 1 to {max_orders} work orders; one worker edits one file or one tightly coupled change. Use a single order when the task is small. Two orders must not edit the same file.\n\
- Workers cannot see each other's work, so repeat in every order the exact names, signatures and types it relies on from the others. Set `depends_on` (1-based order numbers) only when a worker truly has to read what an earlier one wrote; it then waits for it.\n\
- `instructions` must be copy-and-apply: the file path, the symbol, the read window, verbatim old text and new text where the Scout quoted it, exact new signatures, names and imports, and what must not be touched. State every decision; the worker must not have to design anything.\n\
- Each worker is handed the current contents of the files in its `files` (the first {snapshot_lines} lines of each), so list every file it edits there. It reads anything else itself.\n\
- `verify` is a cheap command that can pass as soon as that single order is done, or an empty string. It is skipped while other workers are running, so do not rely on it.\n\
- Keep `instructions` short enough to write quickly: quote only the lines that change, not whole files.\n\
- `final_verify` is the one command that proves the whole task (the full test command).\n\n\
Respond ONLY with a JSON object:\n\
{{\"summary\": \"one sentence\", \"work_orders\": [{{\"title\": \"...\", \"files\": [\"path\"], \"depends_on\": [], \"instructions\": \"...\", \"verify\": \"...\"}}], \"final_verify\": \"...\"}}",
            snapshot_lines = SNAPSHOT_FILE_LINES,
        )
    };
    format!(
        "You are the orchestrator of a swarm of small coding models. Task: {task}\n\n\
{evidence_label}:\n{scout_brief}\n\n\
{situation}\n\n\
{rules}"
    )
}

/// Comparison key for the same-file guard: the default macOS and Windows volumes
/// treat `Src/A.rs` and `src/a.rs` as one file.
fn order_file_key(file: &str) -> String {
    let file = file.trim().trim_start_matches("./");
    if cfg!(any(target_os = "macos", target_os = "windows")) {
        file.to_lowercase()
    } else {
        file.to_string()
    }
}

/// Ollama answers 404 for a model tag that was never pulled; retrying cannot help.
fn model_not_installed_hint(err: &anyhow::Error, model: &str) -> Option<String> {
    let text = format!("{err:#}").to_ascii_lowercase();
    (text.contains("returned 404") && text.contains("not found")).then(|| {
        format!(
            "model `{model}` is not installed on the Ollama server - run `devcode setup` to pick an installed model, or `ollama pull {model}`"
        )
    })
}

/// Thinking floor for a Builder step: an empty reply or edits that keep failing retry
/// with more output budget. Not while a guard retry is pending - that retry exists to
/// think less, and the floor would put it back at the level that tripped the guard.
const fn builder_think_floor(
    empty_response_retries: usize,
    consecutive_failed_edits: usize,
    guard_retry_pending: bool,
) -> Option<ThinkLevel> {
    if guard_retry_pending {
        None
    } else if empty_response_retries >= 2 || consecutive_failed_edits >= 3 {
        Some(ThinkLevel::High)
    } else if empty_response_retries == 1 {
        Some(ThinkLevel::Medium)
    } else {
        None
    }
}

const fn think_one_above(level: ThinkLevel) -> ThinkLevel {
    match level {
        ThinkLevel::None | ThinkLevel::Minimal => ThinkLevel::Low,
        ThinkLevel::Low => ThinkLevel::Medium,
        ThinkLevel::Medium => ThinkLevel::High,
        other => other,
    }
}

/// True when the task is to find out what is wrong, not to apply a known change.
/// Planning such a task needs the failure read first: from the command the task names
/// when devcode can run it, else by the Scout.
fn needs_investigation(task: &str) -> bool {
    let lower = task.to_ascii_lowercase();
    [
        "failing",
        "fails",
        "bug",
        "broken",
        "crash",
        "panic",
        "regression",
        "investigate",
        "debug",
        "diagnose",
        "why ",
        "find the",
        "find out",
        "not working",
        "doesn't work",
        "does not work",
    ]
    .iter()
    .any(|cue| lower.contains(cue))
}

/// The next set of work orders to run together: not yet run, dependencies done,
/// touching files no other order in the set touches, at most `parallel` of them.
/// An order that names no files runs alone, and a dependency that can never be
/// met (a cycle, a bad number) does not block the swarm.
fn next_swarm_wave(
    orders: &[WorkOrder],
    statuses: &[Option<String>],
    parallel: usize,
) -> Option<Vec<usize>> {
    let pending: Vec<usize> = (0..orders.len())
        .filter(|i| statuses[*i].is_none())
        .collect();
    let first = *pending.first()?;
    let ready: Vec<usize> = pending
        .iter()
        .copied()
        .filter(|&i| {
            orders[i].depends_on.iter().all(|dep| {
                dep.checked_sub(1)
                    .and_then(|d| statuses.get(d))
                    .is_none_or(|s| s.is_some())
            })
        })
        .collect();
    let Some(&lead) = ready.first() else {
        return Some(vec![first]);
    };
    let mut wave = vec![lead];
    if orders[lead].files.is_empty() {
        return Some(wave);
    }
    let keys = |i: usize| orders[i].files.iter().map(|f| order_file_key(f));
    let mut taken: HashSet<String> = keys(lead).collect();
    for &i in &ready[1..] {
        if wave.len() >= parallel.max(1) {
            break;
        }
        if orders[i].files.is_empty() || keys(i).any(|f| taken.contains(&f)) {
            continue;
        }
        taken.extend(keys(i));
        wave.push(i);
    }
    Some(wave)
}

const SNAPSHOT_FILE_LINES: usize = 400;
const SNAPSHOT_FILE_CHARS: usize = 16_000;
const SNAPSHOT_TOTAL_CHARS: usize = 40_000;
/// Larger files are never loaded just to show their head.
const SNAPSHOT_MAX_FILE_BYTES: u64 = 1024 * 1024;
/// Same cap `read_file` puts on one line.
const SNAPSHOT_LINE_CHARS: usize = 1_000;

#[derive(Debug, Default)]
struct OrderSnapshot {
    /// The block appended to the worker's first message.
    text: String,
    /// Files whose contents (all, or a head) are in `text`.
    shown: Vec<String>,
}

/// The current contents of a work order's files, numbered the way `read_file`
/// numbers them, so a worker can edit without a read round trip. Bounded per file
/// and in total; whatever is cut or left out is named so the worker reads it.
/// `None` when the order names no usable file.
fn snapshot_order_files(repo_root: &std::path::Path, files: &[String]) -> Option<OrderSnapshot> {
    use std::path::{Component, Path};
    let mut snapshot = OrderSnapshot::default();
    let mut blocks = String::new();
    let (mut cut, mut left_out, mut missing) = (Vec::new(), Vec::new(), Vec::new());
    for file in files {
        let rel = Path::new(file);
        // The worker's tools refuse anything outside the repo; so does this.
        if rel.is_absolute() || rel.components().any(|c| matches!(c, Component::ParentDir)) {
            continue;
        }
        let path = repo_root.join(rel);
        let Ok(meta) = std::fs::metadata(&path) else {
            missing.push(file.as_str());
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let text = if meta.len() > SNAPSHOT_MAX_FILE_BYTES {
            None
        } else {
            std::fs::read_to_string(&path).ok()
        };
        let Some(text) = text else {
            left_out.push(file.as_str());
            continue;
        };
        let total = text.lines().count();
        let mut body = String::new();
        let mut end = 0usize;
        for (n, line) in text.lines().take(SNAPSHOT_FILE_LINES).enumerate() {
            let formatted = if line.chars().nth(SNAPSHOT_LINE_CHARS).is_some() {
                let head: String = line.chars().take(SNAPSHOT_LINE_CHARS).collect();
                format!(
                    "{:>4} | {head}...[line truncated: {} chars total]\n",
                    n + 1,
                    line.chars().count()
                )
            } else {
                format!("{:>4} | {line}\n", n + 1)
            };
            if body.len() + formatted.len() > SNAPSHOT_FILE_CHARS {
                break;
            }
            body.push_str(&formatted);
            end = n + 1;
        }
        if total > 0 && end == 0 {
            left_out.push(file.as_str());
            continue;
        }
        let block = if total == 0 {
            format!("\nFile: {file} (empty file)\n")
        } else {
            format!("\nFile: {file} (lines 1-{end} of {total})\n{body}")
        };
        if blocks.len() + block.len() > SNAPSHOT_TOTAL_CHARS {
            left_out.push(file.as_str());
            continue;
        }
        blocks.push_str(&block);
        if end < total {
            cut.push(format!("{file} (from line {})", end + 1));
        }
        snapshot.shown.push(file.clone());
    }
    if !snapshot.shown.is_empty() {
        snapshot.text.push_str(
            "Current contents of this order's files, read at the start of this order (line numbers as `read_file` prints them). They are up to date: edit them directly, do not `read_file` them first.\n",
        );
        snapshot.text.push_str(&blocks);
    }
    if !cut.is_empty() {
        snapshot.text.push_str(&format!(
            "\nCut short above - `read_file` the rest with `start_line` before editing there: {}\n",
            cut.join(", ")
        ));
    }
    if !left_out.is_empty() {
        snapshot.text.push_str(&format!(
            "\nNot shown (size limit or not text) - `read_file` before editing: {}\n",
            left_out.join(", ")
        ));
    }
    if !missing.is_empty() {
        snapshot.text.push_str(&format!(
            "\nNot on disk yet - create with `write_file`, there is nothing to read: {}\n",
            missing.join(", ")
        ));
    }
    (!snapshot.text.is_empty()).then_some(snapshot)
}

/// The report line saying what the models did, per role that produced output.
/// Worker figures are sums over every worker call, so their tokens per second is
/// the rate of one request, not the combined rate of workers running together.
fn swarm_models_line(
    orchestrator: &TokenUsage,
    workers: &TokenUsage,
    worker_calls: usize,
    scout: &TokenUsage,
) -> Option<String> {
    let mut roles: Vec<String> = Vec::new();
    for (role, usage) in [
        ("orchestrator".to_string(), orchestrator),
        (
            format!(
                "workers ({worker_calls} call{})",
                if worker_calls == 1 { "" } else { "s" }
            ),
            workers,
        ),
        ("scout".to_string(), scout),
    ] {
        let summary = usage.timing_summary();
        if !summary.is_empty() {
            roles.push(format!("{role} {summary}"));
        }
    }
    (!roles.is_empty()).then(|| format!("Models: {}", roles.join(" · ")))
}

#[derive(Debug, Clone, Deserialize, Default)]
struct WorkOrder {
    #[serde(default)]
    title: String,
    #[serde(default)]
    files: Vec<String>,
    /// 1-based numbers of orders that must finish first.
    #[serde(default)]
    depends_on: Vec<usize>,
    #[serde(default)]
    instructions: String,
    #[serde(default)]
    verify: String,
    /// The order's changes as data devcode can apply without a model call.
    #[serde(default, deserialize_with = "lenient_edits")]
    edits: Vec<PlannedEdit>,
    /// Work of this order that `edits` does not cover. Not empty means a worker still
    /// runs after the edits are applied; without it, applied edits finish the order.
    #[serde(default, alias = "rest", deserialize_with = "lenient_text")]
    remaining: String,
}

/// A string field a model may fill with null or something else: that reads as empty.
fn lenient_text<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    Ok(match serde_json::Value::deserialize(d)? {
        serde_json::Value::String(text) => text,
        _ => String::new(),
    })
}

/// One exact replacement the orchestrator planned. `old` must occur exactly once in
/// `file`; an empty `old` appends `new` to the file, or creates it.
#[derive(Debug, Clone, Deserialize, Default, PartialEq, Eq)]
struct PlannedEdit {
    #[serde(alias = "path")]
    file: String,
    #[serde(default, alias = "old_text", alias = "target")]
    old: String,
    #[serde(default, alias = "new_text", alias = "replacement")]
    new: String,
}

/// `edits` of any other shape (null, a string, an entry without a file) reads as no
/// edits at all, never as some of them: the order then goes to a worker whole, where
/// a partly read list would be applied as if it were the complete change.
fn lenient_edits<'de, D>(deserializer: D) -> std::result::Result<Vec<PlannedEdit>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(serde_json::from_value(value).unwrap_or_default())
}

impl WorkOrder {
    /// The full request a worker sees: its own order plus just enough of the
    /// surrounding swarm to know what is not its job.
    /// `files_now` is the text of [`snapshot_order_files`] for this order.
    fn render(
        &self,
        idx: usize,
        titles: &[String],
        task: &str,
        alone: bool,
        files_now: Option<&str>,
    ) -> String {
        let mut out = format!(
            "Work order {} of {}: {}\n",
            idx + 1,
            titles.len(),
            self.title
        );
        if !self.files.is_empty() {
            out.push_str(&format!("Files: {}\n", self.files.join(", ")));
        }
        out.push_str(&format!("\n{}\n", self.instructions.trim()));
        // With planned edits the instructions are only a line of intent, so a worker
        // that runs for this order needs the edit text itself.
        if !self.edits.is_empty() {
            out.push_str("\nPlanned edits for this order, not applied yet. Make them with `edit_file`; where an old text does not match the file, find the real text first:\n");
            for (n, edit) in self.edits.iter().enumerate() {
                if edit.old.is_empty() {
                    out.push_str(&format!(
                        "{}. `{}` - append to the end of the file (create it if missing)\nNew text:\n{}\n",
                        n + 1,
                        edit.file,
                        edit.new.trim_end()
                    ));
                } else {
                    out.push_str(&format!(
                        "{}. `{}` - replace\nOld text:\n{}\nNew text:\n{}\n",
                        n + 1,
                        edit.file,
                        edit.old.trim_end(),
                        edit.new.trim_end()
                    ));
                }
            }
        }
        if let Some(files_now) = files_now {
            out.push_str(&format!("\n{}\n", files_now.trim_end()));
        }
        out.push_str("\nHow to work:\n- Send every edit you already know in ONE response, as several tool calls. They run in order. Do not send one edit per response.\n");
        if !alone || self.verify.trim().is_empty() {
            out.push_str("- Do not run the build or tests: other workers are changing other files, and the orchestrator verifies everything at the end. Check your work by re-reading the changed lines once with `read_file`; that call can follow the edits in the same response.\n");
        } else {
            out.push_str(&format!(
                "- Check your work with: `{}` (it can follow the edits in the same response). If it fails, fix the cause and run it again.\n",
                self.verify.trim()
            ));
        }
        out.push_str("- Finish with a final message of at most two short lines and nothing else: line 1 what you changed, line 2 the check you ran and its result.\n");
        let others: Vec<String> = titles
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != idx)
            .map(|(i, t)| format!("{}. {t}", i + 1))
            .collect();
        if !others.is_empty() {
            out.push_str(&format!(
                "\nDo only this work order and edit only its files. Other workers own the rest; do not do their part:\n{}\n",
                others.join("\n")
            ));
        }
        out.push_str(&format!("\nOverall goal (context only): {task}"));
        out
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
struct SwarmPlan {
    #[serde(default)]
    summary: String,
    #[serde(default)]
    work_orders: Vec<WorkOrder>,
    #[serde(default)]
    final_verify: Option<String>,
    /// Set when the orchestrator produced no usable plan and this is the fallback.
    #[serde(skip)]
    note: Option<String>,
}

fn parse_swarm_plan(raw: &str, max_orders: usize) -> std::result::Result<SwarmPlan, String> {
    let json = extract_json_object(raw).ok_or("no JSON object in the reply")?;
    let mut plan: SwarmPlan =
        serde_json::from_str(json).map_err(|e| format!("invalid JSON: {e}"))?;
    // An order may carry its whole change in `edits` and leave `instructions` empty.
    plan.work_orders
        .retain(|o| !o.instructions.trim().is_empty() || !o.edits.is_empty());
    if plan.work_orders.is_empty() {
        return Err("no work order has instructions".to_string());
    }
    if plan.work_orders.len() > max_orders {
        return Err(format!(
            "{} work orders, the limit is {max_orders}",
            plan.work_orders.len()
        ));
    }
    for (i, order) in plan.work_orders.iter_mut().enumerate() {
        if order.title.trim().is_empty() {
            order.title = format!("work order {}", i + 1);
        }
    }
    Ok(plan)
}

const GUARD_RETRY_CORRECTION: &str = "[System correction: your previous step was cut off by the thinking/timeout guard. Do not reason at length. Emit the next tool call now (or the final answer if the work is done).]";
const EMPTY_RESPONSE_CORRECTION: &str = "[System correction: your last step produced no tool call and no answer (it may have hit the output limit). Do not reason at length. If work remains, emit the next tool call now - for a large new file, `write_file` a short skeleton first and add the rest with `edit_file`. If the task is complete, reply with the final summary.]";
const DEGRADED_SCOUT_PREFIX: &str = "Scout could not finish";

/// Step limit for the Scout call swarm mode makes, against 16 for a user's own
/// question. The brief only has to name edit targets (devcode attaches their text)
/// and each step re-reads the whole growing transcript, so the measured 10-17 step
/// hunts spent most of their time past the point where the targets were known.
/// Eight leaves two batched reads, two searches and a few follow-up reads.
const SWARM_SCOUT_MAX_STEPS: usize = 8;
/// Command output handed to the Scout is cut to this, keeping both ends.
const SCOUT_SEED_MAX_CHARS: usize = 8_000;
const BRIEF_WINDOWS_HEADING: &str = "## Current text of the edit targets (read from disk by devcode after the Scout finished; `line | text` as read_file prints it)";

/// The shape of the swarm brief; repeated when the Scout is made to answer.
const SWARM_BRIEF_SHAPE: &str = "Reply in exactly this shape instead of the usual Scout sections, at most about 25 lines:\n\
Root cause: <the root cause, or the facts the task needs, in 1-4 lines>\n\
Edit targets:\n\
- <repo-relative path>:<first line>-<last line> - <symbol> - <one line on what is wrong or must change>\n\
Verify: <the build/test command that proves the task is done>\n\
Unknown: <one line, only if something the task needs was not found; otherwise leave this line out>\n\
Do not quote file contents: devcode attaches the current text of every `path:line-line` window you list, so exact line numbers matter and prose about the code does not.";

/// How one Scout call departs from the standalone Scout a user's question gets.
#[derive(Default)]
struct ScoutCall<'a> {
    /// Evidence the caller already holds, placed before the question.
    seed: Option<&'a str>,
    /// Step limit below `scout_max_steps`; never raises it.
    max_steps: Option<usize>,
    /// Answer format restated when the Scout must answer without tools.
    synthesis_request: Option<&'a str>,
}

/// The question swarm mode puts to the Scout. `seeded` says the first message
/// carries an `<already_run>` block with the failing command and its output.
fn swarm_brief_request(task: &str, seeded: bool) -> String {
    let already_run = if seeded {
        "The command in <already_run> above was run in this repository a moment ago and that is its output. Do not run it again before reading: start from the files, lines and test names it reports.\n\n"
    } else {
        ""
    };
    format!(
        "Find what the orchestrator needs to split this task into work orders: {task}\n\n\
{already_run}{SWARM_BRIEF_SHAPE}\n\
- Keep each window tight: the lines that must change plus the enclosing signature. Read windows, not whole files.\n\
- List a caller or a test only if it must change too.\n\
- Stop exploring as soon as you can name the targets. Do not propose a design."
    )
}

/// A `path:line-line` reference found in a Scout brief.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BriefTarget {
    path: String,
    start: usize,
    end: usize,
}

/// Finds the line windows a brief names: `path:10-40`, `path:10`, `path:10:5`,
/// `path lines 10-40` and `path (line 12)`, through backticks, bullets and bold.
/// Paths are returned as written; [`brief_target_windows`] checks them.
fn parse_brief_targets(brief: &str) -> Vec<BriefTarget> {
    let mut targets: Vec<BriefTarget> = Vec::new();
    for line in brief.lines() {
        let cleaned = line.replace(['`', '*'], " ");
        let tokens: Vec<&str> = cleaned
            .split_whitespace()
            .map(|t| {
                t.trim_matches(|c| {
                    matches!(
                        c,
                        '(' | ')' | '[' | ']' | '<' | '>' | '"' | '\'' | ',' | ';'
                    )
                })
            })
            .filter(|t| !t.is_empty())
            .collect();
        for (i, raw) in tokens.iter().enumerate() {
            let token = raw.trim_end_matches(['.', ':']);
            let found = match token.split_once(':') {
                Some((path, rest)) if is_path_like(path) => rest
                    .split(':')
                    .next()
                    .and_then(parse_line_range)
                    .or_else(|| worded_line_range(rest, &tokens[i + 1..]))
                    .map(|range| (path, range)),
                Some(_) => None,
                None if is_path_like(token) => tokens
                    .get(i + 1)
                    .and_then(|word| worded_line_range(word, &tokens[i + 2..]))
                    .map(|range| (token, range)),
                None => None,
            };
            if let Some((path, (start, end))) = found {
                let target = BriefTarget {
                    path: path.to_string(),
                    start,
                    end,
                };
                if !targets.contains(&target) {
                    targets.push(target);
                }
            }
        }
    }
    targets
}

/// A token that can name a file: has a directory or an extension, and is not a URL
/// or a number such as `1.5`.
fn is_path_like(token: &str) -> bool {
    !token.is_empty()
        && !token.contains("//")
        && (token.contains('/') || token.contains('.'))
        && token.chars().any(char::is_alphabetic)
        && token
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | '+' | '@'))
}

/// `10-40`, `10`, `L10-L40`, `10..40` or `10–40` as an inclusive 1-indexed range.
fn parse_line_range(text: &str) -> Option<(usize, usize)> {
    let number = |part: &str| {
        part.trim()
            .trim_start_matches(['L', 'l'])
            .parse::<usize>()
            .ok()
            .filter(|n| *n > 0)
    };
    let text = text.trim().trim_end_matches(['.', ':']);
    let (first, last) = match text
        .split_once("..")
        .or_else(|| text.split_once(['-', '\u{2013}', '\u{2014}']))
    {
        Some((first, last)) => (number(first)?, number(last)?),
        None => {
            let only = number(text)?;
            (only, only)
        }
    };
    Some((first.min(last), first.max(last)))
}

/// The range after a `line`/`lines` word: `lines 10-40`, `line 12`, `lines 10 to 40`.
fn worded_line_range(word: &str, after: &[&str]) -> Option<(usize, usize)> {
    if !matches!(word.to_ascii_lowercase().as_str(), "line" | "lines") {
        return None;
    }
    let (start, end) = parse_line_range(after.first()?)?;
    let joined = matches!(
        after.get(1).copied(),
        Some("-" | "to" | "through" | "\u{2013}" | "\u{2014}")
    );
    match after.get(2).and_then(|last| parse_line_range(last)) {
        Some((_, last)) if joined && start == end => Some((start.min(last), start.max(last))),
        _ => Some((start, end)),
    }
}

/// The current text of the windows a brief names, each widened a few lines and
/// numbered like `read_file` output. Paths that leave the repo or do not exist are
/// dropped; `None` when no window survives.
fn brief_target_windows(repo_root: &std::path::Path, brief: &str) -> Option<String> {
    const PAD_LINES: usize = 8;
    const MAX_WINDOW_LINES: usize = 120;
    const MAX_TOTAL_LINES: usize = 320;
    const MAX_TOTAL_CHARS: usize = 24_000;
    const MAX_LINE_CHARS: usize = 400;

    let canonical_root = repo_root.canonicalize().ok()?;
    // Per file, in the order the brief first names it: the widened windows.
    let mut files: Vec<(String, Vec<(usize, usize)>)> = Vec::new();
    for target in parse_brief_targets(brief) {
        let rel = clean_order_file(repo_root, &target.path);
        let window = (
            target.start.saturating_sub(PAD_LINES).max(1),
            target.end.saturating_add(PAD_LINES),
        );
        match files
            .iter_mut()
            .find(|(path, _)| order_file_key(path) == order_file_key(&rel))
        {
            Some((_, windows)) => windows.push(window),
            None => files.push((rel, vec![window])),
        }
    }

    let mut out = String::new();
    let mut lines_left = MAX_TOTAL_LINES;
    let mut skipped: Vec<String> = Vec::new();
    for (rel, mut windows) in files {
        let inside = canonical_root
            .join(&rel)
            .canonicalize()
            .ok()
            .filter(|path| path.starts_with(&canonical_root) && path.is_file());
        let Some(text) = inside.and_then(|path| std::fs::read_to_string(path).ok()) else {
            continue;
        };
        let lines: Vec<&str> = text.lines().collect();
        windows.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (start, end) in windows {
            let end = end.min(lines.len());
            if start > end {
                continue;
            }
            match merged.last_mut() {
                Some(last) if start <= last.1 + 1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        for (start, end) in merged {
            if lines_left == 0 || out.len() >= MAX_TOTAL_CHARS {
                skipped.push(format!("{rel}:{start}-{end}"));
                continue;
            }
            let shown_end = end.min(start + MAX_WINDOW_LINES.min(lines_left) - 1);
            out.push_str(&format!(
                "\n=== {rel} lines {start}-{shown_end} (of {}) ===\n",
                lines.len()
            ));
            for (idx, line) in lines[start - 1..shown_end].iter().enumerate() {
                if line.chars().nth(MAX_LINE_CHARS).is_some() {
                    let shown: String = line.chars().take(MAX_LINE_CHARS).collect();
                    out.push_str(&format!(
                        "{:>4} | {shown}...[line truncated]\n",
                        start + idx
                    ));
                } else {
                    out.push_str(&format!("{:>4} | {line}\n", start + idx));
                }
            }
            lines_left -= shown_end + 1 - start;
            if shown_end < end {
                out.push_str(&format!(
                    "... (lines {}-{end} not shown; tell the worker to read them)\n",
                    shown_end + 1
                ));
            }
        }
    }
    if out.is_empty() {
        return None;
    }
    if !skipped.is_empty() {
        out.push_str(&format!(
            "\nNot attached (size budget), tell the worker to read first: {}\n",
            skipped.join(", ")
        ));
    }
    let (out, _) = scrub_secrets(&out);
    Some(format!("{BRIEF_WINDOWS_HEADING}\n{out}"))
}

/// Caps of an evidence pack inlined for the orchestrator: lines shown per file, and
/// the size of the whole pack.
const SWARM_PACK_MAX_FILE_LINES: usize = 400;
const SWARM_PACK_MAX_CHARS: usize = 48_000;
/// A file the task names by path is shown up to this many lines.
const SWARM_PACK_NAMED_FILE_LINES: usize = 1_000;
/// When the task names files, how far other matched files may fill the pack.
const SWARM_PACK_NAMED_REST_CHARS: usize = 24_000;
/// Limits of the pack built from a failing command's output.
/// How a pack built from a failing command's output begins.
const DIRECT_PACK_OPENING: &str = "Gathered by devcode, not by a model";
const EVIDENCE_EXCERPT_CHARS: usize = 6_000;
const EVIDENCE_MAX_LOCATIONS: usize = 6;
const EVIDENCE_WINDOW_PAD: usize = 12;
const EVIDENCE_MAX_TESTS: usize = 4;
const EVIDENCE_MAX_CALLEES: usize = 6;
/// Past this size nothing optional (whole files, matched files) is added: an orchestrator
/// whose runner has no prompt cache reads every token of the pack before it writes.
const EVIDENCE_LEAN_CHARS: usize = 14_000;
/// A file this short is shown whole instead of as windows.
const EVIDENCE_WHOLE_FILE_LINES: usize = 150;
const EVIDENCE_MAX_BODY_LINES: usize = 80;
const EVIDENCE_MAX_MATCHED_FILES: usize = 4;

/// One file of a failure evidence pack: its text and the line windows worth showing.
struct EvidenceFile {
    path: String,
    text: String,
    /// 1-based inclusive ranges, unsorted and possibly overlapping.
    windows: Vec<(usize, usize)>,
    /// Why the file is here, for the pack's "Where to look" list.
    marks: Vec<String>,
}

/// The path of a `- path (...)` line of `RepoCache::match_relevant_targets`.
fn target_line_path(line: &str) -> Option<&str> {
    line.trim_start()
        .strip_prefix("- ")
        .and_then(|rest| rest.split_whitespace().next())
}

/// A text file inside the repo (symlinks that leave it are refused), up to 2 MB.
fn read_repo_text(repo_root: &std::path::Path, rel: &str) -> Option<String> {
    const MAX_BYTES: u64 = 2_000_000;
    let root = repo_root.canonicalize().ok()?;
    let path = root.join(rel).canonicalize().ok()?;
    let meta = path.metadata().ok()?;
    if !path.starts_with(&root) || !meta.is_file() || meta.len() > MAX_BYTES {
        return None;
    }
    std::fs::read_to_string(path).ok()
}

/// Current text of a file a planned edit names, `None` when the file does not exist
/// yet. Refuses anything [`read_repo_text`] would: a path or link that leaves the repo,
/// a directory, text that is not UTF-8, a file over its size limit.
fn direct_edit_source(
    repo_root: &std::path::Path,
    rel: &str,
) -> std::result::Result<Option<String>, String> {
    use std::path::{Component, Path};
    const OUTSIDE: &str = "the path is outside the repo.";
    let path = Path::new(rel);
    if path
        .components()
        .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(OUTSIDE.to_string());
    }
    if let Some(text) = read_repo_text(repo_root, rel) {
        return Ok(Some(text));
    }
    let full = repo_root.join(path);
    if full.symlink_metadata().is_ok() {
        return Err(
            "devcode cannot read it as a text file inside the repo (a directory, a link, not UTF-8, or over 2 MB)."
                .to_string(),
        );
    }
    // A new file: the nearest folder that exists decides where the write would land.
    let root = repo_root.canonicalize().map_err(|e| e.to_string())?;
    let inside = full
        .ancestors()
        .skip(1)
        .find_map(|dir| dir.canonicalize().ok())
        .is_some_and(|dir| dir.starts_with(&root));
    if inside {
        Ok(None)
    } else {
        Err(OUTSIDE.to_string())
    }
}

/// Index of `rel` in `files`, reading it from disk the first time it is named.
fn evidence_file_index(
    repo_root: &std::path::Path,
    files: &mut Vec<EvidenceFile>,
    rel: &str,
) -> Option<usize> {
    let key = order_file_key(rel);
    if let Some(idx) = files
        .iter()
        .position(|file| order_file_key(&file.path) == key)
    {
        return Some(idx);
    }
    let text = read_repo_text(repo_root, rel)?;
    files.push(EvidenceFile {
        path: rel.to_string(),
        text,
        windows: Vec::new(),
        marks: Vec::new(),
    });
    Some(files.len() - 1)
}

fn has_source_extension(path: &str) -> bool {
    const EXTENSIONS: &[&str] = &[
        "rs", "py", "go", "js", "jsx", "ts", "tsx", "mjs", "cjs", "java", "kt", "swift", "rb",
        "php", "c", "h", "cc", "cpp", "hpp", "cs", "scala",
    ];
    path.rsplit_once('.')
        .is_some_and(|(_, ext)| EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The 1-based line where function `name` is defined (`fn`, `def`, `func`, `function`).
fn find_fn_definition(text: &str, name: &str) -> Option<usize> {
    text.lines()
        .position(|line| {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") || trimmed.starts_with('#') || trimmed.starts_with('*') {
                return false;
            }
            ["fn ", "def ", "func ", "function "].iter().any(|keyword| {
                line.match_indices(keyword).any(|(at, _)| {
                    !line[..at].chars().next_back().is_some_and(is_ident_char)
                        && line[at + keyword.len()..]
                            .strip_prefix(name)
                            .is_some_and(|rest| !rest.chars().next().is_some_and(is_ident_char))
                })
            })
        })
        .map(|idx| idx + 1)
}

/// The 1-based inclusive lines of the function defined at `def_line`: its attributes or
/// decorators, then the body by braces (by indentation for Python), at most `max_lines`
/// from the definition. Braces inside string literals are counted too, so the end is a
/// good guess, not a parse.
fn fn_body_range(lines: &[&str], def_line: usize, max_lines: usize) -> (usize, usize) {
    if lines.is_empty() {
        return (1, 1);
    }
    let def = def_line.clamp(1, lines.len()) - 1;
    let mut start = def;
    while start > 0 {
        let above = lines[start - 1].trim_start();
        if above.starts_with("#[") || above.starts_with('@') || above.starts_with("///") {
            start -= 1;
        } else {
            break;
        }
    }
    let indent = |line: &str| line.len() - line.trim_start().len();
    let limit = def.saturating_add(max_lines.max(1)).min(lines.len());
    let head = lines[def].trim_start();
    let mut end = def;
    if head.starts_with("def ") || head.starts_with("async def ") {
        let base = indent(lines[def]);
        for (idx, line) in lines.iter().enumerate().take(limit).skip(def + 1) {
            if line.trim().is_empty() {
                continue;
            }
            if indent(line) <= base {
                break;
            }
            end = idx;
        }
    } else {
        let mut depth = 0i32;
        let mut opened = false;
        for (idx, line) in lines.iter().enumerate().take(limit).skip(def) {
            end = idx;
            for c in line.chars() {
                match c {
                    '{' => {
                        depth += 1;
                        opened = true;
                    }
                    '}' => depth -= 1,
                    _ => {}
                }
            }
            // Closed, or a declaration without a body.
            if (opened && depth <= 0) || (!opened && line.trim_end().ends_with(';')) {
                break;
            }
        }
    }
    (start + 1, end + 1)
}

/// Names called in `lines` (`name(`, `path::name(`, `value.name(`), in order, without
/// macros, keywords and the standard helpers every test uses.
fn called_identifiers(lines: &[&str]) -> Vec<String> {
    const COMMON: &[&str] = &[
        "if",
        "for",
        "while",
        "match",
        "return",
        "fn",
        "def",
        "func",
        "function",
        "self",
        "super",
        "Some",
        "None",
        "Ok",
        "Err",
        "String",
        "Vec",
        "Box",
        "new",
        "default",
        "from",
        "into",
        "clone",
        "unwrap",
        "unwrap_or",
        "unwrap_err",
        "expect",
        "expect_err",
        "iter",
        "iter_mut",
        "map",
        "and_then",
        "collect",
        "to_string",
        "to_owned",
        "to_vec",
        "as_str",
        "as_ref",
        "len",
        "push",
        "join",
        "get",
        "insert",
        "format",
        "contains",
        "is_empty",
        "is_some",
        "is_none",
        "is_ok",
        "is_err",
        "assert",
        "assertEqual",
        "assertTrue",
        "assertFalse",
        "print",
        "str",
        "int",
        "list",
        "dict",
        "range",
        "describe",
        "test",
        "toBe",
        "toEqual",
        "require",
    ];
    let mut names: Vec<String> = Vec::new();
    for line in lines {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") || trimmed.starts_with('#') {
            continue;
        }
        let mut rest = *line;
        while let Some(open) = rest.find('(') {
            let before = &rest[..open];
            let start = before
                .char_indices()
                .rev()
                .take_while(|(_, c)| is_ident_char(*c))
                .last()
                .map_or(before.len(), |(at, _)| at);
            let name = &before[start..];
            if name.len() >= 3
                && !name.starts_with(|c: char| c.is_ascii_digit())
                && !COMMON.contains(&name)
                && !names.iter().any(|known| known == name)
            {
                names.push(name.to_string());
            }
            rest = &rest[open + 1..];
        }
    }
    names
}

/// Search terms for the repo cache: the failing tests, what they call, and the
/// code-shaped identifiers (`snake_case`, `camelCase`) of the task and the failure text.
fn evidence_query(
    task: &str,
    failure: &evidence::FailureEvidence,
    tests: &[String],
    callees: &[String],
) -> String {
    const MAX_TERMS: usize = 16;
    let mut terms: Vec<&str> = Vec::new();
    let prose = [task, failure.excerpt.as_str()];
    let from_prose = prose.iter().flat_map(|text| {
        text.split(|c: char| !is_ident_char(c)).filter(|word| {
            let camel = word
                .as_bytes()
                .windows(2)
                .any(|pair| pair[0].is_ascii_lowercase() && pair[1].is_ascii_uppercase());
            word.len() >= 5
                && (word.trim_matches('_').contains('_') || camel)
                && !matches!(*word, "exit_code" | "RUST_BACKTRACE")
        })
    });
    for term in tests
        .iter()
        .chain(callees)
        .map(String::as_str)
        .chain(from_prose)
    {
        if terms.len() == MAX_TERMS {
            break;
        }
        if !terms.contains(&term) {
            terms.push(term);
        }
    }
    terms.join(" ")
}

/// A whole file, numbered like `read_file` output.
fn whole_file_block(path: &str, text: &str) -> String {
    let total = text.lines().count();
    let (_, _, body) = evidence::excerpt_around(text, 1, 0, total);
    format!("\n=== {path} ({total} lines) ===\n{body}")
}

/// The given 1-based windows of a file, merged where they touch and numbered like
/// `read_file` output. `None` when there is nothing to show.
fn window_blocks(path: &str, text: &str, windows: &[(usize, usize)]) -> Option<String> {
    let total = text.lines().count();
    let mut sorted: Vec<(usize, usize)> = windows
        .iter()
        .map(|&(start, end)| (start.max(1), end.min(total)))
        .filter(|(start, end)| start <= end)
        .collect();
    sorted.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (start, end) in sorted {
        match merged.last_mut() {
            Some(last) if start <= last.1 + 1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    let mut out = String::new();
    for (start, end) in merged {
        let (first, last, body) = evidence::excerpt_around(text, start, 0, end - start);
        out.push_str(&format!(
            "\n=== {path} lines {first}-{last} (of {total}) ===\n{body}"
        ));
    }
    (!out.is_empty()).then_some(out)
}

/// `text` cut to about `max_chars`, dropping the middle.
fn clip_middle(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    let head: String = text.chars().take(max_chars / 3).collect();
    let tail: String = text
        .chars()
        .skip(total - (max_chars - max_chars / 3))
        .collect();
    format!("{head}\n... [{} chars cut] ...\n{tail}", total - max_chars)
}

/// Per-turn record of tool calls for duplicate detection. A call is a duplicate only
/// while nothing has been mutated (edit, write, state-changing shell command) since its
/// last successful run, so `cargo check` -> `edit_file` -> `cargo check` re-runs for real.
#[derive(Debug, Default)]
struct ToolRunLedger {
    /// Signature -> mutation epoch of its last successful run.
    runs: HashMap<String, usize>,
    epoch: usize,
}

impl ToolRunLedger {
    fn is_duplicate(&self, sig: &str) -> bool {
        self.runs.get(sig) == Some(&self.epoch)
    }

    fn record(&mut self, sig: String, is_error: bool, mutated: bool) {
        if is_error {
            // A failed or timed-out call may always be retried verbatim.
            self.runs.remove(&sig);
            return;
        }
        if mutated {
            self.epoch += 1;
        }
        self.runs.insert(sig, self.epoch);
    }

    /// After compaction earlier output is no longer in context.
    fn forget_all(&mut self) {
        self.runs.clear();
    }

    fn forget_reads(&mut self) {
        self.runs.retain(|sig, _| !sig.starts_with("read_file:"));
    }
}

/// What a Builder turn has done so far, for pause messages that do not depend on the model.
#[derive(Debug, Default)]
struct TurnProgress {
    modified_files: Vec<String>,
    /// Last verification command and whether it passed.
    last_verification: Option<(String, bool)>,
    tool_steps: usize,
    model_steps: usize,
}

impl TurnProgress {
    fn record_modified(&mut self, path: &str) {
        if !self.modified_files.iter().any(|p| p == path) {
            self.modified_files.push(path.to_string());
        }
    }
}

fn render_pause_message(reason: &str, progress: &TurnProgress) -> String {
    let modified = if progress.modified_files.is_empty() {
        "No files were modified.".to_string()
    } else {
        format!(
            "Modified: {}",
            progress
                .modified_files
                .iter()
                .map(|p| format!("`{p}`"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let verification = match &progress.last_verification {
        Some((cmd, true)) => format!("Last verification: `{cmd}` - passed"),
        Some((cmd, false)) => format!("Last verification: `{cmd}` - FAILED"),
        None => "No verification command was run.".to_string(),
    };
    format!(
        "Paused: {reason}.\n\nProgress this turn ({} tool calls over {} model steps):\n- {modified}\n- {verification}\n\nChanges made so far are on disk. Reply `continue` to resume from here. If the local model keeps stalling, try `/compact`, a lower `/think`, closing other Ollama sessions, or `/cloud`.",
        progress.tool_steps, progress.model_steps
    )
}

fn degraded_scout_answer(reason: &str, evidence: &[String], last_notes: &str) -> String {
    let mut out = format!(
        "{DEGRADED_SCOUT_PREFIX}: {reason}. No final answer was synthesized; this is what was gathered before the failure.\n\n## Evidence gathered\n"
    );
    for item in evidence {
        out.push_str(&format!("- {item}\n"));
    }
    if !last_notes.trim().is_empty() {
        out.push_str(&format!(
            "\n## Last notes from the model\n{}\n",
            tail_chars(last_notes.trim(), 2_000)
        ));
    }
    out.push_str("\nAsk again (optionally narrower) to continue from these files.");
    out
}

fn is_guard_error(msg: &str) -> bool {
    msg.contains("thinking guard") || msg.contains("step guard timeout")
}

fn short_error(err: &anyhow::Error) -> String {
    collapse_inline(&format!("{err:#}"), 200)
}

fn head_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    let tail: String = s.chars().skip(count - max_chars).collect();
    format!("[... {} earlier chars omitted]\n{tail}", count - max_chars)
}

const fn think_rank(level: ThinkLevel) -> u8 {
    match level {
        ThinkLevel::None => 0,
        ThinkLevel::Minimal => 1,
        ThinkLevel::Low => 2,
        ThinkLevel::Medium => 3,
        ThinkLevel::High => 4,
        ThinkLevel::XHigh => 5,
        ThinkLevel::Max => 6,
    }
}

fn bash_command(args: &serde_json::Value) -> Option<&str> {
    args.get("command").and_then(serde_json::Value::as_str)
}

/// Single read-only git/gh inspection commands: "productive" for the shell-loop
/// guard, but they change nothing, so repeating them is still a duplicate.
fn is_read_only_vcs_command(cmd: &str) -> bool {
    let lower = cmd.trim().to_ascii_lowercase();
    if lower.contains("&&") || lower.contains(';') || lower.contains('>') || lower.contains("<<") {
        return false;
    }
    [
        "git status",
        "git diff",
        "git log",
        "git show",
        "git rev-parse",
        "git ls-files",
        "git blame",
        "git branch --show-current",
        "gh pr view",
        "gh pr list",
        "gh pr checks",
        "gh pr status",
        "gh pr diff",
        "gh run view",
        "gh run list",
    ]
    .iter()
    .any(|p| lower.starts_with(p))
}

/// Edit-type verbs only: `run`, `build`, `save`, `continue` and similar route to the
/// Builder but do not by themselves ask for file edits.
fn is_edit_request(lower: &str) -> bool {
    let question_prefixes = [
        "how ",
        "what ",
        "what's ",
        "whats ",
        "why ",
        "where ",
        "which ",
        "who ",
        "when ",
        "did ",
        "does ",
        "is ",
        "are ",
        "was ",
        "were ",
        "explain",
        "describe",
        "summarize",
        "show me",
        "tell me",
    ];
    if question_prefixes.iter().any(|p| lower.starts_with(p)) {
        return false;
    }
    let edit_verbs = [
        "edit",
        "fix",
        "fixes",
        "fixing",
        "implement",
        "add",
        "create",
        "write",
        "update",
        "modify",
        "refactor",
        "change",
        "remove",
        "delete",
        "rename",
        "replace",
        "patch",
        "port",
        "migrate",
    ];
    lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .any(|w| edit_verbs.contains(&w))
        || ["wire up", "clean up", "make a change"]
            .iter()
            .any(|phrase| lower.contains(phrase))
}

/// Sticky swarm mode takes every edit request, including ones that open with a verb
/// too ambiguous for the Builder's edit pressure (`make X do Y`, `support ...`).
fn is_swarm_edit_request(lower: &str) -> bool {
    if is_edit_request(lower) {
        return true;
    }
    let mut words = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .skip_while(|w| matches!(*w, "please" | "kindly" | "now" | "then" | "also" | "let's"));
    let (first, second) = (words.next(), words.next());
    if first == Some("make") && matches!(second, Some("sure" | "certain")) {
        return false;
    }
    first.is_some_and(|verb| {
        matches!(
            verb,
            "make"
                | "support"
                | "extend"
                | "introduce"
                | "move"
                | "convert"
                | "extract"
                | "split"
                | "wire"
                | "hook"
                | "improve"
                | "simplify"
                | "inline"
                | "handle"
                | "allow"
                | "expose"
                | "enable"
                | "disable"
                | "switch"
                | "bump"
                | "drop"
                | "optimize"
                | "optimise"
                | "deduplicate"
                | "reorder"
        )
    })
}

fn is_bare_resume_reply(lower: &str) -> bool {
    let clean = lower.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    matches!(
        clean,
        "continue" | "resume" | "proceed" | "keep going" | "go on" | "go ahead" | "finish"
    )
}

/// Removes every `<tag ...>...</tag>` block from `text`. Returns `None` when there is none.
fn strip_tagged_block(text: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut removed = false;
    while let Some(start) = rest.find(&open) {
        let Some(end_rel) = rest[start..].find(&close) else {
            break;
        };
        out.push_str(rest[..start].trim_end());
        rest = &rest[start + end_rel + close.len()..];
        removed = true;
    }
    if !removed {
        return None;
    }
    out.push_str(rest);
    Some(out)
}

/// Hard context tier, used only near `num_ctx` where Ollama would otherwise silently
/// drop the oldest messages. Index-stable (messages map 1:1): elides bulky
/// `write_file`/`edit_file` arguments in old assistant tool calls and strips per-turn
/// scaffolding blocks from user messages of earlier turns. Returns the number of
/// messages changed.
fn trim_context_hard(history: &mut [Message], turn_start_idx: usize) -> usize {
    const KEEP_RECENT: usize = 8;
    const MAX_ARG_CHARS: usize = 400;
    let recent_from = history.len().saturating_sub(KEEP_RECENT);
    let mut changed = 0usize;
    for (idx, msg) in history.iter_mut().enumerate() {
        let mut touched = false;
        if msg.role == Role::User && idx < turn_start_idx {
            for tag in [
                "execution_spec",
                "cached_exploration",
                "relevant_cached_symbols",
                "active_skill",
                "sageox_consult_hits",
            ] {
                if let Some(stripped) = strip_tagged_block(&msg.content, tag) {
                    msg.content = stripped;
                    touched = true;
                }
            }
        }
        if msg.role == Role::Assistant && idx < recent_from {
            for tc in &mut msg.tool_calls {
                if !matches!(tc.name.as_str(), "edit_file" | "write_file") {
                    continue;
                }
                let Some(obj) = tc.arguments.as_object_mut() else {
                    continue;
                };
                for key in ["content", "replacement", "target"] {
                    let Some(len) = obj
                        .get(key)
                        .and_then(serde_json::Value::as_str)
                        .map(str::len)
                    else {
                        continue;
                    };
                    if len > MAX_ARG_CHARS {
                        obj.insert(
                            key.to_string(),
                            serde_json::Value::String(format!(
                                "[elided {len} bytes - already applied; read_file the path for current content]"
                            )),
                        );
                        touched = true;
                    }
                }
            }
        }
        if touched {
            changed += 1;
        }
    }
    changed
}

/// Normalises `history[start..]` after a turn ended without a final answer
/// (interrupt or error). Returns the closing note to append, or `None` when the
/// turn was dropped or was already complete.
fn settle_unfinished_messages(
    history: &mut Vec<Message>,
    start: usize,
    cause: &str,
) -> Option<Message> {
    if start >= history.len() {
        return None;
    }
    let completed_steps = history[start..]
        .iter()
        .filter(|m| m.role == Role::Tool)
        .count();
    if completed_steps == 0 {
        // Nothing ran: forget the request so it is not seen as pending next turn.
        history.truncate(start);
        return None;
    }
    if history
        .last()
        .is_some_and(|m| m.role == Role::Assistant && m.tool_calls.is_empty())
    {
        return None;
    }

    // Every assistant tool call needs a result or the next request is malformed.
    if let Some(call_idx) = history.iter().rposition(|m| !m.tool_calls.is_empty()) {
        if call_idx >= start {
            let answered = history[call_idx + 1..]
                .iter()
                .take_while(|m| m.role == Role::Tool)
                .count();
            let calls = history[call_idx].tool_calls.clone();
            if answered == 0 {
                history.truncate(call_idx);
            } else if answered < calls.len() {
                let insert_at = call_idx + 1 + answered;
                for (offset, tc) in calls[answered..].iter().enumerate() {
                    history.insert(
                        insert_at + offset,
                        Message::tool_result(
                            &tc.id,
                            &tc.name,
                            "[No result: the turn ended before this tool call finished.]",
                        ),
                    );
                }
            }
        }
    }

    let mut modified: Vec<String> = Vec::new();
    let mut idx = start;
    while idx < history.len() {
        let calls = &history[idx].tool_calls;
        for (offset, tc) in calls.iter().enumerate() {
            let succeeded = history
                .get(idx + 1 + offset)
                .is_some_and(|m| m.role == Role::Tool && !m.content.starts_with("ERROR"));
            if succeeded && matches!(tc.name.as_str(), "edit_file" | "write_file") {
                if let Some(path) = tc.arguments.get("path").and_then(|v| v.as_str()) {
                    if !modified.iter().any(|p| p == path) {
                        modified.push(path.to_string());
                    }
                }
            }
        }
        idx += 1;
    }
    let files = if modified.is_empty() {
        "No files were modified with edit_file/write_file".to_string()
    } else {
        format!("Files modified: {}", modified.join(", "))
    };
    Some(Message::assistant(
        format!(
            "[Turn {cause} after {completed_steps} completed tool call(s). {files}. Nothing was rolled back: completed edits and commands remain in effect. Waiting for the user's next instruction; if asked to continue, re-read a modified file before editing it again.]"
        ),
        Vec::new(),
    ))
}

fn summarize_tool_call(tc: &ToolCall) -> String {
    let args = &tc.arguments;
    match tc.name.as_str() {
        "list_files" => args
            .get("path")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(".")
            .to_string(),
        "read_file" => {
            let path = args
                .get("path")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("?");
            let start = args.get("start_line").and_then(serde_json::Value::as_u64);
            let end = args.get("end_line").and_then(serde_json::Value::as_u64);
            match (start, end) {
                (Some(s), Some(e)) => format!("{path}:{s}-{e}"),
                (Some(s), None) => format!("{path}:{s}+"),
                _ => path.to_string(),
            }
        }
        "edit_file" | "write_file" => args
            .get("path")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("?")
            .to_string(),
        "search_code" => {
            let q = args
                .get("query")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let mode = args
                .get("mode")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("search");
            if mode == "search" {
                format!("\"{}\"", collapse_inline(q, 42))
            } else {
                format!("{mode} \"{}\"", collapse_inline(q, 36))
            }
        }
        "bash" => {
            let cmd = args
                .get("command")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            format!("`{}`", collapse_inline(cmd, 54))
        }
        _ => String::new(),
    }
}

fn collapse_inline(s: &str, max_chars: usize) -> String {
    let collapsed: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let count = collapsed.chars().count();
    if count <= max_chars {
        collapsed
    } else {
        let head: String = collapsed
            .chars()
            .take(max_chars.saturating_sub(1))
            .collect();
        format!("{head}…")
    }
}

#[derive(Debug, Deserialize)]
struct RawPlanPayload {
    title: Option<String>,
    summary: Option<String>,
    conclusion: Option<String>,
    biggest_risk: Option<String>,
    #[serde(default)]
    files: Vec<String>,
    #[serde(default)]
    steps: Vec<String>,
    implementation_notes: Option<String>,
}

/// Parses the Architect's JSON plan. Empty, truncated or non-JSON output is an
/// error so a placeholder plan is never saved or shared.
fn parse_plan_spec(topic: &str, raw: &str) -> Result<PlanSpec> {
    if raw.trim().is_empty() {
        anyhow::bail!("the model returned no plan text");
    }
    let json_slice = extract_json_object(raw).context("no JSON object in the reply")?;
    let parsed = serde_json::from_str::<RawPlanPayload>(json_slice)
        .map_err(|err| anyhow::anyhow!("plan JSON is invalid or truncated: {err}"))?;
    let steps: Vec<String> = parsed
        .steps
        .into_iter()
        .filter(|s| !s.trim().is_empty())
        .collect();
    if steps.is_empty() {
        anyhow::bail!("plan JSON has no `steps`");
    }
    let title = parsed
        .title
        .filter(|t| !t.trim().is_empty())
        .unwrap_or_else(|| topic.to_string());
    Ok(PlanSpec {
        slug: slugify(&title),
        title,
        summary: parsed.summary.unwrap_or_else(|| topic.to_string()),
        conclusion: parsed
            .conclusion
            .unwrap_or_else(|| "Proceed with incremental implementation.".to_string()),
        biggest_risk: parsed.biggest_risk.unwrap_or_else(|| {
            "Regression in adjacent callers; mitigate via unit tests.".to_string()
        }),
        files: parsed.files,
        steps,
        implementation_notes: parsed.implementation_notes.unwrap_or_default(),
    })
}

fn extract_json_object(raw: &str) -> Option<&str> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    (end >= start).then(|| &raw[start..=end])
}

fn format_plan_receipt(spec: &PlanSpec, receipt: &SavedPlanReceipt) -> String {
    let backend_line = match &receipt.backend {
        devcode_ox::plan::PlanBackendKind::SageOxLedger {
            plan_id,
            url,
            shared,
            primary_format,
        } => {
            let link = url.as_deref().unwrap_or("(local ledger)");
            format!(
                "Saved to **SageOx Ledger** (`{primary_format}` · id=`{plan_id}` · shared={shared})\nShare URL: {link}\nReview command: `ox plan review {}`",
                receipt.slug
            )
        }
        devcode_ox::plan::PlanBackendKind::LocalMarkdown => format!(
            "Saved regular **Local Markdown Plan** (`.sageox/` not initialized): `{}`",
            receipt.artifact_path.display()
        ),
    };

    let steps_list: String = spec
        .steps
        .iter()
        .enumerate()
        .map(|(i, s)| format!("{}. {}", i + 1, s))
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        "### Plan: {}\n\n**Conclusion:** {}\n**Biggest Risk:** {}\n\n{}\n\n#### Steps\n{}\n\n---\n{}",
        spec.title, spec.conclusion, spec.biggest_risk, spec.summary, steps_list, backend_line
    )
}

/// Returns `true` when a non-duplicate `bash` tool call executes a meaningful workflow,
/// build/test, or file-writing command (e.g. `ox plan save`, `ox session list`, `cargo test`,
/// `gh pr`, `git commit`, or output redirection) rather than a passive read-only shell loop
/// (`ls`/`find`/`grep`/`head`).
#[must_use]
fn is_productive_bash_command(args: &serde_json::Value) -> bool {
    let Some(cmd) = args.get("command").and_then(serde_json::Value::as_str) else {
        return false;
    };
    let lower = cmd.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let prefixes = [
        "ox ", "gh ", "git ", "cargo ", "make ", "npm ", "pnpm ", "yarn ", "pytest", "python",
        "mkdir ", "cp ", "mv ", "rm ",
    ];
    prefixes.iter().any(|p| {
        lower.starts_with(p)
            || lower.contains(&format!(" {p}"))
            || lower.contains(&format!("&& {p}"))
            || lower.contains(&format!("; {p}"))
    }) || lower.contains(" > ")
        || lower.contains(" >> ")
        || lower.contains("<<")
        || lower.contains("tee ")
}

/// Returns `true` when a `bash` call is reading file contents via `sed`/`cat`/`head`/`tail`/`nl`
/// rather than using the native `read_file` tool (which is required before `edit_file`).
#[must_use]
fn is_shell_file_read_command(args: &serde_json::Value) -> bool {
    let Some(cmd) = args.get("command").and_then(serde_json::Value::as_str) else {
        return false;
    };
    let lower = cmd.trim().to_ascii_lowercase();
    if lower.is_empty() || lower.contains(" > ") || lower.contains(" >> ") || lower.contains("<<") {
        return false;
    }
    ["sed -n", "cat ", "head ", "tail ", "nl "]
        .iter()
        .any(|p| lower.starts_with(p))
}

/// Detects when a local `Builder` turn is spinning without making progress so the
/// harness can pause and check in instead of burning minutes. Distinct `read_file`
/// calls reset `unproductive_steps` so legitimate multi-file orientation is never cut short.
#[must_use]
pub fn detect_stuck_builder_loop(
    unproductive_steps: usize,
    has_edited: bool,
    duplicate_tool_calls: usize,
) -> Option<&'static str> {
    // Before any edit, 3 identical calls is a spin. After edits, repeats are
    // often legitimate post-edit re-verification reads, so require 5.
    if duplicate_tool_calls >= if has_edited { 5 } else { 3 } {
        return Some("repeated identical tool calls 3+ times");
    }
    if !has_edited && unproductive_steps >= 12 {
        return Some("12 consecutive search/shell steps without reading new files or making edits");
    }
    None
}

async fn handle_ask_user_tool(args: &serde_json::Value, sink: &dyn EventSink) -> String {
    let raw_questions = args
        .get("questions")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let questions: Vec<UserQuestion> = match serde_json::from_value(raw_questions) {
        Ok(qs) => qs,
        Err(err) => {
            return format!(
                "ERROR: invalid `ask_user` arguments (expected `questions` array of {{question, options}}): {err}"
            );
        }
    };
    if questions.is_empty() {
        return "ERROR: `ask_user` requires at least 1 question.".to_string();
    }

    let slot: std::sync::Arc<
        std::sync::Mutex<(Option<QuestionResponse>, Option<std::task::Waker>)>,
    > = std::sync::Arc::new(std::sync::Mutex::new((None, None)));
    let slot_tx = std::sync::Arc::clone(&slot);
    let handled = sink.prompt_user_questions(
        questions,
        Box::new(move |resp| {
            if let Ok(mut guard) = slot_tx.lock() {
                guard.0 = Some(resp);
                if let Some(waker) = guard.1.take() {
                    waker.wake();
                }
            }
        }),
    );
    if !handled {
        return "Interactive prompting is unavailable in non-interactive mode — make a reasonable default choice and proceed."
            .to_string();
    }

    let response = std::future::poll_fn(|cx| {
        let Ok(mut guard) = slot.lock() else {
            return std::task::Poll::Ready(QuestionResponse::Cancelled);
        };
        if let Some(resp) = guard.0.take() {
            std::task::Poll::Ready(resp)
        } else {
            guard.1 = Some(cx.waker().clone());
            std::task::Poll::Pending
        }
    })
    .await;

    match response {
        QuestionResponse::Answered(answers) => {
            let mut out = String::from("User answered your clarifying question(s):\n");
            for a in answers {
                let mut parts = a.selected;
                if let Some(custom) = a.custom.filter(|s| !s.trim().is_empty()) {
                    parts.push(format!("Custom: {}", custom.trim()));
                }
                let joined = if parts.is_empty() {
                    "(no selection)".to_string()
                } else {
                    parts.join(", ")
                };
                out.push_str(&format!("- {}: {}\n", a.question, joined));
            }
            out.push_str(
                "\nApply these decisions immediately with `edit_file`/`write_file` — do not ask the same questions again.",
            );
            out
        }
        QuestionResponse::Cancelled => {
            "User cancelled the question prompt. Stop and wait for the user's next instruction."
                .to_string()
        }
    }
}

/// Selects per-step thinking effort for local `Builder` turns to avoid multi-minute
/// reasoning monologues on routine read/search steps at high KV-cache depth while
/// preserving full `High`/`XHigh` reasoning for initial planning, edits, and failure recovery.
#[must_use]
pub fn select_builder_step_think(
    configured: ThinkLevel,
    step: usize,
    has_edited: bool,
    consecutive_verif_failures: usize,
    est_input_tokens: u64,
) -> ThinkLevel {
    if consecutive_verif_failures >= 2 {
        return ThinkLevel::XHigh;
    }
    if consecutive_verif_failures == 1 {
        return match configured {
            ThinkLevel::XHigh | ThinkLevel::Max => configured,
            _ => ThinkLevel::High,
        };
    }

    if matches!(
        configured,
        ThinkLevel::None | ThinkLevel::Minimal | ThinkLevel::Low
    ) {
        return configured;
    }

    if est_input_tokens >= 32_000 {
        return if !has_edited && step >= 1 {
            ThinkLevel::Low
        } else {
            ThinkLevel::Medium
        };
    }

    // Once the first edit lands, remaining steps are mechanical: apply the
    // specified edit and run the specified verification command. High/xhigh
    // thinking there only re-derives what the spec already states (and burns
    // the num_predict budget), so drop to Low - failures above escalate back.
    if has_edited {
        return ThinkLevel::Low;
    }

    if !has_edited
        && step >= 1
        && matches!(
            configured,
            ThinkLevel::High | ThinkLevel::XHigh | ThinkLevel::Max
        )
    {
        return ThinkLevel::Medium;
    }

    configured
}

/// Returns `true` when `current` is a near-verbatim copy of `prev` (normalized exact match or
/// >=80% line-set Jaccard overlap on replies >=80 chars), indicating small-model repetition lock-in.
#[must_use]
fn is_near_verbatim_repeat(prev: &str, current: &str) -> bool {
    let norm_prev: String = prev.split_whitespace().collect::<Vec<_>>().join(" ");
    let norm_cur: String = current.split_whitespace().collect::<Vec<_>>().join(" ");
    if norm_prev.len() < 80 || norm_cur.len() < 80 {
        return false;
    }
    if norm_prev == norm_cur {
        return true;
    }
    let prev_lines: HashSet<String> = prev
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| l.len() >= 12)
        .collect();
    let cur_lines: HashSet<String> = current
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| l.len() >= 12)
        .collect();
    if prev_lines.is_empty() || cur_lines.is_empty() {
        return false;
    }
    let intersection = prev_lines.intersection(&cur_lines).count();
    let union = prev_lines.union(&cur_lines).count();
    // >= 67% Jaccard line overlap (~80% Dice similarity) catches minor header tweaks on repeated replies.
    intersection * 3 >= union * 2
}

/// Returns `true` when an assistant reply (typically produced before any edits) is asking
/// the user to confirm or approve a proposed approach rather than executing it.
#[must_use]
fn looks_like_confirmation_request(reply: &str) -> bool {
    let lower = reply.to_ascii_lowercase();
    let patterns = [
        "once you confirm",
        "confirm that's the intended",
        "confirm the ux",
        "confirm the ui",
        "confirm this approach",
        "confirm the approach",
        "please confirm",
        "before i proceed",
        "before proceeding",
        "before i implement",
        "ready to implement once",
        "would you like me to proceed",
        "want me to proceed",
        "tell me to proceed",
        "does this look good",
        "does that look good",
        "let me know if this looks good",
        "let me know if that looks good",
        "checking in before continuing",
        "**what blocked me**",
    ];
    patterns.iter().any(|p| lower.contains(p))
}

/// Returns `true` when `user_input` is an affirmative confirmation/proceed reply following
/// an assistant message that proposed an approach or asked for confirmation.
#[must_use]
fn is_user_confirmation_reply(user_input: &str, prev_assistant: Option<&str>) -> bool {
    let Some(prev) = prev_assistant else {
        return false;
    };
    if !looks_like_confirmation_request(prev) {
        return false;
    }
    let trimmed = user_input.trim();
    if trimmed.is_empty() || trimmed.contains('?') {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let rejections = [
        "don't", "do not", "hold on", "wait,", "instead", "cancel", "stop",
    ];
    if rejections.iter().any(|r| lower.contains(r)) {
        return false;
    }
    let confirmations = [
        "yes",
        "yeah",
        "yep",
        "looks good",
        "looks great",
        "sounds good",
        "makes sense",
        "go ahead",
        "proceed",
        "implement",
        "confirmed",
        "confirm",
        "approved",
        "approve",
        "do it",
        "ship it",
        "lgtm",
        "continue",
        "keep going",
    ];
    confirmations.iter().any(|c| lower.contains(c))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn classifies_plan_scout_and_builder_prompts() {
        assert_eq!(
            classify_prompt("/plan add caching layer"),
            TaskRouteKind::PlanFirst
        );
        assert_eq!(
            classify_prompt("Where is OxRuntime defined?"),
            TaskRouteKind::ScoutOnly
        );
        assert_eq!(
            classify_prompt("Can you take a look at this repo?"),
            TaskRouteKind::ScoutOnly
        );
        assert_eq!(classify_prompt("Hello!"), TaskRouteKind::ScoutOnly);
        assert_eq!(
            classify_prompt("Summarize the crates in this workspace"),
            TaskRouteKind::ScoutOnly
        );
        assert_eq!(
            classify_prompt("Fix the failing test in plan.rs"),
            TaskRouteKind::LocalBuilderWithEscalation
        );
        assert_eq!(
            classify_prompt("Can you take a look at router and fix the step cap?"),
            TaskRouteKind::LocalBuilderWithEscalation
        );
        assert_eq!(
            classify_prompt("Did you run the save?"),
            TaskRouteKind::LocalBuilderWithEscalation
        );
        assert!(is_productive_bash_command(&serde_json::json!({
            "command": "ox plan save --file plan.html"
        })));
        assert!(is_productive_bash_command(&serde_json::json!({
            "command": "cat <<'EOF' > /tmp/plan.html\n<html></html>\nEOF"
        })));
        assert!(!is_productive_bash_command(&serde_json::json!({
            "command": "ls -la crates/"
        })));
    }

    #[tokio::test]
    async fn rollback_interrupted_turn_preserves_system_and_prior_history() {
        let tmp = std::env::temp_dir().join(format!("devcode-router-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let ox = OxRuntime::detect(&tmp, false).await;
        let mut orch = HybridOrchestrator::initialize(DevcodeConfig::default(), ox)
            .await
            .unwrap();

        let cp = orch.history_checkpoint();
        assert_eq!(cp, 1);

        orch.history.push(Message::user("incomplete prompt"));
        orch.history.push(Message::assistant(
            String::new(),
            vec![ToolCall {
                id: "call_1".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({"path": "Cargo.toml"}),
            }],
        ));
        assert_eq!(orch.history.len(), 3);

        orch.rollback_interrupted_turn(cp);
        assert_eq!(orch.history.len(), 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn clear_history_preserves_system_prompt_at_index_zero() {
        let tmp =
            std::env::temp_dir().join(format!("devcode-router-clear-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let ox = OxRuntime::detect(&tmp, false).await;
        let mut orch = HybridOrchestrator::initialize(DevcodeConfig::default(), ox)
            .await
            .unwrap();

        assert_eq!(orch.history.len(), 1);
        assert_eq!(orch.history[0].role, Role::System);

        orch.history.push(Message::user("hello"));
        orch.history.push(Message::assistant("hi there", vec![]));
        orch.history.push(Message::user("another question"));
        assert_eq!(orch.history.len(), 4);

        orch.clear_history();
        assert_eq!(orch.history.len(), 1);
        assert_eq!(orch.history[0].role, Role::System);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn adaptive_builder_think_steps_down_on_reads_and_high_ctx_and_escalates_on_failures() {
        // Step 0 uses configured High
        assert_eq!(
            select_builder_step_think(ThinkLevel::High, 0, false, 0, 4_000),
            ThinkLevel::High
        );
        // Step 2 before first edit steps down High -> Medium
        assert_eq!(
            select_builder_step_think(ThinkLevel::High, 2, false, 0, 12_000),
            ThinkLevel::Medium
        );
        // High context (>=32k) before edit steps down to Low
        assert_eq!(
            select_builder_step_think(ThinkLevel::High, 5, false, 0, 36_000),
            ThinkLevel::Low
        );
        // Once editing at normal context, drops to Low (mechanical apply/verify)
        assert_eq!(
            select_builder_step_think(ThinkLevel::High, 6, true, 0, 18_000),
            ThinkLevel::Low
        );
        // Verification failures escalate to High then XHigh
        assert_eq!(
            select_builder_step_think(ThinkLevel::Medium, 7, true, 1, 35_000),
            ThinkLevel::High
        );
        assert_eq!(
            select_builder_step_think(ThinkLevel::High, 8, true, 2, 40_000),
            ThinkLevel::XHigh
        );
    }

    #[test]
    fn detects_stuck_builder_read_spirals_and_duplicate_tool_calls() {
        assert_eq!(detect_stuck_builder_loop(11, false, 0), None);
        assert_eq!(detect_stuck_builder_loop(14, true, 1), None);
        assert_eq!(
            detect_stuck_builder_loop(12, false, 0),
            Some("12 consecutive search/shell steps without reading new files or making edits")
        );
        // After edits, 3 repeats are tolerated (post-edit re-verification);
        // 5 still pauses.
        assert_eq!(detect_stuck_builder_loop(2, true, 3), None);
        assert_eq!(
            detect_stuck_builder_loop(2, true, 5),
            Some("repeated identical tool calls 3+ times")
        );
        assert_eq!(
            detect_stuck_builder_loop(2, false, 3),
            Some("repeated identical tool calls 3+ times")
        );
        assert!(is_shell_file_read_command(&serde_json::json!({
            "command": "sed -n '1,120p' crates/devcode-cli/src/main.rs"
        })));
        assert!(!is_shell_file_read_command(&serde_json::json!({
            "command": "cat <<'EOF' > plan.html\n<html></html>\nEOF"
        })));
    }

    #[test]
    fn detects_near_verbatim_assistant_repeats() {
        let prev = "(1) What I found so far:\n- crates/devcode-cli/src/composer.rs handles Ctrl+C and Ctrl+D\n- crates/devcode-cli/src/dock.rs renders the hint\n(2) Ambiguity:\n- Should Ctrl+D be removed?\n(3) Questions:\n- (a) double-press or single? (b) remove Ctrl+D?";
        assert!(is_near_verbatim_repeat(prev, prev));
        assert!(is_near_verbatim_repeat(
            prev,
            &prev.replace("What I found so far:", "What I found:")
        ));
        assert!(!is_near_verbatim_repeat(prev, "Done! I updated composer.rs and dock.rs so double-press Ctrl+C exits and Ctrl+D is removed."));
        assert!(!is_near_verbatim_repeat("ok", "ok"));
    }

    #[test]
    fn detects_user_confirmation_and_repeated_confirmation_requests() {
        let prev = "**What I found**\n- local sessions\n**What blocked me**\n- No edits made yet.\n\nI'm ready to implement once you confirm the UX approach.";
        assert!(looks_like_confirmation_request(prev));
        assert!(is_user_confirmation_reply(
            "Yes it looks great! implement",
            Some(prev)
        ));
        assert!(is_user_confirmation_reply(
            "UI approach looks good.",
            Some(prev)
        ));
        assert!(is_user_confirmation_reply(
            "Yeah your idea makes sense. Also add ox sessions.",
            Some(prev)
        ));
        assert!(!is_user_confirmation_reply(
            "Wait, can you change the tabs first?",
            Some(prev)
        ));
        assert!(!is_user_confirmation_reply(
            "Don't implement yet",
            Some(prev)
        ));
        assert!(!is_user_confirmation_reply(
            "Yes it looks great!",
            Some("Done! I edited crates/devcode-cli/src/main.rs and tests pass.")
        ));
        assert!(!looks_like_confirmation_request(
            "Done! I implemented `/resume` and verified `cargo test`."
        ));
    }

    fn call(id: &str, name: &str, args: serde_json::Value) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: args,
        }
    }

    #[test]
    fn tool_ledger_reruns_verification_after_an_edit_and_after_a_failure() {
        let check = "bash:{\"command\":\"cargo check -p x\"}".to_string();
        let read = "read_file:{\"path\":\"a.rs\"}".to_string();
        let mut ledger = ToolRunLedger::default();

        assert!(!ledger.is_duplicate(&check));
        ledger.record(check.clone(), false, false);
        ledger.record(read.clone(), false, false);
        // Nothing changed since: a repeat is a real duplicate.
        assert!(ledger.is_duplicate(&check));
        assert!(ledger.is_duplicate(&read));

        // An edit invalidates every earlier result.
        ledger.record("edit_file:{}".to_string(), false, true);
        assert!(!ledger.is_duplicate(&check));
        assert!(!ledger.is_duplicate(&read));

        // A failed (or timed-out) call can always be retried verbatim.
        ledger.record(check.clone(), false, false);
        ledger.record(check.clone(), true, false);
        assert!(!ledger.is_duplicate(&check));

        // Compaction removes output from context, so nothing is "already there".
        ledger.record(read.clone(), false, false);
        ledger.record(check.clone(), false, false);
        ledger.forget_reads();
        assert!(!ledger.is_duplicate(&read));
        assert!(ledger.is_duplicate(&check));
        ledger.forget_all();
        assert!(!ledger.is_duplicate(&check));
    }

    #[test]
    fn classifies_verification_and_read_only_shell_commands() {
        assert!(is_verification_command("cd crates && cargo test -p x"));
        assert!(is_verification_command("pnpm run test:unit"));
        assert!(is_verification_command(
            "RUST_BACKTRACE=1 cargo nextest run"
        ));
        assert!(!is_verification_command("git status"));
        assert!(!is_verification_command("grep \"cargo test\" README.md"));
        assert!(is_verification_command("python3 -m unittest -q"));
        assert!(is_read_only_vcs_command("git status --short"));
        assert!(is_read_only_vcs_command("git diff HEAD~1 | head -50"));
        assert!(!is_read_only_vcs_command("git add -A && git status"));
        assert!(!is_read_only_vcs_command("git commit -m x"));
        assert!(!is_read_only_vcs_command("git diff > /tmp/patch"));
    }

    #[test]
    fn edit_pressure_only_applies_to_edit_requests() {
        assert!(is_edit_request("fix the failing test in plan.rs"));
        assert!(is_edit_request("can you add a retry to the scout loop?"));
        assert!(is_edit_request("wire up the new flag"));
        assert!(!is_edit_request("how does the build work?"));
        assert!(!is_edit_request("did you add the test?"));
        assert!(!is_edit_request("run the tests"));
        assert!(!is_edit_request("commit and push"));
        assert!(is_bare_resume_reply("continue"));
        assert!(is_bare_resume_reply(
            "Go ahead.".to_ascii_lowercase().as_str()
        ));
        assert!(!is_bare_resume_reply("continue with the docs instead"));
        assert!(EDIT_EXECUTION_SPEC.contains("</execution_spec>"));
        assert!(NEUTRAL_EXECUTION_SPEC.contains("Do not edit files"));
    }

    #[test]
    fn swarm_plan_parser_keeps_usable_orders_and_rejects_the_rest() {
        let plan = parse_swarm_plan(
            "```json\n{\"summary\":\"s\",\"work_orders\":[{\"title\":\"\",\"files\":[\"a.rs\"],\"instructions\":\"edit a\",\"verify\":\"\"},{\"title\":\"empty\",\"instructions\":\"  \"}],\"final_verify\":\"cargo test\"}\n```",
            6,
        )
        .unwrap();
        assert_eq!(plan.work_orders.len(), 1);
        assert_eq!(plan.work_orders[0].title, "work order 1");
        assert_eq!(plan.final_verify.as_deref(), Some("cargo test"));

        assert!(parse_swarm_plan("I will split this into steps.", 6).is_err());
        assert!(parse_swarm_plan("{\"work_orders\":[]}", 6).is_err());
        let two = "{\"work_orders\":[{\"instructions\":\"a\"},{\"instructions\":\"b\"}]}";
        assert!(parse_swarm_plan(two, 1).is_err());

        let rendered =
            plan.work_orders[0].render(0, &["one".into(), "two".into()], "the goal", true, None);
        assert!(rendered.contains("Work order 1 of 2"));
        assert!(rendered.contains("Do not run the build or tests"));
        assert!(rendered.contains("2. two"));
        assert!(!rendered.contains("1. one"));
    }

    #[test]
    fn swarm_plan_parser_reads_edits_and_survives_malformed_ones() {
        let plan = parse_swarm_plan(
            &serde_json::json!({
                "work_orders": [
                    {"title": "a", "files": ["src/a.rs"], "instructions": "widen the limit",
                     "edits": [
                        {"file": "./src/a.rs", "old": "    9\n", "new": "    10\n"},
                        {"path": "`src/new.rs`", "new_text": "pub fn added() {}\n"},
                        {"file": "src/b.rs", "target": "x", "replacement": "y"},
                        {"file": "src/c.rs", "old_text": "gone"},
                        {"file": "  ", "old": "x", "new": "y"}
                     ]},
                    {"title": "edits only", "instructions": "",
                     "edits": [{"file": "src/d.rs", "old": "1", "new": "2"}]},
                    {"title": "null", "instructions": "do b", "edits": null},
                    {"title": "string", "instructions": "do c", "edits": "replace x with y"},
                    {"title": "one bad entry", "instructions": "do d",
                     "edits": [{"file": "src/e.rs", "old": "1", "new": "2"}, {"old": 3}]}
                ]
            })
            .to_string(),
            6,
        )
        .unwrap();
        assert_eq!(plan.work_orders.len(), 5);
        let mut first = plan.work_orders[0].clone();
        assert_eq!(first.edits.len(), 5);
        clean_order_paths(std::path::Path::new("/repo"), &mut first);
        let edit = |file: &str, old: &str, new: &str| PlannedEdit {
            file: file.into(),
            old: old.into(),
            new: new.into(),
        };
        assert_eq!(
            first.edits,
            vec![
                edit("src/a.rs", "    9\n", "    10\n"),
                edit("src/new.rs", "", "pub fn added() {}\n"),
                edit("src/b.rs", "x", "y"),
                edit("src/c.rs", "gone", ""),
            ]
        );
        assert_eq!(
            first.files,
            ["src/a.rs", "src/new.rs", "src/b.rs", "src/c.rs"]
        );
        assert_eq!(plan.work_orders[1].edits.len(), 1);
        for order in &plan.work_orders[2..] {
            assert!(order.edits.is_empty(), "{}", order.title);
            assert!(!order.instructions.is_empty());
        }

        // A worker that runs for an order with edits is shown them.
        let rendered = first.render(0, &["a".into()], "goal", true, None);
        assert!(rendered.contains("1. `src/a.rs` - replace\nOld text:\n    9\nNew text:\n    10\n"));
        assert!(rendered.contains("2. `src/new.rs` - append to the end of the file"));
        let plain = plan.work_orders[2].render(0, &["a".into()], "goal", true, None);
        assert!(!plain.contains("Planned edits"));
    }

    #[test]
    fn swarm_plan_prompt_asks_for_edits_only_when_direct_edits_is_on() {
        let prompt = |direct| swarm_plan_prompt("T", "Evidence", "E", "Split.", 3, 6, direct);
        let off = prompt(false);
        assert!(!off.contains("`edits`") && !off.contains("\"edits\""));
        assert!(off.starts_with(
            "You are the orchestrator of a swarm of small coding models. Task: T\n\nEvidence:\nE\n\nSplit.\n\nThe workers are small models that need exact direction."
        ));
        assert!(off.contains("verbatim old text and new text where the Scout quoted it"));
        assert!(off.ends_with(
            "\"depends_on\": [], \"instructions\": \"...\", \"verify\": \"...\"}], \"final_verify\": \"...\"}"
        ));

        let on = prompt(true);
        assert!(on.starts_with(
            "You are the orchestrator of a swarm of small coding models. Task: T\n\nEvidence:\nE\n\nSplit.\n\ndevcode applies each order's `edits` itself"
        ));
        assert!(
            on.contains("\"edits\": [{\"file\": \"path\", \"old\": \"...\", \"new\": \"...\"}]")
        );
        assert!(on.contains("do NOT repeat the edit text"));
        assert!(on.contains("Up to 3 run at the same time") && on.contains("1 to 6 work orders"));
    }

    #[test]
    fn diagnosis_tasks_get_a_scout_and_known_changes_do_not() {
        assert!(needs_investigation(
            "`cargo test` is failing. Find the bug and fix it."
        ));
        assert!(needs_investigation(
            "Why does the parser drop the last line?"
        ));
        assert!(!needs_investigation(
            "Add an optional fourth CSV column `category`; five fields are still a WrongFieldCount error."
        ));
        assert!(!needs_investigation(
            "Rename `Store::len` to `Store::count` everywhere."
        ));
    }

    #[test]
    fn swarm_waves_group_disjoint_orders_and_respect_dependencies() {
        let order = |files: &[&str], deps: &[usize]| WorkOrder {
            title: "t".into(),
            files: files.iter().map(|f| (*f).to_string()).collect(),
            depends_on: deps.to_vec(),
            instructions: "i".into(),
            verify: String::new(),
            edits: Vec::new(),
            remaining: String::new(),
        };
        let orders = vec![
            order(&["a.rs"], &[]),
            order(&["b.rs"], &[]),
            order(&["a.rs"], &[]),
            order(&["tests.rs"], &[1, 2]),
            order(&[], &[]),
        ];
        let mut done: Vec<Option<String>> = vec![None; orders.len()];
        assert_eq!(next_swarm_wave(&orders, &done, 4), Some(vec![0, 1]));
        assert_eq!(next_swarm_wave(&orders, &done, 1), Some(vec![0]));
        done[0] = Some("ok".into());
        done[1] = Some("ok".into());
        // Same file as a finished order is fine; the dependent order is now ready too.
        assert_eq!(next_swarm_wave(&orders, &done, 4), Some(vec![2, 3]));
        done[2] = Some("ok".into());
        done[3] = Some("ok".into());
        assert_eq!(next_swarm_wave(&orders, &done, 4), Some(vec![4]));
        done[4] = Some("ok".into());
        assert_eq!(next_swarm_wave(&orders, &done, 4), None);

        // A dependency cycle or an out-of-range number never deadlocks.
        let cyclic = vec![order(&["a.rs"], &[2]), order(&["b.rs"], &[1])];
        assert_eq!(next_swarm_wave(&cyclic, &[None, None], 4), Some(vec![0]));
        let bad = vec![order(&["a.rs"], &[9])];
        assert_eq!(next_swarm_wave(&bad, &[None], 4), Some(vec![0]));

        // Two spellings of one path are one file.
        let root = std::path::Path::new("/repo");
        let spelled = |raw: &str| order(&[clean_order_file(root, raw).as_str()], &[]);
        let same = vec![
            spelled("./src/math.rs"),
            spelled(" src/math.rs "),
            spelled("/repo/src/./math.rs"),
            spelled("src/util/../math.rs"),
            spelled("src/text.rs"),
        ];
        assert_eq!(same[0].files, vec!["src/math.rs".to_string()]);
        assert_eq!(next_swarm_wave(&same, &vec![None; 5], 4), Some(vec![0, 4]));
    }

    #[test]
    fn swarm_verification_is_judged_by_exit_status() {
        assert!(bash_outcome_succeeded("exit_code: 0\nstdout:\nok\n", false));
        assert!(bash_outcome_succeeded(
            "exit_code: 141 (a pipeline stage was cut off by SIGPIPE)\n",
            false
        ));
        // Not flagged by the bash tool, because `unittest` is not on its build/test list.
        assert!(!bash_outcome_succeeded(
            "exit_code: 1\nstderr:\nFAILED (failures=1)\n",
            false
        ));
        assert!(!bash_outcome_succeeded("exit_code: 10\n", false));
        assert!(!bash_outcome_succeeded(
            "exit_code: timeout (killed after 5s)\n",
            true
        ));
        assert!(!bash_outcome_succeeded("ERROR: command blocked", false));
    }

    #[test]
    fn guard_retries_are_not_raised_back_by_the_think_floor() {
        assert_eq!(builder_think_floor(0, 0, false), None);
        assert_eq!(builder_think_floor(1, 0, false), Some(ThinkLevel::Medium));
        assert_eq!(builder_think_floor(2, 0, false), Some(ThinkLevel::High));
        assert_eq!(builder_think_floor(0, 3, false), Some(ThinkLevel::High));
        assert_eq!(builder_think_floor(2, 3, true), None);
        assert_eq!(think_one_above(ThinkLevel::Low), ThinkLevel::Medium);
        assert_eq!(think_one_above(ThinkLevel::XHigh), ThinkLevel::XHigh);
    }

    #[test]
    fn sticky_swarm_takes_edit_requests_that_open_with_a_plain_verb() {
        assert!(is_swarm_edit_request("make word_count skip empty tokens"));
        assert!(is_swarm_edit_request(
            "please extend the parser to accept tabs"
        ));
        assert!(is_swarm_edit_request("fix the off-by-one in pager.rs"));
        assert!(!is_swarm_edit_request("make sure the tests pass"));
        assert!(!is_swarm_edit_request("run the tests"));
        assert!(!is_swarm_edit_request("commit and push"));
        assert!(!is_swarm_edit_request("how does move_cursor work?"));
    }

    #[test]
    fn an_interrupted_swarm_is_closed_with_what_its_workers_did() {
        let mut flight = SwarmInFlight {
            user_input: "/swarm add sub".into(),
            ..SwarmInFlight::default()
        };
        assert_eq!(flight.interrupt_note(), None);
        flight.workers_started = 2;
        flight.finished.push("1. add sub - Done".into());
        flight.edited.push("src/math.rs".into());
        let note = flight.interrupt_note().unwrap();
        assert!(note.contains("Nothing was rolled back"), "{note}");
        assert!(note.contains("1. add sub - Done"), "{note}");
        assert!(
            note.contains("1 worker(s) were stopped mid-order"),
            "{note}"
        );
        assert!(note.contains("Files modified: src/math.rs"), "{note}");
    }

    #[tokio::test]
    async fn swarm_requests_come_from_the_command_the_override_or_a_sticky_mode() {
        let (mut orch, root) = orchestrator_against("http://127.0.0.1:9", "swarm-request").await;
        let task = |t: &str| SwarmRequest::Task(t.to_string());
        assert_eq!(
            orch.take_swarm_request("/swarm add a flag"),
            task("add a flag")
        );
        assert_eq!(orch.take_swarm_request("/swarm"), SwarmRequest::MissingTask);
        assert_eq!(
            orch.take_swarm_request("/swarm   "),
            SwarmRequest::MissingTask
        );
        assert_eq!(orch.take_swarm_request("/swarmish thing"), SwarmRequest::No);
        assert_eq!(orch.take_swarm_request("add a flag"), SwarmRequest::No);

        orch.next_turn_override = Some(TaskRouteKind::Swarm);
        assert_eq!(orch.take_swarm_request("add a flag"), task("add a flag"));
        assert_eq!(orch.next_turn_override, None);

        // `/mode swarm` then `/swarm <task>` is one swarm turn; the override is spent.
        orch.next_turn_override = Some(TaskRouteKind::Swarm);
        assert_eq!(orch.take_swarm_request("/swarm fix x"), task("fix x"));
        assert_eq!(orch.next_turn_override, None);

        orch.session_mode = Some(TaskRouteKind::Swarm);
        assert!(matches!(
            orch.take_swarm_request("fix the failing test in src/lib.rs"),
            SwarmRequest::Task(_)
        ));
        assert!(matches!(
            orch.take_swarm_request(
                "Make word_count in src/text.rs skip tokens that contain no letters, and cover it with a unit test."
            ),
            SwarmRequest::Task(_)
        ));
        assert_eq!(
            orch.take_swarm_request("where is the parser defined?"),
            SwarmRequest::No
        );
        assert_eq!(orch.take_swarm_request("/plan something"), SwarmRequest::No);

        // A bare `/swarm` is a usage error, not a prompt for the Builder.
        let before = orch.history.len();
        let err = orch.run_turn("/swarm").await.unwrap_err();
        assert!(format!("{err:#}").contains("usage: /swarm <task>"));
        assert_eq!(orch.history.len(), before);

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn plan_parser_rejects_empty_prose_and_truncated_output() {
        assert!(parse_plan_spec("topic", "   ").is_err());
        assert!(parse_plan_spec("topic", "Here is my plan: first inspect things.").is_err());
        // Cut off by the output cap mid-object.
        assert!(parse_plan_spec(
            "topic",
            "{\"title\": \"Cache\", \"steps\": [\"a.rs - foo (lines 1-9): do x"
        )
        .is_err());
        assert!(parse_plan_spec("topic", "{\"title\": \"Cache\", \"steps\": []}").is_err());

        let ok = parse_plan_spec(
            "topic",
            "```json\n{\"title\": \"Add cache\", \"files\": [\"a.rs\"], \"steps\": [\"a.rs - foo: change - verify: cargo check -p a\"]}\n```",
        )
        .unwrap();
        assert_eq!(ok.title, "Add cache");
        assert_eq!(ok.steps.len(), 1);
        assert_eq!(ok.files, vec!["a.rs".to_string()]);
    }

    #[test]
    fn pause_message_reports_progress_without_a_model() {
        let mut progress = TurnProgress {
            tool_steps: 7,
            model_steps: 5,
            ..TurnProgress::default()
        };
        progress.record_modified("crates/a/src/lib.rs");
        progress.record_modified("crates/a/src/lib.rs");
        progress.last_verification = Some(("cargo check -p a".to_string(), false));
        let msg = render_pause_message(GUARD_STUCK_REASON, &progress);
        assert!(msg.starts_with("Paused: local model hit the thinking/timeout guard"));
        assert_eq!(msg.matches("crates/a/src/lib.rs").count(), 1);
        assert!(msg.contains("`cargo check -p a` - FAILED"));
        assert!(msg.contains("7 tool calls over 5 model steps"));

        let idle = render_pause_message("tool step limit reached", &TurnProgress::default());
        assert!(idle.contains("No files were modified."));
        assert!(idle.contains("No verification command was run."));
    }

    #[test]
    fn degraded_scout_answer_keeps_gathered_evidence() {
        let ans = degraded_scout_answer(
            "Ollama stream exceeded step guard timeout",
            &["read_file crates/a/src/lib.rs:10-60".to_string()],
            "The router lives in lib.rs",
        );
        assert!(ans.starts_with(DEGRADED_SCOUT_PREFIX));
        assert!(ans.contains("read_file crates/a/src/lib.rs:10-60"));
        assert!(ans.contains("The router lives in lib.rs"));
        assert!(is_guard_error("Ollama stream exceeded step guard timeout"));
        assert!(!is_guard_error("Ollama returned 500: boom"));
    }

    #[test]
    fn tail_chars_is_char_boundary_safe() {
        let s = "héllo wörld ✓✓✓";
        assert_eq!(tail_chars(s, 100), s);
        let cut = tail_chars(s, 3);
        assert!(cut.ends_with("✓✓✓"));
        assert!(cut.contains("earlier chars omitted"));
        assert_eq!(head_chars(s, 2), "hé");
    }

    #[test]
    fn hard_trim_elides_old_edit_payloads_and_earlier_turn_scaffolding() {
        let big = "x".repeat(5_000);
        let mut history = vec![
            Message::system("sys"),
            Message::user(format!(
                "old request\n\n<relevant_cached_symbols>\nfoo\n</relevant_cached_symbols>{EDIT_EXECUTION_SPEC}"
            )),
            Message::assistant(
                "",
                vec![call(
                    "c1",
                    "write_file",
                    serde_json::json!({"path": "a.rs", "content": big}),
                )],
            ),
            Message::tool_result("c1", "write_file", "ok"),
            Message::assistant("done", vec![]),
            Message::user(format!("current request{EDIT_EXECUTION_SPEC}")),
        ];
        for i in 0..5 {
            history.push(Message::assistant(
                "",
                vec![call(
                    &format!("r{i}"),
                    "edit_file",
                    serde_json::json!({"path": "b.rs", "target": "t", "replacement": big}),
                )],
            ));
            history.push(Message::tool_result(format!("r{i}"), "edit_file", "ok"));
        }
        let len_before = history.len();
        let before = estimate_history_tokens(&history);

        let changed = trim_context_hard(&mut history, 5);

        assert_eq!(history.len(), len_before, "must stay index-stable");
        assert!(changed >= 3);
        assert!(estimate_history_tokens(&history) < before);
        assert_eq!(history[1].content, "old request");
        // The current turn's request keeps its spec.
        assert!(history[5].content.contains("<execution_spec>"));
        let old_write = history[2].tool_calls[0].arguments["content"]
            .as_str()
            .unwrap();
        assert!(old_write.starts_with("[elided 5000 bytes"));
        assert_eq!(history[2].tool_calls[0].arguments["path"], "a.rs");
        // The most recent tool calls are left verbatim.
        let last_call = &history[len_before - 2].tool_calls[0];
        assert_eq!(
            last_call.arguments["replacement"].as_str().unwrap().len(),
            5_000
        );

        assert_eq!(strip_tagged_block("no tags here", "execution_spec"), None);
        assert_eq!(
            strip_tagged_block(
                "a\n<active_skill name=\"x\">\nbody\n</active_skill>\n\nb",
                "active_skill"
            )
            .as_deref(),
            Some("a\n\nb")
        );
    }

    #[test]
    fn unfinished_turn_keeps_completed_steps_and_closes_open_tool_calls() {
        let mut history = vec![
            Message::system("sys"),
            Message::user("fix a.rs and b.rs"),
            Message::assistant(
                "",
                vec![call("c1", "edit_file", serde_json::json!({"path": "a.rs"}))],
            ),
            Message::tool_result("c1", "edit_file", "Edited a.rs"),
            Message::assistant(
                "",
                vec![
                    call("c2", "edit_file", serde_json::json!({"path": "b.rs"})),
                    call("c3", "edit_file", serde_json::json!({"path": "c.rs"})),
                    call("c4", "bash", serde_json::json!({"command": "cargo check"})),
                ],
            ),
            Message::tool_result("c2", "edit_file", "ERROR: `target` snippet not found"),
            Message::tool_result("c3", "edit_file", "Edited c.rs"),
        ];

        let note = settle_unfinished_messages(&mut history, 1, "interrupted by the user").unwrap();

        // The request and both completed steps survive; the unanswered call gets a result.
        assert_eq!(history[1].content, "fix a.rs and b.rs");
        assert_eq!(history.len(), 8);
        assert_eq!(history[7].role, Role::Tool);
        assert_eq!(history[7].tool_call_id.as_deref(), Some("c4"));
        assert!(note.content.contains("interrupted by the user"));
        assert!(note.content.contains("a.rs, c.rs"));
        assert!(!note.content.contains("b.rs"));
        assert!(note.tool_calls.is_empty());

        // A trailing assistant message whose calls never ran is dropped.
        let mut history = vec![
            Message::system("sys"),
            Message::user("go"),
            Message::assistant(
                "",
                vec![call("c1", "read_file", serde_json::json!({"path": "a.rs"}))],
            ),
            Message::tool_result("c1", "read_file", "File: a.rs"),
            Message::assistant(
                "",
                vec![call("c2", "bash", serde_json::json!({"command": "ls"}))],
            ),
        ];
        let note = settle_unfinished_messages(&mut history, 1, "aborted by an error (boom)");
        assert_eq!(history.len(), 4);
        assert!(note.unwrap().content.contains("No files were modified"));

        // Nothing completed: the request is forgotten entirely.
        let mut history = vec![Message::system("sys"), Message::user("go")];
        assert!(settle_unfinished_messages(&mut history, 1, "interrupted by the user").is_none());
        assert_eq!(history.len(), 1);

        // A finished turn is left alone.
        let mut history = vec![
            Message::system("sys"),
            Message::user("go"),
            Message::assistant(
                "",
                vec![call("c1", "read_file", serde_json::json!({"path": "a.rs"}))],
            ),
            Message::tool_result("c1", "read_file", "File: a.rs"),
            Message::assistant("Done: nothing to change", vec![]),
        ];
        assert!(settle_unfinished_messages(&mut history, 1, "interrupted by the user").is_none());
        assert_eq!(history.len(), 5);
    }

    struct RecordingSink(std::sync::Mutex<Vec<TurnEvent>>);

    impl EventSink for RecordingSink {
        fn on_event(&self, event: TurnEvent) {
            self.0.lock().unwrap().push(event);
        }
    }

    #[test]
    fn plan_progress_sink_hides_json_but_reports_progress() {
        let rec = RecordingSink(std::sync::Mutex::new(Vec::new()));
        let sink = PlanProgressSink {
            inner: &rec,
            role_label: "Architect",
            chars: AtomicUsize::new(0),
        };
        sink.on_event(TurnEvent::ThinkingDelta("hmm".to_string()));
        for _ in 0..7 {
            sink.on_event(TurnEvent::ContentDelta("y".repeat(1_000)));
        }
        let events = rec.0.lock().unwrap();
        assert!(!events
            .iter()
            .any(|e| matches!(e, TurnEvent::ContentDelta(_))));
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, TurnEvent::ThinkingDelta(_)))
                .count(),
            1
        );
        let phases: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                TurnEvent::PhaseStarted { label } => Some(label.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(phases.len(), 2);
        assert!(phases[0].contains("Architect drafting plan (~3k chars"));
    }

    #[tokio::test]
    async fn ox_telemetry_jobs_run_in_order_off_the_turn_path_and_flush_on_finalize() {
        let tmp = std::env::temp_dir().join(format!(
            "devcode-router-telemetry-test-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let ox = OxRuntime::detect(&tmp, false).await;
        let orch = HybridOrchestrator::initialize(DevcodeConfig::default(), ox)
            .await
            .unwrap();

        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let queued_at = Instant::now();
        for i in 0..3u64 {
            let seen = std::sync::Arc::clone(&seen);
            orch.queue_ox_job(async move {
                // Later jobs are quicker, so only chaining keeps them in order.
                tokio::time::sleep(Duration::from_millis(60 - i * 25)).await;
                seen.lock().unwrap().push(i);
            });
        }
        assert!(
            queued_at.elapsed() < Duration::from_millis(40),
            "queueing must not wait for the jobs"
        );
        assert!(seen.lock().unwrap().is_empty());

        let _ = orch.finalize_session().await;
        assert_eq!(*seen.lock().unwrap(), vec![0, 1, 2]);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Minimal fake Ollama: answers each `/api/chat` request with the next scripted
    /// `(status, body)` and counts requests served.
    async fn serve_fake_ollama(
        script: Vec<(u16, String)>,
    ) -> (String, std::sync::Arc<AtomicUsize>) {
        let (url, served, _) = serve_recording_fake_ollama(script).await;
        (url, served)
    }

    /// [`serve_fake_ollama`] that also keeps each raw request, in the order served.
    async fn serve_recording_fake_ollama(
        script: Vec<(u16, String)>,
    ) -> (
        String,
        std::sync::Arc<AtomicUsize>,
        std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let served = std::sync::Arc::new(AtomicUsize::new(0));
        let counter = std::sync::Arc::clone(&served);
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = std::sync::Arc::clone(&requests);
        tokio::spawn(async move {
            for (status, body) in script {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 8192];
                while let Ok(n) = stream.read(&mut chunk).await {
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    let Some(head_end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
                        continue;
                    };
                    let head = String::from_utf8_lossy(&buf[..head_end]).to_ascii_lowercase();
                    let body_len = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    if buf.len() >= head_end + 4 + body_len {
                        break;
                    }
                }
                seen.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf).into_owned());
                counter.fetch_add(1, Ordering::SeqCst);
                let reply = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(reply.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        });
        (format!("http://{addr}"), served, requests)
    }

    /// A reply whose final frame carries Ollama's timing: 50 tokens generated in
    /// 1s after 2s of prompt reading.
    fn ollama_timed_reply(message: serde_json::Value) -> (u16, String) {
        let first = serde_json::json!({"model": "fake", "message": message, "done": false});
        let last = serde_json::json!({
            "model": "fake",
            "message": {"role": "assistant", "content": ""},
            "done": true,
            "done_reason": "stop",
            "prompt_eval_count": 100,
            "eval_count": 50,
            "eval_duration": 1_000_000_000u64,
            "prompt_eval_duration": 2_000_000_000u64
        });
        (200, format!("{first}\n{last}\n"))
    }

    fn ollama_reply(message: serde_json::Value) -> (u16, String) {
        let first = serde_json::json!({"model": "fake", "message": message, "done": false});
        let last = serde_json::json!({
            "model": "fake",
            "message": {"role": "assistant", "content": ""},
            "done": true,
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 5
        });
        (200, format!("{first}\n{last}\n"))
    }

    fn ollama_tool_call(name: &str, args: serde_json::Value) -> (u16, String) {
        ollama_reply(serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": args}}]
        }))
    }

    async fn orchestrator_against(base_url: &str, tag: &str) -> (HybridOrchestrator, PathBuf) {
        let tmp = std::env::temp_dir().join(format!("devcode-router-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let cfg = DevcodeConfig {
            ollama_base_url: base_url.to_string(),
            sandbox_bash: false,
            auto_worktree: false,
            auto_commit: false,
            local_max_thinking_chars: 100,
            ..DevcodeConfig::default()
        };
        let ox = OxRuntime::detect(&tmp, false).await;
        let orch = HybridOrchestrator::initialize(cfg, ox).await.unwrap();
        (orch, tmp)
    }

    fn tool_outputs(history: &[Message], name: &str) -> Vec<String> {
        history
            .iter()
            .filter(|m| m.role == Role::Tool && m.tool_name.as_deref() == Some(name))
            .map(|m| m.content.clone())
            .collect()
    }

    #[tokio::test]
    async fn builder_reruns_commands_after_an_edit_and_recovers_from_blips() {
        let echo = serde_json::json!({"command": "echo one"});
        let (url, served) = serve_fake_ollama(vec![
            // A transient provider error is retried instead of ending the turn.
            (500, "boom".to_string()),
            ollama_tool_call("bash", echo.clone()),
            // Same call, nothing changed: short-circuited.
            ollama_tool_call("bash", echo.clone()),
            ollama_tool_call(
                "write_file",
                serde_json::json!({"path": "b.txt", "content": "hi\n"}),
            ),
            // Same call after a mutation: must really run again.
            ollama_tool_call("bash", echo),
            // No tool call and no answer is not a final answer.
            ollama_reply(serde_json::json!({
                "role": "assistant", "content": "", "thinking": "let me think"
            })),
            ollama_reply(serde_json::json!({"role": "assistant", "content": "Done: wrote b.txt"})),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "loop").await;

        let report = orch.run_turn("write b.txt").await.unwrap();

        assert_eq!(report.answer, "Done: wrote b.txt");
        assert_eq!(served.load(Ordering::SeqCst), 7);
        assert!(tmp.join("b.txt").exists());
        let bash = tool_outputs(&orch.history, "bash");
        assert_eq!(bash.len(), 3);
        assert!(bash[0].contains("exit_code: 0"), "{}", bash[0]);
        assert!(bash[1].contains("Already ran this exact"), "{}", bash[1]);
        assert!(bash[2].contains("exit_code: 0"), "{}", bash[2]);
        assert!(orch
            .history
            .iter()
            .any(|m| m.content == EMPTY_RESPONSE_CORRECTION));
        assert!(!orch.history.iter().any(|m| m.content == "let me think"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn guard_exhaustion_pauses_with_a_deterministic_summary_and_no_extra_model_call() {
        let runaway = || {
            ollama_reply(serde_json::json!({
                "role": "assistant", "content": "", "thinking": "z".repeat(400)
            }))
        };
        let (url, served) = serve_fake_ollama(vec![
            ollama_tool_call(
                "write_file",
                serde_json::json!({"path": "c.txt", "content": "x\n"}),
            ),
            runaway(),
            runaway(),
            runaway(),
            // Would be consumed by a summary call if one were still made.
            ollama_reply(serde_json::json!({"role": "assistant", "content": "summary"})),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "guard").await;

        let report = orch.run_turn("write c.txt").await.unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 4);
        assert!(
            report
                .answer
                .starts_with("Paused: local model hit the thinking/timeout guard"),
            "{}",
            report.answer
        );
        assert!(report.answer.contains("`c.txt`"));
        let last = orch.history.last().unwrap();
        assert_eq!(last.role, Role::Assistant);
        assert_eq!(last.content, report.answer);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn failed_turn_without_progress_leaves_no_dangling_request() {
        let (url, served) = serve_fake_ollama(vec![
            (500, "boom".to_string()),
            (500, "boom".to_string()),
            (500, "boom".to_string()),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "err").await;
        let before = orch.history.len();

        let err = orch.run_turn("fix the thing").await.unwrap_err();

        assert!(format!("{err:#}").contains("500"));
        assert_eq!(served.load(Ordering::SeqCst), 3);
        assert_eq!(orch.history.len(), before);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn brief_targets_are_parsed_from_the_spellings_models_use() {
        let target = |path: &str, start, end| BriefTarget {
            path: path.to_string(),
            start,
            end,
        };
        let brief =
            "Root cause: `parse` drops the last byte (see https://example.com/a.rs:9 and v1.5).\n\
Edit targets:\n\
- `crates/core/src/a.rs:10-40` - parse - off by one\n\
- **src/b.rs:7** - limit - wrong constant\n\
* `src/c.rs` lines 3-9: rename\n\
1. src/d.rs (line 12) - helper\n\
- ./src/e.rs:88:13 - panics here\n\
- src/f.rs: lines 20 to 25 - caller\n\
- `src/g.rs:L5-L8`, src/h.rs:30\u{2013}32.\n\
- crates/core/src/a.rs:10-40 again\n\
Verify: cargo test -p core";
        assert_eq!(
            parse_brief_targets(brief),
            vec![
                target("crates/core/src/a.rs", 10, 40),
                target("src/b.rs", 7, 7),
                target("src/c.rs", 3, 9),
                target("src/d.rs", 12, 12),
                target("./src/e.rs", 88, 88),
                target("src/f.rs", 20, 25),
                target("src/g.rs", 5, 8),
                target("src/h.rs", 30, 32),
            ]
        );
        assert!(parse_brief_targets("Verify: cargo test -p core, e.g. 3 lines").is_empty());
    }

    #[test]
    fn brief_windows_attach_numbered_text_from_inside_the_repo_only() {
        let root = std::env::temp_dir().join(format!("devcode-brief-win-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let repo = root.join("repo");
        std::fs::create_dir_all(repo.join("src")).unwrap();
        let numbered = |n: usize| (1..=n).map(|i| format!("line {i}\n")).collect::<String>();
        std::fs::write(repo.join("src/a.rs"), numbered(60)).unwrap();
        std::fs::write(repo.join("src/big.rs"), numbered(900)).unwrap();
        std::fs::write(root.join("outside.rs"), numbered(20)).unwrap();

        let brief = format!(
            "Edit targets:\n- src/a.rs:20-22 - f - wrong\n- `./src/a.rs` lines 28-30: caller\n\
- src/a.rs:58 - tail\n- ../outside.rs:1-5 - escape\n- {}:2 - absolute escape\n- src/missing.rs:1-9 - gone",
            root.join("outside.rs").display()
        );
        let text = brief_target_windows(&repo, &brief).unwrap();
        assert!(text.starts_with(BRIEF_WINDOWS_HEADING), "{text}");
        // Two nearby targets, each widened by 8 lines, are one window.
        assert!(
            text.contains("=== src/a.rs lines 12-38 (of 60) ===\n  12 | line 12\n"),
            "{text}"
        );
        assert!(
            text.contains(
                "  38 | line 38\n\n=== src/a.rs lines 50-60 (of 60) ===\n  50 | line 50\n"
            ),
            "{text}"
        );
        assert!(text.trim_end().ends_with("  60 | line 60"), "{text}");
        assert!(
            !text.contains("outside.rs") && !text.contains("missing.rs"),
            "{text}"
        );

        // One oversized window is clipped, and the total stays under its budget.
        std::fs::write(repo.join("src/c.rs"), numbered(20)).unwrap();
        let wide = brief_target_windows(
            &repo,
            "src/big.rs:100-400\nsrc/big.rs:500-800\nsrc/big.rs:850-900\nsrc/a.rs:1-60\nsrc/c.rs:1-3",
        )
        .unwrap();
        assert!(
            wide.contains("=== src/big.rs lines 92-211 (of 900) ==="),
            "{wide}"
        );
        assert!(
            wide.contains("... (lines 212-408 not shown; tell the worker to read them)"),
            "{wide}"
        );
        assert!(
            wide.contains("=== src/a.rs lines 1-21 (of 60) ==="),
            "{wide}"
        );
        let attached = wide.lines().filter(|l| l.contains(" | line ")).count();
        assert_eq!(attached, 320, "{wide}");
        assert!(
            wide.contains(
                "Not attached (size budget), tell the worker to read first: src/c.rs:1-11"
            ),
            "{wide}"
        );

        assert!(brief_target_windows(&repo, "Root cause: nothing names a file.").is_none());
        assert!(brief_target_windows(&repo, "- ../outside.rs:1-5").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn swarm_brief_request_is_short_and_says_when_the_command_already_ran() {
        let plain = swarm_brief_request("fix the failing test", false);
        assert!(plain.contains("fix the failing test"));
        assert!(plain.contains("Do not quote file contents"));
        assert!(plain.contains("<repo-relative path>:<first line>-<last line>"));
        assert!(!plain.contains("already_run") && !plain.contains("## Evidence"));
        let seeded = swarm_brief_request("fix the failing test", true);
        assert!(seeded.contains("Do not run it again before reading"));

        let long = format!("{}{}", "a".repeat(6_000), "z".repeat(6_000));
        let clipped = clip_middle(&long, 8_000);
        assert!(clipped.starts_with("aaa") && clipped.ends_with("zzz"));
        assert!(clipped.contains("[4000 chars cut]"));
        assert_eq!(clip_middle("short", 8_000), "short");
    }

    /// The text of every message in a recorded `/api/chat` request, in order.
    fn request_messages(raw: &str) -> Vec<(String, String)> {
        let body = raw.split_once("\r\n\r\n").map_or("", |(_, body)| body);
        let json: serde_json::Value = serde_json::from_str(body).unwrap();
        json["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| {
                (
                    m["role"].as_str().unwrap_or_default().to_string(),
                    m["content"].as_str().unwrap_or_default().to_string(),
                )
            })
            .collect()
    }

    #[tokio::test]
    async fn swarm_scout_is_seeded_and_gets_the_target_text_attached() {
        let (url, served, requests) = serve_recording_fake_ollama(vec![
            ollama_tool_call(
                "read_file",
                serde_json::json!({"path": "src/lib.rs", "start_line": 1, "end_line": 30}),
            ),
            ollama_reply(serde_json::json!({
                "role": "assistant",
                "content": "Root cause: `limit` is off by one.\nEdit targets:\n- src/lib.rs:12-13 - limit - returns 9, must return 10\nVerify: cargo test"
            })),
        ])
        .await;
        let (orch, tmp) = orchestrator_against(&url, "swarm-scout-seed").await;
        std::fs::create_dir_all(tmp.join("src")).unwrap();
        let source: String = (1..=30).map(|i| format!("// row {i}\n")).collect();
        std::fs::write(tmp.join("src/lib.rs"), source).unwrap();

        let brief = orch
            .run_swarm_scout(
                "the tests fail, fix them",
                Some("$ cargo test\nthread 'limit_is_ten' panicked at src/lib.rs:12:5"),
                &NoopEventSink,
            )
            .await
            .unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 2);
        assert!(
            brief.starts_with("Root cause: `limit` is off by one."),
            "{brief}"
        );
        assert!(brief.contains(BRIEF_WINDOWS_HEADING), "{brief}");
        assert!(
            brief.contains("=== src/lib.rs lines 4-21 (of 30) ===\n   4 | // row 4\n"),
            "{brief}"
        );

        let first = request_messages(&requests.lock().unwrap()[0]);
        let (role, question) = first.last().unwrap();
        assert_eq!(role, "user");
        let seed_at = question.find("<already_run>\n$ cargo test").unwrap();
        let task_at = question.find("the tests fail, fix them").unwrap();
        assert!(seed_at < task_at, "{question}");
        assert!(
            question.contains("Do not run it again before reading"),
            "{question}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn scout_step_limit_forces_the_short_brief_and_leaves_the_standalone_scout_alone() {
        let read = |start: usize| {
            ollama_tool_call(
                "read_file",
                serde_json::json!({"path": "a.txt", "start_line": start, "end_line": start}),
            )
        };
        let answer = || {
            ollama_reply(serde_json::json!({"role": "assistant", "content": "Root cause: found."}))
        };
        let (url, served, requests) = serve_recording_fake_ollama(vec![
            read(1),
            read(2),
            read(3),
            answer(),
            // Standalone Scout: same script, no limit reached, no brief wording.
            read(1),
            answer(),
        ])
        .await;
        let (orch, tmp) = orchestrator_against(&url, "scout-steps").await;
        std::fs::write(tmp.join("a.txt"), "one\ntwo\nthree\n").unwrap();

        let call = ScoutCall {
            seed: None,
            max_steps: Some(3),
            synthesis_request: Some(SWARM_BRIEF_SHAPE),
        };
        let (brief, _, _) = orch
            .run_scout_call(
                &swarm_brief_request("why", false),
                &[],
                &call,
                &NoopEventSink,
            )
            .await
            .unwrap();
        assert_eq!(brief, "Root cause: found.");
        assert_eq!(served.load(Ordering::SeqCst), 4);
        {
            let seen = requests.lock().unwrap();
            let forced: serde_json::Value =
                serde_json::from_str(seen[3].split_once("\r\n\r\n").unwrap().1).unwrap();
            assert!(
                forced["tools"].as_array().is_none_or(Vec::is_empty),
                "{forced}"
            );
            let (role, last) = request_messages(&seen[3]).pop().unwrap();
            assert_eq!(role, "user");
            assert!(last.contains("no more tool calls"), "{last}");
            assert!(last.contains("Do not quote file contents"), "{last}");
        }

        let plain = orch.run_scout("where is a.txt read?").await.unwrap();
        assert_eq!(plain, "Root cause: found.");
        let seen = requests.lock().unwrap();
        let (_, question) = request_messages(&seen[4])
            .into_iter()
            .find(|(role, _)| role == "user")
            .unwrap();
        assert!(question.starts_with("where is a.txt read?"), "{question}");
        assert!(
            !question.contains("already_run") && !question.contains("Edit targets:"),
            "{question}"
        );
        assert!(SWARM_SCOUT_MAX_STEPS < DevcodeConfig::default().scout_max_steps);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    fn swarm_plan_reply(plan: serde_json::Value) -> (u16, String) {
        ollama_reply(serde_json::json!({"role": "assistant", "content": plan.to_string()}))
    }

    #[tokio::test]
    async fn swarm_fix_round_reruns_a_failed_final_command_the_fix_plan_left_out() {
        let done = || ollama_reply(serde_json::json!({"role": "assistant", "content": "Done."}));
        let (url, served) = serve_fake_ollama(vec![
            // Scout brief (nothing in the empty repo matches the task).
            ollama_reply(serde_json::json!({"role": "assistant", "content": "## Answer\nEmpty repo."})),
            swarm_plan_reply(serde_json::json!({
                "summary": "write a.txt",
                "work_orders": [{"title": "write a", "files": ["./a.txt"], "instructions": "write a.txt"}],
                // Not a build/test command the bash tool knows, and it exits 1.
                "final_verify": "test -f marker.txt"
            })),
            ollama_tool_call("write_file", serde_json::json!({"path": "a.txt", "content": "a\n"})),
            done(),
            // The fix plan names no final command.
            swarm_plan_reply(serde_json::json!({
                "work_orders": [{"title": "write marker", "files": ["marker.txt"], "instructions": "write marker.txt"}]
            })),
            ollama_tool_call("write_file", serde_json::json!({"path": "marker.txt", "content": "m\n"})),
            done(),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-verify").await;

        let report = orch.run_turn("/swarm write a.txt").await.unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 7, "{}", report.answer);
        assert!(
            report
                .answer
                .contains("Verification: `test -f marker.txt` FAILED after the first pass."),
            "{}",
            report.answer
        );
        assert!(report.answer.contains("Fix round 1:"), "{}", report.answer);
        assert!(
            report
                .answer
                .trim_end()
                .lines()
                .any(|l| l == "Verification: `test -f marker.txt` passed."),
            "{}",
            report.answer
        );
        assert!(tmp.join("marker.txt").exists());
        assert!(orch.swarm_flight().is_none());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn swarm_reports_failed_workers_and_an_unusable_plan_instead_of_success() {
        let (url, served) = serve_fake_ollama(vec![
            ollama_reply(
                serde_json::json!({"role": "assistant", "content": "## Answer\nEmpty repo."}),
            ),
            // Orchestrator down: the task runs as one work order.
            (500, "boom".to_string()),
            // The coding model is not installed: no retries.
            (404, "{\"error\":\"model 'x' not found\"}".to_string()),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-failed").await;
        orch.config.swarm_max_rounds = 0;

        let report = orch.run_turn("/swarm write a.txt").await.unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 3, "{}", report.answer);
        assert!(
            report.answer.contains("Orchestrator failed ("),
            "{}",
            report.answer
        );
        assert!(
            report.answer.contains("is not installed"),
            "{}",
            report.answer
        );
        assert!(
            report
                .answer
                .contains("INCOMPLETE: 1 of 1 work order failed."),
            "{}",
            report.answer
        );
        assert!(!report.answer.contains("passed"), "{}", report.answer);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn a_swarm_worker_stopped_at_its_deadline_keeps_its_transcript() {
        let (url, _served) = serve_fake_ollama(vec![
            ollama_tool_call(
                "write_file",
                serde_json::json!({"path": "w.txt", "content": "w\n"}),
            ),
            ollama_tool_call("bash", serde_json::json!({"command": "sleep 30"})),
        ])
        .await;
        let (orch, tmp) = orchestrator_against(&url, "swarm-deadline").await;
        *orch.swarm_flight() = Some(SwarmInFlight::default());

        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let result = orch
            .run_swarm_worker(
                0,
                "sys",
                "write w.txt".to_string(),
                &[],
                deadline,
                &NoopEventSink,
            )
            .await;

        assert!(result.failed);
        assert!(result
            .status
            .starts_with("FAILED: stopped at the worker time limit"));
        assert!(result.usage.output_tokens > 0);
        assert!(result
            .transcript
            .iter()
            .any(|(m, _)| m.tool_calls.iter().any(|tc| tc.name == "write_file")));
        assert_eq!(
            orch.swarm_flight().as_ref().unwrap().edited,
            vec!["w.txt".to_string()]
        );
        assert!(tmp.join("w.txt").exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn interrupting_a_swarm_turn_leaves_a_note_naming_the_edited_files() {
        let (url, _served) = serve_fake_ollama(vec![
            ollama_reply(
                serde_json::json!({"role": "assistant", "content": "## Answer\nEmpty repo."}),
            ),
            swarm_plan_reply(serde_json::json!({
                "work_orders": [{"title": "write i", "files": ["i.txt"], "instructions": "write i.txt"}]
            })),
            ollama_tool_call(
                "write_file",
                serde_json::json!({"path": "i.txt", "content": "i\n"}),
            ),
            ollama_tool_call("bash", serde_json::json!({"command": "sleep 30"})),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-interrupt").await;
        let checkpoint = orch.history_checkpoint();

        // What the CLI does on Esc: drop the turn future, then settle history.
        let cut =
            tokio::time::timeout(Duration::from_secs(4), orch.run_turn("/swarm write i.txt")).await;
        assert!(cut.is_err());
        assert!(tmp.join("i.txt").exists());
        orch.rollback_interrupted_turn(checkpoint);

        assert_eq!(orch.history.len(), checkpoint + 2);
        assert_eq!(orch.history[checkpoint].content, "/swarm write i.txt");
        let note = &orch.history[checkpoint + 1].content;
        assert!(note.contains("Swarm turn interrupted"), "{note}");
        assert!(note.contains("Files modified: i.txt"), "{note}");
        assert!(orch.swarm_flight().is_none());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn a_missing_model_fails_at_once_with_a_setup_hint() {
        let (url, served) = serve_fake_ollama(vec![
            (404, "{\"error\":\"model 'x' not found\"}".to_string()),
            (404, "{\"error\":\"model 'x' not found\"}".to_string()),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "missing-model").await;

        let err = orch.run_turn("fix the thing").await.unwrap_err();

        let text = format!("{err:#}");
        assert!(text.contains("is not installed"), "{text}");
        assert!(text.contains("ollama pull"), "{text}");
        assert_eq!(served.load(Ordering::SeqCst), 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn order_snapshot_numbers_lines_like_read_file_and_names_what_it_left_out() {
        let tmp = std::env::temp_dir().join(format!("devcode-router-snap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("src")).unwrap();
        std::fs::write(tmp.join("src/a.rs"), "fn a() {}\n\nfn b() {}\n").unwrap();
        let long: String = (1..=450).map(|n| format!("line {n}\n")).collect();
        std::fs::write(tmp.join("long.txt"), long).unwrap();
        std::fs::write(tmp.join("bin.dat"), [0xff_u8, 0xfe, 0x00, 0x80]).unwrap();

        let files: Vec<String> = ["src/a.rs", "long.txt", "new.rs", "bin.dat", "../out.rs"]
            .iter()
            .map(|f| (*f).to_string())
            .collect();
        let snap = snapshot_order_files(&tmp, &files).unwrap();

        assert_eq!(snap.shown, vec!["src/a.rs", "long.txt"]);
        let tools = ToolExecutor::new(tmp.clone(), OxRuntime::detect(&tmp, false).await, false);
        let read = tools
            .execute(&call(
                "r",
                "read_file",
                serde_json::json!({"path": "src/a.rs"}),
            ))
            .await;
        assert!(snap.text.contains(read.output.trim_end()), "{}", snap.text);
        assert!(snap.text.contains("File: long.txt (lines 1-400 of 450)"));
        assert!(snap.text.contains(" 400 | line 400\n"));
        assert!(!snap.text.contains(" 401 | "));
        assert!(snap.text.contains("long.txt (from line 401)"));
        assert!(snap.text.contains("`read_file` before editing: bin.dat\n"));
        assert!(snap.text.contains("nothing to read: new.rs\n"));
        assert!(!snap.text.contains("out.rs"));

        // Three files of ~15k chars: the third is past the total budget.
        let wide: String = (1..=150).map(|_| format!("{}\n", "x".repeat(92))).collect();
        let names: Vec<String> = (1..=3).map(|n| format!("w{n}.txt")).collect();
        for name in &names {
            std::fs::write(tmp.join(name), &wide).unwrap();
        }
        let snap = snapshot_order_files(&tmp, &names).unwrap();
        assert_eq!(snap.shown, vec!["w1.txt", "w2.txt"]);
        assert!(snap.text.len() <= SNAPSHOT_TOTAL_CHARS + 600);
        assert!(snap.text.contains("`read_file` before editing: w3.txt\n"));

        assert!(snapshot_order_files(&tmp, &[]).is_none());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn work_order_tells_the_worker_to_batch_edits_check_and_report_in_two_lines() {
        let order = WorkOrder {
            title: "one".into(),
            files: vec!["a.rs".into()],
            instructions: "rename a to b".into(),
            verify: "cargo check".into(),
            ..WorkOrder::default()
        };
        let titles = ["one".to_string()];

        let alone = order.render(0, &titles, "goal", true, Some("CONTENTS\n"));
        let at = |needle: &str| {
            alone
                .find(needle)
                .unwrap_or_else(|| panic!("{needle}: {alone}"))
        };
        assert!(at("rename a to b") < at("CONTENTS"));
        assert!(at("CONTENTS") < at("in ONE response"));
        assert!(alone.contains("Check your work with: `cargo check`"));
        assert!(alone.contains("at most two short lines"));

        // With other workers running, the check is a re-read, not the build.
        let parallel = order.render(0, &titles, "goal", false, None);
        assert!(parallel.contains("Do not run the build or tests"));
        assert!(parallel.contains("re-reading the changed lines"));
        assert!(!parallel.contains("cargo check"));
    }

    #[test]
    fn swarm_models_line_reports_each_role_that_has_data() {
        let call = TokenUsage {
            input_tokens: 100,
            output_tokens: 50,
            generation_ms: 1_000,
            prompt_ms: 2_000,
            load_ms: 0,
        };
        let mut workers = TokenUsage::default();
        workers.accumulate(&call);
        workers.accumulate(&call);
        let none = TokenUsage::default();

        assert_eq!(
            swarm_models_line(&call, &workers, 2, &none).as_deref(),
            Some("Models: orchestrator 50 tok @ 50 tok/s, prompt 2.0s · workers (2 calls) 100 tok @ 50 tok/s, prompt 4.0s")
        );
        assert_eq!(
            swarm_models_line(&none, &none, 0, &call).as_deref(),
            Some("Models: scout 50 tok @ 50 tok/s, prompt 2.0s")
        );
        assert_eq!(swarm_models_line(&none, &none, 3, &none), None);
    }

    #[tokio::test]
    async fn swarm_hands_workers_current_files_and_reports_what_the_models_did() {
        let (url, served, requests) = serve_recording_fake_ollama(vec![
            ollama_timed_reply(serde_json::json!({"role": "assistant", "content": "## Answer\na.txt holds one line."})),
            ollama_timed_reply(serde_json::json!({"role": "assistant", "content": serde_json::json!({
                "summary": "two passes over a.txt",
                "work_orders": [
                    {"title": "first", "files": ["a.txt"], "instructions": "replace before with after"},
                    {"title": "second", "files": ["a.txt"], "depends_on": [1], "instructions": "nothing left"}
                ]
            }).to_string()})),
            // No read_file first: the contents came with the order.
            ollama_timed_reply(serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "edit_file", "arguments": {
                    "path": "a.txt", "target": "before", "replacement": "after"
                }}}]
            })),
            ollama_timed_reply(serde_json::json!({"role": "assistant", "content": "Replaced before with after in a.txt.\nRe-read line 1: ok."})),
            ollama_timed_reply(serde_json::json!({"role": "assistant", "content": "Nothing to change.\nNo check needed."})),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-snapshot").await;
        orch.config.swarm_scout = true;
        std::fs::write(tmp.join("a.txt"), "before\n").unwrap();

        let report = orch.run_turn("/swarm update a.txt").await.unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 5, "{}", report.answer);
        assert_eq!(
            std::fs::read_to_string(tmp.join("a.txt")).unwrap(),
            "after\n"
        );
        let requests = requests.lock().unwrap();
        assert!(requests[2].contains("   1 | before"), "{}", requests[2]);
        // The second order waited for the first and is shown the file as it left it.
        assert!(requests[4].contains("   1 | after"), "{}", requests[4]);
        assert!(!requests[4].contains("   1 | before"), "{}", requests[4]);
        assert!(
            report
                .answer
                .contains("1. first - Replaced before with after in a.txt. Re-read line 1: ok."),
            "{}",
            report.answer
        );
        let last = report.answer.lines().last().unwrap();
        assert_eq!(
            last,
            "Models: orchestrator 50 tok @ 50 tok/s, prompt 2.0s · workers (3 calls) 150 tok @ 50 tok/s, prompt 6.0s · scout 50 tok @ 50 tok/s, prompt 2.0s"
        );
        assert_eq!(
            report.usage,
            TokenUsage {
                input_tokens: 500,
                output_tokens: 250,
                generation_ms: 5_000,
                prompt_ms: 10_000,
                load_ms: 0,
            }
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn builder_turn_total_and_step_events_keep_model_timing() {
        let (url, _served) = serve_fake_ollama(vec![
            ollama_timed_reply(serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "write_file", "arguments": {
                    "path": "t.txt", "content": "t\n"
                }}}]
            })),
            ollama_timed_reply(
                serde_json::json!({"role": "assistant", "content": "Done: wrote t.txt"}),
            ),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "timing").await;
        let events = UsageTapSink::new(&NoopEventSink);

        let report = orch
            .run_turn_with_sink("write t.txt", &events)
            .await
            .unwrap();

        assert_eq!(report.usage.output_tokens, 100);
        assert_eq!(report.usage.generation_ms, 2_000);
        assert_eq!(report.usage.prompt_ms, 4_000);
        assert_eq!(events.total(), report.usage);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn evidence_helpers_find_test_bodies_and_what_they_call() {
        let rust = "pub fn limit() -> usize {\n    9\n}\n\n// fn limit_is_ten is below\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn limit_is_ten() {\n        let got = limit();\n        assert_eq!(got, 10, \"{}\", describe_limit(got).to_string());\n    }\n\n    fn limit_is_ten_helper();\n}\n";
        let lines: Vec<&str> = rust.lines().collect();
        assert_eq!(find_fn_definition(rust, "limit"), Some(1));
        assert_eq!(find_fn_definition(rust, "limit_is_ten"), Some(11));
        assert_eq!(find_fn_definition(rust, "limit_is"), None);
        // The attribute comes along; the body ends at its closing brace.
        assert_eq!(fn_body_range(&lines, 11, 80), (10, 14));
        assert_eq!(fn_body_range(&lines, 11, 2), (10, 12));
        assert_eq!(fn_body_range(&lines, 16, 80), (16, 16));
        assert_eq!(
            called_identifiers(&lines[9..14]),
            vec!["limit_is_ten", "limit", "describe_limit"]
        );

        let python = "import pytest\n\n@pytest.mark.slow\ndef test_total():\n    assert total([1]) == 1\n\n    # still inside\n    check()\n\ndef other():\n    pass\n";
        let lines: Vec<&str> = python.lines().collect();
        assert_eq!(find_fn_definition(python, "test_total"), Some(4));
        assert_eq!(fn_body_range(&lines, 4, 80), (3, 8));

        let failure = evidence::FailureEvidence {
            excerpt: "exit_code: 101\nthread 'tests::limit_is_ten' panicked at src/calc.rs:5:9:\nparseConfig returned max_rows = 9".to_string(),
            ..Default::default()
        };
        assert_eq!(
            evidence_query(
                "`cargo test` is failing in read_limit, find the bug",
                &failure,
                &["limit_is_ten".to_string()],
                &["limit".to_string()],
            ),
            "limit_is_ten limit read_limit parseConfig max_rows"
        );

        let text: String = (1..=30).map(|i| format!("row {i}\n")).collect();
        assert_eq!(
            window_blocks("a.rs", &text, &[(20, 22), (3, 4), (5, 6), (29, 99)]).unwrap(),
            "\n=== a.rs lines 3-6 (of 30) ===\n   3 | row 3\n   4 | row 4\n   5 | row 5\n   6 | row 6\n\n=== a.rs lines 20-22 (of 30) ===\n  20 | row 20\n  21 | row 21\n  22 | row 22\n\n=== a.rs lines 29-30 (of 30) ===\n  29 | row 29\n  30 | row 30\n"
        );
        assert_eq!(window_blocks("a.rs", &text, &[]), None);
        assert_eq!(
            target_line_path("- src/a.rs (12L — L3 fn x)"),
            Some("src/a.rs")
        );
    }

    /// An executable `name` in `dir` that prints `output` and exits with `code`. A
    /// child process writes it, so no thread of this test binary ever holds the file
    /// open for writing while another one forks (which fails an exec with ETXTBSY).
    #[cfg(unix)]
    fn write_fake_command(dir: &std::path::Path, name: &str, output: &str, code: i32) {
        std::fs::write(dir.join(format!("{name}.out")), output).unwrap();
        let body = format!("#!/bin/sh\ntouch {name}.ran\ncat {name}.out\nexit {code}\n");
        let status = std::process::Command::new("sh")
            .arg("-c")
            .arg("printf '%s' \"$1\" > \"$2\" && chmod +x \"$2\"")
            .arg("sh")
            .arg(body)
            .arg(dir.join(name))
            .status()
            .unwrap();
        assert!(status.success());
    }

    /// A 500-line file whose only test fails at line 495, in the shape cargo prints it.
    #[cfg(unix)]
    fn write_failing_calc_repo(tmp: &std::path::Path) -> &'static str {
        std::fs::create_dir_all(tmp.join("src")).unwrap();
        let mut source = String::from("pub fn limit() -> usize {\n    9\n}\n");
        for row in 4..=489 {
            source.push_str(&format!("// filler row {row}\n"));
        }
        source.push_str("#[cfg(test)]\nmod tests {\n    #[test]\n    fn limit_is_ten() {\n        let got = super::limit();\n        assert_eq!(got, 10);\n    }\n}\n// tail 498\n// tail 499\n// tail 500\n");
        assert_eq!(source.lines().count(), 500);
        std::fs::write(tmp.join("src/calc.rs"), source).unwrap();
        "running 1 test\ntest tests::limit_is_ten ... FAILED\n\nfailures:\n\n---- tests::limit_is_ten stdout ----\nthread 'tests::limit_is_ten' panicked at src/calc.rs:495:9:\nassertion `left == right` failed\n  left: 9\n right: 10\n\nfailures:\n    tests::limit_is_ten\n\ntest result: FAILED. 0 passed; 1 failed; 0 ignored\n"
    }

    fn swarm_plan_and_idle_worker() -> Vec<(u16, String)> {
        vec![
            ollama_reply(
                serde_json::json!({"role": "assistant", "content": serde_json::json!({
                "summary": "limit returns 9",
                "work_orders": [{"title": "fix limit", "files": ["src/calc.rs"], "instructions": "return 10"}]
            }).to_string()}),
            ),
            ollama_reply(
                serde_json::json!({"role": "assistant", "content": "Nothing to change.\nNo check needed."}),
            ),
        ]
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn swarm_bug_hunt_reads_the_failure_itself_and_skips_the_scout() {
        let (url, served, requests) =
            serve_recording_fake_ollama(swarm_plan_and_idle_worker()).await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-direct").await;
        let output = write_failing_calc_repo(&tmp);
        write_fake_command(&tmp, "pytest", output, 101);

        let report = orch
            .run_turn("/swarm `./pytest` is failing, find the bug and fix it")
            .await
            .unwrap();

        // The orchestrator and one worker: no research-model call.
        assert_eq!(served.load(Ordering::SeqCst), 2, "{}", report.answer);
        let requests = requests.lock().unwrap();
        let (_, plan_prompt) = request_messages(&requests[0]).pop().unwrap();
        assert!(
            plan_prompt.contains("You are the orchestrator"),
            "{plan_prompt}"
        );
        assert!(
            plan_prompt.contains("Gathered by devcode, not by a model: it ran `./pytest`"),
            "{plan_prompt}"
        );
        assert!(
            plan_prompt.contains("$ ./pytest\n")
                && plan_prompt.contains("panicked at src/calc.rs:495:9:"),
            "{plan_prompt}"
        );
        assert!(!plan_prompt.contains("running 1 test"), "{plan_prompt}");
        assert!(
            plan_prompt.contains("- src/calc.rs: failure at line 495; test `limit_is_ten` at line 493; `limit`, called by a failing test, at line 1"),
            "{plan_prompt}"
        );
        // The function under test, then the failure site merged with the test body.
        assert!(
            plan_prompt.contains("=== src/calc.rs lines 1-3 (of 500) ===\n   1 | pub fn limit() -> usize {\n   2 |     9\n"),
            "{plan_prompt}"
        );
        assert!(
            plan_prompt
                .contains("=== src/calc.rs lines 483-500 (of 500) ===\n 483 | // filler row 483\n"),
            "{plan_prompt}"
        );
        assert!(
            plan_prompt.contains(" 495 |         assert_eq!(got, 10);\n"),
            "{plan_prompt}"
        );
        assert!(!plan_prompt.contains("// filler row 200"), "{plan_prompt}");
        assert!(
            report.answer.starts_with(
                "Evidence: devcode ran `./pytest` and read the code it points at (no Scout).\n"
            ),
            "{}",
            report.answer
        );
        assert!(
            report.answer.contains("\nTiming: evidence "),
            "{}",
            report.answer
        );
        assert!(!report.answer.contains("scout "), "{}", report.answer);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn swarm_bug_hunt_without_a_usable_failure_seeds_the_scout() {
        let cases = [
            (
                "pass",
                "all 3 tests passed\n",
                0,
                "PASSED",
                "the Scout (`./pytest` passed when devcode ran it)",
            ),
            (
                "vague",
                "something went wrong\n",
                1,
                "something went wrong",
                "the Scout, starting from the output of `./pytest`",
            ),
        ];
        for (tag, output, code, seeded_with, source) in cases {
            let mut script = vec![ollama_reply(serde_json::json!({
                "role": "assistant",
                "content": "Root cause: unknown.\nVerify: ./pytest"
            }))];
            script.extend(swarm_plan_and_idle_worker());
            let (url, served, requests) = serve_recording_fake_ollama(script).await;
            let (mut orch, tmp) = orchestrator_against(&url, &format!("swarm-seeded-{tag}")).await;
            write_failing_calc_repo(&tmp);
            write_fake_command(&tmp, "pytest", output, code);

            let report = orch
                .run_turn("/swarm `./pytest` is failing, find the bug and fix it")
                .await
                .unwrap();

            assert_eq!(served.load(Ordering::SeqCst), 3, "{}", report.answer);
            let requests = requests.lock().unwrap();
            let (_, question) = request_messages(&requests[0]).pop().unwrap();
            assert!(
                question.contains("<already_run>\n$ ./pytest\n"),
                "{question}"
            );
            assert!(question.contains(seeded_with), "{question}");
            let (_, plan_prompt) = request_messages(&requests[1]).pop().unwrap();
            assert!(
                plan_prompt.contains("Root cause: unknown."),
                "{plan_prompt}"
            );
            assert!(
                report.answer.starts_with(&format!("Evidence: {source}.\n")),
                "{}",
                report.answer
            );
            assert!(
                report.answer.contains("\nTiming: command "),
                "{}",
                report.answer
            );
            assert!(report.answer.contains(" · scout "), "{}", report.answer);

            let _ = std::fs::remove_dir_all(&tmp);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn swarm_direct_evidence_off_leaves_the_bug_hunt_to_the_scout() {
        let mut script = vec![ollama_reply(serde_json::json!({
            "role": "assistant",
            "content": "Root cause: `limit` returns 9.\nEdit targets:\n- src/calc.rs:1-3 - limit\nVerify: ./pytest"
        }))];
        script.extend(swarm_plan_and_idle_worker());
        let (url, served, requests) = serve_recording_fake_ollama(script).await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-direct-off").await;
        orch.config.swarm_direct_evidence = false;
        let output = write_failing_calc_repo(&tmp);
        write_fake_command(&tmp, "pytest", output, 101);

        let report = orch
            .run_turn("/swarm `./pytest` is failing, find the bug and fix it")
            .await
            .unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 3, "{}", report.answer);
        assert!(!tmp.join("pytest.ran").exists(), "the command must not run");
        let requests = requests.lock().unwrap();
        let (_, question) = request_messages(&requests[0]).pop().unwrap();
        assert!(!question.contains("<already_run>"), "{question}");
        assert!(
            question.contains("Find what the orchestrator needs"),
            "{question}"
        );
        assert!(
            report.answer.starts_with("Evidence: the Scout.\n"),
            "{}",
            report.answer
        );
        assert!(
            report.answer.contains("\nTiming: scout "),
            "{}",
            report.answer
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    const STORE_RS: &str = "pub struct Store {\n    items: Vec<u32>,\n}\n\nimpl Store {\n    pub fn len(&self) -> usize {\n        self.items.len()\n    }\n}\n";
    const PARSER_RS: &str =
        "pub fn parse(line: &str) -> Vec<&str> {\n    line.split(',').collect()\n}\n";
    const DIRECT_TASK: &str = "/swarm add is_empty to the store and trim fields in the parser";

    /// A two-file repo the cache matches to [`DIRECT_TASK`], so the plan is the first call.
    fn write_store_repo(tmp: &std::path::Path) {
        std::fs::create_dir_all(tmp.join("src")).unwrap();
        std::fs::write(tmp.join("src/store.rs"), STORE_RS).unwrap();
        std::fs::write(tmp.join("src/parser.rs"), PARSER_RS).unwrap();
    }

    /// Two orders with edits; `parser_old` is the text the second one looks for.
    fn direct_edit_plan(parser_old: &str) -> (u16, String) {
        swarm_plan_reply(serde_json::json!({
            "summary": "is_empty and trimmed fields",
            "work_orders": [
                {"title": "store", "files": ["src/store.rs"], "instructions": "Add Store::is_empty.",
                 "edits": [{"file": "src/store.rs",
                            "old": "        self.items.len()\n    }\n",
                            "new": "        self.items.len()\n    }\n\n    pub fn is_empty(&self) -> bool {\n        self.items.is_empty()\n    }\n"}]},
                {"title": "parser", "files": ["src/parser.rs"], "depends_on": [1],
                 "instructions": "Trim every field in parse.",
                 "edits": [
                    {"file": "src/parser.rs", "old": "pub fn parse(", "new": "pub fn parse_line("},
                    {"file": "src/parser.rs", "old": parser_old,
                     "new": "    line.split(',').map(str::trim).collect()\n"}]}
            ],
            "final_verify": "test -f src/store.rs"
        }))
    }

    #[tokio::test]
    async fn swarm_applies_planned_edits_itself_without_a_worker() {
        let (url, served) =
            serve_fake_ollama(vec![direct_edit_plan("    line.split(',').collect()\n")]).await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-direct-edits").await;
        write_store_repo(&tmp);

        let report = orch.run_turn(DIRECT_TASK).await.unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 1, "{}", report.answer);
        let store = std::fs::read_to_string(tmp.join("src/store.rs")).unwrap();
        assert!(
            store.contains("    pub fn is_empty(&self) -> bool {\n"),
            "{store}"
        );
        assert_eq!(
            std::fs::read_to_string(tmp.join("src/parser.rs")).unwrap(),
            "pub fn parse_line(line: &str) -> Vec<&str> {\n    line.split(',').map(str::trim).collect()\n}\n"
        );
        for line in [
            "1. store - Applied by devcode: src/store.rs +4 -0 lines",
            "2. parser - Applied by devcode: src/parser.rs +2 -2 lines",
            "Verification: `test -f src/store.rs` passed.",
        ] {
            assert!(
                report.answer.lines().any(|l| l == line),
                "{}",
                report.answer
            );
        }
        let timing = report
            .answer
            .lines()
            .find(|l| l.starts_with("Timing: "))
            .unwrap();
        assert!(timing.contains(" · applied "), "{timing}");
        assert!(timing.contains("s (2 orders) · verify "), "{timing}");
        assert!(!timing.contains("workers"), "{timing}");
        assert!(!report.answer.contains("workers ("), "{}", report.answer);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn an_order_whose_edits_do_not_apply_goes_to_a_worker_with_the_reason() {
        let (url, served, requests) = serve_recording_fake_ollama(vec![
            // The second edit of order 2 quotes text the file does not hold.
            direct_edit_plan("    line.split(';').collect()\n"),
            ollama_reply(
                serde_json::json!({"role": "assistant", "content": "Left as is.\nNo check."}),
            ),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-direct-fallback").await;
        write_store_repo(&tmp);

        let report = orch.run_turn(DIRECT_TASK).await.unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 2, "{}", report.answer);
        assert!(std::fs::read_to_string(tmp.join("src/store.rs"))
            .unwrap()
            .contains("is_empty"));
        // The first edit of the failed order applied in memory and was not written.
        assert_eq!(
            std::fs::read_to_string(tmp.join("src/parser.rs")).unwrap(),
            PARSER_RS
        );
        let requests = requests.lock().unwrap();
        let messages = request_messages(&requests[1]);
        let (role, order) = &messages[1];
        assert_eq!(role, "user");
        assert!(order.starts_with("Work order 2 of 2: parser\n"), "{order}");
        assert!(
            order.contains("could not, so none of them were written. Edit 2 (`src/parser.rs`): old text not found in the file (it starts `line.split(';').collect()`)"),
            "{order}"
        );
        assert!(
            order.contains("1. `src/parser.rs` - replace\nOld text:\npub fn parse(\nNew text:\npub fn parse_line(\n"),
            "{order}"
        );
        assert!(
            order.contains("Old text:\n    line.split(';').collect()\nNew text:\n    line.split(',').map(str::trim).collect()\n"),
            "{order}"
        );
        assert!(
            report
                .answer
                .contains("1. store - Applied by devcode: src/store.rs +4 -0 lines\n2. parser - Left as is. No check.\n"),
            "{}",
            report.answer
        );
        let timing = report
            .answer
            .lines()
            .find(|l| l.starts_with("Timing: "))
            .unwrap();
        assert!(timing.contains("s (1 order) · workers "), "{timing}");
        assert!(timing.contains("s (1 in 1 wave)"), "{timing}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn an_order_with_remaining_work_still_gets_a_worker_after_its_edits() {
        let plan = swarm_plan_reply(serde_json::json!({
            "summary": "is_empty and a test",
            "work_orders": [
                {"title": "store", "files": ["src/store.rs"], "instructions": "Add Store::is_empty.",
                 "remaining": "Add a test `empty_store_is_empty` to the test module.",
                 "edits": [{"file": "src/store.rs",
                            "old": "        self.items.len()\n    }\n",
                            "new": "        self.items.len()\n    }\n\n    pub fn is_empty(&self) -> bool {\n        self.items.is_empty()\n    }\n"}]}
            ],
            "final_verify": "test -f src/store.rs"
        }));
        let (url, served, requests) = serve_recording_fake_ollama(vec![
            plan,
            ollama_reply(serde_json::json!({"role": "assistant", "content": "Test added."})),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-direct-remaining").await;
        write_store_repo(&tmp);

        let report = orch.run_turn(DIRECT_TASK).await.unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 2, "{}", report.answer);
        assert!(std::fs::read_to_string(tmp.join("src/store.rs"))
            .unwrap()
            .contains("is_empty"));
        let requests = requests.lock().unwrap();
        let messages = request_messages(&requests[1]);
        let (_, order) = &messages[1];
        assert!(order.contains("ALREADY applied"), "{order}");
        assert!(order.contains("empty_store_is_empty"), "{order}");
        assert!(!order.contains("Old text:"), "{order}");
        // The worker is shown the file as it is after the edits.
        assert!(order.contains("pub fn is_empty"), "{order}");
        assert!(
            report.answer.contains("1. store - Test added."),
            "{}",
            report.answer
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn swarm_direct_edits_off_leaves_every_order_to_a_worker() {
        let done = || ollama_reply(serde_json::json!({"role": "assistant", "content": "Done."}));
        let (url, served) = serve_fake_ollama(vec![
            direct_edit_plan("    line.split(',').collect()\n"),
            done(),
            done(),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-direct-edits-off").await;
        orch.config.swarm_direct_edits = false;
        write_store_repo(&tmp);

        let report = orch.run_turn(DIRECT_TASK).await.unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 3, "{}", report.answer);
        assert_eq!(
            std::fs::read_to_string(tmp.join("src/store.rs")).unwrap(),
            STORE_RS
        );
        assert_eq!(
            std::fs::read_to_string(tmp.join("src/parser.rs")).unwrap(),
            PARSER_RS
        );
        assert!(
            !report.answer.contains("Applied by devcode"),
            "{}",
            report.answer
        );
        assert!(!report.answer.contains("applied "), "{}", report.answer);
        assert!(
            report.answer.contains("s · workers ") && report.answer.contains("s (2 in 2 waves)"),
            "{}",
            report.answer
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn planned_edits_with_no_old_text_create_a_file_or_append_to_one() {
        let (url, served) = serve_fake_ollama(vec![swarm_plan_reply(serde_json::json!({
            "work_orders": [{
                "title": "notes and a test module",
                "instructions": "Add the notes file and a test module to the store.",
                "edits": [
                    {"file": "docs/notes/store.md", "old": "", "new": "# Store\n\nHolds items."},
                    {"file": "./src/store.rs", "old": "", "new": "\n#[cfg(test)]\nmod tests {}\n"},
                    {"file": "docs/notes/store.md", "old": "Holds items.", "new": "Holds the items."}
                ]
            }]
        }))])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-direct-create").await;
        write_store_repo(&tmp);
        // No final newline: the appended text must still start on its own line.
        std::fs::write(tmp.join("src/store.rs"), STORE_RS.trim_end()).unwrap();

        let report = orch.run_turn(DIRECT_TASK).await.unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 1, "{}", report.answer);
        assert_eq!(
            std::fs::read_to_string(tmp.join("docs/notes/store.md")).unwrap(),
            "# Store\n\nHolds the items.\n"
        );
        assert_eq!(
            std::fs::read_to_string(tmp.join("src/store.rs")).unwrap(),
            format!("{STORE_RS}\n#[cfg(test)]\nmod tests {{}}\n")
        );
        assert!(
            report.answer.contains(
                "1. notes and a test module - Applied by devcode: docs/notes/store.md +3 lines (new file); src/store.rs +3 -0 lines\n"
            ),
            "{}",
            report.answer
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn a_write_that_fails_part_way_puts_the_order_s_files_back() {
        let (url, served, requests) = serve_recording_fake_ollama(vec![
            swarm_plan_reply(serde_json::json!({
                "work_orders": [{
                    "title": "three files",
                    "instructions": "Rename parse and add notes.",
                    "edits": [
                        {"file": "docs/new.md", "old": "", "new": "# New\n"},
                        {"file": "src/parser.rs", "old": "pub fn parse(", "new": "pub fn parse_line("},
                        // Its parent is a file, so the edit computes and the write fails.
                        {"file": "src/store.rs/notes.md", "old": "", "new": "notes\n"}
                    ]
                }]
            })),
            ollama_reply(serde_json::json!({"role": "assistant", "content": "Done."})),
        ])
        .await;
        let (mut orch, tmp) = orchestrator_against(&url, "swarm-direct-rollback").await;
        write_store_repo(&tmp);

        let report = orch.run_turn(DIRECT_TASK).await.unwrap();

        assert_eq!(served.load(Ordering::SeqCst), 2, "{}", report.answer);
        assert!(!tmp.join("docs/new.md").exists());
        assert_eq!(
            std::fs::read_to_string(tmp.join("src/parser.rs")).unwrap(),
            PARSER_RS
        );
        let requests = requests.lock().unwrap();
        let (_, order) = &request_messages(&requests[1])[1];
        assert!(
            order.contains("Writing `src/store.rs/notes.md` failed: "),
            "{order}"
        );
        assert!(
            !report.answer.contains("Applied by devcode"),
            "{}",
            report.answer
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn planned_edits_are_read_only_from_inside_the_repo() {
        let tmp =
            std::env::temp_dir().join(format!("devcode-direct-source-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("repo/src")).unwrap();
        std::fs::write(tmp.join("outside.txt"), "secret\n").unwrap();
        std::fs::write(tmp.join("repo/src/a.rs"), "fn a() {}\n").unwrap();
        let root = tmp.join("repo");

        assert_eq!(
            direct_edit_source(&root, "src/a.rs"),
            Ok(Some("fn a() {}\n".to_string()))
        );
        assert_eq!(direct_edit_source(&root, "src/deep/new.rs"), Ok(None));
        let outside = tmp.join("outside.txt");
        for path in ["../outside.txt", outside.to_str().unwrap(), "src"] {
            assert!(direct_edit_source(&root, path).is_err(), "{path}");
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&tmp, root.join("up")).unwrap();
            assert!(direct_edit_source(&root, "up/outside.txt").is_err());
            assert!(direct_edit_source(&root, "up/new.txt").is_err());
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
