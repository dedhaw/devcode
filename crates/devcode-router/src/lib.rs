use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use devcode_core::{
    config::DevcodeConfig,
    prompt::{build_system_prompt, AgentRoleProfile, PromptContext},
    session::{
        compact_messages, compact_stale_tool_outputs, estimate_history_tokens, LocalSessionRecorder,
    },
    skills::SkillRegistry,
    worktree::SessionWorktree,
    EventSink, Message, NoopEventSink, QuestionResponse, Role, ThinkLevel, TokenUsage, ToolCall,
    TurnEvent, UserQuestion,
};
use devcode_ox::{
    plan::{slugify, PlanSpec, SavedPlanReceipt},
    repo_cache::{read_git_head_sha, RepoExplorationCache},
    OxRuntime,
};
use devcode_providers::{
    build_agent_ollama_provider, ollama::OllamaProvider, resolve_cloud_provider, CompletionRequest,
    ModelProvider,
};
use devcode_tools::ToolExecutor;
use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskRouteKind {
    /// Quick question or codebase exploration -> `inkling-2-mini-64k` (`think: low`).
    ScoutOnly,
    /// Standard code edit / bugfix / test task -> `inkling-2-mini-64k` (`think: high`) + 2-strike cloud escalation.
    LocalBuilderWithEscalation,
    /// Explicit planning or multi-module architectural design -> Scout (`low`) + Architect (`Subscription` or `inkling:xhigh`).
    PlanFirst,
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
        let tools = ToolExecutor::new(active_root.clone(), ox.clone(), config.sandbox_bash);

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
    pub async fn finalize_session(&self) {
        let _ = self.ox.stop_session().await;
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

    /// Rolls back any uncommitted or unpaired messages pushed after `checkpoint`
    /// when an in-flight turn is cancelled via `Esc` or `Ctrl+C`.
    pub fn rollback_interrupted_turn(&mut self, checkpoint: usize) {
        let safe_len = checkpoint.max(1).min(self.history.len());
        self.history.truncate(safe_len);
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
        let sys = build_system_prompt(AgentRoleProfile::Scout, &self.prompt_ctx);
        let mut enriched_q = question.to_string();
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

        let mut msgs = Vec::with_capacity(prior_dialogue.len() + 2);
        msgs.push(Message::system(sys));
        msgs.extend_from_slice(prior_dialogue);
        msgs.push(Message::user(enriched_q));
        let defs = ToolExecutor::scout_definitions();
        let mut total_usage = TokenUsage::default();
        let max_steps = self.config.scout_max_steps.max(3);

        let max_ctx_tokens = u64::try_from(self.config.local_num_ctx).unwrap_or(98_304);

        for step in 0..max_steps {
            let est_input_tokens = estimate_history_tokens(&msgs);
            sink.on_event(TurnEvent::ModelTurnStarted {
                role_label: "Scout".to_string(),
                model: self.research.model_id().to_string(),
                think: self.config.research_think(),
                is_cloud: false,
                step: step + 1,
                max_steps,
                est_input_tokens,
                max_ctx_tokens,
            });
            let step_start = Instant::now();
            let tracker = ContentTrackingSink::new(sink);
            let resp = match self
                .research
                .complete_streaming(
                    CompletionRequest {
                        messages: msgs.clone(),
                        tools: defs.clone(),
                        think: self.config.research_think(),
                        temperature: Some(self.config.local_temperature),
                    },
                    &tracker,
                )
                .await
            {
                Ok(r) => r,
                Err(err)
                    if format!("{err:#}").contains("thinking guard")
                        || format!("{err:#}").contains("step guard timeout") =>
                {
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
                    self.research
                        .complete_streaming(
                            CompletionRequest {
                                messages: msgs.clone(),
                                tools: defs.clone(),
                                think: ThinkLevel::None,
                                temperature: Some(self.config.local_temperature),
                            },
                            &tracker,
                        )
                        .await?
                }
                Err(err) => return Err(err),
            };
            let step_ms = u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX);
            total_usage.input_tokens += resp.usage.input_tokens;
            total_usage.output_tokens += resp.usage.output_tokens;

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
                msgs.push(Message::user(
                    "Summarize your findings clearly and concisely.",
                ));
                break;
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
        let synth_est = estimate_history_tokens(&msgs);
        sink.on_event(TurnEvent::ModelTurnStarted {
            role_label: "Scout".to_string(),
            model: self.research.model_id().to_string(),
            think: self.config.research_think(),
            is_cloud: false,
            step: max_steps,
            max_steps,
            est_input_tokens: synth_est,
            max_ctx_tokens,
        });
        let step_start = Instant::now();
        let tracker = ContentTrackingSink::new(sink);
        let final_resp = self
            .local
            .complete_streaming(
                CompletionRequest {
                    messages: msgs,
                    tools: Vec::new(),
                    think: self.config.research_think(),
                    temperature: Some(self.config.local_temperature),
                },
                &tracker,
            )
            .await?;
        let step_ms = u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX);
        total_usage.input_tokens += final_resp.usage.input_tokens;
        total_usage.output_tokens += final_resp.usage.output_tokens;
        sink.on_event(TurnEvent::ModelTurnFinished {
            thinking_chars: final_resp.thinking.as_ref().map_or(0, String::len),
            elapsed_ms: step_ms,
            has_tool_calls: false,
            usage: final_resp.usage,
        });
        let streamed = tracker.did_emit_content();
        let final_text = if final_resp.content.trim().is_empty() {
            final_resp.thinking.unwrap_or_default()
        } else {
            final_resp.content
        };
        Ok((final_text, total_usage, streamed))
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
        let enrichment = self.ox.enrich_plan(topic, &[]).await;

        let quiet_sink = ThinkingOnlySink(sink);
        let scout_brief = self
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
            .await
            .unwrap_or_else(|_| "(scout skipped — local model unavailable)".to_string());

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

        let raw_plan_json = if let Some(cloud) = &self.cloud {
            if self.ox.is_active() {
                sink.on_event(TurnEvent::PhaseStarted {
                    label: "Redacting secrets before Cloud Architect synthesis".to_string(),
                });
            }
            let redacted_sys = self.ox.redact_before_cloud(&architect_sys).await;
            let redacted_user = self.ox.redact_before_cloud(&plan_prompt).await;
            let plan_msgs = vec![Message::system(redacted_sys), Message::user(redacted_user)];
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
            let resp = cloud
                .complete_streaming(
                    CompletionRequest {
                        messages: plan_msgs,
                        tools: Vec::new(),
                        think: ThinkLevel::High,
                        temperature: Some(0.2),
                    },
                    &quiet_sink,
                )
                .await?;
            sink.on_event(TurnEvent::ModelTurnFinished {
                thinking_chars: resp.thinking.as_ref().map_or(0, String::len),
                elapsed_ms: u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX),
                has_tool_calls: false,
                usage: resp.usage,
            });
            resp.content
        } else {
            let plan_msgs = vec![Message::system(architect_sys), Message::user(plan_prompt)];
            let plan_est = estimate_history_tokens(&plan_msgs);
            let max_ctx_tokens = u64::try_from(self.config.local_num_ctx).unwrap_or(98_304);
            sink.on_event(TurnEvent::ModelTurnStarted {
                role_label: "Architect".to_string(),
                model: self.local.model_id().to_string(),
                think: ThinkLevel::XHigh,
                is_cloud: false,
                step: 1,
                max_steps: 1,
                est_input_tokens: plan_est,
                max_ctx_tokens,
            });
            let step_start = Instant::now();
            let resp = self
                .local
                .complete_streaming(
                    CompletionRequest {
                        messages: plan_msgs,
                        tools: Vec::new(),
                        think: ThinkLevel::XHigh,
                        temperature: Some(self.config.local_temperature),
                    },
                    &quiet_sink,
                )
                .await?;
            sink.on_event(TurnEvent::ModelTurnFinished {
                thinking_chars: resp.thinking.as_ref().map_or(0, String::len),
                elapsed_ms: u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX),
                has_tool_calls: false,
                usage: resp.usage,
            });
            resp.content
        };

        sink.on_event(TurnEvent::PhaseStarted {
            label: "Saving plan artifact".to_string(),
        });
        let spec = parse_plan_spec(topic, &raw_plan_json);
        let receipt = self
            .ox
            .save_adaptive_plan(&spec, Some(&enrichment))
            .await
            .context("failed saving adaptive plan")?;

        Ok((spec, receipt))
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
        } else if let Some(session_route) = self.session_mode {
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
                .unwrap_or_else(|| format!("ollama-local ({})", self.local.model_id()));

            let u_msg = Message::user(user_input);
            let a_msg = Message::assistant(formatted.clone(), Vec::new());
            let _ = self.session_recorder.append(&u_msg, None);
            let _ = self.session_recorder.append(&a_msg, Some(&model_used));
            self.ox.log_session_entry("user", user_input).await;
            self.ox.log_session_entry("assistant", &formatted).await;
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
            self.repo_cache.record_exploration_note(user_input, &answer);

            let u_msg = Message::user(user_input);
            let a_msg = Message::assistant(answer.clone(), Vec::new());
            let _ = self.session_recorder.append(&u_msg, None);
            let _ = self
                .session_recorder
                .append(&a_msg, Some(self.local.model_id()));
            self.ox.log_session_entry("user", user_input).await;
            self.ox.log_session_entry("assistant", &answer).await;
            self.history.push(u_msg);
            self.history.push(a_msg);

            return Ok(TurnReport {
                answer,
                route,
                model_used: format!(
                    "{} (think={})",
                    self.local.model_id(),
                    self.config.scout_think.as_ollama_str()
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
            if let Some(mem_hits) = self.ox.consult_team_memory(user_input).await {
                enriched_input.push_str(&format!(
                    "\n\n<sageox_consult_hits>\n{mem_hits}\n</sageox_consult_hits>"
                ));
            }
        }

        // Detailed execution spec: the Builder applies, it does not re-think.
        // Pre-filled from the cached symbols/notes gathered above so the first
        // tool call can be a batched read_file, not orientation prose.
        enriched_input.push_str(
            "\n\n<execution_spec>\n\
Execute the request above exactly as specified - do NOT re-plan, re-research, summarize, or ask for confirmation.\n\
1. FIRST tool call: one batched turn of `read_file` for every file you will edit, using the line windows in `<relevant_cached_symbols>` / `<cached_exploration>` above (default +/-25 lines around the target symbol). Never read a file from line 1 to EOF, never `list_files` a directory already in `<repo_map>`.\n\
2. Then `edit_file` per file, in request order: `target` copied verbatim from the read output (unique in the file), `replacement` the minimal change matching surrounding style. Never edit an unread file; `write_file` only for new files.\n\
3. Then verify with `bash` immediately: `cargo check -p <crate>` for the touched crate, then `cargo test -p <crate> <filter>` for the affected test(s) - targeted only, never `cargo test --workspace` unless the request says so. Fix errors with one more edit + re-run.\n\
4. Ambiguity: pick the minimal reading that satisfies the literal request and proceed; `ask_user` only when no safe default exists.\n\
5. Finish with: `Done: <summary>` / `Edited: <path> (<symbol/line>)` per file / `Verified: <exact command> - <result>`.\n\
</execution_spec>",
        );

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
        if user_confirmed_approach {
            enriched_input.push_str(
                "\n\n[Execution directive: The user has confirmed the approach. Do NOT re-summarize findings or ask for confirmation again — proceed directly to implementing the changes with `edit_file`/`write_file` and verifying them.]",
            );
        }

        let user_msg = Message::user(enriched_input);
        let _ = self.session_recorder.append(&user_msg, None);
        self.ox.log_session_entry("user", user_input).await;
        self.history.push(user_msg);

        // Reset per-turn duplicate-read slice tracker so new turns always read fresh content
        self.tools.read_tracker.clear_turn_slices();

        let defs = ToolExecutor::builder_definitions();
        let mut consecutive_verif_failures = 0usize;
        let mut consecutive_read_steps = 0usize;
        let mut unproductive_steps = 0usize;
        let mut duplicate_tool_calls = 0usize;
        let mut retried_verbatim_repeat = false;
        let mut guard_retries: usize = 0;
        let mut force_low_think = false;
        let mut force_none_think = false;
        let mut seen_tool_signatures: HashSet<String> = HashSet::new();
        // Exact read_file outputs for this turn, keyed by `name:arguments`.
        // Compaction replaces stale read outputs with a placeholder telling
        // the model to re-read, so an identical re-read is usually the model
        // obeying that hint - serve it from here instead of re-executing and
        // counting it as a stuck-loop duplicate.
        let mut read_cache: HashMap<String, String> = HashMap::new();
        let mut stuck_reason: Option<&'static str> = None;
        let mut has_edited = false;
        let mut escalated = false;
        let mut published_wip_murmur = false;
        let mut last_step_think = self.config.builder_think;
        let max_steps = self.config.builder_max_steps.max(4);
        let max_ctx_tokens = u64::try_from(self.config.local_num_ctx).unwrap_or(98_304);
        let soft_compact_threshold = 36_000u64.min((max_ctx_tokens * 60) / 100);

        for step in 0..max_steps {
            let mut est_tokens = estimate_history_tokens(&self.history);
            if est_tokens > soft_compact_threshold {
                let (compacted, compacted_count) = compact_stale_tool_outputs(&self.history, 8);
                if compacted_count > 0 {
                    let after_tokens = estimate_history_tokens(&compacted);
                    self.history = compacted;
                    sink.on_event(TurnEvent::ContextCompacted {
                        before_tokens: est_tokens,
                        after_tokens,
                        compacted_count,
                    });
                    est_tokens = after_tokens;
                }
            }

            let step_think = if force_none_think {
                ThinkLevel::None
            } else if force_low_think {
                ThinkLevel::Low
            } else {
                select_builder_step_think(
                    self.config.builder_think,
                    step,
                    has_edited,
                    consecutive_verif_failures,
                    est_tokens,
                )
            };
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
                    let msg = format!("{err:#}");
                    if msg.contains("thinking guard") || msg.contains("step guard timeout") {
                        if guard_retries < 2 {
                            guard_retries += 1;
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
                                sink.on_event(TurnEvent::ContextCompacted {
                                    before_tokens: before,
                                    after_tokens: after,
                                    compacted_count,
                                });
                            }
                            sink.on_event(TurnEvent::PhaseStarted {
                                label: format!("Hit step timeout/thinking guard - compacting context and retrying (attempt {guard_retries}/2)")
                                    .to_string(),
                            });
                            continue;
                        }
                        stuck_reason =
                            Some("local model hit the thinking/timeout guard while reasoning");
                        break;
                    }
                    return Err(err);
                }
            };
            let step_ms = u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX);
            total_usage.input_tokens += resp.usage.input_tokens;
            total_usage.output_tokens += resp.usage.output_tokens;

            sink.on_event(TurnEvent::ModelTurnFinished {
                thinking_chars: resp.thinking.as_ref().map_or(0, String::len),
                elapsed_ms: step_ms,
                has_tool_calls: !resp.tool_calls.is_empty(),
                usage: resp.usage.clone(),
            });

            let assistant_msg = Message::assistant(resp.content.clone(), resp.tool_calls.clone());
            let _ = self
                .session_recorder
                .append(&assistant_msg, Some(&resp.model));
            self.history.push(assistant_msg);

            if resp.tool_calls.is_empty() {
                let streamed = tracker.did_emit_content();
                let answer = if resp.content.trim().is_empty() {
                    resp.thinking.unwrap_or_default()
                } else {
                    resp.content
                };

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
                            "Detected repeated reply — nudging Builder to act on your answer"
                        };
                        sink.on_event(TurnEvent::PhaseStarted {
                            label: phase_label.to_string(),
                        });
                        let correction = if reasked_confirmation {
                            "[System correction: The user ALREADY confirmed the approach. Do NOT re-summarize findings or ask for confirmation again — immediately call `edit_file`/`write_file` to implement the changes now.]"
                        } else {
                            "[System correction: Your reply repeated your previous message verbatim without taking action. The user ALREADY answered your questions above. Do NOT repeat those questions — immediately apply the requested code edits with `edit_file` now.]"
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
                    self.ox.log_session_entry("assistant", &msg).await;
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
                self.ox.log_session_entry("assistant", &answer).await;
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
                let _ = self
                    .ox
                    .publish_murmur("wip", &format!("devcode working on: {summary}"), &[])
                    .await;
            }

            let step_had_mutation = resp
                .tool_calls
                .iter()
                .any(|tc| matches!(tc.name.as_str(), "edit_file" | "write_file"));
            if step_had_mutation {
                has_edited = true;
                consecutive_read_steps = 0;
            } else {
                consecutive_read_steps += 1;
            }
            let mut step_was_productive = step_had_mutation;

            let call_count = resp.tool_calls.len();
            for (tc_idx, tc) in resp.tool_calls.iter().enumerate() {
                let sig = format!("{}:{}", tc.name, tc.arguments);
                let is_duplicate = !seen_tool_signatures.insert(sig.clone());
                let read_cache_hit =
                    is_duplicate && tc.name == "read_file" && read_cache.contains_key(&sig);
                if is_duplicate && !read_cache_hit {
                    duplicate_tool_calls += 1;
                }
                if !is_duplicate
                    && (matches!(
                        tc.name.as_str(),
                        "read_file"
                            | "edit_file"
                            | "write_file"
                            | "ask_user"
                            | "load_skill"
                            | "create_pr"
                            | "update_pr"
                    ) || (tc.name == "bash" && is_productive_bash_command(&tc.arguments)))
                {
                    step_was_productive = true;
                }
                let summary = summarize_tool_call(tc);
                sink.on_event(TurnEvent::ToolStarted {
                    call_id: tc.id.clone(),
                    name: tc.name.clone(),
                    summary: summary.clone(),
                });
                let tool_start = Instant::now();
                let out = if read_cache_hit {
                    devcode_tools::ToolOutcome {
                        output: read_cache.get(&sig).cloned().unwrap_or_else(|| {
                            "(duplicate read_file - output already in context)".to_string()
                        }),
                        is_error: false,
                        is_verification_failure: false,
                    }
                } else if tc.name == "ask_user" {
                    let result_str = handle_ask_user_tool(&tc.arguments, sink).await;
                    consecutive_read_steps = 0;
                    devcode_tools::ToolOutcome {
                        output: result_str,
                        is_error: false,
                        is_verification_failure: false,
                    }
                } else if is_duplicate && matches!(tc.name.as_str(), "search_code" | "bash") {
                    devcode_tools::ToolOutcome {
                        output: format!(
                            "[Already ran this exact `{}` call earlier in this turn — use the output already in context and proceed to read_file or edit_file.]",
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

                if !out.is_error && tc.name == "read_file" {
                    read_cache.insert(sig.clone(), out.output.clone());
                }
                if read_cache_hit {
                    step_was_productive = true;
                }
                if out.is_verification_failure {
                    consecutive_verif_failures += 1;
                } else if tc.name == "bash" && !out.is_error {
                    consecutive_verif_failures = 0;
                }
                if !out.is_error && matches!(tc.name.as_str(), "edit_file" | "write_file" | "bash")
                {
                    let _ = self.repo_cache.refresh_incremental();
                }

                let mut tool_output = out.output;
                if !has_edited && tc.name == "bash" && is_shell_file_read_command(&tc.arguments) {
                    tool_output.push_str(
                        "\n[Tip: Use `read_file(path, start_line, end_line)` instead of `bash` `sed`/`cat`/`head` — `read_file` is required before `edit_file` and avoids the shell-loop guard.]",
                    );
                }

                self.tool_step_counter += 1;
                if self.tool_step_counter.is_multiple_of(10) {
                    let entries = self.ox.heartbeat_entries().await;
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
                    if !has_edited && consecutive_read_steps == 4 {
                        let cur_k = estimate_history_tokens(&self.history) / 1000;
                        tool_output.push_str(&format!(
                            "\n[Builder pacing note: You have spent 4 steps exploring (~{cur_k}k tokens in context). Start applying changes with `edit_file`/`write_file` now, or call `ask_user` ONLY if a requirement is genuinely ambiguous.]"
                        ));
                    } else if !has_edited && consecutive_read_steps == 8 {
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
            } else {
                unproductive_steps += 1;
            }

            if let Some(reason) =
                detect_stuck_builder_loop(unproductive_steps, has_edited, duplicate_tool_calls)
            {
                stuck_reason = Some(reason);
                break;
            }

            // 2-Strike Escalation to Cloud Subscription Architect
            if consecutive_verif_failures >= self.config.max_local_retries && !escalated {
                if let Some(cloud) = &self.cloud {
                    let cloud_label = format!("{} ({})", cloud.name(), cloud.model_id());
                    sink.on_event(TurnEvent::Escalating {
                        reason: format!(
                            "{} consecutive verification failures",
                            consecutive_verif_failures
                        ),
                        cloud_provider: cloud_label,
                    });
                    if let Ok(guidance) = self.request_cloud_escalation(cloud.as_ref(), sink).await
                    {
                        escalated = true;
                        consecutive_verif_failures = 0;
                        self.history.push(Message::user(format!(
                            "[Cloud Architect Escalation Guidance]\n{guidance}\n\nApply this fix cleanly and re-run verification."
                        )));
                    }
                }
            }
        }

        // Graceful tool-free status summary (if stuck) or final synthesis (if `max_steps` reached).
        // Compact stale tool outputs first so synthesis never re-hits the same prompt-prefill timeout.
        let (mut synth_msgs, synth_compacted) = compact_stale_tool_outputs(&self.history, 2);
        if synth_compacted > 0 {
            let before = estimate_history_tokens(&self.history);
            let after = estimate_history_tokens(&synth_msgs);
            self.history = synth_msgs.clone();
            sink.on_event(TurnEvent::ContextCompacted {
                before_tokens: before,
                after_tokens: after,
                compacted_count: synth_compacted,
            });
        }
        if let Some(reason) = stuck_reason {
            sink.on_event(TurnEvent::PhaseStarted {
                label: format!("Agent paused ({reason}) — summarizing progress"),
            });
            synth_msgs.push(Message::user(format!(
                "Execution paused automatically because: {reason}. Do NOT call any more tools. Do NOT ask the user to confirm an approach they already approved. In 3–5 concise bullets, state only (1) which files you inspected or modified so far and (2) the exact next edit you will make when resumed."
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
        let (answer, model_name, streamed) = match self
            .local
            .complete_streaming(
                CompletionRequest {
                    messages: synth_msgs,
                    tools: Vec::new(),
                    think: ThinkLevel::Low,
                    temperature: Some(self.config.local_temperature),
                },
                &tracker,
            )
            .await
        {
            Ok(final_resp) => {
                let step_ms = u64::try_from(step_start.elapsed().as_millis()).unwrap_or(u64::MAX);
                total_usage.input_tokens += final_resp.usage.input_tokens;
                total_usage.output_tokens += final_resp.usage.output_tokens;
                sink.on_event(TurnEvent::ModelTurnFinished {
                    thinking_chars: final_resp.thinking.as_ref().map_or(0, String::len),
                    elapsed_ms: step_ms,
                    has_tool_calls: false,
                    usage: final_resp.usage,
                });

                let streamed = tracker.did_emit_content();
                let mut answer = if final_resp.content.trim().is_empty() {
                    final_resp.thinking.unwrap_or_default()
                } else {
                    final_resp.content
                };
                // Guard against the synthesis call parroting a prior check-in / confirmation prompt.
                let synth_repeated = prev_assistant_reply
                    .as_deref()
                    .is_some_and(|prev| is_near_verbatim_repeat(prev, &answer))
                    || (user_confirmed_approach && looks_like_confirmation_request(&answer));
                if !has_edited && synth_repeated {
                    let reason_str = stuck_reason.unwrap_or("tool step limit reached");
                    answer = format!(
                        "Paused automatically ({reason_str}). Your confirmation is already recorded — run `/compact` to trim context or reply `continue` to resume editing without re-confirming."
                    );
                }
                (answer, final_resp.model, streamed)
            }
            Err(err) => {
                let msg = format!("{err:#}");
                if msg.contains("thinking guard") || msg.contains("step guard timeout") {
                    let reason_str = stuck_reason.unwrap_or("local model step guard timeout");
                    let fallback = format!(
                        "Paused: local Ollama timed out ({reason_str}). Context has been compacted — try `/compact`, lower `/think`, close competing local Ollama sessions, or switch to `/cloud` and reply `continue`."
                    );
                    (fallback, self.local.model_id().to_string(), false)
                } else {
                    return Err(err);
                }
            }
        };
        let final_assistant = Message::assistant(answer.clone(), Vec::new());
        let _ = self
            .session_recorder
            .append(&final_assistant, Some(&model_name));
        self.ox.log_session_entry("assistant", &answer).await;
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

    async fn request_cloud_escalation(
        &self,
        cloud: &dyn ModelProvider,
        sink: &dyn EventSink,
    ) -> Result<String> {
        let sys = build_system_prompt(AgentRoleProfile::Architect, &self.prompt_ctx);
        let recent_tail: String = self
            .history
            .iter()
            .rev()
            .take(6)
            .rev()
            .map(|m| format!("[{:?}]\n{}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n\n");

        if self.ox.is_active() {
            sink.on_event(TurnEvent::PhaseStarted {
                label: "Redacting context before Cloud Lead escalation".to_string(),
            });
        }
        let redacted_sys = self.ox.redact_before_cloud(&sys).await;
        let redacted_tail = self.ox.redact_before_cloud(&recent_tail).await;

        let esc_msgs = vec![
            Message::system(redacted_sys),
            Message::user(format!(
                "Local Builder (`inkling-2-mini-64k`) failed verification twice. Diagnose the root cause and provide exact, minimal fix steps:\n\n{redacted_tail}"
            )),
        ];
        let esc_est = estimate_history_tokens(&esc_msgs);
        let quiet_sink = ThinkingOnlySink(sink);
        sink.on_event(TurnEvent::ModelTurnStarted {
            role_label: "Cloud Lead".to_string(),
            model: format!("{} ({})", cloud.name(), cloud.model_id()),
            think: ThinkLevel::High,
            is_cloud: true,
            step: 1,
            max_steps: 1,
            est_input_tokens: esc_est,
            max_ctx_tokens: 0,
        });
        let step_start = Instant::now();
        let resp = cloud
            .complete_streaming(
                CompletionRequest {
                    messages: esc_msgs,
                    tools: Vec::new(),
                    think: ThinkLevel::High,
                    temperature: Some(0.1),
                },
                &quiet_sink,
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

fn parse_plan_spec(topic: &str, raw: &str) -> PlanSpec {
    let json_slice = extract_json_object(raw).unwrap_or(raw);
    if let Ok(parsed) = serde_json::from_str::<RawPlanPayload>(json_slice) {
        let title = parsed.title.unwrap_or_else(|| topic.to_string());
        let steps = if parsed.steps.is_empty() {
            vec!["Implement requested changes and verify with tests.".to_string()]
        } else {
            parsed.steps
        };
        return PlanSpec {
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
        };
    }

    PlanSpec {
        slug: slugify(topic),
        title: topic.to_string(),
        summary: raw.lines().take(3).collect::<Vec<_>>().join(" "),
        conclusion: "Execute phased implementation and verify.".to_string(),
        biggest_risk: "Verify edge cases with automated tests.".to_string(),
        files: Vec::new(),
        steps: vec![
            "Inspect target modules and callers".to_string(),
            "Implement core logic".to_string(),
            "Run test suite and lint checks".to_string(),
        ],
        implementation_notes: raw.to_string(),
    }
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
}
