use anyhow::{Context, Result};
use devcode_core::{
    config::DevcodeConfig,
    prompt::{build_system_prompt, AgentRoleProfile, PromptContext},
    session::{compact_messages, LocalSessionRecorder},
    worktree::SessionWorktree,
    Message, ThinkLevel,
};
use devcode_ox::{
    plan::{slugify, PlanSpec, SavedPlanReceipt},
    OxRuntime,
};
use devcode_providers::{
    build_local_ollama_provider, ollama::OllamaProvider, resolve_cloud_provider, CompletionRequest,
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
    {
        return TaskRouteKind::PlanFirst;
    }

    let is_question = (lower.starts_with("where ")
        || lower.starts_with("how does ")
        || lower.starts_with("what is ")
        || lower.starts_with("find ")
        || lower.starts_with("explain "))
        && !lower.contains("edit")
        && !lower.contains("fix")
        && !lower.contains("implement")
        && !lower.contains("add ");

    if is_question {
        TaskRouteKind::ScoutOnly
    } else {
        TaskRouteKind::LocalBuilderWithEscalation
    }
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
    pub local: OllamaProvider,
    pub cloud: Option<Box<dyn ModelProvider>>,
    pub tools: ToolExecutor,
    pub prompt_ctx: PromptContext,
    pub session_recorder: LocalSessionRecorder,
    pub worktree: Option<SessionWorktree>,
    pub history: Vec<Message>,
    tool_step_counter: usize,
}

#[derive(Debug, Clone)]
pub struct TurnReport {
    pub answer: String,
    pub route: TaskRouteKind,
    pub model_used: String,
    pub escalated_to_cloud: bool,
    pub whispers: Vec<String>,
    pub auto_commit_sha: Option<String>,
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

        let local = build_local_ollama_provider(&config);
        let cloud = resolve_cloud_provider(&config);
        let tools = ToolExecutor::new(active_root.clone(), ox.clone(), config.sandbox_bash);

        let prompt_ctx = PromptContext {
            cwd: active_root.display().to_string(),
            ox_active: ox.is_active(),
            ox_worker_digest: ox.worker_digest(),
            ox_full_context: ox.full_architect_context(),
            repo_agents_md: if ox.is_active() {
                None
            } else {
                PromptContext::load_standalone_agents_md(&active_root)
            },
        };

        let builder_sys = build_system_prompt(AgentRoleProfile::Builder, &prompt_ctx);

        Ok(Self {
            config,
            ox,
            local,
            cloud,
            tools,
            prompt_ctx,
            session_recorder,
            worktree,
            history: vec![Message::system(builder_sys)],
            tool_step_counter: 0,
        })
    }

    pub fn compact_history(&mut self) {
        self.history = compact_messages(&self.history, 8);
    }

    /// Runs an isolated, read-only Scout sub-loop on `inkling-2-mini-64k` (`think: low`)
    /// so cloud subscriptions never burn quota hunting through files.
    pub async fn run_scout(&self, question: &str) -> Result<String> {
        let sys = build_system_prompt(AgentRoleProfile::Scout, &self.prompt_ctx);
        let mut msgs = vec![Message::system(sys), Message::user(question)];
        let defs = ToolExecutor::scout_definitions();

        for _ in 0..6 {
            let resp = self
                .local
                .complete(CompletionRequest {
                    messages: msgs.clone(),
                    tools: defs.clone(),
                    think: self.config.scout_think,
                    temperature: Some(0.1),
                })
                .await?;

            if resp.tool_calls.is_empty() {
                return Ok(resp.content);
            }

            msgs.push(Message::assistant(
                resp.content.clone(),
                resp.tool_calls.clone(),
            ));
            for tc in &resp.tool_calls {
                let out = self.tools.execute(tc).await;
                msgs.push(Message::tool_result(&tc.id, &tc.name, out.output));
            }
        }

        // Request final synthesis without tools if step cap reached
        let final_resp = self
            .local
            .complete(CompletionRequest {
                messages: msgs,
                tools: Vec::new(),
                think: ThinkLevel::Low,
                temperature: Some(0.1),
            })
            .await?;
        Ok(final_resp.content)
    }

    /// Adaptive Ox-First Plan Creation:
    /// 1. Enriches with `ox plan enrich` (0 LLM cost when `.sageox/` active).
    /// 2. Scouts affected files locally via `inkling-2-mini-64k` (`think: low`).
    /// 3. Synthesizes structured `PlanSpec` via Subscription Architect (after `ox agent redact`),
    ///    or local `inkling-2-mini-64k` (`think: xhigh`) if offline/no cloud provider.
    /// 4. Persists to SageOx Ledger (`plan.html` / `plan.md`) when `OxMode::Active`,
    ///    or `.devcode/plans/<slug>.md` when `Standalone`!
    pub async fn create_adaptive_plan(&self, topic: &str) -> Result<(PlanSpec, SavedPlanReceipt)> {
        let enrichment = self.ox.enrich_plan(topic, &[]).await;
        let scout_brief = self
            .run_scout(&format!(
                "Identify files, key types, and architecture relevant to planning: {topic}"
            ))
            .await
            .unwrap_or_else(|_| "(scout skipped — local model unavailable)".to_string());

        let architect_sys = build_system_prompt(AgentRoleProfile::Architect, &self.prompt_ctx);
        let plan_prompt = format!(
            "Create a concise engineering plan for: {topic}\n\n\
Scout findings:\n{scout_brief}\n\n\
SageOx enrichment guidance:\n{guidance}\n\n\
Respond ONLY with a valid JSON object matching this schema:\n\
{{\n  \"title\": \"...\",\n  \"summary\": \"1-2 sentence overview\",\n  \"conclusion\": \"Decision-first core approach\",\n  \"biggest_risk\": \"Primary risk and mitigation\",\n  \"files\": [\"path/a.rs\"],\n  \"steps\": [\"Step 1...\", \"Step 2...\"],\n  \"implementation_notes\": \"Exact symbols, edge cases, and verification commands\"\n}}",
            guidance = if enrichment.guidance.is_empty() {
                "(none)"
            } else {
                &enrichment.guidance
            }
        );

        let raw_plan_json = if let Some(cloud) = &self.cloud {
            let redacted_sys = self.ox.redact_before_cloud(&architect_sys).await;
            let redacted_user = self.ox.redact_before_cloud(&plan_prompt).await;
            cloud
                .complete(CompletionRequest {
                    messages: vec![Message::system(redacted_sys), Message::user(redacted_user)],
                    tools: Vec::new(),
                    think: ThinkLevel::High,
                    temperature: Some(0.2),
                })
                .await?
                .content
        } else {
            self.local
                .complete(CompletionRequest {
                    messages: vec![Message::system(architect_sys), Message::user(plan_prompt)],
                    tools: Vec::new(),
                    think: ThinkLevel::XHigh,
                    temperature: Some(0.2),
                })
                .await?
                .content
        };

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
        let route = classify_prompt(user_input);
        let mut whispers = Vec::new();

        if route == TaskRouteKind::PlanFirst {
            let clean_topic = user_input.trim_start_matches("/plan").trim();
            let topic = if clean_topic.is_empty() {
                user_input
            } else {
                clean_topic
            };
            let (spec, receipt) = self.create_adaptive_plan(topic).await?;
            let formatted = format_plan_receipt(&spec, &receipt);
            return Ok(TurnReport {
                answer: formatted,
                route,
                model_used: self
                    .cloud
                    .as_ref()
                    .map(|c| format!("{} ({})", c.name(), c.model_id()))
                    .unwrap_or_else(|| format!("ollama-local ({})", self.local.model_id())),
                escalated_to_cloud: self.cloud.is_some(),
                whispers,
                auto_commit_sha: None,
            });
        }

        if route == TaskRouteKind::ScoutOnly {
            let answer = self.run_scout(user_input).await?;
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
                auto_commit_sha: None,
            });
        }

        // Consult-first pre-turn check when `OxMode::Active`
        let mut enriched_input = user_input.to_string();
        if self.ox.is_active() && has_consult_cue(user_input) {
            if let Some(mem_hits) = self.ox.consult_team_memory(user_input).await {
                enriched_input.push_str(&format!(
                    "\n\n<sageox_consult_hits>\n{mem_hits}\n</sageox_consult_hits>"
                ));
            }
        }

        // Publish WIP murmur at start of builder work
        if self.ox.is_active() {
            let summary: String = user_input.chars().take(160).collect();
            let _ = self
                .ox
                .publish_murmur("wip", &format!("devcode working on: {summary}"), &[])
                .await;
        }

        let user_msg = Message::user(enriched_input);
        let _ = self.session_recorder.append(&user_msg, None);
        self.history.push(user_msg);

        let defs = ToolExecutor::builder_definitions();
        let mut consecutive_verif_failures = 0usize;
        let mut escalated = false;
        let mut current_think = self.config.builder_think;

        for _step in 0..14 {
            let resp = self
                .local
                .complete(CompletionRequest {
                    messages: self.history.clone(),
                    tools: defs.clone(),
                    think: current_think,
                    temperature: Some(0.1),
                })
                .await?;

            let assistant_msg = Message::assistant(resp.content.clone(), resp.tool_calls.clone());
            let _ = self
                .session_recorder
                .append(&assistant_msg, Some(&resp.model));
            self.history.push(assistant_msg);

            if resp.tool_calls.is_empty() {
                let auto_commit_sha = if self.config.auto_commit {
                    self.worktree
                        .as_ref()
                        .and_then(|wt| wt.auto_commit_turn(user_input).ok().flatten())
                } else {
                    None
                };
                return Ok(TurnReport {
                    answer: resp.content,
                    route,
                    model_used: format!("{} (think={})", resp.model, current_think.as_ollama_str()),
                    escalated_to_cloud: escalated,
                    whispers,
                    auto_commit_sha,
                });
            }

            for tc in &resp.tool_calls {
                let out = self.tools.execute(tc).await;
                if out.is_verification_failure {
                    consecutive_verif_failures += 1;
                } else if tc.name == "bash" && !out.is_error {
                    consecutive_verif_failures = 0;
                }

                let tool_msg = Message::tool_result(&tc.id, &tc.name, out.output);
                let _ = self.session_recorder.append(&tool_msg, None);
                self.history.push(tool_msg);

                self.tool_step_counter += 1;
                if self.tool_step_counter.is_multiple_of(10) {
                    if let Some(w) = self.ox.heartbeat().await {
                        whispers.push(w);
                    }
                }
            }

            // 2-Strike Escalation to Cloud Subscription Architect
            if consecutive_verif_failures >= self.config.max_local_retries && !escalated {
                current_think = ThinkLevel::XHigh;
                if let Some(cloud) = &self.cloud {
                    if let Ok(guidance) = self.request_cloud_escalation(cloud.as_ref()).await {
                        escalated = true;
                        consecutive_verif_failures = 0;
                        self.history.push(Message::user(format!(
                            "[Cloud Architect Escalation Guidance]\n{guidance}\n\nApply this fix cleanly and re-run verification."
                        )));
                    }
                }
            }
        }

        anyhow::bail!("reached maximum tool iterations (14) for this turn")
    }

    async fn request_cloud_escalation(&self, cloud: &dyn ModelProvider) -> Result<String> {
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

        let redacted_sys = self.ox.redact_before_cloud(&sys).await;
        let redacted_tail = self.ox.redact_before_cloud(&recent_tail).await;

        let resp = cloud
            .complete(CompletionRequest {
                messages: vec![
                    Message::system(redacted_sys),
                    Message::user(format!(
                        "Local Builder (`inkling-2-mini-64k`) failed verification twice. Diagnose the root cause and provide exact, minimal fix steps:\n\n{redacted_tail}"
                    )),
                ],
                tools: Vec::new(),
                think: ThinkLevel::High,
                temperature: Some(0.1),
            })
            .await?;

        Ok(resp.content)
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
            classify_prompt("Fix the failing test in plan.rs"),
            TaskRouteKind::LocalBuilderWithEscalation
        );
    }
}
