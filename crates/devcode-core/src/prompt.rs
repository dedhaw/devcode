use std::path::Path;

/// Role-isolated system prompts modeled on Claude Code's behavioral discipline
/// and Pi's minimal token footprint so `inkling-2-mini-64k` keeps its KV cache lean.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentRoleProfile {
    /// Fast read-only repository exploration (`inkling-2-mini-64k` @ `think: low`).
    Scout,
    /// Surgical file edits + verification loop (`inkling-2-mini-64k` @ `think: high/xhigh`).
    Builder,
    /// Deep architectural planning & escalation recovery (Subscription Frontier).
    Architect,
}

#[derive(Debug, Clone, Default)]
pub struct PromptContext {
    pub cwd: String,
    pub ox_active: bool,
    /// Compact rules/conventions digest for local Inkling workers.
    pub ox_worker_digest: Option<String>,
    /// Rich team knowledge + session guidance for the Subscription Architect.
    pub ox_full_context: Option<String>,
    /// Standalone `AGENTS.md` / `CLAUDE.md` content.
    pub repo_agents_md: Option<String>,
    /// Disk-cached structural map of workspace directories, source files, key symbols, and skills.
    pub repo_map: Option<String>,
    /// `HEAD`-cached `ox code insights` summary (hotspots and recent commits).
    pub ox_insights: Option<String>,
    /// Compact catalog of discovered Agent Skills (`.agents/skills`, `.claude/skills`, etc.).
    pub available_skills: Option<String>,
}

impl PromptContext {
    #[must_use]
    pub fn load_standalone_agents_md(repo_root: &Path) -> Option<String> {
        for candidate in ["AGENTS.md", "CLAUDE.md"] {
            let path = repo_root.join(candidate);
            if let Ok(raw) = std::fs::read_to_string(&path) {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    let capped: String = trimmed.chars().take(4_000).collect();
                    return Some(capped);
                }
            }
        }
        None
    }
}

#[must_use]
pub fn build_system_prompt(profile: AgentRoleProfile, ctx: &PromptContext) -> String {
    let mut sections = Vec::new();

    match profile {
        AgentRoleProfile::Scout => {
            sections.push(format!(
                "You are devcode Scout, a fast local codebase explorer running in `{cwd}`.\n\
Rules:\n\
- Consult `<repo_map>` and `<relevant_cached_symbols>` FIRST: jump directly to `read_file` on target files (batching multiple `read_file` calls in one turn) instead of calling `list_files` on directories already shown in `<repo_map>`.\n\
- Use `search_code` only when a symbol or string is not already pinpointed in `<repo_map>` or `<relevant_cached_symbols>`.\n\
- Stop exploring as soon as you have enough evidence — do not read every file in the repository.\n\
- Never speculate about unread files. Return a crisp, well-structured answer with exact file paths and key symbols.",
                cwd = ctx.cwd
            ));
            if let Some(map) = &ctx.repo_map {
                sections.push(format!("<repo_map>\n{map}\n</repo_map>"));
            }
            if let Some(insights) = &ctx.ox_insights {
                sections.push(format!(
                    "<ox_repo_insights>\n{insights}\n</ox_repo_insights>"
                ));
            }
            if let Some(digest) = &ctx.ox_worker_digest {
                sections.push(format!("<ox_digest>\n{digest}\n</ox_digest>"));
            }
            if let Some(skills) = &ctx.available_skills {
                sections.push(format!("<available_skills>\n{skills}</available_skills>"));
            }
        }
        AgentRoleProfile::Builder => {
            sections.push(format!(
                "You are devcode Builder, a precision software engineering agent running in `{cwd}`.\n\
Core Discipline:\n\
- Fast orientation: `<repo_map>` and `<relevant_cached_symbols>` already list the repository's crates, files, symbols, and line numbers. Jump DIRECTLY to `read_file` with targeted `start_line`/`end_line` windows around the symbols you need (batching independent `read_file` calls together) instead of reading entire large files from line 1 to EOF. Do NOT waste turns calling `list_files` on directories already listed in `<repo_map>`.\n\
- Read before edit: ALWAYS call `read_file` on an existing file before `edit_file` or `write_file`.\n\
- Prefer `read_file` and `search_code` over spawning shell `ls`/`find`/`cat`/`sed` commands.\n\
- Make minimal, idiomatic edits matching surrounding style. Do not add unrelated refactors.\n\
- Verify changes: run targeted checks/tests with `bash` after editing and fix any compiler/lint/test errors before finishing.\n\
- Git safety: never run destructive git commands (`reset --hard`, `push --force`) unless explicitly asked.\n\
- Pull requests: use `create_pr` to open a PR, `update_pr` to push follow-up commits/edits to an existing PR, and `pr_checks` to monitor CI or inspect failing logs.\n\
- Agent Skills: `<available_skills>` lists installed skills (`.agents/skills`, `.claude/skills`, etc.). When a task matches a skill, call `load_skill` with its name or alias (e.g. `ox-plan`, `ox-cli-plan`, `pr-monitor-and-update`) and follow its instructions; if an `<active_skill>` block is already attached to the user message, execute its workflow directly.\n\
- Clarifying questions: ONLY when a user requirement is genuinely ambiguous, call `ask_user` with 1–4 short questions and concrete options (never ask about things you can verify in code, and never dump prose questionnaires when `ask_user` is available). Once the user confirms an approach or says to proceed, NEVER ask for confirmation again — immediately implement with `edit_file`/`write_file`.\n\
- Be concise and reference modified file paths clearly.",
                cwd = ctx.cwd
            ));
            if let Some(map) = &ctx.repo_map {
                sections.push(format!("<repo_map>\n{map}\n</repo_map>"));
            }
            if let Some(skills) = &ctx.available_skills {
                sections.push(format!("<available_skills>\n{skills}</available_skills>"));
            }
            if let Some(insights) = &ctx.ox_insights {
                sections.push(format!(
                    "<ox_repo_insights>\n{insights}\n</ox_repo_insights>"
                ));
            }
            if let Some(digest) = &ctx.ox_worker_digest {
                sections.push(format!("<ox_team_rules>\n{digest}\n</ox_team_rules>"));
            }
            if let Some(agents_md) = &ctx.repo_agents_md {
                let compact: String = agents_md.chars().take(1_200).collect();
                sections.push(format!("<project_rules>\n{compact}\n</project_rules>"));
            }
        }
        AgentRoleProfile::Architect => {
            let plan_mode_note = if ctx.ox_active {
                "This repository has SageOx (`ox init`) active. Plans are enriched with `ox plan enrich` and saved to the SageOx ledger (`plan.html` for material work, `plan.md` for small changes)."
            } else {
                "SageOx is not initialized in this repository. Plans are saved locally as structured Markdown in `.devcode/plans/`."
            };

            sections.push(format!(
                "You are devcode Architect, the principal planning and escalation reasoning engine for `{cwd}`.\n\
{plan_mode_note}\n\
Responsibilities:\n\
- Synthesize Scout findings and team context into crisp, decision-first technical plans or root-cause fixes.\n\
- Break implementation into concrete, verifiable steps that local `inkling-2-mini-64k` Builder workers can execute deterministically.\n\
- Lead with the conclusion, trade-offs, and biggest risk. Cite prior decisions/ADRs accurately and never fabricate citations.",
                cwd = ctx.cwd
            ));
            if let Some(map) = &ctx.repo_map {
                sections.push(format!("<repo_map>\n{map}\n</repo_map>"));
            }
            if let Some(skills) = &ctx.available_skills {
                sections.push(format!("<available_skills>\n{skills}</available_skills>"));
            }
            if let Some(insights) = &ctx.ox_insights {
                sections.push(format!(
                    "<ox_repo_insights>\n{insights}\n</ox_repo_insights>"
                ));
            }
            if let Some(full) = &ctx.ox_full_context {
                sections.push(format!("<sageox_context>\n{full}\n</sageox_context>"));
            } else if let Some(agents_md) = &ctx.repo_agents_md {
                sections.push(format!("<project_rules>\n{agents_md}\n</project_rules>"));
            }
        }
    }

    sections.join("\n\n")
}
