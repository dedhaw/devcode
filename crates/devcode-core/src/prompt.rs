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
    /// Compact (<300 token) rules/conventions digest for local Inkling workers.
    pub ox_worker_digest: Option<String>,
    /// Rich team knowledge + session guidance for the Subscription Architect.
    pub ox_full_context: Option<String>,
    /// Standalone `AGENTS.md` / `CLAUDE.md` content when `ox` is not active.
    pub repo_agents_md: Option<String>,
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
- Prefer `search_code` (uses SageOx CodeDB when indexed, falling back to ripgrep) before reading full files.\n\
- Read only targeted line ranges needed to answer the question.\n\
- Never speculate about unread files. Return a tight brief (<25 lines) with exact file paths, line ranges, and key symbols.",
                cwd = ctx.cwd
            ));
            if let Some(digest) = &ctx.ox_worker_digest {
                sections.push(format!("<ox_digest>\n{digest}\n</ox_digest>"));
            }
        }
        AgentRoleProfile::Builder => {
            sections.push(format!(
                "You are devcode Builder, a precision software engineering agent running in `{cwd}`.\n\
Core Discipline:\n\
- Read before edit: ALWAYS call `read_file` on an existing file before `edit_file` or `write_file`.\n\
- Prefer `search_code` over blind shell grepping.\n\
- Make minimal, idiomatic edits matching surrounding style. Do not add unrelated refactors.\n\
- Verify changes: run targeted checks/tests with `bash` after editing and fix any compiler/lint/test errors before finishing.\n\
- Git safety: never run destructive git commands (`reset --hard`, `push --force`) unless explicitly asked.\n\
- Pull requests: use the dedicated `create_pr` tool (not raw `gh pr create` in `bash`) when asked to open a PR.\n\
- Be concise and reference modified file paths clearly.",
                cwd = ctx.cwd
            ));
            if let Some(digest) = &ctx.ox_worker_digest {
                sections.push(format!("<ox_team_rules>\n{digest}\n</ox_team_rules>"));
            } else if let Some(agents_md) = &ctx.repo_agents_md {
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
            if let Some(full) = &ctx.ox_full_context {
                sections.push(format!("<sageox_context>\n{full}\n</sageox_context>"));
            } else if let Some(agents_md) = &ctx.repo_agents_md {
                sections.push(format!("<project_rules>\n{agents_md}\n</project_rules>"));
            }
        }
    }

    sections.join("\n\n")
}
