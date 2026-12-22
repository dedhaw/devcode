mod composer;
mod dock;
mod resume;
mod setup;
mod ui;

use std::fmt::Write as FmtWrite;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use devcode_core::{config::DevcodeConfig, ThinkLevel};
use devcode_ox::OxRuntime;
use devcode_providers::{
    auth::{
        check_single_provider, inspect_all_providers, login_provider, logout_provider,
        store::{CredentialVault, ProviderId, StorageBackend},
        LoginOptions, ReadinessState,
    },
    build_local_ollama_provider,
    cli_bridge::discover_cli_bridges,
    instantiate_provider, resolve_cloud_provider, ModelProvider,
};
use devcode_router::{HybridOrchestrator, TaskRouteKind};

use crate::composer::ComposerAction;
use crate::dock::ReplDock;
use crate::ui::{print_repl_banner, SpinnerTask, TurnUiSession};

#[derive(Debug, Parser)]
#[command(
    name = "devcode",
    version,
    about = "Lightweight Ox-first hybrid Rust coding harness (inkling-2-mini-64k + cloud subscriptions)",
    after_help = "Examples:\n  devcode                                   Start interactive REPL\n  devcode auth status                       Show all OAuth, API key, & CLI subscription states\n  devcode auth login openai-codex           Sign in with ChatGPT Plus/Pro (PKCE or --device-code)\n  devcode auth login copilot --keychain     Sign in with GitHub Copilot into macOS Keychain\n  devcode auth login openrouter             Sign in with OpenRouter PKCE OAuth\n  devcode scout \"Where is OxMode?\"          Fast local read-only search (think: low)\n  devcode plan \"Add SSE streaming\"          Creates `ox plan` if .sageox/ exists, else .devcode/plans/*.md"
)]
struct Cli {
    /// Run a single prompt non-interactively and exit
    #[arg(short = 'p', long = "prompt")]
    prompt: Option<String>,

    /// Override local Ollama model (default: inkling-2-mini-64k:latest)
    #[arg(long)]
    local_model: Option<String>,

    /// Override cloud backend (auto | openai-codex | copilot | openrouter | meta | anthropic | gemini | openai | claude-cli | codex-cli | gemini-cli)
    #[arg(long)]
    cloud: Option<String>,

    /// Skip running `ox agent prime` on startup (fast offline startup)
    #[arg(long)]
    no_prime: bool,

    /// Show per-step `[n/max]` badges (hidden by default)
    #[arg(long)]
    debug: bool,

    /// Sticky session mode: `plan` (always plan first) or `build` (always build, never auto-scout)
    #[arg(long, value_parser = ["plan", "build"])]
    mode: Option<String>,

    /// Edit directly in the current checkout instead of isolating onto a `devcode/<session>` git worktree
    #[arg(long)]
    no_worktree: bool,

    /// Disable automatic checkpoint commits after Builder turns
    #[arg(long)]
    no_auto_commit: bool,

    /// Disable automatic SageOx session recording (enabled by default in `.sageox/` repos)
    #[arg(long)]
    no_ox_record: bool,

    /// Working directory
    #[arg(short = 'C', long)]
    cwd: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Manage OAuth subscriptions, macOS Keychain / auth.json credentials, and CLI bridges
    Auth {
        #[command(subcommand)]
        action: AuthAction,
    },
    /// Shortcut alias for `devcode auth login`
    Login(LoginArgs),
    /// Shortcut alias for `devcode auth logout`
    Logout {
        /// Provider to remove stored credentials for
        provider: String,
    },
    /// Create an adaptive plan (`ox plan` in SageOx repos, `.devcode/plans/*.md` otherwise)
    Plan {
        /// Topic or feature description to plan
        topic: Vec<String>,
    },
    /// Run a fast local Scout query (`inkling-2-mini-64k` @ `think: low`)
    Scout {
        /// Codebase question to investigate
        question: Vec<String>,
    },
    /// Inspect SageOx (`OxMode`), Ollama (`inkling-2-mini-64k`), and Subscription readiness
    Doctor,
    /// Configure orchestrator / coding / research agents (run automatically on first interactive launch)
    Setup {
        /// Reconfigure even if already set up
        #[arg(long)]
        force: bool,
        /// Only offer local Ollama agents (skip cloud/CLI choices)
        #[arg(long)]
        local_only: bool,
    },
}

#[derive(Debug, Subcommand)]
enum AuthAction {
    /// Sign in to an OAuth subscription (`openai-codex`, `copilot`, `openrouter`, `meta`), save an API key, or delegate CLI login
    Login(LoginArgs),
    /// Remove stored credentials for a provider from Keychain / `auth.json`
    Logout { provider: String },
    /// Display readiness across all supported OAuth, API key, and CLI providers
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Check credential readiness (refreshes expiring OAuth tokens unless `--no-refresh`; exits 0=ready, 1=missing, 2=invalid)
    Check {
        #[arg(long, short = 'P')]
        provider: Option<String>,
        #[arg(long)]
        no_refresh: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Clone, Args)]
struct LoginArgs {
    /// Provider (`openai-codex` | `copilot` | `openrouter` | `meta` | `anthropic` | `gemini` | `openai` | `ollama-cloud` | `claude-cli` | `codex-cli` | `gemini-cli`)
    provider: Option<String>,

    /// Save an API key instead of running browser/device OAuth (prompts interactively if no value passed)
    #[arg(long, num_args = 0..=1, default_missing_value = "")]
    api_key: Option<String>,

    /// Do not auto-open a browser window
    #[arg(long)]
    no_browser: bool,

    /// Use RFC 8628 headless device-code login where supported (`openai-codex`, `copilot`, `meta`)
    #[arg(long)]
    device_code: bool,

    /// Store credentials in macOS Keychain instead of `~/.config/devcode/auth.json`
    #[arg(long)]
    keychain: bool,

    /// GitHub Enterprise hostname for Copilot OAuth (e.g. `company.ghe.com`)
    #[arg(long)]
    domain: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();
    let cwd = cli
        .cwd
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    match &cli.command {
        Some(Commands::Auth { action }) => return handle_auth_action(action).await,
        Some(Commands::Login(args)) => return execute_login(args).await,
        Some(Commands::Logout { provider }) => return execute_logout(provider),
        Some(Commands::Doctor) => return run_doctor(&cwd).await,
        Some(Commands::Setup { force, local_only }) => {
            let cfg = setup::run_setup(*force, *local_only).await?;
            println!(
                "\nActive agents: research={} · coding={} · orchestrator={}",
                cfg.research_model(),
                cfg.coding_model(),
                cfg.orchestrator_backend()
            );
            return Ok(());
        }
        _ => {}
    }

    // First interactive launch with no config file: configure agents first.
    let setup_cfg = setup::maybe_first_run_setup(Some(&cwd)).await;
    let run_prime = !cli.no_prime;
    let prime_spinner = if run_prime && cwd.join(".sageox").is_dir() {
        Some(SpinnerTask::start("Priming SageOx team context…"))
    } else {
        None
    };
    let mut ox = OxRuntime::detect(&cwd, run_prime).await;
    if let Some(sp) = prime_spinner {
        if ox.is_active() {
            sp.finish_receipt("SageOx team context primed");
        } else {
            sp.finish_clear();
        }
    }

    let ran_setup = setup_cfg.is_some();
    let mut cfg = match setup_cfg {
        Some(cfg) => cfg,
        None => DevcodeConfig::load(Some(ox.repo_root()))?,
    };
    if !ran_setup && cfg.setup_completed {
        cfg.sync_legacy_from_agents();
    }
    if let Some(m) = cli.local_model {
        cfg.local_model = m;
    }
    if let Some(c) = cli.cloud {
        cfg.cloud_backend = c;
    }
    if cli.no_worktree {
        cfg.auto_worktree = false;
    }
    if cli.no_auto_commit {
        cfg.auto_commit = false;
    }
    if cli.no_ox_record {
        cfg.ox_record = false;
    }
    ox.set_recording_enabled(cfg.ox_record);
    if ox.is_recording() {
        ox.ensure_recording_started().await;
    }

    let mut orchestrator = HybridOrchestrator::initialize(cfg, ox).await?;
    orchestrator.debug = cli.debug;
    if let Some(mode) = &cli.mode {
        if let Some(route) = parse_mode(mode) {
            orchestrator.session_mode = Some(route);
        }
    }

    match cli.command {
        Some(Commands::Plan { topic }) => {
            let joined = topic.join(" ");
            let ui = TurnUiSession::start(orchestrator.debug);
            let report = orchestrator
                .run_turn_with_sink(&format!("/plan {joined}"), &ui)
                .await?;
            ui.finish_turn(&report);
            orchestrator.finalize_session().await;
            return Ok(());
        }
        Some(Commands::Scout { question }) => {
            let joined = question.join(" ");
            let started = Instant::now();
            let ui = TurnUiSession::start(orchestrator.debug);
            let ans = orchestrator.run_scout_with_sink(&joined, &ui).await?;
            let ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(0);
            ui.finish_scout_only(
                &ans,
                ms,
                orchestrator.local.model_id(),
                orchestrator.config.scout_think,
            );
            orchestrator.ox.log_session_entry("user", &joined).await;
            orchestrator.ox.log_session_entry("assistant", &ans).await;
            orchestrator.finalize_session().await;
            return Ok(());
        }
        Some(
            Commands::Auth { .. }
            | Commands::Login(_)
            | Commands::Logout { .. }
            | Commands::Doctor
            | Commands::Setup { .. },
        ) => unreachable!(),
        None => {}
    }

    if let Some(one_shot) = cli.prompt {
        let ui = TurnUiSession::start(orchestrator.debug);
        let report = orchestrator.run_turn_with_sink(&one_shot, &ui).await?;
        ui.finish_turn(&report);
        orchestrator.finalize_session().await;
        return Ok(());
    }

    let repl_res = run_repl(&mut orchestrator).await;
    orchestrator.finalize_session().await;
    repl_res
}

/// Parses a mode name into a route: `plan` -> PlanFirst, `build` -> LocalBuilderWithEscalation.
#[must_use]
fn parse_mode(s: &str) -> Option<TaskRouteKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "plan" => Some(TaskRouteKind::PlanFirst),
        "build" => Some(TaskRouteKind::LocalBuilderWithEscalation),
        _ => None,
    }
}

#[must_use]
fn mode_label(route: TaskRouteKind) -> &'static str {
    match route {
        TaskRouteKind::PlanFirst => "plan",
        TaskRouteKind::LocalBuilderWithEscalation => "build",
        TaskRouteKind::ScoutOnly => "scout",
    }
}

async fn handle_auth_action(action: &AuthAction) -> Result<()> {
    match action {
        AuthAction::Login(args) => execute_login(args).await,
        AuthAction::Logout { provider } => execute_logout(provider),
        AuthAction::Status { json } => {
            let rows = inspect_all_providers(false).await;
            if *json {
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else {
                print_auth_status_table(&rows);
            }
            Ok(())
        }
        AuthAction::Check {
            provider,
            no_refresh,
            json,
        } => {
            let allow_refresh = !*no_refresh;
            if let Some(raw_p) = provider {
                let pid = parse_provider_or_bail(raw_p)?;
                let st = check_single_provider(pid, allow_refresh).await;
                if *json {
                    println!("{}", serde_json::to_string_pretty(&st)?);
                } else {
                    println!(
                        "{:<14} {:<16} source={:<14} {}",
                        st.provider,
                        format!("{:?}", st.state),
                        st.source,
                        st.detail
                    );
                }
                match st.state {
                    ReadinessState::Ready => Ok(()),
                    ReadinessState::NotConfigured => std::process::exit(1),
                    ReadinessState::ExpiredOrInvalid => std::process::exit(2),
                }
            } else {
                let rows = inspect_all_providers(allow_refresh).await;
                if *json {
                    println!("{}", serde_json::to_string_pretty(&rows)?);
                } else {
                    print_auth_status_table(&rows);
                }
                if rows.iter().any(|r| r.state == ReadinessState::Ready) {
                    Ok(())
                } else {
                    std::process::exit(1);
                }
            }
        }
    }
}

async fn execute_login(args: &LoginArgs) -> Result<()> {
    let pid = match &args.provider {
        Some(raw) => parse_provider_or_bail(raw)?,
        None => prompt_provider_selection()?,
    };

    let (api_key, prompt_api_key) = match &args.api_key {
        Some(v) if v.is_empty() => (None, true),
        Some(v) => (Some(v.clone()), false),
        None => (None, false),
    };

    let opts = LoginOptions {
        api_key,
        prompt_api_key,
        no_browser: args.no_browser,
        device_code: args.device_code,
        use_keychain: args.keychain,
        enterprise_domain: args.domain.clone(),
    };

    let msg = login_provider(pid, &opts).await?;
    println!("{msg}");
    Ok(())
}

fn execute_logout(raw_provider: &str) -> Result<()> {
    let pid = parse_provider_or_bail(raw_provider)?;
    let msg = logout_provider(pid)?;
    println!("{msg}");
    Ok(())
}

fn parse_provider_or_bail(raw: &str) -> Result<ProviderId> {
    ProviderId::parse(raw).ok_or_else(|| {
        let valid: Vec<&str> = ProviderId::ALL.iter().map(|p| p.as_str()).collect();
        anyhow::anyhow!(
            "unknown provider `{raw}`. Valid providers: {}",
            valid.join(", ")
        )
    })
}

fn prompt_provider_selection() -> Result<ProviderId> {
    println!("Select a provider to authenticate:\n");
    for (idx, p) in ProviderId::ALL.iter().enumerate() {
        println!(
            "  {:>2}) {:<15} — {}",
            idx + 1,
            p.as_str(),
            p.display_name()
        );
    }
    print!("\nEnter number or provider ID [1]: ");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(ProviderId::OpenaiCodex);
    }
    if let Ok(num) = trimmed.parse::<usize>() {
        if (1..=ProviderId::ALL.len()).contains(&num) {
            return Ok(ProviderId::ALL[num - 1]);
        }
    }
    parse_provider_or_bail(trimmed)
}

fn print_auth_status_table(rows: &[devcode_providers::auth::ProviderAuthStatus]) {
    println!("{}", format_auth_status_table(rows));
}

fn format_auth_status_table(rows: &[devcode_providers::auth::ProviderAuthStatus]) -> String {
    let vault_note = match CredentialVault::load() {
        Ok(v) if v.backend == StorageBackend::Keychain => {
            "macOS Keychain (ai.sageox.devcode)".to_string()
        }
        _ => CredentialVault::file_path().display().to_string(),
    };
    let mut out = String::new();
    let _ = writeln!(out, "=== devcode auth status ===");
    let _ = writeln!(out, "Vault storage: {vault_note}\n");
    let _ = writeln!(
        out,
        "{:<15} {:<15} {:<18} {:<24} DESCRIPTION",
        "PROVIDER", "STATUS", "SOURCE", "CREDENTIAL / PATH"
    );
    let _ = writeln!(out, "{}", "-".repeat(106));
    for r in rows {
        let status_label = match r.state {
            ReadinessState::Ready => "ready",
            ReadinessState::NotConfigured => "not_configured",
            ReadinessState::ExpiredOrInvalid => "expired",
        };
        let detail_short: String = r.detail.chars().take(22).collect();
        let _ = writeln!(
            out,
            "{:<15} {:<15} {:<18} {:<24} {}",
            r.provider, status_label, r.source, detail_short, r.display_name
        );
    }
    out
}

async fn run_repl(orch: &mut HybridOrchestrator) -> Result<()> {
    print_repl_banner(orch);

    let mut dock = ReplDock::enter(orch.config.builder_think, orch.debug)?;
    dock.set_context(crate::dock::DockContext {
        session_id: orch.session_recorder.session_id.clone(),
        cloud_name: orch.cloud.as_ref().map(|c| c.name().to_string()),
        ox_label: orch.ox.status_line(),
        agents: [
            (
                devcode_core::config::AgentKind::Research,
                &orch.config.agents.research,
            ),
            (
                devcode_core::config::AgentKind::Coding,
                &orch.config.agents.coding,
            ),
            (
                devcode_core::config::AgentKind::Orchestrator,
                &orch.config.agents.orchestrator,
            ),
        ]
        .into_iter()
        .map(|(kind, a)| crate::dock::DockAgent {
            label: kind.label().to_string(),
            model: a.model.clone().unwrap_or_else(|| a.backend.clone()),
        })
        .collect(),
        worktree: orch.worktree.as_ref().map(|wt| crate::dock::DockWorktree {
            branch: wt.branch_name.clone(),
            path: wt.worktree_path.clone(),
            base_ref: wt.base_ref.clone(),
            ahead: 0,
        }),
        top_bar_template: orch.config.ui.top_bar_template.clone(),
        top_bar_enabled: orch.config.ui.top_bar,
        bottom_bar_enabled: orch.config.ui.bottom_bar,
    });
    dock.set_skills(orch.skills.list());
    let mut idle_tick = tokio::time::interval(Duration::from_millis(250));

    loop {
        let next_input = if let Some(queued) = dock.pop_next_queued() {
            queued
        } else {
            tokio::select! {
                _ = idle_tick.tick() => {
                    dock.tick_animation();
                    continue;
                }
                maybe_ev = dock.next_event() => {
                    let Some(ev) = maybe_ev else { break; };
                    match dock.handle_term_event(ev, false) {
                        ComposerAction::Submit(line) => line,
                        ComposerAction::ToggleMode => {
                            let next = orch.toggle_next_turn_mode();
                            dock.print_block(&format!(
                                "  Next turn mode: `{}` (one-shot, Shift+Tab to toggle)\n",
                                mode_label(next)
                            ));
                            continue;
                        }
                        ComposerAction::Exit => break,
                        _ => continue,
                    }
                }
            }
        };

        let input = next_input.trim();
        if input.is_empty() {
            continue;
        }

        if input == "/quit" || input == "/exit" {
            break;
        }
        if input == "/help" {
            dock.print_block(&format!("{}\n", repl_help_text()));
            continue;
        }
        if input == "/status" || input == "/stats" || input == "/ox" {
            let est_ctx = orch.estimated_context_tokens();
            let max_ctx = u64::try_from(orch.config.local_num_ctx).unwrap_or(98_304);
            let ctx_pct = ((est_ctx * 100) / max_ctx.max(1)).min(100);
            let mut info = format!("  {}\n", orch.ox.status_line());
            if let Some(wt) = &orch.worktree {
                let _ = writeln!(
                    info,
                    "  Worktree branch  : {} ({} commits ahead · {})",
                    wt.branch_name,
                    wt.commit_count_ahead(),
                    wt.worktree_path.display()
                );
            }
            let _ = writeln!(
                info,
                "  Context budget   : ~{:.1}k / {:.1}k tok ({ctx_pct}%) · {} messages · {} files read",
                est_ctx as f64 / 1_000.0,
                max_ctx as f64 / 1_000.0,
                orch.history.len(),
                orch.tools.read_tracker.read_count()
            );
            let _ = writeln!(
                info,
                "  Local model      : {} (scout={} · build={} · steps={}/{})",
                orch.config.local_model,
                orch.config.scout_think.as_ollama_str(),
                orch.config.builder_think.as_ollama_str(),
                orch.config.scout_max_steps,
                orch.config.builder_max_steps
            );
            if let Some(cloud) = &orch.cloud {
                let _ = writeln!(
                    info,
                    "  Active Cloud Lead: {} ({})",
                    cloud.name(),
                    cloud.model_id()
                );
            }
            let _ = writeln!(
                info,
                "  Session transcript: {}",
                orch.session_recorder.path().display()
            );
            dock.print_block(&info);
            continue;
        }
        if input == "/auth" {
            let rows = inspect_all_providers(false).await;
            dock.print_block(&format_auth_status_table(&rows));
            continue;
        }
        if input == "/login" || input.starts_with("/login ") {
            let arg = input
                .strip_prefix("/login")
                .unwrap_or("")
                .trim()
                .to_string();
            let args = LoginArgs {
                provider: (!arg.is_empty()).then_some(arg),
                api_key: None,
                no_browser: false,
                device_code: false,
                keychain: false,
                domain: None,
            };
            let login_res = dock.run_suspended(|| execute_login(&args)).await;
            match login_res {
                Ok(()) => {
                    orch.cloud = resolve_cloud_provider(&orch.config);
                    if let Some(c) = &orch.cloud {
                        dock.print_block(&format!(
                            "  Active Cloud Lead is now `{}` ({}).\n",
                            c.name(),
                            c.model_id()
                        ));
                    }
                }
                Err(e) => dock.print_error(&format!("Login error: {e:#}")),
            }
            continue;
        }
        if let Some(rest) = input.strip_prefix("/logout ") {
            match execute_logout(rest.trim()) {
                Ok(()) => {
                    orch.cloud = resolve_cloud_provider(&orch.config);
                }
                Err(e) => dock.print_error(&format!("Logout error: {e:#}")),
            }
            continue;
        }
        if let Some(rest) = input.strip_prefix("/provider ") {
            match parse_provider_or_bail(rest.trim()) {
                Ok(pid) => {
                    if let Some(p) = instantiate_provider(pid, orch.config.cloud_model.clone()) {
                        let msg = format!(
                            "  Switched Cloud Lead to `{}` ({}).\n",
                            p.name(),
                            p.model_id()
                        );
                        orch.cloud = Some(p);
                        dock.print_block(&msg);
                    } else {
                        dock.print_error(&format!(
                            "Provider `{}` is not currently available.",
                            pid.as_str()
                        ));
                    }
                }
                Err(e) => dock.print_error(&format!("{e}")),
            }
            continue;
        }
        if input == "/compact" {
            orch.compact_history();
            dock.print_block(
                "  Compacted conversation history (system prompt prefix preserved).\n",
            );
            continue;
        }
        if input == "/resume" || input.starts_with("/resume ") {
            let arg = input
                .strip_prefix("/resume")
                .unwrap_or("")
                .trim()
                .to_string();
            let target = if arg.is_empty() {
                resume::pick_session()
            } else if let Some(rest) = arg.strip_prefix("ox ") {
                Some(resume::ResumeTarget::Ox(rest.trim().to_string()))
            } else {
                Some(resume::ResumeTarget::Devcode(arg))
            };
            match target {
                None => {
                    dock.print_block("  No sessions to resume.\n");
                }
                Some(resume::ResumeTarget::Devcode(id)) => {
                    match resume::resume_devcode(orch, &id) {
                        Ok(msg) => dock.print_block(&format!("  {msg}\n")),
                        Err(e) => dock.print_error(&format!("Resume error: {e:#}")),
                    }
                }
                Some(resume::ResumeTarget::Ox(id)) => match resume::resume_ox(&id) {
                    Ok(transcript) => dock.print_block(&format!("  {transcript}\n")),
                    Err(e) => dock.print_error(&format!("Resume error: {e:#}")),
                },
            }
            continue;
        }
        if input == "/clear" {
            orch.clear_history();
            dock.print_block("  Cleared conversation history (system prompt preserved).\n");
            continue;
        }
        if input == "/skills" || input.starts_with("/skills ") {
            let sub = input.strip_prefix("/skills").unwrap_or("").trim();
            if sub == "refresh" {
                orch.refresh_skills();
                dock.set_skills(orch.skills.list());
            }
            dock.print_block(&orch.skills.format_list_table());
            continue;
        }
        if input == "/map" || input.starts_with("/map ") {
            let sub = input.strip_prefix("/map").unwrap_or("").trim();
            if sub == "refresh" {
                orch.refresh_repo_map();
                dock.set_skills(orch.skills.list());
            }
            let mut report = orch.repo_cache.status_report();
            if let Some(notes) = orch.repo_cache.render_valid_notes(600) {
                let _ = writeln!(report, "\n  Cached Exploration Notes:\n{notes}");
            }
            dock.print_block(&report);
            continue;
        }
        if let Some(rest) = input.strip_prefix("/think ") {
            if let Some(lvl) = ThinkLevel::from_label(rest) {
                orch.config.builder_think = lvl;
                dock.set_think_level(lvl);
                dock.print_block(&format!(
                    "  Builder thinking level set to `{}`.\n",
                    lvl.as_ollama_str()
                ));
            } else {
                dock.print_error(
                    "Unknown think level. Valid: none | minimal | low | medium | high | xhigh | max",
                );
            }
            continue;
        }

        if input == "/mode" || input.starts_with("/mode ") {
            let arg = input.strip_prefix("/mode").unwrap_or("").trim();
            if arg.is_empty() {
                let current = orch
                    .next_turn_override
                    .map(mode_label)
                    .or_else(|| orch.session_mode.map(mode_label))
                    .unwrap_or("auto");
                dock.print_block(&format!(
                    "  Current mode: `{current}` (auto = classify per prompt)\n"
                ));
            } else if let Some(route) = parse_mode(arg) {
                orch.set_next_turn_override(Some(route));
                dock.print_block(&format!(
                    "  Next turn mode: `{}` (one-shot — Shift+Tab to toggle)\n",
                    mode_label(route)
                ));
            } else if matches!(arg, "clear" | "off" | "auto") {
                orch.set_next_turn_override(None);
                dock.print_block("  Next-turn mode override cleared (auto classify).\n");
            } else {
                dock.print_error("Usage: /mode plan | /mode build | /mode clear");
            }
            continue;
        }
        if let Some(rest) = input.strip_prefix("/scout ") {
            let query = rest.trim().to_string();
            dock.begin_turn(input);
            let started = Instant::now();
            let sink = dock.sink();
            let model_name = orch.local.model_id().to_string();
            let scout_think = orch.config.scout_think;
            let mut should_exit = false;

            let mut scout_ans_for_cache: Option<String> = None;
            let mut pending_toggle = false;
            {
                let scout_fut = orch.run_scout_with_sink(&query, &sink);
                tokio::pin!(scout_fut);
                let mut anim_tick = tokio::time::interval(Duration::from_millis(80));

                loop {
                    tokio::select! {
                        res = &mut scout_fut => {
                            match res {
                                Ok(ans) => {
                                    let ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(0);
                                    dock.finish_scout(&ans, ms, &model_name, scout_think);
                                    scout_ans_for_cache = Some(ans);
                                }
                                Err(e) => dock.print_error(&format!("Scout error: {e:#}")),
                            }
                            break;
                        }
                        _ = anim_tick.tick() => {
                            dock.tick_animation();
                        }
                        maybe_ev = dock.next_event() => {
                            let Some(ev) = maybe_ev else {
                                should_exit = true;
                                break;
                            };
                            match dock.handle_term_event(ev, true) {
                                ComposerAction::ToggleMode => {
                                    pending_toggle = true;
                                }
                                ComposerAction::Submit(queued_line) => {
                                    if queued_line == "/quit" || queued_line == "/exit" {
                                        should_exit = true;
                                        break;
                                    }
                                    dock.enqueue_prompt(queued_line);
                                }
                                ComposerAction::PopQueuedToEditor => {
                                    dock.pop_queued_to_editor();
                                }
                                ComposerAction::InterruptTurn => {
                                    dock.mark_interrupted();
                                    break;
                                }
                                ComposerAction::Exit => {
                                    should_exit = true;
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }

            if let Some(ans) = scout_ans_for_cache {
                orch.repo_cache.record_exploration_note(&query, &ans);
            }
            if pending_toggle {
                let next = orch.toggle_next_turn_mode();
                dock.print_block(&format!(
                    "  Next turn mode: `{}` (one-shot, Shift+Tab to toggle)\n",
                    mode_label(next)
                ));
            }
            if should_exit {
                break;
            }
            continue;
        }

        dock.begin_turn(input);
        let checkpoint = orch.history_checkpoint();
        let sink = dock.sink();
        let mut interrupted = false;
        let mut pending_toggle = false;
        let mut should_exit = false;

        {
            let turn_fut = orch.run_turn_with_sink(input, &sink);
            tokio::pin!(turn_fut);
            let mut anim_tick = tokio::time::interval(Duration::from_millis(80));

            loop {
                tokio::select! {
                    res = &mut turn_fut => {
                        match res {
                            Ok(report) => { dock.finish_turn(&report); dock.refresh_worktree(); }
                            Err(err) => dock.print_error(&format!("{err:#}")),
                        }
                        break;
                    }
                    _ = anim_tick.tick() => {
                        dock.tick_animation();
                    }
                    maybe_ev = dock.next_event() => {
                        let Some(ev) = maybe_ev else {
                            interrupted = true;
                            should_exit = true;
                            break;
                        };
                        match dock.handle_term_event(ev, true) {
                            ComposerAction::ToggleMode => {
                                pending_toggle = true;
                            }
                            ComposerAction::Submit(queued_line) => {
                                if queued_line == "/quit" || queued_line == "/exit" {
                                    interrupted = true;
                                    should_exit = true;
                                    break;
                                }
                                dock.enqueue_prompt(queued_line);
                            }
                            ComposerAction::PopQueuedToEditor => {
                                dock.pop_queued_to_editor();
                            }
                            ComposerAction::InterruptTurn => {
                                interrupted = true;
                                break;
                            }
                            ComposerAction::Exit => {
                                interrupted = true;
                                should_exit = true;
                                break;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        if pending_toggle {
            let next = orch.toggle_next_turn_mode();
            dock.print_block(&format!(
                "  Next turn mode: `{}` (one-shot, Shift+Tab to toggle)\n",
                mode_label(next)
            ));
        }

        if interrupted {
            orch.rollback_interrupted_turn(checkpoint);
            if !should_exit {
                dock.mark_interrupted();
            }
        }
        if should_exit {
            break;
        }
    }

    Ok(())
}

fn repl_help_text() -> &'static str {
    "Slash commands:\n\
  /mode [plan|build|clear]  Set next turn to plan-first or build (one-shot; bare `/mode` shows current)
  /plan <topic>       Create an `ox plan` (when `.sageox/` active) or `.devcode/plans/<slug>.md` (standalone)\n\
  /scout <query>      Run a fast read-only local Scout (`inkling-2-mini-64k` @ `think: low`)\n\
  /skills [refresh]   List (or reload) discovered Agent Skills from `.agents/skills/`, `.claude/skills/`, etc.\n\
  /<skill> [prompt]   Invoke an Agent Skill directly (e.g., `/ox-plan`, `/ox-recap`, `/pr-monitor-and-update`)\n\
  /think <level>      Adjust Builder thinking (`none|minimal|low|medium|high|xhigh|max`)\n\
  /auth               Display status of all OAuth subscriptions, API keys, and CLI bridges\n\
  /login [provider]   Sign in to `openai-codex`, `copilot`, `openrouter`, `meta`, or save API keys\n\
  /logout <provider>  Remove stored credentials for a provider\n\
  /provider <id>      Hot-swap active Cloud Lead (`openai-codex`, `copilot`, `claude-cli`, etc.)\n\
  /ox | /status       Show current `OxMode`, SageOx agent ID, and session path\n\
  /map [refresh]      Inspect or refresh the persistent file/symbol & exploration cache\n\
  /compact            Compact older turns while keeping Ollama KV-cache prefix intact\n\
  /clear              Clear conversation history (system prompt preserved)\n\
  /resume [id]        Resume a local devcode session (or `/resume ox <id>` to view an ox session)\n\
  /quit               Exit devcode\n\n\
Live Controls:\n\
  Enter (while busy)  Queue follow-up prompt (auto-runs when current turn completes)
  Ctrl+O             Toggle full thinking output (shown as a block under each `Thought` line)
  Shift+Tab          Toggle next turn between plan and build mode\n\
  Up / Alt+Up         Edit or pop queued follow-up prompt\n\
  Esc / Ctrl+C        Interrupt active turn immediately"
}

async fn run_doctor(cwd: &std::path::Path) -> Result<()> {
    println!("=== devcode doctor ===");
    let ox = OxRuntime::detect(cwd, false).await;
    println!("1. SageOx     : {}", ox.status_line());

    let cfg = DevcodeConfig::load(Some(ox.repo_root()))?;
    let ollama = build_local_ollama_provider(&cfg);
    match ollama.list_local_models().await {
        Ok(models) => {
            let has_target = models
                .iter()
                .any(|m| m == &cfg.local_model || m.starts_with("inkling-2-mini"));
            println!(
                "2. Ollama     : reachable at {} ({} local models; target `{}` installed={})",
                cfg.ollama_base_url,
                models.len(),
                cfg.local_model,
                has_target
            );
        }
        Err(e) => {
            println!("2. Ollama     : NOT reachable ({e})");
        }
    }

    let cli_bridges = discover_cli_bridges(cfg.cloud_model.clone());
    if cli_bridges.is_empty() {
        println!("3. Sub CLIs   : none found in PATH (`claude`, `codex`, `gemini`)");
    } else {
        let names: Vec<String> = cli_bridges
            .iter()
            .map(|b| format!("{} ({})", b.kind.provider_label(), b.binary_path.display()))
            .collect();
        println!("3. Sub CLIs   : {}", names.join(", "));
    }

    let auth_rows = inspect_all_providers(false).await;
    let ready_count = auth_rows
        .iter()
        .filter(|r| r.state == ReadinessState::Ready)
        .count();
    println!(
        "4. Auth Vault : {ready_count}/{} providers ready (run `devcode auth status` for full table)",
        auth_rows.len()
    );

    let resolved = resolve_cloud_provider(&cfg);
    if let Some(p) = resolved {
        println!("5. Cloud Lead : {} (model={})", p.name(), p.model_id());
    } else {
        println!("5. Cloud Lead : none configured (run `devcode auth login` to sign in)");
    }

    Ok(())
}
