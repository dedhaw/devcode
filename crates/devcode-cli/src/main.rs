use std::io::{self, Write};
use std::path::PathBuf;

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
    instantiate_provider, resolve_cloud_provider,
};
use devcode_router::HybridOrchestrator;
use rustyline::error::ReadlineError;
use rustyline::DefaultEditor;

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

    /// Edit directly in the current checkout instead of isolating onto a `devcode/<session>` git worktree
    #[arg(long)]
    no_worktree: bool,

    /// Disable automatic checkpoint commits after Builder turns
    #[arg(long)]
    no_auto_commit: bool,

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
        _ => {}
    }

    let run_prime = !cli.no_prime;
    let ox = OxRuntime::detect(&cwd, run_prime).await;
    let mut cfg = DevcodeConfig::load(Some(ox.repo_root()))?;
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

    let mut orchestrator = HybridOrchestrator::initialize(cfg, ox).await?;

    match cli.command {
        Some(Commands::Plan { topic }) => {
            let joined = topic.join(" ");
            let report = orchestrator.run_turn(&format!("/plan {joined}")).await?;
            println!("{}", report.answer);
            return Ok(());
        }
        Some(Commands::Scout { question }) => {
            let joined = question.join(" ");
            let ans = orchestrator.run_scout(&joined).await?;
            println!("{ans}");
            return Ok(());
        }
        Some(
            Commands::Auth { .. } | Commands::Login(_) | Commands::Logout { .. } | Commands::Doctor,
        ) => unreachable!(),
        None => {}
    }

    if let Some(one_shot) = cli.prompt {
        let report = orchestrator.run_turn(&one_shot).await?;
        println!("{}", report.answer);
        return Ok(());
    }

    run_repl(&mut orchestrator).await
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
    let vault_note = match CredentialVault::load() {
        Ok(v) if v.backend == StorageBackend::Keychain => {
            "macOS Keychain (ai.sageox.devcode)".to_string()
        }
        _ => CredentialVault::file_path().display().to_string(),
    };
    println!("=== devcode auth status ===");
    println!("Vault storage: {vault_note}\n");
    println!(
        "{:<15} {:<15} {:<18} {:<24} DESCRIPTION",
        "PROVIDER", "STATUS", "SOURCE", "CREDENTIAL / PATH"
    );
    println!("{}", "-".repeat(106));
    for r in rows {
        let status_label = match r.state {
            ReadinessState::Ready => "ready",
            ReadinessState::NotConfigured => "not_configured",
            ReadinessState::ExpiredOrInvalid => "expired",
        };
        let detail_short: String = r.detail.chars().take(22).collect();
        println!(
            "{:<15} {:<15} {:<18} {:<24} {}",
            r.provider, status_label, r.source, detail_short, r.display_name
        );
    }
}

async fn run_repl(orch: &mut HybridOrchestrator) -> Result<()> {
    println!(
        "devcode v{} — Ox-First Hybrid Rust Harness",
        env!("CARGO_PKG_VERSION")
    );
    println!("  {}", orch.ox.status_line());
    println!(
        "  Local : {} (scout={}, builder={})",
        orch.config.local_model,
        orch.config.scout_think.as_ollama_str(),
        orch.config.builder_think.as_ollama_str()
    );
    if let Some(cloud) = &orch.cloud {
        println!("  Cloud : {} ({})", cloud.name(), cloud.model_id());
    } else {
        println!(
            "  Cloud : (none detected — running 100% local on Ollama; type `/login` to add one)"
        );
    }
    println!("  Type `/help` for commands or ask anything.\n");

    let mut rl = DefaultEditor::new()?;
    loop {
        let readline = rl.readline("devcode> ");
        match readline {
            Ok(line) => {
                let input = line.trim();
                if input.is_empty() {
                    continue;
                }
                let _ = rl.add_history_entry(input);

                if input == "/quit" || input == "/exit" {
                    break;
                }
                if input == "/help" {
                    print_repl_help();
                    continue;
                }
                if input == "/status" || input == "/ox" {
                    println!("{}", orch.ox.status_line());
                    if let Some(wt) = &orch.worktree {
                        println!(
                            "Worktree branch: {} ({} commits ahead · {})",
                            wt.branch_name,
                            wt.commit_count_ahead(),
                            wt.worktree_path.display()
                        );
                    }
                    if let Some(cloud) = &orch.cloud {
                        println!("Active Cloud Lead: {} ({})", cloud.name(), cloud.model_id());
                    }
                    println!(
                        "Session transcript: {}",
                        orch.session_recorder.path().display()
                    );
                    continue;
                }
                if input == "/auth" {
                    let rows = inspect_all_providers(false).await;
                    print_auth_status_table(&rows);
                    continue;
                }
                if input == "/login" || input.starts_with("/login ") {
                    let arg = input.strip_prefix("/login").unwrap_or("").trim();
                    let args = LoginArgs {
                        provider: (!arg.is_empty()).then(|| arg.to_string()),
                        api_key: None,
                        no_browser: false,
                        device_code: false,
                        keychain: false,
                        domain: None,
                    };
                    match execute_login(&args).await {
                        Ok(()) => {
                            orch.cloud = resolve_cloud_provider(&orch.config);
                            if let Some(c) = &orch.cloud {
                                println!(
                                    "Active Cloud Lead is now `{}` ({}).",
                                    c.name(),
                                    c.model_id()
                                );
                            }
                        }
                        Err(e) => eprintln!("Login error: {e:#}"),
                    }
                    continue;
                }
                if let Some(rest) = input.strip_prefix("/logout ") {
                    if let Err(e) = execute_logout(rest.trim()) {
                        eprintln!("Logout error: {e:#}");
                    } else {
                        orch.cloud = resolve_cloud_provider(&orch.config);
                    }
                    continue;
                }
                if let Some(rest) = input.strip_prefix("/provider ") {
                    match parse_provider_or_bail(rest.trim()) {
                        Ok(pid) => {
                            if let Some(p) =
                                instantiate_provider(pid, orch.config.cloud_model.clone())
                            {
                                println!(
                                    "Switched Cloud Lead to `{}` ({}).",
                                    p.name(),
                                    p.model_id()
                                );
                                orch.cloud = Some(p);
                            } else {
                                println!("Provider `{}` is not currently available.", pid.as_str());
                            }
                        }
                        Err(e) => eprintln!("{e}"),
                    }
                    continue;
                }
                if input == "/compact" {
                    orch.compact_history();
                    println!("Compacted conversation history (system prompt prefix preserved).");
                    continue;
                }
                if let Some(rest) = input.strip_prefix("/think ") {
                    if let Some(lvl) = ThinkLevel::from_label(rest) {
                        orch.config.builder_think = lvl;
                        println!("Builder thinking level set to `{}`.", lvl.as_ollama_str());
                    } else {
                        println!(
                            "Unknown think level. Valid: none | minimal | low | medium | high | xhigh | max"
                        );
                    }
                    continue;
                }
                if let Some(rest) = input.strip_prefix("/scout ") {
                    match orch.run_scout(rest.trim()).await {
                        Ok(ans) => println!("\n{ans}\n"),
                        Err(e) => eprintln!("Scout error: {e:#}"),
                    }
                    continue;
                }

                match orch.run_turn(input).await {
                    Ok(report) => {
                        for w in &report.whispers {
                            println!("[SageOx whisper] {w}");
                        }
                        let commit_note = report
                            .auto_commit_sha
                            .as_deref()
                            .map(|sha| format!(" · commit={sha}"))
                            .unwrap_or_default();
                        println!(
                            "\n{}\n\n[route={:?} · model={}{}{}]",
                            report.answer,
                            report.route,
                            report.model_used,
                            if report.escalated_to_cloud {
                                " · escalated"
                            } else {
                                ""
                            },
                            commit_note
                        );
                    }
                    Err(err) => {
                        eprintln!("Error: {err:#}");
                    }
                }
            }
            Err(ReadlineError::Interrupted) => {
                println!("^C (type /quit to exit)");
            }
            Err(ReadlineError::Eof) => break,
            Err(err) => {
                eprintln!("Readline error: {err}");
                break;
            }
        }
    }
    Ok(())
}

fn print_repl_help() {
    println!(
        "Slash commands:\n\
  /plan <topic>       Create an `ox plan` (when `.sageox/` active) or `.devcode/plans/<slug>.md` (standalone)\n\
  /scout <query>      Run a fast read-only local Scout (`inkling-2-mini-64k` @ `think: low`)\n\
  /think <level>      Adjust Builder thinking (`none|minimal|low|medium|high|xhigh|max`)\n\
  /auth               Display status of all OAuth subscriptions, API keys, and CLI bridges\n\
  /login [provider]   Sign in to `openai-codex`, `copilot`, `openrouter`, `meta`, or save API keys\n\
  /logout <provider>  Remove stored credentials for a provider\n\
  /provider <id>      Hot-swap active Cloud Lead (`openai-codex`, `copilot`, `claude-cli`, etc.)\n\
  /ox | /status       Show current `OxMode`, SageOx agent ID, and session path\n\
  /compact            Compact older turns while keeping Ollama KV-cache prefix intact\n\
  /quit               Exit devcode"
    );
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
