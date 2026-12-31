mod composer;
mod dock;
mod resume;
mod setup;
mod ui;

use std::fmt::Write as FmtWrite;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use devcode_core::{
    config::{AgentConfig, AgentKind, DevcodeConfig},
    Message, ThinkLevel,
};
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
use crate::dock::{ReplDock, TermEvent};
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

    /// Sticky session mode: `plan` (always plan first), `build` (always build, never auto-scout)
    /// or `swarm` (the orchestrator writes work orders, the coding agent executes them)
    #[arg(long, value_parser = ["plan", "build", "swarm"])]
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
        /// Show installed local models, what they support and what they are used for, then exit
        #[arg(long)]
        list: bool,
        /// Accept the suggested (or current) assignment without prompts
        #[arg(long, short = 'y')]
        yes: bool,
        /// Skip loading and testing the chosen models
        #[arg(long)]
        no_test: bool,
        /// Use one local model for every role (no prompts)
        #[arg(long, value_name = "MODEL")]
        all: Option<String>,
        /// Orchestrator: a local model, a provider id (e.g. `claude-cli`) or `auto` (no prompts)
        #[arg(long, value_name = "MODEL|PROVIDER")]
        orchestrator: Option<String>,
        /// Coding agent: a local model (no prompts)
        #[arg(long, value_name = "MODEL")]
        coding: Option<String>,
        /// Research agent: a local model (no prompts)
        #[arg(long, value_name = "MODEL")]
        research: Option<String>,
        /// Thinking level for a role, e.g. `--think coding=medium` (repeatable)
        #[arg(long, value_name = "ROLE=LEVEL")]
        think: Vec<String>,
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

    install_terminal_panic_hook();

    let cli = Cli::parse();
    let cwd = resolve_cwd(cli.cwd.as_deref())?;
    if let Some(usage) = empty_one_shot_input(&cli) {
        let _ = writeln!(io::stderr(), "error: {usage}");
        std::process::exit(2);
    }
    let cloud_override = cli.cloud.as_deref().map(parse_cloud_flag).transpose()?;

    match &cli.command {
        Some(Commands::Auth { action }) => return handle_auth_action(action).await,
        Some(Commands::Login(args)) => return execute_login(args).await,
        Some(Commands::Logout { provider }) => return execute_logout(provider),
        Some(Commands::Doctor) => return run_doctor(&cwd, cli.local_model.as_deref()).await,
        Some(Commands::Setup {
            force,
            local_only,
            list,
            yes,
            no_test,
            all,
            orchestrator,
            coding,
            research,
            think,
        }) => {
            let opts = setup::SetupOptions {
                force: *force,
                local_only: *local_only,
                list: *list,
                yes: *yes,
                no_test: *no_test,
                all: all.clone(),
                orchestrator: orchestrator.clone(),
                coding: coding.clone(),
                research: research.clone(),
                think: think.clone(),
            };
            let cfg = setup::run_setup(&opts).await?;
            if *list {
                return Ok(());
            }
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
    // `detect` walks up to the repo root, so a launch from a subdirectory primes too.
    let sageox_root = devcode_ox::find_repo_root(&cwd).unwrap_or_else(|| cwd.clone());
    let prime_spinner = if run_prime && sageox_root.join(".sageox").is_dir() {
        Some(SpinnerTask::start("Priming SageOx team context…"))
    } else {
        None
    };
    let (mut ox, prime_timed_out) = if run_prime {
        match tokio::time::timeout(PRIME_TIMEOUT, OxRuntime::detect(&cwd, true)).await {
            Ok(ox) => (ox, false),
            Err(_) => (OxRuntime::detect(&cwd, false).await, true),
        }
    } else {
        (OxRuntime::detect(&cwd, false).await, false)
    };
    if let Some(sp) = prime_spinner {
        if ox.is_active() && !prime_timed_out {
            sp.finish_receipt("SageOx team context primed");
        } else {
            sp.finish_clear();
        }
    }
    if prime_timed_out {
        eprintln!(
            "  `ox agent prime` did not answer within {}s — continuing without team context or session recording (check `ox doctor`).",
            PRIME_TIMEOUT.as_secs()
        );
    }

    let ran_setup = setup_cfg.is_some();
    let mut cfg = match setup_cfg {
        Some(cfg) => cfg,
        None => DevcodeConfig::load(Some(ox.repo_root()))?,
    };
    if !ran_setup && cfg.setup_completed {
        cfg.sync_legacy_from_agents();
    }
    if let Some(m) = &cli.local_model {
        apply_local_model_override(&mut cfg, m);
    }
    if let Some(backend) = &cloud_override {
        apply_cloud_override(&mut cfg, backend);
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
        let sp = SpinnerTask::start("Starting SageOx session recording…");
        let started =
            tokio::time::timeout(RECORDING_START_TIMEOUT, ox.ensure_recording_started()).await;
        sp.finish_clear();
        if started.is_err() {
            eprintln!(
                "  SageOx recording did not start within {}s — continuing; this session may not be recorded.",
                RECORDING_START_TIMEOUT.as_secs()
            );
        }
    }

    prepare_ollama(&mut cfg).await;

    // Worktree creation and the repo-map walk are synchronous inside `initialize`; the spinner
    // runs on another runtime thread so the terminal does not look frozen meanwhile.
    let init_spinner = SpinnerTask::start("Preparing workspace (worktree + repo map)…");
    let initialized = HybridOrchestrator::initialize(cfg, ox).await;
    init_spinner.finish_clear();
    let mut orchestrator = initialized?;
    orchestrator.debug = cli.debug;
    if let Some(mode) = &cli.mode {
        if let Some(route) = parse_mode(mode) {
            orchestrator.session_mode = Some(route);
        }
    }

    let one_shot_prompt = match cli.command {
        Some(Commands::Plan { topic }) => Some(format!("/plan {}", topic.join(" "))),
        Some(Commands::Scout { question }) => {
            return run_one_shot_scout(&mut orchestrator, &question.join(" ")).await;
        }
        Some(
            Commands::Auth { .. }
            | Commands::Login(_)
            | Commands::Logout { .. }
            | Commands::Doctor
            | Commands::Setup { .. },
        ) => unreachable!(),
        None => cli.prompt,
    };
    if let Some(prompt) = one_shot_prompt {
        return run_one_shot_turn(&mut orchestrator, &prompt).await;
    }

    // SIGINT keeps its default action here: in raw mode Ctrl+C arrives as a key, and in the
    // cooked-mode `/login` flow it must still be able to kill a blocking prompt.
    let mut signals = ShutdownSignals::new(false);
    let repl_res = run_repl(&mut orchestrator, &mut signals).await;
    finalize_session_bounded(&orchestrator, &mut signals).await;
    repl_res
}

/// `-C`: made absolute (the repo-root walk needs real parents) and required to be a directory.
fn resolve_cwd(arg: Option<&Path>) -> Result<PathBuf> {
    let Some(raw) = arg else {
        return Ok(std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    };
    let cwd = std::fs::canonicalize(raw)
        .with_context(|| format!("--cwd `{}` does not exist", raw.display()))?;
    anyhow::ensure!(cwd.is_dir(), "--cwd `{}` is not a directory", raw.display());
    Ok(cwd)
}

/// A one-shot run with nothing to do: the model would otherwise invent a task.
fn empty_one_shot_input(cli: &Cli) -> Option<&'static str> {
    let blank = |parts: &[String]| parts.iter().all(|p| p.trim().is_empty());
    match &cli.command {
        Some(Commands::Plan { topic }) if blank(topic) => {
            Some("`devcode plan` needs a topic, e.g. `devcode plan \"Add SSE streaming\"`")
        }
        Some(Commands::Scout { question }) if blank(question) => {
            Some("`devcode scout` needs a question, e.g. `devcode scout \"Where is OxMode?\"`")
        }
        None if cli.prompt.as_deref().is_some_and(|p| p.trim().is_empty()) => {
            Some("`--prompt` needs a non-empty prompt")
        }
        _ => None,
    }
}

/// `--cloud`: `auto` or a provider id, normalised to the id the config stores.
fn parse_cloud_flag(raw: &str) -> Result<String> {
    if raw.trim().eq_ignore_ascii_case("auto") {
        return Ok("auto".to_string());
    }
    ProviderId::parse(raw)
        .map(|p| p.as_str().to_string())
        .ok_or_else(|| {
            let valid: Vec<&str> = ProviderId::ALL.iter().map(|p| p.as_str()).collect();
            anyhow::anyhow!("unknown --cloud `{raw}`. Valid: auto, {}", valid.join(", "))
        })
}

/// The per-role agents take precedence over `local_model`, so the flag has to replace
/// every local role or it is silently ignored after setup.
fn apply_local_model_override(cfg: &mut DevcodeConfig, model: &str) {
    for agent in [
        &mut cfg.agents.coding,
        &mut cfg.agents.research,
        &mut cfg.agents.orchestrator,
    ] {
        if agent.backend.eq_ignore_ascii_case("local") && agent.model.is_some() {
            agent.model = Some(model.to_string());
        }
    }
    cfg.local_model = model.to_string();
}

/// The setup-assigned orchestrator takes precedence over `cloud_backend` (and a local one
/// disables the cloud lead), so the flag has to replace it for this session.
fn apply_cloud_override(cfg: &mut DevcodeConfig, backend: &str) {
    let orch = &mut cfg.agents.orchestrator;
    let same = match (ProviderId::parse(&orch.backend), ProviderId::parse(backend)) {
        (Some(a), Some(b)) => a.as_str() == b.as_str(),
        _ => orch.backend.eq_ignore_ascii_case(backend),
    };
    if !same {
        // A model picked for the configured provider means nothing to another one.
        if orch.model.is_some() && !orch.backend.eq_ignore_ascii_case("local") {
            cfg.cloud_model = None;
        }
        *orch = AgentConfig {
            backend: backend.to_string(),
            model: None,
            think: None,
        };
    }
    cfg.cloud_backend = backend.to_string();
}

/// Roles without a model of their own follow `local_model`, which tracks the coding role;
/// pin them first so changing one role cannot move another.
fn pin_inherited_local_models(cfg: &mut DevcodeConfig) {
    let inherited = cfg.local_model.clone();
    for agent in [&mut cfg.agents.coding, &mut cfg.agents.research] {
        if agent.backend.eq_ignore_ascii_case("local") && agent.model.is_none() {
            agent.model = Some(inherited.clone());
        }
    }
}

/// Applies `/agents <role> <model>` to the saved global config: that one role only, never
/// this session's flag overrides or a repo-level config.
fn persist_agent_model(global: &mut DevcodeConfig, kind: AgentKind, model: &str) {
    pin_inherited_local_models(global);
    let agent = global.agents.get_mut(kind);
    if !agent.backend.eq_ignore_ascii_case("local") {
        agent.think = None;
    }
    agent.backend = "local".to_string();
    agent.model = Some(model.to_string());
    if agent.think.is_none() {
        agent.think = Some(setup::role_think(kind));
    }
    global.setup_completed = true;
    global.sync_legacy_from_agents();
}

/// Exit status for a one-shot turn that returned a report. The router reports a paused
/// Builder turn and a failed swarm as an ordinary answer, so they are recognised by the
/// fixed wording the router itself writes: 2 = paused part-way, 1 = swarm failed.
fn one_shot_exit_code(route: TaskRouteKind, answer: &str) -> i32 {
    let answer = answer.trim_start();
    if route == TaskRouteKind::Swarm {
        let failed = answer.lines().any(|line| {
            let line = line.trim_start();
            (line.starts_with("Verification:") && line.contains(" still FAILED after "))
                || (line.starts_with(|c: char| c.is_ascii_digit()) && line.contains(" - FAILED"))
        });
        return i32::from(failed);
    }
    if answer.starts_with("Paused: ") || answer.starts_with("Paused automatically (") {
        return 2;
    }
    0
}

/// 128 + signal number, the status a shell reports for a process the signal killed.
fn signal_exit_code(sig: &str) -> i32 {
    match sig {
        "SIGHUP" => 129,
        "SIGTERM" => 143,
        _ => 130,
    }
}

/// Set when a termination signal arrived while a blocking prompt held the runtime thread.
static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

pub(crate) fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::SeqCst)
}

/// Listens for SIGTERM/SIGHUP on another runtime thread while the REPL thread is inside a
/// synchronous prompt (the `/resume` picker, a `/login` stdin read) and cannot poll
/// `ShutdownSignals`. Abort the handle when the prompt returns. With `exit_if_stuck` the
/// process exits after a short grace if the prompt still has not returned (cooked mode only).
fn spawn_blocking_flow_guard(exit_if_stuck: bool) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut signals = ShutdownSignals::new(false);
        let sig = signals.recv().await;
        SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
        if exit_if_stuck {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let _ = writeln!(io::stderr(), "\n  Interrupted ({sig}).");
            std::process::exit(signal_exit_code(sig));
        }
    })
}

fn probe_parallel(cfg: &DevcodeConfig) -> Option<usize> {
    devcode_providers::ollama::OllamaProvider::new(&cfg.ollama_base_url, "", cfg.local_num_ctx)
        .server_num_parallel()
}

/// Starts Ollama if needed and applies `ollama_num_parallel`. When the configured server
/// runs without parallel slots, this session talks to devcode's own server instead; the
/// switch is in memory only and never saved.
async fn prepare_ollama(cfg: &mut DevcodeConfig) {
    use devcode_providers::ollama::{OllamaProvider, ParallelSlots};
    let probe = OllamaProvider::new(&cfg.ollama_base_url, "", cfg.local_num_ctx);
    let sp = SpinnerTask::start("Checking Ollama…");
    let outcome = probe
        .ensure_server_with_parallel(cfg.ollama_num_parallel)
        .await;
    sp.finish_clear();
    if let Some(line) = setup::describe_parallel_slots(&outcome) {
        let _ = writeln!(io::stderr(), "  {line}");
    }
    if let ParallelSlots::Side { base_url, .. } = outcome {
        cfg.ollama_base_url = base_url;
    }
}

const PRIME_TIMEOUT: Duration = Duration::from_secs(60);
const RECORDING_START_TIMEOUT: Duration = Duration::from_secs(45);
// Backstop only: `finalize_session` bounds its own steps (20s telemetry tail,
// 10s flush, 30s stop), so this must stay above their sum.
const FINALIZE_TIMEOUT: Duration = Duration::from_secs(75);
const SESSION_LOG_TIMEOUT: Duration = Duration::from_secs(10);
const SLASH_OX_TIMEOUT: Duration = Duration::from_secs(30);

/// A panic while the dock is live would otherwise print into a raw-mode terminal.
fn install_terminal_panic_hook() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if crossterm::terminal::is_raw_mode_enabled().unwrap_or(false) {
            let _ = crossterm::terminal::disable_raw_mode();
            let _ = crossterm::execute!(io::stdout(), crossterm::event::DisableBracketedPaste);
        }
        if io::stderr().is_terminal() {
            let _ = write!(io::stderr(), "\x1b[?25h");
        }
        default_hook(info);
    }));
}

/// Termination signals that should end a run cleanly (terminal restored, ox session stopped).
/// Once a signal is registered with tokio its default action is gone for the whole process, so
/// every later long await must keep listening on this.
struct ShutdownSignals {
    #[cfg(unix)]
    streams: Vec<(&'static str, tokio::signal::unix::Signal)>,
    #[cfg(not(unix))]
    include_interrupt: bool,
}

impl ShutdownSignals {
    #[cfg(unix)]
    fn new(include_interrupt: bool) -> Self {
        use tokio::signal::unix::{signal, SignalKind};
        let mut kinds = vec![
            ("SIGTERM", SignalKind::terminate()),
            ("SIGHUP", SignalKind::hangup()),
        ];
        if include_interrupt {
            kinds.push(("SIGINT", SignalKind::interrupt()));
        }
        Self {
            streams: kinds
                .into_iter()
                .filter_map(|(name, kind)| signal(kind).ok().map(|s| (name, s)))
                .collect(),
        }
    }

    #[cfg(not(unix))]
    fn new(include_interrupt: bool) -> Self {
        Self { include_interrupt }
    }

    /// Resolves with the signal's name when one arrives; pends forever otherwise.
    #[cfg(unix)]
    async fn recv(&mut self) -> &'static str {
        std::future::poll_fn(|cx| {
            for (name, stream) in &mut self.streams {
                if let std::task::Poll::Ready(Some(())) = stream.poll_recv(cx) {
                    return std::task::Poll::Ready(*name);
                }
            }
            std::task::Poll::Pending
        })
        .await
    }

    #[cfg(not(unix))]
    async fn recv(&mut self) -> &'static str {
        if self.include_interrupt && tokio::signal::ctrl_c().await.is_ok() {
            return "Ctrl+C";
        }
        std::future::pending().await
    }
}

/// Stops the ox recording with visible progress and an upper bound, so exit never hangs on it.
async fn finalize_session_bounded(orch: &HybridOrchestrator, signals: &mut ShutdownSignals) {
    let recording = orch.ox.is_recording();
    let sp = recording.then(|| SpinnerTask::start("Saving SageOx session…"));
    let failure = tokio::select! {
        res = tokio::time::timeout(FINALIZE_TIMEOUT, orch.finalize_session()) => match res {
            Ok(Ok(())) => None,
            Ok(Err(err)) => Some(format!("{err:#}")),
            Err(_) => Some("timed out".to_string()),
        },
        _ = signals.recv() => Some("interrupted".to_string()),
    };
    if let Some(sp) = sp {
        sp.finish_clear();
    }
    if let Some(reason) = failure.filter(|_| recording) {
        let _ = writeln!(
            io::stderr(),
            "  SageOx session was not confirmed saved ({reason}). Run `ox session list` to check; the ox daemon may still sync it."
        );
    }
}

/// `-p` / `plan`: one turn, always followed by `finalize_session`, also on error or a signal.
async fn run_one_shot_turn(orch: &mut HybridOrchestrator, prompt: &str) -> Result<()> {
    let mut signals = ShutdownSignals::new(true);
    let ui = TurnUiSession::start(orch.debug);
    let outcome = tokio::select! {
        res = orch.run_turn_with_sink(prompt, &ui) => Ok(res),
        sig = signals.recv() => Err(sig),
    };
    match outcome {
        Ok(Ok(report)) => {
            let code = one_shot_exit_code(report.route, &report.answer);
            ui.finish_turn(&report);
            finalize_session_bounded(orch, &mut signals).await;
            if code != 0 {
                let _ = writeln!(
                    io::stderr(),
                    "devcode: the turn did not complete (exit {code}); changes made so far are on disk. Re-run the command to continue."
                );
                std::process::exit(code);
            }
            Ok(())
        }
        Ok(Err(err)) => {
            drop(ui);
            finalize_session_bounded(orch, &mut signals).await;
            Err(err)
        }
        Err(sig) => {
            drop(ui);
            exit_after_signal(orch, &mut signals, sig).await
        }
    }
}

async fn run_one_shot_scout(orch: &mut HybridOrchestrator, question: &str) -> Result<()> {
    let mut signals = ShutdownSignals::new(true);
    let started = Instant::now();
    let ui = TurnUiSession::start(orch.debug);
    let outcome = tokio::select! {
        res = orch.run_scout_with_sink(question, &ui) => Ok(res),
        sig = signals.recv() => Err(sig),
    };
    match outcome {
        Ok(Ok(ans)) => {
            let ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(0);
            ui.finish_scout_only(
                &ans,
                ms,
                orch.research.model_id(),
                orch.config.research_think(),
            );
            let _ = orch.session_recorder.append(&Message::user(question), None);
            let _ = orch.session_recorder.append(
                &Message::assistant(ans.clone(), Vec::new()),
                Some(orch.research.model_id()),
            );
            let _ = tokio::time::timeout(SESSION_LOG_TIMEOUT, async {
                orch.ox.log_session_entry("user", question).await;
                orch.ox.log_session_entry("assistant", &ans).await;
            })
            .await;
            finalize_session_bounded(orch, &mut signals).await;
            Ok(())
        }
        Ok(Err(err)) => {
            drop(ui);
            finalize_session_bounded(orch, &mut signals).await;
            Err(err)
        }
        Err(sig) => {
            drop(ui);
            exit_after_signal(orch, &mut signals, sig).await
        }
    }
}

async fn exit_after_signal(
    orch: &HybridOrchestrator,
    signals: &mut ShutdownSignals,
    sig: &str,
) -> Result<()> {
    let _ = writeln!(io::stderr(), "\n  Interrupted ({sig}) — turn cancelled.");
    finalize_session_bounded(orch, signals).await;
    std::process::exit(signal_exit_code(sig));
}

/// What the REPL should do with a terminal event that arrives while something is running.
enum BusyEvent {
    /// Nothing for the caller to do.
    Handled,
    /// Shift+Tab: flip next-turn mode once the running future has released the orchestrator.
    ToggleMode,
    Interrupt,
    /// `/quit` typed at a terminal: cancel and leave.
    Quit,
    /// Piped stdin reached EOF: no more input, but the running work must be allowed to finish.
    InputClosed,
}

fn handle_busy_event(dock: &ReplDock, ev: Option<TermEvent>) -> BusyEvent {
    let Some(ev) = ev else {
        return BusyEvent::InputClosed;
    };
    if matches!(ev, TermEvent::EofLine(None)) {
        return BusyEvent::InputClosed;
    }
    match dock.handle_term_event(ev, true) {
        ComposerAction::ToggleMode => BusyEvent::ToggleMode,
        ComposerAction::Submit(line) => {
            // Piped input is a script: `/quit` there means "after the earlier lines".
            if dock.is_tty() && (line == "/quit" || line == "/exit") {
                return BusyEvent::Quit;
            }
            dock.enqueue_prompt(line);
            BusyEvent::Handled
        }
        ComposerAction::PopQueuedToEditor => {
            dock.pop_queued_to_editor();
            BusyEvent::Handled
        }
        ComposerAction::InterruptTurn => BusyEvent::Interrupt,
        ComposerAction::Exit => BusyEvent::InputClosed,
        _ => BusyEvent::Handled,
    }
}

fn animation_ticker() -> tokio::time::Interval {
    let mut tick = tokio::time::interval(Duration::from_millis(80));
    // The default (Burst) replays every tick missed while the turn future held the thread.
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    tick
}

/// Awaits a slow non-turn operation (an `ox` call from a slash command) with a dock spinner,
/// keeping Esc/Ctrl+C responsive. `None` means the user cancelled it or a termination signal
/// arrived (then `shutdown_requested()` is set).
async fn run_with_status<T>(
    dock: &mut ReplDock,
    signals: &mut ShutdownSignals,
    label: &str,
    fut: impl std::future::Future<Output = T>,
) -> Option<T> {
    dock.begin_status(label);
    tokio::pin!(fut);
    let mut anim_tick = animation_ticker();
    let mut input_closed = false;
    loop {
        tokio::select! {
            out = &mut fut => {
                dock.end_status();
                return Some(out);
            }
            _ = anim_tick.tick() => dock.tick_animation(),
            _ = signals.recv() => {
                SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
                dock.end_status();
                return None;
            }
            maybe_ev = dock.next_event(), if !input_closed => {
                match handle_busy_event(dock, maybe_ev) {
                    BusyEvent::Interrupt => {
                        dock.mark_interrupted();
                        return None;
                    }
                    BusyEvent::Quit => {
                        dock.end_status();
                        dock.enqueue_prompt("/quit".to_string());
                        return None;
                    }
                    BusyEvent::InputClosed => input_closed = true,
                    BusyEvent::Handled | BusyEvent::ToggleMode => {}
                }
            }
        }
    }
}

/// Parses a mode name into a route: `plan` -> PlanFirst, `build` -> LocalBuilderWithEscalation.
#[must_use]
fn parse_mode(s: &str) -> Option<TaskRouteKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "plan" => Some(TaskRouteKind::PlanFirst),
        "build" => Some(TaskRouteKind::LocalBuilderWithEscalation),
        "swarm" => Some(TaskRouteKind::Swarm),
        _ => None,
    }
}

#[must_use]
fn mode_label(route: TaskRouteKind) -> &'static str {
    match route {
        TaskRouteKind::PlanFirst => "plan",
        TaskRouteKind::LocalBuilderWithEscalation => "build",
        TaskRouteKind::ScoutOnly => "scout",
        TaskRouteKind::Swarm => "swarm",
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

/// Top/bottom-bar context; rebuilt whenever a command changes the agents or the cloud lead.
fn dock_context(orch: &HybridOrchestrator) -> crate::dock::DockContext {
    crate::dock::DockContext {
        session_id: orch.session_recorder.session_id.clone(),
        cloud_name: orch.cloud.as_ref().map(|c| c.name().to_string()),
        ox_label: orch.ox.status_line(),
        agents: [
            (AgentKind::Research, &orch.config.agents.research),
            (AgentKind::Coding, &orch.config.agents.coding),
            (AgentKind::Orchestrator, &orch.config.agents.orchestrator),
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
    }
}

async fn run_repl(orch: &mut HybridOrchestrator, signals: &mut ShutdownSignals) -> Result<()> {
    print_repl_banner(orch);

    let mut dock = ReplDock::enter(orch.config.builder_think, orch.debug)?;
    dock.set_context(dock_context(orch));
    dock.set_skills(orch.skills.list());
    let mut idle_tick = tokio::time::interval(Duration::from_millis(250));
    // Not polled while a turn runs; the default (Burst) would replay every missed tick after it.
    idle_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        if shutdown_requested() {
            break;
        }
        let next_input = if let Some(queued) = dock.pop_next_queued() {
            queued
        } else {
            tokio::select! {
                _ = idle_tick.tick() => {
                    dock.tick_animation();
                    continue;
                }
                _ = signals.recv() => break,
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
            if let Some(rows) = run_with_status(
                &mut dock,
                signals,
                "Checking providers",
                inspect_all_providers(false),
            )
            .await
            {
                dock.print_block(&format_auth_status_table(&rows));
            }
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
            let guard = spawn_blocking_flow_guard(true);
            let login_res = dock
                .run_suspended(|| async {
                    tokio::select! {
                        res = execute_login(&args) => Some(res),
                        _ = signals.recv() => None,
                    }
                })
                .await;
            guard.abort();
            match login_res {
                None => break,
                Some(Ok(())) => {
                    orch.cloud = resolve_cloud_provider(&orch.config);
                    dock.set_context(dock_context(orch));
                    if let Some(c) = &orch.cloud {
                        dock.print_block(&format!(
                            "  Active Cloud Lead is now `{}` ({}).\n",
                            c.name(),
                            c.model_id()
                        ));
                    }
                }
                Some(Err(e)) => dock.print_error(&format!("Login error: {e:#}")),
            }
            continue;
        }
        if let Some(rest) = input.strip_prefix("/logout ") {
            match execute_logout(rest.trim()) {
                Ok(()) => {
                    orch.cloud = resolve_cloud_provider(&orch.config);
                    dock.set_context(dock_context(orch));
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
                        dock.set_context(dock_context(orch));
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
            let ox_root = orch.ox.repo_root().to_path_buf();
            let target = if arg.is_empty() {
                let Some(lists) = run_with_status(
                    &mut dock,
                    signals,
                    "Loading sessions",
                    resume::load_session_lists(&ox_root),
                )
                .await
                else {
                    continue;
                };
                if lists.is_empty() {
                    dock.print_block("  No sessions to resume.\n");
                    continue;
                }
                let interactive = dock.is_tty();
                let guard = spawn_blocking_flow_guard(false);
                let picked = dock
                    .run_raw_modal(|| resume::pick_session(&lists, interactive))
                    .await;
                guard.abort();
                picked
            } else if let Some(rest) = arg.strip_prefix("ox ") {
                Some(resume::ResumeTarget::Ox(rest.trim().to_string()))
            } else {
                Some(resume::ResumeTarget::Devcode(arg))
            };
            match target {
                None => {}
                Some(resume::ResumeTarget::Devcode(id)) => {
                    match resume::resume_devcode(orch, &id) {
                        Ok(msg) => dock.print_block(&format!("  {msg}\n")),
                        Err(e) => dock.print_error(&format!("Resume error: {e:#}")),
                    }
                }
                Some(resume::ResumeTarget::Ox(id)) => {
                    let fetched = run_with_status(
                        &mut dock,
                        signals,
                        "Fetching ox session",
                        tokio::time::timeout(SLASH_OX_TIMEOUT, resume::resume_ox(&ox_root, &id)),
                    )
                    .await;
                    match fetched {
                        None => {}
                        Some(Ok(Ok(transcript))) => dock.print_block(&format!("  {transcript}\n")),
                        Some(Ok(Err(e))) => dock.print_error(&format!("Resume error: {e:#}")),
                        Some(Err(_)) => {
                            dock.print_error("Resume error: `ox session view` timed out")
                        }
                    }
                }
            }
            idle_tick.reset();
            continue;
        }
        if input == "/clear" {
            orch.clear_history();
            dock.print_block("  Cleared conversation history (system prompt preserved).\n");
            continue;
        }
        if input == "/agents" || input.starts_with("/agents ") {
            let args: Vec<&str> = input.split_whitespace().skip(1).collect();
            let mut info = String::new();
            match args.as_slice() {
                [role, model] => match AgentKind::parse(role) {
                    None => {
                        dock.print_error("Usage: /agents <orchestrator|coding|research> <model>")
                    }
                    Some(kind) => match orch.local.list_local_models().await {
                        Err(e) => dock.print_error(&format!(
                            "Ollama is not reachable at {}: {e:#}",
                            orch.config.ollama_base_url
                        )),
                        Ok(installed) => match setup::resolve_installed(&installed, model) {
                            None => dock.print_error(&format!(
                                "`{model}` is not an installed Ollama model. Installed: {}",
                                installed.join(", ")
                            )),
                            Some(resolved) => {
                                // `/think` set this for the session; the sync inside would
                                // reset it to the saved level.
                                let builder_think = orch.config.builder_think;
                                pin_inherited_local_models(&mut orch.config);
                                orch.set_local_agent_model(kind, &resolved);
                                orch.config.builder_think = builder_think;
                                dock.set_context(dock_context(orch));
                                let saved = DevcodeConfig::load(None).and_then(|mut global| {
                                    persist_agent_model(&mut global, kind, &resolved);
                                    global.save_global()
                                });
                                let _ = writeln!(
                                    info,
                                    "  {} now uses `{resolved}`{}",
                                    kind.label(),
                                    if saved.is_ok() {
                                        " (saved)"
                                    } else {
                                        " (this session only: saving the config failed)"
                                    }
                                );
                            }
                        },
                    },
                },
                [] => {}
                _ => dock.print_error(
                    "Usage: /agents  or  /agents <orchestrator|coding|research> <model>",
                ),
            }
            if args.is_empty() || !info.is_empty() {
                let a = &orch.config.agents;
                for (label, agent) in [
                    ("orchestrator", &a.orchestrator),
                    ("coding", &a.coding),
                    ("research", &a.research),
                ] {
                    let _ = writeln!(
                        info,
                        "  {label:<13}: {} {}",
                        agent.model.as_deref().unwrap_or(agent.backend.as_str()),
                        agent
                            .think
                            .map(|t| format!("(think: {})", t.as_ollama_str()))
                            .unwrap_or_default()
                    );
                }
                if args.is_empty() {
                    info.push_str(
                        "  Change one: /agents coding <model>   ·   full wizard: `devcode setup`\n",
                    );
                }
                dock.print_block(&info);
            }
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
                dock.print_error("Usage: /mode plan | /mode build | /mode swarm | /mode clear");
            }
            continue;
        }
        if let Some(rest) = input.strip_prefix("/scout ") {
            let query = rest.trim().to_string();
            dock.begin_turn(input);
            let started = Instant::now();
            let sink = dock.sink();
            let model_name = orch.research.model_id().to_string();
            let scout_think = orch.config.research_think();
            let mut should_exit = false;

            let mut scout_ans_for_cache: Option<String> = None;
            let mut pending_toggle = false;
            {
                let scout_fut = orch.run_scout_with_sink(&query, &sink);
                tokio::pin!(scout_fut);
                let mut anim_tick = animation_ticker();
                let mut input_closed = false;

                loop {
                    tokio::select! {
                        res = &mut scout_fut => {
                            match res {
                                Ok(ans) => {
                                    let ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(0);
                                    dock.finish_scout(&ans, ms, &model_name, scout_think);
                                    scout_ans_for_cache = Some(ans);
                                }
                                Err(e) => dock.print_turn_error(&format!("Scout error: {e:#}")),
                            }
                            break;
                        }
                        _ = anim_tick.tick() => {
                            dock.tick_animation();
                        }
                        _ = signals.recv() => {
                            should_exit = true;
                            break;
                        }
                        maybe_ev = dock.next_event(), if !input_closed => {
                            match handle_busy_event(&dock, maybe_ev) {
                                BusyEvent::ToggleMode => pending_toggle = true,
                                BusyEvent::Interrupt => {
                                    dock.mark_interrupted();
                                    break;
                                }
                                BusyEvent::Quit => {
                                    should_exit = true;
                                    break;
                                }
                                BusyEvent::InputClosed => input_closed = true,
                                BusyEvent::Handled => {}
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
            idle_tick.reset();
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
            let mut anim_tick = animation_ticker();
            let mut input_closed = false;

            loop {
                tokio::select! {
                    res = &mut turn_fut => {
                        match res {
                            Ok(report) => { dock.finish_turn(&report); dock.refresh_worktree(); }
                            Err(err) => dock.print_turn_error(&format!("{err:#}")),
                        }
                        break;
                    }
                    _ = anim_tick.tick() => {
                        dock.tick_animation();
                    }
                    _ = signals.recv() => {
                        interrupted = true;
                        should_exit = true;
                        break;
                    }
                    maybe_ev = dock.next_event(), if !input_closed => {
                        match handle_busy_event(&dock, maybe_ev) {
                            BusyEvent::ToggleMode => pending_toggle = true,
                            BusyEvent::Interrupt => {
                                interrupted = true;
                                break;
                            }
                            BusyEvent::Quit => {
                                interrupted = true;
                                should_exit = true;
                                break;
                            }
                            // EOF on piped stdin arrives right after the last line; the turn
                            // and anything queued behind it still have to run.
                            BusyEvent::InputClosed => input_closed = true,
                            BusyEvent::Handled => {}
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
        idle_tick.reset();
    }

    Ok(())
}

fn repl_help_text() -> &'static str {
    "Slash commands:\n\
  /mode [plan|build|swarm|clear]  Set next turn's mode (one-shot; bare `/mode` shows current)\n\
  /agents [role model]  Show the model behind each role, or switch one (e.g. `/agents coding ornith-1.5:9b`)
  /swarm <task>       Orchestrator writes detailed work orders; the coding agent runs each in a fresh context\n\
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

/// A bare `name` means `name:latest`, as in `ollama run`.
fn model_installed(installed: &[String], model: &str) -> bool {
    let with_tag = |m: &str| {
        if m.contains(':') {
            m.to_string()
        } else {
            format!("{m}:latest")
        }
    };
    let wanted = with_tag(model);
    installed.iter().any(|m| with_tag(m) == wanted)
}

/// The local model each role will actually load, in the order doctor prints them.
fn doctor_role_models(cfg: &DevcodeConfig) -> Vec<(&'static str, String)> {
    let mut roles = Vec::new();
    let orch = &cfg.agents.orchestrator;
    if orch.backend.eq_ignore_ascii_case("local") {
        if let Some(m) = &orch.model {
            roles.push(("orchestrator", m.clone()));
        }
    }
    roles.push(("coding", cfg.coding_model().to_string()));
    roles.push(("research", cfg.research_model().to_string()));
    roles
}

async fn run_doctor(cwd: &Path, local_model: Option<&str>) -> Result<()> {
    println!("=== devcode doctor ===");
    let ox = OxRuntime::detect(cwd, false).await;
    println!("1. SageOx     : {}", ox.status_line());

    let mut cfg = DevcodeConfig::load(Some(ox.repo_root()))?;
    if cfg.setup_completed {
        cfg.sync_legacy_from_agents();
    }
    if let Some(m) = local_model {
        apply_local_model_override(&mut cfg, m);
    }
    let mut problems: Vec<String> = Vec::new();
    let ollama = build_local_ollama_provider(&cfg);
    match ollama.list_local_models().await {
        Ok(models) => {
            println!(
                "2. Ollama     : reachable at {} ({} local models)",
                cfg.ollama_base_url,
                models.len()
            );
            println!(
                "     parallel     : {}",
                match probe_parallel(&cfg) {
                    Some(n) => format!("{n} request slots per model (OLLAMA_NUM_PARALLEL)"),
                    None if cfg.ollama_num_parallel > 0 => format!(
                        "not set on this server; sessions use devcode's own server with {} slots on the next port",
                        cfg.ollama_num_parallel
                    ),
                    None => "not set; one request per model at a time".to_string(),
                }
            );
            for (role, model) in doctor_role_models(&cfg) {
                let installed = model_installed(&models, &model);
                println!(
                    "     {role:<13}: `{model}` {}",
                    if installed {
                        "installed"
                    } else {
                        "NOT installed"
                    }
                );
                if !installed {
                    problems.push(format!(
                        "the {role} model `{model}` is not installed (`ollama pull {model}` or `devcode setup`)"
                    ));
                }
            }
        }
        Err(e) => {
            println!(
                "2. Ollama     : NOT reachable at {} ({e:#})",
                cfg.ollama_base_url
            );
            problems.push(format!(
                "Ollama is not reachable at {}",
                cfg.ollama_base_url
            ));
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

    if !problems.is_empty() {
        anyhow::bail!("doctor found problems: {}", problems.join("; "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn piped_eof_while_busy_closes_input_instead_of_cancelling() {
        let dock = ReplDock::headless();
        assert!(matches!(
            handle_busy_event(&dock, Some(TermEvent::EofLine(None))),
            BusyEvent::InputClosed
        ));
        assert!(matches!(
            handle_busy_event(&dock, None),
            BusyEvent::InputClosed
        ));
        // A piped `/quit` waits its turn behind the running prompt.
        assert!(matches!(
            handle_busy_event(&dock, Some(TermEvent::EofLine(Some("/quit\n".into())))),
            BusyEvent::Handled
        ));
        assert_eq!(dock.pop_next_queued().as_deref(), Some("/quit"));
        assert_eq!(dock.pop_next_queued(), None);
    }

    #[test]
    fn one_shot_exit_code_is_non_zero_for_paused_and_failed_turns() {
        let builder = TaskRouteKind::LocalBuilderWithEscalation;
        assert_eq!(one_shot_exit_code(builder, "Done: fixed mean."), 0);
        assert_eq!(
            one_shot_exit_code(
                builder,
                "Paused: local model request failed: connection refused.\n\nProgress this turn"
            ),
            2
        );
        assert_eq!(
            one_shot_exit_code(builder, "Paused automatically (step limit). Your"),
            2
        );
        // Prose that merely mentions the word is not a pause.
        assert_eq!(
            one_shot_exit_code(builder, "The job is Paused: see the queue."),
            0
        );
        let swarm = TaskRouteKind::Swarm;
        assert_eq!(
            one_shot_exit_code(
                swarm,
                "Work orders:\n1. Add parser - done\n\nVerification: `cargo test` passed.\n"
            ),
            0
        );
        assert_eq!(
            one_shot_exit_code(swarm,
                "1. Add parser - done\n\nVerification: `cargo test` still FAILED after 2 fix round(s). Last output:\nx\n"
            ),
            1
        );
        assert_eq!(
            one_shot_exit_code(swarm,
                "1. Add parser - FAILED: not finished after 24 steps\n\nVerification: `cargo test` passed.\n"
            ),
            1
        );
    }

    #[test]
    fn signals_exit_with_their_own_status() {
        assert_eq!(signal_exit_code("SIGINT"), 130);
        assert_eq!(signal_exit_code("SIGTERM"), 143);
        assert_eq!(signal_exit_code("SIGHUP"), 129);
    }

    fn three_role_config() -> DevcodeConfig {
        let mut cfg = DevcodeConfig {
            agents: devcode_core::config::AgentsConfig::all_local("mid:12b"),
            setup_completed: true,
            ..Default::default()
        };
        cfg.agents.orchestrator.model = Some("big-plan:30b".into());
        cfg.sync_legacy_from_agents();
        cfg
    }

    #[test]
    fn agents_command_persists_only_the_changed_role() {
        // The session ran with `--local-model small-code:7b`; the saved file must not see it.
        let mut global = three_role_config();
        persist_agent_model(&mut global, AgentKind::Research, "tiny:3b");
        assert_eq!(
            global.agents.orchestrator.model.as_deref(),
            Some("big-plan:30b")
        );
        assert_eq!(global.agents.coding.model.as_deref(), Some("mid:12b"));
        assert_eq!(global.agents.research.model.as_deref(), Some("tiny:3b"));
        assert_eq!(global.agents.research.think, Some(ThinkLevel::Low));
        assert_eq!(global.local_model, "mid:12b");
    }

    #[test]
    fn changing_coding_does_not_move_a_role_that_inherits_local_model() {
        let mut cfg: DevcodeConfig = toml::from_str("local_model = \"old:1\"\n").unwrap();
        assert!(cfg.agents.research.model.is_none());
        persist_agent_model(&mut cfg, AgentKind::Coding, "new:2");
        assert_eq!(cfg.coding_model(), "new:2");
        assert_eq!(cfg.research_model(), "old:1");
        assert!(cfg.agents.orchestrator.model.is_none());
    }

    #[test]
    fn cloud_flag_overrides_the_configured_orchestrator() {
        assert_eq!(parse_cloud_flag("AUTO").unwrap(), "auto");
        assert_eq!(parse_cloud_flag("anthropic-api").unwrap(), "anthropic");
        assert!(parse_cloud_flag("bogus").is_err());

        // A local orchestrator would otherwise switch the cloud lead off entirely.
        let mut cfg = three_role_config();
        apply_cloud_override(&mut cfg, "anthropic");
        assert_eq!(cfg.orchestrator_backend(), "anthropic");
        assert!(cfg.agents.orchestrator.model.is_none());
        assert_eq!(cfg.cloud_backend, "anthropic");

        // Same provider: the configured model override survives.
        let mut cfg = three_role_config();
        cfg.agents.orchestrator = AgentConfig {
            backend: "openai".into(),
            model: Some("gpt-x".into()),
            think: None,
        };
        cfg.sync_legacy_from_agents();
        apply_cloud_override(&mut cfg, "openai");
        assert_eq!(cfg.agents.orchestrator.model.as_deref(), Some("gpt-x"));
        apply_cloud_override(&mut cfg, "anthropic");
        assert!(cfg.agents.orchestrator.model.is_none());
        assert!(cfg.cloud_model.is_none());
    }

    #[test]
    fn cwd_is_made_absolute_and_must_be_a_directory() {
        let dir = std::env::temp_dir().join(format!("devcode-cwd-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("pkg")).unwrap();
        std::fs::write(dir.join("file.txt"), "x").unwrap();
        let resolved = resolve_cwd(Some(&dir.join("pkg").join("..").join("pkg"))).unwrap();
        assert!(resolved.is_absolute() && resolved.ends_with("pkg"));
        assert!(resolve_cwd(Some(&dir.join("pkgg"))).is_err());
        assert!(resolve_cwd(Some(&dir.join("file.txt"))).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_one_shot_input_is_rejected() {
        let parse = |args: &[&str]| Cli::parse_from(std::iter::once(&"devcode").chain(args));
        assert!(empty_one_shot_input(&parse(&["-p", "  "])).is_some());
        assert!(empty_one_shot_input(&parse(&["plan"])).is_some());
        assert!(empty_one_shot_input(&parse(&["scout", " "])).is_some());
        assert!(empty_one_shot_input(&parse(&["-p", "fix it"])).is_none());
        assert!(empty_one_shot_input(&parse(&["plan", "add", "sse"])).is_none());
        assert!(empty_one_shot_input(&parse(&[])).is_none());
    }

    #[test]
    fn doctor_checks_each_role_with_an_exact_tag_match() {
        let installed = vec!["inkling-2-mini:latest".to_string(), "mid:12b".to_string()];
        assert!(!model_installed(&installed, "inkling-2-mini-64k:latest"));
        assert!(model_installed(&installed, "inkling-2-mini"));
        assert!(model_installed(&installed, "mid:12b"));
        assert!(!model_installed(&installed, "mid"));
        let roles = doctor_role_models(&three_role_config());
        assert_eq!(
            roles,
            vec![
                ("orchestrator", "big-plan:30b".to_string()),
                ("coding", "mid:12b".to_string()),
                ("research", "mid:12b".to_string()),
            ]
        );
    }

    #[tokio::test]
    async fn animation_ticker_does_not_replay_missed_ticks() {
        let mut tick = animation_ticker();
        tick.tick().await;
        // The turn future holds the thread: five ticks are missed.
        std::thread::sleep(Duration::from_millis(420));
        let mut fired = 0;
        while tokio::time::timeout(Duration::from_millis(30), tick.tick())
            .await
            .is_ok()
        {
            fired += 1;
        }
        assert!(
            fired <= 1,
            "{fired} missed ticks were replayed back to back"
        );
    }
}
