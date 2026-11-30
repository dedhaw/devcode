use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use devcode_core::{config::DevcodeConfig, ThinkLevel};
use devcode_ox::OxRuntime;
use devcode_providers::{
    build_local_ollama_provider,
    cli_bridge::discover_cli_bridges,
    copilot_and_api::{
        poll_github_copilot_device_flow, start_github_copilot_device_flow, AuthStore,
    },
    resolve_cloud_provider,
};
use devcode_router::HybridOrchestrator;
use rustyline::error::ReadlineError;
use rustyline::DefaultEditor;

#[derive(Debug, Parser)]
#[command(
    name = "devcode",
    version,
    about = "Lightweight Ox-first hybrid Rust coding harness (inkling-2-mini-64k + cloud subscriptions)",
    after_help = "Examples:\n  devcode                           Start interactive REPL\n  devcode doctor                    Check SageOx, Ollama (inkling-2-mini-64k), and Subscriptions\n  devcode scout \"Where is OxMode?\"  Fast local read-only search (think: low)\n  devcode plan \"Add SSE streaming\"  Creates an `ox plan` if .sageox/ exists, else .devcode/plans/*.md\n  devcode -p \"Fix failing tests\"    One-shot non-interactive execution"
)]
struct Cli {
    /// Run a single prompt non-interactively and exit
    #[arg(short = 'p', long = "prompt")]
    prompt: Option<String>,

    /// Override local Ollama model (default: inkling-2-mini-64k:latest)
    #[arg(long)]
    local_model: Option<String>,

    /// Override cloud backend (auto | claude-cli | codex-cli | gemini-cli | copilot | api)
    #[arg(long)]
    cloud: Option<String>,

    /// Skip running `ox agent prime` on startup (fast offline startup)
    #[arg(long)]
    no_prime: bool,

    /// Working directory
    #[arg(short = 'C', long)]
    cwd: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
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
    /// Authenticate a cloud subscription (currently `copilot` device-code OAuth)
    Login {
        #[arg(default_value = "copilot")]
        provider: String,
    },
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

    if let Some(Commands::Login { provider }) = &cli.command {
        return handle_login(provider).await;
    }

    if let Some(Commands::Doctor) = &cli.command {
        return run_doctor(&cwd).await;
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
        Some(Commands::Doctor | Commands::Login { .. }) => unreachable!(),
        None => {}
    }

    if let Some(one_shot) = cli.prompt {
        let report = orchestrator.run_turn(&one_shot).await?;
        println!("{}", report.answer);
        return Ok(());
    }

    run_repl(&mut orchestrator).await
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
        println!("  Cloud : (none detected — running 100% local on Ollama)");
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
                    println!(
                        "Session transcript: {}",
                        orch.session_recorder.path().display()
                    );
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
                        println!("Unknown think level. Valid: none | minimal | low | medium | high | xhigh | max");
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
                        println!(
                            "\n{}\n\n[route={:?} · model={}{}]",
                            report.answer,
                            report.route,
                            report.model_used,
                            if report.escalated_to_cloud {
                                " · escalated"
                            } else {
                                ""
                            }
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
  /plan <topic>    Create an `ox plan` (when `.sageox/` active) or `.devcode/plans/<slug>.md` (standalone)\n\
  /scout <query>   Run a fast read-only local Scout (`inkling-2-mini-64k` @ `think: low`)\n\
  /think <level>   Adjust Builder thinking (`none|minimal|low|medium|high|xhigh|max`)\n\
  /ox | /status    Show current `OxMode`, SageOx agent ID, and session path\n\
  /compact         Compact older turns while keeping Ollama KV-cache prefix intact\n\
  /quit            Exit devcode"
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

    let resolved = resolve_cloud_provider(&cfg);
    if let Some(p) = resolved {
        println!("4. Cloud Lead : {} (model={})", p.name(), p.model_id());
    } else {
        println!("4. Cloud Lead : none configured (run `devcode login copilot`, install `claude`/`codex`, or set `OPENROUTER_API_KEY`)");
    }

    Ok(())
}

async fn handle_login(provider: &str) -> Result<()> {
    if provider.eq_ignore_ascii_case("copilot") {
        println!("Starting GitHub Copilot OAuth device flow...");
        let prompt = start_github_copilot_device_flow().await?;
        println!(
            "\nOpen {} and enter code: {}\nWaiting for authorization...",
            prompt.verification_uri, prompt.user_code
        );
        let token = poll_github_copilot_device_flow(&prompt).await?;
        let mut store = AuthStore::load().unwrap_or_default();
        store.github_oauth_token = Some(token);
        store.save()?;
        println!(
            "Saved GitHub Copilot OAuth token to {}",
            AuthStore::path().display()
        );
        Ok(())
    } else {
        println!(
            "For `{provider}` subscriptions:\n\
- Claude Pro/Max : run `claude login` once; devcode auto-detects `claude` CLI.\n\
- ChatGPT Plus   : run `codex login` once; devcode auto-detects `codex` CLI.\n\
- Gemini         : run `gemini` login once; devcode auto-detects `gemini` CLI.\n\
- GitHub Copilot : run `devcode login copilot`."
        );
        Ok(())
    }
}
