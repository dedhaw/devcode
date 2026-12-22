//! `devcode setup` — first-run / reconfiguration wizard.
//!
//! Assigns the three agent roles (orchestrator, coding, research) to local
//! Ollama models or cloud/API/CLI providers, starts `ollama serve` and pulls
//! missing models when needed, and persists the result to the global
//! `~/.config/devcode/config.toml` (`setup_completed = true`). The router
//! then uses `research` for Scout, `coding` for Builder, and `orchestrator`
//! for planning/escalation — so users never hand-manage `ollama` commands.

use std::io::{self, IsTerminal, Write};

use anyhow::Result;
use devcode_core::{
    config::{AgentConfig, AgentKind, AgentsConfig, DevcodeConfig},
    ThinkLevel,
};
use devcode_providers::{
    auth::{
        check_single_provider, login_provider, store::ProviderId, LoginOptions, ReadinessState,
    },
    ollama::{InstalledModel, OllamaProvider},
};

const DEFAULT_MODEL: &str = "inkling-2-mini-64k:latest";

pub fn is_interactive() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal()
}

fn prompt(msg: &str) -> Result<String> {
    print!("{msg}");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(line.trim().to_string())
}

fn prompt_default(msg: &str, default: &str) -> Result<String> {
    let v = prompt(&format!("{msg} [{default}] "))?;
    Ok(if v.is_empty() { default.to_string() } else { v })
}

fn prompt_yes(msg: &str, default_yes: bool) -> Result<bool> {
    let hint = if default_yes { "[Y/n]" } else { "[y/N]" };
    let v = prompt(&format!("{msg} {hint} ")).unwrap_or_default();
    Ok(match v.to_ascii_lowercase().as_str() {
        "" => default_yes,
        "y" | "yes" => true,
        _ => false,
    })
}

/// Parses `1`, `2`, … or a free-form value; `default` when empty.
#[must_use]
pub fn parse_menu_choice(input: &str, count: usize, default: usize) -> Option<usize> {
    let v = input.trim();
    if v.is_empty() {
        return Some(default);
    }
    v.parse::<usize>()
        .ok()
        .filter(|n| (1..=count).contains(n))
        .map(|n| n - 1)
}

fn describe_agent(kind: AgentKind, a: &AgentConfig) -> String {
    if a.backend.eq_ignore_ascii_case("local") {
        format!(
            "{}: local Ollama `{}` (think: {})",
            kind.label(),
            a.model.as_deref().unwrap_or("(default)"),
            a.think.map(ThinkLevel::as_ollama_str).unwrap_or("default")
        )
    } else {
        format!(
            "{}: {} {}",
            kind.label(),
            a.backend,
            a.model
                .as_deref()
                .map(|m| format!("`{m}`"))
                .unwrap_or_default()
        )
    }
}

fn print_agents(agents: &AgentsConfig) {
    for kind in [
        AgentKind::Orchestrator,
        AgentKind::Coding,
        AgentKind::Research,
    ] {
        println!("  {}", describe_agent(kind, agents.get(kind)));
    }
}

/// Ensures Ollama is up (spawning `ollama serve` if needed) and returns a
/// provider handle + installed model list. `Ok(None)`-style failure is
/// reported but non-fatal: the user can still pick a model to pull later.
async fn ensure_ollama(cfg: &DevcodeConfig) -> (OllamaProvider, Vec<InstalledModel>) {
    let probe = OllamaProvider::new(&cfg.ollama_base_url, DEFAULT_MODEL, cfg.local_num_ctx);
    if !probe.is_reachable().await {
        println!("  Ollama not reachable at {}.", cfg.ollama_base_url);
        if prompt_yes("Start `ollama serve` for you?", true).unwrap_or(false) {
            if probe.ensure_server_running().await {
                println!("  Ollama server started.");
            } else {
                println!(
                        "  Could not start Ollama — install it (`brew install ollama`) and run `ollama serve` manually."
                    );
            }
        }
    }
    let models = probe.list_installed_models().await.unwrap_or_default();
    (probe, models)
}

/// Human-readable size for `ollama ls` rows (e.g. `19 GB`, `6.6 GB`).
#[must_use]
pub fn format_size(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.1} GB", bytes as f64 / (1 << 30) as f64)
    } else if bytes >= 1 << 20 {
        format!("{:.0} MB", bytes as f64 / (1 << 20) as f64)
    } else {
        format!("{bytes} B")
    }
}

fn role_think(kind: AgentKind) -> ThinkLevel {
    match kind {
        AgentKind::Research => ThinkLevel::Low,
        AgentKind::Coding => ThinkLevel::High,
        AgentKind::Orchestrator => ThinkLevel::XHigh,
    }
}

fn local_agent(kind: AgentKind, model: &str) -> AgentConfig {
    AgentConfig {
        backend: "local".into(),
        model: Some(model.to_string()),
        think: Some(role_think(kind)),
    }
}

/// Autofill assignment from what `ollama ls` reports, preferring distinct
/// models when >= 3 are installed: orchestrator = largest, coding =
/// `inkling`/`*-coder` (else largest remaining), research = smallest
/// (fastest read-only briefs). Returns `None` when nothing is installed.
#[must_use]
pub fn suggest_agents(models: &[InstalledModel]) -> Option<AgentsConfig> {
    if models.is_empty() {
        return None;
    }
    let by_name = |pred: &dyn Fn(&InstalledModel) -> bool| {
        models.iter().find(|m| pred(m)).map(|m| m.name.clone())
    };
    let largest = models
        .iter()
        .max_by_key(|m| m.size_bytes)
        .map(|m| m.name.clone())?;
    let smallest = models
        .iter()
        .min_by_key(|m| m.size_bytes)
        .map(|m| m.name.clone())?;
    let orchestrator = largest.clone();
    let coding =
        by_name(&|m| m.name.contains("inkling") || m.name.to_ascii_lowercase().contains("coder"))
            .filter(|n| models.len() == 1 || *n != orchestrator)
            .or_else(|| {
                models
                    .iter()
                    .filter(|m| m.name != orchestrator)
                    .max_by_key(|m| m.size_bytes)
                    .map(|m| m.name.clone())
            })
            .unwrap_or_else(|| orchestrator.clone());
    let research = if models.len() > 1 && smallest != coding && smallest != orchestrator {
        smallest
    } else {
        models
            .iter()
            .filter(|m| m.name != coding && m.name != orchestrator)
            .min_by_key(|m| m.size_bytes)
            .map(|m| m.name.clone())
            .unwrap_or_else(|| coding.clone())
    };
    Some(AgentsConfig {
        orchestrator: local_agent(AgentKind::Orchestrator, &orchestrator),
        coding: local_agent(AgentKind::Coding, &coding),
        research: local_agent(AgentKind::Research, &research),
    })
}

async fn pick_local_model(
    ollama: &OllamaProvider,
    installed: &[InstalledModel],
    kind: AgentKind,
    suggested: &str,
) -> Result<AgentConfig> {
    println!("\n── {} agent (local Ollama) ──", kind.label());
    if installed.is_empty() {
        println!("  No local models installed yet.");
    } else {
        println!("  Installed models (from `ollama ls`):");
        for (i, m) in installed.iter().enumerate() {
            let params = m
                .parameter_size
                .as_deref()
                .map(|p| format!(" · {p}"))
                .unwrap_or_default();
            println!(
                "    {:>2}) {:<32} {}{}",
                i + 1,
                m.name,
                format_size(m.size_bytes),
                params
            );
        }
    }
    let names: Vec<String> = installed.iter().map(|m| m.name.clone()).collect();
    let model = if installed.is_empty() {
        prompt_default("Model to use (will be pulled)", suggested)?
    } else {
        let v = prompt(&format!(
            "Pick a model [{suggested}], or type a new tag to pull: "
        ))?;
        if v.is_empty() {
            if names.iter().any(|n| n == suggested) {
                suggested.to_string()
            } else {
                names[0].clone()
            }
        } else {
            match parse_menu_choice(&v, installed.len(), 0) {
                Some(idx) => names[idx].clone(),
                None => resolve_installed(&names, &v).unwrap_or(v),
            }
        }
    };
    local_agent_for_model(ollama, installed, kind, model, None).await
}

/// Resolves a typed tag against installed models: exact hit, or a bare
/// `name` matching an installed `name:<tag>` (e.g. `muse-glimmer-1.5` →
/// `muse-glimmer-1.5:latest`). `None` when nothing installed matches.
#[must_use]
pub fn resolve_installed(installed: &[String], tag: &str) -> Option<String> {
    let tag = tag.trim();
    if tag.is_empty() {
        return installed.first().cloned();
    }
    if installed.iter().any(|m| m == tag) {
        return Some(tag.to_string());
    }
    installed
        .iter()
        .find(|m| m.starts_with(&format!("{tag}:")))
        .cloned()
}

/// Builds a local agent for an already-chosen model: pulls it if missing,
/// then asks for the thinking level.
async fn local_agent_for_model(
    ollama: &OllamaProvider,
    installed: &[InstalledModel],
    kind: AgentKind,
    model: String,
    think: Option<ThinkLevel>,
) -> Result<AgentConfig> {
    if !installed.iter().any(|m| m.name == model)
        && prompt_yes(&format!("Pull `{model}` now (may take a while)?"), true)?
    {
        ollama.pull_model(&model).await?;
    }
    let think = match think {
        Some(l) => l,
        None => {
            let default_think = role_think(kind);
            loop {
                let v = prompt_default(
                    "Thinking level (none|minimal|low|medium|high|xhigh|max)",
                    default_think.as_ollama_str(),
                )?;
                if let Some(l) = ThinkLevel::from_label(&v) {
                    break l;
                }
                println!("  Unknown level — try again.");
            }
        }
    };
    Ok(AgentConfig {
        backend: "local".into(),
        model: Some(model),
        think: Some(think),
    })
}

async fn pick_cloud_agent(kind: AgentKind, default_backend: &str) -> Result<AgentConfig> {
    println!("\n── {} agent (cloud / API / CLI) ──", kind.label());
    for (i, p) in ProviderId::ALL.iter().enumerate() {
        println!(
            "    {:>2}) {:<15} — {}",
            i + 1,
            p.as_str(),
            p.display_name()
        );
    }
    let v = prompt("Pick a provider [auto]: ")?;
    let backend = if v.is_empty() {
        "auto".to_string()
    } else if let Some(idx) = parse_menu_choice(&v, ProviderId::ALL.len(), 0) {
        ProviderId::ALL[idx].as_str().to_string()
    } else {
        match ProviderId::parse(&v) {
            Some(p) => p.as_str().to_string(),
            None => anyhow::bail!("unknown provider `{v}`"),
        }
    };
    let model = match prompt_default("Model override (blank = provider default)", "") {
        Ok(m) if m.is_empty() => None,
        Ok(m) => Some(m),
        Err(_) => None,
    };
    let _ = default_backend;
    if let Some(pid) = ProviderId::parse(&backend) {
        let status = check_single_provider(pid, false).await;
        if status.state != ReadinessState::Ready
            && prompt_yes(
                &format!("`{}` is not signed in. Sign in now?", pid.display_name()),
                true,
            )?
        {
            match login_provider(
                pid,
                &LoginOptions {
                    api_key: None,
                    prompt_api_key: false,
                    no_browser: false,
                    device_code: false,
                    use_keychain: false,
                    enterprise_domain: None,
                },
            )
            .await
            {
                Ok(msg) => println!("  {msg}"),
                Err(e) => println!(
                    "  Login deferred: {e:#} (run `devcode auth login {}` later)",
                    pid.as_str()
                ),
            }
        }
    }
    Ok(AgentConfig {
        backend,
        model,
        think: None,
    })
}

async fn configure_role(
    ollama: &OllamaProvider,
    installed: &[InstalledModel],
    kind: AgentKind,
    local_only: bool,
    current: &AgentConfig,
    suggested: Option<&AgentConfig>,
) -> Result<AgentConfig> {
    let suggested_model = suggested.and_then(|s| s.model.clone()).unwrap_or_else(|| {
        current
            .model
            .clone()
            .unwrap_or_else(|| DEFAULT_MODEL.to_string())
    });
    if !local_only {
        let hint = suggested
            .map(|s| format!(" [Enter = autofill: {}]", describe_agent(kind, s)))
            .unwrap_or_default();
        println!(
            "\n{} agent: (1) Local Ollama  (2) Cloud / API / CLI  (3) Skip — keep `{}`{hint}\n  (or type a local model tag, e.g. `muse-glimmer-1.5`)",
            kind.label(),
            current.backend
        );
        let raw = prompt("Choice [1]: ")?;
        if raw.is_empty() {
            if let Some(s) = suggested {
                if s.backend.eq_ignore_ascii_case("local") {
                    println!("  Autofilled: {}", describe_agent(kind, s));
                    return Ok(s.clone());
                }
            }
        }
        match parse_menu_choice(&raw, 3, 0) {
            Some(0) => return pick_local_model(ollama, installed, kind, &suggested_model).await,
            Some(1) => return pick_cloud_agent(kind, &current.backend).await,
            Some(2) | Some(_) => return Ok(current.clone()),
            None => {
                // Anything else is taken as a local model tag.
                let names: Vec<String> = installed.iter().map(|m| m.name.clone()).collect();
                let model = resolve_installed(&names, &raw).unwrap_or(raw);
                return local_agent_for_model(ollama, installed, kind, model, None).await;
            }
        }
    }
    pick_local_model(ollama, installed, kind, &suggested_model).await
}

/// Runs the wizard and returns the updated config (also persisted globally).
pub async fn run_setup(force: bool, local_only: bool) -> Result<DevcodeConfig> {
    let mut cfg = DevcodeConfig::load(None)?;
    if cfg.setup_completed && !force {
        println!("devcode is already set up:");
        print_agents(&cfg.agents);
        if !prompt_yes("\nReconfigure agents?", false)? {
            return Ok(cfg);
        }
    }
    println!("=== devcode setup ===\nAssign an agent to each role. Research explores read-only,\ncoding edits + verifies, and the orchestrator plans and escalates.");

    let (ollama, installed) = ensure_ollama(&cfg).await;
    let mut agents = cfg.agents.clone();
    // Seed empty slots with all-local defaults so "skip" is always safe.
    for kind in [
        AgentKind::Orchestrator,
        AgentKind::Coding,
        AgentKind::Research,
    ] {
        if agents.get(kind).model.is_none()
            && agents.get(kind).backend.eq_ignore_ascii_case("local")
        {
            *agents.get_mut(kind) = AgentConfig {
                backend: "local".into(),
                model: Some(DEFAULT_MODEL.into()),
                think: Some(match kind {
                    AgentKind::Research => ThinkLevel::Low,
                    AgentKind::Coding => ThinkLevel::High,
                    AgentKind::Orchestrator => ThinkLevel::XHigh,
                }),
            };
        }
    }
    let current = agents.clone();
    let suggestions = suggest_agents(&installed);
    if let Some(suggested) = &suggestions {
        println!("\nDetected from `ollama ls`:");
        for m in &installed {
            let params = m
                .parameter_size
                .as_deref()
                .map(|p| format!(" · {p}"))
                .unwrap_or_default();
            println!("  {:<32} {}{}", m.name, format_size(m.size_bytes), params);
        }
        println!("\nSuggested assignment:");
        print_agents(suggested);
        if prompt_yes(
            "\nUse these suggestions? (Enter = yes, or answer no to configure each role)",
            true,
        )? {
            agents = suggested.clone();
        } else {
            agents.orchestrator = configure_role(
                &ollama,
                &installed,
                AgentKind::Orchestrator,
                local_only,
                &current.orchestrator,
                Some(&suggested.orchestrator),
            )
            .await?;
            agents.coding = configure_role(
                &ollama,
                &installed,
                AgentKind::Coding,
                local_only,
                &current.coding,
                Some(&suggested.coding),
            )
            .await?;
            agents.research = configure_role(
                &ollama,
                &installed,
                AgentKind::Research,
                local_only,
                &current.research,
                Some(&suggested.research),
            )
            .await?;
        }
    } else {
        agents.orchestrator = configure_role(
            &ollama,
            &installed,
            AgentKind::Orchestrator,
            local_only,
            &current.orchestrator,
            None,
        )
        .await?;
        agents.coding = configure_role(
            &ollama,
            &installed,
            AgentKind::Coding,
            local_only,
            &current.coding,
            None,
        )
        .await?;
        agents.research = configure_role(
            &ollama,
            &installed,
            AgentKind::Research,
            local_only,
            &current.research,
            None,
        )
        .await?;
    }

    cfg.agents = agents;
    cfg.setup_completed = true;
    cfg.sync_legacy_from_agents();
    // Sanity: coding/research must be local today (the router runs them on
    // Ollama). Downgrade a cloud pick for those roles with a clear note.
    for kind in [AgentKind::Coding, AgentKind::Research] {
        if !cfg.agents.get(kind).backend.eq_ignore_ascii_case("local") {
            println!(
                "  Note: `{}` is Ollama-only in this version — keeping local model `{}`.",
                kind.label(),
                cfg.coding_model()
            );
            *cfg.agents.get_mut(kind) =
                pick_local_model(&ollama, &installed, kind, cfg.coding_model()).await?;
        }
    }
    cfg.sync_legacy_from_agents();
    let path = cfg.save_global()?;
    println!("\nSetup complete:");
    print_agents(&cfg.agents);
    println!("  Saved to {}", path.display());
    println!("  Run `devcode` — no `ollama serve` / `ollama pull` needed by hand.");
    Ok(cfg)
}

/// First-run gate used by `main`: runs the wizard only for interactive
/// launches with no config file at all. Returns `Some(cfg)` if setup ran.
pub async fn maybe_first_run_setup(repo_root: Option<&std::path::Path>) -> Option<DevcodeConfig> {
    if !is_interactive() || !DevcodeConfig::is_first_run(repo_root) {
        return None;
    }
    println!("Welcome to devcode — no config found yet. Running first-time setup…\n(run `devcode setup --force` anytime to reconfigure)");
    match run_setup(false, false).await {
        Ok(cfg) => Some(cfg),
        Err(e) => {
            eprintln!("Setup skipped ({e:#}) — continuing with defaults. Run `devcode setup` to configure agents.");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_choice_parsing() {
        assert_eq!(parse_menu_choice("", 3, 0), Some(0));
        assert_eq!(parse_menu_choice("2", 3, 0), Some(1));
        assert_eq!(parse_menu_choice("9", 3, 0), None);
        assert_eq!(parse_menu_choice("custom", 3, 0), None);
    }

    fn fake_model(name: &str, gb: u64) -> InstalledModel {
        InstalledModel {
            name: name.into(),
            size_bytes: gb << 30,
            parameter_size: None,
        }
    }

    #[test]
    fn suggest_agents_uses_installed_sizes() {
        let models = vec![
            fake_model("muse-glimmer-1.5:latest", 19),
            fake_model("ornith-1.5:9b", 6),
            fake_model("qwen4:35b-a3b", 36),
            fake_model("inkling-2-mini:latest", 19),
        ];
        let s = suggest_agents(&models).unwrap();
        assert_eq!(s.orchestrator.model.as_deref(), Some("qwen4:35b-a3b")); // largest
        assert_eq!(s.coding.model.as_deref(), Some("inkling-2-mini:latest")); // inkling preferred
        assert_eq!(s.research.model.as_deref(), Some("ornith-1.5:9b")); // smallest
    }

    #[test]
    fn suggest_agents_single_model_reused() {
        let s = suggest_agents(&[fake_model("only:1", 8)]).unwrap();
        assert_eq!(s.coding.model, s.orchestrator.model);
        assert!(suggest_agents(&[]).is_none());
    }

    #[test]
    fn resolve_installed_bare_name() {
        let names = vec![
            "muse-glimmer-1.5:latest".to_string(),
            "ornith-1.5:9b".to_string(),
        ];
        assert_eq!(
            resolve_installed(&names, "muse-glimmer-1.5").as_deref(),
            Some("muse-glimmer-1.5:latest")
        );
        assert_eq!(resolve_installed(&names, "nope"), None);
    }

    #[test]
    fn describe_local_agent() {
        let a = AgentConfig {
            backend: "local".into(),
            model: Some("m:latest".into()),
            think: Some(ThinkLevel::Low),
        };
        assert!(describe_agent(AgentKind::Research, &a).contains("m:latest"));
    }

    #[test]
    fn agents_roundtrip_and_legacy_sync() {
        let mut cfg = DevcodeConfig {
            agents: AgentsConfig::all_local("test-model:1"),
            ..Default::default()
        };
        cfg.sync_legacy_from_agents();
        assert_eq!(cfg.local_model, "test-model:1");
        assert_eq!(cfg.builder_think, ThinkLevel::High);
        assert_eq!(cfg.scout_think, ThinkLevel::Low);
        let raw = toml::to_string(&cfg).unwrap();
        let back: DevcodeConfig = toml::from_str(&raw).unwrap();
        assert_eq!(back.research_model(), "test-model:1");
    }

    #[test]
    fn legacy_config_without_agents_still_loads() {
        let raw = "local_model = \"old:1\"\n";
        let cfg: DevcodeConfig = toml::from_str(raw).unwrap();
        assert_eq!(cfg.local_model, "old:1");
        assert!(!cfg.setup_completed);
    }
}
