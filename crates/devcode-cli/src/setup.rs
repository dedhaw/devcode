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
    Message, ThinkLevel, ToolDefinition,
};
use devcode_providers::{
    auth::{
        check_single_provider, login_provider, store::ProviderId, LoginOptions, ReadinessState,
    },
    ollama::{InstalledModel, OllamaProvider, ParallelSlots},
    CompletionRequest, ModelProvider,
};

use crate::ui::SpinnerTask;

const DEFAULT_MODEL: &str = "inkling-2-mini-64k:latest";

pub fn is_interactive() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal()
}

fn prompt(msg: &str) -> Result<String> {
    print!("{msg}");
    io::stdout().flush()?;
    let mut line = String::new();
    // End of input is not an answer: taking the default would pull, test and save unasked.
    if io::stdin().read_line(&mut line)? == 0 {
        println!();
        anyhow::bail!("input ended before setup was confirmed; setup was not saved");
    }
    Ok(line.trim().to_string())
}

fn prompt_default(msg: &str, default: &str) -> Result<String> {
    let v = prompt(&format!("{msg} [{default}] "))?;
    Ok(if v.is_empty() { default.to_string() } else { v })
}

fn prompt_yes(msg: &str, default_yes: bool) -> Result<bool> {
    let hint = if default_yes { "[Y/n]" } else { "[y/N]" };
    let v = prompt(&format!("{msg} {hint} "))?;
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

pub(crate) fn describe_parallel_slots(outcome: &ParallelSlots) -> Option<String> {
    match outcome {
        ParallelSlots::Started(n) => Some(format!(
            "Started Ollama with {n} parallel request slots per model."
        )),
        // Reusing it on later starts is silent; `devcode doctor` shows the arrangement.
        ParallelSlots::Side {
            base_url,
            slots,
            started: true,
        } => Some(format!(
            "Started devcode's own Ollama server at {base_url} ({slots} parallel request slots per model); the one already running has no OLLAMA_NUM_PARALLEL and was left alone."
        )),
        ParallelSlots::Side { .. } => None,
        ParallelSlots::NeedsRestart { want, how } => Some(format!(
            "Ollama is serving one request per model at a time, so swarm workers will queue ({want} slots wanted): {how}. Set `ollama_num_parallel = 0` to silence this."
        )),
        ParallelSlots::Already(_) | ParallelSlots::Unmanaged | ParallelSlots::Unreachable => None,
    }
}

/// Starts `ollama serve` (with the configured parallel slots) when nothing answers.
/// Setup lists and tests models on the configured server; it never switches servers.
async fn start_if_down(probe: &OllamaProvider, cfg: &DevcodeConfig) -> bool {
    if probe.is_reachable().await {
        return true;
    }
    !matches!(
        probe
            .ensure_server_with_parallel(cfg.ollama_num_parallel)
            .await,
        ParallelSlots::Unreachable
    )
}

/// Ensures Ollama is up (spawning `ollama serve` if needed) and returns a
/// provider handle plus the installed-model listing, which is an error when
/// the server still cannot be reached.
async fn ensure_ollama(
    cfg: &DevcodeConfig,
) -> Result<(OllamaProvider, Result<Vec<InstalledModel>>)> {
    let probe = OllamaProvider::new(&cfg.ollama_base_url, DEFAULT_MODEL, cfg.local_num_ctx);
    if !probe.is_reachable().await {
        println!("  Ollama not reachable at {}.", cfg.ollama_base_url);
        if prompt_yes("Start `ollama serve` for you?", true)? {
            let sp = SpinnerTask::start("Starting `ollama serve`…");
            let started = start_if_down(&probe, cfg).await;
            sp.finish_clear();
            if started {
                println!("  Ollama server started.");
            } else {
                println!(
                        "  Could not start Ollama — install it (`brew install ollama`) and run `ollama serve` manually."
                    );
            }
        }
    }
    let listed = probe.list_installed_models().await;
    Ok((probe, listed))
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

pub(crate) fn role_think(kind: AgentKind) -> ThinkLevel {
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

const ROLES: [AgentKind; 3] = [
    AgentKind::Orchestrator,
    AgentKind::Coding,
    AgentKind::Research,
];

/// What `devcode setup` was asked to do. With any role flag (or `yes`) it runs
/// without prompts; otherwise it is the interactive wizard.
#[derive(Debug, Default, Clone)]
pub struct SetupOptions {
    pub force: bool,
    pub local_only: bool,
    pub list: bool,
    pub yes: bool,
    pub no_test: bool,
    pub all: Option<String>,
    pub orchestrator: Option<String>,
    pub coding: Option<String>,
    pub research: Option<String>,
    /// `role=level` pairs, e.g. `coding=medium`.
    pub think: Vec<String>,
}

impl SetupOptions {
    fn has_assignments(&self) -> bool {
        self.all.is_some()
            || self.orchestrator.is_some()
            || self.coding.is_some()
            || self.research.is_some()
            || !self.think.is_empty()
    }

    /// True when a flag names a local model, which has to be checked against the installed list.
    fn names_local_model(&self) -> bool {
        self.all.is_some()
            || self.coding.is_some()
            || self.research.is_some()
            || self
                .orchestrator
                .as_deref()
                .is_some_and(|v| cloud_backend(v).is_none())
    }
}

/// `auto` or a provider id, normalised; `None` for anything else (a local model tag).
fn cloud_backend(raw: &str) -> Option<String> {
    let v = raw.trim().to_ascii_lowercase();
    (v == "auto" || ProviderId::parse(&v).is_some()).then_some(v)
}

/// An installed model plus what Ollama says it can do (`None` = not reported).
#[derive(Debug, Clone)]
pub struct ModelRow {
    pub model: InstalledModel,
    pub tools: Option<bool>,
    pub thinking: Option<bool>,
}

impl ModelRow {
    /// Every role drives the model through tool calls, so a model that
    /// reports no tool support cannot be used.
    fn usable(&self) -> bool {
        self.tools != Some(false)
    }
}

async fn model_rows(ollama: &OllamaProvider, installed: &[InstalledModel]) -> Vec<ModelRow> {
    let mut rows = Vec::with_capacity(installed.len());
    for model in installed {
        let caps = ollama.model_capabilities(&model.name).await;
        let has = |cap: &str| (!caps.is_empty()).then(|| caps.iter().any(|c| c == cap));
        rows.push(ModelRow {
            model: model.clone(),
            tools: has("tools"),
            thinking: has("thinking"),
        });
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.model.size_bytes));
    rows
}

/// Shortens a long model tag from the left, keeping the distinguishing tail.
fn fit_name(name: &str, width: usize) -> String {
    let len = name.chars().count();
    if len <= width {
        return name.to_string();
    }
    let tail: String = name.chars().skip(len - (width - 1)).collect();
    format!("…{tail}")
}

fn yes_no(v: Option<bool>) -> &'static str {
    match v {
        Some(true) => "yes",
        Some(false) => "NO",
        None => "?",
    }
}

fn roles_using(agents: &AgentsConfig, model: &str) -> String {
    ROLES
        .iter()
        .filter(|k| {
            let a = agents.get(**k);
            a.backend.eq_ignore_ascii_case("local") && a.model.as_deref() == Some(model)
        })
        .map(|k| k.label())
        .collect::<Vec<_>>()
        .join(", ")
}

fn render_model_table(rows: &[ModelRow], current: Option<&AgentsConfig>) -> String {
    let mut out = format!(
        "   #  {:<34} {:>8}  {:>6}  {:<5}  {:<5}  {}\n",
        "model", "size", "params", "tools", "think", "used as"
    );
    for (i, row) in rows.iter().enumerate() {
        out.push_str(&format!(
            "  {:>2}  {:<34} {:>8}  {:>6}  {:<5}  {:<5}  {}\n",
            i + 1,
            fit_name(&row.model.name, 34),
            format_size(row.model.size_bytes),
            row.model.parameter_size.as_deref().unwrap_or("-"),
            yes_no(row.tools),
            yes_no(row.thinking),
            current
                .map(|a| roles_using(a, &row.model.name))
                .unwrap_or_default()
        ));
    }
    out
}

/// The swarm preset: the largest tool-capable model plans and reviews, the
/// smallest one (of at least 4 GB when there is one) builds and researches,
/// so only two models have to stay loaded. `None` when nothing is installed.
#[must_use]
pub fn suggest_agents(rows: &[ModelRow]) -> Option<AgentsConfig> {
    let usable: Vec<&ModelRow> = if rows.iter().any(ModelRow::usable) {
        rows.iter().filter(|r| r.usable()).collect()
    } else {
        rows.iter().collect()
    };
    let largest = usable.iter().max_by_key(|r| r.model.size_bytes)?;
    let small = usable
        .iter()
        .filter(|r| r.model.size_bytes >= 4 << 30)
        .min_by_key(|r| r.model.size_bytes)
        .or_else(|| usable.iter().min_by_key(|r| r.model.size_bytes))?;
    Some(AgentsConfig {
        orchestrator: local_agent(AgentKind::Orchestrator, &largest.model.name),
        coding: local_agent(AgentKind::Coding, &small.model.name),
        research: local_agent(AgentKind::Research, &small.model.name),
    })
}

/// Resolves what the user typed for a model: a row number, an installed tag
/// (bare names match `name:<tag>`), or a new tag to pull.
fn resolve_pick(rows: &[ModelRow], input: &str) -> String {
    let names: Vec<String> = rows.iter().map(|r| r.model.name.clone()).collect();
    match input.trim().parse::<usize>() {
        Ok(n) if (1..=names.len()).contains(&n) => names[n - 1].clone(),
        _ => resolve_installed(&names, input).unwrap_or_else(|| input.trim().to_string()),
    }
}

fn one_line(agents: &AgentsConfig) -> String {
    ROLES
        .iter()
        .map(|k| {
            let a = agents.get(*k);
            format!(
                "{} {}",
                k.label(),
                a.model.as_deref().unwrap_or(a.backend.as_str())
            )
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

/// Resolves a typed tag against installed models: exact hit, or a bare
/// `name` matching an installed `name:<tag>` (e.g. `muse-glimmer-1.5` →
/// `muse-glimmer-1.5:latest`). `None` when nothing installed matches.
#[must_use]
pub fn resolve_installed(installed: &[String], tag: &str) -> Option<String> {
    let tag = tag.trim();
    if installed.iter().any(|m| m == tag) {
        return Some(tag.to_string());
    }
    installed
        .iter()
        .find(|m| m.starts_with(&format!("{tag}:")))
        .cloned()
}

/// Offers to pull `model` when it is not installed. Returns false if it is still missing.
async fn ensure_pulled(ollama: &OllamaProvider, rows: &[ModelRow], model: &str) -> Result<bool> {
    if rows.iter().any(|r| r.model.name == model) {
        return Ok(true);
    }
    if !prompt_yes(
        &format!("`{model}` is not installed. Pull it now (may take a while)?"),
        true,
    )? {
        return Ok(false);
    }
    println!("  Pulling `{model}` — large models can take many minutes…");
    ollama.pull_model(model).await?;
    Ok(true)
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
    let model =
        Some(prompt("Model override (blank = provider default): ")?).filter(|m| !m.is_empty());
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

/// Asks for one role in custom mode: a row number, a tag, `cloud`, or Enter to keep the default.
async fn configure_role(
    rows: &[ModelRow],
    kind: AgentKind,
    local_only: bool,
    default: &AgentConfig,
) -> Result<AgentConfig> {
    let default_label = default
        .model
        .clone()
        .unwrap_or_else(|| default.backend.clone());
    let cloud_hint = if local_only || kind != AgentKind::Orchestrator {
        ""
    } else {
        ", `cloud` for a subscription/API"
    };
    let raw = prompt(&format!(
        "  {:<12} # or model tag{cloud_hint} [{default_label}]: ",
        kind.label()
    ))?;
    if raw.is_empty() {
        return Ok(default.clone());
    }
    if !cloud_hint.is_empty() && raw.eq_ignore_ascii_case("cloud") {
        return pick_cloud_agent(kind, &default.backend).await;
    }
    Ok(local_agent(kind, &resolve_pick(rows, &raw)))
}

async fn choose_interactively(
    cfg: &DevcodeConfig,
    rows: &[ModelRow],
    local_only: bool,
) -> Result<AgentsConfig> {
    let suggested = suggest_agents(rows);
    let Some(suggested) = suggested else {
        println!("\nNo local models are installed yet.");
        let model = prompt_default("Model to pull and use for every role", DEFAULT_MODEL)?;
        return Ok(solo_agents(&model));
    };
    let two_models = suggested.orchestrator.model != suggested.coding.model;
    println!("\nHow should devcode use them?");
    println!(
        "  1) Swarm   a big model plans and reviews, a small one builds\n             {}",
        one_line(&suggested)
    );
    println!("  2) Solo    one model for every role");
    println!("  3) Custom  pick a model for each role");
    if cfg.setup_completed {
        println!("  4) Keep    {}", one_line(&cfg.agents));
    }
    let default_choice = if two_models { 0 } else { 1 };
    let count = if cfg.setup_completed { 4 } else { 3 };
    let choice = loop {
        let raw = prompt(&format!("Choice [{}]: ", default_choice + 1))?;
        match parse_menu_choice(&raw, count, default_choice) {
            Some(c) => break c,
            None => println!("  Enter a number from 1 to {count}."),
        }
    };
    match choice {
        0 => Ok(suggested),
        1 => {
            let default = suggested.orchestrator.model.clone().unwrap_or_default();
            let raw = prompt(&format!("  Model, # or tag [{default}]: "))?;
            let model = if raw.is_empty() {
                default
            } else {
                resolve_pick(rows, &raw)
            };
            Ok(solo_agents(&model))
        }
        2 => {
            let base = if cfg.setup_completed {
                cfg.agents.clone()
            } else {
                suggested
            };
            println!("\nEnter = keep the value in brackets.");
            let mut agents = base.clone();
            for kind in ROLES {
                *agents.get_mut(kind) =
                    configure_role(rows, kind, local_only, base.get(kind)).await?;
            }
            Ok(agents)
        }
        _ => Ok(cfg.agents.clone()),
    }
}

/// Ollama cannot be reached, so no local model can be listed, pulled or tested: the saved
/// roles can still be kept, and the orchestrator can still move to a cloud provider.
async fn choose_without_ollama(cfg: &DevcodeConfig, local_only: bool) -> Result<AgentsConfig> {
    println!("\nOllama is down, so local models cannot be listed or changed right now.");
    println!("  1) Keep    {}", one_line(&cfg.agents));
    let count = if local_only {
        1
    } else {
        println!(
            "  2) Cloud   keep coding and research, pick a cloud provider for the orchestrator"
        );
        2
    };
    let choice = loop {
        let raw = prompt("Choice [1]: ")?;
        match parse_menu_choice(&raw, count, 0) {
            Some(c) => break c,
            None => println!("  Enter a number from 1 to {count}."),
        }
    };
    let mut agents = cfg.agents.clone();
    if choice == 1 {
        agents.orchestrator =
            pick_cloud_agent(AgentKind::Orchestrator, &cfg.agents.orchestrator.backend).await?;
    }
    Ok(agents)
}

/// A model that reports no `thinking` capability rejects a thinking level, so its roles
/// run with thinking off. Returns the models that were changed.
fn disable_unsupported_thinking(agents: &mut AgentsConfig, rows: &[ModelRow]) -> Vec<String> {
    let mut changed = Vec::new();
    for kind in ROLES {
        let agent = agents.get_mut(kind);
        if !agent.backend.eq_ignore_ascii_case("local") {
            continue;
        }
        let Some(model) = agent.model.clone() else {
            continue;
        };
        let no_thinking = rows
            .iter()
            .any(|r| r.model.name == model && r.thinking == Some(false));
        if no_thinking && agent.think != Some(ThinkLevel::None) {
            agent.think = Some(ThinkLevel::None);
            if !changed.contains(&model) {
                changed.push(model);
            }
        }
    }
    changed
}

fn solo_agents(model: &str) -> AgentsConfig {
    AgentsConfig {
        orchestrator: local_agent(AgentKind::Orchestrator, model),
        coding: local_agent(AgentKind::Coding, model),
        research: local_agent(AgentKind::Research, model),
    }
}

/// Applies `--all` / `--orchestrator` / `--coding` / `--research` on top of `base`.
/// A model that is not installed is an error here: nothing is pulled without a prompt.
pub fn apply_assignments(
    base: &AgentsConfig,
    opts: &SetupOptions,
    rows: &[ModelRow],
) -> Result<AgentsConfig> {
    let names: Vec<String> = rows.iter().map(|r| r.model.name.clone()).collect();
    let resolve = |raw: &str| -> Result<String> {
        resolve_installed(&names, raw).ok_or_else(|| {
            anyhow::anyhow!(
                "`{raw}` is not an installed Ollama model. Installed: {}. Pull it with `ollama pull {raw}` or run `devcode setup` without flags.",
                if names.is_empty() {
                    "(none)".to_string()
                } else {
                    names.join(", ")
                }
            )
        })
    };
    let mut agents = base.clone();
    for kind in ROLES {
        let flag = match kind {
            AgentKind::Orchestrator => &opts.orchestrator,
            AgentKind::Coding => &opts.coding,
            AgentKind::Research => &opts.research,
        };
        let Some(raw) = flag.as_ref().or(opts.all.as_ref()) else {
            continue;
        };
        if raw.trim().is_empty() {
            anyhow::bail!(
                "`--{}` needs a model name",
                if flag.is_some() { kind.label() } else { "all" }
            );
        }
        let cloud = (kind == AgentKind::Orchestrator && flag.is_some())
            .then(|| cloud_backend(raw))
            .flatten();
        *agents.get_mut(kind) = match cloud {
            Some(backend) => AgentConfig {
                backend,
                model: None,
                think: None,
            },
            None => {
                let think = agents
                    .get(kind)
                    .think
                    .filter(|_| agents.get(kind).backend.eq_ignore_ascii_case("local"));
                let mut agent = local_agent(kind, &resolve(raw)?);
                if think.is_some() {
                    agent.think = think;
                }
                agent
            }
        };
    }
    for pair in &opts.think {
        let (role, level) = pair.split_once('=').ok_or_else(|| {
            anyhow::anyhow!("`--think {pair}`: expected role=level, e.g. coding=medium")
        })?;
        let kind = AgentKind::parse(role).ok_or_else(|| {
            anyhow::anyhow!(
                "`--think {pair}`: unknown role `{role}` (orchestrator, coding, research)"
            )
        })?;
        let level = ThinkLevel::from_label(level).ok_or_else(|| {
            anyhow::anyhow!("`--think {pair}`: unknown level `{level}` (none, minimal, low, medium, high, xhigh, max)")
        })?;
        agents.get_mut(kind).think = Some(level);
    }
    Ok(agents)
}

fn local_models(agents: &AgentsConfig) -> Vec<String> {
    let mut models: Vec<String> = Vec::new();
    for kind in ROLES {
        let a = agents.get(kind);
        if a.backend.eq_ignore_ascii_case("local") {
            if let Some(m) = &a.model {
                if !models.contains(m) {
                    models.push(m.clone());
                }
            }
        }
    }
    models
}

/// Loads `model` at the configured context size and asks for one tool call.
/// Returns how long it took and whether the model produced the tool call.
async fn test_model(
    cfg: &DevcodeConfig,
    model: &str,
    think: ThinkLevel,
) -> Result<(std::time::Duration, bool)> {
    let provider = OllamaProvider::new(&cfg.ollama_base_url, model, cfg.local_num_ctx)
        .with_guards(test_deadline(cfg), 8_000);
    let started = std::time::Instant::now();
    let resp = provider
        .complete(CompletionRequest {
            messages: vec![
                // Worded like a normal request. "Reply only with the tool call" makes some
                // models (inkling-2-mini) write the call out as text and fail a test they
                // pass in real use.
                Message::system("You are a helpful assistant with tools."),
                Message::user("Use the `ping` tool to check health, with ok set to true."),
            ],
            tools: vec![ToolDefinition {
                name: "ping".to_string(),
                description: "Health check.".to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "ok": { "type": "boolean" } },
                    "required": ["ok"]
                }),
            }],
            think,
            temperature: Some(0.0),
        })
        .await?;
    Ok((started.elapsed(), !resp.tool_calls.is_empty()))
}

/// The runtime waits 3x the step timeout for a cold model to start answering; the test's one
/// deadline covers the same cold load, so it must not be tighter.
fn test_deadline(cfg: &DevcodeConfig) -> std::time::Duration {
    std::time::Duration::from_secs(cfg.local_step_timeout_secs.saturating_mul(3).max(180))
}

/// The model is already loaded when the probe runs, so its three one-token calls only read
/// a short prompt; a runner that stalls here must not hold setup for the load deadline.
const CACHE_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

fn cache_note(cache: Option<bool>) -> &'static str {
    match cache {
        Some(true) => " · prompt cache: yes",
        Some(false) => " · prompt cache: no",
        None => "",
    }
}

/// One line per model that has no working prompt cache and serves a role that runs
/// multi-step tool loops. The orchestrator makes single calls, so it is not a reason to warn.
fn prompt_cache_warnings(agents: &AgentsConfig, cache: &[(String, Option<bool>)]) -> Vec<String> {
    let mut out = Vec::new();
    for (model, cached) in cache {
        if *cached != Some(false) {
            continue;
        }
        let roles: Vec<&str> = [AgentKind::Coding, AgentKind::Research]
            .into_iter()
            .filter(|kind| {
                let a = agents.get(*kind);
                a.backend.eq_ignore_ascii_case("local") && a.model.as_deref() == Some(model)
            })
            .map(AgentKind::label)
            .collect();
        if roles.is_empty() {
            continue;
        }
        let (roles, noun) = if roles.len() == 1 {
            (roles[0].to_string(), "that role")
        } else {
            (roles.join(" and "), "those roles")
        };
        out.push(format!(
            "`{model}` does not reuse its prompt cache, so as the {roles} model it re-reads the whole conversation on every step. A model that caches is faster in {noun}; keep `{model}` for the orchestrator, which makes single calls."
        ));
    }
    out
}

fn system_memory_bytes() -> Option<u64> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// Loads each chosen model once and reports load time, tool calling and memory.
/// Returns false when a model cannot do the job.
async fn test_agents(
    cfg: &DevcodeConfig,
    ollama: &OllamaProvider,
    agents: &AgentsConfig,
    rows: &[ModelRow],
) -> bool {
    let models = local_models(agents);
    let mut all_ok = true;
    let mut cache: Vec<(String, Option<bool>)> = Vec::new();
    println!(
        "\nTesting the models (loads each one at num_ctx {}):",
        cfg.local_num_ctx
    );
    for model in &models {
        let sp = SpinnerTask::start(format!("Loading `{model}`…"));
        let no_thinking = rows
            .iter()
            .any(|r| &r.model.name == model && r.thinking == Some(false));
        let think = if no_thinking {
            ThinkLevel::None
        } else {
            ThinkLevel::Low
        };
        let outcome = test_model(cfg, model, think).await;
        sp.finish_clear();
        match outcome {
            Ok((took, true)) => {
                let sp = SpinnerTask::start(format!("Checking the prompt cache of `{model}`…"));
                let cached = OllamaProvider::new(&cfg.ollama_base_url, model, cfg.local_num_ctx)
                    .with_first_byte_timeout(CACHE_PROBE_TIMEOUT)
                    .prompt_cache_probe(model)
                    .await;
                sp.finish_clear();
                println!(
                    "  ok    {model} — answered with a tool call in {:.1}s{}",
                    took.as_secs_f64(),
                    cache_note(cached)
                );
                cache.push((model.clone(), cached));
            }
            Ok((took, false)) => {
                all_ok = false;
                println!(
                    "  FAIL  {model} — replied in {:.1}s but made no tool call; devcode drives every role through tool calls, pick another model",
                    took.as_secs_f64()
                );
            }
            Err(err) => {
                all_ok = false;
                let text = format!("{err:#}");
                if text.contains("timeout") || text.contains("timed out") {
                    println!(
                        "  FAIL  {model} — did not load and answer within {}s (a cold load at num_ctx {} can be slow: re-run, or lower `local_num_ctx`)",
                        test_deadline(cfg).as_secs(),
                        cfg.local_num_ctx
                    );
                } else {
                    println!("  FAIL  {model} — {text}");
                }
            }
        }
    }
    let loaded = ollama.loaded_models().await;
    let used: u64 = loaded
        .iter()
        .filter(|(name, _)| models.contains(name))
        .map(|(_, size)| size)
        .sum();
    if used > 0 {
        match system_memory_bytes() {
            Some(total) => {
                println!(
                    "  Memory: {} loaded for {} model(s), of {} RAM",
                    format_size(used),
                    models.len(),
                    format_size(total)
                );
                if used.saturating_mul(10) > total.saturating_mul(8) {
                    println!(
                        "  Warning: these models will not all stay loaded, so every switch between roles reloads one (a long pause). Use fewer distinct models or lower `local_num_ctx` in the config."
                    );
                }
            }
            None => println!(
                "  Memory: {} loaded for {} model(s)",
                format_size(used),
                models.len()
            ),
        }
    }
    for warning in prompt_cache_warnings(agents, &cache) {
        println!("  Warning: {warning}");
    }
    all_ok
}

/// Runs setup and returns the updated config (also persisted globally).
pub async fn run_setup(opts: &SetupOptions) -> Result<DevcodeConfig> {
    let mut cfg = DevcodeConfig::load(None)?;
    let scripted = opts.has_assignments() || opts.yes;

    let (ollama, listed) = if scripted || opts.list {
        let probe = OllamaProvider::new(&cfg.ollama_base_url, DEFAULT_MODEL, cfg.local_num_ctx);
        start_if_down(&probe, &cfg).await;
        let listed = probe.list_installed_models().await;
        (probe, listed)
    } else {
        if cfg.setup_completed && !opts.force {
            println!("devcode is already set up:");
            print_agents(&cfg.agents);
            if !prompt_yes("\nReconfigure agents?", false)? {
                return Ok(cfg);
            }
        }
        println!("=== devcode setup ===\nThree roles: the orchestrator plans, reviews and takes escalations; coding edits and verifies; research explores read-only.");
        ensure_ollama(&cfg).await?
    };
    // A failed listing is "Ollama is down", not "nothing is installed".
    let ollama_down = listed.as_ref().err().map(|e| format!("{e:#}"));
    let installed = listed.unwrap_or_default();
    if let Some(err) = &ollama_down {
        let unreachable = format!(
            "Ollama is not reachable at {} ({err}); start it with `ollama serve` (install: `brew install ollama`) and run this again",
            cfg.ollama_base_url
        );
        if opts.list || !cfg.setup_completed || (scripted && opts.names_local_model()) {
            anyhow::bail!("{unreachable}");
        }
        if scripted && !opts.no_test {
            anyhow::bail!(
                "{unreachable}, or pass `--no-test` to save this change without loading the models"
            );
        }
    }
    let rows = model_rows(&ollama, &installed).await;
    if !rows.is_empty() {
        println!("\nLocal models (Ollama at {}):", cfg.ollama_base_url);
        print!(
            "{}",
            render_model_table(&rows, cfg.setup_completed.then_some(&cfg.agents))
        );
    }
    if opts.list {
        if rows.is_empty() {
            println!("No local models installed. Pull one with `ollama pull {DEFAULT_MODEL}`.");
        }
        return Ok(cfg);
    }

    let mut agents = if scripted {
        let base = if cfg.setup_completed {
            cfg.agents.clone()
        } else {
            suggest_agents(&rows).ok_or_else(|| {
                anyhow::anyhow!(
                    "no local models are installed; run `ollama pull {DEFAULT_MODEL}` first"
                )
            })?
        };
        apply_assignments(&base, opts, &rows)?
    } else if ollama_down.is_some() {
        choose_without_ollama(&cfg, opts.local_only).await?
    } else {
        choose_interactively(&cfg, &rows, opts.local_only).await?
    };

    // Coding and research run on Ollama; only the orchestrator can be a cloud provider.
    for kind in [AgentKind::Coding, AgentKind::Research] {
        if !agents.get(kind).backend.eq_ignore_ascii_case("local") {
            anyhow::bail!(
                "the {} agent must be a local Ollama model; only the orchestrator can use a cloud provider",
                kind.label()
            );
        }
    }
    if !scripted && ollama_down.is_none() {
        for model in local_models(&agents) {
            if !ensure_pulled(&ollama, &rows, &model).await? {
                anyhow::bail!("`{model}` is not installed; setup was not saved");
            }
        }
    }
    for model in local_models(&agents) {
        if rows.iter().any(|r| r.model.name == model && !r.usable()) {
            println!(
                "\n  Warning: Ollama reports that `{model}` does not support tool calls. devcode drives every role through tool calls, so it will not work in any role."
            );
        }
    }

    for model in disable_unsupported_thinking(&mut agents, &rows) {
        println!(
            "\n  Note: Ollama reports that `{model}` does not support thinking, so its roles run with think: none."
        );
    }

    let run_test = !opts.no_test
        && ollama_down.is_none()
        && !local_models(&agents).is_empty()
        && (scripted || prompt_yes("\nLoad and test the chosen models now?", true)?);
    if run_test && !test_agents(&cfg, &ollama, &agents, &rows).await {
        if scripted {
            anyhow::bail!(
                "a model failed the load test; setup was not saved (re-run with `--no-test` to save anyway)"
            );
        }
        if !prompt_yes("\nA model failed the test. Save this setup anyway?", false)? {
            anyhow::bail!("setup was not saved");
        }
    }

    for kind in ROLES {
        let agent = agents.get_mut(kind);
        if agent.backend.eq_ignore_ascii_case("local") && agent.think.is_none() {
            agent.think = Some(role_think(kind));
        }
    }
    cfg.agents = agents;
    cfg.setup_completed = true;
    cfg.sync_legacy_from_agents();
    let path = cfg.save_global()?;
    println!("\nSetup saved to {}:", path.display());
    print_agents(&cfg.agents);
    let distinct = cfg.agents.orchestrator.model != cfg.agents.coding.model
        || !cfg
            .agents
            .orchestrator
            .backend
            .eq_ignore_ascii_case("local");
    println!("\nNext:");
    println!("  devcode                         start the REPL");
    if distinct {
        println!("  /swarm <task>                   the orchestrator writes work orders, the coding model executes them");
    }
    println!("  devcode setup --coding <model>  change one role without the wizard (also --orchestrator, --research, --all)");
    println!("  devcode setup --think coding=medium   change a thinking level");
    println!("  devcode setup --list            show installed models and what they are used for");
    Ok(cfg)
}

/// First-run gate used by `main`: runs the wizard only for interactive
/// launches with no config file at all. Returns `Some(cfg)` if setup ran.
pub async fn maybe_first_run_setup(repo_root: Option<&std::path::Path>) -> Option<DevcodeConfig> {
    if !is_interactive() || !DevcodeConfig::is_first_run(repo_root) {
        return None;
    }
    println!("Welcome to devcode — no config found yet. Running first-time setup…\n(run `devcode setup --force` anytime to reconfigure)");
    match run_setup(&SetupOptions::default()).await {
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

    fn row(name: &str, gb: u64, tools: Option<bool>) -> ModelRow {
        ModelRow {
            model: fake_model(name, gb),
            tools,
            thinking: Some(true),
        }
    }

    fn four_models() -> Vec<ModelRow> {
        vec![
            row("muse-glimmer-1.5:latest", 19, Some(true)),
            row("ornith-1.5:9b", 6, Some(true)),
            row("qwen4:35b-a3b", 36, Some(true)),
            row("embed-tiny:latest", 1, Some(false)),
        ]
    }

    #[test]
    fn swarm_suggestion_pairs_the_largest_with_the_smallest_tool_capable_model() {
        let s = suggest_agents(&four_models()).unwrap();
        assert_eq!(s.orchestrator.model.as_deref(), Some("qwen4:35b-a3b"));
        assert_eq!(s.coding.model.as_deref(), Some("ornith-1.5:9b"));
        assert_eq!(s.research.model, s.coding.model);
        assert_eq!(s.coding.think, Some(ThinkLevel::High));
    }

    #[test]
    fn suggest_agents_single_model_reused() {
        let s = suggest_agents(&[row("only:1", 8, None)]).unwrap();
        assert_eq!(s.coding.model, s.orchestrator.model);
        assert!(suggest_agents(&[]).is_none());
    }

    #[test]
    fn picks_resolve_numbers_tags_and_new_tags() {
        let rows = four_models();
        assert_eq!(resolve_pick(&rows, "2"), "ornith-1.5:9b");
        assert_eq!(
            resolve_pick(&rows, "muse-glimmer-1.5"),
            "muse-glimmer-1.5:latest"
        );
        assert_eq!(resolve_pick(&rows, "new-model:7b"), "new-model:7b");
        assert_eq!(resolve_pick(&rows, "9"), "9");
    }

    #[test]
    fn flag_assignments_change_only_the_named_roles() {
        let rows = four_models();
        let base = solo_agents("qwen4:35b-a3b");
        let opts = SetupOptions {
            coding: Some("ornith-1.5".into()),
            think: vec!["coding=medium".into()],
            ..Default::default()
        };
        let agents = apply_assignments(&base, &opts, &rows).unwrap();
        assert_eq!(agents.coding.model.as_deref(), Some("ornith-1.5:9b"));
        assert_eq!(agents.coding.think, Some(ThinkLevel::Medium));
        assert_eq!(agents.orchestrator, base.orchestrator);
        assert_eq!(agents.research, base.research);

        let all = SetupOptions {
            all: Some("muse-glimmer-1.5".into()),
            orchestrator: Some("claude-cli".into()),
            ..Default::default()
        };
        let agents = apply_assignments(&base, &all, &rows).unwrap();
        assert_eq!(agents.orchestrator.backend, "claude-cli");
        assert_eq!(
            agents.research.model.as_deref(),
            Some("muse-glimmer-1.5:latest")
        );

        let missing = SetupOptions {
            coding: Some("nope".into()),
            ..Default::default()
        };
        let err = apply_assignments(&base, &missing, &rows)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not an installed Ollama model") && err.contains("ornith-1.5:9b"));
        let bad_think = SetupOptions {
            think: vec!["coding=turbo".into()],
            ..Default::default()
        };
        assert!(apply_assignments(&base, &bad_think, &rows).is_err());
    }

    #[test]
    fn blank_role_flag_is_an_error_not_the_first_installed_model() {
        let rows = four_models();
        let base = solo_agents("ornith-1.5:9b");
        for opts in [
            SetupOptions {
                coding: Some(String::new()),
                ..Default::default()
            },
            SetupOptions {
                all: Some("  ".into()),
                ..Default::default()
            },
        ] {
            let err = apply_assignments(&base, &opts, &rows)
                .unwrap_err()
                .to_string();
            assert!(err.contains("needs a model name"), "{err}");
        }
        let names = vec!["a:1".to_string()];
        assert_eq!(resolve_installed(&names, ""), None);
    }

    #[test]
    fn roles_on_a_model_without_thinking_run_with_thinking_off() {
        let mut rows = four_models();
        rows[1].thinking = Some(false);
        let mut agents = suggest_agents(&rows).unwrap();
        let changed = disable_unsupported_thinking(&mut agents, &rows);
        assert_eq!(changed, vec!["ornith-1.5:9b".to_string()]);
        assert_eq!(agents.coding.think, Some(ThinkLevel::None));
        assert_eq!(agents.research.think, Some(ThinkLevel::None));
        assert_eq!(agents.orchestrator.think, Some(ThinkLevel::XHigh));
    }

    #[test]
    fn only_local_model_flags_need_the_installed_list() {
        let cloud = SetupOptions {
            orchestrator: Some("Claude-CLI".into()),
            think: vec!["coding=low".into()],
            ..Default::default()
        };
        assert!(!cloud.names_local_model());
        let local = SetupOptions {
            orchestrator: Some("qwen4:35b-a3b".into()),
            ..Default::default()
        };
        assert!(local.names_local_model());
    }

    #[test]
    fn prompt_cache_result_is_reported_only_when_known() {
        assert_eq!(cache_note(Some(true)), " · prompt cache: yes");
        assert_eq!(cache_note(Some(false)), " · prompt cache: no");
        assert_eq!(cache_note(None), "");
    }

    #[test]
    fn only_tool_loop_roles_on_a_model_without_prompt_cache_are_warned_about() {
        let mut agents = solo_agents("glimmer");
        let no_cache = vec![("glimmer".to_string(), Some(false))];
        let warnings = prompt_cache_warnings(&agents, &no_cache);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("as the coding and research model"));
        assert!(warnings[0].contains("keep `glimmer` for the orchestrator"));
        assert!(!warnings[0].contains('\n'));

        *agents.get_mut(AgentKind::Research) = local_agent(AgentKind::Research, "inkling");
        let warnings = prompt_cache_warnings(&agents, &no_cache);
        assert!(warnings[0].contains("as the coding model"), "{warnings:?}");

        // Orchestrator only: single calls, nothing to warn about.
        *agents.get_mut(AgentKind::Coding) = local_agent(AgentKind::Coding, "ornith");
        assert!(prompt_cache_warnings(&agents, &no_cache).is_empty());

        // A working or unmeasured cache is never a warning.
        let agents = solo_agents("ornith");
        for known in [Some(true), None] {
            assert!(prompt_cache_warnings(&agents, &[("ornith".to_string(), known)]).is_empty());
        }
    }

    #[test]
    fn model_test_allows_as_long_as_a_runtime_cold_load() {
        let cfg = DevcodeConfig::default();
        assert_eq!(
            test_deadline(&cfg).as_secs(),
            cfg.local_step_timeout_secs * 3
        );
    }

    #[test]
    fn model_table_shows_capabilities_and_current_roles() {
        let table = render_model_table(&four_models(), Some(&solo_agents("ornith-1.5:9b")));
        assert!(table.contains("orchestrator, coding, research"));
        let embed = table.lines().find(|l| l.contains("embed-tiny")).unwrap();
        assert!(embed.contains("NO"));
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
