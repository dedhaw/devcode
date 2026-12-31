use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::ThinkLevel;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DevcodeConfig {
    #[serde(default = "default_ollama_url")]
    pub ollama_base_url: String,
    #[serde(default = "default_local_model")]
    pub local_model: String,
    #[serde(default = "default_num_ctx")]
    pub local_num_ctx: usize,
    #[serde(default = "default_local_temperature")]
    pub local_temperature: f32,
    #[serde(default = "default_scout_think")]
    pub scout_think: ThinkLevel,
    #[serde(default = "default_builder_think")]
    pub builder_think: ThinkLevel,
    /// Preferred cloud subscription backend: "auto", "claude-cli", "codex-cli", "gemini-cli", "copilot", "openai-compat"
    #[serde(default = "default_cloud_backend")]
    pub cloud_backend: String,
    #[serde(default)]
    pub cloud_model: Option<String>,
    #[serde(default = "default_max_local_retries")]
    pub max_local_retries: usize,
    #[serde(default = "default_scout_max_steps")]
    pub scout_max_steps: usize,
    #[serde(default = "default_builder_max_steps")]
    pub builder_max_steps: usize,
    #[serde(default = "default_local_step_timeout_secs")]
    pub local_step_timeout_secs: u64,
    #[serde(default = "default_local_max_thinking_chars")]
    pub local_max_thinking_chars: usize,
    #[serde(default = "default_sandbox_bash")]
    pub sandbox_bash: bool,
    /// Isolate agent edits onto a clean `devcode/<session>` git worktree when in a git repo
    #[serde(default = "default_auto_worktree")]
    pub auto_worktree: bool,
    /// Automatically create checkpoint commits on the isolated session branch after Builder edits
    #[serde(default = "default_auto_commit")]
    pub auto_commit: bool,
    /// Automatically record turns to the active SageOx team ledger when `.sageox/` is present
    #[serde(default = "default_ox_record")]
    pub ox_record: bool,
    /// Swarm mode: how many times the orchestrator may issue fix orders after a failed final verification.
    #[serde(default = "default_swarm_max_rounds")]
    pub swarm_max_rounds: usize,
    /// Swarm mode: the most work orders the orchestrator may write per round.
    #[serde(default = "default_swarm_max_orders")]
    pub swarm_max_orders: usize,
    /// Swarm mode: how many workers may run at once. Orders that touch different files run
    /// together. Ollama serves a model's requests one at a time unless the server was
    /// started with `OLLAMA_NUM_PARALLEL` at least this high.
    #[serde(default = "default_swarm_parallel")]
    pub swarm_parallel: usize,
    /// Requests per model the local Ollama server should serve at once
    /// (`OLLAMA_NUM_PARALLEL`). devcode starts Ollama with it, and restarts an idle macOS
    /// Ollama app that runs without it. Each slot reserves its own context, so memory
    /// per loaded model grows with it. `0` leaves the server alone.
    /// Swarm mode: a worker step that thinks longer than this many characters is cut off
    /// and retried with thinking off. `0` uses `local_max_thinking_chars`.
    #[serde(default = "default_swarm_worker_max_thinking_chars")]
    pub swarm_worker_max_thinking_chars: usize,
    #[serde(default = "default_ollama_num_parallel")]
    pub ollama_num_parallel: usize,
    /// Swarm mode: thinking level for a local orchestrator while it writes work orders.
    /// Low by default: on the benchmark tasks it planned 3-4x faster than xhigh with the
    /// same pass rate. `/plan` keeps the orchestrator's own level.
    #[serde(default = "default_swarm_worker_think")]
    pub swarm_plan_think: ThinkLevel,
    /// Swarm mode: thinking level for workers. Work orders are copy-and-apply, so low is enough.
    #[serde(default = "default_swarm_worker_think")]
    pub swarm_worker_think: ThinkLevel,
    /// Swarm mode: the most model steps one worker may take.
    #[serde(default = "default_swarm_worker_max_steps")]
    pub swarm_worker_max_steps: usize,
    /// Swarm mode: the longest one worker may run before it is stopped and reported as failed.
    #[serde(default = "default_swarm_worker_timeout_secs")]
    pub swarm_worker_timeout_secs: u64,
    /// Swarm mode: gather evidence for every task the way a diagnosis task gets it (the
    /// failing command when `swarm_direct_evidence` allows it, else the Scout). Off by
    /// default: the orchestrator gets the matched files inlined instead, which costs no
    /// model time. The Scout still runs when nothing matches.
    #[serde(default)]
    pub swarm_scout: bool,
    /// Swarm mode: for a diagnosis task that names its failing build / test command, run the
    /// command and hand the orchestrator the failure output with the source it points at,
    /// without the Scout. Off: the Scout investigates every diagnosis task.
    #[serde(default = "default_swarm_direct_evidence")]
    pub swarm_direct_evidence: bool,
    /// Swarm mode: the orchestrator returns its exact edits as data and devcode applies
    /// them itself, so a worker model runs only for an order without edits or one whose
    /// edits did not apply. Off: every order goes to a worker, as before.
    #[serde(default = "default_swarm_direct_edits")]
    pub swarm_direct_edits: bool,
    /// Per-role agent assignments written by `devcode setup` (orchestrator / coding / research).
    /// When `setup_completed` is true these take precedence over the legacy
    /// `local_model` / `*_think` / `cloud_backend` fields above.
    #[serde(default)]
    pub agents: AgentsConfig,
    /// True once `devcode setup` has run. Absence of a config file (or this
    /// flag being false) triggers the first-run wizard on an interactive launch.
    #[serde(default)]
    pub setup_completed: bool,
    /// REPL chrome (top/bottom bars). Empty `top_bar_template` hides the top bar.
    #[serde(default)]
    pub ui: UiConfig,
}

/// Customizable REPL chrome. `top_bar_template` supports placeholders:
/// `{agents}`, `{session}`, `{model}` (coding model), `{think}`, `{cloud}`,
/// `{ox}`, `{ctx}` (context % or `—`), `{debug}`, `{thinking}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiConfig {
    #[serde(default = "default_top_bar")]
    pub top_bar: bool,
    #[serde(default = "default_bottom_bar")]
    pub bottom_bar: bool,
    #[serde(default = "default_top_bar_template")]
    pub top_bar_template: String,
}

fn default_top_bar() -> bool {
    true
}
fn default_bottom_bar() -> bool {
    true
}
fn default_top_bar_template() -> String {
    "{agents}  ·  {model} ({think})  ·  {cloud}  ·  {ox}  ·  ctx {ctx}%".to_string()
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            top_bar: default_top_bar(),
            bottom_bar: default_bottom_bar(),
            top_bar_template: default_top_bar_template(),
        }
    }
}

/// The three named roles `devcode setup` assigns a backend to.
/// - `orchestrator`: plans, synthesizes Scout findings, and escalates after
///   2 failed verification loops (cloud subscription / API / local fallback).
/// - `coding`: the Builder — read-before-edit file changes + verification.
/// - `research`: the Scout — read-only exploration, briefs the orchestrator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentKind {
    Orchestrator,
    Coding,
    Research,
}

impl AgentKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Orchestrator => "orchestrator",
            Self::Coding => "coding",
            Self::Research => "research",
        }
    }
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "orchestrator" | "architect" => Some(Self::Orchestrator),
            "coding" | "builder" => Some(Self::Coding),
            "research" | "scout" => Some(Self::Research),
            _ => None,
        }
    }
}

/// One agent's backend. `backend` is `"local"` (Ollama, `model` required) or a
/// `devcode_providers::auth::ProviderId` string (e.g. `"claude-cli"`,
/// `"openai-codex"`, `"anthropic"`) for cloud/API roles. `"auto"` is only
/// meaningful for the orchestrator: resolve via vault/env/CLI bridges.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentConfig {
    #[serde(default = "default_local_backend")]
    pub backend: String,
    #[serde(default)]
    pub model: Option<String>,
    /// Thinking effort for local agents (`none|minimal|low|medium|high|xhigh|max`);
    /// ignored for cloud backends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think: Option<ThinkLevel>,
}

fn default_local_backend() -> String {
    "local".to_string()
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            backend: default_local_backend(),
            model: None,
            think: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AgentsConfig {
    #[serde(default)]
    pub orchestrator: AgentConfig,
    #[serde(default)]
    pub coding: AgentConfig,
    #[serde(default)]
    pub research: AgentConfig,
}

impl AgentsConfig {
    #[must_use]
    pub fn get(&self, kind: AgentKind) -> &AgentConfig {
        match kind {
            AgentKind::Orchestrator => &self.orchestrator,
            AgentKind::Coding => &self.coding,
            AgentKind::Research => &self.research,
        }
    }
    pub fn get_mut(&mut self, kind: AgentKind) -> &mut AgentConfig {
        match kind {
            AgentKind::Orchestrator => &mut self.orchestrator,
            AgentKind::Coding => &mut self.coding,
            AgentKind::Research => &mut self.research,
        }
    }
    /// Sensible all-local default: small/fast model for research, stronger
    /// thinking for coding, local fallback orchestrator.
    #[must_use]
    pub fn all_local(model: &str) -> Self {
        Self {
            orchestrator: AgentConfig {
                backend: "local".into(),
                model: Some(model.into()),
                think: Some(ThinkLevel::XHigh),
            },
            coding: AgentConfig {
                backend: "local".into(),
                model: Some(model.into()),
                think: Some(ThinkLevel::High),
            },
            research: AgentConfig {
                backend: "local".into(),
                model: Some(model.into()),
                think: Some(ThinkLevel::Low),
            },
        }
    }
}

const DEFAULT_OLLAMA_URL: &str = "http://127.0.0.1:11434";

fn default_ollama_url() -> String {
    std::env::var("OLLAMA_HOST")
        .ok()
        .and_then(|raw| ollama_url_from_host(&raw))
        .unwrap_or_else(|| DEFAULT_OLLAMA_URL.to_string())
}

/// Turns Ollama's `OLLAMA_HOST` forms (`127.0.0.1:11435`, `0.0.0.0`, `http://box:11434/`)
/// into a base URL: the scheme and port are optional there, and the bind-all address is
/// not one a client can connect to.
fn ollama_url_from_host(raw: &str) -> Option<String> {
    let raw = raw.trim().trim_matches(['"', '\'']).trim_end_matches('/');
    if raw.is_empty() {
        return None;
    }
    let (scheme, rest) = raw.split_once("://").unwrap_or(("", raw));
    let (authority, path) = match rest.find('/') {
        Some(i) => rest.split_at(i),
        None => (rest, ""),
    };
    // A colon after any `]` is a port; colons inside `[::1]` are not.
    let (host, port) = match authority.rfind(':') {
        Some(i) if !authority[i..].contains(']') => (&authority[..i], &authority[i + 1..]),
        _ => (authority, ""),
    };
    let host = match host {
        "" | "0.0.0.0" => "127.0.0.1",
        "[::]" => "[::1]",
        other => other,
    };
    Some(match (scheme, port) {
        ("", "") => format!("http://{host}:11434{path}"),
        ("", port) => format!("http://{host}:{port}{path}"),
        (scheme, "") => format!("{scheme}://{host}{path}"),
        (scheme, port) => format!("{scheme}://{host}:{port}{path}"),
    })
}

fn default_local_model() -> String {
    "inkling-2-mini-64k:latest".to_string()
}

fn default_num_ctx() -> usize {
    98_304
}

fn default_local_temperature() -> f32 {
    1.0
}

fn default_scout_think() -> ThinkLevel {
    ThinkLevel::Low
}

fn default_builder_think() -> ThinkLevel {
    ThinkLevel::High
}

fn default_cloud_backend() -> String {
    "auto".to_string()
}

fn default_max_local_retries() -> usize {
    2
}

fn default_scout_max_steps() -> usize {
    16
}

fn default_builder_max_steps() -> usize {
    80
}

fn default_local_step_timeout_secs() -> u64 {
    300
}

fn default_local_max_thinking_chars() -> usize {
    32_000
}

fn default_sandbox_bash() -> bool {
    cfg!(target_os = "macos")
}

fn default_auto_worktree() -> bool {
    true
}

fn default_auto_commit() -> bool {
    true
}

fn default_swarm_worker_max_thinking_chars() -> usize {
    6_000
}

fn default_ollama_num_parallel() -> usize {
    4
}

fn default_swarm_parallel() -> usize {
    3
}

fn default_swarm_worker_think() -> ThinkLevel {
    ThinkLevel::Low
}

fn default_swarm_worker_max_steps() -> usize {
    24
}

// Longer than one bash call may run (600s): a worker that edits and then builds in a
// cold worktree must not be dropped mid-command.
fn default_swarm_worker_timeout_secs() -> u64 {
    900
}

fn default_swarm_direct_evidence() -> bool {
    true
}

fn default_swarm_direct_edits() -> bool {
    true
}

fn default_swarm_max_rounds() -> usize {
    2
}

fn default_swarm_max_orders() -> usize {
    6
}

fn default_ox_record() -> bool {
    true
}

impl Default for DevcodeConfig {
    fn default() -> Self {
        Self {
            ollama_base_url: default_ollama_url(),
            local_model: default_local_model(),
            local_num_ctx: default_num_ctx(),
            local_temperature: default_local_temperature(),
            scout_think: default_scout_think(),
            builder_think: default_builder_think(),
            cloud_backend: default_cloud_backend(),
            cloud_model: None,
            max_local_retries: default_max_local_retries(),
            scout_max_steps: default_scout_max_steps(),
            builder_max_steps: default_builder_max_steps(),
            local_step_timeout_secs: default_local_step_timeout_secs(),
            local_max_thinking_chars: default_local_max_thinking_chars(),
            sandbox_bash: default_sandbox_bash(),
            auto_worktree: default_auto_worktree(),
            auto_commit: default_auto_commit(),
            ox_record: default_ox_record(),
            swarm_max_rounds: default_swarm_max_rounds(),
            swarm_max_orders: default_swarm_max_orders(),
            swarm_parallel: default_swarm_parallel(),
            ollama_num_parallel: default_ollama_num_parallel(),
            swarm_worker_max_thinking_chars: default_swarm_worker_max_thinking_chars(),
            swarm_plan_think: default_swarm_worker_think(),
            swarm_worker_think: default_swarm_worker_think(),
            swarm_worker_max_steps: default_swarm_worker_max_steps(),
            swarm_worker_timeout_secs: default_swarm_worker_timeout_secs(),
            swarm_scout: false,
            swarm_direct_evidence: default_swarm_direct_evidence(),
            swarm_direct_edits: default_swarm_direct_edits(),
            agents: AgentsConfig::all_local("inkling-2-mini-64k:latest"),
            setup_completed: false,
            ui: UiConfig::default(),
        }
    }
}

impl DevcodeConfig {
    /// Effective coding-agent model (agents take precedence once setup ran).
    #[must_use]
    pub fn coding_model(&self) -> &str {
        self.agents
            .coding
            .model
            .as_deref()
            .unwrap_or(&self.local_model)
    }
    #[must_use]
    pub fn research_model(&self) -> &str {
        self.agents
            .research
            .model
            .as_deref()
            .unwrap_or(&self.local_model)
    }
    #[must_use]
    pub fn coding_think(&self) -> ThinkLevel {
        self.agents.coding.think.unwrap_or(self.builder_think)
    }
    #[must_use]
    pub fn research_think(&self) -> ThinkLevel {
        self.agents.research.think.unwrap_or(self.scout_think)
    }
    /// Orchestrator backend: a ProviderId string, `"local"`, or `"auto"`.
    #[must_use]
    pub fn orchestrator_backend(&self) -> &str {
        self.agents.orchestrator.backend.as_str()
    }
    /// Syncs the legacy flat fields from the agent assignments so code paths
    /// that still read `local_model` / `*_think` / `cloud_backend` stay correct.
    pub fn sync_legacy_from_agents(&mut self) {
        self.local_model = self.coding_model().to_string();
        self.builder_think = self.coding_think();
        self.scout_think = self.research_think();
        if !self
            .agents
            .orchestrator
            .backend
            .eq_ignore_ascii_case("local")
        {
            self.cloud_backend = self.orchestrator_backend().to_string();
            self.cloud_model = self.agents.orchestrator.model.clone();
        }
    }

    /// Writes the config to the global `config.toml` with `0600` permissions.
    pub fn save_global(&self) -> Result<PathBuf> {
        let path = Self::config_dir().join("config.toml");
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let raw = toml::to_string_pretty(self)?;
        std::fs::write(&path, raw)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(path)
    }

    /// True when no global or repo config file exists (first launch ever).
    #[must_use]
    pub fn is_first_run(repo_root: Option<&Path>) -> bool {
        if let Some(root) = repo_root {
            if root.join(".devcode").join("config.toml").exists() {
                return false;
            }
        }
        !Self::config_dir().join("config.toml").exists()
    }
    #[must_use]
    pub fn config_dir() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("devcode")
    }

    #[must_use]
    pub fn data_dir() -> PathBuf {
        dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("devcode")
    }

    /// Loads the global config with the repo's `.devcode/config.toml` laid over it, so a
    /// repo file only overrides the keys it sets.
    pub fn load(repo_root: Option<&Path>) -> Result<Self> {
        let global = read_config_table(&Self::config_dir().join("config.toml"))?;
        let repo = match repo_root {
            Some(root) => read_config_table(&root.join(".devcode").join("config.toml"))?,
            None => None,
        };
        Self::from_layers(global, repo)
    }

    fn from_layers(global: Option<toml::Table>, repo: Option<toml::Table>) -> Result<Self> {
        let merged = match (global, repo) {
            (Some(mut global), Some(mut repo)) => {
                promote_legacy_keys(&global, &mut repo);
                merge_tables(&mut global, repo);
                global
            }
            (Some(table), None) | (None, Some(table)) => table,
            (None, None) => return Ok(Self::default()),
        };
        Ok(merged.try_into()?)
    }
}

fn read_config_table(path: &Path) -> Result<Option<toml::Table>> {
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path)?;
    Ok(Some(raw.parse::<toml::Table>().with_context(|| {
        format!("invalid config file {}", path.display())
    })?))
}

fn merge_tables(base: &mut toml::Table, over: toml::Table) {
    for (key, value) in over {
        match (base.get_mut(&key), value) {
            (Some(toml::Value::Table(base)), toml::Value::Table(over)) => merge_tables(base, over),
            (_, value) => {
                base.insert(key, value);
            }
        }
    }
}

/// Flat keys from before `[agents]` existed and the role settings that now take precedence
/// over them once setup has run.
const LEGACY_AGENT_KEYS: &[(&str, &[(&str, &str)])] = &[
    ("local_model", &[("coding", "model"), ("research", "model")]),
    ("builder_think", &[("coding", "think")]),
    ("scout_think", &[("research", "think")]),
    ("cloud_backend", &[("orchestrator", "backend")]),
    ("cloud_model", &[("orchestrator", "model")]),
];

/// A repo file that sets only a legacy key (`local_model = "x"`) would lose to the global
/// file's `[agents]`; copy such keys onto the roles the repo file leaves unset.
fn promote_legacy_keys(global: &toml::Table, repo: &mut toml::Table) {
    if !global.contains_key("agents") {
        return;
    }
    for (legacy, targets) in LEGACY_AGENT_KEYS {
        let Some(value) = repo.get(*legacy).cloned() else {
            continue;
        };
        for (role, field) in *targets {
            let agents = repo
                .entry("agents")
                .or_insert_with(|| toml::Value::Table(toml::Table::new()));
            let Some(role) = agents.as_table_mut().map(|agents| {
                agents
                    .entry(*role)
                    .or_insert_with(|| toml::Value::Table(toml::Table::new()))
            }) else {
                continue;
            };
            if let Some(role) = role.as_table_mut() {
                role.entry(*field).or_insert_with(|| value.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ollama_host_forms_become_base_urls() {
        for (raw, want) in [
            ("127.0.0.1:11500", "http://127.0.0.1:11500"),
            ("0.0.0.0:11434", "http://127.0.0.1:11434"),
            ("0.0.0.0", "http://127.0.0.1:11434"),
            ("gpu-box", "http://gpu-box:11434"),
            (":11500", "http://127.0.0.1:11500"),
            ("http://127.0.0.1:11500/", "http://127.0.0.1:11500"),
            ("http://0.0.0.0:11434", "http://127.0.0.1:11434"),
            ("https://ollama.example.com", "https://ollama.example.com"),
            ("https://example.com/ollama/", "https://example.com/ollama"),
            ("[::1]", "http://[::1]:11434"),
            ("[::1]:11500", "http://[::1]:11500"),
            (" \"localhost:11434\" ", "http://localhost:11434"),
        ] {
            assert_eq!(ollama_url_from_host(raw).as_deref(), Some(want), "{raw}");
        }
        assert_eq!(ollama_url_from_host("  "), None);
    }

    fn table(raw: &str) -> Option<toml::Table> {
        Some(raw.parse().unwrap())
    }

    const GLOBAL: &str = r#"
ollama_base_url = "http://10.0.0.5:11434"
local_model = "mid:12b"
setup_completed = true

[agents.orchestrator]
backend = "local"
model = "big-plan:30b"

[agents.coding]
backend = "local"
model = "mid:12b"
think = "high"

[agents.research]
backend = "local"
model = "mid:12b"
"#;

    #[test]
    fn repo_config_overrides_only_the_keys_it_sets() {
        let cfg = DevcodeConfig::from_layers(table(GLOBAL), table("swarm_parallel = 1")).unwrap();
        assert_eq!(cfg.swarm_parallel, 1);
        assert_eq!(cfg.ollama_base_url, "http://10.0.0.5:11434");
        assert!(cfg.setup_completed);
        assert_eq!(
            cfg.agents.orchestrator.model.as_deref(),
            Some("big-plan:30b")
        );
        assert_eq!(cfg.coding_model(), "mid:12b");

        let cfg = DevcodeConfig::from_layers(
            table(GLOBAL),
            table("[agents.coding]\nmodel = \"repo:7b\""),
        )
        .unwrap();
        assert_eq!(cfg.coding_model(), "repo:7b");
        assert_eq!(cfg.coding_think(), ThinkLevel::High);
        assert_eq!(cfg.research_model(), "mid:12b");
    }

    #[test]
    fn repo_legacy_keys_still_win_over_global_agents() {
        let mut cfg =
            DevcodeConfig::from_layers(table(GLOBAL), table("local_model = \"repo:7b\"")).unwrap();
        cfg.sync_legacy_from_agents();
        assert_eq!(cfg.local_model, "repo:7b");
        assert_eq!(cfg.research_model(), "repo:7b");
        assert_eq!(
            cfg.agents.orchestrator.model.as_deref(),
            Some("big-plan:30b")
        );

        let cfg = DevcodeConfig::from_layers(
            table(GLOBAL),
            table("local_model = \"repo:7b\"\n[agents.coding]\nmodel = \"explicit:1b\""),
        )
        .unwrap();
        assert_eq!(cfg.coding_model(), "explicit:1b");
        assert_eq!(cfg.research_model(), "repo:7b");
    }

    #[test]
    fn single_layer_and_no_layer_load_as_before() {
        let cfg = DevcodeConfig::from_layers(None, table("local_model = \"solo:1b\"")).unwrap();
        assert_eq!(cfg.coding_model(), "solo:1b");
        assert!(!cfg.setup_completed);
        let cfg = DevcodeConfig::from_layers(None, None).unwrap();
        assert_eq!(cfg.swarm_worker_timeout_secs, 900);
        assert!(cfg.swarm_direct_evidence);
        let cfg = DevcodeConfig::from_layers(None, table("swarm_direct_evidence = false")).unwrap();
        assert!(!cfg.swarm_direct_evidence);
    }

    #[test]
    fn swarm_direct_edits_is_on_unless_a_layer_turns_it_off() {
        let cfg = DevcodeConfig::from_layers(None, None).unwrap();
        assert!(cfg.swarm_direct_edits);
        assert!(DevcodeConfig::default().swarm_direct_edits);
        let cfg = DevcodeConfig::from_layers(None, table("swarm_direct_edits = false")).unwrap();
        assert!(!cfg.swarm_direct_edits);
    }
}
