use std::path::{Path, PathBuf};

use anyhow::Result;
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
    /// Swarm mode: run the Scout before planning. Off by default: the orchestrator gets the
    /// matched files inlined instead, which costs no model time. The Scout still runs when
    /// nothing matches.
    #[serde(default)]
    pub swarm_scout: bool,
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

fn default_ollama_url() -> String {
    std::env::var("OLLAMA_HOST").unwrap_or_else(|_| "http://127.0.0.1:11434".to_string())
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

fn default_swarm_parallel() -> usize {
    3
}

fn default_swarm_worker_think() -> ThinkLevel {
    ThinkLevel::Low
}

fn default_swarm_worker_max_steps() -> usize {
    24
}

fn default_swarm_worker_timeout_secs() -> u64 {
    300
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
            swarm_plan_think: default_swarm_worker_think(),
            swarm_worker_think: default_swarm_worker_think(),
            swarm_worker_max_steps: default_swarm_worker_max_steps(),
            swarm_worker_timeout_secs: default_swarm_worker_timeout_secs(),
            swarm_scout: false,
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

    pub fn load(repo_root: Option<&Path>) -> Result<Self> {
        if let Some(root) = repo_root {
            let repo_cfg = root.join(".devcode").join("config.toml");
            if repo_cfg.exists() {
                let raw = std::fs::read_to_string(&repo_cfg)?;
                return Ok(toml::from_str(&raw)?);
            }
        }
        let global_cfg = Self::config_dir().join("config.toml");
        if global_cfg.exists() {
            let raw = std::fs::read_to_string(&global_cfg)?;
            return Ok(toml::from_str(&raw)?);
        }
        Ok(Self::default())
    }
}
