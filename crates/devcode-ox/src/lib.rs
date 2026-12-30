pub mod plan;
pub mod prime;
pub mod repo_cache;

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use devcode_core::scrub_secrets;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot};

use crate::prime::{format_code_insights_digest, parse_ox_prime_xml, OxPrimeData};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SageOxRepoConfig {
    #[serde(default)]
    pub repo_id: String,
    #[serde(default)]
    pub team_id: String,
    #[serde(default)]
    pub team_name: String,
    #[serde(default)]
    pub endpoint: String,
}

#[derive(Debug, Clone)]
pub struct OxActiveState {
    pub ox_bin: PathBuf,
    pub repo_root: PathBuf,
    pub config: SageOxRepoConfig,
    pub prime: Option<OxPrimeData>,
    pub recording_enabled: bool,
    /// Why `ox agent prime` did not yield a usable agent identity (timeout, logged out,
    /// offline). `None` when prime succeeded or was not requested.
    pub prime_error: Option<String>,
}

/// Runtime-enforced SageOx state machine.
/// Every planning, search, session, and redaction workflow branches on `OxMode`.
#[derive(Debug, Clone)]
pub enum OxMode {
    /// `.sageox/` is initialized in this repository and `ox` binary is available.
    Active(Box<OxActiveState>),
    /// `ox` binary exists on the machine, but `ox init` has not been run on this repo.
    AvailableUninitialized { ox_bin: PathBuf, repo_root: PathBuf },
    /// Neither `.sageox/` nor `ox` is active; 100% standalone local fallback.
    Standalone { repo_root: PathBuf },
}

#[derive(Debug, Clone)]
pub struct OxRuntime {
    pub mode: OxMode,
    health: Arc<OxHealth>,
}

/// Budget for `ox` calls that only touch local state (CodeDB, redaction, session log).
const OX_LOCAL_TIMEOUT: Duration = Duration::from_secs(8);
/// Budget for `ox` calls that may talk to the network (prime, plan save, session stop).
const OX_NETWORK_TIMEOUT: Duration = Duration::from_secs(30);
const OX_DAEMON_TIMEOUT: Duration = Duration::from_secs(15);
/// Consecutive timeouts after which non-essential `ox` calls are skipped.
const OX_BREAKER_THRESHOLD: u32 = 3;
/// How long the breaker stays open before one call is allowed to probe `ox` again.
const OX_BREAKER_COOLDOWN: Duration = Duration::from_secs(60);
const OX_FLUSH_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_OX_REDACT_BYTES: usize = 1024 * 1024;

/// Returned (inside `anyhow::Error`) when an `ox` subprocess exceeded its time budget and
/// was killed. Detect with [`is_ox_timeout`].
#[derive(Debug, Clone)]
pub struct OxTimeoutError {
    pub command: String,
    pub budget: Duration,
}

impl std::fmt::Display for OxTimeoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "`ox {}` timed out after {}s",
            self.command,
            self.budget.as_secs_f32()
        )
    }
}

impl std::error::Error for OxTimeoutError {}

#[must_use]
pub fn is_ox_timeout(err: &anyhow::Error) -> bool {
    err.downcast_ref::<OxTimeoutError>().is_some()
}

type OxJob = Pin<Box<dyn Future<Output = ()> + Send>>;

/// Shared (across `OxRuntime` clones) liveness state: a timeout circuit breaker and the
/// ordered background queue used by the `*_detached` calls.
#[derive(Default)]
struct OxHealth {
    consecutive_timeouts: AtomicU32,
    last_timeout_ms: AtomicU64,
    queue: OnceLock<mpsc::UnboundedSender<OxJob>>,
}

impl std::fmt::Debug for OxHealth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OxHealth")
            .field(
                "consecutive_timeouts",
                &self.consecutive_timeouts.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

fn monotonic_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    u64::try_from(START.get_or_init(Instant::now).elapsed().as_millis()).unwrap_or(u64::MAX)
}

impl OxHealth {
    fn record<T>(&self, result: &Result<T>) {
        match result {
            Err(err) if is_ox_timeout(err) => {
                self.last_timeout_ms
                    .store(monotonic_ms(), Ordering::Relaxed);
                self.consecutive_timeouts.fetch_add(1, Ordering::Relaxed);
            }
            _ => self.consecutive_timeouts.store(0, Ordering::Relaxed),
        }
    }

    fn is_open(&self) -> bool {
        if self.consecutive_timeouts.load(Ordering::Relaxed) < OX_BREAKER_THRESHOLD {
            return false;
        }
        let since = monotonic_ms().saturating_sub(self.last_timeout_ms.load(Ordering::Relaxed));
        since < u64::try_from(OX_BREAKER_COOLDOWN.as_millis()).unwrap_or(u64::MAX)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeQueryKind {
    Search,
    Defs,
    Callers,
    Callees,
    Refs,
    Insights,
}

#[derive(Debug, Clone)]
pub enum OxCodeOutcome {
    Hits(String),
    FallbackNeeded { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OxWhisperEntry {
    pub id: String,
    pub topic: String,
    pub source: String,
    pub message: String,
    pub is_coworker: bool,
}

impl OxRuntime {
    /// Walks up from `cwd` to locate `.sageox/` and resolves the `ox` binary across
    /// standard installation paths (`PATH`, `~/go/bin/ox`, `/opt/homebrew/bin/ox`, `~/.local/bin/ox`).
    pub async fn detect(cwd: &Path, run_prime: bool) -> Self {
        let repo_root = find_repo_root(cwd).unwrap_or_else(|| cwd.to_path_buf());
        let ox_bin = locate_ox_binary();
        let sageox_dir = repo_root.join(".sageox");

        match (sageox_dir.is_dir(), ox_bin) {
            (true, Some(bin)) => {
                let cfg_path = sageox_dir.join("config.json");
                let config = std::fs::read_to_string(&cfg_path)
                    .ok()
                    .and_then(|s| serde_json::from_str::<SageOxRepoConfig>(&s).ok())
                    .unwrap_or(SageOxRepoConfig {
                        repo_id: String::new(),
                        team_id: String::new(),
                        team_name: String::new(),
                        endpoint: "https://sageox.ai".to_string(),
                    });

                let health = Arc::new(OxHealth::default());
                let (prime, prime_error) = if run_prime {
                    let result = run_ox_prime(&bin, &repo_root).await;
                    health.record(&result);
                    split_prime_result(result)
                } else {
                    (None, None)
                };

                Self {
                    mode: OxMode::Active(Box::new(OxActiveState {
                        ox_bin: bin,
                        repo_root,
                        config,
                        prime,
                        recording_enabled: true,
                        prime_error,
                    })),
                    health,
                }
            }
            (false, Some(bin)) => Self {
                mode: OxMode::AvailableUninitialized {
                    ox_bin: bin,
                    repo_root,
                },
                health: Arc::default(),
            },
            _ => Self {
                mode: OxMode::Standalone { repo_root },
                health: Arc::default(),
            },
        }
    }

    /// Re-runs `ox agent prime` (e.g. after a failed or timed-out prime at launch). A prime
    /// that already yielded an agent identity is kept when the retry fails.
    pub async fn reprime(&mut self) -> Result<()> {
        let OxMode::Active(state) = &self.mode else {
            anyhow::bail!("SageOx is not active in this repository");
        };
        let result = run_ox_prime(&state.ox_bin, &state.repo_root).await;
        self.health.record(&result);
        let (prime, prime_error) = split_prime_result(result);
        let OxMode::Active(state) = &mut self.mode else {
            return Ok(());
        };
        let had_identity = state.prime.as_ref().is_some_and(|p| p.agent_id.is_some());
        match prime_error {
            None => {
                state.prime = prime;
                state.prime_error = None;
                Ok(())
            }
            Some(reason) => {
                if !had_identity {
                    if prime.is_some() {
                        state.prime = prime;
                    }
                    state.prime_error = Some(reason.clone());
                }
                anyhow::bail!("ox agent prime failed: {reason}")
            }
        }
    }

    /// Reason the last `ox agent prime` produced no agent identity, if any.
    #[must_use]
    pub fn prime_error(&self) -> Option<&str> {
        self.active_state().and_then(|s| s.prime_error.as_deref())
    }

    /// True while repeated `ox` timeouts have tripped the circuit breaker and non-essential
    /// calls (session log, heartbeat, murmur, consult, redact, CodeDB) are being skipped.
    #[must_use]
    pub fn is_degraded(&self) -> bool {
        self.health.is_open()
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        matches!(self.mode, OxMode::Active(_))
    }

    #[must_use]
    pub fn repo_root(&self) -> &Path {
        match &self.mode {
            OxMode::Active(state) => &state.repo_root,
            OxMode::AvailableUninitialized { repo_root, .. } | OxMode::Standalone { repo_root } => {
                repo_root
            }
        }
    }

    #[must_use]
    pub fn active_state(&self) -> Option<&OxActiveState> {
        match &self.mode {
            OxMode::Active(state) => Some(state),
            _ => None,
        }
    }

    #[must_use]
    pub fn agent_id(&self) -> Option<&str> {
        self.active_state()
            .and_then(|s| s.prime.as_ref())
            .and_then(|p| p.agent_id.as_deref())
    }

    pub fn set_recording_enabled(&mut self, enabled: bool) {
        if let OxMode::Active(state) = &mut self.mode {
            state.recording_enabled = enabled;
        }
    }

    #[must_use]
    pub fn is_recording(&self) -> bool {
        self.active_state()
            .is_some_and(|s| s.recording_enabled && self.agent_id().is_some())
    }

    /// Ensures `ox daemon` is running and an active SageOx session recording is started
    /// so `devcode` sessions record and sync to the team ledger by default.
    pub async fn ensure_recording_started(&self) {
        if !self.is_recording() {
            return;
        }
        let Some(state) = self.active_state() else {
            return;
        };
        let Some(agent_id) = self.agent_id() else {
            return;
        };

        // Start daemon if not already running (idempotent no-op when running).
        let daemon_args = vec!["daemon".to_string(), "start".to_string()];
        let _ = self
            .exec_ox(&state.ox_bin, &state.repo_root, &daemon_args)
            .await;

        // Explicitly start session recording in case the repo uses manual recording mode
        // (harmless no-op if `ox agent prime` already started it).
        let start_args = vec![
            "agent".to_string(),
            agent_id.to_string(),
            "session".to_string(),
            "start".to_string(),
        ];
        let _ = self
            .exec_ox(&state.ox_bin, &state.repo_root, &start_args)
            .await;
    }

    #[must_use]
    pub fn session_url(&self) -> Option<&str> {
        self.active_state()
            .and_then(|s| s.prime.as_ref())
            .and_then(|p| p.session_url.as_deref())
    }

    /// Generates the SageOx PR credit header (`ox pr header`) when `OxMode::Active`.
    pub async fn pr_header(&self) -> Option<String> {
        let state = self.active_state()?;
        if self.health.is_open() {
            return None;
        }
        let args = vec!["pr".to_string(), "header".to_string()];
        let out = self
            .exec_ox(&state.ox_bin, &state.repo_root, &args)
            .await
            .ok()?;
        let trimmed = out.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    }

    #[must_use]
    pub fn worker_digest(&self) -> Option<String> {
        self.active_state()
            .and_then(|s| s.prime.as_ref())
            .map(|p| p.worker_digest.clone())
    }

    #[must_use]
    pub fn full_architect_context(&self) -> Option<String> {
        self.active_state()
            .and_then(|s| s.prime.as_ref())
            .map(|p| p.architect_context.clone())
    }

    #[must_use]
    pub fn status_line(&self) -> String {
        match &self.mode {
            OxMode::Active(state) => {
                let agent = match (
                    state.prime.as_ref().and_then(|p| p.agent_id.as_deref()),
                    state.prime_error.as_deref(),
                ) {
                    (Some(id), _) => id.to_string(),
                    (None, Some(reason)) => format!("prime failed: {reason}"),
                    (None, None) => "unprimed".to_string(),
                };
                let team = if state.config.team_name.is_empty() {
                    "SageOx Team"
                } else {
                    &state.config.team_name
                };
                let rec = if self.is_recording() {
                    "recording"
                } else {
                    "recording off"
                };
                format!("OxMode::Active ({team} · agent={agent} · {rec} · ox plan enabled)")
            }
            OxMode::AvailableUninitialized { .. } => {
                "OxMode::Uninitialized (ox binary found, no .sageox/ — using local Markdown plans; run `/ox init` to enable SageOx)".to_string()
            }
            OxMode::Standalone { .. } => {
                "OxMode::Standalone (local Markdown plans & ripgrep fallback)".to_string()
            }
        }
    }

    /// CodeDB-first search when `OxMode::Active`, signaling clean fallback when indexing/empty.
    pub async fn code_query(&self, kind: CodeQueryKind, query: &str) -> OxCodeOutcome {
        let Some(state) = self.active_state() else {
            return OxCodeOutcome::FallbackNeeded {
                reason: "OxMode is not active".to_string(),
            };
        };

        if self.health.is_open() {
            return OxCodeOutcome::FallbackNeeded {
                reason: "ox is not responding (repeated timeouts)".to_string(),
            };
        }

        let args = code_query_args(kind, query);

        let Ok(out) = self.exec_ox(&state.ox_bin, &state.repo_root, &args).await else {
            return OxCodeOutcome::FallbackNeeded {
                reason: "ox code invocation failed".to_string(),
            };
        };

        parse_ox_code_output(kind, &out)
    }

    /// Queries `ox code insights --json` locally (~5ms) and returns a compact hotspot/commit summary.
    pub async fn fetch_insights_digest(&self) -> Option<String> {
        let state = self.active_state()?;
        if self.health.is_open() {
            return None;
        }
        let args = vec![
            "code".to_string(),
            "insights".to_string(),
            "--json".to_string(),
        ];
        let raw = self
            .exec_ox(&state.ox_bin, &state.repo_root, &args)
            .await
            .ok()?;
        format_code_insights_digest(&raw)
    }

    /// Consult-first pre-turn lookup for prior team discussions, recent sessions, or ADRs.
    pub async fn consult_team_memory(&self, query: &str) -> Option<String> {
        let state = self.active_state()?;
        if self.health.is_open() {
            return None;
        }
        let args = vec![
            "query".to_string(),
            "--local".to_string(),
            "--limit".to_string(),
            "5".to_string(),
            "--json".to_string(),
            "--".to_string(),
            query.to_string(),
        ];
        let out = self
            .exec_ox(&state.ox_bin, &state.repo_root, &args)
            .await
            .ok()?;
        format_consult_hits(&out)
    }

    /// Publishes a short WIP coordination murmur (≤500 bytes) to teammates on the ledger.
    pub async fn publish_murmur(&self, topic: &str, message: &str, files: &[String]) -> Result<()> {
        let Some(state) = self.active_state() else {
            return Ok(());
        };
        if self.health.is_open() {
            return Ok(());
        }
        let args = murmur_args(topic, message, files, self.agent_id());
        let _ = self.exec_ox(&state.ox_bin, &state.repo_root, &args).await?;
        Ok(())
    }

    /// Like [`Self::publish_murmur`] but returns immediately: the murmur is sent from an
    /// ordered background queue so the turn never waits on `ox`.
    pub fn publish_murmur_detached(&self, topic: &str, message: &str, files: &[String]) {
        if !self.is_active() || self.health.is_open() {
            return;
        }
        let rt = self.clone();
        let (topic, message, files) = (topic.to_string(), message.to_string(), files.to_vec());
        self.enqueue(Box::pin(async move {
            let _ = rt.publish_murmur(&topic, &message, &files).await;
        }));
    }

    /// Sends a heartbeat during multi-step work and returns parsed, human-readable entries.
    pub async fn heartbeat_entries(&self) -> Vec<OxWhisperEntry> {
        let Some(state) = self.active_state() else {
            return Vec::new();
        };
        let Some(agent_id) = self.agent_id() else {
            return Vec::new();
        };
        if self.health.is_open() {
            return Vec::new();
        }
        let args = vec![
            "agent".to_string(),
            agent_id.to_string(),
            "heartbeat".to_string(),
        ];
        let Ok(out) = self.exec_ox(&state.ox_bin, &state.repo_root, &args).await else {
            return Vec::new();
        };
        parse_heartbeat_whispers(out.trim())
    }

    /// Sends a heartbeat during multi-step work and returns any pending coworker whispers.
    pub async fn heartbeat(&self) -> Option<String> {
        let entries = self.heartbeat_entries().await;
        if entries.is_empty() {
            None
        } else {
            Some(
                entries
                    .into_iter()
                    .map(|e| e.message)
                    .collect::<Vec<_>>()
                    .join(" · "),
            )
        }
    }

    /// Appends a single conversation entry (`user`, `assistant`, `system`, `tool`) to the
    /// active SageOx session via `ox agent <id> session log` so `devcode` sessions populate
    /// the team ledger instead of remaining 0-entry ghost stubs.
    pub async fn log_session_entry(&self, role: &str, content: &str) {
        if !self.is_recording() {
            return;
        }
        let Some(state) = self.active_state() else {
            return;
        };
        let Some(agent_id) = self.agent_id() else {
            return;
        };
        if self.health.is_open() {
            return;
        }
        let Some(args) = format_session_log_args(agent_id, role, content) else {
            return;
        };
        let _ = self.exec_ox(&state.ox_bin, &state.repo_root, &args).await;
    }

    /// Like [`Self::log_session_entry`] but returns immediately. Entries are written in
    /// call order from a background queue that [`Self::stop_session`] drains first.
    pub fn log_session_entry_detached(&self, role: &str, content: &str) {
        if !self.is_recording() || self.health.is_open() {
            return;
        }
        let rt = self.clone();
        let (role, content) = (role.to_string(), content.to_string());
        self.enqueue(Box::pin(async move {
            rt.log_session_entry(&role, &content).await;
        }));
    }

    /// Waits (at most `max_wait`) for everything queued by the `*_detached` calls to finish.
    pub async fn flush_background(&self, max_wait: Duration) {
        let Some(tx) = self.health.queue.get() else {
            return;
        };
        let (done_tx, done_rx) = oneshot::channel::<()>();
        let job: OxJob = Box::pin(async move {
            let _ = done_tx.send(());
        });
        if tx.send(job).is_ok() {
            let _ = tokio::time::timeout(max_wait, done_rx).await;
        }
    }

    fn enqueue(&self, job: OxJob) {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let tx = self.health.queue.get_or_init(|| {
            let (tx, mut rx) = mpsc::unbounded_channel::<OxJob>();
            handle.spawn(async move {
                while let Some(job) = rx.recv().await {
                    job.await;
                }
            });
            tx
        });
        let _ = tx.send(job);
    }

    /// Finalizes and saves the active SageOx recording session (`ox agent <id> session stop`)
    /// so the daemon syncs it to the team ledger.
    pub async fn stop_session(&self) -> Result<()> {
        self.flush_background(OX_FLUSH_TIMEOUT).await;
        if !self.is_recording() {
            return Ok(());
        }
        let Some(state) = self.active_state() else {
            return Ok(());
        };
        let Some(agent_id) = self.agent_id() else {
            return Ok(());
        };
        let args = vec![
            "agent".to_string(),
            agent_id.to_string(),
            "session".to_string(),
            "stop".to_string(),
        ];
        // Still attempted when `ox` has been timing out, but exit must not wait long for it.
        let budget = if self.health.is_open() {
            OX_LOCAL_TIMEOUT
        } else {
            ox_call_budget(&args)
        };
        let result = run_ox(&state.ox_bin, &state.repo_root, &args, None, budget).await;
        self.health.record(&result);
        let out = result?;
        if !out.success && out.stdout.trim().is_empty() {
            anyhow::bail!("ox session stop failed: {}", out.failure_reason());
        }
        Ok(())
    }

    /// Pre-flight redaction firewall executed before any prompt/context leaves the machine
    /// for a cloud subscription model.
    pub async fn redact_before_cloud(&self, text: &str) -> String {
        let (scrubbed, _) = scrub_secrets(text);
        let Some(state) = self.active_state() else {
            return scrubbed;
        };

        if scrubbed.trim().is_empty()
            || scrubbed.len() > MAX_OX_REDACT_BYTES
            || self.health.is_open()
        {
            return scrubbed;
        }

        // Also run the team's `ox` redaction rules; the payload goes over stdin so it is
        // neither size-capped by argv nor parsed as a flag.
        let args = vec![
            "agent".to_string(),
            "redact".to_string(),
            "test".to_string(),
            "-".to_string(),
            "--json".to_string(),
        ];
        let result = run_ox(
            &state.ox_bin,
            &state.repo_root,
            &args,
            Some(&scrubbed),
            ox_call_budget(&args),
        )
        .await;
        self.health.record(&result);
        match result {
            Ok(out) if out.success => parse_redact_output(&out.stdout).unwrap_or(scrubbed),
            _ => scrubbed,
        }
    }

    /// Runs `ox` with the per-command time budget and feeds the timeout circuit breaker.
    pub(crate) async fn exec_ox(&self, bin: &Path, cwd: &Path, args: &[String]) -> Result<String> {
        let result = exec_ox_cmd(bin, cwd, args).await;
        self.health.record(&result);
        result
    }

    /// Like [`Self::exec_ox`] but keeps the exit status and stderr.
    pub(crate) async fn exec_ox_full(
        &self,
        bin: &Path,
        cwd: &Path,
        args: &[String],
    ) -> Result<OxOutput> {
        let result = run_ox(bin, cwd, args, None, ox_call_budget(args)).await;
        self.health.record(&result);
        result
    }
}

#[derive(Debug, Clone)]
pub(crate) struct OxOutput {
    pub(crate) stdout: String,
    pub(crate) stderr: String,
    pub(crate) success: bool,
}

impl OxOutput {
    /// Short single-line reason for a failed call (stderr first, then stdout).
    pub(crate) fn failure_reason(&self) -> String {
        let source = if self.stderr.trim().is_empty() {
            &self.stdout
        } else {
            &self.stderr
        };
        let line = source
            .lines()
            .map(str::trim)
            .rfind(|l| !l.is_empty())
            .unwrap_or("no output");
        line.chars().take(240).collect()
    }
}

/// Time budget for one `ox` invocation, chosen from its subcommand.
fn ox_call_budget(args: &[String]) -> Duration {
    let arg = |i: usize| args.get(i).map_or("", String::as_str);
    match (arg(0), arg(1)) {
        ("agent", "prime") => OX_NETWORK_TIMEOUT,
        ("agent", _) if arg(2) == "session" && arg(3) == "stop" => OX_NETWORK_TIMEOUT,
        ("agent", _) if arg(2) == "session" && arg(3) == "start" => OX_DAEMON_TIMEOUT,
        ("daemon", _) => OX_DAEMON_TIMEOUT,
        ("plan", "enrich" | "lint") => OX_LOCAL_TIMEOUT,
        ("plan", _) => OX_NETWORK_TIMEOUT,
        _ => OX_LOCAL_TIMEOUT,
    }
}

/// Spawns `ox`, optionally feeding `stdin`, and kills it when `budget` elapses
/// (the child is `kill_on_drop`, so dropping the timed-out future reaps it).
pub(crate) async fn run_ox(
    bin: &Path,
    cwd: &Path,
    args: &[String],
    stdin: Option<&str>,
    budget: Duration,
) -> Result<OxOutput> {
    let mut child = Command::new(bin)
        .args(args)
        .current_dir(cwd)
        .kill_on_drop(true)
        .env("CI", "true")
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn {}", bin.display()))?;

    let mut child_stdin = child.stdin.take();
    let feed = async move {
        if let (Some(mut pipe), Some(text)) = (child_stdin.take(), stdin) {
            let _ = pipe.write_all(text.as_bytes()).await;
            let _ = pipe.shutdown().await;
        }
    };
    let run = async {
        let ((), output) = tokio::join!(feed, child.wait_with_output());
        output
    };

    let output = match tokio::time::timeout(budget, run).await {
        Ok(output) => output.with_context(|| format!("failed to run {}", bin.display()))?,
        Err(_) => {
            return Err(anyhow::Error::new(OxTimeoutError {
                command: args
                    .iter()
                    .take(2)
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join(" "),
                budget,
            }));
        }
    };

    Ok(OxOutput {
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        success: output.status.success(),
    })
}

/// Lenient wrapper: a non-zero exit is only an error when `ox` printed nothing on stdout.
pub(crate) async fn exec_ox_cmd(bin: &Path, cwd: &Path, args: &[String]) -> Result<String> {
    let out = run_ox(bin, cwd, args, None, ox_call_budget(args)).await?;
    if !out.success && out.stdout.trim().is_empty() {
        anyhow::bail!(
            "ox {} failed: {}",
            args.iter()
                .take(2)
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(" "),
            out.failure_reason()
        );
    }
    Ok(out.stdout)
}

fn code_query_args(kind: CodeQueryKind, query: &str) -> Vec<String> {
    let verb = match kind {
        CodeQueryKind::Search => "search",
        CodeQueryKind::Defs => "defs",
        CodeQueryKind::Callers => "callers",
        CodeQueryKind::Callees => "callees",
        CodeQueryKind::Refs => "refs",
        CodeQueryKind::Insights => "insights",
    };
    let mut args = vec!["code".to_string(), verb.to_string(), "--json".to_string()];
    if kind != CodeQueryKind::Insights {
        // `--` so a query such as `-> Result` is not parsed as a flag.
        args.push("--".to_string());
        args.push(query.to_string());
    }
    args
}

fn murmur_args(
    topic: &str,
    message: &str,
    files: &[String],
    agent_id: Option<&str>,
) -> Vec<String> {
    let capped: String = message.chars().take(480).collect();
    let mut args = vec!["murmur".to_string(), format!("--topic={topic}")];
    if let Some(id) = agent_id {
        args.push("--agent-id".to_string());
        args.push(id.to_string());
    }
    if !files.is_empty() {
        args.push("--files".to_string());
        args.push(files.join(","));
    }
    args.push("--".to_string());
    args.push(capped);
    args
}

/// Extracts the redacted text from `ox agent redact test --json`
/// (`{"input":..,"output":"<text>","matches":[..],"redacted":true}`).
fn parse_redact_output(raw: &str) -> Option<String> {
    let val: Value = serde_json::from_str(raw.trim()).ok()?;
    if val.get("redacted").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    val.get("output")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

/// Condenses `ox query --local --json` into a few compact lines; `None` when nothing matched
/// (`{}`, `null`, `[]`, or empty result arrays).
fn format_consult_hits(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let start = trimmed.find(['{', '['])?;
    let val: Value = serde_json::from_str(&trimmed[start..]).ok()?;
    let hits: Vec<&Value> = match &val {
        Value::Array(items) => items.iter().collect(),
        Value::Object(map) => ["local_results", "results", "hits"]
            .iter()
            .filter_map(|key| map.get(*key).and_then(Value::as_array))
            .flatten()
            .collect(),
        _ => Vec::new(),
    };

    let mut lines = Vec::new();
    for hit in hits.into_iter().take(5) {
        let field = |keys: &[&str]| {
            keys.iter()
                .filter_map(|k| hit.get(*k).and_then(Value::as_str))
                .map(str::trim)
                .find(|s| !s.is_empty())
        };
        let Some(text) = field(&["text", "snippet", "summary", "content"]) else {
            continue;
        };
        let text: String = text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(360)
            .collect();
        let kind = field(&["doc_type", "type", "source_type"]).unwrap_or("hit");
        let date: String = field(&["created_at", "date"])
            .unwrap_or("")
            .chars()
            .take(10)
            .collect();
        let title = field(&["title"])
            .map(|t| format!("{t}: "))
            .unwrap_or_default();
        if date.is_empty() {
            lines.push(format!("- [{kind}] {title}{text}"));
        } else {
            lines.push(format!("- [{kind} {date}] {title}{text}"));
        }
    }
    (!lines.is_empty()).then(|| lines.join("\n"))
}

#[must_use]
fn prime_args(version: &str) -> Vec<String> {
    vec![
        "agent".to_string(),
        "prime".to_string(),
        "--agent".to_string(),
        "generic".to_string(),
        "--agent-ver".to_string(),
        version.to_string(),
    ]
}

async fn run_ox_prime(bin: &Path, repo_root: &Path) -> Result<OxPrimeData> {
    let args = prime_args(env!("CARGO_PKG_VERSION"));
    let out = run_ox(bin, repo_root, &args, None, ox_call_budget(&args)).await?;
    if !out.success {
        anyhow::bail!("{}", out.failure_reason());
    }
    Ok(parse_ox_prime_xml(&out.stdout))
}

/// Splits a prime attempt into usable data and the reason it carries no agent identity.
fn split_prime_result(result: Result<OxPrimeData>) -> (Option<OxPrimeData>, Option<String>) {
    match result {
        Ok(data) if data.agent_id.is_some() => (Some(data), None),
        Ok(data) => (
            Some(data),
            Some("ox returned no agent id (try `ox login` / `ox doctor`)".to_string()),
        ),
        Err(err) => (None, Some(format!("{err:#}").chars().take(240).collect())),
    }
}

#[must_use]
pub fn find_repo_root(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        if dir.join(".sageox").is_dir() || dir.join(".git").exists() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

#[must_use]
pub fn locate_ox_binary() -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for entry in std::env::split_paths(&path_var) {
            let candidate = entry.join("ox");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    let mut fallbacks = vec![
        PathBuf::from("/opt/homebrew/bin/ox"),
        PathBuf::from("/usr/local/bin/ox"),
    ];
    if let Some(home) = dirs::home_dir() {
        fallbacks.insert(0, home.join("go/bin/ox"));
        fallbacks.insert(1, home.join(".local/bin/ox"));
    }

    fallbacks.into_iter().find(|p| p.is_file())
}

/// Parses `<system-reminder>` / `<entry ...>` XML emitted by `ox agent <id> heartbeat`,
/// decoding HTML entities and filtering out agent-CLI `auto-murmur` prompt nudges.
#[must_use]
pub fn parse_heartbeat_whispers(raw: &str) -> Vec<OxWhisperEntry> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let Ok(entry_re) = regex::Regex::new(r"<entry\b([^>]*)>([\s\S]*?)</entry>") else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for cap in entry_re.captures_iter(trimmed) {
        let attrs = cap.get(1).map_or("", |m| m.as_str());
        let raw_body = cap.get(2).map_or("", |m| m.as_str());

        let id = extract_inline_attr(attrs, "id").unwrap_or_default();
        let topic = extract_inline_attr(attrs, "topic").unwrap_or_default();
        let source = extract_inline_attr(attrs, "source").unwrap_or_default();

        // `devcode` publishes WIP murmurs natively in Rust, so skip CLI prompt nudges.
        if source == "auto-murmur" || topic == "murmur-nudge" {
            continue;
        }

        let decoded = unescape_xml_entities(raw_body)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if decoded.is_empty() {
            continue;
        }

        if source == "recording-reminder" || topic == "recording-status" {
            let clean = extract_quoted_instruction(&decoded).unwrap_or(decoded);
            out.push(OxWhisperEntry {
                id,
                topic,
                source,
                message: clean,
                is_coworker: false,
            });
            continue;
        }

        if source == "version-check" || topic == "upgrade" {
            out.push(OxWhisperEntry {
                id,
                topic,
                source,
                message: decoded,
                is_coworker: false,
            });
            continue;
        }

        let msg = if !topic.is_empty() && topic != "general" {
            format!("[{topic}] {decoded}")
        } else {
            decoded
        };
        out.push(OxWhisperEntry {
            id,
            topic,
            source,
            message: msg,
            is_coworker: true,
        });
    }

    out
}

fn extract_inline_attr(attrs: &str, key: &str) -> Option<String> {
    let pat = format!(r#"\b{key}="([^"]*)""#);
    let re = regex::Regex::new(&pat).ok()?;
    re.captures(attrs)
        .and_then(|c| c.get(1))
        .map(|m| unescape_xml_entities(m.as_str()))
}

fn extract_quoted_instruction(s: &str) -> Option<String> {
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("tell the user") {
        let first_q = s.find('"')?;
        let last_q = s.rfind('"')?;
        if last_q > first_q + 1 {
            return Some(s[(first_q + 1)..last_q].trim().to_string());
        }
    }
    None
}

fn unescape_xml_entities(s: &str) -> String {
    s.replace("&#34;", "\"")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn parse_ox_code_output(kind: CodeQueryKind, raw: &str) -> OxCodeOutcome {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "null" || trimmed == "[]" {
        return OxCodeOutcome::FallbackNeeded {
            reason: "ox code returned 0 results".to_string(),
        };
    }

    // `ox code ... --json` prints a preamble line like `codedb: 3 results in 3ms ...` before `{...}`.
    let json_slice = trimmed
        .find(['{', '['])
        .map(|idx| &trimmed[idx..])
        .unwrap_or(trimmed);

    if let Ok(val) = serde_json::from_str::<Value>(json_slice) {
        if let Some(status) = val.get("status").and_then(Value::as_str) {
            if status == "indexing" || status == "not_indexed" {
                return OxCodeOutcome::FallbackNeeded {
                    reason: format!("CodeDB status={status}"),
                };
            }
        }
        if val.get("total").and_then(Value::as_u64) == Some(0) {
            return OxCodeOutcome::FallbackNeeded {
                reason: "ox code total=0".to_string(),
            };
        }
        if val.as_array().is_some_and(Vec::is_empty) {
            return OxCodeOutcome::FallbackNeeded {
                reason: "ox code array empty".to_string(),
            };
        }

        if kind == CodeQueryKind::Insights {
            if let Some(digest) = format_code_insights_digest(json_slice) {
                return OxCodeOutcome::Hits(digest);
            }
        }

        if let Some(results) = val.get("results").and_then(Value::as_array) {
            if results.is_empty() {
                return OxCodeOutcome::FallbackNeeded {
                    reason: "ox code results[] empty".to_string(),
                };
            }
            let mut formatted = Vec::new();
            for item in results.iter().take(40) {
                let file = item
                    .get("file")
                    .or_else(|| item.get("path"))
                    .and_then(Value::as_str)
                    .unwrap_or("?");
                // Skip vendored `.refs/` reference trees so searches focus on actual project files
                if file.starts_with(".refs/") {
                    continue;
                }
                let line_part = item
                    .get("line")
                    .and_then(Value::as_u64)
                    .map(|l| format!(":{l}"))
                    .unwrap_or_default();
                // defs/callers/callees return `"snippet": ""` with the name in `symbol`.
                let snippet = ["snippet", "symbol", "name", "text"]
                    .iter()
                    .filter_map(|key| item.get(*key).and_then(Value::as_str))
                    .find(|s| !s.trim().is_empty())
                    .unwrap_or("");
                let compact_snip: String = snippet
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(160)
                    .collect();
                formatted.push(format!("{file}{line_part}: {compact_snip}"));
            }
            if formatted.is_empty() {
                return OxCodeOutcome::FallbackNeeded {
                    reason: "ox code matched only ignored paths".to_string(),
                };
            }
            return OxCodeOutcome::Hits(formatted.join("\n"));
        }
    }

    // Anything else on stdout (a notice, an error, an unknown shape) is not a hit list;
    // reporting it as hits would suppress the ripgrep fallback.
    if kind == CodeQueryKind::Insights {
        return OxCodeOutcome::Hits(trimmed.chars().take(6_000).collect());
    }
    OxCodeOutcome::FallbackNeeded {
        reason: "unrecognized ox code output".to_string(),
    }
}

#[must_use]
pub fn format_session_log_args(agent_id: &str, role: &str, content: &str) -> Option<Vec<String>> {
    let trimmed = content.trim();
    if agent_id.trim().is_empty() || trimmed.is_empty() {
        return None;
    }
    let valid_role = match role {
        "user" | "assistant" | "system" | "tool" => role,
        _ => "assistant",
    };
    let capped: String = trimmed.chars().take(4_000).collect();
    Some(vec![
        "agent".to_string(),
        agent_id.trim().to_string(),
        "session".to_string(),
        "log".to_string(),
        "--role".to_string(),
        valid_role.to_string(),
        "--content".to_string(),
        capped,
    ])
}

#[cfg(all(test, unix))]
pub(crate) mod test_support {
    use super::*;

    /// An `OxMode::Active` runtime whose `ox` binary is a shell script with the given body.
    pub(crate) fn fake_active_runtime(name: &str, script_body: &str) -> (OxRuntime, PathBuf) {
        use std::os::unix::fs::PermissionsExt;

        let dir =
            std::env::temp_dir().join(format!("devcode-fake-ox-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("ox");
        std::fs::write(&bin, format!("#!/bin/sh\n{script_body}\n")).unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let runtime = OxRuntime {
            mode: OxMode::Active(Box::new(OxActiveState {
                ox_bin: bin,
                repo_root: dir.clone(),
                config: SageOxRepoConfig {
                    repo_id: String::new(),
                    team_id: String::new(),
                    team_name: String::new(),
                    endpoint: String::new(),
                },
                prime: Some(OxPrimeData {
                    agent_id: Some("OxTest1".to_string()),
                    ..OxPrimeData::default()
                }),
                recording_enabled: true,
                prime_error: None,
            })),
            health: Arc::default(),
        };
        (runtime, dir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(ToString::to_string).collect()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hung_ox_call_is_killed_at_its_budget_with_a_distinct_error() {
        let started = Instant::now();
        let err = run_ox(
            Path::new("/bin/sleep"),
            Path::new("/"),
            &strings(&["30"]),
            None,
            Duration::from_millis(150),
        )
        .await
        .unwrap_err();
        assert!(is_ox_timeout(&err), "{err:#}");
        assert!(is_ox_timeout(&err.context("wrapped by a caller")));
        assert!(started.elapsed() < Duration::from_secs(5));

        let missing = run_ox(
            Path::new("/nonexistent/ox"),
            Path::new("/"),
            &[],
            None,
            Duration::from_secs(1),
        )
        .await
        .unwrap_err();
        assert!(!is_ox_timeout(&missing));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stdin_payload_larger_than_a_pipe_buffer_round_trips() {
        let payload = "fn main() { let secret = 1; }\n".repeat(20_000);
        let out = run_ox(
            Path::new("/bin/cat"),
            Path::new("/"),
            &[],
            Some(&payload),
            Duration::from_secs(20),
        )
        .await
        .unwrap();
        assert!(out.success);
        assert_eq!(out.stdout.len(), payload.len());
    }

    #[test]
    fn breaker_opens_after_consecutive_timeouts_and_closes_on_a_reply() {
        let health = OxHealth::default();
        let timeout = || -> Result<()> {
            Err(anyhow::Error::new(OxTimeoutError {
                command: "agent heartbeat".to_string(),
                budget: OX_LOCAL_TIMEOUT,
            }))
        };
        for _ in 0..OX_BREAKER_THRESHOLD - 1 {
            health.record(&timeout());
        }
        assert!(!health.is_open());
        health.record(&timeout());
        assert!(health.is_open());

        // A non-timeout failure still means `ox` answered.
        health.record(&Err::<(), _>(anyhow::anyhow!("exit status 1")));
        assert!(!health.is_open());

        for _ in 0..OX_BREAKER_THRESHOLD {
            health.record(&timeout());
        }
        assert!(health.is_open());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn open_breaker_skips_non_essential_calls_without_spawning() {
        let (rt, dir) = test_support::fake_active_runtime("breaker", "echo called >> calls.log");
        for _ in 0..OX_BREAKER_THRESHOLD {
            rt.health
                .record(&Err::<(), _>(anyhow::Error::new(OxTimeoutError {
                    command: "agent heartbeat".to_string(),
                    budget: OX_LOCAL_TIMEOUT,
                })));
        }
        assert!(rt.is_degraded());

        rt.log_session_entry("user", "hello").await;
        rt.log_session_entry_detached("user", "hello");
        assert!(rt.heartbeat_entries().await.is_empty());
        assert!(rt.consult_team_memory("did we decide").await.is_none());
        assert!(rt.publish_murmur("wip", "msg", &[]).await.is_ok());
        assert!(matches!(
            rt.code_query(CodeQueryKind::Search, "x").await,
            OxCodeOutcome::FallbackNeeded { .. }
        ));
        assert_eq!(rt.redact_before_cloud("plain text").await, "plain text");
        assert!(!dir.join("calls.log").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn detached_session_logs_keep_order_and_are_flushed_before_stop() {
        let (rt, dir) = test_support::fake_active_runtime(
            "queue",
            r#"case "$3:$4" in
  session:log) sleep 0.05; echo "log $6 $8" >> calls.log ;;
  session:stop) echo "stop" >> calls.log ;;
esac"#,
        );
        for (role, content) in [("user", "one"), ("assistant", "two"), ("user", "three")] {
            rt.log_session_entry_detached(role, content);
        }
        rt.stop_session().await.unwrap();
        let calls = std::fs::read_to_string(dir.join("calls.log")).unwrap();
        assert_eq!(
            calls.lines().collect::<Vec<_>>(),
            vec![
                "log user one",
                "log assistant two",
                "log user three",
                "stop"
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn redaction_uses_ox_output_field_and_feeds_the_payload_on_stdin() {
        let (rt, dir) = test_support::fake_active_runtime(
            "redact",
            r#"[ "$4" = "-" ] || exit 9
cat > stdin.txt
printf '%s' '{"input":"x","output":"token [REDACTED_GITHUB_TOKEN] end","matches":[{"pattern":"p"}],"redacted":true}'"#,
        );
        let payload = format!("--looks-like-a-flag {}", "padding ".repeat(4_000));
        assert!(payload.len() > 8_000);
        let redacted = rt.redact_before_cloud(&payload).await;
        assert_eq!(redacted, "token [REDACTED_GITHUB_TOKEN] end");
        assert_eq!(
            std::fs::read_to_string(dir.join("stdin.txt")).unwrap(),
            payload
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn redact_parser_reads_real_ox_json_shape() {
        let hit = r#"{
  "input": "token ghp_abcdefghijklmnopqrstuvwxyz0123456789 end",
  "output": "token [REDACTED_GITHUB_TOKEN] end",
  "matches": [{"pattern": "github_personal_access_token", "original": "ghp_x", "position": 6}],
  "redacted": true
}"#;
        assert_eq!(
            parse_redact_output(hit).as_deref(),
            Some("token [REDACTED_GITHUB_TOKEN] end")
        );
        let clean = r#"{"input":"hello","output":"hello","matches":[],"redacted":false}"#;
        assert_eq!(parse_redact_output(clean), None);
        assert_eq!(parse_redact_output("Error: not logged in"), None);
    }

    #[test]
    fn ox_code_parser_names_defs_and_callers_and_rejects_unknown_output() {
        let defs = "codedb: 2 results in 501µs (dirty overlays: 0)\n{\"results\":[{\"file\":\"crates/devcode-ox/src/lib.rs\",\"line\":473,\"snippet\":\"\",\"symbol\":\"exec_ox\"},{\"file\":\"crates/devcode-ox/src/plan.rs\",\"line\":70,\"snippet\":\"\",\"symbol\":\"enrich_plan\"}],\"total\":2}";
        match parse_ox_code_output(CodeQueryKind::Callers, defs) {
            OxCodeOutcome::Hits(text) => assert_eq!(
                text,
                "crates/devcode-ox/src/lib.rs:473: exec_ox\ncrates/devcode-ox/src/plan.rs:70: enrich_plan"
            ),
            OxCodeOutcome::FallbackNeeded { reason } => panic!("unexpected fallback: {reason}"),
        }

        for noise in [
            "Error: search: bleve search: syntax error",
            "{\"message\":\"index is rebuilding\"}",
        ] {
            assert!(matches!(
                parse_ox_code_output(CodeQueryKind::Search, noise),
                OxCodeOutcome::FallbackNeeded { .. }
            ));
        }
    }

    #[test]
    fn free_text_is_passed_after_a_double_dash() {
        assert_eq!(
            code_query_args(CodeQueryKind::Search, "-> Result<"),
            strings(&["code", "search", "--json", "--", "-> Result<"])
        );
        assert_eq!(
            code_query_args(CodeQueryKind::Insights, "ignored"),
            strings(&["code", "insights", "--json"])
        );
        assert_eq!(
            murmur_args(
                "wip",
                "--no-prime handling",
                &["a.rs".to_string()],
                Some("Ox1")
            ),
            strings(&[
                "murmur",
                "--topic=wip",
                "--agent-id",
                "Ox1",
                "--files",
                "a.rs",
                "--",
                "--no-prime handling"
            ])
        );
    }

    #[test]
    fn consult_hits_are_compact_lines_and_empty_objects_are_no_hits() {
        for empty in ["{}", "null", "[]", "", "{\"local_results\":[]}", "not json"] {
            assert_eq!(format_consult_hits(empty), None, "{empty}");
        }
        let real = r#"{
  "local_results": [
    {"score": 0.5, "text": "wip Auditing devcode   harness\nfor stalls", "doc_type": "murmur",
     "file_path": "/x/y.json", "source_type": "ledger", "created_at": "2026-12-30T20:50:42Z"}
  ],
  "guidance": "If a hit changes what you do, record it"
}"#;
        assert_eq!(
            format_consult_hits(real).as_deref(),
            Some("- [murmur 2026-12-30] wip Auditing devcode harness for stalls")
        );
    }

    #[test]
    fn budgets_separate_local_calls_from_network_calls() {
        let budget = |args: &[&str]| ox_call_budget(&strings(args));
        assert_eq!(
            budget(&["agent", "prime", "--agent", "generic"]),
            OX_NETWORK_TIMEOUT
        );
        assert_eq!(
            budget(&["plan", "save", "--file", "p.html"]),
            OX_NETWORK_TIMEOUT
        );
        assert_eq!(
            budget(&["agent", "Ox1", "session", "stop"]),
            OX_NETWORK_TIMEOUT
        );
        assert_eq!(
            budget(&["agent", "Ox1", "session", "log"]),
            OX_LOCAL_TIMEOUT
        );
        assert_eq!(budget(&["agent", "Ox1", "heartbeat"]), OX_LOCAL_TIMEOUT);
        assert_eq!(budget(&["plan", "enrich", "--json"]), OX_LOCAL_TIMEOUT);
        assert_eq!(budget(&["code", "search", "--json"]), OX_LOCAL_TIMEOUT);
        assert_eq!(budget(&["daemon", "start"]), OX_DAEMON_TIMEOUT);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn failed_prime_is_kept_as_an_error_and_shown_in_the_status_line() {
        let (mut rt, dir) = test_support::fake_active_runtime(
            "prime",
            r#"if [ -f ok ]; then
  echo '<ox-prime><session-context agent_id="OxNew2" you="Dev" team="T" recording="true" url="https://sageox.ai/c/ses_1"></session-context></ox-prime>'
else
  echo "Error: not logged in, run ox login" >&2; exit 1
fi"#,
        );
        if let OxMode::Active(state) = &mut rt.mode {
            state.prime = None;
        }
        assert!(rt.reprime().await.is_err());
        assert!(rt.prime_error().unwrap().contains("not logged in"));
        assert!(rt
            .status_line()
            .contains("prime failed: Error: not logged in"));
        assert!(!rt.is_recording());

        std::fs::write(dir.join("ok"), "").unwrap();
        rt.reprime().await.unwrap();
        assert_eq!(rt.prime_error(), None);
        assert_eq!(rt.agent_id(), Some("OxNew2"));
        assert!(rt.is_recording());

        // A later failed retry keeps the working identity.
        std::fs::remove_file(dir.join("ok")).unwrap();
        assert!(rt.reprime().await.is_err());
        assert_eq!(rt.agent_id(), Some("OxNew2"));
        assert_eq!(rt.prime_error(), None);

        let (data, reason) =
            split_prime_result(Ok(parse_ox_prime_xml("Error: something on stdout")));
        assert!(data.is_some());
        assert!(reason.unwrap().contains("no agent id"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn standalone_when_no_sageox_dir() {
        let tmp = std::env::temp_dir().join(format!("devcode-ox-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let rt = OxRuntime::detect(&tmp, false).await;
        assert!(!rt.is_active());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parses_heartbeat_xml_filtering_auto_murmur_and_unescaping_entities() {
        let sample = r#"<system-reminder>
Team whispers from SageOx coworkers:
<entry id="01a22f02" importance="normal" topic="upgrade" source="version-check">ox v0.26.0 → v0.27.2 available. Run `ox upgrade` to update.</entry>
<entry id="01a22f1c-1" importance="normal" topic="murmur-nudge" source="auto-murmur">Run now: ox murmur --topic=wip &#34;&lt;1-2 sentences: what you&#39;re building, which files&gt;&#34;</entry>
<entry id="01a22f1c-2" importance="normal" topic="recording-status" source="recording-reminder">Tell the user in one short line: &#34;Recording to Dev&#39;s Private Team&#39;s devcode ledger · stop: ox agent session stop&#34;</entry>
<entry id="01a22f1c-3" importance="high" topic="wip" source="OxPeer9">Editing crates/devcode-router/src/lib.rs</entry>
</system-reminder>"#;

        let parsed = parse_heartbeat_whispers(sample);
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].topic, "upgrade");
        assert!(!parsed[0].is_coworker);
        assert!(parsed[0].message.contains("v0.27.2"));

        assert_eq!(parsed[1].topic, "recording-status");
        assert!(!parsed[1].is_coworker);
        assert_eq!(
            parsed[1].message,
            "Recording to Dev's Private Team's devcode ledger · stop: ox agent session stop"
        );

        assert_eq!(parsed[2].source, "OxPeer9");
        assert!(parsed[2].is_coworker);
        assert_eq!(
            parsed[2].message,
            "[wip] Editing crates/devcode-router/src/lib.rs"
        );
    }

    #[test]
    fn ox_code_parser_strips_codedb_banner_and_falls_back_on_zero_hits() {
        let zero = "codedb: 0 results in 1ms (dirty overlays: 1)\n{\n  \"results\": [],\n  \"total\": 0\n}";
        assert!(matches!(
            parse_ox_code_output(CodeQueryKind::Search, zero),
            OxCodeOutcome::FallbackNeeded { .. }
        ));

        let hits = "codedb: 1 results in 2ms\n{\"results\":[{\"file\":\"crates/devcode-cli/src/main.rs\",\"line\":42,\"snippet\":\"fn run_repl()\"}],\"total\":1}";
        match parse_ox_code_output(CodeQueryKind::Search, hits) {
            OxCodeOutcome::Hits(text) => {
                assert_eq!(text, "crates/devcode-cli/src/main.rs:42: fn run_repl()");
            }
            OxCodeOutcome::FallbackNeeded { reason } => panic!("unexpected fallback: {reason}"),
        }
    }

    #[test]
    fn builds_ox_session_log_args_and_caps_payload() {
        assert_eq!(format_session_log_args("", "user", "hi"), None);
        assert_eq!(format_session_log_args("Ox1234", "user", "   "), None);

        let args = format_session_log_args("Ox1234", "user", "hello world").unwrap();
        assert_eq!(
            args,
            vec![
                "agent",
                "Ox1234",
                "session",
                "log",
                "--role",
                "user",
                "--content",
                "hello world"
            ]
        );

        assert_eq!(
            prime_args("0.1.0"),
            vec![
                "agent",
                "prime",
                "--agent",
                "generic",
                "--agent-ver",
                "0.1.0"
            ]
        );
    }
}
