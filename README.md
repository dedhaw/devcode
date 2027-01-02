# devcode

A lightweight (~12 MB RSS), **SageOx (`ox`)-first** hybrid Rust coding harness built for Apple Silicon—pairing local **`inkling-2-mini-64k`** via Ollama with **flat-rate Cloud Subscriptions** and **BYOK APIs**.

---

## How Hybrid Task Splitting Works

Instead of sending every file read and test loop to a cloud model (or bloating a local model with a 60k-token system prompt), `devcode` splits tasks across isolated roles:

```mermaid
flowchart LR
  Prompt["User Prompt"] --> Router["devcode-router + OxMode"]
  Router -->|"1. Scout (think: low)"| Scout["Local Ollama · inkling-2-mini-64k"]
  Router -->|"2. Builder (think: high)"| Builder["Local Ollama · inkling-2-mini-64k"]
  Router -->|"3. Plan / 2x Verify Fail (ox redact)"| Cloud["Cloud Subscription or API Lead"]
```

1. **Scout (`inkling-2-mini-64k` @ `think: low`):** Runs fast read-only repository exploration with 2 surgical tools (`search_code`, `read_file`) in a ~480-token prompt, returning a compact brief without burning cloud quota.
2. **Builder (`inkling-2-mini-64k` @ `think: high` / `xhigh`):** Applies read-before-edit verified changes and runs macOS `sandbox-exec` Seatbelt verification commands (`cargo check`, `cargo test`, etc.).
3. **Architect (`Cloud Subscription` or `API`):** Authors adaptive plans (`/plan`) and steps in automatically if the local Builder fails verification twice in a row—receiving only a secret-redacted (`ox agent redact`) summary.

---

## Supported Providers: Subscriptions, APIs & Local Models

`devcode` supports **flat-rate subscriptions** (both direct native OAuth and ToS-compliant official CLI delegation), **pay-as-you-go API keys**, and **local Ollama models**.

### 1. Cloud Subscriptions (Flat-Rate Plans — No Per-Token Billing)

#### A. Native OAuth Subscriptions (Direct HTTP)

| Provider ID | Plan / Account Supported | Login Flow | Notes & Quota Protections |
| :--- | :--- | :--- | :--- |
| `openai-codex` | **ChatGPT Plus, Pro, Team** | Browser PKCE (`localhost:1455` + manual SSH paste) or Headless Device Code (`--device-code`) | Extracts `chatgpt_account_id` JWT claim, auto-refreshes tokens, and streams directly from `chatgpt.com/backend-api/codex/responses`. |
| `copilot` | **GitHub Copilot** (Individual, Business, Enterprise) | RFC 8628 GitHub Device Code (`--domain <ghe>` supported) | Caches short-lived Copilot session tokens and sends `X-Initiator: agent` on tool turns to preserve premium request quota. |
| `meta` | **Meta Muse Subscription** | RFC 8628 Device Code (`auth.meta.com`) | Automatically re-mints 24-hour API keys at `api.meta.ai` before expiry. |

#### B. Official CLI Subscription Bridges (Zero ToS / Account-Ban Risk)

Anthropic and Google prohibit third-party tools from scraping raw consumer OAuth tokens. To use those subscriptions safely without API charges, `devcode` auto-discovers and delegates Architect/escalation turns to the unmodified official CLIs:

| Provider ID | Plan / Account Supported | Underlying Official CLI | How to Enable |
| :--- | :--- | :--- | :--- |
| `claude-cli` | **Claude Pro, Max (`max_5x` / `max_20x`), Team** | `claude -p --output-format json` | Run `claude login` once (or `make login PROVIDER=claude-cli`). Auto-detected on `PATH`. |
| `codex-cli` | **ChatGPT Plus, Pro, Team** | `codex exec --json` | Run `codex login` once (or `make login PROVIDER=codex-cli`). Auto-detected on `PATH`. |
| `gemini-cli` | **Google AI Pro / Ultra / Gemini Code Assist** | `gemini -p --output-format json` | Run `gemini` once to sign in with Google. Auto-detected on `PATH`. |

---

### 2. API Keys (Pay-As-You-Go / BYOK)

| Provider ID | Auth Method | Environment Variable(s) | Transport Endpoint |
| :--- | :--- | :--- | :--- |
| `openrouter` | **Browser PKCE OAuth** (`openrouter.ai/auth`) *or* `--api-key` | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1/chat/completions` |
| `anthropic` | `--api-key` (Anthropic Console) | `ANTHROPIC_API_KEY` | Native `https://api.anthropic.com/v1/messages` (with tool calling) |
| `gemini` | `--api-key` (Google AI Studio) | `GEMINI_API_KEY`, `GOOGLE_API_KEY` | Native `https://generativelanguage.googleapis.com/v1beta/models/...:generateContent` |
| `openai` | `--api-key` (OpenAI Platform) | `OPENAI_API_KEY` | `https://api.openai.com/v1/chat/completions` |
| `ollama-cloud` | `--api-key` (Ollama Pro / Max / Team Cloud) | `OLLAMA_API_KEY` | `https://ollama.com/v1/chat/completions` |

---

### 3. Local Models (Ollama Native `/api/chat`)

- **Default Model:** `inkling-2-mini-64k:latest` (26.4B total / ~3.4B–5.4B active looped MoE, Apache-2.0).
- **Native `inkling2` Controls:** Preserves all 8 thinking levels (`none | minimal | low | medium | high | xhigh | max`), `num_ctx = 98304`, `keep_alive = "30m"`, native JSON tool calls, and multimodal `images`.
- **Any Ollama Model:** Override anytime with `--local-model <tag>` or `make run MODEL=qwen3-coder:30b`.

---

## Credential Storage & Resolution Order

- **Vault Backends:**
  - **File (default):** `0600` permissions at `~/.config/devcode/auth.json` (macOS: `~/Library/Application Support/devcode/auth.json`).
  - **macOS Keychain (opt-in):** Pass `--keychain` on `login` to store credentials encrypted in macOS Keychain under service `ai.sageox.devcode`.
- **Auto-Resolution Order (`--cloud auto`):**
  1. Explicit `--cloud <provider-id>` flag or `/provider <id>` in the REPL.
  2. Environment variable overrides (`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, etc.) or Vault OAuth/API credentials (`openai-codex` $\rightarrow$ `copilot` $\rightarrow$ `openrouter` $\rightarrow$ `meta` $\rightarrow$ `anthropic` $\rightarrow$ `gemini` $\rightarrow$ `openai` $\rightarrow$ `ollama-cloud`).
  3. Installed official Subscription CLIs (`claude-cli` $\rightarrow$ `codex-cli` $\rightarrow$ `gemini-cli`).
  4. Pure offline local fallback (`inkling-2-mini-64k` @ `think: xhigh`).

---

## SageOx (`ox`)-First Adaptive Behavior

At startup, `devcode-ox` checks whether `ox init` (`.sageox/`) has been initialized in the repository:

| Capability | `OxMode::Active` (`.sageox/` detected) | `OxMode::Standalone` (No `.sageox/`) |
| :--- | :--- | :--- |
| **Planning (`/plan`)** | Runs `ox plan enrich --json` (0 tokens) $\rightarrow$ saves Crater-theme `plan.html` (material) or `plan.md` (quick) to the **SageOx Ledger** via `ox plan save` $\rightarrow$ tracks `work` and `realize`. | Writes structured local Markdown plans to `.devcode/plans/<slug>.md`. |
| **Context Priming** | Runs `ox agent prime` once; injects a <300-token rule digest into `inkling-2-mini-64k` workers and full team context into the Cloud Architect. | Loads `AGENTS.md` or `CLAUDE.md` from the repository root. |
| **Code Search** | Queries **SageOx CodeDB** (`ox code defs\|callers\|callees\|refs\|search --json`) first; falls back to in-process regex search if unindexed or 0 hits. | In-process `ignore` + `regex` gitignore-aware search. |
| **Cloud Privacy Gate** | Runs `ox agent redact` + deterministic secret scrubbing before any payload leaves your machine for a cloud model, and publishes WIP `ox murmur` signals. | Deterministic secret regex scrubbing (`sk-*`, `ghp_*`, PEM keys, tokens). |

---

## Command Safety

- **Sandbox (macOS, `sandbox_bash`, on by default):** `bash` commands may write only to the repository, temp dirs and common tool caches. They cannot read stored credentials (`~/.ssh` keys, `~/.aws`, `~/.azure`, `~/.config/gcloud`, `~/.gnupg`, `~/.kube`, `~/.netrc`, `~/.git-credentials`, Cargo and devcode credentials) or write to `~/.cargo/bin` and similar program folders, so `cargo install` has to be run outside devcode. Other files stay readable and the network stays open. There is no sandbox on Linux.
- **Git guard:** force pushes and `git reset --hard` are refused in any argument order. It catches mistakes, not a command written to get around it.
- **PR commits:** `create_pr` and `update_pr` leave out files that were already changed or untracked when the session started, and name them in the result. A file devcode also changed is committed whole.

---

## First-Time Setup

On first interactive launch (no config file anywhere), `devcode` runs `devcode setup`. It assigns three roles:

- **Orchestrator** — plans (`/plan`), writes swarm work orders, and takes escalations after 2 failed verifications. A local model, or a cloud subscription / API / CLI.
- **Coding** — the Builder: read-before-edit changes + `sandbox-exec` verification (local Ollama model).
- **Research** — the Scout: read-only exploration, briefs the orchestrator (local Ollama model).

Setup starts `ollama serve` if needed and shows one table of installed models with size, tool-call support and thinking support. Pick a preset:

1. **Swarm** — the largest tool-capable model orchestrates, the smallest one (of at least 4 GB) codes and researches.
2. **Solo** — one model for every role.
3. **Custom** — a model per role, by row number or tag (`cloud` for the orchestrator).

It then loads each chosen model, checks that it answers with a tool call, and reports how much memory the set uses. Choices persist to the global `config.toml` (`0600`, `[agents.*]`).

```bash
devcode setup                                   # interactive
devcode setup --list                            # installed models, capabilities, current roles
devcode setup --coding ornith-1.5:9b            # change one role, no prompts
devcode setup --orchestrator muse-glimmer-1.5 --coding ornith-1.5 --research ornith-1.5
devcode setup --all muse-glimmer-1.5            # one model for every role
devcode setup --think coding=medium             # change a thinking level
devcode setup --yes                             # accept the suggested assignment
```

Role flags never pull a model: an uninstalled tag is an error that lists what is installed. Add `--no-test` to skip the load test. Inside the REPL, `/agents` shows the roles and `/agents coding <model>` switches one.

## Swarm Mode

Small local models build well when they get exact direction and a short context. Swarm mode gives them both:

1. Evidence, gathered without a model call where possible:
   - A known change: the files the repo cache matches to the task are inlined for the orchestrator. When nothing matches, the Scout reads around first.
   - A diagnosis task ("`cargo test -p core` is failing, find the bug"): devcode runs the build or test command the task names and reads the failure itself. The orchestrator gets the failure output without progress noise, the lines around each place it points at, the failing tests and the functions they call, and the small files involved.
   - The Scout investigates only when that yields nothing to read: the task names no command, the command passes, or its output points at no file in the repo. It starts from the command's output and returns a short brief; devcode attaches the lines the brief names.

   devcode runs a command from the task only if every part of it is a build or test command (`cd <dir> &&` is allowed); pipes, redirections, `;`, and flags that rewrite files or never exit (`--fix`, `--watch`, ...) rule it out. It runs in the same sandbox and with the same time limit as the final verification.
2. The orchestrator writes 1–6 **work orders** (`swarm_max_orders`): file, symbol, the lines that change, what not to touch, and optional `depends_on`. Where it has the current text in front of it, it gives the change as exact `edits`: the file, the text there now, and the text that replaces it.
3. devcode applies those edits itself, with no model call. The old text must occur exactly once in the file; an edit with no old text appends to the file or creates it. An order is all or nothing: if one of its edits does not apply, none of them is written, and the order goes to a worker together with the reason and the planned text. `swarm_direct_edits = false` sends every order to a worker instead. When part of an order cannot be written as an exact edit, the orchestrator puts that part in `remaining` and a worker does only that part after the edits are applied. Files the task names by path are shown to the orchestrator up to 1,000 lines so it can quote them.
4. The coding model executes the orders that are left (no edits, or edits that did not apply), each in a fresh context that holds only that order and the current contents of its files (so a worker can edit without a read step). Orders that touch different files run **in parallel**, up to `swarm_parallel` (default 3); an order with `depends_on` waits for those orders.
5. devcode runs the orchestrator's final verification command. If it fails, the orchestrator reads the output and writes fix orders, up to `swarm_max_rounds` (default 2) times.

The report opens with where the evidence came from and ends with where the time went and how fast each role's model ran:

```
Evidence: devcode ran `cargo test -p core` and read the code it points at (no Scout).
...
Timing: evidence 4s · plan 18s · workers 35s (3 in 1 wave) · verify 0s
Models: orchestrator 720 tok @ 61 tok/s, prompt 6.5s · workers (9 calls) 1.9k tok @ 42 tok/s
```

A run where devcode applied every order itself has no `workers` part, and its order lines say what changed:

```
1. Add Store::is_empty - Applied by devcode: src/store.rs +4 -0 lines
...
Timing: plan 18s · applied 0s (4 orders) · verify 1s
```

When some orders still needed a worker, both parts are there: `applied 0s (3 orders) · workers 12s (1 in 1 wave)`.

`evidence` is the time the failing command took; a run that needed the Scout shows `scout` there (after `command` when the command ran first).

`prompt` is time spent reading the prompt before the first output token. Worker speed is per request, so with parallel workers the combined rate is higher. Every turn footer shows the same figures for local models, and `--debug` prints them per model step.

**Prompt caching differs by model.** Some Ollama models re-read the whole conversation on every step of a tool loop: their runner can only continue from exactly what the model generated, and an agent loop never sends that back unchanged. On this project's test machine `muse-glimmer-1.5` behaved that way (about 700 prompt tokens per second on every call) while `ornith-1.5:9b` and `inkling-2-mini` reused their cache. That is cheap for the orchestrator's single calls and expensive in the coding and research roles, which make many calls over a growing conversation. `devcode setup` measures it for each chosen model with a tool-loop-shaped request and warns when a multi-step role is on a model without a working cache.

```bash
devcode -p "/swarm Add a category column to the inventory format"   # one task
devcode --mode swarm                                                # every edit request in the session
```

In the REPL: `/swarm <task>`, or `/mode swarm` for the next turn.

| Config key | Default | Meaning |
| :--- | :--- | :--- |
| `swarm_parallel` | `3` | Workers that may run at once |
| `ollama_num_parallel` | `4` | Request slots per model devcode asks Ollama for; `0` leaves the server alone |
| `swarm_plan_think` | `low` | Thinking level of a local orchestrator while it writes work orders |
| `swarm_worker_think` | `low` | Thinking level of the workers |
| `swarm_worker_max_thinking_chars` | `6000` | A worker step that thinks longer is cut off and retried with thinking off |
| `swarm_worker_max_steps` | `24` | Most model steps per worker |
| `swarm_worker_timeout_secs` | `900` | Longest one worker may run |
| `swarm_scout` | `false` | Treat every task as a diagnosis task: no cache-matched files, the failing command or the Scout instead |
| `swarm_direct_evidence` | `true` | Run the failing command a diagnosis task names and read the failure without the Scout; `false` sends every diagnosis task to the Scout |
| `swarm_direct_edits` | `true` | Apply the exact edits the orchestrator plans without a worker; `false` leaves every order to a worker |
| `swarm_max_orders` / `swarm_max_rounds` | `6` / `2` | Orders per round / fix rounds |

**Parallel Ollama by default.** Ollama serves a model's requests one at a time unless it is started with `OLLAMA_NUM_PARALLEL`, and then parallel workers only queue. devcode sets it to `ollama_num_parallel` (default `4`) for you:

- Ollama not running: devcode starts `ollama serve` with the variable set.
- Ollama running without it (the macOS app, a system service): that server is left alone. devcode starts its own `ollama serve` on the next port (`11435`) with the same model store and uses it for the session. It keeps running for later sessions; models unload from it when idle like on any Ollama server.
- A server that already has the variable set, or a remote server: used as it is.

Each slot reserves its own context, so a loaded model uses more memory (about 2x for a 9B model at 4 slots and a 98k context). Set `ollama_num_parallel = 0` to keep devcode from touching the server. `devcode doctor` shows what the running server has.

With a local orchestrator that differs from the coding model, `/plan` and 2-strike escalation also go to the orchestrator model.

## Quick Start & Commands

Run `make` (or `make help`) for all local workflows:

```bash
# Diagnostics & Auth Status
make help                                              # Show all Makefile commands
make doctor                                            # Check OxMode, Ollama (inkling-2-mini-64k), & Subscription CLIs
make auth-status                                       # Table of all 11 Subscription & API providers

# Subscription & API Authentication
make login                                             # Interactive provider selector
make login PROVIDER=openai-codex                       # ChatGPT Plus/Pro OAuth (Browser PKCE)
make login PROVIDER=openai-codex ARGS="--device-code"  # ChatGPT Plus/Pro OAuth (Headless / SSH)
make login PROVIDER=copilot ARGS="--keychain"          # GitHub Copilot OAuth stored in macOS Keychain
make login PROVIDER=openrouter                         # OpenRouter PKCE OAuth key exchange
make login PROVIDER=anthropic ARGS="--api-key"         # Save Anthropic Console API key
make login PROVIDER=gemini ARGS="--api-key --keychain" # Save Gemini AI Studio API key in Keychain
make logout PROVIDER=copilot                           # Remove stored credentials

# Running devcode
make run                                               # Interactive REPL (auto-primes SageOx when .sageox/ exists)
make fast                                              # Instant REPL startup (--no-prime)
make scout Q="Where is OxMode defined?"                # Fast local Scout on inkling-2-mini-64k (think: low)
make plan TOPIC="Add SSE streaming to Ollama client"   # Creates ox plan (if .sageox/ active) or .devcode/plans/*.md
make prompt P="Add unit tests for slugify"             # One-shot non-interactive execution

# Development & CI Checks
make check                                             # Run Clippy (-D warnings) + full workspace test suite
make install                                           # Install `devcode` binary into ~/.cargo/bin
```

### Interactive REPL Slash Commands

Inside `devcode` (`make run`), use:
- `/swarm <task>` — The orchestrator writes detailed work orders; the coding model executes each in a fresh context.
- `/agents [role model]` — Show the model behind each role, or switch one.
- `/plan <topic>` — Create a SageOx ledger plan (when `.sageox/` is present) or local `.devcode/plans/*.md`.
- `/scout <query>` — Run a fast read-only local Scout turn on `inkling-2-mini-64k` (`think: low`).
- `/think <level>` — Dial local `inkling-2-mini-64k` thinking (`none | minimal | low | medium | high | xhigh | max`).
- `/auth` — View status of all OAuth subscriptions, API keys, and CLI bridges.
- `/login [provider]` / `/logout <provider>` — Sign in or out without leaving the session.
- `/provider <id>` — Hot-swap the active Cloud Lead (`claude-cli`, `openai-codex`, `copilot`, `anthropic`, etc.).
- `/ox` or `/status` — Inspect `OxMode`, SageOx agent ID, active Cloud Lead, and session transcript path.
- `/compact` — Compact older turns while keeping the static system prompt prefix pinned in Ollama's KV cache.
