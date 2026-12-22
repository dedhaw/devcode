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

## First-Time Setup

On first interactive launch (no config file anywhere), `devcode` runs `devcode setup` and asks for three agents:

- **Orchestrator** — plans (`/plan`), synthesizes research, escalates after 2 failed verifications. Cloud subscription / API / CLI, or local.
- **Coding** — the Builder: read-before-edit changes + `sandbox-exec` verification (Ollama, per-role model/think level).
- **Research** — the Scout: read-only exploration, briefs the orchestrator (Ollama, per-role model/think level).

Setup starts `ollama serve` for you if needed, lists installed models, and pulls a missing one on request — no hand-run `ollama` commands. Choices persist to the global `config.toml` (`0600`, `[agents.*]`) and are re-runnable anytime:

```bash
devcode setup            # interactive (prompts to reconfigure if already set up)
devcode setup --force --local-only
```

Non-interactive runs skip the wizard and use defaults; run `devcode setup` explicitly to configure.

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
- `/plan <topic>` — Create a SageOx ledger plan (when `.sageox/` is present) or local `.devcode/plans/*.md`.
- `/scout <query>` — Run a fast read-only local Scout turn on `inkling-2-mini-64k` (`think: low`).
- `/think <level>` — Dial local `inkling-2-mini-64k` thinking (`none | minimal | low | medium | high | xhigh | max`).
- `/auth` — View status of all OAuth subscriptions, API keys, and CLI bridges.
- `/login [provider]` / `/logout <provider>` — Sign in or out without leaving the session.
- `/provider <id>` — Hot-swap the active Cloud Lead (`claude-cli`, `openai-codex`, `copilot`, `anthropic`, etc.).
- `/ox` or `/status` — Inspect `OxMode`, SageOx agent ID, active Cloud Lead, and session transcript path.
- `/compact` — Compact older turns while keeping the static system prompt prefix pinned in Ollama's KV cache.
