# devcode

A lightweight, **SageOx (`ox`)-first** hybrid Rust coding harness built for Apple Silicon (`inkling-2-mini-64k` via Ollama + compliant Cloud Subscriptions).

## Architecture Highlights

- **Deterministic `OxMode` Runtime (`devcode-ox`):**
  - **`OxMode::Active` (`.sageox/` detected):** Automatically primes team context (`ox agent prime`), splits token budgets (<300-token rule slice for local `inkling-2-mini-64k` workers vs. full context for the Cloud Architect), queries **SageOx CodeDB** (`ox code`) before falling back to local regex search, enforces `ox agent redact` before any cloud request, publishes WIP murmurs, and creates **SageOx Ledger Plans** (`ox plan enrich` $\rightarrow$ Crater-register `plan.html` / `plan.md` $\rightarrow$ `ox plan save`).
  - **`OxMode::Standalone` (no `ox init`):** Gracefully falls back to local `.devcode/plans/<slug>.md` Markdown plans, `AGENTS.md`/`CLAUDE.md` loading, in-process `ignore`/`regex` code search, and built-in secret scrubbing.
- **Native `inkling-2-mini-64k` Support (`devcode-providers`):**
  - Targets Ollama's native `/api/chat` with `inkling2` thinking levels (`none | minimal | low | medium | high | xhigh | max`), `num_ctx = 98304`, and `keep_alive = "30m"`.
- **Policy-Compliant Cloud Subscriptions:**
  - Native **GitHub Copilot** device-code OAuth (`devcode login copilot`), standard API keys (`OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `OLLAMA_API_KEY`), and official headless JSON CLI bridges (`claude -p`, `codex exec --json`, `gemini -p`).
- **3-Tier Task Splitting (`devcode-router`):**
  1. **Scout (`inkling-2-mini-64k` @ `think: low`):** Fast read-only repo exploration with 2 tools (`search_code`, `read_file`).
  2. **Builder (`inkling-2-mini-64k` @ `think: high`):** Read-before-edit safety, surgical edits, and macOS `sandbox-exec` Seatbelt verification commands.
  3. **Architect (`Cloud Subscription` / `inkling:xhigh`):** Adaptive `/plan` authoring and automatic 2-strike escalation when local verification fails twice.

## Quick Start (`Makefile`)

Run `make` (or `make help`) to view all local development, testing, and workflow targets:

```bash
make help                                              # Show all Makefile targets
make doctor                                            # Check OxMode, Ollama (inkling-2-mini-64k), & Subscription CLIs
make run                                               # Interactive REPL (auto-primes SageOx when .sageox/ exists)
make fast                                              # Instant REPL startup (--no-prime)
make scout Q="Where is OxMode defined?"                # Fast local Scout on inkling-2-mini-64k (think: low)
make plan TOPIC="Add SSE streaming to Ollama client"   # Creates ox plan (if .sageox/ active) or .devcode/plans/*.md
make check                                             # Run Clippy (-D warnings) + full workspace test suite
make install                                           # Install `devcode` binary into ~/.cargo/bin
```
