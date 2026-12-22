# devcode — Ox-First Hybrid Rust Coding Harness
# Default target prints help
.DEFAULT_GOAL := help

CARGO       ?= cargo
BIN         := ./target/debug/devcode
RELEASE_BIN := ./target/release/devcode
MODEL       ?= inkling-2-mini-64k:latest

.PHONY: help build release install run fast run-local setup doctor scout plan prompt \
        auth-status auth-check login logout test check lint fmt ox-status ox-plans clean

help: ## Show all available make commands and usage examples
	@printf "\033[1;32mdevcode\033[0m — Ox-First Hybrid Rust Harness (inkling-2-mini-64k + Subscriptions)\n\n"
	@printf "\033[1mUsage:\033[0m\n  make <target> [VARIABLE=value]\n\n"
	@printf "\033[1mTargets:\033[0m\n"
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\n\033[1mExamples:\033[0m\n"
	@printf "  make doctor\n"
	@printf "  make run\n"
	@printf "  make scout Q=\"Where is OxMode defined?\"\n"
	@printf "  make plan TOPIC=\"Add streaming token output to REPL\"\n"
	@printf "  make prompt P=\"Add a unit test for slugify\"\n"

build: ## Build devcode debug binary
	$(CARGO) build --workspace

release: ## Build optimized release binary (target/release/devcode)
	$(CARGO) build --workspace --release

install: ## Install `devcode` binary into ~/.cargo/bin
	$(CARGO) install --path crates/devcode-cli --force

run: build ## Start interactive devcode REPL (runs `ox agent prime` when .sageox/ exists)
	$(BIN) $(if $(DEBUG),--debug) --local-model "$(MODEL)" $(ARGS)

fast: build ## Start interactive REPL skipping startup `ox agent prime` (--no-prime)
	$(BIN) --no-prime $(if $(DEBUG),--debug) --local-model "$(MODEL)" $(ARGS)

run-local: build ## Start REPL using the agents from `devcode setup` (no --local-model override, --no-prime)
	$(BIN) --no-prime $(if $(DEBUG),--debug) $(ARGS)

setup: build ## Configure orchestrator/coding/research agents (usage: make setup [FORCE=1] [LOCAL_ONLY=1])
	$(BIN) setup $(if $(FORCE),--force) $(if $(LOCAL_ONLY),--local-only) $(ARGS)

doctor: build ## Check SageOx (OxMode), Ollama (inkling-2-mini-64k), and Subscription CLIs
	$(BIN) doctor

scout: build ## Run a fast read-only local Scout query (usage: make scout Q="...")
	@if [ -z "$(Q)" ]; then echo "Usage: make scout Q=\"your codebase question\""; exit 1; fi
	$(BIN) --no-prime $(if $(DEBUG),--debug) --local-model "$(MODEL)" scout "$(Q)"

plan: build ## Create an adaptive plan: `ox plan` if .sageox/ active, else .devcode/plans/*.md (usage: make plan TOPIC="...")
	@if [ -z "$(TOPIC)" ]; then echo "Usage: make plan TOPIC=\"feature or refactor to plan\""; exit 1; fi
	$(BIN) $(if $(DEBUG),--debug) --local-model "$(MODEL)" plan "$(TOPIC)"

prompt: build ## Run a one-shot task non-interactively (usage: make prompt P="...")
	@if [ -z "$(P)" ]; then echo "Usage: make prompt P=\"task description\""; exit 1; fi
	$(BIN) $(if $(DEBUG),--debug) --local-model "$(MODEL)" -p "$(P)"

auth-status: build ## Display status of all OAuth subscriptions, Keychain/auth.json keys, and CLI bridges
	$(BIN) auth status

auth-check: build ## Verify active provider credentials (refreshes expiring OAuth tokens; usage: make auth-check [PROVIDER=...])
	@if [ -n "$(PROVIDER)" ]; then $(BIN) auth check --provider "$(PROVIDER)"; else $(BIN) auth check; fi

login: build ## Sign in to a cloud provider (usage: make login [PROVIDER=openai-codex|copilot|openrouter|meta|...])
	$(BIN) auth login $(PROVIDER) $(ARGS)

logout: build ## Remove stored credentials for a provider (usage: make logout PROVIDER=copilot)
	@if [ -z "$(PROVIDER)" ]; then echo "Usage: make logout PROVIDER=<provider-id>"; exit 1; fi
	$(BIN) auth logout "$(PROVIDER)"

test: ## Run all unit and integration tests across the Cargo workspace
	$(CARGO) test --workspace

lint: ## Run Clippy with warnings denied across all workspace crates and targets
	$(CARGO) clippy --workspace --all-targets -- -D warnings

check: lint test ## Run full verification suite (Clippy + workspace tests)

fmt: ## Format all Rust source files with rustfmt
	$(CARGO) fmt --all

ox-status: ## Check SageOx repository status and active ledger sync
	ox status

ox-plans: ## List saved SageOx ledger plans in this repository
	ox plan list

clean: ## Remove Cargo build artifacts
	$(CARGO) clean
