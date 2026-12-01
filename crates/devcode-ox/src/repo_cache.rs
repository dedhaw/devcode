use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use devcode_core::config::DevcodeConfig;
use ignore::WalkBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const CACHE_SCHEMA_VERSION: u32 = 2;
const MAX_INDEXED_FILE_BYTES: u64 = 256 * 1024;
const MAX_SYMBOLS_PER_FILE: usize = 12;
const MAX_EXPLORATION_NOTES: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SymbolAnchor {
    pub kind: String,
    pub name: String,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedFileEntry {
    pub mtime_ms: u64,
    pub byte_len: u64,
    pub line_count: usize,
    pub symbols: Vec<SymbolAnchor>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileStamp {
    pub path: String,
    pub mtime_ms: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExplorationNote {
    pub query: String,
    pub summary: String,
    pub file_stamps: Vec<FileStamp>,
}

#[derive(Debug, Clone, Default, Copy)]
pub struct RefreshStats {
    pub total_files: usize,
    pub cache_hits: usize,
    pub reparsed_files: usize,
    pub total_symbols: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DiskCachePayload {
    version: u32,
    repo_root: String,
    #[serde(default)]
    head_sha: Option<String>,
    #[serde(default)]
    ox_insights_digest: Option<String>,
    #[serde(default)]
    last_synced_fingerprint: Option<String>,
    #[serde(default)]
    ledger_plan_id: Option<String>,
    #[serde(default)]
    ledger_plan_url: Option<String>,
    #[serde(default)]
    files: BTreeMap<String, CachedFileEntry>,
    #[serde(default)]
    skills: Vec<String>,
    #[serde(default)]
    notes: VecDeque<ExplorationNote>,
}

#[derive(Debug, Clone)]
pub struct RepoExplorationCache {
    repo_root: PathBuf,
    cache_path: PathBuf,
    payload: DiskCachePayload,
    pub last_stats: RefreshStats,
}

impl RepoExplorationCache {
    #[must_use]
    pub fn cache_file_for_repo(repo_root: &Path) -> PathBuf {
        let canonical = repo_root
            .canonicalize()
            .unwrap_or_else(|_| repo_root.to_path_buf());
        let mut hasher = Sha256::new();
        hasher.update(canonical.to_string_lossy().as_bytes());
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(24);
        for b in &digest[..12] {
            let _ = write!(hex, "{b:02x}");
        }
        DevcodeConfig::data_dir()
            .join("repo_cache")
            .join(format!("{hex}.json"))
    }

    #[must_use]
    pub fn load_or_refresh(repo_root: &Path) -> Self {
        let cache_path = Self::cache_file_for_repo(repo_root);
        Self::load_or_refresh_at(repo_root, cache_path)
    }

    #[must_use]
    pub fn load_or_refresh_at(repo_root: &Path, cache_path: PathBuf) -> Self {
        let existing = fs::read_to_string(&cache_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<DiskCachePayload>(&raw).ok())
            .filter(|p| p.version == CACHE_SCHEMA_VERSION);

        let payload = existing.unwrap_or_else(|| DiskCachePayload {
            version: CACHE_SCHEMA_VERSION,
            repo_root: repo_root.display().to_string(),
            head_sha: None,
            ox_insights_digest: None,
            last_synced_fingerprint: None,
            ledger_plan_id: None,
            ledger_plan_url: None,
            files: BTreeMap::new(),
            skills: Vec::new(),
            notes: VecDeque::new(),
        });

        let mut instance = Self {
            repo_root: repo_root.to_path_buf(),
            cache_path,
            payload,
            last_stats: RefreshStats::default(),
        };
        let _ = instance.refresh_incremental();
        instance
    }

    /// Re-walks workspace metadata (`mtime` + `len`), reusing unchanged file symbol entries
    /// without reading file contents and pruning any stale exploration notes.
    pub fn refresh_incremental(&mut self) -> RefreshStats {
        let mut next_files: BTreeMap<String, CachedFileEntry> = BTreeMap::new();
        let mut stats = RefreshStats::default();
        let mut dirty = false;

        let walker = WalkBuilder::new(&self.repo_root)
            .hidden(false)
            .git_ignore(true)
            .filter_entry(|entry| {
                let name = entry.file_name().to_string_lossy();
                !matches!(
                    name.as_ref(),
                    ".git"
                        | "target"
                        | ".refs"
                        | "node_modules"
                        | ".claw"
                        | ".sageox"
                        | ".devin"
                        | ".venv"
                        | "dist"
                        | "build"
                        | ".next"
                )
            })
            .build();

        for entry in walker.flatten() {
            if !entry.file_type().is_some_and(|ft| ft.is_file()) {
                continue;
            }
            let path = entry.path();
            let file_name = path
                .file_name()
                .map(|n| n.to_string_lossy())
                .unwrap_or_default();
            if matches!(
                file_name.as_ref(),
                "Cargo.lock" | "package-lock.json" | "pnpm-lock.yaml" | "yarn.lock" | ".DS_Store"
            ) {
                continue;
            }
            // Skip hidden dot-directories except `.github`
            let Ok(rel) = path.strip_prefix(&self.repo_root) else {
                continue;
            };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            if rel_str.starts_with('.') && !rel_str.starts_with(".github/") {
                continue;
            }
            if !is_indexable_path(&rel_str) {
                continue;
            }

            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let byte_len = meta.len();
            if byte_len > MAX_INDEXED_FILE_BYTES {
                continue;
            }
            let mtime_ms = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));

            if let Some(prev) = self.payload.files.get(&rel_str) {
                if prev.mtime_ms == mtime_ms && prev.byte_len == byte_len {
                    stats.total_files += 1;
                    stats.cache_hits += 1;
                    stats.total_symbols += prev.symbols.len();
                    next_files.insert(rel_str, prev.clone());
                    continue;
                }
            }

            let Ok(raw) = fs::read_to_string(path) else {
                continue;
            };
            let line_count = raw.lines().count();
            let symbols = extract_file_symbols(&rel_str, &raw);

            stats.total_files += 1;
            stats.reparsed_files += 1;
            stats.total_symbols += symbols.len();
            dirty = true;

            next_files.insert(
                rel_str,
                CachedFileEntry {
                    mtime_ms,
                    byte_len,
                    line_count,
                    symbols,
                },
            );
        }

        if next_files.len() != self.payload.files.len() {
            dirty = true;
        }
        self.payload.files = next_files;

        let skills = discover_skill_names(&self.repo_root);
        if skills != self.payload.skills {
            self.payload.skills = skills;
            dirty = true;
        }

        let before_notes = self.payload.notes.len();
        let files_ref = &self.payload.files;
        self.payload.notes.retain(|note| {
            note.file_stamps.iter().all(|stamp| {
                files_ref.get(&stamp.path).is_some_and(|entry| {
                    entry.mtime_ms == stamp.mtime_ms && entry.byte_len == stamp.byte_len
                })
            })
        });
        if self.payload.notes.len() != before_notes {
            dirty = true;
        }

        self.last_stats = stats;
        if dirty {
            self.save_quietly();
        }
        stats
    }

    #[must_use]
    pub fn cached_insights_for_head(&self, head_sha: &str) -> Option<String> {
        if head_sha.is_empty() {
            return None;
        }
        if self.payload.head_sha.as_deref() == Some(head_sha) {
            return self.payload.ox_insights_digest.clone();
        }
        None
    }

    pub fn store_insights_for_head(&mut self, head_sha: String, digest: String) {
        if head_sha.is_empty() || digest.trim().is_empty() {
            return;
        }
        self.payload.head_sha = Some(head_sha);
        self.payload.ox_insights_digest = Some(digest);
        self.save_quietly();
    }

    /// Renders a compact, KV-cache-friendly structural map of directories, files, key symbols,
    /// and discovered agent skills (~600–1,000 tokens).
    #[must_use]
    pub fn render_compact_repo_map(&self, max_chars: usize) -> String {
        let mut by_dir: BTreeMap<String, Vec<(&str, &CachedFileEntry)>> = BTreeMap::new();
        for (rel_path, entry) in &self.payload.files {
            let (dir, base) = match rel_path.rfind('/') {
                Some(idx) => (&rel_path[..=idx], &rel_path[idx + 1..]),
                None => ("./", rel_path.as_str()),
            };
            by_dir
                .entry(dir.to_string())
                .or_default()
                .push((base, entry));
        }

        let mut out = String::new();
        let _ = writeln!(
            out,
            "Workspace files ({} indexed, {} symbols):",
            self.payload.files.len(),
            self.last_stats.total_symbols
        );

        for (dir, items) in by_dir {
            if out.len() >= max_chars {
                let _ = writeln!(out, "... (truncated)");
                break;
            }
            let _ = writeln!(out, "{dir}");
            for (base, entry) in items {
                if out.len() >= max_chars {
                    break;
                }
                if entry.symbols.is_empty() {
                    let _ = writeln!(out, "  {base} ({}L)", entry.line_count);
                } else {
                    let syms: Vec<String> = entry
                        .symbols
                        .iter()
                        .take(6)
                        .map(|s| format!("{}:L{}", s.name, s.line))
                        .collect();
                    let _ = writeln!(
                        out,
                        "  {base} ({}L) [{}]",
                        entry.line_count,
                        syms.join(", ")
                    );
                }
            }
        }

        if !self.payload.skills.is_empty() && out.len() + 120 < max_chars {
            let preview: Vec<&str> = self
                .payload
                .skills
                .iter()
                .take(14)
                .map(String::as_str)
                .collect();
            let suffix = if self.payload.skills.len() > 14 {
                ", …"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                ".agents/skills/ ({} skills: {}{suffix})",
                self.payload.skills.len(),
                preview.join(", ")
            );
        }

        out.trim_end().to_string()
    }

    /// Scores prompt tokens against cached file paths and symbol anchors in `<1ms`, returning
    /// exact file paths and symbol line numbers so `Builder` / `Scout` can call `read_file`
    /// directly on Turn 1 without blind directory or grep exploration.
    #[must_use]
    pub fn match_relevant_targets(&self, prompt: &str, limit: usize) -> Option<String> {
        let terms = extract_query_terms(prompt);
        if terms.is_empty() {
            return None;
        }

        let mut scored: Vec<(usize, &str, &CachedFileEntry, Vec<&SymbolAnchor>)> = Vec::new();

        for (path, entry) in &self.payload.files {
            let path_lower = path.to_ascii_lowercase();
            let stem_lower = Path::new(path)
                .file_stem()
                .map(|s| s.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();

            let mut score = 0usize;
            let mut matched_syms: Vec<&SymbolAnchor> = Vec::new();

            for term in &terms {
                if stem_lower == *term {
                    score += 12;
                } else if path_lower.contains(term.as_str()) {
                    score += 5;
                }

                for sym in &entry.symbols {
                    let sym_lower = sym.name.to_ascii_lowercase();
                    if sym_lower == *term {
                        score += 14;
                        if !matched_syms
                            .iter()
                            .any(|s| s.name == sym.name && s.line == sym.line)
                        {
                            matched_syms.push(sym);
                        }
                    } else if sym_lower.contains(term.as_str()) {
                        score += 6;
                        if !matched_syms
                            .iter()
                            .any(|s| s.name == sym.name && s.line == sym.line)
                        {
                            matched_syms.push(sym);
                        }
                    }
                }
            }

            // Slight preference for source implementation files over README/Cargo.toml
            if score > 0 && is_code_file(&path_lower) {
                score += 2;
            }

            if score >= 5 {
                scored.push((score, path.as_str(), entry, matched_syms));
            }
        }

        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));

        let mut lines = Vec::new();
        for (_, path, entry, matched_syms) in scored.into_iter().take(limit) {
            let anchors: Vec<String> = if !matched_syms.is_empty() {
                matched_syms
                    .into_iter()
                    .take(5)
                    .map(|s| format!("L{} {} {}", s.line, s.kind, s.name))
                    .collect()
            } else {
                entry
                    .symbols
                    .iter()
                    .take(4)
                    .map(|s| format!("L{} {} {}", s.line, s.kind, s.name))
                    .collect()
            };

            if anchors.is_empty() {
                lines.push(format!("- {path} ({} lines)", entry.line_count));
            } else {
                lines.push(format!(
                    "- {path} ({}L — {})",
                    entry.line_count,
                    anchors.join(", ")
                ));
            }
        }

        let lower_prompt = prompt.to_ascii_lowercase();
        if (lower_prompt.contains("pr")
            || lower_prompt.contains("pull request")
            || lower_prompt.contains("ci")
            || lower_prompt.contains("monitor")
            || lower_prompt.contains("merge"))
            && self
                .payload
                .skills
                .iter()
                .any(|s| s == "pr-monitor-and-update")
        {
            lines.push(
                "- .agents/skills/pr-monitor-and-update/SKILL.md (use `pr_checks` + `update_pr` to monitor CI, fix failures, and update open PRs)"
                    .to_string(),
            );
        }
        if (lower_prompt.contains("skill") || lower_prompt.contains("slash"))
            && !self.payload.skills.is_empty()
        {
            let sample: Vec<&str> = self
                .payload
                .skills
                .iter()
                .take(8)
                .map(String::as_str)
                .collect();
            lines.push(format!(
                "- .agents/skills/<name>/SKILL.md ({} local skills incl. {})",
                self.payload.skills.len(),
                sample.join(", ")
            ));
        }

        if lines.is_empty() {
            None
        } else {
            Some(lines.join("\n"))
        }
    }

    /// Persists a concise exploration finding tagged with the current `mtime` of any referenced
    /// repo files so future turns reuse it and automatically drop it once those files are edited.
    pub fn record_exploration_note(&mut self, query: &str, answer: &str) {
        let clean_q: String = query
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(100)
            .collect();
        let clean_ans: String = answer
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(4)
            .collect::<Vec<_>>()
            .join(" · ")
            .chars()
            .take(280)
            .collect();

        if clean_q.is_empty() || clean_ans.is_empty() {
            return;
        }

        let mut stamps = Vec::new();
        for (rel_path, entry) in &self.payload.files {
            if answer.contains(rel_path.as_str()) || query.contains(rel_path.as_str()) {
                stamps.push(FileStamp {
                    path: rel_path.clone(),
                    mtime_ms: entry.mtime_ms,
                    byte_len: entry.byte_len,
                });
            }
        }

        self.payload
            .notes
            .retain(|n| !n.query.eq_ignore_ascii_case(&clean_q));
        if self.payload.notes.len() >= MAX_EXPLORATION_NOTES {
            self.payload.notes.pop_front();
        }
        self.payload.notes.push_back(ExplorationNote {
            query: clean_q,
            summary: clean_ans,
            file_stamps: stamps,
        });
        self.save_quietly();
    }

    #[must_use]
    pub fn render_valid_notes(&self, max_chars: usize) -> Option<String> {
        if self.payload.notes.is_empty() {
            return None;
        }
        let mut out = String::new();
        for note in self.payload.notes.iter().rev() {
            let entry = format!("- Q: \"{}\" -> {}\n", note.query, note.summary);
            if out.len() + entry.len() > max_chars {
                break;
            }
            out.push_str(&entry);
        }
        let trimmed = out.trim_end();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    }

    #[must_use]
    pub fn files(&self) -> &BTreeMap<String, CachedFileEntry> {
        &self.payload.files
    }

    #[must_use]
    pub fn skills(&self) -> &[String] {
        &self.payload.skills
    }

    #[must_use]
    pub fn notes(&self) -> &VecDeque<ExplorationNote> {
        &self.payload.notes
    }

    #[must_use]
    pub fn ox_insights_digest(&self) -> Option<&str> {
        self.payload.ox_insights_digest.as_deref()
    }

    #[must_use]
    pub fn head_sha(&self) -> Option<&str> {
        self.payload.head_sha.as_deref()
    }

    #[must_use]
    pub fn ledger_plan_id(&self) -> Option<&str> {
        self.payload.ledger_plan_id.as_deref()
    }

    #[must_use]
    pub fn ledger_plan_url(&self) -> Option<&str> {
        self.payload.ledger_plan_url.as_deref()
    }

    #[must_use]
    pub fn content_fingerprint(&self) -> String {
        let mut hasher = Sha256::new();
        if let Some(sha) = &self.payload.head_sha {
            hasher.update(sha.as_bytes());
        }
        for (path, entry) in &self.payload.files {
            hasher.update(path.as_bytes());
            hasher.update(entry.byte_len.to_le_bytes());
            for sym in &entry.symbols {
                hasher.update(sym.name.as_bytes());
                hasher.update(sym.line.to_le_bytes());
            }
        }
        for skill in &self.payload.skills {
            hasher.update(skill.as_bytes());
        }
        for note in &self.payload.notes {
            hasher.update(note.query.as_bytes());
            hasher.update(note.summary.as_bytes());
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(24);
        for b in &digest[..12] {
            let _ = write!(hex, "{b:02x}");
        }
        hex
    }

    #[must_use]
    pub fn needs_ledger_sync(&self) -> bool {
        let cur = self.content_fingerprint();
        self.payload.last_synced_fingerprint.as_deref() != Some(cur.as_str())
    }

    pub fn record_ledger_sync(
        &mut self,
        fingerprint: String,
        plan_id: Option<String>,
        url: Option<String>,
    ) {
        self.payload.last_synced_fingerprint = Some(fingerprint);
        if plan_id.is_some() {
            self.payload.ledger_plan_id = plan_id;
        }
        if url.is_some() {
            self.payload.ledger_plan_url = url;
        }
        self.save_quietly();
    }

    #[must_use]
    pub fn status_report(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "=== devcode exploration cache ===");
        let _ = writeln!(out, "  Cache file    : {}", self.cache_path.display());
        let _ = writeln!(
            out,
            "  Indexed files : {} ({} cached hits, {} re-parsed on last check)",
            self.last_stats.total_files, self.last_stats.cache_hits, self.last_stats.reparsed_files
        );
        let _ = writeln!(out, "  Symbols       : {}", self.last_stats.total_symbols);
        let _ = writeln!(out, "  Skills found  : {}", self.payload.skills.len());
        let _ = writeln!(
            out,
            "  Saved notes   : {}/{}",
            self.payload.notes.len(),
            MAX_EXPLORATION_NOTES
        );
        if let Some(sha) = &self.payload.head_sha {
            let short: String = sha.chars().take(8).collect();
            let _ = writeln!(out, "  Insights HEAD : {short}");
        }
        if let Some(pid) = &self.payload.ledger_plan_id {
            let link = self
                .payload
                .ledger_plan_url
                .as_deref()
                .unwrap_or("(local ledger)");
            let _ = writeln!(
                out,
                "  SageOx Plan   : `repo-architecture-map` (id={pid} · {link})"
            );
            let _ = writeln!(
                out,
                "  Inspect via   : `ox plan view repo-architecture-map` or `/map sync`"
            );
        }
        out
    }

    fn save_quietly(&self) {
        let Some(parent) = self.cache_path.parent() else {
            return;
        };
        if fs::create_dir_all(parent).is_err() {
            return;
        }
        let Ok(json) = serde_json::to_string_pretty(&self.payload) else {
            return;
        };
        let tmp = self.cache_path.with_extension("json.tmp");
        if fs::write(&tmp, json).is_ok() {
            let _ = fs::rename(&tmp, &self.cache_path);
        }
    }
}

/// Resolves the current git `HEAD` commit hash directly from `.git/HEAD` in `<0.5ms` with zero subprocesses.
#[must_use]
pub fn read_git_head_sha(repo_root: &Path) -> Option<String> {
    let git_dir = repo_root.join(".git");
    let head_raw = fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let trimmed = head_raw.trim();
    if let Some(ref_rel) = trimmed.strip_prefix("ref: ") {
        let ref_path = git_dir.join(ref_rel.trim());
        if let Ok(sha) = fs::read_to_string(ref_path) {
            return Some(sha.trim().to_string());
        }
    }
    (trimmed.len() >= 7).then(|| trimmed.to_string())
}

fn discover_skill_names(repo_root: &Path) -> Vec<String> {
    let mut names = BTreeMap::new();
    for dir_rel in [".agents/skills", ".claude/skills"] {
        let base = repo_root.join(dir_rel);
        let Ok(entries) = fs::read_dir(base) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() && path.join("SKILL.md").is_file() {
                if let Some(name) = path.file_name().map(|n| n.to_string_lossy().to_string()) {
                    names.insert(name, ());
                }
            }
        }
    }
    names.into_keys().collect()
}

fn is_indexable_path(rel_path: &str) -> bool {
    let base = Path::new(rel_path)
        .file_name()
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();
    if matches!(
        base.as_ref(),
        "Makefile" | "Dockerfile" | "Cargo.toml" | "AGENTS.md" | "CLAUDE.md" | "README.md"
    ) {
        return true;
    }
    let ext = Path::new(rel_path)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "rs" | "ts" | "tsx" | "js" | "jsx" | "py" | "go" | "toml" | "yml" | "yaml" | "sh"
    )
}

fn is_code_file(lower_path: &str) -> bool {
    [".rs", ".ts", ".tsx", ".js", ".jsx", ".py", ".go"]
        .iter()
        .any(|ext| lower_path.ends_with(ext))
}

fn extract_file_symbols(rel_path: &str, content: &str) -> Vec<SymbolAnchor> {
    let ext = Path::new(rel_path)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    let mut out = Vec::new();
    for (idx, raw_line) in content.lines().enumerate() {
        if out.len() >= MAX_SYMBOLS_PER_FILE {
            break;
        }
        let line_no = idx + 1;
        let trimmed = raw_line.trim_start();
        // Only capture top-level or lightly-indented declarations
        let indent = raw_line.len().saturating_sub(trimmed.len());
        if indent > 4 || trimmed.starts_with("//") || trimmed.starts_with('#') {
            continue;
        }

        let parsed = match ext.as_str() {
            "rs" => parse_rust_symbol(trimmed),
            "ts" | "tsx" | "js" | "jsx" => parse_ts_symbol(trimmed),
            "py" => parse_py_symbol(trimmed),
            "go" => parse_go_symbol(trimmed),
            _ => None,
        };

        if let Some((kind, name)) = parsed {
            if !out.iter().any(|s: &SymbolAnchor| s.name == name) {
                out.push(SymbolAnchor {
                    kind: kind.to_string(),
                    name,
                    line: line_no,
                });
            }
        }
    }
    out
}

fn parse_rust_symbol(trimmed: &str) -> Option<(&'static str, String)> {
    let rest = trimmed
        .strip_prefix("pub(crate) ")
        .or_else(|| trimmed.strip_prefix("pub(super) "))
        .or_else(|| trimmed.strip_prefix("pub "))
        .unwrap_or(trimmed);
    let rest = rest.strip_prefix("async ").unwrap_or(rest);

    for (kw, kind) in [
        ("struct ", "struct"),
        ("enum ", "enum"),
        ("trait ", "trait"),
        ("fn ", "fn"),
        ("const ", "const"),
        ("type ", "type"),
    ] {
        if let Some(after) = rest.strip_prefix(kw) {
            let ident = take_ident(after)?;
            if ident != "new" && ident != "default" && ident != "fmt" && ident != "drop" {
                return Some((kind, ident));
            }
        }
    }
    None
}

fn parse_ts_symbol(trimmed: &str) -> Option<(&'static str, String)> {
    let rest = trimmed.strip_prefix("export ").unwrap_or(trimmed);
    let rest = rest.strip_prefix("default ").unwrap_or(rest);
    let rest = rest.strip_prefix("async ").unwrap_or(rest);

    for (kw, kind) in [
        ("function ", "fn"),
        ("class ", "class"),
        ("interface ", "interface"),
        ("type ", "type"),
        ("const ", "const"),
    ] {
        if let Some(after) = rest.strip_prefix(kw) {
            return Some((kind, take_ident(after)?));
        }
    }
    None
}

fn parse_py_symbol(trimmed: &str) -> Option<(&'static str, String)> {
    let rest = trimmed.strip_prefix("async ").unwrap_or(trimmed);
    for (kw, kind) in [("class ", "class"), ("def ", "def")] {
        if let Some(after) = rest.strip_prefix(kw) {
            let ident = take_ident(after)?;
            if !ident.starts_with('_') {
                return Some((kind, ident));
            }
        }
    }
    None
}

fn parse_go_symbol(trimmed: &str) -> Option<(&'static str, String)> {
    if let Some(after) = trimmed.strip_prefix("type ") {
        return Some(("type", take_ident(after)?));
    }
    if let Some(after) = trimmed.strip_prefix("func ") {
        let after = if after.starts_with('(') {
            after.split_once(')')?.1.trim_start()
        } else {
            after
        };
        return Some(("func", take_ident(after)?));
    }
    None
}

fn take_ident(s: &str) -> Option<String> {
    let ident: String = s
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    (ident.len() >= 2).then_some(ident)
}

fn extract_query_terms(prompt: &str) -> Vec<String> {
    const STOPWORDS: &[&str] = &[
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "into",
        "have",
        "has",
        "had",
        "should",
        "would",
        "could",
        "need",
        "needs",
        "want",
        "please",
        "make",
        "add",
        "update",
        "fix",
        "build",
        "create",
        "feature",
        "user",
        "users",
        "when",
        "where",
        "what",
        "how",
        "does",
        "work",
        "works",
        "like",
        "similar",
        "everything",
        "some",
        "also",
        "look",
        "involve",
        "appear",
        "claude",
        "code",
        "devcode",
        "file",
        "files",
        "repo",
        "rust",
    ];

    let mut seen = HashSet::new();
    let mut terms = Vec::new();

    if prompt.contains(" / ") || prompt.contains("\"/") || prompt.starts_with('/') {
        for syn in ["slash", "command", "composer", "dock"] {
            if seen.insert(syn.to_string()) {
                terms.push(syn.to_string());
            }
        }
    }

    for raw_tok in prompt.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let lower = raw_tok.trim_matches('_').to_ascii_lowercase();
        if lower.len() < 3 || STOPWORDS.contains(&lower.as_str()) {
            continue;
        }
        if seen.insert(lower.clone()) {
            terms.push(lower.clone());
        }
        // Expand domain cues for UI/autocomplete/menu queries
        match lower.as_str() {
            "autocomplete" | "complete" | "completion" | "commands" | "command" => {
                for syn in ["composer", "slash", "complete"] {
                    if seen.insert(syn.to_string()) {
                        terms.push(syn.to_string());
                    }
                }
            }
            "menu" | "click" | "typing" | "input" | "interrupt" | "queue" => {
                for syn in ["dock", "composer"] {
                    if seen.insert(syn.to_string()) {
                        terms.push(syn.to_string());
                    }
                }
            }
            _ => {}
        }
    }

    terms
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_cache_reuses_unchanged_files_and_invalidates_stale_notes() {
        let tmp = std::env::temp_dir().join(format!("devcode-repocache-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::create_dir_all(tmp.join(".agents/skills/ox-cli-plan")).unwrap();

        fs::write(
            tmp.join("src/composer.rs"),
            "const SLASH_COMMANDS: [&str; 2] = [\"/help\", \"/quit\"];\npub struct LineComposer {}\npub fn complete_tab() {}\n",
        )
        .unwrap();
        fs::write(tmp.join(".agents/skills/ox-cli-plan/SKILL.md"), "# Skill\n").unwrap();

        let cache_file = tmp.join("cache.json");
        let mut cache = RepoExplorationCache::load_or_refresh_at(&tmp, cache_file.clone());
        assert_eq!(cache.last_stats.total_files, 1);
        assert_eq!(cache.last_stats.reparsed_files, 1);
        assert_eq!(cache.last_stats.cache_hits, 0);

        let map = cache.render_compact_repo_map(2_000);
        assert!(map.contains("composer.rs"));
        assert!(map.contains("SLASH_COMMANDS:L1"));
        assert!(map.contains("LineComposer:L2"));
        assert!(map.contains("ox-cli-plan"));

        let targets = cache
            .match_relevant_targets(
                "add auto complete for / commands and skills with a clickable menu",
                4,
            )
            .unwrap();
        assert!(targets.contains("src/composer.rs"));
        assert!(targets.contains("SLASH_COMMANDS"));
        assert!(targets.contains(".agents/skills/"));

        cache.record_exploration_note(
            "Where are slash commands?",
            "Defined in src/composer.rs via SLASH_COMMANDS.",
        );
        assert!(cache.render_valid_notes(500).is_some());

        // Second refresh with unchanged mtime/size should be 100% cache hit!
        let stats2 = cache.refresh_incremental();
        assert_eq!(stats2.cache_hits, 1);
        assert_eq!(stats2.reparsed_files, 0);
        assert!(cache.render_valid_notes(500).is_some());

        // Modifying byte length invalidates both the file entry AND the note referencing it
        fs::write(
            tmp.join("src/composer.rs"),
            "const SLASH_COMMANDS: [&str; 3] = [\"/help\", \"/quit\", \"/map\"];\npub struct LineComposer {}\n",
        )
        .unwrap();
        let stats3 = cache.refresh_incremental();
        assert_eq!(stats3.reparsed_files, 1);
        assert!(cache.render_valid_notes(500).is_none());

        let _ = fs::remove_dir_all(&tmp);
    }
}
