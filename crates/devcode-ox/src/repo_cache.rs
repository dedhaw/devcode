use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use devcode_core::config::DevcodeConfig;
use ignore::WalkBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const CACHE_SCHEMA_VERSION: u32 = 3;
const MAX_INDEXED_FILE_BYTES: u64 = 256 * 1024;
const MAX_SYMBOLS_PER_FILE: usize = 12;
const MAX_EXPLORATION_NOTES: usize = 8;
/// Upper bound on indexed files so a huge monorepo cannot make every refresh unbounded.
const MAX_INDEXED_FILES: usize = 20_000;
/// A full walk cheaper than this is never throttled (small repos stay exact).
const WALK_THROTTLE_MIN_COST: Duration = Duration::from_millis(50);
/// An expensive walk is not repeated until `cost * WALK_THROTTLE_FACTOR` has passed.
const WALK_THROTTLE_FACTOR: u32 = 10;
const WALK_THROTTLE_MAX: Duration = Duration::from_secs(30);
const STALE_CACHE_FILE_AGE: Duration = Duration::from_secs(14 * 24 * 60 * 60);
const EXCLUDED_DIR_NAMES: &[&str] = &[
    ".git",
    "target",
    ".refs",
    "node_modules",
    ".claw",
    ".sageox",
    ".devin",
    ".venv",
    "dist",
    "build",
    ".next",
];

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
    /// Content identity, so a cache shared between worktrees (same bytes, new mtimes)
    /// can still validate exploration notes. `0` = unknown.
    #[serde(default)]
    pub content_hash: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileStamp {
    pub path: String,
    pub mtime_ms: u64,
    pub byte_len: u64,
    #[serde(default)]
    pub content_hash: u64,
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
    /// The walk stopped at the indexed-file cap; the map covers only part of the tree.
    pub truncated: bool,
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

/// The fields every session on one repository shares through the cache file. `files` and
/// `skills` describe a single checkout and are not merged.
#[derive(Debug, Clone, Default, Deserialize)]
struct SharedCacheFields {
    #[serde(default)]
    version: u32,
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
    notes: VecDeque<ExplorationNote>,
}

impl SharedCacheFields {
    fn of(payload: &DiskCachePayload) -> Self {
        Self {
            version: payload.version,
            head_sha: payload.head_sha.clone(),
            ox_insights_digest: payload.ox_insights_digest.clone(),
            last_synced_fingerprint: payload.last_synced_fingerprint.clone(),
            ledger_plan_id: payload.ledger_plan_id.clone(),
            ledger_plan_url: payload.ledger_plan_url.clone(),
            notes: VecDeque::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RepoExplorationCache {
    repo_root: PathBuf,
    cache_path: PathBuf,
    payload: DiskCachePayload,
    /// Shared scalar fields as last read from or written to the cache file, so a save can
    /// tell what this session changed from what another session wrote meanwhile.
    disk_base: SharedCacheFields,
    pub last_stats: RefreshStats,
    last_walk_finished: Option<Instant>,
    last_walk_cost: Duration,
}

impl RepoExplorationCache {
    /// Cache file for a checkout. Linked git worktrees (devcode's per-session
    /// `.devcode/worktrees/devcode-<id>`) resolve to their origin repository, so notes, the
    /// insights digest and the ledger plan id are shared instead of starting cold each session.
    #[must_use]
    pub fn cache_file_for_repo(repo_root: &Path) -> PathBuf {
        let key_root = origin_repo_root(repo_root).unwrap_or_else(|| repo_root.to_path_buf());
        let canonical = key_root.canonicalize().unwrap_or(key_root);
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
        remove_stale_cache_files(&cache_path);
        Self::load_or_refresh_at(repo_root, cache_path)
    }

    /// [`Self::load_or_refresh`] on the blocking pool, so a cold index of a large tree does
    /// not stall the async runtime.
    pub async fn load_or_refresh_async(repo_root: &Path) -> Self {
        let root = repo_root.to_path_buf();
        match tokio::task::spawn_blocking(move || Self::load_or_refresh(&root)).await {
            Ok(cache) => cache,
            Err(_) => Self::load_or_refresh(repo_root),
        }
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
            disk_base: SharedCacheFields::of(&payload),
            payload,
            last_stats: RefreshStats::default(),
            last_walk_finished: None,
            last_walk_cost: Duration::ZERO,
        };
        let _ = instance.refresh_forced();
        instance
    }

    /// Re-walks workspace metadata (`mtime` + `len`), reusing unchanged file symbol entries
    /// without reading file contents and pruning any stale exploration notes.
    ///
    /// The walk is O(files in the tree). When the previous walk was expensive it is not
    /// repeated until ten times its cost has passed (at most 30s), so calling this after
    /// every tool step cannot dominate a turn; use [`Self::refresh_paths`] for files a tool
    /// just touched and [`Self::refresh_forced`] to bypass the throttle.
    pub fn refresh_incremental(&mut self) -> RefreshStats {
        if self.walk_is_throttled() {
            return self.last_stats;
        }
        self.refresh_forced()
    }

    /// [`Self::refresh_incremental`] on the blocking pool. Cancel-safe: if the returned
    /// future is dropped the cache keeps its previous state.
    pub async fn refresh_incremental_async(&mut self) -> RefreshStats {
        if self.walk_is_throttled() {
            return self.last_stats;
        }
        let mut working = self.clone();
        let refreshed = tokio::task::spawn_blocking(move || {
            let _ = working.refresh_forced();
            working
        })
        .await;
        if let Ok(next) = refreshed {
            *self = next;
        }
        self.last_stats
    }

    fn walk_is_throttled(&self) -> bool {
        if self.last_walk_cost < WALK_THROTTLE_MIN_COST {
            return false;
        }
        let window = (self.last_walk_cost * WALK_THROTTLE_FACTOR).min(WALK_THROTTLE_MAX);
        self.last_walk_finished
            .is_some_and(|done| done.elapsed() < window)
    }

    /// Full tree walk regardless of how recently the last one ran.
    pub fn refresh_forced(&mut self) -> RefreshStats {
        let started = Instant::now();
        let mut next_files: BTreeMap<String, CachedFileEntry> = BTreeMap::new();
        let mut stats = RefreshStats::default();
        let mut dirty = false;

        let walker = WalkBuilder::new(&self.repo_root)
            .hidden(false)
            .git_ignore(true)
            .sort_by_file_name(std::cmp::Ord::cmp)
            .filter_entry(|entry| {
                // Depth 0 is the workspace root itself; never judge it by its own name.
                if entry.depth() == 0 {
                    return true;
                }
                let name = entry.file_name().to_string_lossy();
                if EXCLUDED_DIR_NAMES.contains(&name.as_ref()) {
                    return false;
                }
                // Prune dot-directories here instead of descending and discarding every file.
                let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
                !(is_dir && name.starts_with('.') && !(entry.depth() == 1 && name == ".github"))
            })
            .build();

        for entry in walker.flatten() {
            if !entry.file_type().is_some_and(|ft| ft.is_file()) {
                continue;
            }
            let path = entry.path();
            let Ok(rel) = path.strip_prefix(&self.repo_root) else {
                continue;
            };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            if !is_index_candidate(&rel_str) {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let byte_len = meta.len();
            if byte_len > MAX_INDEXED_FILE_BYTES {
                continue;
            }
            if next_files.len() >= MAX_INDEXED_FILES {
                stats.truncated = true;
                break;
            }
            let mtime_ms = mtime_millis(&meta);

            if let Some(prev) = self.payload.files.get(&rel_str) {
                if prev.mtime_ms == mtime_ms && prev.byte_len == byte_len {
                    stats.total_files += 1;
                    stats.cache_hits += 1;
                    stats.total_symbols += prev.symbols.len();
                    next_files.insert(rel_str, prev.clone());
                    continue;
                }
            }

            let Some(parsed) = parse_file_entry(path, &rel_str, mtime_ms, byte_len) else {
                continue;
            };
            stats.total_files += 1;
            stats.reparsed_files += 1;
            stats.total_symbols += parsed.symbols.len();
            dirty = true;
            next_files.insert(rel_str, parsed);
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

        if self.prune_stale_notes() {
            dirty = true;
        }

        self.last_stats = stats;
        if dirty {
            self.save_quietly();
        }
        self.last_walk_cost = started.elapsed();
        self.last_walk_finished = Some(Instant::now());
        stats
    }

    /// Re-stats only the given files (absolute, or relative to the workspace root) after a
    /// tool edited or created them. O(paths), unlike the full walk.
    pub fn refresh_paths<P: AsRef<Path>>(&mut self, paths: &[P]) -> RefreshStats {
        let mut dirty = false;
        let mut reparsed = 0usize;
        let canonical_root = self.repo_root.canonicalize().ok();

        for raw_path in paths {
            let raw_path = raw_path.as_ref();
            let abs = if raw_path.is_absolute() {
                raw_path.to_path_buf()
            } else {
                self.repo_root.join(raw_path)
            };
            let rel = abs
                .strip_prefix(&self.repo_root)
                .ok()
                .map(Path::to_path_buf)
                .or_else(|| {
                    let root = canonical_root.as_ref()?;
                    let canon = abs.canonicalize().ok()?;
                    canon.strip_prefix(root).ok().map(Path::to_path_buf)
                });
            let Some(rel) = rel else {
                continue;
            };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            // Same directory pruning as the full walk's `filter_entry`.
            let dir_count = rel_str.split('/').count().saturating_sub(1);
            let pruned_dir = rel_str
                .split('/')
                .take(dir_count)
                .enumerate()
                .any(|(depth, part)| {
                    part == ".."
                        || EXCLUDED_DIR_NAMES.contains(&part)
                        || (part.starts_with('.') && !(depth == 0 && part == ".github"))
                });

            let current = (!pruned_dir && is_index_candidate(&rel_str))
                .then(|| fs::metadata(&abs).ok())
                .flatten()
                .filter(|meta| meta.is_file() && meta.len() <= MAX_INDEXED_FILE_BYTES);

            let Some(meta) = current else {
                if self.payload.files.remove(&rel_str).is_some() {
                    dirty = true;
                }
                continue;
            };
            let (mtime_ms, byte_len) = (mtime_millis(&meta), meta.len());
            if self
                .payload
                .files
                .get(&rel_str)
                .is_some_and(|prev| prev.mtime_ms == mtime_ms && prev.byte_len == byte_len)
            {
                continue;
            }
            if !self.payload.files.contains_key(&rel_str)
                && self.payload.files.len() >= MAX_INDEXED_FILES
            {
                continue;
            }
            if let Some(parsed) = parse_file_entry(&abs, &rel_str, mtime_ms, byte_len) {
                self.payload.files.insert(rel_str, parsed);
                reparsed += 1;
                dirty = true;
            }
        }

        if self.prune_stale_notes() {
            dirty = true;
        }
        let total_files = self.payload.files.len();
        self.last_stats = RefreshStats {
            total_files,
            cache_hits: total_files.saturating_sub(reparsed),
            reparsed_files: reparsed,
            total_symbols: self.payload.files.values().map(|e| e.symbols.len()).sum(),
            truncated: self.last_stats.truncated,
        };
        if dirty {
            self.save_quietly();
        }
        self.last_stats
    }

    /// Drops notes whose referenced files changed. A note with no file stamp can never be
    /// invalidated, so it is not kept either.
    fn prune_stale_notes(&mut self) -> bool {
        let before = self.payload.notes.len();
        let files_ref = &self.payload.files;
        self.payload.notes.retain(|note| {
            !note.file_stamps.is_empty()
                && note.file_stamps.iter().all(|stamp| {
                    files_ref.get(&stamp.path).is_some_and(|entry| {
                        (entry.mtime_ms == stamp.mtime_ms && entry.byte_len == stamp.byte_len)
                            || (stamp.content_hash != 0 && entry.content_hash == stamp.content_hash)
                    })
                })
        });
        self.payload.notes.len() != before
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
    ///
    /// When the full per-file listing does not fit `max_chars`, every directory is still
    /// listed (one summary line each, deep paths collapsed) and the remaining budget goes to
    /// per-file detail for the directories holding the most source files.
    #[must_use]
    pub fn render_compact_repo_map(&self, max_chars: usize) -> String {
        let mut by_dir: BTreeMap<&str, Vec<(&str, &CachedFileEntry)>> = BTreeMap::new();
        for (rel_path, entry) in &self.payload.files {
            let (dir, base) = match rel_path.rfind('/') {
                Some(idx) => (&rel_path[..=idx], &rel_path[idx + 1..]),
                None => ("./", rel_path.as_str()),
            };
            by_dir.entry(dir).or_default().push((base, entry));
        }

        let capped = if self.last_stats.truncated {
            ", index capped"
        } else {
            ""
        };
        let counts = format!(
            "{} indexed, {} symbols{capped}",
            self.payload.files.len(),
            self.last_stats.total_symbols
        );
        let skills_line = self.render_skills_line();
        let skills_reserve = skills_line.as_ref().map_or(0, |l| l.len() + 1);

        let mut full = String::new();
        for (dir, items) in &by_dir {
            if full.len() > max_chars {
                break;
            }
            let _ = writeln!(full, "{dir}");
            for (base, entry) in items {
                push_file_line(&mut full, base, entry, 6);
            }
        }

        let mut out = String::new();
        if counts.len() + 20 + full.len() + skills_reserve <= max_chars {
            let _ = writeln!(out, "Workspace files ({counts}):");
            out.push_str(&full);
        } else {
            let budget = max_chars.saturating_sub(skills_reserve + 160);
            let summary = summarize_directories(&by_dir, budget * 60 / 100);

            // Spend what is left on the directories with the most source files.
            let mut ranked: Vec<(&str, usize)> = by_dir
                .iter()
                .map(|(dir, items)| {
                    let code = items
                        .iter()
                        .filter(|(base, _)| is_code_file(&base.to_ascii_lowercase()))
                        .count();
                    (*dir, code)
                })
                .collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

            let mut detail = String::new();
            let mut detailed_dirs = 0usize;
            for (dir, _) in ranked {
                let remaining = budget.saturating_sub(summary.len() + detail.len());
                if remaining < 80 {
                    break;
                }
                let Some(items) = by_dir.get(dir) else {
                    continue;
                };
                let mut block = format!("{dir}\n");
                let mut shown = 0usize;
                for (base, entry) in items {
                    let mut line = String::new();
                    push_file_line(&mut line, base, entry, 4);
                    if block.len() + line.len() + 28 > remaining {
                        break;
                    }
                    block.push_str(&line);
                    shown += 1;
                }
                if shown == 0 {
                    continue;
                }
                if shown < items.len() {
                    let _ = writeln!(block, "  ... (+{} more files)", items.len() - shown);
                }
                detail.push_str(&block);
                detailed_dirs += 1;
            }

            let _ = writeln!(
                out,
                "Workspace files ({counts}; all {} directories summarized, {detailed_dirs} detailed):",
                by_dir.len()
            );
            let _ = writeln!(out, "Directories (files, lines):");
            out.push_str(&summary);
            if detailed_dirs > 0 {
                let _ = writeln!(out, "Key files (largest source directories):");
                out.push_str(&detail);
            }
        }

        if let Some(line) = skills_line {
            if out.len() + line.len() < max_chars {
                let _ = writeln!(out, "{line}");
            }
        }

        out.trim_end().to_string()
    }

    fn render_skills_line(&self) -> Option<String> {
        if self.payload.skills.is_empty() {
            return None;
        }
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
        Some(format!(
            ".agents/skills/ ({} skills: {}{suffix})",
            self.payload.skills.len(),
            preview.join(", ")
        ))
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

        // Whole-token cues: a substring test fires on "improve", "prompt", "specific", ...
        let lower_prompt = prompt.to_ascii_lowercase();
        let tokens: HashSet<&str> = lower_prompt
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty())
            .collect();
        let has_token = |cues: &[&str]| cues.iter().any(|cue| tokens.contains(cue));
        if (has_token(&[
            "pr",
            "prs",
            "ci",
            "merge",
            "merged",
            "merging",
            "monitor",
            "monitoring",
        ]) || lower_prompt.contains("pull request"))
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
        if has_token(&["skill", "skills", "slash"]) && !self.payload.skills.is_empty() {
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
    /// Findings that name no indexed file are not stored.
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
                    content_hash: entry.content_hash,
                });
            }
        }
        // Without a referenced file there is nothing that could ever invalidate the note.
        if stamps.is_empty() {
            return;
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

    /// Folds in what another session sharing this cache file wrote since this one last read
    /// it. A scalar this session changed wins, otherwise the on-disk value is adopted.
    /// Returns the notes to write: this session's, preceded by on-disk notes it does not
    /// hold. Those may be stale against this checkout yet valid in the other worktree, so
    /// they stay on disk without entering memory.
    fn merge_shared_from_disk(&mut self) -> VecDeque<ExplorationNote> {
        let disk = fs::read_to_string(&self.cache_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<SharedCacheFields>(&raw).ok())
            .filter(|d| d.version == CACHE_SCHEMA_VERSION);
        let Some(disk) = disk else {
            return self.payload.notes.clone();
        };

        let (payload, base) = (&mut self.payload, &self.disk_base);
        if payload.head_sha == base.head_sha
            && payload.ox_insights_digest == base.ox_insights_digest
        {
            payload.head_sha = disk.head_sha;
            payload.ox_insights_digest = disk.ox_insights_digest;
        }
        if payload.last_synced_fingerprint == base.last_synced_fingerprint {
            payload.last_synced_fingerprint = disk.last_synced_fingerprint;
        }
        if payload.ledger_plan_id == base.ledger_plan_id {
            payload.ledger_plan_id = disk.ledger_plan_id;
        }
        if payload.ledger_plan_url == base.ledger_plan_url {
            payload.ledger_plan_url = disk.ledger_plan_url;
        }

        let mut merged: VecDeque<ExplorationNote> = disk
            .notes
            .into_iter()
            .filter(|theirs| {
                !payload
                    .notes
                    .iter()
                    .any(|ours| ours.query.eq_ignore_ascii_case(&theirs.query))
            })
            .collect();
        merged.extend(payload.notes.iter().cloned());
        while merged.len() > MAX_EXPLORATION_NOTES {
            merged.pop_front();
        }
        merged
    }

    fn save_quietly(&mut self) {
        let Some(parent) = self.cache_path.parent() else {
            return;
        };
        if fs::create_dir_all(parent).is_err() {
            return;
        }
        let merged_notes = self.merge_shared_from_disk();
        let own_notes = std::mem::replace(&mut self.payload.notes, merged_notes);
        let json = serde_json::to_string(&self.payload);
        self.payload.notes = own_notes;
        self.disk_base = SharedCacheFields::of(&self.payload);
        let Ok(json) = json else {
            return;
        };
        // Per-process temp name: sessions sharing one cache must not rename each other's
        // half-written file.
        let tmp = self
            .cache_path
            .with_extension(format!("json.{}.tmp", std::process::id()));
        if fs::write(&tmp, json).is_ok() && fs::rename(&tmp, &self.cache_path).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }
}

fn push_file_line(out: &mut String, base: &str, entry: &CachedFileEntry, max_symbols: usize) {
    if entry.symbols.is_empty() {
        let _ = writeln!(out, "  {base} ({}L)", entry.line_count);
    } else {
        let syms: Vec<String> = entry
            .symbols
            .iter()
            .take(max_symbols)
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

/// One line per directory (`dir/ (files, lines)`). When that exceeds `budget`, deep paths
/// are collapsed into their ancestors until it fits, so the whole tree stays visible.
fn summarize_directories(
    by_dir: &BTreeMap<&str, Vec<(&str, &CachedFileEntry)>>,
    budget: usize,
) -> String {
    let max_depth = by_dir
        .keys()
        .map(|dir| dir.matches('/').count())
        .max()
        .unwrap_or(1);

    let render = |depth: usize| {
        let mut groups: BTreeMap<&str, (usize, usize, usize)> = BTreeMap::new();
        for (dir, items) in by_dir {
            let cut = dir
                .match_indices('/')
                .nth(depth.saturating_sub(1))
                .map_or(dir.len(), |(idx, _)| idx + 1);
            let group = groups.entry(&dir[..cut]).or_default();
            group.0 += items.len();
            group.1 += items.iter().map(|(_, e)| e.line_count).sum::<usize>();
            group.2 += 1;
        }
        let mut lines = Vec::with_capacity(groups.len());
        for (prefix, (files, line_total, dirs)) in groups {
            if dirs > 1 {
                lines.push(format!(
                    "  {prefix} ({files} files, {line_total}L, {dirs} dirs)"
                ));
            } else {
                lines.push(format!("  {prefix} ({files} files, {line_total}L)"));
            }
        }
        lines
    };

    let mut lines = render(max_depth);
    let mut depth = max_depth;
    while depth > 1 && lines.iter().map(|l| l.len() + 1).sum::<usize>() + 32 > budget {
        depth -= 1;
        lines = render(depth);
    }

    let mut out = String::new();
    for (idx, line) in lines.iter().enumerate() {
        if out.len() + line.len() + 32 > budget && idx > 0 {
            let _ = writeln!(out, "  ... (+{} more directories)", lines.len() - idx);
            break;
        }
        let _ = writeln!(out, "{line}");
    }
    out
}

fn mtime_millis(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn parse_file_entry(
    path: &Path,
    rel_str: &str,
    mtime_ms: u64,
    byte_len: u64,
) -> Option<CachedFileEntry> {
    let raw = fs::read_to_string(path).ok()?;
    let digest = Sha256::digest(raw.as_bytes());
    let mut first = [0u8; 8];
    first.copy_from_slice(&digest[..8]);
    Some(CachedFileEntry {
        mtime_ms,
        byte_len,
        line_count: raw.lines().count(),
        symbols: extract_file_symbols(rel_str, &raw),
        content_hash: u64::from_le_bytes(first).max(1),
    })
}

/// File-level eligibility shared by the full walk and `refresh_paths`.
fn is_index_candidate(rel_str: &str) -> bool {
    let file_name = rel_str.rsplit('/').next().unwrap_or(rel_str);
    if matches!(
        file_name,
        "Cargo.lock" | "package-lock.json" | "pnpm-lock.yaml" | "yarn.lock" | ".DS_Store"
    ) {
        return false;
    }
    // Hidden top-level entries are skipped, except `.github/`.
    if rel_str.starts_with('.') && !rel_str.starts_with(".github/") {
        return false;
    }
    is_indexable_path(rel_str)
}

/// Deletes cache and temp files in the cache directory that nothing has written for two
/// weeks (one used to be left behind per worktree session). Never touches `keep`.
fn remove_stale_cache_files(keep: &Path) {
    let Some(dir) = keep.parent() else {
        return;
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let path = entry.path();
        if path == keep {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !(name.ends_with(".json") || name.ends_with(".tmp")) {
            continue;
        }
        let stale = entry
            .metadata()
            .ok()
            .filter(fs::Metadata::is_file)
            .and_then(|meta| meta.modified().ok())
            .and_then(|modified| now.duration_since(modified).ok())
            .is_some_and(|age| age > STALE_CACHE_FILE_AGE);
        if stale {
            let _ = fs::remove_file(path);
        }
    }
}

struct GitDirs {
    /// This checkout's git dir (`.git/`, or `<common>/worktrees/<name>` for a linked worktree).
    git_dir: PathBuf,
    /// The repository-wide git dir holding shared refs and `packed-refs`.
    common_dir: PathBuf,
}

fn resolve_git_dirs(repo_root: &Path) -> Option<GitDirs> {
    let dot_git = repo_root.join(".git");
    let git_dir = if dot_git.is_dir() {
        dot_git
    } else {
        // Linked worktrees and submodules have a `.git` file: `gitdir: <path>`.
        let raw = fs::read_to_string(&dot_git).ok()?;
        let target = raw.lines().find_map(|l| l.strip_prefix("gitdir:"))?.trim();
        let target = PathBuf::from(target);
        if target.is_absolute() {
            target
        } else {
            repo_root.join(target)
        }
    };
    let common_dir = fs::read_to_string(git_dir.join("commondir"))
        .ok()
        .map(|raw| {
            let rel = PathBuf::from(raw.trim());
            if rel.is_absolute() {
                rel
            } else {
                git_dir.join(rel)
            }
        })
        .unwrap_or_else(|| git_dir.clone());
    Some(GitDirs {
        git_dir,
        common_dir,
    })
}

/// For a linked worktree, the root of the repository it was created from.
fn origin_repo_root(repo_root: &Path) -> Option<PathBuf> {
    let dirs = resolve_git_dirs(repo_root)?;
    if dirs.common_dir == dirs.git_dir {
        return None;
    }
    let common = dirs.common_dir.canonicalize().ok()?;
    (common.file_name()? == ".git")
        .then(|| common.parent().map(Path::to_path_buf))
        .flatten()
}

fn as_git_sha(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    (matches!(trimmed.len(), 40 | 64) && trimmed.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| trimmed.to_ascii_lowercase())
}

/// Resolves the current git `HEAD` commit hash directly from `.git/HEAD` in `<0.5ms` with zero subprocesses.
#[must_use]
pub fn read_git_head_sha(repo_root: &Path) -> Option<String> {
    let dirs = resolve_git_dirs(repo_root)?;
    let head_raw = fs::read_to_string(dirs.git_dir.join("HEAD")).ok()?;
    let trimmed = head_raw.trim();
    let Some(ref_name) = trimmed.strip_prefix("ref:").map(str::trim) else {
        return as_git_sha(trimmed);
    };
    for base in [&dirs.git_dir, &dirs.common_dir] {
        if let Some(sha) = fs::read_to_string(base.join(ref_name))
            .ok()
            .and_then(|raw| as_git_sha(&raw))
        {
            return Some(sha);
        }
    }
    // After `git gc` / `git pack-refs` the branch only exists in `packed-refs`.
    let packed = fs::read_to_string(dirs.common_dir.join("packed-refs")).ok()?;
    packed.lines().find_map(|line| {
        let (sha, name) = line.split_once(' ')?;
        (name.trim() == ref_name).then(|| as_git_sha(sha)).flatten()
    })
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

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("devcode-rc-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    const SHA_A: &str = "0123456789abcdef0123456789abcdef01234567";
    const SHA_B: &str = "89abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn head_sha_resolves_packed_refs_and_never_returns_the_ref_line() {
        let tmp = scratch("packed");
        fs::create_dir_all(tmp.join(".git")).unwrap();
        fs::write(tmp.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        assert_eq!(read_git_head_sha(&tmp), None);

        fs::write(
            tmp.join(".git/packed-refs"),
            format!("# pack-refs with: peeled fully-peeled sorted\n{SHA_B} refs/heads/other\n{SHA_A} refs/heads/main\n"),
        )
        .unwrap();
        assert_eq!(read_git_head_sha(&tmp).as_deref(), Some(SHA_A));

        // A loose ref wins over the packed one.
        fs::create_dir_all(tmp.join(".git/refs/heads")).unwrap();
        fs::write(tmp.join(".git/refs/heads/main"), format!("{SHA_B}\n")).unwrap();
        assert_eq!(read_git_head_sha(&tmp).as_deref(), Some(SHA_B));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn linked_worktree_resolves_head_and_shares_the_origin_cache_key() {
        let tmp = scratch("worktree");
        let origin = tmp.join("origin");
        let wt = origin.join(".devcode/worktrees/devcode-abc");
        let wt_git = origin.join(".git/worktrees/devcode-abc");
        fs::create_dir_all(&wt).unwrap();
        fs::create_dir_all(&wt_git).unwrap();
        fs::create_dir_all(origin.join(".git/refs/heads")).unwrap();
        fs::write(origin.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(origin.join(".git/refs/heads/main"), format!("{SHA_A}\n")).unwrap();
        fs::write(origin.join(".git/refs/heads/session"), format!("{SHA_B}\n")).unwrap();
        fs::write(wt.join(".git"), format!("gitdir: {}\n", wt_git.display())).unwrap();
        fs::write(wt_git.join("HEAD"), "ref: refs/heads/session\n").unwrap();
        fs::write(wt_git.join("commondir"), "../..\n").unwrap();

        assert_eq!(read_git_head_sha(&wt).as_deref(), Some(SHA_B));
        assert_eq!(read_git_head_sha(&origin).as_deref(), Some(SHA_A));
        assert_eq!(
            RepoExplorationCache::cache_file_for_repo(&wt),
            RepoExplorationCache::cache_file_for_repo(&origin)
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn walk_prunes_dot_directories_and_ignores_the_root_directory_name() {
        // The workspace root is itself called `build`, an excluded directory name.
        let tmp = scratch("prune").join("build");
        for dir in ["src/.hidden", ".cargo", ".github/workflows", "target/debug"] {
            fs::create_dir_all(tmp.join(dir)).unwrap();
        }
        fs::write(tmp.join("src/a.rs"), "pub fn alpha_one() {}\n").unwrap();
        fs::write(tmp.join("src/.hidden/b.rs"), "pub fn hidden_fn() {}\n").unwrap();
        fs::write(tmp.join(".cargo/c.rs"), "pub fn cargo_fn() {}\n").unwrap();
        fs::write(tmp.join("target/debug/d.rs"), "pub fn built_fn() {}\n").unwrap();
        fs::write(tmp.join(".github/workflows/ci.yml"), "name: ci\n").unwrap();

        let cache = RepoExplorationCache::load_or_refresh_at(&tmp, tmp.join("cache.json"));
        let indexed: Vec<&str> = cache.files().keys().map(String::as_str).collect();
        assert_eq!(indexed, vec![".github/workflows/ci.yml", "src/a.rs"]);
        let _ = fs::remove_dir_all(tmp.parent().unwrap());
    }

    #[test]
    fn refresh_paths_updates_only_touched_files_and_invalidates_their_notes() {
        let tmp = scratch("paths");
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::write(tmp.join("src/a.rs"), "pub fn alpha_one() {}\n").unwrap();
        fs::write(tmp.join("src/b.rs"), "pub fn beta_one() {}\n").unwrap();
        let mut cache = RepoExplorationCache::load_or_refresh_at(&tmp, tmp.join("cache.json"));
        cache.record_exploration_note("where is alpha?", "It lives in src/a.rs.");
        cache.record_exploration_note("where is beta?", "It lives in src/b.rs.");
        assert_eq!(cache.notes().len(), 2);

        fs::write(tmp.join("src/a.rs"), "pub fn alpha_two_renamed() {}\n").unwrap();
        fs::write(tmp.join("src/new.rs"), "pub fn brand_new() {}\n").unwrap();
        fs::write(tmp.join("src/.hidden.rs"), "pub fn nope() {}\n").unwrap();
        let stats = cache.refresh_paths(&[
            tmp.join("src/a.rs"),
            PathBuf::from("src/new.rs"),
            PathBuf::from("node_modules/x.js"),
            PathBuf::from("../outside.rs"),
        ]);
        assert_eq!(stats.reparsed_files, 2);
        assert_eq!(stats.total_files, 3);
        assert_eq!(
            cache.files()["src/a.rs"].symbols[0].name,
            "alpha_two_renamed"
        );
        assert!(cache.files().contains_key("src/new.rs"));
        let remaining: Vec<&str> = cache.notes().iter().map(|n| n.query.as_str()).collect();
        assert_eq!(remaining, vec!["where is beta?"]);

        fs::remove_file(tmp.join("src/b.rs")).unwrap();
        cache.refresh_paths(&["src/b.rs"]);
        assert!(!cache.files().contains_key("src/b.rs"));
        assert!(cache.notes().is_empty());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn notes_without_file_stamps_are_dropped_and_same_content_survives_new_mtime() {
        let tmp = scratch("notes");
        fs::create_dir_all(tmp.join("src")).unwrap();
        let file = tmp.join("src/a.rs");
        fs::write(&file, "pub fn alpha_one() {}\n").unwrap();
        let mut cache = RepoExplorationCache::load_or_refresh_at(&tmp, tmp.join("cache.json"));

        cache.record_exploration_note("what is alpha?", "A function, somewhere.");
        assert!(cache.notes().is_empty());

        cache.record_exploration_note("where is alpha?", "Defined in src/a.rs line 1.");
        assert_eq!(cache.notes().len(), 1);

        // Same bytes, different mtime: what a fresh worktree checkout looks like.
        let later = SystemTime::now() + Duration::from_secs(120);
        fs::File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(later)
            .unwrap();
        let stats = cache.refresh_forced();
        assert_eq!(stats.reparsed_files, 1);
        assert_eq!(cache.notes().len(), 1);

        // A legacy note with no stamps is removed on refresh.
        cache.payload.notes.push_back(ExplorationNote {
            query: "legacy".to_string(),
            summary: "never invalidated".to_string(),
            file_stamps: Vec::new(),
        });
        cache.refresh_forced();
        assert_eq!(cache.notes().len(), 1);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn pr_and_skill_hints_need_whole_word_cues() {
        let tmp = scratch("hints");
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::create_dir_all(tmp.join(".agents/skills/pr-monitor-and-update")).unwrap();
        fs::write(
            tmp.join(".agents/skills/pr-monitor-and-update/SKILL.md"),
            "# s\n",
        )
        .unwrap();
        fs::write(tmp.join("src/config.rs"), "pub fn parse_prompt() {}\n").unwrap();
        let cache = RepoExplorationCache::load_or_refresh_at(&tmp, tmp.join("cache.json"));

        let plain = cache
            .match_relevant_targets("improve the prompt parsing in config.rs, be specific", 4)
            .unwrap();
        assert!(plain.contains("src/config.rs"));
        assert!(!plain.contains("pr-monitor-and-update"), "{plain}");
        assert!(!plain.contains(".agents/skills/<name>"), "{plain}");

        let pr = cache
            .match_relevant_targets("check CI on my PR for config", 4)
            .unwrap();
        assert!(pr.contains("pr-monitor-and-update"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn large_repo_map_summarizes_every_directory_within_budget() {
        let tmp = scratch("bigmap");
        let mut last_dir = String::new();
        for d in 0..60 {
            let dir = format!("pkg{d:02}/src/inner");
            fs::create_dir_all(tmp.join(&dir)).unwrap();
            let files = if d == 41 { 9 } else { 3 };
            for f in 0..files {
                fs::write(
                    tmp.join(&dir).join(format!("module_{f}.rs")),
                    format!("pub fn handler_{d}_{f}() {{}}\npub struct State{d}x{f} {{}}\n"),
                )
                .unwrap();
            }
            last_dir = format!("pkg{d:02}/");
        }
        let cache = RepoExplorationCache::load_or_refresh_at(&tmp, tmp.join("cache.json"));
        let map = cache.render_compact_repo_map(3_800);
        assert!(map.len() <= 3_800, "len={}", map.len());
        assert!(map.contains("all 60 directories summarized"), "{map}");
        // The alphabetically last directory is still visible, not cut off.
        assert!(map.contains(&last_dir), "{map}");
        assert!(map.contains("pkg00/"));
        // Remaining budget goes to the directory with the most source files first.
        assert!(map.contains("pkg41/src/inner/\n  module_0.rs"), "{map}");
        assert!(!map.contains("(truncated)"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn expensive_walks_are_throttled_but_can_be_forced() {
        let tmp = scratch("throttle");
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::write(tmp.join("src/a.rs"), "pub fn alpha_one() {}\n").unwrap();
        let mut cache = RepoExplorationCache::load_or_refresh_at(&tmp, tmp.join("cache.json"));
        fs::write(tmp.join("src/b.rs"), "pub fn beta_one() {}\n").unwrap();

        // Pretend the last walk took 2s: the next 20s of refresh calls must be free.
        cache.last_walk_cost = Duration::from_secs(2);
        cache.last_walk_finished = Some(Instant::now());
        assert_eq!(cache.refresh_incremental().total_files, 1);
        assert_eq!(cache.refresh_forced().total_files, 2);

        // A cheap walk is never throttled.
        fs::write(tmp.join("src/c.rs"), "pub fn gamma_one() {}\n").unwrap();
        cache.last_walk_cost = Duration::ZERO;
        assert_eq!(cache.refresh_incremental().total_files, 3);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn async_refresh_matches_the_blocking_walk() {
        let tmp = scratch("async");
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::write(tmp.join("src/a.rs"), "pub fn alpha_one() {}\n").unwrap();
        let mut cache = RepoExplorationCache::load_or_refresh_at(&tmp, tmp.join("cache.json"));
        fs::write(tmp.join("src/b.rs"), "pub fn beta_one() {}\n").unwrap();
        let stats = cache.refresh_incremental_async().await;
        assert_eq!(stats.total_files, 2);
        assert!(cache.files().contains_key("src/b.rs"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn sessions_sharing_a_cache_file_do_not_lose_each_others_updates() {
        let tmp = scratch("shared");
        let cache_file = tmp.join("cache.json");
        let (wt_a, wt_b) = (tmp.join("a"), tmp.join("b"));
        for wt in [&wt_a, &wt_b] {
            fs::create_dir_all(wt.join("src")).unwrap();
            fs::write(wt.join("src/a.rs"), "pub fn alpha_one() {}\n").unwrap();
            fs::write(wt.join("src/b.rs"), "pub fn beta_one() {}\n").unwrap();
        }
        let mut a = RepoExplorationCache::load_or_refresh_at(&wt_a, cache_file.clone());
        let mut b = RepoExplorationCache::load_or_refresh_at(&wt_b, cache_file.clone());

        a.record_exploration_note("where is alpha", "in src/a.rs");
        a.store_insights_for_head(SHA_A.to_string(), "digest a".to_string());
        b.record_exploration_note("where is beta", "in src/b.rs");
        b.record_ledger_sync("fp".to_string(), Some("plan-1".to_string()), None);
        assert_eq!(
            b.cached_insights_for_head(SHA_A).as_deref(),
            Some("digest a")
        );

        // A file that differs only in B's worktree must not delete A's note for everyone.
        fs::write(wt_b.join("src/a.rs"), "pub fn alpha_changed_here() {}\n").unwrap();
        b.refresh_forced();
        a.record_exploration_note("where is alpha", "moved, still src/a.rs");

        let c = RepoExplorationCache::load_or_refresh_at(&wt_a, cache_file);
        let queries: Vec<&str> = c.notes().iter().map(|n| n.query.as_str()).collect();
        assert_eq!(queries, ["where is beta", "where is alpha"]);
        assert_eq!(c.notes()[1].summary, "moved, still src/a.rs");
        assert_eq!(
            c.cached_insights_for_head(SHA_A).as_deref(),
            Some("digest a")
        );
        assert_eq!(c.ledger_plan_id(), Some("plan-1"));
        assert_eq!(a.ledger_plan_id(), Some("plan-1"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn stale_cache_files_are_removed_but_not_the_active_or_foreign_ones() {
        let tmp = scratch("stale");
        let keep = tmp.join("aaaa.json");
        let old_cache = tmp.join("bbbb.json");
        let old_tmp = tmp.join("cccc.json.123.tmp");
        let fresh = tmp.join("dddd.json");
        let foreign = tmp.join("notes.txt");
        let long_ago = SystemTime::now() - Duration::from_secs(30 * 24 * 60 * 60);
        for path in [&keep, &old_cache, &old_tmp, &fresh, &foreign] {
            fs::write(path, "{}").unwrap();
        }
        for path in [&keep, &old_cache, &old_tmp, &foreign] {
            fs::File::options()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(long_ago)
                .unwrap();
        }
        remove_stale_cache_files(&keep);
        assert!(keep.exists() && fresh.exists() && foreign.exists());
        assert!(!old_cache.exists() && !old_tmp.exists());
        let _ = fs::remove_dir_all(&tmp);
    }
}
