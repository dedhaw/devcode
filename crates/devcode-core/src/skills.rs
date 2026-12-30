use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

const MAX_SKILL_BODY_CHARS: usize = 24_000;

/// Metadata for a discovered Agent Skill (`<dir>/<skill>/SKILL.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillMeta {
    /// Canonical skill name (from frontmatter `name:` or directory name).
    pub name: String,
    /// Optional short aliases (e.g., `ox-plan` for `ox-cli-plan`).
    pub aliases: Vec<String>,
    /// Human-readable description from YAML frontmatter.
    pub description: String,
    /// Absolute path to the skill's `SKILL.md`.
    pub path: PathBuf,
    /// Display-friendly path (repo-relative when inside the workspace, else `~/...` or absolute).
    pub display_path: String,
}

impl SkillMeta {
    #[must_use]
    pub fn primary_alias(&self) -> Option<&str> {
        self.aliases.first().map(String::as_str)
    }
}

/// Registry of discovered repo-local and user-global Agent Skills.
#[derive(Debug, Clone, Default)]
pub struct SkillRegistry {
    skills: Vec<SkillMeta>,
}

impl SkillRegistry {
    /// Discovers skills from repo-local directories (`.agents/skills`, `.claude/skills`,
    /// `.codex/skills`), the parent main checkout when running inside a linked git worktree
    /// (so gitignored `ox-cli-*` skills are always visible), and user-global directories
    /// (`~/.agents/skills`, `~/.claude/skills`, `~/.gemini/antigravity-cli/skills`,
    /// `~/.config/devcode/skills`). Repo-local skills take precedence on name collisions.
    #[must_use]
    pub fn discover(repo_root: &Path) -> Self {
        let mut search_dirs: Vec<(PathBuf, Option<PathBuf>)> = vec![
            (
                repo_root.join(".agents/skills"),
                Some(repo_root.to_path_buf()),
            ),
            (
                repo_root.join(".claude/skills"),
                Some(repo_root.to_path_buf()),
            ),
            (
                repo_root.join(".codex/skills"),
                Some(repo_root.to_path_buf()),
            ),
        ];

        // Linked git worktrees (such as `.devcode/worktrees/...`) do not check out gitignored
        // directories like `.agents/skills/ox-cli-*/`. Fall back to the main checkout's skill
        // directories so all ox-managed and local team skills remain available in worktrees.
        if let Some(main_root) = resolve_worktree_main_checkout(repo_root) {
            if main_root != repo_root {
                search_dirs.push((main_root.join(".agents/skills"), Some(main_root.clone())));
                search_dirs.push((main_root.join(".claude/skills"), Some(main_root.clone())));
                search_dirs.push((main_root.join(".codex/skills"), Some(main_root)));
            }
        }

        if let Some(home) = dirs::home_dir() {
            search_dirs.push((home.join(".agents/skills"), None));
            search_dirs.push((home.join(".claude/skills"), None));
            search_dirs.push((home.join(".gemini/antigravity-cli/skills"), None));
        }
        search_dirs.push((
            crate::config::DevcodeConfig::config_dir().join("skills"),
            None,
        ));

        Self::discover_in_dirs(&search_dirs)
    }

    /// Discovers skills strictly within the given `(skills_dir, optional_repo_root)` list.
    #[must_use]
    pub fn discover_in_dirs(search_dirs: &[(PathBuf, Option<PathBuf>)]) -> Self {
        let mut skills = Vec::new();
        let mut seen_names: HashSet<String> = HashSet::new();

        for (dir, repo_root) in search_dirs {
            let Ok(entries) = fs::read_dir(dir) else {
                continue;
            };
            let mut subdirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            subdirs.sort();

            for subdir in subdirs {
                let skill_file = subdir.join("SKILL.md");
                if !skill_file.is_file() {
                    continue;
                }
                let Ok(raw) = fs::read_to_string(&skill_file) else {
                    continue;
                };
                let dir_name = subdir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_string();
                if dir_name.is_empty() {
                    continue;
                }

                let (fm_name, fm_desc) = parse_frontmatter(&raw);
                let name = fm_name.filter(|s| !s.trim().is_empty()).unwrap_or(dir_name);
                let key = name.to_ascii_lowercase();
                if !seen_names.insert(key) {
                    continue;
                }

                let aliases = derive_aliases(&name);
                let display_path = format_display_path(&skill_file, repo_root.as_deref());
                skills.push(SkillMeta {
                    name,
                    aliases,
                    description: fm_desc.unwrap_or_default(),
                    path: skill_file,
                    display_path,
                });
            }
        }

        skills.sort_by(|a, b| a.name.cmp(&b.name));
        Self { skills }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.skills.len()
    }

    #[must_use]
    pub fn list(&self) -> &[SkillMeta] {
        &self.skills
    }

    /// Resolves a skill by canonical name, alias (e.g. `ox-plan` -> `ox-cli-plan`),
    /// or normalized hyphen/underscore form. Strips an optional leading `/`.
    #[must_use]
    pub fn resolve(&self, query: &str) -> Option<&SkillMeta> {
        let needle = query.trim().trim_start_matches('/').to_ascii_lowercase();
        if needle.is_empty() {
            return None;
        }
        // 1. Exact canonical name match
        if let Some(s) = self
            .skills
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(&needle))
        {
            return Some(s);
        }
        // 2. Exact alias match (e.g. `ox-plan` -> `ox-cli-plan`)
        if let Some(s) = self
            .skills
            .iter()
            .find(|s| s.aliases.iter().any(|a| a.eq_ignore_ascii_case(&needle)))
        {
            return Some(s);
        }
        // 3. Normalized `_` <-> `-` match
        let norm = needle.replace('_', "-");
        self.skills.iter().find(|s| {
            s.name.to_ascii_lowercase().replace('_', "-") == norm
                || s.aliases
                    .iter()
                    .any(|a| a.to_ascii_lowercase().replace('_', "-") == norm)
        })
    }

    /// Parses a leading `/<skill>` or `/<skill> <args>` invocation from user input.
    /// Built-in REPL commands (such as `/plan`, `/scout`, `/help`) are never shadowed.
    #[must_use]
    pub fn parse_slash_invocation<'a>(&self, input: &'a str) -> Option<(&SkillMeta, &'a str)> {
        let trimmed = input.trim();
        let rest = trimmed.strip_prefix('/')?;
        let (cmd, args) = match rest.find(char::is_whitespace) {
            Some(idx) => (&rest[..idx], rest[idx..].trim()),
            None => (rest, ""),
        };
        if cmd.is_empty() || is_builtin_slash_command(cmd) {
            return None;
        }
        let skill = self.resolve(cmd)?;
        Some((skill, args))
    }

    /// Loads the markdown body of a skill (YAML frontmatter stripped), capped for safe KV usage.
    pub fn load_body(&self, skill: &SkillMeta) -> Result<String> {
        let raw = fs::read_to_string(&skill.path)
            .with_context(|| format!("failed reading skill file `{}`", skill.path.display()))?;
        let body = strip_frontmatter(&raw).trim();
        if body.len() <= MAX_SKILL_BODY_CHARS {
            return Ok(body.to_string());
        }
        let mut end = MAX_SKILL_BODY_CHARS;
        while end > 0 && !body.is_char_boundary(end) {
            end -= 1;
        }
        Ok(format!(
            "{}\n\n[skill body truncated at {MAX_SKILL_BODY_CHARS} chars; full file at `{}`]",
            &body[..end],
            skill.display_path
        ))
    }

    /// Renders a compact `<available_skills>` catalog for system prompts.
    #[must_use]
    pub fn render_catalog(&self, max_chars: usize) -> Option<String> {
        if self.skills.is_empty() {
            return None;
        }
        let mut out = String::new();
        for skill in &self.skills {
            let alias_note = match skill.primary_alias() {
                Some(a) => format!(" (alias: `/{a}`)"),
                None => String::new(),
            };
            let short_desc = truncate_one_line(&skill.description, 120);
            let line = if short_desc.is_empty() {
                format!(
                    "- `{}`{alias_note} — `{}`\n",
                    skill.name, skill.display_path
                )
            } else {
                format!("- `{}`{alias_note}: {short_desc}\n", skill.name)
            };
            if out.len() + line.len() > max_chars {
                let remaining = self.skills.len().saturating_sub(out.lines().count());
                if remaining > 0 {
                    let _ = writeln!(
                        out,
                        "- ... (+{remaining} more skills; call `load_skill` or run `/skills`)"
                    );
                }
                break;
            }
            out.push_str(&line);
        }
        (!out.is_empty()).then_some(out)
    }

    /// Returns `/<alias> ` and `/<name> ` completion strings for `LineComposer` Tab-completion.
    #[must_use]
    pub fn slash_completions(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for skill in &self.skills {
            for alias in &skill.aliases {
                let entry = format!("/{alias} ");
                if seen.insert(entry.clone()) {
                    out.push(entry);
                }
            }
            let entry = format!("/{} ", skill.name);
            if seen.insert(entry.clone()) {
                out.push(entry);
            }
        }
        out.sort();
        out
    }

    /// Formats a readable table of all discovered skills for the `/skills` REPL command.
    #[must_use]
    pub fn format_list_table(&self) -> String {
        if self.skills.is_empty() {
            return "  No agent skills found in `.agents/skills/`, `.claude/skills/`, or `~/.agents/skills/`.\n"
                .to_string();
        }
        let mut out = format!(
            "  Available Agent Skills ({} discovered — invoke with `/<skill> [prompt]`):\n",
            self.skills.len()
        );
        for skill in &self.skills {
            let alias_part = match skill.primary_alias() {
                Some(a) => format!(" (/{a})"),
                None => String::new(),
            };
            let desc = truncate_one_line(&skill.description, 88);
            let _ = writeln!(out, "  /{:<24}{:<18} {}", skill.name, alias_part, desc);
        }
        out
    }
}

fn is_builtin_slash_command(cmd: &str) -> bool {
    matches!(
        cmd.to_ascii_lowercase().as_str(),
        "plan"
            | "swarm"
            | "agents"
            | "scout"
            | "think"
            | "map"
            | "auth"
            | "login"
            | "logout"
            | "provider"
            | "status"
            | "stats"
            | "ox"
            | "compact"
            | "clear"
            | "help"
            | "quit"
            | "exit"
            | "skills"
    )
}

fn derive_aliases(name: &str) -> Vec<String> {
    let mut aliases = Vec::new();
    if let Some(rest) = name.strip_prefix("ox-cli-") {
        if !rest.is_empty() {
            aliases.push(format!("ox-{rest}"));
        }
    }
    aliases
}

fn resolve_worktree_main_checkout(repo_root: &Path) -> Option<PathBuf> {
    let dot_git = repo_root.join(".git");
    if !dot_git.is_file() {
        return None;
    }
    let raw = fs::read_to_string(&dot_git).ok()?;
    let gitdir_str = raw.trim().strip_prefix("gitdir:")?.trim();
    let gitdir = if Path::new(gitdir_str).is_absolute() {
        PathBuf::from(gitdir_str)
    } else {
        repo_root.join(gitdir_str)
    };
    let commondir_raw = fs::read_to_string(gitdir.join("commondir")).ok()?;
    let commondir_str = commondir_raw.trim();
    let common_git = if Path::new(commondir_str).is_absolute() {
        PathBuf::from(commondir_str)
    } else {
        gitdir.join(commondir_str)
    };
    let canonical_git = common_git.canonicalize().unwrap_or(common_git);
    canonical_git.parent().map(Path::to_path_buf)
}

fn format_display_path(path: &Path, repo_root: Option<&Path>) -> String {
    if let Some(root) = repo_root {
        if let Ok(rel) = path.strip_prefix(root) {
            return rel.display().to_string();
        }
    }
    if let Some(home) = dirs::home_dir() {
        if let Ok(rel) = path.strip_prefix(&home) {
            return format!("~/{}", rel.display());
        }
    }
    path.display().to_string()
}

fn truncate_one_line(s: &str, max_chars: usize) -> String {
    let collapsed: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }
    let truncated: String = collapsed
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect();
    format!("{}…", truncated.trim_end())
}

/// Parses `name` and `description` from leading YAML frontmatter (`---\n...\n---`).
fn parse_frontmatter(raw: &str) -> (Option<String>, Option<String>) {
    let Some(rest) = raw
        .strip_prefix("---\n")
        .or_else(|| raw.strip_prefix("---\r\n"))
    else {
        return (None, None);
    };
    let mut lines = rest.lines().peekable();
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;

    while let Some(line) = lines.next() {
        if line.trim() == "---" {
            break;
        }
        if let Some(val) = line.strip_prefix("name:") {
            let cleaned = val.trim().trim_matches(|c| c == '"' || c == '\'');
            if !cleaned.is_empty() {
                name = Some(cleaned.to_string());
            }
            continue;
        }
        if let Some(val) = line.strip_prefix("description:") {
            let trimmed = val.trim();
            if matches!(trimmed, ">" | ">-" | "|" | "|-") {
                let mut block = Vec::new();
                while let Some(next_line) = lines.peek() {
                    if next_line.trim() == "---" {
                        break;
                    }
                    if next_line.starts_with(' ')
                        || next_line.starts_with('\t')
                        || next_line.trim().is_empty()
                    {
                        let content = lines.next().unwrap_or_default().trim();
                        if !content.is_empty() {
                            block.push(content.to_string());
                        }
                    } else {
                        break;
                    }
                }
                if !block.is_empty() {
                    description = Some(block.join(" "));
                }
            } else {
                let cleaned = trimmed.trim_matches(|c| c == '"' || c == '\'');
                if !cleaned.is_empty() {
                    description = Some(cleaned.to_string());
                }
            }
        }
    }

    (name, description)
}

fn strip_frontmatter(raw: &str) -> &str {
    let Some(rest) = raw
        .strip_prefix("---\n")
        .or_else(|| raw.strip_prefix("---\r\n"))
    else {
        return raw;
    };
    let mut offset = 0usize;
    for line in rest.split_inclusive('\n') {
        offset += line.len();
        if line.trim() == "---" {
            return &rest[offset..];
        }
    }
    raw
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_skills_parses_frontmatter_and_resolves_ox_aliases() {
        let tmp = std::env::temp_dir().join(format!("devcode-skills-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let plan_dir = tmp.join(".agents/skills/ox-cli-plan");
        let pr_dir = tmp.join(".agents/skills/pr-monitor-and-update");
        fs::create_dir_all(&plan_dir).unwrap();
        fs::create_dir_all(&pr_dir).unwrap();

        fs::write(
            plan_dir.join("SKILL.md"),
            "---\nname: ox-cli-plan\ndescription: >-\n  Author the plan as HTML first\n  then save with ox plan.\n---\n\n# Plan Body\nRun `ox plan enrich`.\n",
        )
        .unwrap();
        fs::write(
            pr_dir.join("SKILL.md"),
            "---\nname: pr-monitor-and-update\ndescription: Monitor GitHub PR CI checks.\n---\n\nUse `pr_checks`.\n",
        )
        .unwrap();

        let reg =
            SkillRegistry::discover_in_dirs(&[(tmp.join(".agents/skills"), Some(tmp.clone()))]);

        assert_eq!(reg.len(), 2);
        let plan = reg
            .resolve("ox-plan")
            .expect("ox-plan alias should resolve");
        assert_eq!(plan.name, "ox-cli-plan");
        assert!(plan.description.contains("Author the plan as HTML first"));
        assert_eq!(plan.display_path, ".agents/skills/ox-cli-plan/SKILL.md");

        let body = reg.load_body(plan).unwrap();
        assert!(body.starts_with("# Plan Body"));
        assert!(!body.contains("description:"));

        let (invoked, args) = reg
            .parse_slash_invocation("/ox-plan build dark mode")
            .expect("slash invocation should match");
        assert_eq!(invoked.name, "ox-cli-plan");
        assert_eq!(args, "build dark mode");

        // Built-in `/plan` must NOT be shadowed
        assert!(reg
            .parse_slash_invocation("/plan build dark mode")
            .is_none());

        let completions = reg.slash_completions();
        assert!(completions.contains(&"/ox-plan ".to_string()));
        assert!(completions.contains(&"/ox-cli-plan ".to_string()));
        assert!(completions.contains(&"/pr-monitor-and-update ".to_string()));

        let catalog = reg.render_catalog(2_000).unwrap();
        assert!(catalog.contains("`ox-cli-plan` (alias: `/ox-plan`)"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn linked_worktree_discovers_gitignored_ox_skills_from_main_checkout() {
        let base =
            std::env::temp_dir().join(format!("devcode-wt-skills-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let main_root = base.join("main");
        let common_git = main_root.join(".git");
        let wt_git = common_git.join("worktrees/wt1");
        let wt_root = base.join("wt1");
        fs::create_dir_all(&wt_git).unwrap();
        fs::create_dir_all(&wt_root).unwrap();
        fs::write(wt_git.join("commondir"), "../..\n").unwrap();
        fs::write(
            wt_root.join(".git"),
            format!("gitdir: {}\n", wt_git.display()),
        )
        .unwrap();

        let ox_skill = main_root.join(".agents/skills/ox-cli-recap");
        fs::create_dir_all(&ox_skill).unwrap();
        fs::write(
            ox_skill.join("SKILL.md"),
            "---\nname: ox-cli-recap\ndescription: Recap SageOx value.\n---\n\nRun `ox recap --json`.\n",
        )
        .unwrap();

        let resolved = resolve_worktree_main_checkout(&wt_root).expect("should resolve main root");
        assert_eq!(resolved, main_root.canonicalize().unwrap_or(main_root));

        let reg = SkillRegistry::discover(&wt_root);
        let recap = reg
            .resolve("ox-recap")
            .expect("ox-recap from main checkout should be discovered inside linked worktree");
        assert_eq!(recap.name, "ox-cli-recap");

        let _ = fs::remove_dir_all(&base);
    }
}
