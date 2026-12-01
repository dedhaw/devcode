use regex::Regex;

#[derive(Debug, Clone, Default)]
pub struct OxPrimeData {
    pub agent_id: Option<String>,
    pub user_name: Option<String>,
    pub team_name: Option<String>,
    pub session_url: Option<String>,
    pub code_indexed: bool,
    pub recording: bool,
    /// Tight (<300 tokens) digest safe to inject into every `inkling-2-mini-64k` turn.
    pub worker_digest: String,
    /// Full `<team-knowledge>` + `<session-context>` for the Subscription Architect.
    pub architect_context: String,
}

/// Parses `<ox-prime>` XML output into two distinct token-budget tiers so local
/// `inkling-2-mini-64k` workers never drown in 5,600+ tokens of CLI documentation.
#[must_use]
pub fn parse_ox_prime_xml(raw: &str) -> OxPrimeData {
    let agent_id = extract_attr(raw, "session-context", "agent_id");
    let user_name = extract_attr(raw, "session-context", "you");
    let team_name = extract_attr(raw, "session-context", "team");
    let session_url = extract_attr(raw, "session-context", "url");
    let recording = extract_attr(raw, "session-context", "recording").is_some_and(|v| v == "true");
    let code_indexed = raw.contains(r#"<code-search status="indexed">"#);

    let team_knowledge = extract_tag_body(raw, "team-knowledge").unwrap_or_default();
    let memory = extract_tag_body(raw, "memory").unwrap_or_default();

    let mut worker_lines = Vec::new();
    if let Some(team) = &team_name {
        worker_lines.push(format!("SageOx Team: {team}"));
    }
    if code_indexed {
        worker_lines.push(
            "CodeDB index is LIVE: use `search_code` (`defs`, `callers`, `callees`, `refs`, `search`) before reading files."
                .to_string(),
        );
    }
    let clean_memory = strip_html_comments(&memory);
    if !clean_memory.trim().is_empty() {
        let snippet: String = clean_memory.trim().chars().take(1_600).collect();
        worker_lines.push(format!("Team Memory:\n{snippet}"));
    }

    if let Some(team_instr) = extract_tag_body(raw, "team-instructions") {
        let clean_instr = strip_html_comments(&team_instr);
        if !clean_instr.trim().is_empty() {
            let capped: String = clean_instr.trim().chars().take(900).collect();
            worker_lines.push(format!("Team Instructions:\n{capped}"));
        }
    }

    let mut architect_parts = Vec::new();
    if let Some(id) = &agent_id {
        architect_parts.push(format!("SageOx Agent ID: {id}"));
    }
    if let Some(url) = &session_url {
        architect_parts.push(format!("Session URL: {url}"));
    }
    if !team_knowledge.trim().is_empty() {
        let capped: String = team_knowledge.trim().chars().take(4_500).collect();
        architect_parts.push(capped);
    }

    OxPrimeData {
        agent_id,
        user_name,
        team_name,
        session_url,
        code_indexed,
        recording,
        worker_digest: worker_lines.join("\n"),
        architect_context: architect_parts.join("\n\n"),
    }
}

fn extract_attr(raw: &str, tag: &str, attr: &str) -> Option<String> {
    let pattern = format!(r#"<{tag}\b[^>]*\b{attr}="([^"]+)""#);
    let re = Regex::new(&pattern).ok()?;
    re.captures(raw)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
}

fn extract_tag_body(raw: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = raw.find(&open)? + open.len();
    let end = raw[start..].find(&close)? + start;
    Some(raw[start..end].to_string())
}

fn strip_html_comments(input: &str) -> String {
    if let Ok(re) = Regex::new(r"<!--[\s\S]*?-->") {
        re.replace_all(input, "")
            .replace("# Team Memory", "")
            .trim()
            .to_string()
    } else {
        input.to_string()
    }
}

/// Condenses `ox code insights --json` into a compact (<350 token) summary of active hotspot files
/// and recent commits so local LLM workers immediately see recent repo activity.
#[must_use]
pub fn format_code_insights_digest(raw: &str) -> Option<String> {
    let start = raw.find('{')?;
    let val: serde_json::Value = serde_json::from_str(&raw[start..]).ok()?;
    let mut lines = Vec::new();

    if let Some(hotspots) = val.get("hotspots").and_then(serde_json::Value::as_array) {
        let items: Vec<String> = hotspots
            .iter()
            .filter_map(|h| {
                let path = h.get("path")?.as_str()?;
                let changes = h
                    .get("changes")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0);
                Some(format!("{path} ({changes}x)"))
            })
            .take(6)
            .collect();
        if !items.is_empty() {
            lines.push(format!("Hotspots: {}", items.join(", ")));
        }
    }

    for key in ["recent_commits", "commits"] {
        if let Some(commits) = val.get(key).and_then(serde_json::Value::as_array) {
            let mut commit_lines = Vec::new();
            for c in commits.iter().take(4) {
                if let Some(msg) = c.get("message").and_then(serde_json::Value::as_str) {
                    let hash = c
                        .get("hash")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    let first_line = msg.lines().next().unwrap_or(msg).trim();
                    if hash.is_empty() {
                        commit_lines.push(format!("  - {first_line}"));
                    } else {
                        commit_lines.push(format!("  - {hash}: {first_line}"));
                    }
                }
            }
            if !commit_lines.is_empty() {
                lines.push("Recent Commits:".to_string());
                lines.extend(commit_lines);
                break;
            }
        }
    }

    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ox_prime_xml_into_compact_digest() {
        let sample = r#"
<ox-prime>
<code-search status="indexed">CodeDB live</code-search>
<team-knowledge>
<memory>
# Team Memory
<!-- comment -->
Always forbid unsafe_code in Rust crates.
</memory>
</team-knowledge>
<session-context agent_id="OxTest1" you="Dev D." team="Dev's Private Team" recording="true" url="https://sageox.ai/c/ses_123">
</session-context>
</ox-prime>
"#;
        let parsed = parse_ox_prime_xml(sample);
        assert_eq!(parsed.agent_id.as_deref(), Some("OxTest1"));
        assert!(parsed.code_indexed);
        assert!(parsed.recording);
        assert!(parsed.worker_digest.contains("Always forbid unsafe_code"));
        assert!(parsed.worker_digest.len() < 500);
    }
}
