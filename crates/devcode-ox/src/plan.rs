use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{OxMode, OxRuntime};

pub const REPO_MAP_PLAN_SLUG: &str = "repo-architecture-map";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlanEnrichSignals {
    #[serde(default)]
    pub collisions: usize,
    #[serde(default)]
    pub prior_art: usize,
    #[serde(default)]
    pub expert_routes: usize,
    #[serde(default)]
    pub material: bool,
    #[serde(default)]
    pub non_trivial: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlanEnrichment {
    #[serde(default)]
    pub signals: PlanEnrichSignals,
    #[serde(default)]
    pub guidance: String,
    #[serde(default)]
    pub raw_json: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanSpec {
    pub slug: String,
    pub title: String,
    pub summary: String,
    pub conclusion: String,
    pub biggest_risk: String,
    pub files: Vec<String>,
    pub steps: Vec<String>,
    pub implementation_notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PlanBackendKind {
    SageOxLedger {
        plan_id: String,
        url: Option<String>,
        shared: bool,
        primary_format: String,
    },
    LocalMarkdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedPlanReceipt {
    pub slug: String,
    pub artifact_path: PathBuf,
    pub backend: PlanBackendKind,
    /// Set when the plan was saved but not as intended: the ledger save failed and the plan
    /// fell back to local Markdown, or it was saved to the ledger but not pushed.
    #[serde(default)]
    pub warning: Option<String>,
}

impl OxRuntime {
    /// Step 1 of adaptive planning: runs `ox plan enrich --json` (0 LLM cost) when `OxMode::Active`,
    /// returning deterministic signals (`material`, collisions, prior art, expert routes).
    pub async fn enrich_plan(&self, topic: &str, files: &[String]) -> PlanEnrichment {
        let Some(state) = self.active_state() else {
            return PlanEnrichment::default();
        };
        if self.is_degraded() {
            return PlanEnrichment::default();
        }

        let mut args = vec![
            "plan".to_string(),
            "enrich".to_string(),
            "--json".to_string(),
            "--topic".to_string(),
            topic.to_string(),
        ];
        if !files.is_empty() {
            args.push("--files".to_string());
            args.push(files.join(","));
        }

        let Ok(out) = self.exec_ox(&state.ox_bin, &state.repo_root, &args).await else {
            return PlanEnrichment::default();
        };

        let Ok(raw_json) = serde_json::from_str::<Value>(out.trim()) else {
            return PlanEnrichment::default();
        };

        let signals = raw_json
            .get("signals")
            .cloned()
            .and_then(|v| serde_json::from_value::<PlanEnrichSignals>(v).ok())
            .unwrap_or_default();
        let guidance = raw_json
            .get("guidance")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();

        PlanEnrichment {
            signals,
            guidance,
            raw_json,
        }
    }

    /// Adaptive plan persistence:
    /// - When `OxMode::Active` (`.sageox/` exists): creates an `ox plan` in the SageOx ledger
    ///   (`plan.html` in the Crater design register when material, or `plan.md` when small)
    ///   and returns the `pln_...` share receipt. If the ledger save fails or times out the
    ///   plan is kept as local Markdown and the receipt carries a `warning`; the turn that
    ///   produced the plan is never failed by a ledger error.
    /// - When `OxMode::Standalone` or `Uninitialized`: creates a clean local Markdown plan
    ///   under `.devcode/plans/<slug>.md`.
    pub async fn save_adaptive_plan(
        &self,
        spec: &PlanSpec,
        enrichment: Option<&PlanEnrichment>,
    ) -> Result<SavedPlanReceipt> {
        let is_material = enrichment
            .map(|e| e.signals.material || e.signals.non_trivial)
            .unwrap_or(false)
            || spec.steps.len() >= 4
            || spec.files.len() >= 3;

        match &self.mode {
            OxMode::Active(state) => {
                let scratch_dir = state.repo_root.join(".devcode").join("ox-plans");
                fs::create_dir_all(&scratch_dir)?;

                let (artifact_path, primary_format) = if is_material {
                    let html_path = scratch_dir.join(format!("{}.html", spec.slug));
                    let html = render_sageox_plan_html(spec);
                    fs::write(&html_path, html)?;
                    (html_path, "html".to_string())
                } else {
                    let md_path = scratch_dir.join(format!("{}.md", spec.slug));
                    let md = render_markdown_plan(spec, false);
                    fs::write(&md_path, md)?;
                    (md_path, "markdown".to_string())
                };

                let save_args = [
                    "plan".to_string(),
                    "save".to_string(),
                    "--file".to_string(),
                    artifact_path.to_string_lossy().into_owned(),
                    "--slug".to_string(),
                    spec.slug.clone(),
                    "--json".to_string(),
                ];
                let saved = if self.is_degraded() {
                    Err("ox is not responding (repeated timeouts)".to_string())
                } else {
                    match self
                        .exec_ox_full(&state.ox_bin, &state.repo_root, &save_args)
                        .await
                    {
                        Ok(out) => {
                            parse_plan_save_output(&out.stdout).ok_or_else(|| out.failure_reason())
                        }
                        Err(err) => Err(format!("{err:#}")),
                    }
                };

                match saved {
                    Ok(ledger) => Ok(SavedPlanReceipt {
                        slug: spec.slug.clone(),
                        artifact_path,
                        warning: ledger.share_warning,
                        backend: PlanBackendKind::SageOxLedger {
                            plan_id: ledger.plan_id,
                            url: ledger.url,
                            shared: ledger.shared,
                            primary_format,
                        },
                    }),
                    Err(reason) => {
                        let mut receipt = save_local_markdown_plan(&state.repo_root, spec)?;
                        receipt.warning = Some(format!(
                            "SageOx ledger save failed, plan kept locally: {reason}"
                        ));
                        Ok(receipt)
                    }
                }
            }
            OxMode::AvailableUninitialized { repo_root, .. } | OxMode::Standalone { repo_root } => {
                save_local_markdown_plan(repo_root, spec)
            }
        }
    }

    /// Marks an active SageOx plan as `work` (in-progress) or `realize` (completed).
    /// Safe no-op in Standalone mode.
    pub async fn transition_plan(&self, slug: &str, verb: &str) -> Result<()> {
        let Some(state) = self.active_state() else {
            return Ok(());
        };
        let _ = self
            .exec_ox(
                &state.ox_bin,
                &state.repo_root,
                &[
                    "plan".to_string(),
                    verb.to_string(),
                    slug.to_string(),
                    "--json".to_string(),
                ],
            )
            .await?;
        Ok(())
    }
}

fn save_local_markdown_plan(repo_root: &Path, spec: &PlanSpec) -> Result<SavedPlanReceipt> {
    let plans_dir = repo_root.join(".devcode").join("plans");
    fs::create_dir_all(&plans_dir)?;
    let md_path = plans_dir.join(format!("{}.md", spec.slug));
    fs::write(&md_path, render_markdown_plan(spec, true))?;
    Ok(SavedPlanReceipt {
        slug: spec.slug.clone(),
        artifact_path: md_path,
        backend: PlanBackendKind::LocalMarkdown,
        warning: None,
    })
}

struct LedgerSave {
    plan_id: String,
    url: Option<String>,
    shared: bool,
    share_warning: Option<String>,
}

/// Parses `ox plan save --json`. A response without a `plan_id` is a failed save.
fn parse_plan_save_output(raw: &str) -> Option<LedgerSave> {
    let trimmed = raw.trim();
    let parsed: Value = serde_json::from_str(trimmed.get(trimmed.find('{')?..)?).ok()?;
    let plan_id = parsed
        .get("plan_id")
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())?
        .to_string();
    let url = parsed
        .get("url")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let share = parsed.get("share");
    let shared = share
        .and_then(|s| s.get("shared"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let share_warning = (!shared)
        .then(|| {
            let text = |key: &str| {
                share
                    .and_then(|s| s.get(key))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
            };
            text("reason").map(|reason| match text("fix") {
                Some(fix) => format!("saved to the ledger but not pushed: {reason} (fix: {fix})"),
                None => format!("saved to the ledger but not pushed: {reason}"),
            })
        })
        .flatten();
    Some(LedgerSave {
        plan_id,
        url,
        shared,
        share_warning,
    })
}

#[must_use]
pub fn slugify(title: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        format!("plan-{}", Utc::now().format("%Y%m%d-%H%M"))
    } else {
        trimmed
            .chars()
            .take(48)
            .collect::<String>()
            .trim_matches('-')
            .to_string()
    }
}

/// Renders a regular local Markdown plan when `.sageox/` is not initialized (or for quick plans).
#[must_use]
pub fn render_markdown_plan(spec: &PlanSpec, include_frontmatter: bool) -> String {
    let mut out = String::new();
    if include_frontmatter {
        out.push_str(&format!(
            "---\nslug: {}\ncreated_at: {}\nstatus: draft\n---\n\n",
            spec.slug,
            Utc::now().to_rfc3339()
        ));
    }
    out.push_str(&format!("# {}\n\n", spec.title));
    out.push_str(&format!(
        "**Conclusion:** {}\n\n**Biggest Risk:** {}\n\n{}\n\n",
        spec.conclusion, spec.biggest_risk, spec.summary
    ));

    if !spec.files.is_empty() {
        out.push_str("## Affected Files\n\n");
        for f in &spec.files {
            out.push_str(&format!("- `{f}`\n"));
        }
        out.push('\n');
    }

    out.push_str("## Execution Steps\n\n");
    for (idx, step) in spec.steps.iter().enumerate() {
        out.push_str(&format!("{}. [ ] {}\n", idx + 1, step));
    }
    out.push('\n');

    if !spec.implementation_notes.trim().is_empty() {
        out.push_str("<details>\n<summary>Implementation notes</summary>\n\n");
        out.push_str(&spec.implementation_notes);
        out.push_str("\n\n</details>\n");
    }

    out
}

/// Renders a self-contained SageOx Crater-theme HTML plan adhering to `ox-cli-plan`:
/// Hedvig Letters Serif (400) + Inter + Spline Sans Mono, CSS-only interactivity,
/// inline SVG flow diagram, and a collapsed `<details>` implementation appendix.
#[must_use]
pub fn render_sageox_plan_html(spec: &PlanSpec) -> String {
    let esc = html_escape;
    let steps_html: String = spec
        .steps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            format!(
                "<tr><td><code>{:02}</code></td><td>{}</td></tr>",
                i + 1,
                esc(s)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let files_html: String = if spec.files.is_empty() {
        "<li><code>(scoped during execution)</code></li>".to_string()
    } else {
        spec.files
            .iter()
            .map(|f| format!("<li><code>{}</code></li>", esc(f)))
            .collect::<Vec<_>>()
            .join("\n")
    };

    let svg_nodes: String = spec
        .steps
        .iter()
        .take(4)
        .enumerate()
        .map(|(idx, step)| {
            let x = 70 + idx * 370;
            let short: String = step.chars().take(28).collect();
            let connector = if idx + 1 < spec.steps.len().min(4) {
                let x_end = x + 310;
                let x_next = x + 370;
                format!(
                    r##"<path d="M {x_end} 145 L {x_next} 145" fill="none" stroke="#99c693" stroke-width="2.5" />"##
                )
            } else {
                String::new()
            };
            format!(
                r##"<rect x="{x}" y="90" width="310" height="110" rx="10" fill="#171c17" stroke="#354235" stroke-width="2" />
                <text x="{tx}" y="132" font-family="Spline Sans Mono, monospace" font-size="18" fill="#99c693">STEP 0{num}</text>
                <text x="{tx}" y="168" font-family="Inter, sans-serif" font-size="20" fill="#e8ede7">{label}</text>
                {connector}"##,
                tx = x + 22,
                num = idx + 1,
                label = esc(&short),
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="ox-plan-slug" content="{slug}" />
  <title>{title}</title>
  <style>
    :root {{
      --canvas: #0b0d0b; --surface: #111411; --surface-2: #171c17;
      --border: #252d25; --ink: #e8ede7; --muted: #98a497; --accent: #99c693;
      --accent-dim: rgba(153,198,147,0.14); --warn: #e0b26b;
      --font-serif: "Hedvig Letters Serif", Georgia, serif;
      --font-sans: "Inter", -apple-system, sans-serif;
      --font-mono: "Spline Sans Mono", ui-monospace, monospace;
    }}
    body {{ margin: 0; background: var(--canvas); color: var(--ink); font-family: var(--font-sans); line-height: 1.55; }}
    .wrap {{ max-width: 1060px; margin: 0 auto; padding: 36px 24px 64px; }}
    h1, h2, h3 {{ font-family: var(--font-serif); font-weight: 400; margin: 0 0 12px; }}
    h1 {{ font-size: 34px; }} h2 {{ font-size: 23px; margin-top: 32px; }}
    .eyebrow {{ font-family: var(--font-mono); font-size: 12px; text-transform: uppercase; color: var(--accent); margin-bottom: 8px; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin: 20px 0; }}
    .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }}
    .card.accent {{ border-color: var(--accent); background: var(--accent-dim); }}
    .viz {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin: 18px 0; overflow-x: auto; }}
    .viz svg {{ width: 100%; height: auto; display: block; }}
    code {{ font-family: var(--font-mono); font-size: 0.9em; background: var(--surface-2); padding: 2px 6px; border-radius: 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
    td, th {{ padding: 10px; border-bottom: 1px solid var(--border); text-align: left; }}
    details {{ margin-top: 36px; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 18px; }}
    summary {{ font-family: var(--font-mono); color: var(--accent); cursor: pointer; }}
    pre {{ background: var(--canvas); padding: 12px; border-radius: 8px; overflow-x: auto; font-family: var(--font-mono); font-size: 12.5px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="eyebrow">devcode · SageOx Plan</div>
    <h1>{title}</h1>
    <p>{summary}</p>
    <section data-ox-section="Decision Summary">
      <h2>Decision &amp; Risk Summary</h2>
      <div class="grid">
        <div class="card accent"><h3>Conclusion</h3><p>{conclusion}</p></div>
        <div class="card"><h3>Biggest Risk</h3><p>{risk}</p></div>
      </div>
      <div class="viz">
        <svg viewBox="0 0 1560 260" role="img" aria-label="Execution pipeline">
          <text x="70" y="52" font-family="Hedvig Letters Serif, Georgia, serif" font-size="26" fill="#e8ede7">Execution Flow Across Local Inkling &amp; Verification Gates</text>
          {svg_nodes}
        </svg>
      </div>
    </section>
    <section data-ox-section="Execution Plan">
      <h2>Execution Steps</h2>
      <table><tbody>{steps_html}</tbody></table>
      <h2>Affected Files</h2>
      <ul>{files_html}</ul>
    </section>
    <details>
      <summary>Implementation notes</summary>
      <pre>{notes}</pre>
    </details>
  </div>
</body>
</html>"##,
        slug = esc(&spec.slug),
        title = esc(&spec.title),
        summary = esc(&spec.summary),
        conclusion = esc(&spec.conclusion),
        risk = esc(&spec.biggest_risk),
        svg_nodes = svg_nodes,
        steps_html = steps_html,
        files_html = files_html,
        notes = esc(&spec.implementation_notes),
    )
}

fn html_escape(input: &str) -> String {
    input
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn standalone_creates_regular_markdown_plan() {
        let tmp = std::env::temp_dir().join(format!("devcode-plan-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let rt = OxRuntime::detect(&tmp, false).await;

        let spec = PlanSpec {
            slug: slugify("Add Retry Middleware"),
            title: "Add Retry Middleware".to_string(),
            summary: "Introduce bounded exponential backoff.".to_string(),
            conclusion: "Add tower retry layer around HTTP calls.".to_string(),
            biggest_risk: "Retrying non-idempotent POST requests.".to_string(),
            files: vec!["src/http.rs".to_string()],
            steps: vec![
                "Add retry policy struct".to_string(),
                "Write unit test for 429 retry".to_string(),
            ],
            implementation_notes: "Guard POST unless idempotency key is set.".to_string(),
        };

        let receipt = rt.save_adaptive_plan(&spec, None).await.unwrap();
        assert!(matches!(receipt.backend, PlanBackendKind::LocalMarkdown));
        assert!(receipt.artifact_path.exists());
        let content = fs::read_to_string(&receipt.artifact_path).unwrap();
        assert!(content.contains("# Add Retry Middleware"));
        let _ = fs::remove_dir_all(&tmp);
    }

    fn sample_spec() -> PlanSpec {
        PlanSpec {
            slug: "add-retry".to_string(),
            title: "Add Retry".to_string(),
            summary: "s".to_string(),
            conclusion: "c".to_string(),
            biggest_risk: "r".to_string(),
            files: vec!["src/http.rs".to_string()],
            steps: vec!["one".to_string()],
            implementation_notes: String::new(),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ledger_save_failure_falls_back_to_local_plan_with_a_warning() {
        // Non-zero exit, and a zero exit whose JSON carries no `plan_id`.
        for (name, script) in [
            (
                "plan-fail",
                "echo 'Error: push failed: not authenticated' >&2; exit 1",
            ),
            ("plan-noid", "echo '{}'"),
        ] {
            let (rt, dir) = crate::test_support::fake_active_runtime(name, script);
            let receipt = rt.save_adaptive_plan(&sample_spec(), None).await.unwrap();
            assert!(matches!(receipt.backend, PlanBackendKind::LocalMarkdown));
            assert!(receipt
                .artifact_path
                .ends_with(".devcode/plans/add-retry.md"));
            assert!(fs::read_to_string(&receipt.artifact_path)
                .unwrap()
                .contains("# Add Retry"));
            let warning = receipt.warning.unwrap();
            assert!(warning.contains("ledger save failed"), "{warning}");
            if name == "plan-fail" {
                assert!(warning.contains("not authenticated"), "{warning}");
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ledger_save_success_reports_plan_id_and_unpushed_share_state() {
        let (rt, dir) = crate::test_support::fake_active_runtime(
            "plan-ok",
            r#"[ "$1 $2" = "plan save" ] || exit 7
echo '{"plan_id":"pln_123","url":"https://sageox.ai/plan/pln_123","share":{"shared":false,"reason":"ledger diverged","fix":"ox sync"}}'"#,
        );
        let receipt = rt.save_adaptive_plan(&sample_spec(), None).await.unwrap();
        match &receipt.backend {
            PlanBackendKind::SageOxLedger {
                plan_id, shared, ..
            } => {
                assert_eq!(plan_id, "pln_123");
                assert!(!shared);
            }
            PlanBackendKind::LocalMarkdown => panic!("expected ledger receipt"),
        }
        let warning = receipt.warning.unwrap();
        assert!(warning.contains("ledger diverged") && warning.contains("ox sync"));
        let _ = fs::remove_dir_all(&dir);
    }
}
