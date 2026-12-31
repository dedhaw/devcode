//! Evidence for a diagnosis task, taken from the failing command itself: which command the task
//! names, and what its output says failed and where. Everything here is pure string work.

use std::path::Path;

use devcode_tools::is_verification_command;

const MAX_COMMAND_CHARS: usize = 300;
/// Longest output line kept in an excerpt before it is cut.
const EXCERPT_MAX_LINE_CHARS: usize = 400;
/// Same per-line cap as the `read_file` tool, so excerpts read identically.
const READ_MAX_LINE_CHARS: usize = 1_000;

/// Flags that make a build / test command rewrite files or never exit.
const UNSAFE_FLAGS: &[&str] = &[
    "--fix",
    "--write",
    "--bless",
    "--accept",
    "--update",
    "--updatesnapshot",
    "--update-snapshots",
    "--snapshot-update",
    "--watch",
    "--watchall",
    "-u",
    "-w",
];

/// Flags whose next word is their value, for reading a command out of running prose.
const VALUE_FLAGS: &[&str] = &[
    "-p",
    "--package",
    "--test",
    "--bin",
    "--example",
    "--features",
    "-F",
    "--manifest-path",
    "--target",
    "--profile",
    "-j",
    "--jobs",
    "-k",
    "-m",
    "-run",
    "-C",
    "--filter",
    "-t",
    "--prefix",
    "-E",
];

/// Extensions that make a bare `path:line:` at the start of an output line a source location.
const SOURCE_EXTENSIONS: &[&str] = &[
    "rs", "py", "go", "ts", "tsx", "js", "jsx", "mjs", "cjs", "mts", "cts", "java", "kt", "swift",
    "c", "h", "cc", "cpp", "hpp", "rb", "php", "cs", "scala", "vue", "svelte", "toml", "json",
    "yaml", "yml",
];

/// A place the failure output points at. `path` is as printed (repo-relative for cargo, pytest
/// and jest; Go test logs print only the file name).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailureLocation {
    pub path: String,
    pub line: Option<usize>,
}

/// What the output of a failed build / test command says.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FailureEvidence {
    /// Failing test names as printed (`tests::name`, `tests/test_x.py::test_name`, `TestName`).
    pub failing_tests: Vec<String>,
    /// Most relevant first: panic, assertion and compiler-error sites, then stack frames, then
    /// files named without a line.
    pub locations: Vec<FailureLocation>,
    /// The failure blocks of the output without progress noise, at most the requested size.
    pub excerpt: String,
}

/// The build / test command a task says is failing, or `None`.
///
/// The result is safe to run unprompted: it is a chain of `cd <relative dir>` and commands
/// `is_verification_command` recognises, with no other command, redirection, substitution,
/// pipe, background job, file-rewriting flag or watch mode.
pub fn failing_command(task: &str) -> Option<String> {
    let (spans, prose) = backticked_spans(task);
    spans
        .iter()
        .find_map(|span| vet_command(span))
        .or_else(|| bare_candidates(&prose).iter().find_map(|c| vet_command(c)))
}

/// Backticked spans in order (inline spans and each line of a fenced block), plus the text
/// with those spans removed.
fn backticked_spans(task: &str) -> (Vec<String>, String) {
    let mut spans = Vec::new();
    let mut prose = String::new();
    for (i, block) in task.split("```").enumerate() {
        if i % 2 == 1 {
            spans.extend(block.lines().map(str::to_string));
            prose.push('\n');
            continue;
        }
        for (j, part) in block.split('`').enumerate() {
            if j % 2 == 1 {
                spans.push(part.to_string());
                prose.push(' ');
            } else {
                prose.push_str(part);
            }
        }
    }
    (spans, prose)
}

fn vet_command(raw: &str) -> Option<String> {
    let cmd = raw.trim();
    let cmd = cmd.strip_prefix("$ ").unwrap_or(cmd).trim();
    if cmd.is_empty() || cmd.len() > MAX_COMMAND_CHARS {
        return None;
    }
    if cmd
        .chars()
        .any(|c| matches!(c, '<' | '>' | '`' | ';' | '|' | '\\') || c.is_control())
        || cmd.contains("$(")
    {
        return None;
    }
    let inner = cmd
        .strip_prefix('(')
        .and_then(|rest| rest.strip_suffix(')'))
        .unwrap_or(cmd);
    let mut runs_verification = false;
    for part in inner.split("&&") {
        let part = part.trim();
        // What is left after splitting at `&&` must be one simple command: a lone `&` would
        // start a second one that `is_verification_command` does not have to recognise.
        if part.is_empty() || part.contains('&') {
            return None;
        }
        let words: Vec<&str> = part.split_whitespace().collect();
        if let ["cd", dir] = words.as_slice() {
            if !is_plain_relative_dir(dir) {
                return None;
            }
        } else if is_verification_command(part) && !has_unsafe_flag(&words) {
            runs_verification = true;
        } else {
            return None;
        }
    }
    runs_verification.then(|| cmd.to_string())
}

fn is_plain_relative_dir(dir: &str) -> bool {
    !dir.starts_with(['/', '~', '-', '$'])
        && !dir.contains(['\\', '"', '\'', '*', '?'])
        && dir.split('/').all(|component| component != "..")
}

fn has_unsafe_flag(words: &[&str]) -> bool {
    words.iter().any(|word| {
        let word = word
            .trim_matches(['"', '\'', '(', ')', '{', '}'])
            .to_ascii_lowercase();
        let flag = word.split('=').next().unwrap_or(&word);
        UNSAFE_FLAGS.contains(&flag)
            || [":fix", ":write", ":watch", ":update", ":format"]
                .iter()
                .any(|suffix| word.contains(suffix))
    })
}

/// Commands written into the prose without backticks: `cargo test -p x is failing`.
fn bare_candidates(prose: &str) -> Vec<String> {
    let words: Vec<&str> = prose.split_whitespace().collect();
    let mut found = Vec::new();
    for start in 0..words.len() {
        let program = words[start]
            .trim_start_matches(['(', '"', '\'', '['])
            .to_ascii_lowercase();
        let next = words.get(start + 1).map(|w| trim_prose_punctuation(w).0);
        let mut plain_budget: usize = match program.as_str() {
            "cargo" | "npm" | "pnpm" | "yarn" | "bun" | "npx" => 1,
            "go" if matches!(next, Some("test" | "build" | "vet")) => 1,
            "python" | "python3" if next == Some("-m") => 0,
            "pytest" | "jest" | "vitest" | "tsc" => 0,
            _ => continue,
        };
        let mut command = vec![program.clone()];
        let mut value_expected = false;
        let mut after_separator = false;
        let mut run_may_follow = program == "vitest";
        for raw in &words[start + 1..] {
            let (word, sentence_ends) = trim_prose_punctuation(raw);
            let accepted = if word.is_empty() {
                false
            } else if value_expected {
                value_expected = false;
                true
            } else if word == "--" {
                after_separator = true;
                true
            } else if word.starts_with('-') {
                value_expected = VALUE_FLAGS.contains(&word);
                true
            } else if !after_separator && plain_budget > 0 && is_subcommand_word(word) {
                plain_budget -= 1;
                // `cargo nextest run`, `npx vitest run`; `npm run <script>`.
                run_may_follow = matches!(word, "nextest" | "vitest");
                if word == "run" && program != "cargo" {
                    plain_budget += 1;
                }
                true
            } else if run_may_follow && word == "run" {
                run_may_follow = false;
                true
            } else {
                looks_like_argument(word)
            };
            if !accepted {
                break;
            }
            command.push(word.to_string());
            if sentence_ends {
                break;
            }
        }
        found.push(command.join(" "));
    }
    found
}

/// Strips the punctuation a sentence puts after a word; true when something was stripped.
fn trim_prose_punctuation(raw: &str) -> (&str, bool) {
    let mut word = raw.trim_end_matches([',', ';', ':', '!', '?', ')', '"', '\'', ']']);
    // One sentence-ending dot, but not the dots of `./...`.
    if word.ends_with('.') && !word.ends_with("..") {
        word = &word[..word.len() - 1];
    }
    (word, word.len() != raw.len())
}

fn is_subcommand_word(word: &str) -> bool {
    word.chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, ':' | '-' | '_'))
}

/// A test filter or path rather than an English word.
fn looks_like_argument(word: &str) -> bool {
    word.contains(['/', '_', '.', ':', '=']) || word.chars().any(|c| c.is_ascii_digit())
}

/// Reads the combined stdout + stderr of a failed build / test command. Absolute paths are
/// never reported as locations; use [`parse_failure_in`] to keep the ones inside the repo.
#[cfg(test)]
pub fn parse_failure(output: &str, max_excerpt_chars: usize) -> FailureEvidence {
    parse(output, None, max_excerpt_chars)
}

/// [`parse_failure`], with absolute paths under `repo_root` reported relative to it.
pub fn parse_failure_in(
    output: &str,
    repo_root: &Path,
    max_excerpt_chars: usize,
) -> FailureEvidence {
    let root = repo_root.to_string_lossy();
    parse(output, Some(root.trim_end_matches('/')), max_excerpt_chars)
}

/// Bare function names of the failing tests (`tests::parses_empty` -> `parses_empty`,
/// `tests/test_x.py::TestC::test_m[a]` -> `test_m`, `TestParse/empty` -> `TestParse`), for
/// finding where a failing test is defined. Names that are not identifiers are left out.
pub fn test_fn_candidates(evidence: &FailureEvidence) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for test in &evidence.failing_tests {
        // A doc test (`src/lib.rs - add (line 5)`) or a jest title has no function to find.
        if test.contains(char::is_whitespace) {
            continue;
        }
        let name = if test.contains("::") {
            let last = test.rsplit("::").next().unwrap_or(test);
            last.split('[').next().unwrap_or(last)
        } else {
            test.split('/').next().unwrap_or(test)
        };
        let is_identifier = name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if is_identifier && !names.iter().any(|n| n == name) {
            names.push(name.to_string());
        }
    }
    names
}

/// The window of `text` around 1-based `line`, numbered the way the `read_file` tool prints
/// lines. Returns the first and last line numbers included, `(0, 0, "")` for empty text.
pub fn excerpt_around(
    text: &str,
    line: usize,
    before: usize,
    after: usize,
) -> (usize, usize, String) {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return (0, 0, String::new());
    }
    let line = line.clamp(1, lines.len());
    let first = line.saturating_sub(before).max(1);
    let last = line.saturating_add(after).min(lines.len());
    let mut body = String::new();
    for (idx, content) in lines[first - 1..last].iter().enumerate() {
        let number = first + idx;
        if content.chars().nth(READ_MAX_LINE_CHARS).is_some() {
            let shown: String = content.chars().take(READ_MAX_LINE_CHARS).collect();
            body.push_str(&format!(
                "{number:>4} | {shown}...[line truncated: {} chars total]\n",
                content.chars().count()
            ));
        } else {
            body.push_str(&format!("{number:>4} | {content}\n"));
        }
    }
    (first, last, body)
}

/// How directly a location points at the failure; lower sorts first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Tier {
    Site,
    Frame,
    File,
}

struct Collector<'a> {
    repo_root: Option<&'a str>,
    tests: Vec<String>,
    locations: Vec<(Tier, FailureLocation)>,
}

impl Collector<'_> {
    fn test(&mut self, name: &str) {
        let name = name.trim();
        if !name.is_empty() && !self.tests.iter().any(|t| t == name) {
            self.tests.push(name.to_string());
        }
    }

    /// Records `path[:line[:col]]`; false when it is not a location inside the repo.
    fn location(&mut self, tier: Tier, raw: &str) -> bool {
        let Some((path, line)) = split_location(raw) else {
            return false;
        };
        let Some(path) = repo_path(path, self.repo_root) else {
            return false;
        };
        self.locations.push((tier, FailureLocation { path, line }));
        true
    }

    fn finish(mut self) -> (Vec<String>, Vec<FailureLocation>) {
        // Stable: within a tier the output's own order is kept.
        self.locations.sort_by_key(|(tier, _)| *tier);
        let mut locations: Vec<FailureLocation> = Vec::new();
        for (_, location) in self.locations {
            let covered = locations.iter().any(|seen| {
                seen.path == location.path
                    && (location.line.is_none() || seen.line == location.line)
            });
            if !covered {
                locations.push(location);
            }
        }
        // A file named without a line adds nothing once one of its lines is known.
        let with_line: Vec<String> = locations
            .iter()
            .filter(|l| l.line.is_some())
            .map(|l| l.path.clone())
            .collect();
        locations.retain(|l| l.line.is_some() || !with_line.contains(&l.path));
        (self.tests, locations)
    }
}

fn parse(output: &str, repo_root: Option<&str>, max_excerpt_chars: usize) -> FailureEvidence {
    let clean = strip_ansi(output);
    let mut collector = Collector {
        repo_root,
        tests: Vec::new(),
        locations: Vec::new(),
    };
    let mut in_error_diagnostic = true;
    let mut in_failures_list = false;
    for line in clean.lines() {
        let trimmed = line.trim();

        if in_failures_list {
            if trimmed.is_empty() {
                continue;
            }
            if line.starts_with("    ") && !trimmed.contains(' ') {
                collector.test(trimmed);
                continue;
            }
            in_failures_list = false;
        }
        if trimmed == "failures:" {
            in_failures_list = true;
            continue;
        }

        if line.starts_with("error") {
            in_error_diagnostic = true;
        } else if line.starts_with("warning") {
            in_error_diagnostic = false;
        }

        if let Some((_, rest)) = trimmed.split_once("panicked at ") {
            // 2021+: `panicked at src/a.rs:12:5:`; before: `panicked at 'msg', src/a.rs:12:5`.
            let site = if rest.starts_with('\'') {
                rest.rsplit_once("', ").map_or("", |(_, site)| site)
            } else {
                rest
            };
            collector.location(Tier::Site, site);
        } else if let Some(site) = trimmed.strip_prefix("--> ") {
            let tier = if in_error_diagnostic {
                Tier::Site
            } else {
                Tier::Frame
            };
            collector.location(tier, site);
        } else if let Some(site) = trimmed.strip_prefix("::: ") {
            collector.location(Tier::Frame, site);
        } else if let Some(name) = trimmed
            .strip_prefix("---- ")
            .and_then(|rest| rest.strip_suffix(" ----"))
            .and_then(|rest| {
                rest.strip_suffix(" stdout")
                    .or_else(|| rest.strip_suffix(" stderr"))
            })
        {
            collector.test(name);
            rust_doctest_location(&mut collector, name);
        } else if let Some(name) = trimmed
            .strip_prefix("test ")
            .and_then(|rest| rest.split_once(" ... FAILED"))
            .map(|(name, _)| name)
        {
            let name = name.strip_suffix(" - should panic").unwrap_or(name);
            collector.test(name);
            rust_doctest_location(&mut collector, name);
        } else if trimmed.starts_with("FAIL [") {
            // cargo-nextest: `FAIL [   0.005s] my-crate tests::name`.
            if let Some(name) = trimmed.split_whitespace().last() {
                collector.test(name);
            }
        } else if let Some(rest) = trimmed.strip_prefix("--- FAIL: ") {
            if let Some(name) = rest.split_whitespace().next() {
                collector.test(name);
            }
        } else if let Some(rest) = trimmed
            .strip_prefix("FAILED ")
            .or_else(|| trimmed.strip_prefix("ERROR "))
        {
            // pytest summary: `FAILED tests/test_x.py::test_name - assert 1 == 2`.
            let node = rest.split(" - ").next().unwrap_or(rest).trim();
            let file = node.split("::").next().unwrap_or(node);
            if (node.contains("::") || file.ends_with(".py"))
                && collector.location(Tier::File, file)
                && node.contains("::")
            {
                collector.test(node);
            }
        } else if let Some(rest) = jest_fail_line(line) {
            // jest: `FAIL src/x.test.ts`; vitest: `FAIL  src/x.test.ts > suite > name`.
            let mut parts = rest.splitn(2, " > ");
            let file = parts.next().unwrap_or(rest);
            let file = file.split_whitespace().next().unwrap_or(file);
            if collector.location(Tier::File, file) {
                if let Some(name) = parts.next() {
                    collector.test(name);
                }
            }
        } else if let Some(name) = trimmed.strip_prefix("● ") {
            let name = name.trim();
            let is_notice = [
                "Console",
                "Test suite failed to run",
                "Validation Warning",
                "Deprecation Warning",
                "Cannot log after tests are done",
            ]
            .iter()
            .any(|notice| name.starts_with(notice));
            if !is_notice {
                collector.test(name);
            }
        } else if let Some(rest) = trimmed.strip_prefix("File \"") {
            // Python traceback: `File "pkg/mod.py", line 12, in fn`.
            if let Some((path, tail)) = rest.split_once("\", line ") {
                let number: String = tail.chars().take_while(char::is_ascii_digit).collect();
                collector.location(Tier::Frame, &format!("{path}:{number}"));
            }
        } else if let Some(rest) = trimmed
            .strip_prefix("at ")
            .or_else(|| trimmed.strip_prefix("❯ "))
        {
            // JS `at fn (src/x.ts:12:5)`, vitest `❯ src/x.ts:12:5`, Rust backtrace `at ./src/a.rs:12:5`.
            let site = match (rest.rfind('('), rest.strip_suffix(')')) {
                (Some(open), Some(inner)) => &inner[open + 1..],
                _ => rest.split_whitespace().last().unwrap_or(rest),
            };
            collector.location(Tier::Frame, site);
        } else if let Some(token) = trimmed.split_whitespace().next() {
            leading_location(&mut collector, token, trimmed);
        }
    }

    let (failing_tests, locations) = collector.finish();
    let has_failure_signal = !failing_tests.is_empty()
        || clean
            .lines()
            .any(|l| l.starts_with("error") || l.contains("panicked at "));
    FailureEvidence {
        failing_tests,
        locations,
        excerpt: build_excerpt(&clean, has_failure_signal, max_excerpt_chars),
    }
}

/// `test src/lib.rs - add (line 5) ... FAILED` names the file and line of a doc test.
fn rust_doctest_location(collector: &mut Collector<'_>, name: &str) {
    let Some((file, rest)) = name.split_once(" - ") else {
        return;
    };
    let Some((_, tail)) = rest.rsplit_once("(line ") else {
        return;
    };
    let number: String = tail.chars().take_while(char::is_ascii_digit).collect();
    collector.location(Tier::Site, &format!("{file}:{number}"));
}

/// The text after jest's / vitest's `FAIL` badge. Go's `FAIL\tpkg\t0.01s` is not one.
fn jest_fail_line(line: &str) -> Option<&str> {
    let rest = line.trim().strip_prefix("FAIL")?;
    (rest.starts_with(' ') && !line.contains('\t')).then(|| rest.trim())
}

/// A line that opens with `path:line:` — pytest (`x.py:12: AssertionError`), Go
/// (`x_test.go:12: msg`, `./x.go:12:5: undefined`), tsc (`x.ts(12,5): error`, `x.ts:12:5 - error`).
fn leading_location(collector: &mut Collector<'_>, token: &str, line: &str) {
    let site = match token.split_once('(') {
        // tsc: `src/x.ts(12,5):`.
        Some((path, position)) if position.ends_with("):") || position.ends_with(')') => {
            let number: String = position.chars().take_while(char::is_ascii_digit).collect();
            format!("{path}:{number}")
        }
        Some(_) => return,
        None => token.to_string(),
    };
    let Some((path, Some(_))) = split_location(&site) else {
        return;
    };
    let extension = path.rsplit('.').next().unwrap_or("");
    if !SOURCE_EXTENSIONS.contains(&extension) {
        return;
    }
    // pytest prints the frames that led to the failing line as `path.py:12: in caller`.
    let tier = if line[token.len()..].trim_start().starts_with("in ") {
        Tier::Frame
    } else {
        Tier::Site
    };
    collector.location(tier, &site);
}

/// Splits `path:line[:col][:]` into the path and its line; a bare path has no line.
fn split_location(raw: &str) -> Option<(&str, Option<usize>)> {
    let raw = raw
        .trim()
        .trim_matches(['(', ')', '"', '\'', '[', ']', ','])
        .trim_end_matches(':');
    let raw = raw.strip_prefix("file://").unwrap_or(raw);
    let mut path = raw;
    let mut line = None;
    for _ in 0..2 {
        let Some((head, tail)) = path.rsplit_once(':') else {
            break;
        };
        if head.is_empty() || tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) {
            break;
        }
        // The leftmost of `line:col` is the line.
        line = tail.parse::<usize>().ok().filter(|n| *n > 0);
        path = head;
    }
    (!path.is_empty()).then_some((path, line))
}

/// The path as a repo-relative one, or `None` for dependency, toolchain and outside paths.
fn repo_path(path: &str, repo_root: Option<&str>) -> Option<String> {
    let mut path = path;
    if let Some(root) = repo_root.filter(|root| !root.is_empty()) {
        if let Some(inside) = path
            .strip_prefix(root)
            .and_then(|rest| rest.strip_prefix('/'))
        {
            path = inside;
        }
    }
    while let Some(rest) = path.strip_prefix("./") {
        path = rest;
    }
    let is_absolute = path.starts_with(['/', '\\', '~'])
        || path.as_bytes().get(1) == Some(&b':')
        || path.contains("://");
    let outside = [
        ".cargo/registry/",
        ".cargo/git/",
        "rustc/",
        "rustlib/",
        "node_modules/",
        "site-packages/",
        "dist-packages/",
    ]
    .iter()
    .any(|marker| path.starts_with(marker) || path.contains(&format!("/{marker}")));
    if is_absolute
        || outside
        || path.starts_with("node:")
        || path.split('/').any(|component| component == "..")
        || path
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '<' | '>' | '(' | ')' | '"' | '\'' | '`'))
    {
        return None;
    }
    let file = path.rsplit('/').next().unwrap_or(path);
    let (stem, extension) = file.rsplit_once('.')?;
    let has_extension = !stem.is_empty()
        && (1..=6).contains(&extension.len())
        && extension.chars().all(|c| c.is_ascii_alphanumeric());
    has_extension.then(|| path.to_string())
}

fn strip_ansi(text: &str) -> String {
    if !text.contains('\u{1b}') {
        return text.replace('\r', "");
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            continue;
        }
        if c != '\u{1b}' {
            out.push(c);
            continue;
        }
        if chars.peek() == Some(&'[') {
            chars.next();
            // CSI: parameters, then one final byte in `@`..=`~`.
            for next in chars.by_ref() {
                if ('@'..='~').contains(&next) {
                    break;
                }
            }
        } else {
            chars.next();
        }
    }
    out
}

/// Cargo, test-harness and runner lines that say nothing about the failure.
fn is_noise(trimmed: &str) -> bool {
    const PROGRESS: &[&str] = &[
        "Compiling ",
        "Checking ",
        "Building ",
        "Finished ",
        "Running ",
        "Doc-tests ",
        "Downloading ",
        "Downloaded ",
        "Updating ",
        "Locking ",
        "Fresh ",
        "Blocking waiting ",
        "note: run with `RUST_BACKTRACE",
        "note: Run with `RUST_BACKTRACE",
        "=== RUN",
        "=== PAUSE",
        "=== CONT",
        "--- PASS",
        "--- SKIP",
        "PASS ",
        "ok  \t",
        "ok \t",
        "✓ ",
        "√ ",
        "platform ",
        "rootdir: ",
        "cachedir: ",
        "plugins: ",
        "configfile: ",
        "collected ",
        "collecting ",
        "test result: ok.",
    ];
    if PROGRESS.iter().any(|prefix| trimmed.starts_with(prefix)) || trimmed == "PASS" {
        return true;
    }
    if trimmed.starts_with("test ")
        && (trimmed.ends_with(" ... ok") || trimmed.ends_with(" ... ignored"))
    {
        return true;
    }
    if trimmed.starts_with("running ") && trimmed.ends_with(" tests") || trimmed == "running 1 test"
    {
        return true;
    }
    // pytest progress (`tests/test_a.py ..F.  [ 50%]`) and verbose passes.
    trimmed.ends_with("%]") || trimmed.ends_with(" PASSED") || trimmed.contains(" PASSED ")
}

fn build_excerpt(clean: &str, drop_warnings: bool, max_chars: usize) -> String {
    let mut kept: Vec<String> = Vec::new();
    let mut in_warning = false;
    for line in clean.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            in_warning = false;
            if kept.last().is_some_and(|last| !last.is_empty()) {
                kept.push(String::new());
            }
            continue;
        }
        if drop_warnings && line.starts_with("warning") {
            in_warning = true;
        } else if line.starts_with("error") {
            in_warning = false;
        }
        if in_warning || is_noise(trimmed) {
            continue;
        }
        let line = line.trim_end();
        if line.chars().nth(EXCERPT_MAX_LINE_CHARS).is_some() {
            let shown: String = line.chars().take(EXCERPT_MAX_LINE_CHARS).collect();
            kept.push(format!("{shown}..."));
        } else {
            kept.push(line.to_string());
        }
    }
    while kept.last().is_some_and(String::is_empty) {
        kept.pop();
    }
    cap_lines(&kept, max_chars)
}

/// Joins the lines; over the cap, keeps the head and the tail (where the first failure and
/// the summary are) around a marker.
fn cap_lines(lines: &[String], max_chars: usize) -> String {
    let full = lines.join("\n");
    if full.len() <= max_chars {
        return full;
    }
    const MARKER_RESERVE: usize = 40;
    if max_chars <= MARKER_RESERVE * 2 {
        let mut end = max_chars;
        while !full.is_char_boundary(end) {
            end -= 1;
        }
        return full[..end].to_string();
    }
    let budget = max_chars - MARKER_RESERVE;
    let head_budget = budget * 2 / 3;
    let mut head_end = 0;
    let mut used = 0;
    while head_end < lines.len() && used + lines[head_end].len() < head_budget {
        used += lines[head_end].len() + 1;
        head_end += 1;
    }
    let mut tail_start = lines.len();
    while tail_start > head_end && used + lines[tail_start - 1].len() < budget {
        used += lines[tail_start - 1].len() + 1;
        tail_start -= 1;
    }
    let mut out = String::new();
    for line in &lines[..head_end] {
        out.push_str(line);
        out.push('\n');
    }
    out.push_str(&format!(
        "[... {} lines omitted ...]",
        tail_start - head_end
    ));
    for line in &lines[tail_start..] {
        out.push('\n');
        out.push_str(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loc(path: &str, line: usize) -> FailureLocation {
        FailureLocation {
            path: path.to_string(),
            line: Some(line),
        }
    }

    fn file(path: &str) -> FailureLocation {
        FailureLocation {
            path: path.to_string(),
            line: None,
        }
    }

    #[test]
    fn failing_command_takes_the_first_backticked_build_or_test_command() {
        for (task, expected) in [
            (
                "`cargo test -p devcode-core` is failing, find the bug and fix it",
                "cargo test -p devcode-core",
            ),
            (
                "The `parse_config` function is wrong; `cargo test --offline -p x` should pass",
                "cargo test --offline -p x",
            ),
            (
                "Fix it so `cd web && npm test` passes",
                "cd web && npm test",
            ),
            (
                "`RUSTFLAGS=\"-D warnings\" cargo build` breaks on main",
                "RUSTFLAGS=\"-D warnings\" cargo build",
            ),
            (
                "`timeout 300 cargo nextest run -p core` hangs then fails",
                "timeout 300 cargo nextest run -p core",
            ),
            (
                "Why does `pytest tests/test_api.py -k login` fail?",
                "pytest tests/test_api.py -k login",
            ),
            ("`go test ./...` is red", "go test ./..."),
            ("`pnpm run test:unit` fails in CI", "pnpm run test:unit"),
            (
                "`cargo fmt --check && cargo clippy --all-targets -- -D warnings` fails",
                "cargo fmt --check && cargo clippy --all-targets -- -D warnings",
            ),
            (
                "Tests fail:\n```bash\n$ cargo test -p devcode-router --offline\n```\nplease fix",
                "cargo test -p devcode-router --offline",
            ),
            (
                "`(cd crates/x && cargo test)` fails",
                "(cd crates/x && cargo test)",
            ),
        ] {
            assert_eq!(failing_command(task).as_deref(), Some(expected), "{task}");
        }
    }

    #[test]
    fn failing_command_never_returns_anything_but_a_build_or_test_command() {
        for task in [
            "`git status` shows a mess, fix it",
            "`rm -rf target` then figure out why the build fails",
            "`rm -rf target; cargo test` is failing",
            "`rm -rf target && cargo test` is failing",
            "`cargo test && git push` is failing",
            "`cargo test > out.txt` is failing",
            "`cargo test 2>&1 | tee log` is failing",
            "`cargo test < input` is failing",
            "`cargo test -p $(cat name)` is failing",
            "`FOO=$(whoami) cargo test` is failing",
            "`cargo test & rm -rf x` is failing",
            "`cargo test || rm -rf x` is failing",
            "`bash -c 'rm -rf x; cargo test'` is failing",
            "`cd .. && cargo test` is failing",
            "`cd /etc && cargo test` is failing",
            "`cd ~/other && cargo test` is failing",
            "`cd web` and look around",
            "`cargo clippy --fix` leaves errors",
            "`npm run lint:fix` leaves errors",
            "`npm run lint -- --fix` leaves errors",
            "`npx jest --watch` shows failures",
            "`npx jest -u` shows failures",
            "`cargo run` crashes",
            "`grep -rn \"cargo test\" .` finds nothing",
            "the function `foo` returns the wrong value",
            "nothing here names a command",
        ] {
            assert_eq!(failing_command(task), None, "{task}");
        }
        // Each line of a fenced block is vetted on its own.
        assert_eq!(
            failing_command("```\nrm -rf x\ncargo test\n```\nthen `echo hi`").as_deref(),
            Some("cargo test")
        );
        assert_eq!(failing_command("`cargo test \\; rm -rf x` fails"), None);
        assert_eq!(
            failing_command(&format!("`cargo test {}`", "a".repeat(400))),
            None
        );
        assert_eq!(failing_command("`cargo test\nrm -rf x` fails"), None);
    }

    #[test]
    fn failing_command_reads_a_bare_invocation_out_of_prose() {
        for (task, expected) in [
            (
                "cargo test -p devcode-core is failing, find the bug and fix it",
                Some("cargo test -p devcode-core"),
            ),
            ("Cargo test fails on main.", Some("cargo test")),
            (
                "cargo test --offline is failing",
                Some("cargo test --offline"),
            ),
            (
                "cargo test -p core tests::parses_empty fails",
                Some("cargo test -p core tests::parses_empty"),
            ),
            ("why does go test ./... fail?", Some("go test ./...")),
            ("npm test is broken.", Some("npm test")),
            ("pnpm run test:unit fails", Some("pnpm run test:unit")),
            (
                "python -m pytest tests/test_api.py fails with a KeyError",
                Some("python -m pytest tests/test_api.py"),
            ),
            ("the pytest suite is red", Some("pytest")),
            (
                "cargo nextest run -p core is failing",
                Some("cargo nextest run -p core"),
            ),
            ("(cargo check) reports an error", Some("cargo check")),
            ("npx vitest run fails", Some("npx vitest run")),
            ("npx vitest is failing", Some("npx vitest")),
            ("npm run is confusing", None),
            ("the cargo workspace is broken", None),
            ("make the tests pass", None),
            ("go fix the parser", None),
            ("cargo run panics at startup", None),
            ("npm install fails", None),
        ] {
            assert_eq!(failing_command(task).as_deref(), expected, "{task}");
        }
    }

    #[test]
    fn a_rejected_backticked_span_is_not_rescued_by_the_prose_scan() {
        assert_eq!(
            failing_command("`rm -rf x; cargo test` is failing but cargo is fine"),
            None
        );
        // A span that is no command at all still lets a bare one through.
        assert_eq!(
            failing_command("`parse_config` is wrong and cargo test -p core fails").as_deref(),
            Some("cargo test -p core")
        );
    }

    const RUST_TEST_OUTPUT: &str = "\
   Compiling devcode-core v0.1.0 (/Users/me/repo/crates/devcode-core)
warning: unused variable: `x`
  --> crates/devcode-core/src/noise.rs:3:9
   |
 3 |     let x = 1;
   |         ^ help: if this is intentional, prefix it with an underscore: `_x`

    Finished `test` profile [unoptimized + debuginfo] target(s) in 3.21s
     Running unittests src/lib.rs (target/debug/deps/devcode_core-0a1b2c3d4e5f)

running 4 tests
test session::tests::keeps_recent ... ok
test session::tests::compacts_old_messages ... FAILED
test config::tests::default_is_valid ... ok
test config::tests::rejects_zero - should panic ... FAILED

failures:

---- session::tests::compacts_old_messages stdout ----

thread 'session::tests::compacts_old_messages' panicked at crates/devcode-core/src/session.rs:412:9:
assertion `left == right` failed
  left: 3
 right: 2
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace

---- config::tests::rejects_zero stdout ----
thread 'config::tests::rejects_zero' panicked at /Users/me/.cargo/registry/src/index.crates.io-6f17d22bba15001f/serde_json-1.0.108/src/de.rs:99:5:
note: test did not panic as expected

failures:
    config::tests::rejects_zero
    session::tests::compacts_old_messages

test result: FAILED. 2 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s

error: test failed, to rerun pass `-p devcode-core --lib`
";

    #[test]
    fn rust_test_panics() {
        let evidence = parse_failure(RUST_TEST_OUTPUT, 4_000);
        assert_eq!(
            evidence.failing_tests,
            [
                "session::tests::compacts_old_messages",
                "config::tests::rejects_zero"
            ]
        );
        // The warning's file is only a secondary location; the registry path is none at all.
        assert_eq!(
            evidence.locations,
            [
                loc("crates/devcode-core/src/session.rs", 412),
                loc("crates/devcode-core/src/noise.rs", 3)
            ]
        );
        assert_eq!(
            test_fn_candidates(&evidence),
            ["compacts_old_messages", "rejects_zero"]
        );

        let excerpt = &evidence.excerpt;
        for kept in [
            "---- session::tests::compacts_old_messages stdout ----",
            "panicked at crates/devcode-core/src/session.rs:412:9:",
            "assertion `left == right` failed",
            "  left: 3",
            " right: 2",
            "failures:\n    config::tests::rejects_zero",
            "test session::tests::compacts_old_messages ... FAILED",
            "test result: FAILED. 2 passed; 2 failed",
        ] {
            assert!(excerpt.contains(kept), "missing {kept:?} in:\n{excerpt}");
        }
        for dropped in [
            "Compiling",
            "Finished",
            "Running unittests",
            "running 4 tests",
            "... ok",
            "unused variable",
            "noise.rs",
            "RUST_BACKTRACE",
            "\n\n\n",
        ] {
            assert!(
                !excerpt.contains(dropped),
                "kept {dropped:?} in:\n{excerpt}"
            );
        }
    }

    #[test]
    fn rust_old_panic_form_doc_tests_and_backtraces() {
        let output = "\
running 1 test
test tests::old_style ... FAILED

failures:

---- tests::old_style stdout ----
thread 'tests::old_style' panicked at 'index out of bounds: the len is 3, but the index is 7', src/buffer.rs:58:13
stack backtrace:
   0: rust_begin_unwind
             at /rustc/90b35a6239c3d8bdabc530a6a0816f7ff89a0aaf/library/std/src/panicking.rs:645:5
   1: mycrate::buffer::get
             at ./src/buffer.rs:58:13
   2: mycrate::tests::old_style
             at ./src/lib.rs:140:9

failures:
    tests::old_style

test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out

   Doc-tests mycrate

running 1 test
test src/lib.rs - add (line 12) ... FAILED

failures:

---- src/lib.rs - add (line 12) stdout ----
Test executable failed (exit status: 101).
";
        let evidence = parse_failure(output, 4_000);
        assert_eq!(
            evidence.failing_tests,
            ["tests::old_style", "src/lib.rs - add (line 12)"]
        );
        assert_eq!(
            evidence.locations,
            [
                loc("src/buffer.rs", 58),
                loc("src/lib.rs", 12),
                loc("src/lib.rs", 140)
            ]
        );
        // The doc test has no function to look for.
        assert_eq!(test_fn_candidates(&evidence), ["old_style"]);
    }

    #[test]
    fn rustc_and_clippy_diagnostics() {
        let output = "\
    Checking devcode-router v0.1.0 (/Users/me/repo/crates/devcode-router)
warning: unused import: `std::fmt`
 --> crates/devcode-router/src/fmt.rs:1:5
  |
1 | use std::fmt;
  |     ^^^^^^^^

error[E0308]: mismatched types
   --> crates/devcode-router/src/lib.rs:1204:27
    |
1204 |     let budget: usize = \"four\";
    |                 -----   ^^^^^^ expected `usize`, found `&str`
    |                 |
    |                 expected due to this

error: this `if` has identical blocks
  --> crates/devcode-router/src/plan.rs:88:21
   |
88 |       if ready { go() } else { go() }
   |
  ::: crates/devcode-router/src/macros.rs:7:1
   = note: `-D clippy::if-same-then-else` implied by `-D warnings`

error[E0599]: no method named `len` found
  --> /Users/me/.cargo/registry/src/index.crates.io-6f17d22bba15001f/tokio-1.35.0/src/lib.rs:10:1

For more information about this error, try `rustc --explain E0308`.
error: could not compile `devcode-router` (lib) due to 3 previous errors; 1 warning emitted
";
        let evidence = parse_failure(output, 4_000);
        assert!(evidence.failing_tests.is_empty());
        assert_eq!(
            evidence.locations,
            [
                loc("crates/devcode-router/src/lib.rs", 1204),
                loc("crates/devcode-router/src/plan.rs", 88),
                loc("crates/devcode-router/src/fmt.rs", 1),
                loc("crates/devcode-router/src/macros.rs", 7),
            ]
        );
        let excerpt = &evidence.excerpt;
        assert!(excerpt.contains(
            "error[E0308]: mismatched types\n   --> crates/devcode-router/src/lib.rs:1204:27"
        ));
        assert!(excerpt.contains("expected `usize`, found `&str`"));
        assert!(excerpt.contains("could not compile `devcode-router`"));
        assert!(!excerpt.contains("Checking"), "{excerpt}");
        assert!(!excerpt.contains("unused import"), "{excerpt}");
        assert!(excerpt.starts_with("error[E0308]"), "{excerpt}");
    }

    #[test]
    fn pytest_output() {
        let output = "\
============================= test session starts ==============================
platform darwin -- Python 3.12.1, pytest-8.0.0, pluggy-1.4.0
rootdir: /Users/me/repo
collected 5 items

tests/test_api.py ..F.                                                   [ 80%]
tests/test_models.py F                                                   [100%]

=================================== FAILURES ===================================
__________________________________ test_login __________________________________

client = <Client>

    def test_login(client):
        response = client.post('/login')
>       assert response.status_code == 200
E       assert 500 == 200
E        +  where 500 = <Response [500]>.status_code

tests/test_api.py:41: AssertionError
___________________________ TestUser.test_name[a-b] ____________________________
app/models.py:17: in full_name
    return self.first + self.last
/usr/lib/python3.12/site-packages/sqlalchemy/orm/attributes.py:566: in __get__
    return self.impl.get(state, dict_)
E   TypeError: can only concatenate str (not \"NoneType\") to str

app/models.py:17: TypeError
=========================== short test summary info ============================
FAILED tests/test_api.py::test_login - assert 500 == 200
FAILED tests/test_models.py::TestUser::test_name[a-b] - TypeError: can only concatenate
ERROR tests/test_broken.py - ImportError: cannot import name 'x'
========================= 2 failed, 3 passed in 0.31s ==========================
";
        let evidence = parse_failure(output, 4_000);
        assert_eq!(
            evidence.failing_tests,
            [
                "tests/test_api.py::test_login",
                "tests/test_models.py::TestUser::test_name[a-b]"
            ]
        );
        assert_eq!(
            evidence.locations,
            [
                loc("tests/test_api.py", 41),
                loc("app/models.py", 17),
                file("tests/test_models.py"),
                file("tests/test_broken.py"),
            ]
        );
        assert_eq!(test_fn_candidates(&evidence), ["test_login", "test_name"]);
        let excerpt = &evidence.excerpt;
        assert!(excerpt.contains(">       assert response.status_code == 200"));
        assert!(excerpt.contains("E       assert 500 == 200"));
        assert!(excerpt.contains("FAILED tests/test_api.py::test_login"));
        assert!(!excerpt.contains("[ 80%]"), "{excerpt}");
        assert!(!excerpt.contains("rootdir"), "{excerpt}");
        assert!(!excerpt.contains("collected"), "{excerpt}");
    }

    #[test]
    fn python_unittest_traceback() {
        let output = "\
F.
======================================================================
FAIL: test_total (tests.test_cart.CartTest.test_total)
----------------------------------------------------------------------
Traceback (most recent call last):
  File \"/Users/me/repo/tests/test_cart.py\", line 22, in test_total
    self.assertEqual(cart.total(), 30)
  File \"/usr/lib/python3.12/unittest/case.py\", line 885, in assertEqual
    assertion_func(first, second, msg=msg)
AssertionError: 20 != 30

FAILED (failures=1)
";
        assert!(parse_failure(output, 4_000).locations.is_empty());
        let evidence = parse_failure_in(output, Path::new("/Users/me/repo/"), 4_000);
        assert_eq!(evidence.locations, [loc("tests/test_cart.py", 22)]);
        assert!(evidence.excerpt.contains("AssertionError: 20 != 30"));
    }

    #[test]
    fn go_test_output() {
        let output = "\
=== RUN   TestParse
=== RUN   TestParse/empty
    parser_test.go:27: got 3 tokens, want 0
--- FAIL: TestParse (0.00s)
    --- FAIL: TestParse/empty (0.00s)
=== RUN   TestFormat
--- PASS: TestFormat (0.00s)
FAIL
FAIL\tgopkg.in/example/yaml.v3\t0.004s
ok  \texample.com/mod/other\t0.002s
# example.com/mod/broken [example.com/mod/broken.test]
./broken.go:14:9: undefined: missing
FAIL\texample.com/mod/broken [build failed]
";
        let evidence = parse_failure(output, 4_000);
        assert_eq!(evidence.failing_tests, ["TestParse", "TestParse/empty"]);
        assert_eq!(
            evidence.locations,
            [loc("parser_test.go", 27), loc("broken.go", 14)]
        );
        assert_eq!(test_fn_candidates(&evidence), ["TestParse"]);
        let excerpt = &evidence.excerpt;
        assert!(excerpt.contains("parser_test.go:27: got 3 tokens, want 0"));
        assert!(excerpt.contains("--- FAIL: TestParse (0.00s)"));
        assert!(excerpt.contains("./broken.go:14:9: undefined: missing"));
        assert!(!excerpt.contains("=== RUN"), "{excerpt}");
        assert!(!excerpt.contains("--- PASS"), "{excerpt}");
        assert!(!excerpt.contains("example.com/mod/other"), "{excerpt}");
    }

    #[test]
    fn jest_output() {
        let output = "\
PASS src/util.test.ts
FAIL src/cart.test.ts
  Console

  ● cart › adds line totals

    expect(received).toBe(expected) // Object.is equality

    Expected: 30
    Received: 20

      10 |   const cart = new Cart();
    > 11 |   expect(cart.total()).toBe(30);
         |                        ^

      at Object.<anonymous> (src/cart.test.ts:11:24)
      at Cart.total (/Users/me/repo/src/cart.ts:40:11)
      at processTicksAndRejections (node:internal/process/task_queues:95:5)
      at Promise.then.completed (node_modules/jest-circus/build/utils.js:298:28)

Tests:       1 failed, 3 passed, 4 total
";
        let evidence = parse_failure_in(output, Path::new("/Users/me/repo"), 4_000);
        assert_eq!(evidence.failing_tests, ["cart › adds line totals"]);
        assert_eq!(
            evidence.locations,
            [loc("src/cart.test.ts", 11), loc("src/cart.ts", 40)]
        );
        assert!(test_fn_candidates(&evidence).is_empty());
        assert!(evidence.excerpt.contains("Expected: 30"));
        assert!(!evidence.excerpt.contains("PASS src/util.test.ts"));

        // Without the repo root an absolute path cannot be placed, so it is not a location.
        assert_eq!(
            parse_failure(output, 4_000).locations,
            [loc("src/cart.test.ts", 11)]
        );
    }

    #[test]
    fn vitest_and_tsc_output() {
        let output = "\
 ✓ src/util.test.ts (3 tests) 4ms
 ❯ src/cart.test.ts (2 tests | 1 failed) 9ms

⎯⎯⎯⎯⎯⎯⎯ Failed Tests 1 ⎯⎯⎯⎯⎯⎯⎯

 FAIL  src/cart.test.ts > cart > adds line totals
AssertionError: expected 20 to be 30 // Object.is equality
 ❯ src/cart.test.ts:11:24
 ❯ Cart.total file:///Users/me/repo/src/cart.ts:40:11
 ❯ node_modules/vitest/dist/chunk.js:10:2

src/api.ts(7,3): error TS2322: Type 'string' is not assignable to type 'number'.
src/view.tsx:19:5 - error TS2304: Cannot find name 'props'.
";
        let evidence = parse_failure_in(output, Path::new("/Users/me/repo"), 4_000);
        assert_eq!(evidence.failing_tests, ["cart > adds line totals"]);
        assert_eq!(
            evidence.locations,
            [
                loc("src/api.ts", 7),
                loc("src/view.tsx", 19),
                loc("src/cart.test.ts", 11),
                loc("src/cart.ts", 40),
            ]
        );
    }

    #[test]
    fn locations_outside_the_repo_are_dropped_and_duplicates_merged() {
        let output = "\
thread 'a' panicked at src/a.rs:12:5:
thread 'b' panicked at src/a.rs:12:5:
thread 'c' panicked at /rustc/90b35a6239c3d8bdabc530a6a0816f7ff89a0aaf/library/core/src/option.rs:1:1:
thread 'd' panicked at /Users/me/.cargo/git/checkouts/dep-1a2b/src/lib.rs:4:4:
thread 'e' panicked at ../sibling/src/lib.rs:4:4:
thread 'f' panicked at /Users/other/project/src/lib.rs:4:4:
thread 'g' panicked at src/a.rs:30:1:
example.com:8080: connection refused
12:30:45: tick
";
        let evidence = parse_failure_in(output, Path::new("/Users/me/repo"), 4_000);
        assert_eq!(
            evidence.locations,
            [loc("src/a.rs", 12), loc("src/a.rs", 30)]
        );
        assert!(evidence.failing_tests.is_empty());
    }

    #[test]
    fn ansi_colour_and_carriage_returns_are_ignored() {
        let output = "\u{1b}[1m\u{1b}[31merror[E0425]\u{1b}[0m: cannot find value `x`\r\n  \u{1b}[34m-->\u{1b}[0m src/main.rs:3:5\r\n";
        let evidence = parse_failure(output, 4_000);
        assert_eq!(evidence.locations, [loc("src/main.rs", 3)]);
        assert_eq!(
            evidence.excerpt,
            "error[E0425]: cannot find value `x`\n  --> src/main.rs:3:5"
        );
    }

    #[test]
    fn excerpt_is_capped_keeping_head_and_tail() {
        let mut output = String::from("error[E0308]: first error\n  --> src/a.rs:1:1\n");
        for i in 0..400 {
            output.push_str(&format!("error: filler diagnostic number {i}\n"));
        }
        output.push_str("error: could not compile `x` due to 401 previous errors\n");
        let evidence = parse_failure(&output, 600);
        let excerpt = &evidence.excerpt;
        assert!(excerpt.len() <= 600, "{}", excerpt.len());
        assert!(excerpt.len() > 450, "{}", excerpt.len());
        assert!(excerpt.starts_with("error[E0308]: first error\n  --> src/a.rs:1:1\n"));
        assert!(excerpt.ends_with("error: could not compile `x` due to 401 previous errors"));
        assert!(excerpt.contains(" lines omitted ...]"), "{excerpt}");

        // Caps too small for a marker, and multi-byte text, still hold.
        for cap in [0, 1, 7, 50, 81, 200] {
            let capped = parse_failure("error: héllo wörld ünïcode\n".repeat(30).as_str(), cap);
            assert!(capped.excerpt.len() <= cap, "cap {cap}");
        }
        let long_line = format!("error: {}", "x".repeat(5_000));
        assert!(parse_failure(&long_line, 10_000).excerpt.len() < 500);
    }

    #[test]
    fn output_without_a_recognised_failure_is_kept_as_is() {
        let output = "warning: something odd\n  detail line\n\nsh: 1: frobnicate: not found\n";
        let evidence = parse_failure(output, 4_000);
        assert!(evidence.failing_tests.is_empty());
        assert!(evidence.locations.is_empty());
        assert_eq!(
            evidence.excerpt,
            "warning: something odd\n  detail line\n\nsh: 1: frobnicate: not found"
        );
        assert_eq!(parse_failure("", 100), FailureEvidence::default());
    }

    #[test]
    fn excerpt_around_numbers_lines_like_read_file() {
        let text = (1..=120)
            .map(|n| format!("line {n}"))
            .collect::<Vec<_>>()
            .join("\n");
        // read_file prints `format!("{:>4} | {}\n", number, line)`.
        assert_eq!(
            excerpt_around(&text, 100, 2, 1),
            (
                98,
                101,
                "  98 | line 98\n  99 | line 99\n 100 | line 100\n 101 | line 101\n".to_string()
            )
        );
        assert_eq!(
            excerpt_around(&text, 2, 5, 1),
            (
                1,
                3,
                "   1 | line 1\n   2 | line 2\n   3 | line 3\n".to_string()
            )
        );
        assert_eq!(
            excerpt_around(&text, 120, 0, 50),
            (120, 120, " 120 | line 120\n".to_string())
        );
        // A line past the end, or line 0, is clamped into the file.
        assert_eq!(excerpt_around(&text, 999, 0, 0).0, 120);
        assert_eq!(
            excerpt_around(&text, 0, 0, 0),
            (1, 1, "   1 | line 1\n".to_string())
        );
        assert_eq!(excerpt_around(&text, 5, usize::MAX, usize::MAX).0, 1);
        assert_eq!(excerpt_around("", 3, 1, 1), (0, 0, String::new()));

        let wide = format!("short\n{}\n", "y".repeat(1_500));
        let (_, _, body) = excerpt_around(&wide, 2, 0, 0);
        assert_eq!(
            body,
            format!(
                "   2 | {}...[line truncated: 1500 chars total]\n",
                "y".repeat(1_000)
            )
        );
        let many = "x\n".repeat(12_345);
        assert_eq!(excerpt_around(&many, 12_345, 0, 0).2, "12345 | x\n");
    }
}
