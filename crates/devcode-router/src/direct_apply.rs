//! Applies the orchestrator's structured edits to file text without a model call.
//!
//! Pure functions only (text in, text out): the caller reads and writes the files, so one
//! order's edits can be computed for every file first and written only if all of them apply.

use std::collections::HashMap;
use std::fmt;

/// One replacement inside a single file. An empty `old` means create or append.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditSpec<'a> {
    pub old: &'a str,
    pub new: &'a str,
}

/// Why an edit could not be applied. `snippet` is the start of the old text on one line,
/// so the worker that takes over can tell which edit is meant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApplyError {
    /// The old text is nowhere in the file, even with the whitespace tolerance.
    NotFound { snippet: String },
    /// The old text matches `count` places; picking one would be a guess.
    Ambiguous { snippet: String, count: usize },
    /// Old and new text are the same, or the append/create text is empty.
    NoChange,
    /// A replacement was asked for in a file that does not exist.
    MissingFile { snippet: String },
}

impl fmt::Display for ApplyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ApplyError::NotFound { snippet } => write!(
                f,
                "old text not found in the file (it starts `{snippet}`); read the file and copy the current text verbatim."
            ),
            ApplyError::Ambiguous { snippet, count } => write!(
                f,
                "old text matches {count} places in the file (it starts `{snippet}`); include more surrounding lines so it matches exactly once."
            ),
            ApplyError::NoChange => {
                write!(f, "the edit would change nothing: old and new text are the same or the new text is empty.")
            }
            ApplyError::MissingFile { snippet } => write!(
                f,
                "the file does not exist, so old text (it starts `{snippet}`) cannot be replaced; create the file first."
            ),
        }
    }
}

impl std::error::Error for ApplyError {}

/// Longest quoted piece of old text in an error message.
const SNIPPET_CHARS: usize = 80;

/// First `SNIPPET_CHARS` characters of `text` with whitespace runs collapsed to one space.
fn snippet(text: &str) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= SNIPPET_CHARS {
        return flat;
    }
    let mut short: String = flat.chars().take(SNIPPET_CHARS).collect();
    short.push_str("...");
    short
}

/// Applies `edits` in order, each against the result of the previous one, and returns the new
/// full text. `current` is `None` when the file does not exist. On failure returns the index
/// of the first edit that failed, so nothing is half applied.
pub fn apply_edits(
    current: Option<&str>,
    edits: &[EditSpec],
) -> Result<String, (usize, ApplyError)> {
    let mut text: Option<String> = current.map(str::to_owned);
    for (index, edit) in edits.iter().enumerate() {
        let next = apply_one(text.as_deref(), edit).map_err(|err| (index, err))?;
        text = Some(next);
    }
    Ok(text.unwrap_or_default())
}

fn apply_one(current: Option<&str>, edit: &EditSpec) -> Result<String, ApplyError> {
    if edit.old == edit.new {
        return Err(ApplyError::NoChange);
    }
    if edit.old.is_empty() {
        return Ok(append(current.unwrap_or(""), edit.new));
    }
    let Some(text) = current else {
        return Err(ApplyError::MissingFile {
            snippet: snippet(edit.old),
        });
    };
    let updated = replace_once(text, edit.old, edit.new)?;
    let updated = keep_trailing_newline_state(text, updated);
    if updated == text {
        return Err(ApplyError::NoChange);
    }
    Ok(updated)
}

/// Appends `new` to `existing` (empty for a new file) so that the two are separated by a line
/// break and the result ends with one.
fn append(existing: &str, new: &str) -> String {
    let eol = dominant_eol(existing);
    let mut out = existing.to_owned();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push_str(eol);
    }
    out.push_str(&with_eol(new, eol));
    if !out.ends_with('\n') {
        out.push_str(eol);
    }
    out
}

/// The line ending most lines of `text` use; LF when there is no clear majority.
fn dominant_eol(text: &str) -> &'static str {
    let crlf = text.matches("\r\n").count();
    let lf = text.matches('\n').count() - crlf;
    if crlf > lf {
        "\r\n"
    } else {
        "\n"
    }
}

/// `text` with every line ending rewritten to `eol`.
fn with_eol(text: &str, eol: &str) -> String {
    let lf = text.replace("\r\n", "\n");
    if eol == "\n" {
        lf
    } else {
        lf.replace('\n', eol)
    }
}

/// An edit that swallows or adds the final line break should not change whether the file
/// ends with one: that is almost never what the edit meant.
fn keep_trailing_newline_state(before: &str, mut after: String) -> String {
    if before.is_empty() || after.is_empty() {
        return after;
    }
    let had = before.ends_with('\n');
    if had && !after.ends_with('\n') {
        after.push_str(dominant_eol(before));
    } else if !had && after.ends_with('\n') {
        after.pop();
        if after.ends_with('\r') {
            after.pop();
        }
    }
    after
}

/// Replaces the single occurrence of `old`, trying stricter matching first. A tier that finds
/// two or more matches is an error: a looser tier must not be allowed to pick one of them.
fn replace_once(text: &str, old: &str, new: &str) -> Result<String, ApplyError> {
    let eol = dominant_eol(text);
    let ambiguous = |count| ApplyError::Ambiguous {
        snippet: snippet(old),
        count,
    };

    // Tier 1: the text as given.
    match text.matches(old).count() {
        0 => {}
        1 => return Ok(text.replacen(old, &with_eol(new, eol), 1)),
        count => return Err(ambiguous(count)),
    }

    // Tier 2: the same text with the other line ending (models write LF, the file is CRLF).
    let old_lf = old.replace("\r\n", "\n");
    let old_crlf = old_lf.replace('\n', "\r\n");
    let variants: Vec<&str> = [old_lf.as_str(), old_crlf.as_str()]
        .into_iter()
        .filter(|variant| *variant != old)
        .collect();
    let hits: Vec<(&str, usize)> = variants
        .iter()
        .map(|variant| (*variant, text.matches(variant).count()))
        .collect();
    match hits.iter().map(|(_, count)| count).sum::<usize>() {
        0 => {}
        1 => {
            let variant = hits
                .iter()
                .find(|(_, count)| *count == 1)
                .map_or(old, |(variant, _)| variant);
            return Ok(text.replacen(variant, &with_eol(new, eol), 1));
        }
        count => return Err(ambiguous(count)),
    }

    // Tiers 3 and 4 compare whole lines.
    let lines = split_lines(text);
    let (old_lines, lead, trail) = trimmed_block(old);
    let not_found = || ApplyError::NotFound {
        snippet: snippet(old),
    };
    if old_lines.is_empty() || old_lines.len() > lines.len() {
        return Err(not_found());
    }
    let windows: Vec<(usize, Indent)> = lines
        .windows(old_lines.len())
        .enumerate()
        .filter_map(|(start, window)| {
            window_indent(text, window, &old_lines).map(|indent| (start, indent))
        })
        .collect();

    // Tier 3: trailing whitespace differs. Tier 4: every line is shifted by the same indent.
    for same_indent in [true, false] {
        let tier: Vec<&(usize, Indent)> = windows
            .iter()
            .filter(|(_, indent)| matches!(indent, Indent::Same) == same_indent)
            .collect();
        match tier.as_slice() {
            [] => {}
            [(start, indent)] => {
                let window = &lines[*start..*start + old_lines.len()];
                return Ok(replace_lines(text, window, new, indent, lead, trail, eol));
            }
            many => return Err(ambiguous(many.len())),
        }
    }
    Err(not_found())
}

/// Byte ranges of one line of the file: `start..content_end` is the line without its line
/// ending, `start..end` includes it.
#[derive(Debug, Clone, Copy)]
struct Line {
    start: usize,
    content_end: usize,
    end: usize,
}

fn split_lines(text: &str) -> Vec<Line> {
    let mut lines = Vec::new();
    let mut start = 0;
    for piece in text.split_inclusive('\n') {
        let content = piece.strip_suffix('\n').unwrap_or(piece);
        let content = content.strip_suffix('\r').unwrap_or(content);
        lines.push(Line {
            start,
            content_end: start + content.len(),
            end: start + piece.len(),
        });
        start += piece.len();
    }
    lines
}

/// The lines of `block` without trailing whitespace and without the blank lines at either
/// end, plus how many blank lines were dropped from the start and from the end.
fn trimmed_block(block: &str) -> (Vec<&str>, usize, usize) {
    let mut lines: Vec<&str> = block.split('\n').map(str::trim_end).collect();
    let lead = lines.iter().take_while(|line| line.is_empty()).count();
    lines.drain(..lead);
    let trail = lines
        .iter()
        .rev()
        .take_while(|line| line.is_empty())
        .count();
    lines.truncate(lines.len() - trail);
    (lines, lead, trail)
}

/// How the file's indentation differs from the old text's over a whole block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Indent<'a> {
    Same,
    /// The file is indented this much more than the old text.
    FileDeeper(&'a str),
    /// The old text is indented this much more than the file.
    OldDeeper(&'a str),
}

fn is_indent(prefix: &str) -> bool {
    !prefix.is_empty() && prefix.chars().all(|c| c == ' ' || c == '\t')
}

/// Compares file lines with old lines ignoring trailing whitespace. `Some` when they are the
/// same lines apart from one indent difference shared by every non-blank line.
fn window_indent<'a>(text: &'a str, window: &[Line], old_lines: &[&'a str]) -> Option<Indent<'a>> {
    let mut found: Option<Indent<'a>> = None;
    for (line, old) in window.iter().zip(old_lines) {
        let file = text[line.start..line.content_end].trim_end();
        if file.is_empty() || old.is_empty() {
            if file.is_empty() && old.is_empty() {
                continue;
            }
            return None;
        }
        let indent = if file == *old {
            Indent::Same
        } else if let Some(prefix) = file.strip_suffix(old).filter(|p| is_indent(p)) {
            Indent::FileDeeper(prefix)
        } else {
            Indent::OldDeeper(old.strip_suffix(file).filter(|p| is_indent(p))?)
        };
        match found {
            None => found = Some(indent),
            Some(previous) if previous == indent => {}
            Some(_) => return None,
        }
    }
    found
}

/// Replaces the matched lines with `new`, shifted by the same indent difference the match
/// needed, keeping the line ending of the last matched line.
fn replace_lines(
    text: &str,
    window: &[Line],
    new: &str,
    indent: &Indent,
    lead: usize,
    trail: usize,
    eol: &str,
) -> String {
    // Drop from `new` the blank edge lines that were dropped from `old`, so a trailing
    // newline on both sides does not turn into an extra blank line.
    let mut new_lines: Vec<&str> = new
        .split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line))
        .collect();
    let blank = |line: &&&str| line.trim().is_empty();
    let drop_lead = new_lines.iter().take_while(blank).count().min(lead);
    new_lines.drain(..drop_lead);
    let drop_trail = new_lines.iter().rev().take_while(blank).count().min(trail);
    new_lines.truncate(new_lines.len() - drop_trail);

    let first = window[0];
    let last = window[window.len() - 1];
    // With nothing left the lines themselves go, not just their content.
    let end = if new_lines.is_empty() {
        last.end
    } else {
        last.content_end
    };
    let body = new_lines
        .iter()
        .map(|line| reindent(line, indent))
        .collect::<Vec<_>>()
        .join(eol);
    format!("{}{}{}", &text[..first.start], body, &text[end..])
}

fn reindent(line: &str, indent: &Indent) -> String {
    if line.trim().is_empty() {
        return line.to_owned();
    }
    match indent {
        Indent::Same => line.to_owned(),
        Indent::FileDeeper(prefix) => format!("{prefix}{line}"),
        Indent::OldDeeper(prefix) => match line.strip_prefix(prefix) {
            Some(rest) => rest.to_owned(),
            // Less indented than the shift: remove what indentation there is.
            None => {
                let available = line.len() - line.trim_start_matches([' ', '\t']).len();
                line[available.min(prefix.len())..].to_owned()
            }
        },
    }
}

/// One line for the swarm log, such as `src/store.rs +1 -0 lines`. Lines are compared as a
/// multiset, so a changed line counts as one added and one removed and a moved line as none.
pub fn summarize(path: &str, before: Option<&str>, after: &str) -> String {
    let Some(before) = before else {
        return format!("{path} +{} lines (new file)", after.lines().count());
    };
    let mut balance: HashMap<&str, isize> = HashMap::new();
    for line in after.lines() {
        *balance.entry(line).or_default() += 1;
    }
    for line in before.lines() {
        *balance.entry(line).or_default() -= 1;
    }
    let added: isize = balance.values().filter(|n| **n > 0).sum();
    let removed: isize = -balance.values().filter(|n| **n < 0).sum::<isize>();
    format!("{path} +{added} -{removed} lines")
}

#[cfg(test)]
mod tests {
    use super::*;

    const STORE: &str = "\
use std::collections::HashMap;

pub struct Store {
    items: HashMap<String, u32>,
}

impl Store {
    pub fn get(&self, key: &str) -> Option<u32> {
        self.items.get(key).copied()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }
}
";

    fn edit<'a>(old: &'a str, new: &'a str) -> EditSpec<'a> {
        EditSpec { old, new }
    }

    #[test]
    fn exact_match_replaces_only_that_text() {
        let out = apply_edits(
            Some(STORE),
            &[edit(
                "    items: HashMap<String, u32>,",
                "    items: HashMap<String, u64>,",
            )],
        )
        .unwrap();
        assert_eq!(out, STORE.replace("u32>,", "u64>,"));
    }

    #[test]
    fn exact_match_twice_is_ambiguous_with_the_count() {
        let err = apply_edits(Some(STORE), &[edit("self.items", "self.map")]).unwrap_err();
        assert!(matches!(err, (0, ApplyError::Ambiguous { count: 2, .. })));
    }

    #[test]
    fn exact_ambiguity_does_not_fall_through_to_a_looser_tier() {
        // As whole lines only the first `count += 1;` matches, but the exact tier saw two.
        let src = "count += 1;\nif done {\n    count += 1;\n}\n";
        let err = apply_edits(Some(src), &[edit("count += 1;", "count += 2;")]).unwrap_err();
        assert!(matches!(err, (0, ApplyError::Ambiguous { count: 2, .. })));
    }

    #[test]
    fn missing_text_is_not_found() {
        let err = apply_edits(Some(STORE), &[edit("fn remove(", "fn delete(")]).unwrap_err();
        assert!(matches!(err, (0, ApplyError::NotFound { .. })));
    }

    #[test]
    fn crlf_file_matches_lf_old_and_keeps_crlf() {
        let src = "fn main() {\r\n    let a = 1;\r\n    run(a);\r\n}\r\n";
        let out = apply_edits(
            Some(src),
            &[edit(
                "    let a = 1;\n    run(a);",
                "    let a = 2;\n    let b = 3;\n    run(a + b);",
            )],
        )
        .unwrap();
        assert_eq!(
            out,
            "fn main() {\r\n    let a = 2;\r\n    let b = 3;\r\n    run(a + b);\r\n}\r\n"
        );
    }

    #[test]
    fn crlf_match_twice_is_ambiguous() {
        let block = "    let a = 1;\r\n    run(a);\r\n";
        let src = format!("fn one() {{\r\n{block}}}\r\nfn two() {{\r\n{block}}}\r\n");
        let err = apply_edits(
            Some(&src),
            &[edit("    let a = 1;\n    run(a);", "    run(1);")],
        )
        .unwrap_err();
        assert!(matches!(err, (0, ApplyError::Ambiguous { count: 2, .. })));
    }

    #[test]
    fn single_line_edit_in_crlf_file_writes_crlf_for_new_lines() {
        let src = "fn main() {\r\n    run();\r\n}\r\n";
        let out =
            apply_edits(Some(src), &[edit("    run();", "    setup();\n    run();")]).unwrap();
        assert_eq!(out, "fn main() {\r\n    setup();\r\n    run();\r\n}\r\n");
    }

    #[test]
    fn trailing_whitespace_and_blank_edge_lines_are_ignored() {
        let src = "fn total(xs: &[u32]) -> u32 {   \n    let mut sum = 0;\t\n    sum\n}\n";
        let out = apply_edits(
            Some(src),
            &[edit(
                "\nfn total(xs: &[u32]) -> u32 {\n    let mut sum = 0;\n",
                "\nfn total(xs: &[u32]) -> u32 {\n    let mut sum = xs.len() as u32;\n",
            )],
        )
        .unwrap();
        assert_eq!(
            out,
            "fn total(xs: &[u32]) -> u32 {\n    let mut sum = xs.len() as u32;\n    sum\n}\n"
        );
    }

    #[test]
    fn whole_line_match_twice_is_ambiguous() {
        let src =
            "fn a() {\n    step();  \n    done();\n}\nfn b() {\n    step();  \n    done();\n}\n";
        let err = apply_edits(
            Some(src),
            &[edit("    step();\n    done();", "    done();")],
        )
        .unwrap_err();
        assert!(matches!(err, (0, ApplyError::Ambiguous { count: 2, .. })));
    }

    #[test]
    fn old_with_less_indentation_matches_and_new_is_indented_to_fit() {
        let out = apply_edits(
            Some(STORE),
            &[edit(
                "pub fn len(&self) -> usize {\n    self.items.len()\n}",
                "pub fn len(&self) -> usize {\n    self.items.len()\n}\n\npub fn is_empty(&self) -> bool {\n    self.items.is_empty()\n}",
            )],
        )
        .unwrap();
        let expected = STORE.replace(
            "        self.items.len()\n    }\n",
            "        self.items.len()\n    }\n\n    pub fn is_empty(&self) -> bool {\n        self.items.is_empty()\n    }\n",
        );
        assert_eq!(out, expected);
    }

    #[test]
    fn old_with_more_indentation_matches_and_new_is_outdented_to_fit() {
        let src = "fn area(w: u32, h: u32) -> u32 {\n\tw * h\n}\n";
        let out = apply_edits(
            Some(src),
            &[edit(
                "\t\tfn area(w: u32, h: u32) -> u32 {\n\t\t\tw * h\n\t\t}",
                "\t\tfn area(w: u32, h: u32) -> u64 {\n\t\t\tu64::from(w) * u64::from(h)\n\t\t}",
            )],
        )
        .unwrap();
        assert_eq!(
            out,
            "fn area(w: u32, h: u32) -> u64 {\n\tu64::from(w) * u64::from(h)\n}\n"
        );
    }

    #[test]
    fn indentation_match_twice_is_ambiguous() {
        let src = "fn a() {\n    x += 1;\n    y += 1;\n    if deep {\n        x += 1;\n        y += 1;\n    }\n}\n";
        let err =
            apply_edits(Some(src), &[edit("x += 1;\ny += 1;", "x += 2;\ny += 2;")]).unwrap_err();
        assert!(matches!(err, (0, ApplyError::Ambiguous { count: 2, .. })));
    }

    #[test]
    fn uneven_indentation_difference_does_not_match() {
        let src = "fn a() {\n    if ready {\n        go();\n    }\n}\n";
        let err = apply_edits(Some(src), &[edit("if ready {\ngo();\n}", "go();")]).unwrap_err();
        assert!(matches!(err, (0, ApplyError::NotFound { .. })));
    }

    #[test]
    fn second_edit_can_target_text_the_first_inserted() {
        let out = apply_edits(
            Some(STORE),
            &[
                edit(
                    "    items: HashMap<String, u32>,\n",
                    "    items: HashMap<String, u32>,\n    hits: u64,\n",
                ),
                edit("    hits: u64,", "    hits: std::cell::Cell<u64>,"),
            ],
        )
        .unwrap();
        assert!(out.contains("u32>,\n    hits: std::cell::Cell<u64>,\n}\n"));
        assert_eq!(out.matches("hits").count(), 1);
    }

    #[test]
    fn error_carries_the_index_of_the_failing_edit() {
        let err = apply_edits(
            Some(STORE),
            &[
                edit("pub struct Store {", "pub struct Cache {"),
                edit("impl Store {", "impl Cache {"),
                edit("impl Store {", "impl Cache {"),
            ],
        )
        .unwrap_err();
        assert_eq!(err.0, 2);
        assert!(matches!(err.1, ApplyError::NotFound { .. }));
    }

    #[test]
    fn append_adds_a_line_break_only_when_the_file_lacks_one() {
        let new = "\n#[cfg(test)]\nmod tests {}";
        let with = apply_edits(Some("fn a() {}\n"), &[edit("", new)]).unwrap();
        let without = apply_edits(Some("fn a() {}"), &[edit("", new)]).unwrap();
        assert_eq!(with, "fn a() {}\n\n#[cfg(test)]\nmod tests {}\n");
        assert_eq!(without, with);
    }

    #[test]
    fn append_to_crlf_file_uses_crlf() {
        let out = apply_edits(Some("mod a;\r\nmod b;\r\n"), &[edit("", "mod c;\n")]).unwrap();
        assert_eq!(out, "mod a;\r\nmod b;\r\nmod c;\r\n");
    }

    #[test]
    fn create_writes_new_text_ending_with_a_newline() {
        let out = apply_edits(None, &[edit("", "pub fn hello() {}")]).unwrap();
        assert_eq!(out, "pub fn hello() {}\n");
        // A later edit of the same order sees the file the first one created.
        let out = apply_edits(
            None,
            &[edit("", "pub fn hello() {}\n"), edit("hello", "greet")],
        )
        .unwrap();
        assert_eq!(out, "pub fn greet() {}\n");
    }

    #[test]
    fn replacing_in_a_missing_file_is_an_error() {
        let err = apply_edits(None, &[edit("fn a() {}", "fn b() {}")]).unwrap_err();
        assert!(matches!(err, (0, ApplyError::MissingFile { .. })));
    }

    #[test]
    fn edits_that_change_nothing_are_rejected() {
        let same = apply_edits(Some(STORE), &[edit("impl Store {", "impl Store {")]).unwrap_err();
        assert_eq!(same, (0, ApplyError::NoChange));
        let empty_append = apply_edits(Some(STORE), &[edit("", "")]).unwrap_err();
        assert_eq!(empty_append, (0, ApplyError::NoChange));
        // Differs from the file only in trailing whitespace, and so does its replacement.
        let src = "fn a() {\n    go();\n}\n";
        let fuzzy = apply_edits(Some(src), &[edit("    go();  \n}", "    go();\n}")]).unwrap_err();
        assert_eq!(fuzzy, (0, ApplyError::NoChange));
    }

    #[test]
    fn trailing_newline_state_is_preserved() {
        // The edit swallows the final newline; the file keeps it.
        let out = apply_edits(
            Some("fn a() {}\nfn b() {}\n"),
            &[edit("fn b() {}\n", "fn c() {}")],
        )
        .unwrap();
        assert_eq!(out, "fn a() {}\nfn c() {}\n");
        // The file had none; the edit does not add one.
        let out = apply_edits(
            Some("fn a() {}\nfn b() {}"),
            &[edit("fn b() {}", "fn c() {}\n")],
        )
        .unwrap();
        assert_eq!(out, "fn a() {}\nfn c() {}");
    }

    #[test]
    fn deleting_whole_lines_removes_them() {
        let src = "fn a() {\n    log();   \n    go();\n}\n";
        let out = apply_edits(Some(src), &[edit("    log();\n", "")]).unwrap();
        assert_eq!(out, "fn a() {\n    go();\n}\n");
    }

    #[test]
    fn multi_byte_text_is_matched_and_quoted_without_panicking() {
        let src = "fn greet() -> &'static str {\n    \"héllo wörld — 你好\"   \n}\n";
        let out = apply_edits(
            Some(src),
            &[edit(
                "        \"héllo wörld — 你好\"",
                "        \"こんにちは 🌍\"",
            )],
        )
        .unwrap();
        assert_eq!(
            out,
            "fn greet() -> &'static str {\n    \"こんにちは 🌍\"\n}\n"
        );

        let long = "é你🌍 ".repeat(60);
        let err = apply_edits(Some(src), &[edit(&long, "x")]).unwrap_err().1;
        let message = err.to_string();
        assert!(message.contains("..."));
        assert!(!message.contains('\n'));
        assert!(message.chars().count() < 260);
    }

    #[test]
    fn error_messages_quote_the_old_text_on_one_line() {
        let err = apply_edits(Some(STORE), &[edit("fn remove(\n    &mut self,\n)", "x")])
            .unwrap_err()
            .1;
        assert_eq!(
            err.to_string(),
            "old text not found in the file (it starts `fn remove( &mut self, )`); read the file and copy the current text verbatim."
        );
        let err = apply_edits(Some(STORE), &[edit("self.items", "self.map")])
            .unwrap_err()
            .1;
        assert!(err.to_string().starts_with("old text matches 2 places"));
    }

    #[test]
    fn summarize_counts_added_and_removed_lines() {
        let after = STORE.replace(
            "    items: HashMap<String, u32>,\n",
            "    items: HashMap<String, u32>,\n    hits: u64,\n",
        );
        assert_eq!(
            summarize("src/store.rs", Some(STORE), &after),
            "src/store.rs +1 -0 lines"
        );
        let changed = STORE.replace("Option<u32>", "Option<u64>");
        assert_eq!(
            summarize("src/store.rs", Some(STORE), &changed),
            "src/store.rs +1 -1 lines"
        );
        assert_eq!(
            summarize("src/new.rs", None, "pub fn a() {}\npub fn b() {}\n"),
            "src/new.rs +2 lines (new file)"
        );
    }
}
