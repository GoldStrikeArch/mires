//! `Cargo.toml` and `.gitignore` editing helpers for `cargo mires add`.

use std::fs;
use std::path::Path;

use crate::error::{io_err, Result};
use crate::scaffold::DependencySpecs;

use super::{ActionStatus, AddAction, PlannedWrite};

const CHECK_CFG_LINE: &str = "unexpected_cfgs = { level = \"warn\", check-cfg = ['cfg(mires)'] }";

pub(super) fn patch_cargo_toml(
    raw: &str,
    deps: &DependencySpecs,
    include_react: bool,
    has_src_lib: bool,
) -> (String, Vec<String>) {
    let mut content = raw.to_owned();
    let mut notes = Vec::new();

    if has_src_lib {
        if let Some((updated, note)) = ensure_lib_cdylib_crate_type(&content) {
            content = updated;
            notes.push(note);
        }
    }

    let mut needed_deps: Vec<(&str, &str)> = vec![("mires", deps.mires.as_str())];
    if include_react {
        needed_deps.push(("mires-react", deps.mires_react.as_str()));
        needed_deps.push(("mires-web", deps.mires_web.as_str()));
    }

    let mut missing_deps = Vec::new();
    for (name, spec) in needed_deps {
        if !toml_has_dependency(&content, name) {
            missing_deps.push(format!("{name} = {spec}"));
            notes.push(format!("added `{name}`"));
        }
    }
    if !missing_deps.is_empty() {
        content =
            insert_into_toml_table(&content, &["dependencies"], "[dependencies]", &missing_deps);
    }

    if let Some((updated, note)) = ensure_unexpected_cfgs_lint(&content) {
        content = updated;
        notes.push(note);
    }

    if !has_toml_table(&content, &["package", "metadata", "mires"]) {
        if !content.ends_with('\n') {
            content.push('\n');
        }
        content.push_str("\n[package.metadata.mires]\nformat = \"esm\"\ndts = true\n");
        notes.push("added `[package.metadata.mires]`".to_owned());
    }

    (content, notes)
}

fn ensure_lib_cdylib_crate_type(content: &str) -> Option<(String, String)> {
    let lines: Vec<&str> = content.lines().collect();
    if let Some((start, end)) = find_toml_table_range(&lines, &["lib"]) {
        for (idx, line) in lines.iter().enumerate().take(end).skip(start + 1) {
            let stripped = strip_toml_comment(line).trim();
            if let Some((lhs, rhs)) = split_toml_key_value(stripped) {
                if lhs == "crate-type" || lhs == "crate_type" {
                    if rhs.contains("\"cdylib\"") || rhs.contains("'cdylib'") {
                        return None;
                    }
                    // Single-line array: inject `"cdylib"` cleanly.
                    if let Some(open) = line.find('[') {
                        let insert_at = open + 1;
                        let rest_trimmed = line[insert_at..].trim_start();
                        let updated_line = if rest_trimmed.starts_with(']') {
                            format!("{}\"cdylib\"{}", &line[..insert_at], &line[insert_at..])
                        } else {
                            format!("{}\"cdylib\", {}", &line[..insert_at], &line[insert_at..])
                        };
                        let mut out_lines: Vec<String> =
                            lines.iter().map(|l| (*l).to_owned()).collect();
                        out_lines[idx] = updated_line;
                        return Some((
                            rejoin_lines(&out_lines, content.ends_with('\n')),
                            "added `\"cdylib\"` to `[lib].crate-type`".to_owned(),
                        ));
                    }
                    return None;
                }
            }
        }
        let updated = insert_into_toml_table(
            content,
            &["lib"],
            "[lib]",
            &["crate-type = [\"cdylib\", \"rlib\"]".to_owned()],
        );
        return Some((
            updated,
            "added `crate-type = [\"cdylib\", \"rlib\"]` to `[lib]`".to_owned(),
        ));
    }

    let updated = insert_into_toml_table(
        content,
        &["lib"],
        "[lib]",
        &["crate-type = [\"cdylib\", \"rlib\"]".to_owned()],
    );
    Some((
        updated,
        "added `[lib]` `crate-type = [\"cdylib\", \"rlib\"]`".to_owned(),
    ))
}

fn ensure_unexpected_cfgs_lint(content: &str) -> Option<(String, String)> {
    // Respect workspace-inherited lints (`[lints]\nworkspace = true` or `lints.workspace = true`).
    let lines: Vec<&str> = content.lines().collect();
    if let Some((start, end)) = find_toml_table_range(&lines, &["lints"]) {
        for line in lines.iter().take(end).skip(start + 1) {
            let stripped = strip_toml_comment(line).trim();
            if let Some((lhs, rhs)) = split_toml_key_value(stripped) {
                if lhs == "workspace" && rhs.trim() == "true" {
                    return None;
                }
                if lhs == "rust.unexpected_cfgs" && rhs.contains("cfg(mires)") {
                    return None;
                }
            }
        }
    }

    if has_toml_table(content, &["lints", "rust", "unexpected_cfgs"]) {
        return None;
    }

    if let Some((start, end)) = find_toml_table_range(&lines, &["lints", "rust"]) {
        for (idx, line) in lines.iter().enumerate().take(end).skip(start + 1) {
            let stripped = strip_toml_comment(line).trim();
            if let Some((lhs, rhs)) = split_toml_key_value(stripped) {
                if lhs == "unexpected_cfgs" {
                    if rhs.contains("cfg(mires)") {
                        return None;
                    }
                    if let Some(check_cfg_pos) = line.find("check-cfg") {
                        if let Some(rel_open) = line[check_cfg_pos..].find('[') {
                            let insert_at = check_cfg_pos + rel_open + 1;
                            let rest_trimmed = line[insert_at..].trim_start();
                            let updated_line = if rest_trimmed.starts_with(']') {
                                format!("{}'cfg(mires)'{}", &line[..insert_at], &line[insert_at..])
                            } else {
                                format!(
                                    "{}'cfg(mires)', {}",
                                    &line[..insert_at],
                                    &line[insert_at..]
                                )
                            };
                            let mut out_lines: Vec<String> =
                                lines.iter().map(|l| (*l).to_owned()).collect();
                            out_lines[idx] = updated_line;
                            return Some((
                                rejoin_lines(&out_lines, content.ends_with('\n')),
                                "added `cfg(mires)` to `[lints.rust]`".to_owned(),
                            ));
                        }
                    }
                    return None;
                }
            }
        }
        let updated = insert_into_toml_table(
            content,
            &["lints", "rust"],
            "[lints.rust]",
            &[CHECK_CFG_LINE.to_owned()],
        );
        return Some((updated, "added `cfg(mires)` to `[lints.rust]`".to_owned()));
    }

    let updated = insert_into_toml_table(
        content,
        &["lints", "rust"],
        "[lints.rust]",
        &[CHECK_CFG_LINE.to_owned()],
    );
    Some((updated, "added `[lints.rust]` `cfg(mires)`".to_owned()))
}

/// Strip `# ...` comments from a single TOML line while respecting single- and double-quoted strings.
fn strip_toml_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_double => {
                i += 2;
                continue;
            }
            b'"' if !in_single => {
                in_double = !in_double;
            }
            b'\'' if !in_double => {
                in_single = !in_single;
            }
            b'#' if !in_single && !in_double => {
                return &line[..i];
            }
            _ => {}
        }
        i += 1;
    }
    line
}

/// Parse a TOML `[table.header]` (skipping `[[array_of_tables]]`) into normalized path segments.
fn parse_toml_table_header(stripped: &str) -> Option<Vec<String>> {
    let trimmed = stripped.trim();
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return None;
    }
    if trimmed.starts_with("[[") {
        return None;
    }
    let inner = trimmed[1..trimmed.len() - 1].trim();
    parse_toml_dotted_key(inner)
}

fn parse_toml_dotted_key(raw: &str) -> Option<Vec<String>> {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut parts = Vec::new();
    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let seg = if bytes[i] == b'"' {
            i += 1;
            let mut buf = String::new();
            let mut closed = false;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    buf.push(bytes[i + 1] as char);
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    closed = true;
                    break;
                }
                buf.push(bytes[i] as char);
                i += 1;
            }
            if !closed {
                return None;
            }
            buf
        } else if bytes[i] == b'\'' {
            i += 1;
            let start = i;
            while i < len && bytes[i] != b'\'' {
                i += 1;
            }
            if i >= len {
                return None;
            }
            let s = raw[start..i].to_owned();
            i += 1;
            s
        } else {
            let start = i;
            while i < len && !bytes[i].is_ascii_whitespace() && bytes[i] != b'.' {
                i += 1;
            }
            raw[start..i].to_owned()
        };
        if seg.is_empty() {
            return None;
        }
        parts.push(seg);
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < len {
            if bytes[i] == b'.' {
                i += 1;
            } else {
                return None;
            }
        }
    }
    (!parts.is_empty()).then_some(parts)
}

/// Split `key = value` outside quoted keys (so `target.'cfg(mires)' = ...` splits cleanly).
fn split_toml_key_value(stripped: &str) -> Option<(&str, &str)> {
    let bytes = stripped.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_double => {
                i += 2;
                continue;
            }
            b'"' if !in_single => in_double = !in_double,
            b'\'' if !in_double => in_single = !in_single,
            b'=' if !in_single && !in_double => {
                return Some((stripped[..i].trim(), stripped[i + 1..].trim()));
            }
            _ => {}
        }
        i += 1;
    }
    None
}

pub(super) fn has_toml_table(content: &str, expected: &[&str]) -> bool {
    content.lines().any(|line| {
        let stripped = strip_toml_comment(line);
        parse_toml_table_header(stripped).is_some_and(|segs| {
            segs.len() == expected.len() && segs.iter().zip(expected).all(|(a, b)| a == b)
        })
    })
}

fn is_toml_any_header(stripped: &str) -> bool {
    let trimmed = stripped.trim();
    trimmed.starts_with('[') && trimmed.ends_with(']')
}

fn find_toml_table_range(lines: &[&str], expected: &[&str]) -> Option<(usize, usize)> {
    let mut start = None;
    for (idx, line) in lines.iter().enumerate() {
        let stripped = strip_toml_comment(line);
        if is_toml_any_header(stripped) {
            if let Some(segs) = parse_toml_table_header(stripped) {
                if segs.len() == expected.len() && segs.iter().zip(expected).all(|(a, b)| a == b) {
                    start = Some(idx);
                    continue;
                }
            }
            if let Some(s) = start {
                return Some((s, idx));
            }
        }
    }
    start.map(|s| (s, lines.len()))
}

/// Returns `true` if `dep_name` is already declared in `[dependencies]`, `[dependencies.<name>]`,
/// `[target.<cfg>.dependencies]`, or `[target.<cfg>.dependencies.<name>]`.
fn toml_has_dependency(content: &str, dep_name: &str) -> bool {
    let mut in_dep_table = false;
    for line in content.lines() {
        let stripped = strip_toml_comment(line).trim();
        if stripped.is_empty() {
            continue;
        }
        if is_toml_any_header(stripped) {
            in_dep_table = false;
            if let Some(segs) = parse_toml_table_header(stripped) {
                let s: Vec<&str> = segs.iter().map(String::as_str).collect();
                match s.as_slice() {
                    ["dependencies"] => in_dep_table = true,
                    ["dependencies", name] if *name == dep_name => return true,
                    ["target", _, "dependencies"] => in_dep_table = true,
                    ["target", _, "dependencies", name] if *name == dep_name => return true,
                    _ => {}
                }
            }
            continue;
        }
        if in_dep_table {
            if let Some((lhs, _)) = split_toml_key_value(stripped) {
                if let Some(keys) = parse_toml_dotted_key(lhs) {
                    if keys.first().map(String::as_str) == Some(dep_name) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn insert_into_toml_table(
    content: &str,
    expected_path: &[&str],
    header_literal: &str,
    entries: &[String],
) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let Some((start, end)) = find_toml_table_range(&lines, expected_path) else {
        let mut out = content.to_owned();
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push('\n');
        out.push_str(header_literal);
        out.push('\n');
        for entry in entries {
            out.push_str(entry);
            out.push('\n');
        }
        return out;
    };

    // Insert right after the last non-blank line inside the existing section.
    let mut insert_at = start + 1;
    for (idx, line) in lines.iter().enumerate().take(end).skip(start + 1) {
        if !line.trim().is_empty() {
            insert_at = idx + 1;
        }
    }

    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + entries.len());
    for line in &lines[..insert_at] {
        out_lines.push((*line).to_owned());
    }
    for entry in entries {
        out_lines.push(entry.clone());
    }
    for line in &lines[insert_at..] {
        out_lines.push((*line).to_owned());
    }
    rejoin_lines(&out_lines, content.ends_with('\n'))
}

fn rejoin_lines(lines: &[String], had_trailing_newline: bool) -> String {
    let mut joined = lines.join("\n");
    if had_trailing_newline || !joined.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

pub(super) fn plan_gitignore_update(
    dir: &Path,
    actions: &mut Vec<AddAction>,
    planned_writes: &mut Vec<PlannedWrite>,
) -> Result<()> {
    let gitignore_path = dir.join(".gitignore");
    if gitignore_path.is_file() {
        let raw = fs::read_to_string(&gitignore_path).map_err(|err| {
            io_err(
                format!("failed to read `{}`", gitignore_path.display()),
                err,
            )
        })?;
        let already_ignored = raw.lines().any(|line| {
            let trimmed = line.trim();
            !trimmed.starts_with('#') && trimmed.contains("mires-env.d.ts")
        });
        if already_ignored {
            actions.push(AddAction {
                path: gitignore_path,
                status: ActionStatus::Unchanged,
                summary: "already ignores `mires-env.d.ts`".to_owned(),
            });
        } else {
            let mut updated = raw;
            if !updated.is_empty() && !updated.ends_with('\n') {
                updated.push('\n');
            }
            updated.push_str("mires-env.d.ts\n");
            planned_writes.push(PlannedWrite {
                path: gitignore_path.clone(),
                content: updated,
            });
            actions.push(AddAction {
                path: gitignore_path,
                status: ActionStatus::Modified,
                summary: "added `mires-env.d.ts`".to_owned(),
            });
        }
    } else {
        planned_writes.push(PlannedWrite {
            path: gitignore_path.clone(),
            content: "mires-env.d.ts\n".to_owned(),
        });
        actions.push(AddAction {
            path: gitignore_path,
            status: ActionStatus::Created,
            summary: "created `.gitignore` with `mires-env.d.ts`".to_owned(),
        });
    }
    Ok(())
}
