//! `Cargo.toml` and `.gitignore` editing helpers for `cargo mires add`.

use std::fs;
use std::path::Path;

use crate::error::{io_err, Result};
use crate::scaffold::DependencySpecs;

use super::{ActionStatus, AddAction, PlannedWrite};

const CHECK_CFG_LINE: &str = "unexpected_cfgs = { level = \"warn\", check-cfg = ['cfg(mires)'] }";

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum CargoJsDirPatch<'a> {
    /// Leave any existing `[package.metadata.mires].js-dir` untouched.
    #[default]
    Keep,
    /// JS app is co-located with the Rust crate: omit `js-dir` when absent, or update a stale
    /// existing `js-dir` entry to `"."`.
    Colocated,
    /// Persist `js-dir = "<rel_posix>"` in `[package.metadata.mires]`.
    Set(&'a str),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct CargoPatchOptions<'a> {
    pub(super) include_react: bool,
    pub(super) use_client: bool,
    pub(super) has_src_lib: bool,
    pub(super) js_dir: CargoJsDirPatch<'a>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct GitignoreRequirements {
    pub(super) mires_env_dts: bool,
    pub(super) target_dir: bool,
}

pub(super) fn patch_cargo_toml(
    raw: &str,
    deps: &DependencySpecs,
    opts: CargoPatchOptions<'_>,
) -> (String, Vec<String>) {
    let mut content = raw.to_owned();
    let mut notes = Vec::new();

    if opts.has_src_lib {
        if let Some((updated, note)) = ensure_lib_cdylib_crate_type(&content) {
            content = updated;
            notes.push(note);
        }
    }

    let mut needed_deps: Vec<(&str, &str)> = vec![("mires", deps.mires.as_str())];
    if opts.include_react {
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
        let mut extras = Vec::new();
        if opts.use_client {
            content.push_str("use-client = true\n");
            extras.push("`use-client = true`".to_owned());
        }
        if let CargoJsDirPatch::Set(js_dir) = opts.js_dir {
            let quoted = format_toml_string_literal(js_dir);
            content.push_str(&format!("js-dir = {quoted}\n"));
            extras.push(format!("`js-dir = {quoted}`"));
        }
        if extras.is_empty() {
            notes.push("added `[package.metadata.mires]`".to_owned());
        } else {
            notes.push(format!(
                "added `[package.metadata.mires]` ({})",
                extras.join(", ")
            ));
        }
    } else {
        if opts.use_client
            && !toml_table_has_any_key(
                &content,
                &["package", "metadata", "mires"],
                &["use-client", "use_client"],
            )
        {
            content = insert_into_toml_table(
                &content,
                &["package", "metadata", "mires"],
                "[package.metadata.mires]",
                &["use-client = true".to_owned()],
            );
            notes.push("added `use-client = true` to `[package.metadata.mires]`".to_owned());
        }

        match opts.js_dir {
            CargoJsDirPatch::Keep => {}
            CargoJsDirPatch::Colocated => {
                if let Some((updated, note)) = upsert_toml_table_string_key(
                    &content,
                    &["package", "metadata", "mires"],
                    "[package.metadata.mires]",
                    "js-dir",
                    &["js-dir", "js_dir"],
                    ".",
                    false,
                ) {
                    content = updated;
                    notes.push(note);
                }
            }
            CargoJsDirPatch::Set(js_dir) => {
                if let Some((updated, note)) = upsert_toml_table_string_key(
                    &content,
                    &["package", "metadata", "mires"],
                    "[package.metadata.mires]",
                    "js-dir",
                    &["js-dir", "js_dir"],
                    js_dir,
                    true,
                ) {
                    content = updated;
                    notes.push(note);
                }
            }
        }
    }

    (content, notes)
}

/// Extract `[package] name = "..."` from a `Cargo.toml` manifest.
pub(super) fn parse_package_name(content: &str) -> Option<String> {
    let lines: Vec<&str> = content.lines().collect();
    let (start, end) = find_toml_table_range(&lines, &["package"])?;
    for line in lines.iter().take(end).skip(start + 1) {
        let stripped = strip_toml_comment(line).trim();
        if let Some((lhs, rhs)) = split_toml_key_value(stripped) {
            if lhs == "name" {
                return parse_toml_string_literal(rhs).filter(|name| !name.is_empty());
            }
        }
    }
    None
}

/// Returns `true` if `[workspace]` in `workspace_toml` excludes `rel_posix` (a POSIX path
/// relative to the workspace root).
pub(super) fn workspace_excludes_rel_path(workspace_toml: &str, rel_posix: &str) -> bool {
    let lines: Vec<&str> = workspace_toml.lines().collect();
    let Some((start, end)) = find_toml_table_range(&lines, &["workspace"]) else {
        return false;
    };

    let mut collecting = false;
    let mut raw_array = String::new();
    for line in lines.iter().take(end).skip(start + 1) {
        let stripped = strip_toml_comment(line).trim();
        if stripped.is_empty() {
            continue;
        }
        if !collecting {
            let Some((lhs, rhs)) = split_toml_key_value(stripped) else {
                continue;
            };
            if lhs != "exclude" {
                continue;
            }
            if let Some(open) = rhs.find('[') {
                collecting = true;
                raw_array.push_str(&rhs[open + 1..]);
            }
        } else {
            raw_array.push(' ');
            raw_array.push_str(stripped);
        }
        if collecting {
            if let Some(close) = raw_array.find(']') {
                raw_array.truncate(close);
                break;
            }
        }
    }

    if !collecting {
        return false;
    }

    let rel_norm = rel_posix.trim_start_matches("./").trim_end_matches('/');
    extract_toml_string_literals(&raw_array)
        .into_iter()
        .any(|pat| {
            let pat_norm = pat.trim_start_matches("./").trim_end_matches('/');
            if let Some(prefix) = pat_norm.strip_suffix("/*") {
                !prefix.is_empty() && rel_norm.starts_with(&format!("{prefix}/"))
            } else {
                !pat_norm.is_empty()
                    && (rel_norm == pat_norm || rel_norm.starts_with(&format!("{pat_norm}/")))
            }
        })
}

fn toml_table_has_any_key(content: &str, table: &[&str], keys: &[&str]) -> bool {
    let lines: Vec<&str> = content.lines().collect();
    let Some((start, end)) = find_toml_table_range(&lines, table) else {
        return false;
    };
    lines.iter().take(end).skip(start + 1).any(|line| {
        let stripped = strip_toml_comment(line).trim();
        split_toml_key_value(stripped).is_some_and(|(lhs, _)| keys.contains(&lhs))
    })
}

fn format_toml_string_literal(value: &str) -> String {
    serde_json::to_string(value).expect("invariant: serializing Rust &str to TOML basic string")
}

fn upsert_toml_table_string_key(
    content: &str,
    table: &[&str],
    header_literal: &str,
    canonical_key: &str,
    aliases: &[&str],
    new_value: &str,
    insert_if_missing: bool,
) -> Option<(String, String)> {
    let lines: Vec<&str> = content.lines().collect();
    let (start, end) = find_toml_table_range(&lines, table)?;
    let quoted = format_toml_string_literal(new_value);

    for (idx, line) in lines.iter().enumerate().take(end).skip(start + 1) {
        let code_part = strip_toml_comment(line);
        let stripped = code_part.trim();
        if let Some((lhs, rhs)) = split_toml_key_value(stripped) {
            if aliases.contains(&lhs) {
                if parse_toml_string_literal(rhs).as_deref() == Some(new_value) {
                    return None;
                }
                let comment_part = &line[code_part.len()..];
                let indent_len = code_part.len() - code_part.trim_start().len();
                let indent = &code_part[..indent_len];
                let updated_line = if comment_part.is_empty() {
                    format!("{indent}{lhs} = {quoted}")
                } else {
                    let trailing_ws_len = code_part.len() - code_part.trim_end().len();
                    let sep = if trailing_ws_len > 0 {
                        &code_part[code_part.len() - trailing_ws_len..]
                    } else {
                        " "
                    };
                    format!("{indent}{lhs} = {quoted}{sep}{comment_part}")
                };
                let mut out_lines: Vec<String> = lines.iter().map(|l| (*l).to_owned()).collect();
                out_lines[idx] = updated_line;
                return Some((
                    rejoin_lines(&out_lines, content.ends_with('\n')),
                    format!("updated `{lhs} = {quoted}` in `{header_literal}`"),
                ));
            }
        }
    }

    if !insert_if_missing {
        return None;
    }

    let updated = insert_into_toml_table(
        content,
        table,
        header_literal,
        &[format!("{canonical_key} = {quoted}")],
    );
    Some((
        updated,
        format!("added `{canonical_key} = {quoted}` to `{header_literal}`"),
    ))
}

fn parse_toml_string_literal(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2 {
        return serde_json::from_str::<String>(trimmed).ok();
    }
    if let Some(inner) = trimmed
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
    {
        return Some(inner.to_owned());
    }
    None
}

fn extract_toml_string_literals(raw: &str) -> Vec<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        if let Ok(decoded) = serde_json::from_str::<String>(&raw[start..i]) {
                            out.push(decoded);
                        }
                        break;
                    }
                    i += 1;
                }
            }
            b'\'' => {
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b'\'' {
                    i += 1;
                }
                if i < bytes.len() {
                    out.push(raw[start..i].to_owned());
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    out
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

fn gitignore_ignores_mires_env(raw: &str) -> bool {
    raw.lines().any(|line| {
        let trimmed = line.trim();
        !trimmed.starts_with('#') && !trimmed.starts_with('!') && trimmed.contains("mires-env.d.ts")
    })
}

fn gitignore_ignores_target(raw: &str) -> bool {
    raw.lines().any(|line| {
        let trimmed = line.trim();
        !trimmed.starts_with('#')
            && !trimmed.starts_with('!')
            && matches!(
                trimmed,
                "target"
                    | "/target"
                    | "target/"
                    | "/target/"
                    | "**/target"
                    | "**/target/"
                    | "target/**"
                    | "/target/**"
            )
    })
}

fn format_gitignore_items(items: &[&str]) -> String {
    items
        .iter()
        .map(|entry| format!("`{entry}`"))
        .collect::<Vec<_>>()
        .join(" and ")
}

pub(super) fn plan_gitignore_update(
    dir: &Path,
    reqs: GitignoreRequirements,
    actions: &mut Vec<AddAction>,
    planned_writes: &mut Vec<PlannedWrite>,
) -> Result<()> {
    let mut required_entries = Vec::new();
    if reqs.mires_env_dts {
        required_entries.push("mires-env.d.ts");
    }
    if reqs.target_dir {
        required_entries.push("/target");
    }
    if required_entries.is_empty() {
        return Ok(());
    }

    let gitignore_path = dir.join(".gitignore");
    if gitignore_path.is_file() {
        let raw = fs::read_to_string(&gitignore_path).map_err(|err| {
            io_err(
                format!("failed to read `{}`", gitignore_path.display()),
                err,
            )
        })?;
        let mut missing = Vec::new();
        if reqs.mires_env_dts && !gitignore_ignores_mires_env(&raw) {
            missing.push("mires-env.d.ts");
        }
        if reqs.target_dir && !gitignore_ignores_target(&raw) {
            missing.push("/target");
        }
        if missing.is_empty() {
            actions.push(AddAction {
                path: gitignore_path,
                status: ActionStatus::Unchanged,
                summary: format!(
                    "already ignores {}",
                    format_gitignore_items(&required_entries)
                ),
            });
        } else {
            let mut updated = raw;
            if !updated.is_empty() && !updated.ends_with('\n') {
                updated.push('\n');
            }
            for entry in &missing {
                updated.push_str(entry);
                updated.push('\n');
            }
            planned_writes.push(PlannedWrite {
                path: gitignore_path.clone(),
                content: updated,
            });
            actions.push(AddAction {
                path: gitignore_path,
                status: ActionStatus::Modified,
                summary: format!("added {}", format_gitignore_items(&missing)),
            });
        }
    } else {
        let mut content = String::new();
        for entry in &required_entries {
            content.push_str(entry);
            content.push('\n');
        }
        planned_writes.push(PlannedWrite {
            path: gitignore_path.clone(),
            content,
        });
        actions.push(AddAction {
            path: gitignore_path,
            status: ActionStatus::Created,
            summary: format!(
                "created `.gitignore` with {}",
                format_gitignore_items(&required_entries)
            ),
        });
    }
    Ok(())
}
