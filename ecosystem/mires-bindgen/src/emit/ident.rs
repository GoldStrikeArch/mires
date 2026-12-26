//! Rust/JS identifier sanitization, escaping, doc-comment formatting, and literal parsing.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ast::{ExportKind, TsType, TsTypeParam};

use super::ts_ops::type_param_ref;

pub(super) fn is_prelude_collision_type_param(ident: &str) -> bool {
    matches!(
        ident,
        "Option"
            | "Result"
            | "String"
            | "Vec"
            | "Box"
            | "Error"
            | "Default"
            | "Copy"
            | "Clone"
            | "Send"
            | "Sync"
            | "Iterator"
            | "From"
            | "Into"
            | "TryFrom"
            | "TryInto"
            | "AsRef"
            | "AsMut"
            | "Drop"
            | "Fn"
            | "FnMut"
            | "FnOnce"
            | "Sized"
            | "Unpin"
            | "JsValue"
            | "JsString"
            | "JsObject"
            | "JsArray"
            | "JsFn"
            | "Promise"
            | "TypedPromise"
            | "JsUint8Array"
            | "HostBox"
            | "HostHandle"
            | "HostValue"
            | "ToJs"
            | "FromJs"
            | "Self"
    )
}

pub(super) fn sanitize_generic_param_ident(raw: &str) -> String {
    let base = sanitize_type_ident(raw);
    if is_prelude_collision_type_param(&base) {
        format!("T{base}")
    } else {
        base
    }
}

pub(super) fn sanitize_type_params_with_renames(
    params: &[TsTypeParam],
) -> (Vec<String>, BTreeMap<String, TsType>) {
    let mut out = Vec::with_capacity(params.len());
    let mut seen = BTreeSet::new();
    let mut renames = BTreeMap::new();
    for tp in params {
        let mut ident = sanitize_generic_param_ident(&tp.name);
        let base = ident.clone();
        let mut n = 2usize;
        while !seen.insert(ident.clone()) {
            ident = format!("{base}{n}");
            n += 1;
        }
        if ident != tp.name {
            renames.insert(tp.name.clone(), type_param_ref(ident.clone()));
        }
        out.push(ident);
    }
    (out, renames)
}

pub(super) fn format_generics(params: &[String]) -> String {
    if params.is_empty() {
        String::new()
    } else {
        format!("<{}>", params.join(", "))
    }
}

/// Formats generic parameters for a Rust type declaration (`struct`, opaque `type`, or `type`
/// alias), attaching `= Default` on any trailing suffix that specifies concrete defaults.
pub(super) fn format_generics_with_defaults(params: &[(String, Option<String>)]) -> String {
    if params.is_empty() {
        return String::new();
    }
    let parts: Vec<String> = params
        .iter()
        .map(|(name, def)| match def {
            Some(d) => format!("{name} = {d}"),
            None => name.clone(),
        })
        .collect();
    format!("<{}>", parts.join(", "))
}

/// Returns `true` for module identifiers that collide with Rust standard-library or mires root
/// crates in Rust 2021 edition (e.g. a TypeScript `namespace core` producing `pub mod core`, which
/// breaks `core::...` paths and `use super::{core};`).
pub(super) fn is_reserved_rust_crate_mod(ident: &str) -> bool {
    matches!(
        strip_raw_prefix(ident),
        "core" | "std" | "alloc" | "mires" | "mires_web" | "mires_react"
    )
}

pub(super) fn format_extends_attr(bases: &[String]) -> Option<String> {
    match bases {
        [] => None,
        [single] => Some(format!("extends = {single}")),
        many => Some(format!("extends({})", many.join(", "))),
    }
}

pub(super) fn qualify_js_name(prefix: Option<&str>, name: &str) -> String {
    match prefix {
        Some(p) if !p.is_empty() => format!("{p}.{name}"),
        _ => name.to_owned(),
    }
}

/// Trims bulky MDN CSS reference tables (`| Chrome | Firefox | ...`), `**Syntax**:` /
/// `**Initial value**:` spec metadata blocks, and `@see https://developer.mozilla.org/...` lines
/// from JSDoc comments so generated Rust bindings stay readable and compact.
pub(super) fn trim_noisy_doc_lines(doc: &str) -> Vec<&str> {
    let mut kept: Vec<&str> = Vec::new();
    let mut in_fence = false;
    let mut skip_mdn_block = false;
    let mut skip_see_block = false;

    for raw_line in doc.trim().lines() {
        let line = raw_line.trim_end();
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            skip_mdn_block = false;
            skip_see_block = false;
            kept.push(line);
            continue;
        }
        if in_fence {
            kept.push(line);
            continue;
        }
        if trimmed.is_empty() {
            skip_mdn_block = false;
            skip_see_block = false;
            if !kept.is_empty() && !kept.last().is_some_and(|l| l.is_empty()) {
                kept.push("");
            }
            continue;
        }
        if is_mdn_metadata_line(trimmed) {
            skip_mdn_block = true;
            continue;
        }
        if is_mdn_see_line(trimmed) {
            skip_see_block = true;
            continue;
        }
        if skip_mdn_block || skip_see_block {
            if trimmed.starts_with("https://developer.mozilla.org/")
                || trimmed.starts_with('|')
                || trimmed.starts_with('-')
                || trimmed.starts_with('*')
                || trimmed.starts_with('`')
            {
                continue;
            }
            skip_mdn_block = false;
            skip_see_block = false;
        }
        if trimmed.starts_with('|') && trimmed.matches('|').count() >= 2 {
            continue;
        }
        if trimmed == "---" || trimmed == "***" {
            continue;
        }
        kept.push(line);
    }

    while kept.last().is_some_and(|l| l.is_empty()) {
        kept.pop();
    }
    kept
}

fn is_mdn_metadata_line(trimmed: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "**Syntax**:",
        "**Initial value**:",
        "**Applies to**:",
        "**Inherited**:",
        "**Percentages**:",
        "**Computed value**:",
        "**Animation type**:",
        "**Canonical order**:",
        "**Media**:",
    ];
    PREFIXES.iter().any(|prefix| trimmed.starts_with(prefix))
}

fn is_mdn_see_line(trimmed: &str) -> bool {
    (trimmed.starts_with("@see ") && trimmed.contains("developer.mozilla.org"))
        || trimmed.starts_with("https://developer.mozilla.org/")
        || trimmed.starts_with("[MDN Reference](https://developer.mozilla.org/")
}

pub(super) fn emit_doc_comment(out: &mut String, doc: Option<&str>, indent: usize) {
    let Some(doc) = doc else {
        return;
    };
    let lines = trim_noisy_doc_lines(doc);
    if lines.is_empty() {
        return;
    }
    let pad = " ".repeat(indent);
    let mut in_fence = false;
    for cleaned in lines {
        if cleaned.is_empty() {
            let _ = writeln!(out, "{pad}///");
        } else if cleaned.trim_start().starts_with("```") {
            if !in_fence && cleaned.trim() == "```" {
                // Prevent `rustdoc` from treating bare JSDoc code fences as Rust doctests.
                let _ = writeln!(out, "{pad}/// ```text");
            } else {
                let _ = writeln!(out, "{pad}/// {cleaned}");
            }
            in_fence = !in_fence;
        } else {
            let _ = writeln!(out, "{pad}/// {cleaned}");
        }
    }
}

pub(super) fn is_js_ident(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || c == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

pub(super) fn is_js_name(name: &str) -> bool {
    !name.is_empty() && name.split('.').all(is_js_ident)
}

pub(super) fn escape_rust_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

pub(super) fn strip_raw_prefix(ident: &str) -> &str {
    ident.strip_prefix("r#").unwrap_or(ident)
}

/// Strips any `r#` raw-identifier prefix and any redundant keyword-escape trailing `_`
/// (e.g. `type_` -> `type`, `match_` -> `match`, `self_` -> `self`) when preparing a base
/// identifier for a non-empty `_{suffix}` companion or overload name.
pub(super) fn strip_keyword_escape(ident: &str) -> &str {
    let raw = strip_raw_prefix(ident);
    if let Some(stem) = raw.strip_suffix('_') {
        if is_rust_raw_keyword(stem) || is_rust_non_raw_keyword(stem) {
            return stem;
        }
    }
    raw
}

/// Allocates a unique free-function identifier inside `js_bindings!` without `r#` raw prefixes
/// (because `js_bindings!` generates `mod __mires_binding_{ident}`, which rejects `r#` idents).
pub(super) fn allocate_unique_free_fn_ident(js_name: &str, used: &mut BTreeSet<String>) -> String {
    let first = sanitize_non_raw_snake_ident(js_name);
    if used.insert(first.clone()) {
        return first;
    }
    let base = strip_keyword_escape(&first);
    let mut n = 2usize;
    loop {
        let candidate = format!("{base}_{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

pub(super) fn sanitize_non_raw_snake_ident(raw: &str) -> String {
    let ident = sanitize_snake_ident(raw);
    if let Some(stripped) = ident.strip_prefix("r#") {
        format!("{stripped}_")
    } else {
        ident
    }
}

pub(super) fn allocate_unique_fn_ident(js_name: &str, used: &mut BTreeSet<String>) -> String {
    let first = sanitize_snake_ident(js_name);
    if used.insert(first.clone()) {
        return first;
    }
    let base = strip_keyword_escape(&first).to_owned();
    let mut n = 2usize;
    loop {
        let candidate = escape_rust_ident(&format!("{base}_{n}"));
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

pub(super) fn allocate_unique_field_ident(js_name: &str, used: &mut BTreeSet<String>) -> String {
    let first = sanitize_snake_ident(js_name);
    if !used.contains(&first) {
        used.insert(first.clone());
        return first;
    }
    let base = strip_keyword_escape(&first).to_owned();
    let prop_candidate = escape_rust_ident(&format!("{base}_prop"));
    if used.insert(prop_candidate.clone()) {
        return prop_candidate;
    }
    let mut n = 2usize;
    loop {
        let candidate = escape_rust_ident(&format!("{base}_{n}"));
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

pub(super) fn allocate_unique_const_ident(js_name: &str, used: &mut BTreeSet<String>) -> String {
    let first = to_screaming_snake(js_name);
    if used.insert(first.clone()) {
        return first;
    }
    let mut n = 2usize;
    loop {
        let candidate = format!("{first}_{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

pub(super) fn default_export_value_ident<'a>(name: &'a str, export: &ExportKind) -> &'a str {
    if matches!(export, ExportKind::Default)
        && (name == "default" || name.trim_matches('_').is_empty())
    {
        "default_export"
    } else {
        name
    }
}

pub(super) fn sanitize_param_ident(raw: &str, idx: usize) -> String {
    if raw.trim_matches('_').is_empty() {
        return format!("arg{idx}");
    }
    let cleaned = sanitize_snake_ident(raw);
    if cleaned == "_" || cleaned.is_empty() {
        format!("arg{idx}")
    } else {
        cleaned
    }
}

/// Converts a JS identifier or property key into a valid Rust `snake_case` identifier.
pub(crate) fn sanitize_snake_ident(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cleaned.push(ch);
        } else if ch == '$' {
            if !cleaned.is_empty() && !cleaned.ends_with('_') {
                cleaned.push('_');
            }
            cleaned.push_str("dollar");
        } else if !cleaned.is_empty() && !cleaned.ends_with('_') {
            cleaned.push('_');
        }
    }

    let snake = camel_to_snake(&cleaned);
    let trimmed = snake.trim_end_matches('_');
    let mut ident = if trimmed.is_empty() {
        if raw.contains('_') {
            "default_export".to_owned()
        } else {
            "item".to_owned()
        }
    } else {
        trimmed.to_owned()
    };

    if ident.as_bytes()[0].is_ascii_digit() {
        ident.insert(0, '_');
    }
    if ident == "_" {
        return "default_export".to_owned();
    }
    escape_rust_ident(&ident)
}

pub(super) fn class_rust_ident(raw: &str) -> String {
    if raw == "default" || raw.trim_matches('_').is_empty() {
        "DefaultExport".to_owned()
    } else {
        sanitize_type_ident(raw)
    }
}

/// Sanitizes a JS type / class / interface / generic name into a valid Rust type identifier.
///
/// Appends `_` instead of `r#` for Rust keywords so `#[js_interface]` can safely synthesize
/// `{Ident}Builder` without panicking in `format_ident!`.
pub(crate) fn sanitize_type_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else if ch == '$' {
            out.push_str("Dollar");
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        return "JsType".to_owned();
    }
    if out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, 'T');
    }
    if is_rust_non_raw_keyword(&out) || is_rust_raw_keyword(&out) {
        out.push('_');
    }
    out
}

pub(super) fn to_screaming_snake(raw: &str) -> String {
    let snake = strip_raw_prefix(&sanitize_snake_ident(raw)).to_ascii_uppercase();
    if snake.is_empty() {
        "VALUE".to_owned()
    } else if is_rust_non_raw_keyword(&snake) || is_rust_raw_keyword(&snake) {
        format!("{snake}_")
    } else {
        snake
    }
}

pub(super) fn camel_to_snake(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len() + 4);
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_uppercase() {
            let prev = i.checked_sub(1).map(|p| bytes[p]);
            let next = bytes.get(i + 1).copied();
            let boundary = match prev {
                Some(p) if p.is_ascii_lowercase() || p.is_ascii_digit() => true,
                Some(p)
                    if p.is_ascii_uppercase() && next.is_some_and(|n| n.is_ascii_lowercase()) =>
                {
                    true
                }
                _ => false,
            };
            if boundary && !out.is_empty() && !out.ends_with('_') {
                out.push('_');
            }
            out.push(b.to_ascii_lowercase() as char);
        } else {
            out.push(b as char);
        }
    }
    out
}

/// Mirrors `mires_marker_abi::export::RenameRule::CamelCase` for `#[js_interface]`.
pub(super) fn snake_to_camel(ident: &str) -> String {
    let leading = ident.bytes().take_while(|&b| b == b'_').count();
    let rest = &ident[leading..];
    if rest.is_empty() {
        return ident.to_owned();
    }
    let trailing = rest.bytes().rev().take_while(|&b| b == b'_').count();
    let core = &rest[..rest.len() - trailing];

    let mut out = String::with_capacity(ident.len());
    out.push_str(&ident[..leading]);
    let mut first = true;
    for part in core.split('_') {
        if part.is_empty() {
            continue;
        }
        if first {
            out.push_str(part);
            first = false;
        } else {
            let mut chars = part.chars();
            if let Some(c) = chars.next() {
                out.push(c.to_ascii_uppercase());
                out.push_str(chars.as_str());
            }
        }
    }
    out.push_str(&rest[rest.len() - trailing..]);
    out
}

pub(super) fn escape_rust_ident(ident: &str) -> String {
    if is_rust_non_raw_keyword(ident) {
        format!("{ident}_")
    } else if is_rust_raw_keyword(ident) {
        format!("r#{ident}")
    } else {
        ident.to_owned()
    }
}

pub(super) fn is_rust_non_raw_keyword(ident: &str) -> bool {
    matches!(ident, "self" | "Self" | "super" | "crate")
}

pub(super) fn is_rust_raw_keyword(ident: &str) -> bool {
    matches!(
        ident,
        "as" | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "static"
            | "struct"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "abstract"
            | "become"
            | "box"
            | "do"
            | "final"
            | "gen"
            | "macro"
            | "override"
            | "priv"
            | "try"
            | "typeof"
            | "unsized"
            | "virtual"
            | "yield"
    )
}

pub(super) fn parse_ts_int(raw: &str) -> Result<i64, ()> {
    let cleaned = raw.trim().replace('_', "");
    let (neg, rest) = match cleaned.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, cleaned.as_str()),
    };
    let val = if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).map_err(|_| ())?
    } else if let Some(bin) = rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
        i64::from_str_radix(bin, 2).map_err(|_| ())?
    } else if let Some(oct) = rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
        i64::from_str_radix(oct, 8).map_err(|_| ())?
    } else {
        rest.parse::<i64>().map_err(|_| ())?
    };
    Ok(if neg { -val } else { val })
}

pub(super) fn format_f64_literal(raw: &str) -> String {
    if let Ok(int_val) = parse_ts_int(raw) {
        return format!("{int_val}.0");
    }
    let cleaned = raw.trim().replace('_', "");
    if let Ok(f) = cleaned.parse::<f64>() {
        if f.fract() == 0.0
            && !cleaned.contains('.')
            && !cleaned.contains('e')
            && !cleaned.contains('E')
        {
            format!("{cleaned}.0")
        } else {
            cleaned
        }
    } else {
        "0.0".to_owned()
    }
}
