//! ESM import insertion and bundler config object patching for Vite, Next.js, and esbuild.

use crate::scaffold::DependencySpecs;

use super::js_lexer::{
    advance_js_ident, find_matching_delim, find_plugins_array_in_object_literal,
    find_unique_top_level_binding_rhs, is_expr_terminator, is_js_ident_continue, is_js_ident_start,
    skip_block_comment, skip_bom, skip_line_comment, skip_quoted, skip_template,
    skip_ts_angle_type, skip_ws_and_comments, starts_with_keyword,
};

/// Find byte offset right after leading BOM, shebang, `/// <reference ... />`, header comments,
/// and `'use strict'` directives so inserted ESM `import` lines stay valid TypeScript/JS.
fn find_esm_import_insert_offset(raw: &str) -> usize {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;

    // UTF-8 BOM
    if bytes.starts_with(b"\xef\xbb\xbf") {
        pos = 3;
    }
    // Shebang
    if bytes[pos..].starts_with(b"#!") {
        pos = advance_past_line(bytes, pos);
    }

    loop {
        let before = pos;
        // Skip horizontal whitespace and empty lines.
        while pos < len && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= len {
            return before;
        }
        // Single-line comment (including `/// <reference ... />` triple-slash directives).
        if bytes[pos] == b'/' && pos + 1 < len && bytes[pos + 1] == b'/' {
            pos = advance_past_line(bytes, pos);
            continue;
        }
        // Block comment.
        if bytes[pos] == b'/' && pos + 1 < len && bytes[pos + 1] == b'*' {
            if let Some(end) = skip_block_comment(bytes, pos) {
                pos = end;
                if pos < len && bytes[pos] == b'\r' {
                    pos += 1;
                }
                if pos < len && bytes[pos] == b'\n' {
                    pos += 1;
                }
                continue;
            }
            return before;
        }
        // Directive prologue (`"use strict";` / `'use strict';`).
        if bytes[pos..].starts_with(b"\"use strict\"") || bytes[pos..].starts_with(b"'use strict'")
        {
            pos = advance_past_line(bytes, pos);
            continue;
        }
        return before;
    }
}

fn advance_past_line(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && bytes[pos] != b'\n' {
        pos += 1;
    }
    if pos < bytes.len() && bytes[pos] == b'\n' {
        pos += 1;
    }
    pos
}

fn insert_esm_imports(raw: &str, imports: &[&str]) -> (String, usize) {
    let offset = find_esm_import_insert_offset(raw);
    let mut block = String::new();
    for imp in imports {
        block.push_str(imp);
        block.push('\n');
    }
    let mut out = String::with_capacity(raw.len() + block.len());
    out.push_str(&raw[..offset]);
    out.push_str(&block);
    out.push_str(&raw[offset..]);
    (out, block.len())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PluginsConfigKind {
    Vite,
    Esbuild,
}

fn line_indent_at(text: &str, pos: usize) -> &str {
    let line_start = text[..pos].rfind('\n').map_or(0, |nl| nl + 1);
    let line_prefix = &text[line_start..pos];
    let indent_len = line_prefix
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();
    &line_prefix[..indent_len]
}

fn entry_indent_for(line_indent: &str) -> String {
    if line_indent.contains('\t') {
        format!("{line_indent}\t")
    } else if line_indent.len() >= 2 {
        format!("{line_indent}  ")
    } else {
        "    ".to_owned()
    }
}

fn format_plugin_entry(entry: &str, entry_indent: &str) -> String {
    if entry_indent == "    " || !entry.contains('\n') {
        return entry.to_owned();
    }
    entry
        .lines()
        .enumerate()
        .map(|(idx, line)| {
            if idx == 0 {
                line.to_owned()
            } else if let Some(rest) = line.strip_prefix("    ") {
                format!("{entry_indent}{rest}")
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(super) fn patch_plugins_array_config(
    raw: &str,
    kind: PluginsConfigKind,
    imports: &[&str],
    entries: &[&str],
) -> Option<String> {
    let bracket_pos = match kind {
        PluginsConfigKind::Vite => find_vite_plugins_array_open(raw)?,
        PluginsConfigKind::Esbuild => find_esbuild_plugins_array_open(raw)?,
    };
    let (with_imports, shift) = insert_esm_imports(raw, imports);
    let open_pos = bracket_pos + shift;
    let close_pos = find_matching_delim(with_imports.as_bytes(), open_pos, b'[', b']')?;
    let insert_pos = open_pos + 1;

    let line_indent = line_indent_at(&with_imports, open_pos);
    let entry_indent = entry_indent_for(line_indent);
    let inner = &with_imports[insert_pos..close_pos];

    let mut out = String::with_capacity(with_imports.len() + 128);
    out.push_str(&with_imports[..insert_pos]);
    for entry in entries {
        out.push('\n');
        out.push_str(&entry_indent);
        out.push_str(&format_plugin_entry(entry, &entry_indent));
        out.push(',');
    }

    if inner.trim().is_empty() {
        out.push('\n');
        out.push_str(line_indent);
        out.push_str(&with_imports[close_pos..]);
    } else {
        let horiz_len = inner
            .bytes()
            .take_while(|&b| b == b' ' || b == b'\t')
            .count();
        let after_horiz = &inner[horiz_len..];
        if after_horiz.starts_with('\n') || after_horiz.starts_with("\r\n") {
            out.push_str(&with_imports[insert_pos + horiz_len..]);
        } else if !after_horiz.contains('\n') {
            let trimmed_inner = after_horiz.trim_end_matches([' ', '\t']);
            out.push('\n');
            out.push_str(&entry_indent);
            out.push_str(trimmed_inner);
            out.push('\n');
            out.push_str(line_indent);
            out.push_str(&with_imports[close_pos..]);
        } else {
            out.push('\n');
            out.push_str(&entry_indent);
            out.push_str(&with_imports[insert_pos + horiz_len..]);
        }
    }
    Some(out)
}

#[cfg(test)]
pub(super) fn patch_vite_config(raw: &str, plugin_call: &str) -> Option<String> {
    patch_plugins_array_config(
        raw,
        PluginsConfigKind::Vite,
        &["import { miresVitePlugin } from \"unplugin-mires/vite\";"],
        &[plugin_call],
    )
}

pub(super) fn patch_nextjs_config(
    raw: &str,
    crate_dir: &str,
    deps: &DependencySpecs,
    typescript: bool,
) -> Option<String> {
    let (export_pos, expr_start) = find_export_default_span(raw)?;
    let tail = raw[expr_start..].trim();
    let expr = tail.strip_suffix(';').unwrap_or(tail).trim();
    if expr.is_empty() || js_contains_code_token(raw, "miresNextConfig") {
        return None;
    }

    let mut rewritten = raw[..export_pos].to_owned();
    rewritten.push_str(&deps.nextjs_config(crate_dir, expr, typescript));
    Some(rewritten)
}

/// Find `(export_start, default_end)` byte offsets of top-level `export default` outside comments
/// and strings.
fn find_export_default_span(raw: &str) -> Option<(usize, usize)> {
    let b = raw.as_bytes();
    let len = b.len();
    let mut i = skip_bom(b);
    let mut depth = 0usize;
    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < len && b[i + 1] == b'*' => {
                i = skip_block_comment(b, i)?;
            }
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
            }
            b'`' => {
                i = skip_template(b, i + 1)?;
            }
            b'{' | b'(' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b')' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            c if is_js_ident_start(c) => {
                let start = i;
                i = advance_js_ident(b, i);
                if depth == 0 && &b[start..i] == b"export" {
                    let after_ws = skip_ws_and_comments(b, i)?;
                    if starts_with_keyword(b, after_ws, b"default") {
                        return Some((start, after_ws + b"default".len()));
                    }
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    None
}

/// Checks whether a literal code pattern (e.g. `module.exports`, `require(`, `react(`) occurs
/// outside comments and string/template literals.
pub(super) fn js_contains_code_token(raw: &str, needle: &str) -> bool {
    let b = raw.as_bytes();
    let needle_bytes = needle.as_bytes();
    let len = b.len();
    let mut i = skip_bom(b);
    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < len && b[i + 1] == b'*' => {
                let Some(end) = skip_block_comment(b, i) else {
                    return false;
                };
                i = end;
            }
            b'\'' | b'"' => {
                let q = b[i];
                let Some(end) = skip_quoted(b, i + 1, q) else {
                    return false;
                };
                i = end;
            }
            b'`' => {
                let Some(end) = skip_template(b, i + 1) else {
                    return false;
                };
                i = end;
            }
            _ => {
                if b[i..].starts_with(needle_bytes) {
                    let prev_ok = i == 0 || !is_js_ident_continue(b[i - 1]);
                    if prev_ok {
                        return true;
                    }
                }
                i += 1;
            }
        }
    }
    false
}

/// Locates the `[` byte index of the top-level `plugins: [...]` property inside the exported Vite
/// config object literal (`export default { ... }`, `defineConfig({ ... })`, arrow/function
/// wrappers, or an unambiguous top-level binding `export default config`).
///
/// Only matches `plugins` at depth 1 of the exported config object so nested `plugins` arrays
/// (such as `build.rollupOptions.plugins`) and unrelated bindings are never mutated.
pub(super) fn find_vite_plugins_array_open(raw: &str) -> Option<usize> {
    let b = raw.as_bytes();
    let (_, expr_start) = find_export_default_span(raw)?;
    let obj_brace = resolve_config_object_brace(b, expr_start, true, 3)?;
    find_plugins_array_in_object_literal(b, obj_brace)
}

/// Locates the `[` byte index of the top-level `plugins: [...]` property inside an esbuild
/// `build({ ... })` / `buildSync({ ... })` / `context({ ... })` options object literal (falling
/// back to an `export default { ... }` config object for `esbuild.config.*`).
pub(super) fn find_esbuild_plugins_array_open(raw: &str) -> Option<usize> {
    let b = raw.as_bytes();
    let len = b.len();
    let mut i = skip_bom(b);
    let mut prev_word_was_function = false;
    let mut matches = Vec::new();

    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < len && b[i + 1] == b'*' => {
                i = skip_block_comment(b, i)?;
            }
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
                prev_word_was_function = false;
            }
            b'`' => {
                i = skip_template(b, i + 1)?;
                prev_word_was_function = false;
            }
            c if is_js_ident_start(c) => {
                let start = i;
                i = advance_js_ident(b, i);
                let ident = &b[start..i];
                if !prev_word_was_function && matches!(ident, b"build" | b"buildSync" | b"context")
                {
                    let after = skip_ws_and_comments(b, i)?;
                    if b.get(after).copied() == Some(b'(') {
                        let arg_start = skip_ws_and_comments(b, after + 1)?;
                        if let Some(obj_brace) = resolve_config_object_brace(b, arg_start, false, 3)
                        {
                            if let Some(open) = find_plugins_array_in_object_literal(b, obj_brace) {
                                matches.push(open);
                            }
                        }
                    }
                }
                prev_word_was_function = ident == b"function";
            }
            c if c.is_ascii_whitespace() => {
                i += 1;
            }
            _ => {
                prev_word_was_function = false;
                i += 1;
            }
        }
    }

    match matches.as_slice() {
        [single] => Some(*single),
        [] => find_vite_plugins_array_open(raw),
        _ => None,
    }
}

/// Resolves an expression starting at `expr_start` to the `{` byte index of its config object
/// literal, unwrapping parentheses, TypeScript angle-bracket casts, optional `defineConfig(...)`
/// and function/arrow wrappers (when `allow_vite_wrappers` is `true`), and unambiguous top-level
/// variable bindings.
fn resolve_config_object_brace(
    b: &[u8],
    expr_start: usize,
    allow_vite_wrappers: bool,
    mut ident_fuel: usize,
) -> Option<usize> {
    let mut i = expr_start;
    for _ in 0..16 {
        i = skip_ws_and_comments(b, i)?;
        let cur = *b.get(i)?;
        if cur == b'{' {
            return Some(i);
        }
        if cur == b'<' {
            i = skip_ts_angle_type(b, i)?;
            continue;
        }
        if cur == b'(' {
            let close = find_matching_delim(b, i, b'(', b')')?;
            let after = skip_ws_and_comments(b, close + 1)?;
            if allow_vite_wrappers {
                if let Some(arrow_end) = match_arrow_after_params(b, after) {
                    let body = skip_ws_and_comments(b, arrow_end)?;
                    if b.get(body).copied() == Some(b'{') {
                        let ret_expr = find_unique_return_expr_in_block(b, body)?;
                        i = ret_expr;
                        continue;
                    }
                    i = body;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if is_js_ident_start(cur) {
            let ident_end = advance_js_ident(b, i);
            let ident = &b[i..ident_end];
            if allow_vite_wrappers && ident == b"async" {
                i = ident_end;
                continue;
            }
            if allow_vite_wrappers && ident == b"function" {
                let body_brace = find_function_body_brace(b, ident_end)?;
                i = find_unique_return_expr_in_block(b, body_brace)?;
                continue;
            }
            let after = skip_ws_and_comments(b, ident_end)?;
            if allow_vite_wrappers && b[after..].starts_with(b"=>") {
                let body = skip_ws_and_comments(b, after + 2)?;
                if b.get(body).copied() == Some(b'{') {
                    i = find_unique_return_expr_in_block(b, body)?;
                    continue;
                }
                i = body;
                continue;
            }
            // Optional member chain (e.g. `vite.defineConfig(...)`).
            let mut last_ident = ident;
            let mut chain_end = after;
            let mut has_member_chain = false;
            while b.get(chain_end).copied() == Some(b'.') {
                has_member_chain = true;
                let next = skip_ws_and_comments(b, chain_end + 1)?;
                if !b.get(next).copied().is_some_and(is_js_ident_start) {
                    return None;
                }
                let next_end = advance_js_ident(b, next);
                last_ident = &b[next..next_end];
                chain_end = skip_ws_and_comments(b, next_end)?;
            }
            if allow_vite_wrappers
                && last_ident == b"defineConfig"
                && b.get(chain_end).copied() == Some(b'(')
            {
                i = chain_end + 1;
                continue;
            }
            if !has_member_chain && is_expr_terminator(b, after) {
                ident_fuel = ident_fuel.checked_sub(1)?;
                i = find_unique_top_level_binding_rhs(b, ident)?;
                continue;
            }
            return None;
        }
        return None;
    }
    None
}

/// Matches `=>` or `: <ReturnType> =>` immediately after a function/arrow parameter list `)`,
/// returning the byte index right after `=>`.
fn match_arrow_after_params(b: &[u8], start: usize) -> Option<usize> {
    if b[start..].starts_with(b"=>") {
        return Some(start + 2);
    }
    if b.get(start).copied() != Some(b':') {
        return None;
    }
    let len = b.len();
    let mut i = start + 1;
    let mut delim_depth = 0usize;
    let mut angle_depth = 0usize;
    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => i = skip_line_comment(b, i),
            b'/' if i + 1 < len && b[i + 1] == b'*' => i = skip_block_comment(b, i)?,
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
            }
            b'`' => i = skip_template(b, i + 1)?,
            b'=' if i + 1 < len && b[i + 1] == b'>' => {
                if delim_depth == 0 && angle_depth == 0 {
                    return Some(i + 2);
                }
                i += 2;
            }
            b'(' | b'[' | b'{' => {
                delim_depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                if delim_depth == 0 {
                    return None;
                }
                delim_depth -= 1;
                i += 1;
            }
            b'<' => {
                angle_depth += 1;
                i += 1;
            }
            b'>' => {
                angle_depth = angle_depth.saturating_sub(1);
                i += 1;
            }
            b';' if delim_depth == 0 && angle_depth == 0 => return None,
            _ => i += 1,
        }
    }
    None
}

/// Advances from immediately after `function` to the opening `{` of its body block.
fn find_function_body_brace(b: &[u8], start: usize) -> Option<usize> {
    let mut i = skip_ws_and_comments(b, start)?;
    if b.get(i).copied() == Some(b'*') {
        i = skip_ws_and_comments(b, i + 1)?;
    }
    if b.get(i).copied().is_some_and(is_js_ident_start) {
        i = advance_js_ident(b, i);
        i = skip_ws_and_comments(b, i)?;
    }
    if b.get(i).copied() == Some(b'<') {
        i = skip_ts_angle_type(b, i)?;
        i = skip_ws_and_comments(b, i)?;
    }
    if b.get(i).copied() != Some(b'(') {
        return None;
    }
    let close = find_matching_delim(b, i, b'(', b')')?;
    let mut cur = skip_ws_and_comments(b, close + 1)?;
    if b.get(cur).copied() == Some(b'{') {
        return Some(cur);
    }
    if b.get(cur).copied() != Some(b':') {
        return None;
    }
    // Skip TS return type annotation until the function body `{` at depth 0.
    cur += 1;
    let mut paren_bracket_depth = 0usize;
    let mut angle_depth = 0usize;
    let mut prev_sig: u8 = b':';
    while cur < b.len() {
        match b[cur] {
            b'/' if cur + 1 < b.len() && b[cur + 1] == b'/' => cur = skip_line_comment(b, cur),
            b'/' if cur + 1 < b.len() && b[cur + 1] == b'*' => cur = skip_block_comment(b, cur)?,
            b'\'' | b'"' => {
                let q = b[cur];
                cur = skip_quoted(b, cur + 1, q)?;
                prev_sig = q;
            }
            b'`' => {
                cur = skip_template(b, cur + 1)?;
                prev_sig = b'`';
            }
            b'=' if cur + 1 < b.len() && b[cur + 1] == b'>' => {
                prev_sig = b'>';
                cur += 2;
            }
            b'(' | b'[' => {
                paren_bracket_depth += 1;
                prev_sig = b[cur];
                cur += 1;
            }
            b')' | b']' => {
                paren_bracket_depth = paren_bracket_depth.saturating_sub(1);
                prev_sig = b[cur];
                cur += 1;
            }
            b'<' => {
                angle_depth += 1;
                prev_sig = b'<';
                cur += 1;
            }
            b'>' => {
                angle_depth = angle_depth.saturating_sub(1);
                prev_sig = b'>';
                cur += 1;
            }
            b'{' if paren_bracket_depth == 0 && angle_depth == 0 => {
                // Distinguish a type literal `{ a: number }` (immediately after `:`, `|`, `&`, `=>`)
                // from the function body `{` (after a type name, `>`, `)`, `]`, or `}`).
                if matches!(prev_sig, b':' | b'|' | b'&') {
                    cur = find_matching_delim(b, cur, b'{', b'}')? + 1;
                    prev_sig = b'}';
                } else {
                    return Some(cur);
                }
            }
            b'{' => {
                cur = find_matching_delim(b, cur, b'{', b'}')? + 1;
                prev_sig = b'}';
            }
            b';' if paren_bracket_depth == 0 && angle_depth == 0 => return None,
            c if c.is_ascii_whitespace() => cur += 1,
            c => {
                prev_sig = c;
                cur += 1;
            }
        }
    }
    None
}

/// Finds the expression start of a unique `return <expr>` statement inside a function body `{ ... }`.
///
/// Fails closed (`None`) if the block has zero or multiple returns, or contains a `return` inside
/// a control-flow branch (`if`/`else`/`switch`/`try`/`catch`).
fn find_unique_return_expr_in_block(b: &[u8], block_open: usize) -> Option<usize> {
    let block_close = find_matching_delim(b, block_open, b'{', b'}')?;
    let mut i = block_open + 1;
    let mut depth = 0usize;
    let mut paren_depth = 0usize;
    let mut returns = Vec::new();
    let mut prev_byte: u8 = b'{';
    let mut pending_control_block = false;
    let mut control_stack: Vec<usize> = Vec::new();

    while i < block_close {
        match b[i] {
            b'/' if i + 1 < block_close && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < block_close && b[i + 1] == b'*' => {
                i = skip_block_comment(b, i)?;
            }
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
                prev_byte = q;
            }
            b'`' => {
                i = skip_template(b, i + 1)?;
                prev_byte = b'`';
            }
            b'(' => {
                depth += 1;
                paren_depth += 1;
                prev_byte = b'(';
                i += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                paren_depth = paren_depth.saturating_sub(1);
                prev_byte = b')';
                i += 1;
            }
            b'[' => {
                depth += 1;
                prev_byte = b'[';
                i += 1;
            }
            b']' => {
                depth = depth.saturating_sub(1);
                prev_byte = b']';
                i += 1;
            }
            b'{' => {
                depth += 1;
                if pending_control_block && paren_depth == 0 {
                    control_stack.push(depth);
                    pending_control_block = false;
                }
                prev_byte = b'{';
                i += 1;
            }
            b'}' => {
                if control_stack.last().copied() == Some(depth) {
                    control_stack.pop();
                }
                depth = depth.saturating_sub(1);
                prev_byte = b'}';
                i += 1;
            }
            c if is_js_ident_start(c) => {
                let start = i;
                i = advance_js_ident(b, i);
                let ident = &b[start..i];
                if prev_byte != b'.' {
                    if ident == b"return" {
                        if depth == 0 {
                            returns.push(skip_ws_and_comments(b, i)?);
                        } else if control_stack.last().copied() == Some(depth) {
                            return None;
                        }
                    } else if (depth == 0 || control_stack.last().copied() == Some(depth))
                        && matches!(
                            ident,
                            b"if" | b"else" | b"switch" | b"try" | b"catch" | b"for" | b"while"
                        )
                    {
                        pending_control_block = true;
                    }
                }
                prev_byte = b'a';
            }
            c if c.is_ascii_whitespace() => {
                i += 1;
            }
            c => {
                if c == b';' {
                    pending_control_block = false;
                }
                prev_byte = c;
                i += 1;
            }
        }
    }

    match returns.as_slice() {
        [single] => Some(*single),
        _ => None,
    }
}
