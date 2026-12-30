//! Local JS/TS/TSX/JSX asset resolution, pure-Rust ESM graph walking, specifier rewriting,
//! and isolated local subgraph compilation for `--npm` packages.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::convert::Infallible;
use std::fs;
use std::io::{Read as _, Write as _};
use std::ops::ControlFlow;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use mires_config::{ArtifactManifest, SafeRelPath, Sha256Hex};
use serde::{Deserialize, Serialize};

use crate::error::{command_failed, io_err, MiresError, Result};
use crate::metadata::{normalize_lexical_path, ResolvedNpmConfig};
use crate::npm;
use crate::util::{canonicalize_clean, fingerprint, TempFileGuard};

use super::manifest::{
    classify_non_portable_npm_import, extract_local_asset_candidates, has_leading_directive,
    NonPortableImportReason,
};
use super::publish::same_existing_file;

const LOCAL_BUNDLE_SCRIPT: &str = include_str!("local_bundle.cjs");

/// Subdirectory inside `out_dir` where compiled local TS/TSX/JSX/CSS bundles are staged.
pub(crate) const LOCAL_BUNDLE_SUBDIR: &str = "_mires_local";

const TS_JS_RESOLVE_EXTS: &[&str] = &[".tsx", ".ts", ".mts", ".cts", ".jsx", ".js", ".mjs", ".cjs"];

// ============================================================================
// Pure-Rust JS/ESM Lexer, Specifier Extractor, Rewriter, and Export Detector
// ============================================================================

/// Kind of ES module specifier statement encountered in JS/TS source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum EsmSpecifierKind {
    StaticImport,
    StaticReexport,
    DynamicImport,
}

/// Extracted ES module specifier along with the exact byte span of its string literal token
/// (including opening and closing quotes).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct EsmSpecifierSpan {
    pub(crate) specifier: String,
    pub(crate) literal_start: usize,
    pub(crate) literal_end: usize,
    pub(crate) kind: EsmSpecifierKind,
}

/// Result of a single streaming pass over JS/ESM source extracting both all ESM specifiers and
/// whether any top-level `export` declaration exists.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct EsmScanSummary {
    pub(crate) specifiers: Vec<EsmSpecifierSpan>,
    pub(crate) has_any_export: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum JsToken<'a> {
    Ident(&'a str),
    String { start: usize, end: usize },
    NoSubTemplate { start: usize, end: usize },
    Punct(u8),
    OtherValue,
}

#[derive(Clone, Copy, Debug)]
enum TemplateState {
    Text { start: usize, has_interp: bool },
    Interp(usize),
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$' || b >= 0x80
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b >= 0x80
}

fn keyword_allows_regex(ident: &str) -> bool {
    matches!(
        ident,
        "return"
            | "case"
            | "throw"
            | "typeof"
            | "void"
            | "delete"
            | "in"
            | "instanceof"
            | "new"
            | "await"
            | "yield"
            | "else"
            | "do"
            | "export"
            | "default"
    )
}

fn skip_line_comment(b: &[u8], mut i: usize) -> usize {
    i += 2;
    while i < b.len() && b[i] != b'\n' {
        i += 1;
    }
    i
}

fn skip_block_comment(b: &[u8], mut i: usize) -> usize {
    i += 2;
    while i + 1 < b.len() {
        if b[i] == b'*' && b[i + 1] == b'/' {
            return i + 2;
        }
        i += 1;
    }
    b.len()
}

fn scan_quoted(b: &[u8], start: usize, quote: u8) -> usize {
    let mut i = start + 1;
    while i < b.len() {
        if b[i] == b'\\' {
            i = (i + 2).min(b.len());
            continue;
        }
        if b[i] == quote {
            return i + 1;
        }
        i += 1;
    }
    b.len()
}

/// Attempt to scan a JS regex literal `/pattern/flags` starting at `start`.
/// Returns `None` if an unescaped newline or EOF is reached before closing `/` (indicating
/// division rather than a regex literal).
fn try_scan_regex(b: &[u8], start: usize) -> Option<usize> {
    let mut i = start + 1;
    let mut in_class = false;
    while i < b.len() {
        match b[i] {
            b'\\' => {
                if i + 1 >= b.len() || matches!(b[i + 1], b'\n' | b'\r') {
                    return None;
                }
                i += 2;
            }
            b'\n' | b'\r' => return None,
            b'[' => {
                in_class = true;
                i += 1;
            }
            b']' => {
                in_class = false;
                i += 1;
            }
            b'/' if !in_class => {
                i += 1;
                while i < b.len() && is_ident_continue(b[i]) {
                    i += 1;
                }
                return Some(i);
            }
            _ => i += 1,
        }
    }
    None
}

/// Streaming byte-level JS/ESM lexer yielding one token at a time with O(template nesting)
/// memory and zero `Vec<JsToken>` allocation. Skips BOM, `#!` shebang, comments, string
/// interiors, regex literals, and template text while tokenizing expressions inside template
/// `${ ... }` interpolations.
#[derive(Clone)]
struct JsTokenCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    prev_allows_regex: bool,
    tpl_stack: Vec<TemplateState>,
}

impl<'a> JsTokenCursor<'a> {
    fn new(src: &'a str) -> Self {
        let bytes = src.as_bytes();
        let len = bytes.len();
        let mut pos = if bytes.starts_with(b"\xef\xbb\xbf") {
            3
        } else {
            0
        };
        if pos + 1 < len && bytes[pos] == b'#' && bytes[pos + 1] == b'!' {
            while pos < len && bytes[pos] != b'\n' {
                pos += 1;
            }
        }
        Self {
            src,
            bytes,
            pos,
            prev_allows_regex: true,
            tpl_stack: Vec::new(),
        }
    }

    fn next_token(&mut self) -> Option<JsToken<'a>> {
        let b = self.bytes;
        let len = b.len();

        while self.pos < len {
            if matches!(self.tpl_stack.last(), Some(TemplateState::Text { .. })) {
                match b[self.pos] {
                    b'\\' => {
                        self.pos = (self.pos + 2).min(len);
                    }
                    b'`' => {
                        let Some(TemplateState::Text { start, has_interp }) = self.tpl_stack.pop()
                        else {
                            unreachable!("matched TemplateState::Text")
                        };
                        self.pos += 1;
                        self.prev_allows_regex = false;
                        return Some(if has_interp {
                            JsToken::OtherValue
                        } else {
                            JsToken::NoSubTemplate {
                                start,
                                end: self.pos,
                            }
                        });
                    }
                    b'$' if self.pos + 1 < len && b[self.pos + 1] == b'{' => {
                        if let Some(TemplateState::Text { has_interp, .. }) =
                            self.tpl_stack.last_mut()
                        {
                            *has_interp = true;
                        }
                        self.tpl_stack.push(TemplateState::Interp(1));
                        self.prev_allows_regex = true;
                        self.pos += 2;
                        return Some(JsToken::Punct(b'{'));
                    }
                    _ => self.pos += 1,
                }
                continue;
            }

            let c = b[self.pos];
            if c.is_ascii_whitespace() {
                self.pos += 1;
                continue;
            }
            if c == b'/' && self.pos + 1 < len && b[self.pos + 1] == b'/' {
                self.pos = skip_line_comment(b, self.pos);
                continue;
            }
            if c == b'/' && self.pos + 1 < len && b[self.pos + 1] == b'*' {
                self.pos = skip_block_comment(b, self.pos);
                continue;
            }
            if c == b'/' && self.prev_allows_regex {
                if let Some(end) = try_scan_regex(b, self.pos) {
                    self.pos = end;
                    self.prev_allows_regex = false;
                    return Some(JsToken::OtherValue);
                }
            }
            if c == b'\'' || c == b'"' {
                let start = self.pos;
                let end = scan_quoted(b, start, c);
                self.pos = end;
                self.prev_allows_regex = false;
                return Some(JsToken::String { start, end });
            }
            if c == b'`' {
                self.tpl_stack.push(TemplateState::Text {
                    start: self.pos,
                    has_interp: false,
                });
                self.pos += 1;
                continue;
            }
            if c.is_ascii_digit() {
                self.pos += 1;
                while self.pos < len && (is_ident_continue(b[self.pos]) || b[self.pos] == b'.') {
                    self.pos += 1;
                }
                self.prev_allows_regex = false;
                return Some(JsToken::OtherValue);
            }
            if is_ident_start(c) {
                let start = self.pos;
                self.pos += 1;
                while self.pos < len && is_ident_continue(b[self.pos]) {
                    self.pos += 1;
                }
                let ident = &self.src[start..self.pos];
                self.prev_allows_regex = keyword_allows_regex(ident);
                return Some(JsToken::Ident(ident));
            }

            if let Some(TemplateState::Interp(braces)) = self.tpl_stack.last_mut() {
                if c == b'{' {
                    *braces += 1;
                } else if c == b'}' {
                    *braces -= 1;
                    if *braces == 0 {
                        self.tpl_stack.pop();
                        self.pos += 1;
                        return Some(JsToken::Punct(b'}'));
                    }
                }
            }

            // Handle `++` / `--` so `/` after postfix increment is division.
            if (c == b'+' || c == b'-') && self.pos + 1 < len && b[self.pos + 1] == c {
                self.pos += 2;
                return Some(JsToken::Punct(c));
            }

            self.pos += 1;
            self.prev_allows_regex = !matches!(c, b')' | b']');
            return Some(JsToken::Punct(c));
        }

        None
    }
}

fn decode_js_string_literal(raw_literal: &str) -> Option<String> {
    let bytes = raw_literal.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let quote = bytes[0];
    if !matches!(quote, b'\'' | b'"') || bytes[bytes.len() - 1] != quote {
        return None;
    }
    let inner = &raw_literal[1..raw_literal.len() - 1];
    if !inner.contains('\\') {
        return Some(inner.to_owned());
    }
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        let Some(esc) = chars.next() else {
            break;
        };
        match esc {
            '\n' => {}
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
            }
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            '0' => out.push('\0'),
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            'x' => {
                let h1 = chars.next()?;
                let h2 = chars.next()?;
                let hex = format!("{h1}{h2}");
                let code = u32::from_str_radix(&hex, 16).ok()?;
                out.push(char::from_u32(code)?);
            }
            'u' => {
                if chars.peek() == Some(&'{') {
                    chars.next();
                    let mut hex = String::new();
                    for c in chars.by_ref() {
                        if c == '}' {
                            break;
                        }
                        hex.push(c);
                    }
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    out.push(char::from_u32(code)?);
                } else {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    out.push(char::from_u32(code)?);
                }
            }
            other => out.push(other),
        }
    }
    Some(out)
}

fn decode_js_no_sub_template(raw_literal: &str) -> Option<String> {
    let bytes = raw_literal.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'`' || bytes[bytes.len() - 1] != b'`' {
        return None;
    }
    let inner = &raw_literal[1..raw_literal.len() - 1];
    if !inner.contains('\\') && !inner.contains('\r') {
        return Some(inner.to_owned());
    }
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
            continue;
        }
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        let Some(esc) = chars.next() else {
            break;
        };
        match esc {
            '\n' => {}
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
            }
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            '0' => out.push('\0'),
            '\\' => out.push('\\'),
            '`' => out.push('`'),
            '$' => out.push('$'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            'x' => {
                let h1 = chars.next()?;
                let h2 = chars.next()?;
                let hex = format!("{h1}{h2}");
                let code = u32::from_str_radix(&hex, 16).ok()?;
                out.push(char::from_u32(code)?);
            }
            'u' => {
                if chars.peek() == Some(&'{') {
                    chars.next();
                    let mut hex = String::new();
                    for c in chars.by_ref() {
                        if c == '}' {
                            break;
                        }
                        hex.push(c);
                    }
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    out.push(char::from_u32(code)?);
                } else {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    out.push(char::from_u32(code)?);
                }
            }
            other => out.push(other),
        }
    }
    Some(out)
}

fn decode_js_static_string_token(src: &str, tok: JsToken<'_>) -> Option<(String, usize, usize)> {
    match tok {
        JsToken::String { start, end } => {
            decode_js_string_literal(&src[start..end]).map(|s| (s, start, end))
        }
        JsToken::NoSubTemplate { start, end } => {
            decode_js_no_sub_template(&src[start..end]).map(|s| (s, start, end))
        }
        _ => None,
    }
}

fn is_valid_export_next(tok: Option<JsToken<'_>>) -> bool {
    matches!(
        tok,
        Some(
            JsToken::Punct(b'*' | b'{')
                | JsToken::Ident(
                    "default"
                        | "function"
                        | "async"
                        | "class"
                        | "const"
                        | "let"
                        | "var"
                        | "type"
                        | "interface"
                        | "declare"
                        | "enum"
                        | "namespace"
                        | "abstract"
                )
        )
    )
}

fn visit_esm_stream<B>(
    src: &str,
    mut on_export_decl: impl FnMut() -> ControlFlow<B>,
    mut on_specifier: impl FnMut(EsmSpecifierSpan) -> ControlFlow<B>,
) -> ControlFlow<B> {
    let mut cursor = JsTokenCursor::new(src);
    let mut depth = 0usize;
    let mut prev_is_dot = false;

    while let Some(tok) = cursor.next_token() {
        match tok {
            JsToken::Punct(b'{' | b'(' | b'[') => {
                depth += 1;
                prev_is_dot = false;
            }
            JsToken::Punct(b'}' | b')' | b']') => {
                depth = depth.saturating_sub(1);
                prev_is_dot = false;
            }
            JsToken::Ident("import") if !prev_is_dot => {
                let mut look = cursor.clone();
                let t1 = look.next_token();

                // Dynamic import: `import("...")`, ``import(`...`)``, or `import("...", ...)` at any depth.
                if matches!(t1, Some(JsToken::Punct(b'('))) {
                    if let Some(arg_tok) = look.next_token() {
                        if let Some((specifier, start, end)) =
                            decode_js_static_string_token(src, arg_tok)
                        {
                            let after_string = look.clone();
                            if matches!(look.next_token(), Some(JsToken::Punct(b')' | b','))) {
                                cursor = after_string;
                                depth += 1; // consumed `(`
                                prev_is_dot = false;
                                on_specifier(EsmSpecifierSpan {
                                    specifier,
                                    literal_start: start,
                                    literal_end: end,
                                    kind: EsmSpecifierKind::DynamicImport,
                                })?;
                                continue;
                            }
                        }
                    }
                } else if depth == 0 {
                    // Static import declarations only occur at top level (`depth == 0`).
                    if let Some(JsToken::String { start, end }) = t1 {
                        cursor = look;
                        prev_is_dot = false;
                        if let Some(specifier) = decode_js_string_literal(&src[start..end]) {
                            on_specifier(EsmSpecifierSpan {
                                specifier,
                                literal_start: start,
                                literal_end: end,
                                kind: EsmSpecifierKind::StaticImport,
                            })?;
                        }
                        continue;
                    }
                    if !matches!(t1, Some(JsToken::Punct(b'.'))) {
                        if let Some(spec_span) = scan_static_import_from(src, t1, &mut look) {
                            cursor = look;
                            prev_is_dot = false;
                            on_specifier(spec_span)?;
                            continue;
                        }
                    }
                }
                prev_is_dot = false;
            }
            JsToken::Ident("export") if depth == 0 && !prev_is_dot => {
                let mut look = cursor.clone();
                let t1 = look.next_token();
                if is_valid_export_next(t1) {
                    on_export_decl()?;
                }
                if let Some(spec_span) = scan_static_export_from(src, t1, &mut look) {
                    cursor = look;
                    prev_is_dot = false;
                    on_specifier(spec_span)?;
                    continue;
                }
                prev_is_dot = false;
            }
            _ => {
                prev_is_dot = matches!(tok, JsToken::Punct(b'.'));
            }
        }
    }

    ControlFlow::Continue(())
}

/// Stream every static `import ... from "..."`, side-effect `import "..."`, `export ... from "..."`,
/// and static string-literal dynamic `import("...")` specifier in `src` with O(1) extra memory.
pub(crate) fn for_each_esm_specifier(src: &str, mut visit: impl FnMut(EsmSpecifierSpan)) {
    match visit_esm_stream::<Infallible>(
        src,
        || ControlFlow::Continue(()),
        |span| {
            visit(span);
            ControlFlow::Continue(())
        },
    ) {
        ControlFlow::Continue(()) => {}
    }
}

/// Return `true` as soon as any ESM specifier in `src` satisfies `predicate`, streaming in O(1)
/// memory and short-circuiting on the first match.
#[must_use]
pub(crate) fn any_esm_specifier(
    src: &str,
    mut predicate: impl FnMut(&EsmSpecifierSpan) -> bool,
) -> bool {
    visit_esm_stream(
        src,
        || ControlFlow::Continue(()),
        |span| {
            if predicate(&span) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    )
    .is_break()
}

/// Scan `src` in a single streaming pass, returning all ESM specifiers and whether `src` contains
/// at least one top-level `export` declaration.
#[must_use]
pub(crate) fn scan_esm_module(src: &str) -> EsmScanSummary {
    let mut summary = EsmScanSummary::default();
    match visit_esm_stream::<Infallible>(
        src,
        || {
            summary.has_any_export = true;
            ControlFlow::Continue(())
        },
        |span| {
            summary.specifiers.push(span);
            ControlFlow::Continue(())
        },
    ) {
        ControlFlow::Continue(()) => {}
    }
    summary
}

/// Extract all static `import ... from "..."`, side-effect `import "..."`, `export ... from "..."`,
/// and static string-literal dynamic `import("...")` specifiers with exact byte spans.
#[must_use]
pub(crate) fn extract_esm_specifiers(src: &str) -> Vec<EsmSpecifierSpan> {
    let mut out = Vec::new();
    for_each_esm_specifier(src, |span| out.push(span));
    out
}

fn scan_static_import_from<'a>(
    src: &'a str,
    first: Option<JsToken<'a>>,
    cursor: &mut JsTokenCursor<'a>,
) -> Option<EsmSpecifierSpan> {
    let mut brace_depth = 0usize;
    let mut current = first;
    while let Some(tok) = current {
        match tok {
            JsToken::Punct(b'{') => brace_depth += 1,
            JsToken::Punct(b'}') => {
                if brace_depth == 0 {
                    return None;
                }
                brace_depth -= 1;
            }
            JsToken::Ident("from") if brace_depth == 0 => {
                if let Some(JsToken::String { start, end }) = cursor.next_token() {
                    let specifier = decode_js_string_literal(&src[start..end])?;
                    return Some(EsmSpecifierSpan {
                        specifier,
                        literal_start: start,
                        literal_end: end,
                        kind: EsmSpecifierKind::StaticImport,
                    });
                }
                return None;
            }
            JsToken::Punct(b';' | b'(' | b')' | b'[' | b']' | b'=') if brace_depth == 0 => {
                return None;
            }
            _ => {}
        }
        current = cursor.next_token();
    }
    None
}

fn scan_static_export_from<'a>(
    src: &'a str,
    mut first: Option<JsToken<'a>>,
    cursor: &mut JsTokenCursor<'a>,
) -> Option<EsmSpecifierSpan> {
    if matches!(first, Some(JsToken::Ident("type"))) {
        first = cursor.next_token();
    }
    let after_clause = match first? {
        JsToken::Punct(b'*') => {
            let next = cursor.next_token()?;
            if matches!(next, JsToken::Ident("as")) {
                match cursor.next_token()? {
                    JsToken::Ident(_) | JsToken::String { .. } => cursor.next_token()?,
                    _ => return None,
                }
            } else {
                next
            }
        }
        JsToken::Punct(b'{') => {
            let mut brace_depth = 1usize;
            while brace_depth > 0 {
                match cursor.next_token()? {
                    JsToken::Punct(b'{') => brace_depth += 1,
                    JsToken::Punct(b'}') => brace_depth -= 1,
                    _ => {}
                }
            }
            cursor.next_token()?
        }
        _ => return None,
    };
    if !matches!(after_clause, JsToken::Ident("from")) {
        return None;
    }
    let JsToken::String { start, end } = cursor.next_token()? else {
        return None;
    };
    let specifier = decode_js_string_literal(&src[start..end])?;
    Some(EsmSpecifierSpan {
        specifier,
        literal_start: start,
        literal_end: end,
        kind: EsmSpecifierKind::StaticReexport,
    })
}

/// Rewrite exact `import` / `export ... from` / dynamic `import("...")` string literal spans
/// according to `rewrites`, leaving all other strings, comments, templates, and line numbers
/// untouched.
#[must_use]
pub(crate) fn rewrite_esm_specifiers(
    src: &str,
    rewrites: &BTreeMap<String, String>,
) -> (String, bool) {
    if rewrites.is_empty() {
        return (src.to_owned(), false);
    }
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for_each_esm_specifier(src, |span| {
        if let Some(new_spec) = rewrites.get(&span.specifier) {
            let quote = src
                .as_bytes()
                .get(span.literal_start)
                .copied()
                .unwrap_or(b'"');
            let formatted = format_single_line_js_string(new_spec, quote);
            edits.push((span.literal_start, span.literal_end, formatted));
        }
    });
    if edits.is_empty() {
        return (src.to_owned(), false);
    }
    edits.sort_by_key(|(start, _, _)| *start);

    let mut out = String::with_capacity(src.len() + edits.len() * 16);
    let mut cursor = 0usize;
    for (start, end, replacement) in edits {
        if start < cursor {
            continue;
        }
        out.push_str(&src[cursor..start]);
        out.push_str(&replacement);
        cursor = end;
    }
    out.push_str(&src[cursor..]);
    (out, true)
}

/// Rewrites specific ESM specifier literal byte spans `(literal_start, literal_end, new_specifier)`
/// in `src`, allowing per-span rewrites when the same raw specifier appears both with and without
/// `with { type: "json" }`.
fn rewrite_esm_specifier_spans(src: &str, raw_edits: &[(usize, usize, String)]) -> String {
    if raw_edits.is_empty() {
        return src.to_owned();
    }
    let mut edits: Vec<(usize, usize, String)> = raw_edits
        .iter()
        .map(|(start, end, new_spec)| {
            let quote = src.as_bytes().get(*start).copied().unwrap_or(b'"');
            (*start, *end, format_single_line_js_string(new_spec, quote))
        })
        .collect();
    edits.sort_by_key(|(start, _, _)| *start);

    let mut out = String::with_capacity(src.len() + edits.len() * 16);
    let mut cursor = 0usize;
    for (start, end, replacement) in edits {
        if start < cursor {
            continue;
        }
        out.push_str(&src[cursor..start]);
        out.push_str(&replacement);
        cursor = end;
    }
    out.push_str(&src[cursor..]);
    out
}

fn format_single_line_js_string(value: &str, preferred_quote: u8) -> String {
    let quote = if preferred_quote == b'\'' { '\'' } else { '"' };
    let mut out = String::with_capacity(value.len() + 2);
    out.push(quote);
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Returns `true` when `src` contains at least one top-level ES module `export` declaration.
#[must_use]
pub(crate) fn has_any_js_export(src: &str) -> bool {
    visit_esm_stream(
        src,
        || ControlFlow::Break(()),
        |_| ControlFlow::Continue(()),
    )
    .is_break()
}

/// Static import or re-export bindings targeting a single module specifier.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct EsmImportBinding {
    pub(crate) specifier: String,
    /// Named exported bindings imported from `specifier` (excluding `"default"`).
    pub(crate) named: BTreeSet<String>,
    /// Whether the default export was imported (`import def from ...` or `import { default as x }`).
    pub(crate) has_default: bool,
    /// Whether a namespace/star import or re-export was used (`import * as ns` / `export *`).
    pub(crate) has_namespace: bool,
}

/// Static export surface of an ES module file.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct EsmExportSummary {
    /// Named exports declared or re-exported explicitly by this module (excluding `"default"`).
    pub(crate) names: BTreeSet<String>,
    /// Whether this module provides a `default` export.
    pub(crate) has_default: bool,
    /// Specifiers targeted by `export * from "<spec>"`.
    pub(crate) star_reexports: Vec<String>,
}

fn token_as_module_export_name(src: &str, tok: JsToken<'_>) -> Option<String> {
    match tok {
        JsToken::Ident(id) => Some(id.to_owned()),
        JsToken::String { start, end } => decode_js_string_literal(&src[start..end]),
        JsToken::NoSubTemplate { .. } | JsToken::Punct(_) | JsToken::OtherValue => None,
    }
}

/// Extract static `import ... from "..."` and `export ... from "..."` binding details for each
/// top-level import/re-export declaration in `src`.
#[must_use]
pub(crate) fn extract_esm_import_bindings(src: &str) -> Vec<EsmImportBinding> {
    let mut out = Vec::new();
    let mut cursor = JsTokenCursor::new(src);
    let mut depth = 0usize;
    let mut prev_is_dot = false;

    while let Some(tok) = cursor.next_token() {
        match tok {
            JsToken::Punct(b'{' | b'(' | b'[') => {
                depth += 1;
                prev_is_dot = false;
            }
            JsToken::Punct(b'}' | b')' | b']') => {
                depth = depth.saturating_sub(1);
                prev_is_dot = false;
            }
            JsToken::Ident("import") if depth == 0 && !prev_is_dot => {
                let mut look = cursor.clone();
                if let Some(binding) = parse_static_import_binding(src, &mut look) {
                    cursor = look;
                    out.push(binding);
                }
                prev_is_dot = false;
            }
            JsToken::Ident("export") if depth == 0 && !prev_is_dot => {
                let mut look = cursor.clone();
                if let Some(binding) = parse_static_reexport_binding(src, &mut look) {
                    cursor = look;
                    out.push(binding);
                }
                prev_is_dot = false;
            }
            _ => {
                prev_is_dot = matches!(tok, JsToken::Punct(b'.'));
            }
        }
    }
    out
}

fn parse_static_import_binding<'a>(
    src: &'a str,
    cursor: &mut JsTokenCursor<'a>,
) -> Option<EsmImportBinding> {
    let mut tok = cursor.next_token()?;
    if matches!(tok, JsToken::Punct(b'(' | b'.')) {
        return None;
    }
    if let JsToken::String { start, end } = tok {
        let specifier = decode_js_string_literal(&src[start..end])?;
        return Some(EsmImportBinding {
            specifier,
            ..EsmImportBinding::default()
        });
    }
    if matches!(tok, JsToken::Ident("type")) {
        // `import type ...` only exists in TS, never runtime JS; skip if followed by `{`/`*`/ident.
        let mut probe = cursor.clone();
        if !matches!(probe.next_token(), Some(JsToken::Ident("from"))) {
            return None;
        }
    }

    let mut binding = EsmImportBinding::default();

    // Optional default import binding: `import Foo ...`
    if let JsToken::Ident(_) = tok {
        binding.has_default = true;
        tok = cursor.next_token()?;
        if matches!(tok, JsToken::Punct(b',')) {
            tok = cursor.next_token()?;
        }
    }

    match tok {
        JsToken::Ident("from") => {}
        JsToken::Punct(b'*') => {
            if !matches!(cursor.next_token(), Some(JsToken::Ident("as"))) {
                return None;
            }
            if !matches!(cursor.next_token(), Some(JsToken::Ident(_))) {
                return None;
            }
            binding.has_namespace = true;
            if !matches!(cursor.next_token(), Some(JsToken::Ident("from"))) {
                return None;
            }
        }
        JsToken::Punct(b'{') => {
            parse_import_named_list(src, cursor, &mut binding)?;
            if !matches!(cursor.next_token(), Some(JsToken::Ident("from"))) {
                return None;
            }
        }
        _ => return None,
    }

    let JsToken::String { start, end } = cursor.next_token()? else {
        return None;
    };
    binding.specifier = decode_js_string_literal(&src[start..end])?;
    Some(binding)
}

fn parse_import_named_list<'a>(
    src: &'a str,
    cursor: &mut JsTokenCursor<'a>,
    binding: &mut EsmImportBinding,
) -> Option<()> {
    loop {
        let first = cursor.next_token()?;
        if matches!(first, JsToken::Punct(b'}')) {
            return Some(());
        }
        let imported_name = token_as_module_export_name(src, first)?;
        let next = cursor.next_token()?;
        let after = if matches!(next, JsToken::Ident("as")) {
            let _local = cursor.next_token()?;
            cursor.next_token()?
        } else {
            next
        };
        if imported_name == "default" {
            binding.has_default = true;
        } else {
            binding.named.insert(imported_name);
        }
        match after {
            JsToken::Punct(b',') => continue,
            JsToken::Punct(b'}') => return Some(()),
            _ => return None,
        }
    }
}

fn parse_static_reexport_binding<'a>(
    src: &'a str,
    cursor: &mut JsTokenCursor<'a>,
) -> Option<EsmImportBinding> {
    let first = cursor.next_token()?;
    let mut binding = EsmImportBinding::default();
    match first {
        JsToken::Punct(b'*') => {
            binding.has_namespace = true;
            let next = cursor.next_token()?;
            let from_tok = if matches!(next, JsToken::Ident("as")) {
                let _alias = cursor.next_token()?;
                cursor.next_token()?
            } else {
                next
            };
            if !matches!(from_tok, JsToken::Ident("from")) {
                return None;
            }
        }
        JsToken::Punct(b'{') => {
            parse_import_named_list(src, cursor, &mut binding)?;
            if !matches!(cursor.next_token(), Some(JsToken::Ident("from"))) {
                return None;
            }
        }
        _ => return None,
    }
    let JsToken::String { start, end } = cursor.next_token()? else {
        return None;
    };
    binding.specifier = decode_js_string_literal(&src[start..end])?;
    Some(binding)
}

/// Extract the static export surface (`export function/class/const/let/var/{ ... }/default/*`)
/// of an ES module file.
#[must_use]
pub(crate) fn extract_esm_exports(src: &str) -> EsmExportSummary {
    let mut summary = EsmExportSummary::default();
    let mut cursor = JsTokenCursor::new(src);
    let mut depth = 0usize;
    let mut prev_is_dot = false;

    while let Some(tok) = cursor.next_token() {
        match tok {
            JsToken::Punct(b'{' | b'(' | b'[') => {
                depth += 1;
                prev_is_dot = false;
            }
            JsToken::Punct(b'}' | b')' | b']') => {
                depth = depth.saturating_sub(1);
                prev_is_dot = false;
            }
            JsToken::Ident("export") if depth == 0 && !prev_is_dot => {
                let mut look = cursor.clone();
                if parse_top_level_export(src, &mut look, &mut summary) {
                    cursor = look;
                }
                prev_is_dot = false;
            }
            _ => {
                prev_is_dot = matches!(tok, JsToken::Punct(b'.'));
            }
        }
    }
    summary
}

fn parse_top_level_export<'a>(
    src: &'a str,
    cursor: &mut JsTokenCursor<'a>,
    summary: &mut EsmExportSummary,
) -> bool {
    let Some(first) = cursor.next_token() else {
        return false;
    };
    match first {
        JsToken::Ident("default") => {
            summary.has_default = true;
            true
        }
        JsToken::Ident("async") => {
            if matches!(cursor.next_token(), Some(JsToken::Ident("function"))) {
                parse_exported_fn_name(cursor, summary)
            } else {
                false
            }
        }
        JsToken::Ident("function") => parse_exported_fn_name(cursor, summary),
        JsToken::Ident("class") => {
            if let Some(JsToken::Ident(name)) = cursor.next_token() {
                summary.names.insert(name.to_owned());
                true
            } else {
                false
            }
        }
        JsToken::Ident("const" | "let" | "var") => {
            parse_exported_var_bindings(cursor, summary);
            true
        }
        JsToken::Punct(b'{') => {
            let mut exported_names: Vec<String> = Vec::new();
            loop {
                let Some(tok) = cursor.next_token() else {
                    return false;
                };
                if matches!(tok, JsToken::Punct(b'}')) {
                    break;
                }
                let Some(local_or_exported) = token_as_module_export_name(src, tok) else {
                    return false;
                };
                let Some(next) = cursor.next_token() else {
                    return false;
                };
                let (exported, after) = if matches!(next, JsToken::Ident("as")) {
                    let Some(alias_tok) = cursor.next_token() else {
                        return false;
                    };
                    let Some(alias) = token_as_module_export_name(src, alias_tok) else {
                        return false;
                    };
                    let Some(after) = cursor.next_token() else {
                        return false;
                    };
                    (alias, after)
                } else {
                    (local_or_exported, next)
                };
                exported_names.push(exported);
                match after {
                    JsToken::Punct(b',') => continue,
                    JsToken::Punct(b'}') => break,
                    _ => return false,
                }
            }
            for name in exported_names {
                if name == "default" {
                    summary.has_default = true;
                } else {
                    summary.names.insert(name);
                }
            }
            true
        }
        JsToken::Punct(b'*') => {
            let Some(next) = cursor.next_token() else {
                return false;
            };
            if matches!(next, JsToken::Ident("as")) {
                let Some(alias_tok) = cursor.next_token() else {
                    return false;
                };
                if let Some(alias) = token_as_module_export_name(src, alias_tok) {
                    if alias == "default" {
                        summary.has_default = true;
                    } else {
                        summary.names.insert(alias);
                    }
                    return true;
                }
                false
            } else if matches!(next, JsToken::Ident("from")) {
                if let Some(JsToken::String { start, end }) = cursor.next_token() {
                    if let Some(spec) = decode_js_string_literal(&src[start..end]) {
                        summary.star_reexports.push(spec);
                        return true;
                    }
                }
                false
            } else {
                false
            }
        }
        _ => false,
    }
}

fn parse_exported_fn_name<'a>(
    cursor: &mut JsTokenCursor<'a>,
    summary: &mut EsmExportSummary,
) -> bool {
    let Some(mut tok) = cursor.next_token() else {
        return false;
    };
    if matches!(tok, JsToken::Punct(b'*')) {
        let Some(next) = cursor.next_token() else {
            return false;
        };
        tok = next;
    }
    if let JsToken::Ident(name) = tok {
        summary.names.insert(name.to_owned());
        true
    } else {
        false
    }
}

fn parse_exported_var_bindings<'a>(cursor: &mut JsTokenCursor<'a>, summary: &mut EsmExportSummary) {
    loop {
        let Some(first) = cursor.next_token() else {
            return;
        };
        parse_binding_pattern(first, cursor, summary);
        // Advance through optional `= <init>` until top-level `,` or `;` (or the next
        // semicolon-free top-level statement).
        let mut nest = 0usize;
        let mut prev_is_dot = false;
        loop {
            let tok_pos = cursor.pos;
            let tok_regex = cursor.prev_allows_regex;
            let Some(tok) = cursor.next_token() else {
                return;
            };
            match tok {
                JsToken::Punct(b'(' | b'[' | b'{') => {
                    nest += 1;
                    prev_is_dot = false;
                }
                JsToken::Punct(b')' | b']' | b'}') => {
                    if nest == 0 {
                        cursor.pos = tok_pos;
                        cursor.prev_allows_regex = tok_regex;
                        return;
                    }
                    nest -= 1;
                    prev_is_dot = false;
                }
                JsToken::Punct(b',') if nest == 0 => {
                    break;
                }
                JsToken::Punct(b';') if nest == 0 => {
                    return;
                }
                JsToken::Ident("export" | "const" | "let" | "var") if nest == 0 && !prev_is_dot => {
                    cursor.pos = tok_pos;
                    cursor.prev_allows_regex = tok_regex;
                    return;
                }
                JsToken::Ident("import") if nest == 0 && !prev_is_dot => {
                    let mut peek = cursor.clone();
                    if !matches!(peek.next_token(), Some(JsToken::Punct(b'(' | b'.'))) {
                        cursor.pos = tok_pos;
                        cursor.prev_allows_regex = tok_regex;
                        return;
                    }
                    prev_is_dot = false;
                }
                _ => {
                    prev_is_dot = matches!(tok, JsToken::Punct(b'.'));
                }
            }
        }
        if cursor.pos >= cursor.bytes.len() {
            return;
        }
    }
}

fn parse_binding_pattern<'a>(
    first: JsToken<'a>,
    cursor: &mut JsTokenCursor<'a>,
    summary: &mut EsmExportSummary,
) {
    match first {
        JsToken::Ident(name) => {
            summary.names.insert(name.to_owned());
        }
        JsToken::Punct(b'{') => {
            parse_object_binding_pattern(cursor, summary);
        }
        JsToken::Punct(b'[') => {
            parse_array_binding_pattern(cursor, summary);
        }
        _ => {}
    }
}

fn skip_default_expr_until<'a>(cursor: &mut JsTokenCursor<'a>, stop_close: u8) -> Option<u8> {
    let mut nest = 0usize;
    while let Some(tok) = cursor.next_token() {
        match tok {
            JsToken::Punct(b'(' | b'[' | b'{') => nest += 1,
            JsToken::Punct(c) if c == stop_close && nest == 0 => return Some(c),
            JsToken::Punct(b')' | b']' | b'}') => nest = nest.saturating_sub(1),
            JsToken::Punct(b',') if nest == 0 => return Some(b','),
            _ => {}
        }
    }
    None
}

fn parse_object_binding_pattern<'a>(
    cursor: &mut JsTokenCursor<'a>,
    summary: &mut EsmExportSummary,
) {
    while let Some(tok) = cursor.next_token() {
        match tok {
            JsToken::Punct(b'}') => return,
            JsToken::Punct(b',') => continue,
            JsToken::Punct(b'.') => {
                // Rest element `...rest`
                let mut rest_tok = cursor.next_token();
                while matches!(rest_tok, Some(JsToken::Punct(b'.'))) {
                    rest_tok = cursor.next_token();
                }
                if let Some(JsToken::Ident(name)) = rest_tok {
                    summary.names.insert(name.to_owned());
                }
            }
            JsToken::Punct(b'[') => {
                // Computed key `[expr]: pattern`
                let _ = skip_default_expr_until(cursor, b']');
                if matches!(cursor.next_token(), Some(JsToken::Punct(b':'))) {
                    if let Some(pat) = cursor.next_token() {
                        parse_binding_pattern(pat, cursor, summary);
                    }
                }
            }
            JsToken::Ident(key_ident) => {
                let mut look = cursor.clone();
                match look.next_token() {
                    Some(JsToken::Punct(b':')) => {
                        *cursor = look;
                        if let Some(pat) = cursor.next_token() {
                            parse_binding_pattern(pat, cursor, summary);
                        }
                        let mut after_pat = cursor.clone();
                        if matches!(after_pat.next_token(), Some(JsToken::Punct(b'='))) {
                            *cursor = after_pat;
                            if skip_default_expr_until(cursor, b'}') == Some(b'}') {
                                return;
                            }
                        }
                    }
                    Some(JsToken::Punct(b'=')) => {
                        *cursor = look;
                        summary.names.insert(key_ident.to_owned());
                        if skip_default_expr_until(cursor, b'}') == Some(b'}') {
                            return;
                        }
                    }
                    Some(JsToken::Punct(b',')) => {
                        *cursor = look;
                        summary.names.insert(key_ident.to_owned());
                    }
                    Some(JsToken::Punct(b'}')) => {
                        *cursor = look;
                        summary.names.insert(key_ident.to_owned());
                        return;
                    }
                    _ => {
                        summary.names.insert(key_ident.to_owned());
                    }
                }
            }
            JsToken::String { .. } | JsToken::NoSubTemplate { .. } | JsToken::OtherValue => {
                if matches!(cursor.next_token(), Some(JsToken::Punct(b':'))) {
                    if let Some(pat) = cursor.next_token() {
                        parse_binding_pattern(pat, cursor, summary);
                    }
                    let mut after_pat = cursor.clone();
                    if matches!(after_pat.next_token(), Some(JsToken::Punct(b'='))) {
                        *cursor = after_pat;
                        if skip_default_expr_until(cursor, b'}') == Some(b'}') {
                            return;
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn parse_array_binding_pattern<'a>(cursor: &mut JsTokenCursor<'a>, summary: &mut EsmExportSummary) {
    while let Some(tok) = cursor.next_token() {
        match tok {
            JsToken::Punct(b']') => return,
            JsToken::Punct(b',') => continue,
            JsToken::Punct(b'.') => {
                let mut rest_tok = cursor.next_token();
                while matches!(rest_tok, Some(JsToken::Punct(b'.'))) {
                    rest_tok = cursor.next_token();
                }
                if let Some(pat) = rest_tok {
                    parse_binding_pattern(pat, cursor, summary);
                }
            }
            other => {
                parse_binding_pattern(other, cursor, summary);
                let mut look = cursor.clone();
                if matches!(look.next_token(), Some(JsToken::Punct(b'='))) {
                    *cursor = look;
                    if skip_default_expr_until(cursor, b']') == Some(b']') {
                        return;
                    }
                }
            }
        }
    }
}

// ============================================================================
// JSONC Stripper & `tsconfig.json` / `tsconfig.app.json` Path Alias Discovery
// ============================================================================

fn strip_jsonc(raw: &str) -> String {
    let text = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut no_comments = String::with_capacity(len);
    let mut i = 0usize;
    let mut in_string = false;

    while i < len {
        let c = bytes[i];
        if in_string {
            let ch = text[i..].chars().next().unwrap_or('\0');
            no_comments.push(ch);
            if c == b'\\' && i + 1 < len {
                let next_ch = text[i + 1..].chars().next().unwrap_or('\0');
                no_comments.push(next_ch);
                i += 1 + next_ch.len_utf8();
                continue;
            }
            if c == b'"' {
                in_string = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if c == b'"' {
            in_string = true;
            no_comments.push('"');
            i += 1;
            continue;
        }
        if c == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i = skip_line_comment(bytes, i);
            continue;
        }
        if c == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i = skip_block_comment(bytes, i);
            continue;
        }
        // Preserve multi-byte UTF-8 safely by slicing char boundary.
        let ch = text[i..].chars().next().unwrap_or('\0');
        no_comments.push(ch);
        i += ch.len_utf8();
    }

    // Remove trailing commas before `}` or `]` outside strings.
    let nb = no_comments.as_bytes();
    let nlen = nb.len();
    let mut cleaned = String::with_capacity(nlen);
    let mut j = 0usize;
    in_string = false;
    while j < nlen {
        let c = nb[j];
        if in_string {
            let ch = no_comments[j..].chars().next().unwrap_or('\0');
            cleaned.push(ch);
            if c == b'\\' && j + 1 < nlen {
                let next_ch = no_comments[j + 1..].chars().next().unwrap_or('\0');
                cleaned.push(next_ch);
                j += 1 + next_ch.len_utf8();
                continue;
            }
            if c == b'"' {
                in_string = false;
            }
            j += ch.len_utf8();
            continue;
        }
        if c == b'"' {
            in_string = true;
            cleaned.push('"');
            j += 1;
            continue;
        }
        if c == b',' {
            let mut k = j + 1;
            while k < nlen && nb[k].is_ascii_whitespace() {
                k += 1;
            }
            if k < nlen && matches!(nb[k], b'}' | b']') {
                j += 1;
                continue;
            }
        }
        let ch = no_comments[j..].chars().next().unwrap_or('\0');
        cleaned.push(ch);
        j += ch.len_utf8();
    }
    cleaned
}

#[derive(Clone, Debug)]
struct TsPathEntry {
    base_dir: PathBuf,
    targets: Vec<String>,
}

#[derive(Clone, Debug)]
struct TsConfigData {
    config_path: PathBuf,
    dir: PathBuf,
    base_url: Option<PathBuf>,
    paths_base: PathBuf,
    paths: BTreeMap<String, TsPathEntry>,
    files_empty: bool,
    references: Vec<String>,
}

fn is_node_modules_or_dts_target(target: &str) -> bool {
    let norm = target.replace('\\', "/");
    let lower = norm.to_ascii_lowercase();
    if lower.ends_with(".d.ts") || lower.ends_with(".d.mts") || lower.ends_with(".d.cts") {
        return true;
    }
    norm.split('/').any(|seg| seg == "node_modules")
}

fn is_path_in_node_modules_or_dts(path: &Path) -> bool {
    if path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            let lower = name.to_ascii_lowercase();
            lower.ends_with(".d.ts") || lower.ends_with(".d.mts") || lower.ends_with(".d.cts")
        })
    {
        return true;
    }
    path.components()
        .any(|c| c.as_os_str() == std::ffi::OsStr::new("node_modules"))
}

fn is_resolvable_npm_package_in_roots(
    spec: &str,
    base_dir: &Path,
    allowed_roots: &[PathBuf],
) -> bool {
    let Some(pkg_name) = crate::npm::npm_package_from_specifier(spec) else {
        return false;
    };
    let mut dirs_to_check: Vec<&Path> = Vec::with_capacity(allowed_roots.len() + 1);
    dirs_to_check.push(base_dir);
    for root in allowed_roots {
        if !dirs_to_check.contains(&root.as_path()) {
            dirs_to_check.push(root.as_path());
        }
    }
    let mut visited_ancestors: BTreeSet<PathBuf> = BTreeSet::new();
    for start in dirs_to_check {
        let mut cur = Some(start);
        while let Some(dir) = cur {
            if !visited_ancestors.insert(dir.to_path_buf()) {
                break;
            }
            let mut candidate = dir.join("node_modules");
            for seg in pkg_name.split('/') {
                candidate.push(seg);
            }
            if candidate.is_dir() || candidate.is_file() {
                return true;
            }
            cur = dir.parent();
        }
    }
    false
}

fn find_nearest_package_json_name(file_canon: &Path) -> Option<(PathBuf, String)> {
    let mut cur = file_canon.parent();
    while let Some(dir) = cur {
        let pkg_path = dir.join("package.json");
        if pkg_path.is_file() {
            if let Ok(raw) = fs::read_to_string(&pkg_path) {
                if let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(name) = doc
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        return Some((canonicalize_clean(dir), name.to_owned()));
                    }
                }
            }
            return None;
        }
        cur = dir.parent();
    }
    None
}

fn is_external_sibling_package_target(
    found_canon: &Path,
    spec: &str,
    ts_dir: &Path,
    allowed_roots: &[PathBuf],
    own_pkg_dirs: &[PathBuf],
    declared_packages: &BTreeSet<String>,
) -> bool {
    let Some(pkg_name) = crate::npm::npm_package_from_specifier(spec) else {
        return false;
    };
    let is_declared_or_installed = declared_packages.contains(&pkg_name)
        || is_resolvable_npm_package_in_roots(spec, ts_dir, allowed_roots);
    if !is_declared_or_installed {
        return false;
    }
    if !allowed_roots
        .iter()
        .any(|root| found_canon.starts_with(root))
    {
        return true;
    }
    if !own_pkg_dirs.is_empty() && !own_pkg_dirs.iter().any(|dir| found_canon.starts_with(dir)) {
        return true;
    }
    if let Some((pkg_dir, nearest_name)) = find_nearest_package_json_name(found_canon) {
        if nearest_name == pkg_name && !own_pkg_dirs.iter().any(|dir| dir == &pkg_dir) {
            return true;
        }
    }
    false
}

fn is_exact_node_builtin_specifier(spec: &str) -> bool {
    if spec.starts_with("node:") {
        return true;
    }
    if !spec.contains('/') {
        return crate::npm::npm_package_from_specifier(spec).is_none();
    }
    matches!(
        spec,
        "assert/strict"
            | "dns/promises"
            | "fs/promises"
            | "path/posix"
            | "path/win32"
            | "readline/promises"
            | "stream/consumers"
            | "stream/promises"
            | "stream/web"
            | "test/reporters"
            | "timers/promises"
            | "util/types"
    )
}

fn is_base_url_candidate_specifier(spec: &str) -> bool {
    let trimmed = spec.trim();
    !(trimmed.is_empty()
        || trimmed != spec
        || trimmed.starts_with('.')
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.starts_with('#')
        || trimmed.starts_with('~')
        || trimmed.contains(':')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || is_exact_node_builtin_specifier(trimmed))
}

impl TsConfigData {
    fn has_path_options(&self) -> bool {
        !self.paths.is_empty() || self.base_url.is_some()
    }

    fn resolve_alias(
        &self,
        spec: &str,
        allowed_roots: &[PathBuf],
        own_pkg_dirs: &[PathBuf],
        declared_packages: &BTreeSet<String>,
    ) -> Option<Result<PathBuf>> {
        struct TsPathMatch<'a> {
            tier: u8,
            static_len: usize,
            pattern: &'a str,
            wildcard: Option<&'a str>,
            base_dir: &'a Path,
            targets: &'a [String],
        }
        // Order matching patterns by TypeScript specificity: exact matches first, then
        // non-catch-all wildcards (longest static prefix+suffix first), then catch-all `*` last.
        let mut matches: Vec<TsPathMatch<'_>> = Vec::new();
        for (pattern, entry) in &self.paths {
            let effective_base = self.base_url.as_deref().unwrap_or(entry.base_dir.as_path());
            if let Some((prefix, suffix)) = pattern.split_once('*') {
                if spec.len() < prefix.len() + suffix.len()
                    || !spec.starts_with(prefix)
                    || !spec.ends_with(suffix)
                {
                    continue;
                }
                let wild = &spec[prefix.len()..spec.len() - suffix.len()];
                let tier = if pattern == "*" { 2 } else { 1 };
                let static_len = prefix.len() + suffix.len();
                matches.push(TsPathMatch {
                    tier,
                    static_len,
                    pattern: pattern.as_str(),
                    wildcard: Some(wild),
                    base_dir: effective_base,
                    targets: entry.targets.as_slice(),
                });
            } else if spec == pattern {
                matches.push(TsPathMatch {
                    tier: 0,
                    static_len: pattern.len(),
                    pattern: pattern.as_str(),
                    wildcard: None,
                    base_dir: effective_base,
                    targets: entry.targets.as_slice(),
                });
            }
        }
        matches.sort_by(|a, b| {
            a.tier
                .cmp(&b.tier)
                .then_with(|| b.static_len.cmp(&a.static_len))
                .then_with(|| a.pattern.cmp(b.pattern))
        });

        for m in matches {
            let mut saw_local_target = false;
            for target in m.targets {
                if is_node_modules_or_dts_target(target) {
                    continue;
                }
                saw_local_target = true;
                let replaced = match m.wildcard {
                    Some(wild) => target.replace('*', wild),
                    None => target.clone(),
                };
                let candidate = join_posix_relative(m.base_dir, &replaced);
                if let Some(found) = resolve_file_with_extensions(&candidate) {
                    if is_path_in_node_modules_or_dts(&found) {
                        continue;
                    }
                    let found_canon = canonicalize_clean(&found);
                    if is_external_sibling_package_target(
                        &found_canon,
                        spec,
                        &self.dir,
                        allowed_roots,
                        own_pkg_dirs,
                        declared_packages,
                    ) {
                        return None;
                    }
                    return Some(validate_within_roots(
                        &found_canon,
                        allowed_roots,
                        &format!("tsconfig alias `{spec}`"),
                    ));
                }
            }
            // Catch-all `"*"` and type-only / `node_modules` path mappings (e.g.
            // `"react": ["./node_modules/@types/react"]`) are fallback/type overrides, not
            // exclusive local bundle aliases; likewise, if `spec` is an explicitly declared npm
            // dependency/peer or resolves to a real npm package in `node_modules`, keep it as a
            // bare external package rather than rejecting it.
            if m.pattern == "*" || !saw_local_target {
                continue;
            }
            if is_resolvable_npm_package_in_roots(spec, &self.dir, allowed_roots)
                || crate::npm::npm_package_from_specifier(spec)
                    .is_some_and(|pkg| declared_packages.contains(&pkg))
            {
                return None;
            }
            return Some(Err(MiresError::Build(format!(
                "path alias `{spec}` matched `{}` in `{}` but no target file exists",
                m.pattern,
                self.config_path.display()
            ))));
        }

        // `baseUrl`-only resolution (without matching `paths` entries): resolve non-relative
        // modules that exist on disk under `baseUrl` inside `allowed_roots`.
        if let Some(base_url) = self.base_url.as_deref() {
            if is_base_url_candidate_specifier(spec) {
                let canon_base = canonicalize_clean(base_url);
                let candidate = join_posix_relative(&canon_base, spec);
                if candidate.starts_with(&canon_base) {
                    if let Some(found) = resolve_file_with_extensions(&candidate) {
                        if !is_path_in_node_modules_or_dts(&found) {
                            let found_canon = canonicalize_clean(&found);
                            if is_external_sibling_package_target(
                                &found_canon,
                                spec,
                                &self.dir,
                                allowed_roots,
                                own_pkg_dirs,
                                declared_packages,
                            ) {
                                return None;
                            }
                            if allowed_roots
                                .iter()
                                .any(|root| found_canon.starts_with(root))
                            {
                                return Some(Ok(found_canon));
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn reverse_aliases_for_file(&self, canon_file: &Path) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for (pattern, entry) in &self.paths {
            if pattern == "*" {
                continue;
            }
            let effective_base = self.base_url.as_deref().unwrap_or(entry.base_dir.as_path());
            for target in &entry.targets {
                if is_node_modules_or_dts_target(target) {
                    continue;
                }
                if let Some((pat_prefix, pat_suffix)) = pattern.split_once('*') {
                    let Some((tgt_prefix, tgt_suffix)) = target.split_once('*') else {
                        continue;
                    };
                    let base_dir = canonicalize_clean(&join_posix_relative(
                        effective_base,
                        if tgt_prefix.is_empty() {
                            "."
                        } else {
                            tgt_prefix
                        },
                    ));
                    let Some(rel) = relative_posix_between(&base_dir, canon_file) else {
                        continue;
                    };
                    if rel.starts_with("../") {
                        continue;
                    }
                    let matched = if tgt_suffix.is_empty() {
                        Some(rel.as_str())
                    } else {
                        rel.strip_suffix(tgt_suffix)
                    };
                    let Some(wild_with_ext) = matched else {
                        continue;
                    };
                    for variant in module_specifier_variants(wild_with_ext) {
                        out.insert(format!("{pat_prefix}{variant}{pat_suffix}"));
                    }
                } else {
                    let target_path =
                        canonicalize_clean(&join_posix_relative(effective_base, target));
                    if resolve_file_with_extensions(&target_path)
                        .is_some_and(|p| canonicalize_clean(&p) == canon_file)
                    {
                        out.insert(pattern.clone());
                    }
                }
            }
        }
        if let Some(base_url) = self.base_url.as_deref() {
            let canon_base = canonicalize_clean(base_url);
            if let Some(rel) = relative_posix_between(&canon_base, canon_file) {
                if !rel.starts_with("../") && !rel.split('/').any(|seg| seg == "node_modules") {
                    for variant in module_specifier_variants(&rel) {
                        if !is_exact_node_builtin_specifier(&variant) {
                            out.insert(variant);
                        }
                    }
                }
            }
        }
        out
    }
}

fn module_specifier_variants(rel_posix: &str) -> Vec<String> {
    let mut variants = vec![rel_posix.to_owned()];
    for ext in TS_JS_RESOLVE_EXTS {
        if let Some(stem) = rel_posix.strip_suffix(ext) {
            if !stem.is_empty() {
                variants.push(stem.to_owned());
                if let Some(dir) = stem.strip_suffix("/index") {
                    if !dir.is_empty() {
                        variants.push(dir.to_owned());
                    }
                }
                match *ext {
                    ".ts" | ".tsx" => {
                        variants.push(format!("{stem}.js"));
                        variants.push(format!("{stem}.mjs"));
                    }
                    ".mts" => {
                        variants.push(format!("{stem}.mjs"));
                    }
                    ".cts" => {
                        variants.push(format!("{stem}.cjs"));
                    }
                    _ => {}
                }
            }
            break;
        }
    }
    variants
}

const USE_CLIENT_SCAN_SKIP_DIRS: &[&str] = &[
    "node_modules",
    "target",
    ".git",
    ".hg",
    ".svn",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".turbo",
    ".cache",
    "dist",
    "build",
    "coverage",
];

const MAX_USE_CLIENT_SCAN_DEPTH: usize = 64;

/// Scan crate-local (and optional `js_dir`) JS/TS/TSX/JSX modules for a leading `"use client"`
/// directive, returning:
/// 1. Deterministic client module specifiers (relative and reverse-mapped `tsconfig.paths` aliases)
///    for `MIRES_RSC_CLIENT_SPECIFIERS` and `mires_link_fp` cache invalidation.
/// 2. Canonical local search directories for `MIRES_RSC_LOCAL_DIRS`.
pub(super) fn discover_local_use_client_specifiers(
    manifest_dir: &Path,
    js_dir: Option<&Path>,
    workspace_root: &Path,
    out_dir: &Path,
) -> (BTreeSet<String>, Vec<PathBuf>) {
    let discovered_js = js_dir
        .is_none()
        .then(|| crate::metadata::discover_js_project_root(manifest_dir))
        .flatten();
    let effective_js = js_dir.or(discovered_js.as_deref());
    let (allowed_roots, search_bases, tsconfig_dirs) =
        compute_allowed_roots_and_bases(manifest_dir, effective_js, workspace_root);
    let tsconfig = discover_tsconfig(&tsconfig_dirs);
    let canon_out = canonicalize_clean(out_dir);
    let canon_manifest = canonicalize_clean(manifest_dir);

    let mut scan_roots: Vec<PathBuf> = vec![canon_manifest.clone()];
    if let Some(js) = effective_js.filter(|d| d.is_dir()) {
        let canon_js = canonicalize_clean(js);
        if !scan_roots.iter().any(|r| canon_js.starts_with(r)) {
            scan_roots.push(canon_js);
        }
    }
    if workspace_root.is_dir() {
        let canon_ws = canonicalize_clean(workspace_root);
        if canon_manifest.starts_with(&canon_ws)
            && !scan_roots.iter().any(|r| canon_ws.starts_with(r))
        {
            scan_roots.push(canon_ws);
        }
    }
    if let Some(ts) = tsconfig.as_ref() {
        let canon_paths_base = canonicalize_clean(&ts.paths_base);
        if canon_paths_base.is_dir()
            && allowed_roots
                .iter()
                .any(|r| canon_paths_base.starts_with(r))
            && !scan_roots.iter().any(|r| canon_paths_base.starts_with(r))
        {
            scan_roots.push(canon_paths_base);
        }
    }

    let mut client_files: BTreeSet<PathBuf> = BTreeSet::new();
    let mut visited_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    let mut stack: Vec<(PathBuf, usize)> = Vec::new();
    for root in scan_roots {
        let canon_root = canonicalize_clean(&root);
        if canon_root != canon_out && visited_dirs.insert(canon_root) {
            stack.push((root, 0));
        }
    }

    while let Some((dir, depth)) = stack.pop() {
        if depth > MAX_USE_CLIENT_SCAN_DEPTH {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        children.sort();
        for path in children {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if path.is_dir() {
                if USE_CLIENT_SCAN_SKIP_DIRS.contains(&name) {
                    continue;
                }
                let canon_dir = canonicalize_clean(&path);
                if canon_dir == canon_out || !visited_dirs.insert(canon_dir) {
                    continue;
                }
                if depth < MAX_USE_CLIENT_SCAN_DEPTH {
                    stack.push((path, depth + 1));
                }
                continue;
            }
            if !path.is_file() {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".d.ts") || lower.ends_with(".d.mts") || lower.ends_with(".d.cts") {
                continue;
            }
            let is_js_ts = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| {
                    matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "js" | "mjs" | "cjs" | "jsx" | "ts" | "tsx" | "mts" | "cts"
                    )
                });
            if !is_js_ts {
                continue;
            }
            let Ok(file) = fs::File::open(&path) else {
                continue;
            };
            let mut buf = Vec::new();
            if file.take(8192).read_to_end(&mut buf).is_err() {
                continue;
            }
            let head = String::from_utf8_lossy(&buf);
            if has_leading_directive(&head, "use client") {
                client_files.insert(canonicalize_clean(&path));
            }
        }
    }

    let mut specifiers = BTreeSet::new();
    for canon_file in &client_files {
        for base in &search_bases {
            let Some(rel) = relative_posix_between(base, canon_file) else {
                continue;
            };
            for variant in module_specifier_variants(&rel) {
                let candidate_spec = if variant.starts_with("../") {
                    variant
                } else {
                    format!("./{variant}")
                };
                // Emit `candidate_spec` only when resolving it across `search_bases` actually
                // hits `canon_file`, avoiding basename/relative collisions with same-named
                // server-safe modules in higher-priority search directories.
                let resolves_to_self = matches!(
                    resolve_relative_entry(&candidate_spec, &search_bases, &allowed_roots),
                    RelativeResolution::Found { source_path, .. } if source_path == *canon_file
                );
                if resolves_to_self {
                    specifiers.insert(candidate_spec);
                }
            }
        }
        if let Some(ts) = tsconfig.as_ref() {
            specifiers.extend(ts.reverse_aliases_for_file(canon_file));
        }
    }

    // Inspect previously emitted `*.artifacts.json` manifests in `out_dir` so relative imports
    // pointing to sibling JS/TS helpers outside `manifest_dir` (e.g. `../shared/helper.mjs`)
    // also invalidate `mires_link_fp` when `"use client";` is added or removed.
    for spec in collect_prior_manifest_import_specifiers(out_dir) {
        if specifiers.contains(&spec) {
            continue;
        }
        if let Some(resolved) =
            resolve_non_npm_local_specifier(&spec, &search_bases, &allowed_roots, tsconfig.as_ref())
        {
            if file_has_leading_use_client_directive(&resolved) {
                specifiers.insert(spec);
            }
        }
    }

    (specifiers, search_bases)
}

fn file_has_leading_use_client_directive(path: &Path) -> bool {
    let Ok(file) = fs::File::open(path) else {
        return false;
    };
    let mut buf = Vec::new();
    if file.take(8192).read_to_end(&mut buf).is_err() {
        return false;
    }
    let head = String::from_utf8_lossy(&buf);
    has_leading_directive(&head, "use client")
}

fn collect_prior_manifest_import_specifiers(out_dir: &Path) -> BTreeSet<String> {
    let mut specs = BTreeSet::new();
    let Ok(entries) = fs::read_dir(out_dir) else {
        return specs;
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.ends_with(".artifacts.json"))
        })
        .collect();
    paths.sort();
    for manifest_path in paths {
        let Ok(bytes) = fs::read(&manifest_path) else {
            continue;
        };
        let Ok(doc) = serde_json::from_slice::<ArtifactManifest>(&bytes) else {
            continue;
        };
        for artifact in doc.artifacts.values() {
            for (spec, target) in &artifact.imports {
                if target.is_none() {
                    specs.insert(spec.clone());
                }
            }
        }
    }
    specs
}

fn resolve_non_npm_local_specifier(
    spec: &str,
    search_bases: &[PathBuf],
    allowed_roots: &[PathBuf],
    tsconfig: Option<&TsConfigData>,
) -> Option<PathBuf> {
    if spec.starts_with("./") || spec.starts_with("../") {
        if spec.contains('\\') || spec.contains('\0') {
            return None;
        }
        for base in search_bases {
            let candidate = join_posix_relative(base, spec);
            let found = if candidate.is_file() {
                Some(candidate)
            } else {
                resolve_file_with_extensions(&candidate)
            };
            if let Some(path) = found {
                let canon = canonicalize_clean(&path);
                if allowed_roots.iter().any(|root| canon.starts_with(root)) {
                    return Some(canon);
                }
            }
        }
        return None;
    }
    if let Some(ts) = tsconfig {
        if let Some(Ok(found)) = ts.resolve_alias(spec, allowed_roots, &[], &BTreeSet::new()) {
            return Some(found);
        }
    }
    None
}

fn resolve_tsconfig_ref(base_dir: &Path, raw_ref: &str) -> Option<PathBuf> {
    let trimmed = raw_ref.trim();
    if trimmed.is_empty() {
        return None;
    }
    let full = join_posix_relative(base_dir, trimmed);
    if full.is_file() {
        return Some(full);
    }
    let with_json = crate::util::append_ext(&full, ".json");
    if with_json.is_file() {
        return Some(with_json);
    }
    let nested = full.join("tsconfig.json");
    nested.is_file().then_some(nested)
}

fn extract_tsconfig_extends(doc: &serde_json::Value) -> Vec<&str> {
    match doc.get("extends") {
        Some(serde_json::Value::String(s)) => vec![s.as_str()],
        Some(serde_json::Value::Array(arr)) => {
            arr.iter().filter_map(serde_json::Value::as_str).collect()
        }
        _ => Vec::new(),
    }
}

fn load_tsconfig_data(path: &Path, active_stack: &mut BTreeSet<PathBuf>) -> Option<TsConfigData> {
    let canon = canonicalize_clean(path);
    if !active_stack.insert(canon.clone()) {
        return None;
    }
    let result = load_tsconfig_data_inner(&canon, active_stack);
    active_stack.remove(&canon);
    result
}

fn load_tsconfig_data_inner(
    canon: &Path,
    active_stack: &mut BTreeSet<PathBuf>,
) -> Option<TsConfigData> {
    let raw = fs::read_to_string(canon).ok()?;
    let doc: serde_json::Value = serde_json::from_str(&strip_jsonc(&raw)).ok()?;
    let dir = canon.parent()?.to_path_buf();

    let mut base_url: Option<PathBuf> = None;
    let mut paths_base = dir.clone();
    let mut paths: BTreeMap<String, TsPathEntry> = BTreeMap::new();

    for ext_raw in extract_tsconfig_extends(&doc) {
        if ext_raw.starts_with('.') {
            if let Some(parent_path) = resolve_tsconfig_ref(&dir, ext_raw) {
                if let Some(parent) = load_tsconfig_data(&parent_path, active_stack) {
                    if let Some(parent_bu) = parent.base_url {
                        paths_base = parent_bu.clone();
                        base_url = Some(parent_bu);
                    }
                    if !parent.paths.is_empty() {
                        if base_url.is_none() {
                            paths_base = parent.paths_base;
                        }
                        paths.extend(parent.paths);
                    }
                }
            }
        }
    }

    if let Some(opts) = doc
        .get("compilerOptions")
        .and_then(serde_json::Value::as_object)
    {
        if let Some(bu) = opts
            .get("baseUrl")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let resolved_bu = join_posix_relative(&dir, bu);
            paths_base = resolved_bu.clone();
            base_url = Some(resolved_bu);
        }
        if let Some(p_obj) = opts.get("paths").and_then(serde_json::Value::as_object) {
            for (k, v) in p_obj {
                if let Some(arr) = v.as_array() {
                    let targets: Vec<String> = arr
                        .iter()
                        .filter_map(serde_json::Value::as_str)
                        .map(str::to_owned)
                        .collect();
                    if !targets.is_empty() {
                        paths.insert(
                            k.clone(),
                            TsPathEntry {
                                base_dir: dir.clone(),
                                targets,
                            },
                        );
                    }
                }
            }
            if base_url.is_none() {
                paths_base = dir.clone();
            }
        }
    }

    let files_empty = doc
        .get("files")
        .and_then(serde_json::Value::as_array)
        .is_some_and(Vec::is_empty);

    let references: Vec<String> = doc
        .get("references")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item.get("path").and_then(serde_json::Value::as_str))
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    Some(TsConfigData {
        config_path: canon.to_path_buf(),
        dir,
        base_url,
        paths_base,
        paths,
        files_empty,
        references,
    })
}

fn discover_tsconfig(dirs: &[PathBuf]) -> Option<TsConfigData> {
    let root_path = dirs
        .iter()
        .map(|d| d.join("tsconfig.json"))
        .find(|p| p.is_file())?;

    let mut active_stack = BTreeSet::new();
    let root = load_tsconfig_data(&root_path, &mut active_stack)?;
    if root.has_path_options() && !root.files_empty {
        return Some(root);
    }

    let mut refs = Vec::new();
    let mut seen_refs = BTreeSet::from([root.config_path.clone()]);
    let mut queue = VecDeque::new();
    queue.push_back(root.clone());
    while let Some(cur) = queue.pop_front() {
        for raw_ref in &cur.references {
            if let Some(ref_path) = resolve_tsconfig_ref(&cur.dir, raw_ref) {
                let canon_ref = canonicalize_clean(&ref_path);
                if !seen_refs.insert(canon_ref) {
                    continue;
                }
                if let Some(ref_data) = load_tsconfig_data(&ref_path, &mut active_stack) {
                    refs.push(ref_data.clone());
                    queue.push_back(ref_data);
                }
            }
        }
    }

    let is_app = |c: &TsConfigData| {
        c.config_path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("tsconfig.app.json"))
    };
    refs.iter()
        .find(|c| is_app(c) && c.has_path_options())
        .or_else(|| refs.iter().find(|c| c.has_path_options()))
        .or_else(|| refs.iter().find(|c| is_app(c)))
        .or_else(|| refs.first())
        .cloned()
        .or(Some(root))
}

// ============================================================================
// Path Resolution & Boundary Checks
// ============================================================================

pub(super) fn join_posix_relative(base: &Path, rel: &str) -> PathBuf {
    let mut path = base.to_path_buf();
    for seg in rel.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                path.push("..");
            }
            normal => path.push(normal),
        }
    }
    normalize_lexical_path(&path)
}

/// Join a POSIX-delimited relative path onto `base` component-by-component without altering
/// `base`'s lexical prefix (so `strip_prefix(base)` stays valid across platforms and Windows
/// never observes mixed `/` and `\` separators).
pub(super) fn join_posix_segments(base: &Path, rel: &str) -> PathBuf {
    let mut path = base.to_path_buf();
    for seg in rel.split('/') {
        if !seg.is_empty() && seg != "." {
            path.push(seg);
        }
    }
    path
}

fn resolve_file_with_extensions(candidate: &Path) -> Option<PathBuf> {
    if candidate.is_file() {
        return Some(candidate.to_path_buf());
    }
    if let Some(ext) = candidate.extension().and_then(|e| e.to_str()) {
        // Support TS NodeNext `.js`/`.mjs` specifiers pointing to `.ts`/`.tsx`/`.mts` source files.
        let ts_fallbacks: &[&str] = match ext {
            "js" => &["ts", "tsx"],
            "jsx" => &["tsx", "ts"],
            "mjs" => &["mts", "ts", "tsx"],
            "cjs" => &["cts", "ts"],
            _ => &[],
        };
        for fallback_ext in ts_fallbacks {
            let alt = candidate.with_extension(fallback_ext);
            if alt.is_file() {
                return Some(alt);
            }
        }
    }
    for ext in TS_JS_RESOLVE_EXTS {
        let mut os = candidate.as_os_str().to_os_string();
        os.push(ext);
        let with_ext = PathBuf::from(os);
        if with_ext.is_file() {
            return Some(with_ext);
        }
    }
    if candidate.is_dir() {
        for ext in TS_JS_RESOLVE_EXTS {
            let idx = candidate.join(format!("index{ext}"));
            if idx.is_file() {
                return Some(idx);
            }
        }
    }
    None
}

fn validate_within_roots(
    target: &Path,
    allowed_roots: &[PathBuf],
    context: &str,
) -> Result<PathBuf> {
    let canon = canonicalize_clean(target);
    if allowed_roots.iter().any(|root| canon.starts_with(root)) {
        return Ok(canon);
    }
    Err(MiresError::Build(format!(
        "{context} resolves to `{}` which escapes the enclosing project/workspace boundary",
        canon.display()
    )))
}

fn is_plain_esm_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| matches!(ext, "js" | "mjs"))
}

fn is_plain_json_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
}

fn is_plain_css_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("css"))
}

fn is_plain_cjs_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("cjs"))
}

/// Returns `true` when CSS source contains an `@import` at-rule outside comments/strings.
fn css_has_at_import(src: &str) -> bool {
    let b = src.as_bytes();
    let len = b.len();
    let mut i = 0usize;
    while i < len {
        let c = b[i];
        if c == b'/' && i + 1 < len && b[i + 1] == b'*' {
            i = skip_block_comment(b, i);
            continue;
        }
        if c == b'"' || c == b'\'' {
            i = scan_quoted(b, i, c);
            continue;
        }
        if c == b'@' && i + 7 <= len && b[i..i + 7].eq_ignore_ascii_case(b"@import") {
            let next_ok = i + 7 == len
                || !b[i + 7].is_ascii_alphanumeric() && b[i + 7] != b'-' && b[i + 7] != b'_';
            if next_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Extracted static dependency surface of a CommonJS (`.cjs`) module.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct CjsScanSummary {
    /// Static string-literal `require("...")` specifiers.
    pub(crate) require_specifiers: Vec<String>,
    /// Static string-literal or no-substitution-template dynamic `import("...")` specifiers.
    pub(crate) dynamic_imports: Vec<EsmSpecifierSpan>,
    /// `true` when any `require(...)` call passes a non-static expression.
    pub(crate) has_dynamic_require: bool,
    /// `true` when any dynamic `import(...)` call passes a non-static expression.
    pub(crate) has_non_literal_dynamic_import: bool,
}

/// Scan CommonJS source for static/dynamic `require(...)` and dynamic `import(...)` specifiers
/// while ignoring comments, string literals, regexes, and property accesses (`obj.require`,
/// `obj.import`).
#[must_use]
pub(crate) fn scan_cjs_dependencies(src: &str) -> CjsScanSummary {
    let mut summary = CjsScanSummary::default();
    let mut cursor = JsTokenCursor::new(src);
    let mut prev_is_dot = false;
    while let Some(tok) = cursor.next_token() {
        if matches!(tok, JsToken::Ident("require")) && !prev_is_dot {
            let mut look = cursor.clone();
            if matches!(look.next_token(), Some(JsToken::Punct(b'('))) {
                let decoded = look
                    .next_token()
                    .and_then(|arg_tok| decode_js_static_string_token(src, arg_tok))
                    .filter(|_| matches!(look.next_token(), Some(JsToken::Punct(b')'))));
                if let Some((spec, _, _)) = decoded {
                    summary.require_specifiers.push(spec);
                } else {
                    summary.has_dynamic_require = true;
                }
            }
        } else if matches!(tok, JsToken::Ident("import")) && !prev_is_dot {
            let mut look = cursor.clone();
            if matches!(look.next_token(), Some(JsToken::Punct(b'('))) {
                let decoded = look
                    .next_token()
                    .and_then(|arg_tok| decode_js_static_string_token(src, arg_tok))
                    .filter(|_| matches!(look.next_token(), Some(JsToken::Punct(b')' | b','))));
                if let Some((specifier, literal_start, literal_end)) = decoded {
                    summary.dynamic_imports.push(EsmSpecifierSpan {
                        specifier,
                        literal_start,
                        literal_end,
                        kind: EsmSpecifierKind::DynamicImport,
                    });
                } else {
                    summary.has_non_literal_dynamic_import = true;
                }
            }
        }
        prev_is_dot = matches!(tok, JsToken::Punct(b'.'));
    }
    summary
}

const JS_RESERVED_WORDS: &[&str] = &[
    "arguments",
    "await",
    "break",
    "case",
    "catch",
    "class",
    "const",
    "continue",
    "debugger",
    "default",
    "delete",
    "do",
    "else",
    "enum",
    "eval",
    "export",
    "extends",
    "false",
    "finally",
    "for",
    "function",
    "if",
    "implements",
    "import",
    "in",
    "instanceof",
    "interface",
    "let",
    "new",
    "null",
    "package",
    "private",
    "protected",
    "public",
    "return",
    "static",
    "super",
    "switch",
    "this",
    "throw",
    "true",
    "try",
    "typeof",
    "var",
    "void",
    "while",
    "with",
    "yield",
];

fn is_js_ident_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_' || first == b'$')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
}

fn is_valid_js_binding_ident(name: &str) -> bool {
    is_js_ident_name(name) && !JS_RESERVED_WORDS.contains(&name)
}

/// Extract statically visible export names from CommonJS assignments (`exports.foo = ...`,
/// `exports["foo"] = ...`, `module.exports.foo = ...`, `module.exports["foo"] = ...`,
/// `module.exports = { ... }`, `Object.defineProperty(exports | module.exports, "foo", ...)`,
/// `Object.defineProperties(...)`, `Object.assign(exports | module.exports, ...)`, and
/// `module.exports = require("./sub.cjs")` / `Object.assign(..., require("./sub.cjs"))`) so
/// namespace imports (`import * as ns from "./helper.cjs"`) can build a pure-Rust ESM facade
/// without a bundler.
fn extract_static_cjs_export_names(
    src: &str,
    source_path: Option<&Path>,
    allowed_roots: &[PathBuf],
) -> BTreeSet<String> {
    let mut visited = BTreeSet::new();
    if let Some(path) = source_path {
        visited.insert(canonicalize_clean(path));
    }
    let mut names = BTreeSet::new();
    extract_static_cjs_export_names_inner(
        src,
        source_path,
        allowed_roots,
        &mut visited,
        0,
        &mut names,
    );
    names
}

fn push_cjs_export_name(names: &mut BTreeSet<String>, key: String) {
    if !key.is_empty() && key != "default" {
        names.insert(key);
    }
}

fn read_cjs_bracket_string_key(src: &str, cursor: &mut JsTokenCursor<'_>) -> Option<String> {
    let JsToken::String { start, end } = cursor.next_token()? else {
        return None;
    };
    if !matches!(cursor.next_token(), Some(JsToken::Punct(b']'))) {
        return None;
    }
    decode_js_string_literal(&src[start..end])
}

fn cursor_matches_exports_target(cursor: &mut JsTokenCursor<'_>) -> bool {
    match cursor.next_token() {
        Some(JsToken::Ident("exports")) => true,
        Some(JsToken::Ident("module")) => {
            matches!(cursor.next_token(), Some(JsToken::Punct(b'.')))
                && matches!(cursor.next_token(), Some(JsToken::Ident("exports")))
        }
        _ => false,
    }
}

fn read_cjs_require_specifier(src: &str, cursor: &mut JsTokenCursor<'_>) -> Option<String> {
    if !matches!(cursor.next_token(), Some(JsToken::Punct(b'('))) {
        return None;
    }
    let JsToken::String { start, end } = cursor.next_token()? else {
        return None;
    };
    if !matches!(cursor.next_token(), Some(JsToken::Punct(b')'))) {
        return None;
    }
    decode_js_string_literal(&src[start..end])
}

fn collect_cjs_reexported_require_names(
    spec: &str,
    source_path: Option<&Path>,
    allowed_roots: &[PathBuf],
    visited: &mut BTreeSet<PathBuf>,
    depth: usize,
    names: &mut BTreeSet<String>,
) {
    if depth >= 16 || !is_relative_specifier(spec) || spec.contains('\\') || spec.contains('\0') {
        return;
    }
    let Some(base_dir) = source_path.and_then(Path::parent) else {
        return;
    };
    let candidate = join_posix_relative(base_dir, spec);
    let target = if candidate.is_file() {
        candidate
    } else if let Some(resolved) = resolve_file_with_extensions(&candidate) {
        resolved
    } else {
        return;
    };
    let canon = canonicalize_clean(&target);
    if !allowed_roots.is_empty() && !allowed_roots.iter().any(|root| canon.starts_with(root)) {
        return;
    }
    if !visited.insert(canon.clone()) {
        return;
    }
    if is_plain_cjs_extension(&canon) {
        if let Ok(sub_src) = fs::read_to_string(&canon) {
            extract_static_cjs_export_names_inner(
                &sub_src,
                Some(&canon),
                allowed_roots,
                visited,
                depth + 1,
                names,
            );
        }
    }
}

/// Matches a pure transpiler-emitted forwarding getter body `{ return IDENT(.IDENT|[STR])?;? }`
/// (the safe subset matching Node's `cjs-module-lexer`), rejecting throwing or side-effecting getters.
fn is_pure_forwarding_return_body(cursor: &mut JsTokenCursor<'_>) -> bool {
    if !matches!(cursor.next_token(), Some(JsToken::Punct(b'{'))) {
        return false;
    }
    if !matches!(cursor.next_token(), Some(JsToken::Ident("return"))) {
        return false;
    }
    if !matches!(cursor.next_token(), Some(JsToken::Ident(_))) {
        return false;
    }
    let mut next = cursor.next_token();
    if matches!(next, Some(JsToken::Punct(b'.'))) {
        if !matches!(cursor.next_token(), Some(JsToken::Ident(_))) {
            return false;
        }
        next = cursor.next_token();
    } else if matches!(next, Some(JsToken::Punct(b'['))) {
        if !matches!(cursor.next_token(), Some(JsToken::String { .. })) {
            return false;
        }
        if !matches!(cursor.next_token(), Some(JsToken::Punct(b']'))) {
            return false;
        }
        next = cursor.next_token();
    }
    if matches!(next, Some(JsToken::Punct(b';'))) {
        next = cursor.next_token();
    }
    matches!(next, Some(JsToken::Punct(b'}')))
}

fn is_pure_forwarding_getter_value(cursor: &mut JsTokenCursor<'_>) -> bool {
    match cursor.next_token() {
        Some(JsToken::Ident("function")) => {
            let tok = cursor.next_token();
            let open_paren = match tok {
                Some(JsToken::Ident(_)) => cursor.next_token(),
                other => other,
            };
            matches!(open_paren, Some(JsToken::Punct(b'(')))
                && matches!(cursor.next_token(), Some(JsToken::Punct(b')')))
                && is_pure_forwarding_return_body(cursor)
        }
        Some(JsToken::Punct(b'(')) => {
            if !matches!(cursor.next_token(), Some(JsToken::Punct(b')')))
                || !matches!(cursor.next_token(), Some(JsToken::Punct(b'=')))
                || !matches!(cursor.next_token(), Some(JsToken::Punct(b'>')))
            {
                return false;
            }
            let mut body_peek = cursor.clone();
            if matches!(body_peek.next_token(), Some(JsToken::Punct(b'{'))) {
                return is_pure_forwarding_return_body(cursor);
            }
            if !matches!(cursor.next_token(), Some(JsToken::Ident(_))) {
                return false;
            }
            let mut next = cursor.next_token();
            if matches!(next, Some(JsToken::Punct(b'.'))) {
                if !matches!(cursor.next_token(), Some(JsToken::Ident(_))) {
                    return false;
                }
                next = cursor.next_token();
            } else if matches!(next, Some(JsToken::Punct(b'['))) {
                if !matches!(cursor.next_token(), Some(JsToken::String { .. })) {
                    return false;
                }
                if !matches!(cursor.next_token(), Some(JsToken::Punct(b']'))) {
                    return false;
                }
                next = cursor.next_token();
            }
            matches!(next, Some(JsToken::Punct(b',' | b'}')))
        }
        _ => false,
    }
}

/// Checks whether a property descriptor object literal (positioned just after `{`) passed to
/// `Object.defineProperty` / `Object.defineProperties` is safe to eagerly read in an ESM facade:
/// either a plain data descriptor (`value:` with no `get`/`set`) or a pure transpiler-emitted
/// forwarding getter with no `set`.
fn is_safe_cjs_property_descriptor(src: &str, cursor: &mut JsTokenCursor<'_>) -> bool {
    let mut depth = 0usize;
    let mut expect_key = true;
    let mut has_value = false;
    let mut has_get = false;
    let mut has_unsafe_get = false;
    let mut has_set = false;
    while let Some(tok) = cursor.next_token() {
        match tok {
            JsToken::Punct(b'}') if depth == 0 => break,
            JsToken::Punct(b'{' | b'(' | b'[') => {
                depth += 1;
                expect_key = false;
            }
            JsToken::Punct(b'}' | b')' | b']') => {
                depth = depth.saturating_sub(1);
            }
            JsToken::Punct(b',') if depth == 0 => {
                expect_key = true;
            }
            _ if depth == 0 && expect_key => {
                let key_name = match tok {
                    JsToken::Ident(id) => Some(id.to_owned()),
                    JsToken::String { start, end } => decode_js_string_literal(&src[start..end]),
                    _ => None,
                };
                if let Some(key) = key_name {
                    let mut peek = cursor.clone();
                    match (key.as_str(), peek.next_token()) {
                        ("value", Some(JsToken::Punct(b':'))) => has_value = true,
                        ("set", Some(JsToken::Punct(b':' | b'('))) => has_set = true,
                        ("get", Some(JsToken::Punct(b'('))) => {
                            has_get = true;
                            if !(matches!(peek.next_token(), Some(JsToken::Punct(b')')))
                                && is_pure_forwarding_return_body(&mut peek))
                            {
                                has_unsafe_get = true;
                            }
                        }
                        ("get", Some(JsToken::Punct(b':'))) => {
                            has_get = true;
                            if !is_pure_forwarding_getter_value(&mut peek) {
                                has_unsafe_get = true;
                            }
                        }
                        ("get", _) => {
                            has_get = true;
                            has_unsafe_get = true;
                        }
                        _ => {}
                    }
                }
                expect_key = false;
            }
            _ => {}
        }
    }
    (has_value && !has_get && !has_set) || (has_get && !has_unsafe_get && !has_set)
}

fn extract_static_cjs_export_names_inner(
    src: &str,
    source_path: Option<&Path>,
    allowed_roots: &[PathBuf],
    visited: &mut BTreeSet<PathBuf>,
    depth: usize,
    names: &mut BTreeSet<String>,
) {
    let mut cursor = JsTokenCursor::new(src);
    let mut prev_is_dot = false;

    while let Some(tok) = cursor.next_token() {
        // Handle TypeScript `__exportStar(require("./sub"), exports)` and `tslib_1.__exportStar(...)`.
        if matches!(tok, JsToken::Ident("__exportStar")) {
            let mut look = cursor.clone();
            if matches!(look.next_token(), Some(JsToken::Punct(b'(')))
                && matches!(look.next_token(), Some(JsToken::Ident("require")))
            {
                if let Some(spec) = read_cjs_require_specifier(src, &mut look) {
                    if matches!(look.next_token(), Some(JsToken::Punct(b',')))
                        && cursor_matches_exports_target(&mut look)
                        && matches!(look.next_token(), Some(JsToken::Punct(b')')))
                    {
                        collect_cjs_reexported_require_names(
                            &spec,
                            source_path,
                            allowed_roots,
                            visited,
                            depth,
                            names,
                        );
                    }
                }
            }
            prev_is_dot = false;
            continue;
        }
        match tok {
            JsToken::Ident("exports") if !prev_is_dot => {
                let mut look = cursor.clone();
                match look.next_token() {
                    Some(JsToken::Punct(b'.')) => {
                        if let Some(JsToken::Ident(prop)) = look.next_token() {
                            if matches!(look.next_token(), Some(JsToken::Punct(b'='))) {
                                push_cjs_export_name(names, prop.to_owned());
                            }
                        }
                    }
                    Some(JsToken::Punct(b'[')) => {
                        if let Some(key) = read_cjs_bracket_string_key(src, &mut look) {
                            if matches!(look.next_token(), Some(JsToken::Punct(b'='))) {
                                push_cjs_export_name(names, key);
                            }
                        }
                    }
                    _ => {}
                }
            }
            JsToken::Ident("module") if !prev_is_dot => {
                let mut look = cursor.clone();
                if matches!(look.next_token(), Some(JsToken::Punct(b'.')))
                    && matches!(look.next_token(), Some(JsToken::Ident("exports")))
                {
                    match look.next_token() {
                        Some(JsToken::Punct(b'.')) => {
                            if let Some(JsToken::Ident(prop)) = look.next_token() {
                                if matches!(look.next_token(), Some(JsToken::Punct(b'='))) {
                                    push_cjs_export_name(names, prop.to_owned());
                                }
                            }
                        }
                        Some(JsToken::Punct(b'[')) => {
                            if let Some(key) = read_cjs_bracket_string_key(src, &mut look) {
                                if matches!(look.next_token(), Some(JsToken::Punct(b'='))) {
                                    push_cjs_export_name(names, key);
                                }
                            }
                        }
                        Some(JsToken::Punct(b'=')) => {
                            collect_cjs_export_rhs_expr(
                                src,
                                &mut look,
                                source_path,
                                allowed_roots,
                                visited,
                                depth,
                                names,
                            );
                        }
                        _ => {}
                    }
                }
            }
            JsToken::Ident("Object") if !prev_is_dot => {
                let mut look = cursor.clone();
                if matches!(look.next_token(), Some(JsToken::Punct(b'.'))) {
                    match look.next_token() {
                        Some(JsToken::Ident("defineProperty")) => {
                            if matches!(look.next_token(), Some(JsToken::Punct(b'(')))
                                && cursor_matches_exports_target(&mut look)
                                && matches!(look.next_token(), Some(JsToken::Punct(b',')))
                            {
                                if let Some(JsToken::String { start, end }) = look.next_token() {
                                    if matches!(look.next_token(), Some(JsToken::Punct(b',')))
                                        && matches!(look.next_token(), Some(JsToken::Punct(b'{')))
                                        && is_safe_cjs_property_descriptor(src, &mut look)
                                    {
                                        if let Some(key) =
                                            decode_js_string_literal(&src[start..end])
                                        {
                                            push_cjs_export_name(names, key);
                                        }
                                    }
                                }
                            }
                        }
                        Some(JsToken::Ident("defineProperties")) => {
                            if matches!(look.next_token(), Some(JsToken::Punct(b'(')))
                                && cursor_matches_exports_target(&mut look)
                                && matches!(look.next_token(), Some(JsToken::Punct(b',')))
                                && matches!(look.next_token(), Some(JsToken::Punct(b'{')))
                            {
                                collect_cjs_object_literal_keys(
                                    src,
                                    &mut look,
                                    source_path,
                                    allowed_roots,
                                    visited,
                                    depth,
                                    names,
                                    true,
                                );
                            }
                        }
                        Some(JsToken::Ident("assign")) => {
                            if matches!(look.next_token(), Some(JsToken::Punct(b'(')))
                                && cursor_matches_exports_target(&mut look)
                                && matches!(look.next_token(), Some(JsToken::Punct(b',')))
                            {
                                collect_cjs_assign_sources(
                                    src,
                                    &mut look,
                                    source_path,
                                    allowed_roots,
                                    visited,
                                    depth,
                                    names,
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        prev_is_dot = matches!(tok, JsToken::Punct(b'.'));
    }
}

fn collect_cjs_export_rhs_expr(
    src: &str,
    cursor: &mut JsTokenCursor<'_>,
    source_path: Option<&Path>,
    allowed_roots: &[PathBuf],
    visited: &mut BTreeSet<PathBuf>,
    depth: usize,
    names: &mut BTreeSet<String>,
) {
    match cursor.next_token() {
        Some(JsToken::Punct(b'{')) => {
            collect_cjs_object_literal_keys(
                src,
                cursor,
                source_path,
                allowed_roots,
                visited,
                depth,
                names,
                false,
            );
        }
        Some(JsToken::Ident("require")) => {
            if let Some(spec) = read_cjs_require_specifier(src, cursor) {
                collect_cjs_reexported_require_names(
                    &spec,
                    source_path,
                    allowed_roots,
                    visited,
                    depth,
                    names,
                );
            }
        }
        Some(JsToken::Ident("Object")) => {
            if matches!(cursor.next_token(), Some(JsToken::Punct(b'.')))
                && matches!(cursor.next_token(), Some(JsToken::Ident("assign")))
                && matches!(cursor.next_token(), Some(JsToken::Punct(b'(')))
            {
                collect_cjs_assign_sources(
                    src,
                    cursor,
                    source_path,
                    allowed_roots,
                    visited,
                    depth,
                    names,
                );
            }
        }
        _ => {}
    }
}

fn collect_cjs_assign_sources(
    src: &str,
    cursor: &mut JsTokenCursor<'_>,
    source_path: Option<&Path>,
    allowed_roots: &[PathBuf],
    visited: &mut BTreeSet<PathBuf>,
    depth: usize,
    names: &mut BTreeSet<String>,
) {
    let mut paren_depth = 0usize;
    let mut at_arg_start = true;
    while let Some(tok) = cursor.next_token() {
        match tok {
            JsToken::Punct(b')') if paren_depth == 0 => return,
            JsToken::Punct(b'(' | b'[' | b'{') if !at_arg_start || paren_depth > 0 => {
                paren_depth += 1;
                at_arg_start = false;
            }
            JsToken::Punct(b')' | b']' | b'}') => {
                paren_depth = paren_depth.saturating_sub(1);
                at_arg_start = false;
            }
            JsToken::Punct(b',') if paren_depth == 0 => {
                at_arg_start = true;
            }
            JsToken::Punct(b'{') if paren_depth == 0 && at_arg_start => {
                collect_cjs_object_literal_keys(
                    src,
                    cursor,
                    source_path,
                    allowed_roots,
                    visited,
                    depth,
                    names,
                    false,
                );
                at_arg_start = false;
            }
            JsToken::Ident("require") if paren_depth == 0 && at_arg_start => {
                if let Some(spec) = read_cjs_require_specifier(src, cursor) {
                    collect_cjs_reexported_require_names(
                        &spec,
                        source_path,
                        allowed_roots,
                        visited,
                        depth,
                        names,
                    );
                }
                at_arg_start = false;
            }
            _ => {
                at_arg_start = false;
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "CJS object-literal key scanner threads source, cursor, re-export traversal state, and defineProperties mode"
)]
fn collect_cjs_object_literal_keys(
    src: &str,
    cursor: &mut JsTokenCursor<'_>,
    source_path: Option<&Path>,
    allowed_roots: &[PathBuf],
    visited: &mut BTreeSet<PathBuf>,
    depth: usize,
    names: &mut BTreeSet<String>,
    is_define_properties: bool,
) {
    let mut brace_depth = 0usize;
    let mut expect_key = true;
    while let Some(tok) = cursor.next_token() {
        match tok {
            JsToken::Punct(b'}') if brace_depth == 0 => return,
            JsToken::Punct(b'{' | b'(' | b'[') => {
                brace_depth += 1;
                expect_key = false;
            }
            JsToken::Punct(b'}' | b')' | b']') => {
                brace_depth = brace_depth.saturating_sub(1);
            }
            JsToken::Punct(b',') if brace_depth == 0 => {
                expect_key = true;
            }
            JsToken::Punct(b'.') if !is_define_properties && brace_depth == 0 && expect_key => {
                // Handle object spread `{ ...require("./sub.cjs") }`.
                let mut look = cursor.clone();
                if matches!(look.next_token(), Some(JsToken::Punct(b'.')))
                    && matches!(look.next_token(), Some(JsToken::Punct(b'.')))
                    && matches!(look.next_token(), Some(JsToken::Ident("require")))
                {
                    if let Some(spec) = read_cjs_require_specifier(src, &mut look) {
                        collect_cjs_reexported_require_names(
                            &spec,
                            source_path,
                            allowed_roots,
                            visited,
                            depth,
                            names,
                        );
                    }
                    *cursor = look;
                }
                expect_key = false;
            }
            _ if brace_depth == 0 && expect_key => {
                // Skip `get`/`set` accessors so ESM facades never eagerly evaluate getters;
                // allow `async` and `*` method modifiers.
                let mut candidate = tok;
                let mut is_accessor = false;
                if matches!(candidate, JsToken::Ident("async" | "get" | "set")) {
                    let mut peek = cursor.clone();
                    if let Some(next) = peek.next_token() {
                        if !matches!(next, JsToken::Punct(b':' | b',' | b'}' | b'(')) {
                            if matches!(candidate, JsToken::Ident("get" | "set")) {
                                is_accessor = true;
                            }
                            *cursor = peek;
                            candidate = next;
                        }
                    }
                }
                if matches!(candidate, JsToken::Punct(b'*')) {
                    if let Some(next) = cursor.next_token() {
                        candidate = next;
                    }
                }
                if !is_accessor {
                    let maybe_key = match candidate {
                        JsToken::Ident(id) => Some(id.to_owned()),
                        JsToken::String { start, end } => {
                            decode_js_string_literal(&src[start..end])
                        }
                        _ => None,
                    };
                    if let Some(key) = maybe_key {
                        let mut peek = cursor.clone();
                        match peek.next_token() {
                            Some(JsToken::Punct(b':')) if is_define_properties => {
                                if matches!(peek.next_token(), Some(JsToken::Punct(b'{')))
                                    && is_safe_cjs_property_descriptor(src, &mut peek)
                                {
                                    push_cjs_export_name(names, key);
                                }
                            }
                            Some(JsToken::Punct(b':' | b',' | b'}' | b'('))
                                if !is_define_properties =>
                            {
                                push_cjs_export_name(names, key);
                            }
                            _ => {}
                        }
                    }
                }
                expect_key = false;
            }
            _ => {}
        }
    }
}

/// Emit a pure-Rust ESM facade re-exporting a CommonJS module's default export and requested
/// named bindings without requiring `esbuild` or `rolldown`.
fn build_cjs_esm_facade(cjs_import_spec: &str, export_names: &BTreeSet<String>) -> String {
    let mut used_bindings: BTreeSet<String> = export_names
        .iter()
        .filter(|name| name.as_str() != "default" && is_valid_js_binding_ident(name))
        .cloned()
        .collect();
    let cjs_ident = if used_bindings.insert("__mires_cjs".to_owned()) {
        "__mires_cjs".to_owned()
    } else {
        let mut idx = 0usize;
        loop {
            let cand = format!("__mires_cjs_{idx}");
            if used_bindings.insert(cand.clone()) {
                break cand;
            }
            idx += 1;
        }
    };
    let mut out = format!(
        "import {cjs_ident} from {};\nexport default {cjs_ident};\n",
        format_single_line_js_string(cjs_import_spec, b'"')
    );
    let mut ident_names: Vec<&str> = Vec::new();
    let mut special_names: Vec<&str> = Vec::new();
    for name in export_names {
        if name == "default" {
            continue;
        }
        if is_valid_js_binding_ident(name) {
            ident_names.push(name.as_str());
        } else {
            special_names.push(name.as_str());
        }
    }
    if !ident_names.is_empty() {
        out.push_str(&format!(
            "export const {{ {} }} = {cjs_ident};\n",
            ident_names.join(", ")
        ));
    }
    let mut next_special_idx = 0usize;
    for special in special_names {
        let lit = format_single_line_js_string(special, b'"');
        let local = loop {
            let cand = format!("__mires_cjs_exp_{next_special_idx}");
            next_special_idx += 1;
            if used_bindings.insert(cand.clone()) {
                break cand;
            }
        };
        out.push_str(&format!("const {local} = {cjs_ident}[{lit}];\n"));
        if is_js_ident_name(special) {
            out.push_str(&format!("export {{ {local} as {special} }};\n"));
        } else {
            out.push_str(&format!("export {{ {local} as {lit} }};\n"));
        }
    }
    out
}

/// Parse an attribute map `{ ... }` (starting just after `{`) and return `true` when it
/// declares `type: "json"`.
fn cursor_object_has_json_type(src: &str, cursor: &mut JsTokenCursor<'_>) -> bool {
    let mut depth = 0usize;
    let mut expect_key = true;
    while let Some(tok) = cursor.next_token() {
        match tok {
            JsToken::Punct(b'}') if depth == 0 => return false,
            JsToken::Punct(b'{' | b'(' | b'[') => {
                depth += 1;
                expect_key = false;
            }
            JsToken::Punct(b'}' | b')' | b']') => {
                depth = depth.saturating_sub(1);
            }
            JsToken::Punct(b',') if depth == 0 => {
                expect_key = true;
            }
            _ if depth == 0 && expect_key => {
                let key = match tok {
                    JsToken::Ident(id) => Some(id.to_owned()),
                    JsToken::String { start, end } => decode_js_string_literal(&src[start..end]),
                    _ => None,
                };
                if key.as_deref() == Some("type")
                    && matches!(cursor.next_token(), Some(JsToken::Punct(b':')))
                {
                    if let Some(JsToken::String { start, end }) = cursor.next_token() {
                        if decode_js_string_literal(&src[start..end]).as_deref() == Some("json") {
                            return true;
                        }
                    }
                }
                expect_key = false;
            }
            _ => {}
        }
    }
    false
}

/// Returns `true` when the ES module import or dynamic `import(...)` whose specifier literal
/// ends at `literal_end` carries a JSON import attribute (`with { type: "json" }`,
/// `assert { type: "json" }`, or dynamic `import(spec, { with: { type: "json" } })`).
#[must_use]
pub(crate) fn esm_import_has_json_attribute(src: &str, literal_end: usize) -> bool {
    let Some(tail) = src.get(literal_end..) else {
        return false;
    };
    let mut cursor = JsTokenCursor::new(tail);
    match cursor.next_token() {
        // Static import: `import data from "./data.json" with { type: "json" }`
        Some(JsToken::Ident("with" | "assert")) => {
            matches!(cursor.next_token(), Some(JsToken::Punct(b'{')))
                && cursor_object_has_json_type(tail, &mut cursor)
        }
        // Dynamic import: `import("./data.json", { with: { type: "json" } })`
        Some(JsToken::Punct(b',')) => {
            if !matches!(cursor.next_token(), Some(JsToken::Punct(b'{'))) {
                return false;
            }
            let mut depth = 0usize;
            let mut expect_key = true;
            while let Some(tok) = cursor.next_token() {
                match tok {
                    JsToken::Punct(b'}') if depth == 0 => return false,
                    JsToken::Punct(b'{' | b'(' | b'[') => {
                        depth += 1;
                        expect_key = false;
                    }
                    JsToken::Punct(b'}' | b')' | b']') => {
                        depth = depth.saturating_sub(1);
                    }
                    JsToken::Punct(b',') if depth == 0 => {
                        expect_key = true;
                    }
                    _ if depth == 0 && expect_key => {
                        let key = match tok {
                            JsToken::Ident(id) => Some(id.to_owned()),
                            JsToken::String { start, end } => {
                                decode_js_string_literal(&tail[start..end])
                            }
                            _ => None,
                        };
                        if matches!(key.as_deref(), Some("with" | "assert"))
                            && matches!(cursor.next_token(), Some(JsToken::Punct(b':')))
                            && matches!(cursor.next_token(), Some(JsToken::Punct(b'{')))
                            && cursor_object_has_json_type(tail, &mut cursor)
                        {
                            return true;
                        }
                        expect_key = false;
                    }
                    _ => {}
                }
            }
            false
        }
        _ => false,
    }
}

fn validate_json_asset(path: &Path) -> Result<String> {
    let raw = fs::read_to_string(path).map_err(|err| {
        io_err(
            format!("failed to read local JSON asset `{}`", path.display()),
            err,
        )
    })?;
    let trimmed = raw.strip_prefix('\u{feff}').unwrap_or(&raw).trim();
    serde_json::from_str::<serde_json::Value>(trimmed).map_err(|err| {
        MiresError::Build(format!(
            "invalid JSON in local asset `{}`: {err}",
            path.display()
        ))
    })?;
    Ok(trimmed.to_owned())
}

/// Validate a JSON file and wrap it as a portable ES module (`export default JSON.parse(...);`)
/// that works across all Node.js versions and bundlers without requiring `with { type: "json" }`
/// attributes and preserves exact `JSON.parse` semantics (including `"__proto__"` own properties
/// and duplicate keys).
fn build_json_esm_facade(path: &Path) -> Result<Vec<u8>> {
    let trimmed = validate_json_asset(path)?;
    let literal = format_single_line_js_string(&trimmed, b'"');
    Ok(format!("export default JSON.parse({literal});\n").into_bytes())
}

fn has_uri_scheme(url: &str) -> bool {
    let mut bytes = url.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    for b in bytes {
        if b == b':' {
            return true;
        }
        if matches!(b, b'/' | b'?' | b'#') {
            return false;
        }
        if !(b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')) {
            return false;
        }
    }
    false
}

fn normalize_css_relative_asset_url(raw: &str) -> Result<Option<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('#')
        || trimmed.starts_with('/')
        || has_uri_scheme(trimmed)
    {
        return Ok(None);
    }
    let path_only = trimmed
        .split_once(['?', '#'])
        .map_or(trimmed, |(path, _)| path)
        .trim();
    if path_only.is_empty() {
        return Ok(None);
    }
    if path_only.contains('\\') || path_only.contains('\0') {
        return Err(MiresError::Build(format!(
            "invalid relative asset URL `{raw}` in local CSS stylesheet"
        )));
    }
    Ok(Some(path_only.to_owned()))
}

fn skip_css_ws_and_comments(b: &[u8], mut i: usize) -> usize {
    let len = b.len();
    while i < len {
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b[i] == b'/' && i + 1 < len && b[i + 1] == b'*' {
            i = skip_block_comment(b, i);
            continue;
        }
        break;
    }
    i
}

/// Extract relative local filesystem asset paths referenced via CSS `url(...)` outside comments
/// and string literals (ignoring `data:`, `http:`, `https:`, fragment `#...`, and root-absolute
/// `/...` URLs).
pub(crate) fn extract_css_relative_urls(src: &str) -> Result<Vec<String>> {
    let b = src.as_bytes();
    let len = b.len();
    let mut i = 0usize;
    let mut urls = Vec::new();

    while i < len {
        let c = b[i];
        if c == b'/' && i + 1 < len && b[i + 1] == b'*' {
            i = skip_block_comment(b, i);
            continue;
        }
        if c == b'"' || c == b'\'' {
            i = scan_quoted(b, i, c);
            continue;
        }
        if i + 4 <= len
            && b[i..i + 4].eq_ignore_ascii_case(b"url(")
            && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || matches!(b[i - 1], b'-' | b'_')))
        {
            let mut j = skip_css_ws_and_comments(b, i + 4);
            let mut raw = String::new();
            if j < len && matches!(b[j], b'"' | b'\'') {
                let quote = b[j];
                j += 1;
                while j < len {
                    if b[j] == b'\\' && j + 1 < len {
                        if b[j + 1] == b'\n' {
                            j += 2;
                            continue;
                        }
                        if b[j + 1] == b'\r' {
                            j += if j + 2 < len && b[j + 2] == b'\n' {
                                3
                            } else {
                                2
                            };
                            continue;
                        }
                        let ch = src[j + 1..].chars().next().unwrap_or('\0');
                        raw.push(ch);
                        j += 1 + ch.len_utf8();
                        continue;
                    }
                    if b[j] == quote {
                        j += 1;
                        break;
                    }
                    let ch = src[j..].chars().next().unwrap_or('\0');
                    raw.push(ch);
                    j += ch.len_utf8();
                }
                j = skip_css_ws_and_comments(b, j);
                if j < len && b[j] == b')' {
                    j += 1;
                }
            } else {
                while j < len {
                    if b[j] == b')' || b[j].is_ascii_whitespace() {
                        break;
                    }
                    if b[j] == b'/' && j + 1 < len && b[j + 1] == b'*' {
                        break;
                    }
                    if b[j] == b'\\' && j + 1 < len {
                        let ch = src[j + 1..].chars().next().unwrap_or('\0');
                        raw.push(ch);
                        j += 1 + ch.len_utf8();
                        continue;
                    }
                    let ch = src[j..].chars().next().unwrap_or('\0');
                    raw.push(ch);
                    j += ch.len_utf8();
                }
                j = skip_css_ws_and_comments(b, j);
                if j < len && b[j] == b')' {
                    j += 1;
                }
            }
            if let Some(rel) = normalize_css_relative_asset_url(&raw)? {
                urls.push(rel);
            }
            i = j;
            continue;
        }
        i += 1;
    }

    Ok(urls)
}

/// Returns `true` when `src` contains a dynamic `import(...)` call whose argument is not a static
/// string or no-substitution template literal (for example ``import(`./${x}.mjs`)``).
fn has_non_literal_dynamic_import(src: &str) -> bool {
    let mut cursor = JsTokenCursor::new(src);
    let mut prev_is_dot = false;
    while let Some(tok) = cursor.next_token() {
        if matches!(tok, JsToken::Ident("import")) && !prev_is_dot {
            let mut look = cursor.clone();
            if matches!(look.next_token(), Some(JsToken::Punct(b'('))) {
                let is_static = look.next_token().is_some_and(|arg_tok| {
                    decode_js_static_string_token(src, arg_tok).is_some()
                        && matches!(look.next_token(), Some(JsToken::Punct(b')' | b',')))
                });
                if !is_static {
                    return true;
                }
            }
        }
        prev_is_dot = matches!(tok, JsToken::Punct(b'.'));
    }
    false
}

fn relative_posix_between(from_dir: &Path, to_file: &Path) -> Option<String> {
    let from_comps: Vec<Component<'_>> = from_dir.components().collect();
    let to_comps: Vec<Component<'_>> = to_file.components().collect();
    if from_comps.first() != to_comps.first() {
        return None;
    }
    let mut common = 0usize;
    while common < from_comps.len()
        && common < to_comps.len()
        && from_comps[common] == to_comps[common]
    {
        common += 1;
    }
    let mut parts: Vec<String> = Vec::new();
    for comp in &from_comps[common..] {
        if matches!(comp, Component::Normal(_)) {
            parts.push("..".to_owned());
        }
    }
    for comp in &to_comps[common..] {
        if let Component::Normal(seg) = comp {
            parts.push(seg.to_string_lossy().into_owned());
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn relative_import_specifier(from_artifact_rel: &str, to_target_rel: &str) -> String {
    let from_dir = from_artifact_rel
        .rsplit_once('/')
        .map_or("", |(dir, _)| dir);
    let from_parts: Vec<&str> = from_dir.split('/').filter(|s| !s.is_empty()).collect();
    let to_parts: Vec<&str> = to_target_rel.split('/').filter(|s| !s.is_empty()).collect();
    let mut common = 0usize;
    while common < from_parts.len()
        && common < to_parts.len()
        && from_parts[common] == to_parts[common]
    {
        common += 1;
    }
    let ups = from_parts.len() - common;
    let mut rel_parts: Vec<&str> = vec![".."; ups];
    rel_parts.extend_from_slice(&to_parts[common..]);
    let joined = rel_parts.join("/");
    if ups == 0 {
        format!("./{joined}")
    } else {
        joined
    }
}

fn compute_allowed_roots_and_bases(
    manifest_dir: &Path,
    js_dir: Option<&Path>,
    workspace_root: &Path,
) -> (Vec<PathBuf>, Vec<PathBuf>, Vec<PathBuf>) {
    let canon_manifest = canonicalize_clean(manifest_dir);
    let mut allowed_roots = vec![canon_manifest.clone()];
    let mut search_bases = vec![canon_manifest.clone()];
    let src_dir = canon_manifest.join("src");
    if src_dir.is_dir() {
        search_bases.push(src_dir);
    }

    let mut tsconfig_dirs = Vec::new();
    if let Some(js) = js_dir.filter(|d| d.is_dir()) {
        let canon_js = canonicalize_clean(js);
        if !allowed_roots.contains(&canon_js) {
            allowed_roots.push(canon_js.clone());
        }
        if !search_bases.contains(&canon_js) {
            search_bases.push(canon_js.clone());
        }
        tsconfig_dirs.push(canon_js);
    }
    if !tsconfig_dirs.contains(&canon_manifest) {
        tsconfig_dirs.push(canon_manifest.clone());
    }

    if workspace_root.is_dir() {
        let canon_ws = canonicalize_clean(workspace_root);
        if canon_manifest.starts_with(&canon_ws) {
            if !allowed_roots.contains(&canon_ws) {
                allowed_roots.push(canon_ws.clone());
            }
            if !search_bases.contains(&canon_ws) {
                search_bases.push(canon_ws);
            }
        }
    }

    (allowed_roots, search_bases, tsconfig_dirs)
}

// ============================================================================
// Pure-Rust Iterative Static Local Graph Walker (ESM, CJS, CSS, JSON, Symlinks)
// ============================================================================

/// Single emitted output produced by the pure-Rust plain graph walker.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum PlainOutput {
    /// Verbatim copy of a validated canonical source file on disk.
    CopyFile(PathBuf),
    /// Generated ESM facade (JSON re-export) or specifier-rewritten copy, retaining its canonical
    /// source path for watcher/dependency tracking.
    Generated {
        content: Vec<u8>,
        source_dep: PathBuf,
    },
    /// Generated CommonJS-to-ESM named/namespace re-export facade; merges `export_names` across
    /// multiple ESM importers referencing the same `.cjs` module.
    CjsFacade {
        cjs_spec: String,
        export_names: BTreeSet<String>,
        source_dep: PathBuf,
    },
}

impl PlainOutput {
    fn source_dep(&self) -> &Path {
        match self {
            Self::CopyFile(path) => path,
            Self::Generated { source_dep, .. } | Self::CjsFacade { source_dep, .. } => source_dep,
        }
    }

    fn is_generated_overwrite_risk(&self) -> bool {
        matches!(self, Self::Generated { .. } | Self::CjsFacade { .. })
    }

    /// Merges `other` into `self` when both outputs represent the same file or mergeable CJS
    /// facades targeting the exact same `.cjs` source. Returns `false` on conflict.
    fn merge_compatible(&mut self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::CjsFacade {
                    cjs_spec: a_spec,
                    export_names: a_names,
                    source_dep: a_dep,
                },
                Self::CjsFacade {
                    cjs_spec: b_spec,
                    export_names: b_names,
                    source_dep: b_dep,
                },
            ) if a_spec == b_spec && a_dep == b_dep => {
                a_names.extend(b_names.iter().cloned());
                true
            }
            (a, b) => a == b,
        }
    }
}

/// Result of walking a candidate plain `.js`/`.mjs`/`.cjs`/`.css`/`.json` entrypoint's
/// transitive relative graph without invoking an external JS bundler.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum PlainGraphWalk {
    /// Entire transitive relative graph can be published purely in Rust (copying plain modules,
    /// CSS stylesheets + `url(...)` assets, and CJS targets, plus generating minimal ESM facades
    /// for bare `.json` imports and named/namespace `.cjs` imports).
    Plain {
        /// Map from `out_dir`-relative POSIX path -> verbatim copy or generated ESM facade/rewrite.
        files: BTreeMap<String, PlainOutput>,
        /// Standalone static `.css` leaf outputs discovered during the plain walk.
        css_files: BTreeSet<String>,
        /// Transitive bare/non-local external specifiers discovered across walked files.
        external_imports: BTreeSet<String>,
        /// Optional `out_dir`-relative path that published Rust artifacts must rewrite
        /// `entry.raw_specifier` to (used for sibling `../`, JSON facades, and CJS facades).
        entry_rewrite_out_rel: Option<String>,
        /// Directed canonical-path import edges `(importer_canon, target_canon)` recorded during
        /// the walk for computing selective `--out-dir` staging closures.
        edges: BTreeSet<(PathBuf, PathBuf)>,
        /// Observed `(out_rel, logical_matches_canon)` placements per canonical source file so
        /// symlinked duplicates targeting the same module can be deduplicated cleanly.
        canon_placements: BTreeMap<PathBuf, BTreeSet<(String, bool)>>,
    },
    /// At least one transitive edge requires transpilation or bundling (`.ts`/`.tsx`/`.jsx`,
    /// extensionless import, TS path alias, CSS `@import`, dynamic `require`/`import`, or parent
    /// traversal outside the entry's base dir).
    NeedsBundler,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PlainNodeKind {
    Esm,
    Cjs,
    Css,
    Json,
}

fn classify_plain_node_kind(path: &Path) -> Option<PlainNodeKind> {
    if is_plain_esm_extension(path) {
        Some(PlainNodeKind::Esm)
    } else if is_plain_cjs_extension(path) {
        Some(PlainNodeKind::Cjs)
    } else if is_plain_css_extension(path) {
        Some(PlainNodeKind::Css)
    } else if is_plain_json_extension(path) {
        Some(PlainNodeKind::Json)
    } else {
        None
    }
}

#[derive(Clone, Debug, Default)]
struct RequestedSpecBindings {
    named: BTreeSet<String>,
    has_namespace: bool,
    has_import_without_json_attr: bool,
}

fn facade_out_rel_for(target_out_rel: &str) -> String {
    let prefix = format!("{LOCAL_BUNDLE_SUBDIR}/");
    if target_out_rel.starts_with(&prefix) {
        format!("{target_out_rel}.mjs")
    } else {
        format!("{prefix}{target_out_rel}.mjs")
    }
}

/// Canonicalize the parent directory of `path` while preserving the final filename component
/// (so symlinked files like `src/child.mjs -> actual.mjs` keep their logical filename while still
/// aligning OS prefixes like `/var` -> `/private/var` with canonicalized roots).
fn canonicalize_parent_preserve_leaf(path: &Path) -> PathBuf {
    let norm = normalize_lexical_path(path);
    if let (Some(parent), Some(name)) = (norm.parent(), norm.file_name()) {
        if parent.is_dir() {
            return canonicalize_clean(parent).join(name);
        }
    }
    norm
}

struct PlainWalkCtx<'a> {
    canon_base: PathBuf,
    out_prefix: &'a str,
    staged_prefix: &'a str,
    staged_canon_paths: Option<&'a BTreeSet<PathBuf>>,
    canon_out_rel_override: Option<&'a BTreeMap<PathBuf, String>>,
    entry_base_dir: &'a Path,
    allowed_roots: &'a [PathBuf],
    own_pkg_dirs: &'a [PathBuf],
    declared_packages: &'a BTreeSet<String>,
    tsconfig: Option<&'a TsConfigData>,
    known_emitted: &'a BTreeSet<String>,
}

fn known_emitted_collides(known_emitted: &BTreeSet<String>, rel: &str) -> bool {
    known_emitted
        .iter()
        .any(|existing| existing.eq_ignore_ascii_case(rel))
}

impl PlainWalkCtx<'_> {
    fn is_relocated(&self, canon_path: &Path) -> bool {
        self.staged_canon_paths
            .is_some_and(|paths| paths.contains(canon_path))
            || self
                .canon_out_rel_override
                .is_some_and(|overrides| overrides.contains_key(canon_path))
    }

    fn compute_out_rel(&self, logical_path: &Path, canon_path: &Path) -> Option<String> {
        if let Some(override_rel) = self
            .canon_out_rel_override
            .and_then(|overrides| overrides.get(canon_path))
        {
            if SafeRelPath::parse(override_rel).is_err()
                || known_emitted_collides(self.known_emitted, override_rel)
            {
                return None;
            }
            return Some(override_rel.clone());
        }
        let rel = relative_posix_between(&self.canon_base, logical_path)
            .filter(|r| !r.starts_with("../") && r != "..")
            .or_else(|| {
                relative_posix_between(&self.canon_base, canon_path)
                    .filter(|r| !r.starts_with("../") && r != "..")
            })?;
        let prefix = if !self.out_prefix.is_empty() {
            self.out_prefix
        } else if self
            .staged_canon_paths
            .is_some_and(|paths| paths.contains(canon_path))
        {
            self.staged_prefix
        } else {
            ""
        };
        let out_rel = if prefix.is_empty() {
            rel
        } else {
            format!("{prefix}{rel}")
        };
        if SafeRelPath::parse(&out_rel).is_err()
            || known_emitted_collides(self.known_emitted, &out_rel)
        {
            return None;
        }
        Some(out_rel)
    }

    fn validate_facade_out_rel(&self, target_out_rel: &str) -> Option<String> {
        let facade_rel = facade_out_rel_for(target_out_rel);
        if SafeRelPath::parse(&facade_rel).is_err()
            || known_emitted_collides(self.known_emitted, &facade_rel)
        {
            return None;
        }
        Some(facade_rel)
    }

    fn classify_non_relative_spec(
        &self,
        spec: &str,
        chain_display: &str,
    ) -> Result<Option<String>> {
        if self
            .tsconfig
            .and_then(|ts| {
                ts.resolve_alias(
                    spec,
                    self.allowed_roots,
                    self.own_pkg_dirs,
                    self.declared_packages,
                )
            })
            .is_some()
        {
            return Ok(None);
        }
        if spec.starts_with("@/")
            || spec.starts_with("@@/")
            || spec == "~"
            || spec.starts_with("~/")
            || spec.starts_with("~~/")
            || spec.starts_with('#')
            || spec.starts_with('/')
            || spec.starts_with('\\')
        {
            return Ok(None);
        }
        if let Some(reason) =
            classify_non_portable_npm_import(spec, "", "", self.known_emitted, self.entry_base_dir)
        {
            return Err(MiresError::Build(format!(
                "non-portable import `{spec}` in local JS asset (import chain: {chain_display}): {}",
                reason.explanation()
            )));
        }
        Ok(Some(spec.to_owned()))
    }
}

struct PlainWorkItem {
    kind: PlainNodeKind,
    out_rel: String,
    logical_path: PathBuf,
    canon_path: PathBuf,
    chain: Vec<String>,
    chain_canon: BTreeSet<PathBuf>,
}

#[derive(Default)]
struct PlainWalkState {
    files: BTreeMap<String, PlainOutput>,
    css_files: BTreeSet<String>,
    external_imports: BTreeSet<String>,
    edges: BTreeSet<(PathBuf, PathBuf)>,
    canon_placements: BTreeMap<PathBuf, BTreeSet<(String, bool)>>,
    queued_out_rels: BTreeSet<String>,
    queue: VecDeque<PlainWorkItem>,
}

struct PlainEdgeTarget {
    kind: PlainNodeKind,
    out_rel: String,
    logical_path: PathBuf,
    canon_path: PathBuf,
}

impl PlainWalkState {
    fn insert_output(&mut self, out_rel: String, output: PlainOutput) -> bool {
        if let Some(existing) = self.files.get_mut(&out_rel) {
            return existing.merge_compatible(&output);
        }
        self.files.insert(out_rel, output);
        true
    }

    fn enqueue_node(
        &mut self,
        parent: &PlainWorkItem,
        target: PlainEdgeTarget,
        edge_spec: &str,
    ) -> bool {
        if !self.queued_out_rels.insert(target.out_rel.clone()) {
            return true;
        }
        if parent.chain_canon.contains(&target.canon_path) {
            // Directory symlink cycle pointing back to an ancestor under a distinct path.
            return false;
        }
        let mut next_chain = parent.chain.clone();
        next_chain.push(edge_spec.to_owned());
        let mut next_chain_canon = parent.chain_canon.clone();
        next_chain_canon.insert(target.canon_path.clone());
        self.queue.push_back(PlainWorkItem {
            kind: target.kind,
            out_rel: target.out_rel,
            logical_path: target.logical_path,
            canon_path: target.canon_path,
            chain: next_chain,
            chain_canon: next_chain_canon,
        });
        true
    }
}

fn is_relative_specifier(spec: &str) -> bool {
    spec == "." || spec == ".." || spec.starts_with("./") || spec.starts_with("../")
}

/// Returns `true` when `logical_dir` reaches `canon_dir` through either a file symlink across
/// directories OR a directory symlink inside `entry_base_dir` (e.g. `src/linked -> src/deep/real`),
/// while ignoring OS root symlink prefixes such as macOS `/var` -> `/private/var`.
fn has_cross_dir_symlink(
    logical_dir: &Path,
    canon_dir: &Path,
    entry_base_dir: &Path,
    canon_base: &Path,
) -> bool {
    if canonicalize_clean(logical_dir) != canon_dir {
        return true;
    }
    let norm_base = normalize_lexical_path(entry_base_dir);
    let norm_logical = normalize_lexical_path(logical_dir);
    let rel_logical = norm_logical
        .strip_prefix(canon_base)
        .or_else(|_| norm_logical.strip_prefix(&norm_base))
        .ok();
    let rel_canon = canon_dir.strip_prefix(canon_base).ok();
    if rel_logical.is_none() && rel_canon.is_none() {
        let fallback_logical = relative_posix_between(&norm_base, &norm_logical)
            .or_else(|| relative_posix_between(canon_base, &norm_logical));
        let fallback_canon = relative_posix_between(canon_base, canon_dir);
        return fallback_logical != fallback_canon;
    }
    rel_logical != rel_canon
}

fn walk_plain_esm_node(
    ctx: &PlainWalkCtx<'_>,
    state: &mut PlainWalkState,
    item: &PlainWorkItem,
) -> Result<bool> {
    let content = fs::read_to_string(&item.canon_path).map_err(|err| {
        io_err(
            format!(
                "failed to read local JS asset `{}`",
                item.canon_path.display()
            ),
            err,
        )
    })?;
    if has_non_literal_dynamic_import(&content) {
        return Ok(false);
    }

    let logical_dir = item.logical_path.parent().unwrap_or(ctx.entry_base_dir);
    let canon_dir = item.canon_path.parent().unwrap_or(ctx.entry_base_dir);
    let cross_dir_symlink =
        has_cross_dir_symlink(logical_dir, canon_dir, ctx.entry_base_dir, &ctx.canon_base);
    let resolve_dir = if cross_dir_symlink {
        canon_dir
    } else {
        logical_dir
    };

    let mut bindings_by_spec: BTreeMap<String, (BTreeSet<String>, bool)> = BTreeMap::new();
    for binding in extract_esm_import_bindings(&content) {
        let slot = bindings_by_spec.entry(binding.specifier).or_default();
        slot.0.extend(binding.named);
        slot.1 |= binding.has_namespace;
    }

    let mut per_span_rewrites: Vec<(usize, usize, String)> = Vec::new();
    let specs = extract_esm_specifiers(&content);

    for span in specs {
        let spec = span.specifier.as_str();
        let chain_display = || {
            let mut parts = item.chain.clone();
            parts.push(spec.to_owned());
            parts.join(" -> ")
        };

        if is_relative_specifier(spec) {
            if spec.contains('\\') || spec.contains('\0') {
                return Err(MiresError::Build(format!(
                    "invalid relative import `{spec}` in local JS asset (import chain: {})",
                    chain_display()
                )));
            }
            let exact = join_posix_relative(resolve_dir, spec);
            if exact.is_file() {
                let target_canon = validate_within_roots(
                    &exact,
                    ctx.allowed_roots,
                    &format!("local import `{spec}` (chain: {})", chain_display()),
                )?;
                let Some(target_kind) = classify_plain_node_kind(&target_canon) else {
                    return Ok(false);
                };
                let Some(target_out_rel) = ctx.compute_out_rel(&exact, &target_canon) else {
                    return Ok(false);
                };
                state
                    .edges
                    .insert((item.canon_path.clone(), target_canon.clone()));
                let logical_eq_canon = canonicalize_parent_preserve_leaf(&exact) == target_canon;
                state
                    .canon_placements
                    .entry(target_canon.clone())
                    .or_default()
                    .insert((target_out_rel.clone(), logical_eq_canon));
                let endpoint_relocated =
                    ctx.is_relocated(&item.canon_path) || ctx.is_relocated(&target_canon);

                match target_kind {
                    PlainNodeKind::Json => {
                        if esm_import_has_json_attribute(&content, span.literal_end) {
                            if !state.insert_output(
                                target_out_rel.clone(),
                                PlainOutput::CopyFile(target_canon),
                            ) {
                                return Ok(false);
                            }
                            if cross_dir_symlink || endpoint_relocated {
                                let new_spec =
                                    relative_import_specifier(&item.out_rel, &target_out_rel);
                                if new_spec != spec {
                                    per_span_rewrites.push((
                                        span.literal_start,
                                        span.literal_end,
                                        new_spec,
                                    ));
                                }
                            }
                        } else {
                            let facade_content = build_json_esm_facade(&target_canon)?;
                            let Some(facade_out_rel) = ctx.validate_facade_out_rel(&target_out_rel)
                            else {
                                return Ok(false);
                            };
                            if !state.insert_output(
                                facade_out_rel.clone(),
                                PlainOutput::Generated {
                                    content: facade_content,
                                    source_dep: target_canon,
                                },
                            ) {
                                return Ok(false);
                            }
                            per_span_rewrites.push((
                                span.literal_start,
                                span.literal_end,
                                relative_import_specifier(&item.out_rel, &facade_out_rel),
                            ));
                        }
                    }
                    PlainNodeKind::Cjs => {
                        if !state.enqueue_node(
                            item,
                            PlainEdgeTarget {
                                kind: PlainNodeKind::Cjs,
                                out_rel: target_out_rel.clone(),
                                logical_path: exact,
                                canon_path: target_canon.clone(),
                            },
                            spec,
                        ) {
                            return Ok(false);
                        }
                        if let Some((named, has_ns)) = bindings_by_spec.get(spec) {
                            if !named.is_empty() || *has_ns {
                                let Some(facade_out_rel) =
                                    ctx.validate_facade_out_rel(&target_out_rel)
                                else {
                                    return Ok(false);
                                };
                                let mut export_names = named.clone();
                                if *has_ns {
                                    let cjs_src =
                                        fs::read_to_string(&target_canon).map_err(|err| {
                                            io_err(
                                                format!(
                                                    "failed to read local CommonJS asset `{}`",
                                                    target_canon.display()
                                                ),
                                                err,
                                            )
                                        })?;
                                    export_names.extend(extract_static_cjs_export_names(
                                        &cjs_src,
                                        Some(&target_canon),
                                        ctx.allowed_roots,
                                    ));
                                }
                                let cjs_spec =
                                    relative_import_specifier(&facade_out_rel, &target_out_rel);
                                if !state.insert_output(
                                    facade_out_rel.clone(),
                                    PlainOutput::CjsFacade {
                                        cjs_spec,
                                        export_names,
                                        source_dep: target_canon,
                                    },
                                ) {
                                    return Ok(false);
                                }
                                per_span_rewrites.push((
                                    span.literal_start,
                                    span.literal_end,
                                    relative_import_specifier(&item.out_rel, &facade_out_rel),
                                ));
                                continue;
                            }
                        }
                        if cross_dir_symlink || endpoint_relocated {
                            let new_spec =
                                relative_import_specifier(&item.out_rel, &target_out_rel);
                            if new_spec != spec {
                                per_span_rewrites.push((
                                    span.literal_start,
                                    span.literal_end,
                                    new_spec,
                                ));
                            }
                        }
                    }
                    PlainNodeKind::Esm | PlainNodeKind::Css => {
                        if !state.enqueue_node(
                            item,
                            PlainEdgeTarget {
                                kind: target_kind,
                                out_rel: target_out_rel.clone(),
                                logical_path: exact,
                                canon_path: target_canon,
                            },
                            spec,
                        ) {
                            return Ok(false);
                        }
                        if cross_dir_symlink || endpoint_relocated {
                            let new_spec =
                                relative_import_specifier(&item.out_rel, &target_out_rel);
                            if new_spec != spec {
                                per_span_rewrites.push((
                                    span.literal_start,
                                    span.literal_end,
                                    new_spec,
                                ));
                            }
                        }
                    }
                }
            } else if let Some(resolved_alt) = resolve_file_with_extensions(&exact) {
                validate_within_roots(
                    &resolved_alt,
                    ctx.allowed_roots,
                    &format!("local import `{spec}` (chain: {})", chain_display()),
                )?;
                return Ok(false);
            } else {
                let norm_exact = normalize_lexical_path(&exact);
                if !ctx
                    .allowed_roots
                    .iter()
                    .any(|root| norm_exact.starts_with(root))
                {
                    return Err(MiresError::Build(format!(
                        "relative import `{spec}` escapes enclosing project/workspace boundary (import chain: {})",
                        chain_display()
                    )));
                }
                return Err(MiresError::Build(format!(
                    "missing local module `{spec}` imported from `{}` (import chain: {})",
                    item.canon_path.display(),
                    chain_display()
                )));
            }
            continue;
        }

        let Some(ext_spec) = ctx.classify_non_relative_spec(spec, &chain_display())? else {
            return Ok(false);
        };
        state.external_imports.insert(ext_spec);
    }

    let output = if per_span_rewrites.is_empty() {
        PlainOutput::CopyFile(item.canon_path.clone())
    } else {
        let rewritten = rewrite_esm_specifier_spans(&content, &per_span_rewrites);
        PlainOutput::Generated {
            content: rewritten.into_bytes(),
            source_dep: item.canon_path.clone(),
        }
    };
    Ok(state.insert_output(item.out_rel.clone(), output))
}

fn walk_plain_cjs_node(
    ctx: &PlainWalkCtx<'_>,
    state: &mut PlainWalkState,
    item: &PlainWorkItem,
) -> Result<bool> {
    let content = fs::read_to_string(&item.canon_path).map_err(|err| {
        io_err(
            format!(
                "failed to read local CommonJS asset `{}`",
                item.canon_path.display()
            ),
            err,
        )
    })?;
    let cjs_scan = scan_cjs_dependencies(&content);
    if cjs_scan.has_dynamic_require || cjs_scan.has_non_literal_dynamic_import {
        return Ok(false);
    }

    let logical_dir = item.logical_path.parent().unwrap_or(ctx.entry_base_dir);
    let canon_dir = item.canon_path.parent().unwrap_or(ctx.entry_base_dir);
    let cross_dir_symlink =
        has_cross_dir_symlink(logical_dir, canon_dir, ctx.entry_base_dir, &ctx.canon_base);

    for span in &cjs_scan.dynamic_imports {
        let spec = span.specifier.as_str();
        let chain_display = || {
            let mut parts = item.chain.clone();
            parts.push(spec.to_owned());
            parts.join(" -> ")
        };
        if is_relative_specifier(spec) {
            if cross_dir_symlink {
                return Ok(false);
            }
            if spec.contains('\\') || spec.contains('\0') {
                return Err(MiresError::Build(format!(
                    "invalid relative dynamic import `{spec}` in local CommonJS asset (import chain: {})",
                    chain_display()
                )));
            }
            let exact = join_posix_relative(logical_dir, spec);
            if exact.is_file() {
                let target_canon = validate_within_roots(
                    &exact,
                    ctx.allowed_roots,
                    &format!("local import `{spec}` (chain: {})", chain_display()),
                )?;
                let Some(target_kind) = classify_plain_node_kind(&target_canon) else {
                    return Ok(false);
                };
                if target_kind == PlainNodeKind::Json
                    && !esm_import_has_json_attribute(&content, span.literal_end)
                {
                    return Ok(false);
                }
                let Some(target_out_rel) = ctx.compute_out_rel(&exact, &target_canon) else {
                    return Ok(false);
                };
                if (ctx.is_relocated(&item.canon_path) || ctx.is_relocated(&target_canon))
                    && relative_import_specifier(&item.out_rel, &target_out_rel) != spec
                {
                    return Ok(false);
                }
                state
                    .edges
                    .insert((item.canon_path.clone(), target_canon.clone()));
                let logical_eq_canon = canonicalize_parent_preserve_leaf(&exact) == target_canon;
                state
                    .canon_placements
                    .entry(target_canon.clone())
                    .or_default()
                    .insert((target_out_rel.clone(), logical_eq_canon));
                if target_kind == PlainNodeKind::Json {
                    if !state.insert_output(target_out_rel, PlainOutput::CopyFile(target_canon)) {
                        return Ok(false);
                    }
                } else if !state.enqueue_node(
                    item,
                    PlainEdgeTarget {
                        kind: target_kind,
                        out_rel: target_out_rel,
                        logical_path: exact,
                        canon_path: target_canon,
                    },
                    spec,
                ) {
                    return Ok(false);
                }
            } else if let Some(resolved_alt) = resolve_file_with_extensions(&exact) {
                validate_within_roots(
                    &resolved_alt,
                    ctx.allowed_roots,
                    &format!("local import `{spec}` (chain: {})", chain_display()),
                )?;
                return Ok(false);
            } else {
                let norm_exact = normalize_lexical_path(&exact);
                if !ctx
                    .allowed_roots
                    .iter()
                    .any(|root| norm_exact.starts_with(root))
                {
                    return Err(MiresError::Build(format!(
                        "relative import `{spec}` escapes enclosing project/workspace boundary (import chain: {})",
                        chain_display()
                    )));
                }
                return Err(MiresError::Build(format!(
                    "missing local module `{spec}` imported from `{}` (import chain: {})",
                    item.canon_path.display(),
                    chain_display()
                )));
            }
            continue;
        }
        let Some(ext_spec) = ctx.classify_non_relative_spec(spec, &chain_display())? else {
            return Ok(false);
        };
        state.external_imports.insert(ext_spec);
    }

    for spec in &cjs_scan.require_specifiers {
        let chain_display = || {
            let mut parts = item.chain.clone();
            parts.push(spec.clone());
            parts.join(" -> ")
        };
        if is_relative_specifier(spec) {
            if cross_dir_symlink {
                return Ok(false);
            }
            if spec.contains('\\') || spec.contains('\0') {
                return Err(MiresError::Build(format!(
                    "invalid relative require `{spec}` in local CommonJS asset (import chain: {})",
                    chain_display()
                )));
            }
            let exact = join_posix_relative(logical_dir, spec);
            if exact.is_file() {
                let target_canon = validate_within_roots(
                    &exact,
                    ctx.allowed_roots,
                    &format!("local require `{spec}` (chain: {})", chain_display()),
                )?;
                let Some(target_out_rel) = ctx.compute_out_rel(&exact, &target_canon) else {
                    return Ok(false);
                };
                if (ctx.is_relocated(&item.canon_path) || ctx.is_relocated(&target_canon))
                    && relative_import_specifier(&item.out_rel, &target_out_rel) != *spec
                {
                    return Ok(false);
                }
                state
                    .edges
                    .insert((item.canon_path.clone(), target_canon.clone()));
                let logical_eq_canon = canonicalize_parent_preserve_leaf(&exact) == target_canon;
                state
                    .canon_placements
                    .entry(target_canon.clone())
                    .or_default()
                    .insert((target_out_rel.clone(), logical_eq_canon));
                if is_plain_cjs_extension(&target_canon) {
                    if !state.enqueue_node(
                        item,
                        PlainEdgeTarget {
                            kind: PlainNodeKind::Cjs,
                            out_rel: target_out_rel,
                            logical_path: exact,
                            canon_path: target_canon,
                        },
                        spec,
                    ) {
                        return Ok(false);
                    }
                } else if is_plain_json_extension(&target_canon) {
                    if !state.insert_output(target_out_rel, PlainOutput::CopyFile(target_canon)) {
                        return Ok(false);
                    }
                } else {
                    // Under `"type": "module"`, requiring `.js` or `.ts`/`.cts` needs the bundler.
                    return Ok(false);
                }
            } else if let Some(resolved_alt) = resolve_file_with_extensions(&exact) {
                validate_within_roots(
                    &resolved_alt,
                    ctx.allowed_roots,
                    &format!("local require `{spec}` (chain: {})", chain_display()),
                )?;
                return Ok(false);
            } else {
                let norm_exact = normalize_lexical_path(&exact);
                if !ctx
                    .allowed_roots
                    .iter()
                    .any(|root| norm_exact.starts_with(root))
                {
                    return Err(MiresError::Build(format!(
                        "relative require `{spec}` escapes enclosing project/workspace boundary (import chain: {})",
                        chain_display()
                    )));
                }
                return Err(MiresError::Build(format!(
                    "missing local module `{spec}` required from `{}` (import chain: {})",
                    item.canon_path.display(),
                    chain_display()
                )));
            }
            continue;
        }
        let Some(ext_spec) = ctx.classify_non_relative_spec(spec, &chain_display())? else {
            return Ok(false);
        };
        state.external_imports.insert(ext_spec);
    }

    Ok(state.insert_output(
        item.out_rel.clone(),
        PlainOutput::CopyFile(item.canon_path.clone()),
    ))
}

fn walk_plain_css_node(
    ctx: &PlainWalkCtx<'_>,
    state: &mut PlainWalkState,
    item: &PlainWorkItem,
) -> Result<bool> {
    let css = fs::read_to_string(&item.canon_path).map_err(|err| {
        io_err(
            format!(
                "failed to read local CSS asset `{}`",
                item.canon_path.display()
            ),
            err,
        )
    })?;
    if css_has_at_import(&css) {
        return Ok(false);
    }
    let rel_urls = extract_css_relative_urls(&css)?;
    let logical_dir = item.logical_path.parent().unwrap_or(ctx.entry_base_dir);
    let canon_dir = item.canon_path.parent().unwrap_or(ctx.entry_base_dir);
    if !rel_urls.is_empty()
        && has_cross_dir_symlink(logical_dir, canon_dir, ctx.entry_base_dir, &ctx.canon_base)
    {
        return Ok(false);
    }

    for rel_url in rel_urls {
        let chain_display = || {
            let mut parts = item.chain.clone();
            parts.push(rel_url.clone());
            parts.join(" -> ")
        };
        let asset_logical = join_posix_relative(logical_dir, &rel_url);
        if !asset_logical.is_file() {
            let norm_exact = normalize_lexical_path(&asset_logical);
            if !ctx
                .allowed_roots
                .iter()
                .any(|root| norm_exact.starts_with(root))
            {
                return Err(MiresError::Build(format!(
                    "CSS asset URL `{rel_url}` escapes enclosing project/workspace boundary (import chain: {})",
                    chain_display()
                )));
            }
            return Err(MiresError::Build(format!(
                "missing local CSS asset `{rel_url}` referenced from `{}` (import chain: {})",
                item.canon_path.display(),
                chain_display()
            )));
        }
        let asset_canon = validate_within_roots(
            &asset_logical,
            ctx.allowed_roots,
            &format!("local CSS asset `{rel_url}` (chain: {})", chain_display()),
        )?;
        let Some(asset_out_rel) = ctx.compute_out_rel(&asset_logical, &asset_canon) else {
            return Ok(false);
        };
        if (ctx.is_relocated(&item.canon_path) || ctx.is_relocated(&asset_canon))
            && relative_import_specifier(&item.out_rel, &asset_out_rel) != rel_url
        {
            return Ok(false);
        }
        state
            .edges
            .insert((item.canon_path.clone(), asset_canon.clone()));
        let logical_eq_canon = canonicalize_parent_preserve_leaf(&asset_logical) == asset_canon;
        state
            .canon_placements
            .entry(asset_canon.clone())
            .or_default()
            .insert((asset_out_rel.clone(), logical_eq_canon));
        if !state.insert_output(asset_out_rel, PlainOutput::CopyFile(asset_canon)) {
            return Ok(false);
        }
    }

    state.css_files.insert(item.out_rel.clone());
    Ok(state.insert_output(
        item.out_rel.clone(),
        PlainOutput::CopyFile(item.canon_path.clone()),
    ))
}

/// Walk a plain `.js`/`.mjs`/`.cjs`/`.css`/`.json` entrypoint using an iterative worklist,
/// validating every transitive relative edge stays within `allowed_roots` and exists on disk,
/// preserving symlinked logical filenames, walking CSS `url(...)` assets and CJS `import`/`require`
/// graphs, and emitting pure-Rust ESM facades for bare `.json` and named/namespace `.cjs` imports.
fn walk_plain_graph(
    ctx: &PlainWalkCtx<'_>,
    entry_src: &Path,
    entry_logical: &Path,
    entry_raw_specifier: &str,
    entry_label: &str,
    requested: Option<&RequestedSpecBindings>,
) -> Result<PlainGraphWalk> {
    let canon_entry = validate_within_roots(entry_src, ctx.allowed_roots, entry_label)?;
    let Some(entry_kind) = classify_plain_node_kind(&canon_entry) else {
        return Ok(PlainGraphWalk::NeedsBundler);
    };
    let logical_entry = canonicalize_parent_preserve_leaf(entry_logical);
    let Some(entry_out_rel) = ctx.compute_out_rel(&logical_entry, &canon_entry) else {
        return Ok(PlainGraphWalk::NeedsBundler);
    };

    let entry_logical_eq_canon = logical_entry == canon_entry;
    if entry_kind == PlainNodeKind::Json {
        let needs_facade = requested.is_none_or(|r| r.has_import_without_json_attr);
        let mut files = BTreeMap::new();
        let mut canon_placements = BTreeMap::new();
        if needs_facade {
            let facade_content = build_json_esm_facade(&canon_entry)?;
            let Some(facade_out_rel) = ctx.validate_facade_out_rel(&entry_out_rel) else {
                return Ok(PlainGraphWalk::NeedsBundler);
            };
            files.insert(
                facade_out_rel.clone(),
                PlainOutput::Generated {
                    content: facade_content,
                    source_dep: canon_entry,
                },
            );
            return Ok(PlainGraphWalk::Plain {
                files,
                css_files: BTreeSet::new(),
                external_imports: BTreeSet::new(),
                entry_rewrite_out_rel: Some(facade_out_rel),
                edges: BTreeSet::new(),
                canon_placements,
            });
        }
        // Validate JSON syntax even when imported with `with { type: "json" }`.
        validate_json_asset(&canon_entry)?;
        canon_placements
            .entry(canon_entry.clone())
            .or_default()
            .insert((entry_out_rel.clone(), entry_logical_eq_canon));
        files.insert(entry_out_rel.clone(), PlainOutput::CopyFile(canon_entry));
        return Ok(PlainGraphWalk::Plain {
            files,
            css_files: BTreeSet::new(),
            external_imports: BTreeSet::new(),
            entry_rewrite_out_rel: (!ctx.out_prefix.is_empty()
                || format!("./{entry_out_rel}") != entry_raw_specifier)
                .then_some(entry_out_rel),
            edges: BTreeSet::new(),
            canon_placements,
        });
    }

    let mut state = PlainWalkState::default();
    state
        .canon_placements
        .entry(canon_entry.clone())
        .or_default()
        .insert((entry_out_rel.clone(), entry_logical_eq_canon));
    state.queued_out_rels.insert(entry_out_rel.clone());
    state.queue.push_back(PlainWorkItem {
        kind: entry_kind,
        out_rel: entry_out_rel.clone(),
        logical_path: logical_entry,
        canon_path: canon_entry.clone(),
        chain: vec![entry_label.to_owned()],
        chain_canon: BTreeSet::from([canon_entry.clone()]),
    });

    while let Some(item) = state.queue.pop_front() {
        let ok = match item.kind {
            PlainNodeKind::Esm => walk_plain_esm_node(ctx, &mut state, &item)?,
            PlainNodeKind::Cjs => walk_plain_cjs_node(ctx, &mut state, &item)?,
            PlainNodeKind::Css => walk_plain_css_node(ctx, &mut state, &item)?,
            PlainNodeKind::Json => {
                state.insert_output(item.out_rel, PlainOutput::CopyFile(item.canon_path))
            }
        };
        if !ok {
            return Ok(PlainGraphWalk::NeedsBundler);
        }
    }

    let mut entry_rewrite_out_rel = (!ctx.out_prefix.is_empty()
        || format!("./{entry_out_rel}") != entry_raw_specifier)
        .then_some(entry_out_rel.clone());

    if entry_kind == PlainNodeKind::Cjs {
        if let Some(req) = requested {
            if !req.named.is_empty() || req.has_namespace {
                let Some(facade_out_rel) = ctx.validate_facade_out_rel(&entry_out_rel) else {
                    return Ok(PlainGraphWalk::NeedsBundler);
                };
                let mut export_names = req.named.clone();
                if req.has_namespace {
                    let cjs_src = fs::read_to_string(&canon_entry).map_err(|err| {
                        io_err(
                            format!(
                                "failed to read local CommonJS asset `{}`",
                                canon_entry.display()
                            ),
                            err,
                        )
                    })?;
                    export_names.extend(extract_static_cjs_export_names(
                        &cjs_src,
                        Some(&canon_entry),
                        ctx.allowed_roots,
                    ));
                }
                let cjs_rel_spec = relative_import_specifier(&facade_out_rel, &entry_out_rel);
                if !state.insert_output(
                    facade_out_rel.clone(),
                    PlainOutput::CjsFacade {
                        cjs_spec: cjs_rel_spec,
                        export_names,
                        source_dep: canon_entry,
                    },
                ) {
                    return Ok(PlainGraphWalk::NeedsBundler);
                }
                entry_rewrite_out_rel = Some(facade_out_rel);
            }
        }
    }

    Ok(PlainGraphWalk::Plain {
        files: state.files,
        css_files: state.css_files,
        external_imports: state.external_imports,
        entry_rewrite_out_rel,
        edges: state.edges,
        canon_placements: state.canon_placements,
    })
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test convenience wrapper preserving plain ESM walker call signature"
)]
fn walk_plain_esm_graph(
    entry_src: &Path,
    entry_base_dir: &Path,
    entry_label: &str,
    allowed_roots: &[PathBuf],
    own_pkg_dirs: &[PathBuf],
    declared_packages: &BTreeSet<String>,
    tsconfig: Option<&TsConfigData>,
    known_emitted: &BTreeSet<String>,
) -> Result<PlainGraphWalk> {
    let ctx = PlainWalkCtx {
        canon_base: canonicalize_clean(entry_base_dir),
        out_prefix: "",
        staged_prefix: "",
        staged_canon_paths: None,
        canon_out_rel_override: None,
        entry_base_dir,
        allowed_roots,
        own_pkg_dirs,
        declared_packages,
        tsconfig,
        known_emitted,
    };
    let raw_spec = relative_posix_between(entry_base_dir, entry_src)
        .map_or_else(|| entry_label.to_owned(), |rel| format!("./{rel}"));
    walk_plain_graph(&ctx, entry_src, entry_src, &raw_spec, entry_label, None)
}

// ============================================================================
// High-Level Local Asset Publishing Orchestrator
// ============================================================================

/// Context required to resolve, walk, compile, and publish local JS/TS/TSX/CSS assets.
pub(super) struct LocalAssetsPlan<'a> {
    pub(super) out_dir: &'a Path,
    pub(super) manifest_dir: &'a Path,
    pub(super) js_dir: Option<&'a Path>,
    pub(super) workspace_root: &'a Path,
    pub(super) npm_config: Option<&'a ResolvedNpmConfig>,
    pub(super) doc: &'a ArtifactManifest,
    pub(super) primary_raw_name: Option<&'a str>,
    pub(super) primary_out_name: &'a str,
    pub(super) rewrite_parts_from: Option<&'a str>,
    pub(super) out_parts_name: &'a str,
    pub(super) known_emitted: &'a BTreeSet<String>,
}

/// Files, CSS outputs, dependency sources, external imports, and rewritten Rust artifacts produced
/// by local asset resolution & compilation.
#[derive(Clone, Debug, Default)]
pub(super) struct LocalAssetsOutcome {
    pub(super) copied_outputs: Vec<(PathBuf, String, u64)>,
    pub(super) css_files: Vec<String>,
    pub(super) source_dep_files: Vec<PathBuf>,
    pub(super) extra_external_imports: Vec<String>,
    pub(super) rewritten_specifiers: BTreeSet<String>,
    pub(super) rewritten_artifacts: BTreeMap<String, (u64, Sha256Hex)>,
}

struct DiscoveredLocalEntry {
    raw_specifier: String,
    source_path: PathBuf,
    logical_path: PathBuf,
    base_dir: PathBuf,
    force_bundle: bool,
    importers: Vec<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BundleRequestEntry {
    name: String,
    input_path: String,
    specifiers: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    named_exports: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    namespace_import: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BundleRequest {
    entries: Vec<BundleRequestEntry>,
    out_dir: String,
    search_dirs: Vec<String>,
    tsconfig_dirs: Vec<String>,
    allowed_roots: Vec<String>,
    own_package_dirs: Vec<String>,
    declared_packages: Vec<String>,
    tsconfig_path: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BundleResponse {
    entry_outputs: BTreeMap<String, String>,
    emitted_files: Vec<String>,
    css_files: Vec<String>,
    external_imports: Vec<String>,
    input_files: Vec<String>,
}

/// Resolve and publish local JS/TS/TSX/JSX/CSS assets referenced by `plan.doc`.
pub(super) fn publish_local_assets(plan: &LocalAssetsPlan<'_>) -> Result<LocalAssetsOutcome> {
    if plan.npm_config.is_none() {
        return publish_local_assets_non_npm(plan);
    }
    publish_local_assets_npm(plan)
}

/// Non-`--npm` (bundler/dev) local asset copy: preserves existing crate-local `./...` copying
/// while tolerating app-local aliases and missing bundler-resolved paths.
fn publish_local_assets_non_npm(plan: &LocalAssetsPlan<'_>) -> Result<LocalAssetsOutcome> {
    let candidates = extract_local_asset_candidates(plan.doc, plan.known_emitted);
    let mut outcome = LocalAssetsOutcome::default();
    let mut dep_set: BTreeSet<PathBuf> = BTreeSet::new();
    let mut copied_rel: BTreeSet<String> = BTreeSet::new();

    for rel in candidates {
        let root_candidate = join_posix_relative(plan.manifest_dir, &rel);
        let src = if root_candidate.is_file() {
            Some(root_candidate)
        } else {
            let src_candidate = join_posix_relative(&plan.manifest_dir.join("src"), &rel);
            src_candidate.is_file().then_some(src_candidate)
        };
        let Some(src) = src else {
            continue;
        };

        let dst = join_posix_relative(plan.out_dir, &rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
        }
        if !same_existing_file(&src, &dst) {
            fs::copy(&src, &dst).map_err(|err| {
                io_err(
                    format!(
                        "failed to copy crate-local JS asset `{}` to `{}`",
                        src.display(),
                        dst.display()
                    ),
                    err,
                )
            })?;
        }
        let bytes = fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
        if copied_rel.insert(rel.clone()) {
            outcome.copied_outputs.push((dst, rel, bytes));
        }
        dep_set.insert(src);
    }

    // Also record resolved external relative (`../...`, extensionless `./...`) and tsconfig-alias
    // JS/TS helpers in `source_dep_files` (without copying them into `out_dir`) so watchers and
    // bundler plugins rebuild & relink when `"use client";` or helper contents change outside the
    // crate directory.
    let discovered_js = plan
        .js_dir
        .is_none()
        .then(|| crate::metadata::discover_js_project_root(plan.manifest_dir))
        .flatten();
    let effective_js = plan.js_dir.or(discovered_js.as_deref());
    let (allowed_roots, search_bases, tsconfig_dirs) =
        compute_allowed_roots_and_bases(plan.manifest_dir, effective_js, plan.workspace_root);
    let tsconfig = discover_tsconfig(&tsconfig_dirs);
    let mut seen_canon: BTreeSet<PathBuf> = dep_set.iter().map(|p| canonicalize_clean(p)).collect();
    for artifact in plan.doc.artifacts.values() {
        for (spec, target) in &artifact.imports {
            if target.is_some() {
                continue;
            }
            if let Some(resolved) = resolve_non_npm_local_specifier(
                spec,
                &search_bases,
                &allowed_roots,
                tsconfig.as_ref(),
            ) {
                if seen_canon.insert(resolved.clone()) {
                    dep_set.insert(resolved);
                }
            }
        }
    }

    outcome.source_dep_files = dep_set.into_iter().collect();
    Ok(outcome)
}

struct NpmProjectEnv {
    allowed_roots: Vec<PathBuf>,
    own_pkg_dirs: Vec<PathBuf>,
    search_bases: Vec<PathBuf>,
    tsconfig_dirs: Vec<PathBuf>,
    tsconfig: Option<TsConfigData>,
    declared_packages: BTreeSet<String>,
    search_node_dirs: Vec<PathBuf>,
}

fn prepare_npm_project_env(
    plan: &LocalAssetsPlan<'_>,
    npm_config: &ResolvedNpmConfig,
) -> NpmProjectEnv {
    let (allowed_roots, search_bases, tsconfig_dirs) =
        compute_allowed_roots_and_bases(plan.manifest_dir, plan.js_dir, plan.workspace_root);
    let mut own_pkg_dirs = vec![canonicalize_clean(plan.manifest_dir)];
    if let Some(js) = plan.js_dir.filter(|d| d.is_dir()) {
        let canon_js = canonicalize_clean(js);
        if !own_pkg_dirs.contains(&canon_js) {
            own_pkg_dirs.push(canon_js);
        }
    }
    let tsconfig = discover_tsconfig(&tsconfig_dirs);

    let mut project_pkg_dirs: Vec<&Path> = Vec::with_capacity(3);
    if let Some(js) = plan.js_dir.filter(|d| d.is_dir()) {
        project_pkg_dirs.push(js);
    }
    project_pkg_dirs.push(plan.manifest_dir);
    if plan.workspace_root.is_dir()
        && canonicalize_clean(plan.manifest_dir)
            .starts_with(canonicalize_clean(plan.workspace_root))
    {
        project_pkg_dirs.push(plan.workspace_root);
    }
    let (mut declared_packages, _has_js_project) =
        npm::collect_local_declared_packages(&project_pkg_dirs);
    declared_packages.extend(npm_config.dependencies.keys().cloned());
    declared_packages.extend(npm_config.peer_dependencies.keys().cloned());

    let mut search_node_dirs = search_bases.clone();
    if let Ok(cwd) = std::env::current_dir() {
        let canon_cwd = canonicalize_clean(&cwd);
        if !search_node_dirs.contains(&canon_cwd) {
            search_node_dirs.push(canon_cwd);
        }
    }

    NpmProjectEnv {
        allowed_roots,
        own_pkg_dirs,
        search_bases,
        tsconfig_dirs,
        tsconfig,
        declared_packages,
        search_node_dirs,
    }
}

fn discover_npm_local_entries(
    plan: &LocalAssetsPlan<'_>,
    env: &NpmProjectEnv,
) -> Result<(BTreeMap<String, DiscoveredLocalEntry>, Vec<String>)> {
    let rewrite_prefix = plan.rewrite_parts_from.map(|from| format!("./{from}/"));
    let mut violations: Vec<String> = Vec::new();
    let mut entries_by_spec: BTreeMap<String, DiscoveredLocalEntry> = BTreeMap::new();
    let mut published_js_artifacts: Vec<String> = Vec::new();

    for (artifact_name, artifact) in &plan.doc.artifacts {
        let display_name = if plan.primary_raw_name == Some(artifact_name.as_str()) {
            plan.primary_out_name
        } else if plan.known_emitted.contains(artifact_name) {
            artifact_name.as_str()
        } else {
            continue;
        };
        if Path::new(display_name)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| matches!(ext, "js" | "mjs"))
        {
            published_js_artifacts.push(display_name.to_owned());
        }
        if artifact.imports.is_empty() {
            continue;
        }
        let artifact_dir = display_name.rsplit_once('/').map_or("", |(dir, _)| dir);

        for (raw_spec, target) in &artifact.imports {
            if target.is_some() {
                continue;
            }
            let effective_spec = if let Some(prefix) = rewrite_prefix.as_deref() {
                if let Some(rest) = raw_spec.strip_prefix(prefix) {
                    format!("./{}/{rest}", plan.out_parts_name)
                } else {
                    raw_spec.clone()
                }
            } else {
                raw_spec.clone()
            };

            if is_already_emitted_relative(
                &effective_spec,
                artifact_dir,
                plan.out_parts_name,
                plan.known_emitted,
                plan.out_dir,
            ) {
                continue;
            }

            if let Some(existing) = entries_by_spec.get_mut(&effective_spec) {
                if !existing.importers.iter().any(|n| n == display_name) {
                    existing.importers.push(display_name.to_owned());
                }
                continue;
            }

            classify_and_discover_entry(
                &mut EntryDiscoveryCtx {
                    display_name,
                    spec: &effective_spec,
                    allowed_roots: &env.allowed_roots,
                    own_pkg_dirs: &env.own_pkg_dirs,
                    declared_packages: &env.declared_packages,
                    search_bases: &env.search_bases,
                    tsconfig: env.tsconfig.as_ref(),
                    known_emitted: plan.known_emitted,
                    out_dir: plan.out_dir,
                },
                &mut entries_by_spec,
                &mut violations,
            );
        }
    }

    if !violations.is_empty() {
        let mut msg = String::from(
            "cannot build portable npm package (`--npm`): emitted JavaScript contains non-portable or unresolved import(s) that will break downstream npm consumers:\n",
        );
        for item in &violations {
            msg.push_str(&format!("  - {item}\n"));
        }
        msg.push_str(
            "Ensure relative JS/TS assets exist within the project, configure `compilerOptions.paths` in `tsconfig.json` (or `tsconfig.app.json`) for path aliases, or declare external npm packages in `package.json` / `[package.metadata.mires.npm]`.",
        );
        return Err(MiresError::Build(msg));
    }

    Ok((entries_by_spec, published_js_artifacts))
}

fn emit_plain_outputs(
    out_dir: &Path,
    out_is_manifest_dir: bool,
    plain_files: &BTreeMap<String, PlainOutput>,
    outcome: &mut LocalAssetsOutcome,
    dep_files: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let local_prefix = format!("{LOCAL_BUNDLE_SUBDIR}/");
    for (out_rel, output) in plain_files {
        let dst = join_posix_relative(out_dir, out_rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
        }
        match output {
            PlainOutput::CopyFile(src_abs) => {
                if !same_existing_file(src_abs, &dst) {
                    if out_is_manifest_dir && !out_rel.starts_with(&local_prefix) && dst.exists() {
                        return Err(MiresError::Build(format!(
                            "refusing to overwrite existing project file `{}` with local asset `{}` (choose a separate `--out-dir`)",
                            dst.display(),
                            src_abs.display()
                        )));
                    }
                    fs::copy(src_abs, &dst).map_err(|err| {
                        io_err(
                            format!(
                                "failed to copy local JS asset `{}` to `{}`",
                                src_abs.display(),
                                dst.display()
                            ),
                            err,
                        )
                    })?;
                }
            }
            PlainOutput::Generated {
                content,
                source_dep,
            } => {
                if same_existing_file(source_dep, &dst) {
                    return Err(MiresError::Build(format!(
                        "refusing to overwrite source helper `{}` in place (choose a separate `--out-dir`)",
                        source_dep.display()
                    )));
                }
                let needs_write = fs::read(&dst)
                    .map(|existing| existing != *content)
                    .unwrap_or(true);
                if needs_write {
                    fs::write(&dst, content).map_err(|err| {
                        io_err(
                            format!("failed to write generated local asset `{}`", dst.display()),
                            err,
                        )
                    })?;
                }
            }
            PlainOutput::CjsFacade {
                cjs_spec,
                export_names,
                source_dep,
            } => {
                if same_existing_file(source_dep, &dst) {
                    return Err(MiresError::Build(format!(
                        "refusing to overwrite source helper `{}` in place (choose a separate `--out-dir`)",
                        source_dep.display()
                    )));
                }
                let content = build_cjs_esm_facade(cjs_spec, export_names).into_bytes();
                let needs_write = fs::read(&dst)
                    .map(|existing| existing != content)
                    .unwrap_or(true);
                if needs_write {
                    fs::write(&dst, &content).map_err(|err| {
                        io_err(
                            format!("failed to write generated CJS facade `{}`", dst.display()),
                            err,
                        )
                    })?;
                }
            }
        }
        let bytes = fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
        outcome.copied_outputs.push((dst, out_rel.clone(), bytes));
        dep_files.insert(output.source_dep().to_path_buf());
    }
    Ok(())
}

fn collect_requested_bindings_by_spec(
    out_dir: &Path,
    published_js_artifacts: &[String],
) -> BTreeMap<String, RequestedSpecBindings> {
    let mut map: BTreeMap<String, RequestedSpecBindings> = BTreeMap::new();
    for rel in published_js_artifacts {
        let full = join_posix_relative(out_dir, rel);
        let Ok(text) = fs::read_to_string(&full) else {
            continue;
        };
        for binding in extract_esm_import_bindings(&text) {
            let slot = map.entry(binding.specifier).or_default();
            slot.named.extend(binding.named);
            if binding.has_namespace {
                slot.has_namespace = true;
            }
        }
        for_each_esm_specifier(&text, |span| {
            let slot = map.entry(span.specifier).or_default();
            if !esm_import_has_json_attribute(&text, span.literal_end) {
                slot.has_import_without_json_attr = true;
            }
        });
    }
    map
}

struct PlainCandidate {
    entry: DiscoveredLocalEntry,
    label: String,
    entry_rewrite_out_rel: Option<String>,
    mapped_files: Vec<(String, PlainOutput)>,
    css_files: BTreeSet<String>,
    external_imports: BTreeSet<String>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "plain walk entry helper forwards plan, npm env, entry metadata, and selective staging tables"
)]
fn walk_plain_entry_with_prefix(
    plan: &LocalAssetsPlan<'_>,
    env: &NpmProjectEnv,
    entry: &DiscoveredLocalEntry,
    label: &str,
    requested: Option<&RequestedSpecBindings>,
    out_prefix: &str,
    staged_prefix: &str,
    staged_canon_paths: Option<&BTreeSet<PathBuf>>,
    canon_out_rel_override: Option<&BTreeMap<PathBuf, String>>,
) -> Result<PlainGraphWalk> {
    let is_sibling_rel = entry.raw_specifier.starts_with("../");
    let walk_base = if is_sibling_rel {
        env.allowed_roots
            .iter()
            .find(|root| entry.source_path.starts_with(root))
            .cloned()
            .unwrap_or_else(|| entry.base_dir.clone())
    } else {
        entry.base_dir.clone()
    };
    let canon_base = canonicalize_clean(&walk_base);
    walk_plain_graph(
        &PlainWalkCtx {
            canon_base,
            out_prefix,
            staged_prefix,
            staged_canon_paths,
            canon_out_rel_override,
            entry_base_dir: &walk_base,
            allowed_roots: &env.allowed_roots,
            own_pkg_dirs: &env.own_pkg_dirs,
            declared_packages: &env.declared_packages,
            tsconfig: env.tsconfig.as_ref(),
            known_emitted: plan.known_emitted,
        },
        &entry.source_path,
        &entry.logical_path,
        &entry.raw_specifier,
        label,
        requested,
    )
}

/// Collects all canonical local source paths reachable via static ESM imports or CJS `require`
/// calls from `entries` so plain helpers that share state with bundled `.ts`/`.tsx` entries can
/// be co-bundled into a single shared chunk instead of being duplicated across partitions.
fn collect_local_transitive_canon_files(
    entries: &[DiscoveredLocalEntry],
    env: &NpmProjectEnv,
) -> BTreeSet<PathBuf> {
    let mut visited: BTreeSet<PathBuf> = BTreeSet::new();
    let mut queue: VecDeque<PathBuf> = VecDeque::new();
    for entry in entries {
        let canon = canonicalize_clean(&entry.source_path);
        if visited.insert(canon.clone()) {
            queue.push_back(canon);
        }
    }
    while let Some(cur_path) = queue.pop_front() {
        let Some(cur_dir) = cur_path.parent() else {
            continue;
        };
        let Ok(src) = fs::read_to_string(&cur_path) else {
            continue;
        };
        let mut specs: Vec<String> = Vec::new();
        for_each_esm_specifier(&src, |span| {
            specs.push(span.specifier);
        });
        let mut cursor = JsTokenCursor::new(&src);
        let mut prev_is_dot = false;
        while let Some(tok) = cursor.next_token() {
            if matches!(tok, JsToken::Ident("require")) && !prev_is_dot {
                let mut look = cursor.clone();
                if let Some(spec) = read_cjs_require_specifier(&src, &mut look) {
                    specs.push(spec);
                }
            }
            prev_is_dot = matches!(tok, JsToken::Punct(b'.'));
        }
        for spec in specs {
            if spec.contains('\\') || spec.contains('\0') {
                continue;
            }
            let resolved = if is_relative_specifier(&spec) {
                resolve_file_with_extensions(&join_posix_relative(cur_dir, &spec))
            } else if let Some(tc) = env.tsconfig.as_ref() {
                tc.resolve_alias(
                    &spec,
                    &env.allowed_roots,
                    &env.own_pkg_dirs,
                    &env.declared_packages,
                )
                .and_then(Result::ok)
            } else {
                None
            };
            let Some(target) = resolved else {
                continue;
            };
            let canon = canonicalize_clean(&target);
            if !env.allowed_roots.is_empty()
                && !env.allowed_roots.iter().any(|root| canon.starts_with(root))
            {
                continue;
            }
            if visited.insert(canon.clone()) {
                queue.push_back(canon);
            }
        }
    }
    visited
}

fn plain_walk_would_overwrite_source(out_dir: &Path, walk_res: &PlainGraphWalk) -> bool {
    matches!(
        walk_res,
        PlainGraphWalk::Plain { files, .. }
            if files.iter().any(|(out_rel, out)| {
                out.is_generated_overwrite_risk()
                    && same_existing_file(
                        out.source_dep(),
                        &join_posix_relative(out_dir, out_rel),
                    )
            })
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "two-pass selective npm staging, symlink deduplication, and plain/transpiled local asset emission"
)]
fn publish_local_assets_npm(plan: &LocalAssetsPlan<'_>) -> Result<LocalAssetsOutcome> {
    let npm_config = plan
        .npm_config
        .expect("publish_local_assets_npm requires npm_config");
    let env = prepare_npm_project_env(plan, npm_config);
    let (entries_by_spec, published_js_artifacts) = discover_npm_local_entries(plan, &env)?;
    let requested_bindings =
        collect_requested_bindings_by_spec(plan.out_dir, &published_js_artifacts);

    // Partition discovered local entries into pure plain ESM / CJS / CSS / JSON subgraphs vs
    // transpilable/bundlable subgraphs.
    //
    // Pass 1 walks every entry at its natural output location (`""` for local entries,
    // `_mires_local/sibling/` for `../` entries) to discover:
    //   1. Canonical source files referenced under multiple distinct `out_rel` paths (e.g.
    //      `./alias.mjs` symlinked to `./state.mjs`) that would otherwise be copied into `out_dir`
    //      as separate regular files with split module state.
    //   2. Only the minimal set of non-sibling source files whose rewritten output would collide
    //      with their own on-disk source under `--out-dir .` (closed transitively over reverse
    //      in-place importers), keeping unrelated modules in place so `import.meta.url` stays
    //      anchored next to `package.json` and sibling data files.
    let mut plain_candidates: Vec<PlainCandidate> = Vec::new();
    let mut out_rel_outputs: BTreeMap<String, Vec<PlainOutput>> = BTreeMap::new();
    let mut transpilable: Vec<DiscoveredLocalEntry> = Vec::new();
    let sibling_prefix = format!("{LOCAL_BUNDLE_SUBDIR}/sibling/");
    let plain_staged_prefix = format!("{LOCAL_BUNDLE_SUBDIR}/plain/");

    let mut pass1_walks: Vec<(DiscoveredLocalEntry, String, bool, PlainGraphWalk)> = Vec::new();

    for (_, entry) in entries_by_spec {
        if entry.force_bundle {
            transpilable.push(entry);
            continue;
        }
        let label = format!(
            "{} -> {}",
            entry
                .importers
                .first()
                .map_or(plan.primary_out_name, String::as_str),
            entry.raw_specifier
        );
        let is_sibling_rel = entry.raw_specifier.starts_with("../");
        let requested = requested_bindings.get(&entry.raw_specifier);
        let walk_res = walk_plain_entry_with_prefix(
            plan,
            &env,
            &entry,
            &label,
            requested,
            if is_sibling_rel { &sibling_prefix } else { "" },
            &plain_staged_prefix,
            None,
            None,
        )?;
        pass1_walks.push((entry, label, is_sibling_rel, walk_res));
    }

    let mut reverse_importers: BTreeMap<PathBuf, BTreeSet<PathBuf>> = BTreeMap::new();
    // Map `canon_path -> {(out_rel, logical_matches_canon, is_in_place_same_file)}`.
    let mut canon_placements: BTreeMap<PathBuf, BTreeSet<(String, bool, bool)>> = BTreeMap::new();
    let mut in_place_non_sibling: BTreeSet<PathBuf> = BTreeSet::new();
    let mut staged_canon_paths: BTreeSet<PathBuf> = BTreeSet::new();

    let out_is_manifest_dir =
        canonicalize_clean(plan.out_dir) == canonicalize_clean(plan.manifest_dir);
    for (_, _, is_sibling_rel, walk_res) in &pass1_walks {
        let PlainGraphWalk::Plain {
            files,
            edges,
            canon_placements: walk_placements,
            ..
        } = walk_res
        else {
            continue;
        };
        for (importer, target) in edges {
            reverse_importers
                .entry(target.clone())
                .or_default()
                .insert(importer.clone());
        }
        for (out_rel, out_val) in files {
            let source_dep = out_val.source_dep().to_path_buf();
            let dst = join_posix_relative(plan.out_dir, out_rel);
            let same_dest = same_existing_file(&source_dep, &dst);
            if !*is_sibling_rel && same_dest {
                in_place_non_sibling.insert(source_dep.clone());
                if out_val.is_generated_overwrite_risk() {
                    staged_canon_paths.insert(source_dep);
                }
            } else if out_is_manifest_dir
                && !*is_sibling_rel
                && matches!(out_val, PlainOutput::CopyFile(_))
                && dst.exists()
            {
                // Avoid overwriting an unrelated pre-existing root file under `--out-dir .`
                // (e.g. `js/helper.mjs` colliding with an existing `./helper.mjs`): stage the
                // copied helper under `_mires_local/plain/` instead.
                staged_canon_paths.insert(source_dep);
            }
        }
        for (canon, placements) in walk_placements {
            let slot = canon_placements.entry(canon.clone()).or_default();
            for (out_rel, logical_eq_canon) in placements {
                let is_in_place_copy = matches!(files.get(out_rel), Some(PlainOutput::CopyFile(_)))
                    && same_existing_file(canon, &join_posix_relative(plan.out_dir, out_rel));
                slot.insert((out_rel.clone(), *logical_eq_canon, is_in_place_copy));
            }
        }
    }

    // Deduplicate any canonical source file that would be emitted under multiple distinct
    // `out_rel` paths unless every placement is already an in-place file/symlink in `out_dir`
    // (where `emit_plain_outputs` skips copying and Node resolves the on-disk symlink natively).
    let mut canon_out_rel_override: BTreeMap<PathBuf, String> = BTreeMap::new();
    for (canon, placements) in &canon_placements {
        let distinct_rels: BTreeSet<&str> = placements.iter().map(|(r, _, _)| r.as_str()).collect();
        if distinct_rels.len() < 2 {
            continue;
        }
        let all_in_place = placements.iter().all(|(_, _, in_place)| *in_place);
        if all_in_place {
            continue;
        }
        let local_prefix = format!("{LOCAL_BUNDLE_SUBDIR}/");
        if let Some((chosen_rel, _, _)) =
            placements.iter().min_by_key(|(rel, eq_canon, in_place)| {
                (
                    !(*in_place && *eq_canon),
                    !*eq_canon,
                    rel.starts_with(&local_prefix),
                    rel.as_str(),
                )
            })
        {
            canon_out_rel_override.insert(canon.clone(), chosen_rel.clone());
        }
    }

    // Close `staged_canon_paths` transitively over reverse importers that reside in place in
    // `out_dir`: any in-place file importing a moved or deduplicated target must rewrite its
    // specifier, which would otherwise overwrite its source file.
    let mut stage_queue: VecDeque<PathBuf> = staged_canon_paths.iter().cloned().collect();
    for target in canon_out_rel_override.keys() {
        if let Some(importers) = reverse_importers.get(target) {
            for imp in importers {
                if in_place_non_sibling.contains(imp) && staged_canon_paths.insert(imp.clone()) {
                    stage_queue.push_back(imp.clone());
                }
            }
        }
    }
    while let Some(moved) = stage_queue.pop_front() {
        if let Some(importers) = reverse_importers.get(&moved) {
            for imp in importers {
                if in_place_non_sibling.contains(imp) && staged_canon_paths.insert(imp.clone()) {
                    stage_queue.push_back(imp.clone());
                }
            }
        }
    }

    // Ensure deduplicated `canon_out_rel_override` targets that also require staging (e.g. a
    // symlinked helper importing `./data.json` under `--out-dir .`) keep their staged prefix so
    // Pass 2 does not map them back over their on-disk source file.
    for (canon, chosen_rel) in &mut canon_out_rel_override {
        if staged_canon_paths.contains(canon)
            && !chosen_rel.starts_with(&plain_staged_prefix)
            && !chosen_rel.starts_with(&sibling_prefix)
        {
            *chosen_rel = format!("{plain_staged_prefix}{chosen_rel}");
        }
    }

    let needs_pass2 = !staged_canon_paths.is_empty() || !canon_out_rel_override.is_empty();

    for (entry, label, is_sibling_rel, mut walk_res) in pass1_walks {
        if needs_pass2 && matches!(walk_res, PlainGraphWalk::Plain { .. }) {
            let requested = requested_bindings.get(&entry.raw_specifier);
            walk_res = walk_plain_entry_with_prefix(
                plan,
                &env,
                &entry,
                &label,
                requested,
                if is_sibling_rel { &sibling_prefix } else { "" },
                &plain_staged_prefix,
                (!staged_canon_paths.is_empty()).then_some(&staged_canon_paths),
                (!canon_out_rel_override.is_empty()).then_some(&canon_out_rel_override),
            )?;
            // Fail closed to the bundler if any generated output would still overwrite an
            // existing source file on disk after selective staging.
            if plain_walk_would_overwrite_source(plan.out_dir, &walk_res) {
                walk_res = PlainGraphWalk::NeedsBundler;
            }
        }
        match walk_res {
            PlainGraphWalk::Plain {
                files,
                css_files,
                external_imports,
                entry_rewrite_out_rel,
                ..
            } => {
                let mut mapped_files = Vec::with_capacity(files.len());
                for (out_rel, out_val) in files {
                    let slot = out_rel_outputs
                        .entry(out_rel.to_ascii_lowercase())
                        .or_default();
                    let merged = slot
                        .iter_mut()
                        .any(|existing| existing.merge_compatible(&out_val));
                    if !merged {
                        slot.push(out_val.clone());
                    }
                    mapped_files.push((out_rel, out_val));
                }
                plain_candidates.push(PlainCandidate {
                    entry,
                    label,
                    entry_rewrite_out_rel,
                    mapped_files,
                    css_files,
                    external_imports,
                });
            }
            PlainGraphWalk::NeedsBundler => {
                transpilable.push(entry);
            }
        }
    }

    let mut plain_files: BTreeMap<String, PlainOutput> = BTreeMap::new();
    let mut plain_css_files: BTreeSet<String> = BTreeSet::new();
    let mut spec_to_out_rel: BTreeMap<String, String> = BTreeMap::new();
    let mut extra_externals: BTreeSet<String> = BTreeSet::new();

    let mut remaining_plain: Vec<PlainCandidate> = Vec::with_capacity(plain_candidates.len());
    for candidate in plain_candidates {
        let has_collision = candidate.mapped_files.iter().any(|(out_rel, _)| {
            out_rel_outputs
                .get(&out_rel.to_ascii_lowercase())
                .is_some_and(|outs| outs.len() > 1)
        });
        if has_collision {
            transpilable.push(candidate.entry);
        } else {
            remaining_plain.push(candidate);
        }
    }

    // If any bundled `.ts`/`.tsx`/`.jsx` entry shares a canonical local module (directly or
    // transitively) with a plain candidate (e.g. Rust imports `./store.mjs` AND `./helper.ts`,
    // and `./helper.ts` imports `./store.mjs`), co-bundle the overlapping plain entries together
    // with `splitting: true` so both consumers share a single module instance at runtime.
    if !transpilable.is_empty() && !remaining_plain.is_empty() {
        let mut transpilable_canons = collect_local_transitive_canon_files(&transpilable, &env);
        loop {
            let mut moved_any = false;
            let mut next_plain = Vec::with_capacity(remaining_plain.len());
            for candidate in remaining_plain {
                let cand_canons: BTreeSet<PathBuf> = candidate
                    .mapped_files
                    .iter()
                    .map(|(_, out)| canonicalize_clean(out.source_dep()))
                    .chain(std::iter::once(canonicalize_clean(
                        &candidate.entry.source_path,
                    )))
                    .collect();
                if cand_canons.iter().any(|p| transpilable_canons.contains(p)) {
                    transpilable_canons.extend(cand_canons);
                    transpilable.push(candidate.entry);
                    moved_any = true;
                } else {
                    next_plain.push(candidate);
                }
            }
            remaining_plain = next_plain;
            if !moved_any {
                break;
            }
        }
    }

    for candidate in remaining_plain {
        plain_css_files.extend(candidate.css_files);
        if let Some(rewrite_rel) = candidate.entry_rewrite_out_rel {
            spec_to_out_rel.insert(candidate.entry.raw_specifier, rewrite_rel);
        }
        for (out_rel, out_val) in candidate.mapped_files {
            if let Some(prev) = plain_files.get_mut(&out_rel) {
                if !prev.merge_compatible(&out_val) {
                    return Err(MiresError::Build(format!(
                        "conflicting local plain JS output `{out_rel}` mapped to both `{}` and `{}`",
                        prev.source_dep().display(),
                        out_val.source_dep().display()
                    )));
                }
            } else {
                plain_files.insert(out_rel, out_val);
            }
        }
        for ext_spec in candidate.external_imports {
            validate_bare_external_spec(
                &ext_spec,
                &candidate.label,
                &env.allowed_roots,
                &env.own_pkg_dirs,
                &env.declared_packages,
                plan.known_emitted,
                plan.out_dir,
                env.tsconfig.as_ref(),
            )?;
            extra_externals.insert(ext_spec);
        }
    }

    let mut outcome = LocalAssetsOutcome::default();
    let mut dep_files: BTreeSet<PathBuf> = BTreeSet::new();

    // Remove stale `_mires_local` outputs from any prior build before staging new files,
    // preserving active `.mires-cjs-facades-*` staging directories belonging to concurrent builds.
    let local_bundle_dir = plan.out_dir.join(LOCAL_BUNDLE_SUBDIR);
    clean_stale_local_bundle_dir(&local_bundle_dir)?;

    emit_plain_outputs(
        plan.out_dir,
        out_is_manifest_dir,
        &plain_files,
        &mut outcome,
        &mut dep_files,
    )?;

    if !transpilable.is_empty() {
        let abs_local_bundle_dir = if local_bundle_dir.is_absolute() {
            normalize_lexical_path(&local_bundle_dir)
        } else {
            let cwd = std::env::current_dir().map_err(|err| {
                io_err(
                    "failed to resolve current working directory for local asset bundling",
                    err,
                )
            })?;
            normalize_lexical_path(&cwd.join(&local_bundle_dir))
        };
        let assigned_names = assign_entry_names(&transpilable, &env.allowed_roots);
        let bundle_res = run_local_bundler(
            &transpilable,
            &assigned_names,
            &abs_local_bundle_dir,
            &env.search_node_dirs,
            &env.tsconfig_dirs,
            &env.allowed_roots,
            &env.own_pkg_dirs,
            &env.declared_packages,
            env.tsconfig.as_ref().map(|t| t.config_path.as_path()),
            &requested_bindings,
        )?;

        let mut emitted_seen = BTreeSet::new();
        let mut emitted_local_chunks: BTreeSet<String> = BTreeSet::new();
        for rel in &bundle_res.emitted_files {
            let safe_rel = SafeRelPath::parse(rel).map_err(|err| {
                MiresError::Build(format!(
                    "local bundler emitted unsafe output path `{rel}`: {err}"
                ))
            })?;
            let full = join_posix_segments(plan.out_dir, safe_rel.as_str());
            if !full.is_file() {
                return Err(MiresError::Build(format!(
                    "local bundler reported output `{}` which does not exist on disk",
                    full.display()
                )));
            }
            if let Some(base_name) = safe_rel.as_str().rsplit('/').next() {
                let lower = base_name.to_ascii_lowercase();
                if lower.ends_with(".mjs") || lower.ends_with(".cjs") {
                    emitted_local_chunks.insert(base_name.to_owned());
                }
            }
            let bytes = fs::metadata(&full).map(|m| m.len()).unwrap_or(0);
            if emitted_seen.insert(rel.clone()) {
                outcome.copied_outputs.push((full, rel.clone(), bytes));
            }
        }
        plain_css_files.extend(bundle_res.css_files);
        for ext in bundle_res.external_imports {
            if !emitted_seen.contains(&ext)
                && !emitted_local_chunks.contains(&ext)
                && !plan.known_emitted.contains(&ext)
            {
                extra_externals.insert(ext);
            }
        }
        for input_str in bundle_res.input_files {
            dep_files.insert(PathBuf::from(input_str));
        }

        for entry in &transpilable {
            let name = &assigned_names[&entry.source_path];
            let Some(out_rel) = bundle_res.entry_outputs.get(name) else {
                return Err(MiresError::Build(format!(
                    "local bundler did not emit an output mapping for `{}` (`{name}`)",
                    entry.raw_specifier
                )));
            };
            spec_to_out_rel.insert(entry.raw_specifier.clone(), out_rel.clone());
        }
    }
    outcome.css_files = plain_css_files.into_iter().collect();

    if !spec_to_out_rel.is_empty() {
        rewrite_published_rust_artifacts(
            plan.out_dir,
            &published_js_artifacts,
            &spec_to_out_rel,
            &mut outcome.rewritten_artifacts,
        )?;
        outcome.rewritten_specifiers = spec_to_out_rel.keys().cloned().collect();
    }

    outcome.source_dep_files = dep_files.into_iter().collect();
    outcome.extra_external_imports = extra_externals
        .into_iter()
        .filter(|spec| !outcome.rewritten_specifiers.contains(spec))
        .collect();
    Ok(outcome)
}

fn clean_stale_local_bundle_dir(local_bundle_dir: &Path) -> Result<()> {
    let entries = match fs::read_dir(local_bundle_dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => {
            return Err(io_err(
                format!(
                    "failed to inspect stale local bundle directory `{}`",
                    local_bundle_dir.display()
                ),
                err,
            ));
        }
    };
    for entry in entries {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| name.starts_with(".mires-cjs-facades"))
        {
            continue;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let res = if file_type.is_dir() {
            fs::remove_dir_all(&path)
        } else {
            fs::remove_file(&path)
        };
        if let Err(err) = res {
            if err.kind() != std::io::ErrorKind::NotFound {
                return Err(io_err(
                    format!(
                        "failed to clean stale local bundle output `{}`",
                        path.display()
                    ),
                    err,
                ));
            }
        }
    }
    Ok(())
}

struct EntryDiscoveryCtx<'a> {
    display_name: &'a str,
    spec: &'a str,
    allowed_roots: &'a [PathBuf],
    own_pkg_dirs: &'a [PathBuf],
    declared_packages: &'a BTreeSet<String>,
    search_bases: &'a [PathBuf],
    tsconfig: Option<&'a TsConfigData>,
    known_emitted: &'a BTreeSet<String>,
    out_dir: &'a Path,
}

fn classify_and_discover_entry(
    ctx: &mut EntryDiscoveryCtx<'_>,
    entries_by_spec: &mut BTreeMap<String, DiscoveredLocalEntry>,
    violations: &mut Vec<String>,
) {
    let spec = ctx.spec;
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed != spec || trimmed.chars().any(char::is_whitespace) {
        violations.push(format!(
            "`{}` imports `{spec}` (empty or whitespace-padded import specifier)",
            ctx.display_name
        ));
        return;
    }

    if spec == "." || spec == ".." || spec.starts_with("./") || spec.starts_with("../") {
        if spec.contains('\\') || spec.contains('\0') {
            violations.push(format!(
                "`{}` imports `{spec}` (invalid relative import path)",
                ctx.display_name
            ));
            return;
        }
        match resolve_relative_entry(spec, ctx.search_bases, ctx.allowed_roots) {
            RelativeResolution::Found {
                source_path,
                logical_path,
                base_dir,
                exact_match,
            } => {
                let is_safe_plain_rel = SafeRelPath::parse_dot_slash(spec).is_some()
                    || (spec.starts_with("../") && !spec.contains("/./") && !spec.ends_with('/'));
                let is_plain_candidate = exact_match
                    && is_safe_plain_rel
                    && (is_plain_esm_extension(&source_path)
                        || is_plain_json_extension(&source_path)
                        || is_plain_css_extension(&source_path)
                        || is_plain_cjs_extension(&source_path));
                entries_by_spec.insert(
                    spec.to_owned(),
                    DiscoveredLocalEntry {
                        raw_specifier: spec.to_owned(),
                        source_path,
                        logical_path,
                        base_dir,
                        force_bundle: !is_plain_candidate,
                        importers: vec![ctx.display_name.to_owned()],
                    },
                );
            }
            RelativeResolution::Escaped(path) => {
                violations.push(format!(
                    "`{}` imports `{spec}` (path traversal to `{}` escapes project/workspace boundary)",
                    ctx.display_name,
                    path.display()
                ));
            }
            RelativeResolution::Missing => {
                violations.push(format!(
                    "`{}` imports `{spec}` ({})",
                    ctx.display_name,
                    NonPortableImportReason::UnresolvedRelative.explanation()
                ));
            }
        }
        return;
    }

    // Check tsconfig `paths` aliases and `baseUrl` (e.g. `@/...`, `~/...`, `@ui/...`) before rejecting.
    if let Some(ts) = ctx.tsconfig {
        if let Some(res) = ts.resolve_alias(
            spec,
            ctx.allowed_roots,
            ctx.own_pkg_dirs,
            ctx.declared_packages,
        ) {
            match res {
                Ok(source_path) => {
                    entries_by_spec.insert(
                        spec.to_owned(),
                        DiscoveredLocalEntry {
                            raw_specifier: spec.to_owned(),
                            logical_path: source_path.clone(),
                            source_path,
                            base_dir: ts.paths_base.clone(),
                            force_bundle: true,
                            importers: vec![ctx.display_name.to_owned()],
                        },
                    );
                }
                Err(err) => {
                    violations.push(format!("`{}` imports `{spec}` ({err})", ctx.display_name));
                }
            }
            return;
        }
    }

    if let Some(reason) =
        classify_non_portable_npm_import(spec, "", "", ctx.known_emitted, ctx.out_dir)
    {
        violations.push(format!(
            "`{}` imports `{spec}` ({})",
            ctx.display_name,
            reason.explanation()
        ));
        return;
    }

    if let Err(err) = validate_bare_external_spec(
        spec,
        ctx.display_name,
        ctx.allowed_roots,
        ctx.own_pkg_dirs,
        ctx.declared_packages,
        ctx.known_emitted,
        ctx.out_dir,
        ctx.tsconfig,
    ) {
        violations.push(err.to_string());
    }
}

/// Validates a bare external import specifier for `--npm` portability.
///
/// Valid bare npm package specifiers (such as `"react"`, `"react-dom"`, `"lucide-react"`, or
/// `"@tanstack/react-query"`) are always accepted even when a nearby or ancestor `package.json`
/// happens to list unrelated packages (such as `prettier` or `eslint`). Only genuinely
/// non-portable specifiers (`@/...`, `~/...`, `#...`, `virtual:...`, absolute paths, malformed
/// scoped/bare names) and unresolved `tsconfig` `paths` aliases are rejected.
#[expect(
    clippy::too_many_arguments,
    reason = "portability validator checks specifier against boundary roots, own package dirs, declared deps, tsconfig, and emitted files"
)]
fn validate_bare_external_spec(
    spec: &str,
    importer_label: &str,
    allowed_roots: &[PathBuf],
    own_pkg_dirs: &[PathBuf],
    declared_packages: &BTreeSet<String>,
    known_emitted: &BTreeSet<String>,
    out_dir: &Path,
    tsconfig: Option<&TsConfigData>,
) -> Result<()> {
    if let Some(ts) = tsconfig {
        if let Some(Err(err)) =
            ts.resolve_alias(spec, allowed_roots, own_pkg_dirs, declared_packages)
        {
            return Err(MiresError::Build(format!(
                "`{importer_label}` imports `{spec}` ({err})"
            )));
        }
    }
    if let Some(reason) = classify_non_portable_npm_import(spec, "", "", known_emitted, out_dir) {
        return Err(MiresError::Build(format!(
            "`{importer_label}` imports `{spec}` ({})",
            reason.explanation()
        )));
    }
    Ok(())
}

enum RelativeResolution {
    Found {
        source_path: PathBuf,
        logical_path: PathBuf,
        base_dir: PathBuf,
        exact_match: bool,
    },
    Escaped(PathBuf),
    Missing,
}

fn resolve_relative_entry(
    spec: &str,
    search_bases: &[PathBuf],
    allowed_roots: &[PathBuf],
) -> RelativeResolution {
    let mut saw_escape: Option<PathBuf> = None;

    for base in search_bases {
        let candidate = join_posix_relative(base, spec);
        if candidate.is_file() {
            let canon = canonicalize_clean(&candidate);
            if allowed_roots.iter().any(|root| canon.starts_with(root)) {
                return RelativeResolution::Found {
                    source_path: canon,
                    logical_path: candidate,
                    base_dir: base.clone(),
                    exact_match: true,
                };
            }
            saw_escape.get_or_insert(canon);
            continue;
        }
        if let Some(resolved) = resolve_file_with_extensions(&candidate) {
            let canon = canonicalize_clean(&resolved);
            if allowed_roots.iter().any(|root| canon.starts_with(root)) {
                return RelativeResolution::Found {
                    source_path: canon,
                    logical_path: resolved,
                    base_dir: base.clone(),
                    exact_match: false,
                };
            }
            saw_escape.get_or_insert(canon);
            continue;
        }
    }

    if let Some(escaped) = saw_escape {
        return RelativeResolution::Escaped(escaped);
    }
    RelativeResolution::Missing
}

fn is_already_emitted_relative(
    spec: &str,
    artifact_dir: &str,
    out_parts_name: &str,
    known_emitted: &BTreeSet<String>,
    out_dir: &Path,
) -> bool {
    if !(spec.starts_with("./") || spec.starts_with("../")) || spec.contains('\\') {
        return false;
    }
    let mut parts: Vec<&str> = artifact_dir
        .split('/')
        .filter(|seg| !seg.is_empty())
        .collect();
    for seg in spec.split('/') {
        match seg {
            "" => return false,
            "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return false;
                }
            }
            normal => parts.push(normal),
        }
    }
    if parts.is_empty() {
        return false;
    }
    let resolved = parts.join("/");
    known_emitted.contains(&resolved)
        || (parts.first().copied() == Some(out_parts_name)
            && known_emitted.contains(out_parts_name)
            && join_posix_relative(out_dir, &resolved).is_file())
}

fn portable_entry_hash_key(source_path: &Path, allowed_roots: &[PathBuf]) -> String {
    let best_root = allowed_roots
        .iter()
        .enumerate()
        .filter(|(_, root)| source_path.starts_with(root))
        .min_by_key(|(_, root)| root.components().count());
    if let Some((root_idx, root)) = best_root {
        if let Ok(rel) = source_path.strip_prefix(root) {
            let rel_posix = rel
                .components()
                .filter_map(|c| match c {
                    Component::Normal(seg) => Some(seg.to_string_lossy().into_owned()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("/");
            let has_disjoint_root = allowed_roots
                .iter()
                .any(|other| !other.starts_with(root) && !root.starts_with(other));
            if has_disjoint_root {
                return format!("r{root_idx}:{rel_posix}");
            }
            return rel_posix;
        }
    }
    source_path.to_string_lossy().replace('\\', "/")
}

fn assign_entry_names(
    entries: &[DiscoveredLocalEntry],
    allowed_roots: &[PathBuf],
) -> BTreeMap<PathBuf, String> {
    let mut by_source: BTreeMap<PathBuf, (String, String)> = BTreeMap::new();
    let mut stem_counts: BTreeMap<String, usize> = BTreeMap::new();

    for entry in entries {
        if by_source.contains_key(&entry.source_path) {
            continue;
        }
        let stem = sanitize_entry_stem(&entry.source_path);
        let portable_key = portable_entry_hash_key(&entry.source_path, allowed_roots);
        *stem_counts.entry(stem.clone()).or_insert(0) += 1;
        by_source.insert(entry.source_path.clone(), (stem, portable_key));
    }

    let mut ordered: Vec<(String, String, PathBuf)> = by_source
        .into_iter()
        .map(|(source_path, (stem, portable_key))| (portable_key, stem, source_path))
        .collect();
    ordered.sort();

    let mut used = BTreeSet::new();
    let mut assigned = BTreeMap::new();
    for (portable_key, stem, source_path) in ordered {
        let candidate =
            if stem_counts.get(&stem).copied().unwrap_or(0) == 1 && !used.contains(&stem) {
                stem
            } else {
                alloc_unique_hashed_entry_name(&stem, &portable_key, &used)
            };
        used.insert(candidate.clone());
        assigned.insert(source_path, candidate);
    }
    assigned
}

fn alloc_unique_hashed_entry_name(
    stem: &str,
    portable_key: &str,
    used: &BTreeSet<String>,
) -> String {
    let mut salt = 0u64;
    loop {
        let hash = if salt == 0 {
            fingerprint(&[portable_key])
        } else {
            let salt_str = salt.to_string();
            fingerprint(&[portable_key, &salt_str])
        };
        let candidate = format!("{stem}-{}", &hash[..8]);
        if !used.contains(&candidate) {
            return candidate;
        }
        salt += 1;
    }
}

fn sanitize_entry_stem(path: &Path) -> String {
    let raw = path.file_stem().and_then(|s| s.to_str()).unwrap_or("entry");
    let sanitized: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() {
        "entry".to_owned()
    } else {
        sanitized
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "local bundler invocation passes entries, assigned names, resolved dirs, own package dirs, tsconfig, and per-specifier CJS named imports"
)]
fn run_local_bundler(
    entries: &[DiscoveredLocalEntry],
    assigned_names: &BTreeMap<PathBuf, String>,
    local_bundle_dir: &Path,
    search_dirs: &[PathBuf],
    tsconfig_dirs: &[PathBuf],
    allowed_roots: &[PathBuf],
    own_pkg_dirs: &[PathBuf],
    declared_packages: &BTreeSet<String>,
    tsconfig_path: Option<&Path>,
    requested_bindings: &BTreeMap<String, RequestedSpecBindings>,
) -> Result<BundleResponse> {
    static LOCAL_BUNDLE_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = LOCAL_BUNDLE_SEQ.fetch_add(1, Ordering::Relaxed);

    let mut grouped: BTreeMap<String, (PathBuf, Vec<String>, BTreeSet<String>, bool)> =
        BTreeMap::new();
    for entry in entries {
        let name = assigned_names[&entry.source_path].clone();
        let slot = grouped.entry(name).or_insert_with(|| {
            (
                entry.source_path.clone(),
                Vec::new(),
                BTreeSet::new(),
                false,
            )
        });
        if !slot.1.contains(&entry.raw_specifier) {
            slot.1.push(entry.raw_specifier.clone());
        }
        if let Some(req) = requested_bindings.get(&entry.raw_specifier) {
            slot.2.extend(req.named.iter().cloned());
            slot.3 |= req.has_namespace;
        }
    }

    let req_entries: Vec<BundleRequestEntry> = grouped
        .into_iter()
        .map(
            |(name, (input_path, specifiers, named_exports, namespace_import))| {
                BundleRequestEntry {
                    name,
                    input_path: input_path.to_string_lossy().into_owned(),
                    specifiers,
                    named_exports: named_exports.into_iter().collect(),
                    namespace_import,
                }
            },
        )
        .collect();

    let request = BundleRequest {
        entries: req_entries,
        out_dir: local_bundle_dir.to_string_lossy().into_owned(),
        search_dirs: search_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        tsconfig_dirs: tsconfig_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        allowed_roots: allowed_roots
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        own_package_dirs: own_pkg_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        declared_packages: declared_packages.iter().cloned().collect(),
        tsconfig_path: tsconfig_path.map(|p| p.to_string_lossy().into_owned()),
    };

    let req_json = serde_json::to_vec(&request).map_err(|err| {
        MiresError::Build(format!("failed to serialize local bundle request: {err}"))
    })?;
    let cfg_dir = std::env::temp_dir();
    let cfg_path = cfg_dir.join(format!(
        "cargo-mires-local-bundle-{}-{seq}-{}.json",
        std::process::id(),
        fingerprint(&[&local_bundle_dir.to_string_lossy()])
    ));
    let cfg_guard = TempFileGuard::new(cfg_path);
    fs::write(cfg_guard.path(), &req_json).map_err(|err| {
        io_err(
            format!(
                "failed to write local bundle request `{}`",
                cfg_guard.path().display()
            ),
            err,
        )
    })?;

    let mut child = Command::new("node")
        .arg("--no-warnings")
        .arg("-")
        .arg(cfg_guard.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| {
            io_err(
                "failed to start `node` to compile local TS/TSX/JSX assets for `--npm` (ensure Node.js is on PATH)",
                err,
            )
        })?;

    if let Some(mut stdin) = child.stdin.take() {
        if let Err(err) = stdin.write_all(LOCAL_BUNDLE_SCRIPT.as_bytes()) {
            drop(child.kill());
            drop(child.wait());
            return Err(io_err("failed to pipe local bundler script to `node`", err));
        }
    }

    let output = child
        .wait_with_output()
        .map_err(|err| io_err("failed while waiting for local asset bundler (`node`)", err))?;
    drop(cfg_guard);

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(command_failed(
            "local asset bundler",
            if stderr.is_empty() {
                format!("exited with {}", output.status)
            } else {
                stderr
            },
        ));
    }

    serde_json::from_slice(&output.stdout).map_err(|err| {
        let raw = String::from_utf8_lossy(&output.stdout);
        MiresError::Build(format!(
            "failed to decode local bundler JSON output: {err} (stdout: `{}`)",
            raw.trim()
        ))
    })
}

fn rewrite_published_rust_artifacts(
    out_dir: &Path,
    published_js_artifacts: &[String],
    spec_to_out_rel: &BTreeMap<String, String>,
    rewritten_artifacts: &mut BTreeMap<String, (u64, Sha256Hex)>,
) -> Result<()> {
    for artifact_rel in published_js_artifacts {
        let full_path = join_posix_relative(out_dir, artifact_rel);
        if !full_path.is_file() {
            continue;
        }
        let rewrites: BTreeMap<String, String> = spec_to_out_rel
            .iter()
            .map(|(old_spec, target_out_rel)| {
                (
                    old_spec.clone(),
                    relative_import_specifier(artifact_rel, target_out_rel),
                )
            })
            .collect();
        let original = fs::read_to_string(&full_path).map_err(|err| {
            io_err(
                format!(
                    "failed to read published JS artifact `{}`",
                    full_path.display()
                ),
                err,
            )
        })?;
        let (updated, changed) = rewrite_esm_specifiers(&original, &rewrites);
        if changed {
            fs::write(&full_path, updated.as_bytes()).map_err(|err| {
                io_err(
                    format!(
                        "failed to write rewritten JS artifact `{}`",
                        full_path.display()
                    ),
                    err,
                )
            })?;
            let bytes = updated.len() as u64;
            let sha = mires_config::sha256_bytes(updated.as_bytes());
            rewritten_artifacts.insert(artifact_rel.clone(), (bytes, sha));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::TempDirGuard;

    #[test]
    fn esm_scanner_extracts_imports_reexports_dynamic_and_ignores_comments_strings_templates() {
        let js = r#"
// import { fake } from "./comment-line.mjs";
/* export * from "./comment-block.mjs";
   import("./comment-dyn.mjs"); */
const fake1 = "import { a } from './in-double-string.mjs'";
const fake2 = 'export { b } from "./in-single-string.mjs"';
const fake3 = `import { c } from "./in-template.mjs"`;
const re = /import "in-regex.mjs"/g;
const obj = { import(x) { return x; } };
obj.import("./member-call.mjs");
export const from = "./not-a-reexport.mjs";

import "./side-effect.mjs";
import React, { useState, from as fromAlias } from "react";
import * as ns from './ns-local.mjs';
export { Foo, default as Bar } from "./reexport-named.mjs";
export * from "./reexport-star.mjs";
export * as utilNs from "./reexport-ns.mjs";
const meta = import.meta.url;
async function load() {
  const m1 = await import("./dynamic-one.mjs");
  const m2 = await import(/* webpackChunkName: "x" */ "./dynamic-attr.mjs", { with: { type: "json" } });
  const m3 = `${await import("./dynamic-in-tpl.mjs")}`;
  const nonStatic = await import("./prefix-" + name);
  return [m1, m2, m3, nonStatic, meta, React, useState, fromAlias, ns, fake1, fake2, fake3, re, obj];
}
"#;
        let specs: Vec<(String, EsmSpecifierKind)> = extract_esm_specifiers(js)
            .into_iter()
            .map(|s| (s.specifier, s.kind))
            .collect();
        assert_eq!(
            specs,
            vec![
                (
                    "./side-effect.mjs".to_owned(),
                    EsmSpecifierKind::StaticImport
                ),
                ("react".to_owned(), EsmSpecifierKind::StaticImport),
                ("./ns-local.mjs".to_owned(), EsmSpecifierKind::StaticImport),
                (
                    "./reexport-named.mjs".to_owned(),
                    EsmSpecifierKind::StaticReexport
                ),
                (
                    "./reexport-star.mjs".to_owned(),
                    EsmSpecifierKind::StaticReexport
                ),
                (
                    "./reexport-ns.mjs".to_owned(),
                    EsmSpecifierKind::StaticReexport
                ),
                (
                    "./dynamic-one.mjs".to_owned(),
                    EsmSpecifierKind::DynamicImport
                ),
                (
                    "./dynamic-attr.mjs".to_owned(),
                    EsmSpecifierKind::DynamicImport
                ),
                (
                    "./dynamic-in-tpl.mjs".to_owned(),
                    EsmSpecifierKind::DynamicImport
                ),
            ]
        );
    }

    #[test]
    fn rewrites_only_import_export_specifiers_and_preserves_line_count() {
        let js = "\
\"use client\";
const label = \"./src/button.tsx\";
// import { Button } from \"./src/button.tsx\";
import { Button } from \"./src/button.tsx\";
export { Button as Btn } from './src/button.tsx';
export async function lazy() { return import(\"./src/button.tsx\"); }
//# sourceMappingURL=demo.mjs.map
";
        let rewrites = BTreeMap::from([(
            "./src/button.tsx".to_owned(),
            "./_mires_local/button.mjs".to_owned(),
        )]);
        let (rewritten, changed) = rewrite_esm_specifiers(js, &rewrites);
        assert!(changed);
        assert_eq!(
            js.lines().count(),
            rewritten.lines().count(),
            "line count must be preserved for source maps"
        );
        assert!(rewritten.starts_with("\"use client\";\n"));
        assert!(rewritten.contains("const label = \"./src/button.tsx\";"));
        assert!(rewritten.contains("// import { Button } from \"./src/button.tsx\";"));
        assert!(rewritten.contains("import { Button } from \"./_mires_local/button.mjs\";"));
        assert!(rewritten.contains("export { Button as Btn } from './_mires_local/button.mjs';"));
        assert!(rewritten.contains("return import(\"./_mires_local/button.mjs\");"));
        assert!(rewritten.ends_with("//# sourceMappingURL=demo.mjs.map\n"));
    }

    #[test]
    fn detects_top_level_js_exports_and_ignores_comments_or_strings() {
        assert!(!has_any_js_export(
            "// export function fake() {}\nconst x = \"export const y = 1;\";\nobj.export = 1;\n"
        ));
        assert!(!has_any_js_export("function internal() { return 1; }\n"));
        assert!(has_any_js_export("export function greet() {}\n"));
        assert!(has_any_js_export("export default class App {}\n"));
        assert!(has_any_js_export("const a = 1; export { a };\n"));
        assert!(has_any_js_export("export * from \"./sub.mjs\";\n"));
    }

    #[test]
    fn pure_rust_esm_walker_walks_multi_hop_plain_graph_and_rejects_missing_or_escape() {
        let dir =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-esm-walk").unwrap();
        let proj = dir.path().join("proj");
        let sub = proj.join("sub");
        fs::create_dir_all(&sub).unwrap();

        fs::write(
            proj.join("a.mjs"),
            "import { b } from \"./sub/b.mjs\";\nimport \"clsx\";\nexport const a = b;\n",
        )
        .unwrap();
        fs::write(
            sub.join("b.mjs"),
            "import { c } from \"../c.js\";\nimport \"tailwind-merge\";\nexport const b = c;\n",
        )
        .unwrap();
        fs::write(proj.join("c.js"), "export const c = 42;\n").unwrap();

        let allowed = vec![canonicalize_clean(&proj)];
        let walk = walk_plain_esm_graph(
            &proj.join("a.mjs"),
            &proj,
            "demo.mjs -> ./a.mjs",
            &allowed,
            &allowed,
            &BTreeSet::new(),
            None,
            &BTreeSet::new(),
        )
        .unwrap();

        let PlainGraphWalk::Plain {
            files,
            external_imports,
            ..
        } = walk
        else {
            panic!("expected plain ESM walk result");
        };
        assert_eq!(
            files.keys().cloned().collect::<Vec<_>>(),
            vec!["a.mjs", "c.js", "sub/b.mjs"]
        );
        assert_eq!(
            external_imports,
            BTreeSet::from(["clsx".to_owned(), "tailwind-merge".to_owned()])
        );

        // Missing target fails closed with import chain.
        fs::write(
            proj.join("broken.mjs"),
            "import { nope } from \"./does_not_exist.mjs\";\nexport { nope };\n",
        )
        .unwrap();
        let miss_err = walk_plain_esm_graph(
            &proj.join("broken.mjs"),
            &proj,
            "demo.mjs -> ./broken.mjs",
            &allowed,
            &allowed,
            &BTreeSet::new(),
            None,
            &BTreeSet::new(),
        )
        .expect_err("missing target must fail closed")
        .to_string();
        assert!(miss_err.contains("./does_not_exist.mjs"), "{miss_err}");
        assert!(miss_err.contains("./broken.mjs"), "{miss_err}");

        // Escaping `../` outside allowed root fails closed.
        fs::write(dir.path().join("secret.mjs"), "export const s = 1;\n").unwrap();
        fs::write(
            proj.join("escape.mjs"),
            "import { s } from \"../secret.mjs\";\nexport { s };\n",
        )
        .unwrap();
        let esc_err = walk_plain_esm_graph(
            &proj.join("escape.mjs"),
            &proj,
            "demo.mjs -> ./escape.mjs",
            &allowed,
            &allowed,
            &BTreeSet::new(),
            None,
            &BTreeSet::new(),
        )
        .expect_err("escaping ../ must fail closed")
        .to_string();
        assert!(esc_err.contains("escapes"), "{esc_err}");

        // Transitive `.ts` import promotes the entrypoint to NeedsBundler.
        fs::write(proj.join("cn.ts"), "export const cn = (s: string) => s;\n").unwrap();
        fs::write(
            proj.join("mixed.mjs"),
            "import { cn } from \"./cn.ts\";\nexport { cn };\n",
        )
        .unwrap();
        let mixed = walk_plain_esm_graph(
            &proj.join("mixed.mjs"),
            &proj,
            "demo.mjs -> ./mixed.mjs",
            &allowed,
            &allowed,
            &BTreeSet::new(),
            None,
            &BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(mixed, PlainGraphWalk::NeedsBundler);
    }

    #[test]
    fn discovers_vite_tsconfig_app_json_references_and_resolves_alias() {
        let dir =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-tsconfig").unwrap();
        let src = dir.path().join("src").join("components");
        fs::create_dir_all(&src).unwrap();
        fs::write(
            src.join("button.tsx"),
            "export const Button = () => null;\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("tsconfig.json"),
            r#"{
              // Vite root tsconfig with empty files array
              "files": [],
              "references": [
                { "path": "./tsconfig.app.json" },
                { "path": "./tsconfig.node.json" },
              ]
            }"#,
        )
        .unwrap();
        fs::write(
            dir.path().join("tsconfig.app.json"),
            r#"{
              "compilerOptions": {
                /* Path alias */
                "baseUrl": ".",
                "paths": {
                  "@/*": ["./src/*"],
                }
              }
            }"#,
        )
        .unwrap();

        let ts = discover_tsconfig(&[dir.path().to_path_buf()])
            .expect("should resolve referenced tsconfig.app.json");
        assert!(ts.config_path.ends_with("tsconfig.app.json"));
        let allowed = vec![canonicalize_clean(dir.path())];
        let resolved = ts
            .resolve_alias("@/components/button", &allowed, &allowed, &BTreeSet::new())
            .expect("alias should match")
            .expect("target should resolve");
        assert_eq!(resolved, canonicalize_clean(&src.join("button.tsx")));
    }

    #[test]
    fn streaming_cursor_handles_bom_shebang_regex_vs_division_nested_templates_and_asi_exports() {
        let js = "\u{feff}#!/usr/bin/env node\n\
// import './commented.mjs';\n\
/* export * from './block-commented.mjs'; */\n\
const div1 = x++ / 2 / import(\"./after-div-dyn.mjs\");\n\
const re1 = return_val ? /import \"in-regex\"\\/[a/b]/gi : /x/;\n\
const nested = `outer ${`inner ${await import(\"./nested-tpl-dyn.mjs\")} ${\"'\" + `deep`}`} tail`;\n\
export { localOnly }\n\
import \"./after-asi-export.mjs\";\n\
export type { Foo } from \"./types.mjs\";\n\
export * as \"quoted-ns\" from './quoted-ns.mjs';\n\
";
        let summary = scan_esm_module(js);
        assert!(summary.has_any_export);
        let specs: Vec<(String, EsmSpecifierKind)> = summary
            .specifiers
            .iter()
            .map(|s| (s.specifier.clone(), s.kind))
            .collect();
        assert_eq!(
            specs,
            vec![
                (
                    "./after-div-dyn.mjs".to_owned(),
                    EsmSpecifierKind::DynamicImport
                ),
                (
                    "./nested-tpl-dyn.mjs".to_owned(),
                    EsmSpecifierKind::DynamicImport
                ),
                (
                    "./after-asi-export.mjs".to_owned(),
                    EsmSpecifierKind::StaticImport
                ),
                ("./types.mjs".to_owned(), EsmSpecifierKind::StaticReexport),
                (
                    "./quoted-ns.mjs".to_owned(),
                    EsmSpecifierKind::StaticReexport
                ),
            ]
        );
        assert_eq!(extract_esm_specifiers(js), summary.specifiers);
        assert!(has_any_js_export(js));

        let no_exports = "\u{feff}#!/usr/bin/env node\nimport \"./only-import.mjs\";\nconst re = /export default 1/g;\n";
        let summary_no_exp = scan_esm_module(no_exports);
        assert!(!summary_no_exp.has_any_export);
        assert!(!has_any_js_export(no_exports));
        assert_eq!(summary_no_exp.specifiers.len(), 1);
        assert_eq!(summary_no_exp.specifiers[0].specifier, "./only-import.mjs");
    }

    #[test]
    fn extract_esm_exports_handles_semicolon_free_declarations_and_dynamic_imports() {
        let js = "\
export const a = 1
export const b = () => 2
export let c = \"hi\"
const internal = 10, helper = 20
export const d = import(\"./lazy.mjs\")
export const e = import.meta.url
export const f = obj.export
import { something } from \"./other.mjs\"
export const g = 3, h = { export: 1, import: 2 }
export var i = () => {
  const inner = 1
  return inner
}
export default 42
export function fnAfterDefault() {}
";
        let summary = extract_esm_exports(js);
        assert!(summary.has_default);
        let expected: BTreeSet<String> = [
            "a",
            "b",
            "c",
            "d",
            "e",
            "f",
            "g",
            "h",
            "i",
            "fnAfterDefault",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert_eq!(summary.names, expected);
    }

    #[cfg(unix)]
    #[test]
    fn discover_local_use_client_specifiers_terminates_on_symlink_cycle() {
        use std::os::unix::fs::symlink;

        let dir = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-symlink-cycle")
            .unwrap();
        let crate_dir = dir.path();
        let src_dir = crate_dir.join("src");
        let nested_dir = src_dir.join("nested");
        let out_dir = crate_dir.join("dist");
        fs::create_dir_all(&nested_dir).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        fs::write(
            src_dir.join("client_box.tsx"),
            "\"use client\";\nexport const Box = () => null;\n",
        )
        .unwrap();
        // Self-cycle and ancestor-cycle symlinks with empty dirs inside.
        symlink(crate_dir, nested_dir.join("loop_to_root")).unwrap();
        symlink(&nested_dir, nested_dir.join("loop_to_self")).unwrap();

        let (specifiers, _dirs) =
            discover_local_use_client_specifiers(crate_dir, None, crate_dir, &out_dir);
        assert!(
            specifiers.contains("./client_box.tsx"),
            "must discover client_box.tsx without hanging on symlink cycles: {specifiers:?}"
        );
        assert!(specifiers.contains("./client_box"));
    }

    #[test]
    fn tsconfig_paths_catchall_and_types_mapping_allow_real_bare_npm_packages() {
        let dir =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-tsconfig-real-pkg")
                .unwrap();
        let src = dir.path().join("src");
        let types_react = dir.path().join("node_modules").join("@types").join("react");
        let real_pkg = dir.path().join("node_modules").join("my-real-pkg");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&types_react).unwrap();
        fs::create_dir_all(&real_pkg).unwrap();

        fs::write(src.join("local.ts"), "export const ok = true;\n").unwrap();
        fs::write(
            types_react.join("index.d.ts"),
            "export declare const x: number;\n",
        )
        .unwrap();
        fs::write(real_pkg.join("index.js"), "export const real = 1;\n").unwrap();
        fs::write(
            dir.path().join("tsconfig.json"),
            r#"{
              "compilerOptions": {
                "baseUrl": ".",
                "paths": {
                  "*": ["./src/types/*"],
                  "react": ["./node_modules/@types/react"],
                  "my-real-pkg": ["./types/missing-shim"],
                  "@/*": ["./src/*"]
                }
              }
            }"#,
        )
        .unwrap();

        let ts = discover_tsconfig(&[dir.path().to_path_buf()]).expect("load tsconfig");
        let allowed = vec![canonicalize_clean(dir.path())];
        let empty = BTreeSet::new();

        // Catch-all `*` must not reject bare npm imports like `clsx`.
        assert!(ts
            .resolve_alias("clsx", &allowed, &allowed, &empty)
            .is_none());
        // `"react": ["./node_modules/@types/react"]` must not reject or bundle `react`.
        assert!(ts
            .resolve_alias("react", &allowed, &allowed, &empty)
            .is_none());
        // Installed npm package in `node_modules` must not be rejected as a missing path alias.
        assert!(ts
            .resolve_alias("my-real-pkg", &allowed, &allowed, &empty)
            .is_none());
        // Genuine local alias `@/local` still resolves.
        let resolved = ts
            .resolve_alias("@/local", &allowed, &allowed, &empty)
            .expect("alias matches")
            .expect("target exists");
        assert_eq!(resolved, canonicalize_clean(&src.join("local.ts")));
        // Missing explicit alias `@/missing` still fails closed.
        assert!(ts
            .resolve_alias("@/missing", &allowed, &allowed, &empty)
            .expect("alias matches")
            .is_err());
    }

    #[test]
    fn join_posix_helpers_push_native_components_without_mixed_separators() {
        let base = Path::new("base_dir").join("nested");
        let joined_rel = join_posix_relative(&base, "sub/dir/helper.mjs");
        assert_eq!(
            joined_rel,
            Path::new("base_dir")
                .join("nested")
                .join("sub")
                .join("dir")
                .join("helper.mjs")
        );

        let joined_parent = join_posix_relative(&base, "../sibling/util.mjs");
        assert_eq!(
            joined_parent,
            Path::new("base_dir").join("sibling").join("util.mjs")
        );

        let dot_base = Path::new(".").join("dist");
        let joined_seg = join_posix_segments(&dot_base, "demo.parts/p_00.mjs");
        assert_eq!(
            joined_seg.strip_prefix(&dot_base).unwrap(),
            Path::new("demo.parts").join("p_00.mjs")
        );
    }

    #[test]
    fn extract_esm_bindings_and_exports_covers_named_default_destructuring_and_reexports() {
        let importer = concat!(
            "import defA, { alpha, beta as b, default as d } from \"./a.mjs\";\n",
            "import * as ns from \"./ns.cjs\";\n",
            "export { gamma as g } from \"./c.mjs\";\n",
            "export * from \"./star.mjs\";\n",
        );
        let bindings = extract_esm_import_bindings(importer);
        assert_eq!(bindings.len(), 4);
        assert_eq!(bindings[0].specifier, "./a.mjs");
        assert!(bindings[0].has_default);
        assert_eq!(
            bindings[0].named,
            BTreeSet::from(["alpha".to_owned(), "beta".to_owned()])
        );
        assert_eq!(bindings[1].specifier, "./ns.cjs");
        assert!(bindings[1].has_namespace);
        assert_eq!(bindings[2].specifier, "./c.mjs");
        assert_eq!(bindings[2].named, BTreeSet::from(["gamma".to_owned()]));
        assert_eq!(bindings[3].specifier, "./star.mjs");
        assert!(bindings[3].has_namespace);

        let exporter = concat!(
            "export default function Main() {}\n",
            "export async function* genFn() {}\n",
            "export class Widget {}\n",
            "export const { foo, bar: baz = 1, ...rest } = obj, [first, , third] = arr, plain = fn(1, 2);\n",
            "export { localA as renamedA, keptB };\n",
            "export * as subNs from \"./sub.mjs\";\n",
            "export * from \"./re.mjs\";\n",
        );
        let summary = extract_esm_exports(exporter);
        assert!(summary.has_default);
        for expected in [
            "genFn", "Widget", "foo", "baz", "rest", "first", "third", "plain", "renamedA",
            "keptB", "subNs",
        ] {
            assert!(
                summary.names.contains(expected),
                "missing export `{expected}` in {:?}",
                summary.names
            );
        }
        assert!(!summary.names.contains("bar"));
        assert!(!summary.names.contains("localA"));
        assert_eq!(summary.star_reexports, vec!["./re.mjs".to_owned()]);
    }

    #[test]
    fn alloc_unique_hashed_entry_name_loops_past_collisions() {
        let first = alloc_unique_hashed_entry_name("util", "a/util.mjs", &BTreeSet::new());
        let used = BTreeSet::from([first.clone()]);
        let second = alloc_unique_hashed_entry_name("util", "a/util.mjs", &used);
        assert_ne!(first, second);
        assert!(second.starts_with("util-"));

        let used2 = BTreeSet::from([first, second.clone()]);
        let third = alloc_unique_hashed_entry_name("util", "a/util.mjs", &used2);
        assert_ne!(third, second);
        assert!(!used2.contains(&third));
    }

    #[test]
    fn assign_entry_names_uses_machine_independent_root_relative_hashes() {
        let root_a = PathBuf::from("/machine-alpha/work/repo");
        let root_b = PathBuf::from("/home/ci-runner/checkout/repo");

        let make_entries = |root: &Path| {
            vec![
                DiscoveredLocalEntry {
                    raw_specifier: "./a/util.ts".to_owned(),
                    source_path: root.join("src").join("a").join("util.ts"),
                    logical_path: root.join("src").join("a").join("util.ts"),
                    base_dir: root.to_path_buf(),
                    force_bundle: true,
                    importers: vec!["demo.mjs".to_owned()],
                },
                DiscoveredLocalEntry {
                    raw_specifier: "./b/util.ts".to_owned(),
                    source_path: root.join("src").join("b").join("util.ts"),
                    logical_path: root.join("src").join("b").join("util.ts"),
                    base_dir: root.to_path_buf(),
                    force_bundle: true,
                    importers: vec!["demo.mjs".to_owned()],
                },
            ]
        };

        let entries_a = make_entries(&root_a);
        let entries_b = make_entries(&root_b);
        let names_a = assign_entry_names(&entries_a, std::slice::from_ref(&root_a));
        let names_b = assign_entry_names(&entries_b, std::slice::from_ref(&root_b));

        assert_eq!(
            names_a[&root_a.join("src").join("a").join("util.ts")],
            names_b[&root_b.join("src").join("a").join("util.ts")],
            "colliding helper hashes must be identical across checkout directories"
        );
        assert_eq!(
            names_a[&root_a.join("src").join("b").join("util.ts")],
            names_b[&root_b.join("src").join("b").join("util.ts")],
            "colliding helper hashes must be identical across checkout directories"
        );
        assert_ne!(
            names_a[&root_a.join("src").join("a").join("util.ts")],
            names_a[&root_a.join("src").join("b").join("util.ts")],
        );
    }

    #[test]
    fn tsconfig_sibling_workspace_alias_falls_back_to_installed_npm_package() {
        let dir = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-sibling-alias")
            .unwrap();
        let pkg_app = dir.path().join("app");
        let sibling_ui = dir.path().join("ui").join("src");
        let installed_ui = pkg_app.join("node_modules").join("@acme").join("ui");
        fs::create_dir_all(&pkg_app).unwrap();
        fs::create_dir_all(&sibling_ui).unwrap();
        fs::create_dir_all(&installed_ui).unwrap();

        fs::write(sibling_ui.join("index.ts"), "export const Btn = 1;\n").unwrap();
        fs::write(
            installed_ui.join("package.json"),
            r#"{"name":"@acme/ui","main":"index.js"}"#,
        )
        .unwrap();
        fs::write(installed_ui.join("index.js"), "export const Btn = 1;\n").unwrap();
        fs::write(
            pkg_app.join("tsconfig.json"),
            r#"{
              "compilerOptions": {
                "paths": {
                  "@acme/ui": ["../ui/src/index.ts"],
                  "@acme/uninstalled": ["../ui/src/index.ts"]
                }
              }
            }"#,
        )
        .unwrap();

        let ts = discover_tsconfig(std::slice::from_ref(&pkg_app)).expect("load tsconfig");
        let allowed = vec![canonicalize_clean(&pkg_app)];
        let empty = BTreeSet::new();

        // Installed `@acme/ui` falls back to bare external npm package instead of failing boundary check.
        assert!(
            ts.resolve_alias("@acme/ui", &allowed, &allowed, &empty)
                .is_none(),
            "installed sibling workspace package must remain bare external import"
        );
        // Uninstalled & undeclared `@acme/uninstalled` still fails closed with boundary error.
        let err = ts
            .resolve_alias("@acme/uninstalled", &allowed, &allowed, &empty)
            .expect("alias matches")
            .expect_err("uninstalled escaping alias must fail closed")
            .to_string();
        assert!(err.contains("escapes"), "{err}");

        // Declared (even when NOT installed in `node_modules`) sibling alias stays external,
        // both when outside `allowed_roots` AND when sharing one Cargo workspace root!
        let declared = BTreeSet::from(["@acme/uninstalled".to_owned()]);
        assert!(
            ts.resolve_alias("@acme/uninstalled", &allowed, &allowed, &declared)
                .is_none(),
            "declared sibling package outside allowed_roots must stay bare external"
        );
        let shared_ws_allowed = vec![canonicalize_clean(&pkg_app), canonicalize_clean(dir.path())];
        let own_pkg_dirs = vec![canonicalize_clean(&pkg_app)];
        assert!(
            ts.resolve_alias("@acme/uninstalled", &shared_ws_allowed, &own_pkg_dirs, &declared)
                .is_none(),
            "declared sibling package inside shared Cargo workspace must stay bare external (not inlined)"
        );
    }

    #[test]
    fn discover_local_use_client_specifiers_finds_relative_and_tsconfig_aliases() {
        let dir =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-local-uc").unwrap();
        let src = dir.path().join("src");
        let stores = src.join("stores");
        fs::create_dir_all(&stores).unwrap();
        fs::write(
            dir.path().join("tsconfig.json"),
            r#"{"compilerOptions": {"paths": {"@/*": ["./src/*"]}}}"#,
        )
        .unwrap();
        fs::write(
            stores.join("auth.tsx"),
            "// comment\n\"use client\";\nexport function useAuth() { return true; }\n",
        )
        .unwrap();
        fs::write(
            stores.join("server_util.ts"),
            "export function add(a: number, b: number) { return a + b; }\n",
        )
        .unwrap();

        let (specs, dirs) = discover_local_use_client_specifiers(
            dir.path(),
            None,
            dir.path(),
            &dir.path().join("dist"),
        );
        assert!(!dirs.is_empty());
        assert!(specs.contains("./src/stores/auth.tsx"), "{specs:?}");
        assert!(specs.contains("./stores/auth"), "{specs:?}");
        assert!(specs.contains("@/stores/auth"), "{specs:?}");
        assert!(specs.contains("@/stores/auth.tsx"), "{specs:?}");
        assert!(
            !specs.iter().any(|s| s.contains("server_util")),
            "non-client module must not be tainted: {specs:?}"
        );
    }

    #[test]
    fn outside_crate_use_client_toggle_is_discovered_and_tracked_in_non_npm_deps() {
        let dir =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-outside-uc").unwrap();
        let app_root = dir.path().join("app");
        let crate_dir = app_root.join("rust");
        let app_src = app_root.join("src");
        let out_dir = crate_dir.join("dist");
        fs::create_dir_all(crate_dir.join("src")).unwrap();
        fs::create_dir_all(&app_src).unwrap();
        fs::create_dir_all(&out_dir).unwrap();
        fs::write(
            app_root.join("package.json"),
            r#"{"name":"web-app","private":true}"#,
        )
        .unwrap();
        fs::write(
            app_root.join("tsconfig.json"),
            r#"{"compilerOptions":{"paths":{"@/*":["./src/*"]}}}"#,
        )
        .unwrap();
        let helper_path = app_src.join("helper.ts");
        fs::write(&helper_path, "export const val = 1;\n").unwrap();

        // Initially no `"use client"` -> empty specifiers.
        let (specs_before, _) =
            discover_local_use_client_specifiers(&crate_dir, None, &crate_dir, &out_dir);
        assert!(!specs_before.contains("@/helper"), "{specs_before:?}");

        // Non-npm local asset publish records `app/src/helper.ts` in `source_dep_files`.
        let mut primary_art = mires_config::Artifact::new(mires_config::ArtifactKind::Program, b"");
        primary_art.imports.insert("@/helper".to_owned(), None);
        let doc = ArtifactManifest {
            schema: mires_config::ARTIFACT_SCHEMA,
            object_format: 1,
            jir_schema: 1,
            semantic_policy: "default".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::new(),
            artifacts: BTreeMap::from([("demo.mjs".to_owned(), primary_art)]),
            react: None,
        };
        let outcome = publish_local_assets(&LocalAssetsPlan {
            out_dir: &out_dir,
            manifest_dir: &crate_dir,
            js_dir: None,
            workspace_root: &crate_dir,
            npm_config: None,
            doc: &doc,
            primary_raw_name: Some("demo.mjs"),
            primary_out_name: "demo.mjs",
            rewrite_parts_from: None,
            out_parts_name: "demo.parts",
            known_emitted: &BTreeSet::from(["demo.mjs".to_owned()]),
        })
        .expect("non-npm local assets publish");
        assert!(
            outcome
                .source_dep_files
                .contains(&canonicalize_clean(&helper_path)),
            "outside-crate helper must be tracked in dep_files: {:?}",
            outcome.source_dep_files
        );

        // User edits `app/src/helper.ts` outside the crate to add `"use client";`.
        fs::write(&helper_path, "\"use client\";\nexport const val = 1;\n").unwrap();
        let (specs_after, _) =
            discover_local_use_client_specifiers(&crate_dir, None, &crate_dir, &out_dir);
        assert!(specs_after.contains("@/helper"), "{specs_after:?}");
        assert!(specs_after.contains("../src/helper.ts"), "{specs_after:?}");
    }

    #[test]
    fn tsconfig_supports_extends_array_and_baseurl_only_resolution() {
        let dir = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-tsconfig-ext-bu")
            .unwrap();
        let root = dir.path();
        let src = root.join("src");
        let util_dir = src.join("util");
        let shared_dir = src.join("shared");
        let cfg_dir = root.join("configs");
        fs::create_dir_all(&util_dir).unwrap();
        fs::create_dir_all(&shared_dir).unwrap();
        fs::create_dir_all(&cfg_dir).unwrap();

        let format_ts = util_dir.join("format.ts");
        let math_ts = shared_dir.join("math.ts");
        fs::write(&format_ts, "export const fmt = (s: string) => s;\n").unwrap();
        fs::write(
            &math_ts,
            "export const add = (a: number, b: number) => a + b;\n",
        )
        .unwrap();

        fs::write(
            cfg_dir.join("base1.json"),
            r#"{"compilerOptions":{"baseUrl":"../src","paths":{"@shared/*":["./shared/*"]}}}"#,
        )
        .unwrap();
        fs::write(
            cfg_dir.join("base2.json"),
            r#"{"compilerOptions":{"strict":true}}"#,
        )
        .unwrap();
        fs::write(
            root.join("tsconfig.json"),
            r#"{"extends":["./configs/base1.json","./configs/base2.json"]}"#,
        )
        .unwrap();

        let ts = discover_tsconfig(&[root.to_path_buf()]).expect("load array-extends tsconfig");
        let allowed = vec![canonicalize_clean(root)];
        let empty = BTreeSet::new();

        // `paths` from `base1.json` survives even when `base2.json` has no `paths`/`baseUrl`.
        let shared_resolved = ts
            .resolve_alias("@shared/math", &allowed, &allowed, &empty)
            .expect("alias matches")
            .expect("target exists");
        assert_eq!(shared_resolved, canonicalize_clean(&math_ts));

        // `baseUrl`-only import (`util/format`, even though `util` is a Node builtin module name)
        // resolves cleanly to `src/util/format.ts`, while bare `util` / `clsx` stay external.
        let base_url_resolved = ts
            .resolve_alias("util/format", &allowed, &allowed, &empty)
            .expect("baseUrl target exists")
            .expect("within roots");
        assert_eq!(base_url_resolved, canonicalize_clean(&format_ts));
        assert!(ts
            .resolve_alias("util", &allowed, &allowed, &empty)
            .is_none());
        assert!(ts
            .resolve_alias("clsx", &allowed, &allowed, &empty)
            .is_none());
    }

    #[test]
    fn discover_local_use_client_specifiers_scans_past_4096_js_files() {
        let dir = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-large-repo-uc")
            .unwrap();
        let root = dir.path();
        let src = root.join("src");
        let out_dir = root.join("dist");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&out_dir).unwrap();
        fs::write(
            root.join("tsconfig.json"),
            r#"{"compilerOptions":{"paths":{"@/*":["./src/*"]}}}"#,
        )
        .unwrap();

        // Create 4,200 plain `.js` files lexicographically before `zzz_client.tsx` to prove
        // large repos are never silently truncated at 4,096 files.
        for batch in 0..42 {
            let batch_dir = src.join(format!("b_{batch:02}"));
            fs::create_dir_all(&batch_dir).unwrap();
            for idx in 0..100 {
                fs::write(
                    batch_dir.join(format!("f_{idx:03}.js")),
                    "export const x = 1;\n",
                )
                .unwrap();
            }
        }
        fs::write(
            src.join("zzz_client.tsx"),
            "\"use client\";\nexport const Panel = () => null;\n",
        )
        .unwrap();

        let (specs, _) = discover_local_use_client_specifiers(root, None, root, &out_dir);
        assert!(
            specs.contains("./zzz_client.tsx") && specs.contains("@/zzz_client"),
            "must discover zzz_client.tsx past 4,096 files: {specs:?}"
        );
    }

    #[test]
    fn no_sub_template_dynamic_import_is_extracted_walked_and_verified() {
        let dir = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-tpl-dyn-import")
            .unwrap();
        let root = dir.path();
        let src = root.join("src");
        fs::create_dir_all(&src).unwrap();
        let helper = src.join("helper.mjs");
        let child = src.join("child.mjs");
        fs::write(
            &helper,
            "const { data } = await import(`./child.mjs`);\nexport const run = (s) => s + data;\n",
        )
        .unwrap();
        fs::write(&child, "export const data = 41;\n").unwrap();

        let specs = extract_esm_specifiers(&fs::read_to_string(&helper).unwrap());
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].specifier, "./child.mjs");
        assert_eq!(specs[0].kind, EsmSpecifierKind::DynamicImport);

        let allowed = vec![canonicalize_clean(root)];
        let walked = walk_plain_esm_graph(
            &helper,
            &src,
            "./helper.mjs",
            &allowed,
            &allowed,
            &BTreeSet::new(),
            None,
            &BTreeSet::new(),
        )
        .expect("walk plain graph");
        match walked {
            PlainGraphWalk::Plain { files, .. } => {
                assert!(files.contains_key("helper.mjs"), "{files:?}");
                assert!(files.contains_key("child.mjs"), "{files:?}");
            }
            PlainGraphWalk::NeedsBundler => {
                panic!("expected Plain walk for static template import")
            }
        }

        // Interpolated dynamic import template must NOT be silently ignored as plain.
        let interp = src.join("interp.mjs");
        fs::write(
            &interp,
            "export const load = (k) => import(`./${k}.mjs`);\n",
        )
        .unwrap();
        assert!(has_non_literal_dynamic_import(
            &fs::read_to_string(&interp).unwrap()
        ));
        let walked_interp = walk_plain_esm_graph(
            &interp,
            &src,
            "./interp.mjs",
            &allowed,
            &allowed,
            &BTreeSet::new(),
            None,
            &BTreeSet::new(),
        )
        .expect("walk interp graph");
        assert_eq!(walked_interp, PlainGraphWalk::NeedsBundler);
    }

    #[test]
    fn standalone_css_json_and_default_cjs_copy_without_bundler() {
        let dir =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-plain-static").unwrap();
        let root = dir.path();
        let src = root.join("src");
        let out_dir = root.join("dist");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        fs::write(src.join("styles.css"), ".btn { color: red; }\n").unwrap();
        fs::write(src.join("data.json"), "{\"ok\": true}\n").unwrap();
        fs::write(src.join("helper.cjs"), "module.exports = { v: 1 };\n").unwrap();
        fs::write(
            out_dir.join("app.mjs"),
            "import \"./src/styles.css\";\nimport data from \"./src/data.json\";\nimport helper from \"./src/helper.cjs\";\nexport const run = () => Boolean(data && helper);\n",
        )
        .unwrap();

        let art = mires_config::Artifact {
            kind: mires_config::ArtifactKind::Program,
            bytes: fs::metadata(out_dir.join("app.mjs")).unwrap().len(),
            sha256: mires_config::Sha256Hex::parse(&"0".repeat(64)).unwrap(),
            imports: BTreeMap::from([
                ("./src/styles.css".to_owned(), None),
                ("./src/data.json".to_owned(), None),
                ("./src/helper.cjs".to_owned(), None),
            ]),
            source_map: None,
            declarations: None,
            items: BTreeSet::new(),
            exports: BTreeSet::from(["run".to_owned()]),
            runtime: None,
        };
        let doc = mires_config::ArtifactManifest {
            schema: mires_config::ARTIFACT_SCHEMA,
            object_format: 1,
            jir_schema: 1,
            semantic_policy: "default".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::new(),
            artifacts: BTreeMap::from([("app.mjs".to_owned(), art)]),
            react: None,
        };
        let npm_cfg = ResolvedNpmConfig::default();
        let known = BTreeSet::from(["app.mjs".to_owned()]);
        let outcome = publish_local_assets(&LocalAssetsPlan {
            out_dir: &out_dir,
            manifest_dir: root,
            js_dir: None,
            workspace_root: root,
            npm_config: Some(&npm_cfg),
            doc: &doc,
            primary_raw_name: Some("app.mjs"),
            primary_out_name: "app.mjs",
            rewrite_parts_from: None,
            out_parts_name: "parts",
            known_emitted: &known,
        })
        .expect("standalone css/json/default-cjs must publish without esbuild or rolldown");

        assert!(out_dir.join("src").join("styles.css").is_file());
        assert!(out_dir.join("src").join("helper.cjs").is_file());
        let json_facade = out_dir
            .join(LOCAL_BUNDLE_SUBDIR)
            .join("src")
            .join("data.json.mjs");
        assert!(
            json_facade.is_file(),
            "bare JSON import without `with {{ type: \"json\" }}` must emit a portable `.mjs` facade"
        );
        let facade_src = fs::read_to_string(&json_facade).unwrap();
        assert_eq!(
            facade_src,
            "export default JSON.parse(\"{\\\"ok\\\": true}\");\n"
        );
        let rewritten_app = fs::read_to_string(out_dir.join("app.mjs")).unwrap();
        assert!(
            rewritten_app.contains("./_mires_local/src/data.json.mjs"),
            "app.mjs must be rewritten to import the JSON facade: {rewritten_app}"
        );
        assert_eq!(outcome.css_files, vec!["src/styles.css".to_owned()]);
    }

    #[test]
    fn named_cjs_export_and_cjs_dynamic_import_publish_without_bundler() {
        let dir = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-cjs-no-bundler")
            .unwrap();
        let root = dir.path();
        let src = root.join("src");
        let out_dir = root.join("dist");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        fs::write(
            src.join("named.cjs"),
            "exports.formatWidget = (name) => name + 41;\n",
        )
        .unwrap();
        fs::write(
            src.join("dyn.cjs"),
            "module.exports = async (name) => { const { data } = await import(\"./child.mjs\"); return name + data; };\n",
        )
        .unwrap();
        fs::write(src.join("child.mjs"), "export const data = 41;\n").unwrap();
        fs::write(
            out_dir.join("app.mjs"),
            concat!(
                "import { formatWidget } from \"./named.cjs\";\n",
                "import runDyn from \"./dyn.cjs\";\n",
                "export { formatWidget, runDyn };\n",
            ),
        )
        .unwrap();

        let art = mires_config::Artifact {
            kind: mires_config::ArtifactKind::Program,
            bytes: fs::metadata(out_dir.join("app.mjs")).unwrap().len(),
            sha256: mires_config::Sha256Hex::parse(&"0".repeat(64)).unwrap(),
            imports: BTreeMap::from([
                ("./named.cjs".to_owned(), None),
                ("./dyn.cjs".to_owned(), None),
            ]),
            source_map: None,
            declarations: None,
            items: BTreeSet::new(),
            exports: BTreeSet::from(["formatWidget".to_owned(), "runDyn".to_owned()]),
            runtime: None,
        };
        let doc = mires_config::ArtifactManifest {
            schema: mires_config::ARTIFACT_SCHEMA,
            object_format: 1,
            jir_schema: 1,
            semantic_policy: "default".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::new(),
            artifacts: BTreeMap::from([("app.mjs".to_owned(), art)]),
            react: None,
        };
        let npm_cfg = ResolvedNpmConfig::default();
        let known = BTreeSet::from(["app.mjs".to_owned()]);
        let outcome = publish_local_assets(&LocalAssetsPlan {
            out_dir: &out_dir,
            manifest_dir: root,
            js_dir: None,
            workspace_root: root,
            npm_config: Some(&npm_cfg),
            doc: &doc,
            primary_raw_name: Some("app.mjs"),
            primary_out_name: "app.mjs",
            rewrite_parts_from: None,
            out_parts_name: "parts",
            known_emitted: &known,
        })
        .expect("named .cjs export and CJS dynamic import must publish without esbuild/rolldown");

        // Named CJS export emits a pure-Rust ESM facade and rewrites app.mjs.
        let named_facade = out_dir.join(LOCAL_BUNDLE_SUBDIR).join("named.cjs.mjs");
        assert!(out_dir.join("named.cjs").is_file());
        assert!(named_facade.is_file());
        let facade_src = fs::read_to_string(&named_facade).unwrap();
        assert!(facade_src.contains("import __mires_cjs from \"../named.cjs\";"));
        assert!(facade_src.contains("export const { formatWidget } = __mires_cjs;"));
        let app_src = fs::read_to_string(out_dir.join("app.mjs")).unwrap();
        assert!(
            app_src.contains("./_mires_local/named.cjs.mjs"),
            "{app_src}"
        );

        // CJS dynamic `import("./child.mjs")` walks and copies `child.mjs`.
        assert!(out_dir.join("dyn.cjs").is_file());
        assert!(out_dir.join("child.mjs").is_file());

        // Emitted package executes cleanly in Node.js without any bundler!
        let copied_rels: Vec<String> = outcome
            .copied_outputs
            .iter()
            .map(|(_, rel, _)| rel.clone())
            .collect();
        let mut files = vec!["app.mjs".to_owned()];
        files.extend(copied_rels);
        fs::write(
            out_dir.join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "cjs-probe",
                "version": "0.1.0",
                "type": "module",
                "main": "./app.mjs",
                "files": files,
            }))
            .unwrap(),
        )
        .unwrap();
        super::super::verify::verify_npm_package_full(&out_dir, true)
            .expect("published CJS named + dynamic import package must pass full verification");
    }

    #[test]
    fn css_relative_url_assets_are_walked_and_copied_while_ignoring_data_and_external_urls() {
        let dir =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-css-urls").unwrap();
        let root = dir.path();
        let src = root.join("src");
        let img = src.join("img");
        let out_dir = root.join("dist");
        fs::create_dir_all(&img).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        fs::write(
            src.join("helper.mjs"),
            "import \"./style.css\";\nexport const ok = true;\n",
        )
        .unwrap();
        fs::write(
            src.join("style.css"),
            concat!(
                "/* background: url(\"./ignored-comment.svg\"); */\n",
                ".a { content: \"url('./ignored-string.svg')\"; background-image: url(\"./icon.svg\"); }\n",
                ".b { background: url('./img/bg.png?v=1#top'); }\n",
                ".c { background: url(data:image/svg+xml;base64,AAAA); }\n",
                ".d { background: url(https://cdn.example.com/a.png); }\n",
                ".e { clip-path: url(#clip); background: url(/root-abs.png); }\n",
            ),
        )
        .unwrap();
        fs::write(
            src.join("icon.svg"),
            "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>\n",
        )
        .unwrap();
        fs::write(img.join("bg.png"), b"PNGDATA").unwrap();
        fs::write(
            out_dir.join("app.mjs"),
            "import { ok } from \"./helper.mjs\";\nexport { ok };\n",
        )
        .unwrap();

        let art = mires_config::Artifact {
            kind: mires_config::ArtifactKind::Program,
            bytes: fs::metadata(out_dir.join("app.mjs")).unwrap().len(),
            sha256: mires_config::Sha256Hex::parse(&"0".repeat(64)).unwrap(),
            imports: BTreeMap::from([("./helper.mjs".to_owned(), None)]),
            source_map: None,
            declarations: None,
            items: BTreeSet::new(),
            exports: BTreeSet::from(["ok".to_owned()]),
            runtime: None,
        };
        let doc = mires_config::ArtifactManifest {
            schema: mires_config::ARTIFACT_SCHEMA,
            object_format: 1,
            jir_schema: 1,
            semantic_policy: "default".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::new(),
            artifacts: BTreeMap::from([("app.mjs".to_owned(), art)]),
            react: None,
        };
        let npm_cfg = ResolvedNpmConfig::default();
        let known = BTreeSet::from(["app.mjs".to_owned()]);
        let outcome = publish_local_assets(&LocalAssetsPlan {
            out_dir: &out_dir,
            manifest_dir: root,
            js_dir: None,
            workspace_root: root,
            npm_config: Some(&npm_cfg),
            doc: &doc,
            primary_raw_name: Some("app.mjs"),
            primary_out_name: "app.mjs",
            rewrite_parts_from: None,
            out_parts_name: "parts",
            known_emitted: &known,
        })
        .expect("CSS relative url(...) assets must publish cleanly");

        assert!(out_dir.join("style.css").is_file());
        assert!(out_dir.join("icon.svg").is_file());
        assert!(out_dir.join("img").join("bg.png").is_file());
        assert_eq!(outcome.css_files, vec!["style.css".to_owned()]);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_local_modules_preserve_logical_filename_and_validate_boundary() {
        use std::os::unix::fs::symlink;

        let dir = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-symlink-local")
            .unwrap();
        let root = dir.path().join("pkg");
        let src = root.join("src");
        let out_dir = root.join("dist");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        fs::write(
            src.join("helper.mjs"),
            "const { data } = await import(`./child.mjs`);\nexport function formatWidget(n) { return n + data; }\n",
        )
        .unwrap();
        fs::write(src.join("actual.mjs"), "export const data = 41;\n").unwrap();
        symlink("actual.mjs", src.join("child.mjs")).unwrap();

        fs::write(
            out_dir.join("app.mjs"),
            "import { formatWidget } from \"./helper.mjs\";\nexport { formatWidget };\n",
        )
        .unwrap();

        let art = mires_config::Artifact {
            kind: mires_config::ArtifactKind::Program,
            bytes: fs::metadata(out_dir.join("app.mjs")).unwrap().len(),
            sha256: mires_config::Sha256Hex::parse(&"0".repeat(64)).unwrap(),
            imports: BTreeMap::from([("./helper.mjs".to_owned(), None)]),
            source_map: None,
            declarations: None,
            items: BTreeSet::new(),
            exports: BTreeSet::from(["formatWidget".to_owned()]),
            runtime: None,
        };
        let doc = mires_config::ArtifactManifest {
            schema: mires_config::ARTIFACT_SCHEMA,
            object_format: 1,
            jir_schema: 1,
            semantic_policy: "default".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::new(),
            artifacts: BTreeMap::from([("app.mjs".to_owned(), art)]),
            react: None,
        };
        let npm_cfg = ResolvedNpmConfig::default();
        let known = BTreeSet::from(["app.mjs".to_owned()]);
        let outcome = publish_local_assets(&LocalAssetsPlan {
            out_dir: &out_dir,
            manifest_dir: &root,
            js_dir: None,
            workspace_root: &root,
            npm_config: Some(&npm_cfg),
            doc: &doc,
            primary_raw_name: Some("app.mjs"),
            primary_out_name: "app.mjs",
            rewrite_parts_from: None,
            out_parts_name: "parts",
            known_emitted: &known,
        })
        .expect("in-root symlinked child.mjs -> actual.mjs must publish under logical filename");

        assert!(out_dir.join("helper.mjs").is_file());
        assert!(
            out_dir.join("child.mjs").is_file(),
            "published package must preserve logical filename `child.mjs`"
        );
        assert!(
            !out_dir.join("actual.mjs").exists(),
            "must not silently rename `child.mjs` to `actual.mjs`"
        );

        let mut files = vec!["app.mjs".to_owned()];
        files.extend(outcome.copied_outputs.iter().map(|(_, rel, _)| rel.clone()));
        fs::write(
            out_dir.join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "symlink-probe",
                "version": "0.1.0",
                "type": "module",
                "main": "./app.mjs",
                "files": files,
            }))
            .unwrap(),
        )
        .unwrap();
        super::super::verify::verify_npm_package_full(&out_dir, true)
            .expect("symlinked local module package must pass full verification");

        // Symlink escaping outside `allowed_roots` MUST still fail closed!
        let outside = dir.path().join("outside_secret.mjs");
        fs::write(&outside, "export const secret = 99;\n").unwrap();
        symlink(&outside, src.join("escape_link.mjs")).unwrap();
        fs::write(
            src.join("bad.mjs"),
            "import { secret } from \"./escape_link.mjs\";\nexport { secret };\n",
        )
        .unwrap();
        let allowed = vec![canonicalize_clean(&root)];
        let err = walk_plain_esm_graph(
            &src.join("bad.mjs"),
            &src,
            "./bad.mjs",
            &allowed,
            &allowed,
            &BTreeSet::new(),
            None,
            &BTreeSet::new(),
        )
        .expect_err("symlink pointing outside allowed_roots must fail closed")
        .to_string();
        assert!(err.contains("escapes"), "{err}");
    }

    #[test]
    fn local_assets_handles_mixed_json_imports_unioned_cjs_facade_non_json_attr_and_out_dir_dot() {
        let dir =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-local-regs").unwrap();
        let root = dir.path().join("pkg");
        let src = root.join("src");
        let out_dir = root.join("dist");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        // 1. Mixed `with { type: "json" }` and bare `.json` import in the same helper file,
        //    plus two ESM importers requesting disjoint named exports from the same `.cjs` file.
        fs::write(src.join("data.json"), "{\"answer\":42}\n").unwrap();
        fs::write(
            src.join("shared.cjs"),
            "module.exports = { alpha() { return 1; }, beta() { return 2; } };\n",
        )
        .unwrap();
        fs::write(
            src.join("a.mjs"),
            "import withAttr from \"./data.json\" with { type: \"json\" };\n\
             import bareJson from \"./data.json\";\n\
             import { alpha } from \"./shared.cjs\";\n\
             export function runA() { return withAttr.answer + bareJson.answer + alpha(); }\n",
        )
        .unwrap();
        fs::write(
            src.join("b.mjs"),
            "import { beta } from \"./shared.cjs\";\n\
             export function runB() { return beta(); }\n",
        )
        .unwrap();
        fs::write(
            out_dir.join("app.mjs"),
            "import { runA } from \"./a.mjs\";\nimport { runB } from \"./b.mjs\";\nexport { runA, runB };\n",
        )
        .unwrap();

        let art = mires_config::Artifact {
            kind: mires_config::ArtifactKind::Program,
            bytes: fs::metadata(out_dir.join("app.mjs")).unwrap().len(),
            sha256: mires_config::Sha256Hex::parse(&"0".repeat(64)).unwrap(),
            imports: BTreeMap::from([("./a.mjs".to_owned(), None), ("./b.mjs".to_owned(), None)]),
            source_map: None,
            declarations: None,
            items: BTreeSet::new(),
            exports: BTreeSet::from(["runA".to_owned(), "runB".to_owned()]),
            runtime: None,
        };
        let doc = mires_config::ArtifactManifest {
            schema: mires_config::ARTIFACT_SCHEMA,
            object_format: 1,
            jir_schema: 1,
            semantic_policy: "default".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::new(),
            artifacts: BTreeMap::from([("app.mjs".to_owned(), art)]),
            react: None,
        };
        let npm_cfg = ResolvedNpmConfig::default();
        let known = BTreeSet::from(["app.mjs".to_owned()]);
        let outcome = publish_local_assets(&LocalAssetsPlan {
            out_dir: &out_dir,
            manifest_dir: &root,
            js_dir: None,
            workspace_root: &root,
            npm_config: Some(&npm_cfg),
            doc: &doc,
            primary_raw_name: Some("app.mjs"),
            primary_out_name: "app.mjs",
            rewrite_parts_from: None,
            out_parts_name: "parts",
            known_emitted: &known,
        })
        .expect("mixed json imports and multi-importer cjs facade must publish cleanly");

        let emitted_a = fs::read_to_string(out_dir.join("a.mjs")).unwrap();
        assert!(
            emitted_a.contains("\"./data.json\" with { type: \"json\" }"),
            "attributed JSON import must keep ./data.json:\n{emitted_a}"
        );
        assert!(
            emitted_a.contains("\"_mires_local/data.json.mjs\"")
                || emitted_a.contains("\"./_mires_local/data.json.mjs\""),
            "bare JSON import must be rewritten to JSON ESM facade:\n{emitted_a}"
        );
        let cjs_facade =
            fs::read_to_string(out_dir.join("_mires_local").join("shared.cjs.mjs")).unwrap();
        assert!(
            cjs_facade.contains("alpha") && cjs_facade.contains("beta"),
            "unioned CJS facade must export both alpha and beta:\n{cjs_facade}"
        );
        let mut files = vec!["app.mjs".to_owned()];
        files.extend(outcome.copied_outputs.iter().map(|(_, rel, _)| rel.clone()));
        fs::write(
            out_dir.join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "local-regs",
                "version": "0.1.0",
                "type": "module",
                "main": "./app.mjs",
                "files": files,
            }))
            .unwrap(),
        )
        .unwrap();
        super::super::verify::verify_npm_package_full(&out_dir, true)
            .expect("published package with mixed JSON & unioned CJS facade must verify");

        // 2. Verify rejects non-JSON module imported `with { type: "json" }`.
        let bad_dir = dir.path().join("bad-json-attr");
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(bad_dir.join("not_json.mjs"), "export default 1;\n").unwrap();
        fs::write(
            bad_dir.join("entry.mjs"),
            "import x from \"./not_json.mjs\" with { type: \"json\" };\nexport { x };\n",
        )
        .unwrap();
        fs::write(
            bad_dir.join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "bad-json-attr",
                "version": "0.1.0",
                "type": "module",
                "main": "./entry.mjs",
                "files": ["entry.mjs", "not_json.mjs"],
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(
            super::super::verify::verify_npm_package_full(&bad_dir, true).is_err(),
            "non-JSON module imported `with {{ type: \"json\" }}` must be rejected by verify"
        );

        // 3. Review B: `--out-dir .` (overlapping source tree) must NOT overwrite the user's
        //    helper file even when the helper requires specifier rewriting.
        let dot_root = dir.path().join("dot-pkg");
        fs::create_dir_all(&dot_root).unwrap();
        let orig_helper = "import cfg from \"./cfg.json\";\nexport const v = cfg.v;\n";
        fs::write(dot_root.join("cfg.json"), "{\"v\":7}\n").unwrap();
        fs::write(dot_root.join("helper.mjs"), orig_helper).unwrap();
        fs::write(
            dot_root.join("app.mjs"),
            "import { v } from \"./helper.mjs\";\nexport { v };\n",
        )
        .unwrap();
        let dot_art = mires_config::Artifact {
            kind: mires_config::ArtifactKind::Program,
            bytes: fs::metadata(dot_root.join("app.mjs")).unwrap().len(),
            sha256: mires_config::Sha256Hex::parse(&"0".repeat(64)).unwrap(),
            imports: BTreeMap::from([("./helper.mjs".to_owned(), None)]),
            source_map: None,
            declarations: None,
            items: BTreeSet::new(),
            exports: BTreeSet::from(["v".to_owned()]),
            runtime: None,
        };
        let dot_doc = mires_config::ArtifactManifest {
            schema: mires_config::ARTIFACT_SCHEMA,
            object_format: 1,
            jir_schema: 1,
            semantic_policy: "default".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::new(),
            artifacts: BTreeMap::from([("app.mjs".to_owned(), dot_art)]),
            react: None,
        };
        publish_local_assets(&LocalAssetsPlan {
            out_dir: &dot_root,
            manifest_dir: &dot_root,
            js_dir: None,
            workspace_root: &dot_root,
            npm_config: Some(&npm_cfg),
            doc: &dot_doc,
            primary_raw_name: Some("app.mjs"),
            primary_out_name: "app.mjs",
            rewrite_parts_from: None,
            out_parts_name: "parts",
            known_emitted: &known,
        })
        .expect("--out-dir . must re-stage rewritten helpers safely without overwriting source");
        assert_eq!(
            fs::read_to_string(dot_root.join("helper.mjs")).unwrap(),
            orig_helper,
            "user's source helper.mjs must NOT be overwritten when --out-dir overlaps source tree"
        );
        let rewritten_app = fs::read_to_string(dot_root.join("app.mjs")).unwrap();
        assert!(
            rewritten_app.contains("_mires_local/plain/helper.mjs"),
            "app.mjs must import staged helper under _mires_local/plain/:\n{rewritten_app}"
        );
    }

    #[test]
    fn npm_out_dir_dot_deduplicates_shared_stateful_module_and_escapes_json_proto_and_cjs_reserved()
    {
        let dir = crate::util::TempDirGuard::create_unique(
            &std::env::temp_dir(),
            "mires-local-state-proto-cjs",
        )
        .unwrap();
        let npm_cfg = ResolvedNpmConfig::default();

        // 1. `--out-dir .` with two entries sharing a stateful JS helper:
        //    - `entry_a.mjs` imports `./needs_rewrite.mjs` (which imports `./cfg.json` & `./state.mjs`)
        //    - `entry_b.mjs` imports `./state.mjs` directly
        //    Both entries MUST converge on the SAME staged `_mires_local/plain/state.mjs` module
        //    instance, without duplicating state or overwriting any source file!
        let dot_root = dir.path().join("dot-shared-state");
        fs::create_dir_all(&dot_root).unwrap();
        let orig_state =
            "export let count = 0;\nexport function inc() { count += 1; return count; }\n";
        let orig_rewrite =
            "import cfg from \"./cfg.json\";\nimport { inc } from \"./state.mjs\";\nexport function bump() { return inc() + cfg.base; }\n";
        fs::write(dot_root.join("cfg.json"), "{\"base\":10}\n").unwrap();
        fs::write(dot_root.join("state.mjs"), orig_state).unwrap();
        fs::write(dot_root.join("needs_rewrite.mjs"), orig_rewrite).unwrap();
        fs::write(
            dot_root.join("app.mjs"),
            "import { bump } from \"./needs_rewrite.mjs\";\nimport { inc } from \"./state.mjs\";\nexport { bump, inc };\n",
        )
        .unwrap();
        let dot_art = mires_config::Artifact {
            kind: mires_config::ArtifactKind::Program,
            bytes: fs::metadata(dot_root.join("app.mjs")).unwrap().len(),
            sha256: mires_config::Sha256Hex::parse(&"0".repeat(64)).unwrap(),
            imports: BTreeMap::from([
                ("./needs_rewrite.mjs".to_owned(), None),
                ("./state.mjs".to_owned(), None),
            ]),
            source_map: None,
            declarations: None,
            items: BTreeSet::new(),
            exports: BTreeSet::from(["bump".to_owned(), "inc".to_owned()]),
            runtime: None,
        };
        let dot_doc = mires_config::ArtifactManifest {
            schema: mires_config::ARTIFACT_SCHEMA,
            object_format: 1,
            jir_schema: 1,
            semantic_policy: "default".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::new(),
            artifacts: BTreeMap::from([("app.mjs".to_owned(), dot_art)]),
            react: None,
        };
        let known = BTreeSet::from(["app.mjs".to_owned()]);
        publish_local_assets(&LocalAssetsPlan {
            out_dir: &dot_root,
            manifest_dir: &dot_root,
            js_dir: None,
            workspace_root: &dot_root,
            npm_config: Some(&npm_cfg),
            doc: &dot_doc,
            primary_raw_name: Some("app.mjs"),
            primary_out_name: "app.mjs",
            rewrite_parts_from: None,
            out_parts_name: "parts",
            known_emitted: &known,
        })
        .expect("--out-dir . shared stateful module must stage globally without duplication");
        assert_eq!(
            fs::read_to_string(dot_root.join("state.mjs")).unwrap(),
            orig_state
        );
        assert_eq!(
            fs::read_to_string(dot_root.join("needs_rewrite.mjs")).unwrap(),
            orig_rewrite
        );
        let rewritten_app = fs::read_to_string(dot_root.join("app.mjs")).unwrap();
        let staged_rewrite = fs::read_to_string(
            dot_root
                .join("_mires_local")
                .join("plain")
                .join("needs_rewrite.mjs"),
        )
        .unwrap();
        assert!(
            !dot_root
                .join("_mires_local")
                .join("plain")
                .join("state.mjs")
                .exists(),
            "unmodified state.mjs must remain in place rather than being duplicated under _mires_local/plain/"
        );
        assert!(
            rewritten_app.contains("\"./state.mjs\""),
            "app.mjs must keep importing in-place ./state.mjs:\n{rewritten_app}"
        );
        assert!(
            staged_rewrite.contains("\"../../state.mjs\""),
            "staged needs_rewrite.mjs must share the same in-place state.mjs:\n{staged_rewrite}"
        );

        // 2. JSON with own `"__proto__"` and U+2028/U+2029 + CJS exporting `"eval"`, `"arguments"`,
        //    `"__mires_cjs"`, and `"__mires_cjs_exp_0"`.
        let edge_src = dir.path().join("edge-src");
        let edge_out = dir.path().join("edge-out");
        fs::create_dir_all(&edge_src).unwrap();
        fs::create_dir_all(&edge_out).unwrap();
        fs::write(
            edge_src.join("proto.json"),
            "{\"__proto__\":{\"ok\":true},\"line\":\"a\u{2028}b\u{2029}c\"}\n",
        )
        .unwrap();
        fs::write(
            edge_src.join("reserved.cjs"),
            "module.exports = { eval: 1, arguments: 2, __mires_cjs: 3, __mires_cjs_exp_0: 4 };\n",
        )
        .unwrap();
        let app_js = concat!(
            "import p from \"./proto.json\";\n",
            "import { eval as ev, arguments as args, __mires_cjs as mc, __mires_cjs_exp_0 as e0 } from \"./reserved.cjs\";\n",
            "export { p, ev, args, mc, e0 };\n",
        );
        fs::write(edge_out.join("app.mjs"), app_js).unwrap();
        let edge_art = mires_config::Artifact {
            kind: mires_config::ArtifactKind::Program,
            bytes: app_js.len() as u64,
            sha256: mires_config::Sha256Hex::parse(&"0".repeat(64)).unwrap(),
            imports: BTreeMap::from([
                ("./proto.json".to_owned(), None),
                ("./reserved.cjs".to_owned(), None),
            ]),
            source_map: None,
            declarations: None,
            items: BTreeSet::new(),
            exports: BTreeSet::from([
                "p".to_owned(),
                "ev".to_owned(),
                "args".to_owned(),
                "mc".to_owned(),
                "e0".to_owned(),
            ]),
            runtime: None,
        };
        let edge_doc = mires_config::ArtifactManifest {
            schema: mires_config::ARTIFACT_SCHEMA,
            object_format: 1,
            jir_schema: 1,
            semantic_policy: "default".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::new(),
            artifacts: BTreeMap::from([("app.mjs".to_owned(), edge_art)]),
            react: None,
        };
        let outcome = publish_local_assets(&LocalAssetsPlan {
            out_dir: &edge_out,
            manifest_dir: &edge_src,
            js_dir: None,
            workspace_root: &edge_src,
            npm_config: Some(&npm_cfg),
            doc: &edge_doc,
            primary_raw_name: Some("app.mjs"),
            primary_out_name: "app.mjs",
            rewrite_parts_from: None,
            out_parts_name: "parts",
            known_emitted: &known,
        })
        .expect("proto JSON and reserved-name CJS facades must publish cleanly");

        let json_facade =
            fs::read_to_string(edge_out.join("_mires_local").join("proto.json.mjs")).unwrap();
        assert!(
            json_facade.contains("JSON.parse("),
            "JSON facade must use JSON.parse to preserve own __proto__:\n{json_facade}"
        );
        assert!(
            !json_facade.contains('\u{2028}') && !json_facade.contains('\u{2029}'),
            "JSON facade must escape U+2028/U+2029 line separators:\n{json_facade}"
        );

        let cjs_facade =
            fs::read_to_string(edge_out.join("_mires_local").join("reserved.cjs.mjs")).unwrap();
        assert!(
            !cjs_facade.contains("const eval =") && !cjs_facade.contains("const arguments ="),
            "CJS facade must not declare strict-mode reserved locals `eval`/`arguments`:\n{cjs_facade}"
        );
        let mut files = vec!["app.mjs".to_owned()];
        files.extend(outcome.copied_outputs.iter().map(|(_, rel, _)| rel.clone()));
        fs::write(
            edge_out.join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "edge-facades",
                "version": "0.1.0",
                "type": "module",
                "main": "./app.mjs",
                "files": files,
            }))
            .unwrap(),
        )
        .unwrap();
        super::super::verify::verify_npm_package_full(&edge_out, true)
            .expect("published package with proto JSON and reserved CJS facade must verify");
    }
}
