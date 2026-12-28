//! Raw JavaScript text token/string scanning, shared JS escape/string decoding, and
//! whole-program exclusion collection.

use std::collections::{BTreeMap, BTreeSet};

use crate::fast_hash::LookupSet;
use crate::item::{JsName, LinkItem};
use crate::jsast::{self, Expr, Stmt};
use crate::jslex::{self, TokenKind};

use crate::link::compile::phase_c_cache::PhaseCAnalysesMemCache;

use super::tag_encode::collect_boundary_exclusions_cached;
use super::{par_chunks, HoistRow};

pub(super) struct ProgramExclusions {
    pub(super) raw_tokens: BTreeSet<String>,
    pub(super) raw_strings: BTreeSet<String>,
    pub(super) boundary_fields: BTreeSet<String>,
    pub(super) boundary_variants: BTreeSet<String>,
}

pub(super) fn decode_js_escape(text: &str, i: &mut usize, out: &mut String) {
    let bytes = text.as_bytes();
    if *i >= bytes.len() {
        return;
    }
    match bytes[*i] {
        b'\\' => {
            out.push('\\');
            *i += 1;
        }
        b'"' => {
            out.push('"');
            *i += 1;
        }
        b'\'' => {
            out.push('\'');
            *i += 1;
        }
        b'`' => {
            out.push('`');
            *i += 1;
        }
        b'n' => {
            out.push('\n');
            *i += 1;
        }
        b'r' => {
            out.push('\r');
            *i += 1;
        }
        b't' => {
            out.push('\t');
            *i += 1;
        }
        b'b' => {
            out.push('\u{0008}');
            *i += 1;
        }
        b'f' => {
            out.push('\u{000C}');
            *i += 1;
        }
        b'v' => {
            out.push('\u{000B}');
            *i += 1;
        }
        b'0' if !bytes.get(*i + 1).is_some_and(|c| c.is_ascii_digit()) => {
            out.push('\0');
            *i += 1;
        }
        b'\r' => {
            *i += 1;
            if bytes.get(*i) == Some(&b'\n') {
                *i += 1;
            }
        }
        b'\n' => {
            *i += 1;
        }
        b'x' if *i + 3 <= bytes.len()
            && bytes[*i + 1].is_ascii_hexdigit()
            && bytes[*i + 2].is_ascii_hexdigit() =>
        {
            if let Ok(v) = u32::from_str_radix(&text[*i + 1..*i + 3], 16) {
                if let Some(ch) = char::from_u32(v) {
                    out.push(ch);
                }
                *i += 3;
            } else {
                out.push('x');
                *i += 1;
            }
        }
        b'u' => {
            if bytes.get(*i + 1) == Some(&b'{') {
                let mut end = *i + 2;
                while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
                    end += 1;
                }
                if end > *i + 2 && bytes.get(end) == Some(&b'}') {
                    if let Ok(v) = u32::from_str_radix(&text[*i + 2..end], 16) {
                        if let Some(ch) = char::from_u32(v) {
                            out.push(ch);
                        }
                        *i = end + 1;
                        return;
                    }
                }
            } else if *i + 5 <= bytes.len()
                && bytes[*i + 1..*i + 5].iter().all(u8::is_ascii_hexdigit)
            {
                if let Ok(code) = u32::from_str_radix(&text[*i + 1..*i + 5], 16) {
                    *i += 5;
                    if (0xD800..=0xDBFF).contains(&code)
                        && *i + 6 <= bytes.len()
                        && bytes[*i] == b'\\'
                        && bytes[*i + 1] == b'u'
                        && bytes[*i + 2..*i + 6].iter().all(u8::is_ascii_hexdigit)
                    {
                        if let Ok(lo) = u32::from_str_radix(&text[*i + 2..*i + 6], 16) {
                            if (0xDC00..=0xDFFF).contains(&lo) {
                                let combined = 0x10000 + ((code - 0xD800) << 10) + (lo - 0xDC00);
                                if let Some(ch) = char::from_u32(combined) {
                                    out.push(ch);
                                }
                                *i += 6;
                                return;
                            }
                        }
                    }
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                    return;
                }
            }
            out.push('u');
            *i += 1;
        }
        _ => {
            if let Some(ch) = text[*i..].chars().next() {
                out.push(ch);
                *i += ch.len_utf8();
            } else {
                *i += 1;
            }
        }
    }
}

/// Decodes a JS string/template body starting at `text[*i]` until `delim` (consuming `delim` if
/// present), returning `(decoded, closed)`.
fn decode_js_delimited(text: &str, i: &mut usize, delim: u8) -> (String, bool) {
    let bytes = text.as_bytes();
    let mut decoded = String::new();
    while *i < bytes.len() {
        let b = bytes[*i];
        if b == delim {
            *i += 1;
            return (decoded, true);
        } else if b == b'\\' {
            *i += 1;
            decode_js_escape(text, i, &mut decoded);
        } else if b < 0x80 {
            decoded.push(b as char);
            *i += 1;
        } else if let Some(ch) = text[*i..].chars().next() {
            decoded.push(ch);
            *i += ch.len_utf8();
        } else {
            *i += 1;
        }
    }
    (decoded, false)
}

/// Decodes a single- or double-quoted JS string literal starting at `text[*i]`, advancing `*i`
/// past the closing quote (or to `text.len()` if unterminated).
/// Returns `Some((decoded, closed))` when `text[*i]` is `"` or `'`.
pub(super) fn decode_js_quoted_string(text: &str, i: &mut usize) -> Option<(String, bool)> {
    let quote = *text.as_bytes().get(*i)?;
    if quote != b'"' && quote != b'\'' {
        return None;
    }
    *i += 1;
    Some(decode_js_delimited(text, i, quote))
}

fn decode_js_template_no_sub(raw: &str) -> String {
    let mut i = usize::from(raw.as_bytes().first() == Some(&b'`'));
    decode_js_delimited(raw, &mut i, b'`').0
}

pub(super) fn collect_js_text_tokens_and_strings(
    text: &str,
    tokens: &mut BTreeSet<String>,
    strings: &mut BTreeSet<String>,
) {
    jslex::for_each_non_trivia_token(text, |tok, slice| match tok.kind {
        TokenKind::Ident => {
            if !tokens.contains(slice) {
                tokens.insert(slice.to_owned());
            }
        }
        TokenKind::String => {
            let mut cursor = tok.start;
            if let Some((decoded, _)) = decode_js_quoted_string(text, &mut cursor) {
                strings.insert(decoded);
            }
        }
        TokenKind::TemplateNoSub => {
            strings.insert(decode_js_template_no_sub(slice));
        }
        _ => {}
    });
}

fn collect_js_text_borrowed<'a>(
    text: &'a str,
    tokens: &mut LookupSet<&'a str>,
    strings: &mut LookupSet<String>,
) {
    jslex::for_each_non_trivia_token(text, |tok, slice| match tok.kind {
        TokenKind::Ident => {
            tokens.insert(slice);
        }
        TokenKind::String => {
            let mut cursor = tok.start;
            if let Some((decoded, _)) = decode_js_quoted_string(text, &mut cursor) {
                strings.insert(decoded);
            }
        }
        TokenKind::TemplateNoSub => {
            strings.insert(decode_js_template_no_sub(slice));
        }
        _ => {}
    });
}

fn collect_raw_from_stmt<'a>(
    stmt: &'a Stmt,
    tokens: &mut LookupSet<&'a str>,
    strings: &mut LookupSet<String>,
) {
    struct V<'a, 'b> {
        tokens: &'b mut LookupSet<&'a str>,
        strings: &'b mut LookupSet<String>,
    }
    impl<'a> V<'a, '_> {
        fn scan_stmt(&mut self, stmt: &'a Stmt) {
            match stmt {
                Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Throw(e) => self.scan_expr(e),
                Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => self.scan_expr(e),
                Stmt::Lets(decls) => {
                    for (_, init) in decls {
                        if let Some(e) = init {
                            self.scan_expr(e);
                        }
                    }
                }
                Stmt::If(c, tb, eb) => {
                    self.scan_expr(c);
                    for s in tb {
                        self.scan_stmt(s);
                    }
                    if let Some(eb) = eb {
                        for s in eb {
                            self.scan_stmt(s);
                        }
                    }
                }
                Stmt::Switch(d, cases) => {
                    self.scan_expr(d);
                    for c in cases {
                        for t in c.tests() {
                            self.scan_expr(t);
                        }
                        for s in c.body() {
                            self.scan_stmt(s);
                        }
                    }
                }
                Stmt::Labeled(_, inner) => self.scan_stmt(inner),
                Stmt::LoopForever(b) | Stmt::Block(b) | Stmt::FunctionDecl { body: b, .. } => {
                    for s in b {
                        self.scan_stmt(s);
                    }
                }
                Stmt::While(c, b) => {
                    self.scan_expr(c);
                    for s in b {
                        self.scan_stmt(s);
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    for s in body {
                        self.scan_stmt(s);
                    }
                    for s in handler {
                        self.scan_stmt(s);
                    }
                }
                Stmt::Let(_, None)
                | Stmt::Return(None)
                | Stmt::Continue(_)
                | Stmt::Break(_)
                | Stmt::Comment(_)
                | Stmt::Loc(_)
                | Stmt::Import { .. } => {}
            }
        }

        fn scan_assign_target(&mut self, target: &'a jsast::AssignTarget) {
            match target {
                jsast::AssignTarget::Ident(_) => {}
                jsast::AssignTarget::Member { object, .. } => self.scan_expr(object),
                jsast::AssignTarget::Index(obj, idx) => {
                    self.scan_expr(obj);
                    self.scan_expr(idx);
                }
            }
        }

        fn scan_arg_or_elem(&mut self, item: &'a jsast::ArgOrElem) {
            match item {
                jsast::ArgOrElem::Value(e) | jsast::ArgOrElem::Spread(e) => self.scan_expr(e),
            }
        }

        fn scan_expr(&mut self, expr: &'a Expr) {
            match expr {
                Expr::Raw(text) => collect_js_text_borrowed(text, self.tokens, self.strings),
                Expr::Member(obj, _) | Expr::Unary(_, obj) => self.scan_expr(obj),
                Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                    self.scan_expr(a);
                    self.scan_expr(b);
                }
                Expr::Call(c, args) | Expr::New(c, args) => {
                    self.scan_expr(c);
                    for a in args {
                        self.scan_arg_or_elem(a);
                    }
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    self.scan_assign_target(lhs);
                    self.scan_expr(rhs);
                }
                Expr::Cond(c, t, f) => {
                    self.scan_expr(c);
                    self.scan_expr(t);
                    self.scan_expr(f);
                }
                Expr::Object(entries) => {
                    for (_, v) in entries {
                        self.scan_expr(v);
                    }
                }
                Expr::Array(elems) => {
                    for e in elems {
                        self.scan_arg_or_elem(e);
                    }
                }
                Expr::Arrow(_, jsast::ArrowBody::Expr(e)) => self.scan_expr(e),
                Expr::Arrow(_, jsast::ArrowBody::Block(stmts)) => {
                    for s in stmts {
                        self.scan_stmt(s);
                    }
                }
                Expr::Seq(es) => {
                    for e in es {
                        self.scan_expr(e);
                    }
                }
                Expr::Ident(_)
                | Expr::Num(_)
                | Expr::Str(_)
                | Expr::Bool(_)
                | Expr::Null
                | Expr::Undefined
                | Expr::BigInt(_) => {}
            }
        }
    }
    V { tokens, strings }.scan_stmt(stmt);
}

pub(super) fn scan_raw_from_stmt(stmt: &Stmt) -> (Vec<String>, Vec<String>) {
    let mut tokens: LookupSet<&str> = LookupSet::new();
    let mut strings: LookupSet<String> = LookupSet::new();
    collect_raw_from_stmt(stmt, &mut tokens, &mut strings);
    (
        tokens
            .into_sorted_vec()
            .into_iter()
            .map(str::to_owned)
            .collect(),
        strings.into_sorted_vec(),
    )
}

#[cfg(test)]
pub(super) fn collect_program_exclusions<R: HoistRow>(
    table: &BTreeMap<JsName, LinkItem>,
    lowered: &[R],
    live: &BTreeSet<JsName>,
) -> ProgramExclusions {
    collect_program_exclusions_cached(table, lowered, live, None)
}

pub(super) fn collect_program_exclusions_cached<R: HoistRow>(
    table: &BTreeMap<JsName, LinkItem>,
    lowered: &[R],
    live: &BTreeSet<JsName>,
    phase_c_cache: Option<&PhaseCAnalysesMemCache>,
) -> ProgramExclusions {
    let mut lowered_ok: LookupSet<&str> = LookupSet::with_capacity(lowered.len());
    let mut lowered_dts: LookupSet<&str> = LookupSet::new();
    for row in lowered {
        let entry = row.entry();
        if entry.is_lowered_ok() {
            lowered_ok.insert(entry.name().as_str());
        }
        if entry.has_dts() {
            lowered_dts.insert(entry.name().as_str());
        }
    }

    let mut raw_tokens = BTreeSet::new();
    let mut raw_strings = BTreeSet::new();

    let non_lowered_live: Vec<&LinkItem> = live
        .iter()
        .filter(|name| !lowered_ok.contains(name.as_str()))
        .filter_map(|name| table.get(name))
        .filter(|item| !item.js.is_empty())
        .collect();
    if !non_lowered_live.is_empty() {
        let chunks = par_chunks(non_lowered_live.len());
        let partials: Vec<(Vec<&str>, Vec<String>)> = crate::par::map(&chunks, |range| {
            let mut tokens = LookupSet::new();
            let mut strings = LookupSet::new();
            for &item in &non_lowered_live[range.clone()] {
                collect_js_text_borrowed(&item.js, &mut tokens, &mut strings);
            }
            (tokens.into_sorted_vec(), strings.into_sorted_vec())
        });
        for (tokens, strings) in partials {
            for t in tokens {
                if !raw_tokens.contains(t) {
                    raw_tokens.insert(t.to_owned());
                }
            }
            raw_strings.extend(strings);
        }
    }

    if !lowered.is_empty() {
        let chunks = par_chunks(lowered.len());
        let partials: Vec<(Vec<&str>, Vec<String>, usize)> = crate::par::map(&chunks, |range| {
            let mut tokens: LookupSet<&str> = LookupSet::new();
            let mut borrowed_strings: LookupSet<&str> = LookupSet::new();
            let mut owned_strings: LookupSet<String> = LookupSet::new();
            let mut hits = 0usize;
            for row in &lowered[range.clone()] {
                if let Some(item) = row.entry().item() {
                    if let Some(cached) = item.cached_scan() {
                        hits += 1;
                        for t in &cached.raw_tokens {
                            tokens.insert(t.as_str());
                        }
                        for s in &cached.raw_strings {
                            borrowed_strings.insert(s.as_str());
                        }
                    } else {
                        collect_raw_from_stmt(item.decl, &mut tokens, &mut owned_strings);
                    }
                }
            }
            for s in borrowed_strings.into_sorted_vec() {
                if !owned_strings.contains(s) {
                    owned_strings.insert(s.to_owned());
                }
            }
            (
                tokens.into_sorted_vec(),
                owned_strings.into_sorted_vec(),
                hits,
            )
        });
        let mut total_hits = 0usize;
        for (tokens, strings, hits) in partials {
            total_hits += hits;
            for t in tokens {
                if !raw_tokens.contains(t) {
                    raw_tokens.insert(t.to_owned());
                }
            }
            raw_strings.extend(strings);
        }
        for _ in 0..total_hits {
            crate::daemon::record_daemon_profile_hit("daemon.phase_c_hoist_scan_hit");
        }
    }

    let (boundary_fields, boundary_variants) =
        crate::profile::time("hoist.exclusions.boundary", || {
            collect_boundary_exclusions_cached(
                table,
                &lowered_ok,
                &lowered_dts,
                live,
                phase_c_cache,
            )
        });

    ProgramExclusions {
        raw_tokens,
        raw_strings,
        boundary_fields,
        boundary_variants,
    }
}
