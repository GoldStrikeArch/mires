//! Token/scope-aware JavaScript minifier and top-level / function-local identifier mangler.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use rcgjs_object::ident;
use rcgjs_object::jslex::{self, TokenKind};

pub(super) trait HasToken {
    fn token(&self) -> jslex::Token;
}

impl HasToken for jslex::Token {
    #[inline]
    fn token(&self) -> jslex::Token {
        *self
    }
}

impl HasToken for MangleTok {
    #[inline]
    fn token(&self) -> jslex::Token {
        self.token
    }
}

#[derive(Default)]
pub(super) struct DelimDepth {
    paren: usize,
    bracket: usize,
    brace: usize,
}

impl DelimDepth {
    #[inline]
    pub(super) const fn is_zero(&self) -> bool {
        self.paren == 0 && self.bracket == 0 && self.brace == 0
    }

    pub(super) fn step(&mut self, kind: TokenKind, text: &str) {
        match kind {
            TokenKind::TemplateHead => self.brace += 1,
            TokenKind::TemplateTail => self.brace = self.brace.saturating_sub(1),
            TokenKind::Punct => match text {
                "(" => self.paren += 1,
                ")" => self.paren = self.paren.saturating_sub(1),
                "[" => self.bracket += 1,
                "]" => self.bracket = self.bracket.saturating_sub(1),
                "{" => self.brace += 1,
                "}" => self.brace = self.brace.saturating_sub(1),
                _ => {}
            },
            _ => {}
        }
    }

    pub(super) fn try_step(&mut self, kind: TokenKind, text: &str) -> bool {
        match kind {
            TokenKind::TemplateHead => self.brace += 1,
            TokenKind::TemplateTail => {
                if self.brace == 0 {
                    return false;
                }
                self.brace -= 1;
            }
            TokenKind::Punct => match text {
                "(" => self.paren += 1,
                ")" => {
                    if self.paren == 0 {
                        return false;
                    }
                    self.paren -= 1;
                }
                "[" => self.bracket += 1,
                "]" => {
                    if self.bracket == 0 {
                        return false;
                    }
                    self.bracket -= 1;
                }
                "{" => self.brace += 1,
                "}" => {
                    if self.brace == 0 {
                        return false;
                    }
                    self.brace -= 1;
                }
                _ => {}
            },
            _ => {}
        }
        true
    }
}

fn step_flat_depth(depth: &mut usize, kind: TokenKind, text: &str) {
    match kind {
        TokenKind::TemplateHead => *depth += 1,
        TokenKind::TemplateTail => *depth = depth.saturating_sub(1),
        TokenKind::Punct => match text {
            "(" | "[" | "{" => *depth += 1,
            ")" | "]" | "}" => *depth = depth.saturating_sub(1),
            _ => {}
        },
        _ => {}
    }
}

pub(super) fn apply_span_edits<R: AsRef<str>>(
    source: &str,
    edits: impl IntoIterator<Item = (usize, usize, R)>,
) -> String {
    let mut out = String::with_capacity(source.len());
    let mut pos = 0usize;
    for (start, end, replacement) in edits {
        out.push_str(&source[pos..start]);
        out.push_str(replacement.as_ref());
        pos = end;
    }
    out.push_str(&source[pos..]);
    out
}

pub(super) fn scan_non_trivia_tokens(source: &str) -> Vec<jslex::Token> {
    let mut tokens = Vec::with_capacity(source.len() / 6);
    jslex::for_each_non_trivia_token(source, |token, _| {
        tokens.push(token);
    });
    tokens
}

pub(super) fn find_matching_delim<T: HasToken>(
    source: &str,
    tokens: &[T],
    open_idx: usize,
    open: &str,
    close: &str,
) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, item) in tokens.iter().enumerate().skip(open_idx) {
        let tok = item.token();
        if tok.kind != TokenKind::Punct {
            continue;
        }
        let text = tok.text(source);
        if text == open {
            depth += 1;
        } else if text == close {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

/// Minifies generated JavaScript runtime shim source by stripping comments and unnecessary
/// whitespace while preserving strings, template literals, regex literals, and ASI boundaries.
pub fn minify_shim_js(source: &str) -> String {
    let mut minifier = JsMinifier::new(source);
    minifier.run();
    minifier.finish()
}

/// Scope mode controlling how [`mangle_shim_js`] picks collision-free internal identifiers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum MangleScope {
    /// Standalone ES module (`shim.mjs`): isolated lexical scope allowing 1-2 character names and
    /// a module-local `void 0` alias for repeated `undefined` literals.
    Module,
    /// Inline prelude sharing top-level scope with the compiled program: uses `$_`-prefixed names
    /// that cannot collide with program-generated `$<base62>` top-level symbols or `__rt`.
    InlinePrelude,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum DelimKind {
    Brace,
    ExportBrace,
    Paren,
    Bracket,
    TemplateExpr,
}

#[derive(Clone, Copy)]
pub(super) struct MangleTok {
    pub(super) token: jslex::Token,
    pub(super) brace_depth: usize,
    pub(super) enclosing_delim: Option<DelimKind>,
}

pub(super) struct MangledShim {
    pub(super) source: String,
    pub(super) renames: HashMap<String, String>,
}

/// Mangles internal top-level runtime helper bindings (`$rt_*` and `_*`) in a lexical runtime
/// shim while preserving every exported name in `export { ... as <name> }`, every `__rt` property
/// key in `const __rt = { <name>: ... }`, and every string, template literal, regex, and property
/// access.
pub(super) fn mangle_shim_js(source: &str, scope: MangleScope) -> String {
    mangle_shim_js_with_options(source, scope, None, None).source
}

pub(super) fn mangle_shim_js_with_options(
    source: &str,
    scope: MangleScope,
    extra_forbidden: Option<&HashSet<String>>,
    direct_boost: Option<&BTreeSet<String>>,
) -> MangledShim {
    let mut mangled = mangle_shim_top_level(source, scope, extra_forbidden, direct_boost);
    mangled.source = mangle_shim_function_locals(&mangled.source);
    mangled
}

pub(super) fn mangle_shim_top_level(
    source: &str,
    scope: MangleScope,
    extra_forbidden: Option<&HashSet<String>>,
    direct_boost: Option<&BTreeSet<String>>,
) -> MangledShim {
    let tokens = collect_mangle_tokens(source);
    if tokens.is_empty() {
        return MangledShim {
            source: source.to_owned(),
            renames: HashMap::new(),
        };
    }

    let mut all_idents: HashSet<&str> =
        HashSet::with_capacity(tokens.len() / 3 + extra_forbidden.map_or(0, HashSet::len));
    let mut declared_top: BTreeSet<&str> = BTreeSet::new();

    for (idx, tok) in tokens.iter().enumerate() {
        if tok.token.kind != TokenKind::Ident {
            continue;
        }
        let word = tok.token.text(source);
        all_idents.insert(word);

        if tok.brace_depth == 0
            && word != "__rt"
            && (word.starts_with("$rt_") || word.starts_with('_'))
            && idx > 0
            && tokens[idx - 1].token.kind == TokenKind::Ident
            && matches!(
                tokens[idx - 1].token.text(source),
                "let" | "const" | "var" | "function"
            )
        {
            declared_top.insert(word);
        }
    }

    if let Some(forb) = extra_forbidden {
        all_idents.extend(forb.iter().map(String::as_str));
    }

    if declared_top.is_empty() {
        return MangledShim {
            source: source.to_owned(),
            renames: HashMap::new(),
        };
    }

    // Count reference frequencies and exclude any candidate ever used as an object shorthand key.
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut unsafe_candidates: HashSet<&str> = HashSet::new();
    let mut safe_undefined_positions: Vec<usize> = Vec::new();

    for (idx, tok) in tokens.iter().enumerate() {
        if tok.token.kind != TokenKind::Ident {
            continue;
        }
        let word = tok.token.text(source);
        let prev = idx.checked_sub(1).map(|i| tokens[i].token.text(source));
        let next = tokens.get(idx + 1).map(|t| t.token.text(source));
        let prev_is_dot = matches!(prev, Some("." | "?."));
        let in_export_as =
            tok.enclosing_delim == Some(DelimKind::ExportBrace) && prev == Some("as");
        let in_brace = tok.enclosing_delim == Some(DelimKind::Brace);
        let is_obj_key = in_brace && matches!(prev, Some("{" | ",")) && next == Some(":");
        let is_obj_shorthand =
            in_brace && matches!(prev, Some("{" | ",")) && matches!(next, Some("," | "}"));

        if word == "undefined" {
            let safe_undef = !prev_is_dot
                && !in_export_as
                && !is_obj_key
                && !is_obj_shorthand
                && !matches!(
                    prev,
                    Some("let" | "const" | "var" | "function" | "class" | "as" | "get" | "set")
                )
                && next != Some("=");
            if safe_undef {
                safe_undefined_positions.push(idx);
            }
            continue;
        }

        if !declared_top.contains(word) {
            continue;
        }
        if prev_is_dot || in_export_as || is_obj_key {
            continue;
        }
        if is_obj_shorthand {
            unsafe_candidates.insert(word);
            continue;
        }
        *counts.entry(word).or_insert(0) += 1;
    }

    for bad in unsafe_candidates {
        counts.remove(bad);
    }

    // Direct members are referenced from the compiled program even when `const __rt = { ... }` is
    // omitted, so boost their frequency ranking so hot direct members keep 3-char `$_a` names.
    if let Some(direct) = direct_boost {
        for (&word, count) in &mut counts {
            if word
                .strip_prefix("$rt_")
                .is_some_and(|member| direct.contains(member))
            {
                *count += 2;
            }
        }
    }

    let alias_undefined = safe_undefined_positions.len() >= 4;
    if counts.is_empty() && !alias_undefined {
        return MangledShim {
            source: source.to_owned(),
            renames: HashMap::new(),
        };
    }

    let ranked = rank_by_savings(counts);

    let mut name_gen = ShortNameGen::new(scope, &all_idents);
    let undef_alias: Option<String> = if alias_undefined {
        Some(name_gen.next_name())
    } else {
        None
    };

    let mut rename_map: HashMap<&str, String> = HashMap::with_capacity(ranked.len());
    for (orig, _count) in ranked {
        let short = name_gen.next_name();
        let must_rename = extra_forbidden.is_some_and(|forb| forb.contains(orig));
        if short.len() < orig.len() || must_rename {
            rename_map.insert(orig, short);
        }
    }

    if rename_map.is_empty() && undef_alias.is_none() {
        return MangledShim {
            source: source.to_owned(),
            renames: HashMap::new(),
        };
    }

    let undef_set: HashSet<usize> = if undef_alias.is_some() {
        safe_undefined_positions.into_iter().collect()
    } else {
        HashSet::new()
    };

    let mut out = String::with_capacity(source.len());
    if let Some(alias) = &undef_alias {
        out.push_str("const ");
        out.push_str(alias);
        out.push_str("=void 0;\n");
    }

    let mut cursor = 0;
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.token.kind != TokenKind::Ident {
            continue;
        }
        let replacement: Option<&str> = if undef_set.contains(&idx) {
            undef_alias.as_deref()
        } else {
            let word = tok.token.text(source);
            if let Some(mangled) = rename_map.get(word) {
                let prev = idx.checked_sub(1).map(|i| tokens[i].token.text(source));
                let next = tokens.get(idx + 1).map(|t| t.token.text(source));
                let prev_is_dot = matches!(prev, Some("." | "?."));
                let in_export_as =
                    tok.enclosing_delim == Some(DelimKind::ExportBrace) && prev == Some("as");
                let is_obj_key = tok.enclosing_delim == Some(DelimKind::Brace)
                    && matches!(prev, Some("{" | ","))
                    && next == Some(":");
                if prev_is_dot || in_export_as || is_obj_key {
                    None
                } else {
                    Some(mangled.as_str())
                }
            } else {
                None
            }
        };

        if let Some(rep) = replacement {
            out.push_str(&source[cursor..tok.token.start]);
            out.push_str(rep);
            cursor = tok.token.end;
        }
    }
    out.push_str(&source[cursor..]);
    let renames = rename_map
        .into_iter()
        .map(|(orig, mangled)| (orig.to_owned(), mangled))
        .collect();
    MangledShim {
        source: out,
        renames,
    }
}

#[derive(Clone, Copy)]
struct TopFnSpan {
    name_idx: Option<usize>,
    params_start: usize,
    params_end: usize,
    body_start: usize,
    body_end: usize,
    paren_params: bool,
}

struct FnDelimInfo {
    pair_close: HashMap<usize, usize>,
    innermost_brace: Vec<Option<usize>>,
}

struct FnMangleCtx<'a> {
    source: &'a str,
    tokens: &'a [MangleTok],
    delim: &'a FnDelimInfo,
    span: TopFnSpan,
}

struct FnBindingState<'a> {
    bindings: HashMap<&'a str, Vec<(usize, usize)>>,
    unsafe_names: HashSet<&'a str>,
}

/// Scope-safe local variable & parameter mangler for top-level `function` declarations/IIFEs and
/// top-level block-body arrow functions/IIFEs in a minified runtime shim.
///
/// Only renames a parameter or local `const`/`let`/`var`/`catch` binding when:
/// * the function contains no `eval`, `with`, `class`, or `arguments`;
/// * the binding is never used as an object shorthand property (`{ x }`), destructuring target,
///   statement label (`lbl:` / `break lbl`), or nested function name;
/// * every variable-position occurrence of the identifier inside the function falls strictly within
///   one of its local binding spans (ruling out outer/global references and param-default captures);
/// * the chosen short name collides with no identifier referenced anywhere inside the function and
///   is strictly shorter than the original name.
pub(super) fn mangle_shim_function_locals(source: &str) -> String {
    let tokens = collect_mangle_tokens(source);
    let spans = find_top_level_functions(source, &tokens);
    if spans.is_empty() {
        return source.to_owned();
    }

    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for span in spans {
        collect_local_edits_for_fn(source, &tokens, span, &mut edits);
    }
    if edits.is_empty() {
        return source.to_owned();
    }
    apply_span_edits(source, edits)
}

fn find_top_level_functions(source: &str, tokens: &[MangleTok]) -> Vec<TopFnSpan> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = &tokens[i];
        if tok.brace_depth != 0 {
            i += 1;
            continue;
        }
        let text = tok.token.text(source);
        let prev_is_dot = i > 0 && matches!(tokens[i - 1].token.text(source), "." | "?.");

        // 1. Top-level `function [name](<params>) { <body> }` (declarations & IIFE expressions).
        if tok.token.kind == TokenKind::Ident && text == "function" && !prev_is_dot {
            let mut cursor = i + 1;
            let mut name_idx = None;
            if cursor < tokens.len()
                && tokens[cursor].token.kind == TokenKind::Punct
                && tokens[cursor].token.text(source) == "*"
            {
                cursor += 1;
            }
            if cursor < tokens.len() && tokens[cursor].token.kind == TokenKind::Ident {
                name_idx = Some(cursor);
                cursor += 1;
            }
            if cursor < tokens.len()
                && tokens[cursor].token.kind == TokenKind::Punct
                && tokens[cursor].token.text(source) == "("
            {
                if let Some(params_end) = find_matching_delim(source, tokens, cursor, "(", ")") {
                    let body_start = params_end + 1;
                    if body_start < tokens.len()
                        && tokens[body_start].token.kind == TokenKind::Punct
                        && tokens[body_start].token.text(source) == "{"
                    {
                        if let Some(body_end) =
                            find_matching_delim(source, tokens, body_start, "{", "}")
                        {
                            spans.push(TopFnSpan {
                                name_idx,
                                params_start: cursor,
                                params_end,
                                body_start,
                                body_end,
                                paren_params: true,
                            });
                            i = body_end + 1;
                            continue;
                        }
                    }
                }
            }
        }

        // 2. Top-level parenthesized block-body arrow `(<params>) => { <body> }` (IIFEs
        //    `const $_x = (() => { ... })()`, `async (...) => { ... }`, `var` arrows, and
        //    top-level callbacks such as `new FinalizationRegistry((held) => { ... })`).
        if tok.token.kind == TokenKind::Punct && text == "(" {
            if let Some(params_end) = find_matching_delim(source, tokens, i, "(", ")") {
                let arrow = params_end + 1;
                let body_start = params_end + 2;
                if body_start < tokens.len()
                    && tokens[arrow].token.kind == TokenKind::Punct
                    && tokens[arrow].token.text(source) == "=>"
                    && tokens[body_start].token.kind == TokenKind::Punct
                    && tokens[body_start].token.text(source) == "{"
                {
                    if let Some(body_end) =
                        find_matching_delim(source, tokens, body_start, "{", "}")
                    {
                        spans.push(TopFnSpan {
                            name_idx: None,
                            params_start: i,
                            params_end,
                            body_start,
                            body_end,
                            paren_params: true,
                        });
                        i = body_end + 1;
                        continue;
                    }
                }
            }
        }

        // 3. Top-level single-identifier block-body arrow `<param> => { <body> }`.
        if tok.token.kind == TokenKind::Ident
            && !prev_is_dot
            && i + 2 < tokens.len()
            && tokens[i + 1].token.kind == TokenKind::Punct
            && tokens[i + 1].token.text(source) == "=>"
            && tokens[i + 2].token.kind == TokenKind::Punct
            && tokens[i + 2].token.text(source) == "{"
        {
            if let Some(body_end) = find_matching_delim(source, tokens, i + 2, "{", "}") {
                spans.push(TopFnSpan {
                    name_idx: None,
                    params_start: i,
                    params_end: i,
                    body_start: i + 2,
                    body_end,
                    paren_params: false,
                });
                i = body_end + 1;
                continue;
            }
        }

        i += 1;
    }
    spans
}

fn build_fn_delim_info(
    source: &str,
    tokens: &[MangleTok],
    start: usize,
    end: usize,
) -> FnDelimInfo {
    let mut pair_close: HashMap<usize, usize> = HashMap::new();
    let mut innermost_brace: Vec<Option<usize>> = Vec::with_capacity(end - start + 1);
    let mut delim_stack: Vec<(u8, usize)> = Vec::new();
    let mut brace_stack: Vec<usize> = Vec::new();

    for (idx, tok) in tokens.iter().enumerate().take(end + 1).skip(start) {
        let text = tok.token.text(source);
        let close_kind = match (tok.token.kind, text) {
            (TokenKind::TemplateTail, _) => Some(b'T'),
            (TokenKind::Punct, "}") => Some(b'{'),
            (TokenKind::Punct, ")") => Some(b'('),
            (TokenKind::Punct, "]") => Some(b'['),
            _ => None,
        };
        if let Some(expected) = close_kind {
            if delim_stack.last().is_some_and(|&(k, _)| k == expected) {
                if let Some((_, open)) = delim_stack.pop() {
                    pair_close.insert(open, idx);
                }
                if expected == b'{' {
                    brace_stack.pop();
                }
            }
            innermost_brace.push(brace_stack.last().copied());
            continue;
        }
        innermost_brace.push(brace_stack.last().copied());
        match (tok.token.kind, text) {
            (TokenKind::TemplateHead, _) => delim_stack.push((b'T', idx)),
            (TokenKind::Punct, "{") => {
                delim_stack.push((b'{', idx));
                brace_stack.push(idx);
            }
            (TokenKind::Punct, "(") => delim_stack.push((b'(', idx)),
            (TokenKind::Punct, "[") => delim_stack.push((b'[', idx)),
            _ => {}
        }
    }

    FnDelimInfo {
        pair_close,
        innermost_brace,
    }
}

fn is_brace_object_literal(source: &str, tokens: &[MangleTok], open_brace: usize) -> bool {
    let Some(prev) = open_brace.checked_sub(1) else {
        return false;
    };
    let prev_tok = &tokens[prev].token;
    let prev_text = prev_tok.text(source);
    match prev_tok.kind {
        TokenKind::Punct => matches!(
            prev_text,
            "=" | "("
                | "["
                | ","
                | ":"
                | "?"
                | "&&"
                | "||"
                | "??"
                | "!"
                | "+"
                | "-"
                | "*"
                | "/"
                | "%"
                | "&"
                | "|"
                | "^"
                | "~"
                | "=="
                | "!="
                | "==="
                | "!=="
                | "+="
                | "-="
                | "&&="
                | "||="
                | "??="
                | "..."
        ),
        TokenKind::Ident => matches!(
            prev_text,
            "return" | "throw" | "yield" | "await" | "typeof" | "void" | "in" | "of" | "case"
        ),
        _ => false,
    }
}

fn is_object_method_name(ctx: &FnMangleCtx<'_>, idx: usize) -> bool {
    let source = ctx.source;
    let tokens = ctx.tokens;
    let body_end = ctx.span.body_end;
    if tokens[idx].token.kind != TokenKind::Ident
        || tokens[idx].enclosing_delim != Some(DelimKind::Brace)
    {
        return false;
    }
    let word = tokens[idx].token.text(source);
    if matches!(
        word,
        "if" | "for" | "while" | "switch" | "catch" | "with" | "function"
    ) {
        return false;
    }
    let prev_text = idx.checked_sub(1).map(|p| tokens[p].token.text(source));
    if !matches!(prev_text, Some("{" | "," | "async" | "*" | "get" | "set")) {
        return false;
    }
    let Some(open_brace) = ctx.delim.innermost_brace[idx - ctx.span.params_start] else {
        return false;
    };
    if !is_brace_object_literal(source, tokens, open_brace) {
        return false;
    }
    if idx + 1 > body_end
        || tokens[idx + 1].token.kind != TokenKind::Punct
        || tokens[idx + 1].token.text(source) != "("
    {
        return false;
    }
    ctx.delim.pair_close.get(&(idx + 1)).is_some_and(|&cp| {
        cp < body_end
            && tokens[cp + 1].token.kind == TokenKind::Punct
            && tokens[cp + 1].token.text(source) == "{"
    })
}

fn mark_idents_unsafe<'a>(
    source: &'a str,
    tokens: &[MangleTok],
    from: usize,
    to: usize,
    unsafe_names: &mut HashSet<&'a str>,
) {
    for idx in from..to {
        if tokens[idx].token.kind != TokenKind::Ident {
            continue;
        }
        let prev = idx.checked_sub(1).map(|p| tokens[p].token.text(source));
        if !matches!(prev, Some("." | "?.")) {
            unsafe_names.insert(tokens[idx].token.text(source));
        }
    }
}

fn collect_param_bindings<'a>(
    ctx: &FnMangleCtx<'a>,
    params_start: usize,
    params_end: usize,
    scope_end: usize,
    state: &mut FnBindingState<'a>,
) {
    let mut p = params_start + 1;
    while p < params_end {
        if ctx.tokens[p].token.kind == TokenKind::Punct
            && ctx.tokens[p].token.text(ctx.source) == "..."
        {
            p += 1;
        }
        if p >= params_end {
            break;
        }
        let tok = &ctx.tokens[p];
        let text = tok.token.text(ctx.source);
        if tok.token.kind == TokenKind::Ident {
            let next_ok = p + 1 == params_end
                || matches!(ctx.tokens[p + 1].token.text(ctx.source), "," | "=");
            if next_ok && !is_reserved_js_name(text) {
                state.bindings.entry(text).or_default().push((p, scope_end));
            }
        } else if tok.token.kind == TokenKind::Punct && matches!(text, "{" | "[") {
            if let Some(&close) = ctx.delim.pair_close.get(&p) {
                mark_idents_unsafe(
                    ctx.source,
                    ctx.tokens,
                    p + 1,
                    close,
                    &mut state.unsafe_names,
                );
            }
        }

        // Advance to the next depth-0 comma or `params_end`.
        let mut depth = 0usize;
        while p < params_end {
            let cur = &ctx.tokens[p];
            let cur_text = cur.token.text(ctx.source);
            if depth == 0 && cur.token.kind == TokenKind::Punct && cur_text == "," {
                p += 1;
                break;
            }
            step_flat_depth(&mut depth, cur.token.kind, cur_text);
            p += 1;
        }
    }
}

fn collect_fn_binding_spans<'a>(ctx: &FnMangleCtx<'a>, state: &mut FnBindingState<'a>) {
    let source = ctx.source;
    let tokens = ctx.tokens;
    let span = ctx.span;

    if span.paren_params {
        collect_param_bindings(
            ctx,
            span.params_start,
            span.params_end,
            span.body_end,
            state,
        );
    } else {
        let text = tokens[span.params_start].token.text(source);
        if !is_reserved_js_name(text) {
            state
                .bindings
                .entry(text)
                .or_default()
                .push((span.params_start, span.body_end));
        }
    }

    // Pre-scan nested function, object-method, and block-arrow headers so `active_fn_bodies`
    // accurately tracks the enclosing function body for any `var` declaration.
    let mut nested_fn_bodies: HashMap<usize, usize> = HashMap::new();
    for idx in (span.body_start + 1)..span.body_end {
        let tok = &tokens[idx];
        let text = tok.token.text(source);
        let prev_is_dot = matches!(tokens[idx - 1].token.text(source), "." | "?.");
        if tok.token.kind == TokenKind::Ident && !prev_is_dot {
            if text == "function" {
                let mut cursor = idx + 1;
                if cursor < span.body_end
                    && tokens[cursor].token.kind == TokenKind::Punct
                    && tokens[cursor].token.text(source) == "*"
                {
                    cursor += 1;
                }
                if cursor < span.body_end && tokens[cursor].token.kind == TokenKind::Ident {
                    cursor += 1;
                }
                let p_open = (cursor < span.body_end
                    && tokens[cursor].token.kind == TokenKind::Punct
                    && tokens[cursor].token.text(source) == "(")
                    .then_some(cursor);
                if let Some(po) = p_open {
                    if let Some(&pc) = ctx.delim.pair_close.get(&po) {
                        let b_open = pc + 1;
                        if b_open < span.body_end
                            && tokens[b_open].token.kind == TokenKind::Punct
                            && tokens[b_open].token.text(source) == "{"
                        {
                            if let Some(&b_close) = ctx.delim.pair_close.get(&b_open) {
                                collect_param_bindings(ctx, po, pc, b_close, state);
                                nested_fn_bodies.insert(b_open, b_close);
                            }
                        }
                    }
                }
            } else if is_object_method_name(ctx, idx) {
                let po = idx + 1;
                if let Some(&pc) = ctx.delim.pair_close.get(&po) {
                    let b_open = pc + 1;
                    if let Some(&b_close) = ctx.delim.pair_close.get(&b_open) {
                        collect_param_bindings(ctx, po, pc, b_close, state);
                        nested_fn_bodies.insert(b_open, b_close);
                    }
                }
            } else if idx + 2 < span.body_end
                && tokens[idx + 1].token.kind == TokenKind::Punct
                && tokens[idx + 1].token.text(source) == "=>"
                && tokens[idx + 2].token.kind == TokenKind::Punct
                && tokens[idx + 2].token.text(source) == "{"
            {
                if let Some(&b_close) = ctx.delim.pair_close.get(&(idx + 2)) {
                    if !is_reserved_js_name(text) {
                        state.bindings.entry(text).or_default().push((idx, b_close));
                    }
                    nested_fn_bodies.insert(idx + 2, b_close);
                }
            }
        } else if tok.token.kind == TokenKind::Punct && text == "(" {
            if let Some(&pc) = ctx.delim.pair_close.get(&idx) {
                if pc + 1 < span.body_end
                    && tokens[pc + 1].token.kind == TokenKind::Punct
                    && tokens[pc + 1].token.text(source) == "=>"
                {
                    let b_open = pc + 2;
                    if b_open < span.body_end
                        && tokens[b_open].token.kind == TokenKind::Punct
                        && tokens[b_open].token.text(source) == "{"
                    {
                        if let Some(&b_close) = ctx.delim.pair_close.get(&b_open) {
                            collect_param_bindings(ctx, idx, pc, b_close, state);
                            nested_fn_bodies.insert(b_open, b_close);
                        }
                    } else {
                        // Expression-body arrow: blacklist any destructured parameter identifiers.
                        for k in (idx + 1)..pc {
                            if tokens[k].token.kind == TokenKind::Punct
                                && matches!(tokens[k].token.text(source), "{" | "[")
                            {
                                if let Some(&close) = ctx.delim.pair_close.get(&k) {
                                    mark_idents_unsafe(
                                        source,
                                        tokens,
                                        k + 1,
                                        close.min(pc),
                                        &mut state.unsafe_names,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Main pass: collect `catch` and `const`/`let`/`var` bindings with exact lexical spans.
    let mut active_fn_bodies: Vec<(usize, usize)> = vec![(span.body_start, span.body_end)];
    for idx in (span.body_start + 1)..span.body_end {
        let tok = &tokens[idx];
        let text = tok.token.text(source);
        if tok.token.kind == TokenKind::Punct {
            if text == "{" {
                if let Some(&close) = nested_fn_bodies.get(&idx) {
                    active_fn_bodies.push((idx, close));
                }
            } else if text == "}" && active_fn_bodies.last().is_some_and(|&(_, e)| e == idx) {
                active_fn_bodies.pop();
            }
            continue;
        }
        if tok.token.kind != TokenKind::Ident
            || matches!(tokens[idx - 1].token.text(source), "." | "?.")
        {
            continue;
        }
        if text == "catch"
            && idx + 3 < span.body_end
            && tokens[idx + 1].token.kind == TokenKind::Punct
            && tokens[idx + 1].token.text(source) == "("
        {
            if let Some(&pc) = ctx.delim.pair_close.get(&(idx + 1)) {
                let b_open = pc + 1;
                if b_open < span.body_end
                    && tokens[b_open].token.kind == TokenKind::Punct
                    && tokens[b_open].token.text(source) == "{"
                {
                    if let Some(&b_close) = ctx.delim.pair_close.get(&b_open) {
                        if pc == idx + 3 && tokens[idx + 2].token.kind == TokenKind::Ident {
                            let name = tokens[idx + 2].token.text(source);
                            if !is_reserved_js_name(name) {
                                state
                                    .bindings
                                    .entry(name)
                                    .or_default()
                                    .push((idx + 2, b_close));
                            }
                        } else {
                            mark_idents_unsafe(
                                source,
                                tokens,
                                idx + 2,
                                pc,
                                &mut state.unsafe_names,
                            );
                        }
                    }
                }
            }
            continue;
        }
        if matches!(text, "const" | "let" | "var") {
            let is_var = text == "var";
            let is_for_head = idx >= span.body_start + 2
                && tokens[idx - 1].token.kind == TokenKind::Punct
                && tokens[idx - 1].token.text(source) == "("
                && (tokens[idx - 2].token.text(source) == "for"
                    || (idx >= span.body_start + 3
                        && tokens[idx - 2].token.text(source) == "await"
                        && tokens[idx - 3].token.text(source) == "for"));
            let scope = if is_var {
                active_fn_bodies.last().copied()
            } else if is_for_head {
                ctx.delim
                    .pair_close
                    .get(&(idx - 1))
                    .and_then(|&pc| find_stmt_end(ctx, pc + 1, 0))
                    .map(|end| (idx, end))
            } else {
                ctx.delim.innermost_brace[idx - span.params_start]
                    .and_then(|open| ctx.delim.pair_close.get(&open).map(|&close| (open, close)))
            };
            if let Some(scope_span) = scope {
                collect_var_decl_bindings(ctx, idx, scope_span, state);
            }
        }
    }
}

fn collect_var_decl_bindings<'a>(
    ctx: &FnMangleCtx<'a>,
    decl_idx: usize,
    scope: (usize, usize),
    state: &mut FnBindingState<'a>,
) {
    let source = ctx.source;
    let tokens = ctx.tokens;
    let limit = ctx.span.body_end;

    let mut p = decl_idx + 1;
    let mut depth = 0usize;
    let mut expect_binding = true;
    while p <= limit {
        let tok = &tokens[p];
        let text = tok.token.text(source);
        if expect_binding {
            if tok.token.kind == TokenKind::Ident {
                if !is_reserved_js_name(text) {
                    state.bindings.entry(text).or_default().push(scope);
                }
                expect_binding = false;
                p += 1;
                continue;
            }
            if tok.token.kind == TokenKind::Punct && matches!(text, "{" | "[") {
                if let Some(&close) = ctx.delim.pair_close.get(&p) {
                    mark_idents_unsafe(source, tokens, p + 1, close, &mut state.unsafe_names);
                    p = close + 1;
                    expect_binding = false;
                    continue;
                }
            }
            break;
        }
        if depth == 0 {
            if tok.token.kind == TokenKind::Punct {
                match text {
                    "," => {
                        expect_binding = true;
                        p += 1;
                        continue;
                    }
                    ";" | ")" | "}" => break,
                    _ => {}
                }
            } else if tok.token.kind == TokenKind::Ident {
                let prev_is_dot =
                    p > decl_idx + 1 && matches!(tokens[p - 1].token.text(source), "." | "?.");
                if !prev_is_dot
                    && matches!(
                        text,
                        "in" | "of"
                            | "const"
                            | "let"
                            | "var"
                            | "function"
                            | "return"
                            | "if"
                            | "for"
                            | "while"
                            | "switch"
                            | "try"
                            | "throw"
                            | "break"
                            | "continue"
                            | "else"
                            | "do"
                    )
                {
                    break;
                }
            }
            if p > decl_idx + 1 && is_asi_boundary(source, &tokens[p - 1].token, &tok.token) {
                break;
            }
        }
        step_flat_depth(&mut depth, tok.token.kind, text);
        p += 1;
    }
}

fn find_stmt_end(ctx: &FnMangleCtx<'_>, start: usize, depth: usize) -> Option<usize> {
    if depth > 32 || start > ctx.span.body_end {
        return None;
    }
    let source = ctx.source;
    let tokens = ctx.tokens;
    let limit = ctx.span.body_end;
    let first = &tokens[start];
    let text = first.token.text(source);
    if first.token.kind == TokenKind::Punct && text == "{" {
        return ctx
            .delim
            .pair_close
            .get(&start)
            .copied()
            .filter(|&e| e <= limit);
    }
    if first.token.kind == TokenKind::Ident {
        match text {
            "if" => {
                if start < limit && tokens[start + 1].token.text(source) == "(" {
                    let cp = *ctx.delim.pair_close.get(&(start + 1))?;
                    let then_end = find_stmt_end(ctx, cp + 1, depth + 1)?;
                    if then_end < limit
                        && tokens[then_end + 1].token.kind == TokenKind::Ident
                        && tokens[then_end + 1].token.text(source) == "else"
                    {
                        return find_stmt_end(ctx, then_end + 2, depth + 1);
                    }
                    return Some(then_end);
                }
                return None;
            }
            "for" | "while" | "with" => {
                let mut p_idx = start + 1;
                if text == "for"
                    && p_idx <= limit
                    && tokens[p_idx].token.kind == TokenKind::Ident
                    && tokens[p_idx].token.text(source) == "await"
                {
                    p_idx += 1;
                }
                if p_idx <= limit && tokens[p_idx].token.text(source) == "(" {
                    let cp = *ctx.delim.pair_close.get(&p_idx)?;
                    return find_stmt_end(ctx, cp + 1, depth + 1);
                }
                return None;
            }
            "do" => {
                let body_end = find_stmt_end(ctx, start + 1, depth + 1)?;
                if body_end + 2 <= limit
                    && tokens[body_end + 1].token.text(source) == "while"
                    && tokens[body_end + 2].token.text(source) == "("
                {
                    let cp = *ctx.delim.pair_close.get(&(body_end + 2))?;
                    if cp < limit && tokens[cp + 1].token.text(source) == ";" {
                        return Some(cp + 1);
                    }
                    return Some(cp);
                }
                return None;
            }
            "switch" => {
                if start < limit && tokens[start + 1].token.text(source) == "(" {
                    let cp = *ctx.delim.pair_close.get(&(start + 1))?;
                    if cp < limit && tokens[cp + 1].token.text(source) == "{" {
                        return ctx.delim.pair_close.get(&(cp + 1)).copied();
                    }
                }
                return None;
            }
            "try" => {
                if start < limit && tokens[start + 1].token.text(source) == "{" {
                    let mut end = *ctx.delim.pair_close.get(&(start + 1))?;
                    while end < limit && tokens[end + 1].token.kind == TokenKind::Ident {
                        match tokens[end + 1].token.text(source) {
                            "catch" => {
                                let mut b = end + 2;
                                if b <= limit && tokens[b].token.text(source) == "(" {
                                    b = *ctx.delim.pair_close.get(&b)? + 1;
                                }
                                if b <= limit && tokens[b].token.text(source) == "{" {
                                    end = *ctx.delim.pair_close.get(&b)?;
                                } else {
                                    return None;
                                }
                            }
                            "finally" => {
                                if end + 2 <= limit && tokens[end + 2].token.text(source) == "{" {
                                    end = *ctx.delim.pair_close.get(&(end + 2))?;
                                } else {
                                    return None;
                                }
                            }
                            _ => break,
                        }
                    }
                    return Some(end);
                }
                return None;
            }
            _ => {}
        }
    }

    let mut d = 0usize;
    for (idx, tok) in tokens.iter().enumerate().take(limit + 1).skip(start) {
        let t = tok.token.text(source);
        if d == 0 {
            if tok.token.kind == TokenKind::Punct {
                if t == ";" {
                    return Some(idx);
                }
                if t == "}" {
                    return (idx > start).then_some(idx - 1);
                }
            }
            if idx > start && is_asi_boundary(source, &tokens[idx - 1].token, &tok.token) {
                return None;
            }
        }
        step_flat_depth(&mut d, tok.token.kind, t);
    }
    None
}

fn is_asi_boundary(source: &str, prev: &jslex::Token, next: &jslex::Token) -> bool {
    if !jslex::contains_line_terminator(&source[prev.end..next.start]) {
        return false;
    }
    let prev_ends_expr = match prev.kind {
        TokenKind::Number
        | TokenKind::String
        | TokenKind::Regex
        | TokenKind::TemplateNoSub
        | TokenKind::TemplateTail => true,
        TokenKind::Punct => matches!(prev.text(source), ")" | "]" | "}" | "++" | "--"),
        TokenKind::Ident => !matches!(
            prev.text(source),
            "new"
                | "typeof"
                | "void"
                | "delete"
                | "await"
                | "yield"
                | "in"
                | "instanceof"
                | "of"
                | "async"
                | "return"
                | "throw"
                | "case"
                | "else"
                | "do"
        ),
        _ => false,
    };
    let next_starts_expr = matches!(
        next.kind,
        TokenKind::Ident
            | TokenKind::Number
            | TokenKind::String
            | TokenKind::TemplateNoSub
            | TokenKind::TemplateHead
    );
    prev_ends_expr && next_starts_expr
}

fn collect_local_edits_for_fn(
    source: &str,
    tokens: &[MangleTok],
    span: TopFnSpan,
    edits: &mut Vec<(usize, usize, String)>,
) {
    let delim = build_fn_delim_info(source, tokens, span.params_start, span.body_end);
    let ctx = FnMangleCtx {
        source,
        tokens,
        delim: &delim,
        span,
    };
    let mut state = FnBindingState {
        bindings: HashMap::new(),
        unsafe_names: HashSet::new(),
    };
    let mut all_var_idents: HashSet<&str> = HashSet::new();
    let mut var_occurrences: Vec<(usize, &str)> = Vec::new();

    for idx in span.params_start..=span.body_end {
        let tok = &tokens[idx];
        let text = tok.token.text(source);
        // Destructuring patterns (`{ a = 1 } = obj`, `[{ a = 1 }] = xs`, `for ({ a = 1 } of xs)`):
        // mark inner idents unsafe so shorthand keys and defaults are never renamed.
        if tok.token.kind == TokenKind::Punct && matches!(text, "{" | "[") {
            if let Some(&close) = delim.pair_close.get(&idx) {
                let followed_by_destr = close < span.body_end
                    && ((tokens[close + 1].token.kind == TokenKind::Punct
                        && tokens[close + 1].token.text(source) == "=")
                        || (tokens[close + 1].token.kind == TokenKind::Ident
                            && matches!(tokens[close + 1].token.text(source), "of" | "in")));
                if followed_by_destr {
                    mark_idents_unsafe(source, tokens, idx + 1, close, &mut state.unsafe_names);
                }
            }
            continue;
        }
        if tok.token.kind != TokenKind::Ident {
            continue;
        }
        let prev_text = (idx > span.params_start).then(|| tokens[idx - 1].token.text(source));
        let next_tok = (idx < span.body_end).then_some(&tokens[idx + 1]);
        let next_text = next_tok.map(|t| t.token.text(source));
        let in_brace = tok.enclosing_delim == Some(DelimKind::Brace);

        let prev_is_dot = matches!(prev_text, Some("." | "?."));
        let is_obj_key = in_brace && matches!(prev_text, Some("{" | ",")) && next_text == Some(":");
        let is_method = is_object_method_name(&ctx, idx);
        let is_prop_mod = in_brace
            && matches!(prev_text, Some("{" | ","))
            && matches!(text, "get" | "set" | "async")
            && next_tok.is_some_and(|n| {
                matches!(
                    n.token.kind,
                    TokenKind::Ident | TokenKind::String | TokenKind::Number
                ) || (n.token.kind == TokenKind::Punct && matches!(n.token.text(source), "[" | "*"))
            });
        if prev_is_dot || is_obj_key || is_method || is_prop_mod {
            continue;
        }

        if matches!(text, "eval" | "with" | "class" | "arguments") {
            return;
        }
        all_var_idents.insert(text);

        let is_shorthand = in_brace
            && matches!(prev_text, Some("{" | ","))
            && matches!(next_text, Some("," | "}"));
        let is_label = next_text == Some(":")
            && matches!(prev_text, Some(";" | "}" | ")" | "else" | "do" | ":"));
        if is_shorthand || is_label || matches!(prev_text, Some("break" | "continue" | "function"))
        {
            state.unsafe_names.insert(text);
        }
        var_occurrences.push((idx, text));
    }

    collect_fn_binding_spans(&ctx, &mut state);
    if state.bindings.is_empty() {
        return;
    }

    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for &(idx, word) in &var_occurrences {
        if let Some(spans) = state.bindings.get(word) {
            if spans.iter().any(|&(s, e)| idx >= s && idx <= e) {
                *counts.entry(word).or_insert(0) += 1;
            } else {
                state.unsafe_names.insert(word);
            }
        }
    }
    for bad in state.unsafe_names {
        counts.remove(bad);
    }
    counts.retain(|word, _| word.len() > 1);
    if counts.is_empty() {
        return;
    }

    if let Some(name_idx) = span.name_idx {
        all_var_idents.insert(tokens[name_idx].token.text(source));
    }
    let ranked = rank_by_savings(counts);

    let mut name_gen = ShortNameGen::new(MangleScope::Module, &all_var_idents);
    let mut local_renames: HashMap<&str, String> = HashMap::with_capacity(ranked.len());
    for (orig, _count) in ranked {
        let short = name_gen.next_name();
        if short.len() < orig.len() {
            local_renames.insert(orig, short);
        }
    }
    if local_renames.is_empty() {
        return;
    }

    for &(idx, word) in &var_occurrences {
        if let Some(short) = local_renames.get(word) {
            edits.push((
                tokens[idx].token.start,
                tokens[idx].token.end,
                short.clone(),
            ));
        }
    }
}

fn rank_by_savings<'a>(counts: BTreeMap<&'a str, usize>) -> Vec<(&'a str, usize)> {
    let mut ranked: Vec<(&'a str, usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| {
        let score_a = a.1 * a.0.len().saturating_sub(1);
        let score_b = b.1 * b.0.len().saturating_sub(1);
        score_b.cmp(&score_a).then_with(|| a.0.cmp(b.0))
    });
    ranked
}

struct ShortNameGen<'a> {
    scope: MangleScope,
    forbidden: &'a HashSet<&'a str>,
    next_index: usize,
}

impl<'a> ShortNameGen<'a> {
    fn new(scope: MangleScope, forbidden: &'a HashSet<&'a str>) -> Self {
        Self {
            scope,
            forbidden,
            next_index: 0,
        }
    }

    fn next_name(&mut self) -> String {
        const IDENT_FIRST: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_$";
        const IDENT_REST: &[u8] =
            b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$";
        const BASE62: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

        loop {
            let candidate = match self.scope {
                MangleScope::Module => encode_ident("", IDENT_FIRST, IDENT_REST, self.next_index),
                MangleScope::InlinePrelude => encode_ident("$_", BASE62, BASE62, self.next_index),
            };
            self.next_index += 1;
            if !is_reserved_js_name(&candidate) && !self.forbidden.contains(candidate.as_str()) {
                return candidate;
            }
        }
    }
}

fn encode_ident(prefix: &str, first: &[u8], rest: &[u8], mut n: usize) -> String {
    let mut out = String::from(prefix);
    if n < first.len() {
        out.push(first[n] as char);
        return out;
    }
    n -= first.len();
    out.push(first[n % first.len()] as char);
    n /= first.len();
    loop {
        out.push(rest[n % rest.len()] as char);
        n /= rest.len();
        if n == 0 {
            break;
        }
        n -= 1;
    }
    out
}

fn is_reserved_js_name(word: &str) -> bool {
    ident::is_reserved(word)
        || matches!(
            word,
            "as" | "async"
                | "eval"
                | "from"
                | "get"
                | "of"
                | "set"
                | "undefined"
                | "NaN"
                | "Infinity"
                | "arguments"
                | "__rt"
        )
}

/// Collects non-trivia tokens with brace depth and delimiter stack context using
/// [`rcgjs_object::jslex::Lexer`].
pub(super) fn collect_mangle_tokens(source: &str) -> Vec<MangleTok> {
    let mut tokens: Vec<MangleTok> = Vec::with_capacity(source.len() / 6);
    let mut brace_depth = 0usize;
    let mut delim_stack: Vec<DelimKind> = Vec::new();

    jslex::for_each_non_trivia_token(source, |token, text| {
        let enclosing_delim = delim_stack.last().copied();
        let mut tok_depth = brace_depth;
        let mut post_brace_inc = false;
        match (token.kind, text) {
            (TokenKind::TemplateHead, _) => {
                post_brace_inc = true;
                delim_stack.push(DelimKind::TemplateExpr);
            }
            (TokenKind::TemplateMiddle, _) => {
                tok_depth = brace_depth.saturating_sub(1);
            }
            (TokenKind::TemplateTail, _) => {
                brace_depth = brace_depth.saturating_sub(1);
                tok_depth = brace_depth;
                if delim_stack.last() == Some(&DelimKind::TemplateExpr) {
                    delim_stack.pop();
                }
            }
            (TokenKind::Punct, "{") => {
                let is_export = tokens.last().is_some_and(|t| {
                    t.token.kind == TokenKind::Ident && t.token.text(source) == "export"
                });
                post_brace_inc = true;
                delim_stack.push(if is_export {
                    DelimKind::ExportBrace
                } else {
                    DelimKind::Brace
                });
            }
            (TokenKind::Punct, "}") => {
                brace_depth = brace_depth.saturating_sub(1);
                tok_depth = brace_depth;
                if matches!(
                    delim_stack.last(),
                    Some(DelimKind::Brace | DelimKind::ExportBrace)
                ) {
                    delim_stack.pop();
                }
            }
            (TokenKind::Punct, "(") => delim_stack.push(DelimKind::Paren),
            (TokenKind::Punct, ")") if delim_stack.last() == Some(&DelimKind::Paren) => {
                delim_stack.pop();
            }
            (TokenKind::Punct, "[") => delim_stack.push(DelimKind::Bracket),
            (TokenKind::Punct, "]") if delim_stack.last() == Some(&DelimKind::Bracket) => {
                delim_stack.pop();
            }
            _ => {}
        }
        tokens.push(MangleTok {
            token,
            brace_depth: tok_depth,
            enclosing_delim,
        });
        if post_brace_inc {
            brace_depth += 1;
        }
    });

    tokens
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PrevToken {
    Start,
    RegexKeyword,
    IdentOrNum,
    CloseDelim,
    CloseBrace,
    StringOrRe,
    Plus,
    Minus,
    IncDec,
    Slash,
}

impl PrevToken {
    const fn may_end_stmt(self) -> bool {
        matches!(
            self,
            Self::IdentOrNum
                | Self::RegexKeyword
                | Self::CloseDelim
                | Self::CloseBrace
                | Self::StringOrRe
                | Self::IncDec
        )
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum NextSep {
    Other,
    Word,
    Regex,
}

struct JsMinifier<'a> {
    source: &'a str,
    out: String,
    prev: PrevToken,
    prev_restricted_nl: bool,
    prev_ended_word: bool,
    prev_ended_digit: bool,
    prev_was_dot: bool,
    pending_space: bool,
    pending_newline: bool,
}

impl<'a> JsMinifier<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            source,
            out: String::with_capacity(source.len() / 2),
            prev: PrevToken::Start,
            prev_restricted_nl: false,
            prev_ended_word: false,
            prev_ended_digit: false,
            prev_was_dot: false,
            pending_space: false,
            pending_newline: false,
        }
    }

    fn finish(mut self) -> String {
        if !self.out.is_empty() && !self.out.ends_with('\n') {
            self.out.push('\n');
        }
        self.out
    }

    fn emit_separator(&mut self, next_ch: u8, next: NextSep) {
        if self.out.is_empty() {
            self.pending_space = false;
            self.pending_newline = false;
            return;
        }
        let keep_newline = self.pending_newline
            && (self.prev_restricted_nl
                || (self.prev.may_end_stmt()
                    && !matches!(
                        next_ch,
                        b';' | b',' | b')' | b']' | b'}' | b'.' | b':' | b'?'
                    )));
        if keep_newline {
            self.out.push('\n');
        } else if self.pending_space || self.pending_newline {
            let need_space = (self.prev_ended_word && next == NextSep::Word)
                || (self.prev == PrevToken::Plus && next_ch == b'+')
                || (self.prev == PrevToken::Minus && next_ch == b'-')
                || (self.prev == PrevToken::IncDec && matches!(next_ch, b'+' | b'-'))
                || (self.prev == PrevToken::Slash && matches!(next_ch, b'/' | b'*'))
                || (self.prev == PrevToken::RegexKeyword && next == NextSep::Regex)
                || (self.prev_ended_digit && next_ch == b'.');
            if need_space {
                self.out.push(' ');
            }
        }
        self.pending_space = false;
        self.pending_newline = false;
    }

    fn reset_prev(&mut self, prev: PrevToken) {
        self.prev = prev;
        self.prev_restricted_nl = false;
        self.prev_ended_word = false;
        self.prev_ended_digit = false;
        self.prev_was_dot = false;
    }

    fn run(&mut self) {
        for tok in jslex::Lexer::new(self.source) {
            let text = tok.text(self.source);
            match tok.kind {
                TokenKind::Newline => {
                    self.pending_newline = true;
                    self.pending_space = true;
                }
                TokenKind::Whitespace | TokenKind::LineComment => {
                    self.pending_space = true;
                }
                TokenKind::BlockComment => {
                    if jslex::contains_line_terminator(text) {
                        self.pending_newline = true;
                    }
                    self.pending_space = true;
                }
                TokenKind::String | TokenKind::TemplateNoSub => {
                    self.emit_separator(text.as_bytes()[0], NextSep::Other);
                    self.out.push_str(text);
                    self.reset_prev(PrevToken::StringOrRe);
                }
                TokenKind::TemplateHead => {
                    self.emit_separator(b'`', NextSep::Other);
                    self.out.push_str(text);
                    self.reset_prev(PrevToken::Start);
                }
                TokenKind::TemplateMiddle => {
                    self.pending_space = false;
                    self.pending_newline = false;
                    self.out.push_str(text);
                    self.reset_prev(PrevToken::Start);
                }
                TokenKind::TemplateTail => {
                    self.pending_space = false;
                    self.pending_newline = false;
                    self.out.push_str(text);
                    self.reset_prev(PrevToken::StringOrRe);
                }
                TokenKind::Regex => {
                    self.emit_separator(b'/', NextSep::Regex);
                    self.out.push_str(text);
                    self.reset_prev(PrevToken::StringOrRe);
                }
                TokenKind::Number => {
                    self.emit_separator(text.as_bytes()[0], NextSep::Word);
                    self.out.push_str(text);
                    self.prev = PrevToken::IdentOrNum;
                    self.prev_restricted_nl = false;
                    self.prev_ended_word = true;
                    self.prev_ended_digit = text.as_bytes().last().is_some_and(u8::is_ascii_digit);
                    self.prev_was_dot = false;
                }
                TokenKind::Ident => {
                    self.emit_separator(text.as_bytes()[0], NextSep::Word);
                    self.out.push_str(text);
                    self.prev_restricted_nl = !self.prev_was_dot
                        && matches!(text, "return" | "throw" | "break" | "continue" | "yield");
                    self.prev = if !self.prev_was_dot && jslex::is_regex_preceding_keyword(text) {
                        PrevToken::RegexKeyword
                    } else {
                        PrevToken::IdentOrNum
                    };
                    self.prev_ended_word = true;
                    self.prev_ended_digit = false;
                    self.prev_was_dot = false;
                }
                TokenKind::Punct => {
                    self.emit_separator(text.as_bytes()[0], NextSep::Other);
                    self.out.push_str(text);
                    let next_prev = match text {
                        "}" => PrevToken::CloseBrace,
                        ")" | "]" => PrevToken::CloseDelim,
                        "+" => PrevToken::Plus,
                        "-" => PrevToken::Minus,
                        "++" | "--" => PrevToken::IncDec,
                        "/" => PrevToken::Slash,
                        _ => PrevToken::Start,
                    };
                    self.reset_prev(next_prev);
                    self.prev_was_dot = matches!(text, "." | "?.");
                }
            }
        }
    }
}
