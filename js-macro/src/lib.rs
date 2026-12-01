//! Writes a JavaScript expression into a Rust one, with explicit `#{expr}` interpolation holes for
//! every Rust value crossing into JavaScript.
//!
//! ```ignore
//! let obj = mires::js!({
//!     onClick: #{cb},
//!     class: #{cls},
//!     count: #{n + 1},
//! });
//! ```
//!
//! Every identifier outside `#{...}` stays verbatim JavaScript — `document`, `console`, `Math`,
//! `class`, `default`, `onClick`, and private fields like `obj.#priv` need no `globalThis.` prefix
//! and never accidentally capture Rust bindings. Every `#{expr}` hole parses as a Rust expression
//! and fills an ordered capture slot (`_$js0`, `_$js1`, ...), lowered by `rustc_codegen_js` with
//! no extra backend machinery.
//!
//! # Token mode and raw-string verbatim mode
//!
//! Ordinarily the block is written directly as Rust tokens and reconstructed into JavaScript while
//! preserving punctuation adjacency (`?.`, `===`, `a - -b`, `obj.#priv`).
//!
//! Because Rust's lexer runs first, JavaScript syntax that Rust's lexer rejects — such as backtick
//! template literals, single-quoted multi-character strings, or JavaScript comments — can be
//! written as a single raw string literal instead:
//!
//! ```ignore
//! let text = mires::js!(r#"`${#{a}} of ${#{b}}`"#);
//! ```
//!
//! In raw-string mode, `#{expr}` holes are recognized in JavaScript code positions (including
//! inside template `${ ... }` substitutions) and ignored inside quoted strings, comments, regular
//! expression literals, and literal template text. A plain `"..."` string literal is an ordinary
//! JavaScript string expression, not the verbatim form.
//!
//! # Two entry points
//!
//! * [`js!`] is the standalone raw proc macro for `#![no_std]` / `mini_core` / low-level backend
//!   tests that do not depend on `mires-js`. Its marker function is generic over capture and return
//!   types.
//! * [`__js_checked!`] is the internal entry point behind `mires::js!`. It takes `<rt_path>; <js>`
//!   (for example `$crate::__export; ...`), coerces every `#{expr}` hole via
//!   `::core::convert::Into::<#rt::JsValue>::into(#expr)`, and returns `#rt::JsValue` directly so
//!   call sites infer `JsValue` without type annotations and cannot leak owning Rust values like
//!   `String` or `Vec<T>`.

mod lexer;

use mires_marker_abi::block;
use proc_macro2::{Delimiter, Spacing, Span, TokenStream, TokenTree};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::spanned::Spanned;

/// Message emitted in the placeholder marker body on non-`mires` targets.
///
/// Must contain no `{}` braces because `::core::unreachable!` parses it as a format string.
const UNREACHABLE_MSG: &str = "a `js!` block is only available on the mires JS target";

/// Writes a raw JavaScript expression with explicit `#{expr}` interpolation holes.
///
/// Prefer `mires::js!` in application code: it delegates to [`__js_checked!`] so every capture is
/// type-checked via `Into<JsValue>` and the expression's return type infers as `JsValue`.
#[proc_macro]
pub fn js(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match Js::parse(input.into()) {
        Ok(js) => js.expand_raw().into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Internal type-checked entry point invoked by `mires::js!`.
///
/// Expects `<rt_path>; <js_tokens>` where `<rt_path>` re-exports `JsValue`. Every `#{expr}` hole
/// is converted through `::core::convert::Into::<#rt::JsValue>::into(#expr)` and the block returns
/// `#rt::JsValue`.
#[doc(hidden)]
#[proc_macro]
pub fn __js_checked(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match syn::parse::<CheckedInput>(input).and_then(|checked| {
        let js = Js::parse(checked.body)?;
        Ok(js.expand_checked(&checked.rt))
    }) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Parsed input to [`__js_checked!`]: `<rt_path>; <js_tokens>`.
struct CheckedInput {
    rt: syn::Path,
    body: TokenStream,
}

impl Parse for CheckedInput {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let rt: syn::Path = input.parse()?;
        let _semi: syn::Token![;] = input.parse()?;
        let body: TokenStream = input.parse()?;
        Ok(Self { rt, body })
    }
}

/// One validated `js!{}` block with its substituted JavaScript text and parsed Rust hole
/// expressions.
pub(crate) struct Js {
    /// JavaScript expression text with every `#{expr}` hole replaced by `_$js{i}`.
    source: String,
    /// Rust expressions parsed from each `#{expr}` hole, in slot order.
    captures: Vec<syn::Expr>,
}

impl Js {
    /// Parses a block's tokens (either verbatim raw-string form or token-stream form), extracts
    /// every `#{expr}` hole as a [`syn::Expr`], and validates the JavaScript expression.
    pub(crate) fn parse(input: TokenStream) -> syn::Result<Self> {
        let span = input.span();
        if input.is_empty() {
            return Err(syn::Error::new(
                span,
                "`js!{}` takes one JavaScript expression",
            ));
        }

        // A raw string literal is the verbatim form. A plain `"..."` literal is an ordinary
        // JavaScript string expression, keeping the two forms unambiguous.
        if let Some(literal) = raw_string(&input) {
            let text: syn::LitStr = syn::parse2(literal)?;
            return Self::parse_raw(&text);
        }

        let mut builder = SourceBuilder::new();
        builder.write_tokens(input)?;
        lexer::validate(&builder.out, &builder.slot_ranges)
            .map_err(|why| syn::Error::new(span, why))?;

        Ok(Self {
            source: builder.out,
            captures: builder.captures,
        })
    }

    fn parse_raw(text: &syn::LitStr) -> syn::Result<Self> {
        let raw_span = text.span();
        let extracted = lexer::extract_raw_holes(&text.value())
            .map_err(|why| syn::Error::new(raw_span, why))?;
        lexer::validate(&extracted.text, &extracted.slot_ranges)
            .map_err(|why| syn::Error::new(raw_span, why))?;

        let mut captures = Vec::with_capacity(extracted.holes.len());
        for hole_src in extracted.holes {
            if hole_src.trim().is_empty() {
                return Err(syn::Error::new(
                    raw_span,
                    "expected a Rust expression inside `#{...}`",
                ));
            }
            let hole_tokens: TokenStream = hole_src.parse().map_err(|err| {
                syn::Error::new(
                    raw_span,
                    format!("invalid Rust expression in `#{{{hole_src}}}`: {err}"),
                )
            })?;
            // Preserve the raw string literal's call-site hygiene and span so holes work when
            // forwarded through `macro_rules! js` to `__js_checked!`.
            let expr: syn::Expr = syn::parse2(respan(hole_tokens, raw_span)).map_err(|err| {
                syn::Error::new(
                    raw_span,
                    format!("invalid Rust expression in `#{{{hole_src}}}`: {err}"),
                )
            })?;
            captures.push(expr);
        }

        Ok(Self {
            source: extracted.text,
            captures,
        })
    }

    /// Encodes the `link_section` payload carried on the marker function.
    pub(crate) fn section(&self) -> String {
        block::Block {
            slots: self.captures.len(),
            text: self.source.clone(),
        }
        .encode()
    }

    /// Expands the standalone raw [`js!`] marker block (generic over captures and return type).
    pub(crate) fn expand_raw(&self) -> TokenStream {
        let section = self.section();
        let types: Vec<syn::Ident> = (0..self.captures.len())
            .map(|index| format_ident!("__JsCapture{index}"))
            .collect();
        let parameters: Vec<syn::Ident> = (0..self.captures.len())
            .map(|index| format_ident!("__js_capture{index}"))
            .collect();
        let captures = &self.captures;
        let unreachable = UNREACHABLE_MSG;

        quote! {{
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            mod __mires_js_block_mod {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by rustc_codegen_js"
                )]
                pub(super) fn __mires_js_block<__JsBlock #(, #types)*>(
                    #(#parameters: #types),*
                ) -> __JsBlock {
                    ::core::unreachable!(#unreachable)
                }
            }
            __mires_js_block_mod::__mires_js_block(#(#captures),*)
        }}
    }

    /// Expands the type-checked [`__js_checked!`] marker block (`Into<JsValue>` captures and
    /// `JsValue` return type).
    pub(crate) fn expand_checked(&self, rt: &syn::Path) -> TokenStream {
        let section = self.section();
        let parameters: Vec<syn::Ident> = (0..self.captures.len())
            .map(|index| format_ident!("__js_capture{index}"))
            .collect();
        let captures = &self.captures;
        let unreachable = UNREACHABLE_MSG;

        quote! {{
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            mod __mires_js_block_mod {
                #[cfg_attr(mires, unsafe(link_section = #section))]
                #[inline(never)]
                #[allow(
                    unused_variables,
                    reason = "marker body is a placeholder lowered by rustc_codegen_js"
                )]
                pub(super) fn __mires_js_block(
                    #(#parameters: #rt::JsValue),*
                ) -> #rt::JsValue {
                    ::core::unreachable!(#unreachable)
                }
            }
            __mires_js_block_mod::__mires_js_block(
                #(::core::convert::Into::<#rt::JsValue>::into(#captures)),*
            )
        }}
    }
}

/// Re-spans every token in `tokens` recursively to `span`, preserving caller hygiene when a raw
/// string literal is forwarded through a declarative wrapper macro such as `mires::js!`.
fn respan(tokens: TokenStream, span: Span) -> TokenStream {
    tokens
        .into_iter()
        .map(|tt| match tt {
            TokenTree::Group(group) => {
                let mut rebuilt =
                    proc_macro2::Group::new(group.delimiter(), respan(group.stream(), span));
                rebuilt.set_span(span);
                TokenTree::Group(rebuilt)
            }
            mut other => {
                other.set_span(span);
                other
            }
        })
        .collect()
}

/// Returns the single raw string literal a verbatim block is written as, if that is what `input`
/// consists of (unwrapping any invisible `Delimiter::None` macro group).
fn raw_string(input: &TokenStream) -> Option<TokenStream> {
    let mut tokens = input.clone().into_iter();
    let first = tokens.next()?;
    if tokens.next().is_some() {
        return None;
    }
    match first {
        TokenTree::Literal(literal) => {
            let text = literal.to_string();
            if text.starts_with("r\"") || text.starts_with("r#") {
                Some(TokenStream::from(TokenTree::Literal(literal)))
            } else {
                None
            }
        }
        TokenTree::Group(group) if group.delimiter() == Delimiter::None => {
            raw_string(&group.stream())
        }
        _ => None,
    }
}

/// Whether `tokens[index]` followed by `tokens[index + 1]` is an explicit `#{...}` hole.
fn is_hole_at(tokens: &[TokenTree], index: usize) -> bool {
    matches!(
        (tokens.get(index), tokens.get(index + 1)),
        (Some(TokenTree::Punct(p)), Some(TokenTree::Group(g)))
            if p.as_char() == '#' && g.delimiter() == Delimiter::Brace
    )
}

/// Reconstructs JavaScript source text from Rust tokens while substituting every explicit
/// `#{expr}` hole with its ordered slot name (`_$js0`, `_$js1`, ...).
///
/// Punctuation adjacency is preserved via [`Spacing::Joint`], so `?.`, `===`, and `obj.#priv` stay
/// intact while `a - -b` stays separated. Because `#{expr}` represents a value slot rather than a
/// punctuation character, a preceding `Spacing::Alone` punctuation mark does not emit an extra
/// space before `#{expr}`, whereas a preceding word does (`return #{x}` -> `return _$js0`).
struct SourceBuilder {
    out: String,
    char_len: usize,
    captures: Vec<syn::Expr>,
    slot_ranges: Vec<(usize, usize)>,
    word: bool,
}

impl SourceBuilder {
    fn new() -> Self {
        Self {
            out: String::new(),
            char_len: 0,
            captures: Vec::new(),
            slot_ranges: Vec::new(),
            word: false,
        }
    }

    fn push_char(&mut self, ch: char) {
        self.out.push(ch);
        self.char_len += 1;
    }

    fn push_str(&mut self, text: &str) {
        self.out.push_str(text);
        self.char_len += text.chars().count();
    }

    fn push_hole(&mut self, stream: TokenStream, span: Span) -> syn::Result<()> {
        if stream.is_empty() {
            return Err(syn::Error::new(
                span,
                "expected a Rust expression inside `#{...}`",
            ));
        }
        let expr: syn::Expr = syn::parse2(stream)?;
        if self.word {
            self.push_char(' ');
        }
        let slot_start = self.char_len;
        let slot = block::slot_name(self.captures.len());
        self.push_str(&slot);
        let slot_end = self.char_len;
        self.slot_ranges.push((slot_start, slot_end));
        self.captures.push(expr);
        self.word = true;
        Ok(())
    }

    fn write_tokens(&mut self, stream: TokenStream) -> syn::Result<()> {
        let tokens: Vec<TokenTree> = stream.into_iter().collect();
        let mut index = 0;
        while index < tokens.len() {
            if is_hole_at(&tokens, index) {
                let TokenTree::Group(group) = &tokens[index + 1] else {
                    unreachable!("is_hole_at verified brace group");
                };
                self.push_hole(group.stream(), group.span())?;
                index += 2;
                continue;
            }

            match &tokens[index] {
                TokenTree::Group(group) => {
                    let (open, close) = match group.delimiter() {
                        Delimiter::Parenthesis => ("(", ")"),
                        Delimiter::Brace => ("{", "}"),
                        Delimiter::Bracket => ("[", "]"),
                        Delimiter::None => ("", ""),
                    };
                    self.push_str(open);
                    if group.delimiter() != Delimiter::None {
                        self.word = false;
                    }
                    self.write_tokens(group.stream())?;
                    self.push_str(close);
                    if group.delimiter() != Delimiter::None {
                        self.word = false;
                    }
                }
                TokenTree::Ident(ident) => {
                    if self.word {
                        self.push_char(' ');
                    }
                    self.push_str(&ident.to_string());
                    self.word = true;
                }
                TokenTree::Literal(literal) => {
                    if self.word {
                        self.push_char(' ');
                    }
                    self.push_str(&literal.to_string());
                    self.word = true;
                }
                TokenTree::Punct(punct) => {
                    self.push_char(punct.as_char());
                    let apart = punct.spacing() == Spacing::Alone;
                    let next_is_js_punct = tokens.get(index + 1).is_some_and(|next| {
                        matches!(next, TokenTree::Punct(_)) && !is_hole_at(&tokens, index + 1)
                    });
                    if apart && next_is_js_punct {
                        self.push_char(' ');
                    }
                    self.word = false;
                }
            }
            index += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(block: &str) -> TokenStream {
        block.parse().expect("the block lexes as Rust tokens")
    }

    fn source(block: &str) -> String {
        Js::parse(tokens(block)).expect("it parses").source
    }

    fn section(block: &str) -> String {
        Js::parse(tokens(block)).expect("it parses").section()
    }

    fn error(block: &str) -> String {
        Js::parse(tokens(block))
            .map(|js| js.section())
            .expect_err("it is refused")
            .to_string()
    }

    #[test]
    fn tokens_reconstruct_verbatim_js_without_implicit_captures() {
        assert_eq!(source("a.b"), "a.b");
        assert_eq!(source("a?.b"), "a?.b");
        assert_eq!(source("r => r.text()"), "r=>r.text()");
        assert_eq!(source("new X(y)"), "new X(y)");
        assert_eq!(r#"{"content-type":v}"#, source(r#"{ "content-type": v }"#));
        assert_eq!(source("a === b"), "a===b");
        assert_eq!(source("a ?? b"), "a??b");
        assert_eq!(source("a - -b"), "a- -b");
        assert_eq!(source("a-- - b"), "a-- -b");
        assert_eq!(source("a.$x"), "a.$x");
        assert_eq!(source("typeof x"), "typeof x");
        // No implicit captures: host globals and JS identifiers stay verbatim with 0 slots.
        assert_eq!(
            section("document.getElementById(id)"),
            "rcgjs.js.1.0.document.getElementById(id)"
        );
        assert_eq!(
            section("console.log(Math.PI)"),
            "rcgjs.js.1.0.console.log(Math.PI)"
        );
        assert_eq!(section(r#"$(".x")"#), r#"rcgjs.js.1.0.$(".x")"#);
    }

    #[test]
    fn explicit_holes_support_arbitrary_expressions_and_preserve_spacing() {
        assert_eq!(section("a + #{b}"), "rcgjs.js.1.1.a+_$js0");
        assert_eq!(section("a+#{b}"), "rcgjs.js.1.1.a+_$js0");
        assert_eq!(section("#{a} * #{b}"), "rcgjs.js.1.2._$js0*_$js1");
        assert_eq!(section("#{a} + #{a}"), "rcgjs.js.1.2._$js0+_$js1");
        assert_eq!(section("#{a} - -#{b}"), "rcgjs.js.1.2._$js0- -_$js1");
        assert_eq!(section("typeof #{x}"), "rcgjs.js.1.1.typeof _$js0");
        assert_eq!(
            section("(() => { return #{x}; })()"),
            "rcgjs.js.1.1.(()=>{return _$js0;})()"
        );
        assert_eq!(
            section("#{x} instanceof Error"),
            "rcgjs.js.1.1._$js0 instanceof Error"
        );
        assert_eq!(
            section(
                r#"fetch(#{url}, { method: "POST", headers: { "content-type": #{kind} }, body: #{body} })"#
            ),
            r#"rcgjs.js.1.3.fetch(_$js0,{method:"POST",headers:{"content-type":_$js1},body:_$js2})"#,
        );
        // Arbitrary Rust expressions inside `#{...}`.
        let js = Js::parse(tokens(
            "{ onClick: #{cb}, class: #{class}, count: #{a + b} }",
        ))
        .expect("it parses");
        assert_eq!(
            js.section(),
            "rcgjs.js.1.3.{onClick:_$js0,class:_$js1,count:_$js2}"
        );
        assert_eq!(js.captures.len(), 3);
    }

    #[test]
    fn js_private_fields_pass_through_untouched() {
        assert_eq!(source("obj.#priv"), "obj.#priv");
        assert_eq!(
            section("obj.#priv + #{delta}"),
            "rcgjs.js.1.1.obj.#priv+_$js0"
        );
    }

    #[test]
    fn raw_string_verbatim_form_supports_templates_comments_and_explicit_holes() {
        assert_eq!(
            section(r##"r#"`${#{a}} of ${#{b}}`"# "##),
            "rcgjs.js.1.2.`${_$js0} of ${_$js1}`"
        );
        assert_eq!(
            section(r##"r#"`${#{a + 1}} of ${#{format!("{b}")}}`"#"##),
            "rcgjs.js.1.2.`${_$js0} of ${_$js1}`"
        );
        // Plain `"..."` is an ordinary JS string expression, not verbatim mode.
        assert_eq!(source(r#""a + b""#), "\"a + b\"");
        assert_eq!(section(r#""a + b""#), "rcgjs.js.1.0.\"a + b\"");
        // Literal `#{...}` inside quoted JS strings inside raw-string mode is untouched.
        assert_eq!(
            section(r###"r##""#{not_a_hole}" + #{real}"##"###),
            r##"rcgjs.js.1.1."#{not_a_hole}" + _$js0"##
        );
        // Comments survive verbatim mode and ignore `#{...}` inside comments.
        assert_eq!(
            section(
                r##"r#"#{a} // #{ignored}
+ #{b}"#"##
            ),
            "rcgjs.js.1.2._$js0 // #{ignored}\\n+ _$js1"
        );
    }

    #[test]
    fn raw_expansion_uses_outer_allow_on_mod_not_inner_block_attribute() {
        let text = Js::parse(tokens("Math.max(#{a}, #{b + 1})"))
            .expect("it parses")
            .expand_raw()
            .to_string();
        assert!(
            !text.contains("# ! [allow"),
            "must never emit unstable inner block attribute:\n{text}"
        );
        assert!(
            !text.contains("allow (unsafe_code"),
            "must never emit allow(unsafe_code), which breaks #![forbid(unsafe_code)]:\n{text}"
        );
        assert!(text.contains("allow (unexpected_cfgs"), "{text}");
        assert!(text.contains("mod __mires_js_block_mod"), "{text}");
        assert!(
            text.contains("__mires_js_block_mod :: __mires_js_block (a , b + 1)"),
            "{text}"
        );
        assert!(text.contains("__JsCapture0"), "{text}");
        assert!(text.contains("__JsCapture1"), "{text}");
        assert!(!text.contains("__JsCapture2"), "{text}");
        assert!(text.contains("inline (never)"), "{text}");
        assert!(
            text.contains(
                r#"cfg_attr (mires , unsafe (link_section = "rcgjs.js.1.2.Math.max(_$js0,_$js1)"))"#
            ),
            "{text}"
        );
        assert!(
            text.contains("a `js!` block is only available on the mires JS target"),
            "{text}"
        );
    }

    #[test]
    fn checked_expansion_converts_captures_via_into_js_value_and_returns_js_value() {
        let rt: syn::Path = syn::parse_str("::mires::__export").expect("path parses");
        let text = Js::parse(tokens("{ onClick: #{cb}, class: #{cls}, count: #{n + 1} }"))
            .expect("it parses")
            .expand_checked(&rt)
            .to_string();
        assert!(
            !text.contains("# ! [allow"),
            "must never emit unstable inner block attribute:\n{text}"
        );
        assert!(
            !text.contains("allow (unsafe_code"),
            "must never emit allow(unsafe_code), which breaks #![forbid(unsafe_code)]:\n{text}"
        );
        assert!(text.contains("allow (unexpected_cfgs"), "{text}");
        assert!(text.contains("mod __mires_js_block_mod"), "{text}");
        assert!(
            text.contains(
                ":: core :: convert :: Into :: < :: mires :: __export :: JsValue > :: into (cb)"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                ":: core :: convert :: Into :: < :: mires :: __export :: JsValue > :: into (n + 1)"
            ),
            "{text}"
        );
        assert!(
            text.contains("-> :: mires :: __export :: JsValue"),
            "{text}"
        );
        assert!(!text.contains("__JsCapture0"), "{text}");
    }

    #[test]
    fn block_with_no_holes_takes_no_arguments() {
        let raw = Js::parse(tokens("1 + 1"))
            .expect("it parses")
            .expand_raw()
            .to_string();
        assert!(
            raw.contains("__mires_js_block_mod :: __mires_js_block ()"),
            "{raw}"
        );
        assert!(!raw.contains("__JsCapture0"), "{raw}");

        let rt: syn::Path = syn::parse_str("crate::__export").expect("path parses");
        let checked = Js::parse(tokens("1 + 1"))
            .expect("it parses")
            .expand_checked(&rt)
            .to_string();
        assert!(
            checked.contains("__mires_js_block_mod :: __mires_js_block ()"),
            "{checked}"
        );
    }

    #[test]
    fn empty_or_invalid_holes_and_invalid_js_are_refused() {
        assert!(error("").contains("one JavaScript expression"));
        assert!(error(r##"r#""#"##).contains("one JavaScript expression"));
        assert!(error("#{}").contains("expected a Rust expression"));
        assert!(error(r##"r#"#{}"#"##).contains("expected a Rust expression"));
        assert!(error("#{1 +}").contains("unexpected end of input"));
        assert!(error(r##"r#"#{1 +}"#"##).contains("invalid Rust expression"));
        assert!(error("const a = 1").contains("one expression"));
        assert!(error("if (a) b").contains("one expression"));
        assert!(error("try { a() } catch (e) {}").contains("one expression"));
        assert!(error("export default 1").contains("one expression"));
        assert!(error("a; b").contains("one expression"));
        assert!(error("_$js0 + 1").contains("_$js0"));
        assert!(error(r##"r#"_$js0 + #{a}"#"##).contains("_$js0"));
    }
}
