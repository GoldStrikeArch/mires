//! Attribute parsing, signature validation, and parameter extraction for `#[component]`.

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{
    Attribute, FnArg, GenericArgument, Ident, ItemFn, LitStr, Pat, PathArguments, Token, Type,
};

use crate::props_common::{
    option_inner_type, parse_props_mixin_list, unwrap_type_group, PropDefault, PropShape,
    PropsMixin, RenameProps,
};

/// ECMAScript strict-mode reserved words plus strict parameter restricted bindings (`arguments`,
/// `eval`), sorted for binary search (mirrors `mires_marker_abi::export::is_js_param_reserved_word`).
const JS_PARAM_RESERVED_WORDS: &[&str] = &[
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

fn is_js_param_reserved_word(ident: &str) -> bool {
    JS_PARAM_RESERVED_WORDS.binary_search(&ident).is_ok()
}

fn validate_callback_param_ident(name: &str, span: Span) -> syn::Result<()> {
    if name.is_empty() {
        return Err(syn::Error::new(
            span,
            "callback parameter name in `#[prop(arg = \"..\")]` / `#[prop(args(..))]` must not be empty",
        ));
    }
    if is_js_param_reserved_word(name) {
        return Err(syn::Error::new(
            span,
            format!(
                "`{name}` is a JavaScript reserved word and cannot be used as a callback \
                 parameter name"
            ),
        ));
    }
    let mut chars = name.chars();
    let valid = chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_' || first == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$');
    if !valid {
        return Err(syn::Error::new(
            span,
            format!(
                "`{name}` is not a valid JavaScript parameter identifier: it must start with an \
                 ASCII letter, `_`, or `$`, and contain only ASCII alphanumerics, `_`, or `$`"
            ),
        ));
    }
    Ok(())
}

fn unwrap_type_parens(mut ty: &Type) -> &Type {
    loop {
        ty = unwrap_type_group(ty);
        if let Type::Paren(paren) = ty {
            ty = &paren.elem;
        } else {
            return ty;
        }
    }
}

fn callback_param_arity(ty: &Type) -> Option<usize> {
    let inner = option_inner_type(ty).unwrap_or(ty);
    let Type::Path(type_path) = unwrap_type_parens(inner) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let segments: Vec<&syn::PathSegment> = type_path.path.segments.iter().collect();
    let last = segments.last()?;
    let ident = last.ident.to_string();
    match ident.as_str() {
        "Callback" => {
            let matches_path = match segments.as_slice() {
                [_] => true,
                [a, _] => matches!(
                    a.ident.to_string().as_str(),
                    "mires_react" | "events" | "prelude" | "crate"
                ),
                [a, b, _] => {
                    matches!(a.ident.to_string().as_str(), "mires_react" | "crate")
                        && matches!(
                            b.ident.to_string().as_str(),
                            "events" | "prelude" | "__private"
                        )
                }
                _ => false,
            };
            if !matches_path {
                return None;
            }
            match &last.arguments {
                PathArguments::None => Some(0),
                PathArguments::AngleBracketed(args) if args.args.len() == 1 => {
                    match args.args.first()? {
                        GenericArgument::Type(arg_ty) => Some(match unwrap_type_parens(arg_ty) {
                            Type::Tuple(tuple) if tuple.elems.len() <= 4 => tuple.elems.len(),
                            _ => 1,
                        }),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        "JsCallback" | "JsFn" | "DisposableCallback" => {
            let PathArguments::AngleBracketed(args) = &last.arguments else {
                return None;
            };
            let first_ty = args.args.iter().find_map(|arg| match arg {
                GenericArgument::Type(t) => Some(t),
                _ => None,
            })?;
            Some(match unwrap_type_parens(first_ty) {
                Type::Tuple(tuple) => tuple.elems.len(),
                _ => 1,
            })
        }
        _ => None,
    }
}

fn validate_callback_param_arity(ty: &Type, names: &[String], span: Span) -> syn::Result<()> {
    let Some(expected) = callback_param_arity(ty) else {
        return Err(syn::Error::new(
            span,
            "`#[prop(arg = \"..\")]` / `#[prop(args(..))]` can only be used on callback \
             parameters (`Callback`, `JsCallback`, `JsFn`, `DisposableCallback`, or `Option<...>`)",
        ));
    };
    let actual = names.len();
    if actual != expected {
        let expected_noun = if expected == 1 {
            "argument"
        } else {
            "arguments"
        };
        let actual_noun = if actual == 1 { "name" } else { "names" };
        return Err(syn::Error::new(
            span,
            format!(
                "callback takes {expected} {expected_noun}, but {actual} parameter {actual_noun} \
                 were provided"
            ),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RenderMode {
    Auto,
    React,
}

impl Default for RenderMode {
    fn default() -> Self {
        if cfg!(feature = "direct-dom") {
            Self::Auto
        } else {
            Self::React
        }
    }
}

impl RenderMode {
    pub(super) const fn dispatch_mode_u32(self) -> u32 {
        match self {
            Self::Auto => 0,
            Self::React => 5,
        }
    }
}

/// Export and optimization configuration parsed from `#[component(...)]`.
#[derive(Default)]
pub(super) struct ComponentAttr {
    pub(super) export: Option<ComponentExport>,
    pub(super) no_memo: bool,
    render: Option<RenderMode>,
}

pub(super) struct ComponentExport {
    pub(super) spec: ExportSpec,
    pub(super) chunk: Option<LitStr>,
    pub(super) rename_props: RenameProps,
}

pub(super) enum ExportSpec {
    Named(Option<LitStr>),
    Default,
}

impl ComponentAttr {
    pub(super) fn is_exported(&self) -> bool {
        self.export.is_some()
    }

    pub(super) fn effective_render_mode(&self) -> RenderMode {
        self.render.unwrap_or_default()
    }

    pub(super) fn explicit_react(&self) -> bool {
        self.render == Some(RenderMode::React)
    }

    /// Returns `true` when an exported component should route through `dom_island_dispatch`.
    ///
    /// Default `RenderMode::React` exports without the `direct-dom` feature emit a direct
    /// SSA-memoized React body so `dom_island_rt` is never pulled into lean bundles.
    pub(super) fn uses_island_dispatch(&self) -> bool {
        match self.effective_render_mode() {
            RenderMode::Auto => true,
            RenderMode::React => cfg!(feature = "direct-dom"),
        }
    }

    pub(super) fn display_name(&self, fn_name: &str) -> String {
        match self.export.as_ref().map(|e| &e.spec) {
            Some(ExportSpec::Named(Some(lit))) => lit.value(),
            _ => fn_name.to_owned(),
        }
    }
}

enum AttrEntry {
    Export(Span, Option<LitStr>),
    ExportDefault(Span),
    Chunk(Span, LitStr),
    RenameProps(Span, RenameProps),
    NoMemo(Span),
    Island(Span),
    Render(Span, RenderMode),
}

impl Parse for AttrEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "export" => {
                if input.peek(Token![=]) {
                    input.parse::<Token![=]>()?;
                    let lit: LitStr = input.parse()?;
                    if lit.value().is_empty() {
                        return Err(syn::Error::new(
                            lit.span(),
                            "`export` name in `#[component(...)]` must not be empty",
                        ));
                    }
                    Ok(Self::Export(key.span(), Some(lit)))
                } else {
                    Ok(Self::Export(key.span(), None))
                }
            }
            "export_default" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`export_default` in `#[component(...)]` takes no value",
                    ));
                }
                Ok(Self::ExportDefault(key.span()))
            }
            "chunk" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`chunk` in `#[component(...)]` requires a chunk name string, \
                         e.g. `#[component(export, chunk = \"counter\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                if lit.value().is_empty() {
                    return Err(syn::Error::new(
                        lit.span(),
                        "`chunk` in `#[component(...)]` must not be empty",
                    ));
                }
                Ok(Self::Chunk(key.span(), lit))
            }
            "rename_props" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rename_props` in `#[component(...)]` requires a string value \
                         (`\"camelCase\"`, `\"snake_case\"`, or `\"none\"`)",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                let mode = RenameProps::parse_lit(&lit)?;
                Ok(Self::RenameProps(key.span(), mode))
            }
            "no_memo" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`no_memo` in `#[component(...)]` takes no value",
                    ));
                }
                Ok(Self::NoMemo(key.span()))
            }
            "island" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`island` in `#[component(...)]` takes no value",
                    ));
                }
                Ok(Self::Island(key.span()))
            }
            "render" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`render` in `#[component(...)]` requires a string value \
                         (`\"react\"`, `\"island\"`, or `\"auto\"`)",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                let mode = match lit.value().as_str() {
                    "auto" | "island" => RenderMode::Auto,
                    "react" => RenderMode::React,
                    other => {
                        return Err(syn::Error::new(
                            lit.span(),
                            format!(
                                "unknown `render` value `{other}`; expected `\"react\"`, `\"island\"`, or `\"auto\"`"
                            ),
                        ));
                    }
                };
                Ok(Self::Render(key.span(), mode))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[component]` argument `{other}`; expected `export`, \
                     `export = \"Name\"`, `export_default`, `chunk = \"..\"`, \
                     `rename_props = \"..\"`, `island`, `render = \"react\" | \"island\" | \"auto\"`, or `no_memo`"
                ),
            )),
        }
    }
}

impl Parse for ComponentAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.is_empty() {
            return Ok(Self::default());
        }

        let mut export_spec: Option<ExportSpec> = None;
        let mut chunk: Option<(Span, LitStr)> = None;
        let mut rename_props: Option<(Span, RenameProps)> = None;
        let mut no_memo = false;
        let mut render: Option<RenderMode> = None;

        for entry in Punctuated::<AttrEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                AttrEntry::Export(span, custom_name) => {
                    if let Some(existing) = &export_spec {
                        let msg = match existing {
                            ExportSpec::Named(_) => "duplicate `export` in `#[component(...)]`",
                            ExportSpec::Default => {
                                "cannot combine `export` and `export_default` in `#[component(...)]`"
                            }
                        };
                        return Err(syn::Error::new(span, msg));
                    }
                    export_spec = Some(ExportSpec::Named(custom_name));
                }
                AttrEntry::ExportDefault(span) => {
                    if let Some(existing) = &export_spec {
                        let msg = match existing {
                            ExportSpec::Default => {
                                "duplicate `export_default` in `#[component(...)]`"
                            }
                            ExportSpec::Named(_) => {
                                "cannot combine `export` and `export_default` in `#[component(...)]`"
                            }
                        };
                        return Err(syn::Error::new(span, msg));
                    }
                    export_spec = Some(ExportSpec::Default);
                }
                AttrEntry::Chunk(span, lit) => {
                    if chunk.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `chunk` in `#[component(...)]`",
                        ));
                    }
                    chunk = Some((span, lit));
                }
                AttrEntry::RenameProps(span, mode) => {
                    if rename_props.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_props` in `#[component(...)]`",
                        ));
                    }
                    rename_props = Some((span, mode));
                }
                AttrEntry::NoMemo(span) => {
                    if no_memo {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `no_memo` in `#[component(...)]`",
                        ));
                    }
                    no_memo = true;
                }
                AttrEntry::Island(span) => {
                    if render.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate or conflicting `island` / `render` option in `#[component(...)]`",
                        ));
                    }
                    render = Some(RenderMode::Auto);
                }
                AttrEntry::Render(span, mode) => {
                    if render.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate or conflicting `island` / `render` option in `#[component(...)]`",
                        ));
                    }
                    render = Some(mode);
                }
            }
        }

        let export = match export_spec {
            None => {
                if let Some((chunk_span, _)) = chunk {
                    return Err(syn::Error::new(
                        chunk_span,
                        "`chunk` in `#[component(...)]` requires `export` or `export_default`",
                    ));
                }
                if let Some((rename_span, _)) = rename_props {
                    return Err(syn::Error::new(
                        rename_span,
                        "`rename_props` in `#[component(...)]` requires `export` or `export_default`",
                    ));
                }
                None
            }
            Some(spec) => Some(ComponentExport {
                spec,
                chunk: chunk.map(|(_, name)| name),
                rename_props: rename_props.map_or(RenameProps::CamelCase, |(_, mode)| mode),
            }),
        };

        Ok(Self {
            export,
            no_memo,
            render,
        })
    }
}

/// Pass-through attribute category attached to a `#[component]` rest parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RestPropsKind {
    /// Untyped pass-through bag (`#[prop(rest)]` -> `Record<string, unknown>`).
    Any,
    /// Typed HTML/SVG attribute mixin (`#[props(html)]`, `#[props(html = "button")]`, `#[props(svg)]`).
    Mixin(PropsMixin),
}

impl RestPropsKind {
    pub(super) fn mixin(&self) -> Option<&PropsMixin> {
        match self {
            Self::Any => None,
            Self::Mixin(mixin) => Some(mixin),
        }
    }

    pub(super) fn ts_marker_ident(&self) -> Ident {
        let name = match self {
            Self::Any => "RestAnyAttrs",
            Self::Mixin(PropsMixin::Svg) => "RestSvgAttrs",
            Self::Mixin(PropsMixin::Html(None)) => "RestHtmlAttrs",
            Self::Mixin(PropsMixin::Html(Some(tag))) => match tag.as_str() {
                "button" => "RestButtonAttrs",
                "input" => "RestInputAttrs",
                "a" => "RestAnchorAttrs",
                "textarea" => "RestTextareaAttrs",
                "select" => "RestSelectAttrs",
                "form" => "RestFormAttrs",
                "label" => "RestLabelAttrs",
                "img" => "RestImgAttrs",
                _ => "RestHtmlAttrs",
            },
        };
        format_ident!("{name}")
    }
}

pub(super) enum ComponentParamKind {
    Declared {
        shape: Box<PropShape>,
        into: bool,
        arg_names: Option<Vec<String>>,
    },
    Rest {
        kind: RestPropsKind,
    },
}

pub(super) struct ComponentParam {
    pub(super) ident: Ident,
    pub(super) ty: Type,
    pub(super) kind: ComponentParamKind,
    pub(super) doc_attrs: Vec<Attribute>,
    pub(super) is_mut: bool,
}

impl ComponentParam {
    pub(super) fn is_rest(&self) -> bool {
        matches!(self.kind, ComponentParamKind::Rest { .. })
    }

    pub(super) fn rest_kind(&self) -> Option<&RestPropsKind> {
        match &self.kind {
            ComponentParamKind::Rest { kind } => Some(kind),
            ComponentParamKind::Declared { .. } => None,
        }
    }

    pub(super) fn declared_shape(&self) -> Option<(&PropShape, bool)> {
        match &self.kind {
            ComponentParamKind::Declared { shape, into, .. } => Some((shape, *into)),
            ComponentParamKind::Rest { .. } => None,
        }
    }

    pub(super) fn is_optional(&self) -> bool {
        match &self.kind {
            ComponentParamKind::Declared { shape, .. } => shape.is_optional(),
            ComponentParamKind::Rest { .. } => true,
        }
    }

    #[cfg(feature = "ssr")]
    pub(super) fn value_type(&self) -> &Type {
        match &self.kind {
            ComponentParamKind::Declared { shape, .. } => shape.value_type(),
            ComponentParamKind::Rest { .. } => &self.ty,
        }
    }

    pub(super) fn rust_ty_tokens(&self) -> TokenStream {
        match &self.kind {
            ComponentParamKind::Declared { shape, .. } => shape.rust_ty_tokens(),
            ComponentParamKind::Rest { .. } => {
                let ty = &self.ty;
                quote! { #ty }
            }
        }
    }
}

enum PropAttrEntry {
    Into(Span),
    Default(Span, Option<syn::Expr>),
    Rest(Span),
    Mixin(Span, PropsMixin),
    Arg(Span, LitStr),
    Args(Span, Vec<LitStr>),
}

impl Parse for PropAttrEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "into" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`into` in `#[prop(...)]` takes no value",
                    ));
                }
                Ok(Self::Into(key.span()))
            }
            "default" => {
                if input.peek(Token![=]) {
                    input.parse::<Token![=]>()?;
                    let expr: syn::Expr = input.parse()?;
                    Ok(Self::Default(key.span(), Some(expr)))
                } else {
                    Ok(Self::Default(key.span(), None))
                }
            }
            "rest" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rest` in `#[prop(...)]` takes no value",
                    ));
                }
                Ok(Self::Rest(key.span()))
            }
            "html" => {
                if input.peek(Token![=]) {
                    input.parse::<Token![=]>()?;
                    let lit: LitStr = input.parse()?;
                    let tag = lit.value();
                    if tag.is_empty() {
                        return Err(syn::Error::new(
                            lit.span(),
                            "`html = \"..\"` tag name in `#[prop(...)]` must not be empty",
                        ));
                    }
                    let mixin = if tag == "svg" {
                        PropsMixin::Svg
                    } else {
                        PropsMixin::Html(Some(tag))
                    };
                    Ok(Self::Mixin(key.span(), mixin))
                } else {
                    Ok(Self::Mixin(key.span(), PropsMixin::Html(None)))
                }
            }
            "svg" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`svg` in `#[prop(...)]` takes no value",
                    ));
                }
                Ok(Self::Mixin(key.span(), PropsMixin::Svg))
            }
            "arg" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`arg` in `#[prop(...)]` requires a parameter name string, \
                         e.g. `#[prop(arg = \"next\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::Arg(lit.span(), lit))
            }
            "args" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "use `#[prop(args(\"a\", \"b\"))]` with parentheses, or \
                         `#[prop(arg = \"a\")]` for a single parameter",
                    ));
                }
                if !input.peek(syn::token::Paren) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`args` in `#[prop(...)]` requires a parenthesized list of parameter names, \
                         e.g. `#[prop(args(\"min\", \"max\"))]`",
                    ));
                }
                let content;
                let paren = syn::parenthesized!(content in input);
                let lits: Punctuated<LitStr, Token![,]> = Punctuated::parse_terminated(&content)?;
                Ok(Self::Args(paren.span.join(), lits.into_iter().collect()))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[prop(...)]` argument `{other}`; expected `into`, `default`, \
                     `default = <expr>`, `rest`, `html`, `html = \"tag\"`, `svg`, \
                     `arg = \"..\"`, or `args(..)`"
                ),
            )),
        }
    }
}

struct ParsedParamAttrs {
    doc_attrs: Vec<Attribute>,
    into: bool,
    into_span: Option<Span>,
    default: Option<(Span, PropDefault)>,
    rest: Option<(Span, RestPropsKind)>,
    arg_names: Option<(Span, Vec<String>)>,
}

fn parse_prop_attrs(attrs: &mut Vec<Attribute>) -> syn::Result<ParsedParamAttrs> {
    let mut doc_attrs = Vec::new();
    let mut into = false;
    let mut into_span: Option<Span> = None;
    let mut default: Option<(Span, PropDefault)> = None;
    let mut rest: Option<(Span, RestPropsKind)> = None;
    let mut arg_names: Option<(Span, Vec<String>)> = None;
    let mut kept = Vec::with_capacity(attrs.len());

    for attr in attrs.drain(..) {
        if attr.path().is_ident("doc") {
            doc_attrs.push(attr);
            continue;
        }
        if attr.path().is_ident("props") {
            let mixins = attr.parse_args_with(parse_props_mixin_list)?;
            let mut iter = mixins.into_iter();
            let Some(mixin) = iter.next() else {
                return Err(syn::Error::new(
                    attr.span(),
                    "`#[props(...)]` requires a mixin (`html`, `html = \"tag\"`, or `svg`)",
                ));
            };
            if iter.next().is_some() {
                return Err(syn::Error::new(
                    attr.span(),
                    "`#[props(...)]` on a `#[component]` parameter accepts only one mixin \
                     (`html`, `html = \"tag\"`, or `svg`)",
                ));
            }
            if rest.is_some() {
                return Err(syn::Error::new(
                    attr.span(),
                    "duplicate rest props attribute (`#[prop(rest)]` / `#[props(...)]`) on parameter",
                ));
            }
            rest = Some((attr.span(), RestPropsKind::Mixin(mixin)));
            continue;
        }
        if attr.path().is_ident("prop") {
            let entries =
                attr.parse_args_with(Punctuated::<PropAttrEntry, Token![,]>::parse_terminated)?;
            if entries.is_empty() {
                return Err(syn::Error::new(
                    attr.span(),
                    "`#[prop(...)]` requires at least one argument (`into`, `default`, \
                     `default = <expr>`, `rest`, `arg = \"..\"`, or `args(..)`)",
                ));
            }
            let mut local_rest: Option<Span> = None;
            let mut local_mixin: Option<(Span, PropsMixin)> = None;
            for entry in entries {
                match entry {
                    PropAttrEntry::Into(span) => {
                        if into {
                            return Err(syn::Error::new(
                                span,
                                "duplicate `into` in `#[prop(...)]`",
                            ));
                        }
                        into = true;
                        into_span = Some(span);
                    }
                    PropAttrEntry::Default(span, expr) => {
                        if default.is_some() {
                            return Err(syn::Error::new(
                                span,
                                "duplicate `default` in `#[prop(...)]`",
                            ));
                        }
                        default = Some((
                            span,
                            match expr {
                                Some(e) => PropDefault::Expr(e),
                                None => PropDefault::DefaultTrait,
                            },
                        ));
                    }
                    PropAttrEntry::Rest(span) => {
                        if local_rest.is_some() || rest.is_some() {
                            return Err(syn::Error::new(
                                span,
                                "duplicate `rest` in `#[prop(...)]`",
                            ));
                        }
                        local_rest = Some(span);
                    }
                    PropAttrEntry::Mixin(span, mixin) => {
                        if local_mixin.is_some() {
                            return Err(syn::Error::new(
                                span,
                                "duplicate HTML/SVG mixin in `#[prop(...)]`; specify at most one \
                                 of `html`, `html = \"tag\"`, or `svg`",
                            ));
                        }
                        local_mixin = Some((span, mixin));
                    }
                    PropAttrEntry::Arg(span, lit) => {
                        if arg_names.is_some() {
                            return Err(syn::Error::new(
                                span,
                                "duplicate callback parameter names: specify either `arg = \"..\"` \
                                 or `args(..)` once in `#[prop(...)]`",
                            ));
                        }
                        let value = lit.value();
                        validate_callback_param_ident(&value, lit.span())?;
                        arg_names = Some((span, vec![value]));
                    }
                    PropAttrEntry::Args(span, lits) => {
                        if arg_names.is_some() {
                            return Err(syn::Error::new(
                                span,
                                "duplicate callback parameter names: specify either `arg = \"..\"` \
                                 or `args(..)` once in `#[prop(...)]`",
                            ));
                        }
                        let mut names = Vec::with_capacity(lits.len());
                        let mut seen = BTreeSet::new();
                        for lit in lits {
                            let value = lit.value();
                            validate_callback_param_ident(&value, lit.span())?;
                            if !seen.insert(value.clone()) {
                                return Err(syn::Error::new(
                                    lit.span(),
                                    format!(
                                        "duplicate callback parameter name `{value}` in `#[prop(args(..))]`"
                                    ),
                                ));
                            }
                            names.push(value);
                        }
                        arg_names = Some((span, names));
                    }
                }
            }
            if let Some(rest_span) = local_rest {
                let kind = match local_mixin {
                    Some((_, mixin)) => RestPropsKind::Mixin(mixin),
                    None => RestPropsKind::Any,
                };
                rest = Some((rest_span, kind));
            } else if let Some((mixin_span, _)) = local_mixin {
                return Err(syn::Error::new(
                    mixin_span,
                    "`html` / `svg` inside `#[prop(...)]` requires `rest`, \
                     e.g. `#[prop(rest, html = \"button\")]` or `#[props(html = \"button\")]`",
                ));
            }
            continue;
        }
        kept.push(attr);
    }

    if let Some((rest_span, _)) = &rest {
        if let Some(span) = into_span {
            return Err(syn::Error::new(
                span,
                "cannot combine rest props (`#[prop(rest)]` / `#[props(...)]`) with `#[prop(into)]`",
            ));
        }
        if let Some((def_span, _)) = &default {
            return Err(syn::Error::new(
                *def_span,
                "cannot combine rest props (`#[prop(rest)]` / `#[props(...)]`) with `#[prop(default)]`; \
                 rest props always default to an empty `RestProps`",
            ));
        }
        if let Some((arg_span, _)) = &arg_names {
            return Err(syn::Error::new(
                *arg_span,
                "cannot combine rest props (`#[prop(rest)]` / `#[props(...)]`) with \
                 `#[prop(arg = \"..\")]` / `#[prop(args(..))]`",
            ));
        }
        let _ = rest_span;
    }

    *attrs = kept;
    Ok(ParsedParamAttrs {
        doc_attrs,
        into,
        into_span,
        default,
        rest,
        arg_names,
    })
}

pub(super) fn validate_signature(item_fn: &ItemFn, attr: &ComponentAttr) -> syn::Result<()> {
    let sig = &item_fn.sig;
    if let Some(kw) = &sig.asyncness {
        return Err(syn::Error::new(
            kw.span(),
            "`#[component]` does not support `async fn`; React components must be synchronous functions (use `use_promise` / `Suspense` or `use_effect` for async data)",
        ));
    }
    if let Some(kw) = &sig.constness {
        return Err(syn::Error::new(
            kw.span(),
            "`#[component]` does not support `const fn`",
        ));
    }
    if let Some(kw) = &sig.unsafety {
        return Err(syn::Error::new(
            kw.span(),
            "`#[component]` does not support `unsafe fn`",
        ));
    }
    if let Some(abi) = &sig.abi {
        return Err(syn::Error::new(
            abi.span(),
            "`#[component]` does not support `extern` functions",
        ));
    }
    if let Some(variadic) = &sig.variadic {
        return Err(syn::Error::new(
            variadic.span(),
            "`#[component]` does not support variadic functions",
        ));
    }
    if !sig.generics.params.is_empty() && attr.is_exported() {
        return Err(syn::Error::new(
            sig.generics.span(),
            "`#[component(export)]` does not support generic parameters because JavaScript exports must be monomorphic",
        ));
    }
    Ok(())
}

pub(super) fn extract_params(item_fn: &mut ItemFn) -> syn::Result<Vec<ComponentParam>> {
    let mut params = Vec::with_capacity(item_fn.sig.inputs.len());
    let mut saw_rest = false;
    for arg in &mut item_fn.sig.inputs {
        match arg {
            FnArg::Receiver(recv) => {
                return Err(syn::Error::new(
                    recv.span(),
                    "`#[component]` functions cannot take a `self` receiver",
                ));
            }
            FnArg::Typed(pat_type) => {
                let (ident, is_mut) = match pat_type.pat.as_ref() {
                    Pat::Ident(pat_ident)
                        if pat_ident.by_ref.is_none() && pat_ident.subpat.is_none() =>
                    {
                        (pat_ident.ident.clone(), pat_ident.mutability.is_some())
                    }
                    other => {
                        return Err(syn::Error::new(
                            other.span(),
                            "`#[component]` parameters must be simple identifiers (`name: Type` or `mut name: Type`)",
                        ));
                    }
                };
                if ident == "key" {
                    return Err(syn::Error::new(
                        ident.span(),
                        "`key` is reserved by React for list reconciliation and cannot be used as a component prop",
                    ));
                }
                if ident == "build" {
                    return Err(syn::Error::new(
                        ident.span(),
                        "`build` is reserved by the generated component props builder and cannot be used as a prop name",
                    ));
                }
                let parsed = parse_prop_attrs(&mut pat_type.attrs)?;
                let ty = (*pat_type.ty).clone();
                let kind = if let Some((rest_span, rest_kind)) = parsed.rest {
                    if saw_rest {
                        return Err(syn::Error::new(
                            rest_span,
                            "only one rest props parameter (`#[prop(rest)]` / `#[props(...)]`) is allowed per `#[component]`",
                        ));
                    }
                    if option_inner_type(&ty).is_some() {
                        return Err(syn::Error::new(
                            ty.span(),
                            "`#[prop(rest)]` / `#[props(...)]` parameter must have type `RestProps`, \
                             not `Option<...>`; rest props are always optional and default to an empty `RestProps`",
                        ));
                    }
                    saw_rest = true;
                    ComponentParamKind::Rest { kind: rest_kind }
                } else {
                    let arg_names = if let Some((arg_span, names)) = parsed.arg_names {
                        validate_callback_param_arity(&ty, &names, arg_span)?;
                        Some(names)
                    } else {
                        None
                    };
                    let shape = PropShape::from_type(ty.clone(), parsed.default.map(|(_, d)| d));
                    ComponentParamKind::Declared {
                        shape: Box::new(shape),
                        into: parsed.into,
                        arg_names,
                    }
                };
                let _ = parsed.into_span;
                params.push(ComponentParam {
                    ident,
                    ty,
                    kind,
                    doc_attrs: parsed.doc_attrs,
                    is_mut,
                });
            }
        }
    }
    Ok(params)
}
