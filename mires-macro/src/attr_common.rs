//! Shared attribute parsing, `extends` upcast emission, and `#[js(..)]` schema parsers reused
//! across `#[js_export]`, `#[js_opaque]`, `#[js_interface]`, `js_bindings!`, and
//! `#[derive(ToJs, FromJs)]`.

use std::collections::BTreeSet;

use mires_marker_abi::export::{ExportFieldFlags, RenameRule};
use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::{
    parse::{Parse, ParseStream, Parser},
    punctuated::Punctuated,
    spanned::Spanned,
    Attribute, GenericArgument, Generics, Ident, LitStr, MacroDelimiter, MetaList, Path,
    PathArguments, Token, Type, TypePath, WhereClause, WherePredicate,
};

/// Returns `true` when `path` refers to a standard Rust `cfg` or `cfg_attr` attribute
/// (`cfg`, `core::cfg`, `::core::cfg`, `std::cfg`, `::std::cfg`, and likewise for `cfg_attr`).
fn is_std_cfg_path(path: &Path, name: &str) -> bool {
    let mut segs = path.segments.iter();
    let Some(first) = segs.next() else {
        return false;
    };
    if !matches!(first.arguments, PathArguments::None) {
        return false;
    }
    match segs.next() {
        None => path.leading_colon.is_none() && first.ident == name,
        Some(second) => {
            segs.next().is_none()
                && matches!(second.arguments, PathArguments::None)
                && matches!(first.ident.to_string().as_str(), "core" | "std")
                && second.ident == name
        }
    }
}

/// Extracts conditional-compilation gate attributes (`#[cfg(..)]`, qualified `#[core::cfg(..)]` /
/// `#[std::cfg(..)]`, and any `cfg(..)` / nested `cfg_attr(..)` clauses inside `#[cfg_attr(..)]`)
/// from `attrs`.
///
/// Propagating only conditional-compilation gates onto sibling generated items (`mod` + `use`,
/// inherent/trait `impl`s, builders, and `#[js_export]` wrappers) ensures disabled items vanish
/// completely without copying non-gating `cfg_attr` attributes (such as `derive(..)` or
/// `allow(..)`) onto items where they are invalid.
pub(crate) fn extract_cfg_attrs<'a>(
    attrs: impl IntoIterator<Item = &'a Attribute>,
) -> Vec<TokenStream> {
    let mut out = Vec::new();
    for attr in attrs {
        if is_std_cfg_path(attr.path(), "cfg") {
            out.push(quote! { #attr });
        } else if is_std_cfg_path(attr.path(), "cfg_attr") {
            if let syn::Meta::List(list) = &attr.meta {
                if let Some(filtered) = extract_cfg_attr_list(list.tokens.clone()) {
                    let path = attr.path();
                    out.push(quote! { #[#path(#filtered)] });
                }
            }
        }
    }
    out
}

/// Canonical conjunctive predicate atom extracted from an item's `#[cfg(..)]` / `#[cfg_attr(..)]`
/// gates.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum CfgAtom {
    Pos(String),
    Neg(String),
    Opaque(String),
}

/// Extracts the canonical set of conjunctive `#[cfg]` atoms from `cfg_attrs` (already filtered by
/// [`extract_cfg_attrs`]), flattening top-level `all(..)` and normalizing qualified `core::cfg` /
/// `std::cfg` paths so equivalent gates compare equal and `all(A, B)` recognizes `A` as a subset.
pub(crate) fn cfg_conjuncts(cfg_attrs: &[TokenStream]) -> BTreeSet<CfgAtom> {
    let mut atoms = BTreeSet::new();
    for ts in cfg_attrs {
        let Ok(parsed) = Attribute::parse_outer.parse2(ts.clone()) else {
            atoms.insert(CfgAtom::Opaque(ts.to_string()));
            continue;
        };
        for attr in parsed {
            if is_std_cfg_path(attr.path(), "cfg") {
                if let syn::Meta::List(list) = &attr.meta {
                    collect_cfg_predicate_atoms(list.tokens.clone(), &mut atoms);
                    continue;
                }
            } else if is_std_cfg_path(attr.path(), "cfg_attr") {
                if let syn::Meta::List(list) = &attr.meta {
                    atoms.insert(CfgAtom::Opaque(format!("cfg_attr({})", list.tokens)));
                    continue;
                }
            }
            atoms.insert(CfgAtom::Opaque(quote!(#attr).to_string()));
        }
    }
    atoms
}

/// Returns `true` when `a` and `b` contain a directly contradictory `P` / `not(P)` pair.
pub(crate) fn cfg_sets_contradict(a: &BTreeSet<CfgAtom>, b: &BTreeSet<CfgAtom>) -> bool {
    a.iter().any(|atom| match atom {
        CfgAtom::Pos(p) => b.contains(&CfgAtom::Neg(p.clone())),
        CfgAtom::Neg(p) => b.contains(&CfgAtom::Pos(p.clone())),
        CfgAtom::Opaque(_) => false,
    })
}

fn collect_cfg_predicate_atoms(tokens: TokenStream, out: &mut BTreeSet<CfgAtom>) {
    if let Ok(list) = syn::parse2::<MetaList>(tokens.clone()) {
        if matches!(list.delimiter, MacroDelimiter::Paren(_)) {
            if list.path.is_ident("all") {
                for part in split_top_level_commas(list.tokens) {
                    if !part.is_empty() {
                        collect_cfg_predicate_atoms(part, out);
                    }
                }
                return;
            }
            if list.path.is_ident("not") {
                if let Ok(inner) = syn::parse2::<MetaList>(list.tokens.clone()) {
                    if matches!(inner.delimiter, MacroDelimiter::Paren(_))
                        && inner.path.is_ident("not")
                    {
                        collect_cfg_predicate_atoms(inner.tokens, out);
                        return;
                    }
                }
                out.insert(CfgAtom::Neg(list.tokens.to_string()));
                return;
            }
        }
    }
    let s = tokens.to_string();
    if !s.is_empty() {
        out.insert(CfgAtom::Pos(s));
    }
}

fn split_top_level_commas(tokens: TokenStream) -> Vec<TokenStream> {
    let mut parts = Vec::new();
    let mut current = Vec::new();
    for tree in tokens {
        if matches!(&tree, proc_macro2::TokenTree::Punct(p) if p.as_char() == ',') {
            parts.push(current.drain(..).collect());
        } else {
            current.push(tree);
        }
    }
    if !current.is_empty() {
        parts.push(current.into_iter().collect());
    }
    parts
}

fn extract_cfg_meta_arg(arg: TokenStream) -> Option<TokenStream> {
    let list = syn::parse2::<MetaList>(arg.clone()).ok()?;
    if !matches!(list.delimiter, MacroDelimiter::Paren(_)) {
        return None;
    }
    if is_std_cfg_path(&list.path, "cfg") {
        return Some(arg);
    }
    if is_std_cfg_path(&list.path, "cfg_attr") {
        let inner = extract_cfg_attr_list(list.tokens)?;
        let path = &list.path;
        return Some(quote! { #path(#inner) });
    }
    None
}

fn extract_cfg_attr_list(inner: TokenStream) -> Option<TokenStream> {
    let mut parts = split_top_level_commas(inner).into_iter();
    let predicate = parts.next()?;
    if predicate.is_empty() {
        return None;
    }
    let mut cfg_items = Vec::new();
    for part in parts {
        if part.is_empty() {
            continue;
        }
        if let Some(cfg_item) = extract_cfg_meta_arg(part) {
            cfg_items.push(cfg_item);
        }
    }
    if cfg_items.is_empty() {
        return None;
    }
    Some(quote! { #predicate, #(#cfg_items),* })
}

/// Resolves the hidden `__export` runtime support module path.
pub(crate) fn rt_support_path(crate_path: Option<&Path>) -> TokenStream {
    match crate_path {
        Some(path) => quote! { #path::__export },
        None => quote! { ::mires::__export },
    }
}

/// Unwraps invisible proc-macro `Type::Group` delimiters around `ty`.
pub(crate) fn unwrap_type_group(mut ty: &Type) -> &Type {
    while let Type::Group(group) = ty {
        ty = &group.elem;
    }
    ty
}

/// Unwraps both `Type::Group` and `Type::Paren` wrappers around `ty`.
pub(crate) fn unwrap_type_parens(mut ty: &Type) -> &Type {
    loop {
        ty = unwrap_type_group(ty);
        if let Type::Paren(paren) = ty {
            ty = &paren.elem;
        } else {
            return ty;
        }
    }
}

/// If `ty` syntactically names `Option<Inner>` (with one type argument), returns `Some(Inner)`.
pub(crate) fn extract_option_inner(ty: &Type) -> Option<&Type> {
    let Type::Path(type_path) = unwrap_type_parens(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let last = type_path.path.segments.last()?;
    if last.ident != "Option" {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    if args.args.len() != 1 {
        return None;
    }
    match args.args.first()? {
        GenericArgument::Type(inner) => Some(inner),
        _ => None,
    }
}

/// Strips any leading `r#` raw-identifier prefix from `ident`.
pub(crate) fn strip_raw_ident(ident: &Ident) -> String {
    let text = ident.to_string();
    text.strip_prefix("r#").unwrap_or(&text).to_owned()
}

/// Resolves the JavaScript property/variant name for a Rust identifier given an explicit rename
/// override and an optional `rename_all` casing rule (stripping any leading `r#`).
pub(crate) fn resolve_js_name(
    ident: &Ident,
    explicit: Option<&str>,
    rename_all: Option<RenameRule>,
) -> String {
    if let Some(rename) = explicit {
        return rename.to_owned();
    }
    let clean = strip_raw_ident(ident);
    match rename_all {
        Some(rule) => rule.apply(&clean),
        None => clean,
    }
}

/// Appends `predicate` to an optional `where` clause, creating one if absent.
pub(crate) fn where_clause_with_predicate(
    base: Option<&WhereClause>,
    predicate: WherePredicate,
) -> WhereClause {
    let mut clause = base.cloned().unwrap_or_else(|| syn::parse_quote!(where));
    clause.predicates.push(predicate);
    clause
}

/// Inspects existing `#[repr(..)]` attributes on a struct, rejecting conflicting reprs and
/// returning whether `#[repr(transparent)]` is already present.
pub(crate) fn check_existing_repr(attrs: &[Attribute], macro_name: &str) -> syn::Result<bool> {
    let mut has_transparent = false;
    for attr in attrs {
        if !attr.path().is_ident("repr") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("transparent") {
                has_transparent = true;
                Ok(())
            } else {
                Err(syn::Error::new(
                    meta.path.span(),
                    format!(
                        "`{macro_name}` requires `#[repr(transparent)]` and conflicts with \
                         existing `#[repr(..)]`"
                    ),
                ))
            }
        })?;
    }
    Ok(has_transparent)
}

/// Visits the trailing identifier of every derive macro listed in `#[derive(..)]` attributes.
pub(crate) fn for_each_derive_ident<'a>(
    attrs: impl IntoIterator<Item = &'a Attribute>,
    mut visitor: impl FnMut(&Ident),
) {
    for attr in attrs {
        if !attr.path().is_ident("derive") {
            continue;
        }
        let Ok(paths) = attr.parse_args_with(Punctuated::<Path, Token![,]>::parse_terminated)
        else {
            continue;
        };
        for path in paths {
            if let Some(last) = path.segments.last() {
                visitor(&last.ident);
            }
        }
    }
}

/// Inspects existing `#[derive(..)]` attributes and returns `(has_clone, has_copy)`.
pub(crate) fn check_existing_clone_copy<'a>(
    attrs: impl IntoIterator<Item = &'a Attribute>,
) -> (bool, bool) {
    let mut has_clone = false;
    let mut has_copy = false;
    for_each_derive_ident(attrs, |ident| {
        if ident == "Clone" {
            has_clone = true;
        } else if ident == "Copy" {
            has_copy = true;
        }
    });
    (has_clone, has_copy)
}

/// Stores `value` into `slot`, returning a standardized duplicate-attribute error if already set.
pub(crate) fn set_once<T>(
    slot: &mut Option<T>,
    span: Span,
    value: T,
    key: &str,
    attr_name: &str,
) -> syn::Result<()> {
    if slot.is_some() {
        return Err(syn::Error::new(
            span,
            format!("duplicate `{key}` in `#[{attr_name}(..)]`"),
        ));
    }
    *slot = Some(value);
    Ok(())
}

/// Parses `= "<string>"` following an attribute key, returning `message` on `key_span` if `=` is
/// missing.
pub(crate) fn parse_required_str(
    key_span: Span,
    input: ParseStream<'_>,
    message: &str,
) -> syn::Result<LitStr> {
    if !input.peek(Token![=]) {
        return Err(syn::Error::new(key_span, message));
    }
    input.parse::<Token![=]>()?;
    input.parse::<LitStr>()
}

/// Rejects `= ..` after a bare flag attribute.
pub(crate) fn reject_flag_value(
    key_span: Span,
    input: ParseStream<'_>,
    name: &str,
    attr_name: Option<&str>,
) -> syn::Result<()> {
    if input.peek(Token![=]) {
        let message = match attr_name {
            Some(attr) => format!("`{name}` in `#[{attr}(..)]` takes no value"),
            None => format!("`{name}` takes no value"),
        };
        return Err(syn::Error::new(key_span, message));
    }
    Ok(())
}

/// Parses `crate = <path>` when the next token in `input` is `crate`, returning `Ok(None)`
/// otherwise.
pub(crate) fn try_parse_crate_attr(
    input: ParseStream<'_>,
    attr_name: &str,
) -> syn::Result<Option<(Span, Path)>> {
    if !input.peek(Token![crate]) {
        return Ok(None);
    }
    let kw = input.parse::<Token![crate]>()?;
    if !input.peek(Token![=]) {
        return Err(syn::Error::new(
            kw.span(),
            format!(
                "`crate` in `#[{attr_name}(..)]` requires a crate path, \
                 e.g. `#[{attr_name}(crate = my_mires)]`"
            ),
        ));
    }
    input.parse::<Token![=]>()?;
    let path: Path = input.parse()?;
    Ok(Some((kw.span(), path)))
}

/// Parses `= "<TypeScript type>"` following a `ts` key.
pub(crate) fn parse_ts_attr(
    key_span: Span,
    input: ParseStream<'_>,
    attr_name: &str,
    example: &str,
) -> syn::Result<(Span, String)> {
    let lit = parse_required_str(
        key_span,
        input,
        &format!(
            "`ts` in `#[{attr_name}(..)]` requires a TypeScript type string, \
             e.g. `#[{attr_name}(ts = \"{example}\")]`"
        ),
    )?;
    Ok((lit.span(), lit.value()))
}

/// Parses `= "<TypeScript import clause>"` following a `ts_import` key.
pub(crate) fn parse_ts_import_attr(
    key_span: Span,
    input: ParseStream<'_>,
    attr_name: &str,
) -> syn::Result<(Span, String)> {
    let lit = parse_required_str(
        key_span,
        input,
        &format!(
            "`#[{attr_name}(ts_import = \"..\")]` requires a TypeScript import clause, \
             e.g. `#[{attr_name}(ts = \"React.ReactElement\", ts_import = \"* as React from \\\"react\\\"\")]`"
        ),
    )?;
    Ok((lit.span(), lit.value()))
}

/// Validates a `ts_import = ".."` clause (single `import type` tail containing ` from `).
pub(crate) fn validate_ts_import(span: Span, raw: String, attr_name: &str) -> syn::Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(syn::Error::new(
            span,
            format!("`#[{attr_name}(ts_import = \"..\")]` must not be empty"),
        ));
    }
    if trimmed.contains('\n') || trimmed.contains('\r') || trimmed.contains(';') {
        return Err(syn::Error::new(
            span,
            format!(
                "`#[{attr_name}(ts_import = \"..\")]` must be a single clause without newlines or `;`, \
                 e.g. `ts_import = \"* as React from \\\"react\\\"\"`"
            ),
        ));
    }
    if trimmed.starts_with("import ") || trimmed.starts_with("import\t") {
        return Err(syn::Error::new(
            span,
            format!(
                "`#[{attr_name}(ts_import = \"..\")]` takes the clause after `import type`, \
                 e.g. `ts_import = \"* as React from \\\"react\\\"\"`"
            ),
        ));
    }
    if !trimmed.contains(" from ") {
        return Err(syn::Error::new(
            span,
            format!(
                "`#[{attr_name}(ts_import = \"..\")]` must contain ` from `, \
                 e.g. `ts_import = \"* as React from \\\"react\\\"\"`"
            ),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validated TypeScript type/import specification for `#[js_opaque]` and `js_bindings! { type }`.
///
/// Makes `ts_import` without an explicit non-empty `ts` type unrepresentable.
#[derive(Default)]
pub(crate) enum OpaqueTsSpec {
    /// Distinct branded opaque TypeScript type (`__MIRES_TS_TYPE = ""`, no `ts_import`).
    #[default]
    Branded,
    /// Explicit non-empty TypeScript type spelling with optional `import type` clause.
    Explicit {
        ts: String,
        ts_import: Option<String>,
    },
}

impl OpaqueTsSpec {
    /// Combines validated `ts` and `ts_import` attribute values, rejecting `ts_import` unless a
    /// non-empty explicit `ts` type was also provided.
    pub(crate) fn from_raw(
        ts: Option<String>,
        ts_import: Option<(Span, String)>,
        missing_ts_message: &str,
    ) -> syn::Result<Self> {
        let explicit_ts = ts.filter(|value| !value.is_empty());
        match (explicit_ts, ts_import) {
            (None, Some((span, _))) => Err(syn::Error::new(span, missing_ts_message)),
            (None, None) => Ok(Self::Branded),
            (Some(ts), ts_import) => Ok(Self::Explicit {
                ts,
                ts_import: ts_import.map(|(_, clause)| clause),
            }),
        }
    }
}

/// How an attribute handles empty or whitespace-only `ts = ".."` values.
#[derive(Clone, Copy)]
pub(crate) enum TsEmptyPolicy {
    /// Reject both `""` and whitespace-only values, suggesting omitting `ts`.
    RejectEmpty { omit_hint: &'static str },
    /// Accept `""` (branded opaque) while rejecting whitespace-only values.
    AllowEmptyForBranded,
}

/// Validates and stores a `ts = ".."` attribute value, rejecting duplicates and disallowed empty
/// spellings.
pub(crate) fn validate_and_set_ts(
    slot: &mut Option<String>,
    span: Span,
    value: String,
    attr_name: &str,
    policy: TsEmptyPolicy,
) -> syn::Result<()> {
    if slot.is_some() {
        return Err(syn::Error::new(
            span,
            format!("duplicate `ts` in `#[{attr_name}(..)]`"),
        ));
    }
    match policy {
        TsEmptyPolicy::RejectEmpty { omit_hint } => {
            if value.trim().is_empty() {
                return Err(syn::Error::new(
                    span,
                    format!("`ts` in `#[{attr_name}(ts = \"..\")]` must not be empty; {omit_hint}"),
                ));
            }
        }
        TsEmptyPolicy::AllowEmptyForBranded => {
            if !value.is_empty() && value.trim().is_empty() {
                return Err(syn::Error::new(
                    span,
                    format!(
                        "`ts` in `#[{attr_name}(ts = \"..\")]` must not be whitespace-only; \
                         omit `ts` (or use `ts = \"\"`) for a distinct branded opaque type"
                    ),
                ));
            }
        }
    }
    *slot = Some(value);
    Ok(())
}

/// Parses a `rename_all` casing convention string into a [`RenameRule`].
pub(crate) fn parse_rename_rule(value: &str, span: Span) -> syn::Result<RenameRule> {
    RenameRule::parse(value).ok_or_else(|| {
        syn::Error::new(
            span,
            format!(
                "unknown `rename_all` convention `{value}`; expected `\"none\"`, `\"camelCase\"`, \
                 `\"snake_case\"`, `\"PascalCase\"`, `\"kebab-case\"`, or \
                 `\"SCREAMING_SNAKE_CASE\"`"
            ),
        )
    })
}

/// Diagnostic context for parsing `extends = <Type>` / `extends(<Type>, ..)` arguments.
#[derive(Clone, Copy)]
pub(crate) struct ExtendsAttrSyntax {
    pub(crate) attr_name: &'static str,
    pub(crate) example_single: &'static str,
    pub(crate) example_multi: &'static str,
}

/// Parses a single base type path inside `extends = <TypePath>` or `extends(<TypePath>, ..)`.
pub(crate) fn parse_extends_base(
    input: ParseStream<'_>,
    fallback_span: Span,
    syntax: ExtendsAttrSyntax,
) -> syn::Result<TypePath> {
    if input.is_empty() || input.peek(Token![,]) {
        return Err(syn::Error::new(
            fallback_span,
            format!(
                "expected a Rust type path in `extends`, e.g. `#[{}(extends = {})]`",
                syntax.attr_name, syntax.example_single
            ),
        ));
    }
    if input.peek(LitStr) {
        let lit: LitStr = input.parse()?;
        return Err(syn::Error::new(
            lit.span(),
            format!(
                "`extends` expects a Rust type path, not a string literal, \
                 e.g. `#[{}(extends = {})]`",
                syntax.attr_name, syntax.example_single
            ),
        ));
    }
    input.parse::<TypePath>()
}

/// Parses the value following `extends` (`= Base` or `(Base1, Base2)`).
pub(crate) fn parse_extends_arg(
    key_span: Span,
    input: ParseStream<'_>,
    syntax: ExtendsAttrSyntax,
) -> syn::Result<Vec<TypePath>> {
    if input.peek(Token![=]) {
        let eq = input.parse::<Token![=]>()?;
        if input.peek(syn::token::Paren) {
            let content;
            let paren = syn::parenthesized!(content in input);
            return Err(syn::Error::new(
                paren.span.join(),
                "use `extends(Base1, Base2)` without `=` for multiple base types",
            ));
        }
        let base = parse_extends_base(input, eq.span(), syntax)?;
        Ok(vec![base])
    } else if input.peek(syn::token::Paren) {
        let content;
        let paren = syn::parenthesized!(content in input);
        let mut bases = Vec::new();
        while !content.is_empty() {
            bases.push(parse_extends_base(&content, paren.span.join(), syntax)?);
            if content.is_empty() {
                break;
            }
            content.parse::<Token![,]>()?;
        }
        if bases.is_empty() {
            return Err(syn::Error::new(
                paren.span.join(),
                format!(
                    "`extends(..)` in `#[{}(..)]` requires at least one base type, \
                     e.g. `#[{}(extends({}))]`",
                    syntax.attr_name, syntax.attr_name, syntax.example_multi
                ),
            ));
        }
        Ok(bases)
    } else {
        Err(syn::Error::new(
            key_span,
            format!(
                "`extends` in `#[{}(..)]` requires a base type or parenthesized list, \
                 e.g. `#[{}(extends = {})]` or `#[{}(extends({}))]`",
                syntax.attr_name,
                syntax.attr_name,
                syntax.example_single,
                syntax.attr_name,
                syntax.example_multi,
            ),
        ))
    }
}

/// Appends parsed `extends` base types while rejecting syntactic duplicates.
pub(crate) fn push_extends_bases(
    extends: &mut Vec<TypePath>,
    seen: &mut Vec<String>,
    bases: Vec<TypePath>,
    attr_name: &str,
) -> syn::Result<()> {
    for base in bases {
        let key = quote!(#base).to_string();
        if seen.contains(&key) {
            return Err(syn::Error::new(
                base.span(),
                format!("duplicate base type in `extends` of `#[{attr_name}(..)]`"),
            ));
        }
        seen.push(key);
        extends.push(base);
    }
    Ok(())
}

/// Whether synthesized `From<Self> for Base` upcast methods carry `#[inline]`.
#[derive(Clone, Copy)]
pub(crate) enum ExtendsFromStyle {
    Plain,
    Inline,
}

/// Emits zero-cost safe `From<Self> for Base` upcast impls for each `extends` base type.
pub(crate) fn emit_extends_impls(
    ident: &Ident,
    generics: &Generics,
    extends: &[TypePath],
    macro_name: &str,
    style: ExtendsFromStyle,
    cfg_attrs: &[TokenStream],
) -> syn::Result<Vec<TokenStream>> {
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let self_rendered = quote!(#ident #ty_generics).to_string();
    let inline_attr = match style {
        ExtendsFromStyle::Plain => quote! {},
        ExtendsFromStyle::Inline => quote! { #[inline] },
    };
    let mut impls = Vec::with_capacity(extends.len());
    for base in extends {
        let is_self = base.qself.is_none()
            && (base.path.is_ident(ident)
                || (base.path.segments.len() == 1
                    && base.path.segments[0].ident == *ident
                    && quote!(#base).to_string() == self_rendered));
        if is_self {
            return Err(syn::Error::new(
                base.span(),
                format!("`{macro_name}` type `{ident}` cannot extend itself"),
            ));
        }
        let needs_angle_brackets = base.qself.is_some()
            || base
                .path
                .segments
                .iter()
                .any(|seg| !matches!(seg.arguments, PathArguments::None));
        let from_call = if needs_angle_brackets {
            quote! { <#base>::from_value_unchecked(value.as_value()) }
        } else {
            quote! { #base::from_value_unchecked(value.as_value()) }
        };
        impls.push(quote! {
            #(#cfg_attrs)*
            impl #impl_generics ::core::convert::From<#ident #ty_generics> for #base #where_clause {
                #inline_attr
                fn from(value: #ident #ty_generics) -> Self {
                    #from_call
                }
            }
        });
    }
    Ok(impls)
}

/// Emits a hidden inherent associated `&'static str` schema constant on `ident` using its original
/// generics (without adding extra trait bounds so `tcx.const_eval_poly` always succeeds).
pub(crate) fn emit_schema_const(
    ident: &Ident,
    generics: &Generics,
    const_name: &str,
    reason: &str,
    encoded_schema: &str,
    cfg_attrs: &[TokenStream],
) -> TokenStream {
    emit_schema_const_expr(
        ident,
        generics,
        const_name,
        reason,
        quote! { #encoded_schema },
        cfg_attrs,
    )
}

/// Emits a hidden inherent `pub const <const_name>: &'static str = <value_expr>;` on `ident`.
pub(crate) fn emit_schema_const_expr(
    ident: &Ident,
    generics: &Generics,
    const_name: &str,
    reason: &str,
    value_expr: TokenStream,
    cfg_attrs: &[TokenStream],
) -> TokenStream {
    let const_ident = Ident::new(const_name, Span::call_site());
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(dead_code, reason = #reason)]
        impl #impl_generics #ident #ty_generics #where_clause {
            pub const #const_ident: &'static str = #value_expr;
        }
    }
}

/// Builds a `const`-evaluable `&'static str` expression joining `entries` (each gated by its own
/// `#[cfg]` attributes) with `sep`, wrapped in `prefix`..`suffix` when non-empty, or `empty_str`
/// when all entries are disabled by `#[cfg]`.
///
/// When no entry carries `#[cfg]` attributes, returns a plain string literal.
pub(crate) fn const_join_cfg_str_expr(
    empty_str: &str,
    prefix: &str,
    sep: &str,
    suffix: &str,
    entries: &[(Vec<TokenStream>, String)],
) -> TokenStream {
    let has_cfg = entries.iter().any(|(cfgs, _)| !cfgs.is_empty());
    if !has_cfg {
        if entries.is_empty() {
            return quote! { #empty_str };
        }
        let mut out = String::from(prefix);
        for (idx, (_, text)) in entries.iter().enumerate() {
            if idx > 0 {
                out.push_str(sep);
            }
            out.push_str(text);
        }
        out.push_str(suffix);
        return quote! { #out };
    }
    let items: Vec<TokenStream> = entries
        .iter()
        .map(|(cfgs, text)| quote! { #(#cfgs)* #text })
        .collect();
    quote! {
        {
            const __MIRES_ITEMS: &[&str] = &[#(#items,)*];
            const __MIRES_EMPTY: &[u8] = #empty_str.as_bytes();
            const __MIRES_PREFIX: &[u8] = #prefix.as_bytes();
            const __MIRES_SEP: &[u8] = #sep.as_bytes();
            const __MIRES_SUFFIX: &[u8] = #suffix.as_bytes();
            const __MIRES_LEN: usize = if __MIRES_ITEMS.is_empty() {
                __MIRES_EMPTY.len()
            } else {
                let mut len = __MIRES_PREFIX.len() + __MIRES_SUFFIX.len();
                let mut i = 0usize;
                while i < __MIRES_ITEMS.len() {
                    if i > 0 {
                        len += __MIRES_SEP.len();
                    }
                    len += __MIRES_ITEMS[i].len();
                    i += 1;
                }
                len
            };
            const __MIRES_BUF: [u8; __MIRES_LEN] = {
                #[allow(
                    unused_mut,
                    unused_assignments,
                    reason = "const string joiner supports empty cfg-filtered item lists"
                )]
                let mut buf = [0u8; __MIRES_LEN];
                if __MIRES_ITEMS.is_empty() {
                    let mut j = 0usize;
                    while j < __MIRES_EMPTY.len() {
                        buf[j] = __MIRES_EMPTY[j];
                        j += 1;
                    }
                } else {
                    let mut pos = 0usize;
                    let mut j = 0usize;
                    while j < __MIRES_PREFIX.len() {
                        buf[pos] = __MIRES_PREFIX[j];
                        pos += 1;
                        j += 1;
                    }
                    let mut i = 0usize;
                    while i < __MIRES_ITEMS.len() {
                        if i > 0 {
                            let mut k = 0usize;
                            while k < __MIRES_SEP.len() {
                                buf[pos] = __MIRES_SEP[k];
                                pos += 1;
                                k += 1;
                            }
                        }
                        let bytes = __MIRES_ITEMS[i].as_bytes();
                        let mut k = 0usize;
                        while k < bytes.len() {
                            buf[pos] = bytes[k];
                            pos += 1;
                            k += 1;
                        }
                        i += 1;
                    }
                    let mut k = 0usize;
                    while k < __MIRES_SUFFIX.len() {
                        buf[pos] = __MIRES_SUFFIX[k];
                        pos += 1;
                        k += 1;
                    }
                }
                buf
            };
            match ::core::str::from_utf8(&__MIRES_BUF) {
                ::core::result::Result::Ok(s) => s,
                ::core::result::Result::Err(_) => "",
            }
        }
    }
}

/// Policy for unrecognized entries inside a `#[js(..)]` schema attribute.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum UnknownJsEntry {
    /// Reject unrecognized keys/flags (`#[derive(ToJs, FromJs)]`).
    Reject,
    /// Preserve unrecognized entries untouched (`#[js_export]` alongside other attributes).
    Preserve,
}

/// Summary of entries observed in one `#[js(..)]` schema attribute.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum AttrParseOutcome {
    /// No entries were present inside `#[js()]`.
    #[default]
    Empty,
    /// Only recognized schema entries were present.
    RecognizedOnly,
    /// Only unrecognized entries were present (when preserved).
    OtherOnly,
    /// Both recognized and unrecognized entries were present.
    Mixed,
}

impl AttrParseOutcome {
    pub(crate) fn note_recognized(&mut self) {
        *self = match *self {
            Self::Empty | Self::RecognizedOnly => Self::RecognizedOnly,
            Self::OtherOnly | Self::Mixed => Self::Mixed,
        };
    }

    pub(crate) fn note_other(&mut self) {
        *self = match *self {
            Self::Empty | Self::OtherOnly => Self::OtherOnly,
            Self::RecognizedOnly | Self::Mixed => Self::Mixed,
        };
    }

    /// Whether a `#[js(..)]` attribute with this outcome should be retained when stripping
    /// recognized-only attributes.
    pub(crate) fn should_keep_when_stripping(self) -> bool {
        !matches!(self, Self::RecognizedOnly)
    }
}

/// One raw syntactic entry inside a container/variant/field `#[js(..)]` schema attribute.
enum JsSchemaEntry {
    Crate(Span, Path),
    KeyVal(Ident, LitStr),
    Flag(Ident),
}

impl Parse for JsSchemaEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if let Some((span, path)) = try_parse_crate_attr(input, "js")? {
            return Ok(Self::Crate(span, path));
        }
        let key: Ident = input.parse()?;
        if input.peek(Token![=]) {
            let name = key.to_string();
            if matches!(
                name.as_str(),
                "skip" | "default" | "skip_serializing_if_none"
            ) {
                return Err(syn::Error::new(
                    key.span(),
                    format!("`{name}` in `#[js(..)]` takes no value"),
                ));
            }
            input.parse::<Token![=]>()?;
            let val: LitStr = input.parse()?;
            Ok(Self::KeyVal(key, val))
        } else {
            Ok(Self::Flag(key))
        }
    }
}

/// Container-level `#[js(..)]` schema options shared by `#[js_export]` and `#[derive(ToJs, FromJs)]`.
#[derive(Default)]
pub(crate) struct JsContainerOpts {
    pub(crate) rename_all: Option<(Span, RenameRule)>,
    pub(crate) tag: Option<(Span, String)>,
    pub(crate) crate_path: Option<Path>,
}

/// Variant-level `#[js(..)]` / `#[js_export(..)]` schema options.
#[derive(Default)]
pub(crate) struct JsVariantOpts {
    pub(crate) rename: Option<(Span, String)>,
    pub(crate) rename_all: Option<(Span, RenameRule)>,
}

impl JsVariantOpts {
    pub(crate) fn is_empty(&self) -> bool {
        self.rename.is_none() && self.rename_all.is_none()
    }
}

/// Behavioral codec mode for one struct/enum field (`#[js(..)]` / `#[js_export(..)]`).
///
/// `Skip` is mutually exclusive with `default` and `skip_if_none` (skipped fields already omit on
/// output and construct via `Default::default()` on input).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FieldCodecMode {
    /// `#[js(skip)]`: omit from JS output and construct via `Default::default()` on JS input.
    Skip,
    /// Field is included in JS output/input with optional fallback and `Option::None` omission.
    Include { default: bool, skip_if_none: bool },
}

impl Default for FieldCodecMode {
    fn default() -> Self {
        Self::Include {
            default: false,
            skip_if_none: false,
        }
    }
}

impl FieldCodecMode {
    pub(crate) const fn is_default_mode(self) -> bool {
        matches!(
            self,
            Self::Include {
                default: false,
                skip_if_none: false,
            }
        )
    }

    pub(crate) const fn is_skip(self) -> bool {
        matches!(self, Self::Skip)
    }

    pub(crate) const fn has_default(self) -> bool {
        matches!(self, Self::Include { default: true, .. })
    }

    pub(crate) const fn skip_if_none(self) -> bool {
        matches!(
            self,
            Self::Include {
                skip_if_none: true,
                ..
            }
        )
    }

    pub(crate) const fn to_wire_flags(self) -> ExportFieldFlags {
        match self {
            Self::Skip => ExportFieldFlags::Skip,
            Self::Include {
                default,
                skip_if_none,
            } => ExportFieldFlags::Include {
                default,
                skip_if_none,
            },
        }
    }

    pub(crate) fn set_skip(&mut self, span: Span, attr_name: &str) -> syn::Result<()> {
        match *self {
            Self::Skip => Err(syn::Error::new(
                span,
                format!("duplicate `skip` in `#[{attr_name}(..)]`"),
            )),
            Self::Include {
                default: false,
                skip_if_none: false,
            } => {
                *self = Self::Skip;
                Ok(())
            }
            Self::Include { default: true, .. } => Err(syn::Error::new(
                span,
                "`skip` cannot be combined with `default` (skipped fields already use \
                 `Default::default()`)",
            )),
            Self::Include {
                skip_if_none: true, ..
            } => Err(syn::Error::new(
                span,
                "`skip` cannot be combined with `skip_serializing_if_none`",
            )),
        }
    }

    pub(crate) fn set_default(&mut self, span: Span, attr_name: &str) -> syn::Result<()> {
        match self {
            Self::Skip => Err(syn::Error::new(
                span,
                "`default` cannot be combined with `skip` (skipped fields already use \
                 `Default::default()`)",
            )),
            Self::Include { default: true, .. } => Err(syn::Error::new(
                span,
                format!("duplicate `default` in `#[{attr_name}(..)]`"),
            )),
            Self::Include { default, .. } => {
                *default = true;
                Ok(())
            }
        }
    }

    pub(crate) fn set_skip_if_none(&mut self, span: Span, attr_name: &str) -> syn::Result<()> {
        match self {
            Self::Skip => Err(syn::Error::new(
                span,
                "`skip_serializing_if_none` cannot be combined with `skip`",
            )),
            Self::Include {
                skip_if_none: true, ..
            } => Err(syn::Error::new(
                span,
                format!("duplicate `skip_serializing_if_none` in `#[{attr_name}(..)]`"),
            )),
            Self::Include { skip_if_none, .. } => {
                *skip_if_none = true;
                Ok(())
            }
        }
    }

    pub(crate) fn merge(&mut self, incoming: Self, span: Span) -> syn::Result<()> {
        match (*self, incoming) {
            (
                _,
                Self::Include {
                    default: false,
                    skip_if_none: false,
                },
            ) => Ok(()),
            (
                Self::Include {
                    default: false,
                    skip_if_none: false,
                },
                other,
            ) => {
                *self = other;
                Ok(())
            }
            (Self::Skip, Self::Skip) => Err(syn::Error::new(span, "duplicate `skip` on field")),
            (
                Self::Skip,
                Self::Include {
                    skip_if_none: true, ..
                },
            )
            | (
                Self::Include {
                    skip_if_none: true, ..
                },
                Self::Skip,
            ) => Err(syn::Error::new(
                span,
                "`skip` cannot be combined with `skip_serializing_if_none`",
            )),
            (Self::Skip, Self::Include { default: true, .. })
            | (Self::Include { default: true, .. }, Self::Skip) => Err(syn::Error::new(
                span,
                "`skip` cannot be combined with `default` (skipped fields already use \
                 `Default::default()`)",
            )),
            (
                Self::Include {
                    default: d1,
                    skip_if_none: s1,
                },
                Self::Include {
                    default: d2,
                    skip_if_none: s2,
                },
            ) => {
                if d1 && d2 {
                    return Err(syn::Error::new(span, "duplicate `default` on field"));
                }
                if s1 && s2 {
                    return Err(syn::Error::new(
                        span,
                        "duplicate `skip_serializing_if_none` on field",
                    ));
                }
                *self = Self::Include {
                    default: d1 || d2,
                    skip_if_none: s1 || s2,
                };
                Ok(())
            }
        }
    }
}

/// Field-level `#[js(..)]` / `#[js_export(..)]` schema options.
#[derive(Default)]
pub(crate) struct JsFieldOpts {
    pub(crate) rename: Option<(Span, String)>,
    pub(crate) mode: FieldCodecMode,
}

impl JsFieldOpts {
    pub(crate) fn is_empty(&self) -> bool {
        self.rename.is_none() && self.mode.is_default_mode()
    }

    pub(crate) fn flags(&self) -> ExportFieldFlags {
        self.mode.to_wire_flags()
    }
}

impl UnknownJsEntry {
    fn reject_or_preserve(
        self,
        outcome: &mut AttrParseOutcome,
        span: Span,
        message: impl FnOnce() -> String,
    ) -> syn::Result<()> {
        match self {
            Self::Reject => Err(syn::Error::new(span, message())),
            Self::Preserve => {
                outcome.note_other();
                Ok(())
            }
        }
    }
}

fn set_js_rename_all(slot: &mut Option<(Span, RenameRule)>, val: &LitStr) -> syn::Result<()> {
    if slot.is_some() {
        return Err(syn::Error::new(
            val.span(),
            "duplicate `rename_all` in `#[js(..)]`",
        ));
    }
    *slot = Some((val.span(), parse_rename_rule(&val.value(), val.span())?));
    Ok(())
}

fn parse_one_js_container_attr(
    attr: &Attribute,
    out: &mut JsContainerOpts,
    unknown: UnknownJsEntry,
) -> syn::Result<AttrParseOutcome> {
    let entries = attr.parse_args_with(Punctuated::<JsSchemaEntry, Token![,]>::parse_terminated)?;
    let mut outcome = AttrParseOutcome::Empty;
    for entry in entries {
        match entry {
            JsSchemaEntry::Crate(span, path) => {
                set_once(&mut out.crate_path, span, path, "crate", "js")?;
                outcome.note_recognized();
            }
            JsSchemaEntry::KeyVal(key, val) => match key.to_string().as_str() {
                "rename_all" => {
                    set_js_rename_all(&mut out.rename_all, &val)?;
                    outcome.note_recognized();
                }
                "tag" => {
                    if out.tag.is_some() {
                        return Err(syn::Error::new(
                            val.span(),
                            "duplicate `tag` in `#[js(..)]`",
                        ));
                    }
                    let tag = val.value();
                    if tag.is_empty() {
                        return Err(syn::Error::new(
                            val.span(),
                            "`tag` in `#[js(tag = \"..\")]` must not be empty",
                        ));
                    }
                    if tag == "__proto__" {
                        return Err(syn::Error::new(
                            val.span(),
                            "`__proto__` is reserved and cannot be used as a `#[js(tag = \"..\")]` name",
                        ));
                    }
                    out.tag = Some((val.span(), tag));
                    outcome.note_recognized();
                }
                other => unknown.reject_or_preserve(&mut outcome, key.span(), || {
                    format!(
                        "unknown container `#[js(..)]` attribute `{other}`; expected \
                         `rename_all`, `tag`, or `crate`"
                    )
                })?,
            },
            JsSchemaEntry::Flag(key) => match key.to_string().as_str() {
                "rename_all" => {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rename_all` in `#[js(..)]` requires a convention string, \
                         e.g. `#[js(rename_all = \"camelCase\")]`",
                    ));
                }
                "tag" => {
                    return Err(syn::Error::new(
                        key.span(),
                        "`tag` in `#[js(..)]` requires a property name string, \
                         e.g. `#[js(tag = \"kind\")]`",
                    ));
                }
                _ => unknown.reject_or_preserve(&mut outcome, key.span(), || {
                    format!("unknown container `#[js(..)]` flag `{key}`")
                })?,
            },
        }
    }
    Ok(outcome)
}

/// Strictly parses container-level `#[js(..)]` attributes for `#[derive(ToJs, FromJs)]`.
pub(crate) fn parse_js_container_opts(attrs: &[Attribute]) -> syn::Result<JsContainerOpts> {
    parse_all_js_attrs(attrs, parse_one_js_container_attr)
}

/// Extracts container-level `#[js(..)]` options for `#[js_export]`, preserving all `#[js(..)]`
/// attributes when `keep_js_attrs` is set and stripping recognized-only ones otherwise.
pub(crate) fn take_js_container_opts(
    attrs: &mut Vec<Attribute>,
    keep_js_attrs: bool,
) -> syn::Result<JsContainerOpts> {
    let mut out = JsContainerOpts::default();
    let mut kept = Vec::with_capacity(attrs.len());
    for attr in attrs.drain(..) {
        if !attr.path().is_ident("js") || !matches!(attr.meta, syn::Meta::List(_)) {
            kept.push(attr);
            continue;
        }
        let outcome = parse_one_js_container_attr(&attr, &mut out, UnknownJsEntry::Preserve)?;
        if keep_js_attrs || outcome.should_keep_when_stripping() {
            kept.push(attr);
        }
    }
    *attrs = kept;
    Ok(out)
}

/// Validates an enum variant's explicit `rename = ".."` value against its field shape.
///
/// Unit variants serialize as bare string literals (or tag field values), where `""` is a valid
/// JavaScript/TypeScript string literal (e.g. `"" | "mouse" | "touch"`). Non-unit variants use
/// the variant name as a wrapper object property key in externally-tagged representations and
/// therefore require a non-empty name.
pub(crate) fn validate_js_variant_rename(
    fields: &syn::Fields,
    rename: Option<&(Span, String)>,
) -> syn::Result<()> {
    if let Some((span, value)) = rename {
        if value.is_empty() && !matches!(fields, syn::Fields::Unit) {
            return Err(syn::Error::new(
                *span,
                "`rename` on a non-unit enum variant must not be empty",
            ));
        }
    }
    Ok(())
}

/// Parses one variant-level `#[js(..)]` attribute into `out`.
pub(crate) fn parse_one_js_variant_attr(
    attr: &Attribute,
    out: &mut JsVariantOpts,
    unknown: UnknownJsEntry,
) -> syn::Result<AttrParseOutcome> {
    let entries = attr.parse_args_with(Punctuated::<JsSchemaEntry, Token![,]>::parse_terminated)?;
    let mut outcome = AttrParseOutcome::Empty;
    for entry in entries {
        match entry {
            JsSchemaEntry::KeyVal(key, val) => match key.to_string().as_str() {
                "rename" => {
                    if out.rename.is_some() {
                        return Err(syn::Error::new(
                            val.span(),
                            "duplicate `rename` in `#[js(..)]`",
                        ));
                    }
                    out.rename = Some((val.span(), val.value()));
                    outcome.note_recognized();
                }
                "rename_all" => {
                    set_js_rename_all(&mut out.rename_all, &val)?;
                    outcome.note_recognized();
                }
                other => unknown.reject_or_preserve(&mut outcome, key.span(), || {
                    format!("unknown variant `#[js(..)]` attribute `{other}`")
                })?,
            },
            JsSchemaEntry::Flag(key) => match key.to_string().as_str() {
                "rename" => {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rename` in `#[js(..)]` requires a variant name string, \
                         e.g. `#[js(rename = \"ping-pong\")]`",
                    ));
                }
                "rename_all" => {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rename_all` in `#[js(..)]` requires a convention string, \
                         e.g. `#[js(rename_all = \"camelCase\")]`",
                    ));
                }
                _ => unknown.reject_or_preserve(&mut outcome, key.span(), || {
                    format!("unknown variant `#[js(..)]` flag `{key}`")
                })?,
            },
            JsSchemaEntry::Crate(span, _) => {
                unknown.reject_or_preserve(&mut outcome, span, || {
                    "`crate = ..` must be placed on the struct or enum, not on a variant".to_owned()
                })?
            }
        }
    }
    Ok(outcome)
}

/// Strictly parses variant-level `#[js(..)]` attributes for `#[derive(ToJs, FromJs)]`.
pub(crate) fn parse_js_variant_opts(variant: &syn::Variant) -> syn::Result<JsVariantOpts> {
    let opts = parse_all_js_attrs(&variant.attrs, parse_one_js_variant_attr)?;
    validate_js_variant_rename(&variant.fields, opts.rename.as_ref())?;
    Ok(opts)
}

/// Parses one field-level `#[js(..)]` attribute into `out`.
pub(crate) fn parse_one_js_field_attr(
    attr: &Attribute,
    out: &mut JsFieldOpts,
    unknown: UnknownJsEntry,
) -> syn::Result<AttrParseOutcome> {
    let entries = attr.parse_args_with(Punctuated::<JsSchemaEntry, Token![,]>::parse_terminated)?;
    let mut outcome = AttrParseOutcome::Empty;
    for entry in entries {
        match entry {
            JsSchemaEntry::KeyVal(key, val) => match key.to_string().as_str() {
                "rename" => {
                    let value = val.value();
                    if value.is_empty() {
                        return Err(syn::Error::new(
                            val.span(),
                            "`rename` on a field must not be empty",
                        ));
                    }
                    set_once(
                        &mut out.rename,
                        val.span(),
                        (val.span(), value),
                        "rename",
                        "js",
                    )?;
                    outcome.note_recognized();
                }
                other => unknown.reject_or_preserve(&mut outcome, key.span(), || {
                    format!("unknown field `#[js(..)]` attribute `{other}`")
                })?,
            },
            JsSchemaEntry::Flag(key) => match key.to_string().as_str() {
                "rename" => {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rename` in `#[js(..)]` requires a JavaScript property name string, \
                         e.g. `#[js(rename = \"onClick\")]`",
                    ));
                }
                "skip" => {
                    out.mode.set_skip(key.span(), "js")?;
                    outcome.note_recognized();
                }
                "default" => {
                    out.mode.set_default(key.span(), "js")?;
                    outcome.note_recognized();
                }
                "skip_serializing_if_none" => {
                    out.mode.set_skip_if_none(key.span(), "js")?;
                    outcome.note_recognized();
                }
                other => unknown.reject_or_preserve(&mut outcome, key.span(), || {
                    format!(
                        "unknown field `#[js(..)]` flag `{other}`; expected `default`, \
                         `skip`, or `skip_serializing_if_none`"
                    )
                })?,
            },
            JsSchemaEntry::Crate(span, _) => {
                unknown.reject_or_preserve(&mut outcome, span, || {
                    "`crate = ..` must be placed on the struct or enum, not on a field".to_owned()
                })?
            }
        }
    }
    Ok(outcome)
}

/// Strictly parses field-level `#[js(..)]` attributes for `#[derive(ToJs, FromJs)]`.
pub(crate) fn parse_js_field_opts(attrs: &[Attribute]) -> syn::Result<JsFieldOpts> {
    parse_all_js_attrs(attrs, parse_one_js_field_attr)
}

fn parse_all_js_attrs<T: Default>(
    attrs: &[Attribute],
    parse_one: fn(&Attribute, &mut T, UnknownJsEntry) -> syn::Result<AttrParseOutcome>,
) -> syn::Result<T> {
    let mut out = T::default();
    for attr in attrs {
        if attr.path().is_ident("js") {
            parse_one(attr, &mut out, UnknownJsEntry::Reject)?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_cfg_attrs_handles_cfg_mixed_cfg_attr_and_nesting() {
        let item: syn::ItemStruct = syn::parse_quote! {
            #[doc = "kept only on struct"]
            #[cfg(feature = "a")]
            #[cfg_attr(feature = "b", allow(dead_code))]
            #[cfg_attr(feature = "c", derive(Debug), cfg(feature = "d"), doc = "ignored")]
            #[cfg_attr(feature = "e", cfg_attr(feature = "f", cfg(feature = "g"), allow(unused)))]
            #[cfg(not(target_arch = "wasm32"))]
            pub struct S;
        };
        let rendered: Vec<String> = extract_cfg_attrs(&item.attrs)
            .into_iter()
            .map(|ts| ts.to_string())
            .collect();
        assert_eq!(
            rendered,
            vec![
                r#"# [cfg (feature = "a")]"#,
                r#"# [cfg_attr (feature = "c" , cfg (feature = "d"))]"#,
                r#"# [cfg_attr (feature = "e" , cfg_attr (feature = "f" , cfg (feature = "g")))]"#,
                r#"# [cfg (not (target_arch = "wasm32"))]"#,
            ]
        );
    }

    #[test]
    fn extract_cfg_attrs_supports_qualified_core_and_std_paths_and_flattens_conjuncts() {
        let item: syn::ItemStruct = syn::parse_quote! {
            #[core::cfg(feature = "a")]
            #[::core::cfg(all(feature = "b", not(not(feature = "c"))))]
            #[std::cfg_attr(feature = "d", ::std::cfg(feature = "e"), allow(dead_code))]
            #[unknown::cfg(feature = "ignored")]
            #[unknown::cfg_attr(feature = "x", cfg(feature = "y"))]
            pub struct Q;
        };
        let extracted = extract_cfg_attrs(&item.attrs);
        let rendered: Vec<String> = extracted.iter().map(ToString::to_string).collect();
        assert_eq!(
            rendered,
            vec![
                r#"# [core :: cfg (feature = "a")]"#,
                r#"# [:: core :: cfg (all (feature = "b" , not (not (feature = "c"))))]"#,
                r#"# [std :: cfg_attr (feature = "d" , :: std :: cfg (feature = "e"))]"#,
            ]
        );

        let a_plain: syn::ItemStruct = syn::parse_quote! {
            #[cfg(feature = "a")]
            #[cfg(feature = "b")]
            pub struct A;
        };
        let a_all: syn::ItemStruct = syn::parse_quote! {
            #[core::cfg(all(feature = "b", feature = "a"))]
            pub struct B;
        };
        let a_not: syn::ItemStruct = syn::parse_quote! {
            #[cfg(not(feature = "a"))]
            pub struct C;
        };
        let ca = cfg_conjuncts(&extract_cfg_attrs(&a_plain.attrs));
        let cb = cfg_conjuncts(&extract_cfg_attrs(&a_all.attrs));
        let cc = cfg_conjuncts(&extract_cfg_attrs(&a_not.attrs));
        assert_eq!(ca, cb);
        assert!(cfg_sets_contradict(&ca, &cc));
    }
}
