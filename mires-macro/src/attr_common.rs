//! Shared attribute parsing, `extends` upcast emission, and `#[js(..)]` schema parsers reused
//! across `#[js_export]`, `#[js_opaque]`, `#[js_interface]`, `js_bindings!`, and
//! `#[derive(ToJs, FromJs)]`.

use mires_marker_abi::export::{ExportFieldFlags, RenameRule};
use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
    Attribute, GenericArgument, Generics, Ident, LitStr, Path, PathArguments, Token, Type,
    TypePath, WhereClause, WherePredicate,
};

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
                         use `ts = \"\"` for a distinct branded opaque type"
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
) -> TokenStream {
    let const_ident = Ident::new(const_name, Span::call_site());
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    quote! {
        #[doc(hidden)]
        #[allow(dead_code, reason = #reason)]
        impl #impl_generics #ident #ty_generics #where_clause {
            pub const #const_ident: &'static str = #encoded_schema;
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
                    let value = val.value();
                    if value.is_empty() {
                        return Err(syn::Error::new(
                            val.span(),
                            "`rename` on an enum variant must not be empty",
                        ));
                    }
                    out.rename = Some((val.span(), value));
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
pub(crate) fn parse_js_variant_opts(attrs: &[Attribute]) -> syn::Result<JsVariantOpts> {
    parse_all_js_attrs(attrs, parse_one_js_variant_attr)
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
                    set_once(
                        &mut out.rename,
                        val.span(),
                        (val.span(), val.value()),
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
