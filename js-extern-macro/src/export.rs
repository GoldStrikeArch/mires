//! `#[js_export]` expansion for sync functions (including `HashMap`/`BTreeMap` parameter
//! adapters), `async fn` (`TypedPromise<T>`), structs, and stateful inherent `impl` classes.

use std::collections::BTreeSet;

#[cfg(test)]
pub(crate) use mires_marker_abi::export::JS_RESERVED_WORDS;
use mires_marker_abi::export::{
    encode_class_export, encode_default_export, encode_export_schema, encode_export_section,
    is_js_reserved_word, is_valid_chunk_name, try_encode_export_fields, ChunkRole, ClassExportOp,
    ExportFieldFlags, ExportFieldWire, ExportSchemaWire, ExportVariantWire, RenameRule,
    EXPORT_FIELDS_CONST_NAME, EXPORT_MARSHAL_SECTION, EXPORT_OUT_SECTION, EXPORT_SCHEMA_CONST_NAME,
    EXPORT_TAG_CONST_NAME,
};
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
    Attribute, Fields, FnArg, GenericArgument, GenericParam, Generics, Ident, ImplItem, ImplItemFn,
    Item, ItemEnum, ItemFn, ItemImpl, ItemStruct, LitStr, Pat, Path, PathArguments, ReturnType,
    Token, Type, Visibility,
};

use crate::is_js_ident;

/// Arguments parsed from top-level `#[js_export(..)]`.
struct ExportAttr {
    name: Option<String>,
    default: Option<Span>,
    raw: Option<Span>,
    crate_path: Option<Path>,
    chunk: Option<(Span, String)>,
    role: Option<(Span, ChunkRole)>,
    rename_all: Option<(Span, RenameRule)>,
    tag: Option<(Span, String)>,
}

impl ExportAttr {
    fn chunk_spec(&self) -> Option<(&str, ChunkRole)> {
        self.chunk
            .as_ref()
            .map(|(_, name)| (name.as_str(), self.role.map_or(ChunkRole::Main, |(_, r)| r)))
    }

    fn export_link_section(&self) -> Option<String> {
        encode_export_section(self.raw.is_none(), self.chunk_spec())
    }
}

/// One entry inside `#[js_export(..)]`.
enum ExportEntry {
    Name(Span, String),
    Default(Span),
    Raw(Span),
    Crate(Span, Path),
    Chunk(Span, String),
    Role(Span, String),
    RenameAll(Span, String),
    Rename(Span, String),
    Tag(Span, String),
    Getter(Span),
    Setter(Span),
    Skip(Span),
    SkipSerializingIfNone(Span),
}

impl Parse for ExportEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(Token![crate]) {
            let kw = input.parse::<Token![crate]>()?;
            if !input.peek(Token![=]) {
                return Err(syn::Error::new(
                    kw.span(),
                    "`crate` in `#[js_export(..)]` requires a crate path, \
                     e.g. `#[js_export(crate = mires_js)]`",
                ));
            }
            input.parse::<Token![=]>()?;
            let path: Path = input.parse()?;
            return Ok(Self::Crate(kw.span(), path));
        }

        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "name" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`name` in `#[js_export(..)]` requires a JavaScript identifier string, \
                         e.g. `#[js_export(name = \"myFunc\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::Name(lit.span(), lit.value()))
            }
            "default" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`default` in `#[js_export(..)]` takes no value",
                    ));
                }
                Ok(Self::Default(key.span()))
            }
            "raw" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`raw` in `#[js_export(..)]` takes no value",
                    ));
                }
                Ok(Self::Raw(key.span()))
            }
            "chunk" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`chunk` in `#[js_export(..)]` requires a chunk name string, \
                         e.g. `#[js_export(chunk = \"counter\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::Chunk(lit.span(), lit.value()))
            }
            "role" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`role` in `#[js_export(..)]` requires a role string, \
                         e.g. `#[js_export(chunk = \"counter\", role = \"island\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::Role(lit.span(), lit.value()))
            }
            "rename_all" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rename_all` in `#[js_export(..)]` requires a convention string, \
                         e.g. `#[js_export(rename_all = \"camelCase\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::RenameAll(lit.span(), lit.value()))
            }
            "rename" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rename` in `#[js_export(..)]` requires a JavaScript property name string, \
                         e.g. `#[js_export(rename = \"onClick\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::Rename(lit.span(), lit.value()))
            }
            "tag" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`tag` in `#[js_export(..)]` requires a JavaScript property name string, \
                         e.g. `#[js_export(tag = \"kind\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::Tag(lit.span(), lit.value()))
            }
            "getter" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`getter` in `#[js_export(..)]` takes no value",
                    ));
                }
                Ok(Self::Getter(key.span()))
            }
            "setter" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`setter` in `#[js_export(..)]` takes no value",
                    ));
                }
                Ok(Self::Setter(key.span()))
            }
            "skip" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`skip` in `#[js_export(..)]` takes no value",
                    ));
                }
                Ok(Self::Skip(key.span()))
            }
            "skip_serializing_if_none" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`skip_serializing_if_none` in `#[js_export(..)]` takes no value",
                    ));
                }
                Ok(Self::SkipSerializingIfNone(key.span()))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[js_export]` argument `{other}`; expected `name = \"..\"`, \
                     `default`, `raw`, `chunk = \"..\"`, `role = \"..\"`, `rename_all = \"..\"`, \
                     `rename = \"..\"`, `tag = \"..\"`, `getter`, `setter`, `skip`, \
                     `skip_serializing_if_none`, or `crate = <path>`"
                ),
            )),
        }
    }
}

impl Parse for ExportAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut name = None;
        let mut default = None;
        let mut raw = None;
        let mut crate_path = None;
        let mut chunk = None;
        let mut role = None;
        let mut rename_all = None;
        let mut tag = None;

        for entry in Punctuated::<ExportEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                ExportEntry::Name(span, value) => {
                    if name.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `name` in `#[js_export(..)]`",
                        ));
                    }
                    validate_js_export_ident(&value, span)?;
                    name = Some(value);
                }
                ExportEntry::Default(span) => {
                    if default.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `default` in `#[js_export(..)]`",
                        ));
                    }
                    default = Some(span);
                }
                ExportEntry::Raw(span) => {
                    if raw.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `raw` in `#[js_export(..)]`",
                        ));
                    }
                    raw = Some(span);
                }
                ExportEntry::Crate(span, path) => {
                    if crate_path.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `crate` in `#[js_export(..)]`",
                        ));
                    }
                    crate_path = Some(path);
                }
                ExportEntry::Chunk(span, value) => {
                    if chunk.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `chunk` in `#[js_export(..)]`",
                        ));
                    }
                    if !is_valid_chunk_name(&value) {
                        return Err(syn::Error::new(
                            span,
                            format!(
                                "`{value}` is not a valid chunk name: must be non-empty and \
                                 contain only ASCII alphanumerics, `_`, `-`, or `$`"
                            ),
                        ));
                    }
                    chunk = Some((span, value));
                }
                ExportEntry::Role(span, value) => {
                    if role.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `role` in `#[js_export(..)]`",
                        ));
                    }
                    let parsed = ChunkRole::parse(&value).ok_or_else(|| {
                        syn::Error::new(
                            span,
                            format!(
                                "unknown `#[js_export]` role `{value}`; expected `\"main\"`, \
                                 `\"island\"`, `\"worker\"`, or `\"procedure\"`"
                            ),
                        )
                    })?;
                    role = Some((span, parsed));
                }
                ExportEntry::RenameAll(span, value) => {
                    if rename_all.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_all` in `#[js_export(..)]`",
                        ));
                    }
                    let parsed = RenameRule::parse(&value).ok_or_else(|| {
                        syn::Error::new(
                            span,
                            format!(
                                "unknown `rename_all` convention `{value}`; expected \
                                 `\"camelCase\"`, `\"snake_case\"`, `\"PascalCase\"`, \
                                 `\"kebab-case\"`, or `\"SCREAMING_SNAKE_CASE\"`"
                            ),
                        )
                    })?;
                    rename_all = Some((span, parsed));
                }
                ExportEntry::Tag(span, value) => {
                    if tag.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `tag` in `#[js_export(..)]`",
                        ));
                    }
                    validate_js_tag_ident(&value, span)?;
                    tag = Some((span, value));
                }
                ExportEntry::Rename(span, _) => {
                    return Err(syn::Error::new(
                        span,
                        "`rename` can only be used on fields of a `#[js_export]` struct or enum \
                         (use `name = \"..\"` on functions or `impl` blocks)",
                    ));
                }
                ExportEntry::Getter(span) => {
                    return Err(syn::Error::new(
                        span,
                        "`getter` can only be used on methods inside a `#[js_export] impl` block",
                    ));
                }
                ExportEntry::Setter(span) => {
                    return Err(syn::Error::new(
                        span,
                        "`setter` can only be used on methods inside a `#[js_export] impl` block",
                    ));
                }
                ExportEntry::Skip(span) => {
                    return Err(syn::Error::new(
                        span,
                        "`skip` can only be used on methods inside a `#[js_export] impl` block or \
                         fields of a `#[js_export]` struct/enum",
                    ));
                }
                ExportEntry::SkipSerializingIfNone(span) => {
                    return Err(syn::Error::new(
                        span,
                        "`skip_serializing_if_none` can only be used on named fields of a \
                         `#[js_export]` struct or enum",
                    ));
                }
            }
        }

        if let (None, Some((role_span, _))) = (&chunk, &role) {
            return Err(syn::Error::new(
                *role_span,
                "`role` in `#[js_export(..)]` requires `chunk = \"..\"`",
            ));
        }

        Ok(Self {
            name,
            default,
            raw,
            crate_path,
            chunk,
            role,
            rename_all,
            tag,
        })
    }
}

/// Accessor kind declared by `#[js_export(getter)]` or `#[js_export(setter)]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MethodAccessor {
    Getter,
    Setter,
}

/// Method-level `#[js_export(..)]` inside a `#[js_export] impl` block.
struct MethodExportAttr {
    name: Option<String>,
    skip: Option<Span>,
    accessor: Option<MethodAccessor>,
}

impl Parse for MethodExportAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut name = None;
        let mut skip = None;
        let mut accessor: Option<(Span, MethodAccessor)> = None;
        for entry in Punctuated::<ExportEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                ExportEntry::Name(span, value) => {
                    if name.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `name` in `#[js_export(..)]`",
                        ));
                    }
                    validate_js_method_ident(&value, span)?;
                    name = Some(value);
                }
                ExportEntry::Skip(span) => {
                    if skip.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `skip` in `#[js_export(..)]`",
                        ));
                    }
                    skip = Some(span);
                }
                ExportEntry::Getter(span) => match accessor {
                    Some((_, MethodAccessor::Getter)) => {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `getter` in `#[js_export(..)]`",
                        ));
                    }
                    Some((_, MethodAccessor::Setter)) => {
                        return Err(syn::Error::new(
                            span,
                            "`getter` and `setter` cannot be combined in `#[js_export(..)]`",
                        ));
                    }
                    None => accessor = Some((span, MethodAccessor::Getter)),
                },
                ExportEntry::Setter(span) => match accessor {
                    Some((_, MethodAccessor::Setter)) => {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `setter` in `#[js_export(..)]`",
                        ));
                    }
                    Some((_, MethodAccessor::Getter)) => {
                        return Err(syn::Error::new(
                            span,
                            "`getter` and `setter` cannot be combined in `#[js_export(..)]`",
                        ));
                    }
                    None => accessor = Some((span, MethodAccessor::Setter)),
                },
                ExportEntry::Default(span) => {
                    return Err(syn::Error::new(
                        span,
                        "`default` must be placed on the `#[js_export] impl` block rather than an \
                         individual method",
                    ));
                }
                ExportEntry::Raw(span) => {
                    return Err(syn::Error::new(
                        span,
                        "`raw` is not supported on methods inside `#[js_export] impl`",
                    ));
                }
                ExportEntry::Crate(span, _) => {
                    return Err(syn::Error::new(
                        span,
                        "`crate` must be placed on the `#[js_export] impl` block rather than an \
                         individual method",
                    ));
                }
                ExportEntry::Chunk(span, _) => {
                    return Err(syn::Error::new(
                        span,
                        "`chunk` is not supported on methods inside `#[js_export] impl`",
                    ));
                }
                ExportEntry::Role(span, _) => {
                    return Err(syn::Error::new(
                        span,
                        "`role` is not supported on methods inside `#[js_export] impl`",
                    ));
                }
                ExportEntry::RenameAll(span, _) => {
                    return Err(syn::Error::new(
                        span,
                        "`rename_all` must be placed on the `#[js_export] impl` block rather \
                         than an individual method",
                    ));
                }
                ExportEntry::Tag(span, _) => {
                    return Err(syn::Error::new(
                        span,
                        "`tag` is only supported on `#[js_export]` enums",
                    ));
                }
                ExportEntry::Rename(span, _) => {
                    return Err(syn::Error::new(
                        span,
                        "`rename` is for struct/enum fields; use `#[js_export(name = \"..\")]` \
                         on methods",
                    ));
                }
                ExportEntry::SkipSerializingIfNone(span) => {
                    return Err(syn::Error::new(
                        span,
                        "`skip_serializing_if_none` is only supported on struct/enum fields",
                    ));
                }
            }
        }
        if let (Some(_), Some(skip_span)) = (&name, skip) {
            return Err(syn::Error::new(
                skip_span,
                "`skip` cannot be combined with `name` in `#[js_export(..)]`",
            ));
        }
        if let (Some(_), Some(skip_span)) = (accessor, skip) {
            return Err(syn::Error::new(
                skip_span,
                "`skip` cannot be combined with `getter` or `setter` in `#[js_export(..)]`",
            ));
        }
        Ok(Self {
            name,
            skip,
            accessor: accessor.map(|(_, kind)| kind),
        })
    }
}

/// Field-level `#[js_export(..)]` inside a `#[js_export]` struct or enum.
#[derive(Default)]
struct FieldExportAttr {
    rename: Option<(Span, String)>,
    skip: Option<Span>,
    default: Option<Span>,
    skip_if_none: Option<Span>,
}

impl FieldExportAttr {
    fn is_empty(&self) -> bool {
        self.rename.is_none()
            && self.skip.is_none()
            && self.default.is_none()
            && self.skip_if_none.is_none()
    }
}

impl Parse for FieldExportAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut out = Self::default();
        for entry in Punctuated::<ExportEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                ExportEntry::Rename(span, value) => {
                    if out.rename.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename` in field `#[js_export(..)]`",
                        ));
                    }
                    validate_js_field_ident(&value, span)?;
                    out.rename = Some((span, value));
                }
                ExportEntry::Skip(span) => {
                    if out.skip.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `skip` in field `#[js_export(..)]`",
                        ));
                    }
                    out.skip = Some(span);
                }
                ExportEntry::Default(span) => {
                    if out.default.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `default` in field `#[js_export(..)]`",
                        ));
                    }
                    out.default = Some(span);
                }
                ExportEntry::SkipSerializingIfNone(span) => {
                    if out.skip_if_none.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `skip_serializing_if_none` in field `#[js_export(..)]`",
                        ));
                    }
                    out.skip_if_none = Some(span);
                }
                ExportEntry::Name(span, _) => {
                    return Err(syn::Error::new(
                        span,
                        "use `#[js_export(rename = \"..\")]` on struct/enum fields",
                    ));
                }
                ExportEntry::Raw(span)
                | ExportEntry::Crate(span, _)
                | ExportEntry::Chunk(span, _)
                | ExportEntry::Role(span, _)
                | ExportEntry::RenameAll(span, _)
                | ExportEntry::Tag(span, _)
                | ExportEntry::Getter(span)
                | ExportEntry::Setter(span) => {
                    return Err(syn::Error::new(
                        span,
                        "only `rename = \"..\"`, `skip`, `default`, and `skip_serializing_if_none` \
                         are supported on struct/enum field `#[js_export(..)]`",
                    ));
                }
            }
        }
        Ok(out)
    }
}

/// Variant-level `#[js_export(..)]` / `#[js(..)]` inside a `#[js_export]` enum.
#[derive(Default)]
struct VariantExportAttr {
    rename: Option<(Span, String)>,
    rename_all: Option<(Span, RenameRule)>,
}

impl VariantExportAttr {
    fn is_empty(&self) -> bool {
        self.rename.is_none() && self.rename_all.is_none()
    }
}

impl Parse for VariantExportAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut out = Self::default();
        for entry in Punctuated::<ExportEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                ExportEntry::Rename(span, value) => {
                    if out.rename.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename` in variant `#[js_export(..)]`",
                        ));
                    }
                    validate_js_variant_name(&value, span)?;
                    out.rename = Some((span, value));
                }
                ExportEntry::RenameAll(span, value) => {
                    if out.rename_all.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_all` in variant `#[js_export(..)]`",
                        ));
                    }
                    let rule = parse_rename_rule(&value, span)?;
                    out.rename_all = Some((span, rule));
                }
                ExportEntry::Name(span, _) => {
                    return Err(syn::Error::new(
                        span,
                        "use `#[js_export(rename = \"..\")]` on enum variants",
                    ));
                }
                ExportEntry::Default(span)
                | ExportEntry::Raw(span)
                | ExportEntry::Crate(span, _)
                | ExportEntry::Chunk(span, _)
                | ExportEntry::Role(span, _)
                | ExportEntry::Tag(span, _)
                | ExportEntry::Getter(span)
                | ExportEntry::Setter(span)
                | ExportEntry::Skip(span)
                | ExportEntry::SkipSerializingIfNone(span) => {
                    return Err(syn::Error::new(
                        span,
                        "only `rename = \"..\"` and `rename_all = \"..\"` are supported on enum \
                         variant `#[js_export(..)]`",
                    ));
                }
            }
        }
        Ok(out)
    }
}

fn parse_rename_rule(value: &str, span: Span) -> syn::Result<RenameRule> {
    RenameRule::parse(value).ok_or_else(|| {
        syn::Error::new(
            span,
            format!(
                "unknown `rename_all` convention `{value}`; expected `\"camelCase\"`, \
                 `\"snake_case\"`, `\"PascalCase\"`, `\"kebab-case\"`, or \
                 `\"SCREAMING_SNAKE_CASE\"`"
            ),
        )
    })
}

/// Validates an enum variant JS tag string (allows arbitrary non-empty strings like `"ping-pong"`).
fn validate_js_variant_name(name: &str, span: Span) -> syn::Result<()> {
    if name.is_empty() {
        return Err(syn::Error::new(
            span,
            "`rename` on an enum variant must not be empty",
        ));
    }
    Ok(())
}

/// Whether `name` is a valid JavaScript object property key for a struct/enum field, permitting
/// `kebab-case` hyphens (automatically bracket-quoted by `jsast`).
fn is_js_field_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_' || first == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '-'))
}

/// Validates that `name` is a legal JavaScript object property key for a struct/enum field.
fn validate_js_field_ident(name: &str, span: Span) -> syn::Result<()> {
    if name.is_empty() {
        return Err(syn::Error::new(
            span,
            "`rename` in `#[js_export(rename = \"..\")]` must not be empty",
        ));
    }
    if !is_js_field_name(name) {
        return Err(syn::Error::new(
            span,
            format!(
                "`{name}` is not a valid JavaScript property identifier: it must start with an \
                 ASCII letter, `_`, or `$`, and contain only ASCII alphanumerics, `_`, `$`, or `-`"
            ),
        ));
    }
    if matches!(name, "TAG" | "__proto__") {
        return Err(syn::Error::new(
            span,
            format!("`{name}` is reserved and cannot be used as a `#[js_export]` field name"),
        ));
    }
    Ok(())
}

/// Validates that `name` is a legal JavaScript identifier for an enum discriminant tag property.
fn validate_js_tag_ident(name: &str, span: Span) -> syn::Result<()> {
    if name.is_empty() {
        return Err(syn::Error::new(
            span,
            "`tag` in `#[js_export(tag = \"..\")]` must not be empty",
        ));
    }
    if !is_js_ident(name) {
        return Err(syn::Error::new(
            span,
            format!(
                "`{name}` is not a valid JavaScript identifier for `tag`: it must start with an \
                 ASCII letter, `_`, or `$`, and contain only ASCII alphanumerics, `_`, or `$`"
            ),
        ));
    }
    if name == "__proto__" {
        return Err(syn::Error::new(
            span,
            "`__proto__` is reserved and cannot be used as a `#[js_export(tag = \"..\")]` name",
        ));
    }
    Ok(())
}

/// Validates that `name` is a legal JavaScript top-level identifier (for exports and class names).
fn validate_js_export_ident(name: &str, span: Span) -> syn::Result<()> {
    if name.is_empty() {
        return Err(syn::Error::new(
            span,
            "`name` in `#[js_export(name = \"..\")]` must not be empty",
        ));
    }
    if !is_js_ident(name) {
        return Err(syn::Error::new(
            span,
            format!(
                "`{name}` is not a valid JavaScript identifier: it must start with an ASCII \
                 letter, `_`, or `$`, and contain only ASCII alphanumerics, `_`, or `$`"
            ),
        ));
    }
    if is_js_reserved_word(name) {
        return Err(syn::Error::new(
            span,
            format!(
                "`{name}` is a JavaScript reserved word and cannot be used as a `#[js_export]` name"
            ),
        ));
    }
    Ok(())
}

/// Validates that `name` is a legal JavaScript class method identifier.
fn validate_js_method_ident(name: &str, span: Span) -> syn::Result<()> {
    if name.is_empty() {
        return Err(syn::Error::new(
            span,
            "`name` in `#[js_export(name = \"..\")]` must not be empty",
        ));
    }
    if !is_js_ident(name) {
        return Err(syn::Error::new(
            span,
            format!(
                "`{name}` is not a valid JavaScript method identifier: it must start with an \
                 ASCII letter, `_`, or `$`, and contain only ASCII alphanumerics, `_`, or `$`"
            ),
        ));
    }
    if matches!(name, "constructor" | "__drop") {
        return Err(syn::Error::new(
            span,
            format!(
                "`{name}` is reserved for class lifecycle handling and cannot be used as a \
                 `#[js_export]` method name"
            ),
        ));
    }
    Ok(())
}

/// Entry point for `#[js_export]` supporting `fn`, `async fn`, `struct`, `enum`, and inherent `impl`.
pub(crate) fn expand_export(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let args: ExportAttr = syn::parse2(attr)?;
    let parsed: Item = syn::parse2(item)?;
    match parsed {
        Item::Fn(function) => expand_export_fn(&args, function),
        Item::Struct(item_struct) => expand_export_struct(&args, item_struct),
        Item::Enum(item_enum) => expand_export_enum(&args, item_enum),
        Item::Impl(item_impl) => expand_export_impl(&args, item_impl),
        other => Err(syn::Error::new(
            other.span(),
            "`#[js_export]` can only be applied to functions, structs, enums, or inherent `impl` blocks",
        )),
    }
}

/// Resolves the hidden `__export` runtime support module path.
pub(crate) fn rt_support_path(crate_path: Option<&Path>) -> TokenStream {
    match crate_path {
        Some(path) => quote! { #path::__export },
        None => quote! { ::mires::__export },
    }
}

/// Rejects type and const generic parameters on wrapped exports (lifetimes are allowed).
fn reject_non_lifetime_generics(generics: &Generics, context: &str) -> syn::Result<()> {
    for param in &generics.params {
        if !matches!(param, GenericParam::Lifetime(_)) {
            return Err(syn::Error::new(
                param.span(),
                format!("`#[js_export]` does not support generic {context}"),
            ));
        }
    }
    Ok(())
}

/// Map collection kinds recognized syntactically on top-level exported parameters.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MapKind {
    HashMap,
    BTreeMap,
}

/// Set collection kinds recognized syntactically on top-level exported parameters.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SetKind {
    HashSet,
    BTreeSet,
}

/// Conversion mode when building wrapper parameter lists.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ParamMode {
    Raw,
    Sync,
    Async,
}

/// Unwraps any invisible proc-macro `Type::Group` delimiters around `ty`.
pub(crate) fn unwrap_type_group(mut ty: &Type) -> &Type {
    while let Type::Group(group) = ty {
        ty = &group.elem;
    }
    ty
}

/// Matches top-level `HashMap<K, V>` or `BTreeMap<K, V>` by last path segment and 2 type args.
fn classify_map_param(ty: &Type) -> Option<(MapKind, &Type, &Type)> {
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let last = type_path.path.segments.last()?;
    let kind = match last.ident.to_string().as_str() {
        "HashMap" => MapKind::HashMap,
        "BTreeMap" => MapKind::BTreeMap,
        _ => return None,
    };
    let PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    if args.args.len() != 2 {
        return None;
    }
    let mut iter = args.args.iter();
    let (Some(GenericArgument::Type(key_ty)), Some(GenericArgument::Type(val_ty))) =
        (iter.next(), iter.next())
    else {
        return None;
    };
    Some((kind, key_ty, val_ty))
}

/// Matches top-level `HashSet<T>` or `BTreeSet<T>` by last path segment and 1 type arg.
fn classify_set_param(ty: &Type) -> Option<(SetKind, &Type)> {
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let last = type_path.path.segments.last()?;
    let kind = match last.ident.to_string().as_str() {
        "HashSet" => SetKind::HashSet,
        "BTreeSet" => SetKind::BTreeSet,
        _ => return None,
    };
    let PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    if args.args.len() != 1 {
        return None;
    }
    let Some(GenericArgument::Type(elem_ty)) = args.args.first() else {
        return None;
    };
    Some((kind, elem_ty))
}

/// Prepared return type and value-conversion expression for `#[js_export]` wrappers.
///
/// Rewrites `BTreeMap<K, V>` and `BTreeSet<T>` (direct, `Option<...>`, and `Result<..., E>`)
/// returns into `JsBTreeMapEntries<K, V>` / `JsBTreeSetEntries<T>` so `export_boundary.rs`
/// marshals them to JS `Record`/`Map`/`Set` without coupling to `alloc::collections`'s internal
/// B-tree node layout.
struct PreparedReturn {
    wrapper_ret_ty: Type,
    wrapper_output: ReturnType,
    wrap_expr: fn(TokenStream, &TokenStream) -> TokenStream,
}

fn identity_return_expr(expr: TokenStream, _rt: &TokenStream) -> TokenStream {
    expr
}

fn wrap_btree_direct(expr: TokenStream, rt: &TokenStream) -> TokenStream {
    quote! { #rt::JsBTreeMapEntries(::core::iter::FromIterator::from_iter(#expr)) }
}

fn wrap_btree_option(expr: TokenStream, rt: &TokenStream) -> TokenStream {
    quote! {
        ::core::option::Option::map(#expr, |__mires_m| {
            #rt::JsBTreeMapEntries(::core::iter::FromIterator::from_iter(__mires_m))
        })
    }
}

fn wrap_btree_result(expr: TokenStream, rt: &TokenStream) -> TokenStream {
    quote! {
        ::core::result::Result::map(#expr, |__mires_m| {
            #rt::JsBTreeMapEntries(::core::iter::FromIterator::from_iter(__mires_m))
        })
    }
}

fn wrap_btree_set_direct(expr: TokenStream, rt: &TokenStream) -> TokenStream {
    quote! { #rt::JsBTreeSetEntries(::core::iter::FromIterator::from_iter(#expr)) }
}

fn wrap_btree_set_option(expr: TokenStream, rt: &TokenStream) -> TokenStream {
    quote! {
        ::core::option::Option::map(#expr, |__mires_s| {
            #rt::JsBTreeSetEntries(::core::iter::FromIterator::from_iter(__mires_s))
        })
    }
}

fn wrap_btree_set_result(expr: TokenStream, rt: &TokenStream) -> TokenStream {
    quote! {
        ::core::result::Result::map(#expr, |__mires_s| {
            #rt::JsBTreeSetEntries(::core::iter::FromIterator::from_iter(__mires_s))
        })
    }
}

fn prepare_wrapper_return(
    output: &ReturnType,
    rt: &TokenStream,
    mode: ParamMode,
    self_ty_sub: Option<&Type>,
) -> PreparedReturn {
    let raw_ty: Type = match output {
        ReturnType::Default => syn::parse_quote!(()),
        ReturnType::Type(_, ty) => match self_ty_sub {
            Some(self_ty) => substitute_self_type(ty, self_ty),
            None => (**ty).clone(),
        },
    };
    let identity = |ty: Type| {
        let wrapper_output = match output {
            ReturnType::Default => ReturnType::Default,
            ReturnType::Type(arrow, _) => ReturnType::Type(*arrow, Box::new(ty.clone())),
        };
        PreparedReturn {
            wrapper_ret_ty: ty,
            wrapper_output,
            wrap_expr: identity_return_expr,
        }
    };
    if mode == ParamMode::Raw {
        return identity(raw_ty);
    }
    if let Some((MapKind::BTreeMap, k, v)) = classify_map_param(&raw_ty) {
        let mapped_ty: Type = syn::parse_quote!(#rt::JsBTreeMapEntries<#k, #v>);
        return PreparedReturn {
            wrapper_output: syn::parse_quote!(-> #mapped_ty),
            wrapper_ret_ty: mapped_ty,
            wrap_expr: wrap_btree_direct,
        };
    }
    if let Some((SetKind::BTreeSet, elem)) = classify_set_param(&raw_ty) {
        let mapped_ty: Type = syn::parse_quote!(#rt::JsBTreeSetEntries<#elem>);
        return PreparedReturn {
            wrapper_output: syn::parse_quote!(-> #mapped_ty),
            wrapper_ret_ty: mapped_ty,
            wrap_expr: wrap_btree_set_direct,
        };
    }
    if let Type::Path(type_path) = unwrap_type_group(&raw_ty) {
        if type_path.qself.is_none() {
            if let Some(last) = type_path.path.segments.last() {
                if let PathArguments::AngleBracketed(args) = &last.arguments {
                    let seg = last.ident.to_string();
                    if seg == "Option" && args.args.len() == 1 {
                        if let Some(GenericArgument::Type(inner)) = args.args.first() {
                            if let Some((MapKind::BTreeMap, k, v)) = classify_map_param(inner) {
                                let mapped_ty: Type = syn::parse_quote!(
                                    ::core::option::Option<#rt::JsBTreeMapEntries<#k, #v>>
                                );
                                return PreparedReturn {
                                    wrapper_output: syn::parse_quote!(-> #mapped_ty),
                                    wrapper_ret_ty: mapped_ty,
                                    wrap_expr: wrap_btree_option,
                                };
                            }
                            if let Some((SetKind::BTreeSet, elem)) = classify_set_param(inner) {
                                let mapped_ty: Type = syn::parse_quote!(
                                    ::core::option::Option<#rt::JsBTreeSetEntries<#elem>>
                                );
                                return PreparedReturn {
                                    wrapper_output: syn::parse_quote!(-> #mapped_ty),
                                    wrapper_ret_ty: mapped_ty,
                                    wrap_expr: wrap_btree_set_option,
                                };
                            }
                        }
                    } else if seg == "Result" && args.args.len() == 2 {
                        let mut iter = args.args.iter();
                        if let (
                            Some(GenericArgument::Type(ok_ty)),
                            Some(GenericArgument::Type(err_ty)),
                        ) = (iter.next(), iter.next())
                        {
                            if let Some((MapKind::BTreeMap, k, v)) = classify_map_param(ok_ty) {
                                let mapped_ty: Type = syn::parse_quote!(
                                    ::core::result::Result<#rt::JsBTreeMapEntries<#k, #v>, #err_ty>
                                );
                                return PreparedReturn {
                                    wrapper_output: syn::parse_quote!(-> #mapped_ty),
                                    wrapper_ret_ty: mapped_ty,
                                    wrap_expr: wrap_btree_result,
                                };
                            }
                            if let Some((SetKind::BTreeSet, elem)) = classify_set_param(ok_ty) {
                                let mapped_ty: Type = syn::parse_quote!(
                                    ::core::result::Result<#rt::JsBTreeSetEntries<#elem>, #err_ty>
                                );
                                return PreparedReturn {
                                    wrapper_output: syn::parse_quote!(-> #mapped_ty),
                                    wrapper_ret_ty: mapped_ty,
                                    wrap_expr: wrap_btree_set_result,
                                };
                            }
                        }
                    }
                }
            }
        }
    }
    identity(raw_ty)
}

/// Whether `ty` is a non-`'static` immutable `&str` reference that needs owning for `async move`.
fn is_non_static_str_ref(ty: &Type) -> bool {
    let Type::Reference(reference) = unwrap_type_group(ty) else {
        return false;
    };
    if reference.mutability.is_some() {
        return false;
    }
    if reference
        .lifetime
        .as_ref()
        .is_some_and(|lt| lt.ident == "static")
    {
        return false;
    }
    let Type::Path(elem_path) = unwrap_type_group(&reference.elem) else {
        return false;
    };
    elem_path.qself.is_none() && elem_path.path.is_ident("str")
}

/// Prepared parameter list and forwarded call expressions for a generated `mires` export wrapper.
struct PreparedParams {
    wrapper_params: Vec<TokenStream>,
    call_args: Vec<TokenStream>,
}

/// Builds wrapper parameters and forwarding expressions from typed function parameters.
fn prepare_wrapper_params<'a>(
    inputs: impl Iterator<Item = &'a FnArg>,
    rt: &TokenStream,
    mode: ParamMode,
    self_ty_sub: Option<&Type>,
) -> syn::Result<PreparedParams> {
    let mut wrapper_params = Vec::new();
    let mut call_args = Vec::new();

    for (idx, arg) in inputs.enumerate() {
        let FnArg::Typed(pat_type) = arg else {
            return Err(syn::Error::new(
                arg.span(),
                "unexpected `self` receiver in exported function",
            ));
        };
        let param_ident = match pat_type.pat.as_ref() {
            Pat::Ident(pat_ident)
                if pat_ident.subpat.is_none()
                    && pat_ident.ident != "__mires_self"
                    && pat_ident.ident != "__mires_ptr"
                    && pat_ident.ident != "__mires_owned"
                    && pat_ident.ident != "__mires_export_out" =>
            {
                pat_ident.ident.clone()
            }
            _ => format_ident!("__mires_arg_{idx}"),
        };
        let param_ty = match self_ty_sub {
            Some(self_ty) => substitute_self_type(&pat_type.ty, self_ty),
            None => (*pat_type.ty).clone(),
        };

        if mode != ParamMode::Raw {
            if let Some((kind, key_ty, val_ty)) = classify_map_param(&param_ty) {
                let carrier = match kind {
                    MapKind::HashMap => quote! { #rt::JsMapEntries<#key_ty, #val_ty> },
                    MapKind::BTreeMap => quote! { #rt::JsBTreeMapEntries<#key_ty, #val_ty> },
                };
                wrapper_params.push(quote! { #param_ident: #carrier });
                call_args.push(quote! { ::core::iter::FromIterator::from_iter(#param_ident.0) });
                continue;
            }
            if let Some((kind, elem_ty)) = classify_set_param(&param_ty) {
                let carrier = match kind {
                    SetKind::HashSet => quote! { #rt::JsSetEntries<#elem_ty> },
                    SetKind::BTreeSet => quote! { #rt::JsBTreeSetEntries<#elem_ty> },
                };
                wrapper_params.push(quote! { #param_ident: #carrier });
                call_args.push(quote! { ::core::iter::FromIterator::from_iter(#param_ident.0) });
                continue;
            }
        }
        if mode == ParamMode::Async && is_non_static_str_ref(&param_ty) {
            wrapper_params.push(quote! { #param_ident: #rt::String });
            call_args.push(quote! { #param_ident.as_str() });
        } else {
            wrapper_params.push(quote! { #param_ident: #param_ty });
            call_args.push(quote! { #param_ident });
        }
    }

    Ok(PreparedParams {
        wrapper_params,
        call_args,
    })
}

/// Validates function-signature properties that would fail under `cfg(mires)` so host builds
/// (`cargo test`) report identical compile-time diagnostics.
fn validate_export_fn_signature(sig: &syn::Signature, is_method: bool) -> syn::Result<()> {
    if let Some(unsafety) = &sig.unsafety {
        let message = if is_method {
            "`#[js_export]` cannot export `unsafe fn` methods; wrap the unsafe call inside a safe \
             method or mark it `#[js_export(skip)]`"
        } else {
            "`#[js_export]` cannot be applied to `unsafe fn`; wrap the unsafe call inside a safe \
             function"
        };
        return Err(syn::Error::new(unsafety.span(), message));
    }
    if let Some(variadic) = &sig.variadic {
        return Err(syn::Error::new(
            variadic.span(),
            "`#[js_export]` does not support variadic functions",
        ));
    }
    Ok(())
}

/// Resolves the JavaScript export name for a free function.
fn resolve_fn_export_name(args: &ExportAttr, fn_ident: &Ident) -> syn::Result<String> {
    if let (Some(_), Some((rename_span, _))) = (&args.name, &args.rename_all) {
        return Err(syn::Error::new(
            *rename_span,
            "`rename_all` cannot be combined with explicit `name` on a free function",
        ));
    }
    let local_name = if let Some(name) = &args.name {
        name.clone()
    } else {
        let raw_ident = fn_ident.to_string();
        let raw_name = raw_ident.strip_prefix("r#").unwrap_or(&raw_ident);
        let resolved = match &args.rename_all {
            Some((_, rule)) => rule.apply(raw_name),
            None => raw_name.to_owned(),
        };
        validate_js_export_ident(&resolved, fn_ident.span())?;
        resolved
    };
    if args.default.is_some() {
        Ok(encode_default_export(&local_name))
    } else {
        Ok(local_name)
    }
}

/// Extracts `#[doc = ...]` attributes so generated `#[js_export]` wrappers forward Rust doc
/// comments to `backend/src/dts.rs` for `.d.ts` JSDoc synthesis.
fn doc_attrs(attrs: &[Attribute]) -> Vec<&Attribute> {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident("doc"))
        .collect()
}

/// Expands `#[js_export]` on a synchronous or `async` free function.
fn expand_export_fn(args: &ExportAttr, function: ItemFn) -> syn::Result<TokenStream> {
    if let Some((tag_span, _)) = &args.tag {
        return Err(syn::Error::new(
            *tag_span,
            "`tag` is only supported on `#[js_export]` enums",
        ));
    }
    if function.sig.asyncness.is_some() {
        return expand_export_async_fn(args, function);
    }

    validate_export_fn_signature(&function.sig, false)?;
    reject_non_lifetime_generics(&function.sig.generics, "functions")?;
    let js_name = resolve_fn_export_name(args, &function.sig.ident)?;
    let rt = rt_support_path(args.crate_path.as_ref());
    let mode = if args.raw.is_some() {
        ParamMode::Raw
    } else {
        ParamMode::Sync
    };
    let prepared = prepare_wrapper_params(function.sig.inputs.iter(), &rt, mode, None)?;
    let prepared_ret = prepare_wrapper_return(&function.sig.output, &rt, mode, None);
    let fn_ident = &function.sig.ident;
    let generics = &function.sig.generics;
    let where_clause = &function.sig.generics.where_clause;
    let ret_output = &prepared_ret.wrapper_output;
    let wrapper_params = &prepared.wrapper_params;
    let call_args = &prepared.call_args;
    let body_expr = (prepared_ret.wrap_expr)(quote! { #fn_ident(#(#call_args),*) }, &rt);
    let docs = doc_attrs(&function.attrs);
    let section_attr = match args.export_link_section() {
        Some(section) => quote! { #[unsafe(link_section = #section)] },
        None => quote! {},
    };

    Ok(quote! {
        #[allow(
            clippy::needless_pass_by_value,
            reason = "JavaScript boundary exports take owned arguments by value"
        )]
        #function

        #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
        const _: () = {
            #[cfg(mires)]
            const _: () = {
                #(#docs)*
                #[unsafe(export_name = #js_name)]
                #section_attr
                fn __mires_export #generics (#(#wrapper_params),*) #ret_output #where_clause {
                    #body_expr
                }
            };
        };
    })
}

/// Expands `#[js_export]` on an `async fn`, returning `TypedPromise<R>` on `cfg(mires)`.
fn expand_export_async_fn(args: &ExportAttr, function: ItemFn) -> syn::Result<TokenStream> {
    if let Some(raw_span) = args.raw {
        return Err(syn::Error::new(
            raw_span,
            "`#[js_export(raw)]` cannot be used on `async fn`",
        ));
    }
    validate_export_fn_signature(&function.sig, false)?;
    reject_non_lifetime_generics(&function.sig.generics, "`async fn` exports")?;

    let js_name = resolve_fn_export_name(args, &function.sig.ident)?;
    let export_section = args
        .export_link_section()
        .unwrap_or_else(|| EXPORT_MARSHAL_SECTION.to_owned());
    let rt = rt_support_path(args.crate_path.as_ref());
    let prepared = prepare_wrapper_params(function.sig.inputs.iter(), &rt, ParamMode::Async, None)?;
    let prepared_ret = prepare_wrapper_return(&function.sig.output, &rt, ParamMode::Async, None);
    let fn_ident = &function.sig.ident;
    let ret_ty = &prepared_ret.wrapper_ret_ty;
    let wrapper_params = &prepared.wrapper_params;
    let call_args = &prepared.call_args;
    let awaited = (prepared_ret.wrap_expr)(quote! { #fn_ident(#(#call_args),*).await }, &rt);
    let docs = doc_attrs(&function.attrs);

    Ok(quote! {
        #[allow(
            clippy::needless_pass_by_value,
            reason = "JavaScript boundary exports take owned arguments by value"
        )]
        #function

        #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
        const _: () = {
            #[cfg(mires)]
            const _: () = {
                #[unsafe(link_section = #EXPORT_OUT_SECTION)]
                #[inline(never)]
                fn __mires_export_out(value: #ret_ty) -> #rt::JsValue {
                    let _ = ::core::mem::ManuallyDrop::new(value);
                    #rt::JsValue::undefined()
                }

                #(#docs)*
                #[unsafe(export_name = #js_name)]
                #[unsafe(link_section = #export_section)]
                fn __mires_export(#(#wrapper_params),*) -> #rt::TypedPromise<#ret_ty> {
                    #rt::TypedPromise::from_future(async move {
                        ::core::result::Result::Ok(__mires_export_out(#awaited))
                    })
                }
            };
        };
    })
}

/// Whether `attrs` includes a `#[derive(..)]` referencing `ToJs` or `FromJs`, in which case
/// field-level `#[js(..)]` attributes must stay on the emitted item for the derive expansion.
fn has_js_codec_derive(attrs: &[Attribute]) -> bool {
    for attr in attrs {
        if !attr.path().is_ident("derive") {
            continue;
        }
        let Ok(paths) = attr.parse_args_with(Punctuated::<Path, Token![,]>::parse_terminated)
        else {
            continue;
        };
        if paths.iter().any(|path| {
            path.segments
                .last()
                .is_some_and(|seg| seg.ident == "ToJs" || seg.ident == "FromJs")
        }) {
            return true;
        }
    }
    false
}

/// One parsed entry inside a container-level `#[js(..)]` attribute inspected by `#[js_export]`.
enum JsContainerAttrEntry {
    RenameAll(Span, String),
    Tag(Span, String),
    Crate,
    Other,
}

impl Parse for JsContainerAttrEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(Token![crate]) {
            let _ = input.parse::<Token![crate]>()?;
            if input.peek(Token![=]) {
                let _ = input.parse::<Token![=]>()?;
                let _ = input.parse::<Path>()?;
            }
            return Ok(Self::Crate);
        }
        let key: Ident = input.parse()?;
        if input.peek(Token![=]) {
            let _ = input.parse::<Token![=]>()?;
            let lit: LitStr = input.parse()?;
            return match key.to_string().as_str() {
                "rename_all" => Ok(Self::RenameAll(lit.span(), lit.value())),
                "tag" => Ok(Self::Tag(lit.span(), lit.value())),
                _ => Ok(Self::Other),
            };
        }
        match key.to_string().as_str() {
            "rename_all" => Err(syn::Error::new(
                key.span(),
                "`rename_all` in `#[js(..)]` requires a convention string, \
                 e.g. `#[js(rename_all = \"camelCase\")]`",
            )),
            "tag" => Err(syn::Error::new(
                key.span(),
                "`tag` in `#[js(..)]` requires a property name string, e.g. `#[js(tag = \"kind\")]`",
            )),
            _ => Ok(Self::Other),
        }
    }
}

/// Container-level options extracted from `#[js(..)]` on a `#[js_export]` struct or enum.
#[derive(Default)]
struct ContainerJsAttr {
    rename_all: Option<(Span, RenameRule)>,
    tag: Option<(Span, String)>,
}

/// Extracts `rename_all` and `tag` from container-level `#[js(..)]` attributes. Preserves all
/// `#[js(..)]` attributes when `keep_js_attrs` is set; strips recognized-only ones otherwise.
fn take_container_js_attr(
    attrs: &mut Vec<Attribute>,
    keep_js_attrs: bool,
) -> syn::Result<ContainerJsAttr> {
    let mut out = ContainerJsAttr::default();
    let mut kept = Vec::with_capacity(attrs.len());
    for attr in attrs.drain(..) {
        if !attr.path().is_ident("js") || !matches!(attr.meta, syn::Meta::List(_)) {
            kept.push(attr);
            continue;
        }
        let entries =
            attr.parse_args_with(Punctuated::<JsContainerAttrEntry, Token![,]>::parse_terminated)?;
        let mut has_recognized = false;
        let mut has_other = false;
        for entry in entries {
            match entry {
                JsContainerAttrEntry::RenameAll(span, value) => {
                    if out.rename_all.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_all` in `#[js(..)]`",
                        ));
                    }
                    out.rename_all = Some((span, parse_rename_rule(&value, span)?));
                    has_recognized = true;
                }
                JsContainerAttrEntry::Tag(span, value) => {
                    if out.tag.is_some() {
                        return Err(syn::Error::new(span, "duplicate `tag` in `#[js(..)]`"));
                    }
                    if value.is_empty() {
                        return Err(syn::Error::new(
                            span,
                            "`tag` in `#[js(tag = \"..\")]` must not be empty",
                        ));
                    }
                    if value == "__proto__" {
                        return Err(syn::Error::new(
                            span,
                            "`__proto__` is reserved and cannot be used as a `#[js(tag = \"..\")]` name",
                        ));
                    }
                    out.tag = Some((span, value));
                    has_recognized = true;
                }
                JsContainerAttrEntry::Crate => has_recognized = true,
                JsContainerAttrEntry::Other => has_other = true,
            }
        }
        if keep_js_attrs || has_other || !has_recognized {
            kept.push(attr);
        }
    }
    *attrs = kept;
    Ok(out)
}

/// One parsed entry inside a variant-level `#[js(..)]` attribute inspected by `#[js_export]`.
enum JsVariantAttrEntry {
    Rename(Span, String),
    RenameAll(Span, String),
    Other,
}

impl Parse for JsVariantAttrEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(Token![crate]) {
            let _ = input.parse::<Token![crate]>()?;
            if input.peek(Token![=]) {
                let _ = input.parse::<Token![=]>()?;
                let _ = input.parse::<Path>()?;
            }
            return Ok(Self::Other);
        }
        let key: Ident = input.parse()?;
        if input.peek(Token![=]) {
            let _ = input.parse::<Token![=]>()?;
            let lit: LitStr = input.parse()?;
            return match key.to_string().as_str() {
                "rename" => Ok(Self::Rename(lit.span(), lit.value())),
                "rename_all" => Ok(Self::RenameAll(lit.span(), lit.value())),
                _ => Ok(Self::Other),
            };
        }
        match key.to_string().as_str() {
            "rename" => Err(syn::Error::new(
                key.span(),
                "`rename` in `#[js(..)]` requires a variant name string, \
                 e.g. `#[js(rename = \"ping-pong\")]`",
            )),
            "rename_all" => Err(syn::Error::new(
                key.span(),
                "`rename_all` in `#[js(..)]` requires a convention string, \
                 e.g. `#[js(rename_all = \"camelCase\")]`",
            )),
            _ => Ok(Self::Other),
        }
    }
}

/// Extracts variant-level `rename` / `rename_all` from `#[js_export(..)]` and `#[js(..)]`.
fn take_variant_export_attr(
    attrs: &mut Vec<Attribute>,
    keep_js_attrs: bool,
) -> syn::Result<VariantExportAttr> {
    let mut out = VariantExportAttr::default();
    let mut seen_export_attr = false;
    let mut kept = Vec::with_capacity(attrs.len());
    for attr in attrs.drain(..) {
        let is_js_export = attr
            .path()
            .segments
            .last()
            .is_some_and(|seg| seg.ident == "js_export");
        if is_js_export {
            if seen_export_attr {
                return Err(syn::Error::new(
                    attr.span(),
                    "duplicate `#[js_export]` attribute on enum variant",
                ));
            }
            seen_export_attr = true;
            let parsed = attr.parse_args::<VariantExportAttr>()?;
            if parsed.is_empty() {
                return Err(syn::Error::new(
                    attr.span(),
                    "variant `#[js_export(..)]` requires `rename = \"..\"` or `rename_all = \"..\"`",
                ));
            }
            merge_variant_attr(&mut out, parsed)?;
            continue;
        }
        if attr.path().is_ident("js") && matches!(attr.meta, syn::Meta::List(_)) {
            let entries = attr
                .parse_args_with(Punctuated::<JsVariantAttrEntry, Token![,]>::parse_terminated)?;
            let mut here = VariantExportAttr::default();
            let mut has_other = false;
            for entry in entries {
                match entry {
                    JsVariantAttrEntry::Rename(span, value) => {
                        if here.rename.is_some() {
                            return Err(syn::Error::new(span, "duplicate `rename` in `#[js(..)]`"));
                        }
                        validate_js_variant_name(&value, span)?;
                        here.rename = Some((span, value));
                    }
                    JsVariantAttrEntry::RenameAll(span, value) => {
                        if here.rename_all.is_some() {
                            return Err(syn::Error::new(
                                span,
                                "duplicate `rename_all` in `#[js(..)]`",
                            ));
                        }
                        here.rename_all = Some((span, parse_rename_rule(&value, span)?));
                    }
                    JsVariantAttrEntry::Other => has_other = true,
                }
            }
            let strip = !keep_js_attrs && !has_other && !here.is_empty();
            merge_variant_attr(&mut out, here)?;
            if !strip {
                kept.push(attr);
            }
            continue;
        }
        kept.push(attr);
    }
    *attrs = kept;
    Ok(out)
}

fn merge_variant_attr(
    target: &mut VariantExportAttr,
    incoming: VariantExportAttr,
) -> syn::Result<()> {
    if let Some((span, value)) = incoming.rename {
        if target.rename.is_some() {
            return Err(syn::Error::new(
                span,
                "duplicate variant rename: specify either `#[js_export(rename = \"..\")]` or \
                 `#[js(rename = \"..\")]`, not both",
            ));
        }
        target.rename = Some((span, value));
    }
    if let Some((span, rule)) = incoming.rename_all {
        if target.rename_all.is_some() {
            return Err(syn::Error::new(
                span,
                "duplicate variant `rename_all`: specify either `#[js_export(rename_all = \"..\")]` \
                 or `#[js(rename_all = \"..\")]`, not both",
            ));
        }
        target.rename_all = Some((span, rule));
    }
    Ok(())
}

/// One parsed entry inside a field-level `#[js(..)]` attribute inspected by `#[js_export]`.
enum JsFieldAttrEntry {
    Rename(Span, String),
    Skip(Span),
    Default(Span),
    SkipSerializingIfNone(Span),
    Other,
}

impl Parse for JsFieldAttrEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(Token![crate]) {
            let _ = input.parse::<Token![crate]>()?;
            if input.peek(Token![=]) {
                let _ = input.parse::<Token![=]>()?;
                let _ = input.parse::<Path>()?;
            }
            return Ok(Self::Other);
        }
        let key: Ident = input.parse()?;
        let name = key.to_string();
        if input.peek(Token![=]) {
            if matches!(
                name.as_str(),
                "skip" | "default" | "skip_serializing_if_none"
            ) {
                return Err(syn::Error::new(
                    key.span(),
                    format!("`{name}` in `#[js(..)]` takes no value"),
                ));
            }
            let _ = input.parse::<Token![=]>()?;
            let lit: LitStr = input.parse()?;
            if name == "rename" {
                return Ok(Self::Rename(lit.span(), lit.value()));
            }
            return Ok(Self::Other);
        }
        match name.as_str() {
            "rename" => Err(syn::Error::new(
                key.span(),
                "`rename` in `#[js(..)]` requires a JavaScript property name string, \
                 e.g. `#[js(rename = \"onClick\")]`",
            )),
            "skip" => Ok(Self::Skip(key.span())),
            "default" => Ok(Self::Default(key.span())),
            "skip_serializing_if_none" => Ok(Self::SkipSerializingIfNone(key.span())),
            _ => Ok(Self::Other),
        }
    }
}

fn merge_field_attr(target: &mut FieldExportAttr, incoming: FieldExportAttr) -> syn::Result<()> {
    if let Some((span, value)) = incoming.rename {
        if target.rename.is_some() {
            return Err(syn::Error::new(
                span,
                "duplicate field rename: specify either `#[js_export(rename = \"..\")]` or \
                 `#[js(rename = \"..\")]`, not both",
            ));
        }
        target.rename = Some((span, value));
    }
    if let Some(span) = incoming.skip {
        if target.skip.is_some() {
            return Err(syn::Error::new(span, "duplicate `skip` on field"));
        }
        target.skip = Some(span);
    }
    if let Some(span) = incoming.default {
        if target.default.is_some() {
            return Err(syn::Error::new(span, "duplicate `default` on field"));
        }
        target.default = Some(span);
    }
    if let Some(span) = incoming.skip_if_none {
        if target.skip_if_none.is_some() {
            return Err(syn::Error::new(
                span,
                "duplicate `skip_serializing_if_none` on field",
            ));
        }
        target.skip_if_none = Some(span);
    }
    Ok(())
}

/// Extracts `rename`, `skip`, `default`, and `skip_serializing_if_none` from a field's
/// `#[js_export(..)]` and `#[js(..)]` attributes. Always strips `#[js_export(..)]`; preserves
/// `#[js(..)]` when `keep_js_attrs` is set (or when the attribute also carries unrecognized items).
fn take_field_export_attr(
    attrs: &mut Vec<Attribute>,
    keep_js_attrs: bool,
) -> syn::Result<FieldExportAttr> {
    let mut out = FieldExportAttr::default();
    let mut seen_export_attr = false;
    let mut kept = Vec::with_capacity(attrs.len());
    for attr in attrs.drain(..) {
        let is_js_export = attr
            .path()
            .segments
            .last()
            .is_some_and(|seg| seg.ident == "js_export");
        if is_js_export {
            if seen_export_attr {
                return Err(syn::Error::new(
                    attr.span(),
                    "duplicate `#[js_export]` attribute on field",
                ));
            }
            seen_export_attr = true;
            let parsed = attr.parse_args::<FieldExportAttr>()?;
            if parsed.is_empty() {
                return Err(syn::Error::new(
                    attr.span(),
                    "field `#[js_export(..)]` requires `rename = \"..\"`, `skip`, `default`, or \
                     `skip_serializing_if_none`",
                ));
            }
            merge_field_attr(&mut out, parsed)?;
            continue;
        }
        if attr.path().is_ident("js") && matches!(attr.meta, syn::Meta::List(_)) {
            let entries =
                attr.parse_args_with(Punctuated::<JsFieldAttrEntry, Token![,]>::parse_terminated)?;
            let mut here = FieldExportAttr::default();
            let mut has_other = false;
            for entry in entries {
                match entry {
                    JsFieldAttrEntry::Rename(span, value) => {
                        if here.rename.is_some() {
                            return Err(syn::Error::new(span, "duplicate `rename` in `#[js(..)]`"));
                        }
                        validate_js_field_ident(&value, span)?;
                        here.rename = Some((span, value));
                    }
                    JsFieldAttrEntry::Skip(span) => {
                        if here.skip.is_some() {
                            return Err(syn::Error::new(span, "duplicate `skip` in `#[js(..)]`"));
                        }
                        here.skip = Some(span);
                    }
                    JsFieldAttrEntry::Default(span) => {
                        if here.default.is_some() {
                            return Err(syn::Error::new(
                                span,
                                "duplicate `default` in `#[js(..)]`",
                            ));
                        }
                        here.default = Some(span);
                    }
                    JsFieldAttrEntry::SkipSerializingIfNone(span) => {
                        if here.skip_if_none.is_some() {
                            return Err(syn::Error::new(
                                span,
                                "duplicate `skip_serializing_if_none` in `#[js(..)]`",
                            ));
                        }
                        here.skip_if_none = Some(span);
                    }
                    JsFieldAttrEntry::Other => has_other = true,
                }
            }
            let strip = !keep_js_attrs && !has_other && !here.is_empty();
            merge_field_attr(&mut out, here)?;
            if !strip {
                kept.push(attr);
            }
            continue;
        }
        kept.push(attr);
    }
    *attrs = kept;
    Ok(out)
}

/// Shared context passed while collecting field overrides for a struct or enum variant.
struct FieldCollectCx<'a> {
    variant_prefix: Option<&'a str>,
    rename_all: Option<RenameRule>,
    enum_tag: Option<&'a str>,
    keep_js_attrs: bool,
    self_ty: &'a Type,
}

/// Processes field-level `#[js_export(..)]`, `#[js(..)]`, and `rename_all` across a struct or
/// variant field list, appending non-default [`ExportFieldWire`] entries and `Default`-checked
/// field types.
fn collect_export_fields(
    fields: &mut Fields,
    cx: &FieldCollectCx<'_>,
    out_fields: &mut Vec<ExportFieldWire>,
    default_check_tys: &mut Vec<Type>,
) -> syn::Result<bool> {
    let mut had_named = false;
    match fields {
        Fields::Named(named) => {
            had_named = !named.named.is_empty();
            let mut seen_js_names = BTreeSet::new();
            for field in &mut named.named {
                let fopts = take_field_export_attr(&mut field.attrs, cx.keep_js_attrs)?;
                let ident = field
                    .ident
                    .as_ref()
                    .expect("named struct/variant field has ident");
                let raw_name = ident.to_string();
                let rust_name = raw_name.strip_prefix("r#").unwrap_or(&raw_name);
                let flags = ExportFieldFlags {
                    skip: fopts.skip.is_some(),
                    default: fopts.default.is_some(),
                    skip_if_none: fopts.skip_if_none.is_some(),
                };
                if flags.default || flags.skip {
                    default_check_tys.push(substitute_self_type(&field.ty, cx.self_ty));
                }
                if flags.skip {
                    out_fields.push(ExportFieldWire {
                        variant: cx.variant_prefix.map(str::to_owned),
                        rust_field: rust_name.to_owned(),
                        js_name: None,
                        flags,
                    });
                    continue;
                }
                let (js_name, span) = match fopts.rename {
                    Some((span, custom)) => (custom, span),
                    None => match cx.rename_all {
                        Some(rule) => (rule.apply(rust_name), ident.span()),
                        None => (rust_name.to_owned(), ident.span()),
                    },
                };
                if cx.rename_all.is_some() || js_name != rust_name {
                    validate_js_field_ident(&js_name, span)?;
                }
                if let Some(tag_key) = cx.enum_tag {
                    if js_name == tag_key {
                        return Err(syn::Error::new(
                            span,
                            format!(
                                "field `{js_name}` collides with enum discriminant \
                                 `tag = \"{tag_key}\"`"
                            ),
                        ));
                    }
                }
                if !seen_js_names.insert(js_name.clone()) {
                    return Err(syn::Error::new(
                        span,
                        format!("duplicate JavaScript property name `{js_name}` after renaming"),
                    ));
                }
                let renamed = (js_name != rust_name).then_some(js_name);
                if renamed.is_some() || !flags.is_empty() {
                    out_fields.push(ExportFieldWire {
                        variant: cx.variant_prefix.map(str::to_owned),
                        rust_field: rust_name.to_owned(),
                        js_name: renamed,
                        flags,
                    });
                }
            }
        }
        Fields::Unnamed(unnamed) => {
            for (idx, field) in unnamed.unnamed.iter_mut().enumerate() {
                let fopts = take_field_export_attr(&mut field.attrs, cx.keep_js_attrs)?;
                if let Some((span, _)) = fopts.rename {
                    return Err(syn::Error::new(
                        span,
                        "`#[js_export(rename = \"..\")]` is only supported on named fields",
                    ));
                }
                if let Some(span) = fopts.skip_if_none {
                    return Err(syn::Error::new(
                        span,
                        "`skip_serializing_if_none` is only supported on named fields",
                    ));
                }
                let flags = ExportFieldFlags {
                    skip: fopts.skip.is_some(),
                    default: fopts.default.is_some(),
                    skip_if_none: false,
                };
                if !flags.is_empty() {
                    default_check_tys.push(substitute_self_type(&field.ty, cx.self_ty));
                    out_fields.push(ExportFieldWire {
                        variant: cx.variant_prefix.map(str::to_owned),
                        rust_field: idx.to_string(),
                        js_name: None,
                        flags,
                    });
                }
            }
        }
        Fields::Unit => {}
    }
    Ok(had_named)
}

/// Emits hidden inherent associated schema constants (`__MIRES_EXPORT_SCHEMA`, plus legacy
/// `__MIRES_EXPORT_TAG` / `__MIRES_EXPORT_FIELDS` when applicable) when `schema` is non-empty.
fn emit_export_schema_consts(
    ident: &Ident,
    generics: &Generics,
    schema: &ExportSchemaWire,
) -> TokenStream {
    if schema.is_empty() {
        return TokenStream::new();
    }
    let encoded_schema = encode_export_schema(schema);
    let schema_const = Ident::new(EXPORT_SCHEMA_CONST_NAME, Span::call_site());

    let legacy_tag = schema.tag.as_deref().map(|tag| {
        let tag_const = Ident::new(EXPORT_TAG_CONST_NAME, Span::call_site());
        quote! { pub const #tag_const: &'static str = #tag; }
    });

    let renamed_entries: Vec<(String, &str)> = schema
        .fields
        .iter()
        .filter_map(|field| {
            if field.flags.skip {
                return None;
            }
            let js_name = field.js_name.as_deref()?;
            let key = match field.variant.as_deref() {
                Some(variant) => format!("{variant}.{}", field.rust_field),
                None => field.rust_field.clone(),
            };
            Some((key, js_name))
        })
        .collect();
    let legacy_fields = if renamed_entries.is_empty() {
        None
    } else {
        let pairs: Vec<(&str, &str)> = renamed_entries
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        try_encode_export_fields(&pairs).map(|encoded| {
            let fields_const = Ident::new(EXPORT_FIELDS_CONST_NAME, Span::call_site());
            quote! { pub const #fields_const: &'static str = #encoded; }
        })
    };

    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    quote! {
        #[doc(hidden)]
        #[allow(dead_code, reason = "queried by rustc_codegen_mires for JS export schema")]
        impl #impl_generics #ident #ty_generics #where_clause {
            pub const #schema_const: &'static str = #encoded_schema;
            #legacy_fields
            #legacy_tag
        }
    }
}

/// Emits compile-time `Default` trait assertions for non-generic structs/enums that use
/// `#[js(default)]` / `#[js(skip)]` (or their `#[js_export(..)]` equivalents).
fn emit_default_asserts(generics: &Generics, default_check_tys: &[Type]) -> TokenStream {
    if !generics.params.is_empty() || default_check_tys.is_empty() {
        return TokenStream::new();
    }
    quote! {
        #[allow(
            dead_code,
            reason = "compile-time Default check for #[js(default)]/#[js(skip)] fields"
        )]
        const _: fn() = || {
            fn _mires_assert_default<T: ::core::default::Default>() {}
            #(_mires_assert_default::<#default_check_tys>();)*
        };
    }
}

/// Expands `#[js_export]` on a `struct` definition (pass-through marker + optional JS export schema).
fn expand_export_struct(
    args: &ExportAttr,
    mut item_struct: ItemStruct,
) -> syn::Result<TokenStream> {
    if let Some(default_span) = args.default {
        return Err(syn::Error::new(
            default_span,
            "`default` is only supported on functions and `impl` blocks",
        ));
    }
    if let Some(raw_span) = args.raw {
        return Err(syn::Error::new(
            raw_span,
            "`#[js_export(raw)]` cannot be used on `struct` definitions",
        ));
    }
    if let Some((chunk_span, _)) = &args.chunk {
        return Err(syn::Error::new(
            *chunk_span,
            "`chunk` is not supported on `#[js_export]` structs (place `chunk` on the `impl` or \
             exported function instead)",
        ));
    }
    if let Some((tag_span, _)) = &args.tag {
        return Err(syn::Error::new(
            *tag_span,
            "`tag` is only supported on `#[js_export]` enums",
        ));
    }
    if args.name.is_none() {
        validate_js_export_ident(&item_struct.ident.to_string(), item_struct.ident.span())?;
    }
    let keep_js_attrs = has_js_codec_derive(&item_struct.attrs);
    let js_container = take_container_js_attr(&mut item_struct.attrs, keep_js_attrs)?;
    if let Some((tag_span, _)) = js_container.tag {
        return Err(syn::Error::new(
            tag_span,
            "`tag` is only supported on enums",
        ));
    }
    let rename_all = match (args.rename_all, js_container.rename_all) {
        (Some((_, a)), Some((span, b))) if a != b => {
            return Err(syn::Error::new(
                span,
                "conflicting `rename_all` between `#[js_export]` and `#[js]`",
            ));
        }
        (Some(pair), _) | (None, Some(pair)) => Some(pair),
        (None, None) => None,
    };
    let ident = &item_struct.ident;
    let self_ty: Type = syn::parse_quote!(#ident);
    let cx = FieldCollectCx {
        variant_prefix: None,
        rename_all: rename_all.map(|(_, rule)| rule),
        enum_tag: None,
        keep_js_attrs,
        self_ty: &self_ty,
    };
    let mut fields = Vec::new();
    let mut default_check_tys = Vec::new();
    let had_named = collect_export_fields(
        &mut item_struct.fields,
        &cx,
        &mut fields,
        &mut default_check_tys,
    )?;
    if let (Some((rename_span, _)), false) = (rename_all, had_named) {
        return Err(syn::Error::new(
            rename_span,
            "`rename_all` on a `struct` requires named fields",
        ));
    }
    let schema = ExportSchemaWire {
        tag: None,
        variants: Vec::new(),
        fields,
    };
    let schema_consts =
        emit_export_schema_consts(&item_struct.ident, &item_struct.generics, &schema);
    let default_asserts = emit_default_asserts(&item_struct.generics, &default_check_tys);
    Ok(quote! {
        #item_struct
        #schema_consts
        #default_asserts
    })
}

/// Expands `#[js_export]` on an `enum` definition (optional JS export schema and custom `tag`).
fn expand_export_enum(args: &ExportAttr, mut item_enum: ItemEnum) -> syn::Result<TokenStream> {
    if let Some(default_span) = args.default {
        return Err(syn::Error::new(
            default_span,
            "`default` is only supported on functions and `impl` blocks",
        ));
    }
    if let Some(raw_span) = args.raw {
        return Err(syn::Error::new(
            raw_span,
            "`#[js_export(raw)]` cannot be used on `enum` definitions",
        ));
    }
    if let Some((chunk_span, _)) = &args.chunk {
        return Err(syn::Error::new(
            *chunk_span,
            "`chunk` is not supported on `#[js_export]` enums",
        ));
    }
    if args.name.is_none() {
        validate_js_export_ident(&item_enum.ident.to_string(), item_enum.ident.span())?;
    }
    let keep_js_attrs = has_js_codec_derive(&item_enum.attrs);
    let js_container = take_container_js_attr(&mut item_enum.attrs, keep_js_attrs)?;
    let tag = match (&args.tag, js_container.tag) {
        (Some((_, a)), Some((span, b))) if a != &b => {
            return Err(syn::Error::new(
                span,
                "conflicting `tag` between `#[js_export]` and `#[js]`",
            ));
        }
        (Some((_, a)), _) => Some(a.clone()),
        (None, Some((_, b))) => Some(b),
        (None, None) => None,
    };
    let container_field_rename = args.rename_all.map(|(_, rule)| rule);
    let container_variant_rename = js_container.rename_all.map(|(_, rule)| rule);
    let ident = &item_enum.ident;
    let self_ty: Type = syn::parse_quote!(#ident);

    let mut variants = Vec::new();
    let mut fields = Vec::new();
    let mut default_check_tys = Vec::new();
    let mut seen_variant_names = BTreeSet::new();
    let mut had_named = false;

    for variant in &mut item_enum.variants {
        let vopts = take_variant_export_attr(&mut variant.attrs, keep_js_attrs)?;
        let variant_name = variant.ident.to_string();
        let variant_clean = variant_name.strip_prefix("r#").unwrap_or(&variant_name);
        let (js_variant, variant_span) = match vopts.rename {
            Some((span, custom)) => (custom, span),
            None => match container_variant_rename {
                Some(rule) => (rule.apply(variant_clean), variant.ident.span()),
                None => (variant_clean.to_owned(), variant.ident.span()),
            },
        };
        if !seen_variant_names.insert(js_variant.clone()) {
            return Err(syn::Error::new(
                variant_span,
                format!("duplicate JavaScript enum variant name `{js_variant}` after renaming"),
            ));
        }
        if js_variant != variant_clean {
            variants.push(ExportVariantWire {
                rust_variant: variant_clean.to_owned(),
                js_name: js_variant,
            });
        }
        let cx = FieldCollectCx {
            variant_prefix: Some(variant_clean),
            rename_all: vopts
                .rename_all
                .map(|(_, rule)| rule)
                .or(container_field_rename),
            enum_tag: tag.as_deref(),
            keep_js_attrs,
            self_ty: &self_ty,
        };
        let variant_had_named = collect_export_fields(
            &mut variant.fields,
            &cx,
            &mut fields,
            &mut default_check_tys,
        )?;
        if let (Some((span, _)), false) = (vopts.rename_all, variant_had_named) {
            return Err(syn::Error::new(
                span,
                "`rename_all` on an enum variant requires named fields",
            ));
        }
        had_named |= variant_had_named;
    }
    if let (Some((rename_span, _)), false) = (&args.rename_all, had_named) {
        return Err(syn::Error::new(
            *rename_span,
            "`rename_all` on an `enum` requires at least one struct variant with named fields",
        ));
    }
    let schema = ExportSchemaWire {
        tag,
        variants,
        fields,
    };
    let schema_consts = emit_export_schema_consts(&item_enum.ident, &item_enum.generics, &schema);
    let default_asserts = emit_default_asserts(&item_enum.generics, &default_check_tys);
    Ok(quote! {
        #item_enum
        #schema_consts
        #default_asserts
    })
}

/// How an exported `impl` method returns a newly boxed class handle, if at all.
enum CtorReturn {
    Direct,
    Fallible(Box<Type>),
}

/// Classification of an exported `pub fn` inside a `#[js_export] impl` block.
enum ClassMethodKind {
    Ctor(CtorReturn),
    Ref,
    Mut,
    Getter,
    Setter,
    Owned,
    AsyncOwned,
    StaticCtor(CtorReturn),
    Static,
    AsyncStatic,
}

/// Deduplication key for synthesized JS class members so borrowed/consuming instance methods,
/// getters/setters, or static constructors/methods cannot silently collide on the same JS class
/// property.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ClassMemberKey {
    Ctor,
    Instance(String),
    Getter(String),
    Setter(String),
    Static(String),
}

/// Inserts `key` into `seen`, allowing `Getter(name)` and `Setter(name)` to coexist while
/// rejecting duplicates or collisions with an `Instance(name)` method.
fn insert_class_member(seen: &mut BTreeSet<ClassMemberKey>, key: ClassMemberKey) -> bool {
    let conflict = match &key {
        ClassMemberKey::Instance(name) => {
            seen.contains(&ClassMemberKey::Getter(name.clone()))
                || seen.contains(&ClassMemberKey::Setter(name.clone()))
        }
        ClassMemberKey::Getter(name) | ClassMemberKey::Setter(name) => {
            seen.contains(&ClassMemberKey::Instance(name.clone()))
        }
        ClassMemberKey::Ctor | ClassMemberKey::Static(_) => false,
    };
    if conflict {
        return false;
    }
    seen.insert(key)
}

/// Shared class-level context threaded through method wrapper generation.
struct ClassContext<'a> {
    class_name: &'a str,
    wire_class_name: &'a str,
    self_ident: &'a Ident,
    self_ty: &'a Type,
    rt: &'a TokenStream,
    rename_all: Option<RenameRule>,
    export_section: &'a str,
}

/// Expands `#[js_export]` on an inherent `impl` block into a JS class wrapper table on `cfg(mires)`.
fn expand_export_impl(args: &ExportAttr, mut item_impl: ItemImpl) -> syn::Result<TokenStream> {
    if let Some(raw_span) = args.raw {
        return Err(syn::Error::new(
            raw_span,
            "`#[js_export(raw)]` cannot be used on `impl` blocks",
        ));
    }
    if let Some((tag_span, _)) = &args.tag {
        return Err(syn::Error::new(
            *tag_span,
            "`tag` is only supported on `#[js_export]` enums",
        ));
    }
    if item_impl.trait_.is_some() {
        return Err(syn::Error::new(
            item_impl.span(),
            "`#[js_export]` only supports inherent `impl` blocks, not trait implementations",
        ));
    }
    if !item_impl.generics.params.is_empty() || item_impl.generics.where_clause.is_some() {
        return Err(syn::Error::new(
            item_impl.generics.span(),
            "`#[js_export]` does not support generic `impl` blocks",
        ));
    }

    let self_ty = item_impl.self_ty.as_ref().clone();
    let self_ident = extract_impl_self_ident(&self_ty)?;
    let class_name = match &args.name {
        Some(name) => name.clone(),
        None => {
            let name = self_ident.to_string();
            validate_js_export_ident(&name, self_ident.span())?;
            name
        }
    };
    let wire_class_name = if args.default.is_some() {
        encode_default_export(&class_name)
    } else {
        class_name.clone()
    };

    let rt = rt_support_path(args.crate_path.as_ref());
    let export_section = args
        .export_link_section()
        .unwrap_or_else(|| EXPORT_MARSHAL_SECTION.to_owned());
    let ctx = ClassContext {
        class_name: &class_name,
        wire_class_name: &wire_class_name,
        self_ident: &self_ident,
        self_ty: &self_ty,
        rt: &rt,
        rename_all: args.rename_all.map(|(_, rule)| rule),
        export_section: &export_section,
    };
    let mut seen_members = BTreeSet::new();
    let drop_export_name = encode_class_export(&wire_class_name, ClassExportOp::Drop);

    let mut method_wrappers = Vec::new();
    for (idx, item) in item_impl.items.iter_mut().enumerate() {
        let ImplItem::Fn(method) = item else {
            continue;
        };
        let method_attr = take_method_export_attr(&mut method.attrs)?;
        if !matches!(method.vis, Visibility::Public(_)) {
            if let Some((span, _)) = method_attr {
                return Err(syn::Error::new(
                    span,
                    "cannot apply `#[js_export]` to a non-`pub` method; mark the method `pub` or \
                     remove `#[js_export]`",
                ));
            }
            continue;
        }
        if method_attr
            .as_ref()
            .is_some_and(|(_, attr)| attr.skip.is_some())
        {
            continue;
        }
        method.attrs.push(syn::parse_quote! {
            #[allow(
                clippy::needless_pass_by_value,
                reason = "JavaScript boundary exports take owned arguments by value"
            )]
        });
        let wrapper = build_class_method_wrapper(
            idx,
            method,
            method_attr.map(|(_, attr)| attr),
            &ctx,
            &mut seen_members,
        )?;
        method_wrappers.push(wrapper);
    }

    Ok(quote! {
        #item_impl

        #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
        const _: () = {
            #[cfg(mires)]
            const _: () = {
                #[unsafe(export_name = #drop_export_name)]
                #[unsafe(link_section = #export_section)]
                fn __mires_cls_drop(__mires_ptr: #rt::HostBox<#self_ty>) {
                    __mires_ptr.drop_now();
                }

                #(#method_wrappers)*
            };
        };
    })
}

/// Extracts the concrete struct identifier from `impl MyType`.
fn extract_impl_self_ident(self_ty: &Type) -> syn::Result<Ident> {
    let Type::Path(type_path) = unwrap_type_group(self_ty) else {
        return Err(syn::Error::new(
            self_ty.span(),
            "`#[js_export]` requires an inherent `impl` on a concrete named struct type",
        ));
    };
    if type_path.qself.is_some() {
        return Err(syn::Error::new(
            self_ty.span(),
            "`#[js_export]` requires an inherent `impl` on a concrete named struct type",
        ));
    }
    let Some(last) = type_path.path.segments.last() else {
        return Err(syn::Error::new(
            self_ty.span(),
            "`#[js_export]` requires an inherent `impl` on a concrete named struct type",
        ));
    };
    if !matches!(last.arguments, PathArguments::None) {
        return Err(syn::Error::new(
            last.arguments.span(),
            "`#[js_export]` does not support generic struct types on `impl` blocks",
        ));
    }
    Ok(last.ident.clone())
}

/// Removes and parses an optional method-level `#[js_export(..)]` attribute from `attrs`.
fn take_method_export_attr(
    attrs: &mut Vec<Attribute>,
) -> syn::Result<Option<(Span, MethodExportAttr)>> {
    let mut found: Option<(Span, MethodExportAttr)> = None;
    let mut kept = Vec::with_capacity(attrs.len());
    for attr in attrs.drain(..) {
        let is_js_export = attr
            .path()
            .segments
            .last()
            .is_some_and(|seg| seg.ident == "js_export");
        if !is_js_export {
            kept.push(attr);
            continue;
        }
        if found.is_some() {
            return Err(syn::Error::new(
                attr.span(),
                "duplicate `#[js_export]` attribute on method",
            ));
        }
        let parsed = match &attr.meta {
            syn::Meta::Path(_) => MethodExportAttr {
                name: None,
                skip: None,
                accessor: None,
            },
            _ => attr.parse_args::<MethodExportAttr>()?,
        };
        found = Some((attr.span(), parsed));
    }
    *attrs = kept;
    Ok(found)
}

/// Whether `output` is the Rust unit return type (`()` or omitted).
fn is_unit_return(output: &ReturnType) -> bool {
    match output {
        ReturnType::Default => true,
        ReturnType::Type(_, ty) => {
            matches!(unwrap_type_group(ty), Type::Tuple(tuple) if tuple.elems.is_empty())
        }
    }
}

/// Resolves the exported JavaScript method or accessor property name inside `#[js_export] impl`.
fn resolve_class_method_name(
    method_ident: &Ident,
    js_name_override: Option<String>,
    accessor: Option<MethodAccessor>,
    rename_all: Option<RenameRule>,
) -> syn::Result<String> {
    if let Some(name) = js_name_override {
        return Ok(name);
    }
    let raw_ident = method_ident.to_string();
    let raw_name = raw_ident.strip_prefix("r#").unwrap_or(&raw_ident);
    let base_name = match accessor {
        Some(MethodAccessor::Setter) => raw_name
            .strip_prefix("set_")
            .filter(|rest| !rest.is_empty())
            .unwrap_or(raw_name),
        _ => raw_name,
    };
    let name = match rename_all {
        Some(rule) if accessor.is_some() || base_name != "new" => rule.apply(base_name),
        _ => base_name.to_owned(),
    };
    validate_js_method_ident(&name, method_ident.span())?;
    Ok(name)
}

/// Validates and classifies a `#[js_export(getter)]` or `#[js_export(setter)]` method signature.
fn classify_accessor_method(
    method: &ImplItemFn,
    accessor: MethodAccessor,
) -> syn::Result<(ClassMethodKind, usize)> {
    match accessor {
        MethodAccessor::Getter => {
            if let Some(async_kw) = method.sig.asyncness {
                return Err(syn::Error::new(
                    async_kw.span(),
                    "`#[js_export(getter)]` cannot be `async`",
                ));
            }
            match method.sig.inputs.first() {
                Some(FnArg::Receiver(recv))
                    if recv.colon_token.is_none()
                        && recv.reference.is_some()
                        && recv.mutability.is_none() => {}
                _ => {
                    return Err(syn::Error::new(
                        method.sig.inputs.span(),
                        "`#[js_export(getter)]` method must take `&self`",
                    ));
                }
            }
            if method.sig.inputs.len() != 1 {
                return Err(syn::Error::new(
                    method.sig.inputs.span(),
                    "`#[js_export(getter)]` method cannot take parameters other than `&self`",
                ));
            }
            if is_unit_return(&method.sig.output) {
                return Err(syn::Error::new(
                    method.sig.output.span(),
                    "`#[js_export(getter)]` method must return a non-unit value",
                ));
            }
            Ok((ClassMethodKind::Getter, 1usize))
        }
        MethodAccessor::Setter => {
            if let Some(async_kw) = method.sig.asyncness {
                return Err(syn::Error::new(
                    async_kw.span(),
                    "`#[js_export(setter)]` cannot be `async`",
                ));
            }
            match method.sig.inputs.first() {
                Some(FnArg::Receiver(recv))
                    if recv.colon_token.is_none()
                        && recv.reference.is_some()
                        && recv.mutability.is_some() => {}
                _ => {
                    return Err(syn::Error::new(
                        method.sig.inputs.span(),
                        "`#[js_export(setter)]` method must take `&mut self`",
                    ));
                }
            }
            if method.sig.inputs.len() != 2 {
                return Err(syn::Error::new(
                    method.sig.inputs.span(),
                    "`#[js_export(setter)]` method must take `&mut self` and exactly one value \
                     parameter",
                ));
            }
            if !is_unit_return(&method.sig.output) {
                return Err(syn::Error::new(
                    method.sig.output.span(),
                    "`#[js_export(setter)]` method must return `()`",
                ));
            }
            Ok((ClassMethodKind::Setter, 1usize))
        }
    }
}

/// Classifies a class method by its accessor flag, receiver, `async` modifier, and return type.
fn classify_class_method(
    method: &ImplItemFn,
    js_method: &str,
    accessor: Option<MethodAccessor>,
    ctx: &ClassContext<'_>,
) -> syn::Result<(ClassMethodKind, usize)> {
    if let Some(kind) = accessor {
        return classify_accessor_method(method, kind);
    }
    match method.sig.inputs.first() {
        Some(FnArg::Receiver(recv)) => {
            if recv.colon_token.is_some() {
                return Err(syn::Error::new(
                    recv.span(),
                    "`#[js_export]` class methods only support `&self`, `&mut self`, or `self` \
                     receivers",
                ));
            }
            let kind = match (&recv.reference, &recv.mutability, method.sig.asyncness) {
                (Some(_), _, Some(async_kw)) => {
                    return Err(syn::Error::new(
                        async_kw.span(),
                        "`async` methods taking `&self` or `&mut self` inside `#[js_export] impl` \
                         are not supported because a borrowed receiver cannot safely cross an \
                         `.await` while JavaScript may call `.free()`; take `self` by value or \
                         use a static `async fn` instead",
                    ));
                }
                (Some(_), None, None) => ClassMethodKind::Ref,
                (Some(_), Some(_), None) => ClassMethodKind::Mut,
                (None, _, None) => ClassMethodKind::Owned,
                (None, _, Some(_)) => ClassMethodKind::AsyncOwned,
            };
            Ok((kind, 1usize))
        }
        _ => {
            if let Some(async_kw) = method.sig.asyncness {
                if js_method == "new" {
                    return Err(syn::Error::new(
                        async_kw.span(),
                        "`async` constructor `new` inside `#[js_export] impl` is not supported; \
                         use a static `async fn` factory method instead",
                    ));
                }
                return Ok((ClassMethodKind::AsyncStatic, 0usize));
            }
            let ctor_ret =
                classify_ctor_return(&method.sig.output, ctx.self_ident, ctx.self_ty, ctx.rt);
            let kind = match (ctor_ret, js_method) {
                (Some(ctor), "new") => ClassMethodKind::Ctor(ctor),
                (Some(ctor), _) => ClassMethodKind::StaticCtor(ctor),
                (None, _) => ClassMethodKind::Static,
            };
            Ok((kind, 0usize))
        }
    }
}

/// Builds one `cfg(mires)` exported wrapper function for a `pub fn` in a `#[js_export] impl` block.
fn build_class_method_wrapper(
    idx: usize,
    method: &ImplItemFn,
    method_attr: Option<MethodExportAttr>,
    ctx: &ClassContext<'_>,
    seen_members: &mut BTreeSet<ClassMemberKey>,
) -> syn::Result<TokenStream> {
    validate_export_fn_signature(&method.sig, true)?;
    reject_non_lifetime_generics(&method.sig.generics, "methods inside `#[js_export] impl`")?;

    let method_ident = &method.sig.ident;
    let (js_name_override, accessor) = match method_attr {
        Some(attr) => (attr.name, attr.accessor),
        None => (None, None),
    };
    let js_method =
        resolve_class_method_name(method_ident, js_name_override, accessor, ctx.rename_all)?;

    let (kind, params_iter_skip) = classify_class_method(method, &js_method, accessor, ctx)?;
    let (export_op, member_key) = match &kind {
        ClassMethodKind::Ctor(_) => (ClassExportOp::Ctor, ClassMemberKey::Ctor),
        ClassMethodKind::Ref | ClassMethodKind::Mut => (
            ClassExportOp::Method(&js_method),
            ClassMemberKey::Instance(js_method.clone()),
        ),
        ClassMethodKind::Getter => (
            ClassExportOp::Getter(&js_method),
            ClassMemberKey::Getter(js_method.clone()),
        ),
        ClassMethodKind::Setter => (
            ClassExportOp::Setter(&js_method),
            ClassMemberKey::Setter(js_method.clone()),
        ),
        ClassMethodKind::Owned | ClassMethodKind::AsyncOwned => (
            ClassExportOp::ConsumingMethod(&js_method),
            ClassMemberKey::Instance(js_method.clone()),
        ),
        ClassMethodKind::StaticCtor(_) => (
            ClassExportOp::StaticCtor(&js_method),
            ClassMemberKey::Static(js_method.clone()),
        ),
        ClassMethodKind::Static | ClassMethodKind::AsyncStatic => (
            ClassExportOp::StaticMethod(&js_method),
            ClassMemberKey::Static(js_method.clone()),
        ),
    };
    let export_name = encode_class_export(ctx.wire_class_name, export_op);
    if !insert_class_member(seen_members, member_key) {
        return Err(syn::Error::new(
            method_ident.span(),
            format!(
                "duplicate exported JS method `{js_method}` on class `{}`",
                ctx.class_name
            ),
        ));
    }

    let param_mode = if matches!(
        kind,
        ClassMethodKind::AsyncOwned | ClassMethodKind::AsyncStatic
    ) {
        ParamMode::Async
    } else {
        ParamMode::Sync
    };
    let prepared = prepare_wrapper_params(
        method.sig.inputs.iter().skip(params_iter_skip),
        ctx.rt,
        param_mode,
        Some(ctx.self_ty),
    )?;
    let wrapper_ident = format_ident!("__mires_cls_m_{idx}");
    let self_ty = ctx.self_ty;
    let rt = ctx.rt;
    let export_section = ctx.export_section;
    let generics = &method.sig.generics;
    let where_clause = &method.sig.generics.where_clause;
    let wrapper_params = &prepared.wrapper_params;
    let call_args = &prepared.call_args;
    let prepared_ret =
        prepare_wrapper_return(&method.sig.output, ctx.rt, param_mode, Some(ctx.self_ty));
    let sub_output = &prepared_ret.wrapper_output;
    let docs = doc_attrs(&method.attrs);

    let tokens = match kind {
        ClassMethodKind::Ctor(CtorReturn::Direct)
        | ClassMethodKind::StaticCtor(CtorReturn::Direct) => quote! {
            #(#docs)*
            #[unsafe(export_name = #export_name)]
            #[unsafe(link_section = #export_section)]
            fn #wrapper_ident #generics (#(#wrapper_params),*) -> #rt::HostBox<#self_ty> #where_clause {
                #rt::HostBox::new(<#self_ty>::#method_ident(#(#call_args),*))
            }
        },
        ClassMethodKind::Ctor(CtorReturn::Fallible(ret_ty))
        | ClassMethodKind::StaticCtor(CtorReturn::Fallible(ret_ty)) => quote! {
            #(#docs)*
            #[unsafe(export_name = #export_name)]
            #[unsafe(link_section = #export_section)]
            fn #wrapper_ident #generics (#(#wrapper_params),*) -> #ret_ty #where_clause {
                ::core::result::Result::map(
                    <#self_ty>::#method_ident(#(#call_args),*),
                    #rt::HostBox::new
                )
            }
        },
        ClassMethodKind::Ref | ClassMethodKind::Getter => {
            let call = (prepared_ret.wrap_expr)(
                quote! { <#self_ty>::#method_ident(__mires_self #(, #call_args)*) },
                rt,
            );
            quote! {
                #(#docs)*
                #[unsafe(export_name = #export_name)]
                #[unsafe(link_section = #export_section)]
                fn #wrapper_ident #generics (
                    __mires_ptr: #rt::HostBox<#self_ty> #(, #wrapper_params)*
                ) #sub_output #where_clause {
                    __mires_ptr.with_ref(|__mires_self| {
                        #call
                    })
                }
            }
        }
        ClassMethodKind::Mut | ClassMethodKind::Setter => {
            let call = (prepared_ret.wrap_expr)(
                quote! { <#self_ty>::#method_ident(__mires_self #(, #call_args)*) },
                rt,
            );
            quote! {
                #(#docs)*
                #[unsafe(export_name = #export_name)]
                #[unsafe(link_section = #export_section)]
                fn #wrapper_ident #generics (
                    __mires_ptr: #rt::HostBox<#self_ty> #(, #wrapper_params)*
                ) #sub_output #where_clause {
                    __mires_ptr.with_mut(|__mires_self| {
                        #call
                    })
                }
            }
        }
        ClassMethodKind::Owned => {
            let call = (prepared_ret.wrap_expr)(
                quote! { <#self_ty>::#method_ident(__mires_self #(, #call_args)*) },
                rt,
            );
            quote! {
                #(#docs)*
                #[unsafe(export_name = #export_name)]
                #[unsafe(link_section = #export_section)]
                fn #wrapper_ident #generics (
                    __mires_ptr: #rt::HostBox<#self_ty> #(, #wrapper_params)*
                ) #sub_output #where_clause {
                    let __mires_self = __mires_ptr.into_inner();
                    #call
                }
            }
        }
        ClassMethodKind::Static => {
            let call =
                (prepared_ret.wrap_expr)(quote! { <#self_ty>::#method_ident(#(#call_args),*) }, rt);
            quote! {
                #(#docs)*
                #[unsafe(export_name = #export_name)]
                #[unsafe(link_section = #export_section)]
                fn #wrapper_ident #generics (#(#wrapper_params),*) #sub_output #where_clause {
                    #call
                }
            }
        }
        ClassMethodKind::AsyncOwned | ClassMethodKind::AsyncStatic => {
            let out_ident = format_ident!("__mires_cls_m_{idx}_out");
            let ret_ty = &prepared_ret.wrapper_ret_ty;
            if matches!(kind, ClassMethodKind::AsyncOwned) {
                let awaited = (prepared_ret.wrap_expr)(
                    quote! { <#self_ty>::#method_ident(__mires_owned #(, #call_args)*).await },
                    rt,
                );
                quote! {
                    #[unsafe(link_section = #EXPORT_OUT_SECTION)]
                    #[inline(never)]
                    fn #out_ident(value: #ret_ty) -> #rt::JsValue {
                        let _ = ::core::mem::ManuallyDrop::new(value);
                        #rt::JsValue::undefined()
                    }

                    #(#docs)*
                    #[unsafe(export_name = #export_name)]
                    #[unsafe(link_section = #export_section)]
                    fn #wrapper_ident(
                        __mires_ptr: #rt::HostBox<#self_ty> #(, #wrapper_params)*
                    ) -> #rt::TypedPromise<#ret_ty> {
                        let __mires_owned = __mires_ptr.into_inner();
                        #rt::TypedPromise::from_future(async move {
                            ::core::result::Result::Ok(#out_ident(#awaited))
                        })
                    }
                }
            } else {
                let awaited = (prepared_ret.wrap_expr)(
                    quote! { <#self_ty>::#method_ident(#(#call_args),*).await },
                    rt,
                );
                quote! {
                    #[unsafe(link_section = #EXPORT_OUT_SECTION)]
                    #[inline(never)]
                    fn #out_ident(value: #ret_ty) -> #rt::JsValue {
                        let _ = ::core::mem::ManuallyDrop::new(value);
                        #rt::JsValue::undefined()
                    }

                    #(#docs)*
                    #[unsafe(export_name = #export_name)]
                    #[unsafe(link_section = #export_section)]
                    fn #wrapper_ident(#(#wrapper_params),*) -> #rt::TypedPromise<#ret_ty> {
                        #rt::TypedPromise::from_future(async move {
                            ::core::result::Result::Ok(#out_ident(#awaited))
                        })
                    }
                }
            }
        }
    };
    Ok(tokens)
}

/// Whether `ty` names `Self` or the concrete `impl` target struct `self_ident`.
fn is_self_type(ty: &Type, self_ident: &Ident) -> bool {
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return false;
    };
    if type_path.qself.is_some() {
        return false;
    }
    let Some(last) = type_path.path.segments.last() else {
        return false;
    };
    if !matches!(last.arguments, PathArguments::None) {
        return false;
    }
    (type_path.path.segments.len() == 1 && last.ident == "Self") || last.ident == *self_ident
}

/// Recognizes `Self` / `#self_ty` or `Result<Self / #self_ty, E>` return types for constructors.
fn classify_ctor_return(
    output: &ReturnType,
    self_ident: &Ident,
    self_ty: &Type,
    rt: &TokenStream,
) -> Option<CtorReturn> {
    let ReturnType::Type(_, ty) = output else {
        return None;
    };
    if is_self_type(ty, self_ident) {
        return Some(CtorReturn::Direct);
    }
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let last = type_path.path.segments.last()?;
    if last.ident != "Result" {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    let mut type_args = args.args.iter().filter_map(|arg| match arg {
        GenericArgument::Type(inner) => Some(inner),
        _ => None,
    });
    let (Some(ok_ty), Some(_err_ty), None) = (type_args.next(), type_args.next(), type_args.next())
    else {
        return None;
    };
    if !is_self_type(ok_ty, self_ident) {
        return None;
    }
    let Type::Path(mut boxed_result) = substitute_self_type(ty, self_ty) else {
        return None;
    };
    let last_mut = boxed_result.path.segments.last_mut()?;
    let PathArguments::AngleBracketed(args_mut) = &mut last_mut.arguments else {
        return None;
    };
    for arg in &mut args_mut.args {
        if let GenericArgument::Type(ok_slot) = arg {
            *ok_slot = syn::parse_quote!(#rt::HostBox<#self_ty>);
            break;
        }
    }
    Some(CtorReturn::Fallible(Box::new(Type::Path(boxed_result))))
}

/// Replaces occurrences of `Self` in a return type with `self_ty`.
fn substitute_self_return(output: &ReturnType, self_ty: &Type) -> ReturnType {
    match output {
        ReturnType::Default => ReturnType::Default,
        ReturnType::Type(arrow, ty) => {
            ReturnType::Type(*arrow, Box::new(substitute_self_type(ty, self_ty)))
        }
    }
}

/// Recursively substitutes standalone `Self` type paths with `self_ty` for out-of-`impl` wrappers.
fn substitute_self_type(ty: &Type, self_ty: &Type) -> Type {
    match ty {
        Type::Path(type_path) => {
            if type_path.qself.is_none() && type_path.path.is_ident("Self") {
                return self_ty.clone();
            }
            let mut cloned = type_path.clone();
            if let Some(qself) = &mut cloned.qself {
                *qself.ty = substitute_self_type(&qself.ty, self_ty);
            }
            for segment in &mut cloned.path.segments {
                match &mut segment.arguments {
                    PathArguments::None => {}
                    PathArguments::AngleBracketed(ab) => {
                        for arg in &mut ab.args {
                            match arg {
                                GenericArgument::Type(inner) => {
                                    *inner = substitute_self_type(inner, self_ty);
                                }
                                GenericArgument::AssocType(assoc) => {
                                    assoc.ty = substitute_self_type(&assoc.ty, self_ty);
                                }
                                _ => {}
                            }
                        }
                    }
                    PathArguments::Parenthesized(paren) => {
                        for input in &mut paren.inputs {
                            *input = substitute_self_type(input, self_ty);
                        }
                        paren.output = substitute_self_return(&paren.output, self_ty);
                    }
                }
            }
            Type::Path(cloned)
        }
        Type::Reference(reference) => {
            let mut cloned = reference.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Reference(cloned)
        }
        Type::Ptr(ptr) => {
            let mut cloned = ptr.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Ptr(cloned)
        }
        Type::Slice(slice) => {
            let mut cloned = slice.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Slice(cloned)
        }
        Type::Array(array) => {
            let mut cloned = array.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Array(cloned)
        }
        Type::Tuple(tuple) => {
            let mut cloned = tuple.clone();
            for elem in &mut cloned.elems {
                *elem = substitute_self_type(elem, self_ty);
            }
            Type::Tuple(cloned)
        }
        Type::Paren(paren) => {
            let mut cloned = paren.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Paren(cloned)
        }
        Type::Group(group) => {
            let mut cloned = group.clone();
            *cloned.elem = substitute_self_type(&cloned.elem, self_ty);
            Type::Group(cloned)
        }
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand_str(attr: &str, item: &str) -> Result<String, String> {
        let attr_ts: TokenStream = attr.parse().expect("attr tokens parse");
        let item_ts: TokenStream = item.parse().expect("item tokens parse");
        expand_export(attr_ts, item_ts)
            .map(|tokens| tokens.to_string())
            .map_err(|err| err.to_string())
    }

    #[test]
    fn async_fn_emits_typed_promise_and_out_section() {
        let expanded = expand_str(
            "",
            "pub async fn fetch_count(url: &str, retries: u32) -> u32 { let _ = (url, retries); 1 }",
        )
        .unwrap();
        assert!(expanded.contains("pub async fn fetch_count"), "{expanded}");
        assert!(
            expanded.contains(r#"unsafe (link_section = "rcgjs.export.out.v1")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains(r#"unsafe (export_name = "fetch_count")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains(r#"unsafe (link_section = "rcgjs.export.v1")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains("url : :: mires :: __export :: String"),
            "{expanded}"
        );
        assert!(expanded.contains("url . as_str ()"), "{expanded}");
        assert!(
            expanded.contains("-> :: mires :: __export :: TypedPromise < u32 >"),
            "{expanded}"
        );
        assert!(
            expanded.contains(":: mires :: __export :: TypedPromise :: from_future"),
            "{expanded}"
        );
        assert!(
            expanded.contains(":: core :: mem :: ManuallyDrop :: new (value)"),
            "{expanded}"
        );
    }

    #[test]
    fn async_fn_handles_unit_result_static_str_name_and_crate_override() {
        let unit_expanded = expand_str(r#"name = "pingNow""#, "pub async fn ping() {}").unwrap();
        assert!(
            unit_expanded.contains(r#"unsafe (export_name = "pingNow")"#),
            "{unit_expanded}"
        );
        assert!(
            unit_expanded.contains("TypedPromise < () >"),
            "{unit_expanded}"
        );

        let res_expanded = expand_str(
            r#"name = "loadUser", crate = mires_js"#,
            "pub async fn load(tag: &'static str, scores: HashMap<String, i32>) -> Result<String, JsError> { todo!() }",
        )
        .unwrap();
        assert!(
            res_expanded.contains("tag : & 'static str"),
            "{res_expanded}"
        );
        assert!(
            res_expanded.contains("scores : mires_js :: __export :: JsMapEntries < String , i32 >"),
            "{res_expanded}"
        );
        assert!(
            res_expanded.contains(
                "-> mires_js :: __export :: TypedPromise < Result < String , JsError > >"
            ),
            "{res_expanded}"
        );
    }

    #[test]
    fn async_fn_rejects_raw_and_type_generics() {
        let raw_err = expand_str("raw", "pub async fn fetch() -> u32 { 0 }").unwrap_err();
        assert!(
            raw_err.contains("cannot be used on `async fn`"),
            "{raw_err}"
        );

        let gen_err = expand_str("", "pub async fn fetch<T>(x: T) -> T { x }").unwrap_err();
        assert!(gen_err.contains("generic"), "{gen_err}");
    }

    #[test]
    fn sync_fn_with_hashmap_and_btreemap_emits_entry_carriers() {
        let expanded = expand_str(
            r#"name = "mergeMaps""#,
            "pub fn merge(a: std::collections::HashMap<String, i32>, b: alloc::collections::BTreeMap<String, u64>, scale: i32) -> i32 { 0 }",
        )
        .unwrap();
        assert!(expanded.contains("pub fn merge"), "{expanded}");
        assert!(
            expanded.contains(r#"unsafe (export_name = "mergeMaps")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains("a : :: mires :: __export :: JsMapEntries < String , i32 >"),
            "{expanded}"
        );
        assert!(
            expanded.contains("b : :: mires :: __export :: JsBTreeMapEntries < String , u64 >"),
            "{expanded}"
        );
        assert!(expanded.contains("scale : i32"), "{expanded}");
        assert!(
            expanded.contains(":: core :: iter :: FromIterator :: from_iter (a . 0)"),
            "{expanded}"
        );
        assert!(
            expanded.contains(":: core :: iter :: FromIterator :: from_iter (b . 0)"),
            "{expanded}"
        );
    }

    #[test]
    fn sync_fn_raw_or_three_arg_hashmap_skips_map_entry_carrier() {
        let raw = expand_str("raw", "pub fn take_raw(m: HashMap<String, i32>) {}").unwrap();
        assert!(!raw.contains("JsMapEntries"), "{raw}");
        assert!(raw.contains("m : HashMap < String , i32 >"), "{raw}");

        let custom = expand_str("", "pub fn custom(m: HashMap<String, i32, MyHasher>) {}").unwrap();
        assert!(!custom.contains("JsMapEntries"), "{custom}");
        assert!(
            custom.contains("m : HashMap < String , i32 , MyHasher >"),
            "{custom}"
        );
    }

    #[test]
    fn struct_export_passes_through_and_rejects_raw() {
        let plain = expand_str("", "pub struct Counter { value: i32 }").unwrap();
        assert_eq!(plain, "pub struct Counter { value : i32 }");

        let renamed =
            expand_str(r#"name = "JsCounter""#, "pub struct Counter { value: i32 }").unwrap();
        assert_eq!(renamed, "pub struct Counter { value : i32 }");

        let err = expand_str("raw", "pub struct Counter;").unwrap_err();
        assert!(err.contains("cannot be used on `struct`"), "{err}");
    }

    #[test]
    fn impl_export_emits_drop_ctor_methods_static_and_skips_private() {
        let expanded = expand_str(
            r#"name = "JsCounter", crate = mires_js"#,
            r#"
            impl Counter {
                pub fn new(start: i32) -> Self { Self { value: start } }
                pub fn from_checked(start: i32) -> Result<Self, JsError> { Ok(Self { value: start }) }
                #[js_export(name = "getValue")]
                pub fn value(&self) -> i32 { self.value }
                pub fn add(&mut self, delta: i32, weights: HashMap<String, i32>) -> i32 { self.value }
                pub fn into_inner(self) -> i32 { self.value }
                pub fn version() -> u32 { 1 }
                pub fn duplicate(&self) -> Self { Self { value: self.value } }
                fn private_helper(&self) -> i32 { self.value }
                pub(crate) fn crate_helper(&self) -> i32 { self.value }
            }
            "#,
        )
        .unwrap();

        // Method-level #[js_export] must be stripped from the emitted original impl.
        assert!(!expanded.contains("# [js_export"), "{expanded}");

        // Zero `class_handle` slab usage remains in generated wrappers.
        assert!(!expanded.contains("class_handle"), "{expanded}");

        // Destructor.
        assert!(
            expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$__drop")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains(
                "fn __mires_cls_drop (__mires_ptr : mires_js :: __export :: HostBox < Counter >)"
            ),
            "{expanded}"
        );
        assert!(expanded.contains("__mires_ptr . drop_now ()"), "{expanded}");

        // Constructor `new` -> direct `HostBox::new`.
        assert!(
            expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$new")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains("-> mires_js :: __export :: HostBox < Counter >"),
            "{expanded}"
        );
        assert!(!expanded.contains("* mut Counter"), "{expanded}");
        assert!(
            expanded
                .contains("mires_js :: __export :: HostBox :: new (< Counter > :: new (start))"),
            "{expanded}"
        );

        // Static fallible constructor `from_checked`.
        assert!(
            expanded.contains(
                r#"unsafe (export_name = "__mires_cls$JsCounter$__static_ctor$from_checked")"#
            ),
            "{expanded}"
        );
        assert!(
            expanded
                .contains("-> Result < mires_js :: __export :: HostBox < Counter > , JsError >"),
            "{expanded}"
        );
        assert!(
            expanded.contains(":: core :: result :: Result :: map (< Counter > :: from_checked (start) , mires_js :: __export :: HostBox :: new)"),
            "{expanded}"
        );

        // Renamed `&self` method.
        assert!(
            expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$getValue")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains("__mires_ptr . with_ref (| __mires_self |"),
            "{expanded}"
        );

        // `&mut self` method with `HashMap` param.
        assert!(
            expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$add")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains("weights : mires_js :: __export :: JsMapEntries < String , i32 >"),
            "{expanded}"
        );
        assert!(
            expanded.contains("__mires_ptr . with_mut (| __mires_self |"),
            "{expanded}"
        );

        // Consuming `self` method.
        assert!(
            expanded
                .contains(r#"unsafe (export_name = "__mires_cls$JsCounter$__take$into_inner")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains("let __mires_self = __mires_ptr . into_inner () ;"),
            "{expanded}"
        );

        // Static non-ctor method.
        assert!(
            expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$__static$version")"#),
            "{expanded}"
        );

        // Instance method returning `Self` substitutes `Counter` out-of-impl.
        assert!(
            expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$duplicate")"#),
            "{expanded}"
        );
        assert!(expanded.contains(") -> Counter {"), "{expanded}");

        // Private helpers are NOT exported.
        assert!(!expanded.contains("JsCounter$private_helper"), "{expanded}");
        assert!(!expanded.contains("JsCounter$crate_helper"), "{expanded}");
    }

    #[test]
    fn impl_export_fallible_new_constructor() {
        let expanded = expand_str(
            "",
            "impl Parser { pub fn new(src: &str) -> Result<Self, JsError> { todo!() } }",
        )
        .unwrap();
        assert!(
            expanded.contains(r#"unsafe (export_name = "__mires_cls$Parser$new")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains("-> Result < :: mires :: __export :: HostBox < Parser > , JsError >"),
            "{expanded}"
        );
        assert!(!expanded.contains("* mut Parser"), "{expanded}");
        assert!(!expanded.contains("class_handle"), "{expanded}");
    }

    #[test]
    fn impl_export_encodes_dollar_class_and_method_names_unambiguously() {
        use mires_marker_abi::export::parse_class_export;

        let expanded = expand_str(
            r#"name = "Foo$Bar""#,
            r#"
            impl Foo {
                pub fn new() -> Self { Self }
                #[js_export(name = "$get")]
                pub fn get(&self) -> i32 { 1 }
                #[js_export(name = "$take")]
                pub fn take(self) -> i32 { 2 }
                #[js_export(name = "$from")]
                pub fn from_seed() -> Self { Self }
                #[js_export(name = "$ver")]
                pub fn ver() -> u32 { 3 }
            }
            "#,
        )
        .unwrap();

        for (sym, expected_op) in [
            ("__mires_cls$7$Foo$Bar$__drop", ClassExportOp::Drop),
            ("__mires_cls$7$Foo$Bar$new", ClassExportOp::Ctor),
            ("__mires_cls$7$Foo$Bar$$get", ClassExportOp::Method("$get")),
            (
                "__mires_cls$7$Foo$Bar$__take$$take",
                ClassExportOp::ConsumingMethod("$take"),
            ),
            (
                "__mires_cls$7$Foo$Bar$__static_ctor$$from",
                ClassExportOp::StaticCtor("$from"),
            ),
            (
                "__mires_cls$7$Foo$Bar$__static$$ver",
                ClassExportOp::StaticMethod("$ver"),
            ),
        ] {
            let needle = format!(r#"unsafe (export_name = "{sym}")"#);
            assert!(expanded.contains(&needle), "missing {needle}:\n{expanded}");
            assert_eq!(parse_class_export(sym), Some(("Foo$Bar", expected_op)));
        }
    }

    #[test]
    fn impl_export_rejects_invalid_forms() {
        for (attr, item, expected) in [
            ("raw", "impl Foo {}", "cannot be used on `impl`"),
            (
                "",
                "impl Default for Foo { fn default() -> Self { todo!() } }",
                "inherent `impl` blocks",
            ),
            ("", "impl<T> Foo<T> {}", "generic `impl` blocks"),
            ("", "impl Foo<i32> {}", "generic struct types"),
            (
                "",
                "impl Foo { #[js_export(name = \"x\")] fn hidden(&self) {} }",
                "non-`pub` method",
            ),
            (
                "",
                "impl Foo { pub async fn run(&self) {} }",
                "borrowed receiver cannot safely cross an `.await` while JavaScript may call `.free()`",
            ),
            (
                "",
                "impl Foo { pub async fn run_mut(&mut self) {} }",
                "borrowed receiver cannot safely cross an `.await` while JavaScript may call `.free()`",
            ),
            (
                "",
                "impl Foo { pub async fn new() -> Self { todo!() } }",
                "`async` constructor `new`",
            ),
            (
                r#"chunk = "island""#,
                "pub struct Foo;",
                "`chunk` is not supported on `#[js_export]` structs",
            ),
            (
                r#"rename_all = "camelCase""#,
                "pub struct Foo;",
                "`rename_all` on a `struct` requires named fields",
            ),
            (
                r#"rename_all = "camelCase""#,
                "pub enum Kind { A, B }",
                "`rename_all` on an `enum` requires at least one struct variant with named fields",
            ),
            (
                "",
                r#"pub struct Bad(#[js_export(rename = "x")] i32);"#,
                "only supported on named fields",
            ),
            (
                r#"rename_all = "camelCase""#,
                "pub struct Clash { foo_bar: i32, fooBar: i32 }",
                "duplicate JavaScript property name `fooBar`",
            ),
            (
                "",
                r#"pub struct TagField { #[js_export(rename = "TAG")] x: i32 }"#,
                "`TAG` is reserved",
            ),
            (
                "skip",
                "pub fn f() {}",
                "`skip` can only be used on methods inside a `#[js_export] impl` block",
            ),
            (
                "",
                r#"impl Foo { #[js_export(skip, name = "x")] pub fn a(&self) {} }"#,
                "`skip` cannot be combined with `name`",
            ),
            (
                "",
                "impl Foo { #[js_export(skip)] fn private_skip(&self) {} }",
                "non-`pub` method",
            ),
            (
                "",
                r#"impl Foo { #[js_export(chunk = "x")] pub fn a(&self) {} }"#,
                "`chunk` is not supported on methods",
            ),
            (
                "",
                r#"impl Foo { #[js_export(rename_all = "camelCase")] pub fn a(&self) {} }"#,
                "`rename_all` must be placed on the `#[js_export] impl` block",
            ),
            (
                "",
                "impl Foo { pub fn a(&self) {} #[js_export(name = \"a\")] pub fn b(&self) {} }",
                "duplicate exported JS method",
            ),
            (
                "",
                "impl Foo { pub fn boxed(self: Box<Self>) {} }",
                "only support `&self`, `&mut self`, or `self`",
            ),
            (
                "",
                "pub trait NotSupported {}",
                "only be applied to functions, structs, enums, or inherent `impl`",
            ),
        ] {
            let err = expand_str(attr, item).unwrap_err();
            assert!(
                err.contains(expected),
                "expected `{expected}` for `{item}`, got `{err}`"
            );
        }
    }

    #[test]
    fn chunk_and_role_encode_sections_on_sync_async_map_and_raw_fns() {
        let default_role = expand_str(r#"chunk = "counter""#, "pub fn render() {}").unwrap();
        assert!(
            default_role
                .contains(r#"unsafe (link_section = "rcgjs.export.v1.chunk.main.counter")"#),
            "{default_role}"
        );

        let island = expand_str(
            r#"chunk = "counter-1", role = "island", rename_all = "camelCase""#,
            "pub fn render_counter() {}",
        )
        .unwrap();
        assert!(
            island.contains(r#"unsafe (export_name = "renderCounter")"#),
            "{island}"
        );
        assert!(
            island.contains(r#"unsafe (link_section = "rcgjs.export.v1.chunk.island.counter-1")"#),
            "{island}"
        );

        let raw_worker = expand_str(
            r#"raw, chunk = "worker_a", role = "worker""#,
            "pub fn handle_msg() {}",
        )
        .unwrap();
        assert!(
            raw_worker.contains(r#"unsafe (link_section = "rcgjs.chunk.v1.worker.worker_a")"#),
            "{raw_worker}"
        );
        assert!(!raw_worker.contains("rcgjs.export.v1"), "{raw_worker}");

        let async_proc = expand_str(
            r#"chunk = "rpc$1", role = "procedure", rename_all = "camelCase""#,
            "pub async fn fetch_user(id: u32) -> String { String::new() }",
        )
        .unwrap();
        assert!(
            async_proc.contains(r#"unsafe (link_section = "rcgjs.export.out.v1")"#),
            "{async_proc}"
        );
        assert!(
            async_proc.contains(r#"unsafe (export_name = "fetchUser")"#),
            "{async_proc}"
        );
        assert!(
            async_proc
                .contains(r#"unsafe (link_section = "rcgjs.export.v1.chunk.procedure.rpc$1")"#),
            "{async_proc}"
        );

        let map_chunk = expand_str(
            r#"chunk = "scores", role = "island", rename_all = "camelCase""#,
            "pub fn sum_scores(scores: BTreeMap<String, i32>) -> i32 { 0 }",
        )
        .unwrap();
        assert!(
            map_chunk.contains(r#"unsafe (export_name = "sumScores")"#),
            "{map_chunk}"
        );
        assert!(
            map_chunk.contains(r#"unsafe (link_section = "rcgjs.export.v1.chunk.island.scores")"#),
            "{map_chunk}"
        );
    }

    #[test]
    fn chunk_role_and_rename_all_reject_invalid_forms() {
        for (attr, item, expected) in [
            (r#"role = "island""#, "pub fn f() {}", "requires `chunk"),
            (r#"chunk = """#, "pub fn f() {}", "not a valid chunk name"),
            (
                r#"chunk = "a.b""#,
                "pub fn f() {}",
                "not a valid chunk name",
            ),
            (
                r#"chunk = "a/b""#,
                "pub fn f() {}",
                "not a valid chunk name",
            ),
            (
                r#"chunk = "a", role = "bogus""#,
                "pub fn f() {}",
                "unknown `#[js_export]` role `bogus`",
            ),
            (
                r#"chunk = "a", chunk = "b""#,
                "pub fn f() {}",
                "duplicate `chunk`",
            ),
            (
                r#"chunk = "a", role = "main", role = "island""#,
                "pub fn f() {}",
                "duplicate `role`",
            ),
            (
                r#"rename_all = "TitleCase""#,
                "pub fn f() {}",
                "unknown `rename_all` convention `TitleCase`",
            ),
            (
                r#"rename_all = "camelCase", name = "foo""#,
                "pub fn render_it() {}",
                "cannot be combined with explicit `name` on a free function",
            ),
            (
                r#"raw, chunk = "x""#,
                "pub async fn f() {}",
                "cannot be used on `async fn`",
            ),
        ] {
            let err = expand_str(attr, item).unwrap_err();
            assert!(
                err.contains(expected),
                "expected `{expected}` for `#[js_export({attr})]`, got `{err}`"
            );
        }
    }

    #[test]
    fn to_camel_case_handles_snake_leading_and_trailing_underscores() {
        let apply = |s: &str| RenameRule::CamelCase.apply(s);
        assert_eq!(apply("render_markdown"), "renderMarkdown");
        assert_eq!(apply("get_2d_context"), "get2dContext");
        assert_eq!(apply("value"), "value");
        assert_eq!(apply("new"), "new");
        assert_eq!(apply("foo__bar"), "fooBar");
        assert_eq!(apply("_private_helper"), "_privateHelper");
        assert_eq!(apply("default_"), "default_");
        assert_eq!(apply("___"), "___");
    }

    #[test]
    fn impl_export_supports_rename_all_skip_and_safe_async_methods() {
        let expanded = expand_str(
            r#"rename_all = "camelCase", crate = mires_js"#,
            r#"
            impl Session {
                pub fn new(id: u32) -> Self { Self { id } }
                pub fn from_token(tok: &str) -> Result<Self, JsError> { todo!() }
                pub fn current_id(&self) -> u32 { self.id }
                #[js_export(name = "raw_reset")]
                pub fn reset_all(&mut self) {}
                #[js_export(skip)]
                pub fn internal_generic<T>(&self, x: T) -> T { x }
                #[js_export(skip)]
                pub async fn internal_borrowed_async(&self) -> u32 { self.id }
                pub async fn fetch_remote(url: &str) -> Result<String, JsError> { todo!() }
                pub async fn flush_and_close(self, reason: &str) -> u32 { let _ = reason; self.id }
            }
            "#,
        )
        .unwrap();

        assert!(expanded.contains("allow (unexpected_cfgs"), "{expanded}");
        assert!(expanded.contains("# [cfg (mires)]"), "{expanded}");
        assert!(!expanded.contains("# [js_export"), "{expanded}");
        assert!(
            expanded.contains(r#"unsafe (export_name = "__mires_cls$Session$new")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains(
                r#"unsafe (export_name = "__mires_cls$Session$__static_ctor$fromToken")"#
            ),
            "{expanded}"
        );
        assert!(
            expanded.contains(r#"unsafe (export_name = "__mires_cls$Session$currentId")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains(r#"unsafe (export_name = "__mires_cls$Session$raw_reset")"#),
            "{expanded}"
        );
        assert!(!expanded.contains("internalGeneric"), "{expanded}");
        assert!(expanded.contains("pub fn internal_generic"), "{expanded}");
        assert!(!expanded.contains("Session$internal"), "{expanded}");
        assert!(!expanded.contains("internalBorrowedAsync"), "{expanded}");

        // Static async method.
        assert!(
            expanded
                .contains(r#"unsafe (export_name = "__mires_cls$Session$__static$fetchRemote")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains(r#"unsafe (link_section = "rcgjs.export.out.v1")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains(
                "-> mires_js :: __export :: TypedPromise < Result < String , JsError > >"
            ),
            "{expanded}"
        );

        // Consuming `self` async method takes ownership BEFORE `async move`.
        assert!(
            expanded
                .contains(r#"unsafe (export_name = "__mires_cls$Session$__take$flushAndClose")"#),
            "{expanded}"
        );
        let into_owned_pos = expanded
            .find("let __mires_owned = __mires_ptr . into_inner () ;")
            .expect("into_inner precedes async move");
        let async_move_pos = expanded[into_owned_pos..]
            .find("async move")
            .expect("async move follows into_inner");
        assert!(async_move_pos > 0);
        assert!(
            expanded.contains(
                "< Session > :: flush_and_close (__mires_owned , reason . as_str ()) . await"
            ),
            "{expanded}"
        );
    }

    #[test]
    fn struct_and_enum_rename_all_and_field_rename_emit_export_fields_const() {
        let props = expand_str(
            r#"rename_all = "camelCase""#,
            r#"
            pub struct CounterProps<T> {
                pub initial_count: i32,
                #[js_export(rename = "type")]
                pub kind: String,
                pub on_click: Option<T>,
                pub plain: bool,
            }
            "#,
        )
        .unwrap();
        assert!(!props.contains("# [js_export"), "{props}");
        assert!(props.contains("pub const __MIRES_EXPORT_FIELDS"), "{props}");
        assert!(
            props.contains("initial_count=initialCount\\nkind=type\\non_click=onClick"),
            "{props}"
        );
        assert!(props.contains("impl < T > CounterProps < T >"), "{props}");

        let events = expand_str(
            r#"rename_all = "camelCase""#,
            r#"
            pub enum UiEvent {
                Reset,
                Click {
                    client_x: f64,
                    #[js_export(rename = "y")]
                    client_y: f64,
                },
            }
            "#,
        )
        .unwrap();
        assert!(!events.contains("# [js_export"), "{events}");
        assert!(
            events.contains("Click.client_x=clientX\\nClick.client_y=y"),
            "{events}"
        );

        let chunked_cls = expand_str(
            r#"chunk = "widget", role = "island", rename_all = "camelCase""#,
            r#"
            impl Widget {
                pub fn new() -> Self { Self }
                pub fn bump_count(&mut self) -> i32 { 1 }
            }
            "#,
        )
        .unwrap();
        assert!(
            chunked_cls
                .contains(r#"unsafe (link_section = "rcgjs.export.v1.chunk.island.widget")"#),
            "{chunked_cls}"
        );
        assert!(
            !chunked_cls.contains(r#"unsafe (link_section = "rcgjs.export.v1")"#),
            "every class helper must inherit the chunk section:\n{chunked_cls}"
        );
    }

    #[test]
    fn hashset_and_btreeset_params_and_returns_use_set_entry_carriers() {
        let hs = expand_str(
            "",
            r#"
            pub fn echo_hs(tags: HashSet<String>) -> HashSet<String> {
                tags
            }
            "#,
        )
        .unwrap();
        assert!(
            hs.contains("tags : :: mires :: __export :: JsSetEntries < String >"),
            "{hs}"
        );
        assert!(
            hs.contains(":: core :: iter :: FromIterator :: from_iter (tags . 0)"),
            "{hs}"
        );
        assert!(hs.contains("-> HashSet < String >"), "{hs}");

        let bts = expand_str(
            "",
            r#"
            pub fn checked_bts(items: BTreeSet<i32>) -> Result<BTreeSet<i32>, String> {
                Ok(items)
            }
            "#,
        )
        .unwrap();
        assert!(
            bts.contains("items : :: mires :: __export :: JsBTreeSetEntries < i32 >"),
            "{bts}"
        );
        assert!(
            bts.contains(
                "-> :: core :: result :: Result < :: mires :: __export :: JsBTreeSetEntries < i32 > , String >"
            ),
            "{bts}"
        );
        assert!(bts.contains("JsBTreeSetEntries"), "{bts}");

        let opt_bts = expand_str(
            "",
            r#"
            pub fn maybe_bts(items: BTreeSet<String>) -> Option<BTreeSet<String>> {
                Some(items)
            }
            "#,
        )
        .unwrap();
        assert!(
            opt_bts.contains(
                "-> :: core :: option :: Option < :: mires :: __export :: JsBTreeSetEntries < String > >"
            ),
            "{opt_bts}"
        );
    }

    #[test]
    fn export_allows_clippy_needless_pass_by_value_on_exported_fns_and_methods() {
        let sync_fn = expand_str(
            "",
            "pub fn take_props(props: Props) -> usize { props.len() }",
        )
        .expect("expand sync fn");
        assert!(
            sync_fn.contains("clippy :: needless_pass_by_value"),
            "sync fn missing allow attribute:\n{sync_fn}"
        );

        let async_fn = expand_str(
            "",
            "pub async fn take_async(props: Props) -> usize { props.len() }",
        )
        .expect("expand async fn");
        assert!(
            async_fn.contains("clippy :: needless_pass_by_value"),
            "async fn missing allow attribute:\n{async_fn}"
        );

        let impl_block = expand_str(
            "",
            r#"
            impl Widget {
                pub fn update(&mut self, props: Props) {}

                #[js_export(skip)]
                pub fn internal_helper(&self, props: Props) {}
            }
            "#,
        )
        .expect("expand impl block");
        assert_eq!(
            impl_block.matches("clippy :: needless_pass_by_value").count(),
            1,
            "only non-skipped exported pub methods should allow needless_pass_by_value:\n{impl_block}"
        );
    }

    #[test]
    fn default_export_supports_sync_fn_async_fn_and_combinable_flags() {
        let sync_fn = expand_str("default", "pub fn app(x: i32) -> i32 { x }").unwrap();
        assert!(
            sync_fn.contains(r#"unsafe (export_name = "__mires_default$app")"#),
            "{sync_fn}"
        );
        assert!(
            sync_fn.contains(r#"unsafe (link_section = "rcgjs.export.v1")"#),
            "{sync_fn}"
        );

        let renamed_fn = expand_str(
            r#"default, name = "renderApp", chunk = "entry", role = "island""#,
            "pub fn render() -> String { String::new() }",
        )
        .unwrap();
        assert!(
            renamed_fn.contains(r#"unsafe (export_name = "__mires_default$renderApp")"#),
            "{renamed_fn}"
        );
        assert!(
            renamed_fn.contains(r#"unsafe (link_section = "rcgjs.export.v1.chunk.island.entry")"#),
            "{renamed_fn}"
        );

        let camel_fn = expand_str(
            r#"default, rename_all = "camelCase", raw, chunk = "worker", role = "worker""#,
            "pub fn handle_message(x: i32) -> i32 { x }",
        )
        .unwrap();
        assert!(
            camel_fn.contains(r#"unsafe (export_name = "__mires_default$handleMessage")"#),
            "{camel_fn}"
        );
        assert!(
            camel_fn.contains(r#"unsafe (link_section = "rcgjs.chunk.v1.worker.worker")"#),
            "{camel_fn}"
        );

        let async_fn = expand_str(
            r#"default, crate = mires_js, rename_all = "camelCase""#,
            "pub async fn fetch_page(url: &str) -> String { url.to_owned() }",
        )
        .unwrap();
        assert!(
            async_fn.contains(r#"unsafe (export_name = "__mires_default$fetchPage")"#),
            "{async_fn}"
        );
        assert!(
            async_fn.contains(r#"unsafe (link_section = "rcgjs.export.out.v1")"#),
            "{async_fn}"
        );
        assert!(
            async_fn.contains("-> mires_js :: __export :: TypedPromise < String >"),
            "{async_fn}"
        );
    }

    #[test]
    fn default_export_supports_impl_classes_and_round_trips_wire_symbols() {
        use mires_marker_abi::export::{parse_class_export, parse_default_export};

        let expanded = expand_str(
            r#"default, chunk = "app", role = "island", rename_all = "camelCase""#,
            r#"
            impl App {
                pub fn new(initial: i32) -> Self { Self { initial } }
                pub fn render_view(&self) -> i32 { self.initial }
                pub fn into_value(self) -> i32 { self.initial }
                pub fn from_zero() -> Self { Self { initial: 0 } }
                pub fn api_version() -> u32 { 1 }
            }
            "#,
        )
        .unwrap();

        assert!(
            expanded.contains(r#"unsafe (link_section = "rcgjs.export.v1.chunk.island.app")"#),
            "{expanded}"
        );
        for (sym, expected_op) in [
            (
                "__mires_cls$19$__mires_default$App$__drop",
                ClassExportOp::Drop,
            ),
            (
                "__mires_cls$19$__mires_default$App$new",
                ClassExportOp::Ctor,
            ),
            (
                "__mires_cls$19$__mires_default$App$renderView",
                ClassExportOp::Method("renderView"),
            ),
            (
                "__mires_cls$19$__mires_default$App$__take$intoValue",
                ClassExportOp::ConsumingMethod("intoValue"),
            ),
            (
                "__mires_cls$19$__mires_default$App$__static_ctor$fromZero",
                ClassExportOp::StaticCtor("fromZero"),
            ),
            (
                "__mires_cls$19$__mires_default$App$__static$apiVersion",
                ClassExportOp::StaticMethod("apiVersion"),
            ),
        ] {
            let needle = format!(r#"unsafe (export_name = "{sym}")"#);
            assert!(expanded.contains(&needle), "missing {needle}:\n{expanded}");
            let (raw_class, op) = parse_class_export(sym).expect("class symbol parses");
            assert_eq!(op, expected_op);
            assert_eq!(parse_default_export(raw_class), Some("App"));
        }

        let renamed = expand_str(
            r#"default, name = "JsApp""#,
            "impl App { pub fn new() -> Self { Self } }",
        )
        .unwrap();
        assert!(
            renamed
                .contains(r#"unsafe (export_name = "__mires_cls$21$__mires_default$JsApp$new")"#),
            "{renamed}"
        );
    }

    #[test]
    fn default_export_and_host_validation_reject_invalid_forms() {
        for (attr, item, expected) in [
            (
                "default",
                "pub struct App { count: i32 }",
                "`default` is only supported on functions and `impl` blocks",
            ),
            (
                "default",
                "pub enum Mode { Light, Dark }",
                "`default` is only supported on functions and `impl` blocks",
            ),
            (
                "default, default",
                "pub fn app() {}",
                "duplicate `default`",
            ),
            (
                "default = true",
                "pub fn app() {}",
                "`default` in `#[js_export(..)]` takes no value",
            ),
            (
                "",
                "impl App { #[js_export(default)] pub fn run(&self) {} }",
                "`default` must be placed on the `#[js_export] impl` block",
            ),
            (
                "",
                "pub struct Props { #[js_export(raw)] value: i32 }",
                "only `rename = \"..\"`, `skip`, `default`, and `skip_serializing_if_none` are supported on struct/enum field",
            ),
            (
                "",
                "pub fn delete() {}",
                "`delete` is a JavaScript reserved word",
            ),
            (
                "default",
                "pub fn default() {}",
                "`default` is a JavaScript reserved word",
            ),
            (
                "",
                "pub unsafe fn raw_fn() {}",
                "cannot be applied to `unsafe fn`",
            ),
            (
                "default",
                "pub async unsafe fn raw_async() {}",
                "cannot be applied to `unsafe fn`",
            ),
            (
                "",
                "impl App { pub unsafe fn raw_method(&self) {} }",
                "cannot export `unsafe fn` methods",
            ),
            (
                "default",
                "impl App { pub fn a(&self) {} #[js_export(name = \"a\")] pub fn b(self) {} }",
                "duplicate exported JS method `a` on class `App`",
            ),
            (
                "",
                "impl App { pub fn from() -> Self { Self } #[js_export(name = \"from\")] pub fn other() -> u32 { 0 } }",
                "duplicate exported JS method `from` on class `App`",
            ),
        ] {
            let err = expand_str(attr, item).unwrap_err();
            assert!(
                err.contains(expected),
                "expected `{expected}` for `#[js_export({attr})]` on `{item}`, got `{err}`"
            );
        }

        // Skipped unsafe methods remain allowed on host and target.
        let skipped_unsafe = expand_str(
            "",
            "impl App { #[js_export(skip)] pub unsafe fn internal(&self) {} pub fn ok(&self) {} }",
        )
        .unwrap();
        assert!(
            skipped_unsafe.contains("pub unsafe fn internal"),
            "{skipped_unsafe}"
        );
        assert!(!skipped_unsafe.contains("App$internal"), "{skipped_unsafe}");

        // Raw Rust identifiers that are valid non-reserved JS identifiers work cleanly.
        let raw_ident_fn = expand_str("", "pub fn r#match() -> i32 { 1 }").unwrap();
        assert!(
            raw_ident_fn.contains(r#"unsafe (export_name = "match")"#),
            "{raw_ident_fn}"
        );
    }

    #[test]
    fn rename_all_supports_all_five_casings_across_items() {
        // Functions: camelCase, snake_case, PascalCase, SCREAMING_SNAKE_CASE work; kebab-case
        // rejects multi-word identifiers cleanly because JS identifiers cannot contain `-`.
        for (rule, fn_src, expected) in [
            ("camelCase", "pub fn render_view() {}", "renderView"),
            ("snake_case", "pub fn renderView() {}", "render_view"),
            ("PascalCase", "pub fn render_view() {}", "RenderView"),
            (
                "SCREAMING_SNAKE_CASE",
                "pub fn render_view() {}",
                "RENDER_VIEW",
            ),
            ("kebab-case", "pub fn ping() {}", "ping"),
        ] {
            let expanded = expand_str(&format!(r#"rename_all = "{rule}""#), fn_src).unwrap();
            let needle = format!(r#"unsafe (export_name = "{expected}")"#);
            assert!(
                expanded.contains(&needle),
                "rule `{rule}` expected {needle}:\n{expanded}"
            );
        }
        let kebab_fn_err =
            expand_str(r#"rename_all = "kebab-case""#, "pub fn render_view() {}").unwrap_err();
        assert!(
            kebab_fn_err.contains("not a valid JavaScript identifier"),
            "{kebab_fn_err}"
        );

        // Structs: all 5 rules, including kebab-case property keys.
        for (rule, expected_table) in [
            ("camelCase", "max_retries=maxRetries\\nfirst_name=firstName"),
            ("snake_case", "max_retries=max_retries"),
            (
                "PascalCase",
                "max_retries=MaxRetries\\nfirst_name=FirstName",
            ),
            (
                "kebab-case",
                "max_retries=max-retries\\nfirst_name=first-name",
            ),
            (
                "SCREAMING_SNAKE_CASE",
                "max_retries=MAX_RETRIES\\nfirst_name=FIRST_NAME",
            ),
        ] {
            let expanded = expand_str(
                &format!(r#"rename_all = "{rule}""#),
                "pub struct Config { pub max_retries: u32, pub first_name: String }",
            )
            .unwrap();
            if rule == "snake_case" {
                assert!(
                    !expanded.contains("__MIRES_EXPORT_FIELDS"),
                    "unchanged snake_case fields omit table:\n{expanded}"
                );
            } else {
                assert!(
                    expanded.contains(expected_table),
                    "rule `{rule}` expected `{expected_table}`:\n{expanded}"
                );
            }
        }

        // Impl blocks: PascalCase & SCREAMING_SNAKE_CASE work; kebab-case rejects hyphenated methods.
        let pascal_impl = expand_str(
            r#"rename_all = "PascalCase""#,
            "impl Counter { pub fn new() -> Self { Self } pub fn get_count(&self) -> i32 { 0 } }",
        )
        .unwrap();
        assert!(
            pascal_impl.contains(r#"unsafe (export_name = "__mires_cls$Counter$new")"#),
            "{pascal_impl}"
        );
        assert!(
            pascal_impl.contains(r#"unsafe (export_name = "__mires_cls$Counter$GetCount")"#),
            "{pascal_impl}"
        );

        let kebab_impl_err = expand_str(
            r#"rename_all = "kebab-case""#,
            "impl Counter { pub fn get_count(&self) -> i32 { 0 } }",
        )
        .unwrap_err();
        assert!(
            kebab_impl_err.contains("not a valid JavaScript method identifier"),
            "{kebab_impl_err}"
        );
    }

    #[test]
    fn enum_tag_emits_export_tag_const_and_rejects_invalid_targets() {
        let tagged = expand_str(
            r#"tag = "kind", rename_all = "camelCase""#,
            r#"
            pub enum RpcEvent<T> {
                Ping,
                Payload { request_id: u32, body: T },
            }
            "#,
        )
        .unwrap();
        assert!(
            tagged.contains("pub const __MIRES_EXPORT_TAG : & 'static str = \"kind\""),
            "{tagged}"
        );
        assert!(tagged.contains("Payload.request_id=requestId"), "{tagged}");
        assert!(tagged.contains("impl < T > RpcEvent < T >"), "{tagged}");

        // Tag without rename_all works on unit/tuple enums too.
        let unit_tagged = expand_str(r#"tag = "type""#, "pub enum Mode { Light, Dark }").unwrap();
        assert!(
            unit_tagged.contains("pub const __MIRES_EXPORT_TAG : & 'static str = \"type\""),
            "{unit_tagged}"
        );
        assert!(
            !unit_tagged.contains("__MIRES_EXPORT_FIELDS"),
            "{unit_tagged}"
        );

        for (attr, item, expected) in [
            (
                r#"tag = "kind""#,
                "pub fn f() {}",
                "`tag` is only supported on `#[js_export]` enums",
            ),
            (
                r#"tag = "kind""#,
                "pub async fn f() {}",
                "`tag` is only supported on `#[js_export]` enums",
            ),
            (
                r#"tag = "kind""#,
                "pub struct S { a: i32 }",
                "`tag` is only supported on `#[js_export]` enums",
            ),
            (
                r#"tag = "kind""#,
                "impl Foo { pub fn a(&self) {} }",
                "`tag` is only supported on `#[js_export]` enums",
            ),
            (
                "",
                r#"impl Foo { #[js_export(tag = "kind")] pub fn a(&self) {} }"#,
                "`tag` is only supported on `#[js_export]` enums",
            ),
            (r#"tag = """#, "pub enum E { A }", "must not be empty"),
            (
                r#"tag = "bad-tag""#,
                "pub enum E { A }",
                "not a valid JavaScript identifier for `tag`",
            ),
            (
                r#"tag = "__proto__""#,
                "pub enum E { A }",
                "`__proto__` is reserved",
            ),
            (
                r#"tag = "a", tag = "b""#,
                "pub enum E { A }",
                "duplicate `tag`",
            ),
            (
                r#"tag = "kind""#,
                "pub enum E { Click { kind: String } }",
                "collides with enum discriminant `tag = \"kind\"`",
            ),
        ] {
            let err = expand_str(attr, item).unwrap_err();
            assert!(
                err.contains(expected),
                "expected `{expected}` for `#[js_export({attr})]` on `{item}`, got `{err}`"
            );
        }
    }

    #[test]
    fn js_field_rename_works_with_and_without_codec_derives() {
        // Without ToJs/FromJs derive: reads `#[js(rename = "...")]` and strips it so rustc compiles.
        let plain = expand_str(
            "",
            r#"
            pub struct User {
                #[js(rename = "firstName")]
                pub first_name: String,
                #[js_export(rename = "lastName")]
                pub last_name: String,
            }
            "#,
        )
        .unwrap();
        assert!(!plain.contains("# [js"), "{plain}");
        assert!(
            plain.contains("first_name=firstName\\nlast_name=lastName"),
            "{plain}"
        );

        // With #[derive(ToJs, FromJs)]: reads `#[js(rename = "...")]` AND preserves `#[js(...)]`!
        let derived = expand_str(
            r#"rename_all = "camelCase""#,
            r#"
            #[derive(Debug, mires::ToJs, FromJs)]
            pub struct Order {
                #[js(rename = "qty", default)]
                pub quantity: u32,
                #[js(skip_serializing_if_none)]
                pub promo_code: Option<String>,
            }
            "#,
        )
        .unwrap();
        assert!(
            derived.contains(r#"# [js (rename = "qty" , default)]"#),
            "must preserve #[js(..)] when ToJs/FromJs derive is present:\n{derived}"
        );
        assert!(
            derived.contains("# [js (skip_serializing_if_none)]"),
            "{derived}"
        );
        assert!(
            derived.contains("quantity=qty\\npromo_code=promoCode"),
            "{derived}"
        );

        // Rejects specifying both #[js_export(rename)] and #[js(rename)] on the same field.
        let dup_err = expand_str(
            "",
            r#"
            pub struct Dup {
                #[js_export(rename = "a")]
                #[js(rename = "b")]
                pub x: i32,
            }
            "#,
        )
        .unwrap_err();
        assert!(dup_err.contains("duplicate field rename"), "{dup_err}");
    }

    #[test]
    fn impl_export_supports_getters_and_setters_with_pairing_and_validation() {
        use mires_marker_abi::export::parse_class_export;

        let expanded = expand_str(
            r#"rename_all = "camelCase", crate = mires_js"#,
            r#"
            impl Counter {
                pub fn new(start: i32) -> Self { Self { count: start, max_count: 100 } }
                /// Current count value.
                #[js_export(getter)]
                pub fn count(&self) -> i32 { self.count }
                /// Updates count value.
                #[js_export(setter)]
                pub fn set_count(&mut self, value: i32) { self.count = value; }
                #[js_export(getter)]
                pub fn max_count(&self) -> i32 { self.max_count }
                #[js_export(setter)]
                pub fn set_max_count(&mut self, value: i32) -> () { self.max_count = value; }
                #[js_export(getter, name = "aliasProp")]
                pub fn read_alias(&self) -> i32 { self.count }
                #[js_export(setter, name = "aliasProp")]
                pub fn write_alias(&mut self, v: i32) { self.count = v; }
                #[js_export(setter)]
                pub fn direct_label(&mut self, s: String) { let _ = s; }
            }
            "#,
        )
        .unwrap();

        assert!(!expanded.contains("# [js_export"), "{expanded}");
        for (sym, expected_op) in [
            (
                "__mires_cls$Counter$__get$count",
                ClassExportOp::Getter("count"),
            ),
            (
                "__mires_cls$Counter$__set$count",
                ClassExportOp::Setter("count"),
            ),
            (
                "__mires_cls$Counter$__get$maxCount",
                ClassExportOp::Getter("maxCount"),
            ),
            (
                "__mires_cls$Counter$__set$maxCount",
                ClassExportOp::Setter("maxCount"),
            ),
            (
                "__mires_cls$Counter$__get$aliasProp",
                ClassExportOp::Getter("aliasProp"),
            ),
            (
                "__mires_cls$Counter$__set$aliasProp",
                ClassExportOp::Setter("aliasProp"),
            ),
            (
                "__mires_cls$Counter$__set$directLabel",
                ClassExportOp::Setter("directLabel"),
            ),
        ] {
            let needle = format!(r#"unsafe (export_name = "{sym}")"#);
            assert!(expanded.contains(&needle), "missing {needle}:\n{expanded}");
            assert_eq!(parse_class_export(sym), Some(("Counter", expected_op)));
        }
        assert!(
            expanded.contains("__mires_ptr . with_ref (| __mires_self |"),
            "{expanded}"
        );
        assert!(
            expanded.contains("__mires_ptr . with_mut (| __mires_self |"),
            "{expanded}"
        );
        assert!(!expanded.contains("class_handle"), "{expanded}");

        for (attr, item, expected) in [
            (
                "getter",
                "pub fn f() -> i32 { 0 }",
                "`getter` can only be used on methods",
            ),
            (
                "setter",
                "pub fn f(_v: i32) {}",
                "`setter` can only be used on methods",
            ),
            (
                "",
                "impl C { #[js_export(getter, setter)] pub fn x(&self) -> i32 { 0 } }",
                "`getter` and `setter` cannot be combined",
            ),
            (
                "",
                "impl C { #[js_export(skip, getter)] pub fn x(&self) -> i32 { 0 } }",
                "`skip` cannot be combined with `getter` or `setter`",
            ),
            (
                "",
                "impl C { #[js_export(skip, setter)] pub fn set_x(&mut self, v: i32) {} }",
                "`skip` cannot be combined with `getter` or `setter`",
            ),
            (
                "",
                "impl C { #[js_export(getter)] pub fn x(&mut self) -> i32 { 0 } }",
                "`#[js_export(getter)]` method must take `&self`",
            ),
            (
                "",
                "impl C { #[js_export(getter)] pub fn x(self) -> i32 { 0 } }",
                "`#[js_export(getter)]` method must take `&self`",
            ),
            (
                "",
                "impl C { #[js_export(getter)] pub fn x() -> i32 { 0 } }",
                "`#[js_export(getter)]` method must take `&self`",
            ),
            (
                "",
                "impl C { #[js_export(getter)] pub fn x(&self, extra: i32) -> i32 { extra } }",
                "cannot take parameters other than `&self`",
            ),
            (
                "",
                "impl C { #[js_export(getter)] pub fn x(&self) {} }",
                "must return a non-unit value",
            ),
            (
                "",
                "impl C { #[js_export(getter)] pub fn x(&self) -> () {} }",
                "must return a non-unit value",
            ),
            (
                "",
                "impl C { #[js_export(getter)] pub async fn x(&self) -> i32 { 0 } }",
                "`#[js_export(getter)]` cannot be `async`",
            ),
            (
                "",
                "impl C { #[js_export(setter)] pub fn set_x(&self, v: i32) {} }",
                "`#[js_export(setter)]` method must take `&mut self`",
            ),
            (
                "",
                "impl C { #[js_export(setter)] pub fn set_x(self, v: i32) {} }",
                "`#[js_export(setter)]` method must take `&mut self`",
            ),
            (
                "",
                "impl C { #[js_export(setter)] pub fn set_x(&mut self) {} }",
                "exactly one value parameter",
            ),
            (
                "",
                "impl C { #[js_export(setter)] pub fn set_x(&mut self, a: i32, b: i32) {} }",
                "exactly one value parameter",
            ),
            (
                "",
                "impl C { #[js_export(setter)] pub fn set_x(&mut self, v: i32) -> i32 { v } }",
                "`#[js_export(setter)]` method must return `()`",
            ),
            (
                "",
                "impl C { #[js_export(setter)] pub async fn set_x(&mut self, v: i32) {} }",
                "`#[js_export(setter)]` cannot be `async`",
            ),
            (
                "",
                "impl C { #[js_export(getter)] pub fn a(&self) -> i32 { 0 } #[js_export(getter, name = \"a\")] pub fn b(&self) -> i32 { 0 } }",
                "duplicate exported JS method `a`",
            ),
            (
                "",
                "impl C { #[js_export(setter)] pub fn set_a(&mut self, v: i32) {} #[js_export(setter, name = \"a\")] pub fn set_b(&mut self, v: i32) {} }",
                "duplicate exported JS method `a`",
            ),
            (
                "",
                "impl C { pub fn count(&self) -> i32 { 0 } #[js_export(getter, name = \"count\")] pub fn get_count(&self) -> i32 { 0 } }",
                "duplicate exported JS method `count`",
            ),
            (
                "",
                "impl C { #[js_export(getter)] pub fn count(&self) -> i32 { 0 } #[js_export(name = \"count\")] pub fn method_count(&self) -> i32 { 0 } }",
                "duplicate exported JS method `count`",
            ),
            (
                "",
                "impl C { #[js_export(setter)] pub fn set_count(&mut self, v: i32) {} pub fn count(&self) -> i32 { 0 } }",
                "duplicate exported JS method `count`",
            ),
        ] {
            let err = expand_str(attr, item).unwrap_err();
            assert!(
                err.contains(expected),
                "expected `{expected}` for `#[js_export({attr})]` on `{item}`, got `{err}`"
            );
        }
    }

    fn extract_schema_const(expanded: &str) -> Option<ExportSchemaWire> {
        let marker = format!("pub const {EXPORT_SCHEMA_CONST_NAME} : & 'static str = ");
        let start = expanded.find(&marker)? + marker.len();
        let rest = &expanded[start..];
        let end = rest.find(" ;")?;
        let lit: LitStr = syn::parse_str(&rest[..end]).expect("parse schema string literal");
        mires_marker_abi::export::parse_export_schema(&lit.value())
    }

    #[test]
    fn unified_export_schema_emits_struct_and_tuple_flags_and_default_asserts() {
        let expanded = expand_str(
            r#"rename_all = "camelCase""#,
            r#"
            pub struct Profile {
                pub display_name: String,
                #[js(default)]
                pub retry_count: u32,
                #[js_export(skip)]
                pub internal_id: usize,
                #[js_export(default, skip_serializing_if_none)]
                pub bio: Option<String>,
                #[js(rename = "nextNode", default)]
                pub next: Option<Box<Self>>,
            }
            "#,
        )
        .unwrap();
        assert!(!expanded.contains("# [js"), "{expanded}");
        let schema = extract_schema_const(&expanded).expect("__MIRES_EXPORT_SCHEMA emitted");
        assert_eq!(schema.tag, None);
        assert!(schema.variants.is_empty());
        assert_eq!(
            schema.field_js_name(None, "display_name"),
            Some("displayName")
        );
        assert_eq!(
            schema.field_js_name(None, "retry_count"),
            Some("retryCount")
        );
        assert!(schema.field_flags(None, "retry_count").default);
        assert!(schema.field_flags(None, "internal_id").skip);
        assert_eq!(schema.field_js_name(None, "internal_id"), None);
        assert!(schema.field_flags(None, "bio").default);
        assert!(schema.field_flags(None, "bio").skip_if_none);
        assert_eq!(schema.field_js_name(None, "next"), Some("nextNode"));
        assert!(schema.field_flags(None, "next").default);

        // Compile-time Default checks emitted for non-generic struct with Self substituted.
        assert!(
            expanded.contains("_mires_assert_default :: < u32 > ()"),
            "{expanded}"
        );
        assert!(
            expanded.contains("_mires_assert_default :: < usize > ()"),
            "{expanded}"
        );
        assert!(
            expanded.contains("_mires_assert_default :: < Option < String > > ()"),
            "{expanded}"
        );
        assert!(
            expanded.contains("_mires_assert_default :: < Option < Box < Profile > > > ()"),
            "{expanded}"
        );

        // Generic structs omit compile-time Default checks to avoid spurious bounds.
        let generic = expand_str(
            "",
            r#"
            pub struct Boxed<T> {
                #[js(default)]
                pub item: T,
                #[js(skip)]
                pub cache: usize,
            }
            "#,
        )
        .unwrap();
        assert!(!generic.contains("_mires_assert_default"), "{generic}");
        let g_schema = extract_schema_const(&generic).expect("generic schema emitted");
        assert!(g_schema.field_flags(None, "item").default);
        assert!(g_schema.field_flags(None, "cache").skip);

        // Tuple structs support `skip` and `default` keyed by positional index.
        let tuple = expand_str(
            "",
            r#"
            pub struct Pair(
                pub i32,
                #[js(default)] pub String,
                #[js_export(skip)] pub usize,
            );
            "#,
        )
        .unwrap();
        assert!(!tuple.contains("# [js"), "{tuple}");
        let t_schema = extract_schema_const(&tuple).expect("tuple schema emitted");
        assert!(t_schema.field_flags(None, "1").default);
        assert!(t_schema.field_flags(None, "2").skip);
        assert!(
            tuple.contains("_mires_assert_default :: < String > ()"),
            "{tuple}"
        );
        assert!(
            tuple.contains("_mires_assert_default :: < usize > ()"),
            "{tuple}"
        );
    }

    #[test]
    fn unified_export_schema_supports_enum_variant_renames_flags_and_derive_preservation() {
        // Standalone #[js_export] enum with variant rename / rename_all and field flags.
        let standalone = expand_str(
            r#"tag = "kind""#,
            r#"
            pub enum RpcEvent {
                #[js(rename = "ping-pong")]
                PingPong,
                #[js_export(rename = "order-submitted", rename_all = "camelCase")]
                Submitted {
                    order_id: u64,
                    #[js(default)]
                    retries: u32,
                    #[js(skip)]
                    kind: usize,
                    #[js(skip_serializing_if_none)]
                    note: Option<String>,
                },
                TupleVal(#[js(default)] i32, #[js(skip)] String),
            }
            "#,
        )
        .unwrap();
        assert!(!standalone.contains("# [js"), "{standalone}");
        let schema = extract_schema_const(&standalone).expect("enum schema emitted");
        assert_eq!(schema.tag.as_deref(), Some("kind"));
        assert_eq!(schema.variant_js_name("PingPong"), Some("ping-pong"));
        assert_eq!(schema.variant_js_name("Submitted"), Some("order-submitted"));
        assert_eq!(
            schema.field_js_name(Some("Submitted"), "order_id"),
            Some("orderId")
        );
        assert!(schema.field_flags(Some("Submitted"), "retries").default);
        assert!(schema.field_flags(Some("Submitted"), "kind").skip);
        assert!(schema.field_flags(Some("Submitted"), "note").skip_if_none);
        assert!(schema.field_flags(Some("TupleVal"), "0").default);
        assert!(schema.field_flags(Some("TupleVal"), "1").skip);
        assert!(
            standalone.contains("_mires_assert_default :: < u32 > ()"),
            "{standalone}"
        );
        assert!(
            standalone.contains("_mires_assert_default :: < i32 > ()"),
            "{standalone}"
        );

        // Paired with #[derive(ToJs, FromJs)]: reads container/variant/field #[js(..)] AND keeps all #[js(..)] intact!
        let derived = expand_str(
            "",
            r#"
            #[derive(mires::ToJs, mires::FromJs)]
            #[js(tag = "kind", rename_all = "kebab-case")]
            pub enum CodecEvent {
                PingPong,
                #[js(rename_all = "camelCase")]
                OrderSubmitted {
                    order_id: u64,
                    #[js(default, skip_serializing_if_none)]
                    coupon_code: Option<String>,
                },
            }
            "#,
        )
        .unwrap();
        assert!(
            derived.contains(r#"# [js (tag = "kind" , rename_all = "kebab-case")]"#),
            "{derived}"
        );
        assert!(
            derived.contains(r#"# [js (rename_all = "camelCase")]"#),
            "{derived}"
        );
        assert!(
            derived.contains("# [js (default , skip_serializing_if_none)]"),
            "{derived}"
        );
        let d_schema = extract_schema_const(&derived).expect("derived enum schema emitted");
        assert_eq!(d_schema.tag.as_deref(), Some("kind"));
        assert_eq!(d_schema.variant_js_name("PingPong"), Some("ping-pong"));
        assert_eq!(
            d_schema.variant_js_name("OrderSubmitted"),
            Some("order-submitted")
        );
        assert_eq!(
            d_schema.field_js_name(Some("OrderSubmitted"), "order_id"),
            Some("orderId")
        );
        assert_eq!(
            d_schema.field_js_name(Some("OrderSubmitted"), "coupon_code"),
            Some("couponCode")
        );
        assert!(
            d_schema
                .field_flags(Some("OrderSubmitted"), "coupon_code")
                .default
        );
        assert!(
            d_schema
                .field_flags(Some("OrderSubmitted"), "coupon_code")
                .skip_if_none
        );
    }

    #[test]
    fn unified_export_schema_rejects_invalid_variant_and_field_forms() {
        for (attr, item, expected) in [
            (
                "",
                r#"pub enum E { #[js(rename = "")] A }"#,
                "`rename` on an enum variant must not be empty",
            ),
            (
                "",
                r#"pub enum E { #[js(rename = "dup")] A, #[js_export(rename = "dup")] B }"#,
                "duplicate JavaScript enum variant name `dup`",
            ),
            (
                "",
                r#"pub enum E { #[js(rename_all = "camelCase")] Unit }"#,
                "`rename_all` on an enum variant requires named fields",
            ),
            (
                "",
                "pub struct T(#[js(skip_serializing_if_none)] Option<i32>);",
                "`skip_serializing_if_none` is only supported on named fields",
            ),
            (
                "",
                "pub struct S { #[js(default)] #[js_export(default)] a: i32 }",
                "duplicate `default` on field",
            ),
            (
                "",
                "pub struct S { #[js(skip)] #[js_export(skip)] a: i32 }",
                "duplicate `skip` on field",
            ),
            (
                "",
                r#"pub enum E { #[js(rename = "a")] #[js_export(rename = "b")] A }"#,
                "duplicate variant rename",
            ),
            (
                "skip_serializing_if_none",
                "pub fn f() {}",
                "`skip_serializing_if_none` can only be used on named fields",
            ),
        ] {
            let err = expand_str(attr, item).unwrap_err();
            assert!(
                err.contains(expected),
                "expected `{expected}` for `#[js_export({attr})]` on `{item}`, got `{err}`"
            );
        }
    }
}
