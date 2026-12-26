//! Position-specific attribute parsing, validation, and identifier checks for `#[js_export]`
//! items (`fn`, `struct`, `enum`, `impl`) and members (methods, fields, variants).

use std::collections::BTreeSet;

use mires_marker_abi::export::{
    is_js_param_reserved_word, is_js_reserved_word, is_valid_js_param_ident, ChunkName,
    ExportSection, RenameRule,
};
use proc_macro2::{Span, TokenStream};
use syn::{
    parse::{Parse, ParseStream, Parser},
    Attribute, GenericArgument, Ident, LitStr, Path, PathArguments, Token, Type,
};

use crate::attr_common::{
    extract_option_inner, parse_one_js_field_attr, parse_rename_rule, parse_required_str,
    reject_flag_value, set_once, try_parse_crate_attr, unwrap_type_parens,
    validate_js_variant_rename, AttrParseOutcome, JsFieldOpts, JsVariantOpts, UnknownJsEntry,
};
use crate::is_js_ident;

/// Naming policy for an exported free function (`name` and `rename_all` are mutually exclusive).
pub(super) enum FnExportNaming {
    Explicit(String),
    RenameAll(RenameRule),
}

/// Validated ABI and section mode for an exported free function.
///
/// Illegal combinations (`raw` on `async`, `raw` with `unchecked`, or a marshaled export without
/// a `link_section`) are unrepresentable.
pub(super) enum FnExportKind {
    /// Raw synchronous export (`#[js_export(raw)]`), optionally placed in a code-split chunk
    /// and/or pinned as a React Client Component boundary (`#[js_export(raw, client)]`).
    Raw {
        chunk: Option<ChunkName>,
        client: bool,
    },
    /// Marshaled synchronous export carrying an `ExportSection`.
    Sync { section: ExportSection },
    /// Marshaled `async fn` export (`TypedPromise<T>`) carrying an `ExportSection`.
    Async { section: ExportSection },
}

/// Validated specification for `#[js_export]` on a free `fn` or `async fn`.
pub(super) struct FnExportSpec {
    pub(super) naming: FnExportNaming,
    pub(super) is_default: bool,
    pub(super) kind: FnExportKind,
    pub(super) crate_path: Option<Path>,
}

/// Validated specification for `#[js_export]` on a `struct`.
pub(super) struct StructExportSpec {
    pub(super) name: Option<String>,
    pub(super) rename_all: Option<(Span, RenameRule)>,
    pub(super) crate_path: Option<Path>,
}

/// Validated specification for `#[js_export]` on an `enum`.
pub(super) struct EnumExportSpec {
    pub(super) name: Option<String>,
    pub(super) rename_all: Option<(Span, RenameRule)>,
    pub(super) tag: Option<(Span, String)>,
    pub(super) crate_path: Option<Path>,
}

/// Validated specification for `#[js_export]` on an inherent `impl` class block.
///
/// `rename_all` is always resolved (`RenameRule::CamelCase` by default, or `RenameRule::None`
/// when opted out via `rename_all = "none"`).
pub(super) struct ImplExportSpec {
    pub(super) name: Option<String>,
    pub(super) is_default: bool,
    pub(super) rename_all: RenameRule,
    pub(super) section: ExportSection,
    pub(super) crate_path: Option<Path>,
}

/// Accessor kind declared by `#[js_export(getter)]` or `#[js_export(setter)]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum MethodAccessor {
    Getter,
    Setter,
}

/// Export configuration for a non-skipped `pub fn` inside a `#[js_export] impl` block.
#[derive(Default)]
pub(super) struct MethodExportSpec {
    pub(super) name: Option<String>,
    pub(super) accessor: Option<MethodAccessor>,
    pub(super) unchecked: bool,
}

/// Validated method-level `#[js_export(..)]` inside a `#[js_export] impl` block.
///
/// `Skip` is mutually exclusive with `name`, `getter`/`setter`, and `unchecked`, making illegal
/// combinations unrepresentable.
pub(super) enum MethodExportAttr {
    /// `#[js_export(skip)]`: omit this `pub fn` from the exported JS class.
    Skip,
    /// Export this `pub fn` with optional explicit JS name, accessor kind, and `unchecked` flag.
    Export(MethodExportSpec),
}

// ---------------------------------------------------------------------------------------------
// Shared atomic entry helpers
// ---------------------------------------------------------------------------------------------

/// Parses a comma-separated list of `#[js_export(..)]` entries (permitting a trailing comma).
fn parse_export_entries(
    input: ParseStream<'_>,
    mut on_entry: impl FnMut(ParseStream<'_>) -> syn::Result<()>,
) -> syn::Result<()> {
    while !input.is_empty() {
        on_entry(input)?;
        if input.is_empty() {
            break;
        }
        input.parse::<Token![,]>()?;
    }
    Ok(())
}

fn parse_name_attr(
    slot: &mut Option<String>,
    key_span: Span,
    input: ParseStream<'_>,
    validate: fn(&str, Span) -> syn::Result<()>,
) -> syn::Result<()> {
    let lit = parse_required_str(
        key_span,
        input,
        "`name` in `#[js_export(..)]` requires a JavaScript identifier string, \
         e.g. `#[js_export(name = \"myFunc\")]`",
    )?;
    if slot.is_some() {
        return Err(syn::Error::new(
            lit.span(),
            "duplicate `name` in `#[js_export(..)]`",
        ));
    }
    let value = lit.value();
    validate(&value, lit.span())?;
    *slot = Some(value);
    Ok(())
}

fn parse_chunk_attr(
    slot: &mut Option<ChunkName>,
    key_span: Span,
    input: ParseStream<'_>,
) -> syn::Result<()> {
    let lit = parse_required_str(
        key_span,
        input,
        "`chunk` in `#[js_export(..)]` requires a chunk name string, \
         e.g. `#[js_export(chunk = \"counter\")]`",
    )?;
    if slot.is_some() {
        return Err(syn::Error::new(
            lit.span(),
            "duplicate `chunk` in `#[js_export(..)]`",
        ));
    }
    let value = lit.value();
    let validated = ChunkName::parse(&value).map_err(|_| {
        syn::Error::new(
            lit.span(),
            format!(
                "`{value}` is not a valid chunk name: must be non-empty and \
                 contain only ASCII alphanumerics, `_`, `-`, or `$`"
            ),
        )
    })?;
    *slot = Some(validated);
    Ok(())
}

fn parse_rename_all_attr(
    slot: &mut Option<(Span, RenameRule)>,
    key_span: Span,
    input: ParseStream<'_>,
    duplicate_msg: &str,
) -> syn::Result<()> {
    let lit = parse_required_str(
        key_span,
        input,
        "`rename_all` in `#[js_export(..)]` requires a convention string, \
         e.g. `#[js_export(rename_all = \"camelCase\")]`",
    )?;
    if slot.is_some() {
        return Err(syn::Error::new(lit.span(), duplicate_msg));
    }
    let rule = parse_rename_rule(&lit.value(), lit.span())?;
    *slot = Some((lit.span(), rule));
    Ok(())
}

fn parse_rename_attr(
    slot: &mut Option<(Span, String)>,
    key_span: Span,
    input: ParseStream<'_>,
    duplicate_msg: &str,
    validate: fn(&str, Span) -> syn::Result<()>,
) -> syn::Result<()> {
    let lit = parse_required_str(
        key_span,
        input,
        "`rename` in `#[js_export(..)]` requires a JavaScript property name string, \
         e.g. `#[js_export(rename = \"onClick\")]`",
    )?;
    if slot.is_some() {
        return Err(syn::Error::new(lit.span(), duplicate_msg));
    }
    let value = lit.value();
    validate(&value, lit.span())?;
    *slot = Some((lit.span(), value));
    Ok(())
}

fn parse_tag_attr(
    slot: &mut Option<(Span, String)>,
    key_span: Span,
    input: ParseStream<'_>,
) -> syn::Result<()> {
    let lit = parse_required_str(
        key_span,
        input,
        "`tag` in `#[js_export(..)]` requires a JavaScript property name string, \
         e.g. `#[js_export(tag = \"kind\")]`",
    )?;
    if slot.is_some() {
        return Err(syn::Error::new(
            lit.span(),
            "duplicate `tag` in `#[js_export(..)]`",
        ));
    }
    let value = lit.value();
    validate_js_tag_ident(&value, lit.span())?;
    *slot = Some((lit.span(), value));
    Ok(())
}

/// Field-level `#[js_export(..)]` / `#[js(..)]` options including optional explicit callback
/// parameter names (`arg = ".."` / `args(..)`).
#[derive(Default)]
pub(super) struct FieldExportOpts {
    pub(super) base: JsFieldOpts,
    pub(super) arg_names: Option<(Span, Vec<String>)>,
}

impl FieldExportOpts {
    pub(super) fn is_empty(&self) -> bool {
        self.base.is_empty() && self.arg_names.is_none()
    }
}

/// Returns a targeted diagnostic when a member-only `#[js_export]` key is placed on a top-level
/// `fn`, `struct`, `enum`, or `impl` item.
fn reject_top_level_member_only_key(key: &Ident) -> Option<syn::Error> {
    let msg = match key.to_string().as_str() {
        "rename" => {
            "`rename` can only be used on fields of a `#[js_export]` struct or enum \
             (use `name = \"..\"` on functions or `impl` blocks)"
        }
        "getter" => "`getter` can only be used on methods inside a `#[js_export] impl` block",
        "setter" => "`setter` can only be used on methods inside a `#[js_export] impl` block",
        "skip" => {
            "`skip` can only be used on methods inside a `#[js_export] impl` block or \
             fields of a `#[js_export]` struct/enum"
        }
        "skip_serializing_if_none" => {
            "`skip_serializing_if_none` can only be used on named fields of a \
             `#[js_export]` struct or enum"
        }
        "arg" | "args" => {
            "`arg` / `args` can only be used on callback fields of a `#[js_export]` struct or enum"
        }
        _ => return None,
    };
    Some(syn::Error::new(key.span(), msg))
}

fn unknown_export_arg_err(key: &Ident, expected: &str) -> syn::Error {
    syn::Error::new(
        key.span(),
        format!("unknown `#[js_export]` argument `{key}`; expected {expected}"),
    )
}

// ---------------------------------------------------------------------------------------------
// Position-specific parsers
// ---------------------------------------------------------------------------------------------

/// Parses and validates `#[js_export(..)]` attributes on a free `fn` or `async fn`.
pub(super) fn parse_fn_export_spec(attr: TokenStream, is_async: bool) -> syn::Result<FnExportSpec> {
    let parser = |input: ParseStream<'_>| -> syn::Result<FnExportSpec> {
        let mut name = None;
        let mut default = None;
        let mut raw = None;
        let mut unchecked = None;
        let mut client = None;
        let mut chunk = None;
        let mut rename_all = None;
        let mut crate_path = None;

        parse_export_entries(input, |input| {
            if let Some((span, path)) = try_parse_crate_attr(input, "js_export")? {
                return set_once(&mut crate_path, span, path, "crate", "js_export");
            }
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "name" => parse_name_attr(&mut name, key.span(), input, validate_js_export_ident),
                "default" => {
                    reject_flag_value(key.span(), input, "default", Some("js_export"))?;
                    set_once(&mut default, key.span(), key.span(), "default", "js_export")
                }
                "raw" => {
                    reject_flag_value(key.span(), input, "raw", Some("js_export"))?;
                    if is_async {
                        return Err(syn::Error::new(
                            key.span(),
                            "`#[js_export(raw)]` cannot be used on `async fn`",
                        ));
                    }
                    set_once(&mut raw, key.span(), key.span(), "raw", "js_export")
                }
                "unchecked" => {
                    reject_flag_value(key.span(), input, "unchecked", Some("js_export"))?;
                    set_once(
                        &mut unchecked,
                        key.span(),
                        key.span(),
                        "unchecked",
                        "js_export",
                    )
                }
                "client" => {
                    reject_flag_value(key.span(), input, "client", Some("js_export"))?;
                    set_once(&mut client, key.span(), key.span(), "client", "js_export")
                }
                "chunk" => parse_chunk_attr(&mut chunk, key.span(), input),
                "rename_all" => parse_rename_all_attr(
                    &mut rename_all,
                    key.span(),
                    input,
                    "duplicate `rename_all` in `#[js_export(..)]`",
                ),
                "tag" => Err(syn::Error::new(
                    key.span(),
                    "`tag` is only supported on `#[js_export]` enums",
                )),
                _ => {
                    if let Some(err) = reject_top_level_member_only_key(&key) {
                        return Err(err);
                    }
                    let expected = if is_async {
                        "`name = \"..\"`, `default`, `unchecked`, `client`, `chunk = \"..\"`, \
                         `rename_all = \"..\"`, or `crate = <path>`"
                    } else {
                        "`name = \"..\"`, `default`, `raw`, `unchecked`, `client`, `chunk = \"..\"`, \
                         `rename_all = \"..\"`, or `crate = <path>`"
                    };
                    Err(unknown_export_arg_err(&key, expected))
                }
            }
        })?;

        let kind = if is_async {
            let section = ExportSection::from_parts_with_client(
                true,
                unchecked.is_some(),
                client.is_some(),
                chunk,
            )
            .expect("marshaled async export always produces an ExportSection");
            FnExportKind::Async { section }
        } else if raw.is_some() {
            if let Some(unchecked_span) = unchecked {
                return Err(syn::Error::new(
                    unchecked_span,
                    "`#[js_export(unchecked)]` cannot be combined with `raw`",
                ));
            }
            FnExportKind::Raw {
                chunk,
                client: client.is_some(),
            }
        } else {
            let section = ExportSection::from_parts_with_client(
                true,
                unchecked.is_some(),
                client.is_some(),
                chunk,
            )
            .expect("marshaled sync export always produces an ExportSection");
            FnExportKind::Sync { section }
        };

        let is_raw = matches!(kind, FnExportKind::Raw { .. });
        let naming = match (name, rename_all) {
            (Some(_), Some((rename_span, _))) => {
                return Err(syn::Error::new(
                    rename_span,
                    "`rename_all` cannot be combined with explicit `name` on a free function",
                ));
            }
            (Some(name), None) => FnExportNaming::Explicit(name),
            (None, Some((_, rule))) => FnExportNaming::RenameAll(rule),
            (None, None) if is_raw => FnExportNaming::RenameAll(RenameRule::None),
            (None, None) => FnExportNaming::RenameAll(RenameRule::CamelCase),
        };

        Ok(FnExportSpec {
            naming,
            is_default: default.is_some(),
            kind,
            crate_path,
        })
    };
    parser.parse2(attr)
}

impl Parse for StructExportSpec {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut name = None;
        let mut rename_all = None;
        let mut crate_path = None;

        parse_export_entries(input, |input| {
            if let Some((span, path)) = try_parse_crate_attr(input, "js_export")? {
                return set_once(&mut crate_path, span, path, "crate", "js_export");
            }
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "name" => parse_name_attr(&mut name, key.span(), input, validate_js_export_ident),
                "rename_all" => parse_rename_all_attr(
                    &mut rename_all,
                    key.span(),
                    input,
                    "duplicate `rename_all` in `#[js_export(..)]`",
                ),
                "default" => Err(syn::Error::new(
                    key.span(),
                    "`default` is only supported on functions and `impl` blocks",
                )),
                "raw" => Err(syn::Error::new(
                    key.span(),
                    "`#[js_export(raw)]` cannot be used on `struct` definitions",
                )),
                "unchecked" => Err(syn::Error::new(
                    key.span(),
                    "`#[js_export(unchecked)]` cannot be used on `struct` definitions \
                     (place `unchecked` on exported functions or `impl` blocks instead)",
                )),
                "chunk" => Err(syn::Error::new(
                    key.span(),
                    "`chunk` is not supported on `#[js_export]` structs (place `chunk` on the \
                     `impl` or exported function instead)",
                )),
                "client" => Err(syn::Error::new(
                    key.span(),
                    "`client` is not supported on `#[js_export]` structs (place `client` on the \
                     `impl` or exported function instead)",
                )),
                "tag" => Err(syn::Error::new(
                    key.span(),
                    "`tag` is only supported on `#[js_export]` enums",
                )),
                _ => {
                    if let Some(err) = reject_top_level_member_only_key(&key) {
                        return Err(err);
                    }
                    Err(unknown_export_arg_err(
                        &key,
                        "`name = \"..\"`, `rename_all = \"..\"`, or `crate = <path>`",
                    ))
                }
            }
        })?;

        Ok(Self {
            name,
            rename_all,
            crate_path,
        })
    }
}

impl Parse for EnumExportSpec {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut name = None;
        let mut rename_all = None;
        let mut tag = None;
        let mut crate_path = None;

        parse_export_entries(input, |input| {
            if let Some((span, path)) = try_parse_crate_attr(input, "js_export")? {
                return set_once(&mut crate_path, span, path, "crate", "js_export");
            }
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "name" => parse_name_attr(&mut name, key.span(), input, validate_js_export_ident),
                "rename_all" => parse_rename_all_attr(
                    &mut rename_all,
                    key.span(),
                    input,
                    "duplicate `rename_all` in `#[js_export(..)]`",
                ),
                "tag" => parse_tag_attr(&mut tag, key.span(), input),
                "default" => Err(syn::Error::new(
                    key.span(),
                    "`default` is only supported on functions and `impl` blocks",
                )),
                "raw" => Err(syn::Error::new(
                    key.span(),
                    "`#[js_export(raw)]` cannot be used on `enum` definitions",
                )),
                "unchecked" => Err(syn::Error::new(
                    key.span(),
                    "`#[js_export(unchecked)]` cannot be used on `enum` definitions \
                     (place `unchecked` on exported functions or `impl` blocks instead)",
                )),
                "chunk" => Err(syn::Error::new(
                    key.span(),
                    "`chunk` is not supported on `#[js_export]` enums",
                )),
                "client" => Err(syn::Error::new(
                    key.span(),
                    "`client` is not supported on `#[js_export]` enums",
                )),
                _ => {
                    if let Some(err) = reject_top_level_member_only_key(&key) {
                        return Err(err);
                    }
                    Err(unknown_export_arg_err(
                        &key,
                        "`name = \"..\"`, `rename_all = \"..\"`, `tag = \"..\"`, or \
                         `crate = <path>`",
                    ))
                }
            }
        })?;

        Ok(Self {
            name,
            rename_all,
            tag,
            crate_path,
        })
    }
}

impl Parse for ImplExportSpec {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut name = None;
        let mut default = None;
        let mut unchecked = None;
        let mut client = None;
        let mut chunk = None;
        let mut rename_all = None;
        let mut crate_path = None;

        parse_export_entries(input, |input| {
            if let Some((span, path)) = try_parse_crate_attr(input, "js_export")? {
                return set_once(&mut crate_path, span, path, "crate", "js_export");
            }
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "name" => parse_name_attr(&mut name, key.span(), input, validate_js_export_ident),
                "default" => {
                    reject_flag_value(key.span(), input, "default", Some("js_export"))?;
                    set_once(&mut default, key.span(), key.span(), "default", "js_export")
                }
                "unchecked" => {
                    reject_flag_value(key.span(), input, "unchecked", Some("js_export"))?;
                    set_once(
                        &mut unchecked,
                        key.span(),
                        key.span(),
                        "unchecked",
                        "js_export",
                    )
                }
                "client" => {
                    reject_flag_value(key.span(), input, "client", Some("js_export"))?;
                    set_once(&mut client, key.span(), key.span(), "client", "js_export")
                }
                "chunk" => parse_chunk_attr(&mut chunk, key.span(), input),
                "rename_all" => parse_rename_all_attr(
                    &mut rename_all,
                    key.span(),
                    input,
                    "duplicate `rename_all` in `#[js_export(..)]`",
                ),
                "raw" => Err(syn::Error::new(
                    key.span(),
                    "`#[js_export(raw)]` cannot be used on `impl` blocks",
                )),
                "tag" => Err(syn::Error::new(
                    key.span(),
                    "`tag` is only supported on `#[js_export]` enums",
                )),
                _ => {
                    if let Some(err) = reject_top_level_member_only_key(&key) {
                        return Err(err);
                    }
                    Err(unknown_export_arg_err(
                        &key,
                        "`name = \"..\"`, `default`, `unchecked`, `client`, `chunk = \"..\"`, \
                         `rename_all = \"..\"`, or `crate = <path>`",
                    ))
                }
            }
        })?;

        let section = ExportSection::from_parts_with_client(
            true,
            unchecked.is_some(),
            client.is_some(),
            chunk,
        )
        .expect("marshaled impl export always produces an ExportSection");

        Ok(Self {
            name,
            is_default: default.is_some(),
            rename_all: rename_all.map_or(RenameRule::CamelCase, |(_, rule)| rule),
            section,
            crate_path,
        })
    }
}

impl Parse for MethodExportAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut name = None;
        let mut skip = None;
        let mut unchecked = None;
        let mut accessor: Option<MethodAccessor> = None;

        parse_export_entries(input, |input| {
            if input.peek(Token![crate]) {
                let kw: Token![crate] = input.parse()?;
                return Err(syn::Error::new(
                    kw.span,
                    "`crate` must be placed on the `#[js_export] impl` block rather than an \
                     individual method",
                ));
            }
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "name" => parse_name_attr(&mut name, key.span(), input, validate_js_method_ident),
                "skip" => {
                    reject_flag_value(key.span(), input, "skip", Some("js_export"))?;
                    set_once(&mut skip, key.span(), key.span(), "skip", "js_export")
                }
                "unchecked" => {
                    reject_flag_value(key.span(), input, "unchecked", Some("js_export"))?;
                    set_once(
                        &mut unchecked,
                        key.span(),
                        key.span(),
                        "unchecked",
                        "js_export",
                    )
                }
                "getter" => {
                    reject_flag_value(key.span(), input, "getter", Some("js_export"))?;
                    match accessor {
                        Some(MethodAccessor::Getter) => Err(syn::Error::new(
                            key.span(),
                            "duplicate `getter` in `#[js_export(..)]`",
                        )),
                        Some(MethodAccessor::Setter) => Err(syn::Error::new(
                            key.span(),
                            "`getter` and `setter` cannot be combined in `#[js_export(..)]`",
                        )),
                        None => {
                            accessor = Some(MethodAccessor::Getter);
                            Ok(())
                        }
                    }
                }
                "setter" => {
                    reject_flag_value(key.span(), input, "setter", Some("js_export"))?;
                    match accessor {
                        Some(MethodAccessor::Setter) => Err(syn::Error::new(
                            key.span(),
                            "duplicate `setter` in `#[js_export(..)]`",
                        )),
                        Some(MethodAccessor::Getter) => Err(syn::Error::new(
                            key.span(),
                            "`getter` and `setter` cannot be combined in `#[js_export(..)]`",
                        )),
                        None => {
                            accessor = Some(MethodAccessor::Setter);
                            Ok(())
                        }
                    }
                }
                "default" => Err(syn::Error::new(
                    key.span(),
                    "`default` must be placed on the `#[js_export] impl` block rather than an \
                     individual method",
                )),
                "raw" => Err(syn::Error::new(
                    key.span(),
                    "`raw` is not supported on methods inside `#[js_export] impl`",
                )),
                "chunk" => Err(syn::Error::new(
                    key.span(),
                    "`chunk` is not supported on methods inside `#[js_export] impl`",
                )),
                "client" => Err(syn::Error::new(
                    key.span(),
                    "`client` must be placed on the `#[js_export] impl` block rather than an \
                     individual method",
                )),
                "rename_all" => Err(syn::Error::new(
                    key.span(),
                    "`rename_all` must be placed on the `#[js_export] impl` block rather \
                     than an individual method",
                )),
                "tag" => Err(syn::Error::new(
                    key.span(),
                    "`tag` is only supported on `#[js_export]` enums",
                )),
                "rename" => Err(syn::Error::new(
                    key.span(),
                    "`rename` is for struct/enum fields; use `#[js_export(name = \"..\")]` \
                     on methods",
                )),
                "skip_serializing_if_none" => Err(syn::Error::new(
                    key.span(),
                    "`skip_serializing_if_none` is only supported on struct/enum fields",
                )),
                _ => Err(unknown_export_arg_err(
                    &key,
                    "`name = \"..\"`, `getter`, `setter`, `skip`, or `unchecked`",
                )),
            }
        })?;

        if let Some(skip_span) = skip {
            if name.is_some() {
                return Err(syn::Error::new(
                    skip_span,
                    "`skip` cannot be combined with `name` in `#[js_export(..)]`",
                ));
            }
            if accessor.is_some() {
                return Err(syn::Error::new(
                    skip_span,
                    "`skip` cannot be combined with `getter` or `setter` in `#[js_export(..)]`",
                ));
            }
            if unchecked.is_some() {
                return Err(syn::Error::new(
                    skip_span,
                    "`skip` cannot be combined with `unchecked` in `#[js_export(..)]`",
                ));
            }
            return Ok(Self::Skip);
        }

        Ok(Self::Export(MethodExportSpec {
            name,
            accessor,
            unchecked: unchecked.is_some(),
        }))
    }
}

/// Parses a field-level `#[js_export(..)]` attribute into [`FieldExportOpts`].
pub(super) fn parse_field_export_attr(attr: &Attribute) -> syn::Result<FieldExportOpts> {
    attr.parse_args_with(|input: ParseStream<'_>| {
        let mut out = FieldExportOpts::default();
        parse_export_entries(input, |input| {
            if input.peek(Token![crate]) {
                let kw: Token![crate] = input.parse()?;
                return Err(syn::Error::new(
                    kw.span,
                    "only `rename = \"..\"`, `skip`, `default`, `skip_serializing_if_none`, \
                     `arg = \"..\"`, and `args(..)` are supported on struct/enum field \
                     `#[js_export(..)]`",
                ));
            }
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "rename" => parse_rename_attr(
                    &mut out.base.rename,
                    key.span(),
                    input,
                    "duplicate `rename` in field `#[js_export(..)]`",
                    validate_js_field_ident,
                ),
                "skip" => {
                    reject_flag_value(key.span(), input, "skip", Some("js_export"))?;
                    out.base.mode.set_skip(key.span(), "js_export")
                }
                "default" => {
                    reject_flag_value(key.span(), input, "default", Some("js_export"))?;
                    out.base.mode.set_default(key.span(), "js_export")
                }
                "skip_serializing_if_none" => {
                    reject_flag_value(
                        key.span(),
                        input,
                        "skip_serializing_if_none",
                        Some("js_export"),
                    )?;
                    out.base.mode.set_skip_if_none(key.span(), "js_export")
                }
                "arg" => {
                    parse_callback_arg_attr(&mut out.arg_names, key.span(), input, "js_export")
                }
                "args" => {
                    parse_callback_args_attr(&mut out.arg_names, key.span(), input, "js_export")
                }
                "name" => Err(syn::Error::new(
                    key.span(),
                    "use `#[js_export(rename = \"..\")]` on struct/enum fields",
                )),
                "raw" | "unchecked" | "chunk" | "rename_all" | "tag" | "getter" | "setter" => {
                    Err(syn::Error::new(
                        key.span(),
                        "only `rename = \"..\"`, `skip`, `default`, `skip_serializing_if_none`, \
                         `arg = \"..\"`, and `args(..)` are supported on struct/enum field \
                         `#[js_export(..)]`",
                    ))
                }
                _ => Err(unknown_export_arg_err(
                    &key,
                    "`rename = \"..\"`, `skip`, `default`, `skip_serializing_if_none`, \
                     `arg = \"..\"`, or `args(..)`",
                )),
            }
        })?;
        Ok(out)
    })
}

/// Parses a field-level `#[js(..)]` attribute on a `#[js_export]` struct/enum, recognizing both
/// shared codec options (`rename`, `skip`, `default`, `skip_serializing_if_none`) and `.d.ts`
/// callback parameter names (`arg = ".."`, `args(..)`).
///
/// Always strips `arg` / `args` from any retained `#[js(..)]` attribute so sibling
/// `#[derive(ToJs, FromJs)]` derives never see `.d.ts`-only callback parameter entries.
pub(super) fn parse_field_js_attr_for_export(
    attr: &Attribute,
    keep_js_attrs: bool,
) -> syn::Result<(FieldExportOpts, Option<Attribute>)> {
    let syn::Meta::List(list) = &attr.meta else {
        return Ok((FieldExportOpts::default(), Some(attr.clone())));
    };
    let entries = split_top_level_commas(list.tokens.clone());
    let mut out = FieldExportOpts::default();
    let mut kept_entries: Vec<TokenStream> = Vec::new();
    let mut stripped_any = false;

    for entry_ts in entries {
        if entry_ts.is_empty() {
            continue;
        }
        let is_arg_entry = (|input: ParseStream<'_>| -> syn::Result<bool> {
            let fork = input.fork();
            if let Ok(key) = fork.parse::<Ident>() {
                let s = key.to_string();
                if s == "arg" {
                    let key: Ident = input.parse()?;
                    parse_callback_arg_attr(&mut out.arg_names, key.span(), input, "js")?;
                    if !input.is_empty() {
                        return Err(input.error("unexpected token after `arg` in `#[js(..)]`"));
                    }
                    return Ok(true);
                }
                if s == "args" {
                    let key: Ident = input.parse()?;
                    parse_callback_args_attr(&mut out.arg_names, key.span(), input, "js")?;
                    if !input.is_empty() {
                        return Err(input.error("unexpected token after `args` in `#[js(..)]`"));
                    }
                    return Ok(true);
                }
            }
            let _: TokenStream = input.parse()?;
            Ok(false)
        })
        .parse2(entry_ts.clone())?;

        if is_arg_entry {
            stripped_any = true;
            continue;
        }

        let sub_attr: Attribute = syn::parse_quote!(#[js(#entry_ts)]);
        let outcome = parse_one_js_field_attr(&sub_attr, &mut out.base, UnknownJsEntry::Preserve)?;
        if keep_js_attrs || outcome != AttrParseOutcome::RecognizedOnly {
            kept_entries.push(entry_ts);
        } else {
            stripped_any = true;
        }
    }

    if let Some((span, value)) = &out.base.rename {
        validate_js_field_ident(value, *span)?;
    }

    let retained = if kept_entries.is_empty() {
        if stripped_any {
            None
        } else {
            Some(attr.clone())
        }
    } else if !stripped_any {
        Some(attr.clone())
    } else {
        Some(syn::parse_quote!(#[js(#(#kept_entries),*)]))
    };

    Ok((out, retained))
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

fn validate_js_callback_param_ident(name: &str, span: Span) -> syn::Result<()> {
    if name.is_empty() {
        return Err(syn::Error::new(
            span,
            "callback parameter name in `arg` / `args` must not be empty",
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
    if !is_valid_js_param_ident(name) {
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

fn parse_callback_arg_attr(
    slot: &mut Option<(Span, Vec<String>)>,
    key_span: Span,
    input: ParseStream<'_>,
    attr_name: &str,
) -> syn::Result<()> {
    let lit = parse_required_str(
        key_span,
        input,
        &format!(
            "`arg` in `#[{attr_name}(..)]` requires a JavaScript parameter name string, \
             e.g. `#[{attr_name}(arg = \"next\")]`"
        ),
    )?;
    if slot.is_some() {
        return Err(syn::Error::new(
            lit.span(),
            format!(
                "duplicate callback parameter names: specify either `arg = \"..\"` or `args(..)` \
                 once in `#[{attr_name}(..)]`"
            ),
        ));
    }
    let value = lit.value();
    validate_js_callback_param_ident(&value, lit.span())?;
    *slot = Some((lit.span(), vec![value]));
    Ok(())
}

fn parse_callback_args_attr(
    slot: &mut Option<(Span, Vec<String>)>,
    key_span: Span,
    input: ParseStream<'_>,
    attr_name: &str,
) -> syn::Result<()> {
    if input.peek(Token![=]) {
        return Err(syn::Error::new(
            key_span,
            format!(
                "use `#[{attr_name}(args(\"a\", \"b\"))]` with parentheses, or \
                 `#[{attr_name}(arg = \"a\")]` for a single parameter"
            ),
        ));
    }
    if !input.peek(syn::token::Paren) {
        return Err(syn::Error::new(
            key_span,
            format!(
                "`args` in `#[{attr_name}(..)]` requires a parenthesized list of parameter names, \
                 e.g. `#[{attr_name}(args(\"min\", \"max\"))]`"
            ),
        ));
    }
    let content;
    let paren = syn::parenthesized!(content in input);
    if slot.is_some() {
        return Err(syn::Error::new(
            paren.span.join(),
            format!(
                "duplicate callback parameter names: specify either `arg = \"..\"` or `args(..)` \
                 once in `#[{attr_name}(..)]`"
            ),
        ));
    }
    let mut names = Vec::new();
    let mut seen = BTreeSet::new();
    while !content.is_empty() {
        let lit: LitStr = content.parse()?;
        let value = lit.value();
        validate_js_callback_param_ident(&value, lit.span())?;
        if !seen.insert(value.clone()) {
            return Err(syn::Error::new(
                lit.span(),
                format!("duplicate callback parameter name `{value}` in `args(..)`"),
            ));
        }
        names.push(value);
        if content.is_empty() {
            break;
        }
        content.parse::<Token![,]>()?;
    }
    *slot = Some((paren.span.join(), names));
    Ok(())
}

/// Extracts the JS callback argument arity from a field's Rust type (unwrapping `Option<...>`).
///
/// Recognizes `JsCallback<Args, Ret>`, `JsFn<Args, Ret>`, `DisposableCallback<Args, Ret>`, and
/// `Callback<T>` (bare or path-qualified).
fn callback_field_arity(ty: &Type) -> Option<usize> {
    let inner = extract_option_inner(ty).unwrap_or(ty);
    let Type::Path(type_path) = unwrap_type_parens(inner) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let last = type_path.path.segments.last()?;
    let ident = last.ident.to_string();
    match ident.as_str() {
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
        "Callback" => match &last.arguments {
            PathArguments::None => Some(0),
            PathArguments::AngleBracketed(args) if args.args.len() == 1 => {
                match args.args.first()? {
                    GenericArgument::Type(arg_ty) => Some(match unwrap_type_parens(arg_ty) {
                        Type::Tuple(tuple) => tuple.elems.len(),
                        _ => 1,
                    }),
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    }
}

/// Validates that `arg` / `args` is attached to a callback field and that its parameter-name count
/// matches the callback's argument arity.
pub(super) fn validate_callback_field_arg_names(
    field_ty: &Type,
    arg_names: &[String],
    span: Span,
) -> syn::Result<()> {
    let Some(expected) = callback_field_arity(field_ty) else {
        return Err(syn::Error::new(
            span,
            "`arg` / `args` can only be used on callback fields (`JsCallback`, `JsFn`, \
             `DisposableCallback`, or `Option<...>`)",
        ));
    };
    let actual = arg_names.len();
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

/// Parses a variant-level `#[js_export(..)]` attribute into [`JsVariantOpts`].
pub(super) fn parse_variant_export_attr(
    attr: &Attribute,
    fields: &syn::Fields,
) -> syn::Result<JsVariantOpts> {
    attr.parse_args_with(|input: ParseStream<'_>| {
        let mut out = JsVariantOpts::default();
        parse_export_entries(input, |input| {
            if input.peek(Token![crate]) {
                let kw: Token![crate] = input.parse()?;
                return Err(syn::Error::new(
                    kw.span,
                    "only `rename = \"..\"` and `rename_all = \"..\"` are supported on enum \
                     variant `#[js_export(..)]`",
                ));
            }
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "rename" => {
                    parse_rename_attr(
                        &mut out.rename,
                        key.span(),
                        input,
                        "duplicate `rename` in variant `#[js_export(..)]`",
                        |_, _| Ok(()),
                    )?;
                    validate_js_variant_rename(fields, out.rename.as_ref())
                }
                "rename_all" => parse_rename_all_attr(
                    &mut out.rename_all,
                    key.span(),
                    input,
                    "duplicate `rename_all` in variant `#[js_export(..)]`",
                ),
                "name" => Err(syn::Error::new(
                    key.span(),
                    "use `#[js_export(rename = \"..\")]` on enum variants",
                )),
                "default"
                | "raw"
                | "unchecked"
                | "chunk"
                | "tag"
                | "getter"
                | "setter"
                | "skip"
                | "skip_serializing_if_none" => Err(syn::Error::new(
                    key.span(),
                    "only `rename = \"..\"` and `rename_all = \"..\"` are supported on enum \
                     variant `#[js_export(..)]`",
                )),
                _ => Err(unknown_export_arg_err(
                    &key,
                    "`rename = \"..\"` or `rename_all = \"..\"`",
                )),
            }
        })?;
        Ok(out)
    })
}

/// Whether `name` is a valid JavaScript object property key for a struct/enum field, permitting
/// `kebab-case` hyphens (automatically bracket-quoted by `jsast`).
pub(super) fn is_js_field_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_' || first == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '-'))
}

/// Validates that `name` is a legal JavaScript object property key for a struct/enum field.
pub(super) fn validate_js_field_ident(name: &str, span: Span) -> syn::Result<()> {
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
pub(super) fn validate_js_tag_ident(name: &str, span: Span) -> syn::Result<()> {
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
pub(super) fn validate_js_export_ident(name: &str, span: Span) -> syn::Result<()> {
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
pub(super) fn validate_js_method_ident(name: &str, span: Span) -> syn::Result<()> {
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

#[cfg(test)]
mod tests {
    use proc_macro2::TokenStream;

    use super::super::expand_export;

    fn expand_str(attr: &str, item: &str) -> Result<String, String> {
        let attr_ts: TokenStream = attr.parse().expect("attr tokens parse");
        let item_ts: TokenStream = item.parse().expect("item tokens parse");
        expand_export(attr_ts, item_ts)
            .map(|tokens| tokens.to_string())
            .map_err(|err| err.to_string())
    }

    #[test]
    fn struct_and_enum_crate_path_is_wired_and_checked_for_conflicts() {
        // Plain struct/enum without codec derives accepts `crate = ..` cleanly (used by
        // wrapper macros such as `mires-react`'s `#[component(export)]`) without emitting
        // an orphan `#[js(..)]` attribute.
        let plain_struct = expand_str(
            r#"rename_all = "camelCase", crate = ::my_mires"#,
            "pub struct Props { pub item_id: u32 }",
        )
        .expect("plain struct accepts crate path");
        assert!(!plain_struct.contains("# [js"), "{plain_struct}");
        syn::parse_file(&plain_struct).expect("valid Rust");

        let plain_enum = expand_str(
            r#"tag = "kind", crate = ::my_mires"#,
            "pub enum Status { Ready, Busy { retry_ms: u32 } }",
        )
        .expect("plain enum accepts crate path");
        assert!(!plain_enum.contains("# [js"), "{plain_enum}");
        syn::parse_file(&plain_enum).expect("valid Rust");

        // With `#[derive(ToJs, FromJs)]`, `crate = ..` on `#[js_export]` is forwarded as
        // `#[js(crate = ..)]` so the codec derives target the same support crate.
        let derived_struct = expand_str(
            "crate = my_mires",
            r#"
            #[derive(ToJs, FromJs)]
            pub struct Order { pub qty: u32 }
            "#,
        )
        .expect("derived struct forwards crate path");
        assert!(
            derived_struct.contains("# [js (crate = my_mires)]"),
            "{derived_struct}"
        );
        syn::parse_file(&derived_struct).expect("valid Rust");

        let derived_enum = expand_str(
            r#"tag = "kind", crate = ::reexport::mires"#,
            r#"
            #[derive(ToJs)]
            pub enum Event { Ping, Pong }
            "#,
        )
        .expect("derived enum forwards crate path");
        assert!(
            derived_enum.contains("# [js (crate = :: reexport :: mires)]"),
            "{derived_enum}"
        );
        syn::parse_file(&derived_enum).expect("valid Rust");

        // Matching `#[js_export(crate = ..)]` and `#[js(crate = ..)]` does not duplicate `#[js]`.
        let matching = expand_str(
            "crate = my_mires",
            r#"
            #[derive(ToJs)]
            #[js(crate = my_mires)]
            pub struct SameCrate { pub x: i32 }
            "#,
        )
        .expect("matching crate paths succeed");
        assert_eq!(
            matching.matches("crate = my_mires").count(),
            1,
            "{matching}"
        );

        // Conflicting `crate` paths between `#[js_export]` and `#[js]` are rejected on both
        // structs and enums.
        for item in [
            r#"#[derive(ToJs)] #[js(crate = other_mires)] pub struct BadStruct { pub x: i32 }"#,
            r#"#[js(crate = other_mires)] pub struct BadPlainStruct { pub x: i32 }"#,
            r#"#[derive(ToJs)] #[js(crate = other_mires)] pub enum BadEnum { A }"#,
            r#"#[js(crate = other_mires)] pub enum BadPlainEnum { A }"#,
        ] {
            let err = expand_str("crate = my_mires", item).unwrap_err();
            assert!(
                err.contains("conflicting `crate` between `#[js_export]` and `#[js]`"),
                "{item}: {err}"
            );
        }
    }

    #[test]
    fn position_specific_parsers_scope_unknown_arg_hints_and_reject_misplaced_crate() {
        // Unknown arguments list only options legal for the item/member position.
        for (attr, item, must_include, must_exclude) in [
            (
                "bogus",
                "pub fn f() {}",
                &["`raw`", "`default`", "`chunk = \"..\"`"][..],
                &["`tag = \"..\"`", "`getter`", "`skip`"][..],
            ),
            (
                "bogus",
                "pub async fn f() {}",
                &["`default`", "`unchecked`", "`chunk = \"..\"`"][..],
                &["`raw`", "`tag = \"..\"`", "`getter`"][..],
            ),
            (
                "bogus",
                "pub struct S { pub x: i32 }",
                &[
                    "`name = \"..\"`",
                    "`rename_all = \"..\"`",
                    "`crate = <path>`",
                ][..],
                &["`default`", "`raw`", "`chunk = \"..\"`", "`tag = \"..\"`"][..],
            ),
            (
                "bogus",
                "pub enum E { A }",
                &["`name = \"..\"`", "`tag = \"..\"`", "`crate = <path>`"][..],
                &["`default`", "`raw`", "`chunk = \"..\"`", "`getter`"][..],
            ),
            (
                "bogus",
                "impl S {}",
                &["`default`", "`unchecked`", "`chunk = \"..\"`"][..],
                &["`raw`", "`tag = \"..\"`", "`getter`"][..],
            ),
            (
                "",
                "impl S { #[js_export(bogus)] pub fn f(&self) {} }",
                &["`getter`", "`setter`", "`skip`", "`unchecked`"][..],
                &["`raw`", "`chunk = \"..\"`", "`crate = <path>`"][..],
            ),
            (
                "",
                "pub struct S { #[js_export(bogus)] pub x: i32 }",
                &[
                    "`rename = \"..\"`",
                    "`skip`",
                    "`default`",
                    "`skip_serializing_if_none`",
                ][..],
                &["`getter`", "`chunk = \"..\"`", "`crate = <path>`"][..],
            ),
            (
                "",
                "pub enum E { #[js_export(bogus)] A }",
                &["`rename = \"..\"`", "`rename_all = \"..\"`"][..],
                &["`default`", "`skip`", "`tag = \"..\"`"][..],
            ),
        ] {
            let err = expand_str(attr, item).unwrap_err();
            assert!(
                err.contains("unknown `#[js_export]` argument `bogus`"),
                "{item}: {err}"
            );
            for inc in must_include {
                assert!(err.contains(inc), "expected `{inc}` in `{err}`");
            }
            for exc in must_exclude {
                assert!(!err.contains(exc), "unexpected `{exc}` in `{err}`");
            }
        }

        // Misplaced `crate = ..` on methods, fields, and variants gets a targeted error instead of
        // a generic keyword parse failure.
        let method_crate = expand_str(
            "",
            "impl S { #[js_export(crate = foo)] pub fn f(&self) {} }",
        )
        .unwrap_err();
        assert!(
            method_crate.contains("`crate` must be placed on the `#[js_export] impl` block"),
            "{method_crate}"
        );
        let field_crate =
            expand_str("", "pub struct S { #[js_export(crate = foo)] pub x: i32 }").unwrap_err();
        assert!(
            field_crate.contains("supported on struct/enum field"),
            "{field_crate}"
        );
        let variant_crate =
            expand_str("", "pub enum E { #[js_export(crate = foo)] A }").unwrap_err();
        assert!(
            variant_crate.contains("supported on enum variant"),
            "{variant_crate}"
        );

        // `skip` combined with `unchecked` on a method is rejected cleanly.
        let skip_unchecked = expand_str(
            "",
            "impl S { #[js_export(skip, unchecked)] pub fn f(&self) {} }",
        )
        .unwrap_err();
        assert!(
            skip_unchecked.contains("`skip` cannot be combined with `unchecked`"),
            "{skip_unchecked}"
        );
    }
}
