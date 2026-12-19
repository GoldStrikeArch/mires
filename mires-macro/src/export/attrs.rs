//! Attribute parsing, validation, and identifier checks for `#[js_export]` items and members.

use mires_marker_abi::export::{is_js_reserved_word, ChunkName, ExportSection, RenameRule};
use proc_macro2::Span;
use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    Attribute, Ident, Path, Token,
};

use crate::attr_common::{
    parse_rename_rule, parse_required_str, reject_flag_value, set_once, try_parse_crate_attr,
    JsFieldOpts, JsVariantOpts,
};
use crate::is_js_ident;

/// Raw parsed arguments from top-level `#[js_export(..)]` before per-item validation.
pub(super) struct RawExportAttr {
    pub(super) name: Option<String>,
    pub(super) default: Option<Span>,
    pub(super) raw: Option<Span>,
    pub(super) unchecked: Option<Span>,
    pub(super) crate_path: Option<Path>,
    pub(super) chunk: Option<(Span, ChunkName)>,
    pub(super) rename_all: Option<(Span, RenameRule)>,
    pub(super) tag: Option<(Span, String)>,
}

/// Naming policy for an exported free function (`name` and `rename_all` are mutually exclusive).
pub(super) enum FnExportNaming {
    RustIdent,
    Explicit(String),
    RenameAll(RenameRule),
}

/// Validated sync/async ABI mode for an exported free function (`raw` is unrepresentable on async).
pub(super) enum FnExportKind {
    Sync {
        section: Option<ExportSection>,
        raw: bool,
    },
    Async {
        section: ExportSection,
    },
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
}

/// Validated specification for `#[js_export]` on an `enum`.
pub(super) struct EnumExportSpec {
    pub(super) name: Option<String>,
    pub(super) rename_all: Option<(Span, RenameRule)>,
    pub(super) tag: Option<(Span, String)>,
}

/// Validated specification for `#[js_export]` on an inherent `impl` class block.
pub(super) struct ImplExportSpec {
    pub(super) name: Option<String>,
    pub(super) is_default: bool,
    pub(super) rename_all: Option<RenameRule>,
    pub(super) section: ExportSection,
    pub(super) crate_path: Option<Path>,
}

impl RawExportAttr {
    pub(super) fn into_fn_spec(self, is_async: bool) -> syn::Result<FnExportSpec> {
        if let Some((tag_span, _)) = self.tag {
            return Err(syn::Error::new(
                tag_span,
                "`tag` is only supported on `#[js_export]` enums",
            ));
        }
        let kind = if is_async {
            if let Some(raw_span) = self.raw {
                return Err(syn::Error::new(
                    raw_span,
                    "`#[js_export(raw)]` cannot be used on `async fn`",
                ));
            }
            let section = ExportSection::from_parts_checked(
                true,
                self.unchecked.is_some(),
                self.chunk.map(|(_, name)| name),
            )
            .expect("marshaled export always produces an ExportSection");
            FnExportKind::Async { section }
        } else {
            let raw = self.raw.is_some();
            if raw {
                if let Some(unchecked_span) = self.unchecked {
                    return Err(syn::Error::new(
                        unchecked_span,
                        "`#[js_export(unchecked)]` cannot be combined with `raw`",
                    ));
                }
            }
            let section = ExportSection::from_parts_checked(
                !raw,
                self.unchecked.is_some(),
                self.chunk.map(|(_, name)| name),
            );
            FnExportKind::Sync { section, raw }
        };
        let is_raw = matches!(kind, FnExportKind::Sync { raw: true, .. });
        let naming = match (self.name, self.rename_all) {
            (Some(_), Some((rename_span, _))) => {
                return Err(syn::Error::new(
                    rename_span,
                    "`rename_all` cannot be combined with explicit `name` on a free function",
                ));
            }
            (Some(name), None) => FnExportNaming::Explicit(name),
            (None, Some((_, rule))) => FnExportNaming::RenameAll(rule),
            (None, None) if is_raw => FnExportNaming::RustIdent,
            (None, None) => FnExportNaming::RenameAll(RenameRule::CamelCase),
        };
        Ok(FnExportSpec {
            naming,
            is_default: self.default.is_some(),
            kind,
            crate_path: self.crate_path,
        })
    }

    pub(super) fn into_struct_spec(self) -> syn::Result<StructExportSpec> {
        if let Some(default_span) = self.default {
            return Err(syn::Error::new(
                default_span,
                "`default` is only supported on functions and `impl` blocks",
            ));
        }
        if let Some(raw_span) = self.raw {
            return Err(syn::Error::new(
                raw_span,
                "`#[js_export(raw)]` cannot be used on `struct` definitions",
            ));
        }
        if let Some(unchecked_span) = self.unchecked {
            return Err(syn::Error::new(
                unchecked_span,
                "`#[js_export(unchecked)]` cannot be used on `struct` definitions \
                 (place `unchecked` on exported functions or `impl` blocks instead)",
            ));
        }
        if let Some((chunk_span, _)) = self.chunk {
            return Err(syn::Error::new(
                chunk_span,
                "`chunk` is not supported on `#[js_export]` structs (place `chunk` on the `impl` or \
                 exported function instead)",
            ));
        }
        if let Some((tag_span, _)) = self.tag {
            return Err(syn::Error::new(
                tag_span,
                "`tag` is only supported on `#[js_export]` enums",
            ));
        }
        let _ = self.crate_path;
        Ok(StructExportSpec {
            name: self.name,
            rename_all: self.rename_all,
        })
    }

    pub(super) fn into_enum_spec(self) -> syn::Result<EnumExportSpec> {
        if let Some(default_span) = self.default {
            return Err(syn::Error::new(
                default_span,
                "`default` is only supported on functions and `impl` blocks",
            ));
        }
        if let Some(raw_span) = self.raw {
            return Err(syn::Error::new(
                raw_span,
                "`#[js_export(raw)]` cannot be used on `enum` definitions",
            ));
        }
        if let Some(unchecked_span) = self.unchecked {
            return Err(syn::Error::new(
                unchecked_span,
                "`#[js_export(unchecked)]` cannot be used on `enum` definitions \
                 (place `unchecked` on exported functions or `impl` blocks instead)",
            ));
        }
        if let Some((chunk_span, _)) = self.chunk {
            return Err(syn::Error::new(
                chunk_span,
                "`chunk` is not supported on `#[js_export]` enums",
            ));
        }
        let _ = self.crate_path;
        Ok(EnumExportSpec {
            name: self.name,
            rename_all: self.rename_all,
            tag: self.tag,
        })
    }

    pub(super) fn into_impl_spec(self) -> syn::Result<ImplExportSpec> {
        if let Some(raw_span) = self.raw {
            return Err(syn::Error::new(
                raw_span,
                "`#[js_export(raw)]` cannot be used on `impl` blocks",
            ));
        }
        if let Some((tag_span, _)) = self.tag {
            return Err(syn::Error::new(
                tag_span,
                "`tag` is only supported on `#[js_export]` enums",
            ));
        }
        let section = ExportSection::from_parts_checked(
            true,
            self.unchecked.is_some(),
            self.chunk.map(|(_, name)| name),
        )
        .expect("marshaled impl export always produces an ExportSection");
        Ok(ImplExportSpec {
            name: self.name,
            is_default: self.default.is_some(),
            rename_all: Some(
                self.rename_all
                    .map_or(RenameRule::CamelCase, |(_, rule)| rule),
            ),
            section,
            crate_path: self.crate_path,
        })
    }
}

/// One entry inside `#[js_export(..)]`.
pub(super) enum ExportEntry {
    Name(Span, String),
    Default(Span),
    Raw(Span),
    Unchecked(Span),
    Crate(Span, Path),
    Chunk(Span, String),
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
        if let Some((span, path)) = try_parse_crate_attr(input, "js_export")? {
            return Ok(Self::Crate(span, path));
        }

        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "name" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`name` in `#[js_export(..)]` requires a JavaScript identifier string, \
                     e.g. `#[js_export(name = \"myFunc\")]`",
                )?;
                Ok(Self::Name(lit.span(), lit.value()))
            }
            "default" => {
                reject_flag_value(key.span(), input, "default", Some("js_export"))?;
                Ok(Self::Default(key.span()))
            }
            "raw" => {
                reject_flag_value(key.span(), input, "raw", Some("js_export"))?;
                Ok(Self::Raw(key.span()))
            }
            "unchecked" => {
                reject_flag_value(key.span(), input, "unchecked", Some("js_export"))?;
                Ok(Self::Unchecked(key.span()))
            }
            "chunk" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`chunk` in `#[js_export(..)]` requires a chunk name string, \
                     e.g. `#[js_export(chunk = \"counter\")]`",
                )?;
                Ok(Self::Chunk(lit.span(), lit.value()))
            }
            "rename_all" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`rename_all` in `#[js_export(..)]` requires a convention string, \
                     e.g. `#[js_export(rename_all = \"camelCase\")]`",
                )?;
                Ok(Self::RenameAll(lit.span(), lit.value()))
            }
            "rename" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`rename` in `#[js_export(..)]` requires a JavaScript property name string, \
                     e.g. `#[js_export(rename = \"onClick\")]`",
                )?;
                Ok(Self::Rename(lit.span(), lit.value()))
            }
            "tag" => {
                let lit = parse_required_str(
                    key.span(),
                    input,
                    "`tag` in `#[js_export(..)]` requires a JavaScript property name string, \
                     e.g. `#[js_export(tag = \"kind\")]`",
                )?;
                Ok(Self::Tag(lit.span(), lit.value()))
            }
            "getter" => {
                reject_flag_value(key.span(), input, "getter", Some("js_export"))?;
                Ok(Self::Getter(key.span()))
            }
            "setter" => {
                reject_flag_value(key.span(), input, "setter", Some("js_export"))?;
                Ok(Self::Setter(key.span()))
            }
            "skip" => {
                reject_flag_value(key.span(), input, "skip", Some("js_export"))?;
                Ok(Self::Skip(key.span()))
            }
            "skip_serializing_if_none" => {
                reject_flag_value(
                    key.span(),
                    input,
                    "skip_serializing_if_none",
                    Some("js_export"),
                )?;
                Ok(Self::SkipSerializingIfNone(key.span()))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[js_export]` argument `{other}`; expected `name = \"..\"`, \
                     `default`, `raw`, `unchecked`, `chunk = \"..\"`, `rename_all = \"..\"`, \
                     `rename = \"..\"`, `tag = \"..\"`, `getter`, `setter`, `skip`, \
                     `skip_serializing_if_none`, or `crate = <path>`"
                ),
            )),
        }
    }
}

impl Parse for RawExportAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut name = None;
        let mut default = None;
        let mut raw = None;
        let mut unchecked = None;
        let mut crate_path = None;
        let mut chunk_name: Option<(Span, ChunkName)> = None;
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
                    set_once(&mut default, span, span, "default", "js_export")?;
                }
                ExportEntry::Raw(span) => {
                    set_once(&mut raw, span, span, "raw", "js_export")?;
                }
                ExportEntry::Unchecked(span) => {
                    set_once(&mut unchecked, span, span, "unchecked", "js_export")?;
                }
                ExportEntry::Crate(span, path) => {
                    set_once(&mut crate_path, span, path, "crate", "js_export")?;
                }
                ExportEntry::Chunk(span, value) => {
                    if chunk_name.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `chunk` in `#[js_export(..)]`",
                        ));
                    }
                    let validated = ChunkName::parse(&value).map_err(|_| {
                        syn::Error::new(
                            span,
                            format!(
                                "`{value}` is not a valid chunk name: must be non-empty and \
                                 contain only ASCII alphanumerics, `_`, `-`, or `$`"
                            ),
                        )
                    })?;
                    chunk_name = Some((span, validated));
                }
                ExportEntry::RenameAll(span, value) => {
                    if rename_all.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_all` in `#[js_export(..)]`",
                        ));
                    }
                    rename_all = Some((span, parse_rename_rule(&value, span)?));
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

        let chunk = chunk_name;

        Ok(Self {
            name,
            default,
            raw,
            unchecked,
            crate_path,
            chunk,
            rename_all,
            tag,
        })
    }
}

/// Accessor kind declared by `#[js_export(getter)]` or `#[js_export(setter)]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum MethodAccessor {
    Getter,
    Setter,
}

/// Validated method-level `#[js_export(..)]` inside a `#[js_export] impl` block.
///
/// `Skip` is mutually exclusive with `name` and `getter`/`setter`, making illegal combinations
/// unrepresentable.
pub(super) enum MethodExportMode {
    /// `#[js_export(skip)]`: omit this `pub fn` from the exported JS class.
    Skip,
    /// Export this `pub fn` with optional explicit JS name, accessor kind, and `unchecked` flag.
    Export {
        name: Option<String>,
        accessor: Option<MethodAccessor>,
        unchecked: bool,
    },
}

impl Parse for MethodExportMode {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut name = None;
        let mut skip = None;
        let mut unchecked = None;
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
                ExportEntry::Unchecked(span) => {
                    set_once(&mut unchecked, span, span, "unchecked", "js_export")?;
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
        Ok(Self::Export {
            name,
            accessor: accessor.map(|(_, kind)| kind),
            unchecked: unchecked.is_some(),
        })
    }
}

/// Parses a field-level `#[js_export(..)]` attribute into [`JsFieldOpts`].
pub(super) fn parse_field_export_attr(attr: &Attribute) -> syn::Result<JsFieldOpts> {
    let entries = attr.parse_args_with(Punctuated::<ExportEntry, Token![,]>::parse_terminated)?;
    let mut out = JsFieldOpts::default();
    for entry in entries {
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
                out.mode.set_skip(span, "js_export")?;
            }
            ExportEntry::Default(span) => {
                out.mode.set_default(span, "js_export")?;
            }
            ExportEntry::SkipSerializingIfNone(span) => {
                out.mode.set_skip_if_none(span, "js_export")?;
            }
            ExportEntry::Name(span, _) => {
                return Err(syn::Error::new(
                    span,
                    "use `#[js_export(rename = \"..\")]` on struct/enum fields",
                ));
            }
            ExportEntry::Raw(span)
            | ExportEntry::Unchecked(span)
            | ExportEntry::Crate(span, _)
            | ExportEntry::Chunk(span, _)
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

/// Parses a variant-level `#[js_export(..)]` attribute into [`JsVariantOpts`].
pub(super) fn parse_variant_export_attr(attr: &Attribute) -> syn::Result<JsVariantOpts> {
    let entries = attr.parse_args_with(Punctuated::<ExportEntry, Token![,]>::parse_terminated)?;
    let mut out = JsVariantOpts::default();
    for entry in entries {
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
                out.rename_all = Some((span, parse_rename_rule(&value, span)?));
            }
            ExportEntry::Name(span, _) => {
                return Err(syn::Error::new(
                    span,
                    "use `#[js_export(rename = \"..\")]` on enum variants",
                ));
            }
            ExportEntry::Default(span)
            | ExportEntry::Raw(span)
            | ExportEntry::Unchecked(span)
            | ExportEntry::Crate(span, _)
            | ExportEntry::Chunk(span, _)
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

/// Validates an enum variant JS tag string (allows arbitrary non-empty strings like `"ping-pong"`).
pub(super) fn validate_js_variant_name(name: &str, span: Span) -> syn::Result<()> {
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
