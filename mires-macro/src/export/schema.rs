//! Struct and enum `#[js_export]` schema metadata emission and default-bound assertions.

use std::collections::BTreeSet;

use mires_marker_abi::export::{
    encode_export_schema, ExportFieldWire, ExportSchemaWire, ExportVariantFieldWire,
    ExportVariantWire, RenameRule, EXPORT_SCHEMA_CONST_NAME,
};
use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::{spanned::Spanned, Attribute, Fields, Generics, Ident, ItemEnum, ItemStruct, Type};

use crate::attr_common::{
    emit_schema_const, for_each_derive_ident, parse_one_js_field_attr, parse_one_js_variant_attr,
    strip_raw_ident, take_js_container_opts, AttrParseOutcome, JsFieldOpts, JsVariantOpts,
    UnknownJsEntry,
};

use super::attrs::{
    parse_field_export_attr, parse_variant_export_attr, validate_js_export_ident,
    validate_js_field_ident, EnumExportSpec, StructExportSpec,
};
use super::class::substitute_self_type;

/// Whether `attrs` includes a `#[derive(..)]` referencing `ToJs` or `FromJs`, in which case
/// field-level `#[js(..)]` attributes must stay on the emitted item for the derive expansion.
pub(super) fn has_js_codec_derive(attrs: &[Attribute]) -> bool {
    let mut found = false;
    for_each_derive_ident(attrs, |ident| {
        if ident == "ToJs" || ident == "FromJs" {
            found = true;
        }
    });
    found
}

/// Extracts variant-level `rename` / `rename_all` from `#[js_export(..)]` and `#[js(..)]`.
pub(super) fn take_variant_export_attr(
    attrs: &mut Vec<Attribute>,
    keep_js_attrs: bool,
) -> syn::Result<JsVariantOpts> {
    let mut out = JsVariantOpts::default();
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
            let parsed = parse_variant_export_attr(&attr)?;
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
            let mut here = JsVariantOpts::default();
            let outcome = parse_one_js_variant_attr(&attr, &mut here, UnknownJsEntry::Preserve)?;
            let strip = !keep_js_attrs && outcome == AttrParseOutcome::RecognizedOnly;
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

pub(super) fn merge_variant_attr(
    target: &mut JsVariantOpts,
    incoming: JsVariantOpts,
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

pub(super) fn merge_field_attr(
    target: &mut JsFieldOpts,
    incoming: JsFieldOpts,
    span: Span,
) -> syn::Result<()> {
    if let Some((rename_span, value)) = incoming.rename {
        if target.rename.is_some() {
            return Err(syn::Error::new(
                rename_span,
                "duplicate field rename: specify either `#[js_export(rename = \"..\")]` or \
                 `#[js(rename = \"..\")]`, not both",
            ));
        }
        target.rename = Some((rename_span, value));
    }
    target.mode.merge(incoming.mode, span)
}

/// Extracts `rename`, `skip`, `default`, and `skip_serializing_if_none` from a field's
/// `#[js_export(..)]` and `#[js(..)]` attributes. Always strips `#[js_export(..)]`; preserves
/// `#[js(..)]` when `keep_js_attrs` is set (or when the attribute also carries unrecognized items).
pub(super) fn take_field_export_attr(
    attrs: &mut Vec<Attribute>,
    keep_js_attrs: bool,
) -> syn::Result<JsFieldOpts> {
    let mut out = JsFieldOpts::default();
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
            let parsed = parse_field_export_attr(&attr)?;
            if parsed.is_empty() {
                return Err(syn::Error::new(
                    attr.span(),
                    "field `#[js_export(..)]` requires `rename = \"..\"`, `skip`, `default`, or \
                     `skip_serializing_if_none`",
                ));
            }
            merge_field_attr(&mut out, parsed, attr.span())?;
            continue;
        }
        if attr.path().is_ident("js") && matches!(attr.meta, syn::Meta::List(_)) {
            let mut here = JsFieldOpts::default();
            let outcome = parse_one_js_field_attr(&attr, &mut here, UnknownJsEntry::Preserve)?;
            if let Some((span, value)) = &here.rename {
                validate_js_field_ident(value, *span)?;
            }
            let strip = !keep_js_attrs && outcome == AttrParseOutcome::RecognizedOnly;
            merge_field_attr(&mut out, here, attr.span())?;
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
pub(super) struct FieldCollectCx<'a> {
    pub(super) rename_all: Option<RenameRule>,
    pub(super) enum_tag: Option<&'a str>,
    pub(super) keep_js_attrs: bool,
    pub(super) self_ty: &'a Type,
}

/// Processes field-level `#[js_export(..)]`, `#[js(..)]`, and `rename_all` across a struct or
/// variant field list, forwarding non-default [`ExportFieldWire`] entries to `push_field` and
/// collecting `Default`-checked field types.
pub(super) fn collect_export_fields(
    fields: &mut Fields,
    cx: &FieldCollectCx<'_>,
    mut push_field: impl FnMut(ExportFieldWire),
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
                let rust_name = strip_raw_ident(ident);
                let flags = fopts.flags();
                if flags.needs_default() {
                    default_check_tys.push(substitute_self_type(&field.ty, cx.self_ty));
                }
                if flags.is_skip() {
                    push_field(ExportFieldWire {
                        rust_field: rust_name,
                        js_name: None,
                        flags,
                    });
                    continue;
                }
                let (js_name, span) = match fopts.rename {
                    Some((span, custom)) => (custom, span),
                    None => match cx.rename_all {
                        Some(rule) => (rule.apply(&rust_name), ident.span()),
                        None => (rust_name.clone(), ident.span()),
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
                    push_field(ExportFieldWire {
                        rust_field: rust_name,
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
                if fopts.mode.skip_if_none() {
                    return Err(syn::Error::new(
                        field.span(),
                        "`skip_serializing_if_none` is only supported on named fields",
                    ));
                }
                let flags = fopts.flags();
                if !flags.is_empty() {
                    default_check_tys.push(substitute_self_type(&field.ty, cx.self_ty));
                    push_field(ExportFieldWire {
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

/// Emits the hidden inherent associated `__MIRES_EXPORT_SCHEMA` constant when `schema` is non-empty.
pub(super) fn emit_export_schema_const(
    ident: &Ident,
    generics: &Generics,
    schema: &ExportSchemaWire,
) -> TokenStream {
    if schema.is_empty() {
        return TokenStream::new();
    }
    let encoded_schema = encode_export_schema(schema);
    emit_schema_const(
        ident,
        generics,
        EXPORT_SCHEMA_CONST_NAME,
        "queried by rustc_codegen_mires for JS export schema",
        &encoded_schema,
    )
}

/// Emits compile-time `Default` trait assertions for non-generic structs/enums that use
/// `#[js(default)]` / `#[js(skip)]` (or their `#[js_export(..)]` equivalents).
pub(super) fn emit_default_asserts(generics: &Generics, default_check_tys: &[Type]) -> TokenStream {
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
pub(super) fn expand_export_struct(
    spec: StructExportSpec,
    mut item_struct: ItemStruct,
) -> syn::Result<TokenStream> {
    if spec.name.is_none() {
        validate_js_export_ident(&item_struct.ident.to_string(), item_struct.ident.span())?;
    }
    let keep_js_attrs = has_js_codec_derive(&item_struct.attrs);
    let js_container = take_js_container_opts(&mut item_struct.attrs, keep_js_attrs)?;
    if let Some((tag_span, _)) = js_container.tag {
        return Err(syn::Error::new(
            tag_span,
            "`tag` is only supported on enums",
        ));
    }
    let explicit_rename_all = match (spec.rename_all, js_container.rename_all) {
        (Some((_, a)), Some((span, b))) if a != b => {
            return Err(syn::Error::new(
                span,
                "conflicting `rename_all` between `#[js_export]` and `#[js]`",
            ));
        }
        (Some(pair), _) | (None, Some(pair)) => Some(pair),
        (None, None) => None,
    };
    let effective_rename_all = explicit_rename_all.map_or(RenameRule::CamelCase, |(_, rule)| rule);
    let ident = &item_struct.ident;
    let self_ty: Type = syn::parse_quote!(#ident);
    let cx = FieldCollectCx {
        rename_all: Some(effective_rename_all),
        enum_tag: None,
        keep_js_attrs,
        self_ty: &self_ty,
    };
    let mut fields = Vec::new();
    let mut default_check_tys = Vec::new();
    let had_named = collect_export_fields(
        &mut item_struct.fields,
        &cx,
        |f| fields.push(f),
        &mut default_check_tys,
    )?;
    if let (Some((rename_span, _)), false) = (explicit_rename_all, had_named) {
        return Err(syn::Error::new(
            rename_span,
            "`rename_all` on a `struct` requires named fields",
        ));
    }
    let schema = ExportSchemaWire::for_struct_named(spec.name, fields);
    let schema_consts =
        emit_export_schema_const(&item_struct.ident, &item_struct.generics, &schema);
    let default_asserts = emit_default_asserts(&item_struct.generics, &default_check_tys);
    Ok(quote! {
        #item_struct
        #schema_consts
        #default_asserts
    })
}

/// Expands `#[js_export]` on an `enum` definition (optional JS export schema and custom `tag`).
pub(super) fn expand_export_enum(
    spec: EnumExportSpec,
    mut item_enum: ItemEnum,
) -> syn::Result<TokenStream> {
    if spec.name.is_none() {
        validate_js_export_ident(&item_enum.ident.to_string(), item_enum.ident.span())?;
    }
    let keep_js_attrs = has_js_codec_derive(&item_enum.attrs);
    let js_container = take_js_container_opts(&mut item_enum.attrs, keep_js_attrs)?;
    let tag = match (&spec.tag, js_container.tag) {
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
    let container_variant_rename = match (spec.rename_all, js_container.rename_all) {
        (Some((_, a)), Some((span, b))) if a != b => {
            return Err(syn::Error::new(
                span,
                "conflicting `rename_all` between `#[js_export]` and `#[js]`",
            ));
        }
        (Some((_, a)), _) => Some(a),
        (None, Some((_, b))) => Some(b),
        (None, None) => None,
    };
    let ident = &item_enum.ident;
    let self_ty: Type = syn::parse_quote!(#ident);

    let mut variants = Vec::new();
    let mut fields = Vec::new();
    let mut default_check_tys = Vec::new();
    let mut seen_variant_names = BTreeSet::new();

    for variant in &mut item_enum.variants {
        let vopts = take_variant_export_attr(&mut variant.attrs, keep_js_attrs)?;
        let variant_clean = strip_raw_ident(&variant.ident);
        let (js_variant, variant_span) = match vopts.rename {
            Some((span, custom)) => (custom, span),
            None => match container_variant_rename {
                Some(rule) => (rule.apply(&variant_clean), variant.ident.span()),
                None => (variant_clean.clone(), variant.ident.span()),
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
                rust_variant: variant_clean.clone(),
                js_name: js_variant,
            });
        }
        let cx = FieldCollectCx {
            rename_all: Some(
                vopts
                    .rename_all
                    .map_or(RenameRule::CamelCase, |(_, rule)| rule),
            ),
            enum_tag: tag.as_deref(),
            keep_js_attrs,
            self_ty: &self_ty,
        };
        let variant_had_named = collect_export_fields(
            &mut variant.fields,
            &cx,
            |field| {
                fields.push(ExportVariantFieldWire {
                    variant: variant_clean.clone(),
                    field,
                });
            },
            &mut default_check_tys,
        )?;
        if let (Some((span, _)), false) = (vopts.rename_all, variant_had_named) {
            return Err(syn::Error::new(
                span,
                "`rename_all` on an enum variant requires named fields",
            ));
        }
    }
    let schema = ExportSchemaWire::for_enum_named(spec.name, tag, variants, fields);
    let schema_consts = emit_export_schema_const(&item_enum.ident, &item_enum.generics, &schema);
    let default_asserts = emit_default_asserts(&item_enum.generics, &default_check_tys);
    Ok(quote! {
        #item_enum
        #schema_consts
        #default_asserts
    })
}
