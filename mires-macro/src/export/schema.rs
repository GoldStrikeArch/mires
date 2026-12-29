//! Struct and enum `#[js_export]` schema metadata emission and default-bound assertions.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::export::{
    encode_export_schema, ExportFieldArgNamesWire, ExportFieldWire, ExportSchemaWire,
    ExportVariantFieldArgNamesWire, ExportVariantFieldWire, ExportVariantWire, RenameRule,
    EXPORT_SCHEMA_CONST_NAME,
};
use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::{
    spanned::Spanned, Attribute, Fields, Generics, Ident, ItemEnum, ItemStruct, Type, Variant,
};

use crate::attr_common::{
    cfg_conjuncts, cfg_sets_contradict, const_join_cfg_str_expr, emit_schema_const_expr,
    extract_cfg_attrs, for_each_derive_ident, parse_one_js_variant_attr, strip_raw_ident,
    take_js_container_opts, validate_js_variant_rename, AttrParseOutcome, CfgAtom, JsVariantOpts,
    UnknownJsEntry,
};

use super::attrs::{
    parse_field_export_attr, parse_field_js_attr_for_export, parse_variant_export_attr,
    validate_callback_field_arg_names, validate_js_export_ident, validate_js_field_ident,
    EnumExportSpec, FieldExportOpts, StructExportSpec,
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
    variant: &mut Variant,
    keep_js_attrs: bool,
) -> syn::Result<JsVariantOpts> {
    let mut out = JsVariantOpts::default();
    let mut seen_export_attr = false;
    let mut kept = Vec::with_capacity(variant.attrs.len());
    for attr in variant.attrs.drain(..) {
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
            let parsed = parse_variant_export_attr(&attr, &variant.fields)?;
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
            validate_js_variant_rename(&variant.fields, here.rename.as_ref())?;
            let strip = !keep_js_attrs && outcome == AttrParseOutcome::RecognizedOnly;
            merge_variant_attr(&mut out, here)?;
            if !strip {
                kept.push(attr);
            }
            continue;
        }
        kept.push(attr);
    }
    variant.attrs = kept;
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
    target: &mut FieldExportOpts,
    incoming: FieldExportOpts,
    span: Span,
) -> syn::Result<()> {
    if let Some((rename_span, value)) = incoming.base.rename {
        if target.base.rename.is_some() {
            return Err(syn::Error::new(
                rename_span,
                "duplicate field rename: specify either `#[js_export(rename = \"..\")]` or \
                 `#[js(rename = \"..\")]`, not both",
            ));
        }
        target.base.rename = Some((rename_span, value));
    }
    if let Some((arg_span, names)) = incoming.arg_names {
        if target.arg_names.is_some() {
            return Err(syn::Error::new(
                arg_span,
                "duplicate callback parameter names: specify `arg` / `args` once per field",
            ));
        }
        target.arg_names = Some((arg_span, names));
    }
    target.base.mode.merge(incoming.base.mode, span)?;
    if target.base.mode.is_skip() {
        if let Some((arg_span, _)) = &target.arg_names {
            return Err(syn::Error::new(
                *arg_span,
                "`arg` / `args` cannot be combined with `skip`",
            ));
        }
    }
    Ok(())
}

/// Extracts `rename`, `skip`, `default`, `skip_serializing_if_none`, and callback `arg`/`args`
/// from a field's `#[js_export(..)]` and `#[js(..)]` attributes. Always strips `#[js_export(..)]`
/// and strips `arg`/`args` from `#[js(..)]`; preserves codec `#[js(..)]` entries when
/// `keep_js_attrs` is set (or unrecognized entries).
pub(super) fn take_field_export_attr(
    attrs: &mut Vec<Attribute>,
    keep_js_attrs: bool,
) -> syn::Result<FieldExportOpts> {
    let mut out = FieldExportOpts::default();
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
                    "field `#[js_export(..)]` requires `rename = \"..\"`, `skip`, `default`, \
                     `skip_serializing_if_none`, `arg = \"..\"`, or `args(..)`",
                ));
            }
            merge_field_attr(&mut out, parsed, attr.span())?;
            continue;
        }
        if attr.path().is_ident("js") && matches!(attr.meta, syn::Meta::List(_)) {
            let (here, retained) = parse_field_js_attr_for_export(&attr, keep_js_attrs)?;
            merge_field_attr(&mut out, here, attr.span())?;
            if let Some(kept_attr) = retained {
                kept.push(kept_attr);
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
    pub(super) rename_all: RenameRule,
    pub(super) enum_tag: Option<&'a str>,
    pub(super) keep_js_attrs: bool,
    pub(super) self_ty: &'a Type,
    pub(super) enclosing_cfgs: &'a [TokenStream],
}

/// One field's `Default` trait assertion paired with its combined enclosing + field `#[cfg]`s.
pub(super) struct DefaultCheckField {
    pub(super) ty: Type,
    pub(super) cfg_attrs: Vec<TokenStream>,
}

/// Processes field-level `#[js_export(..)]`, `#[js(..)]`, and `rename_all` across a struct or
/// variant field list, forwarding non-default `(cfg_attrs, ExportFieldWire)` and
/// `(cfg_attrs, ExportFieldArgNamesWire)` entries and collecting `Default`-checked field types.
pub(super) fn collect_export_fields(
    fields: &mut Fields,
    cx: &FieldCollectCx<'_>,
    mut push_field: impl FnMut(Vec<TokenStream>, ExportFieldWire),
    mut push_arg_names: impl FnMut(Vec<TokenStream>, ExportFieldArgNamesWire),
    default_check_tys: &mut Vec<DefaultCheckField>,
) -> syn::Result<bool> {
    let mut had_named = false;
    match fields {
        Fields::Named(named) => {
            had_named = !named.named.is_empty();
            let mut seen_js_names: BTreeMap<String, Vec<BTreeSet<CfgAtom>>> = BTreeMap::new();
            for field in &mut named.named {
                let fopts = take_field_export_attr(&mut field.attrs, cx.keep_js_attrs)?;
                let mut field_cfgs = cx.enclosing_cfgs.to_vec();
                field_cfgs.extend(extract_cfg_attrs(&field.attrs));
                let ident = field
                    .ident
                    .as_ref()
                    .expect("named struct/variant field has ident");
                let rust_name = strip_raw_ident(ident);
                let flags = fopts.base.flags();
                if flags.needs_default() {
                    default_check_tys.push(DefaultCheckField {
                        ty: substitute_self_type(&field.ty, cx.self_ty),
                        cfg_attrs: field_cfgs.clone(),
                    });
                }
                if flags.is_skip() {
                    push_field(
                        field_cfgs,
                        ExportFieldWire {
                            rust_field: rust_name,
                            js_name: None,
                            flags,
                        },
                    );
                    continue;
                }
                if let Some((arg_span, arg_names)) = fopts.arg_names {
                    validate_callback_field_arg_names(&field.ty, &arg_names, arg_span)?;
                    if !arg_names.is_empty() {
                        push_arg_names(
                            field_cfgs.clone(),
                            ExportFieldArgNamesWire {
                                rust_field: rust_name.clone(),
                                arg_names,
                            },
                        );
                    }
                }
                let (js_name, span) = match fopts.base.rename {
                    Some((span, custom)) => (custom, span),
                    None => (cx.rename_all.apply(&rust_name), ident.span()),
                };
                validate_js_field_ident(&js_name, span)?;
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
                let atoms = cfg_conjuncts(&field_cfgs);
                let prior = seen_js_names.entry(js_name.clone()).or_default();
                if prior.iter().any(|prev| !cfg_sets_contradict(prev, &atoms)) {
                    return Err(syn::Error::new(
                        span,
                        format!("duplicate JavaScript property name `{js_name}` after renaming"),
                    ));
                }
                prior.push(atoms);
                let renamed = (js_name != rust_name).then_some(js_name);
                if renamed.is_some() || !flags.is_empty() {
                    push_field(
                        field_cfgs,
                        ExportFieldWire {
                            rust_field: rust_name,
                            js_name: renamed,
                            flags,
                        },
                    );
                }
            }
        }
        Fields::Unnamed(unnamed) => {
            for (idx, field) in unnamed.unnamed.iter_mut().enumerate() {
                let fopts = take_field_export_attr(&mut field.attrs, cx.keep_js_attrs)?;
                let mut field_cfgs = cx.enclosing_cfgs.to_vec();
                field_cfgs.extend(extract_cfg_attrs(&field.attrs));
                if let Some((span, _)) = fopts.base.rename {
                    return Err(syn::Error::new(
                        span,
                        "`#[js_export(rename = \"..\")]` is only supported on named fields",
                    ));
                }
                if fopts.base.mode.skip_if_none() {
                    return Err(syn::Error::new(
                        field.span(),
                        "`skip_serializing_if_none` is only supported on named fields",
                    ));
                }
                if let Some((arg_span, arg_names)) = fopts.arg_names {
                    validate_callback_field_arg_names(&field.ty, &arg_names, arg_span)?;
                    if !arg_names.is_empty() {
                        push_arg_names(
                            field_cfgs.clone(),
                            ExportFieldArgNamesWire {
                                rust_field: idx.to_string(),
                                arg_names,
                            },
                        );
                    }
                }
                let flags = fopts.base.flags();
                if !flags.is_empty() {
                    default_check_tys.push(DefaultCheckField {
                        ty: substitute_self_type(&field.ty, cx.self_ty),
                        cfg_attrs: field_cfgs.clone(),
                    });
                    push_field(
                        field_cfgs,
                        ExportFieldWire {
                            rust_field: idx.to_string(),
                            js_name: None,
                            flags,
                        },
                    );
                }
            }
        }
        Fields::Unit => {}
    }
    Ok(had_named)
}

/// Emits the hidden inherent associated `__MIRES_EXPORT_SCHEMA` constant when `entries` is
/// non-empty, gating per-field / per-variant schema lines by their `#[cfg]` attributes.
fn emit_export_schema_const_entries(
    ident: &Ident,
    generics: &Generics,
    entries: &[(Vec<TokenStream>, String)],
    cfg_attrs: &[TokenStream],
) -> TokenStream {
    if entries.is_empty() {
        return TokenStream::new();
    }
    let expr = const_join_cfg_str_expr("", "", "\n", "", entries);
    emit_schema_const_expr(
        ident,
        generics,
        EXPORT_SCHEMA_CONST_NAME,
        "queried by rustc_codegen_mires for JS export schema",
        expr,
        cfg_attrs,
    )
}

/// Emits compile-time `Default` trait assertions for non-generic structs/enums that use
/// `#[js(default)]` / `#[js(skip)]` (or their `#[js_export(..)]` equivalents).
pub(super) fn emit_default_asserts(
    generics: &Generics,
    default_check_tys: &[DefaultCheckField],
    cfg_attrs: &[TokenStream],
) -> TokenStream {
    if !generics.params.is_empty() || default_check_tys.is_empty() {
        return TokenStream::new();
    }
    let checks: Vec<TokenStream> = default_check_tys
        .iter()
        .map(|entry| {
            let ty = &entry.ty;
            let field_cfgs = &entry.cfg_attrs;
            quote! {
                #(#field_cfgs)*
                _mires_assert_default::<#ty>();
            }
        })
        .collect();
    quote! {
        #(#cfg_attrs)*
        #[allow(
            dead_code,
            reason = "compile-time Default check for #[js(default)]/#[js(skip)] fields"
        )]
        const _: fn() = || {
            fn _mires_assert_default<T: ::core::default::Default>() {}
            #(#checks)*
        };
    }
}

/// Reconciles container-level `crate = <path>` between `#[js_export(..)]` and `#[js(..)]`.
///
/// Rejects conflicting crate paths. When `#[derive(ToJs)]` or `#[derive(FromJs)]` is present and
/// only `#[js_export(crate = ..)]` was specified, forwards `#[js(crate = ..)]` onto the item so
/// codec derives target the same support crate. Without codec derives, struct/enum schema emission
/// only generates pure-`core` items and accepts `crate = ..` for API symmetry (such as wrapper
/// macros like `mires-react`'s `#[component(export)]`).
fn apply_export_crate_path(
    spec_crate_path: Option<syn::Path>,
    js_crate_path: Option<syn::Path>,
    keep_js_attrs: bool,
    attrs: &mut Vec<Attribute>,
) -> syn::Result<()> {
    match (spec_crate_path, js_crate_path) {
        (Some(a), Some(b)) => {
            if quote!(#a).to_string() != quote!(#b).to_string() {
                return Err(syn::Error::new(
                    b.span(),
                    "conflicting `crate` between `#[js_export]` and `#[js]`",
                ));
            }
        }
        (Some(path), None) if keep_js_attrs => {
            attrs.push(syn::parse_quote!(#[js(crate = #path)]));
        }
        (Some(_), None) | (None, _) => {}
    }
    Ok(())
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
    apply_export_crate_path(
        spec.crate_path,
        js_container.crate_path,
        keep_js_attrs,
        &mut item_struct.attrs,
    )?;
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
        rename_all: effective_rename_all,
        enum_tag: None,
        keep_js_attrs,
        self_ty: &self_ty,
        enclosing_cfgs: &[],
    };
    let mut field_entries: Vec<(Vec<TokenStream>, ExportFieldWire)> = Vec::new();
    let mut arg_name_entries: Vec<(Vec<TokenStream>, ExportFieldArgNamesWire)> = Vec::new();
    let mut default_check_tys = Vec::new();
    let had_named = collect_export_fields(
        &mut item_struct.fields,
        &cx,
        |cfgs, f| field_entries.push((cfgs, f)),
        |cfgs, a| arg_name_entries.push((cfgs, a)),
        &mut default_check_tys,
    )?;
    if let (Some((rename_span, _)), false) = (explicit_rename_all, had_named) {
        return Err(syn::Error::new(
            rename_span,
            "`rename_all` on a `struct` requires named fields",
        ));
    }
    let cfg_attrs = extract_cfg_attrs(&item_struct.attrs);
    let mut schema_lines: Vec<(Vec<TokenStream>, String)> = Vec::new();
    if let Some(name) = spec.name {
        let header = ExportSchemaWire::for_struct_named(Some(name), Vec::new());
        schema_lines.push((Vec::new(), encode_export_schema(&header)));
    }
    for (f_cfgs, field) in field_entries {
        let single = ExportSchemaWire::for_struct_named(None, vec![field]);
        schema_lines.push((f_cfgs, encode_export_schema(&single)));
    }
    for (f_cfgs, arg_entry) in arg_name_entries {
        let single = ExportSchemaWire::for_struct_with_arg_names(None, Vec::new(), vec![arg_entry]);
        schema_lines.push((f_cfgs, encode_export_schema(&single)));
    }
    let schema_consts = emit_export_schema_const_entries(
        &item_struct.ident,
        &item_struct.generics,
        &schema_lines,
        &cfg_attrs,
    );
    let default_asserts =
        emit_default_asserts(&item_struct.generics, &default_check_tys, &cfg_attrs);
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
    apply_export_crate_path(
        spec.crate_path,
        js_container.crate_path,
        keep_js_attrs,
        &mut item_enum.attrs,
    )?;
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

    let mut variant_entries: Vec<(Vec<TokenStream>, ExportVariantWire)> = Vec::new();
    let mut field_entries: Vec<(Vec<TokenStream>, ExportVariantFieldWire)> = Vec::new();
    let mut arg_name_entries: Vec<(Vec<TokenStream>, ExportVariantFieldArgNamesWire)> = Vec::new();
    let mut default_check_tys = Vec::new();
    let mut seen_variant_names: BTreeMap<String, Vec<BTreeSet<CfgAtom>>> = BTreeMap::new();

    for variant in &mut item_enum.variants {
        let vopts = take_variant_export_attr(variant, keep_js_attrs)?;
        let variant_cfgs = extract_cfg_attrs(&variant.attrs);
        let variant_clean = strip_raw_ident(&variant.ident);
        let (js_variant, variant_span) = match vopts.rename {
            Some((span, custom)) => (custom, span),
            None => match container_variant_rename {
                Some(rule) => (rule.apply(&variant_clean), variant.ident.span()),
                None => (variant_clean.clone(), variant.ident.span()),
            },
        };
        let variant_atoms = cfg_conjuncts(&variant_cfgs);
        let prior = seen_variant_names.entry(js_variant.clone()).or_default();
        if prior
            .iter()
            .any(|prev| !cfg_sets_contradict(prev, &variant_atoms))
        {
            return Err(syn::Error::new(
                variant_span,
                format!("duplicate JavaScript enum variant name `{js_variant}` after renaming"),
            ));
        }
        prior.push(variant_atoms);
        if js_variant != variant_clean {
            variant_entries.push((
                variant_cfgs.clone(),
                ExportVariantWire {
                    rust_variant: variant_clean.clone(),
                    js_name: js_variant,
                },
            ));
        }
        let cx = FieldCollectCx {
            rename_all: vopts
                .rename_all
                .map_or(RenameRule::CamelCase, |(_, rule)| rule),
            enum_tag: tag.as_deref(),
            keep_js_attrs,
            self_ty: &self_ty,
            enclosing_cfgs: &variant_cfgs,
        };
        let variant_had_named = collect_export_fields(
            &mut variant.fields,
            &cx,
            |cfgs, field| {
                field_entries.push((
                    cfgs,
                    ExportVariantFieldWire {
                        variant: variant_clean.clone(),
                        field,
                    },
                ));
            },
            |cfgs, field| {
                arg_name_entries.push((
                    cfgs,
                    ExportVariantFieldArgNamesWire {
                        variant: variant_clean.clone(),
                        field,
                    },
                ));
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
    let cfg_attrs = extract_cfg_attrs(&item_enum.attrs);
    let mut schema_lines: Vec<(Vec<TokenStream>, String)> = Vec::new();
    if spec.name.is_some() || tag.is_some() {
        let header = ExportSchemaWire::for_enum_named(spec.name, tag, Vec::new(), Vec::new());
        schema_lines.push((Vec::new(), encode_export_schema(&header)));
    }
    for (v_cfgs, v) in variant_entries {
        let single = ExportSchemaWire::for_enum_named(None, None, vec![v], Vec::new());
        schema_lines.push((v_cfgs, encode_export_schema(&single)));
    }
    for (f_cfgs, vf) in field_entries {
        let single = ExportSchemaWire::for_enum_named(None, None, Vec::new(), vec![vf]);
        schema_lines.push((f_cfgs, encode_export_schema(&single)));
    }
    for (f_cfgs, va) in arg_name_entries {
        let single =
            ExportSchemaWire::for_enum_with_arg_names(None, None, Vec::new(), Vec::new(), vec![va]);
        schema_lines.push((f_cfgs, encode_export_schema(&single)));
    }
    let schema_consts = emit_export_schema_const_entries(
        &item_enum.ident,
        &item_enum.generics,
        &schema_lines,
        &cfg_attrs,
    );
    let default_asserts = emit_default_asserts(&item_enum.generics, &default_check_tys, &cfg_attrs);
    Ok(quote! {
        #item_enum
        #schema_consts
        #default_asserts
    })
}
