//! `#[derive(ToJs)]` and `#[derive(FromJs)]` zero-`serde` JS-native codec derives.

use mires_marker_abi::export::{
    encode_export_schema, ExportFieldFlags, ExportFieldWire, ExportSchemaWire, ExportVariantWire,
    RenameRule, FROM_JS_SCHEMA_CONST_NAME, TO_JS_SCHEMA_CONST_NAME,
};
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
    Attribute, Data, DataEnum, DataStruct, DeriveInput, Fields, FieldsNamed, FieldsUnnamed,
    GenericParam, Generics, Ident, LitStr, Path, Token, Variant,
};

use crate::export::rt_support_path;

#[derive(Default)]
struct ContainerOpts {
    rename_all: Option<RenameRule>,
    tag: Option<(Span, String)>,
    crate_path: Option<Path>,
}

#[derive(Default)]
struct VariantOpts {
    rename: Option<String>,
    rename_all: Option<RenameRule>,
}

#[derive(Default)]
struct FieldOpts {
    rename: Option<String>,
    default: bool,
    skip: bool,
    skip_serializing_if_none: bool,
}

enum AttrEntry {
    Crate(Span, Path),
    KeyVal(Ident, LitStr),
    Flag(Ident),
}

impl Parse for AttrEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(Token![crate]) {
            let kw = input.parse::<Token![crate]>()?;
            input.parse::<Token![=]>()?;
            let path: Path = input.parse()?;
            return Ok(Self::Crate(kw.span(), path));
        }
        let key: Ident = input.parse()?;
        if input.peek(Token![=]) {
            input.parse::<Token![=]>()?;
            let val: LitStr = input.parse()?;
            Ok(Self::KeyVal(key, val))
        } else {
            Ok(Self::Flag(key))
        }
    }
}

fn parse_js_entries(attrs: &[Attribute]) -> syn::Result<Vec<AttrEntry>> {
    let mut entries = Vec::new();
    for attr in attrs {
        if !attr.path().is_ident("js") {
            continue;
        }
        let parsed = attr.parse_args_with(Punctuated::<AttrEntry, Token![,]>::parse_terminated)?;
        entries.extend(parsed);
    }
    Ok(entries)
}

fn parse_container_opts(attrs: &[Attribute]) -> syn::Result<ContainerOpts> {
    let mut opts = ContainerOpts::default();
    for entry in parse_js_entries(attrs)? {
        match entry {
            AttrEntry::Crate(span, path) => {
                if opts.crate_path.is_some() {
                    return Err(syn::Error::new(span, "duplicate `crate` in `#[js(..)]`"));
                }
                opts.crate_path = Some(path);
            }
            AttrEntry::KeyVal(key, val) => match key.to_string().as_str() {
                "rename_all" => {
                    if opts.rename_all.is_some() {
                        return Err(syn::Error::new(
                            key.span(),
                            "duplicate `rename_all` in `#[js(..)]`",
                        ));
                    }
                    let rule = RenameRule::parse(&val.value()).ok_or_else(|| {
                        syn::Error::new(
                            val.span(),
                            format!(
                                "unknown `rename_all` rule `{}`; expected `camelCase`, \
                                 `snake_case`, `PascalCase`, `kebab-case`, or \
                                 `SCREAMING_SNAKE_CASE`",
                                val.value()
                            ),
                        )
                    })?;
                    opts.rename_all = Some(rule);
                }
                "tag" => {
                    if opts.tag.is_some() {
                        return Err(syn::Error::new(
                            key.span(),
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
                    opts.tag = Some((key.span(), tag));
                }
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!(
                            "unknown container `#[js(..)]` attribute `{other}`; expected \
                             `rename_all`, `tag`, or `crate`"
                        ),
                    ));
                }
            },
            AttrEntry::Flag(key) => {
                return Err(syn::Error::new(
                    key.span(),
                    format!("unknown container `#[js(..)]` flag `{key}`"),
                ));
            }
        }
    }
    Ok(opts)
}

fn parse_variant_opts(attrs: &[Attribute]) -> syn::Result<VariantOpts> {
    let mut opts = VariantOpts::default();
    for entry in parse_js_entries(attrs)? {
        match entry {
            AttrEntry::KeyVal(key, val) => match key.to_string().as_str() {
                "rename" => {
                    if opts.rename.is_some() {
                        return Err(syn::Error::new(
                            key.span(),
                            "duplicate `rename` in `#[js(..)]`",
                        ));
                    }
                    opts.rename = Some(val.value());
                }
                "rename_all" => {
                    if opts.rename_all.is_some() {
                        return Err(syn::Error::new(
                            key.span(),
                            "duplicate `rename_all` in `#[js(..)]`",
                        ));
                    }
                    let rule = RenameRule::parse(&val.value()).ok_or_else(|| {
                        syn::Error::new(
                            val.span(),
                            format!("unknown `rename_all` rule `{}`", val.value()),
                        )
                    })?;
                    opts.rename_all = Some(rule);
                }
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("unknown variant `#[js(..)]` attribute `{other}`"),
                    ));
                }
            },
            AttrEntry::Flag(key) => {
                return Err(syn::Error::new(
                    key.span(),
                    format!("unknown variant `#[js(..)]` flag `{key}`"),
                ));
            }
            AttrEntry::Crate(span, _) => {
                return Err(syn::Error::new(
                    span,
                    "`crate = ..` must be placed on the struct or enum, not on a variant",
                ));
            }
        }
    }
    Ok(opts)
}

fn parse_field_opts(attrs: &[Attribute]) -> syn::Result<FieldOpts> {
    let mut opts = FieldOpts::default();
    for entry in parse_js_entries(attrs)? {
        match entry {
            AttrEntry::KeyVal(key, val) => match key.to_string().as_str() {
                "rename" => {
                    if opts.rename.is_some() {
                        return Err(syn::Error::new(
                            key.span(),
                            "duplicate `rename` in `#[js(..)]`",
                        ));
                    }
                    opts.rename = Some(val.value());
                }
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("unknown field `#[js(..)]` attribute `{other}`"),
                    ));
                }
            },
            AttrEntry::Flag(key) => match key.to_string().as_str() {
                "default" => opts.default = true,
                "skip" => opts.skip = true,
                "skip_serializing_if_none" => opts.skip_serializing_if_none = true,
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!(
                            "unknown field `#[js(..)]` flag `{other}`; expected `default`, \
                             `skip`, or `skip_serializing_if_none`"
                        ),
                    ));
                }
            },
            AttrEntry::Crate(span, _) => {
                return Err(syn::Error::new(
                    span,
                    "`crate = ..` must be placed on the struct or enum, not on a field",
                ));
            }
        }
    }
    Ok(opts)
}

fn field_js_name(ident: &Ident, opts: &FieldOpts, rename_all: Option<RenameRule>) -> String {
    if let Some(rename) = &opts.rename {
        return rename.clone();
    }
    let raw = ident.to_string();
    let trimmed = raw.strip_prefix("r#").unwrap_or(&raw);
    match rename_all {
        Some(rule) => rule.apply(trimmed),
        None => trimmed.to_owned(),
    }
}

fn variant_js_name(ident: &Ident, opts: &VariantOpts, rename_all: Option<RenameRule>) -> String {
    if let Some(rename) = &opts.rename {
        return rename.clone();
    }
    let raw = ident.to_string();
    let trimmed = raw.strip_prefix("r#").unwrap_or(&raw);
    match rename_all {
        Some(rule) => rule.apply(trimmed),
        None => trimmed.to_owned(),
    }
}

fn generics_with_trait_bound(generics: &Generics, trait_path: &TokenStream) -> Generics {
    let type_idents: Vec<Ident> = generics
        .params
        .iter()
        .filter_map(|p| match p {
            GenericParam::Type(tp) => Some(tp.ident.clone()),
            _ => None,
        })
        .collect();
    let mut generics = generics.clone();
    let where_clause = generics.make_where_clause();
    for ident in type_idents {
        where_clause
            .predicates
            .push(syn::parse_quote!(#ident: #trait_path));
    }
    generics
}

fn strip_raw_ident(ident: &Ident) -> String {
    let raw = ident.to_string();
    raw.strip_prefix("r#").unwrap_or(&raw).to_owned()
}

fn push_named_field_schema(
    fields: &FieldsNamed,
    variant: Option<&str>,
    rename_all: Option<RenameRule>,
    out: &mut Vec<ExportFieldWire>,
) -> syn::Result<()> {
    for field in &fields.named {
        let fopts = parse_field_opts(&field.attrs)?;
        let fid = field.ident.as_ref().expect("named field has ident");
        let rust_field = strip_raw_ident(fid);
        let js_name = field_js_name(fid, &fopts, rename_all);
        let flags = ExportFieldFlags {
            skip: fopts.skip,
            default: fopts.default,
            skip_if_none: fopts.skip_serializing_if_none,
        };
        let renamed = (js_name != rust_field).then_some(js_name);
        if renamed.is_some() || !flags.is_empty() {
            out.push(ExportFieldWire {
                variant: variant.map(str::to_owned),
                rust_field,
                js_name: renamed,
                flags,
            });
        }
    }
    Ok(())
}

fn push_unnamed_field_schema(
    fields: &FieldsUnnamed,
    variant: Option<&str>,
    out: &mut Vec<ExportFieldWire>,
) -> syn::Result<()> {
    for (idx, field) in fields.unnamed.iter().enumerate() {
        let fopts = parse_field_opts(&field.attrs)?;
        let flags = ExportFieldFlags {
            skip: fopts.skip,
            default: fopts.default,
            skip_if_none: fopts.skip_serializing_if_none,
        };
        if !flags.is_empty() {
            out.push(ExportFieldWire {
                variant: variant.map(str::to_owned),
                rust_field: idx.to_string(),
                js_name: None,
                flags,
            });
        }
    }
    Ok(())
}

fn build_codec_schema(derive: &DeriveInput, opts: &ContainerOpts) -> syn::Result<ExportSchemaWire> {
    let mut schema = ExportSchemaWire {
        tag: opts.tag.as_ref().map(|(_, t)| t.clone()),
        variants: Vec::new(),
        fields: Vec::new(),
    };
    match &derive.data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(fields) => {
                push_named_field_schema(fields, None, opts.rename_all, &mut schema.fields)?;
            }
            Fields::Unnamed(fields) => {
                push_unnamed_field_schema(fields, None, &mut schema.fields)?;
            }
            Fields::Unit => {}
        },
        Data::Enum(data) => {
            for variant in &data.variants {
                let vopts = parse_variant_opts(&variant.attrs)?;
                let rust_variant = strip_raw_ident(&variant.ident);
                let v_js_name = variant_js_name(&variant.ident, &vopts, opts.rename_all);
                if v_js_name != rust_variant {
                    schema.variants.push(ExportVariantWire {
                        rust_variant: rust_variant.clone(),
                        js_name: v_js_name,
                    });
                }
                match &variant.fields {
                    Fields::Named(fields) => {
                        push_named_field_schema(
                            fields,
                            Some(&rust_variant),
                            vopts.rename_all,
                            &mut schema.fields,
                        )?;
                    }
                    Fields::Unnamed(fields) => {
                        push_unnamed_field_schema(fields, Some(&rust_variant), &mut schema.fields)?;
                    }
                    Fields::Unit => {}
                }
            }
        }
        Data::Union(u) => {
            return Err(syn::Error::new(
                u.union_token.span(),
                "codec derives are not supported on unions",
            ));
        }
    }
    Ok(schema)
}

fn emit_codec_schema_const(
    ident: &Ident,
    generics: &Generics,
    const_name: &str,
    reason: &str,
    encoded_schema: &str,
) -> TokenStream {
    let const_ident = Ident::new(const_name, Span::call_site());
    let (orig_impl_generics, orig_ty_generics, orig_where_clause) = generics.split_for_impl();
    quote! {
        #[doc(hidden)]
        #[allow(dead_code, reason = #reason)]
        impl #orig_impl_generics #ident #orig_ty_generics #orig_where_clause {
            pub const #const_ident: &'static str = #encoded_schema;
        }
    }
}

/// Entry point for `#[derive(ToJs)]`.
pub(crate) fn expand_derive_to_js(input: TokenStream) -> syn::Result<TokenStream> {
    let derive: DeriveInput = syn::parse2(input)?;
    let opts = parse_container_opts(&derive.attrs)?;
    let rt = rt_support_path(opts.crate_path.as_ref());
    let ident = &derive.ident;

    let body = match &derive.data {
        Data::Struct(data) => {
            if let Some((span, _)) = opts.tag {
                return Err(syn::Error::new(
                    span,
                    "`#[js(tag = \"..\")]` is only supported on enums",
                ));
            }
            expand_struct_to_js(data, &opts, &rt)?
        }
        Data::Enum(data) => expand_enum_to_js(data, &opts, &rt)?,
        Data::Union(u) => {
            return Err(syn::Error::new(
                u.union_token.span(),
                "`#[derive(ToJs)]` is not supported on unions",
            ));
        }
    };

    let encoded_schema = encode_export_schema(&build_codec_schema(&derive, &opts)?);
    let schema_const = emit_codec_schema_const(
        ident,
        &derive.generics,
        TO_JS_SCHEMA_CONST_NAME,
        "queried by rustc_codegen_mires for #[derive(ToJs)] MarshalPool lowering",
        &encoded_schema,
    );

    let bound = quote! { #rt::ToJs };
    let generics = generics_with_trait_bound(&derive.generics, &bound);
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();

    Ok(quote! {
        #schema_const

        impl #impl_generics #rt::ToJs for #ident #ty_generics #where_clause {
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            #[cfg_attr(mires, inline(never))]
            fn to_js(&self) -> #rt::JsValue {
                #body
            }
        }
    })
}

/// Entry point for `#[derive(FromJs)]`.
pub(crate) fn expand_derive_from_js(input: TokenStream) -> syn::Result<TokenStream> {
    let derive: DeriveInput = syn::parse2(input)?;
    let opts = parse_container_opts(&derive.attrs)?;
    let rt = rt_support_path(opts.crate_path.as_ref());
    let ident = &derive.ident;

    let body = match &derive.data {
        Data::Struct(data) => {
            if let Some((span, _)) = opts.tag {
                return Err(syn::Error::new(
                    span,
                    "`#[js(tag = \"..\")]` is only supported on enums",
                ));
            }
            expand_struct_from_js(ident, data, &opts, &rt)?
        }
        Data::Enum(data) => expand_enum_from_js(ident, data, &opts, &rt)?,
        Data::Union(u) => {
            return Err(syn::Error::new(
                u.union_token.span(),
                "`#[derive(FromJs)]` is not supported on unions",
            ));
        }
    };

    let encoded_schema = encode_export_schema(&build_codec_schema(&derive, &opts)?);
    let schema_const = emit_codec_schema_const(
        ident,
        &derive.generics,
        FROM_JS_SCHEMA_CONST_NAME,
        "queried by rustc_codegen_mires for #[derive(FromJs)] MarshalPool lowering",
        &encoded_schema,
    );

    let bound = quote! { #rt::FromJs };
    let generics = generics_with_trait_bound(&derive.generics, &bound);
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();

    Ok(quote! {
        #schema_const

        impl #impl_generics #rt::FromJs for #ident #ty_generics #where_clause {
            #[allow(unexpected_cfgs, reason = "mires target cfg is supplied by cargo-mires")]
            #[cfg_attr(mires, inline(never))]
            fn from_js(value: #rt::JsValue) -> ::core::result::Result<Self, #rt::JsDecodeError> {
                #body
            }
        }
    })
}

fn expand_struct_to_js(
    data: &DataStruct,
    opts: &ContainerOpts,
    rt: &TokenStream,
) -> syn::Result<TokenStream> {
    match &data.fields {
        Fields::Unit => Ok(quote! { #rt::JsValue::null() }),
        Fields::Named(fields) => expand_named_fields_to_js(fields, opts.rename_all, rt, false),
        Fields::Unnamed(fields) => expand_unnamed_fields_to_js(fields, rt, false),
    }
}

fn expand_named_fields_to_js(
    fields: &FieldsNamed,
    rename_all: Option<RenameRule>,
    rt: &TokenStream,
    bound_locals: bool,
) -> syn::Result<TokenStream> {
    let mut setters = Vec::with_capacity(fields.named.len());
    for field in &fields.named {
        let fopts = parse_field_opts(&field.attrs)?;
        if fopts.skip {
            continue;
        }
        let fid = field.ident.as_ref().expect("named field has ident");
        let js_key = field_js_name(fid, &fopts, rename_all);
        let access = if bound_locals {
            quote! { #fid }
        } else {
            quote! { &self.#fid }
        };
        if fopts.skip_serializing_if_none {
            setters.push(quote! {
                if !#rt::IsNoneCheck::__mires_is_none(#access) {
                    __mires_obj.set_typed(#js_key, #access);
                }
            });
        } else {
            setters.push(quote! {
                __mires_obj.set_typed(#js_key, #access);
            });
        }
    }
    Ok(quote! {
        let __mires_obj = #rt::JsObject::new();
        #(#setters)*
        __mires_obj.as_value()
    })
}

fn expand_unnamed_fields_to_js(
    fields: &FieldsUnnamed,
    rt: &TokenStream,
    bound_locals: bool,
) -> syn::Result<TokenStream> {
    let mut active = Vec::new();
    for (idx, field) in fields.unnamed.iter().enumerate() {
        let fopts = parse_field_opts(&field.attrs)?;
        if !fopts.skip {
            active.push(idx);
        }
    }
    if fields.unnamed.len() == 1 {
        return match active.first().copied() {
            Some(0) => {
                if bound_locals {
                    let v = format_ident!("__mires_f0");
                    Ok(quote! { #rt::ToJs::to_js(#v) })
                } else {
                    Ok(quote! { #rt::ToJs::to_js(&self.0) })
                }
            }
            _ => Ok(quote! { #rt::JsValue::null() }),
        };
    }
    let pushes: Vec<TokenStream> = active
        .into_iter()
        .map(|idx| {
            if bound_locals {
                let v = format_ident!("__mires_f{idx}");
                quote! { __mires_arr.push(#rt::ToJs::to_js(#v)); }
            } else {
                let index = syn::Index::from(idx);
                quote! { __mires_arr.push(#rt::ToJs::to_js(&self.#index)); }
            }
        })
        .collect();
    Ok(quote! {
        let mut __mires_arr = #rt::JsArray::<#rt::JsValue>::new();
        #(#pushes)*
        __mires_arr.as_value()
    })
}

fn expand_struct_from_js(
    ident: &Ident,
    data: &DataStruct,
    opts: &ContainerOpts,
    rt: &TokenStream,
) -> syn::Result<TokenStream> {
    match &data.fields {
        Fields::Unit => {
            let msg = format!("expected null or undefined for {ident}");
            Ok(quote! {
                if value.is_null() || value.is_undefined() {
                    ::core::result::Result::Ok(Self)
                } else {
                    ::core::result::Result::Err(#rt::JsDecodeError::new(#msg))
                }
            })
        }
        Fields::Named(fields) => {
            let inits = expand_named_fields_from_js(fields, opts.rename_all, rt)?;
            Ok(quote! {
                let __mires_obj = #rt::JsObject::from_js(value)?;
                ::core::result::Result::Ok(Self { #(#inits),* })
            })
        }
        Fields::Unnamed(fields) => expand_unnamed_struct_from_js_body(quote! { Self }, fields, rt),
    }
}

fn expand_named_fields_from_js(
    fields: &FieldsNamed,
    rename_all: Option<RenameRule>,
    rt: &TokenStream,
) -> syn::Result<Vec<TokenStream>> {
    let mut inits = Vec::with_capacity(fields.named.len());
    for field in &fields.named {
        let fopts = parse_field_opts(&field.attrs)?;
        let fid = field.ident.as_ref().expect("named field has ident");
        if fopts.skip {
            inits.push(quote! { #fid: ::core::default::Default::default() });
            continue;
        }
        let js_key = field_js_name(fid, &fopts, rename_all);
        if fopts.default {
            inits.push(quote! {
                #fid: {
                    if !__mires_obj.has_own(#js_key) {
                        ::core::default::Default::default()
                    } else {
                        let __mires_raw = __mires_obj.get(#js_key);
                        if __mires_raw.is_undefined() || __mires_raw.is_null() {
                            ::core::default::Default::default()
                        } else {
                            #rt::FromJs::from_js(__mires_raw)
                                .map_err(|err| #rt::JsDecodeError::with_field(#js_key, err))?
                        }
                    }
                }
            });
        } else {
            inits.push(quote! {
                #fid: __mires_obj.get_as(#js_key)?
            });
        }
    }
    Ok(inits)
}

fn expand_unnamed_struct_from_js_body(
    ctor: TokenStream,
    fields: &FieldsUnnamed,
    rt: &TokenStream,
) -> syn::Result<TokenStream> {
    let mut parsed_opts = Vec::with_capacity(fields.unnamed.len());
    for field in &fields.unnamed {
        parsed_opts.push(parse_field_opts(&field.attrs)?);
    }

    if fields.unnamed.len() == 1 {
        let fopts = &parsed_opts[0];
        return if fopts.skip {
            Ok(quote! { ::core::result::Result::Ok(#ctor(::core::default::Default::default())) })
        } else if fopts.default {
            Ok(quote! {
                let __mires_v0 = if value.is_null() || value.is_undefined() {
                    ::core::default::Default::default()
                } else {
                    #rt::FromJs::from_js(value)?
                };
                ::core::result::Result::Ok(#ctor(__mires_v0))
            })
        } else {
            Ok(quote! {
                ::core::result::Result::Ok(#ctor(#rt::FromJs::from_js(value)?))
            })
        };
    }

    let expected_len = parsed_opts.iter().filter(|o| !o.skip).count();
    let msg = format!("expected {expected_len}-element array");
    let mut slot = 0usize;
    let mut elem_exprs = Vec::with_capacity(fields.unnamed.len());
    for fopts in &parsed_opts {
        if fopts.skip {
            elem_exprs.push(quote! { ::core::default::Default::default() });
            continue;
        }
        let idx = slot;
        slot += 1;
        if fopts.default {
            elem_exprs.push(quote! {{
                let __mires_raw = __mires_arr.get(#idx);
                if __mires_raw.is_null() || __mires_raw.is_undefined() {
                    ::core::default::Default::default()
                } else {
                    #rt::FromJs::from_js(__mires_raw)
                        .map_err(|err| #rt::JsDecodeError::with_index(#idx, err))?
                }
            }});
        } else {
            elem_exprs.push(quote! {
                #rt::FromJs::from_js(__mires_arr.get(#idx))
                    .map_err(|err| #rt::JsDecodeError::with_index(#idx, err))?
            });
        }
    }
    Ok(quote! {
        let __mires_arr = #rt::JsArray::<#rt::JsValue>::try_from(value)
            .map_err(|_| #rt::JsDecodeError::new(#msg))?;
        if __mires_arr.len() != #expected_len {
            return ::core::result::Result::Err(#rt::JsDecodeError::new(#msg));
        }
        ::core::result::Result::Ok(#ctor(#(#elem_exprs),*))
    })
}

fn expand_enum_to_js(
    data: &DataEnum,
    opts: &ContainerOpts,
    rt: &TokenStream,
) -> syn::Result<TokenStream> {
    if let Some((_, tag)) = &opts.tag {
        return expand_tagged_enum_to_js(data, opts.rename_all, tag, rt);
    }
    let mut arms = Vec::with_capacity(data.variants.len());
    for variant in &data.variants {
        arms.push(expand_external_variant_to_js(variant, opts.rename_all, rt)?);
    }
    Ok(quote! {
        match self {
            #(#arms)*
        }
    })
}

fn expand_external_variant_to_js(
    variant: &Variant,
    container_rename: Option<RenameRule>,
    rt: &TokenStream,
) -> syn::Result<TokenStream> {
    let vopts = parse_variant_opts(&variant.attrs)?;
    let vident = &variant.ident;
    let vname = variant_js_name(vident, &vopts, container_rename);
    match &variant.fields {
        Fields::Unit => Ok(quote! {
            Self::#vident => #rt::JsValue::erase(#vname),
        }),
        Fields::Unnamed(fields) => {
            let binds: Vec<Ident> = (0..fields.unnamed.len())
                .map(|i| format_ident!("__mires_f{i}"))
                .collect();
            let payload = expand_unnamed_fields_to_js(fields, rt, true)?;
            Ok(quote! {
                Self::#vident(#(#binds),*) => {
                    let __mires_outer = #rt::JsObject::new();
                    let __mires_payload = { #payload };
                    let _ = __mires_outer.set(#vname, __mires_payload);
                    __mires_outer.as_value()
                }
            })
        }
        Fields::Named(fields) => {
            let binds: Vec<&Ident> = fields
                .named
                .iter()
                .map(|f| f.ident.as_ref().expect("named field has ident"))
                .collect();
            let payload = expand_named_fields_to_js(fields, vopts.rename_all, rt, true)?;
            Ok(quote! {
                Self::#vident { #(#binds),* } => {
                    let __mires_outer = #rt::JsObject::new();
                    let __mires_payload = { #payload };
                    let _ = __mires_outer.set(#vname, __mires_payload);
                    __mires_outer.as_value()
                }
            })
        }
    }
}

fn expand_tagged_enum_to_js(
    data: &DataEnum,
    container_rename: Option<RenameRule>,
    tag: &str,
    rt: &TokenStream,
) -> syn::Result<TokenStream> {
    let mut arms = Vec::with_capacity(data.variants.len());
    for variant in &data.variants {
        let vopts = parse_variant_opts(&variant.attrs)?;
        let vident = &variant.ident;
        let vname = variant_js_name(vident, &vopts, container_rename);
        match &variant.fields {
            Fields::Unit => {
                arms.push(quote! {
                    Self::#vident => {
                        let __mires_obj = #rt::JsObject::new();
                        let _ = __mires_obj.set(#tag, #rt::JsValue::erase(#vname));
                        __mires_obj.as_value()
                    }
                });
            }
            Fields::Named(fields) => {
                let binds: Vec<&Ident> = fields
                    .named
                    .iter()
                    .map(|f| f.ident.as_ref().expect("named field has ident"))
                    .collect();
                let mut setters = Vec::with_capacity(fields.named.len());
                for field in &fields.named {
                    let fopts = parse_field_opts(&field.attrs)?;
                    if fopts.skip {
                        continue;
                    }
                    let fid = field.ident.as_ref().expect("named field has ident");
                    let js_key = field_js_name(fid, &fopts, vopts.rename_all);
                    if fopts.skip_serializing_if_none {
                        setters.push(quote! {
                            if !#rt::IsNoneCheck::__mires_is_none(#fid) {
                                __mires_obj.set_typed(#js_key, #fid);
                            }
                        });
                    } else {
                        setters.push(quote! {
                            __mires_obj.set_typed(#js_key, #fid);
                        });
                    }
                }
                arms.push(quote! {
                    Self::#vident { #(#binds),* } => {
                        let __mires_obj = #rt::JsObject::new();
                        let _ = __mires_obj.set(#tag, #rt::JsValue::erase(#vname));
                        #(#setters)*
                        __mires_obj.as_value()
                    }
                });
            }
            Fields::Unnamed(fields) => {
                return Err(syn::Error::new(
                    fields.span(),
                    "`#[js(tag = \"..\")]` only supports unit and struct variants",
                ));
            }
        }
    }
    Ok(quote! {
        match self {
            #(#arms)*
        }
    })
}

fn expand_enum_from_js(
    ident: &Ident,
    data: &DataEnum,
    opts: &ContainerOpts,
    rt: &TokenStream,
) -> syn::Result<TokenStream> {
    if let Some((_, tag)) = &opts.tag {
        return expand_tagged_enum_from_js(ident, data, opts.rename_all, tag, rt);
    }

    let mut unit_arms = Vec::new();
    let mut payload_checks = Vec::new();
    for variant in &data.variants {
        let vopts = parse_variant_opts(&variant.attrs)?;
        let vident = &variant.ident;
        let vname = variant_js_name(vident, &vopts, opts.rename_all);
        match &variant.fields {
            Fields::Unit => {
                unit_arms.push(quote! { #vname => ::core::result::Result::Ok(Self::#vident), });
            }
            Fields::Unnamed(fields) => {
                let ctor = quote! { Self::#vident };
                let decode_inner = expand_unnamed_struct_from_js_body(ctor, fields, rt)?;
                payload_checks.push(quote! {
                    if __mires_outer.has_own(#vname) {
                        let value = __mires_outer.get(#vname);
                        let __mires_res: ::core::result::Result<Self, #rt::JsDecodeError> = (|| {
                            #decode_inner
                        })();
                        return __mires_res.map_err(|err| #rt::JsDecodeError::with_field(#vname, err));
                    }
                });
            }
            Fields::Named(fields) => {
                let inits = expand_named_fields_from_js(fields, vopts.rename_all, rt)?;
                payload_checks.push(quote! {
                    if __mires_outer.has_own(#vname) {
                        let __mires_inner = __mires_outer.get(#vname);
                        let __mires_obj = #rt::JsObject::from_js(__mires_inner)
                            .map_err(|err| #rt::JsDecodeError::with_field(#vname, err))?;
                        let __mires_res: ::core::result::Result<Self, #rt::JsDecodeError> = (|| {
                            ::core::result::Result::Ok(Self::#vident { #(#inits),* })
                        })();
                        return __mires_res.map_err(|err| #rt::JsDecodeError::with_field(#vname, err));
                    }
                });
            }
        }
    }

    let unknown_unit_msg = format!("unknown variant for {ident}");
    let unknown_obj_msg = format!("expected known variant object for {ident}");
    let unit_block = if unit_arms.is_empty() {
        quote! {}
    } else {
        quote! {
            if let ::core::result::Result::Ok(__mires_tag) = value.try_read::<&str>() {
                return match __mires_tag {
                    #(#unit_arms)*
                    _ => ::core::result::Result::Err(#rt::JsDecodeError::new(#unknown_unit_msg)),
                };
            }
        }
    };

    Ok(quote! {
        #unit_block
        let __mires_outer = #rt::JsObject::from_js(value)?;
        #(#payload_checks)*
        ::core::result::Result::Err(#rt::JsDecodeError::new(#unknown_obj_msg))
    })
}

fn expand_tagged_enum_from_js(
    ident: &Ident,
    data: &DataEnum,
    container_rename: Option<RenameRule>,
    tag: &str,
    rt: &TokenStream,
) -> syn::Result<TokenStream> {
    let mut arms = Vec::with_capacity(data.variants.len());
    for variant in &data.variants {
        let vopts = parse_variant_opts(&variant.attrs)?;
        let vident = &variant.ident;
        let vname = variant_js_name(vident, &vopts, container_rename);
        match &variant.fields {
            Fields::Unit => {
                arms.push(quote! { #vname => ::core::result::Result::Ok(Self::#vident), });
            }
            Fields::Named(fields) => {
                let inits = expand_named_fields_from_js(fields, vopts.rename_all, rt)?;
                arms.push(quote! {
                    #vname => ::core::result::Result::Ok(Self::#vident { #(#inits),* }),
                });
            }
            Fields::Unnamed(fields) => {
                return Err(syn::Error::new(
                    fields.span(),
                    "`#[js(tag = \"..\")]` only supports unit and struct variants",
                ));
            }
        }
    }
    let unknown_msg = format!("unknown `{tag}` variant for {ident}");
    let expected_tag_msg = format!("expected string tag `{tag}`");
    Ok(quote! {
        let __mires_obj = #rt::JsObject::from_js(value)?;
        let __mires_tag_val = __mires_obj.get(#tag);
        let __mires_tag = __mires_tag_val
            .try_read::<&str>()
            .map_err(|_| #rt::JsDecodeError::with_field(#tag, #rt::JsDecodeError::new(#expected_tag_msg)))?;
        match __mires_tag {
            #(#arms)*
            _ => ::core::result::Result::Err(#rt::JsDecodeError::with_field(#tag, #rt::JsDecodeError::new(#unknown_msg))),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn derive_both(src: &str) -> Result<(String, String), String> {
        let ts: TokenStream = src.parse().expect("valid rust tokens");
        let to_js = expand_derive_to_js(ts.clone())
            .map(|t| t.to_string())
            .map_err(|e| e.to_string())?;
        let from_js = expand_derive_from_js(ts)
            .map(|t| t.to_string())
            .map_err(|e| e.to_string())?;
        Ok((to_js, from_js))
    }

    #[test]
    fn named_struct_supports_rename_all_rename_default_skip_and_optional() {
        let (to_js, from_js) = derive_both(
            r#"
            #[js(rename_all = "camelCase")]
            pub struct OrderRequest {
                pub item_name: String,
                #[js(rename = "qty")]
                pub quantity: u32,
                #[js(default, skip_serializing_if_none)]
                pub promo_code: Option<String>,
                #[js(skip)]
                pub local_cache: usize,
            }
            "#,
        )
        .unwrap();

        assert!(to_js.contains("__MIRES_TO_JS_SCHEMA"), "{to_js}");
        assert!(from_js.contains("__MIRES_FROM_JS_SCHEMA"), "{from_js}");
        let (_, to_js_body) = to_js
            .split_once("fn to_js")
            .expect("ToJs impl emits fn to_js");
        assert!(to_js_body.contains("\"itemName\""), "{to_js_body}");
        assert!(to_js_body.contains("\"qty\""), "{to_js_body}");
        assert!(to_js_body.contains("__mires_is_none"), "{to_js_body}");
        assert!(!to_js_body.contains("local_cache"), "{to_js_body}");

        assert!(from_js.contains("\"itemName\""), "{from_js}");
        assert!(from_js.contains("\"qty\""), "{from_js}");
        assert!(from_js.contains("has_own (\"promoCode\")"), "{from_js}");
        assert!(
            from_js.contains("local_cache : :: core :: default :: Default :: default ()"),
            "{from_js}"
        );
    }

    #[test]
    fn emits_parseable_codec_schemas_without_trait_bounds_and_marks_inline_never() {
        use mires_marker_abi::export::parse_export_schema;

        let src = r#"
            #[js(rename_all = "camelCase")]
            pub struct GenericOrder<T> {
                pub item_name: String,
                #[js(rename = "qty")]
                pub quantity: u32,
                #[js(default, skip_serializing_if_none)]
                pub coupon_code: Option<String>,
                #[js(skip)]
                pub local_only: usize,
                pub r#type: T,
            }
        "#;
        let ts: TokenStream = src.parse().unwrap();
        let derive: DeriveInput = syn::parse2(ts).unwrap();
        let opts = parse_container_opts(&derive.attrs).unwrap();
        let schema = build_codec_schema(&derive, &opts).unwrap();
        let encoded = encode_export_schema(&schema);
        let decoded = parse_export_schema(&encoded).expect("schema round-trips");
        assert_eq!(decoded, schema);
        assert_eq!(decoded.tag, None);
        assert_eq!(decoded.field_js_name(None, "item_name"), Some("itemName"));
        assert_eq!(decoded.field_js_name(None, "quantity"), Some("qty"));
        assert_eq!(
            decoded.field_js_name(None, "coupon_code"),
            Some("couponCode")
        );
        assert!(decoded.field_flags(None, "coupon_code").default);
        assert!(decoded.field_flags(None, "coupon_code").skip_if_none);
        assert!(decoded.field_flags(None, "local_only").skip);
        assert_eq!(decoded.field(None, "type"), None);

        let (to_js, from_js) = derive_both(src).unwrap();
        // Schema const impl uses original generics (`impl < T > GenericOrder < T >`), without
        // `where T: ToJs` / `where T: FromJs`, so `tcx.const_eval_poly` always succeeds.
        assert!(
            to_js.contains("impl < T > GenericOrder < T > { pub const __MIRES_TO_JS_SCHEMA"),
            "{to_js}"
        );
        assert!(
            from_js.contains("impl < T > GenericOrder < T > { pub const __MIRES_FROM_JS_SCHEMA"),
            "{from_js}"
        );
        assert!(
            to_js.contains("cfg_attr (mires , inline (never))"),
            "{to_js}"
        );
        assert!(
            from_js.contains("cfg_attr (mires , inline (never))"),
            "{from_js}"
        );
        assert!(!to_js.contains("unsafe"), "{to_js}");
        assert!(!from_js.contains("unsafe"), "{from_js}");

        // Plain unit struct still emits empty `__MIRES_TO_JS_SCHEMA` / `__MIRES_FROM_JS_SCHEMA`.
        let (unit_to, unit_from) = derive_both("pub struct UnitTag;").unwrap();
        assert!(
            unit_to.contains("pub const __MIRES_TO_JS_SCHEMA : & 'static str = \"\""),
            "{unit_to}"
        );
        assert!(
            unit_from.contains("pub const __MIRES_FROM_JS_SCHEMA : & 'static str = \"\""),
            "{unit_from}"
        );

        // Tuple struct with skip/default flags and tagged enum with variant + field renames.
        let tuple_src = "pub struct Pair(#[js(skip)] pub usize, #[js(default)] pub i32);";
        let tuple_derive: DeriveInput = syn::parse2(tuple_src.parse().unwrap()).unwrap();
        let tuple_opts = parse_container_opts(&tuple_derive.attrs).unwrap();
        let tuple_schema = parse_export_schema(&encode_export_schema(
            &build_codec_schema(&tuple_derive, &tuple_opts).unwrap(),
        ))
        .unwrap();
        assert!(tuple_schema.field_flags(None, "0").skip);
        assert!(tuple_schema.field_flags(None, "1").default);

        let enum_src = r#"
            #[js(tag = "type", rename_all = "kebab-case")]
            pub enum UiEvent {
                PingPong,
                #[js(rename_all = "camelCase")]
                ResizeView {
                    view_width: u32,
                    #[js(default, skip_serializing_if_none)]
                    label_text: Option<String>,
                },
            }
        "#;
        let enum_derive: DeriveInput = syn::parse2(enum_src.parse().unwrap()).unwrap();
        let enum_opts = parse_container_opts(&enum_derive.attrs).unwrap();
        let enum_schema = parse_export_schema(&encode_export_schema(
            &build_codec_schema(&enum_derive, &enum_opts).unwrap(),
        ))
        .unwrap();
        assert_eq!(enum_schema.tag.as_deref(), Some("type"));
        assert_eq!(enum_schema.variant_js_name("PingPong"), Some("ping-pong"));
        assert_eq!(
            enum_schema.variant_js_name("ResizeView"),
            Some("resize-view")
        );
        assert_eq!(
            enum_schema.field_js_name(Some("ResizeView"), "view_width"),
            Some("viewWidth")
        );
        assert_eq!(
            enum_schema.field_js_name(Some("ResizeView"), "label_text"),
            Some("labelText")
        );
        assert!(
            enum_schema
                .field_flags(Some("ResizeView"), "label_text")
                .default
        );
        assert!(
            enum_schema
                .field_flags(Some("ResizeView"), "label_text")
                .skip_if_none
        );
    }

    #[test]
    fn external_and_internally_tagged_enums_expand_cleanly() {
        let (to_js, from_js) = derive_both(
            r#"
            #[js(rename_all = "camelCase")]
            pub enum Action {
                Reset,
                SetCount(i32),
                Move(i32, i32),
                #[js(rename_all = "camelCase")]
                Submit { user_name: String },
            }
            "#,
        )
        .unwrap();
        assert!(to_js.contains("Self :: Reset =>"), "{to_js}");
        assert!(to_js.contains("\"reset\""), "{to_js}");
        assert!(to_js.contains("\"setCount\""), "{to_js}");
        assert!(to_js.contains("\"userName\""), "{to_js}");
        assert!(from_js.contains("\"reset\" =>"), "{from_js}");
        assert!(from_js.contains("has_own (\"submit\")"), "{from_js}");

        let (tagged_to, tagged_from) = derive_both(
            r#"
            #[js(tag = "type", rename_all = "kebab-case")]
            pub enum UiEvent {
                PingPong,
                SetQuery { query: String },
            }
            "#,
        )
        .unwrap();
        assert!(tagged_to.contains("\"type\""), "{tagged_to}");
        assert!(tagged_to.contains("\"ping-pong\""), "{tagged_to}");
        assert!(tagged_to.contains("\"set-query\""), "{tagged_to}");
        assert!(tagged_from.contains("\"ping-pong\" =>"), "{tagged_from}");
        assert!(tagged_from.contains("\"set-query\" =>"), "{tagged_from}");
    }

    #[test]
    fn rejects_invalid_tag_and_union_forms() {
        assert!(
            derive_both(r#"#[js(tag = "type")] pub struct NotEnum { a: i32 }"#)
                .unwrap_err()
                .contains("only supported on enums")
        );
        assert!(
            derive_both(r#"#[js(tag = "type")] pub enum Bad { Tuple(i32) }"#)
                .unwrap_err()
                .contains("unit and struct variants")
        );
        assert!(derive_both(r#"pub union Raw { a: u32, b: f32 }"#)
            .unwrap_err()
            .contains("not supported on unions"));
    }

    #[test]
    fn shared_rename_rule_matches_marker_abi_across_all_five_conventions() {
        let cases = [
            ("camelCase", RenameRule::CamelCase, "orderId", "setQuery"),
            ("snake_case", RenameRule::SnakeCase, "order_id", "set_query"),
            ("PascalCase", RenameRule::PascalCase, "OrderId", "SetQuery"),
            ("kebab-case", RenameRule::KebabCase, "order-id", "set-query"),
            (
                "SCREAMING_SNAKE_CASE",
                RenameRule::ScreamingSnakeCase,
                "ORDER_ID",
                "SET_QUERY",
            ),
        ];
        for (raw, expected_rule, expected_field, expected_variant) in cases {
            assert_eq!(RenameRule::parse(raw), Some(expected_rule));
            assert_eq!(expected_rule.apply("order_id"), expected_field);
            assert_eq!(expected_rule.apply("SetQuery"), expected_variant);

            let struct_src = format!(
                r#"
                #[js(rename_all = "{raw}")]
                pub struct Payload {{
                    pub order_id: u32,
                }}
                "#
            );
            let (s_to, s_from) = derive_both(&struct_src).unwrap();
            assert!(
                s_to.contains(&format!("\"{expected_field}\"")),
                "{raw}: {s_to}"
            );
            assert!(
                s_from.contains(&format!("\"{expected_field}\"")),
                "{raw}: {s_from}"
            );

            let enum_src = format!(
                r#"
                #[js(tag = "kind", rename_all = "{raw}")]
                pub enum Event {{
                    SetQuery {{ #[js(rename = "q")] query_text: String }},
                }}
                "#
            );
            let (e_to, e_from) = derive_both(&enum_src).unwrap();
            assert!(
                e_to.contains(&format!("\"{expected_variant}\"")),
                "{raw}: {e_to}"
            );
            assert!(
                e_from.contains(&format!("\"{expected_variant}\"")),
                "{raw}: {e_from}"
            );
        }
    }
}
