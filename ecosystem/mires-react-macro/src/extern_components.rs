//! Implementation of `mires_react::extern_components!` for strongly typed external JS/npm React
//! components usable directly inside `rsx!`.

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{
    Attribute, FnArg, GenericArgument, Ident, Lifetime, LitStr, Pat, PathArguments, ReturnType,
    Signature, Token, Type, Visibility,
};

/// Expands `mires_react::extern_components! { ... }`.
pub(crate) fn expand_extern_components(input: TokenStream) -> syn::Result<TokenStream> {
    let block: ExternComponentsBlock = syn::parse2(input)?;
    let mut out = TokenStream::new();
    for item in &block.items {
        out.extend(emit_extern_component(&block, item)?);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenameProps {
    CamelCase,
    None,
}

struct ExternComponentsBlock {
    module: Option<LitStr>,
    rename_props: RenameProps,
    items: Vec<ExternComponentItem>,
}

struct ExternComponentItem {
    cfg_attrs: Vec<Attribute>,
    doc_attrs: Vec<Attribute>,
    vis: Visibility,
    sig: Signature,
    js_attr: ComponentJsAttr,
    params: Vec<ExternPropParam>,
}

#[derive(Default)]
struct ComponentJsAttr {
    name: Option<(Span, LitStr)>,
    default: Option<Span>,
    module: Option<(Span, LitStr)>,
    global: Option<Span>,
    rename_props: Option<(Span, RenameProps)>,
}

struct ExternPropParam {
    ident: Ident,
    ty: Type,
    option_inner: Option<Type>,
    js_rename: Option<String>,
}

impl Parse for ExternComponentsBlock {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut module: Option<LitStr> = None;
        let mut rename_props: Option<RenameProps> = None;
        let mut items = Vec::new();

        while !input.is_empty() {
            // Block headers: `module = "...";` or `rename_props = "...";`
            if input.peek(Ident) && input.peek2(Token![=]) {
                let key: Ident = input.parse()?;
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                input.parse::<Token![;]>()?;
                match key.to_string().as_str() {
                    "module" => {
                        if !items.is_empty() {
                            return Err(syn::Error::new(
                                key.span(),
                                "`module = \"...\"` header must appear before component declarations",
                            ));
                        }
                        if module.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `module` header in `extern_components!`",
                            ));
                        }
                        if lit.value().is_empty() {
                            return Err(syn::Error::new(
                                lit.span(),
                                "`module` specifier in `extern_components!` must not be empty",
                            ));
                        }
                        module = Some(lit);
                    }
                    "rename_props" => {
                        if !items.is_empty() {
                            return Err(syn::Error::new(
                                key.span(),
                                "`rename_props = \"...\"` header must appear before component declarations",
                            ));
                        }
                        if rename_props.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `rename_props` header in `extern_components!`",
                            ));
                        }
                        rename_props = Some(parse_rename_props_lit(&lit)?);
                    }
                    other => {
                        return Err(syn::Error::new(
                            key.span(),
                            format!(
                                "unknown `extern_components!` header `{other}`; expected `module` \
                                 or `rename_props`"
                            ),
                        ));
                    }
                }
                continue;
            }

            items.push(input.parse::<ExternComponentItem>()?);
        }

        Ok(Self {
            module,
            rename_props: rename_props.unwrap_or(RenameProps::CamelCase),
            items,
        })
    }
}

fn parse_rename_props_lit(lit: &LitStr) -> syn::Result<RenameProps> {
    match lit.value().as_str() {
        "camelCase" => Ok(RenameProps::CamelCase),
        "snake_case" | "none" => Ok(RenameProps::None),
        other => Err(syn::Error::new(
            lit.span(),
            format!(
                "unknown `rename_props` value `{other}`; expected `\"camelCase\"`, \
                 `\"snake_case\"`, or `\"none\"`"
            ),
        )),
    }
}

impl Parse for ExternComponentItem {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let attrs = input.call(Attribute::parse_outer)?;
        let vis: Visibility = input.parse()?;
        let sig: Signature = input.parse()?;
        input.parse::<Token![;]>()?;

        if let Some(kw) = &sig.asyncness {
            return Err(syn::Error::new(
                kw.span(),
                "`extern_components!` does not support `async fn`",
            ));
        }
        if let Some(kw) = &sig.constness {
            return Err(syn::Error::new(
                kw.span(),
                "`extern_components!` does not support `const fn`",
            ));
        }
        if let Some(kw) = &sig.unsafety {
            return Err(syn::Error::new(
                kw.span(),
                "`extern_components!` does not support `unsafe fn`",
            ));
        }
        if let Some(abi) = &sig.abi {
            return Err(syn::Error::new(
                abi.span(),
                "`extern_components!` does not support `extern` ABI declarations",
            ));
        }
        if !sig.generics.params.is_empty() {
            return Err(syn::Error::new(
                sig.generics.span(),
                "`extern_components!` does not support generic component declarations",
            ));
        }
        if let ReturnType::Type(_, ret_ty) = &sig.output {
            if !is_element_type(ret_ty) {
                return Err(syn::Error::new(
                    ret_ty.span(),
                    "`extern_components!` declarations must omit the return type or return `Element`",
                ));
            }
        }

        let mut cfg_attrs = Vec::new();
        let mut doc_attrs = Vec::new();
        let mut js_attr = ComponentJsAttr::default();
        let mut saw_js_attr = false;
        for attr in attrs {
            if attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr") {
                cfg_attrs.push(attr);
            } else if attr.path().is_ident("doc") {
                doc_attrs.push(attr);
            } else if attr.path().is_ident("js") {
                if saw_js_attr {
                    return Err(syn::Error::new(
                        attr.span(),
                        "duplicate `#[js(...)]` attribute on external component declaration",
                    ));
                }
                saw_js_attr = true;
                js_attr = attr.parse_args::<ComponentJsAttr>()?;
            } else {
                return Err(syn::Error::new(
                    attr.span(),
                    "unsupported attribute in `extern_components!`; expected `#[js(...)]`, `#[cfg(...)]`, or doc comments",
                ));
            }
        }

        let mut params = Vec::with_capacity(sig.inputs.len());
        let mut seen_names = BTreeSet::new();
        for arg in &sig.inputs {
            match arg {
                FnArg::Receiver(recv) => {
                    return Err(syn::Error::new(
                        recv.span(),
                        "`extern_components!` declarations cannot take a `self` receiver",
                    ));
                }
                FnArg::Typed(pat_ty) => {
                    let ident = match pat_ty.pat.as_ref() {
                        Pat::Ident(pi) if pi.by_ref.is_none() && pi.subpat.is_none() => {
                            pi.ident.clone()
                        }
                        other => {
                            return Err(syn::Error::new(
                                other.span(),
                                "`extern_components!` parameters must be simple identifiers (`name: Type`)",
                            ));
                        }
                    };
                    if ident == "key" {
                        return Err(syn::Error::new(
                            ident.span(),
                            "`key` is reserved by React for list reconciliation and handled automatically by `rsx!`",
                        ));
                    }
                    if ident == "build" {
                        return Err(syn::Error::new(
                            ident.span(),
                            "`build` is reserved by the generated props builder",
                        ));
                    }
                    let raw = strip_raw_ident(&ident);
                    if !seen_names.insert(raw.clone()) {
                        return Err(syn::Error::new(
                            ident.span(),
                            format!("duplicate prop parameter `{raw}`"),
                        ));
                    }
                    let js_rename = parse_param_js_rename(&pat_ty.attrs)?;
                    let ty = (*pat_ty.ty).clone();
                    let option_inner = option_inner_type(&ty).cloned();
                    params.push(ExternPropParam {
                        ident,
                        ty,
                        option_inner,
                        js_rename,
                    });
                }
            }
        }

        Ok(Self {
            cfg_attrs,
            doc_attrs,
            vis,
            sig,
            js_attr,
            params,
        })
    }
}

enum JsAttrEntry {
    Name(Span, LitStr),
    Default(Span),
    Module(Span, LitStr),
    Global(Span),
    RenameProps(Span, RenameProps),
}

impl Parse for JsAttrEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "name" => {
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                if lit.value().is_empty() {
                    return Err(syn::Error::new(
                        lit.span(),
                        "`#[js(name = \"..\")]` must not be empty",
                    ));
                }
                Ok(Self::Name(key.span(), lit))
            }
            "default" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`#[js(default)]` takes no value",
                    ));
                }
                Ok(Self::Default(key.span()))
            }
            "module" => {
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::Module(key.span(), lit))
            }
            "global" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`#[js(global)]` takes no value",
                    ));
                }
                Ok(Self::Global(key.span()))
            }
            "rename_props" => {
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                Ok(Self::RenameProps(key.span(), parse_rename_props_lit(&lit)?))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[js(...)]` argument `{other}` in `extern_components!`; expected \
                     `name = \"..\"`, `default`, `module = \"..\"`, `global`, or `rename_props = \"..\"`"
                ),
            )),
        }
    }
}

impl Parse for ComponentJsAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut out = Self::default();
        for entry in Punctuated::<JsAttrEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                JsAttrEntry::Name(span, lit) => {
                    if out.name.is_some() {
                        return Err(syn::Error::new(span, "duplicate `name` in `#[js(...)]`"));
                    }
                    out.name = Some((span, lit));
                }
                JsAttrEntry::Default(span) => {
                    if out.default.is_some() {
                        return Err(syn::Error::new(span, "duplicate `default` in `#[js(...)]`"));
                    }
                    out.default = Some(span);
                }
                JsAttrEntry::Module(span, lit) => {
                    if out.module.is_some() {
                        return Err(syn::Error::new(span, "duplicate `module` in `#[js(...)]`"));
                    }
                    out.module = Some((span, lit));
                }
                JsAttrEntry::Global(span) => {
                    if out.global.is_some() {
                        return Err(syn::Error::new(span, "duplicate `global` in `#[js(...)]`"));
                    }
                    out.global = Some(span);
                }
                JsAttrEntry::RenameProps(span, mode) => {
                    if out.rename_props.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_props` in `#[js(...)]`",
                        ));
                    }
                    out.rename_props = Some((span, mode));
                }
            }
        }
        if let (Some((name_span, _)), Some(_)) = (&out.name, &out.default) {
            return Err(syn::Error::new(
                *name_span,
                "cannot combine `name = \"..\"` and `default` in `#[js(...)]`",
            ));
        }
        if let (Some(g_span), Some((_, mod_lit))) = (&out.global, &out.module) {
            if !mod_lit.value().is_empty() {
                return Err(syn::Error::new(
                    *g_span,
                    "cannot combine `global` with a non-empty `module = \"..\"`",
                ));
            }
        }
        if let (Some(def_span), Some(_)) = (&out.default, &out.global) {
            return Err(syn::Error::new(
                *def_span,
                "`#[js(default)]` requires an ES module import and cannot be combined with `global`",
            ));
        }
        Ok(out)
    }
}

fn parse_param_js_rename(attrs: &[Attribute]) -> syn::Result<Option<String>> {
    let mut rename: Option<String> = None;
    for attr in attrs {
        if attr.path().is_ident("doc") {
            continue;
        }
        if !attr.path().is_ident("js") {
            return Err(syn::Error::new(
                attr.span(),
                "only `#[js(rename = \"..\")]` is supported on `extern_components!` parameters",
            ));
        }
        let lit: LitStr = attr.parse_args_with(|input: ParseStream<'_>| {
            let key: Ident = input.parse()?;
            if key != "rename" {
                return Err(syn::Error::new(
                    key.span(),
                    "expected `#[js(rename = \"..\")]` on parameter",
                ));
            }
            input.parse::<Token![=]>()?;
            let lit: LitStr = input.parse()?;
            if !input.is_empty() {
                return Err(syn::Error::new(
                    input.span(),
                    "unexpected trailing tokens in `#[js(rename = \"..\")]`",
                ));
            }
            Ok(lit)
        })?;
        if lit.value().is_empty() {
            return Err(syn::Error::new(
                lit.span(),
                "`#[js(rename = \"..\")]` must not be empty",
            ));
        }
        if rename.is_some() {
            return Err(syn::Error::new(
                attr.span(),
                "duplicate `#[js(rename = \"..\")]` on parameter",
            ));
        }
        rename = Some(lit.value());
    }
    Ok(rename)
}

enum ResolvedSource {
    Module(String),
    Global,
}

fn resolve_component_binding(
    block: &ExternComponentsBlock,
    item: &ExternComponentItem,
    raw_name: &str,
    getter_ident: &Ident,
) -> syn::Result<TokenStream> {
    let source = if item.js_attr.global.is_some() {
        ResolvedSource::Global
    } else if let Some((_, mod_lit)) = &item.js_attr.module {
        if mod_lit.value().is_empty() {
            ResolvedSource::Global
        } else {
            ResolvedSource::Module(mod_lit.value())
        }
    } else if let Some(block_mod) = &block.module {
        ResolvedSource::Module(block_mod.value())
    } else {
        ResolvedSource::Global
    };

    let js_export_name = if let Some(def_span) = item.js_attr.default {
        if !matches!(source, ResolvedSource::Module(_)) {
            return Err(syn::Error::new(
                def_span,
                "`#[js(default)]` requires a `module = \"..\"` specifier on the block or item",
            ));
        }
        String::from("default")
    } else if let Some((_, name_lit)) = &item.js_attr.name {
        name_lit.value()
    } else {
        raw_name.to_owned()
    };

    Ok(match &source {
        ResolvedSource::Module(spec) => quote! {
            ::mires_react::__private::mires::js_bindings! {
                module = #spec;
                #[js(get = #js_export_name)]
                fn #getter_ident() -> ::mires_react::__private::mires::JsValue;
            }
        },
        ResolvedSource::Global => quote! {
            ::mires_react::__private::mires::js_bindings! {
                #[js(get = #js_export_name, global)]
                fn #getter_ident() -> ::mires_react::__private::mires::JsValue;
            }
        },
    })
}

const MAX_INLINE_OBJ_ENTRIES: usize = 12;

struct ExternBuilderLayout<'a> {
    builder: &'a Ident,
    missing: &'a Ident,
    set: &'a Ident,
    req_slots: &'a [Option<usize>],
    opt_slots: &'a [Option<usize>],
    req_fields: &'a [(Ident, String)],
    opt_fields: &'a [(Ident, String)],
    req_type_params: &'a [Ident],
    phantom_inits: &'a [TokenStream],
}

fn emit_extern_builder_setters(
    item: &ExternComponentItem,
    rename_mode: RenameProps,
    layout: &ExternBuilderLayout<'_>,
) -> (Vec<TokenStream>, Vec<TokenStream>) {
    let builder_ident = layout.builder;
    let missing_ident = layout.missing;
    let set_ident = layout.set;
    let cfg_attrs = &item.cfg_attrs;
    let mut required_impls = Vec::new();
    let mut optional_methods = Vec::new();

    for (idx, param) in item.params.iter().enumerate() {
        let field_ident = &param.ident;
        let raw_prop = strip_raw_ident(field_ident);
        let js_key = param
            .js_rename
            .clone()
            .unwrap_or_else(|| map_prop_key(&raw_prop, rename_mode));
        let lit_setter = format_ident!("__mires_lit_{raw_prop}");

        if let Some(target_slot) = layout.req_slots[idx] {
            let other_type_params: Vec<&Ident> = layout
                .req_type_params
                .iter()
                .enumerate()
                .filter(|(slot, _)| *slot != target_slot)
                .map(|(_, tp)| tp)
                .collect();
            let impl_generics = if other_type_params.is_empty() {
                quote! {}
            } else {
                quote! { <#(#other_type_params),*> }
            };
            let self_ty_args: Vec<TokenStream> = layout
                .req_type_params
                .iter()
                .enumerate()
                .map(|(slot, tp)| {
                    if slot == target_slot {
                        quote! { #missing_ident }
                    } else {
                        quote! { #tp }
                    }
                })
                .collect();
            let next_ty_args: Vec<TokenStream> = layout
                .req_type_params
                .iter()
                .enumerate()
                .map(|(slot, tp)| {
                    if slot == target_slot {
                        quote! { #set_ident }
                    } else {
                        quote! { #tp }
                    }
                })
                .collect();

            let setter_methods = emit_required_prop_methods(
                field_ident,
                &lit_setter,
                &js_key,
                &param.ty,
                target_slot,
                layout,
                &next_ty_args,
            );
            required_impls.push(quote! {
                #(#cfg_attrs)*
                impl #impl_generics #builder_ident<#(#self_ty_args),*> {
                    #setter_methods
                }
            });
        } else if let (Some(opt_slot), Some(inner_ty)) =
            (layout.opt_slots[idx], &param.option_inner)
        {
            let opt_field = &layout.opt_fields[opt_slot].0;
            optional_methods.push(emit_optional_prop_methods(
                field_ident,
                &lit_setter,
                &js_key,
                opt_field,
                inner_ty,
            ));
        }
    }

    (required_impls, optional_methods)
}

fn emit_extern_spread_method(
    req_type_params: &[Ident],
    req_fields: &[(Ident, String)],
    opt_fields: &[(Ident, String)],
    slot_trait_ident: &Ident,
) -> TokenStream {
    let req_spread_flushes: Vec<TokenStream> = req_type_params
        .iter()
        .zip(req_fields)
        .map(|(tp, (fid, js_key))| {
            quote! {
                if <#tp as #slot_trait_ident>::SET {
                    ::mires_react::__private::prop_set(&__mires_obj, #js_key, self.#fid);
                }
            }
        })
        .collect();
    let opt_spread_flushes: Vec<TokenStream> = opt_fields
        .iter()
        .map(|(fid, js_key)| {
            quote! {
                if let ::core::option::Option::Some(__mires_ov) = self.#fid {
                    ::mires_react::__private::prop_set(&__mires_obj, #js_key, __mires_ov);
                }
            }
        })
        .collect();
    let spread_where = if req_type_params.is_empty() {
        quote! {}
    } else {
        quote! { where #(#req_type_params: #slot_trait_ident,)* }
    };
    quote! {
        #[doc(hidden)]
        #[inline]
        #[allow(
            dead_code,
            reason = "called by rsx! {...spread} expansion on external components"
        )]
        pub fn __mires_spread(
            mut self,
            __mires_extra: impl ::core::convert::Into<::mires_react::__private::mires::JsValue>,
        ) -> Self
        #spread_where
        {
            let __mires_sp = match self.__mires_spread_obj {
                ::core::option::Option::Some(__mires_obj) => __mires_obj,
                ::core::option::Option::None => {
                    let __mires_obj = ::mires_react::__private::props_new();
                    #(#req_spread_flushes)*
                    #(#opt_spread_flushes)*
                    __mires_obj
                }
            };
            ::mires_react::__private::props_assign(&__mires_sp, __mires_extra);
            self.__mires_spread_obj = ::core::option::Option::Some(__mires_sp);
            self
        }
    }
}

fn emit_extern_component(
    block: &ExternComponentsBlock,
    item: &ExternComponentItem,
) -> syn::Result<TokenStream> {
    let comp_ident = &item.sig.ident;
    let raw_name = strip_raw_ident(comp_ident);
    let vis = &item.vis;
    let cfg_attrs = &item.cfg_attrs;
    let doc_attrs = &item.doc_attrs;

    let rename_mode = item
        .js_attr
        .rename_props
        .map_or(block.rename_props, |(_, mode)| mode);

    let getter_ident = format_ident!("__mires_ext_get_{raw_name}");
    let builder_ident = format_ident!("__MiresExtBuilder_{raw_name}");
    let missing_ident = format_ident!("__MiresExtMissing_{raw_name}");
    let set_ident = format_ident!("__MiresExtSet_{raw_name}");
    let slot_trait_ident = format_ident!("__MiresExtSlot_{raw_name}");
    let bindings_block = resolve_component_binding(block, item, &raw_name, &getter_ident)?;

    // Assign typestate generic parameters and builder storage fields to required/optional props.
    let mut req_slots: Vec<Option<usize>> = Vec::with_capacity(item.params.len());
    let mut opt_slots: Vec<Option<usize>> = Vec::with_capacity(item.params.len());
    let mut req_type_params: Vec<Ident> = Vec::new();
    let mut req_fields: Vec<(Ident, String)> = Vec::new();
    let mut opt_fields: Vec<(Ident, String)> = Vec::new();
    for p in &item.params {
        let raw_prop = strip_raw_ident(&p.ident);
        let js_key = p
            .js_rename
            .clone()
            .unwrap_or_else(|| map_prop_key(&raw_prop, rename_mode));
        if p.option_inner.is_some() {
            let slot = opt_fields.len();
            opt_fields.push((format_ident!("__mires_o{slot}"), js_key));
            req_slots.push(None);
            opt_slots.push(Some(slot));
        } else {
            let slot = req_type_params.len();
            req_type_params.push(format_ident!("__MiresReq{slot}"));
            req_fields.push((format_ident!("__mires_r{slot}"), js_key));
            req_slots.push(Some(slot));
            opt_slots.push(None);
        }
    }
    let has_required = !req_type_params.is_empty();

    let marker_structs = emit_extern_marker_structs(
        item,
        &raw_name,
        vis,
        cfg_attrs,
        &missing_ident,
        &set_ident,
        &slot_trait_ident,
        &req_slots,
    );

    let builder_generics = if has_required {
        quote! { <#(#req_type_params),*> }
    } else {
        quote! {}
    };
    let builder_req_field_decls: Vec<TokenStream> = req_fields
        .iter()
        .map(|(fid, _)| quote! { #fid: ::mires_react::__private::mires::JsValue })
        .collect();
    let builder_opt_field_decls: Vec<TokenStream> = opt_fields
        .iter()
        .map(|(fid, _)| quote! { #fid: ::core::option::Option<::mires_react::__private::mires::JsValue> })
        .collect();
    let builder_req_inits: Vec<TokenStream> = req_fields
        .iter()
        .map(|(fid, _)| quote! { #fid: ::mires_react::__private::mires::JsValue::undefined() })
        .collect();
    let builder_opt_inits: Vec<TokenStream> = opt_fields
        .iter()
        .map(|(fid, _)| quote! { #fid: ::core::option::Option::None })
        .collect();
    let builder_phantom_fields: Vec<TokenStream> = req_type_params
        .iter()
        .enumerate()
        .map(|(slot, tp)| {
            let fid = format_ident!("__mires_req_{slot}");
            quote! { #fid: ::core::marker::PhantomData<#tp> }
        })
        .collect();
    let builder_phantom_inits: Vec<TokenStream> = (0..req_type_params.len())
        .map(|slot| {
            let fid = format_ident!("__mires_req_{slot}");
            quote! { #fid: ::core::marker::PhantomData }
        })
        .collect();

    let init_builder_ty = if has_required {
        let missing_args = req_type_params.iter().map(|_| quote! { #missing_ident });
        quote! { #builder_ident<#(#missing_args),*> }
    } else {
        quote! { #builder_ident }
    };

    let layout = ExternBuilderLayout {
        builder: &builder_ident,
        missing: &missing_ident,
        set: &set_ident,
        req_slots: &req_slots,
        opt_slots: &opt_slots,
        req_fields: &req_fields,
        opt_fields: &opt_fields,
        req_type_params: &req_type_params,
        phantom_inits: &builder_phantom_inits,
    };
    let (required_impls, optional_methods) =
        emit_extern_builder_setters(item, rename_mode, &layout);

    let spread_method = emit_extern_spread_method(
        &req_type_params,
        &req_fields,
        &opt_fields,
        &slot_trait_ident,
    );

    let shared_impl = quote! {
        #(#cfg_attrs)*
        impl #builder_generics #builder_ident #builder_generics {
            #spread_method
            #(#optional_methods)*
        }
    };

    let build_impl = emit_extern_build_impl(item, &raw_name, cfg_attrs, &builder_generics, &layout);

    let declared_js_keys: Vec<String> = item
        .params
        .iter()
        .map(|param| {
            let raw_prop = strip_raw_ident(&param.ident);
            param
                .js_rename
                .clone()
                .unwrap_or_else(|| map_prop_key(&raw_prop, rename_mode))
        })
        .collect();
    let render_methods = emit_extern_render_methods(&getter_ident);
    let keyed_cached_body = emit_extern_keyed_cached_body(&declared_js_keys);
    let dom_stub_methods = crate::dom_island::emit_extern_dom_stub_methods();

    Ok(quote! {
        #(#cfg_attrs)*
        #bindings_block

        #marker_structs

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated external React component props builder"
        )]
        #vis struct #builder_ident #builder_generics {
            __mires_spread_obj: ::core::option::Option<::mires_react::__private::mires::JsObject>,
            #(#builder_req_field_decls,)*
            #(#builder_opt_field_decls,)*
            #(#builder_phantom_fields,)*
        }

        #(#required_impls)*
        #shared_impl

        #build_impl

        #(#cfg_attrs)*
        #(#doc_attrs)*
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "external React component marker matches JS component name"
        )]
        #vis struct #comp_ident {}

        #(#cfg_attrs)*
        impl #comp_ident {
            /// Returns the underlying external React component handle.
            #[inline]
            #[must_use]
            #[allow(dead_code, reason = "public escape hatch for passing external component as a value")]
            pub fn as_component() -> ::mires_react::Component {
                ::mires_react::Component::from_value(#getter_ident())
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_props_builder() -> #init_builder_ty {
                #builder_ident {
                    __mires_spread_obj: ::core::option::Option::None,
                    #(#builder_req_inits,)*
                    #(#builder_opt_inits,)*
                    #(#builder_phantom_inits,)*
                }
            }

            #render_methods

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by keyed-list macro expansion")]
            pub fn __mires_render_keyed_cached(
                cache: &::mires_react::__private::ActiveKeyedList<'_>,
                key: ::mires_react::__private::mires::JsValue,
                props: (::mires_react::__private::mires::JsObject, bool),
            ) -> ::mires_react::__private::Element {
                #keyed_cached_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render(
                props: (::mires_react::__private::mires::JsObject, bool),
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element {
                match key {
                    ::core::option::Option::Some(k) => Self::__mires_render_keyed(props, k),
                    ::core::option::Option::None => Self::__mires_render_unkeyed(props),
                }
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "external npm components fall back to react-dom/server during SSR")]
            pub fn __mires_ssr_render(
                _props: (::mires_react::__private::mires::JsObject, bool),
            ) -> ::mires_react::__private::SsrHtml {
                ::mires_react::__private::ssr_bailout()
            }

            #dom_stub_methods
        }
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "marker struct emission receives item, visibility, cfg attrs, and marker identifiers"
)]
fn emit_extern_marker_structs(
    item: &ExternComponentItem,
    raw_name: &str,
    vis: &syn::Visibility,
    cfg_attrs: &[Attribute],
    missing_ident: &Ident,
    set_ident: &Ident,
    slot_trait_ident: &Ident,
    req_slots: &[Option<usize>],
) -> TokenStream {
    if !req_slots.iter().any(Option::is_some) {
        return quote! {};
    }
    let mut req_traits = Vec::new();
    for (idx, param) in item.params.iter().enumerate() {
        if req_slots[idx].is_some() {
            let prop_raw = strip_raw_ident(&param.ident);
            let trait_ident = format_ident!("__MiresExtProp_{raw_name}_{prop_raw}");
            let diag_msg =
                format!("missing required prop `{prop_raw}` on component `<{raw_name} />`");
            let diag_label = format!("pass `{prop_raw}={{...}}` to `<{raw_name} />`");
            req_traits.push(quote! {
                #(#cfg_attrs)*
                #[doc(hidden)]
                #[diagnostic::on_unimplemented(
                    message = #diag_msg,
                    label = #diag_label
                )]
                #[allow(
                    non_camel_case_types,
                    dead_code,
                    reason = "diagnostic marker trait for missing required external component prop"
                )]
                #vis trait #trait_ident {}

                #(#cfg_attrs)*
                impl #trait_ident for #set_ident {}
            });
        }
    }
    quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "typestate marker for missing required external component prop"
        )]
        #vis struct #missing_ident {}

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "typestate marker for satisfied required external component prop"
        )]
        #vis struct #set_ident {}

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "compile-time slot state for external component spread flushing"
        )]
        #vis trait #slot_trait_ident {
            const SET: bool;
        }

        #(#cfg_attrs)*
        impl #slot_trait_ident for #missing_ident {
            const SET: bool = false;
        }

        #(#cfg_attrs)*
        impl #slot_trait_ident for #set_ident {
            const SET: bool = true;
        }

        #(#req_traits)*
    }
}

fn emit_extern_build_impl(
    item: &ExternComponentItem,
    raw_name: &str,
    cfg_attrs: &[Attribute],
    builder_generics: &TokenStream,
    layout: &ExternBuilderLayout<'_>,
) -> TokenStream {
    let builder_ident = layout.builder;
    let inline_count = layout.req_fields.len().min(MAX_INLINE_OBJ_ENTRIES);
    let obj_fn = format_ident!("obj{inline_count}");
    let inline_obj_args = layout.req_fields[..inline_count]
        .iter()
        .flat_map(|(fid, js_key)| [quote! { #js_key }, quote! { self.#fid }]);
    let overflow_req_sets = layout.req_fields[inline_count..]
        .iter()
        .map(|(fid, js_key)| {
            quote! {
                ::mires_react::__private::prop_set(&__mires_props, #js_key, self.#fid);
            }
        });
    let opt_sets = layout.opt_fields.iter().map(|(fid, js_key)| {
        quote! {
            if let ::core::option::Option::Some(__mires_ov) = self.#fid {
                ::mires_react::__private::prop_set(&__mires_props, #js_key, __mires_ov);
            }
        }
    });
    let build_body = quote! {
        match self.__mires_spread_obj {
            ::core::option::Option::Some(__mires_sp) => (__mires_sp, true),
            ::core::option::Option::None => {
                let __mires_props = ::mires_react::__private::#obj_fn(#(#inline_obj_args),*);
                #(#overflow_req_sets)*
                #(#opt_sets)*
                (__mires_props, false)
            }
        }
    };

    if !layout.req_type_params.is_empty() {
        let mut where_preds = Vec::new();
        for (idx, param) in item.params.iter().enumerate() {
            if let Some(slot) = layout.req_slots[idx] {
                let tp = &layout.req_type_params[slot];
                let prop_raw = strip_raw_ident(&param.ident);
                let trait_ident = format_ident!("__MiresExtProp_{raw_name}_{prop_raw}");
                where_preds.push(quote! { #tp: #trait_ident });
            }
        }
        quote! {
            #(#cfg_attrs)*
            impl #builder_generics #builder_ident #builder_generics {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(dead_code, reason = "called by rsx! macro expansion")]
                pub fn build(self) -> (::mires_react::__private::mires::JsObject, bool)
                where
                    #(#where_preds,)*
                {
                    #build_body
                }
            }
        }
    } else {
        quote! {
            #(#cfg_attrs)*
            impl #builder_ident {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(dead_code, reason = "called by rsx! macro expansion")]
                pub fn build(self) -> (::mires_react::__private::mires::JsObject, bool) {
                    #build_body
                }
            }
        }
    }
}

fn emit_extern_keyed_cached_body(js_keys: &[String]) -> TokenStream {
    let val_vars: Vec<Ident> = (0..js_keys.len())
        .map(|i| format_ident!("__mires_v{i}", span = Span::mixed_site()))
        .collect();

    let (read_stmts, hit_cond, entry_arr) = if js_keys.is_empty() {
        (
            quote! {},
            quote! { !__mires_prev.is_undefined() },
            crate::memo::emit_js_array_expr(&[quote! { __mires_el.as_value() }]),
        )
    } else {
        let gets = js_keys.iter().zip(&val_vars).map(|(k, v)| {
            quote! {
                let #v = ::mires_react::__private::mires::js_prop_get(__mires_obj, #k);
            }
        });
        let eq_checks = val_vars.iter().enumerate().map(|(i, v)| {
            let slot = (1 + i) as u32;
            quote! {
                ::mires_react::__private::mires::js_slot_get(__mires_prev, #slot).strictly_equals(#v)
            }
        });
        let mut elems = Vec::with_capacity(1 + val_vars.len());
        elems.push(quote! { __mires_el.as_value() });
        for v in &val_vars {
            elems.push(quote! { #v });
        }
        (
            quote! {
                let __mires_obj = props.0.as_value();
                #(#gets)*
            },
            quote! { !__mires_prev.is_undefined() && #(#eq_checks)&&* },
            crate::memo::emit_js_array_expr(&elems),
        )
    };

    quote! {
        #[allow(unexpected_cfgs, reason = "mires target cfg")]
        {
            #[cfg(not(all(mires, not(debug_assertions))))]
            {
                let _ = cache;
                Self::__mires_render_keyed(props, key)
            }
            #[cfg(all(mires, not(debug_assertions)))]
            {
                if props.1 {
                    return Self::__mires_render_keyed(props, key);
                }
                let __mires_prev = cache.get_prev(key);
                #read_stmts
                if #hit_cond {
                    cache.touch_hit(key);
                    return ::mires_react::__private::KeyedCache::entry_element(__mires_prev);
                }
                let __mires_el = Self::__mires_render_keyed(props, key);
                cache.put_next(key, #entry_arr);
                __mires_el
            }
        }
    }
}

fn emit_extern_render_methods(getter_ident: &Ident) -> TokenStream {
    quote! {
        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! macro expansion")]
        pub fn __mires_render_unkeyed(
            props: (::mires_react::__private::mires::JsObject, bool),
        ) -> ::mires_react::__private::Element {
            ::mires_react::__private::jsx_type_unkeyed(#getter_ident(), props.0)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! macro expansion")]
        pub fn __mires_render_keyed(
            props: (::mires_react::__private::mires::JsObject, bool),
            key: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element {
            ::mires_react::__private::jsx_type_keyed(#getter_ident(), props.0, key)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
        pub fn __mires_render_boundary_unkeyed(
            props: (::mires_react::__private::mires::JsObject, bool),
        ) -> ::mires_react::__private::Element {
            Self::__mires_render_unkeyed(props)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
        pub fn __mires_render_boundary_keyed(
            props: (::mires_react::__private::mires::JsObject, bool),
            key: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element {
            Self::__mires_render_keyed(props, key)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion (jsxs)")]
        pub fn __mires_render_many_unkeyed(
            props: (::mires_react::__private::mires::JsObject, bool),
        ) -> ::mires_react::__private::Element {
            ::mires_react::__private::jsxs_type_unkeyed(#getter_ident(), props.0)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion (jsxs)")]
        pub fn __mires_render_many_keyed(
            props: (::mires_react::__private::mires::JsObject, bool),
            key: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element {
            ::mires_react::__private::jsxs_type_keyed(#getter_ident(), props.0, key)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
        pub fn __mires_render_boundary_many_unkeyed(
            props: (::mires_react::__private::mires::JsObject, bool),
        ) -> ::mires_react::__private::Element {
            Self::__mires_render_many_unkeyed(props)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
        pub fn __mires_render_boundary_many_keyed(
            props: (::mires_react::__private::mires::JsObject, bool),
            key: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element {
            Self::__mires_render_many_keyed(props, key)
        }
    }
}

fn emit_required_prop_methods(
    field_ident: &Ident,
    lit_setter: &Ident,
    js_key: &str,
    ty: &Type,
    target_slot: usize,
    layout: &ExternBuilderLayout<'_>,
    next_ty_args: &[TokenStream],
) -> TokenStream {
    let builder_ident = layout.builder;
    let phantom_inits = layout.phantom_inits;
    let ret_ty = quote! { #builder_ident<#(#next_ty_args),*> };
    let req_forwards: Vec<TokenStream> = layout
        .req_fields
        .iter()
        .enumerate()
        .map(|(slot, (fid, _))| {
            if slot == target_slot {
                quote! { #fid: __mires_val }
            } else {
                quote! { #fid: self.#fid }
            }
        })
        .collect();
    let opt_forwards: Vec<TokenStream> = layout
        .opt_fields
        .iter()
        .map(|(fid, _)| quote! { #fid: self.#fid })
        .collect();
    let store_and_ret = quote! {
        if let ::core::option::Option::Some(ref __mires_sp) = self.__mires_spread_obj {
            ::mires_react::__private::prop_set(__mires_sp, #js_key, __mires_val);
        }
        #builder_ident {
            __mires_spread_obj: self.__mires_spread_obj,
            #(#req_forwards,)*
            #(#opt_forwards,)*
            #(#phantom_inits,)*
        }
    };

    if is_react_node_type(ty) {
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required ReactNode prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::mires_react::__private::IntoReactNode,
            ) -> #ret_ty {
                let __mires_val = __mires_value.into_react_node().as_value();
                #store_and_ret
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required string-literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> #ret_ty {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_style_type(ty) {
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required Style prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::mires_react::__private::IntoStyle,
            ) -> #ret_ty {
                let __mires_val = __mires_value.into_style();
                #store_and_ret
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required Style literal prop setter")]
            pub fn #lit_setter<__MiresS: ::mires_react::__private::IntoStyle>(
                self,
                __mires_value: __MiresS,
            ) -> #ret_ty {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_callback_type(ty) {
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required Callback prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::core::convert::Into<#ty>,
            ) -> #ret_ty {
                let __mires_cb: #ty = ::core::convert::Into::into(__mires_value);
                let __mires_val = ::mires_react::__private::callback_to_js(__mires_cb);
                #store_and_ret
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required literal prop setter")]
            pub fn #lit_setter<__MiresS: ::core::convert::Into<#ty>>(
                self,
                __mires_value: __MiresS,
            ) -> #ret_ty {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_f64_type(ty) {
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required numeric prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::mires_react::__private::IntoJsNum,
            ) -> #ret_ty {
                let __mires_num: f64 = ::mires_react::__private::IntoJsNum::into_js_num(__mires_value);
                let __mires_val = ::mires_react::__private::mires::JsValue::erase(__mires_num);
                #store_and_ret
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required literal prop setter")]
            pub fn #lit_setter<__MiresS: ::mires_react::__private::IntoJsNum>(
                self,
                __mires_value: __MiresS,
            ) -> #ret_ty {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_num_or_str_type(ty) {
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required NumOrStr prop setter")]
            pub fn #field_ident(
                self,
                __mires_value: impl ::core::convert::Into<::mires_react::__private::NumOrStr>,
            ) -> #ret_ty {
                let __mires_ns: ::mires_react::__private::NumOrStr =
                    ::core::convert::Into::into(__mires_value);
                let __mires_val = __mires_ns.as_value();
                #store_and_ret
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component required NumOrStr literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> #ret_ty {
                self.#field_ident(__mires_value)
            }
        };
    }

    let (lts, named_ty) = inject_elided_lifetimes(ty);
    let lt_params = if lts.is_empty() {
        quote! {}
    } else {
        quote! { <#(#lts),*> }
    };
    let lit_generics = if lts.is_empty() {
        quote! { <__MiresS: ::core::convert::Into<#named_ty>> }
    } else {
        quote! { <#(#lts,)* __MiresS: ::core::convert::Into<#named_ty>> }
    };

    quote! {
        #[doc(hidden)]
        #[inline(always)]
        #[allow(dead_code, non_snake_case, reason = "generated external component required prop setter")]
        pub fn #field_ident #lt_params(self, __mires_value: #named_ty) -> #ret_ty {
            let __mires_val = {
                let __mires_ep = __mires_value;
                ::mires_react::__private::extern_prop_probe(&__mires_ep).into_extern_prop(__mires_ep)
            };
            #store_and_ret
        }

        #[doc(hidden)]
        #[inline(always)]
        #[allow(dead_code, non_snake_case, reason = "generated external component required string-literal prop setter")]
        pub fn #lit_setter #lit_generics(self, __mires_value: __MiresS) -> #ret_ty {
            self.#field_ident(::core::convert::Into::into(__mires_value))
        }
    }
}

fn emit_opt_prop_store(opt_field: &Ident, js_key: &str, val_expr: TokenStream) -> TokenStream {
    quote! {
        let __mires_val = #val_expr;
        if let ::core::option::Option::Some(ref __mires_sp) = self.__mires_spread_obj {
            ::mires_react::__private::prop_set(__mires_sp, #js_key, __mires_val);
        } else {
            self.#opt_field = ::core::option::Option::Some(__mires_val);
        }
    }
}

fn emit_optional_prop_methods(
    field_ident: &Ident,
    lit_setter: &Ident,
    js_key: &str,
    opt_field: &Ident,
    inner_ty: &Type,
) -> TokenStream {
    if is_react_node_type(inner_ty) {
        let store = emit_opt_prop_store(
            opt_field,
            js_key,
            quote! { __mires_value.into_react_node().as_value() },
        );
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional ReactNode prop setter")]
            pub fn #field_ident(
                mut self,
                __mires_value: impl ::mires_react::__private::IntoReactNode,
            ) -> Self {
                #store
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional string-literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> Self {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_style_type(inner_ty) {
        let store = emit_opt_prop_store(opt_field, js_key, quote! { __mires_style });
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional Style prop setter")]
            pub fn #field_ident(
                mut self,
                __mires_value: impl ::mires_react::__private::IntoStyle,
            ) -> Self {
                let __mires_style = __mires_value.into_style();
                if !__mires_style.is_undefined() {
                    #store
                }
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional Style literal prop setter")]
            pub fn #lit_setter<__MiresS: ::mires_react::__private::IntoStyle>(
                self,
                __mires_value: __MiresS,
            ) -> Self {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_callback_type(inner_ty) {
        let store = emit_opt_prop_store(
            opt_field,
            js_key,
            quote! { ::mires_react::__private::callback_to_js(__mires_cb) },
        );
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional Callback prop setter")]
            pub fn #field_ident<
                __MiresM,
                __MiresV: ::mires_react::__private::IntoOptionalCallback<#inner_ty, __MiresM>,
            >(
                mut self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_cb) =
                    ::mires_react::__private::IntoOptionalCallback::into_optional_callback(
                        __mires_value,
                    )
                {
                    #store
                }
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional literal prop setter")]
            pub fn #lit_setter<__MiresS: ::core::convert::Into<#inner_ty>>(
                self,
                __mires_value: __MiresS,
            ) -> Self {
                let __mires_cb: #inner_ty = ::core::convert::Into::into(__mires_value);
                self.#field_ident(::core::option::Option::Some(__mires_cb))
            }
        };
    }

    if is_owned_string_type(inner_ty) {
        let store = emit_opt_prop_store(opt_field, js_key, quote! { __mires_s });
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional String prop setter")]
            pub fn #field_ident<
                __MiresM,
                __MiresV: ::mires_react::__private::IntoOptionalString<__MiresM>,
            >(
                mut self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_s) =
                    ::mires_react::__private::IntoOptionalString::into_optional_string(
                        __mires_value,
                    )
                {
                    #store
                }
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional String literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> Self {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_f64_type(inner_ty) {
        let store = emit_opt_prop_store(
            opt_field,
            js_key,
            quote! { ::mires_react::__private::mires::JsValue::erase(__mires_num) },
        );
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional numeric prop setter")]
            pub fn #field_ident<
                __MiresM,
                __MiresV: ::mires_react::__private::IntoOptionalJsNum<__MiresM>,
            >(
                mut self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_num) =
                    ::mires_react::__private::IntoOptionalJsNum::into_optional_js_num(__mires_value)
                {
                    #store
                }
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional numeric literal prop setter")]
            pub fn #lit_setter<__MiresS: ::mires_react::__private::IntoJsNum>(
                self,
                __mires_value: __MiresS,
            ) -> Self {
                self.#field_ident(__mires_value)
            }
        };
    }

    if is_num_or_str_type(inner_ty) {
        let store = emit_opt_prop_store(opt_field, js_key, quote! { __mires_ns });
        return quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional NumOrStr prop setter")]
            pub fn #field_ident<
                __MiresM,
                __MiresV: ::mires_react::__private::IntoOptionalNumOrStr<__MiresM>,
            >(
                mut self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_ns) =
                    ::mires_react::__private::IntoOptionalNumOrStr::into_optional_num_or_str(
                        __mires_value,
                    )
                {
                    #store
                }
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, non_snake_case, reason = "generated external component optional NumOrStr literal prop setter")]
            pub fn #lit_setter(self, __mires_value: &str) -> Self {
                self.#field_ident(__mires_value)
            }
        };
    }

    let (lts, named_inner) = inject_elided_lifetimes(inner_ty);
    let val_generics = if lts.is_empty() {
        quote! { <__MiresV: ::core::convert::Into<::core::option::Option<#named_inner>>> }
    } else {
        quote! { <#(#lts,)* __MiresV: ::core::convert::Into<::core::option::Option<#named_inner>>> }
    };
    let lit_generics = if lts.is_empty() {
        quote! { <__MiresS: ::core::convert::Into<#named_inner>> }
    } else {
        quote! { <#(#lts,)* __MiresS: ::core::convert::Into<#named_inner>> }
    };
    let store = emit_opt_prop_store(
        opt_field,
        js_key,
        quote! {{
            let __mires_ep = __mires_v;
            ::mires_react::__private::extern_prop_probe(&__mires_ep).into_extern_prop(__mires_ep)
        }},
    );

    quote! {
        #[doc(hidden)]
        #[inline(always)]
        #[allow(dead_code, non_snake_case, reason = "generated external component optional prop setter")]
        pub fn #field_ident #val_generics(mut self, __mires_value: __MiresV) -> Self {
            if let ::core::option::Option::Some(__mires_v) =
                ::core::convert::Into::into(__mires_value)
            {
                #store
            }
            self
        }

        #[doc(hidden)]
        #[inline(always)]
        #[allow(dead_code, non_snake_case, reason = "generated external component optional string-literal prop setter")]
        pub fn #lit_setter #lit_generics(self, __mires_value: __MiresS) -> Self {
            let __mires_v: #named_inner = ::core::convert::Into::into(__mires_value);
            self.#field_ident(::core::option::Option::Some(__mires_v))
        }
    }
}

fn map_prop_key(rust_name: &str, mode: RenameProps) -> String {
    match mode {
        RenameProps::None => rust_name.to_owned(),
        RenameProps::CamelCase => {
            if rust_name == "class" {
                return String::from("className");
            }
            if rust_name == "for" || rust_name == "html_for" {
                return String::from("htmlFor");
            }
            snake_to_camel(rust_name)
        }
    }
}

fn snake_to_camel(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut upper_next = false;
    for ch in input.chars() {
        if ch == '_' {
            if !out.is_empty() {
                upper_next = true;
            }
        } else if upper_next {
            out.push(ch.to_ascii_uppercase());
            upper_next = false;
        } else {
            out.push(ch);
        }
    }
    out
}

fn strip_raw_ident(ident: &Ident) -> String {
    let raw = ident.to_string();
    raw.strip_prefix("r#").unwrap_or(&raw).to_owned()
}

fn unwrap_type_group(mut ty: &Type) -> &Type {
    while let Type::Group(g) = ty {
        ty = &g.elem;
    }
    ty
}

fn option_inner_type(ty: &Type) -> Option<&Type> {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return None;
    };
    if tp.qself.is_some() {
        return None;
    }
    let segs: Vec<&syn::PathSegment> = tp.path.segments.iter().collect();
    let ok = match segs.as_slice() {
        [s] => s.ident == "Option",
        [a, b] => a.ident == "option" && b.ident == "Option",
        [a, b, c] => {
            (a.ident == "core" || a.ident == "std") && b.ident == "option" && c.ident == "Option"
        }
        _ => false,
    };
    if !ok {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &segs.last()?.arguments else {
        return None;
    };
    if args.args.len() != 1 {
        return None;
    }
    match args.args.first() {
        Some(GenericArgument::Type(inner)) => Some(inner),
        _ => None,
    }
}

fn type_last_ident_matches(ty: &Type, target: &str) -> bool {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return false;
    };
    tp.qself.is_none()
        && tp
            .path
            .segments
            .last()
            .is_some_and(|seg| seg.ident == target)
}

fn is_element_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "Element")
}

fn is_react_node_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "ReactNode")
}

fn is_style_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "Style")
}

fn is_callback_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "Callback")
}

fn is_f64_type(ty: &Type) -> bool {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return false;
    };
    tp.qself.is_none()
        && tp.path.segments.len() == 1
        && tp.path.segments[0].ident == "f64"
        && tp.path.segments[0].arguments.is_empty()
}

fn is_num_or_str_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "NumOrStr")
}

fn is_owned_string_type(ty: &Type) -> bool {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return false;
    };
    if tp.qself.is_some() {
        return false;
    }
    let segs: Vec<&syn::PathSegment> = tp.path.segments.iter().collect();
    match segs.as_slice() {
        [s] => s.ident == "String" && s.arguments.is_empty(),
        [a, b] => a.ident == "string" && b.ident == "String" && b.arguments.is_empty(),
        [a, b, c] => {
            (a.ident == "std" || a.ident == "alloc")
                && b.ident == "string"
                && c.ident == "String"
                && c.arguments.is_empty()
        }
        _ => false,
    }
}

/// Replaces elided reference lifetimes (`&str`, `&[T]`) with explicit named lifetimes so they are
/// valid inside generic bounds like `Into<Option<&'__mires_lt0 str>>`.
fn inject_elided_lifetimes(ty: &Type) -> (Vec<Lifetime>, Type) {
    let mut lifetimes = Vec::new();
    let rewritten = rewrite_elided_lt(ty, &mut lifetimes);
    (lifetimes, rewritten)
}

fn rewrite_elided_lt(ty: &Type, out: &mut Vec<Lifetime>) -> Type {
    match ty {
        Type::Reference(r) => {
            let mut r = r.clone();
            if r.lifetime.is_none() {
                let lt = Lifetime::new(&format!("'__mires_lt{}", out.len()), r.and_token.span());
                out.push(lt.clone());
                r.lifetime = Some(lt);
            }
            *r.elem = rewrite_elided_lt(&r.elem, out);
            Type::Reference(r)
        }
        Type::Path(tp) => {
            let mut tp = tp.clone();
            for seg in &mut tp.path.segments {
                if let PathArguments::AngleBracketed(ab) = &mut seg.arguments {
                    for arg in &mut ab.args {
                        if let GenericArgument::Type(inner) = arg {
                            *inner = rewrite_elided_lt(inner, out);
                        }
                    }
                }
            }
            Type::Path(tp)
        }
        Type::Tuple(t) => {
            let mut t = t.clone();
            for elem in &mut t.elems {
                *elem = rewrite_elided_lt(elem, out);
            }
            Type::Tuple(t)
        }
        Type::Slice(s) => {
            let mut s = s.clone();
            *s.elem = rewrite_elided_lt(&s.elem, out);
            Type::Slice(s)
        }
        Type::Array(a) => {
            let mut a = a.clone();
            *a.elem = rewrite_elided_lt(&a.elem, out);
            Type::Array(a)
        }
        Type::Paren(p) => {
            let mut p = p.clone();
            *p.elem = rewrite_elided_lt(&p.elem, out);
            Type::Paren(p)
        }
        Type::Group(g) => {
            let mut g = g.clone();
            *g.elem = rewrite_elided_lt(&g.elem, out);
            Type::Group(g)
        }
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand_ok(src: &str) -> String {
        let ts: TokenStream = src.parse().expect("input lexes");
        let expanded = expand_extern_components(ts).expect("extern_components! expands");
        syn::parse2::<syn::File>(expanded.clone()).expect("expansion parses as valid Rust");
        let text = expanded.to_string();
        assert!(
            !text.contains("unsafe"),
            "extern_components! must never emit `unsafe`:\n{text}"
        );
        text
    }

    fn expand_err(src: &str) -> String {
        let ts: TokenStream = src.parse().expect("input lexes");
        expand_extern_components(ts)
            .expect_err("expected extern_components! to fail")
            .to_string()
    }

    #[test]
    fn expands_named_default_compound_and_global_components() {
        let out = expand_ok(
            r#"
            module = "@mui/material";

            #[js(name = "Button")]
            pub fn MuiButton(
                variant: Option<&str>,
                disabled: Option<bool>,
                #[js(rename = "aria-label")]
                aria_label: Option<&str>,
                on_click: Option<Callback<MouseEvent>>,
                children: ReactNode,
            );

            #[js(default, module = "@mui/material/TextField")]
            pub fn TextField(label: &str, value: String) -> Element;

            #[js(name = "Dialog.Trigger", module = "@radix-ui/react-dialog")]
            pub fn DialogTrigger(as_child: Option<bool>, children: ReactNode);

            #[js(global, name = "LegacyWidget")]
            pub fn LegacyWidget(title: String);
            "#,
        );

        assert!(out.contains(r#"module = "@mui/material""#), "{out}");
        assert!(out.contains(r#"get = "Button""#), "{out}");
        assert!(out.contains(r#""variant""#), "{out}");
        assert!(out.contains(r#""disabled""#), "{out}");
        assert!(out.contains(r#""aria-label""#), "{out}");
        assert!(out.contains(r#""onClick""#), "{out}");
        assert!(out.contains("callback_to_js"), "{out}");
        assert!(
            out.contains(r#"module = "@mui/material/TextField""#),
            "{out}"
        );
        assert!(out.contains(r#"get = "default""#), "{out}");
        assert!(out.contains(r#"get = "Dialog.Trigger""#), "{out}");
        assert!(out.contains(r#""asChild""#), "{out}");
        assert!(out.contains(r#"get = "LegacyWidget" , global"#), "{out}");
        assert!(out.contains("pub fn as_component ()"), "{out}");
        assert!(out.contains("pub fn __mires_spread"), "{out}");
        assert!(out.contains("ssr_bailout ()"), "{out}");
        assert!(!out.contains("marshal_prop_val"), "{out}");
        assert!(out.contains("extern_prop_probe (& __mires_ep)"), "{out}");
        assert!(out.contains(". into_extern_prop (__mires_ep)"), "{out}");
        assert!(out.contains("__mires_spread_obj"), "{out}");
        assert!(out.contains("__MiresExtSlot_MuiButton"), "{out}");
        assert!(
            out.contains(":: mires_react :: __private :: obj1 (\"children\""),
            "{out}"
        );
        assert!(
            out.contains(":: mires_react :: __private :: obj2 (\"label\""),
            "{out}"
        );
        assert!(out.contains("cache . touch_hit (key)"), "{out}");
    }

    #[test]
    fn extern_components_pack_required_props_via_obj_helpers_and_zero_cell_probe() {
        let out = expand_ok(
            r#"
            module = "./widgets.js";

            pub fn Empty();
            pub fn Switcher(selected: String, pick: Callback<String>);
            pub fn Grid(data: JsValue, selected: String, pick: Callback<String>, dense: Option<bool>);
            pub fn Thirteen(
                p1: String, p2: String, p3: String, p4: String,
                p5: String, p6: String, p7: String, p8: String,
                p9: String, p10: String, p11: String, p12: String,
                p13: String,
            );
            "#,
        );

        assert!(
            out.contains(":: mires_react :: __private :: obj0 ()"),
            "{out}"
        );
        assert!(
            out.contains(":: mires_react :: __private :: obj2 (\"selected\" , self . __mires_r0 , \"pick\" , self . __mires_r1)"),
            "{out}"
        );
        assert!(
            out.contains(":: mires_react :: __private :: obj3 (\"data\" , self . __mires_r0 , \"selected\" , self . __mires_r1 , \"pick\" , self . __mires_r2)"),
            "{out}"
        );
        assert!(
            out.contains(
                "if let :: core :: option :: Option :: Some (__mires_ov) = self . __mires_o0"
            ),
            "{out}"
        );
        assert!(
            out.contains(":: mires_react :: __private :: obj12 (\"p1\""),
            "{out}"
        );
        assert!(
            out.contains("prop_set (& __mires_obj , \"p13\" , self . __mires_r12)"),
            "{out}"
        );
        assert!(
            out.contains("extern_prop_probe (& __mires_ep) . into_extern_prop (__mires_ep)"),
            "{out}"
        );
        assert!(!out.contains(". into_extern_prop ()"), "{out}");
    }

    #[test]
    fn extern_components_use_zero_boxing_numeric_props_and_wide_keyed_cache() {
        let out = expand_ok(
            r#"
            module = "charts";

            pub fn WideChart(
                width: f64,
                height: Option<f64>,
                a: String,
                b: String,
                c: String,
                d: String,
                e: String,
                f: String,
                g: String,
                h: String,
                i: String,
                j: String,
                k: String,
                l: String,
                m: String,
                n: String,
                o: String,
            );
            "#,
        );
        assert!(!out.contains("marshal_prop_val"), "{out}");
        assert!(out.contains("JsValue :: erase (__mires_num)"), "{out}");
        assert!(out.contains("extern_prop_probe"), "{out}");
        assert!(out.contains("if props . 1"), "{out}");
        assert!(out.contains("cache . touch_hit (key)"), "{out}");
        assert!(
            out.contains("JsArray :: < :: mires_react :: __private :: mires :: JsValue > :: new ()"),
            "extern component with >15 props should build KeyedCache entry via JsArray::new:\n{out}"
        );
    }

    #[test]
    fn rejects_invalid_extern_components_syntax() {
        assert!(expand_err(r#"#[js(default)] pub fn Orphan();"#)
            .contains("requires a `module = \"..\"` specifier"));
        assert!(
            expand_err(r#"module = "lib"; #[js(default, name = "X")] pub fn Both();"#)
                .contains("cannot combine `name = \"..\"` and `default`")
        );
        assert!(
            expand_err(r#"module = "lib"; #[js(global, module = "x")] pub fn Both();"#)
                .contains("cannot combine `global`")
        );
        assert!(
            expand_err(r#"module = "lib"; pub fn Bad(key: String);"#).contains("`key` is reserved")
        );
        assert!(expand_err(r#"module = "lib"; pub fn Bad() -> u32;"#).contains("return `Element`"));
    }
}
