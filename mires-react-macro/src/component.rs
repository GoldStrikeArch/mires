//! Implementation of the `#[component]` procedural attribute macro for `mires-react`.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{
    Attribute, FnArg, GenericArgument, Ident, ItemFn, LitStr, Pat, PathArguments, Token, Type,
};

/// Expands `#[component(...)]` on a React component function.
pub(crate) fn expand_component(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let parsed_attr: ComponentAttr = syn::parse2(attr)?;
    let item_fn: ItemFn = syn::parse2(item)?;

    validate_signature(&item_fn)?;
    let params = extract_params(&item_fn)?;
    validate_export_arity(&parsed_attr, &item_fn, &params)?;

    let fn_ident = &item_fn.sig.ident;
    let fn_raw_name = strip_raw_ident(fn_ident);
    let display_name = parsed_attr.display_name(&fn_raw_name);
    let refresh_suffix = format!("::{display_name}");
    let vis = &item_fn.vis;
    let cfg_attrs: Vec<&Attribute> = item_fn
        .attrs
        .iter()
        .filter(|a| a.path().is_ident("cfg"))
        .collect();

    let js_export_attr = build_js_export_attr(&parsed_attr, &fn_raw_name);
    let support_tokens = if params.is_empty() {
        emit_zero_param_support(
            vis,
            fn_ident,
            &fn_raw_name,
            &display_name,
            &refresh_suffix,
            &cfg_attrs,
        )
    } else {
        emit_props_support(
            vis,
            fn_ident,
            &fn_raw_name,
            &display_name,
            &refresh_suffix,
            &params,
            &cfg_attrs,
        )
    };

    Ok(quote! {
        #js_export_attr
        #[allow(
            non_snake_case,
            reason = "React component functions use PascalCase"
        )]
        #item_fn

        #support_tokens
    })
}

/// Export configuration parsed from `#[component(...)]`.
#[derive(Default)]
struct ComponentAttr {
    export: Option<ExportSpec>,
    chunk: Option<(Span, LitStr)>,
    role: Option<(Span, LitStr)>,
}

enum ExportSpec {
    Named(Option<LitStr>),
    Default,
}

impl ComponentAttr {
    fn is_exported(&self) -> bool {
        self.export.is_some()
    }

    fn display_name(&self, fn_name: &str) -> String {
        match &self.export {
            Some(ExportSpec::Named(Some(lit))) => lit.value(),
            _ => fn_name.to_owned(),
        }
    }
}

enum AttrEntry {
    Export(Span, Option<LitStr>),
    ExportDefault(Span),
    Chunk(Span, LitStr),
    Role(Span, LitStr),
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
            "role" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`role` in `#[component(...)]` requires a role string, \
                         e.g. `#[component(export, chunk = \"counter\", role = \"island\")]`",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                if lit.value().is_empty() {
                    return Err(syn::Error::new(
                        lit.span(),
                        "`role` in `#[component(...)]` must not be empty",
                    ));
                }
                Ok(Self::Role(key.span(), lit))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[component]` argument `{other}`; expected `export`, \
                     `export = \"Name\"`, `export_default`, `chunk = \"..\"`, or `role = \"..\"`"
                ),
            )),
        }
    }
}

impl Parse for ComponentAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut out = Self::default();
        if input.is_empty() {
            return Ok(out);
        }

        for entry in Punctuated::<AttrEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                AttrEntry::Export(span, custom_name) => {
                    if let Some(existing) = &out.export {
                        let msg = match existing {
                            ExportSpec::Named(_) => "duplicate `export` in `#[component(...)]`",
                            ExportSpec::Default => {
                                "cannot combine `export` and `export_default` in `#[component(...)]`"
                            }
                        };
                        return Err(syn::Error::new(span, msg));
                    }
                    out.export = Some(ExportSpec::Named(custom_name));
                }
                AttrEntry::ExportDefault(span) => {
                    if let Some(existing) = &out.export {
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
                    out.export = Some(ExportSpec::Default);
                }
                AttrEntry::Chunk(span, lit) => {
                    if out.chunk.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `chunk` in `#[component(...)]`",
                        ));
                    }
                    out.chunk = Some((span, lit));
                }
                AttrEntry::Role(span, lit) => {
                    if out.role.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `role` in `#[component(...)]`",
                        ));
                    }
                    out.role = Some((span, lit));
                }
            }
        }

        if let (None, Some((chunk_span, _))) = (&out.export, &out.chunk) {
            return Err(syn::Error::new(
                *chunk_span,
                "`chunk` in `#[component(...)]` requires `export` or `export_default`",
            ));
        }
        if let (None, Some((role_span, _))) = (&out.export, &out.role) {
            return Err(syn::Error::new(
                *role_span,
                "`role` in `#[component(...)]` requires `export` or `export_default`",
            ));
        }
        if let (None, Some((role_span, _))) = (&out.chunk, &out.role) {
            return Err(syn::Error::new(
                *role_span,
                "`role` in `#[component(...)]` requires `chunk = \"..\"`",
            ));
        }

        Ok(out)
    }
}

struct ComponentParam<'a> {
    ident: Ident,
    ty: &'a Type,
    option_inner: Option<&'a Type>,
}

impl ComponentParam<'_> {
    fn is_optional(&self) -> bool {
        self.option_inner.is_some()
    }
}

fn strip_raw_ident(ident: &Ident) -> String {
    let raw = ident.to_string();
    raw.strip_prefix("r#").unwrap_or(&raw).to_owned()
}

fn validate_signature(item_fn: &ItemFn) -> syn::Result<()> {
    let sig = &item_fn.sig;
    if let Some(kw) = &sig.asyncness {
        return Err(syn::Error::new(
            kw.span(),
            "`#[component]` does not support `async fn`; React components must be synchronous functions",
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
    if !sig.generics.params.is_empty() {
        return Err(syn::Error::new(
            sig.generics.span(),
            "`#[component]` does not support generic parameters",
        ));
    }
    Ok(())
}

fn extract_params(item_fn: &ItemFn) -> syn::Result<Vec<ComponentParam<'_>>> {
    let mut params = Vec::with_capacity(item_fn.sig.inputs.len());
    for arg in &item_fn.sig.inputs {
        match arg {
            FnArg::Receiver(recv) => {
                return Err(syn::Error::new(
                    recv.span(),
                    "`#[component]` functions cannot take a `self` receiver",
                ));
            }
            FnArg::Typed(pat_type) => {
                let ident = match pat_type.pat.as_ref() {
                    Pat::Ident(pat_ident)
                        if pat_ident.by_ref.is_none() && pat_ident.subpat.is_none() =>
                    {
                        pat_ident.ident.clone()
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
                let ty = pat_type.ty.as_ref();
                let option_inner = option_inner_type(ty);
                params.push(ComponentParam {
                    ident,
                    ty,
                    option_inner,
                });
            }
        }
    }
    Ok(params)
}

fn validate_export_arity(
    attr: &ComponentAttr,
    item_fn: &ItemFn,
    params: &[ComponentParam<'_>],
) -> syn::Result<()> {
    if !attr.is_exported() || params.len() <= 1 {
        return Ok(());
    }
    let span = item_fn
        .sig
        .inputs
        .iter()
        .nth(1)
        .map_or_else(|| item_fn.sig.ident.span(), Spanned::span);
    Err(syn::Error::new(
        span,
        "exported `#[component]` functions must take either 0 parameters or a single props struct \
         (`fn Foo(props: FooProps) -> Element`) because React passes a single `props` JS object",
    ))
}

fn unwrap_type_group(mut ty: &Type) -> &Type {
    while let Type::Group(group) = ty {
        ty = &group.elem;
    }
    ty
}

fn option_inner_type(ty: &Type) -> Option<&Type> {
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let segments: Vec<&syn::PathSegment> = type_path.path.segments.iter().collect();
    let matches_path = match segments.as_slice() {
        [seg] => seg.ident == "Option",
        [a, b] => a.ident == "option" && b.ident == "Option",
        [a, b, c] => {
            (a.ident == "core" || a.ident == "std") && b.ident == "option" && c.ident == "Option"
        }
        _ => false,
    };
    if !matches_path {
        return None;
    }
    let last = segments.last()?;
    let PathArguments::AngleBracketed(args) = &last.arguments else {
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

fn build_js_export_attr(attr: &ComponentAttr, fn_raw_name: &str) -> TokenStream {
    let Some(export) = &attr.export else {
        return quote! {};
    };
    let mut parts: Vec<TokenStream> = Vec::new();
    match export {
        ExportSpec::Named(Some(lit)) => {
            parts.push(quote! { name = #lit });
        }
        ExportSpec::Named(None) => {
            parts.push(quote! { name = #fn_raw_name });
        }
        ExportSpec::Default => {
            parts.push(quote! { default });
        }
    }
    if let Some((_, chunk_lit)) = &attr.chunk {
        parts.push(quote! { chunk = #chunk_lit });
    }
    if let Some((_, role_lit)) = &attr.role {
        parts.push(quote! { role = #role_lit });
    }
    parts.push(quote! { crate = ::mires_react::__private::mires });

    quote! {
        #[::mires_react::__private::mires::js_export(#(#parts),*)]
    }
}

fn emit_zero_param_support(
    vis: &syn::Visibility,
    fn_ident: &Ident,
    fn_raw_name: &str,
    display_name: &str,
    refresh_suffix: &str,
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    let builder_ident = format_ident!("__MiresBuilder_{fn_raw_name}");

    quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated React component props builder"
        )]
        #vis struct #builder_ident {}

        #(#cfg_attrs)*
        impl #builder_ident {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn build(self) {}
        }

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "React component marker matches function name"
        )]
        #vis struct #fn_ident {}

        #(#cfg_attrs)*
        impl #fn_ident {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_props_builder() -> #builder_ident {
                #builder_ident {}
            }

            #[doc(hidden)]
            #[cfg_attr(debug_assertions, inline(never))]
            #[cfg_attr(not(debug_assertions), inline)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_component() -> ::mires_react::__private::Component<()> {
                ::mires_react::__private::mires::js_once(|| {
                    let __mires_func = ::mires_react::__private::mires::JsFn::<
                        (::mires_react::__private::mires::JsValue,),
                        ::mires_react::__private::Element,
                    >::new(|_raw: ::mires_react::__private::mires::JsValue| #fn_ident());
                    ::mires_react::__private::register_component::<()>(
                        __mires_func,
                        #display_name,
                        ::core::concat!(::core::module_path!(), #refresh_suffix),
                    )
                })
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render(
                _props: (),
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element {
                ::mires_react::__private::jsx_component(
                    Self::__mires_component(),
                    ::mires_react::__private::props_new(),
                    key,
                )
            }
        }
    }
}

fn emit_props_support(
    vis: &syn::Visibility,
    fn_ident: &Ident,
    fn_raw_name: &str,
    display_name: &str,
    refresh_suffix: &str,
    params: &[ComponentParam<'_>],
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    let props_ident = format_ident!("__MiresProps_{fn_raw_name}");
    let builder_ident = format_ident!("__MiresBuilder_{fn_raw_name}");
    let missing_ident = format_ident!("__MiresMissing_{fn_raw_name}");
    let set_ident = format_ident!("__MiresSet_{fn_raw_name}");

    // Map each required parameter to its typestate generic parameter index.
    let mut req_slots: Vec<Option<usize>> = Vec::with_capacity(params.len());
    let mut req_type_params: Vec<Ident> = Vec::new();
    for param in params {
        if param.is_optional() {
            req_slots.push(None);
        } else {
            let slot = req_type_params.len();
            req_type_params.push(format_ident!("__MiresReq{slot}"));
            req_slots.push(Some(slot));
        }
    }
    let has_required = !req_type_params.is_empty();

    let marker_structs = if has_required {
        quote! {
            #(#cfg_attrs)*
            #[doc(hidden)]
            #[allow(
                non_camel_case_types,
                dead_code,
                reason = "typestate marker for missing required component prop"
            )]
            #vis struct #missing_ident {}

            #(#cfg_attrs)*
            #[doc(hidden)]
            #[allow(
                non_camel_case_types,
                dead_code,
                reason = "typestate wrapper for set required component prop"
            )]
            #vis struct #set_ident<__MiresT>(__MiresT);
        }
    } else {
        quote! {}
    };

    let props_fields = params.iter().map(|p| {
        let id = &p.ident;
        let ty = &p.ty;
        quote! { pub #id: #ty }
    });

    let builder_generics = if has_required {
        quote! { <#(#req_type_params),*> }
    } else {
        quote! {}
    };

    let builder_fields = params.iter().enumerate().map(|(idx, p)| {
        let id = &p.ident;
        match req_slots[idx] {
            Some(slot) => {
                let tp = &req_type_params[slot];
                quote! { #id: #tp }
            }
            None => {
                let ty = &p.ty;
                quote! { #id: #ty }
            }
        }
    });

    let init_builder_ty = if has_required {
        let missing_args = req_type_params.iter().map(|_| quote! { #missing_ident });
        quote! { #builder_ident<#(#missing_args),*> }
    } else {
        quote! { #builder_ident }
    };

    let init_builder_fields = params.iter().enumerate().map(|(idx, p)| {
        let id = &p.ident;
        if req_slots[idx].is_some() {
            quote! { #id: #missing_ident {} }
        } else {
            quote! { #id: ::core::option::Option::None }
        }
    });

    let required_setter_impls = emit_required_setters(
        &builder_ident,
        &missing_ident,
        &set_ident,
        params,
        &req_slots,
        &req_type_params,
        cfg_attrs,
    );

    let optional_setter_impl =
        emit_optional_setters(&builder_ident, params, &req_type_params, cfg_attrs);

    let build_impl = emit_build_impl(
        &builder_ident,
        &props_ident,
        &set_ident,
        params,
        &req_slots,
        cfg_attrs,
    );

    let param_idents: Vec<&Ident> = params.iter().map(|p| &p.ident).collect();

    quote! {
        #marker_structs

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            non_snake_case,
            dead_code,
            reason = "generated React component props struct"
        )]
        #vis struct #props_ident {
            #(#props_fields,)*
        }

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            non_snake_case,
            dead_code,
            reason = "generated React component props builder"
        )]
        #vis struct #builder_ident #builder_generics {
            #(#builder_fields,)*
        }

        #required_setter_impls
        #optional_setter_impl
        #build_impl

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "React component marker matches function name"
        )]
        #vis struct #fn_ident {}

        #(#cfg_attrs)*
        impl #fn_ident {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_props_builder() -> #init_builder_ty {
                #builder_ident {
                    #(#init_builder_fields,)*
                }
            }

            #[doc(hidden)]
            #[cfg_attr(debug_assertions, inline(never))]
            #[cfg_attr(not(debug_assertions), inline)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_component() -> ::mires_react::__private::Component<#props_ident> {
                ::mires_react::__private::mires::js_once(|| {
                    let __mires_func = ::mires_react::__private::mires::JsFn::<
                        (::mires_react::__private::mires::JsValue,),
                        ::mires_react::__private::Element,
                    >::new(|__mires_raw: ::mires_react::__private::mires::JsValue| {
                        ::mires_react::__private::unpack_rust_props::<
                            #props_ident,
                            ::mires_react::__private::Element,
                        >(__mires_raw, |__mires_p: &#props_ident| {
                            #fn_ident(#(::core::clone::Clone::clone(&__mires_p.#param_idents)),*)
                        })
                    });
                    ::mires_react::__private::register_component::<#props_ident>(
                        __mires_func,
                        #display_name,
                        ::core::concat!(::core::module_path!(), #refresh_suffix),
                    )
                })
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render(
                props: #props_ident,
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element {
                ::mires_react::__private::jsx_component(
                    Self::__mires_component(),
                    ::mires_react::__private::pack_rust_props(props),
                    key,
                )
            }
        }
    }
}

fn emit_required_setters(
    builder_ident: &Ident,
    missing_ident: &Ident,
    set_ident: &Ident,
    params: &[ComponentParam<'_>],
    req_slots: &[Option<usize>],
    req_type_params: &[Ident],
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    let mut impls = Vec::new();
    for (idx, param) in params.iter().enumerate() {
        let Some(target_slot) = req_slots[idx] else {
            continue;
        };
        let field_ident = &param.ident;
        let field_ty = &param.ty;

        let other_type_params: Vec<&Ident> = req_type_params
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

        let self_ty_args = req_type_params.iter().enumerate().map(|(slot, tp)| {
            if slot == target_slot {
                quote! { #missing_ident }
            } else {
                quote! { #tp }
            }
        });

        let next_ty_args: Vec<TokenStream> = req_type_params
            .iter()
            .enumerate()
            .map(|(slot, tp)| {
                if slot == target_slot {
                    quote! { #set_ident<#field_ty> }
                } else {
                    quote! { #tp }
                }
            })
            .collect();

        let assign_fields = params.iter().enumerate().map(|(p_idx, p)| {
            let pid = &p.ident;
            if p_idx == idx {
                quote! { #pid: #set_ident(__mires_value) }
            } else {
                quote! { #pid: self.#pid }
            }
        });

        let lit_setter = format_ident!("__mires_lit_{}", strip_raw_ident(field_ident));

        impls.push(quote! {
            #(#cfg_attrs)*
            impl #impl_generics #builder_ident<#(#self_ty_args),*> {
                #[doc(hidden)]
                #[inline]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component required prop setter"
                )]
                pub fn #field_ident(
                    self,
                    __mires_value: #field_ty,
                ) -> #builder_ident<#(#next_ty_args),*> {
                    #builder_ident {
                        #(#assign_fields,)*
                    }
                }

                #[doc(hidden)]
                #[inline]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component required string-literal prop setter"
                )]
                pub fn #lit_setter<__MiresS: ::core::convert::Into<#field_ty>>(
                    self,
                    __mires_value: __MiresS,
                ) -> #builder_ident<#(#next_ty_args),*> {
                    self.#field_ident(::core::convert::Into::into(__mires_value))
                }
            }
        });
    }
    quote! { #(#impls)* }
}

fn emit_optional_setters(
    builder_ident: &Ident,
    params: &[ComponentParam<'_>],
    req_type_params: &[Ident],
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    let methods: Vec<TokenStream> = params
        .iter()
        .filter_map(|p| {
            let inner_ty = p.option_inner?;
            let field_ident = &p.ident;
            let field_ty = &p.ty;
            let lit_setter = format_ident!("__mires_lit_{}", strip_raw_ident(field_ident));
            Some(quote! {
                #[doc(hidden)]
                #[inline]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component optional prop setter"
                )]
                pub fn #field_ident<__MiresV: ::core::convert::Into<#field_ty>>(
                    mut self,
                    __mires_value: __MiresV,
                ) -> Self {
                    self.#field_ident = ::core::convert::Into::into(__mires_value);
                    self
                }

                #[doc(hidden)]
                #[inline]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component optional string-literal prop setter"
                )]
                pub fn #lit_setter<__MiresS: ::core::convert::Into<#inner_ty>>(
                    mut self,
                    __mires_value: __MiresS,
                ) -> Self {
                    self.#field_ident =
                        ::core::option::Option::Some(::core::convert::Into::into(__mires_value));
                    self
                }
            })
        })
        .collect();

    if methods.is_empty() {
        return quote! {};
    }

    let generics = if req_type_params.is_empty() {
        quote! {}
    } else {
        quote! { <#(#req_type_params),*> }
    };

    quote! {
        #(#cfg_attrs)*
        impl #generics #builder_ident #generics {
            #(#methods)*
        }
    }
}

fn emit_build_impl(
    builder_ident: &Ident,
    props_ident: &Ident,
    set_ident: &Ident,
    params: &[ComponentParam<'_>],
    req_slots: &[Option<usize>],
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    let set_args: Vec<TokenStream> = params
        .iter()
        .filter(|p| !p.is_optional())
        .map(|p| {
            let ty = &p.ty;
            quote! { #set_ident<#ty> }
        })
        .collect();

    let builder_ty = if set_args.is_empty() {
        quote! { #builder_ident }
    } else {
        quote! { #builder_ident<#(#set_args),*> }
    };

    let build_fields = params.iter().enumerate().map(|(idx, p)| {
        let id = &p.ident;
        if req_slots[idx].is_some() {
            quote! { #id: self.#id.0 }
        } else {
            quote! { #id: self.#id }
        }
    });

    quote! {
        #(#cfg_attrs)*
        impl #builder_ty {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn build(self) -> #props_ident {
                #props_ident {
                    #(#build_fields,)*
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand_ok(attr: &str, item: &str) -> String {
        let attr_ts: TokenStream = attr.parse().expect("attr lexes");
        let item_ts: TokenStream = item.parse().expect("item lexes");
        let expanded = expand_component(attr_ts, item_ts).expect("component expands");
        // Verify expansion parses as valid Rust items.
        syn::parse2::<syn::File>(expanded.clone()).expect("expansion parses as valid Rust");
        let text = expanded.to_string();
        assert!(
            !text.contains("unsafe"),
            "#[component] expansion must never emit `unsafe`:\n{text}"
        );
        // Every emitted #[allow(...)] must carry a `reason = "..."`.
        let mut rest = text.as_str();
        while let Some(pos) = rest.find("allow (") {
            let after = &rest[pos..];
            let end = after.find(')').expect("closing paren for allow");
            let allow_body = &after[..=end];
            assert!(
                allow_body.contains("reason ="),
                "found #[allow(...)] without reason: {allow_body}"
            );
            rest = &after[end + 1..];
        }
        text
    }

    fn expand_err(attr: &str, item: &str) -> String {
        let attr_ts: TokenStream = attr.parse().expect("attr lexes");
        let item_ts: TokenStream = item.parse().expect("item lexes");
        expand_component(attr_ts, item_ts)
            .expect_err("expected #[component] to fail")
            .to_string()
    }

    #[test]
    fn zero_arg_internal_component_skips_host_box_and_emits_marker_struct() {
        let out = expand_ok("", "pub fn Counter() -> Element { todo!() }");
        assert!(out.contains("pub fn Counter () -> Element"), "{out}");
        assert!(out.contains("pub struct Counter { }"), "{out}");
        assert!(
            out.contains("pub fn __mires_props_builder () -> __MiresBuilder_Counter"),
            "{out}"
        );
        assert!(
            out.contains(
                "pub fn __mires_component () -> :: mires_react :: __private :: Component < () >"
            ),
            "{out}"
        );
        assert!(out.contains("js_once (||"), "{out}");
        assert!(out.contains("register_component :: < () >"), "{out}");
        assert!(out.contains(r#""Counter""#), "{out}");
        assert!(
            out.contains(r#"concat ! (:: core :: module_path ! () , "::Counter")"#),
            "{out}"
        );
        assert!(out.contains("props_new ()"), "{out}");
        assert!(!out.contains("pack_rust_props"), "{out}");
        assert!(!out.contains("unpack_rust_props"), "{out}");
        assert!(!out.contains("js_export"), "{out}");
    }

    #[test]
    fn multi_arg_component_supports_typestate_required_and_optional_props_and_mut() {
        let out = expand_ok(
            "",
            "pub fn TodoRow(mut title: String, step: Option<i32>, done: bool, children: core::option::Option<ReactNode>) -> Element { todo!() }",
        );
        assert!(out.contains("pub struct __MiresProps_TodoRow"), "{out}");
        assert!(out.contains("pub struct __MiresMissing_TodoRow"), "{out}");
        assert!(
            out.contains("pub struct __MiresSet_TodoRow < __MiresT >"),
            "{out}"
        );
        // Two required params (`title`, `done`), two optional (`step`, `children`).
        assert!(
            out.contains("pub struct __MiresBuilder_TodoRow < __MiresReq0 , __MiresReq1 >"),
            "{out}"
        );
        assert!(
            out.contains("step : :: core :: option :: Option :: None"),
            "{out}"
        );
        assert!(
            out.contains("children : :: core :: option :: Option :: None"),
            "{out}"
        );
        assert!(
            out.contains("impl __MiresBuilder_TodoRow < __MiresSet_TodoRow < String > , __MiresSet_TodoRow < bool > >"),
            "{out}"
        );
        assert!(
            out.contains("unpack_rust_props :: < __MiresProps_TodoRow"),
            "{out}"
        );
        assert!(
            out.contains(":: core :: clone :: Clone :: clone (& __mires_p . title)"),
            "{out}"
        );
        assert!(
            out.contains(":: core :: clone :: Clone :: clone (& __mires_p . step)"),
            "{out}"
        );
        assert!(
            out.contains(":: core :: clone :: Clone :: clone (& __mires_p . done)"),
            "{out}"
        );
        assert!(
            out.contains(":: core :: clone :: Clone :: clone (& __mires_p . children)"),
            "{out}"
        );
        assert!(out.contains("pack_rust_props (props)"), "{out}");
    }

    #[test]
    fn all_optional_component_has_zero_builder_generics() {
        let out = expand_ok(
            "",
            "fn Badge(label: Option<String>, count: std::option::Option<i32>) -> Element { todo!() }",
        );
        assert!(out.contains("struct __MiresBuilder_Badge {"), "{out}");
        assert!(!out.contains("__MiresMissing_Badge"), "{out}");
        assert!(!out.contains("__MiresSet_Badge"), "{out}");
        assert!(out.contains("impl __MiresBuilder_Badge"), "{out}");
    }

    #[test]
    fn export_variants_emit_js_export_with_name_default_chunk_and_role() {
        let named = expand_ok("export", "pub fn App() -> Element { todo!() }");
        assert!(
            named.contains(
                r#"js_export (name = "App" , crate = :: mires_react :: __private :: mires)"#
            ),
            "{named}"
        );
        assert!(
            named.contains(r#"concat ! (:: core :: module_path ! () , "::App")"#),
            "{named}"
        );

        let renamed = expand_ok(
            r#"export = "CustomApp", chunk = "app", role = "island""#,
            "pub fn App(props: AppProps) -> Element { todo!() }",
        );
        assert!(
            renamed.contains(
                r#"js_export (name = "CustomApp" , chunk = "app" , role = "island" , crate = :: mires_react :: __private :: mires)"#
            ),
            "{renamed}"
        );
        assert!(renamed.contains(r#""CustomApp""#), "{renamed}");
        assert!(
            renamed.contains(r#"concat ! (:: core :: module_path ! () , "::CustomApp")"#),
            "{renamed}"
        );

        let def = expand_ok("export_default", "pub fn Root() -> Element { todo!() }");
        assert!(
            def.contains(r#"js_export (default , crate = :: mires_react :: __private :: mires)"#),
            "{def}"
        );

        let def_chunk = expand_ok(
            r#"export_default, chunk = "entry", role = "island""#,
            "pub fn Root() -> Element { todo!() }",
        );
        assert!(
            def_chunk.contains(
                r#"js_export (default , chunk = "entry" , role = "island" , crate = :: mires_react :: __private :: mires)"#
            ),
            "{def_chunk}"
        );
    }

    #[test]
    fn option_detection_and_raw_ident_and_cfg_forwarding() {
        let out = expand_ok(
            "",
            r#"#[cfg(feature = "ui")]
            pub fn Input(
                r#type: String,
                custom: my_mod::Option<i32>,
                opt_a: ::core::option::Option<u8>,
                opt_b: ::std::option::Option<u16>,
            ) -> Element { todo!() }"#,
        );
        // `r#type` and `my_mod::Option<i32>` are required (2 generic slots); `opt_a` & `opt_b` are optional.
        assert!(
            out.contains("pub struct __MiresBuilder_Input < __MiresReq0 , __MiresReq1 >"),
            "{out}"
        );
        assert!(out.contains("pub fn r#type"), "{out}");
        assert!(
            out.contains("opt_a : :: core :: option :: Option :: None"),
            "{out}"
        );
        assert!(
            out.contains("opt_b : :: core :: option :: Option :: None"),
            "{out}"
        );
        // `#[cfg(feature = "ui")]` is forwarded to companion items.
        assert!(
            out.matches(r#"# [cfg (feature = "ui")]"#).count() >= 5,
            "expected #[cfg] forwarded onto generated support items:\n{out}"
        );
    }

    #[test]
    fn component_rejects_invalid_signatures_and_attributes() {
        assert!(expand_err("", "async fn A() -> Element { todo!() }").contains("async fn"));
        assert!(expand_err("", "const fn A() -> Element { todo!() }").contains("const fn"));
        assert!(expand_err("", "unsafe fn A() -> Element { todo!() }").contains("unsafe fn"));
        assert!(expand_err("", r#"extern "C" fn A() -> Element { todo!() }"#).contains("`extern`"));
        assert!(expand_err("", "fn A(&self) -> Element { todo!() }").contains("`self` receiver"));
        assert!(
            expand_err("", "fn A((a, b): (i32, i32)) -> Element { todo!() }")
                .contains("simple identifiers")
        );
        assert!(expand_err("", "fn A(ref x: i32) -> Element { todo!() }")
            .contains("simple identifiers"));
        assert!(
            expand_err("", "fn A<T>(x: T) -> Element { todo!() }").contains("generic parameters")
        );
        assert!(expand_err("", "fn A(key: String) -> Element { todo!() }")
            .contains("`key` is reserved"));
        assert!(expand_err("", "fn A(build: String) -> Element { todo!() }")
            .contains("`build` is reserved"));
        assert!(expand_err(
            "export",
            "pub fn Bad(a: i32, b: i32) -> Element { todo!() }"
        )
        .contains("0 parameters or a single props struct"));
        assert!(expand_err(
            "export_default",
            "pub fn Bad(a: i32, b: i32) -> Element { todo!() }"
        )
        .contains("0 parameters or a single props struct"));
        assert!(
            expand_err("export, export", "pub fn A() -> Element { todo!() }")
                .contains("duplicate `export`")
        );
        assert!(expand_err(
            "export_default, export_default",
            "pub fn A() -> Element { todo!() }"
        )
        .contains("duplicate `export_default`"));
        assert!(expand_err(
            "export, export_default",
            "pub fn A() -> Element { todo!() }"
        )
        .contains("cannot combine `export` and `export_default`"));
        assert!(
            expand_err(r#"export = """#, "pub fn A() -> Element { todo!() }")
                .contains("must not be empty")
        );
        assert!(
            expand_err(r#"chunk = "x""#, "pub fn A() -> Element { todo!() }")
                .contains("requires `export` or `export_default`")
        );
        assert!(
            expand_err(r#"export, chunk = """#, "pub fn A() -> Element { todo!() }")
                .contains("must not be empty")
        );
        assert!(expand_err(
            r#"export, role = "island""#,
            "pub fn A() -> Element { todo!() }"
        )
        .contains("requires `chunk"));
        assert!(expand_err(
            r#"export, chunk = "a", role = """#,
            "pub fn A() -> Element { todo!() }"
        )
        .contains("must not be empty"));
        assert!(expand_err(
            r#"export_default = "X""#,
            "pub fn A() -> Element { todo!() }"
        )
        .contains("takes no value"));
        assert!(
            expand_err("unknown_flag", "pub fn A() -> Element { todo!() }")
                .contains("unknown `#[component]` argument")
        );
    }

    #[test]
    fn typestate_builder_pattern_and_namespace_coexistence_compile_and_run() {
        // Directly compile and exercise the exact struct/fn coexistence and builder typestate
        // pattern emitted by `#[component]`, including optional prop omission, `T`, `Some(T)`,
        // and `None`.
        #[allow(
            non_snake_case,
            reason = "verifies PascalCase component function coexists with marker struct"
        )]
        fn Sample(title: String, count: Option<i32>) -> (String, Option<i32>) {
            (title, count)
        }

        #[allow(
            non_camel_case_types,
            reason = "verifies marker struct in type namespace coexists with fn in value namespace"
        )]
        struct Sample {}
        struct Missing {}
        struct Set<T>(T);
        struct Props {
            title: String,
            count: Option<i32>,
        }
        struct Builder<R0> {
            title: R0,
            count: Option<i32>,
        }
        impl Builder<Missing> {
            fn title(self, v: String) -> Builder<Set<String>> {
                Builder {
                    title: Set(v),
                    count: self.count,
                }
            }
        }
        impl<R0> Builder<R0> {
            fn count<V: Into<Option<i32>>>(mut self, v: V) -> Self {
                self.count = v.into();
                self
            }
        }
        impl Builder<Set<String>> {
            fn build(self) -> Props {
                Props {
                    title: self.title.0,
                    count: self.count,
                }
            }
        }
        impl Sample {
            fn builder() -> Builder<Missing> {
                Builder {
                    title: Missing {},
                    count: None,
                }
            }
        }

        // Omitted optional prop defaults to None; string literal uses Into::into.
        let p0 = Sample::builder().title(Into::into("hi")).build();
        assert_eq!(Sample(p0.title, p0.count), (String::from("hi"), None));

        // Direct T, Some(T), and None all work cleanly with Into<Option<i32>>.
        let p1 = Sample::builder().title(Into::into("a")).count(5).build();
        assert_eq!(Sample(p1.title, p1.count), (String::from("a"), Some(5)));

        let p2 = Sample::builder()
            .count(Some(7))
            .title(Into::into("b"))
            .build();
        assert_eq!(Sample(p2.title, p2.count), (String::from("b"), Some(7)));

        let p3 = Sample::builder().count(None).title(Into::into("c")).build();
        assert_eq!(Sample(p3.title, p3.count), (String::from("c"), None));
    }
}
