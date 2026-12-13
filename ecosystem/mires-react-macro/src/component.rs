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
    let mut item_fn: ItemFn = syn::parse2(item)?;

    validate_signature(&item_fn)?;
    let orig_fn = item_fn.clone();
    let support_tokens;
    let js_export_attr;
    let is_flattened;
    {
        let params = extract_params(&item_fn)?;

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
        let doc_attrs: Vec<&Attribute> = item_fn
            .attrs
            .iter()
            .filter(|a| a.path().is_ident("doc"))
            .collect();

        let param_tys: Vec<&Type> = params.iter().map(|p| p.ty).collect();
        let (ssr_plan, ssr_companion) = if crate::ssr::is_ssr_eligible(&orig_fn) {
            let ssr_fn_ident = format_ident!("__mires_ssr_{fn_raw_name}");
            let register_root_ssr = crate::ssr::can_register_root_ssr(&orig_fn, &param_tys);
            let companion = crate::ssr::generate_ssr_companion(&orig_fn, &ssr_fn_ident, &cfg_attrs);
            (
                Some(SsrPlan {
                    register_root_ssr,
                    ssr_fn_ident,
                }),
                companion,
            )
        } else {
            (None, quote! {})
        };

        let can_flatten = !parsed_attr.is_exported()
            && !parsed_attr.no_memo
            && !orig_fn.block.stmts.is_empty()
            && !crate::memo::block_has_hook(&orig_fn.block)
            && !crate::memo::contains_early_return(&orig_fn.block)
            && !crate::memo::is_diverging_tail(&orig_fn.block.stmts);

        let (flatten_plan, cached_companion) = if can_flatten {
            let mut cached_block = orig_fn.block.clone();
            let count = crate::memo::rewrite_keyed_lists_with_caches(&mut cached_block);
            let (sub_caches, companion) = if count > 0 && count <= 14 {
                let cached_fn_ident = format_ident!("__mires_cached_{fn_raw_name}");
                let companion = emit_cached_companion(
                    &orig_fn,
                    &cached_fn_ident,
                    *cached_block,
                    count,
                    &cfg_attrs,
                );
                (
                    Some(SubCachePlan {
                        count,
                        cached_fn_ident,
                    }),
                    companion,
                )
            } else {
                (None, quote! {})
            };
            let param_idents_owned: Vec<Ident> = params.iter().map(|p| p.ident.clone()).collect();
            let leaf_deps =
                crate::memo::collect_param_leaf_deps(&param_idents_owned, &orig_fn.block);
            let fresh_html_tail = crate::memo::block_tail_is_fresh_unkeyed_html_rsx(&orig_fn.block);
            (
                Some(FlattenPlan {
                    fresh_html_tail,
                    leaf_deps,
                    sub_caches,
                }),
                companion,
            )
        } else {
            (None, quote! {})
        };
        is_flattened = flatten_plan.is_some();

        let (direct_export_attr, export_wrapper) = if parsed_attr.is_exported() {
            if params.is_empty() {
                (
                    build_js_export_attr(&parsed_attr, &fn_raw_name, false),
                    quote! {},
                )
            } else {
                (
                    quote! {},
                    emit_export_props_wrapper(
                        vis,
                        fn_ident,
                        &fn_raw_name,
                        &display_name,
                        &parsed_attr,
                        &params,
                        &cfg_attrs,
                        &doc_attrs,
                    ),
                )
            }
        } else {
            (quote! {}, quote! {})
        };
        js_export_attr = direct_export_attr;
        let main_support = if params.is_empty() {
            emit_zero_param_support(
                vis,
                fn_ident,
                &fn_raw_name,
                &display_name,
                &refresh_suffix,
                &cfg_attrs,
                flatten_plan.as_ref(),
                ssr_plan.as_ref(),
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
                flatten_plan.as_ref(),
                ssr_plan.as_ref(),
            )
        };
        support_tokens = quote! {
            #ssr_companion
            #cached_companion
            #main_support
            #export_wrapper
        };
    }

    if !parsed_attr.no_memo && !is_flattened {
        crate::memo::apply_auto_memo(&mut item_fn);
    }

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

/// Export and optimization configuration parsed from `#[component(...)]`.
#[derive(Default)]
struct ComponentAttr {
    export: Option<ComponentExport>,
    no_memo: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenameProps {
    CamelCase,
    None,
}

struct ComponentExport {
    spec: ExportSpec,
    chunk: Option<LitStr>,
    rename_props: RenameProps,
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
        match self.export.as_ref().map(|e| &e.spec) {
            Some(ExportSpec::Named(Some(lit))) => lit.value(),
            _ => fn_name.to_owned(),
        }
    }
}

enum AttrEntry {
    Export(Span, Option<LitStr>),
    ExportDefault(Span),
    Chunk(Span, LitStr),
    RenameProps(Span, RenameProps),
    NoMemo(Span),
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
            "rename_props" => {
                if !input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`rename_props` in `#[component(...)]` requires a string value \
                         (`\"camelCase\"`, `\"snake_case\"`, or `\"none\"`)",
                    ));
                }
                input.parse::<Token![=]>()?;
                let lit: LitStr = input.parse()?;
                let mode = match lit.value().as_str() {
                    "camelCase" => RenameProps::CamelCase,
                    "snake_case" | "none" => RenameProps::None,
                    other => {
                        return Err(syn::Error::new(
                            lit.span(),
                            format!(
                                "unknown `rename_props` value `{other}`; expected `\"camelCase\"`, \
                                 `\"snake_case\"`, or `\"none\"`"
                            ),
                        ));
                    }
                };
                Ok(Self::RenameProps(key.span(), mode))
            }
            "no_memo" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(
                        key.span(),
                        "`no_memo` in `#[component(...)]` takes no value",
                    ));
                }
                Ok(Self::NoMemo(key.span()))
            }
            other => Err(syn::Error::new(
                key.span(),
                format!(
                    "unknown `#[component]` argument `{other}`; expected `export`, \
                     `export = \"Name\"`, `export_default`, `chunk = \"..\"`, \
                     `rename_props = \"..\"`, or `no_memo`"
                ),
            )),
        }
    }
}

impl Parse for ComponentAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.is_empty() {
            return Ok(Self::default());
        }

        let mut export_spec: Option<ExportSpec> = None;
        let mut chunk: Option<(Span, LitStr)> = None;
        let mut rename_props: Option<(Span, RenameProps)> = None;
        let mut no_memo = false;

        for entry in Punctuated::<AttrEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                AttrEntry::Export(span, custom_name) => {
                    if let Some(existing) = &export_spec {
                        let msg = match existing {
                            ExportSpec::Named(_) => "duplicate `export` in `#[component(...)]`",
                            ExportSpec::Default => {
                                "cannot combine `export` and `export_default` in `#[component(...)]`"
                            }
                        };
                        return Err(syn::Error::new(span, msg));
                    }
                    export_spec = Some(ExportSpec::Named(custom_name));
                }
                AttrEntry::ExportDefault(span) => {
                    if let Some(existing) = &export_spec {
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
                    export_spec = Some(ExportSpec::Default);
                }
                AttrEntry::Chunk(span, lit) => {
                    if chunk.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `chunk` in `#[component(...)]`",
                        ));
                    }
                    chunk = Some((span, lit));
                }
                AttrEntry::RenameProps(span, mode) => {
                    if rename_props.is_some() {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `rename_props` in `#[component(...)]`",
                        ));
                    }
                    rename_props = Some((span, mode));
                }
                AttrEntry::NoMemo(span) => {
                    if no_memo {
                        return Err(syn::Error::new(
                            span,
                            "duplicate `no_memo` in `#[component(...)]`",
                        ));
                    }
                    no_memo = true;
                }
            }
        }

        let export = match export_spec {
            None => {
                if let Some((chunk_span, _)) = chunk {
                    return Err(syn::Error::new(
                        chunk_span,
                        "`chunk` in `#[component(...)]` requires `export` or `export_default`",
                    ));
                }
                if let Some((rename_span, _)) = rename_props {
                    return Err(syn::Error::new(
                        rename_span,
                        "`rename_props` in `#[component(...)]` requires `export` or `export_default`",
                    ));
                }
                None
            }
            Some(spec) => Some(ComponentExport {
                spec,
                chunk: chunk.map(|(_, name)| name),
                rename_props: rename_props.map_or(RenameProps::CamelCase, |(_, mode)| mode),
            }),
        };

        Ok(Self { export, no_memo })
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
            "`#[component]` does not support `async fn`; React components must be synchronous functions (use `use_promise` / `Suspense` or `use_effect` for async data)",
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
            "`#[component]` does not support generic parameters; wrap generic logic inside a concrete component function",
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

/// Recognizes `Callback` / `Callback<()>` / `Callback<T>` (bare or qualified with `mires_react`).
enum CallbackArg<'a> {
    Unit,
    Typed(&'a Type),
}

fn callback_arg_type(ty: &Type) -> Option<CallbackArg<'_>> {
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let segments: Vec<&syn::PathSegment> = type_path.path.segments.iter().collect();
    let matches_path = match segments.as_slice() {
        [seg] => seg.ident == "Callback",
        [a, b] => {
            matches!(
                a.ident.to_string().as_str(),
                "mires_react" | "events" | "prelude"
            ) && b.ident == "Callback"
        }
        [a, b, c] => {
            a.ident == "mires_react"
                && matches!(b.ident.to_string().as_str(), "events" | "prelude")
                && c.ident == "Callback"
        }
        _ => false,
    };
    if !matches_path {
        return None;
    }
    let last = segments.last()?;
    match &last.arguments {
        PathArguments::None => Some(CallbackArg::Unit),
        PathArguments::AngleBracketed(args) if args.args.len() == 1 => match args.args.first() {
            Some(GenericArgument::Type(inner)) => {
                if matches!(unwrap_type_group(inner), Type::Tuple(t) if t.elems.is_empty()) {
                    Some(CallbackArg::Unit)
                } else {
                    Some(CallbackArg::Typed(inner))
                }
            }
            _ => None,
        },
        _ => None,
    }
}

fn build_js_export_attr(
    attr: &ComponentAttr,
    fn_raw_name: &str,
    explicit_default_name: bool,
) -> TokenStream {
    let Some(export) = &attr.export else {
        return quote! {};
    };
    let mut parts: Vec<TokenStream> = Vec::new();
    match &export.spec {
        ExportSpec::Named(Some(lit)) => {
            parts.push(quote! { name = #lit });
        }
        ExportSpec::Named(None) => {
            parts.push(quote! { name = #fn_raw_name });
        }
        ExportSpec::Default => {
            parts.push(quote! { default });
            if explicit_default_name {
                parts.push(quote! { name = #fn_raw_name });
            }
        }
    }
    if let Some(chunk_lit) = &export.chunk {
        parts.push(quote! { chunk = #chunk_lit });
    }
    parts.push(quote! { crate = ::mires_react::__private::mires });

    quote! {
        #[::mires_react::__private::mires::js_export(#(#parts),*)]
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "exported props wrapper codegen takes component metadata and parsed params"
)]
fn emit_export_props_wrapper(
    vis: &syn::Visibility,
    fn_ident: &Ident,
    fn_raw_name: &str,
    display_name: &str,
    attr: &ComponentAttr,
    params: &[ComponentParam<'_>],
    cfg_attrs: &[&Attribute],
    doc_attrs: &[&Attribute],
) -> TokenStream {
    let props_struct_ident = format_ident!("{display_name}Props");
    let wrapper_ident = format_ident!("__mires_export_{fn_raw_name}");
    let js_export_fn_attr = build_js_export_attr(attr, fn_raw_name, true);
    let rename_props = attr
        .export
        .as_ref()
        .map_or(RenameProps::CamelCase, |e| e.rename_props);
    let props_export_attr = match rename_props {
        RenameProps::CamelCase => quote! {
            #[::mires_react::__private::mires::js_export(
                rename_all = "camelCase",
                crate = ::mires_react::__private::mires
            )]
        },
        RenameProps::None => quote! {
            #[::mires_react::__private::mires::js_export(
                crate = ::mires_react::__private::mires
            )]
        },
    };

    let mut struct_fields = Vec::with_capacity(params.len());
    let mut forwarded_args = Vec::with_capacity(params.len());
    let mut none_args = Vec::with_capacity(params.len());
    let all_optional = params.iter().all(ComponentParam::is_optional);

    for p in params {
        let id = &p.ident;
        if let Some(opt_inner) = p.option_inner {
            match callback_arg_type(opt_inner) {
                Some(CallbackArg::Unit) => {
                    struct_fields.push(quote! {
                        pub #id: ::core::option::Option<
                            ::mires_react::__private::mires::JsCallback<(), ()>
                        >
                    });
                    forwarded_args.push(quote! {
                        __mires_props.#id.map(::mires_react::__private::js_callback0_to_callback)
                    });
                }
                Some(CallbackArg::Typed(arg_ty)) => {
                    struct_fields.push(quote! {
                        pub #id: ::core::option::Option<
                            ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()>
                        >
                    });
                    forwarded_args.push(quote! {
                        __mires_props.#id.map(::mires_react::__private::js_callback_to_callback)
                    });
                }
                None => {
                    let ty = p.ty;
                    struct_fields.push(quote! { pub #id: #ty });
                    forwarded_args.push(quote! { __mires_props.#id });
                }
            }
            none_args.push(quote! { ::core::option::Option::None });
        } else {
            match callback_arg_type(p.ty) {
                Some(CallbackArg::Unit) => {
                    struct_fields.push(quote! {
                        pub #id: ::mires_react::__private::mires::JsCallback<(), ()>
                    });
                    forwarded_args.push(quote! {
                        ::mires_react::__private::js_callback0_to_callback(__mires_props.#id)
                    });
                }
                Some(CallbackArg::Typed(arg_ty)) => {
                    struct_fields.push(quote! {
                        pub #id: ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()>
                    });
                    forwarded_args.push(quote! {
                        ::mires_react::__private::js_callback_to_callback(__mires_props.#id)
                    });
                }
                None => {
                    let ty = p.ty;
                    struct_fields.push(quote! { pub #id: #ty });
                    forwarded_args.push(quote! { __mires_props.#id });
                }
            }
        }
    }

    let wrapper_fn = if all_optional {
        quote! {
            #(#cfg_attrs)*
            #(#doc_attrs)*
            #js_export_fn_attr
            #[doc(hidden)]
            #[allow(
                non_snake_case,
                dead_code,
                reason = "JS-exported React component props-object wrapper"
            )]
            #vis fn #wrapper_ident(
                props: ::core::option::Option<#props_struct_ident>,
            ) -> ::mires_react::__private::Element {
                match props {
                    ::core::option::Option::Some(__mires_props) => #fn_ident(#(#forwarded_args),*),
                    ::core::option::Option::None => #fn_ident(#(#none_args),*),
                }
            }
        }
    } else {
        quote! {
            #(#cfg_attrs)*
            #(#doc_attrs)*
            #js_export_fn_attr
            #[doc(hidden)]
            #[allow(
                non_snake_case,
                dead_code,
                reason = "JS-exported React component props-object wrapper"
            )]
            #vis fn #wrapper_ident(
                props: #props_struct_ident,
            ) -> ::mires_react::__private::Element {
                let __mires_props = props;
                #fn_ident(#(#forwarded_args),*)
            }
        }
    };

    quote! {
        #(#cfg_attrs)*
        #props_export_attr
        #[allow(
            non_camel_case_types,
            non_snake_case,
            dead_code,
            reason = "generated JS-exported React component props struct"
        )]
        #vis struct #props_struct_ident {
            #(#struct_fields,)*
        }

        #wrapper_fn
    }
}

struct SubCachePlan {
    count: usize,
    cached_fn_ident: Ident,
}

struct FlattenPlan {
    fresh_html_tail: bool,
    leaf_deps: Vec<crate::memo::DepPlace>,
    sub_caches: Option<SubCachePlan>,
}

struct SsrPlan {
    register_root_ssr: bool,
    ssr_fn_ident: Ident,
}

fn emit_cached_companion(
    orig_fn: &ItemFn,
    cached_fn_ident: &Ident,
    cached_block: syn::Block,
    sub_cache_count: usize,
    cfg_attrs: &[&Attribute],
) -> TokenStream {
    let mut cached_fn = orig_fn.clone();
    cached_fn.vis = syn::Visibility::Inherited;
    cached_fn
        .attrs
        .retain(|a| a.path().is_ident("cfg") || a.path().is_ident("cfg_attr"));
    cached_fn.sig.ident = cached_fn_ident.clone();
    for i in 0..sub_cache_count {
        let sub_ident = format_ident!("__mires_sub{i}");
        let arg: FnArg = syn::parse_quote! {
            #sub_ident: ::mires_react::__private::KeyedCache
        };
        cached_fn.sig.inputs.push(arg);
    }
    *cached_fn.block = cached_block;

    quote! {
        #(#cfg_attrs)*
        #[cfg(not(debug_assertions))]
        #[doc(hidden)]
        #[allow(
            non_snake_case,
            unused_variables,
            dead_code,
            reason = "generated flattened component companion with parent-owned child KeyedCaches"
        )]
        #cached_fn
    }
}

fn emit_keyed_cached_body(
    fn_ident: &Ident,
    param_idents: &[&Ident],
    flatten: Option<&FlattenPlan>,
) -> TokenStream {
    let Some(flatten) = flatten else {
        return quote! {
            let _ = cache;
            Self::__mires_render_keyed(props, key)
        };
    };

    let key_helper = if flatten.fresh_html_tail {
        quote! { ::mires_react::__private::set_fresh_element_key }
    } else {
        quote! { ::mires_react::__private::clone_element_with_key }
    };

    let call_args: Vec<TokenStream> = param_idents.iter().map(|id| quote! { props.#id }).collect();

    let sub_count = flatten.sub_caches.as_ref().map_or(0, |s| s.count);
    let dep_count = flatten.leaf_deps.len();
    let header_slots: usize = if flatten.sub_caches.is_some() { 2 } else { 1 };

    // Overflow (> 16 entry slots in `arr16`): render flattened without KeyedCache entry.
    if header_slots + dep_count > 16 || sub_count > 16 {
        return quote! {
            #[cfg(debug_assertions)]
            {
                let _ = cache;
                Self::__mires_render_keyed(props, key)
            }
            #[cfg(not(debug_assertions))]
            {
                let _ = cache;
                #key_helper(#fn_ident(#(#call_args),*), key)
            }
        };
    }

    let dep_vars: Vec<Ident> = (0..dep_count)
        .map(|i| format_ident!("__mires_d{i}", span = Span::mixed_site()))
        .collect();
    let val_vars: Vec<Ident> = (0..dep_count)
        .map(|i| format_ident!("__mires_v{i}", span = Span::mixed_site()))
        .collect();

    let probe_stmts: Vec<TokenStream> = flatten
        .leaf_deps
        .iter()
        .zip(&dep_vars)
        .map(|(place, dv)| match place {
            crate::memo::DepPlace::Ident(id) => quote! {
                let #dv = ::mires_react::__private::MemoDepProbe(&props.#id).__mires_dep_key();
            },
            crate::memo::DepPlace::Field(base, field) => quote! {
                let #dv = ::mires_react::__private::MemoDepProbe(&props.#base.#field).__mires_dep_key();
            },
        })
        .collect();

    let hit_checks: Vec<TokenStream> = dep_vars
        .iter()
        .enumerate()
        .map(|(i, dv)| {
            let slot = (header_slots + i) as u32;
            quote! { ::mires_react::__private::KeyedCache::entry_dep_eq(__mires_prev, #slot, #dv) }
        })
        .collect();

    let hit_cond = if hit_checks.is_empty() {
        quote! { !__mires_prev.is_undefined() }
    } else {
        quote! { !__mires_prev.is_undefined() && #(#hit_checks)&&* }
    };

    let arr_fn = format_ident!("arr{}", header_slots + dep_count);
    let render_and_store = if let Some(sub_plan) = &flatten.sub_caches {
        let sub_idents: Vec<Ident> = (0..sub_plan.count)
            .map(|i| format_ident!("__mires_sub{i}", span = Span::mixed_site()))
            .collect();
        let sub_inits = sub_idents.iter().enumerate().map(|(i, sid)| {
            let idx = i as u32;
            quote! {
                let #sid = ::mires_react::__private::KeyedCache::entry_child_cache(__mires_prev, #idx);
            }
        });
        let cached_fn = &sub_plan.cached_fn_ident;
        let sub_arr_fn = format_ident!("arr{}", sub_plan.count);
        let sub_vals = sub_idents.iter().map(|sid| quote! { #sid.as_value() });
        let store_stmt = if dep_count == 0 {
            quote! {
                cache.put_next(
                    key,
                    ::mires_react::__private::#arr_fn(
                        __mires_el.as_value(),
                        ::mires_react::__private::#sub_arr_fn(#(#sub_vals),*),
                    ),
                );
            }
        } else {
            quote! {
                if let (#(::core::option::Option::Some(#val_vars),)*) = (#(#dep_vars,)*) {
                    cache.put_next(
                        key,
                        ::mires_react::__private::#arr_fn(
                            __mires_el.as_value(),
                            ::mires_react::__private::#sub_arr_fn(#(#sub_vals),*),
                            #(#val_vars),*
                        ),
                    );
                }
            }
        };
        quote! {
            #(#sub_inits)*
            let __mires_el = #key_helper(#cached_fn(#(#call_args,)* #(#sub_idents),*), key);
            #store_stmt
            __mires_el
        }
    } else {
        let store_stmt = if dep_count == 0 {
            quote! {
                cache.put_next(key, ::mires_react::__private::arr1(__mires_el.as_value()));
            }
        } else {
            quote! {
                if let (#(::core::option::Option::Some(#val_vars),)*) = (#(#dep_vars,)*) {
                    cache.put_next(
                        key,
                        ::mires_react::__private::#arr_fn(__mires_el.as_value(), #(#val_vars),*),
                    );
                }
            }
        };
        quote! {
            let __mires_el = #key_helper(#fn_ident(#(#call_args),*), key);
            #store_stmt
            __mires_el
        }
    };

    quote! {
        #[cfg(debug_assertions)]
        {
            let _ = cache;
            Self::__mires_render_keyed(props, key)
        }
        #[cfg(not(debug_assertions))]
        {
            #[allow(
                unused_imports,
                reason = "autoref fallback trait for keyed component caching"
            )]
            use ::mires_react::__private::MemoDepFallback as _;
            #(#probe_stmts)*
            let __mires_prev = cache.get_prev(key);
            if #hit_cond {
                cache.put_next(key, __mires_prev);
                return ::mires_react::__private::KeyedCache::entry_element(__mires_prev);
            }
            #render_and_store
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "zero-param component support codegen takes metadata and optimization plans"
)]
fn emit_zero_param_support(
    vis: &syn::Visibility,
    fn_ident: &Ident,
    fn_raw_name: &str,
    display_name: &str,
    refresh_suffix: &str,
    cfg_attrs: &[&Attribute],
    flatten: Option<&FlattenPlan>,
    ssr: Option<&SsrPlan>,
) -> TokenStream {
    let builder_ident = format_ident!("__MiresBuilder_{fn_raw_name}");

    let register_call = if let Some(ssr_plan) = ssr.filter(|s| s.register_root_ssr) {
        let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
        quote! {
            let __mires_ssr_func = ::mires_react::__private::mires::JsFn::<
                (::mires_react::__private::mires::JsValue,),
                ::mires_react::__private::mires::JsValue,
            >::new(|_raw: ::mires_react::__private::mires::JsValue| #ssr_fn_ident().as_value());
            ::mires_react::__private::register_component_with_ssr::<()>(
                __mires_func,
                __mires_ssr_func,
                #display_name,
                ::core::concat!(::core::module_path!(), #refresh_suffix),
            )
        }
    } else {
        quote! {
            ::mires_react::__private::register_component::<()>(
                __mires_func,
                #display_name,
                ::core::concat!(::core::module_path!(), #refresh_suffix),
            )
        }
    };

    let ssr_render_body = if let Some(ssr_plan) = ssr {
        let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
        quote! { #ssr_fn_ident() }
    } else {
        quote! { ::mires_react::__private::ssr_bailout() }
    };

    let (render_unkeyed_body, render_keyed_body, render_keyed_cached_body) = if let Some(flatten) =
        flatten
    {
        let key_helper = if flatten.fresh_html_tail {
            quote! { ::mires_react::__private::set_fresh_element_key }
        } else {
            quote! { ::mires_react::__private::clone_element_with_key }
        };
        (
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_unkeyed(
                        Self::__mires_component(),
                        ::mires_react::__private::obj0(),
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #fn_ident()
                }
            },
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_keyed(
                        Self::__mires_component(),
                        ::mires_react::__private::obj0(),
                        key,
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #key_helper(#fn_ident(), key)
                }
            },
            quote! {
                #[cfg(debug_assertions)]
                {
                    let _ = cache;
                    Self::__mires_render_keyed(_props, key)
                }
                #[cfg(not(debug_assertions))]
                {
                    let __mires_prev = cache.get_prev(key);
                    if !__mires_prev.is_undefined() {
                        cache.put_next(key, __mires_prev);
                        return ::mires_react::__private::KeyedCache::entry_element(__mires_prev);
                    }
                    let __mires_el = #key_helper(#fn_ident(), key);
                    cache.put_next(key, ::mires_react::__private::arr1(__mires_el.as_value()));
                    __mires_el
                }
            },
        )
    } else {
        (
            quote! {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component(),
                    ::mires_react::__private::obj0(),
                )
            },
            quote! {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component(),
                    ::mires_react::__private::obj0(),
                    key,
                )
            },
            quote! {
                let _ = cache;
                Self::__mires_render_keyed(_props, key)
            },
        )
    };

    let many_methods = emit_component_many_render_methods(None);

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
                    #register_call
                })
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_unkeyed(_props: ()) -> ::mires_react::__private::Element {
                #render_unkeyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_keyed(
                _props: (),
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element {
                #render_keyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_unkeyed(_props: ()) -> ::mires_react::__private::Element {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component(),
                    ::mires_react::__private::obj0(),
                )
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_keyed(
                _props: (),
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component(),
                    ::mires_react::__private::obj0(),
                    key,
                )
            }

            #many_methods

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by keyed-list macro expansion")]
            pub fn __mires_render_keyed_cached(
                cache: &::mires_react::__private::ActiveKeyedList<'_>,
                key: ::mires_react::__private::mires::JsValue,
                _props: (),
            ) -> ::mires_react::__private::Element {
                #render_keyed_cached_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render(
                _props: (),
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element {
                match key {
                    ::core::option::Option::Some(k) => Self::__mires_render_keyed(_props, k),
                    ::core::option::Option::None => Self::__mires_render_unkeyed(_props),
                }
            }

            #[doc(hidden)]
            #[inline]
            #[allow(
                dead_code,
                unreachable_code,
                reason = "called by compiled SSR expansion; ssr_bailout() may diverge"
            )]
            pub fn __mires_ssr_render(_props: ()) -> ::mires_react::__private::SsrHtml {
                #ssr_render_body
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "props component support codegen takes metadata and optimization plans"
)]
fn emit_props_support(
    vis: &syn::Visibility,
    fn_ident: &Ident,
    fn_raw_name: &str,
    display_name: &str,
    refresh_suffix: &str,
    params: &[ComponentParam<'_>],
    cfg_attrs: &[&Attribute],
    flatten: Option<&FlattenPlan>,
    ssr: Option<&SsrPlan>,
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

    let props_type_params: Vec<Ident> = (0..params.len())
        .map(|i| format_ident!("__MiresPT{i}"))
        .collect();
    let props_generics_decl = params.iter().zip(&props_type_params).map(|(p, tp)| {
        let ty = p.ty;
        quote! { #tp = #ty }
    });
    let props_fields = params.iter().zip(&props_type_params).map(|(p, tp)| {
        let id = &p.ident;
        quote! { pub #id: #tp }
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
    let marker_impl = emit_props_marker_impl(
        fn_ident,
        &props_ident,
        &builder_ident,
        &init_builder_ty,
        &init_builder_fields.collect::<Vec<_>>(),
        &param_idents,
        display_name,
        refresh_suffix,
        cfg_attrs,
        flatten,
        ssr,
    );

    quote! {
        #marker_structs

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[derive(::core::clone::Clone)]
        #[allow(
            non_camel_case_types,
            non_snake_case,
            dead_code,
            reason = "generated React component props struct with deferred Clone bound"
        )]
        #vis struct #props_ident<#(#props_generics_decl),*> {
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

        #marker_impl
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "component marker impl codegen takes builder, props, flatten, and SSR metadata"
)]
fn emit_props_marker_impl(
    fn_ident: &Ident,
    props_ident: &Ident,
    builder_ident: &Ident,
    init_builder_ty: &TokenStream,
    init_builder_fields: &[TokenStream],
    param_idents: &[&Ident],
    display_name: &str,
    refresh_suffix: &str,
    cfg_attrs: &[&Attribute],
    flatten: Option<&FlattenPlan>,
    ssr: Option<&SsrPlan>,
) -> TokenStream {
    let register_call = if let Some(ssr_plan) = ssr.filter(|s| s.register_root_ssr) {
        let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
        quote! {
            let __mires_ssr_func = ::mires_react::__private::mires::JsFn::<
                (::mires_react::__private::mires::JsValue,),
                ::mires_react::__private::mires::JsValue,
            >::new(|__mires_raw: ::mires_react::__private::mires::JsValue| {
                ::mires_react::__private::unpack_rust_props::<
                    __MiresP,
                    ::mires_react::__private::SsrHtml,
                >(__mires_raw, |__mires_p: &__MiresP| {
                    let __mires_owned: #props_ident =
                        ::core::convert::Into::into(::core::clone::Clone::clone(__mires_p));
                    #ssr_fn_ident(#(__mires_owned.#param_idents),*)
                })
                .as_value()
            });
            ::mires_react::__private::register_component_with_ssr::<__MiresP>(
                __mires_func,
                __mires_ssr_func,
                #display_name,
                ::core::concat!(::core::module_path!(), #refresh_suffix),
            )
        }
    } else {
        quote! {
            ::mires_react::__private::register_component::<__MiresP>(
                __mires_func,
                #display_name,
                ::core::concat!(::core::module_path!(), #refresh_suffix),
            )
        }
    };

    let ssr_render_body = if let Some(ssr_plan) = ssr {
        let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
        quote! { #ssr_fn_ident(#(props.#param_idents),*) }
    } else {
        quote! {
            let _ = props;
            ::mires_react::__private::ssr_bailout()
        }
    };

    let (render_unkeyed_body, render_keyed_body) = if let Some(flatten) = flatten {
        let key_helper = if flatten.fresh_html_tail {
            quote! { ::mires_react::__private::set_fresh_element_key }
        } else {
            quote! { ::mires_react::__private::clone_element_with_key }
        };
        (
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_unkeyed(
                        Self::__mires_component::<__MiresP>(),
                        ::mires_react::__private::pack_rust_props(props),
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    let props: #props_ident = ::core::convert::Into::into(props);
                    #fn_ident(#(props.#param_idents),*)
                }
            },
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_keyed(
                        Self::__mires_component::<__MiresP>(),
                        ::mires_react::__private::pack_rust_props(props),
                        key,
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    let props: #props_ident = ::core::convert::Into::into(props);
                    #key_helper(#fn_ident(#(props.#param_idents),*), key)
                }
            },
        )
    } else {
        (
            quote! {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component::<__MiresP>(),
                    ::mires_react::__private::pack_rust_props(props),
                )
            },
            quote! {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component::<__MiresP>(),
                    ::mires_react::__private::pack_rust_props(props),
                    key,
                )
            },
        )
    };

    let render_keyed_cached_body = emit_keyed_cached_body(fn_ident, param_idents, flatten);
    let keyed_cached_signature = if flatten.is_some() {
        quote! {
            pub fn __mires_render_keyed_cached(
                cache: &::mires_react::__private::ActiveKeyedList<'_>,
                key: ::mires_react::__private::mires::JsValue,
                props: #props_ident,
            ) -> ::mires_react::__private::Element
            {
                #render_keyed_cached_body
            }
        }
    } else {
        quote! {
            pub fn __mires_render_keyed_cached<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                cache: &::mires_react::__private::ActiveKeyedList<'_>,
                key: ::mires_react::__private::mires::JsValue,
                props: __MiresP,
            ) -> ::mires_react::__private::Element
            {
                let _ = cache;
                Self::__mires_render_keyed(props, key)
            }
        }
    };

    let many_methods = emit_component_many_render_methods(Some(props_ident));

    quote! {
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
            #[allow(
                dead_code,
                reason = "called by rsx! macro expansion; Clone bound deferred so exported components with non-Clone props compile cleanly"
            )]
            pub fn __mires_component<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >() -> ::mires_react::__private::Component<__MiresP>
            {
                ::mires_react::__private::mires::js_once(|| {
                    let __mires_func = ::mires_react::__private::mires::JsFn::<
                        (::mires_react::__private::mires::JsValue,),
                        ::mires_react::__private::Element,
                    >::new(|__mires_raw: ::mires_react::__private::mires::JsValue| {
                        ::mires_react::__private::unpack_rust_props::<
                            __MiresP,
                            ::mires_react::__private::Element,
                        >(__mires_raw, |__mires_p: &__MiresP| {
                            let __mires_owned: #props_ident =
                                ::core::convert::Into::into(::core::clone::Clone::clone(__mires_p));
                            #fn_ident(#(__mires_owned.#param_idents),*)
                        })
                    });
                    #register_call
                })
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_unkeyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
            ) -> ::mires_react::__private::Element
            {
                #render_unkeyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_keyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            {
                #render_keyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_unkeyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
            ) -> ::mires_react::__private::Element
            {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component::<__MiresP>(),
                    ::mires_react::__private::pack_rust_props(props),
                )
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_keyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component::<__MiresP>(),
                    ::mires_react::__private::pack_rust_props(props),
                    key,
                )
            }

            #many_methods

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by keyed-list macro expansion")]
            #keyed_cached_signature

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element
            {
                match key {
                    ::core::option::Option::Some(k) => Self::__mires_render_keyed(props, k),
                    ::core::option::Option::None => Self::__mires_render_unkeyed(props),
                }
            }

            #[doc(hidden)]
            #[inline]
            #[allow(
                dead_code,
                unreachable_code,
                reason = "called by compiled SSR expansion; ssr_bailout() may diverge"
            )]
            pub fn __mires_ssr_render(props: #props_ident) -> ::mires_react::__private::SsrHtml {
                #ssr_render_body
            }
        }
    }
}

fn emit_component_many_render_methods(props_ident: Option<&Ident>) -> TokenStream {
    if let Some(props_ident) = props_ident {
        quote! {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
            pub fn __mires_render_many_unkeyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
            ) -> ::mires_react::__private::Element
            {
                Self::__mires_render_unkeyed(props)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
            pub fn __mires_render_many_keyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            {
                Self::__mires_render_keyed(props, key)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_many_unkeyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
            ) -> ::mires_react::__private::Element
            {
                Self::__mires_render_boundary_unkeyed(props)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_many_keyed<
                __MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static,
            >(
                props: __MiresP,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            {
                Self::__mires_render_boundary_keyed(props, key)
            }
        }
    } else {
        quote! {
            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
            pub fn __mires_render_many_unkeyed(_props: ()) -> ::mires_react::__private::Element {
                Self::__mires_render_unkeyed(_props)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
            pub fn __mires_render_many_keyed(
                _props: (),
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element {
                Self::__mires_render_keyed(_props, key)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_many_unkeyed(
                _props: (),
            ) -> ::mires_react::__private::Element {
                Self::__mires_render_boundary_unkeyed(_props)
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_many_keyed(
                _props: (),
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element {
                Self::__mires_render_boundary_keyed(_props, key)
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
        assert!(out.contains("obj0 ()"), "{out}");
        assert!(out.contains("jsx_component_unkeyed"), "{out}");
        assert!(out.contains("jsx_component_keyed"), "{out}");
        assert!(!out.contains("props_new"), "{out}");
        assert!(!out.contains("pack_rust_props"), "{out}");
        assert!(!out.contains("unpack_rust_props"), "{out}");
        assert!(!out.contains("js_export"), "{out}");
    }

    #[test]
    fn no_memo_opts_out_of_auto_memoization_and_rejects_invalid_forms() {
        // Pure internal hook-free components flatten in release builds (no internal `MemoCache`)
        // and use parent-owned `KeyedCache` + compiled direct-to-HTML SSR companions.
        let flattened = expand_ok(
            "",
            r#"fn StatCard(label: &'static str, value: String, test_id: &'static str) -> Element {
                bump_counter("StatCard");
                rsx! {
                    <div class="stat-card" data-testid={test_id}>
                        <span>{label}</span>
                        <strong>{value}</strong>
                    </div>
                }
            }"#,
        );
        assert!(!flattened.contains("MemoCache :: new"), "{flattened}");
        assert!(
            flattened.contains("__mires_render_keyed_cached"),
            "{flattened}"
        );
        assert!(flattened.contains("ActiveKeyedList"), "{flattened}");
        assert!(flattened.contains("set_fresh_element_key"), "{flattened}");
        assert!(flattened.contains("__mires_ssr_StatCard"), "{flattened}");
        assert!(flattened.contains("ssr_html_from_str"), "{flattened}");
        assert!(flattened.contains("SsrHtml"), "{flattened}");
        assert!(
            !flattened.contains("ssr_html_element"),
            "direct-tail SSR companion should return SsrHtml directly without Element wrapper:\n{flattened}"
        );

        // Exported prop components are NOT flattened and keep whole-component `MemoCache::new`.
        let exported_memo = expand_ok(
            "export",
            r#"pub fn StatCardExport(label: &'static str) -> Element {
                bump_counter("StatCardExport");
                rsx! { <span>{label}</span> }
            }"#,
        );
        assert!(
            exported_memo.contains("MemoCache :: new (2u32)"),
            "{exported_memo}"
        );
        assert!(
            exported_memo
                .contains("dep_key_changed (:: mires_react :: __private :: DepSlot :: new (0u32)"),
            "{exported_memo}"
        );
        assert!(
            exported_memo
                .contains("set_element (:: mires_react :: __private :: ValueSlot :: new (1u32)"),
            "{exported_memo}"
        );
        assert!(
            exported_memo
                .contains("get_element (:: mires_react :: __private :: ValueSlot :: new (1u32))"),
            "{exported_memo}"
        );
        let bump_pos = exported_memo
            .find(r#"bump_counter ("StatCardExport")"#)
            .unwrap();
        let dep_pos = exported_memo.find("dep_key_changed").unwrap();
        let cache_pos = exported_memo.find("MemoCache :: new").unwrap();
        assert!(
            cache_pos < bump_pos && bump_pos < dep_pos,
            "{exported_memo}"
        );

        let opted_out = expand_ok(
            "no_memo",
            r#"fn StatCard(label: &'static str, value: String, test_id: &'static str) -> Element {
                rsx! { <div data-testid={test_id}><span>{label}</span><strong>{value}</strong></div> }
            }"#,
        );
        assert!(!opted_out.contains("MemoCache"), "{opted_out}");
        assert!(!opted_out.contains("set_fresh_element_key"), "{opted_out}");

        let exported_opted_out = expand_ok(
            "export, no_memo",
            r#"pub fn App() -> Element {
                let (n, set_n) = use_state(|| 0_i32);
                rsx! { <button on_click={move |_| set_n.set(1)}>{n.get()}</button> }
            }"#,
        );
        assert!(
            exported_opted_out.contains("js_export"),
            "{exported_opted_out}"
        );
        assert!(
            !exported_opted_out.contains("MemoCache"),
            "{exported_opted_out}"
        );

        assert!(
            expand_err("no_memo = true", "pub fn A() -> Element { todo!() }")
                .contains("takes no value")
        );
        assert!(
            expand_err("no_memo, no_memo", "pub fn A() -> Element { todo!() }")
                .contains("duplicate `no_memo`")
        );
    }

    #[test]
    fn stateful_auto_memo_caches_stable_callbacks_reactive_scopes_and_static_rsx_while_preserving_refs(
    ) {
        let out = expand_ok(
            "export",
            r#"pub fn Dashboard() -> Element {
                let (items, _set_items) = use_state(|| vec![1_i32, 2, 3]);
                let (dark, set_dark) = use_state(|| false);
                let (selected, set_selected) = use_state(|| 0_i32);
                let render_count = use_ref(|| 0_u32);
                let renders = render_count.with_mut(|n| { *n += 1; *n });

                let on_pick = Callback::new(move |id: i32| {
                    set_selected.set(id);
                });

                let summary_el = {
                    let count = items.with(|v| v.len() as i32);
                    rsx! { <span>{format!("{count} items")}</span> }
                };

                let cls = if dark.get() { "dark" } else { "light" };
                rsx! {
                    <div class={cls}>
                        <h1>"Title"</h1>
                        <span data-testid="renders">{renders}</span>
                        <button on_click={move |_| set_dark.update(|d| !*d)}>"Theme"</button>
                        <p>{format!("{renders} renders")}</p>
                        {summary_el}
                    </div>
                }
            }"#,
        );

        // Unconditional `MemoCache::new` placed before hooks.
        let cache_pos = out.find("MemoCache :: new").expect("emits MemoCache::new");
        let hook_pos = out.find("use_state").expect("keeps use_state");
        assert!(
            cache_pos < hook_pos,
            "MemoCache::new must precede hooks:\n{out}"
        );

        // Stable Callback cached once on sentinel.
        assert!(out.contains("set_callback"), "{out}");
        assert!(out.contains("get_callback"), "{out}");

        // Pure reactive scope `summary_el` memoized via `memo_eval_probe`.
        assert!(out.contains("memo_eval_probe"), "{out}");
        assert!(out.contains("eval_slot"), "{out}");

        // Static `<h1>` and static `<button>` cached via sentinel.
        assert!(out.contains("is_sentinel"), "{out}");
        assert!(out.contains("set_element"), "{out}");
        assert!(out.contains("get_element"), "{out}");

        // `render_count.with_mut` must remain unconditional (NOT inside `memo_eval_probe`), and
        // `{format!("{renders} renders")}` must NOT be sentinel-cached as static!
        let with_mut_pos = out.find("render_count . with_mut").unwrap();
        let eval_pos = out.find("memo_eval_probe").unwrap();
        assert!(with_mut_pos < eval_pos, "{out}");
        assert!(
            !out.contains(r#"is_sentinel (4u32) { let __mires_el = :: mires_react :: __private :: jsx_tag_unkeyed ("p""#),
            "impure `renders` format capture must never be static-cached:\n{out}"
        );
    }

    #[test]
    fn custom_struct_prop_component_flattens_with_leaf_field_keyed_cache_and_fused_ssr() {
        let out = expand_ok(
            "",
            r#"fn DataRow(row: AnalyticsRow, selected: bool, on_select: Callback<i32>) -> Element {
                let row_id = row.id;
                let cls = if selected { "sel" } else { "row" };
                rsx! {
                    <tr class={cls}>
                        <td>{row.title}</td>
                        <td>{row.region}</td>
                        <td>
                            <button on_click={move |_| on_select.emit(row_id)}>"Select"</button>
                        </td>
                    </tr>
                }
            }"#,
        );
        // Must NOT probe `&props.row` whole; MUST probe every accessed field leaf inside KeyedCache!
        assert!(!out.contains("MemoDepProbe (& props . row)"), "{out}");
        assert!(out.contains("MemoDepProbe (& props . row . id)"), "{out}");
        assert!(
            out.contains("MemoDepProbe (& props . row . title)"),
            "{out}"
        );
        assert!(
            out.contains("MemoDepProbe (& props . row . region)"),
            "{out}"
        );
        assert!(out.contains("MemoDepProbe (& props . selected)"), "{out}");
        assert!(out.contains("MemoDepProbe (& props . on_select)"), "{out}");
        assert!(!out.contains("MemoCache :: new"), "{out}");
        // Compiled SSR companion fuses static tags and omits `on_click` closures completely.
        assert!(out.contains("__mires_ssr_DataRow"), "{out}");
        assert!(
            out.contains(r#""</td><td><button>Select</button></td></tr>""#),
            "expected pre-fused trailing HTML literal in SSR companion:\n{out}"
        );
    }

    #[test]
    fn nested_flattened_keyed_list_and_context_provider_memo_and_static_hoist() {
        let row_out = expand_ok(
            "",
            r#"fn SheetRow(row: SheetRowData, active_cell: i32, on_focus: Callback<i32>) -> Element {
                let row_index = row.row_index;
                let cells: Vec<Element> = row.vals.iter().enumerate().map(|(c, &val)| {
                    rsx! { <SheetCell key={c as i32} value={val} active={row_index == active_cell} on_focus={on_focus.clone()} /> }
                }).collect();
                rsx! { <tr class="sheet-row">{cells}</tr> }
            }"#,
        );
        assert!(row_out.contains("fn __mires_cached_SheetRow"), "{row_out}");
        assert!(row_out.contains("entry_child_cache"), "{row_out}");
        assert!(
            row_out.contains("SheetCell :: __mires_render_keyed_cached"),
            "{row_out}"
        );
        assert!(
            row_out.contains("MemoDepProbe (& props . row . vals)"),
            "{row_out}"
        );

        let ctx_out = expand_ok(
            "export",
            r#"pub fn Checkout() -> Element {
                let (use_eur, set_use_eur) = use_state(|| false);
                let (form, _set_form) = use_state(|| 0_i32);
                let currency = if use_eur.get() { 92_i32 } else { 100_i32 };
                let ctx = currency_context();
                ctx.provider(
                    currency,
                    rsx! {
                        <div>
                            <h1>"Checkout"</h1>
                            <span>{form.get()}</span>
                            <button on_click={move |_| set_use_eur.update(|e| !*e)}>"Toggle"</button>
                        </div>
                    },
                )
            }"#,
        );
        // Zero-capture `<h1>"Checkout"</h1>` hoists to module-level `js_once`.
        assert!(
            ctx_out
                .contains(r#"js_once (| | :: mires_react :: __private :: jsx_tag_unkeyed ("h1""#),
            "{ctx_out}"
        );
        // Context provider value `HostBox` is memoized on `use_eur` via `__mires_provider_boxed`.
        assert!(ctx_out.contains("__mires_provider_boxed"), "{ctx_out}");
        assert!(ctx_out.contains("HostBox :: new (currency)"), "{ctx_out}");
        // SSR companion rewrites `ctx.provider(...)` into `ssr_with_context`.
        assert!(ctx_out.contains("ssr_with_context"), "{ctx_out}");
        assert!(ctx_out.contains("register_component_with_ssr"), "{ctx_out}");
    }

    #[test]
    fn early_return_in_component_bails_out_conservatively() {
        let out = expand_ok(
            "",
            r#"fn Guarded(show: bool) -> Element {
                if !show {
                    return rsx! { <span /> };
                }
                rsx! { <div>"ok"</div> }
            }"#,
        );
        assert!(!out.contains("MemoCache"), "{out}");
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
        assert!(out.contains("unpack_rust_props :: < __MiresP"), "{out}");
        assert!(
            out.contains(":: core :: clone :: Clone :: clone (__mires_p)"),
            "{out}"
        );
        assert!(
            out.contains("TodoRow (__mires_owned . title , __mires_owned . step , __mires_owned . done , __mires_owned . children)"),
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
            r#"export = "CustomApp", chunk = "app""#,
            "pub fn App(title: String, on_click: Option<Callback<String>>) -> Element { todo!() }",
        );
        assert!(
            renamed.contains(
                r#"js_export (name = "CustomApp" , chunk = "app" , crate = :: mires_react :: __private :: mires)"#
            ),
            "{renamed}"
        );
        assert!(renamed.contains("pub struct CustomAppProps"), "{renamed}");
        assert!(renamed.contains(r#"rename_all = "camelCase""#), "{renamed}");
        assert!(
            renamed.contains("JsCallback < (String ,) , () >"),
            "{renamed}"
        );
        assert!(renamed.contains("pub fn __mires_export_App"), "{renamed}");
        assert!(renamed.contains(r#""CustomApp""#), "{renamed}");
        assert!(
            renamed.contains(r#"concat ! (:: core :: module_path ! () , "::CustomApp")"#),
            "{renamed}"
        );

        let flat_default = expand_ok(
            r#"export_default, rename_props = "snake_case""#,
            "pub fn Widget(initial_count: u32, on_close: Callback<()>) -> Element { todo!() }",
        );
        assert!(
            flat_default.contains(
                r#"js_export (default , name = "Widget" , crate = :: mires_react :: __private :: mires)"#
            ),
            "{flat_default}"
        );
        assert!(
            flat_default.contains("pub struct WidgetProps"),
            "{flat_default}"
        );
        assert!(
            !flat_default.contains(r#"rename_all = "camelCase""#),
            "{flat_default}"
        );
        assert!(
            flat_default.contains("JsCallback < () , () >"),
            "{flat_default}"
        );
        assert!(
            flat_default.contains("js_callback0_to_callback"),
            "{flat_default}"
        );

        let all_opt = expand_ok(
            "export",
            "pub fn Badge(label: Option<String>) -> Element { todo!() }",
        );
        assert!(
            all_opt.contains("props : :: core :: option :: Option < BadgeProps >"),
            "{all_opt}"
        );

        let def = expand_ok("export_default", "pub fn Root() -> Element { todo!() }");
        assert!(
            def.contains(r#"js_export (default , crate = :: mires_react :: __private :: mires)"#),
            "{def}"
        );

        let def_chunk = expand_ok(
            r#"export_default, chunk = "entry""#,
            "pub fn Root() -> Element { todo!() }",
        );
        assert!(
            def_chunk.contains(
                r#"js_export (default , chunk = "entry" , crate = :: mires_react :: __private :: mires)"#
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
            r#"rename_props = "camelCase""#,
            "pub fn A() -> Element { todo!() }"
        )
        .contains("requires `export` or `export_default`"));
        assert!(expand_err(
            r#"export, rename_props = "bogus""#,
            "pub fn A() -> Element { todo!() }"
        )
        .contains("unknown `rename_props` value"));
        assert!(expand_err(
            r#"export, rename_props = "camelCase", rename_props = "none""#,
            "pub fn A() -> Element { todo!() }"
        )
        .contains("duplicate `rename_props`"));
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
        #[expect(
            non_snake_case,
            reason = "verifies PascalCase component function coexists with marker struct"
        )]
        fn Sample(title: String, count: Option<i32>) -> (String, Option<i32>) {
            (title, count)
        }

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
