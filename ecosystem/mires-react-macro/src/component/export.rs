//! JavaScript export wrapper and Direct-DOM island dispatch codegen for `#[component(export)]`.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{Attribute, GenericArgument, Ident, ItemFn, PathArguments, Type};

use crate::props_common::{
    strip_raw_ident, unwrap_type_group, PropDefault, PropShape, RenameProps,
};

use super::parse::{
    ComponentAttr, ComponentParam, ComponentParamKind, ExportSpec, RenderMode, RestPropsKind,
};

/// Recognizes `Callback` / `Callback<()>` / `Callback<(A, B)>` / `Callback<T>` (bare or qualified
/// with `mires_react`).
enum CallbackArg<'a> {
    Unit,
    Single(&'a Type),
    Tuple(&'a Type, Vec<&'a Type>),
}

fn callback_arg_type(ty: &Type) -> Option<CallbackArg<'_>> {
    let Type::Path(type_path) = unwrap_type_group(ty) else {
        return None;
    };
    if type_path.qself.is_some() {
        return None;
    }
    let segments: Vec<&syn::PathSegment> = type_path.path.segments.iter().collect();
    let is_qualified_mires_react = match segments.as_slice() {
        [a, b] => {
            matches!(a.ident.to_string().as_str(), "mires_react" | "crate") && b.ident == "Callback"
        }
        [a, b, c] => {
            matches!(a.ident.to_string().as_str(), "mires_react" | "crate")
                && matches!(
                    b.ident.to_string().as_str(),
                    "events" | "prelude" | "__private"
                )
                && c.ident == "Callback"
        }
        _ => false,
    };
    let is_unqualified_or_short = match segments.as_slice() {
        [seg] => seg.ident == "Callback",
        [a, b] => {
            matches!(a.ident.to_string().as_str(), "events" | "prelude") && b.ident == "Callback"
        }
        _ => false,
    };
    if !is_qualified_mires_react && !is_unqualified_or_short {
        return None;
    }
    let last = segments.last()?;
    match &last.arguments {
        PathArguments::None if is_qualified_mires_react => Some(CallbackArg::Unit),
        PathArguments::AngleBracketed(args) if args.args.len() == 1 => match args.args.first() {
            Some(GenericArgument::Type(inner)) => match unwrap_type_group(inner) {
                Type::Tuple(t) if t.elems.is_empty() => Some(CallbackArg::Unit),
                Type::Tuple(t) if t.elems.len() <= 4 => {
                    Some(CallbackArg::Tuple(inner, t.elems.iter().collect()))
                }
                _ => Some(CallbackArg::Single(inner)),
            },
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn build_js_export_attr(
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

pub(super) struct ExportWrapperCtx<'a> {
    pub(super) vis: &'a syn::Visibility,
    pub(super) fn_ident: &'a Ident,
    pub(super) fn_raw_name: &'a str,
    pub(super) display_name: &'a str,
    pub(super) attr: &'a ComponentAttr,
    pub(super) params: &'a [ComponentParam],
    pub(super) orig_fn: &'a ItemFn,
    pub(super) cfg_attrs: &'a [&'a Attribute],
    pub(super) doc_attrs: &'a [&'a Attribute],
    pub(super) sig_marker: Option<&'a str>,
}

struct ExportPropPlan<'a> {
    param: &'a ComponentParam,
    js_key: String,
    raw_ident: Ident,
    struct_field: TokenStream,
    fwd_expr: TokenStream,
    none_expr: Option<TokenStream>,
    decode_expr: TokenStream,
}

enum ExportParamPlan<'a> {
    Declared(ExportPropPlan<'a>),
    Rest {
        param: &'a ComponentParam,
        raw_ident: Ident,
        kind: &'a RestPropsKind,
    },
}

fn export_callback_field(
    ty: &Type,
    wrap_option: bool,
    arg_names: &[String],
) -> (TokenStream, Option<TokenStream>) {
    let (inner_ty, map_fn) = match callback_arg_type(ty) {
        Some(CallbackArg::Unit) => (
            quote! { ::mires_react::__private::mires::JsCallback<(), ()> },
            Some(quote! { ::mires_react::__private::js_callback0_to_callback }),
        ),
        Some(CallbackArg::Single(arg_ty)) => (
            quote! { ::mires_react::__private::mires::JsCallback<(#arg_ty,), ()> },
            Some(quote! { ::mires_react::__private::js_callback_to_callback }),
        ),
        Some(CallbackArg::Tuple(tuple_ty, elems)) => {
            // Preserve the default single-arg tuple ABI (`onRange([1, 2])`) unless the caller
            // explicitly opts into multi-arg spreading via `#[prop(args("a", "b"))]`.
            if !arg_names.is_empty() && arg_names.len() == elems.len() {
                (
                    quote! { ::mires_react::__private::mires::JsCallback<(#(#elems,)*), ()> },
                    Some(quote! {
                        (|__mires_cb: ::mires_react::__private::mires::JsCallback<(#(#elems,)*), ()>| {
                            ::mires_react::__private::Callback::new(move |__mires_args: (#(#elems,)*)| {
                                __mires_cb.call(__mires_args)
                            })
                        })
                    }),
                )
            } else {
                (
                    quote! { ::mires_react::__private::mires::JsCallback<(#tuple_ty,), ()> },
                    Some(quote! { ::mires_react::__private::js_callback_to_callback }),
                )
            }
        }
        None => (quote! { #ty }, None),
    };
    if wrap_option {
        (quote! { ::core::option::Option<#inner_ty> }, map_fn)
    } else {
        (inner_ty, map_fn)
    }
}

fn build_export_param_plan<'a>(
    p: &'a ComponentParam,
    display_name: &str,
    rename_props: RenameProps,
) -> ExportParamPlan<'a> {
    let id = &p.ident;
    let raw_prop_name = strip_raw_ident(id);
    let raw_ident = format_ident!("__mires_raw_{raw_prop_name}", span = Span::mixed_site());

    let (shape, arg_names) = match &p.kind {
        ComponentParamKind::Rest { kind } => {
            return ExportParamPlan::Rest {
                param: p,
                raw_ident,
                kind,
            };
        }
        ComponentParamKind::Declared {
            shape, arg_names, ..
        } => (shape.as_ref(), arg_names.as_slice()),
    };

    let js_key = rename_export_prop_key(id, rename_props);
    let p_docs = &p.doc_attrs;
    let arg_attr = if arg_names.is_empty() {
        quote! {}
    } else {
        quote! { #[js_export(args(#(#arg_names),*))] }
    };

    let decode = |field_ty: &TokenStream| {
        quote! {
            ::mires_react::__private::mires::__export::__decode_export_input!(
                ::mires_react::__private::mires::__export;
                #field_ty;
                ::mires_react::__private::export_decode_prop_named;
                #raw_ident, #display_name, #js_key,
            )
        }
    };

    let (field_ty, fwd_expr, none_expr, decode_expr) = match shape {
        PropShape::Optional { inner, default } => {
            let (field_ty, map_fn) = export_callback_field(inner, true, arg_names);
            let raw_decode = decode(&field_ty);
            let (base_fwd, base_decode) = match map_fn {
                Some(cb) => (
                    quote! { __mires_props.#id.map(#cb) },
                    quote! { (#raw_decode).map(#cb) },
                ),
                None => (quote! { __mires_props.#id }, raw_decode),
            };
            let default_tokens = default.as_ref().map(PropDefault::value_tokens);
            let wrap_opt = |base: TokenStream| match &default_tokens {
                Some(def) => quote! {
                    match #base {
                        ::core::option::Option::Some(__mires_v) => ::core::option::Option::Some(__mires_v),
                        ::core::option::Option::None => #def,
                    }
                },
                None => base,
            };
            let fwd_expr = wrap_opt(base_fwd);
            let decode_expr = wrap_opt(base_decode);
            let none_val =
                default_tokens.unwrap_or_else(|| quote! { ::core::option::Option::None });
            (field_ty, fwd_expr, Some(none_val), decode_expr)
        }
        PropShape::Defaulted { ty, default } => {
            let (field_ty, map_fn) = export_callback_field(ty, true, arg_names);
            let raw_decode = decode(&field_ty);
            let (base_fwd, base_decode) = match map_fn {
                Some(cb) => (
                    quote! { __mires_props.#id.map(#cb) },
                    quote! { (#raw_decode).map(#cb) },
                ),
                None => (quote! { __mires_props.#id }, quote! { (#raw_decode) }),
            };
            let def = default.value_tokens();
            (
                field_ty,
                quote! { #base_fwd.unwrap_or_else(|| #def) },
                Some(def.clone()),
                quote! { #base_decode.unwrap_or_else(|| #def) },
            )
        }
        PropShape::Required(ty) => {
            let (field_ty, wrap_fn) = export_callback_field(ty, false, arg_names);
            let raw_decode = decode(&field_ty);
            let (fwd_expr, decode_expr) = match wrap_fn {
                Some(cb) => (
                    quote! { #cb(__mires_props.#id) },
                    quote! { #cb(#raw_decode) },
                ),
                None => (quote! { __mires_props.#id }, raw_decode),
            };
            (field_ty, fwd_expr, None, decode_expr)
        }
    };

    ExportParamPlan::Declared(ExportPropPlan {
        param: p,
        js_key,
        raw_ident,
        struct_field: quote! {
            #(#p_docs)*
            #arg_attr
            pub #id: #field_ty
        },
        fwd_expr,
        none_expr,
        decode_expr,
    })
}

pub(super) fn emit_export_props_wrapper(ctx: &ExportWrapperCtx<'_>) -> TokenStream {
    let vis = ctx.vis;
    let fn_ident = ctx.fn_ident;
    let fn_raw_name = ctx.fn_raw_name;
    let display_name = ctx.display_name;
    let attr = ctx.attr;
    let params = ctx.params;
    let cfg_attrs = ctx.cfg_attrs;
    let doc_attrs = ctx.doc_attrs;

    let props_struct_ident = format_ident!("{display_name}Props");
    let internal_props_ident = format_ident!("__MiresProps_{fn_raw_name}");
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

    let plans: Vec<ExportParamPlan<'_>> = params
        .iter()
        .map(|p| build_export_param_plan(p, display_name, rename_props))
        .collect();
    let has_declared = plans
        .iter()
        .any(|plan| matches!(plan, ExportParamPlan::Declared(_)));
    let all_optional = params.iter().all(ComponentParam::is_optional);

    let mut struct_fields = Vec::with_capacity(plans.len());
    let mut forwarded_args = Vec::with_capacity(plans.len());
    let mut from_fields = Vec::with_capacity(plans.len());
    let mut none_args = Vec::with_capacity(plans.len());

    for plan in &plans {
        match plan {
            ExportParamPlan::Declared(prop) => {
                let id = &prop.param.ident;
                let fwd_expr = &prop.fwd_expr;
                struct_fields.push(prop.struct_field.clone());
                from_fields.push(quote! { #id: #fwd_expr });
                forwarded_args.push(fwd_expr.clone());
                if let Some(n) = &prop.none_expr {
                    none_args.push(n.clone());
                }
            }
            ExportParamPlan::Rest { .. } => {
                let empty_rest = quote! { ::mires_react::__private::RestProps::new() };
                forwarded_args.push(empty_rest.clone());
                none_args.push(empty_rest);
            }
        }
    }

    let sig_stmt = ctx.sig_marker.map(|marker| {
        quote! {
            #[cfg(debug_assertions)]
            ::mires_react::__private::mark_hook_sig(#marker);
        }
    });

    let wrapper_fn_host = if !has_declared {
        quote! {
            #(#cfg_attrs)*
            #[allow(
                non_snake_case,
                dead_code,
                reason = "host-side rest-only props wrapper for JS-exported React component"
            )]
            #(#doc_attrs)*
            #[doc(hidden)]
            #vis fn #wrapper_ident(
                props: ::core::option::Option<::mires_react::__private::RestProps>,
            ) -> ::mires_react::__private::Element {
                #sig_stmt
                #fn_ident(props.unwrap_or_default())
            }
        }
    } else if all_optional {
        quote! {
            #(#cfg_attrs)*
            #[allow(
                non_snake_case,
                dead_code,
                reason = "host-side typed props-object wrapper for JS-exported React component"
            )]
            #(#doc_attrs)*
            #[doc(hidden)]
            #vis fn #wrapper_ident(
                props: ::core::option::Option<#props_struct_ident>,
            ) -> ::mires_react::__private::Element {
                #sig_stmt
                match props {
                    ::core::option::Option::Some(__mires_props) => #fn_ident(#(#forwarded_args),*),
                    ::core::option::Option::None => #fn_ident(#(#none_args),*),
                }
            }
        }
    } else {
        quote! {
            #(#cfg_attrs)*
            #[allow(
                non_snake_case,
                dead_code,
                reason = "host-side typed props-object wrapper for JS-exported React component"
            )]
            #(#doc_attrs)*
            #[doc(hidden)]
            #vis fn #wrapper_ident(
                props: #props_struct_ident,
            ) -> ::mires_react::__private::Element {
                #sig_stmt
                let __mires_props = props;
                #fn_ident(#(#forwarded_args),*)
            }
        }
    };

    let wrapper_fn_mires = emit_export_mires_wrapper(
        ctx,
        &props_struct_ident,
        has_declared,
        &wrapper_ident,
        &js_export_fn_attr,
        &plans,
    );

    let props_struct_and_from = if has_declared {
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

            #(#cfg_attrs)*
            impl ::core::convert::From<#props_struct_ident> for #internal_props_ident {
                #[inline]
                fn from(__mires_props: #props_struct_ident) -> Self {
                    Self {
                        #(#from_fields,)*
                    }
                }
            }
        }
    } else {
        quote! {}
    };

    quote! {
        #props_struct_and_from
        #wrapper_fn_host
        #wrapper_fn_mires
    }
}

fn emit_export_mires_wrapper(
    ctx: &ExportWrapperCtx<'_>,
    props_struct_ident: &Ident,
    has_declared: bool,
    wrapper_ident: &Ident,
    js_export_fn_attr: &TokenStream,
    plans: &[ExportParamPlan<'_>],
) -> TokenStream {
    let fn_ident = ctx.fn_ident;
    let display_name = ctx.display_name;
    let cfg_attrs = ctx.cfg_attrs;
    let doc_attrs = ctx.doc_attrs;
    let all_optional = ctx.params.iter().all(ComponentParam::is_optional);
    let sig_stmt = ctx.sig_marker.map(|marker| {
        quote! {
            #[cfg(debug_assertions)]
            ::mires_react::__private::mark_hook_sig(#marker);
        }
    });

    let rest_kind = plans.iter().find_map(|plan| match plan {
        ExportParamPlan::Rest { kind, .. } => Some(*kind),
        ExportParamPlan::Declared(_) => None,
    });
    let declared_js_keys: Vec<&str> = plans
        .iter()
        .filter_map(|plan| match plan {
            ExportParamPlan::Declared(prop) => Some(prop.js_key.as_str()),
            ExportParamPlan::Rest { .. } => None,
        })
        .collect();

    let (rest_only_props_carrier, raw_props_ty) = match (has_declared, rest_kind) {
        (true, None) => (
            quote! {},
            quote! { ::mires_react::__private::RawExportProps<#props_struct_ident> },
        ),
        (true, Some(kind)) => {
            let marker = kind.ts_marker_ident();
            (
                quote! {},
                quote! {
                    ::mires_react::__private::RawExportPropsWithExt<
                        #props_struct_ident,
                        ::mires_react::__private::#marker,
                    >
                },
            )
        }
        (false, Some(kind)) => {
            let marker = kind.ts_marker_ident();
            (
                quote! {
                    #[cfg(mires)]
                    #[allow(
                        non_camel_case_types,
                        dead_code,
                        reason = "zero-field TS props alias carrier for rest-only exported React component"
                    )]
                    struct #props_struct_ident {}
                },
                quote! {
                    ::mires_react::__private::RawExportPropsWithExt<
                        #props_struct_ident,
                        ::mires_react::__private::#marker,
                    >
                },
            )
        }
        (false, None) => unreachable!("zero-param exports bypass emit_export_props_wrapper"),
    };

    let (param_sig, raw_obj_init, raw_extracts) = if all_optional {
        let extracts: Vec<TokenStream> = plans
            .iter()
            .map(|plan| match plan {
                ExportParamPlan::Declared(prop) => {
                    let raw_ident = &prop.raw_ident;
                    let js_key = &prop.js_key;
                    quote! {
                        let #raw_ident = if __mires_has_props {
                            ::mires_react::__private::mires::js_prop_get(__mires_raw_props, #js_key)
                        } else {
                            ::mires_react::__private::mires::JsValue::undefined()
                        };
                    }
                }
                ExportParamPlan::Rest { raw_ident, .. } => {
                    quote! {
                        let #raw_ident = if __mires_has_props {
                            ::mires_react::__private::extract_rest_props(
                                __mires_raw_props,
                                &[#(#declared_js_keys),*],
                            )
                        } else {
                            ::mires_react::__private::empty_rest_props()
                        };
                    }
                }
            })
            .collect();
        (
            quote! { props: ::core::option::Option<#raw_props_ty> },
            quote! {
                let (__mires_has_props, __mires_raw_props) = match props {
                    ::core::option::Option::Some(__mires_p) => {
                        let __mires_v = __mires_p.as_value();
                        ::mires_react::__private::assert_props_object_named(
                            __mires_v,
                            #display_name,
                        );
                        (true, __mires_v)
                    }
                    ::core::option::Option::None => {
                        (false, ::mires_react::__private::mires::JsValue::undefined())
                    }
                };
            },
            extracts,
        )
    } else {
        let extracts: Vec<TokenStream> = plans
            .iter()
            .map(|plan| match plan {
                ExportParamPlan::Declared(prop) => {
                    let raw_ident = &prop.raw_ident;
                    let js_key = &prop.js_key;
                    quote! {
                        let #raw_ident =
                            ::mires_react::__private::mires::js_prop_get(__mires_raw_props, #js_key);
                    }
                }
                ExportParamPlan::Rest { raw_ident, .. } => {
                    quote! {
                        let #raw_ident = ::mires_react::__private::extract_rest_props(
                            __mires_raw_props,
                            &[#(#declared_js_keys),*],
                        );
                    }
                }
            })
            .collect();
        (
            quote! { props: #raw_props_ty },
            quote! {
                let __mires_raw_props = props.as_value();
                ::mires_react::__private::assert_props_object_named(
                    __mires_raw_props,
                    #display_name,
                );
            },
            extracts,
        )
    };

    let mut island_body_fn = quote! {};
    let body_tokens = if !ctx.attr.no_memo {
        let plain_body = emit_plain_export_body(ctx.orig_fn, plans);
        let ssa_vdom_tokens = quote! {
            let _ = ::mires_react::__private::MemoCache::new(0_u32);
            #plain_body
        };
        if ctx.attr.uses_island_dispatch() {
            let fn_raw_name = ctx.fn_raw_name;
            let island_body_ident = format_ident!("__mires_island_body_{fn_raw_name}");
            let island_has_props_init = if all_optional {
                quote! {
                    let __mires_has_props = !__mires_raw_props.is_undefined();
                }
            } else {
                quote! {}
            };
            island_body_fn = quote! {
                #[cfg(all(mires, not(debug_assertions)))]
                #[inline(never)]
                #[allow(
                    non_snake_case,
                    dead_code,
                    unused_variables,
                    unused_mut,
                    clippy::all,
                    reason = "linker-driven Direct-DOM island render body for exported component"
                )]
                #[doc(hidden)]
                fn #island_body_ident(
                    __mires_raw_props: ::mires_react::__private::mires::JsValue,
                ) -> ::mires_react::__private::Element {
                    #island_has_props_init
                    #(#raw_extracts)*
                    #ssa_vdom_tokens
                }
            };
            let dispatch_mode = ctx.attr.effective_render_mode().dispatch_mode_u32();
            let dispatch_tokens = quote! {
                let __mires_body_fn = ::mires_react::__private::mires::js_once(|| {
                    ::mires_react::__private::mires::JsFn::<
                        (::mires_react::__private::mires::JsValue,),
                        ::mires_react::__private::Element,
                    >::new(|__mires_p: ::mires_react::__private::mires::JsValue| {
                        #island_body_ident(__mires_p)
                    })
                });
                ::mires_react::__private::dom_island_dispatch(
                    __mires_raw_props,
                    __mires_body_fn,
                    #dispatch_mode,
                )
            };
            quote! {
                #[cfg(debug_assertions)]
                {
                    #(#raw_extracts)*
                    #ssa_vdom_tokens
                }
                #[cfg(not(debug_assertions))]
                {
                    #dispatch_tokens
                }
            }
        } else {
            quote! {
                #(#raw_extracts)*
                #ssa_vdom_tokens
            }
        }
    } else {
        let forward = emit_uncached_export_forward(fn_ident, plans);
        quote! {
            ::mires_react::__private::mark_no_memo();
            #(#raw_extracts)*
            #forward
        }
    };

    quote! {
        #(#cfg_attrs)*
        #[allow(
            unexpected_cfgs,
            reason = "mires target cfg"
        )]
        const _: () = {
            #rest_only_props_carrier

            #[cfg(mires)]
            #[allow(
                non_snake_case,
                dead_code,
                unused_variables,
                unused_mut,
                reason = "JS-exported React component raw-prop wrapper"
            )]
            #(#doc_attrs)*
            #js_export_fn_attr
            #[doc(hidden)]
            fn #wrapper_ident(
                #param_sig,
            ) -> ::mires_react::__private::Element {
                #sig_stmt
                #raw_obj_init
                #body_tokens
            }

            #island_body_fn
        };
    }
}

fn emit_zero_param_linker_island_dispatch(
    fn_raw_name: &str,
    plain_stmts: &[syn::Stmt],
    render: RenderMode,
) -> TokenStream {
    let island_body_ident = format_ident!("__mires_island_body_{fn_raw_name}");
    let dispatch_mode = render.dispatch_mode_u32();
    quote! {
        #[inline(never)]
        #[allow(
            non_snake_case,
            unused_variables,
            unused_mut,
            clippy::all,
            reason = "linker-driven Direct-DOM island render body for exported component"
        )]
        fn #island_body_ident(
            _raw: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element {
            let _ = ::mires_react::__private::MemoCache::new(0_u32);
            #(#plain_stmts)*
        }
        let __mires_body_fn = ::mires_react::__private::mires::js_once(|| {
            ::mires_react::__private::mires::JsFn::<
                (::mires_react::__private::mires::JsValue,),
                ::mires_react::__private::Element,
            >::new(|__mires_p: ::mires_react::__private::mires::JsValue| {
                #island_body_ident(__mires_p)
            })
        });
        ::mires_react::__private::dom_island_dispatch(
            ::mires_react::__private::mires::JsValue::undefined(),
            __mires_body_fn,
            #dispatch_mode,
        )
    }
}

pub(super) fn emit_zero_param_export_body(
    fn_ident: &Ident,
    orig_block: &syn::Block,
    render: RenderMode,
) -> syn::Stmt {
    let fn_raw_name = strip_raw_ident(fn_ident);
    let plain_stmts = &orig_block.stmts;
    let linker_dispatch = emit_zero_param_linker_island_dispatch(&fn_raw_name, plain_stmts, render);

    syn::parse_quote! {
        #[allow(
            unexpected_cfgs,
            unused_variables,
            unused_mut,
            reason = "mires target release Direct-DOM island dispatch"
        )]
        {
            #[cfg(all(mires, not(debug_assertions)))]
            {
                #linker_dispatch
            }
            #[cfg(not(all(mires, not(debug_assertions))))]
            {
                #[cfg(mires)]
                let _ = ::mires_react::__private::MemoCache::new(0_u32);
                #(#plain_stmts)*
            }
        }
    }
}

fn emit_plain_export_body(orig_fn: &ItemFn, plans: &[ExportParamPlan<'_>]) -> TokenStream {
    let param_binds = plans.iter().map(|plan| match plan {
        ExportParamPlan::Declared(prop) => {
            let p = prop.param;
            let id = &p.ident;
            let ty = p.rust_ty_tokens();
            let decoded = &prop.decode_expr;
            let mut_kw = if p.is_mut {
                quote! { mut }
            } else {
                quote! {}
            };
            quote! { let #mut_kw #id: #ty = #decoded; }
        }
        ExportParamPlan::Rest {
            param, raw_ident, ..
        } => {
            let id = &param.ident;
            let ty = param.rust_ty_tokens();
            let mut_kw = if param.is_mut {
                quote! { mut }
            } else {
                quote! {}
            };
            quote! { let #mut_kw #id: #ty = #raw_ident; }
        }
    });
    let stmts = &orig_fn.block.stmts;
    quote! {
        #[allow(
            unused_variables,
            unused_mut,
            reason = "linker-driven SSA memo and Direct-DOM island body"
        )]
        {
            #(#param_binds)*
            #(#stmts)*
        }
    }
}

fn emit_uncached_export_forward(fn_ident: &Ident, plans: &[ExportParamPlan<'_>]) -> TokenStream {
    let decoded_args = plans.iter().map(|plan| match plan {
        ExportParamPlan::Declared(prop) => prop.decode_expr.clone(),
        ExportParamPlan::Rest { raw_ident, .. } => quote! { #raw_ident },
    });
    quote! { #fn_ident(#(#decoded_args),*) }
}

pub(super) fn rename_export_prop_key(ident: &Ident, mode: RenameProps) -> String {
    let clean = strip_raw_ident(ident);
    if mode == RenameProps::None {
        return clean;
    }
    if clean.contains('_') {
        let leading = clean.bytes().take_while(|&b| b == b'_').count();
        let rest = &clean[leading..];
        if rest.is_empty() {
            return clean;
        }
        let trailing = rest.bytes().rev().take_while(|&b| b == b'_').count();
        let core = &rest[..rest.len() - trailing];
        let mut out = String::with_capacity(clean.len());
        out.push_str(&clean[..leading]);
        let mut first_segment = true;
        for part in core.split('_') {
            if part.is_empty() {
                continue;
            }
            if first_segment {
                out.push_str(part);
                first_segment = false;
            } else {
                let mut chars = part.chars();
                if let Some(first) = chars.next() {
                    out.push(first.to_ascii_uppercase());
                    out.push_str(chars.as_str());
                }
            }
        }
        out.push_str(&rest[rest.len() - trailing..]);
        return out;
    }
    let bytes = clean.as_bytes();
    let mut words = Vec::new();
    let mut start = 0usize;
    for i in 1..bytes.len() {
        let prev = bytes[i - 1];
        let curr = bytes[i];
        let next_lower = bytes.get(i + 1).is_some_and(u8::is_ascii_lowercase);
        let split = (prev.is_ascii_lowercase() && curr.is_ascii_uppercase())
            || (prev.is_ascii_digit() && curr.is_ascii_uppercase())
            || (prev.is_ascii_uppercase() && curr.is_ascii_uppercase() && next_lower);
        if split {
            words.push(&clean[start..i]);
            start = i;
        }
    }
    if start < bytes.len() {
        words.push(&clean[start..]);
    }
    if words.is_empty() {
        return clean;
    }
    let mut out = String::with_capacity(clean.len());
    for (idx, word) in words.iter().enumerate() {
        if idx == 0 {
            out.push_str(&word.to_ascii_lowercase());
        } else {
            let mut chars = word.chars();
            if let Some(first) = chars.next() {
                out.push(first.to_ascii_uppercase());
                out.push_str(&chars.as_str().to_ascii_lowercase());
            }
        }
    }
    out
}
