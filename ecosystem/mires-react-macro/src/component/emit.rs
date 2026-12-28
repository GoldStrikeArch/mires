//! Component marker struct, runtime registration, and render method codegen for `#[component]`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Attribute, Ident};

use crate::props_common::{ParamSlot, ParsedGenerics};

use super::analyze::FlattenPlan;
use super::parse::ComponentParam;
use super::props::{
    emit_build_impl, emit_optional_setters, emit_props_builder_struct, emit_props_marker_structs,
    emit_props_struct_def, emit_required_setters, emit_spread_trait_and_impls,
    emit_zero_param_props_and_builder, PropsBuilderCtx,
};

#[cfg(feature = "ssr")]
pub(super) struct SsrPlan {
    pub(super) register_root_ssr: bool,
    pub(super) ssr_fn_ident: Ident,
}

pub(super) struct ComponentEmitCtx<'a> {
    pub(super) vis: &'a syn::Visibility,
    pub(super) fn_ident: &'a Ident,
    pub(super) fn_raw_name: &'a str,
    pub(super) display_name: &'a str,
    pub(super) refresh_suffix: &'a str,
    pub(super) hook_sig: Option<&'a str>,
    pub(super) generics: &'a ParsedGenerics,
    pub(super) cfg_attrs: &'a [&'a Attribute],
    pub(super) flatten: Option<&'a FlattenPlan>,
    #[cfg(feature = "ssr")]
    pub(super) ssr: Option<&'a SsrPlan>,
    pub(super) standalone_fiber_anchor: bool,
    pub(super) no_memo: bool,
    pub(super) force_react: bool,
    pub(super) export_props_ident: Option<Ident>,
}

pub(super) fn emit_ssa_memo_anchor_tokens() -> TokenStream {
    quote! {
        #[allow(unexpected_cfgs, reason = "mires target cfg")]
        {
            #[cfg(mires)]
            let _ = ::mires_react::__private::MemoCache::new(0_u32);
        }
    }
}

pub(super) fn emit_no_memo_marker_tokens() -> TokenStream {
    quote! {
        #[allow(unexpected_cfgs, reason = "mires target cfg")]
        {
            #[cfg(mires)]
            ::mires_react::__private::mark_no_memo();
        }
    }
}

fn emit_plain_register_call(ctx: &ComponentEmitCtx<'_>, unpacked_ty: &TokenStream) -> TokenStream {
    let display_name = ctx.display_name;
    let refresh_suffix = ctx.refresh_suffix;
    let reg_fn = if ctx.force_react {
        quote! { ::mires_react::__private::register_component_react }
    } else {
        quote! { ::mires_react::__private::register_component }
    };
    quote! {
        #reg_fn::<#unpacked_ty>(
            __mires_func,
            #display_name,
            ::core::concat!(::core::module_path!(), #refresh_suffix),
        )
    }
}

fn wrap_register_call(
    ctx: &ComponentEmitCtx<'_>,
    unpacked_ty: &TokenStream,
    #[cfg(feature = "ssr")] ssr_closure: Option<TokenStream>,
) -> TokenStream {
    #[cfg(feature = "ssr")]
    let raw_register = if let Some(ssr_func) = ssr_closure {
        let display_name = ctx.display_name;
        let refresh_suffix = ctx.refresh_suffix;
        let reg_fn = if ctx.force_react {
            quote! { ::mires_react::__private::register_component_react_with_ssr }
        } else {
            quote! { ::mires_react::__private::register_component_with_ssr }
        };
        quote! {{
            let __mires_ssr_func = #ssr_func;
            #reg_fn::<#unpacked_ty>(
                __mires_func,
                __mires_ssr_func,
                #display_name,
                ::core::concat!(::core::module_path!(), #refresh_suffix),
            )
        }}
    } else {
        emit_plain_register_call(ctx, unpacked_ty)
    };
    #[cfg(not(feature = "ssr"))]
    let raw_register = emit_plain_register_call(ctx, unpacked_ty);
    if let Some(sig) = ctx.hook_sig {
        quote! {
            ::mires_react::__private::register_component_sig(#raw_register, #sig)
        }
    } else {
        raw_register
    }
}

fn emit_zero_param_render_bodies(ctx: &ComponentEmitCtx<'_>) -> (TokenStream, TokenStream) {
    let fn_ident = ctx.fn_ident;
    let turbofish = ctx.generics.turbofish_tokens();
    if let Some(flatten) = ctx.flatten {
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
                        Self::__mires_component #turbofish(),
                        ::mires_react::__private::obj0(),
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #fn_ident #turbofish()
                }
            },
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_keyed(
                        Self::__mires_component #turbofish(),
                        ::mires_react::__private::obj0(),
                        key,
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #key_helper(#fn_ident #turbofish(), key)
                }
            },
        )
    } else {
        (
            quote! {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component #turbofish(),
                    ::mires_react::__private::obj0(),
                )
            },
            quote! {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component #turbofish(),
                    ::mires_react::__private::obj0(),
                    key,
                )
            },
        )
    }
}

pub(super) fn emit_zero_param_support(ctx: &ComponentEmitCtx<'_>) -> TokenStream {
    let vis = ctx.vis;
    let fn_ident = ctx.fn_ident;
    let cfg_attrs = ctx.cfg_attrs;
    let generics = ctx.generics;
    let builder_ident = format_ident!("__MiresBuilder_{}", ctx.fn_raw_name);
    let props_ident = format_ident!("__MiresProps_{}", ctx.fn_raw_name);
    let is_generic = !generics.is_empty();
    let decl_gen = generics.decl_tokens();
    let arg_gen = generics.arg_tokens();
    let turbofish = generics.turbofish_tokens();
    let where_clause = generics.where_clause_tokens();
    let static_bounds = generics.static_bounds();
    let static_where = generics.where_clause_with(&static_bounds);

    let props_ty = if is_generic {
        quote! { #props_ident #arg_gen }
    } else {
        quote! { () }
    };
    let builder_ty = if is_generic {
        quote! { #builder_ident #arg_gen }
    } else {
        quote! { #builder_ident }
    };

    let (props_and_builder, builder_init) = emit_zero_param_props_and_builder(
        ctx,
        &props_ident,
        &builder_ident,
        &props_ty,
        &builder_ty,
    );

    #[cfg(feature = "ssr")]
    let register_call = {
        let ssr_closure = ctx.ssr.filter(|s| s.register_root_ssr).map(|ssr_plan| {
            let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
            quote! {
                ::mires_react::__private::mires::JsFn::<
                    (::mires_react::__private::mires::JsValue,),
                    ::mires_react::__private::mires::JsValue,
                >::new(|_raw: ::mires_react::__private::mires::JsValue| {
                    ::mires_react::__private::mark_no_memo();
                    #ssr_fn_ident #turbofish().as_value()
                })
            }
        });
        wrap_register_call(ctx, &props_ty, ssr_closure)
    };
    #[cfg(not(feature = "ssr"))]
    let register_call = wrap_register_call(ctx, &props_ty);

    #[cfg(feature = "ssr")]
    let ssr_render_method = {
        let ssr_render_body = if let Some(ssr_plan) = ctx.ssr {
            let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
            quote! { #ssr_fn_ident #turbofish() }
        } else {
            quote! { ::mires_react::__private::ssr_bailout() }
        };
        quote! {
            #[doc(hidden)]
            #[inline]
            #[allow(
                dead_code,
                unreachable_code,
                reason = "called by compiled SSR expansion; ssr_bailout() may diverge"
            )]
            pub fn __mires_ssr_render #decl_gen(_props: #props_ty) -> ::mires_react::__private::SsrHtml
            #where_clause
            {
                ::mires_react::__private::mark_no_memo();
                #ssr_render_body
            }
        }
    };
    #[cfg(not(feature = "ssr"))]
    let ssr_render_method = quote! {};

    let (render_unkeyed_body, render_keyed_body) = emit_zero_param_render_bodies(ctx);
    let display_name = ctx.display_name;
    let fiber_anchor = if ctx.no_memo {
        Some(emit_no_memo_marker_tokens())
    } else {
        ctx.standalone_fiber_anchor
            .then(emit_ssa_memo_anchor_tokens)
    };
    let many_methods = emit_component_many_render_methods(&ManyRenderSig {
        fn_gen: decl_gen.clone(),
        param_ident: quote! { _props },
        prop_ty: props_ty.clone(),
        where_clause: static_where.clone(),
    });

    quote! {
        #props_and_builder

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
            pub fn __mires_props_builder #decl_gen() -> #builder_ty #where_clause {
                #builder_init
            }

            #[doc(hidden)]
            #[cfg_attr(debug_assertions, inline(never))]
            #[cfg_attr(not(debug_assertions), inline)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_component #decl_gen() -> ::mires_react::__private::Component<#props_ty>
            #static_where
            {
                ::mires_react::__private::mires::js_once(|| {
                    let __mires_func = ::mires_react::__private::mires::JsFn::<
                        (::mires_react::__private::mires::JsValue,),
                        ::mires_react::__private::Element,
                    >::new(|__mires_raw: ::mires_react::__private::mires::JsValue| {
                        #fiber_anchor
                        ::mires_react::__private::warn_dropped_props_dev(
                            __mires_raw,
                            #display_name,
                        );
                        #fn_ident #turbofish()
                    });
                    #register_call
                })
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_unkeyed #decl_gen(_props: #props_ty) -> ::mires_react::__private::Element
            #static_where
            {
                #render_unkeyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_keyed #decl_gen(
                _props: #props_ty,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            #static_where
            {
                #render_keyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_unkeyed #decl_gen(_props: #props_ty) -> ::mires_react::__private::Element
            #static_where
            {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component #turbofish(),
                    ::mires_react::__private::obj0(),
                )
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_keyed #decl_gen(
                _props: #props_ty,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            #static_where
            {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component #turbofish(),
                    ::mires_react::__private::obj0(),
                    key,
                )
            }

            #many_methods

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render #decl_gen(
                _props: #props_ty,
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element
            #static_where
            {
                match key {
                    ::core::option::Option::Some(k) => Self::__mires_render_keyed(_props, k),
                    ::core::option::Option::None => Self::__mires_render_unkeyed(_props),
                }
            }

            #ssr_render_method
        }
    }
}

pub(super) fn emit_props_support(
    ctx: &ComponentEmitCtx<'_>,
    params: &[ComponentParam],
) -> TokenStream {
    let fn_raw_name = ctx.fn_raw_name;
    let bctx = PropsBuilderCtx {
        emit: ctx,
        params,
        slots: ParamSlot::build_slots_by_optionality(
            params.iter().map(|p| (&p.ident, p.is_optional())),
        ),
        props_ident: format_ident!("__MiresProps_{fn_raw_name}"),
        builder_ident: format_ident!("__MiresBuilder_{fn_raw_name}"),
        lit_builder_ident: format_ident!("__MiresLitBuilder_{fn_raw_name}"),
        closure_builder_ident: format_ident!("__MiresClosureBuilder_{fn_raw_name}"),
        closure0_builder_ident: format_ident!("__MiresClosure0Builder_{fn_raw_name}"),
        missing_ident: format_ident!("__MiresMissing_{fn_raw_name}"),
        set_ident: format_ident!("__MiresSet_{fn_raw_name}"),
        spread_trait_ident: format_ident!("__MiresSpread_{fn_raw_name}"),
    };

    let marker_structs = emit_props_marker_structs(&bctx);
    let props_struct_tokens = emit_props_struct_def(&bctx);
    let builder_struct = emit_props_builder_struct(&bctx);
    let spread_trait_tokens = emit_spread_trait_and_impls(&bctx);
    let required_setter_impls = emit_required_setters(&bctx);
    let optional_setter_impl = emit_optional_setters(&bctx);
    let build_impl = emit_build_impl(&bctx);
    let marker_impl = emit_props_marker_impl(&bctx);

    let vis = ctx.vis;
    let fn_ident = ctx.fn_ident;
    let cfg_attrs = ctx.cfg_attrs;

    quote! {
        #marker_structs
        #props_struct_tokens
        #builder_struct
        #spread_trait_tokens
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

fn emit_props_register_call(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    let ctx = bctx.emit;
    let props_ident = &bctx.props_ident;
    let generics = ctx.generics;
    let is_generic = !generics.is_empty();
    let arg_gen = generics.arg_tokens();
    let unpacked_ty = if is_generic || !bctx.has_declared_params() {
        quote! { #props_ident #arg_gen }
    } else {
        quote! { __MiresP }
    };
    #[cfg(feature = "ssr")]
    {
        let display_name = ctx.display_name;
        let props_ty = quote! { #props_ident #arg_gen };
        let turbofish = generics.turbofish_tokens();
        let convert_owned = if is_generic {
            quote! {
                let __mires_owned: #props_ty = ::core::clone::Clone::clone(__mires_p);
            }
        } else {
            quote! {
                let __mires_owned: #props_ident =
                    ::core::convert::Into::into(::core::clone::Clone::clone(__mires_p));
            }
        };
        let ssr_closure = ctx.ssr.filter(|s| s.register_root_ssr).map(|ssr_plan| {
            let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
            let param_idents = bctx.params.iter().map(|p| &p.ident);
            quote! {
                ::mires_react::__private::mires::JsFn::<
                    (::mires_react::__private::mires::JsValue,),
                    ::mires_react::__private::mires::JsValue,
                >::new(|__mires_raw: ::mires_react::__private::mires::JsValue| {
                    ::mires_react::__private::mark_no_memo();
                    ::mires_react::__private::unpack_rust_props::<
                        #unpacked_ty,
                        ::mires_react::__private::SsrHtml,
                    >(__mires_raw, #display_name, |__mires_p: &#unpacked_ty| {
                        ::mires_react::__private::mark_no_memo();
                        #convert_owned
                        #ssr_fn_ident #turbofish(#(__mires_owned.#param_idents),*)
                    })
                    .as_value()
                })
            }
        });
        wrap_register_call(ctx, &unpacked_ty, ssr_closure)
    }
    #[cfg(not(feature = "ssr"))]
    {
        wrap_register_call(ctx, &unpacked_ty)
    }
}

struct PropsRenderSig {
    comp_fn_gen: TokenStream,
    comp_ret_ty: TokenStream,
    comp_where: TokenStream,
    comp_unpack_ty: TokenStream,
    comp_owned_bind: TokenStream,
    render_fn_gen: TokenStream,
    render_prop_ty: TokenStream,
    render_where: TokenStream,
    comp_call_turbofish: TokenStream,
}

fn build_props_render_sig(bctx: &PropsBuilderCtx<'_>) -> PropsRenderSig {
    let ctx = bctx.emit;
    let generics = ctx.generics;
    let props_ident = &bctx.props_ident;
    let is_generic = !generics.is_empty();
    let has_declared = bctx.has_declared_params();
    let decl_gen = generics.decl_tokens();
    let arg_gen = generics.arg_tokens();
    let turbofish = generics.turbofish_tokens();
    let props_ty = quote! { #props_ident #arg_gen };

    let (
        comp_fn_gen,
        comp_ret_ty,
        comp_where,
        comp_unpack_ty,
        comp_owned_bind,
        render_fn_gen,
        base_render_ty,
        render_where,
        comp_call_turbofish,
    ) = if is_generic && has_declared {
        let mut extra = generics.static_bounds();
        extra.push(quote! { #props_ty: ::core::clone::Clone + 'static });
        let gen_where = generics.where_clause_with(&extra);
        (
            decl_gen.clone(),
            props_ty.clone(),
            gen_where.clone(),
            props_ty.clone(),
            quote! {
                let __mires_owned: #props_ty = ::core::clone::Clone::clone(__mires_p);
            },
            decl_gen,
            props_ty,
            gen_where,
            turbofish,
        )
    } else if is_generic {
        let static_where = generics.where_clause_with(&generics.static_bounds());
        (
            decl_gen.clone(),
            props_ty.clone(),
            static_where.clone(),
            props_ty.clone(),
            quote! {},
            decl_gen,
            props_ty,
            static_where,
            turbofish,
        )
    } else if has_declared {
        let p_gen = quote! {
            <__MiresP: ::core::clone::Clone + ::core::convert::Into<#props_ident> + 'static>
        };
        (
            p_gen.clone(),
            quote! { __MiresP },
            quote! {},
            quote! { __MiresP },
            quote! {
                let __mires_owned: #props_ident =
                    ::core::convert::Into::into(::core::clone::Clone::clone(__mires_p));
            },
            p_gen,
            quote! { __MiresP },
            quote! {},
            quote! { ::<__MiresP> },
        )
    } else {
        (
            quote! {},
            quote! { #props_ident },
            quote! {},
            quote! { #props_ident },
            quote! {},
            quote! {},
            quote! { #props_ident },
            quote! {},
            quote! {},
        )
    };

    let render_prop_ty = if bctx.has_rest() {
        quote! { (#base_render_ty, ::core::option::Option<::mires_react::__private::RestProps>) }
    } else {
        base_render_ty
    };

    PropsRenderSig {
        comp_fn_gen,
        comp_ret_ty,
        comp_where,
        comp_unpack_ty,
        comp_owned_bind,
        render_fn_gen,
        render_prop_ty,
        render_where,
        comp_call_turbofish,
    }
}

#[cfg(feature = "ssr")]
fn emit_props_ssr_render_method(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    let ctx = bctx.emit;
    let generics = ctx.generics;
    let props_ident = &bctx.props_ident;
    let decl_gen = generics.decl_tokens();
    let arg_gen = generics.arg_tokens();
    let turbofish = generics.turbofish_tokens();
    let where_clause = generics.where_clause_tokens();
    let props_ty = quote! { #props_ident #arg_gen };

    let (ssr_param, ssr_render_body) = if bctx.has_rest() {
        let declared_bind = if bctx.has_declared_params() {
            quote! { props }
        } else {
            quote! { _props }
        };
        let param = quote! {
            (#declared_bind, __mires_rest): (
                #props_ty,
                ::core::option::Option<::mires_react::__private::RestProps>,
            )
        };
        let body = if let Some(ssr_plan) = ctx.ssr {
            let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
            let call_args = bctx.params.iter().map(|p| {
                if p.is_rest() {
                    quote! { __mires_rest }
                } else {
                    let id = &p.ident;
                    quote! { props.#id }
                }
            });
            quote! {
                let __mires_rest =
                    __mires_rest.unwrap_or_else(::mires_react::__private::empty_rest_props);
                #ssr_fn_ident #turbofish(#(#call_args),*)
            }
        } else {
            quote! {
                let _ = (#declared_bind, __mires_rest);
                ::mires_react::__private::ssr_bailout()
            }
        };
        (param, body)
    } else {
        let param = quote! { props: #props_ty };
        let body = if let Some(ssr_plan) = ctx.ssr {
            let ssr_fn_ident = &ssr_plan.ssr_fn_ident;
            let param_idents = bctx.params.iter().map(|p| &p.ident);
            quote! { #ssr_fn_ident #turbofish(#(props.#param_idents),*) }
        } else {
            quote! {
                let _ = props;
                ::mires_react::__private::ssr_bailout()
            }
        };
        (param, body)
    };

    quote! {
        #[doc(hidden)]
        #[inline]
        #[allow(
            dead_code,
            unreachable_code,
            reason = "called by compiled SSR expansion; ssr_bailout() may diverge"
        )]
        pub fn __mires_ssr_render #decl_gen(#ssr_param) -> ::mires_react::__private::SsrHtml
        #where_clause
        {
            ::mires_react::__private::mark_no_memo();
            #ssr_render_body
        }
    }
}

fn emit_props_component_closure_body(
    bctx: &PropsBuilderCtx<'_>,
    sig: &PropsRenderSig,
) -> TokenStream {
    let ctx = bctx.emit;
    let fn_ident = ctx.fn_ident;
    let display_name = ctx.display_name;
    let turbofish = ctx.generics.turbofish_tokens();
    let fiber_anchor = if ctx.no_memo {
        Some(emit_no_memo_marker_tokens())
    } else {
        ctx.standalone_fiber_anchor
            .then(emit_ssa_memo_anchor_tokens)
    };
    let inner_no_memo = ctx.no_memo.then(emit_no_memo_marker_tokens);
    let comp_unpack_ty = &sig.comp_unpack_ty;
    let comp_owned_bind = &sig.comp_owned_bind;

    if bctx.has_rest() {
        if !bctx.has_declared_params() {
            quote! {
                #fiber_anchor
                let __mires_rest =
                    ::mires_react::__private::extract_rest_props(__mires_raw, &["__p"]);
                #fn_ident #turbofish(__mires_rest)
            }
        } else {
            let call_args = bctx.params.iter().map(|p| {
                if p.is_rest() {
                    quote! { __mires_rest }
                } else {
                    let id = &p.ident;
                    quote! { __mires_owned.#id }
                }
            });
            quote! {
                #fiber_anchor
                let __mires_rest =
                    ::mires_react::__private::extract_rest_props(__mires_raw, &["__p"]);
                ::mires_react::__private::unpack_rust_props_declared::<
                    #comp_unpack_ty,
                    ::mires_react::__private::Element,
                >(__mires_raw, |__mires_p: &#comp_unpack_ty| {
                    #inner_no_memo
                    #comp_owned_bind
                    #fn_ident #turbofish(#(#call_args),*)
                })
            }
        }
    } else {
        let param_idents = bctx.params.iter().map(|p| &p.ident);
        quote! {
            #fiber_anchor
            ::mires_react::__private::unpack_rust_props::<
                #comp_unpack_ty,
                ::mires_react::__private::Element,
            >(__mires_raw, #display_name, |__mires_p: &#comp_unpack_ty| {
                #inner_no_memo
                #comp_owned_bind
                #fn_ident #turbofish(#(__mires_owned.#param_idents),*)
            })
        }
    }
}

fn emit_props_marker_impl(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    let ctx = bctx.emit;
    let fn_ident = ctx.fn_ident;
    let cfg_attrs = ctx.cfg_attrs;
    let generics = ctx.generics;
    let builder_ident = &bctx.builder_ident;
    let missing_ident = &bctx.missing_ident;
    let is_generic = !generics.is_empty();
    let decl_gen = generics.decl_tokens();
    let where_clause = generics.where_clause_tokens();

    let init_builder_args =
        generics.builder_args_tokens(bctx.req_type_params().map(|_| quote! { #missing_ident }));
    let init_builder_ty = quote! { #builder_ident #init_builder_args };
    let mut init_builder_fields: Vec<TokenStream> = bctx
        .slots
        .iter()
        .map(|slot| match slot {
            ParamSlot::Required { field, .. } => quote! { #field: #missing_ident {} },
            ParamSlot::Optional { field, .. } => {
                quote! { #field: ::core::option::Option::None }
            }
        })
        .collect();
    if is_generic {
        init_builder_fields.push(quote! { __mires_marker: ::core::marker::PhantomData });
    }

    let sig = build_props_render_sig(bctx);
    let register_call = emit_props_register_call(bctx);
    #[cfg(feature = "ssr")]
    let ssr_render_method = emit_props_ssr_render_method(bctx);
    #[cfg(not(feature = "ssr"))]
    let ssr_render_method = quote! {};

    let component_closure_body = emit_props_component_closure_body(bctx, &sig);
    let (render_unkeyed_body, render_keyed_body) = emit_props_render_bodies(bctx, &sig);
    let (boundary_unkeyed_body, boundary_keyed_body) = emit_props_boundary_bodies(bctx, &sig);
    let many_methods = emit_component_many_render_methods(&ManyRenderSig {
        fn_gen: sig.render_fn_gen.clone(),
        param_ident: quote! { props },
        prop_ty: sig.render_prop_ty.clone(),
        where_clause: sig.render_where.clone(),
    });

    let comp_fn_gen = &sig.comp_fn_gen;
    let comp_ret_ty = &sig.comp_ret_ty;
    let comp_where = &sig.comp_where;
    let render_fn_gen = &sig.render_fn_gen;
    let render_prop_ty = &sig.render_prop_ty;
    let render_where = &sig.render_where;

    quote! {
        #(#cfg_attrs)*
        impl #fn_ident {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_props_builder #decl_gen() -> #init_builder_ty #where_clause {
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
            pub fn __mires_component #comp_fn_gen() -> ::mires_react::__private::Component<#comp_ret_ty>
            #comp_where
            {
                ::mires_react::__private::mires::js_once(|| {
                    let __mires_func = ::mires_react::__private::mires::JsFn::<
                        (::mires_react::__private::mires::JsValue,),
                        ::mires_react::__private::Element,
                    >::new(|__mires_raw: ::mires_react::__private::mires::JsValue| {
                        #component_closure_body
                    });
                    #register_call
                })
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_unkeyed #render_fn_gen(
                props: #render_prop_ty,
            ) -> ::mires_react::__private::Element
            #render_where
            {
                #render_unkeyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render_keyed #render_fn_gen(
                props: #render_prop_ty,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            #render_where
            {
                #render_keyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_unkeyed #render_fn_gen(
                props: #render_prop_ty,
            ) -> ::mires_react::__private::Element
            #render_where
            {
                #boundary_unkeyed_body
            }

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion inside ErrorBoundary/Suspense")]
            pub fn __mires_render_boundary_keyed #render_fn_gen(
                props: #render_prop_ty,
                key: ::mires_react::__private::mires::JsValue,
            ) -> ::mires_react::__private::Element
            #render_where
            {
                #boundary_keyed_body
            }

            #many_methods

            #[doc(hidden)]
            #[inline]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn __mires_render #render_fn_gen(
                props: #render_prop_ty,
                key: ::core::option::Option<::mires_react::__private::mires::JsValue>,
            ) -> ::mires_react::__private::Element
            #render_where
            {
                match key {
                    ::core::option::Option::Some(k) => Self::__mires_render_keyed(props, k),
                    ::core::option::Option::None => Self::__mires_render_unkeyed(props),
                }
            }

            #ssr_render_method
        }
    }
}

fn emit_props_boundary_bodies(
    bctx: &PropsBuilderCtx<'_>,
    sig: &PropsRenderSig,
) -> (TokenStream, TokenStream) {
    let comp_call_turbofish = &sig.comp_call_turbofish;
    if bctx.has_rest() {
        (
            quote! {
                match props.1 {
                    ::core::option::Option::None => ::mires_react::__private::jsx_component_unkeyed(
                        Self::__mires_component #comp_call_turbofish(),
                        ::mires_react::__private::pack_rust_props(props.0),
                    ),
                    ::core::option::Option::Some(__mires_rest) => {
                        ::mires_react::__private::jsx_component_with_ref_unkeyed(
                            Self::__mires_component #comp_call_turbofish(),
                            ::mires_react::__private::pack_rust_props_with_rest_some(
                                props.0,
                                __mires_rest,
                            ),
                        )
                    }
                }
            },
            quote! {
                match props.1 {
                    ::core::option::Option::None => ::mires_react::__private::jsx_component_keyed(
                        Self::__mires_component #comp_call_turbofish(),
                        ::mires_react::__private::pack_rust_props(props.0),
                        key,
                    ),
                    ::core::option::Option::Some(__mires_rest) => {
                        ::mires_react::__private::jsx_component_with_ref_keyed(
                            Self::__mires_component #comp_call_turbofish(),
                            ::mires_react::__private::pack_rust_props_with_rest_some(
                                props.0,
                                __mires_rest,
                            ),
                            key,
                        )
                    }
                }
            },
        )
    } else {
        (
            quote! {
                ::mires_react::__private::jsx_component_unkeyed(
                    Self::__mires_component #comp_call_turbofish(),
                    ::mires_react::__private::pack_rust_props(props),
                )
            },
            quote! {
                ::mires_react::__private::jsx_component_keyed(
                    Self::__mires_component #comp_call_turbofish(),
                    ::mires_react::__private::pack_rust_props(props),
                    key,
                )
            },
        )
    }
}

fn emit_props_render_bodies(
    bctx: &PropsBuilderCtx<'_>,
    sig: &PropsRenderSig,
) -> (TokenStream, TokenStream) {
    let ctx = bctx.emit;
    if bctx.has_rest() {
        return emit_props_boundary_bodies(bctx, sig);
    }
    let fn_ident = ctx.fn_ident;
    let props_ident = &bctx.props_ident;
    let generics = ctx.generics;
    let is_generic = !generics.is_empty();
    let turbofish = generics.turbofish_tokens();
    let param_idents: Vec<&Ident> = bctx.params.iter().map(|p| &p.ident).collect();
    let comp_call_turbofish = &sig.comp_call_turbofish;
    let flat_props_bind = if is_generic {
        quote! {}
    } else {
        quote! { let props: #props_ident = ::core::convert::Into::into(props); }
    };
    if let Some(flatten) = ctx.flatten {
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
                        Self::__mires_component #comp_call_turbofish(),
                        ::mires_react::__private::pack_rust_props(props),
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #flat_props_bind
                    #fn_ident #turbofish(#(props.#param_idents),*)
                }
            },
            quote! {
                #[cfg(debug_assertions)]
                {
                    ::mires_react::__private::jsx_component_keyed(
                        Self::__mires_component #comp_call_turbofish(),
                        ::mires_react::__private::pack_rust_props(props),
                        key,
                    )
                }
                #[cfg(not(debug_assertions))]
                {
                    #flat_props_bind
                    #key_helper(#fn_ident #turbofish(#(props.#param_idents),*), key)
                }
            },
        )
    } else {
        emit_props_boundary_bodies(bctx, sig)
    }
}

struct ManyRenderSig {
    fn_gen: TokenStream,
    param_ident: TokenStream,
    prop_ty: TokenStream,
    where_clause: TokenStream,
}

fn emit_component_many_render_methods(sig: &ManyRenderSig) -> TokenStream {
    let fn_gen = &sig.fn_gen;
    let param_ident = &sig.param_ident;
    let prop_ty = &sig.prop_ty;
    let where_clause = &sig.where_clause;

    quote! {
        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
        pub fn __mires_render_many_unkeyed #fn_gen(
            #param_ident: #prop_ty,
        ) -> ::mires_react::__private::Element
        #where_clause
        {
            Self::__mires_render_unkeyed(#param_ident)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion")]
        pub fn __mires_render_many_keyed #fn_gen(
            #param_ident: #prop_ty,
            key: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element
        #where_clause
        {
            Self::__mires_render_keyed(#param_ident, key)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
        pub fn __mires_render_boundary_many_unkeyed #fn_gen(
            #param_ident: #prop_ty,
        ) -> ::mires_react::__private::Element
        #where_clause
        {
            Self::__mires_render_boundary_unkeyed(#param_ident)
        }

        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "called by rsx! multi-child expansion inside ErrorBoundary/Suspense")]
        pub fn __mires_render_boundary_many_keyed #fn_gen(
            #param_ident: #prop_ty,
            key: ::mires_react::__private::mires::JsValue,
        ) -> ::mires_react::__private::Element
        #where_clause
        {
            Self::__mires_render_boundary_keyed(#param_ident, key)
        }
    }
}
