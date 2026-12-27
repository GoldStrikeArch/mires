//! Props struct, typestate builder, setters, and `.build()` codegen for `#[component]`.

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{Ident, Lifetime};

use crate::props_common::{strip_raw_ident, ParamSlot, PropShape, RenameProps};

use super::emit::ComponentEmitCtx;
use super::export::rename_export_prop_key;
use super::parse::ComponentParam;

pub(super) struct PropsBuilderCtx<'a> {
    pub(super) emit: &'a ComponentEmitCtx<'a>,
    pub(super) params: &'a [ComponentParam],
    pub(super) slots: Vec<ParamSlot>,
    pub(super) props_ident: Ident,
    pub(super) builder_ident: Ident,
    pub(super) missing_ident: Ident,
    pub(super) set_ident: Ident,
    pub(super) spread_trait_ident: Ident,
}

impl PropsBuilderCtx<'_> {
    pub(super) fn rest_param(&self) -> Option<&ComponentParam> {
        self.params.iter().find(|p| p.is_rest())
    }

    pub(super) fn req_type_params(&self) -> impl Iterator<Item = &Ident> {
        self.slots.iter().filter_map(ParamSlot::required_type_param)
    }

    pub(super) fn has_required(&self) -> bool {
        self.slots.iter().any(ParamSlot::is_required)
    }

    pub(super) fn builder_impl_header(&self) -> (TokenStream, TokenStream, TokenStream) {
        let generics = self.emit.generics;
        let impl_gen = generics.builder_decl_tokens(self.req_type_params());
        let self_args =
            generics.builder_args_tokens(self.req_type_params().map(|tp| quote! { #tp }));
        let where_clause = generics.where_clause_tokens();
        (impl_gen, self_args, where_clause)
    }

    pub(super) fn complete_builder_ty(&self) -> TokenStream {
        let builder_ident = &self.builder_ident;
        let set_ident = &self.set_ident;
        let complete_args = self
            .emit
            .generics
            .builder_args_tokens(self.params.iter().filter_map(|p| match p.declared_shape() {
                Some((PropShape::Required(ty), _)) => Some(quote! { #set_ident<#ty> }),
                _ => None,
            }));
        quote! { #builder_ident #complete_args }
    }
}

pub(super) fn emit_zero_param_props_and_builder(
    ctx: &ComponentEmitCtx<'_>,
    props_ident: &Ident,
    builder_ident: &Ident,
    props_ty: &TokenStream,
    builder_ty: &TokenStream,
) -> (TokenStream, TokenStream) {
    let vis = ctx.vis;
    let cfg_attrs = ctx.cfg_attrs;
    let generics = ctx.generics;
    let is_generic = !generics.is_empty();
    let decl_gen = generics.decl_tokens();
    let arg_gen = generics.arg_tokens();
    let where_clause = generics.where_clause_tokens();
    let phantom_ty = generics.phantom_ty();

    let generic_props_def = if is_generic {
        quote! {
            #(#cfg_attrs)*
            #[doc(hidden)]
            #[allow(
                non_camel_case_types,
                dead_code,
                reason = "generated generic zero-param React component props carrier"
            )]
            #vis struct #props_ident #decl_gen #where_clause {
                __mires_marker: #phantom_ty,
            }

            #(#cfg_attrs)*
            impl #decl_gen ::core::clone::Clone for #props_ident #arg_gen #where_clause {
                #[inline(always)]
                fn clone(&self) -> Self {
                    Self {
                        __mires_marker: ::core::marker::PhantomData,
                    }
                }
            }
        }
    } else {
        quote! {}
    };

    let (builder_struct, builder_init, build_ret) = if is_generic {
        (
            quote! {
                #vis struct #builder_ident #decl_gen #where_clause {
                    __mires_marker: #phantom_ty,
                }
            },
            quote! {
                #builder_ident {
                    __mires_marker: ::core::marker::PhantomData,
                }
            },
            quote! {
                #props_ident {
                    __mires_marker: ::core::marker::PhantomData,
                }
            },
        )
    } else {
        (
            quote! { #vis struct #builder_ident {} },
            quote! { #builder_ident {} },
            quote! {},
        )
    };

    let tokens = quote! {
        #generic_props_def

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated React component props builder"
        )]
        #builder_struct

        #(#cfg_attrs)*
        impl #decl_gen #builder_ty #where_clause {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, reason = "called by rsx! {...spread} macro expansion")]
            pub fn __mires_spread(self, _src: #props_ty) -> Self {
                self
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn build(self) -> #props_ty {
                #build_ret
            }
        }
    };
    (tokens, builder_init)
}

pub(super) fn emit_props_marker_structs(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    if !bctx.has_required() {
        return quote! {};
    }
    let ctx = bctx.emit;
    let vis = ctx.vis;
    let cfg_attrs = ctx.cfg_attrs;
    let fn_raw_name = ctx.fn_raw_name;
    let display_name = ctx.display_name;
    let decl_gen = ctx.generics.decl_tokens();
    let arg_gen = ctx.generics.arg_tokens();
    let where_clause = ctx.generics.where_clause_tokens();
    let missing_ident = &bctx.missing_ident;
    let set_ident = &bctx.set_ident;

    let req_traits = bctx
        .params
        .iter()
        .zip(&bctx.slots)
        .filter_map(|(param, slot)| match (param.declared_shape(), slot) {
            (Some((PropShape::Required(field_ty), _)), ParamSlot::Required { field, .. }) => {
                let prop_raw = strip_raw_ident(field);
                let trait_ident = format_ident!("__MiresProp_{fn_raw_name}_{prop_raw}");
                let diag_msg =
                    format!("missing required prop `{prop_raw}` on component `<{display_name} />`");
                let diag_label = format!("pass `{prop_raw}={{...}}` to `<{display_name} />`");
                let diag_note = format!(
                    "if `{prop_raw}` should be optional, change its type to `Option<...>` or add `#[prop(default)]`"
                );
                Some(quote! {
                    #(#cfg_attrs)*
                    #[doc(hidden)]
                    #[diagnostic::on_unimplemented(
                        message = #diag_msg,
                        label = #diag_label,
                        note = #diag_note
                    )]
                    #[allow(
                        non_camel_case_types,
                        dead_code,
                        reason = "diagnostic marker trait for missing required component prop"
                    )]
                    #vis trait #trait_ident #decl_gen #where_clause {
                        fn __mires_unwrap(self) -> #field_ty;
                    }

                    #(#cfg_attrs)*
                    impl #decl_gen #trait_ident #arg_gen for #set_ident<#field_ty> #where_clause {
                        #[inline(always)]
                        fn __mires_unwrap(self) -> #field_ty {
                            self.0
                        }
                    }
                })
            }
            _ => None,
        });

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

        #(#req_traits)*
    }
}

pub(super) fn emit_props_struct_def(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    let ctx = bctx.emit;
    let vis = ctx.vis;
    let cfg_attrs = ctx.cfg_attrs;
    let generics = ctx.generics;
    let props_ident = &bctx.props_ident;

    if !generics.is_empty() {
        let decl_gen = generics.decl_tokens();
        let arg_gen = generics.arg_tokens();
        let where_clause = generics.where_clause_tokens();
        let phantom_ty = generics.phantom_ty();
        let generic_props_fields = bctx.params.iter().map(|p| {
            let id = &p.ident;
            let ty = p.rust_ty_tokens();
            quote! { pub #id: #ty }
        });
        let clone_bounds: Vec<TokenStream> = bctx
            .params
            .iter()
            .map(|p| {
                let ty = p.rust_ty_tokens();
                quote! { #ty: ::core::clone::Clone }
            })
            .collect();
        let clone_where = generics.where_clause_with(&clone_bounds);
        let clone_fields = bctx.params.iter().map(|p| {
            let id = &p.ident;
            quote! { #id: ::core::clone::Clone::clone(&self.#id) }
        });
        quote! {
            #(#cfg_attrs)*
            #[doc(hidden)]
            #[allow(
                non_camel_case_types,
                non_snake_case,
                dead_code,
                reason = "generated generic React component props struct"
            )]
            #vis struct #props_ident #decl_gen #where_clause {
                #(#generic_props_fields,)*
                __mires_marker: #phantom_ty,
            }

            #(#cfg_attrs)*
            impl #decl_gen ::core::clone::Clone for #props_ident #arg_gen #clone_where {
                #[inline(always)]
                fn clone(&self) -> Self {
                    Self {
                        #(#clone_fields,)*
                        __mires_marker: ::core::marker::PhantomData,
                    }
                }
            }
        }
    } else {
        let props_type_params: Vec<Ident> = (0..bctx.params.len())
            .map(|i| format_ident!("__MiresPT{i}"))
            .collect();
        let props_generics_decl = bctx.params.iter().zip(&props_type_params).map(|(p, tp)| {
            let ty = p.rust_ty_tokens();
            quote! { #tp = #ty }
        });
        let props_fields = bctx.params.iter().zip(&props_type_params).map(|(p, tp)| {
            let id = &p.ident;
            quote! { pub #id: #tp }
        });
        quote! {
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
        }
    }
}

pub(super) fn emit_props_builder_struct(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    let ctx = bctx.emit;
    let vis = ctx.vis;
    let cfg_attrs = ctx.cfg_attrs;
    let generics = ctx.generics;
    let builder_ident = &bctx.builder_ident;
    let builder_generics = generics.builder_decl_tokens(bctx.req_type_params());
    let where_clause = generics.where_clause_tokens();

    let mut builder_fields: Vec<TokenStream> = bctx
        .params
        .iter()
        .zip(&bctx.slots)
        .map(|(p, slot)| match (p.declared_shape(), slot) {
            (
                Some((PropShape::Required(_), _)),
                ParamSlot::Required {
                    field, type_param, ..
                },
            ) => {
                quote! { #field: #type_param }
            }
            (
                Some((
                    PropShape::Optional {
                        inner,
                        default: None,
                    },
                    _,
                )),
                ParamSlot::Optional { field, .. },
            ) => {
                quote! { #field: ::core::option::Option<#inner> }
            }
            (
                Some((
                    PropShape::Optional {
                        default: Some(_), ..
                    }
                    | PropShape::Defaulted { .. },
                    _,
                )),
                ParamSlot::Optional { field, .. },
            ) => {
                let ty = p.rust_ty_tokens();
                quote! { #field: ::core::option::Option<#ty> }
            }
            (None, ParamSlot::Optional { field, .. }) => {
                quote! { #field: ::mires_react::__private::RestProps }
            }
            (Some((PropShape::Required(_), _)), ParamSlot::Optional { .. })
            | (_, ParamSlot::Required { .. }) => {
                unreachable!("ParamSlot variant always matches parameter optionality")
            }
        })
        .collect();
    if !generics.is_empty() {
        let phantom_ty = generics.phantom_ty();
        builder_fields.push(quote! { __mires_marker: #phantom_ty });
    }

    quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(
            non_camel_case_types,
            non_snake_case,
            dead_code,
            reason = "generated React component props builder"
        )]
        #vis struct #builder_ident #builder_generics #where_clause {
            #(#builder_fields,)*
        }
    }
}

pub(super) fn emit_required_setters(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    if !bctx.has_required() {
        return quote! {};
    }
    let ctx = bctx.emit;
    let generics = ctx.generics;
    let cfg_attrs = ctx.cfg_attrs;
    let builder_ident = &bctx.builder_ident;
    let set_ident = &bctx.set_ident;
    let (impl_gen, self_args, where_clause) = bctx.builder_impl_header();
    let marker_forward =
        (!generics.is_empty()).then(|| quote! { __mires_marker: self.__mires_marker, });

    let mut methods = Vec::new();
    for (idx, (param, slot)) in bctx.params.iter().zip(&bctx.slots).enumerate() {
        let (
            Some((PropShape::Required(field_ty), into)),
            ParamSlot::Required {
                slot_idx: target_slot,
                field: field_ident,
                ..
            },
        ) = (param.declared_shape(), slot)
        else {
            continue;
        };

        let next_args = generics.builder_args_tokens(bctx.slots.iter().filter_map(|s| match s {
            ParamSlot::Required {
                slot_idx,
                type_param,
                ..
            } => Some(if *slot_idx == *target_slot {
                quote! { #set_ident<#field_ty> }
            } else {
                quote! { #type_param }
            }),
            ParamSlot::Optional { .. } => None,
        }));

        let assign_fields = bctx.params.iter().enumerate().map(|(p_idx, p)| {
            let pid = &p.ident;
            if p_idx == idx {
                if into {
                    quote! { #pid: #set_ident(::core::convert::Into::into(__mires_value)) }
                } else {
                    quote! { #pid: #set_ident(__mires_value) }
                }
            } else {
                quote! { #pid: self.#pid }
            }
        });

        let lit_setter = format_ident!("__mires_lit_{}", strip_raw_ident(field_ident));
        let val_param = if into {
            quote! { __mires_value: impl ::core::convert::Into<#field_ty> }
        } else {
            quote! { __mires_value: #field_ty }
        };

        methods.push(quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated React component required prop setter"
            )]
            pub fn #field_ident(
                self,
                #val_param,
            ) -> #builder_ident #next_args {
                #builder_ident {
                    #(#assign_fields,)*
                    #marker_forward
                }
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated React component required string-literal prop setter"
            )]
            pub fn #lit_setter<__MiresS: ::core::convert::Into<#field_ty>>(
                self,
                __mires_value: __MiresS,
            ) -> #builder_ident #next_args {
                let __mires_conv: #field_ty = ::core::convert::Into::into(__mires_value);
                self.#field_ident(__mires_conv)
            }
        });
    }
    quote! {
        #(#cfg_attrs)*
        impl #impl_gen #builder_ident #self_args #where_clause {
            #(#methods)*
        }
    }
}

fn emit_spread_and_mixin_methods(bctx: &PropsBuilderCtx<'_>) -> Vec<TokenStream> {
    let ctx = bctx.emit;
    let generics = ctx.generics;
    let builder_ident = &bctx.builder_ident;
    let props_ident = &bctx.props_ident;
    let set_ident = &bctx.set_ident;
    let arg_gen = generics.arg_tokens();
    let props_ty = quote! { #props_ident #arg_gen };
    let marker_init =
        (!generics.is_empty()).then(|| quote! { __mires_marker: ::core::marker::PhantomData, });
    let complete_ty = bctx.complete_builder_ty();
    let mut methods = Vec::new();

    if let Some(rest_param) = bctx.rest_param() {
        let spread_trait_ident = &bctx.spread_trait_ident;
        let rest_ident = &rest_param.ident;
        methods.push(quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                reason = "called by rsx! {...spread} expansion on Rust components with rest props"
            )]
            pub fn __mires_spread<__MiresS: #spread_trait_ident<Self>>(
                self,
                __mires_src: __MiresS,
            ) -> __MiresS::Output {
                __MiresS::__mires_apply_spread(__mires_src, self)
            }

            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                reason = "called by rsx! for data-*/aria-* and mixin props on components with rest props"
            )]
            pub fn __mires_attr(
                self,
                __mires_key: &str,
                __mires_val: ::mires_react::__private::mires::JsValue,
            ) -> Self {
                ::mires_react::__private::props_set_rest(
                    self.#rest_ident,
                    __mires_key,
                    __mires_val,
                );
                self
            }
        });

        if let Some(mixin) = rest_param.rest_kind().and_then(|k| k.mixin()) {
            let mut seen_rust_names: BTreeSet<String> = BTreeSet::new();
            let mut seen_js_keys: BTreeSet<String> = BTreeSet::new();
            for p in bctx.params {
                let raw = strip_raw_ident(&p.ident);
                seen_rust_names.insert(raw.clone());
                if !p.is_rest() {
                    seen_js_keys.insert(rename_export_prop_key(&p.ident, RenameProps::CamelCase));
                    if raw == "class" || raw == "class_name" {
                        seen_rust_names.insert(String::from("class"));
                        seen_rust_names.insert(String::from("class_name"));
                        seen_js_keys.insert(String::from("className"));
                    } else if raw == "ref" || raw == "node_ref" {
                        seen_rust_names.insert(String::from("ref"));
                        seen_rust_names.insert(String::from("node_ref"));
                        seen_js_keys.insert(String::from("ref"));
                    } else if raw == "for" || raw == "html_for" {
                        seen_rust_names.insert(String::from("html_for"));
                        seen_js_keys.insert(String::from("htmlFor"));
                    }
                }
            }
            methods.extend(crate::extern_components::emit_mixin_prop_methods(
                core::slice::from_ref(mixin),
                &mut seen_rust_names,
                &mut seen_js_keys,
            ));
        }
    } else {
        let spread_fields = bctx.params.iter().map(|p| {
            let id = &p.ident;
            match p.declared_shape() {
                Some((PropShape::Required(_), _)) => quote! { #id: #set_ident(__mires_p.#id) },
                Some((PropShape::Optional { default: None, .. }, _)) => {
                    quote! { #id: __mires_p.#id }
                }
                Some((
                    PropShape::Optional {
                        default: Some(_), ..
                    }
                    | PropShape::Defaulted { .. },
                    _,
                )) => {
                    quote! { #id: ::core::option::Option::Some(__mires_p.#id) }
                }
                None => unreachable!("non-rest branch never contains rest params"),
            }
        });
        methods.push(quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                reason = "called by rsx! {...spread} expansion on Rust components"
            )]
            pub fn __mires_spread(
                self,
                __mires_src: impl ::core::convert::Into<#props_ty>,
            ) -> #complete_ty {
                let __mires_p: #props_ty = ::core::convert::Into::into(__mires_src);
                #builder_ident {
                    #(#spread_fields,)*
                    #marker_init
                }
            }
        });
    }

    methods
}

fn emit_single_optional_setter(p: &ComponentParam) -> Option<TokenStream> {
    let field_ident = &p.ident;
    let lit_setter = format_ident!("__mires_lit_{}", strip_raw_ident(field_ident));

    match p.declared_shape() {
        None => Some(quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated React component rest props setter"
            )]
            pub fn #field_ident<
                __MiresV: ::core::convert::Into<
                    ::core::option::Option<::mires_react::__private::RestProps>,
                >,
            >(
                self,
                __mires_value: __MiresV,
            ) -> Self {
                if let ::core::option::Option::Some(__mires_in) =
                    ::core::convert::Into::into(__mires_value)
                {
                    ::mires_react::__private::props_assign_obj_val(
                        self.#field_ident.as_object(),
                        __mires_in.as_object(),
                    );
                }
                self
            }
        }),
        Some((PropShape::Required(_), _)) => None,
        Some((
            PropShape::Optional {
                default: Some(_), ..
            }
            | PropShape::Defaulted { .. },
            into,
        )) => {
            let field_ty = p.rust_ty_tokens();
            let setter = if into {
                quote! {
                    #[doc(hidden)]
                    #[inline(always)]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component defaulted `into` prop setter"
                    )]
                    pub fn #field_ident(
                        mut self,
                        __mires_value: impl ::core::convert::Into<#field_ty>,
                    ) -> Self {
                        self.#field_ident = ::core::option::Option::Some(
                            ::core::convert::Into::into(__mires_value),
                        );
                        self
                    }
                }
            } else {
                quote! {
                    #[doc(hidden)]
                    #[inline(always)]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component defaulted prop setter"
                    )]
                    pub fn #field_ident(mut self, __mires_value: #field_ty) -> Self {
                        self.#field_ident = ::core::option::Option::Some(__mires_value);
                        self
                    }
                }
            };
            Some(quote! {
                #setter

                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component defaulted string-literal prop setter"
                )]
                pub fn #lit_setter<__MiresS: ::core::convert::Into<#field_ty>>(
                    mut self,
                    __mires_value: __MiresS,
                ) -> Self {
                    self.#field_ident =
                        ::core::option::Option::Some(::core::convert::Into::into(__mires_value));
                    self
                }
            })
        }
        Some((
            PropShape::Optional {
                inner,
                default: None,
            },
            into,
        )) => {
            let setter = if into {
                quote! {
                    #[doc(hidden)]
                    #[inline(always)]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component optional `into` prop setter"
                    )]
                    pub fn #field_ident<
                        __MiresM,
                        __MiresV: ::mires_react::__private::IntoOptionalPropInto<#inner, __MiresM>,
                    >(
                        mut self,
                        __mires_value: __MiresV,
                    ) -> Self {
                        self.#field_ident =
                            ::mires_react::__private::IntoOptionalPropInto::into_optional_prop_into(
                                __mires_value,
                            );
                        self
                    }
                }
            } else {
                quote! {
                    #[doc(hidden)]
                    #[inline(always)]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component optional prop setter"
                    )]
                    pub fn #field_ident<
                        __MiresV: ::core::convert::Into<::core::option::Option<#inner>>,
                    >(
                        mut self,
                        __mires_value: __MiresV,
                    ) -> Self {
                        self.#field_ident = ::core::convert::Into::into(__mires_value);
                        self
                    }
                }
            };
            Some(quote! {
                #setter

                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component optional string-literal prop setter"
                )]
                pub fn #lit_setter<__MiresS: ::core::convert::Into<#inner>>(
                    mut self,
                    __mires_value: __MiresS,
                ) -> Self {
                    self.#field_ident =
                        ::core::option::Option::Some(::core::convert::Into::into(__mires_value));
                    self
                }
            })
        }
    }
}

pub(super) fn emit_optional_setters(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    let cfg_attrs = bctx.emit.cfg_attrs;
    let builder_ident = &bctx.builder_ident;
    let mut methods = emit_spread_and_mixin_methods(bctx);
    methods.extend(bctx.params.iter().filter_map(emit_single_optional_setter));

    let (impl_gen, self_args, where_clause) = bctx.builder_impl_header();
    quote! {
        #(#cfg_attrs)*
        impl #impl_gen #builder_ident #self_args #where_clause {
            #(#methods)*
        }
    }
}

pub(super) fn emit_spread_trait_and_impls(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    let Some(rest_param) = bctx.rest_param() else {
        return quote! {};
    };
    let ctx = bctx.emit;
    let vis = ctx.vis;
    let cfg_attrs = ctx.cfg_attrs;
    let generics = ctx.generics;
    let display_name = ctx.display_name;
    let builder_ident = &bctx.builder_ident;
    let props_ident = &bctx.props_ident;
    let set_ident = &bctx.set_ident;
    let spread_trait_ident = &bctx.spread_trait_ident;
    let rest_ident = &rest_param.ident;

    let (impl_gen, self_args, where_clause) = bctx.builder_impl_header();
    let builder_ty = quote! { #builder_ident #self_args };
    let complete_ty = bctx.complete_builder_ty();
    let arg_gen = generics.arg_tokens();
    let props_ty = quote! { #props_ident #arg_gen };
    let marker_init =
        (!generics.is_empty()).then(|| quote! { __mires_marker: ::core::marker::PhantomData, });

    let diag_msg =
        format!("`{{Self}}` cannot be spread onto `<{display_name} />` via `{{...spread}}`");
    let diag_label = if let Some(export_props) = &ctx.export_props_ident {
        format!("pass `RestProps`, `&RestProps`, `JsObject`, `JsValue`, or `{export_props}`")
    } else {
        String::from("pass `RestProps`, `&RestProps`, `JsObject`, or `JsValue`")
    };

    let rest_spread_impl = quote! {
        #(#cfg_attrs)*
        impl #impl_gen #spread_trait_ident<#builder_ty>
            for ::mires_react::__private::RestProps
        #where_clause
        {
            type Output = #builder_ty;

            #[inline(always)]
            fn __mires_apply_spread(self, __mires_builder: #builder_ty) -> Self::Output {
                ::mires_react::__private::props_assign_obj_val(
                    __mires_builder.#rest_ident.as_object(),
                    self.as_object(),
                );
                __mires_builder
            }
        }
    };
    let obj_spread_impl = quote! {
        #(#cfg_attrs)*
        impl #impl_gen #spread_trait_ident<#builder_ty>
            for ::mires_react::__private::mires::JsObject
        #where_clause
        {
            type Output = #builder_ty;

            #[inline(always)]
            fn __mires_apply_spread(self, __mires_builder: #builder_ty) -> Self::Output {
                ::mires_react::__private::props_assign_obj_val(
                    __mires_builder.#rest_ident.as_object(),
                    self,
                );
                __mires_builder
            }
        }
    };
    let val_spread_impl = quote! {
        #(#cfg_attrs)*
        impl #impl_gen #spread_trait_ident<#builder_ty>
            for ::mires_react::__private::mires::JsValue
        #where_clause
        {
            type Output = #builder_ty;

            #[inline(always)]
            fn __mires_apply_spread(self, __mires_builder: #builder_ty) -> Self::Output {
                ::mires_react::__private::props_assign(
                    &__mires_builder.#rest_ident.as_object(),
                    self,
                );
                __mires_builder
            }
        }
    };

    let lt = Lifetime::new("'__mires_lt", Span::call_site());
    let ref_impl_gen = generics.builder_decl_tokens_with_lt(&lt, bctx.req_type_params());
    let ref_rest_impl = quote! {
        #(#cfg_attrs)*
        impl #ref_impl_gen #spread_trait_ident<#builder_ty>
            for &#lt ::mires_react::__private::RestProps
        #where_clause
        {
            type Output = #builder_ty;

            #[inline(always)]
            fn __mires_apply_spread(self, __mires_builder: #builder_ty) -> Self::Output {
                ::mires_react::__private::props_assign_obj_val(
                    __mires_builder.#rest_ident.as_object(),
                    (*self).as_object(),
                );
                __mires_builder
            }
        }
    };

    let props_spread_fields: Vec<TokenStream> = bctx
        .params
        .iter()
        .map(|p| {
            let id = &p.ident;
            match p.declared_shape() {
                Some((PropShape::Required(_), _)) => quote! { #id: #set_ident(__mires_p.#id) },
                Some((PropShape::Optional { default: None, .. }, _)) => {
                    quote! { #id: __mires_p.#id }
                }
                Some((
                    PropShape::Optional {
                        default: Some(_), ..
                    }
                    | PropShape::Defaulted { .. },
                    _,
                )) => quote! { #id: ::core::option::Option::Some(__mires_p.#id) },
                None => quote! { #id: __mires_builder.#id },
            }
        })
        .collect();

    let internal_props_impl = quote! {
        #(#cfg_attrs)*
        impl #impl_gen #spread_trait_ident<#builder_ty> for #props_ty #where_clause {
            type Output = #complete_ty;

            #[inline(always)]
            fn __mires_apply_spread(self, __mires_builder: #builder_ty) -> Self::Output {
                let __mires_p = self;
                ::mires_react::__private::props_assign_obj_val(
                    __mires_builder.#rest_ident.as_object(),
                    __mires_p.#rest_ident.as_object(),
                );
                #builder_ident {
                    #(#props_spread_fields,)*
                    #marker_init
                }
            }
        }
    };

    let export_props_impl = ctx.export_props_ident.as_ref().map(|export_props_ident| {
        quote! {
            #(#cfg_attrs)*
            impl #impl_gen #spread_trait_ident<#builder_ty> for #export_props_ident #where_clause {
                type Output = #complete_ty;

                #[inline(always)]
                fn __mires_apply_spread(self, __mires_builder: #builder_ty) -> Self::Output {
                    let __mires_p: #props_ty = ::core::convert::Into::into(self);
                    <#props_ty as #spread_trait_ident<#builder_ty>>::__mires_apply_spread(
                        __mires_p,
                        __mires_builder,
                    )
                }
            }
        }
    });

    quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[diagnostic::on_unimplemented(
            message = #diag_msg,
            label = #diag_label
        )]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "dispatch trait for {...spread} on React components with rest props"
        )]
        #vis trait #spread_trait_ident<__MiresB> {
            type Output;
            fn __mires_apply_spread(self, __mires_builder: __MiresB) -> Self::Output;
        }

        #rest_spread_impl
        #obj_spread_impl
        #val_spread_impl
        #ref_rest_impl
        #internal_props_impl
        #export_props_impl
    }
}

pub(super) fn emit_build_impl(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    let ctx = bctx.emit;
    let generics = ctx.generics;
    let cfg_attrs = ctx.cfg_attrs;
    let fn_raw_name = ctx.fn_raw_name;
    let builder_ident = &bctx.builder_ident;
    let props_ident = &bctx.props_ident;
    let arg_gen = generics.arg_tokens();
    let props_ty = quote! { #props_ident #arg_gen };
    let marker_init =
        (!generics.is_empty()).then(|| quote! { __mires_marker: ::core::marker::PhantomData, });

    let mut where_preds = Vec::new();
    let mut build_fields = Vec::with_capacity(bctx.params.len());

    for (p, slot) in bctx.params.iter().zip(&bctx.slots) {
        match (p.declared_shape(), slot) {
            (
                Some((PropShape::Required(_), _)),
                ParamSlot::Required {
                    field, type_param, ..
                },
            ) => {
                let prop_raw = strip_raw_ident(field);
                let trait_ident = format_ident!("__MiresProp_{fn_raw_name}_{prop_raw}");
                where_preds.push(quote! { #type_param: #trait_ident #arg_gen });
                build_fields.push(quote! { #field: #trait_ident::__mires_unwrap(self.#field) });
            }
            (
                Some((PropShape::Optional { default: None, .. }, _)),
                ParamSlot::Optional { field, .. },
            ) => {
                build_fields.push(quote! { #field: self.#field });
            }
            (
                Some((
                    PropShape::Optional {
                        default: Some(def), ..
                    }
                    | PropShape::Defaulted { default: def, .. },
                    _,
                )),
                ParamSlot::Optional { field, .. },
            ) => {
                let expr = def.unwrap_or_tokens(quote! { self.#field });
                build_fields.push(quote! { #field: #expr });
            }
            (None, ParamSlot::Optional { field, .. }) => {
                build_fields.push(quote! { #field: self.#field });
            }
            (Some((PropShape::Required(_), _)), ParamSlot::Optional { .. })
            | (_, ParamSlot::Required { .. }) => {
                unreachable!("ParamSlot variant always matches parameter optionality")
            }
        }
    }

    let (impl_gen, self_args, where_clause_impl) = bctx.builder_impl_header();
    let build_where = if where_preds.is_empty() {
        quote! {}
    } else {
        quote! { where #(#where_preds,)* }
    };

    quote! {
        #(#cfg_attrs)*
        impl #impl_gen #builder_ident #self_args #where_clause_impl {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn build(self) -> #props_ty
            #build_where
            {
                #props_ident {
                    #(#build_fields,)*
                    #marker_init
                }
            }
        }
    }
}
