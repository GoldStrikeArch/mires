//! Props struct, typestate builder, setters, and `.build()` codegen for `#[component]`.

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{Ident, Lifetime};

use crate::props_common::{
    is_non_string_primitive, is_react_node_type, strip_raw_ident,
    supports_component_callback_trait, ParamSlot, ParsedGenerics, PropShape, RenameProps,
};

use super::emit::ComponentEmitCtx;
use super::export::rename_export_prop_key;
use super::parse::ComponentParam;

pub(super) struct PropsBuilderCtx<'a> {
    pub(super) emit: &'a ComponentEmitCtx<'a>,
    pub(super) params: &'a [ComponentParam],
    pub(super) slots: Vec<ParamSlot>,
    pub(super) props_ident: Ident,
    pub(super) builder_ident: Ident,
    pub(super) lit_builder_ident: Ident,
    pub(super) closure_builder_ident: Ident,
    pub(super) closure0_builder_ident: Ident,
    pub(super) missing_ident: Ident,
    pub(super) set_ident: Ident,
    pub(super) spread_trait_ident: Ident,
}

impl PropsBuilderCtx<'_> {
    pub(super) fn rest_param(&self) -> Option<&ComponentParam> {
        self.params.iter().find(|p| p.is_rest())
    }

    pub(super) fn has_rest(&self) -> bool {
        self.rest_param().is_some()
    }

    pub(super) fn declared_params(&self) -> impl Iterator<Item = &ComponentParam> {
        self.params.iter().filter(|p| !p.is_rest())
    }

    pub(super) fn has_declared_params(&self) -> bool {
        self.params.iter().any(|p| !p.is_rest())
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

    let lit_builder_ident = format_ident!("__MiresLitBuilder_{}", ctx.fn_raw_name);
    let closure_builder_ident = format_ident!("__MiresClosureBuilder_{}", ctx.fn_raw_name);
    let closure0_builder_ident = format_ident!("__MiresClosure0Builder_{}", ctx.fn_raw_name);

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
        #[doc(hidden)]
        #[repr(transparent)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated React component string-literal props builder"
        )]
        #vis struct #lit_builder_ident<__MiresB>(__MiresB);

        #(#cfg_attrs)*
        impl #decl_gen ::mires_react::__private::IntoLitBuilder for #builder_ty #where_clause {
            type LitBuilder = #lit_builder_ident<Self>;

            #[inline(always)]
            fn into_lit_builder(self) -> Self::LitBuilder {
                #lit_builder_ident(self)
            }
        }

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[repr(transparent)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated React component closure props builder"
        )]
        #vis struct #closure_builder_ident<__MiresB>(__MiresB);

        #(#cfg_attrs)*
        impl #decl_gen ::mires_react::__private::IntoClosureBuilder for #builder_ty #where_clause {
            type ClosureBuilder = #closure_builder_ident<Self>;

            #[inline(always)]
            fn into_closure_builder(self) -> Self::ClosureBuilder {
                #closure_builder_ident(self)
            }
        }

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[repr(transparent)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated React component zero-arg closure props builder"
        )]
        #vis struct #closure0_builder_ident<__MiresB>(__MiresB);

        #(#cfg_attrs)*
        impl #decl_gen ::mires_react::__private::IntoClosure0Builder for #builder_ty #where_clause {
            type Closure0Builder = #closure0_builder_ident<Self>;

            #[inline(always)]
            fn into_closure0_builder(self) -> Self::Closure0Builder {
                #closure0_builder_ident(self)
            }
        }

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
    // Omit any `RestProps` parameter from the packed `__p` carrier struct so hoisted pass-through
    // props are never stored twice (and rest-only components become zero-sized carriers).
    let declared: Vec<&ComponentParam> = bctx.declared_params().collect();

    if !generics.is_empty() {
        let decl_gen = generics.decl_tokens();
        let arg_gen = generics.arg_tokens();
        let where_clause = generics.where_clause_tokens();
        let phantom_ty = generics.phantom_ty();
        let generic_props_fields = declared.iter().map(|p| {
            let id = &p.ident;
            let ty = p.rust_ty_tokens();
            quote! { pub #id: #ty }
        });
        let clone_bounds: Vec<TokenStream> = declared
            .iter()
            .map(|p| {
                let ty = p.rust_ty_tokens();
                quote! { #ty: ::core::clone::Clone }
            })
            .collect();
        let clone_where = generics.where_clause_with(&clone_bounds);
        let clone_fields = declared.iter().map(|p| {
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
    } else if declared.is_empty() {
        quote! {
            #(#cfg_attrs)*
            #[doc(hidden)]
            #[derive(::core::clone::Clone)]
            #[allow(
                non_camel_case_types,
                dead_code,
                reason = "generated zero-sized React component props carrier for rest-only component"
            )]
            #vis struct #props_ident {}
        }
    } else {
        let props_type_params: Vec<Ident> = (0..declared.len())
            .map(|i| format_ident!("__MiresPT{i}"))
            .collect();
        let props_generics_decl = declared.iter().zip(&props_type_params).map(|(p, tp)| {
            let ty = p.rust_ty_tokens();
            quote! { #tp = #ty }
        });
        let props_fields = declared.iter().zip(&props_type_params).map(|(p, tp)| {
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
                quote! { #field: ::core::option::Option<::mires_react::__private::RestProps> }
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

    let lit_builder_ident = &bctx.lit_builder_ident;
    let closure_builder_ident = &bctx.closure_builder_ident;
    let closure0_builder_ident = &bctx.closure0_builder_ident;
    let (impl_gen, self_args, _) = bctx.builder_impl_header();
    let builder_ty = quote! { #builder_ident #self_args };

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

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[repr(transparent)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated React component string-literal props builder"
        )]
        #vis struct #lit_builder_ident<__MiresB>(__MiresB);

        #(#cfg_attrs)*
        impl #impl_gen ::mires_react::__private::IntoLitBuilder for #builder_ty #where_clause {
            type LitBuilder = #lit_builder_ident<Self>;

            #[inline(always)]
            fn into_lit_builder(self) -> Self::LitBuilder {
                #lit_builder_ident(self)
            }
        }

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[repr(transparent)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated React component closure props builder"
        )]
        #vis struct #closure_builder_ident<__MiresB>(__MiresB);

        #(#cfg_attrs)*
        impl #impl_gen ::mires_react::__private::IntoClosureBuilder for #builder_ty #where_clause {
            type ClosureBuilder = #closure_builder_ident<Self>;

            #[inline(always)]
            fn into_closure_builder(self) -> Self::ClosureBuilder {
                #closure_builder_ident(self)
            }
        }

        #(#cfg_attrs)*
        #[doc(hidden)]
        #[repr(transparent)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated React component zero-arg closure props builder"
        )]
        #vis struct #closure0_builder_ident<__MiresB>(__MiresB);

        #(#cfg_attrs)*
        impl #impl_gen ::mires_react::__private::IntoClosure0Builder for #builder_ty #where_clause {
            type Closure0Builder = #closure0_builder_ident<Self>;

            #[inline(always)]
            fn into_closure0_builder(self) -> Self::Closure0Builder {
                #closure0_builder_ident(self)
            }
        }
    }
}

fn emit_required_companion_methods(
    field_ident: &Ident,
    field_ty: &syn::Type,
    use_trait: bool,
    into: bool,
    next_ty: &TokenStream,
) -> (TokenStream, TokenStream, TokenStream) {
    let lit_method = if !into && is_non_string_primitive(field_ty) {
        quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated React component required primitive literal prop setter"
            )]
            pub fn #field_ident(
                self,
                __mires_value: #field_ty,
            ) -> #next_ty {
                self.0.#field_ident(__mires_value)
            }
        }
    } else {
        quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated React component required string-literal prop setter"
            )]
            pub fn #field_ident<__MiresS: ::core::convert::Into<#field_ty>>(
                self,
                __mires_value: __MiresS,
            ) -> #next_ty {
                let __mires_conv: #field_ty = ::core::convert::Into::into(__mires_value);
                self.0.#field_ident(__mires_conv)
            }
        }
    };

    let (closure_method, closure0_method) = if use_trait {
        (
            quote! {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component required type-based closure prop setter"
                )]
                pub fn #field_ident<__MiresF>(
                    self,
                    __mires_value: __MiresF,
                ) -> #next_ty
                where
                    #field_ty: ::mires_react::__private::ComponentClosureTarget<__MiresF>,
                    __MiresF: ::core::ops::Fn(
                        <#field_ty as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::Arg,
                    ) -> <#field_ty as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::Ret
                        + 'static,
                {
                    self.0.#field_ident(
                        <#field_ty as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::from_component_closure(
                            __mires_value,
                        ),
                    )
                }
            },
            quote! {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component required type-based zero-arg closure prop setter"
                )]
                pub fn #field_ident<__MiresF>(
                    self,
                    __mires_value: __MiresF,
                ) -> #next_ty
                where
                    #field_ty: ::mires_react::__private::ComponentClosure0Target<__MiresF>,
                    __MiresF: ::core::ops::Fn() -> <#field_ty as ::mires_react::__private::ComponentClosure0Target<__MiresF>>::Ret
                        + 'static,
                {
                    self.0.#field_ident(
                        <#field_ty as ::mires_react::__private::ComponentClosure0Target<__MiresF>>::from_component_closure0(
                            __mires_value,
                        ),
                    )
                }
            },
        )
    } else {
        let val_param = if into {
            quote! { __mires_value: impl ::core::convert::Into<#field_ty> }
        } else {
            quote! { __mires_value: #field_ty }
        };
        let forward = quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated React component required closure-builder forwarding setter"
            )]
            pub fn #field_ident(
                self,
                #val_param,
            ) -> #next_ty {
                self.0.#field_ident(__mires_value)
            }
        };
        (forward.clone(), forward)
    };

    (lit_method, closure_method, closure0_method)
}

pub(super) fn emit_required_setters(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    if !bctx.has_required() {
        return quote! {};
    }
    let ctx = bctx.emit;
    let generics = ctx.generics;
    let cfg_attrs = ctx.cfg_attrs;
    let builder_ident = &bctx.builder_ident;
    let lit_builder_ident = &bctx.lit_builder_ident;
    let closure_builder_ident = &bctx.closure_builder_ident;
    let closure0_builder_ident = &bctx.closure0_builder_ident;
    let set_ident = &bctx.set_ident;
    let (impl_gen, self_args, where_clause) = bctx.builder_impl_header();
    let builder_ty = quote! { #builder_ident #self_args };
    let marker_forward =
        (!generics.is_empty()).then(|| quote! { __mires_marker: self.__mires_marker, });

    let mut main_methods = Vec::new();
    let mut lit_methods = Vec::new();
    let mut closure_methods = Vec::new();
    let mut closure0_methods = Vec::new();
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
        let next_ty = quote! { #builder_ident #next_args };

        let use_trait = supports_component_callback_trait(field_ty, generics);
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

        let val_param = if into {
            quote! { __mires_value: impl ::core::convert::Into<#field_ty> }
        } else {
            quote! { __mires_value: #field_ty }
        };
        let main_method = quote! {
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
            ) -> #next_ty {
                #builder_ident {
                    #(#assign_fields,)*
                    #marker_forward
                }
            }
        };

        let children_lit_helpers = (strip_raw_ident(field_ident) == "children").then(|| {
            let (probe_ty, probe_ctor) = lit_children_probe_tokens(field_ty, into);
            quote! {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component required string-literal children probe"
                )]
                pub fn __mires_lit_children_probe(&self) -> #probe_ty {
                    #probe_ctor
                }

                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component required string-literal children setter"
                )]
                pub fn __mires_lit_children(
                    self,
                    __mires_value: #field_ty,
                ) -> #next_ty {
                    self.#field_ident(__mires_value)
                }
            }
        });

        main_methods.push(quote! {
            #main_method
            #children_lit_helpers
        });

        let (lit_method, closure_method, closure0_method) =
            emit_required_companion_methods(field_ident, field_ty, use_trait, into, &next_ty);
        lit_methods.push(lit_method);
        closure_methods.push(closure_method);
        closure0_methods.push(closure0_method);
    }

    quote! {
        #(#cfg_attrs)*
        impl #impl_gen #builder_ty #where_clause {
            #(#main_methods)*
        }

        #(#cfg_attrs)*
        impl #impl_gen #lit_builder_ident<#builder_ty> #where_clause {
            #(#lit_methods)*
        }

        #(#cfg_attrs)*
        impl #impl_gen #closure_builder_ident<#builder_ty> #where_clause {
            #(#closure_methods)*
        }

        #(#cfg_attrs)*
        impl #impl_gen #closure0_builder_ident<#builder_ty> #where_clause {
            #(#closure0_methods)*
        }
    }
}

struct OptionalMethodGroup {
    main: Vec<TokenStream>,
    lit: Vec<TokenStream>,
    closure: Vec<TokenStream>,
    closure0: Vec<TokenStream>,
}

fn emit_spread_and_mixin_methods(
    bctx: &PropsBuilderCtx<'_>,
    builder_ty: &TokenStream,
) -> OptionalMethodGroup {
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
    let mut main = Vec::new();
    let mut lit = Vec::new();
    let mut closure = Vec::new();
    let mut closure0 = Vec::new();

    if let Some(rest_param) = bctx.rest_param() {
        let spread_trait_ident = &bctx.spread_trait_ident;
        let rest_ident = &rest_param.ident;
        main.push(quote! {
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
                mut self,
                __mires_key: &str,
                __mires_val: ::mires_react::__private::mires::JsValue,
            ) -> Self {
                let __mires_r = self
                    .#rest_ident
                    .get_or_insert_with(::mires_react::__private::RestProps::new);
                ::mires_react::__private::props_set_rest(*__mires_r, __mires_key, __mires_val);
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
            let mixin_methods = crate::extern_components::emit_mixin_prop_methods(
                core::slice::from_ref(mixin),
                &mut seen_rust_names,
                &mut seen_js_keys,
                builder_ty,
            );
            main.extend(mixin_methods.main);
            lit.extend(mixin_methods.lit);
            closure.extend(mixin_methods.closure);
            closure0.extend(mixin_methods.closure0);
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
        main.push(quote! {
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

    OptionalMethodGroup {
        main,
        lit,
        closure,
        closure0,
    }
}

fn lit_children_probe_tokens(ty: &syn::Type, into: bool) -> (TokenStream, TokenStream) {
    if is_react_node_type(ty) || into {
        (
            quote! { ::mires_react::__private::LitChildProbe<#ty> },
            quote! { ::mires_react::__private::LitChildProbe::NEW },
        )
    } else {
        (
            quote! { ::mires_react::__private::LitChildStrFallback<#ty> },
            quote! { ::mires_react::__private::LitChildStrFallback::NEW },
        )
    }
}

fn emit_optional_children_lit_helpers(
    field_ident: &Ident,
    inner_ty: &syn::Type,
    wrap_double_some: bool,
    into: bool,
) -> TokenStream {
    let (probe_ty, probe_ctor) = lit_children_probe_tokens(inner_ty, into);
    let assigned = if wrap_double_some {
        quote! { ::core::option::Option::Some(::core::option::Option::Some(__mires_value)) }
    } else {
        quote! { ::core::option::Option::Some(__mires_value) }
    };
    quote! {
        #[doc(hidden)]
        #[inline(always)]
        #[allow(
            dead_code,
            non_snake_case,
            reason = "generated React component optional string-literal children probe"
        )]
        pub fn __mires_lit_children_probe(&self) -> #probe_ty {
            #probe_ctor
        }

        #[doc(hidden)]
        #[inline]
        #[allow(
            dead_code,
            non_snake_case,
            reason = "generated React component optional string-literal children setter"
        )]
        pub fn __mires_lit_children(mut self, __mires_value: #inner_ty) -> Self {
            self.#field_ident = #assigned;
            self
        }
    }
}

struct OptionalSetterQuad {
    main: TokenStream,
    lit: TokenStream,
    closure: TokenStream,
    closure0: TokenStream,
}

fn emit_optional_closure_methods(
    field_ident: &Ident,
    inner_ty: &syn::Type,
    wrap_some: bool,
    builder_ty: &TokenStream,
) -> (TokenStream, TokenStream) {
    let closure_arg = if wrap_some {
        quote! {
            ::core::option::Option::Some(
                <#inner_ty as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::from_component_closure(
                    __mires_value,
                ),
            )
        }
    } else {
        quote! {
            <#inner_ty as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::from_component_closure(
                __mires_value,
            )
        }
    };
    let closure0_arg = if wrap_some {
        quote! {
            ::core::option::Option::Some(
                <#inner_ty as ::mires_react::__private::ComponentClosure0Target<__MiresF>>::from_component_closure0(
                    __mires_value,
                ),
            )
        }
    } else {
        quote! {
            <#inner_ty as ::mires_react::__private::ComponentClosure0Target<__MiresF>>::from_component_closure0(
                __mires_value,
            )
        }
    };
    let closure = quote! {
        #[doc(hidden)]
        #[inline(always)]
        #[allow(
            dead_code,
            non_snake_case,
            reason = "generated React component optional/defaulted type-based closure prop setter"
        )]
        pub fn #field_ident<__MiresF>(
            self,
            __mires_value: __MiresF,
        ) -> #builder_ty
        where
            #inner_ty: ::mires_react::__private::ComponentClosureTarget<__MiresF>,
            __MiresF: ::core::ops::Fn(
                <#inner_ty as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::Arg,
            ) -> <#inner_ty as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::Ret
                + 'static,
        {
            self.0.#field_ident(#closure_arg)
        }
    };
    let closure0 = quote! {
        #[doc(hidden)]
        #[inline(always)]
        #[allow(
            dead_code,
            non_snake_case,
            reason = "generated React component optional/defaulted type-based zero-arg closure prop setter"
        )]
        pub fn #field_ident<__MiresF>(
            self,
            __mires_value: __MiresF,
        ) -> #builder_ty
        where
            #inner_ty: ::mires_react::__private::ComponentClosure0Target<__MiresF>,
            __MiresF: ::core::ops::Fn() -> <#inner_ty as ::mires_react::__private::ComponentClosure0Target<__MiresF>>::Ret
                + 'static,
        {
            self.0.#field_ident(#closure0_arg)
        }
    };
    (closure, closure0)
}

fn emit_optional_value_lit_method(
    field_ident: &Ident,
    inner_ty: &syn::Type,
    wrap_some_arg: bool,
    into: bool,
    builder_ty: &TokenStream,
) -> TokenStream {
    if !into && is_non_string_primitive(inner_ty) {
        let arg = if wrap_some_arg {
            quote! { ::core::option::Option::Some(__mires_value) }
        } else {
            quote! { __mires_value }
        };
        quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated React component optional primitive literal prop setter"
            )]
            pub fn #field_ident(self, __mires_value: #inner_ty) -> #builder_ty {
                self.0.#field_ident(#arg)
            }
        }
    } else {
        let arg = if wrap_some_arg {
            quote! { ::core::option::Option::Some(__mires_conv) }
        } else {
            quote! { __mires_conv }
        };
        quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated React component optional string-literal prop setter"
            )]
            pub fn #field_ident<__MiresS: ::core::convert::Into<#inner_ty>>(
                self,
                __mires_value: __MiresS,
            ) -> #builder_ty {
                let __mires_conv: #inner_ty = ::core::convert::Into::into(__mires_value);
                self.0.#field_ident(#arg)
            }
        }
    }
}

fn emit_rest_prop_quad(field_ident: &Ident, builder_ty: &TokenStream) -> OptionalSetterQuad {
    let main = quote! {
        #[doc(hidden)]
        #[inline]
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
            mut self,
            __mires_value: __MiresV,
        ) -> Self {
            if let ::core::option::Option::Some(__mires_in) =
                ::core::convert::Into::into(__mires_value)
            {
                let __mires_r = self
                    .#field_ident
                    .get_or_insert_with(::mires_react::__private::RestProps::new);
                __mires_r.assign(__mires_in);
            }
            self
        }
    };
    let forward = quote! {
        #[doc(hidden)]
        #[inline(always)]
        #[allow(
            dead_code,
            non_snake_case,
            reason = "generated React component rest props forwarding setter"
        )]
        pub fn #field_ident<
            __MiresV: ::core::convert::Into<
                ::core::option::Option<::mires_react::__private::RestProps>,
            >,
        >(
            self,
            __mires_value: __MiresV,
        ) -> #builder_ty {
            self.0.#field_ident(__mires_value)
        }
    };
    OptionalSetterQuad {
        main,
        lit: forward.clone(),
        closure: forward.clone(),
        closure0: forward,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits main, lit, closure, and closure0 setters for defaulted/optional-defaulted component props"
)]
fn emit_defaulted_value_quad(
    field_ident: &Ident,
    field_ty: &TokenStream,
    inner_ty: &syn::Type,
    is_opt_with_default: bool,
    into: bool,
    use_cb_trait: bool,
    children_helpers: Option<TokenStream>,
    builder_ty: &TokenStream,
) -> OptionalSetterQuad {
    let (main_setter, forward_closure) = if is_opt_with_default {
        if into {
            (
                quote! {
                    #[doc(hidden)]
                    #[inline(always)]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component optional defaulted `into` prop setter"
                    )]
                    pub fn #field_ident<
                        __MiresM,
                        __MiresV: ::mires_react::__private::IntoOptionalPropInto<#inner_ty, __MiresM>,
                    >(
                        mut self,
                        __mires_value: __MiresV,
                    ) -> Self {
                        self.#field_ident = ::core::option::Option::Some(
                            ::mires_react::__private::IntoOptionalPropInto::into_optional_prop_into(
                                __mires_value,
                            ),
                        );
                        self
                    }
                },
                quote! {
                    #[doc(hidden)]
                    #[inline(always)]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component optional defaulted `into` closure-builder forwarding setter"
                    )]
                    pub fn #field_ident<
                        __MiresM,
                        __MiresV: ::mires_react::__private::IntoOptionalPropInto<#inner_ty, __MiresM>,
                    >(
                        self,
                        __mires_value: __MiresV,
                    ) -> #builder_ty {
                        self.0.#field_ident(__mires_value)
                    }
                },
            )
        } else {
            (
                quote! {
                    #[doc(hidden)]
                    #[inline(always)]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component optional defaulted prop setter"
                    )]
                    pub fn #field_ident<
                        __MiresV: ::core::convert::Into<::core::option::Option<#inner_ty>>,
                    >(
                        mut self,
                        __mires_value: __MiresV,
                    ) -> Self {
                        self.#field_ident =
                            ::core::option::Option::Some(::core::convert::Into::into(__mires_value));
                        self
                    }
                },
                quote! {
                    #[doc(hidden)]
                    #[inline(always)]
                    #[allow(
                        dead_code,
                        non_snake_case,
                        reason = "generated React component optional defaulted closure-builder forwarding setter"
                    )]
                    pub fn #field_ident(self, __mires_value: #inner_ty) -> #builder_ty {
                        self.0.#field_ident(::core::option::Option::Some(__mires_value))
                    }
                },
            )
        }
    } else if into {
        (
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
            },
            quote! {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component defaulted `into` closure-builder forwarding setter"
                )]
                pub fn #field_ident(
                    self,
                    __mires_value: impl ::core::convert::Into<#field_ty>,
                ) -> #builder_ty {
                    self.0.#field_ident(__mires_value)
                }
            },
        )
    } else {
        (
            quote! {
                #[doc(hidden)]
                #[inline]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component defaulted prop setter"
                )]
                pub fn #field_ident(mut self, __mires_value: #field_ty) -> Self {
                    self.#field_ident = ::core::option::Option::Some(__mires_value);
                    self
                }
            },
            quote! {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component defaulted closure-builder forwarding setter"
                )]
                pub fn #field_ident(self, __mires_value: #field_ty) -> #builder_ty {
                    self.0.#field_ident(__mires_value)
                }
            },
        )
    };
    let (closure, closure0) = if use_cb_trait {
        emit_optional_closure_methods(field_ident, inner_ty, is_opt_with_default, builder_ty)
    } else {
        (forward_closure.clone(), forward_closure)
    };
    let lit = emit_optional_value_lit_method(
        field_ident,
        inner_ty,
        is_opt_with_default,
        into,
        builder_ty,
    );
    OptionalSetterQuad {
        main: quote! {
            #main_setter
            #children_helpers
        },
        lit,
        closure,
        closure0,
    }
}

fn emit_plain_optional_value_quad(
    field_ident: &Ident,
    inner: &syn::Type,
    into: bool,
    use_cb_trait: bool,
    children_helpers: Option<TokenStream>,
    builder_ty: &TokenStream,
) -> OptionalSetterQuad {
    let (main_setter, forward_closure) = if into {
        (
            quote! {
                #[doc(hidden)]
                #[inline]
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
            },
            quote! {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component optional `into` closure-builder forwarding setter"
                )]
                pub fn #field_ident<
                    __MiresM,
                    __MiresV: ::mires_react::__private::IntoOptionalPropInto<#inner, __MiresM>,
                >(
                    self,
                    __mires_value: __MiresV,
                ) -> #builder_ty {
                    self.0.#field_ident(__mires_value)
                }
            },
        )
    } else {
        (
            quote! {
                #[doc(hidden)]
                #[inline]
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
            },
            quote! {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated React component optional closure-builder forwarding setter"
                )]
                pub fn #field_ident(self, __mires_value: #inner) -> #builder_ty {
                    self.0.#field_ident(::core::option::Option::Some(__mires_value))
                }
            },
        )
    };
    let (closure, closure0) = if use_cb_trait {
        emit_optional_closure_methods(field_ident, inner, true, builder_ty)
    } else {
        (forward_closure.clone(), forward_closure)
    };
    let lit = emit_optional_value_lit_method(field_ident, inner, true, into, builder_ty);
    OptionalSetterQuad {
        main: quote! {
            #main_setter
            #children_helpers
        },
        lit,
        closure,
        closure0,
    }
}

fn emit_single_optional_setter(
    p: &ComponentParam,
    builder_ty: &TokenStream,
    generics: &ParsedGenerics,
) -> Option<OptionalSetterQuad> {
    let field_ident = &p.ident;
    let is_children = strip_raw_ident(field_ident) == "children";

    match p.declared_shape() {
        None => Some(emit_rest_prop_quad(field_ident, builder_ty)),
        Some((PropShape::Required(_), _)) => None,
        Some((
            shape @ (PropShape::Optional {
                default: Some(_), ..
            }
            | PropShape::Defaulted { .. }),
            into,
        )) => {
            let field_ty = p.rust_ty_tokens();
            let (inner_ty, is_opt_with_default) = match shape {
                PropShape::Optional { inner, .. } => (inner, true),
                PropShape::Defaulted { ty, .. } => (ty, false),
                PropShape::Required(_) => unreachable!(),
            };
            let children_helpers = is_children.then(|| {
                emit_optional_children_lit_helpers(field_ident, inner_ty, is_opt_with_default, into)
            });
            let use_cb_trait = supports_component_callback_trait(inner_ty, generics);
            Some(emit_defaulted_value_quad(
                field_ident,
                &field_ty,
                inner_ty,
                is_opt_with_default,
                into,
                use_cb_trait,
                children_helpers,
                builder_ty,
            ))
        }
        Some((
            PropShape::Optional {
                inner,
                default: None,
            },
            into,
        )) => {
            let children_helpers = is_children
                .then(|| emit_optional_children_lit_helpers(field_ident, inner, false, into));
            let use_cb_trait = supports_component_callback_trait(inner, generics);
            Some(emit_plain_optional_value_quad(
                field_ident,
                inner,
                into,
                use_cb_trait,
                children_helpers,
                builder_ty,
            ))
        }
    }
}

pub(super) fn emit_optional_setters(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    let cfg_attrs = bctx.emit.cfg_attrs;
    let generics = bctx.emit.generics;
    let builder_ident = &bctx.builder_ident;
    let lit_builder_ident = &bctx.lit_builder_ident;
    let closure_builder_ident = &bctx.closure_builder_ident;
    let closure0_builder_ident = &bctx.closure0_builder_ident;
    let (impl_gen, self_args, where_clause) = bctx.builder_impl_header();
    let builder_ty = quote! { #builder_ident #self_args };

    let mut group = emit_spread_and_mixin_methods(bctx, &builder_ty);
    for p in bctx.params {
        if let Some(quad) = emit_single_optional_setter(p, &builder_ty, generics) {
            group.main.push(quad.main);
            group.lit.push(quad.lit);
            group.closure.push(quad.closure);
            group.closure0.push(quad.closure0);
        }
    }

    let main_methods = &group.main;
    let lit_impl = (!group.lit.is_empty()).then(|| {
        let lit_methods = &group.lit;
        quote! {
            #(#cfg_attrs)*
            impl #impl_gen #lit_builder_ident<#builder_ty> #where_clause {
                #(#lit_methods)*
            }
        }
    });
    let closure_impl = (!group.closure.is_empty()).then(|| {
        let closure_methods = &group.closure;
        quote! {
            #(#cfg_attrs)*
            impl #impl_gen #closure_builder_ident<#builder_ty> #where_clause {
                #(#closure_methods)*
            }
        }
    });
    let closure0_impl = (!group.closure0.is_empty()).then(|| {
        let closure0_methods = &group.closure0;
        quote! {
            #(#cfg_attrs)*
            impl #impl_gen #closure0_builder_ident<#builder_ty> #where_clause {
                #(#closure0_methods)*
            }
        }
    });

    quote! {
        #(#cfg_attrs)*
        impl #impl_gen #builder_ty #where_clause {
            #(#main_methods)*
        }

        #lit_impl
        #closure_impl
        #closure0_impl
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
            fn __mires_apply_spread(self, mut __mires_builder: #builder_ty) -> Self::Output {
                let __mires_r = __mires_builder
                    .#rest_ident
                    .get_or_insert_with(::mires_react::__private::RestProps::new);
                ::mires_react::__private::props_assign_obj_val(
                    __mires_r.as_object(),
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
            fn __mires_apply_spread(self, mut __mires_builder: #builder_ty) -> Self::Output {
                let __mires_r = __mires_builder
                    .#rest_ident
                    .get_or_insert_with(::mires_react::__private::RestProps::new);
                ::mires_react::__private::props_assign_obj_val(__mires_r.as_object(), self);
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
            fn __mires_apply_spread(self, mut __mires_builder: #builder_ty) -> Self::Output {
                let __mires_r = __mires_builder
                    .#rest_ident
                    .get_or_insert_with(::mires_react::__private::RestProps::new);
                ::mires_react::__private::props_assign(&__mires_r.as_object(), self);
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
            fn __mires_apply_spread(self, mut __mires_builder: #builder_ty) -> Self::Output {
                let __mires_r = __mires_builder
                    .#rest_ident
                    .get_or_insert_with(::mires_react::__private::RestProps::new);
                ::mires_react::__private::props_assign_obj_val(
                    __mires_r.as_object(),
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

    let bind_declared_self = if bctx.has_declared_params() {
        quote! { let __mires_p = self; }
    } else {
        quote! { let _ = self; }
    };
    let bind_tuple_self = if bctx.has_declared_params() {
        quote! { let (__mires_p, __mires_in_rest) = self; }
    } else {
        quote! { let (_, __mires_in_rest) = self; }
    };

    let internal_props_impl = quote! {
        #(#cfg_attrs)*
        impl #impl_gen #spread_trait_ident<#builder_ty> for #props_ty #where_clause {
            type Output = #complete_ty;

            #[inline(always)]
            fn __mires_apply_spread(self, __mires_builder: #builder_ty) -> Self::Output {
                #bind_declared_self
                #builder_ident {
                    #(#props_spread_fields,)*
                    #marker_init
                }
            }
        }

        #(#cfg_attrs)*
        impl #impl_gen #spread_trait_ident<#builder_ty>
            for (#props_ty, ::core::option::Option<::mires_react::__private::RestProps>)
        #where_clause
        {
            type Output = #complete_ty;

            #[inline(always)]
            fn __mires_apply_spread(self, mut __mires_builder: #builder_ty) -> Self::Output {
                #bind_tuple_self
                if let ::core::option::Option::Some(__mires_in) = __mires_in_rest {
                    let __mires_r = __mires_builder
                        .#rest_ident
                        .get_or_insert_with(::mires_react::__private::RestProps::new);
                    ::mires_react::__private::props_assign_obj_val(
                        __mires_r.as_object(),
                        __mires_in.as_object(),
                    );
                }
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
            (None, ParamSlot::Optional { .. }) => {
                // RestProps is returned alongside the packed props carrier rather than stored
                // inside `__MiresProps_*`.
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

    let (build_ret_ty, build_body) = if let Some(rest_param) = bctx.rest_param() {
        let rest_ident = &rest_param.ident;
        (
            quote! { (#props_ty, ::core::option::Option<::mires_react::__private::RestProps>) },
            quote! {
                (
                    #props_ident {
                        #(#build_fields,)*
                        #marker_init
                    },
                    self.#rest_ident,
                )
            },
        )
    } else {
        (
            props_ty,
            quote! {
                #props_ident {
                    #(#build_fields,)*
                    #marker_init
                }
            },
        )
    };

    quote! {
        #(#cfg_attrs)*
        impl #impl_gen #builder_ident #self_args #where_clause_impl {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn build(self) -> #build_ret_ty
            #build_where
            {
                #build_body
            }
        }
    }
}
