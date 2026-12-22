//! Props struct, typestate builder, setters, and `.build()` codegen for `#[component]`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::Ident;

use crate::props_common::{strip_raw_ident, ParamSlot, PropShape};

use super::emit::ComponentEmitCtx;
use super::parse::ComponentParam;

pub(super) struct PropsBuilderCtx<'a> {
    pub(super) emit: &'a ComponentEmitCtx<'a>,
    pub(super) params: &'a [ComponentParam],
    pub(super) slots: Vec<ParamSlot>,
    pub(super) props_ident: Ident,
    pub(super) builder_ident: Ident,
    pub(super) missing_ident: Ident,
    pub(super) set_ident: Ident,
}

impl PropsBuilderCtx<'_> {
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
                #[inline]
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
            #[inline]
            #[allow(dead_code, reason = "called by rsx! {...spread} macro expansion")]
            pub fn __mires_spread(self, _src: #props_ty) -> Self {
                self
            }

            #[doc(hidden)]
            #[inline]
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
        .filter_map(|(param, slot)| match (&param.shape, slot) {
            (PropShape::Required(field_ty), ParamSlot::Required { field, .. }) => {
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
                        #[inline]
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
            let ty = p.shape.rust_ty_tokens();
            quote! { pub #id: #ty }
        });
        let clone_bounds: Vec<TokenStream> = bctx
            .params
            .iter()
            .map(|p| {
                let ty = p.shape.rust_ty_tokens();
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
                #[inline]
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
            let ty = p.shape.rust_ty_tokens();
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
        .map(|(p, slot)| match (&p.shape, slot) {
            (
                PropShape::Required(_),
                ParamSlot::Required {
                    field, type_param, ..
                },
            ) => {
                quote! { #field: #type_param }
            }
            (
                PropShape::Optional {
                    inner,
                    default: None,
                },
                ParamSlot::Optional { field, .. },
            ) => {
                quote! { #field: ::core::option::Option<#inner> }
            }
            (
                PropShape::Optional {
                    default: Some(_), ..
                }
                | PropShape::Defaulted { .. },
                ParamSlot::Optional { field, .. },
            ) => {
                let ty = p.shape.rust_ty_tokens();
                quote! { #field: ::core::option::Option<#ty> }
            }
            (PropShape::Required(_), ParamSlot::Optional { .. })
            | (_, ParamSlot::Required { .. }) => {
                unreachable!("ParamSlot variant always matches PropShape optionality")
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
            PropShape::Required(field_ty),
            ParamSlot::Required {
                slot_idx: target_slot,
                field: field_ident,
                ..
            },
        ) = (&param.shape, slot)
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
                if param.into {
                    quote! { #pid: #set_ident(::core::convert::Into::into(__mires_value)) }
                } else {
                    quote! { #pid: #set_ident(__mires_value) }
                }
            } else {
                quote! { #pid: self.#pid }
            }
        });

        let lit_setter = format_ident!("__mires_lit_{}", strip_raw_ident(field_ident));
        let val_param = if param.into {
            quote! { __mires_value: impl ::core::convert::Into<#field_ty> }
        } else {
            quote! { __mires_value: #field_ty }
        };

        methods.push(quote! {
            #[doc(hidden)]
            #[inline]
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
            #[inline]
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

pub(super) fn emit_optional_setters(bctx: &PropsBuilderCtx<'_>) -> TokenStream {
    let ctx = bctx.emit;
    let generics = ctx.generics;
    let cfg_attrs = ctx.cfg_attrs;
    let builder_ident = &bctx.builder_ident;
    let props_ident = &bctx.props_ident;
    let set_ident = &bctx.set_ident;
    let arg_gen = generics.arg_tokens();
    let props_ty = quote! { #props_ident #arg_gen };
    let marker_init =
        (!generics.is_empty()).then(|| quote! { __mires_marker: ::core::marker::PhantomData, });

    let mut methods: Vec<TokenStream> = Vec::new();

    let complete_args =
        generics.builder_args_tokens(bctx.params.iter().filter_map(|p| match &p.shape {
            PropShape::Required(ty) => Some(quote! { #set_ident<#ty> }),
            PropShape::Optional { .. } | PropShape::Defaulted { .. } => None,
        }));
    let complete_ty = quote! { #builder_ident #complete_args };

    let spread_fields = bctx.params.iter().map(|p| {
        let id = &p.ident;
        match &p.shape {
            PropShape::Required(_) => quote! { #id: #set_ident(__mires_p.#id) },
            PropShape::Optional { default: None, .. } => quote! { #id: __mires_p.#id },
            PropShape::Optional {
                default: Some(_), ..
            }
            | PropShape::Defaulted { .. } => {
                quote! { #id: ::core::option::Option::Some(__mires_p.#id) }
            }
        }
    });
    methods.push(quote! {
        #[doc(hidden)]
        #[inline]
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

    for p in bctx.params {
        let field_ident = &p.ident;
        let lit_setter = format_ident!("__mires_lit_{}", strip_raw_ident(field_ident));

        match &p.shape {
            PropShape::Required(_) => {}
            PropShape::Optional {
                default: Some(_), ..
            }
            | PropShape::Defaulted { .. } => {
                let field_ty = p.shape.rust_ty_tokens();
                let setter = if p.into {
                    quote! {
                        #[doc(hidden)]
                        #[inline]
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
                    }
                };
                methods.push(quote! {
                    #setter

                    #[doc(hidden)]
                    #[inline]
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
                });
            }
            PropShape::Optional {
                inner,
                default: None,
            } => {
                let setter = if p.into {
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
                    }
                } else {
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
                    }
                };
                methods.push(quote! {
                    #setter

                    #[doc(hidden)]
                    #[inline]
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
                });
            }
        }
    }

    let (impl_gen, self_args, where_clause) = bctx.builder_impl_header();
    quote! {
        #(#cfg_attrs)*
        impl #impl_gen #builder_ident #self_args #where_clause {
            #(#methods)*
        }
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
        match (&p.shape, slot) {
            (
                PropShape::Required(_),
                ParamSlot::Required {
                    field, type_param, ..
                },
            ) => {
                let prop_raw = strip_raw_ident(field);
                let trait_ident = format_ident!("__MiresProp_{fn_raw_name}_{prop_raw}");
                where_preds.push(quote! { #type_param: #trait_ident #arg_gen });
                build_fields.push(quote! { #field: #trait_ident::__mires_unwrap(self.#field) });
            }
            (PropShape::Optional { default: None, .. }, ParamSlot::Optional { field, .. }) => {
                build_fields.push(quote! { #field: self.#field });
            }
            (
                PropShape::Optional {
                    default: Some(def), ..
                }
                | PropShape::Defaulted { default: def, .. },
                ParamSlot::Optional { field, .. },
            ) => {
                let expr = def.unwrap_or_tokens(quote! { self.#field });
                build_fields.push(quote! { #field: #expr });
            }
            (PropShape::Required(_), ParamSlot::Optional { .. })
            | (_, ParamSlot::Required { .. }) => {
                unreachable!("ParamSlot variant always matches PropShape optionality")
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
            #[inline]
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
