//! Required and optional prop setter codegen and type classifiers for `extern_components!`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::spanned::Spanned;
use syn::{GenericArgument, Ident, Lifetime, PathArguments, Type};

use crate::props_common::{
    is_owned_string_type, is_react_node_type, strip_raw_ident, unwrap_type_group, ParamSlot,
    PropShape,
};

use super::emit::ExternBuilderLayout;

pub(super) fn emit_extern_builder_setters(
    layout: &ExternBuilderLayout<'_>,
) -> (Vec<TokenStream>, Vec<TokenStream>) {
    let item = layout.item;
    let builder_ident = layout.builder;
    let missing_ident = layout.missing;
    let set_ident = layout.set;
    let cfg_attrs = &item.cfg_attrs;
    let where_clause = layout.generics().where_clause_tokens();
    let has_explicit_class = item
        .params
        .iter()
        .any(|p| strip_raw_ident(&p.ident) == "class");
    let mut required_impls = Vec::new();
    let mut optional_methods = Vec::new();

    for (param, slot) in item.params.iter().zip(layout.slots) {
        let field_ident = &param.ident;
        let raw_prop = strip_raw_ident(field_ident);
        let js_key = param.js_key(layout.rename_mode);
        let lit_setter = format_ident!("__mires_lit_{raw_prop}");
        let emit_class_alias = raw_prop == "class_name" && !has_explicit_class;

        match (slot, &param.shape) {
            (
                ParamSlot::Required {
                    slot_idx: target_slot,
                    ..
                },
                PropShape::Required(ty),
            ) => {
                let other_type_params: Vec<&Ident> = layout
                    .required_entries()
                    .filter(|(_, s, _, _)| *s != *target_slot)
                    .map(|(_, _, _, tp)| tp)
                    .collect();
                let impl_generics = layout.generics().builder_decl_tokens(other_type_params);
                let self_ty_args =
                    layout
                        .generics()
                        .builder_args_tokens(layout.required_entries().map(|(_, s, _, tp)| {
                            if s == *target_slot {
                                quote! { #missing_ident }
                            } else {
                                quote! { #tp }
                            }
                        }));
                let next_ty_args =
                    layout
                        .generics()
                        .builder_args_tokens(layout.required_entries().map(|(_, s, _, tp)| {
                            if s == *target_slot {
                                quote! { #set_ident }
                            } else {
                                quote! { #tp }
                            }
                        }));

                let setter_methods = emit_required_prop_methods(
                    field_ident,
                    &lit_setter,
                    &js_key,
                    ty,
                    *target_slot,
                    layout,
                    &next_ty_args,
                );
                let class_alias_methods = if emit_class_alias {
                    let class_ident = Ident::new("class", field_ident.span());
                    let class_lit = format_ident!("__mires_lit_class", span = field_ident.span());
                    emit_required_prop_methods(
                        &class_ident,
                        &class_lit,
                        &js_key,
                        ty,
                        *target_slot,
                        layout,
                        &next_ty_args,
                    )
                } else {
                    quote! {}
                };
                required_impls.push(quote! {
                    #(#cfg_attrs)*
                    impl #impl_generics #builder_ident #self_ty_args #where_clause {
                        #setter_methods
                        #class_alias_methods
                    }
                });
            }
            (ParamSlot::Optional { .. }, PropShape::Optional { inner, .. }) => {
                let opt_field = slot.extern_storage_field();
                let target = OptionalStoreTarget::Slot {
                    field: &opt_field,
                    js_key: &js_key,
                };
                let kind = classify_optional_prop(inner, !layout.generics().is_empty());
                optional_methods.push(emit_optional_setter(
                    field_ident,
                    &lit_setter,
                    &target,
                    &kind,
                ));
                if emit_class_alias {
                    let class_ident = Ident::new("class", field_ident.span());
                    let class_lit = format_ident!("__mires_lit_class", span = field_ident.span());
                    optional_methods.push(emit_optional_setter(
                        &class_ident,
                        &class_lit,
                        &target,
                        &kind,
                    ));
                }
            }
            _ => unreachable!("extern_components! params only use Required or Optional shapes"),
        }
    }

    (required_impls, optional_methods)
}

struct SetterMethodSpec<'a> {
    method_ident: &'a Ident,
    fn_generics: TokenStream,
    receiver: TokenStream,
    param_ty: TokenStream,
    ret_ty: TokenStream,
    where_clause: TokenStream,
    reason: &'static str,
    body: TokenStream,
}

fn emit_setter_method(spec: SetterMethodSpec<'_>) -> TokenStream {
    let SetterMethodSpec {
        method_ident,
        fn_generics,
        receiver,
        param_ty,
        ret_ty,
        where_clause,
        reason,
        body,
    } = spec;
    quote! {
        #[doc(hidden)]
        #[inline(always)]
        #[allow(dead_code, non_snake_case, reason = #reason)]
        pub fn #method_ident #fn_generics(#receiver, __mires_value: #param_ty) -> #ret_ty
        #where_clause
        {
            #body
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
    next_ty_args: &TokenStream,
) -> TokenStream {
    let builder_ident = layout.builder;
    let phantom_inits = layout.phantom_inits;
    let ret_ty = quote! { #builder_ident #next_ty_args };
    let req_forwards = layout.required_entries().map(|(_, slot, fid, _)| {
        if slot == target_slot {
            quote! { #fid: __mires_val }
        } else {
            quote! { #fid: self.#fid }
        }
    });
    let opt_forwards = layout
        .optional_entries()
        .map(|(_, fid)| quote! { #fid: self.#fid });
    let store_and_ret = quote! {
        if let ::core::option::Option::Some(ref __mires_sp) = self.__mires_spread_obj {
            ::mires_react::__private::prop_set(__mires_sp, #js_key, __mires_val);
        }
        #builder_ident {
            __mires_spread_obj: self.__mires_spread_obj,
            __mires_extra_obj: self.__mires_extra_obj,
            #(#req_forwards,)*
            #(#opt_forwards,)*
            #(#phantom_inits,)*
        }
    };

    let (
        fn_generics,
        param_ty,
        where_clause,
        convert_val,
        reason,
        lit_generics,
        lit_param_ty,
        lit_body,
        lit_reason,
    ) = if is_react_node_type(ty) {
        (
            quote! {},
            quote! { impl ::mires_react::__private::IntoReactNode },
            quote! {},
            quote! { let __mires_val = __mires_value.into_react_node().as_value(); },
            "generated external component required ReactNode prop setter",
            quote! {},
            quote! { &str },
            quote! { self.#field_ident(__mires_value) },
            "generated external component required string-literal prop setter",
        )
    } else if is_style_type(ty) {
        (
            quote! {},
            quote! { impl ::mires_react::__private::IntoStyle },
            quote! {},
            quote! { let __mires_val = __mires_value.into_style(); },
            "generated external component required Style prop setter",
            quote! { <__MiresS: ::mires_react::__private::IntoStyle> },
            quote! { __MiresS },
            quote! { self.#field_ident(__mires_value) },
            "generated external component required Style literal prop setter",
        )
    } else if is_callback_type(ty) {
        let cb_where = if !layout.generics().is_empty() {
            callback_static_where_clause(ty)
        } else {
            quote! {}
        };
        (
            quote! {},
            quote! { impl ::core::convert::Into<#ty> },
            cb_where,
            quote! {
                let __mires_cb: #ty = ::core::convert::Into::into(__mires_value);
                let __mires_val = ::mires_react::__private::callback_to_js(__mires_cb);
            },
            "generated external component required Callback prop setter",
            quote! { <__MiresS: ::core::convert::Into<#ty>> },
            quote! { __MiresS },
            quote! { self.#field_ident(__mires_value) },
            "generated external component required literal prop setter",
        )
    } else if is_f64_type(ty) {
        (
            quote! {},
            quote! { impl ::mires_react::__private::IntoJsNum },
            quote! {},
            quote! {
                let __mires_num: f64 = ::mires_react::__private::IntoJsNum::into_js_num(__mires_value);
                let __mires_val = ::mires_react::__private::mires::JsValue::erase(__mires_num);
            },
            "generated external component required numeric prop setter",
            quote! { <__MiresS: ::mires_react::__private::IntoJsNum> },
            quote! { __MiresS },
            quote! { self.#field_ident(__mires_value) },
            "generated external component required literal prop setter",
        )
    } else if is_num_or_str_type(ty) {
        (
            quote! {},
            quote! { impl ::core::convert::Into<::mires_react::__private::NumOrStr> },
            quote! {},
            quote! {
                let __mires_ns: ::mires_react::__private::NumOrStr =
                    ::core::convert::Into::into(__mires_value);
                let __mires_val = __mires_ns.as_value();
            },
            "generated external component required NumOrStr prop setter",
            quote! {},
            quote! { &str },
            quote! { self.#field_ident(__mires_value) },
            "generated external component required NumOrStr literal prop setter",
        )
    } else if is_js_value_type(ty) {
        (
            quote! { <__MiresM, __MiresV: ::mires_react::__private::IntoExternJsProp<__MiresM>> },
            quote! { __MiresV },
            quote! {},
            quote! {
                let __mires_val =
                    ::mires_react::__private::IntoExternJsProp::into_extern_js_prop(
                        __mires_value,
                    );
            },
            "generated external component required JsValue prop setter",
            quote! {},
            quote! { &str },
            quote! { self.#field_ident(__mires_value) },
            "generated external component required JsValue string-literal prop setter",
        )
    } else {
        let (lts, named_ty) = inject_elided_lifetimes(ty);
        let lt_params = if lts.is_empty() {
            quote! {}
        } else {
            quote! { <#(#lts),*> }
        };
        let lit_gen = if lts.is_empty() {
            quote! { <__MiresS: ::core::convert::Into<#named_ty>> }
        } else {
            quote! { <#(#lts,)* __MiresS: ::core::convert::Into<#named_ty>> }
        };
        (
            lt_params,
            quote! { #named_ty },
            quote! {},
            quote! {
                let __mires_val = {
                    let __mires_ep = __mires_value;
                    ::mires_react::__private::extern_prop_probe(&__mires_ep).into_extern_prop(__mires_ep)
                };
            },
            "generated external component required prop setter",
            lit_gen,
            quote! { __MiresS },
            quote! { self.#field_ident(::core::convert::Into::into(__mires_value)) },
            "generated external component required string-literal prop setter",
        )
    };

    let main_method = emit_setter_method(SetterMethodSpec {
        method_ident: field_ident,
        fn_generics,
        receiver: quote! { self },
        param_ty,
        ret_ty: ret_ty.clone(),
        where_clause: where_clause.clone(),
        reason,
        body: quote! {
            #convert_val
            #store_and_ret
        },
    });

    #[cfg(feature = "ssr")]
    let ssr_lit_children_method = if strip_raw_ident(field_ident) == "children" {
        if is_react_node_type(ty) {
            quote! {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated external component required SSR string-literal children setter"
                )]
                pub fn __mires_lit_children_ssr(
                    self,
                    _raw: &'static str,
                    __mires_escaped_html: &'static str,
                ) -> #ret_ty
                #where_clause
                {
                    self.#field_ident(::mires_react::__private::ssr_html_node(
                        ::mires_react::__private::ssr_html_from_str(__mires_escaped_html),
                    ))
                }
            }
        } else {
            quote! {
                #[doc(hidden)]
                #[inline(always)]
                #[allow(
                    dead_code,
                    non_snake_case,
                    reason = "generated external component required SSR string-literal children setter"
                )]
                pub fn __mires_lit_children_ssr #lit_generics(
                    self,
                    __mires_raw: #lit_param_ty,
                    _escaped_html: &'static str,
                ) -> #ret_ty
                #where_clause
                {
                    self.#lit_setter(__mires_raw)
                }
            }
        }
    } else {
        quote! {}
    };
    #[cfg(not(feature = "ssr"))]
    let ssr_lit_children_method = quote! {};

    let lit_method = emit_setter_method(SetterMethodSpec {
        method_ident: lit_setter,
        fn_generics: lit_generics,
        receiver: quote! { self },
        param_ty: lit_param_ty,
        ret_ty,
        where_clause,
        reason: lit_reason,
        body: lit_body,
    });

    quote! {
        #main_method
        #lit_method
        #ssr_lit_children_method
    }
}

pub(super) enum OptionalStoreTarget<'a> {
    Slot { field: &'a Ident, js_key: &'a str },
    MixinAttr { js_key: &'a str },
}

impl OptionalStoreTarget<'_> {
    fn receiver(&self) -> TokenStream {
        match self {
            Self::Slot { .. } => quote! { mut self },
            Self::MixinAttr { .. } => quote! { self },
        }
    }

    fn emit_store(&self, val_expr: TokenStream) -> TokenStream {
        match self {
            Self::Slot { field, js_key } => quote! {
                let __mires_val = #val_expr;
                if let ::core::option::Option::Some(ref __mires_sp) = self.__mires_spread_obj {
                    ::mires_react::__private::prop_set(__mires_sp, #js_key, __mires_val);
                } else {
                    self.#field = ::core::option::Option::Some(__mires_val);
                }
            },
            Self::MixinAttr { js_key } => quote! {
                self.__mires_attr(#js_key, #val_expr)
            },
        }
    }

    fn emit_unconditional(&self, val_expr: TokenStream) -> TokenStream {
        let store = self.emit_store(val_expr);
        match self {
            Self::Slot { .. } => quote! {
                #store
                self
            },
            Self::MixinAttr { .. } => store,
        }
    }

    fn emit_if_some(
        &self,
        pat: TokenStream,
        opt_expr: TokenStream,
        val_expr: TokenStream,
    ) -> TokenStream {
        let store = self.emit_store(val_expr);
        match self {
            Self::Slot { .. } => quote! {
                if let ::core::option::Option::Some(#pat) = #opt_expr {
                    #store
                }
                self
            },
            Self::MixinAttr { .. } => quote! {
                if let ::core::option::Option::Some(#pat) = #opt_expr {
                    #store
                } else {
                    self
                }
            },
        }
    }

    fn emit_if_defined(&self, var: TokenStream, init_expr: TokenStream) -> TokenStream {
        let store = self.emit_store(var.clone());
        match self {
            Self::Slot { .. } => quote! {
                let #var = #init_expr;
                if !#var.is_undefined() {
                    #store
                }
                self
            },
            Self::MixinAttr { .. } => quote! {
                let #var = #init_expr;
                if !#var.is_undefined() {
                    #store
                } else {
                    self
                }
            },
        }
    }
}

pub(super) enum OptionalSetterKind<'a> {
    ReactNode,
    Style,
    Callback {
        cb_ty: TokenStream,
        where_clause: TokenStream,
        emit_lit: bool,
    },
    OwnedString,
    JsNum,
    NumOrStr,
    JsValue,
    Bool,
    Ref,
    Generic(&'a Type),
}

fn classify_optional_prop(inner_ty: &Type, has_generics: bool) -> OptionalSetterKind<'_> {
    if is_react_node_type(inner_ty) {
        OptionalSetterKind::ReactNode
    } else if is_style_type(inner_ty) {
        OptionalSetterKind::Style
    } else if is_callback_type(inner_ty) {
        let where_clause = if has_generics {
            callback_static_where_clause(inner_ty)
        } else {
            quote! {}
        };
        OptionalSetterKind::Callback {
            cb_ty: quote! { #inner_ty },
            where_clause,
            emit_lit: true,
        }
    } else if is_owned_string_type(inner_ty) {
        OptionalSetterKind::OwnedString
    } else if is_f64_type(inner_ty) {
        OptionalSetterKind::JsNum
    } else if is_num_or_str_type(inner_ty) {
        OptionalSetterKind::NumOrStr
    } else if is_js_value_type(inner_ty) {
        OptionalSetterKind::JsValue
    } else {
        OptionalSetterKind::Generic(inner_ty)
    }
}

pub(super) fn emit_optional_setter(
    field_ident: &Ident,
    lit_setter: &Ident,
    target: &OptionalStoreTarget<'_>,
    kind: &OptionalSetterKind<'_>,
) -> TokenStream {
    let receiver = target.receiver();
    let (fn_generics, param_ty, where_clause, body, reason, lit_spec) = match kind {
        OptionalSetterKind::ReactNode => (
            quote! {},
            quote! { impl ::mires_react::__private::IntoReactNode },
            quote! {},
            target.emit_unconditional(quote! { __mires_value.into_react_node().as_value() }),
            "generated external component optional ReactNode prop setter",
            Some((
                quote! {},
                quote! { &str },
                quote! { self.#field_ident(__mires_value) },
                "generated external component optional string-literal prop setter",
            )),
        ),
        OptionalSetterKind::Style => (
            quote! {},
            quote! { impl ::mires_react::__private::IntoStyle },
            quote! {},
            target.emit_if_defined(quote! { __mires_style }, quote! { __mires_value.into_style() }),
            "generated external component optional Style prop setter",
            Some((
                quote! { <__MiresS: ::mires_react::__private::IntoStyle> },
                quote! { __MiresS },
                quote! { self.#field_ident(__mires_value) },
                "generated external component optional Style literal prop setter",
            )),
        ),
        OptionalSetterKind::Callback {
            cb_ty,
            where_clause,
            emit_lit,
        } => {
            let lit = emit_lit.then(|| {
                (
                    quote! { <__MiresS: ::core::convert::Into<#cb_ty>> },
                    quote! { __MiresS },
                    quote! {
                        let __mires_cb: #cb_ty = ::core::convert::Into::into(__mires_value);
                        self.#field_ident(::core::option::Option::Some(__mires_cb))
                    },
                    "generated external component optional literal prop setter",
                )
            });
            (
                quote! {
                    <__MiresM, __MiresV: ::mires_react::__private::IntoOptionalCallback<#cb_ty, __MiresM>>
                },
                quote! { __MiresV },
                where_clause.clone(),
                target.emit_if_some(
                    quote! { __mires_cb },
                    quote! {
                        ::mires_react::__private::IntoOptionalCallback::into_optional_callback(
                            __mires_value,
                        )
                    },
                    quote! { ::mires_react::__private::callback_to_js(__mires_cb) },
                ),
                "generated external component optional Callback prop setter",
                lit,
            )
        }
        OptionalSetterKind::OwnedString => (
            quote! { <__MiresM, __MiresV: ::mires_react::__private::IntoOptionalString<__MiresM>> },
            quote! { __MiresV },
            quote! {},
            target.emit_if_some(
                quote! { __mires_s },
                quote! {
                    ::mires_react::__private::IntoOptionalString::into_optional_string(__mires_value)
                },
                quote! { __mires_s },
            ),
            "generated external component optional String prop setter",
            Some((
                quote! {},
                quote! { &str },
                quote! { self.#field_ident(__mires_value) },
                "generated external component optional String literal prop setter",
            )),
        ),
        OptionalSetterKind::JsNum => (
            quote! { <__MiresM, __MiresV: ::mires_react::__private::IntoOptionalJsNum<__MiresM>> },
            quote! { __MiresV },
            quote! {},
            target.emit_if_some(
                quote! { __mires_num },
                quote! {
                    ::mires_react::__private::IntoOptionalJsNum::into_optional_js_num(__mires_value)
                },
                quote! { ::mires_react::__private::mires::JsValue::erase(__mires_num) },
            ),
            "generated external component optional numeric prop setter",
            Some((
                quote! { <__MiresS: ::mires_react::__private::IntoJsNum> },
                quote! { __MiresS },
                quote! { self.#field_ident(__mires_value) },
                "generated external component optional numeric literal prop setter",
            )),
        ),
        OptionalSetterKind::NumOrStr => (
            quote! { <__MiresM, __MiresV: ::mires_react::__private::IntoOptionalNumOrStr<__MiresM>> },
            quote! { __MiresV },
            quote! {},
            target.emit_if_some(
                quote! { __mires_ns },
                quote! {
                    ::mires_react::__private::IntoOptionalNumOrStr::into_optional_num_or_str(
                        __mires_value,
                    )
                },
                quote! { __mires_ns },
            ),
            "generated external component optional NumOrStr prop setter",
            Some((
                quote! {},
                quote! { &str },
                quote! { self.#field_ident(__mires_value) },
                "generated external component optional NumOrStr literal prop setter",
            )),
        ),
        OptionalSetterKind::JsValue => (
            quote! {
                <__MiresM, __MiresV: ::mires_react::__private::IntoOptionalExternJsProp<__MiresM>>
            },
            quote! { __MiresV },
            quote! {},
            target.emit_if_some(
                quote! { __mires_val },
                quote! {
                    ::mires_react::__private::IntoOptionalExternJsProp::into_optional_extern_js_prop(
                        __mires_value,
                    )
                },
                quote! { __mires_val },
            ),
            "generated external component optional JsValue prop setter",
            Some((
                quote! {},
                quote! { &str },
                quote! { self.#field_ident(__mires_value) },
                "generated external component optional JsValue string-literal prop setter",
            )),
        ),
        OptionalSetterKind::Bool => (
            quote! { <__MiresV: ::mires_react::__private::IntoExternOptionalProp<bool>> },
            quote! { __MiresV },
            quote! {},
            target.emit_if_some(
                quote! { __mires_b },
                quote! {
                    ::mires_react::__private::IntoExternOptionalProp::into_extern_optional_prop(
                        __mires_value,
                    )
                },
                quote! { ::mires_react::__private::mires::JsValue::erase(__mires_b) },
            ),
            "generated external component HTML/SVG mixin bool prop setter",
            None,
        ),
        OptionalSetterKind::Ref => (
            quote! {},
            quote! { impl ::mires_react::__private::IntoPropValue },
            quote! {},
            target.emit_if_defined(quote! { __mires_val }, quote! { __mires_value.into_prop_value() }),
            "generated external component HTML/SVG mixin ref prop setter",
            None,
        ),
        OptionalSetterKind::Generic(inner_ty) => {
            let (lts, named_inner) = inject_elided_lifetimes(inner_ty);
            let val_generics = if lts.is_empty() {
                quote! { <__MiresV: ::mires_react::__private::IntoExternOptionalProp<#named_inner>> }
            } else {
                quote! { <#(#lts,)* __MiresV: ::mires_react::__private::IntoExternOptionalProp<#named_inner>> }
            };
            let lit_generics = if lts.is_empty() {
                quote! { <__MiresS: ::core::convert::Into<#named_inner>> }
            } else {
                quote! { <#(#lts,)* __MiresS: ::core::convert::Into<#named_inner>> }
            };
            (
                val_generics,
                quote! { __MiresV },
                quote! {},
                target.emit_if_some(
                    quote! { __mires_v },
                    quote! {
                        ::mires_react::__private::IntoExternOptionalProp::into_extern_optional_prop(
                            __mires_value,
                        )
                    },
                    quote! {{
                        let __mires_ep = __mires_v;
                        ::mires_react::__private::extern_prop_probe(&__mires_ep)
                            .into_extern_prop(__mires_ep)
                    }},
                ),
                "generated external component optional prop setter",
                Some((
                    lit_generics,
                    quote! { __MiresS },
                    quote! {
                        let __mires_v: #named_inner = ::core::convert::Into::into(__mires_value);
                        self.#field_ident(::core::option::Option::Some(__mires_v))
                    },
                    "generated external component optional string-literal prop setter",
                )),
            )
        }
    };

    let main_method = emit_setter_method(SetterMethodSpec {
        method_ident: field_ident,
        fn_generics,
        receiver,
        param_ty,
        ret_ty: quote! { Self },
        where_clause: where_clause.clone(),
        reason,
        body,
    });
    #[cfg(feature = "ssr")]
    let ssr_lit_children_method = emit_optional_ssr_lit_children(
        field_ident,
        lit_setter,
        kind,
        lit_spec.as_ref(),
        &where_clause,
    );
    #[cfg(not(feature = "ssr"))]
    let ssr_lit_children_method = quote! {};

    let lit_method = lit_spec.map(|(lit_gen, lit_param, lit_body, lit_reason)| {
        emit_setter_method(SetterMethodSpec {
            method_ident: lit_setter,
            fn_generics: lit_gen,
            receiver: quote! { self },
            param_ty: lit_param,
            ret_ty: quote! { Self },
            where_clause,
            reason: lit_reason,
            body: lit_body,
        })
    });

    quote! {
        #main_method
        #lit_method
        #ssr_lit_children_method
    }
}

#[cfg(feature = "ssr")]
fn emit_optional_ssr_lit_children(
    field_ident: &Ident,
    lit_setter: &Ident,
    kind: &OptionalSetterKind<'_>,
    lit_spec: Option<&(TokenStream, TokenStream, TokenStream, &'static str)>,
    where_clause: &TokenStream,
) -> TokenStream {
    if strip_raw_ident(field_ident) != "children" {
        return quote! {};
    }
    if matches!(kind, OptionalSetterKind::ReactNode) {
        quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated external component optional SSR string-literal children setter"
            )]
            pub fn __mires_lit_children_ssr(
                self,
                _raw: &'static str,
                __mires_escaped_html: &'static str,
            ) -> Self
            #where_clause
            {
                self.#field_ident(::mires_react::__private::ssr_html_node(
                    ::mires_react::__private::ssr_html_from_str(__mires_escaped_html),
                ))
            }
        }
    } else if let Some((lit_gen, lit_param, _, _)) = lit_spec {
        quote! {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(
                dead_code,
                non_snake_case,
                reason = "generated external component optional SSR string-literal children setter"
            )]
            pub fn __mires_lit_children_ssr #lit_gen(
                self,
                __mires_raw: #lit_param,
                _escaped_html: &'static str,
            ) -> Self
            #where_clause
            {
                self.#lit_setter(__mires_raw)
            }
        }
    } else {
        quote! {}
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

pub(super) fn is_element_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "Element")
}

fn is_style_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "Style")
}

fn is_callback_type(ty: &Type) -> bool {
    type_last_ident_matches(ty, "Callback")
}

fn callback_static_where_clause(ty: &Type) -> TokenStream {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return quote! {};
    };
    let Some(last) = tp.path.segments.last() else {
        return quote! {};
    };
    let PathArguments::AngleBracketed(ab) = &last.arguments else {
        return quote! {};
    };
    if let Some(GenericArgument::Type(arg_ty)) = ab.args.first() {
        quote! { where #arg_ty: 'static }
    } else {
        quote! {}
    }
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

fn is_js_value_type(ty: &Type) -> bool {
    let Type::Path(tp) = unwrap_type_group(ty) else {
        return false;
    };
    if tp.qself.is_some() {
        return false;
    }
    let segs: Vec<&syn::PathSegment> = tp.path.segments.iter().collect();
    match segs.as_slice() {
        [s] => s.ident == "JsValue" && s.arguments.is_empty(),
        [a, b] => a.ident == "mires" && b.ident == "JsValue" && b.arguments.is_empty(),
        [a, b, c] => {
            a.ident == "mires"
                && b.ident == "prelude"
                && c.ident == "JsValue"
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
