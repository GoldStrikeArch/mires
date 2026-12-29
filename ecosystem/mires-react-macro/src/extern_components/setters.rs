//! Required and optional prop setter codegen and type classifiers for `extern_components!`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::spanned::Spanned;
use syn::{GenericArgument, Ident, Lifetime, PathArguments, Type};

use crate::props_common::{
    is_non_string_primitive, is_owned_string_type, is_react_node_type, strip_raw_ident,
    supports_component_callback_trait, unwrap_type_group, ParamSlot, ParsedGenerics, PropShape,
};

fn extern_callback_payload_type(ty: &Type) -> Option<Type> {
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
        PathArguments::None if is_qualified_mires_react => Some(syn::parse_quote!(())),
        PathArguments::AngleBracketed(args) if args.args.len() == 1 => match args.args.first() {
            Some(GenericArgument::Type(inner)) => Some(inner.clone()),
            _ => None,
        },
        _ => None,
    }
}

use super::emit::ExternBuilderLayout;

pub(super) struct ExternBuilderSetterBlocks {
    pub(super) required_main_impls: Vec<TokenStream>,
    pub(super) required_lit_impls: Vec<TokenStream>,
    pub(super) required_closure_impls: Vec<TokenStream>,
    pub(super) required_closure0_impls: Vec<TokenStream>,
    pub(super) optional_main_methods: Vec<TokenStream>,
    pub(super) optional_lit_methods: Vec<TokenStream>,
    pub(super) optional_closure_methods: Vec<TokenStream>,
    pub(super) optional_closure0_methods: Vec<TokenStream>,
}

pub(super) struct OptionalSetterQuad {
    pub(super) main: TokenStream,
    pub(super) lit: TokenStream,
    pub(super) closure: TokenStream,
    pub(super) closure0: TokenStream,
}

pub(super) fn emit_extern_builder_setters(
    layout: &ExternBuilderLayout<'_>,
) -> ExternBuilderSetterBlocks {
    let item = layout.item;
    let builder_ident = layout.builder;
    let lit_builder_ident = layout.lit_builder;
    let closure_builder_ident = layout.closure_builder;
    let closure0_builder_ident = layout.closure0_builder;
    let missing_ident = layout.missing;
    let set_ident = layout.set;
    let cfg_attrs = &item.cfg_attrs;
    let where_clause = layout.generics().where_clause_tokens();
    let builder_self_args = layout.builder_self_args();
    let builder_ty = quote! { #builder_ident #builder_self_args };
    let has_explicit_class = item
        .params
        .iter()
        .any(|p| strip_raw_ident(&p.ident) == "class");
    let mut required_main_impls = Vec::new();
    let mut required_lit_impls = Vec::new();
    let mut required_closure_impls = Vec::new();
    let mut required_closure0_impls = Vec::new();
    let mut optional_main_methods = Vec::new();
    let mut optional_lit_methods = Vec::new();
    let mut optional_closure_methods = Vec::new();
    let mut optional_closure0_methods = Vec::new();

    for (param, slot) in item.params.iter().zip(layout.slots) {
        let field_ident = &param.ident;
        let raw_prop = strip_raw_ident(field_ident);
        let js_key = param.js_key(layout.rename_mode);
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

                let setter = emit_required_prop_methods(
                    field_ident,
                    &js_key,
                    ty,
                    *target_slot,
                    layout,
                    &next_ty_args,
                );
                let class_alias = if emit_class_alias {
                    let class_ident = Ident::new("class", field_ident.span());
                    Some(emit_required_prop_methods(
                        &class_ident,
                        &js_key,
                        ty,
                        *target_slot,
                        layout,
                        &next_ty_args,
                    ))
                } else {
                    None
                };
                let main_setter = &setter.main;
                let lit_setter = &setter.lit;
                let closure_setter = &setter.closure;
                let closure0_setter = &setter.closure0;
                let class_main = class_alias.as_ref().map(|c| &c.main);
                let class_lit = class_alias.as_ref().map(|c| &c.lit);
                let class_closure = class_alias.as_ref().map(|c| &c.closure);
                let class_closure0 = class_alias.as_ref().map(|c| &c.closure0);

                required_main_impls.push(quote! {
                    #(#cfg_attrs)*
                    impl #impl_generics #builder_ident #self_ty_args #where_clause {
                        #main_setter
                        #class_main
                    }
                });
                required_lit_impls.push(quote! {
                    #(#cfg_attrs)*
                    impl #impl_generics #lit_builder_ident<#builder_ident #self_ty_args> #where_clause {
                        #lit_setter
                        #class_lit
                    }
                });
                required_closure_impls.push(quote! {
                    #(#cfg_attrs)*
                    impl #impl_generics #closure_builder_ident<#builder_ident #self_ty_args> #where_clause {
                        #closure_setter
                        #class_closure
                    }
                });
                required_closure0_impls.push(quote! {
                    #(#cfg_attrs)*
                    impl #impl_generics #closure0_builder_ident<#builder_ident #self_ty_args> #where_clause {
                        #closure0_setter
                        #class_closure0
                    }
                });
            }
            (ParamSlot::Optional { .. }, PropShape::Optional { inner, .. }) => {
                let opt_field = slot.extern_storage_field();
                let target = OptionalStoreTarget::Slot {
                    field: &opt_field,
                    js_key: &js_key,
                };
                let kind = classify_optional_prop(inner, layout.generics());
                let quad = emit_optional_setter(field_ident, &target, &kind, &builder_ty);
                optional_main_methods.push(quad.main);
                optional_lit_methods.push(quad.lit);
                optional_closure_methods.push(quad.closure);
                optional_closure0_methods.push(quad.closure0);
                if emit_class_alias {
                    let class_ident = Ident::new("class", field_ident.span());
                    let alias = emit_optional_setter(&class_ident, &target, &kind, &builder_ty);
                    optional_main_methods.push(alias.main);
                    optional_lit_methods.push(alias.lit);
                    optional_closure_methods.push(alias.closure);
                    optional_closure0_methods.push(alias.closure0);
                }
            }
            _ => unreachable!("extern_components! params only use Required or Optional shapes"),
        }
    }

    ExternBuilderSetterBlocks {
        required_main_impls,
        required_lit_impls,
        required_closure_impls,
        required_closure0_impls,
        optional_main_methods,
        optional_lit_methods,
        optional_closure_methods,
        optional_closure0_methods,
    }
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

struct RequiredPropParts {
    fn_generics: TokenStream,
    param_ty: TokenStream,
    where_clause: TokenStream,
    convert_val: TokenStream,
    reason: &'static str,
    lit_generics: TokenStream,
    lit_param_ty: TokenStream,
    lit_body: TokenStream,
    lit_reason: &'static str,
    children_lit_override: Option<ChildrenLitOverride>,
    closure_override: Option<ClosureOverride>,
    closure0_override: Option<ClosureOverride>,
}

fn build_required_prop_parts(
    field_ident: &Ident,
    ty: &Type,
    generics: &ParsedGenerics,
) -> RequiredPropParts {
    if is_react_node_type(ty) {
        RequiredPropParts {
            fn_generics: quote! {},
            param_ty: quote! { impl ::mires_react::__private::IntoReactNode },
            where_clause: quote! {},
            convert_val: quote! { let __mires_val = __mires_value.into_react_node().as_value(); },
            reason: "generated external component required ReactNode prop setter",
            lit_generics: quote! {},
            lit_param_ty: quote! { &str },
            lit_body: quote! { self.0.#field_ident(__mires_value) },
            lit_reason: "generated external component required string-literal prop setter",
            children_lit_override: Some((
                quote! {},
                quote! { ::mires_react::__private::ReactNode },
                quote! { self.#field_ident(__mires_value) },
            )),
            closure_override: None,
            closure0_override: None,
        }
    } else if is_style_type(ty) {
        RequiredPropParts {
            fn_generics: quote! {},
            param_ty: quote! { impl ::mires_react::__private::IntoStyle },
            where_clause: quote! {},
            convert_val: quote! { let __mires_val = __mires_value.into_style(); },
            reason: "generated external component required Style prop setter",
            lit_generics: quote! {},
            lit_param_ty: quote! { impl ::mires_react::__private::IntoStyle },
            lit_body: quote! { self.0.#field_ident(__mires_value) },
            lit_reason: "generated external component required Style literal prop setter",
            children_lit_override: None,
            closure_override: None,
            closure0_override: None,
        }
    } else if let Some(payload_ty) = extern_callback_payload_type(ty) {
        let cb_where = generics.callback_static_where_clause(&payload_ty);
        RequiredPropParts {
            fn_generics: quote! {
                <__MiresM, __MiresV: ::mires_react::__private::IntoCallback<#ty, __MiresM>>
            },
            param_ty: quote! { __MiresV },
            where_clause: cb_where.clone(),
            convert_val: quote! {
                let __mires_cb: #ty =
                    ::mires_react::__private::IntoCallback::into_callback(__mires_value);
                let __mires_val = ::mires_react::__private::callback_to_js(__mires_cb);
            },
            reason: "generated external component required Callback prop setter",
            lit_generics: quote! {
                <__MiresM, __MiresV: ::mires_react::__private::IntoCallback<#ty, __MiresM>>
            },
            lit_param_ty: quote! { __MiresV },
            lit_body: quote! { self.0.#field_ident(__mires_value) },
            lit_reason: "generated external component required Callback literal prop setter",
            children_lit_override: None,
            closure_override: Some((
                quote! { <__MiresF: ::core::ops::Fn(#payload_ty) + 'static> },
                quote! { __MiresF },
                cb_where,
                quote! {
                    self.0.#field_ident(::mires_react::__private::Callback::new(__mires_value))
                },
            )),
            closure0_override: None,
        }
    } else if is_f64_type(ty) {
        RequiredPropParts {
            fn_generics: quote! {},
            param_ty: quote! { impl ::mires_react::__private::IntoJsNum },
            where_clause: quote! {},
            convert_val: quote! {
                let __mires_num: f64 = ::mires_react::__private::IntoJsNum::into_js_num(__mires_value);
                let __mires_val = ::mires_react::__private::mires::JsValue::erase(__mires_num);
            },
            reason: "generated external component required numeric prop setter",
            lit_generics: quote! {},
            lit_param_ty: quote! { f64 },
            lit_body: quote! { self.0.#field_ident(__mires_value) },
            lit_reason: "generated external component required numeric literal prop setter",
            children_lit_override: None,
            closure_override: None,
            closure0_override: None,
        }
    } else if is_num_or_str_type(ty) {
        RequiredPropParts {
            fn_generics: quote! {},
            param_ty: quote! { impl ::core::convert::Into<::mires_react::__private::NumOrStr> },
            where_clause: quote! {},
            convert_val: quote! {
                let __mires_ns: ::mires_react::__private::NumOrStr =
                    ::core::convert::Into::into(__mires_value);
                let __mires_val = __mires_ns.as_value();
            },
            reason: "generated external component required NumOrStr prop setter",
            lit_generics: quote! {},
            lit_param_ty: quote! { &str },
            lit_body: quote! { self.0.#field_ident(__mires_value) },
            lit_reason: "generated external component required NumOrStr literal prop setter",
            children_lit_override: None,
            closure_override: None,
            closure0_override: None,
        }
    } else if is_js_value_type(ty) {
        RequiredPropParts {
            fn_generics: quote! {
                <__MiresM, __MiresV: ::mires_react::__private::IntoExternJsProp<__MiresM>>
            },
            param_ty: quote! { __MiresV },
            where_clause: quote! {},
            convert_val: quote! {
                let __mires_val =
                    ::mires_react::__private::IntoExternJsProp::into_extern_js_prop(
                        __mires_value,
                    );
            },
            reason: "generated external component required JsValue prop setter",
            lit_generics: quote! {},
            lit_param_ty: quote! { &str },
            lit_body: quote! { self.0.#field_ident(__mires_value) },
            lit_reason: "generated external component required JsValue string-literal prop setter",
            children_lit_override: None,
            closure_override: None,
            closure0_override: None,
        }
    } else {
        let (lts, named_ty) = inject_elided_lifetimes(ty);
        let lt_params = if lts.is_empty() {
            quote! {}
        } else {
            quote! { <#(#lts),*> }
        };
        let into_lit_gen = if lts.is_empty() {
            quote! { <__MiresS: ::core::convert::Into<#named_ty>> }
        } else {
            quote! { <#(#lts,)* __MiresS: ::core::convert::Into<#named_ty>> }
        };
        let (lit_generics, lit_param_ty, lit_body) = if is_non_string_primitive(ty) {
            (
                quote! {},
                quote! { #ty },
                quote! { self.0.#field_ident(__mires_value) },
            )
        } else {
            (
                into_lit_gen.clone(),
                quote! { __MiresS },
                quote! { self.0.#field_ident(::core::convert::Into::into(__mires_value)) },
            )
        };
        let use_cb_trait = lts.is_empty() && supports_component_callback_trait(ty, generics);
        let closure_override = use_cb_trait.then(|| {
            (
                quote! { <__MiresF> },
                quote! { __MiresF },
                quote! {
                    where
                        #named_ty: ::mires_react::__private::ComponentClosureTarget<__MiresF>,
                        __MiresF: ::core::ops::Fn(
                            <#named_ty as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::Arg,
                        ) -> <#named_ty as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::Ret
                            + 'static,
                },
                quote! {
                    self.0.#field_ident(
                        <#named_ty as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::from_component_closure(
                            __mires_value,
                        ),
                    )
                },
            )
        });
        let closure0_override = use_cb_trait.then(|| {
            (
                quote! { <__MiresF> },
                quote! { __MiresF },
                quote! {
                    where
                        #named_ty: ::mires_react::__private::ComponentClosure0Target<__MiresF>,
                        __MiresF: ::core::ops::Fn() -> <#named_ty as ::mires_react::__private::ComponentClosure0Target<__MiresF>>::Ret
                            + 'static,
                },
                quote! {
                    self.0.#field_ident(
                        <#named_ty as ::mires_react::__private::ComponentClosure0Target<__MiresF>>::from_component_closure0(
                            __mires_value,
                        ),
                    )
                },
            )
        });
        RequiredPropParts {
            fn_generics: lt_params,
            param_ty: quote! { #named_ty },
            where_clause: quote! {},
            convert_val: quote! {
                let __mires_val = {
                    let __mires_ep = __mires_value;
                    ::mires_react::__private::extern_prop_probe(&__mires_ep)
                        .into_extern_prop(__mires_ep)
                };
            },
            reason: "generated external component required prop setter",
            lit_generics,
            lit_param_ty,
            lit_body,
            lit_reason: "generated external component required string-literal prop setter",
            children_lit_override: Some((
                into_lit_gen,
                quote! { __MiresS },
                quote! { self.#field_ident(::core::convert::Into::into(__mires_value)) },
            )),
            closure_override,
            closure0_override,
        }
    }
}

fn emit_required_prop_methods(
    field_ident: &Ident,
    js_key: &str,
    ty: &Type,
    target_slot: usize,
    layout: &ExternBuilderLayout<'_>,
    next_ty_args: &TokenStream,
) -> OptionalSetterQuad {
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

    let is_children = strip_raw_ident(field_ident) == "children";
    let RequiredPropParts {
        fn_generics,
        param_ty,
        where_clause,
        convert_val,
        reason,
        lit_generics,
        lit_param_ty,
        lit_body,
        lit_reason,
        children_lit_override,
        closure_override,
        closure0_override,
    } = build_required_prop_parts(field_ident, ty, layout.generics());

    let main_method = emit_setter_method(SetterMethodSpec {
        method_ident: field_ident,
        fn_generics: fn_generics.clone(),
        receiver: quote! { self },
        param_ty: param_ty.clone(),
        ret_ty: ret_ty.clone(),
        where_clause: where_clause.clone(),
        reason,
        body: quote! {
            #convert_val
            #store_and_ret
        },
    });

    let children_lit_helpers = if is_children {
        let probe = emit_lit_children_probe(
            is_react_node_type(ty),
            "generated external component required string-literal children probe",
        );
        let lit_children_ident = format_ident!("__mires_lit_children", span = field_ident.span());
        let (ch_gen, ch_param, ch_body) = children_lit_override.unwrap_or_else(|| {
            (
                lit_generics.clone(),
                lit_param_ty.clone(),
                quote! { self.#field_ident(__mires_value) },
            )
        });
        let ch_setter = emit_setter_method(SetterMethodSpec {
            method_ident: &lit_children_ident,
            fn_generics: ch_gen,
            receiver: quote! { self },
            param_ty: ch_param,
            ret_ty: ret_ty.clone(),
            where_clause: where_clause.clone(),
            reason: "generated external component required string-literal children setter",
            body: ch_body,
        });
        quote! {
            #probe
            #ch_setter
        }
    } else {
        quote! {}
    };

    let lit_method = emit_setter_method(SetterMethodSpec {
        method_ident: field_ident,
        fn_generics: lit_generics,
        receiver: quote! { self },
        param_ty: lit_param_ty,
        ret_ty: ret_ty.clone(),
        where_clause: where_clause.clone(),
        reason: lit_reason,
        body: lit_body,
    });

    let closure_method = match closure_override {
        Some((cl_gen, cl_param, cl_where, cl_body)) => emit_setter_method(SetterMethodSpec {
            method_ident: field_ident,
            fn_generics: cl_gen,
            receiver: quote! { self },
            param_ty: cl_param,
            ret_ty: ret_ty.clone(),
            where_clause: cl_where,
            reason: "generated external component required closure prop setter",
            body: cl_body,
        }),
        None => emit_setter_method(SetterMethodSpec {
            method_ident: field_ident,
            fn_generics: fn_generics.clone(),
            receiver: quote! { self },
            param_ty: param_ty.clone(),
            ret_ty: ret_ty.clone(),
            where_clause: where_clause.clone(),
            reason: "generated external component required closure-builder forwarding setter",
            body: quote! { self.0.#field_ident(__mires_value) },
        }),
    };

    let closure0_method = match closure0_override {
        Some((cl_gen, cl_param, cl_where, cl_body)) => emit_setter_method(SetterMethodSpec {
            method_ident: field_ident,
            fn_generics: cl_gen,
            receiver: quote! { self },
            param_ty: cl_param,
            ret_ty,
            where_clause: cl_where,
            reason: "generated external component required zero-arg closure prop setter",
            body: cl_body,
        }),
        None => emit_setter_method(SetterMethodSpec {
            method_ident: field_ident,
            fn_generics,
            receiver: quote! { self },
            param_ty,
            ret_ty,
            where_clause,
            reason:
                "generated external component required zero-arg closure-builder forwarding setter",
            body: quote! { self.0.#field_ident(__mires_value) },
        }),
    };

    OptionalSetterQuad {
        main: quote! {
            #main_method
            #children_lit_helpers
        },
        lit: lit_method,
        closure: closure_method,
        closure0: closure0_method,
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
        payload_ty: TokenStream,
        where_clause: TokenStream,
    },
    OwnedString,
    JsNum,
    NumOrStr,
    JsValue,
    Bool,
    Ref,
    Generic(&'a Type, bool),
}

fn classify_optional_prop<'a>(
    inner_ty: &'a Type,
    generics: &ParsedGenerics,
) -> OptionalSetterKind<'a> {
    if is_react_node_type(inner_ty) {
        OptionalSetterKind::ReactNode
    } else if is_style_type(inner_ty) {
        OptionalSetterKind::Style
    } else if let Some(payload_ty) = extern_callback_payload_type(inner_ty) {
        let where_clause = generics.callback_static_where_clause(&payload_ty);
        OptionalSetterKind::Callback {
            cb_ty: quote! { #inner_ty },
            payload_ty: quote! { #payload_ty },
            where_clause,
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
        OptionalSetterKind::Generic(
            inner_ty,
            supports_component_callback_trait(inner_ty, generics),
        )
    }
}

fn build_optional_setter_parts(
    field_ident: &Ident,
    target: &OptionalStoreTarget<'_>,
    kind: &OptionalSetterKind<'_>,
) -> OptionalSetterParts {
    match kind {
        OptionalSetterKind::ReactNode => (
            quote! {},
            quote! { impl ::mires_react::__private::IntoReactNode },
            quote! {},
            target.emit_unconditional(quote! { __mires_value.into_react_node().as_value() }),
            "generated external component optional ReactNode prop setter",
            (
                quote! {},
                quote! { &str },
                quote! { self.0.#field_ident(__mires_value) },
                "generated external component optional string-literal prop setter",
            ),
            Some((
                quote! {},
                quote! { ::mires_react::__private::ReactNode },
                quote! { self.#field_ident(__mires_value) },
            )),
            None,
            None,
        ),
        OptionalSetterKind::Style => (
            quote! {},
            quote! { impl ::mires_react::__private::IntoStyle },
            quote! {},
            target.emit_if_defined(quote! { __mires_style }, quote! { __mires_value.into_style() }),
            "generated external component optional Style prop setter",
            (
                quote! {},
                quote! { impl ::mires_react::__private::IntoStyle },
                quote! { self.0.#field_ident(__mires_value) },
                "generated external component optional Style literal prop setter",
            ),
            None,
            None,
            None,
        ),
        OptionalSetterKind::Callback {
            cb_ty,
            payload_ty,
            where_clause,
        } => (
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
            (
                quote! {
                    <__MiresM, __MiresV: ::mires_react::__private::IntoOptionalCallback<#cb_ty, __MiresM>>
                },
                quote! { __MiresV },
                quote! { self.0.#field_ident(__mires_value) },
                "generated external component optional Callback literal prop setter",
            ),
            None,
            Some((
                quote! { <__MiresF: ::core::ops::Fn(#payload_ty) + 'static> },
                quote! { __MiresF },
                where_clause.clone(),
                quote! {
                    self.0.#field_ident(::core::option::Option::Some(
                        ::mires_react::__private::Callback::new(__mires_value),
                    ))
                },
            )),
            None,
        ),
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
            (
                quote! {},
                quote! { &str },
                quote! { self.0.#field_ident(__mires_value) },
                "generated external component optional String literal prop setter",
            ),
            Some((
                quote! {},
                quote! { &str },
                quote! { self.#field_ident(__mires_value) },
            )),
            None,
            None,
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
            (
                quote! {},
                quote! { f64 },
                quote! { self.0.#field_ident(__mires_value) },
                "generated external component optional numeric literal prop setter",
            ),
            None,
            None,
            None,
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
            (
                quote! {},
                quote! { &str },
                quote! { self.0.#field_ident(__mires_value) },
                "generated external component optional NumOrStr literal prop setter",
            ),
            None,
            None,
            None,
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
            (
                quote! {},
                quote! { &str },
                quote! { self.0.#field_ident(__mires_value) },
                "generated external component optional JsValue string-literal prop setter",
            ),
            None,
            None,
            None,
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
            (
                quote! {},
                quote! { bool },
                quote! { self.0.#field_ident(__mires_value) },
                "generated external component HTML/SVG mixin bool literal prop setter",
            ),
            None,
            None,
            None,
        ),
        OptionalSetterKind::Ref => (
            quote! {},
            quote! { impl ::mires_react::__private::IntoPropValue },
            quote! {},
            target.emit_if_defined(quote! { __mires_val }, quote! { __mires_value.into_prop_value() }),
            "generated external component HTML/SVG mixin ref prop setter",
            (
                quote! {},
                quote! { impl ::mires_react::__private::IntoPropValue },
                quote! { self.0.#field_ident(__mires_value) },
                "generated external component HTML/SVG mixin ref literal prop setter",
            ),
            None,
            None,
            None,
        ),
        OptionalSetterKind::Generic(inner_ty, use_cb_trait) => {
            optional_generic_setter_spec(field_ident, target, inner_ty, *use_cb_trait)
        }
    }
}

pub(super) fn emit_optional_setter(
    field_ident: &Ident,
    target: &OptionalStoreTarget<'_>,
    kind: &OptionalSetterKind<'_>,
    builder_ty: &TokenStream,
) -> OptionalSetterQuad {
    let receiver = target.receiver();
    let is_children = strip_raw_ident(field_ident) == "children";
    let (
        fn_generics,
        param_ty,
        where_clause,
        body,
        reason,
        lit_spec,
        children_lit_override,
        closure_override,
        closure0_override,
    ) = build_optional_setter_parts(field_ident, target, kind);

    let main_method = emit_setter_method(SetterMethodSpec {
        method_ident: field_ident,
        fn_generics: fn_generics.clone(),
        receiver,
        param_ty: param_ty.clone(),
        ret_ty: quote! { Self },
        where_clause: where_clause.clone(),
        reason,
        body,
    });

    let children_lit_helpers = if is_children {
        let probe = emit_lit_children_probe(
            matches!(kind, OptionalSetterKind::ReactNode),
            "generated external component optional string-literal children probe",
        );
        let lit_children_ident = format_ident!("__mires_lit_children", span = field_ident.span());
        let (ch_gen, ch_param, ch_body) = children_lit_override.unwrap_or_else(|| {
            (
                lit_spec.0.clone(),
                lit_spec.1.clone(),
                quote! { self.#field_ident(__mires_value) },
            )
        });
        let ch_setter = emit_setter_method(SetterMethodSpec {
            method_ident: &lit_children_ident,
            fn_generics: ch_gen,
            receiver: quote! { self },
            param_ty: ch_param,
            ret_ty: quote! { Self },
            where_clause: where_clause.clone(),
            reason: "generated external component optional string-literal children setter",
            body: ch_body,
        });
        quote! {
            #probe
            #ch_setter
        }
    } else {
        quote! {}
    };

    let (lit_gen, lit_param, lit_body, lit_reason) = lit_spec;
    let lit_method = emit_setter_method(SetterMethodSpec {
        method_ident: field_ident,
        fn_generics: lit_gen,
        receiver: quote! { self },
        param_ty: lit_param,
        ret_ty: builder_ty.clone(),
        where_clause: where_clause.clone(),
        reason: lit_reason,
        body: lit_body,
    });

    let closure_method = match closure_override {
        Some((cl_gen, cl_param, cl_where, cl_body)) => emit_setter_method(SetterMethodSpec {
            method_ident: field_ident,
            fn_generics: cl_gen,
            receiver: quote! { self },
            param_ty: cl_param,
            ret_ty: builder_ty.clone(),
            where_clause: cl_where,
            reason: "generated external component optional closure prop setter",
            body: cl_body,
        }),
        None => emit_setter_method(SetterMethodSpec {
            method_ident: field_ident,
            fn_generics: fn_generics.clone(),
            receiver: quote! { self },
            param_ty: param_ty.clone(),
            ret_ty: builder_ty.clone(),
            where_clause: where_clause.clone(),
            reason: "generated external component optional closure-builder forwarding setter",
            body: quote! { self.0.#field_ident(__mires_value) },
        }),
    };

    let closure0_method = match closure0_override {
        Some((cl_gen, cl_param, cl_where, cl_body)) => emit_setter_method(SetterMethodSpec {
            method_ident: field_ident,
            fn_generics: cl_gen,
            receiver: quote! { self },
            param_ty: cl_param,
            ret_ty: builder_ty.clone(),
            where_clause: cl_where,
            reason: "generated external component optional zero-arg closure prop setter",
            body: cl_body,
        }),
        None => emit_setter_method(SetterMethodSpec {
            method_ident: field_ident,
            fn_generics,
            receiver: quote! { self },
            param_ty,
            ret_ty: builder_ty.clone(),
            where_clause,
            reason:
                "generated external component optional zero-arg closure-builder forwarding setter",
            body: quote! { self.0.#field_ident(__mires_value) },
        }),
    };

    OptionalSetterQuad {
        main: quote! {
            #main_method
            #children_lit_helpers
        },
        lit: lit_method,
        closure: closure_method,
        closure0: closure0_method,
    }
}

type OptionalLitSpec = (TokenStream, TokenStream, TokenStream, &'static str);
type ChildrenLitOverride = (TokenStream, TokenStream, TokenStream);
type ClosureOverride = (TokenStream, TokenStream, TokenStream, TokenStream);
type OptionalSetterParts = (
    TokenStream,
    TokenStream,
    TokenStream,
    TokenStream,
    &'static str,
    OptionalLitSpec,
    Option<ChildrenLitOverride>,
    Option<ClosureOverride>,
    Option<ClosureOverride>,
);

fn optional_generic_setter_spec(
    field_ident: &Ident,
    target: &OptionalStoreTarget<'_>,
    inner_ty: &Type,
    use_cb_trait: bool,
) -> OptionalSetterParts {
    let (lts, named_inner) = inject_elided_lifetimes(inner_ty);
    let use_cb_trait = use_cb_trait && lts.is_empty();
    let val_generics = if lts.is_empty() {
        quote! { <__MiresV: ::mires_react::__private::IntoExternOptionalProp<#named_inner>> }
    } else {
        quote! { <#(#lts,)* __MiresV: ::mires_react::__private::IntoExternOptionalProp<#named_inner>> }
    };
    let into_lit_generics = if lts.is_empty() {
        quote! { <__MiresS: ::core::convert::Into<#named_inner>> }
    } else {
        quote! { <#(#lts,)* __MiresS: ::core::convert::Into<#named_inner>> }
    };
    let lit_spec = if is_non_string_primitive(inner_ty) {
        (
            quote! {},
            quote! { #inner_ty },
            quote! { self.0.#field_ident(::core::option::Option::Some(__mires_value)) },
            "generated external component optional primitive literal prop setter",
        )
    } else {
        (
            into_lit_generics.clone(),
            quote! { __MiresS },
            quote! {
                let __mires_v: #named_inner = ::core::convert::Into::into(__mires_value);
                self.0.#field_ident(::core::option::Option::Some(__mires_v))
            },
            "generated external component optional string-literal prop setter",
        )
    };
    let opt_expr = quote! {
        ::mires_react::__private::IntoExternOptionalProp::into_extern_optional_prop(
            __mires_value,
        )
    };
    let closure_override = use_cb_trait.then(|| {
        (
            quote! { <__MiresF> },
            quote! { __MiresF },
            quote! {
                where
                    #named_inner: ::mires_react::__private::ComponentClosureTarget<__MiresF>,
                    __MiresF: ::core::ops::Fn(
                        <#named_inner as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::Arg,
                    ) -> <#named_inner as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::Ret
                        + 'static,
            },
            quote! {
                self.0.#field_ident(::core::option::Option::Some(
                    <#named_inner as ::mires_react::__private::ComponentClosureTarget<__MiresF>>::from_component_closure(
                        __mires_value,
                    ),
                ))
            },
        )
    });
    let closure0_override = use_cb_trait.then(|| {
        (
            quote! { <__MiresF> },
            quote! { __MiresF },
            quote! {
                where
                    #named_inner: ::mires_react::__private::ComponentClosure0Target<__MiresF>,
                    __MiresF: ::core::ops::Fn() -> <#named_inner as ::mires_react::__private::ComponentClosure0Target<__MiresF>>::Ret
                        + 'static,
            },
            quote! {
                self.0.#field_ident(::core::option::Option::Some(
                    <#named_inner as ::mires_react::__private::ComponentClosure0Target<__MiresF>>::from_component_closure0(
                        __mires_value,
                    ),
                ))
            },
        )
    });
    (
        val_generics,
        quote! { __MiresV },
        quote! {},
        target.emit_if_some(
            quote! { __mires_v },
            opt_expr,
            quote! {{
                let __mires_ep = __mires_v;
                ::mires_react::__private::extern_prop_probe(&__mires_ep)
                    .into_extern_prop(__mires_ep)
            }},
        ),
        "generated external component optional prop setter",
        lit_spec,
        Some((
            into_lit_generics,
            quote! { __MiresS },
            quote! {
                let __mires_v: #named_inner = ::core::convert::Into::into(__mires_value);
                self.#field_ident(::core::option::Option::Some(__mires_v))
            },
        )),
        closure_override,
        closure0_override,
    )
}

fn emit_lit_children_probe(is_react_node: bool, reason: &'static str) -> TokenStream {
    let (probe_ty, probe_ctor) = if is_react_node {
        (
            quote! { ::mires_react::__private::LitChildProbe<::mires_react::__private::ReactNode> },
            quote! { ::mires_react::__private::LitChildProbe::NEW },
        )
    } else {
        (
            quote! { ::mires_react::__private::LitChildStrFallback<&'static str> },
            quote! { ::mires_react::__private::LitChildStrFallback::NEW },
        )
    };
    quote! {
        #[doc(hidden)]
        #[inline(always)]
        #[allow(dead_code, non_snake_case, reason = #reason)]
        pub fn __mires_lit_children_probe(&self) -> #probe_ty {
            #probe_ctor
        }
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
