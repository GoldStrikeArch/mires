//! Component binding resolution, builder layout, and render method codegen for `extern_components!`.

use std::collections::BTreeSet;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::Ident;

use crate::props_common::{
    strip_raw_ident, ParamSlot, ParsedGenerics, RenameProps, MAX_INLINE_OBJ_ENTRIES,
};

use super::mixins::emit_mixin_prop_methods;
use super::parse::{
    ExternComponentItem, ExternComponentsBlock, ExternPropParam, JsExportName, JsSourceOverride,
};
use super::setters::emit_extern_builder_setters;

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
    let source = match &item.js_attr.source {
        Some(JsSourceOverride::Global) => ResolvedSource::Global,
        Some(JsSourceOverride::Module(mod_lit)) => ResolvedSource::Module(mod_lit.value()),
        None => match &block.module {
            Some(block_mod) => ResolvedSource::Module(block_mod.value()),
            None => ResolvedSource::Global,
        },
    };

    let js_export_name = match &item.js_attr.export_name {
        Some((def_span, JsExportName::Default)) => {
            if !matches!(source, ResolvedSource::Module(_)) {
                return Err(syn::Error::new(
                    *def_span,
                    "`#[js(default)]` requires a `module = \"..\"` specifier on the block or item",
                ));
            }
            String::from("default")
        }
        Some((_, JsExportName::Named(name_lit))) => name_lit.value(),
        None => raw_name.to_owned(),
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

pub(super) struct ExternBuilderLayout<'a> {
    pub(super) item: &'a ExternComponentItem,
    pub(super) raw_name: &'a str,
    pub(super) rename_mode: RenameProps,
    pub(super) builder: &'a Ident,
    pub(super) lit_builder: &'a Ident,
    pub(super) closure_builder: &'a Ident,
    pub(super) closure0_builder: &'a Ident,
    pub(super) missing: &'a Ident,
    pub(super) set: &'a Ident,
    pub(super) slot_trait: &'a Ident,
    pub(super) slots: &'a [ParamSlot],
    pub(super) phantom_inits: &'a [TokenStream],
}

impl ExternBuilderLayout<'_> {
    pub(super) fn generics(&self) -> &ParsedGenerics {
        &self.item.generics
    }

    fn has_required(&self) -> bool {
        self.slots.iter().any(ParamSlot::is_required)
    }

    fn req_type_params(&self) -> impl Iterator<Item = &Ident> {
        self.slots.iter().filter_map(ParamSlot::required_type_param)
    }

    fn builder_decl_generics(&self) -> TokenStream {
        self.generics().builder_decl_tokens(self.req_type_params())
    }

    pub(super) fn builder_self_args(&self) -> TokenStream {
        self.generics()
            .builder_args_tokens(self.req_type_params().map(|tp| quote! { #tp }))
    }

    pub(super) fn required_entries(
        &self,
    ) -> impl Iterator<Item = (&ExternPropParam, usize, Ident, &Ident)> {
        self.item
            .params
            .iter()
            .zip(self.slots)
            .filter_map(|(param, slot)| match slot {
                ParamSlot::Required {
                    slot_idx,
                    type_param,
                    ..
                } => Some((param, *slot_idx, slot.extern_storage_field(), type_param)),
                ParamSlot::Optional { .. } => None,
            })
    }

    pub(super) fn optional_entries(&self) -> impl Iterator<Item = (&ExternPropParam, Ident)> {
        self.item
            .params
            .iter()
            .zip(self.slots)
            .filter_map(|(param, slot)| match slot {
                ParamSlot::Optional { .. } => Some((param, slot.extern_storage_field())),
                ParamSlot::Required { .. } => None,
            })
    }

    /// True when no declared prop uses a `data-*` or `aria-*` JS key. Mixin setters already
    /// exclude all declared JS keys, so `__mires_extra_obj` keys are statically disjoint from
    /// declared prop keys and declared props can be written directly onto `__mires_extra_obj`
    /// without allocating a second props object + calling `Object.assign`.
    fn extra_keys_disjoint(&self) -> bool {
        self.item.params.iter().all(|p| {
            let k = p.js_key(self.rename_mode);
            !k.starts_with("data-") && !k.starts_with("aria-")
        })
    }
}

fn emit_extern_spread_method(layout: &ExternBuilderLayout<'_>) -> TokenStream {
    let slot_trait_ident = layout.slot_trait;
    let req_spread_flushes = layout.required_entries().map(|(p, _, fid, tp)| {
        let js_key = p.js_key(layout.rename_mode);
        quote! {
            if <#tp as #slot_trait_ident>::SET {
                ::mires_react::__private::prop_set(&__mires_obj, #js_key, self.#fid);
            }
        }
    });
    let opt_spread_flushes = layout.optional_entries().map(|(p, fid)| {
        let js_key = p.js_key(layout.rename_mode);
        quote! {
            if let ::core::option::Option::Some(__mires_ov) = self.#fid {
                ::mires_react::__private::prop_set(&__mires_obj, #js_key, __mires_ov);
            }
        }
    });
    let init_spread_obj = if layout.extra_keys_disjoint() {
        quote! {
            let __mires_obj = self
                .__mires_extra_obj
                .take()
                .unwrap_or_else(::mires_react::__private::props_new);
            #(#req_spread_flushes)*
            #(#opt_spread_flushes)*
            __mires_obj
        }
    } else {
        quote! {
            let __mires_obj = ::mires_react::__private::props_new();
            #(#req_spread_flushes)*
            #(#opt_spread_flushes)*
            if let ::core::option::Option::Some(__mires_ex) = self.__mires_extra_obj.take() {
                ::mires_react::__private::props_assign_obj(&__mires_obj, __mires_ex);
            }
            __mires_obj
        }
    };
    let spread_where = if layout.has_required() {
        let req_tps = layout.req_type_params();
        quote! { where #(#req_tps: #slot_trait_ident,)* }
    } else {
        quote! {}
    };
    quote! {
        #[doc(hidden)]
        #[inline(always)]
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
                    #init_spread_obj
                }
            };
            ::mires_react::__private::props_assign(&__mires_sp, __mires_extra);
            self.__mires_spread_obj = ::core::option::Option::Some(__mires_sp);
            self
        }

        #[doc(hidden)]
        #[inline(always)]
        #[allow(
            dead_code,
            reason = "called by rsx! for data-*/aria-* and mixin props on external components"
        )]
        pub fn __mires_attr(
            mut self,
            __mires_key: &str,
            __mires_val: ::mires_react::__private::mires::JsValue,
        ) -> Self {
            if let ::core::option::Option::Some(ref __mires_sp) = self.__mires_spread_obj {
                ::mires_react::__private::prop_set(__mires_sp, __mires_key, __mires_val);
            } else {
                let __mires_ex = self
                    .__mires_extra_obj
                    .get_or_insert_with(::mires_react::__private::props_new);
                ::mires_react::__private::prop_set(__mires_ex, __mires_key, __mires_val);
            }
            self
        }
    }
}

fn emit_extern_companion_builders(layout: &ExternBuilderLayout<'_>) -> TokenStream {
    let vis = &layout.item.vis;
    let cfg_attrs = &layout.item.cfg_attrs;
    let builder_decl_generics = layout.builder_decl_generics();
    let builder_self_args = layout.builder_self_args();
    let where_clause = layout.generics().where_clause_tokens();
    let builder_ident = layout.builder;
    let lit_builder_ident = layout.lit_builder;
    let closure_builder_ident = layout.closure_builder;
    let closure0_builder_ident = layout.closure0_builder;
    let builder_ty = quote! { #builder_ident #builder_self_args };

    quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[repr(transparent)]
        #[allow(
            non_camel_case_types,
            dead_code,
            reason = "generated external React component string-literal props builder"
        )]
        #vis struct #lit_builder_ident<__MiresB>(__MiresB);

        #(#cfg_attrs)*
        impl #builder_decl_generics ::mires_react::__private::IntoLitBuilder
            for #builder_ty
        #where_clause
        {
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
            reason = "generated external React component closure props builder"
        )]
        #vis struct #closure_builder_ident<__MiresB>(__MiresB);

        #(#cfg_attrs)*
        impl #builder_decl_generics ::mires_react::__private::IntoClosureBuilder
            for #builder_ty
        #where_clause
        {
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
            reason = "generated external React component zero-arg closure props builder"
        )]
        #vis struct #closure0_builder_ident<__MiresB>(__MiresB);

        #(#cfg_attrs)*
        impl #builder_decl_generics ::mires_react::__private::IntoClosure0Builder
            for #builder_ty
        #where_clause
        {
            type Closure0Builder = #closure0_builder_ident<Self>;

            #[inline(always)]
            fn into_closure0_builder(self) -> Self::Closure0Builder {
                #closure0_builder_ident(self)
            }
        }
    }
}

pub(super) fn emit_extern_component(
    block: &ExternComponentsBlock,
    item: &ExternComponentItem,
) -> syn::Result<TokenStream> {
    let comp_ident = &item.sig.ident;
    let raw_name = strip_raw_ident(comp_ident);
    let vis = &item.vis;
    let cfg_attrs = &item.cfg_attrs;
    let doc_attrs = &item.doc_attrs;
    let generics = &item.generics;
    let is_generic = !generics.is_empty();
    let user_decl_gen = generics.decl_tokens();
    let where_clause = generics.where_clause_tokens();
    let rename_mode = item.js_attr.rename_props.unwrap_or(block.rename_props);

    let getter_ident = format_ident!("__mires_ext_get_{raw_name}");
    let builder_ident = format_ident!("__MiresExtBuilder_{raw_name}");
    let lit_builder_ident = format_ident!("__MiresExtLitBuilder_{raw_name}");
    let closure_builder_ident = format_ident!("__MiresExtClosureBuilder_{raw_name}");
    let closure0_builder_ident = format_ident!("__MiresExtClosure0Builder_{raw_name}");
    let missing_ident = format_ident!("__MiresExtMissing_{raw_name}");
    let set_ident = format_ident!("__MiresExtSet_{raw_name}");
    let slot_trait_ident = format_ident!("__MiresExtSlot_{raw_name}");
    let bindings_block = resolve_component_binding(block, item, &raw_name, &getter_ident)?;

    let slots = ParamSlot::build_slots(item.params.iter().map(|p| (&p.ident, &p.shape)));
    let mut explicit_rust_names: BTreeSet<String> = BTreeSet::new();
    let mut explicit_js_keys: BTreeSet<String> = BTreeSet::new();
    for p in &item.params {
        explicit_rust_names.insert(strip_raw_ident(&p.ident));
        explicit_js_keys.insert(p.js_key(rename_mode));
    }
    if explicit_rust_names.contains("class_name") {
        explicit_rust_names.insert(String::from("class"));
    }

    let mut builder_phantom_fields: Vec<TokenStream> = slots
        .iter()
        .filter_map(|slot| match slot {
            ParamSlot::Required {
                slot_idx,
                type_param,
                ..
            } => {
                let fid = format_ident!("__mires_req_{slot_idx}");
                Some(quote! { #fid: ::core::marker::PhantomData<#type_param> })
            }
            ParamSlot::Optional { .. } => None,
        })
        .collect();
    let mut builder_phantom_inits: Vec<TokenStream> = slots
        .iter()
        .filter_map(|slot| match slot {
            ParamSlot::Required { slot_idx, .. } => {
                let fid = format_ident!("__mires_req_{slot_idx}");
                Some(quote! { #fid: ::core::marker::PhantomData })
            }
            ParamSlot::Optional { .. } => None,
        })
        .collect();
    if is_generic {
        let phantom_ty = generics.phantom_ty();
        builder_phantom_fields.push(quote! { __mires_type_marker: #phantom_ty });
        builder_phantom_inits.push(quote! { __mires_type_marker: ::core::marker::PhantomData });
    }

    let layout = ExternBuilderLayout {
        item,
        raw_name: &raw_name,
        rename_mode,
        builder: &builder_ident,
        lit_builder: &lit_builder_ident,
        closure_builder: &closure_builder_ident,
        closure0_builder: &closure0_builder_ident,
        missing: &missing_ident,
        set: &set_ident,
        slot_trait: &slot_trait_ident,
        slots: &slots,
        phantom_inits: &builder_phantom_inits,
    };

    let marker_structs = emit_extern_marker_structs(&layout);
    let builder_decl_generics = layout.builder_decl_generics();
    let builder_self_args = layout.builder_self_args();

    let builder_req_field_decls: Vec<TokenStream> = layout
        .required_entries()
        .map(|(_, _, fid, _)| quote! { #fid: ::mires_react::__private::mires::JsValue })
        .collect();
    let builder_opt_field_decls: Vec<TokenStream> = layout
        .optional_entries()
        .map(|(_, fid)| quote! { #fid: ::core::option::Option<::mires_react::__private::mires::JsValue> })
        .collect();
    let builder_req_inits: Vec<TokenStream> = layout
        .required_entries()
        .map(
            |(_, _, fid, _)| quote! { #fid: ::mires_react::__private::mires::JsValue::undefined() },
        )
        .collect();
    let builder_opt_inits: Vec<TokenStream> = layout
        .optional_entries()
        .map(|(_, fid)| quote! { #fid: ::core::option::Option::None })
        .collect();

    let init_builder_args =
        generics.builder_args_tokens(layout.req_type_params().map(|_| quote! { #missing_ident }));
    let init_builder_ty = quote! { #builder_ident #init_builder_args };

    let builder_ty = quote! { #builder_ident #builder_self_args };
    let setter_blocks = emit_extern_builder_setters(&layout);
    let mixin_methods = emit_mixin_prop_methods(
        &item.mixins,
        &mut explicit_rust_names,
        &mut explicit_js_keys,
        &builder_ty,
    );
    let required_main_impls = &setter_blocks.required_main_impls;
    let required_lit_impls = &setter_blocks.required_lit_impls;
    let required_closure_impls = &setter_blocks.required_closure_impls;
    let required_closure0_impls = &setter_blocks.required_closure0_impls;
    let optional_main_methods = &setter_blocks.optional_main_methods;
    let optional_lit_methods = &setter_blocks.optional_lit_methods;
    let optional_closure_methods = &setter_blocks.optional_closure_methods;
    let optional_closure0_methods = &setter_blocks.optional_closure0_methods;
    let mixin_main_methods = &mixin_methods.main;
    let mixin_lit_methods = &mixin_methods.lit;
    let mixin_closure_methods = &mixin_methods.closure;
    let mixin_closure0_methods = &mixin_methods.closure0;

    let optional_lit_impl = if !optional_lit_methods.is_empty() || !mixin_lit_methods.is_empty() {
        quote! {
            #(#cfg_attrs)*
            impl #builder_decl_generics #lit_builder_ident<#builder_ty> #where_clause {
                #(#optional_lit_methods)*
                #(#mixin_lit_methods)*
            }
        }
    } else {
        quote! {}
    };
    let optional_closure_impl =
        if !optional_closure_methods.is_empty() || !mixin_closure_methods.is_empty() {
            quote! {
                #(#cfg_attrs)*
                impl #builder_decl_generics #closure_builder_ident<#builder_ty> #where_clause {
                    #(#optional_closure_methods)*
                    #(#mixin_closure_methods)*
                }
            }
        } else {
            quote! {}
        };
    let optional_closure0_impl =
        if !optional_closure0_methods.is_empty() || !mixin_closure0_methods.is_empty() {
            quote! {
                #(#cfg_attrs)*
                impl #builder_decl_generics #closure0_builder_ident<#builder_ty> #where_clause {
                    #(#optional_closure0_methods)*
                    #(#mixin_closure0_methods)*
                }
            }
        } else {
            quote! {}
        };
    let companion_builders = emit_extern_companion_builders(&layout);
    let spread_method = emit_extern_spread_method(&layout);
    let build_impl = emit_extern_build_impl(&layout);
    let render_methods = emit_extern_render_methods(&getter_ident);
    #[cfg(feature = "ssr")]
    let ssr_render_method = quote! {
        #[doc(hidden)]
        #[inline]
        #[allow(dead_code, reason = "external npm components fall back to react-dom/server during SSR")]
        pub fn __mires_ssr_render(
            _props: (::mires_react::__private::mires::JsObject, bool),
        ) -> ::mires_react::__private::SsrHtml {
            ::mires_react::__private::ssr_bailout()
        }
    };
    #[cfg(not(feature = "ssr"))]
    let ssr_render_method = quote! {};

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
        #vis struct #builder_ident #builder_decl_generics #where_clause {
            __mires_spread_obj: ::core::option::Option<::mires_react::__private::mires::JsObject>,
            __mires_extra_obj: ::core::option::Option<::mires_react::__private::mires::JsObject>,
            #(#builder_req_field_decls,)*
            #(#builder_opt_field_decls,)*
            #(#builder_phantom_fields,)*
        }

        #companion_builders

        #(#required_main_impls)*
        #(#required_lit_impls)*
        #(#required_closure_impls)*
        #(#required_closure0_impls)*

        #(#cfg_attrs)*
        impl #builder_decl_generics #builder_ty #where_clause {
            #spread_method
            #(#optional_main_methods)*
            #(#mixin_main_methods)*
        }

        #optional_lit_impl
        #optional_closure_impl
        #optional_closure0_impl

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
            pub fn __mires_props_builder #user_decl_gen() -> #init_builder_ty #where_clause {
                #builder_ident {
                    __mires_spread_obj: ::core::option::Option::None,
                    __mires_extra_obj: ::core::option::Option::None,
                    #(#builder_req_inits,)*
                    #(#builder_opt_inits,)*
                    #(#builder_phantom_inits,)*
                }
            }

            #render_methods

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

            #ssr_render_method
        }
    })
}

fn emit_extern_marker_structs(layout: &ExternBuilderLayout<'_>) -> TokenStream {
    if !layout.has_required() {
        return quote! {};
    }
    let vis = &layout.item.vis;
    let cfg_attrs = &layout.item.cfg_attrs;
    let raw_name = layout.raw_name;
    let missing_ident = layout.missing;
    let set_ident = layout.set;
    let slot_trait_ident = layout.slot_trait;

    let req_traits = layout.required_entries().map(|(param, _, _, _)| {
        let prop_raw = strip_raw_ident(&param.ident);
        let trait_ident = format_ident!("__MiresExtProp_{raw_name}_{prop_raw}");
        let diag_msg = format!("missing required prop `{prop_raw}` on component `<{raw_name} />`");
        let diag_label = format!("pass `{prop_raw}={{...}}` to `<{raw_name} />`");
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
                reason = "diagnostic marker trait for missing required external component prop"
            )]
            #vis trait #trait_ident {}

            #(#cfg_attrs)*
            impl #trait_ident for #set_ident {}
        }
    });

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

fn emit_extern_build_impl(layout: &ExternBuilderLayout<'_>) -> TokenStream {
    let builder_ident = layout.builder;
    let cfg_attrs = &layout.item.cfg_attrs;
    let builder_decl_generics = layout.builder_decl_generics();
    let builder_self_args = layout.builder_self_args();
    let where_clause = layout.generics().where_clause_tokens();

    let req_fields: Vec<(Ident, String)> = layout
        .required_entries()
        .map(|(p, _, fid, _)| (fid, p.js_key(layout.rename_mode)))
        .collect();
    let opt_fields: Vec<(Ident, String)> = layout
        .optional_entries()
        .map(|(p, fid)| (fid, p.js_key(layout.rename_mode)))
        .collect();

    let inline_count = req_fields.len().min(MAX_INLINE_OBJ_ENTRIES);
    let obj_fn = format_ident!("obj{inline_count}");
    let inline_obj_args = req_fields[..inline_count]
        .iter()
        .flat_map(|(fid, js_key)| [quote! { #js_key }, quote! { self.#fid }]);
    let overflow_req_sets = req_fields[inline_count..].iter().map(|(fid, js_key)| {
        quote! {
            ::mires_react::__private::prop_set(&__mires_props, #js_key, self.#fid);
        }
    });
    let opt_sets = opt_fields.iter().map(|(fid, js_key)| {
        quote! {
            if let ::core::option::Option::Some(__mires_ov) = self.#fid {
                ::mires_react::__private::prop_set(&__mires_props, #js_key, __mires_ov);
            }
        }
    });
    let build_none_branch = if req_fields.is_empty() && opt_fields.is_empty() {
        quote! {
            let __mires_props = match self.__mires_extra_obj {
                ::core::option::Option::Some(__mires_ex) => __mires_ex,
                ::core::option::Option::None => ::mires_react::__private::obj0(),
            };
            (__mires_props, false)
        }
    } else if layout.extra_keys_disjoint() {
        let all_req_sets_ex = req_fields.iter().map(|(fid, js_key)| {
            quote! {
                ::mires_react::__private::prop_set(&__mires_ex, #js_key, self.#fid);
            }
        });
        let all_opt_sets_ex = opt_fields.iter().map(|(fid, js_key)| {
            quote! {
                if let ::core::option::Option::Some(__mires_ov) = self.#fid {
                    ::mires_react::__private::prop_set(&__mires_ex, #js_key, __mires_ov);
                }
            }
        });
        quote! {
            let __mires_props = match self.__mires_extra_obj {
                ::core::option::Option::Some(__mires_ex) => {
                    #(#all_req_sets_ex)*
                    #(#all_opt_sets_ex)*
                    __mires_ex
                }
                ::core::option::Option::None => {
                    let __mires_props = ::mires_react::__private::#obj_fn(#(#inline_obj_args),*);
                    #(#overflow_req_sets)*
                    #(#opt_sets)*
                    __mires_props
                }
            };
            (__mires_props, false)
        }
    } else {
        quote! {
            let __mires_props = ::mires_react::__private::#obj_fn(#(#inline_obj_args),*);
            #(#overflow_req_sets)*
            #(#opt_sets)*
            if let ::core::option::Option::Some(__mires_ex) = self.__mires_extra_obj {
                ::mires_react::__private::props_assign_obj(&__mires_props, __mires_ex);
            }
            (__mires_props, false)
        }
    };
    let build_body = quote! {
        match self.__mires_spread_obj {
            ::core::option::Option::Some(__mires_sp) => (__mires_sp, true),
            ::core::option::Option::None => {
                #build_none_branch
            }
        }
    };

    let build_where = if layout.has_required() {
        let where_preds = layout.required_entries().map(|(param, _, _, tp)| {
            let prop_raw = strip_raw_ident(&param.ident);
            let trait_ident = format_ident!("__MiresExtProp_{}_{prop_raw}", layout.raw_name);
            quote! { #tp: #trait_ident }
        });
        quote! {
            where
                #(#where_preds,)*
        }
    } else {
        quote! {}
    };

    quote! {
        #(#cfg_attrs)*
        impl #builder_decl_generics #builder_ident #builder_self_args #where_clause {
            #[doc(hidden)]
            #[inline(always)]
            #[allow(dead_code, reason = "called by rsx! macro expansion")]
            pub fn build(self) -> (::mires_react::__private::mires::JsObject, bool)
            #build_where
            {
                #build_body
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
