//! Shared memoization support retained for `dom_island.rs` and `ssr.rs` until macro Direct-DOM
//! codegen moves to the linker. VDOM auto-memoization is handled by `mires-link` typed SSA.

use std::collections::{BTreeMap, BTreeSet};

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Ident, Stmt, Type};

mod bindings;
mod export_sink;
mod places;
mod purity;
mod transform;

use bindings::{is_known_memo_dep_type, prescan_hook_roots};
pub(crate) use export_sink::sink_export_prop_decodes;
pub(crate) use places::{
    block_tail_is_fresh_unkeyed_html_rsx, collect_free_places_expr, collect_free_places_rsx,
    collect_param_leaf_deps, collect_pat_idents, is_rsx_macro, path_ends_with, unwrap_expr,
    unwrap_type, PlaceCollector,
};
pub(crate) use purity::{
    block_has_hook, collect_moved_idents, contains_early_return, direct_hook_callee_name,
    expr_contains_rsx, expr_has_early_return, expr_has_hook, is_diverging_tail, stmt_contains_rsx,
    stmt_has_cfg, stmt_has_hook, stmt_has_render_side_effect, stmts_mutate_ident,
};
pub(crate) use transform::{emit_dep_checks, transform_dom_local_stmt, DepCheckBundle};

/// Conversion wrapper applied after decoding a JS export prop field.
#[derive(Clone)]
pub(crate) enum ExportDecodeWrap {
    Direct,
    Callback0,
    Callback1,
    OptionCallback0 { default: Option<TokenStream> },
    OptionCallback1 { default: Option<TokenStream> },
    OptionDefault { default: TokenStream },
    Default { default: TokenStream },
    DefaultCallback0 { default: TokenStream },
    DefaultCallback1 { default: TokenStream },
}

impl ExportDecodeWrap {
    pub(crate) fn wrap(&self, decoded: TokenStream) -> TokenStream {
        match self {
            Self::Direct => decoded,
            Self::Callback0 => {
                quote! { ::mires_react::__private::js_callback0_to_callback(#decoded) }
            }
            Self::Callback1 => {
                quote! { ::mires_react::__private::js_callback_to_callback(#decoded) }
            }
            Self::OptionCallback0 { default: None } => {
                quote! { (#decoded).map(::mires_react::__private::js_callback0_to_callback) }
            }
            Self::OptionCallback0 { default: Some(def) } => {
                quote! {
                    match (#decoded).map(::mires_react::__private::js_callback0_to_callback) {
                        ::core::option::Option::Some(__mires_v) => ::core::option::Option::Some(__mires_v),
                        ::core::option::Option::None => #def,
                    }
                }
            }
            Self::OptionCallback1 { default: None } => {
                quote! { (#decoded).map(::mires_react::__private::js_callback_to_callback) }
            }
            Self::OptionCallback1 { default: Some(def) } => {
                quote! {
                    match (#decoded).map(::mires_react::__private::js_callback_to_callback) {
                        ::core::option::Option::Some(__mires_v) => ::core::option::Option::Some(__mires_v),
                        ::core::option::Option::None => #def,
                    }
                }
            }
            Self::OptionDefault { default } => {
                quote! {
                    match #decoded {
                        ::core::option::Option::Some(__mires_v) => ::core::option::Option::Some(__mires_v),
                        ::core::option::Option::None => #default,
                    }
                }
            }
            Self::Default { default } => {
                quote! { (#decoded).unwrap_or_else(|| #default) }
            }
            Self::DefaultCallback0 { default } => {
                quote! {
                    (#decoded)
                        .map(::mires_react::__private::js_callback0_to_callback)
                        .unwrap_or_else(|| #default)
                }
            }
            Self::DefaultCallback1 { default } => {
                quote! {
                    (#decoded)
                        .map(::mires_react::__private::js_callback_to_callback)
                        .unwrap_or_else(|| #default)
                }
            }
        }
    }
}

/// Metadata for a single JS-exported component parameter passed into [`apply_auto_memo_export`].
pub(crate) struct ExportMemoParam<'a> {
    pub(crate) ident: Ident,
    pub(crate) ty: &'a Type,
    pub(crate) is_mut: bool,
    pub(crate) raw_ident: Ident,
    pub(crate) is_cheap_o1: bool,
    pub(crate) decode_field_ty: TokenStream,
    pub(crate) wrap: ExportDecodeWrap,
}

/// Builds a JS array literal expression using `arr0..arr16` for <= 16 elements and `JsArray::new`
/// for > 16 elements.
pub(crate) fn emit_js_array_expr(elems: &[TokenStream]) -> TokenStream {
    if elems.len() <= 16 {
        let arr_fn = format_ident!("arr{}", elems.len());
        quote! { ::mires_react::__private::#arr_fn(#(#elems),*) }
    } else {
        quote! {{
            let mut __mires_ent =
                ::mires_react::__private::mires::JsArray::<::mires_react::__private::mires::JsValue>::new();
            #(__mires_ent.push(#elems);)*
            __mires_ent.as_value()
        }}
    }
}

// ---------------------------------------------------------------------------------------------
// Slot allocator, dependency places, and binding environment
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(crate) struct DepSlotIdx(pub(crate) u32);

impl DepSlotIdx {
    pub(crate) fn tokens(self) -> TokenStream {
        let idx = self.0;
        quote! { ::mires_react::__private::DepSlot::new(#idx) }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ValueSlotIdx(pub(crate) u32);

impl ValueSlotIdx {
    pub(crate) fn tokens(self) -> TokenStream {
        let idx = self.0;
        quote! { ::mires_react::__private::ValueSlot::new(#idx) }
    }
}

#[derive(Default)]
pub(crate) struct SlotAlloc {
    pub(super) next: u32,
}

impl SlotAlloc {
    pub(crate) fn alloc_raw(&mut self) -> u32 {
        let slot = self.next;
        self.next += 1;
        slot
    }

    pub(crate) fn alloc_dep(&mut self) -> DepSlotIdx {
        DepSlotIdx(self.alloc_raw())
    }

    pub(crate) fn alloc_value(&mut self) -> ValueSlotIdx {
        ValueSlotIdx(self.alloc_raw())
    }

    pub(crate) fn count(&self) -> u32 {
        self.next
    }
}

pub(crate) struct FnParam<'a> {
    pub(crate) ident: Ident,
    pub(crate) ty: &'a Type,
    pub(crate) is_mut: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DepPlace {
    Ident(Ident),
    Field(Ident, Ident),
    TupleIndex(Ident, u32),
}

impl DepPlace {
    pub(crate) fn root_name(&self) -> String {
        match self {
            Self::Ident(id) | Self::Field(id, _) | Self::TupleIndex(id, _) => id.to_string(),
        }
    }

    pub(crate) fn to_expr_tokens(&self) -> TokenStream {
        match self {
            Self::Ident(id) => quote! { #id },
            Self::Field(base, field) => quote! { #base.#field },
            Self::TupleIndex(base, idx) => {
                let index = syn::Index::from(*idx as usize);
                quote! { #base.#index }
            }
        }
    }

    pub(crate) fn to_props_expr_tokens(&self, props_ident: &Ident) -> TokenStream {
        match self {
            Self::Ident(id) => quote! { #props_ident.#id },
            Self::Field(base, field) => quote! { #props_ident.#base.#field },
            Self::TupleIndex(base, idx) => {
                let index = syn::Index::from(*idx as usize);
                quote! { #props_ident.#base.#index }
            }
        }
    }
}

#[derive(Clone)]
pub(crate) enum BindingState {
    Reactive {
        known_non_dep: bool,
        root_sources: BTreeSet<String>,
        fallback_origin: Option<Ident>,
        provenance_deps: Option<Vec<DepPlace>>,
        producer_slot: Option<u32>,
        raw_js_dep: Option<Ident>,
        is_value_derived: bool,
        is_closure: bool,
    },
    Stable,
    ImpureRef,
    ImpureDerived,
    Mutable,
}

impl BindingState {
    pub(super) fn fallback_origin(&self) -> Option<&Ident> {
        match self {
            Self::Reactive {
                fallback_origin, ..
            } => fallback_origin.as_ref(),
            Self::Stable | Self::ImpureRef | Self::ImpureDerived | Self::Mutable => None,
        }
    }

    pub(super) fn producer_slot(&self) -> Option<u32> {
        match self {
            Self::Reactive { producer_slot, .. } => *producer_slot,
            Self::Stable | Self::ImpureRef | Self::ImpureDerived | Self::Mutable => None,
        }
    }

    pub(super) fn raw_js_dep(&self) -> Option<&Ident> {
        match self {
            Self::Reactive { raw_js_dep, .. } => raw_js_dep.as_ref(),
            Self::Stable | Self::ImpureRef | Self::ImpureDerived | Self::Mutable => None,
        }
    }

    pub(super) fn is_value_derived(&self) -> bool {
        match self {
            Self::Reactive {
                is_value_derived,
                producer_slot,
                ..
            } => *is_value_derived || producer_slot.is_some(),
            Self::Stable | Self::ImpureRef | Self::ImpureDerived | Self::Mutable => false,
        }
    }

    pub(super) fn root_sources(&self) -> Option<&BTreeSet<String>> {
        match self {
            Self::Reactive { root_sources, .. } => Some(root_sources),
            Self::Stable | Self::ImpureRef | Self::ImpureDerived | Self::Mutable => None,
        }
    }

    pub(super) fn is_impure_or_mut(&self) -> bool {
        matches!(self, Self::ImpureRef | Self::ImpureDerived | Self::Mutable)
    }
}

pub(crate) struct BindingEnv {
    pub(crate) bindings: BTreeMap<String, BindingState>,
    pub(crate) all_root_sources: BTreeSet<String>,
    pub(crate) moved_idents: BTreeSet<String>,
}

pub(crate) struct EffectiveDeps {
    pub(crate) places: Vec<DepPlace>,
    pub(crate) root_sources: BTreeSet<String>,
}

impl BindingEnv {
    pub(crate) fn new(params: &[FnParam<'_>], stmts: &[Stmt]) -> Self {
        let mut bindings = BTreeMap::new();
        let mut all_root_sources = BTreeSet::new();
        let moved_idents = collect_moved_idents(stmts);

        for param in params {
            let name = param.ident.to_string();
            let state = if param.is_mut {
                if !name.starts_with('_') {
                    all_root_sources.insert(name.clone());
                }
                BindingState::Mutable
            } else {
                let mut roots = BTreeSet::new();
                if !name.starts_with('_') {
                    roots.insert(name.clone());
                    all_root_sources.insert(name.clone());
                }
                BindingState::Reactive {
                    known_non_dep: !is_known_memo_dep_type(param.ty),
                    root_sources: roots,
                    fallback_origin: None,
                    provenance_deps: None,
                    producer_slot: None,
                    raw_js_dep: None,
                    is_value_derived: false,
                    is_closure: false,
                }
            };
            bindings.insert(name, state);
        }

        prescan_hook_roots(stmts, &mut all_root_sources);

        Self {
            bindings,
            all_root_sources,
            moved_idents,
        }
    }

    pub(crate) fn new_for_export(params: &[ExportMemoParam<'_>], stmts: &[Stmt]) -> Self {
        let mut bindings = BTreeMap::new();
        let mut all_root_sources = BTreeSet::new();
        let moved_idents = collect_moved_idents(stmts);

        for param in params {
            let name = param.ident.to_string();
            let state = if param.is_mut {
                if !name.starts_with('_') {
                    all_root_sources.insert(name.clone());
                }
                BindingState::Mutable
            } else {
                let mut roots = BTreeSet::new();
                if !name.starts_with('_') {
                    roots.insert(name.clone());
                    all_root_sources.insert(name.clone());
                }
                BindingState::Reactive {
                    known_non_dep: !param.is_cheap_o1,
                    root_sources: roots,
                    fallback_origin: None,
                    provenance_deps: None,
                    producer_slot: None,
                    raw_js_dep: Some(param.raw_ident.clone()),
                    is_value_derived: false,
                    is_closure: false,
                }
            };
            bindings.insert(name, state);
        }

        prescan_hook_roots(stmts, &mut all_root_sources);

        Self {
            bindings,
            all_root_sources,
            moved_idents,
        }
    }

    pub(crate) fn known_locals(&self) -> BTreeSet<String> {
        self.bindings.keys().cloned().collect()
    }

    pub(super) fn is_unmoved(&self, name: &str) -> bool {
        !self.moved_idents.contains(name)
    }

    pub(crate) fn register_reactive_root(&mut self, name: String, known_non_dep: bool) {
        let mut root_sources = BTreeSet::new();
        root_sources.insert(name.clone());
        self.all_root_sources.insert(name.clone());
        self.bindings.insert(
            name,
            BindingState::Reactive {
                known_non_dep,
                root_sources,
                fallback_origin: None,
                provenance_deps: None,
                producer_slot: None,
                raw_js_dep: None,
                is_value_derived: false,
                is_closure: false,
            },
        );
    }

    pub(crate) fn register_state(&mut self, name: String, state: BindingState) {
        self.bindings.insert(name, state);
    }

    /// Resolves raw free places into probeable effective dependencies, rejecting impure bindings
    /// cleanly while preserving O(1) `raw_js_dep` and `producer_slot` handles.
    pub(crate) fn resolve_effective_deps(&self, raw: &[DepPlace]) -> Option<EffectiveDeps> {
        let mut places: Vec<DepPlace> = Vec::new();
        let mut root_sources: BTreeSet<String> = BTreeSet::new();

        for place in raw {
            let root = place.root_name();
            let Some(state) = self.bindings.get(&root) else {
                continue;
            };
            let BindingState::Reactive {
                root_sources: info_roots,
                provenance_deps,
                producer_slot,
                raw_js_dep,
                is_closure,
                ..
            } = state
            else {
                if matches!(state, BindingState::Stable) {
                    continue;
                }
                return None;
            };
            root_sources.extend(info_roots.iter().cloned());

            if raw_js_dep.is_some() {
                let root_ident = match place {
                    DepPlace::Ident(id) | DepPlace::Field(id, _) | DepPlace::TupleIndex(id, _) => {
                        id.clone()
                    }
                };
                push_unique_place(&mut places, DepPlace::Ident(root_ident));
                continue;
            }

            match place {
                DepPlace::Field(_, _) | DepPlace::TupleIndex(_, _) => {
                    push_unique_place(&mut places, place.clone());
                }
                DepPlace::Ident(_) => {
                    if producer_slot.is_some() || !is_closure {
                        push_unique_place(&mut places, place.clone());
                    } else if info_roots.is_empty() {
                        continue;
                    } else if let Some(prov) = provenance_deps {
                        if prov.is_empty() || !prov.iter().all(|p| self.is_unmoved(&p.root_name()))
                        {
                            return None;
                        }
                        for p in prov {
                            push_unique_place(&mut places, p.clone());
                        }
                    } else {
                        return None;
                    }
                }
            }
        }

        let direct_idents: BTreeSet<String> = places
            .iter()
            .filter_map(|p| match p {
                DepPlace::Ident(id) => Some(id.to_string()),
                DepPlace::Field(_, _) | DepPlace::TupleIndex(_, _) => None,
            })
            .collect();
        places.retain(|p| match p {
            DepPlace::Ident(id) => {
                let Some(st) = self.bindings.get(&id.to_string()) else {
                    return true;
                };
                if st.producer_slot().is_some() || st.raw_js_dep().is_some() {
                    return true;
                }
                st.fallback_origin()
                    .is_none_or(|orig| !direct_idents.contains(&orig.to_string()))
            }
            DepPlace::Field(_, _) | DepPlace::TupleIndex(_, _) => true,
        });

        Some(EffectiveDeps {
            places,
            root_sources,
        })
    }

    pub(crate) fn is_strict_subset(&self, roots: &BTreeSet<String>) -> bool {
        roots.len() < self.all_root_sources.len()
    }

    pub(crate) fn has_value_derived_dep(&self, places: &[DepPlace]) -> bool {
        places.iter().any(|p| {
            self.bindings
                .get(&p.root_name())
                .is_some_and(BindingState::is_value_derived)
        })
    }

    pub(crate) fn has_expensive_export_dep(&self, raw: &[DepPlace]) -> bool {
        raw.iter().any(|p| {
            matches!(
                self.bindings.get(&p.root_name()),
                Some(BindingState::Reactive {
                    known_non_dep: true,
                    raw_js_dep: Some(_),
                    ..
                })
            )
        })
    }
}

pub(crate) fn push_unique_place(places: &mut Vec<DepPlace>, candidate: DepPlace) {
    match &candidate {
        DepPlace::Field(base, _) | DepPlace::TupleIndex(base, _) => {
            let base_str = base.to_string();
            if places
                .iter()
                .any(|p| matches!(p, DepPlace::Ident(id) if id == &base_str))
            {
                return;
            }
        }
        DepPlace::Ident(id) => {
            let id_str = id.to_string();
            places.retain(|p| {
                !matches!(
                    p,
                    DepPlace::Field(base, _) | DepPlace::TupleIndex(base, _) if base == &id_str
                )
            });
        }
    }
    if !places.contains(&candidate) {
        places.push(candidate);
    }
}
