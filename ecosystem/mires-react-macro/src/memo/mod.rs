//! Compile-time React 19 `c(N)` (`useMemoCache`) auto-memoization pass for `#[component]`.
//!
//! Upholds React's Rules of Hooks and Rust's ownership/aliasing rules unconditionally:
//! - Emits at most one unconditional `let __mires_c = MemoCache::new(N);` at the top of a
//!   component body (and emits nothing when `N == 0`).
//! - Never wraps or moves any hook call (`use_*`), `use_ref`/`use_dom_ref` access, `js!`,
//!   mutable binding, or side-effect statement into a conditional cache branch.
//! - Uses autoref-dispatched `MemoDepProbe` and `memo_eval_probe` so generated code compiles
//!   cleanly for arbitrary Rust types without extra trait bounds.

use std::collections::{BTreeMap, BTreeSet};

use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::{Ident, ItemFn, Stmt, Type};

mod bindings;
mod keyed;
mod places;
mod purity;
mod transform;

use bindings::{extract_fn_params, is_known_memo_dep_type, prescan_hook_roots};
pub(crate) use keyed::rewrite_keyed_lists_with_caches;
pub(crate) use places::{block_tail_is_fresh_unkeyed_html_rsx, collect_param_leaf_deps};
use purity::collect_moved_idents;
pub(crate) use purity::{block_has_hook, contains_early_return, is_diverging_tail};
use transform::{transform_stmt_list, try_whole_component_memo};

pub(super) const MAX_RSX_SUBTREE_DEPS: usize = 4;

/// Applies compile-time `c(N)` auto-memoization to `item_fn` in place.
///
/// Bails out silently (leaving `item_fn` unchanged) on empty bodies, diverging stubs (`todo!()`),
/// or bodies with component-level early `return` statements.
pub(crate) fn apply_auto_memo(item_fn: &mut ItemFn) {
    if item_fn.block.stmts.is_empty()
        || contains_early_return(&item_fn.block)
        || is_diverging_tail(&item_fn.block.stmts)
    {
        return;
    }

    let params = extract_fn_params(&item_fn.sig);
    let has_hooks = block_has_hook(&item_fn.block);

    // Transform 1: Whole-component memo gate for pure, prop-only components whose parameters
    // are all syntactically known `MemoDep` types.
    if !has_hooks
        && !params.is_empty()
        && params.iter().all(|p| is_known_memo_dep_type(p.ty))
        && try_whole_component_memo(&mut item_fn.block, &params)
    {
        return;
    }

    // Transforms 2 & 3: Stateful (or non-gated custom-struct-prop) component optimization.
    let mut env = BindingEnv::new(&params, &item_fn.block.stmts);
    let mut alloc = SlotAlloc::default();
    let cache_ident = Ident::new("__mires_c", Span::mixed_site());

    let orig_stmts = core::mem::take(&mut item_fn.block.stmts);
    let mut new_stmts = transform_stmt_list(
        orig_stmts,
        &mut env,
        &mut alloc,
        &cache_ident,
        true,
        has_hooks,
    );

    if alloc.count() > 0 {
        let total = alloc.count();
        let cache_stmt: Stmt = syn::parse_quote! {
            #[allow(
                unused_variables,
                reason = "memo cache slots may be gated by cfg attributes"
            )]
            let #cache_ident = ::mires_react::__private::MemoCache::new(#total);
        };
        new_stmts.insert(0, cache_stmt);
    }

    item_fn.block.stmts = new_stmts;
}

// ---------------------------------------------------------------------------------------------
// Slot allocator, dependency places, and binding environment
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(super) struct DepSlotIdx(pub(super) u32);

impl DepSlotIdx {
    pub(super) fn tokens(self) -> TokenStream {
        let idx = self.0;
        quote! { ::mires_react::__private::DepSlot::new(#idx) }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ValueSlotIdx(pub(super) u32);

impl ValueSlotIdx {
    pub(super) fn tokens(self) -> TokenStream {
        let idx = self.0;
        quote! { ::mires_react::__private::ValueSlot::new(#idx) }
    }
}

#[derive(Clone, Copy)]
pub(super) struct KeyedSlotIdx(u32);

impl KeyedSlotIdx {
    pub(super) fn tokens(self) -> TokenStream {
        let idx = self.0;
        quote! { ::mires_react::__private::KeyedSlot::new(#idx) }
    }
}

#[derive(Default)]
pub(super) struct SlotAlloc {
    pub(super) next: u32,
}

impl SlotAlloc {
    pub(super) fn alloc_raw(&mut self) -> u32 {
        let slot = self.next;
        self.next += 1;
        slot
    }

    pub(super) fn alloc_dep(&mut self) -> DepSlotIdx {
        DepSlotIdx(self.alloc_raw())
    }

    pub(super) fn alloc_value(&mut self) -> ValueSlotIdx {
        ValueSlotIdx(self.alloc_raw())
    }

    pub(super) fn alloc_keyed(&mut self) -> KeyedSlotIdx {
        KeyedSlotIdx(self.alloc_raw())
    }

    pub(super) fn count(&self) -> u32 {
        self.next
    }
}

pub(super) struct FnParam<'a> {
    pub(super) ident: Ident,
    pub(super) ty: &'a Type,
    pub(super) is_mut: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DepPlace {
    Ident(Ident),
    Field(Ident, Ident),
}

impl DepPlace {
    pub(super) fn root_name(&self) -> String {
        match self {
            Self::Ident(id) | Self::Field(id, _) => id.to_string(),
        }
    }

    pub(super) fn to_probe_tokens(&self, env: &BindingEnv) -> TokenStream {
        match self {
            Self::Ident(id) => {
                if let Some(origin) = env
                    .bindings
                    .get(&id.to_string())
                    .and_then(BindingState::fallback_origin)
                {
                    quote! {
                        ::mires_react::__private::MemoDepProbe(&#id)
                            .__mires_dep_key()
                            .or_else(|| ::mires_react::__private::MemoDepProbe(&#origin).__mires_dep_key())
                    }
                } else {
                    quote! { ::mires_react::__private::MemoDepProbe(&#id).__mires_dep_key() }
                }
            }
            Self::Field(base, field) => {
                if let Some(origin) = env
                    .bindings
                    .get(&base.to_string())
                    .and_then(BindingState::fallback_origin)
                {
                    quote! {
                        ::mires_react::__private::MemoDepProbe(&#base.#field)
                            .__mires_dep_key()
                            .or_else(|| ::mires_react::__private::MemoDepProbe(&#origin).__mires_dep_key())
                    }
                } else {
                    quote! { ::mires_react::__private::MemoDepProbe(&#base.#field).__mires_dep_key() }
                }
            }
        }
    }
}

#[derive(Clone)]
pub(super) enum BindingState {
    Reactive {
        known_non_dep: bool,
        root_sources: BTreeSet<String>,
        /// Unmoved `MemoDep`-compatible ancestor binding (such as a `State<T>` handle) used via
        /// `.or_else(...)` when this binding's own concrete type does not implement `MemoDep`.
        fallback_origin: Option<Ident>,
        provenance_deps: Option<Vec<DepPlace>>,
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

pub(super) struct BindingEnv {
    pub(super) bindings: BTreeMap<String, BindingState>,
    pub(super) all_root_sources: BTreeSet<String>,
    pub(super) moved_idents: BTreeSet<String>,
}

pub(super) struct EffectiveDeps {
    pub(super) places: Vec<DepPlace>,
    pub(super) root_sources: BTreeSet<String>,
}

impl BindingEnv {
    pub(super) fn new(params: &[FnParam<'_>], stmts: &[Stmt]) -> Self {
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
                }
            };
            bindings.insert(name, state);
        }

        // Pre-scan unconditional hook bindings so `all_root_sources` reflects the whole
        // component before we evaluate strict-subset checks on early statements.
        prescan_hook_roots(stmts, &mut all_root_sources);

        Self {
            bindings,
            all_root_sources,
            moved_idents,
        }
    }

    pub(super) fn known_locals(&self) -> BTreeSet<String> {
        self.bindings.keys().cloned().collect()
    }

    pub(super) fn is_unmoved(&self, name: &str) -> bool {
        !self.moved_idents.contains(name)
    }

    pub(super) fn register_reactive_root(&mut self, name: String, known_non_dep: bool) {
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
            },
        );
    }

    pub(super) fn register_state(&mut self, name: String, state: BindingState) {
        self.bindings.insert(name, state);
    }

    /// Resolves raw free places into probeable effective dependencies, rejecting impure or
    /// uncacheable non-`MemoDep` dependencies cleanly.
    pub(super) fn resolve_effective_deps(&self, raw: &[DepPlace]) -> Option<EffectiveDeps> {
        let mut places: Vec<DepPlace> = Vec::new();
        let mut root_sources: BTreeSet<String> = BTreeSet::new();

        for place in raw {
            let root = place.root_name();
            let Some(state) = self.bindings.get(&root) else {
                continue;
            };
            let BindingState::Reactive {
                known_non_dep,
                root_sources: info_roots,
                fallback_origin,
                provenance_deps,
            } = state
            else {
                if matches!(state, BindingState::Stable) {
                    continue;
                }
                return None;
            };
            root_sources.extend(info_roots.iter().cloned());

            match place {
                DepPlace::Field(_, _) => push_unique_place(&mut places, place.clone()),
                DepPlace::Ident(_) => {
                    if !known_non_dep || fallback_origin.is_some() {
                        push_unique_place(&mut places, place.clone());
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

        // Deduplicate derived bindings whose `fallback_origin` is already directly tracked in
        // `places` (e.g. `evaluation` with fallback `form` alongside `form`).
        let direct_idents: BTreeSet<String> = places
            .iter()
            .filter_map(|p| match p {
                DepPlace::Ident(id) => Some(id.to_string()),
                DepPlace::Field(_, _) => None,
            })
            .collect();
        places.retain(|p| match p {
            DepPlace::Ident(id) => self
                .bindings
                .get(&id.to_string())
                .and_then(BindingState::fallback_origin)
                .is_none_or(|orig| !direct_idents.contains(&orig.to_string())),
            DepPlace::Field(_, _) => true,
        });

        Some(EffectiveDeps {
            places,
            root_sources,
        })
    }

    pub(super) fn is_strict_subset(&self, roots: &BTreeSet<String>) -> bool {
        !roots.is_empty() && roots.len() < self.all_root_sources.len()
    }
}

pub(super) fn push_unique_place(places: &mut Vec<DepPlace>, candidate: DepPlace) {
    if let DepPlace::Field(base, _) = &candidate {
        let base_str = base.to_string();
        if places
            .iter()
            .any(|p| matches!(p, DepPlace::Ident(id) if id == &base_str))
        {
            return;
        }
    }
    if let DepPlace::Ident(id) = &candidate {
        let id_str = id.to_string();
        places.retain(|p| !matches!(p, DepPlace::Field(base, _) if base == &id_str));
    }
    if !places.contains(&candidate) {
        places.push(candidate);
    }
}
