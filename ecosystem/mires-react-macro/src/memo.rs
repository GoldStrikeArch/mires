//! Compile-time React 19 `c(N)` (`useMemoCache`) auto-memoization pass for `#[component]`.
//!
//! Upholds React's Rules of Hooks and Rust's ownership/aliasing rules unconditionally:
//! - Emits at most one unconditional `let __mires_c = MemoCache::new(N);` at the top of a
//!   component body (and emits nothing when `N == 0`).
//! - Never wraps or moves any hook call (`use_*`), `use_ref`/`use_dom_ref` access, `js!`,
//!   mutable binding, or side-effect statement into a conditional cache branch.
//! - Uses autoref-dispatched `MemoDepProbe` and `memo_eval_probe` so generated code compiles
//!   cleanly for arbitrary Rust types without extra trait bounds.

use std::collections::{BTreeSet, HashMap, HashSet};

use proc_macro2::{Span, TokenStream, TokenTree};
use quote::{format_ident, quote};
use syn::{
    BinOp, Block, Expr, ExprBlock, ExprCall, ExprMacro, FnArg, GenericArgument, Ident, ItemFn,
    LitStr, Local, Member, Pat, Path, PathArguments, Signature, Stmt, Type,
};

use crate::rsx::{
    self, AttrValue, ComponentElement, Fragment, HtmlAttr, HtmlElement, KeyValue, NodeExpander,
    PlainExpander, RsxChild, RsxNode,
};

const MAX_RSX_SUBTREE_DEPS: usize = 4;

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
struct DepSlotIdx(u32);

impl DepSlotIdx {
    fn tokens(self) -> TokenStream {
        let idx = self.0;
        quote! { ::mires_react::__private::DepSlot::new(#idx) }
    }
}

#[derive(Clone, Copy)]
struct ValueSlotIdx(u32);

impl ValueSlotIdx {
    fn tokens(self) -> TokenStream {
        let idx = self.0;
        quote! { ::mires_react::__private::ValueSlot::new(#idx) }
    }
}

#[derive(Clone, Copy)]
struct KeyedSlotIdx(u32);

impl KeyedSlotIdx {
    fn tokens(self) -> TokenStream {
        let idx = self.0;
        quote! { ::mires_react::__private::KeyedSlot::new(#idx) }
    }
}

#[derive(Default)]
struct SlotAlloc {
    next: u32,
}

impl SlotAlloc {
    fn alloc_raw(&mut self) -> u32 {
        let slot = self.next;
        self.next += 1;
        slot
    }

    fn alloc_dep(&mut self) -> DepSlotIdx {
        DepSlotIdx(self.alloc_raw())
    }

    fn alloc_value(&mut self) -> ValueSlotIdx {
        ValueSlotIdx(self.alloc_raw())
    }

    fn alloc_keyed(&mut self) -> KeyedSlotIdx {
        KeyedSlotIdx(self.alloc_raw())
    }

    fn count(&self) -> u32 {
        self.next
    }
}

struct FnParam<'a> {
    ident: Ident,
    ty: &'a Type,
    is_mut: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DepPlace {
    Ident(Ident),
    Field(Ident, Ident),
}

impl DepPlace {
    fn root_name(&self) -> String {
        match self {
            Self::Ident(id) | Self::Field(id, _) => id.to_string(),
        }
    }

    fn to_probe_tokens(&self, env: &BindingEnv) -> TokenStream {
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
enum BindingState {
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
    fn fallback_origin(&self) -> Option<&Ident> {
        match self {
            Self::Reactive {
                fallback_origin, ..
            } => fallback_origin.as_ref(),
            Self::Stable | Self::ImpureRef | Self::ImpureDerived | Self::Mutable => None,
        }
    }

    fn root_sources(&self) -> Option<&BTreeSet<String>> {
        match self {
            Self::Reactive { root_sources, .. } => Some(root_sources),
            Self::Stable | Self::ImpureRef | Self::ImpureDerived | Self::Mutable => None,
        }
    }

    fn is_impure_or_mut(&self) -> bool {
        matches!(self, Self::ImpureRef | Self::ImpureDerived | Self::Mutable)
    }
}

struct BindingEnv {
    bindings: HashMap<String, BindingState>,
    all_root_sources: BTreeSet<String>,
    moved_idents: HashSet<String>,
}

struct EffectiveDeps {
    places: Vec<DepPlace>,
    root_sources: BTreeSet<String>,
}

impl BindingEnv {
    fn new(params: &[FnParam<'_>], stmts: &[Stmt]) -> Self {
        let mut bindings = HashMap::new();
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

    fn known_locals(&self) -> HashSet<String> {
        self.bindings.keys().cloned().collect()
    }

    fn is_unmoved(&self, name: &str) -> bool {
        !self.moved_idents.contains(name)
    }

    fn register_reactive_root(&mut self, name: String, known_non_dep: bool) {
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

    fn register_state(&mut self, name: String, state: BindingState) {
        self.bindings.insert(name, state);
    }

    /// Resolves raw free places into probeable effective dependencies, rejecting impure or
    /// uncacheable non-`MemoDep` dependencies cleanly.
    fn resolve_effective_deps(&self, raw: &[DepPlace]) -> Option<EffectiveDeps> {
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
        let direct_idents: HashSet<String> = places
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

    fn is_strict_subset(&self, roots: &BTreeSet<String>) -> bool {
        !roots.is_empty() && roots.len() < self.all_root_sources.len()
    }
}

fn push_unique_place(places: &mut Vec<DepPlace>, candidate: DepPlace) {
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

// ---------------------------------------------------------------------------------------------
// Transform 1: Whole-component memo gate
// ---------------------------------------------------------------------------------------------

fn try_whole_component_memo(block_slot: &mut Box<Block>, params: &[FnParam<'_>]) -> bool {
    let stmts = &block_slot.stmts;
    let leading_end = stmts
        .iter()
        .take_while(|stmt| matches!(stmt, Stmt::Expr(_, Some(_))))
        .count();

    if leading_end >= stmts.len() {
        return false;
    }

    let known: HashSet<String> = params.iter().map(|p| p.ident.to_string()).collect();
    let mut collector = PlaceCollector::new(&known);
    for stmt in &stmts[leading_end..] {
        collector.visit_stmt(stmt);
    }

    let used_roots: HashSet<String> = collector.places.iter().map(DepPlace::root_name).collect();
    let dep_params: Vec<&Ident> = params
        .iter()
        .filter(|p| {
            !p.ident.to_string().starts_with('_') && used_roots.contains(&p.ident.to_string())
        })
        .map(|p| &p.ident)
        .collect();

    // Ensure the gated body itself doesn't contain `js!` or obvious side effects.
    let empty_env = BindingEnv::new(params, stmts);
    if stmts[leading_end..]
        .iter()
        .any(|s| stmt_has_render_side_effect(s, &empty_env))
    {
        return false;
    }

    let cache_ident = Ident::new("__mires_c", Span::mixed_site());
    let leading_stmts = &stmts[..leading_end];
    let body_stmts = &stmts[leading_end..];

    let total_slots = (dep_params.len() as u32) + 1;
    let out_slot = ValueSlotIdx(dep_params.len() as u32).tokens();

    let gated_expr: TokenStream = if dep_params.is_empty() {
        quote! {{
            let __mires_slot = ::mires_react::__private::ValueSlot::<::mires_react::__private::Element>::new(0u32);
            if #cache_ident.is_sentinel(__mires_slot) {
                let __mires_el: ::mires_react::__private::Element = { #(#body_stmts)* };
                #cache_ident.set_element(__mires_slot, __mires_el);
                __mires_el
            } else {
                #cache_ident.get_element(__mires_slot)
            }
        }}
    } else {
        let dep_vars: Vec<Ident> = (0..dep_params.len())
            .map(|i| format_ident!("__mires_d{i}", span = Span::mixed_site()))
            .collect();
        let probe_stmts = dep_params.iter().zip(&dep_vars).map(|(p, dv)| {
            quote! {
                let #dv = ::mires_react::__private::MemoDepProbe(&#p).__mires_dep_key();
            }
        });
        let dirty_checks = dep_vars.iter().enumerate().map(|(i, dv)| {
            let slot = DepSlotIdx(i as u32).tokens();
            quote! { #cache_ident.dep_key_changed(#slot, #dv) }
        });
        let store_deps = dep_vars.iter().enumerate().map(|(i, dv)| {
            let slot = DepSlotIdx(i as u32).tokens();
            quote! { #cache_ident.set_dep_key(#slot, #dv); }
        });

        quote! {
            {
                #[allow(
                    unused_imports,
                    reason = "autoref fallback trait for memoization"
                )]
                use ::mires_react::__private::MemoDepFallback as _;
                #(#probe_stmts)*
                if #(#dirty_checks)||* {
                    let __mires_el: ::mires_react::__private::Element = { #(#body_stmts)* };
                    #(#store_deps)*
                    #cache_ident.set_element(#out_slot, __mires_el);
                    __mires_el
                } else {
                    #cache_ident.get_element(#out_slot)
                }
            }
        }
    };

    let new_block: syn::Result<Block> = syn::parse2(quote! {{
        let #cache_ident = ::mires_react::__private::MemoCache::new(#total_slots);
        #(#leading_stmts)*
        #gated_expr
    }});

    if let Ok(block) = new_block {
        **block_slot = block;
        true
    } else {
        false
    }
}

// ---------------------------------------------------------------------------------------------
// Transform 2: Stateful component reactive statement & scope memoization
// ---------------------------------------------------------------------------------------------

fn transform_stmt_list(
    stmts: Vec<Stmt>,
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    is_top_level: bool,
    component_has_hooks: bool,
) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    let len = stmts.len();
    let mut i = 0;

    while i < len {
        let is_last = i + 1 == len;

        // Final tail expression or trailing `rsx! { ... }` macro (`syn` parses trailing brace
        // macros as `Stmt::Macro` with `semi_token: None`!): run Transform 3.
        if is_last && is_top_level {
            match &stmts[i] {
                Stmt::Expr(expr, None) => {
                    let mut expr_owned = expr.clone();
                    transform_return_expr(&mut expr_owned, env, alloc, cache_ident);
                    out.push(Stmt::Expr(expr_owned, None));
                    i += 1;
                    continue;
                }
                Stmt::Macro(sm)
                    if sm.semi_token.is_none() && path_ends_with(&sm.mac.path, "rsx") =>
                {
                    if let Some(expanded) =
                        expand_rsx_tokens_memo(sm.mac.tokens.clone(), env, alloc, cache_ident)
                    {
                        out.push(Stmt::Expr(expanded, None));
                        i += 1;
                        continue;
                    }
                }
                _ => {}
            }
        }

        // Try fusing a pure 2-statement chain (`let tmp = ...; let out = ... uses tmp only ...;`)
        // when neither has `#[cfg]` and `tmp` is dead after `i + 1`.
        if !is_last && !stmt_has_cfg(&stmts[i]) && !stmt_has_cfg(&stmts[i + 1]) {
            if let Some(fused) = try_fuse_local_pair(
                &stmts[i],
                &stmts[i + 1],
                &stmts[i + 2..],
                env,
                alloc,
                cache_ident,
                component_has_hooks,
            ) {
                out.push(fused);
                i += 2;
                continue;
            }
        }

        let stmt = stmts[i].clone();
        match stmt {
            Stmt::Local(local) => {
                let transformed =
                    transform_local_stmt(local, env, alloc, cache_ident, component_has_hooks);
                out.push(Stmt::Local(transformed));
            }
            other => {
                out.push(other);
            }
        }
        i += 1;
    }

    out
}

fn transform_local_stmt(
    mut local: Local,
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    component_has_hooks: bool,
) -> Local {
    let Some(init) = local.init.as_ref() else {
        register_pat_as_unknown(&local.pat, env);
        return local;
    };

    // 1. Hook binding: NEVER memoize, register state/setter/ref/memo/id/context accurately.
    if expr_has_hook(&init.expr) {
        register_hook_local(&local.pat, &init.expr, env);
        return local;
    }

    // 2. Collect free places before mutating `env`.
    let known = env.known_locals();
    let raw_places = collect_free_places_expr(&init.expr, &known);

    // 3. `let ... else { ... }` diverge or mutable pattern: keep unconditional.
    let mut pat_idents = Vec::new();
    collect_pat_idents(&local.pat, &mut pat_idents);
    let has_mut_pat = pat_idents.iter().any(|(_, is_mut)| *is_mut);
    if init.diverge.is_some() || has_mut_pat || !is_simple_ident_or_tuple_pat(&local.pat) {
        register_derived_local(&local.pat, &init.expr, &raw_places, env, has_mut_pat, None);
        return local;
    }

    // 4. Stable `Callback::new(...)`: cache ONCE on sentinel and mark binding STABLE.
    if is_callback_new_call(&init.expr)
        && pat_idents.len() == 1
        && !expr_is_impure(&init.expr, env, true)
    {
        if let Some(eff) = env.resolve_effective_deps(&raw_places) {
            if eff.root_sources.is_empty() {
                let slot = alloc.alloc_value().tokens();
                let orig_expr = &init.expr;
                let ty_ann = extract_pat_type(&local.pat);
                let init_binding = if let Some(ty) = ty_ann {
                    quote! { let __mires_cb: #ty = #orig_expr; }
                } else {
                    quote! { let __mires_cb = #orig_expr; }
                };
                if let Ok(wrapped) = syn::parse2::<Expr>(quote! {{
                    let __mires_slot = #slot;
                    if #cache_ident.is_sentinel(__mires_slot) {
                        #init_binding
                        #cache_ident.set_callback(__mires_slot, &__mires_cb);
                        __mires_cb
                    } else {
                        #cache_ident.get_callback(__mires_slot)
                    }
                }}) {
                    if let Some(init_mut) = local.init.as_mut() {
                        *init_mut.expr = wrapped;
                    }
                    env.register_state(pat_idents[0].0.to_string(), BindingState::Stable);
                    return local;
                }
            }
        }
    }

    // 5. Check impurity or simple trivial bindings (`state.get()`, pure constants, etc.).
    if expr_is_impure(&init.expr, env, false) {
        register_derived_local(&local.pat, &init.expr, &raw_places, env, false, None);
        return local;
    }

    // Check if this binding is a pure call-free constant expression (`let total_cells = ...;`).
    if let Some(eff) = env.resolve_effective_deps(&raw_places) {
        if eff.root_sources.is_empty() && is_pure_constant_expr(&init.expr) {
            for (id, _) in &pat_idents {
                env.register_state(id.to_string(), BindingState::Stable);
            }
            return local;
        }
    }

    // 6. Attempt direct statement memoization when non-trivial, safe `'static + Clone`,
    //    and reactive deps form a strict subset of component root sources.
    if is_worth_and_safe_to_memoize(&local, component_has_hooks)
        && !expr_iterates_unbacked_field(&init.expr, env)
    {
        if let Some(eff) = env.resolve_effective_deps(&raw_places) {
            if env.is_strict_subset(&eff.root_sources) && !eff.places.is_empty() {
                let mut inner_expr = (*init.expr).clone();
                rewrite_keyed_lists_in_expr(&mut inner_expr, alloc, cache_ident);
                let ty_ann = extract_pat_type(&local.pat);
                if let Some(wrapped) =
                    emit_memo_eval_expr(&inner_expr, ty_ann, &eff.places, env, alloc, cache_ident)
                {
                    register_derived_local(
                        &local.pat,
                        &init.expr,
                        &raw_places,
                        env,
                        false,
                        Some(eff.places),
                    );
                    if let Some(init_mut) = local.init.as_mut() {
                        *init_mut.expr = wrapped;
                    }
                    return local;
                }
            }
        }
    }

    // 7. If the outer `let pat = { stmts... };` block itself could not be memoized (because it
    //    reads all reactive sources, e.g. `SpreadsheetGrid`), descend once into its inner
    //    statements to memoize subset-dependent computations inside the block.
    let descended_stmts = if let Expr::Block(ExprBlock {
        attrs,
        label: None,
        block,
    }) = init.expr.as_ref()
    {
        if attrs.is_empty() && block.stmts.len() >= 2 && !block_has_hook(block) {
            let mut inner_env = env.clone_for_child_block();
            Some(transform_stmt_list(
                block.stmts.clone(),
                &mut inner_env,
                alloc,
                cache_ident,
                false,
                component_has_hooks,
            ))
        } else {
            None
        }
    } else {
        None
    };

    register_derived_local(&local.pat, &init.expr, &raw_places, env, false, None);
    if let Some(inner_stmts) = descended_stmts {
        if let Some(init_mut) = local.init.as_mut() {
            if let Expr::Block(eb) = init_mut.expr.as_mut() {
                eb.block.stmts = inner_stmts;
            }
        }
    } else if let Some(init_mut) = local.init.as_mut() {
        rewrite_keyed_lists_in_expr(&mut init_mut.expr, alloc, cache_ident);
    }
    local
}

/// Fuses two consecutive pure `let` statements `let a = e1; let b = e2;` when `a` is ONLY
/// referenced inside `e2` (not in `rest_stmts`), producing one single memoized `let b = { ... };`.
fn try_fuse_local_pair(
    first: &Stmt,
    second: &Stmt,
    rest_stmts: &[Stmt],
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    component_has_hooks: bool,
) -> Option<Stmt> {
    let (Stmt::Local(loc1), Stmt::Local(loc2)) = (first, second) else {
        return None;
    };
    let (Some(init1), Some(init2)) = (&loc1.init, &loc2.init) else {
        return None;
    };
    if init1.diverge.is_some() || init2.diverge.is_some() {
        return None;
    }
    if expr_has_hook(&init1.expr) || expr_has_hook(&init2.expr) {
        return None;
    }
    if expr_is_impure(&init1.expr, env, false) || expr_is_impure(&init2.expr, env, false) {
        return None;
    }
    if expr_iterates_unbacked_field(&init1.expr, env)
        || expr_iterates_unbacked_field(&init2.expr, env)
    {
        return None;
    }

    let mut idents1 = Vec::new();
    collect_pat_idents(&loc1.pat, &mut idents1);
    let mut idents2 = Vec::new();
    collect_pat_idents(&loc2.pat, &mut idents2);

    if idents1.len() != 1 || idents1[0].1 || idents2.iter().any(|(_, m)| *m) {
        return None;
    }
    if !is_simple_ident_or_tuple_pat(&loc2.pat)
        || !is_worth_and_safe_to_memoize(loc2, component_has_hooks)
    {
        return None;
    }

    let tmp_name = idents1[0].0.to_string();
    // `tmp_name` must actually be used in `init2` and must NOT be referenced in `rest_stmts`.
    let mut tmp_set = HashSet::new();
    tmp_set.insert(tmp_name.clone());
    if collect_free_places_expr(&init2.expr, &tmp_set).is_empty() {
        return None;
    }
    for s in rest_stmts {
        let mut col = PlaceCollector::new(&tmp_set);
        col.visit_stmt(s);
        if !col.places.is_empty() {
            return None;
        }
    }

    // Compute combined free places of `{ loc1; init2 }` relative to `env`.
    let known = env.known_locals();
    let mut combined_places = collect_free_places_expr(&init1.expr, &known);
    let mut known_without_tmp = known;
    known_without_tmp.remove(&tmp_name);
    for p in collect_free_places_expr(&init2.expr, &known_without_tmp) {
        push_unique_place(&mut combined_places, p);
    }

    let eff = env.resolve_effective_deps(&combined_places)?;
    if !env.is_strict_subset(&eff.root_sources) || eff.places.is_empty() {
        return None;
    }

    let ty_ann = extract_pat_type(&loc2.pat);
    let mut loc1_rewritten = loc1.clone();
    if let Some(i1) = loc1_rewritten.init.as_mut() {
        rewrite_keyed_lists_in_expr(&mut i1.expr, alloc, cache_ident);
    }
    let mut init2_expr = (*init2.expr).clone();
    rewrite_keyed_lists_in_expr(&mut init2_expr, alloc, cache_ident);
    let combined_expr: Expr = syn::parse2(quote! {{
        #loc1_rewritten
        #init2_expr
    }})
    .ok()?;

    let wrapped =
        emit_memo_eval_expr(&combined_expr, ty_ann, &eff.places, env, alloc, cache_ident)?;

    let mut fused_local = loc2.clone();
    if let Some(init_mut) = fused_local.init.as_mut() {
        *init_mut.expr = wrapped;
    }
    register_derived_local(
        &loc2.pat,
        &init2.expr,
        &combined_places,
        env,
        false,
        Some(eff.places),
    );
    Some(Stmt::Local(fused_local))
}

fn emit_memo_eval_expr(
    body_expr: &Expr,
    ty_ann: Option<&Type>,
    dep_places: &[DepPlace],
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> Option<Expr> {
    let dep_slots: Vec<DepSlotIdx> = dep_places.iter().map(|_| alloc.alloc_dep()).collect();
    let out_slot = alloc.alloc_value().tokens();

    let dep_vars: Vec<Ident> = (0..dep_places.len())
        .map(|i| format_ident!("__mires_d{i}", span = Span::mixed_site()))
        .collect();
    let probe_stmts = dep_places.iter().zip(&dep_vars).map(|(place, dv)| {
        let probe = place.to_probe_tokens(env);
        quote! { let #dv = #probe; }
    });
    let dirty_checks = dep_slots.iter().zip(&dep_vars).map(|(slot, dv)| {
        let slot_tokens = slot.tokens();
        quote! { #cache_ident.dep_key_changed(#slot_tokens, #dv) }
    });
    let store_deps = dep_slots.iter().zip(&dep_vars).map(|(slot, dv)| {
        let slot_tokens = slot.tokens();
        quote! { #cache_ident.set_dep_key(#slot_tokens, #dv); }
    });

    let compute_binding = if let Some(ty) = ty_ann {
        quote! { let __mires_res: #ty = #body_expr; }
    } else {
        quote! { let __mires_res = #body_expr; }
    };

    syn::parse2(quote! {{
        #[allow(
            unused_imports,
            reason = "autoref fallback traits for memoization"
        )]
        use ::mires_react::__private::{MemoDepFallback as _, MemoEvalBoxed as _};
        #(#probe_stmts)*
        let __mires_dirty = #(#dirty_checks)||*;
        ::mires_react::__private::memo_eval_probe(|| {
            #compute_binding
            #(#store_deps)*
            __mires_res
        })
        .eval_slot(#cache_ident, #out_slot, __mires_dirty)
    }})
    .ok()
}

// ---------------------------------------------------------------------------------------------
// Transform 3: Fine-grained `rsx!` static & dynamic subtree memoization
// ---------------------------------------------------------------------------------------------

fn expand_rsx_tokens_memo(
    tokens: TokenStream,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> Option<Expr> {
    let node = rsx::parse_rsx_tokens(tokens).ok()?;
    let mut expander = MemoRsxExpander {
        env,
        alloc,
        cache_ident,
        inside_dynamic_cache: false,
    };
    let expanded = expander.expand_node(&node);
    syn::parse2::<Expr>(expanded).ok()
}

fn transform_return_expr(
    expr: &mut Expr,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) {
    match expr {
        Expr::Macro(mac) if is_rsx_macro(mac) => {
            if let Some(parsed) =
                expand_rsx_tokens_memo(mac.mac.tokens.clone(), env, alloc, cache_ident)
            {
                *expr = parsed;
            }
        }
        Expr::MethodCall(call) if call.method == "provider" => {
            if let Some(last_arg) = call.args.last_mut() {
                transform_return_expr(last_arg, env, alloc, cache_ident);
            }
            if call.args.len() == 2 {
                if let Some(rewritten) = try_memoize_provider_call(call, env, alloc, cache_ident) {
                    *expr = rewritten;
                }
            }
        }
        Expr::Block(eb) if eb.label.is_none() => match eb.block.stmts.last_mut() {
            Some(Stmt::Expr(tail, None)) => {
                transform_return_expr(tail, env, alloc, cache_ident);
            }
            Some(stmt @ Stmt::Macro(_)) => {
                let maybe_tokens = match stmt {
                    Stmt::Macro(sm)
                        if sm.semi_token.is_none() && path_ends_with(&sm.mac.path, "rsx") =>
                    {
                        Some(sm.mac.tokens.clone())
                    }
                    _ => None,
                };
                if let Some(tokens) = maybe_tokens {
                    if let Some(parsed) = expand_rsx_tokens_memo(tokens, env, alloc, cache_ident) {
                        *stmt = Stmt::Expr(parsed, None);
                    }
                }
            }
            _ => {}
        },
        Expr::Paren(ep) => transform_return_expr(&mut ep.expr, env, alloc, cache_ident),
        Expr::Group(eg) => transform_return_expr(&mut eg.expr, env, alloc, cache_ident),
        _ => {}
    }
}

struct MemoRsxExpander<'a> {
    env: &'a BindingEnv,
    alloc: &'a mut SlotAlloc,
    cache_ident: &'a Ident,
    inside_dynamic_cache: bool,
}

impl NodeExpander for MemoRsxExpander<'_> {
    fn expand_node(&mut self, node: &RsxNode) -> TokenStream {
        if rsx_node_is_impure(node, self.env) {
            return rsx::expand_node_default(node, self);
        }

        let known = self.env.known_locals();
        let raw_places = collect_free_places_rsx(node, &known);

        if let Some(eff) = self.env.resolve_effective_deps(&raw_places) {
            // Case 3A: Pure static subtree (0 reactive deps; only literals, consts, and STABLE
            // bindings like StateSetters and cached Callbacks).
            if eff.root_sources.is_empty() {
                let mut plain = PlainExpander;
                let inner = plain.expand_node(node);
                // Zero-capture pure HTML/Fragment subtrees with no local bindings, custom
                // components, or event handlers hoist to module-level `js_once` (0 `c(N)` slots!).
                if raw_places.is_empty() && !rsx_node_has_component_or_event(node) {
                    return quote! {
                        ::mires_react::__private::mires::js_once(|| #inner)
                    };
                }
                let slot = self.alloc.alloc_value().tokens();
                let cache = self.cache_ident;
                return quote! {{
                    let __mires_slot = #slot;
                    if #cache.is_sentinel(__mires_slot) {
                        let __mires_el = #inner;
                        #cache.set_element(__mires_slot, __mires_el);
                        __mires_el
                    } else {
                        #cache.get_element(__mires_slot)
                    }
                }};
            }

            // Case 3B: Dynamic subtree with 1..=MAX_RSX_SUBTREE_DEPS reactive deps forming a
            // strict subset of the component's root sources, skipping trivial single-leaf scalar
            // tags to avoid wasting slots on cache misses.
            if !self.inside_dynamic_cache
                && rsx_node_worth_dynamic_cache(node, self.env)
                && !eff.places.is_empty()
                && eff.places.len() <= MAX_RSX_SUBTREE_DEPS
                && self.env.is_strict_subset(&eff.root_sources)
            {
                let dep_slots: Vec<DepSlotIdx> =
                    eff.places.iter().map(|_| self.alloc.alloc_dep()).collect();
                let out_slot = self.alloc.alloc_value().tokens();
                let cache = self.cache_ident;

                let dep_vars: Vec<Ident> = (0..eff.places.len())
                    .map(|i| format_ident!("__mires_d{i}", span = Span::mixed_site()))
                    .collect();
                let probe_stmts: Vec<TokenStream> = eff
                    .places
                    .iter()
                    .zip(&dep_vars)
                    .map(|(place, dv)| {
                        let probe = place.to_probe_tokens(self.env);
                        quote! { let #dv = #probe; }
                    })
                    .collect();
                let dirty_checks: Vec<TokenStream> = dep_slots
                    .iter()
                    .zip(&dep_vars)
                    .map(|(slot, dv)| {
                        let slot_tokens = slot.tokens();
                        quote! { #cache.dep_key_changed(#slot_tokens, #dv) }
                    })
                    .collect();
                let store_deps: Vec<TokenStream> = dep_slots
                    .iter()
                    .zip(&dep_vars)
                    .map(|(slot, dv)| {
                        let slot_tokens = slot.tokens();
                        quote! { #cache.set_dep_key(#slot_tokens, #dv); }
                    })
                    .collect();

                let prev = self.inside_dynamic_cache;
                self.inside_dynamic_cache = true;
                let inner = rsx::expand_node_default(node, self);
                self.inside_dynamic_cache = prev;

                return quote! {{
                    #[allow(
                        unused_imports,
                        reason = "autoref fallback trait for memoization"
                    )]
                    use ::mires_react::__private::MemoDepFallback as _;
                    #(#probe_stmts)*
                    if #(#dirty_checks)||* {
                        let __mires_el = #inner;
                        #(#store_deps)*
                        #cache.set_element(#out_slot, __mires_el);
                        __mires_el
                    } else {
                        #cache.get_element(#out_slot)
                    }
                }};
            }
        }

        rsx::expand_node_default(node, self)
    }
}

// ---------------------------------------------------------------------------------------------
// Binding registration & environment helpers
// ---------------------------------------------------------------------------------------------

impl BindingEnv {
    fn clone_for_child_block(&self) -> Self {
        Self {
            bindings: self.bindings.clone(),
            all_root_sources: self.all_root_sources.clone(),
            moved_idents: self.moved_idents.clone(),
        }
    }
}

fn prescan_hook_roots(stmts: &[Stmt], roots: &mut BTreeSet<String>) {
    for stmt in stmts {
        let Stmt::Local(local) = stmt else {
            continue;
        };
        let Some(init) = &local.init else {
            continue;
        };
        if expr_is_use_context_get(&init.expr) {
            let mut ids = Vec::new();
            collect_pat_idents(&local.pat, &mut ids);
            for (id, _) in ids {
                roots.insert(id.to_string());
            }
            continue;
        }
        let Some(hook_name) = direct_hook_callee_name(&init.expr) else {
            continue;
        };
        match hook_name.as_str() {
            "use_state" => {
                if let Some((state_id, _)) = extract_tuple2_idents(&local.pat) {
                    roots.insert(state_id.to_string());
                }
            }
            "use_id" | "use_context" | "use_memo" => {
                let mut ids = Vec::new();
                collect_pat_idents(&local.pat, &mut ids);
                for (id, _) in ids {
                    roots.insert(id.to_string());
                }
            }
            _ => {}
        }
    }
}

fn register_hook_local(pat: &Pat, expr: &Expr, env: &mut BindingEnv) {
    if let Some(hook_name) = direct_hook_callee_name(expr) {
        match hook_name.as_str() {
            "use_state" => {
                if let Some((state_id, setter_id)) = extract_tuple2_idents(pat) {
                    env.register_reactive_root(state_id.to_string(), false);
                    env.register_state(setter_id.to_string(), BindingState::Stable);
                    return;
                }
            }
            "use_ref" | "use_dom_ref" | "use_typed_dom_ref" => {
                let mut ids = Vec::new();
                collect_pat_idents(pat, &mut ids);
                for (id, _) in ids {
                    env.register_state(id.to_string(), BindingState::ImpureRef);
                }
                return;
            }
            "use_id" | "use_context" | "use_memo" => {
                let mut ids = Vec::new();
                collect_pat_idents(pat, &mut ids);
                for (id, _) in ids {
                    env.register_reactive_root(id.to_string(), false);
                }
                return;
            }
            _ => {}
        }
    }

    // Complex expression containing a nested hook (e.g. `#[cfg(feature = "memo")] let (...) = { ... use_memo ... };`
    // or `let currency = use_context(&ctx).get();`).
    // A hook reads React fiber/context state beyond its syntactic arguments, so NEVER attach
    // syntactic `provenance_deps` from its arguments (e.g. `&ctx` is a constant Context handle
    // while `use_context(&ctx).get()` changes on every provider update!).
    let known = env.known_locals();
    let places = collect_free_places_expr(expr, &known);
    let mut ids = Vec::new();
    collect_pat_idents(pat, &mut ids);

    let mut roots = BTreeSet::new();
    let is_context_get = expr_is_use_context_get(expr);
    if !is_context_get {
        for p in &places {
            if let Some(info_roots) = env
                .bindings
                .get(&p.root_name())
                .and_then(BindingState::root_sources)
            {
                roots.extend(info_roots.iter().cloned());
            }
        }
    }
    let known_non_dep =
        extract_pat_type(pat).is_some_and(|ty| !is_known_memo_dep_type(ty)) || is_context_get;

    for (id, is_mut) in ids {
        let name = id.to_string();
        if is_mut {
            env.register_state(name, BindingState::Mutable);
            continue;
        }
        let mut my_roots = roots.clone();
        if my_roots.is_empty() {
            my_roots.insert(name.clone());
            env.all_root_sources.insert(name.clone());
        }
        // Merge root sources if the binding already exists (e.g. sibling `#[cfg]` arms).
        if let Some(BindingState::Reactive { root_sources, .. }) = env.bindings.get_mut(&name) {
            root_sources.extend(my_roots);
        } else {
            env.register_state(
                name,
                BindingState::Reactive {
                    known_non_dep,
                    root_sources: my_roots,
                    fallback_origin: None,
                    provenance_deps: None,
                },
            );
        }
    }
}

fn register_pat_as_unknown(pat: &Pat, env: &mut BindingEnv) {
    let mut ids = Vec::new();
    collect_pat_idents(pat, &mut ids);
    for (id, is_mut) in ids {
        let state = if is_mut {
            BindingState::Mutable
        } else {
            BindingState::ImpureDerived
        };
        env.register_state(id.to_string(), state);
    }
}

fn register_derived_local(
    pat: &Pat,
    init_expr: &Expr,
    raw_places: &[DepPlace],
    env: &mut BindingEnv,
    has_mut_pat: bool,
    memoized_deps: Option<Vec<DepPlace>>,
) {
    let mut ids = Vec::new();
    collect_pat_idents(pat, &mut ids);

    let refs_impure_ref = raw_places.iter().any(|p| {
        env.bindings
            .get(&p.root_name())
            .is_some_and(|b| matches!(b, BindingState::ImpureRef))
    });
    let refs_impure_or_mut = raw_places.iter().any(|p| {
        env.bindings
            .get(&p.root_name())
            .is_some_and(BindingState::is_impure_or_mut)
    });

    let is_ref_clone = refs_impure_ref && is_clone_call(init_expr);
    let expr_impure = expr_is_impure(init_expr, env, false);

    let mut roots = BTreeSet::new();
    for p in raw_places {
        if let Some(info_roots) = env
            .bindings
            .get(&p.root_name())
            .and_then(BindingState::root_sources)
        {
            roots.extend(info_roots.iter().cloned());
        }
    }

    let fallback_origin = detect_fallback_origin(init_expr, raw_places, env);
    let ty_non_dep = extract_pat_type(pat).is_some_and(|ty| !is_known_memo_dep_type(ty));
    let known_non_dep = ty_non_dep || matches!(unwrap_expr(init_expr), Expr::Closure(_));

    let prov = memoized_deps.or_else(|| {
        if !refs_impure_or_mut && !expr_impure {
            env.resolve_effective_deps(raw_places)
                .filter(|e| !e.places.is_empty())
                .map(|e| e.places)
        } else {
            None
        }
    });

    for (id, is_mut) in ids {
        let name = id.to_string();
        let state = if is_mut || has_mut_pat {
            BindingState::Mutable
        } else if is_ref_clone {
            BindingState::ImpureRef
        } else if refs_impure_or_mut || expr_impure {
            BindingState::ImpureDerived
        } else if roots.is_empty() && is_pure_constant_expr(init_expr) {
            BindingState::Stable
        } else {
            // Preserve union of root sources and fallback origin across sibling `#[cfg]` arms.
            let mut my_roots = roots.clone();
            let mut my_fallback = fallback_origin.clone();
            if let Some(BindingState::Reactive {
                root_sources: existing_roots,
                fallback_origin: existing_fallback,
                ..
            }) = env.bindings.get(&name)
            {
                my_roots.extend(existing_roots.iter().cloned());
                if my_fallback.is_none() {
                    my_fallback.clone_from(existing_fallback);
                }
            }
            BindingState::Reactive {
                known_non_dep,
                root_sources: my_roots,
                fallback_origin: my_fallback,
                provenance_deps: prov.clone(),
            }
        };

        env.register_state(name, state);
    }
}

/// Finds a single unmoved `MemoDep`-capable ancestor ident for `init_expr` (for example `filter`
/// for `let current_filter = filter.get()`, `form` for `let evaluation = form.with(...)`, or
/// `revision` for `let sheet = evaluate_sheet(rev_val)`).
fn detect_fallback_origin(expr: &Expr, raw_places: &[DepPlace], env: &BindingEnv) -> Option<Ident> {
    if let Some(origin) = detect_state_get_origin(expr, env) {
        return Some(origin);
    }
    let reactive_places: Vec<&DepPlace> = raw_places
        .iter()
        .filter(|p| {
            env.bindings
                .get(&p.root_name())
                .is_some_and(|b| matches!(b, BindingState::Reactive { .. }))
        })
        .collect();
    let [only] = reactive_places.as_slice() else {
        return None;
    };
    let DepPlace::Ident(dep_id) = only else {
        return None;
    };
    let dep_name = dep_id.to_string();
    let BindingState::Reactive {
        known_non_dep,
        fallback_origin,
        ..
    } = env.bindings.get(&dep_name)?
    else {
        return None;
    };
    if env.is_unmoved(&dep_name) && !known_non_dep {
        return Some(dep_id.clone());
    }
    fallback_origin
        .as_ref()
        .filter(|origin| env.is_unmoved(&origin.to_string()))
        .cloned()
}

fn detect_state_get_origin(expr: &Expr, env: &BindingEnv) -> Option<Ident> {
    let Expr::MethodCall(mc) = unwrap_expr(expr) else {
        return None;
    };
    if mc.method != "get" || !mc.args.is_empty() {
        return None;
    }
    let Expr::Path(p) = unwrap_expr(&mc.receiver) else {
        return None;
    };
    if p.qself.is_some() || p.path.leading_colon.is_some() || p.path.segments.len() != 1 {
        return None;
    }
    let ident = &p.path.segments[0].ident;
    let name = ident.to_string();
    let state = env.bindings.get(&name)?;
    if matches!(state, BindingState::Reactive { .. }) && env.is_unmoved(&name) {
        Some(ident.clone())
    } else {
        None
    }
}

// ---------------------------------------------------------------------------------------------
// Classification heuristics (syntactic — always guarded by autoref probes)
// ---------------------------------------------------------------------------------------------

fn extract_fn_params(sig: &Signature) -> Vec<FnParam<'_>> {
    let mut params = Vec::new();
    for arg in &sig.inputs {
        if let FnArg::Typed(pat_type) = arg {
            if let Pat::Ident(pat_ident) = pat_type.pat.as_ref() {
                params.push(FnParam {
                    ident: pat_ident.ident.clone(),
                    ty: pat_type.ty.as_ref(),
                    is_mut: pat_ident.mutability.is_some(),
                });
            }
        }
    }
    params
}

fn is_known_memo_dep_type(ty: &Type) -> bool {
    match unwrap_type(ty) {
        Type::Reference(r) => {
            if r.mutability.is_some() {
                return false;
            }
            if let Type::Path(tp) = unwrap_type(&r.elem) {
                if tp.qself.is_none() && tp.path.is_ident("str") {
                    return true;
                }
            }
            is_known_memo_dep_type(&r.elem)
        }
        Type::Path(tp) => {
            if tp.qself.is_some() {
                return false;
            }
            let Some(last) = tp.path.segments.last() else {
                return false;
            };
            let ident = last.ident.to_string();
            match ident.as_str() {
                "bool" | "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64"
                | "usize" | "f32" | "f64" | "char" | "String" | "JsString" | "JsValue"
                | "JsObject" | "Element" | "ReactNode" | "NodeRef" | "HostHandle" | "Callback"
                | "State" | "Memo" | "StateSetter" | "Context" | "Component" => true,
                "Option" => {
                    let Some(inner) = single_type_arg(&last.arguments) else {
                        return false;
                    };
                    // Exclude Option<Option<_>> and Option<JsValue> to prevent `None` / `undefined`
                    // collisions.
                    !is_option_or_js_value(inner) && is_known_memo_dep_type(inner)
                }
                _ => false,
            }
        }
        _ => false,
    }
}

fn is_option_or_js_value(ty: &Type) -> bool {
    let Type::Path(tp) = unwrap_type(ty) else {
        return false;
    };
    tp.path
        .segments
        .last()
        .is_some_and(|s| s.ident == "Option" || s.ident == "JsValue")
}

fn is_known_static_owned_type(ty: &Type) -> bool {
    match unwrap_type(ty) {
        Type::Reference(r) => {
            r.mutability.is_none() && r.lifetime.as_ref().is_some_and(|lt| lt.ident == "static")
        }
        Type::Tuple(tup) => tup.elems.iter().all(is_known_static_owned_type),
        Type::Array(arr) => is_known_static_owned_type(&arr.elem),
        Type::Path(tp) => {
            if tp.qself.is_some() {
                return false;
            }
            let Some(last) = tp.path.segments.last() else {
                return false;
            };
            match &last.arguments {
                PathArguments::None => true,
                PathArguments::AngleBracketed(ab) => ab.args.iter().all(|arg| match arg {
                    GenericArgument::Type(inner) => is_known_static_owned_type(inner),
                    GenericArgument::Lifetime(lt) => lt.ident == "static",
                    _ => true,
                }),
                PathArguments::Parenthesized(_) => false,
            }
        }
        _ => false,
    }
}

fn is_worth_and_safe_to_memoize(local: &Local, component_has_hooks: bool) -> bool {
    let Some(init) = &local.init else {
        return false;
    };
    let expr = unwrap_expr(&init.expr);

    // Never wrap closures, bare references, or borrowing methods (`trim`, `as_str`, `iter`, etc.).
    if matches!(expr, Expr::Closure(_) | Expr::Reference(_)) || is_borrowing_expr(expr) {
        return false;
    }

    // If the binding has an explicit owned `'static` type annotation and non-trivial work,
    // allow memoizing (e.g. `let todo_rows: Vec<Element> = ...;`).
    if let Some(ty) = extract_pat_type(&local.pat) {
        if !is_known_static_owned_type(ty) {
            return false;
        }
        return is_nontrivial_expr(expr);
    }

    // Multi-statement `{ ... }` block whose tail expression is owned (not a ref/closure).
    if let Expr::Block(eb) = expr {
        if eb.label.is_none() && eb.block.stmts.len() >= 2 {
            if let Some(Stmt::Expr(tail, None)) = eb.block.stmts.last() {
                return !matches!(unwrap_expr(tail), Expr::Reference(_) | Expr::Closure(_))
                    && !is_borrowing_expr(tail);
            }
        }
    }

    // Expressions constructing `rsx!(...)` (including `if cond { Some(rsx!{...}) } else { None }`).
    if expr_contains_rsx(expr) {
        return true;
    }

    // `state.with(...)` / `memo.with(...)` reading a HostBox state without returning a local ref.
    if let Expr::MethodCall(mc) = expr {
        if mc.method == "with" && mc.args.len() == 1 && !method_closure_returns_ref(&mc.args[0]) {
            return true;
        }
    }

    // Inside stateful components, memoize direct function calls with owned/Copy arguments (such as
    // `evaluate_sheet(rev_val)`), excluding tiny constructors and hookless leaf formatters.
    if component_has_hooks {
        if let Expr::Call(call) = expr {
            if !call.args.is_empty()
                && !is_trivial_constructor_call(call)
                && call
                    .args
                    .iter()
                    .all(|a| !matches!(unwrap_expr(a), Expr::Reference(_)))
            {
                return true;
            }
        }
    }

    false
}

/// Returns `true` when `node` is substantial enough to justify Case 3B dynamic slot caching
/// (custom components, event-handler elements, multi-child / nested-element subtrees, or elements
/// rendering formatted/collection expressions).
fn rsx_node_worth_dynamic_cache(node: &RsxNode, env: &BindingEnv) -> bool {
    match node {
        RsxNode::Component(_) => true,
        RsxNode::Fragment(f) => f.children.len() >= 2,
        RsxNode::Html(el) => {
            if el.attrs.iter().any(|a| matches!(a, HtmlAttr::Event { .. })) {
                return true;
            }
            if el.children.len() >= 2 {
                return true;
            }
            match el.children.as_slice() {
                [RsxChild::Node(_)] => true,
                [RsxChild::Expr(e)] => {
                    // Cache single-expr children that invoke macros/calls (e.g. `format!(...)`)
                    // or render a cached collection/element (`{todo_rows}`, `{sidebar_el}`).
                    if matches!(
                        unwrap_expr(e),
                        Expr::Macro(_) | Expr::Call(_) | Expr::MethodCall(_)
                    ) {
                        return true;
                    }
                    if let Expr::Path(p) = unwrap_expr(e) {
                        if p.qself.is_none()
                            && p.path.leading_colon.is_none()
                            && p.path.segments.len() == 1
                        {
                            let name = p.path.segments[0].ident.to_string();
                            if let Some(BindingState::Reactive {
                                known_non_dep,
                                provenance_deps,
                                ..
                            }) = env.bindings.get(&name)
                            {
                                return *known_non_dep || provenance_deps.is_some();
                            }
                        }
                    }
                    false
                }
                _ => false,
            }
        }
    }
}

/// Detects `base.collection_field.iter() / .into_iter()` when `base` has no `fallback_origin`,
/// avoiding wasted always-miss memo slots on non-`MemoDep` collection fields like `evaluation.errors`.
fn expr_iterates_unbacked_field(expr: &Expr, env: &BindingEnv) -> bool {
    match unwrap_expr(expr) {
        Expr::MethodCall(mc) => {
            if matches!(mc.method.to_string().as_str(), "iter" | "into_iter") {
                if let Expr::Field(ef) = unwrap_expr(&mc.receiver) {
                    if let Expr::Path(p) = unwrap_expr(&ef.base) {
                        if p.qself.is_none()
                            && p.path.leading_colon.is_none()
                            && p.path.segments.len() == 1
                        {
                            let base_name = p.path.segments[0].ident.to_string();
                            if env
                                .bindings
                                .get(&base_name)
                                .is_some_and(|b| b.fallback_origin().is_none())
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            expr_iterates_unbacked_field(&mc.receiver, env)
                || mc.args.iter().any(|a| expr_iterates_unbacked_field(a, env))
        }
        Expr::Block(eb) => eb.block.stmts.iter().any(|s| match s {
            Stmt::Local(l) => l
                .init
                .as_ref()
                .is_some_and(|i| expr_iterates_unbacked_field(&i.expr, env)),
            Stmt::Expr(e, _) => expr_iterates_unbacked_field(e, env),
            _ => false,
        }),
        Expr::Call(ec) => ec.args.iter().any(|a| expr_iterates_unbacked_field(a, env)),
        _ => false,
    }
}

fn is_borrowing_expr(expr: &Expr) -> bool {
    let Expr::MethodCall(mc) = unwrap_expr(expr) else {
        return false;
    };
    matches!(
        mc.method.to_string().as_str(),
        "as_str"
            | "as_ref"
            | "as_slice"
            | "as_bytes"
            | "trim"
            | "trim_start"
            | "trim_end"
            | "iter"
            | "iter_mut"
            | "chars"
            | "bytes"
            | "lines"
            | "split"
            | "get"
    )
}

fn is_nontrivial_expr(expr: &Expr) -> bool {
    match unwrap_expr(expr) {
        Expr::Block(eb) => {
            eb.block.stmts.len() >= 2 || eb.block.stmts.iter().any(stmt_is_nontrivial)
        }
        Expr::MethodCall(mc) => {
            matches!(
                mc.method.to_string().as_str(),
                "with" | "collect" | "map" | "filter" | "fold" | "iter" | "into_iter"
            ) || is_nontrivial_expr(&mc.receiver)
                || mc.args.iter().any(is_nontrivial_expr)
        }
        Expr::Call(call) => !is_trivial_constructor_call(call),
        Expr::Macro(mac) => is_rsx_macro(mac),
        Expr::ForLoop(_) | Expr::While(_) | Expr::Loop(_) => true,
        Expr::If(ei) => {
            ei.then_branch.stmts.iter().any(stmt_is_nontrivial)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| is_nontrivial_expr(e))
        }
        _ => false,
    }
}

fn stmt_is_nontrivial(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Local(l) => l.init.as_ref().is_some_and(|i| is_nontrivial_expr(&i.expr)),
        Stmt::Expr(e, _) => is_nontrivial_expr(e),
        Stmt::Macro(m) => path_ends_with(&m.mac.path, "rsx"),
        Stmt::Item(_) => false,
    }
}

fn is_trivial_constructor_call(call: &ExprCall) -> bool {
    let Expr::Path(p) = unwrap_expr(&call.func) else {
        return false;
    };
    let Some(last) = p.path.segments.last() else {
        return false;
    };
    matches!(
        last.ident.to_string().as_str(),
        "Some" | "Ok" | "Err" | "from" | "new" | "clone"
    )
}

fn method_closure_returns_ref(arg: &Expr) -> bool {
    let Expr::Closure(cl) = unwrap_expr(arg) else {
        return false;
    };
    matches!(unwrap_expr(&cl.body), Expr::Reference(_))
}

fn expr_is_use_context_get(expr: &Expr) -> bool {
    let Expr::MethodCall(mc) = unwrap_expr(expr) else {
        return false;
    };
    mc.method == "get" && direct_hook_callee_name(&mc.receiver).is_some_and(|n| n == "use_context")
}

fn is_callback_new_call(expr: &Expr) -> bool {
    let Expr::Call(call) = unwrap_expr(expr) else {
        return false;
    };
    let Expr::Path(p) = unwrap_expr(&call.func) else {
        return false;
    };
    let segs: Vec<String> = p
        .path
        .segments
        .iter()
        .map(|s| s.ident.to_string())
        .collect();
    matches!(
        segs.as_slice(),
        [a, b] if a == "Callback" && b == "new"
    ) || (segs.len() >= 2 && segs[segs.len() - 2] == "Callback" && segs[segs.len() - 1] == "new")
}

fn is_clone_call(expr: &Expr) -> bool {
    matches!(unwrap_expr(expr), Expr::MethodCall(mc) if mc.method == "clone" && mc.args.is_empty())
}

fn is_pure_constant_expr(expr: &Expr) -> bool {
    match unwrap_expr(expr) {
        Expr::Lit(_) | Expr::Path(_) => true,
        Expr::Unary(u) => is_pure_constant_expr(&u.expr),
        Expr::Binary(b) => {
            !is_assign_binop(&b.op)
                && is_pure_constant_expr(&b.left)
                && is_pure_constant_expr(&b.right)
        }
        Expr::Cast(c) => is_pure_constant_expr(&c.expr),
        Expr::Tuple(t) => t.elems.iter().all(is_pure_constant_expr),
        Expr::Array(a) => a.elems.iter().all(is_pure_constant_expr),
        Expr::Paren(p) => is_pure_constant_expr(&p.expr),
        Expr::Group(g) => is_pure_constant_expr(&g.expr),
        _ => false,
    }
}

fn is_simple_ident_or_tuple_pat(pat: &Pat) -> bool {
    match pat {
        Pat::Type(pt) => is_simple_ident_or_tuple_pat(&pt.pat),
        Pat::Ident(pi) => pi.by_ref.is_none() && pi.subpat.is_none(),
        Pat::Tuple(pt) => {
            !pt.elems.is_empty()
                && pt.elems.iter().all(
                    |e| matches!(e, Pat::Ident(pi) if pi.by_ref.is_none() && pi.subpat.is_none()),
                )
        }
        _ => false,
    }
}

fn extract_pat_type(pat: &Pat) -> Option<&Type> {
    if let Pat::Type(pt) = pat {
        Some(pt.ty.as_ref())
    } else {
        None
    }
}

fn extract_tuple2_idents(pat: &Pat) -> Option<(Ident, Ident)> {
    let inner = match pat {
        Pat::Type(pt) => pt.pat.as_ref(),
        other => other,
    };
    let Pat::Tuple(tup) = inner else {
        return None;
    };
    if tup.elems.len() != 2 {
        return None;
    }
    let (Pat::Ident(a), Pat::Ident(b)) = (&tup.elems[0], &tup.elems[1]) else {
        return None;
    };
    Some((a.ident.clone(), b.ident.clone()))
}

// ---------------------------------------------------------------------------------------------
// Early-return, diverging-tail, hook, impurity, and move-analysis walkers
// ---------------------------------------------------------------------------------------------

pub(crate) fn is_diverging_tail(stmts: &[Stmt]) -> bool {
    let Some(last) = stmts.last() else {
        return false;
    };
    let path = match last {
        Stmt::Expr(Expr::Macro(m), _) => &m.mac.path,
        Stmt::Macro(m) => &m.mac.path,
        _ => return false,
    };
    ["todo", "unimplemented", "panic", "unreachable"]
        .iter()
        .any(|name| path_ends_with(path, name))
}

pub(crate) fn contains_early_return(block: &Block) -> bool {
    block.stmts.iter().any(stmt_has_early_return)
}

fn stmt_has_early_return(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Local(l) => l.init.as_ref().is_some_and(|init| {
            expr_has_early_return(&init.expr)
                || init
                    .diverge
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_early_return(e))
        }),
        Stmt::Expr(e, _) => expr_has_early_return(e),
        Stmt::Item(_) | Stmt::Macro(_) => false,
    }
}

fn expr_has_early_return(expr: &Expr) -> bool {
    match expr {
        Expr::Return(_) => true,
        // Closures have their own return target.
        Expr::Closure(_) => false,
        Expr::Block(eb) => contains_early_return(&eb.block),
        Expr::If(ei) => {
            expr_has_early_return(&ei.cond)
                || contains_early_return(&ei.then_branch)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_early_return(e))
        }
        Expr::Match(em) => {
            expr_has_early_return(&em.expr)
                || em.arms.iter().any(|arm| {
                    arm.guard
                        .as_ref()
                        .is_some_and(|(_, g)| expr_has_early_return(g))
                        || expr_has_early_return(&arm.body)
                })
        }
        Expr::Loop(el) => contains_early_return(&el.body),
        Expr::While(ew) => expr_has_early_return(&ew.cond) || contains_early_return(&ew.body),
        Expr::ForLoop(ef) => expr_has_early_return(&ef.expr) || contains_early_return(&ef.body),
        Expr::Call(ec) => {
            expr_has_early_return(&ec.func) || ec.args.iter().any(expr_has_early_return)
        }
        Expr::MethodCall(mc) => {
            expr_has_early_return(&mc.receiver) || mc.args.iter().any(expr_has_early_return)
        }
        Expr::Binary(eb) => expr_has_early_return(&eb.left) || expr_has_early_return(&eb.right),
        Expr::Unary(eu) => expr_has_early_return(&eu.expr),
        Expr::Paren(ep) => expr_has_early_return(&ep.expr),
        Expr::Group(eg) => expr_has_early_return(&eg.expr),
        Expr::Tuple(et) => et.elems.iter().any(expr_has_early_return),
        Expr::Array(ea) => ea.elems.iter().any(expr_has_early_return),
        Expr::Assign(ea) => expr_has_early_return(&ea.left) || expr_has_early_return(&ea.right),
        Expr::Let(el) => expr_has_early_return(&el.expr),
        _ => false,
    }
}

pub(crate) fn block_has_hook(block: &Block) -> bool {
    block.stmts.iter().any(stmt_has_hook)
}

fn stmt_has_hook(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Local(l) => l.init.as_ref().is_some_and(|init| {
            expr_has_hook(&init.expr)
                || init.diverge.as_ref().is_some_and(|(_, e)| expr_has_hook(e))
        }),
        Stmt::Expr(e, _) => expr_has_hook(e),
        Stmt::Item(_) | Stmt::Macro(_) => false,
    }
}

fn direct_hook_callee_name(expr: &Expr) -> Option<String> {
    let Expr::Call(call) = unwrap_expr(expr) else {
        return None;
    };
    let Expr::Path(p) = unwrap_expr(&call.func) else {
        return None;
    };
    let last = p.path.segments.last()?.ident.to_string();
    if last.starts_with("use_") {
        Some(last)
    } else {
        None
    }
}

fn expr_has_hook(expr: &Expr) -> bool {
    if direct_hook_callee_name(expr).is_some() {
        return true;
    }
    match expr {
        Expr::Call(ec) => expr_has_hook(&ec.func) || ec.args.iter().any(expr_has_hook),
        Expr::MethodCall(mc) => expr_has_hook(&mc.receiver) || mc.args.iter().any(expr_has_hook),
        Expr::Block(eb) => block_has_hook(&eb.block),
        Expr::If(ei) => {
            expr_has_hook(&ei.cond)
                || block_has_hook(&ei.then_branch)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_has_hook(e))
        }
        Expr::Match(em) => {
            expr_has_hook(&em.expr)
                || em.arms.iter().any(|arm| {
                    arm.guard.as_ref().is_some_and(|(_, g)| expr_has_hook(g))
                        || expr_has_hook(&arm.body)
                })
        }
        Expr::Closure(cl) => expr_has_hook(&cl.body),
        Expr::Tuple(et) => et.elems.iter().any(expr_has_hook),
        Expr::Array(ea) => ea.elems.iter().any(expr_has_hook),
        Expr::Binary(eb) => expr_has_hook(&eb.left) || expr_has_hook(&eb.right),
        Expr::Unary(eu) => expr_has_hook(&eu.expr),
        Expr::Paren(ep) => expr_has_hook(&ep.expr),
        Expr::Group(eg) => expr_has_hook(&eg.expr),
        Expr::Reference(er) => expr_has_hook(&er.expr),
        Expr::Field(ef) => expr_has_hook(&ef.base),
        Expr::Index(ei) => expr_has_hook(&ei.expr) || expr_has_hook(&ei.index),
        Expr::Cast(ec) => expr_has_hook(&ec.expr),
        Expr::Let(el) => expr_has_hook(&el.expr),
        Expr::Assign(ea) => expr_has_hook(&ea.left) || expr_has_hook(&ea.right),
        Expr::ForLoop(ef) => expr_has_hook(&ef.expr) || block_has_hook(&ef.body),
        Expr::While(ew) => expr_has_hook(&ew.cond) || block_has_hook(&ew.body),
        Expr::Loop(el) => block_has_hook(&el.body),
        Expr::Struct(es) => {
            es.fields.iter().any(|f| expr_has_hook(&f.expr))
                || es.rest.as_ref().is_some_and(|r| expr_has_hook(r))
        }
        _ => false,
    }
}

fn stmt_has_cfg(stmt: &Stmt) -> bool {
    let attrs = match stmt {
        Stmt::Local(l) => &l.attrs,
        Stmt::Expr(e, _) => expr_attrs(e),
        Stmt::Macro(m) => &m.attrs,
        Stmt::Item(_) => return false,
    };
    attrs
        .iter()
        .any(|a| a.path().is_ident("cfg") || a.path().is_ident("cfg_attr"))
}

fn expr_attrs(expr: &Expr) -> &[syn::Attribute] {
    match expr {
        Expr::Block(e) => &e.attrs,
        Expr::Call(e) => &e.attrs,
        Expr::MethodCall(e) => &e.attrs,
        Expr::Macro(e) => &e.attrs,
        Expr::If(e) => &e.attrs,
        Expr::Match(e) => &e.attrs,
        _ => &[],
    }
}

fn stmt_has_render_side_effect(stmt: &Stmt, env: &BindingEnv) -> bool {
    match stmt {
        Stmt::Local(l) => l
            .init
            .as_ref()
            .is_some_and(|i| expr_is_impure(&i.expr, env, false)),
        Stmt::Expr(e, Some(_)) => expr_is_impure(e, env, false) || matches!(e, Expr::Call(_)),
        Stmt::Expr(e, None) => expr_is_impure(e, env, false),
        Stmt::Macro(m) => {
            path_ends_with(&m.mac.path, "js") || path_ends_with(&m.mac.path, "js_raw")
        }
        Stmt::Item(_) => false,
    }
}

fn expr_is_impure(expr: &Expr, env: &BindingEnv, deferred_closure: bool) -> bool {
    let mut local_muts = HashSet::new();
    expr_is_impure_inner(expr, env, &mut local_muts, deferred_closure)
}

fn expr_is_impure_inner(
    expr: &Expr,
    env: &BindingEnv,
    local_muts: &mut HashSet<String>,
    deferred: bool,
) -> bool {
    if direct_hook_callee_name(expr).is_some() {
        return true;
    }
    match expr {
        Expr::Macro(mac) => {
            if path_ends_with(&mac.mac.path, "js") || path_ends_with(&mac.mac.path, "js_raw") {
                return true;
            }
            if is_rsx_macro(mac) {
                if let Ok(node) = rsx::parse_rsx_tokens(mac.mac.tokens.clone()) {
                    return rsx_node_is_impure(&node, env);
                }
            }
            false
        }
        Expr::Path(p) => {
            if p.qself.is_none() && p.path.leading_colon.is_none() && p.path.segments.len() == 1 {
                let name = p.path.segments[0].ident.to_string();
                if env
                    .bindings
                    .get(&name)
                    .is_some_and(|b| matches!(b, BindingState::ImpureRef))
                {
                    return true;
                }
            }
            false
        }
        Expr::Assign(ea) => {
            (!deferred && !expr_targets_only_local_mut(&ea.left, local_muts))
                || expr_is_impure_inner(&ea.left, env, local_muts, deferred)
                || expr_is_impure_inner(&ea.right, env, local_muts, deferred)
        }
        Expr::Binary(eb) => {
            (!deferred
                && is_assign_binop(&eb.op)
                && !expr_targets_only_local_mut(&eb.left, local_muts))
                || expr_is_impure_inner(&eb.left, env, local_muts, deferred)
                || expr_is_impure_inner(&eb.right, env, local_muts, deferred)
        }
        Expr::Reference(er) => {
            (!deferred
                && er.mutability.is_some()
                && !expr_targets_only_local_mut(&er.expr, local_muts))
                || expr_is_impure_inner(&er.expr, env, local_muts, deferred)
        }
        Expr::MethodCall(mc) => {
            let mname = mc.method.to_string();
            let mutating_method = matches!(
                mname.as_str(),
                "with_mut"
                    | "set"
                    | "update"
                    | "replace"
                    | "emit"
                    | "push"
                    | "pop"
                    | "insert"
                    | "remove"
                    | "clear"
                    | "sort"
                    | "sort_by"
                    | "sort_unstable"
                    | "extend"
                    | "retain"
                    | "append"
                    | "swap"
                    | "reverse"
                    | "truncate"
                    | "drain"
                    | "push_str"
                    | "prevent_default"
                    | "stop_propagation"
                    | "call0"
                    | "call1"
                    | "call2"
                    | "call3"
                    | "call4"
            );
            if !deferred
                && mutating_method
                && !expr_targets_only_local_mut(&mc.receiver, local_muts)
            {
                return true;
            }
            expr_is_impure_inner(&mc.receiver, env, local_muts, deferred)
                || mc
                    .args
                    .iter()
                    .any(|a| expr_is_impure_inner(a, env, local_muts, deferred))
        }
        Expr::Call(ec) => {
            let arg_deferred = deferred || is_callback_new_call(expr);
            expr_is_impure_inner(&ec.func, env, local_muts, deferred)
                || ec
                    .args
                    .iter()
                    .any(|a| expr_is_impure_inner(a, env, local_muts, arg_deferred))
        }
        Expr::Closure(cl) => {
            let mut sub_muts = local_muts.clone();
            for pat in &cl.inputs {
                let mut ids = Vec::new();
                collect_pat_idents(pat, &mut ids);
                for (id, is_mut) in ids {
                    if is_mut {
                        sub_muts.insert(id.to_string());
                    }
                }
            }
            expr_is_impure_inner(&cl.body, env, &mut sub_muts, deferred)
        }
        Expr::Block(eb) => block_is_impure(&eb.block, env, local_muts, deferred),
        Expr::If(ei) => {
            expr_is_impure_inner(&ei.cond, env, local_muts, deferred)
                || block_is_impure(&ei.then_branch, env, local_muts, deferred)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_is_impure_inner(e, env, local_muts, deferred))
        }
        Expr::Match(em) => {
            expr_is_impure_inner(&em.expr, env, local_muts, deferred)
                || em.arms.iter().any(|arm| {
                    arm.guard
                        .as_ref()
                        .is_some_and(|(_, g)| expr_is_impure_inner(g, env, local_muts, deferred))
                        || expr_is_impure_inner(&arm.body, env, local_muts, deferred)
                })
        }
        Expr::ForLoop(ef) => {
            expr_is_impure_inner(&ef.expr, env, local_muts, deferred)
                || block_is_impure(&ef.body, env, local_muts, deferred)
        }
        Expr::While(ew) => {
            expr_is_impure_inner(&ew.cond, env, local_muts, deferred)
                || block_is_impure(&ew.body, env, local_muts, deferred)
        }
        Expr::Loop(el) => block_is_impure(&el.body, env, local_muts, deferred),
        Expr::Tuple(et) => et
            .elems
            .iter()
            .any(|e| expr_is_impure_inner(e, env, local_muts, deferred)),
        Expr::Array(ea) => ea
            .elems
            .iter()
            .any(|e| expr_is_impure_inner(e, env, local_muts, deferred)),
        Expr::Unary(eu) => expr_is_impure_inner(&eu.expr, env, local_muts, deferred),
        Expr::Paren(ep) => expr_is_impure_inner(&ep.expr, env, local_muts, deferred),
        Expr::Group(eg) => expr_is_impure_inner(&eg.expr, env, local_muts, deferred),
        Expr::Field(ef) => expr_is_impure_inner(&ef.base, env, local_muts, deferred),
        Expr::Index(ei) => {
            expr_is_impure_inner(&ei.expr, env, local_muts, deferred)
                || expr_is_impure_inner(&ei.index, env, local_muts, deferred)
        }
        Expr::Cast(ec) => expr_is_impure_inner(&ec.expr, env, local_muts, deferred),
        Expr::Let(el) => expr_is_impure_inner(&el.expr, env, local_muts, deferred),
        Expr::Struct(es) => {
            es.fields
                .iter()
                .any(|f| expr_is_impure_inner(&f.expr, env, local_muts, deferred))
                || es
                    .rest
                    .as_ref()
                    .is_some_and(|r| expr_is_impure_inner(r, env, local_muts, deferred))
        }
        _ => false,
    }
}

fn block_is_impure(
    block: &Block,
    env: &BindingEnv,
    outer_muts: &HashSet<String>,
    deferred: bool,
) -> bool {
    let mut local_muts = outer_muts.clone();
    for stmt in &block.stmts {
        match stmt {
            Stmt::Local(l) => {
                if let Some(init) = &l.init {
                    if expr_is_impure_inner(&init.expr, env, &mut local_muts, deferred) {
                        return true;
                    }
                    if let Some((_, div)) = &init.diverge {
                        if expr_is_impure_inner(div, env, &mut local_muts, deferred) {
                            return true;
                        }
                    }
                }
                let mut ids = Vec::new();
                collect_pat_idents(&l.pat, &mut ids);
                for (id, is_mut) in ids {
                    if is_mut {
                        local_muts.insert(id.to_string());
                    }
                }
            }
            Stmt::Expr(e, _) => {
                if expr_is_impure_inner(e, env, &mut local_muts, deferred) {
                    return true;
                }
            }
            Stmt::Macro(m) => {
                if path_ends_with(&m.mac.path, "js") || path_ends_with(&m.mac.path, "js_raw") {
                    return true;
                }
            }
            Stmt::Item(_) => {}
        }
    }
    false
}

fn rsx_node_is_impure(node: &RsxNode, env: &BindingEnv) -> bool {
    match node {
        RsxNode::Html(HtmlElement {
            attrs,
            key,
            children,
            ..
        }) => {
            key.as_ref().is_some_and(|k| match k {
                KeyValue::Expr(e) => expr_is_impure(e, env, false),
                KeyValue::Lit(_) => false,
            }) || attrs.iter().any(|attr| match attr {
                HtmlAttr::Prop {
                    value: AttrValue::Expr(e),
                    ..
                } => expr_is_impure(e, env, false),
                HtmlAttr::Prop { .. } => false,
                HtmlAttr::Event { handler, .. } => expr_is_impure(handler, env, true),
            }) || children.iter().any(|c| rsx_child_is_impure(c, env))
        }
        RsxNode::Component(ComponentElement {
            props,
            key,
            children,
            ..
        }) => {
            key.as_ref().is_some_and(|k| match k {
                KeyValue::Expr(e) => expr_is_impure(e, env, false),
                KeyValue::Lit(_) => false,
            }) || props.iter().any(|p| match &p.value {
                AttrValue::Expr(e) => expr_is_impure(e, env, false),
                _ => false,
            }) || children.iter().any(|c| rsx_child_is_impure(c, env))
        }
        RsxNode::Fragment(Fragment { children }) => {
            children.iter().any(|c| rsx_child_is_impure(c, env))
        }
    }
}

fn rsx_child_is_impure(child: &RsxChild, env: &BindingEnv) -> bool {
    match child {
        RsxChild::Node(n) => rsx_node_is_impure(n, env),
        RsxChild::Expr(e) => expr_is_impure(e, env, false),
        RsxChild::Text(_) => false,
    }
}

fn expr_targets_only_local_mut(expr: &Expr, local_muts: &HashSet<String>) -> bool {
    match unwrap_expr(expr) {
        Expr::Path(p)
            if p.qself.is_none()
                && p.path.leading_colon.is_none()
                && p.path.segments.len() == 1 =>
        {
            local_muts.contains(&p.path.segments[0].ident.to_string())
        }
        Expr::Field(ef) => expr_targets_only_local_mut(&ef.base, local_muts),
        Expr::Index(ei) => expr_targets_only_local_mut(&ei.expr, local_muts),
        Expr::Unary(eu) => expr_targets_only_local_mut(&eu.expr, local_muts),
        _ => false,
    }
}

fn is_assign_binop(op: &BinOp) -> bool {
    matches!(
        op,
        BinOp::AddAssign(_)
            | BinOp::SubAssign(_)
            | BinOp::MulAssign(_)
            | BinOp::DivAssign(_)
            | BinOp::RemAssign(_)
            | BinOp::BitXorAssign(_)
            | BinOp::BitAndAssign(_)
            | BinOp::BitOrAssign(_)
            | BinOp::ShlAssign(_)
            | BinOp::ShrAssign(_)
    )
}

fn expr_contains_rsx(expr: &Expr) -> bool {
    match expr {
        Expr::Macro(m) => is_rsx_macro(m),
        Expr::Call(c) => c.args.iter().any(expr_contains_rsx),
        Expr::If(ei) => {
            ei.then_branch.stmts.iter().any(stmt_contains_rsx)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_contains_rsx(e))
        }
        Expr::Match(em) => em.arms.iter().any(|a| expr_contains_rsx(&a.body)),
        Expr::Block(eb) => eb.block.stmts.iter().any(stmt_contains_rsx),
        Expr::Paren(p) => expr_contains_rsx(&p.expr),
        Expr::Group(g) => expr_contains_rsx(&g.expr),
        _ => false,
    }
}

fn stmt_contains_rsx(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Local(l) => l.init.as_ref().is_some_and(|i| expr_contains_rsx(&i.expr)),
        Stmt::Expr(e, _) => expr_contains_rsx(e),
        Stmt::Macro(m) => path_ends_with(&m.mac.path, "rsx"),
        Stmt::Item(_) => false,
    }
}

/// Conservatively collects identifiers that appear in potential move positions across `stmts`
/// (anything other than `&ident` or the receiver of a known read-only method call).
fn collect_moved_idents(stmts: &[Stmt]) -> HashSet<String> {
    let mut moved = HashSet::new();
    for stmt in stmts {
        scan_moved_stmt(stmt, &mut moved);
    }
    moved
}

fn scan_moved_stmt(stmt: &Stmt, moved: &mut HashSet<String>) {
    match stmt {
        Stmt::Local(l) => {
            if let Some(init) = &l.init {
                scan_moved_expr(&init.expr, moved);
                if let Some((_, div)) = &init.diverge {
                    scan_moved_expr(div, moved);
                }
            }
        }
        Stmt::Expr(e, _) => scan_moved_expr(e, moved),
        Stmt::Item(_) | Stmt::Macro(_) => {}
    }
}

fn scan_moved_expr(expr: &Expr, moved: &mut HashSet<String>) {
    match expr {
        Expr::Path(p)
            if p.qself.is_none()
                && p.path.leading_colon.is_none()
                && p.path.segments.len() == 1 =>
        {
            moved.insert(p.path.segments[0].ident.to_string());
        }
        Expr::Reference(er) => {
            // `&x` borrows `x` without moving it.
            if !is_bare_ident_expr(&er.expr) {
                scan_moved_expr(&er.expr, moved);
            }
        }
        Expr::MethodCall(mc) => {
            let borrowing_method = matches!(
                mc.method.to_string().as_str(),
                "get" | "with" | "clone" | "len" | "is_empty" | "as_str" | "iter" | "trim"
            );
            if !(borrowing_method && is_bare_ident_expr(&mc.receiver)) {
                scan_moved_expr(&mc.receiver, moved);
            }
            for arg in &mc.args {
                scan_moved_expr(arg, moved);
            }
        }
        Expr::Field(ef) => {
            if !is_bare_ident_expr(&ef.base) {
                scan_moved_expr(&ef.base, moved);
            }
        }
        Expr::Call(ec) => {
            scan_moved_expr(&ec.func, moved);
            for arg in &ec.args {
                scan_moved_expr(arg, moved);
            }
        }
        Expr::Block(eb) => {
            for s in &eb.block.stmts {
                scan_moved_stmt(s, moved);
            }
        }
        Expr::If(ei) => {
            scan_moved_expr(&ei.cond, moved);
            for s in &ei.then_branch.stmts {
                scan_moved_stmt(s, moved);
            }
            if let Some((_, e)) = &ei.else_branch {
                scan_moved_expr(e, moved);
            }
        }
        Expr::Match(em) => {
            scan_moved_expr(&em.expr, moved);
            for arm in &em.arms {
                if let Some((_, g)) = &arm.guard {
                    scan_moved_expr(g, moved);
                }
                scan_moved_expr(&arm.body, moved);
            }
        }
        Expr::Closure(cl) => {
            // A `move |...|` closure may move any captured variable, UNLESS only read via `&`/method.
            if cl.capture.is_some() {
                scan_moved_expr(&cl.body, moved);
            }
        }
        Expr::Binary(eb) => {
            // Binary operators on Copy primitives don't move `State<T>` etc., still scan subexprs
            // except bare idents in comparisons/arithmetic.
            if !is_bare_ident_expr(&eb.left) {
                scan_moved_expr(&eb.left, moved);
            }
            if !is_bare_ident_expr(&eb.right) {
                scan_moved_expr(&eb.right, moved);
            }
        }
        Expr::Unary(eu) => {
            if !is_bare_ident_expr(&eu.expr) {
                scan_moved_expr(&eu.expr, moved);
            }
        }
        Expr::Cast(ec) => {
            if !is_bare_ident_expr(&ec.expr) {
                scan_moved_expr(&ec.expr, moved);
            }
        }
        Expr::Paren(ep) => scan_moved_expr(&ep.expr, moved),
        Expr::Group(eg) => scan_moved_expr(&eg.expr, moved),
        Expr::Tuple(et) => {
            for e in &et.elems {
                scan_moved_expr(e, moved);
            }
        }
        Expr::Array(ea) => {
            for e in &ea.elems {
                scan_moved_expr(e, moved);
            }
        }
        Expr::Struct(es) => {
            for f in &es.fields {
                scan_moved_expr(&f.expr, moved);
            }
            if let Some(r) = &es.rest {
                scan_moved_expr(r, moved);
            }
        }
        Expr::ForLoop(ef) => {
            scan_moved_expr(&ef.expr, moved);
            for s in &ef.body.stmts {
                scan_moved_stmt(s, moved);
            }
        }
        _ => {}
    }
}

fn is_bare_ident_expr(expr: &Expr) -> bool {
    matches!(
        unwrap_expr(expr),
        Expr::Path(p)
            if p.qself.is_none() && p.path.leading_colon.is_none() && p.path.segments.len() == 1
    )
}

// ---------------------------------------------------------------------------------------------
// Scope-aware free place collector (handles Rust scopes, closures, `rsx!`, and `format!("{x}")`)
// ---------------------------------------------------------------------------------------------

fn collect_free_places_expr(expr: &Expr, known: &HashSet<String>) -> Vec<DepPlace> {
    let mut col = PlaceCollector::new(known);
    col.visit_expr(expr);
    col.places
}

fn collect_free_places_rsx(node: &RsxNode, known: &HashSet<String>) -> Vec<DepPlace> {
    let mut col = PlaceCollector::new(known);
    col.visit_rsx_node(node);
    col.places
}

struct PlaceCollector<'a> {
    known: &'a HashSet<String>,
    shadowed: Vec<HashSet<String>>,
    places: Vec<DepPlace>,
}

impl<'a> PlaceCollector<'a> {
    fn new(known: &'a HashSet<String>) -> Self {
        Self {
            known,
            shadowed: Vec::new(),
            places: Vec::new(),
        }
    }

    fn is_free_local(&self, name: &str) -> bool {
        self.known.contains(name) && !self.shadowed.iter().any(|frame| frame.contains(name))
    }

    fn record_place(&mut self, place: DepPlace) {
        push_unique_place(&mut self.places, place);
    }

    fn push_pat_frame(&mut self, pat: &Pat) {
        let mut frame = HashSet::new();
        let mut ids = Vec::new();
        collect_pat_idents(pat, &mut ids);
        for (id, _) in ids {
            frame.insert(id.to_string());
        }
        self.shadowed.push(frame);
    }

    fn visit_block(&mut self, block: &Block) {
        self.shadowed.push(HashSet::new());
        for stmt in &block.stmts {
            self.visit_stmt(stmt);
        }
        self.shadowed.pop();
    }

    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Local(l) => {
                if let Some(init) = &l.init {
                    self.visit_expr(&init.expr);
                    if let Some((_, div)) = &init.diverge {
                        self.visit_expr(div);
                    }
                }
                if let Some(frame) = self.shadowed.last_mut() {
                    let mut ids = Vec::new();
                    collect_pat_idents(&l.pat, &mut ids);
                    for (id, _) in ids {
                        frame.insert(id.to_string());
                    }
                }
            }
            Stmt::Expr(e, _) => self.visit_expr(e),
            Stmt::Macro(m) => {
                if path_ends_with(&m.mac.path, "rsx") {
                    if let Ok(node) = rsx::parse_rsx_tokens(m.mac.tokens.clone()) {
                        self.visit_rsx_node(&node);
                        return;
                    }
                }
                self.visit_macro_tokens(m.mac.tokens.clone());
            }
            Stmt::Item(_) => {}
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Field(ef) => {
                if let (Expr::Path(p), Member::Named(field_ident)) =
                    (unwrap_expr(&ef.base), &ef.member)
                {
                    if p.qself.is_none()
                        && p.path.leading_colon.is_none()
                        && p.path.segments.len() == 1
                    {
                        let base_ident = &p.path.segments[0].ident;
                        if self.is_free_local(&base_ident.to_string()) {
                            self.record_place(DepPlace::Field(
                                base_ident.clone(),
                                field_ident.clone(),
                            ));
                            return;
                        }
                    }
                }
                self.visit_expr(&ef.base);
            }
            Expr::Path(p) => {
                if p.qself.is_none() && p.path.leading_colon.is_none() && p.path.segments.len() == 1
                {
                    let ident = &p.path.segments[0].ident;
                    if self.is_free_local(&ident.to_string()) {
                        self.record_place(DepPlace::Ident(ident.clone()));
                    }
                }
            }
            Expr::Closure(cl) => {
                let mut frame = HashSet::new();
                for pat in &cl.inputs {
                    let mut ids = Vec::new();
                    collect_pat_idents(pat, &mut ids);
                    for (id, _) in ids {
                        frame.insert(id.to_string());
                    }
                }
                self.shadowed.push(frame);
                self.visit_expr(&cl.body);
                self.shadowed.pop();
            }
            Expr::Block(eb) => self.visit_block(&eb.block),
            Expr::If(ei) => {
                let mut then_frame = HashSet::new();
                self.visit_cond_expr(&ei.cond, &mut then_frame);
                self.shadowed.push(then_frame);
                self.visit_block(&ei.then_branch);
                self.shadowed.pop();
                if let Some((_, else_e)) = &ei.else_branch {
                    self.visit_expr(else_e);
                }
            }
            Expr::Match(em) => {
                self.visit_expr(&em.expr);
                for arm in &em.arms {
                    self.push_pat_frame(&arm.pat);
                    if let Some((_, guard)) = &arm.guard {
                        self.visit_expr(guard);
                    }
                    self.visit_expr(&arm.body);
                    self.shadowed.pop();
                }
            }
            Expr::ForLoop(ef) => {
                self.visit_expr(&ef.expr);
                self.push_pat_frame(&ef.pat);
                self.visit_block(&ef.body);
                self.shadowed.pop();
            }
            Expr::While(ew) => {
                let mut body_frame = HashSet::new();
                self.visit_cond_expr(&ew.cond, &mut body_frame);
                self.shadowed.push(body_frame);
                self.visit_block(&ew.body);
                self.shadowed.pop();
            }
            Expr::Loop(el) => self.visit_block(&el.body),
            Expr::Call(ec) => {
                self.visit_expr(&ec.func);
                for arg in &ec.args {
                    self.visit_expr(arg);
                }
            }
            Expr::MethodCall(mc) => {
                self.visit_expr(&mc.receiver);
                for arg in &mc.args {
                    self.visit_expr(arg);
                }
            }
            Expr::Macro(mac) => {
                if is_rsx_macro(mac) {
                    if let Ok(node) = rsx::parse_rsx_tokens(mac.mac.tokens.clone()) {
                        self.visit_rsx_node(&node);
                        return;
                    }
                }
                self.visit_macro_tokens(mac.mac.tokens.clone());
            }
            Expr::Binary(eb) => {
                self.visit_expr(&eb.left);
                self.visit_expr(&eb.right);
            }
            Expr::Unary(eu) => self.visit_expr(&eu.expr),
            Expr::Reference(er) => self.visit_expr(&er.expr),
            Expr::Paren(ep) => self.visit_expr(&ep.expr),
            Expr::Group(eg) => self.visit_expr(&eg.expr),
            Expr::Cast(ec) => self.visit_expr(&ec.expr),
            Expr::Index(ei) => {
                self.visit_expr(&ei.expr);
                self.visit_expr(&ei.index);
            }
            Expr::Tuple(et) => {
                for e in &et.elems {
                    self.visit_expr(e);
                }
            }
            Expr::Array(ea) => {
                for e in &ea.elems {
                    self.visit_expr(e);
                }
            }
            Expr::Repeat(er) => {
                self.visit_expr(&er.expr);
                self.visit_expr(&er.len);
            }
            Expr::Struct(es) => {
                for f in &es.fields {
                    self.visit_expr(&f.expr);
                }
                if let Some(r) = &es.rest {
                    self.visit_expr(r);
                }
            }
            Expr::Range(er) => {
                if let Some(s) = &er.start {
                    self.visit_expr(s);
                }
                if let Some(e) = &er.end {
                    self.visit_expr(e);
                }
            }
            Expr::Assign(ea) => {
                self.visit_expr(&ea.left);
                self.visit_expr(&ea.right);
            }
            Expr::Let(el) => self.visit_expr(&el.expr),
            Expr::Try(et) => self.visit_expr(&et.expr),
            Expr::Return(er) => {
                if let Some(e) = &er.expr {
                    self.visit_expr(e);
                }
            }
            Expr::Break(eb) => {
                if let Some(e) = &eb.expr {
                    self.visit_expr(e);
                }
            }
            _ => {}
        }
    }

    fn visit_cond_expr(&mut self, cond: &Expr, bound_out: &mut HashSet<String>) {
        match unwrap_expr(cond) {
            Expr::Let(el) => {
                self.visit_expr(&el.expr);
                let mut ids = Vec::new();
                collect_pat_idents(&el.pat, &mut ids);
                for (id, _) in ids {
                    bound_out.insert(id.to_string());
                }
            }
            Expr::Binary(eb) if matches!(eb.op, BinOp::And(_)) => {
                self.visit_cond_expr(&eb.left, bound_out);
                self.shadowed.push(bound_out.clone());
                self.visit_cond_expr(&eb.right, bound_out);
                self.shadowed.pop();
            }
            other => self.visit_expr(other),
        }
    }

    fn visit_rsx_node(&mut self, node: &RsxNode) {
        match node {
            RsxNode::Html(HtmlElement {
                attrs,
                key,
                children,
                ..
            }) => {
                if let Some(KeyValue::Expr(e)) = key {
                    self.visit_expr(e);
                }
                for attr in attrs {
                    match attr {
                        HtmlAttr::Prop {
                            value: AttrValue::Expr(e),
                            ..
                        } => self.visit_expr(e),
                        HtmlAttr::Prop { .. } => {}
                        HtmlAttr::Event { handler, .. } => self.visit_expr(handler),
                    }
                }
                for child in children {
                    self.visit_rsx_child(child);
                }
            }
            RsxNode::Component(ComponentElement {
                props,
                key,
                children,
                ..
            }) => {
                if let Some(KeyValue::Expr(e)) = key {
                    self.visit_expr(e);
                }
                for prop in props {
                    if let AttrValue::Expr(e) = &prop.value {
                        self.visit_expr(e);
                    }
                }
                for child in children {
                    self.visit_rsx_child(child);
                }
            }
            RsxNode::Fragment(Fragment { children }) => {
                for child in children {
                    self.visit_rsx_child(child);
                }
            }
        }
    }

    fn visit_rsx_child(&mut self, child: &RsxChild) {
        match child {
            RsxChild::Node(n) => self.visit_rsx_node(n),
            RsxChild::Expr(e) => self.visit_expr(e),
            RsxChild::Text(_) => {}
        }
    }

    fn visit_macro_tokens(&mut self, tokens: TokenStream) {
        let trees: Vec<TokenTree> = tokens.into_iter().collect();
        let mut idx = 0;
        while idx < trees.len() {
            match &trees[idx] {
                TokenTree::Ident(id) => {
                    let name = id.to_string();
                    // Check for `ident.field` inside macro tokens (e.g. `format!("{}", row.id)`).
                    if self.is_free_local(&name) {
                        if let (Some(TokenTree::Punct(p)), Some(TokenTree::Ident(field))) =
                            (trees.get(idx + 1), trees.get(idx + 2))
                        {
                            if p.as_char() == '.'
                                && !matches!(trees.get(idx + 3), Some(TokenTree::Group(_)))
                            {
                                self.record_place(DepPlace::Field(id.clone(), field.clone()));
                                idx += 3;
                                continue;
                            }
                        }
                        self.record_place(DepPlace::Ident(id.clone()));
                    }
                }
                TokenTree::Group(g) => {
                    self.visit_macro_tokens(g.stream());
                }
                TokenTree::Literal(lit) => {
                    // Scan string literals inside macros for inline format captures (`"{x}"`, `"{x:?}"`).
                    if let Ok(lit_str) =
                        syn::parse2::<LitStr>(TokenTree::Literal(lit.clone()).into())
                    {
                        for captured in extract_format_captures(&lit_str.value()) {
                            if self.is_free_local(&captured) {
                                let ident = Ident::new(&captured, lit.span());
                                self.record_place(DepPlace::Ident(ident));
                            }
                        }
                    }
                }
                TokenTree::Punct(_) => {}
            }
            idx += 1;
        }
    }
}

/// Extracts Rust format-string capture identifiers from `"hello {name}, {count:02}"`, skipping
/// escaped `{{` and `}}`.
fn extract_format_captures(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if bytes.get(i + 1) == Some(&b'{') {
                i += 2;
                continue;
            }
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end] != b'}' && bytes[end] != b':' {
                end += 1;
            }
            if end > start && end < bytes.len() {
                let candidate = &s[start..end];
                if is_valid_rust_ident(candidate) {
                    out.push(candidate.to_owned());
                }
            }
            while i < bytes.len() && bytes[i] != b'}' {
                i += 1;
            }
        }
        i += 1;
    }
    out
}

fn is_valid_rust_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

// ---------------------------------------------------------------------------------------------
// General small AST utilities
// ---------------------------------------------------------------------------------------------

fn collect_pat_idents(pat: &Pat, out: &mut Vec<(Ident, bool)>) {
    match pat {
        Pat::Ident(pi) => {
            out.push((pi.ident.clone(), pi.mutability.is_some()));
            if let Some((_, sub)) = &pi.subpat {
                collect_pat_idents(sub, out);
            }
        }
        Pat::Type(pt) => collect_pat_idents(&pt.pat, out),
        Pat::Reference(pr) => collect_pat_idents(&pr.pat, out),
        Pat::Tuple(pt) => {
            for elem in &pt.elems {
                collect_pat_idents(elem, out);
            }
        }
        Pat::TupleStruct(pts) => {
            for elem in &pts.elems {
                collect_pat_idents(elem, out);
            }
        }
        Pat::Struct(ps) => {
            for field in &ps.fields {
                collect_pat_idents(&field.pat, out);
            }
        }
        Pat::Slice(ps) => {
            for elem in &ps.elems {
                collect_pat_idents(elem, out);
            }
        }
        Pat::Or(po) => {
            if let Some(first) = po.cases.first() {
                collect_pat_idents(first, out);
            }
        }
        Pat::Paren(pp) => collect_pat_idents(&pp.pat, out),
        _ => {}
    }
}

fn unwrap_expr(mut expr: &Expr) -> &Expr {
    loop {
        match expr {
            Expr::Group(g) => expr = &g.expr,
            Expr::Paren(p) => expr = &p.expr,
            _ => return expr,
        }
    }
}

fn unwrap_type(mut ty: &Type) -> &Type {
    loop {
        match ty {
            Type::Group(g) => ty = &g.elem,
            Type::Paren(p) => ty = &p.elem,
            _ => return ty,
        }
    }
}

fn single_type_arg(args: &PathArguments) -> Option<&Type> {
    let PathArguments::AngleBracketed(ab) = args else {
        return None;
    };
    if ab.args.len() != 1 {
        return None;
    }
    match ab.args.first() {
        Some(GenericArgument::Type(inner)) => Some(inner),
        _ => None,
    }
}

fn is_rsx_macro(mac: &ExprMacro) -> bool {
    path_ends_with(&mac.mac.path, "rsx")
}

fn path_ends_with(path: &Path, name: &str) -> bool {
    path.segments.last().is_some_and(|seg| seg.ident == name)
}

// ---------------------------------------------------------------------------------------------
// Breakthroughs #1, #2, #3 helpers: Context provider memo, static hoisting, leaf deps, KeyedCache
// ---------------------------------------------------------------------------------------------

fn rsx_node_has_component_or_event(node: &RsxNode) -> bool {
    match node {
        RsxNode::Component(_) => true,
        RsxNode::Html(el) => {
            el.attrs.iter().any(|a| matches!(a, HtmlAttr::Event { .. }))
                || el.children.iter().any(rsx_child_prevents_module_hoist)
        }
        RsxNode::Fragment(frag) => frag.children.iter().any(rsx_child_prevents_module_hoist),
    }
}

fn rsx_child_prevents_module_hoist(child: &RsxChild) -> bool {
    match child {
        RsxChild::Node(n) => rsx_node_has_component_or_event(n),
        RsxChild::Text(_) => false,
        RsxChild::Expr(e) => !is_pure_constant_expr(e),
    }
}

fn try_memoize_provider_call(
    call: &syn::ExprMethodCall,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> Option<Expr> {
    let val_arg = call.args.first()?;
    let children_arg = call.args.get(1)?;
    if expr_is_impure(val_arg, env, false) {
        return None;
    }
    let known = env.known_locals();
    let raw_places = collect_free_places_expr(val_arg, &known);
    let eff = env.resolve_effective_deps(&raw_places)?;
    if eff.places.len() > MAX_RSX_SUBTREE_DEPS {
        return None;
    }

    let recv = &call.receiver;
    if eff.places.is_empty() {
        let box_slot = alloc.alloc_value().tokens();
        return syn::parse2(quote! {{
            let __mires_slot = #box_slot;
            let __mires_ctx_val = if #cache_ident.is_sentinel(__mires_slot) {
                let __mires_bv = ::mires_react::__private::mires::HostBox::new(#val_arg).as_value();
                #cache_ident.set_value(__mires_slot, __mires_bv);
                __mires_bv
            } else {
                #cache_ident.get_value(__mires_slot)
            };
            (#recv).__mires_provider_boxed(__mires_ctx_val, #children_arg)
        }})
        .ok();
    }

    let dep_slots: Vec<DepSlotIdx> = eff.places.iter().map(|_| alloc.alloc_dep()).collect();
    let box_slot = alloc.alloc_value().tokens();
    let dep_vars: Vec<Ident> = (0..eff.places.len())
        .map(|i| format_ident!("__mires_d{i}", span = Span::mixed_site()))
        .collect();
    let probe_stmts = eff.places.iter().zip(&dep_vars).map(|(place, dv)| {
        let probe = place.to_probe_tokens(env);
        quote! { let #dv = #probe; }
    });
    let dirty_checks = dep_slots.iter().zip(&dep_vars).map(|(slot, dv)| {
        let slot_tokens = slot.tokens();
        quote! { #cache_ident.dep_key_changed(#slot_tokens, #dv) }
    });
    let store_deps = dep_slots.iter().zip(&dep_vars).map(|(slot, dv)| {
        let slot_tokens = slot.tokens();
        quote! { #cache_ident.set_dep_key(#slot_tokens, #dv); }
    });

    syn::parse2(quote! {{
        #[allow(
            unused_imports,
            reason = "autoref fallback trait for memoization"
        )]
        use ::mires_react::__private::MemoDepFallback as _;
        #(#probe_stmts)*
        let __mires_slot = #box_slot;
        let __mires_ctx_val = if #(#dirty_checks)||* {
            let __mires_bv = ::mires_react::__private::mires::HostBox::new(#val_arg).as_value();
            #(#store_deps)*
            #cache_ident.set_value(__mires_slot, __mires_bv);
            __mires_bv
        } else {
            #cache_ident.get_value(__mires_slot)
        };
        (#recv).__mires_provider_boxed(__mires_ctx_val, #children_arg)
    }})
    .ok()
}

/// Collects minimal leaf dependency places accessed from `params` across `block`.
///
/// If a parameter `p` is only accessed via 1-level field projections (`p.a`, `p.b`), returns
/// `DepPlace::Field(p, a)`, `DepPlace::Field(p, b)`; if `p` is ever used whole, collapses to
/// `DepPlace::Ident(p)`.
pub(crate) fn collect_param_leaf_deps(params: &[Ident], block: &Block) -> Vec<DepPlace> {
    let known: HashSet<String> = params
        .iter()
        .map(ToString::to_string)
        .filter(|name| !name.starts_with('_'))
        .collect();
    if known.is_empty() {
        return Vec::new();
    }
    let mut collector = PlaceCollector::new(&known);
    for stmt in &block.stmts {
        collector.visit_stmt(stmt);
    }
    collector.places
}

/// Returns `true` when `block`'s tail expression is a direct unkeyed HTML `rsx! { <tag ...> }`
/// (guaranteeing a freshly allocated React element whose `.key` can be assigned in place).
pub(crate) fn block_tail_is_fresh_unkeyed_html_rsx(block: &Block) -> bool {
    let Some(last) = block.stmts.last() else {
        return false;
    };
    let tokens = match last {
        Stmt::Expr(expr, None) => match unwrap_expr(expr) {
            Expr::Macro(mac) if is_rsx_macro(mac) => Some(mac.mac.tokens.clone()),
            _ => None,
        },
        Stmt::Macro(sm) if sm.semi_token.is_none() && path_ends_with(&sm.mac.path, "rsx") => {
            Some(sm.mac.tokens.clone())
        }
        _ => None,
    };
    let Some(tokens) = tokens else {
        return false;
    };
    matches!(
        rsx::parse_rsx_tokens(tokens),
        Ok(RsxNode::Html(HtmlElement { key: None, .. }))
    )
}

enum KeyedCacheSource<'a> {
    MemoSlot {
        alloc: &'a mut SlotAlloc,
        cache_ident: &'a Ident,
    },
    SubParams {
        count: &'a mut usize,
    },
}

/// Rewrites keyed custom-component `.map(...).collect()` lists inside `expr` to use parent-owned
/// [`KeyedCache`] slots in `cache_ident`.
fn rewrite_keyed_lists_in_expr(expr: &mut Expr, alloc: &mut SlotAlloc, cache_ident: &Ident) {
    let mut src = KeyedCacheSource::MemoSlot { alloc, cache_ident };
    rewrite_keyed_expr(expr, &mut src);
}

/// Rewrites keyed custom-component `.map(...).collect()` lists inside a flattened component's
/// `block` to use passed-in `__mires_sub0`, `__mires_sub1`, ... `KeyedCache` parameters, returning
/// the number of child caches required.
pub(crate) fn rewrite_keyed_lists_with_caches(block: &mut Block) -> usize {
    let mut count = 0usize;
    let mut src = KeyedCacheSource::SubParams { count: &mut count };
    rewrite_keyed_block(block, &mut src);
    count
}

fn rewrite_keyed_block(block: &mut Block, src: &mut KeyedCacheSource<'_>) {
    for stmt in &mut block.stmts {
        match stmt {
            Stmt::Local(l) => {
                if let Some(init) = &mut l.init {
                    rewrite_keyed_expr(&mut init.expr, src);
                    if let Some((_, div)) = &mut init.diverge {
                        rewrite_keyed_expr(div, src);
                    }
                }
            }
            Stmt::Expr(e, _) => rewrite_keyed_expr(e, src),
            Stmt::Item(_) | Stmt::Macro(_) => {}
        }
    }
}

fn is_deferred_closure_call(call: &ExprCall) -> bool {
    if is_callback_new_call(&Expr::Call(call.clone())) {
        return true;
    }
    let Expr::Path(p) = unwrap_expr(&call.func) else {
        return false;
    };
    let segs: Vec<String> = p
        .path
        .segments
        .iter()
        .map(|s| s.ident.to_string())
        .collect();
    if let Some(last) = segs.last() {
        if matches!(
            last.as_str(),
            "use_memo" | "use_effect" | "use_effect_with_cleanup" | "use_state" | "use_ref"
        ) {
            return true;
        }
    }
    segs.len() >= 2 && segs[segs.len() - 2] == "JsFn" && segs[segs.len() - 1] == "new"
}

fn rewrite_keyed_expr(expr: &mut Expr, src: &mut KeyedCacheSource<'_>) {
    // Try matching `<iter>.map(|...| ... rsx! { <Comp key={k} ... /> }).collect()`.
    if let Expr::MethodCall(collect_mc) = expr {
        if collect_mc.method == "collect" && collect_mc.args.is_empty() {
            if let Some(wrapped) = try_rewrite_keyed_collect(collect_mc, src) {
                *expr = wrapped;
                return;
            }
        }
    }

    match expr {
        Expr::Block(eb) => rewrite_keyed_block(&mut eb.block, src),
        Expr::MethodCall(mc) => {
            rewrite_keyed_expr(&mut mc.receiver, src);
            for arg in &mut mc.args {
                rewrite_keyed_expr(arg, src);
            }
        }
        Expr::Call(ec) => {
            if is_deferred_closure_call(ec) {
                return;
            }
            rewrite_keyed_expr(&mut ec.func, src);
            for arg in &mut ec.args {
                rewrite_keyed_expr(arg, src);
            }
        }
        Expr::Closure(cl) => rewrite_keyed_expr(&mut cl.body, src),
        Expr::If(ei) => {
            rewrite_keyed_expr(&mut ei.cond, src);
            rewrite_keyed_block(&mut ei.then_branch, src);
            if let Some((_, else_e)) = &mut ei.else_branch {
                rewrite_keyed_expr(else_e, src);
            }
        }
        Expr::Match(em) => {
            rewrite_keyed_expr(&mut em.expr, src);
            for arm in &mut em.arms {
                rewrite_keyed_expr(&mut arm.body, src);
            }
        }
        Expr::Paren(ep) => rewrite_keyed_expr(&mut ep.expr, src),
        Expr::Group(eg) => rewrite_keyed_expr(&mut eg.expr, src),
        Expr::Tuple(et) => {
            for e in &mut et.elems {
                rewrite_keyed_expr(e, src);
            }
        }
        _ => {}
    }
}

fn try_rewrite_keyed_collect(
    collect_mc: &mut syn::ExprMethodCall,
    src: &mut KeyedCacheSource<'_>,
) -> Option<Expr> {
    let mut recv = collect_mc.receiver.as_mut();
    loop {
        match recv {
            Expr::Paren(p) => recv = &mut p.expr,
            Expr::Group(g) => recv = &mut g.expr,
            _ => break,
        }
    }
    let Expr::MethodCall(map_mc) = recv else {
        return None;
    };
    if !matches!(map_mc.method.to_string().as_str(), "map" | "filter_map") || map_mc.args.len() != 1
    {
        return None;
    }
    let Expr::Closure(cl) = unwrap_expr_mut(&mut map_mc.args[0]) else {
        return None;
    };
    if !closure_body_has_tail_keyed_component(&cl.body) {
        return None;
    }

    let (kc_ident, kc_init) = match src {
        KeyedCacheSource::MemoSlot { alloc, cache_ident } => {
            let slot = alloc.alloc_keyed().tokens();
            let id = Ident::new("__mires_kc", Span::mixed_site());
            let init = quote! {
                let #id = ::mires_react::__private::KeyedCache::from_slot(#cache_ident, #slot);
            };
            (id, init)
        }
        KeyedCacheSource::SubParams { count } => {
            let idx = **count;
            **count += 1;
            let id = format_ident!("__mires_sub{idx}");
            (id, quote! {})
        }
    };

    let active_ident = Ident::new("__mires_active", Span::mixed_site());
    let active_ref_ident = Ident::new("__mires_active_ref", Span::mixed_site());
    rewrite_tail_keyed_component_in_expr(&mut cl.body, &active_ref_ident);
    let rewritten_collect = Expr::MethodCall(collect_mc.clone());

    syn::parse2(quote! {{
        #kc_init
        let __mires_list = {
            let #active_ident = #kc_ident.begin_list();
            let #active_ref_ident = &#active_ident;
            #rewritten_collect
        };
        __mires_list
    }})
    .ok()
}

fn unwrap_expr_mut(mut expr: &mut Expr) -> &mut Expr {
    loop {
        match expr {
            Expr::Paren(p) => expr = &mut p.expr,
            Expr::Group(g) => expr = &mut g.expr,
            _ => return expr,
        }
    }
}

fn rsx_tokens_are_keyed_component(tokens: TokenStream) -> bool {
    matches!(
        rsx::parse_rsx_tokens(tokens),
        Ok(RsxNode::Component(ComponentElement { key: Some(_), .. }))
    )
}

fn closure_body_has_tail_keyed_component(expr: &Expr) -> bool {
    match unwrap_expr(expr) {
        Expr::Macro(mac) if is_rsx_macro(mac) => {
            rsx_tokens_are_keyed_component(mac.mac.tokens.clone())
        }
        Expr::Block(eb) if eb.label.is_none() => match eb.block.stmts.last() {
            Some(Stmt::Expr(tail, None)) => closure_body_has_tail_keyed_component(tail),
            Some(Stmt::Macro(sm))
                if sm.semi_token.is_none() && path_ends_with(&sm.mac.path, "rsx") =>
            {
                rsx_tokens_are_keyed_component(sm.mac.tokens.clone())
            }
            _ => false,
        },
        Expr::Call(ec) if ec.args.len() == 1 => {
            let is_some = matches!(
                unwrap_expr(&ec.func),
                Expr::Path(p) if p.path.segments.last().is_some_and(|s| s.ident == "Some")
            );
            is_some && closure_body_has_tail_keyed_component(&ec.args[0])
        }
        _ => false,
    }
}

fn expand_keyed_component_cached(tokens: TokenStream, active_ref_ident: &Ident) -> Option<Expr> {
    let RsxNode::Component(comp) = rsx::parse_rsx_tokens(tokens).ok()? else {
        return None;
    };
    let key = comp.key.as_ref()?;
    let mut plain = PlainExpander;
    let built_props = rsx::expand_component_props(&comp, &mut plain);
    let key_expr = rsx::expand_key_val(key, &mut plain);
    let path = &comp.path;
    syn::parse2(quote! {
        #path::__mires_render_keyed_cached(#active_ref_ident, #key_expr, #built_props)
    })
    .ok()
}

fn rewrite_tail_keyed_component_in_expr(expr: &mut Expr, active_ref_ident: &Ident) {
    match unwrap_expr_mut(expr) {
        Expr::Macro(mac) if is_rsx_macro(mac) => {
            if let Some(rewritten) =
                expand_keyed_component_cached(mac.mac.tokens.clone(), active_ref_ident)
            {
                *expr = rewritten;
            }
        }
        Expr::Block(eb) if eb.label.is_none() => match eb.block.stmts.last_mut() {
            Some(Stmt::Expr(tail, None)) => {
                rewrite_tail_keyed_component_in_expr(tail, active_ref_ident)
            }
            Some(stmt @ Stmt::Macro(_)) => {
                let maybe_tokens = match stmt {
                    Stmt::Macro(sm)
                        if sm.semi_token.is_none() && path_ends_with(&sm.mac.path, "rsx") =>
                    {
                        Some(sm.mac.tokens.clone())
                    }
                    _ => None,
                };
                if let Some(tokens) = maybe_tokens {
                    if let Some(rewritten) = expand_keyed_component_cached(tokens, active_ref_ident)
                    {
                        *stmt = Stmt::Expr(rewritten, None);
                    }
                }
            }
            _ => {}
        },
        Expr::Call(ec) if ec.args.len() == 1 => {
            rewrite_tail_keyed_component_in_expr(&mut ec.args[0], active_ref_ident);
        }
        _ => {}
    }
}
