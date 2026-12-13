//! Statement-list, local-binding, whole-component, RSX-subtree, and context-provider memo transforms.

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{Block, Expr, ExprBlock, Ident, Local, Stmt, Type};

use crate::rsx::{self, NodeExpander, PlainExpander, RsxNode};

use super::bindings::{
    expr_iterates_unbacked_field, extract_pat_type, is_callback_new_call, is_pure_constant_expr,
    is_simple_ident_or_tuple_pat, is_worth_and_safe_to_memoize, register_derived_local,
    register_hook_local, register_pat_as_unknown, rsx_node_worth_dynamic_cache,
};
use super::keyed::rewrite_keyed_lists_in_expr;
use super::places::{
    collect_free_places_expr, collect_free_places_rsx, collect_pat_idents, is_rsx_macro,
    path_ends_with, rsx_node_has_component_or_event, PlaceCollector,
};
use super::purity::{
    block_has_hook, expr_has_hook, expr_is_impure, rsx_node_is_impure, stmt_has_cfg,
    stmt_has_render_side_effect,
};
use super::{
    push_unique_place, BindingEnv, BindingState, DepPlace, DepSlotIdx, FnParam, SlotAlloc,
    ValueSlotIdx, MAX_RSX_SUBTREE_DEPS,
};

pub(super) fn try_whole_component_memo(
    block_slot: &mut Box<Block>,
    params: &[FnParam<'_>],
) -> bool {
    let stmts = &block_slot.stmts;
    let leading_end = stmts
        .iter()
        .take_while(|stmt| matches!(stmt, Stmt::Expr(_, Some(_))))
        .count();

    if leading_end >= stmts.len() {
        return false;
    }

    let known: BTreeSet<String> = params.iter().map(|p| p.ident.to_string()).collect();
    let mut collector = PlaceCollector::new(&known);
    for stmt in &stmts[leading_end..] {
        collector.visit_stmt(stmt);
    }

    let used_roots: BTreeSet<String> = collector.places.iter().map(DepPlace::root_name).collect();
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

pub(super) fn transform_stmt_list(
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

pub(super) fn transform_local_stmt(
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
pub(super) fn try_fuse_local_pair(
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
    let mut tmp_set = BTreeSet::new();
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

pub(super) fn emit_memo_eval_expr(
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

pub(super) fn expand_rsx_tokens_memo(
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

pub(super) fn transform_return_expr(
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

pub(super) struct MemoRsxExpander<'a> {
    pub(super) env: &'a BindingEnv,
    pub(super) alloc: &'a mut SlotAlloc,
    pub(super) cache_ident: &'a Ident,
    pub(super) inside_dynamic_cache: bool,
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
                let mut plain = PlainExpander::default();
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

pub(super) fn try_memoize_provider_call(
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
            let __mires_ctx_ref = &(#recv);
            let __mires_slot = #box_slot;
            let __mires_ctx_val = if #cache_ident.is_sentinel(__mires_slot) {
                let __mires_bv = __mires_ctx_ref.__mires_encode_provider_val(#val_arg);
                #cache_ident.set_value(__mires_slot, __mires_bv);
                __mires_bv
            } else {
                #cache_ident.get_value(__mires_slot)
            };
            __mires_ctx_ref.__mires_provider_boxed(__mires_ctx_val, #children_arg)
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
        let __mires_ctx_ref = &(#recv);
        let __mires_slot = #box_slot;
        let __mires_ctx_val = if #(#dirty_checks)||* {
            let __mires_bv = __mires_ctx_ref.__mires_encode_provider_val(#val_arg);
            #(#store_deps)*
            #cache_ident.set_value(__mires_slot, __mires_bv);
            __mires_bv
        } else {
            #cache_ident.get_value(__mires_slot)
        };
        __mires_ctx_ref.__mires_provider_boxed(__mires_ctx_val, #children_arg)
    }})
    .ok()
}
