//! Statement-list, local-binding, whole-component, branch-scoped, RSX-subtree, and
//! context-provider memo transforms.

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{Block, Expr, ExprBlock, Ident, Local, Pat, Stmt, Type};

use crate::rsx::{self, NodeExpander, PlainExpander, RsxChild, RsxFor, RsxNode};

use super::bindings::{
    extract_pat_type, is_callback_new_call, is_nontrivial_expr, is_pure_constant_expr,
    is_simple_ident_or_tuple_pat, is_worth_and_safe_to_memoize, method_closure_returns_ref,
    register_derived_local, register_hook_local, register_pat_as_unknown,
    rsx_node_worth_dynamic_cache, DerivedLocalMeta,
};
use super::keyed::{
    build_imperative_push_block_expr, expand_rsx_for_keyed, rewrite_keyed_lists_in_expr,
    try_match_imperative_push_pair, unwrap_expr_mut, HelperReturnMode, KeyedSource,
};
use super::places::{
    collect_free_places_expr, collect_free_places_rsx, collect_param_leaf_deps, collect_pat_idents,
    is_rsx_macro, is_vec_element_type, path_ends_with, rsx_node_has_component_or_event,
    unwrap_expr, unwrap_pat, PlaceCollector,
};
use super::purity::{
    block_has_hook, expr_contains_rsx, expr_has_early_return, expr_has_hook, expr_is_impure,
    rsx_node_is_impure, stmt_has_cfg, stmt_has_early_return, stmt_has_render_side_effect,
    stmts_mutate_ident,
};
use super::{
    push_unique_place, BindingEnv, BindingState, DepPlace, FnParam, SlotAlloc, MAX_RSX_SUBTREE_DEPS,
};

pub(super) enum KeyedMode<'a> {
    MemoSlot,
    SubParams(&'a mut usize),
}

impl KeyedMode<'_> {
    fn as_source<'b>(
        &'b mut self,
        alloc: &'b mut SlotAlloc,
        cache_ident: &'b Ident,
    ) -> KeyedSource<'b> {
        match self {
            Self::MemoSlot => KeyedSource::MemoSlot { alloc, cache_ident },
            Self::SubParams(count) => KeyedSource::SubParams { count },
        }
    }
}

pub(crate) struct DepCheckBundle {
    pub(crate) check_stmts: Vec<TokenStream>,
    pub(crate) dirty_exprs: Vec<TokenStream>,
    pub(crate) store_stmts: Vec<TokenStream>,
}

pub(crate) fn emit_dep_checks(
    dep_places: &[DepPlace],
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> DepCheckBundle {
    emit_dep_checks_with_offset(dep_places, env, alloc, cache_ident, 0)
}

fn emit_dep_checks_with_offset(
    dep_places: &[DepPlace],
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    index_offset: usize,
) -> DepCheckBundle {
    let mut check_stmts = Vec::with_capacity(dep_places.len());
    let mut dirty_exprs = Vec::with_capacity(dep_places.len());
    let mut store_stmts = Vec::with_capacity(dep_places.len());
    let mut seen_raw_deps: BTreeSet<String> = BTreeSet::new();
    let mut seen_prod_slots: BTreeSet<u32> = BTreeSet::new();

    for (idx, place) in dep_places.iter().enumerate() {
        let i = index_offset + idx;
        let root = place.root_name();
        let state = env.bindings.get(&root);

        // Strategy 1: O(1) raw JS export prop dep (`__mires_raw_<field>`).
        if let Some(raw_ident) = state.and_then(BindingState::raw_js_dep) {
            if !seen_raw_deps.insert(raw_ident.to_string()) {
                continue;
            }
            let slot_tokens = alloc.alloc_dep().tokens();
            let dv = format_ident!("__mires_d{i}", span = Span::mixed_site());
            check_stmts.push(quote! {
                let #dv = #cache_ident.dep_changed(#slot_tokens, #raw_ident);
            });
            dirty_exprs.push(quote! { #dv });
            store_stmts.push(quote! {
                if #dv {
                    #cache_ident.set_dep(#slot_tokens, #raw_ident);
                }
            });
            continue;
        }

        // Strategy 2: O(1) producer-slot JS identity check (`get_slot_raw(prod_slot)`).
        if let DepPlace::Ident(_) = place {
            if let Some(prod_slot) = state.and_then(BindingState::producer_slot) {
                if !seen_prod_slots.insert(prod_slot) {
                    continue;
                }
                let slot_tokens = alloc.alloc_dep().tokens();
                let pv = format_ident!("__mires_p{i}", span = Span::mixed_site());
                let dv = format_ident!("__mires_d{i}", span = Span::mixed_site());
                check_stmts.push(quote! {
                    let #pv = #cache_ident.get_slot_raw(#prod_slot);
                    let #dv = #pv.strictly_equals(::mires_react::__private::memo_sentinel())
                        || #cache_ident.dep_changed(#slot_tokens, #pv);
                });
                dirty_exprs.push(quote! { #dv });
                store_stmts.push(quote! {
                    if #dv {
                        #cache_ident.set_dep(#slot_tokens, #pv);
                    }
                });
                continue;
            }
        }

        let slot_tokens = alloc.alloc_dep().tokens();
        let place_expr = place.to_expr_tokens();
        let cv = format_ident!("__mires_c{i}", span = Span::mixed_site());

        // Strategy 3: 8-tier `memo_eq_probe` with `fallback_origin` on Untracked (`is_untracked`
        // folds statically to `true`/`false` because each tier returns a concrete zero-tag type).
        if let Some(origin) = state.and_then(BindingState::fallback_origin) {
            let dv = format_ident!("__mires_d{i}", span = Span::mixed_site());
            let fv = format_ident!("__mires_f{i}", span = Span::mixed_site());
            check_stmts.push(quote! {
                let #cv = ::mires_react::__private::memo_eq_probe(&#place_expr)
                    .check_dep(#cache_ident, #slot_tokens);
                let #dv = if #cv.is_untracked() {
                    ::mires_react::__private::memo_eq_probe(&#origin)
                        .check_dep(#cache_ident, #slot_tokens)
                        .is_dirty()
                } else {
                    #cv.is_dirty()
                };
            });
            dirty_exprs.push(quote! { #dv });
            store_stmts.push(quote! {
                if #dv {
                    if #cv.is_untracked() {
                        let #fv = ::mires_react::__private::memo_eq_probe(&#origin)
                            .check_dep(#cache_ident, #slot_tokens);
                        ::mires_react::__private::memo_eq_probe(&#origin)
                            .store_dep(#cache_ident, #slot_tokens, #fv);
                    } else {
                        ::mires_react::__private::memo_eq_probe(&#place_expr)
                            .store_dep(#cache_ident, #slot_tokens, #cv);
                    }
                }
            });
            continue;
        }

        // Strategy 4: Standard 8-tier `memo_eq_probe`.
        check_stmts.push(quote! {
            let #cv = ::mires_react::__private::memo_eq_probe(&#place_expr)
                .check_dep(#cache_ident, #slot_tokens);
        });
        dirty_exprs.push(quote! { #cv.is_dirty() });
        store_stmts.push(quote! {
            if #cv.is_dirty() {
                ::mires_react::__private::memo_eq_probe(&#place_expr)
                    .store_dep(#cache_ident, #slot_tokens, #cv);
            }
        });
    }

    DepCheckBundle {
        check_stmts,
        dirty_exprs,
        store_stmts,
    }
}

pub(super) fn emit_direct_place_dep_checks(
    places: &[DepPlace],
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    index_offset: usize,
) -> DepCheckBundle {
    let mut check_stmts = Vec::with_capacity(places.len());
    let mut dirty_exprs = Vec::with_capacity(places.len());
    let mut store_stmts = Vec::with_capacity(places.len());

    for (idx, place) in places.iter().enumerate() {
        let i = index_offset + idx;
        let slot_tokens = alloc.alloc_dep().tokens();
        let place_expr = place.to_expr_tokens();
        let cv = format_ident!("__mires_c{i}", span = Span::mixed_site());
        check_stmts.push(quote! {
            let #cv = ::mires_react::__private::memo_eq_probe(&#place_expr)
                .check_dep(#cache_ident, #slot_tokens);
        });
        dirty_exprs.push(quote! { #cv.is_dirty() });
        store_stmts.push(quote! {
            if #cv.is_dirty() {
                ::mires_react::__private::memo_eq_probe(&#place_expr)
                    .store_dep(#cache_ident, #slot_tokens, #cv);
            }
        });
    }

    DepCheckBundle {
        check_stmts,
        dirty_exprs,
        store_stmts,
    }
}

// ---------------------------------------------------------------------------------------------
// Transform 1: Whole-component memo gate (composed around Transforms 2 & 3 on shared MemoCache)
// ---------------------------------------------------------------------------------------------

pub(super) fn try_wrap_whole_component_memo(
    orig_body: &[Stmt],
    transformed_body: Vec<Stmt>,
    params: &[FnParam<'_>],
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> Option<Stmt> {
    if orig_body.is_empty()
        || orig_body
            .iter()
            .any(|s| stmt_has_render_side_effect(s, env))
    {
        return None;
    }

    let param_idents: Vec<Ident> = params
        .iter()
        .filter(|p| !p.ident.to_string().starts_with('_'))
        .map(|p| p.ident.clone())
        .collect();
    let dummy_block = Block {
        brace_token: syn::token::Brace::default(),
        stmts: orig_body.to_vec(),
    };
    let leaf_places = collect_param_leaf_deps(&param_idents, &dummy_block);

    if leaf_places.is_empty() {
        let out_slot = alloc.alloc_value().0;
        return syn::parse2(quote! {{
            let __mires_slot =
                ::mires_react::__private::ValueSlot::<::mires_react::__private::Element>::new(#out_slot);
            if #cache_ident.is_sentinel(__mires_slot) {
                let __mires_el: ::mires_react::__private::Element = { #(#transformed_body)* };
                #cache_ident.set_element(__mires_slot, __mires_el);
                __mires_el
            } else {
                #cache_ident.get_element(__mires_slot)
            }
        }})
        .ok();
    }

    let bundle = emit_direct_place_dep_checks(&leaf_places, alloc, cache_ident, 0);
    let out_slot = alloc.alloc_value().tokens();
    let check_stmts = &bundle.check_stmts;
    let dirty_exprs = &bundle.dirty_exprs;
    let store_stmts = &bundle.store_stmts;

    syn::parse2(quote! {{
        #(#check_stmts)*
        if #(#dirty_exprs)||* {
            #(#store_stmts)*
            let __mires_el: ::mires_react::__private::Element = { #(#transformed_body)* };
            #cache_ident.set_element(#out_slot, __mires_el);
            __mires_el
        } else {
            #cache_ident.get_element(#out_slot)
        }
    }})
    .ok()
}

// ---------------------------------------------------------------------------------------------
// Transform 2: Stateful / inner-memo reactive statement & scope memoization
// ---------------------------------------------------------------------------------------------

pub(super) fn transform_stmt_list(
    stmts: Vec<Stmt>,
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
    is_top_level: bool,
) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    let len = stmts.len();
    let mut i = 0;

    while i < len {
        let is_last = i + 1 == len;

        if is_last && is_top_level {
            match &stmts[i] {
                Stmt::Expr(expr, None) => {
                    let mut expr_owned = expr.clone();
                    transform_return_expr(&mut expr_owned, env, alloc, cache_ident, keyed_mode);
                    out.push(Stmt::Expr(expr_owned, None));
                    i += 1;
                    continue;
                }
                Stmt::Macro(sm)
                    if sm.semi_token.is_none() && path_ends_with(&sm.mac.path, "rsx") =>
                {
                    if let Some(expanded) = expand_rsx_tokens_memo(
                        sm.mac.tokens.clone(),
                        env,
                        alloc,
                        cache_ident,
                        keyed_mode,
                    ) {
                        out.push(Stmt::Expr(expanded, None));
                        i += 1;
                        continue;
                    }
                }
                _ => {}
            }
        }

        // Recognize imperative push pairs: `let mut rows = Vec::new(); for pat in iter { rows.push(...); }`
        if !is_last
            && !stmt_has_cfg(&stmts[i])
            && !stmt_has_cfg(&stmts[i + 1])
            && !stmt_has_early_return(&stmts[i + 1])
        {
            if let Some(rewritten) = try_transform_imperative_push_pair(
                &stmts[i],
                &stmts[i + 1],
                &stmts[i + 2..],
                env,
                alloc,
                cache_ident,
                keyed_mode,
            ) {
                out.push(rewritten);
                i += 2;
                continue;
            }
        }

        // Fuse pure 2-statement chain when `a` is dead after `b`, NOT a Callback, and `deps(a)` is
        // NOT a strict subset of `deps(b)`.
        if !is_last
            && !stmt_has_cfg(&stmts[i])
            && !stmt_has_cfg(&stmts[i + 1])
            && !stmt_has_early_return(&stmts[i])
            && !stmt_has_early_return(&stmts[i + 1])
        {
            if let Some(fused) = try_fuse_local_pair(
                &stmts[i],
                &stmts[i + 1],
                &stmts[i + 2..],
                env,
                alloc,
                cache_ident,
                keyed_mode,
            ) {
                out.push(fused);
                i += 2;
                continue;
            }
        }

        let stmt = stmts[i].clone();
        match stmt {
            Stmt::Local(local) => {
                let transformed = transform_local_stmt(
                    local,
                    &stmts[i + 1..],
                    env,
                    alloc,
                    cache_ident,
                    keyed_mode,
                );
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

fn try_transform_imperative_push_pair(
    stmt0: &Stmt,
    stmt1: &Stmt,
    rest_stmts: &[Stmt],
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
) -> Option<Stmt> {
    let flows_into_rsx = {
        let Stmt::Local(loc) = stmt0 else {
            return None;
        };
        let Pat::Ident(pi) = unwrap_pat(&loc.pat) else {
            return None;
        };
        ident_flows_into_rsx_in_stmts(&pi.ident.to_string(), rest_stmts)
    };
    let matched = try_match_imperative_push_pair(stmt0, stmt1, env, flows_into_rsx)?;
    let vec_name = matched.vec_ident.to_string();
    let mutated_after = stmts_mutate_ident(rest_stmts, &vec_name);

    // Collect outer free places of `(stmt0, stmt1)` before rewriting.
    let known = env.known_locals();
    let mut raw_places = collect_free_places_expr(&matched.init_expr, &known);
    let mut col = PlaceCollector::new(&known);
    let mut shadowed = BTreeSet::new();
    shadowed.insert(vec_name);
    col.shadowed.push(shadowed);
    col.visit_expr(&Expr::ForLoop(matched.for_loop.clone()));
    for p in col.places {
        push_unique_place(&mut raw_places, p);
    }

    let mut keyed_src = keyed_mode.as_source(alloc, cache_ident);
    let block_expr = build_imperative_push_block_expr(&matched, env, &mut keyed_src)?;

    let ty_ann = extract_pat_type(&matched.local_pat);
    let outer_pat: Pat = if mutated_after {
        matched.local_pat.clone()
    } else {
        let id = &matched.vec_ident;
        let ident_pat: Pat = syn::parse_quote! { #id };
        if let Some(ty) = ty_ann {
            Pat::Type(syn::PatType {
                attrs: Vec::new(),
                pat: Box::new(ident_pat),
                colon_token: Default::default(),
                ty: Box::new(ty.clone()),
            })
        } else {
            ident_pat
        }
    };

    if !mutated_after {
        if let Some(eff) = env.resolve_effective_deps(&raw_places) {
            let should_memo = eff.root_sources.is_empty()
                || env.is_strict_subset(&eff.root_sources)
                || env.has_value_derived_dep(&eff.places)
                || env.has_expensive_export_dep(&raw_places);
            if should_memo {
                if let Some((wrapped, _out_slot)) =
                    emit_memo_eval_expr(&block_expr, ty_ann, &eff.places, env, alloc, cache_ident)
                {
                    register_derived_local(
                        &outer_pat,
                        &block_expr,
                        &raw_places,
                        env,
                        DerivedLocalMeta {
                            has_mut_pat: false,
                            memoized_deps: Some(eff.places),
                            // `Vec<Element>` outputs use `MemoEqProbe` Tier 2 element-wise `===`
                            // rather than coarse `HostBox` slot identity so keyed-list hits still
                            // bail out downstream JSX even when the list loop re-ran.
                            producer_slot: None,
                            is_value_derived: true,
                        },
                    );
                    return syn::parse2(quote! { let #outer_pat = #wrapped; }).ok();
                }
            }
        }
    }

    register_derived_local(
        &outer_pat,
        &block_expr,
        &raw_places,
        env,
        DerivedLocalMeta {
            has_mut_pat: mutated_after,
            memoized_deps: None,
            producer_slot: None,
            is_value_derived: !mutated_after,
        },
    );
    syn::parse2(quote! { let #outer_pat = #block_expr; }).ok()
}

/// Transforms a single non-list `let` statement for Direct-DOM patch bodies onto `cache_ident`,
/// preserving full derived-local memoization, in-place `Callback::new` updates, and `state.with`
/// field deps.
pub(crate) fn transform_dom_local_stmt(
    local: Local,
    rest_stmts: &[Stmt],
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> Local {
    let mut mode = KeyedMode::MemoSlot;
    transform_local_stmt_inner(local, rest_stmts, env, alloc, cache_ident, &mut mode, true)
}

fn transform_local_stmt(
    local: Local,
    rest_stmts: &[Stmt],
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
) -> Local {
    transform_local_stmt_inner(
        local,
        rest_stmts,
        env,
        alloc,
        cache_ident,
        keyed_mode,
        false,
    )
}

fn transform_local_stmt_inner(
    mut local: Local,
    rest_stmts: &[Stmt],
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
    use_event_callback: bool,
) -> Local {
    let Some(init) = local.init.as_ref() else {
        register_pat_as_unknown(&local.pat, env);
        return local;
    };

    // 1. Hook binding: NEVER memoize, but hoist capture-free `use_state(|| init)` initializers
    //    into a module-cached `StateInitThunk` so VDOM re-renders allocate zero JS closures.
    if expr_has_hook(&init.expr) {
        if !use_event_callback {
            let known = env.known_locals();
            if let Some(hoisted) = try_hoist_use_state_thunk(&init.expr, &known) {
                register_hook_local(&local.pat, &init.expr, env);
                if let Some(init_mut) = local.init.as_mut() {
                    *init_mut.expr = hoisted;
                }
                return local;
            }
        }
        register_hook_local(&local.pat, &init.expr, env);
        return local;
    }

    // 2. Collect free places before mutating `env`.
    let known = env.known_locals();
    let raw_places = collect_free_places_expr(&init.expr, &known);

    // 3. Diverge, early return, mutable pat, or complex pat: keep unconditional.
    let mut pat_idents = Vec::new();
    collect_pat_idents(&local.pat, &mut pat_idents);
    let has_mut_pat = pat_idents.iter().any(|(_, is_mut)| *is_mut);
    if init.diverge.is_some()
        || expr_has_early_return(&init.expr)
        || has_mut_pat
        || !is_simple_ident_or_tuple_pat(&local.pat)
    {
        register_derived_local(
            &local.pat,
            &init.expr,
            &raw_places,
            env,
            DerivedLocalMeta::unmemoized(has_mut_pat),
        );
        return local;
    }

    // 4. `Callback::new(closure)`: cache BOTH 0-dep (sentinel) and 1+-dep reactive callbacks.
    if let Some(wrapped_cb) = try_memoize_callback_local(
        &local,
        &pat_idents,
        &raw_places,
        env,
        alloc,
        cache_ident,
        use_event_callback,
    ) {
        if let Some(init_mut) = local.init.as_mut() {
            *init_mut.expr = wrapped_cb;
        }
        return local;
    }

    // 5. Impurity or pure constant expression.
    if expr_is_impure(&init.expr, env, false) {
        register_derived_local(
            &local.pat,
            &init.expr,
            &raw_places,
            env,
            DerivedLocalMeta::unmemoized(false),
        );
        return local;
    }

    if let Some(eff) = env.resolve_effective_deps(&raw_places) {
        if eff.root_sources.is_empty() && is_pure_constant_expr(&init.expr) {
            for (id, _) in &pat_idents {
                env.register_state(id.to_string(), BindingState::Stable { is_setter: false });
            }
            return local;
        }
    }

    let helper_mode = helper_mode_for_local(&local.pat, &pat_idents, rest_stmts);

    // 5b. `state.with(|b| body)` where `b` is only accessed through fields (`b.items`, `b.desk`):
    //     emit fine-grained field dep checks inside `.with(|b| { ... })`!
    if let Some((wrapped, out_slot)) =
        try_memoize_state_with_fields(&local, env, alloc, cache_ident, keyed_mode, helper_mode)
    {
        let is_vec_node_list = extract_pat_type(&local.pat).is_some_and(is_vec_element_type)
            || (expr_contains_rsx(&init.expr)
                && matches!(unwrap_expr(&init.expr), Expr::MethodCall(_)));
        register_derived_local(
            &local.pat,
            &init.expr,
            &raw_places,
            env,
            DerivedLocalMeta {
                has_mut_pat: false,
                memoized_deps: None,
                producer_slot: (!is_vec_node_list).then_some(out_slot),
                is_value_derived: true,
            },
        );
        if let Some(init_mut) = local.init.as_mut() {
            *init_mut.expr = wrapped;
        }
        return local;
    }

    // 5c. Branch-scoped memoization for `let x = if cond { ... } else { ... };` and `match`.
    if matches!(unwrap_expr(&init.expr), Expr::If(_) | Expr::Match(_)) {
        let mut candidate = (*init.expr).clone();
        let ty_ann = extract_pat_type(&local.pat);
        if try_memoize_branches(&mut candidate, ty_ann, env, alloc, cache_ident, keyed_mode) {
            register_derived_local(
                &local.pat,
                &init.expr,
                &raw_places,
                env,
                DerivedLocalMeta {
                    has_mut_pat: false,
                    memoized_deps: None,
                    producer_slot: None,
                    is_value_derived: true,
                },
            );
            if let Some(init_mut) = local.init.as_mut() {
                *init_mut.expr = candidate;
            }
            return local;
        }
    }

    // 6. Direct statement memoization.
    if is_worth_and_safe_to_memoize(&local, env, &raw_places) {
        if let Some(eff) = env.resolve_effective_deps(&raw_places) {
            let used_by_downstream_let = pat_idents_used_in_downstream_let(&pat_idents, rest_stmts);
            let should_memoize = (eff.root_sources.is_empty() && eff.places.is_empty())
                || (!eff.places.is_empty()
                    && (env.is_strict_subset(&eff.root_sources)
                        || env.has_value_derived_dep(&eff.places)
                        || (used_by_downstream_let && !expr_contains_rsx(&init.expr))
                        || env.has_expensive_export_dep(&raw_places)));

            if should_memoize {
                let mut inner_expr = (*init.expr).clone();
                let mut keyed_src = keyed_mode.as_source(alloc, cache_ident);
                rewrite_keyed_lists_in_expr(&mut inner_expr, env, &mut keyed_src, helper_mode);
                let ty_ann = extract_pat_type(&local.pat);
                if let Some((wrapped, out_slot)) =
                    emit_memo_eval_expr(&inner_expr, ty_ann, &eff.places, env, alloc, cache_ident)
                {
                    let is_vec_node_list = ty_ann.is_some_and(is_vec_element_type)
                        || (expr_contains_rsx(&init.expr)
                            && matches!(unwrap_expr(&init.expr), Expr::MethodCall(_)));
                    register_derived_local(
                        &local.pat,
                        &init.expr,
                        &raw_places,
                        env,
                        DerivedLocalMeta {
                            has_mut_pat: false,
                            memoized_deps: Some(eff.places),
                            producer_slot: (!is_vec_node_list).then_some(out_slot),
                            is_value_derived: true,
                        },
                    );
                    if let Some(init_mut) = local.init.as_mut() {
                        *init_mut.expr = wrapped;
                    }
                    return local;
                }
            }
        }
    }

    // 7. Descend into unmemoized `{ stmts... }` blocks to memoize subset computations inside.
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
                keyed_mode,
                false,
            ))
        } else {
            None
        }
    } else {
        None
    };

    register_derived_local(
        &local.pat,
        &init.expr,
        &raw_places,
        env,
        DerivedLocalMeta::unmemoized(false),
    );
    if let Some(inner_stmts) = descended_stmts {
        if let Some(init_mut) = local.init.as_mut() {
            if let Expr::Block(eb) = init_mut.expr.as_mut() {
                eb.block.stmts = inner_stmts;
            }
        }
    } else if let Some(init_mut) = local.init.as_mut() {
        let mut keyed_src = keyed_mode.as_source(alloc, cache_ident);
        rewrite_keyed_lists_in_expr(&mut init_mut.expr, env, &mut keyed_src, helper_mode);
    }
    local
}

fn is_mires_use_state_path(path: &syn::Path) -> bool {
    let segs: Vec<String> = path.segments.iter().map(|s| s.ident.to_string()).collect();
    match segs.as_slice() {
        [a] => a == "use_state",
        [a, b] => a == "mires_react" && b == "use_state",
        [a, b, c] => a == "mires_react" && (b == "hooks" || b == "prelude") && c == "use_state",
        _ => false,
    }
}

fn try_hoist_use_state_thunk(expr: &Expr, known: &BTreeSet<String>) -> Option<Expr> {
    let Expr::Call(ec) = unwrap_expr(expr) else {
        return None;
    };
    if ec.args.len() != 1 || !ec.attrs.is_empty() {
        return None;
    }
    let Expr::Path(ep) = unwrap_expr(&ec.func) else {
        return None;
    };
    if ep.qself.is_some() || !is_mires_use_state_path(&ep.path) {
        return None;
    }
    let turbofish = match &ep.path.segments.last()?.arguments {
        syn::PathArguments::None => quote! {},
        syn::PathArguments::AngleBracketed(ab) => quote! { #ab },
        syn::PathArguments::Parenthesized(_) => return None,
    };
    let Expr::Closure(cl) = unwrap_expr(&ec.args[0]) else {
        return None;
    };
    if !cl.inputs.is_empty()
        || cl.asyncness.is_some()
        || cl.constness.is_some()
        || cl.lifetimes.is_some()
        || !cl.attrs.is_empty()
        || expr_has_hook(&cl.body)
        || expr_has_early_return(&cl.body)
        || !collect_free_places_expr(&cl.body, known).is_empty()
    {
        return None;
    }
    syn::parse2::<Expr>(quote! {
        ::mires_react::__private::use_state_with_thunk #turbofish (
            ::mires_react::__private::mires::js_once(|| {
                ::mires_react::__private::make_state_init_thunk(#cl)
            })
        )
    })
    .ok()
}

/// Memoizes `state.with(|b| body)` inside the closure keyed on fine-grained field projections
/// (`b.field1`, `b.field2`, ...) + outer deps when `b` is never used whole.
fn try_memoize_state_with_fields(
    local: &Local,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
    helper_mode: HelperReturnMode,
) -> Option<(Expr, u32)> {
    let init = local.init.as_ref()?;
    let Expr::MethodCall(mc) = unwrap_expr(&init.expr) else {
        return None;
    };
    if mc.method != "with" || mc.args.len() != 1 || method_closure_returns_ref(&mc.args[0]) {
        return None;
    }
    let Expr::Path(recv_path) = unwrap_expr(&mc.receiver) else {
        return None;
    };
    if recv_path.qself.is_some()
        || recv_path.path.leading_colon.is_some()
        || recv_path.path.segments.len() != 1
    {
        return None;
    }
    let recv_ident = &recv_path.path.segments[0].ident;
    if !matches!(
        env.bindings.get(&recv_ident.to_string()),
        Some(BindingState::Reactive { .. })
    ) {
        return None;
    }

    let Expr::Closure(cl) = unwrap_expr(&mc.args[0]) else {
        return None;
    };
    if cl.inputs.len() != 1 {
        return None;
    }
    let param_pat = &cl.inputs[0];
    let Pat::Ident(pi) = unwrap_pat(param_pat) else {
        return None;
    };
    if pi.mutability.is_some() || pi.by_ref.is_some() || pi.subpat.is_some() {
        return None;
    }
    let param_ident = &pi.ident;
    if expr_has_hook(&cl.body)
        || expr_has_early_return(&cl.body)
        || expr_is_impure(&cl.body, env, false)
    {
        return None;
    }
    if !(is_nontrivial_expr(&cl.body) || expr_contains_rsx(&cl.body)) {
        return None;
    }

    // Collect places of `param_ident` in `cl.body`: MUST be non-empty and ONLY field/tuple projections.
    let mut param_set = BTreeSet::new();
    param_set.insert(param_ident.to_string());
    let param_places = collect_free_places_expr(&cl.body, &param_set);
    if param_places.is_empty()
        || !param_places
            .iter()
            .all(|p| matches!(p, DepPlace::Field(_, _) | DepPlace::TupleIndex(_, _)))
    {
        return None;
    }

    // Collect outer deps from `cl.body` (excluding `param_ident`).
    let mut outer_known = env.known_locals();
    outer_known.remove(&param_ident.to_string());
    let outer_raw = collect_free_places_expr(&cl.body, &outer_known);
    let outer_eff = env.resolve_effective_deps(&outer_raw)?;

    let mut body_expr = (*cl.body).clone();
    let mut inner_env = env.clone_for_child_block();
    inner_env.register_reactive_root(param_ident.to_string(), true);
    let mut keyed_src = keyed_mode.as_source(alloc, cache_ident);
    rewrite_keyed_lists_in_expr(&mut body_expr, &inner_env, &mut keyed_src, helper_mode);

    let mut field_bundle = emit_direct_place_dep_checks(&param_places, alloc, cache_ident, 0);
    let outer_bundle = emit_dep_checks_with_offset(
        &outer_eff.places,
        env,
        alloc,
        cache_ident,
        param_places.len(),
    );
    field_bundle.check_stmts.extend(outer_bundle.check_stmts);
    field_bundle.dirty_exprs.extend(outer_bundle.dirty_exprs);
    field_bundle.store_stmts.extend(outer_bundle.store_stmts);

    let out_slot = alloc.alloc_value();
    let out_slot_tok = out_slot.tokens();
    let ty_ann = extract_pat_type(&local.pat);
    let compute_binding = if let Some(ty) = ty_ann {
        quote! { let __mires_res: #ty = #body_expr; }
    } else {
        quote! { let __mires_res = #body_expr; }
    };

    let capture = &cl.capture;
    let ret_output = &cl.output;
    let check_stmts = &field_bundle.check_stmts;
    let dirty_exprs = &field_bundle.dirty_exprs;
    let store_stmts = &field_bundle.store_stmts;

    let wrapped = syn::parse2(quote! {
        #recv_ident.with(#capture |#param_pat| #ret_output {
            #(#check_stmts)*
            let __mires_dirty = #(#dirty_exprs)||*;
            if __mires_dirty {
                #(#store_stmts)*
            }
            {
                let __mires_f = || {
                    #compute_binding
                    __mires_res
                };
                ::mires_react::__private::memo_eval_probe_for(&__mires_f)
                    .eval_slot(#cache_ident, #out_slot_tok, __mires_dirty, __mires_f)
            }
        })
    })
    .ok()?;
    Some((wrapped, out_slot.0))
}

fn callback_arg_has_known_param_types(
    cb_arg: &Expr,
    cb_type_arg: Option<&Type>,
    pat: &Pat,
) -> bool {
    if cb_type_arg.is_some() || extract_pat_type(pat).is_some() {
        return true;
    }
    match unwrap_expr(cb_arg) {
        Expr::Closure(cl) => cl.inputs.iter().all(|p| matches!(p, Pat::Type(_))),
        _ => true,
    }
}

fn try_memoize_callback_local(
    local: &Local,
    pat_idents: &[(Ident, bool)],
    raw_places: &[DepPlace],
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    use_event_callback: bool,
) -> Option<Expr> {
    let pat = &local.pat;
    let init_expr = local.init.as_ref()?.expr.as_ref();
    if !is_callback_new_call(init_expr)
        || pat_idents.len() != 1
        || expr_is_impure(init_expr, env, true)
    {
        return None;
    }
    let Expr::Call(call) = unwrap_expr(init_expr) else {
        return None;
    };
    if call.args.len() != 1 {
        return None;
    }
    let cb_type_arg: Option<&Type> = if let Expr::Path(p) = unwrap_expr(&call.func) {
        p.path.segments.iter().rev().nth(1).and_then(|seg| {
            if let syn::PathArguments::AngleBracketed(ab) = &seg.arguments {
                ab.args.iter().find_map(|a| match a {
                    syn::GenericArgument::Type(t) => Some(t),
                    _ => None,
                })
            } else {
                None
            }
        })
    } else {
        None
    };
    let eff = env.resolve_effective_deps(raw_places)?;
    let cb_arg = &call.args[0];

    let slot_tokens_for = |slot_idx: u32| -> TokenStream {
        if let Some(t) = cb_type_arg {
            quote! {
                ::mires_react::__private::ValueSlot::<::mires_react::__private::Callback<#t>>::new(#slot_idx)
            }
        } else {
            quote! { ::mires_react::__private::ValueSlot::new(#slot_idx) }
        }
    };

    if eff.root_sources.is_empty() && eff.places.is_empty() {
        let slot = alloc.alloc_value();
        let slot_tok = slot_tokens_for(slot.0);
        let wrapped = syn::parse2::<Expr>(quote! {{
            let __mires_slot = #slot_tok;
            if #cache_ident.is_sentinel(__mires_slot) {
                let __mires_cb = ::mires_react::__private::Callback::new(#cb_arg);
                #cache_ident.set_callback(__mires_slot, &__mires_cb);
                __mires_cb
            } else {
                #cache_ident.get_callback(__mires_slot)
            }
        }})
        .ok()?;
        env.register_state(
            pat_idents[0].0.to_string(),
            BindingState::Stable { is_setter: false },
        );
        return Some(wrapped);
    }

    if eff.places.is_empty() {
        return None;
    }
    let bundle = emit_dep_checks(&eff.places, env, alloc, cache_ident);
    let slot = alloc.alloc_value();
    let slot_tok = slot_tokens_for(slot.0);
    let check_stmts = &bundle.check_stmts;
    let dirty_exprs = &bundle.dirty_exprs;
    let store_stmts = &bundle.store_stmts;
    let wrapped =
        if use_event_callback && callback_arg_has_known_param_types(cb_arg, cb_type_arg, pat) {
            syn::parse2::<Expr>(quote! {{
                #(#check_stmts)*
                let __mires_dirty = #(#dirty_exprs)||*;
                if __mires_dirty {
                    #(#store_stmts)*
                }
                #cache_ident.eval_event_callback(#slot_tok, __mires_dirty, || #cb_arg)
            }})
            .ok()?
        } else {
            syn::parse2::<Expr>(quote! {{
                #(#check_stmts)*
                let __mires_dirty = #(#dirty_exprs)||*;
                let __mires_slot = #slot_tok;
                if __mires_dirty {
                    #(#store_stmts)*
                    let __mires_cb = ::mires_react::__private::Callback::new(#cb_arg);
                    #cache_ident.set_callback(__mires_slot, &__mires_cb);
                    __mires_cb
                } else {
                    #cache_ident.get_callback(__mires_slot)
                }
            }})
            .ok()?
        };
    register_derived_local(
        pat,
        init_expr,
        raw_places,
        env,
        DerivedLocalMeta {
            has_mut_pat: false,
            memoized_deps: Some(eff.places),
            producer_slot: Some(slot.0),
            is_value_derived: true,
        },
    );
    Some(wrapped)
}

/// Branch-scoped memoization for `if`/`match` expressions whose arms have strictly fewer deps
/// than the whole expression (including 0-dep arms).
fn try_memoize_branches(
    expr: &mut Expr,
    ty_ann: Option<&Type>,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
) -> bool {
    if expr_has_hook(expr) || expr_has_early_return(expr) || expr_is_impure(expr, env, false) {
        return false;
    }
    let known = env.known_locals();
    let whole_raw = collect_free_places_expr(expr, &known);
    let Some(whole_eff) = env.resolve_effective_deps(&whole_raw) else {
        return false;
    };
    let whole_roots_len = whole_eff.root_sources.len();
    let whole_places_len = whole_eff.places.len();
    if whole_roots_len == 0 && whole_places_len == 0 {
        return false;
    }

    match unwrap_expr_mut(expr) {
        Expr::If(ei) if ei.else_branch.is_some() => memoize_if_branches(
            ei,
            ty_ann,
            whole_roots_len,
            whole_places_len,
            env,
            alloc,
            cache_ident,
            keyed_mode,
        ),
        Expr::Match(em) => {
            let mut changed = false;
            for arm in &mut em.arms {
                let mut pat_ids = Vec::new();
                collect_pat_idents(&arm.pat, &mut pat_ids);
                let pat_set: BTreeSet<String> =
                    pat_ids.into_iter().map(|(id, _)| id.to_string()).collect();
                if !pat_set.is_empty() && !collect_free_places_expr(&arm.body, &pat_set).is_empty()
                {
                    continue;
                }
                if memoize_single_branch_expr(
                    &mut arm.body,
                    ty_ann,
                    whole_roots_len,
                    whole_places_len,
                    env,
                    alloc,
                    cache_ident,
                    keyed_mode,
                ) {
                    changed = true;
                }
            }
            changed
        }
        _ => false,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "branch memoizer threads whole-expr dep bounds alongside env and allocator"
)]
fn memoize_if_branches(
    ei: &mut syn::ExprIf,
    ty_ann: Option<&Type>,
    whole_roots_len: usize,
    whole_places_len: usize,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
) -> bool {
    let mut changed = false;

    // `then` branch (skip if `if let` binds a pattern variable used inside `then_branch`).
    let mut cond_bound = BTreeSet::new();
    collect_cond_let_idents(&ei.cond, &mut cond_bound);
    let then_uses_cond_bound = if cond_bound.is_empty() {
        false
    } else {
        let mut col = PlaceCollector::new(&cond_bound);
        for s in &ei.then_branch.stmts {
            col.visit_stmt(s);
        }
        !col.places.is_empty()
    };
    if !then_uses_cond_bound
        && memoize_single_branch_block(
            &mut ei.then_branch,
            ty_ann,
            whole_roots_len,
            whole_places_len,
            env,
            alloc,
            cache_ident,
            keyed_mode,
        )
    {
        changed = true;
    }

    // `else` or `else if` branch.
    if let Some((_, else_expr)) = &mut ei.else_branch {
        match unwrap_expr_mut(else_expr) {
            Expr::If(nested) if nested.else_branch.is_some() => {
                if memoize_if_branches(
                    nested,
                    ty_ann,
                    whole_roots_len,
                    whole_places_len,
                    env,
                    alloc,
                    cache_ident,
                    keyed_mode,
                ) {
                    changed = true;
                }
            }
            Expr::Block(eb) if eb.label.is_none() => {
                if memoize_single_branch_block(
                    &mut eb.block,
                    ty_ann,
                    whole_roots_len,
                    whole_places_len,
                    env,
                    alloc,
                    cache_ident,
                    keyed_mode,
                ) {
                    changed = true;
                }
            }
            other => {
                if memoize_single_branch_expr(
                    other,
                    ty_ann,
                    whole_roots_len,
                    whole_places_len,
                    env,
                    alloc,
                    cache_ident,
                    keyed_mode,
                ) {
                    changed = true;
                }
            }
        }
    }

    changed
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-branch block memoizer threads whole-expr dep bounds alongside env and allocator"
)]
fn memoize_single_branch_block(
    block: &mut Block,
    ty_ann: Option<&Type>,
    whole_roots_len: usize,
    whole_places_len: usize,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
) -> bool {
    // Fast path for a single `rsx! { ... }` branch (including `Stmt::Macro`!).
    if block.stmts.len() == 1 {
        let maybe_tokens = match &block.stmts[0] {
            Stmt::Expr(e, None) => match unwrap_expr(e) {
                Expr::Macro(mac) if is_rsx_macro(mac) => Some(mac.mac.tokens.clone()),
                _ => None,
            },
            Stmt::Macro(sm) if sm.semi_token.is_none() && path_ends_with(&sm.mac.path, "rsx") => {
                Some(sm.mac.tokens.clone())
            }
            _ => None,
        };
        if let Some(tokens) = maybe_tokens {
            if let Ok(node) = rsx::parse_rsx_tokens(tokens.clone()) {
                let known = env.known_locals();
                let raw = collect_free_places_rsx(&node, &known);
                if let Some(eff) = env.resolve_effective_deps(&raw) {
                    if eff.root_sources.is_empty() && eff.places.is_empty() {
                        if let Some(expanded) =
                            expand_rsx_tokens_memo(tokens, env, alloc, cache_ident, keyed_mode)
                        {
                            block.stmts = vec![Stmt::Expr(expanded, None)];
                            return true;
                        }
                    }
                }
            }
        }
    }

    let mut expr = Expr::Block(ExprBlock {
        attrs: Vec::new(),
        label: None,
        block: block.clone(),
    });
    if memoize_single_branch_expr(
        &mut expr,
        ty_ann,
        whole_roots_len,
        whole_places_len,
        env,
        alloc,
        cache_ident,
        keyed_mode,
    ) {
        block.stmts = vec![Stmt::Expr(expr, None)];
        true
    } else {
        false
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-branch expr memoizer threads whole-expr dep bounds alongside env and allocator"
)]
fn memoize_single_branch_expr(
    expr: &mut Expr,
    ty_ann: Option<&Type>,
    whole_roots_len: usize,
    whole_places_len: usize,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
) -> bool {
    if !(expr_contains_rsx(expr) || is_nontrivial_expr(expr)) {
        return false;
    }
    if expr_has_hook(expr) || expr_has_early_return(expr) || expr_is_impure(expr, env, false) {
        return false;
    }
    let known = env.known_locals();
    let raw = collect_free_places_expr(expr, &known);
    let Some(eff) = env.resolve_effective_deps(&raw) else {
        return false;
    };
    let is_strictly_smaller = (eff.root_sources.is_empty() && eff.places.is_empty())
        || eff.root_sources.len() < whole_roots_len
        || eff.places.len() < whole_places_len;
    if !is_strictly_smaller {
        return false;
    }

    // 0-dep bare `rsx!` hoists cleanly to `js_once` via `expand_rsx_tokens_memo`.
    if eff.root_sources.is_empty() && eff.places.is_empty() {
        if let Expr::Macro(mac) = unwrap_expr(expr) {
            if is_rsx_macro(mac) {
                if let Some(expanded) = expand_rsx_tokens_memo(
                    mac.mac.tokens.clone(),
                    env,
                    alloc,
                    cache_ident,
                    keyed_mode,
                ) {
                    *expr = expanded;
                    return true;
                }
            }
        }
    }

    let mut inner = expr.clone();
    let mut keyed_src = keyed_mode.as_source(alloc, cache_ident);
    rewrite_keyed_lists_in_expr(&mut inner, env, &mut keyed_src, HelperReturnMode::None);
    if let Some((wrapped, _)) =
        emit_memo_eval_expr(&inner, ty_ann, &eff.places, env, alloc, cache_ident)
    {
        *expr = wrapped;
        true
    } else {
        false
    }
}

fn collect_cond_let_idents(cond: &Expr, out: &mut BTreeSet<String>) {
    match unwrap_expr(cond) {
        Expr::Let(el) => {
            let mut ids = Vec::new();
            collect_pat_idents(&el.pat, &mut ids);
            for (id, _) in ids {
                out.insert(id.to_string());
            }
        }
        Expr::Binary(eb) if matches!(eb.op, syn::BinOp::And(_)) => {
            collect_cond_let_idents(&eb.left, out);
            collect_cond_let_idents(&eb.right, out);
        }
        _ => {}
    }
}

/// Fuses two consecutive pure `let` statements `let a = e1; let b = e2;` when `a` is ONLY
/// referenced inside `e2`, `a` is NOT a `Callback::new(...)`, and `deps(a)` is NOT a strict
/// subset of `deps(b)`.
pub(super) fn try_fuse_local_pair(
    first: &Stmt,
    second: &Stmt,
    rest_stmts: &[Stmt],
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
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
    if is_callback_new_call(&init1.expr) {
        return None;
    }
    if expr_has_hook(&init1.expr) || expr_has_hook(&init2.expr) {
        return None;
    }
    if expr_is_impure(&init1.expr, env, false) || expr_is_impure(&init2.expr, env, false) {
        return None;
    }

    let mut idents1 = Vec::new();
    collect_pat_idents(&loc1.pat, &mut idents1);
    let mut idents2 = Vec::new();
    collect_pat_idents(&loc2.pat, &mut idents2);

    if idents1.len() != 1 || idents1[0].1 || idents2.iter().any(|(_, m)| *m) {
        return None;
    }
    if !is_simple_ident_or_tuple_pat(&loc2.pat) {
        return None;
    }

    let tmp_name = idents1[0].0.to_string();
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

    let known = env.known_locals();
    let places1 = collect_free_places_expr(&init1.expr, &known);
    let mut combined_places = places1.clone();
    let mut known_without_tmp = known;
    known_without_tmp.remove(&tmp_name);
    for p in collect_free_places_expr(&init2.expr, &known_without_tmp) {
        push_unique_place(&mut combined_places, p);
    }

    if !is_worth_and_safe_to_memoize(loc2, env, &combined_places) {
        return None;
    }

    let eff1 = env.resolve_effective_deps(&places1);
    let eff = env.resolve_effective_deps(&combined_places)?;

    // Never fuse a two-stage derived computation pipeline (`let a = derive1(..); let b = derive2(&a);`)
    // where `a` is independently memoizable and `b` is a non-RSX derived computation: keeping `a`
    // separate lets `MemoEvalProbeFor` `PartialEq` retention short-circuit `b` when `a` recomputes
    // with equal contents.
    if !expr_contains_rsx(&init2.expr)
        && !extract_pat_type(&loc2.pat).is_some_and(is_vec_element_type)
        && is_worth_and_safe_to_memoize(loc1, env, &places1)
        && matches!(
            unwrap_expr(&init2.expr),
            Expr::Call(_) | Expr::MethodCall(_)
        )
    {
        return None;
    }

    // Never fuse binding `a` into `b` when `deps(a)` is a strict subset of `deps(b)`.
    if let Some(e1) = &eff1 {
        if e1.root_sources.len() < eff.root_sources.len() || e1.places.len() < eff.places.len() {
            return None;
        }
    }

    let should_memoize = (eff.root_sources.is_empty() && eff.places.is_empty())
        || (!eff.places.is_empty()
            && (env.is_strict_subset(&eff.root_sources)
                || env.has_value_derived_dep(&eff.places)
                || env.has_expensive_export_dep(&combined_places)));
    if !should_memoize {
        return None;
    }

    let helper_mode = helper_mode_for_local(&loc2.pat, &idents2, rest_stmts);
    let ty_ann = extract_pat_type(&loc2.pat);
    let mut loc1_rewritten = loc1.clone();
    {
        let mut keyed_src = keyed_mode.as_source(alloc, cache_ident);
        if let Some(i1) = loc1_rewritten.init.as_mut() {
            rewrite_keyed_lists_in_expr(&mut i1.expr, env, &mut keyed_src, HelperReturnMode::None);
        }
    }
    let mut init2_expr = (*init2.expr).clone();
    {
        let mut keyed_src = keyed_mode.as_source(alloc, cache_ident);
        rewrite_keyed_lists_in_expr(&mut init2_expr, env, &mut keyed_src, helper_mode);
    }
    let combined_expr: Expr = syn::parse2(quote! {{
        #loc1_rewritten
        #init2_expr
    }})
    .ok()?;

    let (wrapped, out_slot) =
        emit_memo_eval_expr(&combined_expr, ty_ann, &eff.places, env, alloc, cache_ident)?;

    let mut fused_local = loc2.clone();
    if let Some(init_mut) = fused_local.init.as_mut() {
        *init_mut.expr = wrapped;
    }
    let is_vec_node_list = ty_ann.is_some_and(is_vec_element_type)
        || (expr_contains_rsx(&init2.expr)
            && matches!(unwrap_expr(&init2.expr), Expr::MethodCall(_)));
    register_derived_local(
        &loc2.pat,
        &init2.expr,
        &combined_places,
        env,
        DerivedLocalMeta {
            has_mut_pat: false,
            memoized_deps: Some(eff.places),
            producer_slot: (!is_vec_node_list).then_some(out_slot),
            is_value_derived: true,
        },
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
) -> Option<(Expr, u32)> {
    let compute_binding = if let Some(ty) = ty_ann {
        quote! { let __mires_res: #ty = #body_expr; }
    } else {
        quote! { let __mires_res = #body_expr; }
    };

    if dep_places.is_empty() {
        let out_slot = alloc.alloc_value();
        let out_slot_tok = out_slot.tokens();
        let expr = syn::parse2(quote! {{
            let __mires_slot = #out_slot_tok;
            let __mires_dirty = #cache_ident.is_sentinel(__mires_slot);
            {
                let __mires_f = || {
                    #compute_binding
                    __mires_res
                };
                ::mires_react::__private::memo_eval_probe_for(&__mires_f)
                    .eval_slot(#cache_ident, __mires_slot, __mires_dirty, __mires_f)
            }
        }})
        .ok()?;
        return Some((expr, out_slot.0));
    }

    let bundle = emit_dep_checks(dep_places, env, alloc, cache_ident);
    let out_slot = alloc.alloc_value();
    let out_slot_tok = out_slot.tokens();
    let check_stmts = &bundle.check_stmts;
    let dirty_exprs = &bundle.dirty_exprs;
    let store_stmts = &bundle.store_stmts;

    let expr = syn::parse2(quote! {{
        #(#check_stmts)*
        let __mires_dirty = #(#dirty_exprs)||*;
        if __mires_dirty {
            #(#store_stmts)*
        }
        {
            let __mires_f = || {
                #compute_binding
                __mires_res
            };
            ::mires_react::__private::memo_eval_probe_for(&__mires_f)
                .eval_slot(#cache_ident, #out_slot_tok, __mires_dirty, __mires_f)
        }
    }})
    .ok()?;
    Some((expr, out_slot.0))
}

fn helper_mode_for_local(
    pat: &Pat,
    pat_idents: &[(Ident, bool)],
    rest_stmts: &[Stmt],
) -> HelperReturnMode {
    if extract_pat_type(pat).is_some_and(is_vec_element_type) {
        return HelperReturnMode::ExplicitElement;
    }
    if pat_idents.len() == 1
        && ident_flows_into_rsx_in_stmts(&pat_idents[0].0.to_string(), rest_stmts)
    {
        return HelperReturnMode::RsxChildFlow;
    }
    HelperReturnMode::None
}

fn pat_idents_used_in_downstream_let(pat_idents: &[(Ident, bool)], rest_stmts: &[Stmt]) -> bool {
    let names: BTreeSet<String> = pat_idents.iter().map(|(id, _)| id.to_string()).collect();
    if names.is_empty() {
        return false;
    }
    rest_stmts.iter().any(|stmt| {
        if let Stmt::Local(loc) = stmt {
            if let Some(init) = &loc.init {
                return !collect_free_places_expr(&init.expr, &names).is_empty();
            }
        }
        false
    })
}

fn ident_flows_into_rsx_in_stmts(name: &str, stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Expr(e, _) => expr_uses_ident_as_rsx_child(e, name),
        Stmt::Macro(m) if path_ends_with(&m.mac.path, "rsx") => {
            rsx::parse_rsx_tokens(m.mac.tokens.clone())
                .ok()
                .is_some_and(|n| rsx_node_uses_ident_as_child(&n, name))
        }
        Stmt::Local(l) => l
            .init
            .as_ref()
            .is_some_and(|i| expr_uses_ident_as_rsx_child(&i.expr, name)),
        _ => false,
    })
}

fn expr_uses_ident_as_rsx_child(expr: &Expr, name: &str) -> bool {
    match unwrap_expr(expr) {
        Expr::Macro(m) if is_rsx_macro(m) => rsx::parse_rsx_tokens(m.mac.tokens.clone())
            .ok()
            .is_some_and(|n| rsx_node_uses_ident_as_child(&n, name)),
        Expr::MethodCall(mc) => {
            expr_uses_ident_as_rsx_child(&mc.receiver, name)
                || mc
                    .args
                    .iter()
                    .any(|a| expr_uses_ident_as_rsx_child(a, name))
        }
        Expr::Block(eb) => ident_flows_into_rsx_in_stmts(name, &eb.block.stmts),
        Expr::If(ei) => {
            ident_flows_into_rsx_in_stmts(name, &ei.then_branch.stmts)
                || ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| expr_uses_ident_as_rsx_child(e, name))
        }
        Expr::Match(em) => em
            .arms
            .iter()
            .any(|a| expr_uses_ident_as_rsx_child(&a.body, name)),
        _ => false,
    }
}

fn rsx_node_uses_ident_as_child(node: &RsxNode, name: &str) -> bool {
    let children = match node {
        RsxNode::Html(el) => &el.children,
        RsxNode::Component(c) => &c.children,
        RsxNode::Fragment(f) => &f.children,
    };
    children.iter().any(|c| match c {
        RsxChild::Expr(e) => matches!(
            unwrap_expr(e),
            Expr::Path(p)
                if p.qself.is_none()
                    && p.path.leading_colon.is_none()
                    && p.path.segments.len() == 1
                    && p.path.segments[0].ident == name
        ),
        RsxChild::Node(n) => rsx_node_uses_ident_as_child(n, name),
        _ => false,
    })
}

// ---------------------------------------------------------------------------------------------
// Transform 3: Fine-grained `rsx!` static & dynamic subtree memoization
// ---------------------------------------------------------------------------------------------

pub(super) fn expand_rsx_tokens_memo(
    tokens: TokenStream,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
) -> Option<Expr> {
    let node = rsx::parse_rsx_tokens(tokens).ok()?;
    let mut expander = MemoRsxExpander {
        env,
        alloc,
        cache_ident,
        keyed_mode,
        outer_dep_bounds: None,
    };
    let expanded = expander.expand_node(&node);
    syn::parse2::<Expr>(expanded).ok()
}

pub(super) fn transform_return_expr(
    expr: &mut Expr,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
    keyed_mode: &mut KeyedMode<'_>,
) {
    match expr {
        Expr::Macro(mac) if is_rsx_macro(mac) => {
            if let Some(parsed) =
                expand_rsx_tokens_memo(mac.mac.tokens.clone(), env, alloc, cache_ident, keyed_mode)
            {
                *expr = parsed;
            }
        }
        Expr::MethodCall(call) if call.method == "provider" => {
            if let Some(last_arg) = call.args.last_mut() {
                transform_return_expr(last_arg, env, alloc, cache_ident, keyed_mode);
            }
            if call.args.len() == 2 {
                if let Some(rewritten) = try_memoize_provider_call(call, env, alloc, cache_ident) {
                    *expr = rewritten;
                }
            }
        }
        Expr::If(_) | Expr::Match(_) => {
            let _ = try_memoize_branches(expr, None, env, alloc, cache_ident, keyed_mode);
        }
        Expr::Block(eb) if eb.label.is_none() => match eb.block.stmts.last_mut() {
            Some(Stmt::Expr(tail, None)) => {
                transform_return_expr(tail, env, alloc, cache_ident, keyed_mode);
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
                    if let Some(parsed) =
                        expand_rsx_tokens_memo(tokens, env, alloc, cache_ident, keyed_mode)
                    {
                        *stmt = Stmt::Expr(parsed, None);
                    }
                }
            }
            _ => {}
        },
        Expr::Paren(ep) => transform_return_expr(&mut ep.expr, env, alloc, cache_ident, keyed_mode),
        Expr::Group(eg) => transform_return_expr(&mut eg.expr, env, alloc, cache_ident, keyed_mode),
        _ => {}
    }
}

pub(super) struct MemoRsxExpander<'a, 'k> {
    pub(super) env: &'a BindingEnv,
    pub(super) alloc: &'a mut SlotAlloc,
    pub(super) cache_ident: &'a Ident,
    pub(super) keyed_mode: &'a mut KeyedMode<'k>,
    pub(super) outer_dep_bounds: Option<(usize, usize)>,
}

impl NodeExpander for MemoRsxExpander<'_, '_> {
    fn expand_expr(&mut self, expr: &Expr) -> TokenStream {
        let mut owned = expr.clone();
        let mut keyed_src = self.keyed_mode.as_source(self.alloc, self.cache_ident);
        rewrite_keyed_lists_in_expr(
            &mut owned,
            self.env,
            &mut keyed_src,
            HelperReturnMode::RsxChildFlow,
        );
        quote! { #owned }
    }

    fn expand_for(&mut self, rsx_for: &RsxFor) -> TokenStream {
        let mut keyed_src = self.keyed_mode.as_source(self.alloc, self.cache_ident);
        if let Some(keyed) = expand_rsx_for_keyed(rsx_for, self.env, &mut keyed_src) {
            keyed
        } else {
            rsx::expand_rsx_for_default(rsx_for, self)
        }
    }

    fn expand_node(&mut self, node: &RsxNode) -> TokenStream {
        if rsx_node_is_impure(node, self.env) {
            return rsx::expand_node_default(node, self);
        }

        let known = self.env.known_locals();
        let raw_places = collect_free_places_rsx(node, &known);

        if let Some(eff) = self.env.resolve_effective_deps(&raw_places) {
            // Case 3A: Pure static subtree (0 reactive deps).
            if eff.root_sources.is_empty() && eff.places.is_empty() {
                let mut plain = PlainExpander::default();
                let inner = plain.expand_node(node);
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

            // Case 3B-leaf: Simple attribute-free HTML element wrapping a single pure getter /
            // arithmetic child expression (e.g. `<td>{q.id()}</td>`, `<td>{price - q.open()}</td>`).
            // Evaluating the narrow expression and keying on its result via `memo_eq_probe` avoids
            // invalidating unchanged cells when an enclosing host/struct object changes other fields.
            if let RsxNode::Html(html) = node {
                if html.attrs.is_empty() && html.key.is_none() && html.children.len() == 1 {
                    if let RsxChild::Expr(child_expr) = &html.children[0] {
                        if is_narrow_scalar_leaf_expr(child_expr, self.env) {
                            let dep_slot = self.alloc.alloc_dep().tokens();
                            let out_slot = self.alloc.alloc_value().tokens();
                            let cache = self.cache_ident;
                            let val_ident = Ident::new("__mires_v", Span::mixed_site());
                            let val_expr: Expr = syn::parse_quote! { #val_ident };
                            let leaf_node = RsxNode::Html(crate::rsx::HtmlElement {
                                tag: html.tag.clone(),
                                attrs: Vec::new(),
                                key: None,
                                children: vec![RsxChild::Expr(val_expr)],
                            });
                            let mut plain = PlainExpander::default();
                            let inner = plain.expand_node(&leaf_node);
                            return quote! {{
                                let #val_ident = #child_expr;
                                let __mires_c0 = ::mires_react::__private::memo_eq_probe(&#val_ident)
                                    .check_dep(#cache, #dep_slot);
                                if __mires_c0.is_dirty() {
                                    ::mires_react::__private::memo_eq_probe(&#val_ident)
                                        .store_dep(#cache, #dep_slot, __mires_c0);
                                    let __mires_el = #inner;
                                    #cache.set_element(#out_slot, __mires_el);
                                    __mires_el
                                } else {
                                    #cache.get_element(#out_slot)
                                }
                            }};
                        }
                    }
                }
            }

            // Case 3B: Dynamic subtree with 1..=MAX_RSX_SUBTREE_DEPS reactive deps that form a
            // strict subset of roots OR depend on a value-derived local (value-equality barrier),
            // AND are strictly narrower than any enclosing cached ancestor.
            let eligible_vs_component = self.env.is_strict_subset(&eff.root_sources)
                || self.env.has_value_derived_dep(&eff.places);
            let strictly_narrower = self
                .outer_dep_bounds
                .is_none_or(|(or, op)| eff.root_sources.len() < or || eff.places.len() < op);

            if strictly_narrower
                && eligible_vs_component
                && rsx_node_worth_dynamic_cache(node)
                && !eff.places.is_empty()
                && eff.places.len() <= MAX_RSX_SUBTREE_DEPS
            {
                let bundle = emit_dep_checks(&eff.places, self.env, self.alloc, self.cache_ident);
                let out_slot = self.alloc.alloc_value().tokens();
                let cache = self.cache_ident;

                let prev_bounds = self.outer_dep_bounds;
                self.outer_dep_bounds = Some((eff.root_sources.len(), eff.places.len()));
                let inner = rsx::expand_node_default(node, self);
                self.outer_dep_bounds = prev_bounds;

                let check_stmts = &bundle.check_stmts;
                let dirty_exprs = &bundle.dirty_exprs;
                let store_stmts = &bundle.store_stmts;

                return quote! {{
                    #(#check_stmts)*
                    if #(#dirty_exprs)||* {
                        #(#store_stmts)*
                        let __mires_el = #inner;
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

fn is_narrow_scalar_leaf_expr(expr: &Expr, env: &BindingEnv) -> bool {
    fn visit(e: &Expr, env: &BindingEnv, has_getter: &mut bool) -> bool {
        match unwrap_expr(e) {
            Expr::Lit(_) => true,
            Expr::Path(p) => {
                if let Some(id) = p.path.get_ident() {
                    !env.impure_locals().contains(&id.to_string())
                } else {
                    true
                }
            }
            Expr::MethodCall(mc) => {
                if !mc.args.is_empty() {
                    return false;
                }
                let name = mc.method.to_string();
                if matches!(
                    name.as_str(),
                    "clone"
                        | "get"
                        | "pop"
                        | "next"
                        | "take"
                        | "remove"
                        | "drain"
                        | "clear"
                        | "push"
                        | "iter"
                        | "into_iter"
                        | "as_str"
                        | "as_slice"
                        | "to_string"
                        | "to_owned"
                        | "as_value"
                        | "as_object"
                ) {
                    return false;
                }
                let Expr::Path(rp) = unwrap_expr(&mc.receiver) else {
                    return false;
                };
                let Some(rid) = rp.path.get_ident() else {
                    return false;
                };
                if env.impure_locals().contains(&rid.to_string()) {
                    return false;
                }
                *has_getter = true;
                true
            }
            Expr::Binary(b) => {
                matches!(
                    b.op,
                    syn::BinOp::Add(_)
                        | syn::BinOp::Sub(_)
                        | syn::BinOp::Mul(_)
                        | syn::BinOp::Div(_)
                        | syn::BinOp::Rem(_)
                ) && visit(&b.left, env, has_getter)
                    && visit(&b.right, env, has_getter)
            }
            Expr::Unary(u) => {
                matches!(u.op, syn::UnOp::Neg(_) | syn::UnOp::Not(_))
                    && visit(&u.expr, env, has_getter)
            }
            Expr::Cast(c) => visit(&c.expr, env, has_getter),
            _ => false,
        }
    }

    let mut has_getter = false;
    visit(expr, env, &mut has_getter) && has_getter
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

    let bundle = emit_dep_checks(&eff.places, env, alloc, cache_ident);
    let box_slot = alloc.alloc_value().tokens();
    let check_stmts = &bundle.check_stmts;
    let dirty_exprs = &bundle.dirty_exprs;
    let store_stmts = &bundle.store_stmts;

    syn::parse2(quote! {{
        #(#check_stmts)*
        let __mires_ctx_ref = &(#recv);
        let __mires_slot = #box_slot;
        let __mires_ctx_val = if #(#dirty_exprs)||* {
            #(#store_stmts)*
            let __mires_bv = __mires_ctx_ref.__mires_encode_provider_val(#val_arg);
            #cache_ident.set_value(__mires_slot, __mires_bv);
            __mires_bv
        } else {
            #cache_ident.get_value(__mires_slot)
        };
        __mires_ctx_ref.__mires_provider_boxed(__mires_ctx_val, #children_arg)
    }})
    .ok()
}
