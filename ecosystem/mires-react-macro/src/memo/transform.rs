//! Dependency check generation and local-binding memoization helpers retained for the
//! Direct-DOM island macro pass (`dom_island.rs`).

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{Block, Expr, ExprBlock, Ident, Local, Pat, Stmt, Type};

use super::bindings::{
    extract_pat_type, is_callback_new_call, is_nontrivial_expr, is_pure_constant_expr,
    is_simple_ident_or_tuple_pat, is_worth_and_safe_to_memoize, method_closure_returns_ref,
    register_derived_local, register_hook_local, register_pat_as_unknown, DerivedLocalMeta,
};
use super::places::{
    collect_free_places_expr, collect_pat_idents, is_vec_element_type, unwrap_expr, unwrap_pat,
    PlaceCollector,
};
use super::purity::{
    block_has_hook, expr_contains_rsx, expr_has_early_return, expr_has_hook, expr_is_impure,
};
use super::{BindingEnv, BindingState, DepPlace, SlotAlloc};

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

        // Strategy 3: 8-tier `memo_eq_probe` with `fallback_origin` on Untracked.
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

fn emit_direct_place_dep_checks(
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

/// Transforms a single non-list `let` statement for Direct-DOM patch bodies onto `cache_ident`,
/// preserving derived-local memoization, in-place `Callback::new` updates, and `state.with`
/// field deps.
pub(crate) fn transform_dom_local_stmt(
    mut local: Local,
    rest_stmts: &[Stmt],
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> Local {
    let Some(init) = local.init.as_ref() else {
        register_pat_as_unknown(&local.pat, env);
        return local;
    };

    if expr_has_hook(&init.expr) {
        register_hook_local(&local.pat, &init.expr, env);
        return local;
    }

    let known = env.known_locals();
    let raw_places = collect_free_places_expr(&init.expr, &known);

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

    if let Some(wrapped_cb) =
        try_memoize_callback_local(&local, &pat_idents, &raw_places, env, alloc, cache_ident)
    {
        if let Some(init_mut) = local.init.as_mut() {
            *init_mut.expr = wrapped_cb;
        }
        return local;
    }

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
                env.register_state(id.to_string(), BindingState::Stable);
            }
            return local;
        }
    }

    if let Some((wrapped, out_slot)) =
        try_memoize_state_with_fields(&local, env, alloc, cache_ident)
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

    if matches!(unwrap_expr(&init.expr), Expr::If(_) | Expr::Match(_)) {
        let mut candidate = (*init.expr).clone();
        let ty_ann = extract_pat_type(&local.pat);
        if try_memoize_branches(&mut candidate, ty_ann, env, alloc, cache_ident) {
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
                let ty_ann = extract_pat_type(&local.pat);
                if let Some((wrapped, out_slot)) =
                    emit_memo_eval_expr(&init.expr, ty_ann, &eff.places, env, alloc, cache_ident)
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

    let descended_stmts = if let Expr::Block(ExprBlock {
        attrs,
        label: None,
        block,
    }) = init.expr.as_ref()
    {
        if attrs.is_empty() && block.stmts.len() >= 2 && !block_has_hook(block) {
            let mut inner_env = env.clone_for_child_block();
            Some(transform_dom_block_stmts(
                block.stmts.clone(),
                &mut inner_env,
                alloc,
                cache_ident,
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
    }
    local
}

fn transform_dom_block_stmts(
    stmts: Vec<Stmt>,
    env: &mut BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for idx in 0..stmts.len() {
        let rest = &stmts[idx + 1..];
        match &stmts[idx] {
            Stmt::Local(local) => {
                let transformed =
                    transform_dom_local_stmt(local.clone(), rest, env, alloc, cache_ident);
                out.push(Stmt::Local(transformed));
            }
            other => out.push(other.clone()),
        }
    }
    out
}

fn try_memoize_state_with_fields(
    local: &Local,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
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

    let mut outer_known = env.known_locals();
    outer_known.remove(&param_ident.to_string());
    let outer_raw = collect_free_places_expr(&cl.body, &outer_known);
    let outer_eff = env.resolve_effective_deps(&outer_raw)?;

    let body_expr = &cl.body;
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
        env.register_state(pat_idents[0].0.to_string(), BindingState::Stable);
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
    let wrapped = if callback_arg_has_known_param_types(cb_arg, cb_type_arg, pat) {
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

fn try_memoize_branches(
    expr: &mut Expr,
    ty_ann: Option<&Type>,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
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
                ) {
                    changed = true;
                }
            }
            changed
        }
        _ => false,
    }
}

fn memoize_if_branches(
    ei: &mut syn::ExprIf,
    ty_ann: Option<&Type>,
    whole_roots_len: usize,
    whole_places_len: usize,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> bool {
    let mut changed = false;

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
        )
    {
        changed = true;
    }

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
                ) {
                    changed = true;
                }
            }
        }
    }

    changed
}

fn memoize_single_branch_block(
    block: &mut Block,
    ty_ann: Option<&Type>,
    whole_roots_len: usize,
    whole_places_len: usize,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> bool {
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
    ) {
        block.stmts = vec![Stmt::Expr(expr, None)];
        true
    } else {
        false
    }
}

fn memoize_single_branch_expr(
    expr: &mut Expr,
    ty_ann: Option<&Type>,
    whole_roots_len: usize,
    whole_places_len: usize,
    env: &BindingEnv,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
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

    if let Some((wrapped, _)) =
        emit_memo_eval_expr(expr, ty_ann, &eff.places, env, alloc, cache_ident)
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

fn emit_memo_eval_expr(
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

fn unwrap_expr_mut(mut expr: &mut Expr) -> &mut Expr {
    loop {
        match expr {
            Expr::Paren(p) => expr = &mut p.expr,
            Expr::Group(g) => expr = &mut g.expr,
            _ => return expr,
        }
    }
}
