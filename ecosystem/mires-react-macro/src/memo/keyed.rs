//! Universal `KeyedCache` list rewriting for keyed components, inline keyed HTML (with inline
//! handlers), `rsx!` `for` loops, imperative `Vec::push` loops, inline component `children`, and
//! pure `Element`-returning helper functions.

use std::collections::{BTreeMap, BTreeSet};

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{BinOp, Block, Expr, ExprCall, ExprForLoop, ExprMacro, Ident, Local, Pat, Stmt, UnOp};

use crate::rsx::{
    self, AttrValue, ComponentElement, HtmlAttr, HtmlElement, KeyValue, NodeExpander as _,
    PlainExpander, RsxChild, RsxElse, RsxFor, RsxIf, RsxNode,
};

use super::bindings::{is_callback_new_call, is_trivial_constructor_call};
use super::places::{
    collect_free_places_expr, collect_free_places_rsx_children, collect_free_places_rsx_html_body,
    collect_pat_idents, is_rsx_macro, is_vec_element_type, path_ends_with, unwrap_expr, unwrap_pat,
};
use super::purity::{
    block_has_hook, expr_has_early_return, expr_has_hook, expr_has_mut_ref_or_closure,
    expr_is_impure, rsx_child_is_impure, stmt_has_early_return, stmt_has_hook,
};
use super::{emit_js_array_expr, push_unique_place, BindingEnv, DepPlace, SlotAlloc};

pub(super) enum KeyedSource<'a> {
    MemoSlot {
        alloc: &'a mut SlotAlloc,
        cache_ident: &'a Ident,
    },
    SubParams {
        count: &'a mut usize,
    },
}

impl KeyedSource<'_> {
    pub(super) fn alloc_cache(&mut self, slot_name: &str) -> (Ident, TokenStream) {
        match self {
            Self::MemoSlot { alloc, cache_ident } => {
                let slot = alloc.alloc_keyed().tokens();
                let id = Ident::new(slot_name, Span::mixed_site());
                let init = quote! {
                    let #id = ::mires_react::__private::KeyedCache::from_slot(#cache_ident, #slot);
                };
                (id, init)
            }
            Self::SubParams { count } => {
                let idx = **count;
                **count += 1;
                let id = format_ident!("__mires_sub{idx}");
                (id, quote! {})
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HelperReturnMode {
    None,
    ExplicitElement,
    RsxChildFlow,
}

pub(super) struct ImperativePushMatch {
    pub(super) vec_ident: Ident,
    pub(super) local_pat: Pat,
    pub(super) init_expr: Expr,
    pub(super) for_loop: ExprForLoop,
    pub(super) helper_mode: HelperReturnMode,
}

struct ItemScope<'a> {
    env: &'a BindingEnv,
    outer_known: &'a BTreeSet<String>,
    loop_locals: &'a BTreeSet<String>,
    local_closures: &'a BTreeMap<String, Expr>,
}

struct MixedHoister<'a> {
    outer_known: &'a BTreeSet<String>,
    loop_locals: &'a BTreeSet<String>,
    next_idx: usize,
    stmts: Vec<TokenStream>,
    deps: Vec<DepPlace>,
}

/// Rewrites keyed list expressions inside `expr` using `src`.
pub(super) fn rewrite_keyed_lists_in_expr(
    expr: &mut Expr,
    env: &BindingEnv,
    src: &mut KeyedSource<'_>,
    helper_mode: HelperReturnMode,
) {
    let mut scope = env.known_locals();
    rewrite_keyed_expr(expr, env, &mut scope, src, helper_mode);
}

/// Attempts to expand an `RsxChild::For` with a `KeyedCache` wrapper when its body is a single
/// keyed component or single keyed inline HTML element.
pub(super) fn expand_rsx_for_keyed(
    rsx_for: &RsxFor,
    env: &BindingEnv,
    src: &mut KeyedSource<'_>,
) -> Option<TokenStream> {
    let [RsxChild::Node(node)] = rsx_for.body.as_slice() else {
        return None;
    };
    let outer_known = env.known_locals();
    let mut loop_locals = BTreeSet::new();
    let mut pat_ids = Vec::new();
    collect_pat_idents(&rsx_for.pat, &mut pat_ids);
    for (id, _) in pat_ids {
        loop_locals.insert(id.to_string());
    }
    let no_closures = BTreeMap::new();
    let item_scope = ItemScope {
        env,
        outer_known: &outer_known,
        loop_locals: &loop_locals,
        local_closures: &no_closures,
    };

    match node {
        RsxNode::Component(comp) if comp.key.is_some() => {
            let (kc_ident, kc_init) = src.alloc_cache("__mires_kc");
            let active_ident = Ident::new("__mires_active", Span::mixed_site());
            let active_ref = Ident::new("__mires_active_ref", Span::mixed_site());

            let (ch_init, ch_guard, ch_ref_opt) = alloc_children_cache_if_needed(comp, env, src);
            let item_tokens =
                expand_keyed_component_call(comp, &active_ref, ch_ref_opt.as_ref(), &item_scope)?;

            let pat = &rsx_for.pat;
            let iter = &rsx_for.iter;
            let arr_ident = Ident::new("__mires_for_arr", Span::mixed_site());
            Some(quote! {{
                #kc_init
                #ch_init
                let mut #arr_ident =
                    ::mires_react::__private::mires::JsArray::<::mires_react::__private::mires::JsValue>::new();
                {
                    let #active_ident = #kc_ident.begin_list();
                    let #active_ref = &#active_ident;
                    #ch_guard
                    for #pat in #iter {
                        #arr_ident.push(::mires_react::__private::node_val(#item_tokens));
                    }
                }
                ::mires_react::__private::ReactNode::from_value(#arr_ident.as_value())
            }})
        }
        RsxNode::Html(el) if html_eligible_for_inline_keyed_cache(el, env) => {
            let (kc_ident, kc_init) = src.alloc_cache("__mires_kc");
            let active_ident = Ident::new("__mires_active", Span::mixed_site());
            let active_ref = Ident::new("__mires_active_ref", Span::mixed_site());
            let item_tokens = expand_inline_keyed_html(el, &[], &active_ref, &item_scope)?;
            let pat = &rsx_for.pat;
            let iter = &rsx_for.iter;
            let arr_ident = Ident::new("__mires_for_arr", Span::mixed_site());
            Some(quote! {{
                #kc_init
                let mut #arr_ident =
                    ::mires_react::__private::mires::JsArray::<::mires_react::__private::mires::JsValue>::new();
                {
                    let #active_ident = #kc_ident.begin_list();
                    let #active_ref = &#active_ident;
                    for #pat in #iter {
                        #arr_ident.push(::mires_react::__private::node_val(#item_tokens));
                    }
                }
                ::mires_react::__private::ReactNode::from_value(#arr_ident.as_value())
            }})
        }
        _ => None,
    }
}

/// Checks if two consecutive statements form `let mut v [: Vec<Element>] = Vec::new() | Vec::with_capacity(...); for pat in iter { ... v.push(expr); }`.
pub(super) fn try_match_imperative_push_pair(
    stmt0: &Stmt,
    stmt1: &Stmt,
    env: &BindingEnv,
    flows_into_rsx: bool,
) -> Option<ImperativePushMatch> {
    let Stmt::Local(loc) = stmt0 else {
        return None;
    };
    let init = loc.init.as_ref()?;
    if init.diverge.is_some() || !is_empty_vec_constructor(&init.expr) {
        return None;
    }
    let (vec_ident, is_explicit_vec_el) = extract_mut_vec_binding(&loc.pat)?;

    let Stmt::Expr(Expr::ForLoop(for_loop), _) = stmt1 else {
        return None;
    };
    if for_loop.label.is_some() || block_has_hook(&for_loop.body) {
        return None;
    }
    let (setup_stmts, push_expr) = split_for_push_body(&for_loop.body, &vec_ident)?;
    if !setup_stmts_are_pure_locals(setup_stmts, env) {
        return None;
    }

    let helper_mode = if is_explicit_vec_el {
        HelperReturnMode::ExplicitElement
    } else if flows_into_rsx {
        HelperReturnMode::RsxChildFlow
    } else {
        HelperReturnMode::None
    };

    classify_loop_item_expr(push_expr, env, helper_mode)?;

    Some(ImperativePushMatch {
        vec_ident,
        local_pat: loc.pat.clone(),
        init_expr: (*init.expr).clone(),
        for_loop: for_loop.clone(),
        helper_mode,
    })
}

/// Rewrites a matched imperative push pair into a single block expression `{ let mut v = ...; <KeyedCache for loop>; v }`.
pub(super) fn build_imperative_push_block_expr(
    matched: &ImperativePushMatch,
    env: &BindingEnv,
    src: &mut KeyedSource<'_>,
) -> Option<Expr> {
    let outer_known = env.known_locals();
    let mut loop_locals = BTreeSet::new();
    let mut pat_ids = Vec::new();
    collect_pat_idents(&matched.for_loop.pat, &mut pat_ids);
    for (id, _) in pat_ids {
        loop_locals.insert(id.to_string());
    }

    let (setup_stmts, push_expr) = split_for_push_body(&matched.for_loop.body, &matched.vec_ident)?;
    let local_closures = collect_setup_locals(setup_stmts, &mut loop_locals);
    let kind = classify_loop_item_expr(push_expr, env, matched.helper_mode)?;
    let item_scope = ItemScope {
        env,
        outer_known: &outer_known,
        loop_locals: &loop_locals,
        local_closures: &local_closures,
    };

    let (kc_ident, kc_init) = src.alloc_cache("__mires_kc");
    let active_ident = Ident::new("__mires_active", Span::mixed_site());
    let active_ref = Ident::new("__mires_active_ref", Span::mixed_site());

    let (extra_kc_init, extra_guard, rewritten_item) = match kind {
        LoopItemKind::KeyedComponent(comp) => {
            let (ch_init, ch_guard, ch_ref) = alloc_children_cache_if_needed(&comp, env, src);
            let item =
                expand_keyed_component_call(&comp, &active_ref, ch_ref.as_ref(), &item_scope)?;
            (ch_init, ch_guard, quote! { #(#setup_stmts)* #item })
        }
        LoopItemKind::KeyedHtml(el) => {
            let item = expand_inline_keyed_html(&el, setup_stmts, &active_ref, &item_scope)?;
            (quote! {}, quote! {}, item)
        }
        LoopItemKind::PlainHelper(call) => {
            let kidx_ident = Ident::new("__mires_kidx", Span::mixed_site());
            let kidx_ref = Ident::new("__mires_kidx_ref", Span::mixed_site());
            let item = expand_helper_fn_cached(
                &call,
                setup_stmts,
                &active_ref,
                &kidx_ref,
                matched.helper_mode,
            )?;
            (
                quote! {},
                quote! {
                    let #kidx_ident = ::core::cell::Cell::new(0u32);
                    let #kidx_ref = &#kidx_ident;
                },
                item,
            )
        }
    };

    let vec_ident = &matched.vec_ident;
    let init_expr = &matched.init_expr;
    let pat = &matched.for_loop.pat;
    let iter = &matched.for_loop.expr;
    let init_pat = &matched.local_pat;

    syn::parse2(quote! {{
        let #init_pat = #init_expr;
        #kc_init
        #extra_kc_init
        {
            let #active_ident = #kc_ident.begin_list();
            let #active_ref = &#active_ident;
            #extra_guard
            for #pat in #iter {
                #vec_ident.push({ #rewritten_item });
            }
        }
        #vec_ident
    }})
    .ok()
}

fn alloc_children_cache_if_needed(
    comp: &ComponentElement,
    env: &BindingEnv,
    src: &mut KeyedSource<'_>,
) -> (TokenStream, TokenStream, Option<Ident>) {
    if !component_needs_children_cache(comp, env) {
        return (quote! {}, quote! {}, None);
    }
    let (ch_kc, ch_kc_init) = src.alloc_cache("__mires_kc_ch");
    let ch_active = Ident::new("__mires_active_ch", Span::mixed_site());
    let ch_ref = Ident::new("__mires_active_ch_ref", Span::mixed_site());
    (
        ch_kc_init,
        quote! {
            let #ch_active = #ch_kc.begin_list();
            let #ch_ref = &#ch_active;
        },
        Some(ch_ref),
    )
}

// ---------------------------------------------------------------------------------------------
// Recursive expression & block rewriter
// ---------------------------------------------------------------------------------------------

fn rewrite_keyed_block(
    block: &mut Block,
    env: &BindingEnv,
    scope: &mut BTreeSet<String>,
    src: &mut KeyedSource<'_>,
    tail_helper_mode: HelperReturnMode,
) {
    let saved_scope = scope.clone();
    let mut out: Vec<Stmt> = Vec::with_capacity(block.stmts.len());
    let stmts = core::mem::take(&mut block.stmts);
    let len = stmts.len();
    let mut i = 0;

    while i < len {
        if i + 1 < len {
            let flows_to_tail = i + 2 < len
                && matches!(
                    stmts.last(),
                    Some(Stmt::Expr(tail, None)) if extract_local_ident(&stmts[i]).is_some_and(|name| is_ident_expr(tail, &name))
                )
                && tail_helper_mode != HelperReturnMode::None;
            if let Some(matched) =
                try_match_imperative_push_pair(&stmts[i], &stmts[i + 1], env, flows_to_tail)
            {
                if let Some(block_expr) = build_imperative_push_block_expr(&matched, env, src) {
                    let pat = &matched.local_pat;
                    if let Ok(local_stmt) = syn::parse2::<Stmt>(quote! { let #pat = #block_expr; })
                    {
                        scope.insert(matched.vec_ident.to_string());
                        out.push(local_stmt);
                        i += 2;
                        continue;
                    }
                }
            }
        }

        let is_last = i + 1 == len;
        let mut stmt = stmts[i].clone();
        match &mut stmt {
            Stmt::Local(l) => {
                let loc_mode = match &l.pat {
                    Pat::Type(pt) if is_vec_element_type(&pt.ty) => {
                        HelperReturnMode::ExplicitElement
                    }
                    _ => HelperReturnMode::None,
                };
                if let Some(init) = &mut l.init {
                    rewrite_keyed_expr(&mut init.expr, env, scope, src, loc_mode);
                    if let Some((_, div)) = &mut init.diverge {
                        rewrite_keyed_expr(div, env, scope, src, HelperReturnMode::None);
                    }
                }
                let mut ids = Vec::new();
                collect_pat_idents(&l.pat, &mut ids);
                for (id, _) in ids {
                    scope.insert(id.to_string());
                }
            }
            Stmt::Expr(e, semi) => {
                let mode = if is_last && semi.is_none() {
                    tail_helper_mode
                } else {
                    HelperReturnMode::None
                };
                rewrite_keyed_expr(e, env, scope, src, mode);
            }
            Stmt::Macro(sm) if path_ends_with(&sm.mac.path, "rsx") => {
                if let Ok(node) = rsx::parse_rsx_tokens(sm.mac.tokens.clone()) {
                    if rsx_node_has_for_or_collect(&node) {
                        let mut expander = KeyedOnlyRsxExpander { env, scope, src };
                        let expanded = expander.expand_node(&node);
                        if let Ok(parsed) = syn::parse2::<Expr>(expanded) {
                            stmt = Stmt::Expr(parsed, sm.semi_token);
                        }
                    }
                }
            }
            Stmt::Item(_) | Stmt::Macro(_) => {}
        }
        out.push(stmt);
        i += 1;
    }

    block.stmts = out;
    *scope = saved_scope;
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
        if last.starts_with("use_") {
            return true;
        }
    }
    segs.len() >= 2 && segs[segs.len() - 2] == "JsFn" && segs[segs.len() - 1] == "new"
}

fn rewrite_keyed_expr(
    expr: &mut Expr,
    env: &BindingEnv,
    scope: &mut BTreeSet<String>,
    src: &mut KeyedSource<'_>,
    helper_mode: HelperReturnMode,
) {
    if let Expr::MethodCall(collect_mc) = expr {
        if collect_mc.method == "collect" && collect_mc.args.is_empty() {
            let eff_mode = if collect_has_vec_element_turbofish(collect_mc) {
                HelperReturnMode::ExplicitElement
            } else {
                helper_mode
            };
            if let Some(wrapped) = try_rewrite_keyed_collect(collect_mc, env, scope, src, eff_mode)
            {
                *expr = wrapped;
                return;
            }
        }
    }

    if let Expr::Macro(mac) = expr {
        if is_rsx_macro(mac) {
            if let Ok(node) = rsx::parse_rsx_tokens(mac.mac.tokens.clone()) {
                if rsx_node_has_for_or_collect(&node) {
                    let mut expander = KeyedOnlyRsxExpander { env, scope, src };
                    let expanded = expander.expand_node(&node);
                    if let Ok(parsed) = syn::parse2::<Expr>(expanded) {
                        *expr = parsed;
                        return;
                    }
                }
            }
        }
    }

    match expr {
        Expr::Block(eb) => rewrite_keyed_block(&mut eb.block, env, scope, src, helper_mode),
        Expr::MethodCall(mc) => {
            rewrite_keyed_expr(&mut mc.receiver, env, scope, src, HelperReturnMode::None);
            let pass_mode = if mc.method == "with" && mc.args.len() == 1 {
                helper_mode
            } else {
                HelperReturnMode::None
            };
            for arg in &mut mc.args {
                rewrite_keyed_expr(arg, env, scope, src, pass_mode);
            }
        }
        Expr::Call(ec) => {
            if is_deferred_closure_call(ec) {
                return;
            }
            rewrite_keyed_expr(&mut ec.func, env, scope, src, HelperReturnMode::None);
            for arg in &mut ec.args {
                rewrite_keyed_expr(arg, env, scope, src, HelperReturnMode::None);
            }
        }
        Expr::Closure(cl) => {
            let saved = scope.clone();
            for pat in &cl.inputs {
                let mut ids = Vec::new();
                collect_pat_idents(pat, &mut ids);
                for (id, _) in ids {
                    scope.insert(id.to_string());
                }
            }
            rewrite_keyed_expr(&mut cl.body, env, scope, src, helper_mode);
            *scope = saved;
        }
        Expr::If(ei) => {
            rewrite_keyed_expr(&mut ei.cond, env, scope, src, HelperReturnMode::None);
            rewrite_keyed_block(&mut ei.then_branch, env, scope, src, helper_mode);
            if let Some((_, else_e)) = &mut ei.else_branch {
                rewrite_keyed_expr(else_e, env, scope, src, helper_mode);
            }
        }
        Expr::Match(em) => {
            rewrite_keyed_expr(&mut em.expr, env, scope, src, HelperReturnMode::None);
            for arm in &mut em.arms {
                let saved = scope.clone();
                let mut ids = Vec::new();
                collect_pat_idents(&arm.pat, &mut ids);
                for (id, _) in ids {
                    scope.insert(id.to_string());
                }
                rewrite_keyed_expr(&mut arm.body, env, scope, src, helper_mode);
                *scope = saved;
            }
        }
        Expr::Paren(ep) => rewrite_keyed_expr(&mut ep.expr, env, scope, src, helper_mode),
        Expr::Group(eg) => rewrite_keyed_expr(&mut eg.expr, env, scope, src, helper_mode),
        Expr::Tuple(et) => {
            for e in &mut et.elems {
                rewrite_keyed_expr(e, env, scope, src, HelperReturnMode::None);
            }
        }
        _ => {}
    }
}

struct KeyedOnlyRsxExpander<'a, 'b> {
    env: &'a BindingEnv,
    scope: &'a mut BTreeSet<String>,
    src: &'a mut KeyedSource<'b>,
}

impl rsx::NodeExpander for KeyedOnlyRsxExpander<'_, '_> {
    fn expand_expr(&mut self, expr: &Expr) -> TokenStream {
        let mut owned = expr.clone();
        rewrite_keyed_expr(
            &mut owned,
            self.env,
            self.scope,
            self.src,
            HelperReturnMode::RsxChildFlow,
        );
        quote! { #owned }
    }

    fn expand_for(&mut self, rsx_for: &RsxFor) -> TokenStream {
        if let Some(keyed) = expand_rsx_for_keyed(rsx_for, self.env, self.src) {
            keyed
        } else {
            rsx::expand_rsx_for_default(rsx_for, self)
        }
    }
}

fn rsx_node_has_for_or_collect(node: &RsxNode) -> bool {
    match node {
        RsxNode::Html(el) => el.children.iter().any(rsx_child_has_for_or_collect),
        RsxNode::Component(c) => c.children.iter().any(rsx_child_has_for_or_collect),
        RsxNode::Fragment(f) => f.children.iter().any(rsx_child_has_for_or_collect),
    }
}

fn rsx_if_has_for_or_collect(rsx_if: &RsxIf) -> bool {
    rsx_if
        .then_children
        .iter()
        .any(rsx_child_has_for_or_collect)
        || rsx_if.else_branch.as_ref().is_some_and(|eb| match eb {
            RsxElse::ElseIf(nested) => rsx_if_has_for_or_collect(nested),
            RsxElse::Else(children) => children.iter().any(rsx_child_has_for_or_collect),
        })
}

fn rsx_child_has_for_or_collect(child: &RsxChild) -> bool {
    match child {
        RsxChild::For(_) => true,
        RsxChild::Node(n) => rsx_node_has_for_or_collect(n),
        RsxChild::Expr(e) => expr_mentions_collect(e),
        RsxChild::If(rsx_if) => rsx_if_has_for_or_collect(rsx_if),
        RsxChild::Text(_) => false,
    }
}

fn expr_mentions_collect(expr: &Expr) -> bool {
    match unwrap_expr(expr) {
        Expr::MethodCall(mc) => {
            mc.method == "collect"
                || expr_mentions_collect(&mc.receiver)
                || mc.args.iter().any(expr_mentions_collect)
        }
        Expr::Block(eb) => eb.block.stmts.iter().any(|s| match s {
            Stmt::Local(l) => l
                .init
                .as_ref()
                .is_some_and(|i| expr_mentions_collect(&i.expr)),
            Stmt::Expr(e, _) => expr_mentions_collect(e),
            _ => false,
        }),
        Expr::Closure(cl) => expr_mentions_collect(&cl.body),
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------
// `.map(|pat| ...).collect()` / `.filter_map(|pat| ...).collect()` rewriting
// ---------------------------------------------------------------------------------------------

enum LoopItemKind {
    KeyedComponent(ComponentElement),
    KeyedHtml(HtmlElement),
    PlainHelper(ExprCall),
}

fn try_rewrite_keyed_collect(
    collect_mc: &mut syn::ExprMethodCall,
    env: &BindingEnv,
    outer_known: &BTreeSet<String>,
    src: &mut KeyedSource<'_>,
    helper_mode: HelperReturnMode,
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
    let is_filter_map = map_mc.method == "filter_map";
    let Expr::Closure(cl) = unwrap_expr_mut(&mut map_mc.args[0]) else {
        return None;
    };
    if expr_has_hook(&cl.body) || expr_has_early_return(&cl.body) {
        return None;
    }

    let mut loop_locals = BTreeSet::new();
    for pat in &cl.inputs {
        let mut ids = Vec::new();
        collect_pat_idents(pat, &mut ids);
        for (id, _) in ids {
            loop_locals.insert(id.to_string());
        }
    }

    let (setup_stmts, tail_expr, wrapped_some) = split_closure_body(&cl.body, is_filter_map)?;
    if !setup_stmts_are_pure_locals(setup_stmts, env) {
        return None;
    }
    let local_closures = collect_setup_locals(setup_stmts, &mut loop_locals);
    let kind = classify_loop_item_expr(&tail_expr, env, helper_mode)?;
    let item_scope = ItemScope {
        env,
        outer_known,
        loop_locals: &loop_locals,
        local_closures: &local_closures,
    };

    let (kc_ident, kc_init) = src.alloc_cache("__mires_kc");
    let active_ident = Ident::new("__mires_active", Span::mixed_site());
    let active_ref = Ident::new("__mires_active_ref", Span::mixed_site());

    let (extra_kc_init, extra_guard, new_body_tokens) = match kind {
        LoopItemKind::KeyedComponent(comp) => {
            let (ch_init, ch_guard, ch_ref) = alloc_children_cache_if_needed(&comp, env, src);
            let item =
                expand_keyed_component_call(&comp, &active_ref, ch_ref.as_ref(), &item_scope)?;
            let tail_tok = if wrapped_some {
                quote! { ::core::option::Option::Some(#item) }
            } else {
                item
            };
            (ch_init, ch_guard, quote! {{ #(#setup_stmts)* #tail_tok }})
        }
        LoopItemKind::KeyedHtml(el) => {
            let item = expand_inline_keyed_html(&el, setup_stmts, &active_ref, &item_scope)?;
            let body = if wrapped_some {
                quote! { ::core::option::Option::Some(#item) }
            } else {
                item
            };
            (quote! {}, quote! {}, body)
        }
        LoopItemKind::PlainHelper(call) => {
            if wrapped_some {
                return None;
            }
            let kidx_ident = Ident::new("__mires_kidx", Span::mixed_site());
            let kidx_ref = Ident::new("__mires_kidx_ref", Span::mixed_site());
            let item =
                expand_helper_fn_cached(&call, setup_stmts, &active_ref, &kidx_ref, helper_mode)?;
            (
                quote! {},
                quote! {
                    let #kidx_ident = ::core::cell::Cell::new(0u32);
                    let #kidx_ref = &#kidx_ident;
                },
                item,
            )
        }
    };

    *cl.body = syn::parse2::<Expr>(new_body_tokens).ok()?;
    let rewritten_collect = Expr::MethodCall(collect_mc.clone());

    syn::parse2(quote! {{
        #kc_init
        #extra_kc_init
        let __mires_list = {
            let #active_ident = #kc_ident.begin_list();
            let #active_ref = &#active_ident;
            #extra_guard
            #rewritten_collect
        };
        __mires_list
    }})
    .ok()
}

fn split_closure_body(expr: &Expr, allow_some: bool) -> Option<(&[Stmt], Expr, bool)> {
    match unwrap_expr(expr) {
        Expr::Block(eb) if eb.label.is_none() => {
            let (last, init) = eb.block.stmts.split_last()?;
            match last {
                Stmt::Expr(tail, None) => {
                    if allow_some {
                        if let Some(inner) = unwrap_some_call(tail) {
                            return Some((init, inner.clone(), true));
                        }
                    }
                    Some((init, tail.clone(), false))
                }
                Stmt::Macro(sm)
                    if sm.semi_token.is_none() && path_ends_with(&sm.mac.path, "rsx") =>
                {
                    let mac_expr = Expr::Macro(ExprMacro {
                        attrs: sm.attrs.clone(),
                        mac: sm.mac.clone(),
                    });
                    Some((init, mac_expr, false))
                }
                _ => None,
            }
        }
        other => {
            if allow_some {
                if let Some(inner) = unwrap_some_call(other) {
                    return Some((&[], inner.clone(), true));
                }
            }
            Some((&[], other.clone(), false))
        }
    }
}

fn unwrap_some_call(expr: &Expr) -> Option<&Expr> {
    let Expr::Call(ec) = unwrap_expr(expr) else {
        return None;
    };
    if ec.args.len() != 1 {
        return None;
    }
    let is_some = matches!(
        unwrap_expr(&ec.func),
        Expr::Path(p) if p.path.segments.last().is_some_and(|s| s.ident == "Some")
    );
    if is_some {
        Some(&ec.args[0])
    } else {
        None
    }
}

fn classify_loop_item_expr(
    expr: &Expr,
    env: &BindingEnv,
    helper_mode: HelperReturnMode,
) -> Option<LoopItemKind> {
    match unwrap_expr(expr) {
        Expr::Macro(mac) if is_rsx_macro(mac) => {
            let node = rsx::parse_rsx_tokens(mac.mac.tokens.clone()).ok()?;
            match node {
                RsxNode::Component(comp) if comp.key.is_some() => {
                    Some(LoopItemKind::KeyedComponent(comp))
                }
                RsxNode::Html(el) if html_eligible_for_inline_keyed_cache(&el, env) => {
                    Some(LoopItemKind::KeyedHtml(el))
                }
                _ => None,
            }
        }
        Expr::Call(call) if helper_mode != HelperReturnMode::None => {
            if is_plain_element_helper_call(call, env) {
                Some(LoopItemKind::PlainHelper(call.clone()))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn html_eligible_for_inline_keyed_cache(el: &HtmlElement, env: &BindingEnv) -> bool {
    el.key.is_some()
        && !el.attrs.iter().any(|a| matches!(a, HtmlAttr::Spread(_)))
        && !html_element_is_impure_deep(el, env)
}

fn html_element_is_impure_deep(el: &HtmlElement, env: &BindingEnv) -> bool {
    let key_impure = el.key.as_ref().is_some_and(|k| match k {
        KeyValue::Expr(e) => expr_is_impure(e, env, false) || expr_has_hook(e),
        KeyValue::Lit(_) => false,
    });
    let attrs_impure = el.attrs.iter().any(|a| match a {
        HtmlAttr::Prop {
            value: AttrValue::Expr(e),
            ..
        } => expr_is_impure(e, env, false) || expr_has_hook(e),
        HtmlAttr::Prop { .. } => false,
        HtmlAttr::Event { handler, .. } => {
            expr_is_impure(handler, env, true) || expr_has_hook(handler)
        }
        HtmlAttr::Spread(_) => true,
    });
    key_impure || attrs_impure || el.children.iter().any(|c| rsx_child_is_impure(c, env))
}

fn component_needs_children_cache(comp: &ComponentElement, env: &BindingEnv) -> bool {
    !comp.children.is_empty()
        && !rsx::is_boundary_component(comp)
        && !comp.children.iter().any(|c| rsx_child_is_impure(c, env))
}

fn is_plain_element_helper_call(call: &ExprCall, env: &BindingEnv) -> bool {
    if call.args.is_empty() || is_trivial_constructor_call(call) || is_deferred_closure_call(call) {
        return false;
    }
    let Expr::Path(p) = unwrap_expr(&call.func) else {
        return false;
    };
    if p.qself.is_some() {
        return false;
    }
    let Some(last) = p.path.segments.last() else {
        return false;
    };
    let name = last.ident.to_string();
    if name.starts_with("use_")
        || !name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c == '_')
    {
        return false;
    }
    let impure = env.impure_locals();
    let setters = env.setter_locals();
    let known = env.known_locals();
    for arg in &call.args {
        if expr_has_hook(arg) || expr_is_impure(arg, env, false) || expr_has_mut_ref_or_closure(arg)
        {
            return false;
        }
        for place in collect_free_places_expr(arg, &known) {
            let root = place.root_name();
            if impure.contains(&root) || setters.contains(&root) {
                return false;
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------------------------
// Item codegen: KeyedComponent (+ companion children cache), Inline Keyed HTML, Plain Helper Fn
// ---------------------------------------------------------------------------------------------

fn expand_keyed_component_call(
    comp: &ComponentElement,
    active_ref: &Ident,
    active_ch_ref: Option<&Ident>,
    scope: &ItemScope<'_>,
) -> Option<TokenStream> {
    let key = comp.key.as_ref()?;
    let mut plain = PlainExpander::default();
    let key_expr = rsx::expand_key_val(key, &mut plain);
    let path = &comp.path;

    let Some(ch_ref) = active_ch_ref else {
        let built_props = rsx::expand_component_props(comp, &mut plain);
        return Some(quote! {
            #path::__mires_render_keyed_cached(#active_ref, #key_expr, #built_props)
        });
    };

    let key_ident = Ident::new("__mires_key", Span::mixed_site());
    let children_block =
        expand_cached_component_children(&comp.children, &key_ident, ch_ref, scope)?;
    let built_props = rsx::expand_component_props_with_children(comp, children_block, &mut plain);

    Some(quote! {{
        let #key_ident = #key_expr;
        #path::__mires_render_keyed_cached(#active_ref, #key_ident, #built_props)
    }})
}

fn expand_cached_component_children(
    children: &[RsxChild],
    key_ident: &Ident,
    ch_ref: &Ident,
    scope: &ItemScope<'_>,
) -> Option<TokenStream> {
    let mut rewritten_children = clone_rsx_children(children);
    let mut hoister = MixedHoister {
        outer_known: scope.outer_known,
        loop_locals: scope.loop_locals,
        next_idx: 0,
        stmts: Vec::new(),
        deps: Vec::new(),
    };
    for child in &mut rewritten_children {
        hoister.hoist_in_child(child);
    }

    let deps = collect_item_deps_from_children(&rewritten_children, &hoister.deps, scope)?;

    let mut plain = PlainExpander::default();
    let build_children = rsx::expand_children_to_react_node(&rewritten_children, &mut plain);

    let prev_ident = Ident::new("__mires_ch_prev", Span::mixed_site());
    let (check_stmts, hit_cond, encode_stmts, entry_elems) =
        emit_keyed_dep_checks(&deps, &prev_ident, 1);

    let mut all_entry = Vec::with_capacity(1 + entry_elems.len());
    all_entry.push(quote! { __mires_ch_node.as_value() });
    all_entry.extend(entry_elems);
    let entry_arr = emit_js_array_expr(&all_entry);
    let hoisted_stmts = &hoister.stmts;

    Some(quote! {{
        #(#hoisted_stmts)*
        let #prev_ident = #ch_ref.get_prev(#key_ident);
        #(#check_stmts)*
        if #hit_cond {
            #ch_ref.touch_hit(#key_ident);
            ::mires_react::__private::ReactNode::from_value(
                ::mires_react::__private::mires::js_slot_get(#prev_ident, 0u32),
            )
        } else {
            #(#encode_stmts)*
            let __mires_ch_node: ::mires_react::__private::ReactNode = #build_children;
            #ch_ref.put_next(#key_ident, #entry_arr);
            __mires_ch_node
        }
    }})
}

fn expand_inline_keyed_html(
    el: &HtmlElement,
    setup_stmts: &[Stmt],
    active_ref: &Ident,
    scope: &ItemScope<'_>,
) -> Option<TokenStream> {
    let key = el.key.as_ref()?;
    let mut rewritten_el = clone_html_element(el);
    let mut hoister = MixedHoister {
        outer_known: scope.outer_known,
        loop_locals: scope.loop_locals,
        next_idx: 0,
        stmts: Vec::new(),
        deps: Vec::new(),
    };
    hoister.hoist_in_html(&mut rewritten_el);

    let deps = collect_item_deps_from_html(&rewritten_el, &hoister.deps, scope)?;

    let mut hit_setup_stmts: Vec<&Stmt> = Vec::new();
    let mut miss_setup_stmts: Vec<&Stmt> = Vec::new();
    let closure_names: BTreeSet<String> = scope.local_closures.keys().cloned().collect();
    if let KeyValue::Expr(ke) = key {
        if !closure_names.is_empty() && !collect_free_places_expr(ke, &closure_names).is_empty() {
            return None;
        }
    }
    for stmt in setup_stmts {
        if let Stmt::Local(loc) = stmt {
            let mut ids = Vec::new();
            collect_pat_idents(&loc.pat, &mut ids);
            if ids.len() == 1 && closure_names.contains(&ids[0].0.to_string()) {
                miss_setup_stmts.push(stmt);
                continue;
            }
            if !closure_names.is_empty()
                && loc
                    .init
                    .as_ref()
                    .is_some_and(|i| !collect_free_places_expr(&i.expr, &closure_names).is_empty())
            {
                return None;
            }
        }
        hit_setup_stmts.push(stmt);
    }

    let mut plain = PlainExpander::default();
    let key_expr = rsx::expand_key_val(key, &mut plain);
    let key_ident = Ident::new("__mires_key", Span::mixed_site());
    let prev_ident = Ident::new("__mires_prev", Span::mixed_site());
    let build_el = rsx::expand_html_with_precomputed_key(&rewritten_el, &key_ident, &mut plain);

    let (check_stmts, hit_cond, encode_stmts, entry_elems) =
        emit_keyed_dep_checks(&deps, &prev_ident, 1);

    let mut all_entry = Vec::with_capacity(1 + entry_elems.len());
    all_entry.push(quote! { __mires_el.as_value() });
    all_entry.extend(entry_elems);
    let entry_arr = emit_js_array_expr(&all_entry);
    let hoisted_stmts = &hoister.stmts;

    Some(quote! {{
        #(#hit_setup_stmts)*
        #(#hoisted_stmts)*
        let #key_ident = #key_expr;
        let #prev_ident = #active_ref.get_prev(#key_ident);
        #(#check_stmts)*
        if #hit_cond {
            #active_ref.touch_hit(#key_ident);
            ::mires_react::__private::KeyedCache::entry_element(#prev_ident)
        } else {
            #(#encode_stmts)*
            #(#miss_setup_stmts)*
            let __mires_el = #build_el;
            #active_ref.put_next(#key_ident, #entry_arr);
            __mires_el
        }
    }})
}

fn expand_helper_fn_cached(
    call: &ExprCall,
    setup_stmts: &[Stmt],
    active_ref: &Ident,
    kidx_ref: &Ident,
    helper_mode: HelperReturnMode,
) -> Option<TokenStream> {
    let func = &call.func;
    let arg_idents: Vec<Ident> = (0..call.args.len())
        .map(|i| format_ident!("__mires_a{i}", span = Span::mixed_site()))
        .collect();
    let arg_binds = arg_idents
        .iter()
        .zip(call.args.iter())
        .map(|(id, arg)| quote! { let #id = #arg; });
    let dep_places: Vec<DepPlace> = arg_idents.iter().cloned().map(DepPlace::Ident).collect();

    let key_ident = Ident::new("__mires_key", Span::mixed_site());
    let prev_ident = Ident::new("__mires_prev", Span::mixed_site());
    let (check_stmts, hit_cond, encode_stmts, entry_elems) =
        emit_keyed_dep_checks(&dep_places, &prev_ident, 1);

    let (slot_import, hit_return, el_encode) = match helper_mode {
        HelperReturnMode::ExplicitElement => (
            quote! {},
            quote! { ::mires_react::__private::KeyedCache::entry_element(#prev_ident) },
            quote! { __mires_el.as_value() },
        ),
        HelperReturnMode::RsxChildFlow => (
            quote! {
                #[allow(
                    unused_imports,
                    reason = "autoref fallback trait for keyed helper return slot"
                )]
                use ::mires_react::__private::MemoSlotBoxed as _;
            },
            quote! {
                ::mires_react::__private::MemoSlotProbe::new().decode_slot(
                    ::mires_react::__private::mires::js_slot_get(#prev_ident, 0u32),
                )
            },
            quote! {
                ::mires_react::__private::MemoSlotProbe::for_val(&__mires_el).encode_slot(&__mires_el)
            },
        ),
        HelperReturnMode::None => return None,
    };

    let mut all_entry = Vec::with_capacity(1 + entry_elems.len());
    all_entry.push(el_encode);
    all_entry.extend(entry_elems);
    let entry_arr = emit_js_array_expr(&all_entry);

    Some(quote! {{
        #slot_import
        #(#setup_stmts)*
        #(#arg_binds)*
        let __mires_idx = #kidx_ref.get();
        #kidx_ref.set(__mires_idx.wrapping_add(1u32));
        let #key_ident = ::mires_react::__private::into_key(__mires_idx);
        let #prev_ident = #active_ref.get_prev(#key_ident);
        #(#check_stmts)*
        if #hit_cond {
            #active_ref.touch_hit(#key_ident);
            #hit_return
        } else {
            #(#encode_stmts)*
            let __mires_el = #func(#(#arg_idents),*);
            #active_ref.put_next(#key_ident, #entry_arr);
            __mires_el
        }
    }})
}

fn emit_keyed_dep_checks(
    deps: &[DepPlace],
    prev_ident: &Ident,
    slot_offset: u32,
) -> (
    Vec<TokenStream>,
    TokenStream,
    Vec<TokenStream>,
    Vec<TokenStream>,
) {
    let check_vars: Vec<Ident> = (0..deps.len())
        .map(|i| format_ident!("__mires_c{i}", span = Span::mixed_site()))
        .collect();
    let enc_vars: Vec<Ident> = (0..deps.len())
        .map(|i| format_ident!("__mires_e{i}", span = Span::mixed_site()))
        .collect();

    let check_stmts: Vec<TokenStream> = deps
        .iter()
        .zip(&check_vars)
        .enumerate()
        .map(|(i, (dep, cv))| {
            let slot = slot_offset + (i as u32);
            let expr = dep.to_expr_tokens();
            quote! {
                let #cv = ::mires_react::__private::memo_eq_probe(&#expr)
                    .check_entry(#prev_ident, #slot);
            }
        })
        .collect();

    let hit_cond = if check_vars.is_empty() {
        quote! { !#prev_ident.is_undefined() }
    } else {
        quote! { !#prev_ident.is_undefined() && #(!#check_vars.is_dirty())&&* }
    };

    let encode_stmts: Vec<TokenStream> = deps
        .iter()
        .enumerate()
        .map(|(i, dep)| {
            let slot = slot_offset + (i as u32);
            let expr = dep.to_expr_tokens();
            let cv = &check_vars[i];
            let ev = &enc_vars[i];
            quote! {
                let #ev = ::mires_react::__private::memo_eq_probe(&#expr)
                    .encode_entry(#prev_ident, #slot, #cv);
            }
        })
        .collect();

    let entry_elems: Vec<TokenStream> = enc_vars.iter().map(|ev| quote! { #ev }).collect();
    (check_stmts, hit_cond, encode_stmts, entry_elems)
}

// ---------------------------------------------------------------------------------------------
// Smart per-item dep collection & cheap loop+outer expression hoisting
// ---------------------------------------------------------------------------------------------

fn collect_item_deps_from_html(
    el: &HtmlElement,
    hoisted_deps: &[DepPlace],
    scope: &ItemScope<'_>,
) -> Option<Vec<DepPlace>> {
    let mut all_known = scope.outer_known.clone();
    all_known.extend(scope.loop_locals.iter().cloned());
    for hd in hoisted_deps {
        all_known.insert(hd.root_name());
    }
    let raw = collect_free_places_rsx_html_body(el, &all_known);
    finalize_item_deps(
        raw,
        hoisted_deps,
        scope.env,
        &all_known,
        scope.local_closures,
    )
}

fn collect_item_deps_from_children(
    children: &[RsxChild],
    hoisted_deps: &[DepPlace],
    scope: &ItemScope<'_>,
) -> Option<Vec<DepPlace>> {
    let mut all_known = scope.outer_known.clone();
    all_known.extend(scope.loop_locals.iter().cloned());
    for hd in hoisted_deps {
        all_known.insert(hd.root_name());
    }
    let raw = collect_free_places_rsx_children(children, &all_known);
    finalize_item_deps(
        raw,
        hoisted_deps,
        scope.env,
        &all_known,
        scope.local_closures,
    )
}

fn finalize_item_deps(
    raw: Vec<DepPlace>,
    hoisted_deps: &[DepPlace],
    env: &BindingEnv,
    all_known: &BTreeSet<String>,
    local_closures: &BTreeMap<String, Expr>,
) -> Option<Vec<DepPlace>> {
    let stable = env.stable_locals();
    let impure = env.impure_locals();
    let mut deps: Vec<DepPlace> = Vec::new();
    for hd in hoisted_deps {
        push_unique_place(&mut deps, hd.clone());
    }
    for place in raw {
        let root = place.root_name();
        if impure.contains(&root) {
            return None;
        }
        if stable.contains(&root) {
            continue;
        }
        if let Some(cl_expr) = local_closures.get(&root) {
            for cp in collect_free_places_expr(cl_expr, all_known) {
                let croot = cp.root_name();
                if impure.contains(&croot) {
                    return None;
                }
                if !stable.contains(&croot) && !local_closures.contains_key(&croot) {
                    push_unique_place(&mut deps, cp);
                }
            }
            continue;
        }
        push_unique_place(&mut deps, place);
    }
    Some(deps)
}

impl MixedHoister<'_> {
    fn hoist_in_html(&mut self, el: &mut HtmlElement) {
        for attr in &mut el.attrs {
            if let HtmlAttr::Prop {
                value: AttrValue::Expr(expr),
                ..
            } = attr
            {
                self.try_hoist_expr(expr);
            }
        }
        for child in &mut el.children {
            self.hoist_in_child(child);
        }
    }

    fn hoist_in_child(&mut self, child: &mut RsxChild) {
        match child {
            RsxChild::Expr(expr) => self.try_hoist_expr(expr),
            RsxChild::Node(RsxNode::Html(sub)) => self.hoist_in_html(sub),
            RsxChild::Node(RsxNode::Fragment(frag)) => {
                for c in &mut frag.children {
                    self.hoist_in_child(c);
                }
            }
            RsxChild::If(rsx_if) => {
                if !matches!(unwrap_expr(&rsx_if.cond), Expr::Let(_)) {
                    self.try_hoist_expr(&mut rsx_if.cond);
                }
            }
            RsxChild::Node(RsxNode::Component(_)) | RsxChild::Text(_) | RsxChild::For(_) => {}
        }
    }

    fn try_hoist_expr(&mut self, expr: &mut Expr) {
        if !is_cheap_hoistable_expr(expr) {
            return;
        }
        let mut combined = self.outer_known.clone();
        combined.extend(self.loop_locals.iter().cloned());
        let places = collect_free_places_expr(expr, &combined);
        let uses_loop = places
            .iter()
            .any(|p| self.loop_locals.contains(&p.root_name()));
        let uses_outer = places.iter().any(|p| {
            !self.loop_locals.contains(&p.root_name()) && self.outer_known.contains(&p.root_name())
        });
        if !(uses_loop && uses_outer) {
            return;
        }
        let idx = self.next_idx;
        self.next_idx += 1;
        let kd_ident = format_ident!("__mires_kd_{idx}", span = Span::mixed_site());
        let orig = expr.clone();
        if let Ok(replacement) = syn::parse2::<Expr>(quote! { #kd_ident }) {
            self.stmts.push(quote! { let #kd_ident = #orig; });
            self.deps.push(DepPlace::Ident(kd_ident));
            *expr = replacement;
        }
    }
}

fn is_cheap_hoistable_expr(expr: &Expr) -> bool {
    match unwrap_expr(expr) {
        Expr::Lit(_) | Expr::Path(_) => true,
        Expr::Field(ef) => is_cheap_hoistable_expr(&ef.base),
        Expr::Unary(eu) => {
            matches!(eu.op, UnOp::Not(_) | UnOp::Neg(_)) && is_cheap_hoistable_expr(&eu.expr)
        }
        Expr::Binary(eb) => {
            matches!(
                eb.op,
                BinOp::Eq(_)
                    | BinOp::Ne(_)
                    | BinOp::Lt(_)
                    | BinOp::Le(_)
                    | BinOp::Gt(_)
                    | BinOp::Ge(_)
                    | BinOp::And(_)
                    | BinOp::Or(_)
            ) && is_cheap_hoistable_expr(&eb.left)
                && is_cheap_hoistable_expr(&eb.right)
        }
        Expr::Cast(ec) => is_cheap_hoistable_expr(&ec.expr),
        Expr::Reference(er) => er.mutability.is_none() && is_cheap_hoistable_expr(&er.expr),
        Expr::MethodCall(mc) => {
            matches!(
                mc.method.to_string().as_str(),
                "is_empty" | "len" | "contains" | "starts_with" | "ends_with"
            ) && is_cheap_hoistable_expr(&mc.receiver)
                && mc.args.iter().all(is_cheap_hoistable_expr)
        }
        Expr::If(ei) => {
            !matches!(unwrap_expr(&ei.cond), Expr::Let(_))
                && is_cheap_hoistable_expr(&ei.cond)
                && block_is_single_cheap_branch(&ei.then_branch)
                && ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| is_cheap_branch_expr(e))
        }
        _ => false,
    }
}

fn block_is_single_cheap_branch(block: &Block) -> bool {
    matches!(
        block.stmts.as_slice(),
        [Stmt::Expr(e, None)] if is_cheap_branch_expr(e)
    )
}

fn is_cheap_branch_expr(expr: &Expr) -> bool {
    match unwrap_expr(expr) {
        Expr::Lit(_) => true,
        Expr::Block(eb) => eb.label.is_none() && block_is_single_cheap_branch(&eb.block),
        Expr::If(ei) => {
            !matches!(unwrap_expr(&ei.cond), Expr::Let(_))
                && is_cheap_hoistable_expr(&ei.cond)
                && block_is_single_cheap_branch(&ei.then_branch)
                && ei
                    .else_branch
                    .as_ref()
                    .is_some_and(|(_, e)| is_cheap_branch_expr(e))
        }
        Expr::Unary(eu) => {
            matches!(eu.op, UnOp::Not(_) | UnOp::Neg(_)) && is_cheap_branch_expr(&eu.expr)
        }
        Expr::Binary(_) => is_cheap_hoistable_expr(expr),
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------
// Small structural helpers
// ---------------------------------------------------------------------------------------------

pub(super) fn unwrap_expr_mut(mut expr: &mut Expr) -> &mut Expr {
    loop {
        match expr {
            Expr::Paren(p) => expr = &mut p.expr,
            Expr::Group(g) => expr = &mut g.expr,
            _ => return expr,
        }
    }
}

fn collect_has_vec_element_turbofish(mc: &syn::ExprMethodCall) -> bool {
    let Some(tf) = &mc.turbofish else {
        return false;
    };
    if tf.args.len() != 1 {
        return false;
    }
    matches!(
        tf.args.first(),
        Some(syn::GenericArgument::Type(ty)) if is_vec_element_type(ty)
    )
}

fn is_empty_vec_constructor(expr: &Expr) -> bool {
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
    if segs.len() < 2 {
        return false;
    }
    let owner = &segs[segs.len() - 2];
    let method = &segs[segs.len() - 1];
    owner == "Vec"
        && ((method == "new" && call.args.is_empty())
            || (method == "with_capacity" && call.args.len() == 1))
}

fn extract_mut_vec_binding(pat: &Pat) -> Option<(Ident, bool)> {
    match pat {
        Pat::Type(pt) => {
            let is_el = is_vec_element_type(&pt.ty);
            let Pat::Ident(pi) = pt.pat.as_ref() else {
                return None;
            };
            if pi.mutability.is_some() && pi.by_ref.is_none() && pi.subpat.is_none() {
                Some((pi.ident.clone(), is_el))
            } else {
                None
            }
        }
        Pat::Ident(pi) => {
            if pi.mutability.is_some() && pi.by_ref.is_none() && pi.subpat.is_none() {
                Some((pi.ident.clone(), false))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_local_ident(stmt: &Stmt) -> Option<String> {
    let Stmt::Local(loc) = stmt else {
        return None;
    };
    match unwrap_pat(&loc.pat) {
        Pat::Ident(pi) => Some(pi.ident.to_string()),
        _ => None,
    }
}

fn is_ident_expr(expr: &Expr, name: &str) -> bool {
    matches!(
        unwrap_expr(expr),
        Expr::Path(p)
            if p.qself.is_none()
                && p.path.leading_colon.is_none()
                && p.path.segments.len() == 1
                && p.path.segments[0].ident == name
    )
}

fn split_for_push_body<'a>(body: &'a Block, vec_ident: &Ident) -> Option<(&'a [Stmt], &'a Expr)> {
    let (last, init) = body.stmts.split_last()?;
    let Stmt::Expr(Expr::MethodCall(mc), _) = last else {
        return None;
    };
    if mc.method != "push" || mc.args.len() != 1 {
        return None;
    }
    if !is_ident_expr(&mc.receiver, &vec_ident.to_string()) {
        return None;
    }
    Some((init, &mc.args[0]))
}

fn setup_stmts_are_pure_locals(stmts: &[Stmt], env: &BindingEnv) -> bool {
    stmts.iter().all(|stmt| {
        let Stmt::Local(Local {
            init: Some(init),
            pat,
            ..
        }) = stmt
        else {
            return false;
        };
        if init.diverge.is_some() || stmt_has_hook(stmt) || stmt_has_early_return(stmt) {
            return false;
        }
        let mut ids = Vec::new();
        collect_pat_idents(pat, &mut ids);
        if ids.iter().any(|(_, is_mut)| *is_mut) {
            return false;
        }
        let is_closure = matches!(unwrap_expr(&init.expr), Expr::Closure(_));
        !expr_is_impure(&init.expr, env, is_closure)
    })
}

fn collect_setup_locals(
    stmts: &[Stmt],
    loop_locals: &mut BTreeSet<String>,
) -> BTreeMap<String, Expr> {
    let mut closures = BTreeMap::new();
    for stmt in stmts {
        if let Stmt::Local(loc) = stmt {
            let mut ids = Vec::new();
            collect_pat_idents(&loc.pat, &mut ids);
            for (id, _) in &ids {
                loop_locals.insert(id.to_string());
            }
            if ids.len() == 1 {
                if let Some(init) = &loc.init {
                    if matches!(unwrap_expr(&init.expr), Expr::Closure(_)) {
                        closures.insert(ids[0].0.to_string(), (*init.expr).clone());
                    }
                }
            }
        }
    }
    closures
}

fn clone_html_element(el: &HtmlElement) -> HtmlElement {
    HtmlElement {
        tag: el.tag.clone(),
        attrs: el
            .attrs
            .iter()
            .map(|a| match a {
                HtmlAttr::Prop { js_name, value } => HtmlAttr::Prop {
                    js_name: js_name.clone(),
                    value: clone_attr_value(value),
                },
                HtmlAttr::Event {
                    js_name,
                    event_kind,
                    handler,
                } => HtmlAttr::Event {
                    js_name: js_name.clone(),
                    event_kind: *event_kind,
                    handler: handler.clone(),
                },
                HtmlAttr::Spread(e) => HtmlAttr::Spread(e.clone()),
            })
            .collect(),
        key: el.key.as_ref().map(|k| match k {
            KeyValue::Lit(l) => KeyValue::Lit(l.clone()),
            KeyValue::Expr(e) => KeyValue::Expr(e.clone()),
        }),
        children: clone_rsx_children(&el.children),
    }
}

fn clone_attr_value(val: &AttrValue) -> AttrValue {
    match val {
        AttrValue::Lit(l) => AttrValue::Lit(l.clone()),
        AttrValue::Expr(e) => AttrValue::Expr(e.clone()),
        AttrValue::BoolTrue(s) => AttrValue::BoolTrue(*s),
    }
}

fn clone_rsx_node(node: &RsxNode) -> RsxNode {
    match node {
        RsxNode::Html(el) => RsxNode::Html(clone_html_element(el)),
        RsxNode::Component(c) => RsxNode::Component(ComponentElement {
            path: c.path.clone(),
            attrs: c
                .attrs
                .iter()
                .map(|a| match a {
                    rsx::ComponentAttr::Prop(p) => rsx::ComponentAttr::Prop(rsx::ComponentProp {
                        ident: p.ident.clone(),
                        value: clone_attr_value(&p.value),
                    }),
                    rsx::ComponentAttr::Spread(e) => rsx::ComponentAttr::Spread(e.clone()),
                })
                .collect(),
            key: c.key.as_ref().map(|k| match k {
                KeyValue::Lit(l) => KeyValue::Lit(l.clone()),
                KeyValue::Expr(e) => KeyValue::Expr(e.clone()),
            }),
            children: clone_rsx_children(&c.children),
        }),
        RsxNode::Fragment(f) => RsxNode::Fragment(rsx::Fragment {
            children: clone_rsx_children(&f.children),
        }),
    }
}

fn clone_rsx_if(rsx_if: &RsxIf) -> RsxIf {
    RsxIf {
        cond: rsx_if.cond.clone(),
        then_children: clone_rsx_children(&rsx_if.then_children),
        else_branch: rsx_if.else_branch.as_ref().map(|eb| match eb {
            RsxElse::ElseIf(nested) => RsxElse::ElseIf(Box::new(clone_rsx_if(nested))),
            RsxElse::Else(children) => RsxElse::Else(clone_rsx_children(children)),
        }),
    }
}

fn clone_rsx_children(children: &[RsxChild]) -> Vec<RsxChild> {
    children
        .iter()
        .map(|c| match c {
            RsxChild::Node(n) => RsxChild::Node(clone_rsx_node(n)),
            RsxChild::Expr(e) => RsxChild::Expr(e.clone()),
            RsxChild::Text(t) => RsxChild::Text(t.clone()),
            RsxChild::If(i) => RsxChild::If(clone_rsx_if(i)),
            RsxChild::For(f) => RsxChild::For(RsxFor {
                pat: f.pat.clone(),
                iter: f.iter.clone(),
                body: clone_rsx_children(&f.body),
            }),
        })
        .collect()
}
