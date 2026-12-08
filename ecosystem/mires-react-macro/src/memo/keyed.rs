//! Keyed-list (`collect::<Vec<Node>>()`) child-cache rewriting inside memoized components.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{Block, Expr, ExprCall, Ident, Stmt};

use crate::rsx::{self, ComponentElement, PlainExpander, RsxNode};

use super::bindings::is_callback_new_call;
use super::places::{is_rsx_macro, path_ends_with, unwrap_expr};
use super::SlotAlloc;

pub(super) enum KeyedCacheSource<'a> {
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
pub(super) fn rewrite_keyed_lists_in_expr(
    expr: &mut Expr,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) {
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

pub(super) fn rewrite_keyed_block(block: &mut Block, src: &mut KeyedCacheSource<'_>) {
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

pub(super) fn is_deferred_closure_call(call: &ExprCall) -> bool {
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

pub(super) fn rewrite_keyed_expr(expr: &mut Expr, src: &mut KeyedCacheSource<'_>) {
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

pub(super) fn try_rewrite_keyed_collect(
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

pub(super) fn unwrap_expr_mut(mut expr: &mut Expr) -> &mut Expr {
    loop {
        match expr {
            Expr::Paren(p) => expr = &mut p.expr,
            Expr::Group(g) => expr = &mut g.expr,
            _ => return expr,
        }
    }
}

pub(super) fn rsx_tokens_are_keyed_component(tokens: TokenStream) -> bool {
    matches!(
        rsx::parse_rsx_tokens(tokens),
        Ok(RsxNode::Component(ComponentElement { key: Some(_), .. }))
    )
}

pub(super) fn closure_body_has_tail_keyed_component(expr: &Expr) -> bool {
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

pub(super) fn expand_keyed_component_cached(
    tokens: TokenStream,
    active_ref_ident: &Ident,
) -> Option<Expr> {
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

pub(super) fn rewrite_tail_keyed_component_in_expr(expr: &mut Expr, active_ref_ident: &Ident) {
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
