//! Raw-JS-prop decode caching and dirty-branch sinking for `#[component(export)]` under
//! `#[cfg(mires)]`.

use std::collections::{BTreeMap, BTreeSet};

use proc_macro2::Span;
use quote::quote;
use syn::{Block, Expr, Ident, Stmt};

use super::places::{collect_pat_idents, unwrap_expr, PlaceCollector};
use super::purity::{block_has_hook, contains_early_return, stmt_has_render_side_effect};
use super::transform::{transform_stmt_list, KeyedMode};
use super::{BindingEnv, ExportMemoParam, SlotAlloc};

/// Transforms an exported component's inlined body into raw-JS-prop-checked memoized code,
/// sinking expensive prop decodes into dirty branches whenever possible.
pub(super) fn apply_export_memo_body(
    block: &mut Box<Block>,
    params: &[ExportMemoParam<'_>],
    cache_name: &str,
) -> bool {
    let has_hooks = block_has_hook(block);
    let has_early_return = contains_early_return(block);
    let cache_ident = Ident::new(cache_name, Span::mixed_site());
    let param_names: BTreeSet<String> = params.iter().map(|p| p.ident.to_string()).collect();

    // Only split leading expression statements that do NOT reference any param (e.g. `bump_counter`).
    let leading_end = if !has_hooks && !has_early_return && !params.is_empty() {
        let count = block
            .stmts
            .iter()
            .take_while(|stmt| {
                if !matches!(stmt, Stmt::Expr(_, Some(_))) {
                    return false;
                }
                let mut col = PlaceCollector::new(&param_names);
                col.visit_stmt(stmt);
                col.places.is_empty()
            })
            .count();
        if count < block.stmts.len() {
            count
        } else {
            0
        }
    } else {
        0
    };

    let orig_stmts = core::mem::take(&mut block.stmts);
    let leading_stmts = orig_stmts[..leading_end].to_vec();
    let body_orig = orig_stmts[leading_end..].to_vec();

    let mut env = BindingEnv::new_for_export(params, &body_orig);
    let mut alloc = SlotAlloc::default();
    let mut keyed_mode = KeyedMode::MemoSlot;

    let mut transformed_body = transform_stmt_list(
        body_orig.clone(),
        &mut env,
        &mut alloc,
        &cache_ident,
        &mut keyed_mode,
        true,
    );

    let used_indices =
        sink_export_prop_decodes(&mut transformed_body, params, &mut alloc, &cache_ident);
    let used_params: Vec<&ExportMemoParam<'_>> =
        used_indices.into_iter().map(|i| &params[i]).collect();

    let inner_stmts = transformed_body;

    let can_outer_gate = !has_hooks
        && !has_early_return
        && !params.is_empty()
        && !body_orig
            .iter()
            .any(|s| stmt_has_render_side_effect(s, &env));

    let mut final_stmts = if can_outer_gate {
        let gated =
            emit_raw_whole_component_gate(&used_params, inner_stmts, &mut alloc, &cache_ident);
        let mut out = leading_stmts;
        out.push(gated);
        out
    } else {
        let mut out = leading_stmts;
        out.extend(inner_stmts);
        out
    };

    if alloc.count() > 0 {
        let total = alloc.count();
        let cache_stmt: Stmt = syn::parse_quote! {
            #[allow(
                unused_variables,
                reason = "memo cache slots may be gated by cfg attributes"
            )]
            let #cache_ident = ::mires_react::__private::MemoCache::new(#total);
        };
        final_stmts.insert(0, cache_stmt);
    }

    block.stmts = final_stmts;
    true
}

/// Scans `stmts` for exported parameter references and injects/prepends optimal raw-JS-prop
/// decodes (sinking single-dep expensive props into dirty branches and caching multi-site ones).
/// Returns indices into `params` for parameters actually referenced in `stmts`.
pub(crate) fn sink_export_prop_decodes(
    stmts: &mut Vec<Stmt>,
    params: &[ExportMemoParam<'_>],
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> Vec<usize> {
    let param_names: BTreeSet<String> = params.iter().map(|p| p.ident.to_string()).collect();
    let raw_to_param: BTreeMap<String, String> = params
        .iter()
        .map(|p| (p.raw_ident.to_string(), p.ident.to_string()))
        .collect();

    let mut scanner = UsageScanner::new(&param_names, &raw_to_param);
    scanner.scan_stmts(stmts);

    let mut top_decodes: Vec<Stmt> = Vec::new();
    let mut site_injections: BTreeMap<usize, Vec<Stmt>> = BTreeMap::new();
    let mut used_indices: Vec<usize> = Vec::new();

    for (idx, param) in params.iter().enumerate() {
        let name = param.ident.to_string();
        let used_outside = scanner.used_outside.contains(&name);
        let raw_sites = scanner
            .used_in_sites
            .get(&name)
            .cloned()
            .unwrap_or_default();
        let pruned_sites = prune_nested_sites(&raw_sites, &scanner.site_parents);
        let is_used = used_outside || !pruned_sites.is_empty();

        if is_used {
            used_indices.push(idx);
        }

        if !param.is_cheap_o1 && !param.is_mut {
            if !is_used {
                continue;
            }
            if !used_outside && pruned_sites.len() == 1 {
                let site_id = *pruned_sites.iter().next().expect("non-empty site set");
                let single_match = scanner
                    .site_single_raw_dep
                    .get(&site_id)
                    .is_some_and(|dep| dep == &name);
                if single_match {
                    site_injections
                        .entry(site_id)
                        .or_default()
                        .push(emit_direct_decode_stmt(param));
                    continue;
                }
            }
            if !used_outside && !pruned_sites.is_empty() {
                let dec_dep = alloc.alloc_dep();
                let dec_val = alloc.alloc_value();
                let stmt = emit_cached_decode_stmt(param, cache_ident, dec_dep.0, dec_val.0);
                for site_id in pruned_sites {
                    site_injections
                        .entry(site_id)
                        .or_default()
                        .push(stmt.clone());
                }
                continue;
            }
            let dec_dep = alloc.alloc_dep();
            let dec_val = alloc.alloc_value();
            top_decodes.push(emit_cached_decode_stmt(
                param,
                cache_ident,
                dec_dep.0,
                dec_val.0,
            ));
        } else if is_used || param.is_mut {
            if param.is_cheap_o1 {
                top_decodes.push(emit_direct_decode_stmt(param));
            } else {
                let dec_dep = alloc.alloc_dep();
                let dec_val = alloc.alloc_value();
                top_decodes.push(emit_cached_decode_stmt(
                    param,
                    cache_ident,
                    dec_dep.0,
                    dec_val.0,
                ));
            }
        }
    }

    if !site_injections.is_empty() {
        let mut injector = SiteInjector {
            next_site: 0,
            injections: &site_injections,
        };
        injector.inject_stmts(stmts);
    }

    if !top_decodes.is_empty() {
        top_decodes.append(stmts);
        *stmts = top_decodes;
    }

    used_indices
}

fn emit_direct_decode_stmt(param: &ExportMemoParam<'_>) -> Stmt {
    let id = &param.ident;
    let ty = param.ty;
    let field_ty = &param.decode_field_ty;
    let raw_ident = &param.raw_ident;
    let mut_kw = if param.is_mut {
        quote! { mut }
    } else {
        quote! {}
    };
    let decoded = param
        .wrap
        .wrap(quote! { ::mires_react::__private::export_decode_prop::<#field_ty>(#raw_ident) });
    syn::parse_quote! {
        let #mut_kw #id: #ty = #decoded;
    }
}

fn emit_cached_decode_stmt(
    param: &ExportMemoParam<'_>,
    cache_ident: &Ident,
    dep_slot: u32,
    val_slot: u32,
) -> Stmt {
    let id = &param.ident;
    let ty = param.ty;
    let field_ty = &param.decode_field_ty;
    let raw_ident = &param.raw_ident;
    let mut_kw = if param.is_mut {
        quote! { mut }
    } else {
        quote! {}
    };
    let decoded = param.wrap.wrap(quote! {
        ::mires_react::__private::export_decode_probe::<#field_ty>().decode_cached(
            #cache_ident,
            ::mires_react::__private::DepSlot::new(#dep_slot),
            ::mires_react::__private::ValueSlot::new(#val_slot),
            #raw_ident,
        )
    });
    syn::parse_quote! {
        let #mut_kw #id: #ty = #decoded;
    }
}

fn emit_raw_whole_component_gate(
    used_params: &[&ExportMemoParam<'_>],
    inner_stmts: Vec<Stmt>,
    alloc: &mut SlotAlloc,
    cache_ident: &Ident,
) -> Stmt {
    if used_params.is_empty() {
        let out_slot = alloc.alloc_value().0;
        return syn::parse_quote! {
            {
                let __mires_slot =
                    ::mires_react::__private::ValueSlot::<::mires_react::__private::Element>::new(#out_slot);
                if #cache_ident.is_sentinel(__mires_slot) {
                    let __mires_el: ::mires_react::__private::Element = { #(#inner_stmts)* };
                    #cache_ident.set_element(__mires_slot, __mires_el);
                    __mires_el
                } else {
                    #cache_ident.get_element(__mires_slot)
                }
            }
        };
    }

    let dep_slots: Vec<u32> = used_params.iter().map(|_| alloc.alloc_dep().0).collect();
    let out_slot = alloc.alloc_value().0;
    let dirty_vars: Vec<Ident> = (0..used_params.len())
        .map(|i| quote::format_ident!("__mires_rd{i}", span = Span::mixed_site()))
        .collect();

    let check_stmts = used_params
        .iter()
        .zip(&dep_slots)
        .zip(&dirty_vars)
        .map(|((p, slot), dv)| {
            let raw = &p.raw_ident;
            quote! {
                let #dv = #cache_ident.dep_changed(::mires_react::__private::DepSlot::new(#slot), #raw);
            }
        });
    let store_stmts = used_params
        .iter()
        .zip(&dep_slots)
        .zip(&dirty_vars)
        .map(|((p, slot), dv)| {
            let raw = &p.raw_ident;
            quote! {
                if #dv {
                    #cache_ident.set_dep(::mires_react::__private::DepSlot::new(#slot), #raw);
                }
            }
        });

    syn::parse_quote! {
        {
            #(#check_stmts)*
            if #(#dirty_vars)||* {
                #(#store_stmts)*
                let __mires_el: ::mires_react::__private::Element = { #(#inner_stmts)* };
                #cache_ident.set_element(::mires_react::__private::ValueSlot::new(#out_slot), __mires_el);
                __mires_el
            } else {
                #cache_ident.get_element(::mires_react::__private::ValueSlot::new(#out_slot))
            }
        }
    }
}

fn prune_nested_sites(
    sites: &BTreeSet<usize>,
    parents: &BTreeMap<usize, Option<usize>>,
) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    for &site in sites {
        let mut cur = parents.get(&site).copied().flatten();
        let mut has_ancestor = false;
        while let Some(p) = cur {
            if sites.contains(&p) {
                has_ancestor = true;
                break;
            }
            cur = parents.get(&p).copied().flatten();
        }
        if !has_ancestor {
            out.insert(site);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Memo dirty-branch recognition, usage scanning, and decode injection
// ---------------------------------------------------------------------------------------------

fn extract_memo_eval_closure_block(expr: &Expr) -> Option<(&Block, &[Expr])> {
    if let Expr::MethodCall(mc) = unwrap_expr(expr) {
        if mc.method == "eval_slot" {
            if let Expr::Call(call) = unwrap_expr(&mc.receiver) {
                if let Expr::Path(p) = unwrap_expr(&call.func) {
                    if p.path
                        .segments
                        .last()
                        .is_some_and(|s| s.ident == "memo_eval_probe")
                        && call.args.len() == 1
                    {
                        if let Expr::Closure(cl) = unwrap_expr(&call.args[0]) {
                            if let Expr::Block(eb) = unwrap_expr(&cl.body) {
                                return Some((&eb.block, &[]));
                            }
                        }
                    }
                }
            }
        }
    }
    if let Expr::Block(outer) = unwrap_expr(expr) {
        if outer.block.stmts.len() == 2 {
            if let (Stmt::Local(loc), Stmt::Expr(tail, None)) =
                (&outer.block.stmts[0], &outer.block.stmts[1])
            {
                if let (Some(init), Expr::MethodCall(mc)) = (&loc.init, unwrap_expr(tail)) {
                    if mc.method == "eval_slot" {
                        if let Expr::Call(call) = unwrap_expr(&mc.receiver) {
                            if let Expr::Path(p) = unwrap_expr(&call.func) {
                                if p.path
                                    .segments
                                    .last()
                                    .is_some_and(|s| s.ident == "memo_eval_probe_for")
                                {
                                    if let Expr::Closure(cl) = unwrap_expr(&init.expr) {
                                        if let Expr::Block(eb) = unwrap_expr(&cl.body) {
                                            return Some((&eb.block, &[]));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn is_memo_eval_probe_call(expr: &Expr) -> bool {
    extract_memo_eval_closure_block(expr).is_some()
}

fn is_rsx_dynamic_cache_if(ei: &syn::ExprIf) -> bool {
    let Some((_, else_expr)) = &ei.else_branch else {
        return false;
    };
    let Expr::Block(eb) = unwrap_expr(else_expr) else {
        return false;
    };
    let [Stmt::Expr(Expr::MethodCall(mc), None)] = eb.block.stmts.as_slice() else {
        return false;
    };
    mc.method == "get_element"
}

fn is_dom_dirty_gate_if(ei: &syn::ExprIf) -> bool {
    ei.else_branch.is_none() && expr_has_force_patch_root(&ei.cond)
}

fn expr_has_force_patch_root(expr: &Expr) -> bool {
    match unwrap_expr(expr) {
        Expr::Path(p) => {
            p.qself.is_none()
                && p.path.leading_colon.is_none()
                && p.path.segments.len() == 1
                && p.path.segments[0].ident == "__mires_force_patch"
        }
        Expr::Binary(eb) if matches!(eb.op, syn::BinOp::Or(_)) => {
            expr_has_force_patch_root(&eb.left)
        }
        _ => false,
    }
}

fn detect_single_raw_dep_in_block(
    stmts: &[Stmt],
    raw_to_param: &BTreeMap<String, String>,
) -> Option<String> {
    let mut dep_count = 0usize;
    let mut single_param: Option<String> = None;
    for stmt in stmts {
        let Stmt::Local(loc) = stmt else {
            continue;
        };
        let Some(init) = &loc.init else {
            continue;
        };
        count_dep_checks_in_expr(&init.expr, raw_to_param, &mut dep_count, &mut single_param);
    }
    if dep_count == 1 {
        single_param
    } else {
        None
    }
}

fn count_dep_checks_in_expr(
    expr: &Expr,
    raw_to_param: &BTreeMap<String, String>,
    dep_count: &mut usize,
    single_param: &mut Option<String>,
) {
    match unwrap_expr(expr) {
        Expr::MethodCall(mc) => {
            let mname = mc.method.to_string();
            if mname == "dep_changed" && mc.args.len() == 2 {
                *dep_count += 1;
                if let Expr::Path(p) = unwrap_expr(&mc.args[1]) {
                    if p.path.segments.len() == 1 {
                        let raw_name = p.path.segments[0].ident.to_string();
                        if let Some(param_name) = raw_to_param.get(&raw_name) {
                            *single_param = Some(param_name.clone());
                        }
                    }
                }
            } else if mname == "check_dep" || mname == "is_sentinel" {
                *dep_count += 1;
            }
            count_dep_checks_in_expr(&mc.receiver, raw_to_param, dep_count, single_param);
            for arg in &mc.args {
                count_dep_checks_in_expr(arg, raw_to_param, dep_count, single_param);
            }
        }
        Expr::Binary(eb) => {
            count_dep_checks_in_expr(&eb.left, raw_to_param, dep_count, single_param);
            count_dep_checks_in_expr(&eb.right, raw_to_param, dep_count, single_param);
        }
        Expr::If(ei) => {
            count_dep_checks_in_expr(&ei.cond, raw_to_param, dep_count, single_param);
            for s in &ei.then_branch.stmts {
                if let Stmt::Expr(e, _) = s {
                    count_dep_checks_in_expr(e, raw_to_param, dep_count, single_param);
                }
            }
            if let Some((_, e)) = &ei.else_branch {
                count_dep_checks_in_expr(e, raw_to_param, dep_count, single_param);
            }
        }
        _ => {}
    }
}

struct UsageScanner<'a> {
    params: &'a BTreeSet<String>,
    raw_to_param: &'a BTreeMap<String, String>,
    shadowed: Vec<BTreeSet<String>>,
    next_site: usize,
    site_stack: Vec<usize>,
    in_loop_depth: usize,
    used_outside: BTreeSet<String>,
    used_in_sites: BTreeMap<String, BTreeSet<usize>>,
    site_parents: BTreeMap<usize, Option<usize>>,
    site_single_raw_dep: BTreeMap<usize, String>,
}

impl<'a> UsageScanner<'a> {
    fn new(params: &'a BTreeSet<String>, raw_to_param: &'a BTreeMap<String, String>) -> Self {
        Self {
            params,
            raw_to_param,
            shadowed: vec![BTreeSet::new()],
            next_site: 0,
            site_stack: Vec::new(),
            in_loop_depth: 0,
            used_outside: BTreeSet::new(),
            used_in_sites: BTreeMap::new(),
            site_parents: BTreeMap::new(),
            site_single_raw_dep: BTreeMap::new(),
        }
    }

    fn is_free_param(&self, name: &str) -> bool {
        self.params.contains(name) && !self.shadowed.iter().any(|f| f.contains(name))
    }

    fn record_param_use(&mut self, name: &str) {
        if !self.is_free_param(name) {
            return;
        }
        if let Some(&site) = self.site_stack.last() {
            self.used_in_sites
                .entry(name.to_owned())
                .or_default()
                .insert(site);
        } else {
            self.used_outside.insert(name.to_owned());
        }
    }

    fn scan_stmts(&mut self, stmts: &[Stmt]) {
        let single_raw_dep = detect_single_raw_dep_in_block(stmts, self.raw_to_param);
        for (idx, stmt) in stmts.iter().enumerate() {
            let is_last = idx + 1 == stmts.len();
            self.scan_stmt(
                stmt,
                if is_last {
                    single_raw_dep.as_deref()
                } else {
                    None
                },
            );
        }
    }

    fn scan_stmt(&mut self, stmt: &Stmt, enclosing_single_raw_dep: Option<&str>) {
        match stmt {
            Stmt::Local(l) => {
                if let Some(init) = &l.init {
                    self.scan_expr(&init.expr, None);
                    if let Some((_, div)) = &init.diverge {
                        self.scan_expr(div, None);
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
            Stmt::Expr(e, _) => self.scan_expr(e, enclosing_single_raw_dep),
            Stmt::Macro(m) => {
                let mut col = PlaceCollector::new(self.params);
                col.visit_stmt(stmt);
                for place in col.places {
                    self.record_param_use(&place.root_name());
                }
                let _ = m;
            }
            Stmt::Item(_) => {}
        }
    }

    fn scan_block_with_shadow(&mut self, block: &Block) {
        self.shadowed.push(BTreeSet::new());
        self.scan_stmts(&block.stmts);
        self.shadowed.pop();
    }

    fn scan_expr(&mut self, expr: &Expr, enclosing_single_raw_dep: Option<&str>) {
        if self.in_loop_depth == 0 {
            if let Some((closure_block, _)) = extract_memo_eval_closure_block(expr) {
                let site_id = self.next_site;
                self.next_site += 1;
                self.site_parents
                    .insert(site_id, self.site_stack.last().copied());
                if let Some(dep) = enclosing_single_raw_dep {
                    self.site_single_raw_dep.insert(site_id, dep.to_owned());
                }
                self.site_stack.push(site_id);
                self.scan_block_with_shadow(closure_block);
                self.site_stack.pop();
                if let Expr::MethodCall(mc) = unwrap_expr(expr) {
                    for arg in &mc.args {
                        self.scan_expr(arg, None);
                    }
                } else if let Expr::Block(outer) = unwrap_expr(expr) {
                    if let Some(Stmt::Expr(tail, None)) = outer.block.stmts.get(1) {
                        if let Expr::MethodCall(mc) = unwrap_expr(tail) {
                            for arg in &mc.args {
                                self.scan_expr(arg, None);
                            }
                        }
                    }
                }
                return;
            }
        }

        if self.in_loop_depth == 0 {
            if let Expr::If(ei) = unwrap_expr(expr) {
                if is_rsx_dynamic_cache_if(ei) || is_dom_dirty_gate_if(ei) {
                    self.scan_expr(&ei.cond, None);
                    let site_id = self.next_site;
                    self.next_site += 1;
                    self.site_parents
                        .insert(site_id, self.site_stack.last().copied());
                    if let Some(dep) = enclosing_single_raw_dep {
                        self.site_single_raw_dep.insert(site_id, dep.to_owned());
                    }
                    self.site_stack.push(site_id);
                    self.scan_block_with_shadow(&ei.then_branch);
                    self.site_stack.pop();
                    if let Some((_, else_e)) = &ei.else_branch {
                        self.scan_expr(else_e, None);
                    }
                    return;
                }
            }
        }

        match expr {
            Expr::Path(p)
                if p.qself.is_none()
                    && p.path.leading_colon.is_none()
                    && p.path.segments.len() == 1 =>
            {
                self.record_param_use(&p.path.segments[0].ident.to_string());
            }
            Expr::Block(eb) => self.scan_block_with_shadow(&eb.block),
            Expr::Call(ec) => {
                self.scan_expr(&ec.func, None);
                for arg in &ec.args {
                    self.scan_expr(arg, None);
                }
            }
            Expr::MethodCall(mc) => {
                self.scan_expr(&mc.receiver, None);
                for arg in &mc.args {
                    self.scan_expr(arg, None);
                }
            }
            Expr::Closure(cl) => {
                let mut frame = BTreeSet::new();
                for pat in &cl.inputs {
                    let mut ids = Vec::new();
                    collect_pat_idents(pat, &mut ids);
                    for (id, _) in ids {
                        frame.insert(id.to_string());
                    }
                }
                self.shadowed.push(frame);
                self.in_loop_depth += 1;
                self.scan_expr(&cl.body, None);
                self.in_loop_depth -= 1;
                self.shadowed.pop();
            }
            Expr::If(ei) => {
                self.scan_expr(&ei.cond, None);
                self.scan_block_with_shadow(&ei.then_branch);
                if let Some((_, e)) = &ei.else_branch {
                    self.scan_expr(e, None);
                }
            }
            Expr::Match(em) => {
                self.scan_expr(&em.expr, None);
                for arm in &em.arms {
                    let mut frame = BTreeSet::new();
                    let mut ids = Vec::new();
                    collect_pat_idents(&arm.pat, &mut ids);
                    for (id, _) in ids {
                        frame.insert(id.to_string());
                    }
                    self.shadowed.push(frame);
                    if let Some((_, g)) = &arm.guard {
                        self.scan_expr(g, None);
                    }
                    self.scan_expr(&arm.body, None);
                    self.shadowed.pop();
                }
            }
            Expr::ForLoop(ef) => {
                self.scan_expr(&ef.expr, None);
                let mut frame = BTreeSet::new();
                let mut ids = Vec::new();
                collect_pat_idents(&ef.pat, &mut ids);
                for (id, _) in ids {
                    frame.insert(id.to_string());
                }
                self.shadowed.push(frame);
                self.in_loop_depth += 1;
                self.scan_block_with_shadow(&ef.body);
                self.in_loop_depth -= 1;
                self.shadowed.pop();
            }
            Expr::While(ew) => {
                self.scan_expr(&ew.cond, None);
                self.in_loop_depth += 1;
                self.scan_block_with_shadow(&ew.body);
                self.in_loop_depth -= 1;
            }
            Expr::Loop(el) => {
                self.in_loop_depth += 1;
                self.scan_block_with_shadow(&el.body);
                self.in_loop_depth -= 1;
            }
            Expr::Binary(eb) => {
                self.scan_expr(&eb.left, None);
                self.scan_expr(&eb.right, None);
            }
            Expr::Unary(eu) => self.scan_expr(&eu.expr, None),
            Expr::Reference(er) => self.scan_expr(&er.expr, None),
            Expr::Field(ef) => self.scan_expr(&ef.base, None),
            Expr::Index(ei) => {
                self.scan_expr(&ei.expr, None);
                self.scan_expr(&ei.index, None);
            }
            Expr::Cast(ec) => self.scan_expr(&ec.expr, None),
            Expr::Paren(ep) => self.scan_expr(&ep.expr, enclosing_single_raw_dep),
            Expr::Group(eg) => self.scan_expr(&eg.expr, enclosing_single_raw_dep),
            Expr::Tuple(et) => {
                for e in &et.elems {
                    self.scan_expr(e, None);
                }
            }
            Expr::Array(ea) => {
                for e in &ea.elems {
                    self.scan_expr(e, None);
                }
            }
            Expr::Repeat(er) => {
                self.scan_expr(&er.expr, None);
                self.scan_expr(&er.len, None);
            }
            Expr::Struct(es) => {
                for f in &es.fields {
                    self.scan_expr(&f.expr, None);
                }
                if let Some(r) = &es.rest {
                    self.scan_expr(r, None);
                }
            }
            Expr::Range(er) => {
                if let Some(s) = &er.start {
                    self.scan_expr(s, None);
                }
                if let Some(e) = &er.end {
                    self.scan_expr(e, None);
                }
            }
            Expr::Assign(ea) => {
                self.scan_expr(&ea.left, None);
                self.scan_expr(&ea.right, None);
            }
            Expr::Let(el) => self.scan_expr(&el.expr, None),
            Expr::Try(et) => self.scan_expr(&et.expr, None),
            Expr::Return(er) => {
                if let Some(e) = &er.expr {
                    self.scan_expr(e, None);
                }
            }
            Expr::Break(eb) => {
                if let Some(e) = &eb.expr {
                    self.scan_expr(e, None);
                }
            }
            Expr::Macro(_) => {
                let mut col = PlaceCollector::new(self.params);
                col.visit_expr(expr);
                for place in col.places {
                    self.record_param_use(&place.root_name());
                }
            }
            _ => {}
        }
    }
}

struct SiteInjector<'a> {
    next_site: usize,
    injections: &'a BTreeMap<usize, Vec<Stmt>>,
}

impl SiteInjector<'_> {
    fn inject_stmts(&mut self, stmts: &mut [Stmt]) {
        for stmt in stmts {
            self.inject_stmt(stmt);
        }
    }

    fn inject_stmt(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Local(l) => {
                if let Some(init) = &mut l.init {
                    self.inject_expr(&mut init.expr, 0);
                    if let Some((_, div)) = &mut init.diverge {
                        self.inject_expr(div, 0);
                    }
                }
            }
            Stmt::Expr(e, _) => self.inject_expr(e, 0),
            Stmt::Item(_) | Stmt::Macro(_) => {}
        }
    }

    fn inject_expr(&mut self, expr: &mut Expr, loop_depth: usize) {
        if loop_depth == 0 && is_memo_eval_probe_call(expr) {
            let site_id = self.next_site;
            self.next_site += 1;
            if let Expr::MethodCall(mc) = unwrap_expr_mut(expr) {
                if let Expr::Call(call) = unwrap_expr_mut(&mut mc.receiver) {
                    if let Expr::Closure(cl) = unwrap_expr_mut(&mut call.args[0]) {
                        if let Expr::Block(eb) = unwrap_expr_mut(&mut cl.body) {
                            self.inject_stmts(&mut eb.block.stmts);
                            if let Some(extra) = self.injections.get(&site_id) {
                                let mut combined = extra.clone();
                                combined.append(&mut eb.block.stmts);
                                eb.block.stmts = combined;
                            }
                            for arg in &mut mc.args {
                                self.inject_expr(arg, loop_depth);
                            }
                            return;
                        }
                    }
                }
            } else if let Expr::Block(outer) = unwrap_expr_mut(expr) {
                let (head, tail) = outer.block.stmts.split_at_mut(1);
                if let Stmt::Local(loc) = &mut head[0] {
                    if let Some(init) = &mut loc.init {
                        if let Expr::Closure(cl) = unwrap_expr_mut(&mut init.expr) {
                            if let Expr::Block(eb) = unwrap_expr_mut(&mut cl.body) {
                                self.inject_stmts(&mut eb.block.stmts);
                                if let Some(extra) = self.injections.get(&site_id) {
                                    let mut combined = extra.clone();
                                    combined.append(&mut eb.block.stmts);
                                    eb.block.stmts = combined;
                                }
                            }
                        }
                    }
                }
                if let Stmt::Expr(tail_expr, None) = &mut tail[0] {
                    if let Expr::MethodCall(mc) = unwrap_expr_mut(tail_expr) {
                        for arg in &mut mc.args {
                            self.inject_expr(arg, loop_depth);
                        }
                    }
                }
                return;
            }
        }

        if loop_depth == 0 {
            let is_dyn_if = matches!(
                unwrap_expr(expr),
                Expr::If(ei) if is_rsx_dynamic_cache_if(ei) || is_dom_dirty_gate_if(ei)
            );
            if is_dyn_if {
                if let Expr::If(ei) = unwrap_expr_mut(expr) {
                    self.inject_expr(&mut ei.cond, loop_depth);
                    let site_id = self.next_site;
                    self.next_site += 1;
                    self.inject_stmts(&mut ei.then_branch.stmts);
                    if let Some(extra) = self.injections.get(&site_id) {
                        let mut combined = extra.clone();
                        combined.append(&mut ei.then_branch.stmts);
                        ei.then_branch.stmts = combined;
                    }
                    if let Some((_, else_e)) = &mut ei.else_branch {
                        self.inject_expr(else_e, loop_depth);
                    }
                    return;
                }
            }
        }

        match expr {
            Expr::Block(eb) => {
                for s in &mut eb.block.stmts {
                    self.inject_stmt_depth(s, loop_depth);
                }
            }
            Expr::Call(ec) => {
                self.inject_expr(&mut ec.func, loop_depth);
                for arg in &mut ec.args {
                    self.inject_expr(arg, loop_depth);
                }
            }
            Expr::MethodCall(mc) => {
                self.inject_expr(&mut mc.receiver, loop_depth);
                for arg in &mut mc.args {
                    self.inject_expr(arg, loop_depth);
                }
            }
            Expr::Closure(cl) => self.inject_expr(&mut cl.body, loop_depth + 1),
            Expr::If(ei) => {
                self.inject_expr(&mut ei.cond, loop_depth);
                for s in &mut ei.then_branch.stmts {
                    self.inject_stmt_depth(s, loop_depth);
                }
                if let Some((_, e)) = &mut ei.else_branch {
                    self.inject_expr(e, loop_depth);
                }
            }
            Expr::Match(em) => {
                self.inject_expr(&mut em.expr, loop_depth);
                for arm in &mut em.arms {
                    if let Some((_, g)) = &mut arm.guard {
                        self.inject_expr(g, loop_depth);
                    }
                    self.inject_expr(&mut arm.body, loop_depth);
                }
            }
            Expr::ForLoop(ef) => {
                self.inject_expr(&mut ef.expr, loop_depth);
                for s in &mut ef.body.stmts {
                    self.inject_stmt_depth(s, loop_depth + 1);
                }
            }
            Expr::While(ew) => {
                self.inject_expr(&mut ew.cond, loop_depth);
                for s in &mut ew.body.stmts {
                    self.inject_stmt_depth(s, loop_depth + 1);
                }
            }
            Expr::Loop(el) => {
                for s in &mut el.body.stmts {
                    self.inject_stmt_depth(s, loop_depth + 1);
                }
            }
            Expr::Binary(eb) => {
                self.inject_expr(&mut eb.left, loop_depth);
                self.inject_expr(&mut eb.right, loop_depth);
            }
            Expr::Unary(eu) => self.inject_expr(&mut eu.expr, loop_depth),
            Expr::Reference(er) => self.inject_expr(&mut er.expr, loop_depth),
            Expr::Field(ef) => self.inject_expr(&mut ef.base, loop_depth),
            Expr::Index(ei) => {
                self.inject_expr(&mut ei.expr, loop_depth);
                self.inject_expr(&mut ei.index, loop_depth);
            }
            Expr::Cast(ec) => self.inject_expr(&mut ec.expr, loop_depth),
            Expr::Paren(ep) => self.inject_expr(&mut ep.expr, loop_depth),
            Expr::Group(eg) => self.inject_expr(&mut eg.expr, loop_depth),
            Expr::Tuple(et) => {
                for e in &mut et.elems {
                    self.inject_expr(e, loop_depth);
                }
            }
            Expr::Array(ea) => {
                for e in &mut ea.elems {
                    self.inject_expr(e, loop_depth);
                }
            }
            Expr::Repeat(er) => {
                self.inject_expr(&mut er.expr, loop_depth);
                self.inject_expr(&mut er.len, loop_depth);
            }
            Expr::Struct(es) => {
                for f in &mut es.fields {
                    self.inject_expr(&mut f.expr, loop_depth);
                }
                if let Some(r) = &mut es.rest {
                    self.inject_expr(r, loop_depth);
                }
            }
            Expr::Range(er) => {
                if let Some(s) = &mut er.start {
                    self.inject_expr(s, loop_depth);
                }
                if let Some(e) = &mut er.end {
                    self.inject_expr(e, loop_depth);
                }
            }
            Expr::Assign(ea) => {
                self.inject_expr(&mut ea.left, loop_depth);
                self.inject_expr(&mut ea.right, loop_depth);
            }
            Expr::Let(el) => self.inject_expr(&mut el.expr, loop_depth),
            Expr::Try(et) => self.inject_expr(&mut et.expr, loop_depth),
            Expr::Return(er) => {
                if let Some(e) = &mut er.expr {
                    self.inject_expr(e, loop_depth);
                }
            }
            Expr::Break(eb) => {
                if let Some(e) = &mut eb.expr {
                    self.inject_expr(e, loop_depth);
                }
            }
            _ => {}
        }
    }

    fn inject_stmt_depth(&mut self, stmt: &mut Stmt, loop_depth: usize) {
        match stmt {
            Stmt::Local(l) => {
                if let Some(init) = &mut l.init {
                    self.inject_expr(&mut init.expr, loop_depth);
                    if let Some((_, div)) = &mut init.diverge {
                        self.inject_expr(div, loop_depth);
                    }
                }
            }
            Stmt::Expr(e, _) => self.inject_expr(e, loop_depth),
            Stmt::Item(_) | Stmt::Macro(_) => {}
        }
    }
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
