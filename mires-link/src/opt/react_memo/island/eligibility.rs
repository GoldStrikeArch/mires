//! Root & DomChild eligibility classification, post-inline liveness, browser-dom-only
//! direct-hook fixpoint analysis, and deterministic `ReactArtifactReport` assembly.

use std::collections::{BTreeMap, BTreeSet};

use mires_jsast::artifact::{
    ReactArtifactReport, ReactComponentReport, ReactComponentRole, ReactPluginUsage, ReactRenderer,
    ReactRendererReason, REACT_REPORT_SCHEMA,
};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::jir::semantic::{Body, BodySemantic, CallSemantic, DropGlue, ItemId, TypeId};
use mires_object::jir::types::TypeKind;

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, Op, OpKind, RBlockId, RCallee, ValueId};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::call_host_intrinsic;

use super::super::analysis::ProgramReactFacts;
use super::super::common::{build_defs_and_uses, resolve_closure_fn_name, DefsAndUses};
use super::classify::scan_render_callees;
use super::ir_util::{
    for_each_const_fn_ref, for_each_const_global_ref, peel_value, supported_hook_method,
    unique_return_value, TermUseMode, UseAudit, UseAuditPolicy, UseForwardFlags, UseStep,
};
use super::{
    DispatchRequest, FuncTable, IslandFactFlags, IslandFacts, IslandMode, IslandPlan,
    LocalFuncScan, OpSite, ProgramCtx, RegisteredComponentSite, RootCallSite,
};

// =================================================================================================
// Root & DomChild Classification
// =================================================================================================

pub(super) fn classify_roots_with_reasons(
    root_sites: &[RootCallSite],
    island_facts: &BTreeMap<JsName, IslandFacts>,
) -> (
    BTreeMap<JsName, IslandMode>,
    BTreeMap<JsName, Option<ReactRendererReason>>,
) {
    let mut decisions = BTreeMap::new();
    let mut reasons = BTreeMap::new();
    for site in root_sites {
        if site.request == DispatchRequest::ForceReact {
            decisions.insert(site.body_name.clone(), IslandMode::VdomOnly);
            reasons.insert(
                site.body_name.clone(),
                Some(ReactRendererReason::ForcedReactAttr),
            );
            continue;
        }
        if decisions.contains_key(&site.body_name) {
            continue;
        }
        let (mode, reason) = match island_facts.get(&site.body_name) {
            None => (
                IslandMode::VdomOnly,
                Some(ReactRendererReason::MissingAnalysisFacts),
            ),
            Some(f) => classify_root_facts_with_reason(f),
        };
        decisions.insert(site.body_name.clone(), mode);
        reasons.insert(site.body_name.clone(), reason);
    }
    (decisions, reasons)
}

fn classify_root_facts_with_reason(f: &IslandFacts) -> (IslandMode, Option<ReactRendererReason>) {
    if f.has(IslandFactFlags::HAS_UNSUPPORTED_HOOK) {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::UnsupportedHook),
        );
    }
    if f.has(IslandFactFlags::CALLS_ERROR_OR_SUSPENSE) {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::ErrorOrSuspense),
        );
    }
    if f.has(IslandFactFlags::HAS_UNSAFE_FOREIGN) {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::UnsafeForeignComponent),
        );
    }
    if f.has(IslandFactFlags::RETURNS_FOREIGN) {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::ReturnsForeignComponent),
        );
    }
    if f.has(IslandFactFlags::WRITES_FOREIGN_TO_ARG0) {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::WritesForeignToProps),
        );
    }
    if f.has(IslandFactFlags::READS_CONTEXT) && !f.has(IslandFactFlags::PROVIDES_CONTEXT) {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::UnprovidedContext),
        );
    }
    if f.host_el_count == 0 {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::NoHostElements),
        );
    }
    if f.has(IslandFactFlags::HAS_FOREIGN_COMP) {
        if f.has(IslandFactFlags::HAS_KEYED_LIST) || f.host_el_count >= 3 {
            (
                IslandMode::HybridDom,
                Some(ReactRendererReason::ContainsForeignComponent),
            )
        } else {
            (
                IslandMode::VdomOnly,
                Some(ReactRendererReason::SmallForeignIsland),
            )
        }
    } else {
        (IslandMode::PureDom, None)
    }
}

/// Single source of truth for whether an internal registered component is Direct-DOM child
/// eligible, returning `Err(reason)` whenever it must fall back to React VDOM.
fn dom_child_eligibility(
    site: &RegisteredComponentSite,
    root_modes: &BTreeMap<JsName, IslandMode>,
    reachable_by_root: &BTreeMap<JsName, BTreeSet<JsName>>,
    island_facts: &BTreeMap<JsName, IslandFacts>,
) -> Result<(), ReactRendererReason> {
    if site.force_react {
        return Err(ReactRendererReason::ForcedReactAttr);
    }
    let Some(cf) = island_facts.get(&site.comp_body) else {
        return Err(ReactRendererReason::MissingAnalysisFacts);
    };
    if cf.has(IslandFactFlags::HAS_UNSUPPORTED_HOOK) {
        return Err(ReactRendererReason::UnsupportedHook);
    }
    if cf.has(IslandFactFlags::CALLS_ERROR_OR_SUSPENSE) {
        return Err(ReactRendererReason::ErrorOrSuspense);
    }
    if cf.has(IslandFactFlags::HAS_FOREIGN_COMP) {
        return Err(ReactRendererReason::ContainsForeignComponent);
    }
    let mut reached_by_island = false;
    let mut all_reaching_provide_ctx = true;
    for (root_body, reach) in reachable_by_root {
        if !reach.contains(&site.comp_body) {
            continue;
        }
        if matches!(
            root_modes.get(root_body),
            Some(IslandMode::PureDom | IslandMode::HybridDom)
        ) {
            reached_by_island = true;
        }
        if !island_facts
            .get(root_body)
            .is_some_and(|rf| rf.has(IslandFactFlags::PROVIDES_CONTEXT))
        {
            all_reaching_provide_ctx = false;
        }
    }
    if !reached_by_island {
        return Err(ReactRendererReason::NotReachedByDomIsland);
    }
    if cf.has(IslandFactFlags::READS_CONTEXT)
        && !cf.has(IslandFactFlags::PROVIDES_CONTEXT)
        && !all_reaching_provide_ctx
    {
        return Err(ReactRendererReason::UnprovidedContext);
    }
    Ok(())
}

pub(super) fn classify_dom_children(
    reg_sites: &[RegisteredComponentSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    reachable_by_root: &BTreeMap<JsName, BTreeSet<JsName>>,
    island_facts: &BTreeMap<JsName, IslandFacts>,
) -> BTreeSet<usize> {
    let mut dom_children = BTreeSet::new();
    for (idx, site) in reg_sites.iter().enumerate() {
        if dom_child_eligibility(site, root_modes, reachable_by_root, island_facts).is_ok() {
            dom_children.insert(idx);
        }
    }
    dom_children
}

pub(super) fn compute_reachability_per_root(
    roots: &BTreeSet<JsName>,
    local_scans: &BTreeMap<JsName, LocalFuncScan>,
    reg_sites: &[RegisteredComponentSite],
    runtime_fns: &BTreeSet<JsName>,
) -> BTreeMap<JsName, BTreeSet<JsName>> {
    let mut out = BTreeMap::new();
    for root in roots {
        let mut seen = BTreeSet::from([root.clone()]);
        let mut work = vec![root.clone()];
        while let Some(cur) = work.pop() {
            let Some(scan) = local_scans.get(&cur) else {
                continue;
            };
            for callee in scan_render_callees(scan, reg_sites) {
                if !runtime_fns.contains(&callee) && seen.insert(callee.clone()) {
                    work.push(callee);
                }
            }
        }
        out.insert(root.clone(), seen);
    }
    out
}

pub(super) fn collect_hook_rewrite_targets(
    root_sites: &[RootCallSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    local_scans: &BTreeMap<JsName, LocalFuncScan>,
    reg_sites: &[RegisteredComponentSite],
    dom_child_indices: &BTreeSet<usize>,
    runtime_fns: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut seen = BTreeSet::new();
    let mut work = Vec::new();
    for site in root_sites {
        if matches!(
            root_modes.get(&site.body_name),
            Some(IslandMode::PureDom | IslandMode::HybridDom)
        ) {
            for seed in [&site.body_name, &site.cb_fn_name] {
                if !runtime_fns.contains(seed) && seen.insert(seed.clone()) {
                    work.push(seed.clone());
                }
            }
        }
    }

    while let Some(cur) = work.pop() {
        let Some(scan) = local_scans.get(&cur) else {
            continue;
        };
        for c in scan
            .direct_callees
            .iter()
            .chain(scan.box_or_memo_closures.iter())
            .chain(scan.indirect_callees.iter())
        {
            if !runtime_fns.contains(c) && seen.insert(c.clone()) {
                work.push(c.clone());
            }
        }
        for &site_idx in &scan.internal_comp_sites {
            if dom_child_indices.contains(&site_idx) {
                let comp_body = &reg_sites[site_idx].comp_body;
                if !runtime_fns.contains(comp_body) && seen.insert(comp_body.clone()) {
                    work.push(comp_body.clone());
                }
            }
        }
    }
    seen
}

// =================================================================================================
// Report Assembly
// =================================================================================================

pub(in super::super) fn component_display_name(
    table: &BTreeMap<JsName, LinkItem>,
    fn_name: &JsName,
) -> String {
    if let Some(item) = table.get(fn_name) {
        if let Some(fixed) = item.linkage.fixed_name_str() {
            return mires_marker_abi::export::parse_default_export(fixed)
                .unwrap_or(fixed)
                .to_owned();
        }
        if !item.debug_path.is_empty() {
            return item.debug_path.clone();
        }
    }
    fn_name.as_str().to_owned()
}

pub(super) fn build_island_report(
    table: &BTreeMap<JsName, LinkItem>,
    plan: &IslandPlan,
    final_direct_island_fns: &BTreeSet<JsName>,
    templates_by_fn: &BTreeMap<JsName, u32>,
    templates_synthesized: u32,
    final_plugins: ReactPluginUsage,
    pass_stats: &super::super::ReactMemoPassStats,
) -> ReactArtifactReport {
    let reg_bodies: BTreeSet<&JsName> = plan.reg_sites.iter().map(|s| &s.comp_body).collect();
    let mut components: Vec<ReactComponentReport> = Vec::new();
    let mut seen_roots: BTreeSet<(JsName, JsName)> = BTreeSet::new();

    for site in &plan.root_sites {
        if !plan.active_live.contains(&site.caller) {
            continue;
        }
        if !seen_roots.insert((site.caller.clone(), site.body_name.clone())) {
            continue;
        }
        let mode = plan
            .root_modes
            .get(&site.body_name)
            .copied()
            .unwrap_or(IslandMode::VdomOnly);
        let renderer = match mode {
            IslandMode::PureDom => ReactRenderer::DirectDom,
            IslandMode::HybridDom => ReactRenderer::HybridDom,
            IslandMode::VdomOnly => ReactRenderer::ReactVdom,
        };
        let reason = plan.root_reasons.get(&site.body_name).copied().flatten();
        let own_fns: Vec<&JsName> = plan
            .reachable_by_root
            .get(&site.body_name)
            .into_iter()
            .flat_map(|set| set.iter())
            .filter(|f| **f == site.body_name || !reg_bodies.contains(f))
            .collect();
        let templates = own_fns
            .iter()
            .map(|f| templates_by_fn.get(*f).copied().unwrap_or(0))
            .sum();
        components.push(ReactComponentReport {
            name: component_display_name(table, &site.caller),
            role: ReactComponentRole::ExportedRoot,
            renderer,
            reason,
            memo_scopes: pass_stats
                .memo_scopes_by_fn
                .get(&site.body_name)
                .copied()
                .unwrap_or(0),
            keyed_lists: pass_stats
                .keyed_lists_by_fn
                .get(&site.body_name)
                .copied()
                .unwrap_or(0),
            templates,
            callbacks_stabilized: pass_stats
                .callbacks_by_fn
                .get(&site.body_name)
                .copied()
                .unwrap_or(0),
            direct_hooks: final_direct_island_fns.contains(&site.body_name),
        });
    }

    let mut seen_children: BTreeSet<JsName> = BTreeSet::new();
    for (idx, site) in plan.reg_sites.iter().enumerate() {
        if !plan.active_live.contains(&site.comp_body)
            || !seen_children.insert(site.comp_body.clone())
        {
            continue;
        }
        let is_dom = plan.dom_child_indices.contains(&idx);
        let (renderer, reason) = if is_dom {
            (ReactRenderer::DirectDom, None)
        } else {
            let reason = dom_child_eligibility(
                site,
                &plan.root_modes,
                &plan.reachable_by_root,
                &plan.island_facts,
            )
            .err()
            .unwrap_or(ReactRendererReason::NotReachedByDomIsland);
            (ReactRenderer::ReactVdom, Some(reason))
        };
        components.push(ReactComponentReport {
            name: site
                .display_name
                .clone()
                .unwrap_or_else(|| component_display_name(table, &site.comp_body)),
            role: ReactComponentRole::InternalChild,
            renderer,
            reason,
            memo_scopes: pass_stats
                .memo_scopes_by_fn
                .get(&site.comp_body)
                .copied()
                .unwrap_or(0),
            keyed_lists: pass_stats
                .keyed_lists_by_fn
                .get(&site.comp_body)
                .copied()
                .unwrap_or(0),
            templates: templates_by_fn.get(&site.comp_body).copied().unwrap_or(0),
            callbacks_stabilized: pass_stats
                .callbacks_by_fn
                .get(&site.comp_body)
                .copied()
                .unwrap_or(0),
            direct_hooks: final_direct_island_fns.contains(&site.comp_body),
        });
    }

    components.sort_by(|a, b| a.role.cmp(&b.role).then_with(|| a.name.cmp(&b.name)));

    let total_callbacks: u32 = pass_stats.callbacks_by_fn.values().copied().sum();
    ReactArtifactReport {
        schema: REACT_REPORT_SCHEMA,
        browser_dom_only: plan.runtime.browser_dom_only,
        templates_synthesized,
        custom_hooks_memoized: pass_stats.custom_hooks_memoized,
        callbacks_stabilized: total_callbacks,
        zero_copy_slots: pass_stats.zero_copy_slots,
        scalar_states_unboxed: pass_stats.scalar_states_unboxed,
        plugins: final_plugins,
        components,
    }
}

// =================================================================================================
// Post-Inline Liveness & Browser-DOM-Only Direct Hook Fixpoint
// =================================================================================================

pub(in super::super) fn compute_post_inline_live(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
) -> BTreeSet<JsName> {
    let mut active = BTreeSet::new();
    let mut work = Vec::new();
    for name in live {
        let is_seed = match table.get(name) {
            None => true,
            Some(item) => {
                item.linkage.is_root()
                    || item.linkage.is_exported()
                    || item.dts.is_some()
                    || item.kind != ItemKind::Fn
                    || !matches!(funcs.get(name), Some(Ok(_)))
                    || matches!(
                        item.jir.body().and_then(Body::semantic),
                        Some(
                            BodySemantic::JsExport
                                | BodySemantic::JsExportUnchecked
                                | BodySemantic::JsExportOut
                                | BodySemantic::PanicImpl
                        )
                    )
            }
        };
        if is_seed && active.insert(name.clone()) {
            work.push(name.clone());
        }
    }

    if active.is_empty() {
        return live.clone();
    }

    while let Some(cur) = work.pop() {
        let mut push_ref = |target: &str| {
            let js_name = JsName::new(target.to_owned());
            if live.contains(&js_name) && active.insert(js_name.clone()) {
                work.push(js_name);
            }
        };

        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&cur),
            table.get(&cur).and_then(|it| it.jir.interns()),
        ) else {
            if let Some(item) = table.get(&cur) {
                for r in &item.refs {
                    push_ref(r.as_str());
                }
            }
            continue;
        };

        for blk in &func.blocks {
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::Const(tree) => {
                        for_each_const_global_ref(tree, interns, &mut push_ref);
                    }
                    OpKind::Cast { from, to, .. } => {
                        collect_type_fn_refs(*from, interns, items, &mut push_ref);
                        collect_type_fn_refs(*to, interns, items, &mut push_ref);
                    }
                    OpKind::Intrinsic {
                        fallback, types, ..
                    } => {
                        if let Some(fb) = fallback {
                            if let Some(cname) = interns.str(fb.link_name) {
                                push_ref(cname);
                            }
                        }
                        for &ty in types {
                            collect_type_fn_refs(ty, interns, items, &mut push_ref);
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => {
                        if let Some(cname) = interns.str(target.link_name) {
                            push_ref(cname);
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if let CallSemantic::Host(payload) = semantic {
                            // `CallSemantic::Host` is lowered directly at the call site; its Rust
                            // `RCallee::Direct` stub body is never invoked at runtime, whereas its
                            // recorded `helpers` and closure/fn-def arguments are.
                            for (_, helper) in payload.helpers() {
                                if let Some(cname) = interns.str(helper.link_name) {
                                    push_ref(cname);
                                }
                                if let Some(entry) = items.get(&helper.item) {
                                    push_ref(&entry.name);
                                }
                            }
                            for &arg in args {
                                collect_type_fn_refs(
                                    func.values[arg].ty,
                                    interns,
                                    items,
                                    &mut push_ref,
                                );
                            }
                        } else {
                            match callee {
                                RCallee::Direct { link_name, .. } => {
                                    if let Some(cname) = interns.str(*link_name) {
                                        push_ref(cname);
                                    }
                                }
                                RCallee::Indirect { signature, .. } => {
                                    if let Some(targets) =
                                        facts.graph.fn_pointer_targets.get(signature)
                                    {
                                        for item_id in targets {
                                            if let Some(names) = facts.graph.by_item.get(item_id) {
                                                for n in names {
                                                    push_ref(n.as_str());
                                                }
                                            }
                                        }
                                    }
                                }
                                RCallee::Virtual { .. }
                                | RCallee::Foreign { .. }
                                | RCallee::Runtime { .. }
                                | RCallee::Nop => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    active
}

fn collect_type_fn_refs(ty: TypeId, interns: &Interns, items: &ItemIndex, mut f: impl FnMut(&str)) {
    let mut cur = interns.types.peeled(ty);
    for _ in 0..4 {
        let Some(desc) = interns.types.get(cur) else {
            break;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } => {
                cur = interns.types.peeled(*pointee);
            }
            TypeKind::Closure {
                def,
                fn_pointer_shim,
                ..
            } => {
                let item = ItemId {
                    definition: *def,
                    instantiation: cur.0,
                };
                if let Some(entry) = items.get(&item) {
                    f(&entry.name);
                }
                if let Some(shim) = fn_pointer_shim {
                    if let Some(cname) = interns.str(shim.link_name) {
                        f(cname);
                    }
                    if let Some(entry) = items.get(&shim.item) {
                        f(&entry.name);
                    }
                }
                break;
            }
            TypeKind::FnDef { def, instance, .. } => {
                let item = instance.map(|d| d.item).unwrap_or(ItemId {
                    definition: *def,
                    instantiation: cur.0,
                });
                if let Some(entry) = items.get(&item) {
                    f(&entry.name);
                }
                if let Some(inst) = instance {
                    if let Some(cname) = interns.str(inst.link_name) {
                        f(cname);
                    }
                }
                break;
            }
            _ => break,
        }
    }
}

pub(super) fn compute_direct_hook_fns(
    ctx: ProgramCtx<'_>,
    facts: &ProgramReactFacts,
    plan: &IslandPlan,
    hook_targets: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    if hook_targets.is_empty() {
        return BTreeSet::new();
    }

    let active_root_sites: Vec<RootCallSite> = plan
        .root_sites
        .iter()
        .filter(|s| plan.active_live.contains(&s.caller))
        .cloned()
        .collect();

    let mut non_func_refs: BTreeSet<JsName> = BTreeSet::new();
    for name in &plan.active_live {
        if !matches!(ctx.funcs.get(name), Some(Ok(_))) {
            if let Some(item) = ctx.table.get(name) {
                for r in &item.refs {
                    non_func_refs.insert(r.clone());
                }
            }
        }
    }

    let mut fn_ptr_targets: BTreeSet<JsName> = BTreeSet::new();
    for targets in facts.graph.fn_pointer_targets.values() {
        for item_id in targets {
            if let Some(names) = facts.graph.by_item.get(item_id) {
                for n in names {
                    fn_ptr_targets.insert(n.clone());
                }
            }
        }
    }

    let trusted_ctx = TrustedDispatchCtx {
        active_live: &plan.active_live,
        root_sites: &active_root_sites,
        root_modes: &plan.root_modes,
        non_func_refs: &non_func_refs,
        fn_ptr_targets: &fn_ptr_targets,
    };
    let trusted_cb_ops = collect_trusted_dispatch_callbacks(ctx, &trusted_ctx);

    let mut trusted_entry_fns: BTreeSet<JsName> = BTreeSet::new();
    for site in &active_root_sites {
        if matches!(
            plan.root_modes.get(&site.body_name),
            Some(IslandMode::PureDom | IslandMode::HybridDom)
        ) {
            trusted_entry_fns.insert(site.cb_fn_name.clone());
        }
    }

    // Seed with all eligible active post-inline functions (including intermediate wrappers such as
    // `cb_fn_name` that call into `hook_targets` without calling hooks directly), then intersect
    // with `hook_targets` after the greatest fixpoint converges.
    let mut direct: BTreeSet<JsName> = plan
        .active_live
        .iter()
        .filter(|f| {
            !plan.runtime.runtime_fns.contains(*f)
                && matches!(ctx.funcs.get(*f), Some(Ok(_)))
                && ctx
                    .table
                    .get(*f)
                    .is_some_and(|it| it.linkage.is_internal() && it.dts.is_none())
                && !fn_ptr_targets.contains(*f)
                && !non_func_refs.contains(*f)
        })
        .cloned()
        .collect();
    for site in &plan.reg_sites {
        direct.remove(&site.comp_body);
    }
    for site in &active_root_sites {
        if plan.root_modes.get(&site.body_name) == Some(&IslandMode::VdomOnly) {
            direct.remove(&site.body_name);
            direct.remove(&site.cb_fn_name);
        }
    }

    if direct.is_empty() {
        return direct;
    }

    let mut sync_callers: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
    for caller in &plan.active_live {
        let Some((func, interns)) = ctx.func_and_interns(caller) else {
            continue;
        };
        scan_direct_hook_caller_edges(
            caller,
            func,
            interns,
            ctx.items,
            &trusted_cb_ops,
            &mut direct,
            &mut sync_callers,
        );
    }

    loop {
        let mut removed = Vec::new();
        for f in &direct {
            match sync_callers.get(f) {
                Some(callers) if !callers.is_empty() => {
                    if callers.iter().any(|c| !direct.contains(c)) {
                        removed.push(f.clone());
                    }
                }
                _ => {
                    if !trusted_entry_fns.contains(f) {
                        removed.push(f.clone());
                    }
                }
            }
        }
        if removed.is_empty() {
            break;
        }
        for f in removed {
            direct.remove(&f);
        }
    }

    direct.retain(|f| hook_targets.contains(f));
    direct
}

fn scan_direct_hook_caller_edges(
    caller: &JsName,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    trusted_cb_ops: &BTreeSet<OpSite>,
    direct: &mut BTreeSet<JsName>,
    sync_callers: &mut BTreeMap<JsName, BTreeSet<JsName>>,
) {
    let mut du_opt: Option<DefsAndUses> = None;
    for (bi, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.all_ops().enumerate() {
            match &op.kind {
                OpKind::Const(tree) => {
                    for_each_const_fn_ref(tree, interns, |target| {
                        direct.remove(target);
                    });
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if let Some(cname) = interns.str(target.link_name) {
                        direct.remove(cname);
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let CallSemantic::Host(payload) = semantic {
                        for (_, helper) in payload.helpers() {
                            if let Some(cname) = interns.str(helper.link_name) {
                                direct.remove(cname);
                            }
                            if let Some(entry) = items.get(&helper.item) {
                                direct.remove(entry.name.as_str());
                            }
                        }
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            let is_trusted_cb = trusted_cb_ops.contains(&(caller.clone(), bi, oi));
                            for &arg in args {
                                let Some(cfn) =
                                    resolve_closure_fn_name(func.values[arg].ty, interns, items)
                                else {
                                    continue;
                                };
                                if !direct.contains(&cfn) || is_trusted_cb {
                                    continue;
                                }
                                if matches!(
                                    intr,
                                    HostIntrinsic::BoxRef
                                        | HostIntrinsic::BoxMut
                                        | HostIntrinsic::Try
                                        | HostIntrinsic::CallbackScoped
                                        | HostIntrinsic::CallbackScopedMut
                                        | HostIntrinsic::CallbackScopedOnce
                                ) {
                                    sync_callers.entry(cfn).or_default().insert(caller.clone());
                                } else if intr == HostIntrinsic::Callback0 {
                                    let du =
                                        du_opt.get_or_insert_with(|| build_defs_and_uses(func));
                                    if op.result.is_some_and(|rv| {
                                        val_only_flows_to_consumer(
                                            func,
                                            interns,
                                            du,
                                            rv,
                                            ValConsumer::SyncHookInitArg0,
                                        )
                                    }) {
                                        sync_callers.entry(cfn).or_default().insert(caller.clone());
                                    } else {
                                        direct.remove(&cfn);
                                    }
                                } else {
                                    direct.remove(&cfn);
                                }
                            }
                        } else {
                            for &arg in args {
                                if let Some(cfn) =
                                    resolve_closure_fn_name(func.values[arg].ty, interns, items)
                                {
                                    direct.remove(&cfn);
                                }
                            }
                        }
                    } else if let RCallee::Direct { link_name, .. } = callee {
                        if let Some(cname) = interns.str(*link_name) {
                            if direct.contains(cname) {
                                sync_callers
                                    .entry(JsName::new(cname.to_owned()))
                                    .or_default()
                                    .insert(caller.clone());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

struct TrustedDispatchCtx<'a> {
    active_live: &'a BTreeSet<JsName>,
    root_sites: &'a [RootCallSite],
    root_modes: &'a BTreeMap<JsName, IslandMode>,
    non_func_refs: &'a BTreeSet<JsName>,
    fn_ptr_targets: &'a BTreeSet<JsName>,
}

struct TrustedDispatchChain {
    cb_op: OpSite,
    helpers: Vec<(JsName, OpSite)>,
}

fn collect_trusted_dispatch_callbacks(
    ctx: ProgramCtx<'_>,
    tctx: &TrustedDispatchCtx<'_>,
) -> BTreeSet<OpSite> {
    let mut candidates = Vec::new();
    let mut watched_helpers: BTreeSet<JsName> = BTreeSet::new();

    for site in tctx.root_sites {
        if !matches!(
            tctx.root_modes.get(&site.body_name),
            Some(IslandMode::PureDom | IslandMode::HybridDom)
        ) {
            continue;
        }
        if let Some(chain) = trace_trusted_dispatch_chain(site, ctx) {
            for (h, _) in &chain.helpers {
                watched_helpers.insert(h.clone());
            }
            candidates.push(chain);
        }
    }

    if candidates.is_empty() {
        return BTreeSet::new();
    }

    let mut helper_refs: BTreeMap<JsName, Vec<OpSite>> = BTreeMap::new();
    let mut helper_disqualified: BTreeSet<JsName> = BTreeSet::new();
    if !watched_helpers.is_empty() {
        for h in &watched_helpers {
            if ctx
                .table
                .get(h)
                .is_none_or(|it| !it.linkage.is_internal() || it.dts.is_some())
                || tctx.non_func_refs.contains(h)
                || tctx.fn_ptr_targets.contains(h)
            {
                helper_disqualified.insert(h.clone());
            }
        }
        for caller in tctx.active_live {
            let Some((func, interns)) = ctx.func_and_interns(caller) else {
                continue;
            };
            for (bi, blk) in func.blocks.iter_enumerated() {
                for (oi, op) in blk.all_ops().enumerate() {
                    match &op.kind {
                        OpKind::Const(tree) => {
                            for_each_const_fn_ref(tree, interns, |target| {
                                if watched_helpers.contains(target) {
                                    helper_disqualified.insert(JsName::new(target.to_owned()));
                                }
                            });
                        }
                        OpKind::Drop {
                            glue: DropGlue::Direct(target),
                            ..
                        } => {
                            if let Some(cname) = interns.str(target.link_name) {
                                if watched_helpers.contains(cname) {
                                    helper_disqualified.insert(JsName::new(cname.to_owned()));
                                }
                            }
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            if matches!(semantic, CallSemantic::Host(_)) {
                                for &arg in args {
                                    if let Some(cfn) = resolve_closure_fn_name(
                                        func.values[arg].ty,
                                        interns,
                                        ctx.items,
                                    ) {
                                        if watched_helpers.contains(&cfn) {
                                            helper_refs.entry(cfn).or_default().push((
                                                caller.clone(),
                                                bi,
                                                oi,
                                            ));
                                        }
                                    }
                                }
                            } else if let RCallee::Direct { link_name, .. } = callee {
                                if let Some(cname) = interns.str(*link_name) {
                                    if watched_helpers.contains(cname) {
                                        helper_refs
                                            .entry(JsName::new(cname.to_owned()))
                                            .or_default()
                                            .push((caller.clone(), bi, oi));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let mut expected_helper_sites: BTreeMap<JsName, BTreeSet<OpSite>> = BTreeMap::new();
    for cand in &candidates {
        for (h, expected_site) in &cand.helpers {
            expected_helper_sites
                .entry(h.clone())
                .or_default()
                .insert(expected_site.clone());
        }
    }

    let mut trusted = BTreeSet::new();
    for cand in candidates {
        let helpers_ok = cand.helpers.iter().all(|(h, expected_site)| {
            !helper_disqualified.contains(h)
                && helper_refs.get(h).is_some_and(|sites| {
                    !sites.is_empty()
                        && sites.contains(expected_site)
                        && expected_helper_sites
                            .get(h)
                            .is_some_and(|allowed| sites.iter().all(|s| allowed.contains(s)))
                })
        });
        if helpers_ok {
            trusted.insert(cand.cb_op);
        }
    }
    trusted
}

fn trace_trusted_dispatch_chain(
    site: &RootCallSite,
    ctx: ProgramCtx<'_>,
) -> Option<TrustedDispatchChain> {
    let mut cur_fn = site.caller.clone();
    let (caller_func, _) = ctx.func_and_interns(&cur_fn)?;
    let dispatch_op = caller_func.blocks[site.block].op(site.op_idx)?;
    let OpKind::Call { args, .. } = &dispatch_op.kind else {
        return None;
    };
    let mut cur_val = *args.get(1)?;
    let mut cur_consumer = ValConsumer::OpArg {
        block: site.block,
        op_idx: site.op_idx,
        arg_idx: 1,
    };
    let mut helpers = Vec::new();
    let mut visited_fns = BTreeSet::from([cur_fn.clone()]);

    for _ in 0..4 {
        let (func, interns) = ctx.func_and_interns(&cur_fn)?;
        let du = build_defs_and_uses(func);
        let peeled = peel_value(func, interns, &du.defs, cur_val);
        let (def_bi, def_oi) = du.defs[peeled]?;
        if !val_only_flows_to_consumer(func, interns, &du, peeled, cur_consumer) {
            return None;
        }
        let def_op = func.blocks[def_bi].op(def_oi)?;
        match call_host_intrinsic(def_op, interns) {
            Some(HostIntrinsic::Callback1) => {
                let OpKind::Call { args, .. } = &def_op.kind else {
                    return None;
                };
                let cb_fn =
                    resolve_closure_fn_name(func.values[*args.first()?].ty, interns, ctx.items)?;
                if cb_fn != site.cb_fn_name {
                    return None;
                }
                return Some(TrustedDispatchChain {
                    cb_op: (cur_fn, def_bi, def_oi),
                    helpers,
                });
            }
            Some(HostIntrinsic::Once | HostIntrinsic::Init) => {
                let OpKind::Call { args, .. } = &def_op.kind else {
                    return None;
                };
                let once_fn =
                    resolve_closure_fn_name(func.values[*args.first()?].ty, interns, ctx.items)?;
                if !visited_fns.insert(once_fn.clone()) {
                    return None;
                }
                let (of, _) = ctx.func_and_interns(&once_fn)?;
                let ret_v = unique_return_value(of)?;
                helpers.push((once_fn.clone(), (cur_fn, def_bi, def_oi)));
                cur_fn = once_fn;
                cur_val = ret_v;
                cur_consumer = ValConsumer::UniqueReturn;
            }
            _ => {
                let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    semantic: CallSemantic::Ordinary,
                    ..
                } = &def_op.kind
                else {
                    return None;
                };
                if !args.is_empty() {
                    return None;
                }
                let helper_fn = JsName::new(interns.str(*link_name)?.to_owned());
                if !visited_fns.insert(helper_fn.clone()) {
                    return None;
                }
                let (hf, _) = ctx.func_and_interns(&helper_fn)?;
                let ret_v = unique_return_value(hf)?;
                helpers.push((helper_fn.clone(), (cur_fn, def_bi, def_oi)));
                cur_fn = helper_fn;
                cur_val = ret_v;
                cur_consumer = ValConsumer::UniqueReturn;
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
enum ValConsumer {
    OpArg {
        block: RBlockId,
        op_idx: usize,
        arg_idx: usize,
    },
    UniqueReturn,
    SyncHookInitArg0,
}

fn val_only_flows_to_consumer(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    root: ValueId,
    consumer: ValConsumer,
) -> bool {
    struct Policy<'a> {
        interns: &'a Interns,
        consumer: ValConsumer,
        saw_consumer: bool,
    }
    impl UseAuditPolicy for Policy<'_> {
        fn term_mode(&self) -> TermUseMode {
            TermUseMode::ForwardBlockParams
        }
        fn forward_flags(&self) -> UseForwardFlags {
            UseForwardFlags::STANDARD_JS_WRAPPER
                .with(UseForwardFlags::STRICT_SINGLE_AGGREGATE_OCCURRENCE)
        }
        fn on_return(&mut self, _v: ValueId) -> bool {
            if matches!(self.consumer, ValConsumer::UniqueReturn) {
                self.saw_consumer = true;
                true
            } else {
                false
            }
        }
        fn on_op(&mut self, v: ValueId, bi: RBlockId, oi: usize, op: &Op) -> UseStep {
            match self.consumer {
                ValConsumer::OpArg {
                    block,
                    op_idx,
                    arg_idx,
                } if bi == block && oi == op_idx => {
                    let OpKind::Call { args, .. } = &op.kind else {
                        return UseStep::Reject;
                    };
                    if args.get(arg_idx) != Some(&v)
                        || args
                            .iter()
                            .enumerate()
                            .any(|(i, &a)| i != arg_idx && a == v)
                    {
                        return UseStep::Reject;
                    }
                    self.saw_consumer = true;
                    return UseStep::Accept;
                }
                ValConsumer::SyncHookInitArg0
                    if matches!(supported_hook_method(op, self.interns), Some("us" | "um")) =>
                {
                    let OpKind::Call { args, .. } = &op.kind else {
                        return UseStep::Reject;
                    };
                    if args.first() != Some(&v) || args.iter().skip(1).any(|&a| a == v) {
                        return UseStep::Reject;
                    }
                    self.saw_consumer = true;
                    return UseStep::Accept;
                }
                _ => {}
            }
            UseStep::TryForward
        }
    }

    let mut audit = UseAudit::new(
        func,
        interns,
        du,
        Policy {
            interns,
            consumer,
            saw_consumer: false,
        },
    );
    audit.run(root) && audit.policy.saw_consumer
}
