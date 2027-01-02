//! Phase 3: Whole-program bottom-up island classification, element-type resolution,
//! host-element plugin inspection, and foreign-element portal-safety auditing.

use std::collections::{BTreeMap, BTreeSet};

use mires_jsast::artifact::ReactPluginUsage;
use mires_marker_abi::descriptor::{BindingRoot, JsOp, MemberRoot};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{CallSemantic, StandardOperation};

use crate::item::{JsName, LinkItem};
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Dominators, Func, Op, OpKind, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::call_host_intrinsic;

use super::super::analysis::{match_react_element_objlit, ProgramReactFacts};
use super::super::callbacks::{
    is_js_arg_prop_get, is_new_js_map_call, js_arg_method_name, unique_block_param_arg,
};
use super::super::common::{
    build_defs_and_uses, decode_extern_desc, resolve_closure_fn_name, single_non_zst_field,
    DefsAndUses,
};
use super::ir_util::{
    block_param_incoming_args, collect_slot_set_values, identity_wrapper_arg,
    is_create_context_call, is_element_clone_objlit, is_error_or_suspense_op, is_map_get_entry_val,
    is_memo_cache_arr_val, is_null_or_undef_val, is_object_is_call, is_objlit_sole_children_val,
    is_string_tag_ty, is_unsupported_hook_call, is_used_only_in_map_set_value,
    is_used_only_in_memo_cache_stores, is_vec_push_call, match_jsx_call, peel_value,
    react_element_objlit_ref, static_str_peeled, supported_hook_method, unique_return_value,
    TermUseMode, UseAudit, UseAuditPolicy, UseForwardFlags, UseStep,
};
use super::{
    all_runtime_plugins, fail_closed_dynamic_props, ElementCtorSummary, ElementSite,
    ElementTypeKind, FuncTable, IslandFactFlags, IslandFacts, IslandRuntime, LocalFuncScan, OpSite,
    ProgramCtx, RegisteredComponentSite, MAX_CLASSIFY_DEPTH, MAX_FIXPOINT_ITERS, MAX_HOST_EL_COUNT,
    MAX_PEEL_DEPTH,
};

// =================================================================================================
// Element Constructor Wrapper Discovery
// =================================================================================================

fn discover_element_ctor_wrappers(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    live: &BTreeSet<JsName>,
    runtime: &IslandRuntime,
) -> BTreeMap<JsName, ElementCtorSummary> {
    let mut ctors: BTreeMap<JsName, ElementCtorSummary> = BTreeMap::new();
    let mut prev_added: BTreeSet<JsName> = BTreeSet::new();
    for round in 0..4 {
        let mut newly_added: BTreeSet<JsName> = BTreeSet::new();
        for name in live {
            if ctors.contains_key(name) || runtime.runtime_fns.contains(name) {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if func.blocks[RBlockId(0)].params.is_empty() {
                continue;
            }
            let may_match = if round == 0 {
                func.blocks.iter().any(|blk| {
                    blk.all_ops().any(|op| {
                        call_host_intrinsic(op, interns) == Some(HostIntrinsic::ObjLit)
                            || matches!(
                                &op.kind,
                                OpKind::Call { semantic, .. }
                                    if matches!(
                                        semantic.host_payload(),
                                        Some(mires_object::jir::semantic::HostPayload::Extern(_))
                                    )
                            )
                    })
                })
            } else {
                func.blocks.iter().any(|blk| {
                    blk.all_ops().any(|op| {
                        matches!(
                            &op.kind,
                            OpKind::Call {
                                callee: RCallee::Direct { link_name, .. },
                                semantic: CallSemantic::Ordinary,
                                ..
                            } if interns.str(*link_name).is_some_and(|s| prev_added.contains(s))
                        )
                    })
                })
            };
            if !may_match {
                continue;
            }
            if let Some(summary) = try_summarize_element_ctor(func, interns, &ctors) {
                ctors.insert(name.clone(), summary);
                newly_added.insert(name.clone());
            }
        }
        if newly_added.is_empty() {
            break;
        }
        prev_added = newly_added;
    }
    ctors
}

fn try_summarize_element_ctor(
    func: &Func,
    interns: &Interns,
    ctors: &BTreeMap<JsName, ElementCtorSummary>,
) -> Option<ElementCtorSummary> {
    let params = &func.blocks[RBlockId(0)].params;
    if params.is_empty() {
        return None;
    }
    let ret_v = unique_return_value(func)?;
    let du = build_defs_and_uses(func);
    let peeled_ret = peel_value(func, interns, &du.defs, ret_v);
    let (rbi, roi) = du.defs[peeled_ret]?;
    let ret_op = func.blocks[rbi].op(roi)?;

    let mut elem_ops = 0usize;
    for (bi, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.all_ops().enumerate() {
            if supported_hook_method(op, interns).is_some()
                || is_unsupported_hook_call(op, interns)
                || is_create_context_call(op, interns)
                || is_error_or_suspense_op(op, interns)
            {
                return None;
            }
            if match_react_element_objlit(op, func, interns, &du.defs).is_some()
                || match_jsx_call(op, interns).is_some()
            {
                elem_ops += 1;
                if (bi, oi) != (rbi, roi) {
                    return None;
                }
            }
        }
    }

    let param_idx_of = |v: ValueId| -> Option<usize> {
        let p = peel_value(func, interns, &du.defs, v);
        params.iter().position(|&ep| ep == p)
    };

    if let Some(rel) = match_react_element_objlit(ret_op, func, interns, &du.defs) {
        if elem_ops != 1 {
            return None;
        }
        let direct_key = param_idx_of(rel.key).is_some()
            || is_null_or_undef_val(func, interns, &du.defs, rel.key);
        let null_ref = !is_element_clone_objlit(func, interns, &du.defs, rel)
            && !react_element_objlit_ref(ret_op, func, interns, &du.defs)
                .is_some_and(|rv| !is_null_or_undef_val(func, interns, &du.defs, rv));
        let type_param = param_idx_of(rel.tag_or_comp)?;
        let props_param = param_idx_of(rel.props);
        let key_param = param_idx_of(rel.key).or_else(|| {
            if is_null_or_undef_val(func, interns, &du.defs, rel.key) {
                None
            } else {
                (0..params.len()).find(|&i| i != type_param && Some(i) != props_param)
            }
        });
        return Some(ElementCtorSummary {
            type_param,
            props_param,
            key_param,
            template_safe: direct_key && null_ref && props_param.is_some(),
        });
    }

    if let Some(jsx_kind) = match_jsx_call(ret_op, interns) {
        if elem_ops != 1 || jsx_kind.is_create_element {
            return None;
        }
        let OpKind::Call { args, .. } = &ret_op.kind else {
            return None;
        };
        let type_param = param_idx_of(*args.first()?)?;
        let props_param = args.get(1).and_then(|&a1| param_idx_of(a1));
        let key_param = args.get(2).and_then(|&a2| param_idx_of(a2));
        let direct_key = args.len() <= 2
            || key_param.is_some()
            || args
                .get(2)
                .is_some_and(|&a2| is_null_or_undef_val(func, interns, &du.defs, a2));
        return Some(ElementCtorSummary {
            type_param,
            props_param,
            key_param,
            template_safe: direct_key && props_param.is_some(),
        });
    }

    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &ret_op.kind
    {
        if elem_ops != 0 {
            return None;
        }
        let inner = interns.str(*link_name).and_then(|s| ctors.get(s))?;
        let type_param = param_idx_of(*args.get(inner.type_param)?)?;
        let props_param = inner
            .props_param
            .and_then(|ip| args.get(ip))
            .and_then(|&ap| param_idx_of(ap));
        let key_param = inner
            .key_param
            .and_then(|ik| args.get(ik))
            .and_then(|&ak| param_idx_of(ak));
        let direct_key = inner.key_param.is_none()
            || key_param.is_some()
            || inner
                .key_param
                .and_then(|ik| args.get(ik))
                .is_some_and(|&ak| is_null_or_undef_val(func, interns, &du.defs, ak));
        return Some(ElementCtorSummary {
            type_param,
            props_param,
            key_param,
            template_safe: inner.template_safe && direct_key && props_param.is_some(),
        });
    }

    None
}

// =================================================================================================
// Whole-Program Bottom-Up SCC Fact Fixpoint
// =================================================================================================

pub(super) fn compute_island_facts(
    ctx: ProgramCtx<'_>,
    live: &BTreeSet<JsName>,
    facts: &ProgramReactFacts,
    runtime: &IslandRuntime,
    reg_sites: &[RegisteredComponentSite],
) -> (
    BTreeMap<JsName, IslandFacts>,
    BTreeMap<JsName, LocalFuncScan>,
    BTreeMap<JsName, ElementCtorSummary>,
) {
    let element_ctors = discover_element_ctor_wrappers(ctx.table, ctx.funcs, live, runtime);
    let mut reg_by_caller: BTreeMap<JsName, Vec<usize>> = BTreeMap::new();
    let mut reg_by_loc: BTreeMap<OpSite, usize> = BTreeMap::new();
    for (idx, site) in reg_sites.iter().enumerate() {
        reg_by_caller
            .entry(site.reg_caller.clone())
            .or_default()
            .push(idx);
        reg_by_loc.insert((site.reg_caller.clone(), site.block, site.op_idx), idx);
    }

    let scan_env = ScanEnv {
        prog: ctx,
        facts,
        runtime,
        element_ctors: &element_ctors,
        reg_sites,
        reg_by_caller: &reg_by_caller,
        reg_by_loc: &reg_by_loc,
    };

    let scan_targets: Vec<(&JsName, &Func, &Interns)> = live
        .iter()
        .filter(|name| !runtime.runtime_fns.contains(*name) && !element_ctors.contains_key(*name))
        .filter_map(|name| {
            let (func, interns) = ctx.func_and_interns(name)?;
            Some((name, func.as_func(), interns))
        })
        .collect();
    let scanned = if scan_targets.len() >= 16 && crate::par::num_threads() > 1 {
        crate::par::map(&scan_targets, |&(name, func, interns)| {
            (name, scan_env.scan_func(name, func, interns))
        })
    } else {
        scan_targets
            .iter()
            .map(|&(name, func, interns)| (name, scan_env.scan_func(name, func, interns)))
            .collect()
    };
    let mut local_scans: BTreeMap<JsName, LocalFuncScan> = BTreeMap::new();
    let mut island_facts: BTreeMap<JsName, IslandFacts> = BTreeMap::new();
    for (name, scan) in scanned {
        island_facts.insert(name.clone(), scan.base.clone());
        local_scans.insert(name.clone(), scan);
    }

    // Build deterministic bottom-up SCC traversal order covering all non-runtime live functions.
    let mut scc_order: Vec<Vec<JsName>> = Vec::new();
    let mut in_scc: BTreeSet<JsName> = BTreeSet::new();
    for scc in &facts.graph.sccs {
        let members: Vec<JsName> = scc
            .iter()
            .filter(|m| local_scans.contains_key(*m))
            .cloned()
            .collect();
        if !members.is_empty() {
            for m in &members {
                in_scc.insert(m.clone());
            }
            scc_order.push(members);
        }
    }
    for name in local_scans.keys() {
        if !in_scc.contains(name) {
            scc_order.push(vec![name.clone()]);
        }
    }

    for _ in 0..MAX_FIXPOINT_ITERS {
        let mut progress = false;
        for scc in &scc_order {
            if propagate_scc_facts(ctx, scc, &local_scans, reg_sites, &mut island_facts) {
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }

    (island_facts, local_scans, element_ctors)
}

fn propagate_scc_facts(
    ctx: ProgramCtx<'_>,
    scc: &[JsName],
    local_scans: &BTreeMap<JsName, LocalFuncScan>,
    reg_sites: &[RegisteredComponentSite],
    island_facts: &mut BTreeMap<JsName, IslandFacts>,
) -> bool {
    let scc_set: BTreeSet<&JsName> = scc.iter().collect();
    let mut merged = IslandFacts::default();
    let mut local_hosts_sum = 0u32;
    let mut external_callees: BTreeSet<JsName> = BTreeSet::new();
    let mut per_member_foreign: BTreeMap<JsName, ForeignAuditResult> = BTreeMap::new();

    for m in scc {
        let scan = &local_scans[m];
        let cur = &island_facts[m];
        merged.merge_propagated(&scan.base);
        merged.merge_propagated(cur);
        local_hosts_sum = local_hosts_sum.saturating_add(scan.local_host_el_count);

        for c in scan_render_callees(scan, reg_sites) {
            if !scc_set.contains(&c) {
                external_callees.insert(c);
            }
        }

        // Re-audit local foreign uses ONLY when direct foreign elements or callee foreign
        // returns/arg0-writes exist in `m` (otherwise `seed_sources` enqueues nothing and
        // `audit_foreign_uses_in_func` unconditionally returns `ForeignAuditResult::default()`).
        let may_have_foreign = scan.elements.iter().any(|el| match el.kind {
            ElementTypeKind::ForeignComp => true,
            ElementTypeKind::InternalComp(idx) => island_facts
                .get(&reg_sites[idx].comp_body)
                .is_some_and(|cf| cf.has(IslandFactFlags::HAS_FOREIGN_COMP)),
            _ => false,
        }) || scan.box_or_memo_closures.iter().any(|c| {
            island_facts
                .get(c)
                .is_some_and(|cf| cf.has(IslandFactFlags::RETURNS_FOREIGN))
        }) || scan.direct_callees.iter().any(|c| {
            island_facts.get(c).is_some_and(|cf| {
                cf.has(IslandFactFlags::RETURNS_FOREIGN)
                    || cf.has(IslandFactFlags::WRITES_FOREIGN_TO_ARG0)
            })
        });
        if may_have_foreign {
            if let Some((func, interns)) = ctx.func_and_interns(m) {
                let audit = audit_foreign_uses_in_func(
                    func,
                    interns,
                    ctx.items,
                    scan,
                    reg_sites,
                    island_facts,
                );
                if audit.has(ForeignAuditResult::SAW_FOREIGN) {
                    merged.set(IslandFactFlags::HAS_FOREIGN_COMP);
                }
                if audit.has(ForeignAuditResult::HAS_UNSAFE_FOREIGN) {
                    merged.set(IslandFactFlags::HAS_UNSAFE_FOREIGN);
                }
                per_member_foreign.insert(m.clone(), audit);
            }
        }
    }

    let mut ext_hosts_sum = 0u32;
    for c in &external_callees {
        let Some(cf) = island_facts.get(c) else {
            continue;
        };
        merged.merge_propagated(cf);
        ext_hosts_sum = ext_hosts_sum.saturating_add(cf.host_el_count);
    }
    merged.host_el_count = local_hosts_sum
        .saturating_add(ext_hosts_sum)
        .min(MAX_HOST_EL_COUNT);

    let mut progress = false;
    for m in scc {
        let m_audit = per_member_foreign.get(m).copied().unwrap_or_default();
        let mut next = merged.clone();
        if m_audit.has(ForeignAuditResult::HAS_UNSAFE_FOREIGN) {
            next.set(IslandFactFlags::HAS_UNSAFE_FOREIGN);
        }
        if island_facts[m].has(IslandFactFlags::RETURNS_FOREIGN)
            || m_audit.has(ForeignAuditResult::RETURNS_FOREIGN)
        {
            next.set(IslandFactFlags::RETURNS_FOREIGN);
        }
        if island_facts[m].has(IslandFactFlags::WRITES_FOREIGN_TO_ARG0)
            || m_audit.has(ForeignAuditResult::WRITES_FOREIGN_TO_ARG0)
        {
            next.set(IslandFactFlags::WRITES_FOREIGN_TO_ARG0);
        }
        if island_facts[m] != next {
            island_facts.insert(m.clone(), next);
            progress = true;
        }
    }
    progress
}

pub(super) fn scan_render_callees(
    scan: &LocalFuncScan,
    reg_sites: &[RegisteredComponentSite],
) -> BTreeSet<JsName> {
    let mut out = BTreeSet::new();
    for c in &scan.direct_callees {
        out.insert(c.clone());
    }
    for c in &scan.box_or_memo_closures {
        out.insert(c.clone());
    }
    for &idx in &scan.internal_comp_sites {
        out.insert(reg_sites[idx].comp_body.clone());
    }
    for c in &scan.indirect_callees {
        out.insert(c.clone());
    }
    out
}

// =================================================================================================
// Per-Function Scanner & Element Classification
// =================================================================================================

struct ScanEnv<'a> {
    prog: ProgramCtx<'a>,
    facts: &'a ProgramReactFacts,
    runtime: &'a IslandRuntime,
    element_ctors: &'a BTreeMap<JsName, ElementCtorSummary>,
    reg_sites: &'a [RegisteredComponentSite],
    reg_by_caller: &'a BTreeMap<JsName, Vec<usize>>,
    reg_by_loc: &'a BTreeMap<OpSite, usize>,
}

struct ScannedElement {
    el_type: ValueId,
    props: Option<ValueId>,
    key: Option<ValueId>,
    ref_val: Option<ValueId>,
    is_clone: bool,
    is_create_element: bool,
    inline_child_count: usize,
}

#[derive(Default)]
struct LocalScanAcc {
    base: IslandFacts,
    local_plugins: ReactPluginUsage,
    box_or_memo_closures: Vec<JsName>,
    saw_vec_arr: bool,
}

impl<'a> ScanEnv<'a> {
    fn classifier(&self) -> ElementTypeClassifier<'a> {
        ElementTypeClassifier {
            prog: self.prog,
            reg_sites: self.reg_sites,
            reg_by_caller: self.reg_by_caller,
            reg_by_loc: self.reg_by_loc,
        }
    }

    fn scan_func(&self, fn_name: &JsName, func: &Func, interns: &Interns) -> LocalFuncScan {
        let du = build_defs_and_uses(func);
        let doms = Dominators::of(func);

        let mut acc = LocalScanAcc::default();
        let mut elements = Vec::new();
        let mut direct_callees = Vec::new();
        let mut internal_comp_sites = Vec::new();
        let mut indirect_callees = Vec::new();
        let mut saw_jsx = false;

        let classify_fn = ClassifyFn {
            name: fn_name,
            func,
            interns,
            defs: &du.defs,
        };

        for (bi, blk) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for (oi, op) in blk.all_ops().enumerate() {
                self.scan_hooks_and_intrinsics(func, interns, &du, op, &mut acc);

                if let Some(el) = self.match_element_construction(func, interns, &du, op) {
                    saw_jsx = true;
                    if el
                        .key
                        .is_some_and(|k| !is_null_or_undef_val(func, interns, &du.defs, k))
                    {
                        acc.base.set(IslandFactFlags::HAS_KEYED_LIST);
                    }
                    let mut visited = BTreeSet::new();
                    let kind = if el.is_clone {
                        ElementTypeKind::Fragment
                    } else {
                        self.classifier()
                            .classify(classify_fn, el.el_type, &mut visited, 0)
                    };
                    if !el.is_clone {
                        let inspect_ctx = ElementInspectCtx {
                            func,
                            interns,
                            du: &du,
                            prog: self.prog,
                            element_ctors: self.element_ctors,
                        };
                        inspect_ctx.inspect_element_plugins(
                            kind,
                            el.el_type,
                            el.props,
                            el.ref_val,
                            &mut acc.local_plugins,
                        );
                    }
                    record_element_kind(&mut acc.base, &mut internal_comp_sites, kind);
                    elements.push(ElementSite {
                        block: bi,
                        op_idx: oi,
                        result: op.result,
                        props: el.props,
                        kind,
                        is_create_element: el.is_create_element,
                        inline_child_count: el.inline_child_count,
                    });
                }

                self.scan_call_edges(
                    interns,
                    op,
                    &mut direct_callees,
                    &mut indirect_callees,
                    &mut acc.local_plugins,
                );
            }
        }

        if acc.saw_vec_arr && saw_jsx {
            acc.base.set(IslandFactFlags::HAS_KEYED_LIST);
        }

        let local_host_el_count = acc.base.host_el_count;
        LocalFuncScan {
            base: acc.base,
            local_plugins: acc.local_plugins,
            local_host_el_count,
            elements,
            direct_callees,
            box_or_memo_closures: acc.box_or_memo_closures,
            internal_comp_sites,
            indirect_callees,
        }
    }

    fn scan_hooks_and_intrinsics(
        &self,
        func: &Func,
        interns: &Interns,
        du: &DefsAndUses,
        op: &Op,
        acc: &mut LocalScanAcc,
    ) {
        if let Some(method) = supported_hook_method(op, interns) {
            acc.base.set(IslandFactFlags::CALLS_SUPPORTED_HOOK);
            match method {
                "ux" => {
                    acc.base.set(IslandFactFlags::READS_CONTEXT);
                    acc.local_plugins.ctx = true;
                }
                "ur" | "uf" | "um" | "ue" | "ul" | "ui" => {
                    acc.local_plugins.extra_hooks = true;
                }
                _ => {}
            }
            if method == "um" {
                if let OpKind::Call { args, .. } = &op.kind {
                    if let Some(&factory_arg) = args.first() {
                        if let Some(cfn) = resolve_callback_arg_fn(
                            func,
                            interns,
                            &du.defs,
                            self.prog.items,
                            factory_arg,
                        ) {
                            if !self.runtime.runtime_fns.contains(&cfn) {
                                acc.box_or_memo_closures.push(cfn);
                            }
                        }
                    }
                }
            }
        } else if is_unsupported_hook_call(op, interns) {
            acc.base.set(IslandFactFlags::HAS_UNSUPPORTED_HOOK);
        }

        if is_create_context_call(op, interns) {
            acc.base.set(IslandFactFlags::PROVIDES_CONTEXT);
            acc.local_plugins.ctx = true;
        }
        if is_error_or_suspense_op(op, interns) {
            acc.base.set(IslandFactFlags::CALLS_ERROR_OR_SUSPENSE);
        }
        if is_new_js_map_call(op, interns) {
            acc.base.set(IslandFactFlags::HAS_KEYED_LIST);
        }

        let Some(intr) = call_host_intrinsic(op, interns) else {
            return;
        };
        let OpKind::Call { args, .. } = &op.kind else {
            return;
        };
        match intr {
            HostIntrinsic::VecArr => {
                acc.saw_vec_arr = true;
            }
            HostIntrinsic::PropSet => {
                if args.len() == 3
                    && static_str_peeled(func, interns, &du.defs, args[1]).as_deref() == Some("key")
                {
                    acc.base.set(IslandFactFlags::HAS_KEYED_LIST);
                }
            }
            HostIntrinsic::BoxRef | HostIntrinsic::BoxMut => {
                if let Some(&clos) = args.get(1) {
                    if let Some(cfn) =
                        resolve_closure_fn_name(func.values[clos].ty, interns, self.prog.items)
                    {
                        if !self.runtime.runtime_fns.contains(&cfn) {
                            acc.box_or_memo_closures.push(cfn);
                        }
                    }
                }
            }
            HostIntrinsic::Try => {
                if let Some(&clos) = args.first() {
                    if let Some(cfn) =
                        resolve_closure_fn_name(func.values[clos].ty, interns, self.prog.items)
                    {
                        if !self.runtime.runtime_fns.contains(&cfn) {
                            acc.box_or_memo_closures.push(cfn);
                        }
                    }
                }
            }
            HostIntrinsic::CallbackScoped
            | HostIntrinsic::CallbackScopedMut
            | HostIntrinsic::CallbackScopedOnce => {
                // Both `args[0]` (the scoped callback, e.g. `use_state`/`use_memo` lazy init) and
                // `args[1]` (the synchronous scope body, e.g. calling `react_use_state`) execute
                // synchronously during the call and must be included in island reachability,
                // hook classification, plugin needs, and hook rewriting.
                for &clos in args.iter().take(2) {
                    if let Some(cfn) =
                        resolve_closure_fn_name(func.values[clos].ty, interns, self.prog.items)
                    {
                        if !self.runtime.runtime_fns.contains(&cfn) {
                            acc.box_or_memo_closures.push(cfn);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn match_element_construction(
        &self,
        func: &Func,
        interns: &Interns,
        du: &DefsAndUses,
        op: &Op,
    ) -> Option<ScannedElement> {
        if let Some(rel) = match_react_element_objlit(op, func, interns, &du.defs) {
            let is_clone = is_element_clone_objlit(func, interns, &du.defs, rel);
            let ref_val = (!is_clone)
                .then(|| react_element_objlit_ref(op, func, interns, &du.defs))
                .flatten();
            return Some(ScannedElement {
                el_type: rel.tag_or_comp,
                props: Some(rel.props),
                key: Some(rel.key),
                ref_val,
                is_clone,
                is_create_element: false,
                inline_child_count: 0,
            });
        }
        if let Some(jsx_kind) = match_jsx_call(op, interns) {
            let OpKind::Call { args, .. } = &op.kind else {
                return None;
            };
            let &el_type = args.first()?;
            return Some(ScannedElement {
                el_type,
                props: args.get(1).copied(),
                key: (!jsx_kind.is_create_element)
                    .then(|| args.get(2).copied())
                    .flatten(),
                ref_val: None,
                is_clone: false,
                is_create_element: jsx_kind.is_create_element,
                inline_child_count: if jsx_kind.is_create_element {
                    args.len().saturating_sub(2)
                } else {
                    0
                },
            });
        }
        if let OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            semantic: CallSemantic::Ordinary,
            ..
        } = &op.kind
        {
            if let Some(ctor) = interns
                .str(*link_name)
                .and_then(|s| self.element_ctors.get(s))
            {
                let &el_type = args.get(ctor.type_param)?;
                return Some(ScannedElement {
                    el_type,
                    props: ctor.props_param.and_then(|pi| args.get(pi).copied()),
                    key: ctor.key_param.and_then(|ki| args.get(ki).copied()),
                    ref_val: None,
                    is_clone: false,
                    is_create_element: false,
                    inline_child_count: 0,
                });
            }
        }
        None
    }

    fn scan_call_edges(
        &self,
        interns: &Interns,
        op: &Op,
        direct_callees: &mut Vec<JsName>,
        indirect_callees: &mut Vec<JsName>,
        local_plugins: &mut ReactPluginUsage,
    ) {
        let OpKind::Call {
            callee, semantic, ..
        } = &op.kind
        else {
            return;
        };
        match callee {
            RCallee::Direct { link_name, .. } if matches!(semantic, CallSemantic::Ordinary) => {
                if let Some(cname) = interns.str(*link_name) {
                    let target = JsName::new(cname.to_owned());
                    if !self.runtime.runtime_fns.contains(&target)
                        && !self.element_ctors.contains_key(&target)
                    {
                        direct_callees.push(target);
                    }
                }
            }
            RCallee::Indirect { signature, .. } => {
                if let Some(targets) = self.facts.graph.fn_pointer_targets.get(signature) {
                    for item_id in targets {
                        if let Some(names) = self.facts.graph.by_item.get(item_id) {
                            for target in names {
                                if !self.runtime.runtime_fns.contains(target) {
                                    indirect_callees.push(target.clone());
                                }
                            }
                        }
                    }
                } else {
                    // Unbounded indirect call: fail closed on optional runtime plugins.
                    *local_plugins = all_runtime_plugins();
                }
            }
            _ => {}
        }
    }
}

// =================================================================================================
// Per-Element Optional Plugin Inspection
// =================================================================================================

struct ElementInspectCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    prog: ProgramCtx<'a>,
    element_ctors: &'a BTreeMap<JsName, ElementCtorSummary>,
}

impl<'a> ElementInspectCtx<'a> {
    fn inspect_ref_and_host_props(
        &self,
        props_opt: Option<ValueId>,
        ref_val: Option<ValueId>,
        needs: &mut ReactPluginUsage,
    ) {
        if ref_val
            .is_some_and(|rv| !is_null_or_undef_val(self.func, self.interns, &self.du.defs, rv))
        {
            needs.extra_hooks = true;
        }
        self.inspect_host_element_props(props_opt, needs);
    }

    fn inspect_element_plugins(
        &self,
        kind: ElementTypeKind,
        tag_or_comp: ValueId,
        props_opt: Option<ValueId>,
        ref_val: Option<ValueId>,
        needs: &mut ReactPluginUsage,
    ) {
        match kind {
            ElementTypeKind::HostTag => {
                if host_tag_may_be_svg(self.func, self.interns, &self.du.defs, tag_or_comp) {
                    needs.svg = true;
                }
                self.inspect_ref_and_host_props(props_opt, ref_val, needs);
            }
            ElementTypeKind::Provider => {
                needs.ctx = true;
            }
            ElementTypeKind::ForeignComp => {
                if !is_module_import_component(
                    self.prog,
                    self.func,
                    self.interns,
                    &self.du.defs,
                    tag_or_comp,
                    0,
                ) {
                    // Unknown/dynamic element type: fail closed on Context, SVG, and host props.
                    needs.ctx = true;
                    needs.svg = true;
                    self.inspect_ref_and_host_props(props_opt, ref_val, needs);
                }
            }
            ElementTypeKind::ErrorOrSuspense => {
                *needs = all_runtime_plugins();
            }
            ElementTypeKind::Fragment | ElementTypeKind::InternalComp(_) => {}
        }
    }

    fn inspect_host_element_props(&self, props_opt: Option<ValueId>, needs: &mut ReactPluginUsage) {
        let Some(props_root) = props_opt else {
            return;
        };
        let mut stack = vec![props_root];
        let mut seen = BTreeSet::new();

        while let Some(v) = stack.pop() {
            let p = peel_value(self.func, self.interns, &self.du.defs, v);
            if !seen.insert(p) {
                continue;
            }
            if seen.len() > 16 {
                fail_closed_dynamic_props(needs);
                return;
            }
            let Some((bi, oi)) = self.du.defs[p] else {
                if let Some(incoming) = block_param_incoming_args(self.func, p) {
                    if !incoming.is_empty() {
                        stack.extend(incoming);
                        continue;
                    }
                }
                fail_closed_dynamic_props(needs);
                return;
            };
            let Some(op) = self.func.blocks[bi].op(oi) else {
                fail_closed_dynamic_props(needs);
                return;
            };
            match call_host_intrinsic(op, self.interns) {
                Some(HostIntrinsic::Null | HostIntrinsic::Undefined) => continue,
                Some(HostIntrinsic::SlotGet) => {
                    let OpKind::Call { args, .. } = &op.kind else {
                        fail_closed_dynamic_props(needs);
                        return;
                    };
                    if args.len() == 2
                        && is_memo_cache_arr_val(self.func, self.interns, &self.du.defs, args[0])
                    {
                        if let Some(stored) = collect_slot_set_values(
                            self.func,
                            self.interns,
                            &self.du.defs,
                            args[0],
                            args[1],
                        ) {
                            stack.extend(stored);
                            continue;
                        }
                    }
                    fail_closed_dynamic_props(needs);
                    return;
                }
                Some(HostIntrinsic::ObjLit) => {
                    let OpKind::Call { args, .. } = &op.kind else {
                        fail_closed_dynamic_props(needs);
                        return;
                    };
                    if !args.len().is_multiple_of(2) {
                        fail_closed_dynamic_props(needs);
                        return;
                    }
                    for pair in args.as_chunks::<2>().0 {
                        let Some(key) =
                            static_str_peeled(self.func, self.interns, &self.du.defs, pair[0])
                        else {
                            fail_closed_dynamic_props(needs);
                            return;
                        };
                        record_host_prop_key(&key, needs);
                    }
                    if !self.audit_host_props_objlit_uses(p, needs) {
                        fail_closed_dynamic_props(needs);
                        return;
                    }
                }
                _ => {
                    if let Some(arg0) =
                        identity_wrapper_arg(op, self.interns, self.prog.table, self.prog.funcs)
                    {
                        stack.push(arg0);
                        continue;
                    }
                    fail_closed_dynamic_props(needs);
                    return;
                }
            }
        }
    }

    fn audit_host_props_objlit_uses(&self, obj_val: ValueId, needs: &mut ReactPluginUsage) -> bool {
        struct Policy<'a, 'b> {
            ctx: &'a ElementInspectCtx<'a>,
            needs: &'b mut ReactPluginUsage,
        }
        impl UseAuditPolicy for Policy<'_, '_> {
            fn term_mode(&self) -> TermUseMode {
                TermUseMode::ForwardBlockParams
            }
            fn forward_flags(&self) -> UseForwardFlags {
                UseForwardFlags::STANDARD_JS_WRAPPER
            }
            fn id_wrapper_tables(&self) -> Option<(&BTreeMap<JsName, LinkItem>, &FuncTable)> {
                Some((self.ctx.prog.table, self.ctx.prog.funcs))
            }
            fn on_op(&mut self, v: ValueId, _bi: RBlockId, _oi: usize, op: &Op) -> UseStep {
                if is_host_element_props_consumer(
                    op,
                    self.ctx.func,
                    self.ctx.interns,
                    &self.ctx.du.defs,
                    self.ctx.element_ctors,
                    v,
                ) {
                    return UseStep::Accept;
                }
                if let OpKind::Call { args, .. } = &op.kind {
                    if let Some(intr) = call_host_intrinsic(op, self.ctx.interns) {
                        return match intr {
                            HostIntrinsic::Erase | HostIntrinsic::Read if args.len() == 1 => {
                                UseStep::Follow(op.result)
                            }
                            HostIntrinsic::PropSet
                                if args.len() == 3 && args[0] == v && args[2] != v =>
                            {
                                let Some(key) = static_str_peeled(
                                    self.ctx.func,
                                    self.ctx.interns,
                                    &self.ctx.du.defs,
                                    args[1],
                                ) else {
                                    return UseStep::Reject;
                                };
                                record_host_prop_key(&key, self.needs);
                                UseStep::Accept
                            }
                            HostIntrinsic::PropGet if args.len() == 2 && args[0] == v => {
                                UseStep::Accept
                            }
                            HostIntrinsic::SlotSet
                                if args.len() == 3
                                    && args[2] == v
                                    && is_memo_cache_arr_val(
                                        self.ctx.func,
                                        self.ctx.interns,
                                        &self.ctx.du.defs,
                                        args[0],
                                    ) =>
                            {
                                UseStep::Accept
                            }
                            HostIntrinsic::StrictEq
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull => UseStep::Accept,
                            _ => UseStep::Reject,
                        };
                    }
                    if is_object_is_call(op, self.ctx.interns) {
                        return UseStep::Accept;
                    }
                }
                UseStep::TryForward
            }
        }
        UseAudit::new(
            self.func,
            self.interns,
            self.du,
            Policy { ctx: self, needs },
        )
        .run(obj_val)
    }
}

fn host_tag_may_be_svg(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> bool {
    let mut stack = vec![val];
    let mut seen = BTreeSet::new();
    while let Some(v) = stack.pop() {
        let p = peel_value(func, interns, defs, v);
        if !seen.insert(p) {
            continue;
        }
        if seen.len() > 16 {
            return true;
        }
        if let Some(tag) = static_str_peeled(func, interns, defs, p) {
            if is_svg_tag(&tag) {
                return true;
            }
            continue;
        }
        if defs[p].is_none() {
            if let Some(incoming) = block_param_incoming_args(func, p) {
                if !incoming.is_empty() {
                    stack.extend(incoming);
                    continue;
                }
            }
        }
        // Dynamic/unknown host tag string: fail closed.
        return true;
    }
    false
}

pub(super) fn is_svg_tag(tag: &str) -> bool {
    const SVG_TAGS: &[&str] = &[
        "svg",
        "animate",
        "animatemotion",
        "animatetransform",
        "circle",
        "clippath",
        "defs",
        "desc",
        "ellipse",
        "feblend",
        "fecolormatrix",
        "fecomponenttransfer",
        "fecomposite",
        "feconvolvematrix",
        "fediffuselighting",
        "fedisplacementmap",
        "fedistantlight",
        "fedropshadow",
        "feflood",
        "fefunca",
        "fefuncb",
        "fefuncg",
        "fefuncr",
        "fegaussianblur",
        "feimage",
        "femerge",
        "femergenode",
        "femorphology",
        "feoffset",
        "fepointlight",
        "fespecularlighting",
        "fespotlight",
        "fetile",
        "feturbulence",
        "filter",
        "foreignobject",
        "g",
        "image",
        "line",
        "lineargradient",
        "marker",
        "mask",
        "metadata",
        "mpath",
        "path",
        "pattern",
        "polygon",
        "polyline",
        "radialgradient",
        "rect",
        "set",
        "stop",
        "switch",
        "symbol",
        "text",
        "textpath",
        "tspan",
        "use",
        "view",
    ];
    SVG_TAGS.iter().any(|s| tag.eq_ignore_ascii_case(s))
}

fn is_bool_html_attr(key: &str) -> bool {
    const BOOL_ATTRS: &[&str] = &[
        "disabled",
        "checked",
        "selected",
        "readonly",
        "required",
        "multiple",
        "hidden",
        "open",
        "autofocus",
        "muted",
        "loop",
        "controls",
        "autoplay",
        "novalidate",
        "reversed",
        "inert",
        "default",
        "defer",
        "async",
        "ismap",
        "allowfullscreen",
        "playsinline",
        "formnovalidate",
        "itemscope",
        "nomodule",
        "disablepictureinpicture",
        "disableremoteplayback",
    ];
    BOOL_ATTRS.iter().any(|a| key.eq_ignore_ascii_case(a))
}

fn is_module_import_component(
    prog: ProgramCtx<'_>,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
    depth: u8,
) -> bool {
    if depth >= 4 {
        return false;
    }
    let peeled = peel_value(func, interns, defs, val);
    let Some((bi, oi)) = defs[peeled] else {
        return false;
    };
    let Some(op) = func.blocks[bi].op(oi) else {
        return false;
    };
    if let Some(desc) = decode_extern_desc(op, interns) {
        return matches!(
            desc.op,
            JsOp::Get {
                root: MemberRoot::Module(_),
                ..
            }
        );
    }
    if matches!(
        call_host_intrinsic(op, interns),
        Some(HostIntrinsic::Once | HostIntrinsic::Init)
    ) {
        if let OpKind::Call { args, .. } = &op.kind {
            if let Some(&clos) = args.first() {
                if let Some(init_fn) =
                    resolve_closure_fn_name(func.values[clos].ty, interns, prog.items)
                {
                    if let Some((of, oi_int)) = prog.func_and_interns(&init_fn) {
                        if let Some(ret_v) = unique_return_value(of) {
                            let odu = build_defs_and_uses(of);
                            return is_module_import_component(
                                prog,
                                of,
                                oi_int,
                                &odu.defs,
                                ret_v,
                                depth + 1,
                            );
                        }
                    }
                }
            }
        }
        return false;
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    {
        if args.is_empty() {
            if let Some(cname) = interns.str(*link_name) {
                let helper = JsName::new(cname.to_owned());
                if let Some((hf, hi)) = prog.func_and_interns(&helper) {
                    if let Some(ret_v) = unique_return_value(hf) {
                        let hdu = build_defs_and_uses(hf);
                        return is_module_import_component(
                            prog,
                            hf,
                            hi,
                            &hdu.defs,
                            ret_v,
                            depth + 1,
                        );
                    }
                }
            }
        }
    }
    false
}

fn record_host_prop_key(key: &str, needs: &mut ReactPluginUsage) {
    if key == "ref" {
        needs.extra_hooks = true;
    } else if key == "style" {
        needs.style = true;
    } else if is_bool_html_attr(key) {
        needs.bool_attr = true;
    }
}

fn is_host_element_props_consumer(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
    props_val: ValueId,
) -> bool {
    if let Some(rel) = match_react_element_objlit(op, func, interns, defs) {
        return rel.props == props_val;
    }
    if match_jsx_call(op, interns).is_some() {
        if let OpKind::Call { args, .. } = &op.kind {
            return args.get(1) == Some(&props_val) && args.first() != Some(&props_val);
        }
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    {
        if let Some(ctor) = interns.str(*link_name).and_then(|s| element_ctors.get(s)) {
            return ctor.props_param.and_then(|pi| args.get(pi)) == Some(&props_val);
        }
    }
    false
}

fn record_element_kind(
    base: &mut IslandFacts,
    internal_comp_sites: &mut Vec<usize>,
    kind: ElementTypeKind,
) {
    match kind {
        ElementTypeKind::HostTag => {
            base.host_el_count = base.host_el_count.saturating_add(1).min(MAX_HOST_EL_COUNT);
        }
        ElementTypeKind::Fragment => {}
        ElementTypeKind::Provider => {
            base.set(IslandFactFlags::PROVIDES_CONTEXT);
        }
        ElementTypeKind::ErrorOrSuspense => {
            base.set(IslandFactFlags::CALLS_ERROR_OR_SUSPENSE);
        }
        ElementTypeKind::InternalComp(site_idx) => {
            internal_comp_sites.push(site_idx);
        }
        ElementTypeKind::ForeignComp => {
            base.set(IslandFactFlags::HAS_FOREIGN_COMP);
        }
    }
}

fn resolve_callback_arg_fn(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    items: &ItemIndex,
    val: ValueId,
) -> Option<JsName> {
    let peeled = peel_value(func, interns, defs, val);
    let (bi, oi) = defs[peeled]?;
    let op = func.blocks[bi].op(oi)?;
    if matches!(
        call_host_intrinsic(op, interns),
        Some(HostIntrinsic::Callback0 | HostIntrinsic::Callback1)
    ) {
        if let OpKind::Call { args, .. } = &op.kind {
            if let Some(&clos) = args.first() {
                return resolve_closure_fn_name(func.values[clos].ty, interns, items);
            }
        }
    }
    None
}

// =================================================================================================
// Element Type Classifier
// =================================================================================================

#[derive(Clone, Copy)]
struct ClassifyFn<'a> {
    name: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    defs: &'a IndexVec<ValueId, Option<(RBlockId, usize)>>,
}

struct ElementTypeClassifier<'a> {
    prog: ProgramCtx<'a>,
    reg_sites: &'a [RegisteredComponentSite],
    reg_by_caller: &'a BTreeMap<JsName, Vec<usize>>,
    reg_by_loc: &'a BTreeMap<OpSite, usize>,
}

impl<'a> ElementTypeClassifier<'a> {
    fn classify(
        &self,
        cf: ClassifyFn<'_>,
        val: ValueId,
        visited: &mut BTreeSet<(JsName, ValueId)>,
        depth: u8,
    ) -> ElementTypeKind {
        if depth >= MAX_CLASSIFY_DEPTH {
            return ElementTypeKind::ForeignComp;
        }
        let peeled = peel_value(cf.func, cf.interns, cf.defs, val);
        let visit_key = (cf.name.clone(), peeled);
        if !visited.insert(visit_key.clone()) {
            return ElementTypeKind::ForeignComp;
        }
        let res = self.classify_peeled(cf, peeled, visited, depth);
        visited.remove(&visit_key);
        res
    }

    fn classify_peeled(
        &self,
        cf: ClassifyFn<'_>,
        peeled: ValueId,
        visited: &mut BTreeSet<(JsName, ValueId)>,
        depth: u8,
    ) -> ElementTypeKind {
        if static_str_peeled(cf.func, cf.interns, cf.defs, peeled).is_some()
            || is_string_tag_ty(&cf.interns.types, cf.func.values[peeled].ty)
        {
            return ElementTypeKind::HostTag;
        }

        let Some((bi, oi)) = cf.defs[peeled] else {
            // Non-entry block parameter (phi merge): handles `ctx.Provider || ctx` cleanly.
            if let Some(incoming) = block_param_incoming_args(cf.func, peeled) {
                return self.classify_phi(cf, &incoming, visited, depth);
            }
            return ElementTypeKind::ForeignComp;
        };

        if let Some(&site_idx) = self.reg_by_loc.get(&(cf.name.clone(), bi, oi)) {
            return if self.reg_sites[site_idx].force_react {
                ElementTypeKind::ForeignComp
            } else {
                ElementTypeKind::InternalComp(site_idx)
            };
        }

        let Some(op) = cf.func.blocks[bi].op(oi) else {
            return ElementTypeKind::ForeignComp;
        };

        if let Some(intr) = call_host_intrinsic(op, cf.interns) {
            match intr {
                HostIntrinsic::PropGet => {
                    if let OpKind::Call { args, .. } = &op.kind {
                        if args.len() == 2
                            && static_str_peeled(cf.func, cf.interns, cf.defs, args[1]).as_deref()
                                == Some("Provider")
                        {
                            return ElementTypeKind::Provider;
                        }
                    }
                    return ElementTypeKind::ForeignComp;
                }
                HostIntrinsic::Once | HostIntrinsic::Init => {
                    if let OpKind::Call { args, .. } = &op.kind {
                        if let Some(&clos) = args.first() {
                            if let Some(init_fn) = resolve_closure_fn_name(
                                cf.func.values[clos].ty,
                                cf.interns,
                                self.prog.items,
                            ) {
                                if let Some(indices) = self.reg_by_caller.get(&init_fn) {
                                    if let Some(&site_idx) = indices.first() {
                                        return if self.reg_sites[site_idx].force_react {
                                            ElementTypeKind::ForeignComp
                                        } else {
                                            ElementTypeKind::InternalComp(site_idx)
                                        };
                                    }
                                }
                                return self.classify_helper_return(&init_fn, visited, depth + 1);
                            }
                        }
                    }
                    return ElementTypeKind::ForeignComp;
                }
                HostIntrinsic::SlotGet => {
                    if let OpKind::Call { args, .. } = &op.kind {
                        if args.len() == 2 {
                            if let Some(stored_vals) = collect_slot_set_values(
                                cf.func, cf.interns, cf.defs, args[0], args[1],
                            ) {
                                return self.classify_phi(cf, &stored_vals, visited, depth);
                            }
                        }
                    }
                    return ElementTypeKind::ForeignComp;
                }
                _ => {}
            }
        }

        if let Some(desc) = decode_extern_desc(op, cf.interns) {
            return match &desc.op {
                JsOp::Get {
                    root: MemberRoot::Module(spec),
                    ..
                } => {
                    if matches!(
                        spec.as_str(),
                        "react/jsx-runtime" | "react/jsx-dev-runtime" | "react"
                    ) && desc.name == "Fragment"
                    {
                        ElementTypeKind::Fragment
                    } else if spec.as_str() == "react"
                        && matches!(desc.name.as_str(), "Suspense" | "Component")
                    {
                        ElementTypeKind::ErrorOrSuspense
                    } else {
                        ElementTypeKind::ForeignComp
                    }
                }
                JsOp::Get {
                    root: MemberRoot::Argument,
                    ..
                } if desc.name == "Provider" => ElementTypeKind::Provider,
                JsOp::Call {
                    root: BindingRoot::Module(spec),
                    ..
                } if spec.as_str() == "react" && desc.name == "createContext" => {
                    ElementTypeKind::Provider
                }
                _ => ElementTypeKind::ForeignComp,
            };
        }

        if is_error_or_suspense_op(op, cf.interns) {
            return ElementTypeKind::ErrorOrSuspense;
        }

        if let OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic: CallSemantic::Ordinary,
            ..
        } = &op.kind
        {
            if let Some(cname) = cf.interns.str(*link_name) {
                let callee_name = JsName::new(cname.to_owned());
                return self.classify_helper_return(&callee_name, visited, depth + 1);
            }
        }

        ElementTypeKind::ForeignComp
    }

    fn classify_phi(
        &self,
        cf: ClassifyFn<'_>,
        incoming: &[ValueId],
        visited: &mut BTreeSet<(JsName, ValueId)>,
        depth: u8,
    ) -> ElementTypeKind {
        if incoming.is_empty() {
            return ElementTypeKind::ForeignComp;
        }

        // Recognize `let provider = ctx.Provider; if provider == null || undef { ctx } else { provider }`.
        let mut provider_bases: BTreeSet<ValueId> = BTreeSet::new();
        for &arg in incoming {
            if let Some(base) = provider_prop_get_base(cf.func, cf.interns, cf.defs, arg) {
                provider_bases.insert(base);
            }
        }
        if !provider_bases.is_empty() {
            let all_match = incoming.iter().all(|&arg| {
                provider_prop_get_base(cf.func, cf.interns, cf.defs, arg).is_some()
                    || provider_bases.contains(&peel_value(cf.func, cf.interns, cf.defs, arg))
            });
            if all_match {
                return ElementTypeKind::Provider;
            }
        }

        let mut kinds = Vec::with_capacity(incoming.len());
        for &arg in incoming {
            kinds.push(self.classify(cf, arg, visited, depth + 1));
        }
        if kinds.contains(&ElementTypeKind::ErrorOrSuspense) {
            return ElementTypeKind::ErrorOrSuspense;
        }
        let first = kinds[0];
        if kinds.iter().all(|&k| k == first) {
            first
        } else {
            ElementTypeKind::ForeignComp
        }
    }

    fn classify_helper_return(
        &self,
        callee_name: &JsName,
        visited: &mut BTreeSet<(JsName, ValueId)>,
        depth: u8,
    ) -> ElementTypeKind {
        let Some((cf, ci)) = self.prog.func_and_interns(callee_name) else {
            return ElementTypeKind::ForeignComp;
        };
        for blk in &cf.blocks {
            for op in blk.all_ops() {
                if is_error_or_suspense_op(op, ci) {
                    return ElementTypeKind::ErrorOrSuspense;
                }
            }
        }
        let Some(ret_v) = unique_return_value(cf) else {
            return ElementTypeKind::ForeignComp;
        };
        let cdu = build_defs_and_uses(cf);
        let callee_fn = ClassifyFn {
            name: callee_name,
            func: cf,
            interns: ci,
            defs: &cdu.defs,
        };
        self.classify(callee_fn, ret_v, visited, depth)
    }
}

fn provider_prop_get_base(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> Option<ValueId> {
    let peeled = peel_value(func, interns, defs, val);
    let (bi, oi) = defs[peeled]?;
    let op = func.blocks[bi].op(oi)?;
    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::PropGet) {
        if let OpKind::Call { args, .. } = &op.kind {
            if args.len() == 2
                && static_str_peeled(func, interns, defs, args[1]).as_deref() == Some("Provider")
            {
                return Some(peel_value(func, interns, defs, args[0]));
            }
        }
    }
    if is_js_arg_prop_get(op, interns, "Provider") {
        if let OpKind::Call { args, .. } = &op.kind {
            if let Some(&base) = args.first() {
                return Some(peel_value(func, interns, defs, base));
            }
        }
    }
    None
}

// =================================================================================================
// Foreign Element Portal-Safety Audit
// =================================================================================================

#[derive(Clone, Copy, Default)]
struct ForeignAuditResult(u8);

impl ForeignAuditResult {
    const SAW_FOREIGN: u8 = 1 << 0;
    const HAS_UNSAFE_FOREIGN: u8 = 1 << 1;
    const RETURNS_FOREIGN: u8 = 1 << 2;
    const WRITES_FOREIGN_TO_ARG0: u8 = 1 << 3;

    #[inline]
    const fn has(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    fn set(&mut self, flag: u8) {
        self.0 |= flag;
    }
}

fn audit_foreign_uses_in_func(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    scan: &LocalFuncScan,
    reg_sites: &[RegisteredComponentSite],
    island_facts: &BTreeMap<JsName, IslandFacts>,
) -> ForeignAuditResult {
    let du = build_defs_and_uses(func);
    let doms = Dominators::of(func);
    let mut auditor = ForeignUseAuditor::new(func, interns, &du, &doms, scan);
    auditor.seed_sources(items, reg_sites, island_facts);
    auditor.run()
}

struct ForeignUseAuditor<'a> {
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    doms: &'a Dominators,
    scan: &'a LocalFuncScan,
    host_tag_by_loc: BTreeMap<(RBlockId, usize), &'a ElementSite>,
    entry_p0: Option<ValueId>,
    foreign_vals: BTreeSet<ValueId>,
    foreign_cells: BTreeSet<CellId>,
    work_vals: Vec<ValueId>,
    work_cells: Vec<CellId>,
    result: ForeignAuditResult,
}

impl<'a> ForeignUseAuditor<'a> {
    fn new(
        func: &'a Func,
        interns: &'a Interns,
        du: &'a DefsAndUses,
        doms: &'a Dominators,
        scan: &'a LocalFuncScan,
    ) -> Self {
        let mut host_tag_by_loc = BTreeMap::new();
        for el in &scan.elements {
            if el.kind == ElementTypeKind::HostTag {
                host_tag_by_loc.insert((el.block, el.op_idx), el);
            }
        }
        Self {
            func,
            interns,
            du,
            doms,
            scan,
            host_tag_by_loc,
            entry_p0: func.blocks[RBlockId(0)].params.first().copied(),
            foreign_vals: BTreeSet::new(),
            foreign_cells: BTreeSet::new(),
            work_vals: Vec::new(),
            work_cells: Vec::new(),
            result: ForeignAuditResult::default(),
        }
    }

    fn enqueue_val(&mut self, v: ValueId) {
        if self.foreign_vals.insert(v) {
            self.work_vals.push(v);
        }
    }

    fn enqueue_cell(&mut self, c: CellId) {
        if self.foreign_cells.insert(c) {
            self.work_cells.push(c);
        }
    }

    fn seed_sources(
        &mut self,
        items: &ItemIndex,
        reg_sites: &[RegisteredComponentSite],
        island_facts: &BTreeMap<JsName, IslandFacts>,
    ) {
        for el in &self.scan.elements {
            let treat_as_foreign = match el.kind {
                ElementTypeKind::ForeignComp => true,
                ElementTypeKind::InternalComp(site_idx) => {
                    let comp_body = &reg_sites[site_idx].comp_body;
                    island_facts
                        .get(comp_body)
                        .is_some_and(|cf| cf.has(IslandFactFlags::HAS_FOREIGN_COMP))
                }
                _ => false,
            };
            if treat_as_foreign {
                self.result.set(ForeignAuditResult::SAW_FOREIGN);
                if let Some(res) = el.result {
                    self.enqueue_val(res);
                }
            }
        }

        for (bi, blk) in self.func.blocks.iter_enumerated() {
            if !self.doms.is_reachable(bi) {
                continue;
            }
            for op in blk.all_ops() {
                if let Some(ret_clos_idx) = match call_host_intrinsic(op, self.interns) {
                    Some(
                        HostIntrinsic::BoxRef
                        | HostIntrinsic::CallbackScoped
                        | HostIntrinsic::CallbackScopedMut
                        | HostIntrinsic::CallbackScopedOnce,
                    ) => Some(1),
                    Some(HostIntrinsic::Try) => Some(0),
                    _ => None,
                } {
                    if let OpKind::Call { args, .. } = &op.kind {
                        if let Some(&clos) = args.get(ret_clos_idx) {
                            if let Some(cfn) = resolve_closure_fn_name(
                                self.func.values[clos].ty,
                                self.interns,
                                items,
                            ) {
                                if island_facts
                                    .get(&cfn)
                                    .is_some_and(|cf| cf.has(IslandFactFlags::RETURNS_FOREIGN))
                                {
                                    self.result.set(ForeignAuditResult::SAW_FOREIGN);
                                    if let Some(res) = op.result {
                                        self.enqueue_val(res);
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    semantic: CallSemantic::Ordinary,
                    ..
                } = &op.kind
                {
                    if let Some(cf) = self
                        .interns
                        .str(*link_name)
                        .and_then(|c| island_facts.get(c))
                    {
                        if cf.has(IslandFactFlags::RETURNS_FOREIGN) {
                            self.result.set(ForeignAuditResult::SAW_FOREIGN);
                            if let Some(res) = op.result {
                                self.enqueue_val(res);
                            }
                        }
                        if cf.has(IslandFactFlags::WRITES_FOREIGN_TO_ARG0) {
                            if let Some(&a0) = args.first() {
                                self.result.set(ForeignAuditResult::SAW_FOREIGN);
                                if let Some(cell) =
                                    trace_mut_vec_cell(self.func, self.interns, &self.du.defs, a0)
                                {
                                    self.enqueue_cell(cell);
                                } else if self.entry_p0
                                    == Some(peel_value(self.func, self.interns, &self.du.defs, a0))
                                {
                                    self.enqueue_val(a0);
                                } else {
                                    self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn build_cell_readers(&self) -> BTreeMap<CellId, Vec<ValueId>> {
        let mut cell_readers: BTreeMap<CellId, Vec<ValueId>> = BTreeMap::new();
        for (bi, blk) in self.func.blocks.iter_enumerated() {
            if !self.doms.is_reachable(bi) {
                continue;
            }
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::CellLoad(cell)
                    | OpKind::BorrowView {
                        root: Root::Cell(cell),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        ..
                    } => {
                        if let Some(res) = op.result {
                            cell_readers.entry(*cell).or_default().push(res);
                        }
                    }
                    _ => {}
                }
            }
        }
        cell_readers
    }

    fn run(mut self) -> ForeignAuditResult {
        if !self.result.has(ForeignAuditResult::SAW_FOREIGN) {
            return ForeignAuditResult::default();
        }

        let cell_readers = self.build_cell_readers();
        while !self.work_vals.is_empty() || !self.work_cells.is_empty() {
            while let Some(cell) = self.work_cells.pop() {
                if let Some(readers) = cell_readers.get(&cell) {
                    for &rv in readers {
                        self.enqueue_val(rv);
                    }
                }
            }
            let Some(v) = self.work_vals.pop() else {
                continue;
            };
            if self.du.term_uses[v] {
                self.step_term_uses(v);
            }
            for &(ubi, uoi) in &self.du.uses[v] {
                if !self.doms.is_reachable(ubi) {
                    continue;
                }
                let Some(op) = self.func.blocks[ubi].op(uoi) else {
                    self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                    continue;
                };
                self.step_op_use(v, ubi, uoi, op);
            }
        }

        self.result
    }

    fn step_term_uses(&mut self, v: ValueId) {
        for (bi, blk) in self.func.blocks.iter_enumerated() {
            if !self.doms.is_reachable(bi) {
                continue;
            }
            match &blk.term {
                RTerm::Return(Some(rv)) if *rv == v => {
                    self.result.set(ForeignAuditResult::RETURNS_FOREIGN);
                }
                RTerm::Switch { scrut, .. } if *scrut == v => {
                    self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                }
                RTerm::Throw(Some(tv)) if *tv == v => {
                    self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                }
                _ => {}
            }
            let mut next_params = Vec::new();
            blk.term.for_each_target(|t| {
                for (pos, &arg) in t.args.iter().enumerate() {
                    if arg == v {
                        if let Some(&p) = self.func.blocks[t.block].params.get(pos) {
                            next_params.push(p);
                        }
                    }
                }
            });
            for p in next_params {
                self.enqueue_val(p);
            }
        }
    }

    fn step_op_use(&mut self, v: ValueId, ubi: RBlockId, uoi: usize, op: &Op) {
        match &op.kind {
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Cast { .. }
            | OpKind::Deref(_)
            | OpKind::Field { .. }
            | OpKind::Aggregate { .. } => {
                if let Some(res) = op.result {
                    self.enqueue_val(res);
                }
            }
            OpKind::Drop { .. } => {}
            OpKind::CellStore { cell, v: stored } if *stored == v => {
                self.enqueue_cell(*cell);
            }
            OpKind::Call { args, semantic, .. } => {
                self.step_call_use(v, ubi, uoi, op, args, semantic);
            }
            OpKind::NativeVec(nv) => {
                use mires_jir_ssa::repr::NativeVecAction as A;
                match nv.action {
                    A::Push { vec, elem } | A::PushMut { vec, elem } => {
                        if elem == v {
                            if let Some(cell) =
                                trace_mut_vec_cell(self.func, self.interns, &self.du.defs, vec)
                            {
                                self.enqueue_cell(cell);
                                return;
                            }
                            if self.entry_p0
                                == Some(peel_value(self.func, self.interns, &self.du.defs, vec))
                            {
                                self.result.set(ForeignAuditResult::WRITES_FOREIGN_TO_ARG0);
                                return;
                            }
                        } else if vec == v {
                            return;
                        }
                        self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                    }
                    A::Reserve { vec, .. }
                    | A::ReserveExact { vec, .. }
                    | A::ShrinkTo { vec, .. }
                    | A::GrowOne { vec }
                    | A::Capacity { vec }
                        if vec == v => {}
                    _ => {
                        self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                    }
                }
            }
            OpKind::SoaVec(soa) => {
                use mires_jir_ssa::repr::SoaVecAction as A;
                match soa.action {
                    A::Push { vec, elem } | A::PushMut { vec, elem } => {
                        if elem == v {
                            if let Some(cell) =
                                trace_mut_vec_cell(self.func, self.interns, &self.du.defs, vec)
                            {
                                self.enqueue_cell(cell);
                                return;
                            }
                            if self.entry_p0
                                == Some(peel_value(self.func, self.interns, &self.du.defs, vec))
                            {
                                self.result.set(ForeignAuditResult::WRITES_FOREIGN_TO_ARG0);
                                return;
                            }
                        } else if vec == v {
                            return;
                        }
                        self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                    }
                    A::Reserve { vec, .. }
                    | A::ReserveExact { vec, .. }
                    | A::ShrinkTo { vec, .. }
                    | A::GrowOne { vec }
                    | A::Capacity { vec }
                        if vec == v => {}
                    _ => {
                        self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                    }
                }
            }
            _ => {
                self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
            }
        }
    }

    fn step_call_use(
        &mut self,
        v: ValueId,
        ubi: RBlockId,
        uoi: usize,
        op: &Op,
        args: &[ValueId],
        semantic: &CallSemantic,
    ) {
        if let Some(intr) = call_host_intrinsic(op, self.interns) {
            self.step_intrinsic_use(v, op, intr, args);
            return;
        }

        // `createElement(host_tag, props, v)` with sole child `v`.
        if let Some(el) = self.host_tag_by_loc.get(&(ubi, uoi)) {
            if el.is_create_element
                && el.inline_child_count == 1
                && args.get(2) == Some(&v)
                && args[0] != v
                && args.get(1) != Some(&v)
            {
                return;
            }
        }

        // `JsArray::push(arr, elem)`
        if js_arg_method_name(op, self.interns).as_deref() == Some("push") && args.len() == 2 {
            if args[1] == v {
                let arr_root = peel_value(self.func, self.interns, &self.du.defs, args[0]);
                if self.entry_p0 == Some(arr_root) {
                    self.result.set(ForeignAuditResult::WRITES_FOREIGN_TO_ARG0);
                } else {
                    self.enqueue_val(args[0]);
                }
                return;
            }
            if args[0] == v {
                return;
            }
        }

        // `Vec::push(&mut vec, elem)` (standard op or ordinary Vec push call).
        if is_vec_push_call(self.func, &self.interns.types, semantic, args) {
            if args[1] == v {
                if let Some(cell) =
                    trace_mut_vec_cell(self.func, self.interns, &self.du.defs, args[0])
                {
                    self.enqueue_cell(cell);
                    return;
                }
                if self.entry_p0
                    == Some(peel_value(self.func, self.interns, &self.du.defs, args[0]))
                {
                    self.result.set(ForeignAuditResult::WRITES_FOREIGN_TO_ARG0);
                    return;
                }
            } else if args[0] == v {
                return;
            }
        }

        // Non-escaping Vec capacity/reserve helpers on a tainted `&mut Vec` / `&Vec`.
        if matches!(
            semantic,
            CallSemantic::Standard(
                StandardOperation::NativeVecReserve
                    | StandardOperation::NativeVecReserveExact
                    | StandardOperation::NativeVecShrinkTo
                    | StandardOperation::NativeVecGrowOne
                    | StandardOperation::NativeVecCapacity
            )
        ) && args.first() == Some(&v)
        {
            return;
        }

        // `Object.is` comparison from memo cache checks is benign.
        if is_object_is_call(op, self.interns) {
            return;
        }

        self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
    }

    fn step_intrinsic_use(&mut self, v: ValueId, op: &Op, intr: HostIntrinsic, args: &[ValueId]) {
        match intr {
            HostIntrinsic::Erase | HostIntrinsic::Read | HostIntrinsic::VecArr => {
                if let Some(res) = op.result {
                    self.enqueue_val(res);
                }
            }
            HostIntrinsic::StrictEq | HostIntrinsic::IsUndefined | HostIntrinsic::IsNull => {}
            HostIntrinsic::RawToJs | HostIntrinsic::OpaqueToJs => {
                if let Some(res) = op.result {
                    if !is_used_only_in_memo_cache_stores(self.func, self.interns, self.du, res) {
                        self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                    }
                }
            }
            HostIntrinsic::SlotSet => {
                // Storing into a `c(N)` cache slot or a `keyed.rs` `Map.get` entry array is benign.
                if args.len() != 3
                    || args[2] != v
                    || (!is_memo_cache_arr_val(self.func, self.interns, &self.du.defs, args[0])
                        && !is_map_get_entry_val(self.func, self.interns, &self.du.defs, args[0]))
                {
                    self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                }
            }
            HostIntrinsic::PropSet => {
                // `set_fresh_element_key`: setting `"key"` on the foreign element.
                if args.len() == 3
                    && args[0] == v
                    && args[2] != v
                    && static_str_peeled(self.func, self.interns, &self.du.defs, args[1]).as_deref()
                        == Some("key")
                {
                    return;
                }
                // `props.children = v`: safe iff `props` flows solely to HostTag.
                if args.len() == 3
                    && args[2] == v
                    && args[0] != v
                    && static_str_peeled(self.func, self.interns, &self.du.defs, args[1]).as_deref()
                        == Some("children")
                    && is_props_used_only_by_host_tag(
                        self.func,
                        self.interns,
                        self.du,
                        &self.host_tag_by_loc,
                        args[0],
                    )
                {
                    return;
                }
                self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
            }
            HostIntrinsic::ArrLit => {
                if args.len() == 1 {
                    if let Some(res) = op.result {
                        self.enqueue_val(res);
                    }
                } else if !op.result.is_some_and(|res| {
                    is_used_only_in_map_set_value(self.func, self.interns, self.du, res)
                }) {
                    self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                }
            }
            HostIntrinsic::ObjLit => {
                // Must be a `props` literal where `v` is ONLY the `"children"` value
                // and `props` flows solely into a `HostTag` element.
                let sole_children =
                    is_objlit_sole_children_val(self.func, self.interns, &self.du.defs, args, v);
                if !(sole_children
                    && op.result.is_some_and(|props_res| {
                        is_props_used_only_by_host_tag(
                            self.func,
                            self.interns,
                            self.du,
                            &self.host_tag_by_loc,
                            props_res,
                        )
                    }))
                {
                    self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
                }
            }
            _ => {
                self.result.set(ForeignAuditResult::HAS_UNSAFE_FOREIGN);
            }
        }
    }
}

fn trace_mut_vec_cell(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> Option<CellId> {
    let mut cur = val;
    for _ in 0..MAX_PEEL_DEPTH {
        let Some((bi, oi)) = defs[cur] else {
            cur = unique_block_param_arg(func, cur)?;
            continue;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::BorrowView {
                root: Root::Cell(cell),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(cell),
                ..
            } => return Some(*cell),
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => cur = *s,
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(&interns.types, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                cur = *base;
            }
            _ => return None,
        }
    }
    None
}

fn is_props_used_only_by_host_tag(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    host_tag_by_loc: &BTreeMap<(RBlockId, usize), &ElementSite>,
    props_val: ValueId,
) -> bool {
    struct Policy<'a> {
        func: &'a Func,
        interns: &'a Interns,
        du: &'a DefsAndUses,
        host_tag_by_loc: &'a BTreeMap<(RBlockId, usize), &'a ElementSite>,
        saw_host_consumer: bool,
    }
    impl UseAuditPolicy for Policy<'_> {
        fn term_mode(&self) -> TermUseMode {
            TermUseMode::ForwardBlockParams
        }
        fn forward_flags(&self) -> UseForwardFlags {
            UseForwardFlags::STANDARD_JS_WRAPPER
        }
        fn on_op(&mut self, v: ValueId, bi: RBlockId, oi: usize, op: &Op) -> UseStep {
            if let Some(el) = self.host_tag_by_loc.get(&(bi, oi)) {
                return if el.props == Some(v)
                    && (!el.is_create_element || el.inline_child_count == 0)
                {
                    self.saw_host_consumer = true;
                    UseStep::Accept
                } else {
                    UseStep::Reject
                };
            }
            if let OpKind::Call { args, .. } = &op.kind {
                return match call_host_intrinsic(op, self.interns) {
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                        UseStep::Follow(op.result)
                    }
                    Some(HostIntrinsic::PropSet) if args.len() == 3 && args[0] == v => {
                        if args[2] == v {
                            UseStep::Reject
                        } else {
                            UseStep::Accept
                        }
                    }
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3
                            && args[2] == v
                            && is_memo_cache_arr_val(
                                self.func,
                                self.interns,
                                &self.du.defs,
                                args[0],
                            ) =>
                    {
                        UseStep::Accept
                    }
                    Some(
                        HostIntrinsic::StrictEq
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull,
                    ) => UseStep::Accept,
                    _ => UseStep::Reject,
                };
            }
            UseStep::TryForward
        }
    }
    let mut audit = UseAudit::new(
        func,
        interns,
        du,
        Policy {
            func,
            interns,
            du,
            host_tag_by_loc,
            saw_host_consumer: false,
        },
    );
    audit.run(props_val) && audit.policy.saw_host_consumer
}
