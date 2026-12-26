//! Callgraph reachability, keyed wrapper & site discovery, nested list component detection,
//! shared mutation/post-dominator analysis, and `c(N)` list owner discovery.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, JsOp};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{CallSemantic, TypeId};
use mires_object::jir::types::TypeKind;

use crate::analysis::heap::HeapPlan;
use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Dominators, Func, Op, OpKind, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::cfg::Cfg;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};

use super::super::analysis::{
    eq_class_of_with_rcfree, match_react_element_objlit, EqClass, ProgramReactFacts,
};
use super::super::callbacks::static_str_of;
use super::super::common::{
    blocks_in_loops, build_defs_and_uses, collect_host_mutations, const_u32_val,
    is_direct_react_hook_call, is_host_handle_like, is_jsx_element_creation_call,
    resolve_closure_fn_name, single_non_zst_field, DefsAndUses,
};
use super::super::mutable_box::MutableBoxAnalysis;
use super::super::read_only::is_effectively_noop_drop_with_rcfree;
use super::slice::{find_innermost_loop_containing, is_valid_map_key_ty};
use super::{
    AccumKind, CacheAllocLoc, FuncMutInfo, KeyedProgramEnv, KeyedSiteKind, KeyedWrapperInfo,
    ListOwnerSite, NestedListPlan, NestedVecSrc, RawKeyedSite,
};

pub(super) struct PeerSiteCalleeCtx<'a> {
    pub(super) keyed_wrappers: &'a BTreeMap<JsName, KeyedWrapperInfo>,
    pub(super) nested_plans: &'a BTreeMap<JsName, NestedListPlan>,
    pub(super) calls_nested: &'a BTreeSet<JsName>,
    pub(super) reaches_keyed_site: &'a BTreeSet<JsName>,
}

pub(super) fn op_direct_or_boxref_callee(
    op: &Op,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
) -> Option<JsName> {
    if let Some(HostIntrinsic::BoxRef) = call_host_intrinsic(op, interns) {
        if let OpKind::Call { args, .. } = &op.kind {
            if let Some(&clos) = args.get(1) {
                return resolve_closure_fn_name(func.values[clos].ty, interns, items);
            }
        }
        return None;
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    {
        return interns.str(*link_name).map(|s| JsName::new(s.to_owned()));
    }
    None
}

pub(super) fn propagate_callers_of(env: &KeyedProgramEnv<'_>, set: &mut BTreeSet<JsName>) {
    if set.is_empty() {
        return;
    }
    let rev = build_reverse_non_c0_callers(env, false);
    let mut queue: Vec<JsName> = set.iter().cloned().collect();
    while let Some(callee) = queue.pop() {
        if let Some(callers) = rev.get(&callee) {
            for caller in callers {
                if set.insert(caller.clone()) {
                    queue.push(caller.clone());
                }
            }
        }
    }
}

pub(super) fn propagate_slot_box_lens(
    env: &KeyedProgramEnv<'_>,
    mut lens: BTreeMap<JsName, u32>,
) -> BTreeMap<JsName, u32> {
    if lens.is_empty() {
        return lens;
    }
    let rev = build_reverse_non_c0_callers(env, false);
    let mut queue: Vec<JsName> = lens.keys().cloned().collect();
    while let Some(callee) = queue.pop() {
        let Some(&clen) = lens.get(&callee) else {
            continue;
        };
        if let Some(callers) = rev.get(&callee) {
            for caller in callers {
                let prev = lens.get(caller).copied().unwrap_or(0);
                if clen > prev {
                    lens.insert(caller.clone(), clen);
                    queue.push(caller.clone());
                }
            }
        }
    }
    lens
}

fn build_reverse_non_c0_callers<'a>(
    env: &KeyedProgramEnv<'a>,
    exclude_hooks: bool,
) -> BTreeMap<JsName, Vec<JsName>> {
    let work: Vec<(&'a JsName, &'a Func, &'a Interns)> = env
        .live
        .iter()
        .filter_map(|fn_name| {
            if env.facts.c0_anchors.contains_key(fn_name)
                || (exclude_hooks && env.facts.calls_react_hook.contains(fn_name))
            {
                return None;
            }
            let (Some(Ok(func)), Some(interns)) = (
                env.funcs.get(fn_name),
                env.table.get(fn_name).and_then(|it| it.jir.interns()),
            ) else {
                return None;
            };
            Some((fn_name, func.as_func(), interns))
        })
        .collect();
    let scan_one = |&(fn_name, func, interns): &(&'a JsName, &'a Func, &'a Interns)| {
        let callees = direct_and_boxref_callees(func, interns, env.items);
        (!callees.is_empty()).then_some((fn_name, callees))
    };
    let rows: Vec<(&JsName, Vec<JsName>)> = if work.len() >= 16 && crate::par::num_threads() > 1 {
        crate::par::map(&work, scan_one)
            .into_iter()
            .flatten()
            .collect()
    } else {
        work.iter().filter_map(scan_one).collect()
    };
    let mut rev: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    for (caller, callees) in rows {
        for callee in callees {
            rev.entry(callee).or_default().push(caller.clone());
        }
    }
    rev
}

pub(super) fn collect_reachable_from_set(
    env: &KeyedProgramEnv<'_>,
    seeds: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut seen: BTreeSet<JsName> = BTreeSet::new();
    let mut work: Vec<JsName> = seeds.iter().cloned().collect();
    while let Some(cur) = work.pop() {
        let (Some(Ok(func)), Some(interns)) = (
            env.funcs.get(&cur),
            env.table.get(&cur).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        for callee in direct_and_boxref_callees(func, interns, env.items) {
            if !env.facts.c0_anchors.contains_key(&callee) && seen.insert(callee.clone()) {
                work.push(callee);
            }
        }
    }
    seen
}

/// Collects eligible non-c0, non-wrapper, `facts.render_pure` `Element`-returning callees
/// reachable from outer keyed site functions (e.g. `SheetRow`, `Group`, `Line`).
pub(super) fn collect_keyed_site_callees(
    env: &KeyedProgramEnv<'_>,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    site_fns: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut out = BTreeSet::new();
    let mut seen: BTreeSet<JsName> = BTreeSet::new();
    let mut work: Vec<JsName> = site_fns.iter().cloned().collect();
    while let Some(cur) = work.pop() {
        let (Some(Ok(func)), Some(interns)) = (
            env.funcs.get(&cur),
            env.table.get(&cur).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        for callee in direct_and_boxref_callees(func, interns, env.items) {
            if env.facts.c0_anchors.contains_key(&callee) || !seen.insert(callee.clone()) {
                continue;
            }
            if keyed_wrappers.contains_key(&callee) {
                work.push(callee);
                continue;
            }
            if !env.facts.render_pure.contains(&callee) {
                continue;
            }
            let (Some(Ok(cfunc)), Some(cinterns)) = (
                env.funcs.get(&callee),
                env.table.get(&callee).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if is_host_handle_like(&cinterns.types, cfunc.sig.result) {
                out.insert(callee.clone());
            }
        }
    }
    out
}

/// Inspects a keyed-site function (`raw_site_fns`) and returns peer element-producer callees
/// (such as `SpecFromIterNested`'s peeled 0th `Iterator::next`) outside element-building sites
/// and strictly nested inner loops.
pub(super) fn peer_keyed_site_callees(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    ctx: &PeerSiteCalleeCtx<'_>,
) -> Vec<JsName> {
    let raw_sites = discover_raw_keyed_sites(func, interns, ctx.keyed_wrappers, false);
    let du = build_defs_and_uses(func);
    let cfg = Cfg::of(func);
    let doms = &cfg.doms;
    let site_loops: Vec<Option<BTreeSet<RBlockId>>> = raw_sites
        .iter()
        .map(|s| find_innermost_loop_containing(&cfg, s.block).map(|(_, lset)| lset))
        .collect();

    let mut skip_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    for s in &raw_sites {
        match s.kind {
            KeyedSiteKind::WrapperCall(_) => {
                skip_ops.insert((s.block, s.op_idx));
            }
            KeyedSiteKind::InlinePropSet { el_val } => {
                if let Some(el_loc) = du.defs[el_val] {
                    skip_ops.insert(el_loc);
                }
            }
            KeyedSiteKind::DirectObjLit | KeyedSiteKind::JsxRuntime => {}
        }
    }

    let mut out = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if let Some((_, my_loop)) = find_innermost_loop_containing(&cfg, bi) {
            let strictly_inside_site_loop = site_loops.iter().any(|other_loop| {
                other_loop
                    .as_ref()
                    .is_some_and(|ol| my_loop.len() < ol.len() && my_loop.is_subset(ol))
            });
            if strictly_inside_site_loop {
                continue;
            }
        }
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            if skip_ops.contains(&(bi, oi)) {
                continue;
            }
            let Some(op) = blk.op(oi) else {
                continue;
            };
            let Some(callee) = op_direct_or_boxref_callee(op, func, interns, items) else {
                continue;
            };
            if !ctx.reaches_keyed_site.contains(&callee)
                || ctx.keyed_wrappers.contains_key(&callee)
                || ctx.nested_plans.contains_key(&callee)
                || ctx.calls_nested.contains(&callee)
            {
                continue;
            }
            out.push(callee);
        }
    }
    out
}

// =================================================================================================
// Phase 1: Keyed Wrapper & Site Discovery
// =================================================================================================

pub(super) fn discover_keyed_wrappers<'a>(
    env: &KeyedProgramEnv<'a>,
) -> BTreeMap<JsName, KeyedWrapperInfo> {
    struct WrapperCandidate<'a> {
        name: &'a JsName,
        func: &'a Func,
        interns: &'a Interns,
        has_direct_elem_op: bool,
        direct_callees: Vec<&'a str>,
    }

    let live_items: Vec<(&'a JsName, &'a Func, &'a Interns)> = env
        .live
        .iter()
        .filter_map(|fn_name| {
            if env.facts.c0_anchors.contains_key(fn_name) {
                return None;
            }
            let (Some(Ok(func)), Some(interns)) = (
                env.funcs.get(fn_name),
                env.table.get(fn_name).and_then(|it| it.jir.interns()),
            ) else {
                return None;
            };
            is_host_handle_like(&interns.types, func.sig.result).then_some((
                fn_name,
                func.as_func(),
                interns,
            ))
        })
        .collect();
    let filter_one = |&(fn_name, func, interns): &(&'a JsName, &'a Func, &'a Interns)| {
        if blocks_in_loops(func).iter().any(|&b| b) {
            return None;
        }
        let is_pure_wrapper_candidate = env.facts.render_pure.contains(fn_name)
            || env.facts.arg_mut_pure.contains(fn_name)
            || is_pure_once_element_wrapper(func, interns, env.facts);
        if !is_pure_wrapper_candidate {
            return None;
        }
        let mut has_direct_elem_op = false;
        let mut direct_callees: Vec<&str> = Vec::new();
        for blk in &func.blocks {
            for op in blk.all_ops() {
                if let Some(intr) = call_host_intrinsic(op, interns) {
                    if matches!(intr, HostIntrinsic::ObjLit | HostIntrinsic::PropSet) {
                        has_direct_elem_op = true;
                    }
                } else if let OpKind::Call {
                    callee, semantic, ..
                } = &op.kind
                {
                    if matches!(
                        semantic.host_payload(),
                        Some(mires_object::jir::semantic::HostPayload::Extern(_))
                    ) {
                        has_direct_elem_op = true;
                    } else if let (RCallee::Direct { link_name, .. }, CallSemantic::Ordinary) =
                        (callee, semantic)
                    {
                        if let Some(s) = interns.str(*link_name) {
                            direct_callees.push(s);
                        }
                    }
                }
            }
        }
        if !has_direct_elem_op && direct_callees.is_empty() {
            return None;
        }
        Some(WrapperCandidate {
            name: fn_name,
            func,
            interns,
            has_direct_elem_op,
            direct_callees,
        })
    };
    let candidates: Vec<WrapperCandidate<'_>> =
        if live_items.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&live_items, filter_one)
                .into_iter()
                .flatten()
                .collect()
        } else {
            live_items.iter().filter_map(filter_one).collect()
        };

    let mut wrappers: BTreeMap<JsName, KeyedWrapperInfo> = BTreeMap::new();
    let mut prev_added: BTreeSet<JsName> = BTreeSet::new();

    for round in 0..6 {
        let mut newly_added: BTreeSet<JsName> = BTreeSet::new();
        for cand in &candidates {
            if wrappers.contains_key(cand.name) {
                continue;
            }
            let should_check = if round == 0 {
                cand.has_direct_elem_op
            } else {
                cand.direct_callees
                    .iter()
                    .any(|&c| prev_added.contains(c) || newly_added.contains(c))
            };
            if !should_check {
                continue;
            }
            let du = build_defs_and_uses(cand.func);
            if let Some(key_param_idx) =
                detect_wrapper_key_param(cand.func, cand.interns, env.heap, &du, &wrappers)
            {
                let entry_params = &cand.func.blocks[RBlockId(0)].params;
                let kp_ty = cand.func.values[entry_params[key_param_idx]].ty;
                if !is_valid_wrapper_key_param_ty(cand.interns, env.heap, kp_ty) {
                    continue;
                }
                wrappers.insert(
                    cand.name.clone(),
                    KeyedWrapperInfo {
                        key_param_idx,
                        slot_box_len: 0,
                    },
                );
                newly_added.insert(cand.name.clone());
            }
        }
        if newly_added.is_empty() {
            break;
        }
        prev_added = newly_added;
    }

    wrappers
}

/// Recognizes pure React element wrapper functions for non-flattened stateful/context components
/// (e.g. `ToggleRow::__mires_render_keyed`, `ThemedRow::__mires_render_keyed`) that lazily
/// materialize the component JS function via `HostIntrinsic::Once` / `Init` and never directly
/// invoke any React hook or mutating operation.
fn is_pure_once_element_wrapper(func: &Func, interns: &Interns, facts: &ProgramReactFacts) -> bool {
    let has_once_or_init = func.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| {
            matches!(
                call_host_intrinsic(op, interns),
                Some(HostIntrinsic::Once | HostIntrinsic::Init)
            )
        })
    });
    if !has_once_or_init {
        return false;
    }
    let doms = Dominators::of(func);
    let mut saw_once_or_init = false;
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Unary { .. }
                | OpKind::Binary { .. }
                | OpKind::Cast { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::Deref(_)
                | OpKind::SliceView { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::Drop { .. } => {}
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    if is_memo_cache_alloc(op, interns).is_some()
                        || is_direct_react_hook_call(op, interns)
                    {
                        return false;
                    }
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        if matches!(intr, HostIntrinsic::Once | HostIntrinsic::Init) {
                            saw_once_or_init = true;
                        }
                        if matches!(
                            intr,
                            HostIntrinsic::Undefined
                                | HostIntrinsic::Null
                                | HostIntrinsic::IsUndefined
                                | HostIntrinsic::IsNull
                                | HostIntrinsic::Truthy
                                | HostIntrinsic::StrictEq
                                | HostIntrinsic::Add
                                | HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::ObjLit
                                | HostIntrinsic::ArrLit
                                | HostIntrinsic::PropGet
                                | HostIntrinsic::SlotGet
                                | HostIntrinsic::RawToJs
                                | HostIntrinsic::RawFromJs
                                | HostIntrinsic::OpaqueToJs
                                | HostIntrinsic::OpaqueFromJs
                                | HostIntrinsic::Init
                                | HostIntrinsic::Once
                                | HostIntrinsic::BoxNew
                        ) {
                            continue;
                        }
                        return false;
                    }
                    if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                        (semantic, callee)
                    {
                        if let Some(cname) = interns.str(*link_name) {
                            let jn = JsName::new(cname.to_owned());
                            if !facts.calls_react_hook.contains(&jn)
                                && (facts.render_pure.contains(&jn)
                                    || facts.arg_mut_pure.contains(&jn))
                            {
                                continue;
                            }
                        }
                    }
                    return false;
                }
                _ => return false,
            }
        }
    }
    saw_once_or_init
}

fn key_param_is_exclusive_to_key(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    doms: &Dominators,
    key_param: ValueId,
    key_vals: &BTreeSet<ValueId>,
    key_sink_loc: (RBlockId, usize),
) -> bool {
    !du.uses[key_param].iter().any(|&(ub, uo)| {
        if !doms.is_reachable(ub) || (ub, uo) == key_sink_loc {
            return false;
        }
        let Some(uop) = func.blocks[ub].op(uo) else {
            return true;
        };
        if matches!(
            call_host_intrinsic(uop, interns),
            Some(HostIntrinsic::IsUndefined | HostIntrinsic::IsNull)
        ) {
            return false;
        }
        if uop.result.is_some_and(|r| key_vals.contains(&r)) {
            return false;
        }
        true
    })
}

fn is_valid_wrapper_key_param_ty(interns: &Interns, heap: &HeapPlan, ty: TypeId) -> bool {
    if is_valid_map_key_ty(interns, heap, ty) {
        return true;
    }
    let peeled = interns.types.peeled(ty);
    if let Some(TypeKind::Reference { pointee, .. }) = interns.types.get(peeled).map(|d| &d.kind) {
        if matches!(
            interns
                .types
                .get(interns.types.peeled(*pointee))
                .map(|d| &d.kind),
            Some(TypeKind::Str)
        ) {
            return true;
        }
        return is_valid_map_key_ty(interns, heap, *pointee);
    }
    false
}

fn detect_wrapper_key_param(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    du: &DefsAndUses,
    known_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
) -> Option<usize> {
    let entry_params = &func.blocks[RBlockId(0)].params;
    if entry_params.is_empty() {
        return None;
    }

    // Collect values returned by reachable `Return(Some(v))`.
    let doms = Dominators::of(func);
    let mut ret_vals: Vec<ValueId> = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if let RTerm::Return(Some(v)) = blk.term {
            ret_vals.push(v);
        }
    }
    if ret_vals.len() != 1 {
        return None;
    }
    let ret_root = peel_copy_move_wrappers(func, interns, &du.defs, ret_vals[0]);

    // Check 1: `HostIntrinsic::PropSet(el, "key", k)` where `el` == `ret_root`.
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            let Some(op) = blk.op(oi) else {
                continue;
            };
            if call_host_intrinsic(op, interns) == Some(HostIntrinsic::PropSet) {
                if let OpKind::Call { args, .. } = &op.kind {
                    if args.len() == 3
                        && static_str_of(func, interns, &du.defs, args[1]).as_deref() == Some("key")
                        && same_element_root(func, interns, &du.defs, args[0], ret_root)
                    {
                        if let Some((idx, key_vals)) =
                            trace_key_to_single_entry_param(func, interns, heap, du, args[2])
                        {
                            if key_param_is_exclusive_to_key(
                                func,
                                interns,
                                du,
                                &doms,
                                entry_params[idx],
                                &key_vals,
                                (bi, oi),
                            ) {
                                return Some(idx);
                            }
                        }
                    }
                }
            }
        }
    }

    // Check 2: `ret_root` is defined by a keyed `ObjLit` or a call to another known wrapper.
    let (def_bi, def_oi) = du.defs[ret_root]?;
    let def_op = func.blocks[def_bi].op(def_oi)?;
    if let Some(info) = match_react_element_objlit(def_op, func, interns, &du.defs) {
        if !is_definitely_null_or_undef(func, interns, &du.defs, info.key) {
            if let Some((idx, key_vals)) =
                trace_key_to_single_entry_param(func, interns, heap, du, info.key)
            {
                if key_param_is_exclusive_to_key(
                    func,
                    interns,
                    du,
                    &doms,
                    entry_params[idx],
                    &key_vals,
                    (def_bi, def_oi),
                ) {
                    return Some(idx);
                }
            }
            return None;
        }
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &def_op.kind
    {
        if let Some(cname) = interns.str(*link_name) {
            if let Some(winfo) = known_wrappers.get(cname) {
                if let Some(&karg) = args.get(winfo.key_param_idx) {
                    if !is_definitely_null_or_undef(func, interns, &du.defs, karg) {
                        if let Some((idx, key_vals)) =
                            trace_key_to_single_entry_param(func, interns, heap, du, karg)
                        {
                            if key_param_is_exclusive_to_key(
                                func,
                                interns,
                                du,
                                &doms,
                                entry_params[idx],
                                &key_vals,
                                (def_bi, def_oi),
                            ) {
                                return Some(idx);
                            }
                        }
                        return None;
                    }
                }
            }
        }
    }
    None
}

fn same_element_root(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    a: ValueId,
    b: ValueId,
) -> bool {
    let ra = peel_copy_move_wrappers(func, interns, defs, a);
    let rb = peel_copy_move_wrappers(func, interns, defs, b);
    if ra == rb {
        return true;
    }
    if let (Some((ba, oa)), Some((bb, ob))) = (defs[ra], defs[rb]) {
        if let (Some(opa), Some(opb)) = (func.blocks[ba].op(oa), func.blocks[bb].op(ob)) {
            if let (OpKind::CellLoad(ca), OpKind::CellLoad(cb)) = (&opa.kind, &opb.kind) {
                return ca == cb;
            }
        }
    }
    false
}

fn peel_one_copy_move_wrapper(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
) -> Option<ValueId> {
    let Some((bi, oi)) = defs[v] else {
        // Follow trivial single-incoming-arg non-entry block parameters (e.g. left by
        // `prune_invoke` before `cleanup_c0_cfg_and_params` runs).
        let mut single_in: Option<ValueId> = None;
        let mut ambiguous = false;
        'param_search: for (pbi, pblk) in func.blocks.iter_enumerated() {
            if pbi == RBlockId(0) {
                continue;
            }
            if let Some(pos) = pblk.params.iter().position(|&p| p == v) {
                for sblk in &func.blocks {
                    sblk.term.for_each_target(|t| {
                        if t.block == pbi {
                            if let Some(&arg) = t.args.get(pos) {
                                if arg != v {
                                    match single_in {
                                        None => single_in = Some(arg),
                                        Some(prev) if prev == arg => {}
                                        Some(_) => ambiguous = true,
                                    }
                                }
                            }
                        }
                    });
                }
                break 'param_search;
            }
        }
        return (!ambiguous).then_some(single_in).flatten();
    };
    let op = func.blocks[bi].op(oi)?;
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => Some(*s),
        OpKind::Aggregate { fields, .. } => {
            let mut non_zst = fields
                .iter()
                .copied()
                .filter(|&f| !interns.types.is_zst(func.values[f].ty));
            match (non_zst.next(), non_zst.next()) {
                (Some(only), None) => Some(only),
                _ => None,
            }
        }
        OpKind::Field {
            base,
            variant: None,
            field,
        } if single_non_zst_field(&interns.types, func.values[*base].ty).map(|(f, _)| f)
            == Some(*field) =>
        {
            Some(*base)
        }
        OpKind::Call { args, .. }
            if args.len() == 1
                && matches!(
                    call_host_intrinsic(op, interns),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) =>
        {
            Some(args[0])
        }
        _ => None,
    }
}

pub(super) fn peel_copy_move_wrappers(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..16 {
        let Some(next) = peel_one_copy_move_wrapper(func, interns, defs, v) else {
            break;
        };
        v = next;
    }
    v
}

/// Peels transparent wrappers off `args[0]` of an inline `HostIntrinsic::PropSet(recv, "key", k)`
/// site, stopping at the outermost defined host-handle-like wrapper value that itself has a
/// reachable post-anchor use (dominated by `(anchor_bi, anchor_oi)`).
///
/// When an inner component (e.g. `IndexedRow`/`StatusRow`/`Card`) is inlined into a list loop,
/// its returned `Element` wrapper (`Aggregate(Element, [Aggregate(JsValue, [ObjLit])])`) is
/// unwrapped via `Field` for `PropSet(..., "key", k)` and then pushed to `Vec<Element>`. Stopping
/// at that outer `Element` wrapper keeps it as `site.out_val` so `miss_bb` constructs and caches
/// the full `Element` while `apply_dominated_val_subst` rewrites post-anchor uses cleanly.
fn peel_inline_propset_el_val(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    doms: &Dominators,
    anchor_bi: RBlockId,
    anchor_oi: usize,
    mut v: ValueId,
) -> ValueId {
    let has_post_anchor_use = |cand: ValueId| -> bool {
        if du.uses[cand].iter().any(|&(ub, uo)| {
            doms.is_reachable(ub)
                && doms.dominates(anchor_bi, ub)
                && (ub != anchor_bi || uo > anchor_oi)
        }) {
            return true;
        }
        du.term_uses[cand]
            && func.blocks.iter_enumerated().any(|(tb, tblk)| {
                if !doms.is_reachable(tb) || !doms.dominates(anchor_bi, tb) {
                    return false;
                }
                let mut uses = false;
                tblk.term.for_each_use(|u| {
                    if u == cand {
                        uses = true;
                    }
                });
                uses
            })
    };
    for _ in 0..16 {
        if du.defs[v].is_some()
            && is_host_handle_like(&interns.types, func.values[v].ty)
            && has_post_anchor_use(v)
        {
            return v;
        }
        let Some(next) = peel_one_copy_move_wrapper(func, interns, &du.defs, v) else {
            break;
        };
        v = next;
    }
    v
}

/// Traces a key expression backward through pure conversions (`Copy`/`Move`/`Add("", k)`/
/// `coerce_element_key` diamonds/`Erase`/`Read`/1-arg key-coercion calls) to see if its sole
/// non-constant input is one of `func`'s entry block parameters.
fn trace_key_to_single_entry_param(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    du: &DefsAndUses,
    start: ValueId,
) -> Option<(usize, BTreeSet<ValueId>)> {
    let entry_params = &func.blocks[RBlockId(0)].params;
    let mut incoming: BTreeMap<(RBlockId, usize), Vec<ValueId>> = BTreeMap::new();
    for blk in &func.blocks {
        blk.term.for_each_target(|t| {
            for (pos, &a) in t.args.iter().enumerate() {
                incoming.entry((t.block, pos)).or_default().push(a);
            }
        });
    }
    let mut param_loc: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        for (pos, &p) in blk.params.iter().enumerate() {
            param_loc.insert(p, (bi, pos));
        }
    }

    let mut work = vec![start];
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut found_param: Option<usize> = None;

    while let Some(v) = work.pop() {
        if !seen.insert(v) || seen.len() > 64 {
            continue;
        }
        if let Some(pos) = entry_params.iter().position(|&p| p == v) {
            match found_param {
                None => found_param = Some(pos),
                Some(prev) if prev == pos => {}
                Some(_) => return None,
            }
            continue;
        }
        if let Some((bi, oi)) = du.defs[v] {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Const(_) => continue,
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast { v: s, .. }
                | OpKind::SliceView { ptr: s, .. }
                | OpKind::BorrowView {
                    root: Root::Value(s),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(s),
                    ..
                } => {
                    work.push(*s);
                }
                OpKind::Deref(s) => {
                    if !is_valid_wrapper_key_param_ty(interns, heap, func.values[v].ty) {
                        return None;
                    }
                    work.push(*s);
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    // Reject ANY multi-field struct projection (e.g. `item.id` off `&Item` in a
                    // per-item map closure or `render_row(item)`), while allowing transparent
                    // single-field newtype unwraps (`JsValue(HostHandle)`).
                    if single_non_zst_field(&interns.types, func.values[*base].ty).map(|(f, _)| f)
                        != Some(*field)
                    {
                        return None;
                    }
                    work.push(*base);
                }
                OpKind::Aggregate { fields, .. } => {
                    for &f in fields {
                        if !interns.types.is_zst(func.values[f].ty) {
                            work.push(f);
                        }
                    }
                }
                OpKind::Call { args, semantic, .. } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::Null | HostIntrinsic::Undefined => continue,
                            HostIntrinsic::Erase | HostIntrinsic::Read | HostIntrinsic::Add => {
                                for &a in args {
                                    work.push(a);
                                }
                            }
                            _ => return None,
                        }
                    } else if matches!(semantic, CallSemantic::Ordinary) && args.len() <= 2 {
                        for &a in args {
                            if !interns.types.is_zst(func.values[a].ty) {
                                work.push(a);
                            }
                        }
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        } else if let Some(&(bi, pos)) = param_loc.get(&v) {
            if bi == RBlockId(0) {
                return None;
            }
            let in_args = incoming.get(&(bi, pos))?;
            for &a in in_args {
                if a != v {
                    work.push(a);
                }
            }
        } else {
            return None;
        }
    }

    found_param.map(|idx| (idx, seen))
}

fn is_definitely_null_or_undef(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
) -> bool {
    let root = peel_copy_move_wrappers(func, interns, defs, v);
    let Some((bi, oi)) = defs[root] else {
        return false;
    };
    let Some(op) = func.blocks[bi].op(oi) else {
        return false;
    };
    matches!(
        call_host_intrinsic(op, interns),
        Some(HostIntrinsic::Null | HostIntrinsic::Undefined)
    )
}

pub(super) fn discover_raw_keyed_sites(
    func: &Func,
    interns: &Interns,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    in_loop_only: bool,
) -> Vec<RawKeyedSite> {
    let du = build_defs_and_uses(func);
    let doms = Dominators::of(func);
    let in_loop = blocks_in_loops(func);
    let mut sites = Vec::new();

    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if in_loop_only && !in_loop[bi.0 as usize] {
            continue;
        }
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            let is_invoke = oi == blk.plain_ops.len();
            let Some(op) = blk.op(oi) else {
                continue;
            };
            if is_invoke {
                if let RTerm::Invoke { normal, .. } = &blk.term {
                    if !normal.args.is_empty() {
                        continue;
                    }
                }
            }

            // Site A: Direct keyed React element `ObjLit`.
            if let Some(info) = match_react_element_objlit(op, func, interns, &du.defs) {
                if !is_definitely_null_or_undef(func, interns, &du.defs, info.key) {
                    if let Some(res) = op.result {
                        sites.push(RawKeyedSite {
                            block: bi,
                            op_idx: oi,
                            is_invoke,
                            kind: KeyedSiteKind::DirectObjLit,
                            out_val: res,
                            out_ty: func.values[res].ty,
                            key_val: info.key,
                        });
                        continue;
                    }
                }
            }

            // Site B: `react/jsx-runtime::{jsx,jsxs}` with non-null 3rd arg `key`.
            if is_jsx_element_creation_call(op, interns) {
                if let OpKind::Call { args, .. } = &op.kind {
                    if args.len() >= 3
                        && !is_definitely_null_or_undef(func, interns, &du.defs, args[2])
                    {
                        if let Some(res) = op.result {
                            sites.push(RawKeyedSite {
                                block: bi,
                                op_idx: oi,
                                is_invoke,
                                kind: KeyedSiteKind::JsxRuntime,
                                out_val: res,
                                out_ty: func.values[res].ty,
                                key_val: args[2],
                            });
                            continue;
                        }
                    }
                }
            }

            // Site C: Call to a keyed wrapper (`__mires_render_keyed`, `direct_element`, etc.).
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if let Some(cname) = interns.str(*link_name) {
                    if let Some(winfo) = keyed_wrappers.get(cname) {
                        if let Some(&karg) = args.get(winfo.key_param_idx) {
                            if !is_definitely_null_or_undef(func, interns, &du.defs, karg) {
                                if let Some(res) = op.result {
                                    sites.push(RawKeyedSite {
                                        block: bi,
                                        op_idx: oi,
                                        is_invoke,
                                        kind: KeyedSiteKind::WrapperCall(JsName::new(
                                            cname.to_owned(),
                                        )),
                                        out_val: res,
                                        out_ty: func.values[res].ty,
                                        key_val: karg,
                                    });
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // Site D: Inline `HostIntrinsic::PropSet(el, "key", k)` (e.g. inlined
            // `__mires_render_keyed` inside `ListFilterMap`, `DerivedChain`, `ListWideRow`,
            // `ListPropParent`). Peel transparent wrappers (`Field`/`Erase`/`Copy`) off `args[0]`
            // so `el_val` is the actual `Element` call result (`Row(...)` / `WideRow(...)`).
            if !is_invoke && call_host_intrinsic(op, interns) == Some(HostIntrinsic::PropSet) {
                if let OpKind::Call { args, .. } = &op.kind {
                    if args.len() == 3
                        && static_str_of(func, interns, &du.defs, args[1]).as_deref() == Some("key")
                        && !is_definitely_null_or_undef(func, interns, &du.defs, args[2])
                    {
                        let el_val =
                            peel_inline_propset_el_val(func, interns, &du, &doms, bi, oi, args[0]);
                        if du.defs[el_val].is_some()
                            && is_host_handle_like(&interns.types, func.values[el_val].ty)
                        {
                            sites.push(RawKeyedSite {
                                block: bi,
                                op_idx: oi,
                                is_invoke: false,
                                kind: KeyedSiteKind::InlinePropSet { el_val },
                                out_val: el_val,
                                out_ty: func.values[el_val].ty,
                                key_val: args[2],
                            });
                        }
                    }
                }
            }
        }
    }

    sites
}

pub(super) fn direct_and_boxref_callees(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
) -> Vec<JsName> {
    let mut out = Vec::new();
    let doms = Dominators::of(func);
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
            if let Some(HostIntrinsic::BoxRef) = call_host_intrinsic(op, interns) {
                if let OpKind::Call { args, .. } = &op.kind {
                    if let Some(&clos) = args.get(1) {
                        if let Some(cname) =
                            resolve_closure_fn_name(func.values[clos].ty, interns, items)
                        {
                            out.push(cname);
                        }
                    }
                }
                continue;
            }
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if let Some(cname) = interns.str(*link_name) {
                    out.push(JsName::new(cname.to_owned()));
                }
            }
        }
    }
    out
}

pub(super) fn propagate_reaches_keyed_site(
    env: &KeyedProgramEnv<'_>,
    raw_site_fns: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut reaches: BTreeSet<JsName> = raw_site_fns
        .iter()
        .filter(|n| !env.facts.c0_anchors.contains_key(*n))
        .cloned()
        .collect();
    if reaches.is_empty() {
        return reaches;
    }
    let rev = build_reverse_non_c0_callers(env, true);
    let mut queue: Vec<JsName> = reaches.iter().cloned().collect();
    while let Some(callee) = queue.pop() {
        if let Some(callers) = rev.get(&callee) {
            for caller in callers {
                if reaches.insert(caller.clone()) {
                    queue.push(caller.clone());
                }
            }
        }
    }

    reaches
}

// =================================================================================================
// Phase 1B: Nested List Component Discovery (`ListNested` -> `Group`)
// =================================================================================================

pub(super) fn discover_nested_list_components(
    env: &KeyedProgramEnv<'_>,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> BTreeMap<JsName, NestedListPlan> {
    let mut plans = BTreeMap::new();

    for fn_name in env.live {
        if env.facts.c0_anchors.contains_key(fn_name)
            || keyed_wrappers.contains_key(fn_name)
            || !reaches_keyed_site.contains(fn_name)
        {
            continue;
        }
        if !env.facts.render_pure.contains(fn_name) {
            continue;
        }
        let (Some(Ok(func)), Some(interns)) = (
            env.funcs.get(fn_name),
            env.table.get(fn_name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        if !is_host_handle_like(&interns.types, func.sig.result) {
            continue;
        }
        // Only match components that do NOT directly have a loop-body keyed site themselves,
        // instead delegating to exactly 1 inner list-producing callee (e.g. `Group` calling
        // `map::fold` into a local `Vec<Element>` and then wrapping it in `<tbody>`).
        if let Some(plan) = detect_nested_list_plan(
            func,
            interns,
            env.items,
            env.heap,
            &env.facts.committed_rcfree,
            keyed_wrappers,
            reaches_keyed_site,
        ) {
            plans.insert(fn_name.clone(), plan);
        }
    }

    plans
}

fn detect_nested_list_plan(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> Option<NestedListPlan> {
    let doms = Dominators::of(func);
    let in_loop = blocks_in_loops(func);
    let du = build_defs_and_uses(func);

    // Find non-loop calls to a callee in `reaches_keyed_site` (excluding keyed wrappers).
    let mut list_calls: Vec<(RBlockId, usize, bool)> = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) || in_loop[bi.0 as usize] {
            continue;
        }
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            let is_invoke = oi == blk.plain_ops.len();
            let Some(op) = blk.op(oi) else {
                continue;
            };
            if is_invoke {
                if let RTerm::Invoke { normal, .. } = &blk.term {
                    if !normal.args.is_empty() {
                        continue;
                    }
                }
            }
            if op_calls_reaches_keyed(op, func, interns, items, keyed_wrappers, reaches_keyed_site)
            {
                list_calls.push((bi, oi, is_invoke));
            }
        }
    }

    if list_calls.len() != 1 {
        return None;
    }
    let (lc_bi, lc_oi, lc_inv) = list_calls[0];
    let lc_op = func.blocks[lc_bi].op(lc_oi)?;

    // Require `lc_bi` to dominate every reachable `Return(Some(_))` block.
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if matches!(blk.term, RTerm::Return(_)) && !doms.dominates(lc_bi, bi) {
            return None;
        }
    }

    // Locate the `Vec<Element>` produced by `lc_op`: either its direct return value, or a local
    // `Vec<Element>` value/cell/ref passed by `&mut` into `lc_op` (like `map::fold(..., [[d]])`).
    let (vec_src, vec_ty) =
        find_list_call_vec_output(func, interns, heap, &du, &doms, lc_op, lc_bi)?;

    // Find every entry parameter used AFTER `lc_op` (in blocks dominated by `lc_bi`, excluding
    // `lc_op`, ops before it in `lc_bi`, and pure `OpKind::Drop` ops). Every such param must be
    // comparable (e.g. `group: u32`)!
    let mut extra_deps: Vec<(ValueId, TypeId)> = Vec::new();
    for &p in &func.blocks[RBlockId(0)].params {
        if interns.types.is_zst(func.values[p].ty) {
            continue;
        }
        let used_after = du.uses[p].iter().any(|&(ubi, uoi)| {
            if !doms.is_reachable(ubi)
                || !doms.dominates(lc_bi, ubi)
                || (ubi == lc_bi && uoi <= lc_oi)
            {
                return false;
            }
            !matches!(
                func.blocks[ubi].op(uoi).map(|o| &o.kind),
                Some(OpKind::Drop { .. })
            )
        });
        if !used_after {
            continue;
        }
        let pty = func.values[p].ty;
        if !eq_class_of_with_rcfree(interns, heap, committed_rcfree, pty).is_comparable() {
            return None;
        }
        extra_deps.push((p, pty));
    }

    Some(NestedListPlan {
        list_call_block: lc_bi,
        list_call_oi: lc_oi,
        list_call_is_invoke: lc_inv,
        vec_src,
        vec_ty,
        extra_deps,
    })
}

fn find_list_call_vec_output(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    du: &DefsAndUses,
    doms: &Dominators,
    lc_op: &Op,
    lc_bi: RBlockId,
) -> Option<(NestedVecSrc, TypeId)> {
    let is_vec_el = |ty: TypeId| {
        let empty = BTreeSet::new();
        matches!(
            eq_class_of_with_rcfree(interns, heap, &empty, ty),
            EqClass::NativeVec(elem_ty) if is_host_handle_like(&interns.types, elem_ty)
        )
    };
    if let Some(res) = lc_op.result {
        let ty = func.values[res].ty;
        if is_vec_el(ty) {
            return Some((NestedVecSrc::Value(res), ty));
        }
    }
    let OpKind::Call { args, .. } = &lc_op.kind else {
        return None;
    };
    let mut param_loc: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
    let mut incoming: BTreeMap<(RBlockId, usize), Vec<ValueId>> = BTreeMap::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for (pos, &p) in blk.params.iter().enumerate() {
            param_loc.insert(p, (bi, pos));
        }
        blk.term.for_each_target(|t| {
            for (pos, &a) in t.args.iter().enumerate() {
                incoming.entry((t.block, pos)).or_default().push(a);
            }
        });
    }

    let mut work: Vec<ValueId> = args.clone();
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut found_ref: Option<(ValueId, TypeId)> = None;
    while let Some(v) = work.pop() {
        if !seen.insert(v) || seen.len() > 96 {
            continue;
        }
        let v_ty = func.values[v].ty;
        if is_vec_el(v_ty) {
            let def_doms = du.defs[v]
                .map(|(db, _)| db)
                .or_else(|| param_loc.get(&v).map(|&(pb, _)| pb))
                .is_some_and(|db| doms.dominates(db, lc_bi));
            if def_doms {
                return Some((NestedVecSrc::Value(v), v_ty));
            }
        }
        if found_ref.is_none() {
            if let Some(TypeKind::Reference { pointee, .. }) = interns
                .types
                .get(interns.types.peeled(v_ty))
                .map(|d| &d.kind)
            {
                if is_vec_el(*pointee) {
                    let def_doms = du.defs[v]
                        .map(|(db, _)| db)
                        .or_else(|| param_loc.get(&v).map(|&(pb, _)| pb))
                        .is_some_and(|db| doms.dominates(db, lc_bi));
                    if def_doms {
                        found_ref = Some((v, *pointee));
                    }
                }
            }
        }
        let Some((db, do_)) = du.defs[v] else {
            if let Some(&(pbi, pos)) = param_loc.get(&v) {
                if pbi != RBlockId(0) {
                    if let Some(in_args) = incoming.get(&(pbi, pos)) {
                        for &a in in_args {
                            if a != v {
                                work.push(a);
                            }
                        }
                    }
                }
            }
            continue;
        };
        let Some(dop) = func.blocks[db].op(do_) else {
            continue;
        };
        match &dop.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => work.push(*s),
            OpKind::Field { base, .. } => work.push(*base),
            OpKind::Aggregate { fields, .. } => work.extend(fields.iter().copied()),
            OpKind::BorrowView {
                root: Root::Value(s),
                ..
            }
            | OpKind::RawView {
                root: Root::Value(s),
                ..
            } => work.push(*s),
            OpKind::CellLoad(c)
            | OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                ..
            } => {
                if is_vec_el(func.cells[*c].ty) {
                    return Some((NestedVecSrc::Cell(*c), func.cells[*c].ty));
                }
                for (sbi, blk) in func.blocks.iter_enumerated() {
                    if !doms.is_reachable(sbi) {
                        continue;
                    }
                    for sop in blk.all_ops() {
                        if let OpKind::CellStore { cell, v: sv } = &sop.kind {
                            if *cell == *c {
                                work.push(*sv);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    found_ref.map(|(r, ty)| (NestedVecSrc::RefDeref(r), ty))
}

pub(super) fn op_calls_reaches_keyed(
    op: &Op,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> bool {
    if let Some(HostIntrinsic::BoxRef) = call_host_intrinsic(op, interns) {
        if let OpKind::Call { args, .. } = &op.kind {
            if let Some(&clos) = args.get(1) {
                if let Some(cname) = resolve_closure_fn_name(func.values[clos].ty, interns, items) {
                    return reaches_keyed_site.contains(&cname);
                }
            }
        }
        return false;
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    {
        if let Some(cname) = interns.str(*link_name) {
            return reaches_keyed_site.contains(cname) && !keyed_wrappers.contains_key(cname);
        }
    }
    false
}

// =================================================================================================
// Phase 1B2: Shared Function Mutation/PostDom Info
// =================================================================================================

/// Whether an immutable borrow (`&T` / `*const T`) of a value of type `ty` cannot introduce
/// interior mutability (deeply-`Freeze`, `&Freeze`, `&str`, `&[Freeze]`, or a closure/tuple whose
/// non-ZST elements all satisfy this predicate).
fn is_immutably_freeze_for_borrow(
    interns: &Interns,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    ty: TypeId,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    let types = &interns.types;
    if super::super::common::is_deeply_freeze_with_rcfree(
        interns,
        heap,
        ty,
        committed_rcfree,
        depth,
    ) {
        return true;
    }
    let peeled = types.peeled(ty);
    let Some(desc) = types.get(peeled) else {
        return false;
    };
    if desc.layout.is_zst() {
        return true;
    }
    match &desc.kind {
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => {
            let p_peeled = types.peeled(*pointee);
            matches!(types.get(p_peeled).map(|d| &d.kind), Some(TypeKind::Str))
                || matches!(
                    types.get(p_peeled).map(|d| &d.kind),
                    Some(TypeKind::Slice(elem))
                        if types.is_zst(*elem)
                            || super::super::common::is_deeply_freeze_with_rcfree(
                                interns,
                                heap,
                                *elem,
                                committed_rcfree,
                                depth - 1,
                            )
                )
                || super::super::common::is_deeply_freeze_with_rcfree(
                    interns,
                    heap,
                    *pointee,
                    committed_rcfree,
                    depth - 1,
                )
                || is_immutably_freeze_for_borrow(
                    interns,
                    heap,
                    committed_rcfree,
                    *pointee,
                    depth - 1,
                )
        }
        TypeKind::Closure { upvars, .. } => upvars.iter().all(|&u| {
            types.is_zst(u)
                || is_immutably_freeze_for_borrow(interns, heap, committed_rcfree, u, depth - 1)
        }),
        TypeKind::Tuple(elems) => elems.iter().all(|&e| {
            types.is_zst(e)
                || is_immutably_freeze_for_borrow(interns, heap, committed_rcfree, e, depth - 1)
        }),
        _ => false,
    }
}

pub(super) fn build_func_mut_info(
    env: &KeyedProgramEnv<'_>,
    func: &Func,
    interns: &Interns,
    doms: &Dominators,
) -> FuncMutInfo {
    let funcs = env.funcs;
    let heap = env.heap;
    let n_cells = func.cells.len();
    let mut cell_stores: IndexVec<CellId, Vec<(RBlockId, usize, ValueId)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_uses: IndexVec<CellId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_drop_locs: IndexVec<CellId, Vec<(RBlockId, usize, bool)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_mutated_in_place: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut val_mut_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.values.len());
    let mut cell_has_real_drop: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut move_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.values.len());
    let mut param_block: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
    let mut incoming: BTreeMap<(RBlockId, usize), Vec<ValueId>> = BTreeMap::new();

    for (b_idx, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(b_idx) {
            continue;
        }
        for (pos, &p) in blk.params.iter().enumerate() {
            param_block.insert(p, (b_idx, pos));
        }
        blk.term.for_each_target(|t| {
            for (pos, &a) in t.args.iter().enumerate() {
                incoming.entry((t.block, pos)).or_default().push(a);
            }
        });
        let max_o = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for o_idx in 0..max_o {
            let Some(op) = blk.op(o_idx) else {
                continue;
            };
            if let OpKind::Move(src) = op.kind {
                move_locs[src].push((b_idx, o_idx));
            }
            match &op.kind {
                OpKind::CellStore { cell, v } => {
                    cell_stores[*cell].push((b_idx, o_idx, *v));
                    cell_uses[*cell].push((b_idx, o_idx));
                }
                OpKind::CellLoad(cell) => {
                    cell_uses[*cell].push((b_idx, o_idx));
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    val_mut_locs[*base].push((b_idx, o_idx));
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    mutable,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    mutable,
                    ..
                } => {
                    cell_uses[*cell].push((b_idx, o_idx));
                    if *mutable
                        || !is_immutably_freeze_for_borrow(
                            interns,
                            heap,
                            &env.facts.committed_rcfree,
                            func.cells[*cell].ty,
                            8,
                        )
                    {
                        cell_mutated_in_place[*cell] = true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    mutable,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    mutable,
                    ..
                } if *mutable
                    || !is_immutably_freeze_for_borrow(
                        interns,
                        heap,
                        &env.facts.committed_rcfree,
                        func.values[*v].ty,
                        8,
                    ) =>
                {
                    val_mut_locs[*v].push((b_idx, o_idx));
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    path,
                    glue,
                } => {
                    let is_real = !is_effectively_noop_drop_with_rcfree(
                        func,
                        interns,
                        funcs,
                        Some(heap),
                        &env.facts.committed_rcfree,
                        Root::Cell(*cell),
                        path,
                        glue,
                    );
                    cell_drop_locs[*cell].push((b_idx, o_idx, is_real));
                    if is_real {
                        cell_has_real_drop[*cell] = true;
                    }
                }
                _ => {}
            }
        }
    }

    let host_muts = collect_host_mutations(
        func,
        interns,
        env.items,
        &env.facts.host_args_readonly,
        &env.facts.produces_jsx,
    );
    for (v, locs) in host_muts.val_mut_locs.iter_enumerated() {
        for &loc in locs {
            if !val_mut_locs[v].contains(&loc) {
                val_mut_locs[v].push(loc);
            }
        }
    }
    for (c, locs) in host_muts.cell_mut_locs.iter_enumerated() {
        if !locs.is_empty() {
            cell_mutated_in_place[c] = true;
        }
    }

    let mutable_box =
        MutableBoxAnalysis::compute(func, interns, env.items, &env.facts.mutable_box, true);

    FuncMutInfo {
        cell_stores,
        cell_uses,
        cell_drop_locs,
        cell_mutated_in_place,
        val_mut_locs,
        val_mut_fields: host_muts.val_mut_fields,
        mutable_box,
        cell_has_real_drop,
        move_locs,
        param_block,
        incoming,
    }
}

/// Computes immediate post-dominators over normal-flow edges (`Goto`, `Switch`, `Invoke.normal`)
/// among reachable blocks that can reach `RTerm::Return(_)`.
pub(super) fn normal_post_dominators(
    func: &Func,
    doms: &Dominators,
    can_reach_ret: &[bool],
) -> IndexVec<RBlockId, Option<RBlockId>> {
    let n = func.blocks.len();
    let exit_node = n;
    let total = n + 1;

    // Build normal successors (`succs[b]`) and reversed-CFG successors (`rev_succs[u]`).
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); total];
    for (bi, blk) in func.blocks.iter_enumerated() {
        let u = bi.0 as usize;
        if !doms.is_reachable(bi) || !can_reach_ret[u] {
            continue;
        }
        match &blk.term {
            RTerm::Return(_) => {
                succs[u].push(exit_node);
                rev_succs[exit_node].push(u);
            }
            RTerm::Goto(t) => {
                let s = t.block.0 as usize;
                if can_reach_ret[s] {
                    succs[u].push(s);
                    rev_succs[s].push(u);
                }
            }
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    let s = c.target.block.0 as usize;
                    if can_reach_ret[s] && !succs[u].contains(&s) {
                        succs[u].push(s);
                        rev_succs[s].push(u);
                    }
                }
                let ds = default.block.0 as usize;
                if can_reach_ret[ds] && !succs[u].contains(&ds) {
                    succs[u].push(ds);
                    rev_succs[ds].push(u);
                }
            }
            RTerm::Invoke { normal, .. } => {
                let s = normal.block.0 as usize;
                if can_reach_ret[s] {
                    succs[u].push(s);
                    rev_succs[s].push(u);
                }
            }
            RTerm::Throw(_) | RTerm::Unreachable => {}
        }
    }

    // Iterative DFS RPO on the reversed normal-flow graph starting from `exit_node`.
    let mut visited = vec![false; total];
    let mut postorder = Vec::with_capacity(total);
    let mut stack: Vec<(usize, usize)> = vec![(exit_node, 0)];
    visited[exit_node] = true;
    while let Some((u, idx)) = stack.last_mut() {
        let cur = *u;
        if *idx < rev_succs[cur].len() {
            let nxt = rev_succs[cur][*idx];
            *idx += 1;
            if !visited[nxt] {
                visited[nxt] = true;
                stack.push((nxt, 0));
            }
        } else {
            postorder.push(cur);
            stack.pop();
        }
    }
    postorder.reverse();
    let mut rpo_idx = vec![usize::MAX; total];
    for (i, &node) in postorder.iter().enumerate() {
        rpo_idx[node] = i;
    }

    const UNDEF: usize = usize::MAX;
    let mut ipdom = vec![UNDEF; total];
    ipdom[exit_node] = exit_node;

    let intersect = |mut a: usize, mut b: usize, ipdom: &[usize], rpo_idx: &[usize]| -> usize {
        while a != b {
            while rpo_idx[a] > rpo_idx[b] {
                a = ipdom[a];
            }
            while rpo_idx[b] > rpo_idx[a] {
                b = ipdom[b];
            }
        }
        a
    };

    for _ in 0..1000 {
        let mut changed = false;
        for &u in &postorder {
            if u == exit_node {
                continue;
            }
            let mut new_id = UNDEF;
            for &s in &succs[u] {
                if ipdom[s] != UNDEF {
                    new_id = if new_id == UNDEF {
                        s
                    } else {
                        intersect(new_id, s, &ipdom, &rpo_idx)
                    };
                }
            }
            if new_id != UNDEF && ipdom[u] != new_id {
                ipdom[u] = new_id;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = IndexVec::from_elem(None, n);
    for i in 0..n {
        if ipdom[i] != UNDEF && ipdom[i] != exit_node {
            out[RBlockId(i as u32)] = Some(RBlockId(ipdom[i] as u32));
        }
    }
    out
}

// =================================================================================================
// Phase 1C: List Owner Discovery Inside `c(N)` Components
// =================================================================================================

pub(super) fn find_cache_alloc_in_func(func: &Func, interns: &Interns) -> Option<CacheAllocLoc> {
    let du = build_defs_and_uses(func);
    let doms = Dominators::of(func);
    let in_loop = blocks_in_loops(func);
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) || in_loop[bi.0 as usize] {
            continue;
        }
        for (oi, op) in blk.plain_ops.iter().enumerate() {
            let Some(size_v) = is_memo_cache_alloc(op, interns) else {
                continue;
            };
            let Some(n) = const_u32_val(func, &interns.types, &du.defs, size_v) else {
                continue;
            };
            let Some(cache_arr) = op.result else {
                continue;
            };
            if is_host_handle_like(&interns.types, func.values[cache_arr].ty) {
                return Some(CacheAllocLoc {
                    block: bi,
                    op_idx: oi,
                    cache_arr,
                    current_n: n as u32,
                });
            }
        }
    }
    None
}

fn collect_non_loop_owner_calls(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    cfg: &Cfg,
    alloc: &CacheAllocLoc,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> Vec<ListOwnerSite> {
    let in_loop = cfg.looping_blocks();
    let mut owners = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bi)
            || in_loop[bi.0 as usize]
            || !cfg.doms.dominates(alloc.block, bi)
        {
            continue;
        }
        let start_oi = if bi == alloc.block {
            alloc.op_idx + 1
        } else {
            0
        };
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in start_oi..max_oi {
            let is_invoke = oi == blk.plain_ops.len();
            let Some(op) = blk.op(oi) else {
                continue;
            };
            if op_calls_reaches_keyed(op, func, interns, items, keyed_wrappers, reaches_keyed_site)
            {
                owners.push(ListOwnerSite::CalleeCall {
                    block: bi,
                    op_idx: oi,
                    is_invoke,
                });
            }
        }
    }
    owners
}

pub(super) fn discover_component_list_owners(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    heap: &HeapPlan,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> Vec<ListOwnerSite> {
    let Some(alloc) = find_cache_alloc_in_func(func, interns) else {
        return Vec::new();
    };
    let cfg = Cfg::of(func);
    let in_loop = cfg.looping_blocks();
    let mut owners = collect_non_loop_owner_calls(
        func,
        interns,
        items,
        &cfg,
        &alloc,
        keyed_wrappers,
        reaches_keyed_site,
    );

    // Natural loops inside the component directly containing a raw keyed site (`ListRsxFor`,
    // `ListImperativePush`) OR calling a keyed-site helper (`for item in items { render_row(...) }`).
    let mut seen_headers: BTreeSet<RBlockId> = BTreeSet::new();
    let inline_sites = discover_raw_keyed_sites(func, interns, keyed_wrappers, true);
    for site in &inline_sites {
        if let Some((header, loop_blocks)) =
            find_outermost_loop_containing(&cfg, alloc.block, site.block)
        {
            if seen_headers.insert(header) {
                let accum =
                    detect_inline_loop_accum_any(func, interns, heap, &cfg, header, &loop_blocks);
                owners.push(ListOwnerSite::InlineLoop {
                    header,
                    loop_blocks,
                    accum,
                });
            }
        }
    }
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bi) || !in_loop[bi.0 as usize] {
            continue;
        }
        let calls_keyed = blk.all_ops().any(|op| {
            op_calls_reaches_keyed(op, func, interns, items, keyed_wrappers, reaches_keyed_site)
        });
        if !calls_keyed {
            continue;
        }
        if let Some((header, loop_blocks)) = find_outermost_loop_containing(&cfg, alloc.block, bi) {
            if seen_headers.insert(header) {
                let accum =
                    detect_inline_loop_accum_any(func, interns, heap, &cfg, header, &loop_blocks);
                owners.push(ListOwnerSite::InlineLoop {
                    header,
                    loop_blocks,
                    accum,
                });
            }
        }
    }

    owners
}

/// Re-discovers list owners on a `c(N)` component AFTER inline loop keyed sites inside it were
/// already rewritten in step 6 (identifying loops containing `emit_keyed_stack_cell` reads).
pub(super) fn discover_component_list_owners_post_site_rewrite(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    heap: &HeapPlan,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> Vec<ListOwnerSite> {
    let Some(alloc) = find_cache_alloc_in_func(func, interns) else {
        return Vec::new();
    };
    let cfg = Cfg::of(func);
    let in_loop = cfg.looping_blocks();
    let empty_wrappers = BTreeMap::new();
    let mut owners = collect_non_loop_owner_calls(
        func,
        interns,
        items,
        &cfg,
        &alloc,
        &empty_wrappers,
        reaches_keyed_site,
    );

    // Find loops containing a synthesized `HostIntrinsic::Init(Array)` stack-cell read from step 6.
    let mut seen_headers: BTreeSet<RBlockId> = BTreeSet::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bi) || !in_loop[bi.0 as usize] {
            continue;
        }
        let has_kc_init = blk.plain_ops.iter().any(|op| {
            call_host_intrinsic(op, interns) == Some(HostIntrinsic::Init)
                && matches!(
                    &op.kind,
                    OpKind::Call { args, .. } if args.first().is_some_and(|&a| {
                        matches!(
                            interns.types.get(interns.types.peeled(func.values[a].ty)).map(|d| &d.kind),
                            Some(TypeKind::FnDef { instance: Some(inst), .. })
                                if interns.str(inst.link_name) == Some("Array")
                        )
                    })
                )
        });
        let calls_keyed = blk.all_ops().any(|op| {
            op_calls_reaches_keyed(
                op,
                func,
                interns,
                items,
                &empty_wrappers,
                reaches_keyed_site,
            )
        });
        if !has_kc_init && !calls_keyed {
            continue;
        }
        if let Some((header, loop_blocks)) = find_outermost_loop_containing(&cfg, alloc.block, bi) {
            if seen_headers.insert(header) {
                let accum =
                    detect_inline_loop_accum_any(func, interns, heap, &cfg, header, &loop_blocks);
                owners.push(ListOwnerSite::InlineLoop {
                    header,
                    loop_blocks,
                    accum,
                });
            }
        }
    }

    owners
}

fn find_outermost_loop_containing(
    cfg: &Cfg,
    dom_root: RBlockId,
    target: RBlockId,
) -> Option<(RBlockId, BTreeSet<RBlockId>)> {
    let mut best: Option<(RBlockId, BTreeSet<RBlockId>)> = None;
    for (bi, _) in cfg.doms.preds.iter_enumerated() {
        if !cfg.doms.is_reachable(bi) || !cfg.doms.dominates(dom_root, bi) {
            continue;
        }
        let has_backedge = cfg.reachable_preds(bi).any(|p| cfg.doms.dominates(bi, p));
        if !has_backedge {
            continue;
        }
        let lset = cfg.natural_loop(bi);
        if lset.contains(&target) {
            let replace = best
                .as_ref()
                .is_none_or(|(_, prev)| lset.len() > prev.len());
            if replace {
                best = Some((bi, lset));
            }
        }
    }
    best
}

/// Finds a single pre-loop `JsArray` (`new Array()`) or `Vec<Element>` that is mutated inside
/// `loop_blocks` and read after the loop exits (for `ListRsxFor` and `ListImperativePush` output
/// array retention).
fn detect_inline_loop_accum_any(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> Option<(ValueId, TypeId, AccumKind)> {
    let du = build_defs_and_uses(func);

    // Look for a `JsArray` (`new Array()` / `ArrLit([])`) or `Vec<Element>` defined strictly
    // outside and dominating `header`, used inside `loop_blocks`, and used after loop exit.
    let mut candidate: Option<(ValueId, TypeId, AccumKind)> = None;
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bi)
            || loop_blocks.contains(&bi)
            || !cfg.doms.dominates(bi, header)
        {
            continue;
        }
        for op in blk.all_ops() {
            let Some(res) = op.result else {
                continue;
            };
            let ty = func.values[res].ty;
            let kind = if call_host_intrinsic(op, interns) == Some(HostIntrinsic::ArrLit)
                && matches!(&op.kind, OpKind::Call { args, .. } if args.is_empty())
            {
                Some(AccumKind::JsArray)
            } else if matches!(
                eq_class_of_with_rcfree(interns, heap, &BTreeSet::new(), ty),
                EqClass::NativeVec(et) if is_host_handle_like(&interns.types, et)
            ) && matches!(
                &op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(_) | CallSemantic::Ordinary,
                    ..
                }
            ) {
                Some(AccumKind::NativeVecElement)
            } else if let Some(desc) = super::super::common::decode_extern_desc(op, interns) {
                if matches!(
                    desc.op,
                    JsOp::New {
                        root: BindingRoot::Global,
                        ..
                    }
                ) && desc.name == "Array"
                {
                    Some(AccumKind::JsArray)
                } else {
                    None
                }
            } else {
                None
            };
            let Some(ak) = kind else {
                continue;
            };
            // Verify `res` is used inside `loop_blocks` and ALSO used outside `loop_blocks` in a
            // block dominated by `header` (post-loop).
            let used_in_loop = du.uses[res]
                .iter()
                .any(|&(ub, _)| loop_blocks.contains(&ub));
            let used_post_loop = du.uses[res].iter().any(|&(ub, _)| {
                !loop_blocks.contains(&ub)
                    && cfg.doms.is_reachable(ub)
                    && cfg.doms.dominates(header, ub)
            });
            if used_in_loop && used_post_loop {
                if candidate.is_some() {
                    return None; // ambiguous
                }
                candidate = Some((res, ty, ak));
            }
        }
    }
    candidate
}
