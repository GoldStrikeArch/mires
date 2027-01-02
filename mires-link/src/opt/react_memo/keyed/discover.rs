//! Callgraph reachability, keyed wrapper & site discovery, nested list component detection,
//! shared mutation/post-dominator analysis, and `c(N)` list owner discovery.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, JsOp, MemberRoot};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{CallSemantic, HostPayload, StandardOperation, TypeId};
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
    eq_class_of_with_rcfree, is_react_element_ctor_call, match_react_element_objlit, EqClass,
    ProgramReactFacts,
};
use super::super::callbacks::static_str_of;
use super::super::common::{
    blocks_in_loops, build_defs_and_uses, can_reach_return, collect_host_mutations, const_u32_val,
    decode_extern_desc, is_direct_react_hook_call, is_fresh_local_host_ctor_desc,
    is_host_handle_like, is_jsx_element_creation_call, is_read_only_extern_desc,
    resolve_closure_fn_name, single_non_zst_field, DefsAndUses,
};
use super::super::mutable_box::MutableBoxAnalysis;
use super::super::read_only::is_effectively_noop_drop_with_rcfree;
use super::slice::{find_innermost_loop_containing, is_valid_map_key_ty, is_zero_cost_leaf_val};
use super::{
    AccumKind, CacheAllocLoc, FuncMutInfo, KeyedProgramEnv, KeyedSiteKind, KeyedWrapperInfo,
    ListOwnerSite, NestedListKind, NestedListPlan, NestedVecSrc, RawKeyedSite, MAX_KEYED_DEPS,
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
    let rev = build_reverse_callers(env, false, false);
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

/// Computes every function (including `c0` components whose inline loop directly calls a nested
/// callee) that calls (directly or transitively through non-`c0` helpers) at least one function
/// in `seeds`, excluding members of `seeds` unless they themselves call a member of `seeds`.
///
/// Traversal stops at `c0` component boundaries because each `c0` component owns its own fiber
/// cache and does not pass `$kc[1]` across React component boundaries.
pub(super) fn propagate_strict_callers_of(
    env: &KeyedProgramEnv<'_>,
    seeds: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut callers = BTreeSet::new();
    if seeds.is_empty() {
        return callers;
    }
    let rev = build_reverse_callers(env, false, true);
    let mut queue: Vec<JsName> = seeds.iter().cloned().collect();
    while let Some(callee) = queue.pop() {
        if let Some(cs) = rev.get(&callee) {
            for caller in cs {
                if callers.insert(caller.clone()) && !env.facts.c0_anchors.contains_key(caller) {
                    queue.push(caller.clone());
                }
            }
        }
    }
    callers
}

pub(super) fn propagate_slot_box_lens(
    env: &KeyedProgramEnv<'_>,
    mut lens: BTreeMap<JsName, u32>,
    blocked_callers: &BTreeSet<JsName>,
) -> BTreeMap<JsName, u32> {
    if lens.is_empty() {
        return lens;
    }
    let rev = build_reverse_callers(env, false, false);
    let mut queue: Vec<JsName> = lens.keys().cloned().collect();
    while let Some(callee) = queue.pop() {
        let Some(&clen) = lens.get(&callee) else {
            continue;
        };
        if let Some(callers) = rev.get(&callee) {
            for caller in callers {
                if blocked_callers.contains(caller) {
                    continue;
                }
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

fn build_reverse_callers<'a>(
    env: &KeyedProgramEnv<'a>,
    exclude_hooks: bool,
    include_c0: bool,
) -> BTreeMap<JsName, Vec<JsName>> {
    let work: Vec<(&'a JsName, &'a Func, &'a Interns)> = env
        .live
        .iter()
        .filter_map(|fn_name| {
            let is_c0 = env.facts.c0_anchors.contains_key(fn_name);
            if (is_c0 && !include_c0)
                || (!is_c0 && exclude_hooks && env.facts.calls_react_hook.contains(fn_name))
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
    stop_descent_at: &BTreeSet<JsName>,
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
            if !env.facts.c0_anchors.contains_key(&callee)
                && seen.insert(callee.clone())
                && !stop_descent_at.contains(&callee)
            {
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
    propagate_reaches_keyed_site_stopping_at(env, raw_site_fns, &BTreeSet::new())
}

pub(super) fn propagate_reaches_keyed_site_stopping_at(
    env: &KeyedProgramEnv<'_>,
    raw_site_fns: &BTreeSet<JsName>,
    blocked_callers: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut reaches: BTreeSet<JsName> = raw_site_fns
        .iter()
        .filter(|n| !env.facts.c0_anchors.contains_key(*n) && !blocked_callers.contains(*n))
        .cloned()
        .collect();
    if reaches.is_empty() {
        return reaches;
    }
    let rev = build_reverse_callers(env, true, false);
    let mut queue: Vec<JsName> = reaches.iter().cloned().collect();
    while let Some(callee) = queue.pop() {
        if let Some(callers) = rev.get(&callee) {
            for caller in callers {
                if blocked_callers.contains(caller) {
                    continue;
                }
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
        // Match pure Element-returning components that produce an inner keyed list either via
        // exactly 1 non-loop list-producing callee (e.g. `map::fold`) OR via exactly 1 outermost
        // inline natural loop (e.g. an inlined `items.iter().map(...).collect()` or `for` loop).
        if let Some(plan) =
            detect_nested_list_plan(env, func, interns, keyed_wrappers, reaches_keyed_site)
        {
            plans.insert(fn_name.clone(), plan);
        }
    }

    plans
}

/// Rejects arbitrary `HostPayload::Extern` calls (such as `side_effects::log`), inline `js!`
/// blocks (`HostPayload::Block`), 2-arg `Callback0..4` (`__rt.cb_replace`), and
/// `CallbackScoped*` that `render_pure` may permit, because nested-list fast-return skips
/// post-list ops on cache hit and inline-loop instrumentation must never touch impure loops.
fn is_nested_list_op_strictly_pure(op: &Op, interns: &Interns, allow_keyed_map_ops: bool) -> bool {
    let OpKind::Call { args, semantic, .. } = &op.kind else {
        return true;
    };
    if let Some(intr) = call_host_intrinsic(op, interns) {
        return match intr {
            HostIntrinsic::Callback0
            | HostIntrinsic::Callback1
            | HostIntrinsic::Callback2
            | HostIntrinsic::Callback3
            | HostIntrinsic::Callback4 => args.len() == 1,
            HostIntrinsic::CallbackScoped
            | HostIntrinsic::CallbackScopedMut
            | HostIntrinsic::CallbackScopedOnce => false,
            _ => true,
        };
    }
    match semantic.host_payload() {
        None => true,
        Some(HostPayload::Extern(_)) => {
            if is_jsx_element_creation_call(op, interns) {
                return true;
            }
            let Some(desc) = decode_extern_desc(op, interns) else {
                return false;
            };
            if is_read_only_extern_desc(&desc) || is_fresh_local_host_ctor_desc(&desc, args.len()) {
                return true;
            }
            matches!(
                desc.op,
                JsOp::Method {
                    root: MemberRoot::Argument,
                    ..
                }
            ) && (desc.name == "push"
                || (allow_keyed_map_ops && matches!(desc.name.as_str(), "get" | "set")))
        }
        Some(HostPayload::Block(_)) => false,
        Some(HostPayload::Marker { .. } | HostPayload::Map { .. }) => true,
    }
}

fn detect_nested_list_plan(
    env: &KeyedProgramEnv<'_>,
    func: &Func,
    interns: &Interns,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> Option<NestedListPlan> {
    let items = env.items;
    let heap = env.heap;
    let committed_rcfree = &env.facts.committed_rcfree;
    let cfg = Cfg::of(func);
    let doms = &cfg.doms;
    let in_loop = cfg.looping_blocks();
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

    if list_calls.is_empty() {
        return detect_nested_inline_loop_plan(
            env,
            func,
            interns,
            &cfg,
            &in_loop,
            &du,
            NestedInlineLoopMode::PreR1 {
                keyed_wrappers,
                reaches_keyed_site,
            },
        );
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
        find_list_call_vec_output(func, interns, heap, &du, doms, lc_op, lc_bi)?;

    // Collect every external value (both entry params and pre-call computed values such as a
    // sibling list or derived field) used strictly AFTER `(lc_bi, lc_oi)`, excluding `vec_src`,
    // ZSTs, and zero-cost leaves. Fail closed on external cells or non-comparable / mutated values
    // so `fast_ret_bb` can never skip a post-call dependency change.
    let mut_info = build_func_mut_info(env, func, interns, doms);
    let post_blocks: BTreeSet<RBlockId> = func
        .blocks
        .indices()
        .filter(|&bi| bi != lc_bi && doms.is_reachable(bi) && doms.dominates(lc_bi, bi))
        .collect();
    let is_post_loc = |b: RBlockId, o: usize| {
        if b == lc_bi {
            o > lc_oi
        } else {
            post_blocks.contains(&b)
        }
    };
    let mut post_defs: BTreeSet<ValueId> = BTreeSet::new();
    let mut post_cells_alloc: BTreeSet<CellId> = BTreeSet::new();
    // Only exclude `lc_op.result` from post-call dependency tracking when it IS `vec_src` itself
    // (or a ZST). If `lc_op` writes an `&mut Vec<Element>` argument and also returns a non-ZST
    // value used post-call, leaving it out of `post_defs` ensures `ext_vals` captures it and
    // fails closed rather than silently skipping changes to the return value.
    if let Some(res) = lc_op.result {
        if matches!(vec_src, NestedVecSrc::Value(v) if v == res)
            || interns.types.is_zst(func.values[res].ty)
        {
            post_defs.insert(res);
        }
    }
    let lc_blk = &func.blocks[lc_bi];
    let lc_max_oi = lc_blk.plain_ops.len() + usize::from(lc_blk.invoke_op().is_some());
    for oi in (lc_oi + 1)..lc_max_oi {
        if let Some(op) = lc_blk.op(oi) {
            if let Some(res) = op.result {
                post_defs.insert(res);
            }
            if let OpKind::CellAlloc(c) = op.kind {
                post_cells_alloc.insert(c);
            }
        }
    }
    for &pb in &post_blocks {
        post_defs.extend(func.blocks[pb].params.iter().copied());
        for op in func.blocks[pb].all_ops() {
            if let Some(res) = op.result {
                post_defs.insert(res);
            }
            if let OpKind::CellAlloc(c) = op.kind {
                post_cells_alloc.insert(c);
            }
        }
    }

    let mut ext_vals: BTreeSet<ValueId> = BTreeSet::new();
    let check_post_op = |op: &Op, ext_vals: &mut BTreeSet<ValueId>| -> bool {
        if !is_nested_list_op_strictly_pure(op, interns, false) {
            return false;
        }
        if let OpKind::Drop { root, path, glue } = &op.kind {
            return is_effectively_noop_drop_with_rcfree(
                func,
                interns,
                env.funcs,
                Some(heap),
                committed_rcfree,
                *root,
                path,
                glue,
            );
        }
        match &op.kind {
            OpKind::CellLoad(c)
            | OpKind::CellStore { cell: c, .. }
            | OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                ..
            } => {
                let is_vec_cell = matches!(vec_src, NestedVecSrc::Cell(vc) if *c == vc)
                    && !matches!(
                        op.kind,
                        OpKind::CellStore { .. }
                            | OpKind::BorrowView { mutable: true, .. }
                            | OpKind::RawView { mutable: true, .. }
                    );
                let is_private_post_cell = post_cells_alloc.contains(c)
                    && mut_info.cell_uses[*c]
                        .iter()
                        .all(|&(ub, uo)| !doms.is_reachable(ub) || is_post_loc(ub, uo));
                if !is_vec_cell && !is_private_post_cell {
                    return false;
                }
            }
            _ => {}
        }
        op.kind.for_each_use(|u| {
            if !post_defs.contains(&u) {
                ext_vals.insert(u);
            }
        });
        true
    };
    for oi in (lc_oi + 1)..lc_max_oi {
        if let Some(op) = lc_blk.op(oi) {
            if !check_post_op(op, &mut ext_vals) {
                return None;
            }
        }
    }
    if !lc_inv {
        lc_blk.term.for_each_use(|u| {
            if !post_defs.contains(&u) {
                ext_vals.insert(u);
            }
        });
    }
    for &pb in &post_blocks {
        let blk = &func.blocks[pb];
        for op in blk.all_ops() {
            if !check_post_op(op, &mut ext_vals) {
                return None;
            }
        }
        blk.term.for_each_use(|u| {
            if !post_defs.contains(&u) {
                ext_vals.insert(u);
            }
        });
    }

    // Verify `vec_src` is read after `lc_op` and NEVER mutated in-place in the post-call region
    // (otherwise `cont_bb` would mutate `slot_box[1]` in place and cause false cache hits).
    if !verify_vec_src_readonly_in_post(
        func,
        interns,
        heap,
        env.facts,
        &du,
        &mut_info,
        &post_blocks,
        Some((lc_bi, lc_oi, lc_inv)),
        None,
        vec_src,
    ) {
        return None;
    }

    let extra_deps = collect_callee_call_extra_deps(
        env,
        func,
        interns,
        doms,
        &du,
        &mut_info,
        &post_blocks,
        (lc_bi, lc_oi, lc_inv),
        vec_src,
        ext_vals,
    )?;

    Some(NestedListPlan {
        kind: NestedListKind::CalleeCall {
            block: lc_bi,
            op_idx: lc_oi,
            is_invoke: lc_inv,
        },
        vec_src,
        vec_ty,
        extra_deps,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "post-call dependency validation helper split out of detect_nested_list_plan"
)]
fn collect_callee_call_extra_deps(
    env: &KeyedProgramEnv<'_>,
    func: &Func,
    interns: &Interns,
    doms: &Dominators,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    post_blocks: &BTreeSet<RBlockId>,
    lc_loc: (RBlockId, usize, bool),
    vec_src: NestedVecSrc,
    ext_vals: BTreeSet<ValueId>,
) -> Option<Vec<(ValueId, TypeId)>> {
    let (lc_bi, lc_oi, lc_inv) = lc_loc;
    let heap = env.heap;
    let committed_rcfree = &env.facts.committed_rcfree;
    let mut extra_deps: Vec<(ValueId, TypeId)> = Vec::new();
    for u in ext_vals {
        let uty = func.values[u].ty;
        if interns.types.is_zst(uty) || is_zero_cost_leaf_val(func, interns, du, u) {
            continue;
        }
        if matches!(vec_src, NestedVecSrc::Value(v) | NestedVecSrc::RefDeref(v) if u == v) {
            continue;
        }
        let dominates_lc = if let Some((db, do_)) = du.defs[u] {
            doms.dominates(db, lc_bi) && (db != lc_bi || do_ < lc_oi)
        } else if let Some(&(pb, _)) = mut_info.param_block.get(&u) {
            doms.dominates(pb, lc_bi)
        } else {
            false
        };
        if !dominates_lc {
            return None;
        }
        if mut_info.mutable_box.vals[u]
            || mut_info.val_mut_locs[u]
                .iter()
                .any(|&(mb, mo)| mb == lc_bi && mo >= lc_oi || post_blocks.contains(&mb))
        {
            return None;
        }
        let eq_cls = eq_class_of_with_rcfree(interns, heap, committed_rcfree, uty);
        if !eq_cls.is_comparable() {
            return None;
        }
        if matches!(
            eq_cls,
            EqClass::NativeString | EqClass::NativeVec(_) | EqClass::Structural
        ) && !verify_indirect_dep_readonly_in_post(
            func,
            interns,
            heap,
            env.facts,
            du,
            mut_info,
            post_blocks,
            None,
            Some((lc_bi, lc_oi, lc_inv)),
            u,
        ) {
            return None;
        }
        extra_deps.push((u, uty));
    }
    if extra_deps.len() > MAX_KEYED_DEPS {
        return None;
    }
    Some(extra_deps)
}

enum NestedInlineLoopMode<'a> {
    PreR1 {
        keyed_wrappers: &'a BTreeMap<JsName, KeyedWrapperInfo>,
        reaches_keyed_site: &'a BTreeSet<JsName>,
    },
    PostR1 {
        self_instrumented: bool,
        keyed_wrappers: &'a BTreeMap<JsName, KeyedWrapperInfo>,
        reaches_after_r1: &'a BTreeSet<JsName>,
    },
}

/// Re-discovers a `NestedListKind::InlineLoop` plan on `fn_name` after Round 1 has rewritten
/// inner keyed sites inside its loop, refreshing `header`, `loop_blocks`, `exit_bb`, `vec_src`,
/// and `extra_deps` on the post-Round-1 CFG.
pub(super) fn detect_nested_inline_loop_plan_post_r1(
    env: &KeyedProgramEnv<'_>,
    fn_name: &JsName,
    instrumented_site_fns: &BTreeSet<JsName>,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    reaches_after_r1: &BTreeSet<JsName>,
) -> Option<NestedListPlan> {
    let (Some(Ok(func)), Some(interns)) = (
        env.funcs.get(fn_name),
        env.table.get(fn_name).and_then(|it| it.jir.interns()),
    ) else {
        return None;
    };
    let cfg = Cfg::of(func);
    let in_loop = cfg.looping_blocks();
    let du = build_defs_and_uses(func);
    detect_nested_inline_loop_plan(
        env,
        func,
        interns,
        &cfg,
        &in_loop,
        &du,
        NestedInlineLoopMode::PostR1 {
            self_instrumented: instrumented_site_fns.contains(fn_name),
            keyed_wrappers,
            reaches_after_r1,
        },
    )
}

fn block_has_keyed_stack_init(func: &Func, interns: &Interns, bi: RBlockId) -> bool {
    func.blocks[bi].plain_ops.iter().any(|op| {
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
    })
}

fn find_unique_nested_inline_loop(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    cfg: &Cfg,
    in_loop: &[bool],
    mode: NestedInlineLoopMode<'_>,
) -> Option<(RBlockId, BTreeSet<RBlockId>, RBlockId, BTreeSet<RBlockId>)> {
    let doms = &cfg.doms;
    let mut loop_by_header: BTreeMap<RBlockId, BTreeSet<RBlockId>> = BTreeMap::new();
    match mode {
        NestedInlineLoopMode::PreR1 {
            keyed_wrappers,
            reaches_keyed_site,
        } => {
            let all_raw_sites = discover_raw_keyed_sites(func, interns, keyed_wrappers, false);
            for site in &all_raw_sites {
                if !in_loop[site.block.0 as usize] {
                    // Fail closed if a raw keyed site exists outside the loop (it would not run
                    // inside the nested `$kc[0]` frame).
                    return None;
                }
                let (hdr, lset) = find_outermost_loop_containing(cfg, RBlockId(0), site.block)?;
                loop_by_header.entry(hdr).or_insert(lset);
            }
            for (bi, blk) in func.blocks.iter_enumerated() {
                if !doms.is_reachable(bi) || !in_loop[bi.0 as usize] {
                    continue;
                }
                if blk.all_ops().any(|op| {
                    op_calls_reaches_keyed(
                        op,
                        func,
                        interns,
                        items,
                        keyed_wrappers,
                        reaches_keyed_site,
                    )
                }) {
                    let (hdr, lset) = find_outermost_loop_containing(cfg, RBlockId(0), bi)?;
                    loop_by_header.entry(hdr).or_insert(lset);
                }
            }
        }
        NestedInlineLoopMode::PostR1 {
            self_instrumented,
            keyed_wrappers,
            reaches_after_r1,
        } => {
            let mut saw_inner_instrumented = false;
            for (bi, blk) in func.blocks.iter_enumerated() {
                if !doms.is_reachable(bi) {
                    continue;
                }
                let has_kc = block_has_keyed_stack_init(func, interns, bi);
                if has_kc && !in_loop[bi.0 as usize] {
                    return None;
                }
                let calls_r1 = in_loop[bi.0 as usize]
                    && blk.all_ops().any(|op| {
                        op_calls_reaches_keyed(
                            op,
                            func,
                            interns,
                            items,
                            keyed_wrappers,
                            reaches_after_r1,
                        )
                    });
                if (has_kc && self_instrumented) || calls_r1 {
                    saw_inner_instrumented = true;
                    let (hdr, lset) = find_outermost_loop_containing(cfg, RBlockId(0), bi)?;
                    loop_by_header.entry(hdr).or_insert(lset);
                }
            }
            if !saw_inner_instrumented {
                return None;
            }
        }
    }

    if loop_by_header.len() != 1 {
        return None;
    }
    let (header, loop_blocks) = loop_by_header.into_iter().next()?;
    if header == RBlockId(0) {
        return None;
    }

    // Verify SESE-like loop entry and single return-reaching normal exit dominating all returns.
    // Cold non-returning exits (e.g. slice bounds / `Vec::push` capacity overflow panic blocks)
    // are handled like unwind edges via `$kc[0]` restore trampolines.
    if !cfg
        .reachable_preds(header)
        .any(|p| !loop_blocks.contains(&p))
    {
        return None;
    }
    for &lb in &loop_blocks {
        if !doms.dominates(header, lb) {
            return None;
        }
        if lb != header && cfg.reachable_preds(lb).any(|p| !loop_blocks.contains(&p)) {
            return None;
        }
    }

    let can_reach_ret = can_reach_return(func);
    let mut normal_exits: BTreeSet<RBlockId> = BTreeSet::new();
    for &lb in &loop_blocks {
        match &func.blocks[lb].term {
            RTerm::Invoke { normal, .. } => {
                if !loop_blocks.contains(&normal.block) && can_reach_ret[normal.block.0 as usize] {
                    normal_exits.insert(normal.block);
                }
            }
            RTerm::Return(_) => return None,
            term => {
                term.for_each_target(|t| {
                    if !loop_blocks.contains(&t.block) && can_reach_ret[t.block.0 as usize] {
                        normal_exits.insert(t.block);
                    }
                });
            }
        }
    }
    if normal_exits.len() != 1 {
        return None;
    }
    let exit_bb = *normal_exits.iter().next()?;
    if in_loop[exit_bb.0 as usize]
        || !doms.is_reachable(exit_bb)
        || !cfg
            .reachable_preds(exit_bb)
            .all(|p| loop_blocks.contains(&p))
    {
        return None;
    }

    let mut has_return = false;
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if let RTerm::Return(ret) = blk.term {
            if ret.is_none() || !doms.dominates(exit_bb, bi) {
                return None;
            }
            has_return = true;
        }
    }
    if !has_return {
        return None;
    }

    let post_blocks: BTreeSet<RBlockId> = func
        .blocks
        .indices()
        .filter(|&bi| doms.is_reachable(bi) && doms.dominates(exit_bb, bi))
        .collect();
    Some((header, loop_blocks, exit_bb, post_blocks))
}

fn detect_nested_inline_loop_plan(
    env: &KeyedProgramEnv<'_>,
    func: &Func,
    interns: &Interns,
    cfg: &Cfg,
    in_loop: &[bool],
    du: &DefsAndUses,
    mode: NestedInlineLoopMode<'_>,
) -> Option<NestedListPlan> {
    let doms = &cfg.doms;
    let heap = env.heap;
    let committed_rcfree = &env.facts.committed_rcfree;
    let is_post_r1 = matches!(mode, NestedInlineLoopMode::PostR1 { .. });

    // 1-2. Locate the unique SESE outermost keyed loop and its post-loop blocks.
    let (header, loop_blocks, exit_bb, post_blocks) =
        find_unique_nested_inline_loop(func, interns, env.items, cfg, in_loop, mode)?;

    // 3. Reject if early-return in `fast_ret_bb` could skip a non-noop custom `Drop`, an inline
    //    `js!` block, a mutating 2-arg `Callback0..4` / `CallbackScoped*`, or an arbitrary
    //    non-read-only `HostPayload::Extern` call in `post_blocks`, or if `loop_blocks` contains
    //    any such impure op (matching `RegionPurityChecker`).
    for &lb in &loop_blocks {
        for op in func.blocks[lb].all_ops() {
            if !is_nested_list_op_strictly_pure(op, interns, is_post_r1) {
                return None;
            }
        }
    }
    for &pb in &post_blocks {
        for op in func.blocks[pb].all_ops() {
            if !is_nested_list_op_strictly_pure(op, interns, false) {
                return None;
            }
            if let OpKind::Drop { root, path, glue } = &op.kind {
                if !is_effectively_noop_drop_with_rcfree(
                    func,
                    interns,
                    env.funcs,
                    Some(heap),
                    committed_rcfree,
                    *root,
                    path,
                    glue,
                ) {
                    return None;
                }
            }
        }
    }

    // 4. Locate the accumulated `Vec<Element>` written by the loop and read after `exit_bb`.
    let region = InlineLoopRegion {
        header,
        loop_blocks: &loop_blocks,
        exit_bb,
    };
    let (vec_src, vec_ty) = find_inline_loop_vec_output(func, interns, heap, cfg, du, region)?;

    // Reject if `exit_bb` carries non-ZST block params (other than `vec_src` itself) whose values
    // come from inside the loop and would not be captured by `(vec_src, extra_deps)`.
    for (pos, &ep) in func.blocks[exit_bb].params.iter().enumerate() {
        if !interns.types.is_zst(func.values[ep].ty)
            && !matches!(vec_src, NestedVecSrc::ExitParam(vp) if vp == pos)
        {
            return None;
        }
    }

    let mut_info = build_func_mut_info(env, func, interns, doms);

    // 5. Verify `vec_src` is read in `post_blocks` and NEVER mutated after `exit_bb`.
    if !verify_vec_src_readonly_in_post(
        func,
        interns,
        heap,
        env.facts,
        du,
        &mut_info,
        &post_blocks,
        None,
        Some(exit_bb),
        vec_src,
    ) {
        return None;
    }

    // 6. Collect every external value live into `post_blocks` (excluding `vec_src`, ZSTs, and
    //    zero-cost leaves). Every external value must dominate `exit_bb`, remain unmutated in
    //    `loop_blocks`/`post_blocks`, and have a comparable type. Fail closed on external cells.
    let mut post_defs: BTreeSet<ValueId> = BTreeSet::new();
    let mut post_cells_alloc: BTreeSet<CellId> = BTreeSet::new();
    for &pb in &post_blocks {
        post_defs.extend(func.blocks[pb].params.iter().copied());
        for op in func.blocks[pb].all_ops() {
            if let Some(res) = op.result {
                post_defs.insert(res);
            }
            if let OpKind::CellAlloc(c) = op.kind {
                post_cells_alloc.insert(c);
            }
        }
    }

    let mut ext_vals: BTreeSet<ValueId> = BTreeSet::new();
    for &pb in &post_blocks {
        let blk = &func.blocks[pb];
        for op in blk.all_ops() {
            if matches!(op.kind, OpKind::Drop { .. }) {
                continue;
            }
            // Audit cell accesses in `post_blocks`.
            match &op.kind {
                OpKind::CellLoad(c)
                | OpKind::CellStore { cell: c, .. }
                | OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    let is_vec_cell = matches!(vec_src, NestedVecSrc::Cell(vc) if *c == vc)
                        && !matches!(
                            op.kind,
                            OpKind::CellStore { .. }
                                | OpKind::BorrowView { mutable: true, .. }
                                | OpKind::RawView { mutable: true, .. }
                        );
                    let is_private_post_cell = post_cells_alloc.contains(c)
                        && mut_info.cell_uses[*c]
                            .iter()
                            .all(|&(ub, _)| !doms.is_reachable(ub) || post_blocks.contains(&ub));
                    if !is_vec_cell && !is_private_post_cell {
                        return None;
                    }
                }
                _ => {}
            }
            op.kind.for_each_use(|u| {
                if !post_defs.contains(&u) {
                    ext_vals.insert(u);
                }
            });
        }
        blk.term.for_each_use(|u| {
            if !post_defs.contains(&u) {
                ext_vals.insert(u);
            }
        });
    }

    let mut extra_deps: Vec<(ValueId, TypeId)> = Vec::new();
    for u in ext_vals {
        let uty = func.values[u].ty;
        if interns.types.is_zst(uty) || is_zero_cost_leaf_val(func, interns, du, u) {
            continue;
        }
        if matches!(vec_src, NestedVecSrc::Value(v) | NestedVecSrc::RefDeref(v) if u == v) {
            continue;
        }
        let def_bb = du.defs[u]
            .map(|(db, _)| db)
            .or_else(|| mut_info.param_block.get(&u).map(|&(pb, _)| pb))?;
        if !doms.dominates(def_bb, exit_bb) {
            return None;
        }
        if mut_info.mutable_box.vals[u]
            || mut_info.val_mut_locs[u]
                .iter()
                .any(|&(mb, _)| loop_blocks.contains(&mb) || post_blocks.contains(&mb))
        {
            return None;
        }
        let eq_cls = eq_class_of_with_rcfree(interns, heap, committed_rcfree, uty);
        if !eq_cls.is_comparable() {
            return None;
        }
        if matches!(
            eq_cls,
            EqClass::NativeString | EqClass::NativeVec(_) | EqClass::Structural
        ) && !verify_indirect_dep_readonly_in_post(
            func,
            interns,
            heap,
            env.facts,
            du,
            &mut_info,
            &post_blocks,
            Some(&loop_blocks),
            None,
            u,
        ) {
            return None;
        }
        extra_deps.push((u, uty));
    }
    if extra_deps.len() > MAX_KEYED_DEPS {
        return None;
    }

    Some(NestedListPlan {
        kind: NestedListKind::InlineLoop {
            header,
            loop_blocks,
            exit_bb,
        },
        vec_src,
        vec_ty,
        extra_deps,
    })
}

#[derive(Clone, Copy)]
struct InlineLoopRegion<'a> {
    header: RBlockId,
    loop_blocks: &'a BTreeSet<RBlockId>,
    exit_bb: RBlockId,
}

fn find_inline_loop_vec_output(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    cfg: &Cfg,
    du: &DefsAndUses,
    region: InlineLoopRegion<'_>,
) -> Option<(NestedVecSrc, TypeId)> {
    let InlineLoopRegion {
        header,
        loop_blocks,
        exit_bb,
    } = region;
    let empty = BTreeSet::new();
    let is_vec_el = |ty: TypeId| {
        matches!(
            eq_class_of_with_rcfree(interns, heap, &empty, ty),
            EqClass::NativeVec(elem_ty) if is_host_handle_like(&interns.types, elem_ty)
        )
    };
    let is_post_loop_non_drop_use = |ubi: RBlockId, uoi: usize| -> bool {
        !loop_blocks.contains(&ubi)
            && cfg.doms.is_reachable(ubi)
            && cfg.doms.dominates(exit_bb, ubi)
            && !matches!(
                func.blocks[ubi].op(uoi).map(|o| &o.kind),
                Some(OpKind::Drop { .. })
            )
    };

    // 1. If `exit_bb` carries a non-ZST `Vec<Element>` block param (e.g. `iter.fold`), match it
    //    first so the caller's exit-param check accepts it as `NestedVecSrc::ExitParam`.
    let mut exit_param_cand: Option<(NestedVecSrc, TypeId)> = None;
    for (pos, &pv) in func.blocks[exit_bb].params.iter().enumerate() {
        let ty = func.values[pv].ty;
        if !is_vec_el(ty) {
            continue;
        }
        if du.uses[pv]
            .iter()
            .any(|&(ubi, uoi)| is_post_loop_non_drop_use(ubi, uoi))
        {
            if exit_param_cand.is_some() {
                return None;
            }
            exit_param_cand = Some((NestedVecSrc::ExitParam(pos), ty));
        }
    }
    if exit_param_cand.is_some() {
        return exit_param_cand;
    }

    // 2. Seed backward tracing from in-loop `NativeVecPush` / `NativeVecReserve` and `Vec` call
    //    arguments, then fall back to `detect_inline_loop_accum_any`.
    let mut seeds: Vec<ValueId> = Vec::new();
    for &lb in loop_blocks {
        for op in func.blocks[lb].all_ops() {
            if let OpKind::NativeVec(nv) = &op.kind {
                match nv.action {
                    mires_jir_ssa::repr::NativeVecAction::Push { vec, .. }
                    | mires_jir_ssa::repr::NativeVecAction::Reserve { vec, .. } => {
                        seeds.push(vec);
                        continue;
                    }
                    _ => {}
                }
                nv.action.for_each_use(|a| {
                    let ty = func.values[a].ty;
                    let is_vec_or_ref = is_vec_el(ty)
                        || matches!(
                            interns.types.get(interns.types.peeled(ty)).map(|d| &d.kind),
                            Some(
                                TypeKind::Reference { pointee, .. }
                                | TypeKind::RawPointer { pointee, .. },
                            ) if is_vec_el(*pointee)
                        );
                    if is_vec_or_ref {
                        seeds.push(a);
                    }
                });
                continue;
            }
            if let OpKind::SoaVec(soa) = &op.kind {
                match soa.action {
                    mires_jir_ssa::repr::SoaVecAction::Push { vec, .. }
                    | mires_jir_ssa::repr::SoaVecAction::Reserve { vec, .. } => {
                        seeds.push(vec);
                        continue;
                    }
                    _ => {}
                }
                soa.action.for_each_use(|a| {
                    let ty = func.values[a].ty;
                    let is_vec_or_ref = is_vec_el(ty)
                        || matches!(
                            interns.types.get(interns.types.peeled(ty)).map(|d| &d.kind),
                            Some(
                                TypeKind::Reference { pointee, .. }
                                | TypeKind::RawPointer { pointee, .. },
                            ) if is_vec_el(*pointee)
                        );
                    if is_vec_or_ref {
                        seeds.push(a);
                    }
                });
                continue;
            }
            if let OpKind::Call { args, semantic, .. } = &op.kind {
                if matches!(
                    semantic,
                    CallSemantic::Standard(
                        StandardOperation::NativeVecPush | StandardOperation::NativeVecReserve,
                    )
                ) {
                    if let Some(&a0) = args.first() {
                        seeds.push(a0);
                    }
                    continue;
                }
                for &a in args {
                    let ty = func.values[a].ty;
                    let is_vec_or_ref = is_vec_el(ty)
                        || matches!(
                            interns.types.get(interns.types.peeled(ty)).map(|d| &d.kind),
                            Some(
                                TypeKind::Reference { pointee, .. }
                                | TypeKind::RawPointer { pointee, .. },
                            ) if is_vec_el(*pointee)
                        );
                    if is_vec_or_ref {
                        seeds.push(a);
                    }
                }
            }
        }
    }
    if let Some(found) = find_vec_from_seed_vals(func, interns, heap, du, &cfg.doms, seeds, header)
    {
        return Some(found);
    }
    if let Some((accum_val, accum_ty, AccumKind::NativeVecElement)) =
        detect_inline_loop_accum_any(func, interns, heap, cfg, header, loop_blocks)
    {
        return Some((NestedVecSrc::Value(accum_val), accum_ty));
    }

    // 3. Fallback for pre-loop `Vec<Element>` values or cells whose `&mut` borrow was captured by
    //    an iterator/closure before entering `header` (e.g. inlined `for_each`).
    find_inline_loop_vec_by_alias(func, interns, heap, cfg, du, region)
}

fn find_inline_loop_vec_by_alias(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    cfg: &Cfg,
    du: &DefsAndUses,
    region: InlineLoopRegion<'_>,
) -> Option<(NestedVecSrc, TypeId)> {
    let InlineLoopRegion {
        header,
        loop_blocks,
        exit_bb,
    } = region;
    let empty = BTreeSet::new();
    let is_vec_el = |ty: TypeId| {
        matches!(
            eq_class_of_with_rcfree(interns, heap, &empty, ty),
            EqClass::NativeVec(elem_ty) if is_host_handle_like(&interns.types, elem_ty)
        )
    };
    let is_post_loop_non_drop_use = |ubi: RBlockId, uoi: usize| -> bool {
        !loop_blocks.contains(&ubi)
            && cfg.doms.is_reachable(ubi)
            && cfg.doms.dominates(exit_bb, ubi)
            && !matches!(
                func.blocks[ubi].op(uoi).map(|o| &o.kind),
                Some(OpKind::Drop { .. })
            )
    };

    let mut val_cand: Option<(NestedVecSrc, TypeId)> = None;
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bi)
            || (loop_blocks.contains(&bi) && bi != header)
            || !cfg.doms.dominates(bi, exit_bb)
        {
            continue;
        }
        let defined_vals = blk
            .params
            .iter()
            .copied()
            .chain(blk.all_ops().filter_map(|op| op.result));
        for v in defined_vals {
            let ty = func.values[v].ty;
            if !is_vec_el(ty) {
                continue;
            }
            let used_post_loop = du.uses[v]
                .iter()
                .any(|&(ub, uo)| is_post_loop_non_drop_use(ub, uo));
            if used_post_loop && any_alias_used_in_loop(func, cfg, du, loop_blocks, vec![v]) {
                if val_cand.is_some() {
                    return None;
                }
                val_cand = Some((NestedVecSrc::Value(v), ty));
            }
        }
    }
    if val_cand.is_some() {
        return val_cand;
    }

    let mut cell_cand: Option<(NestedVecSrc, TypeId)> = None;
    for (cid, cdesc) in func.cells.iter_enumerated() {
        if !is_vec_el(cdesc.ty) {
            continue;
        }
        let mut init_pre_loop = false;
        let mut used_in_loop = false;
        let mut read_post_loop = false;
        let mut pre_loop_borrows: Vec<ValueId> = Vec::new();
        for (bi, blk) in func.blocks.iter_enumerated() {
            if !cfg.doms.is_reachable(bi) {
                continue;
            }
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, .. } if *cell == cid => {
                        if !loop_blocks.contains(&bi) && cfg.doms.dominates(bi, header) {
                            init_pre_loop = true;
                        }
                        if loop_blocks.contains(&bi) {
                            used_in_loop = true;
                        }
                    }
                    OpKind::CellLoad(cell)
                    | OpKind::BorrowView {
                        root: Root::Cell(cell),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        ..
                    } if *cell == cid => {
                        if loop_blocks.contains(&bi) {
                            used_in_loop = true;
                        } else if cfg.doms.dominates(exit_bb, bi) {
                            read_post_loop = true;
                        } else if cfg.doms.dominates(bi, header) {
                            if let Some(res) = op.result {
                                pre_loop_borrows.push(res);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if init_pre_loop
            && read_post_loop
            && (used_in_loop
                || any_alias_used_in_loop(func, cfg, du, loop_blocks, pre_loop_borrows))
        {
            if cell_cand.is_some() {
                return None;
            }
            cell_cand = Some((NestedVecSrc::Cell(cid), cdesc.ty));
        }
    }
    cell_cand
}

fn any_alias_used_in_loop(
    func: &Func,
    cfg: &Cfg,
    du: &DefsAndUses,
    loop_blocks: &BTreeSet<RBlockId>,
    seeds: Vec<ValueId>,
) -> bool {
    let mut seen: BTreeSet<ValueId> = seeds.iter().copied().collect();
    let mut work = seeds;
    while let Some(cur) = work.pop() {
        for &(ub, uo) in &du.uses[cur] {
            if loop_blocks.contains(&ub) {
                return true;
            }
            if let Some(op) = func.blocks[ub].op(uo) {
                if matches!(
                    &op.kind,
                    OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::Aggregate { .. }
                        | OpKind::Field { .. }
                        | OpKind::Cast { .. }
                ) {
                    if let Some(res) = op.result {
                        if seen.len() < 64 && seen.insert(res) {
                            work.push(res);
                        }
                    }
                }
            }
        }
        if du.term_uses[cur] {
            for (bi, blk) in func.blocks.iter_enumerated() {
                if !cfg.doms.is_reachable(bi) {
                    continue;
                }
                let mut hit_loop = false;
                blk.term.for_each_target(|t| {
                    if !t.args.contains(&cur) {
                        return;
                    }
                    if loop_blocks.contains(&t.block) {
                        hit_loop = true;
                        return;
                    }
                    for (pos, &a) in t.args.iter().enumerate() {
                        if a == cur {
                            if let Some(&p) = func.blocks[t.block].params.get(pos) {
                                if seen.len() < 64 && seen.insert(p) {
                                    work.push(p);
                                }
                            }
                        }
                    }
                });
                if hit_loop {
                    return true;
                }
            }
        }
    }
    false
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared post-region read-only verifier for CalleeCall and InlineLoop vec_src"
)]
fn verify_vec_src_readonly_in_post(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    post_blocks: &BTreeSet<RBlockId>,
    entry_split: Option<(RBlockId, usize, bool)>,
    exit_bb: Option<RBlockId>,
    vec_src: NestedVecSrc,
) -> bool {
    let committed_rcfree = &facts.committed_rcfree;
    let is_post_loc = |b: RBlockId, o: usize| {
        if let Some((sb, so, _)) = entry_split {
            if b == sb {
                return o > so;
            }
        }
        post_blocks.contains(&b)
    };
    let mut saw_post_use = false;
    let mut alias_work: Vec<ValueId> = Vec::new();
    match vec_src {
        NestedVecSrc::Value(v) | NestedVecSrc::RefDeref(v) => {
            alias_work.push(v);
        }
        NestedVecSrc::ExitParam(pos) => {
            let Some(eb) = exit_bb else {
                return false;
            };
            let Some(&ep) = func.blocks[eb].params.get(pos) else {
                return false;
            };
            alias_work.push(ep);
        }
        NestedVecSrc::Cell(c) => {
            for &(ub, uo) in &mut_info.cell_uses[c] {
                if !is_post_loc(ub, uo) {
                    continue;
                }
                let Some(op) = func.blocks[ub].op(uo) else {
                    return false;
                };
                match &op.kind {
                    OpKind::CellLoad(cc) if *cc == c => {
                        saw_post_use = true;
                        if let Some(res) = op.result {
                            alias_work.push(res);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cc),
                        mutable: false,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cc),
                        mutable: false,
                        ..
                    } if *cc == c => {
                        saw_post_use = true;
                        if let Some(res) = op.result {
                            alias_work.push(res);
                        }
                    }
                    OpKind::Drop { .. } => {}
                    _ => return false,
                }
            }
        }
    }

    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    while let Some(v) = alias_work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if seen.len() > 64 {
            return false;
        }
        if mut_info.val_mut_locs[v]
            .iter()
            .any(|&(mb, mo)| is_post_loc(mb, mo))
        {
            return false;
        }
        for &(ub, uo) in &du.uses[v] {
            if !is_post_loc(ub, uo) {
                continue;
            }
            let Some(op) = func.blocks[ub].op(uo) else {
                return false;
            };
            if matches!(op.kind, OpKind::Drop { .. }) {
                continue;
            }
            saw_post_use = true;
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    if let Some(res) = op.result {
                        alias_work.push(res);
                    }
                }
                OpKind::Field { .. } | OpKind::Deref(_) => {
                    if let Some(res) = op.result {
                        let res_cls = eq_class_of_with_rcfree(
                            interns,
                            heap,
                            committed_rcfree,
                            func.values[res].ty,
                        );
                        if matches!(
                            res_cls,
                            EqClass::NativeString
                                | EqClass::NativeVec(_)
                                | EqClass::Structural
                                | EqClass::Opaque
                        ) {
                            alias_work.push(res);
                        }
                    }
                }
                OpKind::BorrowView { mutable: false, .. }
                | OpKind::RawView { mutable: false, .. }
                | OpKind::SliceView { .. } => {
                    if let Some(res) = op.result {
                        alias_work.push(res);
                    }
                }
                OpKind::Aggregate { .. } => {
                    if let Some(res) = op.result {
                        alias_work.push(res);
                    }
                }
                OpKind::Call { args, .. } => {
                    let intrinsic = call_host_intrinsic(op, interns);
                    let is_direct_js_alias = matches!(
                        intrinsic,
                        Some(
                            HostIntrinsic::VecArr
                                | HostIntrinsic::RawToJs
                                | HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::ObjLit
                                | HostIntrinsic::ArrLit
                        )
                    );
                    let is_elem_ctor =
                        is_react_element_ctor_call(op, interns, &facts.element_ctors);
                    let is_non_receiver_prop_val = matches!(
                        intrinsic,
                        Some(HostIntrinsic::PropSet | HostIntrinsic::SlotSet)
                    ) && args.first() != Some(&v);
                    let is_jsx_ctor = is_jsx_element_creation_call(op, interns);
                    let is_safe_call = is_direct_js_alias
                        || is_elem_ctor
                        || is_non_receiver_prop_val
                        || is_jsx_ctor;
                    if !is_safe_call {
                        return false;
                    }
                    if is_direct_js_alias || is_elem_ctor || is_jsx_ctor {
                        if let Some(res) = op.result {
                            alias_work.push(res);
                        }
                    } else if is_non_receiver_prop_val {
                        if let Some(&recv) = args.first() {
                            alias_work.push(recv);
                        }
                    }
                }
                _ => return false,
            }
        }
        if du.term_uses[v] {
            let mut visit_term = |pb: RBlockId| {
                func.blocks[pb].term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            saw_post_use = true;
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                alias_work.push(param);
                            }
                        }
                    }
                });
            };
            if let Some((sb, _, false)) = entry_split {
                visit_term(sb);
            }
            for &pb in post_blocks {
                visit_term(pb);
            }
        }
    }

    saw_post_use
}

/// Verifies that an indirect/mutable-wrapper `extra_dep` (`NativeString`, `NativeVec`, or
/// `Structural`) stored by JS reference into `slot_box[3 + j]` is never mutated in place through
/// `Copy`/`Move`/`Field`/`Aggregate` aliases or by-value calls in the post-call / post-loop
/// region (or inside `loop_blocks` when present).
#[expect(
    clippy::too_many_arguments,
    reason = "shared read-only post-region verifier for CalleeCall and InlineLoop extra deps"
)]
fn verify_indirect_dep_readonly_in_post(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    post_blocks: &BTreeSet<RBlockId>,
    loop_blocks: Option<&BTreeSet<RBlockId>>,
    entry_split: Option<(RBlockId, usize, bool)>,
    root_val: ValueId,
) -> bool {
    let committed_rcfree = &facts.committed_rcfree;
    let is_post_loc = |b: RBlockId, o: usize| {
        if let Some((sb, so, _)) = entry_split {
            if b == sb {
                return o > so;
            }
        }
        post_blocks.contains(&b)
    };
    let is_forbidden_mut = |b: RBlockId, o: usize| {
        if loop_blocks.is_some_and(|lb| lb.contains(&b)) {
            return true;
        }
        if let Some((sb, so, _)) = entry_split {
            if b == sb && o >= so {
                return true;
            }
        }
        post_blocks.contains(&b)
    };

    let mut alias_work: Vec<ValueId> = vec![root_val];
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    while let Some(v) = alias_work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if seen.len() > 64 {
            return false;
        }
        if mut_info.mutable_box.vals[v]
            || mut_info.val_mut_locs[v]
                .iter()
                .any(|&(mb, mo)| is_forbidden_mut(mb, mo))
        {
            return false;
        }
        for &(ub, uo) in &du.uses[v] {
            if !is_post_loc(ub, uo) {
                continue;
            }
            let Some(op) = func.blocks[ub].op(uo) else {
                return false;
            };
            if matches!(op.kind, OpKind::Drop { .. }) {
                continue;
            }
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    if let Some(res) = op.result {
                        alias_work.push(res);
                    }
                }
                OpKind::Aggregate { .. } => {
                    if let Some(res) = op.result {
                        alias_work.push(res);
                    }
                }
                OpKind::Field { .. } | OpKind::Deref(_) => {
                    if let Some(res) = op.result {
                        let res_cls = eq_class_of_with_rcfree(
                            interns,
                            heap,
                            committed_rcfree,
                            func.values[res].ty,
                        );
                        if matches!(
                            res_cls,
                            EqClass::NativeString
                                | EqClass::NativeVec(_)
                                | EqClass::Structural
                                | EqClass::Opaque
                        ) {
                            alias_work.push(res);
                        }
                    }
                }
                OpKind::Discriminant(_) => {}
                OpKind::BorrowView { mutable: false, .. }
                | OpKind::RawView { mutable: false, .. }
                | OpKind::SliceView { .. } => {
                    if let Some(res) = op.result {
                        alias_work.push(res);
                    }
                }
                OpKind::Call { args, .. } => {
                    let intrinsic = call_host_intrinsic(op, interns);
                    let is_direct_js_alias = matches!(
                        intrinsic,
                        Some(
                            HostIntrinsic::VecArr
                                | HostIntrinsic::RawToJs
                                | HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::ObjLit
                                | HostIntrinsic::ArrLit
                        )
                    );
                    let is_elem_ctor =
                        is_react_element_ctor_call(op, interns, &facts.element_ctors);
                    let is_non_receiver_prop_val = matches!(
                        intrinsic,
                        Some(HostIntrinsic::PropSet | HostIntrinsic::SlotSet)
                    ) && args.first() != Some(&v);
                    let is_jsx_ctor = is_jsx_element_creation_call(op, interns);
                    let is_safe_call = is_direct_js_alias
                        || is_elem_ctor
                        || is_non_receiver_prop_val
                        || is_jsx_ctor
                        || decode_extern_desc(op, interns)
                            .is_some_and(|d| is_read_only_extern_desc(&d));
                    if !is_safe_call {
                        return false;
                    }
                    if is_direct_js_alias || is_elem_ctor || is_jsx_ctor {
                        if let Some(res) = op.result {
                            alias_work.push(res);
                        }
                    } else if is_non_receiver_prop_val {
                        if let Some(&recv) = args.first() {
                            alias_work.push(recv);
                        }
                    }
                }
                _ => return false,
            }
        }
        if du.term_uses[v] {
            let mut visit_term = |pb: RBlockId| {
                func.blocks[pb].term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                alias_work.push(param);
                            }
                        }
                    }
                });
            };
            if let Some((sb, _, false)) = entry_split {
                visit_term(sb);
            }
            for &pb in post_blocks {
                visit_term(pb);
            }
        }
    }

    true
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
    find_vec_from_seed_vals(func, interns, heap, du, doms, args.clone(), lc_bi)
}

fn find_vec_from_seed_vals(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    du: &DefsAndUses,
    doms: &Dominators,
    mut work: Vec<ValueId>,
    dom_target: RBlockId,
) -> Option<(NestedVecSrc, TypeId)> {
    let is_vec_el = |ty: TypeId| {
        let empty = BTreeSet::new();
        matches!(
            eq_class_of_with_rcfree(interns, heap, &empty, ty),
            EqClass::NativeVec(elem_ty) if is_host_handle_like(&interns.types, elem_ty)
        )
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

    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut found_ref: Option<(ValueId, TypeId)> = None;
    while let Some(v) = work.pop() {
        if !seen.insert(v) || seen.len() > 256 {
            continue;
        }
        let v_ty = func.values[v].ty;
        if is_vec_el(v_ty) {
            let def_doms = du.defs[v]
                .map(|(db, _)| db)
                .or_else(|| param_loc.get(&v).map(|&(pb, _)| pb))
                .is_some_and(|db| doms.dominates(db, dom_target));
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
                        .is_some_and(|db| doms.dominates(db, dom_target));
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
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } | OpKind::Deref(s) => {
                work.push(*s);
            }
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
    let mut cell_mut_locs: IndexVec<CellId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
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
                        cell_mut_locs[*cell].push((b_idx, o_idx));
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
            for &loc in locs {
                if !cell_mut_locs[c].contains(&loc) {
                    cell_mut_locs[c].push(loc);
                }
            }
        }
    }

    let mutable_box =
        MutableBoxAnalysis::compute(func, interns, env.items, &env.facts.mutable_box, true);

    FuncMutInfo {
        cell_stores,
        cell_uses,
        cell_drop_locs,
        cell_mutated_in_place,
        cell_mut_locs,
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
            // Verify `res` is used inside `loop_blocks`, used outside `loop_blocks` in a block
            // dominated by `header` (post-loop), and NEVER mutated in place after the loop exits
            // (e.g. `lis.reverse()`, `lis.sort()`, `lis.push(...)`).
            let used_in_loop = du.uses[res]
                .iter()
                .any(|&(ub, _)| loop_blocks.contains(&ub));
            let used_post_loop = du.uses[res].iter().any(|&(ub, _)| {
                !loop_blocks.contains(&ub)
                    && cfg.doms.is_reachable(ub)
                    && cfg.doms.dominates(header, ub)
            });
            if used_in_loop
                && used_post_loop
                && inline_loop_accum_post_loop_readonly(
                    func,
                    interns,
                    cfg,
                    &du,
                    header,
                    loop_blocks,
                    res,
                )
            {
                if candidate.is_some() {
                    return None; // ambiguous
                }
                candidate = Some((res, ty, ak));
            }
        }
    }
    candidate
}

/// Ensures an inline-loop accumulator `res` (`JsArray` or `Vec<Element>`) is never mutated in
/// place after `loop_blocks` exit (e.g. `lis.reverse()`, `lis.sort()`, `lis.push(...)`), because
/// inline-loop retention returns the cached array reference directly and an in-place post-loop
/// mutation would both corrupt the cached array and make downstream `===` dep checks miss the
/// reorder.
fn inline_loop_accum_post_loop_readonly(
    func: &Func,
    interns: &Interns,
    cfg: &Cfg,
    du: &DefsAndUses,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    root: ValueId,
) -> bool {
    let mut visited_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut visited_cells: BTreeSet<crate::jir::repr::CellId> = BTreeSet::new();
    let mut val_work: Vec<ValueId> = vec![root];
    visited_vals.insert(root);

    let is_post_loop = |bb: RBlockId| -> bool {
        !loop_blocks.contains(&bb)
            && cfg.doms.is_reachable(bb)
            && !(cfg.doms.dominates(bb, header) && bb != header)
    };

    while let Some(cur) = val_work.pop() {
        for &(ub, uo) in &du.uses[cur] {
            let Some(op) = func.blocks[ub].op(uo) else {
                continue;
            };
            // Track any cell into which `cur` is stored (pre-loop, in-loop, or a single post-loop
            // binding/return store) so post-loop mutations through that cell (`lis.reverse()` via
            // `BorrowView(Cell(c), mutable: true)`) are caught while clean post-loop returns/bindings
            // through a cell stay allowed.
            if let OpKind::CellStore { cell, v } = op.kind {
                if v == cur {
                    let allowed_post_store = is_post_loop(ub).then_some((ub, uo));
                    if !visited_cells.insert(cell) {
                        if allowed_post_store.is_some() {
                            return false;
                        }
                        continue;
                    }
                    for (cbi, blk) in func.blocks.iter_enumerated() {
                        if !is_post_loop(cbi) {
                            continue;
                        }
                        for (coi, cop) in blk.all_ops().enumerate() {
                            match &cop.kind {
                                OpKind::CellLoad(c) if *c == cell => {
                                    if let Some(r) = cop.result {
                                        if visited_vals.insert(r) {
                                            val_work.push(r);
                                        }
                                    }
                                }
                                OpKind::BorrowView {
                                    root: crate::jir::repr::Root::Cell(c),
                                    mutable: false,
                                    ..
                                } if *c == cell => {
                                    if let Some(r) = cop.result {
                                        if visited_vals.insert(r) {
                                            val_work.push(r);
                                        }
                                    }
                                }
                                OpKind::CellStore { cell: c, .. } if *c == cell => {
                                    if allowed_post_store != Some((cbi, coi)) {
                                        return false;
                                    }
                                }
                                OpKind::BorrowView {
                                    root: crate::jir::repr::Root::Cell(c),
                                    mutable: true,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: crate::jir::repr::Root::Cell(c),
                                    ..
                                } if *c == cell => {
                                    return false;
                                }
                                OpKind::Drop {
                                    root: crate::jir::repr::Root::Cell(c),
                                    ..
                                } if *c == cell => {}
                                _ => {}
                            }
                        }
                    }
                }
                continue;
            }
            if !is_post_loop(ub) {
                continue;
            }
            match &op.kind {
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Field { .. }
                | OpKind::Cast {
                    kind: crate::jir::semantic::CastKind::Subtype,
                    ..
                }
                | OpKind::BorrowView { mutable: false, .. } => {
                    if let Some(r) = op.result {
                        if visited_vals.insert(r) {
                            val_work.push(r);
                        }
                    }
                }
                OpKind::Drop { .. } => {}
                OpKind::Call { semantic, args, .. } => {
                    if let Some(hi) = call_host_intrinsic(op, interns) {
                        match hi {
                            HostIntrinsic::VecArr
                            | HostIntrinsic::Erase
                            | HostIntrinsic::OpaqueToJs
                            | HostIntrinsic::RawToJs
                            | HostIntrinsic::Read => {
                                if let Some(r) = op.result {
                                    if visited_vals.insert(r) {
                                        val_work.push(r);
                                    }
                                }
                            }
                            HostIntrinsic::ArrLit
                            | HostIntrinsic::ObjLit
                            | HostIntrinsic::IsNull
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::StrictEq => {}
                            HostIntrinsic::PropSet | HostIntrinsic::SlotSet => {
                                // Storing `cur` as the property/slot value (e.g. `props.children = cur`)
                                // is read-only; mutating `cur` itself as receiver (`args[0]`) is not.
                                if args.first() == Some(&cur) {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    } else if matches!(
                        semantic,
                        CallSemantic::Standard(
                            crate::jir::semantic::StandardOperation::VecLen
                                | crate::jir::semantic::StandardOperation::VecIsEmpty
                                | crate::jir::semantic::StandardOperation::VecAsSlice
                                | crate::jir::semantic::StandardOperation::NativeVecAsSlice
                        )
                    ) {
                        if let Some(r) = op.result {
                            if visited_vals.insert(r) {
                                val_work.push(r);
                            }
                        }
                    } else if super::super::common::decode_extern_desc(op, interns).is_some_and(
                        |d| matches!(d.name.as_str(), "jsx" | "jsxs" | "jsxDEV" | "createElement"),
                    ) {
                        // Passing the array to React JSX construction is read-only.
                    } else {
                        return false;
                    }
                }
                OpKind::NativeVec(nv)
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::Len { .. }
                            | mires_jir_ssa::repr::NativeVecAction::IsEmpty { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                    ) =>
                {
                    if let Some(r) = op.result {
                        if visited_vals.insert(r) {
                            val_work.push(r);
                        }
                    }
                }
                OpKind::SoaVec(soa)
                    if matches!(
                        soa.action,
                        mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                    ) =>
                {
                    if let Some(r) = op.result {
                        if visited_vals.insert(r) {
                            val_work.push(r);
                        }
                    }
                }
                _ => return false,
            }
        }
    }
    true
}
