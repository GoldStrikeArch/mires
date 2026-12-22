//! Phase 4: PreAbi JIR-R rewriting for Direct-DOM island hooks, internal DOM child tagging,
//! and root dispatch call-site specialization.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{Descriptor, JsOp, MemberRoot, ReturnKind, Slot};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::jir::semantic::{CallSemantic, ConstTree, HostPayload, ItemId};

use crate::item::{JsName, LinkItem};
use crate::jir::interns::{BytesId, Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    BlockTarget, Carrier, Decision, Func, InvokeOp, Op, OpKind, PreAbi, RBlockId, RCallee, RTerm,
    ValueId, VerifiedFunc,
};
use crate::opt::tx::{
    try_rewrite_func_with_interns, try_run_plan_with_interns, Evidence, TxOutcome,
};

use super::super::common::{decode_extern_desc, host_marker_op, synthetic_def};
use super::super::eq_synth::{
    emit_branch_bool, emit_prop_get_str, ensure_synth_interns, push_empty_block, SynthIds,
};
use super::ir_util::{add_item_ref, ensure_entry_rt_val, supported_hook_method};
use super::{
    DirectBodyCall, FuncTable, IslandMode, IslandRuntime, RegisteredComponentSite, RootCallSite,
    ACTIVE_CTRL_PROP, DOM_CHILD_PROP,
};

pub(super) enum HookRewriteResult {
    Unchanged,
    Committed,
    RolledBack,
}

pub(super) enum StagedHookRewrite {
    Unchanged,
    Staged(Box<(VerifiedFunc<PreAbi>, Interns)>),
    RolledBack,
}

pub(super) fn rewrite_hooks_in_func(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut FuncTable,
    fn_name: &JsName,
    runtime: &IslandRuntime,
) -> HookRewriteResult {
    match stage_hook_rewrite_in_func(table, funcs, fn_name, runtime, false) {
        StagedHookRewrite::Unchanged => HookRewriteResult::Unchanged,
        StagedHookRewrite::Staged(staged) => {
            let (updated, next_interns) = *staged;
            commit_hook_rewrite(table, funcs, fn_name, runtime, updated, next_interns);
            HookRewriteResult::Committed
        }
        StagedHookRewrite::RolledBack => HookRewriteResult::RolledBack,
    }
}

pub(super) fn commit_hook_rewrite(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut FuncTable,
    fn_name: &JsName,
    runtime: &IslandRuntime,
    updated: VerifiedFunc<PreAbi>,
    next_interns: Interns,
) {
    if let Some(item) = table.get_mut(fn_name) {
        item.jir.use_interns(next_interns);
        add_item_ref(item, &runtime.rt_name);
    }
    if let Some(Ok(func_mut)) = funcs.get_mut(fn_name) {
        *func_mut = updated;
    }
}

pub(super) fn stage_hook_rewrite_in_func(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    fn_name: &JsName,
    runtime: &IslandRuntime,
    direct: bool,
) -> StagedHookRewrite {
    let Some(orig_interns) = table.get(fn_name).and_then(|it| it.jir.interns()) else {
        return StagedHookRewrite::Unchanged;
    };
    let Some(Ok(func)) = funcs.get(fn_name) else {
        return StagedHookRewrite::Unchanged;
    };

    let has_any_hook = func.blocks.iter().any(|blk| {
        blk.all_ops()
            .any(|op| supported_hook_method(op, orig_interns).is_some())
    });
    if !has_any_hook {
        return StagedHookRewrite::Unchanged;
    }

    let mut next_interns = orig_interns.clone();
    let ids = ensure_synth_interns(&mut next_interns);
    let s_rt_name = next_interns.intern_str(runtime.rt_name.as_str());
    let guard_ids = if direct {
        None
    } else {
        Some((
            next_interns.intern_str(HostIntrinsic::Truthy.section_name()),
            next_interns.intern_str(ACTIVE_CTRL_PROP),
        ))
    };

    // Pre-intern encoded `JsOp::Method` descriptors for every supported hook call in `func`.
    let mut method_bytes: BTreeMap<(RBlockId, usize), BytesId> = BTreeMap::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.plain_ops.iter().enumerate() {
            if let Some(method_name) = supported_hook_method(op, orig_interns) {
                let bytes_id = intern_rt_method_desc(&mut next_interns, op, method_name);
                method_bytes.insert((bi, oi), bytes_id);
            }
        }
        if let Some(inv) = blk.invoke_op() {
            if let Some(method_name) = supported_hook_method(inv.as_op(), orig_interns) {
                let bytes_id = intern_rt_method_desc(&mut next_interns, inv.as_op(), method_name);
                method_bytes.insert((bi, blk.plain_ops.len()), bytes_id);
            }
        }
    }

    let outcome = try_run_plan_with_interns(
        func,
        &next_interns,
        |_| Decision::Rewrite(method_bytes),
        |candidate, method_bytes| {
            apply_hook_rewrites(
                candidate,
                &ids,
                runtime.rt_item,
                s_rt_name,
                guard_ids,
                &method_bytes,
            );
            (
                (),
                Evidence::StructuralOnly(
                    "React island hook dispatch rewrite; structural SSA transformation",
                ),
            )
        },
    );

    match outcome {
        TxOutcome::Committed { func: updated, .. } => {
            StagedHookRewrite::Staged(Box::new((updated, next_interns)))
        }
        TxOutcome::Unchanged => StagedHookRewrite::Unchanged,
        TxOutcome::InvalidIr(_) | TxOutcome::WitnessRejected => StagedHookRewrite::RolledBack,
    }
}

fn intern_rt_method_desc(interns: &mut Interns, orig_op: &Op, method_name: &str) -> BytesId {
    let mut slots = BTreeMap::new();
    if let Some(orig_desc) = decode_extern_desc(orig_op, interns) {
        for (slot, facts) in orig_desc.slots {
            let shifted = match slot {
                Slot::Parameter(idx) => Slot::Parameter(idx + 1),
                Slot::Result => Slot::Result,
            };
            slots.insert(shifted, facts);
        }
    }
    let encoded = Descriptor {
        op: JsOp::Method {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: method_name.to_owned(),
        slots,
    }
    .encode();
    let body = encoded
        .strip_prefix(mires_marker_abi::descriptor::PREFIX)
        .expect("encoded descriptor starts with prefix");
    interns.intern_bytes(body.as_bytes())
}

struct HookGuardCtx<'a> {
    rt_val: ValueId,
    ids: &'a SynthIds,
    s_truthy: StrId,
    s_a: StrId,
}

fn apply_hook_rewrites(
    candidate: &mut Func,
    ids: &SynthIds,
    rt_item: ItemId,
    s_rt_name: StrId,
    guard_ids: Option<(StrId, StrId)>,
    method_bytes: &BTreeMap<(RBlockId, usize), BytesId>,
) {
    let orig_plain_lens: Vec<usize> = candidate.blocks.iter().map(|b| b.plain_ops.len()).collect();

    // Prepend `rt_val = dom_island_rt()` at index 0 of `RBlockId(0)` so it dominates every
    // reachable block, shifting entry block op indices by +1.
    let (rt_val, _) = ensure_entry_rt_val(candidate, ids, rt_item, s_rt_name, None);
    let guard_ctx = guard_ids.map(|(s_truthy, s_a)| HookGuardCtx {
        rt_val,
        ids,
        s_truthy,
        s_a,
    });

    for (bi_idx, &orig_len) in orig_plain_lens.iter().enumerate() {
        let bi = RBlockId(bi_idx as u32);
        let entry_shift = usize::from(bi == RBlockId(0));

        // 1. Rewrite `RTerm::Invoke` hook call first so earlier plain_ops indices stay intact.
        if let Some(&bytes_id) = method_bytes.get(&(bi, orig_len)) {
            if let Some(ref guard) = guard_ctx {
                split_invoke_hook_call(candidate, bi, bytes_id, guard);
            } else {
                replace_invoke_hook_call_direct(candidate, bi, rt_val, bytes_id, ids);
            }
        }

        // 2. Rewrite plain hook calls in descending index order so earlier indices never shift.
        for orig_oi in (0..orig_len).rev() {
            let Some(&bytes_id) = method_bytes.get(&(bi, orig_oi)) else {
                continue;
            };
            let cur_oi = orig_oi + entry_shift;
            if let Some(ref guard) = guard_ctx {
                split_plain_hook_call(candidate, bi, cur_oi, bytes_id, guard);
            } else {
                let island_op = {
                    let orig_op = &candidate.blocks[bi].plain_ops[cur_oi];
                    build_island_method_op(orig_op, rt_val, bytes_id, orig_op.result, ids)
                };
                candidate.blocks[bi].plain_ops[cur_oi] = island_op;
            }
        }
    }
}

fn replace_invoke_hook_call_direct(
    candidate: &mut Func,
    bi: RBlockId,
    rt_val: ValueId,
    method_bytes_id: BytesId,
    ids: &SynthIds,
) {
    let old_term = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
    let RTerm::Invoke {
        op: orig_invoke,
        normal,
        unwind,
    } = old_term
    else {
        candidate.blocks[bi].term = old_term;
        return;
    };
    let orig_op = orig_invoke.into_op();
    let island_op = build_island_method_op(&orig_op, rt_val, method_bytes_id, orig_op.result, ids);
    candidate.blocks[bi].term = RTerm::Invoke {
        op: Box::new(InvokeOp::try_from_op(island_op).expect("invariant: call op is throwing")),
        normal,
        unwind,
    };
}

fn split_invoke_hook_call(
    candidate: &mut Func,
    bi: RBlockId,
    method_bytes_id: BytesId,
    guard: &HookGuardCtx<'_>,
) {
    let old_term = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
    let RTerm::Invoke {
        op: orig_invoke,
        normal: orig_normal,
        unwind: orig_unwind,
    } = old_term
    else {
        candidate.blocks[bi].term = old_term;
        return;
    };

    let orig_op = orig_invoke.into_op();
    let origin = orig_op.origin;
    let orig_res = orig_op.result;

    let (res_island, res_vdom) = alloc_branch_results(candidate, orig_res, origin);
    let island_op = build_island_method_op(
        &orig_op,
        guard.rt_val,
        method_bytes_id,
        res_island,
        guard.ids,
    );
    let mut vdom_op = orig_op;
    vdom_op.result = res_vdom;

    let island_bb = push_empty_block(candidate);
    let island_norm_bb = push_empty_block(candidate);
    let vdom_bb = push_empty_block(candidate);
    let vdom_norm_bb = push_empty_block(candidate);
    let cont_bb = push_empty_block(candidate);

    if let Some(r) = orig_res {
        candidate.blocks[cont_bb].params.push(r);
    }
    candidate.blocks[cont_bb].term = RTerm::Goto(orig_normal);

    candidate.blocks[island_bb].term = RTerm::Invoke {
        op: Box::new(InvokeOp::try_from_op(island_op).expect("invariant: call op is throwing")),
        normal: BlockTarget {
            block: island_norm_bb,
            args: Vec::new(),
        },
        unwind: orig_unwind.clone(),
    };
    candidate.blocks[island_norm_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: res_island.into_iter().collect(),
    });

    candidate.blocks[vdom_bb].term = RTerm::Invoke {
        op: Box::new(InvokeOp::try_from_op(vdom_op).expect("invariant: call op is throwing")),
        normal: BlockTarget {
            block: vdom_norm_bb,
            args: Vec::new(),
        },
        unwind: orig_unwind,
    };
    candidate.blocks[vdom_norm_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: res_vdom.into_iter().collect(),
    });

    emit_active_island_branch(candidate, bi, island_bb, vdom_bb, guard, origin);
}

fn split_plain_hook_call(
    candidate: &mut Func,
    bi: RBlockId,
    oi: usize,
    method_bytes_id: BytesId,
    guard: &HookGuardCtx<'_>,
) {
    let tail_ops = candidate.blocks[bi].plain_ops.split_off(oi + 1);
    let orig_op = candidate.blocks[bi]
        .plain_ops
        .pop()
        .expect("invariant: split index exists");
    let old_term = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);

    let origin = orig_op.origin;
    let orig_res = orig_op.result;

    let (res_island, res_vdom) = alloc_branch_results(candidate, orig_res, origin);
    let island_op = build_island_method_op(
        &orig_op,
        guard.rt_val,
        method_bytes_id,
        res_island,
        guard.ids,
    );
    let mut vdom_op = orig_op;
    vdom_op.result = res_vdom;

    let island_bb = push_empty_block(candidate);
    let vdom_bb = push_empty_block(candidate);
    let cont_bb = push_empty_block(candidate);

    if let Some(r) = orig_res {
        candidate.blocks[cont_bb].params.push(r);
    }
    candidate.blocks[cont_bb].plain_ops = tail_ops;
    candidate.blocks[cont_bb].term = old_term;

    candidate.blocks[island_bb].plain_ops.push(island_op);
    candidate.blocks[island_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: res_island.into_iter().collect(),
    });

    candidate.blocks[vdom_bb].plain_ops.push(vdom_op);
    candidate.blocks[vdom_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: res_vdom.into_iter().collect(),
    });

    emit_active_island_branch(candidate, bi, island_bb, vdom_bb, guard, origin);
}

fn alloc_branch_results(
    candidate: &mut Func,
    orig_res: Option<ValueId>,
    origin: OriginId,
) -> (Option<ValueId>, Option<ValueId>) {
    let Some(r) = orig_res else {
        return (None, None);
    };
    let ty = candidate.values[r].ty;
    let carrier = candidate.values[r].carrier;
    let r_island = candidate.push_value(ty, carrier, origin);
    let r_vdom = candidate.push_value(ty, carrier, origin);
    (Some(r_island), Some(r_vdom))
}

fn build_island_method_op(
    orig_op: &Op,
    rt_val: ValueId,
    method_bytes_id: BytesId,
    res_island: Option<ValueId>,
    ids: &SynthIds,
) -> Op {
    let OpKind::Call { args, .. } = &orig_op.kind else {
        unreachable!("invariant: supported hook op is OpKind::Call");
    };
    let mut island_args = Vec::with_capacity(args.len() + 1);
    island_args.push(rt_val);
    island_args.extend_from_slice(args);
    Op {
        result: res_island,
        origin: orig_op.origin,
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: synthetic_def(201),
                    instantiation: 0,
                },
                link_name: ids.base.s_memo_synth,
            },
            args: island_args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(method_bytes_id)),
        },
    }
}

fn emit_active_island_branch(
    candidate: &mut Func,
    bi: RBlockId,
    island_bb: RBlockId,
    vdom_bb: RBlockId,
    guard: &HookGuardCtx<'_>,
    origin: OriginId,
) {
    let active = emit_prop_get_str(candidate, bi, guard.ids, guard.rt_val, guard.s_a, origin);
    let is_active = candidate.push_value(guard.ids.base.bool_ty, Carrier::Baseline, origin);
    candidate.blocks[bi].plain_ops.push(host_marker_op(
        Some(is_active),
        origin,
        guard.s_truthy,
        guard.ids.base.s_memo_synth,
        vec![active],
        202,
    ));
    emit_branch_bool(candidate, bi, guard.ids, is_active, island_bb, vdom_bb);
}

pub(super) fn tag_dom_children(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut FuncTable,
    reg_sites: &[RegisteredComponentSite],
    dom_child_indices: &BTreeSet<usize>,
) -> BTreeSet<JsName> {
    let mut by_caller: BTreeMap<JsName, Vec<&RegisteredComponentSite>> = BTreeMap::new();
    for &idx in dom_child_indices {
        let site = &reg_sites[idx];
        if site.result_val.is_some() {
            by_caller
                .entry(site.reg_caller.clone())
                .or_default()
                .push(site);
        }
    }

    let mut touched = BTreeSet::new();
    for (caller, mut sites) in by_caller {
        let Some(orig_interns) = table.get(&caller).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();
        let ids = ensure_synth_interns(&mut next_interns);
        let s_propset = next_interns.intern_str(HostIntrinsic::PropSet.section_name());
        let s_dom_prop = next_interns.intern_str(DOM_CHILD_PROP);

        // Sort descending by `(block, op_idx)` so inserting ops after plain sites never shifts
        // earlier sites in the same block.
        sites.sort_by(|a, b| b.block.cmp(&a.block).then_with(|| b.op_idx.cmp(&a.op_idx)));

        let Some(Ok(func_mut)) = funcs.get_mut(&caller) else {
            continue;
        };
        let outcome = try_rewrite_func_with_interns(func_mut, &next_interns, |candidate| {
            let mut changed = false;
            for site in &sites {
                let Some(reg_val) = site.result_val else {
                    continue;
                };
                if site.is_invoke {
                    let RTerm::Invoke {
                        op: inv, normal, ..
                    } = &candidate.blocks[site.block].term
                    else {
                        continue;
                    };
                    let origin = inv.origin;
                    let norm_bb = normal.block;
                    let ops =
                        build_dom_tag_ops(candidate, reg_val, &ids, s_propset, s_dom_prop, origin);
                    candidate.blocks[norm_bb].plain_ops.splice(0..0, ops);
                    changed = true;
                } else {
                    let Some(op) = candidate.blocks[site.block].plain_ops.get(site.op_idx) else {
                        continue;
                    };
                    let origin = op.origin;
                    let ops =
                        build_dom_tag_ops(candidate, reg_val, &ids, s_propset, s_dom_prop, origin);
                    let insert_at = site.op_idx + 1;
                    candidate.blocks[site.block]
                        .plain_ops
                        .splice(insert_at..insert_at, ops);
                    changed = true;
                }
            }
            changed.then_some((
                (),
                Evidence::StructuralOnly(
                    "React island DOM marker tag insertion; structural SSA transformation",
                ),
            ))
        });

        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&caller) {
                item.jir.use_interns(next_interns);
            }
            *func_mut = updated;
            touched.insert(caller);
        }
    }
    touched
}

fn build_dom_tag_ops(
    candidate: &mut Func,
    reg_val: ValueId,
    ids: &SynthIds,
    s_propset: StrId,
    s_dom_prop: StrId,
    origin: OriginId,
) -> [Op; 3] {
    let k = candidate.push_value(ids.str_ref_ty, Carrier::Baseline, origin);
    let k_op = Op {
        result: Some(k),
        origin,
        kind: OpKind::Const(ConstTree::Str(s_dom_prop)),
    };
    let one = candidate.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
    let one_op = Op {
        result: Some(one),
        origin,
        kind: OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W32,
        }),
    };
    let set_op = host_marker_op(
        None,
        origin,
        s_propset,
        ids.base.s_memo_synth,
        vec![reg_val, k, one],
        203,
    );
    [k_op, one_op, set_op]
}

pub(super) fn rewrite_dispatch_sites(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut FuncTable,
    root_sites: &[RootCallSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    runtime: &IslandRuntime,
) -> BTreeSet<JsName> {
    let mut by_caller: BTreeMap<JsName, Vec<&RootCallSite>> = BTreeMap::new();
    for site in root_sites {
        by_caller.entry(site.caller.clone()).or_default().push(site);
    }

    let mut touched = BTreeSet::new();
    for (caller, sites) in by_caller {
        let Some(orig_interns) = table.get(&caller).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();

        enum DispatchRewrite {
            IslandRunner { item: ItemId, link_name: StrId },
            DirectProps { item: ItemId, link_name: StrId },
            DirectEmpty { item: ItemId, link_name: StrId },
        }
        let mut planned: Vec<(&RootCallSite, DispatchRewrite)> = Vec::new();
        let mut added_refs: Vec<JsName> = Vec::new();

        for site in sites {
            let mode = root_modes
                .get(&site.body_name)
                .copied()
                .unwrap_or(IslandMode::VdomOnly);
            match mode {
                IslandMode::PureDom => {
                    let link_name = next_interns.intern_str(runtime.run_pure_name.as_str());
                    added_refs.push(runtime.run_pure_name.clone());
                    planned.push((
                        site,
                        DispatchRewrite::IslandRunner {
                            item: runtime.run_pure_item,
                            link_name,
                        },
                    ));
                }
                IslandMode::HybridDom => {
                    let link_name = next_interns.intern_str(runtime.run_hybrid_name.as_str());
                    added_refs.push(runtime.run_hybrid_name.clone());
                    planned.push((
                        site,
                        DispatchRewrite::IslandRunner {
                            item: runtime.run_hybrid_item,
                            link_name,
                        },
                    ));
                }
                IslandMode::VdomOnly => match &site.direct_call {
                    DirectBodyCall::OneArgRawProps(item, name) => {
                        let link_name = next_interns.intern_str(name.as_str());
                        added_refs.push(name.clone());
                        planned.push((
                            site,
                            DispatchRewrite::DirectProps {
                                item: *item,
                                link_name,
                            },
                        ));
                    }
                    DirectBodyCall::ZeroArg(item, name) => {
                        let link_name = next_interns.intern_str(name.as_str());
                        added_refs.push(name.clone());
                        planned.push((
                            site,
                            DispatchRewrite::DirectEmpty {
                                item: *item,
                                link_name,
                            },
                        ));
                    }
                    DirectBodyCall::Fallback => {}
                },
            }
        }

        if planned.is_empty() {
            continue;
        }

        let Some(Ok(func_mut)) = funcs.get_mut(&caller) else {
            continue;
        };
        let outcome = try_rewrite_func_with_interns(func_mut, &next_interns, |candidate| {
            let mut changed = false;
            for (site, rw) in &planned {
                let apply_to_call = |op: &mut Op| -> bool {
                    let OpKind::Call { callee, args, .. } = &mut op.kind else {
                        return false;
                    };
                    if args.len() != 3 {
                        return false;
                    }
                    let raw_props = args[0];
                    let body_fn = args[1];
                    match *rw {
                        DispatchRewrite::IslandRunner { item, link_name } => {
                            *callee = RCallee::Direct { item, link_name };
                            *args = vec![raw_props, body_fn];
                        }
                        DispatchRewrite::DirectProps { item, link_name } => {
                            *callee = RCallee::Direct { item, link_name };
                            *args = vec![raw_props];
                        }
                        DispatchRewrite::DirectEmpty { item, link_name } => {
                            *callee = RCallee::Direct { item, link_name };
                            args.clear();
                        }
                    }
                    true
                };

                if site.is_invoke {
                    let old_term = std::mem::replace(
                        &mut candidate.blocks[site.block].term,
                        RTerm::Unreachable,
                    );
                    if let RTerm::Invoke {
                        op: inv,
                        normal,
                        unwind,
                    } = old_term
                    {
                        let mut op = inv.into_op();
                        if apply_to_call(&mut op) {
                            changed = true;
                        }
                        candidate.blocks[site.block].term = RTerm::Invoke {
                            op: Box::new(
                                InvokeOp::try_from_op(op)
                                    .expect("invariant: rewritten dispatch call is throwing"),
                            ),
                            normal,
                            unwind,
                        };
                    } else {
                        candidate.blocks[site.block].term = old_term;
                    }
                } else if let Some(op) = candidate.blocks[site.block].plain_ops.get_mut(site.op_idx)
                {
                    if apply_to_call(op) {
                        changed = true;
                    }
                }
            }
            changed.then_some((
                (),
                Evidence::StructuralOnly(
                    "React island callee specialization rewrite; structural SSA transformation",
                ),
            ))
        });

        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&caller) {
                item.jir.use_interns(next_interns);
                for target in &added_refs {
                    add_item_ref(item, target);
                }
            }
            *func_mut = updated;
            touched.insert(caller);
        }
    }
    touched
}
