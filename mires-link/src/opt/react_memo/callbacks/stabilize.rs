//! Planning and transactional `BoxNew` -> `BoxReplace` rewriting for event-only callbacks.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    Carrier, CellId, Decision, Func, InvokeOp, Op, OpKind, PreAbi, RBlockId, RCallee, RTerm,
    ValueId, VerifiedFunc,
};
use crate::jir::semantic::{CallSemantic, ConstTree, DropGlue};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};
use crate::opt::tx::{try_run_plan_with_interns, Evidence, TxOutcome};

use super::super::analysis::ElementCtorHelper;
use super::super::common::*;
use super::audit::{is_strictly_event_only_callback, CallbackAuditCtx};
use super::helpers::{
    for_each_cell_trivial_alias, forward_trivial_alias_result, is_callable_box_payload,
    step_backward_trivial_with_cells, unique_block_param_arg,
};
use super::private_cache::{
    analyze_private_cache_slot, discover_indirect_private_caches, PrivateCacheIndex,
    PrivateCacheOwnerCtx,
};

struct CallbackStabilizeEdit {
    cache_arr: ValueId,
    slot: usize,
    box_block: RBlockId,
    box_oi: usize,
    replace_wrapper_payload: Option<ValueId>,
}

/// Checks whether `cf` is a pure 1-block, 1-arg wrapper around `HostIntrinsic::BoxNew([param0])`
/// (e.g., uninlined `HostBox::<Box<dyn Fn(T)>>::new`), returning `true` iff replacing a call
/// `cf(payload)` with `BoxNew([payload, prev])` preserves exact semantics and result type.
pub(in super::super) fn is_pure_box_new_wrapper(cf: &Func, ci: &Interns) -> bool {
    if cf.blocks.len() != 1 || cf.params().len() != 1 {
        return false;
    }
    let blk = &cf.blocks[RBlockId(0)];
    let RTerm::Return(Some(rv)) = blk.term else {
        return false;
    };
    let p0 = cf.params()[0];
    let mut alias_of_p0: BTreeSet<ValueId> = BTreeSet::from([p0]);
    let mut box_res: Option<ValueId> = None;
    for op in &blk.plain_ops {
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => {
                if let Some(res) = op.result {
                    if alias_of_p0.contains(s) {
                        alias_of_p0.insert(res);
                    } else if box_res == Some(*s) {
                        box_res = Some(res);
                    } else {
                        return false;
                    }
                }
            }
            OpKind::Call { args, .. }
                if call_host_intrinsic(op, ci) == Some(HostIntrinsic::BoxNew)
                    && args.len() == 1
                    && alias_of_p0.contains(&args[0])
                    && box_res.is_none() =>
            {
                let Some(res) = op.result else { return false };
                if cf.values[res].ty != cf.sig.result {
                    return false;
                }
                box_res = Some(res);
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            _ => return false,
        }
    }
    box_res == Some(rv)
}

fn collect_cache_arr_aliases(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    arr_root: ValueId,
) -> BTreeSet<ValueId> {
    let mut arr_aliases: BTreeSet<ValueId> = BTreeSet::from([arr_root]);
    let mut visited_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut q = vec![arr_root];
    while let Some(v) = q.pop() {
        if du.term_uses[v] {
            for blk in &func.blocks {
                blk.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                if arr_aliases.insert(param) {
                                    q.push(param);
                                }
                            }
                        }
                    }
                });
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                continue;
            };
            if let OpKind::CellStore { cell, v: value } = &op.kind {
                if *value == v && visited_cells.insert(*cell) {
                    for_each_cell_trivial_alias(func, &interns.types, *cell, |res| {
                        if arr_aliases.insert(res) {
                            q.push(res);
                        }
                    });
                }
                continue;
            }
            if let Some(res) = forward_trivial_alias_result(func, interns, op, v) {
                if arr_aliases.insert(res) {
                    q.push(res);
                }
            }
        }
    }
    arr_aliases
}

type SlotWriteMap = BTreeMap<usize, Vec<(RBlockId, usize, ValueId)>>;
type SlotReadMap = BTreeMap<usize, Vec<ValueId>>;

fn collect_slot_accesses(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    arr_aliases: &BTreeSet<ValueId>,
) -> (SlotWriteMap, SlotReadMap) {
    let mut slot_sets: SlotWriteMap = BTreeMap::new();
    let mut slot_gets: SlotReadMap = BTreeMap::new();
    for &av in arr_aliases {
        for &(bi, oi) in &du.uses[av] {
            let Some(op) = func.blocks[bi].op(oi) else {
                continue;
            };
            let OpKind::Call { args, .. } = &op.kind else {
                continue;
            };
            match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::SlotSet) if args.len() == 3 && args[0] == av => {
                    if let Some(idx) = const_u32_val(func, &interns.types, &du.defs, args[1]) {
                        slot_sets.entry(idx).or_default().push((bi, oi, args[2]));
                    }
                }
                Some(HostIntrinsic::SlotGet) if args.len() == 2 && args[0] == av => {
                    if let (Some(idx), Some(res)) = (
                        const_u32_val(func, &interns.types, &du.defs, args[1]),
                        op.result,
                    ) {
                        slot_gets.entry(idx).or_default().push(res);
                    }
                }
                _ => {}
            }
        }
    }
    (slot_sets, slot_gets)
}

/// Traces `written_val` back through `Copy`/`Move`/cells/borrows/single-non-ZST wrappers
/// (`Callback(HostHandle, PhantomData)`)/`Erase`/`Read` to a single 1-arg
/// `HostIntrinsic::BoxNew([payload])` (or a pure 1-op `HostBox::new` wrapper call).
fn find_callable_box_new_site(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    written_val: ValueId,
) -> Option<(RBlockId, usize, ValueId, Option<ValueId>)> {
    let types = &interns.types;
    let mut cur = written_val;
    for _ in 0..20 {
        let Some((bi, oi)) = defs[cur] else {
            cur = unique_block_param_arg(func, cur)?;
            continue;
        };
        let op = func.blocks[bi].op(oi)?;
        if let Some(prev) = step_backward_trivial_with_cells(func, interns, op, cur) {
            cur = prev?;
            continue;
        }
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return None;
        };
        match call_host_intrinsic(op, interns) {
            Some(
                HostIntrinsic::Erase
                | HostIntrinsic::Read
                | HostIntrinsic::RawToJs
                | HostIntrinsic::RawFromJs
                | HostIntrinsic::OpaqueToJs
                | HostIntrinsic::OpaqueFromJs,
            ) if args.len() == 1 => {
                cur = args[0];
            }
            Some(HostIntrinsic::BoxNew) if args.len() == 1 => {
                return is_callable_box_payload(types, func.values[args[0]].ty)
                    .then_some((bi, oi, cur, None));
            }
            Some(
                HostIntrinsic::Callback0
                | HostIntrinsic::Callback1
                | HostIntrinsic::Callback2
                | HostIntrinsic::Callback3
                | HostIntrinsic::Callback4,
            ) if args.len() == 1 => {
                return Some((bi, oi, cur, None));
            }
            None if matches!(semantic, CallSemantic::Ordinary)
                && args.len() == 1
                && is_callable_box_payload(types, func.values[args[0]].ty) =>
            {
                let RCallee::Direct { link_name, .. } = callee else {
                    return None;
                };
                let cs = interns.str(*link_name)?;
                let cname = JsName::new(cs.to_owned());
                let (Some(Ok(cf)), Some(ci)) = (
                    funcs.get(&cname),
                    table.get(&cname).and_then(|it| it.jir.interns()),
                ) else {
                    return None;
                };
                return is_pure_box_new_wrapper(cf, ci).then_some((bi, oi, cur, Some(args[0])));
            }
            _ => return None,
        }
    }
    None
}

fn plan_fn_callback_edits(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    element_ctors: &BTreeMap<JsName, ElementCtorHelper>,
    fname: &JsName,
    func: &Func,
    interns: &Interns,
) -> Vec<CallbackStabilizeEdit> {
    let mut cache_roots: Vec<ValueId> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if is_memo_cache_alloc(op, interns).is_some() {
                if let Some(res) = op.result {
                    cache_roots.push(res);
                }
            }
        }
    }
    if cache_roots.is_empty() {
        return Vec::new();
    }
    let du = build_defs_and_uses(func);
    let mut fn_edits: Vec<CallbackStabilizeEdit> = Vec::new();

    for arr_root in cache_roots {
        let arr_aliases = collect_cache_arr_aliases(func, interns, &du, arr_root);
        let (slot_sets, slot_gets) = collect_slot_accesses(func, interns, &du, &arr_aliases);

        // Index any private `c(N)`-owned keyed cache containers (e.g., `KeyedCache`) before
        // auditing callback slots — both direct `owner_fn` slots and indirect `from_slot`
        // initializations reached through nested closures (such as `items.with(...)`).
        let mut private_caches = PrivateCacheIndex::default();
        let mut direct_kc_slots: BTreeSet<usize> = BTreeSet::new();
        let owner = PrivateCacheOwnerCtx {
            table,
            funcs,
            items,
            owner_fn: fname,
            owner_cache_aliases: &arr_aliases,
        };
        for (&kc_slot, writes) in &slot_sets {
            let reads_slice = slot_gets.get(&kc_slot).map_or(&[][..], Vec::as_slice);
            let prev_count = private_caches.array_stores.len();
            analyze_private_cache_slot(&owner, kc_slot, writes, reads_slice, &mut private_caches);
            if private_caches.array_stores.len() > prev_count {
                direct_kc_slots.insert(kc_slot);
            }
        }
        discover_indirect_private_caches(
            table,
            funcs,
            items,
            fname,
            &arr_aliases,
            &direct_kc_slots,
            &mut private_caches,
        );

        let audit_ctx = CallbackAuditCtx {
            table,
            funcs,
            items,
            owner_fn: fname,
            owner_cache_aliases: &arr_aliases,
            owner_slot_gets: &slot_gets,
            private_caches: &private_caches,
            element_ctors,
        };

        for (slot, writes) in slot_sets {
            // Require exactly 1 `SlotSet` writing a freshly created callable `BoxNew` (1-arg,
            // not already stabilized!) and at least 1 `SlotGet` reading `slot`.
            if writes.len() != 1 {
                continue;
            }
            let Some(reads) = slot_gets.get(&slot).filter(|r| !r.is_empty()) else {
                continue;
            };
            let (_, _, written_val) = writes[0];
            let Some((box_block, box_oi, box_val, replace_wrapper_payload)) =
                find_callable_box_new_site(table, funcs, func, interns, &du.defs, written_val)
            else {
                continue;
            };
            let mut seeds = Vec::with_capacity(1 + reads.len());
            seeds.push(box_val);
            seeds.extend_from_slice(reads);
            if is_strictly_event_only_callback(&audit_ctx, slot, &seeds) {
                fn_edits.push(CallbackStabilizeEdit {
                    cache_arr: arr_root,
                    slot,
                    box_block,
                    box_oi,
                    replace_wrapper_payload,
                });
            }
        }
    }
    fn_edits
}

fn emit_prev_slot_load(
    candidate: &mut Func,
    ids: &MemoInternIds,
    edit: &CallbackStabilizeEdit,
    origin: OriginId,
    new_ops: &mut Vec<Op>,
) -> ValueId {
    let idx_val = candidate.push_value(ids.u32_ty, Carrier::Baseline, origin);
    let prev_val = candidate.push_value(ids.js_val_ty, Carrier::Baseline, origin);
    new_ops.push(Op {
        result: Some(idx_val),
        origin,
        kind: OpKind::Const(ConstTree::Scalar {
            bits: edit.slot as u128,
            width: mires_object::jir::types::IntWidth::W32,
        }),
    });
    new_ops.push(host_marker_op(
        Some(prev_val),
        origin,
        ids.s_slotget,
        ids.s_memo_synth,
        vec![edit.cache_arr, idx_val],
        8,
    ));
    prev_val
}

fn rewrite_box_new_op(
    op: &mut Op,
    ids: &MemoInternIds,
    edit: &CallbackStabilizeEdit,
    origin: OriginId,
    prev_val: ValueId,
) {
    if let Some(payload) = edit.replace_wrapper_payload {
        *op = host_marker_op(
            op.result,
            origin,
            ids.s_boxnew,
            ids.s_memo_synth,
            vec![payload, prev_val],
            9,
        );
    } else if let OpKind::Call { args, .. } = &mut op.kind {
        args.push(prev_val);
    }
}

fn apply_edits_to_candidate(
    candidate: &mut Func,
    ids: &MemoInternIds,
    edits: &[CallbackStabilizeEdit],
) {
    let mut by_block: BTreeMap<RBlockId, BTreeMap<usize, &CallbackStabilizeEdit>> = BTreeMap::new();
    for edit in edits {
        by_block
            .entry(edit.box_block)
            .or_default()
            .insert(edit.box_oi, edit);
    }
    for (bi, block_edits) in by_block {
        let old_ops = std::mem::take(&mut candidate.blocks[bi].plain_ops);
        let inv_oi = old_ops.len();
        let mut new_ops = Vec::with_capacity(old_ops.len() + block_edits.len() * 2);
        for (oi, mut op) in old_ops.into_iter().enumerate() {
            if let Some(&edit) = block_edits.get(&oi) {
                let origin = op.origin;
                let prev_val = emit_prev_slot_load(candidate, ids, edit, origin, &mut new_ops);
                rewrite_box_new_op(&mut op, ids, edit, origin, prev_val);
            }
            new_ops.push(op);
        }
        if let Some(&edit) = block_edits.get(&inv_oi) {
            let inv_origin = candidate.blocks[bi]
                .invoke_op()
                .map_or(OriginId(0), |inv| inv.origin);
            let prev_val = emit_prev_slot_load(candidate, ids, edit, inv_origin, &mut new_ops);
            if let RTerm::Invoke { op: inv, .. } = &mut candidate.blocks[bi].term {
                let mut inner_op = inv.clone().into_op();
                rewrite_box_new_op(&mut inner_op, ids, edit, inv_origin, prev_val);
                if let Ok(next_inv) = InvokeOp::try_from_op(inner_op) {
                    **inv = next_inv;
                }
            }
        }
        candidate.blocks[bi].plain_ops = new_ops;
    }
}

#[derive(Clone, Copy)]
pub(in super::super) struct CallbackCacheCtx<'a> {
    pub(in super::super) cache: &'a crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache,
    pub(in super::super) digest_state: &'a super::super::ReactDigestState<'a>,
    pub(in super::super) program_react_equiv: mires_object::jir::hash::Hash128,
    pub(in super::super) items_digest: mires_object::jir::hash::Hash128,
    pub(in super::super) live_digest: mires_object::jir::hash::Hash128,
    pub(in super::super) table_meta_digest: mires_object::jir::hash::Hash128,
}

fn hash_element_ctors(
    element_ctors: &BTreeMap<JsName, ElementCtorHelper>,
) -> mires_object::jir::hash::Hash128 {
    use mires_object::jir::hash::Hasher128;
    let mut h = Hasher128::new();
    h.write(b"mires.react.el_ctors.v1\0");
    h.write(&(element_ctors.len() as u64).to_le_bytes());
    let write_opt = |hasher: &mut Hasher128, v: Option<usize>| match v {
        Some(x) => {
            hasher.write(&[1]);
            hasher.write(&(x as u64).to_le_bytes());
        }
        None => hasher.write(&[0]),
    };
    for (name, c) in element_ctors {
        h.write(&(name.as_str().len() as u64).to_le_bytes());
        h.write(name.as_str().as_bytes());
        h.write(&(c.type_param as u64).to_le_bytes());
        write_opt(&mut h, c.props_param);
        write_opt(&mut h, c.key_param);
        write_opt(&mut h, c.ref_param);
    }
    h.finish()
}

pub(in super::super) fn stabilize_event_only_callbacks_with_counts_cached(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    element_ctors: &BTreeMap<JsName, ElementCtorHelper>,
    cache_ctx: Option<CallbackCacheCtx<'_>>,
) -> (BTreeSet<JsName>, BTreeMap<JsName, u32>) {
    use crate::link::thin_lto::stage2::post_o_cache::CachedReactCallbackResult;
    use mires_object::jir::hash::{Hash128, Hasher128};
    use std::sync::Arc;

    // Only functions containing a `c(N)` memo cache allocation can have stabilized callback slots.
    let work: Vec<(&JsName, &Func, mires_jir_ssa::repr::CarrierPolicy, &Interns)> = live
        .iter()
        .filter_map(|fname| {
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(fname),
                table.get(fname).and_then(|it| it.jir.interns()),
            ) else {
                return None;
            };
            func_has_memo_cache(func, interns).then_some((
                fname,
                func.as_func(),
                func.carrier_policy(),
                interns,
            ))
        })
        .collect();
    if work.is_empty() {
        return (BTreeSet::new(), BTreeMap::new());
    }

    let mut touched = BTreeSet::new();
    let mut counts = BTreeMap::new();
    let mut cached_mods: Vec<(JsName, Arc<VerifiedFunc<PreAbi>>, Interns, u32)> = Vec::new();
    let mut miss_work: Vec<(&JsName, &Func, &Interns, Option<Hash128>)> = Vec::new();

    if let Some(ctx) = cache_ctx {
        let el_ctors_digest = hash_element_ctors(element_ctors);
        let keys: Vec<Option<Hash128>> = work
            .iter()
            .map(|&(fname, _, policy, _)| {
                let local_raw = ctx.digest_state.local_raw_of(fname)?;
                let mut kh = Hasher128::new();
                kh.write(b"mires.react.cb_fn.v3\0");
                kh.write(&local_raw.to_bytes());
                crate::link::thin_lto::stage2::post_o_cache::hash_carrier_policy(&mut kh, policy);
                kh.write(&ctx.program_react_equiv.to_bytes());
                kh.write(&ctx.items_digest.to_bytes());
                kh.write(&el_ctors_digest.to_bytes());
                kh.write(&ctx.live_digest.to_bytes());
                kh.write(&ctx.table_meta_digest.to_bytes());
                Some(kh.finish())
            })
            .collect();
        let probe: Vec<Hash128> = keys.iter().copied().flatten().collect();
        let hits = ctx.cache.get_react_callbacks_fn_batch(&probe);
        let mut hit_iter = hits.into_iter();
        for (&(fname, func, _, interns), key_opt) in work.iter().zip(keys) {
            let hit = key_opt.and_then(|_| hit_iter.next().flatten());
            match hit {
                Some(CachedReactCallbackResult::Unchanged) => {}
                Some(CachedReactCallbackResult::Modified {
                    func: cached_fn,
                    memo_ids_hash,
                    edit_count,
                }) => {
                    let mut next_ins = interns.clone();
                    let ids = ensure_memo_interns(&mut next_ins);
                    if ids.content_digest() == memo_ids_hash {
                        cached_mods.push((fname.clone(), cached_fn, next_ins, edit_count));
                    } else {
                        miss_work.push((fname, func, interns, key_opt));
                    }
                }
                None => miss_work.push((fname, func, interns, key_opt)),
            }
        }
    } else {
        for (fname, func, _, interns) in work {
            miss_work.push((fname, func, interns, None));
        }
    }

    let plan_one =
        |&(fname, func, interns, key_opt): &(&JsName, &Func, &Interns, Option<Hash128>)| {
            let fn_edits =
                plan_fn_callback_edits(table, funcs, items, element_ctors, fname, func, interns);
            (fname.clone(), key_opt, fn_edits)
        };
    let planned: Vec<(JsName, Option<Hash128>, Vec<CallbackStabilizeEdit>)> =
        if miss_work.len() > 16 && crate::par::num_threads() > 1 {
            crate::par::map(&miss_work, plan_one)
        } else {
            miss_work.iter().map(plan_one).collect()
        };

    for (fname, cached_fn, next_ins, edit_count) in cached_mods {
        if let Some(item) = table.get_mut(&fname) {
            item.jir.use_interns(next_ins);
        }
        if let Some(Ok(func)) = funcs.get_mut(&fname) {
            *func = (*cached_fn).clone();
            counts.insert(fname.clone(), edit_count);
            touched.insert(fname);
        }
    }

    let mut to_cache: Vec<(Hash128, CachedReactCallbackResult)> = Vec::new();
    for (fname, key_opt, edits) in planned {
        if edits.is_empty() {
            if let Some(k) = key_opt {
                to_cache.push((k, CachedReactCallbackResult::Unchanged));
            }
            continue;
        }
        let edit_count = edits.len() as u32;
        let Some(orig_interns) = table.get(&fname).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();
        let ids = ensure_memo_interns(&mut next_interns);
        let Some(Ok(func)) = funcs.get_mut(&fname) else {
            continue;
        };

        let outcome = try_run_plan_with_interns(
            func,
            &next_interns,
            |_| Decision::Rewrite(edits),
            |candidate, edits| {
                apply_edits_to_candidate(candidate, &ids, &edits);
                (
                    (),
                    Evidence::StructuralOnly(
                        "React callback memoization rewrite; structural SSA transformation",
                    ),
                )
            },
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            let memo_ids_hash = ids.content_digest();
            if let Some(k) = key_opt {
                to_cache.push((
                    k,
                    CachedReactCallbackResult::Modified {
                        func: Arc::new(updated.clone()),
                        memo_ids_hash,
                        edit_count,
                    },
                ));
            }
            if let Some(item) = table.get_mut(&fname) {
                item.jir.use_interns(next_interns);
            }
            *func = updated;
            counts.insert(fname.clone(), edit_count);
            touched.insert(fname);
        } else if let Some(k) = key_opt {
            to_cache.push((k, CachedReactCallbackResult::Unchanged));
        }
    }
    if let Some(ctx) = cache_ctx {
        if !to_cache.is_empty() {
            ctx.cache.insert_react_callbacks_fn_batch(to_cache);
        }
    }
    (touched, counts)
}
