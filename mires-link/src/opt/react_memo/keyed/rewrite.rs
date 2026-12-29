//! JIR-R CFG lowering for keyed element sites, keyed callee caches (nested lists + Form 1 &
//! Form 2 prop-subset sub-scopes), and `c(N)` list-owner frame wrapping.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, ConstTree, HostPayload, TypeId};

use crate::analysis::heap::HeapPlan;
use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    BlockTarget, Carrier, Dominators, Func, Op, OpKind, RBlock, RBlockId, RTerm, SwitchCase,
    ValueId,
};
use crate::opt::cfg::Cfg;

use super::super::analysis::{eq_class_of_with_rcfree, EqClass};
use super::super::callbacks::static_str_of;
use super::super::common::{build_defs_and_uses, is_host_handle_like, single_non_zst_field};
use super::super::eq_synth::{
    emit_arr_lit, emit_branch_bool, emit_const_bool, emit_const_f64, emit_const_u32, emit_f64_inc,
    emit_is_undefined, emit_iter_next, emit_js_array_strict_eq, emit_keyed_stack_cell,
    emit_map_delete, emit_map_entries, emit_map_get, emit_map_new, emit_map_set, emit_prop_get_str,
    emit_raw_from_js, emit_raw_to_js, emit_read_typed, emit_slot_get, emit_slot_get_val,
    emit_slot_set, emit_strict_eq, emit_structural_eq, emit_sweep_stale_map_entries,
    emit_undefined, is_direct_strict_eq_slot_ty, make_sentinel_ops, push_empty_block, EqPair,
    EqSynthCtx, EqTargets, SynthIds,
};
use super::discover::find_cache_alloc_in_func;
use super::{
    AccumKind, CacheAllocLoc, ExtractedOp, KeyedCalleeCachePlan, KeyedDep, KeyedSiteKind,
    KeyedSubScope, KeyedSubScopeKind, ListOwnerSite, NestedListKind, NestedListPlan, NestedVecSrc,
    PlannedKeyedSite, SunkGuardedRegion, MAX_TOTAL_SLOTS,
};

#[derive(Clone, Copy)]
struct EmitCtx<'a> {
    interns: &'a Interns,
    heap: &'a HeapPlan,
    rcfree: &'a BTreeSet<TypeId>,
    ids: &'a SynthIds,
}

struct SlotDepCheckSpec<'a> {
    container: ValueId,
    base_slot: u32,
    deps: &'a [(ValueId, TypeId)],
    first_cmp_bb: RBlockId,
    hit_bb: RBlockId,
    miss_bb: RBlockId,
    origin: OriginId,
}

impl ExtractedOp {
    fn origin(&self) -> OriginId {
        match self {
            Self::Plain(op) => op.origin,
            Self::Invoke { op, .. } => op.origin,
        }
    }
}

fn replace_values_in_block(blk: &mut RBlock, mut map_v: impl FnMut(ValueId) -> Option<ValueId>) {
    for op in &mut blk.plain_ops {
        op.kind.visit_values_mut(|v| {
            if let Some(rep) = map_v(*v) {
                *v = rep;
            }
        });
    }
    if let Some(inv) = blk.invoke_op_mut() {
        inv.visit_values_mut(|v| {
            if let Some(rep) = map_v(*v) {
                *v = rep;
            }
        });
    }
    blk.term.visit_values_mut(|v| {
        if let Some(rep) = map_v(*v) {
            *v = rep;
        }
    });
}

fn apply_global_val_subst(
    func: &mut Func,
    subst: &BTreeMap<ValueId, ValueId>,
    skip_blocks: &BTreeSet<RBlockId>,
) {
    if subst.is_empty() {
        return;
    }
    for (bi, blk) in func.blocks.iter_enumerated_mut() {
        if skip_blocks.contains(&bi) {
            continue;
        }
        replace_values_in_block(blk, |v| subst.get(&v).copied());
    }
}

fn apply_dominated_val_subst(func: &mut Func, dom_root: RBlockId, old_v: ValueId, new_v: ValueId) {
    let doms = Dominators::of(func);
    for (bi, blk) in func.blocks.iter_enumerated_mut() {
        if !doms.is_reachable(bi) || !doms.dominates(dom_root, bi) {
            continue;
        }
        replace_values_in_block(blk, |v| (v == old_v).then_some(new_v));
    }
}

fn emit_inc_state_touched(
    func: &mut Func,
    ids: &SynthIds,
    bb: RBlockId,
    state: ValueId,
    origin: OriginId,
) {
    let raw = emit_slot_get(func, bb, ids, state, 2, origin);
    let as_f64 = emit_read_typed(func, bb, ids, raw, ids.f64_ty, origin);
    let next = emit_f64_inc(func, bb, ids, as_f64, origin);
    emit_slot_set(func, bb, ids, state, 2, next, origin);
}

fn emit_copy_or_pack_deps(
    func: &mut Func,
    ctx: EmitCtx<'_>,
    bb: RBlockId,
    mat_deps: &[(ValueId, TypeId)],
    origin: OriginId,
) -> Vec<ValueId> {
    let mut saved = Vec::with_capacity(mat_deps.len());
    for &(dv, dty) in mat_deps {
        let sv = if is_direct_strict_eq_slot_ty(&ctx.interns.types, dty) {
            let c = func.push_value(dty, Carrier::Baseline, origin);
            func.blocks[bb].plain_ops.push(Op {
                result: Some(c),
                origin,
                kind: OpKind::Copy(dv),
            });
            c
        } else {
            emit_raw_to_js(func, bb, ctx.ids, dv, origin)
        };
        saved.push(sv);
    }
    saved
}

fn emit_slot_dep_check_chain(
    func: &mut Func,
    ctx: EmitCtx<'_>,
    spec: &SlotDepCheckSpec<'_>,
) -> Option<()> {
    let mut chk_bb = spec.first_cmp_bb;
    for (j, &(dv, dty)) in spec.deps.iter().enumerate() {
        let next_ok = if j + 1 < spec.deps.len() {
            push_empty_block(func)
        } else {
            spec.hit_bb
        };
        let prev_raw = emit_slot_get(
            func,
            chk_bb,
            ctx.ids,
            spec.container,
            spec.base_slot + j as u32,
            spec.origin,
        );
        if is_direct_strict_eq_slot_ty(&ctx.interns.types, dty) {
            let eq = emit_strict_eq(func, chk_bb, ctx.ids, prev_raw, dv, spec.origin);
            emit_branch_bool(func, chk_bb, ctx.ids, eq, next_ok, spec.miss_bb);
        } else if matches!(
            eq_class_of_with_rcfree(ctx.interns, ctx.heap, ctx.rcfree, dty),
            EqClass::RcFreeStrictEq | EqClass::StrStrictEq
        ) {
            let cur_raw = emit_raw_to_js(func, chk_bb, ctx.ids, dv, spec.origin);
            let eq = emit_strict_eq(func, chk_bb, ctx.ids, prev_raw, cur_raw, spec.origin);
            emit_branch_bool(func, chk_bb, ctx.ids, eq, next_ok, spec.miss_bb);
        } else {
            let prev_val = emit_raw_from_js(func, chk_bb, ctx.ids, prev_raw, dty, spec.origin);
            let mut eq_ctx = EqSynthCtx {
                func,
                interns: ctx.interns,
                heap: ctx.heap,
                rcfree: ctx.rcfree,
                ids: ctx.ids,
                origin: spec.origin,
            };
            if !emit_structural_eq(
                &mut eq_ctx,
                chk_bb,
                EqPair {
                    ty: dty,
                    lhs: prev_val,
                    rhs: dv,
                },
                EqTargets {
                    on_eq: next_ok,
                    on_ne: spec.miss_bb,
                },
            ) {
                return None;
            }
        }
        chk_bb = next_ok;
    }
    Some(())
}

fn extract_ops_from_blocks(
    candidate: &mut Func,
    orig_plain_len: &IndexVec<RBlockId, usize>,
    removed_by_block: &BTreeMap<RBlockId, BTreeSet<usize>>,
) -> Option<BTreeMap<(RBlockId, usize), ExtractedOp>> {
    let mut extracted: BTreeMap<(RBlockId, usize), ExtractedOp> = BTreeMap::new();
    for (&b_id, rem_set) in removed_by_block {
        let orig_len = orig_plain_len[b_id];
        let old_ops = std::mem::take(&mut candidate.blocks[b_id].plain_ops);
        let mut kept_ops = Vec::with_capacity(old_ops.len());
        for (oi, op) in old_ops.into_iter().enumerate() {
            if rem_set.contains(&oi) {
                extracted.insert((b_id, oi), ExtractedOp::Plain(op));
            } else {
                kept_ops.push(op);
            }
        }
        candidate.blocks[b_id].plain_ops = kept_ops;

        if rem_set.contains(&orig_len) {
            let old_term = std::mem::replace(&mut candidate.blocks[b_id].term, RTerm::Unreachable);
            if let RTerm::Invoke { op, normal, unwind } = old_term {
                extracted.insert((b_id, orig_len), ExtractedOp::Invoke { op, unwind });
                candidate.blocks[b_id].term = RTerm::Goto(normal);
            } else {
                candidate.blocks[b_id].term = old_term;
                return None;
            }
        }
    }
    Some(extracted)
}

fn split_call_op_out(
    candidate: &mut Func,
    bi: RBlockId,
    oi: usize,
    is_invoke: bool,
) -> Option<(ExtractedOp, Vec<Op>, RTerm)> {
    let mut before_ops = std::mem::take(&mut candidate.blocks[bi].plain_ops);
    let (call_op, after_ops, orig_term) = if is_invoke {
        let old_term = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
        let RTerm::Invoke { op, normal, unwind } = old_term else {
            return None;
        };
        (
            ExtractedOp::Invoke { op, unwind },
            Vec::new(),
            RTerm::Goto(normal),
        )
    } else {
        let after = before_ops.split_off(oi + 1);
        let op = before_ops.pop()?;
        let old_term = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
        (ExtractedOp::Plain(op), after, old_term)
    };
    candidate.blocks[bi].plain_ops = before_ops;
    Some((call_op, after_ops, orig_term))
}

// =================================================================================================
// Phase 3: Keyed Element Site JIR-R Emission
// =================================================================================================

pub(super) fn apply_planned_keyed_sites(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    rcfree: &BTreeSet<TypeId>,
    ids: &SynthIds,
    sites: &[PlannedKeyedSite],
) -> Option<()> {
    let ctx = EmitCtx {
        interns,
        heap,
        rcfree,
        ids,
    };

    // 1. Apply constant-leaf diamond arm-tag block parameters BEFORE computing `orig_plain_len`.
    let site_diamond_tags = install_diamond_arm_tags(candidate, ids, sites);
    // 2. Insert `cond_join_bb(cond_val: bool)` before each sunk guarded region's `merge_bb`.
    let site_sunk_conds = install_sunk_cond_joins(candidate, ids, sites);

    let orig_plain_len: IndexVec<RBlockId, usize> =
        candidate.blocks.iter().map(|b| b.plain_ops.len()).collect();

    // Remove every absorbed op (including sunk guarded container `alloc_op`s) from its original
    // block and store in `extracted`.
    let mut removed_by_block: BTreeMap<RBlockId, BTreeSet<usize>> = BTreeMap::new();
    let mut anchor_by_block: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
    for (idx, s) in sites.iter().enumerate() {
        for &(sb, so) in &s.slice_ops {
            removed_by_block.entry(sb).or_default().insert(so);
        }
        for sr in &s.sunk_regions {
            removed_by_block
                .entry(sr.alloc_op.0)
                .or_default()
                .insert(sr.alloc_op.1);
        }
        for &(db, do_) in &s.noop_drops_to_erase {
            removed_by_block.entry(db).or_default().insert(do_);
        }
        anchor_by_block.entry(s.anchor_block).or_default().push(idx);
    }
    for list in anchor_by_block.values_mut() {
        list.sort_by_key(|&idx| sites[idx].anchor_oi);
    }

    let mut extracted = extract_ops_from_blocks(candidate, &orig_plain_len, &removed_by_block)?;
    let mut global_val_subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut post_site_subst: Vec<(RBlockId, ValueId, ValueId)> = Vec::new();
    let mut protected_miss_blocks: BTreeSet<RBlockId> = BTreeSet::new();

    for (orig_bb, site_indices) in anchor_by_block {
        let rem_set = removed_by_block.get(&orig_bb);
        let old_kept = std::mem::take(&mut candidate.blocks[orig_bb].plain_ops);
        let orig_term = std::mem::replace(&mut candidate.blocks[orig_bb].term, RTerm::Unreachable);

        let mut kept_with_orig_oi: Vec<(usize, Op)> = Vec::with_capacity(old_kept.len());
        let mut kept_iter = old_kept.into_iter();
        for oi in 0..orig_plain_len[orig_bb] {
            if rem_set.is_some_and(|r| r.contains(&oi)) {
                continue;
            }
            kept_with_orig_oi.push((oi, kept_iter.next()?));
        }

        let mut cur_bb = orig_bb;
        let mut kept_cursor = 0usize;
        for &s_idx in &site_indices {
            let site = &sites[s_idx];
            while kept_cursor < kept_with_orig_oi.len()
                && kept_with_orig_oi[kept_cursor].0 < site.anchor_oi
            {
                candidate.blocks[cur_bb]
                    .plain_ops
                    .push(kept_with_orig_oi[kept_cursor].1.clone());
                kept_cursor += 1;
            }

            let mut sunk_allocs: Vec<(ExtractedOp, ValueId, &SunkGuardedRegion)> =
                Vec::with_capacity(site.sunk_regions.len());
            for (r_idx, sr) in site.sunk_regions.iter().enumerate() {
                let alloc_op = extracted.remove(&sr.alloc_op)?;
                sunk_allocs.push((alloc_op, site_sunk_conds[s_idx][r_idx], sr));
            }
            let mut memo_ops: Vec<ExtractedOp> = Vec::with_capacity(site.slice_ops.len());
            for &(sb, so) in &site.slice_ops {
                memo_ops.push(extracted.remove(&(sb, so))?);
            }
            let origin = memo_ops.last().map_or(OriginId(0), ExtractedOp::origin);
            let is_last_invoke = site.anchor_is_invoke && s_idx == *site_indices.last()?;
            let join_goto = if is_last_invoke {
                match &orig_term {
                    RTerm::Goto(t) => Some(t.clone()),
                    _ => return None,
                }
            } else {
                None
            };

            let (join_bb, join_param, miss_blocks) = KeyedSiteCfgEmitter {
                func: candidate,
                ctx,
                cur_bb,
                site,
                diamond_tags: &site_diamond_tags[s_idx],
                sunk_conds: &site_sunk_conds[s_idx],
                origin,
            }
            .emit(sunk_allocs, memo_ops, join_goto)?;
            protected_miss_blocks.extend(miss_blocks);

            if matches!(site.kind, KeyedSiteKind::InlinePropSet { .. }) {
                post_site_subst.push((join_bb, site.out_val, join_param));
            } else {
                global_val_subst.insert(site.out_val, join_param);
            }
            cur_bb = join_bb;
        }

        while kept_cursor < kept_with_orig_oi.len() {
            candidate.blocks[cur_bb]
                .plain_ops
                .push(kept_with_orig_oi[kept_cursor].1.clone());
            kept_cursor += 1;
        }
        let last_was_invoke = site_indices
            .last()
            .is_some_and(|&i| sites[i].anchor_is_invoke);
        if !last_was_invoke {
            candidate.blocks[cur_bb].term = orig_term;
        }
    }

    apply_global_val_subst(candidate, &global_val_subst, &protected_miss_blocks);
    for (join_bb, old_v, new_v) in post_site_subst {
        apply_dominated_val_subst(candidate, join_bb, old_v, new_v);
    }

    Some(())
}

fn install_diamond_arm_tags(
    candidate: &mut Func,
    ids: &SynthIds,
    sites: &[PlannedKeyedSite],
) -> Vec<Vec<ValueId>> {
    let mut diamond_tag_cache: BTreeMap<(RBlockId, usize), ValueId> = BTreeMap::new();
    let mut site_diamond_tags: Vec<Vec<ValueId>> = Vec::with_capacity(sites.len());
    for site in sites {
        let mut tags = Vec::with_capacity(site.diamond_arm_tags.len());
        for dplan in &site.diamond_arm_tags {
            let key = (dplan.join_bb, dplan.param_pos);
            let tag_val = if let Some(&existing) = diamond_tag_cache.get(&key) {
                existing
            } else {
                let origin = candidate.blocks[dplan.join_bb]
                    .plain_ops
                    .first()
                    .map_or(OriginId(0), |o| o.origin);
                let tag_param = candidate.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
                candidate.blocks[dplan.join_bb].params.push(tag_param);
                let n_blocks = candidate.blocks.len();
                for pred_i in 0..n_blocks {
                    let pred_bi = RBlockId(pred_i as u32);
                    let mut edge_count = 0usize;
                    candidate.blocks[pred_bi].term.for_each_target(|t| {
                        if t.block == dplan.join_bb {
                            edge_count += 1;
                        }
                    });
                    if edge_count == 0 {
                        continue;
                    }
                    let mut tag_consts: BTreeMap<u32, ValueId> = BTreeMap::new();
                    for ord in 0..edge_count {
                        let tag = dplan.edge_tags.get(&(pred_bi, ord)).copied().unwrap_or(0);
                        tag_consts.entry(tag).or_insert_with(|| {
                            emit_const_u32(candidate, pred_bi, ids, tag, origin)
                        });
                    }
                    let mut edge_ord = 0usize;
                    candidate.blocks[pred_bi].term.for_each_target_mut(|t| {
                        if t.block == dplan.join_bb {
                            let tag = dplan
                                .edge_tags
                                .get(&(pred_bi, edge_ord))
                                .copied()
                                .unwrap_or(0);
                            t.args.push(tag_consts[&tag]);
                            edge_ord += 1;
                        }
                    });
                }
                diamond_tag_cache.insert(key, tag_param);
                tag_param
            };
            tags.push(tag_val);
        }
        site_diamond_tags.push(tags);
    }
    site_diamond_tags
}

fn install_sunk_cond_joins(
    candidate: &mut Func,
    ids: &SynthIds,
    sites: &[PlannedKeyedSite],
) -> Vec<Vec<ValueId>> {
    let mut site_sunk_conds: Vec<Vec<ValueId>> = Vec::with_capacity(sites.len());
    for site in sites {
        let mut conds = Vec::with_capacity(site.sunk_regions.len());
        for sr in &site.sunk_regions {
            let origin = candidate.blocks[sr.merge_bb]
                .plain_ops
                .first()
                .map_or(OriginId(0), |o| o.origin);
            let cond_join_bb = push_empty_block(candidate);
            let cond_val = candidate.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
            candidate.blocks[cond_join_bb].params.push(cond_val);
            candidate.blocks[cond_join_bb].term = RTerm::Goto(BlockTarget::bare(sr.merge_bb));
            for &g in &sr.guard_blocks {
                let mut needs_true = false;
                let mut needs_false = false;
                candidate.blocks[g].term.for_each_target(|t| {
                    if t.block == sr.body_entry {
                        needs_true = true;
                    } else if t.block == sr.merge_bb {
                        needs_false = true;
                    }
                });
                let t_val = needs_true.then(|| emit_const_bool(candidate, g, ids, true, origin));
                let f_val = needs_false.then(|| emit_const_bool(candidate, g, ids, false, origin));
                candidate.blocks[g].term.for_each_target_mut(|t| {
                    if t.block == sr.body_entry {
                        t.block = cond_join_bb;
                        t.args.push(t_val.expect("needs_true checked"));
                    } else if t.block == sr.merge_bb {
                        t.block = cond_join_bb;
                        t.args.push(f_val.expect("needs_false checked"));
                    }
                });
            }
            conds.push(cond_val);
        }
        site_sunk_conds.push(conds);
    }
    site_sunk_conds
}

/// Emits a JS primitive `Map` key value from `key_val` (`NativeString` -> `.s`, thin `&str` ->
/// `RawToJs`, 1-field wrapper unwrapped, scalar/JsValue copied directly).
fn emit_map_key(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    bb: RBlockId,
    mut v: ValueId,
    origin: OriginId,
) -> Option<ValueId> {
    let types = &interns.types;
    let empty = BTreeSet::new();
    for _ in 0..4 {
        let ty = func.values[v].ty;
        match eq_class_of_with_rcfree(interns, heap, &empty, ty) {
            EqClass::ScalarEq | EqClass::FloatEq | EqClass::HandleStrictEq => {
                let c = func.push_value(ty, Carrier::Baseline, origin);
                func.blocks[bb].plain_ops.push(Op {
                    result: Some(c),
                    origin,
                    kind: OpKind::Copy(v),
                });
                return Some(c);
            }
            EqClass::StrStrictEq => {
                return Some(emit_raw_to_js(func, bb, ids, v, origin));
            }
            EqClass::NativeString => {
                let s_ty = types
                    .get(types.peeled(ty))
                    .and_then(|d| d.aggregate_fields().first().map(|f| f.ty))?;
                let s_val = func.push_value(s_ty, Carrier::Baseline, origin);
                func.blocks[bb].plain_ops.push(Op {
                    result: Some(s_val),
                    origin,
                    kind: OpKind::Field {
                        base: v,
                        variant: None,
                        field: 0,
                    },
                });
                return Some(s_val);
            }
            _ => {
                let (fi, inner_ty) = single_non_zst_field(types, ty)?;
                let inner = func.push_value(inner_ty, Carrier::Baseline, origin);
                func.blocks[bb].plain_ops.push(Op {
                    result: Some(inner),
                    origin,
                    kind: OpKind::Field {
                        base: v,
                        variant: None,
                        field: fi,
                    },
                });
                v = inner;
            }
        }
    }
    None
}

/// Materializes one `KeyedDep` in `bb` into `(dep_val, dep_ty)`, projecting `NativeString` to its
/// immutable JS string primitive `.s` so hits do 1 `===` with zero allocation.
fn materialize_keyed_dep(
    func: &mut Func,
    ctx: EmitCtx<'_>,
    bb: RBlockId,
    dep: &KeyedDep,
    synthetic_vals: (&[ValueId], &[ValueId]),
    origin: OriginId,
) -> Option<(ValueId, TypeId)> {
    let types = &ctx.interns.types;
    let ids = ctx.ids;
    let (diamond_tags, sunk_conds) = synthetic_vals;
    let (raw_v, raw_ty) = match *dep {
        KeyedDep::Val(v, ty) => (v, ty),
        KeyedDep::CellLoad(cell, ty) => {
            let loaded = func.push_value(ty, Carrier::Baseline, origin);
            func.blocks[bb].plain_ops.push(Op {
                result: Some(loaded),
                origin,
                kind: OpKind::CellLoad(cell),
            });
            (loaded, ty)
        }
        KeyedDep::RefDeref(ptr, pty) => {
            let derefed = func.push_value(pty, Carrier::Baseline, origin);
            func.blocks[bb].plain_ops.push(Op {
                result: Some(derefed),
                origin,
                kind: OpKind::Deref(ptr),
            });
            (derefed, pty)
        }
        KeyedDep::ClosureUpvar {
            base,
            field,
            field_ty,
            deref_ty,
        } => {
            let f_val = func.push_value(field_ty, Carrier::Baseline, origin);
            func.blocks[bb].plain_ops.push(Op {
                result: Some(f_val),
                origin,
                kind: OpKind::Field {
                    base,
                    variant: None,
                    field,
                },
            });
            if let Some(pty) = deref_ty {
                let d_val = func.push_value(pty, Carrier::Baseline, origin);
                func.blocks[bb].plain_ops.push(Op {
                    result: Some(d_val),
                    origin,
                    kind: OpKind::Deref(f_val),
                });
                (d_val, pty)
            } else {
                (f_val, field_ty)
            }
        }
        KeyedDep::DiamondArmTag(idx) => {
            let tag_v = *diamond_tags.get(idx)?;
            return Some((tag_v, ids.base.u32_ty));
        }
        KeyedDep::GuardedCond(idx) => {
            let cond_v = *sunk_conds.get(idx)?;
            return Some((cond_v, ids.base.bool_ty));
        }
    };

    // Project `NativeString` to its immutable JS string field `.s` so slot storage never retains
    // the mutable `{ s, cap }` wrapper and comparisons compile to a single JS `===`.
    if eq_class_of_with_rcfree(ctx.interns, ctx.heap, ctx.rcfree, raw_ty) == EqClass::NativeString {
        let s_ty = types
            .get(types.peeled(raw_ty))
            .and_then(|d| d.aggregate_fields().first().map(|f| f.ty));
        if let Some(s_ty) = s_ty {
            if is_direct_strict_eq_slot_ty(types, s_ty) {
                let s_val = func.push_value(s_ty, Carrier::Baseline, origin);
                func.blocks[bb].plain_ops.push(Op {
                    result: Some(s_val),
                    origin,
                    kind: OpKind::Field {
                        base: raw_v,
                        variant: None,
                        field: 0,
                    },
                });
                return Some((s_val, s_ty));
            }
        }
        let raw_js = emit_raw_to_js(func, bb, ids, raw_v, origin);
        let s_val = emit_prop_get_str(func, bb, ids, raw_js, ids.s_s, origin);
        return Some((s_val, ids.base.js_val_ty));
    }

    Some((raw_v, raw_ty))
}

struct KeyedSiteCfgEmitter<'a> {
    func: &'a mut Func,
    ctx: EmitCtx<'a>,
    cur_bb: RBlockId,
    site: &'a PlannedKeyedSite,
    diamond_tags: &'a [ValueId],
    sunk_conds: &'a [ValueId],
    origin: OriginId,
}

#[derive(Clone, Copy)]
struct SiteLookupHandles {
    kc_cell: ValueId,
    state: ValueId,
    no_frame: ValueId,
    gen: ValueId,
    prev_entry: ValueId,
    prev_entry_param: ValueId,
    hit_bb: RBlockId,
    miss_bb: RBlockId,
    join_bb: RBlockId,
    join_param: ValueId,
    inner_slot_idx: u32,
    gen_slot: u32,
}

#[derive(Clone, Copy)]
enum MissFrameGuard {
    None,
    ClearKc0Only,
    SlotBox {
        inner_box: ValueId,
        saved_kc1: ValueId,
    },
}

impl<'a> KeyedSiteCfgEmitter<'a> {
    fn emit(
        mut self,
        sunk_allocs: Vec<(ExtractedOp, ValueId, &SunkGuardedRegion)>,
        memo_ops: Vec<ExtractedOp>,
        join_goto: Option<BlockTarget>,
    ) -> Option<(RBlockId, ValueId, Vec<RBlockId>)> {
        let map_key = emit_map_key(
            self.func,
            self.ctx.interns,
            self.ctx.heap,
            self.ctx.ids,
            self.cur_bb,
            self.site.map_key_val,
            self.origin,
        )?;
        let mut mat_deps: Vec<(ValueId, TypeId)> = Vec::with_capacity(self.site.deps.len());
        for dep in &self.site.deps {
            mat_deps.push(materialize_keyed_dep(
                self.func,
                self.ctx,
                self.cur_bb,
                dep,
                (self.diamond_tags, self.sunk_conds),
                self.origin,
            )?);
        }

        let h = self.emit_lookup_and_len_check(map_key, &mat_deps, join_goto)?;
        self.emit_hit_path(h);

        let mut miss_blocks: Vec<RBlockId> = vec![h.miss_bb];
        let saved_key =
            self.func
                .push_value(self.func.values[map_key].ty, Carrier::Baseline, self.origin);
        self.func.blocks[h.miss_bb].plain_ops.push(Op {
            result: Some(saved_key),
            origin: self.origin,
            kind: OpKind::Copy(map_key),
        });
        let saved_deps =
            emit_copy_or_pack_deps(self.func, self.ctx, h.miss_bb, &mat_deps, self.origin);

        let (run_bb, frame_guard) = self.emit_miss_slot_box_setup(h, &mut miss_blocks);
        let after_sunk =
            self.emit_sunk_regions(h, run_bb, frame_guard, sunk_allocs, &mut miss_blocks);
        let cur_run = self.emit_memo_ops(h, after_sunk, frame_guard, memo_ops, &mut miss_blocks);

        self.emit_miss_store_and_join(
            h,
            cur_run,
            frame_guard,
            saved_key,
            &saved_deps,
            &mut miss_blocks,
        );

        Some((h.join_bb, h.join_param, miss_blocks))
    }

    fn emit_lookup_and_len_check(
        &mut self,
        map_key: ValueId,
        mat_deps: &[(ValueId, TypeId)],
        join_goto: Option<BlockTarget>,
    ) -> Option<SiteLookupHandles> {
        let ids = self.ctx.ids;
        let origin = self.origin;
        let needs_slot_box = self.site.slot_box_len > 0;
        // Entry layout: `[el, site_id, dep_0, ..., dep_{k-1}, (inner_box)?, gen]`.
        let inner_slot_idx = 2 + mat_deps.len() as u32;
        let gen_slot = inner_slot_idx + u32::from(needs_slot_box);
        let expected_entry_len = gen_slot + 1;

        let kc_cell = emit_keyed_stack_cell(self.func, self.cur_bb, ids, origin);
        let state = emit_slot_get(self.func, self.cur_bb, ids, kc_cell, 0, origin);
        let no_frame = emit_is_undefined(self.func, self.cur_bb, ids, state, origin);
        let undef_entry = emit_undefined(self.func, self.cur_bb, ids, origin);

        let lookup_bb = push_empty_block(self.func);
        let hit_bb = push_empty_block(self.func);
        let miss_bb = push_empty_block(self.func);
        let prev_entry_param = self
            .func
            .push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
        self.func.blocks[miss_bb].params.push(prev_entry_param);
        let join_bb = push_empty_block(self.func);
        let join_param = self
            .func
            .push_value(self.site.out_ty, Carrier::Baseline, origin);
        self.func.blocks[join_bb].params.push(join_param);
        if let Some(target) = join_goto {
            self.func.blocks[join_bb].term = RTerm::Goto(target);
        }

        self.func.blocks[self.cur_bb].term = RTerm::Switch {
            scrut: no_frame,
            scrut_ty: ids.base.bool_ty,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget {
                    block: miss_bb,
                    args: vec![undef_entry],
                },
            }],
            default: BlockTarget::bare(lookup_bb),
        };

        let map = emit_slot_get(self.func, lookup_bb, ids, state, 0, origin);
        let gen = emit_slot_get(self.func, lookup_bb, ids, state, 1, origin);
        let prev_entry = emit_map_get(self.func, lookup_bb, ids, map, map_key, origin);
        let entry_undef = emit_is_undefined(self.func, lookup_bb, ids, prev_entry, origin);
        let len_chk_bb = push_empty_block(self.func);
        self.func.blocks[lookup_bb].term = RTerm::Switch {
            scrut: entry_undef,
            scrut_ty: ids.base.bool_ty,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget {
                    block: miss_bb,
                    args: vec![undef_entry],
                },
            }],
            default: BlockTarget::bare(len_chk_bb),
        };

        // Verify `prev_entry.length === expected_entry_len` AND `prev_entry[1] === site_id` so
        // different `rsx!` sites sharing a frame and key (e.g. `if`/`else` branches, chained
        // iterators, or dual-list loops) never alias each other's cached element or `slot_box`;
        // decrement `state[2]` if the replaced entry was already stamped in the current generation.
        let prev_len_raw =
            emit_prop_get_str(self.func, len_chk_bb, ids, prev_entry, ids.s_length, origin);
        let exp_len_v = emit_const_u32(self.func, len_chk_bb, ids, expected_entry_len, origin);
        let len_ok = emit_strict_eq(self.func, len_chk_bb, ids, prev_len_raw, exp_len_v, origin);
        let site_chk_bb = push_empty_block(self.func);
        let first_cmp_bb = if mat_deps.is_empty() {
            hit_bb
        } else {
            push_empty_block(self.func)
        };
        let mismatch_len_bb = push_empty_block(self.func);
        let mismatch_dec_bb = push_empty_block(self.func);
        emit_branch_bool(
            self.func,
            len_chk_bb,
            ids,
            len_ok,
            site_chk_bb,
            mismatch_len_bb,
        );
        let prev_site_raw = emit_slot_get(self.func, site_chk_bb, ids, prev_entry, 1, origin);
        let exp_site_v = emit_const_u32(self.func, site_chk_bb, ids, self.site.site_id, origin);
        let site_ok = emit_strict_eq(
            self.func,
            site_chk_bb,
            ids,
            prev_site_raw,
            exp_site_v,
            origin,
        );
        emit_branch_bool(
            self.func,
            site_chk_bb,
            ids,
            site_ok,
            first_cmp_bb,
            mismatch_len_bb,
        );

        let prev_len_u32 = emit_read_typed(
            self.func,
            mismatch_len_bb,
            ids,
            prev_len_raw,
            ids.base.u32_ty,
            origin,
        );
        let one_u32 = emit_const_u32(self.func, mismatch_len_bb, ids, 1, origin);
        let prev_last_idx = self
            .func
            .push_value(ids.base.u32_ty, Carrier::Baseline, origin);
        self.func.blocks[mismatch_len_bb].plain_ops.push(Op {
            result: Some(prev_last_idx),
            origin,
            kind: OpKind::Binary {
                op: BinaryOp::Sub,
                l: prev_len_u32,
                r: one_u32,
                ty: ids.base.u32_ty,
            },
        });
        let prev_m_gen = emit_slot_get_val(
            self.func,
            mismatch_len_bb,
            ids,
            prev_entry,
            prev_last_idx,
            origin,
        );
        let prev_m_same_gen =
            emit_strict_eq(self.func, mismatch_len_bb, ids, prev_m_gen, gen, origin);
        self.func.blocks[mismatch_len_bb].term = RTerm::Switch {
            scrut: prev_m_same_gen,
            scrut_ty: ids.base.bool_ty,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget::bare(mismatch_dec_bb),
            }],
            default: BlockTarget {
                block: miss_bb,
                args: vec![undef_entry],
            },
        };
        let mm_t_raw = emit_slot_get(self.func, mismatch_dec_bb, ids, state, 2, origin);
        let mm_t_f64 = emit_read_typed(
            self.func,
            mismatch_dec_bb,
            ids,
            mm_t_raw,
            ids.f64_ty,
            origin,
        );
        let one_f64 = emit_const_f64(self.func, mismatch_dec_bb, ids, 1.0, origin);
        let mm_t_prev = self.func.push_value(ids.f64_ty, Carrier::Baseline, origin);
        self.func.blocks[mismatch_dec_bb].plain_ops.push(Op {
            result: Some(mm_t_prev),
            origin,
            kind: OpKind::Binary {
                op: BinaryOp::Sub,
                l: mm_t_f64,
                r: one_f64,
                ty: ids.f64_ty,
            },
        });
        emit_slot_set(self.func, mismatch_dec_bb, ids, state, 2, mm_t_prev, origin);
        self.func.blocks[mismatch_dec_bb].term = RTerm::Goto(BlockTarget {
            block: miss_bb,
            args: vec![undef_entry],
        });

        if !mat_deps.is_empty() {
            let mismatch_bb = push_empty_block(self.func);
            self.func.blocks[mismatch_bb].term = RTerm::Goto(BlockTarget {
                block: miss_bb,
                args: vec![prev_entry],
            });
            emit_slot_dep_check_chain(
                self.func,
                self.ctx,
                &SlotDepCheckSpec {
                    container: prev_entry,
                    base_slot: 2,
                    deps: mat_deps,
                    first_cmp_bb,
                    hit_bb,
                    miss_bb: mismatch_bb,
                    origin,
                },
            )?;
        }

        Some(SiteLookupHandles {
            kc_cell,
            state,
            no_frame,
            gen,
            prev_entry,
            prev_entry_param,
            hit_bb,
            miss_bb,
            join_bb,
            join_param,
            inner_slot_idx,
            gen_slot,
        })
    }

    fn emit_hit_path(&mut self, h: SiteLookupHandles) {
        let ids = self.ctx.ids;
        let origin = self.origin;
        let cached_raw = emit_slot_get(self.func, h.hit_bb, ids, h.prev_entry, 0, origin);
        let cached_el = emit_read_typed(
            self.func,
            h.hit_bb,
            ids,
            cached_raw,
            self.site.out_ty,
            origin,
        );
        let prev_gen = emit_slot_get(self.func, h.hit_bb, ids, h.prev_entry, h.gen_slot, origin);
        let same_gen = emit_strict_eq(self.func, h.hit_bb, ids, prev_gen, h.gen, origin);
        let hit_stamp_bb = push_empty_block(self.func);
        self.func.blocks[h.hit_bb].term = RTerm::Switch {
            scrut: same_gen,
            scrut_ty: ids.base.bool_ty,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget {
                    block: h.join_bb,
                    args: vec![cached_el],
                },
            }],
            default: BlockTarget::bare(hit_stamp_bb),
        };
        emit_slot_set(
            self.func,
            hit_stamp_bb,
            ids,
            h.prev_entry,
            h.gen_slot,
            h.gen,
            origin,
        );
        emit_inc_state_touched(self.func, ids, hit_stamp_bb, h.state, origin);
        self.func.blocks[hit_stamp_bb].term = RTerm::Goto(BlockTarget {
            block: h.join_bb,
            args: vec![cached_el],
        });
    }

    fn emit_miss_slot_box_setup(
        &mut self,
        h: SiteLookupHandles,
        miss_blocks: &mut Vec<RBlockId>,
    ) -> (RBlockId, MissFrameGuard) {
        if self.site.slot_box_len == 0 {
            if self.site.clear_kc0_on_miss {
                // Clear `$kc[0]` across the miss body so any inner keyed site reached without a
                // `slot_box` (e.g. a shared inner helper or blocked 3-level nested call) sees
                // `undefined` instead of colliding with this outer list's `Map`.
                let u_clear = emit_undefined(self.func, h.miss_bb, self.ctx.ids, self.origin);
                emit_slot_set(
                    self.func,
                    h.miss_bb,
                    self.ctx.ids,
                    h.kc_cell,
                    0,
                    u_clear,
                    self.origin,
                );
                return (h.miss_bb, MissFrameGuard::ClearKc0Only);
            }
            return (h.miss_bb, MissFrameGuard::None);
        }
        let ids = self.ctx.ids;
        let origin = self.origin;
        let pe_is_undef = emit_is_undefined(self.func, h.miss_bb, ids, h.prev_entry_param, origin);
        let alloc_box_bb = push_empty_block(self.func);
        let reuse_box_bb = push_empty_block(self.func);
        let run_nested_bb = push_empty_block(self.func);
        let inner_box_param = self
            .func
            .push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
        self.func.blocks[run_nested_bb].params.push(inner_box_param);
        miss_blocks.extend([alloc_box_bb, reuse_box_bb, run_nested_bb]);
        emit_branch_bool(
            self.func,
            h.miss_bb,
            ids,
            pe_is_undef,
            alloc_box_bb,
            reuse_box_bb,
        );

        let u0 = emit_undefined(self.func, alloc_box_bb, ids, origin);
        let fresh_box = emit_arr_lit(
            self.func,
            alloc_box_bb,
            ids,
            vec![u0; self.site.slot_box_len as usize],
            origin,
        );
        self.func.blocks[alloc_box_bb].term = RTerm::Goto(BlockTarget {
            block: run_nested_bb,
            args: vec![fresh_box],
        });

        let reused_box = emit_slot_get(
            self.func,
            reuse_box_bb,
            ids,
            h.prev_entry_param,
            h.inner_slot_idx,
            origin,
        );
        self.func.blocks[reuse_box_bb].term = RTerm::Goto(BlockTarget {
            block: run_nested_bb,
            args: vec![reused_box],
        });

        let saved_kc1 = emit_slot_get(self.func, run_nested_bb, ids, h.kc_cell, 1, origin);
        let u_clear = emit_undefined(self.func, run_nested_bb, ids, origin);
        emit_slot_set(self.func, run_nested_bb, ids, h.kc_cell, 0, u_clear, origin);
        emit_slot_set(
            self.func,
            run_nested_bb,
            ids,
            h.kc_cell,
            1,
            inner_box_param,
            origin,
        );
        (
            run_nested_bb,
            MissFrameGuard::SlotBox {
                inner_box: inner_box_param,
                saved_kc1,
            },
        )
    }

    fn emit_restore_miss_frame(
        &mut self,
        h: SiteLookupHandles,
        block: RBlockId,
        frame_guard: MissFrameGuard,
    ) {
        match frame_guard {
            MissFrameGuard::None => {}
            MissFrameGuard::ClearKc0Only => {
                emit_slot_set(
                    self.func,
                    block,
                    self.ctx.ids,
                    h.kc_cell,
                    0,
                    h.state,
                    self.origin,
                );
            }
            MissFrameGuard::SlotBox { saved_kc1, .. } => {
                emit_slot_set(
                    self.func,
                    block,
                    self.ctx.ids,
                    h.kc_cell,
                    0,
                    h.state,
                    self.origin,
                );
                emit_slot_set(
                    self.func,
                    block,
                    self.ctx.ids,
                    h.kc_cell,
                    1,
                    saved_kc1,
                    self.origin,
                );
            }
        }
    }

    fn emit_extracted_op(
        &mut self,
        h: SiteLookupHandles,
        cur_run: RBlockId,
        frame_guard: MissFrameGuard,
        item: ExtractedOp,
        miss_blocks: &mut Vec<RBlockId>,
    ) -> RBlockId {
        match item {
            ExtractedOp::Plain(op) => {
                self.func.blocks[cur_run].plain_ops.push(op);
                cur_run
            }
            ExtractedOp::Invoke { op, unwind } => {
                let next_bb = push_empty_block(self.func);
                miss_blocks.push(next_bb);
                let eff_unwind = match frame_guard {
                    MissFrameGuard::None => unwind,
                    MissFrameGuard::ClearKc0Only | MissFrameGuard::SlotBox { .. } => {
                        let tramp = push_empty_block(self.func);
                        miss_blocks.push(tramp);
                        self.emit_restore_miss_frame(h, tramp, frame_guard);
                        self.func.blocks[tramp].term = RTerm::Goto(unwind);
                        BlockTarget::bare(tramp)
                    }
                };
                self.func.blocks[cur_run].term = RTerm::Invoke {
                    op,
                    normal: BlockTarget::bare(next_bb),
                    unwind: eff_unwind,
                };
                next_bb
            }
        }
    }

    fn emit_sunk_regions(
        &mut self,
        h: SiteLookupHandles,
        mut cur_run: RBlockId,
        frame_guard: MissFrameGuard,
        sunk_allocs: Vec<(ExtractedOp, ValueId, &SunkGuardedRegion)>,
        miss_blocks: &mut Vec<RBlockId>,
    ) -> RBlockId {
        for (alloc_op, cond_val, sr) in sunk_allocs {
            cur_run = self.emit_extracted_op(h, cur_run, frame_guard, alloc_op, miss_blocks);
            let after_body_bb = push_empty_block(self.func);
            miss_blocks.push(after_body_bb);
            emit_branch_bool(
                self.func,
                cur_run,
                self.ctx.ids,
                cond_val,
                sr.body_entry,
                after_body_bb,
            );

            for &bb in &sr.body_blocks {
                miss_blocks.push(bb);
                let external_unwind = match &mut self.func.blocks[bb].term {
                    RTerm::Invoke { normal, unwind, .. } => {
                        if normal.block == sr.merge_bb {
                            normal.block = after_body_bb;
                        }
                        if !matches!(frame_guard, MissFrameGuard::None)
                            && !sr.body_blocks.contains(&unwind.block)
                        {
                            Some(unwind.clone())
                        } else {
                            None
                        }
                    }
                    term => {
                        term.for_each_target_mut(|t| {
                            if t.block == sr.merge_bb {
                                t.block = after_body_bb;
                            }
                        });
                        None
                    }
                };
                if let Some(orig_unwind) = external_unwind {
                    let tramp = push_empty_block(self.func);
                    miss_blocks.push(tramp);
                    self.emit_restore_miss_frame(h, tramp, frame_guard);
                    self.func.blocks[tramp].term = RTerm::Goto(orig_unwind);
                    if let RTerm::Invoke { unwind: u_mut, .. } = &mut self.func.blocks[bb].term {
                        *u_mut = BlockTarget::bare(tramp);
                    }
                }
            }
            cur_run = after_body_bb;
        }
        cur_run
    }

    fn emit_memo_ops(
        &mut self,
        h: SiteLookupHandles,
        mut cur_run: RBlockId,
        frame_guard: MissFrameGuard,
        memo_ops: Vec<ExtractedOp>,
        miss_blocks: &mut Vec<RBlockId>,
    ) -> RBlockId {
        for item in memo_ops {
            cur_run = self.emit_extracted_op(h, cur_run, frame_guard, item, miss_blocks);
        }
        self.emit_restore_miss_frame(h, cur_run, frame_guard);
        cur_run
    }

    fn emit_miss_store_and_join(
        &mut self,
        h: SiteLookupHandles,
        cur_run: RBlockId,
        frame_guard: MissFrameGuard,
        saved_key: ValueId,
        saved_deps: &[ValueId],
        miss_blocks: &mut Vec<RBlockId>,
    ) {
        let ids = self.ctx.ids;
        let origin = self.origin;
        let inner_box = match frame_guard {
            MissFrameGuard::SlotBox { inner_box, .. } => Some(inner_box),
            MissFrameGuard::None | MissFrameGuard::ClearKc0Only => None,
        };
        let fresh_out = self
            .func
            .push_value(self.site.out_ty, Carrier::Baseline, origin);
        self.func.blocks[cur_run].plain_ops.push(Op {
            result: Some(fresh_out),
            origin,
            kind: OpKind::Copy(self.site.out_val),
        });

        let write_bb = push_empty_block(self.func);
        let skip_write_bb = push_empty_block(self.func);
        let brand_new_bb = push_empty_block(self.func);
        let update_inplace_bb = push_empty_block(self.func);
        let stamp_inplace_bb = push_empty_block(self.func);
        miss_blocks.extend([
            write_bb,
            skip_write_bb,
            brand_new_bb,
            update_inplace_bb,
            stamp_inplace_bb,
        ]);
        emit_branch_bool(self.func, cur_run, ids, h.no_frame, skip_write_bb, write_bb);

        self.func.blocks[skip_write_bb].term = RTerm::Goto(BlockTarget {
            block: h.join_bb,
            args: vec![fresh_out],
        });

        let gen_w = emit_slot_get(self.func, write_bb, ids, h.state, 1, origin);
        let pe_undef_w = emit_is_undefined(self.func, write_bb, ids, h.prev_entry_param, origin);
        emit_branch_bool(
            self.func,
            write_bb,
            ids,
            pe_undef_w,
            brand_new_bb,
            update_inplace_bb,
        );

        // Brand-new key (`prev_entry === undefined`): allocate packed entry array
        // `[el, site_id, deps..., (inner_box)?, gen]`, `map.set`, `touched++`.
        let site_id_v = emit_const_u32(self.func, brand_new_bb, ids, self.site.site_id, origin);
        let mut entry_elems: Vec<ValueId> =
            Vec::with_capacity(3 + saved_deps.len() + usize::from(inner_box.is_some()));
        entry_elems.push(fresh_out);
        entry_elems.push(site_id_v);
        entry_elems.extend(saved_deps.iter().copied());
        if let Some(inner_box) = inner_box {
            entry_elems.push(inner_box);
        }
        entry_elems.push(gen_w);
        let new_entry = emit_arr_lit(self.func, brand_new_bb, ids, entry_elems, origin);
        let map_w = emit_slot_get(self.func, brand_new_bb, ids, h.state, 0, origin);
        emit_map_set(
            self.func,
            brand_new_bb,
            ids,
            map_w,
            saved_key,
            new_entry,
            origin,
        );
        emit_inc_state_touched(self.func, ids, brand_new_bb, h.state, origin);
        self.func.blocks[brand_new_bb].term = RTerm::Goto(BlockTarget {
            block: h.join_bb,
            args: vec![fresh_out],
        });

        // Existing key miss (`prev_entry !== undefined`, verified matching `length` and `site_id`):
        // mutate `prev_entry` IN PLACE (zero alloc, zero `map.set`!).
        emit_slot_set(
            self.func,
            update_inplace_bb,
            ids,
            h.prev_entry_param,
            0,
            fresh_out,
            origin,
        );
        for (j, &sd) in saved_deps.iter().enumerate() {
            emit_slot_set(
                self.func,
                update_inplace_bb,
                ids,
                h.prev_entry_param,
                2 + j as u32,
                sd,
                origin,
            );
        }
        let prev_gen_w = emit_slot_get(
            self.func,
            update_inplace_bb,
            ids,
            h.prev_entry_param,
            h.gen_slot,
            origin,
        );
        let same_gen_w =
            emit_strict_eq(self.func, update_inplace_bb, ids, prev_gen_w, gen_w, origin);
        self.func.blocks[update_inplace_bb].term = RTerm::Switch {
            scrut: same_gen_w,
            scrut_ty: ids.base.bool_ty,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget {
                    block: h.join_bb,
                    args: vec![fresh_out],
                },
            }],
            default: BlockTarget::bare(stamp_inplace_bb),
        };
        emit_slot_set(
            self.func,
            stamp_inplace_bb,
            ids,
            h.prev_entry_param,
            h.gen_slot,
            gen_w,
            origin,
        );
        emit_inc_state_touched(self.func, ids, stamp_inplace_bb, h.state, origin);
        self.func.blocks[stamp_inplace_bb].term = RTerm::Goto(BlockTarget {
            block: h.join_bb,
            args: vec![fresh_out],
        });
    }
}

// =================================================================================================
// Phase 4: Keyed Callee Cache Instrumentation (`Group`, `SheetRow`, `Line`)
// =================================================================================================

#[derive(Clone, Copy)]
struct CalleeSlotBoxEnv {
    kc_cell: ValueId,
    slot_box: ValueId,
    has_no_box: ValueId,
    entry_prefix_len: usize,
    origin: OriginId,
}

pub(super) fn apply_keyed_callee_cache(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    rcfree: &BTreeSet<TypeId>,
    ids: &SynthIds,
    plan: &KeyedCalleeCachePlan,
) -> Option<()> {
    let ctx = EmitCtx {
        interns,
        heap,
        rcfree,
        ids,
    };
    let origin = plan
        .nested
        .as_ref()
        .and_then(|np| match &np.kind {
            NestedListKind::CalleeCall { block, op_idx, .. } => {
                candidate.blocks[*block].op(*op_idx).map(|o| o.origin)
            }
            NestedListKind::InlineLoop { header, .. } => candidate.blocks[*header]
                .plain_ops
                .first()
                .map(|o| o.origin),
        })
        .or_else(|| {
            candidate.blocks[RBlockId(0)]
                .plain_ops
                .first()
                .map(|o| o.origin)
        })
        .unwrap_or(OriginId(0));

    let orig_doms = Dominators::of(candidate);
    let mut orig_rpo_rank: IndexVec<RBlockId, usize> =
        IndexVec::from_elem(usize::MAX, candidate.blocks.len());
    for (rank, &b_id) in orig_doms.rpo.iter().enumerate() {
        orig_rpo_rank[b_id] = rank;
    }

    // 1. At the start of entry block `RBlockId(0)`, pop `slot_box = $kc[1]` and clear `$kc[1]`.
    let entry_old_ops = std::mem::take(&mut candidate.blocks[RBlockId(0)].plain_ops);
    let kc_cell = emit_keyed_stack_cell(candidate, RBlockId(0), ids, origin);
    let slot_box = emit_slot_get(candidate, RBlockId(0), ids, kc_cell, 1, origin);
    let u_clear = emit_undefined(candidate, RBlockId(0), ids, origin);
    emit_slot_set(candidate, RBlockId(0), ids, kc_cell, 1, u_clear, origin);
    let has_no_box = emit_is_undefined(candidate, RBlockId(0), ids, slot_box, origin);
    let entry_prefix_len = candidate.blocks[RBlockId(0)].plain_ops.len();
    candidate.blocks[RBlockId(0)]
        .plain_ops
        .extend(entry_old_ops);

    let box_env = CalleeSlotBoxEnv {
        kc_cell,
        slot_box,
        has_no_box,
        entry_prefix_len,
        origin,
    };

    // 2. If `plan.nested` is present, wrap `list_call` FIRST (all `sub_scopes` strictly precede
    //    `list_call`, so their block IDs and op indices remain completely unchanged!).
    if let Some(ref np) = plan.nested {
        NestedListEmitter {
            candidate,
            ctx,
            plan: np,
            box_env,
        }
        .emit()?;
    }

    // 3. Apply Form 2 (`SeseRegion`) sub-scopes in DESCENDING `rpo_rank[entry_bb]` order.
    let mut form2_indices: Vec<usize> = plan
        .sub_scopes
        .iter()
        .enumerate()
        .filter_map(|(i, s)| matches!(s.kind, KeyedSubScopeKind::SeseRegion { .. }).then_some(i))
        .collect();
    form2_indices.sort_by_key(|&i| match &plan.sub_scopes[i].kind {
        KeyedSubScopeKind::SeseRegion { entry_bb, .. } => {
            std::cmp::Reverse(orig_rpo_rank[*entry_bb])
        }
        KeyedSubScopeKind::StraightLine { .. } => unreachable!(),
    });

    let mut block_remap: BTreeMap<RBlockId, RBlockId> = BTreeMap::new();
    let mut op_remap: BTreeMap<(RBlockId, usize), usize> = BTreeMap::new();
    let mut val_subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let resolve_block = |mut b: RBlockId, remap: &BTreeMap<RBlockId, RBlockId>| -> RBlockId {
        while let Some(&nxt) = remap.get(&b) {
            b = nxt;
        }
        b
    };

    for idx in form2_indices {
        let scope = &plan.sub_scopes[idx];
        let KeyedSubScopeKind::SeseRegion {
            entry_bb,
            ref entry_keep_ops,
            exit_bb,
            out_is_exit_param,
            ..
        } = scope.kind
        else {
            continue;
        };
        let eff_exit = resolve_block(exit_bb, &block_remap);
        let (post_exit_bb, new_out_opt) = Form2SeseEmitter {
            candidate,
            ctx,
            scope,
            entry_bb,
            entry_keep_ops,
            exit_bb: eff_exit,
            out_is_exit_param,
            box_env,
            val_subst: &val_subst,
            op_remap: &mut op_remap,
        }
        .emit()?;
        block_remap.insert(eff_exit, post_exit_bb);
        if let Some((old_v, new_v)) = new_out_opt {
            val_subst.insert(old_v, new_v);
        }
    }

    // 4. Apply Form 1 (`StraightLine`) sub-scopes.
    let form1_indices: Vec<usize> = plan
        .sub_scopes
        .iter()
        .enumerate()
        .filter_map(|(i, s)| matches!(s.kind, KeyedSubScopeKind::StraightLine { .. }).then_some(i))
        .collect();
    if !form1_indices.is_empty() {
        Form1BatchEmitter {
            candidate,
            ctx,
            all_scopes: &plan.sub_scopes,
            form1_indices: &form1_indices,
            box_env,
            block_remap: &block_remap,
            op_remap: &op_remap,
            val_subst: &val_subst,
        }
        .emit()?;
    }

    Some(())
}

struct NestedListEmitter<'a> {
    candidate: &'a mut Func,
    ctx: EmitCtx<'a>,
    plan: &'a NestedListPlan,
    box_env: CalleeSlotBoxEnv,
}

impl<'a> NestedListEmitter<'a> {
    fn emit(mut self) -> Option<()> {
        match &self.plan.kind {
            NestedListKind::CalleeCall {
                block,
                op_idx,
                is_invoke,
            } => {
                let (check_bb, cont_bb, after_ops, orig_term) =
                    self.emit_frame_push_and_call(*block, *op_idx, *is_invoke)?;
                let fast_ret_bb = self.emit_vec_and_dep_checks(check_bb, cont_bb, &[])?;
                self.candidate.blocks[cont_bb].plain_ops = after_ops;
                self.candidate.blocks[cont_bb].term = orig_term;
                self.intercept_returns(fast_ret_bb);
                Some(())
            }
            NestedListKind::InlineLoop {
                header,
                loop_blocks,
                exit_bb,
            } => {
                let header = *header;
                let exit_bb = *exit_bb;
                let (check_bb, cont_bb, exit_params) =
                    self.emit_frame_push_and_inline_loop(header, loop_blocks, exit_bb)?;
                let fast_ret_bb = self.emit_vec_and_dep_checks(check_bb, cont_bb, &exit_params)?;
                self.candidate.blocks[cont_bb].term = RTerm::Goto(BlockTarget {
                    block: exit_bb,
                    args: exit_params,
                });
                self.intercept_returns(fast_ret_bb);
                Some(())
            }
        }
    }

    /// Emits the nested `$kc[0]` frame push sequence starting at `entry_bb`, returning
    /// `(saved_kc0, run_bb, run_state_param, run_gen_param)`.
    fn emit_nested_frame_push(
        &mut self,
        entry_bb: RBlockId,
    ) -> (ValueId, RBlockId, ValueId, ValueId) {
        let ids = self.ctx.ids;
        let origin = self.box_env.origin;
        let saved_kc0 = emit_slot_get(
            self.candidate,
            entry_bb,
            ids,
            self.box_env.kc_cell,
            0,
            origin,
        );
        let push_bb = push_empty_block(self.candidate);
        let cold_bb = push_empty_block(self.candidate);
        let ready_bb = push_empty_block(self.candidate);
        let state_ready_param =
            self.candidate
                .push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
        self.candidate.blocks[ready_bb]
            .params
            .push(state_ready_param);

        let run_bb = push_empty_block(self.candidate);
        let run_state_param =
            self.candidate
                .push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
        let run_gen_param = self
            .candidate
            .push_value(ids.f64_ty, Carrier::Baseline, origin);
        self.candidate.blocks[run_bb].params.push(run_state_param);
        self.candidate.blocks[run_bb].params.push(run_gen_param);

        let no_box_bb = push_empty_block(self.candidate);
        let u_nostate = emit_undefined(self.candidate, entry_bb, ids, origin);
        let z_nogen = emit_const_f64(self.candidate, entry_bb, ids, 0.0, origin);
        self.candidate.blocks[entry_bb].term = RTerm::Switch {
            scrut: self.box_env.has_no_box,
            scrut_ty: ids.base.bool_ty,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget::bare(no_box_bb),
            }],
            default: BlockTarget::bare(push_bb),
        };
        // Even when called without a parent `slot_box`, clear `$kc[0]` across the inner list so
        // inner keyed sites never collide with an ambient outer `$kc[0]` frame; `saved_kc0` is
        // restored unconditionally on exit and unwind.
        emit_slot_set(
            self.candidate,
            no_box_bb,
            ids,
            self.box_env.kc_cell,
            0,
            u_nostate,
            origin,
        );
        self.candidate.blocks[no_box_bb].term = RTerm::Goto(BlockTarget {
            block: run_bb,
            args: vec![u_nostate, z_nogen],
        });

        // Cold/warm init of persistent `state = [new Map(), 0, 0]` stored in `slot_box[0]`.
        let raw_state = emit_slot_get(
            self.candidate,
            push_bb,
            ids,
            self.box_env.slot_box,
            0,
            origin,
        );
        let no_state = emit_is_undefined(self.candidate, push_bb, ids, raw_state, origin);
        self.candidate.blocks[push_bb].term = RTerm::Switch {
            scrut: no_state,
            scrut_ty: ids.base.bool_ty,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget::bare(cold_bb),
            }],
            default: BlockTarget {
                block: ready_bb,
                args: vec![raw_state],
            },
        };

        let fresh_map = emit_map_new(self.candidate, cold_bb, ids, origin);
        let z0 = emit_const_f64(self.candidate, cold_bb, ids, 0.0, origin);
        let fresh_state = emit_arr_lit(
            self.candidate,
            cold_bb,
            ids,
            vec![fresh_map, z0, z0],
            origin,
        );
        emit_slot_set(
            self.candidate,
            cold_bb,
            ids,
            self.box_env.slot_box,
            0,
            fresh_state,
            origin,
        );
        self.candidate.blocks[cold_bb].term = RTerm::Goto(BlockTarget {
            block: ready_bb,
            args: vec![fresh_state],
        });

        let prev_gen_raw =
            emit_slot_get(self.candidate, ready_bb, ids, state_ready_param, 1, origin);
        let prev_gen_f64 = emit_read_typed(
            self.candidate,
            ready_bb,
            ids,
            prev_gen_raw,
            ids.f64_ty,
            origin,
        );
        let next_gen = emit_f64_inc(self.candidate, ready_bb, ids, prev_gen_f64, origin);
        emit_slot_set(
            self.candidate,
            ready_bb,
            ids,
            state_ready_param,
            1,
            next_gen,
            origin,
        );
        let z_touched = emit_const_f64(self.candidate, ready_bb, ids, 0.0, origin);
        emit_slot_set(
            self.candidate,
            ready_bb,
            ids,
            state_ready_param,
            2,
            z_touched,
            origin,
        );
        emit_slot_set(
            self.candidate,
            ready_bb,
            ids,
            self.box_env.kc_cell,
            0,
            state_ready_param,
            origin,
        );
        self.candidate.blocks[ready_bb].term = RTerm::Goto(BlockTarget {
            block: run_bb,
            args: vec![state_ready_param, next_gen],
        });
        (saved_kc0, run_bb, run_state_param, run_gen_param)
    }

    fn emit_slot_box_frame_pop_and_sweep(
        &mut self,
        post_bb: RBlockId,
        saved_kc0: ValueId,
        run_state_param: ValueId,
        run_gen_param: ValueId,
    ) -> (RBlockId, RBlockId) {
        let ids = self.ctx.ids;
        let origin = self.box_env.origin;
        emit_slot_set(
            self.candidate,
            post_bb,
            ids,
            self.box_env.kc_cell,
            0,
            saved_kc0,
            origin,
        );
        let sweep_bb = push_empty_block(self.candidate);
        let check_bb = push_empty_block(self.candidate);
        let cont_bb = push_empty_block(self.candidate);
        emit_branch_bool(
            self.candidate,
            post_bb,
            ids,
            self.box_env.has_no_box,
            cont_bb,
            sweep_bb,
        );
        emit_nested_bulk_clear_or_sweep(
            self.candidate,
            ids,
            sweep_bb,
            self.box_env.slot_box,
            run_state_param,
            run_gen_param,
            check_bb,
            origin,
        );
        (check_bb, cont_bb)
    }

    fn emit_frame_push_and_call(
        &mut self,
        lc_bb: RBlockId,
        raw_lc_oi: usize,
        is_invoke: bool,
    ) -> Option<(RBlockId, RBlockId, Vec<Op>, RTerm)> {
        let ids = self.ctx.ids;
        let origin = self.box_env.origin;
        let lc_oi = if lc_bb == RBlockId(0) {
            raw_lc_oi + self.box_env.entry_prefix_len
        } else {
            raw_lc_oi
        };

        let (lc_extracted, after_ops, orig_term) =
            split_call_op_out(self.candidate, lc_bb, lc_oi, is_invoke)?;

        let (saved_kc0, run_bb, run_state_param, run_gen_param) =
            self.emit_nested_frame_push(lc_bb);

        let post_lc_bb = push_empty_block(self.candidate);
        match lc_extracted {
            ExtractedOp::Plain(op) => {
                self.candidate.blocks[run_bb].plain_ops.push(op);
                self.candidate.blocks[run_bb].term = RTerm::Goto(BlockTarget::bare(post_lc_bb));
            }
            ExtractedOp::Invoke { op, unwind } => {
                let tramp = push_empty_block(self.candidate);
                emit_slot_set(
                    self.candidate,
                    tramp,
                    ids,
                    self.box_env.kc_cell,
                    0,
                    saved_kc0,
                    origin,
                );
                self.candidate.blocks[tramp].term = RTerm::Goto(unwind);
                self.candidate.blocks[run_bb].term = RTerm::Invoke {
                    op,
                    normal: BlockTarget::bare(post_lc_bb),
                    unwind: BlockTarget::bare(tramp),
                };
            }
        }

        let (check_bb, cont_bb) = self.emit_slot_box_frame_pop_and_sweep(
            post_lc_bb,
            saved_kc0,
            run_state_param,
            run_gen_param,
        );
        Some((check_bb, cont_bb, after_ops, orig_term))
    }

    fn emit_frame_push_and_inline_loop(
        &mut self,
        header: RBlockId,
        loop_blocks: &BTreeSet<RBlockId>,
        exit_bb: RBlockId,
    ) -> Option<(RBlockId, RBlockId, Vec<ValueId>)> {
        let ids = self.ctx.ids;
        let origin = self.box_env.origin;
        if header == RBlockId(0) || !loop_blocks.contains(&header) || loop_blocks.contains(&exit_bb)
        {
            return None;
        }
        let cfg = Cfg::of(self.candidate);
        let outside_preds: Vec<RBlockId> = cfg
            .reachable_preds(header)
            .filter(|p| !loop_blocks.contains(p))
            .collect();
        if outside_preds.is_empty()
            || !cfg
                .reachable_preds(exit_bb)
                .all(|p| loop_blocks.contains(&p))
        {
            return None;
        }
        let can_reach_ret = super::super::common::can_reach_return(self.candidate);

        // Validate all edges leaving `loop_blocks` before mutating the CFG: normal exits must
        // uniquely target `exit_bb`, while unwind edges and cold non-returning exits (e.g. slice
        // bounds / capacity overflow panic blocks) restore `$kc[0] = saved_kc0` via trampolines.
        let mut restore_targets: BTreeSet<RBlockId> = BTreeSet::new();
        let mut saw_normal_exit = false;
        for &lb in loop_blocks {
            match &self.candidate.blocks[lb].term {
                RTerm::Invoke { normal, unwind, .. } => {
                    if !loop_blocks.contains(&unwind.block) {
                        restore_targets.insert(unwind.block);
                    }
                    if !loop_blocks.contains(&normal.block) {
                        if normal.block == exit_bb {
                            saw_normal_exit = true;
                        } else if !can_reach_ret[normal.block.0 as usize] {
                            restore_targets.insert(normal.block);
                        } else {
                            return None;
                        }
                    }
                }
                term => {
                    let mut bad_exit = false;
                    term.for_each_target(|t| {
                        if !loop_blocks.contains(&t.block) {
                            if t.block == exit_bb {
                                saw_normal_exit = true;
                            } else if !can_reach_ret[t.block.0 as usize] {
                                restore_targets.insert(t.block);
                            } else {
                                bad_exit = true;
                            }
                        }
                    });
                    if bad_exit {
                        return None;
                    }
                }
            }
        }
        if !saw_normal_exit {
            return None;
        }

        // Redirect all outside edges entering `header` through `pre_bb` so `$kc[0]` push dominates
        // `header`, every loop block, and every loop exit trampoline.
        let pre_bb = push_empty_block(self.candidate);
        let header_param_tys: Vec<TypeId> = self.candidate.blocks[header]
            .params
            .iter()
            .map(|&p| self.candidate.values[p].ty)
            .collect();
        let mut pre_params = Vec::with_capacity(header_param_tys.len());
        for pty in header_param_tys {
            let pv = self.candidate.push_value(pty, Carrier::Baseline, origin);
            self.candidate.blocks[pre_bb].params.push(pv);
            pre_params.push(pv);
        }
        for &op_bb in &outside_preds {
            self.candidate.blocks[op_bb].term.for_each_target_mut(|t| {
                if t.block == header {
                    t.block = pre_bb;
                }
            });
        }

        let (saved_kc0, run_bb, run_state_param, run_gen_param) =
            self.emit_nested_frame_push(pre_bb);
        self.candidate.blocks[run_bb].term = RTerm::Goto(BlockTarget {
            block: header,
            args: pre_params,
        });

        // Redirect every edge leaving `loop_blocks`: unwind & cold non-returning exits restore
        // `$kc[0]` only; normal edges (uniquely targeting `exit_bb`) restore `$kc[0]`, sweep stale
        // entries, and flow into `check_bb` -> `cont_bb` -> `exit_bb`.
        let post_loop_bb = push_empty_block(self.candidate);
        let exit_param_tys: Vec<TypeId> = self.candidate.blocks[exit_bb]
            .params
            .iter()
            .map(|&p| self.candidate.values[p].ty)
            .collect();
        let mut exit_params = Vec::with_capacity(exit_param_tys.len());
        for pty in exit_param_tys {
            let pv = self.candidate.push_value(pty, Carrier::Baseline, origin);
            self.candidate.blocks[post_loop_bb].params.push(pv);
            exit_params.push(pv);
        }

        let mut unwind_tramps: BTreeMap<RBlockId, RBlockId> = BTreeMap::new();
        for utb in restore_targets {
            let tr = push_empty_block(self.candidate);
            let ptys: Vec<TypeId> = self.candidate.blocks[utb]
                .params
                .iter()
                .map(|&p| self.candidate.values[p].ty)
                .collect();
            let mut tparams = Vec::with_capacity(ptys.len());
            for pty in ptys {
                let pv = self.candidate.push_value(pty, Carrier::Baseline, origin);
                self.candidate.blocks[tr].params.push(pv);
                tparams.push(pv);
            }
            emit_slot_set(
                self.candidate,
                tr,
                ids,
                self.box_env.kc_cell,
                0,
                saved_kc0,
                origin,
            );
            self.candidate.blocks[tr].term = RTerm::Goto(BlockTarget {
                block: utb,
                args: tparams,
            });
            unwind_tramps.insert(utb, tr);
        }

        for &lb in loop_blocks {
            match &mut self.candidate.blocks[lb].term {
                RTerm::Invoke { normal, unwind, .. } => {
                    if !loop_blocks.contains(&unwind.block) {
                        unwind.block = *unwind_tramps.get(&unwind.block)?;
                    }
                    if !loop_blocks.contains(&normal.block) {
                        if normal.block == exit_bb {
                            normal.block = post_loop_bb;
                        } else {
                            normal.block = *unwind_tramps.get(&normal.block)?;
                        }
                    }
                }
                term => {
                    let mut missing_tramp = false;
                    term.for_each_target_mut(|t| {
                        if !loop_blocks.contains(&t.block) {
                            if t.block == exit_bb {
                                t.block = post_loop_bb;
                            } else if let Some(&tr) = unwind_tramps.get(&t.block) {
                                t.block = tr;
                            } else {
                                missing_tramp = true;
                            }
                        }
                    });
                    if missing_tramp {
                        return None;
                    }
                }
            }
        }

        let (check_bb, cont_bb) = self.emit_slot_box_frame_pop_and_sweep(
            post_loop_bb,
            saved_kc0,
            run_state_param,
            run_gen_param,
        );
        Some((check_bb, cont_bb, exit_params))
    }

    fn emit_vec_and_dep_checks(
        &mut self,
        check_bb: RBlockId,
        cont_bb: RBlockId,
        exit_params: &[ValueId],
    ) -> Option<RBlockId> {
        let ids = self.ctx.ids;
        let origin = self.box_env.origin;
        let ret_ty = self.candidate.sig.result;

        let cur_vec_val = match self.plan.vec_src {
            NestedVecSrc::Value(v) => v,
            NestedVecSrc::ExitParam(pos) => *exit_params.get(pos)?,
            NestedVecSrc::Cell(c) => {
                let loaded = self
                    .candidate
                    .push_value(self.plan.vec_ty, Carrier::Baseline, origin);
                self.candidate.blocks[check_bb].plain_ops.push(Op {
                    result: Some(loaded),
                    origin,
                    kind: OpKind::CellLoad(c),
                });
                loaded
            }
            NestedVecSrc::RefDeref(r) => {
                let derefed =
                    self.candidate
                        .push_value(self.plan.vec_ty, Carrier::Baseline, origin);
                self.candidate.blocks[check_bb].plain_ops.push(Op {
                    result: Some(derefed),
                    origin,
                    kind: OpKind::Deref(r),
                });
                derefed
            }
        };
        let prev_vec_raw = emit_slot_get(
            self.candidate,
            check_bb,
            ids,
            self.box_env.slot_box,
            1,
            origin,
        );
        let prev_el_raw = emit_slot_get(
            self.candidate,
            check_bb,
            ids,
            self.box_env.slot_box,
            2,
            origin,
        );
        let no_prev_vec = emit_is_undefined(self.candidate, check_bb, ids, prev_vec_raw, origin);
        let chk_el_bb = push_empty_block(self.candidate);
        let update_vec_bb = push_empty_block(self.candidate);
        emit_branch_bool(
            self.candidate,
            check_bb,
            ids,
            no_prev_vec,
            update_vec_bb,
            chk_el_bb,
        );

        let no_prev_el = emit_is_undefined(self.candidate, chk_el_bb, ids, prev_el_raw, origin);
        let chk_vec_eq_bb = push_empty_block(self.candidate);
        emit_branch_bool(
            self.candidate,
            chk_el_bb,
            ids,
            no_prev_el,
            update_vec_bb,
            chk_vec_eq_bb,
        );

        let chk_deps_bb = push_empty_block(self.candidate);
        let fast_ret_bb = push_empty_block(self.candidate);
        let prev_vec_val = emit_raw_from_js(
            self.candidate,
            chk_vec_eq_bb,
            ids,
            prev_vec_raw,
            self.plan.vec_ty,
            origin,
        );
        let mut eq_ctx = EqSynthCtx {
            func: self.candidate,
            interns: self.ctx.interns,
            heap: self.ctx.heap,
            rcfree: self.ctx.rcfree,
            ids,
            origin,
        };
        if !emit_structural_eq(
            &mut eq_ctx,
            chk_vec_eq_bb,
            EqPair {
                ty: self.plan.vec_ty,
                lhs: prev_vec_val,
                rhs: cur_vec_val,
            },
            EqTargets {
                on_eq: chk_deps_bb,
                on_ne: update_vec_bb,
            },
        ) {
            return None;
        }

        if self.plan.extra_deps.is_empty() {
            self.candidate.blocks[chk_deps_bb].term = RTerm::Goto(BlockTarget::bare(fast_ret_bb));
        } else {
            emit_slot_dep_check_chain(
                self.candidate,
                self.ctx,
                &SlotDepCheckSpec {
                    container: self.box_env.slot_box,
                    base_slot: 3,
                    deps: &self.plan.extra_deps,
                    first_cmp_bb: chk_deps_bb,
                    hit_bb: fast_ret_bb,
                    miss_bb: update_vec_bb,
                    origin,
                },
            )?;
        }

        let cached_ret = emit_read_typed(
            self.candidate,
            fast_ret_bb,
            ids,
            prev_el_raw,
            ret_ty,
            origin,
        );
        self.candidate.blocks[fast_ret_bb].term = RTerm::Return(Some(cached_ret));

        // Clear cached returned element (`slot_box[2] = undefined`) BEFORE storing the new `vec`
        // and `extra_deps`: if code after the loop throws/panics, React's synchronous render retry
        // must observe `slot_box[2] === undefined` and re-execute (re-throwing) instead of hitting
        // `fast_ret_bb` with the newly written deps and returning the previous render's stale DOM.
        let u_clear_el = emit_undefined(self.candidate, update_vec_bb, ids, origin);
        emit_slot_set(
            self.candidate,
            update_vec_bb,
            ids,
            self.box_env.slot_box,
            2,
            u_clear_el,
            origin,
        );
        let packed_vec = emit_raw_to_js(self.candidate, update_vec_bb, ids, cur_vec_val, origin);
        emit_slot_set(
            self.candidate,
            update_vec_bb,
            ids,
            self.box_env.slot_box,
            1,
            packed_vec,
            origin,
        );
        let saved_extra = emit_copy_or_pack_deps(
            self.candidate,
            self.ctx,
            update_vec_bb,
            &self.plan.extra_deps,
            origin,
        );
        for (j, sv) in saved_extra.into_iter().enumerate() {
            emit_slot_set(
                self.candidate,
                update_vec_bb,
                ids,
                self.box_env.slot_box,
                3 + j as u32,
                sv,
                origin,
            );
        }
        self.candidate.blocks[update_vec_bb].term = RTerm::Goto(BlockTarget::bare(cont_bb));
        Some(fast_ret_bb)
    }

    fn intercept_returns(&mut self, fast_ret_bb: RBlockId) {
        let ids = self.ctx.ids;
        let origin = self.box_env.origin;
        let ret_ty = self.candidate.sig.result;
        let doms = Dominators::of(self.candidate);
        let ret_bbs: Vec<(RBlockId, ValueId)> = self
            .candidate
            .blocks
            .iter_enumerated()
            .filter_map(|(bi, blk)| {
                if bi == fast_ret_bb || !doms.is_reachable(bi) {
                    return None;
                }
                match blk.term {
                    RTerm::Return(Some(rv)) => Some((bi, rv)),
                    _ => None,
                }
            })
            .collect();
        for (rbi, rv) in ret_bbs {
            let store_el_bb = push_empty_block(self.candidate);
            let do_ret_bb = push_empty_block(self.candidate);
            emit_branch_bool(
                self.candidate,
                rbi,
                ids,
                self.box_env.has_no_box,
                do_ret_bb,
                store_el_bb,
            );
            let rv_copy = self.candidate.push_value(ret_ty, Carrier::Baseline, origin);
            self.candidate.blocks[store_el_bb].plain_ops.push(Op {
                result: Some(rv_copy),
                origin,
                kind: OpKind::Copy(rv),
            });
            emit_slot_set(
                self.candidate,
                store_el_bb,
                ids,
                self.box_env.slot_box,
                2,
                rv_copy,
                origin,
            );
            self.candidate.blocks[store_el_bb].term = RTerm::Goto(BlockTarget::bare(do_ret_bb));
            self.candidate.blocks[do_ret_bb].term = RTerm::Return(Some(rv));
        }
    }
}

fn subst_dep(dep: &KeyedDep, subst: &BTreeMap<ValueId, ValueId>) -> KeyedDep {
    let map_v = |v: ValueId| subst.get(&v).copied().unwrap_or(v);
    match *dep {
        KeyedDep::Val(v, ty) => KeyedDep::Val(map_v(v), ty),
        KeyedDep::CellLoad(c, ty) => KeyedDep::CellLoad(c, ty),
        KeyedDep::RefDeref(v, ty) => KeyedDep::RefDeref(map_v(v), ty),
        KeyedDep::ClosureUpvar {
            base,
            field,
            field_ty,
            deref_ty,
        } => KeyedDep::ClosureUpvar {
            base: map_v(base),
            field,
            field_ty,
            deref_ty,
        },
        KeyedDep::DiamondArmTag(i) => KeyedDep::DiamondArmTag(i),
        KeyedDep::GuardedCond(i) => KeyedDep::GuardedCond(i),
    }
}

struct Form2SeseEmitter<'a> {
    candidate: &'a mut Func,
    ctx: EmitCtx<'a>,
    scope: &'a KeyedSubScope,
    entry_bb: RBlockId,
    entry_keep_ops: &'a BTreeSet<usize>,
    exit_bb: RBlockId,
    out_is_exit_param: bool,
    box_env: CalleeSlotBoxEnv,
    val_subst: &'a BTreeMap<ValueId, ValueId>,
    op_remap: &'a mut BTreeMap<(RBlockId, usize), usize>,
}

struct Form2Split {
    region_entry_bb: RBlockId,
    post_exit_bb: RBlockId,
    miss_out_val: ValueId,
    new_out_opt: Option<(ValueId, ValueId)>,
}

struct Form2HitCheck {
    mat_deps: Vec<(ValueId, TypeId)>,
    out_slot: u32,
    miss_prep_bb: RBlockId,
}

impl<'a> Form2SeseEmitter<'a> {
    fn emit(mut self) -> Option<(RBlockId, Option<(ValueId, ValueId)>)> {
        let split = self.split_entry_and_exit()?;
        let check = self.emit_check_and_hit(split.post_exit_bb)?;
        self.emit_miss_and_store(
            split.region_entry_bb,
            split.post_exit_bb,
            check.miss_prep_bb,
            split.miss_out_val,
            check.out_slot,
            &check.mat_deps,
        );
        if let Some((old_v, new_v)) = split.new_out_opt {
            apply_dominated_val_subst(self.candidate, split.post_exit_bb, old_v, new_v);
        }
        Some((split.post_exit_bb, split.new_out_opt))
    }

    fn split_entry_and_exit(&mut self) -> Option<Form2Split> {
        let origin = self.box_env.origin;
        let prefix_len = if self.entry_bb == RBlockId(0) {
            self.box_env.entry_prefix_len
        } else {
            0
        };

        // Partition `entry_bb.plain_ops`: keep entry prefix + `entry_keep_ops` before the cache
        // check, move remaining ops + `entry_bb.term` into `region_entry_bb`.
        let orig_entry_ops = std::mem::take(&mut self.candidate.blocks[self.entry_bb].plain_ops);
        let mut kept_entry_ops = Vec::with_capacity(prefix_len + self.entry_keep_ops.len());
        let mut region_entry_ops = Vec::with_capacity(orig_entry_ops.len());
        for (i, op) in orig_entry_ops.into_iter().enumerate() {
            if i < prefix_len {
                kept_entry_ops.push(op);
            } else {
                let orig_oi = i - prefix_len;
                if self.entry_keep_ops.contains(&orig_oi) {
                    self.op_remap
                        .insert((self.entry_bb, orig_oi), kept_entry_ops.len());
                    kept_entry_ops.push(op);
                } else {
                    region_entry_ops.push(op);
                }
            }
        }
        let entry_orig_term = std::mem::replace(
            &mut self.candidate.blocks[self.entry_bb].term,
            RTerm::Unreachable,
        );
        self.candidate.blocks[self.entry_bb].plain_ops = kept_entry_ops;

        let region_entry_bb = push_empty_block(self.candidate);
        self.candidate.blocks[region_entry_bb].plain_ops = region_entry_ops;
        self.candidate.blocks[region_entry_bb].term = entry_orig_term;

        // Move `exit_bb`'s original ops & term into `post_exit_bb`.
        let exit_orig_ops = std::mem::take(&mut self.candidate.blocks[self.exit_bb].plain_ops);
        let exit_orig_term = std::mem::replace(
            &mut self.candidate.blocks[self.exit_bb].term,
            RTerm::Unreachable,
        );
        let post_exit_bb = push_empty_block(self.candidate);
        self.candidate.blocks[post_exit_bb].plain_ops = exit_orig_ops;
        self.candidate.blocks[post_exit_bb].term = exit_orig_term;

        let (miss_out_val, new_out_opt) = if self.out_is_exit_param {
            let orig_param = self.candidate.blocks[self.exit_bb].params.pop()?;
            let miss_p = self
                .candidate
                .push_value(self.scope.out_ty, Carrier::Baseline, origin);
            self.candidate.blocks[self.exit_bb].params.push(miss_p);
            self.candidate.blocks[post_exit_bb].params.push(orig_param);
            (miss_p, None)
        } else {
            let join_out = self
                .candidate
                .push_value(self.scope.out_ty, Carrier::Baseline, origin);
            self.candidate.blocks[post_exit_bb].params.push(join_out);
            let eff_out = self
                .val_subst
                .get(&self.scope.out_val)
                .copied()
                .unwrap_or(self.scope.out_val);
            (eff_out, Some((eff_out, join_out)))
        };

        Some(Form2Split {
            region_entry_bb,
            post_exit_bb,
            miss_out_val,
            new_out_opt,
        })
    }

    fn emit_check_and_hit(&mut self, post_exit_bb: RBlockId) -> Option<Form2HitCheck> {
        let ids = self.ctx.ids;
        let origin = self.box_env.origin;
        let mut mat_deps: Vec<(ValueId, TypeId)> = Vec::with_capacity(self.scope.deps.len());
        for dep in &self.scope.deps {
            let eff_dep = subst_dep(dep, self.val_subst);
            mat_deps.push(materialize_keyed_dep(
                self.candidate,
                self.ctx,
                self.entry_bb,
                &eff_dep,
                (&[], &[]),
                origin,
            )?);
        }

        let out_slot = self.scope.base_slot + mat_deps.len() as u32;
        let chk_out_bb = push_empty_block(self.candidate);
        let hit_bb = push_empty_block(self.candidate);
        let miss_prep_bb = push_empty_block(self.candidate);
        emit_branch_bool(
            self.candidate,
            self.entry_bb,
            ids,
            self.box_env.has_no_box,
            miss_prep_bb,
            chk_out_bb,
        );

        let cached_out_raw = emit_slot_get(
            self.candidate,
            chk_out_bb,
            ids,
            self.box_env.slot_box,
            out_slot,
            origin,
        );
        let out_undef = emit_is_undefined(self.candidate, chk_out_bb, ids, cached_out_raw, origin);
        let first_cmp_bb = if mat_deps.is_empty() {
            hit_bb
        } else {
            push_empty_block(self.candidate)
        };
        emit_branch_bool(
            self.candidate,
            chk_out_bb,
            ids,
            out_undef,
            miss_prep_bb,
            first_cmp_bb,
        );

        if !mat_deps.is_empty() {
            emit_slot_dep_check_chain(
                self.candidate,
                self.ctx,
                &SlotDepCheckSpec {
                    container: self.box_env.slot_box,
                    base_slot: self.scope.base_slot,
                    deps: &mat_deps,
                    first_cmp_bb,
                    hit_bb,
                    miss_bb: miss_prep_bb,
                    origin,
                },
            )?;
        }

        let cached_out = if self.scope.use_raw_js {
            emit_raw_from_js(
                self.candidate,
                hit_bb,
                ids,
                cached_out_raw,
                self.scope.out_ty,
                origin,
            )
        } else {
            emit_read_typed(
                self.candidate,
                hit_bb,
                ids,
                cached_out_raw,
                self.scope.out_ty,
                origin,
            )
        };
        self.candidate.blocks[hit_bb].term = RTerm::Goto(BlockTarget {
            block: post_exit_bb,
            args: vec![cached_out],
        });

        Some(Form2HitCheck {
            mat_deps,
            out_slot,
            miss_prep_bb,
        })
    }

    fn emit_miss_and_store(
        &mut self,
        region_entry_bb: RBlockId,
        post_exit_bb: RBlockId,
        miss_prep_bb: RBlockId,
        miss_out_val: ValueId,
        out_slot: u32,
        mat_deps: &[(ValueId, TypeId)],
    ) {
        let ids = self.ctx.ids;
        let origin = self.box_env.origin;
        let saved_deps =
            emit_copy_or_pack_deps(self.candidate, self.ctx, miss_prep_bb, mat_deps, origin);
        self.candidate.blocks[miss_prep_bb].term = RTerm::Goto(BlockTarget::bare(region_entry_bb));

        let store_bb = push_empty_block(self.candidate);
        let done_miss_bb = push_empty_block(self.candidate);
        emit_branch_bool(
            self.candidate,
            self.exit_bb,
            ids,
            self.box_env.has_no_box,
            done_miss_bb,
            store_bb,
        );

        for (j, &sd) in saved_deps.iter().enumerate() {
            emit_slot_set(
                self.candidate,
                store_bb,
                ids,
                self.box_env.slot_box,
                self.scope.base_slot + j as u32,
                sd,
                origin,
            );
        }
        let packed_out = if self.scope.use_raw_js {
            emit_raw_to_js(self.candidate, store_bb, ids, miss_out_val, origin)
        } else {
            let c = self
                .candidate
                .push_value(self.scope.out_ty, Carrier::Baseline, origin);
            self.candidate.blocks[store_bb].plain_ops.push(Op {
                result: Some(c),
                origin,
                kind: OpKind::Copy(miss_out_val),
            });
            c
        };
        emit_slot_set(
            self.candidate,
            store_bb,
            ids,
            self.box_env.slot_box,
            out_slot,
            packed_out,
            origin,
        );
        self.candidate.blocks[store_bb].term = RTerm::Goto(BlockTarget::bare(done_miss_bb));
        self.candidate.blocks[done_miss_bb].term = RTerm::Goto(BlockTarget {
            block: post_exit_bb,
            args: vec![miss_out_val],
        });
    }
}

struct Form1BatchEmitter<'a> {
    candidate: &'a mut Func,
    ctx: EmitCtx<'a>,
    all_scopes: &'a [KeyedSubScope],
    form1_indices: &'a [usize],
    box_env: CalleeSlotBoxEnv,
    block_remap: &'a BTreeMap<RBlockId, RBlockId>,
    op_remap: &'a BTreeMap<(RBlockId, usize), usize>,
    val_subst: &'a BTreeMap<ValueId, ValueId>,
}

impl<'a> Form1BatchEmitter<'a> {
    fn resolve_loc(&self, (b, o): (RBlockId, usize)) -> (RBlockId, usize) {
        let mut cur = b;
        while let Some(&nxt) = self.block_remap.get(&cur) {
            cur = nxt;
        }
        let adj_o = if let Some(&mapped) = self.op_remap.get(&(b, o)) {
            mapped
        } else if b == RBlockId(0) && cur == RBlockId(0) {
            o + self.box_env.entry_prefix_len
        } else {
            o
        };
        (cur, adj_o)
    }

    fn emit(mut self) -> Option<()> {
        let orig_plain_len: IndexVec<RBlockId, usize> = self
            .candidate
            .blocks
            .iter()
            .map(|b| b.plain_ops.len())
            .collect();
        let mut removed_by_block: BTreeMap<RBlockId, BTreeSet<usize>> = BTreeMap::new();
        let mut anchor_by_block: BTreeMap<RBlockId, Vec<(usize, usize)>> = BTreeMap::new();

        for &s_idx in self.form1_indices {
            let KeyedSubScopeKind::StraightLine {
                anchor_block,
                anchor_oi,
                ref slice_ops,
                ref noop_drops_to_erase,
                ..
            } = self.all_scopes[s_idx].kind
            else {
                continue;
            };
            let (ab, aoi) = self.resolve_loc((anchor_block, anchor_oi));
            for &loc in slice_ops {
                let (sb, so) = self.resolve_loc(loc);
                removed_by_block.entry(sb).or_default().insert(so);
            }
            for &loc in noop_drops_to_erase {
                let (db, do_) = self.resolve_loc(loc);
                removed_by_block.entry(db).or_default().insert(do_);
            }
            anchor_by_block.entry(ab).or_default().push((aoi, s_idx));
        }
        for list in anchor_by_block.values_mut() {
            list.sort_by_key(|&(aoi, _)| aoi);
        }

        let mut extracted =
            extract_ops_from_blocks(self.candidate, &orig_plain_len, &removed_by_block)?;
        let mut global_val_subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        let mut protected_miss_blocks: BTreeSet<RBlockId> = BTreeSet::new();

        for (orig_bb, anchors) in anchor_by_block {
            let rem_set = removed_by_block.get(&orig_bb);
            let old_kept = std::mem::take(&mut self.candidate.blocks[orig_bb].plain_ops);
            let orig_term =
                std::mem::replace(&mut self.candidate.blocks[orig_bb].term, RTerm::Unreachable);

            let mut kept_with_orig_oi: Vec<(usize, Op)> = Vec::with_capacity(old_kept.len());
            let mut kept_iter = old_kept.into_iter();
            for oi in 0..orig_plain_len[orig_bb] {
                if rem_set.is_some_and(|r| r.contains(&oi)) {
                    continue;
                }
                kept_with_orig_oi.push((oi, kept_iter.next()?));
            }

            let mut cur_bb = orig_bb;
            let mut kept_cursor = 0usize;
            let last_s_idx = anchors.last()?.1;
            for &(anchor_oi, s_idx) in &anchors {
                let scope = &self.all_scopes[s_idx];
                let KeyedSubScopeKind::StraightLine {
                    anchor_is_invoke,
                    ref slice_ops,
                    ..
                } = scope.kind
                else {
                    continue;
                };
                while kept_cursor < kept_with_orig_oi.len()
                    && kept_with_orig_oi[kept_cursor].0 < anchor_oi
                {
                    self.candidate.blocks[cur_bb]
                        .plain_ops
                        .push(kept_with_orig_oi[kept_cursor].1.clone());
                    kept_cursor += 1;
                }

                let mut memo_ops: Vec<ExtractedOp> = Vec::with_capacity(slice_ops.len());
                for &loc in slice_ops {
                    memo_ops.push(extracted.remove(&self.resolve_loc(loc))?);
                }
                let join_goto = if anchor_is_invoke && s_idx == last_s_idx {
                    match &orig_term {
                        RTerm::Goto(t) => Some(t.clone()),
                        _ => return None,
                    }
                } else {
                    None
                };

                let (join_bb, eff_out, join_param) = self.emit_single_scope(
                    cur_bb,
                    scope,
                    memo_ops,
                    join_goto,
                    &mut protected_miss_blocks,
                )?;
                global_val_subst.insert(eff_out, join_param);
                cur_bb = join_bb;
            }

            while kept_cursor < kept_with_orig_oi.len() {
                self.candidate.blocks[cur_bb]
                    .plain_ops
                    .push(kept_with_orig_oi[kept_cursor].1.clone());
                kept_cursor += 1;
            }
            let last_was_invoke = matches!(
                self.all_scopes[last_s_idx].kind,
                KeyedSubScopeKind::StraightLine {
                    anchor_is_invoke: true,
                    ..
                }
            );
            if !last_was_invoke {
                self.candidate.blocks[cur_bb].term = orig_term;
            }
        }

        apply_global_val_subst(self.candidate, &global_val_subst, &protected_miss_blocks);
        Some(())
    }

    fn emit_single_scope(
        &mut self,
        cur_bb: RBlockId,
        scope: &KeyedSubScope,
        memo_ops: Vec<ExtractedOp>,
        join_goto: Option<BlockTarget>,
        protected_miss_blocks: &mut BTreeSet<RBlockId>,
    ) -> Option<(RBlockId, ValueId, ValueId)> {
        let ids = self.ctx.ids;
        let origin = memo_ops.last().map_or(OriginId(0), ExtractedOp::origin);
        let mut mat_deps: Vec<(ValueId, TypeId)> = Vec::with_capacity(scope.deps.len());
        for dep in &scope.deps {
            let eff_dep = subst_dep(dep, self.val_subst);
            mat_deps.push(materialize_keyed_dep(
                self.candidate,
                self.ctx,
                cur_bb,
                &eff_dep,
                (&[], &[]),
                origin,
            )?);
        }
        let out_slot = scope.base_slot + mat_deps.len() as u32;
        let chk_out_bb = push_empty_block(self.candidate);
        let hit_bb = push_empty_block(self.candidate);
        let miss_bb = push_empty_block(self.candidate);
        let join_bb = push_empty_block(self.candidate);
        let join_param = self
            .candidate
            .push_value(scope.out_ty, Carrier::Baseline, origin);
        self.candidate.blocks[join_bb].params.push(join_param);
        if let Some(target) = join_goto {
            self.candidate.blocks[join_bb].term = RTerm::Goto(target);
        }

        emit_branch_bool(
            self.candidate,
            cur_bb,
            ids,
            self.box_env.has_no_box,
            miss_bb,
            chk_out_bb,
        );

        let cached_out_raw = emit_slot_get(
            self.candidate,
            chk_out_bb,
            ids,
            self.box_env.slot_box,
            out_slot,
            origin,
        );
        let out_undef = emit_is_undefined(self.candidate, chk_out_bb, ids, cached_out_raw, origin);
        let first_cmp_bb = if mat_deps.is_empty() {
            hit_bb
        } else {
            push_empty_block(self.candidate)
        };
        emit_branch_bool(
            self.candidate,
            chk_out_bb,
            ids,
            out_undef,
            miss_bb,
            first_cmp_bb,
        );

        if !mat_deps.is_empty() {
            emit_slot_dep_check_chain(
                self.candidate,
                self.ctx,
                &SlotDepCheckSpec {
                    container: self.box_env.slot_box,
                    base_slot: scope.base_slot,
                    deps: &mat_deps,
                    first_cmp_bb,
                    hit_bb,
                    miss_bb,
                    origin,
                },
            )?;
        }

        let cached_out = if scope.use_raw_js {
            emit_raw_from_js(
                self.candidate,
                hit_bb,
                ids,
                cached_out_raw,
                scope.out_ty,
                origin,
            )
        } else {
            emit_read_typed(
                self.candidate,
                hit_bb,
                ids,
                cached_out_raw,
                scope.out_ty,
                origin,
            )
        };
        self.candidate.blocks[hit_bb].term = RTerm::Goto(BlockTarget {
            block: join_bb,
            args: vec![cached_out],
        });

        protected_miss_blocks.insert(miss_bb);
        let saved_deps =
            emit_copy_or_pack_deps(self.candidate, self.ctx, miss_bb, &mat_deps, origin);

        let mut cur_run = miss_bb;
        for item in memo_ops {
            match item {
                ExtractedOp::Plain(op) => self.candidate.blocks[cur_run].plain_ops.push(op),
                ExtractedOp::Invoke { op, unwind } => {
                    let next_bb = push_empty_block(self.candidate);
                    protected_miss_blocks.insert(next_bb);
                    self.candidate.blocks[cur_run].term = RTerm::Invoke {
                        op,
                        normal: BlockTarget::bare(next_bb),
                        unwind,
                    };
                    cur_run = next_bb;
                }
            }
        }

        let eff_out = self
            .val_subst
            .get(&scope.out_val)
            .copied()
            .unwrap_or(scope.out_val);
        let fresh_out = self
            .candidate
            .push_value(scope.out_ty, Carrier::Baseline, origin);
        self.candidate.blocks[cur_run].plain_ops.push(Op {
            result: Some(fresh_out),
            origin,
            kind: OpKind::Copy(eff_out),
        });

        let write_bb = push_empty_block(self.candidate);
        let skip_write_bb = push_empty_block(self.candidate);
        protected_miss_blocks.extend([write_bb, skip_write_bb]);
        emit_branch_bool(
            self.candidate,
            cur_run,
            ids,
            self.box_env.has_no_box,
            skip_write_bb,
            write_bb,
        );
        self.candidate.blocks[skip_write_bb].term = RTerm::Goto(BlockTarget {
            block: join_bb,
            args: vec![fresh_out],
        });
        for (j, &sd) in saved_deps.iter().enumerate() {
            emit_slot_set(
                self.candidate,
                write_bb,
                ids,
                self.box_env.slot_box,
                scope.base_slot + j as u32,
                sd,
                origin,
            );
        }
        let packed_out = if scope.use_raw_js {
            emit_raw_to_js(self.candidate, write_bb, ids, fresh_out, origin)
        } else {
            let c = self
                .candidate
                .push_value(scope.out_ty, Carrier::Baseline, origin);
            self.candidate.blocks[write_bb].plain_ops.push(Op {
                result: Some(c),
                origin,
                kind: OpKind::Copy(fresh_out),
            });
            c
        };
        emit_slot_set(
            self.candidate,
            write_bb,
            ids,
            self.box_env.slot_box,
            out_slot,
            packed_out,
            origin,
        );
        self.candidate.blocks[write_bb].term = RTerm::Goto(BlockTarget {
            block: join_bb,
            args: vec![fresh_out],
        });

        Some((join_bb, eff_out, join_param))
    }
}

// =================================================================================================
// Phase 5: List Owner Wrapping in `c(N)` Components
// =================================================================================================

struct PlannedInlineLoop {
    header: RBlockId,
    loop_blocks: BTreeSet<RBlockId>,
    accum: Option<(ValueId, TypeId, AccumKind)>,
    map_slot: u32,
    out_slot: Option<u32>,
}

pub(super) fn apply_list_owners_to_component(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    rcfree: &BTreeSet<TypeId>,
    ids: &SynthIds,
    owners: &[ListOwnerSite],
) -> Option<()> {
    let ctx = EmitCtx {
        interns,
        heap,
        rcfree,
        ids,
    };
    let (alloc, sentinel, alloc_shift) = upgrade_cache_and_sentinel(candidate, ctx, owners)?;
    let cache_arr = alloc.cache_arr;

    // Group `CalleeCall` owners by block (descending `op_idx` so splitting later ops first keeps
    // earlier `op_idx`s valid without shifting!).
    let mut next_slot = alloc.current_n;
    let mut callee_by_block: BTreeMap<RBlockId, Vec<(usize, bool, u32)>> = BTreeMap::new();
    let mut inline_loops: Vec<PlannedInlineLoop> = Vec::new();

    for owner in owners {
        match owner {
            ListOwnerSite::CalleeCall {
                block,
                op_idx,
                is_invoke,
            } => {
                let adj_oi = if *block == alloc.block && (*is_invoke || *op_idx >= alloc.op_idx) {
                    *op_idx + alloc_shift
                } else {
                    *op_idx
                };
                let slot = next_slot;
                next_slot += 1;
                callee_by_block
                    .entry(*block)
                    .or_default()
                    .push((adj_oi, *is_invoke, slot));
            }
            ListOwnerSite::InlineLoop {
                header,
                loop_blocks,
                accum,
            } => {
                let map_slot = next_slot;
                next_slot += 1;
                let out_slot = accum.map(|_| {
                    let s = next_slot;
                    next_slot += 1;
                    s
                });
                inline_loops.push(PlannedInlineLoop {
                    header: *header,
                    loop_blocks: loop_blocks.clone(),
                    accum: *accum,
                    map_slot,
                    out_slot,
                });
            }
        }
    }

    wrap_callee_owner_calls(candidate, ids, cache_arr, sentinel, callee_by_block)?;
    for planned_loop in inline_loops {
        wrap_inline_loop_owner(candidate, ctx, cache_arr, sentinel, planned_loop)?;
    }

    Some(())
}

fn upgrade_cache_and_sentinel(
    candidate: &mut Func,
    ctx: EmitCtx<'_>,
    owners: &[ListOwnerSite],
) -> Option<(CacheAllocLoc, ValueId, usize)> {
    let alloc = find_cache_alloc_in_func(candidate, ctx.interns)?;
    let extra_slots: u32 = owners
        .iter()
        .map(|o| match o {
            ListOwnerSite::CalleeCall { .. } => 1u32,
            ListOwnerSite::InlineLoop { accum, .. } => {
                if accum.is_some() {
                    2u32
                } else {
                    1u32
                }
            }
        })
        .sum();
    let new_total = alloc.current_n.checked_add(extra_slots)?;
    if new_total as usize > MAX_TOTAL_SLOTS {
        return None;
    }

    // Upgrade `c(N)` -> `c(N + extra_slots)` in place by inserting a new `Const(new_total)` right
    // before the `c(...)` op (note: `op_idx` in `alloc.block` shifts by +1!).
    let alloc_origin = candidate.blocks[alloc.block].plain_ops[alloc.op_idx].origin;
    let new_n_val = candidate.push_value(ctx.ids.base.u32_ty, Carrier::Baseline, alloc_origin);
    candidate.blocks[alloc.block].plain_ops.insert(
        alloc.op_idx,
        Op {
            result: Some(new_n_val),
            origin: alloc_origin,
            kind: OpKind::Const(ConstTree::Scalar {
                bits: u128::from(new_total),
                width: mires_object::jir::types::IntWidth::W32,
            }),
        },
    );
    if let OpKind::Call { args, .. } =
        &mut candidate.blocks[alloc.block].plain_ops[alloc.op_idx + 1].kind
    {
        let a0 = args.first_mut()?;
        *a0 = new_n_val;
    } else {
        return None;
    }

    let min_alloc_callee_oi = owners
        .iter()
        .filter_map(|o| match o {
            ListOwnerSite::CalleeCall {
                block,
                op_idx,
                is_invoke,
            } if *block == alloc.block => {
                let adj = if *is_invoke || *op_idx >= alloc.op_idx {
                    *op_idx + 1
                } else {
                    *op_idx
                };
                Some(adj)
            }
            _ => None,
        })
        .min()
        .unwrap_or(usize::MAX);
    let (sentinel, alloc_shift) = if let Some(existing) = find_dominating_sentinel(
        candidate,
        ctx.interns,
        ctx.ids,
        &alloc,
        min_alloc_callee_oi,
        owners,
    ) {
        (existing, 1usize)
    } else {
        if alloc.op_idx + 2 > min_alloc_callee_oi {
            return None;
        }
        let (s, [k_op, call_op]) = make_sentinel_ops(candidate, ctx.ids, alloc_origin);
        candidate.blocks[alloc.block]
            .plain_ops
            .insert(alloc.op_idx + 2, k_op);
        candidate.blocks[alloc.block]
            .plain_ops
            .insert(alloc.op_idx + 3, call_op);
        (s, 3usize)
    };

    Some((alloc, sentinel, alloc_shift))
}

fn wrap_callee_owner_calls(
    candidate: &mut Func,
    ids: &SynthIds,
    cache_arr: ValueId,
    sentinel: ValueId,
    callee_by_block: BTreeMap<RBlockId, Vec<(usize, bool, u32)>>,
) -> Option<()> {
    for (bi, mut list) in callee_by_block {
        list.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (oi, is_invoke, map_slot) in list {
            let origin = candidate.blocks[bi]
                .op(oi)
                .map_or(OriginId(0), |o| o.origin);
            let (call_op, after_ops, orig_term) = split_call_op_out(candidate, bi, oi, is_invoke)?;

            let (kc_cell, saved_frame, state_val, gen_val, call_bb) =
                emit_push_keyed_frame(candidate, ids, bi, cache_arr, sentinel, map_slot, origin);

            let after_bb = push_empty_block(candidate);
            let cont_bb = push_empty_block(candidate);
            match call_op {
                ExtractedOp::Plain(op) => {
                    candidate.blocks[call_bb].plain_ops.push(op);
                    candidate.blocks[call_bb].term = RTerm::Goto(BlockTarget::bare(after_bb));
                }
                ExtractedOp::Invoke { op, unwind } => {
                    let tramp = push_empty_block(candidate);
                    emit_slot_set(candidate, tramp, ids, kc_cell, 0, saved_frame, origin);
                    candidate.blocks[tramp].term = RTerm::Goto(unwind);
                    candidate.blocks[call_bb].term = RTerm::Invoke {
                        op,
                        normal: BlockTarget::bare(after_bb),
                        unwind: BlockTarget::bare(tramp),
                    };
                }
            }

            emit_slot_set(candidate, after_bb, ids, kc_cell, 0, saved_frame, origin);
            emit_owner_bulk_clear_or_sweep(
                candidate,
                ids,
                after_bb,
                OwnerCacheSlot {
                    cache_arr,
                    sentinel,
                    map_slot,
                },
                state_val,
                gen_val,
                cont_bb,
                origin,
            );
            candidate.blocks[cont_bb].plain_ops.extend(after_ops);
            candidate.blocks[cont_bb].term = orig_term;
        }
    }
    Some(())
}

fn wrap_inline_loop_owner(
    candidate: &mut Func,
    ctx: EmitCtx<'_>,
    cache_arr: ValueId,
    sentinel: ValueId,
    planned: PlannedInlineLoop,
) -> Option<()> {
    let ids = ctx.ids;
    let PlannedInlineLoop {
        header,
        loop_blocks,
        accum,
        map_slot,
        out_slot,
    } = planned;
    let origin = candidate.blocks[header]
        .plain_ops
        .first()
        .map_or(OriginId(0), |o| o.origin);
    let cfg = Cfg::of(candidate);

    let outside_preds: Vec<RBlockId> = cfg
        .reachable_preds(header)
        .filter(|p| !loop_blocks.contains(p))
        .collect();
    if outside_preds.is_empty() {
        return Some(());
    }

    let pre_bb = push_empty_block(candidate);
    let header_param_tys: Vec<TypeId> = candidate.blocks[header]
        .params
        .iter()
        .map(|&p| candidate.values[p].ty)
        .collect();
    let mut pre_params = Vec::with_capacity(header_param_tys.len());
    for pty in header_param_tys {
        let pv = candidate.push_value(pty, Carrier::Baseline, origin);
        candidate.blocks[pre_bb].params.push(pv);
        pre_params.push(pv);
    }
    for &op_bb in &outside_preds {
        candidate.blocks[op_bb].term.for_each_target_mut(|t| {
            if t.block == header {
                t.block = pre_bb;
            }
        });
    }

    let (kc_cell, saved_frame, state_val, gen_val, pre_end_bb) = emit_push_keyed_frame(
        candidate, ids, pre_bb, cache_arr, sentinel, map_slot, origin,
    );
    candidate.blocks[pre_end_bb].term = RTerm::Goto(BlockTarget {
        block: header,
        args: pre_params,
    });

    // Redirect every edge leaving `loop_blocks` to an exit trampoline that restores `$kc[0]`
    // and sweeps stale entries on normal exits (unwind exits restore `$kc[0]` only!).
    let mut exit_targets: Vec<(RBlockId, RBlockId, bool)> = Vec::new();
    for &lb in &loop_blocks {
        match &candidate.blocks[lb].term {
            RTerm::Invoke { normal, unwind, .. } => {
                if !loop_blocks.contains(&normal.block) {
                    exit_targets.push((lb, normal.block, false));
                }
                if !loop_blocks.contains(&unwind.block) {
                    exit_targets.push((lb, unwind.block, true));
                }
            }
            term => {
                term.for_each_target(|t| {
                    if !loop_blocks.contains(&t.block) {
                        exit_targets.push((lb, t.block, false));
                    }
                });
            }
        }
    }
    exit_targets.sort_unstable();
    exit_targets.dedup();

    let normal_exit_blocks: BTreeSet<RBlockId> = exit_targets
        .iter()
        .filter(|&&(_, _, is_u)| !is_u)
        .map(|&(_, tb, _)| tb)
        .collect();
    let can_retain_accum =
        accum.is_some() && out_slot.is_some() && normal_exit_blocks.len() == 1 && {
            let tb = *normal_exit_blocks.iter().next().unwrap();
            cfg.reachable_preds(tb).all(|p| loop_blocks.contains(&p))
        };

    let mut tramp_map: BTreeMap<(RBlockId, bool), RBlockId> = BTreeMap::new();
    for &(lb, tb, is_u) in &exit_targets {
        let tramp = *tramp_map.entry((tb, is_u)).or_insert_with(|| {
            let tr = push_empty_block(candidate);
            let ptys: Vec<TypeId> = candidate.blocks[tb]
                .params
                .iter()
                .map(|&p| candidate.values[p].ty)
                .collect();
            let mut tparams = Vec::with_capacity(ptys.len());
            for pty in ptys {
                let pv = candidate.push_value(pty, Carrier::Baseline, origin);
                candidate.blocks[tr].params.push(pv);
                tparams.push(pv);
            }
            emit_slot_set(candidate, tr, ids, kc_cell, 0, saved_frame, origin);
            if is_u {
                candidate.blocks[tr].term = RTerm::Goto(BlockTarget {
                    block: tb,
                    args: tparams,
                });
            } else {
                let done_tr = push_empty_block(candidate);
                candidate.blocks[done_tr].term = RTerm::Goto(BlockTarget {
                    block: tb,
                    args: tparams,
                });
                emit_owner_bulk_clear_or_sweep(
                    candidate,
                    ids,
                    tr,
                    OwnerCacheSlot {
                        cache_arr,
                        sentinel,
                        map_slot,
                    },
                    state_val,
                    gen_val,
                    done_tr,
                    origin,
                );
            }
            tr
        });
        match &mut candidate.blocks[lb].term {
            RTerm::Invoke { normal, unwind, .. } => {
                if !is_u && normal.block == tb {
                    normal.block = tramp;
                }
                if is_u && unwind.block == tb {
                    unwind.block = tramp;
                }
            }
            term => {
                term.for_each_target_mut(|t| {
                    if t.block == tb {
                        t.block = tramp;
                    }
                });
            }
        }
    }

    if can_retain_accum {
        let (accum_val, accum_ty, accum_kind) = accum.unwrap();
        let oslot = out_slot.unwrap();
        let exit_bb = *normal_exit_blocks.iter().next().unwrap();
        emit_inline_loop_accum_retention(
            candidate,
            ctx,
            AccumRetentionSpec {
                exit_bb,
                cache_arr,
                sentinel,
                out_slot: oslot,
                accum_val,
                accum_ty,
                accum_kind,
                origin,
            },
        )?;
    }

    Some(())
}

/// Searches reachable blocks dominating `alloc.block` (and every keyed-list owner) for an unmoved
/// `Symbol.for("react.memo_cache_sentinel")` value already computed before the first list owner.
fn find_dominating_sentinel(
    func: &Func,
    interns: &Interns,
    ids: &SynthIds,
    alloc: &CacheAllocLoc,
    min_alloc_callee_oi: usize,
    owners: &[ListOwnerSite],
) -> Option<ValueId> {
    let doms = Dominators::of(func);
    let du = build_defs_and_uses(func);
    let mut moved_vals: BTreeSet<ValueId> = BTreeSet::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
            if let OpKind::Move(src) = op.kind {
                moved_vals.insert(src);
            }
        }
    }
    let dominates_all_owners = |bi: RBlockId| -> bool {
        owners.iter().all(|o| match o {
            ListOwnerSite::CalleeCall { block, .. } => doms.dominates(bi, *block),
            ListOwnerSite::InlineLoop { header, .. } => {
                bi != *header && doms.dominates(bi, *header)
            }
        })
    };
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) || !doms.dominates(bi, alloc.block) || !dominates_all_owners(bi) {
            continue;
        }
        let max_oi = if bi == alloc.block {
            min_alloc_callee_oi.min(blk.plain_ops.len())
        } else {
            blk.plain_ops.len()
        };
        for op in &blk.plain_ops[..max_oi] {
            let Some(res) = op.result else {
                continue;
            };
            if moved_vals.contains(&res)
                || !is_host_handle_like(&interns.types, func.values[res].ty)
            {
                continue;
            }
            if let OpKind::Call {
                args,
                semantic: CallSemantic::Host(HostPayload::Extern(bytes_id)),
                ..
            } = &op.kind
            {
                if *bytes_id == ids.symbol_for_bytes
                    && args.len() == 1
                    && static_str_of(func, interns, &du.defs, args[0]).as_deref()
                        == Some("react.memo_cache_sentinel")
                {
                    return Some(res);
                }
            }
        }
    }
    None
}

/// Persistent `c(N)` slot holding a top-level list owner's `[map, gen, touched]` cache frame.
#[derive(Clone, Copy)]
struct OwnerCacheSlot {
    cache_arr: ValueId,
    sentinel: ValueId,
    map_slot: u32,
}

/// Emits an O(1) bulk-clear fast path for empty nested list renders (`touched === 0 && map.size
/// !== 0` resets `slot_box[0] = undefined` instead of deleting N stale entries one by one),
/// falling back to [`emit_sweep_stale_map_entries`] when `touched > 0`.
#[expect(
    clippy::too_many_arguments,
    reason = "SSA block builder requires func, ids, entry/cont blocks, slot box, state, gen, and origin"
)]
fn emit_nested_bulk_clear_or_sweep(
    func: &mut Func,
    ids: &SynthIds,
    bb: RBlockId,
    slot_box: ValueId,
    state: ValueId,
    gen_val: ValueId,
    cont_bb: RBlockId,
    origin: OriginId,
) {
    let touched = emit_slot_get(func, bb, ids, state, 2, origin);
    let zero_u32 = emit_const_u32(func, bb, ids, 0, origin);
    let is_empty = emit_strict_eq(func, bb, ids, touched, zero_u32, origin);
    let empty_bb = push_empty_block(func);
    let clear_bb = push_empty_block(func);
    let sweep_bb = push_empty_block(func);
    emit_branch_bool(func, bb, ids, is_empty, empty_bb, sweep_bb);

    let map = emit_slot_get(func, empty_bb, ids, state, 0, origin);
    let map_size = emit_prop_get_str(func, empty_bb, ids, map, ids.s_size, origin);
    let z_size = emit_const_u32(func, empty_bb, ids, 0, origin);
    let already_empty = emit_strict_eq(func, empty_bb, ids, map_size, z_size, origin);
    emit_branch_bool(func, empty_bb, ids, already_empty, cont_bb, clear_bb);

    let u_clear = emit_undefined(func, clear_bb, ids, origin);
    emit_slot_set(func, clear_bb, ids, slot_box, 0, u_clear, origin);
    func.blocks[clear_bb].term = RTerm::Goto(BlockTarget::bare(cont_bb));

    emit_sweep_stale_map_entries(func, ids, sweep_bb, state, gen_val, cont_bb, origin);
}

/// Emits the O(1) stale-entry check (`map.size === state[2]`), an O(1) bulk-clear fast path for
/// empty renders (`state[2] === 0` resets `cache_arr[map_slot] = sentinel` without iterating or
/// calling `map.delete` N times), and an exact-countdown stale sweep (`remaining = map.size -
/// touched`) that breaks out of `map.entries()` the instant all stale keys are deleted (skipping
/// the entire newly inserted tail on all-miss list replacements like `RUN_LOTS`).
#[expect(
    clippy::too_many_arguments,
    reason = "SSA block builder requires func, ids, entry/cont blocks, owner slot, state, gen, and origin"
)]
fn emit_owner_bulk_clear_or_sweep(
    func: &mut Func,
    ids: &SynthIds,
    bb: RBlockId,
    owner: OwnerCacheSlot,
    state: ValueId,
    gen_val: ValueId,
    cont_bb: RBlockId,
    origin: OriginId,
) {
    let map = emit_slot_get(func, bb, ids, state, 0, origin);
    let map_size = emit_prop_get_str(func, bb, ids, map, ids.s_size, origin);
    let touched = emit_slot_get(func, bb, ids, state, 2, origin);
    let all_live = emit_strict_eq(func, bb, ids, map_size, touched, origin);

    let check_empty_bb = push_empty_block(func);
    let bulk_clear_bb = push_empty_block(func);
    let sweep_init_bb = push_empty_block(func);
    emit_branch_bool(func, bb, ids, all_live, cont_bb, check_empty_bb);

    // Since `map.size !== touched`, `touched === 0` implies `map.size > 0`: reset the cache slot
    // to `sentinel` in O(1) so the old `Map` is reclaimed without per-key deletes.
    let zero_u32 = emit_const_u32(func, check_empty_bb, ids, 0, origin);
    let is_empty = emit_strict_eq(func, check_empty_bb, ids, touched, zero_u32, origin);
    emit_branch_bool(
        func,
        check_empty_bb,
        ids,
        is_empty,
        bulk_clear_bb,
        sweep_init_bb,
    );

    emit_slot_set(
        func,
        bulk_clear_bb,
        ids,
        owner.cache_arr,
        owner.map_slot,
        owner.sentinel,
        origin,
    );
    func.blocks[bulk_clear_bb].term = RTerm::Goto(BlockTarget::bare(cont_bb));

    // Exact remaining stale count `rem = map.size - touched`: stop iterating as soon as `rem <= 0`.
    let size_f64 = emit_read_typed(func, sweep_init_bb, ids, map_size, ids.f64_ty, origin);
    let touched_f64 = emit_read_typed(func, sweep_init_bb, ids, touched, ids.f64_ty, origin);
    let init_rem = func.push_value(ids.f64_ty, Carrier::Baseline, origin);
    func.blocks[sweep_init_bb].plain_ops.push(Op {
        result: Some(init_rem),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Sub,
            l: size_f64,
            r: touched_f64,
            ty: ids.f64_ty,
        },
    });
    let zero_init = emit_const_f64(func, sweep_init_bb, ids, 0.0, origin);
    let has_stale = func.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
    func.blocks[sweep_init_bb].plain_ops.push(Op {
        result: Some(has_stale),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Gt,
            l: init_rem,
            r: zero_init,
            ty: ids.f64_ty,
        },
    });
    let iter_init_bb = push_empty_block(func);
    emit_branch_bool(func, sweep_init_bb, ids, has_stale, iter_init_bb, cont_bb);

    let it = emit_map_entries(func, iter_init_bb, ids, map, origin);
    let sweep_hdr_bb = push_empty_block(func);
    let rem_param = func.push_value(ids.f64_ty, Carrier::Baseline, origin);
    func.blocks[sweep_hdr_bb].params.push(rem_param);
    func.blocks[iter_init_bb].term = RTerm::Goto(BlockTarget {
        block: sweep_hdr_bb,
        args: vec![init_rem],
    });

    let step = emit_iter_next(func, sweep_hdr_bb, ids, it, origin);
    let done_raw = emit_prop_get_str(func, sweep_hdr_bb, ids, step, ids.s_done, origin);
    let is_done = emit_read_typed(func, sweep_hdr_bb, ids, done_raw, ids.base.bool_ty, origin);
    let sweep_body_bb = push_empty_block(func);
    emit_branch_bool(func, sweep_hdr_bb, ids, is_done, cont_bb, sweep_body_bb);

    let pair = emit_prop_get_str(func, sweep_body_bb, ids, step, ids.s_value, origin);
    let entry = emit_slot_get(func, sweep_body_bb, ids, pair, 1, origin);
    let elen_raw = emit_prop_get_str(func, sweep_body_bb, ids, entry, ids.s_length, origin);
    let elen_u32 = emit_read_typed(func, sweep_body_bb, ids, elen_raw, ids.base.u32_ty, origin);
    let one_u32 = emit_const_u32(func, sweep_body_bb, ids, 1, origin);
    let last_idx = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
    func.blocks[sweep_body_bb].plain_ops.push(Op {
        result: Some(last_idx),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Sub,
            l: elen_u32,
            r: one_u32,
            ty: ids.base.u32_ty,
        },
    });
    let entry_gen = emit_slot_get_val(func, sweep_body_bb, ids, entry, last_idx, origin);
    let is_live = emit_strict_eq(func, sweep_body_bb, ids, entry_gen, gen_val, origin);

    let sweep_del_bb = push_empty_block(func);
    func.blocks[sweep_body_bb].term = RTerm::Switch {
        scrut: is_live,
        scrut_ty: ids.base.bool_ty,
        cases: vec![SwitchCase {
            value: 1,
            target: BlockTarget {
                block: sweep_hdr_bb,
                args: vec![rem_param],
            },
        }],
        default: BlockTarget::bare(sweep_del_bb),
    };

    let key = emit_slot_get(func, sweep_del_bb, ids, pair, 0, origin);
    emit_map_delete(func, sweep_del_bb, ids, map, key, origin);
    let one_f64 = emit_const_f64(func, sweep_del_bb, ids, 1.0, origin);
    let next_rem = func.push_value(ids.f64_ty, Carrier::Baseline, origin);
    func.blocks[sweep_del_bb].plain_ops.push(Op {
        result: Some(next_rem),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Sub,
            l: rem_param,
            r: one_f64,
            ty: ids.f64_ty,
        },
    });
    let zero_del = emit_const_f64(func, sweep_del_bb, ids, 0.0, origin);
    let rem_done = func.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
    func.blocks[sweep_del_bb].plain_ops.push(Op {
        result: Some(rem_done),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Le,
            l: next_rem,
            r: zero_del,
            ty: ids.f64_ty,
        },
    });
    func.blocks[sweep_del_bb].term = RTerm::Switch {
        scrut: rem_done,
        scrut_ty: ids.base.bool_ty,
        cases: vec![SwitchCase {
            value: 1,
            target: BlockTarget::bare(cont_bb),
        }],
        default: BlockTarget {
            block: sweep_hdr_bb,
            args: vec![next_rem],
        },
    };
}

/// Lazily initializes persistent `state = [new Map(), 0, 0]` in `cache_arr[map_slot]`, bumps
/// `gen = state[1] + 1; state[1] = gen; state[2] = 0`, pushes `$kc[0] = state`, and returns
/// `(kc_cell, saved_frame, state, gen, ready_bb)`.
fn emit_push_keyed_frame(
    func: &mut Func,
    ids: &SynthIds,
    bb: RBlockId,
    cache_arr: ValueId,
    sentinel: ValueId,
    map_slot: u32,
    origin: OriginId,
) -> (ValueId, ValueId, ValueId, ValueId, RBlockId) {
    let kc_cell = emit_keyed_stack_cell(func, bb, ids, origin);
    let saved_frame = emit_slot_get(func, bb, ids, kc_cell, 0, origin);
    let raw_state = emit_slot_get(func, bb, ids, cache_arr, map_slot, origin);
    let is_sent = emit_strict_eq(func, bb, ids, raw_state, sentinel, origin);

    let cold_bb = push_empty_block(func);
    let ready_bb = push_empty_block(func);
    let state_param = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[ready_bb].params.push(state_param);

    func.blocks[bb].term = RTerm::Switch {
        scrut: is_sent,
        scrut_ty: ids.base.bool_ty,
        cases: vec![SwitchCase {
            value: 1,
            target: BlockTarget::bare(cold_bb),
        }],
        default: BlockTarget {
            block: ready_bb,
            args: vec![raw_state],
        },
    };

    // Cold first render: allocate `[new Map(), 0, 0]` once and store in `cache_arr[map_slot]`.
    let fresh_map = emit_map_new(func, cold_bb, ids, origin);
    let z0 = emit_const_f64(func, cold_bb, ids, 0.0, origin);
    let fresh_state = emit_arr_lit(func, cold_bb, ids, vec![fresh_map, z0, z0], origin);
    emit_slot_set(func, cold_bb, ids, cache_arr, map_slot, fresh_state, origin);
    func.blocks[cold_bb].term = RTerm::Goto(BlockTarget {
        block: ready_bb,
        args: vec![fresh_state],
    });

    // Every render: zero-allocation `gen = state[1] + 1; state[1] = gen; state[2] = 0; $kc[0] = state`.
    let prev_gen_raw = emit_slot_get(func, ready_bb, ids, state_param, 1, origin);
    let prev_gen_f64 = emit_read_typed(func, ready_bb, ids, prev_gen_raw, ids.f64_ty, origin);
    let gen = emit_f64_inc(func, ready_bb, ids, prev_gen_f64, origin);
    emit_slot_set(func, ready_bb, ids, state_param, 1, gen, origin);
    let z_touched = emit_const_f64(func, ready_bb, ids, 0.0, origin);
    emit_slot_set(func, ready_bb, ids, state_param, 2, z_touched, origin);
    emit_slot_set(func, ready_bb, ids, kc_cell, 0, state_param, origin);

    (kc_cell, saved_frame, state_param, gen, ready_bb)
}

struct AccumRetentionSpec {
    exit_bb: RBlockId,
    cache_arr: ValueId,
    sentinel: ValueId,
    out_slot: u32,
    accum_val: ValueId,
    accum_ty: TypeId,
    accum_kind: AccumKind,
    origin: OriginId,
}

fn emit_inline_loop_accum_retention(
    func: &mut Func,
    ctx: EmitCtx<'_>,
    spec: AccumRetentionSpec,
) -> Option<()> {
    let ids = ctx.ids;
    let origin = spec.origin;
    let old_ops = std::mem::take(&mut func.blocks[spec.exit_bb].plain_ops);
    let old_term = std::mem::replace(&mut func.blocks[spec.exit_bb].term, RTerm::Unreachable);

    let prev_raw = emit_slot_get(
        func,
        spec.exit_bb,
        ids,
        spec.cache_arr,
        spec.out_slot,
        origin,
    );
    let is_sent = emit_strict_eq(func, spec.exit_bb, ids, prev_raw, spec.sentinel, origin);

    let cmp_bb = push_empty_block(func);
    let store_new_bb = push_empty_block(func);
    let keep_prev_bb = push_empty_block(func);
    let cont_bb = push_empty_block(func);
    let retained_param = func.push_value(spec.accum_ty, Carrier::Baseline, origin);
    func.blocks[cont_bb].params.push(retained_param);

    emit_branch_bool(func, spec.exit_bb, ids, is_sent, store_new_bb, cmp_bb);

    let prev_typed = match spec.accum_kind {
        AccumKind::JsArray => {
            let p = emit_read_typed(func, cmp_bb, ids, prev_raw, spec.accum_ty, origin);
            emit_js_array_strict_eq(
                func,
                ids,
                cmp_bb,
                (p, spec.accum_val),
                EqTargets {
                    on_eq: keep_prev_bb,
                    on_ne: store_new_bb,
                },
                origin,
            );
            p
        }
        AccumKind::NativeVecElement => {
            let p = emit_raw_from_js(func, cmp_bb, ids, prev_raw, spec.accum_ty, origin);
            let mut eq_ctx = EqSynthCtx {
                func,
                interns: ctx.interns,
                heap: ctx.heap,
                rcfree: ctx.rcfree,
                ids,
                origin,
            };
            if !emit_structural_eq(
                &mut eq_ctx,
                cmp_bb,
                EqPair {
                    ty: spec.accum_ty,
                    lhs: p,
                    rhs: spec.accum_val,
                },
                EqTargets {
                    on_eq: keep_prev_bb,
                    on_ne: store_new_bb,
                },
            ) {
                return None;
            }
            p
        }
    };

    func.blocks[keep_prev_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: vec![prev_typed],
    });

    let stored_val = match spec.accum_kind {
        AccumKind::JsArray => {
            let c = func.push_value(spec.accum_ty, Carrier::Baseline, origin);
            func.blocks[store_new_bb].plain_ops.push(Op {
                result: Some(c),
                origin,
                kind: OpKind::Copy(spec.accum_val),
            });
            c
        }
        AccumKind::NativeVecElement => {
            emit_raw_to_js(func, store_new_bb, ids, spec.accum_val, origin)
        }
    };
    emit_slot_set(
        func,
        store_new_bb,
        ids,
        spec.cache_arr,
        spec.out_slot,
        stored_val,
        origin,
    );
    func.blocks[store_new_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: vec![spec.accum_val],
    });

    func.blocks[cont_bb].plain_ops = old_ops;
    func.blocks[cont_bb].term = old_term;

    apply_dominated_val_subst(func, cont_bb, spec.accum_val, retained_param);

    Some(())
}

#[cfg(test)]
mod bulk_clear_tests {
    use super::*;
    use crate::jir::repr::{FuncBuilder, ValueDef};
    use crate::opt::react_memo::eq_synth::ensure_synth_interns;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::InlineHint;

    #[test]
    fn owner_bulk_clear_resets_slot_to_sentinel_and_tracks_remaining_stale_count() {
        let mut interns = Interns::new();
        let ids = ensure_synth_interns(&mut interns);
        let o = OriginId(0);

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 77,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 4,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![
                    ids.base.js_val_ty,
                    ids.base.js_val_ty,
                    ids.base.js_val_ty,
                    ids.f64_ty,
                ],
                result: ids.base.js_val_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let cache_arr = b.param(ids.base.js_val_ty, o);
        let sentinel = b.param(ids.base.js_val_ty, o);
        let state = b.param(ids.base.js_val_ty, o);
        let gen_val = b.param(ids.f64_ty, o);
        let cont_bb = b.block();
        b.terminate(cont_bb, RTerm::Return(Some(sentinel)));
        b.terminate(e, RTerm::Return(Some(sentinel)));
        let mut func = b.finish();

        emit_owner_bulk_clear_or_sweep(
            &mut func,
            &ids,
            e,
            OwnerCacheSlot {
                cache_arr,
                sentinel,
                map_slot: 3,
            },
            state,
            gen_val,
            cont_bb,
            o,
        );

        // Verify:
        // 1. O(1) bulk-clear block resets `cache_arr[3] = sentinel` via SlotSet.
        let has_sentinel_reset = func.blocks.iter().any(|blk| {
            blk.plain_ops.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        args,
                        semantic: CallSemantic::Host(HostPayload::Marker { section, .. }),
                        ..
                    } if *section == ids.base.s_slotset
                        && args.len() == 3
                        && args[0] == cache_arr
                        && args[2] == sentinel
                )
            })
        });
        assert!(
            has_sentinel_reset,
            "bulk-clear fast path must reset cache_arr[map_slot] = sentinel in O(1)"
        );

        // 2. Sweep loop carries an `f64` remaining-stale block parameter with `BinaryOp::Le` exit.
        let has_rem_param = func
            .blocks
            .iter()
            .any(|blk| blk.params.len() == 1 && func.values[blk.params[0]].ty == ids.f64_ty);
        let has_rem_le_check = func.blocks.iter().any(|blk| {
            blk.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Binary {
                        op: BinaryOp::Le,
                        ty,
                        ..
                    } if ty == ids.f64_ty
                )
            })
        });
        assert!(has_rem_param && has_rem_le_check);

        // 3. Exactly 1 `entries`, 1 `next`, 1 `delete`, and 0 `new Map()`.
        let count_bytes = |bid| {
            func.blocks
                .iter()
                .flat_map(|blk| blk.all_ops())
                .filter(|op| {
                    matches!(
                        op.kind,
                        OpKind::Call {
                            semantic: CallSemantic::Host(HostPayload::Extern(b)),
                            ..
                        } if b == bid
                    )
                })
                .count()
        };
        assert_eq!(count_bytes(ids.map_new_bytes), 0);
        assert_eq!(count_bytes(ids.map_entries_bytes), 1);
        assert_eq!(count_bytes(ids.iter_next_bytes), 1);
        assert_eq!(count_bytes(ids.map_delete_bytes), 1);

        // 4. All ValueDefs are well-formed (sanity).
        assert!(func.values.iter().all(|v: &ValueDef| v.origin == o));
    }
}
