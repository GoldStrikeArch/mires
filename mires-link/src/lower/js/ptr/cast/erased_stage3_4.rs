//! Whole-program ZST-erasure Stage 3 callee verification, Stage 4 fixpoint solver,
//! and monolithic `compute_erased_cast_facts` driver.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, OpKind, Proj, RCallee, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{CallSemantic, CastKind, DropGlue, ItemId};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};

use super::super::super::value;
use super::super::use_index::{
    classify_raw_view_after_deref, collect_local_zst_adt_field_sinks, is_single_element_intrinsic,
    is_single_non_zst_wrapper_aggregate, is_thin_sized_pointee, zst_raw_pointee, OpLoc,
    PtrUseIndex, PtrUseSite, RawViewDerefStep,
};
use super::erased_stage1::{
    collect_erased_cast_targets_in_func, map_func_chunks, resolve_unique_aggregate_fn_callee,
    scan_stage1_chunk,
};
use super::erased_stage2::verify_stage2_chunk_specs;
use super::{
    ActiveCandidates, AdtFieldKey, AdtFieldSink, CandidateDiscovery, CandidateSpec,
    ErasedCastFacts, RecordedCallee, Stage3Outputs, Stage4Inputs,
};

#[derive(Clone)]
pub(super) enum CalleeLocalOutcome {
    Safe {
        zst_deps: BTreeSet<TypeId>,
        erased_field_deps: Vec<(TypeId, BTreeSet<AdtFieldSink>)>,
    },
    NeedsRefTypeCheck,
}

fn ref_only_reads_by_value(func: &Func, index: &PtrUseIndex, seed: ValueId) -> bool {
    let mut queue = vec![seed];
    let mut seen = BTreeSet::new();
    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        for site in index.uses_of(func, cur) {
            match site {
                PtrUseSite::EdgeArg(param) => queue.push(param),
                PtrUseSite::Escape => return false,
                PtrUseSite::Op(op) => match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Deref(p) if *p == cur => {}
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => return false,
                },
            }
        }
    }
    true
}

#[derive(Default)]
struct CalleeStepAcc {
    zst_deps: BTreeSet<TypeId>,
    erased_field_deps: Vec<(TypeId, BTreeSet<AdtFieldSink>)>,
    pending_calls: Vec<(ItemId, usize, TypeId)>,
}

fn is_safe_field_projection_after_deref(
    table: &TypeTable,
    start_pt: TypeId,
    rest: &[Proj],
) -> bool {
    let mut cur_ty = start_pt;
    for pr in rest {
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        if matches!(
            value::kind(table, table.peeled(cur_ty)),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            })
        ) {
            return false;
        }
        match *pr {
            Proj::Downcast { .. } => {}
            Proj::Field { ty, .. } => {
                cur_ty = ty;
            }
            _ => return false,
        }
    }
    !table.crosses_transparent_union(cur_ty)
}

fn collect_projected_aggregate_uses(
    func: &Func,
    index: &PtrUseIndex,
    cur: ValueId,
    agg_variant: u32,
    fields: &[ValueId],
    agg_res: ValueId,
    out_queue: &mut Vec<ValueId>,
) -> bool {
    let mut agg_queue = vec![agg_res];
    let mut agg_seen = BTreeSet::new();
    while let Some(a) = agg_queue.pop() {
        if !agg_seen.insert(a) {
            continue;
        }
        for site in index.uses_of(func, a) {
            match site {
                PtrUseSite::EdgeArg(param) => agg_queue.push(param),
                PtrUseSite::Escape => return false,
                PtrUseSite::Op(op) => match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == a => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        agg_queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == a => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        agg_queue.push(r);
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } if *base == a && variant.unwrap_or(0) == agg_variant => {
                        if fields.get(*field as usize) == Some(&cur) {
                            let Some(r) = op.result else {
                                return false;
                            };
                            out_queue.push(r);
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => return false,
                },
            }
        }
    }
    true
}

fn record_callee_zst_erasure(
    func: &Func,
    interns: &Interns,
    index: &PtrUseIndex,
    def_ops: &mut Option<IndexVec<ValueId, Option<OpLoc>>>,
    erased_res: Option<ValueId>,
    zst: TypeId,
    acc: &mut CalleeStepAcc,
) {
    let table = &interns.types;
    if let Some(res) = erased_res {
        let mut resolve_callee = |_key: AdtFieldKey, ptr_fidx: usize, fields: &[ValueId]| {
            resolve_unique_aggregate_fn_callee(func, interns, def_ops, ptr_fidx, fields, zst)
        };
        if let Some(sinks) = collect_local_zst_adt_field_sinks(
            func,
            table,
            interns,
            index,
            res,
            zst,
            &mut resolve_callee,
        ) {
            if !sinks.is_empty() {
                acc.erased_field_deps.push((zst, sinks));
            }
            return;
        }
    }
    acc.zst_deps.insert(zst);
}

fn is_thin_sized_ref_or_raw_pointee(func: &Func, table: &TypeTable, v: ValueId) -> bool {
    func.ty(v)
        .and_then(|ty| value::pointee_of(table, table.peeled(ty)))
        .is_some_and(|pt| !table.crosses_transparent_union(pt) && is_thin_sized_pointee(table, pt))
}

struct CalleeStepCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    index: &'a PtrUseIndex,
    seed_pt: TypeId,
    seed_is_zst: bool,
}

impl CalleeStepCx<'_> {
    fn check_borrow_view(
        &self,
        cur: ValueId,
        path: &[Proj],
        mutable: bool,
        res: Option<ValueId>,
        queue: &mut Vec<ValueId>,
    ) -> bool {
        if path == [Proj::Deref] {
            let Some(res) = res else { return false };
            queue.push(res);
            return true;
        }
        if self.seed_is_zst || path.len() < 2 || !matches!(path[0], Proj::Deref) {
            return false;
        }
        let Some(res) = res else { return false };
        let start_pt = self
            .func
            .ty(cur)
            .and_then(|ty| value::pointee_of(self.table, ty))
            .unwrap_or(self.seed_pt);
        if is_safe_field_projection_after_deref(self.table, start_pt, &path[1..]) {
            if is_thin_sized_ref_or_raw_pointee(self.func, self.table, res) {
                queue.push(res);
                return true;
            }
            return !mutable && ref_only_reads_by_value(self.func, self.index, res);
        }
        !mutable
            && path[1..]
                .iter()
                .all(|pr| matches!(pr, Proj::Field { .. } | Proj::Downcast { .. }))
            && ref_only_reads_by_value(self.func, self.index, res)
    }

    fn check_raw_view(
        &self,
        cur: ValueId,
        path: &[Proj],
        res: Option<ValueId>,
        queue: &mut Vec<ValueId>,
    ) -> bool {
        let start_pt = self
            .func
            .ty(cur)
            .and_then(|ty| value::pointee_of(self.table, ty))
            .unwrap_or(self.seed_pt);
        if classify_raw_view_after_deref(self.table, start_pt, &path[1..])
            == RawViewDerefStep::TransparentOnly
        {
            let Some(res) = res else { return false };
            queue.push(res);
            return true;
        }
        if is_safe_field_projection_after_deref(self.table, start_pt, &path[1..]) {
            let Some(res) = res else { return false };
            if is_thin_sized_ref_or_raw_pointee(self.func, self.table, res) {
                queue.push(res);
                return true;
            }
        }
        false
    }
}

fn check_single_callee_step(
    func: &Func,
    interns: &Interns,
    index: &PtrUseIndex,
    param_idx: usize,
    acc: &mut CalleeStepAcc,
) -> bool {
    let table = &interns.types;
    let Some(&seed) = func.params().get(param_idx) else {
        return false;
    };
    let Some(seed_ty) = func.ty(seed) else {
        return false;
    };
    let Some(seed_pt_raw) = value::pointee_of(table, table.peeled(seed_ty)) else {
        return false;
    };
    if table.crosses_transparent_union(seed_pt_raw) {
        return false;
    }
    let seed_pt = table.peeled(seed_pt_raw);
    let seed_is_zst = table.is_zst(seed_pt);
    if !seed_is_zst && !is_thin_sized_pointee(table, seed_pt_raw) {
        return false;
    }

    let step_cx = CalleeStepCx {
        func,
        table,
        index,
        seed_pt,
        seed_is_zst,
    };
    let mut def_ops: Option<IndexVec<ValueId, Option<OpLoc>>> = None;
    let mut queue = vec![seed];
    let mut seen = BTreeSet::new();
    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let cur_pointee = func
            .ty(cur)
            .and_then(|ty| value::pointee_of(table, table.peeled(ty)))
            .map(|pt| table.peeled(pt));
        for site in index.uses_of(func, cur) {
            match site {
                PtrUseSite::EdgeArg(param) => queue.push(param),
                PtrUseSite::Escape => return false,
                PtrUseSite::Op(op) => match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Deref(p) if *p == cur => {}
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable,
                    } if *r == cur => {
                        if !step_cx.check_borrow_view(cur, path, *mutable, op.result, &mut queue) {
                            return false;
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { item: sub_item, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    } => {
                        let Some(cur_pt) = cur_pointee else {
                            return false;
                        };
                        for (pos, &arg) in args.iter().enumerate() {
                            if arg == cur {
                                acc.pending_calls.push((*sub_item, pos, cur_pt));
                            }
                        }
                    }
                    _ if seed_is_zst => return false,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur => {
                        let Some(cur_pt) = cur_pointee else {
                            return false;
                        };
                        let peeled_to = table.peeled(*to);
                        if let Some(z) = zst_raw_pointee(table, peeled_to) {
                            record_callee_zst_erasure(
                                func,
                                interns,
                                index,
                                &mut def_ops,
                                op.result,
                                z,
                                acc,
                            );
                            continue;
                        }
                        if !matches!(
                            value::kind(table, peeled_to),
                            Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
                        ) {
                            return false;
                        }
                        let Some(to_pt_raw) = value::pointee_of(table, peeled_to) else {
                            return false;
                        };
                        if table.crosses_transparent_union(to_pt_raw)
                            || !is_thin_sized_pointee(table, to_pt_raw)
                            || table.peeled(to_pt_raw) != cur_pt
                        {
                            return false;
                        }
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        if is_single_non_zst_wrapper_aggregate(
                            table,
                            func,
                            *ty,
                            *variant,
                            *active_field,
                            fields,
                        ) {
                            queue.push(r);
                        } else if active_field.is_none()
                            && !matches!(
                                value::kind(table, table.peeled(*ty)),
                                Some(TypeKind::Adt {
                                    kind: AdtKind::Union { .. } | AdtKind::Opaque,
                                    ..
                                })
                            )
                            && collect_projected_aggregate_uses(
                                func, index, cur, *variant, fields, r, &mut queue,
                            )
                        {
                            // Non-escaping tuple/struct aggregate whose every use projects fields.
                        } else {
                            return false;
                        }
                    }
                    OpKind::Field { base, .. } if *base == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        if func.ty(r).is_some_and(|ty| !table.is_zst(ty)) {
                            queue.push(r);
                        }
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {}
                    OpKind::Intrinsic { name, args, .. }
                        if args.first() == Some(&cur) && !args[1..].contains(&cur) =>
                    {
                        let n = interns.str(*name);
                        if is_single_element_intrinsic(n) {
                            continue;
                        }
                        if matches!(n, Some("transmute" | "transmute_unchecked")) && args.len() == 1
                        {
                            if let Some(z) = op
                                .result
                                .and_then(|r| func.ty(r))
                                .and_then(|ty| zst_raw_pointee(table, ty))
                            {
                                record_callee_zst_erasure(
                                    func,
                                    interns,
                                    index,
                                    &mut def_ops,
                                    op.result,
                                    z,
                                    acc,
                                );
                                continue;
                            }
                        }
                        return false;
                    }
                    OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == cur
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|pr| matches!(pr, Proj::Index(iv) if *iv == cur)) =>
                    {
                        if !step_cx.check_raw_view(cur, path, op.result, &mut queue) {
                            return false;
                        }
                    }
                    _ => return false,
                },
            }
        }
    }
    true
}

pub(super) fn check_callee_param_local_with<L>(
    local_indices: &mut BTreeMap<ItemId, PtrUseIndex>,
    with_callee: &mut L,
    root_item: ItemId,
    root_param_idx: usize,
) -> CalleeLocalOutcome
where
    L: FnMut(ItemId, &mut dyn FnMut(&Func, &Interns)),
{
    const MAX_CALLEE_STEPS: usize = 32;
    let mut work = vec![(root_item, root_param_idx)];
    let mut visited = BTreeSet::new();
    let mut acc = CalleeStepAcc::default();

    while let Some((item_id, param_idx)) = work.pop() {
        if !visited.insert((item_id, param_idx)) {
            continue;
        }
        if visited.len() > MAX_CALLEE_STEPS {
            return CalleeLocalOutcome::NeedsRefTypeCheck;
        }
        let mut step_ok = false;
        acc.pending_calls.clear();
        with_callee(item_id, &mut |func, interns| {
            let index = local_indices
                .entry(item_id)
                .or_insert_with(|| PtrUseIndex::build(func, &interns.types, interns));
            step_ok = check_single_callee_step(func, interns, index, param_idx, &mut acc);
        });
        if !step_ok {
            return CalleeLocalOutcome::NeedsRefTypeCheck;
        }
        let pending = std::mem::take(&mut acc.pending_calls);
        for (sub_item, pos, cur_pt) in pending {
            let mut sub_ok = false;
            with_callee(sub_item, &mut |sub_func, sub_interns| {
                let sub_table = &sub_interns.types;
                let Some(&sub_param) = sub_func.params().get(pos) else {
                    return;
                };
                let Some(sub_pt_raw) = sub_func
                    .ty(sub_param)
                    .and_then(|ty| value::pointee_of(sub_table, sub_table.peeled(ty)))
                else {
                    return;
                };
                if !sub_table.crosses_transparent_union(sub_pt_raw)
                    && sub_table.peeled(sub_pt_raw) == cur_pt
                {
                    sub_ok = true;
                }
            });
            if !sub_ok {
                return CalleeLocalOutcome::NeedsRefTypeCheck;
            }
            work.push((sub_item, pos));
        }
    }

    CalleeLocalOutcome::Safe {
        zst_deps: acc.zst_deps,
        erased_field_deps: acc.erased_field_deps,
    }
}

pub(in super::super) fn run_erased_cast_stage3_with<L>(
    active_keys: &BTreeSet<AdtFieldKey>,
    recorded_callees: &BTreeMap<AdtFieldKey, BTreeSet<RecordedCallee>>,
    disqualified_fields: &mut BTreeSet<AdtFieldKey>,
    with_callee: &mut L,
) -> Stage3Outputs
where
    L: FnMut(ItemId, &mut dyn FnMut(&Func, &Interns)),
{
    let mut out = Stage3Outputs::default();

    // Only keys that survived Stage 2 whole-program pairing verification may enter Stage 3
    // (both whole-field and per-callee tracking).
    let surviving: Vec<AdtFieldKey> = active_keys
        .difference(disqualified_fields)
        .copied()
        .collect();
    if surviving.is_empty() {
        return out;
    }

    let mut local_indices: BTreeMap<ItemId, PtrUseIndex> = BTreeMap::new();
    let mut callee_cache: BTreeMap<(ItemId, usize), CalleeLocalOutcome> = BTreeMap::new();

    for key in surviving {
        let Some(callees) = recorded_callees.get(&key) else {
            disqualified_fields.insert(key);
            continue;
        };
        if callees.is_empty() {
            disqualified_fields.insert(key);
            continue;
        }
        for &callee in callees {
            let whole_alive = !disqualified_fields.contains(&key);
            if let Some(item_id) = callee.item {
                let pair = (key, item_id);
                out.active_callees.insert(pair);
                let outcome = callee_cache
                    .entry((item_id, callee.param_idx))
                    .or_insert_with(|| {
                        check_callee_param_local_with(
                            &mut local_indices,
                            with_callee,
                            item_id,
                            callee.param_idx,
                        )
                    })
                    .clone();
                if let CalleeLocalOutcome::Safe {
                    zst_deps,
                    erased_field_deps: nested,
                } = outcome
                {
                    if whole_alive {
                        for &z in &zst_deps {
                            out.zst_to_field_deps.entry(z).or_default().insert(key);
                        }
                        for (z, sinks) in &nested {
                            out.erased_field_deps.push((key, *z, sinks.clone()));
                        }
                    }
                    if !out.disqualified_callees.contains(&pair) {
                        for z in zst_deps {
                            out.zst_to_callee_deps.entry(z).or_default().insert(pair);
                        }
                        for (z, sinks) in nested {
                            out.erased_callee_deps.push((pair, z, sinks));
                        }
                    }
                    continue;
                }
                if callee.ref_pointee_is_zst {
                    disqualified_fields.insert(key);
                    out.disqualified_callees.insert(pair);
                } else {
                    if whole_alive {
                        out.ref_to_field_deps
                            .entry(callee.ref_pointee)
                            .or_default()
                            .insert(key);
                    }
                    if !out.disqualified_callees.contains(&pair) {
                        out.ref_to_callee_deps
                            .entry(callee.ref_pointee)
                            .or_default()
                            .insert(pair);
                    }
                }
            } else if callee.ref_pointee_is_zst {
                disqualified_fields.insert(key);
            } else if whole_alive {
                out.ref_to_field_deps
                    .entry(callee.ref_pointee)
                    .or_default()
                    .insert(key);
            }
        }
    }

    out
}

struct ErasedSinkDeps<O> {
    deps: Vec<(O, TypeId, BTreeSet<AdtFieldSink>)>,
    by_zst: BTreeMap<TypeId, Vec<usize>>,
    by_field: BTreeMap<AdtFieldKey, Vec<usize>>,
    by_callee: BTreeMap<(AdtFieldKey, ItemId), Vec<usize>>,
}

impl<O: Copy> ErasedSinkDeps<O> {
    fn new(deps: Vec<(O, TypeId, BTreeSet<AdtFieldSink>)>) -> Self {
        let mut by_zst: BTreeMap<TypeId, Vec<usize>> = BTreeMap::new();
        let mut by_field: BTreeMap<AdtFieldKey, Vec<usize>> = BTreeMap::new();
        let mut by_callee: BTreeMap<(AdtFieldKey, ItemId), Vec<usize>> = BTreeMap::new();
        for (di, &(_, zst, ref sinks)) in deps.iter().enumerate() {
            by_zst.entry(zst).or_default().push(di);
            for &(fk, callee_opt) in sinks {
                by_field.entry(fk).or_default().push(di);
                if let Some(cid) = callee_opt {
                    by_callee.entry((fk, cid)).or_default().push(di);
                }
            }
        }
        Self {
            deps,
            by_zst,
            by_field,
            by_callee,
        }
    }

    fn triggered_owner(
        &self,
        di: usize,
        disqualified_zsts: &BTreeSet<TypeId>,
        active_keys: &BTreeSet<AdtFieldKey>,
        disqualified_fields: &BTreeSet<AdtFieldKey>,
        active_callees: &BTreeSet<(AdtFieldKey, ItemId)>,
        disqualified_callees: &BTreeSet<(AdtFieldKey, ItemId)>,
    ) -> Option<O> {
        let (owner, zst, ref sinks) = self.deps[di];
        if !disqualified_zsts.contains(&zst) {
            return None;
        }
        let any_unsafe = sinks.iter().any(|&(fk, callee_opt)| {
            let field_safe = active_keys.contains(&fk) && !disqualified_fields.contains(&fk);
            let callee_safe = callee_opt.is_some_and(|cid| {
                let pair = (fk, cid);
                active_callees.contains(&pair) && !disqualified_callees.contains(&pair)
            });
            !field_safe && !callee_safe
        });
        any_unsafe.then_some(owner)
    }
}

struct Stage4FixpointState {
    active_keys: BTreeSet<AdtFieldKey>,
    active_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    disqualified_zsts: BTreeSet<TypeId>,
    ref_to_arith_raw_types: BTreeSet<TypeId>,
    disqualified_fields: BTreeSet<AdtFieldKey>,
    disqualified_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    zst_worklist: Vec<TypeId>,
    ref_worklist: Vec<TypeId>,
    field_worklist: Vec<AdtFieldKey>,
    callee_worklist: Vec<(AdtFieldKey, ItemId)>,
}

impl Stage4FixpointState {
    fn trigger_sink_tables(
        &mut self,
        erased_ref: &ErasedSinkDeps<TypeId>,
        ref_idxs: Option<&[usize]>,
        erased_field: &ErasedSinkDeps<AdtFieldKey>,
        field_idxs: Option<&[usize]>,
        erased_callee: &ErasedSinkDeps<(AdtFieldKey, ItemId)>,
        callee_idxs: Option<&[usize]>,
    ) {
        if let Some(idxs) = ref_idxs {
            for &di in idxs {
                if let Some(ref_ty) = erased_ref.triggered_owner(
                    di,
                    &self.disqualified_zsts,
                    &self.active_keys,
                    &self.disqualified_fields,
                    &self.active_callees,
                    &self.disqualified_callees,
                ) {
                    if self.ref_to_arith_raw_types.insert(ref_ty) {
                        self.ref_worklist.push(ref_ty);
                    }
                }
            }
        }
        if let Some(idxs) = field_idxs {
            for &di in idxs {
                if let Some(owner_field) = erased_field.triggered_owner(
                    di,
                    &self.disqualified_zsts,
                    &self.active_keys,
                    &self.disqualified_fields,
                    &self.active_callees,
                    &self.disqualified_callees,
                ) {
                    if self.disqualified_fields.insert(owner_field) {
                        self.field_worklist.push(owner_field);
                    }
                }
            }
        }
        if let Some(idxs) = callee_idxs {
            for &di in idxs {
                if let Some(owner_callee) = erased_callee.triggered_owner(
                    di,
                    &self.disqualified_zsts,
                    &self.active_keys,
                    &self.disqualified_fields,
                    &self.active_callees,
                    &self.disqualified_callees,
                ) {
                    if self.disqualified_callees.insert(owner_callee) {
                        self.callee_worklist.push(owner_callee);
                    }
                }
            }
        }
    }
}

pub(in super::super) fn solve_erased_cast_stage4(inputs: Stage4Inputs) -> ErasedCastFacts {
    let Stage4Inputs {
        erased_cast_targets,
        ref_to_arith_raw_types,
        ref_rev_edges,
        zst_to_ref_deps,
        erased_ref_deps,
        candidate_zsts,
        disqualified_zsts,
        zst_rev_edges,
        ref_to_zst_deps,
        active_keys,
        active_fn_fields,
        disqualified_fields,
        ref_to_field_deps,
        zst_to_field_deps,
        erased_field_deps,
        active_callees,
        disqualified_callees,
        ref_to_callee_deps,
        zst_to_callee_deps,
        erased_callee_deps,
    } = inputs;

    let erased_ref = ErasedSinkDeps::new(erased_ref_deps);
    let erased_field = ErasedSinkDeps::new(erased_field_deps);
    let erased_callee = ErasedSinkDeps::new(erased_callee_deps);

    let mut state = Stage4FixpointState {
        zst_worklist: disqualified_zsts.iter().copied().collect(),
        ref_worklist: ref_to_arith_raw_types.iter().copied().collect(),
        field_worklist: disqualified_fields.iter().copied().collect(),
        callee_worklist: disqualified_callees.iter().copied().collect(),
        active_keys,
        active_callees,
        disqualified_zsts,
        ref_to_arith_raw_types,
        disqualified_fields,
        disqualified_callees,
    };

    // Stage 4: coupled monotone fixpoint propagating ZST, safe-ref, whole-field, and per-callee
    // disqualifications.
    while !state.zst_worklist.is_empty()
        || !state.ref_worklist.is_empty()
        || !state.field_worklist.is_empty()
        || !state.callee_worklist.is_empty()
    {
        while let Some(bad_z) = state.zst_worklist.pop() {
            if let Some(preds) = zst_rev_edges.get(&bad_z) {
                for &pred_z in preds {
                    if state.disqualified_zsts.insert(pred_z) {
                        state.zst_worklist.push(pred_z);
                    }
                }
            }
            if let Some(ref_tys) = zst_to_ref_deps.get(&bad_z) {
                for &t in ref_tys {
                    if state.ref_to_arith_raw_types.insert(t) {
                        state.ref_worklist.push(t);
                    }
                }
            }
            if let Some(fields) = zst_to_field_deps.get(&bad_z) {
                for &fk in fields {
                    if state.disqualified_fields.insert(fk) {
                        state.field_worklist.push(fk);
                    }
                }
            }
            if let Some(callees) = zst_to_callee_deps.get(&bad_z) {
                for &pair in callees {
                    if state.disqualified_callees.insert(pair) {
                        state.callee_worklist.push(pair);
                    }
                }
            }
            state.trigger_sink_tables(
                &erased_ref,
                erased_ref.by_zst.get(&bad_z).map(Vec::as_slice),
                &erased_field,
                erased_field.by_zst.get(&bad_z).map(Vec::as_slice),
                &erased_callee,
                erased_callee.by_zst.get(&bad_z).map(Vec::as_slice),
            );
        }
        while let Some(bad_ref) = state.ref_worklist.pop() {
            if let Some(preds) = ref_rev_edges.get(&bad_ref) {
                for &pred_ref in preds {
                    if state.ref_to_arith_raw_types.insert(pred_ref) {
                        state.ref_worklist.push(pred_ref);
                    }
                }
            }
            if let Some(zsts) = ref_to_zst_deps.get(&bad_ref) {
                for &z in zsts {
                    if state.disqualified_zsts.insert(z) {
                        state.zst_worklist.push(z);
                    }
                }
            }
            if let Some(fields) = ref_to_field_deps.get(&bad_ref) {
                for &fk in fields {
                    if state.disqualified_fields.insert(fk) {
                        state.field_worklist.push(fk);
                    }
                }
            }
            if let Some(callees) = ref_to_callee_deps.get(&bad_ref) {
                for &pair in callees {
                    if state.disqualified_callees.insert(pair) {
                        state.callee_worklist.push(pair);
                    }
                }
            }
        }
        while let Some(bad_field) = state.field_worklist.pop() {
            state.trigger_sink_tables(
                &erased_ref,
                erased_ref.by_field.get(&bad_field).map(Vec::as_slice),
                &erased_field,
                erased_field.by_field.get(&bad_field).map(Vec::as_slice),
                &erased_callee,
                erased_callee.by_field.get(&bad_field).map(Vec::as_slice),
            );
        }
        while let Some(bad_callee) = state.callee_worklist.pop() {
            state.trigger_sink_tables(
                &erased_ref,
                erased_ref.by_callee.get(&bad_callee).map(Vec::as_slice),
                &erased_field,
                erased_field.by_callee.get(&bad_callee).map(Vec::as_slice),
                &erased_callee,
                erased_callee.by_callee.get(&bad_callee).map(Vec::as_slice),
            );
        }
    }

    let non_arith_zst_erasers = candidate_zsts
        .difference(&state.disqualified_zsts)
        .copied()
        .collect();
    let safe_erased_adt_fields = state
        .active_keys
        .difference(&state.disqualified_fields)
        .copied()
        .collect();
    let safe_erased_adt_callees: BTreeSet<(AdtFieldKey, ItemId)> = state
        .active_callees
        .difference(&state.disqualified_callees)
        .copied()
        .collect();
    let mut adt_key_fn_fidx = BTreeMap::new();
    for &(key, _) in &safe_erased_adt_callees {
        if let Some(&fn_fidx) = active_fn_fields.get(&key) {
            adt_key_fn_fidx.insert(key, fn_fidx);
        }
    }
    ErasedCastFacts {
        erased_cast_targets,
        non_arith_zst_erasers,
        safe_erased_adt_fields,
        safe_erased_adt_callees,
        adt_key_fn_fidx,
    }
}

/// Computes whole-program ZST-erasure facts across all reachable JIR functions:
/// - `erased_cast_targets`: peeled non-ZST target types of ZST→non-ZST casts (`__rt.note_prefix`).
/// - `non_arith_zst_erasers`: peeled ZST pointee types proven never to observe pointer arithmetic,
///   slice construction, comparison, address exposure, or arithmetic un-erasure, allowing
///   `pod_elem_view` elision on field raw pointers erased through those ZSTs while preserving
///   `__rt.erase` / `__rt.erase_indirect`.
/// - `safe_erased_adt_fields`: ADT field slots `(peeled_adt_ty, variant, ptr_field_idx)` proven to
///   carry single-element erased pointers paired exclusively with verified transmuted `FnDef`s.
/// - `safe_erased_adt_callees`: per-callee `(key, callee_item)` pairs where `key` passed Stage 2
///   pairing verification and `callee_item` independently passed Stage 3 + Stage 4 verification.
pub(crate) fn compute_erased_cast_facts(
    funcs: &[(&Func, &Interns)],
    allow_non_arith_zst: bool,
) -> ErasedCastFacts {
    if !allow_non_arith_zst {
        let target_chunks = map_func_chunks(funcs, |chunk| {
            let mut targets = BTreeSet::new();
            for &(func, interns) in chunk {
                collect_erased_cast_targets_in_func(&interns.types, func, &mut targets);
            }
            targets
        });
        let mut erased_cast_targets = BTreeSet::new();
        for chunk in target_chunks {
            erased_cast_targets.extend(chunk);
        }
        return ErasedCastFacts {
            erased_cast_targets,
            ..ErasedCastFacts::default()
        };
    }

    // Stage 1: fused parallel scan for erased_cast_targets, Pass A, Pass B, and ADT candidates.
    let stage1_chunks = map_func_chunks(funcs, scan_stage1_chunk);
    let mut erased_cast_targets = BTreeSet::new();
    let mut ref_to_arith_raw_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut ref_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut zst_to_ref_deps: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut erased_ref_deps: Vec<(TypeId, TypeId, BTreeSet<AdtFieldSink>)> = Vec::new();
    let mut candidate_zsts: BTreeSet<TypeId> = BTreeSet::new();
    let mut disqualified_zsts: BTreeSet<TypeId> = BTreeSet::new();
    let mut zst_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut ref_to_zst_deps: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut adt_candidates: BTreeMap<AdtFieldKey, CandidateDiscovery> = BTreeMap::new();

    for chunk in stage1_chunks {
        erased_cast_targets.extend(chunk.erased_cast_targets);
        ref_to_arith_raw_types.extend(chunk.ref_to_arith_raw_types);
        for (k, vs) in chunk.ref_rev_edges {
            ref_rev_edges.entry(k).or_default().extend(vs);
        }
        for (k, vs) in chunk.zst_to_ref_deps {
            zst_to_ref_deps.entry(k).or_default().extend(vs);
        }
        erased_ref_deps.extend(chunk.erased_ref_deps);
        candidate_zsts.extend(chunk.candidate_zsts);
        disqualified_zsts.extend(chunk.disqualified_zsts);
        for (k, vs) in chunk.zst_rev_edges {
            zst_rev_edges.entry(k).or_default().extend(vs);
        }
        for (k, vs) in chunk.ref_to_zst_deps {
            ref_to_zst_deps.entry(k).or_default().extend(vs);
        }
        for (key, disc) in chunk.adt_candidates {
            adt_candidates
                .entry(key)
                .and_modify(|prev| prev.merge(disc))
                .or_insert(disc);
        }
    }

    let mut active_by_adt: BTreeMap<TypeId, Vec<CandidateSpec>> = BTreeMap::new();
    let mut active_keys: BTreeSet<AdtFieldKey> = BTreeSet::new();
    let mut active_fn_fields: BTreeMap<AdtFieldKey, u32> = BTreeMap::new();
    for (key, disc) in adt_candidates {
        if let CandidateDiscovery::Unique(spec) = disc {
            active_by_adt.entry(spec.adt_ty).or_default().push(spec);
            active_keys.insert(key);
            active_fn_fields.insert(key, spec.fn_fidx);
        }
    }

    // Stage 2 & 3: whole-program fail-closed verification of candidate ADT fields & their callees.
    let mut disqualified_fields: BTreeSet<AdtFieldKey> = BTreeSet::new();
    let stage3 = if !active_keys.is_empty() {
        let active = ActiveCandidates {
            by_adt: active_by_adt,
        };
        let stage2_chunks = map_func_chunks(funcs, |chunk| {
            verify_stage2_chunk_specs(chunk, &active, None)
        });
        let mut recorded_callees: BTreeMap<AdtFieldKey, BTreeSet<RecordedCallee>> = BTreeMap::new();
        for chunk in stage2_chunks {
            for spec in chunk.disqualified_specs {
                disqualified_fields.insert(spec.key());
            }
            for (spec, cs) in chunk.recorded_callees {
                recorded_callees.entry(spec.key()).or_default().extend(cs);
            }
        }

        let mut func_by_item: BTreeMap<ItemId, Option<usize>> = BTreeMap::new();
        for (fi, &(func, _)) in funcs.iter().enumerate() {
            func_by_item
                .entry(func.item)
                .and_modify(|slot| *slot = None)
                .or_insert(Some(fi));
        }
        let mut with_callee = |id: ItemId, f: &mut dyn FnMut(&Func, &Interns)| {
            if let Some(fi) = func_by_item.get(&id).copied().flatten() {
                let (func, interns) = funcs[fi];
                f(func, interns);
            }
        };
        run_erased_cast_stage3_with(
            &active_keys,
            &recorded_callees,
            &mut disqualified_fields,
            &mut with_callee,
        )
    } else {
        Stage3Outputs::default()
    };

    solve_erased_cast_stage4(Stage4Inputs {
        erased_cast_targets,
        ref_to_arith_raw_types,
        ref_rev_edges,
        zst_to_ref_deps,
        erased_ref_deps,
        candidate_zsts,
        disqualified_zsts,
        zst_rev_edges,
        ref_to_zst_deps,
        active_keys,
        active_fn_fields,
        disqualified_fields,
        ref_to_field_deps: stage3.ref_to_field_deps,
        zst_to_field_deps: stage3.zst_to_field_deps,
        erased_field_deps: stage3.erased_field_deps,
        active_callees: stage3.active_callees,
        disqualified_callees: stage3.disqualified_callees,
        ref_to_callee_deps: stage3.ref_to_callee_deps,
        zst_to_callee_deps: stage3.zst_to_callee_deps,
        erased_callee_deps: stage3.erased_callee_deps,
    })
}
