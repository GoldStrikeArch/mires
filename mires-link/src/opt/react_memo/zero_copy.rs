//! Pass 5.4: Whole-program zero-copy memo `HostBox` clone elision.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, JsOp};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::StrId;

use crate::analysis::callgraph;
use crate::analysis::heap::{
    is_direct_global_vec_ty, is_vec_len_field, ty_effectively_needs_drop, HeapPlan,
};
use crate::item::{ItemKind, JsName, LinkItem, Linkage};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    BlockTarget, Carrier, CellDef, CellId, Dominators, Func, InvokeOp, Op, OpKind, PreAbi, Proj,
    RBlock, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, HostPayload, ItemId, StandardOperation,
    TypeId, UnaryOp,
};
use crate::jir::types::{AdtKind, RepresentationCandidate, TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};
use crate::opt::tx::{try_rewrite_func, TxOutcome};
use crate::opt::witness;

use super::callbacks::*;
use super::common::*;
use super::purity::*;
use super::read_only::*;

// =================================================================================================
// Pass 5.4: Whole-Program Zero-Copy Memo `HostBox` Clone Elision
// =================================================================================================

pub(super) const MAX_SLOT_EXCLUSIVITY_STATES: usize = 512;
pub(super) const MAX_CACHE_ROOT_STATES: usize = 128;

#[derive(Default)]
pub(super) struct DeadClonePlan {
    /// Side-effecting plain ops with `result == None` (`copy_nonoverlapping`, `SetField`,
    /// `StoreThrough`, `CellStore`, `Drop`, `CellAlloc`) removed directly before DCE.
    pub(super) effect_ops: BTreeSet<(RBlockId, usize)>,
    /// Value-producing clone ops (`NativeVecWithCapacity`, `NativeVecAsMutPtr`,
    /// `NativeVecAsSlice`, pure `Clone::clone` calls, `CellLoad`) swept in a post-DCE fixpoint
    /// ONLY once their `ValueId` has zero remaining uses (including dead `RTerm::Invoke`s!).
    pub(super) dead_values: BTreeSet<ValueId>,
    /// Side-effecting `RTerm::Invoke`s with `result == None` replaced by `Goto(normal)`.
    pub(super) dead_invokes: BTreeSet<RBlockId>,
}

impl DeadClonePlan {
    fn extend(&mut self, other: Self) {
        self.effect_ops.extend(other.effect_ops);
        self.dead_values.extend(other.dead_values);
        self.dead_invokes.extend(other.dead_invokes);
    }

    fn record_site(&mut self, func: &Func, bi: RBlockId, oi: usize) {
        if oi == func.blocks[bi].plain_ops.len() {
            if let Some(res) = func.blocks[bi].invoke_op().and_then(|inv| inv.result) {
                self.dead_values.insert(res);
            } else {
                self.dead_invokes.insert(bi);
            }
        } else if let Some(res) = func.blocks[bi].plain_ops[oi].result {
            self.dead_values.insert(res);
        } else {
            self.effect_ops.insert((bi, oi));
        }
    }
}

/// Traces a length value `len_v` back to the length of some `Vec<E, Global>` value `val` of type
/// `expected_ty`, recording any intermediate pure slice-conversion values into `dead_slices`.
pub(super) fn trace_vec_len_source_with_dead(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut v: ValueId,
    expected_ty: TypeId,
    dead_slices: &mut BTreeSet<ValueId>,
) -> Option<ValueId> {
    let types = &interns.types;
    for _ in 0..16 {
        let Some((bi, oi)) = du.defs[v] else {
            if let Some(arg) = unique_block_param_arg(func, v) {
                v = arg;
                continue;
            }
            return None;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s,
                ..
            } => {
                return trace_vec_ref_or_slice_source_with_dead(
                    func,
                    interns,
                    du,
                    *s,
                    expected_ty,
                    dead_slices,
                );
            }
            OpKind::Field { base, field, .. }
                if is_vec_len_field(types, interns, func.values[*base].ty, *field) =>
            {
                return trace_value_of_ty(func, interns, du, *base, expected_ty);
            }
            OpKind::Call {
                args,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
                ..
            } if args.len() == 1 => {
                dead_slices.insert(v);
                return trace_vec_ref_or_slice_source_with_dead(
                    func,
                    interns,
                    du,
                    args[0],
                    expected_ty,
                    dead_slices,
                );
            }
            _ => return None,
        }
    }
    None
}

pub(super) fn trace_vec_len_source(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    v: ValueId,
    expected_ty: TypeId,
) -> Option<ValueId> {
    let mut ignored = BTreeSet::new();
    trace_vec_len_source_with_dead(func, interns, du, v, expected_ty, &mut ignored)
}

/// Traces a `&Vec`, `&[E]`, `*const E`, or `Vec` value back to the owning `ValueId` of type
/// `expected_ty`.
pub(super) fn trace_vec_ref_or_slice_source_with_dead(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut v: ValueId,
    expected_ty: TypeId,
    dead_slices: &mut BTreeSet<ValueId>,
) -> Option<ValueId> {
    let types = &interns.types;
    for _ in 0..24 {
        if func.values[v].ty == expected_ty {
            return Some(v);
        }
        let Some((bi, oi)) = du.defs[v] else {
            if let Some(arg) = unique_block_param_arg(func, v) {
                v = arg;
                continue;
            }
            return None;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => v = *s,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } => v = *s,
            OpKind::SliceView { ptr, .. } => v = *ptr,
            OpKind::CellLoad(c) => v = unique_cell_store_val(func, *c)?,
            OpKind::Field { base, field, .. }
                if !is_vec_len_field(types, interns, func.values[*base].ty, *field) =>
            {
                v = *base;
            }
            OpKind::BorrowView {
                root: Root::Value(s),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(s),
                path,
                mutable: false,
            } => {
                if path.is_empty() || path.iter().all(|p| matches!(p, Proj::Deref)) {
                    v = *s;
                } else {
                    return None;
                }
            }
            OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                path,
                mutable: false,
            } => {
                if path.is_empty() {
                    v = unique_cell_store_val(func, *c)?;
                } else {
                    return None;
                }
            }
            OpKind::Call {
                args,
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecAsSlice
                        | StandardOperation::NativeVecAsSlice
                        | StandardOperation::NativeVecAsPtr,
                    ),
                ..
            } if args.len() == 1 => {
                dead_slices.insert(v);
                v = args[0];
            }
            _ => return None,
        }
    }
    (func.values[v].ty == expected_ty).then_some(v)
}

pub(super) fn trace_vec_ref_or_slice_source(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    v: ValueId,
    expected_ty: TypeId,
) -> Option<ValueId> {
    let mut ignored = BTreeSet::new();
    trace_vec_ref_or_slice_source_with_dead(func, interns, du, v, expected_ty, &mut ignored)
}

pub(super) struct CellAggregateFieldWrites {
    pub(super) non_zst_fields: Vec<(u32, TypeId)>,
    pub(super) field_writes: BTreeMap<u32, (ValueId, (RBlockId, usize))>,
    pub(super) plan: DeadClonePlan,
}

/// Extracts exact per-field `StoreThrough` writes into a freshly allocated local struct/tuple cell
/// (`CellAlloc` + `BorrowView(Cell(c), [Field(fi)])` + `StoreThrough` + single `CellLoad(c)`).
pub(super) fn extract_cell_aggregate_field_writes(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &HeapPlan,
    cell: CellId,
    expected_ty: TypeId,
) -> Option<CellAggregateFieldWrites> {
    let types = &interns.types;
    if func.cells[cell].ty != expected_ty {
        return None;
    }
    let non_zst_fields: Vec<(u32, TypeId)> =
        match types.get(types.peeled(expected_ty)).map(|d| &d.kind) {
            Some(TypeKind::Tuple(elems)) => elems
                .iter()
                .enumerate()
                .filter_map(|(i, &t)| (!types.is_zst(t)).then_some((i as u32, t)))
                .collect(),
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            }) => fields
                .iter()
                .enumerate()
                .filter_map(|(i, f)| (!types.is_zst(f.ty)).then_some((i as u32, f.ty)))
                .collect(),
            _ => return None,
        };
    if non_zst_fields.is_empty() {
        return None;
    }

    let mut plan = DeadClonePlan::default();
    let mut field_writes: BTreeMap<u32, (ValueId, (RBlockId, usize))> = BTreeMap::new();
    let mut load_count = 0usize;

    for (bi, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellAlloc(c) if *c == cell => {
                    plan.record_site(func, bi, oi);
                }
                OpKind::CellStore { cell: c, .. } if *c == cell => return None,
                OpKind::CellLoad(c) if *c == cell => {
                    load_count += 1;
                    if load_count > 1 {
                        return None;
                    }
                    plan.record_site(func, bi, oi);
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    path: dp,
                    glue,
                } if *c == cell => {
                    if !is_effectively_noop_drop(
                        func,
                        interns,
                        funcs,
                        Some(heap),
                        Root::Cell(*c),
                        dp,
                        glue,
                    ) {
                        return None;
                    }
                    plan.record_site(func, bi, oi);
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if *c == cell => {
                    let [Proj::Field { field, .. }] = path.as_slice() else {
                        return None;
                    };
                    let ptr_res = op.result?;
                    let mut pwork = vec![ptr_res];
                    let mut pvis = BTreeSet::from([ptr_res]);
                    let mut wrote = false;
                    while let Some(pv) = pwork.pop() {
                        if du.term_uses[pv] {
                            return None;
                        }
                        for &(ubi, uoi) in &du.uses[pv] {
                            let uop = func.blocks[ubi].op(uoi)?;
                            match &uop.kind {
                                OpKind::Copy(s) | OpKind::Move(s) if *s == pv => {
                                    let ur = uop.result?;
                                    if pvis.insert(ur) {
                                        pwork.push(ur);
                                    }
                                }
                                OpKind::Cast {
                                    kind:
                                        CastKind::PtrToPtr
                                        | CastKind::Subtype
                                        | CastKind::PointerCoercion,
                                    v: s,
                                    ..
                                } if *s == pv => {
                                    let ur = uop.result?;
                                    if pvis.insert(ur) {
                                        pwork.push(ur);
                                    }
                                }
                                OpKind::StoreThrough { ptr, v: stored }
                                    if *ptr == pv && *stored != pv =>
                                {
                                    if wrote || field_writes.contains_key(field) {
                                        return None;
                                    }
                                    wrote = true;
                                    field_writes.insert(*field, (*stored, (ubi, uoi)));
                                    plan.record_site(func, ubi, uoi);
                                }
                                _ => return None,
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if load_count != 1 {
        return None;
    }
    if !non_zst_fields
        .iter()
        .all(|(fi, _)| field_writes.contains_key(fi))
    {
        return None;
    }
    Some(CellAggregateFieldWrites {
        non_zst_fields,
        field_writes,
        plan,
    })
}

pub(super) fn trace_value_of_ty(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut v: ValueId,
    expected_ty: TypeId,
) -> Option<ValueId> {
    for _ in 0..12 {
        if func.values[v].ty == expected_ty {
            return Some(v);
        }
        let (bi, oi) = du.defs[v]?;
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => v = *s,
            OpKind::CellLoad(c) => v = unique_cell_store_val(func, *c)?,
            OpKind::Call { args, .. }
                if matches!(
                    call_host_intrinsic(op, interns),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && args.len() == 1 =>
            {
                v = args[0];
            }
            _ => return None,
        }
    }
    (func.values[v].ty == expected_ty).then_some(v)
}

/// Recognizes an inline cell-backed `Vec::clone` (`NativeVecWithCapacity(len(src))` +
/// `copy_nonoverlapping(src, dst, len(src))` + `len` write) whose cell `cell` is never read except
/// at the single `CellLoad(cell)` feeding `BoxNew`, returning `(source_vec_val, dead_ops)`.
pub(super) fn match_inline_vec_clone_cell(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &HeapPlan,
    cell: CellId,
    expected_ty: TypeId,
) -> Option<(ValueId, DeadClonePlan)> {
    let types = &interns.types;
    if func.cells[cell].ty != expected_ty || !is_direct_global_vec_ty(types, expected_ty) {
        return None;
    }
    let mut plan = DeadClonePlan::default();
    let mut alloc_len: Option<(ValueId, ValueId)> = None; // (len_v, source_vec)
    let mut saw_copy_src: Option<ValueId> = None;
    let mut copy_counts: Vec<ValueId> = Vec::new();
    let mut cell_load_count = 0usize;

    for (bi, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellAlloc(c) if *c == cell => {
                    plan.record_site(func, bi, oi);
                }
                OpKind::CellStore { cell: c, v } if *c == cell => {
                    if alloc_len.is_some() {
                        return None;
                    }
                    let (wbi, woi) = du.defs[*v]?;
                    let wop = func.blocks[wbi].op(woi)?;
                    let OpKind::Call {
                        args,
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::NativeVecWithCapacity
                                | StandardOperation::VecWithCapacity,
                            ),
                        ..
                    } = &wop.kind
                    else {
                        return None;
                    };
                    if args.len() != 1 {
                        return None;
                    }
                    let src_vec = trace_vec_len_source(func, interns, du, args[0], expected_ty)?;
                    alloc_len = Some((args[0], src_vec));
                    plan.record_site(func, bi, oi);
                    if !du.term_uses[*v] && du.uses[*v].as_slice() == [(bi, oi)] {
                        plan.record_site(func, wbi, woi);
                    }
                }
                OpKind::CellLoad(c) if *c == cell => {
                    cell_load_count += 1;
                    if cell_load_count > 1 {
                        return None;
                    }
                    plan.record_site(func, bi, oi);
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    path: dp,
                    glue,
                } if *c == cell => {
                    if !is_effectively_noop_drop(
                        func,
                        interns,
                        funcs,
                        Some(heap),
                        Root::Cell(*c),
                        dp,
                        glue,
                    ) {
                        return None;
                    }
                    plan.record_site(func, bi, oi);
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if *c == cell => {
                    let ptr_res = op.result?;
                    let init_is_len = path.len() == 1
                        && matches!(path[0], Proj::Field { field, .. }
                            if is_vec_len_field(types, interns, expected_ty, field));
                    if !init_is_len && !path.is_empty() {
                        return None;
                    }
                    plan.record_site(func, bi, oi);
                    let mut pwork = vec![(ptr_res, init_is_len)];
                    let mut pvis = BTreeSet::from([(ptr_res, init_is_len)]);
                    while let Some((pv, is_len_ptr)) = pwork.pop() {
                        if du.term_uses[pv] {
                            for blk in &func.blocks {
                                match &blk.term {
                                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv))
                                        if *rv == pv =>
                                    {
                                        return None;
                                    }
                                    RTerm::Switch { scrut, .. } if *scrut == pv => return None,
                                    _ => {}
                                }
                                let mut ok = true;
                                blk.term.for_each_target(|t| {
                                    for (pos, &arg) in t.args.iter().enumerate() {
                                        if arg == pv {
                                            if let Some(&param) =
                                                func.blocks[t.block].params.get(pos)
                                            {
                                                if pvis.insert((param, is_len_ptr)) {
                                                    pwork.push((param, is_len_ptr));
                                                }
                                            } else {
                                                ok = false;
                                            }
                                        }
                                    }
                                });
                                if !ok {
                                    return None;
                                }
                            }
                        }
                        for &(ubi, uoi) in &du.uses[pv] {
                            let uop = func.blocks[ubi].op(uoi)?;
                            match &uop.kind {
                                OpKind::Copy(s) | OpKind::Move(s) if *s == pv => {
                                    let ur = uop.result?;
                                    plan.record_site(func, ubi, uoi);
                                    if pvis.insert((ur, is_len_ptr)) {
                                        pwork.push((ur, is_len_ptr));
                                    }
                                }
                                OpKind::Cast {
                                    kind:
                                        CastKind::PtrToPtr
                                        | CastKind::Subtype
                                        | CastKind::PointerCoercion,
                                    v: s,
                                    ..
                                } if *s == pv => {
                                    let ur = uop.result?;
                                    plan.record_site(func, ubi, uoi);
                                    if pvis.insert((ur, is_len_ptr)) {
                                        pwork.push((ur, is_len_ptr));
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Value(s),
                                    path: sub_path,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Value(s),
                                    path: sub_path,
                                    ..
                                } if *s == pv && !is_len_ptr => {
                                    let sub_is_len = match sub_path.as_slice() {
                                        [Proj::Deref, Proj::Field { field, .. }]
                                        | [Proj::Field { field, .. }] => {
                                            is_vec_len_field(types, interns, expected_ty, *field)
                                        }
                                        _ => false,
                                    };
                                    if !sub_is_len {
                                        return None;
                                    }
                                    let ur = uop.result?;
                                    plan.record_site(func, ubi, uoi);
                                    if pvis.insert((ur, true)) {
                                        pwork.push((ur, true));
                                    }
                                }
                                OpKind::Call {
                                    args,
                                    semantic:
                                        CallSemantic::Standard(
                                            StandardOperation::NativeVecAsMutPtr
                                            | StandardOperation::NativeVecAsMutSlice
                                            | StandardOperation::VecAsMutSlice,
                                        ),
                                    ..
                                } if args.as_slice() == [pv] && !is_len_ptr => {
                                    let ur = uop.result?;
                                    plan.record_site(func, ubi, uoi);
                                    if pvis.insert((ur, false)) {
                                        pwork.push((ur, false));
                                    }
                                }
                                OpKind::Intrinsic { name, args, .. }
                                    if matches!(
                                        interns.str(*name),
                                        Some("copy_nonoverlapping" | "copy")
                                    ) && args.len() >= 3
                                        && args[1] == pv
                                        && args[0] != pv
                                        && !is_len_ptr =>
                                {
                                    let src_vec = trace_vec_ref_or_slice_source_with_dead(
                                        func,
                                        interns,
                                        du,
                                        args[0],
                                        expected_ty,
                                        &mut plan.dead_values,
                                    )?;
                                    if let Some(prev_src) = saw_copy_src {
                                        if prev_src != src_vec {
                                            return None;
                                        }
                                    } else {
                                        saw_copy_src = Some(src_vec);
                                    }
                                    copy_counts.push(args[2]);
                                    plan.record_site(func, ubi, uoi);
                                }
                                OpKind::StoreThrough { ptr, v: stored }
                                    if *ptr == pv && *stored != pv && is_len_ptr =>
                                {
                                    plan.record_site(func, ubi, uoi);
                                }
                                _ => return None,
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let (len_v, src_from_len) = alloc_len?;
    let src_from_copy = saw_copy_src?;
    if src_from_len != src_from_copy || cell_load_count != 1 {
        return None;
    }
    if !copy_counts.iter().all(|&c| {
        c == len_v || trace_vec_len_source(func, interns, du, c, expected_ty) == Some(src_from_len)
    }) {
        return None;
    }
    Some((src_from_len, plan))
}

/// Recognizes an inline SSA-form `Vec::clone` (after `cell_promote` / `sroa`) where `r0` is
/// allocated via `NativeVecWithCapacity(len(src))` and mutated exclusively by
/// `copy_nonoverlapping(src, dst, len)` + `.len` update before feeding `BoxNew`.
#[expect(
    clippy::too_many_lines,
    reason = "verifies exclusive SSA ownership and exact Vec::clone copy_nonoverlapping + len update"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "threads funcs and heap for no-op drop checks on SSA inline Vec clones"
)]
pub(super) fn match_inline_vec_clone_ssa(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &HeapPlan,
    expr: ValueId,
    expected_ty: TypeId,
    box_site: (RBlockId, usize),
) -> Option<(ValueId, DeadClonePlan)> {
    let types = &interns.types;
    if func.values[expr].ty != expected_ty || !is_direct_global_vec_ty(types, expected_ty) {
        return None;
    }
    // Trace back from `expr` (possibly a merge block param of `if l > 0`) to a single
    // `NativeVecWithCapacity` / `VecWithCapacity` root `r0`.
    let mut r0_cand: Option<ValueId> = None;
    let mut bwork = vec![expr];
    let mut bvis = BTreeSet::from([expr]);
    while let Some(cur) = bwork.pop() {
        if let Some((bi, oi)) = du.defs[cur] {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) => {
                    if bvis.insert(*s) {
                        bwork.push(*s);
                    }
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::NativeVecWithCapacity
                            | StandardOperation::VecWithCapacity,
                        ),
                    ..
                } => {
                    if let Some(prev) = r0_cand {
                        if prev != cur {
                            return None;
                        }
                    } else {
                        r0_cand = Some(cur);
                    }
                }
                _ => return None,
            }
        } else {
            let mut found = false;
            for (bbi, bblk) in func.blocks.iter_enumerated() {
                if let Some(pos) = bblk.params.iter().position(|&p| p == cur) {
                    if bbi == RBlockId(0) {
                        return None;
                    }
                    found = true;
                    for pblk in &func.blocks {
                        pblk.term.for_each_target(|t| {
                            if t.block == bbi {
                                if let Some(&arg) = t.args.get(pos) {
                                    if bvis.insert(arg) {
                                        bwork.push(arg);
                                    }
                                }
                            }
                        });
                    }
                    break;
                }
            }
            if !found {
                return None;
            }
        }
    }
    let r0 = r0_cand?;
    let (r0_bi, r0_oi) = du.defs[r0]?;
    let OpKind::Call { args: r0_args, .. } = &func.blocks[r0_bi].op(r0_oi)?.kind else {
        return None;
    };
    if r0_args.len() != 1 {
        return None;
    }
    let len_v = r0_args[0];
    let mut plan = DeadClonePlan::default();
    let src_from_len = trace_vec_len_source_with_dead(
        func,
        interns,
        du,
        len_v,
        expected_ty,
        &mut plan.dead_values,
    )?;

    // Walk forward from `r0`, verifying EVERY use is strictly inline clone ops or `box_site`.
    plan.record_site(func, r0_bi, r0_oi);
    let mut saw_copy_src: Option<ValueId> = None;
    let mut copy_counts: Vec<ValueId> = Vec::new();
    let mut saw_box = false;
    let mut fwork = vec![r0];
    let mut fvis = BTreeSet::from([r0]);
    while let Some(v) = fwork.pop() {
        if du.term_uses[v] {
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == v => return None,
                    RTerm::Switch { scrut, .. } if *scrut == v => return None,
                    _ => {}
                }
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                if fvis.insert(param) {
                                    fwork.push(param);
                                }
                            }
                        }
                    }
                });
            }
        }
        for &(bi, oi) in &du.uses[v] {
            if (bi, oi) == box_site {
                saw_box = true;
                continue;
            }
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    let res = op.result?;
                    if fvis.insert(res) {
                        fwork.push(res);
                    }
                }
                OpKind::SetField { base, field, .. }
                    if *base == v && is_vec_len_field(types, interns, expected_ty, *field) =>
                {
                    plan.record_site(func, bi, oi);
                }
                OpKind::Drop {
                    root,
                    path: dp,
                    glue,
                } if is_effectively_noop_drop(
                    func,
                    interns,
                    funcs,
                    Some(heap),
                    *root,
                    dp,
                    glue,
                ) =>
                {
                    plan.record_site(func, bi, oi);
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(s),
                    path,
                    ..
                } if *s == v => {
                    let ptr_res = op.result?;
                    let init_is_len = path.len() == 1
                        && matches!(path[0], Proj::Field { field, .. }
                            if is_vec_len_field(types, interns, expected_ty, field));
                    if !init_is_len && !path.is_empty() {
                        return None;
                    }
                    let mut pwork = vec![(ptr_res, init_is_len)];
                    let mut pvis = BTreeSet::from([(ptr_res, init_is_len)]);
                    while let Some((pv, is_len_ptr)) = pwork.pop() {
                        if du.term_uses[pv] {
                            for blk in &func.blocks {
                                match &blk.term {
                                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv))
                                        if *rv == pv =>
                                    {
                                        return None;
                                    }
                                    RTerm::Switch { scrut, .. } if *scrut == pv => return None,
                                    _ => {}
                                }
                                let mut ok = true;
                                blk.term.for_each_target(|t| {
                                    for (pos, &arg) in t.args.iter().enumerate() {
                                        if arg == pv {
                                            if let Some(&param) =
                                                func.blocks[t.block].params.get(pos)
                                            {
                                                if pvis.insert((param, is_len_ptr)) {
                                                    pwork.push((param, is_len_ptr));
                                                }
                                            } else {
                                                ok = false;
                                            }
                                        }
                                    }
                                });
                                if !ok {
                                    return None;
                                }
                            }
                        }
                        for &(ubi, uoi) in &du.uses[pv] {
                            let uop = func.blocks[ubi].op(uoi)?;
                            match &uop.kind {
                                OpKind::Copy(s) | OpKind::Move(s) if *s == pv => {
                                    let ur = uop.result?;
                                    if pvis.insert((ur, is_len_ptr)) {
                                        pwork.push((ur, is_len_ptr));
                                    }
                                }
                                OpKind::Cast {
                                    kind:
                                        CastKind::PtrToPtr
                                        | CastKind::Subtype
                                        | CastKind::PointerCoercion,
                                    v: s,
                                    ..
                                } if *s == pv => {
                                    let ur = uop.result?;
                                    if pvis.insert((ur, is_len_ptr)) {
                                        pwork.push((ur, is_len_ptr));
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Value(s),
                                    path: sub_path,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Value(s),
                                    path: sub_path,
                                    ..
                                } if *s == pv && !is_len_ptr => {
                                    let sub_is_len = match sub_path.as_slice() {
                                        [Proj::Deref, Proj::Field { field, .. }]
                                        | [Proj::Field { field, .. }] => {
                                            is_vec_len_field(types, interns, expected_ty, *field)
                                        }
                                        _ => false,
                                    };
                                    if !sub_is_len {
                                        return None;
                                    }
                                    let ur = uop.result?;
                                    if pvis.insert((ur, true)) {
                                        pwork.push((ur, true));
                                    }
                                }
                                OpKind::Call {
                                    args,
                                    semantic:
                                        CallSemantic::Standard(
                                            StandardOperation::NativeVecAsMutPtr
                                            | StandardOperation::NativeVecAsMutSlice
                                            | StandardOperation::VecAsMutSlice,
                                        ),
                                    ..
                                } if args.as_slice() == [pv] && !is_len_ptr => {
                                    let ur = uop.result?;
                                    plan.record_site(func, ubi, uoi);
                                    if pvis.insert((ur, false)) {
                                        pwork.push((ur, false));
                                    }
                                }
                                OpKind::Intrinsic { name, args, .. }
                                    if matches!(
                                        interns.str(*name),
                                        Some("copy_nonoverlapping" | "copy")
                                    ) && args.len() >= 3
                                        && args[1] == pv
                                        && args[0] != pv
                                        && !is_len_ptr =>
                                {
                                    let src_vec = trace_vec_ref_or_slice_source_with_dead(
                                        func,
                                        interns,
                                        du,
                                        args[0],
                                        expected_ty,
                                        &mut plan.dead_values,
                                    )?;
                                    if let Some(prev_src) = saw_copy_src {
                                        if prev_src != src_vec {
                                            return None;
                                        }
                                    } else {
                                        saw_copy_src = Some(src_vec);
                                    }
                                    copy_counts.push(args[2]);
                                    plan.record_site(func, ubi, uoi);
                                }
                                OpKind::StoreThrough { ptr, v: stored }
                                    if *ptr == pv && *stored != pv && is_len_ptr =>
                                {
                                    plan.record_site(func, ubi, uoi);
                                }
                                _ => return None,
                            }
                        }
                    }
                }
                _ => return None,
            }
        }
    }

    if !saw_box
        || saw_copy_src != Some(src_from_len)
        || !copy_counts.iter().all(|&c| {
            c == len_v
                || trace_vec_len_source(func, interns, du, c, expected_ty) == Some(src_from_len)
        })
    {
        return None;
    }
    Some((src_from_len, plan))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ClonedTarget {
    Whole(ValueId),
    FieldOf { base: ValueId, field: u32 },
}

/// Traces `&val` or `&val.field` (single field projection) back to `ClonedTarget`.
pub(super) fn trace_ref_arg_source(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut v: ValueId,
    expected_pointee_ty: TypeId,
) -> Option<ClonedTarget> {
    let types = &interns.types;
    for _ in 0..16 {
        let Some((bi, oi)) = du.defs[v] else {
            if let Some(arg) = unique_block_param_arg(func, v) {
                v = arg;
                continue;
            }
            return None;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } => v = *s,
            OpKind::CellLoad(c) => v = unique_cell_store_val(func, *c)?,
            OpKind::BorrowView {
                root,
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root,
                path,
                mutable: false,
            } => {
                let root_val = match *root {
                    Root::Value(rv) => rv,
                    Root::Cell(c) => unique_cell_store_val(func, c)?,
                };
                if path.is_empty() {
                    if func.values[root_val].ty == expected_pointee_ty {
                        return Some(ClonedTarget::Whole(root_val));
                    }
                    return None;
                }
                if path.iter().all(|p| matches!(p, Proj::Deref)) {
                    v = root_val;
                    continue;
                }
                if let Some((Proj::Field { field, ty }, prefix)) = path.split_last() {
                    if *ty == expected_pointee_ty && prefix.iter().all(|p| matches!(p, Proj::Deref))
                    {
                        if prefix.is_empty() {
                            return Some(ClonedTarget::FieldOf {
                                base: root_val,
                                field: *field,
                            });
                        }
                        // Unwrap `&base` (`BorrowView(base, [], false)` / `Copy` / block param)
                        // behind `[Proj::Deref, ..., Proj::Field { field, ty }]`.
                        let mut base_cur = root_val;
                        for _ in 0..12 {
                            if !is_any_ref_or_ptr(types, func.values[base_cur].ty) {
                                return Some(ClonedTarget::FieldOf {
                                    base: base_cur,
                                    field: *field,
                                });
                            }
                            let Some((bbi, boi)) = du.defs[base_cur] else {
                                if let Some(arg) = unique_block_param_arg(func, base_cur) {
                                    base_cur = arg;
                                    continue;
                                }
                                break;
                            };
                            let Some(bop) = func.blocks[bbi].op(boi) else {
                                break;
                            };
                            match &bop.kind {
                                OpKind::Copy(s) | OpKind::Move(s) => base_cur = *s,
                                OpKind::Cast {
                                    kind:
                                        CastKind::PtrToPtr
                                        | CastKind::Subtype
                                        | CastKind::PointerCoercion,
                                    v: s,
                                    ..
                                } => base_cur = *s,
                                OpKind::CellLoad(c) => {
                                    base_cur = unique_cell_store_val(func, *c)?;
                                }
                                OpKind::BorrowView {
                                    root: broot,
                                    path: bpath,
                                    mutable: false,
                                }
                                | OpKind::RawView {
                                    root: broot,
                                    path: bpath,
                                    mutable: false,
                                } if bpath.is_empty() => {
                                    base_cur = match *broot {
                                        Root::Value(rv) => rv,
                                        Root::Cell(c) => unique_cell_store_val(func, c)?,
                                    };
                                }
                                _ => break,
                            }
                        }
                        return None;
                    }
                }
                return None;
            }
            OpKind::Call {
                args,
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecAsSlice
                        | StandardOperation::NativeVecAsSlice
                        | StandardOperation::StringAsStr
                        | StandardOperation::NativeStrAsStr,
                    ),
                ..
            } if args.len() == 1 => {
                v = args[0];
            }
            _ => {
                if is_direct_global_vec_ty(types, expected_pointee_ty) {
                    if let Some(sv) =
                        trace_vec_ref_or_slice_source(func, interns, du, v, expected_pointee_ty)
                    {
                        return Some(ClonedTarget::Whole(sv));
                    }
                }
                return None;
            }
        }
    }
    None
}

/// Checks that `val` is used ONLY by `allowed_consumer` (plus trivial noop drops).
pub(super) fn has_only_consumer(
    func: &Func,
    du: &DefsAndUses,
    val: ValueId,
    allowed_consumer: (RBlockId, usize),
) -> bool {
    if du.term_uses[val] {
        return false;
    }
    du.uses[val].iter().all(|&(bi, oi)| {
        (bi, oi) == allowed_consumer
            || func.blocks[bi].op(oi).is_some_and(|op| {
                matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                )
            })
    })
}

/// Traces `expr` (fed into `consumer_site`) to determine if it is a pure structural clone of a
/// value (or field of a value), collecting the exact dead clone ops to remove upon elision.
#[expect(
    clippy::too_many_arguments,
    reason = "recursive pure-clone recognizer covering direct clone calls, inline Vec::clone, and Aggregate field clones"
)]
pub(super) fn trace_pure_clone_expr(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &HeapPlan,
    identity_clone_fns: &BTreeSet<JsName>,
    expr: ValueId,
    expected_ty: TypeId,
    consumer_site: (RBlockId, usize),
    depth: u8,
) -> Option<(ClonedTarget, DeadClonePlan)> {
    if depth > 4 {
        return None;
    }
    let types = &interns.types;
    // Inline SSA `Vec::clone` (may end at a merge block param!).
    if let Some((src, plan)) = match_inline_vec_clone_ssa(
        func,
        interns,
        du,
        funcs,
        heap,
        expr,
        expected_ty,
        consumer_site,
    ) {
        return Some((ClonedTarget::Whole(src), plan));
    }

    let Some((bi, oi)) = du.defs[expr] else {
        if !has_only_consumer(func, du, expr, consumer_site) {
            return None;
        }
        // Unwrap a single-predecessor block param (`Goto(bb, [arg])`) when `arg` has no uses
        // outside that edge.
        let arg = unique_block_param_arg(func, expr)?;
        if !du.uses[arg].is_empty() {
            return None;
        }
        let mut arg_term_uses = 0usize;
        for blk in &func.blocks {
            blk.term.for_each_use(|u| {
                if u == arg {
                    arg_term_uses += 1;
                }
            });
        }
        if arg_term_uses != 1 {
            return None;
        }
        return trace_pure_clone_expr(
            func,
            interns,
            du,
            funcs,
            heap,
            identity_clone_fns,
            arg,
            expected_ty,
            (RBlockId(u32::MAX), usize::MAX),
            depth + 1,
        );
    };
    let op = func.blocks[bi].op(oi)?;
    let only_this_consumer = |v: ValueId| -> bool {
        if consumer_site.0 == RBlockId(u32::MAX) {
            // `v` is the unique edge argument to a single-use block param checked above.
            du.uses[v].is_empty()
        } else {
            has_only_consumer(func, du, v, consumer_site)
        }
    };
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) => {
            if !only_this_consumer(expr) {
                return None;
            }
            trace_pure_clone_expr(
                func,
                interns,
                du,
                funcs,
                heap,
                identity_clone_fns,
                *s,
                expected_ty,
                (bi, oi),
                depth + 1,
            )
        }
        OpKind::CellLoad(c) => {
            if !only_this_consumer(expr) {
                return None;
            }
            if let Some((src, plan)) =
                match_inline_vec_clone_cell(func, interns, du, funcs, heap, *c, expected_ty)
            {
                return Some((ClonedTarget::Whole(src), plan));
            }
            if let Some(CellAggregateFieldWrites {
                non_zst_fields,
                field_writes,
                plan: mut total_plan,
            }) =
                extract_cell_aggregate_field_writes(func, interns, du, funcs, heap, *c, expected_ty)
            {
                let mut common_base: Option<ValueId> = None;
                for (fi, fty) in non_zst_fields {
                    let &(stored, store_site) = field_writes.get(&fi)?;
                    let (ftarget, fplan) = trace_pure_clone_expr(
                        func,
                        interns,
                        du,
                        funcs,
                        heap,
                        identity_clone_fns,
                        stored,
                        fty,
                        store_site,
                        depth + 1,
                    )?;
                    let ClonedTarget::FieldOf { base, field } = ftarget else {
                        return None;
                    };
                    if field != fi || func.values[base].ty != expected_ty {
                        return None;
                    }
                    if let Some(prev) = common_base {
                        if prev != base {
                            return None;
                        }
                    } else {
                        common_base = Some(base);
                    }
                    total_plan.extend(fplan);
                }
                let base = common_base?;
                return Some((ClonedTarget::Whole(base), total_plan));
            }
            None
        }
        OpKind::Field {
            base,
            variant: None,
            field,
        } if func.values[expr].ty == expected_ty => Some((
            ClonedTarget::FieldOf {
                base: *base,
                field: *field,
            },
            DeadClonePlan::default(),
        )),
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } if args.len() == 1 && func.values[expr].ty == expected_ty => {
            if !only_this_consumer(expr) {
                return None;
            }
            let is_pure_clone_call = match semantic {
                CallSemantic::Ordinary => {
                    if let RCallee::Direct { link_name, .. } = callee {
                        interns
                            .str(*link_name)
                            .is_some_and(|s| identity_clone_fns.contains(s))
                    } else {
                        false
                    }
                }
                CallSemantic::Standard(
                    StandardOperation::VecClone
                    | StandardOperation::SliceToVec
                    | StandardOperation::NativeStrFromStr,
                ) => {
                    if let RCallee::Direct { link_name, .. } = callee {
                        interns.str(*link_name).is_some_and(|s| {
                            identity_clone_fns.contains(s)
                                || matches!(
                                    semantic,
                                    CallSemantic::Standard(StandardOperation::NativeStrFromStr)
                                )
                        })
                    } else {
                        false
                    }
                }
                _ => false,
            };
            if !is_pure_clone_call {
                return None;
            }
            let target = trace_ref_arg_source(func, interns, du, args[0], expected_ty)?;
            let mut plan = DeadClonePlan::default();
            plan.record_site(func, bi, oi);
            Some((target, plan))
        }
        OpKind::Aggregate {
            ty,
            variant: 0,
            fields,
            ..
        } if *ty == expected_ty && !fields.is_empty() => {
            if !only_this_consumer(expr) {
                return None;
            }
            let mut common_base: Option<ValueId> = None;
            let mut total_plan = DeadClonePlan::default();
            for (fi, &fv) in fields.iter().enumerate() {
                let fty = func.values[fv].ty;
                if types.is_zst(fty) {
                    continue;
                }
                let (ftarget, fplan) = trace_pure_clone_expr(
                    func,
                    interns,
                    du,
                    funcs,
                    heap,
                    identity_clone_fns,
                    fv,
                    fty,
                    (bi, oi),
                    depth + 1,
                )?;
                let ClonedTarget::FieldOf { base, field } = ftarget else {
                    return None;
                };
                if field != fi as u32 || func.values[base].ty != expected_ty {
                    return None;
                }
                if let Some(prev) = common_base {
                    if prev != base {
                        return None;
                    }
                } else {
                    common_base = Some(base);
                }
                total_plan.extend(fplan);
            }
            let base = common_base?;
            Some((ClonedTarget::Whole(base), total_plan))
        }
        _ => None,
    }
}

pub(super) fn value_def_block(func: &Func, du: &DefsAndUses, v: ValueId) -> Option<RBlockId> {
    if let Some((bi, _)) = du.defs[v] {
        return Some(bi);
    }
    for (bi, blk) in func.blocks.iter_enumerated() {
        if blk.params.contains(&v) {
            return Some(bi);
        }
    }
    None
}

/// Traces `box_arg` of `BoxNew([box_arg])` at `box_site` to `(source_val, dead_clone_plan)`:
/// - Either `box_arg` is a proven pure structural clone of `source_val` (whose dead clone ops are
///   recorded in `dead_clone_plan`), OR
/// - `box_arg` is a direct `Copy`/uncloned value that is ALSO consumed outside `box_site` (so an
///   impure or non-identity `Clone::clone` whose result feeds ONLY `BoxNew` fails closed!).
#[expect(
    clippy::too_many_arguments,
    reason = "traces BoxNew payload back to source value and dead clone ops"
)]
pub(super) fn trace_miss_box_arg(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    doms: &Dominators,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &HeapPlan,
    identity_clone_fns: &BTreeSet<JsName>,
    box_arg: ValueId,
    box_site: (RBlockId, usize),
) -> Option<(ValueId, DeadClonePlan)> {
    let payload_ty = func.values[box_arg].ty;
    if let Some((ClonedTarget::Whole(src), plan)) = trace_pure_clone_expr(
        func,
        interns,
        du,
        funcs,
        heap,
        identity_clone_fns,
        box_arg,
        payload_ty,
        box_site,
        0,
    ) {
        if value_def_block(func, du, src).is_some_and(|sb| doms.dominates(sb, box_site.0)) {
            return Some((src, plan));
        }
    }

    // Fallback: direct uncloned value (e.g. `Copy` struct where `val = f(); BoxNew(val); return val;`,
    // or `CellStore(c, val); BoxNew(CellLoad(c)); return CellLoad(c);`).
    // Unwrap trivial `Copy`/`Move`/single-pred block params/single-store `CellLoad` and require
    // that the underlying value (or cell) has at least one live use outside this `BoxNew` chain!
    let mut cur = box_arg;
    let mut chain_sites: BTreeSet<(RBlockId, usize)> = BTreeSet::from([box_site]);
    let mut chain_vals: BTreeSet<ValueId> = BTreeSet::from([box_arg]);
    for _ in 0..10 {
        let mut live_term_use = false;
        if du.term_uses[cur] {
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == cur => {
                        live_term_use = true;
                    }
                    RTerm::Switch { scrut, .. } if *scrut == cur => {
                        live_term_use = true;
                    }
                    _ => {}
                }
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == cur
                            && func.blocks[t.block]
                                .params
                                .get(pos)
                                .is_none_or(|p| !chain_vals.contains(p))
                        {
                            live_term_use = true;
                        }
                    }
                });
            }
        }
        let used_outside = live_term_use
            || du.uses[cur].iter().any(|site| {
                !chain_sites.contains(site)
                    && func.blocks[site.0].op(site.1).is_some_and(|op| {
                        !matches!(
                            op.kind,
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            }
                        )
                    })
            });
        if used_outside
            && value_def_block(func, du, cur).is_some_and(|sb| doms.dominates(sb, box_site.0))
        {
            return Some((cur, DeadClonePlan::default()));
        }
        let Some((bi, oi)) = du.defs[cur] else {
            let arg = unique_block_param_arg(func, cur)?;
            chain_vals.insert(arg);
            cur = arg;
            continue;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => {
                chain_sites.insert((bi, oi));
                chain_vals.insert(*s);
                cur = *s;
            }
            OpKind::CellLoad(c) => {
                let sv = unique_cell_store_val(func, *c)?;
                // Check if `c` has another live load/borrow outside `chain_sites` (e.g. miss-branch
                // return loading the same `Copy` struct cell after `BoxNew`).
                let cell_used_outside = func.blocks.iter_enumerated().any(|(cbi, cblk)| {
                    cblk.all_ops().enumerate().any(|(coi, cop)| {
                        (cbi, coi) != (bi, oi)
                            && !chain_sites.contains(&(cbi, coi))
                            && matches!(
                                cop.kind,
                                OpKind::CellLoad(cc) if cc == *c
                            )
                    })
                });
                if cell_used_outside
                    && value_def_block(func, du, sv)
                        .is_some_and(|sb| doms.dominates(sb, box_site.0))
                {
                    return Some((sv, DeadClonePlan::default()));
                }
                chain_sites.insert((bi, oi));
                chain_vals.insert(sv);
                cur = sv;
            }
            _ => return None,
        }
    }
    None
}

/// Checks whether a callee function `cname` is a pure `HostBox::<T>::get_cloned` / `host_box_val`
/// helper taking 1 param (`HostBox<T>` or `&HostBox<T>`) and returning a pure identity clone of `T`
/// via `BoxVal` or `BoxRef` with zero side effects.
#[expect(
    clippy::too_many_arguments,
    reason = "verifies single-box get_cloned / host_box_val helper purity across BoxVal and BoxRef"
)]
#[expect(
    clippy::too_many_lines,
    reason = "single-function fail-closed audit of HostBox get_cloned / host_box_val helpers"
)]
pub(super) fn is_pure_get_cloned_fn(
    cname: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    heap: &HeapPlan,
    identity_clone_fns: &BTreeSet<JsName>,
    expected_ty: TypeId,
    depth: u8,
) -> bool {
    if depth > 4 {
        return false;
    }
    let (Some(Ok(cf)), Some(ci)) = (
        funcs.get(cname),
        table.get(cname).and_then(|it| it.jir.interns()),
    ) else {
        return false;
    };
    if cf.params().len() != 1 || cf.sig.result != expected_ty {
        return false;
    }
    let types = &ci.types;
    let reach_ret = can_reach_return(cf);
    if !reach_ret[0] {
        return false;
    }
    let p0 = cf.params()[0];
    let mut box_aliases = BTreeSet::from([p0]);
    let mut visited_cells = BTreeSet::new();
    let mut zst_carriers: BTreeSet<ValueId> = BTreeSet::new();
    let mut zst_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut res_aliases: BTreeSet<ValueId> = BTreeSet::new();
    let mut saw_ret = false;

    let is_zst_v = |v: ValueId, carriers: &BTreeSet<ValueId>| -> bool {
        carriers.contains(&v) || is_zst_only_carrier_ty(types, cf.values[v].ty, 4)
    };

    for (bi, blk) in cf.blocks.iter_enumerated() {
        if !reach_ret[bi.0 as usize] {
            continue;
        }
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Const(_) => {
                    if let Some(r) = op.result {
                        if is_zst_only_carrier_ty(types, cf.values[r].ty, 4) {
                            zst_carriers.insert(r);
                        }
                    }
                }
                OpKind::CellAlloc(c) => {
                    if is_zst_only_carrier_ty(types, cf.cells[*c].ty, 4) {
                        zst_cells.insert(*c);
                    }
                }
                OpKind::CellStore { cell, v } => {
                    if box_aliases.contains(v) {
                        visited_cells.insert(*cell);
                    } else if is_zst_v(*v, &zst_carriers) {
                        zst_cells.insert(*cell);
                    } else {
                        return false;
                    }
                }
                OpKind::CellLoad(c) => {
                    if visited_cells.contains(c) {
                        if let Some(r) = op.result {
                            box_aliases.insert(r);
                        }
                    } else if let Some(r) = op.result {
                        if zst_cells.contains(c) || is_zst_v(r, &zst_carriers) {
                            zst_carriers.insert(r);
                        } else {
                            return false;
                        }
                    }
                }
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => {
                    if let Some(r) = op.result {
                        if box_aliases.contains(s) {
                            box_aliases.insert(r);
                        } else if res_aliases.contains(s) {
                            res_aliases.insert(r);
                        } else if is_zst_v(*s, &zst_carriers) || is_zst_v(r, &zst_carriers) {
                            zst_carriers.insert(r);
                        } else {
                            return false;
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } => {
                    if let Some(r) = op.result {
                        if box_aliases.contains(s) {
                            box_aliases.insert(r);
                        } else if is_zst_v(*s, &zst_carriers) || is_zst_v(r, &zst_carriers) {
                            zst_carriers.insert(r);
                        } else {
                            return false;
                        }
                    }
                }
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    let is_box = match *root {
                        Root::Value(v) => box_aliases.contains(&v),
                        Root::Cell(c) => visited_cells.contains(&c),
                    };
                    let is_zst_root = match *root {
                        Root::Value(v) => is_zst_v(v, &zst_carriers),
                        Root::Cell(c) => zst_cells.contains(&c),
                    };
                    if let Some(r) = op.result {
                        if is_box
                            && is_single_field_proj_path(
                                types,
                                cf.root_ty(*root).unwrap_or(expected_ty),
                                path,
                            )
                        {
                            box_aliases.insert(r);
                        } else if is_zst_root || is_zst_v(r, &zst_carriers) {
                            zst_carriers.insert(r);
                        } else {
                            return false;
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    if let Some(r) = op.result {
                        if single_non_zst_field(types, cf.values[r].ty)
                            .and_then(|(f, _)| fields.get(f as usize))
                            .is_some_and(|fv| box_aliases.contains(fv))
                        {
                            box_aliases.insert(r);
                        } else if fields.iter().all(|&fv| is_zst_v(fv, &zst_carriers)) {
                            zst_carriers.insert(r);
                        } else {
                            return false;
                        }
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    if let Some(r) = op.result {
                        if box_aliases.contains(base)
                            && single_non_zst_field(types, cf.values[*base].ty)
                                .is_some_and(|(sf, _)| sf == *field)
                        {
                            box_aliases.insert(r);
                        } else if is_zst_v(*base, &zst_carriers) || is_zst_v(r, &zst_carriers) {
                            zst_carriers.insert(r);
                        } else {
                            return false;
                        }
                    }
                }
                OpKind::Drop { root, path, glue } => {
                    if !is_effectively_noop_drop(cf, ci, funcs, Some(heap), *root, path, glue) {
                        return false;
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, ci) {
                        match intr {
                            HostIntrinsic::Erase | HostIntrinsic::Read if args.len() == 1 => {
                                if let Some(r) = op.result {
                                    if box_aliases.contains(&args[0]) {
                                        box_aliases.insert(r);
                                    } else {
                                        return false;
                                    }
                                }
                            }
                            HostIntrinsic::BoxVal
                                if args.len() == 1
                                    && box_aliases.contains(&args[0])
                                    && res_aliases.is_empty() =>
                            {
                                let Some(r) = op.result else { return false };
                                if cf.values[r].ty != expected_ty {
                                    return false;
                                }
                                let ok = is_pure_box_val_op(
                                    op,
                                    ci,
                                    table,
                                    funcs,
                                    items,
                                    heap,
                                    identity_clone_fns,
                                    expected_ty,
                                    depth + 1,
                                );
                                if !ok {
                                    return false;
                                }
                                res_aliases.insert(r);
                            }
                            HostIntrinsic::BoxRef
                                if args.len() == 2
                                    && box_aliases.contains(&args[0])
                                    && res_aliases.is_empty() =>
                            {
                                let Some(r) = op.result else { return false };
                                if cf.values[r].ty != expected_ty {
                                    return false;
                                }
                                let Some(clos_fn) =
                                    resolve_closure_fn_name(cf.values[args[1]].ty, ci, items)
                                else {
                                    return false;
                                };
                                if !identity_clone_fns.contains(&clos_fn) {
                                    return false;
                                }
                                res_aliases.insert(r);
                            }
                            _ => return false,
                        }
                    } else if matches!(semantic, CallSemantic::Ordinary)
                        && args.len() == 1
                        && box_aliases.contains(&args[0])
                        && res_aliases.is_empty()
                    {
                        let Some(r) = op.result else { return false };
                        let RCallee::Direct { link_name, .. } = callee else {
                            return false;
                        };
                        let Some(cs) = ci.str(*link_name) else {
                            return false;
                        };
                        let sub = JsName::new(cs.to_owned());
                        if !is_pure_get_cloned_fn(
                            &sub,
                            table,
                            funcs,
                            items,
                            heap,
                            identity_clone_fns,
                            expected_ty,
                            depth + 1,
                        ) {
                            return false;
                        }
                        res_aliases.insert(r);
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        match &blk.term {
            RTerm::Return(Some(rv)) if res_aliases.contains(rv) => {
                saw_ret = true;
            }
            RTerm::Goto(target) | RTerm::Invoke { normal: target, .. } => {
                for (pos, &arg) in target.args.iter().enumerate() {
                    if let Some(&param) = cf.blocks[target.block].params.get(pos) {
                        if box_aliases.contains(&arg) {
                            box_aliases.insert(param);
                        }
                        if zst_carriers.contains(&arg) {
                            zst_carriers.insert(param);
                        }
                        if res_aliases.contains(&arg) {
                            res_aliases.insert(param);
                        }
                    }
                }
            }
            _ => return false,
        }
    }
    saw_ret && !res_aliases.is_empty()
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks BoxVal direct-interception eligibility or delegates to host_box_val body purity audit"
)]
pub(super) fn is_pure_box_val_op(
    op: &Op,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    heap: &HeapPlan,
    identity_clone_fns: &BTreeSet<JsName>,
    expected_ty: TypeId,
    depth: u8,
) -> bool {
    let types = &interns.types;
    // If `callee` has a concrete `host_box_val` body in `funcs`, ALWAYS audit it (so an impure
    // custom `impl Clone` is rejected even if `T` is small/struct-shaped!).
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        ..
    } = &op.kind
    {
        if let Some(cs) = interns.str(*link_name) {
            let cname = JsName::new(cs.to_owned());
            if funcs.contains_key(&cname) {
                return is_pure_get_cloned_fn(
                    &cname,
                    table,
                    funcs,
                    items,
                    heap,
                    identity_clone_fns,
                    expected_ty,
                    depth,
                );
            }
        }
    }
    // No Rust body in `funcs`: allow ONLY when `lower_box_val` intercepts directly without
    // running a user `Clone::clone` impl (`!needs_clone` or `NativeString`).
    if !types.needs_clone(expected_ty) {
        return true;
    }
    heap.native_string_enabled
        && types
            .get(expected_ty)
            .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum CacheOrigin {
    MemoAlloc(JsName, ValueId),
    Detached(JsName, ValueId),
    PrivateInner {
        owner_fn: JsName,
        kc_slot: usize,
        root_fn: JsName,
        root_val: ValueId,
    },
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct HostClosureSite {
    pub(super) caller_fn: JsName,
    pub(super) bi: RBlockId,
    pub(super) oi: usize,
    pub(super) arg_idx: usize,
}

pub(super) struct ElisionProgramFacts<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) reachable_live: BTreeSet<JsName>,
    pub(super) items: &'a ItemIndex,
    pub(super) heap: &'a HeapPlan,
    pub(super) render_pure: BTreeSet<JsName>,
    pub(super) identity_clone_fns: BTreeSet<JsName>,
    pub(super) address_taken: BTreeSet<JsName>,
    pub(super) direct_callers: BTreeMap<JsName, Vec<(JsName, RBlockId, usize)>>,
    pub(super) host_closure_sites: BTreeMap<JsName, Vec<HostClosureSite>>,
    pub(super) private_caches: Vec<(JsName, PrivateCacheIndex)>,
    pub(super) du_cache: BTreeMap<JsName, DefsAndUses>,
}

impl<'a> ElisionProgramFacts<'a> {
    fn du(&mut self, fname: &JsName) -> Option<&DefsAndUses> {
        if !self.du_cache.contains_key(fname) {
            let func = self.funcs.get(fname)?.as_ref().ok()?;
            self.du_cache
                .insert(fname.clone(), build_defs_and_uses(func));
        }
        self.du_cache.get(fname)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "computes whole-program reachability, address-taken, purity, and cache-origin facts once"
    )]
    fn build(
        table: &'a BTreeMap<JsName, LinkItem>,
        funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        live: &'a BTreeSet<JsName>,
        items: &'a ItemIndex,
        heap: &'a HeapPlan,
    ) -> Self {
        let interns_map: BTreeMap<JsName, &Interns> = live
            .iter()
            .filter_map(|name| Some((name.clone(), table.get(name)?.jir.interns()?)))
            .collect();
        let graph = callgraph::build(funcs, &interns_map);
        let (render_pure, identity_clone_fns) =
            compute_purity_sets(table, funcs, live, items, heap, &graph);

        // Compute exact post-inlining reachability from roots/exports/vtables/statics/opaque items
        // so dead uncalled `Linkage::Internal` wrappers (e.g. already-inlined `FnOnce::call_once`)
        // cannot spuriously poison `direct_callers` or `find_private_cache_roots`.
        let collect_const_fn_refs =
            |root_tree: &ConstTree, interns: &Interns, out: &mut Vec<JsName>| {
                let mut stack = vec![root_tree];
                while let Some(tree) = stack.pop() {
                    match tree {
                        ConstTree::Global { target, .. } => {
                            if let Some(s) = target.link_name().and_then(|id| interns.str(id)) {
                                out.push(JsName::new(s.to_owned()));
                            }
                        }
                        ConstTree::Aggregate(fields)
                        | ConstTree::Variant { fields, .. }
                        | ConstTree::Slice(fields)
                        | ConstTree::ConstSlot {
                            elements: fields, ..
                        } => {
                            for f in fields {
                                stack.push(f);
                            }
                        }
                        ConstTree::Reference(inner) => stack.push(inner),
                        ConstTree::Dyn { data, vtable, .. } => {
                            stack.push(data);
                            if let Some(s) = interns.str(*vtable) {
                                out.push(JsName::new(s.to_owned()));
                            }
                        }
                        ConstTree::StaticField { target, .. }
                        | ConstTree::StaticSlice { target, .. } => {
                            if let Some(s) = interns.str(target.link_name) {
                                out.push(JsName::new(s.to_owned()));
                            }
                        }
                        ConstTree::Unit
                        | ConstTree::Scalar { .. }
                        | ConstTree::Str(_)
                        | ConstTree::Address(_)
                        | ConstTree::SliceAddress { .. } => {}
                    }
                }
            };

        let mut reachable_live: BTreeSet<JsName> = BTreeSet::new();
        let mut rwork: Vec<JsName> = Vec::new();
        for name in live {
            let is_seed = match table.get(name) {
                None => true,
                Some(it) => {
                    it.kind != ItemKind::Fn
                        || !matches!(it.linkage, Linkage::Internal)
                        || !matches!(funcs.get(name), Some(Ok(_)))
                        || !interns_map.contains_key(name)
                }
            };
            if is_seed && reachable_live.insert(name.clone()) {
                rwork.push(name.clone());
            }
        }
        let mut address_taken: BTreeSet<JsName> = BTreeSet::new();
        let mut direct_callers: BTreeMap<JsName, Vec<(JsName, RBlockId, usize)>> = BTreeMap::new();
        let mut host_closure_sites: BTreeMap<JsName, Vec<HostClosureSite>> = BTreeMap::new();
        while let Some(other_name) = rwork.pop() {
            let Some(other_item) = table.get(&other_name) else {
                continue;
            };
            if other_item.kind != ItemKind::Fn {
                for r in &other_item.refs {
                    address_taken.insert(r.clone());
                    if live.contains(r) && reachable_live.insert(r.clone()) {
                        rwork.push(r.clone());
                    }
                }
                continue;
            }
            let (Some(Ok(other_fn)), Some(&other_interns)) =
                (funcs.get(&other_name), interns_map.get(&other_name))
            else {
                for r in &other_item.refs {
                    address_taken.insert(r.clone());
                    if live.contains(r) && reachable_live.insert(r.clone()) {
                        rwork.push(r.clone());
                    }
                }
                continue;
            };
            let collect_ty_closures =
                |ty: TypeId,
                 addr_taken: &mut BTreeSet<JsName>,
                 rlive: &mut BTreeSet<JsName>,
                 work: &mut Vec<JsName>| {
                    let mut tstack = vec![(ty, 0u8)];
                    while let Some((cur, depth)) = tstack.pop() {
                        if depth > 4 {
                            continue;
                        }
                        if let Some(cfn) = resolve_closure_fn_name(cur, other_interns, items) {
                            addr_taken.insert(cfn.clone());
                            if live.contains(&cfn) && rlive.insert(cfn.clone()) {
                                work.push(cfn);
                            }
                            continue;
                        }
                        let Some(desc) = other_interns.types.get(cur) else {
                            continue;
                        };
                        match &desc.kind {
                            TypeKind::Reference { pointee, .. }
                            | TypeKind::RawPointer { pointee, .. } => {
                                tstack.push((*pointee, depth + 1));
                            }
                            TypeKind::Tuple(elems) => {
                                for &e in elems {
                                    tstack.push((e, depth + 1));
                                }
                            }
                            TypeKind::Adt {
                                kind: AdtKind::Struct { fields, .. },
                                ..
                            } => {
                                for f in fields {
                                    tstack.push((f.ty, depth + 1));
                                }
                            }
                            TypeKind::Adt {
                                kind: AdtKind::Enum { variants, .. },
                                ..
                            } => {
                                for v in variants {
                                    for f in &v.fields {
                                        tstack.push((f.ty, depth + 1));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                };
            let mut const_refs = Vec::new();
            for (bi, blk) in other_fn.blocks.iter_enumerated() {
                for (oi, op) in blk.all_ops().enumerate() {
                    match &op.kind {
                        OpKind::Const(tree) => {
                            const_refs.clear();
                            collect_const_fn_refs(tree, other_interns, &mut const_refs);
                            for target in const_refs.drain(..) {
                                address_taken.insert(target.clone());
                                if live.contains(&target) && reachable_live.insert(target.clone()) {
                                    rwork.push(target);
                                }
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::Direct(r),
                            ..
                        } => {
                            if let Some(s) = other_interns.str(r.link_name) {
                                let target = JsName::new(s.to_owned());
                                if live.contains(&target) && reachable_live.insert(target.clone()) {
                                    rwork.push(target);
                                }
                            }
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            let host_closure_specs = if matches!(callee, RCallee::Direct { .. }) {
                                call_host_intrinsic(op, other_interns).map_or(&[][..], |intr| {
                                    host_closure_arg_specs(intr, args.len())
                                })
                            } else {
                                &[]
                            };
                            if !host_closure_specs.is_empty() {
                                // Every intrinsic in `host_closure_arg_specs` is unconditionally
                                // intercepted by `lower::js::host::lower_call`; its Rust marker
                                // stub (`host_callback0`, `host_box_ref`, ...) is never called at
                                // runtime, so do not traverse the dead stub body into
                                // `reachable_live`/`direct_callers`. Still retain any explicit
                                // payload helpers (fail closed).
                                if let Some(payload) = semantic.host_payload() {
                                    for (_, helper) in payload.helpers() {
                                        if let Some(s) = other_interns.str(helper.link_name) {
                                            let target = JsName::new(s.to_owned());
                                            address_taken.insert(target.clone());
                                            if live.contains(&target)
                                                && reachable_live.insert(target.clone())
                                            {
                                                rwork.push(target);
                                            }
                                        }
                                    }
                                }
                                for (arg_idx, &a) in args.iter().enumerate() {
                                    let a_ty = other_fn.values[a].ty;
                                    let tracked = host_closure_specs
                                        .iter()
                                        .find(|s| s.arg_idx == arg_idx)
                                        .and_then(|spec| {
                                            if spec.needs_no_drop_glue
                                                && ty_needs_raw_layout_drop(
                                                    &other_interns.types,
                                                    a_ty,
                                                )
                                            {
                                                return None;
                                            }
                                            let clos_fn = resolve_env_closure_fn_name(
                                                a_ty,
                                                other_interns,
                                                items,
                                            )?;
                                            (live.contains(&clos_fn)
                                                && matches!(funcs.get(&clos_fn), Some(Ok(_))))
                                            .then_some(clos_fn)
                                        });
                                    if let Some(clos_fn) = tracked {
                                        host_closure_sites
                                            .entry(clos_fn.clone())
                                            .or_default()
                                            .push(HostClosureSite {
                                                caller_fn: other_name.clone(),
                                                bi,
                                                oi,
                                                arg_idx,
                                            });
                                        if reachable_live.insert(clos_fn.clone()) {
                                            rwork.push(clos_fn);
                                        }
                                    } else {
                                        collect_ty_closures(
                                            a_ty,
                                            &mut address_taken,
                                            &mut reachable_live,
                                            &mut rwork,
                                        );
                                    }
                                }
                                continue;
                            }
                            match callee {
                                RCallee::Direct { link_name, .. } => {
                                    if let Some(payload) = semantic.host_payload() {
                                        for (_, helper) in payload.helpers() {
                                            if let Some(s) = other_interns.str(helper.link_name) {
                                                let htarget = JsName::new(s.to_owned());
                                                address_taken.insert(htarget.clone());
                                                if live.contains(&htarget)
                                                    && reachable_live.insert(htarget.clone())
                                                {
                                                    rwork.push(htarget);
                                                }
                                            }
                                        }
                                    }
                                    // Match `lower::js::host::intercepts`: only `BoxVal` and
                                    // `VecArr` markers can fall back to calling their Rust stub
                                    // body; all other known host payloads lower directly at the
                                    // call site without executing the stub.
                                    let intercepted_host_stub = match semantic.host_payload() {
                                        Some(
                                            HostPayload::Extern(_)
                                            | HostPayload::Block(_)
                                            | HostPayload::Map { .. },
                                        ) => true,
                                        Some(HostPayload::Marker { .. }) => call_host_intrinsic(
                                            op,
                                            other_interns,
                                        )
                                        .is_some_and(|intr| {
                                            !matches!(
                                                intr,
                                                HostIntrinsic::BoxVal | HostIntrinsic::VecArr
                                            )
                                        }),
                                        None => false,
                                    };
                                    if let Some(s) = other_interns.str(*link_name) {
                                        let target = JsName::new(s.to_owned());
                                        if !intercepted_host_stub
                                            && live.contains(&target)
                                            && reachable_live.insert(target.clone())
                                        {
                                            rwork.push(target.clone());
                                        }
                                        if matches!(semantic, CallSemantic::Ordinary) {
                                            direct_callers
                                                .entry(target.clone())
                                                .or_default()
                                                .push((other_name.clone(), bi, oi));
                                            if !matches!(funcs.get(&target), Some(Ok(_))) {
                                                for &a in args {
                                                    collect_ty_closures(
                                                        other_fn.values[a].ty,
                                                        &mut address_taken,
                                                        &mut reachable_live,
                                                        &mut rwork,
                                                    );
                                                }
                                            }
                                        } else {
                                            if !intercepted_host_stub {
                                                address_taken.insert(target);
                                            }
                                            for &a in args {
                                                collect_ty_closures(
                                                    other_fn.values[a].ty,
                                                    &mut address_taken,
                                                    &mut reachable_live,
                                                    &mut rwork,
                                                );
                                            }
                                        }
                                    }
                                }
                                RCallee::Indirect { function, .. } => {
                                    collect_ty_closures(
                                        other_fn.values[*function].ty,
                                        &mut address_taken,
                                        &mut reachable_live,
                                        &mut rwork,
                                    );
                                    for &a in args {
                                        collect_ty_closures(
                                            other_fn.values[a].ty,
                                            &mut address_taken,
                                            &mut reachable_live,
                                            &mut rwork,
                                        );
                                    }
                                }
                                RCallee::Foreign { .. }
                                | RCallee::Runtime { .. }
                                | RCallee::Virtual { .. } => {
                                    for &a in args {
                                        collect_ty_closures(
                                            other_fn.values[a].ty,
                                            &mut address_taken,
                                            &mut reachable_live,
                                            &mut rwork,
                                        );
                                    }
                                }
                                RCallee::Nop => {}
                            }
                        }
                        OpKind::Host { args, .. } => {
                            for &a in args {
                                collect_ty_closures(
                                    other_fn.values[a].ty,
                                    &mut address_taken,
                                    &mut reachable_live,
                                    &mut rwork,
                                );
                            }
                        }
                        OpKind::Intrinsic { fallback, args, .. } => {
                            if let Some(d) = fallback {
                                if let Some(s) = other_interns.str(d.link_name) {
                                    let target = JsName::new(s.to_owned());
                                    address_taken.insert(target.clone());
                                    if live.contains(&target)
                                        && reachable_live.insert(target.clone())
                                    {
                                        rwork.push(target);
                                    }
                                }
                            }
                            for &a in args {
                                collect_ty_closures(
                                    other_fn.values[a].ty,
                                    &mut address_taken,
                                    &mut reachable_live,
                                    &mut rwork,
                                );
                            }
                        }
                        OpKind::Cast { kind, from, .. }
                            if matches!(kind, CastKind::PointerCoercion | CastKind::Transmute) =>
                        {
                            collect_ty_closures(
                                *from,
                                &mut address_taken,
                                &mut reachable_live,
                                &mut rwork,
                            );
                            if *kind == CastKind::PointerCoercion {
                                for r in &other_item.refs {
                                    if table.get(r).is_some_and(|it| it.kind == ItemKind::Vtable)
                                        && live.contains(r)
                                        && reachable_live.insert(r.clone())
                                    {
                                        rwork.push(r.clone());
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Index private `KeyedCache` containers owned by any reachable `c(N)` component.
        let mut private_caches: Vec<(JsName, PrivateCacheIndex)> = Vec::new();
        for fname in &reachable_live {
            let (Some(Ok(func)), Some(&interns)) = (funcs.get(fname), interns_map.get(fname))
            else {
                continue;
            };
            let mut cache_roots = Vec::new();
            for blk in &func.blocks {
                for op in blk.all_ops() {
                    if is_memo_cache_alloc(op, interns).is_some() {
                        if let Some(res) = op.result {
                            cache_roots.push(res);
                        }
                    }
                }
            }
            if cache_roots.is_empty() {
                continue;
            }
            let du = build_defs_and_uses(func);
            let types = &interns.types;
            for arr_root in cache_roots {
                let Some((arr_aliases, param_roots, _)) =
                    collect_local_slot_array_aliases(func, interns, &du, arr_root)
                else {
                    continue;
                };
                if !param_roots.is_empty() {
                    continue;
                }
                let mut slot_sets: BTreeMap<usize, Vec<(RBlockId, usize, ValueId)>> =
                    BTreeMap::new();
                let mut slot_gets: BTreeMap<usize, Vec<ValueId>> = BTreeMap::new();
                for &av in &arr_aliases {
                    for &(bi, oi) in &du.uses[av] {
                        let Some(op) = func.blocks[bi].op(oi) else {
                            continue;
                        };
                        let OpKind::Call { args, .. } = &op.kind else {
                            continue;
                        };
                        match call_host_intrinsic(op, interns) {
                            Some(HostIntrinsic::SlotSet) if args.len() == 3 && args[0] == av => {
                                if let Some(idx) = const_u32_val(func, types, &du.defs, args[1]) {
                                    slot_sets.entry(idx).or_default().push((bi, oi, args[2]));
                                }
                            }
                            Some(HostIntrinsic::SlotGet) if args.len() == 2 && args[0] == av => {
                                if let (Some(idx), Some(res)) =
                                    (const_u32_val(func, types, &du.defs, args[1]), op.result)
                                {
                                    slot_gets.entry(idx).or_default().push(res);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let mut pc = PrivateCacheIndex::default();
                let mut direct_kc_slots = BTreeSet::new();
                for (&kc_slot, writes) in &slot_sets {
                    let reads_slice = slot_gets.get(&kc_slot).map_or(&[][..], Vec::as_slice);
                    let prev_count = pc.array_stores.len();
                    analyze_private_cache_slot(
                        table,
                        funcs,
                        items,
                        fname,
                        &arr_aliases,
                        kc_slot,
                        writes,
                        reads_slice,
                        &mut pc,
                    );
                    if pc.array_stores.len() > prev_count {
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
                    &mut pc,
                );
                if !pc.retrieved_entries.is_empty()
                    || !pc.array_stores.is_empty()
                    || !pc.map_stores.is_empty()
                {
                    private_caches.push((fname.clone(), pc));
                }
            }
        }

        Self {
            table,
            funcs,
            live,
            reachable_live,
            items,
            heap,
            render_pure,
            identity_clone_fns,
            address_taken,
            direct_callers,
            host_closure_sites,
            private_caches,
            du_cache: BTreeMap::new(),
        }
    }

    fn is_internal_closed_callers(&self, fname: &JsName) -> bool {
        self.table
            .get(fname)
            .is_some_and(|it| it.kind == ItemKind::Fn && matches!(it.linkage, Linkage::Internal))
            && !self.address_taken.contains(fname)
    }

    fn is_internal_unaddressed(&self, fname: &JsName) -> bool {
        self.is_internal_closed_callers(fname) && !self.host_closure_sites.contains_key(fname)
    }

    /// Walks backwards from `(start_fn, start_val)` through trivial aliases, closure envs
    /// (`SmallFieldPath`), and internal non-address-taken callers to discover every private
    /// memo-cache allocation root (`c(N)`, `MemoCache::new_detached`, or verified `KeyedCache`
    /// inner slot array). Returns `None` (fail closed) if ANY path originates outside a private
    /// cache root.
    fn find_private_cache_roots(
        &mut self,
        start_fn: &JsName,
        start_val: ValueId,
    ) -> Option<BTreeSet<CacheOrigin>> {
        let mut roots: BTreeSet<CacheOrigin> = BTreeSet::new();
        let mut visited: BTreeSet<(JsName, ValueId, SmallFieldPath)> = BTreeSet::new();
        let mut work: Vec<(JsName, ValueId, SmallFieldPath)> = Vec::new();
        let seed = (start_fn.clone(), start_val, SmallFieldPath::empty());
        visited.insert(seed.clone());
        work.push(seed);

        while let Some((fname, v, path)) = work.pop() {
            if visited.len() > MAX_CACHE_ROOT_STATES {
                return None;
            }
            let (Some(Ok(func)), Some(interns)) = (
                self.funcs.get(&fname),
                self.table.get(&fname).and_then(|it| it.jir.interns()),
            ) else {
                return None;
            };
            let types = &interns.types;
            let def_site = self.du(&fname)?.defs[v];

            if let Some((bi, oi)) = def_site {
                let op = func.blocks[bi].op(oi)?;
                // Check for private cache roots when `path.is_empty()`.
                if path.is_empty() {
                    if is_memo_cache_alloc(op, interns).is_some() {
                        roots.insert(CacheOrigin::MemoAlloc(fname.clone(), v));
                        continue;
                    }
                    let _ = self.du(&fname)?;
                    let defs = &self.du_cache[&fname].defs;
                    if is_fresh_detached_array_val(func, interns, defs, v) {
                        roots.insert(CacheOrigin::Detached(fname.clone(), v));
                        continue;
                    }
                    let mut matched_inner = None;
                    for (owner_fn, pc) in &self.private_caches {
                        if is_retrieved_sub_cache_slot(func, interns, defs, pc, &fname, v)
                            || is_entry_inner_cache_helper_call(
                                self.table, self.funcs, func, interns, defs, pc, &fname, v,
                            )
                        {
                            let kc_slot = pc
                                .retrieved_entries
                                .keys()
                                .next()
                                .map_or(0, |&(slot, _)| slot);
                            matched_inner = Some(CacheOrigin::PrivateInner {
                                owner_fn: owner_fn.clone(),
                                kc_slot,
                                root_fn: fname.clone(),
                                root_val: v,
                            });
                            break;
                        }
                    }
                    if let Some(orig) = matched_inner {
                        roots.insert(orig);
                        continue;
                    }
                }

                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => {
                        let st = (fname.clone(), *s, path);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                        v: s,
                        ..
                    } => {
                        let st = (fname.clone(), *s, path);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                    OpKind::CellLoad(c) => {
                        let sv = unique_cell_store_val(func, *c)?;
                        let st = (fname.clone(), sv, path);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: proj,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path: proj,
                        ..
                    } => {
                        let next_path =
                            push_proj_fields_backward(types, func.cells[*c].ty, proj, path)?;
                        let sv = unique_cell_store_val(func, *c)?;
                        let st = (fname.clone(), sv, next_path);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path: proj,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        path: proj,
                        ..
                    } => {
                        let next_path =
                            push_proj_fields_backward(types, func.values[*s].ty, proj, path)?;
                        let st = (fname.clone(), *s, next_path);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        if let Some((sf, _)) = single_non_zst_field(types, func.values[v].ty) {
                            let &inner = fields.get(sf as usize)?;
                            let st = (fname.clone(), inner, path);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        } else if let Some((popped, expected)) = path.pop() {
                            let &inner = fields.get(expected as usize)?;
                            let st = (fname.clone(), inner, popped);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        } else {
                            return None;
                        }
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } => {
                        if variant.is_none()
                            && single_non_zst_field(types, func.values[*base].ty)
                                .is_some_and(|(sf, _)| sf == *field)
                        {
                            let st = (fname.clone(), *base, path);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        } else {
                            let next_path = path.push(*field)?;
                            let st = (fname.clone(), *base, next_path);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if interns.str(*name) == Some("read_via_copy") && args.len() == 1 =>
                    {
                        let st = (fname.clone(), args[0], path);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                    OpKind::Call { args, .. }
                        if matches!(
                            call_host_intrinsic(op, interns),
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        ) && args.len() == 1 =>
                    {
                        let st = (fname.clone(), args[0], path);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                    _ => return None,
                }
                continue;
            }

            // `v` is a block parameter or function parameter.
            if let Some(p_idx) = func.params().iter().position(|&p| p == v) {
                if !self.is_internal_closed_callers(&fname) {
                    return None;
                }
                let callers = self.direct_callers.get(&fname).cloned().unwrap_or_default();
                let closure_sites = self
                    .host_closure_sites
                    .get(&fname)
                    .cloned()
                    .unwrap_or_default();
                if callers.is_empty() && closure_sites.is_empty() {
                    return None;
                }
                if !closure_sites.is_empty() && p_idx != 0 {
                    return None;
                }
                for (caller_fn, cbi, coi) in callers {
                    let cf = self.funcs.get(&caller_fn)?.as_ref().ok()?;
                    let OpKind::Call { args, .. } = &cf.blocks[cbi].op(coi)?.kind else {
                        return None;
                    };
                    let &arg = args.get(p_idx)?;
                    let st = (caller_fn, arg, path);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
                for site in closure_sites {
                    let cf = self.funcs.get(&site.caller_fn)?.as_ref().ok()?;
                    let OpKind::Call { args, .. } = &cf.blocks[site.bi].op(site.oi)?.kind else {
                        return None;
                    };
                    let &arg = args.get(site.arg_idx)?;
                    let st = (site.caller_fn, arg, path);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
            } else {
                let mut found = false;
                for (bbi, bblk) in func.blocks.iter_enumerated() {
                    if let Some(pos) = bblk.params.iter().position(|&p| p == v) {
                        if bbi == RBlockId(0) {
                            return None;
                        }
                        found = true;
                        let mut any_edge = false;
                        for pblk in &func.blocks {
                            pblk.term.for_each_target(|t| {
                                if t.block == bbi {
                                    if let Some(&arg) = t.args.get(pos) {
                                        any_edge = true;
                                        let st = (fname.clone(), arg, path);
                                        if visited.insert(st.clone()) {
                                            work.push(st);
                                        }
                                    }
                                }
                            });
                        }
                        if !any_edge {
                            return None;
                        }
                        break;
                    }
                }
                if !found {
                    return None;
                }
            }
        }

        (!roots.is_empty()).then_some(roots)
    }

    /// Forward interprocedural exclusivity audit proving that for `origin` at `slot_idx`:
    /// - Every `SlotSet(_, slot_idx, _)` is in `allowed_writes`.
    /// - Every `SlotGet(_, slot_idx)` is either in `allowed_reads` OR flows strictly into
    ///   `StrictEq` dep checks (including copying into a constant `dep_slot != slot_idx` whose own
    ///   `SlotGet`s flow strictly into `StrictEq`).
    /// - No dynamic slot index, unknown call, or escape of the cache array exists.
    ///
    /// Sets `*saw_sentinel_or_dep_eq = true` if any `StrictEq` observes `slot_idx`.
    #[expect(
        clippy::too_many_lines,
        reason = "context-sensitive interprocedural slot exclusivity and dep-slot audit over private cache arrays"
    )]
    fn audit_cache_origin_slot_exclusivity(
        &mut self,
        origin: &CacheOrigin,
        slot_idx: usize,
        allowed_writes: &BTreeSet<(JsName, RBlockId, usize)>,
        allowed_reads: &BTreeSet<(JsName, RBlockId, usize)>,
        saw_sentinel_or_dep_eq: &mut bool,
    ) -> bool {
        let (root_fn, root_val, private_owner) = match origin {
            CacheOrigin::MemoAlloc(f, v) | CacheOrigin::Detached(f, v) => (f.clone(), *v, None),
            CacheOrigin::PrivateInner {
                owner_fn,
                root_fn,
                root_val,
                ..
            } => (root_fn.clone(), *root_val, Some(owner_fn.clone())),
        };

        // Context-sensitive call frames carrying constant u32 args per call site.
        #[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
        struct SlotFrame {
            caller_fn: JsName,
            call_res: Option<ValueId>,
            const_args: Vec<Option<usize>>,
        }
        let mut frame_nodes: Vec<Option<(SlotFrame, u32, u8)>> = vec![None];
        let mut frame_intern: BTreeMap<(SlotFrame, u32), u32> = BTreeMap::new();
        let push_frame = |nodes: &mut Vec<Option<(SlotFrame, u32, u8)>>,
                          intern: &mut BTreeMap<(SlotFrame, u32), u32>,
                          parent: u32,
                          frame: SlotFrame|
         -> Option<u32> {
            let depth = nodes
                .get(parent as usize)
                .and_then(|n| n.as_ref().map(|(_, _, d)| *d))
                .unwrap_or(0)
                + 1;
            if depth > 10 {
                return None;
            }
            let key = (frame.clone(), parent);
            if let Some(&id) = intern.get(&key) {
                return Some(id);
            }
            let id = u32::try_from(nodes.len()).ok()?;
            nodes.push(Some((frame, parent, depth)));
            intern.insert(key, id);
            Some(id)
        };

        let mut visited: BTreeSet<(JsName, ValueId, SmallFieldPath, u32)> = BTreeSet::new();
        let mut visited_cells: BTreeSet<(JsName, CellId, SmallFieldPath, u32)> = BTreeSet::new();
        let mut work: Vec<(JsName, ValueId, SmallFieldPath, u32)> = Vec::new();
        let mut slot_gets_by_idx: BTreeMap<usize, Vec<(JsName, ValueId)>> = BTreeMap::new();
        let mut dep_slots_to_check: BTreeSet<usize> = BTreeSet::new();
        let mut inner_arr_aliases: BTreeMap<JsName, BTreeSet<ValueId>> = BTreeMap::new();

        let seed = (root_fn, root_val, SmallFieldPath::empty(), 0u32);
        visited.insert(seed.clone());
        work.push(seed);

        // Helper: resolve a slot index value in `fname` under `frame_id` to a constant `usize`.
        let resolve_slot_idx = |func: &Func,
                                types: &TypeTable,
                                du: &DefsAndUses,
                                nodes: &[Option<(SlotFrame, u32, u8)>],
                                frame_id: u32,
                                mut idx_v: ValueId|
         -> Option<usize> {
            if let Some(c) = const_u32_val(func, types, &du.defs, idx_v) {
                return Some(c);
            }
            for _ in 0..8 {
                if let Some(p_pos) = func.params().iter().position(|&p| p == idx_v) {
                    let (frame, _, _) = nodes.get(frame_id as usize)?.as_ref()?;
                    return frame.const_args.get(p_pos).copied().flatten();
                }
                let (bi, oi) = du.defs[idx_v]?;
                let op = func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => idx_v = *s,
                    OpKind::Aggregate { fields, .. } => {
                        let (sf, _) = single_non_zst_field(types, func.values[idx_v].ty)?;
                        idx_v = *fields.get(sf as usize)?;
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } if single_non_zst_field(types, func.values[*base].ty)
                        .is_some_and(|(sf, _)| sf == *field) =>
                    {
                        idx_v = *base;
                    }
                    _ => return None,
                }
            }
            None
        };

        while let Some((fname, val, path, fid)) = work.pop() {
            if visited.len() > MAX_SLOT_EXCLUSIVITY_STATES {
                return false;
            }
            if path.is_empty() {
                inner_arr_aliases
                    .entry(fname.clone())
                    .or_default()
                    .insert(val);
            }
            let (Some(Ok(func)), Some(interns)) = (
                self.funcs.get(&fname),
                self.table.get(&fname).and_then(|it| it.jir.interns()),
            ) else {
                return false;
            };
            let types = &interns.types;
            let Some(du) = self.du(&fname) else {
                return false;
            };
            let term_used = du.term_uses[val];
            let uses_copy = du.uses[val].clone();

            if term_used {
                for blk in &func.blocks {
                    match &blk.term {
                        RTerm::Return(Some(rv)) if *rv == val => {
                            if let Some((frame, parent_fid, _)) =
                                frame_nodes.get(fid as usize).and_then(|n| n.as_ref())
                            {
                                if let Some(call_res) = frame.call_res {
                                    let st = (frame.caller_fn.clone(), call_res, path, *parent_fid);
                                    if visited.insert(st.clone()) {
                                        work.push(st);
                                    }
                                }
                            } else {
                                return false;
                            }
                        }
                        RTerm::Throw(Some(rv)) if *rv == val => return false,
                        RTerm::Switch { scrut, .. } if *scrut == val => return false,
                        _ => {}
                    }
                    let mut edge_ok = true;
                    blk.term.for_each_target(|t| {
                        for (pos, &arg) in t.args.iter().enumerate() {
                            if arg == val {
                                if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                    let st = (fname.clone(), param, path, fid);
                                    if visited.insert(st.clone()) {
                                        work.push(st);
                                    }
                                } else {
                                    edge_ok = false;
                                }
                            }
                        }
                    });
                    if !edge_ok {
                        return false;
                    }
                }
            }

            for (bi, oi) in uses_copy {
                let Some(op) = func.blocks[bi].op(oi) else {
                    return false;
                };
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == val => {
                        let Some(res) = op.result else { return false };
                        let st = (fname.clone(), res, path, fid);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                    OpKind::CellStore { cell, v } if *v == val => {
                        if !visited_cells.insert((fname.clone(), *cell, path, fid)) {
                            continue;
                        }
                        for cblk in &func.blocks {
                            for cop in cblk.all_ops() {
                                match &cop.kind {
                                    OpKind::CellAlloc(c) if *c == *cell => {}
                                    OpKind::CellStore { cell: c, v: cv } if *c == *cell => {
                                        if *cv != val
                                            && !(!path.is_empty()
                                                && is_empty_enum_variant_val(
                                                    func,
                                                    &self.du_cache[&fname].defs,
                                                    *cv,
                                                ))
                                        {
                                            return false;
                                        }
                                    }
                                    OpKind::CellLoad(c) if *c == *cell => {
                                        let Some(res) = cop.result else { return false };
                                        let st = (fname.clone(), res, path, fid);
                                        if visited.insert(st.clone()) {
                                            work.push(st);
                                        }
                                    }
                                    OpKind::BorrowView {
                                        root: Root::Cell(c),
                                        path: proj,
                                        ..
                                    }
                                    | OpKind::RawView {
                                        root: Root::Cell(c),
                                        path: proj,
                                        ..
                                    } if *c == *cell => {
                                        let Some(res) = cop.result else { return false };
                                        match step_field_path_proj(
                                            types,
                                            func.cells[*c].ty,
                                            proj,
                                            path,
                                        ) {
                                            ProjStepResult::Matched(next_path) => {
                                                let st = (fname.clone(), res, next_path, fid);
                                                if visited.insert(st.clone()) {
                                                    work.push(st);
                                                }
                                            }
                                            ProjStepResult::SiblingField => {}
                                            ProjStepResult::SubFieldOfTarget
                                            | ProjStepResult::Unsupported => return false,
                                        }
                                    }
                                    OpKind::Drop {
                                        root: Root::Cell(c),
                                        path: dp,
                                        glue,
                                    } if *c == *cell
                                        && !is_effectively_noop_drop(
                                            func,
                                            interns,
                                            self.funcs,
                                            Some(self.heap),
                                            Root::Cell(*c),
                                            dp,
                                            glue,
                                        ) =>
                                    {
                                        return false;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        let Some(res) = op.result else { return false };
                        if let Some((sf, _)) = single_non_zst_field(types, func.values[res].ty) {
                            if fields.get(sf as usize) == Some(&val) {
                                let st = (fname.clone(), res, path, fid);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                        } else {
                            for (fi, &fv) in fields.iter().enumerate() {
                                if fv == val {
                                    let Some(next_path) = path.push(fi as u32) else {
                                        return false;
                                    };
                                    let st = (fname.clone(), res, next_path, fid);
                                    if visited.insert(st.clone()) {
                                        work.push(st);
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Field { base, field, .. } if *base == val => {
                        let Some(res) = op.result else { return false };
                        if let Some((sf, _)) = single_non_zst_field(types, func.values[*base].ty) {
                            if sf == *field {
                                let st = (fname.clone(), res, path, fid);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                        } else if let Some((popped, expected)) = path.pop() {
                            if expected == *field {
                                let st = (fname.clone(), res, popped, fid);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                        } else {
                            return false;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path: proj,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        path: proj,
                        ..
                    } if *v == val => {
                        let Some(res) = op.result else { return false };
                        match step_field_path_proj(types, func.values[*v].ty, proj, path) {
                            ProjStepResult::Matched(next_path) => {
                                let st = (fname.clone(), res, next_path, fid);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            ProjStepResult::SiblingField => {}
                            ProjStepResult::SubFieldOfTarget | ProjStepResult::Unsupported => {
                                return false
                            }
                        }
                    }
                    OpKind::Deref(p) if *p == val => {
                        let Some(res) = op.result else { return false };
                        let st = (fname.clone(), res, path, fid);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                    OpKind::Discriminant(_) => {}
                    OpKind::SetField {
                        base,
                        variant: None,
                        field,
                        v,
                    } if *base == val
                        && *v != val
                        && path.pop().is_some_and(|(_, expected)| expected != *field) => {}
                    OpKind::StoreThrough { ptr, v }
                        if !path.is_empty()
                            && *ptr == val
                            && *v != val
                            && is_empty_enum_variant_val(func, &self.du_cache[&fname].defs, *v) => {
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if interns.str(*name) == Some("read_via_copy")
                            && args.as_slice() == [val] =>
                    {
                        let Some(res) = op.result else { return false };
                        let st = (fname.clone(), res, path, fid);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                        v: s,
                        ..
                    } if *s == val => {
                        let Some(res) = op.result else { return false };
                        let st = (fname.clone(), res, path, fid);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                    OpKind::Drop {
                        root,
                        path: dp,
                        glue,
                    } => {
                        if !is_effectively_noop_drop(
                            func,
                            interns,
                            self.funcs,
                            Some(self.heap),
                            *root,
                            dp,
                            glue,
                        ) {
                            return false;
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            match intr {
                                HostIntrinsic::Erase | HostIntrinsic::Read
                                    if path.is_empty() && args.as_slice() == [val] =>
                                {
                                    let Some(res) = op.result else { return false };
                                    let st = (fname.clone(), res, path, fid);
                                    if visited.insert(st.clone()) {
                                        work.push(st);
                                    }
                                }
                                HostIntrinsic::StrictEq
                                | HostIntrinsic::IsUndefined
                                | HostIntrinsic::IsNull
                                    if path.is_empty() => {}
                                HostIntrinsic::ArrLit if path.is_empty() => {
                                    // Private `KeyedCache` inner slot array (either retrieved from
                                    // `private_owner` OR freshly allocated via `Detached`
                                    // `new Array(N).fill(sentinel)` on a miss branch!) being stored
                                    // back into a verified private `KeyedCache` entry.
                                    let Some(res) = op.result else { return false };
                                    let verified = self.private_caches.iter().any(|(ofn, pc)| {
                                        private_owner.as_ref().is_none_or(|owner| ofn == owner)
                                            && verify_entry_stored_only_in_private_cache(
                                                self.table,
                                                self.funcs,
                                                &mut self.du_cache,
                                                pc,
                                                &fname,
                                                res,
                                            )
                                    });
                                    if !verified {
                                        return false;
                                    }
                                }
                                HostIntrinsic::SlotSet
                                    if path.is_empty() && args.len() == 3 && args[0] == val =>
                                {
                                    if args[2] == val {
                                        return false;
                                    }
                                    let du = &self.du_cache[&fname];
                                    let Some(resolved) = resolve_slot_idx(
                                        func,
                                        types,
                                        du,
                                        &frame_nodes,
                                        fid,
                                        args[1],
                                    ) else {
                                        return false;
                                    };
                                    if resolved == slot_idx
                                        && !allowed_writes.contains(&(fname.clone(), bi, oi))
                                    {
                                        return false;
                                    }
                                }
                                HostIntrinsic::SlotGet
                                    if path.is_empty() && args.len() == 2 && args[0] == val =>
                                {
                                    let du = &self.du_cache[&fname];
                                    let Some(resolved) = resolve_slot_idx(
                                        func,
                                        types,
                                        du,
                                        &frame_nodes,
                                        fid,
                                        args[1],
                                    ) else {
                                        return false;
                                    };
                                    if let Some(res) = op.result {
                                        slot_gets_by_idx
                                            .entry(resolved)
                                            .or_default()
                                            .push((fname.clone(), res));
                                        if resolved == slot_idx
                                            && !allowed_reads.contains(&(fname.clone(), bi, oi))
                                        {
                                            // Must be a strictly read-only dep check (`StrictEq`
                                            // and/or copying into a constant dep slot != slot_idx).
                                            if !check_only_strict_eq_or_dep_copy(
                                                func,
                                                interns,
                                                du,
                                                res,
                                                slot_idx,
                                                &mut dep_slots_to_check,
                                                saw_sentinel_or_dep_eq,
                                            ) {
                                                return false;
                                            }
                                        }
                                    }
                                }
                                _ => {
                                    let specs = host_closure_arg_specs(intr, args.len());
                                    if specs.is_empty() {
                                        return false;
                                    }
                                    for (pos, &a) in args.iter().enumerate() {
                                        if a == val && !specs.iter().any(|s| s.arg_idx == pos) {
                                            return false;
                                        }
                                    }
                                    for spec in specs {
                                        if args[spec.arg_idx] != val {
                                            continue;
                                        }
                                        if spec.needs_no_drop_glue
                                            && ty_needs_raw_layout_drop(types, func.values[val].ty)
                                        {
                                            return false;
                                        }
                                        let Some(clos_fn) = resolve_env_closure_fn_name(
                                            func.values[val].ty,
                                            interns,
                                            self.items,
                                        ) else {
                                            return false;
                                        };
                                        let Some(Ok(cf)) = self.funcs.get(&clos_fn) else {
                                            return false;
                                        };
                                        let Some(&p0) = cf.params().first() else {
                                            return false;
                                        };
                                        let next_fid = match spec.ret_mode {
                                            HostClosureReturn::ToCallResult => {
                                                let Some(nfid) = push_frame(
                                                    &mut frame_nodes,
                                                    &mut frame_intern,
                                                    fid,
                                                    SlotFrame {
                                                        caller_fn: fname.clone(),
                                                        call_res: op.result,
                                                        const_args: Vec::new(),
                                                    },
                                                ) else {
                                                    return false;
                                                };
                                                nfid
                                            }
                                            HostClosureReturn::EscapesToJs => 0u32,
                                        };
                                        let st = (clos_fn, p0, path, next_fid);
                                        if visited.insert(st.clone()) {
                                            work.push(st);
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                        if path.is_empty()
                            && args.first() == Some(&val)
                            && js_arg_method_name(op, interns).as_deref() == Some("fill")
                        {
                            // Fresh detached `new Array(N).fill(sentinel)` initialization.
                            if let Some(res) = op.result {
                                let st = (fname.clone(), res, path, fid);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            continue;
                        }
                        if !matches!(semantic, CallSemantic::Ordinary) {
                            return false;
                        }
                        let RCallee::Direct { link_name, .. } = callee else {
                            return false;
                        };
                        let Some(cs) = interns.str(*link_name) else {
                            return false;
                        };
                        let cname = JsName::new(cs.to_owned());
                        let Some(Ok(cf)) = self.funcs.get(&cname) else {
                            return false;
                        };
                        if is_empty_noop_fn(cf) {
                            continue;
                        }
                        let du = &self.du_cache[&fname];
                        let const_args: Vec<Option<usize>> = args
                            .iter()
                            .map(|&a| resolve_slot_idx(func, types, du, &frame_nodes, fid, a))
                            .collect();
                        let Some(next_fid) = push_frame(
                            &mut frame_nodes,
                            &mut frame_intern,
                            fid,
                            SlotFrame {
                                caller_fn: fname.clone(),
                                call_res: op.result,
                                const_args,
                            },
                        ) else {
                            return false;
                        };
                        for (pos, &arg) in args.iter().enumerate() {
                            if arg == val {
                                let Some(&param) = cf.params().get(pos) else {
                                    return false;
                                };
                                let st = (cname.clone(), param, path, next_fid);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                        }
                    }
                    _ => return false,
                }
            }
        }

        // Verify every dep slot copied from `slot_idx` (e.g. `e[3] = e[2]`) is ONLY ever read into
        // `StrictEq` (never `BoxVal`/`BoxRef`/`BoxMut`/escaping).
        for dep_slot in dep_slots_to_check {
            if let Some(reads) = slot_gets_by_idx.get(&dep_slot) {
                for (rf, rv) in reads {
                    let (Some(Ok(rfunc)), Some(rinterns)) = (
                        self.funcs.get(rf),
                        self.table.get(rf).and_then(|it| it.jir.interns()),
                    ) else {
                        return false;
                    };
                    let Some(rdu) = self.du(rf) else {
                        return false;
                    };
                    let mut dummy_deps = BTreeSet::new();
                    if !check_only_strict_eq_or_dep_copy(
                        rfunc,
                        rinterns,
                        rdu,
                        *rv,
                        dep_slot,
                        &mut dummy_deps,
                        saw_sentinel_or_dep_eq,
                    ) || !dummy_deps.is_empty()
                    {
                        return false;
                    }
                }
            }
        }
        let _ = inner_arr_aliases;
        true
    }
}

/// Verifies that `seed_val` (a `SlotGet` result) flows ONLY into `StrictEq` comparisons (plus
/// optional `SlotSet(_, dep_slot, seed_val)` copies into distinct constant dep slots, recorded in
/// `dep_slots_out`), never into `HostBox` operations or unknown escapes.
pub(super) fn check_only_strict_eq_or_dep_copy(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    seed_val: ValueId,
    self_slot: usize,
    dep_slots_out: &mut BTreeSet<usize>,
    saw_eq: &mut bool,
) -> bool {
    let types = &interns.types;
    let mut visited = BTreeSet::from([seed_val]);
    let mut work = vec![seed_val];
    while let Some(v) = work.pop() {
        if visited.len() > 64 {
            return false;
        }
        if du.term_uses[v] {
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == v => return false,
                    RTerm::Switch { scrut, .. } if *scrut == v => return false,
                    _ => {}
                }
                let mut edge_ok = true;
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                if visited.insert(param) {
                                    work.push(param);
                                }
                            } else {
                                edge_ok = false;
                            }
                        }
                    }
                });
                if !edge_ok {
                    return false;
                }
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == v => {
                    let Some(res) = op.result else { return false };
                    if visited.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[res].ty)
                        .and_then(|(sf, _)| fields.get(sf as usize))
                        .is_some_and(|&fv| fv == v)
                    {
                        if visited.insert(res) {
                            work.push(res);
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v
                    && single_non_zst_field(types, func.values[*base].ty)
                        .is_some_and(|(sf, _)| sf == *field) =>
                {
                    let Some(res) = op.result else { return false };
                    if visited.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.as_slice() == [v] => {
                        let Some(res) = op.result else { return false };
                        if visited.insert(res) {
                            work.push(res);
                        }
                    }
                    Some(
                        HostIntrinsic::StrictEq
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull,
                    ) => {
                        *saw_eq = true;
                    }
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3 && args[2] == v && args[0] != v =>
                    {
                        let Some(dep_idx) = const_u32_val(func, types, &du.defs, args[1]) else {
                            return false;
                        };
                        if dep_idx == self_slot {
                            return false;
                        }
                        dep_slots_out.insert(dep_idx);
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
    }
    true
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum EqEnvArgKind {
    NoneFnDef,
    ByValue,
    ByRef { mutable: bool },
}

pub(super) struct BoxNewRewrite {
    pub(super) block: RBlockId,
    pub(super) oi: usize,
    pub(super) source_val: ValueId,
}

pub(super) struct HitReadRewrite {
    pub(super) block: RBlockId,
    pub(super) oi: usize,
    pub(super) raw_slot_val: ValueId,
    pub(super) loaded_val: ValueId,
}

pub(super) struct EqBoxRefRewrite {
    pub(super) block: RBlockId,
    pub(super) oi: usize,
    pub(super) prev_slot_val: ValueId,
    pub(super) eq_clos_val: ValueId,
    pub(super) eq_clos_fn: JsName,
    pub(super) eq_item: ItemId,
    pub(super) env_kind: EqEnvArgKind,
    pub(super) env_param_ty: Option<TypeId>,
    pub(super) ref_param_ty: TypeId,
    pub(super) payload_ty: TypeId,
    pub(super) eq_ref_param_val: ValueId,
}

#[derive(Default)]
pub(super) struct ZeroCopyFnEdits {
    pub(super) box_news: Vec<BoxNewRewrite>,
    pub(super) hit_reads: Vec<HitReadRewrite>,
    pub(super) eq_boxrefs: Vec<EqBoxRefRewrite>,
    pub(super) dead: DeadClonePlan,
}

impl ZeroCopyFnEdits {
    fn is_empty(&self) -> bool {
        self.box_news.is_empty() && self.hit_reads.is_empty() && self.eq_boxrefs.is_empty()
    }

    fn all_sites(&self) -> BTreeSet<(RBlockId, usize)> {
        let mut s = BTreeSet::new();
        for b in &self.box_news {
            s.insert((b.block, b.oi));
        }
        for h in &self.hit_reads {
            s.insert((h.block, h.oi));
        }
        for e in &self.eq_boxrefs {
            s.insert((e.block, e.oi));
        }
        s.extend(&self.dead.effect_ops);
        s
    }

    fn merge_disjoint(&mut self, other: Self) -> bool {
        let cur = self.all_sites();
        let next = other.all_sites();
        if !cur.is_disjoint(&next) || !self.dead.dead_invokes.is_disjoint(&other.dead.dead_invokes)
        {
            return false;
        }
        self.box_news.extend(other.box_news);
        self.hit_reads.extend(other.hit_reads);
        self.eq_boxrefs.extend(other.eq_boxrefs);
        self.dead.extend(other.dead);
        true
    }
}

/// Traces `written_val` of `SlotSet(_, _, written_val)` back to a single 1-arg `BoxNew([arg])`
/// (or pure 1-op `BoxNew` wrapper), returning `(box_bi, box_oi, box_res, box_arg)` and verifying
/// `box_res` has no uses outside flowing into this `SlotSet`.
pub(super) fn trace_slot_set_box_new(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    slot_set_site: (RBlockId, usize),
    written_val: ValueId,
) -> Option<(RBlockId, usize, ValueId, ValueId)> {
    let types = &interns.types;
    let mut cur = written_val;
    let mut allowed_chain = BTreeSet::from([slot_set_site]);
    for _ in 0..16 {
        let (bi, oi) = du.defs[cur]?;
        let op = func.blocks[bi].op(oi)?;
        // Verify `cur` does not escape outside `allowed_chain` (+ noop drops).
        if du.term_uses[cur] {
            return None;
        }
        let all_ok = du.uses[cur].iter().all(|site| {
            allowed_chain.contains(site)
                || func.blocks[site.0].op(site.1).is_some_and(|uop| {
                    matches!(
                        uop.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    )
                })
        });
        if !all_ok {
            return None;
        }
        allowed_chain.insert((bi, oi));
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => cur = *s,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } => cur = *s,
            OpKind::CellLoad(c) => cur = unique_cell_store_val(func, *c)?,
            OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                path,
                ..
            } if is_single_field_proj_path(types, func.cells[*c].ty, path) => {
                cur = unique_cell_store_val(func, *c)?;
            }
            OpKind::BorrowView {
                root: Root::Value(s),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(s),
                path,
                ..
            } if is_single_field_proj_path(types, func.values[*s].ty, path) => {
                cur = *s;
            }
            OpKind::Aggregate { fields, .. } => {
                let (sf, _) = single_non_zst_field(types, func.values[cur].ty)?;
                cur = *fields.get(sf as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(types, func.values[*base].ty)
                .is_some_and(|(sf, _)| sf == *field) =>
            {
                cur = *base;
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                    cur = args[0];
                }
                Some(HostIntrinsic::BoxNew) if args.len() == 1 => {
                    return Some((bi, oi, cur, args[0]));
                }
                None if matches!(semantic, CallSemantic::Ordinary) && args.len() == 1 => {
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
                    if is_pure_box_new_wrapper(cf, ci) {
                        return Some((bi, oi, cur, args[0]));
                    }
                    return None;
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

/// Audits all uses of a `raw_slot_val = SlotGet(cache, slot)` inside `func`, classifying every
/// terminal consumer as a hit-branch recovery (`BoxVal`/`BoxRef(clone)`/`get_cloned`), a
/// `PartialEq` `BoxRef(prev, eq_clos)`, or a `StrictEq` sentinel/dep check. Returns `false` (fail
/// closed) on any `BoxMut`/`BoxTake`/`BoxDrop`/`BoxAlive` or escaping use.
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed forward classifier for SlotGet consumers covering BoxVal, BoxRef clone, PartialEq BoxRef, get_cloned, and StrictEq"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "classifies SlotGet consumers against program purity sets and appends planned rewrites"
)]
pub(super) fn classify_slot_get_consumers(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    doms: &Dominators,
    facts: &ElisionProgramFacts<'_>,
    slot_get_block: RBlockId,
    raw_slot_val: ValueId,
    payload_ty: TypeId,
    allow_dep_copy_for_slot: Option<usize>,
    hit_reads_out: &mut Vec<HitReadRewrite>,
    eq_boxrefs_out: &mut Vec<EqBoxRefRewrite>,
    dead_out: &mut DeadClonePlan,
    saw_sentinel_eq: &mut bool,
) -> bool {
    let types = &interns.types;
    if is_any_ref_or_ptr(types, func.values[raw_slot_val].ty) {
        return false;
    }

    let mut visited = BTreeSet::from([raw_slot_val]);
    let mut visited_cells = BTreeSet::new();
    let mut work = vec![raw_slot_val];

    while let Some(v) = work.pop() {
        if visited.len() > 64 {
            return false;
        }
        if du.term_uses[v] {
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == v => return false,
                    RTerm::Switch { scrut, .. } if *scrut == v => return false,
                    _ => {}
                }
                let mut ok = true;
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                if visited.insert(param) {
                                    work.push(param);
                                }
                            } else {
                                ok = false;
                            }
                        }
                    }
                });
                if !ok {
                    return false;
                }
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == v => {
                    let Some(res) = op.result else { return false };
                    if visited.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    to,
                    ..
                } if *s == v && !is_mut_ref_or_mut_ptr(types, *to) => {
                    let Some(res) = op.result else { return false };
                    if visited.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[res].ty)
                        .and_then(|(sf, _)| fields.get(sf as usize))
                        .is_some_and(|&fv| fv == v)
                    {
                        if visited.insert(res) {
                            work.push(res);
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v
                    && single_non_zst_field(types, func.values[*base].ty)
                        .is_some_and(|(sf, _)| sf == *field) =>
                {
                    let Some(res) = op.result else { return false };
                    if visited.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    mutable: false,
                }
                | OpKind::RawView {
                    root: Root::Value(s),
                    path,
                    mutable: false,
                } if *s == v && is_single_field_proj_path(types, func.values[*s].ty, path) => {
                    let Some(res) = op.result else { return false };
                    if visited.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::CellStore { cell, v: cv } if *cv == v => {
                    if !visited_cells.insert(*cell) {
                        continue;
                    }
                    let mut cell_sites = Vec::new();
                    for (cbi, cblk) in func.blocks.iter_enumerated() {
                        for (coi, cop) in cblk.all_ops().enumerate() {
                            match &cop.kind {
                                OpKind::CellAlloc(c) if *c == *cell => {
                                    cell_sites.push((cbi, coi));
                                }
                                OpKind::CellStore { cell: c, v: sv } if *c == *cell => {
                                    if *sv != v {
                                        return false;
                                    }
                                    cell_sites.push((cbi, coi));
                                }
                                OpKind::CellLoad(c) if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    if visited.insert(res) {
                                        work.push(res);
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path,
                                    mutable: false,
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path,
                                    mutable: false,
                                } if *c == *cell => {
                                    if !is_single_field_proj_path(types, func.cells[*c].ty, path) {
                                        return false;
                                    }
                                    let Some(res) = cop.result else { return false };
                                    if visited.insert(res) {
                                        work.push(res);
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    mutable: true,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    mutable: true,
                                    ..
                                } if *c == *cell => return false,
                                OpKind::Drop {
                                    root: Root::Cell(c),
                                    path: dp,
                                    glue,
                                } if *c == *cell => {
                                    if !is_effectively_noop_drop(
                                        func,
                                        interns,
                                        facts.funcs,
                                        Some(facts.heap),
                                        Root::Cell(*c),
                                        dp,
                                        glue,
                                    ) {
                                        return false;
                                    }
                                    cell_sites.push((cbi, coi));
                                }
                                _ => {}
                            }
                        }
                    }
                    // Defer dead `HostBox` temp-cell cleanup: only record if not read by `StrictEq`
                    // or `SlotSet` (left for `o_group` / `dce` when shared with sentinel checks).
                    let _ = cell_sites;
                    let _ = &dead_out;
                }
                OpKind::Drop {
                    root,
                    path: dp,
                    glue,
                } => {
                    if !is_effectively_noop_drop(
                        func,
                        interns,
                        facts.funcs,
                        Some(facts.heap),
                        *root,
                        dp,
                        glue,
                    ) {
                        return false;
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::Erase | HostIntrinsic::Read
                                if args.as_slice() == [v] =>
                            {
                                let Some(res) = op.result else { return false };
                                if visited.insert(res) {
                                    work.push(res);
                                }
                            }
                            HostIntrinsic::StrictEq
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull => {
                                *saw_sentinel_eq = true;
                            }
                            HostIntrinsic::SlotSet
                                if allow_dep_copy_for_slot.is_some()
                                    && args.len() == 3
                                    && args[2] == v
                                    && args[0] != v =>
                            {
                                let Some(dep_idx) = const_u32_val(func, types, &du.defs, args[1])
                                else {
                                    return false;
                                };
                                if Some(dep_idx) == allow_dep_copy_for_slot {
                                    return false;
                                }
                                *saw_sentinel_eq = true;
                            }
                            HostIntrinsic::BoxVal if args.as_slice() == [v] => {
                                let Some(loaded_val) = op.result else {
                                    return false;
                                };
                                if func.values[loaded_val].ty != payload_ty
                                    || !doms.dominates(slot_get_block, bi)
                                {
                                    return false;
                                }
                                if !is_pure_box_val_op(
                                    op,
                                    interns,
                                    facts.table,
                                    facts.funcs,
                                    facts.items,
                                    facts.heap,
                                    &facts.identity_clone_fns,
                                    payload_ty,
                                    0,
                                ) {
                                    return false;
                                }
                                hit_reads_out.push(HitReadRewrite {
                                    block: bi,
                                    oi,
                                    raw_slot_val,
                                    loaded_val,
                                });
                            }
                            HostIntrinsic::BoxRef if args.len() == 2 && args[0] == v => {
                                let Some(res_val) = op.result else {
                                    return false;
                                };
                                if !doms.dominates(slot_get_block, bi) {
                                    return false;
                                }
                                let eq_clos_val = args[1];
                                let Some(clos_fn) = resolve_closure_fn_name(
                                    func.values[eq_clos_val].ty,
                                    interns,
                                    facts.items,
                                ) else {
                                    return false;
                                };
                                if func.values[res_val].ty == payload_ty
                                    && facts.identity_clone_fns.contains(&clos_fn)
                                {
                                    hit_reads_out.push(HitReadRewrite {
                                        block: bi,
                                        oi,
                                        raw_slot_val,
                                        loaded_val: res_val,
                                    });
                                } else {
                                    // `MemoEvalForPartialEq` `BoxRef(prev, |p| *p == val)` rewrite
                                    // to direct call on `&RawFromJs(prev)`.
                                    let Some(eq_edit) = build_eq_boxref_rewrite(
                                        func,
                                        interns,
                                        facts,
                                        bi,
                                        oi,
                                        raw_slot_val,
                                        eq_clos_val,
                                        clos_fn,
                                        payload_ty,
                                        func.values[res_val].ty,
                                    ) else {
                                        return false;
                                    };
                                    eq_boxrefs_out.push(eq_edit);
                                }
                            }
                            _ => return false,
                        }
                        continue;
                    }
                    if matches!(semantic, CallSemantic::Ordinary) && args.as_slice() == [v] {
                        let Some(loaded_val) = op.result else {
                            return false;
                        };
                        if func.values[loaded_val].ty != payload_ty
                            || !doms.dominates(slot_get_block, bi)
                        {
                            return false;
                        }
                        let RCallee::Direct { link_name, .. } = callee else {
                            return false;
                        };
                        let Some(cs) = interns.str(*link_name) else {
                            return false;
                        };
                        let cname = JsName::new(cs.to_owned());
                        if !is_pure_get_cloned_fn(
                            &cname,
                            facts.table,
                            facts.funcs,
                            facts.items,
                            facts.heap,
                            &facts.identity_clone_fns,
                            payload_ty,
                            0,
                        ) {
                            return false;
                        }
                        hit_reads_out.push(HitReadRewrite {
                            block: bi,
                            oi,
                            raw_slot_val,
                            loaded_val,
                        });
                        continue;
                    }
                    return false;
                }
                _ => return false,
            }
        }
    }

    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "validates PartialEq BoxRef closure signature and constructs direct-call rewrite descriptor"
)]
pub(super) fn build_eq_boxref_rewrite(
    func: &Func,
    interns: &Interns,
    facts: &ElisionProgramFacts<'_>,
    block: RBlockId,
    oi: usize,
    prev_slot_val: ValueId,
    eq_clos_val: ValueId,
    eq_clos_fn: JsName,
    payload_ty: TypeId,
    res_ty: TypeId,
) -> Option<EqBoxRefRewrite> {
    if !facts.live.contains(&eq_clos_fn) {
        return None;
    }
    let (Some(Ok(eq_fn)), Some(eq_interns)) = (
        facts.funcs.get(&eq_clos_fn),
        facts.table.get(&eq_clos_fn).and_then(|it| it.jir.interns()),
    ) else {
        return None;
    };
    if eq_fn.sig.abi.caller_location || eq_fn.sig.result != res_ty {
        return None;
    }
    let clos_ty = func.values[eq_clos_val].ty;
    let peeled_clos = interns.types.peeled(clos_ty);
    let is_closure = matches!(
        interns.types.get(peeled_clos).map(|d| &d.kind),
        Some(TypeKind::Closure { .. })
    );
    let is_fn_def = matches!(
        interns.types.get(peeled_clos).map(|d| &d.kind),
        Some(TypeKind::FnDef { .. })
    );
    let (env_kind, env_param_ty, ref_param) = if is_closure {
        if eq_fn.params().len() != 2 {
            return None;
        }
        let env_p = eq_fn.params()[0];
        let ref_p = eq_fn.params()[1];
        let env_ty = eq_fn.values[env_p].ty;
        let kind = if env_ty == clos_ty {
            EqEnvArgKind::ByValue
        } else if let Some(TypeKind::Reference { pointee, mutable }) =
            eq_interns.types.get(env_ty).map(|d| &d.kind)
        {
            if *pointee != clos_ty {
                return None;
            }
            EqEnvArgKind::ByRef { mutable: *mutable }
        } else {
            return None;
        };
        (kind, Some(env_ty), ref_p)
    } else if is_fn_def {
        if eq_fn.params().len() != 1 {
            return None;
        }
        (EqEnvArgKind::NoneFnDef, None, eq_fn.params()[0])
    } else {
        return None;
    };

    let ref_param_ty = eq_fn.values[ref_param].ty;
    let Some(TypeKind::Reference {
        pointee,
        mutable: false,
    }) = eq_interns.types.get(ref_param_ty).map(|d| &d.kind)
    else {
        return None;
    };
    if *pointee != payload_ty {
        return None;
    }

    Some(EqBoxRefRewrite {
        block,
        oi,
        prev_slot_val,
        eq_clos_val,
        eq_clos_fn,
        eq_item: eq_fn.item,
        env_kind,
        env_param_ty,
        ref_param_ty,
        payload_ty,
        eq_ref_param_val: ref_param,
    })
}

/// Collects local aliases of a single parameter `seed` (forward only through trivial ops/cells).
pub(super) fn collect_param_forward_aliases(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    seed: ValueId,
) -> Option<BTreeSet<ValueId>> {
    let types = &interns.types;
    let mut aliases = BTreeSet::from([seed]);
    let mut visited_cells = BTreeSet::new();
    let mut q = vec![seed];
    while let Some(v) = q.pop() {
        if aliases.len() > 64 {
            return None;
        }
        if du.term_uses[v] {
            for blk in &func.blocks {
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                if aliases.insert(param) {
                                    q.push(param);
                                }
                            }
                        }
                    }
                });
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let op = func.blocks[bi].op(oi)?;
            if let OpKind::CellStore { cell, v: cv } = &op.kind {
                if *cv == v && visited_cells.insert(*cell) {
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellLoad(c) if *c == *cell => {
                                    if let Some(r) = cop.result {
                                        if aliases.insert(r) {
                                            q.push(r);
                                        }
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path,
                                    ..
                                } if *c == *cell
                                    && is_single_field_proj_path(
                                        types,
                                        func.cells[*c].ty,
                                        path,
                                    ) =>
                                {
                                    if let Some(r) = cop.result {
                                        if aliases.insert(r) {
                                            q.push(r);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                continue;
            }
            let Some(res) = op.result else { continue };
            let inherits = match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => *s == v,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } => *s == v,
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(s),
                    path,
                    ..
                } => *s == v && is_single_field_proj_path(types, func.values[*s].ty, path),
                OpKind::Aggregate { fields, .. } => {
                    single_non_zst_field(types, func.values[res].ty)
                        .and_then(|(sf, _)| fields.get(sf as usize))
                        .is_some_and(|&fv| fv == v)
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    *base == v
                        && single_non_zst_field(types, func.values[*base].ty)
                            .is_some_and(|(sf, _)| sf == *field)
                }
                OpKind::Call { args, .. }
                    if matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) && args.as_slice() == [v] =>
                {
                    true
                }
                _ => false,
            };
            if inherits && aliases.insert(res) {
                q.push(res);
            }
        }
    }
    Some(aliases)
}

/// Returns `true` if `val` in `func` is produced solely by a pure/non-mutating computation
/// (function params, constants, trivial projections/copies, or direct calls to `render_pure`),
/// proving the miss branch cannot mutate an existing `HostHandle` object in place and return it.
pub(super) fn is_pure_miss_value_producer(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    render_pure: &BTreeSet<JsName>,
    mut val: ValueId,
) -> bool {
    let types = &interns.types;
    let mut seen = BTreeSet::new();
    for _ in 0..16 {
        if !seen.insert(val) {
            return false;
        }
        if func.params().contains(&val) {
            return true;
        }
        let Some((bi, oi)) = du.defs[val] else {
            if let Some(arg) = unique_block_param_arg(func, val) {
                val = arg;
                continue;
            }
            return false;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Const(_) => return true,
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => val = *s,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } => val = *s,
            OpKind::CellLoad(c) => {
                let Some(sv) = unique_cell_store_val(func, *c) else {
                    return false;
                };
                val = sv;
            }
            OpKind::Field {
                base,
                variant: None,
                ..
            } => val = *base,
            OpKind::Aggregate { fields, .. } => {
                let Some((sf, _)) = single_non_zst_field(types, func.values[val].ty) else {
                    return false;
                };
                let Some(&inner) = fields.get(sf as usize) else {
                    return false;
                };
                val = inner;
            }
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic: CallSemantic::Ordinary,
                ..
            } => {
                return interns
                    .str(*link_name)
                    .is_some_and(|s| render_pure.contains(s));
            }
            OpKind::Call { args, .. }
                if matches!(
                    call_host_intrinsic(op, interns),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && args.len() == 1 =>
            {
                val = args[0];
            }
            _ => return false,
        }
    }
    false
}

/// Returns `true` if `func` performs no in-place mutations on external JS host objects (no
/// `PropSet` on non-fresh objects and no impure JS/ordinary calls outside `render_pure`, React
/// JSX / `Object.freeze`, memo cache ops, or `allowed_callee`).
pub(super) fn func_never_mutates_host_objects(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    render_pure: &BTreeSet<JsName>,
    allowed_callee: Option<&JsName>,
) -> bool {
    for blk in &func.blocks {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Unary { .. }
                | OpKind::Binary { .. }
                | OpKind::Cast { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::Deref(_)
                | OpKind::SliceView { .. } => {}
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, interns) => {}
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::SlotGet
                            | HostIntrinsic::SlotSet
                            | HostIntrinsic::PropGet
                            | HostIntrinsic::StrictEq
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull
                            | HostIntrinsic::Undefined
                            | HostIntrinsic::Null
                            | HostIntrinsic::Once
                            | HostIntrinsic::Init
                            | HostIntrinsic::Erase
                            | HostIntrinsic::Read
                            | HostIntrinsic::RawToJs
                            | HostIntrinsic::RawFromJs
                            | HostIntrinsic::ObjLit
                            | HostIntrinsic::ArrLit
                            | HostIntrinsic::VecArr
                            | HostIntrinsic::BoxNew
                            | HostIntrinsic::BoxVal => {}
                            HostIntrinsic::PropSet if args.len() == 3 => {
                                let target =
                                    unwrap_trivial_value(func, interns, &du.defs, args[0], |_| {
                                        false
                                    });
                                let fresh_obj = du.defs[target].is_some_and(|(tbi, toi)| {
                                    func.blocks[tbi].op(toi).is_some_and(|top| {
                                        call_host_intrinsic(top, interns)
                                            == Some(HostIntrinsic::ObjLit)
                                    })
                                });
                                if !fresh_obj {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                        continue;
                    }
                    if is_jsx_element_creation_call(op, interns)
                        || is_memo_cache_alloc(op, interns).is_some()
                    {
                        continue;
                    }
                    if let Some(desc) = decode_extern_desc(op, interns) {
                        if matches!(
                            desc.op,
                            JsOp::Get { .. } | JsOp::Index { .. } | JsOp::Has { .. }
                        ) || matches!(
                            desc.op,
                            JsOp::Call {
                                root: BindingRoot::Global,
                                ..
                            } if desc.name == "Object.freeze"
                        ) {
                            continue;
                        }
                        return false;
                    }
                    match semantic {
                        CallSemantic::Standard(std_op) if is_read_only_std_op(*std_op) => {}
                        CallSemantic::Ordinary => {
                            let RCallee::Direct { link_name, .. } = callee else {
                                return false;
                            };
                            let Some(cs) = interns.str(*link_name) else {
                                return false;
                            };
                            if allowed_callee.is_some_and(|a| a.as_str() == cs)
                                || render_pure.contains(cs)
                                || funcs
                                    .get(cs)
                                    .is_some_and(|r| r.as_ref().is_ok_and(|f| is_empty_noop_fn(f)))
                            {
                                continue;
                            }
                            return false;
                        }
                        _ => return false,
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

/// Case A: Plans zero-copy `HostBox` elision for standalone internal memo helpers
/// (`eval_slot`, `decode_cached`, etc.) parameterized by `(cache_param, slot_param)`.
#[expect(
    clippy::too_many_lines,
    reason = "discovers standalone memo helpers, audits body/callers/exclusivity/read-only invariants, and records edits"
)]
pub(super) fn plan_standalone_helper_candidates(
    facts: &mut ElisionProgramFacts<'_>,
    planned: &mut BTreeMap<JsName, ZeroCopyFnEdits>,
) {
    let candidates: Vec<JsName> = facts
        .live
        .iter()
        .filter(|name| {
            facts.is_internal_unaddressed(name)
                && facts
                    .direct_callers
                    .get(*name)
                    .is_some_and(|c| !c.is_empty())
        })
        .cloned()
        .collect();

    for hname in candidates {
        let (Some(Ok(func)), Some(interns)) = (
            facts.funcs.get(&hname),
            facts.table.get(&hname).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let params = func.params();
        if params.len() < 2 {
            continue;
        }
        // Quick scan: skip helpers that have no `BoxNew` or no `SlotSet`/`SlotGet`.
        let (mut has_box_new, mut has_slot_set, mut has_slot_get) = (false, false, false);
        for blk in &func.blocks {
            for op in blk.all_ops() {
                match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::BoxNew) => has_box_new = true,
                    Some(HostIntrinsic::SlotSet) => has_slot_set = true,
                    Some(HostIntrinsic::SlotGet) => has_slot_get = true,
                    None => {
                        if let OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            args,
                            semantic: CallSemantic::Ordinary,
                            ..
                        } = &op.kind
                        {
                            if args.len() == 1 {
                                if let Some(cs) = interns.str(*link_name) {
                                    if let (Some(Ok(cf)), Some(ci)) = (
                                        facts.funcs.get(cs),
                                        facts.table.get(cs).and_then(|it| it.jir.interns()),
                                    ) {
                                        if is_pure_box_new_wrapper(cf, ci) {
                                            has_box_new = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !has_box_new || !has_slot_set || !has_slot_get {
            continue;
        }

        let Some(du) = facts.du(&hname).cloned() else {
            continue;
        };
        let doms = Dominators::of(func);
        let types = &interns.types;
        let n_params = params.len();

        // Precompute per-param alias sets.
        let mut param_aliases: Vec<Option<BTreeSet<ValueId>>> = Vec::with_capacity(n_params);
        for &p in params {
            param_aliases.push(collect_param_forward_aliases(func, interns, &du, p));
        }

        let mut h_edits = ZeroCopyFnEdits::default();
        for p_cache in 0..n_params {
            let Some(cache_aliases) = param_aliases[p_cache].as_ref() else {
                continue;
            };
            // Check every use of `cache_aliases`: must ONLY be trivial alias ops, noop drops,
            // `SlotSet`, or `SlotGet`.
            let mut slot_set_ops: Vec<(RBlockId, usize, ValueId, ValueId)> = Vec::new();
            let mut slot_get_ops: Vec<(RBlockId, usize, ValueId, ValueId)> = Vec::new();
            let mut cache_clean = true;
            for &av in cache_aliases {
                if du.term_uses[av] {
                    for blk in &func.blocks {
                        match &blk.term {
                            RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == av => {
                                cache_clean = false;
                            }
                            RTerm::Switch { scrut, .. } if *scrut == av => cache_clean = false,
                            _ => {}
                        }
                    }
                }
                if !cache_clean {
                    break;
                }
                for &(bi, oi) in &du.uses[av] {
                    let Some(op) = func.blocks[bi].op(oi) else {
                        cache_clean = false;
                        break;
                    };
                    match &op.kind {
                        OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Deref(_)
                        | OpKind::CellStore { .. } => {}
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                            ..
                        } => {}
                        OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. }
                            if is_single_field_proj_path(types, func.values[av].ty, path) => {}
                        OpKind::Aggregate { .. } | OpKind::Field { .. }
                            if op.result.is_some_and(|r| cache_aliases.contains(&r)) => {}
                        OpKind::Drop {
                            root,
                            path: dp,
                            glue,
                        } if is_effectively_noop_drop(
                            func,
                            interns,
                            facts.funcs,
                            Some(facts.heap),
                            *root,
                            dp,
                            glue,
                        ) => {}
                        OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                                if args.as_slice() == [av] => {}
                            Some(HostIntrinsic::SlotSet)
                                if args.len() == 3 && args[0] == av && args[2] != av =>
                            {
                                slot_set_ops.push((bi, oi, args[1], args[2]));
                            }
                            Some(HostIntrinsic::SlotGet) if args.len() == 2 && args[0] == av => {
                                if let Some(res) = op.result {
                                    slot_get_ops.push((bi, oi, args[1], res));
                                } else {
                                    cache_clean = false;
                                }
                            }
                            _ => cache_clean = false,
                        },
                        _ => cache_clean = false,
                    }
                    if !cache_clean {
                        break;
                    }
                }
                if !cache_clean {
                    break;
                }
            }
            if !cache_clean || slot_set_ops.is_empty() || slot_get_ops.is_empty() {
                continue;
            }

            // Try each `p_slot != p_cache` as the value-slot parameter.
            for p_slot in 0..n_params {
                if p_slot == p_cache {
                    continue;
                }
                let Some(slot_aliases) = param_aliases[p_slot].as_ref() else {
                    continue;
                };
                let mut target_writes = Vec::new();
                let mut target_reads = Vec::new();
                let mut other_slot_params: BTreeSet<usize> = BTreeSet::new();
                let mut other_slot_consts: BTreeSet<usize> = BTreeSet::new();
                let mut indices_ok = true;

                let mut classify_other_idx = |idx_v: ValueId| -> bool {
                    if let Some(c) = const_u32_val(func, types, &du.defs, idx_v) {
                        other_slot_consts.insert(c);
                        return true;
                    }
                    for (op_idx, opt_al) in param_aliases.iter().enumerate() {
                        if op_idx != p_slot
                            && op_idx != p_cache
                            && opt_al.as_ref().is_some_and(|a| a.contains(&idx_v))
                        {
                            other_slot_params.insert(op_idx);
                            return true;
                        }
                    }
                    false
                };

                for &(bi, oi, idx_v, written) in &slot_set_ops {
                    if slot_aliases.contains(&idx_v) {
                        target_writes.push((bi, oi, written));
                    } else if !classify_other_idx(idx_v) {
                        indices_ok = false;
                        break;
                    }
                }
                if !indices_ok || target_writes.is_empty() {
                    continue;
                }
                for &(bi, oi, idx_v, res) in &slot_get_ops {
                    if slot_aliases.contains(&idx_v) {
                        target_reads.push((bi, oi, res));
                    } else if !classify_other_idx(idx_v) {
                        indices_ok = false;
                        break;
                    }
                }
                if !indices_ok || target_reads.is_empty() {
                    continue;
                }

                // Audit every target write -> `BoxNew` of same eligible `T` + pure clone / direct copy.
                let mut payload_ty: Option<TypeId> = None;
                let mut slot_edits = ZeroCopyFnEdits::default();
                let mut ro_seeds: Vec<(JsName, ValueId, bool)> = Vec::new();
                let mut ignored_box_ops: BTreeSet<(JsName, RBlockId, usize)> = BTreeSet::new();
                let mut writes_ok = true;

                for &(bi, oi, written) in &target_writes {
                    let Some((bbi, boi, _, box_arg)) = trace_slot_set_box_new(
                        func,
                        interns,
                        &du,
                        facts.table,
                        facts.funcs,
                        (bi, oi),
                        written,
                    ) else {
                        writes_ok = false;
                        break;
                    };
                    let bty = func.values[box_arg].ty;
                    if let Some(prev) = payload_ty {
                        if prev != bty {
                            writes_ok = false;
                            break;
                        }
                    } else {
                        payload_ty = Some(bty);
                    }
                    let Some((source_val, dead_plan)) = trace_miss_box_arg(
                        func,
                        interns,
                        &du,
                        &doms,
                        facts.funcs,
                        facts.heap,
                        &facts.identity_clone_fns,
                        box_arg,
                        (bbi, boi),
                    ) else {
                        writes_ok = false;
                        break;
                    };
                    slot_edits.box_news.push(BoxNewRewrite {
                        block: bbi,
                        oi: boi,
                        source_val,
                    });
                    slot_edits.dead.extend(dead_plan);
                    ro_seeds.push((hname.clone(), source_val, false));
                    ignored_box_ops.insert((hname.clone(), bbi, boi));
                }
                let Some(pty) = payload_ty else {
                    continue;
                };
                let needs_drop = ty_effectively_needs_drop(
                    types,
                    pty,
                    facts.heap.native_string_enabled,
                    facts.heap.native_vec_enabled && !facts.heap.non_rc_raw_alloc_reachable,
                );
                let freeze_ok = is_deeply_freeze_for_memo_elision(types, pty, 6);
                if !writes_ok || needs_drop || !freeze_ok {
                    continue;
                }

                // Audit every target read inside `hname`.
                let mut saw_sentinel_eq = false;
                let mut reads_ok = true;
                for &(bi, _, raw_val) in &target_reads {
                    if !classify_slot_get_consumers(
                        func,
                        interns,
                        &du,
                        &doms,
                        facts,
                        bi,
                        raw_val,
                        pty,
                        None,
                        &mut slot_edits.hit_reads,
                        &mut slot_edits.eq_boxrefs,
                        &mut slot_edits.dead,
                        &mut saw_sentinel_eq,
                    ) {
                        reads_ok = false;
                        break;
                    }
                }
                if !reads_ok || slot_edits.hit_reads.is_empty() {
                    continue;
                }
                if !slot_edits.eq_boxrefs.is_empty() && is_host_handle_like(types, pty) {
                    continue;
                }
                if saw_sentinel_eq
                    && is_host_handle_like(types, pty)
                    && !slot_edits.box_news.iter().all(|b| {
                        is_pure_miss_value_producer(
                            func,
                            interns,
                            &du,
                            &facts.render_pure,
                            b.source_val,
                        )
                    })
                {
                    continue;
                }
                for hr in &slot_edits.hit_reads {
                    ro_seeds.push((hname.clone(), hr.loaded_val, false));
                }
                for eq in &slot_edits.eq_boxrefs {
                    ro_seeds.push((eq.eq_clos_fn.clone(), eq.eq_ref_param_val, true));
                }

                // Audit EVERY caller of `hname`: constant `slot_idx`, distinct from all
                // `other_slot_*`, private cache origin, and whole-program slot exclusivity!
                let allowed_writes: BTreeSet<(JsName, RBlockId, usize)> = target_writes
                    .iter()
                    .map(|&(bi, oi, _)| (hname.clone(), bi, oi))
                    .collect();
                let allowed_reads: BTreeSet<(JsName, RBlockId, usize)> = target_reads
                    .iter()
                    .map(|&(bi, oi, _)| (hname.clone(), bi, oi))
                    .collect();
                let callers = facts
                    .direct_callers
                    .get(&hname)
                    .cloned()
                    .unwrap_or_default();
                let mut callers_ok = !callers.is_empty();
                let mut callers_host_immutable = true;
                for (caller_fn, cbi, coi) in callers {
                    let (Some(Ok(cf)), Some(ci)) = (
                        facts.funcs.get(&caller_fn),
                        facts.table.get(&caller_fn).and_then(|it| it.jir.interns()),
                    ) else {
                        callers_ok = false;
                        break;
                    };
                    let Some(cdu) = facts.du(&caller_fn).cloned() else {
                        callers_ok = false;
                        break;
                    };
                    if callers_host_immutable
                        && is_host_handle_like(types, pty)
                        && !func_never_mutates_host_objects(
                            cf,
                            ci,
                            &cdu,
                            facts.funcs,
                            &facts.render_pure,
                            Some(&hname),
                        )
                    {
                        callers_host_immutable = false;
                    }
                    let Some(OpKind::Call { args, .. }) = cf.blocks[cbi].op(coi).map(|o| &o.kind)
                    else {
                        callers_ok = false;
                        break;
                    };
                    let (Some(&c_arg), Some(&s_arg)) = (args.get(p_cache), args.get(p_slot)) else {
                        callers_ok = false;
                        break;
                    };
                    let Some(slot_idx) = const_u32_val(cf, &ci.types, &cdu.defs, s_arg) else {
                        callers_ok = false;
                        break;
                    };
                    if other_slot_consts.contains(&slot_idx) {
                        callers_ok = false;
                        break;
                    }
                    let mut distinct_ok = true;
                    for &op_pos in &other_slot_params {
                        let Some(&oa) = args.get(op_pos) else {
                            distinct_ok = false;
                            break;
                        };
                        let Some(oidx) = const_u32_val(cf, &ci.types, &cdu.defs, oa) else {
                            distinct_ok = false;
                            break;
                        };
                        if oidx == slot_idx {
                            distinct_ok = false;
                            break;
                        }
                    }
                    if !distinct_ok {
                        callers_ok = false;
                        break;
                    }
                    let Some(origins) = facts.find_private_cache_roots(&caller_fn, c_arg) else {
                        callers_ok = false;
                        break;
                    };
                    for origin in &origins {
                        if !facts.audit_cache_origin_slot_exclusivity(
                            origin,
                            slot_idx,
                            &allowed_writes,
                            &allowed_reads,
                            &mut saw_sentinel_eq,
                        ) {
                            callers_ok = false;
                            break;
                        }
                    }
                    if !callers_ok {
                        break;
                    }
                }
                if !callers_ok {
                    continue;
                }
                if saw_sentinel_eq && is_host_handle_like(types, pty) {
                    let pure_miss = slot_edits.box_news.iter().all(|b| {
                        is_pure_miss_value_producer(
                            func,
                            interns,
                            &du,
                            &facts.render_pure,
                            b.source_val,
                        )
                    });
                    if !pure_miss || !callers_host_immutable {
                        continue;
                    }
                }

                // Interprocedural read-only audit on ALL miss/hit values & eq `&T` params!
                if !are_read_only_gc_values(
                    facts.table,
                    facts.funcs,
                    &facts.reachable_live,
                    facts.items,
                    &facts.render_pure,
                    Some(facts.heap),
                    &ro_seeds,
                    &ignored_box_ops,
                ) {
                    continue;
                }

                h_edits.merge_disjoint(slot_edits);
            }
        }
        if !h_edits.is_empty() {
            planned.insert(hname, h_edits);
        }
    }
}

/// Case B: Plans zero-copy `HostBox` elision for inlined constant-slot memo caches inside any live
/// function (components, closures capturing `&c(N)`, `KeyedCache` inner slot arrays, etc.).
#[expect(
    clippy::too_many_lines,
    reason = "plans inlined constant-slot HostBox elision with exclusivity, purity, and read-only audits"
)]
pub(super) fn plan_inlined_slot_candidates(
    facts: &mut ElisionProgramFacts<'_>,
    planned: &mut BTreeMap<JsName, ZeroCopyFnEdits>,
) {
    type SlotGroupKey = (Vec<CacheOrigin>, usize);
    type SlotAccessSite = (RBlockId, usize, ValueId);

    let live_names: Vec<JsName> = facts.reachable_live.iter().cloned().collect();
    for fname in live_names {
        let (Some(Ok(func)), Some(interns)) = (
            facts.funcs.get(&fname),
            facts.table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let Some(du) = facts.du(&fname).cloned() else {
            continue;
        };
        let types = &interns.types;

        // Collect all constant-index `SlotSet(cache, slot_idx, val)` and `SlotGet(cache, slot_idx)`
        // in `fname`, grouped by `(origins, slot_idx)`.
        let mut writes_by_group: BTreeMap<SlotGroupKey, Vec<SlotAccessSite>> = BTreeMap::new();
        let mut reads_by_group: BTreeMap<SlotGroupKey, Vec<SlotAccessSite>> = BTreeMap::new();
        let mut cache_val_origins: BTreeMap<ValueId, Option<Vec<CacheOrigin>>> = BTreeMap::new();

        for (bi, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.all_ops().enumerate() {
                let OpKind::Call { args, .. } = &op.kind else {
                    continue;
                };
                match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::SlotSet) if args.len() == 3 => {
                        let Some(slot_idx) = const_u32_val(func, types, &du.defs, args[1]) else {
                            continue;
                        };
                        // Quick check before running backwards root search: does `args[2]` trace
                        // to a `BoxNew`?
                        if trace_slot_set_box_new(
                            func,
                            interns,
                            &du,
                            facts.table,
                            facts.funcs,
                            (bi, oi),
                            args[2],
                        )
                        .is_none()
                        {
                            continue;
                        }
                        let origins = cache_val_origins
                            .entry(args[0])
                            .or_insert_with(|| {
                                facts
                                    .find_private_cache_roots(&fname, args[0])
                                    .map(|s| s.into_iter().collect())
                            })
                            .clone();
                        if let Some(origs) = origins {
                            writes_by_group
                                .entry((origs, slot_idx))
                                .or_default()
                                .push((bi, oi, args[2]));
                        }
                    }
                    _ => {}
                }
            }
        }
        if writes_by_group.is_empty() {
            continue;
        }

        // Collect all `SlotGet`s matching any candidate `(origs, slot_idx)` in `fname`.
        for (bi, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.all_ops().enumerate() {
                let OpKind::Call { args, .. } = &op.kind else {
                    continue;
                };
                if call_host_intrinsic(op, interns) == Some(HostIntrinsic::SlotGet)
                    && args.len() == 2
                {
                    let (Some(slot_idx), Some(res)) =
                        (const_u32_val(func, types, &du.defs, args[1]), op.result)
                    else {
                        continue;
                    };
                    let origins = cache_val_origins
                        .entry(args[0])
                        .or_insert_with(|| {
                            facts
                                .find_private_cache_roots(&fname, args[0])
                                .map(|s| s.into_iter().collect())
                        })
                        .clone();
                    if let Some(origs) = origins {
                        let key = (origs, slot_idx);
                        if writes_by_group.contains_key(&key) {
                            reads_by_group.entry(key).or_default().push((bi, oi, res));
                        }
                    }
                }
            }
        }

        let doms = Dominators::of(func);
        let mut fn_edits = ZeroCopyFnEdits::default();

        for ((origs, slot_idx), target_writes) in writes_by_group {
            let Some(target_reads) = reads_by_group.get(&(origs.clone(), slot_idx)) else {
                continue;
            };
            if target_reads.is_empty() {
                continue;
            }

            let mut payload_ty: Option<TypeId> = None;
            let mut slot_edits = ZeroCopyFnEdits::default();
            let mut ro_seeds: Vec<(JsName, ValueId, bool)> = Vec::new();
            let mut ignored_box_ops: BTreeSet<(JsName, RBlockId, usize)> = BTreeSet::new();
            let mut writes_ok = true;

            for &(bi, oi, written) in &target_writes {
                let Some((bbi, boi, _, box_arg)) = trace_slot_set_box_new(
                    func,
                    interns,
                    &du,
                    facts.table,
                    facts.funcs,
                    (bi, oi),
                    written,
                ) else {
                    writes_ok = false;
                    break;
                };
                let bty = func.values[box_arg].ty;
                if let Some(prev) = payload_ty {
                    if prev != bty {
                        writes_ok = false;
                        break;
                    }
                } else {
                    payload_ty = Some(bty);
                }
                let Some((source_val, dead_plan)) = trace_miss_box_arg(
                    func,
                    interns,
                    &du,
                    &doms,
                    facts.funcs,
                    facts.heap,
                    &facts.identity_clone_fns,
                    box_arg,
                    (bbi, boi),
                ) else {
                    writes_ok = false;
                    break;
                };
                slot_edits.box_news.push(BoxNewRewrite {
                    block: bbi,
                    oi: boi,
                    source_val,
                });
                slot_edits.dead.extend(dead_plan);
                ro_seeds.push((fname.clone(), source_val, false));
                ignored_box_ops.insert((fname.clone(), bbi, boi));
            }
            let Some(pty) = payload_ty else {
                continue;
            };
            let needs_drop = ty_effectively_needs_drop(
                types,
                pty,
                facts.heap.native_string_enabled,
                facts.heap.native_vec_enabled && !facts.heap.non_rc_raw_alloc_reachable,
            );
            let freeze_ok = is_deeply_freeze_for_memo_elision(types, pty, 6);
            if !writes_ok || needs_drop || !freeze_ok {
                continue;
            }

            let mut saw_sentinel_eq = false;
            let mut reads_ok = true;
            for &(bi, _, raw_val) in target_reads {
                if !classify_slot_get_consumers(
                    func,
                    interns,
                    &du,
                    &doms,
                    facts,
                    bi,
                    raw_val,
                    pty,
                    Some(slot_idx),
                    &mut slot_edits.hit_reads,
                    &mut slot_edits.eq_boxrefs,
                    &mut slot_edits.dead,
                    &mut saw_sentinel_eq,
                ) {
                    reads_ok = false;
                    break;
                }
            }
            if !reads_ok || slot_edits.hit_reads.is_empty() {
                continue;
            }
            if !slot_edits.eq_boxrefs.is_empty() && is_host_handle_like(types, pty) {
                continue;
            }
            if saw_sentinel_eq && is_host_handle_like(types, pty) {
                let pure_miss = slot_edits.box_news.iter().all(|b| {
                    is_pure_miss_value_producer(
                        func,
                        interns,
                        &du,
                        &facts.render_pure,
                        b.source_val,
                    )
                });
                if !pure_miss
                    || !func_never_mutates_host_objects(
                        func,
                        interns,
                        &du,
                        facts.funcs,
                        &facts.render_pure,
                        None,
                    )
                {
                    continue;
                }
            }
            for hr in &slot_edits.hit_reads {
                ro_seeds.push((fname.clone(), hr.loaded_val, false));
            }
            for eq in &slot_edits.eq_boxrefs {
                ro_seeds.push((eq.eq_clos_fn.clone(), eq.eq_ref_param_val, true));
            }

            let allowed_writes: BTreeSet<(JsName, RBlockId, usize)> = target_writes
                .iter()
                .map(|&(bi, oi, _)| (fname.clone(), bi, oi))
                .collect();
            let allowed_reads: BTreeSet<(JsName, RBlockId, usize)> = target_reads
                .iter()
                .map(|&(bi, oi, _)| (fname.clone(), bi, oi))
                .collect();
            let mut excl_ok = true;
            for origin in &origs {
                if !facts.audit_cache_origin_slot_exclusivity(
                    origin,
                    slot_idx,
                    &allowed_writes,
                    &allowed_reads,
                    &mut saw_sentinel_eq,
                ) {
                    excl_ok = false;
                    break;
                }
            }
            if !excl_ok {
                continue;
            }
            if saw_sentinel_eq && is_host_handle_like(types, pty) {
                let pure_miss = slot_edits.box_news.iter().all(|b| {
                    is_pure_miss_value_producer(
                        func,
                        interns,
                        &du,
                        &facts.render_pure,
                        b.source_val,
                    )
                });
                if !pure_miss
                    || !func_never_mutates_host_objects(
                        func,
                        interns,
                        &du,
                        facts.funcs,
                        &facts.render_pure,
                        None,
                    )
                {
                    continue;
                }
            }

            if !are_read_only_gc_values(
                facts.table,
                facts.funcs,
                &facts.reachable_live,
                facts.items,
                &facts.render_pure,
                Some(facts.heap),
                &ro_seeds,
                &ignored_box_ops,
            ) {
                continue;
            }

            fn_edits.merge_disjoint(slot_edits);
        }

        if !fn_edits.is_empty() {
            planned.entry(fname).or_default().merge_disjoint(fn_edits);
        }
    }
}

/// Ensures `ref_ty` (a `TypeKind::Reference` from `eq_interns`) exists in `next_interns.types`,
/// copying its descriptor when absent (verifying its pointee already exists in `next_interns`).
pub(super) fn ensure_ref_ty_in_interns(
    next_interns: &mut Interns,
    eq_interns: &Interns,
    ref_ty: TypeId,
) -> bool {
    if next_interns.types.get(ref_ty).is_some() {
        return true;
    }
    let Some(desc) = eq_interns.types.get(ref_ty) else {
        return false;
    };
    let TypeKind::Reference { pointee, .. } = desc.kind else {
        return false;
    };
    if next_interns.types.get(pointee).is_none() {
        return false;
    }
    next_interns.intern_type(desc.clone());
    true
}

/// Emits the ops needed to replace a `PartialEq` `BoxRef(prev, eq_clos)` with `rawfromjs(prev)` +
/// `&T` borrow + direct call to `eq_clos_fn`, returning `(prefix_ops, call_op)`.
pub(super) fn build_eq_direct_call_ops(
    candidate: &mut Func,
    types: &TypeTable,
    ids: MemoInternIds,
    edit: &EqBoxRefRewrite,
    eq_link_name: StrId,
    orig_result: Option<ValueId>,
    origin: OriginId,
) -> (Vec<Op>, Op) {
    let mut prefix = Vec::new();
    let unpacked = candidate.push_value(edit.payload_ty, Carrier::Baseline, origin);
    prefix.push(host_marker_op(
        Some(unpacked),
        origin,
        ids.s_rawfromjs,
        ids.s_memo_synth,
        vec![edit.prev_slot_val],
        10,
    ));

    let ref_prev = candidate.push_value(edit.ref_param_ty, Carrier::Baseline, origin);
    if types.is_indirect(edit.payload_ty) {
        prefix.push(Op {
            result: Some(ref_prev),
            origin,
            kind: OpKind::BorrowView {
                root: Root::Value(unpacked),
                path: Vec::new(),
                mutable: false,
            },
        });
    } else {
        let cell = candidate.cells.push(CellDef {
            ty: edit.payload_ty,
            boxed: !types.is_zst(edit.payload_ty),
            origin,
        });
        prefix.push(Op {
            result: None,
            origin,
            kind: OpKind::CellAlloc(cell),
        });
        prefix.push(Op {
            result: None,
            origin,
            kind: OpKind::CellStore { cell, v: unpacked },
        });
        prefix.push(Op {
            result: Some(ref_prev),
            origin,
            kind: OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
        });
    }

    let mut call_args = Vec::with_capacity(2);
    match edit.env_kind {
        EqEnvArgKind::NoneFnDef => {}
        EqEnvArgKind::ByValue => call_args.push(edit.eq_clos_val),
        EqEnvArgKind::ByRef { mutable } => {
            let env_ty = edit
                .env_param_ty
                .expect("invariant: ByRef eq closure records env_param_ty");
            let clos_ty = candidate.values[edit.eq_clos_val].ty;
            let env_ref = candidate.push_value(env_ty, Carrier::Baseline, origin);
            if types.is_indirect(clos_ty) {
                prefix.push(Op {
                    result: Some(env_ref),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Value(edit.eq_clos_val),
                        path: Vec::new(),
                        mutable,
                    },
                });
            } else {
                let c = candidate.cells.push(CellDef {
                    ty: clos_ty,
                    boxed: !types.is_zst(clos_ty),
                    origin,
                });
                prefix.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellAlloc(c),
                });
                prefix.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellStore {
                        cell: c,
                        v: edit.eq_clos_val,
                    },
                });
                prefix.push(Op {
                    result: Some(env_ref),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: Vec::new(),
                        mutable,
                    },
                });
            }
            call_args.push(env_ref);
        }
    }
    call_args.push(ref_prev);

    let call_op = Op {
        result: orig_result,
        origin,
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: edit.eq_item,
                link_name: eq_link_name,
            },
            args: call_args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
    };
    (prefix, call_op)
}

/// Whole-program zero-copy memo `HostBox` clone elision pass.
pub(super) fn elide_memo_host_box_clones(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    elide_memo_host_box_clones_with_count(table, funcs, live, items, heap).0
}

#[expect(
    clippy::too_many_lines,
    reason = "rewrites planned zero-copy HostBox slots with pre-DCE clone sweep, DCE, and witness check"
)]
pub(super) fn elide_memo_host_box_clones_with_count(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
) -> (BTreeSet<JsName>, u32) {
    let mut planned: BTreeMap<JsName, ZeroCopyFnEdits> = BTreeMap::new();
    {
        let mut facts = ElisionProgramFacts::build(table, funcs, live, items, heap);
        plan_standalone_helper_candidates(&mut facts, &mut planned);
        plan_inlined_slot_candidates(&mut facts, &mut planned);
    }
    if planned.is_empty() {
        return (BTreeSet::new(), 0);
    }

    let mut touched = BTreeSet::new();
    let mut elided_slots = 0u32;
    for (fname, edits) in planned {
        let edit_slot_count = edits.box_news.len() as u32;
        let Some(orig_interns) = table.get(&fname).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();
        let ids = ensure_memo_interns(&mut next_interns);

        // Intern callee link names and `&T`/`&Clos` type descriptors for any `PartialEq` rewrites.
        let mut eq_link_names: Vec<StrId> = Vec::with_capacity(edits.eq_boxrefs.len());
        let mut interns_ok = true;
        for eq in &edits.eq_boxrefs {
            let Some(eq_interns) = table.get(&eq.eq_clos_fn).and_then(|it| it.jir.interns()) else {
                interns_ok = false;
                break;
            };
            if !ensure_ref_ty_in_interns(&mut next_interns, eq_interns, eq.ref_param_ty) {
                interns_ok = false;
                break;
            }
            if let Some(env_ty) = eq.env_param_ty {
                if matches!(eq.env_kind, EqEnvArgKind::ByRef { .. })
                    && !ensure_ref_ty_in_interns(&mut next_interns, eq_interns, env_ty)
                {
                    interns_ok = false;
                    break;
                }
            }
            eq_link_names.push(next_interns.intern_str(eq.eq_clos_fn.as_str()));
        }
        if !interns_ok {
            continue;
        }

        let Some(Ok(func)) = funcs.get_mut(&fname) else {
            continue;
        };

        let mut box_map: BTreeMap<(RBlockId, usize), ValueId> = BTreeMap::new();
        for b in &edits.box_news {
            box_map.insert((b.block, b.oi), b.source_val);
        }
        let mut hit_map: BTreeMap<(RBlockId, usize), ValueId> = BTreeMap::new();
        for h in &edits.hit_reads {
            hit_map.insert((h.block, h.oi), h.raw_slot_val);
        }
        let mut eq_map: BTreeMap<(RBlockId, usize), usize> = BTreeMap::new();
        for (idx, e) in edits.eq_boxrefs.iter().enumerate() {
            eq_map.insert((e.block, e.oi), idx);
        }

        let outcome = try_rewrite_func(
            func,
            &next_interns.types,
            |candidate| {
                let n_blocks = candidate.blocks.len();
                for bi_raw in 0..n_blocks {
                    let bi = RBlockId(bi_raw as u32);
                    let old_ops = std::mem::take(&mut candidate.blocks[bi].plain_ops);
                    let inv_oi = old_ops.len();
                    let mut new_ops = Vec::with_capacity(old_ops.len() + 4);

                    for (oi, op) in old_ops.into_iter().enumerate() {
                        if edits.dead.effect_ops.contains(&(bi, oi)) {
                            continue;
                        }
                        if let Some(&source_val) = box_map.get(&(bi, oi)) {
                            new_ops.push(host_marker_op(
                                op.result,
                                op.origin,
                                ids.s_rawtojs,
                                ids.s_memo_synth,
                                vec![source_val],
                                9,
                            ));
                        } else if let Some(&raw_slot_val) = hit_map.get(&(bi, oi)) {
                            new_ops.push(host_marker_op(
                                op.result,
                                op.origin,
                                ids.s_rawfromjs,
                                ids.s_memo_synth,
                                vec![raw_slot_val],
                                10,
                            ));
                        } else if let Some(&eq_idx) = eq_map.get(&(bi, oi)) {
                            let (prefix, call_op) = build_eq_direct_call_ops(
                                candidate,
                                &next_interns.types,
                                ids,
                                &edits.eq_boxrefs[eq_idx],
                                eq_link_names[eq_idx],
                                op.result,
                                op.origin,
                            );
                            new_ops.extend(prefix);
                            new_ops.push(call_op);
                        } else {
                            new_ops.push(op);
                        }
                    }

                    // Handle `RTerm::Invoke` rewrites or deletions at `oi == inv_oi`.
                    if edits.dead.dead_invokes.contains(&bi) {
                        if let RTerm::Invoke { normal, .. } = &candidate.blocks[bi].term {
                            candidate.blocks[bi].term = RTerm::Goto(normal.clone());
                        }
                    } else if let Some(&source_val) = box_map.get(&(bi, inv_oi)) {
                        if let RTerm::Invoke {
                            op: inv, normal, ..
                        } = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable)
                        {
                            new_ops.push(host_marker_op(
                                inv.result,
                                inv.origin,
                                ids.s_rawtojs,
                                ids.s_memo_synth,
                                vec![source_val],
                                9,
                            ));
                            candidate.blocks[bi].term = RTerm::Goto(normal);
                        }
                    } else if let Some(&raw_slot_val) = hit_map.get(&(bi, inv_oi)) {
                        if let RTerm::Invoke {
                            op: inv, normal, ..
                        } = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable)
                        {
                            new_ops.push(host_marker_op(
                                inv.result,
                                inv.origin,
                                ids.s_rawfromjs,
                                ids.s_memo_synth,
                                vec![raw_slot_val],
                                10,
                            ));
                            candidate.blocks[bi].term = RTerm::Goto(normal);
                        }
                    } else if let Some(&eq_idx) = eq_map.get(&(bi, inv_oi)) {
                        let inv_info = candidate.blocks[bi]
                            .invoke_op()
                            .map(|inv| (inv.result, inv.origin));
                        if let Some((res, origin)) = inv_info {
                            let (prefix, call_op) = build_eq_direct_call_ops(
                                candidate,
                                &next_interns.types,
                                ids,
                                &edits.eq_boxrefs[eq_idx],
                                eq_link_names[eq_idx],
                                res,
                                origin,
                            );
                            new_ops.extend(prefix);
                            let next_inv = InvokeOp::try_from_op(call_op).ok()?;
                            if let RTerm::Invoke { op: inv, .. } = &mut candidate.blocks[bi].term {
                                **inv = next_inv;
                            }
                        }
                    }

                    candidate.blocks[bi].plain_ops = new_ops;
                }

                // Sweep dead clone value producers (`NativeVecAsMutPtr`, `NativeVecWithCapacity`,
                // `NativeVecAsSlice`, pure `Clone::clone`, etc.) BEFORE `dce::run_with_interns`
                // runs, because `dce` strips `op.result = None` from unused non-pure calls without
                // deleting them.
                if !edits.dead.dead_values.is_empty() {
                    for _ in 0..12 {
                        let mut changed = false;
                        // 1. Fold trivial diamond `Switch`es whose every arm reaches the exact
                        // same target (possibly via an empty 0-param `Goto` block) — e.g. empty
                        // `if (len > 0) {}` left after deleting `copy_nonoverlapping`.
                        let resolve_empty_goto = |blocks: &IndexVec<RBlockId, RBlock>,
                                                  cur: RBlockId,
                                                  t: &BlockTarget|
                         -> BlockTarget {
                            let mut out = t.clone();
                            let mut hop_seen = BTreeSet::from([cur]);
                            for _ in 0..6 {
                                if !out.args.is_empty() || !hop_seen.insert(out.block) {
                                    break;
                                }
                                let b = &blocks[out.block];
                                if b.params.is_empty() && b.plain_ops.is_empty() {
                                    if let RTerm::Goto(next) = &b.term {
                                        if next.block != cur {
                                            out = next.clone();
                                            continue;
                                        }
                                    }
                                }
                                break;
                            }
                            out
                        };
                        let mut switch_folds: Vec<(RBlockId, BlockTarget)> = Vec::new();
                        for (bi, blk) in candidate.blocks.iter_enumerated() {
                            if let RTerm::Switch { cases, default, .. } = &blk.term {
                                let d = resolve_empty_goto(&candidate.blocks, bi, default);
                                if cases.iter().all(|c| {
                                    resolve_empty_goto(&candidate.blocks, bi, &c.target) == d
                                }) {
                                    switch_folds.push((bi, d));
                                }
                            }
                        }
                        for (bi, tgt) in switch_folds {
                            candidate.blocks[bi].term = RTerm::Goto(tgt);
                            changed = true;
                        }

                        // 2. Count SSA uses and prune unused non-entry block parameters.
                        let mut use_counts = IndexVec::from_elem(0u32, candidate.values.len());
                        for blk in &candidate.blocks {
                            for op in blk.all_ops() {
                                op.kind.for_each_use(|v| use_counts[v] += 1);
                            }
                            blk.term.for_each_use(|v| use_counts[v] += 1);
                        }
                        let mut pruned_params = false;
                        for bi_raw in 1..candidate.blocks.len() {
                            let bi = RBlockId(bi_raw as u32);
                            let drop_pos: Vec<usize> = candidate.blocks[bi]
                                .params
                                .iter()
                                .enumerate()
                                .filter_map(|(pos, &p)| (use_counts[p] == 0).then_some(pos))
                                .collect();
                            if !drop_pos.is_empty() {
                                for &pos in drop_pos.iter().rev() {
                                    candidate.blocks[bi].params.remove(pos);
                                }
                                for pblk in &mut candidate.blocks {
                                    pblk.term.for_each_target_mut(|t| {
                                        if t.block == bi {
                                            for &pos in drop_pos.iter().rev() {
                                                if pos < t.args.len() {
                                                    t.args.remove(pos);
                                                }
                                            }
                                        }
                                    });
                                }
                                pruned_params = true;
                                changed = true;
                            }
                        }
                        if pruned_params {
                            use_counts = IndexVec::from_elem(0u32, candidate.values.len());
                            for blk in &candidate.blocks {
                                for op in blk.all_ops() {
                                    op.kind.for_each_use(|v| use_counts[v] += 1);
                                }
                                blk.term.for_each_use(|v| use_counts[v] += 1);
                            }
                        }

                        // 3. Sweep dead values in `dead_values` and trivially pure non-trapping
                        // bridge ops (`Copy`/`Move`/`Cast`/`BorrowView`/`Field`/`Aggregate`/cmp)
                        // that connect dead clone ops.
                        for blk in &mut candidate.blocks {
                            let before = blk.plain_ops.len();
                            blk.plain_ops.retain(|op| {
                                let Some(r) = op.result else { return true };
                                if use_counts[r] != 0 {
                                    return true;
                                }
                                if edits.dead.dead_values.contains(&r) {
                                    return false;
                                }
                                !matches!(
                                    op.kind,
                                    OpKind::Const(_)
                                        | OpKind::Copy(_)
                                        | OpKind::Move(_)
                                        | OpKind::BorrowView { .. }
                                        | OpKind::RawView { .. }
                                        | OpKind::Field { .. }
                                        | OpKind::Aggregate { .. }
                                        | OpKind::Unary {
                                            op: UnaryOp::PtrMetadata,
                                            ..
                                        }
                                        | OpKind::Cast {
                                            kind: CastKind::PtrToPtr
                                                | CastKind::Subtype
                                                | CastKind::PointerCoercion,
                                            ..
                                        }
                                        | OpKind::Binary {
                                            op: BinaryOp::Eq
                                                | BinaryOp::Ne
                                                | BinaryOp::Lt
                                                | BinaryOp::Le
                                                | BinaryOp::Gt
                                                | BinaryOp::Ge,
                                            ..
                                        }
                                )
                            });
                            if blk.plain_ops.len() != before {
                                changed = true;
                            }
                            if let RTerm::Invoke {
                                op: inv, normal, ..
                            } = &blk.term
                            {
                                if inv.result.is_some_and(|r| {
                                    edits.dead.dead_values.contains(&r) && use_counts[r] == 0
                                }) {
                                    blk.term = RTerm::Goto(normal.clone());
                                    changed = true;
                                }
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                }
                let mut witnesses = Vec::new();
                let dce_opts = crate::opt::dce::Options::default();
                crate::opt::dce::run_with_interns(
                    candidate,
                    &next_interns.types,
                    &next_interns,
                    &dce_opts,
                    &mut witnesses,
                );
                Some(())
            },
            |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&fname) {
                item.jir.use_interns(next_interns);
            }
            *func = updated;
            elided_slots = elided_slots.saturating_add(edit_slot_count);
            touched.insert(fname);
        }
    }
    (touched, elided_slots)
}
