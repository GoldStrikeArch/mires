//! Pass 5.4: Whole-program zero-copy memo `HostBox` clone elision.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, JsOp};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::StrId;

use crate::analysis::callgraph;
use crate::analysis::heap::{is_direct_global_vec_ty, is_vec_len_field, HeapPlan};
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
use crate::opt::tx::{try_rewrite_func_with_interns, Evidence, TxOutcome};

use super::analysis::ty_needs_effective_drop;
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

/// Checks that `v` is never returned, thrown, or switched on in any terminator, and invokes
/// `on_param` for every block parameter receiving `v` across any branch edge. Returns `false`
/// (fail closed) on escaping terminators or malformed branch target arg positions.
fn visit_non_escaping_term_params(
    func: &Func,
    v: ValueId,
    mut on_param: impl FnMut(ValueId),
) -> bool {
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
                        on_param(param);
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
    true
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
            OpKind::NativeVec(nv) => {
                if let mires_jir_ssa::repr::NativeVecAction::Len { vec } = nv.action {
                    dead_slices.insert(v);
                    return trace_vec_ref_or_slice_source_with_dead(
                        func,
                        interns,
                        du,
                        vec,
                        expected_ty,
                        dead_slices,
                    );
                }
                return None;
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
            OpKind::NativeVec(nv) => match nv.action {
                mires_jir_ssa::repr::NativeVecAction::AsSlice { vec }
                | mires_jir_ssa::repr::NativeVecAction::AsPtr { vec } => {
                    dead_slices.insert(v);
                    v = vec;
                }
                _ => return None,
            },
            OpKind::SoaVec(soa) => match soa.action {
                mires_jir_ssa::repr::SoaVecAction::AsSlice { vec }
                | mires_jir_ssa::repr::SoaVecAction::AsPtr { vec } => {
                    dead_slices.insert(v);
                    v = vec;
                }
                _ => return None,
            },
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

fn record_noop_cell_drop(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &HeapPlan,
    plan: &mut DeadClonePlan,
    loc: (RBlockId, usize),
    drop: (CellId, &[Proj], &mires_object::jir::semantic::DropGlue),
) -> Option<()> {
    let (cell, path, glue) = drop;
    if !is_effectively_noop_drop(
        func,
        interns,
        funcs,
        Some(heap),
        Root::Cell(cell),
        path,
        glue,
    ) {
        return None;
    }
    plan.record_site(func, loc.0, loc.1);
    Some(())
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
                    record_noop_cell_drop(
                        func,
                        interns,
                        funcs,
                        heap,
                        &mut plan,
                        (bi, oi),
                        (*c, dp, glue),
                    )?;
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

#[derive(Clone, Copy)]
enum PtrViewRecordMode {
    RecordAll,
    RecordMutAndCopyOnly,
}

struct InlineVecClonePtrState<'a> {
    plan: &'a mut DeadClonePlan,
    saw_copy_src: &'a mut Option<ValueId>,
    copy_counts: &'a mut Vec<ValueId>,
}

/// Shared pointer-use audit for both cell-backed (`match_inline_vec_clone_cell`) and SSA-form
/// (`match_inline_vec_clone_ssa`) inline `Vec::clone` sequences.
fn audit_inline_vec_clone_ptr_view(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    expected_ty: TypeId,
    (ptr_res, path): (ValueId, &[Proj]),
    record_mode: PtrViewRecordMode,
    state: &mut InlineVecClonePtrState<'_>,
) -> Option<()> {
    let types = &interns.types;
    let init_is_len = path.len() == 1
        && matches!(path[0], Proj::Field { field, .. }
            if is_vec_len_field(types, interns, expected_ty, field));
    if !init_is_len && !path.is_empty() {
        return None;
    }
    let record_bridge = matches!(record_mode, PtrViewRecordMode::RecordAll);
    let mut pwork = vec![(ptr_res, init_is_len)];
    let mut pvis = BTreeSet::from([(ptr_res, init_is_len)]);
    while let Some((pv, is_len_ptr)) = pwork.pop() {
        if du.term_uses[pv]
            && !visit_non_escaping_term_params(func, pv, |param| {
                if pvis.insert((param, is_len_ptr)) {
                    pwork.push((param, is_len_ptr));
                }
            })
        {
            return None;
        }
        for &(ubi, uoi) in &du.uses[pv] {
            let uop = func.blocks[ubi].op(uoi)?;
            match &uop.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == pv => {
                    let ur = uop.result?;
                    if record_bridge {
                        state.plan.record_site(func, ubi, uoi);
                    }
                    if pvis.insert((ur, is_len_ptr)) {
                        pwork.push((ur, is_len_ptr));
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } if *s == pv => {
                    let ur = uop.result?;
                    if record_bridge {
                        state.plan.record_site(func, ubi, uoi);
                    }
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
                        [Proj::Deref, Proj::Field { field, .. }] | [Proj::Field { field, .. }] => {
                            is_vec_len_field(types, interns, expected_ty, *field)
                        }
                        _ => false,
                    };
                    if !sub_is_len {
                        return None;
                    }
                    let ur = uop.result?;
                    if record_bridge {
                        state.plan.record_site(func, ubi, uoi);
                    }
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
                    state.plan.record_site(func, ubi, uoi);
                    if pvis.insert((ur, false)) {
                        pwork.push((ur, false));
                    }
                }
                OpKind::NativeVec(nv)
                    if !is_len_ptr
                        && matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::AsMutPtr { vec }
                                | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { vec }
                                if vec == pv
                        ) =>
                {
                    let ur = uop.result?;
                    state.plan.record_site(func, ubi, uoi);
                    if pvis.insert((ur, false)) {
                        pwork.push((ur, false));
                    }
                }
                OpKind::SoaVec(soa)
                    if !is_len_ptr
                        && matches!(
                            soa.action,
                            mires_jir_ssa::repr::SoaVecAction::AsMutPtr { vec }
                                | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { vec }
                                if vec == pv
                        ) =>
                {
                    let ur = uop.result?;
                    state.plan.record_site(func, ubi, uoi);
                    if pvis.insert((ur, false)) {
                        pwork.push((ur, false));
                    }
                }
                OpKind::SoaVec(soa)
                    if !is_len_ptr
                        && matches!(
                            soa.action,
                            mires_jir_ssa::repr::SoaVecAction::PtrCopy {
                                src,
                                dst,
                                volatile: false,
                                ..
                            } if dst == pv && src != pv
                        ) =>
                {
                    let mires_jir_ssa::repr::SoaVecAction::PtrCopy { src, count, .. } = soa.action
                    else {
                        return None;
                    };
                    let src_vec = trace_vec_ref_or_slice_source_with_dead(
                        func,
                        interns,
                        du,
                        src,
                        expected_ty,
                        &mut state.plan.dead_values,
                    )?;
                    if let Some(prev_src) = *state.saw_copy_src {
                        if prev_src != src_vec {
                            return None;
                        }
                    } else {
                        *state.saw_copy_src = Some(src_vec);
                    }
                    state.copy_counts.push(count);
                    state.plan.record_site(func, ubi, uoi);
                }
                OpKind::Intrinsic { name, args, .. }
                    if matches!(interns.str(*name), Some("copy_nonoverlapping" | "copy"))
                        && args.len() >= 3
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
                        &mut state.plan.dead_values,
                    )?;
                    if let Some(prev_src) = *state.saw_copy_src {
                        if prev_src != src_vec {
                            return None;
                        }
                    } else {
                        *state.saw_copy_src = Some(src_vec);
                    }
                    state.copy_counts.push(args[2]);
                    state.plan.record_site(func, ubi, uoi);
                }
                OpKind::StoreThrough { ptr, v: stored }
                    if *ptr == pv && *stored != pv && is_len_ptr =>
                {
                    state.plan.record_site(func, ubi, uoi);
                }
                _ => return None,
            }
        }
    }
    Some(())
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
                    let cap_arg = match &wop.kind {
                        OpKind::Call {
                            args,
                            semantic:
                                CallSemantic::Standard(
                                    StandardOperation::NativeVecWithCapacity
                                    | StandardOperation::VecWithCapacity,
                                ),
                            ..
                        } if args.len() == 1 => args[0],
                        OpKind::NativeVec(nv) => match nv.action {
                            mires_jir_ssa::repr::NativeVecAction::WithCapacity { cap } => cap,
                            _ => return None,
                        },
                        OpKind::SoaVec(soa) => match soa.action {
                            mires_jir_ssa::repr::SoaVecAction::WithCapacity { cap } => cap,
                            _ => return None,
                        },
                        _ => return None,
                    };
                    let src_vec = trace_vec_len_source(func, interns, du, cap_arg, expected_ty)?;
                    alloc_len = Some((cap_arg, src_vec));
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
                    record_noop_cell_drop(
                        func,
                        interns,
                        funcs,
                        heap,
                        &mut plan,
                        (bi, oi),
                        (*c, dp, glue),
                    )?;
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
                    plan.record_site(func, bi, oi);
                    let mut ptr_state = InlineVecClonePtrState {
                        plan: &mut plan,
                        saw_copy_src: &mut saw_copy_src,
                        copy_counts: &mut copy_counts,
                    };
                    audit_inline_vec_clone_ptr_view(
                        func,
                        interns,
                        du,
                        expected_ty,
                        (ptr_res, path),
                        PtrViewRecordMode::RecordAll,
                        &mut ptr_state,
                    )?;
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

#[derive(Clone, Copy)]
struct CloneAnalysisCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &'a HeapPlan,
    identity_clone_fns: &'a BTreeSet<JsName>,
}

/// Traces back from `expr` (possibly a merge block param of `if l > 0`) to a single
/// `NativeVecWithCapacity` / `VecWithCapacity` allocation root.
fn find_unique_vec_with_capacity_root(
    func: &Func,
    du: &DefsAndUses,
    expr: ValueId,
) -> Option<ValueId> {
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
                OpKind::NativeVec(nv)
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::WithCapacity { .. }
                    ) =>
                {
                    if let Some(prev) = r0_cand {
                        if prev != cur {
                            return None;
                        }
                    } else {
                        r0_cand = Some(cur);
                    }
                }
                OpKind::SoaVec(soa)
                    if matches!(
                        soa.action,
                        mires_jir_ssa::repr::SoaVecAction::WithCapacity { .. }
                    ) =>
                {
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
    r0_cand
}

/// Recognizes an inline SSA-form `Vec::clone` (after `cell_promote` / `sroa`) where `r0` is
/// allocated via `NativeVecWithCapacity(len(src))` and mutated exclusively by
/// `copy_nonoverlapping(src, dst, len)` + `.len` update before feeding `BoxNew`.
fn match_inline_vec_clone_ssa(
    ctx: &CloneAnalysisCtx<'_>,
    expr: ValueId,
    expected_ty: TypeId,
    box_site: (RBlockId, usize),
) -> Option<(ValueId, DeadClonePlan)> {
    let func = ctx.func;
    let interns = ctx.interns;
    let du = ctx.du;
    let types = &interns.types;
    if func.values[expr].ty != expected_ty || !is_direct_global_vec_ty(types, expected_ty) {
        return None;
    }
    let r0 = find_unique_vec_with_capacity_root(func, du, expr)?;
    let (r0_bi, r0_oi) = du.defs[r0]?;
    let len_v = match &func.blocks[r0_bi].op(r0_oi)?.kind {
        OpKind::Call { args: r0_args, .. } if r0_args.len() == 1 => r0_args[0],
        OpKind::NativeVec(nv) => match nv.action {
            mires_jir_ssa::repr::NativeVecAction::WithCapacity { cap } => cap,
            _ => return None,
        },
        OpKind::SoaVec(soa) => match soa.action {
            mires_jir_ssa::repr::SoaVecAction::WithCapacity { cap } => cap,
            _ => return None,
        },
        _ => return None,
    };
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
        if du.term_uses[v]
            && !visit_non_escaping_term_params(func, v, |param| {
                if fvis.insert(param) {
                    fwork.push(param);
                }
            })
        {
            return None;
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
                    ctx.funcs,
                    Some(ctx.heap),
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
                    let mut ptr_state = InlineVecClonePtrState {
                        plan: &mut plan,
                        saw_copy_src: &mut saw_copy_src,
                        copy_counts: &mut copy_counts,
                    };
                    audit_inline_vec_clone_ptr_view(
                        func,
                        interns,
                        du,
                        expected_ty,
                        (ptr_res, path),
                        PtrViewRecordMode::RecordMutAndCopyOnly,
                        &mut ptr_state,
                    )?;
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
            OpKind::NativeVec(nv)
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                ) =>
            {
                if let mires_jir_ssa::repr::NativeVecAction::AsSlice { vec } = nv.action {
                    v = vec;
                } else {
                    return None;
                }
            }
            OpKind::SoaVec(soa)
                if matches!(
                    soa.action,
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                ) =>
            {
                if let mires_jir_ssa::repr::SoaVecAction::AsSlice { vec } = soa.action {
                    v = vec;
                } else {
                    return None;
                }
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

/// Verifies every field `(fi, fty, stored, site)` of a cloned struct/tuple is a pure clone of
/// field `fi` of the same `expected_ty` base value.
fn trace_cloned_aggregate_fields(
    ctx: &CloneAnalysisCtx<'_>,
    expected_ty: TypeId,
    fields: impl IntoIterator<Item = (u32, TypeId, ValueId, (RBlockId, usize))>,
    mut total_plan: DeadClonePlan,
    depth: u8,
) -> Option<(ClonedTarget, DeadClonePlan)> {
    let mut common_base: Option<ValueId> = None;
    for (fi, fty, stored, site) in fields {
        let (ftarget, fplan) = trace_pure_clone_expr(ctx, stored, fty, site, depth + 1)?;
        let ClonedTarget::FieldOf { base, field } = ftarget else {
            return None;
        };
        if field != fi || ctx.func.values[base].ty != expected_ty {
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

/// Traces `expr` (fed into `consumer_site`) to determine if it is a pure structural clone of a
/// value (or field of a value), collecting the exact dead clone ops to remove upon elision.
fn trace_pure_clone_expr(
    ctx: &CloneAnalysisCtx<'_>,
    expr: ValueId,
    expected_ty: TypeId,
    consumer_site: (RBlockId, usize),
    depth: u8,
) -> Option<(ClonedTarget, DeadClonePlan)> {
    if depth > 4 {
        return None;
    }
    let func = ctx.func;
    let interns = ctx.interns;
    let du = ctx.du;
    let types = &interns.types;
    // Inline SSA `Vec::clone` (may end at a merge block param!).
    if let Some((src, plan)) = match_inline_vec_clone_ssa(ctx, expr, expected_ty, consumer_site) {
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
            ctx,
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
            trace_pure_clone_expr(ctx, *s, expected_ty, (bi, oi), depth + 1)
        }
        OpKind::CellLoad(c) => {
            if !only_this_consumer(expr) {
                return None;
            }
            if let Some((src, plan)) =
                match_inline_vec_clone_cell(func, interns, du, ctx.funcs, ctx.heap, *c, expected_ty)
            {
                return Some((ClonedTarget::Whole(src), plan));
            }
            let CellAggregateFieldWrites {
                non_zst_fields,
                field_writes,
                plan,
            } = extract_cell_aggregate_field_writes(
                func,
                interns,
                du,
                ctx.funcs,
                ctx.heap,
                *c,
                expected_ty,
            )?;
            let mut field_items = Vec::with_capacity(non_zst_fields.len());
            for (fi, fty) in non_zst_fields {
                let &(stored, store_site) = field_writes.get(&fi)?;
                field_items.push((fi, fty, stored, store_site));
            }
            trace_cloned_aggregate_fields(ctx, expected_ty, field_items, plan, depth)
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
        OpKind::NativeVec(nv) if func.values[expr].ty == expected_ty => {
            let src_ref = match nv.action {
                mires_jir_ssa::repr::NativeVecAction::Clone { vec } => vec,
                mires_jir_ssa::repr::NativeVecAction::SliceToVec { slice } => slice,
                _ => return None,
            };
            if !only_this_consumer(expr) {
                return None;
            }
            let target = trace_ref_arg_source(func, interns, du, src_ref, expected_ty)?;
            let mut plan = DeadClonePlan::default();
            plan.record_site(func, bi, oi);
            Some((target, plan))
        }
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
                            .is_some_and(|s| ctx.identity_clone_fns.contains(s))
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
                            ctx.identity_clone_fns.contains(s)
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
            let field_items = fields.iter().enumerate().filter_map(|(fi, &fv)| {
                let fty = func.values[fv].ty;
                (!types.is_zst(fty)).then_some((fi as u32, fty, fv, (bi, oi)))
            });
            trace_cloned_aggregate_fields(
                ctx,
                expected_ty,
                field_items,
                DeadClonePlan::default(),
                depth,
            )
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
fn trace_miss_box_arg(
    ctx: &CloneAnalysisCtx<'_>,
    doms: &Dominators,
    box_arg: ValueId,
    box_site: (RBlockId, usize),
) -> Option<(ValueId, DeadClonePlan)> {
    let func = ctx.func;
    let du = ctx.du;
    let payload_ty = func.values[box_arg].ty;
    if let Some((ClonedTarget::Whole(src), plan)) =
        trace_pure_clone_expr(ctx, box_arg, payload_ty, box_site, 0)
    {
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

#[derive(Clone, Copy)]
struct PureGetClonedEnv<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &'a ItemIndex,
    heap: &'a HeapPlan,
    identity_clone_fns: &'a BTreeSet<JsName>,
}

struct PureGetClonedAudit<'a> {
    env: PureGetClonedEnv<'a>,
    cf: &'a Func,
    ci: &'a Interns,
    expected_ty: TypeId,
    depth: u8,
    box_aliases: BTreeSet<ValueId>,
    visited_cells: BTreeSet<CellId>,
    zst_carriers: BTreeSet<ValueId>,
    zst_cells: BTreeSet<CellId>,
    res_aliases: BTreeSet<ValueId>,
}

impl PureGetClonedAudit<'_> {
    fn is_zst_v(&self, v: ValueId) -> bool {
        self.zst_carriers.contains(&v)
            || is_zst_only_carrier_ty(&self.ci.types, self.cf.values[v].ty, 4)
    }

    fn audit_op(&mut self, op: &Op) -> bool {
        let types = &self.ci.types;
        match &op.kind {
            OpKind::Const(_) => {
                if let Some(r) = op.result {
                    if is_zst_only_carrier_ty(types, self.cf.values[r].ty, 4) {
                        self.zst_carriers.insert(r);
                    }
                }
                true
            }
            OpKind::CellAlloc(c) => {
                if is_zst_only_carrier_ty(types, self.cf.cells[*c].ty, 4) {
                    self.zst_cells.insert(*c);
                }
                true
            }
            OpKind::CellStore { cell, v } => {
                if self.box_aliases.contains(v) {
                    self.visited_cells.insert(*cell);
                    true
                } else if self.is_zst_v(*v) {
                    self.zst_cells.insert(*cell);
                    true
                } else {
                    false
                }
            }
            OpKind::CellLoad(c) => {
                let Some(r) = op.result else { return true };
                if self.visited_cells.contains(c) {
                    self.box_aliases.insert(r);
                    true
                } else if self.zst_cells.contains(c) || self.is_zst_v(r) {
                    self.zst_carriers.insert(r);
                    true
                } else {
                    false
                }
            }
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => {
                let Some(r) = op.result else { return true };
                if self.box_aliases.contains(s) {
                    self.box_aliases.insert(r);
                    true
                } else if self.res_aliases.contains(s) {
                    self.res_aliases.insert(r);
                    true
                } else if self.is_zst_v(*s) || self.is_zst_v(r) {
                    self.zst_carriers.insert(r);
                    true
                } else {
                    false
                }
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } => {
                let Some(r) = op.result else { return true };
                if self.box_aliases.contains(s) {
                    self.box_aliases.insert(r);
                    true
                } else if self.is_zst_v(*s) || self.is_zst_v(r) {
                    self.zst_carriers.insert(r);
                    true
                } else {
                    false
                }
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                let Some(r) = op.result else { return true };
                let is_box = match *root {
                    Root::Value(v) => self.box_aliases.contains(&v),
                    Root::Cell(c) => self.visited_cells.contains(&c),
                };
                let is_zst_root = match *root {
                    Root::Value(v) => self.is_zst_v(v),
                    Root::Cell(c) => self.zst_cells.contains(&c),
                };
                if is_box
                    && is_single_field_proj_path(
                        types,
                        self.cf.root_ty(*root).unwrap_or(self.expected_ty),
                        path,
                    )
                {
                    self.box_aliases.insert(r);
                    true
                } else if is_zst_root || self.is_zst_v(r) {
                    self.zst_carriers.insert(r);
                    true
                } else {
                    false
                }
            }
            OpKind::Aggregate { fields, .. } => {
                let Some(r) = op.result else { return true };
                if single_non_zst_field(types, self.cf.values[r].ty)
                    .and_then(|(f, _)| fields.get(f as usize))
                    .is_some_and(|fv| self.box_aliases.contains(fv))
                {
                    self.box_aliases.insert(r);
                    true
                } else if fields.iter().all(|&fv| self.is_zst_v(fv)) {
                    self.zst_carriers.insert(r);
                    true
                } else {
                    false
                }
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                let Some(r) = op.result else { return true };
                if self.box_aliases.contains(base)
                    && single_non_zst_field(types, self.cf.values[*base].ty)
                        .is_some_and(|(sf, _)| sf == *field)
                {
                    self.box_aliases.insert(r);
                    true
                } else if self.is_zst_v(*base) || self.is_zst_v(r) {
                    self.zst_carriers.insert(r);
                    true
                } else {
                    false
                }
            }
            OpKind::Drop { root, path, glue } => is_effectively_noop_drop(
                self.cf,
                self.ci,
                self.env.funcs,
                Some(self.env.heap),
                *root,
                path,
                glue,
            ),
            OpKind::Call { .. } => self.audit_call_op(op),
            _ => false,
        }
    }

    fn audit_call_op(&mut self, op: &Op) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if let Some(intr) = call_host_intrinsic(op, self.ci) {
            return match intr {
                HostIntrinsic::Erase | HostIntrinsic::Read if args.len() == 1 => {
                    if let Some(r) = op.result {
                        if self.box_aliases.contains(&args[0]) {
                            self.box_aliases.insert(r);
                            true
                        } else {
                            false
                        }
                    } else {
                        true
                    }
                }
                HostIntrinsic::BoxVal
                    if args.len() == 1
                        && self.box_aliases.contains(&args[0])
                        && self.res_aliases.is_empty() =>
                {
                    let Some(r) = op.result else { return false };
                    if self.cf.values[r].ty != self.expected_ty {
                        return false;
                    }
                    if !is_pure_box_val_op(self.env, op, self.ci, self.expected_ty, self.depth + 1)
                    {
                        return false;
                    }
                    self.res_aliases.insert(r);
                    true
                }
                HostIntrinsic::BoxRef
                    if args.len() == 2
                        && self.box_aliases.contains(&args[0])
                        && self.res_aliases.is_empty() =>
                {
                    let Some(r) = op.result else { return false };
                    if self.cf.values[r].ty != self.expected_ty {
                        return false;
                    }
                    let Some(clos_fn) = resolve_closure_fn_name(
                        self.cf.values[args[1]].ty,
                        self.ci,
                        self.env.items,
                    ) else {
                        return false;
                    };
                    if !self.env.identity_clone_fns.contains(&clos_fn) {
                        return false;
                    }
                    self.res_aliases.insert(r);
                    true
                }
                _ => false,
            };
        }
        if matches!(semantic, CallSemantic::Ordinary)
            && args.len() == 1
            && self.box_aliases.contains(&args[0])
            && self.res_aliases.is_empty()
        {
            let Some(r) = op.result else { return false };
            let RCallee::Direct { link_name, .. } = callee else {
                return false;
            };
            let Some(cs) = self.ci.str(*link_name) else {
                return false;
            };
            let sub = JsName::new(cs.to_owned());
            if !is_pure_get_cloned_fn(self.env, &sub, self.expected_ty, self.depth + 1) {
                return false;
            }
            self.res_aliases.insert(r);
            return true;
        }
        false
    }
}

/// Checks whether a callee function `cname` is a pure `HostBox::<T>::get_cloned` / `host_box_val`
/// helper taking 1 param (`HostBox<T>` or `&HostBox<T>`) and returning a pure identity clone of `T`
/// via `BoxVal` or `BoxRef` with zero side effects.
fn is_pure_get_cloned_fn(
    env: PureGetClonedEnv<'_>,
    cname: &JsName,
    expected_ty: TypeId,
    depth: u8,
) -> bool {
    if depth > 4 {
        return false;
    }
    let (Some(Ok(cf)), Some(ci)) = (
        env.funcs.get(cname),
        env.table.get(cname).and_then(|it| it.jir.interns()),
    ) else {
        return false;
    };
    if cf.params().len() != 1 || cf.sig.result != expected_ty {
        return false;
    }
    let reach_ret = can_reach_return(cf);
    if !reach_ret[0] {
        return false;
    }
    let mut audit = PureGetClonedAudit {
        env,
        cf,
        ci,
        expected_ty,
        depth,
        box_aliases: BTreeSet::from([cf.params()[0]]),
        visited_cells: BTreeSet::new(),
        zst_carriers: BTreeSet::new(),
        zst_cells: BTreeSet::new(),
        res_aliases: BTreeSet::new(),
    };
    let mut saw_ret = false;

    for (bi, blk) in cf.blocks.iter_enumerated() {
        if !reach_ret[bi.0 as usize] {
            continue;
        }
        for op in blk.all_ops() {
            if !audit.audit_op(op) {
                return false;
            }
        }
        match &blk.term {
            RTerm::Return(Some(rv)) if audit.res_aliases.contains(rv) => {
                saw_ret = true;
            }
            RTerm::Goto(target) | RTerm::Invoke { normal: target, .. } => {
                for (pos, &arg) in target.args.iter().enumerate() {
                    if let Some(&param) = cf.blocks[target.block].params.get(pos) {
                        if audit.box_aliases.contains(&arg) {
                            audit.box_aliases.insert(param);
                        }
                        if audit.zst_carriers.contains(&arg) {
                            audit.zst_carriers.insert(param);
                        }
                        if audit.res_aliases.contains(&arg) {
                            audit.res_aliases.insert(param);
                        }
                    }
                }
            }
            _ => return false,
        }
    }
    saw_ret && !audit.res_aliases.is_empty()
}

fn is_pure_box_val_op(
    env: PureGetClonedEnv<'_>,
    op: &Op,
    interns: &Interns,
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
            if env.funcs.contains_key(&cname) {
                return is_pure_get_cloned_fn(env, &cname, expected_ty, depth);
            }
        }
    }
    // No Rust body in `funcs`: allow ONLY when `lower_box_val` intercepts directly without
    // running a non-trivial `Clone::clone` impl (never non-`rcfree` `Rc`/`Arc`/`Box` or any
    // drop-bearing ADT; allows `HostHandle`, `NativeString`, unit `()`, and `!needs_clone`
    // `!needs_drop` scalars/Copy structs).
    let Some(desc) = types.get(expected_ty) else {
        return false;
    };
    if env.heap.native_string_enabled() && desc.candidate() == RepresentationCandidate::String {
        return true;
    }
    if matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc | RepresentationCandidate::Box
    ) || desc.layout.needs_drop()
    {
        return false;
    }
    is_host_handle_like(types, expected_ty) || !types.needs_clone(expected_ty)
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
    pub(super) committed_rcfree: &'a BTreeSet<TypeId>,
    pub(super) render_pure: BTreeSet<JsName>,
    pub(super) identity_clone_fns: BTreeSet<JsName>,
    pub(super) address_taken: BTreeSet<JsName>,
    pub(super) direct_callers: BTreeMap<JsName, Vec<(JsName, RBlockId, usize)>>,
    pub(super) host_closure_sites: BTreeMap<JsName, Vec<HostClosureSite>>,
    pub(super) private_caches: Vec<(JsName, PrivateCacheIndex)>,
    pub(super) du_cache: BTreeMap<JsName, DefsAndUses>,
}

fn collect_const_fn_refs(root_tree: &ConstTree, interns: &Interns, out: &mut Vec<JsName>) {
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
            ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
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
}

struct ReachabilityBuilder<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &'a BTreeSet<JsName>,
    items: &'a ItemIndex,
    interns_map: &'a BTreeMap<JsName, &'a Interns>,
    reachable_live: BTreeSet<JsName>,
    rwork: Vec<JsName>,
    address_taken: BTreeSet<JsName>,
    direct_callers: BTreeMap<JsName, Vec<(JsName, RBlockId, usize)>>,
    host_closure_sites: BTreeMap<JsName, Vec<HostClosureSite>>,
}

impl<'a> ReachabilityBuilder<'a> {
    fn run(mut self) -> Self {
        for name in self.live {
            let is_seed = match self.table.get(name) {
                None => true,
                Some(it) => {
                    it.kind != ItemKind::Fn
                        || !matches!(it.linkage, Linkage::Internal)
                        || !matches!(self.funcs.get(name), Some(Ok(_)))
                        || !self.interns_map.contains_key(name)
                }
            };
            if is_seed && self.reachable_live.insert(name.clone()) {
                self.rwork.push(name.clone());
            }
        }
        while let Some(other_name) = self.rwork.pop() {
            self.visit_item(other_name);
        }
        self
    }

    fn mark_reachable(&mut self, target: JsName, mark_addr_taken: bool) {
        if mark_addr_taken {
            self.address_taken.insert(target.clone());
        }
        if self.live.contains(&target) && self.reachable_live.insert(target.clone()) {
            self.rwork.push(target);
        }
    }

    fn mark_refs_addr_taken(&mut self, refs: &BTreeSet<JsName>) {
        for r in refs {
            self.mark_reachable(r.clone(), true);
        }
    }

    fn mark_payload_helpers(&mut self, semantic: &CallSemantic, other_interns: &Interns) {
        if let Some(payload) = semantic.host_payload() {
            for (_, helper) in payload.helpers() {
                if let Some(s) = other_interns.str(helper.link_name) {
                    self.mark_reachable(JsName::new(s.to_owned()), true);
                }
            }
        }
    }

    fn collect_ty_closures(&mut self, ty: TypeId, other_interns: &Interns) {
        let mut tstack = vec![(ty, 0u8)];
        while let Some((cur, depth)) = tstack.pop() {
            if depth > 4 {
                continue;
            }
            if let Some(cfn) = resolve_closure_fn_name(cur, other_interns, self.items) {
                self.mark_reachable(cfn, true);
                continue;
            }
            let Some(desc) = other_interns.types.get(cur) else {
                continue;
            };
            match &desc.kind {
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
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
    }

    fn collect_args_closures(
        &mut self,
        args: &[ValueId],
        other_fn: &Func,
        other_interns: &Interns,
    ) {
        for &a in args {
            self.collect_ty_closures(other_fn.values[a].ty, other_interns);
        }
    }

    fn visit_item(&mut self, other_name: JsName) {
        let Some(other_item) = self.table.get(&other_name) else {
            return;
        };
        if other_item.kind != ItemKind::Fn {
            self.mark_refs_addr_taken(&other_item.refs);
            return;
        }
        let (Some(Ok(other_fn)), Some(&other_interns)) = (
            self.funcs.get(&other_name),
            self.interns_map.get(&other_name),
        ) else {
            self.mark_refs_addr_taken(&other_item.refs);
            return;
        };
        let mut const_refs = Vec::new();
        for (bi, blk) in other_fn.blocks.iter_enumerated() {
            for (oi, op) in blk.all_ops().enumerate() {
                match &op.kind {
                    OpKind::Const(tree) => {
                        const_refs.clear();
                        collect_const_fn_refs(tree, other_interns, &mut const_refs);
                        for target in const_refs.drain(..) {
                            self.mark_reachable(target, true);
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(r),
                        ..
                    } => {
                        if let Some(s) = other_interns.str(r.link_name) {
                            self.mark_reachable(JsName::new(s.to_owned()), false);
                        }
                    }
                    OpKind::Call { .. } => {
                        self.visit_call_op(&other_name, other_fn, other_interns, (bi, oi), op);
                    }
                    OpKind::Host { args, .. } => {
                        self.collect_args_closures(args, other_fn, other_interns);
                    }
                    OpKind::Intrinsic { fallback, args, .. } => {
                        if let Some(d) = fallback {
                            if let Some(s) = other_interns.str(d.link_name) {
                                self.mark_reachable(JsName::new(s.to_owned()), true);
                            }
                        }
                        self.collect_args_closures(args, other_fn, other_interns);
                    }
                    OpKind::Cast { kind, from, .. }
                        if matches!(kind, CastKind::PointerCoercion | CastKind::Transmute) =>
                    {
                        self.collect_ty_closures(*from, other_interns);
                        if *kind == CastKind::PointerCoercion {
                            for r in &other_item.refs {
                                if self
                                    .table
                                    .get(r)
                                    .is_some_and(|it| it.kind == ItemKind::Vtable)
                                {
                                    self.mark_reachable(r.clone(), false);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn visit_call_op(
        &mut self,
        other_name: &JsName,
        other_fn: &Func,
        other_interns: &Interns,
        (bi, oi): (RBlockId, usize),
        op: &Op,
    ) {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return;
        };
        let host_closure_specs = if matches!(callee, RCallee::Direct { .. }) {
            call_host_intrinsic(op, other_interns)
                .map_or(&[][..], |intr| host_closure_arg_specs(intr, args.len()))
        } else {
            &[]
        };
        if !host_closure_specs.is_empty() {
            // Every intrinsic in `host_closure_arg_specs` is unconditionally intercepted by
            // `lower::js::host::lower_call`; its Rust marker stub (`host_callback0`,
            // `host_box_ref`, ...) is never called at runtime, so do not traverse the dead stub
            // body into `reachable_live`/`direct_callers`. Still retain any explicit payload
            // helpers (fail closed).
            self.mark_payload_helpers(semantic, other_interns);
            for (arg_idx, &a) in args.iter().enumerate() {
                let a_ty = other_fn.values[a].ty;
                let tracked = host_closure_specs
                    .iter()
                    .find(|s| s.arg_idx == arg_idx)
                    .and_then(|spec| {
                        if spec.needs_no_drop_glue
                            && ty_needs_raw_layout_drop(&other_interns.types, a_ty)
                        {
                            return None;
                        }
                        let clos_fn = resolve_env_closure_fn_name(a_ty, other_interns, self.items)?;
                        (self.live.contains(&clos_fn)
                            && matches!(self.funcs.get(&clos_fn), Some(Ok(_))))
                        .then_some(clos_fn)
                    });
                if let Some(clos_fn) = tracked {
                    self.host_closure_sites
                        .entry(clos_fn.clone())
                        .or_default()
                        .push(HostClosureSite {
                            caller_fn: other_name.clone(),
                            bi,
                            oi,
                            arg_idx,
                        });
                    if self.reachable_live.insert(clos_fn.clone()) {
                        self.rwork.push(clos_fn);
                    }
                } else {
                    self.collect_ty_closures(a_ty, other_interns);
                }
            }
            return;
        }
        match callee {
            RCallee::Direct { link_name, .. } => {
                self.mark_payload_helpers(semantic, other_interns);
                // Match `lower::js::host::intercepts`: only `BoxVal` and `VecArr` markers can fall
                // back to calling their Rust stub body; all other known host payloads lower
                // directly at the call site without executing the stub.
                let intercepted_host_stub = match semantic.host_payload() {
                    Some(
                        HostPayload::Extern(_) | HostPayload::Block(_) | HostPayload::Map { .. },
                    ) => true,
                    Some(HostPayload::Marker { .. }) => call_host_intrinsic(op, other_interns)
                        .is_some_and(|intr| {
                            !matches!(intr, HostIntrinsic::BoxVal | HostIntrinsic::VecArr)
                        }),
                    None => false,
                };
                if let Some(s) = other_interns.str(*link_name) {
                    let target = JsName::new(s.to_owned());
                    if !intercepted_host_stub {
                        self.mark_reachable(target.clone(), false);
                    }
                    if matches!(semantic, CallSemantic::Ordinary) {
                        self.direct_callers
                            .entry(target.clone())
                            .or_default()
                            .push((other_name.clone(), bi, oi));
                        if !matches!(self.funcs.get(&target), Some(Ok(_))) {
                            self.collect_args_closures(args, other_fn, other_interns);
                        }
                    } else {
                        if !intercepted_host_stub {
                            self.address_taken.insert(target);
                        }
                        self.collect_args_closures(args, other_fn, other_interns);
                    }
                }
            }
            RCallee::Indirect { function, .. } => {
                self.collect_ty_closures(other_fn.values[*function].ty, other_interns);
                self.collect_args_closures(args, other_fn, other_interns);
            }
            RCallee::Foreign { .. } | RCallee::Runtime { .. } | RCallee::Virtual { .. } => {
                self.collect_args_closures(args, other_fn, other_interns);
            }
            RCallee::Nop => {}
        }
    }
}

/// Indexes private `KeyedCache` containers owned by any reachable `c(N)` component.
fn index_private_caches(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    interns_map: &BTreeMap<JsName, &Interns>,
    reachable_live: &BTreeSet<JsName>,
) -> Vec<(JsName, PrivateCacheIndex)> {
    let mut private_caches: Vec<(JsName, PrivateCacheIndex)> = Vec::new();
    for fname in reachable_live {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(fname), interns_map.get(fname)) else {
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
            let mut slot_sets: BTreeMap<usize, Vec<(RBlockId, usize, ValueId)>> = BTreeMap::new();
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
            let owner = PrivateCacheOwnerCtx {
                table,
                funcs,
                items,
                owner_fn: fname,
                owner_cache_aliases: &arr_aliases,
            };
            for (&kc_slot, writes) in &slot_sets {
                let reads_slice = slot_gets.get(&kc_slot).map_or(&[][..], Vec::as_slice);
                let prev_count = pc.array_stores.len();
                analyze_private_cache_slot(&owner, kc_slot, writes, reads_slice, &mut pc);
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
    private_caches
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct SlotFrame {
    caller_fn: JsName,
    call_res: Option<ValueId>,
    const_args: Vec<Option<usize>>,
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct SlotAuditState {
    fname: JsName,
    val: ValueId,
    path: SmallFieldPath,
    fid: u32,
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct SlotCellState {
    fname: JsName,
    cell: CellId,
    path: SmallFieldPath,
    fid: u32,
}

struct SlotExclusivityAuditor<'a, 'b> {
    facts: &'b mut ElisionProgramFacts<'a>,
    slot_idx: usize,
    private_owner: Option<JsName>,
    allowed_writes: &'b BTreeSet<(JsName, RBlockId, usize)>,
    allowed_reads: &'b BTreeSet<(JsName, RBlockId, usize)>,
    saw_sentinel_or_dep_eq: &'b mut bool,
    frame_nodes: Vec<Option<(SlotFrame, u32, u8)>>,
    frame_intern: BTreeMap<(SlotFrame, u32), u32>,
    visited: BTreeSet<SlotAuditState>,
    visited_cells: BTreeSet<SlotCellState>,
    work: Vec<SlotAuditState>,
    slot_gets_by_idx: BTreeMap<usize, Vec<(JsName, ValueId)>>,
    dep_slots_to_check: BTreeSet<usize>,
}

impl<'a, 'b> SlotExclusivityAuditor<'a, 'b> {
    fn new(
        facts: &'b mut ElisionProgramFacts<'a>,
        origin: &CacheOrigin,
        slot_idx: usize,
        allowed_writes: &'b BTreeSet<(JsName, RBlockId, usize)>,
        allowed_reads: &'b BTreeSet<(JsName, RBlockId, usize)>,
        saw_sentinel_or_dep_eq: &'b mut bool,
    ) -> Self {
        let (root_fn, root_val, private_owner) = match origin {
            CacheOrigin::MemoAlloc(f, v) | CacheOrigin::Detached(f, v) => (f.clone(), *v, None),
            CacheOrigin::PrivateInner {
                owner_fn,
                root_fn,
                root_val,
                ..
            } => (root_fn.clone(), *root_val, Some(owner_fn.clone())),
        };
        let seed = SlotAuditState {
            fname: root_fn,
            val: root_val,
            path: SmallFieldPath::empty(),
            fid: 0,
        };
        let mut visited = BTreeSet::new();
        visited.insert(seed.clone());
        Self {
            facts,
            slot_idx,
            private_owner,
            allowed_writes,
            allowed_reads,
            saw_sentinel_or_dep_eq,
            frame_nodes: vec![None],
            frame_intern: BTreeMap::new(),
            visited,
            visited_cells: BTreeSet::new(),
            work: vec![seed],
            slot_gets_by_idx: BTreeMap::new(),
            dep_slots_to_check: BTreeSet::new(),
        }
    }

    fn enqueue(&mut self, st: SlotAuditState) {
        if self.visited.insert(st.clone()) {
            self.work.push(st);
        }
    }

    fn enqueue_in_fn(&mut self, base: &SlotAuditState, val: ValueId, path: SmallFieldPath) {
        self.enqueue(SlotAuditState {
            fname: base.fname.clone(),
            val,
            path,
            fid: base.fid,
        });
    }

    fn push_frame(&mut self, parent: u32, frame: SlotFrame) -> Option<u32> {
        let depth = self
            .frame_nodes
            .get(parent as usize)
            .and_then(|n| n.as_ref().map(|(_, _, d)| *d))
            .unwrap_or(0)
            + 1;
        if depth > 10 {
            return None;
        }
        let key = (frame.clone(), parent);
        if let Some(&id) = self.frame_intern.get(&key) {
            return Some(id);
        }
        let id = u32::try_from(self.frame_nodes.len()).ok()?;
        self.frame_nodes.push(Some((frame, parent, depth)));
        self.frame_intern.insert(key, id);
        Some(id)
    }

    fn resolve_slot_idx(
        &self,
        func: &Func,
        types: &TypeTable,
        du: &DefsAndUses,
        frame_id: u32,
        mut idx_v: ValueId,
    ) -> Option<usize> {
        if let Some(c) = const_u32_val(func, types, &du.defs, idx_v) {
            return Some(c);
        }
        for _ in 0..8 {
            if let Some(p_pos) = func.params().iter().position(|&p| p == idx_v) {
                let (frame, _, _) = self.frame_nodes.get(frame_id as usize)?.as_ref()?;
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
    }

    fn run(mut self) -> bool {
        while let Some(st) = self.work.pop() {
            if self.visited.len() > MAX_SLOT_EXCLUSIVITY_STATES {
                return false;
            }
            let (Some(Ok(func)), Some(interns)) = (
                self.facts.funcs.get(&st.fname),
                self.facts
                    .table
                    .get(&st.fname)
                    .and_then(|it| it.jir.interns()),
            ) else {
                return false;
            };
            let (term_used, uses_copy) = {
                let Some(du) = self.facts.du(&st.fname) else {
                    return false;
                };
                (du.term_uses[st.val], du.uses[st.val].clone())
            };
            if term_used && !self.audit_terminator_uses(func, &st) {
                return false;
            }
            for (bi, oi) in uses_copy {
                if !self.audit_op_use(func, interns, (bi, oi), &st) {
                    return false;
                }
            }
        }
        self.audit_dep_slots()
    }

    fn audit_terminator_uses(&mut self, func: &Func, st: &SlotAuditState) -> bool {
        for blk in &func.blocks {
            match &blk.term {
                RTerm::Return(Some(rv)) if *rv == st.val => {
                    let Some((caller_fn, call_res, parent_fid)) = self
                        .frame_nodes
                        .get(st.fid as usize)
                        .and_then(|n| n.as_ref())
                        .map(|(f, pfid, _)| (f.caller_fn.clone(), f.call_res, *pfid))
                    else {
                        return false;
                    };
                    if let Some(call_res) = call_res {
                        self.enqueue(SlotAuditState {
                            fname: caller_fn,
                            val: call_res,
                            path: st.path,
                            fid: parent_fid,
                        });
                    }
                }
                RTerm::Throw(Some(rv)) if *rv == st.val => return false,
                RTerm::Switch { scrut, .. } if *scrut == st.val => return false,
                _ => {}
            }
            let mut edge_ok = true;
            blk.term.for_each_target(|t| {
                for (pos, &arg) in t.args.iter().enumerate() {
                    if arg == st.val {
                        if let Some(&param) = func.blocks[t.block].params.get(pos) {
                            self.enqueue_in_fn(st, param, st.path);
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
        true
    }

    fn audit_op_use(
        &mut self,
        func: &Func,
        interns: &Interns,
        (bi, oi): (RBlockId, usize),
        st: &SlotAuditState,
    ) -> bool {
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        let types = &interns.types;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == st.val => {
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path);
                true
            }
            OpKind::CellStore { cell, v } if *v == st.val => {
                self.audit_cell_store(func, interns, *cell, st)
            }
            OpKind::Aggregate { fields, .. } => {
                let Some(res) = op.result else { return false };
                if let Some((sf, _)) = single_non_zst_field(types, func.values[res].ty) {
                    if fields.get(sf as usize) == Some(&st.val) {
                        self.enqueue_in_fn(st, res, st.path);
                    }
                } else {
                    for (fi, &fv) in fields.iter().enumerate() {
                        if fv == st.val {
                            let Some(next_path) = st.path.push(fi as u32) else {
                                return false;
                            };
                            self.enqueue_in_fn(st, res, next_path);
                        }
                    }
                }
                true
            }
            OpKind::Field { base, field, .. } if *base == st.val => {
                let Some(res) = op.result else { return false };
                if let Some((sf, _)) = single_non_zst_field(types, func.values[*base].ty) {
                    if sf == *field {
                        self.enqueue_in_fn(st, res, st.path);
                    }
                    true
                } else if let Some((popped, expected)) = st.path.pop() {
                    if expected == *field {
                        self.enqueue_in_fn(st, res, popped);
                    }
                    true
                } else {
                    false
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
            } if *v == st.val => {
                let Some(res) = op.result else { return false };
                match step_field_path_proj(types, func.values[*v].ty, proj, st.path) {
                    ProjStepResult::Matched(next_path) => {
                        self.enqueue_in_fn(st, res, next_path);
                        true
                    }
                    ProjStepResult::SiblingField => true,
                    ProjStepResult::SubFieldOfTarget | ProjStepResult::Unsupported => false,
                }
            }
            OpKind::Discriminant(_) => true,
            OpKind::SetField {
                base,
                variant: None,
                field,
                v,
            } if *base == st.val
                && *v != st.val
                && st
                    .path
                    .pop()
                    .is_some_and(|(_, expected)| expected != *field) =>
            {
                true
            }
            OpKind::StoreThrough { ptr, v }
                if !st.path.is_empty()
                    && *ptr == st.val
                    && *v != st.val
                    && is_empty_enum_variant_val(
                        func,
                        &self.facts.du_cache[&st.fname].defs,
                        *v,
                    ) =>
            {
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if interns.str(*name) == Some("read_via_copy") && args.as_slice() == [st.val] =>
            {
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path);
                true
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } if *s == st.val => {
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path);
                true
            }
            OpKind::Drop {
                root,
                path: dp,
                glue,
            } => is_effectively_noop_drop(
                func,
                interns,
                self.facts.funcs,
                Some(self.facts.heap),
                *root,
                dp,
                glue,
            ),
            OpKind::Call { .. } => self.audit_call_op(func, interns, (bi, oi), op, st),
            _ => false,
        }
    }

    fn audit_cell_store(
        &mut self,
        func: &Func,
        interns: &Interns,
        cell: CellId,
        st: &SlotAuditState,
    ) -> bool {
        let cell_key = SlotCellState {
            fname: st.fname.clone(),
            cell,
            path: st.path,
            fid: st.fid,
        };
        if !self.visited_cells.insert(cell_key) {
            return true;
        }
        let types = &interns.types;
        for cblk in &func.blocks {
            for cop in cblk.all_ops() {
                match &cop.kind {
                    OpKind::CellAlloc(c) if *c == cell => {}
                    OpKind::CellStore { cell: c, v: cv } if *c == cell => {
                        if *cv != st.val
                            && !(!st.path.is_empty()
                                && is_empty_enum_variant_val(
                                    func,
                                    &self.facts.du_cache[&st.fname].defs,
                                    *cv,
                                ))
                        {
                            return false;
                        }
                    }
                    OpKind::CellLoad(c) if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        self.enqueue_in_fn(st, res, st.path);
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
                    } if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        match step_field_path_proj(types, func.cells[*c].ty, proj, st.path) {
                            ProjStepResult::Matched(next_path) => {
                                self.enqueue_in_fn(st, res, next_path);
                            }
                            ProjStepResult::SiblingField => {}
                            ProjStepResult::SubFieldOfTarget | ProjStepResult::Unsupported => {
                                return false;
                            }
                        }
                    }
                    OpKind::Drop {
                        root: Root::Cell(c),
                        path: dp,
                        glue,
                    } if *c == cell
                        && !is_effectively_noop_drop(
                            func,
                            interns,
                            self.facts.funcs,
                            Some(self.facts.heap),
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
        true
    }

    fn audit_call_op(
        &mut self,
        func: &Func,
        interns: &Interns,
        (bi, oi): (RBlockId, usize),
        op: &Op,
        st: &SlotAuditState,
    ) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if let Some(intr) = call_host_intrinsic(op, interns) {
            return self.audit_host_intrinsic(func, interns, (bi, oi), op, st, intr);
        }
        if st.path.is_empty()
            && args.first() == Some(&st.val)
            && js_arg_method_name(op, interns).as_deref() == Some("fill")
        {
            // Fresh detached `new Array(N).fill(sentinel)` initialization.
            if let Some(res) = op.result {
                self.enqueue_in_fn(st, res, st.path);
            }
            return true;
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
        let Some(Ok(cf)) = self.facts.funcs.get(&cname) else {
            return false;
        };
        if is_empty_noop_fn(cf) {
            return true;
        }
        let const_args: Vec<Option<usize>> = {
            let du = &self.facts.du_cache[&st.fname];
            args.iter()
                .map(|&a| self.resolve_slot_idx(func, &interns.types, du, st.fid, a))
                .collect()
        };
        let Some(next_fid) = self.push_frame(
            st.fid,
            SlotFrame {
                caller_fn: st.fname.clone(),
                call_res: op.result,
                const_args,
            },
        ) else {
            return false;
        };
        for (pos, &arg) in args.iter().enumerate() {
            if arg == st.val {
                let Some(&param) = cf.params().get(pos) else {
                    return false;
                };
                self.enqueue(SlotAuditState {
                    fname: cname.clone(),
                    val: param,
                    path: st.path,
                    fid: next_fid,
                });
            }
        }
        true
    }

    fn audit_host_intrinsic(
        &mut self,
        func: &Func,
        interns: &Interns,
        (bi, oi): (RBlockId, usize),
        op: &Op,
        st: &SlotAuditState,
        intr: HostIntrinsic,
    ) -> bool {
        let OpKind::Call { args, .. } = &op.kind else {
            return false;
        };
        let types = &interns.types;
        match intr {
            HostIntrinsic::Erase | HostIntrinsic::Read
                if st.path.is_empty() && args.as_slice() == [st.val] =>
            {
                let Some(res) = op.result else { return false };
                self.enqueue_in_fn(st, res, st.path);
                true
            }
            HostIntrinsic::StrictEq | HostIntrinsic::IsUndefined | HostIntrinsic::IsNull
                if st.path.is_empty() =>
            {
                true
            }
            HostIntrinsic::ArrLit if st.path.is_empty() => {
                // Private `KeyedCache` inner slot array (either retrieved from `private_owner` OR
                // freshly allocated via `Detached` `new Array(N).fill(sentinel)` on a miss branch!)
                // being stored back into a verified private `KeyedCache` entry.
                let Some(res) = op.result else { return false };
                self.facts.private_caches.iter().any(|(ofn, pc)| {
                    self.private_owner.as_ref().is_none_or(|owner| ofn == owner)
                        && verify_entry_stored_only_in_private_cache(
                            self.facts.table,
                            self.facts.funcs,
                            &mut self.facts.du_cache,
                            pc,
                            &st.fname,
                            res,
                        )
                })
            }
            HostIntrinsic::SlotSet
                if st.path.is_empty() && args.len() == 3 && args[0] == st.val =>
            {
                if args[2] == st.val {
                    return false;
                }
                let du = &self.facts.du_cache[&st.fname];
                let Some(resolved) = self.resolve_slot_idx(func, types, du, st.fid, args[1]) else {
                    return false;
                };
                resolved != self.slot_idx
                    || self.allowed_writes.contains(&(st.fname.clone(), bi, oi))
            }
            HostIntrinsic::SlotGet
                if st.path.is_empty() && args.len() == 2 && args[0] == st.val =>
            {
                let du = &self.facts.du_cache[&st.fname];
                let Some(resolved) = self.resolve_slot_idx(func, types, du, st.fid, args[1]) else {
                    return false;
                };
                if let Some(res) = op.result {
                    self.slot_gets_by_idx
                        .entry(resolved)
                        .or_default()
                        .push((st.fname.clone(), res));
                    if resolved == self.slot_idx
                        && !self.allowed_reads.contains(&(st.fname.clone(), bi, oi))
                    {
                        // Must be a strictly read-only dep check (`StrictEq` and/or copying into a
                        // constant dep slot != slot_idx).
                        return check_only_strict_eq_or_dep_copy(
                            func,
                            interns,
                            du,
                            res,
                            self.slot_idx,
                            &mut self.dep_slots_to_check,
                            self.saw_sentinel_or_dep_eq,
                        );
                    }
                }
                true
            }
            _ => self.audit_host_closure_intrinsic(func, interns, op, st, intr),
        }
    }

    fn audit_host_closure_intrinsic(
        &mut self,
        func: &Func,
        interns: &Interns,
        op: &Op,
        st: &SlotAuditState,
        intr: HostIntrinsic,
    ) -> bool {
        let OpKind::Call { args, .. } = &op.kind else {
            return false;
        };
        let specs = host_closure_arg_specs(intr, args.len());
        if specs.is_empty() {
            return false;
        }
        for (pos, &a) in args.iter().enumerate() {
            if a == st.val && !specs.iter().any(|s| s.arg_idx == pos) {
                return false;
            }
        }
        for spec in specs {
            if args[spec.arg_idx] != st.val {
                continue;
            }
            if spec.needs_no_drop_glue
                && ty_needs_raw_layout_drop(&interns.types, func.values[st.val].ty)
            {
                return false;
            }
            let Some(clos_fn) =
                resolve_env_closure_fn_name(func.values[st.val].ty, interns, self.facts.items)
            else {
                return false;
            };
            let Some(Ok(cf)) = self.facts.funcs.get(&clos_fn) else {
                return false;
            };
            let Some(&p0) = cf.params().first() else {
                return false;
            };
            let next_fid = match spec.ret_mode {
                HostClosureReturn::ToCallResult => {
                    let Some(nfid) = self.push_frame(
                        st.fid,
                        SlotFrame {
                            caller_fn: st.fname.clone(),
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
            self.enqueue(SlotAuditState {
                fname: clos_fn,
                val: p0,
                path: st.path,
                fid: next_fid,
            });
        }
        true
    }

    /// Verifies every dep slot copied from `slot_idx` (e.g. `e[3] = e[2]`) is ONLY ever read into
    /// `StrictEq` (never `BoxVal`/`BoxRef`/`BoxMut`/escaping).
    fn audit_dep_slots(&mut self) -> bool {
        let dep_slots: Vec<usize> = self.dep_slots_to_check.iter().copied().collect();
        for dep_slot in dep_slots {
            let Some(reads) = self.slot_gets_by_idx.get(&dep_slot) else {
                continue;
            };
            for (rf, rv) in reads {
                let (Some(Ok(rfunc)), Some(rinterns)) = (
                    self.facts.funcs.get(rf),
                    self.facts.table.get(rf).and_then(|it| it.jir.interns()),
                ) else {
                    return false;
                };
                let Some(rdu) = self.facts.du(rf) else {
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
                    self.saw_sentinel_or_dep_eq,
                ) || !dummy_deps.is_empty()
                {
                    return false;
                }
            }
        }
        true
    }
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

    fn pure_get_cloned_env(&self) -> PureGetClonedEnv<'_> {
        PureGetClonedEnv {
            table: self.table,
            funcs: self.funcs,
            items: self.items,
            heap: self.heap,
            identity_clone_fns: &self.identity_clone_fns,
        }
    }

    fn read_only_audit_env(&self) -> ReadOnlyAuditEnv<'_> {
        ReadOnlyAuditEnv {
            table: self.table,
            funcs: self.funcs,
            live: &self.reachable_live,
            items: self.items,
            render_pure: &self.render_pure,
            heap: Some(self.heap),
            committed_rcfree: self.committed_rcfree,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "zero-copy pass context builder threads tables, callgraph, heap/rcfree plans, and optional daemon cache"
    )]
    fn build(
        table: &'a BTreeMap<JsName, LinkItem>,
        funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        live: &'a BTreeSet<JsName>,
        items: &'a ItemIndex,
        heap: &'a HeapPlan,
        committed_rcfree: &'a BTreeSet<TypeId>,
        shared_graph: Option<&callgraph::Callgraph>,
        ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
        digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
    ) -> Self {
        let interns_map: BTreeMap<JsName, &Interns> = live
            .iter()
            .filter_map(|name| Some((name.clone(), table.get(name)?.jir.interns()?)))
            .collect();
        let owned_graph;
        let graph = match shared_graph {
            Some(g) => g,
            None => {
                owned_graph = callgraph::build(funcs, &interns_map);
                &owned_graph
            }
        };
        let (render_pure, identity_clone_fns) =
            compute_purity_sets_cached(table, funcs, live, items, heap, graph, ram_cache, digests);

        // Compute exact post-inlining reachability from roots/exports/vtables/statics/opaque items
        // so dead uncalled `Linkage::Internal` wrappers (e.g. already-inlined `FnOnce::call_once`)
        // cannot spuriously poison `direct_callers` or `find_private_cache_roots`.
        let reach = ReachabilityBuilder {
            table,
            funcs,
            live,
            items,
            interns_map: &interns_map,
            reachable_live: BTreeSet::new(),
            rwork: Vec::new(),
            address_taken: BTreeSet::new(),
            direct_callers: BTreeMap::new(),
            host_closure_sites: BTreeMap::new(),
        }
        .run();

        let private_caches =
            index_private_caches(table, funcs, items, &interns_map, &reach.reachable_live);

        Self {
            table,
            funcs,
            live,
            reachable_live: reach.reachable_live,
            items,
            heap,
            committed_rcfree,
            render_pure,
            identity_clone_fns,
            address_taken: reach.address_taken,
            direct_callers: reach.direct_callers,
            host_closure_sites: reach.host_closure_sites,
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
        fn push_st(
            visited: &mut BTreeSet<(JsName, ValueId, SmallFieldPath)>,
            work: &mut Vec<(JsName, ValueId, SmallFieldPath)>,
            st: (JsName, ValueId, SmallFieldPath),
        ) {
            if visited.insert(st.clone()) {
                work.push(st);
            }
        }
        let mut roots: BTreeSet<CacheOrigin> = BTreeSet::new();
        let mut visited: BTreeSet<(JsName, ValueId, SmallFieldPath)> = BTreeSet::new();
        let mut work: Vec<(JsName, ValueId, SmallFieldPath)> = Vec::new();
        push_st(
            &mut visited,
            &mut work,
            (start_fn.clone(), start_val, SmallFieldPath::empty()),
        );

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
                if path.is_empty() {
                    if let Some(orig) = self.match_private_cache_root(func, interns, &fname, v, op)
                    {
                        roots.insert(orig);
                        continue;
                    }
                }
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => {
                        push_st(&mut visited, &mut work, (fname.clone(), *s, path));
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                        v: s,
                        ..
                    } => {
                        push_st(&mut visited, &mut work, (fname.clone(), *s, path));
                    }
                    OpKind::CellLoad(c) => {
                        push_st(
                            &mut visited,
                            &mut work,
                            (fname.clone(), unique_cell_store_val(func, *c)?, path),
                        );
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
                        push_st(&mut visited, &mut work, (fname.clone(), sv, next_path));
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
                        push_st(&mut visited, &mut work, (fname.clone(), *s, next_path));
                    }
                    OpKind::Aggregate { fields, .. } => {
                        if let Some((sf, _)) = single_non_zst_field(types, func.values[v].ty) {
                            let &inner = fields.get(sf as usize)?;
                            push_st(&mut visited, &mut work, (fname.clone(), inner, path));
                        } else if let Some((popped, expected)) = path.pop() {
                            let &inner = fields.get(expected as usize)?;
                            push_st(&mut visited, &mut work, (fname.clone(), inner, popped));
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
                            push_st(&mut visited, &mut work, (fname.clone(), *base, path));
                        } else {
                            push_st(
                                &mut visited,
                                &mut work,
                                (fname.clone(), *base, path.push(*field)?),
                            );
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if interns.str(*name) == Some("read_via_copy") && args.len() == 1 =>
                    {
                        push_st(&mut visited, &mut work, (fname.clone(), args[0], path));
                    }
                    OpKind::Call { args, .. }
                        if matches!(
                            call_host_intrinsic(op, interns),
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        ) && args.len() == 1 =>
                    {
                        push_st(&mut visited, &mut work, (fname.clone(), args[0], path));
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
                if (callers.is_empty() && closure_sites.is_empty())
                    || (!closure_sites.is_empty() && p_idx != 0)
                {
                    return None;
                }
                for (caller_fn, cbi, coi) in callers {
                    let cf = self.funcs.get(&caller_fn)?.as_ref().ok()?;
                    let OpKind::Call { args, .. } = &cf.blocks[cbi].op(coi)?.kind else {
                        return None;
                    };
                    push_st(
                        &mut visited,
                        &mut work,
                        (caller_fn, *args.get(p_idx)?, path),
                    );
                }
                for site in closure_sites {
                    let cf = self.funcs.get(&site.caller_fn)?.as_ref().ok()?;
                    let OpKind::Call { args, .. } = &cf.blocks[site.bi].op(site.oi)?.kind else {
                        return None;
                    };
                    push_st(
                        &mut visited,
                        &mut work,
                        (site.caller_fn, *args.get(site.arg_idx)?, path),
                    );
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
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            (fname.clone(), arg, path),
                                        );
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

    fn match_private_cache_root(
        &self,
        func: &Func,
        interns: &Interns,
        fname: &JsName,
        v: ValueId,
        op: &Op,
    ) -> Option<CacheOrigin> {
        if is_memo_cache_alloc(op, interns).is_some() {
            return Some(CacheOrigin::MemoAlloc(fname.clone(), v));
        }
        let defs = &self.du_cache[fname].defs;
        if is_fresh_detached_array_val(func, interns, defs, v) {
            return Some(CacheOrigin::Detached(fname.clone(), v));
        }
        for (owner_fn, pc) in &self.private_caches {
            if is_retrieved_sub_cache_slot(func, interns, defs, pc, fname, v)
                || is_entry_inner_cache_helper_call(
                    self.table,
                    self.funcs,
                    InnerCacheCaller {
                        name: fname,
                        func,
                        interns,
                        defs,
                    },
                    pc,
                    v,
                )
            {
                let kc_slot = pc
                    .retrieved_entries
                    .keys()
                    .next()
                    .map_or(0, |&(slot, _)| slot);
                return Some(CacheOrigin::PrivateInner {
                    owner_fn: owner_fn.clone(),
                    kc_slot,
                    root_fn: fname.clone(),
                    root_val: v,
                });
            }
        }
        None
    }

    /// Forward interprocedural exclusivity audit proving that for `origin` at `slot_idx`:
    /// - Every `SlotSet(_, slot_idx, _)` is in `allowed_writes`.
    /// - Every `SlotGet(_, slot_idx)` is either in `allowed_reads` OR flows strictly into
    ///   `StrictEq` dep checks (including copying into a constant `dep_slot != slot_idx` whose own
    ///   `SlotGet`s flow strictly into `StrictEq`).
    /// - No dynamic slot index, unknown call, or escape of the cache array exists.
    ///
    /// Sets `*saw_sentinel_or_dep_eq = true` if any `StrictEq` observes `slot_idx`.
    fn audit_cache_origin_slot_exclusivity(
        &mut self,
        origin: &CacheOrigin,
        slot_idx: usize,
        allowed_writes: &BTreeSet<(JsName, RBlockId, usize)>,
        allowed_reads: &BTreeSet<(JsName, RBlockId, usize)>,
        saw_sentinel_or_dep_eq: &mut bool,
    ) -> bool {
        SlotExclusivityAuditor::new(
            self,
            origin,
            slot_idx,
            allowed_writes,
            allowed_reads,
            saw_sentinel_or_dep_eq,
        )
        .run()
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
        if du.term_uses[v]
            && !visit_non_escaping_term_params(func, v, |param| {
                if visited.insert(param) {
                    work.push(param);
                }
            })
        {
            return false;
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

struct SlotGetConsumerClassifier<'a> {
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    doms: &'a Dominators,
    facts: &'a ElisionProgramFacts<'a>,
    slot_get_block: RBlockId,
    raw_slot_val: ValueId,
    payload_ty: TypeId,
    allow_dep_copy_for_slot: Option<usize>,
    hit_reads_out: &'a mut Vec<HitReadRewrite>,
    eq_boxrefs_out: &'a mut Vec<EqBoxRefRewrite>,
    saw_sentinel_eq: &'a mut bool,
    visited: BTreeSet<ValueId>,
    visited_cells: BTreeSet<CellId>,
    work: Vec<ValueId>,
}

impl SlotGetConsumerClassifier<'_> {
    fn push_val(&mut self, res: ValueId) {
        if self.visited.insert(res) {
            self.work.push(res);
        }
    }

    fn run(mut self) -> bool {
        if is_any_ref_or_ptr(&self.interns.types, self.func.values[self.raw_slot_val].ty) {
            return false;
        }
        while let Some(v) = self.work.pop() {
            if self.visited.len() > 64 {
                return false;
            }
            if self.du.term_uses[v] {
                let mut params = Vec::new();
                if !visit_non_escaping_term_params(self.func, v, |p| params.push(p)) {
                    return false;
                }
                for p in params {
                    self.push_val(p);
                }
            }
            for &(bi, oi) in &self.du.uses[v] {
                if !self.audit_op_use(v, bi, oi) {
                    return false;
                }
            }
        }
        true
    }

    fn audit_op_use(&mut self, v: ValueId, bi: RBlockId, oi: usize) -> bool {
        let Some(op) = self.func.blocks[bi].op(oi) else {
            return false;
        };
        let types = &self.interns.types;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == v => {
                let Some(res) = op.result else { return false };
                self.push_val(res);
                true
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                to,
                ..
            } if *s == v && !is_mut_ref_or_mut_ptr(types, *to) => {
                let Some(res) = op.result else { return false };
                self.push_val(res);
                true
            }
            OpKind::Aggregate { fields, .. } => {
                let Some(res) = op.result else { return false };
                if single_non_zst_field(types, self.func.values[res].ty)
                    .and_then(|(sf, _)| fields.get(sf as usize))
                    .is_some_and(|&fv| fv == v)
                {
                    self.push_val(res);
                    true
                } else {
                    false
                }
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if *base == v
                && single_non_zst_field(types, self.func.values[*base].ty)
                    .is_some_and(|(sf, _)| sf == *field) =>
            {
                let Some(res) = op.result else { return false };
                self.push_val(res);
                true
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
            } if *s == v && is_single_field_proj_path(types, self.func.values[*s].ty, path) => {
                let Some(res) = op.result else { return false };
                self.push_val(res);
                true
            }
            OpKind::CellStore { cell, v: cv } if *cv == v => self.audit_cell_store(v, *cell),
            OpKind::Drop {
                root,
                path: dp,
                glue,
            } => is_effectively_noop_drop(
                self.func,
                self.interns,
                self.facts.funcs,
                Some(self.facts.heap),
                *root,
                dp,
                glue,
            ),
            OpKind::Call { .. } => self.audit_call_op(v, bi, oi, op),
            _ => false,
        }
    }

    fn audit_cell_store(&mut self, v: ValueId, cell: CellId) -> bool {
        if !self.visited_cells.insert(cell) {
            return true;
        }
        let types = &self.interns.types;
        for cblk in &self.func.blocks {
            for cop in cblk.all_ops() {
                match &cop.kind {
                    OpKind::CellAlloc(c) if *c == cell => {}
                    OpKind::CellStore { cell: c, v: sv } if *c == cell => {
                        if *sv != v {
                            return false;
                        }
                    }
                    OpKind::CellLoad(c) if *c == cell => {
                        let Some(res) = cop.result else { return false };
                        self.push_val(res);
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
                    } if *c == cell => {
                        if !is_single_field_proj_path(types, self.func.cells[*c].ty, path) {
                            return false;
                        }
                        let Some(res) = cop.result else { return false };
                        self.push_val(res);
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
                    } if *c == cell => return false,
                    OpKind::Drop {
                        root: Root::Cell(c),
                        path: dp,
                        glue,
                    } if *c == cell
                        && !is_effectively_noop_drop(
                            self.func,
                            self.interns,
                            self.facts.funcs,
                            Some(self.facts.heap),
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
        true
    }

    fn audit_call_op(&mut self, v: ValueId, bi: RBlockId, oi: usize, op: &Op) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        let types = &self.interns.types;
        if let Some(intr) = call_host_intrinsic(op, self.interns) {
            return match intr {
                HostIntrinsic::Erase | HostIntrinsic::Read if args.as_slice() == [v] => {
                    let Some(res) = op.result else { return false };
                    self.push_val(res);
                    true
                }
                HostIntrinsic::StrictEq | HostIntrinsic::IsUndefined | HostIntrinsic::IsNull => {
                    *self.saw_sentinel_eq = true;
                    true
                }
                HostIntrinsic::SlotSet
                    if self.allow_dep_copy_for_slot.is_some()
                        && args.len() == 3
                        && args[2] == v
                        && args[0] != v =>
                {
                    let Some(dep_idx) = const_u32_val(self.func, types, &self.du.defs, args[1])
                    else {
                        return false;
                    };
                    if Some(dep_idx) == self.allow_dep_copy_for_slot {
                        return false;
                    }
                    *self.saw_sentinel_eq = true;
                    true
                }
                HostIntrinsic::BoxVal if args.as_slice() == [v] => {
                    let Some(loaded_val) = op.result else {
                        return false;
                    };
                    if self.func.values[loaded_val].ty != self.payload_ty
                        || !self.doms.dominates(self.slot_get_block, bi)
                    {
                        return false;
                    }
                    if !is_pure_box_val_op(
                        self.facts.pure_get_cloned_env(),
                        op,
                        self.interns,
                        self.payload_ty,
                        0,
                    ) {
                        return false;
                    }
                    self.hit_reads_out.push(HitReadRewrite {
                        block: bi,
                        oi,
                        raw_slot_val: self.raw_slot_val,
                        loaded_val,
                    });
                    true
                }
                HostIntrinsic::BoxRef if args.len() == 2 && args[0] == v => {
                    let Some(res_val) = op.result else {
                        return false;
                    };
                    if !self.doms.dominates(self.slot_get_block, bi) {
                        return false;
                    }
                    let eq_clos_val = args[1];
                    let Some(clos_fn) = resolve_closure_fn_name(
                        self.func.values[eq_clos_val].ty,
                        self.interns,
                        self.facts.items,
                    ) else {
                        return false;
                    };
                    if self.func.values[res_val].ty == self.payload_ty
                        && self.facts.identity_clone_fns.contains(&clos_fn)
                    {
                        self.hit_reads_out.push(HitReadRewrite {
                            block: bi,
                            oi,
                            raw_slot_val: self.raw_slot_val,
                            loaded_val: res_val,
                        });
                    } else {
                        // `MemoEvalForPartialEq` `BoxRef(prev, |p| *p == val)` rewrite to direct
                        // call on `&RawFromJs(prev)`.
                        let Some(eq_edit) = build_eq_boxref_rewrite(
                            self.func,
                            self.interns,
                            self.facts,
                            EqBoxRefSite {
                                block: bi,
                                oi,
                                prev_slot_val: self.raw_slot_val,
                                eq_clos_val,
                                payload_ty: self.payload_ty,
                                res_ty: self.func.values[res_val].ty,
                            },
                            clos_fn,
                        ) else {
                            return false;
                        };
                        self.eq_boxrefs_out.push(eq_edit);
                    }
                    true
                }
                _ => false,
            };
        }
        if matches!(semantic, CallSemantic::Ordinary) && args.as_slice() == [v] {
            let Some(loaded_val) = op.result else {
                return false;
            };
            if self.func.values[loaded_val].ty != self.payload_ty
                || !self.doms.dominates(self.slot_get_block, bi)
            {
                return false;
            }
            let RCallee::Direct { link_name, .. } = callee else {
                return false;
            };
            let Some(cs) = self.interns.str(*link_name) else {
                return false;
            };
            let cname = JsName::new(cs.to_owned());
            if !is_pure_get_cloned_fn(self.facts.pure_get_cloned_env(), &cname, self.payload_ty, 0)
            {
                return false;
            }
            self.hit_reads_out.push(HitReadRewrite {
                block: bi,
                oi,
                raw_slot_val: self.raw_slot_val,
                loaded_val,
            });
            return true;
        }
        false
    }
}

struct EqBoxRefSite {
    block: RBlockId,
    oi: usize,
    prev_slot_val: ValueId,
    eq_clos_val: ValueId,
    payload_ty: TypeId,
    res_ty: TypeId,
}

fn build_eq_boxref_rewrite(
    func: &Func,
    interns: &Interns,
    facts: &ElisionProgramFacts<'_>,
    site: EqBoxRefSite,
    eq_clos_fn: JsName,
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
    if eq_fn.sig.abi.caller_location || eq_fn.sig.result != site.res_ty {
        return None;
    }
    let clos_ty = func.values[site.eq_clos_val].ty;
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
    if *pointee != site.payload_ty {
        return None;
    }

    Some(EqBoxRefRewrite {
        block: site.block,
        oi: site.oi,
        prev_slot_val: site.prev_slot_val,
        eq_clos_val: site.eq_clos_val,
        eq_clos_fn,
        eq_item: eq_fn.item,
        env_kind,
        env_param_ty,
        ref_param_ty,
        payload_ty: site.payload_ty,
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
                            | HostIntrinsic::OpaqueToJs
                            | HostIntrinsic::OpaqueFromJs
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

type SlotAccessSite = (RBlockId, usize, ValueId);

struct PreparedSlotCandidate {
    payload_ty: TypeId,
    slot_edits: ZeroCopyFnEdits,
    ro_seeds: Vec<(JsName, ValueId, bool)>,
    ignored_box_ops: BTreeSet<(JsName, RBlockId, usize)>,
    allowed_writes: BTreeSet<(JsName, RBlockId, usize)>,
    allowed_reads: BTreeSet<(JsName, RBlockId, usize)>,
    saw_sentinel_eq: bool,
}

struct SlotPrepareInput<'a> {
    fname: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    doms: &'a Dominators,
    allow_dep_copy_for_slot: Option<usize>,
}

/// Shared local write/read audit for both standalone helper slots (Case A) and inlined constant
/// slots (Case B): verifies every `SlotSet` traces to a `BoxNew` of a single deeply-`Freeze`
/// no-drop `T`, classifies every `SlotGet` consumer, and builds the read-only audit seed set.
fn prepare_slot_elision_candidate(
    facts: &ElisionProgramFacts<'_>,
    input: &SlotPrepareInput<'_>,
    target_writes: &[SlotAccessSite],
    target_reads: &[SlotAccessSite],
) -> Option<PreparedSlotCandidate> {
    let func = input.func;
    let interns = input.interns;
    let types = &interns.types;
    let clone_ctx = CloneAnalysisCtx {
        func,
        interns,
        du: input.du,
        funcs: facts.funcs,
        heap: facts.heap,
        identity_clone_fns: &facts.identity_clone_fns,
    };

    let mut payload_ty: Option<TypeId> = None;
    let mut slot_edits = ZeroCopyFnEdits::default();
    let mut ro_seeds: Vec<(JsName, ValueId, bool)> = Vec::new();
    let mut ignored_box_ops: BTreeSet<(JsName, RBlockId, usize)> = BTreeSet::new();

    for &(bi, oi, written) in target_writes {
        let (bbi, boi, _, box_arg) = trace_slot_set_box_new(
            func,
            interns,
            input.du,
            facts.table,
            facts.funcs,
            (bi, oi),
            written,
        )?;
        let bty = func.values[box_arg].ty;
        if let Some(prev) = payload_ty {
            if prev != bty {
                return None;
            }
        } else {
            payload_ty = Some(bty);
        }
        let (source_val, dead_plan) =
            trace_miss_box_arg(&clone_ctx, input.doms, box_arg, (bbi, boi))?;
        slot_edits.box_news.push(BoxNewRewrite {
            block: bbi,
            oi: boi,
            source_val,
        });
        slot_edits.dead.extend(dead_plan);
        ro_seeds.push((input.fname.clone(), source_val, false));
        ignored_box_ops.insert((input.fname.clone(), bbi, boi));
    }

    let pty = payload_ty?;
    let needs_drop = ty_needs_effective_drop(types, facts.heap, facts.committed_rcfree, pty);
    if needs_drop
        || !is_deeply_freeze_with_rcfree(interns, facts.heap, pty, facts.committed_rcfree, 6)
    {
        return None;
    }

    let mut saw_sentinel_eq = false;
    for &(bi, _, raw_val) in target_reads {
        let ok = SlotGetConsumerClassifier {
            func,
            interns,
            du: input.du,
            doms: input.doms,
            facts,
            slot_get_block: bi,
            raw_slot_val: raw_val,
            payload_ty: pty,
            allow_dep_copy_for_slot: input.allow_dep_copy_for_slot,
            hit_reads_out: &mut slot_edits.hit_reads,
            eq_boxrefs_out: &mut slot_edits.eq_boxrefs,
            saw_sentinel_eq: &mut saw_sentinel_eq,
            visited: BTreeSet::from([raw_val]),
            visited_cells: BTreeSet::new(),
            work: vec![raw_val],
        }
        .run();
        if !ok {
            return None;
        }
    }
    if slot_edits.hit_reads.is_empty() {
        return None;
    }
    if !slot_edits.eq_boxrefs.is_empty() && is_host_handle_like(types, pty) {
        return None;
    }
    if saw_sentinel_eq
        && is_host_handle_like(types, pty)
        && !all_miss_sources_pure(func, interns, input.du, &facts.render_pure, &slot_edits)
    {
        return None;
    }
    for hr in &slot_edits.hit_reads {
        ro_seeds.push((input.fname.clone(), hr.loaded_val, false));
    }
    for eq in &slot_edits.eq_boxrefs {
        ro_seeds.push((eq.eq_clos_fn.clone(), eq.eq_ref_param_val, true));
    }
    let allowed_writes = target_writes
        .iter()
        .map(|&(bi, oi, _)| (input.fname.clone(), bi, oi))
        .collect();
    let allowed_reads = target_reads
        .iter()
        .map(|&(bi, oi, _)| (input.fname.clone(), bi, oi))
        .collect();
    Some(PreparedSlotCandidate {
        payload_ty: pty,
        slot_edits,
        ro_seeds,
        ignored_box_ops,
        allowed_writes,
        allowed_reads,
        saw_sentinel_eq,
    })
}

fn all_miss_sources_pure(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    render_pure: &BTreeSet<JsName>,
    slot_edits: &ZeroCopyFnEdits,
) -> bool {
    slot_edits
        .box_news
        .iter()
        .all(|b| is_pure_miss_value_producer(func, interns, du, render_pure, b.source_val))
}

fn fn_has_box_new_and_slot_ops(
    func: &Func,
    interns: &Interns,
    facts: &ElisionProgramFacts<'_>,
) -> bool {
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
    has_box_new && has_slot_set && has_slot_get
}

type CacheSlotOps = (
    Vec<(RBlockId, usize, ValueId, ValueId)>,
    Vec<(RBlockId, usize, ValueId, ValueId)>,
);

/// Verifies every use of `cache_aliases` is strictly a trivial alias op, noop drop, `SlotSet`, or
/// `SlotGet`, returning `(slot_set_ops, slot_get_ops)`.
fn collect_clean_cache_slot_ops(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    facts: &ElisionProgramFacts<'_>,
    cache_aliases: &BTreeSet<ValueId>,
) -> Option<CacheSlotOps> {
    let types = &interns.types;
    let mut slot_set_ops = Vec::new();
    let mut slot_get_ops = Vec::new();
    for &av in cache_aliases {
        if du.term_uses[av] {
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == av => return None,
                    RTerm::Switch { scrut, .. } if *scrut == av => return None,
                    _ => {}
                }
            }
        }
        for &(bi, oi) in &du.uses[av] {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) | OpKind::Deref(_) | OpKind::CellStore { .. } => {
                }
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
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.as_slice() == [av] => {
                    }
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3 && args[0] == av && args[2] != av =>
                    {
                        slot_set_ops.push((bi, oi, args[1], args[2]));
                    }
                    Some(HostIntrinsic::SlotGet) if args.len() == 2 && args[0] == av => {
                        let res = op.result?;
                        slot_get_ops.push((bi, oi, args[1], res));
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
    }
    (!slot_set_ops.is_empty() && !slot_get_ops.is_empty()).then_some((slot_set_ops, slot_get_ops))
}

struct StandaloneCallerAudit<'a> {
    hname: &'a JsName,
    p_cache: usize,
    p_slot: usize,
    other_slot_params: &'a BTreeSet<usize>,
    other_slot_consts: &'a BTreeSet<usize>,
    payload_is_host_handle: bool,
}

/// Audits every direct caller of a standalone helper `hname` for constant distinct slot indices,
/// private cache roots, and whole-program slot exclusivity. Returns `Some(callers_host_immutable)`.
fn audit_standalone_helper_callers(
    facts: &mut ElisionProgramFacts<'_>,
    spec: &StandaloneCallerAudit<'_>,
    cand: &mut PreparedSlotCandidate,
) -> Option<bool> {
    let callers = facts
        .direct_callers
        .get(spec.hname)
        .cloned()
        .unwrap_or_default();
    if callers.is_empty() {
        return None;
    }
    let mut callers_host_immutable = true;
    for (caller_fn, cbi, coi) in callers {
        let (Some(Ok(cf)), Some(ci)) = (
            facts.funcs.get(&caller_fn),
            facts.table.get(&caller_fn).and_then(|it| it.jir.interns()),
        ) else {
            return None;
        };
        let cdu = facts.du(&caller_fn)?.clone();
        if callers_host_immutable
            && spec.payload_is_host_handle
            && !func_never_mutates_host_objects(
                cf,
                ci,
                &cdu,
                facts.funcs,
                &facts.render_pure,
                Some(spec.hname),
            )
        {
            callers_host_immutable = false;
        }
        let OpKind::Call { args, .. } = &cf.blocks[cbi].op(coi)?.kind else {
            return None;
        };
        let (&c_arg, &s_arg) = (args.get(spec.p_cache)?, args.get(spec.p_slot)?);
        let slot_idx = const_u32_val(cf, &ci.types, &cdu.defs, s_arg)?;
        if spec.other_slot_consts.contains(&slot_idx) {
            return None;
        }
        for &op_pos in spec.other_slot_params {
            let &oa = args.get(op_pos)?;
            let oidx = const_u32_val(cf, &ci.types, &cdu.defs, oa)?;
            if oidx == slot_idx {
                return None;
            }
        }
        let origins = facts.find_private_cache_roots(&caller_fn, c_arg)?;
        for origin in &origins {
            if !facts.audit_cache_origin_slot_exclusivity(
                origin,
                slot_idx,
                &cand.allowed_writes,
                &cand.allowed_reads,
                &mut cand.saw_sentinel_eq,
            ) {
                return None;
            }
        }
    }
    Some(callers_host_immutable)
}

/// Case A: Plans zero-copy `HostBox` elision for standalone internal memo helpers
/// (`eval_slot`, `decode_cached`, etc.) parameterized by `(cache_param, slot_param)`.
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
        if params.len() < 2 || !fn_has_box_new_and_slot_ops(func, interns, facts) {
            continue;
        }
        let Some(du) = facts.du(&hname).cloned() else {
            continue;
        };
        let doms = Dominators::of(func);
        let types = &interns.types;
        let n_params = params.len();
        let param_aliases: Vec<Option<BTreeSet<ValueId>>> = params
            .iter()
            .map(|&p| collect_param_forward_aliases(func, interns, &du, p))
            .collect();

        let mut h_edits = ZeroCopyFnEdits::default();
        for p_cache in 0..n_params {
            let Some(cache_aliases) = param_aliases[p_cache].as_ref() else {
                continue;
            };
            let Some((slot_set_ops, slot_get_ops)) =
                collect_clean_cache_slot_ops(func, interns, &du, facts, cache_aliases)
            else {
                continue;
            };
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
                let writes_split_ok = slot_set_ops.iter().all(|&(bi, oi, idx_v, written)| {
                    if slot_aliases.contains(&idx_v) {
                        target_writes.push((bi, oi, written));
                        true
                    } else {
                        classify_other_idx(idx_v)
                    }
                });
                let reads_split_ok = writes_split_ok
                    && !target_writes.is_empty()
                    && slot_get_ops.iter().all(|&(bi, oi, idx_v, res)| {
                        if slot_aliases.contains(&idx_v) {
                            target_reads.push((bi, oi, res));
                            true
                        } else {
                            classify_other_idx(idx_v)
                        }
                    });
                if !reads_split_ok || target_reads.is_empty() {
                    continue;
                }

                let prep_input = SlotPrepareInput {
                    fname: &hname,
                    func,
                    interns,
                    du: &du,
                    doms: &doms,
                    allow_dep_copy_for_slot: None,
                };
                let Some(mut cand) = prepare_slot_elision_candidate(
                    facts,
                    &prep_input,
                    &target_writes,
                    &target_reads,
                ) else {
                    continue;
                };
                let payload_is_host_handle = is_host_handle_like(types, cand.payload_ty);
                let caller_spec = StandaloneCallerAudit {
                    hname: &hname,
                    p_cache,
                    p_slot,
                    other_slot_params: &other_slot_params,
                    other_slot_consts: &other_slot_consts,
                    payload_is_host_handle,
                };
                let Some(callers_host_immutable) =
                    audit_standalone_helper_callers(facts, &caller_spec, &mut cand)
                else {
                    continue;
                };
                if cand.saw_sentinel_eq
                    && payload_is_host_handle
                    && (!all_miss_sources_pure(
                        func,
                        interns,
                        &du,
                        &facts.render_pure,
                        &cand.slot_edits,
                    ) || !callers_host_immutable)
                {
                    continue;
                }
                if !are_read_only_gc_values(
                    facts.read_only_audit_env(),
                    &cand.ro_seeds,
                    &cand.ignored_box_ops,
                ) {
                    continue;
                }
                h_edits.merge_disjoint(cand.slot_edits);
            }
        }
        if !h_edits.is_empty() {
            planned.insert(hname, h_edits);
        }
    }
}

type SlotGroupKey = (Vec<CacheOrigin>, usize);

fn collect_inlined_slot_groups(
    facts: &mut ElisionProgramFacts<'_>,
    fname: &JsName,
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
) -> (
    BTreeMap<SlotGroupKey, Vec<SlotAccessSite>>,
    BTreeMap<SlotGroupKey, Vec<SlotAccessSite>>,
) {
    let types = &interns.types;
    let mut writes_by_group: BTreeMap<SlotGroupKey, Vec<SlotAccessSite>> = BTreeMap::new();
    let mut reads_by_group: BTreeMap<SlotGroupKey, Vec<SlotAccessSite>> = BTreeMap::new();
    let mut cache_val_origins: BTreeMap<ValueId, Option<Vec<CacheOrigin>>> = BTreeMap::new();

    for (bi, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.all_ops().enumerate() {
            let OpKind::Call { args, .. } = &op.kind else {
                continue;
            };
            if call_host_intrinsic(op, interns) == Some(HostIntrinsic::SlotSet) && args.len() == 3 {
                let Some(slot_idx) = const_u32_val(func, types, &du.defs, args[1]) else {
                    continue;
                };
                if trace_slot_set_box_new(
                    func,
                    interns,
                    du,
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
                            .find_private_cache_roots(fname, args[0])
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
        }
    }
    if writes_by_group.is_empty() {
        return (writes_by_group, reads_by_group);
    }

    for (bi, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.all_ops().enumerate() {
            let OpKind::Call { args, .. } = &op.kind else {
                continue;
            };
            if call_host_intrinsic(op, interns) == Some(HostIntrinsic::SlotGet) && args.len() == 2 {
                let (Some(slot_idx), Some(res)) =
                    (const_u32_val(func, types, &du.defs, args[1]), op.result)
                else {
                    continue;
                };
                let origins = cache_val_origins
                    .entry(args[0])
                    .or_insert_with(|| {
                        facts
                            .find_private_cache_roots(fname, args[0])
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
    (writes_by_group, reads_by_group)
}

/// Case B: Plans zero-copy `HostBox` elision for inlined constant-slot memo caches inside any live
/// function (components, closures capturing `&c(N)`, `KeyedCache` inner slot arrays, etc.).
pub(super) fn plan_inlined_slot_candidates(
    facts: &mut ElisionProgramFacts<'_>,
    planned: &mut BTreeMap<JsName, ZeroCopyFnEdits>,
) {
    let live_names: Vec<JsName> = facts.reachable_live.iter().cloned().collect();
    for fname in live_names {
        let (Some(Ok(func)), Some(interns)) = (
            facts.funcs.get(&fname),
            facts.table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let has_slot_set = func.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 3)
                    && call_host_intrinsic(op, interns) == Some(HostIntrinsic::SlotSet)
            })
        });
        if !has_slot_set {
            continue;
        }
        let Some(du) = facts.du(&fname).cloned() else {
            continue;
        };
        let (writes_by_group, reads_by_group) =
            collect_inlined_slot_groups(facts, &fname, func, interns, &du);
        if writes_by_group.is_empty() {
            continue;
        }

        let types = &interns.types;
        let doms = Dominators::of(func);
        let mut fn_edits = ZeroCopyFnEdits::default();

        for ((origs, slot_idx), target_writes) in writes_by_group {
            let Some(target_reads) = reads_by_group.get(&(origs.clone(), slot_idx)) else {
                continue;
            };
            if target_reads.is_empty() {
                continue;
            }
            let prep_input = SlotPrepareInput {
                fname: &fname,
                func,
                interns,
                du: &du,
                doms: &doms,
                allow_dep_copy_for_slot: Some(slot_idx),
            };
            let Some(mut cand) =
                prepare_slot_elision_candidate(facts, &prep_input, &target_writes, target_reads)
            else {
                continue;
            };
            let payload_is_host_handle = is_host_handle_like(types, cand.payload_ty);
            if cand.saw_sentinel_eq
                && payload_is_host_handle
                && !func_never_mutates_host_objects(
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

            let prev_saw = cand.saw_sentinel_eq;
            let excl_ok = origs.iter().all(|origin| {
                facts.audit_cache_origin_slot_exclusivity(
                    origin,
                    slot_idx,
                    &cand.allowed_writes,
                    &cand.allowed_reads,
                    &mut cand.saw_sentinel_eq,
                )
            });
            if !excl_ok {
                continue;
            }
            if !prev_saw
                && cand.saw_sentinel_eq
                && payload_is_host_handle
                && (!all_miss_sources_pure(
                    func,
                    interns,
                    &du,
                    &facts.render_pure,
                    &cand.slot_edits,
                ) || !func_never_mutates_host_objects(
                    func,
                    interns,
                    &du,
                    facts.funcs,
                    &facts.render_pure,
                    None,
                ))
            {
                continue;
            }
            if !are_read_only_gc_values(
                facts.read_only_audit_env(),
                &cand.ro_seeds,
                &cand.ignored_box_ops,
            ) {
                continue;
            }
            fn_edits.merge_disjoint(cand.slot_edits);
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

/// Emits a `BorrowView` of `val` (allocating a boxed local cell when `val_ty` is not already
/// indirect), returning the resulting reference `ValueId`.
fn emit_borrow_of_val(
    candidate: &mut Func,
    types: &TypeTable,
    prefix: &mut Vec<Op>,
    (val, val_ty, ref_ty): (ValueId, TypeId, TypeId),
    mutable: bool,
    origin: OriginId,
) -> ValueId {
    let ref_val = candidate.push_value(ref_ty, Carrier::Baseline, origin);
    if types.is_indirect(val_ty) {
        prefix.push(Op {
            result: Some(ref_val),
            origin,
            kind: OpKind::BorrowView {
                root: Root::Value(val),
                path: Vec::new(),
                mutable,
            },
        });
    } else {
        let cell = candidate.cells.push(CellDef {
            ty: val_ty,
            boxed: !types.is_zst(val_ty),
            preserve_identity: false,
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
            kind: OpKind::CellStore { cell, v: val },
        });
        prefix.push(Op {
            result: Some(ref_val),
            origin,
            kind: OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable,
            },
        });
    }
    ref_val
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

    let ref_prev = emit_borrow_of_val(
        candidate,
        types,
        &mut prefix,
        (unpacked, edit.payload_ty, edit.ref_param_ty),
        false,
        origin,
    );

    let mut call_args = Vec::with_capacity(2);
    match edit.env_kind {
        EqEnvArgKind::NoneFnDef => {}
        EqEnvArgKind::ByValue => call_args.push(edit.eq_clos_val),
        EqEnvArgKind::ByRef { mutable } => {
            let env_ty = edit
                .env_param_ty
                .expect("invariant: ByRef eq closure records env_param_ty");
            let clos_ty = candidate.values[edit.eq_clos_val].ty;
            let env_ref = emit_borrow_of_val(
                candidate,
                types,
                &mut prefix,
                (edit.eq_clos_val, clos_ty, env_ty),
                mutable,
                origin,
            );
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

fn intern_eq_rewrite_types(
    table: &BTreeMap<JsName, LinkItem>,
    next_interns: &mut Interns,
    eq_boxrefs: &[EqBoxRefRewrite],
) -> Option<Vec<StrId>> {
    let mut eq_link_names: Vec<StrId> = Vec::with_capacity(eq_boxrefs.len());
    for eq in eq_boxrefs {
        let eq_interns = table.get(&eq.eq_clos_fn)?.jir.interns()?;
        if !ensure_ref_ty_in_interns(next_interns, eq_interns, eq.ref_param_ty) {
            return None;
        }
        if let Some(env_ty) = eq.env_param_ty {
            if matches!(eq.env_kind, EqEnvArgKind::ByRef { .. })
                && !ensure_ref_ty_in_interns(next_interns, eq_interns, env_ty)
            {
                return None;
            }
        }
        eq_link_names.push(next_interns.intern_str(eq.eq_clos_fn.as_str()));
    }
    Some(eq_link_names)
}

fn count_ssa_uses(candidate: &Func) -> IndexVec<ValueId, u32> {
    let mut use_counts = IndexVec::from_elem(0u32, candidate.values.len());
    for blk in &candidate.blocks {
        for op in blk.all_ops() {
            op.kind.for_each_use(|v| use_counts[v] += 1);
        }
        blk.term.for_each_use(|v| use_counts[v] += 1);
    }
    use_counts
}

fn resolve_empty_goto(
    blocks: &IndexVec<RBlockId, RBlock>,
    cur: RBlockId,
    t: &BlockTarget,
) -> BlockTarget {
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
}

/// Sweeps dead clone value producers (`NativeVecAsMutPtr`, `NativeVecWithCapacity`,
/// `NativeVecAsSlice`, pure `Clone::clone`, etc.) BEFORE `dce::run_with_interns` runs, because
/// `dce` strips `op.result = None` from unused non-pure calls without deleting them.
fn sweep_dead_clone_values(candidate: &mut Func, dead_values: &BTreeSet<ValueId>) {
    if dead_values.is_empty() {
        return;
    }
    for _ in 0..12 {
        let mut changed = false;
        // 1. Fold trivial diamond `Switch`es whose every arm reaches the exact same target
        // (possibly via an empty 0-param `Goto` block) — e.g. empty `if (len > 0) {}` left after
        // deleting `copy_nonoverlapping`.
        let mut switch_folds: Vec<(RBlockId, BlockTarget)> = Vec::new();
        for (bi, blk) in candidate.blocks.iter_enumerated() {
            if let RTerm::Switch { cases, default, .. } = &blk.term {
                let d = resolve_empty_goto(&candidate.blocks, bi, default);
                if cases
                    .iter()
                    .all(|c| resolve_empty_goto(&candidate.blocks, bi, &c.target) == d)
                {
                    switch_folds.push((bi, d));
                }
            }
        }
        for (bi, tgt) in switch_folds {
            candidate.blocks[bi].term = RTerm::Goto(tgt);
            changed = true;
        }

        // 2. Count SSA uses and prune unused non-entry block parameters.
        let mut use_counts = count_ssa_uses(candidate);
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
            use_counts = count_ssa_uses(candidate);
        }

        // 3. Sweep dead values in `dead_values` and trivially pure non-trapping bridge ops
        // (`Copy`/`Move`/`Cast`/`BorrowView`/`Field`/`Aggregate`/cmp) that connect dead clone ops.
        for blk in &mut candidate.blocks {
            let before = blk.plain_ops.len();
            blk.plain_ops.retain(|op| {
                let Some(r) = op.result else { return true };
                if use_counts[r] != 0 {
                    return true;
                }
                if dead_values.contains(&r) {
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
                if inv
                    .result
                    .is_some_and(|r| dead_values.contains(&r) && use_counts[r] == 0)
                {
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

fn rewrite_zero_copy_blocks(
    candidate: &mut Func,
    types: &TypeTable,
    ids: MemoInternIds,
    edits: &ZeroCopyFnEdits,
    eq_link_names: &[StrId],
) -> Option<()> {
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
                    types,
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
                    types,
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
    Some(())
}

pub(super) fn elide_memo_host_box_clones_with_count(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
) -> (BTreeSet<JsName>, u32) {
    let empty = BTreeSet::new();
    elide_memo_host_box_clones_with_count_and_rcfree(table, funcs, live, items, heap, &empty)
}

pub(super) fn elide_memo_host_box_clones_with_count_and_rcfree(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
) -> (BTreeSet<JsName>, u32) {
    elide_memo_host_box_clones_with_count_and_rcfree_and_graph(
        table,
        funcs,
        live,
        items,
        heap,
        committed_rcfree,
        None,
    )
}

pub(super) fn elide_memo_host_box_clones_with_count_and_rcfree_and_graph(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    shared_graph: Option<&callgraph::Callgraph>,
) -> (BTreeSet<JsName>, u32) {
    elide_memo_host_box_clones_with_count_rcfree_graph_and_cache(
        table,
        funcs,
        live,
        items,
        heap,
        committed_rcfree,
        shared_graph,
        None,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "zero-copy memo clone elision threads tables, rcfree set, callgraph, and optional daemon cache"
)]
pub(super) fn elide_memo_host_box_clones_with_count_rcfree_graph_and_cache(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    shared_graph: Option<&callgraph::Callgraph>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> (BTreeSet<JsName>, u32) {
    let mut planned: BTreeMap<JsName, ZeroCopyFnEdits> = BTreeMap::new();
    {
        let mut facts = ElisionProgramFacts::build(
            table,
            funcs,
            live,
            items,
            heap,
            committed_rcfree,
            shared_graph,
            ram_cache,
            digests,
        );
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
        let Some(eq_link_names) =
            intern_eq_rewrite_types(table, &mut next_interns, &edits.eq_boxrefs)
        else {
            continue;
        };
        let Some(Ok(func)) = funcs.get_mut(&fname) else {
            continue;
        };

        let outcome = try_rewrite_func_with_interns(func, &next_interns, |candidate| {
            rewrite_zero_copy_blocks(candidate, &next_interns.types, ids, &edits, &eq_link_names)?;
            sweep_dead_clone_values(candidate, &edits.dead.dead_values);
            let mut witnesses = Vec::new();
            let dce_opts = crate::opt::dce::Options::default();
            crate::opt::dce::run_with_interns(
                candidate,
                &next_interns.types,
                &next_interns,
                &dce_opts,
                &mut witnesses,
            );
            Some((
                (),
                Evidence::closed_or_structural(
                    witnesses,
                    "React zero-copy HostBox rewrite with dead-op DCE produced no fold witnesses",
                ),
            ))
        });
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
