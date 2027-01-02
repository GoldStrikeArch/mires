//! Direct ref-copy elision, 2-step ZST-erasure detection, and WeakMap ADT marking helpers.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, Proj, RBlockId, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{CastKind, ConstTree, DefinitionId, DropGlue};
use mires_object::jir::types::{AdtKind, PointerForm, TypeId, TypeKind, TypeTable};

use crate::analysis::intrinsic::IntrinsicId;
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;
use crate::plan::soa_vec::SoaPlan;

use super::zst_key_of;
use crate::analysis::heap::ZstKey;

/// Returns the set of `OpKind::Cast`/`OpKind::RawView` result `ValueId`s (from `&T`/`&mut T` to
/// `*const T`/`*mut T` with the exact same non-union indirect non-array non-DST pointee `T`) whose
/// every use in `func` only reads/writes the object in place (`copy`/`copy_nonoverlapping` with
/// count 1 as `src`, `typed_swap_nonoverlapping`, `read_via_copy`, `Deref`, or `StoreThrough`),
/// respecting selected [`PodFlatPlan`] flat byte structs/tuples.
///
/// Under Tier A without non-RC raw allocs, those pointers can stay as the bare reference without
/// calling `__rt.box(o)` (avoiding `_boxes` WeakMap tracking for `T` across the entire program).
pub fn direct_ref_copy_one_casts_with_pod_flat(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&PodFlatPlan>,
) -> BTreeSet<ValueId> {
    direct_ref_copy_one_casts_with_plans(func, table, interns, pod_flat, None)
}

/// Variant of [`direct_ref_copy_one_casts_with_pod_flat`] that also excludes pointees committed
/// to [`SoaVecPlan`] (whose element views live in SoA column slots rather than bare JS objects).
pub fn direct_ref_copy_one_casts_with_plans(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&PodFlatPlan>,
    soa_vec: Option<&SoaPlan>,
) -> BTreeSet<ValueId> {
    let has_candidate = func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            op.result.is_some()
                && (matches!(
                    &op.kind,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                        ..
                    }
                ) || matches!(
                    &op.kind,
                    OpKind::RawView {
                        root: Root::Value(_),
                        path,
                        ..
                    } if matches!(path.as_slice(), [Proj::Deref])
                ))
        })
    });
    if !has_candidate {
        return BTreeSet::new();
    }
    let n = func.values.len();
    let mut defs: IndexVec<ValueId, Option<&OpKind>> = IndexVec::from_elem(None, n);
    let mut bad_uses: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n);
    let mut good_uses: IndexVec<ValueId, u32> = IndexVec::from_elem(0, n);
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                defs[res] = Some(&op.kind);
            }
        }
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            record_direct_ref_copy_op_uses(op, &defs, interns, &mut good_uses, &mut bad_uses);
        }
        block.term.for_each_use(|u| {
            bad_uses[u] = true;
        });
    }

    let mut out = BTreeSet::new();
    for (cand, &count) in good_uses.iter_enumerated() {
        if count > 0
            && !bad_uses[cand]
            && is_eligible_direct_ref_copy_cast(func, table, pod_flat, soa_vec, cand, defs[cand])
        {
            out.insert(cand);
        }
    }
    out
}

fn record_direct_ref_copy_op_uses(
    op: &Op,
    defs: &IndexVec<ValueId, Option<&OpKind>>,
    interns: &Interns,
    good_uses: &mut IndexVec<ValueId, u32>,
    bad_uses: &mut IndexVec<ValueId, bool>,
) {
    match &op.kind {
        OpKind::Deref(ptr) => {
            good_uses[*ptr] += 1;
        }
        OpKind::StoreThrough { ptr, v } => {
            good_uses[*ptr] += 1;
            bad_uses[*v] = true;
        }
        OpKind::Intrinsic { name, args, .. } => {
            match IntrinsicId::from_interns(interns, *name) {
                IntrinsicId::CopyNonOverlapping | IntrinsicId::Copy => {
                    let count_is_one = args.len() >= 3
                        && matches!(
                            defs[args[2]],
                            Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                        );
                    if count_is_one {
                        good_uses[args[0]] += 1;
                        for &other in &args[1..] {
                            bad_uses[other] = true;
                        }
                    } else {
                        for &u in args {
                            bad_uses[u] = true;
                        }
                    }
                }
                IntrinsicId::TypedSwapNonOverlapping => {
                    if args.len() >= 2 {
                        good_uses[args[0]] += 1;
                        good_uses[args[1]] += 1;
                        for &other in &args[2..] {
                            bad_uses[other] = true;
                        }
                    } else {
                        for &u in args {
                            bad_uses[u] = true;
                        }
                    }
                }
                IntrinsicId::ReadViaCopy => {
                    if !args.is_empty() {
                        good_uses[args[0]] += 1;
                        for &other in &args[1..] {
                            bad_uses[other] = true;
                        }
                    }
                }
                // Fail closed: any other intrinsic may inspect pointer identity, address,
                // or slot layout and disqualifies direct ref-copy elision.
                IntrinsicId::PtrOffsetFrom
                | IntrinsicId::PtrOffsetFromUnsigned
                | IntrinsicId::SubPtr
                | IntrinsicId::Transmute
                | IntrinsicId::TransmuteUnchecked
                | IntrinsicId::PtrGuaranteedCmp
                | IntrinsicId::PtrMetadata
                | IntrinsicId::PtrMask
                | IntrinsicId::AggregateRawPtr
                | IntrinsicId::SliceGetUnchecked
                | IntrinsicId::WriteBytes
                | IntrinsicId::WriteViaMove
                | IntrinsicId::VolatileLoad
                | IntrinsicId::VolatileStore
                | IntrinsicId::VolatileMemOp
                | IntrinsicId::NontemporalStore
                | IntrinsicId::AtomicLoad
                | IntrinsicId::AtomicStore
                | IntrinsicId::AtomicRmw(_)
                | IntrinsicId::AtomicCmpXchg { .. }
                | IntrinsicId::AtomicFence
                | IntrinsicId::AtomicSingleThreadFence
                | IntrinsicId::AtomicOther
                | IntrinsicId::CallerLocation
                | IntrinsicId::ColdPath
                | IntrinsicId::Prefetch
                | IntrinsicId::RustcPeek
                | IntrinsicId::Breakpoint
                | IntrinsicId::AssertInhabited
                | IntrinsicId::AssertZeroValid
                | IntrinsicId::AssertMemUninitializedValid
                | IntrinsicId::Assume
                | IntrinsicId::Likely
                | IntrinsicId::Unlikely
                | IntrinsicId::BlackBox
                | IntrinsicId::Forget
                | IntrinsicId::SelectUnpredictable
                | IntrinsicId::IsValStaticallyKnown
                | IntrinsicId::UbChecks
                | IntrinsicId::ContractChecks
                | IntrinsicId::OverflowChecks
                | IntrinsicId::CatchUnwind
                | IntrinsicId::ConstEvalSelect
                | IntrinsicId::Abort
                | IntrinsicId::Unreachable
                | IntrinsicId::SizeOf
                | IntrinsicId::AlignOf
                | IntrinsicId::PrefAlignOf
                | IntrinsicId::SizeOfVal
                | IntrinsicId::AlignOfVal
                | IntrinsicId::MinAlignOfVal
                | IntrinsicId::VtableSize
                | IntrinsicId::VtableAlign
                | IntrinsicId::NeedsDrop
                | IntrinsicId::TypeId
                | IntrinsicId::TypeIdEq
                | IntrinsicId::TypeName
                | IntrinsicId::ArithOffset
                | IntrinsicId::Offset
                | IntrinsicId::ExactDiv
                | IntrinsicId::ThreeWayCompare
                | IntrinsicId::CarryingMulAdd
                | IntrinsicId::UncheckedArith(_)
                | IntrinsicId::WrappingArith(_)
                | IntrinsicId::SaturatingArith(_)
                | IntrinsicId::OverflowingArith(_)
                | IntrinsicId::BitOp(_)
                | IntrinsicId::FloatOp(_)
                | IntrinsicId::CompareBytes
                | IntrinsicId::RawEq
                | IntrinsicId::DiscriminantValue
                | IntrinsicId::VariantCount
                | IntrinsicId::Unknown => {
                    op.kind.for_each_use(|u| {
                        bad_uses[u] = true;
                    });
                }
            }
        }
        OpKind::Drop { glue, .. } => {
            if !matches!(glue, DropGlue::None) {
                op.kind.for_each_use(|u| {
                    bad_uses[u] = true;
                });
            }
        }
        // Fail closed: any other op using the raw pointer disqualifies direct ref-copy.
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Call { .. }
        | OpKind::Host { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => {
            op.kind.for_each_use(|u| {
                bad_uses[u] = true;
            });
        }
    }
}

fn is_eligible_direct_ref_copy_cast(
    func: &Func,
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    soa_vec: Option<&SoaPlan>,
    cand: ValueId,
    def: Option<&OpKind>,
) -> bool {
    let (ref_val, from_ty, to_ty) = if let Some(OpKind::Cast {
        kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
        v,
        from,
        to,
    }) = def
    {
        (*v, *from, *to)
    } else if let Some(OpKind::RawView {
        root: Root::Value(v),
        path,
        ..
    }) = def
    {
        if !matches!(path.as_slice(), [Proj::Deref]) {
            return false;
        }
        let (Some(from), Some(to)) = (func.ty(*v), func.ty(cand)) else {
            return false;
        };
        (*v, from, to)
    } else {
        return false;
    };
    if func
        .values
        .get(cand)
        .is_none_or(|d| d.carrier != Carrier::Baseline)
        || func
            .values
            .get(ref_val)
            .is_none_or(|d| d.carrier != Carrier::Baseline)
    {
        return false;
    }
    let (Some(from_pt), Some(to_pt)) = (
        value::pointee_of(table, from_ty),
        value::pointee_of(table, to_ty),
    ) else {
        return false;
    };
    if value::is_raw(table, from_ty)
        || !value::is_raw(table, to_ty)
        || table.pointer_form(from_ty) != Some(PointerForm::Thin)
    {
        return false;
    }
    if table
        .get(from_pt)
        .is_none_or(|d| d.js.crosses_transparent_union)
        || table
            .get(to_pt)
            .is_none_or(|d| d.js.crosses_transparent_union)
    {
        return false;
    }
    let peeled = table.peeled(from_pt);
    !(peeled != table.peeled(to_pt)
        || !table.is_indirect(peeled)
        || !value::is_slot_pointee(table, peeled)
        || table.unsized_tail(peeled).is_some()
        || value::is_str(table, peeled)
        || matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(
                TypeKind::Array { .. }
                    | TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    }
            )
        )
        || pod_flat.is_some_and(|pf| pf.contains(table, peeled))
        || soa_vec.is_some_and(|sv| {
            sv.get(table, peeled).is_some() || sv.contains_sub_agg(table, peeled)
        }))
}

#[derive(Default)]
pub(super) struct DirectRefZstErasure {
    /// Indirect `&T -> *const/mut T` casts/RawViews whose single use feeds a `*const/mut ZST`
    /// erasure, mapped to the target ZST key.
    pub(super) ref_casts: BTreeMap<ValueId, ZstKey>,
    /// Inputs to indirect `*const/mut T -> *const/mut ZST` casts proven to come exclusively from
    /// a local `&T`.
    pub(super) erased_inputs: BTreeSet<ValueId>,
    /// Direct sized `&T -> *const/mut T` casts/RawViews (e.g. `&&T`, `&usize`, `&&str` in
    /// `core::fmt::rt::Argument::new_display`) whose single use feeds a `*const/mut ZST` erasure.
    /// Kept separate from `ref_casts` so ONLY verified `ArgumentType::Placeholder` sinks skip
    /// direct-slot observation while escaping direct erasures remain fail-closed.
    pub(super) direct_ref_casts: BTreeMap<ValueId, ZstKey>,
    /// Inputs to direct sized `*const/mut T -> *const/mut ZST` casts proven to come exclusively
    /// from a local `&T`.
    pub(super) direct_erased_inputs: BTreeSet<ValueId>,
}

/// Identifies 2-step `&T -> *const/mut T -> *const/mut ZST` chains (e.g.
/// `NonNull::from(&x).cast::<Opaque>()` in `core::fmt::rt::Argument::new_display`) where the
/// intermediate raw pointer has a single use consumed exclusively by ZST type-erasure.
pub(super) fn direct_ref_zst_erasure_casts(func: &Func, table: &TypeTable) -> DirectRefZstErasure {
    let is_ref_to_same_raw = |op: &mires_jir_ssa::repr::Op| -> Option<(ValueId, TypeId, bool)> {
        let res = op.result?;
        let (from_ty, to_ty) = if let OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
            from,
            to,
            ..
        } = &op.kind
        {
            (*from, *to)
        } else if let OpKind::RawView {
            root: Root::Value(v),
            path,
            ..
        } = &op.kind
        {
            if !matches!(path.as_slice(), [Proj::Deref]) {
                return None;
            }
            (func.ty(*v)?, func.ty(res)?)
        } else {
            return None;
        };
        if value::is_raw(table, from_ty) || !value::is_raw(table, to_ty) {
            return None;
        }
        let from_pt = value::pointee_of(table, from_ty)?;
        let to_pt = value::pointee_of(table, to_ty)?;
        let peeled = table.peeled(from_pt);
        if peeled != table.peeled(to_pt)
            || !value::is_slot_pointee(table, peeled)
            || table.unsized_tail(peeled).is_some()
        {
            return None;
        }
        Some((res, peeled, table.is_indirect(peeled)))
    };

    let mut starts: Vec<(ValueId, TypeId, bool)> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(triple) = is_ref_to_same_raw(op) {
                starts.push(triple);
            }
        }
    }
    if starts.is_empty() {
        return DirectRefZstErasure::default();
    }

    let n = func.values.len();
    let mut use_counts = vec![0u32; n];
    let mut single_consumer: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut term_used = vec![false; n];
    for (bi, block) in func.blocks.iter().enumerate() {
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|u| {
                let idx = u.0 as usize;
                if idx < n {
                    use_counts[idx] = use_counts[idx].saturating_add(1);
                    single_consumer[idx] = if use_counts[idx] == 1 {
                        Some((bi, oi))
                    } else {
                        None
                    };
                }
            });
        }
        block.term.for_each_use(|u| {
            let idx = u.0 as usize;
            if idx < n {
                use_counts[idx] = use_counts[idx].saturating_add(1);
                term_used[idx] = true;
                single_consumer[idx] = None;
            }
        });
    }

    let mut out = DirectRefZstErasure::default();
    for (start, peeled, is_indirect) in starts {
        let mut cur = start;
        for _ in 0..16 {
            let idx = cur.0 as usize;
            if use_counts[idx] != 1 || term_used[idx] {
                break;
            }
            let Some((bi, oi)) = single_consumer[idx] else {
                break;
            };
            let Some(consumer) = func.blocks[RBlockId(bi as u32)].all_ops().nth(oi) else {
                break;
            };
            match &consumer.kind {
                OpKind::Cast { kind, v, from, to } => {
                    if !matches!(
                        kind,
                        CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Transmute
                            | CastKind::Subtype
                    ) || *v != cur
                    {
                        break;
                    }
                    let Some(to_pt) = value::pointee_of(table, *to) else {
                        break;
                    };
                    if value::is_raw(table, *to) && table.is_zst(to_pt) {
                        let zkey = zst_key_of(table, to_pt);
                        if is_indirect {
                            out.ref_casts.insert(start, zkey);
                            out.erased_inputs.insert(cur);
                        } else {
                            out.direct_ref_casts.insert(start, zkey);
                            out.direct_erased_inputs.insert(cur);
                        }
                        break;
                    }
                    if value::is_raw(table, *from)
                        && value::is_raw(table, *to)
                        && value::pointee_of(table, *from)
                            .is_some_and(|fp| table.peeled(fp) == peeled)
                        && table.peeled(to_pt) == peeled
                    {
                        if let Some(next) = consumer.result {
                            cur = next;
                            continue;
                        }
                    }
                    break;
                }
                OpKind::Copy(v) | OpKind::Move(v) => {
                    if *v == cur {
                        if let Some(next) = consumer.result {
                            cur = next;
                            continue;
                        }
                    }
                    break;
                }
                OpKind::Aggregate { fields, .. } => {
                    if fields.as_slice() == [cur] {
                        if let Some(next) = consumer.result {
                            if func
                                .ty(next)
                                .and_then(|t| value::pointee_of(table, t))
                                .is_some_and(|pt| table.peeled(pt) == peeled)
                            {
                                cur = next;
                                continue;
                            }
                        }
                    }
                    break;
                }
                OpKind::Field { base, field, .. } => {
                    if *base == cur && *field == 0 {
                        if let Some(next) = consumer.result {
                            if func
                                .ty(next)
                                .and_then(|t| value::pointee_of(table, t))
                                .is_some_and(|pt| table.peeled(pt) == peeled)
                            {
                                cur = next;
                                continue;
                            }
                        }
                    }
                    break;
                }
                // Any other consumer stops the single-use ZST-erasure chain (fail closed).
                OpKind::Const(_)
                | OpKind::Repeat { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => break,
            }
        }
    }
    out
}

pub(super) fn mark_weakmap_adt(table: &TypeTable, ty: TypeId, out: &mut BTreeSet<DefinitionId>) {
    let peeled = table.peeled(ty);
    if let Some(TypeKind::Adt { def, .. }) = table.get(peeled).map(|d| &d.kind) {
        out.insert(*def);
    }
}

pub(super) fn mark_if_non_plain_struct(
    table: &TypeTable,
    ty: TypeId,
    out: &mut BTreeSet<DefinitionId>,
) {
    let peeled = table.peeled(ty);
    if let Some(TypeKind::Adt { def, kind, .. }) = table.get(peeled).map(|d| &d.kind) {
        if !matches!(kind, AdtKind::Struct { .. }) || table.unsized_tail(peeled).is_some() {
            out.insert(*def);
        }
    }
}

pub(super) fn for_each_adt_field(
    kind: &AdtKind,
    mut f: impl FnMut(&mires_object::jir::types::FieldDescriptor),
) {
    match kind {
        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
            for field in fields {
                f(field);
            }
        }
        AdtKind::Enum { variants, .. } => {
            for variant in variants {
                for field in &variant.fields {
                    f(field);
                }
            }
        }
        AdtKind::Opaque => {}
    }
}

pub(super) fn mark_adt_ptr_fields_for_transmute(
    table: &TypeTable,
    ty: TypeId,
    needs_weakmap_box: &mut BTreeSet<DefinitionId>,
    observed_zst_ptrs: &mut BTreeSet<ZstKey>,
) {
    if let Some(TypeKind::Adt { kind, .. }) = table.get(table.peeled(ty)).map(|d| &d.kind) {
        for_each_adt_field(kind, |field| {
            if let Some(pt) = value::pointee_of(table, field.ty) {
                mark_weakmap_adt(table, pt, needs_weakmap_box);
                if table.is_zst(pt) {
                    observed_zst_ptrs.insert(zst_key_of(table, pt));
                }
            }
        });
    }
}

/// If a raw ZST pointer `v` is defined locally within `func` by casting a concrete non-ZST,
/// non-`dyn` pointer/reference (e.g. `*const ArcInner<str> as *const ()` inside `Arc::drop`),
/// returns that concrete pointee type `T`. Such a pointer cannot hold an unrelated erased
/// `&S as *const ()` from another function unless `*const () -> *const T` exists (which itself
/// marks `()` as observed).
pub(super) fn local_non_zst_ptr_origin(
    table: &TypeTable,
    defs: &[Option<&OpKind>],
    mut v: ValueId,
) -> Option<TypeId> {
    let mut seen = BTreeSet::new();
    for _ in 0..8 {
        if !seen.insert(v) {
            return None;
        }
        let op = defs.get(v.0 as usize).copied().flatten()?;
        match op {
            OpKind::Copy(u) | OpKind::Move(u) => v = *u,
            OpKind::Aggregate { fields, .. } => {
                if fields.len() == 1 {
                    v = fields[0];
                } else {
                    return None;
                }
            }
            OpKind::Field { base, field, .. } => {
                if *field == 0 {
                    v = *base;
                } else {
                    return None;
                }
            }
            OpKind::Cast {
                kind, v: src, from, ..
            } => {
                if !matches!(
                    kind,
                    CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
                ) {
                    return None;
                }
                let fp = value::pointee_of(table, *from)?;
                if table.is_zst(fp) {
                    v = *src;
                } else if matches!(
                    table.get(table.peeled(fp)).map(|d| &d.kind),
                    Some(TypeKind::Dynamic { .. })
                ) {
                    return None;
                } else {
                    return Some(fp);
                }
            }
            // Any other defining op cannot establish a local non-ZST concrete pointee origin.
            OpKind::Const(_)
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return None,
        }
    }
    None
}
