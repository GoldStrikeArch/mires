//! Core pointer cast matrix: ZST erasure, slice/array/scalar pointer casts, byte-pointer
//! unscaling, and identity-free `raw_array_to_ref` lowering.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr::{self, BUF, OFF, PTR};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference, ItemId, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, EnumRepr, EnumTagLayout, FieldKey, FloatWidth, IntRepr, IntWidth, TypeId, TypeKind,
    TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::value::{self, is_slot_pointee, size_of, CLONE_PARAM};
use super::super::{shim_call, JsCx, Res};
use super::cast_aggregate::{
    has_distinct_indirect_field_shape, has_distinct_indirect_field_shape_at,
    is_distinct_homogeneous_bytes_pair, is_distinct_homogeneous_elems_pair,
};
use super::offset::{extract_window_ptr_add, extract_window_slot};
use super::read_write::is_typed_array_of;
use super::use_index::{
    classify_raw_view_after_deref, collect_local_zst_adt_field_sinks, is_single_element_intrinsic,
    is_single_non_zst_wrapper_aggregate, is_thin_sized_pointee, zst_raw_pointee, OpLoc,
    PtrUseIndex, PtrUseSite, PtrUseSiteWithLoc, RawViewDerefStep,
};
use super::{
    offset_plus, prop_access, sequenced, sequenced_vec, unwrap_offset_cond, unwrap_rt_box,
    FatSliceExpr, RawPtrExpr, ScaledSlotExpr, SlotExpr, WindowSlotExpr,
};

/// The depth at which a cast stops peeling and reports (`ptr.rs::CAST_DEPTH`).
pub(super) const CAST_DEPTH: u32 = 16;

/// Whole-program ZST-erasure facts computed across all reachable JIR functions.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ErasedCastFacts {
    /// Peeled non-ZST target pointee types cast out of ZST pointers (`*const/mut Z -> *const/mut T`).
    pub erased_cast_targets: BTreeSet<TypeId>,
    /// Peeled ZST pointee types `Z` proven never to perform pointer arithmetic, slice
    /// construction, address exposure, comparison, or unsafe un-erasure across the program.
    pub non_arith_zst_erasers: BTreeSet<TypeId>,
    /// ADT field slots `(peeled_adt_ty, variant, ptr_field_idx)` of ZST-pointer type proven across
    /// all live JIR functions to carry single-element erased pointers paired exclusively with
    /// verified transmuted `FnDef`s.
    pub safe_erased_adt_fields: BTreeSet<AdtFieldKey>,
    /// Per-callee safe `(adt_field_key, callee_item)` pairs where `adt_field_key` passed Stage 2
    /// whole-program pairing verification and `callee_item` independently passed Stage 3 + Stage 4
    /// single-element verification.
    pub(crate) safe_erased_adt_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    /// Stage-2-verified paired `fn_fidx` for every `AdtFieldKey` appearing in
    /// `safe_erased_adt_callees`, ensuring construction sites inspect ONLY the proven paired
    /// function-pointer field.
    pub(crate) adt_key_fn_fidx: BTreeMap<AdtFieldKey, u32>,
}

impl ErasedCastFacts {
    #[inline]
    pub(crate) fn has_safe_erased_adts(&self) -> bool {
        !self.safe_erased_adt_fields.is_empty() || !self.safe_erased_adt_callees.is_empty()
    }

    #[inline]
    pub(crate) fn is_safe_adt_field_for_callee(
        &self,
        key: AdtFieldKey,
        callee: Option<ItemId>,
    ) -> bool {
        self.safe_erased_adt_fields.contains(&key)
            || callee.is_some_and(|id| self.safe_erased_adt_callees.contains(&(key, id)))
    }
}

/// Identifies a single ZST-pointer field slot `(peeled_adt_ty, variant, ptr_field_idx)`.
pub(crate) type AdtFieldKey = (TypeId, u32, u32);

/// A local `OpKind::Aggregate` sink for a ZST-erased pointer: `(key, paired_concrete_callee)`.
pub(super) type AdtFieldSink = (AdtFieldKey, Option<ItemId>);

fn record_erased_cast_target_pair(
    table: &TypeTable,
    from_ty: TypeId,
    to_ty: TypeId,
    targets: &mut BTreeSet<TypeId>,
) {
    let (Some(from_pt), Some(to_pt)) = (
        value::pointee_of(table, from_ty),
        value::pointee_of(table, to_ty),
    ) else {
        return;
    };
    if !table.is_zst(from_pt) || table.is_zst(to_pt) {
        return;
    }
    let peeled_to = table.peeled(to_pt);
    targets.insert(peeled_to);
    if let Some(TypeKind::Slice(elem)) = value::kind(table, peeled_to) {
        let peeled_elem = table.peeled(*elem);
        if !table.is_zst(peeled_elem) {
            targets.insert(peeled_elem);
        }
    }
}

fn collect_erased_cast_target_op(
    table: &TypeTable,
    func: &Func,
    op: &Op,
    targets: &mut BTreeSet<TypeId>,
) {
    match &op.kind {
        OpKind::Cast { from, to, .. } => record_erased_cast_target_pair(table, *from, *to, targets),
        OpKind::Intrinsic { args, .. } => {
            if let (Some(&first_arg), Some(res)) = (args.first(), op.result) {
                if let (Some(from_ty), Some(to_ty)) = (func.ty(first_arg), func.ty(res)) {
                    record_erased_cast_target_pair(table, from_ty, to_ty, targets);
                }
            }
        }
        OpKind::Aggregate { ty, fields, .. }
            if matches!(
                value::kind(table, table.peeled(*ty)),
                Some(TypeKind::RawPointer { .. })
            ) =>
        {
            if let Some(&first) = fields.first() {
                if let Some(from_ty) = func.ty(first) {
                    record_erased_cast_target_pair(table, from_ty, *ty, targets);
                }
            }
        }
        _ => {}
    }
}

fn collect_erased_cast_targets_in_func(
    table: &TypeTable,
    func: &Func,
    targets: &mut BTreeSet<TypeId>,
) {
    for block in &func.blocks {
        for op in block.all_ops() {
            collect_erased_cast_target_op(table, func, op, targets);
        }
    }
}

/// Collects peeled non-ZST target pointee types of all ZST-to-non-ZST pointer casts across
/// `funcs` (`*const/mut () -> *const/mut T` via `Cast`, single-arg `Intrinsic` transmute,
/// `aggregate_raw_ptr`, or `RawPointer` `Aggregate`).
///
/// Passed into `LowerEnv::erased_cast_info` so `__rt.note_prefix` is emitted only when at least
/// one strict offset-0 prefix field type of the erased aggregate is recovered somewhere in the
/// program.
#[cfg(test)]
pub(crate) fn compute_erased_cast_targets<'a>(
    table: &TypeTable,
    funcs: impl Iterator<Item = &'a Func>,
) -> BTreeSet<TypeId> {
    let mut targets = BTreeSet::new();
    for func in funcs {
        collect_erased_cast_targets_in_func(table, func, &mut targets);
    }
    targets
}

enum RefRawUseOutcome {
    SingleElementOrZst(Vec<(TypeId, Option<ValueId>)>),
    ArithmeticOrEscape,
}

fn analyze_ref_raw_uses(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    index: &PtrUseIndex,
    seed: ValueId,
    seed_pt: TypeId,
) -> RefRawUseOutcome {
    let mut queue = vec![seed];
    let mut seen = BTreeSet::new();
    let mut zst_erasures = Vec::new();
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
                PtrUseSite::Escape => return RefRawUseOutcome::ArithmeticOrEscape,
                PtrUseSite::Op(op) => match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        let Some(r) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == cur => {
                        let Some(r) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur => {
                        let Some(cur_pt) = cur_pointee else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        let peeled_to = table.peeled(*to);
                        if let Some(z) = zst_raw_pointee(table, peeled_to) {
                            zst_erasures.push((z, op.result));
                            continue;
                        }
                        if !matches!(
                            value::kind(table, peeled_to),
                            Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
                        ) {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        }
                        let Some(to_pt_raw) = value::pointee_of(table, peeled_to) else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        if table.crosses_transparent_union(to_pt_raw)
                            || !is_thin_sized_pointee(table, to_pt_raw)
                            || table.peeled(to_pt_raw) != cur_pt
                        {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        }
                        let Some(r) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        queue.push(r);
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } if is_single_non_zst_wrapper_aggregate(
                        table,
                        func,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    ) =>
                    {
                        let Some(r) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        queue.push(r);
                    }
                    OpKind::Field { base, .. } if *base == cur => {
                        let Some(r) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        if func.ty(r).is_some_and(|ty| !table.is_zst(ty)) {
                            queue.push(r);
                        }
                    }
                    OpKind::Deref(p) if *p == cur => {}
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
                                zst_erasures.push((z, op.result));
                                continue;
                            }
                        }
                        return RefRawUseOutcome::ArithmeticOrEscape;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == cur && path.as_slice() == [Proj::Deref] => {
                        let Some(res) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        queue.push(res);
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
                        let start_pt = func
                            .ty(cur)
                            .and_then(|ty| value::pointee_of(table, ty))
                            .unwrap_or(seed_pt);
                        if classify_raw_view_after_deref(table, start_pt, &path[1..])
                            == RawViewDerefStep::TransparentOnly
                        {
                            let Some(res) = op.result else {
                                return RefRawUseOutcome::ArithmeticOrEscape;
                            };
                            queue.push(res);
                        } else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => return RefRawUseOutcome::ArithmeticOrEscape,
                },
            }
        }
    }
    RefRawUseOutcome::SingleElementOrZst(zst_erasures)
}

#[expect(
    clippy::too_many_arguments,
    reason = "records fn-ptr transmute facts directly into Pass B accumulator sets"
)]
fn check_fn_ptr_transmute(
    table: &TypeTable,
    interns: &Interns,
    from_ty: TypeId,
    to_ty: TypeId,
    candidate_zsts: &mut BTreeSet<TypeId>,
    disqualified_zsts: &mut BTreeSet<TypeId>,
    ref_to_zst_deps: &mut BTreeMap<TypeId, BTreeSet<TypeId>>,
    ref_to_arith_raw_types: &mut BTreeSet<TypeId>,
) {
    let (Some(TypeKind::FnPtr { sig: from_sig_id }), Some(TypeKind::FnPtr { sig: to_sig_id })) = (
        value::kind(table, table.peeled(from_ty)),
        value::kind(table, table.peeled(to_ty)),
    ) else {
        return;
    };
    let (Some(from_sig), Some(to_sig)) = (interns.sig(*from_sig_id), interns.sig(*to_sig_id))
    else {
        return;
    };
    let disqualify_all_zsts = |sig: &mires_object::jir::types::SigDescriptor,
                               out: &mut BTreeSet<TypeId>| {
        for &ty in &sig.inputs {
            if let Some(z) = zst_raw_pointee(table, ty) {
                out.insert(z);
            }
        }
        if let Some(z) = zst_raw_pointee(table, sig.output) {
            out.insert(z);
        }
    };
    if from_sig.inputs.len() != to_sig.inputs.len() {
        disqualify_all_zsts(from_sig, disqualified_zsts);
        disqualify_all_zsts(to_sig, disqualified_zsts);
        for &to_arg in &to_sig.inputs {
            if let Some(TypeKind::Reference { pointee: t, .. }) =
                value::kind(table, table.peeled(to_arg))
            {
                let pt = table.peeled(*t);
                if !table.is_zst(pt) {
                    ref_to_arith_raw_types.insert(pt);
                }
            }
        }
        return;
    }
    if table.peeled(from_sig.output) != table.peeled(to_sig.output) {
        if let Some(z) = zst_raw_pointee(table, from_sig.output) {
            disqualified_zsts.insert(z);
        }
        if let Some(z) = zst_raw_pointee(table, to_sig.output) {
            disqualified_zsts.insert(z);
        }
    }
    for (&from_arg, &to_arg) in from_sig.inputs.iter().zip(to_sig.inputs.iter()) {
        if table.peeled(from_arg) == table.peeled(to_arg) {
            continue;
        }
        // A transmute producing `fn(..., &T, ...)` from a different parameter type could smuggle
        // raw/erased pointer operations into a `&T` function pointer.
        if let Some(TypeKind::Reference { pointee: t, .. }) =
            value::kind(table, table.peeled(to_arg))
        {
            let pt = table.peeled(*t);
            if !table.is_zst(pt) {
                ref_to_arith_raw_types.insert(pt);
            }
        }
        if let Some(z) = zst_raw_pointee(table, from_arg) {
            disqualified_zsts.insert(z);
        }
        if let Some(z) = zst_raw_pointee(table, to_arg) {
            if let Some(TypeKind::Reference { pointee: t, .. }) =
                value::kind(table, table.peeled(from_arg))
            {
                if is_thin_sized_pointee(table, *t) && !table.crosses_transparent_union(*t) {
                    candidate_zsts.insert(z);
                    ref_to_zst_deps
                        .entry(table.peeled(*t))
                        .or_default()
                        .insert(z);
                    continue;
                }
            }
            disqualified_zsts.insert(z);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shares fixpoint dependency maps across un-erasure sites in Pass B"
)]
fn analyze_unerased_ptr_uses(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    index: &PtrUseIndex,
    z: TypeId,
    seed: ValueId,
    to_pt: TypeId,
    disqualified_zsts: &mut BTreeSet<TypeId>,
    zst_rev_edges: &mut BTreeMap<TypeId, BTreeSet<TypeId>>,
    ref_to_zst_deps: &mut BTreeMap<TypeId, BTreeSet<TypeId>>,
) {
    if !is_thin_sized_pointee(table, to_pt) || table.crosses_transparent_union(to_pt) {
        disqualified_zsts.insert(z);
        return;
    }
    let seed_pt = table.peeled(to_pt);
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
                PtrUseSite::Escape => {
                    disqualified_zsts.insert(z);
                    return;
                }
                PtrUseSite::Op(op) => match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        let Some(r) = op.result else {
                            disqualified_zsts.insert(z);
                            return;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == cur => {
                        let Some(r) = op.result else {
                            disqualified_zsts.insert(z);
                            return;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur => {
                        let Some(cur_pt) = cur_pointee else {
                            disqualified_zsts.insert(z);
                            return;
                        };
                        let peeled_to = table.peeled(*to);
                        if let Some(z2) = zst_raw_pointee(table, peeled_to) {
                            if z2 != z {
                                zst_rev_edges.entry(z2).or_default().insert(z);
                            }
                            continue;
                        }
                        if !matches!(
                            value::kind(table, peeled_to),
                            Some(TypeKind::RawPointer { .. })
                        ) {
                            disqualified_zsts.insert(z);
                            return;
                        }
                        let Some(to_pt_raw) = value::pointee_of(table, peeled_to) else {
                            disqualified_zsts.insert(z);
                            return;
                        };
                        if table.crosses_transparent_union(to_pt_raw)
                            || !is_thin_sized_pointee(table, to_pt_raw)
                            || table.peeled(to_pt_raw) != cur_pt
                        {
                            disqualified_zsts.insert(z);
                            return;
                        }
                        let Some(r) = op.result else {
                            disqualified_zsts.insert(z);
                            return;
                        };
                        queue.push(r);
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } if is_single_non_zst_wrapper_aggregate(
                        table,
                        func,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    ) =>
                    {
                        let Some(r) = op.result else {
                            disqualified_zsts.insert(z);
                            return;
                        };
                        queue.push(r);
                    }
                    OpKind::Field { base, .. } if *base == cur => {
                        let Some(r) = op.result else {
                            disqualified_zsts.insert(z);
                            return;
                        };
                        if func.ty(r).is_some_and(|ty| !table.is_zst(ty)) {
                            queue.push(r);
                        }
                    }
                    OpKind::Deref(p) if *p == cur => {}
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
                            if let Some(z2) = op
                                .result
                                .and_then(|r| func.ty(r))
                                .and_then(|ty| zst_raw_pointee(table, ty))
                            {
                                if z2 != z {
                                    zst_rev_edges.entry(z2).or_default().insert(z);
                                }
                                continue;
                            }
                        }
                        disqualified_zsts.insert(z);
                        return;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == cur
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|pr| matches!(pr, Proj::Index(iv) if *iv == cur)) =>
                    {
                        let Some(res) = op.result else {
                            disqualified_zsts.insert(z);
                            return;
                        };
                        let Some(TypeKind::Reference {
                            pointee: ref_pt, ..
                        }) = func
                            .ty(res)
                            .and_then(|ty| value::kind(table, table.peeled(ty)))
                        else {
                            disqualified_zsts.insert(z);
                            return;
                        };
                        if !is_thin_sized_pointee(table, *ref_pt)
                            || table.crosses_transparent_union(*ref_pt)
                        {
                            disqualified_zsts.insert(z);
                            return;
                        }
                        let peeled_ref_pt = table.peeled(*ref_pt);
                        if path.len() == 1 {
                            if peeled_ref_pt != seed_pt {
                                disqualified_zsts.insert(z);
                                return;
                            }
                            ref_to_zst_deps.entry(peeled_ref_pt).or_default().insert(z);
                        } else if path[1..]
                            .iter()
                            .all(|pr| matches!(pr, Proj::Field { .. } | Proj::Downcast { .. }))
                        {
                            ref_to_zst_deps.entry(seed_pt).or_default().insert(z);
                            ref_to_zst_deps.entry(peeled_ref_pt).or_default().insert(z);
                        } else {
                            disqualified_zsts.insert(z);
                            return;
                        }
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
                        let start_pt = func
                            .ty(cur)
                            .and_then(|ty| value::pointee_of(table, ty))
                            .unwrap_or(seed_pt);
                        if classify_raw_view_after_deref(table, start_pt, &path[1..])
                            == RawViewDerefStep::TransparentOnly
                        {
                            let Some(res) = op.result else {
                                disqualified_zsts.insert(z);
                                return;
                            };
                            queue.push(res);
                        } else {
                            disqualified_zsts.insert(z);
                            return;
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => {
                        disqualified_zsts.insert(z);
                        return;
                    }
                },
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct CandidateSpec {
    pub(super) adt_ty: TypeId,
    pub(super) variant: u32,
    pub(super) ptr_fidx: u32,
    pub(super) fn_fidx: u32,
    pub(super) zst_pointee: TypeId,
    pub(super) param_idx: usize,
}

impl CandidateSpec {
    pub(super) fn key(self) -> AdtFieldKey {
        (self.adt_ty, self.variant, self.ptr_fidx)
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct RecordedCallee {
    pub(super) item: Option<ItemId>,
    pub(super) param_idx: usize,
    pub(super) ref_pointee: TypeId,
    pub(super) ref_pointee_is_zst: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CandidateDiscovery {
    Unique(CandidateSpec),
    Conflict,
}

impl CandidateDiscovery {
    pub(super) fn merge(&mut self, other: Self) {
        match (*self, other) {
            (Self::Unique(a), Self::Unique(b)) if a == b => {}
            _ => *self = Self::Conflict,
        }
    }
}

#[derive(Default)]
pub(super) struct Stage1Chunk {
    pub(super) erased_cast_targets: BTreeSet<TypeId>,
    pub(super) ref_to_arith_raw_types: BTreeSet<TypeId>,
    pub(super) ref_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) zst_to_ref_deps: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) erased_ref_deps: Vec<(TypeId, TypeId, BTreeSet<AdtFieldSink>)>,
    pub(super) candidate_zsts: BTreeSet<TypeId>,
    pub(super) disqualified_zsts: BTreeSet<TypeId>,
    pub(super) zst_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) ref_to_zst_deps: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) adt_candidates: BTreeMap<AdtFieldKey, CandidateDiscovery>,
}

pub(super) struct ActiveCandidates {
    pub(super) by_adt: BTreeMap<TypeId, Vec<CandidateSpec>>,
}

#[derive(Default)]
pub(super) struct Stage2SpecChunk {
    pub(super) disqualified_specs: BTreeSet<CandidateSpec>,
    pub(super) recorded_callees: BTreeMap<CandidateSpec, BTreeSet<RecordedCallee>>,
    pub(super) disqualified_opaque_adts: BTreeSet<TypeId>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum InstanceStep {
    Deref,
    Field {
        variant: Option<u32>,
        field: u32,
    },
    Index(ValueId),
    ConstantIndex {
        offset: u64,
        min_length: u64,
        from_end: bool,
    },
    Subslice {
        from: u64,
        to: u64,
        from_end: bool,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct AdtInstanceKey {
    root: Root,
    steps: Vec<InstanceStep>,
    /// When the canonical path dereferenced a `*const T` raw pointer (rather than an immutable
    /// `&T`), records the `OpLoc` of the deref so two field reads only match when they occur in
    /// the same block with no intervening memory-writing or calling operations.
    raw_deref_loc: Option<OpLoc>,
}

fn op_is_readonly_between_raw_derefs(op: &Op) -> bool {
    matches!(
        op.kind,
        OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::Deref(_)
            | OpKind::CellLoad(_)
            | OpKind::BorrowView { mutable: false, .. }
            | OpKind::RawView { mutable: false, .. }
            | OpKind::SliceView { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
    )
}

fn adt_origins_match(func: &Func, a: &AdtInstanceKey, b: &AdtInstanceKey) -> bool {
    if a.root != b.root || a.steps != b.steps {
        return false;
    }
    match (a.raw_deref_loc, b.raw_deref_loc) {
        (None, None) => true,
        (Some(la), Some(lb)) if la.block == lb.block => {
            let (lo, hi) = if la.op_idx <= lb.op_idx {
                (la.op_idx as usize, lb.op_idx as usize)
            } else {
                (lb.op_idx as usize, la.op_idx as usize)
            };
            let block = &func.blocks[la.block];
            (lo.saturating_add(1)..hi)
                .all(|idx| block.op(idx).is_some_and(op_is_readonly_between_raw_derefs))
        }
        _ => false,
    }
}

#[derive(Clone)]
pub(super) enum CalleeLocalOutcome {
    Safe {
        zst_deps: BTreeSet<TypeId>,
        erased_field_deps: Vec<(TypeId, BTreeSet<AdtFieldSink>)>,
    },
    NeedsRefTypeCheck,
}

fn map_func_chunks<R: Send>(
    funcs: &[(&Func, &Interns)],
    f: impl Fn(&[(&Func, &Interns)]) -> R + Sync,
) -> Vec<R> {
    if funcs.is_empty() {
        return Vec::new();
    }
    let threads = crate::par::num_threads();
    if funcs.len() <= 32 || threads <= 1 {
        return vec![f(funcs)];
    }
    let n_chunks = (threads * 8).clamp(1, funcs.len());
    let chunk_size = funcs.len().div_ceil(n_chunks);
    let chunks: Vec<std::ops::Range<usize>> = (0..funcs.len())
        .step_by(chunk_size)
        .map(|start| start..(start + chunk_size).min(funcs.len()))
        .collect();
    crate::par::map(&chunks, |range| f(&funcs[range.clone()]))
}

fn build_def_ops(func: &Func) -> IndexVec<ValueId, Option<OpLoc>> {
    let mut defs = IndexVec::from_fn(func.values.len(), |_| None);
    for (block, blk) in func.blocks.iter_enumerated() {
        for (op_idx, op) in blk.all_ops().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some(OpLoc {
                    block,
                    op_idx: op_idx as u32,
                });
            }
        }
    }
    defs
}

fn build_cell_single_write(func: &Func) -> Vec<bool> {
    let mut writes = vec![0u32; func.cells.len()];
    let mut bad = vec![false; func.cells.len()];
    for blk in &func.blocks {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, .. } => {
                    let ci = cell.0 as usize;
                    if ci < writes.len() {
                        writes[ci] = writes[ci].saturating_add(1);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    let ci = c.0 as usize;
                    if ci < bad.len() {
                        bad[ci] = true;
                    }
                }
                _ => {}
            }
        }
    }
    writes
        .into_iter()
        .zip(bad)
        .map(|(w, is_bad)| w <= 1 && !is_bad)
        .collect()
}

fn peel_copies(func: &Func, def_ops: &IndexVec<ValueId, Option<OpLoc>>, mut v: ValueId) -> ValueId {
    for _ in 0..16 {
        let Some(loc) = def_ops.get(v).copied().flatten() else {
            break;
        };
        match &loc.op(func).kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            _ => break,
        }
    }
    v
}

fn match_ref_to_zst_sig(
    table: &TypeTable,
    from_sig: &mires_object::jir::types::SigDescriptor,
    to_sig: &mires_object::jir::types::SigDescriptor,
    expected_zst: TypeId,
) -> Option<(usize, TypeId, bool)> {
    if from_sig.inputs.len() != to_sig.inputs.len()
        || table.peeled(from_sig.output) != table.peeled(to_sig.output)
    {
        return None;
    }
    let mut matched: Option<(usize, TypeId, bool)> = None;
    for (idx, (&from_arg, &to_arg)) in from_sig.inputs.iter().zip(to_sig.inputs.iter()).enumerate()
    {
        if table.peeled(from_arg) == table.peeled(to_arg) {
            continue;
        }
        if matched.is_some() || zst_raw_pointee(table, to_arg) != Some(expected_zst) {
            return None;
        }
        let Some(TypeKind::Reference { pointee: t, .. }) =
            value::kind(table, table.peeled(from_arg))
        else {
            return None;
        };
        if table.crosses_transparent_union(*t) {
            return None;
        }
        let peeled_t = table.peeled(*t);
        let is_zst = table.is_zst(peeled_t);
        let sized_ok = if is_zst {
            table.get(peeled_t).is_some_and(|d| d.layout.is_sized())
        } else {
            is_thin_sized_pointee(table, *t)
        };
        if !sized_ok {
            return None;
        }
        matched = Some((idx, peeled_t, is_zst));
    }
    matched
}

pub(super) fn trace_transmuted_fn_input_with<'a>(
    func: &'a Func,
    table: &TypeTable,
    interns: &Interns,
    mut def_of: impl FnMut(ValueId) -> Option<&'a Op>,
    fn_val: ValueId,
    expected_zst: TypeId,
) -> Option<RecordedCallee> {
    let target_ty = table.peeled(func.ty(fn_val)?);
    let Some(TypeKind::FnPtr { sig: target_sig_id }) = value::kind(table, target_ty) else {
        return None;
    };
    let target_sig = interns.sig(*target_sig_id)?;
    let mut fallback_fn_ptr: Option<(usize, TypeId, bool)> = None;
    let mut at = fn_val;
    for _ in 0..16 {
        let cur_ty = table.peeled(func.ty(at)?);
        match value::kind(table, cur_ty) {
            Some(TypeKind::FnDef {
                sig: def_sig_id,
                instance,
                ..
            }) => {
                let def_sig = interns.sig(*def_sig_id)?;
                let (param_idx, ref_pointee, ref_pointee_is_zst) =
                    match_ref_to_zst_sig(table, def_sig, target_sig, expected_zst)?;
                return Some(RecordedCallee {
                    item: instance.map(|inst| inst.item),
                    param_idx,
                    ref_pointee,
                    ref_pointee_is_zst,
                });
            }
            Some(TypeKind::Closure {
                upvars,
                fn_pointer_shim,
                ..
            }) if upvars.is_empty() => {
                if let Some((param_idx, ref_pointee, ref_pointee_is_zst)) = fallback_fn_ptr {
                    return Some(RecordedCallee {
                        item: fn_pointer_shim.map(|inst| inst.item),
                        param_idx,
                        ref_pointee,
                        ref_pointee_is_zst,
                    });
                }
            }
            Some(TypeKind::FnPtr { sig: from_sig_id }) if *from_sig_id != *target_sig_id => {
                if let Some(from_sig) = interns.sig(*from_sig_id) {
                    if let Some(m) = match_ref_to_zst_sig(table, from_sig, target_sig, expected_zst)
                    {
                        fallback_fn_ptr = Some(m);
                    }
                }
            }
            _ => {}
        }

        let Some(def_op) = def_of(at) else {
            break;
        };
        match &def_op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => at = *inner,
            OpKind::Cast {
                kind:
                    CastKind::Subtype
                    | CastKind::PointerCoercion
                    | CastKind::Transmute
                    | CastKind::FnPtrToPtr
                    | CastKind::PtrToPtr,
                v: inner,
                ..
            } => at = *inner,
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    interns.str(*name),
                    Some("transmute" | "transmute_unchecked")
                ) && args.len() == 1 =>
            {
                at = args[0];
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } if is_single_non_zst_wrapper_aggregate(
                table,
                func,
                *ty,
                *variant,
                *active_field,
                fields,
            ) =>
            {
                at = *fields
                    .iter()
                    .find(|&&f| func.ty(f).is_some_and(|t| !table.is_zst(t)))?;
            }
            OpKind::Field { base, .. }
                if func
                    .ty(*base)
                    .is_some_and(|bt| table.transparent_field(bt).is_some()) =>
            {
                at = *base;
            }
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(inst),
                offset: 0,
            }) => {
                if let Some((param_idx, ref_pointee, ref_pointee_is_zst)) = fallback_fn_ptr {
                    return Some(RecordedCallee {
                        item: Some(inst.item),
                        param_idx,
                        ref_pointee,
                        ref_pointee_is_zst,
                    });
                }
                break;
            }
            _ => break,
        }
    }
    let (param_idx, ref_pointee, ref_pointee_is_zst) = fallback_fn_ptr?;
    Some(RecordedCallee {
        item: None,
        param_idx,
        ref_pointee,
        ref_pointee_is_zst,
    })
}

fn trace_transmuted_fn_input(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    fn_val: ValueId,
    expected_zst: TypeId,
) -> Option<RecordedCallee> {
    trace_transmuted_fn_input_with(
        func,
        table,
        interns,
        |v| def_ops.get(v).copied().flatten().map(|loc| loc.op(func)),
        fn_val,
        expected_zst,
    )
}

fn resolve_unique_aggregate_fn_callee(
    func: &Func,
    interns: &Interns,
    def_ops: &mut Option<IndexVec<ValueId, Option<OpLoc>>>,
    ptr_fidx: usize,
    fields: &[ValueId],
    zst_pt: TypeId,
) -> Option<ItemId> {
    let table = &interns.types;
    let mut matched: Option<Option<ItemId>> = None;
    for (idx, &fn_val) in fields.iter().enumerate() {
        if idx == ptr_fidx {
            continue;
        }
        let is_fn_ptr = func
            .ty(fn_val)
            .and_then(|t| value::kind(table, table.peeled(t)))
            .is_some_and(|k| matches!(k, TypeKind::FnPtr { .. }));
        if !is_fn_ptr {
            continue;
        }
        let defs = def_ops.get_or_insert_with(|| build_def_ops(func));
        if let Some(callee) = trace_transmuted_fn_input(func, table, interns, defs, fn_val, zst_pt)
        {
            if matched.is_some() {
                return None;
            }
            matched = Some(callee.item);
        }
    }
    matched.flatten()
}

fn discover_adt_candidates_in_aggregate(
    func: &Func,
    interns: &Interns,
    def_ops: &mut Option<IndexVec<ValueId, Option<OpLoc>>>,
    ty: TypeId,
    variant: u32,
    fields: &[ValueId],
    out: &mut BTreeMap<AdtFieldKey, CandidateDiscovery>,
) {
    let table = &interns.types;
    if fields.len() < 2 || table.transparent_field(ty).is_some() {
        return;
    }
    let has_fn_ptr = fields.iter().any(|&f| {
        func.ty(f)
            .and_then(|t| value::kind(table, table.peeled(t)))
            .is_some_and(|k| matches!(k, TypeKind::FnPtr { .. }))
    });
    if !has_fn_ptr {
        return;
    }
    let adt_ty = table.peeled(ty);
    if !matches!(
        value::kind(table, adt_ty),
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
            ..
        })
    ) {
        return;
    }
    let mut ptr_fields = Vec::new();
    let mut fn_fields = Vec::new();
    for (idx, &f) in fields.iter().enumerate() {
        let Some(fty) = func.ty(f) else { continue };
        if let Some(z) = zst_raw_pointee(table, fty) {
            ptr_fields.push((idx as u32, z));
        } else if matches!(
            value::kind(table, table.peeled(fty)),
            Some(TypeKind::FnPtr { .. })
        ) {
            fn_fields.push((idx as u32, f));
        }
    }
    if ptr_fields.is_empty() || fn_fields.is_empty() {
        return;
    }
    let defs = def_ops.get_or_insert_with(|| build_def_ops(func));
    for (ptr_fidx, zst_pt) in ptr_fields {
        let mut matched_spec: Option<CandidateSpec> = None;
        let mut ambiguous = false;
        for &(fn_fidx, fn_val) in &fn_fields {
            if let Some(callee) =
                trace_transmuted_fn_input(func, table, interns, defs, fn_val, zst_pt)
            {
                let spec = CandidateSpec {
                    adt_ty,
                    variant,
                    ptr_fidx,
                    fn_fidx,
                    zst_pointee: zst_pt,
                    param_idx: callee.param_idx,
                };
                if matched_spec.is_some() {
                    ambiguous = true;
                    break;
                }
                matched_spec = Some(spec);
            }
        }
        let key = (adt_ty, variant, ptr_fidx);
        if ambiguous {
            out.entry(key)
                .and_modify(|d| d.merge(CandidateDiscovery::Conflict))
                .or_insert(CandidateDiscovery::Conflict);
        } else if let Some(spec) = matched_spec {
            let disc = CandidateDiscovery::Unique(spec);
            out.entry(key).and_modify(|d| d.merge(disc)).or_insert(disc);
        }
    }
}

#[derive(Default)]
struct Stage1FuncCaches {
    idx: Option<PtrUseIndex>,
    def_ops: Option<IndexVec<ValueId, Option<OpLoc>>>,
}

fn record_ref_zst_erasure(
    func: &Func,
    interns: &Interns,
    caches: &mut Stage1FuncCaches,
    peeled_ref_pt: TypeId,
    zst: TypeId,
    erased_res: Option<ValueId>,
    out: &mut Stage1Chunk,
) {
    let table = &interns.types;
    if let Some(res) = erased_res {
        let index = caches
            .idx
            .get_or_insert_with(|| PtrUseIndex::build(func, table, interns));
        let mut resolve_callee = |_key: AdtFieldKey, ptr_fidx: usize, fields: &[ValueId]| {
            resolve_unique_aggregate_fn_callee(
                func,
                interns,
                &mut caches.def_ops,
                ptr_fidx,
                fields,
                zst,
            )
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
                out.erased_ref_deps.push((peeled_ref_pt, zst, sinks));
            }
            return;
        }
    }
    out.zst_to_ref_deps
        .entry(zst)
        .or_default()
        .insert(peeled_ref_pt);
}

#[expect(
    clippy::too_many_lines,
    reason = "single fused per-function Stage 1 scan collecting erased targets, Pass A ref taint, Pass B ZST checks, and ADT candidates"
)]
pub(super) fn scan_stage1_chunk(chunk_funcs: &[(&Func, &Interns)]) -> Stage1Chunk {
    let mut out = Stage1Chunk::default();
    for &(func, interns) in chunk_funcs {
        let table = &interns.types;
        let mut caches = Stage1FuncCaches::default();
        let mut unerase_sites: Vec<(TypeId, ValueId, TypeId)> = Vec::new();

        for block in &func.blocks {
            for op in block.all_ops() {
                collect_erased_cast_target_op(table, func, op, &mut out.erased_cast_targets);

                // Pass A + Pass B + candidate discovery in a single op dispatch.
                match &op.kind {
                    OpKind::Binary {
                        op:
                            bin_op @ (BinaryOp::Offset
                            | BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                            | BinaryOp::Cmp),
                        l,
                        r,
                        ty,
                    } => {
                        let maybe_ptr = *bin_op == BinaryOp::Offset
                            || table.get(*ty).is_some_and(|d| {
                                d.js.pointer_form.is_some()
                                    || matches!(
                                        d.kind,
                                        TypeKind::RawPointer { .. }
                                            | TypeKind::Adt { .. }
                                            | TypeKind::Tuple(_)
                                            | TypeKind::Closure { .. }
                                            | TypeKind::CoroutineClosure { .. }
                                    )
                            });
                        if maybe_ptr {
                            for cand_ty in
                                [Some(*ty), func.ty(*l), func.ty(*r)].into_iter().flatten()
                            {
                                if let Some(z) = zst_raw_pointee(table, cand_ty) {
                                    out.disqualified_zsts.insert(z);
                                }
                            }
                        }
                    }
                    OpKind::SliceView { ptr, .. } => {
                        if let Some(z) = func.ty(*ptr).and_then(|ty| zst_raw_pointee(table, ty)) {
                            out.disqualified_zsts.insert(z);
                        }
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } => {
                        if matches!(
                            value::kind(table, table.peeled(*ty)),
                            Some(TypeKind::RawPointer { .. })
                        ) {
                            for &f in fields {
                                if let Some(z) = func.ty(f).and_then(|t| zst_raw_pointee(table, t))
                                {
                                    out.candidate_zsts.insert(z);
                                    out.disqualified_zsts.insert(z);
                                }
                            }
                        } else if active_field.is_none() {
                            discover_adt_candidates_in_aggregate(
                                func,
                                interns,
                                &mut caches.def_ops,
                                *ty,
                                *variant,
                                fields,
                                &mut out.adt_candidates,
                            );
                        }
                    }
                    OpKind::RawView { root, path, .. } => {
                        // Pass A: `&T -> *const/mut ...` raw views starting with `Proj::Deref`.
                        if matches!(path.first(), Some(Proj::Deref)) {
                            let ref_ty = match *root {
                                Root::Value(r) => func.ty(r),
                                Root::Cell(c) => func.cells.get(c).map(|d| d.ty),
                            };
                            if let Some(TypeKind::Reference { pointee, .. }) =
                                ref_ty.and_then(|ty| value::kind(table, table.peeled(ty)))
                            {
                                let peeled_ref_pt = table.peeled(*pointee);
                                if !table.is_zst(peeled_ref_pt) {
                                    if let Some(res) = op.result {
                                        if let Some(res_pt_raw) = func.ty(res).and_then(|ty| {
                                            value::pointee_of(table, table.peeled(ty))
                                        }) {
                                            if table.crosses_transparent_union(res_pt_raw)
                                                || !is_thin_sized_pointee(table, res_pt_raw)
                                            {
                                                out.ref_to_arith_raw_types.insert(peeled_ref_pt);
                                            } else {
                                                let outcome = {
                                                    let index =
                                                        caches.idx.get_or_insert_with(|| {
                                                            PtrUseIndex::build(func, table, interns)
                                                        });
                                                    analyze_ref_raw_uses(
                                                        func,
                                                        table,
                                                        interns,
                                                        index,
                                                        res,
                                                        table.peeled(res_pt_raw),
                                                    )
                                                };
                                                match outcome {
                                                    RefRawUseOutcome::SingleElementOrZst(zsts) => {
                                                        for (z, erased_res) in zsts {
                                                            record_ref_zst_erasure(
                                                                func,
                                                                interns,
                                                                &mut caches,
                                                                peeled_ref_pt,
                                                                z,
                                                                erased_res,
                                                                &mut out,
                                                            );
                                                        }
                                                    }
                                                    RefRawUseOutcome::ArithmeticOrEscape => {
                                                        out.ref_to_arith_raw_types
                                                            .insert(peeled_ref_pt);
                                                    }
                                                }
                                            }
                                        } else {
                                            out.ref_to_arith_raw_types.insert(peeled_ref_pt);
                                        }
                                    } else {
                                        out.ref_to_arith_raw_types.insert(peeled_ref_pt);
                                    }
                                }
                            }
                        }
                        // Pass B: deep projection through ZST raw pointer.
                        if let Root::Value(r) = *root {
                            if path.len() > 1 {
                                if let Some(z) =
                                    func.ty(r).and_then(|ty| zst_raw_pointee(table, ty))
                                {
                                    out.disqualified_zsts.insert(z);
                                }
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if path.len() > 1 => {
                        if let Some(z) = func.ty(*r).and_then(|ty| zst_raw_pointee(table, ty)) {
                            out.disqualified_zsts.insert(z);
                        }
                    }
                    OpKind::Cast { kind, v, from, to } => {
                        // Pass A: safe-reference conversions.
                        if let Some(TypeKind::Reference {
                            pointee: from_pt, ..
                        }) = value::kind(table, table.peeled(*from)).or_else(|| {
                            func.ty(*v)
                                .and_then(|t| value::kind(table, table.peeled(t)))
                        }) {
                            let peeled_from_pt = table.peeled(*from_pt);
                            if !table.is_zst(peeled_from_pt) {
                                let peeled_to = table.peeled(*to);
                                if let Some(TypeKind::Reference { pointee: to_pt, .. }) =
                                    value::kind(table, peeled_to)
                                {
                                    let peeled_to_pt = table.peeled(*to_pt);
                                    if peeled_to_pt == peeled_from_pt
                                        && matches!(
                                            kind,
                                            CastKind::Subtype | CastKind::PointerCoercion
                                        )
                                    {
                                        // Identity/lifetime ref cast.
                                    } else if *kind == CastKind::PointerCoercion
                                        && matches!(
                                            value::kind(table, peeled_to_pt),
                                            Some(TypeKind::Slice(_))
                                        )
                                    {
                                        // Array-to-slice unsizing.
                                    } else if *kind == CastKind::PointerCoercion
                                        && matches!(
                                            value::kind(table, peeled_to_pt),
                                            Some(TypeKind::Dynamic { .. })
                                        )
                                    {
                                        out.ref_rev_edges
                                            .entry(peeled_to_pt)
                                            .or_default()
                                            .insert(peeled_from_pt);
                                    } else {
                                        out.ref_to_arith_raw_types.insert(peeled_from_pt);
                                    }
                                } else if let Some(z) = zst_raw_pointee(table, peeled_to) {
                                    record_ref_zst_erasure(
                                        func,
                                        interns,
                                        &mut caches,
                                        peeled_from_pt,
                                        z,
                                        op.result,
                                        &mut out,
                                    );
                                } else if let Some(TypeKind::RawPointer {
                                    pointee: to_pt, ..
                                }) = value::kind(table, peeled_to)
                                {
                                    if is_thin_sized_pointee(table, *to_pt)
                                        && !table.crosses_transparent_union(*to_pt)
                                        && table.peeled(*to_pt) == peeled_from_pt
                                    {
                                        if let Some(res) = op.result {
                                            let outcome = {
                                                let index = caches.idx.get_or_insert_with(|| {
                                                    PtrUseIndex::build(func, table, interns)
                                                });
                                                analyze_ref_raw_uses(
                                                    func,
                                                    table,
                                                    interns,
                                                    index,
                                                    res,
                                                    peeled_from_pt,
                                                )
                                            };
                                            match outcome {
                                                RefRawUseOutcome::SingleElementOrZst(zsts) => {
                                                    for (z, erased_res) in zsts {
                                                        record_ref_zst_erasure(
                                                            func,
                                                            interns,
                                                            &mut caches,
                                                            peeled_from_pt,
                                                            z,
                                                            erased_res,
                                                            &mut out,
                                                        );
                                                    }
                                                }
                                                RefRawUseOutcome::ArithmeticOrEscape => {
                                                    out.ref_to_arith_raw_types
                                                        .insert(peeled_from_pt);
                                                }
                                            }
                                        } else {
                                            out.ref_to_arith_raw_types.insert(peeled_from_pt);
                                        }
                                    } else {
                                        out.ref_to_arith_raw_types.insert(peeled_from_pt);
                                    }
                                } else {
                                    out.ref_to_arith_raw_types.insert(peeled_from_pt);
                                }
                            }
                        }

                        // Pass B: fn-ptr transmute and ZST raw pointer casts.
                        if *kind == CastKind::Transmute {
                            check_fn_ptr_transmute(
                                table,
                                interns,
                                *from,
                                *to,
                                &mut out.candidate_zsts,
                                &mut out.disqualified_zsts,
                                &mut out.ref_to_zst_deps,
                                &mut out.ref_to_arith_raw_types,
                            );
                        }
                        if let Some(z) = zst_raw_pointee(table, *from)
                            .or_else(|| func.ty(*v).and_then(|ty| zst_raw_pointee(table, ty)))
                        {
                            match kind {
                                CastKind::Subtype => {}
                                CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::Transmute => {
                                    let peeled_to = table.peeled(*to);
                                    if let Some(z2) = zst_raw_pointee(table, peeled_to) {
                                        if z2 != z {
                                            out.zst_rev_edges.entry(z2).or_default().insert(z);
                                        }
                                    } else if let Some(TypeKind::RawPointer {
                                        pointee: to_pt,
                                        ..
                                    }) = value::kind(table, peeled_to)
                                    {
                                        out.candidate_zsts.insert(z);
                                        if let Some(res) = op.result {
                                            unerase_sites.push((z, res, *to_pt));
                                        } else {
                                            out.disqualified_zsts.insert(z);
                                        }
                                    } else {
                                        out.disqualified_zsts.insert(z);
                                    }
                                }
                                _ => {
                                    out.disqualified_zsts.insert(z);
                                }
                            }
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        let name_s = interns.str(*name);
                        let is_transmute =
                            matches!(name_s, Some("transmute" | "transmute_unchecked"))
                                && args.len() == 1;
                        if is_transmute {
                            // Pass A: `&T` transmute.
                            if let Some(TypeKind::Reference {
                                pointee: from_pt, ..
                            }) = func
                                .ty(args[0])
                                .and_then(|ty| value::kind(table, table.peeled(ty)))
                            {
                                let peeled_from_pt = table.peeled(*from_pt);
                                if !table.is_zst(peeled_from_pt) {
                                    if let Some(res) = op.result {
                                        if let Some(res_ty) = func.ty(res) {
                                            if let Some(z) = zst_raw_pointee(table, res_ty) {
                                                record_ref_zst_erasure(
                                                    func,
                                                    interns,
                                                    &mut caches,
                                                    peeled_from_pt,
                                                    z,
                                                    Some(res),
                                                    &mut out,
                                                );
                                            } else if let Some(TypeKind::RawPointer {
                                                pointee: to_pt,
                                                ..
                                            }) = value::kind(table, table.peeled(res_ty))
                                            {
                                                if is_thin_sized_pointee(table, *to_pt)
                                                    && !table.crosses_transparent_union(*to_pt)
                                                    && table.peeled(*to_pt) == peeled_from_pt
                                                {
                                                    let outcome = {
                                                        let index =
                                                            caches.idx.get_or_insert_with(|| {
                                                                PtrUseIndex::build(
                                                                    func, table, interns,
                                                                )
                                                            });
                                                        analyze_ref_raw_uses(
                                                            func,
                                                            table,
                                                            interns,
                                                            index,
                                                            res,
                                                            peeled_from_pt,
                                                        )
                                                    };
                                                    match outcome {
                                                        RefRawUseOutcome::SingleElementOrZst(
                                                            zsts,
                                                        ) => {
                                                            for (z, erased_res) in zsts {
                                                                record_ref_zst_erasure(
                                                                    func,
                                                                    interns,
                                                                    &mut caches,
                                                                    peeled_from_pt,
                                                                    z,
                                                                    erased_res,
                                                                    &mut out,
                                                                );
                                                            }
                                                        }
                                                        RefRawUseOutcome::ArithmeticOrEscape => {
                                                            out.ref_to_arith_raw_types
                                                                .insert(peeled_from_pt);
                                                        }
                                                    }
                                                } else {
                                                    out.ref_to_arith_raw_types
                                                        .insert(peeled_from_pt);
                                                }
                                            } else {
                                                out.ref_to_arith_raw_types.insert(peeled_from_pt);
                                            }
                                        } else {
                                            out.ref_to_arith_raw_types.insert(peeled_from_pt);
                                        }
                                    } else {
                                        out.ref_to_arith_raw_types.insert(peeled_from_pt);
                                    }
                                }
                            }

                            // Pass B: fn-ptr transmute and ZST raw pointer transmute.
                            if let (Some(from_ty), Some(res)) = (func.ty(args[0]), op.result) {
                                if let Some(to_ty) = func.ty(res) {
                                    check_fn_ptr_transmute(
                                        table,
                                        interns,
                                        from_ty,
                                        to_ty,
                                        &mut out.candidate_zsts,
                                        &mut out.disqualified_zsts,
                                        &mut out.ref_to_zst_deps,
                                        &mut out.ref_to_arith_raw_types,
                                    );
                                    if let Some(z) = zst_raw_pointee(table, from_ty) {
                                        if let Some(z2) = zst_raw_pointee(table, to_ty) {
                                            if z2 != z {
                                                out.zst_rev_edges.entry(z2).or_default().insert(z);
                                            }
                                        } else if let Some(TypeKind::RawPointer {
                                            pointee: to_pt,
                                            ..
                                        }) = value::kind(table, table.peeled(to_ty))
                                        {
                                            out.candidate_zsts.insert(z);
                                            unerase_sites.push((z, res, *to_pt));
                                        } else {
                                            out.disqualified_zsts.insert(z);
                                        }
                                    }
                                } else if let Some(z) = zst_raw_pointee(table, from_ty) {
                                    out.disqualified_zsts.insert(z);
                                }
                            }
                            continue;
                        }
                        let is_aggregate_raw = name_s == Some("aggregate_raw_ptr");
                        for &arg in args {
                            if let Some(z) = func.ty(arg).and_then(|ty| zst_raw_pointee(table, ty))
                            {
                                if is_aggregate_raw {
                                    out.candidate_zsts.insert(z);
                                }
                                out.disqualified_zsts.insert(z);
                            }
                        }
                    }
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ..
                    } => {
                        if let Some(z) = func.ty(*v).and_then(|ty| zst_raw_pointee(table, ty)) {
                            out.disqualified_zsts.insert(z);
                        }
                    }
                    OpKind::Host { .. } => {
                        op.kind.for_each_use(|u| {
                            if let Some(z) = func.ty(u).and_then(|ty| zst_raw_pointee(table, ty)) {
                                out.disqualified_zsts.insert(z);
                            }
                        });
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } if semantic.is_host() || matches!(callee, RCallee::Runtime { .. }) => {
                        for &arg in args {
                            if let Some(z) = func.ty(arg).and_then(|ty| zst_raw_pointee(table, ty))
                            {
                                out.disqualified_zsts.insert(z);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if !unerase_sites.is_empty() {
            let index = caches
                .idx
                .get_or_insert_with(|| PtrUseIndex::build(func, table, interns));
            for (z, res, to_pt) in unerase_sites {
                if out.disqualified_zsts.contains(&z) {
                    continue;
                }
                analyze_unerased_ptr_uses(
                    func,
                    table,
                    interns,
                    index,
                    z,
                    res,
                    to_pt,
                    &mut out.disqualified_zsts,
                    &mut out.zst_rev_edges,
                    &mut out.ref_to_zst_deps,
                );
            }
        }
    }
    out
}

fn push_proj_slice_as_steps(
    func: &Func,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    projs: &[Proj],
    out: &mut Vec<InstanceStep>,
) {
    let mut pending_downcast: Option<u32> = None;
    for proj in projs {
        match *proj {
            Proj::Deref => {
                pending_downcast = None;
                out.push(InstanceStep::Deref);
            }
            Proj::Downcast { variant } => {
                pending_downcast = Some(variant);
            }
            Proj::Field { field, .. } => {
                out.push(InstanceStep::Field {
                    variant: pending_downcast.take(),
                    field,
                });
            }
            Proj::Index(idx_v) => {
                pending_downcast = None;
                out.push(InstanceStep::Index(peel_copies(func, def_ops, idx_v)));
            }
            Proj::ConstantIndex {
                offset,
                min_length,
                from_end,
            } => {
                pending_downcast = None;
                out.push(InstanceStep::ConstantIndex {
                    offset,
                    min_length,
                    from_end,
                });
            }
            Proj::Subslice { from, to, from_end } => {
                pending_downcast = None;
                out.push(InstanceStep::Subslice { from, to, from_end });
            }
        }
    }
}

fn is_immutable_ref_value(func: &Func, table: &TypeTable, v: ValueId) -> bool {
    func.ty(v)
        .and_then(|ty| value::kind(table, table.peeled(ty)))
        .is_some_and(|k| matches!(k, TypeKind::Reference { mutable: false, .. }))
}

fn is_const_raw_ptr_value(func: &Func, table: &TypeTable, v: ValueId) -> bool {
    func.ty(v)
        .and_then(|ty| value::kind(table, table.peeled(ty)))
        .is_some_and(|k| matches!(k, TypeKind::RawPointer { mutable: false, .. }))
}

fn borrow_view_can_flatten(
    func: &Func,
    table: &TypeTable,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    cell_single_write: &[bool],
    inner_root: Root,
    inner_path: &[Proj],
) -> bool {
    match inner_root {
        Root::Cell(c) => cell_single_write
            .get(c.0 as usize)
            .copied()
            .unwrap_or(false),
        Root::Value(irv) => {
            !matches!(inner_path.first(), Some(Proj::Deref))
                || is_immutable_ref_value(func, table, peel_copies(func, def_ops, irv))
        }
    }
}

fn canonical_view_prefix_instance(
    func: &Func,
    table: &TypeTable,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    cell_single_write: &[bool],
    root: Root,
    prefix: &[Proj],
    raw_deref_loc: Option<OpLoc>,
) -> Option<AdtInstanceKey> {
    let mut flat_root = root;
    let mut steps = Vec::new();
    let mut cur_prefix: &[Proj] = prefix;

    // Flatten `BorrowView(Value(inner_bv), [Proj::Deref, rest...])` only when the inner borrow
    // itself has a canonical immutable root; otherwise stop at the immutable reference `rv_peeled`
    // (e.g. `&*raw_ptr` produced by `slice::Iter::next`).
    let mut tail_steps = Vec::new();
    for _ in 0..8 {
        let Root::Value(rv) = flat_root else {
            break;
        };
        let rv_peeled = peel_copies(func, def_ops, rv);
        if matches!(cur_prefix.first(), Some(Proj::Deref))
            && is_immutable_ref_value(func, table, rv_peeled)
        {
            if let Some(loc) = def_ops.get(rv_peeled).copied().flatten() {
                if let OpKind::BorrowView {
                    root: inner_root,
                    path: inner_path,
                    mutable: false,
                } = &loc.op(func).kind
                {
                    if borrow_view_can_flatten(
                        func,
                        table,
                        def_ops,
                        cell_single_write,
                        *inner_root,
                        inner_path,
                    ) {
                        let mut rest_steps = Vec::new();
                        push_proj_slice_as_steps(func, def_ops, &cur_prefix[1..], &mut rest_steps);
                        rest_steps.extend(tail_steps);
                        tail_steps = rest_steps;
                        flat_root = *inner_root;
                        cur_prefix = inner_path.as_slice();
                        continue;
                    }
                }
            }
        }
        flat_root = Root::Value(rv_peeled);
        break;
    }

    match flat_root {
        Root::Cell(c) => {
            if !cell_single_write
                .get(c.0 as usize)
                .copied()
                .unwrap_or(false)
            {
                return None;
            }
            push_proj_slice_as_steps(func, def_ops, cur_prefix, &mut steps);
            steps.extend(tail_steps);
            Some(AdtInstanceKey {
                root: Root::Cell(c),
                steps,
                raw_deref_loc: None,
            })
        }
        Root::Value(rv) => {
            let rv_peeled = peel_copies(func, def_ops, rv);
            let deref_loc = if matches!(cur_prefix.first(), Some(Proj::Deref)) {
                if is_immutable_ref_value(func, table, rv_peeled) {
                    None
                } else if is_const_raw_ptr_value(func, table, rv_peeled) {
                    Some(raw_deref_loc?)
                } else {
                    return None;
                }
            } else {
                None
            };
            push_proj_slice_as_steps(func, def_ops, cur_prefix, &mut steps);
            steps.extend(tail_steps);
            Some(AdtInstanceKey {
                root: Root::Value(rv_peeled),
                steps,
                raw_deref_loc: deref_loc,
            })
        }
    }
}

fn canonical_value_instance(
    func: &Func,
    table: &TypeTable,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    cell_single_write: &[bool],
    base: ValueId,
) -> AdtInstanceKey {
    let mut cur = peel_copies(func, def_ops, base);
    let mut rev_steps = Vec::new();
    for _ in 0..8 {
        let Some(loc) = def_ops.get(cur).copied().flatten() else {
            break;
        };
        match &loc.op(func).kind {
            OpKind::Copy(s)
            | OpKind::Move(s)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: s,
                ..
            } => {
                cur = *s;
            }
            OpKind::Field {
                base: b,
                variant,
                field,
            } => {
                rev_steps.push(InstanceStep::Field {
                    variant: *variant,
                    field: *field,
                });
                cur = peel_copies(func, def_ops, *b);
            }
            OpKind::Deref(p)
                if is_immutable_ref_value(func, table, *p)
                    || is_const_raw_ptr_value(func, table, *p) =>
            {
                let p_peeled = peel_copies(func, def_ops, *p);
                let is_raw = !is_immutable_ref_value(func, table, *p);
                if !is_raw {
                    if let Some(ploc) = def_ops.get(p_peeled).copied().flatten() {
                        if let OpKind::BorrowView {
                            root,
                            path,
                            mutable: false,
                        } = &ploc.op(func).kind
                        {
                            if let Some(mut key) = canonical_view_prefix_instance(
                                func,
                                table,
                                def_ops,
                                cell_single_write,
                                *root,
                                path,
                                Some(loc),
                            ) {
                                rev_steps.reverse();
                                key.steps.extend(rev_steps);
                                return key;
                            }
                        }
                    }
                }
                rev_steps.push(InstanceStep::Deref);
                rev_steps.reverse();
                return AdtInstanceKey {
                    root: Root::Value(p_peeled),
                    steps: rev_steps,
                    raw_deref_loc: is_raw.then_some(loc),
                };
            }
            OpKind::CellLoad(c)
                if cell_single_write
                    .get(c.0 as usize)
                    .copied()
                    .unwrap_or(false) =>
            {
                rev_steps.reverse();
                return AdtInstanceKey {
                    root: Root::Cell(*c),
                    steps: rev_steps,
                    raw_deref_loc: None,
                };
            }
            _ => break,
        }
    }
    rev_steps.reverse();
    AdtInstanceKey {
        root: Root::Value(cur),
        steps: rev_steps,
        raw_deref_loc: None,
    }
}

fn view_targets_adt_field(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
    expected_adt: TypeId,
    expected_variant: u32,
    expected_field: u32,
) -> bool {
    if path.is_empty() {
        return false;
    }
    let Some(mut cur_ty) = (match root {
        Root::Value(v) => func.ty(v),
        Root::Cell(c) => func.cells.get(c).map(|d| d.ty),
    }) else {
        return false;
    };
    let mut cur_variant: Option<u32> = None;
    for (idx, proj) in path.iter().enumerate() {
        let is_last = idx + 1 == path.len();
        match *proj {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(table, table.peeled(cur_ty)) else {
                    return false;
                };
                cur_ty = pt;
                cur_variant = None;
            }
            Proj::Downcast { variant } => {
                cur_variant = Some(variant);
            }
            Proj::Field { field, ty } => {
                if is_last {
                    return table.transparent_field(cur_ty).is_none()
                        && table.peeled(cur_ty) == expected_adt
                        && cur_variant.unwrap_or(0) == expected_variant
                        && field == expected_field;
                }
                cur_ty = ty;
                cur_variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, table.peeled(cur_ty))
                else {
                    return false;
                };
                cur_ty = *element;
                cur_variant = None;
            }
            Proj::Subslice { .. } => {
                cur_variant = None;
            }
        }
    }
    false
}

#[expect(
    clippy::too_many_arguments,
    reason = "traces a field read back to its canonical ADT instance across value and view forms"
)]
fn trace_adt_field_origin(
    func: &Func,
    table: &TypeTable,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    cell_single_write: &[bool],
    val: ValueId,
    expected_adt: TypeId,
    expected_variant: u32,
    expected_field: u32,
    allow_transparent_unwraps: bool,
) -> Option<AdtInstanceKey> {
    let mut cur = val;
    for _ in 0..16 {
        let loc = (*def_ops.get(cur)?)?;
        match &loc.op(func).kind {
            OpKind::Copy(s)
            | OpKind::Move(s)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: s,
                ..
            } => cur = *s,
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } if allow_transparent_unwraps
                && is_single_non_zst_wrapper_aggregate(
                    table,
                    func,
                    *ty,
                    *variant,
                    *active_field,
                    fields,
                ) =>
            {
                cur = *fields
                    .iter()
                    .find(|&&f| func.ty(f).is_some_and(|t| !table.is_zst(t)))?;
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let bty = func.ty(*base)?;
                if table.transparent_field(bty).is_some() {
                    if allow_transparent_unwraps {
                        cur = *base;
                        continue;
                    }
                    return None;
                }
                if table.peeled(bty) == expected_adt
                    && variant.unwrap_or(0) == expected_variant
                    && *field == expected_field
                {
                    return Some(canonical_value_instance(
                        func,
                        table,
                        def_ops,
                        cell_single_write,
                        *base,
                    ));
                }
                return None;
            }
            OpKind::Deref(p) => {
                let p_peeled = peel_copies(func, def_ops, *p);
                let ploc = (*def_ops.get(p_peeled)?)?;
                let OpKind::BorrowView {
                    root,
                    path,
                    mutable: false,
                } = &ploc.op(func).kind
                else {
                    return None;
                };
                if !view_targets_adt_field(
                    func,
                    table,
                    *root,
                    path,
                    expected_adt,
                    expected_variant,
                    expected_field,
                ) {
                    return None;
                }
                return canonical_view_prefix_instance(
                    func,
                    table,
                    def_ops,
                    cell_single_write,
                    *root,
                    &path[..path.len() - 1],
                    Some(loc),
                );
            }
            _ => return None,
        }
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "verifies all local uses of a read erased-pointer field against its paired fn field"
)]
fn verify_erased_field_read(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    index: &PtrUseIndex,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    cell_single_write: &[bool],
    read_val: ValueId,
    origin: &AdtInstanceKey,
    spec: CandidateSpec,
) -> bool {
    let mut queue = vec![read_val];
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
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur => {
                        if zst_raw_pointee(table, *to) != Some(spec.zst_pointee) {
                            return false;
                        }
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if matches!(
                            interns.str(*name),
                            Some("transmute" | "transmute_unchecked")
                        ) && args.as_slice() == [cur] =>
                    {
                        let Some(r) = op.result else {
                            return false;
                        };
                        if func.ty(r).and_then(|t| zst_raw_pointee(table, t))
                            != Some(spec.zst_pointee)
                        {
                            return false;
                        }
                        queue.push(r);
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } if is_single_non_zst_wrapper_aggregate(
                        table,
                        func,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    ) =>
                    {
                        let Some(r) = op.result else {
                            return false;
                        };
                        if func.ty(r).and_then(|t| zst_raw_pointee(table, t))
                            != Some(spec.zst_pointee)
                        {
                            return false;
                        }
                        queue.push(r);
                    }
                    OpKind::Field { base, .. } if *base == cur => {
                        let Some(bty) = func.ty(*base) else {
                            return false;
                        };
                        if table.transparent_field(bty).is_none() {
                            return false;
                        }
                        let Some(r) = op.result else {
                            return false;
                        };
                        if func.ty(r).is_some_and(|t| !table.is_zst(t)) {
                            if func.ty(r).and_then(|t| zst_raw_pointee(table, t))
                                != Some(spec.zst_pointee)
                            {
                                return false;
                            }
                            queue.push(r);
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field: None,
                        fields,
                    } if table.transparent_field(*ty).is_none()
                        && table.peeled(*ty) == spec.adt_ty
                        && *variant == spec.variant =>
                    {
                        let ptr_idx = spec.ptr_fidx as usize;
                        let fn_idx = spec.fn_fidx as usize;
                        if fields.get(ptr_idx) != Some(&cur)
                            || fields
                                .iter()
                                .enumerate()
                                .any(|(i, &f)| i != ptr_idx && f == cur)
                        {
                            return false;
                        }
                        let Some(&fn_val) = fields.get(fn_idx) else {
                            return false;
                        };
                        let fn_origin = trace_adt_field_origin(
                            func,
                            table,
                            def_ops,
                            cell_single_write,
                            fn_val,
                            spec.adt_ty,
                            spec.variant,
                            spec.fn_fidx,
                            true,
                        );
                        if !fn_origin
                            .as_ref()
                            .is_some_and(|fo| adt_origins_match(func, fo, origin))
                        {
                            return false;
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Indirect { function, .. },
                        args,
                        semantic,
                        ..
                    } if !semantic.is_host() => {
                        if *function == cur
                            || args.get(spec.param_idx) != Some(&cur)
                            || args
                                .iter()
                                .enumerate()
                                .any(|(i, &a)| i != spec.param_idx && a == cur)
                        {
                            return false;
                        }
                        let fn_origin = trace_adt_field_origin(
                            func,
                            table,
                            def_ops,
                            cell_single_write,
                            *function,
                            spec.adt_ty,
                            spec.variant,
                            spec.fn_fidx,
                            true,
                        );
                        if !fn_origin
                            .as_ref()
                            .is_some_and(|fo| adt_origins_match(func, fo, origin))
                        {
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

#[expect(
    clippy::too_many_arguments,
    reason = "verifies immutable borrows of a candidate ADT pointer field only feed safe Derefs"
)]
fn verify_erased_field_ref_borrow(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    index: &PtrUseIndex,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    cell_single_write: &[bool],
    ref_val: ValueId,
    origin: &AdtInstanceKey,
    spec: CandidateSpec,
) -> bool {
    let mut queue = vec![ref_val];
    let mut seen = BTreeSet::new();
    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        for site in index.uses_with_locs(func, cur) {
            match site {
                PtrUseSiteWithLoc::EdgeArg(param) => queue.push(param),
                PtrUseSiteWithLoc::Escape => return false,
                PtrUseSiteWithLoc::Op(use_loc, op) => match &op.kind {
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
                    OpKind::Deref(p) if *p == cur => {
                        let Some(deref_res) = op.result else {
                            continue;
                        };
                        let mut deref_origin = origin.clone();
                        if deref_origin.raw_deref_loc.is_some() {
                            deref_origin.raw_deref_loc = Some(use_loc);
                        }
                        if !verify_erased_field_read(
                            func,
                            table,
                            interns,
                            index,
                            def_ops,
                            cell_single_write,
                            deref_res,
                            &deref_origin,
                            spec,
                        ) {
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

fn disqualify_adt_specs(
    by_adt: &BTreeMap<TypeId, Vec<CandidateSpec>>,
    opaque_adts: Option<&BTreeSet<TypeId>>,
    adt_ty: TypeId,
    disqualified: &mut BTreeSet<CandidateSpec>,
    disqualified_opaque: &mut BTreeSet<TypeId>,
) {
    if let Some(specs) = by_adt.get(&adt_ty) {
        for &spec in specs {
            disqualified.insert(spec);
        }
    }
    if opaque_adts.is_some_and(|set| set.contains(&adt_ty)) {
        disqualified_opaque.insert(adt_ty);
    }
}

fn check_boundary_ty_for_adts(
    table: &TypeTable,
    ty: TypeId,
    by_adt: &BTreeMap<TypeId, Vec<CandidateSpec>>,
    opaque_adts: Option<&BTreeSet<TypeId>>,
    disqualified: &mut BTreeSet<CandidateSpec>,
    disqualified_opaque: &mut BTreeSet<TypeId>,
) {
    let peeled = table.peeled(ty);
    disqualify_adt_specs(
        by_adt,
        opaque_adts,
        peeled,
        disqualified,
        disqualified_opaque,
    );
    if let Some(pt) = value::pointee_of(table, peeled) {
        let peeled_pt = table.peeled(pt);
        disqualify_adt_specs(
            by_adt,
            opaque_adts,
            peeled_pt,
            disqualified,
            disqualified_opaque,
        );
        if let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
            value::kind(table, peeled_pt)
        {
            disqualify_adt_specs(
                by_adt,
                opaque_adts,
                table.peeled(*elem),
                disqualified,
                disqualified_opaque,
            );
        }
    } else if let Some(TypeKind::Array { element, .. }) = value::kind(table, peeled) {
        disqualify_adt_specs(
            by_adt,
            opaque_adts,
            table.peeled(*element),
            disqualified,
            disqualified_opaque,
        );
    }
}

/// True iff `seed` (a ZST raw pointer cast from `*const/mut Adt`) only feeds integer address
/// extraction (`Cast`/`transmute` to `Integer`), pointer equality/order comparisons, or no-op
/// drops—never un-erasure back to a non-ZST pointer or escape.
fn zst_ptr_flows_only_to_addr_or_cmp(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    index: &PtrUseIndex,
    seed: ValueId,
) -> bool {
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
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == cur => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur
                        && matches!(
                            value::kind(table, table.peeled(*to)),
                            Some(TypeKind::Integer { .. })
                        ) => {}
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur && zst_raw_pointee(table, *to).is_some() => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if matches!(
                            interns.str(*name),
                            Some("transmute" | "transmute_unchecked")
                        ) && args.as_slice() == [cur]
                            && op.result.and_then(|r| func.ty(r)).is_some_and(|t| {
                                matches!(
                                    value::kind(table, table.peeled(t)),
                                    Some(TypeKind::Integer { .. })
                                )
                            }) => {}
                    OpKind::Binary {
                        op:
                            BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                            | BinaryOp::Cmp,
                        ..
                    } => {}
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

#[expect(
    clippy::too_many_arguments,
    reason = "checks pointer/transmute casts touching candidate ADTs using lazy per-function PtrUseIndex"
)]
fn check_cast_for_adts(
    func: &Func,
    interns: &Interns,
    idx: &mut Option<PtrUseIndex>,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
    op_res: Option<ValueId>,
    by_adt: &BTreeMap<TypeId, Vec<CandidateSpec>>,
    opaque_adts: Option<&BTreeSet<TypeId>>,
    disqualified: &mut BTreeSet<CandidateSpec>,
    disqualified_opaque: &mut BTreeSet<TypeId>,
) {
    let table = &interns.types;
    let peeled_from = table.peeled(from);
    let peeled_to = table.peeled(to);
    if kind == CastKind::Transmute && peeled_from != peeled_to {
        disqualify_adt_specs(
            by_adt,
            opaque_adts,
            peeled_from,
            disqualified,
            disqualified_opaque,
        );
        disqualify_adt_specs(
            by_adt,
            opaque_adts,
            peeled_to,
            disqualified,
            disqualified_opaque,
        );
    }
    let is_tracked = |adt: TypeId| {
        by_adt.contains_key(&adt) || opaque_adts.is_some_and(|set| set.contains(&adt))
    };
    if matches!(
        kind,
        CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
    ) {
        let from_pt = value::pointee_of(table, peeled_from).map(|t| table.peeled(t));
        let to_pt = value::pointee_of(table, peeled_to).map(|t| table.peeled(t));
        if let Some(fpt) = from_pt {
            if is_tracked(fpt) && to_pt != Some(fpt) {
                let to_is_int = matches!(
                    value::kind(table, peeled_to),
                    Some(TypeKind::Integer { .. })
                );
                let to_is_zst_addr_only = to_pt.is_some_and(|tpt| table.is_zst(tpt))
                    && op_res.is_some_and(|r| {
                        let index =
                            idx.get_or_insert_with(|| PtrUseIndex::build(func, table, interns));
                        zst_ptr_flows_only_to_addr_or_cmp(func, table, interns, index, r)
                    });
                if !to_is_int && !to_is_zst_addr_only {
                    disqualify_adt_specs(
                        by_adt,
                        opaque_adts,
                        fpt,
                        disqualified,
                        disqualified_opaque,
                    );
                }
            }
        }
        if let Some(tpt) = to_pt {
            if is_tracked(tpt) {
                if let Some(fpt) = from_pt {
                    if fpt != tpt {
                        let slice_or_arr_decay = matches!(
                            value::kind(table, fpt),
                            Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. })
                                if table.peeled(*elem) == tpt
                        );
                        if !slice_or_arr_decay {
                            disqualify_adt_specs(
                                by_adt,
                                opaque_adts,
                                tpt,
                                disqualified,
                                disqualified_opaque,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "verifies all construction, mutation, projection, read, cast, and FFI/Host ops against active candidate ADTs"
)]
pub(super) fn verify_stage2_chunk_specs(
    chunk_funcs: &[(&Func, &Interns)],
    active: &ActiveCandidates,
    opaque_adts: Option<&BTreeSet<TypeId>>,
) -> Stage2SpecChunk {
    let mut out = Stage2SpecChunk::default();
    for &(func, interns) in chunk_funcs {
        let table = &interns.types;
        let mut def_ops: Option<IndexVec<ValueId, Option<OpLoc>>> = None;
        let mut cell_single_write: Option<Vec<bool>> = None;
        let mut idx: Option<PtrUseIndex> = None;

        for (block_id, block) in func.blocks.iter_enumerated() {
            for (op_idx, op) in block.all_ops().enumerate() {
                let cur_loc = OpLoc {
                    block: block_id,
                    op_idx: op_idx as u32,
                };
                match &op.kind {
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } => {
                        if table.transparent_field(*ty).is_some() {
                            continue;
                        }
                        let adt_ty = table.peeled(*ty);
                        if opaque_adts.is_some_and(|set| set.contains(&adt_ty)) {
                            out.disqualified_opaque_adts.insert(adt_ty);
                        }
                        let Some(specs) = active.by_adt.get(&adt_ty) else {
                            continue;
                        };
                        for &spec in specs {
                            if spec.variant != *variant || out.disqualified_specs.contains(&spec) {
                                continue;
                            }
                            let ptr_idx = spec.ptr_fidx as usize;
                            let fn_idx = spec.fn_fidx as usize;
                            if active_field.is_some()
                                || fields.len() <= ptr_idx.max(fn_idx)
                                || func
                                    .ty(fields[ptr_idx])
                                    .and_then(|t| zst_raw_pointee(table, t))
                                    != Some(spec.zst_pointee)
                            {
                                out.disqualified_specs.insert(spec);
                                continue;
                            }
                            let defs = def_ops.get_or_insert_with(|| build_def_ops(func));
                            if let Some(callee) = trace_transmuted_fn_input(
                                func,
                                table,
                                interns,
                                defs,
                                fields[fn_idx],
                                spec.zst_pointee,
                            ) {
                                if callee.param_idx == spec.param_idx {
                                    out.recorded_callees.entry(spec).or_default().insert(callee);
                                    continue;
                                }
                            }
                            let csw = cell_single_write
                                .get_or_insert_with(|| build_cell_single_write(func));
                            let ptr_origin = trace_adt_field_origin(
                                func,
                                table,
                                defs,
                                csw,
                                fields[ptr_idx],
                                spec.adt_ty,
                                spec.variant,
                                spec.ptr_fidx,
                                true,
                            );
                            let fn_origin = trace_adt_field_origin(
                                func,
                                table,
                                defs,
                                csw,
                                fields[fn_idx],
                                spec.adt_ty,
                                spec.variant,
                                spec.fn_fidx,
                                true,
                            );
                            if !matches!(
                                (ptr_origin.as_ref(), fn_origin.as_ref()),
                                (Some(po), Some(fo)) if adt_origins_match(func, po, fo)
                            ) {
                                out.disqualified_specs.insert(spec);
                            }
                        }
                    }
                    OpKind::SetField {
                        base,
                        variant,
                        field,
                        ..
                    } => {
                        let Some(bty) = func.ty(*base) else { continue };
                        if table.transparent_field(bty).is_some() {
                            continue;
                        }
                        let peeled = table.peeled(bty);
                        if opaque_adts.is_some_and(|set| set.contains(&peeled)) {
                            out.disqualified_opaque_adts.insert(peeled);
                        }
                        if let Some(specs) = active.by_adt.get(&peeled) {
                            for &spec in specs {
                                if (variant.is_none() || *variant == Some(spec.variant))
                                    && (*field == spec.ptr_fidx || *field == spec.fn_fidx)
                                {
                                    out.disqualified_specs.insert(spec);
                                }
                            }
                        }
                    }
                    OpKind::SetDiscriminant { base, variant } => {
                        let Some(bty) = func.ty(*base) else { continue };
                        let peeled = table.peeled(bty);
                        if opaque_adts.is_some_and(|set| set.contains(&peeled)) {
                            out.disqualified_opaque_adts.insert(peeled);
                        }
                        if let Some(specs) = active.by_adt.get(&peeled) {
                            for &spec in specs {
                                if spec.variant == *variant {
                                    out.disqualified_specs.insert(spec);
                                }
                            }
                        }
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } => {
                        let Some(bty) = func.ty(*base) else { continue };
                        if table.transparent_field(bty).is_some() {
                            continue;
                        }
                        let peeled = table.peeled(bty);
                        if opaque_adts.is_some_and(|set| set.contains(&peeled)) {
                            out.disqualified_opaque_adts.insert(peeled);
                        }
                        let Some(specs) = active.by_adt.get(&peeled) else {
                            continue;
                        };
                        let v_idx = variant.unwrap_or(0);
                        for &spec in specs {
                            if spec.variant != v_idx
                                || spec.ptr_fidx != *field
                                || out.disqualified_specs.contains(&spec)
                            {
                                continue;
                            }
                            let Some(res) = op.result else { continue };
                            let defs = def_ops.get_or_insert_with(|| build_def_ops(func));
                            let csw = cell_single_write
                                .get_or_insert_with(|| build_cell_single_write(func));
                            let index =
                                idx.get_or_insert_with(|| PtrUseIndex::build(func, table, interns));
                            let origin = canonical_value_instance(func, table, defs, csw, *base);
                            if !verify_erased_field_read(
                                func, table, interns, index, defs, csw, res, &origin, spec,
                            ) {
                                out.disqualified_specs.insert(spec);
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root,
                        path,
                        mutable,
                    }
                    | OpKind::RawView {
                        root,
                        path,
                        mutable,
                    } if !path.is_empty() => {
                        let is_raw = matches!(&op.kind, OpKind::RawView { .. });
                        let Some(mut cur_ty) = (match *root {
                            Root::Value(v) => func.ty(v),
                            Root::Cell(c) => func.cells.get(c).map(|d| d.ty),
                        }) else {
                            continue;
                        };
                        let mut cur_variant: Option<u32> = None;
                        for (step_idx, proj) in path.iter().enumerate() {
                            match *proj {
                                Proj::Deref => {
                                    let Some(pt) = value::pointee_of(table, table.peeled(cur_ty))
                                    else {
                                        break;
                                    };
                                    cur_ty = pt;
                                    cur_variant = None;
                                }
                                Proj::Downcast { variant } => {
                                    cur_variant = Some(variant);
                                }
                                Proj::Field { field, ty } => {
                                    if table.transparent_field(cur_ty).is_none() {
                                        let peeled_cur = table.peeled(cur_ty);
                                        if opaque_adts.is_some_and(|set| set.contains(&peeled_cur))
                                        {
                                            out.disqualified_opaque_adts.insert(peeled_cur);
                                        }
                                        if let Some(specs) = active.by_adt.get(&peeled_cur) {
                                            let v_idx = cur_variant.unwrap_or(0);
                                            for &spec in specs {
                                                if spec.variant != v_idx
                                                    || (field != spec.ptr_fidx
                                                        && field != spec.fn_fidx)
                                                    || out.disqualified_specs.contains(&spec)
                                                {
                                                    continue;
                                                }
                                                let at_end = step_idx + 1 == path.len();
                                                if is_raw || *mutable || !at_end {
                                                    out.disqualified_specs.insert(spec);
                                                    continue;
                                                }
                                                if field == spec.ptr_fidx {
                                                    let Some(ref_res) = op.result else {
                                                        continue;
                                                    };
                                                    let defs = def_ops
                                                        .get_or_insert_with(|| build_def_ops(func));
                                                    let csw = cell_single_write.get_or_insert_with(
                                                        || build_cell_single_write(func),
                                                    );
                                                    let index = idx.get_or_insert_with(|| {
                                                        PtrUseIndex::build(func, table, interns)
                                                    });
                                                    let Some(origin) =
                                                        canonical_view_prefix_instance(
                                                            func,
                                                            table,
                                                            defs,
                                                            csw,
                                                            *root,
                                                            &path[..step_idx],
                                                            Some(cur_loc),
                                                        )
                                                    else {
                                                        out.disqualified_specs.insert(spec);
                                                        continue;
                                                    };
                                                    if !verify_erased_field_ref_borrow(
                                                        func, table, interns, index, defs, csw,
                                                        ref_res, &origin, spec,
                                                    ) {
                                                        out.disqualified_specs.insert(spec);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    cur_ty = ty;
                                    cur_variant = None;
                                }
                                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                                    let Some(
                                        TypeKind::Array { element, .. } | TypeKind::Slice(element),
                                    ) = value::kind(table, table.peeled(cur_ty))
                                    else {
                                        break;
                                    };
                                    cur_ty = *element;
                                    cur_variant = None;
                                }
                                Proj::Subslice { .. } => {
                                    cur_variant = None;
                                }
                            }
                        }
                    }
                    OpKind::Cast { kind, from, to, .. } => {
                        check_cast_for_adts(
                            func,
                            interns,
                            &mut idx,
                            *kind,
                            *from,
                            *to,
                            op.result,
                            &active.by_adt,
                            opaque_adts,
                            &mut out.disqualified_specs,
                            &mut out.disqualified_opaque_adts,
                        );
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if matches!(
                            interns.str(*name),
                            Some("transmute" | "transmute_unchecked")
                        ) && args.len() == 1 =>
                    {
                        if let (Some(from_ty), Some(to_ty)) =
                            (func.ty(args[0]), op.result.and_then(|r| func.ty(r)))
                        {
                            check_cast_for_adts(
                                func,
                                interns,
                                &mut idx,
                                CastKind::Transmute,
                                from_ty,
                                to_ty,
                                op.result,
                                &active.by_adt,
                                opaque_adts,
                                &mut out.disqualified_specs,
                                &mut out.disqualified_opaque_adts,
                            );
                        }
                    }
                    OpKind::Host { args, .. } => {
                        for v in args.iter().copied().chain(op.result) {
                            if let Some(ty) = func.ty(v) {
                                check_boundary_ty_for_adts(
                                    table,
                                    ty,
                                    &active.by_adt,
                                    opaque_adts,
                                    &mut out.disqualified_specs,
                                    &mut out.disqualified_opaque_adts,
                                );
                            }
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } if semantic.is_host()
                        || matches!(callee, RCallee::Foreign { .. } | RCallee::Runtime { .. }) =>
                    {
                        for v in args.iter().copied().chain(op.result) {
                            if let Some(ty) = func.ty(v) {
                                check_boundary_ty_for_adts(
                                    table,
                                    ty,
                                    &active.by_adt,
                                    opaque_adts,
                                    &mut out.disqualified_specs,
                                    &mut out.disqualified_opaque_adts,
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    out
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

#[expect(
    clippy::too_many_arguments,
    reason = "checks BorrowView field projections inside check_single_callee_step"
)]
fn check_callee_borrow_view(
    func: &Func,
    table: &TypeTable,
    index: &PtrUseIndex,
    cur: ValueId,
    seed_pt: TypeId,
    seed_is_zst: bool,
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
    if seed_is_zst || path.len() < 2 || !matches!(path[0], Proj::Deref) {
        return false;
    }
    let Some(res) = res else { return false };
    let start_pt = func
        .ty(cur)
        .and_then(|ty| value::pointee_of(table, ty))
        .unwrap_or(seed_pt);
    if is_safe_field_projection_after_deref(table, start_pt, &path[1..]) {
        if is_thin_sized_ref_or_raw_pointee(func, table, res) {
            queue.push(res);
            return true;
        }
        return !mutable && ref_only_reads_by_value(func, index, res);
    }
    !mutable
        && path[1..]
            .iter()
            .all(|pr| matches!(pr, Proj::Field { .. } | Proj::Downcast { .. }))
        && ref_only_reads_by_value(func, index, res)
}

fn check_callee_raw_view(
    func: &Func,
    table: &TypeTable,
    cur: ValueId,
    seed_pt: TypeId,
    path: &[Proj],
    res: Option<ValueId>,
    queue: &mut Vec<ValueId>,
) -> bool {
    let start_pt = func
        .ty(cur)
        .and_then(|ty| value::pointee_of(table, ty))
        .unwrap_or(seed_pt);
    if classify_raw_view_after_deref(table, start_pt, &path[1..])
        == RawViewDerefStep::TransparentOnly
    {
        let Some(res) = res else { return false };
        queue.push(res);
        return true;
    }
    if is_safe_field_projection_after_deref(table, start_pt, &path[1..]) {
        let Some(res) = res else { return false };
        if is_thin_sized_ref_or_raw_pointee(func, table, res) {
            queue.push(res);
            return true;
        }
    }
    false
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
                        if !check_callee_borrow_view(
                            func,
                            table,
                            index,
                            cur,
                            seed_pt,
                            seed_is_zst,
                            path,
                            *mutable,
                            op.result,
                            &mut queue,
                        ) {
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
                        if !check_callee_raw_view(
                            func, table, cur, seed_pt, path, op.result, &mut queue,
                        ) {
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

#[derive(Default)]
pub(super) struct Stage3Outputs {
    pub(super) ref_to_field_deps: BTreeMap<TypeId, BTreeSet<AdtFieldKey>>,
    pub(super) zst_to_field_deps: BTreeMap<TypeId, BTreeSet<AdtFieldKey>>,
    pub(super) erased_field_deps: Vec<(AdtFieldKey, TypeId, BTreeSet<AdtFieldSink>)>,
    pub(super) active_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    pub(super) disqualified_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    pub(super) ref_to_callee_deps: BTreeMap<TypeId, BTreeSet<(AdtFieldKey, ItemId)>>,
    pub(super) zst_to_callee_deps: BTreeMap<TypeId, BTreeSet<(AdtFieldKey, ItemId)>>,
    pub(super) erased_callee_deps: Vec<((AdtFieldKey, ItemId), TypeId, BTreeSet<AdtFieldSink>)>,
}

pub(super) fn run_erased_cast_stage3_with<L>(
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

pub(super) struct Stage4Inputs {
    pub(super) erased_cast_targets: BTreeSet<TypeId>,
    pub(super) ref_to_arith_raw_types: BTreeSet<TypeId>,
    pub(super) ref_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) zst_to_ref_deps: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) erased_ref_deps: Vec<(TypeId, TypeId, BTreeSet<AdtFieldSink>)>,
    pub(super) candidate_zsts: BTreeSet<TypeId>,
    pub(super) disqualified_zsts: BTreeSet<TypeId>,
    pub(super) zst_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) ref_to_zst_deps: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) active_keys: BTreeSet<AdtFieldKey>,
    pub(super) active_fn_fields: BTreeMap<AdtFieldKey, u32>,
    pub(super) disqualified_fields: BTreeSet<AdtFieldKey>,
    pub(super) ref_to_field_deps: BTreeMap<TypeId, BTreeSet<AdtFieldKey>>,
    pub(super) zst_to_field_deps: BTreeMap<TypeId, BTreeSet<AdtFieldKey>>,
    pub(super) erased_field_deps: Vec<(AdtFieldKey, TypeId, BTreeSet<AdtFieldSink>)>,
    pub(super) active_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    pub(super) disqualified_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    pub(super) ref_to_callee_deps: BTreeMap<TypeId, BTreeSet<(AdtFieldKey, ItemId)>>,
    pub(super) zst_to_callee_deps: BTreeMap<TypeId, BTreeSet<(AdtFieldKey, ItemId)>>,
    pub(super) erased_callee_deps: Vec<((AdtFieldKey, ItemId), TypeId, BTreeSet<AdtFieldSink>)>,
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

pub(super) fn solve_erased_cast_stage4(inputs: Stage4Inputs) -> ErasedCastFacts {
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

/// Arguments to [`JsCx::cast_pointer_sized`].
struct PointerCast {
    from_pointee: TypeId,
    to_pointee: TypeId,
    from: TypeId,
    to: TypeId,
    value: Expr,
    depth: u32,
    materialization: CastMaterialization,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CastMaterialization {
    AllowDeferred,
    Materialized,
    /// Inside a callback arrow (e.g. `pod_view` read/write closure): forbids deferred elision and
    /// outer-function mutable temporaries so the arrow stays pure and re-entrant.
    Callback,
}

impl CastMaterialization {
    fn nested(self) -> Self {
        match self {
            Self::Callback => Self::Callback,
            Self::AllowDeferred | Self::Materialized => Self::Materialized,
        }
    }
}

impl<'a> JsCx<'a> {
    /// `value as *const to_pointee` (`ptr.rs::cast_pointer`).
    pub fn cast_pointer(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
    ) -> Res<Expr> {
        if let Some(converted) = self.cast_str(from_pointee, to_pointee, value.clone()) {
            return converted;
        }
        self.cast_pointer_at(
            from_pointee,
            to_pointee,
            value,
            0,
            CastMaterialization::AllowDeferred,
        )
    }

    /// Like [`Self::cast_pointer`], but always materializes a real runtime pointer/view instead
    /// of emitting a deferred or elided carrier audited only for direct `OpKind::Cast` ops.
    pub(super) fn cast_pointer_materialized(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
    ) -> Res<Expr> {
        if let Some(converted) = self.cast_str(from_pointee, to_pointee, value.clone()) {
            return converted;
        }
        self.cast_pointer_at(
            from_pointee,
            to_pointee,
            value,
            0,
            CastMaterialization::Materialized,
        )
    }

    fn cast_pointer_at(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
        depth: u32,
        materialization: CastMaterialization,
    ) -> Res<Expr> {
        let table = self.table;
        if depth >= CAST_DEPTH {
            return Ok(self.zombie(format!(
                "mires cannot cast a pointer to `{}` into a pointer to `{}`",
                self.type_display(from_pointee),
                self.type_display(to_pointee),
            )));
        }
        let from = table.peeled(from_pointee);
        let to = table.peeled(to_pointee);
        if from == to {
            if table.crosses_transparent_union(from_pointee)
                && !table.crosses_transparent_union(to_pointee)
                && self.pod_flat_layout(to).is_none()
            {
                if let Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, _, dag)) =
                    self.classify_pod_byte_dag(to)
                {
                    return Ok(if materialization == CastMaterialization::Callback {
                        shim_call(ShimHelper::PodInitSlot, vec![value, dag])
                    } else {
                        self.emit_pod_init_slot_value_guarded(value, dag)
                    });
                }
                if let Some((_, _, dag)) = self.classify_pod_elem_dag_auto(to) {
                    return Ok(if materialization == CastMaterialization::Callback {
                        shim_call(ShimHelper::PodInitSlot, vec![value, dag])
                    } else {
                        self.emit_pod_init_slot_value_guarded(value, dag)
                    });
                }
            }
            return Ok(value);
        }
        if self.utf16_str_enabled()
            && crate::analysis::utf16_str::is_u16_slice_ty(table, from)
            && crate::analysis::utf16_str::is_u16_ty(table, to)
        {
            return Ok(ptr::slot(value, jsast::num(0)));
        }
        if table.is_zst(to) {
            // A slice of zero-sized elements holds them nowhere: its `buf` is the data pointer it
            // was built from, which is the one address every element has (`place.rs`,
            // `JsPlace::Unit`). `as_ptr`, `cast::<()>` and `addr_eq` all answer it.
            if let Some(TypeKind::Slice(element)) = value::kind(table, from) {
                if table.is_zst(*element) {
                    return Ok(ptr::slot_buf(value));
                }
            }
            // Casting a raw pointer to `*const ()` / `*mut ()` is not a dereference: a raw pointer
            // to an indirect aggregate or array may be null (`0`), dangling (`4`/`8`, e.g. empty
            // `Vec::as_mut_ptr()` passed into `NonNull::new_unchecked::precondition_check` under
            // `-Cdebug-assertions=on`), or point to uninitialized/one-past-the-end storage. Keep
            // the zero-cost `unwrap_rt_box` fast path for `&x as *const T as *const ()`, and route
            // general raw pointers through `__rt.erase_indirect` / `__rt.erase_array`.
            let reference = if self.soa_layout(from).is_none()
                && table.unsized_tail(from).is_none()
                && is_slot_pointee(table, from)
                && table.is_indirect(from)
            {
                match unwrap_rt_box(unwrap_offset_cond(value)) {
                    Ok((prefix, inner)) => sequenced_vec(prefix, inner),
                    Err(raw) => {
                        if let Some((element, length)) = self.flat_array_shape(from) {
                            let mut args = vec![
                                raw,
                                jsast::num(length as f64),
                                jsast::num(size_of(table, element).unwrap_or(0) as f64),
                            ];
                            if let Some(total) = size_of(table, from).filter(|&s| s > 1) {
                                args.push(jsast::num(total as f64));
                            }
                            shim_call(ShimHelper::EraseArray, args)
                        } else {
                            let mut args = vec![raw];
                            if let Some(size) = size_of(table, from).filter(|&s| s > 1) {
                                args.push(jsast::num(size as f64));
                            }
                            shim_call(ShimHelper::EraseIndirect, args)
                        }
                    }
                }
            } else if materialization == CastMaterialization::Callback {
                self.raw_to_ref_guarded_callback(from, value)
            } else {
                self.raw_to_ref(from, value)
            };
            let reference = if table.unsized_tail(from).is_some()
                || matches!(value::kind(table, from), Some(TypeKind::Dynamic { .. }))
            {
                jsast::member(reference, PTR)
            } else {
                reference
            };
            let (erase_ty, erase_pointee, is_slice_src) = match value::kind(table, from) {
                Some(TypeKind::Slice(element)) => (table.peeled(*element), *element, true),
                _ => (from, from_pointee, false),
            };
            if !is_slice_src && table.is_indirect(erase_ty) {
                if let Some(chain) = self.offset0_strict_prefix_chain(erase_ty) {
                    let chain = self.hoist_ptr_const("$np", chain);
                    return Ok(shim_call(ShimHelper::NotePrefix, vec![reference, chain]));
                }
            }
            return Ok(match size_of(table, erase_ty) {
                Some(size) if size > 1 && (is_slice_src || !table.is_indirect(erase_ty)) => {
                    let mut arguments = vec![reference, jsast::num(size as f64)];
                    if !table.is_indirect(erase_ty) {
                        if let Some(kind) = self.scalar_view_kind(erase_pointee) {
                            arguments.push(kind);
                        }
                    }
                    shim_call(ShimHelper::Erase, arguments)
                }
                _ => reference,
            });
        }
        if table.is_zst(from) {
            // Erasure can carry a scaled byte view or element size (`es`) through `*const ()`.
            // Restore its units just as a sized `aggregate_raw_ptr` does, rather than treating it as a reference.
            return Ok(match size_of(table, to) {
                Some(size) => {
                    let signed_byte = matches!(
                        value::kind(table, to),
                        Some(TypeKind::Integer {
                            signed: true,
                            width: IntWidth::W8,
                        })
                    );
                    RawPtrExpr::from_expr(value)
                        .thin(size, signed_byte)
                        .into_expr()
                }
                None => self.ref_to_raw(to, value),
            });
        }
        self.cast_pointer_sized(PointerCast {
            from_pointee,
            to_pointee,
            from,
            to,
            value,
            depth,
            materialization,
        })
    }

    fn cast_slice_to_slice(
        &mut self,
        from_element: TypeId,
        to_element: TypeId,
        value: Expr,
        depth: u32,
        materialization: CastMaterialization,
    ) -> Res<Expr> {
        let table = self.table;
        let from_el = table.peeled(from_element);
        let to_el = table.peeled(to_element);
        if let (Some(from_size), Some(to_size)) = (size_of(table, from_el), size_of(table, to_el)) {
            if from_size == to_size {
                if let Some(converted) = self.cast_equal_size_slice(from_el, to_el, &value) {
                    return Ok(converted);
                }
                if !table.is_indirect(from_el) && !table.is_indirect(to_el) {
                    if let Some(converted) = self.cast_same_width_direct_ptr_at(
                        from_element,
                        to_element,
                        from_el,
                        to_el,
                        from_size,
                        &value,
                        depth,
                    ) {
                        return converted;
                    }
                    // Same-width numeric float <-> integer slices (`*const [f32] <-> *const [u32]`)
                    // fall through to the fat-slice rebuild path below (`scale_scalar` +
                    // `unscale_scalar`) so TypedArray slices stay zero-copy while preserving `$l`.
                    let is_float_int_pair = matches!(
                        (DirectRepr::of(table, from_el), DirectRepr::of(table, to_el)),
                        (DirectRepr::Float(_), DirectRepr::Int { .. })
                            | (DirectRepr::Int { .. }, DirectRepr::Float(_))
                    );
                    if !is_float_int_pair
                        && !direct_reprs_differ(table, self.interns, self.pod_flat, from_el, to_el)
                    {
                        return Ok(value);
                    }
                } else if same_array_repr(table, self.pod_flat, from_el, to_el, 0)
                    || (table.is_indirect(from_el) == table.is_indirect(to_el)
                        && !is_struct_vs_array_pair(table, self.pod_flat, from_el, to_el)
                        && equal_size_tagged_enum_payload_key(table, from_el, to_el).is_none()
                        && !is_distinct_homogeneous_bytes_pair(
                            table,
                            self.interns,
                            self.pod_flat,
                            from_el,
                            to_el,
                        )
                        && !is_distinct_homogeneous_elems_pair(
                            table,
                            self.interns,
                            self.pod_flat,
                            from_el,
                            to_el,
                        )
                        && !has_distinct_indirect_field_shape(
                            table,
                            self.interns,
                            self.pod_flat,
                            from_el,
                            to_el,
                        ))
                {
                    return Ok(value);
                }
            }
        }
        // Different-sized or representation-changing raw slice pointer cast (`*const [u8] as
        // *const [u16]`, `*const [PairU32] as *const [PairI32]`, etc.): Rust preserves the slice
        // length metadata `$l` unchanged while converting the thin data pointer.
        let (setup, slice_expr, callback_arg) = if materialization == CastMaterialization::Callback
        {
            (None, jsast::id("$s"), Some(value))
        } else {
            let (setup, slice_expr) = self.reread(value, &[BUF, OFF, ptr::LEN]);
            (setup, slice_expr, None)
        };
        let slice = FatSliceExpr::from_expr(slice_expr);
        let thin = if table.is_zst(from_el) {
            slice.buf()
        } else {
            SlotExpr::new(slice.buf(), slice.off()).into_expr()
        };
        let inner_mat = if materialization == CastMaterialization::Callback {
            CastMaterialization::Callback
        } else {
            CastMaterialization::Materialized
        };
        let converted = match self.cast_scalar_reinterp_ptr(from_element, to_element, thin) {
            Ok(reinterp) => reinterp,
            Err(thin) => {
                self.cast_pointer_at(from_element, to_element, thin, depth + 1, inner_mat)?
            }
        };
        let len_expr = slice.len();
        let rebuilt = if table.is_zst(to_el) {
            FatSliceExpr::new(converted, jsast::num(0), len_expr).into_expr()
        } else {
            let c_id = jsast::id("$c");
            let l_id = jsast::id("$l");
            let is_obj = jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, c_id.clone(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, c_id.clone()),
                    jsast::string("object"),
                ),
            );
            let with_len = jsast::method_call(
                jsast::id("Object"),
                "assign",
                vec![
                    jsast::object(Vec::new()),
                    c_id.clone(),
                    jsast::object_of(vec![(ptr::LEN, l_id.clone())]),
                ],
            );
            jsast::call(
                jsast::arrow(
                    vec!["$c".to_owned(), "$l".to_owned()],
                    jsast::cond(is_obj, with_len, ptr::fat_slice(c_id, jsast::num(0), l_id)),
                ),
                vec![converted, len_expr],
            )
        };
        if let Some(arg) = callback_arg {
            Ok(jsast::call(
                jsast::arrow(vec!["$s".to_owned()], rebuilt),
                vec![arg],
            ))
        } else {
            Ok(sequenced(setup, rebuilt))
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "ordered pointer-cast matrix dispatch covering unsized tails, slices, arrays, direct/option views, and aggregates"
    )]
    fn cast_pointer_sized(&mut self, cast: PointerCast) -> Res<Expr> {
        let PointerCast {
            from_pointee,
            to_pointee,
            from,
            to,
            value,
            depth,
            materialization,
        } = cast;
        let table = self.table;
        let unsupported = |this: &mut Self| {
            Ok(this.zombie(format!(
                "mires cannot cast a pointer to `{}` into a pointer to `{}`",
                this.type_display(from_pointee),
                this.type_display(to_pointee),
            )))
        };
        if table.unsized_tail(to).is_some() {
            return self.reshape_to_tail(from, to, value);
        }
        if table.unsized_tail(from).is_some() {
            return Ok(jsast::member(value, PTR));
        }
        match (value::kind(table, from), value::kind(table, to)) {
            (Some(TypeKind::Slice(from_element)), Some(TypeKind::Slice(to_element))) => {
                return self.cast_slice_to_slice(
                    *from_element,
                    *to_element,
                    value,
                    depth,
                    materialization,
                );
            }
            (Some(TypeKind::Slice(element)), _) => {
                return self.cast_pointer_at(
                    *element,
                    to,
                    value,
                    depth + 1,
                    materialization.nested(),
                );
            }
            (Some(TypeKind::Dynamic { .. }), _) => {
                return Ok(shim_call(
                    ShimHelper::Unref,
                    vec![jsast::member(value, PTR)],
                ));
            }
            (_, Some(TypeKind::Slice(_) | TypeKind::Dynamic { .. })) => return unsupported(self),
            (Some(TypeKind::Foreign(_)), _) | (_, Some(TypeKind::Foreign(_))) => {
                // `extern type` pointers are thin opaque pointers with no layout in Rust; casting
                // to/from another thin pointer preserves the raw pointer representation as-is.
                return Ok(value);
            }
            _ => {}
        }
        let (Some(from_size), Some(to_size)) = (size_of(table, from), size_of(table, to)) else {
            return unsupported(self);
        };
        if same_array_repr(table, self.pod_flat, from, to, 0) {
            return Ok(value);
        }
        if self.ptr_world_of_expr(&value).is_world2_linear()
            && !table.is_indirect(from)
            && !table.is_indirect(to)
            && (from_size == 1 || self.scalar_view_kind(from_pointee).is_some())
            && (to_size == 1 || self.scalar_view_kind(to_pointee).is_some())
        {
            return Ok(value);
        }
        if let Some(reshaped) =
            self.try_cast_nested_array_reshape(from, to, from_size, to_size, &value)
        {
            return Ok(reshaped);
        }
        let is_vec_alloc_hook = matches!(
            self.items.get(&self.func.item).and_then(|e| e.standard),
            Some(
                mires_object::jir::semantic::StandardOperation::TypedAlloc
                    | mires_object::jir::semantic::StandardOperation::TypedRealloc
                    | mires_object::jir::semantic::StandardOperation::TypedDealloc
            )
        );
        if let Some(windowed) = self.cast_pointer_to_array(
            from_pointee,
            to_pointee,
            from,
            to,
            from_size,
            &value,
            is_vec_alloc_hook,
            depth,
            materialization,
        )? {
            return Ok(windowed);
        }
        if let Some((element, length)) = self.flat_array_shape(from) {
            if let Some(expr) = self.cast_array_pointer(
                &PointerCast {
                    from_pointee,
                    to_pointee,
                    from,
                    to,
                    value: value.clone(),
                    depth,
                    materialization,
                },
                element,
                length,
                is_vec_alloc_hook,
            )? {
                return Ok(expr);
            }
        }
        // Pointer-to-reference cast where the inner referents have distinct JS representations
        // (e.g. `generic_array::transmute::<&GenericArray<u8, N>, &[u8; N]>` casting
        // `*const (&GenericArray<u8, N>) -> *const (&[u8; N])`).
        if from_size == to_size && from_size == 4 {
            if let Some(view) = self.cast_ref_to_pod_byte_array(from, to, &value) {
                return Ok(view);
            }
        }
        if from_size == to_size && !table.is_indirect(from) && !table.is_indirect(to) {
            if let Some(converted) = self.cast_same_width_direct_ptr_at(
                from_pointee,
                to_pointee,
                from,
                to,
                from_size,
                &value,
                depth,
            ) {
                return converted;
            }
        }
        if from_size == 4 && to_size == 4 && (table.is_indirect(from) || table.is_indirect(to)) {
            if let Some(converted) = self.cast_tagged_ptr_option_view(from, to, &value, depth) {
                return converted;
            }
        }
        if from_size == to_size
            && table.is_indirect(from) == table.is_indirect(to)
            && (table.is_indirect(from)
                || !direct_reprs_differ(table, self.interns, self.pod_flat, from, to))
            && !is_struct_vs_array_pair(table, self.pod_flat, from, to)
            && equal_size_tagged_enum_payload_key(table, from, to).is_none()
            && !is_distinct_homogeneous_bytes_pair(table, self.interns, self.pod_flat, from, to)
            && !is_distinct_homogeneous_elems_pair(table, self.interns, self.pod_flat, from, to)
            && !has_distinct_indirect_field_shape(table, self.interns, self.pod_flat, from, to)
        {
            return Ok(value);
        }
        // Equal-size tagged-enum -> offset-0 payload pointer cast (e.g. `Option<String>::as_slice`
        // under `-O`, where rustc folds `(self as *const Option<String>).byte_add(0).cast::<String>()`
        // into a direct `*const Option<String> -> *const String` cast).
        if from_size == to_size {
            if let Some(key) = equal_size_tagged_enum_payload_key(table, from, to) {
                return Ok(shim_call(
                    ShimHelper::PodEnumPayload,
                    vec![value, self.field_key_expr(key)],
                ));
            }
        }
        // Uninitialized stack scratch buffer cast (e.g. `core::slice::rotate`'s
        // `MaybeUninit::<([usize; 32], [T; 0])>::uninit().as_mut_ptr() as *mut T`): when the
        // aggregate carries a `[T; 0]` alignment marker, check for uninitialized storage BEFORE
        // projecting offset-0 fields (otherwise `T = usize` would dereference `undefined[0]`) and
        // BEFORE byte-scaling (`T = u8`). Initialized values fall through to the exact normal cast.
        if table.is_indirect(from) && has_zero_len_array_of(table, from, to) {
            let p_id = jsast::id("$p");
            let fallback = self
                .cast_initialized_aggregate_ptr(
                    from_pointee,
                    to_pointee,
                    from,
                    to,
                    from_size,
                    to_size,
                    p_id,
                    depth,
                    false,
                    CastMaterialization::Materialized,
                )?
                .map(|body| jsast::arrow(vec!["$p".to_owned()], body))
                .unwrap_or_else(jsast::null);
            return Ok(shim_call(
                ShimHelper::UninitCast,
                vec![
                    value,
                    jsast::num(from_size as f64),
                    jsast::num(to_size as f64),
                    fallback,
                ],
            ));
        }
        if let Some(expr) = self.cast_initialized_aggregate_ptr(
            from_pointee,
            to_pointee,
            from,
            to,
            from_size,
            to_size,
            value.clone(),
            depth,
            materialization != CastMaterialization::Callback,
            materialization,
        )? {
            // For `MaybeUninit<Agg> -> *mut T` with no offset-0 prefix or equal-size POD view
            // (where `cast_initialized_aggregate_ptr` only matched byte-scaling), still allow
            // uninitialized scratch allocation while keeping initialized values on `scale`.
            if table.is_indirect(from)
                && table.crosses_transparent_union(from_pointee)
                && to_size == 1
                && !table.is_indirect(to)
                && !(materialization == CastMaterialization::AllowDeferred
                    && self.opts.is_optimized()
                    && self.all_scale_casts_flow_only_to_dealloc(from, to))
                && !matches!(
                    self.classify_pod_byte_dag(from),
                    Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
                )
                && !(!self.ptr_byte_view_of_expr(&value).elide_scale_scalar()
                    && matches!(
                        self.classify_pod_byte_dag(from),
                        Some((super::super::pod_codec::PodByteKind::PodScalars, _, _))
                    ))
                && self.reproject_to_field(from, to, &value, depth).is_none()
                && self.zero_offset_field(from, to).is_none()
            {
                let fallback = self
                    .cast_initialized_aggregate_ptr(
                        from_pointee,
                        to_pointee,
                        from,
                        to,
                        from_size,
                        to_size,
                        jsast::id("$p"),
                        depth,
                        false,
                        CastMaterialization::Materialized,
                    )?
                    .map(|body| jsast::arrow(vec!["$p".to_owned()], body))
                    .unwrap_or_else(jsast::null);
                return Ok(shim_call(
                    ShimHelper::UninitCast,
                    vec![
                        value,
                        jsast::num(from_size as f64),
                        jsast::num(to_size as f64),
                        fallback,
                    ],
                ));
            }
            return Ok(expr);
        }
        if table.is_indirect(from) && table.crosses_transparent_union(from_pointee) {
            return Ok(shim_call(
                ShimHelper::UninitCast,
                vec![
                    value,
                    jsast::num(from_size as f64),
                    jsast::num(to_size as f64),
                    jsast::null(),
                ],
            ));
        }
        unsupported(self)
    }

    /// Handles casts starting from a fixed-size `[T; N]` array pointer, checking container-of /
    /// field-back projections before unwindowing down to `T`.
    fn cast_array_pointer(
        &mut self,
        cast: &PointerCast,
        element: TypeId,
        length: u64,
        is_vec_alloc_hook: bool,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let rev_fields = self.nonzero_offset_fields(cast.to, Some(cast.from));
        if !rev_fields.is_empty() {
            if !(is_vec_alloc_hook && !table.crosses_transparent_union(cast.from_pointee)) {
                let mut leaf = table.peeled(element);
                while let Some((inner, _)) = self.flat_array_shape(leaf) {
                    leaf = table.peeled(inner);
                }
                if size_of(table, leaf) == Some(1) && !table.is_indirect(leaf) {
                    let unwindowed = WindowSlotExpr::from_expr(jsast::id("$p"))
                        .unwindow(length)
                        .into_expr();
                    if let Ok(fallback) = self.cast_pointer_at(
                        element,
                        cast.to,
                        unwindowed,
                        cast.depth + 1,
                        CastMaterialization::Callback,
                    ) {
                        let fallback_fn = self
                            .hoist_ptr_const("$uf", jsast::arrow(vec!["$p".to_owned()], fallback));
                        let pairs =
                            self.hoist_ptr_const("$fp", self.field_offset_pairs_expr(&rev_fields));
                        return Ok(Some(shim_call(
                            ShimHelper::UnprojectFieldOr,
                            vec![cast.value.clone(), pairs, fallback_fn],
                        )));
                    }
                }
            }
            return Ok(Some(shim_call(
                ShimHelper::UnprojectField,
                vec![
                    cast.value.clone(),
                    self.field_offset_pairs_expr(&rev_fields),
                ],
            )));
        }
        if !(is_vec_alloc_hook && !table.crosses_transparent_union(cast.from_pointee)) {
            let unwindowed = self
                .lower_unwindow_cx(WindowSlotExpr::from_expr(cast.value.clone()), length)
                .into_expr();
            return self
                .cast_pointer_at(
                    element,
                    cast.to,
                    unwindowed,
                    cast.depth + 1,
                    cast.materialization.nested(),
                )
                .map(Some);
        }
        Ok(None)
    }

    /// Lowers a raw array pointer (`*const/mut [E; N]`) to a JS array reference (`&[E; N]` /
    /// `&mut [E; N]`). When `opts.is_optimized()`, `!byte_views.raw_byte_derefs`, `E` is a
    /// TypedArray-eligible scalar, and the array reference SSA value(s) at this site (falling back
    /// to all `&[E; N]` references in `self.func`) are provably identity-free, emits a zero-Proxy
    /// `buf.subarray(off, off + N)` fast path with `__rt.array_ref` fallback.
    pub(in super::super) fn raw_array_to_ref(
        &mut self,
        pointee: TypeId,
        element: TypeId,
        length: u64,
        raw: Expr,
    ) -> Expr {
        self.raw_array_to_ref_for(pointee, element, length, raw, None)
    }

    pub(in super::super) fn raw_array_to_ref_for(
        &mut self,
        pointee: TypeId,
        element: TypeId,
        length: u64,
        raw: Expr,
        seed_vals: Option<&[ValueId]>,
    ) -> Expr {
        let elem_size = size_of(self.table, element).filter(|&s| s > 0);
        let fallback_args = |p: Expr| -> Expr {
            let mut args = vec![p, jsast::num(length as f64)];
            if let Some(es) = elem_size {
                args.push(jsast::num(es as f64));
            }
            shim_call(ShimHelper::ArrayRef, args)
        };
        let raw_summary = {
            let mut s = self.ptr_summary_of_expr(&raw);
            if let Some(seeds) = seed_vals {
                for &v in seeds {
                    s = s.join(self.ptr_summary_of_val(Some(v)));
                }
            }
            s
        };
        if !self.opts.is_optimized()
            || length == 0
            || raw_summary.byte_view.raw_byte_derefs()
            || (self.heap().isolated_raw_alloc_needs_byte_slice_ref()
                && raw_summary.may_be_raw_alloc)
        {
            return fallback_args(raw);
        }
        let Some((ctor, _)) = super::super::rvalue::typed_array_ctor(self.table, element) else {
            return fallback_args(raw);
        };
        let identity_free = if let Some(seeds) = seed_vals {
            !seeds.is_empty() && self.array_ref_values_identity_free(seeds)
        } else if let Some(inferred) = self.infer_raw_array_ref_seeds(pointee, &raw) {
            self.array_ref_values_identity_free(&inferred)
        } else {
            self.all_array_refs_identity_free(pointee)
        };
        if !identity_free {
            return fallback_args(raw);
        }
        let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
        if let Some((mut seq, buf_raw, off_raw)) = extract_window_slot(&raw, length) {
            let buf = if matches!(buf_raw, Expr::Ident(_)) {
                buf_raw
            } else {
                let (b_stmt, b_id) = self.temp(buf_raw);
                if let Stmt::ExprStmt(e) = b_stmt {
                    seq.push(e);
                }
                b_id
            };
            let off = if matches!(off_raw, Expr::Ident(_) | Expr::Num(_)) {
                off_raw
            } else {
                let (o_stmt, o_id) = self.temp(off_raw);
                if let Stmt::ExprStmt(e) = o_stmt {
                    seq.push(e);
                }
                o_id
            };
            let off_is_nonneg_num = matches!(off, Expr::Num(n) if n.is_finite() && n >= 0.0);
            let len_check = jsast::binary(
                BinOp::Le,
                offset_plus(&off, length),
                jsast::member(buf.clone(), "length"),
            );
            let cond = if off_is_nonneg_num {
                and(is_typed_array_of(&buf, ctor), len_check)
            } else {
                and(
                    and(
                        is_typed_array_of(&buf, ctor),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, off.clone()),
                            jsast::string("number"),
                        ),
                    ),
                    and(
                        jsast::binary(BinOp::Ge, off.clone(), jsast::num(0)),
                        len_check,
                    ),
                )
            };
            let sub = jsast::method_call(
                buf.clone(),
                "subarray",
                vec![off.clone(), offset_plus(&off, length)],
            );
            let fb = fallback_args(ptr::window_slot(buf, off, length));
            return sequenced_vec(seq, jsast::cond(cond, sub, fb));
        }
        if let Some(wpa) = extract_window_ptr_add(&raw) {
            let seq = wpa.prefix;
            let p = wpa.base;
            let c = wpa.count;
            let off_calc = jsast::binary(
                BinOp::Add,
                ptr::slot_off(p.clone()),
                jsast::binary(BinOp::Mul, c, ptr::slot_window(p.clone())),
            );
            let (off_assign_stmt, off_id) = self.temp(off_calc);
            let off_assign = match off_assign_stmt {
                Stmt::ExprStmt(e) => e,
                _ => unreachable!("invariant: JsCx::temp always returns Stmt::ExprStmt"),
            };
            let cond = and(
                and(
                    and(
                        jsast::binary(BinOp::StrictNe, p.clone(), jsast::null()),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, p.clone()),
                            jsast::string("object"),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictNe,
                        ptr::slot_window(p.clone()),
                        jsast::undefined(),
                    ),
                ),
                and(
                    and(
                        is_typed_array_of(&ptr::slot_buf(p.clone()), ctor),
                        and(
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::unary(UnOp::TypeOf, ptr::slot_off(p.clone())),
                                jsast::string("number"),
                            ),
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::unary(UnOp::TypeOf, ptr::slot_window(p.clone())),
                                jsast::string("number"),
                            ),
                        ),
                    ),
                    and(
                        jsast::binary(BinOp::Ge, off_assign, jsast::num(0)),
                        jsast::binary(
                            BinOp::Le,
                            offset_plus(&off_id, length),
                            jsast::member(ptr::slot_buf(p.clone()), "length"),
                        ),
                    ),
                ),
            );
            let sub = jsast::method_call(
                ptr::slot_buf(p),
                "subarray",
                vec![off_id.clone(), offset_plus(&off_id, length)],
            );
            let fb = fallback_args(wpa.fallback_slot);
            return sequenced_vec(seq, jsast::cond(cond, sub, fb));
        }
        let (p_setup, p) = self.reread(raw, &[BUF, OFF, ptr::WINDOW]);
        let cond = and(
            and(
                and(
                    jsast::binary(BinOp::StrictNe, p.clone(), jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, p.clone()),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_window(p.clone()),
                    jsast::undefined(),
                ),
            ),
            and(
                and(
                    is_typed_array_of(&ptr::slot_buf(p.clone()), ctor),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, ptr::slot_off(p.clone())),
                        jsast::string("number"),
                    ),
                ),
                and(
                    jsast::binary(BinOp::Ge, ptr::slot_off(p.clone()), jsast::num(0)),
                    jsast::binary(
                        BinOp::Le,
                        offset_plus(&ptr::slot_off(p.clone()), length),
                        jsast::member(ptr::slot_buf(p.clone()), "length"),
                    ),
                ),
            ),
        );
        let sub = jsast::method_call(
            ptr::slot_buf(p.clone()),
            "subarray",
            vec![
                ptr::slot_off(p.clone()),
                offset_plus(&ptr::slot_off(p.clone()), length),
            ],
        );
        let fb = fallback_args(p);
        sequenced(p_setup, jsast::cond(cond, sub, fb))
    }

    /// Whether the current cast originates in `core/src/slice/mod.rs` (`align_to` /
    /// `align_to_mut`), which validates alignment and whole-element bounds before casting.
    pub(super) fn is_slice_align_to_origin(&self) -> bool {
        self.current_fact()
            .and_then(|fact| self.interns.str(fact.file))
            .is_some_and(|file| file.ends_with("core/src/slice/mod.rs"))
    }

    /// Windows a thin pointer into a `*const/mut [E; N]` slot when `from` matches `E` or is a
    /// Equal-size distinct-shape nested array reshape (e.g. `nalgebra::ArrayStorage::reshape_generic`
    /// casting `[[f64; 2]; 3] -> [[f64; 3]; 2]`): unwindows to the shared leaf element and re-wraps
    /// via `__rt.pod_unelem_view`.
    fn try_cast_nested_array_reshape(
        &self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: &Expr,
    ) -> Option<Expr> {
        if from_size != to_size || from_size == 0 {
            return None;
        }
        let table = self.table;
        let (from_leaf, from_dims) = peel_nested_arrays(table, from)?;
        let (to_leaf, to_dims) = peel_nested_arrays(table, to)?;
        let from_total = from_dims
            .iter()
            .try_fold(1u64, |acc, &n| acc.checked_mul(n))?;
        let to_total = to_dims
            .iter()
            .try_fold(1u64, |acc, &n| acc.checked_mul(n))?;
        if from_leaf != to_leaf || from_dims == to_dims || from_total == 0 || from_total != to_total
        {
            return None;
        }
        // Outer-1 wrapping `[T; N] -> [[T; N]; 1]` (e.g. `slice::from_ref(&[u8; N])`) is a
        // trivial 1-element window handled by `cast_pointer_to_array` (`PodWindowSlot`), avoiding
        // a `PodUnelemView` Proxy (`JSON.stringify` + `Object.defineProperty`).
        if to_dims.first() == Some(&1) && to_dims[1..] == from_dims[..] {
            if let Some((element, _)) = self.flat_array_shape(to) {
                if same_array_repr(table, self.pod_flat, table.peeled(element), from, 0) {
                    return None;
                }
            }
        }
        let (count, dag) = super::super::pod_codec::classify_nested_array_elem_dag(
            table,
            self.interns,
            to,
            to_leaf,
        )?;
        let mut flat = value.clone();
        for len in from_dims {
            flat = WindowSlotExpr::from_expr(flat).unwindow(len).into_expr();
        }
        Some(shim_call(
            ShimHelper::PodUnelemView,
            vec![flat, jsast::num(count as f64), dag],
        ))
    }

    /// 1-byte pointer re-keyed to `E` (`ptr.rs::cast_pointer_to_array`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors PointerCast fields plus precomputed pointee size, hook flag, depth, and materialization"
    )]
    fn cast_pointer_to_array(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        value: &Expr,
        is_vec_alloc_hook: bool,
        depth: u32,
        materialization: CastMaterialization,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let Some((to_element, width)) = self.flat_array_shape(to) else {
            return Ok(None);
        };
        let element = table.peeled(to_element);
        let element_size = size_of(table, element);
        let same_elem = same_array_repr(table, self.pod_flat, element, from, 0);
        let keyed: Option<SlotExpr> = if same_elem {
            Some(SlotExpr::from_expr(value.clone()))
        } else if Some(from_size) == element_size
            && !table.is_indirect(from)
            && !table.is_indirect(element)
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            if let Some(converted) = self.cast_same_width_direct_ptr_at(
                from_pointee,
                to_element,
                from,
                element,
                from_size,
                value,
                depth,
            ) {
                Some(SlotExpr::from_expr(converted?))
            } else if from_size == 1 {
                Some(SlotExpr::from_expr(value.clone()))
            } else {
                None
            }
        } else if Some(from_size) == element_size
            && from_size > 0
            && (table.is_indirect(from) || table.is_indirect(element))
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            let z_len = self.state.zombies.len();
            let casted = self.cast_pointer_at(
                from_pointee,
                to_element,
                value.clone(),
                depth + 1,
                materialization.nested(),
            )?;
            if self.state.zombies.len() > z_len {
                self.state.zombies.truncate(z_len);
                None
            } else {
                Some(SlotExpr::from_expr(casted))
            }
        } else if from_size == 1
            && !table.is_indirect(from)
            && element_size.is_some()
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            let scaled = ScaledSlotExpr::from_expr(value.clone());
            let target_size = element_size.unwrap_or(1);
            let mk = self.zero_factory(element);
            if table.crosses_transparent_union(from_pointee) {
                let clone_arg = self.non_scalar_clone_arg(to_element);
                Some(scaled.unscale_uninit(target_size, mk, clone_arg))
            } else if let Some(kind) = self.scalar_view_kind(element) {
                Some(scaled.unscale_scalar(target_size, mk, kind, None))
            } else {
                let clone_arg = self.non_scalar_clone_arg(to_element);
                Some(scaled.unscale(target_size, mk, clone_arg, None))
            }
        } else if !self.ptr_byte_view_of_expr(value).elide_scale_scalar()
            && element_size == Some(1)
            && !table.is_indirect(element)
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            if let Some(TypeKind::Integer {
                signed,
                width: IntWidth::W8,
            }) = value::kind(table, element)
            {
                self.scalar_view_kind(from_pointee).map(|kind| {
                    SlotExpr::from_expr(
                        SlotExpr::from_expr(value.clone())
                            .scale_scalar(from_size, kind, *signed)
                            .into_expr(),
                    )
                })
            } else {
                None
            }
        } else {
            None
        };
        let Some(keyed) = keyed else {
            return Ok(None);
        };
        if width == 1 && same_elem {
            return Ok(Some(keyed.into_pod_window(None).into_expr()));
        }
        if !same_elem {
            return Ok(Some(keyed.into_pod_window(Some(width)).into_expr()));
        }
        Ok(Some(keyed.into_window(self, width).into_expr()))
    }

    /// Equal-size slice pointer conversion when element JS representations differ (e.g.
    /// `*const [GenericArray<u8, U64>] -> *const [[u8; 64]]` in `sha1::compress` or
    /// `*const [GenericArray<i32, U4>] -> *const [[i32; 4]]`).
    fn cast_equal_size_slice(&self, from_el: TypeId, to_el: TypeId, value: &Expr) -> Option<Expr> {
        let table = self.table;
        if from_el == to_el || same_array_repr(table, self.pod_flat, from_el, to_el, 0) {
            return None;
        }
        if self.pod_flat_layout(from_el).is_some() {
            return None;
        }
        if let Some((element, length)) = self.flat_array_shape(to_el) {
            let elem_ty = table.peeled(element);
            if !self.ptr_byte_view_of_expr(value).elide_scale_scalar() {
                if let Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) = value::kind(table, elem_ty)
                {
                    if let Some((
                        super::super::pod_codec::PodByteKind::HomogeneousBytes,
                        size,
                        dag,
                    )) = self.classify_pod_byte_dag(from_el)
                    {
                        let mut args = vec![value.clone(), jsast::num(size as f64), dag];
                        if *signed {
                            args.push(Expr::Bool(true));
                        }
                        return Some(shim_call(ShimHelper::PodByteArraySlice, args));
                    }
                }
            }
            if let Some((count, dag)) = self.classify_pod_elem_dag(from_el, elem_ty, false) {
                if count == length {
                    return Some(shim_call(
                        ShimHelper::PodElemArraySlice,
                        vec![value.clone(), jsast::num(count as f64), dag],
                    ));
                }
            }
        }
        None
    }

    /// Equal-size pointer-to-reference conversion when the pointed-to references name a
    /// homogeneous-byte or homogeneous-element aggregate vs an equal-size array (e.g.
    /// `generic_array::transmute::<&GenericArray<u8, U16>, &[u8; 16]>` or
    /// `generic_array::transmute::<&GenericArray<i32, U4>, &[i32; 4]>`).
    fn cast_ref_to_pod_byte_array(&self, from: TypeId, to: TypeId, value: &Expr) -> Option<Expr> {
        let table = self.table;
        let from_inner = table.peeled(value::pointee_of(table, from)?);
        let to_inner = table.peeled(value::pointee_of(table, to)?);
        if from_inner == to_inner
            || size_of(table, from_inner) != size_of(table, to_inner)
            || same_array_repr(table, self.pod_flat, from_inner, to_inner, 0)
        {
            return None;
        }
        let is_byte_array =
            |ty: TypeId| -> Option<bool> { self.flat_byte_shape(ty).map(|(signed, _)| signed) };
        if let Some(signed) = is_byte_array(to_inner) {
            if self.pod_flat_layout(from_inner).is_none() {
                if let Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                    self.classify_pod_byte_dag(from_inner)
                {
                    let mut args = vec![jsast::id("$v"), jsast::num(size as f64), dag];
                    if signed {
                        args.push(Expr::Bool(true));
                    }
                    let read = jsast::arrow(
                        vec!["$v".to_owned()],
                        shim_call(ShimHelper::PodByteArrayRef, args),
                    );
                    return Some(shim_call(
                        ShimHelper::PodView,
                        vec![value.clone(), read, jsast::null()],
                    ));
                }
            }
        }
        if is_byte_array(from_inner).is_some() && self.pod_flat_layout(to_inner).is_none() {
            if let Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                self.classify_pod_byte_dag(to_inner)
            {
                let read = jsast::arrow(
                    vec!["$v".to_owned()],
                    shim_call(
                        ShimHelper::PodUnbyteRef,
                        vec![jsast::id("$v"), jsast::num(size as f64), dag],
                    ),
                );
                return Some(shim_call(
                    ShimHelper::PodView,
                    vec![value.clone(), read, jsast::null()],
                ));
            }
        }
        if self.pod_flat_layout(from_inner).is_none() {
            if let Some((element, length)) = self.flat_array_shape(to_inner) {
                let elem_ty = table.peeled(element);
                if let Some((count, dag)) = self.classify_pod_elem_dag(from_inner, elem_ty, false) {
                    if count == length {
                        let read = jsast::arrow(
                            vec!["$v".to_owned()],
                            shim_call(
                                ShimHelper::PodElemArrayRef,
                                vec![jsast::id("$v"), jsast::num(count as f64), dag],
                            ),
                        );
                        return Some(shim_call(
                            ShimHelper::PodView,
                            vec![value.clone(), read, jsast::null()],
                        ));
                    }
                }
            }
        }
        if self.pod_flat_layout(to_inner).is_none() {
            if let Some((element, length)) = self.flat_array_shape(from_inner) {
                let elem_ty = table.peeled(element);
                if let Some((count, dag)) = self.classify_pod_elem_dag(to_inner, elem_ty, false) {
                    if count == length {
                        let read = jsast::arrow(
                            vec!["$v".to_owned()],
                            shim_call(
                                ShimHelper::PodUnelemRef,
                                vec![jsast::id("$v"), jsast::num(count as f64), dag],
                            ),
                        );
                        return Some(shim_call(
                            ShimHelper::PodView,
                            vec![value.clone(), read, jsast::null()],
                        ));
                    }
                }
            }
        }
        None
    }

    /// Lowers a 1-byte pointer cast (`*const/mut u8|i8 -> *const/mut To`) to `pod_unbyte_view`,
    /// `unscale_pod_scalar`, `unscale_uninit`, `unscale_scalar`, or `unscale`.
    pub(in super::super) fn unscale_byte_ptr_to(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        to: TypeId,
        to_size: u64,
        value: Expr,
    ) -> Expr {
        self.unscale_byte_ptr_to_inner(
            from_pointee,
            to_pointee,
            to,
            to_size,
            ScaledSlotExpr::from_expr(value),
            false,
        )
        .into_expr()
    }

    pub(super) fn unscale_byte_ptr_to_inner(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        to: TypeId,
        to_size: u64,
        value: ScaledSlotExpr,
        skip_zero_factory: bool,
    ) -> SlotExpr {
        let table = self.table;
        let elide_scale_scalar = self
            .ptr_byte_view_of_expr(value.as_expr())
            .elide_scale_scalar();
        let fp = (!elide_scale_scalar).then(|| type_fp(table, to));
        if !table.crosses_transparent_union(from_pointee)
            && self.scalar_view_kind(to_pointee).is_none()
            && self.pod_flat_layout(to).is_none()
        {
            if let Some((kind, size, dag)) = self.classify_pod_byte_dag(to) {
                if kind == super::super::pod_codec::PodByteKind::HomogeneousBytes
                    || (kind == super::super::pod_codec::PodByteKind::PodScalars
                        && !skip_zero_factory
                        && !elide_scale_scalar)
                {
                    return SlotExpr::from_expr(shim_call(
                        ShimHelper::PodUnbyteView,
                        vec![value.into_expr(), jsast::num(size as f64), dag],
                    ));
                }
            }
            if let Some((leaf_ty, count, dag)) = self.classify_pod_elem_dag_auto(to) {
                if count == 1 && value::size_of(table, leaf_ty) == Some(to_size) {
                    if let Some(kind) = self.scalar_view_kind(leaf_ty) {
                        return value.unscale_pod_scalar(to_size, 1, kind, dag, fp);
                    }
                }
            }
        }
        let mk = if skip_zero_factory {
            jsast::null()
        } else {
            self.zero_factory(to_pointee)
        };
        if table.crosses_transparent_union(from_pointee) {
            let clone_arg = self.non_scalar_clone_arg(to_pointee);
            value.unscale_uninit(to_size, mk, clone_arg)
        } else if let Some(kind) = self.scalar_view_kind(to_pointee) {
            value.unscale_scalar(to_size, mk, kind, fp)
        } else {
            let clone_arg = self.non_scalar_clone_arg(to_pointee);
            value.unscale(to_size, mk, clone_arg, fp)
        }
    }

    /// The optional clone argument handed to `__rt.scale` / `__rt.unscale` / `__rt.unscale_uninit`
    /// for non-scalar element types (`ptr.rs::non_scalar_clone_arg`).
    pub(super) fn non_scalar_clone_arg(&mut self, pointee: TypeId) -> Option<Expr> {
        if self.table.needs_clone(pointee) {
            let arrow = jsast::arrow(
                vec![CLONE_PARAM.to_string()],
                self.clone_value(pointee, jsast::id(CLONE_PARAM)),
            );
            Some(self.hoist_ptr_const("$cl", arrow))
        } else if self.table.is_indirect(pointee) {
            Some(Expr::Bool(true))
        } else {
            None
        }
    }

    /// Converts a raw pointer between two same-width direct (`!is_indirect`) element types
    /// whenever their JS value representations diverge (signed/unsigned integers of any width,
    /// `bool <-> u8/i8`, `FnPtr` / thin `RawPointer` / thin `Reference` <-> 32-bit integers or
    /// `f32` or each other, fieldless/niche enums <-> integers).
    ///
    /// Returns `None` when the two types already share the exact same JS value representation (or
    /// when a numeric float <-> int slice should take the TypedArray `scale_scalar` path).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors PointerCast fields plus bounded recursion depth for nested pointer-to-pointer views"
    )]
    fn cast_same_width_direct_ptr_at(
        &mut self,
        _from_pointee: TypeId,
        to_pointee: TypeId,
        from: TypeId,
        to: TypeId,
        size: u64,
        value: &Expr,
        depth: u32,
    ) -> Option<Res<Expr>> {
        let table = self.table;
        if from == to {
            return None;
        }
        let from_repr = DirectRepr::of(table, from);
        let to_repr = DirectRepr::of(table, to);
        match (from_repr, to_repr) {
            (
                DirectRepr::Int {
                    signed: s1,
                    bits: b1,
                },
                DirectRepr::Int {
                    signed: s2,
                    bits: b2,
                },
            ) if b1 == b2 => {
                if s1 == s2 {
                    return None;
                }
                if b1 == 8 {
                    return Some(Ok(shim_call(
                        ShimHelper::ByteSign,
                        vec![value.clone(), Expr::Bool(s2)],
                    )));
                }
                let (tag, unwrap_tag) = match (b1, s2) {
                    (16, true) => ("u16>i16", "i16>u16"),
                    (16, false) => ("i16>u16", "u16>i16"),
                    (32, true) => ("u32>i32", "i32>u32"),
                    (32, false) => ("i32>u32", "u32>i32"),
                    (64, true) => ("u64>i64", "i64>u64"),
                    (64, false) => ("i64>u64", "u64>i64"),
                    (128, true) => ("u128>i128", "i128>u128"),
                    (128, false) => ("i128>u128", "u128>i128"),
                    _ => return None,
                };
                Some(Ok(pod_view_direct_tagged(
                    value.clone(),
                    int_mask_arrow(s2, b1),
                    int_mask_arrow(s1, b1),
                    tag,
                    unwrap_tag,
                )))
            }
            (DirectRepr::Bool, DirectRepr::Bool) => None,
            (
                DirectRepr::Bool,
                DirectRepr::Int {
                    signed: to_s,
                    bits: 8,
                },
            ) => {
                if to_s {
                    Some(Ok(pod_view_direct(
                        value.clone(),
                        bool_to_byte_arrow(),
                        byte_to_bool_arrow(),
                    )))
                } else {
                    Some(Ok(pod_view_direct_tagged(
                        value.clone(),
                        bool_to_byte_arrow(),
                        byte_to_bool_arrow(),
                        "b2u",
                        "u2b",
                    )))
                }
            }
            (
                DirectRepr::Int {
                    signed: from_s,
                    bits: 8,
                },
                DirectRepr::Bool,
            ) => {
                if from_s {
                    Some(Ok(pod_view_direct(
                        value.clone(),
                        byte_to_bool_arrow(),
                        bool_to_byte_arrow(),
                    )))
                } else {
                    Some(Ok(shim_call(
                        ShimHelper::Unscale1Ind,
                        vec![
                            value.clone(),
                            jsast::arrow(Vec::new(), Expr::Bool(false)),
                            byte_to_bool_arrow(),
                            bool_to_byte_arrow(),
                            jsast::num(1),
                        ],
                    )))
                }
            }
            (DirectRepr::Float(b1), DirectRepr::Int { bits: b2, .. })
            | (DirectRepr::Int { bits: b1, .. }, DirectRepr::Float(b2))
                if b1 == b2 =>
            {
                // Pure integer types (`u32/i32/char/u64/i64`) are handled by `cast_scalar_reinterp_ptr`
                // (or fat-slice rebuild). Fieldless `EnumRepr::Number` enums fall through here.
                let is_num_enum = |ty: TypeId| {
                    matches!(
                        value::kind(table, ty),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        })
                    )
                };
                if is_num_enum(from) || is_num_enum(to) {
                    let rd = super::super::pod_codec::pod_transmute_arrow(self, from, to, true)?;
                    let wr = super::super::pod_codec::pod_transmute_arrow(self, to, from, true)
                        .map(wrap_pod_arrow_undef)
                        .unwrap_or_else(jsast::null);
                    return Some(Ok(pod_view_direct(
                        value.clone(),
                        wrap_pod_arrow_undef(rd),
                        wr,
                    )));
                }
                None
            }
            (DirectRepr::Other, _) | (_, DirectRepr::Other) => self.cast_same_width_other_direct(
                to_pointee, from, to, from_repr, to_repr, size, value, depth,
            ),
            _ => self.cast_same_width_ptr_or_fn_direct(from_repr, to_repr, value, depth),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive pairwise dispatch across thin/wide pointer, ref, fn-ptr, int32, and f32 same-width direct representations"
    )]
    fn cast_same_width_ptr_or_fn_direct(
        &mut self,
        from_repr: DirectRepr,
        to_repr: DirectRepr,
        value: &Expr,
        depth: u32,
    ) -> Option<Res<Expr>> {
        let table = self.table;
        match (from_repr, to_repr) {
            (
                DirectRepr::FnPtr,
                DirectRepr::Int {
                    signed: to_s,
                    bits: 32,
                },
            ) => {
                let (tag, unwrap_tag) = if to_s {
                    ("fn>i32", "i32>fn")
                } else {
                    ("fn>u32", "u32>fn")
                };
                Some(Ok(pod_view_direct_tagged(
                    value.clone(),
                    fn_to_int32_arrow(to_s),
                    int32_to_fn_arrow(to_s),
                    tag,
                    unwrap_tag,
                )))
            }
            (
                DirectRepr::Int {
                    signed: from_s,
                    bits: 32,
                },
                DirectRepr::FnPtr,
            ) => {
                let (tag, unwrap_tag) = if from_s {
                    ("i32>fn", "fn>i32")
                } else {
                    ("u32>fn", "fn>u32")
                };
                Some(Ok(pod_view_direct_tagged(
                    value.clone(),
                    int32_to_fn_arrow(from_s),
                    fn_to_int32_arrow(from_s),
                    tag,
                    unwrap_tag,
                )))
            }
            (
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                DirectRepr::Int {
                    signed: to_s,
                    bits: 32,
                },
            ) => {
                let is_ref = matches!(from_repr, DirectRepr::ThinRef { .. });
                let rd = self.thin_ptr_to_int32_arrow(pointee, is_ref, to_s);
                let wr = self.int32_to_thin_ptr_arrow(pointee, is_ref, to_s);
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (
                DirectRepr::Int {
                    signed: from_s,
                    bits: 32,
                },
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
            ) => {
                let is_ref = matches!(to_repr, DirectRepr::ThinRef { .. });
                let rd = self.int32_to_thin_ptr_arrow(pointee, is_ref, from_s);
                let wr = self.thin_ptr_to_int32_arrow(pointee, is_ref, from_s);
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (DirectRepr::ThinRawPtr { .. }, DirectRepr::FnPtr) => Some(Ok(pod_view_direct(
                value.clone(),
                raw_to_fn_arrow(),
                identity_arrow(),
            ))),
            (DirectRepr::FnPtr, DirectRepr::ThinRawPtr { .. }) => Some(Ok(pod_view_direct(
                value.clone(),
                identity_arrow(),
                raw_to_fn_arrow(),
            ))),
            (DirectRepr::ThinRef { pointee }, DirectRepr::FnPtr) => {
                if is_slot_pointee(table, pointee) && table.is_indirect(pointee) {
                    let rd = undef_guarded_arrow(|v| {
                        let raw = self.ref_value_to_raw(pointee, v);
                        let addr = self.ptr_addr(pointee, raw);
                        shim_call(
                            ShimHelper::ResolveAddr,
                            vec![jsast::u32_wrap(addr), jsast::num(1)],
                        )
                    });
                    let wr = undef_guarded_arrow(|v| {
                        let addr =
                            jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]));
                        self.int32_to_thin_ptr_expr(pointee, true, addr)
                    });
                    Some(Ok(pod_view_direct(value.clone(), rd, wr)))
                } else {
                    Some(Ok(pod_view_direct(
                        value.clone(),
                        raw_to_fn_arrow(),
                        identity_arrow(),
                    )))
                }
            }
            (DirectRepr::FnPtr, DirectRepr::ThinRef { pointee }) => {
                if is_slot_pointee(table, pointee) && table.is_indirect(pointee) {
                    let rd = undef_guarded_arrow(|v| {
                        let addr =
                            jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]));
                        self.int32_to_thin_ptr_expr(pointee, true, addr)
                    });
                    let wr = undef_guarded_arrow(|v| {
                        let raw = self.ref_value_to_raw(pointee, v);
                        let addr = self.ptr_addr(pointee, raw);
                        shim_call(
                            ShimHelper::ResolveAddr,
                            vec![jsast::u32_wrap(addr), jsast::num(1)],
                        )
                    });
                    Some(Ok(pod_view_direct(value.clone(), rd, wr)))
                } else {
                    Some(Ok(pod_view_direct(
                        value.clone(),
                        identity_arrow(),
                        raw_to_fn_arrow(),
                    )))
                }
            }
            (
                DirectRepr::ThinRef { pointee: p1 } | DirectRepr::ThinRawPtr { pointee: p1 },
                DirectRepr::ThinRef { pointee: p2 } | DirectRepr::ThinRawPtr { pointee: p2 },
            ) => {
                let from_is_ref = matches!(from_repr, DirectRepr::ThinRef { .. });
                let to_is_ref = matches!(to_repr, DirectRepr::ThinRef { .. });
                let v = jsast::id("$v");
                let rd_body = match self.convert_thin_ptr_value(
                    p1,
                    from_is_ref,
                    p2,
                    to_is_ref,
                    v.clone(),
                    depth,
                    false,
                ) {
                    Ok(ThinPtrConv::Convert(expr)) => expr,
                    Ok(ThinPtrConv::Identity | ThinPtrConv::Unsupported) => return None,
                    Err(err) => return Some(Err(err)),
                };
                let wr = match self.convert_thin_ptr_value(
                    p2,
                    to_is_ref,
                    p1,
                    from_is_ref,
                    v,
                    depth,
                    true,
                ) {
                    Ok(ThinPtrConv::Convert(expr)) => undef_guarded_expr_arrow(expr),
                    Ok(ThinPtrConv::Identity) => identity_arrow(),
                    Ok(ThinPtrConv::Unsupported) => jsast::null(),
                    Err(err) => return Some(Err(err)),
                };
                let rd = undef_guarded_expr_arrow(rd_body);
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (
                DirectRepr::WidePtr {
                    ty: from_ty,
                    pointee: p1,
                },
                DirectRepr::WidePtr {
                    ty: to_ty,
                    pointee: p2,
                },
            ) => {
                let v = jsast::id("$v");
                let rd_body = match self.convert_wide_ptr_value(
                    from_ty,
                    p1,
                    to_ty,
                    p2,
                    v.clone(),
                    depth,
                    false,
                ) {
                    Ok(ThinPtrConv::Convert(expr)) => expr,
                    Ok(ThinPtrConv::Identity | ThinPtrConv::Unsupported) => return None,
                    Err(err) => return Some(Err(err)),
                };
                let wr = match self.convert_wide_ptr_value(to_ty, p2, from_ty, p1, v, depth, true) {
                    Ok(ThinPtrConv::Convert(expr)) => undef_guarded_expr_arrow(expr),
                    Ok(ThinPtrConv::Identity) => identity_arrow(),
                    Ok(ThinPtrConv::Unsupported) => jsast::null(),
                    Err(err) => return Some(Err(err)),
                };
                let rd = undef_guarded_expr_arrow(rd_body);
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (DirectRepr::FnPtr, DirectRepr::Float(32)) => {
                let rd = undef_guarded_arrow(|v| {
                    let addr = jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]));
                    f32_from_u32_expr(addr)
                });
                let wr = undef_guarded_arrow(|v| {
                    let bits = u32_from_f32_expr(v);
                    shim_call(ShimHelper::ResolveAddr, vec![bits, jsast::num(1)])
                });
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (DirectRepr::Float(32), DirectRepr::FnPtr) => {
                let rd = undef_guarded_arrow(|v| {
                    let bits = u32_from_f32_expr(v);
                    shim_call(ShimHelper::ResolveAddr, vec![bits, jsast::num(1)])
                });
                let wr = undef_guarded_arrow(|v| {
                    let addr = jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]));
                    f32_from_u32_expr(addr)
                });
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                DirectRepr::Float(32),
            ) => {
                let is_ref = matches!(from_repr, DirectRepr::ThinRef { .. });
                let rd = {
                    let convert = |v: Expr| {
                        let raw = if is_ref {
                            self.ref_value_to_raw(pointee, v)
                        } else {
                            v
                        };
                        let addr = jsast::u32_wrap(self.ptr_addr(pointee, raw));
                        f32_from_u32_expr(addr)
                    };
                    if table.is_zst(pointee) {
                        jsast::arrow(vec!["$v".to_owned()], convert(jsast::id("$v")))
                    } else {
                        undef_guarded_arrow(convert)
                    }
                };
                let wr = undef_guarded_arrow(|v| {
                    let bits = u32_from_f32_expr(v);
                    self.int32_to_thin_ptr_expr(pointee, is_ref, bits)
                });
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (
                DirectRepr::Float(32),
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
            ) => {
                let is_ref = matches!(to_repr, DirectRepr::ThinRef { .. });
                let rd = undef_guarded_arrow(|v| {
                    let bits = u32_from_f32_expr(v);
                    self.int32_to_thin_ptr_expr(pointee, is_ref, bits)
                });
                let wr = {
                    let convert = |v: Expr| {
                        let raw = if is_ref {
                            self.ref_value_to_raw(pointee, v)
                        } else {
                            v
                        };
                        let addr = jsast::u32_wrap(self.ptr_addr(pointee, raw));
                        f32_from_u32_expr(addr)
                    };
                    if table.is_zst(pointee) {
                        jsast::arrow(vec!["$v".to_owned()], convert(jsast::id("$v")))
                    } else {
                        undef_guarded_arrow(convert)
                    }
                };
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            _ => None,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors cast_same_width_direct_ptr_at inputs for DirectRepr::Other dispatch"
    )]
    fn cast_same_width_other_direct(
        &mut self,
        to_pointee: TypeId,
        from: TypeId,
        to: TypeId,
        from_repr: DirectRepr,
        to_repr: DirectRepr,
        size: u64,
        value: &Expr,
        depth: u32,
    ) -> Option<Res<Expr>> {
        // `Option<NonNull<T>>` / `Option<&T>` / `Option<fn()>` (`NullNiche`/`SentinelNiche`) <->
        // another `Option<Ptr>` or `usize/isize/u32/i32/f32` / `*const T` / `&T` / `fn()`:
        // preserve live pointer slots while mapping `None <-> None/0` and adapting representation.
        if size == 4 {
            if let Some(res) =
                self.cast_ptr_option_pair_or_direct(from, to, from_repr, to_repr, value, depth)
            {
                return Some(res);
            }
        }
        let touches_raw_or_ref = matches!(
            from_repr,
            DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. } | DirectRepr::WidePtr { .. }
        ) || matches!(
            to_repr,
            DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. } | DirectRepr::WidePtr { .. }
        );
        if size == 1 {
            if let Some(zero) = self.non_byte_zero_factory(to_pointee) {
                if !touches_raw_or_ref {
                    if let Some(rd) =
                        super::super::pod_codec::pod_transmute_arrow(self, from, to, true)
                    {
                        let wr = super::super::pod_codec::pod_transmute_arrow(self, to, from, true)
                            .map(wrap_pod_arrow_undef)
                            .unwrap_or_else(jsast::null);
                        // Distinct string tag separates non-`bool` 1-byte direct types from
                        // `bool` (`1`) and from each other across 128-bit `TypeId`s.
                        let tag = format!("t:{:x}", to.0);
                        return Some(Ok(shim_call(
                            ShimHelper::Unscale1Ind,
                            vec![
                                value.clone(),
                                zero,
                                wrap_pod_arrow_undef(rd),
                                wr,
                                jsast::string(tag),
                            ],
                        )));
                    }
                }
                return Some(Ok(shim_call(
                    ShimHelper::Retype,
                    vec![value.clone(), jsast::num(1), zero],
                )));
            }
        }
        if !touches_raw_or_ref {
            if let Some(rd) = super::super::pod_codec::pod_transmute_arrow(self, from, to, true) {
                let wr = super::super::pod_codec::pod_transmute_arrow(self, to, from, true)
                    .map(wrap_pod_arrow_undef)
                    .unwrap_or_else(jsast::null);
                return Some(Ok(pod_view_direct(
                    value.clone(),
                    wrap_pod_arrow_undef(rd),
                    wr,
                )));
            }
        }
        None
    }

    /// Handles pointer-option casts where at least one side is an indirect tagged enum
    /// (`EnumRepr::Tag` / `EnumRepr::IntTag`, e.g. `Option<NonNull<T>>` / `Option<&T>` /
    /// `Option<fn()>` in `dev` mode or across exported boundaries).
    fn cast_tagged_ptr_option_view(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        depth: u32,
    ) -> Option<Res<Expr>> {
        let from_repr = if self.table.is_indirect(from) {
            DirectRepr::Other
        } else {
            DirectRepr::of(self.table, from)
        };
        let to_repr = if self.table.is_indirect(to) {
            DirectRepr::Other
        } else {
            DirectRepr::of(self.table, to)
        };
        self.cast_ptr_option_pair_or_direct(from, to, from_repr, to_repr, value, depth)
    }

    fn cast_ptr_option_pair_or_direct(
        &mut self,
        from: TypeId,
        to: TypeId,
        from_repr: DirectRepr,
        to_repr: DirectRepr,
        value: &Expr,
        depth: u32,
    ) -> Option<Res<Expr>> {
        let from_opt = ptr_option_info(self.table, self.interns, from);
        let to_opt = ptr_option_info(self.table, self.interns, to);
        let from_is_direct = !self.table.is_indirect(from);
        match (from_opt, to_opt) {
            (Some(opt1), Some(opt2)) => {
                self.cast_ptr_option_to_ptr_option(&opt1, &opt2, value, from_is_direct, depth)
            }
            (Some(opt), None) if !self.table.is_indirect(to) => {
                self.cast_ptr_option_to_direct(&opt, to_repr, value, false, from_is_direct, depth)
            }
            (None, Some(opt)) if !self.table.is_indirect(from) => {
                self.cast_ptr_option_to_direct(&opt, from_repr, value, true, from_is_direct, depth)
            }
            _ => None,
        }
    }

    /// Converts a single thin pointer value (`&T`, `&mut T`, `*const T`, `*mut T`) from
    /// `(from_pt, from_is_ref)` to `(to_pt, to_is_ref)` inside a callback arrow (`expr` is a
    /// non-`undefined`, non-`null` expression such as `$v`).
    #[expect(
        clippy::too_many_arguments,
        reason = "carries source/target pointee types, ref flags, callback expr, recursion depth, and rollback mode"
    )]
    fn convert_thin_ptr_value(
        &mut self,
        from_pt: TypeId,
        from_is_ref: bool,
        to_pt: TypeId,
        to_is_ref: bool,
        expr: Expr,
        depth: u32,
        speculative: bool,
    ) -> Res<ThinPtrConv> {
        let table = self.table;
        let from_is_slot_ref =
            from_is_ref && is_slot_pointee(table, from_pt) && table.is_indirect(from_pt);
        let to_is_slot_ref = to_is_ref && is_slot_pointee(table, to_pt) && table.is_indirect(to_pt);
        let k1 = table.peeled(from_pt);
        let k2 = table.peeled(to_pt);

        let raw_in = if from_is_slot_ref {
            self.ref_value_to_raw(from_pt, expr)
        } else {
            expr
        };

        let mut did_pointee_cast = false;
        let raw_out = if k1 == k2 {
            raw_in
        } else if depth >= CAST_DEPTH {
            if speculative {
                return Ok(ThinPtrConv::Unsupported);
            }
            let zombie = self.zombie(format!(
                "mires cannot cast a pointer to `{}` into a pointer to `{}`",
                self.type_display(from_pt),
                self.type_display(to_pt),
            ));
            return Ok(ThinPtrConv::Convert(zombie));
        } else if !table.is_indirect(k1)
            && !table.is_indirect(k2)
            && size_of(table, k1).is_some_and(|s| s > 0 && size_of(table, k2) == Some(s))
        {
            let s1 = size_of(table, k1).expect("checked non-zero size above");
            match self.cast_same_width_direct_ptr_at(from_pt, to_pt, k1, k2, s1, &raw_in, depth + 4)
            {
                Some(Ok(converted)) => {
                    did_pointee_cast = true;
                    converted
                }
                Some(Err(err)) => return Err(err),
                None => match self.cast_scalar_reinterp_ptr(from_pt, to_pt, raw_in.clone()) {
                    Ok(converted) => {
                        did_pointee_cast = true;
                        converted
                    }
                    Err(_) => {
                        if direct_reprs_differ(table, self.interns, self.pod_flat, k1, k2) {
                            let z_len = self.state.zombies.len();
                            let casted = self.cast_pointer_at(
                                from_pt,
                                to_pt,
                                raw_in.clone(),
                                depth + 4,
                                CastMaterialization::Callback,
                            )?;
                            if self.state.zombies.len() > z_len {
                                if speculative {
                                    self.state.zombies.truncate(z_len);
                                    return Ok(ThinPtrConv::Unsupported);
                                }
                                return Ok(ThinPtrConv::Convert(casted));
                            }
                            if casted != raw_in {
                                did_pointee_cast = true;
                            }
                            casted
                        } else {
                            raw_in
                        }
                    }
                },
            }
        } else {
            let z_len = self.state.zombies.len();
            let casted = self.cast_pointer_at(
                from_pt,
                to_pt,
                raw_in.clone(),
                depth + 4,
                CastMaterialization::Callback,
            )?;
            if self.state.zombies.len() > z_len {
                if speculative {
                    self.state.zombies.truncate(z_len);
                    return Ok(ThinPtrConv::Unsupported);
                }
                // Fail closed on unsupported nested pointee conversions rather than dropping the
                // zombie and silently reusing an incompatible JS representation.
                return Ok(ThinPtrConv::Convert(casted));
            } else if casted == raw_in {
                raw_in
            } else {
                did_pointee_cast = true;
                casted
            }
        };

        if !did_pointee_cast && from_is_slot_ref == to_is_slot_ref {
            return Ok(ThinPtrConv::Identity);
        }

        let out = if to_is_slot_ref {
            self.raw_to_ref_guarded_callback(to_pt, raw_out)
        } else {
            raw_out
        };
        Ok(ThinPtrConv::Convert(out))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "carries source/target wide pointer types, pointees, callback expr, recursion depth, and rollback mode"
    )]
    fn convert_wide_ptr_value(
        &mut self,
        from_ty: TypeId,
        from_pt: TypeId,
        to_ty: TypeId,
        to_pt: TypeId,
        expr: Expr,
        depth: u32,
        speculative: bool,
    ) -> Res<ThinPtrConv> {
        let table = self.table;
        if table.peeled(from_ty) == table.peeled(to_ty) {
            return Ok(ThinPtrConv::Identity);
        }
        let k1 = table.peeled(from_pt);
        let k2 = table.peeled(to_pt);
        let bstr_from_slice = |slice_expr: Expr| -> Expr {
            if matches!(slice_expr, Expr::Ident(_)) {
                shim_call(
                    ShimHelper::BstrOf,
                    vec![
                        ptr::slot_buf(slice_expr.clone()),
                        ptr::slot_off(slice_expr.clone()),
                        ptr::slot_len(slice_expr),
                    ],
                )
            } else {
                let s = jsast::id("$s");
                jsast::call(
                    jsast::arrow(
                        vec!["$s".to_owned()],
                        shim_call(
                            ShimHelper::BstrOf,
                            vec![
                                ptr::slot_buf(s.clone()),
                                ptr::slot_off(s.clone()),
                                ptr::slot_len(s),
                            ],
                        ),
                    ),
                    vec![slice_expr],
                )
            }
        };
        match (value::kind(table, k1), value::kind(table, k2)) {
            (Some(TypeKind::Slice(e1)), Some(TypeKind::Slice(e2))) => {
                let mut visited = BTreeSet::new();
                if !pointee_reprs_differ(
                    table,
                    self.interns,
                    self.pod_flat,
                    *e1,
                    *e2,
                    0,
                    &mut visited,
                ) {
                    return Ok(ThinPtrConv::Identity);
                }
                if depth >= CAST_DEPTH {
                    if speculative {
                        return Ok(ThinPtrConv::Unsupported);
                    }
                    let zombie = self.zombie(format!(
                        "mires cannot cast a pointer to `{}` into a pointer to `{}`",
                        self.type_display(from_pt),
                        self.type_display(to_pt),
                    ));
                    return Ok(ThinPtrConv::Convert(zombie));
                }
                let z_len = self.state.zombies.len();
                let casted = self.cast_slice_to_slice(
                    *e1,
                    *e2,
                    expr.clone(),
                    depth + 4,
                    CastMaterialization::Callback,
                )?;
                if self.state.zombies.len() > z_len {
                    if speculative {
                        self.state.zombies.truncate(z_len);
                        return Ok(ThinPtrConv::Unsupported);
                    }
                    return Ok(ThinPtrConv::Convert(casted));
                }
                if casted == expr {
                    Ok(ThinPtrConv::Identity)
                } else {
                    Ok(ThinPtrConv::Convert(casted))
                }
            }
            (Some(TypeKind::Str), Some(TypeKind::Str)) => {
                let from_fat = self.is_fat_str_ptr(from_ty);
                let to_fat = self.is_fat_str_ptr(to_ty);
                match (from_fat, to_fat) {
                    (a, b) if a == b => Ok(ThinPtrConv::Identity),
                    (false, true) => Ok(ThinPtrConv::Convert(self.str_to_bytes(expr))),
                    (true, false) => Ok(ThinPtrConv::Convert(bstr_from_slice(expr))),
                    _ => unreachable!(),
                }
            }
            (Some(TypeKind::Str), Some(TypeKind::Slice(e2))) => {
                let Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) = value::kind(table, table.peeled(*e2))
                else {
                    return Ok(ThinPtrConv::Unsupported);
                };
                let bytes = if self.is_fat_str_ptr(from_ty) {
                    expr
                } else {
                    self.str_to_bytes(expr)
                };
                if *signed {
                    Ok(ThinPtrConv::Convert(shim_call(
                        ShimHelper::ByteSign,
                        vec![bytes, Expr::Bool(true)],
                    )))
                } else if self.is_fat_str_ptr(from_ty) {
                    Ok(ThinPtrConv::Identity)
                } else {
                    Ok(ThinPtrConv::Convert(bytes))
                }
            }
            (Some(TypeKind::Slice(e1)), Some(TypeKind::Str)) => {
                let Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) = value::kind(table, table.peeled(*e1))
                else {
                    return Ok(ThinPtrConv::Unsupported);
                };
                let u8_slice = if *signed {
                    shim_call(ShimHelper::ByteSign, vec![expr, Expr::Bool(false)])
                } else {
                    expr
                };
                if self.is_fat_str_ptr(to_ty) {
                    if *signed {
                        Ok(ThinPtrConv::Convert(u8_slice))
                    } else {
                        Ok(ThinPtrConv::Identity)
                    }
                } else {
                    Ok(ThinPtrConv::Convert(bstr_from_slice(u8_slice)))
                }
            }
            (
                Some(TypeKind::Dynamic { principal: pr1, .. }),
                Some(TypeKind::Dynamic { principal: pr2, .. }),
            ) if pr1.is_some() && pr1 == pr2 => Ok(ThinPtrConv::Identity),
            _ => Ok(ThinPtrConv::Unsupported),
        }
    }

    fn convert_direct_ptr_or_fn(
        &mut self,
        from: DirectRepr,
        to: DirectRepr,
        expr: Expr,
        depth: u32,
        speculative: bool,
    ) -> Res<ThinPtrConv> {
        let table = self.table;
        match (from, to) {
            (DirectRepr::FnPtr, DirectRepr::FnPtr)
            | (DirectRepr::FnPtr, DirectRepr::ThinRawPtr { .. }) => Ok(ThinPtrConv::Identity),
            (DirectRepr::ThinRawPtr { .. }, DirectRepr::FnPtr) => Ok(ThinPtrConv::Convert(
                shim_call(ShimHelper::ResolveAddr, vec![expr, jsast::num(1)]),
            )),
            (DirectRepr::ThinRef { pointee }, DirectRepr::FnPtr) => {
                if is_slot_pointee(table, pointee) && table.is_indirect(pointee) {
                    let raw = self.ref_value_to_raw(pointee, expr);
                    let addr = jsast::u32_wrap(self.ptr_addr(pointee, raw));
                    Ok(ThinPtrConv::Convert(shim_call(
                        ShimHelper::ResolveAddr,
                        vec![addr, jsast::num(1)],
                    )))
                } else {
                    Ok(ThinPtrConv::Convert(shim_call(
                        ShimHelper::ResolveAddr,
                        vec![expr, jsast::num(1)],
                    )))
                }
            }
            (DirectRepr::FnPtr, DirectRepr::ThinRef { pointee }) => {
                if is_slot_pointee(table, pointee) && table.is_indirect(pointee) {
                    let addr =
                        jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![expr, jsast::num(1)]));
                    Ok(ThinPtrConv::Convert(
                        self.int32_to_thin_ptr_expr(pointee, true, addr),
                    ))
                } else {
                    Ok(ThinPtrConv::Identity)
                }
            }
            (
                DirectRepr::ThinRawPtr { pointee: p1 } | DirectRepr::ThinRef { pointee: p1 },
                DirectRepr::ThinRawPtr { pointee: p2 } | DirectRepr::ThinRef { pointee: p2 },
            ) => self.convert_thin_ptr_value(
                p1,
                matches!(from, DirectRepr::ThinRef { .. }),
                p2,
                matches!(to, DirectRepr::ThinRef { .. }),
                expr,
                depth,
                speculative,
            ),
            _ => Ok(ThinPtrConv::Unsupported),
        }
    }

    fn convert_ptr_option_to_other_non_null(
        &mut self,
        opt: &PtrOptionInfo,
        other: DirectRepr,
        v: Expr,
        depth: u32,
        speculative: bool,
    ) -> Res<Option<Expr>> {
        match (opt.payload, other) {
            (DirectRepr::FnPtr, DirectRepr::Int { signed, bits: 32 }) => Ok(Some(value::mask(
                IntRepr::Number,
                signed,
                32,
                shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]),
            ))),
            (
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                DirectRepr::Int { signed, bits: 32 },
            ) => {
                let raw = if matches!(opt.payload, DirectRepr::ThinRef { .. }) {
                    self.ref_value_to_raw(pointee, v)
                } else {
                    v
                };
                Ok(Some(value::mask(
                    IntRepr::Number,
                    signed,
                    32,
                    self.ptr_addr(pointee, raw),
                )))
            }
            (DirectRepr::FnPtr, DirectRepr::Float(32)) => {
                let addr = jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]));
                Ok(Some(f32_from_u32_expr(addr)))
            }
            (
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                DirectRepr::Float(32),
            ) => {
                let raw = if matches!(opt.payload, DirectRepr::ThinRef { .. }) {
                    self.ref_value_to_raw(pointee, v)
                } else {
                    v
                };
                let addr = jsast::u32_wrap(self.ptr_addr(pointee, raw));
                Ok(Some(f32_from_u32_expr(addr)))
            }
            (
                DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
                DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
            ) => match self.convert_direct_ptr_or_fn(
                opt.payload,
                other,
                v.clone(),
                depth,
                speculative,
            )? {
                ThinPtrConv::Identity => Ok(Some(v)),
                ThinPtrConv::Convert(expr) => Ok(Some(expr)),
                ThinPtrConv::Unsupported => Ok(None),
            },
            _ => Ok(None),
        }
    }

    fn convert_other_to_ptr_option_non_null(
        &mut self,
        opt: &PtrOptionInfo,
        other: DirectRepr,
        v: Expr,
        depth: u32,
        speculative: bool,
    ) -> Res<Option<Expr>> {
        match (other, opt.payload) {
            (DirectRepr::Int { signed, bits: 32 }, DirectRepr::FnPtr) => {
                let u = if signed { jsast::u32_wrap(v) } else { v };
                Ok(Some(shim_call(
                    ShimHelper::ResolveAddr,
                    vec![u, jsast::num(1)],
                )))
            }
            (
                DirectRepr::Int { signed, bits: 32 },
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
            ) => {
                let u = if signed { jsast::u32_wrap(v) } else { v };
                Ok(Some(self.int32_to_thin_ptr_expr(
                    pointee,
                    matches!(opt.payload, DirectRepr::ThinRef { .. }),
                    u,
                )))
            }
            (DirectRepr::Float(32), DirectRepr::FnPtr) => {
                let bits = u32_from_f32_expr(v);
                Ok(Some(shim_call(
                    ShimHelper::ResolveAddr,
                    vec![bits, jsast::num(1)],
                )))
            }
            (
                DirectRepr::Float(32),
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
            ) => {
                let bits = u32_from_f32_expr(v);
                Ok(Some(self.int32_to_thin_ptr_expr(
                    pointee,
                    matches!(opt.payload, DirectRepr::ThinRef { .. }),
                    bits,
                )))
            }
            (
                DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
                DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
            ) => match self.convert_direct_ptr_or_fn(
                other,
                opt.payload,
                v.clone(),
                depth,
                speculative,
            )? {
                ThinPtrConv::Identity => Ok(Some(v)),
                ThinPtrConv::Convert(expr) => Ok(Some(expr)),
                ThinPtrConv::Unsupported => Ok(None),
            },
            _ => Ok(None),
        }
    }

    fn cast_ptr_option_to_ptr_option(
        &mut self,
        from_opt: &PtrOptionInfo,
        to_opt: &PtrOptionInfo,
        value: &Expr,
        from_is_direct: bool,
        depth: u32,
    ) -> Option<Res<Expr>> {
        let same_shell =
            from_opt.repr == to_opt.repr && from_opt.some_field_key == to_opt.some_field_key;
        let v = jsast::id("$v");
        let rd_payload_in = from_opt.extract_payload(v.clone());
        let rd_payload = match self.convert_direct_ptr_or_fn(
            from_opt.payload,
            to_opt.payload,
            rd_payload_in.clone(),
            depth,
            false,
        ) {
            Ok(ThinPtrConv::Identity) => {
                if same_shell {
                    return None;
                }
                rd_payload_in
            }
            Ok(ThinPtrConv::Convert(expr)) => expr,
            Ok(ThinPtrConv::Unsupported) => {
                if same_shell {
                    return None;
                }
                rd_payload_in
            }
            Err(err) => return Some(Err(err)),
        };
        let wr_payload_in = to_opt.extract_payload(v.clone());
        let (wr, wr_writable) = match self.convert_direct_ptr_or_fn(
            to_opt.payload,
            from_opt.payload,
            wr_payload_in.clone(),
            depth,
            true,
        ) {
            Ok(ThinPtrConv::Identity) => {
                if same_shell {
                    (identity_arrow(), true)
                } else {
                    (
                        undef_guarded_expr_arrow(jsast::cond(
                            to_opt.is_none_cond(v.clone()),
                            from_opt.none_expr(),
                            from_opt.some_expr(wr_payload_in),
                        )),
                        true,
                    )
                }
            }
            Ok(ThinPtrConv::Convert(expr)) => (
                undef_guarded_expr_arrow(jsast::cond(
                    to_opt.is_none_cond(v.clone()),
                    from_opt.none_expr(),
                    from_opt.some_expr(expr),
                )),
                true,
            ),
            Ok(ThinPtrConv::Unsupported) => (jsast::null(), false),
            Err(err) => return Some(Err(err)),
        };
        let rd_body = jsast::cond(
            from_opt.is_none_cond(v),
            to_opt.none_expr(),
            to_opt.some_expr(rd_payload),
        );
        let rd = if wr_writable {
            to_opt.wrap_read_arrow_if_tagged(rd_body)
        } else {
            undef_guarded_expr_arrow(rd_body)
        };
        Some(Ok(pod_view_maybe_direct(
            value.clone(),
            rd,
            wr,
            from_is_direct,
        )))
    }

    fn cast_ptr_option_to_direct(
        &mut self,
        opt: &PtrOptionInfo,
        other: DirectRepr,
        value: &Expr,
        reverse: bool,
        from_is_direct: bool,
        depth: u32,
    ) -> Option<Res<Expr>> {
        let v = jsast::id("$v");
        let opt_to_other_body = match self.convert_ptr_option_to_other_non_null(
            opt,
            other,
            opt.extract_payload(v.clone()),
            depth,
            reverse,
        ) {
            Ok(body) => body,
            Err(err) => return Some(Err(err)),
        };
        let other_to_opt_body =
            match self.convert_other_to_ptr_option_non_null(opt, other, v.clone(), depth, !reverse)
            {
                Ok(body) => body,
                Err(err) => return Some(Err(err)),
            };
        let opt_to_other = opt_to_other_body.map(|body| {
            undef_guarded_expr_arrow(jsast::cond(
                opt.is_none_cond(v.clone()),
                jsast::num(0),
                body,
            ))
        });
        let other_to_opt_raw = other_to_opt_body.map(|body| {
            let is_zero_or_null = other_is_none_cond(other, v);
            jsast::cond(is_zero_or_null, opt.none_expr(), opt.some_expr(body))
        });
        let (rd, wr) = if reverse {
            let rd_body = other_to_opt_raw?;
            let (wr, wr_writable) = match opt_to_other {
                Some(w) => (w, true),
                None => (jsast::null(), false),
            };
            let rd = if wr_writable {
                opt.wrap_read_arrow_if_tagged(rd_body)
            } else {
                undef_guarded_expr_arrow(rd_body)
            };
            (rd, wr)
        } else {
            (
                opt_to_other?,
                other_to_opt_raw
                    .map(undef_guarded_expr_arrow)
                    .unwrap_or_else(jsast::null),
            )
        };
        Some(Ok(pod_view_maybe_direct(
            value.clone(),
            rd,
            wr,
            from_is_direct,
        )))
    }

    /// Converts a single same-width field value (`from_ty -> to_ty`) inside a structural
    /// equal-size aggregate view callback (`cast_equal_size_structural_struct_ptr`).
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches same-width field conversions across pointer options, direct scalars/ptrs/slices, and POD fallbacks"
    )]
    pub(super) fn convert_same_width_field_value(
        &mut self,
        from_ty: TypeId,
        to_ty: TypeId,
        expr: Expr,
        depth: u32,
        speculative: bool,
        on_write: Option<&Expr>,
    ) -> Res<ThinPtrConv> {
        let table = self.table;
        let from = table.peeled(from_ty);
        let to = table.peeled(to_ty);
        if from == to || (table.is_zst(from) && table.is_zst(to)) {
            return Ok(ThinPtrConv::Identity);
        }
        let from_ind = table.is_indirect(from);
        let to_ind = table.is_indirect(to);
        if !from_ind
            && !to_ind
            && !direct_reprs_differ(table, self.interns, self.pod_flat, from, to)
        {
            return Ok(ThinPtrConv::Identity);
        }
        if from_ind
            && to_ind
            && !is_struct_vs_array_pair(table, self.pod_flat, from, to)
            && !has_distinct_indirect_field_shape(table, self.interns, self.pod_flat, from, to)
        {
            return Ok(ThinPtrConv::Identity);
        }

        let bind_undef_guarded = |body: Expr, input: Expr| -> Expr {
            jsast::call(
                jsast::arrow(
                    vec!["$f".to_owned()],
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id("$f"), jsast::undefined()),
                        jsast::undefined(),
                        body,
                    ),
                ),
                vec![input],
            )
        };
        let wrap_tagged_nested = |opt: &PtrOptionInfo, body: Expr, input: Expr| -> Expr {
            if let (Some(cb), Some(guard)) = (on_write, opt.tagged_writeback_guard()) {
                let f = jsast::id("$f");
                let o = jsast::id("$o");
                let stmts = vec![
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, f, jsast::undefined()),
                        vec![jsast::ret(jsast::undefined())],
                    ),
                    jsast::const_("$o", body),
                    jsast::ret(live_writeback_proxy_with_action(
                        o,
                        Some(guard),
                        jsast::call(cb.clone(), Vec::new()),
                        false,
                    )),
                ];
                jsast::call(
                    jsast::arrow_block(vec!["$f".to_owned()], stmts),
                    vec![input],
                )
            } else {
                bind_undef_guarded(body, input)
            }
        };

        // 1. Pointer options (`Option<NonNull<T>>`, `Option<&T>`, `Option<fn()>`), whether
        //    direct (`NullNiche`/`SentinelNiche`) or indirect (`Tagged` in `dev` mode).
        if size_of(table, from) == Some(4) && size_of(table, to) == Some(4) {
            let from_opt = ptr_option_info(table, self.interns, from);
            let to_opt = ptr_option_info(table, self.interns, to);
            let f_id = jsast::id("$f");
            match (from_opt, to_opt) {
                (Some(opt1), Some(opt2)) => {
                    let payload_in = opt1.extract_payload(f_id.clone());
                    let payload_out = match self.convert_direct_ptr_or_fn(
                        opt1.payload,
                        opt2.payload,
                        payload_in.clone(),
                        depth,
                        speculative,
                    )? {
                        ThinPtrConv::Identity => payload_in,
                        ThinPtrConv::Convert(e) => e,
                        ThinPtrConv::Unsupported => return Ok(ThinPtrConv::Unsupported),
                    };
                    let body = jsast::cond(
                        opt1.is_none_cond(f_id),
                        opt2.none_expr(),
                        opt2.some_expr(payload_out),
                    );
                    return Ok(ThinPtrConv::Convert(wrap_tagged_nested(&opt2, body, expr)));
                }
                (Some(opt), None) if !to_ind => {
                    let to_repr = DirectRepr::of(table, to);
                    if let Some(payload_out) = self.convert_ptr_option_to_other_non_null(
                        &opt,
                        to_repr,
                        opt.extract_payload(f_id.clone()),
                        depth,
                        speculative,
                    )? {
                        let body = jsast::cond(opt.is_none_cond(f_id), jsast::num(0), payload_out);
                        return Ok(ThinPtrConv::Convert(bind_undef_guarded(body, expr)));
                    }
                }
                (None, Some(opt)) if !from_ind => {
                    let from_repr = DirectRepr::of(table, from);
                    if let Some(payload_out) = self.convert_other_to_ptr_option_non_null(
                        &opt,
                        from_repr,
                        f_id.clone(),
                        depth,
                        speculative,
                    )? {
                        let body = jsast::cond(
                            other_is_none_cond(from_repr, f_id),
                            opt.none_expr(),
                            opt.some_expr(payload_out),
                        );
                        return Ok(ThinPtrConv::Convert(wrap_tagged_nested(&opt, body, expr)));
                    }
                }
                _ => {}
            }
        }

        // 2. Direct <-> Direct fields (integers, bool, floats, thin ptrs/refs, fn ptrs, wide ptrs).
        if !from_ind && !to_ind {
            let from_repr = DirectRepr::of(table, from);
            let to_repr = DirectRepr::of(table, to);
            let f_id = jsast::id("$f");
            let converted: Option<Expr> = match (from_repr, to_repr) {
                (
                    DirectRepr::Int {
                        signed: s1,
                        bits: b1,
                    },
                    DirectRepr::Int {
                        signed: s2,
                        bits: b2,
                    },
                ) if b1 == b2 => {
                    if s1 == s2 {
                        return Ok(ThinPtrConv::Identity);
                    }
                    let repr = if b1 >= 64 {
                        IntRepr::BigInt
                    } else {
                        IntRepr::Number
                    };
                    Some(value::mask(repr, s2, b1, f_id))
                }
                (DirectRepr::Bool, DirectRepr::Int { bits: 8, .. }) => {
                    Some(jsast::cond(f_id, jsast::num(1), jsast::num(0)))
                }
                (DirectRepr::Int { bits: 8, .. }, DirectRepr::Bool) => {
                    Some(jsast::binary(BinOp::StrictNe, f_id, jsast::num(0)))
                }
                (DirectRepr::Float(32), DirectRepr::Int { signed, bits: 32 }) => {
                    let bits = u32_from_f32_expr(f_id);
                    Some(if signed {
                        value::mask(IntRepr::Number, true, 32, bits)
                    } else {
                        bits
                    })
                }
                (DirectRepr::Int { signed, bits: 32 }, DirectRepr::Float(32)) => {
                    let u = if signed { jsast::u32_wrap(f_id) } else { f_id };
                    Some(f32_from_u32_expr(u))
                }
                (DirectRepr::FnPtr, DirectRepr::Int { signed, bits: 32 }) => Some(value::mask(
                    IntRepr::Number,
                    signed,
                    32,
                    shim_call(ShimHelper::Addr, vec![f_id, jsast::num(1)]),
                )),
                (DirectRepr::Int { signed, bits: 32 }, DirectRepr::FnPtr) => {
                    let u = if signed { jsast::u32_wrap(f_id) } else { f_id };
                    Some(shim_call(ShimHelper::ResolveAddr, vec![u, jsast::num(1)]))
                }
                (
                    DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                    DirectRepr::Int { signed, bits: 32 },
                ) => {
                    let raw = if matches!(from_repr, DirectRepr::ThinRef { .. }) {
                        self.ref_value_to_raw(pointee, f_id)
                    } else {
                        f_id
                    };
                    Some(value::mask(
                        IntRepr::Number,
                        signed,
                        32,
                        self.ptr_addr(pointee, raw),
                    ))
                }
                (
                    DirectRepr::Int { signed, bits: 32 },
                    DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                ) => {
                    let u = if signed { jsast::u32_wrap(f_id) } else { f_id };
                    Some(self.int32_to_thin_ptr_expr(
                        pointee,
                        matches!(to_repr, DirectRepr::ThinRef { .. }),
                        u,
                    ))
                }
                (DirectRepr::FnPtr, DirectRepr::Float(32)) => {
                    let addr =
                        jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![f_id, jsast::num(1)]));
                    Some(f32_from_u32_expr(addr))
                }
                (DirectRepr::Float(32), DirectRepr::FnPtr) => {
                    let bits = u32_from_f32_expr(f_id);
                    Some(shim_call(
                        ShimHelper::ResolveAddr,
                        vec![bits, jsast::num(1)],
                    ))
                }
                (
                    DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                    DirectRepr::Float(32),
                ) => {
                    let raw = if matches!(from_repr, DirectRepr::ThinRef { .. }) {
                        self.ref_value_to_raw(pointee, f_id)
                    } else {
                        f_id
                    };
                    let addr = jsast::u32_wrap(self.ptr_addr(pointee, raw));
                    Some(f32_from_u32_expr(addr))
                }
                (
                    DirectRepr::Float(32),
                    DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                ) => {
                    let bits = u32_from_f32_expr(f_id);
                    Some(self.int32_to_thin_ptr_expr(
                        pointee,
                        matches!(to_repr, DirectRepr::ThinRef { .. }),
                        bits,
                    ))
                }
                (
                    DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
                    DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
                ) => match self.convert_direct_ptr_or_fn(
                    from_repr,
                    to_repr,
                    f_id,
                    depth,
                    speculative,
                )? {
                    ThinPtrConv::Identity => return Ok(ThinPtrConv::Identity),
                    ThinPtrConv::Convert(e) => Some(e),
                    ThinPtrConv::Unsupported => return Ok(ThinPtrConv::Unsupported),
                },
                (
                    DirectRepr::WidePtr {
                        ty: t1,
                        pointee: p1,
                    },
                    DirectRepr::WidePtr {
                        ty: t2,
                        pointee: p2,
                    },
                ) => match self.convert_wide_ptr_value(t1, p1, t2, p2, f_id, depth, speculative)? {
                    ThinPtrConv::Identity => return Ok(ThinPtrConv::Identity),
                    ThinPtrConv::Convert(e) => Some(e),
                    ThinPtrConv::Unsupported => return Ok(ThinPtrConv::Unsupported),
                },
                _ => None,
            };
            if let Some(body) = converted {
                return Ok(ThinPtrConv::Convert(bind_undef_guarded(body, expr)));
            }
        }

        // 3. Nested indirect structural aggregates (e.g. `OuterA { inner: InnerA }` <-> `OuterB`).
        if from_ind && to_ind {
            if let Some(nested) = self.build_structural_aggregate_field_expr(
                from,
                to,
                expr.clone(),
                depth + 1,
                speculative,
                on_write,
            )? {
                return Ok(ThinPtrConv::Convert(nested));
            }
        }

        // 4. Fallback to `pod_transmute_arrow` (e.g. `f64 <-> u64`, fieldless/niche enums,
        //    or direct <-> indirect POD subfields).
        if let Some(arrow) = super::super::pod_codec::pod_transmute_arrow(self, from, to, true) {
            let f_id = jsast::id("$f");
            let called = jsast::call(arrow, vec![f_id]);
            if to_ind {
                if let Some(cb) = on_write {
                    let is_arr = self.is_js_array_aggregate(to);
                    let o = jsast::id("$o");
                    let is_obj = jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::StrictNe, o.clone(), jsast::null()),
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::unary(UnOp::TypeOf, o.clone()),
                                jsast::string("object"),
                            ),
                        ),
                        jsast::unary(
                            UnOp::Not,
                            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![o.clone()]),
                        ),
                    );
                    let proxied = live_writeback_proxy_with_action(
                        o.clone(),
                        None,
                        jsast::call(cb.clone(), Vec::new()),
                        is_arr,
                    );
                    let stmts = vec![
                        jsast::if_(
                            jsast::binary(BinOp::StrictEq, jsast::id("$f"), jsast::undefined()),
                            vec![jsast::ret(jsast::undefined())],
                        ),
                        jsast::const_("$o", called),
                        jsast::ret(jsast::cond(is_obj, proxied, o)),
                    ];
                    return Ok(ThinPtrConv::Convert(jsast::call(
                        jsast::arrow_block(vec!["$f".to_owned()], stmts),
                        vec![expr],
                    )));
                }
            }
            return Ok(ThinPtrConv::Convert(bind_undef_guarded(called, expr)));
        }

        Ok(ThinPtrConv::Unsupported)
    }

    fn thin_ptr_to_int32_arrow(&self, pointee: TypeId, is_ref: bool, to_signed: bool) -> Expr {
        let convert = |v: Expr| {
            let raw = if is_ref {
                self.ref_value_to_raw(pointee, v)
            } else {
                v
            };
            let addr = self.ptr_addr(pointee, raw);
            value::mask(IntRepr::Number, to_signed, 32, addr)
        };
        if self.table.is_zst(pointee) {
            jsast::arrow(vec!["$v".to_owned()], convert(jsast::id("$v")))
        } else {
            undef_guarded_arrow(convert)
        }
    }

    fn int32_to_thin_ptr_expr(&mut self, pointee: TypeId, is_ref: bool, u32_expr: Expr) -> Expr {
        let size = size_of(self.table, self.table.peeled(pointee)).unwrap_or(0);
        let resolve = if size > 0 {
            shim_call(
                ShimHelper::ResolveAddr,
                vec![u32_expr, jsast::num(size as f64)],
            )
        } else {
            shim_call(ShimHelper::ResolveAddr, vec![u32_expr])
        };
        let needs_raw_to_ref =
            is_ref && is_slot_pointee(self.table, pointee) && self.table.is_indirect(pointee);
        if !needs_raw_to_ref {
            return resolve;
        }
        self.raw_to_ref_guarded_callback(pointee, resolve)
    }

    fn int32_to_thin_ptr_arrow(
        &mut self,
        pointee: TypeId,
        is_ref: bool,
        from_signed: bool,
    ) -> Expr {
        let v = jsast::id("$v");
        let u = if from_signed { jsast::u32_wrap(v) } else { v };
        let body = self.int32_to_thin_ptr_expr(pointee, is_ref, u);
        undef_guarded_expr_arrow(body)
    }

    /// Callback-safe `raw_to_ref` that guards against numeric/non-slot pointers and allocates no
    /// outer-function mutable temporaries.
    fn raw_to_ref_guarded_callback(&self, pointee: TypeId, raw: Expr) -> Expr {
        let table = self.table;
        if !is_slot_pointee(table, pointee) || !table.is_indirect(pointee) {
            return raw;
        }
        if self.soa_layout(pointee).is_some() {
            return raw;
        }
        let build = |r: Expr| -> Expr {
            let is_slot_obj = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, r.clone(), jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, r.clone()),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_buf(r.clone()),
                    jsast::undefined(),
                ),
            );
            let as_ref = if let Some((element, length)) = self.flat_array_shape(pointee) {
                let mut args = vec![r.clone(), jsast::num(length as f64)];
                if let Some(es) = size_of(table, element).filter(|&s| s > 0) {
                    args.push(jsast::num(es as f64));
                }
                shim_call(ShimHelper::ArrayRef, args)
            } else if let Some(dag) = self.pod_init_dag(pointee) {
                shim_call(ShimHelper::PodInitRef, vec![r.clone(), dag])
            } else {
                jsast::index(ptr::slot_buf(r.clone()), ptr::slot_off(r.clone()))
            };
            jsast::cond(is_slot_obj, as_ref, r)
        };
        if matches!(raw, Expr::Ident(_)) {
            build(raw)
        } else {
            jsast::call(
                jsast::arrow(vec!["$r".to_owned()], build(jsast::id("$r"))),
                vec![raw],
            )
        }
    }

    /// A zero factory for a type whose zero is not the byte zero
    /// (`alloc_support.rs::non_byte_zero_factory`).
    fn non_byte_zero_factory(&self, ty: TypeId) -> Option<Expr> {
        let value = self.zero_value_for_heap_plan(ty, self.heap())?;
        (jsast::expr_to_string(&value) != "0").then(|| jsast::arrow(Vec::new(), value))
    }

    /// The exact scalar representation an aliasing byte-storage view may decode.
    ///
    /// A missing kind keeps aggregates, pointers, enums, and other semantic values on the precise
    /// refusal path in `__rt.unscale`; their size alone does not describe a JavaScript value.
    pub(super) fn scalar_view_kind(&self, ty: TypeId) -> Option<Expr> {
        let kind =
            match value::kind(self.table, self.table.peeled(ty)) {
                Some(TypeKind::Integer { signed, width }) if *width > IntWidth::W8 => Some(
                    format!("{}{}", if *signed { 'i' } else { 'u' }, width.bits()),
                ),
                Some(TypeKind::Float(FloatWidth::F32)) => Some("f32".to_owned()),
                Some(TypeKind::Float(FloatWidth::F64)) => Some("f64".to_owned()),
                Some(TypeKind::Char) => Some("u32".to_owned()),
                _ => None,
            };
        kind.map(jsast::string)
    }
}

/// Whether one side is an object-shaped ADT/coroutine and the other is an
/// Array/Tuple/Closure/`PodFlat` (JS array / TypedArray), so equal byte size and `is_indirect`
/// do NOT imply an identical JS container representation.
fn is_struct_vs_array_pair(
    table: &TypeTable,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    a: TypeId,
    b: TypeId,
) -> bool {
    let is_flat = |ty: TypeId| pod_flat.is_some_and(|pf| pf.contains(table, ty));
    let is_obj = |ty: TypeId| {
        !is_flat(ty)
            && matches!(
                value::kind(table, ty),
                Some(
                    TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Enum { .. } | AdtKind::Union { .. },
                        ..
                    } | TypeKind::Coroutine(_)
                )
            )
    };
    let is_arr = |ty: TypeId| {
        is_flat(ty)
            || matches!(
                value::kind(table, ty),
                Some(
                    TypeKind::Array { .. }
                        | TypeKind::Tuple(_)
                        | TypeKind::Closure { .. }
                        | TypeKind::CoroutineClosure { .. }
                )
            )
    };
    (is_obj(a) && is_arr(b)) || (is_arr(a) && is_obj(b))
}

/// Direct (`!is_indirect`) JS value representation class used for same-width pointer casts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DirectRepr {
    /// Integer, `char` (`u32`), or fieldless `EnumRepr::Number`.
    Int { signed: bool, bits: u32 },
    /// `bool`: JS `boolean`.
    Bool,
    /// `f32` or `f64`: JS IEEE-754 `number`.
    Float(u32),
    /// Thin raw pointer (`*const T` / `*mut T` where `T` is sized or foreign).
    ThinRawPtr { pointee: TypeId },
    /// Thin reference (`&T` / `&mut T` where `T` is sized or foreign).
    ThinRef { pointee: TypeId },
    /// Function pointer (`fn(...) -> ...`): JS `Function`.
    FnPtr,
    /// Wide pointer (`&[T]`, `*const [T]`, `&str`, `&dyn Trait`, unsized tail).
    WidePtr { ty: TypeId, pointee: TypeId },
    /// Any other direct type (`EnumRepr::Tag`, `IntTag`, `NullNiche`, `SentinelNiche`, `ErrBox`).
    Other,
}

impl DirectRepr {
    fn of(table: &TypeTable, ty: TypeId) -> Self {
        let peeled = table.peeled(ty);
        match value::kind(table, peeled) {
            Some(TypeKind::Integer { signed, width }) => Self::Int {
                signed: *signed,
                bits: width.bits(),
            },
            Some(TypeKind::Char) => Self::Int {
                signed: false,
                bits: 32,
            },
            Some(TypeKind::Bool) => Self::Bool,
            Some(TypeKind::Float(width)) => Self::Float(width.bits()),
            Some(TypeKind::FnPtr { .. }) => Self::FnPtr,
            Some(TypeKind::RawPointer { pointee, .. }) => {
                if table
                    .get(table.peeled(*pointee))
                    .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)))
                {
                    Self::ThinRawPtr { pointee: *pointee }
                } else {
                    Self::WidePtr {
                        ty: peeled,
                        pointee: *pointee,
                    }
                }
            }
            Some(TypeKind::Reference { pointee, .. }) => {
                if table
                    .get(table.peeled(*pointee))
                    .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)))
                {
                    Self::ThinRef { pointee: *pointee }
                } else {
                    Self::WidePtr {
                        ty: peeled,
                        pointee: *pointee,
                    }
                }
            }
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            }) => match table.enum_repr(peeled) {
                Some(EnumRepr::Number { signed, width }) => Self::Int {
                    signed,
                    bits: width.bits(),
                },
                _ => Self::Other,
            },
            _ => Self::Other,
        }
    }
}

pub(super) enum ThinPtrConv {
    /// Source and target representations are already identical.
    Identity,
    /// Runtime conversion expression.
    Convert(Expr),
    /// Conversion unsupported (any speculative zombie was rolled back).
    Unsupported,
}

#[derive(Clone, Debug, PartialEq)]
enum PtrOptionRepr {
    NullNiche,
    SentinelNiche { none_expr: Expr },
    Tagged { none_tag: Expr, some_tag: Expr },
}

struct PtrOptionInfo {
    some_field_key: Option<String>,
    repr: PtrOptionRepr,
    payload: DirectRepr,
}

impl PtrOptionInfo {
    fn none_expr(&self) -> Expr {
        match &self.repr {
            PtrOptionRepr::NullNiche => jsast::null(),
            PtrOptionRepr::SentinelNiche { none_expr } => none_expr.clone(),
            PtrOptionRepr::Tagged { none_tag, .. } => {
                jsast::object(vec![(value::TAG.to_owned(), none_tag.clone())])
            }
        }
    }

    fn some_expr(&self, payload: Expr) -> Expr {
        match &self.repr {
            PtrOptionRepr::NullNiche | PtrOptionRepr::SentinelNiche { .. } => payload,
            PtrOptionRepr::Tagged { some_tag, .. } => {
                let key = self
                    .some_field_key
                    .clone()
                    .expect("tagged PtrOptionInfo carries payload field key");
                jsast::object(vec![
                    (value::TAG.to_owned(), some_tag.clone()),
                    (key, payload),
                ])
            }
        }
    }

    fn is_none_cond(&self, v: Expr) -> Expr {
        match &self.repr {
            PtrOptionRepr::NullNiche => jsast::binary(BinOp::StrictEq, v, jsast::null()),
            PtrOptionRepr::SentinelNiche { none_expr } => {
                jsast::binary(BinOp::StrictEq, v, none_expr.clone())
            }
            PtrOptionRepr::Tagged { none_tag, .. } => jsast::binary(
                BinOp::StrictEq,
                jsast::member(v, value::TAG),
                none_tag.clone(),
            ),
        }
    }

    fn extract_payload(&self, v: Expr) -> Expr {
        match &self.repr {
            PtrOptionRepr::NullNiche | PtrOptionRepr::SentinelNiche { .. } => v,
            PtrOptionRepr::Tagged { .. } => {
                let key = self
                    .some_field_key
                    .as_deref()
                    .expect("tagged PtrOptionInfo carries payload field key");
                prop_access(v, key)
            }
        }
    }

    /// Guard expression over `$t` ensuring `__rt.overwrite` only writes back once a tagged
    /// `Option` is in a coherent `None` state or a `Some` state with its payload own-property
    /// populated (avoiding half-written `{ TAG: some_tag }` / `{ TAG: none_tag, _0: ... }` states).
    fn tagged_writeback_guard(&self) -> Option<Expr> {
        let PtrOptionRepr::Tagged { none_tag, .. } = &self.repr else {
            return None;
        };
        let key = self
            .some_field_key
            .as_deref()
            .expect("tagged PtrOptionInfo carries payload field key");
        let t = jsast::id("$t");
        let is_none = jsast::binary(
            BinOp::StrictEq,
            jsast::member(t.clone(), value::TAG),
            none_tag.clone(),
        );
        let has_own = jsast::method_call(
            jsast::member(
                jsast::member(jsast::id("Object"), "prototype"),
                "hasOwnProperty",
            ),
            "call",
            vec![t.clone(), jsast::string(key)],
        );
        let has_payload = jsast::binary(
            BinOp::And,
            has_own,
            jsast::binary(BinOp::StrictNe, prop_access(t, key), jsast::undefined()),
        );
        Some(jsast::binary(BinOp::Or, is_none, has_payload))
    }

    fn wrap_read_arrow_if_tagged(&self, body: Expr) -> Expr {
        let Some(guard) = self.tagged_writeback_guard() else {
            return undef_guarded_expr_arrow(body);
        };
        let v = jsast::id("$v");
        let wb = jsast::id("$wb");
        let o = jsast::id("$o");
        let proxied = live_writeback_proxy_with_action(
            o,
            Some(guard),
            jsast::call(wb, vec![jsast::id("$t")]),
            false,
        );
        let stmts = vec![
            jsast::if_(
                jsast::binary(BinOp::StrictEq, v, jsast::undefined()),
                vec![jsast::ret(jsast::undefined())],
            ),
            jsast::const_("$o", body),
            jsast::ret(proxied),
        ];
        jsast::arrow_block(vec!["$v".to_owned(), "$wb".to_owned()], stmts)
    }
}

fn other_is_none_cond(other: DirectRepr, v: Expr) -> Expr {
    if matches!(other, DirectRepr::Float(32)) {
        // Distinguish `+0.0f32` (all-zero bits -> `None`) from `-0.0f32` (`0x8000_0000` -> `Some`).
        jsast::method_call(jsast::id("Object"), "is", vec![v, jsast::num(0)])
    } else {
        jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, v.clone(), jsast::num(0)),
            jsast::binary(BinOp::StrictEq, v, jsast::null()),
        )
    }
}

/// Wraps an indirect JS object or array expression `$o` in a live write-back `Proxy` that
/// invokes `on_write_expr` (e.g. `$wb($t)` or `$cb()`) whenever a property is mutated or deleted.
pub(super) fn live_writeback_proxy_with_action(
    target: Expr,
    guard_over_t: Option<Expr>,
    on_write_expr: Expr,
    is_array: bool,
) -> Expr {
    let t = jsast::id("$t");
    let k = jsast::id("$k");
    let x = jsast::id("$x");
    let write_stmt = if is_array {
        jsast::expr_stmt(jsast::assign(
            jsast::AssignTarget::index(t.clone(), k.clone()),
            x,
        ))
    } else {
        jsast::expr_stmt(jsast::method_call(
            jsast::id("Object"),
            "defineProperty",
            vec![
                t.clone(),
                k.clone(),
                jsast::object(vec![
                    ("value".to_owned(), x),
                    ("writable".to_owned(), Expr::Bool(true)),
                    ("enumerable".to_owned(), Expr::Bool(true)),
                    ("configurable".to_owned(), Expr::Bool(true)),
                ]),
            ],
        ))
    };
    let effective_guard = if is_array {
        let not_len = jsast::binary(BinOp::StrictNe, k.clone(), jsast::string("length"));
        Some(match guard_over_t.clone() {
            Some(g) => jsast::binary(BinOp::And, not_len, g),
            None => not_len,
        })
    } else {
        guard_over_t.clone()
    };
    let notify_set = match effective_guard {
        Some(cond) => jsast::if_(cond, vec![jsast::expr_stmt(on_write_expr.clone())]),
        None => jsast::expr_stmt(on_write_expr.clone()),
    };
    let notify_del = match guard_over_t {
        Some(cond) => jsast::if_(cond, vec![jsast::expr_stmt(on_write_expr)]),
        None => jsast::expr_stmt(on_write_expr),
    };
    let set_fn = jsast::arrow_block(
        vec!["$t".to_owned(), "$k".to_owned(), "$x".to_owned()],
        vec![write_stmt, notify_set, jsast::ret(Expr::Bool(true))],
    );
    let del_fn = jsast::arrow_block(
        vec!["$t".to_owned(), "$k".to_owned()],
        vec![
            jsast::expr_stmt(jsast::method_call(
                jsast::id("Reflect"),
                "deleteProperty",
                vec![t, k],
            )),
            notify_del,
            jsast::ret(Expr::Bool(true)),
        ],
    );
    jsast::new(
        jsast::id("Proxy"),
        vec![
            target,
            jsast::object(vec![
                ("set".to_owned(), set_fn),
                ("deleteProperty".to_owned(), del_fn),
            ]),
        ],
    )
}

/// Wraps a 1-arg `pod_transmute_arrow` into a 2-arg `($v, $wb)` `pod_view` read arrow whose
/// returned indirect object/array propagates `&mut *p` mutations back through `$wb`.
pub(super) fn wrap_read_arrow_live_writeback(read_arrow: Expr, is_array: bool) -> Expr {
    let v = jsast::id("$v");
    let wb = jsast::id("$wb");
    let o = jsast::id("$o");
    let call_read = jsast::call(read_arrow, vec![v.clone()]);
    let is_obj = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, o.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, o.clone()),
                jsast::string("object"),
            ),
        ),
        jsast::unary(
            UnOp::Not,
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![o.clone()]),
        ),
    );
    let proxied = live_writeback_proxy_with_action(
        o.clone(),
        None,
        jsast::call(wb, vec![jsast::id("$t")]),
        is_array,
    );
    let stmts = vec![
        jsast::if_(
            jsast::binary(BinOp::StrictEq, v, jsast::undefined()),
            vec![jsast::ret(jsast::undefined())],
        ),
        jsast::const_("$o", call_read),
        jsast::ret(jsast::cond(is_obj, proxied, o)),
    ];
    jsast::arrow_block(vec!["$v".to_owned(), "$wb".to_owned()], stmts)
}

/// Whether two direct (`!is_indirect`) types have distinct JS value representations and therefore
/// cannot share an identity pointer cast when nested inside equal-size indirect structs, tuples,
/// closures, arrays, or enums.
pub(super) fn direct_reprs_differ(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    a: TypeId,
    b: TypeId,
) -> bool {
    let mut visited = BTreeSet::new();
    direct_reprs_differ_at(table, interns, pod_flat, a, b, 0, &mut visited)
}

pub(super) fn direct_reprs_differ_at(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    a: TypeId,
    b: TypeId,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    let a = table.peeled(a);
    let b = table.peeled(b);
    if a == b || (table.is_zst(a) && table.is_zst(b)) {
        return false;
    }
    if depth > 32 {
        return true;
    }
    let ra = DirectRepr::of(table, a);
    let rb = DirectRepr::of(table, b);
    match (ra, rb) {
        (DirectRepr::Other, DirectRepr::Other) => match (
            ptr_option_info(table, interns, a),
            ptr_option_info(table, interns, b),
        ) {
            (Some(opt1), Some(opt2))
                if opt1.repr == opt2.repr && opt1.some_field_key == opt2.some_field_key =>
            {
                direct_repr_pair_differs(
                    table,
                    interns,
                    pod_flat,
                    opt1.payload,
                    opt2.payload,
                    depth + 1,
                    visited,
                )
            }
            _ => true,
        },
        _ => direct_repr_pair_differs(table, interns, pod_flat, ra, rb, depth, visited),
    }
}

pub(super) fn pointee_reprs_differ(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    p1: TypeId,
    p2: TypeId,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    let k1 = table.peeled(p1);
    let k2 = table.peeled(p2);
    if k1 == k2 || (table.is_zst(k1) && table.is_zst(k2)) {
        return false;
    }
    if depth > 32 {
        return true;
    }
    if matches!(
        (value::kind(table, k1), value::kind(table, k2)),
        (Some(TypeKind::Foreign(_)), _) | (_, Some(TypeKind::Foreign(_)))
    ) {
        return false;
    }
    if same_array_repr(table, pod_flat, k1, k2, 0) {
        return false;
    }
    let (Some(s1), Some(s2)) = (size_of(table, k1), size_of(table, k2)) else {
        return true;
    };
    if s1 != s2 {
        return true;
    }
    let ind1 = table.is_indirect(k1);
    let ind2 = table.is_indirect(k2);
    if ind1 != ind2 {
        return true;
    }
    if !ind1 {
        if !visited.insert((k1, k2)) {
            return false;
        }
        direct_reprs_differ_at(table, interns, pod_flat, k1, k2, depth + 1, visited)
    } else {
        is_struct_vs_array_pair(table, pod_flat, k1, k2)
            || has_distinct_indirect_field_shape_at(
                table,
                interns,
                pod_flat,
                k1,
                k2,
                depth + 1,
                visited,
            )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "threads type/interns/plan tables, wide pointer types/pointees, depth, and cycle set"
)]
fn wide_pointee_reprs_differ(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    ty1: TypeId,
    p1: TypeId,
    ty2: TypeId,
    p2: TypeId,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    let ty1 = table.peeled(ty1);
    let ty2 = table.peeled(ty2);
    if ty1 == ty2 {
        return false;
    }
    if depth > 32 {
        return true;
    }
    let k1 = table.peeled(p1);
    let k2 = table.peeled(p2);
    match (value::kind(table, k1), value::kind(table, k2)) {
        (Some(TypeKind::Slice(e1)), Some(TypeKind::Slice(e2))) => {
            pointee_reprs_differ(table, interns, pod_flat, *e1, *e2, depth + 1, visited)
        }
        (Some(TypeKind::Str), Some(TypeKind::Str)) => {
            value::is_mut_str_ptr(table, ty1) != value::is_mut_str_ptr(table, ty2)
        }
        (
            Some(TypeKind::Dynamic { principal: pr1, .. }),
            Some(TypeKind::Dynamic { principal: pr2, .. }),
        ) => pr1.is_none() || pr1 != pr2,
        _ => true,
    }
}

fn direct_repr_pair_differs(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    ra: DirectRepr,
    rb: DirectRepr,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    match (ra, rb) {
        (
            DirectRepr::Int {
                signed: s1,
                bits: b1,
            },
            DirectRepr::Int {
                signed: s2,
                bits: b2,
            },
        ) => s1 != s2 || b1 != b2,
        (DirectRepr::Bool, DirectRepr::Bool) => false,
        (DirectRepr::Float(b1), DirectRepr::Float(b2)) => b1 != b2,
        (DirectRepr::FnPtr, DirectRepr::FnPtr) => false,
        (
            DirectRepr::WidePtr {
                ty: ty1,
                pointee: p1,
            },
            DirectRepr::WidePtr {
                ty: ty2,
                pointee: p2,
            },
        ) => wide_pointee_reprs_differ(table, interns, pod_flat, ty1, p1, ty2, p2, depth, visited),
        (DirectRepr::ThinRawPtr { pointee: p1 }, DirectRepr::ThinRawPtr { pointee: p2 }) => {
            pointee_reprs_differ(table, interns, pod_flat, p1, p2, depth + 1, visited)
        }
        (DirectRepr::ThinRef { pointee: p1 }, DirectRepr::ThinRef { pointee: p2 }) => {
            let ref1 = is_slot_pointee(table, p1) && table.is_indirect(p1);
            let ref2 = is_slot_pointee(table, p2) && table.is_indirect(p2);
            ref1 != ref2
                || pointee_reprs_differ(table, interns, pod_flat, p1, p2, depth + 1, visited)
        }
        (DirectRepr::ThinRef { pointee: p1 }, DirectRepr::ThinRawPtr { pointee: p2 })
        | (DirectRepr::ThinRawPtr { pointee: p2 }, DirectRepr::ThinRef { pointee: p1 }) => {
            (is_slot_pointee(table, p1) && table.is_indirect(p1))
                || pointee_reprs_differ(table, interns, pod_flat, p1, p2, depth + 1, visited)
        }
        _ => true,
    }
}

fn ptr_option_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<PtrOptionInfo> {
    let peeled = table.peeled(ty);
    if size_of(table, peeled) != Some(4) {
        return None;
    }
    let Some(TypeKind::Adt {
        kind: AdtKind::Enum {
            variants,
            tag_layout,
            ..
        },
        ..
    }) = value::kind(table, peeled)
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let enum_repr = table.enum_repr(peeled)?;
    let (none_variant, some_variant, repr) = match enum_repr {
        EnumRepr::NullNiche {
            none_variant,
            some_variant,
            ..
        } => (none_variant, some_variant, PtrOptionRepr::NullNiche),
        EnumRepr::SentinelNiche {
            none_variant,
            some_variant,
            ..
        } => (
            none_variant,
            some_variant,
            PtrOptionRepr::SentinelNiche {
                none_expr: value::niche_none_expr(table, enum_repr)?,
            },
        ),
        EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false } => {
            let EnumTagLayout::Niche(niche) = tag_layout else {
                return None;
            };
            if value::niche_width(table, variants, niche) != Some(32) {
                return None;
            }
            let tags = value::niche_variant_tags(table, variants, niche, 32)?;
            let [(none_variant, 0)] = tags.as_slice() else {
                return None;
            };
            let some_variant = niche.untagged_variant;
            let none_tag = value::variant_tag(table, interns, peeled, *none_variant)?;
            let some_tag = value::variant_tag(table, interns, peeled, some_variant)?;
            (
                *none_variant,
                some_variant,
                PtrOptionRepr::Tagged { none_tag, some_tag },
            )
        }
        _ => return None,
    };
    if none_variant == some_variant {
        return None;
    }
    if variants
        .get(none_variant as usize)?
        .fields
        .iter()
        .any(|f| !table.is_zst(f.ty))
    {
        return None;
    }
    let mut payload_field = None;
    for field in &variants.get(some_variant as usize)?.fields {
        if table.is_zst(field.ty) {
            continue;
        }
        if payload_field.is_some() || field.offset != 0 {
            return None;
        }
        payload_field = Some(field);
    }
    let payload_field = payload_field?;
    let payload = DirectRepr::of(table, payload_field.ty);
    if !matches!(
        payload,
        DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. } | DirectRepr::FnPtr
    ) {
        return None;
    }
    let some_field_key = match &repr {
        PtrOptionRepr::Tagged { .. } => Some(value::field_key_name(interns, payload_field.key)?),
        PtrOptionRepr::NullNiche | PtrOptionRepr::SentinelNiche { .. } => None,
    };
    Some(PtrOptionInfo {
        some_field_key,
        repr,
        payload,
    })
}

fn undef_guarded_arrow(body: impl FnOnce(Expr) -> Expr) -> Expr {
    let v = jsast::id("$v");
    undef_guarded_expr_arrow(body(v))
}

fn undef_guarded_expr_arrow(body: Expr) -> Expr {
    jsast::arrow(
        vec!["$v".to_owned()],
        jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id("$v"), jsast::undefined()),
            jsast::undefined(),
            body,
        ),
    )
}

fn pod_view_maybe_direct(value: Expr, rd: Expr, wr: Expr, direct: bool) -> Expr {
    if direct {
        pod_view_direct(value, rd, wr)
    } else {
        shim_call(ShimHelper::PodView, vec![value, rd, wr])
    }
}

fn pod_view_direct(value: Expr, rd: Expr, wr: Expr) -> Expr {
    shim_call(ShimHelper::PodView, vec![value, rd, wr, Expr::Bool(true)])
}

fn pod_view_direct_tagged(
    value: Expr,
    rd: Expr,
    wr: Expr,
    tag: &'static str,
    unwrap_tag: &'static str,
) -> Expr {
    shim_call(
        ShimHelper::PodView,
        vec![
            value,
            rd,
            wr,
            Expr::Bool(true),
            jsast::string(tag),
            jsast::string(unwrap_tag),
        ],
    )
}

fn int_mask_arrow(signed: bool, bits: u32) -> Expr {
    let repr = if bits >= 64 {
        IntRepr::BigInt
    } else {
        IntRepr::Number
    };
    undef_guarded_arrow(|v| value::mask(repr, signed, bits, v))
}

fn bool_to_byte_arrow() -> Expr {
    undef_guarded_arrow(|v| jsast::cond(v, jsast::num(1), jsast::num(0)))
}

fn byte_to_bool_arrow() -> Expr {
    undef_guarded_arrow(|v| jsast::unary(UnOp::Not, jsast::unary(UnOp::Not, v)))
}

fn fn_to_int32_arrow(to_signed: bool) -> Expr {
    undef_guarded_arrow(|v| {
        value::mask(
            IntRepr::Number,
            to_signed,
            32,
            shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]),
        )
    })
}

fn int32_to_fn_arrow(from_signed: bool) -> Expr {
    undef_guarded_arrow(|v| {
        let u = if from_signed { jsast::u32_wrap(v) } else { v };
        shim_call(ShimHelper::ResolveAddr, vec![u, jsast::num(1)])
    })
}

fn raw_to_fn_arrow() -> Expr {
    undef_guarded_arrow(|v| shim_call(ShimHelper::ResolveAddr, vec![v, jsast::num(1)]))
}

fn identity_arrow() -> Expr {
    jsast::arrow(vec!["$v".to_owned()], jsast::id("$v"))
}

fn f32_from_u32_expr(u: Expr) -> Expr {
    let src = jsast::new(jsast::id("Uint32Array"), vec![jsast::array(vec![u])]);
    let view = jsast::new(
        jsast::id("Float32Array"),
        vec![jsast::member(src, "buffer")],
    );
    jsast::index(view, jsast::num(0))
}

fn u32_from_f32_expr(f: Expr) -> Expr {
    let src = jsast::new(jsast::id("Float32Array"), vec![jsast::array(vec![f])]);
    let view = jsast::new(jsast::id("Uint32Array"), vec![jsast::member(src, "buffer")]);
    jsast::index(view, jsast::num(0))
}

fn wrap_pod_arrow_undef(arrow: Expr) -> Expr {
    undef_guarded_arrow(|v| jsast::call(arrow, vec![v]))
}

/// Whether `agg` is a struct, tuple, or closure carrying a zero-length alignment-marker array
/// `[target; 0]` (such as `core::slice::rotate`'s `([usize; 32], [T; 0])`).
fn has_zero_len_array_of(table: &TypeTable, agg: TypeId, target: TypeId) -> bool {
    let target = table.peeled(target);
    let Some(desc) = table.get(table.peeled(agg)) else {
        return false;
    };
    let fields = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.as_slice(),
        TypeKind::Tuple(elems)
        | TypeKind::Closure { upvars: elems, .. }
        | TypeKind::CoroutineClosure { upvars: elems, .. }
            if desc.js.fields.len() == elems.len() =>
        {
            desc.js.fields.as_slice()
        }
        _ => return false,
    };
    fields.iter().any(|f| {
        matches!(
            value::kind(table, table.peeled(f.ty)),
            Some(TypeKind::Array { element, length: 0 }) if table.peeled(*element) == target
        )
    })
}

/// Whether `a` and `b` have identical JS array representation after peeling transparent wrappers
/// (e.g. `[[MaybeUninit<f64>; 3]; 3]` vs `[[f64; 3]; 3]`, or `PodFlat(u8, N)` vs `[u8; N]`).
fn same_array_repr(
    table: &TypeTable,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    a: TypeId,
    b: TypeId,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let a = table.peeled(a);
    let b = table.peeled(b);
    if a == b {
        return true;
    }
    match (
        crate::plan::pod_flat::PodFlatPlan::flat_array_shape(table, pod_flat, a),
        crate::plan::pod_flat::PodFlatPlan::flat_array_shape(table, pod_flat, b),
    ) {
        (Some((ea, la)), Some((eb, lb))) if la == lb => {
            same_array_repr(table, pod_flat, ea, eb, depth + 1)
        }
        _ => false,
    }
}

/// Peels nested `TypeKind::Array` layers (outermost-first), returning `(leaf_peeled, dims)` when
/// `ty` is at least one array layer deep.
fn peel_nested_arrays(table: &TypeTable, ty: TypeId) -> Option<(TypeId, Vec<u64>)> {
    let mut cur = table.peeled(ty);
    let mut dims = Vec::new();
    while let Some(TypeKind::Array { element, length }) = value::kind(table, cur) {
        dims.push(*length);
        cur = table.peeled(*element);
        if dims.len() > 8 {
            return None;
        }
    }
    (!dims.is_empty()).then_some((cur, dims))
}

/// Stable 32-bit fingerprint of `table.peeled(ty)` used to match equal-size tagged-enum payload
/// fields (`Option<String>` vs `String`) during `unscale` / `pod_field_unwrap`.
pub(super) fn type_fp(table: &TypeTable, ty: TypeId) -> u32 {
    (table.peeled(ty).0 & 0xFFFF_FFFF) as u32
}

/// If `from` is a tagged enum (`Tag` / `IntTag`) that has an offset-0 variant field whose peeled
/// type equals `to` (e.g. `Option<String>` -> `String`), returns that field's JS property key.
fn equal_size_tagged_enum_payload_key(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<FieldKey> {
    let from = table.peeled(from);
    let to = table.peeled(to);
    if !matches!(
        table.enum_repr(from),
        Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
    ) {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &table.get(from)?.kind
    else {
        return None;
    };
    for variant in variants {
        for field in &variant.fields {
            if field.offset == 0 && !table.is_zst(field.ty) && table.peeled(field.ty) == to {
                return Some(field.key);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueDef, ValueId,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, DirectItemRef,
        ItemId, Signature,
    };
    use mires_object::jir::types::{
        AdtKind, AdtMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts,
        PointerForm, SigAbi, SigDescriptor, TransparentField, TypeDescriptor, TypeId, TypeKind,
        VariantDescriptor, WireEnumRepr,
    };

    use super::super::use_index::FieldRawViewMode;
    use super::compute_erased_cast_facts;
    use crate::lower::js::{JsCx, ProgramPlans};

    fn test_item(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 77,
                local_hash: hash,
            },
            instantiation: 1,
        }
    }

    fn vdef(ty: TypeId) -> ValueDef {
        ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        }
    }

    fn mk_plain_desc(
        id: TypeId,
        kind: TypeKind,
        size: u64,
        is_indirect: bool,
        pointer_form: Option<PointerForm>,
        fields: Vec<FieldDescriptor>,
    ) -> TypeDescriptor {
        let layout = if size == 0 {
            LayoutFacts::zst()
        } else {
            LayoutFacts::sized(size, NonZeroU64::new(size.min(8)).expect("non-zero align"))
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js: JsFacts {
                int: None,
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form,
                byte_element: false,
                fields,
            },
        }
    }

    struct PerCalleeFixture {
        interns: Interns,
        t_u64: TypeId,
        t_usize: TypeId,
        t_unit: TypeId,
        t_loc: TypeId,
        t_ref_u64: TypeId,
        t_ref_loc: TypeId,
        t_ref_span: TypeId,
        t_ptr_u64: TypeId,
        t_ptr_loc: TypeId,
        t_ptr_unit: TypeId,
        t_nonnull_unit: TypeId,
        t_fn_ref_u64: TypeId,
        t_fn_ref_loc: TypeId,
        t_fn_erased: TypeId,
        t_fndef_u64: TypeId,
        t_fndef_loc: TypeId,
        t_fndef_bad: TypeId,
        t_fndef_loc_bad: TypeId,
        t_carrier: TypeId,
        t_ref_carrier: TypeId,
        item_fmt_u64: ItemId,
        item_fmt_loc: ItemId,
        item_fmt_bad: ItemId,
        item_fmt_loc_bad: ItemId,
    }

    fn register_per_callee_base_types(interns: &mut Interns) {
        let f_line = interns.intern_str("line");
        let f_col = interns.intern_str("col");
        let f_start = interns.intern_str("start");
        let f_end = interns.intern_str("end");
        let f_ptr = interns.intern_str("pointer");
        let s_loc = interns.intern_str("Loc");
        let s_span = interns.intern_str("Span");
        let s_nonnull = interns.intern_str("NonNullUnit");

        let t_u64 = TypeId(1);
        let t_usize = TypeId(2);
        let t_unit = TypeId(3);
        let t_loc = TypeId(4);
        let t_span = TypeId(5);
        let t_ref_u64 = TypeId(6);
        let t_ref_loc = TypeId(7);
        let t_ref_span = TypeId(8);
        let t_ptr_u64 = TypeId(9);
        let t_ptr_loc = TypeId(10);
        let t_ptr_unit = TypeId(11);
        let t_nonnull_unit = TypeId(12);
        let t_carrier = TypeId(20);
        let t_ref_carrier = TypeId(21);

        interns.intern_type(mk_plain_desc(
            t_u64,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
            false,
            None,
            Vec::new(),
        ));
        interns.intern_type(mk_plain_desc(
            t_usize,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
            Vec::new(),
        ));
        interns.intern_type(mk_plain_desc(
            t_unit,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
            Vec::new(),
        ));
        let loc_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_line),
                ty: t_u64,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_col),
                ty: t_u64,
                offset: 8,
            },
        ];
        interns.intern_type(mk_plain_desc(
            t_loc,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 77,
                    local_hash: 4,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_loc,
                    fields: loc_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            16,
            true,
            None,
            loc_fields,
        ));
        let span_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_start),
                ty: t_loc,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_end),
                ty: t_loc,
                offset: 16,
            },
        ];
        interns.intern_type(mk_plain_desc(
            t_span,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 77,
                    local_hash: 5,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_span,
                    fields: span_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            32,
            true,
            None,
            span_fields,
        ));
        for (id, pt, form) in [
            (t_ref_u64, t_u64, PointerForm::Slot),
            (t_ref_loc, t_loc, PointerForm::Thin),
            (t_ref_span, t_span, PointerForm::Thin),
            (t_ref_carrier, t_carrier, PointerForm::Thin),
        ] {
            interns.intern_type(mk_plain_desc(
                id,
                TypeKind::Reference {
                    pointee: pt,
                    mutable: false,
                },
                4,
                false,
                Some(form),
                Vec::new(),
            ));
        }
        for (id, pt) in [(t_ptr_u64, t_u64), (t_ptr_loc, t_loc), (t_ptr_unit, t_unit)] {
            interns.intern_type(mk_plain_desc(
                id,
                TypeKind::RawPointer {
                    pointee: pt,
                    mutable: false,
                },
                4,
                false,
                Some(PointerForm::Slot),
                Vec::new(),
            ));
        }
        let nn_field = FieldDescriptor {
            key: FieldKey::Name(f_ptr),
            ty: t_ptr_unit,
            offset: 0,
        };
        interns.intern_type(TypeDescriptor {
            id: t_nonnull_unit,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 77,
                    local_hash: 12,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_nonnull,
                    fields: vec![nn_field.clone()],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero align")),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: Some(TransparentField {
                    field: 0,
                    ty: t_ptr_unit,
                }),
                peeled: t_ptr_unit,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: vec![nn_field],
            },
        });
    }

    fn build_per_callee_fixture() -> PerCalleeFixture {
        let mut interns = Interns::new();
        register_per_callee_base_types(&mut interns);
        let f_val = interns.intern_str("value");
        let f_cb = interns.intern_str("formatter");
        let v_placeholder = interns.intern_str("Placeholder");
        let v_empty = interns.intern_str("Empty");
        let sym_u64 = interns.intern_str("fmt_u64");
        let sym_loc = interns.intern_str("fmt_loc");
        let sym_bad = interns.intern_str("fmt_bad");
        let sym_loc_bad = interns.intern_str("fmt_loc_bad");

        let t_u64 = TypeId(1);
        let t_usize = TypeId(2);
        let t_unit = TypeId(3);
        let t_loc = TypeId(4);
        let t_ref_u64 = TypeId(6);
        let t_ref_loc = TypeId(7);
        let t_ref_span = TypeId(8);
        let t_ptr_u64 = TypeId(9);
        let t_ptr_loc = TypeId(10);
        let t_ptr_unit = TypeId(11);
        let t_nonnull_unit = TypeId(12);
        let t_fn_ref_u64 = TypeId(13);
        let t_fn_ref_loc = TypeId(14);
        let t_fn_erased = TypeId(15);
        let t_fndef_u64 = TypeId(16);
        let t_fndef_loc = TypeId(17);
        let t_fndef_bad = TypeId(18);
        let t_fndef_loc_bad = TypeId(19);
        let t_carrier = TypeId(20);
        let t_ref_carrier = TypeId(21);

        let item_fmt_u64 = test_item(101);
        let item_fmt_loc = test_item(102);
        let item_fmt_bad = test_item(103);
        let item_fmt_loc_bad = test_item(104);

        let sig_u64 = interns.intern_sig(SigDescriptor {
            inputs: vec![t_ref_u64],
            output: t_u64,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let sig_loc = interns.intern_sig(SigDescriptor {
            inputs: vec![t_ref_loc],
            output: t_u64,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let sig_erased = interns.intern_sig(SigDescriptor {
            inputs: vec![t_nonnull_unit],
            output: t_u64,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.intern_type(mk_plain_desc(
            t_fn_ref_u64,
            TypeKind::FnPtr { sig: sig_u64 },
            4,
            false,
            None,
            Vec::new(),
        ));
        interns.intern_type(mk_plain_desc(
            t_fn_ref_loc,
            TypeKind::FnPtr { sig: sig_loc },
            4,
            false,
            None,
            Vec::new(),
        ));
        interns.intern_type(mk_plain_desc(
            t_fn_erased,
            TypeKind::FnPtr { sig: sig_erased },
            4,
            false,
            None,
            Vec::new(),
        ));
        for (tid, item, sig, link_name) in [
            (t_fndef_u64, item_fmt_u64, sig_u64, sym_u64),
            (t_fndef_loc, item_fmt_loc, sig_loc, sym_loc),
            (t_fndef_bad, item_fmt_bad, sig_u64, sym_bad),
            (t_fndef_loc_bad, item_fmt_loc_bad, sig_loc, sym_loc_bad),
        ] {
            interns.intern_type(mk_plain_desc(
                tid,
                TypeKind::FnDef {
                    def: item.definition,
                    sig,
                    instance: Some(DirectItemRef { item, link_name }),
                },
                0,
                false,
                None,
                Vec::new(),
            ));
        }

        let placeholder_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_val),
                ty: t_nonnull_unit,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_cb),
                ty: t_fn_erased,
                offset: 4,
            },
        ];
        interns.intern_type(TypeDescriptor {
            id: t_carrier,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 77,
                    local_hash: 20,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: v_placeholder,
                            logical_discr: 0,
                            fields: placeholder_fields,
                        },
                        VariantDescriptor {
                            name: v_empty,
                            logical_discr: 1,
                            fields: Vec::new(),
                        },
                    ],
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).expect("non-zero align")),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_carrier,
                unsized_tail: None,
                enum_repr: Some(WireEnumRepr::Tag { fieldless: false }),
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

        PerCalleeFixture {
            interns,
            t_u64,
            t_usize,
            t_unit,
            t_loc,
            t_ref_u64,
            t_ref_loc,
            t_ref_span,
            t_ptr_u64,
            t_ptr_loc,
            t_ptr_unit,
            t_nonnull_unit,
            t_fn_ref_u64,
            t_fn_ref_loc,
            t_fn_erased,
            t_fndef_u64,
            t_fndef_loc,
            t_fndef_bad,
            t_fndef_loc_bad,
            t_carrier,
            t_ref_carrier,
            item_fmt_u64,
            item_fmt_loc,
            item_fmt_bad,
            item_fmt_loc_bad,
        }
    }

    fn mk_field_producer(
        item: ItemId,
        arg_ref_ty: TypeId,
        field_ty: TypeId,
        field_ptr_ty: TypeId,
        fndef_ty: TypeId,
        fn_ref_ty: TypeId,
        fx: &PerCalleeFixture,
    ) -> Func {
        Func {
            item,
            sig: Signature {
                arguments: vec![arg_ref_ty],
                result: fx.t_carrier,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(arg_ref_ty),
                vdef(field_ptr_ty),
                vdef(fx.t_ptr_unit),
                vdef(fx.t_nonnull_unit),
                vdef(fndef_ty),
                vdef(fn_ref_ty),
                vdef(fx.t_fn_erased),
                vdef(fx.t_carrier),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(
                        ValueId(1),
                        OriginId(0),
                        OpKind::RawView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: field_ty,
                                },
                            ],
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(2),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: field_ptr_ty,
                            to: fx.t_ptr_unit,
                        },
                    ),
                    Op::value(
                        ValueId(3),
                        OriginId(0),
                        OpKind::Aggregate {
                            ty: fx.t_nonnull_unit,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(2)],
                        },
                    ),
                    Op::value(ValueId(4), OriginId(0), OpKind::Const(ConstTree::Unit)),
                    Op::value(
                        ValueId(5),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(4),
                            from: fndef_ty,
                            to: fn_ref_ty,
                        },
                    ),
                    Op::value(
                        ValueId(6),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(5),
                            from: fn_ref_ty,
                            to: fx.t_fn_erased,
                        },
                    ),
                    Op::value(
                        ValueId(7),
                        OriginId(0),
                        OpKind::Aggregate {
                            ty: fx.t_carrier,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(3), ValueId(6)],
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(7))),
            }]),
        }
    }

    fn mk_nested_loc_formatter(
        item: ItemId,
        inner_fndef_ty: TypeId,
        fx: &PerCalleeFixture,
    ) -> Func {
        Func {
            item,
            sig: Signature {
                arguments: vec![fx.t_ref_loc],
                result: fx.t_u64,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(fx.t_ref_loc),
                vdef(fx.t_ref_u64),
                vdef(fx.t_u64),
                vdef(fx.t_ptr_u64),
                vdef(fx.t_ptr_unit),
                vdef(fx.t_nonnull_unit),
                vdef(inner_fndef_ty),
                vdef(fx.t_fn_ref_u64),
                vdef(fx.t_fn_erased),
                vdef(fx.t_carrier),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(
                        ValueId(1),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: fx.t_u64,
                                },
                            ],
                            mutable: false,
                        },
                    ),
                    Op::value(ValueId(2), OriginId(0), OpKind::Deref(ValueId(1))),
                    Op::value(
                        ValueId(3),
                        OriginId(0),
                        OpKind::RawView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: fx.t_u64,
                                },
                            ],
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(4),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(3),
                            from: fx.t_ptr_u64,
                            to: fx.t_ptr_unit,
                        },
                    ),
                    Op::value(
                        ValueId(5),
                        OriginId(0),
                        OpKind::Aggregate {
                            ty: fx.t_nonnull_unit,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(4)],
                        },
                    ),
                    Op::value(ValueId(6), OriginId(0), OpKind::Const(ConstTree::Unit)),
                    Op::value(
                        ValueId(7),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(6),
                            from: inner_fndef_ty,
                            to: fx.t_fn_ref_u64,
                        },
                    ),
                    Op::value(
                        ValueId(8),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(7),
                            from: fx.t_fn_ref_u64,
                            to: fx.t_fn_erased,
                        },
                    ),
                    Op::value(
                        ValueId(9),
                        OriginId(0),
                        OpKind::Aggregate {
                            ty: fx.t_carrier,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(5), ValueId(8)],
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        }
    }

    fn mk_arith_formatter(fx: &PerCalleeFixture) -> Func {
        Func {
            item: fx.item_fmt_bad,
            sig: Signature {
                arguments: vec![fx.t_ref_u64],
                result: fx.t_u64,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(fx.t_ref_u64),
                vdef(fx.t_ptr_u64),
                vdef(fx.t_usize),
                vdef(fx.t_ptr_u64),
                vdef(fx.t_u64),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(
                        ValueId(1),
                        OriginId(0),
                        OpKind::RawView {
                            root: Root::Value(ValueId(0)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(2),
                        OriginId(0),
                        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                    ),
                    Op::value(
                        ValueId(3),
                        OriginId(0),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(1),
                            r: ValueId(2),
                            ty: fx.t_ptr_u64,
                        },
                    ),
                    Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        }
    }

    fn mk_carrier_dispatcher(fx: &PerCalleeFixture) -> Func {
        Func {
            item: test_item(214),
            sig: Signature {
                arguments: vec![fx.t_ref_carrier],
                result: fx.t_u64,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(fx.t_ref_carrier),
                vdef(fx.t_carrier),
                vdef(fx.t_nonnull_unit),
                vdef(fx.t_carrier),
                vdef(fx.t_fn_erased),
                vdef(fx.t_u64),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(ValueId(1), OriginId(0), OpKind::Deref(ValueId(0))),
                    Op::value(
                        ValueId(2),
                        OriginId(0),
                        OpKind::Field {
                            base: ValueId(1),
                            variant: Some(0),
                            field: 0,
                        },
                    ),
                    Op::value(ValueId(3), OriginId(0), OpKind::Deref(ValueId(0))),
                    Op::value(
                        ValueId(4),
                        OriginId(0),
                        OpKind::Field {
                            base: ValueId(3),
                            variant: Some(0),
                            field: 1,
                        },
                    ),
                    Op::value(
                        ValueId(5),
                        OriginId(0),
                        OpKind::Call {
                            callee: RCallee::Indirect {
                                function: ValueId(4),
                                signature: fx.t_fn_erased,
                            },
                            args: vec![ValueId(2)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(5))),
            }]),
        }
    }

    #[test]
    fn per_callee_erased_adt_safety_isolates_safe_and_nested_formatters_from_unsafe_siblings() {
        let fx = build_per_callee_fixture();

        let f_dangling = Func {
            item: test_item(201),
            sig: Signature {
                arguments: vec![fx.t_ptr_unit],
                result: fx.t_usize,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(fx.t_ptr_unit), vdef(fx.t_usize)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(0),
                        from: fx.t_ptr_unit,
                        to: fx.t_usize,
                    },
                )],
                term: RTerm::Return(Some(ValueId(1))),
            }]),
        };
        let f_fmt_u64 = Func {
            item: fx.item_fmt_u64,
            sig: Signature {
                arguments: vec![fx.t_ref_u64],
                result: fx.t_u64,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(fx.t_ref_u64), vdef(fx.t_u64)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::Deref(ValueId(0)),
                )],
                term: RTerm::Return(Some(ValueId(1))),
            }]),
        };
        let f_fmt_bad = mk_arith_formatter(&fx);
        let f_fmt_loc = mk_nested_loc_formatter(fx.item_fmt_loc, fx.t_fndef_u64, &fx);
        let f_fmt_loc_bad = mk_nested_loc_formatter(fx.item_fmt_loc_bad, fx.t_fndef_bad, &fx);

        let f_prod_u64 = mk_field_producer(
            test_item(210),
            fx.t_ref_loc,
            fx.t_u64,
            fx.t_ptr_u64,
            fx.t_fndef_u64,
            fx.t_fn_ref_u64,
            &fx,
        );
        let f_prod_loc = mk_field_producer(
            test_item(211),
            fx.t_ref_span,
            fx.t_loc,
            fx.t_ptr_loc,
            fx.t_fndef_loc,
            fx.t_fn_ref_loc,
            &fx,
        );
        let f_prod_bad = mk_field_producer(
            test_item(212),
            fx.t_ref_loc,
            fx.t_u64,
            fx.t_ptr_u64,
            fx.t_fndef_bad,
            fx.t_fn_ref_u64,
            &fx,
        );
        let f_prod_loc_bad = mk_field_producer(
            test_item(213),
            fx.t_ref_span,
            fx.t_loc,
            fx.t_ptr_loc,
            fx.t_fndef_loc_bad,
            fx.t_fn_ref_loc,
            &fx,
        );
        let f_dispatch = mk_carrier_dispatcher(&fx);

        let program = [
            (&f_dangling, &fx.interns),
            (&f_fmt_u64, &fx.interns),
            (&f_fmt_bad, &fx.interns),
            (&f_fmt_loc, &fx.interns),
            (&f_fmt_loc_bad, &fx.interns),
            (&f_prod_u64, &fx.interns),
            (&f_prod_loc, &fx.interns),
            (&f_prod_bad, &fx.interns),
            (&f_prod_loc_bad, &fx.interns),
            (&f_dispatch, &fx.interns),
        ];
        let key = (fx.t_carrier, 0, 0);
        let facts = compute_erased_cast_facts(&program, true);
        assert!(facts.non_arith_zst_erasers.is_empty());
        assert!(
            facts.safe_erased_adt_fields.is_empty(),
            "whole-field safety must fail closed when any callee is unsafe: {facts:?}"
        );
        assert!(facts
            .safe_erased_adt_callees
            .contains(&(key, fx.item_fmt_u64)));
        assert!(facts
            .safe_erased_adt_callees
            .contains(&(key, fx.item_fmt_loc)));
        assert!(!facts
            .safe_erased_adt_callees
            .contains(&(key, fx.item_fmt_bad)));
        assert!(
            !facts
                .safe_erased_adt_callees
                .contains(&(key, fx.item_fmt_loc_bad)),
            "nested formatter erasing into an unsafe callee must fail closed: {facts:?}"
        );
        assert_eq!(facts.adt_key_fn_fidx.get(&key), Some(&1));
        assert!(!facts.is_safe_adt_field_for_callee(key, None));
        assert!(facts.is_safe_adt_field_for_callee(key, Some(fx.item_fmt_u64)));
        assert!(facts.is_safe_adt_field_for_callee(key, Some(fx.item_fmt_loc)));
        assert!(!facts.is_safe_adt_field_for_callee(key, Some(fx.item_fmt_bad)));

        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::Opts::default()
        };
        let summary = ItemSummary::synthetic_available(JsName::from("per_callee_test"), None);
        let mode_for = |func: &Func| {
            let plan = crate::lower::fuse::plan(func, None, &fx.interns.types, &fx.interns, &opts);
            let mut cx = JsCx::with_plans(
                func,
                &plan,
                &fx.interns.types,
                &fx.interns,
                &opts,
                &summary,
                ProgramPlans::default(),
            );
            cx.set_erased_cast_facts(Some(&facts));
            cx.field_raw_view_mode(ValueId(1))
        };
        assert_eq!(
            mode_for(&f_prod_u64),
            FieldRawViewMode::SingleElementOnly {
                elide_field_ptr: false,
            }
        );
        assert_eq!(
            mode_for(&f_prod_loc),
            FieldRawViewMode::SingleElementOnly {
                elide_field_ptr: false,
            }
        );
        assert_eq!(mode_for(&f_prod_bad), FieldRawViewMode::General);
        assert_eq!(mode_for(&f_prod_loc_bad), FieldRawViewMode::General);

        // Stage-2 violation (`SetField` mutating `formatter`) must disqualify EVERY per-callee entry.
        let f_set_field = Func {
            item: test_item(299),
            sig: Signature {
                arguments: vec![fx.t_carrier, fx.t_fn_erased],
                result: fx.t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(fx.t_carrier), vdef(fx.t_fn_erased)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![Op::effect(
                    OriginId(0),
                    OpKind::SetField {
                        base: ValueId(0),
                        variant: Some(0),
                        field: 1,
                        v: ValueId(1),
                    },
                )],
                term: RTerm::Return(None),
            }]),
        };
        let mut stage2_bad_prog = program.to_vec();
        stage2_bad_prog.push((&f_set_field, &fx.interns));
        let stage2_bad = compute_erased_cast_facts(&stage2_bad_prog, true);
        assert!(stage2_bad.safe_erased_adt_fields.is_empty());
        assert!(stage2_bad.safe_erased_adt_callees.is_empty());
        assert!(stage2_bad.adt_key_fn_fidx.is_empty());
    }
}
