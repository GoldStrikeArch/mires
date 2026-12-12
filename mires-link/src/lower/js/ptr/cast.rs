//! Core pointer cast matrix: ZST erasure, slice/array/scalar pointer casts, byte-pointer
//! unscaling, and identity-free `raw_array_to_ref` lowering.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr::{self, BUF, OFF, PTR};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, DropGlue, ItemId, UnaryOp};
use mires_object::jir::types::{
    AdtKind, EnumRepr, FieldKey, FloatWidth, IntWidth, TypeId, TypeKind, TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::value::{self, is_slot_pointee, size_of, CLONE_PARAM};
use super::super::{shim_call, JsCx, Res};
use super::cast_aggregate::{
    has_distinct_indirect_field_shape, is_distinct_homogeneous_bytes_pair,
    is_distinct_homogeneous_elems_pair,
};
use super::offset::extract_window_slot;
use super::read_write::is_typed_array_of;
use super::use_index::{
    classify_raw_view_after_deref, collect_local_zst_adt_field_sinks, is_single_element_intrinsic,
    is_single_non_zst_wrapper_aggregate, is_thin_sized_pointee, zst_raw_pointee, OpLoc,
    PtrUseIndex, PtrUseSite, RawViewDerefStep,
};
use super::{
    offset_plus, sequenced, sequenced_vec, unwrap_offset_cond, unwrap_rt_box, FatSliceExpr,
    RawPtrExpr, ScaledSlotExpr, SlotExpr, WindowSlotExpr,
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
    pub safe_erased_adt_fields: BTreeSet<(TypeId, u32, u32)>,
}

/// Identifies a single ZST-pointer field slot `(peeled_adt_ty, variant, ptr_field_idx)`.
type AdtFieldKey = (TypeId, u32, u32);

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CandidateSpec {
    adt_ty: TypeId,
    variant: u32,
    ptr_fidx: u32,
    fn_fidx: u32,
    zst_pointee: TypeId,
    param_idx: usize,
}

impl CandidateSpec {
    fn key(self) -> AdtFieldKey {
        (self.adt_ty, self.variant, self.ptr_fidx)
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct RecordedCallee {
    item: Option<ItemId>,
    param_idx: usize,
    ref_pointee: TypeId,
    ref_pointee_is_zst: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CandidateDiscovery {
    Unique(CandidateSpec),
    Conflict,
}

impl CandidateDiscovery {
    fn merge(&mut self, other: Self) {
        match (*self, other) {
            (Self::Unique(a), Self::Unique(b)) if a == b => {}
            _ => *self = Self::Conflict,
        }
    }
}

#[derive(Default)]
struct Stage1Chunk {
    erased_cast_targets: BTreeSet<TypeId>,
    ref_to_arith_raw_types: BTreeSet<TypeId>,
    ref_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    zst_to_ref_deps: BTreeMap<TypeId, BTreeSet<TypeId>>,
    erased_ref_deps: Vec<(TypeId, TypeId, BTreeSet<AdtFieldKey>)>,
    candidate_zsts: BTreeSet<TypeId>,
    disqualified_zsts: BTreeSet<TypeId>,
    zst_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    ref_to_zst_deps: BTreeMap<TypeId, BTreeSet<TypeId>>,
    adt_candidates: BTreeMap<AdtFieldKey, CandidateDiscovery>,
}

struct ActiveCandidates {
    by_adt: BTreeMap<TypeId, Vec<CandidateSpec>>,
}

#[derive(Default)]
struct Stage2Chunk {
    disqualified_fields: BTreeSet<AdtFieldKey>,
    recorded_callees: BTreeMap<AdtFieldKey, BTreeSet<RecordedCallee>>,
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
}

#[derive(Clone)]
enum CalleeLocalOutcome {
    Safe {
        zst_deps: BTreeSet<TypeId>,
        erased_field_deps: Vec<(TypeId, BTreeSet<AdtFieldKey>)>,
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

fn trace_transmuted_fn_input(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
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

        let Some(op_loc) = def_ops.get(at).copied().flatten() else {
            break;
        };
        match &op_loc.op(func).kind {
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

fn record_ref_zst_erasure(
    func: &Func,
    interns: &Interns,
    idx: &mut Option<PtrUseIndex>,
    peeled_ref_pt: TypeId,
    zst: TypeId,
    erased_res: Option<ValueId>,
    out: &mut Stage1Chunk,
) {
    let table = &interns.types;
    if let Some(res) = erased_res {
        let index = idx.get_or_insert_with(|| PtrUseIndex::build(func, table, interns));
        if let Some(sinks) =
            collect_local_zst_adt_field_sinks(func, table, interns, index, res, zst)
        {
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
fn scan_stage1_chunk(chunk_funcs: &[(&Func, &Interns)]) -> Stage1Chunk {
    let mut out = Stage1Chunk::default();
    for &(func, interns) in chunk_funcs {
        let table = &interns.types;
        let mut idx: Option<PtrUseIndex> = None;
        let mut def_ops: Option<IndexVec<ValueId, Option<OpLoc>>> = None;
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
                                &mut def_ops,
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
                                                    let index = idx.get_or_insert_with(|| {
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
                                                                &mut idx,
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
                                        &mut idx,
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
                                                let index = idx.get_or_insert_with(|| {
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
                                                            &mut idx,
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
                                                    &mut idx,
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
                                                        let index = idx.get_or_insert_with(|| {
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
                                                        RefRawUseOutcome::SingleElementOrZst(
                                                            zsts,
                                                        ) => {
                                                            for (z, erased_res) in zsts {
                                                                record_ref_zst_erasure(
                                                                    func,
                                                                    interns,
                                                                    &mut idx,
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
            let index = idx.get_or_insert_with(|| PtrUseIndex::build(func, table, interns));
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
            })
        }
        Root::Value(rv) => {
            let rv_peeled = peel_copies(func, def_ops, rv);
            if matches!(cur_prefix.first(), Some(Proj::Deref))
                && !is_immutable_ref_value(func, table, rv_peeled)
            {
                return None;
            }
            push_proj_slice_as_steps(func, def_ops, cur_prefix, &mut steps);
            steps.extend(tail_steps);
            Some(AdtInstanceKey {
                root: Root::Value(rv_peeled),
                steps,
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
            OpKind::Deref(p) if is_immutable_ref_value(func, table, *p) => {
                let p_peeled = peel_copies(func, def_ops, *p);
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
                        ) {
                            rev_steps.reverse();
                            key.steps.extend(rev_steps);
                            return key;
                        }
                    }
                }
                rev_steps.push(InstanceStep::Deref);
                rev_steps.reverse();
                return AdtInstanceKey {
                    root: Root::Value(p_peeled),
                    steps: rev_steps,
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
                };
            }
            _ => break,
        }
    }
    rev_steps.reverse();
    AdtInstanceKey {
        root: Root::Value(cur),
        steps: rev_steps,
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
                        if fn_origin.as_ref() != Some(origin) {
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
                        if fn_origin.as_ref() != Some(origin) {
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
                    OpKind::Deref(p) if *p == cur => {
                        let Some(deref_res) = op.result else {
                            continue;
                        };
                        if !verify_erased_field_read(
                            func,
                            table,
                            interns,
                            index,
                            def_ops,
                            cell_single_write,
                            deref_res,
                            origin,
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
    adt_ty: TypeId,
    disqualified: &mut BTreeSet<AdtFieldKey>,
) {
    if let Some(specs) = by_adt.get(&adt_ty) {
        for spec in specs {
            disqualified.insert(spec.key());
        }
    }
}

fn check_boundary_ty_for_adts(
    table: &TypeTable,
    ty: TypeId,
    by_adt: &BTreeMap<TypeId, Vec<CandidateSpec>>,
    disqualified: &mut BTreeSet<AdtFieldKey>,
) {
    let peeled = table.peeled(ty);
    disqualify_adt_specs(by_adt, peeled, disqualified);
    if let Some(pt) = value::pointee_of(table, peeled) {
        let peeled_pt = table.peeled(pt);
        disqualify_adt_specs(by_adt, peeled_pt, disqualified);
        if let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
            value::kind(table, peeled_pt)
        {
            disqualify_adt_specs(by_adt, table.peeled(*elem), disqualified);
        }
    } else if let Some(TypeKind::Array { element, .. }) = value::kind(table, peeled) {
        disqualify_adt_specs(by_adt, table.peeled(*element), disqualified);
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
    disqualified: &mut BTreeSet<AdtFieldKey>,
) {
    let table = &interns.types;
    let peeled_from = table.peeled(from);
    let peeled_to = table.peeled(to);
    if kind == CastKind::Transmute && peeled_from != peeled_to {
        disqualify_adt_specs(by_adt, peeled_from, disqualified);
        disqualify_adt_specs(by_adt, peeled_to, disqualified);
    }
    if matches!(
        kind,
        CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
    ) {
        let from_pt = value::pointee_of(table, peeled_from).map(|t| table.peeled(t));
        let to_pt = value::pointee_of(table, peeled_to).map(|t| table.peeled(t));
        if let Some(fpt) = from_pt {
            if by_adt.contains_key(&fpt) && to_pt != Some(fpt) {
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
                    disqualify_adt_specs(by_adt, fpt, disqualified);
                }
            }
        }
        if let Some(tpt) = to_pt {
            if by_adt.contains_key(&tpt) {
                if let Some(fpt) = from_pt {
                    if fpt != tpt {
                        let slice_or_arr_decay = matches!(
                            value::kind(table, fpt),
                            Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. })
                                if table.peeled(*elem) == tpt
                        );
                        if !slice_or_arr_decay {
                            disqualify_adt_specs(by_adt, tpt, disqualified);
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
fn verify_stage2_chunk(
    chunk_funcs: &[(&Func, &Interns)],
    active: &ActiveCandidates,
) -> Stage2Chunk {
    let mut out = Stage2Chunk::default();
    for &(func, interns) in chunk_funcs {
        let table = &interns.types;
        let mut def_ops: Option<IndexVec<ValueId, Option<OpLoc>>> = None;
        let mut cell_single_write: Option<Vec<bool>> = None;
        let mut idx: Option<PtrUseIndex> = None;

        for block in &func.blocks {
            for op in block.all_ops() {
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
                        let Some(specs) = active.by_adt.get(&adt_ty) else {
                            continue;
                        };
                        for &spec in specs {
                            if spec.variant != *variant
                                || out.disqualified_fields.contains(&spec.key())
                            {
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
                                out.disqualified_fields.insert(spec.key());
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
                                    out.recorded_callees
                                        .entry(spec.key())
                                        .or_default()
                                        .insert(callee);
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
                            if ptr_origin.is_none() || ptr_origin != fn_origin {
                                out.disqualified_fields.insert(spec.key());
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
                        if let Some(specs) = active.by_adt.get(&table.peeled(bty)) {
                            for &spec in specs {
                                if (variant.is_none() || *variant == Some(spec.variant))
                                    && (*field == spec.ptr_fidx || *field == spec.fn_fidx)
                                {
                                    out.disqualified_fields.insert(spec.key());
                                }
                            }
                        }
                    }
                    OpKind::SetDiscriminant { base, variant } => {
                        let Some(bty) = func.ty(*base) else { continue };
                        if let Some(specs) = active.by_adt.get(&table.peeled(bty)) {
                            for &spec in specs {
                                if spec.variant == *variant {
                                    out.disqualified_fields.insert(spec.key());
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
                        let Some(specs) = active.by_adt.get(&table.peeled(bty)) else {
                            continue;
                        };
                        let v_idx = variant.unwrap_or(0);
                        for &spec in specs {
                            if spec.variant != v_idx
                                || spec.ptr_fidx != *field
                                || out.disqualified_fields.contains(&spec.key())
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
                                out.disqualified_fields.insert(spec.key());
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
                                        if let Some(specs) =
                                            active.by_adt.get(&table.peeled(cur_ty))
                                        {
                                            let v_idx = cur_variant.unwrap_or(0);
                                            for &spec in specs {
                                                if spec.variant != v_idx
                                                    || (field != spec.ptr_fidx
                                                        && field != spec.fn_fidx)
                                                    || out.disqualified_fields.contains(&spec.key())
                                                {
                                                    continue;
                                                }
                                                let at_end = step_idx + 1 == path.len();
                                                if is_raw || *mutable || !at_end {
                                                    out.disqualified_fields.insert(spec.key());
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
                                                        )
                                                    else {
                                                        out.disqualified_fields.insert(spec.key());
                                                        continue;
                                                    };
                                                    if !verify_erased_field_ref_borrow(
                                                        func, table, interns, index, defs, csw,
                                                        ref_res, &origin, spec,
                                                    ) {
                                                        out.disqualified_fields.insert(spec.key());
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
                            &mut out.disqualified_fields,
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
                                &mut out.disqualified_fields,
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
                                    &mut out.disqualified_fields,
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
                                    &mut out.disqualified_fields,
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

#[expect(
    clippy::too_many_lines,
    reason = "interprocedural bounded worklist proving a callee reference parameter never converts to an arithmetic raw pointer"
)]
fn check_callee_param_local(
    funcs: &[(&Func, &Interns)],
    func_by_item: &BTreeMap<ItemId, Option<usize>>,
    local_indices: &mut BTreeMap<usize, PtrUseIndex>,
    root_item: ItemId,
    root_param_idx: usize,
) -> CalleeLocalOutcome {
    const MAX_CALLEE_STEPS: usize = 32;
    let mut work = vec![(root_item, root_param_idx)];
    let mut visited = BTreeSet::new();
    let mut zst_deps = BTreeSet::new();
    let mut erased_field_deps = Vec::new();

    while let Some((item_id, param_idx)) = work.pop() {
        if !visited.insert((item_id, param_idx)) {
            continue;
        }
        if visited.len() > MAX_CALLEE_STEPS {
            return CalleeLocalOutcome::NeedsRefTypeCheck;
        }
        let Some(fi) = func_by_item.get(&item_id).copied().flatten() else {
            return CalleeLocalOutcome::NeedsRefTypeCheck;
        };
        let (func, interns) = funcs[fi];
        let table = &interns.types;
        let Some(&seed) = func.params().get(param_idx) else {
            return CalleeLocalOutcome::NeedsRefTypeCheck;
        };
        let Some(seed_ty) = func.ty(seed) else {
            return CalleeLocalOutcome::NeedsRefTypeCheck;
        };
        let Some(seed_pt_raw) = value::pointee_of(table, table.peeled(seed_ty)) else {
            return CalleeLocalOutcome::NeedsRefTypeCheck;
        };
        if table.crosses_transparent_union(seed_pt_raw) {
            return CalleeLocalOutcome::NeedsRefTypeCheck;
        }
        let seed_pt = table.peeled(seed_pt_raw);
        let seed_is_zst = table.is_zst(seed_pt);
        if !seed_is_zst && !is_thin_sized_pointee(table, seed_pt_raw) {
            return CalleeLocalOutcome::NeedsRefTypeCheck;
        }

        let index = local_indices
            .entry(fi)
            .or_insert_with(|| PtrUseIndex::build(func, table, interns));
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
                    PtrUseSite::Escape => return CalleeLocalOutcome::NeedsRefTypeCheck,
                    PtrUseSite::Op(op) => match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                            let Some(r) = op.result else {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
                            };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v,
                            ..
                        } if *v == cur => {
                            let Some(r) = op.result else {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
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
                            if path.as_slice() == [Proj::Deref] {
                                let Some(res) = op.result else {
                                    return CalleeLocalOutcome::NeedsRefTypeCheck;
                                };
                                queue.push(res);
                            } else if !seed_is_zst
                                && !*mutable
                                && path.len() >= 2
                                && matches!(path[0], Proj::Deref)
                                && path[1..].iter().all(|pr| {
                                    matches!(pr, Proj::Field { .. } | Proj::Downcast { .. })
                                })
                                && op
                                    .result
                                    .is_some_and(|res| ref_only_reads_by_value(func, index, res))
                            {
                                // Immutable field projection consumed strictly by value (`Deref`).
                            } else {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
                            }
                        }
                        OpKind::Call {
                            callee: RCallee::Direct { item: sub_item, .. },
                            args,
                            semantic: CallSemantic::Ordinary,
                            ..
                        } => {
                            let Some(sub_fi) = func_by_item.get(sub_item).copied().flatten() else {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
                            };
                            let (sub_func, sub_interns) = funcs[sub_fi];
                            let sub_table = &sub_interns.types;
                            let Some(cur_pt) = cur_pointee else {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
                            };
                            for (pos, &arg) in args.iter().enumerate() {
                                if arg != cur {
                                    continue;
                                }
                                let Some(&sub_param) = sub_func.params().get(pos) else {
                                    return CalleeLocalOutcome::NeedsRefTypeCheck;
                                };
                                let Some(sub_pt_raw) = sub_func.ty(sub_param).and_then(|ty| {
                                    value::pointee_of(sub_table, sub_table.peeled(ty))
                                }) else {
                                    return CalleeLocalOutcome::NeedsRefTypeCheck;
                                };
                                if sub_table.crosses_transparent_union(sub_pt_raw)
                                    || sub_table.peeled(sub_pt_raw) != cur_pt
                                {
                                    return CalleeLocalOutcome::NeedsRefTypeCheck;
                                }
                                work.push((*sub_item, pos));
                            }
                        }
                        _ if seed_is_zst => return CalleeLocalOutcome::NeedsRefTypeCheck,
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            v,
                            to,
                            ..
                        } if *v == cur => {
                            let Some(cur_pt) = cur_pointee else {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
                            };
                            let peeled_to = table.peeled(*to);
                            if let Some(z) = zst_raw_pointee(table, peeled_to) {
                                if let Some(res) = op.result {
                                    if let Some(sinks) = collect_local_zst_adt_field_sinks(
                                        func, table, interns, index, res, z,
                                    ) {
                                        if !sinks.is_empty() {
                                            erased_field_deps.push((z, sinks));
                                        }
                                        continue;
                                    }
                                }
                                zst_deps.insert(z);
                                continue;
                            }
                            if !matches!(
                                value::kind(table, peeled_to),
                                Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
                            ) {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
                            }
                            let Some(to_pt_raw) = value::pointee_of(table, peeled_to) else {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
                            };
                            if table.crosses_transparent_union(to_pt_raw)
                                || !is_thin_sized_pointee(table, to_pt_raw)
                                || table.peeled(to_pt_raw) != cur_pt
                            {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
                            }
                            let Some(r) = op.result else {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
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
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
                            };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(r) = op.result else {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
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
                            if matches!(n, Some("transmute" | "transmute_unchecked"))
                                && args.len() == 1
                            {
                                if let Some(z) = op
                                    .result
                                    .and_then(|r| func.ty(r))
                                    .and_then(|ty| zst_raw_pointee(table, ty))
                                {
                                    if let Some(res) = op.result {
                                        if let Some(sinks) = collect_local_zst_adt_field_sinks(
                                            func, table, interns, index, res, z,
                                        ) {
                                            if !sinks.is_empty() {
                                                erased_field_deps.push((z, sinks));
                                            }
                                            continue;
                                        }
                                    }
                                    zst_deps.insert(z);
                                    continue;
                                }
                            }
                            return CalleeLocalOutcome::NeedsRefTypeCheck;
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
                                    return CalleeLocalOutcome::NeedsRefTypeCheck;
                                };
                                queue.push(res);
                            } else {
                                return CalleeLocalOutcome::NeedsRefTypeCheck;
                            }
                        }
                        _ => return CalleeLocalOutcome::NeedsRefTypeCheck,
                    },
                }
            }
        }
    }

    CalleeLocalOutcome::Safe {
        zst_deps,
        erased_field_deps,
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
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates parallel chunk collection, field-scoped ADT verification, and coupled monotone fixpoint"
)]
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
            non_arith_zst_erasers: BTreeSet::new(),
            safe_erased_adt_fields: BTreeSet::new(),
        };
    }

    // Stage 1: fused parallel scan for erased_cast_targets, Pass A, Pass B, and ADT candidates.
    let stage1_chunks = map_func_chunks(funcs, scan_stage1_chunk);
    let mut erased_cast_targets = BTreeSet::new();
    let mut ref_to_arith_raw_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut ref_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut zst_to_ref_deps: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
    let mut erased_ref_deps: Vec<(TypeId, TypeId, BTreeSet<AdtFieldKey>)> = Vec::new();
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
    for (key, disc) in adt_candidates {
        if let CandidateDiscovery::Unique(spec) = disc {
            active_by_adt.entry(spec.adt_ty).or_default().push(spec);
            active_keys.insert(key);
        }
    }

    // Stage 2 & 3: whole-program fail-closed verification of candidate ADT fields & their callees.
    let mut disqualified_fields: BTreeSet<AdtFieldKey> = BTreeSet::new();
    let mut ref_to_field_deps: BTreeMap<TypeId, BTreeSet<AdtFieldKey>> = BTreeMap::new();
    let mut zst_to_field_deps: BTreeMap<TypeId, BTreeSet<AdtFieldKey>> = BTreeMap::new();
    let mut erased_field_deps: Vec<(AdtFieldKey, TypeId, BTreeSet<AdtFieldKey>)> = Vec::new();

    if !active_keys.is_empty() {
        let active = ActiveCandidates {
            by_adt: active_by_adt,
        };
        let stage2_chunks = map_func_chunks(funcs, |chunk| verify_stage2_chunk(chunk, &active));
        let mut recorded_callees: BTreeMap<AdtFieldKey, BTreeSet<RecordedCallee>> = BTreeMap::new();
        for chunk in stage2_chunks {
            disqualified_fields.extend(chunk.disqualified_fields);
            for (k, cs) in chunk.recorded_callees {
                recorded_callees.entry(k).or_default().extend(cs);
            }
        }

        // Stage 3: verify every concrete callee parameter stored into surviving candidates.
        let surviving: Vec<AdtFieldKey> = active_keys
            .difference(&disqualified_fields)
            .copied()
            .collect();
        if !surviving.is_empty() {
            let mut func_by_item: BTreeMap<ItemId, Option<usize>> = BTreeMap::new();
            for (fi, &(func, _)) in funcs.iter().enumerate() {
                func_by_item
                    .entry(func.item)
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(fi));
            }
            let mut local_indices: BTreeMap<usize, PtrUseIndex> = BTreeMap::new();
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
                    if disqualified_fields.contains(&key) {
                        break;
                    }
                    if let Some(item_id) = callee.item {
                        let outcome = callee_cache
                            .entry((item_id, callee.param_idx))
                            .or_insert_with(|| {
                                check_callee_param_local(
                                    funcs,
                                    &func_by_item,
                                    &mut local_indices,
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
                            for z in zst_deps {
                                zst_to_field_deps.entry(z).or_default().insert(key);
                            }
                            for (z, sinks) in nested {
                                erased_field_deps.push((key, z, sinks));
                            }
                            continue;
                        }
                    }
                    if callee.ref_pointee_is_zst {
                        disqualified_fields.insert(key);
                    } else {
                        ref_to_field_deps
                            .entry(callee.ref_pointee)
                            .or_default()
                            .insert(key);
                    }
                }
            }
        }
    }

    // Index conditional `erased_ref_deps` (`ref_ty` tainted iff `zst` is disqualified AND any sink
    // field is non-candidate or disqualified) and `erased_field_deps` (same for callee re-erasure).
    let mut erased_ref_by_zst: BTreeMap<TypeId, Vec<usize>> = BTreeMap::new();
    let mut erased_ref_by_field: BTreeMap<AdtFieldKey, Vec<usize>> = BTreeMap::new();
    for (di, &(_, zst, ref sinks)) in erased_ref_deps.iter().enumerate() {
        erased_ref_by_zst.entry(zst).or_default().push(di);
        for &sink in sinks {
            erased_ref_by_field.entry(sink).or_default().push(di);
        }
    }
    let mut erased_field_by_zst: BTreeMap<TypeId, Vec<usize>> = BTreeMap::new();
    let mut erased_field_by_sink: BTreeMap<AdtFieldKey, Vec<usize>> = BTreeMap::new();
    for (di, &(_, zst, ref sinks)) in erased_field_deps.iter().enumerate() {
        erased_field_by_zst.entry(zst).or_default().push(di);
        for &sink in sinks {
            erased_field_by_sink.entry(sink).or_default().push(di);
        }
    }

    // Stage 4: coupled monotone fixpoint propagating ZST, safe-ref, and ADT-field disqualifications.
    let mut zst_worklist: Vec<TypeId> = disqualified_zsts.iter().copied().collect();
    let mut ref_worklist: Vec<TypeId> = ref_to_arith_raw_types.iter().copied().collect();
    let mut field_worklist: Vec<AdtFieldKey> = disqualified_fields.iter().copied().collect();

    let trigger_erased_ref = |di: usize,
                              disqualified_zsts: &BTreeSet<TypeId>,
                              disqualified_fields: &BTreeSet<AdtFieldKey>,
                              ref_to_arith_raw_types: &mut BTreeSet<TypeId>,
                              ref_worklist: &mut Vec<TypeId>| {
        let (ref_ty, zst, ref sinks) = erased_ref_deps[di];
        if disqualified_zsts.contains(&zst)
            && sinks
                .iter()
                .any(|f| !active_keys.contains(f) || disqualified_fields.contains(f))
            && ref_to_arith_raw_types.insert(ref_ty)
        {
            ref_worklist.push(ref_ty);
        }
    };
    let trigger_erased_field =
        |di: usize,
         disqualified_zsts: &BTreeSet<TypeId>,
         disqualified_fields: &mut BTreeSet<AdtFieldKey>,
         field_worklist: &mut Vec<AdtFieldKey>| {
            let (owner_field, zst, ref sinks) = erased_field_deps[di];
            if disqualified_zsts.contains(&zst)
                && sinks
                    .iter()
                    .any(|f| !active_keys.contains(f) || disqualified_fields.contains(f))
                && disqualified_fields.insert(owner_field)
            {
                field_worklist.push(owner_field);
            }
        };

    while !zst_worklist.is_empty() || !ref_worklist.is_empty() || !field_worklist.is_empty() {
        while let Some(bad_z) = zst_worklist.pop() {
            if let Some(preds) = zst_rev_edges.get(&bad_z) {
                for &pred_z in preds {
                    if disqualified_zsts.insert(pred_z) {
                        zst_worklist.push(pred_z);
                    }
                }
            }
            if let Some(ref_tys) = zst_to_ref_deps.get(&bad_z) {
                for &t in ref_tys {
                    if ref_to_arith_raw_types.insert(t) {
                        ref_worklist.push(t);
                    }
                }
            }
            if let Some(fields) = zst_to_field_deps.get(&bad_z) {
                for &fk in fields {
                    if disqualified_fields.insert(fk) {
                        field_worklist.push(fk);
                    }
                }
            }
            if let Some(dep_idxs) = erased_ref_by_zst.get(&bad_z) {
                for &di in dep_idxs {
                    trigger_erased_ref(
                        di,
                        &disqualified_zsts,
                        &disqualified_fields,
                        &mut ref_to_arith_raw_types,
                        &mut ref_worklist,
                    );
                }
            }
            if let Some(dep_idxs) = erased_field_by_zst.get(&bad_z) {
                for &di in dep_idxs {
                    trigger_erased_field(
                        di,
                        &disqualified_zsts,
                        &mut disqualified_fields,
                        &mut field_worklist,
                    );
                }
            }
        }
        while let Some(bad_ref) = ref_worklist.pop() {
            if let Some(preds) = ref_rev_edges.get(&bad_ref) {
                for &pred_ref in preds {
                    if ref_to_arith_raw_types.insert(pred_ref) {
                        ref_worklist.push(pred_ref);
                    }
                }
            }
            if let Some(zsts) = ref_to_zst_deps.get(&bad_ref) {
                for &z in zsts {
                    if disqualified_zsts.insert(z) {
                        zst_worklist.push(z);
                    }
                }
            }
            if let Some(fields) = ref_to_field_deps.get(&bad_ref) {
                for &fk in fields {
                    if disqualified_fields.insert(fk) {
                        field_worklist.push(fk);
                    }
                }
            }
        }
        while let Some(bad_field) = field_worklist.pop() {
            if let Some(dep_idxs) = erased_ref_by_field.get(&bad_field) {
                for &di in dep_idxs {
                    trigger_erased_ref(
                        di,
                        &disqualified_zsts,
                        &disqualified_fields,
                        &mut ref_to_arith_raw_types,
                        &mut ref_worklist,
                    );
                }
            }
            if let Some(dep_idxs) = erased_field_by_sink.get(&bad_field) {
                for &di in dep_idxs {
                    trigger_erased_field(
                        di,
                        &disqualified_zsts,
                        &mut disqualified_fields,
                        &mut field_worklist,
                    );
                }
            }
        }
    }

    let non_arith_zst_erasers = candidate_zsts
        .difference(&disqualified_zsts)
        .copied()
        .collect();
    let safe_erased_adt_fields = active_keys
        .difference(&disqualified_fields)
        .copied()
        .collect();
    ErasedCastFacts {
        erased_cast_targets,
        non_arith_zst_erasers,
        safe_erased_adt_fields,
    }
}

/// Arguments to [`JsCx::cast_pointer_sized`].
struct PointerCast {
    from_pointee: TypeId,
    to_pointee: TypeId,
    from: TypeId,
    to: TypeId,
    value: Expr,
    depth: u32,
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
        self.cast_pointer_at(from_pointee, to_pointee, value, 0)
    }

    fn cast_pointer_at(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
        depth: u32,
    ) -> Res<Expr> {
        let table = self.table;
        if depth >= CAST_DEPTH {
            return Ok(self.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`",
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
                    return Ok(shim_call(ShimHelper::PodInitSlot, vec![value, dag]));
                }
                if let Some((_, _, dag)) = self.classify_pod_elem_dag_auto(to) {
                    return Ok(shim_call(ShimHelper::PodInitSlot, vec![value, dag]));
                }
            }
            return Ok(value);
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
        })
    }

    fn cast_slice_to_slice(
        &mut self,
        from_element: TypeId,
        to_element: TypeId,
        value: Expr,
        depth: u32,
    ) -> Res<Expr> {
        let table = self.table;
        let from_el = table.peeled(from_element);
        let to_el = table.peeled(to_element);
        if size_of(table, from_el) == size_of(table, to_el) {
            if let Some(converted) = self.cast_equal_size_slice(from_el, to_el, &value) {
                return Ok(converted);
            }
            return match (value::kind(table, from_el), value::kind(table, to_el)) {
                (
                    Some(TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W8,
                    }),
                    Some(TypeKind::Integer {
                        signed: true,
                        width: IntWidth::W8,
                    }),
                ) => Ok(shim_call(
                    ShimHelper::ByteSign,
                    vec![value, Expr::Bool(true)],
                )),
                (
                    Some(TypeKind::Integer {
                        signed: true,
                        width: IntWidth::W8,
                    }),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W8,
                    }),
                ) => Ok(shim_call(
                    ShimHelper::ByteSign,
                    vec![value, Expr::Bool(false)],
                )),
                _ => Ok(value),
            };
        }
        // Different-sized raw slice pointer cast (`*const [u8] as *const [u16]`,
        // `*const [u16] as *const [u8]`, `*const [u32] as *const [u16]`, etc.):
        // Rust preserves the slice length metadata `$l` unchanged while converting the
        // thin data pointer.
        let (setup, slice_expr) = self.reread(value, &[BUF, OFF, ptr::LEN]);
        let slice = FatSliceExpr::from_expr(slice_expr);
        let thin = if table.is_zst(from_el) {
            slice.buf()
        } else {
            SlotExpr::new(slice.buf(), slice.off()).into_expr()
        };
        let converted = match self.cast_scalar_reinterp_ptr(from_element, to_element, thin) {
            Ok(reinterp) => reinterp,
            Err(thin) => self.cast_pointer_at(from_element, to_element, thin, depth + 1)?,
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
        Ok(sequenced(setup, rebuilt))
    }

    fn cast_pointer_sized(&mut self, cast: PointerCast) -> Res<Expr> {
        let PointerCast {
            from_pointee,
            to_pointee,
            from,
            to,
            value,
            depth,
        } = cast;
        let table = self.table;
        let unsupported = |this: &mut Self| {
            Ok(this.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`",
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
                return self.cast_slice_to_slice(*from_element, *to_element, value, depth);
            }
            (Some(TypeKind::Slice(element)), _) => {
                return self.cast_pointer_at(*element, to, value, depth + 1);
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
        ) {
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
                },
                element,
                length,
                is_vec_alloc_hook,
            )? {
                return Ok(expr);
            }
        }
        if from_size == 1 && to_size == 1 && !table.is_indirect(from) && !table.is_indirect(to) {
            if let Some(zero) = self.non_byte_zero_factory(to_pointee) {
                return Ok(shim_call(
                    ShimHelper::Retype,
                    vec![value, jsast::num(1), zero],
                ));
            }
            match (byte_signedness(table, from), byte_signedness(table, to)) {
                (Some(false), Some(true)) => {
                    return Ok(shim_call(
                        ShimHelper::ByteSign,
                        vec![value, Expr::Bool(true)],
                    ));
                }
                (Some(true), Some(false)) => {
                    return Ok(shim_call(
                        ShimHelper::ByteSign,
                        vec![value, Expr::Bool(false)],
                    ));
                }
                _ => {}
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
        if from_size == to_size
            && table.is_indirect(from) == table.is_indirect(to)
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
                )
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
            true,
        ) {
            // For `MaybeUninit<Agg> -> *mut T` with no offset-0 prefix or equal-size POD view
            // (where `cast_initialized_aggregate_ptr` only matched byte-scaling), still allow
            // uninitialized scratch allocation while keeping initialized values on `scale`.
            if table.is_indirect(from)
                && table.crosses_transparent_union(from_pointee)
                && to_size == 1
                && !table.is_indirect(to)
                && !(self.opts.is_optimized()
                    && self.all_scale_casts_flow_only_to_dealloc(from, to))
                && !matches!(
                    self.classify_pod_byte_dag(from),
                    Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
                )
                && !(!self.byte_views.elide_scale_scalar()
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
                    )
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
                    if let Ok(fallback) =
                        self.cast_pointer_at(element, cast.to, unwindowed, cast.depth + 1)
                    {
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
                .cast_pointer_at(element, cast.to, unwindowed, cast.depth + 1)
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
        if !self.opts.is_optimized() || length == 0 || self.byte_views.raw_byte_derefs() {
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
            let cond = and(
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
                    jsast::binary(
                        BinOp::Le,
                        offset_plus(&off, length),
                        jsast::member(buf.clone(), "length"),
                    ),
                ),
            );
            let sub = jsast::method_call(
                buf.clone(),
                "subarray",
                vec![off.clone(), offset_plus(&off, length)],
            );
            let fb = fallback_args(ptr::window_slot(buf, off, length));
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
        reason = "mirrors PointerCast fields plus precomputed pointee size and hook flag"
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
    ) -> Option<Expr> {
        let table = self.table;
        let (to_element, width) = self.flat_array_shape(to)?;
        let element = table.peeled(to_element);
        let element_size = size_of(table, element);
        let same_elem = same_array_repr(table, self.pod_flat, element, from, 0);
        let keyed: SlotExpr = if same_elem {
            Some(SlotExpr::from_expr(value.clone()))
        } else if from_size == 1
            && !table.is_indirect(from)
            && element_size == Some(1)
            && !table.is_indirect(element)
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            if let Some(zero) = self.non_byte_zero_factory(to_element) {
                Some(SlotExpr::from_expr(shim_call(
                    ShimHelper::Retype,
                    vec![value.clone(), jsast::num(1), zero],
                )))
            } else {
                match (
                    byte_signedness(table, from),
                    byte_signedness(table, element),
                ) {
                    (Some(false), Some(true)) => Some(SlotExpr::from_expr(shim_call(
                        ShimHelper::ByteSign,
                        vec![value.clone(), Expr::Bool(true)],
                    ))),
                    (Some(true), Some(false)) => Some(SlotExpr::from_expr(shim_call(
                        ShimHelper::ByteSign,
                        vec![value.clone(), Expr::Bool(false)],
                    ))),
                    _ => Some(SlotExpr::from_expr(value.clone())),
                }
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
        } else if !self.byte_views.elide_scale_scalar()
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
        }?;
        if width == 1 && same_elem {
            return Some(keyed.into_pod_window(None).into_expr());
        }
        if !same_elem {
            return Some(keyed.into_pod_window(Some(width)).into_expr());
        }
        Some(keyed.into_window(self, width).into_expr())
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
            if !self.byte_views.elide_scale_scalar() {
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
        let fp = (!self.byte_views.elide_scale_scalar()).then(|| type_fp(table, to));
        if !table.crosses_transparent_union(from_pointee)
            && self.scalar_view_kind(to_pointee).is_none()
            && self.pod_flat_layout(to).is_none()
        {
            if let Some((kind, size, dag)) = self.classify_pod_byte_dag(to) {
                if kind == super::super::pod_codec::PodByteKind::HomogeneousBytes
                    || (kind == super::super::pod_codec::PodByteKind::PodScalars
                        && !skip_zero_factory
                        && !self.byte_views.elide_scale_scalar())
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

    /// A zero factory for a type whose zero is not the byte zero
    /// (`alloc_support.rs::non_byte_zero_factory`).
    fn non_byte_zero_factory(&self, ty: TypeId) -> Option<Expr> {
        let value = self.zero_value_for_heap(
            ty,
            self.heap().native_string_enabled,
            self.heap().native_vec_enabled,
        )?;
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

/// Whether one side is an ADT (JS object) and the other is an Array/Tuple/`PodFlat` (JS array /
/// TypedArray), so equal byte size and `is_indirect` do NOT imply an identical JS container
/// representation.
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
                Some(TypeKind::Adt {
                    kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                    ..
                })
            )
    };
    let is_arr = |ty: TypeId| {
        is_flat(ty)
            || matches!(
                value::kind(table, ty),
                Some(TypeKind::Array { .. } | TypeKind::Tuple(_))
            )
    };
    (is_obj(a) && is_arr(b)) || (is_arr(a) && is_obj(b))
}

/// Whether `agg` is a struct or tuple carrying a zero-length alignment-marker array `[target; 0]`
/// (such as `core::slice::rotate`'s `([usize; 32], [T; 0])`).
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
        TypeKind::Tuple(_) => desc.js.fields.as_slice(),
        _ => return false,
    };
    fields.iter().any(|f| {
        matches!(
            value::kind(table, table.peeled(f.ty)),
            Some(TypeKind::Array { element, length: 0 }) if table.peeled(*element) == target
        )
    })
}

/// Signedness of a 1-byte direct integer or `#[repr(u8|i8)]` fieldless numeric enum
/// (`u8`, `i8`, `tinystr::AsciiByte`, `utf_types::Ascii`).
fn byte_signedness(table: &TypeTable, ty: TypeId) -> Option<bool> {
    let peeled = table.peeled(ty);
    match value::kind(table, peeled) {
        Some(TypeKind::Integer {
            signed,
            width: IntWidth::W8,
        }) => Some(*signed),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        }) if !table.is_indirect(peeled) => match table.enum_repr(peeled) {
            Some(EnumRepr::Number {
                signed,
                width: IntWidth::W8,
            }) => Some(signed),
            _ => None,
        },
        _ => None,
    }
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
