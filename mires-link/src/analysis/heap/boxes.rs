//! Per-type `_boxes` WeakMap tracking, `raw_field_projected_defs`, `plain_box_only`,
//! direct ref-copy elision, and ZST/field-slot address-observation analysis.

#![deny(clippy::wildcard_enum_match_arm)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jir_ssa::repr::{
    Carrier, CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    StandardOperation,
};
use mires_object::jir::types::{AdtKind, FloatWidth, IntWidth, TypeId, TypeKind, TypeTable};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::intrinsic::IntrinsicId;
use crate::analysis::type_escape::TrackedSet;
use crate::analysis::vocab::{ParamMask, PreAbiParam};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;

use super::{
    debug_enabled, debug_verbose, non_adt_box_key, non_adt_elem_key, NonAdtBoxKey, NonAdtElemKey,
    RawAllocReach, ZstKey,
};

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct BoxedSet {
    pub(super) boxed_defs: BTreeSet<DefinitionId>,
    pub(super) boxed_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    pub(super) boxed_array_elems: BTreeSet<NonAdtElemKey>,
    pub(super) all_arrays_boxed: bool,
    pub(super) all_non_adt_boxed: bool,
    pub(super) all_adts_boxed: bool,
}

impl BoxedSet {
    pub(super) fn any_boxed(&self) -> bool {
        self.all_adts_boxed
            || self.all_non_adt_boxed
            || !self.boxed_defs.is_empty()
            || !self.boxed_non_adt_keys.is_empty()
    }

    pub(super) fn is_empty(&self) -> bool {
        !self.any_boxed() && !self.all_arrays_boxed && self.boxed_array_elems.is_empty()
    }

    pub(super) fn merge(&mut self, other: BoxedSet) {
        self.boxed_defs.extend(other.boxed_defs);
        self.boxed_non_adt_keys.extend(other.boxed_non_adt_keys);
        self.boxed_array_elems.extend(other.boxed_array_elems);
        self.all_arrays_boxed |= other.all_arrays_boxed;
        self.all_non_adt_boxed |= other.all_non_adt_boxed;
        self.all_adts_boxed |= other.all_adts_boxed;
    }

    pub(super) fn merge_ref(&mut self, other: &BoxedSet) {
        self.boxed_defs.extend(other.boxed_defs.iter().copied());
        self.boxed_non_adt_keys
            .extend(other.boxed_non_adt_keys.iter().cloned());
        self.boxed_array_elems
            .extend(other.boxed_array_elems.iter().copied());
        self.all_arrays_boxed |= other.all_arrays_boxed;
        self.all_non_adt_boxed |= other.all_non_adt_boxed;
        self.all_adts_boxed |= other.all_adts_boxed;
    }

    fn record(&mut self, table: &TypeTable, pod_flat: Option<&PodFlatPlan>, ty: TypeId) {
        let peeled = table.peeled(ty);
        if !table.is_indirect(peeled) || !value::is_slot_pointee(table, peeled) {
            return;
        }
        if let Some(TypeKind::Array { element, .. }) = table.get(peeled).map(|d| &d.kind) {
            self.boxed_array_elems
                .insert(non_adt_elem_key(table, *element));
            return;
        }
        if pod_flat.is_some_and(|pf| pf.contains(table, peeled)) {
            self.boxed_array_elems
                .insert(non_adt_elem_key(table, peeled));
            return;
        }
        let Some(desc) = table.get(peeled) else {
            self.all_adts_boxed = true;
            self.all_non_adt_boxed = true;
            self.all_arrays_boxed = true;
            return;
        };
        match &desc.kind {
            TypeKind::Adt { def, .. } => {
                self.boxed_defs.insert(*def);
            }
            TypeKind::Dynamic { .. } => {
                // Dynamic pointee itself doesn't name a concrete ADT; concrete sources are recorded
                // at the `CastKind::PointerCoercion` (unsize) site.
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => match non_adt_box_key(table, peeled) {
                Some(key) => {
                    self.boxed_non_adt_keys.insert(key);
                }
                None => {
                    self.all_non_adt_boxed = true;
                }
            },
        }
    }
    fn into_tracked(
        self,
    ) -> (
        TrackedSet<DefinitionId>,
        TrackedSet<NonAdtBoxKey>,
        TrackedSet<NonAdtElemKey>,
    ) {
        (
            TrackedSet::from_parts(self.all_adts_boxed, self.boxed_defs),
            TrackedSet::from_parts(self.all_non_adt_boxed, self.boxed_non_adt_keys),
            TrackedSet::from_parts(self.all_arrays_boxed, self.boxed_array_elems),
        )
    }
}

/// Returns the set of `OpKind::Cast`/`OpKind::RawView` result `ValueId`s (from `&T`/`&mut T` to
/// `*const T`/`*mut T` with the exact same non-union indirect non-array non-DST pointee `T`) whose
/// every use in `func` only reads/writes the object in place (`copy`/`copy_nonoverlapping` with
/// count 1 as `src`, `typed_swap_nonoverlapping`, `read_via_copy`, `Deref`, or `StoreThrough`),
/// respecting selected [`PodFlatPlan`] flat byte structs/tuples.
///
/// Under Tier A without non-RC raw allocs, those pointers can stay as the bare reference without
/// calling `__rt.box(o)` (avoiding `_boxes` WeakMap tracking for `T` across the entire program).
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive OpKind/RTerm use audit for bare-reference cast eligibility"
)]
pub fn direct_ref_copy_one_casts_with_pod_flat(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&PodFlatPlan>,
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
                        | IntrinsicId::SizeOfVal
                        | IntrinsicId::AlignOfVal
                        | IntrinsicId::MinAlignOfVal
                        | IntrinsicId::NeedsDrop
                        | IntrinsicId::TypeId
                        | IntrinsicId::TypeIdEq
                        | IntrinsicId::TypeName
                        | IntrinsicId::ArithOffset
                        | IntrinsicId::Offset
                        | IntrinsicId::ExactDiv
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
                | OpKind::VtableEq { .. } => {
                    op.kind.for_each_use(|u| {
                        bad_uses[u] = true;
                    });
                }
            }
        }
        block.term.for_each_use(|u| {
            bad_uses[u] = true;
        });
    }

    let mut out = BTreeSet::new();
    for (cand, &count) in good_uses.iter_enumerated() {
        if count == 0 || bad_uses[cand] {
            continue;
        }
        let (ref_val, from_ty, to_ty) = if let Some(OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
            v,
            from,
            to,
        }) = defs[cand]
        {
            (*v, *from, *to)
        } else if let Some(OpKind::RawView {
            root: Root::Value(v),
            path,
            ..
        }) = defs[cand]
        {
            if !matches!(path.as_slice(), [Proj::Deref]) {
                continue;
            }
            let (Some(from), Some(to)) = (func.ty(*v), func.ty(cand)) else {
                continue;
            };
            (*v, from, to)
        } else {
            continue;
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
            continue;
        }
        let (Some(from_pt), Some(to_pt)) = (
            value::pointee_of(table, from_ty),
            value::pointee_of(table, to_ty),
        ) else {
            continue;
        };
        if value::is_raw(table, from_ty)
            || !value::is_raw(table, to_ty)
            || table.pointer_form(from_ty) != Some(mires_object::jir::types::PointerForm::Thin)
        {
            continue;
        }
        if table
            .get(from_pt)
            .is_none_or(|d| d.js.crosses_transparent_union)
            || table
                .get(to_pt)
                .is_none_or(|d| d.js.crosses_transparent_union)
        {
            continue;
        }
        let peeled = table.peeled(from_pt);
        if peeled != table.peeled(to_pt)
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
        {
            continue;
        }
        out.insert(cand);
    }
    out
}

/// Peels pointer/wrapper layers (`&T`, `&mut T`, `*const T`, `*mut T`, `Box<T>`, `Unique<T>`,
/// `NonNull<T>`, `Pin<P>`) down to the underlying concrete pointee type `T`.
fn peel_unsize_pointee(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..8 {
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind)? {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                return Some(table.peeled(*pointee));
            }
            TypeKind::Adt { kind, .. } => {
                let fields = match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        fields.as_slice()
                    }
                    AdtKind::Enum { variants, .. } => {
                        if variants.len() == 1 {
                            variants[0].fields.as_slice()
                        } else {
                            return Some(peeled);
                        }
                    }
                    AdtKind::Opaque => return Some(peeled),
                };
                let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
                let first = non_zst.next()?;
                if non_zst.next().is_some() {
                    return Some(peeled);
                }
                ty = first.ty;
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => return Some(peeled),
        }
    }
    None
}

pub(crate) fn target_is_dynamic(table: &TypeTable, ty: TypeId) -> bool {
    let Some(pointee) = peel_unsize_pointee(table, ty) else {
        return false;
    };
    if matches!(
        table.get(pointee).map(|d| &d.kind),
        Some(TypeKind::Dynamic { .. })
    ) {
        return true;
    }
    table.unsized_tail(pointee).is_some_and(|tail| {
        matches!(
            table.get(table.peeled(tail.ty)).map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. })
        )
    })
}

/// Abstract backing representation of a place during [`raw_view_may_box`] projection walks,
/// replacing four interacting booleans (`has_storage`, `object`, `identity`, `raw_identity`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlaceBacking {
    /// Direct value or unboxed cell with no `{ $b, $o }` backing slot.
    DirectValue,
    /// Bare indirect JS object reference (not yet wrapped in a `{ $b, $o }` slot).
    BareIndirectObject,
    /// Already backed by a `{ $b, $o }` slot (boxed cell, raw slot pointer, slice/array element,
    /// or non-transparent sized struct field).
    BackingSlot,
    /// Deref of an unsized or unsized-tail pointer carrying fat-pointer identity.
    UnsizedIdentity { is_raw: bool },
}

/// Exact abstract mirror of `lower/js/place.rs::{walk_place, raw_view}` to determine whether an
/// `OpKind::RawView { root, path, .. }` can emit `__rt.box(...)` or `ref_to_raw(...)` on a bare
/// indirect object (requiring `_boxes` registration), as opposed to constructing a `{ buf, off }`
/// slot directly from a boxed cell, raw pointer, slice element, or non-transparent struct field.
fn raw_view_may_box(func: &Func, table: &TypeTable, root: &Root, path: &[Proj]) -> bool {
    let is_object_ty = |t: TypeId| {
        table.is_indirect(t) && value::is_slot_pointee(table, t) && table.unsized_tail(t).is_none()
    };
    let (mut ty, mut backing) = match root {
        Root::Cell(c) => {
            let Some(cell) = func.cells.get(*c) else {
                return true;
            };
            let backing = if cell.boxed {
                PlaceBacking::BackingSlot
            } else {
                PlaceBacking::DirectValue
            };
            (cell.ty, backing)
        }
        Root::Value(v) => {
            let Some(t) = func.ty(*v) else {
                return true;
            };
            let backing = if is_object_ty(t) {
                PlaceBacking::BareIndirectObject
            } else {
                PlaceBacking::DirectValue
            };
            (t, backing)
        }
    };
    let mut variant: Option<u32> = None;

    for proj in path {
        match proj {
            Proj::Downcast { variant: v } => {
                if matches!(backing, PlaceBacking::UnsizedIdentity { .. }) {
                    backing = PlaceBacking::DirectValue;
                }
                variant = Some(*v);
            }
            Proj::Deref => {
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return true;
                };
                let shape = table.peeled(pointee);
                backing = if matches!(
                    value::kind(table, shape),
                    Some(TypeKind::Dynamic { .. } | TypeKind::Slice(_) | TypeKind::Str)
                ) {
                    PlaceBacking::UnsizedIdentity { is_raw: false }
                } else if table.unsized_tail(shape).is_some() {
                    PlaceBacking::UnsizedIdentity {
                        is_raw: value::is_raw(table, ty),
                    }
                } else if value::is_slot(table, ty) {
                    PlaceBacking::BackingSlot
                } else if is_object_ty(pointee) {
                    PlaceBacking::BareIndirectObject
                } else {
                    PlaceBacking::DirectValue
                };
                ty = pointee;
                variant = None;
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let Some(desc) = table.field(ty, variant, *field) else {
                    return true;
                };
                let transparent =
                    matches!(desc.key, mires_object::jir::types::FieldKey::Transparent);
                if transparent {
                    if matches!(backing, PlaceBacking::UnsizedIdentity { .. }) {
                        backing = PlaceBacking::DirectValue;
                    }
                } else {
                    backing = if table.get(*field_ty).is_some_and(|d| d.layout.is_sized()) {
                        PlaceBacking::BackingSlot
                    } else {
                        PlaceBacking::DirectValue
                    };
                }
                ty = *field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, ty)
                else {
                    return true;
                };
                backing = PlaceBacking::BackingSlot;
                ty = *element;
                variant = None;
            }
            Proj::Subslice { .. } => {
                // Conservative: fixed-size subslice patterns may yield an array place.
                backing = PlaceBacking::DirectValue;
                variant = None;
            }
        }
    }

    if value::is_str(table, ty) {
        return false;
    }
    match backing {
        PlaceBacking::UnsizedIdentity { is_raw: true } | PlaceBacking::BackingSlot => false,
        PlaceBacking::UnsizedIdentity { is_raw: false } => {
            table.unsized_tail(ty).is_some()
                || (value::is_slot_pointee(table, ty) && table.is_indirect(ty))
        }
        PlaceBacking::BareIndirectObject => value::is_slot_pointee(table, ty),
        PlaceBacking::DirectValue => value::is_slot_pointee(table, ty) && table.is_indirect(ty),
    }
}

/// Returns `(zst_key, parent_ty)` when a `BorrowView` or `RawView` path projects a
/// non-transparent zero-sized field out of a bare indirect aggregate (`place.rs::step_field` emits
/// `__rt.box(container)` when that ZST field's pointer address may be observed).
fn zst_field_boxed_container(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> Option<(ZstKey, TypeId)> {
    let (mut ty, mut has_storage) = match root {
        Root::Cell(c) => {
            let cell = func.cells.get(*c)?;
            (cell.ty, cell.boxed)
        }
        Root::Value(v) => (func.ty(*v)?, false),
    };
    let mut variant: Option<u32> = None;

    for proj in path {
        match proj {
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Deref => {
                let pointee = value::pointee_of(table, ty)?;
                if table.is_zst(pointee) {
                    return None;
                }
                let shape = table.peeled(pointee);
                has_storage = if matches!(
                    value::kind(table, shape),
                    Some(TypeKind::Dynamic { .. } | TypeKind::Slice(_) | TypeKind::Str)
                ) || table.unsized_tail(shape).is_some()
                {
                    false
                } else {
                    value::is_slot(table, ty)
                };
                ty = pointee;
                variant = None;
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let desc = table.field(ty, variant, *field)?;
                let transparent =
                    matches!(desc.key, mires_object::jir::types::FieldKey::Transparent);
                if table.is_zst(*field_ty) {
                    let parent_ty = table.peeled(ty);
                    let parent_size = table
                        .get(parent_ty)
                        .and_then(|d| d.layout.size())
                        .unwrap_or(0);
                    if !has_storage && parent_size > 0 && table.is_indirect(parent_ty) {
                        return Some((zst_key_of(table, *field_ty), parent_ty));
                    }
                    return None;
                }
                if !transparent {
                    has_storage = table.get(*field_ty).is_some_and(|d| d.layout.is_sized());
                }
                ty = *field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, ty)
                else {
                    return None;
                };
                if table.is_zst(ty) || table.is_zst(*element) {
                    return None;
                }
                has_storage = true;
                ty = *element;
                variant = None;
            }
            Proj::Subslice { .. } => {
                if table.is_zst(ty) {
                    return None;
                }
                has_storage = false;
                variant = None;
            }
        }
    }
    None
}

/// Marks indirect aggregate containers along a `RawView` path whose non-transparent field or
/// element has a raw pointer taken (`&raw const (*e1).d` produces `{ $b: e1_obj, $o: "d" }`).
/// Subsequent whole-element writes to the container (`*e1 = ...`, `ptr::swap`, `ptr::copy`)
/// must overwrite `e1_obj` in place via `_put` rather than replacing `buf[off] = new_val`.
fn mark_raw_view_containers(
    func: &Func,
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    root: &Root,
    path: &[Proj],
    boxed: &mut BoxedSet,
) {
    let mut ty = match root {
        Root::Cell(c) => match func.cells.get(*c) {
            Some(cell) => cell.ty,
            None => return,
        },
        Root::Value(v) => match func.ty(*v) {
            Some(t) => t,
            None => return,
        },
    };
    let mut variant: Option<u32> = None;

    for proj in path {
        match proj {
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Deref => {
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return;
                };
                ty = pointee;
                variant = None;
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let Some(desc) = table.field(ty, variant, *field) else {
                    return;
                };
                let transparent =
                    matches!(desc.key, mires_object::jir::types::FieldKey::Transparent);
                if !transparent && table.is_indirect(ty) && value::is_slot_pointee(table, ty) {
                    boxed.record(table, pod_flat, ty);
                }
                ty = *field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if table.is_indirect(ty) && value::is_slot_pointee(table, ty) {
                    boxed.record(table, pod_flat, ty);
                }
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, ty)
                else {
                    return;
                };
                ty = *element;
                variant = None;
            }
            Proj::Subslice { .. } => {
                variant = None;
            }
        }
    }
}

/// Lifetime-independent key for a ZST pointer pointee (e.g. `core::fmt::rt::Opaque` vs `()`),
/// allowing type-erased reference casts (`&T as *const Opaque`) to remain isolated from unrelated
/// ZST pointer operations (`*const () as usize` in `Arc::drop`).
pub(super) fn zst_key_of(table: &TypeTable, ty: TypeId) -> ZstKey {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return ZstKey::Other;
    };
    match &desc.kind {
        TypeKind::Tuple(elems) => {
            if elems.is_empty() {
                ZstKey::Unit
            } else {
                ZstKey::Other
            }
        }
        TypeKind::Adt { def, .. } => ZstKey::Adt(*def),
        TypeKind::Array { length, .. } => {
            if *length == 0 {
                ZstKey::Array0
            } else {
                ZstKey::Other
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => ZstKey::Other,
    }
}

/// Lifetime-independent structural key for a direct non-ZST slot pointee type `F` (e.g. `i32`,
/// `&str`, `Option<NonZeroU32>`). Borrowing a non-transparent field `f: F` out of an indirect
/// aggregate `C` produces `{ $b: c, $o: "f" }`; if any site observes the address or ordering of a
/// pointer to `F` (`__rt.addr`, `ptr_eq`, `offset_from`, etc.), `_addr_resolve` resolves `c` via
/// `__rt._boxes`, so `C` must retain `_boxes` tracking (`nv_box_track_slot` / `_put`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum FieldSlotKey {
    Int(IntWidth, bool),
    Float(FloatWidth),
    Bool,
    Char,
    Adt(DefinitionId),
    PtrStr,
    PtrSlice,
    PtrDyn,
    PtrOther,
    FnPtr,
    Tuple(usize),
    Array(u64),
    Other,
}

fn is_direct_slot_pointee(table: &TypeTable, ty: TypeId) -> bool {
    !table.is_zst(ty) && !table.is_indirect(ty) && value::is_slot_pointee(table, ty)
}

fn field_slot_key_of(table: &TypeTable, ty: TypeId) -> FieldSlotKey {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return FieldSlotKey::Other;
    };
    match &desc.kind {
        TypeKind::Integer { width, signed } => FieldSlotKey::Int(*width, *signed),
        TypeKind::Float(width) => FieldSlotKey::Float(*width),
        TypeKind::Bool => FieldSlotKey::Bool,
        TypeKind::Char => FieldSlotKey::Char,
        TypeKind::Adt { def, .. } => FieldSlotKey::Adt(*def),
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            match table.get(table.peeled(*pointee)).map(|d| &d.kind) {
                None => FieldSlotKey::PtrOther,
                Some(kind) => match kind {
                    TypeKind::Str => FieldSlotKey::PtrStr,
                    TypeKind::Slice(_) => FieldSlotKey::PtrSlice,
                    TypeKind::Dynamic { .. } => FieldSlotKey::PtrDyn,
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Never
                    | TypeKind::Tuple(_)
                    | TypeKind::Array { .. }
                    | TypeKind::Reference { .. }
                    | TypeKind::RawPointer { .. }
                    | TypeKind::Adt { .. }
                    | TypeKind::Pattern(_)
                    | TypeKind::Opaque
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::CoroutineClosure { .. }
                    | TypeKind::Foreign(_) => FieldSlotKey::PtrOther,
                },
            }
        }
        TypeKind::FnPtr { .. } => FieldSlotKey::FnPtr,
        TypeKind::Tuple(elems) => FieldSlotKey::Tuple(elems.len()),
        TypeKind::Array { length, .. } => FieldSlotKey::Array(*length),
        TypeKind::Str
        | TypeKind::Never
        | TypeKind::Slice(_)
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => FieldSlotKey::Other,
    }
}

/// Returns `true` when every use of a `PointerExposeProvenance` integer result `val` only
/// checks low alignment bits (`& 1|3|7|15` or `% 2|4|8|16`) or compares against `0` (null check).
/// Those lower to `__rt.ptr_align_mask` / `__rt.ptr_is_null` without reading `__rt._boxes`.
fn is_align_mask_or_null_check(func: &Func, val: ValueId) -> bool {
    let const_u64 = |v: ValueId| -> Option<u64> {
        for block in &func.blocks {
            for op in block.all_ops() {
                if op.result == Some(v) {
                    if let OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                        bits,
                        ..
                    }) = &op.kind
                    {
                        return u64::try_from(*bits).ok();
                    }
                    return None;
                }
            }
        }
        None
    };
    let mut saw_use = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            let mut uses_val = false;
            op.kind.for_each_use(|v| {
                if v == val {
                    uses_val = true;
                }
            });
            if !uses_val {
                continue;
            }
            saw_use = true;
            let benign = if let OpKind::Binary { op: bop, l, r, .. } = &op.kind {
                if *bop == BinaryOp::BitAnd {
                    let other = if *l == val { *r } else { *l };
                    matches!(const_u64(other), Some(1 | 3 | 7 | 15))
                } else if *bop == BinaryOp::Rem && *l == val {
                    matches!(const_u64(*r), Some(2 | 4 | 8 | 16))
                } else if matches!(bop, BinaryOp::Eq | BinaryOp::Ne) {
                    let other = if *l == val { *r } else { *l };
                    const_u64(other) == Some(0)
                } else {
                    false
                }
            } else {
                false
            };
            if !benign {
                return false;
            }
        }
        let mut used_in_term = false;
        block.term.for_each_use(|v| {
            if v == val {
                used_in_term = true;
            }
        });
        if used_in_term {
            return false;
        }
    }
    saw_use
}

/// Returns `true` when `BorrowView`/`RawView` on `(root, path)` may produce a string-offset
/// field slot `{ $b: container, $o: "field" }` (whose address resolution reads `__rt._boxes`).
/// Local cells (`path = []`) and array/slice element projections ending in `Index`/`ConstantIndex`
/// always produce numeric-offset slots `{ $b: buf, $o: idx }` and return `false`.
fn path_may_yield_field_slot(func: &Func, table: &TypeTable, root: &Root, path: &[Proj]) -> bool {
    let mut ty = match root {
        Root::Cell(c) => match func.cells.get(*c) {
            Some(cell) => cell.ty,
            None => return true,
        },
        Root::Value(v) => match func.ty(*v) {
            Some(t) => t,
            None => return true,
        },
    };
    let mut variant: Option<u32> = None;
    let mut may_be_field_slot = false;
    for proj in path {
        match proj {
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Deref => {
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return true;
                };
                may_be_field_slot = true;
                ty = pointee;
                variant = None;
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let Some(desc) = table.field(ty, variant, *field) else {
                    return true;
                };
                if !matches!(desc.key, mires_object::jir::types::FieldKey::Transparent)
                    && table.is_indirect(ty)
                    && value::is_slot_pointee(table, ty)
                {
                    may_be_field_slot = true;
                }
                ty = *field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, ty)
                else {
                    return true;
                };
                may_be_field_slot = false;
                ty = *element;
                variant = None;
            }
            Proj::Subslice { .. } => {
                may_be_field_slot = false;
                variant = None;
            }
        }
    }
    may_be_field_slot
}

/// Returns `true` when reference `val` could originate from a string-offset field slot
/// `{ $b: container, $o: "field" }` (failing closed on parameters, loads, calls, or cycles).
fn ref_val_may_be_field_slot(
    func: &Func,
    table: &TypeTable,
    val_defs: &[Option<&OpKind>],
    mut val: ValueId,
) -> bool {
    for _ in 0..8 {
        let Some(def) = val_defs.get(val.0 as usize).copied().flatten() else {
            return true;
        };
        match def {
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                if !path_may_yield_field_slot(func, table, root, path) {
                    return false;
                }
                // If `path` simply reborrows `Value(base)` via `[Deref]` (plus optional transparent
                // wrapper projections), continue tracing `base`.
                if let Root::Value(base) = root {
                    let only_deref_and_transparent = path.first() == Some(&Proj::Deref)
                        && path[1..].iter().all(|p| matches!(p, Proj::Downcast { .. }));
                    if only_deref_and_transparent {
                        val = *base;
                        continue;
                    }
                }
                return true;
            }
            OpKind::Copy(inner) | OpKind::Move(inner) => {
                val = *inner;
            }
            OpKind::Cast { kind, v, .. } => {
                if matches!(kind, CastKind::PointerCoercion | CastKind::PtrToPtr) {
                    val = *v;
                } else {
                    return true;
                }
            }
            // Fail closed: any other defining op may produce a string-offset field slot.
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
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
            | OpKind::VtableEq { .. } => return true,
        }
    }
    true
}

/// Computes the `(field_slot_key, containers)` along a `BorrowView`/`RawView` path that projects a
/// non-transparent field into a direct non-ZST slot pointee `F` (`{ $b: container, $o: "f" }`).
fn field_slot_containers_of(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> Option<(FieldSlotKey, Vec<TypeId>)> {
    let mut ty = match root {
        Root::Cell(c) => func.cells.get(*c)?.ty,
        Root::Value(v) => func.ty(*v)?,
    };
    let mut variant: Option<u32> = None;
    let mut containers: Vec<TypeId> = Vec::new();

    for proj in path {
        match proj {
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Deref => {
                let pointee = value::pointee_of(table, ty)?;
                ty = pointee;
                variant = None;
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let desc = table.field(ty, variant, *field)?;
                let transparent =
                    matches!(desc.key, mires_object::jir::types::FieldKey::Transparent);
                if !transparent && table.is_indirect(ty) && value::is_slot_pointee(table, ty) {
                    containers.push(ty);
                }
                ty = *field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if table.is_indirect(ty) && value::is_slot_pointee(table, ty) {
                    containers.push(ty);
                }
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, ty)
                else {
                    return None;
                };
                ty = *element;
                variant = None;
            }
            Proj::Subslice { .. } => {
                variant = None;
            }
        }
    }

    if !containers.is_empty() && is_direct_slot_pointee(table, ty) {
        Some((field_slot_key_of(table, ty), containers))
    } else {
        None
    }
}

fn insert_field_slot_containers(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    key: FieldSlotKey,
    containers: Vec<TypeId>,
    out: &mut BTreeMap<FieldSlotKey, BoxedSet>,
) {
    let entry = out.entry(key).or_default();
    for c in containers {
        entry.record(table, pod_flat, c);
    }
}

/// Records indirect aggregate containers along a `RawView` path that projects a non-transparent
/// field into a direct non-ZST slot pointee `F` (`{ $b: container, $o: "f" }`).
fn record_field_slot_containers(
    func: &Func,
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    root: &Root,
    path: &[Proj],
    out: &mut BTreeMap<FieldSlotKey, BoxedSet>,
) -> Option<FieldSlotKey> {
    let (key, containers) = field_slot_containers_of(func, table, root, path)?;
    insert_field_slot_containers(table, pod_flat, key, containers, out);
    Some(key)
}

/// Inter-procedural greatest-fixpoint summary of function parameters (`&F` / `&mut F` for a direct
/// non-ZST slot pointee `F`) proven never to be cast to a raw pointer, have pointer identity or
/// ordering observed, or escape to an aggregate/heap/cell/unknown callee.
///
/// Mirrors `array_identity.rs`:
/// - `no_raw_no_ret` bit `i` = `1`: param `i` never reaches a raw cast/escape AND never flows to
///   the function's return value.
/// - `no_raw_may_ret` bit `i` = `1`: param `i` never reaches a raw cast/escape internally, though
///   it may be returned directly (so callers must continue tracing the call result).
#[derive(Default)]
pub(super) struct SafeFieldRefParams {
    pub(super) no_raw_no_ret: BTreeMap<JsName, ParamMask<PreAbiParam>>,
    pub(super) no_raw_may_ret: BTreeMap<JsName, ParamMask<PreAbiParam>>,
}

impl SafeFieldRefParams {
    pub(super) fn dep_satisfied(&self, dep: &FieldRefCallDep) -> bool {
        let map = if dep.needs_no_ret {
            &self.no_raw_no_ret
        } else {
            &self.no_raw_may_ret
        };
        map.get(dep.callee.as_str())
            .copied()
            .unwrap_or_default()
            .contains(usize::from(dep.arg_idx))
    }
}

/// One cross-function direct-call requirement for proving a direct field-slot reference never
/// reaches a raw cast or escape.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct FieldRefCallDep {
    pub(super) callee: JsName,
    pub(super) arg_idx: u8,
    pub(super) needs_no_ret: bool,
}

/// Partition-serializable summary for one `&F` / `&mut F` parameter (`param_idx < 64`) that passed
/// all local non-call safety checks and depends only on direct `Ordinary` callees.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct FieldRefParamSummary {
    pub(super) param_idx: u8,
    pub(super) deps_may_ret: Vec<FieldRefCallDep>,
    pub(super) deps_no_ret: Option<Vec<FieldRefCallDep>>,
}

/// Deferred `OpKind::BorrowView` container entry that stayed locally safe and depends only on
/// global [`SafeFieldRefParams`] convergence across partitions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct PendingFieldSlotBorrow {
    pub(super) key: FieldSlotKey,
    pub(super) containers: BoxedSet,
    pub(super) deps: Vec<FieldRefCallDep>,
}

#[derive(Clone, Copy)]
pub(super) enum FieldRefUse<'a> {
    Op(&'a Op),
    EdgeArg(ValueId),
    Return,
    Escape,
}

pub(super) struct FnRefUses<'a> {
    pub(super) val_uses: Vec<Vec<FieldRefUse<'a>>>,
    /// `Some(loads)` for cells that are never address-taken (`BorrowView`/`RawView`) and have no
    /// non-None `Drop`; `None` for any address-taken or dropping cell (fail-closed).
    pub(super) cell_safe_loads: Vec<Option<Vec<ValueId>>>,
    /// `Some(reads)` for cells whose only `BorrowView`/`RawView` accesses begin with `Proj::Deref`
    /// (reading through the stored reference without taking the cell's own address) and that have
    /// no non-None `Drop`; collects `CellLoad` results and single-`Deref` cell views.
    pub(super) cell_safe_direct_reads: Vec<Option<Vec<ValueId>>>,
}

impl<'a> FnRefUses<'a> {
    pub(super) fn build(func: &'a Func) -> Self {
        let mut val_uses: Vec<Vec<FieldRefUse<'a>>> = vec![Vec::new(); func.values.len()];
        let mut cell_safe_loads: Vec<Option<Vec<ValueId>>> =
            vec![Some(Vec::new()); func.cells.len()];
        let mut cell_safe_direct_reads: Vec<Option<Vec<ValueId>>> =
            vec![Some(Vec::new()); func.cells.len()];
        let push_edge =
            |val_uses: &mut [Vec<FieldRefUse<'a>>], target_id: RBlockId, args: &[ValueId]| {
                let target = &func.blocks[target_id];
                for (idx, arg) in args.iter().enumerate() {
                    if let Some(&param) = target.params.get(idx) {
                        val_uses[arg.0 as usize].push(FieldRefUse::EdgeArg(param));
                    } else {
                        val_uses[arg.0 as usize].push(FieldRefUse::Escape);
                    }
                }
            };
        for block in &func.blocks {
            for op in block.all_ops() {
                op.kind.for_each_use(|v| {
                    val_uses[v.0 as usize].push(FieldRefUse::Op(op));
                });
                match &op.kind {
                    OpKind::CellLoad(c) => {
                        if let Some(r) = op.result {
                            if let Some(loads) = cell_safe_loads[c.0 as usize].as_mut() {
                                loads.push(r);
                            }
                            if let Some(reads) = cell_safe_direct_reads[c.0 as usize].as_mut() {
                                reads.push(r);
                            }
                        }
                    }
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        if let Root::Cell(c) = root {
                            cell_safe_loads[c.0 as usize] = None;
                            if path.first() == Some(&Proj::Deref) {
                                if !path[1..].iter().any(|p| matches!(p, Proj::Deref)) {
                                    if let (Some(reads), Some(r)) =
                                        (cell_safe_direct_reads[c.0 as usize].as_mut(), op.result)
                                    {
                                        reads.push(r);
                                    }
                                }
                            } else {
                                cell_safe_direct_reads[c.0 as usize] = None;
                            }
                        }
                    }
                    OpKind::Drop { root, glue, .. } => {
                        if let Root::Cell(c) = root {
                            if !matches!(glue, DropGlue::None) {
                                cell_safe_loads[c.0 as usize] = None;
                                cell_safe_direct_reads[c.0 as usize] = None;
                            }
                        }
                    }
                    // Ops that do not reference any `CellId` directly (or only allocate/store a
                    // cell, which `CellStore` callers check separately against `cell_safe_loads`).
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
                    | OpKind::CellStore { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
            match &block.term {
                RTerm::Goto(target) => push_edge(&mut val_uses, target.block, &target.args),
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    val_uses[scrut.0 as usize].push(FieldRefUse::Escape);
                    for case in cases {
                        push_edge(&mut val_uses, case.target.block, &case.target.args);
                    }
                    push_edge(&mut val_uses, default.block, &default.args);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    // `op` is already visited via `block.all_ops()` above.
                    push_edge(&mut val_uses, normal.block, &normal.args);
                    push_edge(&mut val_uses, unwind.block, &unwind.args);
                }
                RTerm::Return(Some(v)) => {
                    val_uses[v.0 as usize].push(FieldRefUse::Return);
                }
                RTerm::Throw(Some(v)) => {
                    val_uses[v.0 as usize].push(FieldRefUse::Escape);
                }
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            }
        }
        Self {
            val_uses,
            cell_safe_loads,
            cell_safe_direct_reads,
        }
    }
}

fn is_direct_field_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Reference { pointee, .. }) if is_direct_slot_pointee(table, *pointee)
    )
}

pub(crate) fn path_uses_value(path: &[Proj], v: ValueId) -> bool {
    path.iter()
        .any(|p| matches!(p, Proj::Index(idx) if *idx == v))
}

/// Returns `true` iff `seed` (a raw pointer `*mut F` to a direct field slot produced from
/// `&mut F` via `RawView([Proj::Deref])` or a same-pointee `PtrToPtr`/`PointerCoercion` cast)
/// has at least one `typed_swap_nonoverlapping` use and NEVER escapes into any address/identity
/// observation, call, return, or non-swap operation.
fn raw_field_ptr_only_in_place_swap(
    uses: &FnRefUses<'_>,
    table: &TypeTable,
    interns: &Interns,
    seed: ValueId,
) -> bool {
    let mut seen: HashSet<ValueId> = HashSet::new();
    let mut queue = vec![seed];
    let mut swap_uses = 0u32;
    while let Some(p) = queue.pop() {
        if !seen.insert(p) {
            continue;
        }
        let Some(p_uses) = uses.val_uses.get(p.0 as usize) else {
            return false;
        };
        for &use_site in p_uses {
            match use_site {
                FieldRefUse::EdgeArg(param) => queue.push(param),
                FieldRefUse::Return | FieldRefUse::Escape => return false,
                FieldRefUse::Op(op) => match &op.kind {
                    OpKind::Copy(u) | OpKind::Move(u) => {
                        if *u != p {
                            return false;
                        }
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Drop { glue, .. } => {
                        if !matches!(glue, DropGlue::None) {
                            return false;
                        }
                    }
                    OpKind::RawView { root, path, .. } | OpKind::BorrowView { root, path, .. } => {
                        if !matches!(root, Root::Value(rv) if *rv == p)
                            || !matches!(path.as_slice(), [Proj::Deref])
                        {
                            return false;
                        }
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind,
                        v: u,
                        from,
                        to,
                    } => {
                        if !matches!(
                            kind,
                            CastKind::Subtype | CastKind::PtrToPtr | CastKind::PointerCoercion
                        ) || *u != p
                            || target_is_dynamic(table, *to)
                            || !matches!(
                                (
                                    value::pointee_of(table, *from),
                                    value::pointee_of(table, *to),
                                ),
                                (Some(fp), Some(tp)) if table.peeled(fp) == table.peeled(tp)
                            )
                        {
                            return false;
                        }
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        if IntrinsicId::from_interns(interns, *name)
                            == IntrinsicId::TypedSwapNonOverlapping
                            && args.len() >= 2
                            && (args[0] == p || args[1] == p)
                            && !args[2..].contains(&p)
                        {
                            swap_uses += 1;
                        } else {
                            return false;
                        }
                    }
                    // Fail closed: any other use disqualifies swap-only classification.
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Call { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => return false,
                },
            }
        }
    }
    swap_uses > 0
}

enum FieldRefMode<'a> {
    Check(Option<&'a SafeFieldRefParams>),
    Collect(&'a mut BTreeSet<FieldRefCallDep>),
}

/// Shared intra-function worklist verifying that `seed` (a reference to a direct non-ZST field
/// slot `{ $b: c, $o: "f" }`) never reaches a ref-to-raw cast, pointer-identity/ordering check,
/// or unsafe escape, either checking direct `Ordinary` calls against `safe_params` or collecting
/// cross-function call dependencies.
fn check_or_collect_field_ref_safety(
    uses: &FnRefUses<'_>,
    table: &TypeTable,
    interns: &Interns,
    seed: ValueId,
    mut mode: FieldRefMode<'_>,
    allow_return: bool,
) -> bool {
    let mut seen_vals: HashSet<ValueId> = HashSet::new();
    let mut seen_cells: HashSet<CellId> = HashSet::new();
    let mut queue = vec![seed];
    while let Some(v) = queue.pop() {
        if !seen_vals.insert(v) {
            continue;
        }
        let Some(v_uses) = uses.val_uses.get(v.0 as usize) else {
            return false;
        };
        for &use_site in v_uses {
            match use_site {
                FieldRefUse::EdgeArg(param) => queue.push(param),
                FieldRefUse::Return => {
                    if !allow_return {
                        return false;
                    }
                }
                FieldRefUse::Escape => return false,
                FieldRefUse::Op(op) => match &op.kind {
                    OpKind::Copy(u) | OpKind::Move(u) => {
                        if *u != v {
                            return false;
                        }
                        if let Some(r) = op.result {
                            queue.push(r);
                        }
                    }
                    OpKind::Deref(ptr) => {
                        if *ptr != v {
                            return false;
                        }
                        // Reading the direct field value `v.$b[v.$o]` never touches `_boxes` or
                        // retains the field-slot object `{ $b: c, $o: "f" }`.
                    }
                    OpKind::StoreThrough { ptr, v: val } => {
                        if *ptr != v || *val == v {
                            return false;
                        }
                        // Storing a direct value into `v.$b[v.$o]` never touches `_boxes`.
                    }
                    OpKind::Drop { glue, .. } => {
                        if !matches!(glue, DropGlue::None) {
                            return false;
                        }
                    }
                    OpKind::CellStore { cell, v: val } => {
                        if *val != v {
                            return false;
                        }
                        let Some(Some(loads)) = uses.cell_safe_loads.get(cell.0 as usize) else {
                            return false;
                        };
                        if seen_cells.insert(*cell) {
                            queue.extend(loads.iter().copied());
                        }
                    }
                    OpKind::BorrowView { root, path, .. } => {
                        if !matches!(root, Root::Value(rv) if *rv == v)
                            || path.first() != Some(&Proj::Deref)
                            || path_uses_value(path, v)
                        {
                            return false;
                        }
                        if path[1..].iter().any(|p| matches!(p, Proj::Deref)) {
                            // First `Deref` loads the inner pointer stored in the field; the
                            // subsequent `Deref` borrows the inner target, not this field slot.
                        } else if let Some(r) = op.result {
                            // Reborrow (`&*r`, `&mut *r`, or transparent projection `&(*r).0`).
                            queue.push(r);
                        }
                    }
                    OpKind::RawView { root, path, .. } => {
                        if !matches!(root, Root::Value(rv) if *rv == v)
                            || !matches!(path.as_slice(), [Proj::Deref])
                            || !op.result.is_some_and(|r| {
                                raw_field_ptr_only_in_place_swap(uses, table, interns, r)
                            })
                        {
                            return false;
                        }
                        // In-place `typed_swap_nonoverlapping` on a direct field slot never
                        // queries `_boxes` or observes pointer identity.
                    }
                    OpKind::Cast {
                        kind,
                        v: u,
                        from,
                        to,
                    } => {
                        if *u != v {
                            return false;
                        }
                        match kind {
                            CastKind::Subtype => {
                                if let Some(r) = op.result {
                                    queue.push(r);
                                }
                            }
                            CastKind::PointerCoercion | CastKind::PtrToPtr => {
                                if target_is_dynamic(table, *to)
                                    || !matches!(
                                        (
                                            value::pointee_of(table, *from),
                                            value::pointee_of(table, *to),
                                        ),
                                        (Some(fp), Some(tp))
                                            if table.peeled(fp) == table.peeled(tp)
                                    )
                                {
                                    return false;
                                }
                                if !value::is_raw(table, *to) {
                                    // Safe `&mut F -> &F` mutability coercion preserving the same
                                    // pointee.
                                    if let Some(r) = op.result {
                                        queue.push(r);
                                    }
                                } else if !op.result.is_some_and(|r| {
                                    raw_field_ptr_only_in_place_swap(uses, table, interns, r)
                                }) {
                                    return false;
                                }
                            }
                            CastKind::PointerExposeProvenance
                            | CastKind::PointerWithExposedProvenance
                            | CastKind::IntToInt
                            | CastKind::FloatToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::FnPtrToPtr
                            | CastKind::Transmute
                            | CastKind::DynUpcast { .. } => return false,
                        }
                    }
                    OpKind::Call {
                        callee,
                        semantic,
                        args,
                        ..
                    } => {
                        let RCallee::Direct { link_name, .. } = callee else {
                            return false;
                        };
                        if *semantic != CallSemantic::Ordinary {
                            return false;
                        }
                        let Some(callee_str) = interns.str(*link_name) else {
                            return false;
                        };
                        match &mut mode {
                            FieldRefMode::Check(safe_params) => {
                                let Some(params) = *safe_params else {
                                    return false;
                                };
                                let no_ret_mask = params
                                    .no_raw_no_ret
                                    .get(callee_str)
                                    .copied()
                                    .unwrap_or_default();
                                let may_ret_mask = params
                                    .no_raw_may_ret
                                    .get(callee_str)
                                    .copied()
                                    .unwrap_or_default();
                                let mut flows_to_ret = false;
                                for (arg_idx, arg) in args.iter().enumerate() {
                                    if *arg != v {
                                        continue;
                                    }
                                    if no_ret_mask.contains(arg_idx) {
                                        // Callee neither casts to raw nor escapes nor returns the param.
                                    } else if may_ret_mask.contains(arg_idx) {
                                        flows_to_ret = true;
                                    } else {
                                        return false;
                                    }
                                }
                                if flows_to_ret {
                                    if let Some(r) = op.result {
                                        queue.push(r);
                                    }
                                }
                            }
                            FieldRefMode::Collect(deps) => {
                                let result_locally_safe = op.result.is_none_or(|r| {
                                    field_ref_stays_safe(
                                        uses,
                                        table,
                                        interns,
                                        r,
                                        None,
                                        allow_return,
                                    )
                                });
                                for (arg_idx, arg) in args.iter().enumerate() {
                                    if *arg != v {
                                        continue;
                                    }
                                    if arg_idx >= 64 {
                                        return false;
                                    }
                                    deps.insert(FieldRefCallDep {
                                        callee: JsName::new(callee_str.to_owned()),
                                        arg_idx: arg_idx as u8,
                                        needs_no_ret: !result_locally_safe,
                                    });
                                }
                            }
                        }
                    }
                    // Fail closed on every other use (aggregate escape, pointer comparison/offset,
                    // intrinsic, host call, spill, native map, vtable check, etc.).
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::SliceView { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => return false,
                },
            }
        }
    }
    true
}

/// Returns `true` iff `seed` (a reference to a direct non-ZST field slot `{ $b: c, $o: "f" }`) is
/// proven NEVER to reach a ref-to-raw cast, pointer-identity/ordering check, escape into an
/// aggregate/heap/address-taken cell, or an unsafe/unknown/indirect/virtual/foreign/host callee.
///
/// Fails closed on every unrecognized operation, non-`Ordinary` call semantic, or unanalyzed callee.
fn field_ref_stays_safe(
    uses: &FnRefUses<'_>,
    table: &TypeTable,
    interns: &Interns,
    seed: ValueId,
    safe_params: Option<&SafeFieldRefParams>,
    allow_return: bool,
) -> bool {
    check_or_collect_field_ref_safety(
        uses,
        table,
        interns,
        seed,
        FieldRefMode::Check(safe_params),
        allow_return,
    )
}

pub(super) fn canonicalize_field_ref_deps(deps: BTreeSet<FieldRefCallDep>) -> Vec<FieldRefCallDep> {
    let mut out: Vec<FieldRefCallDep> = Vec::with_capacity(deps.len());
    for dep in deps {
        if !dep.needs_no_ret
            && out.last().is_some_and(|prev| {
                prev.callee == dep.callee && prev.arg_idx == dep.arg_idx && prev.needs_no_ret
            })
        {
            continue;
        }
        if dep.needs_no_ret {
            if let Some(prev) = out.last_mut() {
                if prev.callee == dep.callee && prev.arg_idx == dep.arg_idx {
                    prev.needs_no_ret = true;
                    continue;
                }
            }
        }
        out.push(dep);
    }
    out
}

fn extract_field_ref_deps(
    uses: &FnRefUses<'_>,
    table: &TypeTable,
    interns: &Interns,
    seed: ValueId,
    allow_return: bool,
) -> Option<Vec<FieldRefCallDep>> {
    let mut deps = BTreeSet::new();
    check_or_collect_field_ref_safety(
        uses,
        table,
        interns,
        seed,
        FieldRefMode::Collect(&mut deps),
        allow_return,
    )
    .then(|| canonicalize_field_ref_deps(deps))
}

/// Extracts partition-serializable [`FieldRefParamSummary`] entries for a single JIR function,
/// matching [`compute_safe_field_ref_params`] eligibility and parameter rules.
pub(super) fn extract_func_field_ref_param_summaries(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> Vec<FieldRefParamSummary> {
    if item.kind != ItemKind::Fn {
        return Vec::new();
    }
    if matches!(item.jir.semantic(), Some(BodySemantic::Standard(_))) {
        return Vec::new();
    }
    let table = &interns.types;
    let mut candidate_params: Vec<usize> = Vec::new();
    for (i, &param) in func.params().iter().take(64).enumerate() {
        if func
            .ty(param)
            .is_some_and(|ty| is_direct_field_ref_ty(table, ty))
        {
            candidate_params.push(i);
        }
    }
    if candidate_params.is_empty() {
        return Vec::new();
    }
    let uses = FnRefUses::build(func);
    let mut out = Vec::new();
    for i in candidate_params {
        let param = func.params()[i];
        let Some(deps_may_ret) = extract_field_ref_deps(&uses, table, interns, param, true) else {
            continue;
        };
        let deps_no_ret = extract_field_ref_deps(&uses, table, interns, param, false);
        out.push(FieldRefParamSummary {
            param_idx: i as u8,
            deps_may_ret,
            deps_no_ret,
        });
    }
    out
}

/// Runs the monotone greatest fixpoint over partition-collected [`FieldRefParamSummary`] tables,
/// producing the whole-program [`SafeFieldRefParams`] map.
pub(super) fn solve_safe_field_ref_params_from_summaries<'a>(
    items: impl IntoIterator<Item = (&'a JsName, &'a [FieldRefParamSummary])>,
) -> SafeFieldRefParams {
    let mut fns: Vec<(&'a JsName, &'a [FieldRefParamSummary])> = Vec::new();
    let mut summary = SafeFieldRefParams::default();
    for (name, params) in items {
        if params.is_empty() {
            continue;
        }
        let mut init_may_ret = ParamMask::<PreAbiParam>::empty();
        let mut init_no_ret = ParamMask::<PreAbiParam>::empty();
        for p in params {
            let idx = usize::from(p.param_idx);
            init_may_ret.set(idx);
            if p.deps_no_ret.is_some() {
                init_no_ret.set(idx);
            }
        }
        if !init_may_ret.is_empty() {
            summary.no_raw_may_ret.insert(name.clone(), init_may_ret);
        }
        if !init_no_ret.is_empty() {
            summary.no_raw_no_ret.insert(name.clone(), init_no_ret);
        }
        fns.push((name, params));
    }
    if fns.is_empty() {
        return summary;
    }

    loop {
        let mut changed = false;
        for &(name, params) in &fns {
            let cur_may = summary
                .no_raw_may_ret
                .get(name)
                .copied()
                .unwrap_or_default();
            let cur_no = summary.no_raw_no_ret.get(name).copied().unwrap_or_default();
            if cur_may.is_empty() && cur_no.is_empty() {
                continue;
            }
            let mut next_may = cur_may;
            let mut next_no = cur_no;
            for p in params {
                let idx = usize::from(p.param_idx);
                if cur_may.contains(idx) && !p.deps_may_ret.iter().all(|d| summary.dep_satisfied(d))
                {
                    next_may.clear(idx);
                } else if cur_no.contains(idx)
                    && !p
                        .deps_no_ret
                        .as_ref()
                        .is_some_and(|deps| deps.iter().all(|d| summary.dep_satisfied(d)))
                {
                    next_no.clear(idx);
                }
            }
            next_no = next_no.intersect(next_may);
            if next_may != cur_may || next_no != cur_no {
                summary.no_raw_may_ret.insert(name.clone(), next_may);
                summary.no_raw_no_ret.insert(name.clone(), next_no);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    summary.no_raw_no_ret.retain(|_, mask| !mask.is_empty());
    summary.no_raw_may_ret.retain(|_, mask| !mask.is_empty());
    summary
}

/// Applies deferred [`PendingFieldSlotBorrow`] entries against the converged whole-program
/// [`SafeFieldRefParams`], recording containers into `acc.field_slot_containers` whenever any
/// callee dependency fails.
pub(super) fn apply_pending_field_slot_borrows(
    pending: &[PendingFieldSlotBorrow],
    safe_params: &SafeFieldRefParams,
    acc: &mut BoxScanAcc,
) {
    for borrow in pending {
        if !borrow.deps.iter().all(|d| safe_params.dep_satisfied(d)) {
            acc.field_slot_containers
                .entry(borrow.key)
                .or_default()
                .merge_ref(&borrow.containers);
        }
    }
}

/// Computes the whole-program inter-procedural [`SafeFieldRefParams`] summary across all reachable
/// JIR functions via a monotone greatest fixpoint (analogous to
/// `array_identity::compute_identity_free_array_params`).
pub(super) fn compute_safe_field_ref_params(
    jir_items: &[(&JsName, &LinkItem, &Func, &Interns)],
) -> SafeFieldRefParams {
    let candidates: Vec<(&JsName, &Func, &Interns, ParamMask<PreAbiParam>)> = jir_items
        .iter()
        .filter_map(|&(name, item, func, interns)| {
            if item.kind != ItemKind::Fn {
                return None;
            }
            // Conservatively exclude body-tagged StandardOperation hooks whose runtime lowering
            // may intercept the call site instead of executing the JIR body.
            if matches!(item.jir.semantic(), Some(BodySemantic::Standard(_))) {
                return None;
            }
            let table = &interns.types;
            let mut init_mask = ParamMask::<PreAbiParam>::empty();
            for (i, &param) in func.params().iter().take(64).enumerate() {
                if func
                    .ty(param)
                    .is_some_and(|ty| is_direct_field_ref_ty(table, ty))
                {
                    init_mask.set(i);
                }
            }
            (!init_mask.is_empty()).then_some((name, func, interns, init_mask))
        })
        .collect();
    if candidates.is_empty() {
        return SafeFieldRefParams::default();
    }

    let built: Vec<(
        &JsName,
        &Func,
        &Interns,
        ParamMask<PreAbiParam>,
        FnRefUses<'_>,
    )> = crate::par::map(&candidates, |&(name, func, interns, init_mask)| {
        (name, func, interns, init_mask, FnRefUses::build(func))
    });

    let mut summary = SafeFieldRefParams::default();
    let mut fns: Vec<(&JsName, &Func, &Interns, FnRefUses<'_>)> = Vec::with_capacity(built.len());
    for (name, func, interns, init_mask, uses) in built {
        summary.no_raw_no_ret.insert(name.clone(), init_mask);
        summary.no_raw_may_ret.insert(name.clone(), init_mask);
        fns.push((name, func, interns, uses));
    }

    loop {
        let updates: Vec<(usize, ParamMask<PreAbiParam>, ParamMask<PreAbiParam>)> = {
            let summary_ref = &summary;
            let n_chunks = (crate::par::num_threads() * 4).clamp(1, fns.len().max(1));
            let chunk_size = fns.len().div_ceil(n_chunks);
            let chunks: Vec<std::ops::Range<usize>> = (0..fns.len())
                .step_by(chunk_size)
                .map(|start| start..(start + chunk_size).min(fns.len()))
                .collect();
            let fns_ref = &fns;
            crate::par::map(&chunks, |range| {
                let mut local = Vec::new();
                for idx in range.clone() {
                    let (name, func, interns, uses) = &fns_ref[idx];
                    let cur_no_ret = summary_ref
                        .no_raw_no_ret
                        .get(*name)
                        .copied()
                        .unwrap_or_default();
                    let cur_may_ret = summary_ref
                        .no_raw_may_ret
                        .get(*name)
                        .copied()
                        .unwrap_or_default();
                    if cur_no_ret.is_empty() && cur_may_ret.is_empty() {
                        continue;
                    }
                    let mut next_no_ret = cur_no_ret;
                    let mut next_may_ret = cur_may_ret;
                    let n_params = func.params().len().min(64);
                    for i in 0..n_params {
                        if cur_may_ret.contains(i)
                            && !field_ref_stays_safe(
                                uses,
                                &interns.types,
                                interns,
                                func.params()[i],
                                Some(summary_ref),
                                true,
                            )
                        {
                            next_may_ret.clear(i);
                        } else if cur_no_ret.contains(i)
                            && !field_ref_stays_safe(
                                uses,
                                &interns.types,
                                interns,
                                func.params()[i],
                                Some(summary_ref),
                                false,
                            )
                        {
                            next_no_ret.clear(i);
                        }
                    }
                    next_no_ret = next_no_ret.intersect(next_may_ret);
                    if next_no_ret != cur_no_ret || next_may_ret != cur_may_ret {
                        local.push((idx, next_no_ret, next_may_ret));
                    }
                }
                local
            })
            .into_iter()
            .flatten()
            .collect()
        };
        if updates.is_empty() {
            break;
        }
        for (idx, next_no_ret, next_may_ret) in updates {
            let name = fns[idx].0;
            summary.no_raw_no_ret.insert(name.clone(), next_no_ret);
            summary.no_raw_may_ret.insert(name.clone(), next_may_ret);
        }
    }

    summary.no_raw_no_ret.retain(|_, mask| !mask.is_empty());
    summary.no_raw_may_ret.retain(|_, mask| !mask.is_empty());
    summary
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct BoxScanAcc {
    pub(super) boxed: BoxedSet,
    pub(super) copy_one_boxed: BoxedSet,
    pub(super) tail_adts: BoxedSet,
    pub(super) dyn_unsized: BoxedSet,
    pub(super) dyn_unsized_zsts: TrackedSet<ZstKey>,
    pub(super) any_dyn_unref: bool,
    pub(super) zst_erased_refs: BTreeMap<ZstKey, BoxedSet>,
    pub(super) zst_ptr_edges: BTreeSet<(ZstKey, ZstKey)>,
    pub(super) observed_zst_ptrs: BTreeSet<ZstKey>,
    pub(super) zst_field_containers: BTreeMap<ZstKey, BoxedSet>,
    pub(super) ref_to_raw_zst_ptrs: BTreeSet<ZstKey>,
    pub(super) field_slot_containers: BTreeMap<FieldSlotKey, BoxedSet>,
    pub(super) slot_ptr_edges: BTreeSet<(FieldSlotKey, FieldSlotKey)>,
    pub(super) slot_to_zst_edges: BTreeSet<(FieldSlotKey, ZstKey)>,
    pub(super) observed_slot_ptrs: BTreeSet<FieldSlotKey>,
    pub(super) ref_to_raw_slot_ptrs: BTreeSet<FieldSlotKey>,
    pub(super) needs_weakmap_box: BTreeSet<DefinitionId>,
    pub(super) raw_field_projected: BoxedSet,
}

pub(super) struct BoxFinalizeCtx {
    pub(super) typed_heap_enabled: bool,
    pub(super) raw_alloc_reach: RawAllocReach,
    pub(super) byte_views: ByteViewPlan,
    pub(super) has_fallback_fn: bool,
}

impl BoxScanAcc {
    pub(super) fn is_empty(&self) -> bool {
        self.boxed.is_empty()
            && self.copy_one_boxed.is_empty()
            && self.tail_adts.is_empty()
            && self.dyn_unsized.is_empty()
            && matches!(&self.dyn_unsized_zsts, TrackedSet::Specific(s) if s.is_empty())
            && !self.any_dyn_unref
            && self.zst_erased_refs.is_empty()
            && self.zst_ptr_edges.is_empty()
            && self.observed_zst_ptrs.is_empty()
            && self.zst_field_containers.is_empty()
            && self.ref_to_raw_zst_ptrs.is_empty()
            && self.field_slot_containers.is_empty()
            && self.slot_ptr_edges.is_empty()
            && self.slot_to_zst_edges.is_empty()
            && self.observed_slot_ptrs.is_empty()
            && self.ref_to_raw_slot_ptrs.is_empty()
            && self.needs_weakmap_box.is_empty()
            && self.raw_field_projected.is_empty()
    }

    pub(super) fn mark_all_boxed(&mut self) {
        self.boxed.all_adts_boxed = true;
        self.boxed.all_non_adt_boxed = true;
        self.boxed.all_arrays_boxed = true;
    }

    pub(super) fn merge_ref(&mut self, other: &BoxScanAcc) {
        self.boxed.merge_ref(&other.boxed);
        self.copy_one_boxed.merge_ref(&other.copy_one_boxed);
        self.tail_adts.merge_ref(&other.tail_adts);
        self.dyn_unsized.merge_ref(&other.dyn_unsized);
        self.dyn_unsized_zsts.merge(other.dyn_unsized_zsts.clone());
        self.any_dyn_unref |= other.any_dyn_unref;
        for (key, set) in &other.zst_erased_refs {
            self.zst_erased_refs.entry(*key).or_default().merge_ref(set);
        }
        self.zst_ptr_edges
            .extend(other.zst_ptr_edges.iter().copied());
        self.observed_zst_ptrs
            .extend(other.observed_zst_ptrs.iter().copied());
        for (key, set) in &other.zst_field_containers {
            self.zst_field_containers
                .entry(*key)
                .or_default()
                .merge_ref(set);
        }
        self.ref_to_raw_zst_ptrs
            .extend(other.ref_to_raw_zst_ptrs.iter().copied());
        for (key, set) in &other.field_slot_containers {
            self.field_slot_containers
                .entry(*key)
                .or_default()
                .merge_ref(set);
        }
        self.slot_ptr_edges
            .extend(other.slot_ptr_edges.iter().copied());
        self.slot_to_zst_edges
            .extend(other.slot_to_zst_edges.iter().copied());
        self.observed_slot_ptrs
            .extend(other.observed_slot_ptrs.iter().copied());
        self.ref_to_raw_slot_ptrs
            .extend(other.ref_to_raw_slot_ptrs.iter().copied());
        self.needs_weakmap_box
            .extend(other.needs_weakmap_box.iter().copied());
        self.raw_field_projected
            .merge_ref(&other.raw_field_projected);
    }

    pub(super) fn merge(&mut self, other: BoxScanAcc) {
        self.boxed.merge(other.boxed);
        self.copy_one_boxed.merge(other.copy_one_boxed);
        self.tail_adts.merge(other.tail_adts);
        self.dyn_unsized.merge(other.dyn_unsized);
        self.dyn_unsized_zsts.merge(other.dyn_unsized_zsts);
        self.any_dyn_unref |= other.any_dyn_unref;
        for (key, set) in other.zst_erased_refs {
            self.zst_erased_refs.entry(key).or_default().merge(set);
        }
        self.zst_ptr_edges.extend(other.zst_ptr_edges);
        self.observed_zst_ptrs.extend(other.observed_zst_ptrs);
        for (key, set) in other.zst_field_containers {
            self.zst_field_containers.entry(key).or_default().merge(set);
        }
        self.ref_to_raw_zst_ptrs.extend(other.ref_to_raw_zst_ptrs);
        for (key, set) in other.field_slot_containers {
            self.field_slot_containers
                .entry(key)
                .or_default()
                .merge(set);
        }
        self.slot_ptr_edges.extend(other.slot_ptr_edges);
        self.slot_to_zst_edges.extend(other.slot_to_zst_edges);
        self.observed_slot_ptrs.extend(other.observed_slot_ptrs);
        self.ref_to_raw_slot_ptrs.extend(other.ref_to_raw_slot_ptrs);
        self.needs_weakmap_box.extend(other.needs_weakmap_box);
        self.raw_field_projected.merge(other.raw_field_projected);
    }

    /// Closes ZST / direct-field-slot observation edges backward, prunes WeakMap-unobserved
    /// identity-free ADTs under Tier A, and yields the finalized `_boxes` / ZST tracking sets.
    pub(super) fn finalize(mut self, ctx: BoxFinalizeCtx) -> FinalizedBoxes {
        let BoxFinalizeCtx {
            typed_heap_enabled,
            raw_alloc_reach,
            byte_views,
            has_fallback_fn,
        } = ctx;
        let eff_non_rc_raw_alloc = raw_alloc_reach.non_rc();
        let raw_alloc_reachable = raw_alloc_reach.any();
        // Lockstep with `lower/js/mod.rs::is_direct_ref_copy_cast`: whenever direct ref-copy
        // elision is inactive, merge `copy_one_boxed` back into `boxed` so `__rt.box(...)` stays
        // tracked for those types.
        if !typed_heap_enabled || eff_non_rc_raw_alloc || !byte_views.elide_scale_scalar() {
            self.needs_weakmap_box
                .extend(self.copy_one_boxed.boxed_defs.iter().copied());
            self.boxed.merge(self.copy_one_boxed);
        }
        if raw_alloc_reachable {
            self.boxed.merge(self.tail_adts);
        }
        if self.any_dyn_unref {
            self.boxed.merge(self.dyn_unsized);
        }
        // Close observed ZST pointer types backward along `*const Z1 -> *const Z2` casts.
        loop {
            let mut changed = false;
            for &(from_z, to_z) in &self.zst_ptr_edges {
                if self.observed_zst_ptrs.contains(&to_z) && self.observed_zst_ptrs.insert(from_z) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if debug_verbose() {
            eprintln!(
                "[heap.zst.dump] erased_keys={:?} obs_keys={:?} edges={:?}",
                self.zst_erased_refs
                    .iter()
                    .map(|(k, v)| (*k, v.boxed_defs.len()))
                    .collect::<Vec<_>>(),
                self.observed_zst_ptrs,
                self.zst_ptr_edges,
            );
        }
        let mut any_observed_zst_erasure = false;
        for (zkey, set) in std::mem::take(&mut self.zst_erased_refs) {
            if self.observed_zst_ptrs.contains(&zkey) {
                any_observed_zst_erasure = true;
                self.needs_weakmap_box
                    .extend(set.boxed_defs.iter().copied());
                self.boxed.merge(set);
            }
        }
        let mut observed_zst_fields = if has_fallback_fn {
            TrackedSet::All
        } else {
            TrackedSet::Specific(
                self.observed_zst_ptrs
                    .intersection(&self.ref_to_raw_zst_ptrs)
                    .copied()
                    .collect(),
            )
        };
        if self.any_dyn_unref {
            observed_zst_fields.merge(self.dyn_unsized_zsts);
        }
        for (zkey, set) in std::mem::take(&mut self.zst_field_containers) {
            if observed_zst_fields.contains(&zkey) {
                self.needs_weakmap_box
                    .extend(set.boxed_defs.iter().copied());
                self.boxed.merge(set);
            }
        }
        // Close observed direct-field-slot pointer keys backward along ZST erasures and
        // pointer-to-pointer casts, then mark indirect containers whose borrowed direct fields
        // (`{ $b: container, $o: "field" }`) may have their address/ordering resolved via `_boxes`.
        for &(fkey, zkey) in &self.slot_to_zst_edges {
            if self.observed_zst_ptrs.contains(&zkey) {
                self.observed_slot_ptrs.insert(fkey);
            }
        }
        loop {
            let mut changed = false;
            for &(from_k, to_k) in &self.slot_ptr_edges {
                if self.observed_slot_ptrs.contains(&to_k) && self.observed_slot_ptrs.insert(from_k)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if debug_verbose() {
            eprintln!(
                "[heap.slot.dump] obs={:?} ref2raw={:?} raw_field_proj={} field_slot_keys={:?}",
                self.observed_slot_ptrs,
                self.ref_to_raw_slot_ptrs,
                self.raw_field_projected.boxed_defs.len(),
                self.field_slot_containers
                    .iter()
                    .map(|(k, v)| (*k, v.boxed_defs.len()))
                    .collect::<Vec<_>>(),
            );
        }
        for (fkey, set) in std::mem::take(&mut self.field_slot_containers) {
            if self.observed_slot_ptrs.contains(&fkey) && self.ref_to_raw_slot_ptrs.contains(&fkey)
            {
                self.needs_weakmap_box
                    .extend(set.boxed_defs.iter().copied());
                self.boxed.merge(set);
            }
        }
        self.needs_weakmap_box
            .extend(self.raw_field_projected.boxed_defs.iter().copied());

        let can_prune_identity_free_boxes = typed_heap_enabled
            && !eff_non_rc_raw_alloc
            && !raw_alloc_reachable
            && byte_views.elide_scale_scalar()
            && !has_fallback_fn
            && !self.any_dyn_unref
            && !any_observed_zst_erasure
            && !self.boxed.all_adts_boxed
            && !self.boxed.all_non_adt_boxed
            && self.boxed.boxed_non_adt_keys.is_empty();
        let mut plain_box_only = false;
        if can_prune_identity_free_boxes {
            self.boxed
                .boxed_defs
                .retain(|def| self.needs_weakmap_box.contains(def));
            if self.boxed.boxed_defs.is_empty() {
                plain_box_only = true;
            }
        }
        let any_boxed = self.boxed.any_boxed();
        if debug_enabled() {
            eprintln!(
                "[heap.box] any_boxed={} plain_box_only={} all_adts={} all_non_adt={} boxed_defs={} dyn_unref={} zst_obs={} weakmap_defs={}",
                any_boxed,
                plain_box_only,
                self.boxed.all_adts_boxed,
                self.boxed.all_non_adt_boxed,
                self.boxed.boxed_defs.len(),
                self.any_dyn_unref,
                any_observed_zst_erasure,
                self.needs_weakmap_box.len(),
            );
        }
        let (boxed_defs, boxed_non_adt_keys, boxed_array_elems) = self.boxed.into_tracked();
        FinalizedBoxes {
            any_boxed,
            boxed_defs,
            boxed_non_adt_keys,
            boxed_array_elems,
            raw_field_projected_defs: self.raw_field_projected.boxed_defs,
            raw_field_projected_non_adt_keys: self.raw_field_projected.boxed_non_adt_keys,
            observed_zst_fields,
            plain_box_only,
        }
    }
}

pub(super) struct FinalizedBoxes {
    pub(super) any_boxed: bool,
    pub(super) boxed_defs: TrackedSet<DefinitionId>,
    pub(super) boxed_non_adt_keys: TrackedSet<NonAdtBoxKey>,
    pub(super) boxed_array_elems: TrackedSet<NonAdtElemKey>,
    pub(super) raw_field_projected_defs: BTreeSet<DefinitionId>,
    pub(super) raw_field_projected_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    pub(super) observed_zst_fields: TrackedSet<ZstKey>,
    pub(super) plain_box_only: bool,
}

#[derive(Default)]
struct DirectRefZstErasure {
    /// `&T -> *const/mut T` casts/RawViews whose single use feeds a `*const/mut ZST` erasure,
    /// mapped to the target ZST key.
    ref_casts: BTreeMap<ValueId, ZstKey>,
    /// Inputs to `*const/mut T -> *const/mut ZST` casts proven to come exclusively from a local `&T`.
    erased_inputs: BTreeSet<ValueId>,
}

/// Identifies 2-step `&T -> *const/mut T -> *const/mut ZST` chains (e.g.
/// `NonNull::from(&x).cast::<Opaque>()` in `core::fmt::rt::Argument::new_display`) where the
/// intermediate raw pointer has a single use consumed exclusively by ZST type-erasure.
fn direct_ref_zst_erasure_casts(func: &Func, table: &TypeTable) -> DirectRefZstErasure {
    let is_ref_to_same_raw = |op: &mires_jir_ssa::repr::Op| -> Option<(ValueId, TypeId)> {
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
            || !table.is_indirect(peeled)
            || !value::is_slot_pointee(table, peeled)
            || table.unsized_tail(peeled).is_some()
        {
            return None;
        }
        Some((res, peeled))
    };

    let mut starts: Vec<(ValueId, TypeId)> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(pair) = is_ref_to_same_raw(op) {
                starts.push(pair);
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
    for (start, peeled) in starts {
        let mut cur = start;
        for _ in 0..6 {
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
                        CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
                    ) || *v != cur
                    {
                        break;
                    }
                    let Some(to_pt) = value::pointee_of(table, *to) else {
                        break;
                    };
                    if value::is_raw(table, *to) && table.is_zst(to_pt) {
                        out.ref_casts.insert(start, zst_key_of(table, to_pt));
                        out.erased_inputs.insert(cur);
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
                | OpKind::VtableEq { .. } => break,
            }
        }
    }
    out
}

fn mark_weakmap_adt(table: &TypeTable, ty: TypeId, out: &mut BTreeSet<DefinitionId>) {
    let peeled = table.peeled(ty);
    if let Some(TypeKind::Adt { def, .. }) = table.get(peeled).map(|d| &d.kind) {
        out.insert(*def);
    }
}

fn mark_if_non_plain_struct(table: &TypeTable, ty: TypeId, out: &mut BTreeSet<DefinitionId>) {
    let peeled = table.peeled(ty);
    if let Some(TypeKind::Adt { def, kind, .. }) = table.get(peeled).map(|d| &d.kind) {
        if !matches!(kind, AdtKind::Struct { .. }) || table.unsized_tail(peeled).is_some() {
            out.insert(*def);
        }
    }
}

fn for_each_adt_field(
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

fn mark_adt_ptr_fields_for_transmute(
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
fn local_non_zst_ptr_origin(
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
            | OpKind::VtableEq { .. } => return None,
        }
    }
    None
}

#[cfg(test)]
pub(super) fn scan_func_for_boxes(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    is_drop_glue: bool,
    acc: &mut BoxScanAcc,
) {
    scan_func_for_boxes_with_tails(func, table, interns, is_drop_glue, None, None, None, acc);
}

enum FieldRefSafetyMode<'a> {
    Resolved(Option<&'a SafeFieldRefParams>),
    CollectPending(&'a mut Vec<PendingFieldSlotBorrow>),
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-pass scan tracking boxed sets, ZST erasures, WeakMap observers, and PodFlat exclusions"
)]
pub(super) fn scan_func_for_boxes_with_tails(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    is_drop_glue: bool,
    tail_ptrs: Option<&HashMap<TypeId, TypeId>>,
    safe_field_ref_params: Option<&SafeFieldRefParams>,
    pod_flat: Option<&PodFlatPlan>,
    acc: &mut BoxScanAcc,
) {
    scan_func_for_boxes_inner(
        func,
        table,
        interns,
        is_drop_glue,
        tail_ptrs,
        FieldRefSafetyMode::Resolved(safe_field_ref_params),
        pod_flat,
        acc,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "partition box scan collects per-function BoxScanAcc plus deferred cross-partition BorrowView deps"
)]
pub(super) fn scan_func_for_boxes_partition(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    is_drop_glue: bool,
    tail_ptrs: Option<&HashMap<TypeId, TypeId>>,
    pod_flat: Option<&PodFlatPlan>,
    acc: &mut BoxScanAcc,
    pending_borrows: &mut Vec<PendingFieldSlotBorrow>,
) {
    scan_func_for_boxes_inner(
        func,
        table,
        interns,
        is_drop_glue,
        tail_ptrs,
        FieldRefSafetyMode::CollectPending(pending_borrows),
        pod_flat,
        acc,
    );
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "single-pass scan tracking boxed sets, ZST erasures, WeakMap observers, and PodFlat exclusions"
)]
fn scan_func_for_boxes_inner(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    is_drop_glue: bool,
    tail_ptrs: Option<&HashMap<TypeId, TypeId>>,
    mut field_ref_mode: FieldRefSafetyMode<'_>,
    pod_flat: Option<&PodFlatPlan>,
    acc: &mut BoxScanAcc,
) {
    let direct_copy_casts = direct_ref_copy_one_casts_with_pod_flat(func, table, interns, pod_flat);
    let zst_erasure = direct_ref_zst_erasure_casts(func, table);
    let mut ref_uses: Option<FnRefUses<'_>> = None;
    let mut val_defs: Vec<Option<&OpKind>> = vec![None; func.values.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                if let Some(slot) = val_defs.get_mut(res.0 as usize) {
                    *slot = Some(&op.kind);
                }
            }
        }
    }
    let is_dyn_ty = |ty: TypeId| {
        matches!(
            table.get(table.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. })
        )
    };
    macro_rules! mark {
        ($ty:expr) => {{
            acc.boxed.record(table, pod_flat, $ty);
            mark_if_non_plain_struct(table, $ty, &mut acc.needs_weakmap_box);
        }};
    }

    // Unsized-tail ADTs (e.g. `RcInner<[T]>`, custom slice-tail DST) only need `_boxes` when
    // `retype_rc` (`raw_alloc_reachable`) may exist in the program; otherwise only actual
    // `&UnsizedTail as *const UnsizedTail` (`tail_raw`) conversions mark them below.
    if let Some(tail_map) = tail_ptrs {
        if !tail_map.is_empty() {
            for v in &func.values {
                if let Some(&pt) = tail_map.get(&v.ty) {
                    acc.tail_adts.record(table, pod_flat, pt);
                    mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                }
            }
        }
    } else {
        for v in &func.values {
            if let Some(pt) = value::pointee_of(table, v.ty) {
                if table.unsized_tail(pt).is_some() {
                    acc.tail_adts.record(table, pod_flat, pt);
                    mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                }
            }
        }
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::StoreThrough { ptr, .. } => {
                    if let Some(ptr_ty) = func.ty(*ptr) {
                        if value::is_raw(table, ptr_ty) {
                            if let Some(pt) = value::pointee_of(table, ptr_ty) {
                                mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                            }
                        }
                    }
                }
                OpKind::Cast { kind, v, from, to } => match kind {
                    CastKind::PointerCoercion => {
                        let to_is_dyn = target_is_dynamic(table, *to);
                        if to_is_dyn {
                            // Unsizing `&T -> &dyn Trait` does not call `__rt.box` unless some
                            // reachable site invokes `__rt.unref` on a `dyn` fat pointer.
                            if let Some(src_pt) = peel_unsize_pointee(table, *from) {
                                acc.dyn_unsized.record(table, pod_flat, src_pt);
                                if table.is_zst(src_pt) {
                                    acc.dyn_unsized_zsts.insert(zst_key_of(table, src_pt));
                                }
                            } else {
                                acc.dyn_unsized.all_adts_boxed = true;
                                acc.dyn_unsized.all_non_adt_boxed = true;
                                acc.dyn_unsized_zsts.saturate();
                            }
                        }
                        if let Some(from_pt) = value::pointee_of(table, *from) {
                            let from_is_ref = !value::is_raw(table, *from);
                            let to_pt = value::pointee_of(table, *to);
                            let to_is_ref = to_pt.is_some() && !value::is_raw(table, *to);
                            if is_dyn_ty(from_pt)
                                && (!to_pt.is_some_and(is_dyn_ty) || (from_is_ref && !to_is_ref))
                            {
                                acc.any_dyn_unref = true;
                            }
                            let zst_target_key = if from_is_ref
                                && !to_is_ref
                                && table.unsized_tail(from_pt).is_none()
                                && table.is_indirect(from_pt)
                                && value::is_slot_pointee(table, from_pt)
                            {
                                to_pt
                                    .filter(|tp| table.is_zst(*tp))
                                    .map(|tp| zst_key_of(table, tp))
                            } else {
                                None
                            }
                            .or_else(|| {
                                op.result
                                    .and_then(|r| zst_erasure.ref_casts.get(&r).copied())
                            })
                            .or_else(|| {
                                zst_erasure
                                    .erased_inputs
                                    .contains(v)
                                    .then(|| to_pt.map(|tp| zst_key_of(table, tp)))
                                    .flatten()
                            });
                            if let Some(zkey) = zst_target_key {
                                acc.zst_erased_refs
                                    .entry(zkey)
                                    .or_default()
                                    .record(table, pod_flat, from_pt);
                            } else {
                                if from_is_ref
                                    && !to_is_ref
                                    && ((table.is_indirect(from_pt)
                                        && value::is_slot_pointee(table, from_pt))
                                        || table.unsized_tail(from_pt).is_some())
                                {
                                    if op.result.is_some_and(|r| direct_copy_casts.contains(&r)) {
                                        acc.copy_one_boxed.record(table, pod_flat, from_pt);
                                    } else {
                                        mark!(from_pt);
                                    }
                                }
                                if !to_is_dyn {
                                    if let Some(tp) = to_pt {
                                        if is_direct_slot_pointee(table, from_pt) {
                                            let fk = field_slot_key_of(table, from_pt);
                                            let swap_only = table.peeled(from_pt)
                                                == table.peeled(tp)
                                                && op.result.is_some_and(|r| {
                                                    let uses = ref_uses.get_or_insert_with(|| {
                                                        FnRefUses::build(func)
                                                    });
                                                    raw_field_ptr_only_in_place_swap(
                                                        uses, table, interns, r,
                                                    )
                                                });
                                            if from_is_ref
                                                && !to_is_ref
                                                && !swap_only
                                                && ref_val_may_be_field_slot(
                                                    func, table, &val_defs, *v,
                                                )
                                            {
                                                acc.ref_to_raw_slot_ptrs.insert(fk);
                                            }
                                            if table.is_zst(tp) {
                                                acc.slot_to_zst_edges
                                                    .insert((fk, zst_key_of(table, tp)));
                                            } else if is_direct_slot_pointee(table, tp) {
                                                let tk = field_slot_key_of(table, tp);
                                                if fk != tk {
                                                    acc.slot_ptr_edges.insert((fk, tk));
                                                }
                                            }
                                        }
                                        if table.peeled(from_pt) != table.peeled(tp) {
                                            mark_weakmap_adt(
                                                table,
                                                from_pt,
                                                &mut acc.needs_weakmap_box,
                                            );
                                            mark_weakmap_adt(table, tp, &mut acc.needs_weakmap_box);
                                        }
                                    }
                                }
                                if from_is_ref && !to_is_ref && table.is_zst(from_pt) {
                                    acc.ref_to_raw_zst_ptrs.insert(zst_key_of(table, from_pt));
                                }
                                if !from_is_ref && !to_is_dyn && table.is_zst(from_pt) {
                                    let fz = zst_key_of(table, from_pt);
                                    if let Some(tp) = to_pt.filter(|tp| table.is_zst(*tp)) {
                                        let tz = zst_key_of(table, tp);
                                        if fz != tz {
                                            acc.zst_ptr_edges.insert((fz, tz));
                                        }
                                    } else {
                                        acc.observed_zst_ptrs.insert(fz);
                                    }
                                }
                            }
                        }
                    }
                    CastKind::PtrToPtr
                    | CastKind::PointerExposeProvenance
                    | CastKind::Transmute => {
                        if let Some(from_pt) = value::pointee_of(table, *from) {
                            let from_is_ref = !value::is_raw(table, *from);
                            let to_pt = value::pointee_of(table, *to);
                            let to_is_ref = to_pt.is_some() && !value::is_raw(table, *to);
                            if is_dyn_ty(from_pt)
                                && (!to_pt.is_some_and(is_dyn_ty) || (from_is_ref && !to_is_ref))
                            {
                                acc.any_dyn_unref = true;
                            }
                            let zst_target_key = if *kind != CastKind::PointerExposeProvenance {
                                if from_is_ref
                                    && !to_is_ref
                                    && table.unsized_tail(from_pt).is_none()
                                    && table.is_indirect(from_pt)
                                    && value::is_slot_pointee(table, from_pt)
                                {
                                    to_pt
                                        .filter(|tp| table.is_zst(*tp))
                                        .map(|tp| zst_key_of(table, tp))
                                } else {
                                    None
                                }
                                .or_else(|| {
                                    op.result
                                        .and_then(|r| zst_erasure.ref_casts.get(&r).copied())
                                })
                                .or_else(|| {
                                    zst_erasure
                                        .erased_inputs
                                        .contains(v)
                                        .then(|| to_pt.map(|tp| zst_key_of(table, tp)))
                                        .flatten()
                                })
                            } else {
                                None
                            };
                            if let Some(zkey) = zst_target_key {
                                acc.zst_erased_refs
                                    .entry(zkey)
                                    .or_default()
                                    .record(table, pod_flat, from_pt);
                            } else {
                                if from_is_ref
                                    && !to_is_ref
                                    && ((table.is_indirect(from_pt)
                                        && value::is_slot_pointee(table, from_pt))
                                        || table.unsized_tail(from_pt).is_some())
                                {
                                    if op.result.is_some_and(|r| direct_copy_casts.contains(&r)) {
                                        acc.copy_one_boxed.record(table, pod_flat, from_pt);
                                    } else {
                                        mark!(from_pt);
                                    }
                                }
                                // Type-erased `*const ()` cast back to `*const T` calls
                                // `ref_to_raw(to, value)` (`ptr.rs:2001`); `*const ()` -> `&T` does not.
                                if table.is_zst(from_pt) && !to_is_ref {
                                    if let Some(tp) = to_pt {
                                        mark!(tp);
                                    }
                                }
                                // Type-erasing `*const/mut T` to `*const/mut ()` (`ptr.rs:1807`) calls
                                // `raw_to_ref(from, value)`, unwrapping the slot to the bare JS object
                                // whose identity depends on `_boxes` registration during element stores.
                                if to_pt.is_some_and(|tp| table.is_zst(tp))
                                    && table.is_indirect(from_pt)
                                    && value::is_slot_pointee(table, from_pt)
                                {
                                    mark!(from_pt);
                                }
                                // WeakMap / ZST-pointer observation checks.
                                if is_direct_slot_pointee(table, from_pt) {
                                    let fk = field_slot_key_of(table, from_pt);
                                    let swap_only = *kind == CastKind::PtrToPtr
                                        && to_pt.is_some_and(|tp| {
                                            table.peeled(from_pt) == table.peeled(tp)
                                        })
                                        && op.result.is_some_and(|r| {
                                            let uses = ref_uses
                                                .get_or_insert_with(|| FnRefUses::build(func));
                                            raw_field_ptr_only_in_place_swap(
                                                uses, table, interns, r,
                                            )
                                        });
                                    if from_is_ref
                                        && !to_is_ref
                                        && !swap_only
                                        && ref_val_may_be_field_slot(func, table, &val_defs, *v)
                                    {
                                        acc.ref_to_raw_slot_ptrs.insert(fk);
                                    }
                                    if *kind == CastKind::PointerExposeProvenance {
                                        if !op
                                            .result
                                            .is_some_and(|r| is_align_mask_or_null_check(func, r))
                                        {
                                            acc.observed_slot_ptrs.insert(fk);
                                        }
                                    } else if let Some(tp) = to_pt {
                                        if table.is_zst(tp) {
                                            acc.slot_to_zst_edges
                                                .insert((fk, zst_key_of(table, tp)));
                                        } else if is_direct_slot_pointee(table, tp) {
                                            let tk = field_slot_key_of(table, tp);
                                            if fk != tk {
                                                acc.slot_ptr_edges.insert((fk, tk));
                                                if *kind == CastKind::Transmute && from_is_ref {
                                                    acc.ref_to_raw_slot_ptrs.insert(fk);
                                                }
                                            }
                                        } else if *kind == CastKind::Transmute {
                                            acc.observed_slot_ptrs.insert(fk);
                                        }
                                    } else if *kind == CastKind::Transmute {
                                        acc.observed_slot_ptrs.insert(fk);
                                    }
                                }
                                let same_non_zst_pt = to_pt.is_some_and(|tp| {
                                    table.peeled(from_pt) == table.peeled(tp)
                                        && !table.is_zst(from_pt)
                                });
                                if *kind == CastKind::PointerExposeProvenance || !same_non_zst_pt {
                                    mark_weakmap_adt(table, from_pt, &mut acc.needs_weakmap_box);
                                    if let Some(tp) = to_pt {
                                        mark_weakmap_adt(table, tp, &mut acc.needs_weakmap_box);
                                    }
                                }
                                if from_is_ref && !to_is_ref && table.is_zst(from_pt) {
                                    let fz = zst_key_of(table, from_pt);
                                    acc.ref_to_raw_zst_ptrs.insert(fz);
                                    if (*kind == CastKind::PointerExposeProvenance
                                        && !op
                                            .result
                                            .is_some_and(|r| is_align_mask_or_null_check(func, r)))
                                        || (*kind == CastKind::Transmute
                                            && !to_pt.is_some_and(|tp| table.is_zst(tp)))
                                    {
                                        acc.observed_zst_ptrs.insert(fz);
                                    }
                                }
                                if !from_is_ref && table.is_zst(from_pt) {
                                    let fz = zst_key_of(table, from_pt);
                                    if *kind != CastKind::PointerExposeProvenance
                                        && to_pt.is_some_and(|tp| table.is_zst(tp))
                                    {
                                        if let Some(tp) = to_pt {
                                            let tz = zst_key_of(table, tp);
                                            if fz != tz {
                                                acc.zst_ptr_edges.insert((fz, tz));
                                            }
                                        }
                                    } else if let Some(orig_pt) =
                                        local_non_zst_ptr_origin(table, &val_defs, *v)
                                    {
                                        mark!(orig_pt);
                                        mark_weakmap_adt(
                                            table,
                                            orig_pt,
                                            &mut acc.needs_weakmap_box,
                                        );
                                    } else {
                                        acc.observed_zst_ptrs.insert(fz);
                                    }
                                }
                            }
                        } else if *kind == CastKind::Transmute {
                            // `niche_to_scalar` can unwrap `Option<&T>` and recurse into
                            // `transmute_scalar(&T, *const T / usize)` (`unsize.rs:361`).
                            if let Some(TypeKind::Adt { kind, .. }) =
                                table.get(table.peeled(*from)).map(|d| &d.kind)
                            {
                                for_each_adt_field(kind, |field| {
                                    if !value::is_raw(table, field.ty) {
                                        if let Some(pt) = value::pointee_of(table, field.ty) {
                                            if is_dyn_ty(pt) {
                                                acc.any_dyn_unref = true;
                                            }
                                            mark!(pt);
                                        }
                                    }
                                });
                            }
                            mark_adt_ptr_fields_for_transmute(
                                table,
                                *from,
                                &mut acc.needs_weakmap_box,
                                &mut acc.observed_zst_ptrs,
                            );
                            mark_adt_ptr_fields_for_transmute(
                                table,
                                *to,
                                &mut acc.needs_weakmap_box,
                                &mut acc.observed_zst_ptrs,
                            );
                            if let Some(tp) = value::pointee_of(table, *to) {
                                mark_weakmap_adt(table, tp, &mut acc.needs_weakmap_box);
                            }
                        }
                    }
                    // Numeric, fn-ptr, lifetime-subtype, exposed-provenance-to-ptr, and trait
                    // supertrait upcasts never emit `__rt.box(...)` or `__rt.unref(...)`.
                    CastKind::PointerWithExposedProvenance
                    | CastKind::IntToInt
                    | CastKind::FloatToInt
                    | CastKind::FloatToFloat
                    | CastKind::IntToFloat
                    | CastKind::FnPtrToPtr
                    | CastKind::Subtype
                    | CastKind::DynUpcast { .. } => {}
                },
                OpKind::Const(tree) => {
                    if let mires_object::jir::semantic::ConstTree::Global {
                        target: mires_object::jir::semantic::GlobalReference::Static(_),
                        ..
                    } = tree
                    {
                        // `constant.rs` lowers a raw pointer to an indirect static (`*mut S`) via
                        // `__rt.box(S)`, so mark its pointee type as boxed.
                        if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                            if value::is_raw(table, res_ty) {
                                if let Some(pt) = value::pointee_of(table, res_ty) {
                                    if table.is_indirect(pt) && value::is_slot_pointee(table, pt) {
                                        mark!(pt);
                                        mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::BorrowView { root, path, .. } => {
                    if !is_drop_glue {
                        if let Some((zkey, parent_ty)) =
                            zst_field_boxed_container(func, table, root, path)
                        {
                            acc.zst_field_containers
                                .entry(zkey)
                                .or_default()
                                .record(table, pod_flat, parent_ty);
                        }
                        if let Some(res) = op.result {
                            if let Some((fkey, containers)) =
                                field_slot_containers_of(func, table, root, path)
                            {
                                let uses = ref_uses.get_or_insert_with(|| FnRefUses::build(func));
                                match &mut field_ref_mode {
                                    FieldRefSafetyMode::Resolved(safe_field_ref_params) => {
                                        if !field_ref_stays_safe(
                                            uses,
                                            table,
                                            interns,
                                            res,
                                            *safe_field_ref_params,
                                            false,
                                        ) {
                                            insert_field_slot_containers(
                                                table,
                                                pod_flat,
                                                fkey,
                                                containers,
                                                &mut acc.field_slot_containers,
                                            );
                                        }
                                    }
                                    FieldRefSafetyMode::CollectPending(pending) => {
                                        match extract_field_ref_deps(
                                            uses, table, interns, res, false,
                                        ) {
                                            None => {
                                                insert_field_slot_containers(
                                                    table,
                                                    pod_flat,
                                                    fkey,
                                                    containers,
                                                    &mut acc.field_slot_containers,
                                                );
                                            }
                                            Some(deps) if deps.is_empty() => {}
                                            Some(deps) => {
                                                let mut boxed_containers = BoxedSet::default();
                                                for c in containers {
                                                    boxed_containers.record(table, pod_flat, c);
                                                }
                                                if !boxed_containers.is_empty() {
                                                    pending.push(PendingFieldSlotBorrow {
                                                        key: fkey,
                                                        containers: boxed_containers,
                                                        deps,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::RawView { root, path, .. } => {
                    let raw_view_swap_only = op.result.is_some_and(|r| {
                        func.ty(r)
                            .and_then(|t| value::pointee_of(table, t))
                            .is_some_and(|pt| is_direct_slot_pointee(table, pt))
                            && raw_field_ptr_only_in_place_swap(
                                ref_uses.get_or_insert_with(|| FnRefUses::build(func)),
                                table,
                                interns,
                                r,
                            )
                    });
                    if !is_drop_glue {
                        if let Some((zkey, parent_ty)) =
                            zst_field_boxed_container(func, table, root, path)
                        {
                            acc.zst_field_containers
                                .entry(zkey)
                                .or_default()
                                .record(table, pod_flat, parent_ty);
                            acc.ref_to_raw_zst_ptrs.insert(zkey);
                        }
                        if let Some(res_pt) = op
                            .result
                            .and_then(|r| func.ty(r))
                            .and_then(|t| value::pointee_of(table, t))
                        {
                            if table.is_zst(res_pt) {
                                acc.ref_to_raw_zst_ptrs.insert(zst_key_of(table, res_pt));
                            } else if is_direct_slot_pointee(table, res_pt)
                                && !raw_view_swap_only
                                && path_may_yield_field_slot(func, table, root, path)
                            {
                                acc.ref_to_raw_slot_ptrs
                                    .insert(field_slot_key_of(table, res_pt));
                            }
                        }
                    }
                    let root_ty = match root {
                        Root::Cell(c) => func.cells.get(*c).map(|cell| cell.ty),
                        Root::Value(v) => func.ty(*v),
                    };
                    if root_ty.is_some_and(|rt| {
                        is_dyn_ty(rt) || value::pointee_of(table, rt).is_some_and(is_dyn_ty)
                    }) {
                        acc.any_dyn_unref = true;
                    }
                    if !is_drop_glue {
                        mark_raw_view_containers(
                            func,
                            table,
                            pod_flat,
                            root,
                            path,
                            &mut acc.raw_field_projected,
                        );
                        if !raw_view_swap_only {
                            if let Some(fkey) = record_field_slot_containers(
                                func,
                                table,
                                pod_flat,
                                root,
                                path,
                                &mut acc.field_slot_containers,
                            ) {
                                acc.ref_to_raw_slot_ptrs.insert(fkey);
                            }
                        }
                    }
                    if let Some(res) = op.result {
                        if raw_view_may_box(func, table, root, path) {
                            if let Some(pt) = func.ty(res).and_then(|t| value::pointee_of(table, t))
                            {
                                if is_dyn_ty(pt) {
                                    acc.any_dyn_unref = true;
                                }
                                if let Some(&zkey) = zst_erasure.ref_casts.get(&res) {
                                    acc.zst_erased_refs
                                        .entry(zkey)
                                        .or_default()
                                        .record(table, pod_flat, pt);
                                } else if direct_copy_casts.contains(&res) {
                                    acc.copy_one_boxed.record(table, pod_flat, pt);
                                } else {
                                    mark!(pt);
                                }
                            }
                        }
                    }
                }
                OpKind::SliceView { ptr, .. } => {
                    // `ptr.rs:386` calls `ref_to_raw` when `ptr` is a reference to an indirect
                    // non-array/slice/str pointee.
                    if let Some(dt) = func.ty(*ptr) {
                        if let Some(pt) = value::pointee_of(table, dt) {
                            mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                            if matches!(value::kind(table, dt), Some(TypeKind::Reference { .. })) {
                                mark!(pt);
                            }
                        }
                    }
                }
                OpKind::Binary { op: bin_op, ty, .. } => {
                    if matches!(
                        bin_op,
                        BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                            | BinaryOp::Offset
                    ) {
                        if let Some(pt) = value::pointee_of(table, *ty) {
                            mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                            if value::is_raw(table, *ty) && table.is_zst(pt) {
                                acc.observed_zst_ptrs.insert(zst_key_of(table, pt));
                            } else if matches!(
                                bin_op,
                                BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
                            ) && is_direct_slot_pointee(table, pt)
                            {
                                acc.observed_slot_ptrs.insert(field_slot_key_of(table, pt));
                            }
                            if matches!(
                                table.get(table.peeled(*ty)).map(|d| &d.kind),
                                Some(TypeKind::Reference { .. })
                            ) {
                                if is_dyn_ty(pt) {
                                    acc.any_dyn_unref = true;
                                }
                                mark!(pt);
                            }
                        }
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let id = IntrinsicId::from_interns(interns, *name);
                    if id.is_transmute()
                        || id == IntrinsicId::PtrGuaranteedCmp
                        || id.is_ptr_offset_from()
                    {
                        for &arg in args {
                            if let Some(dt) = func.ty(arg) {
                                if let Some(pt) = value::pointee_of(table, dt) {
                                    if is_dyn_ty(pt) {
                                        acc.any_dyn_unref = true;
                                    }
                                    if !value::is_raw(table, dt) {
                                        mark!(pt);
                                        if table.is_zst(pt) {
                                            let zk = zst_key_of(table, pt);
                                            acc.ref_to_raw_zst_ptrs.insert(zk);
                                            acc.observed_zst_ptrs.insert(zk);
                                        }
                                        if id.is_transmute() && is_direct_slot_pointee(table, pt) {
                                            let fk = field_slot_key_of(table, pt);
                                            acc.ref_to_raw_slot_ptrs.insert(fk);
                                            acc.observed_slot_ptrs.insert(fk);
                                        }
                                    }
                                    if id.is_ptr_offset_from() && is_direct_slot_pointee(table, pt)
                                    {
                                        acc.observed_slot_ptrs.insert(field_slot_key_of(table, pt));
                                    }
                                }
                            }
                        }
                    }
                    let weakmap_benign = matches!(
                        id,
                        IntrinsicId::ReadViaCopy
                            | IntrinsicId::VolatileLoad
                            | IntrinsicId::PtrMetadata
                            | IntrinsicId::SizeOfVal
                            | IntrinsicId::AlignOfVal
                            | IntrinsicId::DiscriminantValue
                            | IntrinsicId::BlackBox
                            | IntrinsicId::Likely
                            | IntrinsicId::Unlikely
                            | IntrinsicId::Forget
                            | IntrinsicId::SelectUnpredictable
                            | IntrinsicId::IsValStaticallyKnown
                            | IntrinsicId::UbChecks
                            | IntrinsicId::ContractChecks
                            | IntrinsicId::Assume
                    );
                    if !weakmap_benign {
                        for &arg in args {
                            if let Some(dt) = func.ty(arg) {
                                if let Some(pt) = value::pointee_of(table, dt) {
                                    mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                                } else if id.is_transmute() {
                                    mark_adt_ptr_fields_for_transmute(
                                        table,
                                        dt,
                                        &mut acc.needs_weakmap_box,
                                        &mut acc.observed_zst_ptrs,
                                    );
                                }
                            }
                        }
                        if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                            if let Some(pt) = value::pointee_of(table, res_ty) {
                                mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                            } else if id.is_transmute() {
                                mark_adt_ptr_fields_for_transmute(
                                    table,
                                    res_ty,
                                    &mut acc.needs_weakmap_box,
                                    &mut acc.observed_zst_ptrs,
                                );
                            }
                        }
                    }
                    let zst_benign = matches!(
                        id,
                        IntrinsicId::BlackBox
                            | IntrinsicId::Likely
                            | IntrinsicId::Unlikely
                            | IntrinsicId::Forget
                            | IntrinsicId::SelectUnpredictable
                            | IntrinsicId::IsValStaticallyKnown
                            | IntrinsicId::UbChecks
                            | IntrinsicId::ContractChecks
                            | IntrinsicId::Assume
                    );
                    if !zst_benign {
                        for &arg in args {
                            if let Some(dt) = func.ty(arg) {
                                if value::is_raw(table, dt) {
                                    if let Some(pt) = value::pointee_of(table, dt) {
                                        if table.is_zst(pt) {
                                            acc.observed_zst_ptrs.insert(zst_key_of(table, pt));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    semantic,
                    args,
                    ..
                } => {
                    match callee {
                        RCallee::Virtual { .. } => {
                            // `call/mod.rs:644` emits `__rt.unref` only for owned by-value `dyn`
                            // receivers.
                            if args
                                .first()
                                .and_then(|a| func.ty(*a))
                                .is_some_and(is_dyn_ty)
                            {
                                acc.any_dyn_unref = true;
                            }
                        }
                        RCallee::Runtime { member, .. } => {
                            if matches!(
                                interns.str(*member),
                                Some(
                                    "box"
                                        | "unref"
                                        | "tail_ref"
                                        | "tail_slice"
                                        | "addr"
                                        | "ptr_eq"
                                        | "ptr_cmp"
                                        | "offset_from"
                                )
                            ) {
                                acc.boxed.all_adts_boxed = true;
                                acc.boxed.all_non_adt_boxed = true;
                            }
                            for &arg in args {
                                if let Some(dt) = func.ty(arg) {
                                    if let Some(pt) = value::pointee_of(table, dt) {
                                        if value::is_raw(table, dt) {
                                            mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                                            if table.is_zst(pt) {
                                                acc.observed_zst_ptrs.insert(zst_key_of(table, pt));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        RCallee::Foreign { .. } => {
                            for &arg in args {
                                if let Some(dt) = func.ty(arg) {
                                    if let Some(pt) = value::pointee_of(table, dt) {
                                        if value::is_raw(table, dt) {
                                            mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                                            if table.is_zst(pt) {
                                                acc.observed_zst_ptrs.insert(zst_key_of(table, pt));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        RCallee::Direct { .. } | RCallee::Indirect { .. } | RCallee::Nop => {}
                    }
                    if matches!(
                        semantic,
                        CallSemantic::Standard(StandardOperation::TypedDeallocRaw)
                    ) {
                        if let Some(dt) = args.first().and_then(|a| func.ty(*a)) {
                            if let Some(pt) = value::pointee_of(table, dt) {
                                mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                            }
                        }
                    }
                }
                // Pure value, cell, aggregate, deref, unary, drop, assert, host, spill, native-map,
                // and vtable-eq ops do not emit `__rt.box(...)`, `__rt.unref(...)`, or raw pointer
                // address/identity observation.
                OpKind::Copy(_)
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
                | OpKind::Deref(_)
                | OpKind::Unary { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jir_ssa::repr::FuncBuilder;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::types::{
        AdtMeta, IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
    };

    fn mk_desc(
        id: TypeId,
        kind: TypeKind,
        size: u64,
        is_indirect: bool,
        pointer_form: Option<PointerForm>,
    ) -> TypeDescriptor {
        let int = if let TypeKind::Integer { signed, width } = kind {
            Some(IntFacts { signed, width })
        } else {
            None
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    fn ptr_offset_from_intrinsics_record_observed_slot_ptrs_and_boxed_refs() {
        for intr_name in ["ptr_offset_from", "ptr_offset_from_unsigned"] {
            let mut interns = Interns::new();
            let o0 = OriginId(0);
            let i32_ty = TypeId(1);
            let isize_ty = TypeId(2);
            let raw_i32_ty = TypeId(3);
            let adt_ty = TypeId(4);
            let ref_adt_ty = TypeId(5);
            let adt_def = DefinitionId {
                crate_id: 1,
                local_hash: 42,
            };
            let adt_name = interns.intern_str("BoxedPair");

            interns.types.insert(mk_desc(
                i32_ty,
                TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W32,
                },
                4,
                false,
                None,
            ));
            interns.types.insert(mk_desc(
                isize_ty,
                TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W32,
                },
                4,
                false,
                None,
            ));
            interns.types.insert(mk_desc(
                raw_i32_ty,
                TypeKind::RawPointer {
                    mutable: false,
                    pointee: i32_ty,
                },
                4,
                false,
                Some(PointerForm::Slot),
            ));
            interns.types.insert(mk_desc(
                adt_ty,
                TypeKind::Adt {
                    def: adt_def,
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: adt_name,
                        fields: Vec::new(),
                    },
                    meta: AdtMeta::default(),
                },
                8,
                true,
                None,
            ));
            interns.types.insert(mk_desc(
                ref_adt_ty,
                TypeKind::Reference {
                    mutable: false,
                    pointee: adt_ty,
                },
                4,
                false,
                Some(PointerForm::Thin),
            ));

            let intr_sym = interns.intern_str(intr_name);
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            };
            let args = vec![raw_i32_ty, raw_i32_ty, ref_adt_ty, ref_adt_ty];
            let sig = Signature {
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    ..AbiSignature::default()
                },
                arguments: args,
                result: isize_ty,
            };
            let mut fb = FuncBuilder::new(item, sig);
            let p1 = fb.param(raw_i32_ty, o0);
            let p2 = fb.param(raw_i32_ty, o0);
            let r1 = fb.param(ref_adt_ty, o0);
            let r2 = fb.param(ref_adt_ty, o0);
            let diff = fb.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: intr_sym,
                    types: vec![i32_ty],
                    args: vec![p1, p2],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                isize_ty,
                o0,
            );
            let _ref_diff = fb.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: intr_sym,
                    types: vec![adt_ty],
                    args: vec![r1, r2],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                isize_ty,
                o0,
            );
            fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(diff)));
            let func = fb.finish();

            let mut acc = BoxScanAcc::default();
            scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
            let expected_slot_key = field_slot_key_of(&interns.types, i32_ty);
            assert!(
                acc.observed_slot_ptrs.contains(&expected_slot_key),
                "`{intr_name}` on `*const i32` must record `observed_slot_ptrs`"
            );
            assert!(
                acc.boxed.boxed_defs.contains(&adt_def),
                "`{intr_name}` on `&BoxedPair` must mark `BoxedPair` as boxed"
            );
        }
    }
}
