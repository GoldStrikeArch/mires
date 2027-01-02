//! Field-slot, raw-view container, and inter-procedural safe-field-ref-parameter analyses.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jir_ssa::repr::{
    CellId, Func, Op, OpKind, Proj, RBlock, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, DefinitionId, DropGlue, StandardOperation,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, FieldIdx, FieldKey, FloatWidth, HeapAllocator, IntWidth,
    IteratorIdentity, StructCandidate, TypeId, TypeKind, TypeTable, VariantIdx,
};
use mires_object::object::ItemKind;

use crate::analysis::intrinsic::IntrinsicId;
use crate::analysis::vocab::{ParamMask, PreAbiParam};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;

use super::{target_is_dynamic, zst_key_of, BoxScanAcc, BoxedSet};
use crate::analysis::heap::ZstKey;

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
pub(super) fn raw_view_may_box(func: &Func, table: &TypeTable, root: &Root, path: &[Proj]) -> bool {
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
                let Some(desc) = table.field(ty, variant.map(VariantIdx), FieldIdx(*field)) else {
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
pub(super) fn zst_field_boxed_container(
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
                let desc = table.field(ty, variant.map(VariantIdx), FieldIdx(*field))?;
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
pub(super) fn mark_raw_view_containers(
    func: &Func,
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    root: &Root,
    path: &[Proj],
    boxed: &mut BoxedSet,
    embeds: &mut super::AdtInlineEmbeds,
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
                let Some(desc) = table.field(ty, variant.map(VariantIdx), FieldIdx(*field)) else {
                    return;
                };
                let transparent =
                    matches!(desc.key, mires_object::jir::types::FieldKey::Transparent);
                if !transparent && table.is_indirect(ty) && value::is_slot_pointee(table, ty) {
                    boxed.record(table, pod_flat, ty, embeds);
                }
                ty = *field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if table.is_indirect(ty) && value::is_slot_pointee(table, ty) {
                    boxed.record(table, pod_flat, ty, embeds);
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

/// Lifetime-independent structural discriminator for the primary generic type argument `T` of a
/// generic ADT (such as `RcInner<T>`, `ArcInner<T>`, `Cell<T>`, `UnsafeCell<T>`, `MaybeUninit<T>`,
/// `ManuallyDrop<T>`, `RefCell<T>`, `Option<T>`), keeping [`FieldSlotKey`] `Copy` while preventing
/// unrelated instantiations `Wrapper<A>` and `Wrapper<B>` from colliding on one key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::analysis::heap) enum SlotArgKey {
    /// Non-generic ADT (no type arguments).
    None,
    Int(IntWidth, bool),
    Float(FloatWidth),
    Bool,
    Char,
    Str,
    Slice,
    Dyn(Option<DefinitionId>),
    /// Nominal ADT argument with optional 2nd-level primary ADT/dyn/closure/foreign argument
    /// (separating e.g. `RcInner<RefCell<A>>` from `RcInner<RefCell<B>>`).
    Adt(DefinitionId, Option<DefinitionId>),
    Ptr,
    Fn,
    Tuple(usize),
    Array(u64),
    Closure(DefinitionId),
    Foreign(DefinitionId),
    Opaque,
}

/// Lifetime-independent structural key for a direct non-ZST slot pointee type `F` (e.g. `i32`,
/// `&str`, `Option<NonZeroU32>`). Borrowing a non-transparent field `f: F` out of an indirect
/// aggregate `C` produces `{ $b: c, $o: "f" }`; if any site observes the address or ordering of a
/// pointer to `F` (`__rt.addr`, `ptr_eq`, `offset_from`, etc.), `_addr_resolve` resolves `c` via
/// `__rt._boxes`, so `C` must retain `_boxes` tracking (`nv_box_track_slot` / `_put`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::analysis::heap) enum FieldSlotKey {
    Int(IntWidth, bool),
    Float(FloatWidth),
    Bool,
    Char,
    Adt(DefinitionId, SlotArgKey),
    PtrStr,
    PtrSlice,
    PtrDyn,
    PtrAdt(DefinitionId, SlotArgKey),
    PtrInt(IntWidth, bool),
    PtrFloat(FloatWidth),
    PtrBool,
    PtrChar,
    PtrFn,
    PtrTuple(usize),
    PtrArray(u64),
    PtrPtr,
    PtrClosure(DefinitionId),
    PtrForeign(DefinitionId),
    PtrOpaque,
    FnPtr,
    Tuple(usize),
    Array(u64),
    Other,
}

impl FieldSlotKey {
    /// Whether this key represents a pointer/reference field (`&T`, `*const T`, `*mut T`, or
    /// `NonNull<T>`), conservatively matched by fail-closed [`FieldSlotKey::PtrOpaque`].
    #[inline]
    pub(super) const fn is_ptr(self) -> bool {
        matches!(
            self,
            Self::PtrStr
                | Self::PtrSlice
                | Self::PtrDyn
                | Self::PtrAdt(_, _)
                | Self::PtrInt(_, _)
                | Self::PtrFloat(_)
                | Self::PtrBool
                | Self::PtrChar
                | Self::PtrFn
                | Self::PtrTuple(_)
                | Self::PtrArray(_)
                | Self::PtrPtr
                | Self::PtrClosure(_)
                | Self::PtrForeign(_)
                | Self::PtrOpaque
        )
    }
}

pub(super) fn is_direct_slot_pointee(table: &TypeTable, ty: TypeId) -> bool {
    !table.is_zst(ty) && !table.is_indirect(ty) && value::is_slot_pointee(table, ty)
}

fn peel_pattern_for_slot_key(table: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..8 {
        let p = table.peeled(ty);
        if let Some(TypeKind::Pattern(base)) = table.get(p).map(|d| &d.kind) {
            if *base == p {
                return p;
            }
            ty = *base;
        } else {
            return p;
        }
    }
    table.peeled(ty)
}

fn slot_arg_nominal_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let p = peel_pattern_for_slot_key(table, ty);
    match table.get(p).map(|d| &d.kind)? {
        TypeKind::Adt { def, .. }
        | TypeKind::Closure { def, .. }
        | TypeKind::CoroutineClosure { def, .. }
        | TypeKind::Foreign(def) => Some(*def),
        TypeKind::Coroutine(cd) => Some(cd.def),
        TypeKind::Dynamic { principal, .. } => {
            principal.map(mires_object::jir::semantic::TraitRefKey::def)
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
        | TypeKind::FnPtr { .. } => None,
    }
}

fn slot_arg_key_of(table: &TypeTable, args: &[TypeId]) -> SlotArgKey {
    let Some(&first) = args.first() else {
        return SlotArgKey::None;
    };
    let p = peel_pattern_for_slot_key(table, first);
    match table.get(p).map(|d| &d.kind) {
        None => SlotArgKey::Opaque,
        Some(kind) => match kind {
            TypeKind::Integer { width, signed } => SlotArgKey::Int(*width, *signed),
            TypeKind::Float(width) => SlotArgKey::Float(*width),
            TypeKind::Bool => SlotArgKey::Bool,
            TypeKind::Char => SlotArgKey::Char,
            TypeKind::Str => SlotArgKey::Str,
            TypeKind::Slice(_) => SlotArgKey::Slice,
            TypeKind::Dynamic { principal, .. } => {
                SlotArgKey::Dyn(principal.map(mires_object::jir::semantic::TraitRefKey::def))
            }
            TypeKind::Adt {
                def,
                args: inner_args,
                ..
            } => {
                let inner_def = inner_args
                    .first()
                    .and_then(|&inner_ty| slot_arg_nominal_def(table, inner_ty));
                SlotArgKey::Adt(*def, inner_def)
            }
            TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => SlotArgKey::Ptr,
            TypeKind::FnDef { .. } | TypeKind::FnPtr { .. } => SlotArgKey::Fn,
            TypeKind::Tuple(elems) => SlotArgKey::Tuple(elems.len()),
            TypeKind::Array { length, .. } => SlotArgKey::Array(*length),
            TypeKind::Closure { def, .. } | TypeKind::CoroutineClosure { def, .. } => {
                SlotArgKey::Closure(*def)
            }
            TypeKind::Coroutine(cd) => SlotArgKey::Closure(cd.def),
            TypeKind::Foreign(def) => SlotArgKey::Foreign(*def),
            TypeKind::Never | TypeKind::Pattern(_) | TypeKind::Opaque => SlotArgKey::Opaque,
        },
    }
}

fn ptr_pointee_slot_key(table: &TypeTable, pointee: TypeId) -> FieldSlotKey {
    let pt = peel_pattern_for_slot_key(table, pointee);
    match table.get(pt).map(|d| &d.kind) {
        None => FieldSlotKey::PtrOpaque,
        Some(kind) => match kind {
            TypeKind::Str => FieldSlotKey::PtrStr,
            TypeKind::Slice(_) => FieldSlotKey::PtrSlice,
            TypeKind::Dynamic { .. } => FieldSlotKey::PtrDyn,
            TypeKind::Adt { def, args, .. } => {
                FieldSlotKey::PtrAdt(*def, slot_arg_key_of(table, args))
            }
            TypeKind::Integer { width, signed } => FieldSlotKey::PtrInt(*width, *signed),
            TypeKind::Float(width) => FieldSlotKey::PtrFloat(*width),
            TypeKind::Bool => FieldSlotKey::PtrBool,
            TypeKind::Char => FieldSlotKey::PtrChar,
            TypeKind::FnDef { .. } | TypeKind::FnPtr { .. } => FieldSlotKey::PtrFn,
            TypeKind::Tuple(elems) => FieldSlotKey::PtrTuple(elems.len()),
            TypeKind::Array { length, .. } => FieldSlotKey::PtrArray(*length),
            TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => FieldSlotKey::PtrPtr,
            TypeKind::Closure { def, .. } | TypeKind::CoroutineClosure { def, .. } => {
                FieldSlotKey::PtrClosure(*def)
            }
            TypeKind::Coroutine(cd) => FieldSlotKey::PtrClosure(cd.def),
            TypeKind::Foreign(def) => FieldSlotKey::PtrForeign(*def),
            TypeKind::Never | TypeKind::Pattern(_) | TypeKind::Opaque => FieldSlotKey::PtrOpaque,
        },
    }
}

pub(super) fn field_slot_key_of(table: &TypeTable, ty: TypeId) -> FieldSlotKey {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return FieldSlotKey::Other;
    };
    match &desc.kind {
        TypeKind::Integer { width, signed } => FieldSlotKey::Int(*width, *signed),
        TypeKind::Float(width) => FieldSlotKey::Float(*width),
        TypeKind::Bool => FieldSlotKey::Bool,
        TypeKind::Char => FieldSlotKey::Char,
        TypeKind::Adt { def, args, .. } => FieldSlotKey::Adt(*def, slot_arg_key_of(table, args)),
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            ptr_pointee_slot_key(table, *pointee)
        }
        TypeKind::Pattern(base) => {
            let unpat = peel_pattern_for_slot_key(table, *base);
            match table.get(unpat).map(|d| &d.kind) {
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => ptr_pointee_slot_key(table, *pointee),
                _ => FieldSlotKey::Other,
            }
        }
        TypeKind::FnPtr { .. } => FieldSlotKey::FnPtr,
        TypeKind::Tuple(elems) => FieldSlotKey::Tuple(elems.len()),
        TypeKind::Array { length, .. } => FieldSlotKey::Array(*length),
        TypeKind::Str
        | TypeKind::Never
        | TypeKind::Slice(_)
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
pub(super) fn is_align_mask_or_null_check(func: &Func, val: ValueId) -> bool {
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
pub(super) fn path_may_yield_field_slot(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> bool {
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
                let Some(desc) = table.field(ty, variant.map(VariantIdx), FieldIdx(*field)) else {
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
pub(super) fn ref_val_may_be_field_slot(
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
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return true,
        }
    }
    true
}

/// Computes the `(field_slot_key, containers)` along a `BorrowView`/`RawView` path that projects a
/// non-transparent field into a direct non-ZST slot pointee `F` (`{ $b: container, $o: "f" }`).
pub(super) fn field_slot_containers_of(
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
                let desc = table.field(ty, variant.map(VariantIdx), FieldIdx(*field))?;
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

pub(super) fn insert_field_slot_containers(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    key: FieldSlotKey,
    containers: Vec<TypeId>,
    out: &mut BTreeMap<FieldSlotKey, BoxedSet>,
    embeds: &mut super::AdtInlineEmbeds,
) {
    let entry = out.entry(key).or_default();
    for c in containers {
        entry.record(table, pod_flat, c, embeds);
    }
}

/// Records indirect aggregate containers along a `RawView` path that projects a non-transparent
/// field into a direct non-ZST slot pointee `F` (`{ $b: container, $o: "f" }`).
pub(super) fn record_field_slot_containers(
    func: &Func,
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    root: &Root,
    path: &[Proj],
    out: &mut BTreeMap<FieldSlotKey, BoxedSet>,
    embeds: &mut super::AdtInlineEmbeds,
) -> Option<FieldSlotKey> {
    let (key, containers) = field_slot_containers_of(func, table, root, path)?;
    insert_field_slot_containers(table, pod_flat, key, containers, out, embeds);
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
pub(in crate::analysis::heap) struct SafeFieldRefParams {
    pub(in crate::analysis::heap) no_raw_no_ret: BTreeMap<JsName, ParamMask<PreAbiParam>>,
    pub(in crate::analysis::heap) no_raw_may_ret: BTreeMap<JsName, ParamMask<PreAbiParam>>,
}

impl SafeFieldRefParams {
    pub(in crate::analysis::heap) fn dep_satisfied(&self, dep: &FieldRefCallDep) -> bool {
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
pub(in crate::analysis::heap) struct FieldRefCallDep {
    pub(in crate::analysis::heap) callee: JsName,
    pub(in crate::analysis::heap) arg_idx: u8,
    pub(in crate::analysis::heap) needs_no_ret: bool,
}

/// Partition-serializable summary for one `&F` / `&mut F` parameter (`param_idx < 64`) that passed
/// all local non-call safety checks and depends only on direct `Ordinary` callees.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::analysis::heap) struct FieldRefParamSummary {
    pub(in crate::analysis::heap) param_idx: u8,
    pub(in crate::analysis::heap) deps_may_ret: Vec<FieldRefCallDep>,
    pub(in crate::analysis::heap) deps_no_ret: Option<Vec<FieldRefCallDep>>,
}

/// Deferred `OpKind::BorrowView` container entry that stayed locally safe and depends only on
/// global [`SafeFieldRefParams`] convergence across partitions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::analysis::heap) struct PendingFieldSlotBorrow {
    pub(in crate::analysis::heap) key: FieldSlotKey,
    pub(in crate::analysis::heap) containers: BoxedSet,
    pub(in crate::analysis::heap) deps: Vec<FieldRefCallDep>,
}

#[derive(Clone, Copy)]
pub(in crate::analysis::heap) enum FieldRefUse<'a> {
    Op(&'a Op),
    EdgeArg(ValueId),
    Return,
    Escape,
}

pub(in crate::analysis::heap) struct FnRefUses<'a> {
    pub(in crate::analysis::heap) val_uses: Vec<Vec<FieldRefUse<'a>>>,
    /// `Some(loads)` for cells that are never address-taken (`BorrowView`/`RawView`) and have no
    /// non-None `Drop`; `None` for any address-taken or dropping cell (fail-closed).
    pub(in crate::analysis::heap) cell_safe_loads: Vec<Option<Vec<ValueId>>>,
    /// `Some(reads)` for cells whose only `BorrowView`/`RawView` accesses begin with `Proj::Deref`
    /// (reading through the stored reference without taking the cell's own address) and that have
    /// no non-None `Drop`; collects `CellLoad` results and single-`Deref` cell views.
    pub(in crate::analysis::heap) cell_safe_direct_reads: Vec<Option<Vec<ValueId>>>,
}

impl<'a> FnRefUses<'a> {
    pub(in crate::analysis::heap) fn build(func: &'a Func) -> Self {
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
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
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

/// Classification of transitive uses of a raw pointer `*const/*mut F` produced by `OpKind::RawView`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RawFieldPtrUseKind {
    /// Pointer may escape, cross a pointee-changing cast, or observe address/identity/ordering.
    Escapes,
    /// Every transitive use is strictly an in-place single-slot read, write, swap, or atomic RMW
    /// (never observes `_boxes` or pointer identity), though uses may span blocks or interleave
    /// with container mutations.
    InPlaceOnly,
    /// `InPlaceOnly`, AND every transitive use stays within the same basic block after the
    /// producing `RawView` with zero intervening container-mutating operations — so no enclosing
    /// container can be overwritten while the raw field pointer is live.
    SameBlockInPlace,
    /// Every transitive use stays within the same basic block after the producing `RawView` with
    /// zero intervening container-mutating operations and terminates exclusively in in-place
    /// `Deref`/`StoreThrough` or safe `BorrowView { path: [Proj::Deref] }` reborrows (e.g.
    /// `&*UnsafeCell::raw_get(&raw const self.value)` in `RefCell::try_borrow` /
    /// `RefCell::try_borrow_mut`). Carries the resulting safe `BorrowView` `ValueId`s so direct
    /// field-slot borrows still register `field_slot_containers` when their safe refs are not
    /// proven `field_ref_stays_safe`.
    SameBlockSafeReborrow(Vec<ValueId>),
}

fn is_in_place_direct_slot_intrinsic(
    interns: &Interns,
    name: mires_object::jir::interns::StrId,
    args: &[ValueId],
    p: ValueId,
) -> bool {
    match IntrinsicId::from_interns(interns, name) {
        IntrinsicId::TypedSwapNonOverlapping => {
            args.len() >= 2 && (args[0] == p || args[1] == p) && !args[2..].contains(&p)
        }
        IntrinsicId::ReadViaCopy | IntrinsicId::VolatileLoad => args.len() == 1 && args[0] == p,
        IntrinsicId::WriteViaMove
        | IntrinsicId::VolatileStore
        | IntrinsicId::NontemporalStore
        | IntrinsicId::AtomicStore
        | IntrinsicId::AtomicRmw(_) => args.len() >= 2 && args[0] == p && !args[1..].contains(&p),
        IntrinsicId::AtomicLoad => !args.is_empty() && args[0] == p && !args[1..].contains(&p),
        IntrinsicId::AtomicCmpXchg { .. } => {
            args.len() >= 3 && args[0] == p && !args[1..].contains(&p)
        }
        IntrinsicId::Copy
        | IntrinsicId::CopyNonOverlapping
        | IntrinsicId::WriteBytes
        | IntrinsicId::VolatileMemOp
        | IntrinsicId::PtrOffsetFrom
        | IntrinsicId::PtrOffsetFromUnsigned
        | IntrinsicId::SubPtr
        | IntrinsicId::Transmute
        | IntrinsicId::TransmuteUnchecked
        | IntrinsicId::PtrGuaranteedCmp
        | IntrinsicId::PtrMetadata
        | IntrinsicId::PtrMask
        | IntrinsicId::AggregateRawPtr
        | IntrinsicId::SliceGetUnchecked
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
        | IntrinsicId::Unknown => false,
    }
}

fn intervening_op_preserves_containers(
    op: &Op,
    interns: &Interns,
    derived_ptrs: &HashSet<ValueId>,
) -> bool {
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::VtableEq { .. } => true,
        OpKind::Drop { glue, .. } => matches!(glue, DropGlue::None),
        OpKind::StoreThrough { ptr, v } => derived_ptrs.contains(ptr) && !derived_ptrs.contains(v),
        OpKind::Intrinsic { name, args, .. } => match IntrinsicId::from_interns(interns, *name) {
            IntrinsicId::BlackBox
            | IntrinsicId::ColdPath
            | IntrinsicId::Prefetch
            | IntrinsicId::RustcPeek
            | IntrinsicId::Likely
            | IntrinsicId::Unlikely
            | IntrinsicId::Assume
            | IntrinsicId::UbChecks
            | IntrinsicId::ContractChecks
            | IntrinsicId::OverflowChecks
            | IntrinsicId::SizeOf
            | IntrinsicId::AlignOf
            | IntrinsicId::PrefAlignOf
            | IntrinsicId::SizeOfVal
            | IntrinsicId::AlignOfVal
            | IntrinsicId::MinAlignOfVal
            | IntrinsicId::NeedsDrop
            | IntrinsicId::DiscriminantValue
            | IntrinsicId::VariantCount
            | IntrinsicId::TypeId
            | IntrinsicId::TypeIdEq
            | IntrinsicId::TypeName
            | IntrinsicId::IsValStaticallyKnown
            | IntrinsicId::SelectUnpredictable
            | IntrinsicId::UncheckedArith(_)
            | IntrinsicId::WrappingArith(_)
            | IntrinsicId::SaturatingArith(_)
            | IntrinsicId::OverflowingArith(_)
            | IntrinsicId::BitOp(_)
            | IntrinsicId::FloatOp(_)
            | IntrinsicId::ThreeWayCompare
            | IntrinsicId::ExactDiv
            | IntrinsicId::CarryingMulAdd => true,
            IntrinsicId::ReadViaCopy | IntrinsicId::VolatileLoad => {
                args.len() == 1 && derived_ptrs.contains(&args[0])
            }
            IntrinsicId::WriteViaMove
            | IntrinsicId::VolatileStore
            | IntrinsicId::NontemporalStore
            | IntrinsicId::AtomicStore
            | IntrinsicId::AtomicRmw(_) => {
                args.len() >= 2
                    && derived_ptrs.contains(&args[0])
                    && !args[1..].iter().any(|a| derived_ptrs.contains(a))
            }
            IntrinsicId::AtomicLoad => {
                !args.is_empty()
                    && derived_ptrs.contains(&args[0])
                    && !args[1..].iter().any(|a| derived_ptrs.contains(a))
            }
            IntrinsicId::AtomicCmpXchg { .. } => {
                args.len() >= 3
                    && derived_ptrs.contains(&args[0])
                    && !args[1..].iter().any(|a| derived_ptrs.contains(a))
            }
            IntrinsicId::TypedSwapNonOverlapping
            | IntrinsicId::Copy
            | IntrinsicId::CopyNonOverlapping
            | IntrinsicId::WriteBytes
            | IntrinsicId::VolatileMemOp
            | IntrinsicId::PtrOffsetFrom
            | IntrinsicId::PtrOffsetFromUnsigned
            | IntrinsicId::SubPtr
            | IntrinsicId::Transmute
            | IntrinsicId::TransmuteUnchecked
            | IntrinsicId::PtrGuaranteedCmp
            | IntrinsicId::PtrMetadata
            | IntrinsicId::PtrMask
            | IntrinsicId::AggregateRawPtr
            | IntrinsicId::SliceGetUnchecked
            | IntrinsicId::AtomicFence
            | IntrinsicId::AtomicSingleThreadFence
            | IntrinsicId::AtomicOther
            | IntrinsicId::CallerLocation
            | IntrinsicId::Breakpoint
            | IntrinsicId::AssertInhabited
            | IntrinsicId::AssertZeroValid
            | IntrinsicId::AssertMemUninitializedValid
            | IntrinsicId::Forget
            | IntrinsicId::CatchUnwind
            | IntrinsicId::ConstEvalSelect
            | IntrinsicId::Abort
            | IntrinsicId::Unreachable
            | IntrinsicId::VtableSize
            | IntrinsicId::VtableAlign
            | IntrinsicId::ArithOffset
            | IntrinsicId::Offset
            | IntrinsicId::CompareBytes
            | IntrinsicId::RawEq
            | IntrinsicId::Unknown => false,
        },
        OpKind::SetField { .. }
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellStore { .. }
        | OpKind::Call { .. }
        | OpKind::Host { .. }
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_) => false,
    }
}

enum DirectSlotOpStep {
    Escapes,
    Forward(ValueId),
    Access,
    NoOp,
}

fn step_direct_slot_raw_ptr_op(
    op: &Op,
    p: ValueId,
    table: &TypeTable,
    interns: &Interns,
) -> DirectSlotOpStep {
    match &op.kind {
        OpKind::Copy(u) | OpKind::Move(u) => {
            if *u == p {
                op.result
                    .map_or(DirectSlotOpStep::Escapes, DirectSlotOpStep::Forward)
            } else {
                DirectSlotOpStep::Escapes
            }
        }
        OpKind::Deref(ptr) => {
            if *ptr == p {
                DirectSlotOpStep::Access
            } else {
                DirectSlotOpStep::Escapes
            }
        }
        OpKind::StoreThrough { ptr, v } => {
            if *ptr == p && *v != p {
                DirectSlotOpStep::Access
            } else {
                DirectSlotOpStep::Escapes
            }
        }
        OpKind::Drop { glue, .. } => {
            if matches!(glue, DropGlue::None) {
                DirectSlotOpStep::NoOp
            } else {
                DirectSlotOpStep::Escapes
            }
        }
        OpKind::RawView { root, path, .. } | OpKind::BorrowView { root, path, .. } => {
            if !matches!(root, Root::Value(rv) if *rv == p)
                || path.first() != Some(&Proj::Deref)
                || path_uses_value(path, p)
            {
                return DirectSlotOpStep::Escapes;
            }
            if matches!(path.as_slice(), [Proj::Deref]) {
                op.result
                    .map_or(DirectSlotOpStep::Escapes, DirectSlotOpStep::Forward)
            } else if path[1..].iter().any(|pr| matches!(pr, Proj::Deref)) {
                // First `Deref` loads the inner pointer stored in the direct field; the
                // subsequent `Deref` targets the inner allocation, not this slot.
                DirectSlotOpStep::Access
            } else {
                DirectSlotOpStep::Escapes
            }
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
                return DirectSlotOpStep::Escapes;
            }
            op.result
                .map_or(DirectSlotOpStep::Escapes, DirectSlotOpStep::Forward)
        }
        OpKind::Intrinsic { name, args, .. } => {
            if is_in_place_direct_slot_intrinsic(interns, *name, args, p) {
                DirectSlotOpStep::Access
            } else {
                DirectSlotOpStep::Escapes
            }
        }
        // Fail closed: any other use disqualifies in-place-only classification.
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
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Call { .. }
        | OpKind::Host { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => DirectSlotOpStep::Escapes,
    }
}

/// Classifies transitive uses of `seed` (a raw pointer `*const/*mut F` to a direct field slot).
/// When `same_block_origin` is `Some((block, raw_op_idx))`, also proves whether all transitive
/// uses remain in `block` strictly after `raw_op_idx` with zero intervening container writes.
pub(super) fn classify_raw_field_ptr_uses(
    uses: &FnRefUses<'_>,
    table: &TypeTable,
    interns: &Interns,
    seed: ValueId,
    same_block_origin: Option<(&RBlock, usize)>,
) -> RawFieldPtrUseKind {
    let mut seen: HashSet<ValueId> = HashSet::new();
    let mut queue = vec![seed];
    let mut access_uses = 0u32;
    let mut same_block_ok = same_block_origin.is_some();
    let mut max_use_idx = same_block_origin.map_or(0, |(_, idx)| idx);
    while let Some(p) = queue.pop() {
        if !seen.insert(p) {
            continue;
        }
        let Some(p_uses) = uses.val_uses.get(p.0 as usize) else {
            return RawFieldPtrUseKind::Escapes;
        };
        for &use_site in p_uses {
            match use_site {
                FieldRefUse::EdgeArg(param) => {
                    same_block_ok = false;
                    queue.push(param);
                }
                FieldRefUse::Return | FieldRefUse::Escape => return RawFieldPtrUseKind::Escapes,
                FieldRefUse::Op(op) => {
                    if same_block_ok {
                        if let Some((block, raw_idx)) = same_block_origin {
                            match block.all_ops().position(|bo| std::ptr::eq(bo, op)) {
                                Some(pos) if pos > raw_idx => {
                                    if pos > max_use_idx {
                                        max_use_idx = pos;
                                    }
                                }
                                _ => same_block_ok = false,
                            }
                        }
                    }
                    match step_direct_slot_raw_ptr_op(op, p, table, interns) {
                        DirectSlotOpStep::Escapes => return RawFieldPtrUseKind::Escapes,
                        DirectSlotOpStep::Forward(next) => queue.push(next),
                        DirectSlotOpStep::Access => access_uses += 1,
                        DirectSlotOpStep::NoOp => {}
                    }
                }
            }
        }
    }
    if access_uses == 0 {
        return RawFieldPtrUseKind::Escapes;
    }
    if same_block_ok {
        if let Some((block, raw_idx)) = same_block_origin {
            if max_use_idx > raw_idx
                && block
                    .all_ops()
                    .enumerate()
                    .skip(raw_idx + 1)
                    .take(max_use_idx - raw_idx - 1)
                    .all(|(_, mid_op)| intervening_op_preserves_containers(mid_op, interns, &seen))
            {
                return RawFieldPtrUseKind::SameBlockInPlace;
            }
        }
    }
    RawFieldPtrUseKind::InPlaceOnly
}

/// Classifies a same-block `RawView` result `seed` whose pointee may be direct or indirect (e.g.
/// `UnsafeCell::raw_get(&raw const self.value)` inside `RefCell::try_borrow` / `try_borrow_mut`
/// or `BorrowFlagCell::get` / `set`). Succeeds with `SameBlockSafeReborrow(reborrows)` iff every
/// transitive use of the raw pointer stays in `block` strictly after `raw_op_idx` with zero
/// intervening container mutations, never changes the peeled pointee, and consumes the raw pointer
/// exclusively via `BorrowView([Proj::Deref])` (forming a safe `&T` / `&mut T`) or `Deref` /
/// `StoreThrough`, with at least one `BorrowView([Proj::Deref])`.
pub(super) fn classify_same_block_raw_to_ref_view(
    uses: &FnRefUses<'_>,
    table: &TypeTable,
    interns: &Interns,
    seed: ValueId,
    block: &RBlock,
    raw_op_idx: usize,
) -> Option<Vec<ValueId>> {
    let mut seen: HashSet<ValueId> = HashSet::new();
    let mut queue = vec![seed];
    let mut reborrows: Vec<ValueId> = Vec::new();
    let mut max_use_idx = raw_op_idx;

    while let Some(p) = queue.pop() {
        if !seen.insert(p) {
            continue;
        }
        let p_uses = uses.val_uses.get(p.0 as usize)?;
        for &use_site in p_uses {
            let FieldRefUse::Op(op) = use_site else {
                return None;
            };
            let pos = block.all_ops().position(|bo| std::ptr::eq(bo, op))?;
            if pos <= raw_op_idx {
                return None;
            }
            if pos > max_use_idx {
                max_use_idx = pos;
            }
            match &op.kind {
                OpKind::Copy(u) | OpKind::Move(u) if *u == p => {
                    queue.push(op.result?);
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Cast {
                    kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::PointerCoercion,
                    v: u,
                    from,
                    to,
                } if *u == p
                    && !target_is_dynamic(table, *to)
                    && matches!(
                        (
                            value::pointee_of(table, *from),
                            value::pointee_of(table, *to),
                        ),
                        (Some(fp), Some(tp))
                            if table.peeled(fp) == table.peeled(tp)
                                && !table.crosses_transparent_union(fp)
                                && !table.crosses_transparent_union(tp)
                    ) =>
                {
                    queue.push(op.result?);
                }
                OpKind::BorrowView { root, path, .. }
                    if matches!(root, Root::Value(rv) if *rv == p)
                        && matches!(path.as_slice(), [Proj::Deref]) =>
                {
                    reborrows.push(op.result?);
                }
                OpKind::Deref(ptr) if *ptr == p => {}
                OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => {}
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
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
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
    }

    if reborrows.is_empty() || max_use_idx <= raw_op_idx {
        return None;
    }
    let clean_intervening = block
        .all_ops()
        .enumerate()
        .skip(raw_op_idx + 1)
        .take(max_use_idx - raw_op_idx - 1)
        .all(|(_, mid_op)| intervening_op_preserves_containers(mid_op, interns, &seen));
    clean_intervening.then_some(reborrows)
}

/// Returns `true` iff `seed` (a raw pointer `*const/*mut F` to a direct field slot) has at least
/// one in-place single-slot access use and NEVER escapes into any address/identity observation,
/// call, return, or pointee-changing cast.
pub(super) fn raw_field_ptr_only_in_place_access(
    uses: &FnRefUses<'_>,
    table: &TypeTable,
    interns: &Interns,
    seed: ValueId,
) -> bool {
    matches!(
        classify_raw_field_ptr_uses(uses, table, interns, seed, None),
        RawFieldPtrUseKind::InPlaceOnly | RawFieldPtrUseKind::SameBlockInPlace
    )
}

/// Returns `true` when `val` is a reference to the built-in `Global` allocator (`&Global` or
/// `&&Global`, or a field borrow from a `Box`/`Vec`/`Rc`/`Arc`/`BTreeMap` carrying
/// `AllocatorIdentity::Global`), failing closed on any custom allocator.
fn is_global_allocator_ref(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    val_defs: &[Option<&OpKind>],
    mut val: ValueId,
) -> bool {
    let Some(mut ty) = func.ty(val) else {
        return false;
    };
    for _ in 0..2 {
        let peeled = table.peeled(ty);
        if let Some(TypeKind::Reference { pointee, .. }) = table.get(peeled).map(|d| &d.kind) {
            ty = *pointee;
        } else {
            break;
        }
    }
    let alloc_peeled = table.peeled(ty);
    if !table.is_zst(alloc_peeled) {
        return false;
    }
    if let Some(desc) = table.get(alloc_peeled) {
        if matches!(
            desc.name.and_then(|s| interns.str(s)),
            Some("alloc::alloc::Global" | "std::alloc::Global")
        ) {
            return true;
        }
    }
    for _ in 0..8 {
        let Some(def) = val_defs.get(val.0 as usize).copied().flatten() else {
            return false;
        };
        match def {
            OpKind::Copy(inner) | OpKind::Move(inner) => val = *inner,
            OpKind::BorrowView { root, path, .. } => {
                if let Root::Value(base) = root {
                    if matches!(path.as_slice(), [Proj::Deref]) {
                        val = *base;
                        continue;
                    }
                }
                let mut cur = match root {
                    Root::Cell(c) => match func.cells.get(*c) {
                        Some(cell) => cell.ty,
                        None => return false,
                    },
                    Root::Value(v) => match func.ty(*v) {
                        Some(t) => t,
                        None => return false,
                    },
                };
                let mut container_is_global = false;
                for proj in path {
                    match proj {
                        Proj::Deref => {
                            let Some(pt) = value::pointee_of(table, cur) else {
                                return false;
                            };
                            cur = pt;
                        }
                        Proj::Field { ty: field_ty, .. } => {
                            // Check `cur` before peeling transparent wrappers: `Box<T, Global>`
                            // peels to `*const T` because `Global` is a ZST, which would erase its
                            // `StructCandidate::Box(Global)` allocator identity.
                            container_is_global = table
                                .get(cur)
                                .or_else(|| table.get(table.peeled(cur)))
                                .is_some_and(|d| d.allocator() == AllocatorIdentity::Global);
                            cur = *field_ty;
                        }
                        Proj::Downcast { .. }
                        | Proj::Index(_)
                        | Proj::ConstantIndex { .. }
                        | Proj::Subslice { .. } => {
                            container_is_global = false;
                        }
                    }
                }
                return container_is_global;
            }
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
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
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
            | OpKind::VtableEq { .. } => return false,
        }
    }
    false
}

fn step_raw_dyn_dealloc_op(
    op: &Op,
    v: ValueId,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    val_defs: &[Option<&OpKind>],
) -> DirectSlotOpStep {
    let is_thin_raw = |ty: TypeId| {
        !target_is_dynamic(table, ty)
            && value::is_raw(table, ty)
            && value::pointee_of(table, ty).is_some()
    };
    match &op.kind {
        OpKind::Copy(u) | OpKind::Move(u) => {
            if *u == v {
                op.result
                    .map_or(DirectSlotOpStep::Escapes, DirectSlotOpStep::Forward)
            } else {
                DirectSlotOpStep::Escapes
            }
        }
        OpKind::Drop { glue, .. } => {
            if matches!(glue, DropGlue::None) {
                DirectSlotOpStep::NoOp
            } else {
                DirectSlotOpStep::Escapes
            }
        }
        OpKind::Cast { kind, v: u, to, .. } => {
            if *u == v
                && matches!(
                    kind,
                    CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::Subtype
                )
                && is_thin_raw(*to)
            {
                op.result
                    .map_or(DirectSlotOpStep::Escapes, DirectSlotOpStep::Forward)
            } else {
                DirectSlotOpStep::Escapes
            }
        }
        OpKind::Aggregate { ty, fields, .. } => {
            let non_zst_count = fields
                .iter()
                .filter(|&&f| !func.ty(f).is_some_and(|ft| table.is_zst(ft)))
                .count();
            if non_zst_count == 1 && is_thin_raw(*ty) {
                op.result
                    .map_or(DirectSlotOpStep::Escapes, DirectSlotOpStep::Forward)
            } else {
                DirectSlotOpStep::Escapes
            }
        }
        OpKind::Field { base, .. } => {
            if *base == v {
                op.result
                    .filter(|&r| func.ty(r).is_some_and(is_thin_raw))
                    .map_or(DirectSlotOpStep::Escapes, DirectSlotOpStep::Forward)
            } else {
                DirectSlotOpStep::Escapes
            }
        }
        OpKind::Call { semantic, args, .. } => {
            if matches!(
                semantic,
                CallSemantic::Standard(
                    StandardOperation::TypedDealloc | StandardOperation::TypedDeallocRaw
                )
            ) && args.first() == Some(&v)
                && !args[1..].contains(&v)
            {
                return DirectSlotOpStep::Access;
            }
            if matches!(
                semantic,
                CallSemantic::Standard(StandardOperation::ManagedDealloc)
            ) && args.len() >= 2
                && args[1] == v
                && args[0] != v
                && !args[2..].contains(&v)
                && is_global_allocator_ref(func, table, interns, val_defs, args[0])
            {
                return DirectSlotOpStep::Access;
            }
            DirectSlotOpStep::Escapes
        }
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
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => DirectSlotOpStep::Escapes,
    }
}

/// Returns `true` iff `seed` (the thin raw pointer produced by `*const/mut dyn Trait -> *const/mut u8`)
/// flows exclusively into built-in `Global` deallocation (`TypedDealloc`, `TypedDeallocRaw`, or
/// `<Global as ManagedDealloc>::deallocate_managed`) without escaping, exposing provenance,
/// reading/writing memory, or passing to any other callee.
pub(super) fn raw_dyn_cast_only_global_dealloc(
    func: &Func,
    uses: &FnRefUses<'_>,
    table: &TypeTable,
    interns: &Interns,
    val_defs: &[Option<&OpKind>],
    seed: ValueId,
) -> bool {
    let mut seen: HashSet<ValueId> = HashSet::new();
    let mut queue = vec![seed];
    let mut dealloc_uses = 0u32;
    while let Some(v) = queue.pop() {
        if !seen.insert(v) {
            continue;
        }
        let Some(v_uses) = uses.val_uses.get(v.0 as usize) else {
            return false;
        };
        for &use_site in v_uses {
            match use_site {
                FieldRefUse::EdgeArg(param) => queue.push(param),
                FieldRefUse::Return | FieldRefUse::Escape => return false,
                FieldRefUse::Op(op) => {
                    match step_raw_dyn_dealloc_op(op, v, func, table, interns, val_defs) {
                        DirectSlotOpStep::Escapes => return false,
                        DirectSlotOpStep::Forward(next) => queue.push(next),
                        DirectSlotOpStep::Access => dealloc_uses += 1,
                        DirectSlotOpStep::NoOp => {}
                    }
                }
            }
        }
    }
    dealloc_uses > 0
}

/// Returns `true` when `ty` is `alloc::vec::into_iter::IntoIter<T, A>` (pinned structurally by its
/// `buf`/`cap`/`end`/`pos|ptr` fields AND crate identity matching a `Vec<_, Global>` in `table`)
/// and `field` selects its backing buffer pointer `buf`.
fn is_vec_into_iter_buf_field(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    field_idx: u32,
) -> bool {
    let peeled = table.peeled(ty);
    let Some(TypeKind::Adt {
        def,
        kind: AdtKind::Struct { name, fields, .. },
        ..
    }) = table.get(peeled).map(|d| &d.kind)
    else {
        return false;
    };
    if interns.str(*name) != Some("IntoIter") {
        return false;
    }
    let mut buf_idx = None;
    let mut has_cap = false;
    let mut has_cursor = false;
    let mut has_end = false;
    for (idx, f) in fields.iter().enumerate() {
        let FieldKey::Name(sym) = f.key else {
            continue;
        };
        match interns.str(sym) {
            Some("buf") => buf_idx = Some(idx as u32),
            Some("cap") => has_cap = true,
            Some("pos" | "ptr") => has_cursor = true,
            Some("end") => has_end = true,
            _ => {}
        }
    }
    if buf_idx != Some(field_idx) || !has_cap || !has_cursor || !has_end {
        return false;
    }
    // Pin `def.crate_id` against a `Vec<_, Global>` descriptor in the same `TypeTable` so no
    // user-defined struct named `IntoIter` in another crate can match.
    table.iter().any(|desc| {
        matches!(
            &desc.kind,
            TypeKind::Adt {
                def: vdef,
                kind: AdtKind::Struct { meta, .. },
                ..
            } if vdef.crate_id == def.crate_id
                && meta.candidate == StructCandidate::Vec(HeapAllocator::Global)
        )
    })
}

/// Returns `true` when a raw pointer `v` used as the base of `BinaryOp::Offset` is locally proven
/// to originate from a slice, array, `Vec`, `slice::Iter`/`IterMut`, or `Vec::IntoIter` backing
/// buffer (never from `&T -> *const T` single-object boxing). Any `SliceView` or
/// `array::from_ref` that could wrap a single `&T` already marks `T` in `needs_weakmap_box` at its
/// own site.
pub(super) fn is_known_buffer_elem_ptr(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    val_defs: &[Option<&OpKind>],
    mut v: ValueId,
) -> bool {
    let mut seen: HashSet<ValueId> = HashSet::new();
    for _ in 0..12 {
        if !seen.insert(v) {
            return false;
        }
        let Some(def) = val_defs.get(v.0 as usize).copied().flatten() else {
            return false;
        };
        match def {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                ..
            } => v = *l,
            OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Transmute
                    | CastKind::Subtype,
                v: src,
                from,
                to,
            } => {
                let (Some(fp), Some(tp)) = (
                    value::pointee_of(table, *from),
                    value::pointee_of(table, *to),
                ) else {
                    return false;
                };
                if !value::is_raw(table, *from) || !value::is_raw(table, *to) {
                    return false;
                }
                let fp_p = table.peeled(fp);
                let tp_p = table.peeled(tp);
                if matches!(
                    value::kind(table, fp_p),
                    Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. })
                        if table.peeled(*elem) == tp_p
                ) {
                    return true;
                }
                if fp_p == tp_p {
                    v = *src;
                } else {
                    return false;
                }
            }
            OpKind::Call { semantic, .. } => {
                return matches!(
                    semantic,
                    CallSemantic::Standard(
                        StandardOperation::NativeVecAsPtr
                            | StandardOperation::NativeVecAsMutPtr
                            | StandardOperation::VecAsSlice
                            | StandardOperation::VecAsMutSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::NativeVecAsMutSlice
                    )
                );
            }
            OpKind::RawView {
                root: Root::Value(base),
                path,
                ..
            } => {
                if matches!(
                    path.as_slice(),
                    [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                ) {
                    return true;
                }
                if matches!(path.as_slice(), [Proj::Deref])
                    && func
                        .ty(*base)
                        .and_then(|t| value::pointee_of(table, t))
                        .is_some_and(|pt| {
                            matches!(
                                value::kind(table, table.peeled(pt)),
                                Some(TypeKind::Slice(_) | TypeKind::Array { .. })
                            )
                        })
                {
                    return true;
                }
                return false;
            }
            OpKind::Field { base, field, .. } => {
                if let Some(base_ty) = func.ty(*base) {
                    let base_peeled = table.peeled(base_ty);
                    if table.get(base_peeled).is_some_and(|d| {
                        matches!(
                            d.iterator(),
                            IteratorIdentity::Slice | IteratorIdentity::SliceMut
                        )
                    }) {
                        return true;
                    }
                    if is_vec_into_iter_buf_field(table, interns, base_peeled, *field) {
                        return true;
                    }
                }
                if let Some(OpKind::Aggregate { fields, .. }) =
                    val_defs.get(base.0 as usize).copied().flatten()
                {
                    if let Some(&src) = fields.get(*field as usize) {
                        v = src;
                        continue;
                    }
                }
                return false;
            }
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView {
                root: Root::Cell(_),
                ..
            }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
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
            | OpKind::VtableEq { .. } => return false,
        }
    }
    false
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
                                raw_field_ptr_only_in_place_access(uses, table, interns, r)
                            })
                        {
                            return false;
                        }
                        // In-place single-slot read/write/swap/atomic access on a direct field
                        // slot never queries `_boxes` or observes pointer identity.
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
                                    raw_field_ptr_only_in_place_access(uses, table, interns, r)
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
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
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
pub(super) fn field_ref_stays_safe(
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

pub(in crate::analysis::heap) fn canonicalize_field_ref_deps(
    deps: BTreeSet<FieldRefCallDep>,
) -> Vec<FieldRefCallDep> {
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

pub(super) fn extract_field_ref_deps(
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
pub(in crate::analysis::heap) fn extract_func_field_ref_param_summaries(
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
pub(in crate::analysis::heap) fn solve_safe_field_ref_params_from_summaries<'a>(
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
pub(in crate::analysis::heap) fn apply_pending_field_slot_borrows(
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
pub(in crate::analysis::heap) fn compute_safe_field_ref_params(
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

    let cand_idx: HashMap<&str, usize> = candidates
        .iter()
        .enumerate()
        .map(|(i, &(name, ..))| (name.as_str(), i))
        .collect();
    let cand_idx_ref = &cand_idx;
    type BuiltFieldRefFn<'a> = (
        &'a JsName,
        &'a Func,
        &'a Interns,
        ParamMask<PreAbiParam>,
        FnRefUses<'a>,
        Vec<usize>,
    );
    let built: Vec<BuiltFieldRefFn<'_>> =
        crate::par::map(&candidates, |&(name, func, interns, init_mask)| {
            let uses = FnRefUses::build(func);
            let mut callees = Vec::new();
            for block in &func.blocks {
                for op in block.all_ops() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic: CallSemantic::Ordinary,
                        ..
                    } = &op.kind
                    {
                        if let Some(&callee_i) =
                            interns.str(*link_name).and_then(|s| cand_idx_ref.get(s))
                        {
                            callees.push(callee_i);
                        }
                    }
                }
            }
            callees.sort_unstable();
            callees.dedup();
            (name, func, interns, init_mask, uses, callees)
        });

    let mut summary = SafeFieldRefParams::default();
    let mut fns: Vec<(&JsName, &Func, &Interns, FnRefUses<'_>)> = Vec::with_capacity(built.len());
    let mut callers_of: Vec<Vec<usize>> = vec![Vec::new(); built.len()];
    for (caller_idx, (name, func, interns, init_mask, uses, callees)) in
        built.into_iter().enumerate()
    {
        summary.no_raw_no_ret.insert(name.clone(), init_mask);
        summary.no_raw_may_ret.insert(name.clone(), init_mask);
        fns.push((name, func, interns, uses));
        for callee_idx in callees {
            callers_of[callee_idx].push(caller_idx);
        }
    }

    let mut dirty: Vec<usize> = (0..fns.len()).collect();
    let mut next_dirty_mark: Vec<bool> = vec![false; fns.len()];
    while !dirty.is_empty() {
        let updates: Vec<(usize, ParamMask<PreAbiParam>, ParamMask<PreAbiParam>)> = {
            let summary_ref = &summary;
            let fns_ref = &fns;
            let eval_one =
                |idx: usize| -> Option<(usize, ParamMask<PreAbiParam>, ParamMask<PreAbiParam>)> {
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
                        return None;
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
                    (next_no_ret != cur_no_ret || next_may_ret != cur_may_ret).then_some((
                        idx,
                        next_no_ret,
                        next_may_ret,
                    ))
                };
            if dirty.len() >= 16 && crate::par::num_threads() > 1 {
                let n_chunks = (crate::par::num_threads() * 4).clamp(1, dirty.len());
                let chunk_size = dirty.len().div_ceil(n_chunks);
                let chunks: Vec<&[usize]> = dirty.chunks(chunk_size).collect();
                crate::par::map(&chunks, |chunk| {
                    chunk
                        .iter()
                        .filter_map(|&idx| eval_one(idx))
                        .collect::<Vec<_>>()
                })
                .into_iter()
                .flatten()
                .collect()
            } else {
                dirty.iter().filter_map(|&idx| eval_one(idx)).collect()
            }
        };
        if updates.is_empty() {
            break;
        }
        let mut next_dirty = Vec::new();
        for (idx, next_no_ret, next_may_ret) in updates {
            let name = fns[idx].0;
            summary.no_raw_no_ret.insert(name.clone(), next_no_ret);
            summary.no_raw_may_ret.insert(name.clone(), next_may_ret);
            for &caller_idx in &callers_of[idx] {
                if !next_dirty_mark[caller_idx] {
                    next_dirty_mark[caller_idx] = true;
                    next_dirty.push(caller_idx);
                }
            }
        }
        next_dirty.sort_unstable();
        for &idx in &next_dirty {
            next_dirty_mark[idx] = false;
        }
        dirty = next_dirty;
    }

    summary.no_raw_no_ret.retain(|_, mask| !mask.is_empty());
    summary.no_raw_may_ret.retain(|_, mask| !mask.is_empty());
    summary
}
