//! Type-shape, cast-compatibility, cell-use, and `core::fmt::rt::ArgumentType::Placeholder` helpers.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    CastKind, ConstTree, DefinitionId, DirectItemRef, DropGlue, GlobalReference,
};
use mires_object::jir::types::{
    AdtKind, FieldKey, IntWidth, RepresentationCandidate, TypeId, TypeKind, TypeTable, TypeWalk,
};

use crate::item::JsName;
use crate::lower::js::value;

use crate::analysis::heap::boxes::{target_is_dynamic, FieldRefUse, FnRefUses};

/// Whether `ty` (after peeling transparent wrappers) is a reference or raw pointer.
#[inline]
pub(crate) fn is_ref_or_raw_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
    )
}

/// Whether a by-value `ty` may transitively contain a reference, raw pointer, function pointer,
/// or opaque type (failing closed on missing descriptors or opaque ADTs).
pub(crate) fn ty_may_contain_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let mut found = false;
    table.visit_types(ty, TypeWalk::ByValue, &mut |cur| {
        if found {
            return;
        }
        match table.get(cur).map(|d| &d.kind) {
            Some(
                TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::FnDef { .. },
            ) => {}
            Some(
                TypeKind::Tuple(_)
                | TypeKind::Array { .. }
                | TypeKind::Slice(_)
                | TypeKind::Pattern(_)
                | TypeKind::Closure { .. }
                | TypeKind::Coroutine(_)
                | TypeKind::CoroutineClosure { .. },
            ) => {}
            Some(TypeKind::Adt { kind, .. }) => {
                if matches!(kind, mires_object::jir::types::AdtKind::Opaque) {
                    found = true;
                }
            }
            Some(
                TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Opaque
                | TypeKind::Foreign(_),
            )
            | None => {
                found = true;
            }
        }
    });
    found
}

/// Whether `from -> to` is an array-reference/pointer to slice-reference/pointer unsizing
/// coercion preserving rawness and element type `T`.
pub(crate) fn is_array_to_slice_coercion(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let (Some(fp), Some(tp)) = (
        value::pointee_of(table, table.peeled(from)),
        value::pointee_of(table, table.peeled(to)),
    ) else {
        return false;
    };
    matches!(
        (
            value::kind(table, table.peeled(fp)),
            value::kind(table, table.peeled(tp)),
        ),
        (
            Some(TypeKind::Array { element: fe, .. }),
            Some(TypeKind::Slice(te)),
        ) if same_repr_pointee(table, *fe, *te)
    )
}

/// Unwraps a single-non-ZST-field union wrapper (e.g. `core::mem::MaybeUninit<T>`), returning
/// the peeled type of that unique payload field.
fn single_payload_union_field(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let TypeKind::Adt {
        kind: AdtKind::Union { fields, .. },
        ..
    } = value::kind(table, peeled)?
    else {
        return None;
    };
    let mut payload: Option<TypeId> = None;
    for f in fields {
        if table.is_zst(f.ty) {
            continue;
        }
        if payload.is_some() {
            return None;
        }
        payload = Some(table.peeled(f.ty));
    }
    payload
}

/// Peels zero-offset single-non-ZST-field `AdtKind::Struct` wrappers (`UnsafeCell<T>`,
/// `AtomicUsize`, `Cell<T>`, `ManuallyDrop<T>`) when their layout size matches the wrapped field
/// and they carry no unsized tail.
pub(crate) fn peel_single_field_struct(table: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..8 {
        ty = table.peeled(ty);
        if table.unsized_tail(ty).is_some() {
            break;
        }
        let Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) = value::kind(table, ty)
        else {
            break;
        };
        let Some(total_size) = value::size_of(table, ty) else {
            break;
        };
        let mut payload = None;
        let mut valid = true;
        for f in fields {
            if table.is_zst(f.ty) {
                continue;
            }
            if payload.is_some() || f.offset != 0 || value::size_of(table, f.ty) != Some(total_size)
            {
                valid = false;
                break;
            }
            payload = Some(table.peeled(f.ty));
        }
        if !valid {
            break;
        }
        let Some(next) = payload else {
            break;
        };
        if next == ty {
            break;
        }
        ty = next;
    }
    ty
}

/// Whether `a` and `b` are representationally identical pointees for address-free pointer casts:
/// same peeled type, `str <-> [u8]`, single-payload union wrapper (`MaybeUninit<T> <-> T`),
/// single-field offset-0 struct wrapper (`UnsafeCell<T> <-> T`, `AtomicUsize <-> usize`), or
/// slices/same-length arrays of such pointees.
pub(crate) fn same_repr_pointee(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    let ap = table.peeled(a);
    let bp = table.peeled(b);
    if ap == bp {
        return true;
    }
    if single_payload_union_field(table, ap) == Some(bp)
        || single_payload_union_field(table, bp) == Some(ap)
    {
        return true;
    }
    if peel_single_field_struct(table, ap) == peel_single_field_struct(table, bp) {
        return true;
    }
    match (value::kind(table, ap), value::kind(table, bp)) {
        (Some(TypeKind::Str), Some(TypeKind::Slice(e)))
        | (Some(TypeKind::Slice(e)), Some(TypeKind::Str)) => matches!(
            value::kind(table, table.peeled(*e)),
            Some(TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            })
        ),
        (Some(TypeKind::Slice(ea)), Some(TypeKind::Slice(eb))) => {
            same_repr_pointee(table, *ea, *eb)
        }
        (
            Some(TypeKind::Array {
                element: ea,
                length: la,
            }),
            Some(TypeKind::Array {
                element: eb,
                length: lb,
            }),
        ) if la == lb => same_repr_pointee(table, *ea, *eb),
        _ => false,
    }
}

/// Whether a pointer/ref `PtrToPtr`, `PointerCoercion`, or `Transmute` cast `from -> to` is
/// address-free without touching `_boxes` (same-rawness same-repr casts, direct non-indirect
/// ref<->raw identity casts such as `&mut isize -> *mut isize` in `mem::replace`, direct 1-step
/// `&UnsafeCell<T> -> *mut T` field-peel casts, and raw-only array/slice/str element decays).
pub(crate) fn is_addr_free_same_raw_ptr_cast(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let from_p = table.peeled(from);
    let to_p = table.peeled(to);
    if !is_ref_or_raw_ptr(table, from_p)
        || !is_ref_or_raw_ptr(table, to_p)
        || target_is_dynamic(table, to_p)
    {
        return false;
    }
    let (Some(fp), Some(tp)) = (
        value::pointee_of(table, from_p),
        value::pointee_of(table, to_p),
    ) else {
        return false;
    };
    let from_raw = value::is_raw(table, from_p);
    let to_raw = value::is_raw(table, to_p);
    if from_raw != to_raw {
        let fp_p = table.peeled(fp);
        let tp_p = table.peeled(tp);
        if !table.is_indirect(fp_p)
            && !table.is_indirect(tp_p)
            && table.unsized_tail(fp_p).is_none()
            && table.unsized_tail(tp_p).is_none()
            && same_repr_pointee(table, fp_p, tp_p)
        {
            return true;
        }
        // Direct 1-step `&UnsafeCell<T> -> *const/mut T` peels into `{ $b: uc, $o: "value" }`.
        if !from_raw
            && to_raw
            && fp_p != tp_p
            && peel_single_field_struct(table, fp_p) == peel_single_field_struct(table, tp_p)
        {
            return true;
        }
        return false;
    }
    if same_repr_pointee(table, fp, tp) {
        return true;
    }
    if from_raw {
        let fp_p = table.peeled(fp);
        let tp_p = table.peeled(tp);
        match value::kind(table, fp_p) {
            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                return same_repr_pointee(table, *element, tp);
            }
            Some(TypeKind::Str) => {
                return matches!(
                    value::kind(table, tp_p),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W8,
                    })
                );
            }
            _ => {}
        }
    }
    false
}

/// Recognizes the first step of `UnsafeCell::get` (`&S -> *const/mut S`) where `S` is a
/// single-non-ZST-field offset-0 struct of matching size (`peel_single_field_struct(S) != S`).
/// Sound ONLY when every use of the cast result immediately peels `*const/mut S -> *const/mut T`
/// (`T != S`, matching peeled inner type) without ever dereferencing, storing through, or
/// exposing `*const/mut S` itself.
pub(crate) fn single_field_ref_to_raw_wrapper(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<TypeId> {
    let from_p = table.peeled(from);
    let to_p = table.peeled(to);
    if !is_ref_or_raw_ptr(table, from_p)
        || !is_ref_or_raw_ptr(table, to_p)
        || target_is_dynamic(table, to_p)
        || value::is_raw(table, from_p)
        || !value::is_raw(table, to_p)
    {
        return None;
    }
    let fp = table.peeled(value::pointee_of(table, from_p)?);
    let tp = table.peeled(value::pointee_of(table, to_p)?);
    if fp == tp && peel_single_field_struct(table, fp) != fp {
        Some(fp)
    } else {
        None
    }
}

/// Computes the resulting type of projecting `path` from `root` (used to audit `OpKind::Drop`
/// targets on `WrappedInAgg` / `RefToWrappedAgg`). Returns `None` on any unknown projection.
pub(crate) fn projected_place_ty(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
) -> Option<TypeId> {
    let mut cur = func.root_ty(root)?;
    for proj in path {
        match proj {
            Proj::Deref => {
                cur = value::pointee_of(table, table.peeled(cur))?;
            }
            Proj::Field { ty, .. } => {
                cur = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                cur = match value::kind(table, table.peeled(cur)) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
        }
    }
    Some(cur)
}

/// Whether `ty` is an owned standard-library `Box<T, A>` (`RepresentationCandidate::Box`).
#[inline]
pub(super) fn is_owned_box_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(ty)
        .is_some_and(|d| d.candidate() == RepresentationCandidate::Box)
}

/// Whether `ty` is an owned standard-library heap container whose internal `NonNull`/raw pointers
/// always address a separate heap allocation rather than a borrowed caller slot.
#[inline]
pub(super) fn is_owning_heap_container_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.get(ty).is_some_and(|d| {
        matches!(
            d.candidate(),
            RepresentationCandidate::Box
                | RepresentationCandidate::Vec
                | RepresentationCandidate::String
                | RepresentationCandidate::BTreeMap
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
        )
    })
}

/// Whether a by-value `ty` may transitively hold a caller-tracked reference/pointer (stopping at
/// separate owned heap allocations for stdlib containers like `String`, `Vec<T>`, `Box<T>`,
/// `Rc<T>`, `Arc<T>`, `BTreeMap<K, V>`, `RefCell<T>`, `Mutex<T>`, `RwLock<T>` and instead
/// inspecting only their public generic type arguments).
///
/// Soundness: internal raw pointers of these owning containers only point to separate heap
/// allocations (and direct `OpKind::Aggregate` / `from_raw*` construction of these containers from
/// a tracked reference fails closed in [`aggregate_track_state`] / `CallSemantic::RawParts`).
/// Containers whose payload type arguments themselves may contain references/pointers/trait
/// objects (e.g. `Rc<&'a T>`, `Vec<&'a T>`, `Box<dyn Trait>`) still return `true` (fail closed),
/// as do all borrow guards (`Ref`, `RefMut`, `MutexGuard`, `RwLockReadGuard`, `RwLockWriteGuard`),
/// user raw-pointer structs, function pointers, and opaque/foreign types.
pub(crate) fn ty_may_contain_tracked_ref(table: &TypeTable, ty: TypeId) -> bool {
    let mut stack = vec![ty];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let Some(desc) = table.get(cur) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::FnDef { .. } => {}
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            TypeKind::Adt { kind, args, .. } => match desc.candidate() {
                RepresentationCandidate::String => {
                    stack.extend(args.iter().copied());
                }
                RepresentationCandidate::Box
                | RepresentationCandidate::Vec
                | RepresentationCandidate::BTreeMap
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
                | RepresentationCandidate::RefCell
                | RepresentationCandidate::Mutex
                | RepresentationCandidate::RwLock => {
                    if args.is_empty() {
                        return true;
                    }
                    stack.extend(args.iter().copied());
                }
                RepresentationCandidate::RefCellRef
                | RepresentationCandidate::RefCellRefMut
                | RepresentationCandidate::MutexGuard
                | RepresentationCandidate::RwLockReadGuard
                | RepresentationCandidate::RwLockWriteGuard => {
                    return true;
                }
                RepresentationCandidate::None | RepresentationCandidate::StructuralEqEnum => {
                    match kind {
                        AdtKind::Opaque => return true,
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            stack.extend(fields.iter().map(|f| f.ty));
                        }
                        AdtKind::Enum { variants, .. } => {
                            for v in variants {
                                stack.extend(v.fields.iter().map(|f| f.ty));
                            }
                        }
                    }
                }
            },
            TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Opaque
            | TypeKind::Foreign(_) => {
                return true;
            }
        }
    }
    false
}

/// Returns `Some(1u64 << field)` when `ty` (unpeeled) is a non-union, non-enum product aggregate
/// (`Struct`, `Tuple`, `Closure`, or `CoroutineClosure`, excluding stdlib owning heap containers)
/// whose fields are disjoint and `field < 64`.
#[inline]
pub(super) fn product_field_bit(table: &TypeTable, ty: TypeId, field: u32) -> Option<u64> {
    if field >= 64 || is_owning_heap_container_ty(table, ty) {
        return None;
    }
    match table.get(ty).map(|d| &d.kind) {
        Some(
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            }
            | TypeKind::Tuple(_)
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. },
        ) => Some(1u64 << field),
        _ => None,
    }
}

/// Classifies an `OpKind::Aggregate { ty, .. }` construction containing a tracked value.
/// Returns `None` for fat-pointer constructors (`RawPointer` / `Reference`), owning heap container
/// constructors (e.g. inlined `Box::from_raw`/`Rc::from_raw`/`Vec::from_raw_parts`), and other
/// opaque kinds.
#[inline]
pub(crate) fn aggregate_track_state(
    table: &TypeTable,
    ty: TypeId,
    input_state: AddrTrackState,
) -> Option<AddrTrackState> {
    if is_owning_heap_container_ty(table, ty) {
        return None;
    }
    match table.get(ty).map(|d| &d.kind) {
        Some(TypeKind::Adt { .. }) => {
            if input_state == AddrTrackState::DirectRef && is_ref_or_raw_ptr(table, ty) {
                Some(AddrTrackState::DirectRef)
            } else {
                Some(AddrTrackState::WrappedInAgg)
            }
        }
        Some(TypeKind::Tuple(_) | TypeKind::Closure { .. } | TypeKind::CoroutineClosure { .. }) => {
            Some(AddrTrackState::WrappedInAgg)
        }
        _ => None,
    }
}

/// Whether `name(args)` is `select_unpredictable(cond, a, b)` selecting `cur` as a branch value.
#[inline]
pub(crate) fn is_select_unpredictable_branch(
    interns: &Interns,
    name: mires_object::jir::interns::StrId,
    args: &[ValueId],
    cur: ValueId,
) -> bool {
    interns.str(name) == Some("select_unpredictable")
        && args.len() == 3
        && args[0] != cur
        && (args[1] == cur || args[2] == cur)
}

/// Whether `op` is a safe single-element/metadata/atomic intrinsic that never reads `_boxes` or
/// `$bo` on `cur` and never escapes `cur`.
pub(crate) fn is_addr_free_intrinsic(
    interns: &Interns,
    name: mires_object::jir::interns::StrId,
    args: &[ValueId],
    cur: ValueId,
) -> bool {
    const ATOMIC_ORDERINGS: &[&str] = &["seqcst", "acquire", "release", "acqrel", "relaxed"];
    let Some(s) = interns.str(name) else {
        return false;
    };
    if let Some(mut atomic) = s.strip_prefix("atomic_") {
        while let Some(stripped) = ATOMIC_ORDERINGS.iter().find_map(|ord| {
            atomic
                .strip_suffix(ord)
                .and_then(|rest| rest.strip_suffix('_'))
        }) {
            atomic = stripped;
        }
        return match atomic {
            "fence" | "singlethreadfence" => true,
            "load" => args.len() == 1 && args[0] == cur,
            "store" | "xchg" | "xadd" | "xsub" | "and" | "nand" | "or" | "xor" | "max" | "min"
            | "umax" | "umin" => args.len() == 2 && args[0] == cur && args[1] != cur,
            "cxchg" | "cxchgweak" => {
                args.len() == 3 && args[0] == cur && args[1] != cur && args[2] != cur
            }
            _ => false,
        };
    }
    match s {
        "typed_swap_nonoverlapping" => args.len() >= 2 && !args[2..].contains(&cur),
        "read_via_copy" | "volatile_load" | "unaligned_volatile_load" | "ptr_metadata" => {
            args.len() == 1 && args[0] == cur
        }
        "write_via_move" | "volatile_store" | "unaligned_volatile_store" | "nontemporal_store" => {
            args.len() == 2 && args[0] == cur && args[1] != cur
        }
        "write_bytes" => args.len() == 3 && args[0] == cur && args[1] != cur && args[2] != cur,
        "compare_bytes" => args.len() == 3 && args[2] != cur,
        "forget"
        | "needs_drop"
        | "discriminant_value"
        | "size_of_val"
        | "align_of_val"
        | "raw_eq"
        | "prefetch_read_data"
        | "prefetch_write_data"
        | "prefetch_read_instruction"
        | "prefetch_write_instruction" => true,
        _ => false,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AddrTrackState {
    /// Value is directly a reference/pointer into the tracked place (or an inline sub-place).
    DirectRef,
    /// Value is a by-value aggregate (`Option<&T>`, `Ref<'_, T>`, `RwLockReadGuard`, tuple)
    /// carrying a tracked ref.
    WrappedInAgg,
    /// Value is a reference/pointer whose pointee is a `WrappedInAgg` (e.g. `&mut Guard` passed
    /// to `drop_in_place` or `&Guard` passed to `Deref::deref`); loading through `*v` recovers
    /// the inner tracked `DirectRef` / `WrappedInAgg`.
    RefToWrappedAgg,
}

impl AddrTrackState {
    #[inline]
    pub(crate) const fn bit(self) -> u8 {
        match self {
            Self::DirectRef => 1,
            Self::WrappedInAgg => 2,
            Self::RefToWrappedAgg => 4,
        }
    }
}

/// Checks whether a `&S -> *const/mut S` wrapper cast result `start` (`UnsafeCell::get` step 1)
/// is used strictly by `Copy`/`Move` feeding `*const/mut S -> *const/mut T` peels (`T != S`,
/// matching peeled inner type), returning all peeled `ValueId`s on success.
pub(super) fn collect_wrapper_peel_uses(
    uses: &FnRefUses<'_>,
    table: &TypeTable,
    start: ValueId,
    wrapper_ty: TypeId,
) -> Option<Vec<ValueId>> {
    let peeled_inner = peel_single_field_struct(table, wrapper_ty);
    let mut stack = vec![start];
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        let v_uses = uses.val_uses.get(v.0 as usize)?;
        for &site in v_uses {
            match site {
                FieldRefUse::Op(op) => match &op.kind {
                    OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                        stack.push(op.result?);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: u,
                        ..
                    } if *u == v => {
                        stack.push(op.result?);
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                        v: u,
                        from,
                        to,
                    } if *u == v
                        && !target_is_dynamic(table, *to)
                        && value::is_raw(table, *from)
                        && value::is_raw(table, *to) =>
                    {
                        let tp = table.peeled(value::pointee_of(table, table.peeled(*to))?);
                        if tp == wrapper_ty {
                            stack.push(op.result?);
                        } else if peel_single_field_struct(table, tp) == peeled_inner {
                            out.push(op.result?);
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                },
                FieldRefUse::EdgeArg(_) | FieldRefUse::Return | FieldRefUse::Escape => {
                    return None;
                }
            }
        }
    }
    Some(out)
}

/// Returns `(concrete_pointee, peeled_pointee, principal_trait_def)` when `from -> to` is a
/// reference unsize coercion (`&T -> &dyn Trait`, `&mut T -> &mut dyn Trait`, or `&mut T -> &dyn Trait`)
/// with a concrete principal trait and non-dynamic, non-DST-tail concrete pointee `T`.
pub(crate) fn shared_dyn_unsize_target(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<(TypeId, TypeId, DefinitionId)> {
    let TypeKind::Reference {
        pointee: from_pt,
        mutable: from_mut,
    } = value::kind(table, table.peeled(from))?
    else {
        return None;
    };
    let TypeKind::Reference {
        pointee: to_pt,
        mutable: to_mut,
    } = value::kind(table, table.peeled(to))?
    else {
        return None;
    };
    if !*from_mut && *to_mut {
        return None;
    }
    if target_is_dynamic(table, from) || table.unsized_tail(*from_pt).is_some() {
        return None;
    }
    let TypeKind::Dynamic {
        principal: Some(principal),
        ..
    } = value::kind(table, table.peeled(*to_pt))?
    else {
        return None;
    };
    Some((*from_pt, table.peeled(*from_pt), principal.def))
}

/// True iff `ty` (after peeling transparent wrappers) is a trait-object reference
/// `&dyn Trait` or `&mut dyn Trait` with a principal trait.
pub(crate) fn is_shared_dyn_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Reference { pointee, .. }) if matches!(
            value::kind(table, table.peeled(*pointee)),
            Some(TypeKind::Dynamic { principal: Some(_), .. })
        )
    )
}

pub(crate) fn is_raw_ptr_or_non_null(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::RawPointer { .. })
    )
}

pub(super) fn is_core_fmt_placeholder(
    table: &TypeTable,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
    ty: TypeId,
    variant: u32,
) -> Option<(usize, usize)> {
    if variant != 0 {
        return None;
    }
    let TypeKind::Adt {
        def,
        kind: AdtKind::Enum { variants, .. },
        ..
    } = value::kind(table, table.peeled(ty))?
    else {
        return None;
    };
    if !std_crate_ids.contains(&def.crate_id) || variants.len() != 2 {
        return None;
    }
    if interns.str(variants[mires_object::jir::types::VariantIdx(0)].name) != Some("Placeholder")
        || interns.str(variants[mires_object::jir::types::VariantIdx(1)].name) != Some("Count")
    {
        return None;
    }
    let mut value_idx = None;
    let mut formatter_idx = None;
    for (idx, field) in variants[mires_object::jir::types::VariantIdx(0)]
        .fields
        .iter()
        .enumerate()
    {
        match field.key {
            FieldKey::Name(name) if interns.str(name) == Some("value") => {
                if !is_raw_ptr_or_non_null(table, field.ty) {
                    return None;
                }
                value_idx = Some(idx);
            }
            FieldKey::Name(name) if interns.str(name) == Some("formatter") => {
                if !matches!(
                    value::kind(table, table.peeled(field.ty)),
                    Some(TypeKind::FnPtr { .. })
                ) {
                    return None;
                }
                formatter_idx = Some(idx);
            }
            _ => {
                if !table.is_zst(field.ty) {
                    return None;
                }
            }
        }
    }
    Some((value_idx?, formatter_idx?))
}

#[derive(Clone, Copy)]
pub(super) enum CellDropRef {
    Direct {
        drop_ref: DirectItemRef,
        derefs: usize,
        need_deep: bool,
        first_field_bit: Option<u64>,
    },
    Indirect,
}

#[derive(Default)]
pub(super) struct CellAddrUses {
    pub(super) loads: Vec<ValueId>,
    pub(super) views: Vec<(ValueId, usize, bool, Option<u64>)>,
    pub(super) drops: Vec<CellDropRef>,
    pub(super) store_count: u32,
    pub(super) first_store: Option<ValueId>,
}

pub(super) struct FuncAddrAux<'a> {
    pub(super) cell_uses: Vec<CellAddrUses>,
    pub(super) defs: Vec<Option<&'a Op>>,
}

impl<'a> FuncAddrAux<'a> {
    pub(super) fn build(func: &'a Func, table: &TypeTable) -> Self {
        let mut cell_uses: Vec<CellAddrUses> = (0..func.cells.len())
            .map(|_| CellAddrUses::default())
            .collect();
        let mut defs: Vec<Option<&'a Op>> = vec![None; func.values.len()];
        for block in &func.blocks {
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    if let Some(slot) = defs.get_mut(res.0 as usize) {
                        *slot = Some(op);
                    }
                }
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        if let Some(cu) = cell_uses.get_mut(cell.0 as usize) {
                            cu.store_count = cu.store_count.saturating_add(1);
                            if cu.first_store.is_none() {
                                cu.first_store = Some(*v);
                            }
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if let (Some(res), Some(cu)) =
                            (op.result, cell_uses.get_mut(cell.0 as usize))
                        {
                            cu.loads.push(res);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        path,
                        ..
                    } => {
                        if let (Some(res), Some(cu)) =
                            (op.result, cell_uses.get_mut(cell.0 as usize))
                        {
                            let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                            let first_field_bit = match path.first() {
                                Some(Proj::Field { field, .. }) => func
                                    .cells
                                    .get(*cell)
                                    .and_then(|c| product_field_bit(table, c.ty, *field)),
                                _ => None,
                            };
                            let needs_track = func.ty(res).is_none_or(|r_ty| {
                                value::pointee_of(table, table.peeled(r_ty))
                                    .is_none_or(|pt| ty_may_contain_tracked_ref(table, pt))
                            });
                            cu.views.push((res, derefs, needs_track, first_field_bit));
                        }
                    }
                    OpKind::Drop {
                        root: root @ Root::Cell(cell),
                        path,
                        glue,
                    } => {
                        if let Some(cu) = cell_uses.get_mut(cell.0 as usize) {
                            match glue {
                                DropGlue::None => {}
                                DropGlue::Direct(drop_ref) => {
                                    let derefs =
                                        path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                                    let first_field_bit = match path.first() {
                                        Some(Proj::Field { field, .. }) => func
                                            .cells
                                            .get(*cell)
                                            .and_then(|c| product_field_bit(table, c.ty, *field)),
                                        _ => None,
                                    };
                                    let need_deep = if derefs == 0 {
                                        match projected_place_ty(func, table, *root, path) {
                                            Some(dt) => ty_may_contain_tracked_ref(table, dt),
                                            None => true,
                                        }
                                    } else {
                                        false
                                    };
                                    cu.drops.push(CellDropRef::Direct {
                                        drop_ref: *drop_ref,
                                        derefs,
                                        need_deep,
                                        first_field_bit,
                                    });
                                }
                                DropGlue::Dynamic => cu.drops.push(CellDropRef::Indirect),
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Self { cell_uses, defs }
    }
}

pub(super) fn resolve_formatter_fn_name(
    aux: &FuncAddrAux<'_>,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    mut v: ValueId,
) -> Option<JsName> {
    for _ in 0..16 {
        if let Some(ty) = func.ty(v) {
            if let Some(TypeKind::FnDef {
                instance: Some(fn_ref),
                ..
            }) = value::kind(table, table.peeled(ty))
            {
                return interns
                    .str(fn_ref.link_name)
                    .map(|s| JsName::new(s.to_owned()));
            }
        }
        let op = aux.defs.get(v.0 as usize).copied().flatten()?;
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::CellLoad(cell) => {
                let cu = aux.cell_uses.get(cell.0 as usize)?;
                if cu.store_count != 1 || !cu.views.is_empty() {
                    return None;
                }
                v = cu.first_store?;
            }
            OpKind::Cast {
                kind:
                    CastKind::Transmute
                    | CastKind::PointerCoercion
                    | CastKind::FnPtrToPtr
                    | CastKind::PtrToPtr
                    | CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                v = args[0];
            }
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(fn_ref),
                offset: 0,
            }) => {
                return interns
                    .str(fn_ref.link_name)
                    .map(|s| JsName::new(s.to_owned()));
            }
            _ => return None,
        }
    }
    None
}
