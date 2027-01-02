//! Byte-retype cast classification, wide-to-byte scale checks, and erased `dyn` byte-access scans.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{Func, OpKind, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{CallSemantic, CastKind, StandardOperation};
use mires_object::jir::types::{AdtKind, FloatWidth, IntWidth, TypeId, TypeKind, TypeTable};

use crate::analysis::byte_views::reachable_blocks;
use crate::analysis::intrinsic::{IntrinsicId, MemEffect};
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;

use super::prov::is_single_field_wrapper;
use crate::analysis::heap::boxes::target_is_dynamic;
use crate::analysis::heap::{debug_verbose, peel_ptr_pointee};

pub(super) fn is_raw_alloc_producer_shim(name: &str) -> bool {
    (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
        || name.contains("__rust_realloc")
}

pub(super) fn is_raw_dealloc_shim(name: &str) -> bool {
    name.contains("__rust_dealloc")
}

pub(super) fn is_raw_dealloc_or_realloc_shim(name: &str) -> bool {
    is_raw_dealloc_shim(name) || name.contains("__rust_realloc")
}

/// Mirrors `lower/js/ptr.rs::scalar_view_kind`: types where `*const/mut u8 -> *const/mut To`
/// lowers to `__rt.unscale_scalar`, which works natively on unregistered Tier-A buffers.
fn is_scalar_view_ty(table: &TypeTable, ty: TypeId) -> bool {
    if value::is_host_boundary(table, ty) {
        return false;
    }
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Integer { width, .. }) if *width != IntWidth::W8
    ) || matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Float(FloatWidth::F32 | FloatWidth::F64) | TypeKind::Char)
    )
}

/// Conservative check whether `ty` consists solely of 1-byte integer fields/elements (so a cast
/// to `*const/mut u8` might lower to `pod_byte_view` without setting `$s` rather than `scale`).
fn ty_is_all_byte_fields(table: &TypeTable, ty: TypeId) -> bool {
    fn go(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
        if depth > 8 {
            return true;
        }
        let peeled = table.peeled(ty);
        if table.is_zst(peeled) {
            return true;
        }
        let Some(kind) = value::kind(table, peeled) else {
            return false;
        };
        match kind {
            TypeKind::Integer { width, .. } => *width == IntWidth::W8,
            TypeKind::Array { element, .. } => go(table, *element, depth + 1),
            TypeKind::Tuple(elems) => elems.iter().all(|e| go(table, *e, depth + 1)),
            TypeKind::Adt { kind, .. } => {
                if let AdtKind::Struct { fields, .. } = kind {
                    fields.iter().all(|f| go(table, f.ty, depth + 1))
                } else {
                    false
                }
            }
            TypeKind::Bool
            | TypeKind::Char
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
            | TypeKind::Foreign(_) => false,
        }
    }
    go(table, ty, 0)
}

/// Whether a pointer cast `from -> to` emits a Tier-A-incompatible byte-to-non-scalar retype
/// (`__rt.unscale`, `__rt.unscale_uninit`, `__rt.unscale_1_ind`, or `__rt.retype`) that expects
/// either a `_blocks`-registered heap block or a `scale`d pointer (`p.$s !== undefined`).
pub(super) fn is_tier_a_byte_retype_cast(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
) -> bool {
    if !matches!(
        kind,
        CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
    ) {
        return false;
    }
    let (Some(from_pointee), Some(to_pointee)) = (
        value::pointee_of(table, from).or_else(|| {
            (kind == CastKind::Transmute)
                .then(|| peel_ptr_pointee(table, from))
                .flatten()
        }),
        value::pointee_of(table, to).or_else(|| {
            (kind == CastKind::Transmute)
                .then(|| peel_ptr_pointee(table, to))
                .flatten()
        }),
    ) else {
        return false;
    };
    let from_peeled = table.peeled(from_pointee);
    let from_elem = if let Some(TypeKind::Slice(el)) = value::kind(table, from_peeled) {
        table.peeled(*el)
    } else {
        from_peeled
    };
    let from_is_pod_flat = pod_flat.is_some_and(|pf| pf.contains(table, from_elem));
    if !from_is_pod_flat
        && (value::size_of(table, from_elem) != Some(1) || table.is_indirect(from_elem))
    {
        return false;
    }
    let to_peeled = table.peeled(to_pointee);
    if from_elem == to_peeled
        || table.is_zst(to_peeled)
        || value::is_str(table, to_peeled)
        || table.unsized_tail(to_peeled).is_some()
    {
        return false;
    }
    if pod_flat.is_some_and(|pf| pf.contains(table, to_peeled)) {
        // Casting from a 1-byte scalar or `PodFlat` pointer into a `PodFlat` struct/tuple lowers
        // to `window` + optional `byte_sign` (never `unscale`/`unscale_1_ind`/`retype`).
        return false;
    }
    let mut target_pt = to_pointee;
    let mut target_peeled = to_peeled;
    while let Some(TypeKind::Array { element, .. }) = value::kind(table, target_peeled) {
        target_pt = *element;
        target_peeled = table.peeled(target_pt);
    }
    if from_elem == target_peeled || table.is_zst(target_peeled) {
        return false;
    }
    let Some(target_size) = value::size_of(table, target_peeled) else {
        return false;
    };
    if target_size == 1 {
        if table.is_indirect(target_peeled) {
            // `*mut u8 -> *mut ByteStruct` (`unscale_1_ind`).
            return true;
        }
        // `*mut u8 -> *mut i8` uses `byte_sign`; `*mut bool -> *mut u8` / `*mut Enum1 -> *mut u8`
        // (e.g. `Box<T>::drop` / `Box<[T]>::drop` on 1-byte enums or `bool`) is an identity cast
        // (`cast.rs`: `non_byte_zero_factory(u8|i8)` is always `None`). Only casting into a
        // non-`u8`/`i8` 1-byte scalar (`*mut u8 -> *mut bool`) may emit `__rt.retype(p, 1, zero)`.
        let target_is_byte_int = matches!(
            value::kind(table, target_peeled),
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                ..
            })
        );
        return !target_is_byte_int;
    }
    // `target_size > 1`: `unscale_scalar` works natively on Tier-A buffers unless `from_pointee`
    // crosses a transparent union (`MaybeUninit<u8>` -> `unscale_uninit`).
    table.crosses_transparent_union(from_pointee) || !is_scalar_view_ty(table, target_pt)
}

/// Whether `func` contains any reachable Tier-A-incompatible byte-to-non-scalar retype cast
/// (`unscale` / `unscale_uninit` / `unscale_1_ind` / `retype`) that [`verify_tier_a_isolation`]
/// must audit.
pub(in crate::analysis::heap) fn func_has_byte_retype_candidate(
    func: &Func,
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
) -> bool {
    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            if let OpKind::Cast { kind, from, to, .. } = &op.kind {
                if is_tier_a_byte_retype_cast(table, pod_flat, *kind, *from, *to) {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `true` when `func` casts an unsized `dyn Trait` (or `dyn`-tailed ADT) pointer into a
/// 1-byte pointer (`*const u8` / `*mut u8` / `i8` / `MaybeUninit<u8>`) and uses that erased byte
/// pointer in a byte/memory-access operation (e.g. `Arc::from(Box<dyn T>)` / `Rc::from(Box<dyn T>)`
/// calling `copy_nonoverlapping::<u8>`), rather than passing it solely to
/// `StandardOperation::TypedDealloc` (as `Box<dyn Trait>::drop` does).
///
/// Because `cast.rs` lowers `*const dyn Trait -> *const u8` via `__rt.unref` without a static `$s`
/// element stride (the concrete pointee layout is erased behind the vtable), runtime byte accesses
/// require `_blocks` metadata on `Box::new` allocations (`TypedHeapMode::Off`).
pub(in crate::analysis::heap) fn func_has_unsized_dyn_byte_access(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> bool {
    let blocks = reachable_blocks(func, table);
    let mut erased_vals: Vec<bool> = vec![false; func.values.len()];
    let mut any_erased = false;

    for &b_id in &blocks {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            let (Some(res), OpKind::Cast { kind, from, to, .. }) = (op.result, &op.kind) else {
                continue;
            };
            if !matches!(
                kind,
                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
            ) {
                continue;
            }
            if !target_is_dynamic(table, *from) {
                continue;
            }
            let Some(to_pt) =
                value::pointee_of(table, *to).or_else(|| peel_ptr_pointee(table, *to))
            else {
                continue;
            };
            let to_peeled = table.peeled(to_pt);
            if value::size_of(table, to_peeled) == Some(1) && !table.is_indirect(to_peeled) {
                if let Some(slot) = erased_vals.get_mut(res.0 as usize) {
                    *slot = true;
                    any_erased = true;
                }
            }
        }
    }
    if !any_erased {
        return false;
    }

    propagate_erased_dyn_byte_vals(func, table, &blocks, &mut erased_vals);
    has_erased_dyn_byte_use(func, table, interns, &blocks, &erased_vals)
}

fn propagate_erased_dyn_byte_vals(
    func: &Func,
    table: &TypeTable,
    blocks: &BTreeSet<RBlockId>,
    erased_vals: &mut [bool],
) {
    let mut erased_cells: Vec<bool> = vec![false; func.cells.len()];
    let is_erased = |v: ValueId, vals: &[bool]| vals.get(v.0 as usize).copied().unwrap_or(false);
    let mark_val = |v: ValueId, vals: &mut [bool], changed: &mut bool| {
        if let Some(slot) = vals.get_mut(v.0 as usize) {
            if !*slot {
                *slot = true;
                *changed = true;
            }
        }
    };

    // Propagate erased byte pointers through intra-procedural forwarding ops and local cells.
    for _ in 0..16 {
        let mut changed = false;
        for &b_id in blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some(res) = op.result {
                            if is_erased(*src, erased_vals) {
                                mark_val(res, erased_vals, &mut changed);
                            }
                        }
                    }
                    OpKind::Cast { kind, v, to, .. }
                        if matches!(
                            kind,
                            CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::Transmute
                                | CastKind::Subtype
                        ) && !is_tier_a_byte_retype_cast(
                            table,
                            None,
                            *kind,
                            *v_ty_or_to(func, *v, to),
                            *to,
                        ) =>
                    {
                        if let Some(res) = op.result {
                            if is_erased(*v, erased_vals) {
                                mark_val(res, erased_vals, &mut changed);
                            }
                        }
                    }
                    OpKind::Aggregate { ty, fields, .. } if is_single_field_wrapper(table, *ty) => {
                        if let Some(res) = op.result {
                            if fields.iter().any(|&f| is_erased(f, erased_vals)) {
                                mark_val(res, erased_vals, &mut changed);
                            }
                        }
                    }
                    OpKind::Field { base, .. } => {
                        if let Some(res) = op.result {
                            if is_erased(*base, erased_vals) {
                                mark_val(res, erased_vals, &mut changed);
                            }
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        if is_erased(*v, erased_vals) {
                            if let Some(slot) = erased_cells.get_mut(cell.0 as usize) {
                                if !*slot {
                                    *slot = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if let Some(res) = op.result {
                            if erased_cells.get(cell.0 as usize).copied().unwrap_or(false) {
                                mark_val(res, erased_vals, &mut changed);
                            }
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::VtableEq { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::SliceView { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. } => {}
                }
            }
            block.term.for_each_target(|target| {
                if let Some(dst_block) = func.blocks.get(target.block) {
                    for (&param, &arg) in dst_block.params.iter().zip(target.args.iter()) {
                        if is_erased(arg, erased_vals) {
                            mark_val(param, erased_vals, &mut changed);
                        }
                    }
                }
            });
        }
        if !changed {
            break;
        }
    }
}

fn has_erased_dyn_byte_use(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    blocks: &BTreeSet<RBlockId>,
    erased_vals: &[bool],
) -> bool {
    let is_erased = |v: ValueId| erased_vals.get(v.0 as usize).copied().unwrap_or(false);
    let callee_is_dealloc_or_precondition = |callee: &RCallee| -> bool {
        match callee {
            RCallee::Direct { link_name, .. } => interns.str(*link_name).is_some_and(|s| {
                is_raw_dealloc_shim(s)
                    || ((s.starts_with("alloc$alloc$")
                        || s.starts_with("std$alloc$")
                        || s.starts_with("mires_std$alloc$"))
                        && (s.contains("deallocate")
                            || s.contains("dealloc$")
                            || s.contains("mires_typed_dealloc")))
                    || ((s.starts_with("core$")
                        || s.starts_with("alloc$")
                        || s.starts_with("std$"))
                        && s.contains("precondition_check"))
            }),
            RCallee::Foreign { symbol, .. } => {
                interns.str(*symbol).is_some_and(is_raw_dealloc_shim)
            }
            RCallee::Indirect { .. }
            | RCallee::Virtual { .. }
            | RCallee::Runtime { .. }
            | RCallee::Nop => false,
        }
    };

    for &b_id in blocks {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Intrinsic { name, args, .. } if args.iter().any(|&a| is_erased(a)) => {
                    let id = IntrinsicId::from_interns(interns, *name);
                    if matches!(id, IntrinsicId::Offset | IntrinsicId::ArithOffset)
                        || !matches!(id.mem_effect(), MemEffect::Pure)
                    {
                        if debug_verbose() {
                            eprintln!(
                                "[heap.dyn_byte] intrinsic={:?} in {:?}",
                                interns.str(*name),
                                func.item
                            );
                        }
                        return true;
                    }
                }
                OpKind::Deref(ptr) if is_erased(*ptr) => {
                    if debug_verbose() {
                        eprintln!("[heap.dyn_byte] Deref in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::StoreThrough { ptr, .. } if is_erased(*ptr) => {
                    if debug_verbose() {
                        eprintln!("[heap.dyn_byte] StoreThrough in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::RawView {
                    root: Root::Value(ptr),
                    ..
                } if is_erased(*ptr) => {
                    if debug_verbose() {
                        eprintln!("[heap.dyn_byte] RawView in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::Cast { kind, v, from, to }
                    if is_erased(*v)
                        && is_tier_a_byte_retype_cast(table, None, *kind, *from, *to) =>
                {
                    if debug_verbose() {
                        eprintln!("[heap.dyn_byte] RetypeCast in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } if args.iter().any(|&a| is_erased(a))
                    && !matches!(
                        semantic,
                        CallSemantic::Standard(
                            StandardOperation::TypedDealloc | StandardOperation::TypedDeallocRaw
                        )
                    )
                    && !callee_is_dealloc_or_precondition(callee) =>
                {
                    if debug_verbose() {
                        eprintln!("[heap.dyn_byte] Call({callee:?}) in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::Host { args, .. } if args.iter().any(|&a| is_erased(a)) => {
                    if debug_verbose() {
                        eprintln!("[heap.dyn_byte] Host in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::SetField { v, .. } if is_erased(*v) => {
                    if debug_verbose() {
                        eprintln!("[heap.dyn_byte] SetField in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::SliceView { ptr, .. } if is_erased(*ptr) => {
                    if debug_verbose() {
                        eprintln!("[heap.dyn_byte] SliceView in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::SpillWrite { v, .. } if is_erased(*v) => {
                    if debug_verbose() {
                        eprintln!("[heap.dyn_byte] SpillWrite in {:?}", func.item);
                    }
                    return true;
                }
                OpKind::NativeRc(rc) => {
                    let mut uses_erased = false;
                    rc.for_each_use(|u| {
                        if is_erased(u) {
                            uses_erased = true;
                        }
                    });
                    if uses_erased {
                        if debug_verbose() {
                            eprintln!("[heap.dyn_byte] NativeRc in {:?}", func.item);
                        }
                        return true;
                    }
                }
                OpKind::NativeVec(nv) => {
                    let mut uses_erased = false;
                    nv.action.for_each_use(|u| {
                        if is_erased(u) {
                            uses_erased = true;
                        }
                    });
                    if uses_erased {
                        if debug_verbose() {
                            eprintln!("[heap.dyn_byte] NativeVec in {:?}", func.item);
                        }
                        return true;
                    }
                }
                OpKind::SoaVec(soa) => {
                    let mut uses_erased = false;
                    soa.action.for_each_use(|u| {
                        if is_erased(u) {
                            uses_erased = true;
                        }
                    });
                    if uses_erased {
                        if debug_verbose() {
                            eprintln!("[heap.dyn_byte] SoaVec in {:?}", func.item);
                        }
                        return true;
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::VtableEq { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::NativeMap(_)
                | OpKind::SliceView { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. } => {}
            }
        }
        if let RTerm::Return(Some(v)) = block.term {
            if is_erased(v) {
                if debug_verbose() {
                    eprintln!("[heap.dyn_byte] Return in {:?}", func.item);
                }
                return true;
            }
        }
    }
    false
}

fn v_ty_or_to<'a>(func: &'a Func, v: ValueId, fallback: &'a TypeId) -> &'a TypeId {
    func.values.get(v).map_or(fallback, |vd| &vd.ty)
}

/// Whether `from -> to` casts a multi-byte non-all-byte pointer to a 1-byte pointer via
/// `__rt.scale` / `__rt.scale_scalar` (producing `p.$s !== undefined`, which `__rt.unscale`
/// reverses without consulting `_blocks`).
pub(super) fn is_wide_to_byte_scale_cast(
    table: &TypeTable,
    pod_flat: Option<&PodFlatPlan>,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
) -> bool {
    if !matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion) {
        return false;
    }
    let (Some(from_pt), Some(to_pt)) =
        (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return false;
    };
    let from_peeled = table.peeled(from_pt);
    let to_peeled = table.peeled(to_pt);
    value::size_of(table, to_peeled) == Some(1)
        && !table.is_indirect(to_peeled)
        && value::size_of(table, from_peeled).is_some_and(|s| s > 1)
        && !matches!(
            value::kind(table, from_peeled),
            Some(TypeKind::Array { .. })
        )
        && !pod_flat.is_some_and(|pf| pf.contains(table, from_peeled))
        && !ty_is_all_byte_fields(table, from_peeled)
}

/// Whether `from` is a fieldless integer-repr enum (such as `core::ptr::Alignment`) and `to` is a
/// thin raw pointer (`*const T` / `*mut T` / `NonNull<T>`). A `CastKind::Transmute` between them
/// constructs a provenance-free dangling pointer (`without_provenance`) with no heap backing.
pub(super) fn is_fieldless_enum_to_thin_raw_ptr(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> bool {
    let from_p = table.peeled(from);
    if !matches!(
        value::kind(table, from_p),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        })
    ) {
        return false;
    }
    let variants = table.variants(from_p);
    if variants.is_empty() || !variants.iter().all(|v| v.fields.is_empty()) {
        return false;
    }
    let to_p = table.peeled(to);
    value::is_raw(table, to_p)
        && value::pointee_of(table, to_p)
            .and_then(|pt| table.get(pt))
            .is_some_and(|d| d.layout.is_sized())
}
