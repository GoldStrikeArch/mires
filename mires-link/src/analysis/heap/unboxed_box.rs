//! Whole-program legality analysis for unboxed `Box<T, Global>` (`unboxed_box_types`).
//!
//! When Tier-A `TypedHeapMode::Unregistered` is active with zero raw-allocator reachability and
//! zero fallback functions, a `Box<T, Global>` whose sized pointee `T` is always represented as a
//! fresh plain JS object (struct or tagged non-fieldless enum), is coinductively drop-free, never
//! enters `_boxes` tracking, and never has its box pointer internals (`Unique<T>`, raw views,
//! casts, transmutes, foreign/host boundaries, or non-`None` constants) observed can be represented
//! as bare `T` instead of a 1-element slot wrapper `{ $b: [val], $o: 0 }` (and `Option<Box<T>>`
//! as bare `T | null`).
//!
//! Keyed strictly on **unpeeled** `Box<T, Global>` [`TypeId`]s so `*const T` / `*mut T` /
//! `NonNull<T>` / `Unique<T>` (which share the same `table.peeled(ty)`) are never conflated.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RCallee, RTerm, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, StandardOperation,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldIdx, FieldKey, NominalAbi,
    PinnedBoundary, RepresentationCandidate, SpecializedEnumRepr, TypeId, TypeKind, TypeTable,
    VariantIdx, WireEnumRepr,
};

use crate::analysis::byte_views::reachable_blocks;
use crate::item::LinkItem;
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;
use crate::ptr_key::TypeTableKey;

/// Per-candidate static metadata extracted while scanning a `TypeTable`, enabling exact
/// monolithic / ThinLTO `partition_facts` finalization without decoding `TypeTable`s during
/// Stage 1 solving.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct UnboxedBoxMeta {
    /// `DefinitionId` of the peeled indirect `Struct` / `Enum` pointee `T` (checked against
    /// `boxes.boxed_defs` and `boxes.raw_field_projected_defs` at finalization).
    pub(super) pointee_def: DefinitionId,
    /// All transitively contained `Box<U, Global>` `TypeId`s reachable inside `T` while proving
    /// coinductive drop-freeness; if any inner box is disqualified, the outer box fails closed.
    pub(super) inner_boxes: Vec<TypeId>,
}

/// Memoizes recursive embedded-box collection per `(TypeTableKey, TypeId)` and lazy
/// pointee-`DefinitionId` -> `Box<T, Global>` lookups per `TypeTableKey`.
#[derive(Default)]
pub(super) struct EmbeddedGlobalBoxCache<'a> {
    entries: HashMap<(TypeTableKey<'a>, TypeId), Vec<TypeId>>,
    boxes_by_pointee_def: HashMap<TypeTableKey<'a>, HashMap<DefinitionId, Vec<TypeId>>>,
}

fn disqualify_global_boxes_for_pointee_def<'a>(
    table: &'a TypeTable,
    def: DefinitionId,
    cache: &mut EmbeddedGlobalBoxCache<'a>,
    out: &mut BTreeSet<TypeId>,
) {
    let key = TypeTableKey::of(table);
    let map = cache.boxes_by_pointee_def.entry(key).or_insert_with(|| {
        let mut by_def: HashMap<DefinitionId, Vec<TypeId>> = HashMap::new();
        for desc in table.iter() {
            if !is_global_box_ty(table, desc.id) {
                continue;
            }
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&pt) = args.first() {
                    if let Some(TypeKind::Adt { def: pdef, .. }) =
                        table.get(table.peeled(pt)).map(|d| &d.kind)
                    {
                        by_def.entry(*pdef).or_default().push(desc.id);
                    }
                }
            }
        }
        by_def
    });
    if let Some(boxes) = map.get(&def) {
        out.extend(boxes.iter().copied());
    }
}

/// Returns `true` iff `raw_ptr` (the result of an `OpKind::RawView` projecting a non-transparent
/// scalar/direct field out of a `Box<T>` pointee, e.g. `Cell<f64>` / `UnsafeCell<f64>`) is
/// consumed exclusively by non-escaping direct `OpKind::Deref` / `OpKind::StoreThrough` accesses
/// within `func` — with zero pointer arithmetic (`offset`/`add`), zero `PtrToInt` / `addr_of`,
/// zero calls, and zero escaping uses.
fn raw_field_ptr_is_direct_scalar_access_only(
    func: &Func,
    table: &TypeTable,
    seed: ValueId,
    expected_peeled_pointee: TypeId,
) -> bool {
    let mut seen = BTreeSet::from([seed]);
    let mut work = vec![seed];
    let mut saw_access = false;

    while let Some(v) = work.pop() {
        if seen.len() > 64 {
            return false;
        }
        for block in &func.blocks {
            match &block.term {
                RTerm::Goto(target) => {
                    for (idx, &arg) in target.args.iter().enumerate() {
                        if arg == v {
                            let Some(&param) = func
                                .blocks
                                .get(target.block)
                                .and_then(|b| b.params.get(idx))
                            else {
                                return false;
                            };
                            if seen.insert(param) {
                                work.push(param);
                            }
                        }
                    }
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    if *scrut == v {
                        return false;
                    }
                    for target in cases
                        .iter()
                        .map(|c| &c.target)
                        .chain(std::iter::once(default))
                    {
                        for (idx, &arg) in target.args.iter().enumerate() {
                            if arg == v {
                                let Some(&param) = func
                                    .blocks
                                    .get(target.block)
                                    .and_then(|b| b.params.get(idx))
                                else {
                                    return false;
                                };
                                if seen.insert(param) {
                                    work.push(param);
                                }
                            }
                        }
                    }
                }
                other => {
                    let mut used = false;
                    other.for_each_use(|u| {
                        if u == v {
                            used = true;
                        }
                    });
                    if used {
                        return false;
                    }
                }
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: src,
                        from,
                        to,
                    } if *src == v => {
                        let Some(fp) = value::pointee_of(table, *from) else {
                            return false;
                        };
                        let Some(tp) = value::pointee_of(table, *to) else {
                            return false;
                        };
                        if table.peeled(fp) != expected_peeled_pointee
                            || table.peeled(tp) != expected_peeled_pointee
                            || table.crosses_transparent_union(tp)
                        {
                            return false;
                        }
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    } if *r == v => {}
                    OpKind::Deref(ptr) if *ptr == v => {
                        saw_access = true;
                    }
                    OpKind::StoreThrough { ptr, v: val } if *ptr == v && *val != v => {
                        saw_access = true;
                    }
                    _ => return false,
                }
            }
        }
    }
    saw_access
}

/// Checks whether an `OpKind::RawView { root, path, .. }` projecting past a `Proj::Deref` at
/// `deref_idx` (e.g. `*box_val` or `*ref_val`) is strictly a direct non-escaping field projection
/// to a direct scalar/slot pointee (`Cell<f64>` / `UnsafeCell<f64>`), consumed ONLY by `Deref` /
/// `StoreThrough` with zero pointer arithmetic, zero `PtrToInt`, and zero escapes.
fn is_safe_direct_scalar_field_raw_view(
    func: &Func,
    table: &TypeTable,
    op: &Op,
    path: &[Proj],
    deref_idx: usize,
    pointee_after_deref: TypeId,
) -> bool {
    let Some(res) = op.result else {
        return false;
    };
    let Some(res_ty) = func.ty(res) else {
        return false;
    };
    let Some(res_pt) = value::pointee_of(table, res_ty) else {
        return false;
    };
    if table.is_zst(res_pt)
        || table.is_indirect(res_pt)
        || !value::is_slot_pointee(table, res_pt)
        || table.crosses_transparent_union(res_pt)
    {
        return false;
    }
    let tail = &path[deref_idx + 1..];
    if tail.is_empty() {
        return false;
    }
    let mut cur_ty = pointee_after_deref;
    let mut variant: Option<u32> = None;
    let mut saw_non_transparent_field = false;
    for proj in tail {
        match proj {
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                if is_global_box_ty(table, cur_ty) || table.is_zst(*field_ty) {
                    return false;
                }
                let Some(fdesc) = table.field(cur_ty, variant.map(VariantIdx), FieldIdx(*field))
                else {
                    return false;
                };
                if !matches!(fdesc.key, FieldKey::Transparent) {
                    if !table.is_indirect(cur_ty) || !value::is_slot_pointee(table, cur_ty) {
                        return false;
                    }
                    saw_non_transparent_field = true;
                }
                cur_ty = *field_ty;
                variant = None;
            }
            Proj::Deref | Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                return false;
            }
        }
    }
    if !saw_non_transparent_field {
        return false;
    }
    raw_field_ptr_is_direct_scalar_access_only(func, table, res, table.peeled(res_pt))
}

/// Returns `true` iff unpeeled `ty` is `alloc::boxed::Box<_, Global>`.
#[inline]
pub(super) fn is_global_box_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.get(ty).is_some_and(|d| {
        d.candidate() == RepresentationCandidate::Box && d.allocator() == AllocatorIdentity::Global
    })
}

/// Returns `Some((box_ty, pointee_ty, pointee_def))` iff unpeeled `ty` is a sized `Box<T, Global>`
/// whose pointee `T` is always represented as a fresh plain JS object (`Struct` or tagged
/// non-fieldless `Enum`), never `null`/`undefined`/primitive/Array/TypedArray/`PodFlat`.
pub(super) fn eligible_unboxed_box_ty(
    table: &TypeTable,
    ty: TypeId,
    pod_flat: Option<&PodFlatPlan>,
) -> Option<(TypeId, TypeId, DefinitionId)> {
    let desc = table.get(ty)?;
    if desc.candidate() != RepresentationCandidate::Box
        || desc.abi() != NominalAbi::Rust
        || desc.allocator() != AllocatorIdentity::Global
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || desc.js.crosses_transparent_union
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
    {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let &pointee = args.first()?;
    let p_desc = table.get(pointee)?;
    if !p_desc.layout.is_sized()
        || p_desc.layout.is_zst()
        || !table.is_indirect(pointee)
        || p_desc.js.crosses_transparent_union
        || p_desc.candidate() != RepresentationCandidate::None
        || p_desc.boundary() != PinnedBoundary::None
        || p_desc.boundary_kind() != BoundaryKind::None
    {
        return None;
    }
    let peeled_pt = table.peeled(pointee);
    let pp_desc = table.get(peeled_pt)?;
    if !table.is_indirect(peeled_pt)
        || !value::is_slot_pointee(table, peeled_pt)
        || table.unsized_tail(peeled_pt).is_some()
        || pp_desc.js.crosses_transparent_union
        || pp_desc.candidate() != RepresentationCandidate::None
        || pp_desc.boundary() != PinnedBoundary::None
        || pp_desc.boundary_kind() != BoundaryKind::None
    {
        return None;
    }
    if pod_flat.is_some_and(|pf| {
        pf.layouts().contains_key(&pointee) || pf.layouts().contains_key(&peeled_pt)
    }) {
        return None;
    }
    let pointee_def = match &pp_desc.kind {
        TypeKind::Adt {
            def,
            kind: AdtKind::Struct { .. },
            ..
        } => *def,
        TypeKind::Adt {
            def,
            kind: AdtKind::Enum { .. },
            ..
        } if matches!(
            table.enum_repr(peeled_pt),
            Some(
                EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                    | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
            )
        ) =>
        {
            *def
        }
        _ => return None,
    };
    Some((ty, pointee, pointee_def))
}

/// Statically verifies that dropping `root_ty` has zero observable side effects under
/// `TypedHeapMode::Unregistered` with zero raw allocations (matching
/// `plan::native_types::box_pointee_is_coinductively_drop_free`), returning all transitively
/// contained `Box<U, Global>` `TypeId`s so finalization can verify none are disqualified.
pub(super) fn box_pointee_static_drop_free(
    table: &TypeTable,
    root_ty: TypeId,
) -> Option<Vec<TypeId>> {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut inner_boxes: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let desc = table.get(ty)?;
        if !desc.layout.needs_drop() {
            continue;
        }
        if desc.layout.has_own_drop() {
            match desc.candidate() {
                RepresentationCandidate::Box => {
                    if desc.abi() != NominalAbi::Rust
                        || desc.allocator() != AllocatorIdentity::Global
                        || desc.boundary() != PinnedBoundary::None
                    {
                        return None;
                    }
                    let TypeKind::Adt { args, .. } = &desc.kind else {
                        return None;
                    };
                    let &pointee = args.first()?;
                    inner_boxes.insert(ty);
                    stack.push(pointee);
                }
                RepresentationCandidate::Vec => {
                    if desc.allocator() != AllocatorIdentity::Global
                        || desc.boundary() != PinnedBoundary::None
                    {
                        return None;
                    }
                    let TypeKind::Adt { args, .. } = &desc.kind else {
                        return None;
                    };
                    let &elem = args.first()?;
                    stack.push(elem);
                }
                RepresentationCandidate::String => {
                    if desc.boundary() != PinnedBoundary::None {
                        return None;
                    }
                }
                RepresentationCandidate::None
                | RepresentationCandidate::BTreeMap
                | RepresentationCandidate::StructuralEqEnum
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
                | RepresentationCandidate::RefCell
                | RepresentationCandidate::RefCellRef
                | RepresentationCandidate::RefCellRefMut
                | RepresentationCandidate::Mutex
                | RepresentationCandidate::MutexGuard
                | RepresentationCandidate::RwLock
                | RepresentationCandidate::RwLockReadGuard
                | RepresentationCandidate::RwLockWriteGuard => return None,
            }
            continue;
        }
        // Do NOT peel `table.peeled(ty)` here: transparent/newtype-erased wrappers around
        // `Box<T>` peel transitively to `*const T`, hiding `Box<T>` and custom `Drop` in `T`.
        match &desc.kind {
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for field in fields {
                    stack.push(field.ty);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                for variant in variants {
                    for field in &variant.fields {
                        stack.push(field.ty);
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Opaque => return None,
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Str
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. } => {}
        }
    }
    Some(inner_boxes.into_iter().collect())
}

/// Collects every `Box<_, Global>` `TypeId` reachable inside `root_ty` (including through
/// references, raw pointers, ADTs, tuples, arrays, slices, and closures).
pub(super) fn collect_embedded_global_boxes(
    table: &TypeTable,
    root_ty: TypeId,
    out: &mut BTreeSet<TypeId>,
) {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        if is_global_box_ty(table, ty) {
            out.insert(ty);
        }
        let Some(desc) = table.get(ty) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        stack.extend(fields.iter().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            _ => {}
        }
    }
}

fn collect_embedded_global_boxes_cached<'a>(
    table: &'a TypeTable,
    root_ty: TypeId,
    cache: &mut EmbeddedGlobalBoxCache<'a>,
    out: &mut BTreeSet<TypeId>,
) {
    let key = (TypeTableKey::of(table), root_ty);
    if let Some(cached) = cache.entries.get(&key) {
        out.extend(cached.iter().copied());
        return;
    }
    let mut found = BTreeSet::new();
    collect_embedded_global_boxes(table, root_ty, &mut found);
    out.extend(found.iter().copied());
    cache.entries.insert(key, found.into_iter().collect());
}

fn collect_const_global_boxes<'a>(
    table: &'a TypeTable,
    tree: &ConstTree,
    ty: TypeId,
    cache: &mut EmbeddedGlobalBoxCache<'a>,
    out: &mut BTreeSet<TypeId>,
    depth: u32,
) {
    if depth > 64 {
        collect_embedded_global_boxes_cached(table, ty, cache, out);
        return;
    }
    if is_global_box_ty(table, ty) {
        out.insert(ty);
        return;
    }
    match tree {
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {}
        ConstTree::Aggregate(fields) => {
            let Some(desc) = table.get(ty) else {
                return;
            };
            match &desc.kind {
                TypeKind::Tuple(elems) => {
                    for (f, &ft) in fields.iter().zip(elems.iter()) {
                        collect_const_global_boxes(table, f, ft, cache, out, depth + 1);
                    }
                }
                TypeKind::Array { element, .. } => {
                    for f in fields {
                        collect_const_global_boxes(table, f, *element, cache, out, depth + 1);
                    }
                }
                TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } => {
                    for (f, sf) in fields.iter().zip(sfields.iter()) {
                        collect_const_global_boxes(table, f, sf.ty, cache, out, depth + 1);
                    }
                }
                _ => collect_embedded_global_boxes_cached(table, ty, cache, out),
            }
        }
        ConstTree::Variant { variant, fields } => {
            if fields.is_empty() {
                return;
            }
            let Some(desc) = table.get(ty) else {
                return;
            };
            if let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            {
                if let Some(v) = variants.get(*variant) {
                    for (f, vf) in fields.iter().zip(v.fields.iter()) {
                        collect_const_global_boxes(table, f, vf.ty, cache, out, depth + 1);
                    }
                    return;
                }
            }
            collect_embedded_global_boxes_cached(table, ty, cache, out);
        }
        ConstTree::Reference(inner) => {
            if let Some(pt) = value::pointee_of(table, ty) {
                collect_const_global_boxes(table, inner, pt, cache, out, depth + 1);
            } else {
                collect_embedded_global_boxes_cached(table, ty, cache, out);
            }
        }
        ConstTree::Slice(elements) | ConstTree::ConstSlot { elements, .. } => {
            if let Some(pt) = value::pointee_of(table, ty) {
                if let Some(TypeKind::Slice(elem)) = table.get(table.peeled(pt)).map(|d| &d.kind) {
                    for el in elements {
                        collect_const_global_boxes(table, el, *elem, cache, out, depth + 1);
                    }
                    return;
                }
            }
            collect_embedded_global_boxes_cached(table, ty, cache, out);
        }
        ConstTree::Dyn { .. }
        | ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. } => {
            collect_embedded_global_boxes_cached(table, ty, cache, out);
        }
    }
}

/// Returns `Some(box_ty)` when `item` is `DropGlue(Box<T, Global>)`, `<Box<T, Global> as
/// Drop>::drop`, or `Box::new` for a global `Box<T, Global>`, whose internal `Unique<T>`
/// projection / dealloc does not disqualify `box_ty`.
fn self_box_drop_or_new_ty(item: &LinkItem, func: &Func, table: &TypeTable) -> Option<TypeId> {
    match item.jir.semantic()? {
        BodySemantic::DropGlue { ty, .. } if is_global_box_ty(table, ty) => Some(ty),
        BodySemantic::Standard(StandardOperation::BoxDrop) => {
            let p0 = *func.params().first()?;
            let pt = value::pointee_of(table, func.ty(p0)?)?;
            is_global_box_ty(table, pt).then_some(pt)
        }
        BodySemantic::Standard(StandardOperation::BoxNew) => {
            let sig = item.jir.fn_signature()?;
            is_global_box_ty(table, sig.result).then_some(sig.result)
        }
        _ => None,
    }
}

fn is_value_preserving_box_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "size_of"
            | "align_of"
            | "min_align_of"
            | "min_align_of_val"
            | "size_of_val"
            | "needs_drop"
            | "type_id"
            | "type_name"
            | "forget"
            | "read"
            | "write"
            | "copy"
            | "copy_nonoverlapping"
            | "typed_swap_nonoverlapping"
            | "volatile_load"
            | "volatile_store"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_guaranteed_cmp"
            | "slice_get_unchecked"
            | "const_eval_select"
            | "likely"
            | "unlikely"
            | "assume"
    )
}

fn is_array_or_slice_elem_cast(table: &TypeTable, container: TypeId, elem: TypeId) -> bool {
    let peeled_c = table.peeled(container);
    let peeled_e = table.peeled(elem);
    match table.get(peeled_c).map(|d| &d.kind) {
        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
            *element == elem || table.peeled(*element) == peeled_e
        }
        _ => false,
    }
}

fn is_array_to_slice_unsize(table: &TypeTable, from_pt: TypeId, to_pt: TypeId) -> bool {
    match (
        table.get(table.peeled(from_pt)).map(|d| &d.kind),
        table.get(table.peeled(to_pt)).map(|d| &d.kind),
    ) {
        (Some(TypeKind::Array { element: e1, .. }), Some(TypeKind::Slice(e2))) => e1 == e2,
        _ => false,
    }
}

/// Mutable output accumulators for [`scan_func_for_unboxed_boxes_cached`].
pub(super) struct UnboxedBoxScanOut<'a, 't> {
    pub candidates: &'a mut BTreeMap<TypeId, UnboxedBoxMeta>,
    pub disqualified: &'a mut BTreeSet<TypeId>,
    pub cache: &'a mut EmbeddedGlobalBoxCache<'t>,
}

/// Scans one reachable JIR function for unboxed `Box<T, Global>` candidates and disqualifiers.
pub(super) fn scan_func_for_unboxed_boxes_cached<'t>(
    item: &LinkItem,
    func: &Func,
    table: &'t TypeTable,
    interns: &Interns,
    pod_flat: Option<&PodFlatPlan>,
    out: &mut UnboxedBoxScanOut<'_, 't>,
) {
    // Any exported or host-marshaled function boundary disqualifies embedded boxes in its ABI.
    let is_boundary_fn = item.linkage.is_exported()
        || matches!(
            item.jir.semantic(),
            Some(
                BodySemantic::JsExport
                    | BodySemantic::JsExportUnchecked
                    | BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
                    | BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs
            )
        );
    if is_boundary_fn {
        if let Some(sig) = item.jir.fn_signature() {
            for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                collect_embedded_global_boxes_cached(table, ty, out.cache, out.disqualified);
            }
        }
    }

    let self_box = self_box_drop_or_new_ty(item, func, table);
    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            scan_op_for_unboxed_boxes(op, func, table, interns, pod_flat, self_box, out);
        }
    }
}

fn scan_cast_for_unboxed_boxes<'t>(
    table: &'t TypeTable,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
    out: &mut UnboxedBoxScanOut<'_, 't>,
) {
    if matches!(kind, CastKind::Transmute) {
        collect_embedded_global_boxes_cached(table, from, out.cache, out.disqualified);
        collect_embedded_global_boxes_cached(table, to, out.cache, out.disqualified);
        return;
    }
    let from_pt = value::pointee_of(table, from);
    let to_pt = value::pointee_of(table, to);
    if from_pt == to_pt {
        return;
    }
    let safe_coercion = match (from_pt, to_pt) {
        (Some(fp), Some(tp))
            if matches!(kind, CastKind::PointerCoercion)
                && is_array_to_slice_unsize(table, fp, tp) =>
        {
            true
        }
        (Some(fp), Some(tp))
            if matches!(kind, CastKind::PointerCoercion)
                && !is_global_box_ty(table, fp)
                && matches!(
                    table.get(table.peeled(tp)).map(|d| &d.kind),
                    Some(TypeKind::Dynamic { .. })
                ) =>
        {
            true
        }
        (Some(fp), Some(tp))
            if matches!(kind, CastKind::PtrToPtr)
                && (is_array_or_slice_elem_cast(table, fp, tp)
                    || is_array_or_slice_elem_cast(table, tp, fp)) =>
        {
            true
        }
        _ => false,
    };
    if !safe_coercion {
        if let Some(pt) = from_pt {
            collect_embedded_global_boxes_cached(table, pt, out.cache, out.disqualified);
        }
        if let Some(pt) = to_pt {
            collect_embedded_global_boxes_cached(table, pt, out.cache, out.disqualified);
        }
    }
}

fn scan_raw_view_for_unboxed_boxes<'t>(
    op: &mires_jir_ssa::repr::Op,
    root: mires_jir_ssa::repr::Root,
    path: &[Proj],
    func: &Func,
    table: &'t TypeTable,
    self_box: Option<TypeId>,
    out: &mut UnboxedBoxScanOut<'_, 't>,
) {
    let disq_if_box = |ty: TypeId, disq: &mut BTreeSet<TypeId>| {
        if is_global_box_ty(table, ty) && Some(ty) != self_box {
            disq.insert(ty);
        }
    };
    let Some(mut cur_ty) = func.root_ty(root) else {
        return;
    };
    let mut variant: Option<u32> = None;
    let mut safe_tail_after_deref: Option<usize> = None;
    for (proj_idx, proj) in path.iter().enumerate() {
        match proj {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(table, cur_ty) else {
                    disq_if_box(cur_ty, out.disqualified);
                    break;
                };
                if is_safe_direct_scalar_field_raw_view(func, table, op, path, proj_idx, pt) {
                    safe_tail_after_deref = Some(proj_idx);
                } else {
                    disq_if_box(cur_ty, out.disqualified);
                }
                cur_ty = pt;
                variant = None;
            }
            Proj::Field { field, ty } => {
                disq_if_box(cur_ty, out.disqualified);
                let in_safe_tail = safe_tail_after_deref.is_some_and(|di| proj_idx > di);
                if !in_safe_tail {
                    let non_transparent = table
                        .field(cur_ty, variant.map(VariantIdx), FieldIdx(*field))
                        .is_none_or(|fd| !matches!(fd.key, FieldKey::Transparent));
                    if non_transparent && table.is_indirect(cur_ty) {
                        if let Some(TypeKind::Adt { def, .. }) =
                            table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                        {
                            disqualify_global_boxes_for_pointee_def(
                                table,
                                *def,
                                out.cache,
                                out.disqualified,
                            );
                        }
                    }
                }
                cur_ty = *ty;
                variant = None;
            }
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Subslice { .. } => {
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                else {
                    break;
                };
                cur_ty = *element;
                variant = None;
            }
        }
    }
}

fn scan_op_for_unboxed_boxes<'t>(
    op: &mires_jir_ssa::repr::Op,
    func: &Func,
    table: &'t TypeTable,
    interns: &Interns,
    pod_flat: Option<&PodFlatPlan>,
    self_box: Option<TypeId>,
    out: &mut UnboxedBoxScanOut<'_, 't>,
) {
    let disq_if_box = |ty: TypeId, disq: &mut BTreeSet<TypeId>| {
        if is_global_box_ty(table, ty) && Some(ty) != self_box {
            disq.insert(ty);
        }
    };
    let disq_args_and_res = |args: &[mires_jir_ssa::repr::ValueId],
                             res: Option<mires_jir_ssa::repr::ValueId>,
                             out: &mut UnboxedBoxScanOut<'_, 't>| {
        for &arg in args {
            if let Some(ty) = func.ty(arg) {
                collect_embedded_global_boxes_cached(table, ty, out.cache, out.disqualified);
            }
        }
        if let Some(r) = res {
            if let Some(ty) = func.ty(r) {
                collect_embedded_global_boxes_cached(table, ty, out.cache, out.disqualified);
            }
        }
    };

    match &op.kind {
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            match semantic {
                CallSemantic::Standard(StandardOperation::BoxNew) => {
                    if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                        if let Some((box_ty, pointee, pointee_def)) =
                            eligible_unboxed_box_ty(table, res_ty, pod_flat)
                        {
                            if let std::collections::btree_map::Entry::Vacant(e) =
                                out.candidates.entry(box_ty)
                            {
                                if let Some(inner_boxes) =
                                    box_pointee_static_drop_free(table, pointee)
                                {
                                    e.insert(UnboxedBoxMeta {
                                        pointee_def,
                                        inner_boxes,
                                    });
                                }
                            }
                        }
                    }
                }
                CallSemantic::Standard(StandardOperation::RcFromBox) => {
                    for &arg in args {
                        if let Some(ty) = func.ty(arg) {
                            disq_if_box(ty, out.disqualified);
                        }
                    }
                }
                CallSemantic::Standard(
                    StandardOperation::TypedDealloc
                    | StandardOperation::TypedDeallocRaw
                    | StandardOperation::TypedRealloc,
                ) => {
                    if let Some(ty) = args.first().and_then(|&a| func.ty(a)) {
                        disq_if_box(ty, out.disqualified);
                    }
                }
                CallSemantic::Host(_) => disq_args_and_res(args, op.result, out),
                _ => {}
            }
            if matches!(
                callee,
                RCallee::Foreign { .. } | RCallee::Runtime { sysroot: false, .. }
            ) {
                disq_args_and_res(args, op.result, out);
            }
        }
        OpKind::Host { args, .. } => disq_args_and_res(args, op.result, out),
        OpKind::Field { base, .. } | OpKind::SetField { base, .. } => {
            if let Some(base_ty) = func.ty(*base) {
                disq_if_box(base_ty, out.disqualified);
                if let Some(pt) = value::pointee_of(table, base_ty) {
                    disq_if_box(pt, out.disqualified);
                }
            }
        }
        OpKind::Aggregate { ty, .. } => disq_if_box(*ty, out.disqualified),
        OpKind::Cast { kind, from, to, .. } => {
            disq_if_box(*from, out.disqualified);
            disq_if_box(*to, out.disqualified);
            scan_cast_for_unboxed_boxes(table, *kind, *from, *to, out);
        }
        OpKind::RawView { root, path, .. } => {
            scan_raw_view_for_unboxed_boxes(op, *root, path, func, table, self_box, out);
        }
        OpKind::BorrowView { root, path, .. } => {
            if let Some(mut cur_ty) = func.root_ty(*root) {
                let mut derefed_boxes: Vec<TypeId> = Vec::new();
                for proj in path {
                    match proj {
                        Proj::Deref => {
                            if is_global_box_ty(table, cur_ty) && Some(cur_ty) != self_box {
                                derefed_boxes.push(cur_ty);
                            }
                            let Some(pt) = value::pointee_of(table, cur_ty) else {
                                break;
                            };
                            cur_ty = pt;
                        }
                        Proj::Field { ty, .. } => {
                            disq_if_box(cur_ty, out.disqualified);
                            if !derefed_boxes.is_empty() && table.is_zst(*ty) {
                                out.disqualified.extend(derefed_boxes.iter().copied());
                            }
                            cur_ty = *ty;
                        }
                        Proj::Downcast { .. } | Proj::Subslice { .. } => {}
                        Proj::Index(_) | Proj::ConstantIndex { .. } => {
                            let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                                table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                            else {
                                break;
                            };
                            cur_ty = *element;
                        }
                    }
                }
            }
        }
        OpKind::Binary { l, r, ty, .. } => {
            disq_if_box(*ty, out.disqualified);
            if let Some(t) = func.ty(*l) {
                disq_if_box(t, out.disqualified);
            }
            if let Some(t) = func.ty(*r) {
                disq_if_box(t, out.disqualified);
            }
        }
        OpKind::Unary { v, ty, .. } => {
            disq_if_box(*ty, out.disqualified);
            if let Some(t) = func.ty(*v) {
                disq_if_box(t, out.disqualified);
            }
        }
        OpKind::Intrinsic {
            name, args, types, ..
        } => {
            let iname = interns.str(*name);
            if iname.is_some_and(is_value_preserving_box_intrinsic) {
                let ptr_arg_count = match iname {
                    Some(
                        "read"
                        | "write"
                        | "volatile_load"
                        | "volatile_store"
                        | "offset"
                        | "arith_offset"
                        | "slice_get_unchecked",
                    ) => 1,
                    Some(
                        "copy"
                        | "copy_nonoverlapping"
                        | "typed_swap_nonoverlapping"
                        | "ptr_offset_from"
                        | "ptr_offset_from_unsigned"
                        | "ptr_guaranteed_cmp",
                    ) => 2,
                    _ => 0,
                };
                for &arg in args.iter().take(ptr_arg_count) {
                    if let Some(ty) = func.ty(arg) {
                        disq_if_box(ty, out.disqualified);
                    }
                }
            } else {
                disq_args_and_res(args, op.result, out);
                for &targ in types {
                    collect_embedded_global_boxes_cached(table, targ, out.cache, out.disqualified);
                }
            }
        }
        OpKind::Const(tree) => {
            if let Some(ty) = op.result.and_then(|r| func.ty(r)) {
                collect_const_global_boxes(table, tree, ty, out.cache, out.disqualified, 0);
            }
        }
        _ => {}
    }
}

/// Returns `true` iff `OpKind::Drop { root, path, .. }` targets a committed unboxed
/// `Box<T, Global>` (which is coinductively drop-free under `TypedHeapMode::Unregistered` with
/// zero raw-allocator reachability).
pub fn drop_targets_unboxed_box(
    func: &Func,
    table: &TypeTable,
    heap: &super::HeapPlan,
    root: &Root,
    path: &[Proj],
) -> bool {
    if heap.unboxed_box_types().is_empty() {
        return false;
    }
    let Some(mut cur_ty) = func.root_ty(*root) else {
        return false;
    };
    for proj in path {
        match proj {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(table, cur_ty) else {
                    return false;
                };
                cur_ty = pt;
            }
            Proj::Field { ty, .. } => {
                cur_ty = *ty;
            }
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                else {
                    return false;
                };
                cur_ty = *element;
            }
        }
    }
    heap.is_unboxed_box_ty(table, cur_ty)
}

/// Solves the final committed set of unboxed `Box<T, Global>` `TypeId`s from scanned candidates,
/// disqualifiers, and finalized `_boxes` tracking sets.
pub(super) fn solve_unboxed_box_types(
    candidates: &BTreeMap<TypeId, UnboxedBoxMeta>,
    disqualified: &super::TrackedSet<TypeId>,
    boxed_defs: &super::TrackedSet<DefinitionId>,
    _raw_field_projected_defs: &BTreeSet<DefinitionId>,
) -> BTreeSet<TypeId> {
    if disqualified.is_all() || boxed_defs.is_all() {
        return BTreeSet::new();
    }
    candidates
        .iter()
        .filter_map(|(&box_ty, meta)| {
            if disqualified.contains(&box_ty)
                || boxed_defs.contains(&meta.pointee_def)
                || meta.inner_boxes.iter().any(|ib| disqualified.contains(ib))
            {
                None
            } else {
                Some(box_ty)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::types::{
        DropKind, FieldDescriptor, FieldKey, HeapAllocator, JsFacts, JsShape, LayoutFacts,
        PointerForm, StructCandidate, StructMeta, TypeDescriptor,
    };
    use std::num::NonZeroU64;

    #[test]
    fn newtype_erased_box_wrapping_custom_drop_is_not_drop_free() {
        let mut interns = Interns::new();
        let custom_drop = TypeId(1);
        let raw_custom = TypeId(2);
        let box_custom = TypeId(3);
        let outer_newtype = TypeId(4);

        let custom_name = interns.intern_str("CountedDrop");
        let box_name = interns.intern_str("Box");
        let outer_name = interns.intern_str("OuterBox");
        let f0 = FieldKey::Index(0);

        let nz4 = NonZeroU64::new(4).unwrap();
        let nz1 = NonZeroU64::new(1).unwrap();
        let mut custom_layout = LayoutFacts::sized(4, nz4);
        custom_layout.drop = DropKind::Own;
        interns.types.insert(TypeDescriptor {
            id: custom_drop,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: custom_name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: custom_layout,
            js: JsFacts::plain(custom_drop),
        });
        let mut raw_js = JsFacts::plain(raw_custom);
        raw_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: raw_custom,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: custom_drop,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: raw_js,
        });
        let mut box_layout = LayoutFacts::sized(4, nz4);
        box_layout.drop = DropKind::Own;
        let mut box_js = JsFacts::plain(box_custom);
        box_js.peeled = raw_custom;
        let mut box_fields = IndexVec::new();
        box_fields.push(FieldDescriptor {
            key: f0,
            ty: raw_custom,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: box_custom,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![custom_drop],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: box_name,
                    fields: box_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: box_layout,
            js: box_js,
        });
        let mut outer_layout = LayoutFacts::sized(4, nz1);
        outer_layout.drop = DropKind::Structural;
        // Simulate enum_repr newtype erasure peeling `OuterBox(Box<CountedDrop>)` transitively
        // straight to `*const CountedDrop` (`raw_custom`).
        let mut outer_js = JsFacts::plain(outer_newtype);
        outer_js.peeled = raw_custom;
        let mut outer_fields = IndexVec::new();
        outer_fields.push(FieldDescriptor {
            key: f0,
            ty: box_custom,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: outer_newtype,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: outer_name,
                    fields: outer_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: outer_layout,
            js: outer_js,
        });

        assert!(
            box_pointee_static_drop_free(&interns.types, outer_newtype).is_none(),
            "newtype-erased wrapper around Box<CountedDrop> must NOT be treated as drop-free"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "self-contained positive and fail-closed regression suite for Cell<f64> Box unboxing"
    )]
    fn box_with_direct_cell_f64_raw_field_view_unboxes_and_unsafe_raw_uses_fail_closed() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, CallSemantic, CastKind, ItemId, Signature,
        };
        use mires_object::jir::types::{FloatWidth, IntWidth, TransparentField};

        let mut interns = Interns::new();
        let nz8 = NonZeroU64::new(8).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        let nz1 = NonZeroU64::new(1).unwrap();
        let t_unit = TypeId(1);
        let t_f64 = TypeId(2);
        let t_cell_f64 = TypeId(3);
        let t_quad = TypeId(4);
        let t_raw_quad = TypeId(5);
        let t_box_quad = TypeId(6);
        let t_raw_f64 = TypeId(7);
        let t_isize = TypeId(8);
        let t_usize = TypeId(9);
        let quad_def = DefinitionId {
            crate_id: 1,
            local_hash: 10,
        };
        let s_cell = interns.intern_str("Cell");
        let s_quad = interns.intern_str("Quad");
        let s_box = interns.intern_str("Box");
        let s_mass = interns.intern_str("mass");
        let s_ext = interns.intern_str("escape_ptr");
        let s_box_new = interns.intern_str("box_new");

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz1),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_f64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_f64),
        });
        interns.types.insert(TypeDescriptor {
            id: t_isize,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_isize),
        });
        interns.types.insert(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_usize),
        });
        let mut cell_fields = IndexVec::new();
        cell_fields.push(FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_f64,
            offset: 0,
        });
        let mut cell_js = JsFacts::plain(t_cell_f64);
        cell_js.peeled = t_f64;
        cell_js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: t_f64,
        });
        interns.types.insert(TypeDescriptor {
            id: t_cell_f64,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: vec![t_f64],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_cell,
                    fields: cell_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: cell_js,
        });
        let mut quad_fields = IndexVec::new();
        quad_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_mass),
            ty: t_cell_f64,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: t_quad,
            name: None,
            kind: TypeKind::Adt {
                def: quad_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_quad,
                    fields: quad_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_quad)
            },
        });
        for (tid, pointee) in [(t_raw_quad, t_quad), (t_raw_f64, t_f64)] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(tid)
                },
            });
        }
        let mut box_fields = IndexVec::new();
        box_fields.push(FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_raw_quad,
            offset: 0,
        });
        let mut box_layout = LayoutFacts::sized(4, nz4);
        box_layout.drop = DropKind::Own;
        interns.types.insert(TypeDescriptor {
            id: t_box_quad,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![t_quad],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: box_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: box_layout,
            js: JsFacts {
                peeled: t_raw_quad,
                ..JsFacts::plain(t_box_quad)
            },
        });

        #[derive(Clone, Copy)]
        enum Mode {
            SafeCellGetSet,
            OffsetArith,
            EscapeCall,
            PtrToInt,
            WholeBoxRawView,
        }

        let run_case = |mode: Mode| -> bool {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 99,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_box_quad, t_f64, t_isize],
                    result: t_f64,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let bx = b.param(t_box_quad, OriginId(0));
            let val = b.param(t_f64, OriginId(0));
            let delta = b.param(t_isize, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let _seeded_box = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 20,
                            },
                            instantiation: 0,
                        },
                        link_name: s_box_new,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                },
                t_box_quad,
                OriginId(0),
            );
            let raw_ptr = match mode {
                Mode::WholeBoxRawView => b.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(bx),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    t_raw_quad,
                    OriginId(0),
                ),
                _ => b.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(bx),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: t_cell_f64,
                            },
                        ],
                        mutable: true,
                    },
                    t_raw_f64,
                    OriginId(0),
                ),
            };
            match mode {
                Mode::SafeCellGetSet => {
                    let cur = b.op(e, OpKind::Deref(raw_ptr), t_f64, OriginId(0));
                    b.effect(
                        e,
                        OpKind::StoreThrough {
                            ptr: raw_ptr,
                            v: val,
                        },
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(Some(cur)));
                }
                Mode::OffsetArith => {
                    let _ = b.op(
                        e,
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: raw_ptr,
                            r: delta,
                            ty: t_raw_f64,
                        },
                        t_raw_f64,
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(Some(val)));
                }
                Mode::EscapeCall => {
                    b.effect(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 100,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_ext,
                            },
                            args: vec![raw_ptr],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(Some(val)));
                }
                Mode::PtrToInt => {
                    let _ = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: raw_ptr,
                            from: t_raw_f64,
                            to: t_usize,
                        },
                        t_usize,
                        OriginId(0),
                    );
                    b.terminate(e, RTerm::Return(Some(val)));
                }
                Mode::WholeBoxRawView => {
                    b.terminate(e, RTerm::Return(Some(val)));
                }
            }
            let func = b.finish();
            let dummy_item = LinkItem {
                name: mires_object::item::JsName::new("test_fn".to_owned()),
                kind: mires_object::item::ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: mires_object::object::Linkage::fixed(mires_object::item::JsName::new(
                    "test_fn".to_owned(),
                )),
                debug_path: String::new(),
                crate_name: "app".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: crate::item::LinkJir::Synthesized,
            };
            let mut candidates = BTreeMap::new();
            let mut disqualified = BTreeSet::new();
            let mut cache = EmbeddedGlobalBoxCache::default();
            let mut out = UnboxedBoxScanOut {
                candidates: &mut candidates,
                disqualified: &mut disqualified,
                cache: &mut cache,
            };
            scan_func_for_unboxed_boxes_cached(
                &dummy_item,
                &func,
                &interns.types,
                &interns,
                None,
                &mut out,
            );
            let solved = solve_unboxed_box_types(
                &candidates,
                &super::super::TrackedSet::from_parts(false, disqualified),
                &super::super::TrackedSet::empty(),
                &BTreeSet::from([quad_def]),
            );
            solved.contains(&t_box_quad)
        };

        assert!(
            run_case(Mode::SafeCellGetSet),
            "Box<Quad> with direct Cell<f64> RawView -> Deref/StoreThrough must unbox"
        );
        assert!(
            !run_case(Mode::OffsetArith),
            "pointer arithmetic on Cell<f64> raw ptr must disqualify unboxing"
        );
        assert!(
            !run_case(Mode::EscapeCall),
            "escaping Cell<f64> raw ptr must disqualify unboxing"
        );
        assert!(
            !run_case(Mode::PtrToInt),
            "PointerExposeProvenance on Cell<f64> raw ptr must disqualify unboxing"
        );
        assert!(
            !run_case(Mode::WholeBoxRawView),
            "RawView([Deref]) on Box<Quad> must disqualify unboxing"
        );
    }
}
