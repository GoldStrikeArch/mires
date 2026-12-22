//! Closed-world reachability, vtable/FnPtr, and per-function SSA auditing for whole-type
//! native collection lowering and `Box` drop elision.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    GlobalReference, HostPayload, StandardOperation, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, FieldKey, RepresentationCandidate, TypeDescriptor, TypeId, TypeKind, TypeTable,
    TypeWalk,
};

use crate::analysis::intrinsic::IntrinsicId;
use crate::item::{JsName, LinkItem};
use crate::lower::semantic_ops;
use crate::lower::semantic_ops::map::{self, MapOp, NativeCollectionKind};
use crate::ptr_key::TypeTableKey;

use super::{
    btree_map_op_of, log_disqualify, repr_debug, CollectionItemOp, MapPlanEntry, ReprCx,
    SupportedMapItem,
};

#[derive(Default)]
pub(super) struct TypeAudit {
    /// `Box<T>` TypeIds observed through raw pointers, unsafe `Box` provenance, or host boundaries.
    pub(super) disqualified_boxes: BTreeSet<TypeId>,
    /// Collection TypeIds touched by any unsupported op, raw view, cast, const, unsafe store,
    /// host boundary, export signature, or unlowered/declined item (either directly or through
    /// any of a `BTreeMap`'s `Iter`/`Keys`/`Values`/`IntoIter` iterator types).
    pub(super) disqualified_maps: BTreeSet<TypeId>,
    /// Map TypeIds whose `entry`, `iter_mut`, `values_mut`, or non-local/escaping `get_mut`
    /// operation requires `[v]` boxed slots for direct `V` on Tier-2 JS `Map`.
    pub(super) maps_with_mut_handle: BTreeSet<TypeId>,
    /// Map TypeIds whose `get` result (`Option<&V>`) may have its reference identity observed
    /// (must keep `[v]` boxed slots for direct `V` on Tier-2 JS `Map`).
    pub(super) maps_with_get_identity: BTreeSet<TypeId>,
    /// `HostHashMap` TypeIds observed through inlined raw `mires.map.*` ops (`new`/`len`/`has`),
    /// which assume JS `Map` representation and therefore must stay on Tier-2 (never Tier-1).
    pub(super) maps_with_inlined_raw_map: BTreeSet<TypeId>,
    /// Map TypeIds whose native iterator appears in `OpKind::Deref` or a multi-use `OpKind::Copy`,
    /// requiring snapshot `{ a, i }` iterators so shallow copies remain independent cursors.
    pub(super) maps_with_iter_copy: BTreeSet<TypeId>,
    /// `NativeMapMeta` already baked into reachable caller functions by an earlier pre-Phase-O
    /// `plan_and_commit` + Phase O inlining pass (`None` marks conflicting metas for the same map).
    pub(super) baked_native_map_meta: BTreeMap<TypeId, Option<mires_jir_ssa::repr::NativeMapMeta>>,
}

fn candidate_of(table: &TypeTable, ty: TypeId) -> Option<(RepresentationCandidate, TypeId)> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.candidate() != RepresentationCandidate::None {
        Some((desc.candidate(), peeled))
    } else {
        None
    }
}

fn deref_candidate(table: &TypeTable, ty: TypeId) -> Option<(RepresentationCandidate, TypeId)> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } = desc.kind {
        candidate_of(table, pointee)
    } else {
        candidate_of(table, peeled)
    }
}

/// Monotone per-`TypeTable` visited caches for `audit_reachable_items`.
///
/// Each `disqualified_*` set only grows during an audit pass, so once a `TypeId` (and every type
/// transitively reachable from it under a given [`TypeWalk`]) has been visited for a given
/// disqualification predicate in a given `TypeTable`, re-visiting it cannot discover any new type.
/// `contains_iter_by_value` caches the pure boolean by-value iterator containment query for the
/// pass's immutable `active_iter_types`.
#[derive(Default)]
pub(super) struct AuditTypeMemo<'a> {
    all_maps: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    all_boxes: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    iter_maps_by_value: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    iter_maps_with_adt_args: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    contains_iter_by_value: HashMap<TypeTableKey<'a>, HashMap<TypeId, bool>>,
}

#[derive(Clone, Copy)]
enum ZstPolicy {
    /// Zero-sized marker types (`PhantomData<BTreeMap<K, V>>`, `serde`'s `MapVisitor`, etc.)
    /// carry no runtime value of their type arguments and must not disqualify `BTreeMap`/`Box`.
    SkipChildren,
    /// Match [`TypeTable::visit_types`] unconditionally.
    Traverse,
}

fn for_each_walk_child(desc: &TypeDescriptor, walk: TypeWalk, mut push: impl FnMut(TypeId)) {
    let follow_ptrs = matches!(walk, TypeWalk::ThroughPointers | TypeWalk::WithAdtArgs);
    let follow_adt_args = matches!(walk, TypeWalk::WithAdtArgs);
    match &desc.kind {
        TypeKind::Tuple(elements) => {
            for &elem in elements.iter().rev() {
                push(elem);
            }
        }
        TypeKind::Array { element, .. } | TypeKind::Slice(element) | TypeKind::Pattern(element) => {
            push(*element)
        }
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            if follow_ptrs {
                push(*pointee);
            }
        }
        TypeKind::Adt { args, kind, .. } => {
            match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for field in fields.iter().rev() {
                        push(field.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants.iter().rev() {
                        for field in variant.fields.iter().rev() {
                            push(field.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            }
            if follow_adt_args {
                for &arg in args.iter().rev() {
                    push(arg);
                }
            }
        }
        TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
            for &upvar in upvars.iter().rev() {
                push(upvar);
            }
        }
        TypeKind::Coroutine(coro) => {
            for saved in coro.saved_locals.iter().rev() {
                push(saved.ty);
            }
            for &upvar in coro.upvars.iter().rev() {
                push(upvar);
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_) => {}
    }
}

/// Visits `ty` and every type transitively reachable under `walk` / `zst_policy`, skipping any
/// `TypeId` already recorded in `visited`. Because `visited` is updated only when a node and all
/// of its children are scheduled onto `stack`, skipping an already-visited node is exact whenever
/// `f` populates a monotone set.
fn visit_types_with_memo(
    table: &TypeTable,
    ty: TypeId,
    walk: TypeWalk,
    zst_policy: ZstPolicy,
    visited: &mut HashSet<TypeId>,
    f: &mut impl FnMut(TypeId),
) {
    if !visited.insert(ty) {
        return;
    }
    let mut stack = vec![ty];
    while let Some(current) = stack.pop() {
        f(current);
        let Some(descriptor) = table.get(current) else {
            continue;
        };
        if matches!(zst_policy, ZstPolicy::SkipChildren) && descriptor.layout.is_zst() {
            continue;
        }
        for_each_walk_child(descriptor, walk, |child| {
            if visited.insert(child) {
                stack.push(child);
            }
        });
    }
}

impl<'a> AuditTypeMemo<'a> {
    fn collect_boxes(&mut self, table: &'a TypeTable, ty: TypeId, out: &mut BTreeSet<TypeId>) {
        let visited = self.all_boxes.entry(TypeTableKey::of(table)).or_default();
        visit_types_with_memo(
            table,
            ty,
            TypeWalk::WithAdtArgs,
            ZstPolicy::SkipChildren,
            visited,
            &mut |current| {
                let peeled = table.peeled(current);
                if table
                    .get(peeled)
                    .is_some_and(|desc| desc.candidate() == RepresentationCandidate::Box)
                {
                    out.insert(peeled);
                }
            },
        );
    }

    fn collect_collections(
        &mut self,
        table: &'a TypeTable,
        ty: TypeId,
        out: &mut BTreeSet<TypeId>,
    ) {
        let visited = self.all_maps.entry(TypeTableKey::of(table)).or_default();
        visit_types_with_memo(
            table,
            ty,
            TypeWalk::WithAdtArgs,
            ZstPolicy::SkipChildren,
            visited,
            &mut |current| {
                if let Some((_, id)) = map::collection_kind_of(table, current) {
                    out.insert(id);
                }
            },
        );
    }

    pub(super) fn collect_iter_maps_by_value(
        &mut self,
        table: &'a TypeTable,
        ty: TypeId,
        active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
        out: &mut BTreeSet<TypeId>,
    ) {
        if active_iter_types.is_empty() {
            return;
        }
        let visited = self
            .iter_maps_by_value
            .entry(TypeTableKey::of(table))
            .or_default();
        visit_types_with_memo(
            table,
            ty,
            TypeWalk::ByValue,
            ZstPolicy::Traverse,
            visited,
            &mut |current| {
                if let Some((_, owners)) = lookup_active_iter(table, current, active_iter_types) {
                    out.extend(owners.iter().copied());
                }
            },
        );
    }

    pub(super) fn collect_iter_maps_with_adt_args(
        &mut self,
        table: &'a TypeTable,
        ty: TypeId,
        active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
        out: &mut BTreeSet<TypeId>,
    ) {
        if active_iter_types.is_empty() {
            return;
        }
        let visited = self
            .iter_maps_with_adt_args
            .entry(TypeTableKey::of(table))
            .or_default();
        visit_types_with_memo(
            table,
            ty,
            TypeWalk::WithAdtArgs,
            ZstPolicy::Traverse,
            visited,
            &mut |current| {
                if let Some((_, owners)) = lookup_active_iter(table, current, active_iter_types) {
                    out.extend(owners.iter().copied());
                }
            },
        );
    }

    pub(super) fn contains_iter_map(
        &mut self,
        table: &'a TypeTable,
        ty: TypeId,
        active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    ) -> bool {
        if active_iter_types.is_empty() {
            return false;
        }
        let cache = self
            .contains_iter_by_value
            .entry(TypeTableKey::of(table))
            .or_default();
        if let Some(&cached) = cache.get(&ty) {
            return cached;
        }
        let mut seen = HashSet::new();
        seen.insert(ty);
        let mut stack = vec![ty];
        while let Some(current) = stack.pop() {
            if let Some(&cached) = cache.get(&current) {
                if cached {
                    cache.insert(ty, true);
                    return true;
                }
                continue;
            }
            if lookup_active_iter(table, current, active_iter_types).is_some() {
                cache.insert(ty, true);
                return true;
            }
            let Some(descriptor) = table.get(current) else {
                continue;
            };
            for_each_walk_child(descriptor, TypeWalk::ByValue, |child| {
                if seen.insert(child) {
                    stack.push(child);
                }
            });
        }
        for visited in seen {
            cache.insert(visited, false);
        }
        false
    }
}

fn is_box_raw_provenance_item(item: &LinkItem, interns: &Interns) -> bool {
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    if crate_name != "alloc" && !path.starts_with("alloc::") {
        return false;
    }
    path.contains("boxed::Box")
        && (path.contains("into_raw")
            || path.contains("from_raw")
            || path.contains("into_non_null")
            || path.contains("from_non_null")
            || path.contains("leak"))
}

fn is_box_constructor_or_drop(item: &LinkItem, interns: &Interns) -> bool {
    if matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. })) {
        return true;
    }
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    (crate_name == "alloc" || path.starts_with("alloc::"))
        && (path.contains("boxed::Box::new")
            || path.contains("boxed::Box::try_new")
            || path.contains("boxed::Box::pin"))
}

fn is_box_non_zeroed_constructor(item: &LinkItem, interns: &Interns) -> bool {
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    (crate_name == "alloc" || path.starts_with("alloc::"))
        && !path.contains("zeroed")
        && (path.contains("boxed::Box::new")
            || path.contains("boxed::Box::try_new")
            || path.contains("boxed::Box::pin"))
}

fn is_alloc_backing_storage_item(item: &LinkItem, interns: &Interns) -> bool {
    if matches!(
        item.jir.semantic(),
        Some(BodySemantic::Standard(
            StandardOperation::BoxNew
                | StandardOperation::TypedAlloc
                | StandardOperation::TypedRealloc
                | StandardOperation::TypedDealloc
        ))
    ) {
        return true;
    }
    let (crate_name, path) = semantic_ops::item_origin_info(item, interns);
    if path.contains("zeroed") {
        return false;
    }
    if path.starts_with("alloc::raw_vec::") || path.starts_with("alloc::alloc::") {
        return true;
    }
    // Trait impls defined in `alloc::alloc` / `alloc::raw_vec` (e.g.
    // `<alloc::alloc::Global as alloc::alloc::ManagedAlloc<T>>::alloc_elems`,
    // `<A as alloc::alloc::ManagedAlloc<T>>::alloc_elems`). Because `ManagedAlloc` and
    // `RawVec` traits belong to `alloc`, downstream crates cannot forge these trait paths.
    if let Some((_, trait_rest)) = path.split_once(" as ") {
        if trait_rest.starts_with("alloc::alloc::") || trait_rest.starts_with("alloc::raw_vec::") {
            return true;
        }
    }
    if path.starts_with("alloc::boxed::Box::new_uninit")
        || path.starts_with("alloc::boxed::Box::try_new_uninit")
        || (path.starts_with("<alloc::boxed::Box<") && path.contains("> as core::ops::Drop>::drop"))
    {
        return true;
    }
    (crate_name == "alloc" || path.starts_with("alloc::"))
        && (path.contains("raw_vec")
            || path.starts_with("alloc::alloc::")
            || path.contains("::alloc::"))
}

/// Under `TypedHeapMode::BlkRegistered`, `StandardOperation::BoxNew` (`mires_box_new`) is still
/// intercepted inline at every direct call site whose pointee has known size and `align <= 16`
/// (`lower/js/call/typed_heap.rs`), so its fallback body is dead for those types.
fn is_intercepted_blk_box_new_item(
    heap: &crate::analysis::heap::HeapPlan,
    item: &LinkItem,
) -> bool {
    if !heap.is_blk_registered_typed_heap() {
        return false;
    }
    if !matches!(
        item.jir.semantic(),
        Some(BodySemantic::Standard(StandardOperation::BoxNew))
    ) {
        return false;
    }
    let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) else {
        return false;
    };
    if sig.arguments.len() != 1 {
        return false;
    }
    let types = &interns.types;
    let Some(elem) = ptr_pointee_unpeeled(types, sig.result) else {
        return false;
    };
    let peeled = types.peeled(elem);
    let Some(p_desc) = types.get(peeled) else {
        return false;
    };
    let (Some(_size), Some(p_align)) = (p_desc.layout.size(), p_desc.layout.align()) else {
        return false;
    };
    p_align <= 16
        && types
            .get(elem)
            .and_then(|d| d.layout.align())
            .is_none_or(|a| a <= 16)
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct AuditItemRole {
    box_internal: bool,
    box_constructor: bool,
    alloc_backing_storage: bool,
}

fn const_tree_is_map_free(
    tree: &ConstTree,
    types: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    table: &BTreeMap<JsName, LinkItem>,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    depth: u32,
) -> bool {
    if depth >= 16 {
        return false;
    }
    if is_direct_map_or_iter(types, ty, active_iter_types) {
        return false;
    }
    let peeled = types.peeled(ty);
    match tree {
        ConstTree::Unit | ConstTree::Scalar { .. } | ConstTree::Str(_) => true,
        ConstTree::SliceAddress { length: 0, .. } => true,
        ConstTree::Variant { variant, fields } => {
            if fields.is_empty() {
                return true;
            }
            let Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) = types.get(peeled).map(|d| &d.kind)
            else {
                return false;
            };
            let Some(vdesc) = variants.get(*variant) else {
                return false;
            };
            if vdesc.fields.len() != fields.len() {
                return false;
            }
            fields.iter().zip(&vdesc.fields).all(|(f_tree, f_desc)| {
                const_tree_is_map_free(
                    f_tree,
                    types,
                    interns,
                    f_desc.ty,
                    table,
                    active_iter_types,
                    depth + 1,
                )
            })
        }
        ConstTree::Aggregate(fields) => {
            if fields.is_empty() {
                return true;
            }
            match types.get(peeled).map(|d| &d.kind) {
                Some(TypeKind::Tuple(elems)) if elems.len() == fields.len() => {
                    fields.iter().zip(elems).all(|(f_tree, &elem_ty)| {
                        const_tree_is_map_free(
                            f_tree,
                            types,
                            interns,
                            elem_ty,
                            table,
                            active_iter_types,
                            depth + 1,
                        )
                    })
                }
                Some(TypeKind::Array { element, .. }) => fields.iter().all(|f_tree| {
                    const_tree_is_map_free(
                        f_tree,
                        types,
                        interns,
                        *element,
                        table,
                        active_iter_types,
                        depth + 1,
                    )
                }),
                Some(TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                }) => {
                    if sfields.len() != fields.len() {
                        return false;
                    }
                    fields.iter().zip(sfields).all(|(f_tree, f_desc)| {
                        const_tree_is_map_free(
                            f_tree,
                            types,
                            interns,
                            f_desc.ty,
                            table,
                            active_iter_types,
                            depth + 1,
                        )
                    })
                }
                _ => false,
            }
        }
        ConstTree::Slice(elems) => {
            if elems.is_empty() {
                return true;
            }
            let elem_ty = match types.get(peeled).map(|d| &d.kind) {
                Some(TypeKind::Slice(e)) => Some(*e),
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => match types.get(types.peeled(*pointee)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e)) => Some(*e),
                    _ => None,
                },
                _ => None,
            };
            let Some(elem_ty) = elem_ty else {
                return false;
            };
            elems.iter().all(|e_tree| {
                const_tree_is_map_free(
                    e_tree,
                    types,
                    interns,
                    elem_ty,
                    table,
                    active_iter_types,
                    depth + 1,
                )
            })
        }
        ConstTree::Reference(inner) => {
            let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
                types.get(peeled).map(|d| &d.kind)
            else {
                return false;
            };
            const_tree_is_map_free(
                inner,
                types,
                interns,
                *pointee,
                table,
                active_iter_types,
                depth + 1,
            )
        }
        ConstTree::Global {
            target: GlobalReference::Function(_),
            offset: 0,
        } => true,
        ConstTree::Global {
            target: GlobalReference::Static(stat),
            offset: 0,
        } => {
            let Some(static_str) = interns.str(stat.link_name) else {
                return false;
            };
            let Some(static_item) = table.get(static_str) else {
                return false;
            };
            let (Some(static_body), Some(static_interns)) = (
                static_item.jir.body().and_then(Body::as_static),
                static_item.jir.interns(),
            ) else {
                return false;
            };
            if static_body.mutable {
                return false;
            }
            const_tree_is_map_free(
                &static_body.init,
                &static_interns.types,
                static_interns,
                static_body.ty,
                table,
                active_iter_types,
                depth + 1,
            )
        }
        // Fail closed on addresses, non-empty slice addresses, non-zero/type globals, static
        // projections, const slots, and trait-object consts.
        ConstTree::Address(_)
        | ConstTree::SliceAddress { .. }
        | ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. }
        | ConstTree::ConstSlot { .. }
        | ConstTree::Dyn { .. } => false,
    }
}

fn collect_const_tree_links<'a>(
    tree: &ConstTree,
    interns: &'a Interns,
    out: &mut BTreeSet<&'a str>,
) {
    match tree {
        ConstTree::Global { target, .. } => {
            if let Some(s) = target.link_name().and_then(|id| interns.str(id)) {
                out.insert(s);
            }
        }
        ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
            if let Some(s) = interns.str(target.link_name) {
                out.insert(s);
            }
        }
        ConstTree::Dyn { data, vtable, .. } => {
            if let Some(s) = interns.str(*vtable) {
                out.insert(s);
            }
            collect_const_tree_links(data, interns, out);
        }
        ConstTree::Reference(inner) => collect_const_tree_links(inner, interns, out),
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => {
            for f in fields {
                collect_const_tree_links(f, interns, out);
            }
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {}
    }
}

/// Walks transparent single-field wrappers step-by-step until an unpeeled active auxiliary
/// iterator/entry `TypeId` matches, keeping transparent stdlib wrappers (`Keys`, `Values`,
/// `hash_set::Iter`) distinct from their shared inner `hash_map::Iter` while still matching
/// user transparent wrappers such as `Copied<Keys>` or `ManuallyDrop<Iter>`.
fn lookup_active_iter<'a>(
    table: &TypeTable,
    mut ty: TypeId,
    active_iter_types: &'a BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> Option<(TypeId, &'a BTreeSet<TypeId>)> {
    if active_iter_types.is_empty() {
        return None;
    }
    for _ in 0..16 {
        if let Some(owners) = active_iter_types.get(&ty) {
            return Some((ty, owners));
        }
        let next = table.get(ty)?.js.transparent?.ty;
        if next == ty {
            break;
        }
        ty = next;
    }
    None
}

fn deref_iter_maps<'a>(
    table: &TypeTable,
    ty: TypeId,
    active_iter_types: &'a BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> Option<&'a BTreeSet<TypeId>> {
    if let Some((_, owners)) = lookup_active_iter(table, ty, active_iter_types) {
        return Some(owners);
    }
    let peeled = table.peeled(ty);
    if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
        table.get(peeled)?.kind
    {
        lookup_active_iter(table, pointee, active_iter_types).map(|(_, owners)| owners)
    } else {
        None
    }
}

fn supported_item_active_in_maps(
    info: SupportedMapItem,
    maps: &BTreeMap<TypeId, MapPlanEntry>,
    iter_to_maps: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    match info.aux_ty {
        Some(aux_ty) => iter_to_maps.get(&aux_ty).is_some_and(|owners| {
            owners
                .iter()
                .any(|o| maps.get(o).is_some_and(MapPlanEntry::is_active))
        }),
        None => maps.get(&info.map_ty).is_some_and(MapPlanEntry::is_active),
    }
}

/// BFS from program roots within `live`, treating every `supported_map_items` entry whose
/// collection `TypeId` is still in `active_maps` as an opaque terminal (since replacing its body
/// with a JS `Map` / `Set` operation drops its internal Rust implementation callees), while still
/// Collects dead `typed_swap_nonoverlapping` intrinsic fallbacks (`core::ptr::swap_nonoverlapping`)
/// that `lower/js/intrinsics.rs` unconditionally lowers inline via `self.typed_swap()?` and never
/// calls, unless `func` also references the same symbol directly.
fn collect_dead_inline_intrinsic_fallbacks<'a>(
    func: &Func,
    interns: &'a Interns,
) -> BTreeSet<&'a str> {
    let mut dead: BTreeSet<&'a str> = BTreeSet::new();
    let mut live_in_func: BTreeSet<&'a str> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Intrinsic {
                    name: iname,
                    fallback: Some(d),
                    ..
                } if IntrinsicId::from_interns(interns, *iname)
                    == IntrinsicId::TypedSwapNonOverlapping =>
                {
                    if let Some(s) = interns.str(d.link_name) {
                        dead.insert(s);
                    }
                }
                OpKind::Intrinsic {
                    fallback: Some(d), ..
                } => {
                    if let Some(s) = interns.str(d.link_name) {
                        live_in_func.insert(s);
                    }
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => {
                    if let Some(s) = interns.str(*link_name) {
                        live_in_func.insert(s);
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if let Some(s) = interns.str(target.link_name) {
                        live_in_func.insert(s);
                    }
                }
                OpKind::Const(tree) => {
                    collect_const_tree_links(tree, interns, &mut live_in_func);
                }
                OpKind::VtableEq { vtable, .. } => {
                    if let Some(s) = interns.str(*vtable) {
                        live_in_func.insert(s);
                    }
                }
                OpKind::Intrinsic { .. }
                | OpKind::Call { .. }
                | OpKind::Drop { .. }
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
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_) => {}
            }
            if let Some(res) = op.result {
                if let Some(ty) = func.values.get(res).map(|v| interns.types.peeled(v.ty)) {
                    if let Some(TypeKind::FnDef {
                        instance: Some(r), ..
                    }) = interns.types.get(ty).map(|d| &d.kind)
                    {
                        if let Some(s) = interns.str(r.link_name) {
                            live_in_func.insert(s);
                        }
                    }
                }
            }
        }
    }
    dead.retain(|s| !live_in_func.contains(s));
    dead
}

/// Enqueues direct calls and drop glues spliced into `func` by pre-B1 inlining.
fn enqueue_direct_func_targets(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    seen: &mut BTreeSet<JsName>,
    queue: &mut VecDeque<JsName>,
) {
    for block in &func.blocks {
        for op in block.all_ops() {
            let direct_name = match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => interns.str(*link_name),
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => interns.str(target.link_name),
                OpKind::Call { .. }
                | OpKind::Drop { .. }
                | OpKind::Const(_)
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
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::VtableEq { .. } => None,
            };
            if let Some(target_str) = direct_name {
                if let Some(target) = live.get(target_str) {
                    if table.get(target).is_some_and(|callee| {
                        crate::analysis::heap::is_dead_native_hook_item(heap, callee)
                    }) {
                        continue;
                    }
                    if seen.insert(target.clone()) {
                        queue.push_back(target.clone());
                    }
                }
            }
        }
    }
}

/// Computes items reachable from program roots without descending into active native-collection
/// method bodies (whose Rust internals are replaced by JS `Map`/`Set` lowering), while still
/// traversing any resolved element `DropGlue(V)` that replaced `clear`/`drop` bodies call.
pub(super) fn user_reachable_excluding_maps<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    maps: &BTreeMap<TypeId, MapPlanEntry>,
    iter_to_maps: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> BTreeSet<JsName> {
    let extra_roots = cx.opts.roots();
    let heap = cx.heap;
    let drop_glue = cx.drop_glue;
    let mut queue: VecDeque<JsName> = live
        .iter()
        .filter(|name| {
            table.get(*name).is_some_and(|item| {
                item.linkage.is_root() || extra_roots.iter().any(|root| root == name.as_str())
            })
        })
        .cloned()
        .collect();
    if queue.is_empty() {
        // Synthetic test tables without explicit root linkage: seed with non-replaced items.
        queue.extend(
            live.iter()
                .filter(|name| {
                    !supported_map_items.get(*name).is_some_and(|info| {
                        supported_item_active_in_maps(*info, maps, iter_to_maps)
                    })
                })
                .cloned(),
        );
        if queue.is_empty() {
            queue.extend(live.iter().cloned());
        }
    }

    let mut seen: BTreeSet<JsName> = queue.iter().cloned().collect();
    while let Some(name) = queue.pop_front() {
        // Replaced collection bodies do not execute their Rust internals, but still invoke any
        // resolved custom element `DropGlue`.
        if let Some(&info) = supported_map_items.get(&name) {
            if supported_item_active_in_maps(info, maps, iter_to_maps) {
                match info.aux_ty {
                    Some(aux_ty) => {
                        if let Some(owners) = iter_to_maps.get(&aux_ty) {
                            for owner in owners {
                                if let Some(glue) =
                                    maps.get(owner).and_then(MapPlanEntry::active_drop_glue)
                                {
                                    if live.contains(glue) && seen.insert(glue.clone()) {
                                        queue.push_back(glue.clone());
                                    }
                                }
                            }
                        }
                    }
                    None => {
                        if let Some(glue) = maps
                            .get(&info.map_ty)
                            .and_then(MapPlanEntry::active_drop_glue)
                        {
                            if live.contains(glue) && seen.insert(glue.clone()) {
                                queue.push_back(glue.clone());
                            }
                        }
                    }
                }
                continue;
            }
        }
        let Some(item) = table.get(&name) else {
            continue;
        };
        if crate::analysis::heap::is_dead_native_hook_item(heap, item) {
            continue;
        }
        // Under `heap.native_vec_enabled`, `DropGlue(Vec<T, Global>)` runs a native JS loop over
        // `vec.buf[0..vec.len]` calling only `DropGlue(T)` — its Rust `RawVec::deallocate` body is
        // dead and must not disqualify collections stored inside `T`.
        if let Some(elem_ty) = crate::analysis::heap::native_vec_drop_glue_elem(heap, item) {
            let peeled_elem_ty = item
                .jir
                .interns()
                .map_or(elem_ty, |interns| interns.types.peeled(elem_ty));
            if let Some(elem_glue) = drop_glue
                .get(&elem_ty)
                .or_else(|| drop_glue.get(&peeled_elem_ty))
            {
                if let Some(target) = live.get(elem_glue.as_str()) {
                    if seen.insert(target.clone()) {
                        queue.push_back(target.clone());
                    }
                }
            }
            continue;
        }
        if let (Some(vtable), Some(interns)) = (
            item.jir.body().and_then(Body::as_vtable),
            item.jir.interns(),
        ) {
            let mut enqueue_link = |link: Option<&str>| {
                if let Some(target_str) = link {
                    if let Some(target) = live.get(target_str) {
                        if seen.insert(target.clone()) {
                            queue.push_back(target.clone());
                        }
                    }
                }
            };
            if let Some(drop_glue) = &vtable.drop_in_place {
                enqueue_link(interns.str(drop_glue.link_name));
            }
            for method in &vtable.methods {
                let link = match method {
                    VtableMethod::Method(r) => interns.str(r.link_name),
                    VtableMethod::TraitVPtr(s) => interns.str(*s),
                    VtableMethod::Vacant => None,
                };
                enqueue_link(link);
            }
        }
        let dead_inline_intrinsic_fallbacks =
            if let (Some(Ok(func)), Some(interns)) = (funcs.get(&name), item.jir.interns()) {
                collect_dead_inline_intrinsic_fallbacks(func.borrow(), interns)
            } else {
                BTreeSet::new()
            };
        for referenced in &item.refs {
            if dead_inline_intrinsic_fallbacks.contains(referenced.as_str()) {
                continue;
            }
            if live.contains(referenced) {
                if table.get(referenced).is_some_and(|callee| {
                    crate::analysis::heap::is_dead_native_hook_item(heap, callee)
                }) {
                    continue;
                }
                if seen.insert(referenced.clone()) {
                    queue.push_back(referenced.clone());
                }
            }
        }
        if let (Some(Ok(func)), Some(interns)) = (funcs.get(&name), item.jir.interns()) {
            enqueue_direct_func_targets(
                func.borrow(),
                interns,
                table,
                live,
                heap,
                &mut seen,
                &mut queue,
            );
        }
    }
    seen
}

/// Shared read-only tables and active candidate sets for one fixpoint iteration of
/// [`audit_reachable_items`].
struct AuditReachContext<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    reachable: &'a BTreeSet<JsName>,
    heap: &'a crate::analysis::heap::HeapPlan,
    supported_map_items: &'a BTreeMap<JsName, SupportedMapItem>,
    active_maps: &'a BTreeSet<TypeId>,
    active_iter_types: &'a BTreeMap<TypeId, BTreeSet<TypeId>>,
}

impl<'a, F> AuditReachContext<'a, F> {
    fn item_is_audited_callable(&self, target_str: &str) -> bool {
        let Some(target) = self.reachable.get(target_str) else {
            return false;
        };
        if self
            .supported_map_items
            .get(target)
            .is_some_and(|info| info.is_active_in(self.active_maps, self.active_iter_types))
        {
            return true;
        }
        if self.table.get(target).is_some_and(|item| {
            crate::analysis::heap::is_dead_native_hook_item(self.heap, item)
                || is_intercepted_blk_box_new_item(self.heap, item)
                || crate::analysis::heap::native_vec_drop_glue_elem(self.heap, item).is_some()
        }) {
            return true;
        }
        self.funcs.get(target).is_some_and(Result::is_ok)
    }

    fn vtable_is_audited(&self, vtable_name: &JsName, visited: &mut BTreeSet<JsName>) -> bool {
        let Some(item) = self.table.get(vtable_name) else {
            return false;
        };
        let (Some(vtable), Some(interns)) = (
            item.jir.body().and_then(Body::as_vtable),
            item.jir.interns(),
        ) else {
            return false;
        };
        let types = &interns.types;
        if lookup_active_iter(types, vtable.concrete, self.active_iter_types).is_some() {
            return false;
        }
        if let Some(drop_glue) = &vtable.drop_in_place {
            let Some(target_str) = interns.str(drop_glue.link_name) else {
                return false;
            };
            if !self.item_is_audited_callable(target_str) {
                return false;
            }
        }
        for method in &vtable.methods {
            match method {
                VtableMethod::Vacant => {}
                VtableMethod::Method(r) => {
                    let Some(target_str) = interns.str(r.link_name) else {
                        return false;
                    };
                    if !self.item_is_audited_callable(target_str) {
                        return false;
                    }
                }
                VtableMethod::TraitVPtr(super_s) => {
                    let Some(super_str) = interns.str(*super_s) else {
                        return false;
                    };
                    let Some(super_name) = self.reachable.get(super_str) else {
                        return false;
                    };
                    if visited.insert(super_name.clone())
                        && !self.vtable_is_audited(super_name, visited)
                    {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Closed-world `FnPtr` audit result built in Pass 0 of [`audit_reachable_items`].
#[derive(Default)]
pub(super) struct FnPtrAudit {
    all_unaudited: bool,
    audited: BTreeSet<TypeId>,
    unaudited: BTreeSet<TypeId>,
}

impl FnPtrAudit {
    fn is_sig_audited(&self, types: &TypeTable, signature: TypeId) -> bool {
        if self.all_unaudited {
            return false;
        }
        let sig_p = types.peeled(signature);
        matches!(
            types.get(sig_p).map(|d| &d.kind),
            Some(TypeKind::FnPtr { .. })
        ) && self.audited.contains(&sig_p)
            && !self.unaudited.contains(&sig_p)
    }

    fn propagate_subtypes(&mut self, subtype_edges: &BTreeMap<TypeId, BTreeSet<TypeId>>) {
        if subtype_edges.is_empty() {
            return;
        }
        let mut work: VecDeque<TypeId> = self
            .audited
            .iter()
            .chain(self.unaudited.iter())
            .copied()
            .collect();
        while let Some(src) = work.pop_front() {
            let src_audited = self.audited.contains(&src);
            let src_unaudited = self.unaudited.contains(&src);
            if let Some(dsts) = subtype_edges.get(&src) {
                for &dst in dsts {
                    let mut changed = false;
                    if src_audited && self.audited.insert(dst) {
                        changed = true;
                    }
                    if src_unaudited && self.unaudited.insert(dst) {
                        changed = true;
                    }
                    if changed {
                        work.push_back(dst);
                    }
                }
            }
        }
    }
}

fn collect_fn_ptrs_in_ty(types: &TypeTable, root_ty: TypeId, out: &mut BTreeSet<TypeId>) {
    let mut visited = HashSet::new();
    visit_types_with_memo(
        types,
        root_ty,
        TypeWalk::WithAdtArgs,
        ZstPolicy::Traverse,
        &mut visited,
        &mut |current| {
            let peeled = types.peeled(current);
            if matches!(
                types.get(peeled).map(|d| &d.kind),
                Some(TypeKind::FnPtr { .. })
            ) {
                out.insert(peeled);
            }
        },
    );
}

struct FnPtrConstAuditor<'a> {
    types: &'a TypeTable,
    interns: &'a Interns,
    is_audited_fn_ptr_target: &'a dyn Fn(&str) -> bool,
    out: &'a mut FnPtrAudit,
}

impl FnPtrConstAuditor<'_> {
    fn audit(&mut self, tree: &ConstTree, ty: TypeId, depth: u32) {
        if depth >= 16 {
            collect_fn_ptrs_in_ty(self.types, ty, &mut self.out.unaudited);
            return;
        }
        let peeled = self.types.peeled(ty);
        if let Some(TypeKind::Adt {
            kind: AdtKind::Union { .. },
            ..
        }) = self.types.get(peeled).map(|d| &d.kind)
        {
            if !matches!(tree, ConstTree::Unit)
                && !matches!(tree, ConstTree::Aggregate(fields) if fields.is_empty())
            {
                collect_fn_ptrs_in_ty(self.types, ty, &mut self.out.unaudited);
            }
            return;
        }
        if matches!(
            self.types.get(peeled).map(|d| &d.kind),
            Some(TypeKind::FnPtr { .. })
        ) {
            if let ConstTree::Global {
                target: GlobalReference::Function(r),
                offset: 0,
            } = tree
            {
                if self
                    .interns
                    .str(r.link_name)
                    .is_some_and(self.is_audited_fn_ptr_target)
                {
                    self.out.audited.insert(peeled);
                } else {
                    self.out.unaudited.insert(peeled);
                }
            } else {
                self.out.unaudited.insert(peeled);
            }
            return;
        }
        if matches!(tree, ConstTree::Unit) {
            return;
        }
        match tree {
            ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::Global { .. } => {
                collect_fn_ptrs_in_ty(self.types, ty, &mut self.out.unaudited);
            }
            ConstTree::Aggregate(fields) => match self.types.get(peeled).map(|d| &d.kind) {
                Some(TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                }) if sfields.len() == fields.len() => {
                    for (sub, fd) in fields.iter().zip(sfields) {
                        self.audit(sub, fd.ty, depth + 1);
                    }
                }
                Some(TypeKind::Tuple(elems)) if elems.len() == fields.len() => {
                    for (sub, &et) in fields.iter().zip(elems) {
                        self.audit(sub, et, depth + 1);
                    }
                }
                Some(TypeKind::Array { element, .. }) => {
                    for sub in fields {
                        self.audit(sub, *element, depth + 1);
                    }
                }
                _ => collect_fn_ptrs_in_ty(self.types, ty, &mut self.out.unaudited),
            },
            ConstTree::Variant { variant, fields } => {
                if let Some(TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                }) = self.types.get(peeled).map(|d| &d.kind)
                {
                    if let Some(vdesc) = variants.get(*variant) {
                        if vdesc.fields.len() == fields.len() {
                            for (sub, fd) in fields.iter().zip(&vdesc.fields) {
                                self.audit(sub, fd.ty, depth + 1);
                            }
                            return;
                        }
                    }
                }
                collect_fn_ptrs_in_ty(self.types, ty, &mut self.out.unaudited);
            }
            ConstTree::Slice(elems) => match self.types.get(peeled).map(|d| &d.kind) {
                Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => {
                    for sub in elems {
                        self.audit(sub, *elem, depth + 1);
                    }
                }
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => {
                    let elem = match self.types.get(self.types.peeled(*pointee)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                        _ => *pointee,
                    };
                    for sub in elems {
                        self.audit(sub, elem, depth + 1);
                    }
                }
                _ => collect_fn_ptrs_in_ty(self.types, ty, &mut self.out.unaudited),
            },
            ConstTree::ConstSlot { elements, .. } => {
                match self.types.get(peeled).map(|d| &d.kind) {
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => {
                        let elem =
                            match self.types.get(self.types.peeled(*pointee)).map(|d| &d.kind) {
                                Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                                _ => *pointee,
                            };
                        for sub in elements {
                            self.audit(sub, elem, depth + 1);
                        }
                    }
                    _ => collect_fn_ptrs_in_ty(self.types, ty, &mut self.out.unaudited),
                }
            }
            ConstTree::Reference(inner) => match self.types.get(peeled).map(|d| &d.kind) {
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => {
                    self.audit(inner, *pointee, depth + 1);
                }
                _ => collect_fn_ptrs_in_ty(self.types, ty, &mut self.out.unaudited),
            },
            ConstTree::Dyn { data, concrete, .. } => {
                self.audit(data, *concrete, depth + 1);
            }
            ConstTree::Unit => {}
        }
    }
}

struct FnPtrFuncAuditor<'a, F> {
    ctx: &'a AuditReachContext<'a, F>,
    audited_traits: &'a BTreeSet<DefinitionId>,
    unaudited_traits: &'a BTreeSet<DefinitionId>,
    out: &'a mut FnPtrAudit,
    subtype_edges: &'a mut BTreeMap<TypeId, BTreeSet<TypeId>>,
}

impl<F: std::borrow::Borrow<Func>> FnPtrFuncAuditor<'_, F> {
    fn is_audited_fn_ptr_target(&self, target_str: &str) -> bool {
        // Never admit reified native collection methods as Tier-B FnPtr targets so indirect calls
        // cannot bypass `Get` / `GetMut` escape tracking.
        self.ctx.item_is_audited_callable(target_str)
            && !self.ctx.supported_map_items.contains_key(target_str)
    }

    fn audit_const_tree(&mut self, tree: &ConstTree, ty: TypeId, interns: &Interns) {
        let ctx = self.ctx;
        let check = |target_str: &str| {
            ctx.item_is_audited_callable(target_str)
                && !ctx.supported_map_items.contains_key(target_str)
        };
        FnPtrConstAuditor {
            types: &interns.types,
            interns,
            is_audited_fn_ptr_target: &check,
            out: self.out,
        }
        .audit(tree, ty, 0);
    }

    fn audit_op(&mut self, func: &Func, interns: &Interns, op: &Op) {
        let types = &interns.types;
        let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
        let res_ty = op.result.and_then(val_ty);
        let taint_args_and_res = |args: &[ValueId], unaudited: &mut BTreeSet<TypeId>| {
            for &a in args {
                if let Some(ty) = val_ty(a) {
                    collect_fn_ptrs_in_ty(types, ty, unaudited);
                }
            }
            if let Some(ty) = res_ty {
                collect_fn_ptrs_in_ty(types, ty, unaudited);
            }
        };
        match &op.kind {
            OpKind::Const(tree) => {
                if let Some(ty) = res_ty {
                    self.audit_const_tree(tree, ty, interns);
                }
            }
            OpKind::Cast { kind, from, to, .. } => match kind {
                CastKind::PointerCoercion => {
                    let to_p = types.peeled(*to);
                    if matches!(
                        types.get(to_p).map(|d| &d.kind),
                        Some(TypeKind::FnPtr { .. })
                    ) {
                        let target_ok = match types.get(types.peeled(*from)).map(|d| &d.kind) {
                            Some(
                                TypeKind::FnDef {
                                    instance: Some(r), ..
                                }
                                | TypeKind::Closure {
                                    fn_pointer_shim: Some(r),
                                    ..
                                },
                            ) => interns
                                .str(r.link_name)
                                .is_some_and(|s| self.is_audited_fn_ptr_target(s)),
                            _ => false,
                        };
                        if target_ok {
                            self.out.audited.insert(to_p);
                        } else {
                            self.out.unaudited.insert(to_p);
                        }
                    }
                }
                CastKind::Subtype => {
                    let fp = types.peeled(*from);
                    let tp = types.peeled(*to);
                    if fp != tp {
                        let from_is_fnptr =
                            matches!(types.get(fp).map(|d| &d.kind), Some(TypeKind::FnPtr { .. }));
                        let to_is_fnptr =
                            matches!(types.get(tp).map(|d| &d.kind), Some(TypeKind::FnPtr { .. }));
                        if from_is_fnptr && to_is_fnptr {
                            self.subtype_edges.entry(fp).or_default().insert(tp);
                        } else {
                            collect_fn_ptrs_in_ty(types, *to, &mut self.out.unaudited);
                        }
                    }
                }
                CastKind::Transmute
                | CastKind::FnPtrToPtr
                | CastKind::PtrToPtr
                | CastKind::PointerWithExposedProvenance => {
                    collect_fn_ptrs_in_ty(types, *from, &mut self.out.unaudited);
                    collect_fn_ptrs_in_ty(types, *to, &mut self.out.unaudited);
                }
                // Scalar casts, pointer-to-int provenance exposure, and dyn upcasts
                // cannot synthesize a `FnPtr`.
                CastKind::PointerExposeProvenance
                | CastKind::IntToInt
                | CastKind::FloatToInt
                | CastKind::FloatToFloat
                | CastKind::IntToFloat
                | CastKind::DynUpcast { .. } => {}
            },
            OpKind::Intrinsic {
                name: iname,
                types: targs,
                args,
                ..
            } => {
                if IntrinsicId::from_interns(interns, *iname).is_transmute() {
                    for &ty in targs {
                        collect_fn_ptrs_in_ty(types, ty, &mut self.out.unaudited);
                    }
                    taint_args_and_res(args, &mut self.out.unaudited);
                }
            }
            OpKind::Host { args, .. } => taint_args_and_res(args, &mut self.out.unaudited),
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                let taints_fn_ptrs = if semantic.is_host() {
                    true
                } else {
                    match callee {
                        RCallee::Foreign { .. } | RCallee::Runtime { .. } => true,
                        RCallee::Direct { link_name, .. } => !interns
                            .str(*link_name)
                            .is_some_and(|s| self.ctx.item_is_audited_callable(s)),
                        RCallee::Virtual { receiver, .. } => {
                            !virtual_receiver_principal(types, *receiver).is_some_and(|t| {
                                self.audited_traits.contains(&t)
                                    && !self.unaudited_traits.contains(&t)
                            })
                        }
                        RCallee::Indirect { .. } | RCallee::Nop => false,
                    }
                };
                if taints_fn_ptrs {
                    taint_args_and_res(args, &mut self.out.unaudited);
                }
            }
            // Fail closed if an ABI-flattened spill register carries a `FnPtr`.
            OpKind::SpillRead(_) => {
                if let Some(ty) = res_ty {
                    collect_fn_ptrs_in_ty(types, ty, &mut self.out.unaudited);
                }
            }
            OpKind::SpillWrite { v, .. } => {
                if let Some(ty) = val_ty(*v) {
                    collect_fn_ptrs_in_ty(types, ty, &mut self.out.unaudited);
                }
            }
            // Data-moving, structural, arithmetic, and map ops only propagate already
            // materialized `FnPtr` values without forging new targets.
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
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => {}
        }
    }
}

impl<F: std::borrow::Borrow<Func>> AuditReachContext<'_, F> {
    fn compute_fn_ptr_audit(
        &self,
        audited_vtable_names: &BTreeSet<JsName>,
        audited_traits: &BTreeSet<DefinitionId>,
        unaudited_traits: &BTreeSet<DefinitionId>,
    ) -> FnPtrAudit {
        let mut out = FnPtrAudit::default();
        let mut subtype_edges: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();
        let mut auditor = FnPtrFuncAuditor {
            ctx: self,
            audited_traits,
            unaudited_traits,
            out: &mut out,
            subtype_edges: &mut subtype_edges,
        };

        for name in self.reachable {
            let Some(item) = self.table.get(name) else {
                auditor.out.all_unaudited = true;
                return out;
            };
            let Some(interns) = item.jir.interns() else {
                if item.kind == crate::item::ItemKind::Fn {
                    auditor.out.all_unaudited = true;
                    return out;
                }
                continue;
            };
            let types = &interns.types;

            if item.linkage.is_exported() || item.linkage.is_root() {
                if let Some(body) = item.jir.body_ref() {
                    if let Some(sig) = body.fn_signature() {
                        for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                            collect_fn_ptrs_in_ty(types, ty, &mut auditor.out.unaudited);
                        }
                    } else if let Some(st) = body.as_static() {
                        collect_fn_ptrs_in_ty(types, st.ty, &mut auditor.out.unaudited);
                    } else if let Some(vt) = body.as_vtable() {
                        collect_fn_ptrs_in_ty(types, vt.concrete, &mut auditor.out.unaudited);
                    }
                }
            }

            if self
                .supported_map_items
                .get(name)
                .is_some_and(|info| info.is_active_in(self.active_maps, self.active_iter_types))
                || crate::analysis::heap::is_dead_native_hook_item(self.heap, item)
                || crate::analysis::heap::native_vec_drop_glue_elem(self.heap, item).is_some()
                || audited_vtable_names.contains(name)
            {
                continue;
            }

            let func: &Func = match self.funcs.get(name) {
                Some(Ok(func)) => func.borrow(),
                _ => {
                    match item.jir.body() {
                        Some(Body::Static(st)) => {
                            auditor.audit_const_tree(&st.init, st.ty, interns)
                        }
                        Some(Body::Vtable(vt)) => {
                            collect_fn_ptrs_in_ty(types, vt.concrete, &mut auditor.out.unaudited);
                        }
                        Some(Body::Function(fn_body)) => {
                            for &ty in fn_body
                                .signature
                                .arguments
                                .iter()
                                .chain(std::iter::once(&fn_body.signature.result))
                                .chain(fn_body.locals.iter().map(|l| &l.ty))
                            {
                                collect_fn_ptrs_in_ty(types, ty, &mut auditor.out.unaudited);
                            }
                        }
                        None if item.kind == crate::item::ItemKind::Fn => {
                            auditor.out.all_unaudited = true;
                            return out;
                        }
                        None => {}
                    }
                    continue;
                }
            };

            let reached = crate::analysis::byte_views::reachable_blocks(func, types);
            for (bi, block) in func.blocks.iter().enumerate() {
                if !reached.contains(&RBlockId(bi as u32)) {
                    continue;
                }
                for op in block.all_ops() {
                    auditor.audit_op(func, interns, op);
                }
            }
        }

        out.propagate_subtypes(&subtype_edges);
        out
    }
}

/// Builds a map from block parameters of single-predecessor blocks to their sole incoming edge arg.
fn build_single_pred_params(func: &Func) -> BTreeMap<ValueId, ValueId> {
    let n = func.blocks.len();
    let mut pred_count: Vec<u32> = vec![0; n];
    let mut single_edge: Vec<Option<(usize, usize)>> = vec![None; n];
    for (bi, block) in func.blocks.iter().enumerate() {
        for (ei, (target, _)) in block.term.edges().into_iter().enumerate() {
            let ti = target.0 as usize;
            if let Some(cnt) = pred_count.get_mut(ti) {
                *cnt = cnt.saturating_add(1);
                if *cnt == 1 {
                    single_edge[ti] = Some((bi, ei));
                } else {
                    single_edge[ti] = None;
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    for (ti, edge) in single_edge.into_iter().enumerate() {
        let Some((src_bi, ei)) = edge else {
            continue;
        };
        let params = &func.blocks[RBlockId(ti as u32)].params;
        if params.is_empty() {
            continue;
        }
        let edges = func.blocks[RBlockId(src_bi as u32)].term.edges();
        if let Some((_, args)) = edges.get(ei) {
            for (&param, &arg) in params.iter().zip(args.iter()) {
                out.insert(param, arg);
            }
        }
    }
    out
}

/// Tier-A local constant-target resolution for `RCallee::Indirect { function, .. }`: traces
/// `function` through `Copy`/`Move`/`Cast(PointerCoercion|Subtype)` and single-predecessor block
/// parameters to a known constant function symbol.
fn resolve_indirect_fn_target<'a>(
    func: &Func,
    types: &TypeTable,
    interns: &'a Interns,
    def_map: &[Option<&OpKind>],
    single_pred_params: &BTreeMap<ValueId, ValueId>,
    function: ValueId,
) -> Option<&'a str> {
    let mut cur = function;
    let mut visited = BTreeSet::new();
    for _ in 0..16 {
        if !visited.insert(cur) {
            return None;
        }
        if let Some(ty) = func.values.get(cur).map(|d| types.peeled(d.ty)) {
            if let Some(TypeKind::FnDef {
                instance: Some(r), ..
            }) = types.get(ty).map(|d| &d.kind)
            {
                return interns.str(r.link_name);
            }
        }
        match def_map.get(cur.0 as usize).copied().flatten() {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => {
                cur = *src;
            }
            Some(OpKind::Cast {
                kind: CastKind::PointerCoercion | CastKind::Subtype,
                v,
                from,
                ..
            }) => match types.get(types.peeled(*from)).map(|d| &d.kind) {
                Some(
                    TypeKind::FnDef {
                        instance: Some(r), ..
                    }
                    | TypeKind::Closure {
                        fn_pointer_shim: Some(r),
                        ..
                    },
                ) => return interns.str(r.link_name),
                _ => cur = *v,
            },
            Some(OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(r),
                offset: 0,
            })) => {
                return interns.str(r.link_name);
            }
            None => {
                let &incoming = single_pred_params.get(&cur)?;
                cur = incoming;
            }
            _ => return None,
        }
    }
    None
}

pub(super) fn audit_reachable_items<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    supported_map_items: &BTreeMap<JsName, SupportedMapItem>,
    active_maps: &BTreeSet<TypeId>,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> TypeAudit {
    let ctx = AuditReachContext {
        table,
        funcs,
        reachable,
        heap,
        supported_map_items,
        active_maps,
        active_iter_types,
    };
    let mut audit = TypeAudit::default();
    let mut memo = AuditTypeMemo::default();
    let mut audited_vtables: BTreeSet<(TypeId, Option<DefinitionId>)> = BTreeSet::new();
    let mut audited_vtable_names: BTreeSet<JsName> = BTreeSet::new();
    let mut audited_traits: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut unaudited_traits: BTreeSet<DefinitionId> = BTreeSet::new();

    // Pass 0: audit every reachable vtable. A vtable passes only when its concrete type is
    // indirect (not an active iterator) and every method, drop glue, and supertrait vtable in its
    // entries is reachable and either an active native map op or an `Ok(Func)` audited below.
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
            continue;
        };
        if let Some(vtable) = body.as_vtable() {
            let mut visited = BTreeSet::from([name.clone()]);
            if ctx.vtable_is_audited(name, &mut visited) {
                audited_vtable_names.insert(name.clone());
                audited_vtables.insert((vtable.concrete, vtable.trait_ref));
                audited_vtables.insert((interns.types.peeled(vtable.concrete), vtable.trait_ref));
                if let Some(trait_def) = vtable.trait_ref {
                    audited_traits.insert(trait_def);
                }
                for method in &vtable.methods {
                    if let VtableMethod::Method(r) = method {
                        if let Some(info) = interns
                            .str(r.link_name)
                            .and_then(|s| supported_map_items.get(s))
                        {
                            if active_maps.contains(&info.map_ty) {
                                match info.op {
                                    CollectionItemOp::Basic(
                                        MapOp::GetMut
                                        | MapOp::Entry
                                        | MapOp::IterMut
                                        | MapOp::ValuesMut,
                                    ) => {
                                        audit.maps_with_mut_handle.insert(info.map_ty);
                                    }
                                    CollectionItemOp::Basic(MapOp::Get) => {
                                        audit.maps_with_get_identity.insert(info.map_ty);
                                    }
                                    CollectionItemOp::Basic(
                                        MapOp::New
                                        | MapOp::WithCapacity
                                        | MapOp::WithHasher
                                        | MapOp::WithCapacityAndHasher
                                        | MapOp::Clone
                                        | MapOp::Len
                                        | MapOp::IsEmpty
                                        | MapOp::Clear
                                        | MapOp::ContainsKey
                                        | MapOp::GetKeyValue
                                        | MapOp::Insert
                                        | MapOp::Remove
                                        | MapOp::RemoveEntry
                                        | MapOp::Iter
                                        | MapOp::Keys
                                        | MapOp::Values
                                        | MapOp::IntoIter
                                        | MapOp::IntoKeys
                                        | MapOp::IntoValues
                                        | MapOp::Reserve
                                        | MapOp::ShrinkToFit
                                        | MapOp::ShrinkTo
                                        | MapOp::Drop,
                                    )
                                    | CollectionItemOp::BTreeOrdered(_)
                                    | CollectionItemOp::HashAux(_) => {}
                                }
                            }
                        }
                    }
                }
            } else if let Some(trait_def) = vtable.trait_ref {
                unaudited_traits.insert(trait_def);
            }
        }
    }

    let fn_ptr_audit =
        ctx.compute_fn_ptr_audit(&audited_vtable_names, &audited_traits, &unaudited_traits);

    let core_crate_id = table.values().find_map(|item| {
        let id = item.jir.body_item_id()?;
        let interns = item.jir.interns()?;
        let (crate_name, _) = semantic_ops::item_origin_info(item, interns);
        (crate_name == "core").then_some(id.definition.crate_id)
    });
    let is_audited_fn = |target_str: &str| ctx.item_is_audited_callable(target_str);
    let shared_func_audit = SharedFuncAudit {
        table,
        core_crate_id,
        supported_map_items,
        active_maps,
        active_iter_types,
        audited_vtables: &audited_vtables,
        audited_traits: &audited_traits,
        unaudited_traits: &unaudited_traits,
        fn_ptr_audit: &fn_ptr_audit,
        is_audited_fn: &is_audited_fn,
    };

    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let types = &interns.types;

        // Exported / root functions cannot change their ABI for native collections / iterators or
        // escape `Box` to host.
        if item.linkage.is_exported() || item.linkage.is_root() {
            if let Some(body) = item.jir.body_ref() {
                let mut record_ty = |ty: TypeId| {
                    memo.collect_collections(types, ty, &mut audit.disqualified_maps);
                    memo.collect_iter_maps_with_adt_args(
                        types,
                        ty,
                        active_iter_types,
                        &mut audit.disqualified_maps,
                    );
                };
                if let Some(sig) = body.fn_signature() {
                    for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                        record_ty(ty);
                    }
                } else if let Some(static_body) = body.as_static() {
                    record_ty(static_body.ty);
                } else if let Some(vtable) = body.as_vtable() {
                    record_ty(vtable.concrete);
                }
            }
        }

        // `Box::into_raw` / `Box::from_raw` / `Box::leak` disqualifies that `Box<T>`.
        if is_box_raw_provenance_item(item, interns) {
            if let Some(sig) = item.jir.fn_signature() {
                for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                    memo.collect_boxes(types, ty, &mut audit.disqualified_boxes);
                }
            }
        }

        // Active collection / iterator / `DropGlue` bodies and intercepted `NativeVec` drop bodies
        // will be replaced wholesale.
        if let Some(info) = supported_map_items.get(name) {
            if info.is_active_in(active_maps, active_iter_types) {
                if info.aux_ty.is_none()
                    && matches!(
                        info.op,
                        CollectionItemOp::Basic(MapOp::Entry | MapOp::IterMut | MapOp::ValuesMut)
                    )
                {
                    audit.maps_with_mut_handle.insert(info.map_ty);
                }
                continue;
            }
        }
        if crate::analysis::heap::is_dead_native_hook_item(heap, item)
            || is_intercepted_blk_box_new_item(heap, item)
            || crate::analysis::heap::native_vec_drop_glue_elem(heap, item).is_some()
        {
            continue;
        }
        if audited_vtable_names.contains(name) {
            continue;
        }

        // Unlowered/declined functions, statics, and unaudited vtables disqualify any collection /
        // iterator they touch — EXCEPT immutable statics whose `ConstTree` initializer carries no
        // runtime map/iter values (e.g. a fieldless enum variant or `Option::<BTreeMap>::None`).
        let func: &Func = match funcs.get(name) {
            Some(Ok(func)) => func.borrow(),
            _ => {
                if let Some(body) = item.jir.body() {
                    if let Body::Static(static_body) = body {
                        if !static_body.mutable
                            && const_tree_is_map_free(
                                &static_body.init,
                                types,
                                interns,
                                static_body.ty,
                                table,
                                active_iter_types,
                                0,
                            )
                        {
                            continue;
                        }
                    }
                    let before = if repr_debug() {
                        audit.disqualified_maps.clone()
                    } else {
                        BTreeSet::new()
                    };
                    let mut disqualify_ty = |ty: TypeId| {
                        memo.collect_collections(types, ty, &mut audit.disqualified_maps);
                        memo.collect_iter_maps_with_adt_args(
                            types,
                            ty,
                            active_iter_types,
                            &mut audit.disqualified_maps,
                        );
                    };
                    match body {
                        Body::Function(fn_body) => {
                            for &ty in fn_body
                                .signature
                                .arguments
                                .iter()
                                .chain(std::iter::once(&fn_body.signature.result))
                                .chain(fn_body.locals.iter().map(|l| &l.ty))
                            {
                                disqualify_ty(ty);
                            }
                        }
                        Body::Static(static_body) => disqualify_ty(static_body.ty),
                        Body::Vtable(vtable) => disqualify_ty(vtable.concrete),
                    }
                    log_disqualify(
                        "non-func-or-vtable",
                        name.as_str(),
                        &before,
                        &audit,
                        active_maps,
                    );
                }
                continue;
            }
        };

        let item_role = AuditItemRole {
            box_internal: is_box_constructor_or_drop(item, interns),
            box_constructor: is_box_non_zeroed_constructor(item, interns),
            alloc_backing_storage: is_alloc_backing_storage_item(item, interns),
        };
        NativeTypeAuditor::new(
            name.as_str(),
            &shared_func_audit,
            func,
            interns,
            item_role,
            &mut memo,
            &mut audit,
        )
        .audit();
    }

    audit
}

fn mires_map_marker<'a>(op: &Op, interns: &'a Interns) -> Option<&'a str> {
    let OpKind::Call {
        callee, semantic, ..
    } = &op.kind
    else {
        return None;
    };
    if let Some(payload) = semantic.host_payload() {
        if let HostPayload::Map { marker } = payload {
            interns.str(*marker)
        } else {
            None
        }
    } else if let RCallee::Direct { link_name, .. } = callee {
        interns.str(*link_name)?.strip_prefix("mires.map.")
    } else {
        None
    }
}

/// Per-value use index built lazily only when a function needs fine-grained escape auditing
/// (either a `MapOp::Get` call or an inlined `HostHashMap` field read).
pub(super) struct FuncUses<'a> {
    pub(super) op_uses: Vec<Vec<(RBlockId, usize, &'a Op)>>,
    pub(super) term_uses: Vec<Vec<RBlockId>>,
}

/// Outcome of classifying one op use during [`FuncUses::walk_value_uses`].
enum UseStep {
    /// Value is consumed harmlessly (continue checking remaining uses).
    Ignore,
    /// Value flows into `op.result` (push result onto the worklist).
    FollowResult,
    /// Value reached the audited target sink (record hit and continue).
    Matched,
    /// Value escapes in an unsupported way (abort walk with `false`).
    Escape,
}

impl<'a> FuncUses<'a> {
    pub(super) fn build(func: &'a Func) -> Self {
        let n = func.values.len();
        let mut op_uses: Vec<Vec<(RBlockId, usize, &'a Op)>> = vec![Vec::new(); n];
        let mut term_uses: Vec<Vec<RBlockId>> = vec![Vec::new(); n];
        for (bi, block) in func.blocks.iter().enumerate() {
            let b_id = RBlockId(bi as u32);
            for (oi, op) in block.all_ops().enumerate() {
                for u in op.kind.uses() {
                    if let Some(slot) = op_uses.get_mut(u.0 as usize) {
                        slot.push((b_id, oi, op));
                    }
                }
            }
            for u in block.term.uses() {
                if let Some(slot) = term_uses.get_mut(u.0 as usize) {
                    slot.push(b_id);
                }
            }
        }
        Self { op_uses, term_uses }
    }

    /// Walks all transitive SSA uses of `root_val`, forwarding through block edge arguments,
    /// `Copy`/`Move`, and no-op `Drop`, and delegating every other op use to `classify_op`.
    /// Returns `true` iff no use escapes (and, when `require_match` is set, at least one use
    /// returned [`UseStep::Matched`]).
    fn walk_value_uses(
        &self,
        func: &Func,
        root_val: ValueId,
        require_match: bool,
        mut classify_op: impl FnMut(ValueId, &Op) -> UseStep,
    ) -> bool {
        let mut visited = BTreeSet::new();
        let mut stack = vec![root_val];
        let mut matched = false;
        visited.insert(root_val);

        while let Some(v) = stack.pop() {
            for &b_id in self.term_uses.get(v.0 as usize).into_iter().flatten() {
                let term = &func.blocks[b_id].term;
                match term {
                    RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
                        if let RTerm::Switch { scrut, .. } = *term {
                            if scrut == v {
                                return false;
                            }
                        }
                        for (target, args) in term.edges() {
                            for (idx, &arg) in args.iter().enumerate() {
                                if arg == v {
                                    let Some(&param) = func.blocks[target].params.get(idx) else {
                                        return false;
                                    };
                                    if visited.insert(param) {
                                        stack.push(param);
                                    }
                                }
                            }
                        }
                    }
                    RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => return false,
                }
            }
            for &(_, _, op) in self.op_uses.get(v.0 as usize).into_iter().flatten() {
                let step = match &op.kind {
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    } if *r == v => UseStep::Ignore,
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => UseStep::FollowResult,
                    OpKind::Drop { .. }
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Const(_)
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
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => classify_op(v, op),
                };
                match step {
                    UseStep::Ignore => {}
                    UseStep::Matched => matched = true,
                    UseStep::FollowResult => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if visited.insert(res) {
                            stack.push(res);
                        }
                    }
                    UseStep::Escape => return false,
                }
            }
        }
        !require_match || matched
    }
}

/// True when `raw_val` (the `RawMap` extracted from a `HostHashMap`) ONLY flows into
/// `mires.map.len` or `mires.map.has` (which are representation-identical on unboxed JS `Map`).
fn raw_map_field_only_feeds_len_or_has(
    func: &Func,
    interns: &Interns,
    uses: &FuncUses<'_>,
    root_val: ValueId,
) -> bool {
    uses.walk_value_uses(func, root_val, false, |v, op| {
        if let OpKind::Call { args, .. } = &op.kind {
            if matches!(mires_map_marker(op, interns), Some("len" | "has"))
                && args.first() == Some(&v)
                && !args.iter().skip(1).any(|&a| a == v)
            {
                return UseStep::Ignore;
            }
        }
        UseStep::Escape
    })
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
enum GetRefAuditKind {
    /// `Option<&V>` returned by `map.get(&k)`.
    Option,
    /// `&&V` obtained by borrowing the payload field of `Option<&V>`.
    Double,
    /// `&V` extracted from `Option<&V>`.
    Direct,
}

/// True when `opt_ref` (an `Option<&V>` returned by `map.get(&k)`) is only ever inspected for
/// discriminant and dereferenced to read `V` by value — never escaping to a call, return, cast,
/// pointer comparison, raw pointer, or aggregate where `&V` address identity could be observed.
fn get_result_is_identity_free(func: &Func, uses: &FuncUses<'_>, opt_ref: ValueId) -> bool {
    get_result_is_identity_free_from(func, uses, opt_ref, GetRefAuditKind::Option)
}

fn get_result_is_identity_free_from(
    func: &Func,
    uses: &FuncUses<'_>,
    root_val: ValueId,
    initial_kind: GetRefAuditKind,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = vec![(root_val, initial_kind)];
    visited.insert((root_val, initial_kind));

    while let Some((v, kind)) = stack.pop() {
        for &b_id in uses.term_uses.get(v.0 as usize).into_iter().flatten() {
            let term = &func.blocks[b_id].term;
            match term {
                RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
                    if let RTerm::Switch { scrut, .. } = *term {
                        if scrut == v {
                            return false;
                        }
                    }
                    for (target, args) in term.edges() {
                        for (idx, &arg) in args.iter().enumerate() {
                            if arg == v {
                                let Some(&param) = func.blocks[target].params.get(idx) else {
                                    return false;
                                };
                                if visited.insert((param, kind)) {
                                    stack.push((param, kind));
                                }
                            }
                        }
                    }
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => return false,
            }
        }

        for &(_, _, op) in uses.op_uses.get(v.0 as usize).into_iter().flatten() {
            match (kind, &op.kind) {
                (
                    _,
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    },
                ) if *r == v => {}
                (_, OpKind::Copy(src) | OpKind::Move(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, kind)) {
                        stack.push((res, kind));
                    }
                }
                (GetRefAuditKind::Option, OpKind::Discriminant(src)) if *src == v => {}
                (GetRefAuditKind::Option, OpKind::Field { base, .. }) if *base == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Direct)) {
                        stack.push((res, GetRefAuditKind::Direct));
                    }
                }
                (
                    GetRefAuditKind::Option,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v => {
                    let next_kind = match path.as_slice() {
                        [Proj::Field { .. }] | [Proj::Downcast { .. }, Proj::Field { .. }] => {
                            GetRefAuditKind::Double
                        }
                        [Proj::Field { .. }, Proj::Deref]
                        | [Proj::Downcast { .. }, Proj::Field { .. }, Proj::Deref] => {
                            GetRefAuditKind::Direct
                        }
                        _ => return false,
                    };
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, next_kind)) {
                        stack.push((res, next_kind));
                    }
                }
                (GetRefAuditKind::Double, OpKind::Deref(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Direct)) {
                        stack.push((res, GetRefAuditKind::Direct));
                    }
                }
                (GetRefAuditKind::Direct, OpKind::Deref(src)) if *src == v => {
                    // Reads the scalar `V` value; reference identity is not observed.
                }
                (GetRefAuditKind::Direct, OpKind::Aggregate { fields, .. })
                    if fields.as_slice() == [v] =>
                {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Option)) {
                        stack.push((res, GetRefAuditKind::Option));
                    }
                }
                (
                    GetRefAuditKind::Direct,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    },
                ) if *r == v && path.as_slice() == [Proj::Deref] => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Direct)) {
                        stack.push((res, GetRefAuditKind::Direct));
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

/// True when `opt_ref` (an `Option<&mut V>` returned by `map.get_mut(&k)` at `(call_bb, call_idx)`)
/// only unpacks, reads (`Deref`), or writes (`StoreThrough`) locally without escaping or crossing
/// any rehash / mutation barrier, so Tier-2 JS `Map` may keep direct `V` unboxed and fold
/// `StoreThrough(SlotReadRef, val)` directly into `m.set(k, val)`.
fn get_mut_result_is_local_only(
    func: &Func,
    uses: &FuncUses<'_>,
    call_bb: RBlockId,
    call_idx: usize,
    opt_ref: ValueId,
) -> bool {
    get_mut_result_is_local_only_from(
        func,
        uses,
        call_bb,
        call_idx,
        opt_ref,
        GetRefAuditKind::Option,
    )
}

fn get_mut_result_is_local_only_from(
    func: &Func,
    uses: &FuncUses<'_>,
    call_bb: RBlockId,
    call_idx: usize,
    root_val: ValueId,
    initial_kind: GetRefAuditKind,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = vec![(root_val, initial_kind)];
    visited.insert((root_val, initial_kind));
    let mut access_locs: Vec<(RBlockId, usize)> = Vec::new();
    let mut tracked_stores: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    while let Some((v, kind)) = stack.pop() {
        for &b_id in uses.term_uses.get(v.0 as usize).into_iter().flatten() {
            let term = &func.blocks[b_id].term;
            match term {
                RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
                    if let RTerm::Switch { scrut, .. } = *term {
                        if scrut == v {
                            return false;
                        }
                    }
                    for (target, args) in term.edges() {
                        for (idx, &arg) in args.iter().enumerate() {
                            if arg == v {
                                let Some(&param) = func.blocks[target].params.get(idx) else {
                                    return false;
                                };
                                if visited.insert((param, kind)) {
                                    stack.push((param, kind));
                                }
                            }
                        }
                    }
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => return false,
            }
        }

        for &(use_bb, use_idx, op) in uses.op_uses.get(v.0 as usize).into_iter().flatten() {
            match (kind, &op.kind) {
                (
                    _,
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    },
                ) if *r == v => {}
                (_, OpKind::Copy(src) | OpKind::Move(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, kind)) {
                        stack.push((res, kind));
                    }
                }
                (GetRefAuditKind::Option, OpKind::Discriminant(src)) if *src == v => {}
                (GetRefAuditKind::Option, OpKind::Field { base, .. }) if *base == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Direct)) {
                        stack.push((res, GetRefAuditKind::Direct));
                    }
                }
                (
                    GetRefAuditKind::Option,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    },
                ) if *r == v => {
                    let next_kind = match path.as_slice() {
                        [Proj::Field { .. }] | [Proj::Downcast { .. }, Proj::Field { .. }] => {
                            GetRefAuditKind::Double
                        }
                        [Proj::Field { .. }, Proj::Deref]
                        | [Proj::Downcast { .. }, Proj::Field { .. }, Proj::Deref] => {
                            GetRefAuditKind::Direct
                        }
                        _ => return false,
                    };
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, next_kind)) {
                        stack.push((res, next_kind));
                    }
                }
                (GetRefAuditKind::Double, OpKind::Deref(src)) if *src == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Direct)) {
                        stack.push((res, GetRefAuditKind::Direct));
                    }
                }
                (GetRefAuditKind::Direct, OpKind::Deref(src)) if *src == v => {
                    access_locs.push((use_bb, use_idx));
                }
                (GetRefAuditKind::Direct, OpKind::StoreThrough { ptr, v: val })
                    if *ptr == v && *val != v =>
                {
                    access_locs.push((use_bb, use_idx));
                    tracked_stores.insert((use_bb, use_idx));
                }
                (GetRefAuditKind::Direct, OpKind::Aggregate { fields, .. })
                    if fields.as_slice() == [v] =>
                {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Option)) {
                        stack.push((res, GetRefAuditKind::Option));
                    }
                }
                (
                    GetRefAuditKind::Direct,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    },
                ) if *r == v && path.as_slice() == [Proj::Deref] => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if visited.insert((res, GetRefAuditKind::Direct)) {
                        stack.push((res, GetRefAuditKind::Direct));
                    }
                }
                _ => return false,
            }
        }
    }

    if access_locs.is_empty() {
        return true;
    }

    // Verify no path from `(call_bb, call_idx)` to any `Deref` or `StoreThrough` crosses a
    // call, host op, drop, cell/field/other-pointer store, or mutating `NativeMap` op.
    let is_barrier = |bb: RBlockId, oi: usize, op: &Op| -> bool {
        match &op.kind {
            OpKind::Call { .. }
            | OpKind::Host { .. }
            | OpKind::SetField { .. }
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellStore { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. } => true,
            OpKind::Drop { glue, .. } => *glue != DropGlue::None,
            OpKind::StoreThrough { .. } => !tracked_stores.contains(&(bb, oi)),
            OpKind::Intrinsic { name, .. } => {
                // Conservatively treat all intrinsics as barriers; local scalar updates use
                // ordinary SSA ops (`Deref`, `Binary`, `Unary`, `Cast`, `Assert`, `StoreThrough`).
                let _ = name;
                true
            }
            OpKind::NativeMap(nm) => !matches!(
                nm.action,
                mires_jir_ssa::repr::NativeMapAction::SlotIsHit { .. }
                    | mires_jir_ssa::repr::NativeMapAction::SlotReadVal { .. }
                    | mires_jir_ssa::repr::NativeMapAction::SlotReadRef { .. }
            ),
            // Pure read/compute/view ops cannot mutate or rehash the map.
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
            | OpKind::VtableEq { .. } => false,
        }
    };

    let n_blocks = func.blocks.len();
    let mut preds: Vec<Vec<RBlockId>> = vec![Vec::new(); n_blocks];
    for (bi, block) in func.blocks.iter().enumerate() {
        let src = RBlockId(bi as u32);
        for (target, _) in block.term.edges() {
            if let Some(p) = preds.get_mut(target.0 as usize) {
                p.push(src);
            }
        }
    }

    for &(use_bb, use_idx) in &access_locs {
        if use_bb == call_bb && use_idx > call_idx {
            for (oi, op) in func.blocks[use_bb]
                .all_ops()
                .enumerate()
                .skip(call_idx + 1)
                .take(use_idx.saturating_sub(call_idx + 1))
            {
                if is_barrier(use_bb, oi, op) {
                    return false;
                }
            }
            continue;
        }
        for (oi, op) in func.blocks[use_bb].all_ops().enumerate().take(use_idx) {
            if is_barrier(use_bb, oi, op) {
                return false;
            }
        }
        let mut work: Vec<RBlockId> = Vec::new();
        let mut seen_blocks: BTreeSet<RBlockId> = BTreeSet::new();
        let start_preds = &preds[use_bb.0 as usize];
        if start_preds.is_empty() {
            return false;
        }
        for &p in start_preds {
            if seen_blocks.insert(p) {
                work.push(p);
            }
        }
        while let Some(bb) = work.pop() {
            if bb == call_bb {
                for (oi, op) in func.blocks[bb].all_ops().enumerate().skip(call_idx + 1) {
                    if is_barrier(bb, oi, op) {
                        return false;
                    }
                }
                continue;
            }
            for (oi, op) in func.blocks[bb].all_ops().enumerate() {
                if is_barrier(bb, oi, op) {
                    return false;
                }
            }
            let bb_preds = &preds[bb.0 as usize];
            if bb_preds.is_empty() {
                return false;
            }
            for &p in bb_preds {
                if seen_blocks.insert(p) {
                    work.push(p);
                }
            }
        }
    }
    true
}

fn is_raw_ptr_or_non_null(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { .. })
    )
}

fn is_non_iter_ptr(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let peeled = types.peeled(ty);
    let pointee = match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => return false,
    };
    lookup_active_iter(types, pointee, active_iter_types).is_none()
}

fn is_audited_dyn_coercion(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    audited_vtables: &BTreeSet<(TypeId, Option<DefinitionId>)>,
) -> bool {
    fn go(
        types: &TypeTable,
        from: TypeId,
        to: TypeId,
        audited_vtables: &BTreeSet<(TypeId, Option<DefinitionId>)>,
        depth: u8,
    ) -> bool {
        if depth >= 8 || from == to {
            return false;
        }
        let fp = types.peeled(from);
        let tp = types.peeled(to);
        if fp == tp {
            return false;
        }
        let step_ptr = |ty: TypeId| match types.get(ty).map(|d| &d.kind) {
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                Some(*pointee)
            }
            Some(TypeKind::Adt { args, .. })
                if types
                    .get(ty)
                    .is_some_and(|d| d.candidate() == RepresentationCandidate::Box) =>
            {
                args.first().copied()
            }
            _ => None,
        };
        if let (Some(src_pt), Some(dst_pt)) = (step_ptr(fp), step_ptr(tp)) {
            let (mut s, mut d) = (src_pt, dst_pt);
            for _ in 0..8 {
                let dp = types.peeled(d);
                if let Some(TypeKind::Dynamic { principal, .. }) =
                    types.get(dp).map(|desc| &desc.kind)
                {
                    return audited_vtables.contains(&(s, *principal))
                        || audited_vtables.contains(&(types.peeled(s), *principal));
                }
                let sp = types.peeled(s);
                match (
                    types.get(sp).map(|desc| &desc.kind),
                    types.get(dp).map(|desc| &desc.kind),
                ) {
                    (
                        Some(TypeKind::Adt {
                            def: def_a,
                            kind: AdtKind::Struct { fields: fa, .. },
                            ..
                        }),
                        Some(TypeKind::Adt {
                            def: def_b,
                            kind: AdtKind::Struct { fields: fb, .. },
                            ..
                        }),
                    ) if def_a == def_b
                        && !fa.is_empty()
                        && fa.len() == fb.len()
                        && fa.as_slice()[..fa.len() - 1]
                            .iter()
                            .zip(&fb.as_slice()[..fb.len() - 1])
                            .all(|(a, b)| a.ty == b.ty) =>
                    {
                        s = fa.last().expect("non-empty").ty;
                        d = fb.last().expect("non-empty").ty;
                    }
                    (Some(TypeKind::Tuple(ta)), Some(TypeKind::Tuple(tb)))
                        if !ta.is_empty()
                            && ta.len() == tb.len()
                            && ta[..ta.len() - 1] == tb[..tb.len() - 1] =>
                    {
                        s = *ta.last().expect("non-empty");
                        d = *tb.last().expect("non-empty");
                    }
                    _ => return false,
                }
            }
            return false;
        }
        // `CoerceUnsized` wrapper struct (`Rc<T> -> Rc<dyn Trait>`, `Arc<T> -> Arc<dyn Trait>`,
        // `Pin<P> -> Pin<Q>`): same struct def, all other non-ZST fields identical, and a single
        // differing field recursively coerces to an audited `dyn Trait`.
        let (
            Some(TypeKind::Adt {
                def: def_a,
                kind: AdtKind::Struct { fields: fa, .. },
                ..
            }),
            Some(TypeKind::Adt {
                def: def_b,
                kind: AdtKind::Struct { fields: fb, .. },
                ..
            }),
        ) = (
            types.get(fp).map(|desc| &desc.kind),
            types.get(tp).map(|desc| &desc.kind),
        )
        else {
            return false;
        };
        if def_a != def_b || fa.len() != fb.len() {
            return false;
        }
        let mut coerced_field: Option<(TypeId, TypeId)> = None;
        for (a, b) in fa.iter().zip(fb.iter()) {
            if a.ty == b.ty || (types.is_zst(a.ty) && types.is_zst(b.ty)) {
                continue;
            }
            if coerced_field.is_some() {
                return false;
            }
            coerced_field = Some((a.ty, b.ty));
        }
        coerced_field.is_some_and(|(a, b)| go(types, a, b, audited_vtables, depth + 1))
    }
    if audited_vtables.is_empty() {
        return false;
    }
    go(types, from, to, audited_vtables, 0)
}

fn is_fmt_argument_type(
    types: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    core_crate_id: Option<u64>,
) -> bool {
    let Some(expected_core_crate) = core_crate_id else {
        return false;
    };
    let Some(desc) = types.get(types.peeled(ty)) else {
        return false;
    };
    let TypeKind::Adt {
        def,
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if def.crate_id != expected_core_crate || variants.len() != 2 {
        return false;
    }
    let v0 = &variants[mires_object::jir::types::VariantIdx(0)];
    let v1 = &variants[mires_object::jir::types::VariantIdx(1)];
    if interns.str(v0.name) != Some("Placeholder") || interns.str(v1.name) != Some("Count") {
        return false;
    }
    if v0.fields.len() != 3 {
        return false;
    }
    let is_name = |key: FieldKey, expected: &str| matches!(key, FieldKey::Name(id) if interns.str(id) == Some(expected));
    let f0 = &v0.fields[mires_object::jir::types::FieldIdx(0)];
    let f1 = &v0.fields[mires_object::jir::types::FieldIdx(1)];
    is_name(f0.key, "value")
        && is_raw_ptr_or_non_null(types, f0.ty)
        && is_name(f1.key, "formatter")
        && matches!(
            types.get(types.peeled(f1.ty)).map(|d| &d.kind),
            Some(TypeKind::FnPtr { .. })
        )
}

fn ptr_or_non_null_pointee(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = types.peeled(ty);
    match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            Some(types.peeled(*pointee))
        }
        _ => None,
    }
}

/// True when `v` resolves through `Copy`/`Move` to an exact null (`0`) or `Weak::new()` dangling
/// sentinel (`usize::MAX`) scalar constant.
fn is_null_or_dangling_sentinel_const(def_map: &[Option<&OpKind>], mut v: ValueId) -> bool {
    for _ in 0..8 {
        match def_map.get(v.0 as usize).copied().flatten() {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
            Some(OpKind::Const(ConstTree::Scalar { bits, width })) => {
                return *bits == 0
                    || (*width == mires_object::jir::types::IntWidth::W32
                        && *bits == u128::from(u32::MAX))
                    || (*width == mires_object::jir::types::IntWidth::W64
                        && *bits == u128::from(u64::MAX));
            }
            _ => return false,
        }
    }
    false
}

/// True when `cast_op` is a `Transmute` or `PointerExposeProvenance` from a non-iterator
/// pointer/ref to an integer whose result is ONLY ever compared against `0` or `usize::MAX`
/// (`==`/`!=`, e.g. `ptr.is_null()` or `Weak::upgrade`'s `is_dangling`), never escaping or
/// exposing pointer arithmetic/address identity.
fn is_null_check_ptr_cast(
    func: &Func,
    types: &TypeTable,
    uses: &FuncUses<'_>,
    def_map: &[Option<&OpKind>],
    cast_op: &Op,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let OpKind::Cast {
        kind: CastKind::Transmute | CastKind::PointerExposeProvenance,
        from,
        to,
        ..
    } = &cast_op.kind
    else {
        return false;
    };
    let Some(pt) = ptr_pointee_unpeeled(types, *from) else {
        return false;
    };
    let elem = unwrap_seq_and_maybe_uninit_keeping_iter(types, pt, active_iter_types);
    if lookup_active_iter(types, pt, active_iter_types).is_some()
        || lookup_active_iter(types, elem, active_iter_types).is_some()
    {
        return false;
    }
    if !matches!(
        types.get(types.peeled(*to)).map(|d| &d.kind),
        Some(TypeKind::Integer { .. })
    ) {
        return false;
    }
    let Some(res) = cast_op.result else {
        return false;
    };
    uses.walk_value_uses(func, res, true, |v, use_op| {
        let OpKind::Binary {
            op: BinaryOp::Eq | BinaryOp::Ne,
            l,
            r,
            ..
        } = &use_op.kind
        else {
            return UseStep::Escape;
        };
        let other = if *l == v && *r != v {
            *r
        } else if *r == v && *l != v {
            *l
        } else {
            return UseStep::Escape;
        };
        if is_null_or_dangling_sentinel_const(def_map, other) {
            UseStep::Matched
        } else {
            UseStep::Escape
        }
    })
}

/// True when `cast_op` is `PtrToPtr` erasing a non-iterator pointer to a ZST pointer (`*const ()`)
/// whose result ONLY feeds null/dangling sentinel checks (e.g. `rc::Weak::upgrade`'s `is_dangling`).
fn is_zst_ptr_sentinel_cast(
    func: &Func,
    types: &TypeTable,
    uses: &FuncUses<'_>,
    def_map: &[Option<&OpKind>],
    cast_op: &Op,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let OpKind::Cast {
        kind: CastKind::PtrToPtr,
        from,
        to,
        ..
    } = &cast_op.kind
    else {
        return false;
    };
    let (Some(from_pt), Some(to_pt)) = (
        ptr_pointee_unpeeled(types, *from),
        ptr_pointee_unpeeled(types, *to),
    ) else {
        return false;
    };
    if !types.is_zst(to_pt) {
        return false;
    }
    let elem = unwrap_seq_and_maybe_uninit_keeping_iter(types, from_pt, active_iter_types);
    if lookup_active_iter(types, from_pt, active_iter_types).is_some()
        || lookup_active_iter(types, elem, active_iter_types).is_some()
    {
        return false;
    }
    let Some(res) = cast_op.result else {
        return false;
    };
    uses.walk_value_uses(func, res, true, |v, use_op| {
        if matches!(
            &use_op.kind,
            OpKind::Cast { v: src, .. }
                if *src == v
                    && is_null_check_ptr_cast(
                        func,
                        types,
                        uses,
                        def_map,
                        use_op,
                        active_iter_types,
                    )
        ) {
            UseStep::Matched
        } else {
            UseStep::Escape
        }
    })
}

fn is_same_pointee_allowed_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    item_role: AuditItemRole,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    is_harmless_container_ptr_cast(types, from, to, active_iter_types)
        || ((item_role.box_constructor || item_role.alloc_backing_storage)
            && is_harmless_box_ctor_ptr_cast(types, from, to, active_iter_types))
}

/// True when an identity `[Proj::Deref]` `RawView` result (e.g. `Arc::new` turning
/// `&mut ArcInner<T>` / `Box<ArcInner<T>>` into `*mut ArcInner<T>`) ONLY feeds same-pointee
/// pointer casts (`Transmute`/`PtrToPtr`/`PointerCoercion`/`Subtype` into `NonNull<T>` /
/// `*const T`, transparent pointer wrapper construction, or pure null checks), never
/// mutating, dereferencing, aliasing, or byte-punning through the raw pointer directly.
fn raw_view_only_feeds_same_pointee_cast(
    func: &Func,
    types: &TypeTable,
    uses: &FuncUses<'_>,
    def_map: &[Option<&OpKind>],
    item_role: AuditItemRole,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    root_val: ValueId,
) -> bool {
    let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
    uses.walk_value_uses(func, root_val, true, |v, use_op| match &use_op.kind {
        OpKind::Cast {
            kind:
                CastKind::Transmute
                | CastKind::PtrToPtr
                | CastKind::PointerCoercion
                | CastKind::Subtype,
            v: src,
            from,
            to,
        } if *src == v
            && is_same_pointee_allowed_ptr_cast(
                types,
                *from,
                *to,
                item_role,
                active_iter_types,
            ) =>
        {
            UseStep::Matched
        }
        OpKind::Cast { v: src, .. }
            if *src == v
                && is_null_check_ptr_cast(
                    func,
                    types,
                    uses,
                    def_map,
                    use_op,
                    active_iter_types,
                ) =>
        {
            UseStep::Matched
        }
        OpKind::Aggregate { ty, fields, .. }
            if types.get(*ty).and_then(|d| d.js.transparent).is_some()
                && fields.iter().filter(|&&f| f == v).count() == 1
                && val_ty(v).is_some_and(|vt| {
                    is_same_pointee_allowed_ptr_cast(
                        types,
                        vt,
                        *ty,
                        item_role,
                        active_iter_types,
                    )
                }) =>
        {
            UseStep::Matched
        }
        OpKind::Cast { .. }
        | OpKind::Aggregate { .. }
        | OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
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
        | OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::VtableEq { .. } => UseStep::Escape,
    })
}

/// True when `root_val` (a raw pointer to a non-map/non-iter container `T`) ONLY flows into
/// `typed_swap_nonoverlapping::<T>` (from `core::mem::swap` / `core::mem::replace`), where
/// `nested_clone.map` preserves any nested native collections safely.
fn raw_ptr_only_feeds_safe_typed_swap(
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    root_val: ValueId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let val_ty = |v: ValueId| func.values.get(v).map(|d| d.ty);
    uses.walk_value_uses(func, root_val, true, |v, op| match &op.kind {
        OpKind::Cast {
            kind:
                mires_object::jir::semantic::CastKind::PtrToPtr
                | mires_object::jir::semantic::CastKind::PointerCoercion
                | mires_object::jir::semantic::CastKind::Subtype,
            v: src,
            ..
        } if *src == v
            && val_ty(*src)
                .zip(op.result.and_then(val_ty))
                .is_some_and(|(s, d)| {
                    is_harmless_container_ptr_cast(types, s, d, active_iter_types)
                }) =>
        {
            UseStep::FollowResult
        }
        OpKind::Intrinsic {
            name, types: targs, ..
        } if IntrinsicId::from_interns(interns, *name) == IntrinsicId::TypedSwapNonOverlapping
            && targs
                .first()
                .is_some_and(|&t| !is_direct_map_or_iter(types, t, active_iter_types)) =>
        {
            UseStep::Matched
        }
        OpKind::Intrinsic {
            name,
            args,
            types: targs,
            ..
        } if matches!(
            IntrinsicId::from_interns(interns, *name),
            IntrinsicId::Copy | IntrinsicId::CopyNonOverlapping
        ) && args.len() == 3
            && (args[0] == v || args[1] == v)
            && args[2] != v
            && targs.first().is_some_and(|&elem_ty| {
                is_plain_copy_container_ty(types, elem_ty, active_iter_types, 0)
                    && args[..2].iter().all(|&a| {
                        val_ty(a)
                            .and_then(|pty| ptr_pointee_unpeeled(types, pty))
                            .is_some_and(|pt| {
                                types.peeled(pt) == types.peeled(elem_ty)
                                    && is_plain_copy_container_ty(types, pt, active_iter_types, 0)
                            })
                    })
            }) =>
        {
            UseStep::Matched
        }
        OpKind::Cast { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Const(_)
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
        | OpKind::Call { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::VtableEq { .. } => UseStep::Escape,
    })
}

/// True when `callee` is a direct call to an `alloc` backing-storage deallocator
/// (`ManagedDealloc::deallocate_managed` or `Allocator::deallocate`).
fn is_alloc_deallocate_callee(
    table: &BTreeMap<JsName, LinkItem>,
    interns: &Interns,
    link_name: mires_object::jir::StrId,
) -> bool {
    let Some(name) = interns.str(link_name) else {
        return false;
    };
    let Some(item) = table.get(name) else {
        return false;
    };
    let Some(callee_interns) = item.jir.interns() else {
        return false;
    };
    if !is_alloc_backing_storage_item(item, callee_interns) {
        return false;
    }
    let (_, path) = semantic_ops::item_origin_info(item, callee_interns);
    path.ends_with("::deallocate_managed") || path.ends_with("::deallocate")
}

/// True when `cast_op` casts a non-iterator pointer to `*mut u8` / `*const u8` whose result ONLY
/// flows (through `Copy`/`Move` and same-pointee `*u8`/`NonNull<u8>` casts) into the pointer
/// argument of `StandardOperation::TypedDeallocRaw` or an `alloc` backing-storage deallocator
/// (`ManagedDealloc::deallocate_managed` / `Allocator::deallocate`), e.g. `rc::Weak::drop` /
/// `arc::Weak::drop` freeing an already-dropped `RcInner`/`ArcInner` allocation.
fn is_typed_dealloc_raw_ptr_cast(
    table: &BTreeMap<JsName, LinkItem>,
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    uses: &FuncUses<'_>,
    cast_op: &Op,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let OpKind::Cast {
        kind: CastKind::PtrToPtr | CastKind::Transmute,
        from,
        to,
        ..
    } = &cast_op.kind
    else {
        return false;
    };
    let (Some(from_pt), Some(to_pt)) = (
        ptr_pointee_unpeeled(types, *from),
        ptr_pointee_unpeeled(types, *to),
    ) else {
        return false;
    };
    if !types.byte_element(types.peeled(to_pt)) {
        return false;
    }
    let elem = unwrap_seq_and_maybe_uninit_keeping_iter(types, from_pt, active_iter_types);
    if lookup_active_iter(types, from_pt, active_iter_types).is_some()
        || lookup_active_iter(types, elem, active_iter_types).is_some()
    {
        return false;
    }
    let Some(res) = cast_op.result else {
        return false;
    };
    uses.walk_value_uses(func, res, true, |v, use_op| match &use_op.kind {
        OpKind::Cast {
            kind:
                CastKind::Transmute
                | CastKind::PtrToPtr
                | CastKind::PointerCoercion
                | CastKind::Subtype,
            v: src,
            from: cf,
            to: ct,
        } if *src == v
            && ptr_pointee_unpeeled(types, *cf)
                .is_some_and(|p| types.byte_element(types.peeled(p)))
            && ptr_pointee_unpeeled(types, *ct)
                .is_some_and(|p| types.byte_element(types.peeled(p))) =>
        {
            UseStep::FollowResult
        }
        OpKind::Call {
            args,
            semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
            ..
        } if args.first() == Some(&v) && !args[1..].contains(&v) => UseStep::Matched,
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            ..
        } if args.len() == 3
            && args[1] == v
            && args[0] != v
            && args[2] != v
            && is_alloc_deallocate_callee(table, interns, *link_name) =>
        {
            UseStep::Matched
        }
        OpKind::Cast { .. }
        | OpKind::Call { .. }
        | OpKind::Const(_)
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
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::VtableEq { .. } => UseStep::Escape,
    })
}

/// True when `from` -> `to` casts between two pointers/references whose peeled pointees match
/// without crossing a union or involving an active iterator (e.g. `*const UnsafeCell<T> -> *mut T`
/// even when `T` is a direct native map/set).
fn is_same_peeled_non_iter_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled(types, from),
        ptr_pointee_unpeeled(types, to),
    ) else {
        return false;
    };
    let is_union = |t: TypeId| {
        matches!(
            types.get(t).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            })
        )
    };
    if is_union(a)
        || is_union(b)
        || types.crosses_transparent_union(a)
        || types.crosses_transparent_union(b)
    {
        return false;
    }
    if lookup_active_iter(types, a, active_iter_types).is_some()
        || lookup_active_iter(types, b, active_iter_types).is_some()
    {
        return false;
    }
    types.peeled(a) == types.peeled(b)
}

/// True when `root_val` ONLY flows (through `Copy`/`Move` and same-peeled non-union non-iter
/// pointer casts) into safe `BorrowView([Proj::Deref])` reborrows (`&T` / `&mut T`) or audited
/// direct `Drop([Proj::Deref])` calls (`ptr::drop_in_place`).
fn raw_ptr_only_feeds_safe_reborrow_or_drop(
    func: &Func,
    types: &TypeTable,
    uses: &FuncUses<'_>,
    root_val: ValueId,
    require_match: bool,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    uses.walk_value_uses(func, root_val, require_match, |v, use_op| {
        match &use_op.kind {
            OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::Transmute
                    | CastKind::PointerCoercion
                    | CastKind::Subtype,
                v: src,
                from,
                to,
            } if *src == v
                && is_same_peeled_non_iter_ptr_cast(types, *from, *to, active_iter_types) =>
            {
                UseStep::FollowResult
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path: bpath,
                ..
            } if *r == v && bpath.as_slice() == [Proj::Deref] => UseStep::Matched,
            OpKind::Drop {
                root: Root::Value(r),
                path: dpath,
                glue: DropGlue::None | DropGlue::Direct(_),
            } if *r == v && dpath.as_slice() == [Proj::Deref] => UseStep::Matched,
            OpKind::Aggregate { ty, fields, .. }
                if fields.first() == Some(&v)
                    && !fields[1..].contains(&v)
                    && types.get(types.peeled(*ty)).is_some_and(|d| {
                        matches!(
                            d.candidate(),
                            RepresentationCandidate::RefCellRef
                                | RepresentationCandidate::RefCellRefMut
                        )
                    }) =>
            {
                UseStep::Matched
            }
            OpKind::Cast { .. }
            | OpKind::BorrowView { .. }
            | OpKind::Drop { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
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
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => UseStep::Escape,
        }
    })
}

/// Steps one `Proj::Deref` through `&T`, `&mut T`, `*const T`, `*mut T`, or `Box<T>`.
fn deref_step_pointee(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let p = types.peeled(ty);
    let desc = types.get(p)?;
    match &desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            Some(*pointee)
        }
        TypeKind::Adt { args, .. } if desc.candidate() == RepresentationCandidate::Box => {
            args.first().copied()
        }
        TypeKind::Adt { .. }
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Tuple(_)
        | TypeKind::FnPtr { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Pattern { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Opaque => None,
    }
}

/// True when `RawView { root, path, .. }` projects cleanly (never crossing a union, enum
/// downcast, subslice, or stepping into a direct map or active iterator) to a non-iterator pointee
/// (e.g. `*const UnsafeCell<T>` in `MutexGuard::deref` / `RefCell::borrow` or `&raw mut slice[i]`
/// in `Vec::Drain::drop`) whose result ONLY flows through same-peeled non-union casts into safe
/// `BorrowView([Proj::Deref])` references (`&T` / `&mut T`) or audited direct `Drop([Proj::Deref])`
/// calls, never escaping or being observed as a raw pointer.
fn raw_view_only_feeds_safe_reborrow(
    func: &Func,
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    uses: &FuncUses<'_>,
    root_val: ValueId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let Some(res_ty) = func.values.get(root_val).map(|d| d.ty) else {
        return false;
    };
    let Some(res_pt) = ptr_pointee_unpeeled(types, res_ty) else {
        return false;
    };
    if lookup_active_iter(types, res_pt, active_iter_types).is_some()
        || types.crosses_transparent_union(res_pt)
    {
        return false;
    }
    let mut cur = root_ty;
    let mut saw_index = false;
    for step in path {
        if active_iter_types.contains_key(&cur)
            || lookup_active_iter(types, cur, active_iter_types).is_some()
            || map::collection_kind_of(types, cur).is_some()
        {
            return false;
        }
        match step {
            Proj::Deref => {
                let Some(pointee) = deref_step_pointee(types, cur) else {
                    return false;
                };
                cur = pointee;
            }
            Proj::Field { ty: field_ty, .. } => {
                let is_union = |t: TypeId| {
                    matches!(
                        types.get(t).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        })
                    )
                };
                let p = types.peeled(cur);
                if is_union(cur) || is_union(p) || types.crosses_transparent_union(cur) {
                    return false;
                }
                if is_transparent_unwrap_step(types, cur, *field_ty) {
                    cur = *field_ty;
                    continue;
                }
                let is_struct_or_tuple = |t: TypeId| {
                    matches!(
                        types.get(t).map(|d| &d.kind),
                        Some(
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. },
                                ..
                            } | TypeKind::Tuple(_)
                        )
                    )
                };
                if !(is_struct_or_tuple(cur) || is_struct_or_tuple(p)) {
                    return false;
                }
                cur = *field_ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if types.crosses_transparent_union(cur) {
                    return false;
                }
                let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
                    types.get(types.peeled(cur)).map(|d| &d.kind)
                else {
                    return false;
                };
                saw_index = true;
                cur = *elem;
            }
            Proj::Downcast { .. } | Proj::Subslice { .. } => return false,
        }
    }
    if lookup_active_iter(types, cur, active_iter_types).is_some()
        || types.crosses_transparent_union(cur)
    {
        return false;
    }
    // `Vec::IntoIter::drop` / `Drain::drop` over `!needs_drop` containers can leave a completely
    // dead `&raw mut slice[i]` after `DropGlue::None` elimination; require a concrete safe
    // consumer for all other `RawView` shapes (and whenever the pointee is a direct map/iter).
    let allow_dead_slice_elem = saw_index
        && !is_direct_map_or_iter(types, cur, active_iter_types)
        && !is_direct_map_or_iter(types, res_pt, active_iter_types);
    raw_ptr_only_feeds_safe_reborrow_or_drop(
        func,
        types,
        uses,
        root_val,
        !allow_dead_slice_elem,
        active_iter_types,
    )
}

/// True when `ty` is a non-union value type whose JS representation is NEVER directly a native
/// collection (`Map`/`Set`) or active iterator — including after link-time niche unboxing
/// (`NullNiche`, `SentinelNiche`, `ErrBox`) — so typed element copy (`copy`/`copy_nonoverlapping`)
/// using `nested_clone.map` and top-level `overwrite` preserves any nested native collections
/// without observing baseline collection fields.
fn is_plain_copy_container_ty(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    depth: u8,
) -> bool {
    if depth >= 8 {
        return false;
    }
    if is_direct_map_or_iter(types, ty, active_iter_types) {
        return false;
    }
    if types.crosses_transparent_union(ty) {
        return false;
    }
    let peeled = types.peeled(ty);
    if is_direct_map_or_iter(types, peeled, active_iter_types) {
        return false;
    }
    let Some(desc) = types.get(peeled) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        }
        | TypeKind::Tuple(_) => true,
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            // An enum variant with a single non-ZST field may be unboxed directly by link-time
            // niche specialization (`NullNiche` / `SentinelNiche` / `ErrBox`), so require every
            // such payload to itself be a safe non-map/non-iter container (rejecting e.g.
            // `Option<HashMap<..>>` where `overwrite(old_map, new_map)` would fail on JS `Map`).
            variants.iter().all(|v| {
                let mut non_zst = v.fields.iter().filter(|f| !types.is_zst(f.ty));
                match (non_zst.next(), non_zst.next()) {
                    (Some(only), None) => {
                        is_plain_copy_container_ty(types, only.ty, active_iter_types, depth + 1)
                    }
                    _ => true,
                }
            })
        }
        TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. } => {
            is_plain_copy_container_ty(types, *elem, active_iter_types, depth + 1)
        }
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            lookup_active_iter(types, *pointee, active_iter_types).is_none()
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::FnPtr { .. }
        | TypeKind::FnDef { .. } => true,
        TypeKind::Adt {
            kind: AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Pattern { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Opaque => false,
    }
}

/// Conservative check whether `ty` or any transitively reachable type (including ADT type
/// arguments and ZST children) is a candidate native collection or an active iterator/entry.
fn ty_contains_map_or_iter(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let mut seen = BTreeSet::new();
    seen.insert(ty);
    let mut stack = vec![ty];
    while let Some(current) = stack.pop() {
        if map::collection_kind_of(types, current).is_some()
            || lookup_active_iter(types, current, active_iter_types).is_some()
        {
            return true;
        }
        let Some(desc) = types.get(current) else {
            return true;
        };
        if matches!(
            desc.kind,
            TypeKind::Opaque
                | TypeKind::Adt {
                    kind: AdtKind::Opaque,
                    ..
                }
        ) {
            return true;
        }
        for_each_walk_child(desc, TypeWalk::WithAdtArgs, |child| {
            if seen.insert(child) {
                stack.push(child);
            }
        });
    }
    false
}

/// True when `RawView { root, path, .. }` strictly projects through non-union structs/tuples
/// (e.g. `(*rc_inner).weak.value` in `Rc::downgrade` or `(*guard).flag.value` in drop glue)
/// without crossing any union, enum downcast, native collection, or active iterator, and both
/// the projected field type and resulting raw-pointer type are completely free of collections
/// and active iterators.
fn is_map_free_field_raw_view(
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    res_ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let mut cur = root_ty;
    let mut saw_real_field = false;
    for step in path {
        if active_iter_types.contains_key(&cur)
            || lookup_active_iter(types, cur, active_iter_types).is_some()
            || map::collection_kind_of(types, cur).is_some()
        {
            return false;
        }
        match step {
            Proj::Deref => {
                let Some(pointee) = deref_step_pointee(types, cur) else {
                    return false;
                };
                cur = pointee;
            }
            Proj::Field { ty: field_ty, .. } => {
                let is_union = |t: TypeId| {
                    matches!(
                        types.get(t).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        })
                    )
                };
                let p = types.peeled(cur);
                if is_union(cur) || is_union(p) || types.crosses_transparent_union(cur) {
                    return false;
                }
                if is_transparent_unwrap_step(types, cur, *field_ty) {
                    cur = *field_ty;
                    continue;
                }
                let is_struct_or_tuple = |t: TypeId| {
                    matches!(
                        types.get(t).map(|d| &d.kind),
                        Some(
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. },
                                ..
                            } | TypeKind::Tuple(_)
                        )
                    )
                };
                if !(is_struct_or_tuple(cur) || is_struct_or_tuple(p)) {
                    return false;
                }
                saw_real_field = true;
                cur = *field_ty;
            }
            Proj::Downcast { .. }
            | Proj::Index(_)
            | Proj::ConstantIndex { .. }
            | Proj::Subslice { .. } => return false,
        }
    }
    saw_real_field
        && !ty_contains_map_or_iter(types, cur, active_iter_types)
        && !ty_contains_map_or_iter(types, res_ty, active_iter_types)
}

/// Immutable whole-program audit facts shared across every [`NativeTypeAuditor`] created during
/// one fixpoint iteration.
pub(super) struct SharedFuncAudit<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) core_crate_id: Option<u64>,
    pub(super) supported_map_items: &'a BTreeMap<JsName, SupportedMapItem>,
    pub(super) active_maps: &'a BTreeSet<TypeId>,
    pub(super) active_iter_types: &'a BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) audited_vtables: &'a BTreeSet<(TypeId, Option<DefinitionId>)>,
    pub(super) audited_traits: &'a BTreeSet<DefinitionId>,
    pub(super) unaudited_traits: &'a BTreeSet<DefinitionId>,
    pub(super) fn_ptr_audit: &'a FnPtrAudit,
    pub(super) is_audited_fn: &'a dyn Fn(&str) -> bool,
}

/// Borrowed `OpKind::Call` fields grouped for [`NativeTypeAuditor::audit_call`].
struct CallParts<'a> {
    callee: &'a RCallee,
    args: &'a [ValueId],
    semantic: &'a CallSemantic,
}

/// Stateful per-function SSA auditor verifying that every reachable op preserves native
/// collection, auxiliary iterator/entry, and `Box` representations.
pub(super) struct NativeTypeAuditor<'a, 'b> {
    item_name: &'b str,
    shared: &'b SharedFuncAudit<'a>,
    func: &'b Func,
    types: &'a TypeTable,
    interns: &'a Interns,
    item_role: AuditItemRole,
    reached: BTreeSet<RBlockId>,
    def_map: Vec<Option<&'b OpKind>>,
    cell_store_counts: Vec<(u32, Option<RBlockId>)>,
    lazy_uses: Option<FuncUses<'b>>,
    lazy_single_pred_params: Option<BTreeMap<ValueId, ValueId>>,
    memo: &'b mut AuditTypeMemo<'a>,
    audit: &'b mut TypeAudit,
}

impl<'a, 'b> NativeTypeAuditor<'a, 'b> {
    pub(super) fn new(
        item_name: &'b str,
        shared: &'b SharedFuncAudit<'a>,
        func: &'b Func,
        interns: &'a Interns,
        item_role: AuditItemRole,
        memo: &'b mut AuditTypeMemo<'a>,
        audit: &'b mut TypeAudit,
    ) -> Self {
        let types = &interns.types;
        let reached = crate::analysis::byte_views::reachable_blocks(func, types);
        let mut def_map: Vec<Option<&'b OpKind>> = vec![None; func.values.len()];
        let mut cell_store_counts: Vec<(u32, Option<RBlockId>)> = vec![(0, None); func.cells.len()];
        for (bi, block) in func.blocks.iter().enumerate() {
            let b_id = RBlockId(bi as u32);
            if !reached.contains(&b_id) {
                continue;
            }
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    if let Some(slot) = def_map.get_mut(res.0 as usize) {
                        *slot = Some(&op.kind);
                    }
                }
                if let OpKind::CellStore { cell, .. } = &op.kind {
                    if let Some((count, first_bb)) = cell_store_counts.get_mut(cell.0 as usize) {
                        *count += 1;
                        if first_bb.is_none() {
                            *first_bb = Some(b_id);
                        }
                    }
                }
            }
        }
        Self {
            item_name,
            shared,
            func,
            types,
            interns,
            item_role,
            reached,
            def_map,
            cell_store_counts,
            lazy_uses: None,
            lazy_single_pred_params: None,
            memo,
            audit,
        }
    }

    #[inline]
    fn val_ty(&self, v: ValueId) -> Option<TypeId> {
        self.func.values.get(v).map(|d| d.ty)
    }

    fn ensure_uses(&mut self) {
        if self.lazy_uses.is_none() {
            self.lazy_uses = Some(FuncUses::build(self.func));
        }
    }

    #[inline]
    fn uses(&self) -> &FuncUses<'b> {
        self.lazy_uses
            .as_ref()
            .expect("ensure_uses must be called first")
    }

    fn ensure_single_pred_params(&mut self) {
        if self.lazy_single_pred_params.is_none() {
            self.lazy_single_pred_params = Some(build_single_pred_params(self.func));
        }
    }

    #[inline]
    fn single_pred_params(&self) -> &BTreeMap<ValueId, ValueId> {
        self.lazy_single_pred_params
            .as_ref()
            .expect("ensure_single_pred_params must be called first")
    }

    fn disqualify_all_maps(&mut self, ty: TypeId) {
        self.memo
            .collect_collections(self.types, ty, &mut self.audit.disqualified_maps);
        self.memo.collect_iter_maps_with_adt_args(
            self.types,
            ty,
            self.shared.active_iter_types,
            &mut self.audit.disqualified_maps,
        );
    }

    fn disqualify_all_boxes(&mut self, ty: TypeId) {
        self.memo
            .collect_boxes(self.types, ty, &mut self.audit.disqualified_boxes);
    }

    fn disqualify_call_maps(&mut self, args: &[ValueId], res_ty: Option<TypeId>) {
        for &arg in args {
            if let Some(ty) = self.val_ty(arg) {
                self.disqualify_all_maps(ty);
            }
        }
        if let Some(ty) = res_ty {
            self.disqualify_all_maps(ty);
        }
    }

    fn disqualify_host_boundary(&mut self, args: &[ValueId], res_ty: Option<TypeId>) {
        for &arg in args {
            if let Some(ty) = self.val_ty(arg) {
                self.disqualify_all_maps(ty);
                self.disqualify_all_boxes(ty);
            }
        }
        if let Some(ty) = res_ty {
            self.disqualify_all_maps(ty);
            self.disqualify_all_boxes(ty);
        }
    }

    pub(super) fn audit(mut self) {
        self.audit_multi_store_cells();
        let func = self.func;
        for (bi, block) in func.blocks.iter().enumerate() {
            let b_id = RBlockId(bi as u32);
            if !self.reached.contains(&b_id) {
                continue;
            }
            for (op_idx, op) in block.all_ops().enumerate() {
                self.audit_op(b_id, block, op_idx, op);
            }
        }
    }

    /// Disqualifies any direct native collection or active iterator stored into a multi-store
    /// `Cell` (`emit.rs::cell_preserves_identity` triggers on `stores > 1`, where
    /// `overwrite_indirect` would copy baseline struct fields). Enclosing structs/enums containing
    /// a native collection are safely handled via `nested_clone.map` in `value::clone_expr_with`.
    fn audit_multi_store_cells(&mut self) {
        let func = self.func;
        for (ci, cell_def) in func.cells.iter().enumerate() {
            let before = if repr_debug() {
                self.audit.disqualified_maps.clone()
            } else {
                BTreeSet::new()
            };
            let (count, _) = self.cell_store_counts[ci];
            if count > 1 {
                if let Some((_, map_ty)) = map::collection_kind_of(self.types, cell_def.ty) {
                    self.audit.disqualified_maps.insert(map_ty);
                }
                self.memo.collect_iter_maps_by_value(
                    self.types,
                    cell_def.ty,
                    self.shared.active_iter_types,
                    &mut self.audit.disqualified_maps,
                );
            }
            log_disqualify(
                "cell",
                self.item_name,
                &before,
                self.audit,
                self.shared.active_maps,
            );
        }
    }

    fn audit_op(
        &mut self,
        b_id: RBlockId,
        block: &'b mires_jir_ssa::repr::RBlock,
        op_idx: usize,
        op: &'b Op,
    ) {
        let before_op = if repr_debug() {
            self.audit.disqualified_maps.clone()
        } else {
            BTreeSet::new()
        };
        let res_ty = op.result.and_then(|v| self.val_ty(v));
        match &op.kind {
            OpKind::Const(tree) => self.audit_const(tree, res_ty),
            OpKind::Copy(src) | OpKind::Deref(src) => self.audit_copy_or_deref(op, *src, res_ty),
            OpKind::Repeat { v, .. } => self.audit_repeat(*v, res_ty),
            OpKind::Aggregate { ty, fields, .. } => self.audit_aggregate(*ty, fields),
            OpKind::Field { base, .. } => self.audit_field(op, *base, res_ty),
            OpKind::SetField { base, .. } => self.audit_set_field(*base),
            OpKind::BorrowView { root, path, .. } | OpKind::Drop { root, path, .. } => {
                if let Some(r_ty) = self.func.root_ty(*root) {
                    check_path_field_into_map(
                        self.types,
                        r_ty,
                        path,
                        self.shared.active_iter_types,
                        &mut self.audit.disqualified_maps,
                    );
                }
            }
            OpKind::StoreThrough { ptr, v } => self.audit_store_through(block, op_idx, *ptr, *v),
            OpKind::RawView {
                root,
                path,
                mutable,
            } => self.audit_raw_view(op, *root, path, *mutable, res_ty),
            OpKind::Cast { v, kind, from, to } => {
                self.audit_cast(op, *v, kind, *from, *to, res_ty);
            }
            OpKind::Intrinsic {
                name,
                args,
                types: targs,
                ..
            } => self.audit_intrinsic(*name, args, targs, res_ty),
            OpKind::Host { payload, args, .. } => self.audit_host(payload, args, res_ty),
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                if self.audit_call(
                    (b_id, op_idx),
                    op,
                    CallParts {
                        callee,
                        args,
                        semantic,
                    },
                    res_ty,
                    &before_op,
                ) {
                    return;
                }
            }
            OpKind::Discriminant(base) | OpKind::SetDiscriminant { base, .. } => {
                self.audit_discriminant_op(*base);
            }
            OpKind::SliceView { ptr, .. } => self.audit_slice_view(*ptr, res_ty),
            OpKind::Binary { op: bin_op, l, .. } => self.audit_binary(*bin_op, *l, res_ty),
            OpKind::SpillRead(_) => {
                // Fail closed: ABI-flattened spill slots observe carrier layout.
                if let Some(ty) = res_ty {
                    self.disqualify_all_maps(ty);
                    self.disqualify_all_boxes(ty);
                }
            }
            OpKind::SpillWrite { v, .. } => {
                // Fail closed: ABI-flattened spill slots observe carrier layout.
                if let Some(ty) = self.val_ty(*v) {
                    self.disqualify_all_maps(ty);
                    self.disqualify_all_boxes(ty);
                }
            }
            OpKind::NativeMap(nm) => self.audit_native_map(b_id, op_idx, op, nm, res_ty),
            // Pure moves, single-store cells (multi-store cells already checked above),
            // primitive/metadata unary ops, panic assertions, and vtable identity checks
            // never inspect or mutate baseline collection/iterator layouts.
            OpKind::Move(_)
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::Unary {
                op:
                    mires_object::jir::semantic::UnaryOp::Not
                    | mires_object::jir::semantic::UnaryOp::Neg
                    | mires_object::jir::semantic::UnaryOp::PtrMetadata,
                ..
            }
            | OpKind::Assert { .. }
            | OpKind::VtableEq { .. } => {}
        }
        self.log_op_disqualify(op, &before_op);
    }

    fn audit_const(&mut self, tree: &ConstTree, res_ty: Option<TypeId>) {
        // A fieldless enum variant (e.g. `Option::<BTreeMap<K, V>>::None`), zero-field aggregate,
        // or immutable static carrying no runtime collection or iterator values is map-free.
        if let Some(ty) = res_ty {
            if !const_tree_is_map_free(
                tree,
                self.types,
                self.interns,
                ty,
                self.shared.table,
                self.shared.active_iter_types,
                0,
            ) {
                self.disqualify_all_maps(ty);
            }
        }
    }

    fn audit_copy_or_deref(&mut self, op: &Op, src: ValueId, res_ty: Option<TypeId>) {
        // `value::clone_struct_inline` clones committed native iterators via `shallow_clone`
        // (`Object.assign({}, v)`). Single-use `OpKind::Copy` is a move-equivalent transfer safe
        // for any iterator shape; `OpKind::Deref` or multi-use `OpKind::Copy` forces snapshot
        // `{ a, i }` iterators so cloned cursors remain independent.
        let needs_snapshot = matches!(op.kind, OpKind::Deref(_)) || {
            self.ensure_uses();
            let u = self.uses();
            u.op_uses.get(src.0 as usize).map_or(0, Vec::len)
                + u.term_uses.get(src.0 as usize).map_or(0, Vec::len)
                > 1
        };
        if needs_snapshot {
            if let Some(ty) = self.val_ty(src) {
                if matches!(op.kind, OpKind::Copy(_)) {
                    self.memo.collect_iter_maps_by_value(
                        self.types,
                        ty,
                        self.shared.active_iter_types,
                        &mut self.audit.maps_with_iter_copy,
                    );
                }
            }
            if let Some(ty) = res_ty {
                self.memo.collect_iter_maps_by_value(
                    self.types,
                    ty,
                    self.shared.active_iter_types,
                    &mut self.audit.maps_with_iter_copy,
                );
            }
        }
    }

    fn audit_repeat(&mut self, v: ValueId, res_ty: Option<TypeId>) {
        if let Some(ty) = self.val_ty(v) {
            self.memo.collect_iter_maps_by_value(
                self.types,
                ty,
                self.shared.active_iter_types,
                &mut self.audit.disqualified_maps,
            );
        }
        if let Some(ty) = res_ty {
            self.memo.collect_iter_maps_by_value(
                self.types,
                ty,
                self.shared.active_iter_types,
                &mut self.audit.disqualified_maps,
            );
        }
    }

    fn audit_aggregate(&mut self, ty: TypeId, fields: &[ValueId]) {
        // Directly constructing a collection or iterator struct literal (not enclosing it and not
        // wrapping an already-constructed value in a transparent newtype such as
        // `Copied { it: keys }` or `ManuallyDrop::new(map)`). Check exact unpeeled
        // `active_iter_types` BEFORE transparent-wrap skipping so constructing a transparent
        // iterator struct (e.g. `Keys { inner: iter }`) still disqualifies its owning maps.
        if let Some(owners) = self.shared.active_iter_types.get(&ty) {
            self.audit.disqualified_maps.extend(owners.iter().copied());
        }
        let peeled_agg = self.types.peeled(ty);
        let is_transparent_wrap = ty != peeled_agg
            && fields.iter().any(|&f| {
                self.val_ty(f)
                    .is_some_and(|ft| self.types.peeled(ft) == peeled_agg)
            });
        if !is_transparent_wrap {
            if let Some((kind, map_ty)) = map::collection_kind_of(self.types, ty) {
                let safe_inlined_host_new = kind == NativeCollectionKind::HostHashMap
                    && fields.iter().all(|&f| {
                        let f_ty = self.val_ty(f);
                        if f_ty.is_some_and(|t| self.types.is_zst(t)) {
                            return true;
                        }
                        let Some(OpKind::Call {
                            callee, semantic, ..
                        }) = self.def_map.get(f.0 as usize).copied().flatten()
                        else {
                            return false;
                        };
                        if let Some(payload) = semantic.host_payload() {
                            matches!(
                                payload,
                                HostPayload::Map { marker }
                                    if self.interns.str(*marker) == Some("new")
                            )
                        } else {
                            matches!(
                                callee,
                                RCallee::Direct { link_name, .. }
                                    if self.interns.str(*link_name) == Some("mires.map.new")
                            )
                        }
                    });
                if safe_inlined_host_new {
                    self.audit.maps_with_inlined_raw_map.insert(map_ty);
                } else {
                    self.audit.disqualified_maps.insert(map_ty);
                }
            }
            if let Some((_, owners)) =
                lookup_active_iter(self.types, ty, self.shared.active_iter_types)
            {
                self.audit.disqualified_maps.extend(owners.iter().copied());
            }
        }
    }

    fn audit_field(&mut self, op: &Op, base: ValueId, res_ty: Option<TypeId>) {
        let Some(ty) = self.val_ty(base) else {
            return;
        };
        let unpeeled_base = unpeeled_pointee_or_self(self.types, ty);
        // Reading a field directly out of a transparent active iterator/entry (e.g. `keys.inner`)
        // must still disqualify even though the inner field is transparent.
        if let Some(owners) = self.shared.active_iter_types.get(&unpeeled_base) {
            self.audit.disqualified_maps.extend(owners.iter().copied());
        }
        let is_transparent_unwrap = res_ty.is_some_and(|r| {
            self.types.is_zst(r) || is_transparent_unwrap_step(self.types, unpeeled_base, r)
        });
        if !is_transparent_unwrap {
            if let Some((kind, map_ty)) = map::deref_collection_kind(self.types, ty) {
                let safe_host_raw_read = kind == NativeCollectionKind::HostHashMap
                    && op.result.is_some_and(|res| {
                        self.ensure_uses();
                        raw_map_field_only_feeds_len_or_has(
                            self.func,
                            self.interns,
                            self.uses(),
                            res,
                        )
                    });
                if safe_host_raw_read {
                    self.audit.maps_with_inlined_raw_map.insert(map_ty);
                } else {
                    self.audit.disqualified_maps.insert(map_ty);
                }
            }
            if let Some(owners) = deref_iter_maps(self.types, ty, self.shared.active_iter_types) {
                self.audit.disqualified_maps.extend(owners.iter().copied());
            }
        }
    }

    fn audit_set_field(&mut self, base: ValueId) {
        if let Some(ty) = self.val_ty(base) {
            if let Some((_, map_ty)) = map::deref_collection_kind(self.types, ty) {
                self.audit.disqualified_maps.insert(map_ty);
            }
            if let Some(owners) = deref_iter_maps(self.types, ty, self.shared.active_iter_types) {
                self.audit.disqualified_maps.extend(owners.iter().copied());
            }
        }
    }

    fn audit_store_through(
        &mut self,
        block: &mires_jir_ssa::repr::RBlock,
        op_idx: usize,
        ptr: ValueId,
        v: ValueId,
    ) {
        // `ptr::try_inline_overwrite` / `__rt.overwrite` cannot overwrite a JS `Map` or `Set`
        // directly, and writing through `&mut Iter` would overwrite baseline fields. Storing a
        // collection into a struct field or array slot (`s.map = m`, `arr[i] = m`) is safe ONLY
        // when `fuse.rs::inline_adjacent_place_views` is guaranteed to inline `ptr` (immediately
        // preceding single-use `BorrowView` in the same block) AND the final projection writes a
        // real non-transparent property/index (not an erased newtype or niche enum payload).
        let Some(v_ty) = self.val_ty(v) else {
            return;
        };
        let is_direct_map_or_iter_store = map::collection_kind_of(self.types, v_ty).is_some()
            || self
                .memo
                .contains_iter_map(self.types, v_ty, self.shared.active_iter_types);
        let is_member_store = if !is_direct_map_or_iter_store {
            true
        } else {
            self.ensure_uses();
            is_inlined_non_transparent_member_store(
                self.func,
                self.types,
                block,
                op_idx,
                ptr,
                self.uses(),
            )
        };
        if !is_member_store {
            if let Some((_, map_ty)) = map::collection_kind_of(self.types, v_ty) {
                self.audit.disqualified_maps.insert(map_ty);
            }
            self.memo.collect_iter_maps_by_value(
                self.types,
                v_ty,
                self.shared.active_iter_types,
                &mut self.audit.disqualified_maps,
            );
        }
    }

    fn formatter_is_audited_fn(&self, expected_pointee: Option<TypeId>, mut cur: ValueId) -> bool {
        let (Some(expected_core_crate), Some(expected_pointee)) =
            (self.shared.core_crate_id, expected_pointee)
        else {
            return false;
        };
        for _ in 0..16 {
            if let Some(ty) = self.func.values.get(cur).map(|d| self.types.peeled(d.ty)) {
                if let Some(TypeKind::FnDef {
                    instance: Some(fn_ref),
                    ..
                }) = self.types.get(ty).map(|d| &d.kind)
                {
                    let Some(link_name) = self.interns.str(fn_ref.link_name) else {
                        return false;
                    };
                    if !(self.shared.is_audited_fn)(link_name) {
                        return false;
                    }
                    let Some(fmt_item) = self.shared.table.get(link_name) else {
                        return false;
                    };
                    let (Some(sig), Some(fmt_interns)) =
                        (fmt_item.jir.fn_signature(), fmt_item.jir.interns())
                    else {
                        return false;
                    };
                    if sig.arguments.len() != 2 {
                        return false;
                    }
                    let fmt_types = &fmt_interns.types;
                    let arg0_matches = matches!(
                        fmt_types.get(fmt_types.peeled(sig.arguments[0])).map(|d| &d.kind),
                        Some(TypeKind::Reference {
                            pointee,
                            mutable: false,
                        }) if fmt_types.peeled(*pointee) == expected_pointee
                    );
                    let arg1_is_core_formatter = matches!(
                        fmt_types.get(fmt_types.peeled(sig.arguments[1])).map(|d| &d.kind),
                        Some(TypeKind::Reference {
                            pointee,
                            mutable: true,
                        }) if matches!(
                            fmt_types.get(fmt_types.peeled(*pointee)).map(|d| &d.kind),
                            Some(TypeKind::Adt { def, .. }) if def.crate_id == expected_core_crate
                        )
                    );
                    return arg0_matches && arg1_is_core_formatter;
                }
            }
            match self.def_map.get(cur.0 as usize).copied().flatten() {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => cur = *src,
                Some(OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::Transmute | CastKind::Subtype,
                    v: src,
                    ..
                }) => cur = *src,
                _ => return false,
            }
        }
        false
    }

    /// True when `root_val` (a raw pointer derived from `&T` for indirect `T`) ONLY flows into
    /// `core::fmt::rt::ArgumentType::Placeholder { value, formatter }` paired with an audited
    /// concrete formatter `FnDef` (e.g. `format!("{val:?}")`), never escaping or being dereferenced.
    fn raw_ptr_only_feeds_fmt_placeholder(
        &mut self,
        expected_pointee: Option<TypeId>,
        root_val: ValueId,
    ) -> bool {
        self.ensure_uses();
        let types = self.types;
        self.uses()
            .walk_value_uses(self.func, root_val, true, |v, op| match &op.kind {
                OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Subtype
                        | CastKind::Transmute,
                    v: src,
                    ..
                } if *src == v
                    && op
                        .result
                        .and_then(|r| self.val_ty(r))
                        .is_some_and(|t| is_raw_ptr_or_non_null(types, t)) =>
                {
                    UseStep::FollowResult
                }
                OpKind::Field { base, .. }
                    if *base == v
                        && self
                            .val_ty(*base)
                            .is_some_and(|t| is_raw_ptr_or_non_null(types, t)) =>
                {
                    UseStep::FollowResult
                }
                OpKind::Aggregate { ty, .. } if is_raw_ptr_or_non_null(types, *ty) => {
                    UseStep::FollowResult
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    fields,
                    ..
                } if is_fmt_argument_type(types, self.interns, *ty, self.shared.core_crate_id)
                    && fields.len() == 3
                    && fields[0] == v
                    && fields[1] != v
                    && fields[2] != v
                    && self.formatter_is_audited_fn(expected_pointee, fields[1]) =>
                {
                    UseStep::Matched
                }
                OpKind::Cast { .. }
                | OpKind::Field { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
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
                | OpKind::VtableEq { .. } => UseStep::Escape,
            })
    }

    fn audit_raw_view(
        &mut self,
        op: &Op,
        root: Root,
        path: &[Proj],
        mutable: bool,
        res_ty: Option<TypeId>,
    ) {
        let active_iters = self.shared.active_iter_types;
        let root_ty = self.func.root_ty(root);
        let is_slice_ptr_raw_view = res_ty
            .is_some_and(|ty| is_slice_or_elem_non_map_ptr(self.types, ty, active_iters))
            && root_ty
                .is_some_and(|r_ty| is_slice_or_elem_non_map_ptr(self.types, r_ty, active_iters));
        let is_fmt_placeholder_raw_view = !mutable
            && res_ty.is_some_and(|ty| is_non_iter_ptr(self.types, ty, active_iters))
            && op.result.is_some_and(|res| {
                let pointee = res_ty.and_then(|t| ptr_or_non_null_pointee(self.types, t));
                self.raw_ptr_only_feeds_fmt_placeholder(pointee, res)
            });
        let is_typed_swap_raw_view = res_ty
            .is_some_and(|ty| is_non_map_elem_ptr(self.types, ty, active_iters))
            && op.result.is_some_and(|res| {
                self.ensure_uses();
                raw_ptr_only_feeds_safe_typed_swap(
                    self.func,
                    self.types,
                    self.interns,
                    self.uses(),
                    res,
                    active_iters,
                )
            });
        let is_identity_same_pointee_raw_view = path == [Proj::Deref]
            && root_ty.zip(res_ty).is_some_and(|(r_ty, d_ty)| {
                is_same_pointee_allowed_ptr_cast(
                    self.types,
                    r_ty,
                    d_ty,
                    self.item_role,
                    active_iters,
                )
            })
            && op.result.is_some_and(|res| {
                self.ensure_uses();
                raw_view_only_feeds_same_pointee_cast(
                    self.func,
                    self.types,
                    self.uses(),
                    &self.def_map,
                    self.item_role,
                    active_iters,
                    res,
                )
            });
        let is_map_free_sibling_field_raw_view = root_ty.zip(res_ty).is_some_and(|(r_ty, d_ty)| {
            is_map_free_field_raw_view(self.types, r_ty, path, d_ty, active_iters)
        });
        let is_safe_reborrow_raw_view = root_ty.zip(op.result).is_some_and(|(r_ty, res)| {
            self.ensure_uses();
            raw_view_only_feeds_safe_reborrow(
                self.func,
                self.types,
                r_ty,
                path,
                self.uses(),
                res,
                active_iters,
            )
        });
        if !is_slice_ptr_raw_view
            && !is_fmt_placeholder_raw_view
            && !is_typed_swap_raw_view
            && !is_identity_same_pointee_raw_view
            && !is_map_free_sibling_field_raw_view
            && !is_safe_reborrow_raw_view
        {
            if let Some(r_ty) = root_ty {
                self.disqualify_all_maps(r_ty);
            }
            if let Some(ty) = res_ty {
                self.disqualify_all_maps(ty);
            }
        }
        if !self.item_role.box_internal {
            if let Some(r_ty) = root_ty {
                self.disqualify_all_boxes(r_ty);
            }
            if let Some(ty) = res_ty {
                self.disqualify_all_boxes(ty);
            }
        }
    }

    fn audit_cast(
        &mut self,
        op: &Op,
        v: ValueId,
        kind: &CastKind,
        from: TypeId,
        to: TypeId,
        res_ty: Option<TypeId>,
    ) {
        let active_iters = self.shared.active_iter_types;
        let src_ty = self.val_ty(v);
        let is_same_elem_ptr_cast = matches!(
            kind,
            CastKind::PtrToPtr
                | CastKind::PointerCoercion
                | CastKind::Subtype
                | CastKind::Transmute
        ) && src_ty.zip(res_ty).is_some_and(|(s, d)| {
            is_same_pointee_allowed_ptr_cast(self.types, s, d, self.item_role, active_iters)
        });
        let is_dyn_coercion = matches!(kind, CastKind::PointerCoercion)
            && src_ty.zip(res_ty).is_some_and(|(s, d)| {
                is_audited_dyn_coercion(self.types, s, d, self.shared.audited_vtables)
            });
        let is_fmt_placeholder_cast = matches!(
            kind,
            CastKind::PtrToPtr
                | CastKind::PointerCoercion
                | CastKind::Subtype
                | CastKind::Transmute
        ) && src_ty
            .is_some_and(|s| is_non_iter_ptr(self.types, s, active_iters))
            && res_ty.is_some_and(|d| is_raw_ptr_or_non_null(self.types, d))
            && op.result.is_some_and(|res| {
                let pointee = src_ty.and_then(|s| ptr_or_non_null_pointee(self.types, s));
                self.raw_ptr_only_feeds_fmt_placeholder(pointee, res)
            });
        let is_alloc_raw_vec_cast = self.item_role.alloc_backing_storage
            && matches!(
                kind,
                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype
            )
            && src_ty.zip(res_ty).is_some_and(|(s, d)| {
                is_alloc_u8_container_ptr_cast(self.types, s, d, active_iters)
            });
        let is_null_check_cast = matches!(
            kind,
            CastKind::Transmute | CastKind::PointerExposeProvenance
        ) && ptr_pointee_unpeeled(self.types, from).is_some()
            && matches!(
                self.types.get(self.types.peeled(to)).map(|d| &d.kind),
                Some(TypeKind::Integer { .. })
            )
            && op.result.is_some()
            && {
                self.ensure_uses();
                is_null_check_ptr_cast(
                    self.func,
                    self.types,
                    self.uses(),
                    &self.def_map,
                    op,
                    active_iters,
                )
            };
        let is_zst_sentinel_cast = matches!(kind, CastKind::PtrToPtr)
            && op.result.is_some()
            && ptr_pointee_unpeeled(self.types, to).is_some_and(|pt| self.types.is_zst(pt))
            && {
                self.ensure_uses();
                is_zst_ptr_sentinel_cast(
                    self.func,
                    self.types,
                    self.uses(),
                    &self.def_map,
                    op,
                    active_iters,
                )
            };
        let is_typed_dealloc_raw_cast = matches!(kind, CastKind::PtrToPtr | CastKind::Transmute)
            && op.result.is_some()
            && ptr_pointee_unpeeled(self.types, to)
                .is_some_and(|pt| self.types.byte_element(self.types.peeled(pt)))
            && {
                self.ensure_uses();
                is_typed_dealloc_raw_ptr_cast(
                    self.shared.table,
                    self.func,
                    self.types,
                    self.interns,
                    self.uses(),
                    op,
                    active_iters,
                )
            };
        let is_safe_reborrow_ptr_cast = matches!(
            kind,
            CastKind::PtrToPtr
                | CastKind::Transmute
                | CastKind::PointerCoercion
                | CastKind::Subtype
        ) && src_ty
            .zip(res_ty)
            .is_some_and(|(s, d)| is_same_peeled_non_iter_ptr_cast(self.types, s, d, active_iters))
            && op.result.is_some_and(|res| {
                self.ensure_uses();
                raw_ptr_only_feeds_safe_reborrow_or_drop(
                    self.func,
                    self.types,
                    self.uses(),
                    res,
                    true,
                    active_iters,
                )
            });
        let skip_map_disqualify = is_same_elem_ptr_cast
            || is_alloc_raw_vec_cast
            || is_dyn_coercion
            || is_fmt_placeholder_cast
            || is_null_check_cast
            || is_zst_sentinel_cast
            || is_typed_dealloc_raw_cast
            || is_safe_reborrow_ptr_cast;
        if let Some(s_ty) = src_ty {
            if !skip_map_disqualify {
                self.disqualify_all_maps(s_ty);
            }
            if !self.item_role.box_internal && !matches!(kind, CastKind::PointerCoercion) {
                if let Some((RepresentationCandidate::Box, box_ty)) =
                    deref_candidate(self.types, s_ty)
                {
                    self.audit.disqualified_boxes.insert(box_ty);
                }
            }
        }
        if let Some(d_ty) = res_ty {
            if !skip_map_disqualify {
                self.disqualify_all_maps(d_ty);
            }
        }
    }

    fn audit_intrinsic(
        &mut self,
        name: mires_object::jir::interns::StrId,
        args: &[ValueId],
        targs: &[TypeId],
        res_ty: Option<TypeId>,
    ) {
        let active_iters = self.shared.active_iter_types;
        let intrinsic_id = IntrinsicId::from_interns(self.interns, name);
        // Pure compile-time metadata intrinsics (`size_of`, `min_align_of`, `needs_drop`, etc.)
        // take no runtime value arguments and lower to constants without observing any JS carrier
        // layout (e.g. `Layout::new::<Service>()` in `RawVec::deallocate`).
        let is_const_meta = (args.is_empty()
            && matches!(
                intrinsic_id,
                IntrinsicId::SizeOf
                    | IntrinsicId::AlignOf
                    | IntrinsicId::PrefAlignOf
                    | IntrinsicId::NeedsDrop
                    | IntrinsicId::TypeId
                    | IntrinsicId::TypeName
                    | IntrinsicId::AssertInhabited
                    | IntrinsicId::ColdPath
            ))
            || (matches!(
                intrinsic_id,
                IntrinsicId::SizeOfVal | IntrinsicId::AlignOfVal | IntrinsicId::MinAlignOfVal
            ) && args
                .first()
                .and_then(|&a| self.val_ty(a))
                .is_some_and(|ty| is_non_iter_ptr(self.types, ty, active_iters)));
        // Pointer arithmetic (`offset`/`arith_offset`) and element-distance queries
        // (`ptr_offset_from`/`ptr_offset_from_unsigned`) over elements of a container struct `T`
        // (e.g. `slice::IterMut<Service>`, `Vec::drain::Drain<Service>`) only touch `$o` and never
        // observe a nested collection field's JS carrier.
        let is_container_ptr_offset =
            (matches!(intrinsic_id, IntrinsicId::Offset | IntrinsicId::ArithOffset)
                && args
                    .first()
                    .and_then(|&a| self.val_ty(a))
                    .is_some_and(|ty| is_non_map_elem_ptr(self.types, ty, active_iters)))
                || (matches!(
                    intrinsic_id,
                    IntrinsicId::PtrOffsetFrom | IntrinsicId::PtrOffsetFromUnsigned
                ) && args.len() >= 2
                    && args[..2].iter().all(|&a| {
                        self.val_ty(a)
                            .is_some_and(|ty| is_non_map_elem_ptr(self.types, ty, active_iters))
                    })
                    && targs
                        .iter()
                        .all(|&ty| !is_direct_map_or_iter(self.types, ty, active_iters)));
        // `core::mem::swap` / `core::mem::replace` (`typed_swap_nonoverlapping::<T>`) over a
        // container enum/struct `T` that is NOT directly a native collection or active iterator
        // uses `nested_clone.map` and object property overwrite without touching the nested map's
        // baseline fields.
        let is_container_typed_swap = intrinsic_id == IntrinsicId::TypedSwapNonOverlapping
            && targs
                .first()
                .is_some_and(|&ty| !is_direct_map_or_iter(self.types, ty, active_iters));
        // Typed element copy (`copy` / `copy_nonoverlapping` e.g. `Vec::Drain` tail shift) over a
        // non-union container `T` whose JS value is never directly a native `Map`/`Set` or active
        // iterator uses `nested_clone.map` and top-level element overwrite without inspecting nested
        // collection fields.
        let is_container_typed_copy = matches!(
            intrinsic_id,
            IntrinsicId::Copy | IntrinsicId::CopyNonOverlapping
        ) && args.len() == 3
            && targs.first().is_some_and(|&elem_ty| {
                is_plain_copy_container_ty(self.types, elem_ty, active_iters, 0)
                    && args[..2].iter().all(|&a| {
                        self.val_ty(a)
                            .and_then(|pty| ptr_pointee_unpeeled(self.types, pty))
                            .is_some_and(|pt| {
                                self.types.peeled(pt) == self.types.peeled(elem_ty)
                                    && is_plain_copy_container_ty(self.types, pt, active_iters, 0)
                            })
                    })
            });
        if !is_const_meta
            && !is_container_ptr_offset
            && !is_container_typed_swap
            && !is_container_typed_copy
        {
            for &ty in targs {
                self.disqualify_all_maps(ty);
            }
            self.disqualify_call_maps(args, res_ty);
        }
    }

    fn audit_host(&mut self, payload: &HostPayload, args: &[ValueId], res_ty: Option<TypeId>) {
        if !is_opaque_closure_host_payload(self.interns, payload) {
            self.disqualify_host_boundary(args, res_ty);
        }
    }

    /// Returns `true` when this host call already logged its debug line and the caller should skip
    /// duplicate generic op logging.
    fn audit_call(
        &mut self,
        loc: (RBlockId, usize),
        op: &Op,
        call: CallParts<'_>,
        res_ty: Option<TypeId>,
        before_op: &BTreeSet<TypeId>,
    ) -> bool {
        if call.semantic.is_host() {
            let is_opaque_closure_host = call
                .semantic
                .host_payload()
                .is_some_and(|p| is_opaque_closure_host_payload(self.interns, p));
            if !is_opaque_closure_host {
                self.disqualify_host_boundary(call.args, res_ty);
                if repr_debug() && self.audit.disqualified_maps.len() > before_op.len() {
                    log_disqualify(
                        "HostCall",
                        self.item_name,
                        before_op,
                        self.audit,
                        self.shared.active_maps,
                    );
                }
            }
            return true;
        }
        match call.callee {
            RCallee::Direct { link_name, .. } => {
                self.audit_direct_call(loc, op, *link_name, call.args, call.semantic, res_ty);
            }
            RCallee::Nop => {}
            RCallee::Virtual { receiver, .. } => {
                let trait_audited =
                    virtual_receiver_principal(self.types, *receiver).is_some_and(|trait_def| {
                        self.shared.audited_traits.contains(&trait_def)
                            && !self.shared.unaudited_traits.contains(&trait_def)
                    });
                if !trait_audited {
                    self.disqualify_call_maps(call.args, res_ty);
                }
            }
            RCallee::Indirect {
                function,
                signature,
            } => {
                self.audit_indirect_call(op, *function, *signature, call.args, res_ty);
            }
            RCallee::Runtime { .. } | RCallee::Foreign { .. } => {
                self.disqualify_call_maps(call.args, res_ty);
            }
        }
        false
    }

    fn audit_direct_call(
        &mut self,
        (b_id, op_idx): (RBlockId, usize),
        op: &Op,
        link_name: mires_object::jir::interns::StrId,
        args: &[ValueId],
        semantic: &CallSemantic,
        res_ty: Option<TypeId>,
    ) {
        let target_info = self
            .interns
            .str(link_name)
            .and_then(|s| self.shared.supported_map_items.get(s))
            .copied();
        let call_op = target_info.map(|i| (i.map_ty, i.op)).or_else(|| {
            let CallSemantic::Standard(std_op) = semantic else {
                return None;
            };
            if let Some(op) = btree_map_op_of(*std_op) {
                let raw = if op == MapOp::New {
                    res_ty?
                } else {
                    self.val_ty(*args.first()?)?
                };
                let (_, map_ty) = map::deref_collection_kind(self.types, raw)?;
                Some((map_ty, CollectionItemOp::Basic(op)))
            } else if std_op.is_btree_map_direct_op() {
                let raw = self.val_ty(*args.first()?)?;
                let (_, map_ty) = map::deref_collection_kind(self.types, raw)?;
                Some((map_ty, CollectionItemOp::BTreeOrdered(*std_op)))
            } else if std_op.is_btree_map_iter_method() {
                let iter_ty = if matches!(
                    std_op,
                    StandardOperation::BTreeMapIterDefault
                        | StandardOperation::BTreeMapKeysDefault
                        | StandardOperation::BTreeMapValuesDefault
                        | StandardOperation::BTreeMapIntoIterDefault
                ) {
                    res_ty?
                } else {
                    self.val_ty(*args.first()?)?
                };
                let owners = deref_iter_maps(self.types, iter_ty, self.shared.active_iter_types)?;
                let map_ty = *owners.iter().next()?;
                Some((map_ty, CollectionItemOp::BTreeOrdered(*std_op)))
            } else {
                None
            }
        });
        if let Some((map_ty, op_kind)) = call_op {
            if matches!(
                op_kind,
                CollectionItemOp::Basic(MapOp::Entry | MapOp::IterMut | MapOp::ValuesMut)
            ) {
                self.audit.maps_with_mut_handle.insert(map_ty);
            } else if op_kind == CollectionItemOp::Basic(MapOp::GetMut)
                && self.shared.active_maps.contains(&map_ty)
            {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_mut_result_is_local_only(self.func, self.uses(), b_id, op_idx, res) {
                        self.audit.maps_with_mut_handle.insert(map_ty);
                    }
                }
            } else if op_kind == CollectionItemOp::Basic(MapOp::Get)
                && self.shared.active_maps.contains(&map_ty)
            {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_result_is_identity_free(self.func, self.uses(), res) {
                        self.audit.maps_with_get_identity.insert(map_ty);
                    }
                }
            }
        } else if self.interns.str(link_name).is_none() {
            self.disqualify_call_maps(args, res_ty);
        }
    }

    fn audit_indirect_call(
        &mut self,
        op: &Op,
        function: ValueId,
        signature: TypeId,
        args: &[ValueId],
        res_ty: Option<TypeId>,
    ) {
        // Tier A: local constant-target resolution (traces `Copy`/`Move`/
        // `Cast(PointerCoercion|Subtype)` and single-pred block params to a known audited function
        // symbol).
        self.ensure_single_pred_params();
        let tier_a_target = resolve_indirect_fn_target(
            self.func,
            self.types,
            self.interns,
            &self.def_map,
            self.single_pred_params(),
            function,
        );
        let indirect_audited = if let Some(target_str) = tier_a_target {
            if (self.shared.is_audited_fn)(target_str) {
                if let Some(info) = self.shared.supported_map_items.get(target_str) {
                    if self.shared.active_maps.contains(&info.map_ty) {
                        match info.op {
                            CollectionItemOp::Basic(
                                MapOp::GetMut | MapOp::Entry | MapOp::IterMut | MapOp::ValuesMut,
                            ) => {
                                self.audit.maps_with_mut_handle.insert(info.map_ty);
                            }
                            CollectionItemOp::Basic(MapOp::Get) => {
                                if let Some(res) = op.result {
                                    self.ensure_uses();
                                    if !get_result_is_identity_free(self.func, self.uses(), res) {
                                        self.audit.maps_with_get_identity.insert(info.map_ty);
                                    }
                                }
                            }
                            CollectionItemOp::Basic(
                                MapOp::New
                                | MapOp::WithCapacity
                                | MapOp::WithHasher
                                | MapOp::WithCapacityAndHasher
                                | MapOp::Clone
                                | MapOp::Len
                                | MapOp::IsEmpty
                                | MapOp::Clear
                                | MapOp::ContainsKey
                                | MapOp::GetKeyValue
                                | MapOp::Insert
                                | MapOp::Remove
                                | MapOp::RemoveEntry
                                | MapOp::Iter
                                | MapOp::Keys
                                | MapOp::Values
                                | MapOp::IntoIter
                                | MapOp::IntoKeys
                                | MapOp::IntoValues
                                | MapOp::Reserve
                                | MapOp::ShrinkToFit
                                | MapOp::ShrinkTo
                                | MapOp::Drop,
                            )
                            | CollectionItemOp::BTreeOrdered(_)
                            | CollectionItemOp::HashAux(_) => {}
                        }
                    }
                }
                true
            } else {
                false
            }
        } else {
            // Tier B: closed-world `FnPtr` signature audit.
            self.shared
                .fn_ptr_audit
                .is_sig_audited(self.types, signature)
        };
        if !indirect_audited {
            self.disqualify_call_maps(args, res_ty);
        }
    }

    fn audit_discriminant_op(&mut self, base: ValueId) {
        // Direct discriminant reads/writes on a candidate collection or active iterator/entry-handle
        // would observe/mutate `.TAG` on baseline fields. (`Entry<K, V>` is intentionally NOT in
        // `active_iter_types`, so user `match map.entry(k)` remains legal.)
        if let Some(ty) = self.val_ty(base) {
            let unpeeled_base = unpeeled_pointee_or_self(self.types, ty);
            if let Some(owners) = self.shared.active_iter_types.get(&unpeeled_base) {
                self.audit.disqualified_maps.extend(owners.iter().copied());
            }
            if let Some((_, map_ty)) = map::deref_collection_kind(self.types, ty) {
                self.audit.disqualified_maps.insert(map_ty);
            }
            if let Some(owners) = deref_iter_maps(self.types, ty, self.shared.active_iter_types) {
                self.audit.disqualified_maps.extend(owners.iter().copied());
            }
        }
    }

    fn audit_slice_view(&mut self, ptr: ValueId, res_ty: Option<TypeId>) {
        // Forming a slice view (`from_raw_parts` / `Vec::as_slice`) over matching non-iterator
        // elements preserves element carriers without observing baseline fields. Fail closed on
        // mismatched pointee element types or active iterators.
        let active_iters = self.shared.active_iter_types;
        let safe_slice_view = self
            .val_ty(ptr)
            .zip(res_ty)
            .is_some_and(|(src_ty, dst_ty)| {
                let (Some(src_pt), Some(dst_pt)) = (
                    ptr_pointee_unpeeled(self.types, src_ty),
                    ptr_pointee_unpeeled(self.types, dst_ty),
                ) else {
                    return false;
                };
                let src_elem =
                    unwrap_seq_and_maybe_uninit_keeping_iter(self.types, src_pt, active_iters);
                let dst_elem =
                    unwrap_seq_and_maybe_uninit_keeping_iter(self.types, dst_pt, active_iters);
                self.types.peeled(src_elem) == self.types.peeled(dst_elem)
                    && lookup_active_iter(self.types, src_pt, active_iters).is_none()
                    && lookup_active_iter(self.types, dst_pt, active_iters).is_none()
                    && lookup_active_iter(self.types, src_elem, active_iters).is_none()
                    && lookup_active_iter(self.types, dst_elem, active_iters).is_none()
            });
        if !safe_slice_view {
            if let Some(ty) = self.val_ty(ptr) {
                self.disqualify_all_maps(ty);
            }
            if let Some(ty) = res_ty {
                self.disqualify_all_maps(ty);
            }
        }
    }

    fn audit_binary(&mut self, bin_op: BinaryOp, l: ValueId, res_ty: Option<TypeId>) {
        match bin_op {
            BinaryOp::Offset => {
                // Pointer arithmetic (`BinaryOp::Offset`) mirrors `Intrinsic("offset")`: only safe
                // over non-map/non-iter element pointers.
                let safe_offset = self.val_ty(l).is_some_and(|ty| {
                    is_non_map_elem_ptr(self.types, ty, self.shared.active_iter_types)
                });
                if !safe_offset {
                    if let Some(ty) = self.val_ty(l) {
                        self.disqualify_all_maps(ty);
                    }
                    if let Some(ty) = res_ty {
                        self.disqualify_all_maps(ty);
                    }
                }
            }
            BinaryOp::Add
            | BinaryOp::AddUnchecked
            | BinaryOp::AddWithOverflow
            | BinaryOp::Sub
            | BinaryOp::SubUnchecked
            | BinaryOp::SubWithOverflow
            | BinaryOp::Mul
            | BinaryOp::MulUnchecked
            | BinaryOp::MulWithOverflow
            | BinaryOp::Div
            | BinaryOp::Rem
            | BinaryOp::BitXor
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::Shl
            | BinaryOp::ShlUnchecked
            | BinaryOp::Shr
            | BinaryOp::ShrUnchecked
            | BinaryOp::Eq
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Ne
            | BinaryOp::Ge
            | BinaryOp::Gt
            | BinaryOp::Cmp => {}
        }
    }

    fn audit_native_map(
        &mut self,
        b_id: RBlockId,
        op_idx: usize,
        op: &Op,
        nm: &mires_jir_ssa::repr::NativeMapOp,
        res_ty: Option<TypeId>,
    ) {
        // Already-inlined `OpKind::NativeMap` from pass-1 B1 can appear when pass-2 re-plans after
        // a post-O `HeapPlan` mode upgrade (`driver.rs`). Verify receiver/key consistency (fail
        // closed on mismatch), preserve boxed Tier-2 value layout, and audit
        // `SlotReadRef`/`SlotReadVal` uses.
        use mires_jir_ssa::repr::NativeMapAction;
        let map_ty = nm.meta.map_ty;
        let receiver_matches = match nm.action.map_operand() {
            Some(map_v) => self
                .val_ty(map_v)
                .and_then(|t| map::deref_collection_kind(self.types, t))
                .is_some_and(|(_, m)| m == map_ty),
            None => match &nm.action {
                NativeMapAction::New | NativeMapAction::WithCapacity { .. } => res_ty
                    .and_then(|t| map::collection_kind_of(self.types, t))
                    .is_some_and(|(_, m)| m == map_ty),
                NativeMapAction::SlotIsHit { slot } => self
                    .val_ty(*slot)
                    .and_then(|t| map::collection_kind_of(self.types, t))
                    .is_some_and(|(_, m)| m == map_ty),
                NativeMapAction::Len { .. }
                | NativeMapAction::IsEmpty { .. }
                | NativeMapAction::Has { .. }
                | NativeMapAction::Probe { .. }
                | NativeMapAction::SlotReadVal { .. }
                | NativeMapAction::SlotReadRef { .. }
                | NativeMapAction::SlotWriteVal { .. }
                | NativeMapAction::Tier1Field { .. }
                | NativeMapAction::Insert { .. }
                | NativeMapAction::SetInsert { .. }
                | NativeMapAction::Remove { .. }
                | NativeMapAction::Clear { .. }
                | NativeMapAction::Reserve { .. } => false,
            },
        };
        let mut key_has_map_or_iter = false;
        match &nm.action {
            NativeMapAction::Has { key, .. }
            | NativeMapAction::Probe { key, .. }
            | NativeMapAction::Insert { key, .. }
            | NativeMapAction::SetInsert { key, .. }
            | NativeMapAction::Remove { key, .. } => {
                key.for_each_use(|kv| {
                    if let Some(kt) = self.val_ty(kv) {
                        if ty_contains_map_or_iter(self.types, kt, self.shared.active_iter_types) {
                            key_has_map_or_iter = true;
                        }
                    }
                });
            }
            NativeMapAction::New
            | NativeMapAction::WithCapacity { .. }
            | NativeMapAction::Len { .. }
            | NativeMapAction::IsEmpty { .. }
            | NativeMapAction::SlotIsHit { .. }
            | NativeMapAction::SlotReadVal { .. }
            | NativeMapAction::SlotReadRef { .. }
            | NativeMapAction::SlotWriteVal { .. }
            | NativeMapAction::Tier1Field { .. }
            | NativeMapAction::Clear { .. }
            | NativeMapAction::Reserve { .. } => {}
        }
        if !receiver_matches || key_has_map_or_iter {
            self.audit.disqualified_maps.insert(map_ty);
            let mut used = Vec::new();
            nm.action.for_each_use(|u| used.push(u));
            self.disqualify_host_boundary(&used, res_ty);
            return;
        }
        if self.shared.active_maps.contains(&map_ty) {
            match self.audit.baked_native_map_meta.entry(map_ty) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(Some(nm.meta));
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    if *slot.get() != Some(nm.meta) {
                        *slot.get_mut() = None;
                    }
                }
            }
        }
        if !nm.meta.kind().is_tier1()
            && !nm.meta.unboxed_values()
            && self.shared.active_maps.contains(&map_ty)
        {
            self.audit.maps_with_mut_handle.insert(map_ty);
        }
        match &nm.action {
            NativeMapAction::SlotReadRef { mutable: true, .. }
                if self.shared.active_maps.contains(&map_ty) =>
            {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_mut_result_is_local_only_from(
                        self.func,
                        self.uses(),
                        b_id,
                        op_idx,
                        res,
                        GetRefAuditKind::Direct,
                    ) {
                        self.audit.maps_with_mut_handle.insert(map_ty);
                    }
                }
            }
            NativeMapAction::SlotReadRef { mutable: false, .. }
                if self.shared.active_maps.contains(&map_ty) =>
            {
                if let Some(res) = op.result {
                    self.ensure_uses();
                    if !get_result_is_identity_free_from(
                        self.func,
                        self.uses(),
                        res,
                        GetRefAuditKind::Direct,
                    ) {
                        self.audit.maps_with_get_identity.insert(map_ty);
                    }
                }
            }
            NativeMapAction::SlotReadVal { .. } => {
                if let Some(ty) = res_ty {
                    self.memo.collect_iter_maps_by_value(
                        self.types,
                        ty,
                        self.shared.active_iter_types,
                        &mut self.audit.maps_with_iter_copy,
                    );
                }
            }
            NativeMapAction::New
            | NativeMapAction::WithCapacity { .. }
            | NativeMapAction::Len { .. }
            | NativeMapAction::IsEmpty { .. }
            | NativeMapAction::Has { .. }
            | NativeMapAction::Probe { .. }
            | NativeMapAction::SlotIsHit { .. }
            | NativeMapAction::SlotReadRef { .. }
            | NativeMapAction::SlotWriteVal { .. }
            | NativeMapAction::Tier1Field { .. }
            | NativeMapAction::Insert { .. }
            | NativeMapAction::SetInsert { .. }
            | NativeMapAction::Remove { .. }
            | NativeMapAction::Clear { .. }
            | NativeMapAction::Reserve { .. } => {}
        }
    }

    fn log_op_disqualify(&self, op: &Op, before_op: &BTreeSet<TypeId>) {
        if !repr_debug() || self.audit.disqualified_maps.len() <= before_op.len() {
            return;
        }
        let op_tag = match &op.kind {
            OpKind::Const(_) => "Const",
            OpKind::Copy(_) => "Copy",
            OpKind::Move(_) => "Move",
            OpKind::Deref(_) => "Deref",
            OpKind::Repeat { .. } => "Repeat",
            OpKind::Aggregate { .. } => "Aggregate",
            OpKind::Field { .. } => "Field",
            OpKind::SetField { .. } => "SetField",
            OpKind::Discriminant(_) => "Discriminant",
            OpKind::SetDiscriminant { .. } => "SetDiscriminant",
            OpKind::CellAlloc(_) => "CellAlloc",
            OpKind::CellLoad(_) => "CellLoad",
            OpKind::CellStore { .. } => "CellStore",
            OpKind::BorrowView { .. } => "BorrowView",
            OpKind::Drop { .. } => "Drop",
            OpKind::StoreThrough { .. } => "StoreThrough",
            OpKind::RawView { .. } => "RawView",
            OpKind::SliceView { .. } => "SliceView",
            OpKind::Binary { .. } => "Binary",
            OpKind::Unary { .. } => "Unary",
            OpKind::Cast { .. } => "Cast",
            OpKind::Intrinsic { name, .. } => self.interns.str(*name).unwrap_or("Intrinsic"),
            OpKind::Host { .. } => "Host",
            OpKind::Call { .. } => "Call",
            OpKind::Assert { .. } => "Assert",
            OpKind::SpillRead(_) => "SpillRead",
            OpKind::SpillWrite { .. } => "SpillWrite",
            OpKind::NativeMap(_) => "NativeMap",
            OpKind::VtableEq { .. } => "VtableEq",
        };
        log_disqualify(
            op_tag,
            self.item_name,
            before_op,
            self.audit,
            self.shared.active_maps,
        );
    }
}

/// True if `ty` is a slice reference/raw-pointer (`&[T]`, `&mut [T]`, `*const [T]`, `*mut [T]`)
/// whose element `T` is NOT itself a native collection or active iterator.
fn is_slice_or_elem_non_map_ptr(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let peeled = types.peeled(ty);
    let pointee = match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            types.peeled(*pointee)
        }
        _ => return false,
    };
    let elem = match types.get(pointee).map(|d| &d.kind) {
        Some(TypeKind::Slice(e)) => *e,
        _ => return false,
    };
    !is_direct_map_or_iter(types, elem, active_iter_types)
}

/// True if `ty` is a raw pointer / reference to a sized container `T` that is NOT directly a
/// native collection or active iterator.
fn is_non_map_elem_ptr(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let peeled = types.peeled(ty);
    let pointee = match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => return false,
    };
    !is_direct_map_or_iter(types, pointee, active_iter_types)
}

fn is_direct_map_or_iter(
    types: &TypeTable,
    ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    map::collection_kind_of(types, ty).is_some()
        || lookup_active_iter(types, ty, active_iter_types).is_some()
}

fn unwrap_seq_and_maybe_uninit_keeping_iter(
    types: &TypeTable,
    mut ty: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> TypeId {
    for _ in 0..4 {
        if lookup_active_iter(types, ty, active_iter_types).is_some() {
            return ty;
        }
        let peeled = types.peeled(ty);
        match types.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => {
                ty = *e;
            }
            Some(TypeKind::Adt {
                kind: AdtKind::Union { fields, .. },
                ..
            }) => {
                let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
                let Some(first) = non_zst.next() else {
                    break;
                };
                if non_zst.next().is_some() {
                    break;
                }
                ty = first.ty;
            }
            _ => break,
        }
    }
    if lookup_active_iter(types, ty, active_iter_types).is_some() {
        ty
    } else {
        types.peeled(ty)
    }
}

fn ptr_pointee_unpeeled(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let p = types.peeled(ty);
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        types.get(p).map(|d| &d.kind)
    {
        Some(*pointee)
    } else {
        None
    }
}

fn virtual_receiver_principal(types: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let mut cur = types.peeled(ty);
    for _ in 0..4 {
        let desc = types.get(cur)?;
        match &desc.kind {
            TypeKind::Dynamic { principal, .. } => return *principal,
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                cur = types.peeled(*pointee);
            }
            TypeKind::Adt { args, .. } if desc.candidate() == RepresentationCandidate::Box => {
                cur = types.peeled(*args.first()?);
            }
            TypeKind::Adt { .. }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Str
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Tuple(_)
            | TypeKind::FnPtr { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine { .. }
            | TypeKind::Pattern { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Opaque => return None,
        }
    }
    None
}

/// True if `from` -> `to` is a non-type-punning pointer/ref cast between `T` and `T` or between
/// `[T]`/`[T; N]`/`MaybeUninit<T>` and `T`, where `T` is NOT directly a native collection or
/// active iterator.
fn is_harmless_container_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled(types, from),
        ptr_pointee_unpeeled(types, to),
    ) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit_keeping_iter(types, a, active_iter_types);
    let eb = unwrap_seq_and_maybe_uninit_keeping_iter(types, b, active_iter_types);
    types.peeled(ea) == types.peeled(eb)
        && !is_direct_map_or_iter(types, ea, active_iter_types)
        && !is_direct_map_or_iter(types, eb, active_iter_types)
}

/// Inside non-zeroed `Box` constructors (`Box::new` / `Box::try_new` / `Box::pin`), converting
/// `*mut T` into `Box<T>` is a same-pointee identity representation cast even when `T` is a
/// direct native map/set (still failing closed on active iterators/entries).
fn is_harmless_box_ctor_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled(types, from),
        ptr_pointee_unpeeled(types, to),
    ) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit_keeping_iter(types, a, active_iter_types);
    let eb = unwrap_seq_and_maybe_uninit_keeping_iter(types, b, active_iter_types);
    types.peeled(ea) == types.peeled(eb)
        && lookup_active_iter(types, ea, active_iter_types).is_none()
        && lookup_active_iter(types, eb, active_iter_types).is_none()
}

/// Inside `alloc` backing-storage wrappers (`alloc_elems`, `mires_box_new`, `mires_typed_alloc`,
/// `RawVec`, `Box::drop`), casting between `*mut u8`/`*mut [u8]` and `*mut T` allocates or frees
/// typed JS element slots — valid both for containers holding maps and for direct native
/// `HashMap`/`HashSet`/`BTreeMap` elements (the slot holds the JS map/set value, never an
/// internal raw-table byte array), while still failing closed on active iterators/entries.
fn is_alloc_u8_container_ptr_cast(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
) -> bool {
    let (Some(a), Some(b)) = (
        ptr_pointee_unpeeled(types, from),
        ptr_pointee_unpeeled(types, to),
    ) else {
        return false;
    };
    let ea = unwrap_seq_and_maybe_uninit_keeping_iter(types, a, active_iter_types);
    let eb = unwrap_seq_and_maybe_uninit_keeping_iter(types, b, active_iter_types);
    let is_u8 = |ty: TypeId| types.byte_element(types.peeled(ty));
    let is_iter = |ty: TypeId| lookup_active_iter(types, ty, active_iter_types).is_some();
    (is_u8(ea) && !is_iter(eb)) || (is_u8(eb) && !is_iter(ea))
}

/// Host callback / task / try / `HostBox` markers only capture a Rust closure environment or boxed
/// value behind an opaque JS wrapper invoking the audited Rust body and drop glue; JS never
/// inspects or marshals captured or boxed fields. (`rawtojs` / `rawfromjs` pass raw Rust values
/// directly as `JsValue` and MUST remain excluded.)
fn is_opaque_closure_host_payload(interns: &Interns, payload: &HostPayload) -> bool {
    matches!(
        payload,
        HostPayload::Marker { section, .. }
            if matches!(
                interns.str(*section),
                Some(
                    "mires.host.callback0"
                        | "mires.host.callback1"
                        | "mires.host.callback2"
                        | "mires.host.callback3"
                        | "mires.host.callback4"
                        | "mires.host.callbackmut"
                        | "mires.host.callbackonce"
                        | "mires.host.callbackdisposable"
                        | "mires.host.callbackscoped"
                        | "mires.host.callbackscopedmut"
                        | "mires.host.callbackscopedonce"
                        | "mires.host.task"
                        | "mires.host.try"
                        | "mires.host.boxnew"
                        | "mires.host.boxref"
                        | "mires.host.boxmut"
                        | "mires.host.boxval"
                        | "mires.host.boxtake"
                        | "mires.host.boxdrop"
                        | "mires.host.boxalive"
                )
            )
    )
}

fn is_transparent_unwrap_step(types: &TypeTable, unpeeled_ty: TypeId, field_ty: TypeId) -> bool {
    let peeled = types.peeled(unpeeled_ty);
    unpeeled_ty != peeled && types.peeled(field_ty) == peeled
}

fn unpeeled_pointee_or_self(types: &TypeTable, ty: TypeId) -> TypeId {
    match types.get(types.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => ty,
    }
}

/// Checks whether `StoreThrough { ptr, .. }` at `op_idx` is guaranteed to be fused by
/// `fuse.rs::inline_adjacent_place_views` into a direct JS property or array-index assignment
/// (never materializing `ptr` into `__rt.overwrite` and never landing on a transparent/erased
/// newtype or niche-enum payload).
fn is_inlined_non_transparent_member_store(
    func: &Func,
    types: &TypeTable,
    block: &mires_jir_ssa::repr::RBlock,
    op_idx: usize,
    ptr: ValueId,
    uses: &FuncUses<'_>,
) -> bool {
    if op_idx == 0 || op_idx >= block.plain_ops.len() {
        return false;
    }
    let prev = &block.plain_ops[op_idx - 1];
    if prev.result != Some(ptr) {
        return false;
    }
    let OpKind::BorrowView { root, path, .. } = &prev.kind else {
        return false;
    };
    let single_use = uses
        .op_uses
        .get(ptr.0 as usize)
        .is_some_and(|u| u.len() == 1)
        && uses.term_uses.get(ptr.0 as usize).is_none_or(Vec::is_empty);
    if !single_use {
        return false;
    }
    let Some((last, prefix)) = path.split_last() else {
        return false;
    };
    let Some(mut cur_ty) = func.root_ty(*root) else {
        return false;
    };
    for step in prefix {
        match step {
            Proj::Field { ty: field_ty, .. } => {
                cur_ty = *field_ty;
            }
            Proj::Downcast { .. } => {}
            Proj::Deref => {
                let Some(pointee) = deref_step_pointee(types, cur_ty) else {
                    return false;
                };
                cur_ty = pointee;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                let peeled = types.peeled(cur_ty);
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    types.get(peeled).map(|d| &d.kind)
                else {
                    return false;
                };
                cur_ty = *element;
            }
        }
    }
    match last {
        Proj::Field { .. } => {
            // Must inspect unpeeled `cur_ty`: a transparent/erased newtype or niche enum payload
            // projects in-place with no JS property, causing `StoreThrough` to call
            // `__rt.overwrite` on the collection itself.
            let Some(desc) = types.get(cur_ty) else {
                return false;
            };
            if desc.js.transparent.is_some() {
                return false;
            }
            match &desc.kind {
                TypeKind::Tuple(_) | TypeKind::Closure { .. } => true,
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                } => true,
                TypeKind::Adt {
                    kind: AdtKind::Enum { .. },
                    ..
                } => !matches!(
                    types.enum_repr(cur_ty),
                    Some(
                        mires_object::jir::types::EnumRepr::Specialized(
                            mires_object::jir::types::SpecializedEnumRepr::NullNiche { .. }
                                | mires_object::jir::types::SpecializedEnumRepr::SentinelNiche { .. }
                                | mires_object::jir::types::SpecializedEnumRepr::ErrBox { .. }
                        ) | mires_object::jir::types::EnumRepr::Wire(
                            mires_object::jir::types::WireEnumRepr::Number { .. }
                        )
                    )
                ),
                TypeKind::Adt {
                    kind: AdtKind::Union { .. } | AdtKind::Opaque,
                    ..
                }
                | TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
                | TypeKind::Str
                | TypeKind::Array { .. }
                | TypeKind::Slice(_)
                | TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::FnDef { .. }
                | TypeKind::CoroutineClosure { .. }
                | TypeKind::Coroutine { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Pattern { .. }
                | TypeKind::Foreign(_)
                | TypeKind::Opaque => false,
            }
        }
        Proj::Index(_) | Proj::ConstantIndex { .. } => {
            let peeled = types.peeled(cur_ty);
            matches!(
                types.get(peeled).map(|d| &d.kind),
                Some(TypeKind::Array { .. } | TypeKind::Slice(_))
            )
        }
        Proj::Deref | Proj::Downcast { .. } | Proj::Subslice { .. } => false,
    }
}

/// Checks if a projection path steps `Proj::Field` directly into a native collection or active
/// iterator struct (allowing transparent/newtype wrapper unwraps such as `Copied<Keys>.it`).
fn check_path_field_into_map(
    types: &TypeTable,
    mut ty: TypeId,
    path: &[Proj],
    active_iter_types: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    for step in path {
        if let Proj::Field { ty: field_ty, .. } = step {
            if let Some(owners) = active_iter_types.get(&ty) {
                disqualified.extend(owners.iter().copied());
                return;
            }
            if types.is_zst(*field_ty) || is_transparent_unwrap_step(types, ty, *field_ty) {
                ty = *field_ty;
                continue;
            }
            if let Some((_, map_ty)) = map::collection_kind_of(types, ty) {
                disqualified.insert(map_ty);
                return;
            }
            if let Some((_, owners)) = lookup_active_iter(types, ty, active_iter_types) {
                disqualified.extend(owners.iter().copied());
                return;
            }
            ty = *field_ty;
            continue;
        }
        ty = types.peeled(ty);
        let Some(desc) = types.get(ty) else {
            return;
        };
        match step {
            Proj::Deref => {
                let Some(pointee) = deref_step_pointee(types, ty) else {
                    return;
                };
                ty = pointee;
            }
            Proj::Field { .. } => unreachable!(),
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                let (TypeKind::Array { element, .. } | TypeKind::Slice(element)) = desc.kind else {
                    return;
                };
                ty = element;
            }
            Proj::Downcast { .. } => {}
        }
    }
}
