//! Shared whole-program universe-merging, post-O IR reachability, static-path auditing, and
//! descriptor-agreement helpers used across `flat_i64_array`, `pod_flat`, and `soa_vec`.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{Func, NativeRcAction, NativeRcPointeeShape, OpKind, RCallee};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CallSemantic, CastKind, ConstTree, DropGlue, StaticRef, StaticStep, TypeId,
    VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldDescriptor, FieldKey, IteratorIdentity, PinnedBoundary,
    RepresentationCandidate, TypeDescriptor, TypeKind, TypeTable,
};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::{
    build_vtable_ref_map, collect_unsize_vtables_with, intrinsic_never_uses_fallback,
    reachable_blocks,
};
use crate::analysis::heap::{
    build_drop_glue_map, drop_targets_native_string, drop_targets_noop_native_vec_for_heap,
    is_unsafe_cell_descriptor, native_rc_drop_item_elem_tys, HeapPlan,
};
use crate::analysis::reach::{self, InterceptedOpPolicy};
use crate::analysis::type_escape::{
    lookup_desc, peel_global, visit_reachable_types, ChildTypeMode,
};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::lower::js::value;
use crate::opts::Opts;
use crate::ptr_key::InternsKey;

/// Whether `name`/`item` is a compiler-synthesized helper or metadata item without JIR bodies
/// that post-SSA boundary audits may treat as non-opaque.
pub(crate) fn is_synthesized_opaque(name: &str, item: &LinkItem) -> bool {
    match item.kind {
        ItemKind::Fn => crate::lower::js::i64_pair::HELPER_NAMES.contains(&name),
        _ => {
            crate::lower::js::i64_pair::HELPER_NAMES.contains(&name)
                || (item.jir.summary().is_none() && item.jir.interns().is_none())
        }
    }
}

/// Whether `name` is a low-level Rust allocator foreign symbol (`__rust_alloc*` / `__rust_dealloc` /
/// `__rust_realloc`), excluding `__rust_alloc_error_handler`.
pub(crate) fn is_raw_alloc_symbol(name: &str) -> bool {
    (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
        || name.contains("__rust_dealloc")
        || name.contains("__rust_realloc")
}

/// Whether an `OpKind::Call` crosses a host, runtime, or non-allocator foreign boundary.
pub(crate) fn call_crosses_host_boundary(
    callee: &RCallee,
    semantic: &CallSemantic,
    interns: &Interns,
) -> bool {
    semantic.is_host()
        || matches!(callee, RCallee::Runtime { .. })
        || matches!(
            callee,
            RCallee::Foreign { symbol, .. }
                if !interns.str(*symbol).is_some_and(is_raw_alloc_symbol)
        )
}

/// Whether cross-crate descriptor agreement checks `js.pointer_form`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PointerFormAgreement {
    /// Ignore `js.pointer_form` when comparing cross-crate descriptors (used by `PodFlat`).
    Ignore,
    /// Require identical `js.pointer_form` across crates (used by `FlatI64Array`).
    Exact,
}

/// Merged global type descriptors and cross-universe facts across all live `Interns` universes.
pub(crate) struct MergedUniverse<'a> {
    pub(crate) global: BTreeMap<TypeId, TypeDescriptor>,
    pub(crate) unsafe_cells: BTreeSet<TypeId>,
    pub(crate) export_schema_roots: Vec<(TypeId, &'a Interns)>,
    pub(crate) disqualified: BTreeSet<TypeId>,
}

/// Collects each unique [`Interns`] universe referenced by `live` items in deterministic order.
pub(crate) fn collect_unique_universes<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> Vec<&'a Interns> {
    let mut universes = Vec::new();
    let mut seen = BTreeSet::new();
    for name in live {
        let Some(interns) = table.get(name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        if seen.insert(InternsKey::of(interns)) {
            universes.push(interns);
        }
    }
    universes
}

/// Collects every `UnsafeCell` descriptor [`TypeId`] present in a single `Interns` universe.
pub(crate) fn collect_local_unsafe_cells(interns: &Interns) -> BTreeSet<TypeId> {
    interns
        .types
        .iter()
        .filter(|d| is_unsafe_cell_descriptor(d, interns))
        .map(|d| d.id)
        .collect()
}

/// Cross-crate structural agreement check comparing layout facts and field `(ty, offset)` pairs
/// while ignoring crate-local `StrId` indices.
pub(crate) fn descriptors_structurally_agree(
    a: &TypeDescriptor,
    b: &TypeDescriptor,
    pointer_form: PointerFormAgreement,
) -> bool {
    let pointer_form_mismatch =
        pointer_form == PointerFormAgreement::Exact && a.js.pointer_form() != b.js.pointer_form();
    if a.layout != b.layout
        || a.js.is_indirect != b.js.is_indirect
        || a.js.transparent != b.js.transparent
        || a.js.peeled != b.js.peeled
        || a.js.unsized_tail() != b.js.unsized_tail()
        || a.js.crosses_transparent_union != b.js.crosses_transparent_union
        || pointer_form_mismatch
        || a.candidate() != b.candidate()
        || a.boundary() != b.boundary()
        || a.boundary_kind() != b.boundary_kind()
        || a.iterator() != b.iterator()
        || a.abi() != b.abi()
    {
        return false;
    }
    let fields_agree = |fa: &[FieldDescriptor], fb: &[FieldDescriptor]| {
        fa.len() == fb.len()
            && fa
                .iter()
                .zip(fb.iter())
                .all(|(x, y)| x.ty == y.ty && x.offset == y.offset)
    };
    match (&a.kind, &b.kind) {
        (
            TypeKind::Adt {
                def: da,
                kind: AdtKind::Struct { fields: fa, .. },
                ..
            },
            TypeKind::Adt {
                def: db,
                kind: AdtKind::Struct { fields: fb, .. },
                ..
            },
        ) => da == db && fields_agree(fa.as_slice(), fb.as_slice()),
        (TypeKind::Tuple(ea), TypeKind::Tuple(eb)) => {
            ea == eb && fields_agree(a.aggregate_fields(), b.aggregate_fields())
        }
        (
            TypeKind::Array {
                element: ea,
                length: la,
            },
            TypeKind::Array {
                element: eb,
                length: lb,
            },
        ) => ea == eb && la == lb,
        (
            TypeKind::Integer {
                signed: sa,
                width: wa,
            },
            TypeKind::Integer {
                signed: sb,
                width: wb,
            },
        ) => sa == sb && wa == wb,
        (TypeKind::Pattern(pa), TypeKind::Pattern(pb)) => pa == pb,
        (ka, kb) => std::mem::discriminant(ka) == std::mem::discriminant(kb),
    }
}

/// Merges descriptors across all live `universes`, recording `UnsafeCell`s, `export_schema` roots,
/// and any `TypeId` whose descriptors disagree structurally across crates.
pub(crate) fn merge_universes<'a>(
    universes: &[&'a Interns],
    pointer_form: PointerFormAgreement,
) -> MergedUniverse<'a> {
    let mut global: BTreeMap<TypeId, TypeDescriptor> = BTreeMap::new();
    let mut unsafe_cells = BTreeSet::new();
    let mut export_schema_roots = Vec::new();
    let mut disqualified = BTreeSet::new();

    for &interns in universes {
        for desc in interns.types.iter() {
            if is_unsafe_cell_descriptor(desc, interns) {
                unsafe_cells.insert(desc.id);
            }
            if interns.export_schema(desc.id).is_some() {
                export_schema_roots.push((desc.id, interns));
            }
            match global.get(&desc.id) {
                Some(existing) => {
                    if !descriptors_structurally_agree(existing, desc, pointer_form) {
                        disqualified.insert(desc.id);
                    }
                }
                None => {
                    global.insert(desc.id, desc.clone());
                }
            }
        }
    }

    MergedUniverse {
        global,
        unsafe_cells,
        export_schema_roots,
        disqualified,
    }
}

/// Shared descriptor header predicate for plain indirect, non-ZST, non-drop, non-special-repr,
/// non-boundary, non-iterator, non-`UnsafeCell` layout candidates (`PodFlat` / `FlatI64Array`).
pub(crate) fn is_plain_indirect_candidate_desc(
    desc: &TypeDescriptor,
    unsafe_cells: Option<&BTreeSet<TypeId>>,
) -> bool {
    desc.js.peeled == desc.id
        && desc.js.transparent.is_none()
        && !desc.js.crosses_transparent_union
        && desc.js.unsized_tail().is_none()
        && desc.js.is_indirect
        && desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.layout.needs_drop()
        && !desc.layout.has_own_drop()
        && desc.candidate() == RepresentationCandidate::None
        && desc.boundary() == PinnedBoundary::None
        && desc.boundary_kind() == BoundaryKind::None
        && desc.iterator() == IteratorIdentity::None
        && !unsafe_cells.is_some_and(|cells| cells.contains(&desc.id))
}

/// Inserts every [`TypeId`] transitively reachable from `root` under `ChildTypeMode::Full` into
/// `disqualified`.
pub(crate) fn disqualify_type_closure(
    root: TypeId,
    interns: &Interns,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let mut visited = BTreeSet::new();
    visit_reachable_types(
        [root],
        |ty| lookup_desc(ty, &interns.types, global),
        Some(interns),
        ChildTypeMode::Full,
        &mut visited,
        |ty, _| {
            disqualified.insert(ty);
            true
        },
    );
}

/// Events emitted while walking a `ConstTree::StaticField` / `ConstTree::StaticSlice` path.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StaticPathEvent {
    /// Stepping through a named or indexed struct/union/enum field of `ty` (peeled: `peeled`).
    Field { ty: TypeId, peeled: TypeId },
    /// About to index into a type whose peeled target is `peeled`, before resolving its descriptor.
    BeforeIndex { peeled: TypeId },
    /// Indexing into a `TypeKind::Tuple` `ty` (peeled: `peeled`).
    TupleIndex { ty: TypeId, peeled: TypeId },
    /// Reached the end of `path` with final peeled type `peeled`.
    Final { peeled: TypeId },
}

/// Walks a static projection `path` rooted at `target`, emitting [`StaticPathEvent`] callbacks
/// and failing closed by disqualifying `s_body.ty`'s entire type closure if any step cannot be
/// resolved against the static's type descriptors.
pub(crate) fn walk_static_path<'p>(
    target: &StaticRef,
    path: impl IntoIterator<Item = &'p StaticStep>,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    disqualified: &mut BTreeSet<TypeId>,
    mut on_event: impl FnMut(StaticPathEvent, &mut BTreeSet<TypeId>),
) {
    let Some(static_name) = interns.str(target.link_name) else {
        return;
    };
    let Some(static_item) = table.get(static_name) else {
        return;
    };
    let (Some(s_body), Some(s_interns)) = (
        static_item.jir.body().and_then(Body::as_static),
        static_item.jir.interns(),
    ) else {
        return;
    };
    let mut cur = s_body.ty;
    for step in path {
        let peeled = peel_global(cur, global);
        match step {
            StaticStep::Field(field_name) => {
                on_event(StaticPathEvent::Field { ty: cur, peeled }, disqualified);
                let wanted = interns.str(*field_name);
                let next = lookup_desc(peeled, &s_interns.types, global).and_then(|desc| {
                    let fields = match &desc.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                            ..
                        } => fields.as_slice(),
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } => variants.first()?.fields.as_slice(),
                        _ => return None,
                    };
                    fields.iter().find_map(|f| {
                        let fname = match f.key {
                            FieldKey::Name(id) => s_interns.str(id).map(str::to_owned),
                            FieldKey::Index(i) => Some(format!("_{i}")),
                            FieldKey::Transparent => None,
                        };
                        (fname.as_deref() == wanted).then_some(f.ty)
                    })
                });
                let Some(next_ty) = next else {
                    disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                    return;
                };
                cur = next_ty;
            }
            StaticStep::Index(idx) => {
                on_event(StaticPathEvent::BeforeIndex { peeled }, disqualified);
                let Some(desc) = lookup_desc(peeled, &s_interns.types, global) else {
                    disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                    return;
                };
                match &desc.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                        cur = *element;
                    }
                    TypeKind::Tuple(elems) => {
                        on_event(
                            StaticPathEvent::TupleIndex { ty: cur, peeled },
                            disqualified,
                        );
                        let Some(&next_ty) = elems.get(*idx as usize) else {
                            disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                            return;
                        };
                        cur = next_ty;
                    }
                    _ => {
                        disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                        return;
                    }
                }
            }
        }
    }
    let final_peeled = peel_global(cur, global);
    on_event(
        StaticPathEvent::Final {
            peeled: final_peeled,
        },
        disqualified,
    );
}

/// Collects every global, static, and vtable symbol name referenced anywhere inside `root`.
pub(crate) fn collect_const_tree_symbols(
    root: &ConstTree,
    interns: &Interns,
    enqueue: &mut impl FnMut(&str),
) {
    let mut stack = vec![root];
    while let Some(tree) = stack.pop() {
        match tree {
            ConstTree::Global { target, .. } => {
                if let Some(s) = target.link_name().and_then(|id| interns.str(id)) {
                    enqueue(s);
                }
            }
            ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
                if let Some(s) = interns.str(target.link_name) {
                    enqueue(s);
                }
            }
            ConstTree::Dyn { data, vtable, .. } => {
                if let Some(s) = interns.str(*vtable) {
                    enqueue(s);
                }
                stack.push(data);
            }
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Aggregate(subs)
            | ConstTree::Variant { fields: subs, .. }
            | ConstTree::Slice(subs)
            | ConstTree::ConstSlot { elements: subs, .. } => {
                stack.extend(subs.iter());
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => {}
        }
    }
}

/// Whether `item` is a compiler-synthesized JS export/marshal/codec boundary stub whose Phase C
/// replacement uses `item.refs` rather than its JIR function body.
pub(crate) fn is_replaced_boundary_stub(item: &LinkItem) -> bool {
    matches!(
        item.jir.semantic(),
        Some(
            BodySemantic::JsExportOut
                | BodySemantic::JsMarshalToJs
                | BodySemantic::JsMarshalFromJs
                | BodySemantic::JsCodecToJs
                | BodySemantic::JsCodecFromJs
        )
    )
}

/// Expands outgoing symbol references for non-function items (`Vtable`, `Static`) or fallback
/// items lacking post-O JIR-R IR.
pub(crate) fn expand_non_fn_or_fallback_refs(item: &LinkItem, enqueue: &mut impl FnMut(&str)) {
    for r in &item.refs {
        enqueue(r.as_str());
    }
    let Some(interns) = item.jir.interns() else {
        return;
    };
    let Some(body) = item.jir.body() else {
        return;
    };
    match body {
        Body::Vtable(vtable) => {
            if let Some(drop_fn) = vtable.drop_in_place {
                if let Some(s) = interns.str(drop_fn.link_name) {
                    enqueue(s);
                }
            }
            for method in &vtable.methods {
                match method {
                    VtableMethod::Method(target) => {
                        if let Some(s) = interns.str(target.link_name) {
                            enqueue(s);
                        }
                    }
                    VtableMethod::TraitVPtr(vptr) => {
                        if let Some(s) = interns.str(*vptr) {
                            enqueue(s);
                        }
                    }
                    VtableMethod::Vacant => {}
                }
            }
        }
        Body::Static(stat) => {
            collect_const_tree_symbols(&stat.init, interns, enqueue);
        }
        Body::Function(_) => {}
    }
}

/// Reachability expansion policy for post-O JIR-R functions.
#[derive(Clone, Copy)]
pub(crate) enum PostOFuncRefPolicy<'a> {
    /// Full post-O IR reachability (used by `flat_i64_array::compute_post_o_ir_live_set`).
    Full,
    /// SoA reachability skipping intercepted standard hooks and no-op `NativeString`/`NativeVec`
    /// drops (used by `soa_vec::discover::refine_live_for_soa`).
    Soa {
        heap: &'a HeapPlan,
        op_policy: InterceptedOpPolicy,
    },
}

fn enqueue_drop_glue_for_ty(
    types: &TypeTable,
    ty: TypeId,
    drop_glue_by_ty: &BTreeMap<TypeId, JsName>,
    enqueue: &mut impl FnMut(&str),
) {
    let peeled = types.peeled(ty);
    for lookup_ty in [ty, peeled] {
        if let Some(glue) = drop_glue_by_ty.get(&lookup_ty) {
            enqueue(glue.as_str());
        }
    }
}

fn enqueue_skipped_rc_drop_item_glues(
    item: Option<&LinkItem>,
    drop_glue_by_ty: &BTreeMap<TypeId, JsName>,
    enqueue: &mut impl FnMut(&str),
) {
    let Some(item) = item else {
        return;
    };
    let Some((pointee, slice_elem)) = native_rc_drop_item_elem_tys(item) else {
        return;
    };
    let Some(interns) = item.jir.interns() else {
        return;
    };
    enqueue_drop_glue_for_ty(&interns.types, pointee, drop_glue_by_ty, enqueue);
    if let Some(elem) = slice_elem {
        enqueue_drop_glue_for_ty(&interns.types, elem, drop_glue_by_ty, enqueue);
    }
}

/// Expands outgoing symbol references from a post-O JIR-R function body using reachable blocks,
/// resolving unsize vtables via [`collect_unsize_vtables_with`] and falling back to `item.refs`
/// whenever host ops or unresolved closure coercions appear.
pub(crate) fn expand_post_o_func_refs(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    vtables: &BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &JsName>,
    policy: PostOFuncRefPolicy<'_>,
    enqueue: &mut impl FnMut(&str),
) {
    expand_post_o_func_refs_with_drop_glues(item, func, interns, vtables, policy, None, enqueue);
}

fn expand_post_o_func_refs_with_drop_glues(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    vtables: &BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &JsName>,
    policy: PostOFuncRefPolicy<'_>,
    drop_glue_by_ty: Option<&BTreeMap<TypeId, JsName>>,
    enqueue: &mut impl FnMut(&str),
) {
    let mut fallback_to_item_refs = false;
    let mut assert_lang_fns: BTreeSet<&'static str> = BTreeSet::new();

    for block_id in reachable_blocks(func, &interns.types) {
        let Some(block) = func.blocks.get(block_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    if let (
                        PostOFuncRefPolicy::Soa { op_policy, .. },
                        CallSemantic::Standard(std_op),
                    ) = (policy, semantic)
                    {
                        // Do not drop per-type `NativeRc*`/`NativeVec*` hook edges here:
                        // `collect_post_o_live_set` checks `heap.skips_hook(target)` per type and
                        // redirects skipped `NativeRcDrop`/`NativeRcDecStrong` hooks to their
                        // payload drop glues (matching `FilterReprPolicy`).
                        if !std_op.is_native_rc_or_weak()
                            && !crate::analysis::ptr_world::is_vec_op_for_heap(*std_op)
                            && op_policy.skips_hook_in_reachability(*std_op)
                        {
                            continue;
                        }
                    }
                    if let CallSemantic::Host(payload) = semantic {
                        fallback_to_item_refs = true;
                        for (_, helper) in payload.helpers() {
                            if let Some(s) = interns.str(helper.link_name) {
                                enqueue(s);
                            }
                        }
                    }
                    match callee {
                        RCallee::Direct { link_name, .. } => {
                            if let Some(s) = interns.str(*link_name) {
                                enqueue(s);
                            }
                        }
                        RCallee::Foreign { symbol, .. } => {
                            if let Some(s) = interns.str(*symbol) {
                                enqueue(s);
                            }
                        }
                        RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Runtime { .. }
                        | RCallee::Nop => {}
                    }
                }
                OpKind::Intrinsic {
                    name,
                    fallback,
                    args,
                    ..
                } => {
                    let intr_name = interns.str(*name);
                    if intr_name == Some("const_eval_select") {
                        if let Some(&rt_arg) = args.get(2) {
                            if let Some(ty) = func.ty(rt_arg) {
                                if let Some(TypeKind::FnDef {
                                    instance: Some(d), ..
                                }) = value::kind(&interns.types, interns.types.peeled(ty))
                                {
                                    if let Some(s) = interns.str(d.link_name) {
                                        enqueue(s);
                                    }
                                }
                            }
                        }
                    }
                    let skip_fallback = match policy {
                        PostOFuncRefPolicy::Full => {
                            intr_name.is_some_and(intrinsic_never_uses_fallback)
                        }
                        PostOFuncRefPolicy::Soa { .. } => {
                            intr_name == Some("typed_swap_nonoverlapping")
                        }
                    };
                    if !skip_fallback {
                        if let Some(d) = fallback {
                            if let Some(s) = interns.str(d.link_name) {
                                enqueue(s);
                            }
                        }
                    }
                }
                OpKind::Host { payload, .. } => {
                    fallback_to_item_refs = true;
                    for (_, helper) in payload.helpers() {
                        if let Some(s) = interns.str(helper.link_name) {
                            enqueue(s);
                        }
                    }
                }
                OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Direct(target),
                } => {
                    if let PostOFuncRefPolicy::Soa { heap, .. } = policy {
                        if heap.native_string_enabled()
                            && drop_targets_native_string(func, &interns.types, root, path)
                        {
                            continue;
                        }
                        if drop_targets_noop_native_vec_for_heap(
                            func,
                            &interns.types,
                            interns,
                            root,
                            path,
                            heap,
                        ) {
                            continue;
                        }
                    }
                    if let Some(s) = interns.str(target.link_name) {
                        enqueue(s);
                    }
                }
                OpKind::Const(tree) => {
                    collect_const_tree_symbols(tree, interns, enqueue);
                }
                OpKind::VtableEq { vtable, .. } => {
                    if let Some(s) = interns.str(*vtable) {
                        enqueue(s);
                    }
                }
                OpKind::NativeRc(rc) => {
                    if !rc.meta.drop_is_noop
                        && matches!(
                            rc.action,
                            NativeRcAction::Drop { .. } | NativeRcAction::DecStrong { .. }
                        )
                    {
                        if let Some(dg) = drop_glue_by_ty {
                            enqueue_drop_glue_for_ty(
                                &interns.types,
                                rc.meta.pointee_ty,
                                dg,
                                enqueue,
                            );
                            if let NativeRcPointeeShape::Slice { elem_ty } = rc.meta.pointee {
                                enqueue_drop_glue_for_ty(&interns.types, elem_ty, dg, enqueue);
                            }
                        }
                    }
                    if rc.effects().calls_unknown() {
                        fallback_to_item_refs = true;
                    }
                }
                OpKind::NativeVec(nv) if nv.effects().calls_unknown() => {
                    fallback_to_item_refs = true;
                }
                OpKind::SoaVec(soa) if soa.effects().calls_unknown() => {
                    fallback_to_item_refs = true;
                }
                OpKind::Cast { kind, from, to, .. } => {
                    match value::kind(&interns.types, interns.types.peeled(*from)) {
                        Some(TypeKind::FnDef {
                            instance: Some(d), ..
                        }) => {
                            if let Some(s) = interns.str(d.link_name) {
                                enqueue(s);
                            }
                        }
                        Some(TypeKind::Closure {
                            fn_pointer_shim: Some(shim),
                            ..
                        }) => {
                            if let Some(s) = interns.str(shim.link_name) {
                                enqueue(s);
                            }
                        }
                        Some(TypeKind::Closure {
                            fn_pointer_shim: None,
                            ..
                        }) => {
                            fallback_to_item_refs = true;
                        }
                        _ => {}
                    }
                    if *kind == CastKind::PointerCoercion {
                        let mut unsize_vtables = BTreeSet::new();
                        collect_unsize_vtables_with(
                            &interns.types,
                            *from,
                            *to,
                            &mut |concrete, principal| {
                                vtables.get(&(concrete, principal)).map(|n| n.as_str())
                            },
                            &mut unsize_vtables,
                            0,
                        );
                        for vname in unsize_vtables {
                            enqueue(vname);
                        }
                    }
                }
                OpKind::Assert { msg, .. } => {
                    assert_lang_fns.insert(crate::lower::js::emit::panic_function(msg));
                }
                _ => {}
            }
        }
    }

    if fallback_to_item_refs {
        for r in &item.refs {
            enqueue(r.as_str());
        }
    } else if !assert_lang_fns.is_empty() {
        let deps = item.jir.summary().into_iter().flat_map(|s| s.deps.iter());
        for dep in deps.chain(item.refs.iter()) {
            if assert_lang_fns
                .iter()
                .any(|&lang_fn| crate::lower::js::emit::names_lang_fn(dep.as_str(), lang_fn))
            {
                enqueue(dep.as_str());
            }
        }
    }
}

/// Outgoing edges extracted from a pre-committed replacement body during post-O reachability BFS.
pub(crate) enum ReprBodyEdges {
    /// Inert stub executing zero reads/writes; contributes no outgoing edges.
    Inert,
    /// Explicit identifier references parsed from the JS AST replacement body.
    Idents(BTreeSet<String>),
    /// Opaque replacement body; fall back to `expand_non_fn_or_fallback_refs`.
    Fallback,
}

/// Computes the deterministic post-O live item set reachable from program roots using current
/// post-O JIR-R [`Func`] edges and `policy`, falling back to `base_live` when no live roots exist.
pub(crate) fn collect_post_o_live_set<F: Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    base_live: &BTreeSet<JsName>,
    opts: &Opts,
    policy: PostOFuncRefPolicy<'_>,
    repr_edges: impl Fn(&V) -> ReprBodyEdges,
) -> BTreeSet<JsName> {
    let skip_heap_hook = |name: &JsName| -> bool {
        matches!(policy, PostOFuncRefPolicy::Soa { heap, .. } if heap.skips_hook(table.get(name)))
    };

    let seeds: Vec<JsName> = reach::root_seeds(table, opts.roots(), true)
        .into_iter()
        .filter(|name| base_live.contains(name) && !skip_heap_hook(name))
        .collect();
    if seeds.is_empty() {
        return base_live.clone();
    }

    let drop_glue_by_ty =
        matches!(policy, PostOFuncRefPolicy::Soa { .. }).then(|| build_drop_glue_map(table));
    let vtables = build_vtable_ref_map(table);
    let mut visited: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<JsName> = VecDeque::new();
    for seed in seeds {
        if visited.insert(seed.clone()) {
            queue.push_back(seed);
        }
    }

    while let Some(name) = queue.pop_front() {
        let mut enqueue_str = |sym: &str| {
            let Some(live_name) = base_live.get(sym) else {
                return;
            };
            if skip_heap_hook(live_name) {
                if let Some(dg) = drop_glue_by_ty.as_ref() {
                    enqueue_skipped_rc_drop_item_glues(table.get(live_name), dg, &mut |glue| {
                        if let Some(glue_live) = base_live.get(glue) {
                            if !skip_heap_hook(glue_live) && visited.insert(glue_live.clone()) {
                                queue.push_back(glue_live.clone());
                            }
                        }
                    });
                }
                return;
            }
            if visited.insert(live_name.clone()) {
                queue.push_back(live_name.clone());
            }
        };

        if let Some(repr_body) = repr_bodies.get(&name) {
            match repr_edges(repr_body) {
                ReprBodyEdges::Inert => {}
                ReprBodyEdges::Idents(idents) => {
                    for ident in idents {
                        enqueue_str(ident.as_str());
                    }
                }
                ReprBodyEdges::Fallback => {
                    if let Some(item) = table.get(&name) {
                        expand_non_fn_or_fallback_refs(item, &mut enqueue_str);
                    }
                }
            }
            continue;
        }
        let Some(item) = table.get(&name) else {
            continue;
        };
        if let PostOFuncRefPolicy::Soa { heap, op_policy } = policy {
            let skip_self = reach::item_standard_op(item).is_some_and(|op| {
                if op.is_native_rc_or_weak() || crate::analysis::ptr_world::is_vec_op_for_heap(op) {
                    heap.skips_hook(Some(item))
                } else {
                    op_policy.skips_hook_in_reachability(op)
                }
            }) || heap.skips_hook(Some(item));
            if skip_self {
                if let Some(dg) = drop_glue_by_ty.as_ref() {
                    enqueue_skipped_rc_drop_item_glues(Some(item), dg, &mut enqueue_str);
                }
                continue;
            }
        }
        if item.kind == ItemKind::Fn && !is_replaced_boundary_stub(item) {
            if let (Some(Ok(func)), Some(interns)) = (funcs.get(&name), item.jir.interns()) {
                expand_post_o_func_refs_with_drop_glues(
                    item,
                    func.borrow(),
                    interns,
                    &vtables,
                    policy,
                    drop_glue_by_ty.as_ref(),
                    &mut enqueue_str,
                );
                continue;
            }
        }
        expand_non_fn_or_fallback_refs(item, &mut enqueue_str);
    }

    visited
}
