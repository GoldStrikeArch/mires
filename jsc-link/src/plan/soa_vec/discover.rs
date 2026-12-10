//! Candidate discovery, nested flat-aggregate extraction, and SoA layout assignment.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::num::NonZeroU64;

use rcgjs_object::index_vec::IndexVec;

use crate::analysis::heap::{global_vec_elem_ty, is_direct_global_vec_ty, HeapPlan};
use crate::analysis::reach::{self, InterceptedOpPolicy};
use crate::analysis::type_escape::{
    audit_post_ssa_boundaries, descriptor_escape_flags, for_each_child_type,
    is_root_or_js_boundary_item, transparent_step, visit_reachable_types, ChildTypeMode,
    InternsKey, PostSsaBoundaryAudit, TypeCycleGuard, TypeEscapeFlags,
};
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, Op, OpKind, Proj, Root, ValueId};
use crate::jir::semantic::{Body, BodySemantic, ConstTree, GlobalReference, StandardOperation};
use crate::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldKey, FloatWidth, IntWidth, IteratorIdentity, NominalAbi,
    RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::names::NamePool;
use crate::plan::pod_flat::PodFlatPlan;

use super::audit::{audit_const_tree_with, ConstTreeAuditCx, SoaFuncAuditor};
use super::{
    soa_debug, CandidateSet, CandidateShape, SoaAggregate, SoaAggregateKind, SoaChild,
    SoaChildKind, SoaColIdx, SoaField, SoaFieldKey, SoaFields, SoaLayout, SoaPlan, SoaScalar,
    MAX_SOA_DEPTH, MAX_SOA_FIELDS, MIN_SOA_FIELDS,
};

/// Visits every [`TypeId`] referenced directly by `func` (matching `func_referenced_types`)
/// without allocating a per-function set.
pub(super) fn for_each_func_referenced_type(func: &Func, mut f: impl FnMut(TypeId)) {
    for &arg in &func.sig.arguments {
        f(arg);
    }
    f(func.sig.result);
    for v in &func.values {
        f(v.ty);
    }
    for c in &func.cells {
        f(c.ty);
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate { ty, .. } => f(*ty),
                OpKind::Cast { from, to, .. } => {
                    f(*from);
                    f(*to);
                }
                OpKind::Intrinsic { types, .. } => {
                    for &ty in types {
                        f(ty);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Phase 1: discover every structurally eligible `T` appearing as `Vec<T, Global>` in an
/// effective-live JIR function.
pub(super) fn discover_candidates<F: std::borrow::Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    effective_live: &BTreeSet<JsName>,
    heap: &HeapPlan,
) -> CandidateSet {
    discover_candidates_with_pod_flat(table, funcs, repr_bodies, effective_live, heap, None)
}

/// Phase 1 with optional [`PodFlatPlan`] exclusions so `PodFlat` element types stay packed byte
/// arrays instead of being split into SoA columns.
pub(super) fn discover_candidates_with_pod_flat<F: std::borrow::Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    effective_live: &BTreeSet<JsName>,
    heap: &HeapPlan,
    pod_flat: Option<&PodFlatPlan>,
) -> CandidateSet {
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str);
    let debug = soa_debug();
    let mut state = CandidateSet::default();
    let mut universe_vecs: HashMap<InternsKey, HashMap<TypeId, TypeId>> = HashMap::new();
    let mut checked_in_universe: HashSet<(InternsKey, TypeId)> = HashSet::new();

    for name in effective_live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if repr_bodies.contains_key(name) || item.kind != ItemKind::Fn {
            continue;
        }
        let Some(Ok(func)) = funcs.get(name) else {
            continue;
        };
        let func: &Func = func.borrow();
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if reach::item_standard_op(item).is_some_and(|op| op_policy.is_intercepted_native_vec(op)) {
            continue;
        }
        let types = &interns.types;
        let key = InternsKey::of(interns);
        let vec_map = universe_vecs.entry(key).or_insert_with(|| {
            let mut map = HashMap::new();
            for desc in types.descriptors() {
                if is_direct_global_vec_ty(types, desc.id) {
                    if let Some(raw_elem) = global_vec_elem_ty(types, desc.id) {
                        map.insert(desc.id, types.peeled(raw_elem));
                    }
                }
            }
            map
        });
        if vec_map.is_empty() {
            continue;
        }
        for_each_func_referenced_type(func, |ty| {
            let Some(&elem_ty) = vec_map.get(&ty) else {
                return;
            };
            if state.disqualified.contains(&elem_ty) || !checked_in_universe.insert((key, elem_ty))
            {
                return;
            }
            match extract_candidate_shape_with_pod_flat(types, interns, elem_ty, heap, pod_flat) {
                Some(shape) => {
                    if let Some(existing) = state.candidates.get(&elem_ty) {
                        if existing != &shape {
                            if debug {
                                eprintln!(
                                    "[soa] disqualify {:?} (shape mismatch in {})",
                                    elem_ty, name
                                );
                            }
                            state.disqualify(elem_ty);
                        }
                    } else {
                        if debug {
                            let fields_dbg: Vec<String> = shape
                                .fields
                                .iter()
                                .map(|f| format!("{}:{:?}", f.col_name, f.scalar))
                                .collect();
                            let ty_name = types
                                .get(elem_ty)
                                .and_then(|d| d.name)
                                .and_then(|s| interns.str(s))
                                .unwrap_or("<anon>");
                            eprintln!(
                                "[soa] candidate {} ({:?}) from {} ({} cols: [{}])",
                                ty_name,
                                elem_ty,
                                name,
                                shape.fields.len(),
                                fields_dbg.join(", ")
                            );
                        }
                        state.candidates.insert(elem_ty, shape);
                    }
                }
                None => state.disqualify(elem_ty),
            }
        });
    }

    state
}

fn audit_static_item(
    name: &JsName,
    item: &LinkItem,
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
    op_policy: InterceptedOpPolicy,
    debug: bool,
    state: &mut CandidateSet,
) {
    if is_root_or_js_boundary_item(item, opts) {
        return;
    }
    let (Some(static_body), Some(interns)) = (
        item.jir.body().and_then(Body::as_static),
        item.jir.interns(),
    ) else {
        return;
    };
    let types = &interns.types;
    let mut to_disqualify = BTreeSet::new();
    let res_ty = static_body.ty;
    if let Some(t) = is_soa_elem(types, res_ty, &state.candidates)
        .or_else(|| is_soa_slice(types, res_ty, &state.candidates))
        .or_else(|| is_soa_vec(types, res_ty, &state.candidates))
        .or_else(|| is_soa_elem_ptr(types, res_ty, &state.candidates))
        .or_else(|| is_soa_slice_ptr(types, res_ty, &state.candidates))
    {
        to_disqualify.insert(t);
    } else {
        audit_const_tree_with(
            ConstTreeAuditCx {
                table,
                types,
                interns,
                candidates: &state.candidates,
                op_policy,
                touching_types: None,
            },
            &static_body.init,
            res_ty,
            1,
            &mut to_disqualify,
        );
    }
    for t in to_disqualify {
        if debug {
            eprintln!("[soa] disqualify {:?} (static init in {})", t, name);
        }
        state.disqualify(t);
    }
}

/// Checks cross-crate shape consistency once per unique `Interns` universe rather than once per
/// function, preserving exact determinism via `effective_live` universe discovery order.
fn check_universe_shape_consistency(
    universes: &[(&Interns, &JsName)],
    heap: &HeapPlan,
    pod_flat: Option<&PodFlatPlan>,
    debug: bool,
    state: &mut CandidateSet,
) {
    for &(interns, sample_name) in universes {
        let types = &interns.types;
        let mismatch: Vec<TypeId> = state
            .candidates
            .iter()
            .filter_map(|(&elem_ty, expected)| {
                types.get(elem_ty)?;
                let got =
                    extract_candidate_shape_with_pod_flat(types, interns, elem_ty, heap, pod_flat);
                (got.as_ref() != Some(expected)).then_some(elem_ty)
            })
            .collect();
        for ty in mismatch {
            if debug {
                eprintln!(
                    "[soa] disqualify {:?} (cross-crate shape mismatch in {})",
                    ty, sample_name
                );
            }
            state.disqualify(ty);
        }
        if state.candidates.is_empty() {
            return;
        }
    }
}

/// Precomputes the set of every [`TypeId`] in `interns.types` that transitively mentions any
/// candidate in `candidates` (under `ChildTypeMode::Full`, a strict superset of every structural,
/// pointer, slice, ADT-arg, and signature walk performed by [`SoaFuncAuditor`]).
fn compute_candidate_mentioning_types(
    interns: &Interns,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> HashSet<TypeId> {
    let descs = interns.types.descriptors();
    let mut reverse_edges: HashMap<TypeId, Vec<TypeId>> = HashMap::with_capacity(descs.len());
    let mut queue: Vec<TypeId> = Vec::with_capacity(candidates.len() * 4);
    let mut touching: HashSet<TypeId> = HashSet::with_capacity(candidates.len() * 4);

    for &cand in candidates.keys() {
        if touching.insert(cand) {
            queue.push(cand);
        }
    }
    for desc in descs {
        let id = desc.id;
        if candidates.contains_key(&desc.js.peeled) && touching.insert(id) {
            queue.push(id);
        }
        for_each_child_type(desc, Some(interns), ChildTypeMode::Full, |child| {
            reverse_edges.entry(child).or_default().push(id);
        });
    }
    while let Some(cur) = queue.pop() {
        if let Some(parents) = reverse_edges.get(&cur) {
            for &parent in parents {
                if touching.insert(parent) {
                    queue.push(parent);
                }
            }
        }
    }
    touching
}

/// Iterative check for whether `tree` contains any `ConstTree::Global(Function)` reference, which
/// `audit_const_tree_with` inspects via the global item table independently of the const's type.
fn const_tree_has_fn_global(tree: &ConstTree) -> bool {
    let mut stack = vec![tree];
    while let Some(cur) = stack.pop() {
        match cur {
            ConstTree::Global {
                target: GlobalReference::Function(_),
                ..
            } => return true,
            ConstTree::Aggregate(subs)
            | ConstTree::ConstSlot { elements: subs, .. }
            | ConstTree::Variant { fields: subs, .. }
            | ConstTree::Slice(subs) => {
                stack.extend(subs.iter());
            }
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::Global {
                target: GlobalReference::Static(_) | GlobalReference::Type(_),
                ..
            }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::Dyn { .. } => {}
        }
    }
    false
}

/// Sound O(values + cells + ops) pre-filter returning `false` only when `func` references zero
/// candidate-mentioning types and zero function-pointer constants, proving [`SoaFuncAuditor`]
/// cannot disqualify any candidate.
fn func_may_touch_soa_candidates(func: &Func, touching_types: &HashSet<TypeId>) -> bool {
    if func
        .sig
        .arguments
        .iter()
        .any(|t| touching_types.contains(t))
        || touching_types.contains(&func.sig.result)
        || func.values.iter().any(|v| touching_types.contains(&v.ty))
        || func.cells.iter().any(|c| touching_types.contains(&c.ty))
    {
        return true;
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate { ty, .. } if touching_types.contains(ty) => return true,
                OpKind::Cast { from, to, .. }
                    if touching_types.contains(from) || touching_types.contains(to) =>
                {
                    return true;
                }
                OpKind::Intrinsic { types, .. }
                    if types.iter().any(|t| touching_types.contains(t)) =>
                {
                    return true;
                }
                OpKind::BorrowView { path, .. }
                | OpKind::RawView { path, .. }
                | OpKind::Drop { path, .. }
                    if path.iter().any(
                        |p| matches!(p, Proj::Field { ty, .. } if touching_types.contains(ty)),
                    ) =>
                {
                    return true;
                }
                OpKind::Const(tree) if const_tree_has_fn_global(tree) => return true,
                _ => {}
            }
        }
    }
    false
}

/// Phase 2: whole-program fail-closed audit across every effective-live item.
pub(super) fn audit_live_items<F: std::borrow::Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    effective_live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
    state: &mut CandidateSet,
) {
    audit_live_items_with_pod_flat(
        table,
        funcs,
        repr_bodies,
        effective_live,
        opts,
        heap,
        None,
        state,
    );
}

/// Phase 2 with optional [`PodFlatPlan`] exclusions threaded into cross-crate consistency checks.
#[expect(
    clippy::too_many_arguments,
    reason = "whole-program SoA audit threads link tables, live set, heap plan, and PodFlatPlan"
)]
pub(super) fn audit_live_items_with_pod_flat<F: std::borrow::Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    effective_live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
    pod_flat: Option<&PodFlatPlan>,
    state: &mut CandidateSet,
) {
    let debug = soa_debug();

    // 2a. Whole-program item-boundary audit via shared `TypeEscapeAudit` (exports, roots,
    //     imports, vtables, boundary statics, `repr_bodies`, declined functions, missing interns).
    let boundary_audit = match audit_post_ssa_boundaries(
        table,
        funcs,
        repr_bodies,
        effective_live,
        opts,
        |name, item| match item.kind {
            ItemKind::Fn => is_known_synthesized_fn(name),
            _ => is_known_synthesized_static(name, item),
        },
    ) {
        PostSsaBoundaryAudit::Complete(audit) => audit,
        PostSsaBoundaryAudit::OpaqueItem { item, reason } => {
            if debug {
                eprintln!("[soa] CLEAR ALL: {reason} ({item})");
            }
            state.candidates.clear();
            return;
        }
    };
    let boundary_flagged: Vec<TypeId> = state
        .candidates
        .keys()
        .copied()
        .filter(|&ty| boundary_audit.is_soa_boundary_disqualified(ty))
        .collect();
    for ty in boundary_flagged {
        if debug {
            eprintln!(
                "[soa] disqualify {:?} (boundary audit: {:?})",
                ty,
                boundary_audit.flags(ty)
            );
        }
        state.disqualify(ty);
    }
    if state.candidates.is_empty() {
        return;
    }

    // 2b. Audit internal `Static` initializers and collect eligible live functions + unique
    //     `Interns` universes in deterministic `effective_live` order.
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str);
    let mut universes: Vec<(&Interns, &JsName)> = Vec::new();
    let mut universe_idx: HashMap<InternsKey, usize> = HashMap::new();
    let mut slice_sort_fns: Vec<(&JsName, &Func, &TypeTable)> = Vec::new();
    let mut fn_items: Vec<(&JsName, &Func, &Interns, usize)> = Vec::new();

    for name in effective_live {
        if state.candidates.is_empty() {
            return;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        if repr_bodies.contains_key(name) {
            continue;
        }
        if item.kind == ItemKind::Static {
            audit_static_item(name, item, table, opts, op_policy, debug, state);
            continue;
        }
        if item.kind != ItemKind::Fn {
            continue;
        }
        let Some(Ok(func)) = funcs.get(name) else {
            continue;
        };
        let func: &Func = func.borrow();
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let u_idx = *universe_idx
            .entry(InternsKey::of(interns))
            .or_insert_with(|| {
                let idx = universes.len();
                universes.push((interns, name));
                idx
            });
        if let Some(BodySemantic::Standard(
            StandardOperation::SliceSort | StandardOperation::SliceSortCmp,
        )) = item.jir.body().and_then(Body::semantic)
        {
            slice_sort_fns.push((name, func, &interns.types));
        } else {
            fn_items.push((name, func, interns, u_idx));
        }
    }
    if state.candidates.is_empty() {
        return;
    }

    // 2c. Cross-crate shape consistency check once per unique `Interns` universe.
    check_universe_shape_consistency(&universes, heap, pod_flat, debug, state);
    if state.candidates.is_empty() {
        return;
    }

    // 2d. Disqualify any candidate mentioned in `SliceSort` / `SliceSortCmp` bodies.
    for (name, func, types) in slice_sort_fns {
        state.disqualify_func_mentions(name, func, types, "slice_sort_body");
        if state.candidates.is_empty() {
            return;
        }
    }

    // 2e. Precompute per-universe candidate-mentioning `TypeId` sets once per unique `Interns`,
    //     filter to functions that can actually reference a candidate, and audit them in parallel.
    let candidates_snap = &state.candidates;
    let universe_touching: Vec<HashSet<TypeId>> = if universes.len() >= 4 {
        crate::par::map(&universes, |&(interns, _)| {
            compute_candidate_mentioning_types(interns, candidates_snap)
        })
    } else {
        universes
            .iter()
            .map(|&(interns, _)| compute_candidate_mentioning_types(interns, candidates_snap))
            .collect()
    };

    let to_audit: Vec<(&JsName, &Func, &Interns, usize)> = fn_items
        .iter()
        .copied()
        .filter(|&(_, func, _, u_idx)| {
            func_may_touch_soa_candidates(func, &universe_touching[u_idx])
        })
        .collect();
    if to_audit.is_empty() {
        return;
    }

    // Only functions whose bodies are included in Phase 2 (`fn_items`) are eligible direct-call
    // targets, guaranteeing every admitted callee body is audited fail-closed.
    let direct_ok_fns: HashSet<&str> = fn_items.iter().map(|&(name, ..)| name.as_str()).collect();

    let audit_one = |&(name, func, interns, u_idx): &(&JsName, &Func, &Interns, usize)| {
        SoaFuncAuditor {
            fn_name: name,
            func,
            types: &interns.types,
            interns,
            table,
            direct_ok_fns: &direct_ok_fns,
            op_policy,
            candidates: candidates_snap,
            touching_types: &universe_touching[u_idx],
        }
        .audit()
    };

    let per_fn_disqualified: Vec<BTreeSet<TypeId>> = if to_audit.len() > 16 {
        crate::par::map(&to_audit, audit_one)
    } else {
        to_audit.iter().map(audit_one).collect()
    };

    for disqualified in per_fn_disqualified {
        for ty in disqualified {
            state.disqualify(ty);
        }
    }
}

/// Phase 3: allocate collision-free helper names via [`NamePool`] and build [`SoaPlan`].
pub(super) fn assign_soa_layouts(
    table: &BTreeMap<JsName, LinkItem>,
    candidates: BTreeMap<TypeId, CandidateShape>,
) -> SoaPlan {
    if soa_debug() {
        for (ty, shape) in &candidates {
            let fields_dbg: Vec<String> = shape
                .fields
                .iter()
                .map(|f| format!("{}:{:?}", f.col_name, f.scalar))
                .collect();
            eprintln!("[soa] SELECTED {:?}: [{}]", ty, fields_dbg.join(", "));
        }
    }

    let prefix = NamePool::from_table(table).alloc_unused_prefix("$__mires_soa_");
    let mut layouts = BTreeMap::new();
    for (idx, (elem_ty, shape)) in candidates.into_iter().enumerate() {
        let id = idx as u32;
        let elem_bytes = shape.elem_size.get();
        let min_cap: u64 = if elem_bytes == 1 {
            8
        } else if elem_bytes <= 1024 {
            4
        } else {
            1
        };
        let max_elems: u64 = 2_147_483_647u64 / elem_bytes;
        let layout = SoaLayout {
            elem_ty,
            root: shape.root,
            fields: SoaFields::from(shape.fields),
            elem_size: shape.elem_size,
            min_cap,
            max_elems,
            id,
            empty_name: JsName::new(format!("{prefix}e{id}")),
            alloc_name: JsName::new(format!("{prefix}alloc_{id}")),
            zeroed_name: JsName::new(format!("{prefix}zeroed_{id}")),
            grow_name: JsName::new(format!("{prefix}grow_{id}")),
            reserve_name: JsName::new(format!("{prefix}res_{id}")),
            try_reserve_name: JsName::new(format!("{prefix}try_res_{id}")),
            shrink_name: JsName::new(format!("{prefix}shrink_{id}")),
            copy_name: JsName::new(format!("{prefix}copy_{id}")),
        };
        layouts.insert(elem_ty, layout);
    }

    SoaPlan::new(layouts)
}

pub(super) fn is_known_synthesized_fn(name: &str) -> bool {
    crate::lower::js::i64_pair::HELPER_NAMES.contains(&name)
}

pub(super) fn is_known_synthesized_static(name: &str, item: &LinkItem) -> bool {
    crate::lower::js::i64_pair::HELPER_NAMES.contains(&name)
        || (item.jir.summary().is_none() && item.jir.interns().is_none())
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy wrapper preserved for SoA unit tests without PodFlatPlan"
    )
)]
pub(super) fn extract_candidate_shape(
    types: &TypeTable,
    interns: &Interns,
    elem_ty: TypeId,
    heap: &HeapPlan,
) -> Option<CandidateShape> {
    extract_candidate_shape_with_pod_flat(types, interns, elem_ty, heap, None)
}

pub(super) fn extract_candidate_shape_with_pod_flat(
    types: &TypeTable,
    interns: &Interns,
    elem_ty: TypeId,
    heap: &HeapPlan,
    pod_flat: Option<&PodFlatPlan>,
) -> Option<CandidateShape> {
    if pod_flat.is_some_and(|pf| pf.contains(types, elem_ty)) {
        return None;
    }
    let desc = types.get(elem_ty)?;
    let elem_size = NonZeroU64::new(desc.layout.size()?)?;

    let mut fields: IndexVec<SoaColIdx, SoaField> = IndexVec::new();
    let mut path = Vec::new();
    let mut visiting = BTreeSet::new();
    let root = extract_aggregate(
        types,
        interns,
        elem_ty,
        0,
        heap,
        pod_flat,
        &mut fields,
        &mut path,
        &mut visiting,
    )?;

    if !(MIN_SOA_FIELDS..=MAX_SOA_FIELDS).contains(&fields.len()) {
        return None;
    }

    Some(CandidateShape {
        elem_ty,
        root,
        fields,
        elem_size,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive aggregate flattener threads path, columns, cycle guard, and PodFlatPlan"
)]
pub(super) fn extract_aggregate(
    types: &TypeTable,
    interns: &Interns,
    agg_ty: TypeId,
    depth: usize,
    heap: &HeapPlan,
    pod_flat: Option<&PodFlatPlan>,
    cols: &mut IndexVec<SoaColIdx, SoaField>,
    path: &mut Vec<u32>,
    visiting: &mut BTreeSet<TypeId>,
) -> Option<SoaAggregate> {
    if depth >= MAX_SOA_DEPTH
        || pod_flat.is_some_and(|pf| pf.contains(types, agg_ty))
        || !visiting.insert(agg_ty)
    {
        return None;
    }
    let desc = types.get(agg_ty)?;
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.layout.has_own_drop()
        || !desc.js.is_indirect
        || desc.js.unsized_tail.is_some()
        || desc.js.transparent.is_some()
        || desc.js.crosses_transparent_union
        || desc.candidate().is_special_repr()
        || desc.iterator() != IteratorIdentity::None
        || desc.boundary_kind() != BoundaryKind::None
        || desc.abi() != NominalAbi::Rust
        || !descriptor_escape_flags(desc, interns).is_empty()
    {
        visiting.remove(&agg_ty);
        return None;
    }

    let (agg_kind, raw_fields) = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => (SoaAggregateKind::Struct, fields.as_slice()),
        TypeKind::Tuple(elems) => (
            SoaAggregateKind::Tuple {
                total_fields: elems.len(),
            },
            desc.js.fields.as_slice(),
        ),
        _ => {
            visiting.remove(&agg_ty);
            return None;
        }
    };

    if let SoaAggregateKind::Tuple { total_fields } = agg_kind {
        if raw_fields.len() != total_fields {
            visiting.remove(&agg_ty);
            return None;
        }
    }

    let mut children = Vec::new();
    let mut field_to_child = BTreeMap::new();
    for (fi, field) in raw_fields.iter().enumerate() {
        if types.is_zst(field.ty) {
            continue;
        }
        let key = match agg_kind {
            SoaAggregateKind::Tuple { .. } => SoaFieldKey::TuplePos(fi as u32),
            SoaAggregateKind::Struct => {
                let key_name = match field.key {
                    FieldKey::Name(id) => interns.str(id)?.to_owned(),
                    FieldKey::Index(i) => format!("_{i}"),
                    FieldKey::Transparent => {
                        visiting.remove(&agg_ty);
                        return None;
                    }
                };
                SoaFieldKey::StructProp(key_name)
            }
        };
        path.push(fi as u32);
        let child_kind = if let Some(scalar) =
            classify_raw_scalar(types, interns, field.ty, agg_ty, fi as u32, heap)
        {
            if cols.len() >= MAX_SOA_FIELDS {
                path.pop();
                visiting.remove(&agg_ty);
                return None;
            }
            let non_zero_zeroed =
                match value::zero_value_for_heap(types, interns, field.ty, false, false) {
                    Some(mires_jsast::jsast::Expr::Num(n)) if n != 0.0 && n.is_finite() => {
                        Some(n as i64)
                    }
                    _ => None,
                };
            let next_col = cols.next_idx();
            let col_idx = cols.push(SoaField {
                field_path: path.clone(),
                col_name: format!("f{}", next_col.as_u32()),
                ty: field.ty,
                scalar,
                non_zero_zeroed,
            });
            SoaChildKind::Leaf { col_idx }
        } else if depth + 1 < MAX_SOA_DEPTH {
            let Some(sub) = extract_aggregate(
                types,
                interns,
                field.ty,
                depth + 1,
                heap,
                pod_flat,
                cols,
                path,
                visiting,
            ) else {
                path.pop();
                visiting.remove(&agg_ty);
                return None;
            };
            SoaChildKind::Nested(Box::new(sub))
        } else {
            path.pop();
            visiting.remove(&agg_ty);
            return None;
        };
        path.pop();
        let child_idx = children.len();
        field_to_child.insert(fi as u32, child_idx);
        children.push(SoaChild {
            field_idx: fi as u32,
            key,
            ty: field.ty,
            kind: child_kind,
        });
    }

    visiting.remove(&agg_ty);
    if children.is_empty() {
        return None;
    }

    Some(SoaAggregate {
        ty: agg_ty,
        kind: agg_kind,
        children,
        field_to_child,
    })
}

pub(super) fn classify_raw_scalar(
    types: &TypeTable,
    interns: &Interns,
    field_ty: TypeId,
    owner_struct_ty: TypeId,
    field_idx: u32,
    heap: &HeapPlan,
) -> Option<SoaScalar> {
    let mut cur = field_ty;
    let mut leaf = None;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(cur) {
        let desc = types.get(cur)?;
        if !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.layout.needs_drop()
            || desc.layout.has_own_drop()
            || desc.js.crosses_transparent_union
            || desc.boundary_kind() != BoundaryKind::None
            || desc.candidate().is_special_repr()
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                }
            )
            || descriptor_escape_flags(desc, interns)
                .intersects(TypeEscapeFlags::HOST_BOUNDARY | TypeEscapeFlags::UNSAFE_CELL)
        {
            return None;
        }
        if let Some(next) = transparent_step(desc) {
            cur = next;
            continue;
        }
        if desc.js.transparent.is_some() || matches!(desc.kind, TypeKind::Pattern(_)) {
            return None;
        }
        leaf = Some(desc);
        break;
    }
    let desc = leaf?;
    match (&desc.kind, types.enum_repr(desc.id)) {
        (TypeKind::Float(FloatWidth::F64), _) => Some(SoaScalar::F64),
        (TypeKind::Float(FloatWidth::F32), _) => Some(SoaScalar::F32),
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            _,
        ) => Some(SoaScalar::I32),
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            _,
        ) => {
            if heap.smi_u32_fields.contains(&(owner_struct_ty, field_idx)) {
                Some(SoaScalar::SmiU32)
            } else {
                Some(SoaScalar::U32)
            }
        }
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W16,
            },
            _,
        ) => Some(SoaScalar::I16),
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            _,
        ) => Some(SoaScalar::U16),
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            },
            _,
        ) => Some(SoaScalar::I8),
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            _,
        ) => Some(SoaScalar::U8),
        (TypeKind::Bool, _) => Some(SoaScalar::Bool),
        (TypeKind::Char, _) => Some(SoaScalar::U32),
        (
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            },
            Some(EnumRepr::Number { width, signed }),
        ) => match (width, signed) {
            (IntWidth::W8, false) => Some(SoaScalar::U8),
            (IntWidth::W8, true) => Some(SoaScalar::I8),
            (IntWidth::W16, false) => Some(SoaScalar::U16),
            (IntWidth::W16, true) => Some(SoaScalar::I16),
            (IntWidth::W32, false) => Some(SoaScalar::U32),
            (IntWidth::W32, true) => Some(SoaScalar::I32),
            _ => None,
        },
        (
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            },
            Some(EnumRepr::IntTag { fieldless: true }),
        ) => match desc.layout.size() {
            Some(1) if variants.len() <= u8::MAX as usize + 1 => Some(SoaScalar::U8),
            Some(2) if variants.len() <= u16::MAX as usize + 1 => Some(SoaScalar::U16),
            Some(4) if variants.len() <= u32::MAX as usize => Some(SoaScalar::U32),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn is_soa_elem(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let p = types.peeled(ty);
    candidates.contains_key(&p).then_some(p)
}

pub(super) fn is_soa_vec(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    if !is_direct_global_vec_ty(types, ty) {
        return None;
    }
    let elem = global_vec_elem_ty(types, ty)?;
    is_soa_elem(types, elem, candidates)
}

pub(super) fn is_soa_slice(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    match value::kind(types, types.peeled(ty)) {
        Some(TypeKind::Slice(elem)) => is_soa_elem(types, *elem, candidates),
        _ => None,
    }
}

pub(super) fn is_soa_elem_ptr(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let pointee = value::pointee_of(types, ty)?;
    is_soa_elem(types, pointee, candidates)
}

pub(super) fn is_soa_slice_ptr(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let pointee = value::pointee_of(types, ty)?;
    is_soa_slice(types, pointee, candidates)
}

/// Collects every candidate `T` reachable anywhere in `ty` (by value, pointer, slice, or container).
pub(super) fn collect_any_soa_mentions(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
    out: &mut BTreeSet<TypeId>,
) {
    types.visit_types(
        ty,
        rcgjs_object::jir::types::TypeWalk::WithAdtArgs,
        &mut |current| {
            let peeled = types.peeled(current);
            if candidates.contains_key(&peeled) {
                out.insert(peeled);
            }
        },
    );
}

/// Collects every candidate `T` appearing in `ty` through an SoA-represented form (`Vec<T>`,
/// `[T]`, `&T`, `&mut T`, `*const T`, `*mut T`), excluding standalone by-value `T`.
pub(super) fn collect_soa_container_or_ptr_mentions(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
    out: &mut BTreeSet<TypeId>,
) {
    let mut visited = BTreeSet::new();
    visit_reachable_types(
        [ty],
        |cur| types.get(cur),
        None,
        ChildTypeMode::Structural,
        &mut visited,
        |cur, desc| {
            if let Some(t) = is_soa_vec(types, cur, candidates)
                .or_else(|| is_soa_slice(types, cur, candidates))
                .or_else(|| is_soa_elem_ptr(types, cur, candidates))
                .or_else(|| is_soa_slice_ptr(types, cur, candidates))
            {
                out.insert(t);
                return false;
            }
            if let Some(desc) = desc {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if desc.candidate() == RepresentationCandidate::Vec
                        || desc.candidate() == RepresentationCandidate::Box
                    {
                        if let Some(&first) = args.first() {
                            collect_any_soa_mentions(types, first, candidates, out);
                        }
                    }
                }
            }
            true
        },
    );
}

/// Resolves the `Vec<T, Global>` type targeted by a `StandardOperation` call.
pub(super) fn call_vec_ty(
    func: &Func,
    types: &TypeTable,
    op: &Op,
    operation: StandardOperation,
    args: &[ValueId],
) -> Option<TypeId> {
    match operation {
        StandardOperation::NativeVecNew
        | StandardOperation::NativeVecWithCapacity
        | StandardOperation::NativeVecFromElemZeroed
        | StandardOperation::NativeVecFromArray
        | StandardOperation::NativeVecFromRawParts => {
            let res = op.result?;
            Some(func.values.get(res)?.ty)
        }
        StandardOperation::NativeVecIntoBoxedSlice => {
            let &v0 = args.first()?;
            Some(func.values.get(v0)?.ty)
        }
        _ => {
            let &v0 = args.first()?;
            let arg_ty = func.values.get(v0)?.ty;
            value::pointee_of(types, arg_ty)
        }
    }
}

pub(super) fn place_final_ty(
    func: &Func,
    types: &TypeTable,
    root: Root,
    path: &[Proj],
) -> Option<TypeId> {
    let mut cur = func.root_ty(root)?;
    for step in path {
        match step {
            Proj::Deref => cur = value::pointee_of(types, cur)?,
            Proj::Field { ty, .. } => cur = *ty,
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                cur = match value::kind(types, types.peeled(cur)) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
            Proj::Subslice { .. } | Proj::Downcast { .. } => {}
        }
    }
    Some(cur)
}
