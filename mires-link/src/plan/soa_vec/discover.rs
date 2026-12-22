//! Candidate discovery, nested flat-aggregate extraction, and SoA layout assignment.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::num::NonZeroU64;

use mires_object::index_vec::IndexVec;

use crate::analysis::byte_views::build_vtable_ref_map;
use crate::analysis::heap::{global_vec_elem_ty, is_direct_global_vec_ty, HeapPlan};
use crate::analysis::reach::{self, InterceptedOpPolicy};
use crate::analysis::type_escape::{
    audit_post_ssa_boundaries_with_repr, body_mentioned_types, descriptor_escape_flags,
    for_each_child_type, is_root_or_js_boundary_item, transparent_step, visit_reachable_types,
    ChildTypeMode, PostSsaBoundaryAudit, TypeCycleGuard, TypeEscapeFlags,
};
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{Func, Op, OpKind, Proj, RCallee, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, ConstTree, DropGlue, GlobalReference,
    StandardOperation, VtableMethod,
};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, FloatWidth, IntWidth,
    IteratorIdentity, NominalAbi, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::flat_common::{
    collect_post_o_live_set, expand_non_fn_or_fallback_refs, expand_post_o_func_refs,
    is_synthesized_opaque, PostOFuncRefPolicy, ReprBodyEdges,
};
use crate::plan::names::NamePool;
use crate::plan::pod_flat::PodFlatPlan;
use crate::ptr_key::InternsKey;

use super::audit::{audit_const_tree_with, ConstTreeAuditCx, SoaFuncAuditor};
use super::profitability::filter_profitable_candidates;
use super::{
    soa_debug, soa_explain, CandidateSet, CandidateShape, ReprBodyAudit, SoaAggregate,
    SoaAggregateKind, SoaChild, SoaChildKind, SoaColIdx, SoaField, SoaFieldKey, SoaFields,
    SoaLayout, SoaPlan, SoaScalar, MAX_SOA_DEPTH, MAX_SOA_FIELDS, MIN_SOA_FIELDS,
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
                OpKind::Const(_)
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
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str());
    let debug = soa_debug();
    let mut state = CandidateSet::default();
    let mut universe_vecs: HashMap<InternsKey<'_>, HashMap<TypeId, TypeId>> = HashMap::new();
    let mut checked_in_universe: HashSet<(InternsKey<'_>, TypeId)> = HashSet::new();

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
            for desc in types.iter() {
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
        .or_else(|| is_soa_array(types, res_ty, &state.candidates).map(|(t, _)| t))
        .or_else(|| is_soa_vec(types, res_ty, &state.candidates))
        .or_else(|| is_soa_elem_ptr(types, res_ty, &state.candidates))
        .or_else(|| is_soa_slice_ptr(types, res_ty, &state.candidates))
        .or_else(|| is_soa_array_ptr(types, res_ty, &state.candidates).map(|(t, _)| t))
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
    let mut reverse_edges: HashMap<TypeId, Vec<TypeId>> =
        HashMap::with_capacity(interns.types.len());
    let mut queue: Vec<TypeId> = Vec::with_capacity(candidates.len() * 4);
    let mut touching: HashSet<TypeId> = HashSet::with_capacity(candidates.len() * 4);

    for &cand in candidates.keys() {
        if touching.insert(cand) {
            queue.push(cand);
        }
    }
    for desc in interns.types.iter() {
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
                OpKind::Aggregate { ty, .. } => {
                    if touching_types.contains(ty) {
                        return true;
                    }
                }
                OpKind::Cast { from, to, .. } => {
                    if touching_types.contains(from) || touching_types.contains(to) {
                        return true;
                    }
                }
                OpKind::Intrinsic { types, .. } => {
                    if types.iter().any(|t| touching_types.contains(t)) {
                        return true;
                    }
                }
                OpKind::BorrowView { path, .. }
                | OpKind::RawView { path, .. }
                | OpKind::Drop { path, .. } => {
                    if path
                        .iter()
                        .any(|p| matches!(p, Proj::Field { ty, .. } if touching_types.contains(ty)))
                    {
                        return true;
                    }
                }
                OpKind::Const(tree) => {
                    if const_tree_has_fn_global(tree) {
                        return true;
                    }
                }
                OpKind::Copy(_)
                | OpKind::Move(_)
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
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    false
}

/// Refines `base_live` to items actually reachable from roots/exports in the **current post-SSA
/// IR** (resolving unsize vtables via [`collect_unsize_vtables_with`], skipping intercepted
/// `NativeVec`/`NativeStr`/typed-heap hooks, no-op `NativeVec`/`NativeStr` drops, and inert
/// `repr_bodies` stubs, and avoiding stale pre-inlining `LinkItem::refs` on post-SSA functions).
///
/// Standalone unrooted unit-test graphs (no root/exported seeds) keep `base_live` unchanged.
pub(super) fn refine_live_for_soa<F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    base_live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    let skip_fast_str_hooks = heap.typed_heap_enabled() && (!heap.fat_str() || opts.is_optimized());
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str())
        .with_skip_fast_str_hooks(skip_fast_str_hooks);
    let visited = collect_post_o_live_set(
        table,
        funcs,
        repr_bodies,
        base_live,
        opts,
        PostOFuncRefPolicy::Soa { heap, op_policy },
        |repr_body| {
            if repr_body.is_inert_stub() {
                ReprBodyEdges::Inert
            } else if let Some(idents) = repr_body.referenced_idents() {
                ReprBodyEdges::Idents(idents)
            } else {
                ReprBodyEdges::Fallback
            }
        },
    );

    if soa_debug() && visited.len() != base_live.len() {
        eprintln!(
            "[soa] refined post-SSA live set: {} -> {} items",
            base_live.len(),
            visited.len()
        );
    }
    visited
}

/// Whole-program borrowed inputs for Phase 2 SoA auditing.
pub(super) struct SoaAuditInputs<'a, F, V> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub(super) repr_bodies: &'a BTreeMap<JsName, V>,
    pub(super) effective_live: &'a BTreeSet<JsName>,
    pub(super) opts: &'a Opts,
    pub(super) heap: &'a HeapPlan,
    pub(super) pod_flat: Option<&'a PodFlatPlan>,
}

impl<F, V> Clone for SoaAuditInputs<'_, F, V> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F, V> Copy for SoaAuditInputs<'_, F, V> {}

struct CollectedLiveAuditItems<'a> {
    universes: Vec<(&'a Interns, &'a JsName)>,
    slice_sort_fns: Vec<(&'a JsName, &'a Func, &'a TypeTable)>,
    fn_items: Vec<(&'a JsName, &'a Func, &'a Interns, usize)>,
}

fn collect_live_audit_items<'a, F: std::borrow::Borrow<Func>, V>(
    inputs: SoaAuditInputs<'a, F, V>,
    op_policy: InterceptedOpPolicy,
    state: &mut CandidateSet,
) -> CollectedLiveAuditItems<'a> {
    let debug = soa_debug();
    let mut universes: Vec<(&'a Interns, &'a JsName)> = Vec::new();
    let mut universe_idx: HashMap<InternsKey<'a>, usize> = HashMap::new();
    let mut slice_sort_fns: Vec<(&'a JsName, &'a Func, &'a TypeTable)> = Vec::new();
    let mut fn_items: Vec<(&'a JsName, &'a Func, &'a Interns, usize)> = Vec::new();

    for name in inputs.effective_live {
        if state.candidates.is_empty() {
            break;
        }
        let Some(item) = inputs.table.get(name) else {
            continue;
        };
        if inputs.repr_bodies.contains_key(name) {
            continue;
        }
        if item.kind == ItemKind::Static {
            audit_static_item(
                name,
                item,
                inputs.table,
                inputs.opts,
                op_policy,
                debug,
                state,
            );
            continue;
        }
        if item.kind != ItemKind::Fn {
            continue;
        }
        let Some(Ok(func)) = inputs.funcs.get(name) else {
            continue;
        };
        let func: &'a Func = func.borrow();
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
        )) = item.jir.semantic()
        {
            slice_sort_fns.push((name, func, &interns.types));
        } else {
            fn_items.push((name, func, interns, u_idx));
        }
    }

    CollectedLiveAuditItems {
        universes,
        slice_sort_fns,
        fn_items,
    }
}

/// Identifies pure dealloc-only helper callees (e.g. `RawVec::deallocate`) reachable ONLY from
/// `boxed_slice_drop_fns`, which become dead when `Box<[T]>::drop` lowers to an empty no-op.
fn collect_dead_dealloc_helpers<'a, F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    input: SoaAuditInputs<'a, F, V>,
    op_policy: InterceptedOpPolicy,
    fn_items: &[(&'a JsName, &'a Func, &'a Interns, usize)],
    fn_lookup: &HashMap<&'a str, (&'a Func, &'a Interns)>,
    boxed_slice_drop_fns: &BTreeMap<JsName, TypeId>,
    debug: bool,
) -> HashSet<&'a str> {
    let mut dead_dealloc_helpers: HashSet<&'a str> = HashSet::new();
    if boxed_slice_drop_fns.is_empty() {
        return dead_dealloc_helpers;
    }

    let policy = PostOFuncRefPolicy::Soa {
        heap: input.heap,
        op_policy,
    };
    let vtables = build_vtable_ref_map(input.table);
    let mut called_by_non_noop: HashSet<&'a str> = HashSet::new();
    for name in input.effective_live {
        if boxed_slice_drop_fns.contains_key(name) {
            continue;
        }
        if let Some(item) = input.table.get(name) {
            if item.linkage.is_root()
                || item.linkage.is_exported()
                || input.opts.roots().iter().any(|r| r == name.as_str())
            {
                called_by_non_noop.insert(name.as_str());
            }
        }
        if let Some(repr_body) = input.repr_bodies.get(name) {
            if !repr_body.is_inert_stub() {
                if let Some(idents) = repr_body.referenced_idents() {
                    for id in idents {
                        if let Some(k) = input.effective_live.get(id.as_str()) {
                            called_by_non_noop.insert(k.as_str());
                        }
                    }
                } else if let Some(item) = input.table.get(name) {
                    for r in &item.refs {
                        if let Some(k) = input.effective_live.get(r.as_str()) {
                            called_by_non_noop.insert(k.as_str());
                        }
                    }
                }
            }
            continue;
        }
        let Some(item) = input.table.get(name) else {
            continue;
        };
        let mut note = |sym: &str| {
            if let Some(k) = input.effective_live.get(sym) {
                called_by_non_noop.insert(k.as_str());
            }
        };
        if item.kind == ItemKind::Fn {
            if let (Some(Ok(func)), Some(interns)) = (input.funcs.get(name), item.jir.interns()) {
                expand_post_o_func_refs(item, func.borrow(), interns, &vtables, policy, &mut note);
                continue;
            }
        }
        expand_non_fn_or_fallback_refs(item, &mut note);
    }

    let mut work: Vec<&'a str> = called_by_non_noop.iter().copied().collect();
    while let Some(cur) = work.pop() {
        if boxed_slice_drop_fns.contains_key(cur) {
            continue;
        }
        if let (Some(item), Some(&(func, interns))) = (input.table.get(cur), fn_lookup.get(cur)) {
            let mut note = |sym: &str| {
                if let Some(k) = input.effective_live.get(sym) {
                    if called_by_non_noop.insert(k.as_str()) {
                        work.push(k.as_str());
                    }
                }
            };
            expand_post_o_func_refs(item, func, interns, &vtables, policy, &mut note);
        }
    }

    let mut checker = DeallocBodyChecker::new(input.table, fn_lookup, debug);
    for &(name, func, interns, _) in fn_items {
        if !boxed_slice_drop_fns.contains_key(name)
            && !called_by_non_noop.contains(name.as_str())
            && checker.check_root(func, interns, name.as_str())
        {
            dead_dealloc_helpers.insert(name.as_str());
        }
    }
    dead_dealloc_helpers
}

/// Phase 2: whole-program fail-closed audit across every effective-live item, with optional
/// [`PodFlatPlan`] exclusions threaded into cross-crate consistency checks.
pub(super) fn audit_live_items_with_pod_flat<F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    inputs: SoaAuditInputs<'_, F, V>,
    state: &mut CandidateSet,
) {
    let SoaAuditInputs {
        table,
        funcs,
        repr_bodies,
        effective_live,
        opts,
        heap,
        pod_flat,
    } = inputs;
    let debug = soa_debug();

    // 2a. Whole-program item-boundary audit via shared `TypeEscapeAudit` (exports, roots,
    //     imports, vtables, boundary statics, `repr_bodies`, declined functions, missing interns).
    //     Inert `repr_bodies` stubs (empty no-op drops or constant-Error unreachable fallback
    //     traps) execute zero operations on Rust values and never taint candidate types.
    let boundary_audit = match audit_post_ssa_boundaries_with_repr(
        table,
        funcs,
        repr_bodies,
        effective_live,
        opts,
        is_synthesized_opaque,
        V::is_inert_stub,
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
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str());
    let CollectedLiveAuditItems {
        universes,
        slice_sort_fns,
        fn_items,
    } = collect_live_audit_items(inputs, op_policy, state);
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

    // 2e. Audit live vtables before per-function auditing so `RCallee::Virtual` &
    //     `DropGlue::Dynamic` only ever dispatch into audited SoA-lowered bodies.
    //     Inert `repr_bodies` stubs execute zero reads/writes of arguments, so calling or
    //     dispatching to them through a vtable is also safe.
    let mut direct_ok_fns: HashSet<&str> =
        fn_items.iter().map(|&(name, ..)| name.as_str()).collect();
    for (name, body) in repr_bodies {
        if effective_live.contains(name) && body.is_inert_stub() {
            direct_ok_fns.insert(name.as_str());
        }
    }
    audit_vtable_items(table, effective_live, &direct_ok_fns, debug, state);
    if state.candidates.is_empty() {
        return;
    }

    // 2f. Precompute per-universe candidate-mentioning `TypeId` sets once per unique `Interns`,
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

    let mut boxed_slice_drop_fns: BTreeMap<JsName, TypeId> = BTreeMap::new();
    let fn_lookup: HashMap<&str, (&Func, &Interns)> = fn_items
        .iter()
        .map(|&(name, func, interns, _)| (name.as_str(), (func, interns)))
        .collect();
    for &(name, func, interns, _) in &fn_items {
        if let Some(elem_ty) = table.get(name).and_then(|item| {
            is_soa_boxed_slice_drop_fn(item, func, interns, table, &fn_lookup, candidates_snap)
        }) {
            boxed_slice_drop_fns.insert(name.clone(), elem_ty);
        }
    }

    let dead_dealloc_helpers = collect_dead_dealloc_helpers(
        inputs,
        op_policy,
        &fn_items,
        &fn_lookup,
        &boxed_slice_drop_fns,
        debug,
    );

    let to_audit: Vec<(&JsName, &Func, &Interns, usize)> = fn_items
        .iter()
        .copied()
        .filter(|&(name, func, _, u_idx)| {
            !boxed_slice_drop_fns.contains_key(name)
                && !dead_dealloc_helpers.contains(name.as_str())
                && func_may_touch_soa_candidates(func, &universe_touching[u_idx])
        })
        .collect();
    state.noop_drop_fns = boxed_slice_drop_fns;
    if to_audit.is_empty() {
        return;
    }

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

    // 2g. Whole-program profitability filter: reject small-vector churn before committing layouts.
    filter_profitable_candidates(&fn_items, &to_audit, &universes, opts, state);
}

fn audit_vtable_items(
    table: &BTreeMap<JsName, LinkItem>,
    effective_live: &BTreeSet<JsName>,
    direct_ok_fns: &HashSet<&str>,
    debug: bool,
    state: &mut CandidateSet,
) {
    let mut to_disqualify: BTreeSet<TypeId> = BTreeSet::new();
    for name in effective_live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Vtable {
            continue;
        }
        let (Some(Body::Vtable(vb)), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
            if debug {
                eprintln!("[soa] CLEAR ALL: vtable {name} missing Vtable body or interns");
            }
            state.candidates.clear();
            return;
        };
        let types = &interns.types;
        if let Some(t) = is_soa_elem(types, vb.concrete, &state.candidates)
            .or_else(|| is_soa_slice(types, vb.concrete, &state.candidates))
            .or_else(|| is_soa_vec(types, vb.concrete, &state.candidates))
            .or_else(|| is_soa_elem_ptr(types, vb.concrete, &state.candidates))
            .or_else(|| is_soa_slice_ptr(types, vb.concrete, &state.candidates))
        {
            if debug {
                eprintln!("[soa] disqualify {t:?} (direct vtable concrete in {name})");
            }
            to_disqualify.insert(t);
        }
        if let Some(desc) = types.get(types.peeled(vb.concrete)) {
            if desc.candidate() == RepresentationCandidate::Box {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&inner) = args.first() {
                        if let Some(t) = is_soa_elem(types, inner, &state.candidates)
                            .or_else(|| is_soa_slice(types, inner, &state.candidates))
                        {
                            if debug {
                                eprintln!(
                                    "[soa] disqualify {t:?} (direct Box vtable concrete in {name})"
                                );
                            }
                            to_disqualify.insert(t);
                        }
                    }
                }
            }
        }

        let mut check_target = |link_name: StrId, slot_desc: &str| -> bool {
            let Some(target_str) = interns.str(link_name) else {
                return false;
            };
            if direct_ok_fns.contains(target_str) {
                return true;
            }
            if let Some(target_item) = table.get(target_str) {
                if let (Some(tbody), Some(tinterns)) =
                    (target_item.jir.body(), target_item.jir.interns())
                {
                    let mut bad = BTreeSet::new();
                    for mty in body_mentioned_types(tbody) {
                        collect_any_soa_mentions(&tinterns.types, mty, &state.candidates, &mut bad);
                    }
                    collect_any_soa_mentions(types, vb.concrete, &state.candidates, &mut bad);
                    for t in bad {
                        if debug {
                            eprintln!(
                                "[soa] disqualify {t:?} (non-audited vtable {slot_desc} {target_str} in {name})"
                            );
                        }
                        to_disqualify.insert(t);
                    }
                    return true;
                }
            }
            false
        };

        if let Some(drop_ref) = &vb.drop_in_place {
            if !check_target(drop_ref.link_name, "drop") {
                if debug {
                    eprintln!("[soa] CLEAR ALL: opaque vtable drop in {name}");
                }
                state.candidates.clear();
                return;
            }
        }
        for m in &vb.methods {
            if let VtableMethod::Method(mref) = m {
                if !check_target(mref.link_name, "method") {
                    if debug {
                        eprintln!("[soa] CLEAR ALL: opaque vtable method in {name}");
                    }
                    state.candidates.clear();
                    return;
                }
            }
        }
    }
    for t in to_disqualify {
        state.disqualify(t);
    }
}

/// Phase 3: allocate collision-free helper names via [`NamePool`] and build [`SoaPlan`].
pub(super) fn assign_soa_layouts(
    table: &BTreeMap<JsName, LinkItem>,
    candidates: BTreeMap<TypeId, CandidateShape>,
    candidate_noop_drops: BTreeMap<JsName, TypeId>,
) -> SoaPlan {
    if soa_explain() {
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

    let noop_drop_fns: BTreeSet<JsName> = candidate_noop_drops
        .into_iter()
        .filter(|(_, elem_ty)| layouts.contains_key(elem_ty))
        .map(|(name, _)| name)
        .collect();
    SoaPlan::with_noop_drops(layouts, noop_drop_fns)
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

    let mut extractor = AggregateExtractor {
        types,
        interns,
        heap,
        pod_flat,
        cols: IndexVec::new(),
        path: Vec::new(),
        visiting: BTreeSet::new(),
    };
    let root = extractor.extract(elem_ty, 0)?;
    let fields = extractor.cols;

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

struct AggregateExtractor<'a> {
    types: &'a TypeTable,
    interns: &'a Interns,
    heap: &'a HeapPlan,
    pod_flat: Option<&'a PodFlatPlan>,
    cols: IndexVec<SoaColIdx, SoaField>,
    path: Vec<u32>,
    visiting: BTreeSet<TypeId>,
}

impl AggregateExtractor<'_> {
    fn extract(&mut self, agg_ty: TypeId, depth: usize) -> Option<SoaAggregate> {
        if depth >= MAX_SOA_DEPTH
            || self
                .pod_flat
                .is_some_and(|pf| pf.contains(self.types, agg_ty))
            || !self.visiting.insert(agg_ty)
        {
            return None;
        }
        let desc = self.types.get(agg_ty)?;
        if !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.layout.needs_drop()
            || desc.layout.has_own_drop()
            || !desc.js.is_indirect
            || desc.js.unsized_tail().is_some()
            || desc.js.transparent.is_some()
            || desc.js.crosses_transparent_union
            || desc.candidate().is_special_repr()
            || desc.iterator() != IteratorIdentity::None
            || desc.boundary_kind() != BoundaryKind::None
            || !matches!(desc.abi(), NominalAbi::Rust | NominalAbi::C)
            || descriptor_escape_flags(desc, self.interns)
                .intersects(TypeEscapeFlags::HOST_BOUNDARY | TypeEscapeFlags::UNSAFE_CELL)
        {
            self.visiting.remove(&agg_ty);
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
                desc.aggregate_fields(),
            ),
            TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Enum { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Array { .. }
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
            | TypeKind::Foreign(_) => {
                self.visiting.remove(&agg_ty);
                return None;
            }
        };

        if let SoaAggregateKind::Tuple { total_fields } = agg_kind {
            if raw_fields.len() != total_fields {
                self.visiting.remove(&agg_ty);
                return None;
            }
        }

        let mut children = Vec::new();
        let mut field_to_child = BTreeMap::new();
        for (fi, field) in raw_fields.iter().enumerate() {
            if self.types.is_zst(field.ty) {
                continue;
            }
            let key = match agg_kind {
                SoaAggregateKind::Tuple { .. } => SoaFieldKey::TuplePos(fi as u32),
                SoaAggregateKind::Struct => {
                    let key_name = match field.key {
                        FieldKey::Name(id) => self.interns.str(id)?.to_owned(),
                        FieldKey::Index(i) => format!("_{i}"),
                        FieldKey::Transparent => {
                            self.visiting.remove(&agg_ty);
                            return None;
                        }
                    };
                    SoaFieldKey::StructProp(key_name)
                }
            };
            self.path.push(fi as u32);
            let child_kind = if let Some(scalar) = classify_raw_scalar(
                self.types,
                self.interns,
                field.ty,
                agg_ty,
                fi as u32,
                self.heap,
            ) {
                if self.cols.len() >= MAX_SOA_FIELDS {
                    self.path.pop();
                    self.visiting.remove(&agg_ty);
                    return None;
                }
                let non_zero_zeroed = match value::zero_value_for_heap(
                    self.types,
                    self.interns,
                    field.ty,
                    false,
                    false,
                ) {
                    Some(mires_jsast::jsast::Expr::Num(n)) if n != 0.0 && n.is_finite() => {
                        Some(n as i64)
                    }
                    _ => None,
                };
                let next_col = self.cols.next_idx();
                let col_idx = self.cols.push(SoaField {
                    field_path: self.path.clone(),
                    col_name: format!("f{}", next_col.as_u32()),
                    ty: field.ty,
                    scalar,
                    non_zero_zeroed,
                });
                SoaChildKind::Leaf { col_idx }
            } else if depth + 1 < MAX_SOA_DEPTH {
                let Some(sub) = self.extract(field.ty, depth + 1) else {
                    self.path.pop();
                    self.visiting.remove(&agg_ty);
                    return None;
                };
                SoaChildKind::Nested(Box::new(sub))
            } else {
                self.path.pop();
                self.visiting.remove(&agg_ty);
                return None;
            };
            self.path.pop();
            let child_idx = children.len();
            field_to_child.insert(fi as u32, child_idx);
            children.push(SoaChild {
                field_idx: fi as u32,
                key,
                ty: field.ty,
                kind: child_kind,
            });
        }

        self.visiting.remove(&agg_ty);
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
            if heap
                .smi_u32_fields()
                .contains(&(owner_struct_ty, field_idx))
            {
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
            Some(EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Number { width, signed })),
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
            Some(EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
                fieldless: true,
            })),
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

pub(super) fn is_soa_array(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<(TypeId, u64)> {
    match value::kind(types, types.peeled(ty)) {
        Some(TypeKind::Array { element, length }) if *length > 0 => {
            Some((is_soa_elem(types, *element, candidates)?, *length))
        }
        _ => None,
    }
}

pub(super) fn is_soa_array_ptr(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<(TypeId, u64)> {
    let pointee = value::pointee_of(types, ty)?;
    is_soa_array(types, pointee, candidates)
}

pub(super) fn is_soa_global_boxed_slice(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let desc = types.get(ty)?;
    if desc.candidate() != RepresentationCandidate::Box
        || desc.allocator() != AllocatorIdentity::Global
    {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let &inner = args.first()?;
    is_soa_slice(types, inner, candidates)
}

/// Returns `Some(elem_ty)` when `item`/`func` is the internal `Drop::drop` or `drop_in_place`
/// glue for `Box<[T], Global>` on a candidate `T`. Because every SoA element `T` has
/// `!needs_drop()`, `lower/js/function.rs` lowers this body to an empty no-op function when `T`
/// is committed, so auditing its internal `dealloc`/`PtrToPtr` implementation is unnecessary.
pub(super) fn is_soa_boxed_slice_drop_fn(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    fn_lookup: &HashMap<&str, (&Func, &Interns)>,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let types = &interns.types;
    if item.linkage.is_exported() || !types.is_zst(func.sig.result) {
        return None;
    }
    match item.jir.semantic() {
        Some(BodySemantic::DropGlue { ty, .. }) => is_soa_global_boxed_slice(types, ty, candidates),
        Some(BodySemantic::StdContainerDrop) => {
            let [arg0] = func.sig.arguments.as_slice() else {
                return None;
            };
            let pt = value::pointee_of(types, *arg0)?;
            is_soa_global_boxed_slice(types, pt, candidates)
        }
        Some(BodySemantic::Ordinary | BodySemantic::Standard(StandardOperation::BoxDrop)) => {
            let [arg0] = func.sig.arguments.as_slice() else {
                return None;
            };
            let pt = value::pointee_of(types, *arg0)?;
            let elem_ty = is_soa_global_boxed_slice(types, pt, candidates)?;
            let mut checker = DeallocBodyChecker::new(table, fn_lookup, soa_debug());
            let ok = checker.check_root(func, interns, item.name.as_str());
            ok.then_some(elem_ty)
        }
        _ => None,
    }
}

struct DeallocBodyChecker<'a, 'b> {
    table: &'a BTreeMap<JsName, LinkItem>,
    fn_lookup: &'b HashMap<&'a str, (&'a Func, &'a Interns)>,
    visiting: BTreeSet<&'a str>,
    debug: bool,
}

impl<'a, 'b> DeallocBodyChecker<'a, 'b> {
    fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        fn_lookup: &'b HashMap<&'a str, (&'a Func, &'a Interns)>,
        debug: bool,
    ) -> Self {
        Self {
            table,
            fn_lookup,
            visiting: BTreeSet::new(),
            debug,
        }
    }

    fn check_root(&mut self, func: &Func, interns: &Interns, fn_label: &str) -> bool {
        self.visiting.clear();
        self.check(func, interns, 4, fn_label)
    }

    fn check(&mut self, func: &Func, interns: &Interns, depth: u8, fn_label: &str) -> bool {
        if func.blocks.len() > 24 || crate::opt::cfg::Cfg::of(func).has_cycle() {
            if self.debug {
                eprintln!(
                    "[soa] box_drop reject {fn_label}: blocks={} or cycle",
                    func.blocks.len()
                );
            }
            return false;
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                let ok = match &op.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Const(_)
                    | OpKind::Discriminant(_)
                    | OpKind::Field { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Unary { .. } => true,
                    OpKind::Binary { op, .. } => !matches!(op, BinaryOp::Div | BinaryOp::Rem),
                    OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(|m| {
                        matches!(
                            m,
                            "wrapping_add"
                                | "wrapping_sub"
                                | "wrapping_mul"
                                | "integer_min"
                                | "integer_max"
                                | "unchecked_add"
                                | "unchecked_sub"
                                | "unchecked_mul"
                                | "arith_offset"
                                | "offset"
                                | "ptr_offset_from"
                                | "ptr_offset_from_unsigned"
                                | "size_of_val"
                                | "align_of_val"
                                | "min_align_of_val"
                                | "ptr_metadata"
                                | "ub_checks"
                                | "is_val_statically_known"
                                | "contract_checks"
                                | "likely"
                                | "unlikely"
                                | "cold_path"
                                | "assume"
                                | "assert_inhabited"
                                | "assert_zero_valid"
                                | "assert_mem_uninitialized_valid"
                        )
                    }),
                    OpKind::Drop { glue, .. } => matches!(glue, DropGlue::None),
                    OpKind::Call {
                        callee, semantic, ..
                    } => self.check_call_op(callee, semantic, interns, depth),
                    OpKind::SetField { .. }
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => false,
                };
                if !ok {
                    if self.debug {
                        eprintln!("[soa] box_drop reject {fn_label}: op={:?}", op.kind);
                    }
                    return false;
                }
            }
            let term_ok = matches!(
                &block.term,
                RTerm::Return(_)
                    | RTerm::Goto(_)
                    | RTerm::Switch { .. }
                    | RTerm::Invoke { .. }
                    | RTerm::Unreachable
                    | RTerm::Throw(None)
            );
            if !term_ok {
                if self.debug {
                    eprintln!("[soa] box_drop reject {fn_label}: term={:?}", block.term);
                }
                return false;
            }
        }
        true
    }

    fn check_call_op(
        &mut self,
        callee: &RCallee,
        semantic: &CallSemantic,
        interns: &Interns,
        depth: u8,
    ) -> bool {
        if semantic.is_host() {
            return false;
        }
        if matches!(
            semantic,
            CallSemantic::Standard(
                StandardOperation::TypedDealloc
                    | StandardOperation::TypedDeallocRaw
                    | StandardOperation::BoxDrop
            )
        ) {
            return true;
        }
        match callee {
            RCallee::Nop => true,
            RCallee::Foreign { symbol, .. } => interns
                .str(*symbol)
                .is_some_and(|s| matches!(s, "__rust_dealloc" | "__rdl_dealloc")),
            RCallee::Runtime { member, sysroot } => {
                *sysroot
                    && interns.str(*member).is_some_and(|m| {
                        matches!(
                            m,
                            "sfp"
                                | "slice_from_parts"
                                | "offset"
                                | "offset_from"
                                | "thin"
                                | "addr"
                                | "unwindow"
                                | "unwindow_slice"
                                | "prefix"
                                | "unproject"
                                | "erase"
                                | "unref"
                                | "dealloc"
                                | "t_dealloc"
                                | "t_dealloc_maybe"
                        )
                    })
            }
            RCallee::Direct { link_name, .. } => {
                depth > 0
                    && interns.str(*link_name).is_some_and(|target| {
                        let Some((key, target_item)) = self.table.get_key_value(target) else {
                            return false;
                        };
                        if matches!(
                            target_item.jir.semantic(),
                            Some(BodySemantic::Standard(
                                StandardOperation::TypedDealloc
                                    | StandardOperation::TypedDeallocRaw
                                    | StandardOperation::BoxDrop
                            ))
                        ) {
                            return true;
                        }
                        if !self.visiting.insert(key.as_str()) {
                            return false;
                        }
                        let nested_ok = self.fn_lookup.get(target).is_some_and(
                            |&(callee_func, callee_interns)| {
                                self.check(callee_func, callee_interns, depth - 1, target)
                            },
                        );
                        self.visiting.remove(key.as_str());
                        nested_ok
                    })
            }
            RCallee::Indirect { .. } | RCallee::Virtual { .. } => false,
        }
    }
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
        mires_object::jir::types::TypeWalk::WithAdtArgs,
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
                .or_else(|| is_soa_array(types, cur, candidates).map(|(t, _)| t))
                .or_else(|| is_soa_elem_ptr(types, cur, candidates))
                .or_else(|| is_soa_slice_ptr(types, cur, candidates))
                .or_else(|| is_soa_array_ptr(types, cur, candidates).map(|(t, _)| t))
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VecTySource {
    Result,
    FirstArgByValue,
    FirstArgPointee,
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
fn call_vec_ty_source(operation: StandardOperation) -> VecTySource {
    use StandardOperation as S;
    match operation {
        S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray
        | S::NativeVecFromRawParts => VecTySource::Result,
        S::NativeVecIntoBoxedSlice => VecTySource::FirstArgByValue,
        S::VecNew
        | S::VecWithCapacity
        | S::VecLen
        | S::VecCapacity
        | S::VecPush
        | S::VecClear
        | S::VecReserve
        | S::VecAsSlice
        | S::VecAsMutSlice
        | S::VecPop
        | S::VecIsEmpty
        | S::VecRemove
        | S::VecIndex
        | S::VecIndexMut
        | S::VecDrop
        | S::StringNew
        | S::StringWithCapacity
        | S::StringLen
        | S::StringCapacity
        | S::StringPush
        | S::StringPushStr
        | S::StringClear
        | S::StringAsStr
        | S::StringDrop
        | S::SliceSwap
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar
        | S::StringFmtWriteFmt
        | S::F64SpecToString
        | S::IntToString
        | S::BoolToString
        | S::CharToString
        | S::FormatArgumentNewDisplay
        | S::FormatArgsNew
        | S::FormatArgsToString
        | S::BoxDrop
        | S::StrLen
        | S::StrIsCharBoundary
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrFind
        | S::StrRFind
        | S::StrContains
        | S::StrIndex
        | S::StrEq
        | S::StrCmp
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrGet
        | S::StrPartialCmp
        | S::StrIsAscii
        | S::SliceIsAscii
        | S::FormatArgumentNewLowerHex
        | S::FormatArgumentNewUpperHex
        | S::F64FromStr
        | S::F32FromStr
        | S::SliceSort
        | S::SliceSortCmp
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrByteAt
        | S::StrSliceUnchecked
        | S::VecPushMut
        | S::VecReserveExact
        | S::VecShrinkToFit
        | S::VecTruncate
        | S::VecResize
        | S::VecSwapRemove
        | S::VecFromElem
        | S::VecExtendFromSlice
        | S::VecClone
        | S::SliceToVec
        | S::VecRangeIndex
        | S::VecRangeIndexMut
        | S::VecFromBoxArray
        | S::VecIter
        | S::VecIterMut
        | S::VecReplace
        | S::VecMemSwap
        | S::BTreeMapNew
        | S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::TypedAlloc
        | S::TypedRealloc
        | S::TypedDealloc
        | S::BoxNew
        | S::TypedDeallocRaw
        | S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrLen
        | S::NativeStrCapacity
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrClear
        | S::NativeStrTruncate
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrReplaceSlice
        | S::NativeStrExtendWithin
        | S::NativeStrCloneFrom
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::NativeStrRepeat
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::RcAllocSlice
        | S::ArcAllocSlice
        | S::NativeVecCapacity
        | S::NativeVecAsPtr
        | S::NativeVecAsMutPtr
        | S::NativeVecAsSlice
        | S::NativeVecAsMutSlice
        | S::NativeVecReserve
        | S::NativeVecReserveExact
        | S::NativeVecTryReserve
        | S::NativeVecTryReserveExact
        | S::NativeVecShrinkTo
        | S::NativeVecTryShrinkTo
        | S::NativeVecGrowOne
        | S::NativeVecPush
        | S::NativeVecPushMut
        | S::NativeVecPop
        | S::BTreeMapIter
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapIterDefault
        | S::BTreeMapKeys
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapKeysDefault
        | S::BTreeMapValues
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIter
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop
        | S::BTreeMapIntoIterDefault
        | S::BTreeMapClone
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe
        | S::RcNew
        | S::RcClone
        | S::RcDeref
        | S::RcDrop
        | S::RefCellNew
        | S::RefCellBorrow
        | S::RefCellBorrowMut
        | S::RefCellIntoInner
        | S::RefCellGetMut
        | S::RefCellReplace
        | S::RefCellRefDeref
        | S::RefCellRefMutDeref
        | S::RefCellRefMutDerefMut
        | S::StrFromUtf16
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::MutexNew
        | S::MutexLock
        | S::MutexTryLock
        | S::MutexIntoInner
        | S::MutexGetMut
        | S::MutexIsPoisoned
        | S::MutexClearPoison
        | S::MutexGuardDeref
        | S::MutexGuardDerefMut
        | S::RwLockNew
        | S::RwLockRead
        | S::RwLockTryRead
        | S::RwLockWrite
        | S::RwLockTryWrite
        | S::RwLockIntoInner
        | S::RwLockGetMut
        | S::RwLockIsPoisoned
        | S::RwLockClearPoison
        | S::RwLockReadGuardDeref
        | S::RwLockWriteGuardDeref
        | S::RwLockWriteGuardDerefMut
        | S::StrFromUtf16Lossy
        | S::StrEqIgnoreAsciiCase
        | S::StrTrimAscii
        | S::StrTrimAsciiStart
        | S::StrTrimAsciiEnd
        | S::StrReplace
        | S::StrReplacen
        | S::StrSplitOnce
        | S::StrRsplitOnce
        | S::StrChars
        | S::CharsNext
        | S::CharsNextBack
        | S::CharsCount
        | S::CharsAsStr
        | S::CharsSizeHint
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::RcFromVec
        | S::RcFromSliceCopy
        | S::RcFromBox
        | S::RcFromStr
        | S::RcFromString
        | S::RcSameAlloc
        | S::NativeStrPop
        | S::SliceReverse
        | S::SliceStartsWithU16
        | S::SliceEndsWithU16
        | S::SliceEqU16
        | S::SliceCmpU16
        | S::VecExtendFromVec
        | S::PanicHasCustomHook
        | S::PanicHookInstall
        | S::SliceRevSwap
        | S::SliceAlignTo
        | S::SliceCmp
        | S::PtrSwapNonOverlapping
        | S::PartialOrdLt
        | S::ZipNew => VecTySource::FirstArgPointee,
    }
}

/// Resolves the `Vec<T, Global>` type targeted by a `StandardOperation` call.
pub(super) fn call_vec_ty(
    func: &Func,
    types: &TypeTable,
    op: &Op,
    operation: StandardOperation,
    args: &[ValueId],
) -> Option<TypeId> {
    match call_vec_ty_source(operation) {
        VecTySource::Result => {
            let res = op.result?;
            Some(func.values.get(res)?.ty)
        }
        VecTySource::FirstArgByValue => {
            let &v0 = args.first()?;
            Some(func.values.get(v0)?.ty)
        }
        VecTySource::FirstArgPointee => {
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
