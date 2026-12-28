//! Whole-program monotone-arena index invariant, exact return-length, and immutable static-array
//! bounds analysis over live JIR-R functions.
//!
//! Computes sound, fail-closed [`ProgramBoundsFacts`] consumed by `opt/range.rs` and independently
//! re-verified by `opt/witness.rs` under `MIRES_WITNESS_CHECK=1`:
//!
//! 1. **Immutable static scalar array bounds** (`static_array_bounds`, `static_array_lens`):
//!    exact `[lo, hi]` element intervals and lengths of immutable `static` unsigned scalar arrays
//!    (e.g. `fflate::tables::CLIM: [usize; 19]`).
//! 2. **Whole-program monotone-arena invariants** (`arenas`):
//!    proves when an element struct `Elem` stored in `Vec<Elem, Global>` is closed-world,
//!    never shrunk or overwritten, never subsliced, and single-arena isolated, and computes a
//!    non-circular greatest fixpoint of fields (`AlwaysValid`, `ValidOrSentinel { sentinel }`,
//!    `VecOfValidIndices`) whose values are guaranteed `< arena.len` (or `== sentinel`).
//! 3. **Interprocedural summaries** (strictly Stage 2, zero circularity with Stage 1):
//!    - `return_vec_len`: exact returned `Vec<T, Global>` length (e.g. `1 << arg_k`, `arg_k`,
//!      `arg_k.len()`, or conditional on a `bool` parameter such as `fflate::h_map`).
//!    - `return_vec_elem_bound`: returned `Vec<u32|usize, Global>` whose every element is strictly
//!      `< arg[k].len()` (e.g. `d3-hierarchy::walk`).
//!    - `return_arena_index`: internal direct functions returning an index valid for an arena
//!      parameter (e.g. `EarcutState::create_node`, `insert_node`, `split_polygon`, `contour`).
//!    - `param_arena_indices`: closed internal functions whose every caller supplies a proven
//!      arena index paired with an arena parameter.
//!    - `param_slice_eq_len`: closed internal functions whose every caller passes two slices/vecs
//!      of provably equal length (e.g. `d3-hierarchy::tidy::{contour, apportion}`).

mod context;
mod fixpoint;
mod monotone_vec;
mod param_bounds;
mod preconditions;
mod return_len;
mod static_arrays;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{
    CellId, Dominators, Func, OpKind, Proj, RBlockId, RCallee, Root, ValueId,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, DropGlue, GlobalReference, ItemId,
    StandardOperation,
};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};
use mires_object::object::ItemKind;

use crate::analysis::heap::{self, global_vec_elem_ty, HeapPlan};
use crate::analysis::reach::{self, InterceptedOpPolicy, ReachPolicy};
use crate::analysis::type_escape::TrackedSet;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::native_types::NativeBody;
use crate::ptr_key::TypeTableKey;

pub(crate) use param_bounds::find_counted_push_loop_len;
pub(crate) use return_len::{adt_slice_field_of_len, adt_slice_field_of_slice};

/// Whole-program bounds facts computed before per-function optimization and checked by witnesses.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ProgramBoundsFacts {
    /// Proven length-monotone arenas, keyed by the element struct's `DefinitionId`.
    pub arenas: BTreeMap<DefinitionId, ArenaInvariant>,
    /// Exact returned `Vec<T, Global>` length summaries, keyed by target `ItemId`.
    pub return_vec_len: BTreeMap<ItemId, ReturnVecLen>,
    /// Exact returned `Vec<u32|usize, Global>` element upper bounds, keyed by target `ItemId`.
    pub return_vec_elem_bound: BTreeMap<ItemId, ReturnVecElemBound>,
    /// Internal functions returning an index valid for one of their arena parameters.
    pub return_arena_index: BTreeMap<ItemId, ReturnArenaIndex>,
    /// Closed internal functions whose every caller passes a valid arena index for `idx_param`.
    pub param_arena_indices: BTreeMap<ItemId, Vec<ParamArenaIndex>>,
    /// Closed internal functions whose every caller passes equal-length slices/vecs at `(a, b)`.
    pub param_slice_eq_len: BTreeMap<ItemId, Vec<ParamSliceEqLen>>,
    /// Exact `[lo, hi]` element intervals for immutable static unsigned scalar arrays/slices.
    pub static_array_bounds: BTreeMap<DefinitionId, (u128, u128)>,
    /// Exact element lists for small (`<= 64` items) immutable static unsigned scalar arrays,
    /// enabling exact bitwise-masked LUT bounds (`arr[i] & mask`) in `opt/range`.
    pub static_array_small_elems: BTreeMap<DefinitionId, Vec<u128>>,
    /// Exact element counts for immutable static arrays/slices.
    pub static_array_lens: BTreeMap<DefinitionId, u128>,
    /// Element ADT `DefinitionId`s whose every reachable `Vec<Elem, Global>` in the closed
    /// program is monotonically non-decreasing in length and never overwritten across calls.
    pub monotone_len_vecs: BTreeSet<DefinitionId>,
    /// Closed-world private ADT fields `(adt_def, variant_idx, field_idx)` of slice /
    /// `Box<[T], Global>` / `Rc<[T], Global>` / `Arc<[T], Global>` / `Vec<T, Global>` type
    /// whose every reachable construction and mutation in the program proves `len >= 1`.
    pub nonempty_adt_slice_fields: BTreeSet<(DefinitionId, u32, u32)>,
}

/// Whole-program invariant for one arena element struct `Elem`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArenaInvariant {
    pub elem_def: DefinitionId,
    /// Proven struct fields (variant 0, field index -> invariant).
    pub fields: BTreeMap<u32, ArenaFieldKind>,
    /// Exact element type definitions of `Vec<Elem>` holders if any, recorded for diagnostics.
    pub holder_fields: BTreeSet<(DefinitionId, u32)>,
}

/// Invariant proven for one field of an arena element struct `Elem`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArenaFieldKind {
    /// Unsigned scalar field whose value is always `< arena.len`.
    AlwaysValid,
    /// Unsigned scalar field whose value is either `== sentinel` or `< arena.len`.
    ValidOrSentinel { sentinel: u128 },
    /// `Vec<u32|usize, Global>` field whose every element is always `< arena.len`.
    VecOfValidIndices,
}

/// Exact length of a `Vec<T, Global>` returned by a direct function.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReturnVecLen {
    Const(u128),
    Param(usize),
    ParamSliceLen(usize),
    OneShlParam {
        shift_param: usize,
        bits: u32,
    },
    CondBoolParam {
        cond_param: usize,
        when_true: Box<ReturnVecLen>,
        when_false: Box<ReturnVecLen>,
    },
}

/// Element upper bound of a `Vec<u32|usize, Global>` returned by a direct function.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReturnVecElemBound {
    /// Every element in the returned `Vec` is strictly `< arg[slice_param].len()`.
    LtParamSliceLen { slice_param: usize },
}

/// Return value of an internal function proven to be a valid index into an arena parameter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReturnArenaIndex {
    pub arena_param: usize,
    pub holder_field: Option<u32>,
    pub elem_def: DefinitionId,
    pub sentinel: Option<u128>,
}

/// Parameter of a closed internal function proven to be a valid index into an arena parameter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParamArenaIndex {
    pub idx_param: usize,
    pub arena_param: usize,
    pub holder_field: Option<u32>,
    pub elem_def: DefinitionId,
    pub sentinel: Option<u128>,
}

/// Pair of slice/vec parameters of a closed internal function proven equal-length at all callers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParamSliceEqLen {
    pub param_a: usize,
    pub param_b: usize,
}

/// Describes how an SSA value or cell refers to a specific arena instance inside a function.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ArenaHandle {
    /// A local cell holding `Vec<Elem>`.
    VecCell(CellId),
    /// A local cell holding a holder struct whose field `field` is `Vec<Elem>`.
    HolderCell(CellId, u32),
    /// Function entry parameter (either `&[Elem]`, `&mut [Elem]`, `&Vec<Elem>`, `&mut Vec<Elem>`,
    /// or `Vec<Elem>`).
    Param(usize),
    /// Function entry parameter `&Holder` / `&mut Holder` / `Holder` at `holder_field`.
    ParamHolder(usize, u32),
    /// An SSA `Vec<Elem>` value (e.g. returned from a call or created directly).
    VecValue(ValueId),
}

pub(super) type LiveItem<'a> = (&'a JsName, &'a LinkItem, &'a Func, &'a Interns);

/// Whole-program metadata gathered once for Stage 1 (arenas) and Stage 2 (summaries).
pub(super) struct LiveProgram<'a> {
    pub live_items: Vec<LiveItem<'a>>,
    pub by_item_id: BTreeMap<ItemId, usize>,
    pub trusted_std_bodies: BTreeSet<ItemId>,
    pub drop_glue_items: BTreeSet<ItemId>,
    pub root_or_exported: BTreeSet<ItemId>,
    pub address_taken: BTreeSet<ItemId>,
    pub poisoned_defs: TrackedSet<DefinitionId>,
}

impl LiveProgram<'_> {
    pub(super) fn is_user_item(&self, item: ItemId) -> bool {
        !self.trusted_std_bodies.contains(&item) && !self.drop_glue_items.contains(&item)
    }

    pub(super) fn is_closed_internal(&self, item: ItemId) -> bool {
        self.is_user_item(item)
            && !self.root_or_exported.contains(&item)
            && !self.address_taken.contains(&item)
    }
}

/// Runs the whole-program arena, exact-length, and immutable-static-array analyses over all
/// `live` items in `table`.
pub fn analyze<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
) -> ProgramBoundsFacts {
    let mut facts = ProgramBoundsFacts::default();

    // 1. Filter out dead Tier-A / native-string / native-vec fallback bodies.
    let filtered_live = filter_live_items(table, funcs, live, opts, heap);

    // 2. Immutable static unsigned scalar array bounds & lengths.
    static_arrays::collect_static_array_bounds(table, &filtered_live, &mut facts);

    // 3. Gather live function metadata, trust boundaries, and completeness.
    let program = gather_live_program(table, funcs, native_bodies, &filtered_live, opts, heap);

    // 4. Stage 1: Whole-program monotone-arena & monotone-length-Vec discovery & verification.
    if !program.poisoned_defs.is_all() {
        fixpoint::analyze_arenas(&program, &mut facts);
        monotone_vec::analyze_monotone_len_vecs(&program, &mut facts);
    }

    // 5. Stage 2: Interprocedural return-length, return-elem-bound, param-arena,
    //    equal-slice-length, and closed-world non-empty ADT slice-field summaries
    //    (never fed back into Stage 1!).
    return_len::analyze_return_vec_lens(&program, &mut facts);
    return_len::analyze_return_vec_elem_bounds(&program, &mut facts);
    if !program.poisoned_defs.is_all() {
        return_len::analyze_nonempty_adt_slice_fields(&program, &mut facts);
    }
    param_bounds::analyze_param_arena_indices(&program, &mut facts);
    param_bounds::analyze_param_slice_eq_len(&program, &mut facts);

    facts
}

fn filter_live_items<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    let mut filtered_live = heap::filter_live_for_repr(table, funcs, live, opts, heap);
    if heap.native_vec_enabled() {
        filtered_live = prune_dead_native_vec_drop_helpers(table, funcs, &filtered_live, opts);
    }
    filtered_live
}

fn is_synthesized_item(item: &LinkItem) -> bool {
    item.jir
        .summary()
        .is_none_or(mires_object::jir::ItemSummary::is_synthesized)
}

fn gather_live_program<'a, F: std::borrow::Borrow<Func>>(
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    filtered_live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
) -> LiveProgram<'a> {
    let mut live_items: Vec<LiveItem<'a>> = Vec::new();
    let mut by_item_id: BTreeMap<ItemId, usize> = BTreeMap::new();
    let mut std_body_items: BTreeMap<ItemId, StandardOperation> = BTreeMap::new();
    let mut drop_glue_items: BTreeSet<ItemId> = BTreeSet::new();
    let mut root_or_exported: BTreeSet<ItemId> = BTreeSet::new();
    let mut address_taken: BTreeSet<ItemId> = BTreeSet::new();
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str());
    let mut poisoned_defs: TrackedSet<DefinitionId> = TrackedSet::default();
    let mut seen_poison_tys: HashMap<TypeTableKey<'a>, HashSet<TypeId>> = HashMap::new();
    let mut vtable_refs: HashMap<&'a str, &'a BTreeSet<JsName>> = HashMap::new();
    let mut static_refs: Vec<&'a BTreeSet<JsName>> = Vec::new();

    for name in filtered_live {
        let Some((key, item)) = table.get_key_value(name) else {
            continue;
        };
        let is_root = item.linkage.is_root()
            || item.linkage.is_exported()
            || opts.roots().iter().any(|r| r == name.as_str());

        if item.kind == ItemKind::Vtable {
            if item.jir.body().and_then(Body::as_vtable).is_some() && item.jir.interns().is_some() {
                vtable_refs.insert(key.as_str(), &item.refs);
            } else {
                poisoned_defs.mark_all();
            }
            continue;
        }
        if item.kind == ItemKind::Static {
            static_refs.push(&item.refs);
            if let (Some(static_body), Some(interns)) = (
                item.jir.body().and_then(Body::as_static),
                item.jir.interns(),
            ) {
                let seen = seen_poison_tys
                    .entry(TypeTableKey::of(&interns.types))
                    .or_default();
                collect_all_adt_defs_in_ty_memo(
                    &interns.types,
                    static_body.ty,
                    seen,
                    &mut poisoned_defs,
                );
                collect_const_fn_refs(&static_body.init, &mut address_taken);
            } else if !is_synthesized_item(item) || item.js.contains(".buf") {
                poisoned_defs.mark_all();
            }
            continue;
        }
        if item.kind != ItemKind::Fn || is_skipped_stdlib_hook(item, native_bodies, heap, op_policy)
        {
            continue;
        }
        let body_sem = item.jir.semantic();
        let Some(interns) = item.jir.interns() else {
            if !is_synthesized_item(item) {
                poisoned_defs.mark_all();
            }
            continue;
        };
        let Some(Ok(func)) = funcs.get(name) else {
            // Declined or unlowered live function: conservatively poison any ADT its crate
            // mentions, or everything if no body metadata is available.
            if let Some(fn_body) = item.jir.body().and_then(Body::as_fn) {
                if !matches!(fn_body.semantic, BodySemantic::DropGlue { .. }) {
                    let seen = seen_poison_tys
                        .entry(TypeTableKey::of(&interns.types))
                        .or_default();
                    for &arg_ty in &fn_body.signature.arguments {
                        collect_all_adt_defs_in_ty_memo(
                            &interns.types,
                            arg_ty,
                            seen,
                            &mut poisoned_defs,
                        );
                    }
                    collect_all_adt_defs_in_ty_memo(
                        &interns.types,
                        fn_body.signature.result,
                        seen,
                        &mut poisoned_defs,
                    );
                    for local in &fn_body.locals {
                        collect_all_adt_defs_in_ty_memo(
                            &interns.types,
                            local.ty,
                            seen,
                            &mut poisoned_defs,
                        );
                    }
                }
            } else {
                poisoned_defs.mark_all();
            }
            continue;
        };
        let func: &Func = func.borrow();

        if is_root {
            root_or_exported.insert(func.item);
        }
        match body_sem {
            Some(BodySemantic::Standard(op)) => {
                std_body_items.insert(func.item, op);
            }
            Some(BodySemantic::DropGlue { .. }) => {
                drop_glue_items.insert(func.item);
            }
            _ => {}
        }

        let idx = live_items.len();
        by_item_id.insert(func.item, idx);
        live_items.push((key, item, func, interns));
    }

    let by_js_name: HashMap<&str, usize> = live_items
        .iter()
        .enumerate()
        .map(|(idx, &(key, _, _, _))| (key.as_str(), idx))
        .collect();
    let mut vtable_fn_targets: HashMap<&str, Vec<usize>> = HashMap::new();
    for &vname in vtable_refs.keys() {
        let mut seen_vt: HashSet<&str> = HashSet::new();
        let mut work: Vec<&str> = vec![vname];
        let mut targets: BTreeSet<usize> = BTreeSet::new();
        while let Some(cur) = work.pop() {
            if !seen_vt.insert(cur) {
                continue;
            }
            if let Some(refs) = vtable_refs.get(cur) {
                for r in *refs {
                    let rs = r.as_str();
                    if let Some(&idx) = by_js_name.get(rs) {
                        targets.insert(idx);
                        address_taken.insert(live_items[idx].2.item);
                    } else if vtable_refs.contains_key(rs) {
                        work.push(rs);
                    }
                }
            }
        }
        if !targets.is_empty() {
            vtable_fn_targets.insert(vname, targets.into_iter().collect());
        }
    }
    let mut static_fn_seeds: Vec<usize> = Vec::new();
    for refs in &static_refs {
        for r in *refs {
            let rs = r.as_str();
            if let Some(&idx) = by_js_name.get(rs) {
                static_fn_seeds.push(idx);
            } else if let Some(vt_targets) = vtable_fn_targets.get(rs) {
                static_fn_seeds.extend(vt_targets.iter().copied());
            }
        }
    }

    let trusted_std_bodies = compute_trusted_std_bodies(
        &live_items,
        &std_body_items,
        &root_or_exported,
        &mut address_taken,
    );

    prune_trusted_std_only_helpers(
        &mut live_items,
        &mut by_item_id,
        &root_or_exported,
        &trusted_std_bodies,
        &vtable_fn_targets,
        &static_fn_seeds,
    );

    LiveProgram {
        live_items,
        by_item_id,
        trusted_std_bodies,
        drop_glue_items,
        root_or_exported,
        address_taken,
        poisoned_defs,
    }
}

/// Track address-taken functions and verify every call to a `BodySemantic::Standard` body
/// uses the matching `CallSemantic::Standard(op)`.
fn compute_trusted_std_bodies(
    live_items: &[LiveItem<'_>],
    std_body_items: &BTreeMap<ItemId, StandardOperation>,
    root_or_exported: &BTreeSet<ItemId>,
    address_taken: &mut BTreeSet<ItemId>,
) -> BTreeSet<ItemId> {
    let mut non_standard_called_std: BTreeSet<ItemId> = BTreeSet::new();
    for &(_, _, func, _) in live_items {
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Const(tree) => collect_const_fn_refs(tree, address_taken),
                    OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        semantic,
                        ..
                    } => {
                        if let Some(&expected_op) = std_body_items.get(item) {
                            if *semantic != CallSemantic::Standard(expected_op) {
                                non_standard_called_std.insert(*item);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Items whose bodies are trusted stdlib implementations (only when not root, not
    // address-taken, and every call site goes through matching `CallSemantic::Standard`).
    std_body_items
        .keys()
        .copied()
        .filter(|id| {
            !root_or_exported.contains(id)
                && !address_taken.contains(id)
                && !non_standard_called_std.contains(id)
        })
        .collect()
}

struct UserItemReachPolicy<'a> {
    live_items: &'a [LiveItem<'a>],
    by_item_id: &'a BTreeMap<ItemId, usize>,
    trusted_std_bodies: &'a BTreeSet<ItemId>,
    vtable_fn_targets: &'a HashMap<&'a str, Vec<usize>>,
}

impl ReachPolicy<usize> for UserItemReachPolicy<'_> {
    fn expand(&mut self, &idx: &usize, enqueue: &mut dyn FnMut(usize)) {
        let (_, item, func, _) = self.live_items[idx];
        if self.trusted_std_bodies.contains(&func.item) {
            return;
        }
        for r in &item.refs {
            if let Some(vt_targets) = self.vtable_fn_targets.get(r.as_str()) {
                for &ti in vt_targets {
                    enqueue(ti);
                }
            }
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        ..
                    } => {
                        if let Some(&ci) = self.by_item_id.get(item) {
                            enqueue(ci);
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => {
                        if let Some(&ci) = self.by_item_id.get(&target.item) {
                            enqueue(ci);
                        }
                    }
                    OpKind::Const(tree) => {
                        let mut refs = BTreeSet::new();
                        collect_const_fn_refs(tree, &mut refs);
                        for r in refs {
                            if let Some(&ci) = self.by_item_id.get(&r) {
                                enqueue(ci);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Excludes private stdlib helpers reachable ONLY from inside `trusted_std_bodies` (e.g.
/// `alloc$vec$impl_3_vec_push` called solely inside `Vec::push`'s `Standard(VecPush)` body).
/// Any helper called directly by user code or referenced via a live vtable/static remains
/// reachable and is fully checked.
fn prune_trusted_std_only_helpers<'a>(
    live_items: &mut Vec<LiveItem<'a>>,
    by_item_id: &mut BTreeMap<ItemId, usize>,
    root_or_exported: &BTreeSet<ItemId>,
    trusted_std_bodies: &BTreeSet<ItemId>,
    vtable_fn_targets: &HashMap<&str, Vec<usize>>,
    static_fn_seeds: &[usize],
) {
    if root_or_exported.is_empty() {
        return;
    }
    let mut seeds: Vec<usize> = live_items
        .iter()
        .enumerate()
        .filter_map(|(idx, &(_, _, func, _))| root_or_exported.contains(&func.item).then_some(idx))
        .collect();
    seeds.extend(static_fn_seeds.iter().copied());
    let reachable_idx = {
        let mut policy = UserItemReachPolicy {
            live_items,
            by_item_id,
            trusted_std_bodies,
            vtable_fn_targets,
        };
        reach::walk_reachable(seeds, &mut policy)
    };
    if reachable_idx.is_empty() {
        return;
    }
    let old = std::mem::take(live_items);
    by_item_id.clear();
    for (idx, entry) in old.into_iter().enumerate() {
        if reachable_idx.contains(&idx) {
            let new_idx = live_items.len();
            by_item_id.insert(entry.2.item, new_idx);
            live_items.push(entry);
        }
    }
}

struct PruneVecDropPolicy<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    live: &'a BTreeSet<JsName>,
}

impl<F: std::borrow::Borrow<Func>> ReachPolicy<JsName> for PruneVecDropPolicy<'_, F> {
    fn expand(&mut self, name: &JsName, enqueue: &mut dyn FnMut(JsName)) {
        let Some(item) = self.table.get(name) else {
            return;
        };
        let is_vec_drop_body = matches!(
            item.jir.semantic(),
            Some(BodySemantic::Standard(StandardOperation::VecDrop))
        );
        if is_vec_drop_body {
            // Under `native_vec_enabled`, `VecDrop` is lowered natively (dropping elements
            // directly without calling `Vec::as_mut_ptr` / `RawVec::deallocate`); keep the
            // element drop glue edges if any, skip `Vec::as_mut_ptr` / `RawVec` plumbing.
            for r in &item.refs {
                if !self.live.contains(r) {
                    continue;
                }
                let is_drop_glue = self.table.get(r).is_some_and(|ri| {
                    matches!(ri.jir.semantic(), Some(BodySemantic::DropGlue { .. }))
                        && !ri.debug_path.contains("raw_vec::RawVec")
                        && !ri.name.as_str().contains("raw_vec$RawVec")
                });
                if is_drop_glue {
                    enqueue(r.clone());
                }
            }
            return;
        }
        if let (Some(Ok(func)), Some(interns)) = (self.funcs.get(name), item.jir.interns()) {
            let func: &Func = func.borrow();
            for block in &func.blocks {
                for op in block.all_ops() {
                    let link_name = match &op.kind {
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            ..
                        } => Some(*link_name),
                        OpKind::Drop {
                            glue: DropGlue::Direct(target),
                            ..
                        } => Some(target.link_name),
                        _ => None,
                    };
                    if let Some(jn) = link_name
                        .and_then(|id| interns.str(id))
                        .and_then(|s| self.live.get(s))
                    {
                        enqueue(jn.clone());
                    }
                }
            }
        }
        for r in &item.refs {
            if !self.live.contains(r) {
                continue;
            }
            if heap::is_global_vec_drop_glue(Some(item))
                && self.table.get(r).is_some_and(|ri| {
                    ri.debug_path.contains("raw_vec::RawVec")
                        || ri.name.as_str().contains("raw_vec$RawVec")
                })
            {
                continue;
            }
            enqueue(r.clone());
        }
    }
}

fn prune_dead_native_vec_drop_helpers<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
) -> BTreeSet<JsName> {
    let seeds: Vec<JsName> = live
        .iter()
        .filter(|name| {
            table.get(*name).is_some_and(|item| {
                item.linkage.is_root()
                    || item.linkage.is_exported()
                    || opts.roots().iter().any(|r| r == name.as_str())
            })
        })
        .cloned()
        .collect();
    if seeds.is_empty() {
        return live.clone();
    }
    let mut policy = PruneVecDropPolicy { table, funcs, live };
    reach::walk_reachable(seeds, &mut policy)
}

fn is_skipped_stdlib_hook(
    item: &LinkItem,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    heap: &HeapPlan,
    op_policy: InterceptedOpPolicy,
) -> bool {
    if native_bodies.contains_key(&item.name) {
        return true;
    }
    if heap.native_vec_enabled()
        && !item.linkage.is_root()
        && !item.linkage.is_exported()
        && (item.debug_path.starts_with("alloc::raw_vec::")
            || item.name.as_str().starts_with("alloc$raw_vec$"))
    {
        return true;
    }
    if let Some(sem) = item.jir.semantic() {
        if let BodySemantic::Standard(op) = sem {
            if op_policy.skips_hook_in_reachability(op) {
                return true;
            }
        }
        if matches!(sem, BodySemantic::DropGlue { .. })
            && heap.native_vec_enabled()
            && heap::is_noop_global_vec_drop_glue(
                Some(item),
                heap.native_string_enabled(),
                heap.native_vec_enabled(),
            )
        {
            return true;
        }
    }
    false
}

pub(super) fn collect_const_fn_refs(tree: &ConstTree, out: &mut BTreeSet<ItemId>) {
    match tree {
        ConstTree::Global {
            target: GlobalReference::Function(target),
            ..
        } => {
            out.insert(target.item);
        }
        ConstTree::Aggregate(items)
        | ConstTree::Slice(items)
        | ConstTree::ConstSlot {
            elements: items, ..
        } => {
            for item in items {
                collect_const_fn_refs(item, out);
            }
        }
        ConstTree::Variant { fields, .. } => {
            for field in fields {
                collect_const_fn_refs(field, out);
            }
        }
        ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
            collect_const_fn_refs(inner, out);
        }
        _ => {}
    }
}

fn collect_all_adt_defs_in_ty_memo(
    table: &TypeTable,
    ty: TypeId,
    seen: &mut HashSet<TypeId>,
    out: &mut TrackedSet<DefinitionId>,
) {
    if out.is_all() || !seen.insert(ty) {
        return;
    }
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        if let Some(def) = adt_def_of(table, cur) {
            out.insert(def);
        }
        let Some(desc) = table.get(cur) else {
            continue;
        };
        for_each_type_child(&desc.kind, |child, _| {
            if seen.insert(child) {
                stack.push(child);
            }
        });
    }
}

/// Calls `f(child_ty, is_by_value_edge)` for every outgoing edge of `kind` in `TypeTable::visit_types`.
fn for_each_type_child(kind: &TypeKind, mut f: impl FnMut(TypeId, bool)) {
    match kind {
        TypeKind::Tuple(elements) => {
            for &elem in elements {
                f(elem, true);
            }
        }
        TypeKind::Array { element, .. } | TypeKind::Slice(element) | TypeKind::Pattern(element) => {
            f(*element, true);
        }
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            f(*pointee, false);
        }
        TypeKind::Adt { args, kind, .. } => {
            match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for field in fields {
                        f(field.ty, true);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants {
                        for field in &variant.fields {
                            f(field.ty, true);
                        }
                    }
                }
                AdtKind::Opaque => {}
            }
            for &arg in args {
                f(arg, false);
            }
        }
        TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
            for &upvar in upvars {
                f(upvar, true);
            }
        }
        TypeKind::Coroutine(coro) => {
            for saved in coro.saved_locals.iter() {
                f(saved.ty, true);
            }
            for &upvar in &coro.upvars {
                f(upvar, true);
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

/// Precomputed reverse-reachability index for one `TypeTable` against a fixed set of arena
/// candidate `DefinitionId`s. Turns repeated per-op/per-value `TypeTable::visit_types` walks into
/// O(1) slice lookups with mathematically identical answers.
pub(super) struct TableReachIndex {
    id_to_idx: HashMap<TypeId, usize>,
    reaches_defs: Vec<Vec<u32>>,
    array_defs: Vec<Vec<u32>>,
    vec_by_val_defs: Vec<Vec<u32>>,
    holder_vec_entries: Vec<Vec<(u32, DefinitionId, u32)>>,
}

impl TableReachIndex {
    fn build(types: &TypeTable, candidate_defs: &[DefinitionId]) -> Self {
        let n = types.len();
        let k = candidate_defs.len();

        let mut id_to_idx: HashMap<TypeId, usize> = HashMap::with_capacity(n);
        for (i, d) in types.iter().enumerate() {
            id_to_idx.insert(d.id, i);
        }
        let mut def_to_cidx: HashMap<DefinitionId, usize> = HashMap::with_capacity(k);
        for (ci, &def) in candidate_defs.iter().enumerate() {
            def_to_cidx.insert(def, ci);
        }

        let mut rev_with_args: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut rev_by_val: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut adt_seeds: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut vec_seeds: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut array_nodes: Vec<(usize, usize)> = Vec::new();
        let mut holder_vec_entries: Vec<Vec<(u32, DefinitionId, u32)>> = vec![Vec::new(); n];

        for (i, desc) in types.iter().enumerate() {
            for_each_type_child(&desc.kind, |child_ty, by_val| {
                if let Some(&cidx) = id_to_idx.get(&child_ty) {
                    rev_with_args[cidx].push(i);
                    if by_val {
                        rev_by_val[cidx].push(i);
                    }
                }
            });
            if let Some(def) = adt_def_of(types, desc.id) {
                if let Some(&ci) = def_to_cidx.get(&def) {
                    adt_seeds[ci].push(i);
                }
            }
            if let Some(def) = vec_elem_def(types, desc.id) {
                if let Some(&ci) = def_to_cidx.get(&def) {
                    vec_seeds[ci].push(i);
                }
            }
            if let Some(TypeKind::Array { element, .. }) =
                types.get(types.peeled(desc.id)).map(|d| &d.kind)
            {
                if let Some(&elem_idx) = id_to_idx.get(element) {
                    array_nodes.push((i, elem_idx));
                }
            }
            let base = value::pointee_of(types, desc.id).unwrap_or(desc.id);
            let peeled = types.peeled(base);
            if let Some(TypeKind::Adt {
                def,
                kind: AdtKind::Struct { fields, .. },
                ..
            }) = types.get(peeled).map(|d| &d.kind)
            {
                for (fi, field) in fields.iter().enumerate() {
                    if let Some(elem_def) = vec_elem_def(types, field.ty) {
                        if let Some(&ci) = def_to_cidx.get(&elem_def) {
                            holder_vec_entries[i].push((ci as u32, *def, fi as u32));
                        }
                    }
                }
            }
        }

        let mut reaches_defs: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut array_defs: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut vec_by_val_defs: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut stamp: Vec<u32> = vec![0; n];
        let mut cur_stamp: u32 = 0;
        let mut stack: Vec<usize> = Vec::new();
        let mut array_seeds: Vec<usize> = Vec::new();

        let rev_bfs = |seeds: &[usize],
                       rev_adj: &[Vec<usize>],
                       stamp: &mut [u32],
                       cur_stamp: &mut u32,
                       stack: &mut Vec<usize>,
                       ci: u32,
                       out: &mut [Vec<u32>]|
         -> u32 {
            if *cur_stamp == u32::MAX {
                stamp.fill(0);
                *cur_stamp = 0;
            }
            *cur_stamp += 1;
            let s_val = *cur_stamp;
            stack.clear();
            for &s in seeds {
                if stamp[s] != s_val {
                    stamp[s] = s_val;
                    stack.push(s);
                }
            }
            while let Some(u) = stack.pop() {
                out[u].push(ci);
                for &p in &rev_adj[u] {
                    if stamp[p] != s_val {
                        stamp[p] = s_val;
                        stack.push(p);
                    }
                }
            }
            s_val
        };

        for ci in 0..k {
            let ci_u32 = ci as u32;
            if !adt_seeds[ci].is_empty() {
                let reach_stamp = rev_bfs(
                    &adt_seeds[ci],
                    &rev_with_args,
                    &mut stamp,
                    &mut cur_stamp,
                    &mut stack,
                    ci_u32,
                    &mut reaches_defs,
                );
                array_seeds.clear();
                for &(arr_idx, elem_idx) in &array_nodes {
                    if stamp[elem_idx] == reach_stamp {
                        array_seeds.push(arr_idx);
                    }
                }
                if !array_seeds.is_empty() {
                    rev_bfs(
                        &array_seeds,
                        &rev_with_args,
                        &mut stamp,
                        &mut cur_stamp,
                        &mut stack,
                        ci_u32,
                        &mut array_defs,
                    );
                }
            }
            if !vec_seeds[ci].is_empty() {
                rev_bfs(
                    &vec_seeds[ci],
                    &rev_by_val,
                    &mut stamp,
                    &mut cur_stamp,
                    &mut stack,
                    ci_u32,
                    &mut vec_by_val_defs,
                );
            }
        }

        Self {
            id_to_idx,
            reaches_defs,
            array_defs,
            vec_by_val_defs,
            holder_vec_entries,
        }
    }

    pub(super) fn defs_reached_by(&self, ty: TypeId) -> &[u32] {
        self.id_to_idx
            .get(&ty)
            .map_or(&[], |&idx| self.reaches_defs[idx].as_slice())
    }

    pub(super) fn array_defs_reached_by(&self, ty: TypeId) -> &[u32] {
        self.id_to_idx
            .get(&ty)
            .map_or(&[], |&idx| self.array_defs[idx].as_slice())
    }

    pub(super) fn vec_defs_by_value(&self, ty: TypeId) -> &[u32] {
        self.id_to_idx
            .get(&ty)
            .map_or(&[], |&idx| self.vec_by_val_defs[idx].as_slice())
    }

    pub(super) fn holder_vec_entries(&self, ty: TypeId) -> &[(u32, DefinitionId, u32)] {
        self.id_to_idx
            .get(&ty)
            .map_or(&[], |&idx| self.holder_vec_entries[idx].as_slice())
    }

    pub(super) fn func_mentioned_mask(&self, func: &Func, num_candidates: usize) -> Vec<bool> {
        let mut mask = vec![false; num_candidates];
        for ty in func
            .values
            .iter()
            .map(|v| v.ty)
            .chain(func.cells.iter().map(|c| c.ty))
        {
            for &ci in self.defs_reached_by(ty) {
                mask[ci as usize] = true;
            }
        }
        mask
    }
}

/// Lazily builds at most one [`TableReachIndex`] per distinct borrowed `TypeTable` allocation.
pub(super) struct ReachIndexCache<'a, 't> {
    candidate_defs: &'a [DefinitionId],
    by_table: HashMap<TypeTableKey<'t>, TableReachIndex>,
}

impl<'a, 't> ReachIndexCache<'a, 't> {
    pub(super) fn new(candidate_defs: &'a [DefinitionId]) -> Self {
        Self {
            candidate_defs,
            by_table: HashMap::new(),
        }
    }

    pub(super) fn get(&mut self, types: &'t TypeTable) -> &TableReachIndex {
        let key = TypeTableKey::of(types);
        self.by_table
            .entry(key)
            .or_insert_with(|| TableReachIndex::build(types, self.candidate_defs))
    }
}

pub(super) fn adt_def_of(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, .. }) => Some(*def),
        _ => None,
    }
}

pub(super) fn slice_elem_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let pt = value::pointee_of(table, ty)?;
    match table.get(table.peeled(pt)).map(|d| &d.kind) {
        Some(TypeKind::Slice(elem)) => adt_def_of(table, *elem),
        _ => None,
    }
}

pub(super) fn vec_elem_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let elem = global_vec_elem_ty(table, ty)?;
    adt_def_of(table, elem)
}

pub(super) fn vec_ref_elem_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let pt = value::pointee_of(table, ty)?;
    vec_elem_def(table, pt)
}

/// If `ty` is a struct (or `&Struct`/`&mut Struct`) having a field of type `Vec<Elem, Global>`,
/// returns `(struct_def, field_idx)` for all such fields.
pub(super) fn holder_vec_fields(
    table: &TypeTable,
    ty: TypeId,
    elem_def: DefinitionId,
) -> Vec<(DefinitionId, u32)> {
    let base = value::pointee_of(table, ty).unwrap_or(ty);
    let peeled = table.peeled(base);
    let mut out = Vec::new();
    if let Some(TypeKind::Adt {
        def,
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = table.get(peeled).map(|d| &d.kind)
    {
        for (fi, field) in fields.iter().enumerate() {
            if vec_elem_def(table, field.ty) == Some(elem_def) {
                out.push((*def, fi as u32));
            }
        }
    }
    out
}

pub(super) fn is_unsigned_index_ty(table: &TypeTable, ty: TypeId) -> Option<u32> {
    match table.int_info(table.peeled(ty)) {
        Some((false, bits)) if bits >= 16 => Some(bits),
        _ => None,
    }
}

pub(super) fn is_unsigned_vec_ty(table: &TypeTable, ty: TypeId) -> Option<u32> {
    let elem = global_vec_elem_ty(table, ty)?;
    is_unsigned_index_ty(table, elem)
}

pub(super) fn width_max(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

pub(super) fn peel_copy_move_local(
    func: &Func,
    defs: &[Option<(RBlockId, usize)>],
    mut v: ValueId,
) -> ValueId {
    for _ in 0..8 {
        let Some((b, i)) = defs[v.0 as usize] else {
            // Single-predecessor block parameter passed from an edge arg (e.g. `Goto(b, [agg])`).
            let mut inc: Option<ValueId> = None;
            let mut unique = true;
            for blk in &func.blocks {
                for (target, args) in blk.term.edges() {
                    if let Some(pos) = func.blocks[target].params.iter().position(|&p| p == v) {
                        if let Some(&arg) = args.get(pos) {
                            if inc.is_some_and(|prev| prev != arg) {
                                unique = false;
                            }
                            inc = Some(arg);
                        }
                    }
                }
            }
            if unique {
                if let Some(arg) = inc {
                    if arg != v {
                        v = arg;
                        continue;
                    }
                }
            }
            break;
        };
        let Some(def_op) = func.blocks[b].op(i) else {
            break;
        };
        match def_op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = s,
            OpKind::CellLoad(c) => {
                // Single-store, non-borrowed temporary cell (`let tmp = Elem { ... }; vec.push(tmp)`).
                let mut stored: Option<ValueId> = None;
                let mut ok = true;
                for blk in &func.blocks {
                    for op in blk.all_ops() {
                        match &op.kind {
                            OpKind::CellStore { cell, v: sv } if *cell == c => {
                                if stored.is_some() {
                                    ok = false;
                                }
                                stored = Some(*sv);
                            }
                            OpKind::BorrowView {
                                root: Root::Cell(bc),
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Cell(bc),
                                ..
                            } if *bc == c => {
                                ok = false;
                            }
                            _ => {}
                        }
                    }
                }
                if ok {
                    if let Some(sv) = stored {
                        v = sv;
                        continue;
                    }
                }
                break;
            }
            _ => break,
        }
    }
    v
}

pub(super) fn is_empty_vec_val(
    func: &Func,
    defs: &[Option<(RBlockId, usize)>],
    v: ValueId,
) -> bool {
    let p = peel_copy_move_local(func, defs, v);
    let Some((b, i)) = defs[p.0 as usize] else {
        return false;
    };
    func.blocks[b].op(i).is_some_and(|op| {
        matches!(
            op.kind,
            OpKind::Call {
                semantic: CallSemantic::Standard(
                    StandardOperation::VecNew
                        | StandardOperation::NativeVecNew
                        | StandardOperation::VecWithCapacity
                        | StandardOperation::NativeVecWithCapacity
                ),
                ..
            }
        )
    })
}

pub(super) fn propagate_cell_borrows(
    func: &Func,
    doms: &Dominators,
    cell_borrows: &mut BTreeMap<ValueId, CellId>,
) {
    for &bid in &doms.rpo {
        for op in func.blocks[bid].all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) => {
                    if let Some(&cid) = cell_borrows.get(s) {
                        cell_borrows.insert(res, cid);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    ..
                } if matches!(path.as_slice(), [] | [Proj::Deref]) => {
                    if let Some(&cid) = cell_borrows.get(s) {
                        cell_borrows.insert(res, cid);
                    }
                }
                _ => {}
            }
        }
    }
}
