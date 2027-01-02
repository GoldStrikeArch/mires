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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{
    BlockTarget, CellId, Dominators, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root,
    ValueId,
};
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    AssertMessage, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree,
    CoroutineDesugaring, CoroutineKind, CoroutineSource, DefinitionId, DropGlue, GlobalReference,
    ItemId, StandardOperation, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, EnumTagLayout, FieldKey, HeapAllocator, IntWidth, LayoutShape, StructCandidate,
    TypeId, TypeKind, TypeTable,
};
use mires_object::object::ItemKind;

use crate::analysis::heap::{self, global_vec_elem_ty, is_global_vec_ty, HeapPlan};
use crate::analysis::reach::{self, InterceptedOpPolicy, ReachPolicy};
use crate::analysis::type_escape::TrackedSet;
use crate::item::{JsName, LinkItem};
use crate::link::compile::phase_c_cache::PhaseCAnalysesMemCache;
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::native_types::NativeBody;
use crate::ptr_key::TypeTableKey;

use self::fixpoint::{CandidateFieldKind, ElemCtorSummary};
use self::monotone_vec::MonotoneFuncBoundaryFlags;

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
    /// Optional per-function cached local summaries aligned 1-to-1 with `live_items`.
    pub local_facts: Option<Vec<Arc<ArenaFuncLocalFacts>>>,
}

#[derive(Default)]
pub(super) struct BoundsRunMeta {
    pub(super) stage1_candidate_defs: BTreeSet<DefinitionId>,
    pub(super) stage1_touching_fns: BTreeSet<JsName>,
    pub(super) stage2_param_callees: BTreeSet<ItemId>,
    pub(super) stage2_param_callers: BTreeSet<JsName>,
}

/// Pure per-function local summary extracted once per `(Func, Interns)` and cached in
/// [`PhaseCAnalysesMemCache`] across warm daemon links.
#[derive(Clone, Debug)]
pub(crate) struct ArenaFuncLocalFacts {
    item: ItemId,
    direct_callee_items: Vec<ItemId>,
    direct_callee_names: Vec<JsName>,
    drop_glue_items: Vec<ItemId>,
    drop_glue_names: Vec<JsName>,
    const_fn_refs: Vec<ItemId>,
    non_std_direct_calls: Vec<ItemId>,
    std_direct_calls: Vec<(ItemId, StandardOperation)>,
    arena_candidates: Vec<(DefinitionId, BTreeMap<u32, CandidateFieldKind>)>,
    arena_candidate_conflicts: Vec<DefinitionId>,
    vec_elem_defs: Vec<DefinitionId>,
    ctor_summary: Option<ElemCtorSummary>,
    monotone_flags: MonotoneFuncBoundaryFlags,
    return_vec_len: Option<ReturnVecLen>,
    return_vec_elem_bound: Option<ReturnVecElemBound>,
    slice_param_pairs: Vec<(usize, usize)>,
    touches_slice_field_adt: bool,
    /// Content digest covering every IR reachability/trust/candidate-relevant fact of `func`.
    reach_and_shape_hash: Hash128,
    /// Fail-closed arena-skeleton digest covering every IR op, CFG edge, sensitive scalar
    /// constant, and reachable type descriptor that any pass in `analysis::arena` can observe
    /// (ignoring `OriginId`, `CallerLocation`, `ConstTree::Str` text, and non-sensitive scalar
    /// literals that cannot flow into arena/index/branch/call/return-len semantics).
    bounds_skeleton_hash: Hash128,
}

/// Whole-program bounds analysis snapshot cached in [`PhaseCAnalysesMemCache`] to enable
/// fail-closed O(|changed_fns|) incremental reuse on 1-line edits.
#[derive(Clone, Debug)]
pub(crate) struct BoundsSnapshot {
    pub(crate) fn_digests: BTreeMap<JsName, (Hash128, Hash128)>,
    pub(crate) fn_skeleton_digests: BTreeMap<JsName, Hash128>,
    pub(crate) facts: ProgramBoundsFacts,
    pub(crate) stage1_candidate_defs: BTreeSet<DefinitionId>,
    pub(crate) stage1_touching_fns: BTreeSet<JsName>,
    pub(crate) stage2_param_callees: BTreeSet<ItemId>,
    pub(crate) stage2_param_callers: BTreeSet<JsName>,
    pub(crate) fn_reach_sigs: BTreeMap<JsName, Hash128>,
    pub(crate) fn_item_ids: BTreeMap<JsName, ItemId>,
    pub(crate) user_item_names: BTreeSet<JsName>,
    pub(crate) duplicate_item_ids: BTreeSet<ItemId>,
    pub(crate) poisoned_all: bool,
    pub(crate) has_nonempty_slice_adt_candidate: bool,
}

impl ArenaFuncLocalFacts {
    pub(crate) fn estimate_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>()
            .saturating_add(self.direct_callee_items.len().saturating_mul(32))
            .saturating_add(self.drop_glue_items.len().saturating_mul(32))
            .saturating_add(self.const_fn_refs.len().saturating_mul(32))
            .saturating_add(self.non_std_direct_calls.len().saturating_mul(32))
            .saturating_add(self.std_direct_calls.len().saturating_mul(40))
            .saturating_add(self.arena_candidates.len().saturating_mul(96))
            .saturating_add(self.arena_candidate_conflicts.len().saturating_mul(16))
            .saturating_add(self.vec_elem_defs.len().saturating_mul(16))
            .saturating_add(self.slice_param_pairs.len().saturating_mul(16));
        for n in self
            .direct_callee_names
            .iter()
            .chain(self.drop_glue_names.iter())
        {
            total = total.saturating_add(n.as_str().len() + std::mem::size_of::<JsName>());
        }
        total.max(64)
    }
}

impl BoundsSnapshot {
    pub(crate) fn estimate_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(self.fn_digests.len().saturating_mul(80))
            .saturating_add(self.fn_skeleton_digests.len().saturating_mul(64))
            .saturating_add(self.fn_reach_sigs.len().saturating_mul(64))
            .saturating_add(self.fn_item_ids.len().saturating_mul(64))
            .saturating_add(self.user_item_names.len().saturating_mul(48))
            .saturating_add(self.stage1_touching_fns.len().saturating_mul(48))
            .saturating_add(self.stage2_param_callers.len().saturating_mul(48))
            .saturating_add(self.facts.arenas.len().saturating_mul(256))
            .saturating_add(self.facts.return_vec_len.len().saturating_mul(96))
            .saturating_add(
                self.facts
                    .static_array_small_elems
                    .len()
                    .saturating_mul(512),
            )
            .max(256)
    }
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
    let filtered_live = filter_live_items(table, funcs, live, opts, heap, None);

    // 2. Immutable static unsigned scalar array bounds & lengths.
    static_arrays::collect_static_array_bounds(table, &filtered_live, &mut facts);

    // 3. Gather live function metadata, trust boundaries, and completeness.
    let program = gather_live_program(
        table,
        funcs,
        native_bodies,
        &filtered_live,
        opts,
        heap,
        None,
    );

    // 4. Stage 1: Whole-program monotone-arena & monotone-length-Vec discovery & verification.
    if !program.poisoned_defs.is_all() {
        fixpoint::analyze_arenas(&program, &mut facts, None);
        monotone_vec::analyze_monotone_len_vecs(&program, &mut facts, None);
    }

    // 5. Stage 2: Interprocedural return-length, return-elem-bound, param-arena,
    //    equal-slice-length, and closed-world non-empty ADT slice-field summaries
    //    (never fed back into Stage 1!).
    return_len::analyze_return_vec_lens(&program, &mut facts);
    return_len::analyze_return_vec_elem_bounds(&program, &mut facts);
    if !program.poisoned_defs.is_all() {
        return_len::analyze_nonempty_adt_slice_fields(&program, &mut facts);
    }
    param_bounds::analyze_param_arena_indices(&program, &mut facts, None);
    param_bounds::analyze_param_slice_eq_len(&program, &mut facts, None);

    facts
}

fn is_slice_like_adt_field_ty(types: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if desc.layout.is_zst() {
        return false;
    }
    match &desc.kind {
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => matches!(
            types.get(types.peeled(*pointee)).map(|d| &d.kind),
            Some(TypeKind::Slice(_))
        ),
        TypeKind::Adt {
            args,
            kind: AdtKind::Struct { meta, .. },
            ..
        } => match meta.candidate {
            StructCandidate::Vec(HeapAllocator::Global) => true,
            StructCandidate::Box(HeapAllocator::Global)
            | StructCandidate::Rc(HeapAllocator::Global)
            | StructCandidate::Arc(HeapAllocator::Global) => args.first().is_some_and(|&p| {
                matches!(
                    types.get(types.peeled(p)).map(|d| &d.kind),
                    Some(TypeKind::Slice(_))
                )
            }),
            _ => false,
        },
        _ => false,
    }
}

fn func_touches_slice_field_adt(func: &Func, types: &TypeTable) -> bool {
    let mut seen: HashSet<TypeId> = HashSet::new();
    let mut stack: Vec<TypeId> = Vec::new();
    for ty in func
        .sig
        .arguments
        .iter()
        .copied()
        .chain(std::iter::once(func.sig.result))
        .chain(func.values.iter().map(|v| v.ty))
        .chain(func.cells.iter().map(|c| c.ty))
    {
        if seen.insert(ty) {
            stack.push(ty);
        }
    }
    while let Some(cur) = stack.pop() {
        let Some(desc) = types.get(cur) else {
            continue;
        };
        if let TypeKind::Adt { kind, .. } = &desc.kind {
            match kind {
                AdtKind::Struct { fields, .. } => {
                    if fields
                        .iter()
                        .any(|f| is_slice_like_adt_field_ty(types, f.ty))
                    {
                        return true;
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    if variants.iter().any(|v| {
                        v.fields
                            .iter()
                            .any(|f| is_slice_like_adt_field_ty(types, f.ty))
                    }) {
                        return true;
                    }
                }
                AdtKind::Union { .. } | AdtKind::Opaque => {}
            }
        }
        for_each_type_child(&desc.kind, |child, _| {
            if seen.insert(child) {
                stack.push(child);
            }
        });
    }
    false
}

fn hash_str_lp(h: &mut Hasher128, s: &str) {
    h.write(&(s.len() as u64).to_le_bytes());
    h.write(s.as_bytes());
}

fn hash_item_id(h: &mut Hasher128, id: ItemId) {
    h.write(&id.definition.crate_id.to_le_bytes());
    h.write(&id.definition.local_hash.to_le_bytes());
    h.write(&id.instantiation.to_le_bytes());
}

fn hash_const_tree_symbols(h: &mut Hasher128, tree: &ConstTree, interns: &Interns) {
    let mut stack = vec![tree];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Unit => h.write(&[0]),
            ConstTree::Scalar { bits, .. } => {
                h.write(&[1]);
                h.write(&bits.to_le_bytes());
            }
            ConstTree::Str(_) => {
                // `analysis::arena` never inspects string literal contents (neither `static_arrays`
                // nor `gather_live_program` nor Stage 1/2 reads `ConstTree::Str` text).
                h.write(&[2]);
            }
            ConstTree::Aggregate(xs) => {
                h.write(&[3]);
                h.write(&(xs.len() as u64).to_le_bytes());
                for x in xs.iter().rev() {
                    stack.push(x);
                }
            }
            ConstTree::Variant { variant, fields } => {
                h.write(&[4]);
                h.write(&variant.0.to_le_bytes());
                h.write(&(fields.len() as u64).to_le_bytes());
                for x in fields.iter().rev() {
                    stack.push(x);
                }
            }
            ConstTree::Reference(inner) => {
                h.write(&[5]);
                stack.push(inner);
            }
            ConstTree::Slice(xs) => {
                h.write(&[6]);
                h.write(&(xs.len() as u64).to_le_bytes());
                for x in xs.iter().rev() {
                    stack.push(x);
                }
            }
            ConstTree::Global { target, offset } => {
                h.write(&[7]);
                match target {
                    GlobalReference::Function(f) => {
                        h.write(&[0]);
                        hash_item_id(h, f.item);
                        if let Some(s) = interns.str(f.link_name) {
                            hash_str_lp(h, s);
                        }
                    }
                    GlobalReference::Static(st) => {
                        h.write(&[1]);
                        h.write(&st.definition.crate_id.to_le_bytes());
                        h.write(&st.definition.local_hash.to_le_bytes());
                        if let Some(s) = interns.str(st.link_name) {
                            hash_str_lp(h, s);
                        }
                    }
                    GlobalReference::Type(ty) => {
                        h.write(&[2]);
                        h.write(&ty.0.to_le_bytes());
                    }
                }
                h.write(&offset.to_le_bytes());
            }
            ConstTree::Address(a) => {
                h.write(&[8]);
                h.write(&a.to_le_bytes());
            }
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => {
                h.write(&[9]);
                h.write(&concrete.0.to_le_bytes());
                if let Some(s) = interns.str(*vtable) {
                    hash_str_lp(h, s);
                }
                stack.push(data);
            }
            ConstTree::SliceAddress { address, length } => {
                h.write(&[10]);
                h.write(&address.to_le_bytes());
                h.write(&length.to_le_bytes());
            }
            ConstTree::StaticField { target, .. } => {
                h.write(&[11]);
                h.write(&target.definition.crate_id.to_le_bytes());
                h.write(&target.definition.local_hash.to_le_bytes());
                if let Some(s) = interns.str(target.link_name) {
                    hash_str_lp(h, s);
                }
            }
            ConstTree::StaticSlice {
                target,
                start,
                length,
                ..
            } => {
                h.write(&[12]);
                h.write(&target.definition.crate_id.to_le_bytes());
                h.write(&target.definition.local_hash.to_le_bytes());
                if let Some(s) = interns.str(target.link_name) {
                    hash_str_lp(h, s);
                }
                h.write(&start.to_le_bytes());
                h.write(&length.to_le_bytes());
            }
            ConstTree::ConstSlot { index, elements } => {
                h.write(&[13]);
                h.write(&index.to_le_bytes());
                h.write(&(elements.len() as u64).to_le_bytes());
                for x in elements.iter().rev() {
                    stack.push(x);
                }
            }
        }
    }
}

/// Extracts all per-function local bounds facts from `(func, interns)` in one self-contained pass.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass per-function bounds fact extraction keeping reachability hash and facts in sync"
)]
pub(crate) fn extract_func_local_facts(func: &Func, interns: &Interns) -> ArenaFuncLocalFacts {
    let types = &interns.types;
    let mut direct_callee_items: Vec<ItemId> = Vec::new();
    let mut direct_callee_names: Vec<JsName> = Vec::new();
    let mut drop_glue_items: Vec<ItemId> = Vec::new();
    let mut drop_glue_names: Vec<JsName> = Vec::new();
    let mut const_fn_refs: BTreeSet<ItemId> = BTreeSet::new();
    let mut non_std_direct_calls: Vec<ItemId> = Vec::new();
    let mut std_direct_calls: Vec<(ItemId, StandardOperation)> = Vec::new();

    let mut reach_h = Hasher128::new();
    reach_h.write(b"mires.arena.fn_reach.v1\0");
    hash_item_id(&mut reach_h, func.item);

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    reach_h.write(&[1]);
                    match callee {
                        RCallee::Direct { item, link_name } => {
                            reach_h.write(&[0]);
                            hash_item_id(&mut reach_h, *item);
                            direct_callee_items.push(*item);
                            if let Some(s) = interns.str(*link_name) {
                                hash_str_lp(&mut reach_h, s);
                                direct_callee_names.push(JsName::new(s.to_owned()));
                            }
                            match semantic {
                                CallSemantic::Standard(std_op) => {
                                    reach_h.write(&[1]);
                                    reach_h.write(&(*std_op as u16).to_le_bytes());
                                    std_direct_calls.push((*item, *std_op));
                                }
                                _ => {
                                    reach_h.write(&[2]);
                                    non_std_direct_calls.push(*item);
                                }
                            }
                        }
                        RCallee::Foreign { symbol, .. } => {
                            reach_h.write(&[1]);
                            if let Some(s) = interns.str(*symbol) {
                                hash_str_lp(&mut reach_h, s);
                            }
                        }
                        RCallee::Runtime { member, .. } => {
                            reach_h.write(&[2]);
                            if let Some(s) = interns.str(*member) {
                                hash_str_lp(&mut reach_h, s);
                            }
                        }
                        RCallee::Indirect { signature, .. } => {
                            reach_h.write(&[3]);
                            reach_h.write(&signature.0.to_le_bytes());
                        }
                        RCallee::Virtual { slot, receiver } => {
                            reach_h.write(&[4]);
                            reach_h.write(&slot.to_le_bytes());
                            reach_h.write(&receiver.0.to_le_bytes());
                        }
                        RCallee::Nop => reach_h.write(&[5]),
                    }
                    if let CallSemantic::Host(payload) = semantic {
                        reach_h.write(&[9]);
                        for (_, helper) in payload.helpers() {
                            hash_item_id(&mut reach_h, helper.item);
                            if let Some(s) = interns.str(helper.link_name) {
                                hash_str_lp(&mut reach_h, s);
                            }
                        }
                    }
                }
                OpKind::Drop { glue, .. } => {
                    reach_h.write(&[2]);
                    match glue {
                        DropGlue::None => reach_h.write(&[0]),
                        DropGlue::Direct(target) => {
                            reach_h.write(&[1]);
                            hash_item_id(&mut reach_h, target.item);
                            drop_glue_items.push(target.item);
                            if let Some(s) = interns.str(target.link_name) {
                                hash_str_lp(&mut reach_h, s);
                                drop_glue_names.push(JsName::new(s.to_owned()));
                            }
                        }
                        DropGlue::Dynamic => reach_h.write(&[2]),
                    }
                }
                OpKind::Const(tree) => {
                    collect_const_fn_refs(tree, &mut const_fn_refs);
                    if !matches!(tree, ConstTree::Unit | ConstTree::Scalar { .. }) {
                        reach_h.write(&[3]);
                        hash_const_tree_symbols(&mut reach_h, tree, interns);
                    }
                }
                OpKind::Host { payload, .. } => {
                    reach_h.write(&[4]);
                    for (_, helper) in payload.helpers() {
                        hash_item_id(&mut reach_h, helper.item);
                        if let Some(s) = interns.str(helper.link_name) {
                            hash_str_lp(&mut reach_h, s);
                        }
                    }
                }
                OpKind::Intrinsic { name, fallback, .. } => {
                    reach_h.write(&[5]);
                    if let Some(s) = interns.str(*name) {
                        hash_str_lp(&mut reach_h, s);
                    }
                    if let Some(fb) = fallback {
                        hash_item_id(&mut reach_h, fb.item);
                        if let Some(s) = interns.str(fb.link_name) {
                            hash_str_lp(&mut reach_h, s);
                        }
                    }
                }
                OpKind::Cast {
                    kind:
                        CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::DynUpcast { .. }
                        | CastKind::PointerWithExposedProvenance,
                    from,
                    to,
                    ..
                } => {
                    reach_h.write(&[6]);
                    reach_h.write(&from.0.to_le_bytes());
                    reach_h.write(&to.0.to_le_bytes());
                }
                OpKind::VtableEq { vtable, .. } => {
                    reach_h.write(&[7]);
                    if let Some(s) = interns.str(*vtable) {
                        hash_str_lp(&mut reach_h, s);
                    }
                }
                _ => {}
            }
        }
    }

    direct_callee_items.sort_unstable();
    direct_callee_items.dedup();
    direct_callee_names.sort();
    direct_callee_names.dedup();
    drop_glue_items.sort_unstable();
    drop_glue_items.dedup();
    drop_glue_names.sort();
    drop_glue_names.dedup();
    non_std_direct_calls.sort_unstable();
    non_std_direct_calls.dedup();
    std_direct_calls.sort_by_key(|&(id, op)| (id, op as u16));
    std_direct_calls.dedup();

    let (arena_candidates, arena_candidate_conflicts) =
        fixpoint::scan_func_arena_candidates(func, types);

    let mut vec_elem_defs: Vec<DefinitionId> = Vec::new();
    for ty in func
        .values
        .iter()
        .map(|v| v.ty)
        .chain(func.cells.iter().map(|c| c.ty))
    {
        if let Some(def) = vec_elem_def(types, ty).or_else(|| vec_ref_elem_def(types, ty)) {
            vec_elem_defs.push(def);
        }
    }
    vec_elem_defs.sort_unstable();
    vec_elem_defs.dedup();

    let ctor_summary = adt_def_of(types, func.sig.result)
        .and_then(|elem_def| fixpoint::try_summarize_elem_ctor(func, types, elem_def));
    let monotone_flags = monotone_vec::scan_func_monotone_boundary_flags(func, interns);
    let return_vec_len = if is_global_vec_ty(types, func.sig.result) {
        return_len::summarize_return_vec_len(func, types)
    } else {
        None
    };
    let return_vec_elem_bound = return_len::summarize_return_vec_elem_bound(func, interns);

    let slice_params: Vec<usize> = func
        .params()
        .iter()
        .enumerate()
        .filter_map(|(pi, &pv)| {
            let pty = func.values[pv].ty;
            let pt = value::pointee_of(types, pty)?;
            matches!(
                types.get(types.peeled(pt)).map(|d| &d.kind),
                Some(TypeKind::Slice(_))
            )
            .then_some(pi)
        })
        .collect();
    let mut slice_param_pairs = Vec::new();
    for i in 0..slice_params.len() {
        for j in (i + 1)..slice_params.len() {
            slice_param_pairs.push((slice_params[i], slice_params[j]));
        }
    }

    let touches_slice_field_adt = func_touches_slice_field_adt(func, types);

    reach_h.write(&[monotone_flags.bits(), u8::from(touches_slice_field_adt)]);
    reach_h.write(&(slice_param_pairs.len() as u64).to_le_bytes());
    for &(a, b) in &slice_param_pairs {
        reach_h.write(&(a as u64).to_le_bytes());
        reach_h.write(&(b as u64).to_le_bytes());
    }
    reach_h.write(&(vec_elem_defs.len() as u64).to_le_bytes());
    for def in &vec_elem_defs {
        reach_h.write(&def.crate_id.to_le_bytes());
        reach_h.write(&def.local_hash.to_le_bytes());
    }
    reach_h.write(&(arena_candidates.len() as u64).to_le_bytes());
    for (def, fields) in &arena_candidates {
        reach_h.write(&def.crate_id.to_le_bytes());
        reach_h.write(&def.local_hash.to_le_bytes());
        reach_h.write(&(fields.len() as u64).to_le_bytes());
        for (&fi, &k) in fields {
            reach_h.write(&fi.to_le_bytes());
            match k {
                CandidateFieldKind::Scalar { bits } => {
                    reach_h.write(&[0]);
                    reach_h.write(&bits.to_le_bytes());
                }
                CandidateFieldKind::VecIdx { bits } => {
                    reach_h.write(&[1]);
                    reach_h.write(&bits.to_le_bytes());
                }
            }
        }
    }
    reach_h.write(&(arena_candidate_conflicts.len() as u64).to_le_bytes());
    for def in &arena_candidate_conflicts {
        reach_h.write(&def.crate_id.to_le_bytes());
        reach_h.write(&def.local_hash.to_le_bytes());
    }
    // Hash entry parameter types so changes to arena/holder parameter shapes always fail closed.
    reach_h.write(&(func.params().len() as u64).to_le_bytes());
    for &pv in func.params() {
        reach_h.write(&func.values[pv].ty.0.to_le_bytes());
    }

    let bounds_skeleton_hash = compute_bounds_skeleton_hash(func, interns);

    ArenaFuncLocalFacts {
        item: func.item,
        direct_callee_items,
        direct_callee_names,
        drop_glue_items,
        drop_glue_names,
        const_fn_refs: const_fn_refs.into_iter().collect(),
        non_std_direct_calls,
        std_direct_calls,
        arena_candidates,
        arena_candidate_conflicts,
        vec_elem_defs,
        ctor_summary,
        monotone_flags,
        return_vec_len,
        return_vec_elem_bound,
        slice_param_pairs,
        touches_slice_field_adt,
        reach_and_shape_hash: reach_h.finish(),
        bounds_skeleton_hash,
    }
}

fn return_val_is_arena_sensitive(func: &Func, types: &TypeTable) -> bool {
    let res_peeled = types.peeled(func.sig.result);
    let Some(res_desc) = types.get(res_peeled) else {
        return true;
    };
    let res_is_plain_scalar = matches!(
        res_desc.kind,
        TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
    );
    if !res_is_plain_scalar {
        return true;
    }
    if is_unsigned_index_ty(types, res_peeled).is_none() {
        return false;
    }
    // An unsigned-index return value can be summarized as `ReturnArenaIndex` only if some entry
    // parameter can refer to a `Vec<Elem>` or holder struct (where `Elem` is an ADT struct).
    // Primitive scalars, `&str`, `()`, and slices/arrays of primitive scalars/str/unit can never
    // carry an `ArenaHandle`; treat all other parameter types conservatively as sensitive.
    let is_plain_scalar_atom = |ty: TypeId| {
        let peeled = types.peeled(ty);
        match types.get(peeled).map(|d| &d.kind) {
            Some(
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
                | TypeKind::Str,
            ) => true,
            Some(TypeKind::Tuple(elems)) => elems.is_empty(),
            _ => false,
        }
    };
    let is_plain_scalar_or_str = |ty: TypeId| {
        let peeled = types.peeled(ty);
        let base = value::pointee_of(types, peeled).map_or(peeled, |pt| types.peeled(pt));
        if is_plain_scalar_atom(base) {
            return true;
        }
        match types.get(base).map(|d| &d.kind) {
            Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => {
                is_plain_scalar_atom(*elem)
            }
            _ => false,
        }
    };
    !func
        .params()
        .iter()
        .all(|&pv| is_plain_scalar_or_str(func.values[pv].ty))
}

fn is_non_sensitive_binary_op(op: BinaryOp) -> bool {
    // Only `Add`/`AddUnchecked`/`Shl`/`ShlUnchecked`/`Lt`/`Gt`/`Eq`/`Ne` are ever inspected by
    // `analysis::arena` for scalar constant operands; fail closed on all `Add*`/`Sub*`/`Shl*`/
    // comparisons/`Offset` as well.
    matches!(
        op,
        BinaryOp::Mul
            | BinaryOp::MulUnchecked
            | BinaryOp::MulWithOverflow
            | BinaryOp::Div
            | BinaryOp::Rem
            | BinaryOp::BitXor
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::Shr
            | BinaryOp::ShrUnchecked
    )
}

fn compute_arena_sensitive_values(func: &Func, types: &TypeTable) -> Vec<bool> {
    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let mut sensitive_vals = vec![false; n_vals];
    let mut sensitive_cells = vec![false; n_cells];
    let mut val_edges: Vec<Vec<ValueId>> = vec![Vec::new(); n_vals];
    let mut val_to_cell: Vec<Vec<CellId>> = vec![Vec::new(); n_vals];
    let mut cell_to_val: Vec<Vec<ValueId>> = vec![Vec::new(); n_cells];
    let mut val_work: Vec<ValueId> = Vec::new();
    let mut cell_work: Vec<CellId> = Vec::new();

    let mark_val = |v: ValueId, sens: &mut [bool], work: &mut Vec<ValueId>| {
        let idx = v.0 as usize;
        if let Some(slot) = sens.get_mut(idx) {
            if !*slot {
                *slot = true;
                work.push(v);
            }
        }
    };
    let mark_cell = |c: CellId, sens: &mut [bool], work: &mut Vec<CellId>| {
        let idx = c.0 as usize;
        if let Some(slot) = sens.get_mut(idx) {
            if !*slot {
                *slot = true;
                work.push(c);
            }
        }
    };

    let record_op = |op: &Op,
                     val_edges: &mut [Vec<ValueId>],
                     val_to_cell: &mut [Vec<CellId>],
                     cell_to_val: &mut [Vec<ValueId>],
                     sensitive_vals: &mut [bool],
                     sensitive_cells: &mut [bool],
                     val_work: &mut Vec<ValueId>,
                     cell_work: &mut Vec<CellId>| match &op.kind {
        OpKind::Const(_) | OpKind::CellAlloc(_) | OpKind::SpillRead(_) => {}
        OpKind::Copy(src) | OpKind::Move(src) => {
            if let Some(res) = op.result {
                if let Some(edges) = val_edges.get_mut(res.0 as usize) {
                    edges.push(*src);
                }
            }
        }
        OpKind::Cast {
            kind:
                CastKind::IntToInt | CastKind::Subtype | CastKind::IntToFloat | CastKind::FloatToFloat,
            v,
            ..
        } => {
            if let Some(res) = op.result {
                if let Some(edges) = val_edges.get_mut(res.0 as usize) {
                    edges.push(*v);
                }
            } else {
                mark_val(*v, sensitive_vals, val_work);
            }
        }
        OpKind::CellLoad(cell) => {
            if let Some(res) = op.result {
                if let Some(cells) = val_to_cell.get_mut(res.0 as usize) {
                    cells.push(*cell);
                }
            }
        }
        OpKind::CellStore { cell, v } => {
            if let Some(vals) = cell_to_val.get_mut(cell.0 as usize) {
                vals.push(*v);
            }
        }
        OpKind::Binary { op: bin_op, .. } if is_non_sensitive_binary_op(*bin_op) => {}
        OpKind::Binary {
            op:
                BinaryOp::Add
                | BinaryOp::AddUnchecked
                | BinaryOp::AddWithOverflow
                | BinaryOp::Sub
                | BinaryOp::SubUnchecked
                | BinaryOp::SubWithOverflow
                | BinaryOp::Shl
                | BinaryOp::ShlUnchecked,
            l,
            r,
            ..
        } => {
            // Pure scalar arithmetic/shift only affects arena/bounds facts when its result flows
            // into a sensitive sink (comparison, branch, assert, call, index, aggregate, sensitive
            // return, etc.). Propagate sensitivity lazily through `val_edges[res]` instead of
            // unconditionally tainting operands like dead-to-arena checksum additions, while
            // keeping comparisons (`Lt`/`Le`/`Gt`/`Ge`/`Eq`/`Ne`/`Cmp`) and `Offset` eagerly
            // sensitive in the catch-all arm below.
            if let Some(res) = op.result {
                if let Some(edges) = val_edges.get_mut(res.0 as usize) {
                    edges.push(*l);
                    edges.push(*r);
                }
            } else {
                mark_val(*l, sensitive_vals, val_work);
                mark_val(*r, sensitive_vals, val_work);
            }
        }
        OpKind::Unary {
            op: UnaryOp::Not | UnaryOp::Neg,
            v,
            ..
        } => {
            if let Some(res) = op.result {
                if let Some(edges) = val_edges.get_mut(res.0 as usize) {
                    edges.push(*v);
                }
            } else {
                mark_val(*v, sensitive_vals, val_work);
            }
        }
        OpKind::BorrowView { root, path, .. }
        | OpKind::RawView { root, path, .. }
        | OpKind::Drop { root, path, .. } => {
            match *root {
                Root::Value(v) => mark_val(v, sensitive_vals, val_work),
                Root::Cell(c) => mark_cell(c, sensitive_cells, cell_work),
            }
            for step in path {
                if let Proj::Index(iv) = *step {
                    mark_val(iv, sensitive_vals, val_work);
                }
            }
        }
        _ => {
            op.kind
                .for_each_use(|v| mark_val(v, sensitive_vals, val_work));
        }
    };

    let ret_sensitive = return_val_is_arena_sensitive(func, types);
    for block in &func.blocks {
        for op in &block.plain_ops {
            record_op(
                op,
                &mut val_edges,
                &mut val_to_cell,
                &mut cell_to_val,
                &mut sensitive_vals,
                &mut sensitive_cells,
                &mut val_work,
                &mut cell_work,
            );
        }
        let connect_target = |target: &BlockTarget, val_edges: &mut [Vec<ValueId>]| {
            let params = &func.blocks[target.block].params;
            for (&param, &arg) in params.iter().zip(target.args.iter()) {
                if let Some(edges) = val_edges.get_mut(param.0 as usize) {
                    edges.push(arg);
                }
            }
        };
        match &block.term {
            RTerm::Goto(target) => connect_target(target, &mut val_edges),
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                mark_val(*scrut, &mut sensitive_vals, &mut val_work);
                for case in cases {
                    connect_target(&case.target, &mut val_edges);
                }
                connect_target(default, &mut val_edges);
            }
            RTerm::Return(Some(v)) => {
                if ret_sensitive {
                    mark_val(*v, &mut sensitive_vals, &mut val_work);
                }
            }
            RTerm::Return(None) | RTerm::Unreachable => {}
            RTerm::Throw(Some(v)) => mark_val(*v, &mut sensitive_vals, &mut val_work),
            RTerm::Throw(None) => {}
            RTerm::Invoke { op, normal, unwind } => {
                record_op(
                    op,
                    &mut val_edges,
                    &mut val_to_cell,
                    &mut cell_to_val,
                    &mut sensitive_vals,
                    &mut sensitive_cells,
                    &mut val_work,
                    &mut cell_work,
                );
                connect_target(normal, &mut val_edges);
                connect_target(unwind, &mut val_edges);
            }
        }
    }

    while !val_work.is_empty() || !cell_work.is_empty() {
        while let Some(v) = val_work.pop() {
            let idx = v.0 as usize;
            for &src in &val_edges[idx] {
                mark_val(src, &mut sensitive_vals, &mut val_work);
            }
            for &c in &val_to_cell[idx] {
                mark_cell(c, &mut sensitive_cells, &mut cell_work);
            }
        }
        while let Some(c) = cell_work.pop() {
            for &v in &cell_to_val[c.0 as usize] {
                mark_val(v, &mut sensitive_vals, &mut val_work);
            }
        }
    }

    sensitive_vals
}

fn hash_int_width_skeleton(h: &mut Hasher128, w: IntWidth) {
    let tag = match w {
        IntWidth::W8 => 0u8,
        IntWidth::W16 => 1,
        IntWidth::W32 => 2,
        IntWidth::W64 => 3,
        IntWidth::W128 => 4,
    };
    h.write(&[tag]);
}

fn hash_root_path_skeleton(h: &mut Hasher128, root: Root, path: &[Proj], tys: &mut Vec<TypeId>) {
    match root {
        Root::Value(v) => {
            h.write(&[0]);
            h.write(&v.0.to_le_bytes());
        }
        Root::Cell(c) => {
            h.write(&[1]);
            h.write(&c.0.to_le_bytes());
        }
    }
    h.write(&(path.len() as u64).to_le_bytes());
    for proj in path {
        match *proj {
            Proj::Deref => h.write(&[0]),
            Proj::Field { field, ty } => {
                h.write(&[1]);
                h.write(&field.to_le_bytes());
                h.write(&ty.0.to_le_bytes());
                tys.push(ty);
            }
            Proj::Index(v) => {
                h.write(&[2]);
                h.write(&v.0.to_le_bytes());
            }
            Proj::ConstantIndex {
                offset,
                min_length,
                from_end,
            } => {
                h.write(&[3, u8::from(from_end)]);
                h.write(&offset.to_le_bytes());
                h.write(&min_length.to_le_bytes());
            }
            Proj::Subslice { from, to, from_end } => {
                h.write(&[4, u8::from(from_end)]);
                h.write(&from.to_le_bytes());
                h.write(&to.to_le_bytes());
            }
            Proj::Downcast { variant } => {
                h.write(&[5]);
                h.write(&variant.to_le_bytes());
            }
        }
    }
}

fn hash_block_target_skeleton(h: &mut Hasher128, target: &BlockTarget) {
    h.write(&target.block.0.to_le_bytes());
    h.write(&(target.args.len() as u64).to_le_bytes());
    for v in &target.args {
        h.write(&v.0.to_le_bytes());
    }
}

fn hash_opt_u32_skeleton(h: &mut Hasher128, val: Option<u32>) {
    match val {
        Some(v) => {
            h.write(&[1]);
            h.write(&v.to_le_bytes());
        }
        None => h.write(&[0]),
    }
}

fn hash_resolved_str_skeleton(
    h: &mut Hasher128,
    id: mires_object::jir::interns::StrId,
    interns: &Interns,
) {
    match interns.str(id) {
        Some(s) => {
            h.write(&[1]);
            hash_str_lp(h, s);
        }
        None => {
            h.write(&[0]);
            h.write(&id.0.to_le_bytes());
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive fail-closed SSA op skeleton hasher matching every OpKind variant"
)]
fn hash_op_skeleton(
    h: &mut Hasher128,
    op: &Op,
    interns: &Interns,
    sensitive_vals: &[bool],
    tys: &mut Vec<TypeId>,
) {
    hash_opt_u32_skeleton(h, op.result.map(|v| v.0));
    match &op.kind {
        OpKind::Const(tree) => {
            h.write(&[0]);
            if let ConstTree::Scalar { bits, width } = tree {
                h.write(&[1]);
                hash_int_width_skeleton(h, *width);
                let is_sens = op
                    .result
                    .is_none_or(|v| sensitive_vals.get(v.0 as usize).copied().unwrap_or(true));
                if is_sens {
                    h.write(&[1]);
                    h.write(&bits.to_le_bytes());
                } else {
                    h.write(&[0]);
                }
            } else {
                h.write(&[2]);
                hash_const_tree_symbols(h, tree, interns);
            }
        }
        OpKind::Copy(v) => {
            h.write(&[1]);
            h.write(&v.0.to_le_bytes());
        }
        OpKind::Move(v) => {
            h.write(&[2]);
            h.write(&v.0.to_le_bytes());
        }
        OpKind::Aggregate {
            ty,
            variant,
            active_field,
            fields,
        } => {
            h.write(&[3]);
            h.write(&ty.0.to_le_bytes());
            tys.push(*ty);
            h.write(&variant.to_le_bytes());
            hash_opt_u32_skeleton(h, *active_field);
            h.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                h.write(&f.0.to_le_bytes());
            }
        }
        OpKind::Repeat { v, count } => {
            h.write(&[4]);
            h.write(&v.0.to_le_bytes());
            h.write(&count.to_le_bytes());
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            h.write(&[5]);
            h.write(&base.0.to_le_bytes());
            hash_opt_u32_skeleton(h, *variant);
            h.write(&field.to_le_bytes());
        }
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => {
            h.write(&[6]);
            h.write(&base.0.to_le_bytes());
            hash_opt_u32_skeleton(h, *variant);
            h.write(&field.to_le_bytes());
            h.write(&v.0.to_le_bytes());
        }
        OpKind::Discriminant(v) => {
            h.write(&[7]);
            h.write(&v.0.to_le_bytes());
        }
        OpKind::SetDiscriminant { base, variant } => {
            h.write(&[8]);
            h.write(&base.0.to_le_bytes());
            h.write(&variant.to_le_bytes());
        }
        OpKind::CellAlloc(c) => {
            h.write(&[9]);
            h.write(&c.0.to_le_bytes());
        }
        OpKind::CellLoad(c) => {
            h.write(&[10]);
            h.write(&c.0.to_le_bytes());
        }
        OpKind::CellStore { cell, v } => {
            h.write(&[11]);
            h.write(&cell.0.to_le_bytes());
            h.write(&v.0.to_le_bytes());
        }
        OpKind::BorrowView {
            root,
            path,
            mutable,
        } => {
            h.write(&[12, u8::from(*mutable)]);
            hash_root_path_skeleton(h, *root, path, tys);
        }
        OpKind::RawView {
            root,
            path,
            mutable,
        } => {
            h.write(&[13, u8::from(*mutable)]);
            hash_root_path_skeleton(h, *root, path, tys);
        }
        OpKind::SliceView { ptr, len } => {
            h.write(&[14]);
            h.write(&ptr.0.to_le_bytes());
            h.write(&len.0.to_le_bytes());
        }
        OpKind::Deref(v) => {
            h.write(&[15]);
            h.write(&v.0.to_le_bytes());
        }
        OpKind::StoreThrough { ptr, v } => {
            h.write(&[16]);
            h.write(&ptr.0.to_le_bytes());
            h.write(&v.0.to_le_bytes());
        }
        OpKind::Binary {
            op: bin_op,
            l,
            r,
            ty,
        } => {
            let tag = match bin_op {
                BinaryOp::Add => 0u8,
                BinaryOp::AddUnchecked => 1,
                BinaryOp::AddWithOverflow => 2,
                BinaryOp::Sub => 3,
                BinaryOp::SubUnchecked => 4,
                BinaryOp::SubWithOverflow => 5,
                BinaryOp::Mul => 6,
                BinaryOp::MulUnchecked => 7,
                BinaryOp::MulWithOverflow => 8,
                BinaryOp::Div => 9,
                BinaryOp::Rem => 10,
                BinaryOp::BitXor => 11,
                BinaryOp::BitAnd => 12,
                BinaryOp::BitOr => 13,
                BinaryOp::Shl => 14,
                BinaryOp::ShlUnchecked => 15,
                BinaryOp::Shr => 16,
                BinaryOp::ShrUnchecked => 17,
                BinaryOp::Eq => 18,
                BinaryOp::Lt => 19,
                BinaryOp::Le => 20,
                BinaryOp::Ne => 21,
                BinaryOp::Ge => 22,
                BinaryOp::Gt => 23,
                BinaryOp::Cmp => 24,
                BinaryOp::Offset => 25,
            };
            h.write(&[17, tag]);
            h.write(&l.0.to_le_bytes());
            h.write(&r.0.to_le_bytes());
            h.write(&ty.0.to_le_bytes());
            tys.push(*ty);
        }
        OpKind::Unary { op: un_op, v, ty } => {
            let tag = match un_op {
                UnaryOp::Not => 0u8,
                UnaryOp::Neg => 1,
                UnaryOp::PtrMetadata => 2,
            };
            h.write(&[18, tag]);
            h.write(&v.0.to_le_bytes());
            h.write(&ty.0.to_le_bytes());
            tys.push(*ty);
        }
        OpKind::Cast { kind, v, from, to } => {
            h.write(&[19]);
            match *kind {
                CastKind::PointerExposeProvenance => h.write(&[0]),
                CastKind::PointerWithExposedProvenance => h.write(&[1]),
                CastKind::PointerCoercion => h.write(&[2]),
                CastKind::IntToInt => h.write(&[3]),
                CastKind::FloatToInt => h.write(&[4]),
                CastKind::FloatToFloat => h.write(&[5]),
                CastKind::IntToFloat => h.write(&[6]),
                CastKind::PtrToPtr => h.write(&[7]),
                CastKind::FnPtrToPtr => h.write(&[8]),
                CastKind::Transmute => h.write(&[9]),
                CastKind::Subtype => h.write(&[10]),
                CastKind::DynUpcast { slot } => {
                    h.write(&[11]);
                    hash_opt_u32_skeleton(h, slot);
                }
            }
            h.write(&v.0.to_le_bytes());
            h.write(&from.0.to_le_bytes());
            h.write(&to.0.to_le_bytes());
            tys.push(*from);
            tys.push(*to);
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            h.write(&[20]);
            match *callee {
                RCallee::Direct { item, link_name } => {
                    h.write(&[0]);
                    hash_item_id(h, item);
                    hash_resolved_str_skeleton(h, link_name, interns);
                }
                RCallee::Foreign { definition, symbol } => {
                    h.write(&[1]);
                    h.write(&definition.crate_id.to_le_bytes());
                    h.write(&definition.local_hash.to_le_bytes());
                    hash_resolved_str_skeleton(h, symbol, interns);
                }
                RCallee::Indirect {
                    function,
                    signature,
                } => {
                    h.write(&[2]);
                    h.write(&function.0.to_le_bytes());
                    h.write(&signature.0.to_le_bytes());
                    tys.push(signature);
                }
                RCallee::Virtual { slot, receiver } => {
                    h.write(&[3]);
                    h.write(&slot.to_le_bytes());
                    h.write(&receiver.0.to_le_bytes());
                    tys.push(receiver);
                }
                RCallee::Runtime { member, sysroot } => {
                    h.write(&[4, u8::from(sysroot)]);
                    hash_resolved_str_skeleton(h, member, interns);
                }
                RCallee::Nop => h.write(&[5]),
            }
            h.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                h.write(&a.0.to_le_bytes());
            }
            match semantic {
                CallSemantic::Ordinary => h.write(&[0]),
                CallSemantic::Standard(std_op) => {
                    h.write(&[1]);
                    h.write(&(*std_op as u16).to_le_bytes());
                }
                CallSemantic::Host(payload) => {
                    h.write(&[2]);
                    for (_, helper) in payload.helpers() {
                        hash_item_id(h, helper.item);
                        hash_resolved_str_skeleton(h, helper.link_name, interns);
                    }
                }
                CallSemantic::RawParts => h.write(&[3]),
                CallSemantic::GlobalAllocator => h.write(&[4]),
            }
        }
        OpKind::Intrinsic {
            name,
            types: itys,
            fallback,
            args,
            ..
        } => {
            h.write(&[21]);
            hash_resolved_str_skeleton(h, *name, interns);
            h.write(&(itys.len() as u64).to_le_bytes());
            for &ty in itys {
                h.write(&ty.0.to_le_bytes());
                tys.push(ty);
            }
            match fallback {
                Some(fb) => {
                    h.write(&[1]);
                    hash_item_id(h, fb.item);
                    hash_resolved_str_skeleton(h, fb.link_name, interns);
                }
                None => h.write(&[0]),
            }
            h.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                h.write(&a.0.to_le_bytes());
            }
        }
        OpKind::Host { payload, args } => {
            h.write(&[22]);
            for (_, helper) in payload.helpers() {
                hash_item_id(h, helper.item);
                hash_resolved_str_skeleton(h, helper.link_name, interns);
            }
            h.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                h.write(&a.0.to_le_bytes());
            }
        }
        OpKind::Drop { root, path, glue } => {
            h.write(&[23]);
            hash_root_path_skeleton(h, *root, path, tys);
            match *glue {
                DropGlue::None => h.write(&[0]),
                DropGlue::Direct(target) => {
                    h.write(&[1]);
                    hash_item_id(h, target.item);
                    hash_resolved_str_skeleton(h, target.link_name, interns);
                }
                DropGlue::Dynamic => h.write(&[2]),
            }
        }
        OpKind::Assert {
            cond,
            expected,
            msg,
            ..
        } => {
            h.write(&[24, u8::from(*expected)]);
            h.write(&cond.0.to_le_bytes());
            match msg {
                AssertMessage::BoundsCheck { length, index } => {
                    h.write(&[0]);
                    h.write(&length.0.to_le_bytes());
                    h.write(&index.0.to_le_bytes());
                }
                AssertMessage::Overflow { op: _, left, right } => {
                    h.write(&[1]);
                    h.write(&left.0.to_le_bytes());
                    h.write(&right.0.to_le_bytes());
                }
                AssertMessage::OverflowNeg(v) => {
                    h.write(&[2]);
                    h.write(&v.0.to_le_bytes());
                }
                AssertMessage::DivisionByZero(v) => {
                    h.write(&[3]);
                    h.write(&v.0.to_le_bytes());
                }
                AssertMessage::RemainderByZero(v) => {
                    h.write(&[4]);
                    h.write(&v.0.to_le_bytes());
                }
                AssertMessage::ResumedAfterReturn(k)
                | AssertMessage::ResumedAfterPanic(k)
                | AssertMessage::ResumedAfterDrop(k) => {
                    let tag = match k {
                        CoroutineKind::Desugared { kind, source } => {
                            let dk = match kind {
                                CoroutineDesugaring::Async => 0u8,
                                CoroutineDesugaring::Gen => 1,
                                CoroutineDesugaring::AsyncGen => 2,
                            };
                            let ds = match source {
                                CoroutineSource::Block => 0u8,
                                CoroutineSource::Closure => 1,
                                CoroutineSource::Function => 2,
                            };
                            (dk << 2) | ds
                        }
                        CoroutineKind::Coroutine { movable } => 32 | u8::from(*movable),
                    };
                    h.write(&[5, tag]);
                }
                AssertMessage::MisalignedPointer { required, found } => {
                    h.write(&[6]);
                    h.write(&required.0.to_le_bytes());
                    h.write(&found.0.to_le_bytes());
                }
                AssertMessage::NullPointer => h.write(&[7]),
                AssertMessage::NullReference => h.write(&[8]),
                AssertMessage::InvalidEnum(v) => {
                    h.write(&[9]);
                    h.write(&v.0.to_le_bytes());
                }
            }
        }
        OpKind::SpillRead(slot) => {
            h.write(&[25]);
            h.write(&slot.get().to_le_bytes());
        }
        OpKind::SpillWrite { index, v } => {
            h.write(&[26]);
            h.write(&index.get().to_le_bytes());
            h.write(&v.0.to_le_bytes());
        }
        OpKind::NativeMap(nmap) => {
            struct StdH<'a>(&'a mut Hasher128);
            impl std::hash::Hasher for StdH<'_> {
                fn finish(&self) -> u64 {
                    0
                }
                fn write(&mut self, bytes: &[u8]) {
                    self.0.write(bytes);
                }
            }
            h.write(&[27]);
            std::hash::Hash::hash(nmap.as_ref(), &mut StdH(h));
            tys.push(nmap.meta.map_ty);
            tys.push(nmap.meta.key_ty);
            if let Some(vty) = nmap.meta.val_ty() {
                tys.push(vty);
            }
        }
        OpKind::VtableEq { fat, vtable } => {
            h.write(&[28]);
            h.write(&fat.0.to_le_bytes());
            hash_resolved_str_skeleton(h, *vtable, interns);
        }
        OpKind::NativeRc(rc) => {
            struct StdH<'a>(&'a mut Hasher128);
            impl std::hash::Hasher for StdH<'_> {
                fn finish(&self) -> u64 {
                    0
                }
                fn write(&mut self, bytes: &[u8]) {
                    self.0.write(bytes);
                }
            }
            h.write(&[29]);
            std::hash::Hash::hash(rc.as_ref(), &mut StdH(h));
            rc.for_each_type(|ty| tys.push(ty));
        }
        OpKind::NativeVec(nv) => {
            struct StdH<'a>(&'a mut Hasher128);
            impl std::hash::Hasher for StdH<'_> {
                fn finish(&self) -> u64 {
                    0
                }
                fn write(&mut self, bytes: &[u8]) {
                    self.0.write(bytes);
                }
            }
            h.write(&[30]);
            std::hash::Hash::hash(nv.as_ref(), &mut StdH(h));
            nv.for_each_type(|ty| tys.push(ty));
        }
        OpKind::SoaVec(soa) => {
            struct StdH<'a>(&'a mut Hasher128);
            impl std::hash::Hasher for StdH<'_> {
                fn finish(&self) -> u64 {
                    0
                }
                fn write(&mut self, bytes: &[u8]) {
                    self.0.write(bytes);
                }
            }
            h.write(&[31]);
            std::hash::Hash::hash(soa.as_ref(), &mut StdH(h));
            soa.for_each_type(|ty| tys.push(ty));
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive reachable TypeDescriptor skeleton hasher covering every TypeKind variant"
)]
fn hash_reachable_types_skeleton(h: &mut Hasher128, roots: &[TypeId], interns: &Interns) {
    let types = &interns.types;
    let mut seen: HashSet<TypeId> = HashSet::with_capacity(roots.len().max(16));
    let mut queue: VecDeque<TypeId> = VecDeque::with_capacity(roots.len().max(16));
    for &ty in roots {
        if seen.insert(ty) {
            queue.push_back(ty);
        }
    }
    while let Some(ty) = queue.pop_front() {
        h.write(&ty.0.to_le_bytes());
        let Some(desc) = types.get(ty) else {
            h.write(&[0]);
            continue;
        };
        h.write(&[
            1,
            u8::from(desc.layout.is_zst()),
            u8::from(types.unsized_tail(ty).is_some()),
            desc.layout.drop as u8,
        ]);
        match desc.layout.shape {
            LayoutShape::Sized { size, align } => {
                h.write(&[0]);
                h.write(&size.to_le_bytes());
                h.write(&align.get().to_le_bytes());
            }
            LayoutShape::Unsized { prefix_size, align } => {
                h.write(&[1]);
                h.write(&prefix_size.to_le_bytes());
                h.write(&align.get().to_le_bytes());
            }
            LayoutShape::Unknown { sized } => h.write(&[2, u8::from(sized)]),
        }
        h.write(&desc.js.peeled.0.to_le_bytes());
        if seen.insert(desc.js.peeled) {
            queue.push_back(desc.js.peeled);
        }
        match &desc.kind {
            TypeKind::Bool => h.write(&[0]),
            TypeKind::Char => h.write(&[1]),
            TypeKind::Integer { signed, width } => {
                h.write(&[2, u8::from(*signed)]);
                hash_int_width_skeleton(h, *width);
            }
            TypeKind::Float(w) => h.write(&[3, *w as u8]),
            TypeKind::Str => h.write(&[4]),
            TypeKind::Never => h.write(&[5]),
            TypeKind::Tuple(elems) => {
                h.write(&[6]);
                h.write(&(elems.len() as u64).to_le_bytes());
                for &el in elems {
                    h.write(&el.0.to_le_bytes());
                    if seen.insert(el) {
                        queue.push_back(el);
                    }
                }
            }
            TypeKind::Array { element, length } => {
                h.write(&[7]);
                h.write(&element.0.to_le_bytes());
                h.write(&length.to_le_bytes());
                if seen.insert(*element) {
                    queue.push_back(*element);
                }
            }
            TypeKind::Slice(el) => {
                h.write(&[8]);
                h.write(&el.0.to_le_bytes());
                if seen.insert(*el) {
                    queue.push_back(*el);
                }
            }
            TypeKind::Reference { pointee, mutable } => {
                h.write(&[9, u8::from(*mutable)]);
                h.write(&pointee.0.to_le_bytes());
                if seen.insert(*pointee) {
                    queue.push_back(*pointee);
                }
            }
            TypeKind::RawPointer { pointee, mutable } => {
                h.write(&[10, u8::from(*mutable)]);
                h.write(&pointee.0.to_le_bytes());
                if seen.insert(*pointee) {
                    queue.push_back(*pointee);
                }
            }
            TypeKind::Adt {
                def, args, kind, ..
            } => {
                h.write(&[11]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
                h.write(&(args.len() as u64).to_le_bytes());
                for &a in args {
                    h.write(&a.0.to_le_bytes());
                    if seen.insert(a) {
                        queue.push_back(a);
                    }
                }
                match kind {
                    AdtKind::Struct { fields, meta, .. } => {
                        let cand_tag = match meta.candidate {
                            StructCandidate::None => 0u8,
                            StructCandidate::Box(HeapAllocator::Global) => 1,
                            StructCandidate::Box(HeapAllocator::Custom) => 2,
                            StructCandidate::Box(HeapAllocator::Unknown) => 3,
                            StructCandidate::Vec(HeapAllocator::Global) => 4,
                            StructCandidate::Vec(HeapAllocator::Custom) => 5,
                            StructCandidate::Vec(HeapAllocator::Unknown) => 6,
                            StructCandidate::String => 7,
                            StructCandidate::BTreeMap(_) => 8,
                            StructCandidate::Rc(_) => 9,
                            StructCandidate::Arc(_) => 10,
                            StructCandidate::RefCell => 11,
                            StructCandidate::RefCellRef => 12,
                            StructCandidate::RefCellRefMut => 13,
                            StructCandidate::Mutex => 14,
                            StructCandidate::MutexGuard => 15,
                            StructCandidate::RwLock => 16,
                            StructCandidate::RwLockReadGuard => 17,
                            StructCandidate::RwLockWriteGuard => 18,
                        };
                        h.write(&[0, cand_tag]);
                        h.write(&(fields.len() as u64).to_le_bytes());
                        for f in fields {
                            match f.key {
                                FieldKey::Name(s) => {
                                    h.write(&[0]);
                                    hash_resolved_str_skeleton(h, s, interns);
                                }
                                FieldKey::Index(i) => {
                                    h.write(&[1]);
                                    h.write(&i.to_le_bytes());
                                }
                                FieldKey::Transparent => h.write(&[2]),
                            }
                            h.write(&f.ty.0.to_le_bytes());
                            if seen.insert(f.ty) {
                                queue.push_back(f.ty);
                            }
                        }
                    }
                    AdtKind::Union { fields, opaque, .. } => {
                        h.write(&[1, u8::from(*opaque)]);
                        h.write(&(fields.len() as u64).to_le_bytes());
                        for f in fields {
                            h.write(&f.ty.0.to_le_bytes());
                            if seen.insert(f.ty) {
                                queue.push_back(f.ty);
                            }
                        }
                    }
                    AdtKind::Enum {
                        variants,
                        tag_layout,
                        ..
                    } => {
                        let tl = match tag_layout {
                            EnumTagLayout::None => 0u8,
                            EnumTagLayout::Direct(_) => 1,
                            EnumTagLayout::Niche(_) => 2,
                        };
                        h.write(&[2, tl]);
                        h.write(&(variants.len() as u64).to_le_bytes());
                        for v in variants {
                            h.write(&v.logical_discr.to_le_bytes());
                            h.write(&(v.fields.len() as u64).to_le_bytes());
                            for f in &v.fields {
                                h.write(&f.ty.0.to_le_bytes());
                                if seen.insert(f.ty) {
                                    queue.push_back(f.ty);
                                }
                            }
                        }
                    }
                    AdtKind::Opaque => h.write(&[3]),
                }
            }
            TypeKind::Pattern(inner) => {
                h.write(&[12]);
                h.write(&inner.0.to_le_bytes());
                if seen.insert(*inner) {
                    queue.push_back(*inner);
                }
            }
            TypeKind::Opaque => h.write(&[13]),
            TypeKind::FnDef { def, instance, .. } => {
                h.write(&[14]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
                if let Some(dir) = instance {
                    h.write(&[1]);
                    hash_item_id(h, dir.item);
                    hash_resolved_str_skeleton(h, dir.link_name, interns);
                } else {
                    h.write(&[0]);
                }
            }
            TypeKind::FnPtr { .. } => h.write(&[15]),
            TypeKind::Dynamic { principal, .. } => {
                h.write(&[16]);
                if let Some(key) = principal {
                    h.write(&[1]);
                    h.write(&key.def.crate_id.to_le_bytes());
                    h.write(&key.def.local_hash.to_le_bytes());
                    h.write(&key.args_hash.to_le_bytes());
                } else {
                    h.write(&[0]);
                }
            }
            TypeKind::Closure {
                def,
                upvars,
                fn_pointer_shim,
            } => {
                h.write(&[17]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
                for &u in upvars {
                    h.write(&u.0.to_le_bytes());
                    if seen.insert(u) {
                        queue.push_back(u);
                    }
                }
                if let Some(dir) = fn_pointer_shim {
                    h.write(&[1]);
                    hash_item_id(h, dir.item);
                } else {
                    h.write(&[0]);
                }
            }
            TypeKind::Coroutine(coro) => {
                h.write(&[18]);
                h.write(&coro.def.crate_id.to_le_bytes());
                h.write(&coro.def.local_hash.to_le_bytes());
                for &u in &coro.upvars {
                    h.write(&u.0.to_le_bytes());
                    if seen.insert(u) {
                        queue.push_back(u);
                    }
                }
                for sl in &coro.saved_locals {
                    h.write(&sl.ty.0.to_le_bytes());
                    if seen.insert(sl.ty) {
                        queue.push_back(sl.ty);
                    }
                }
            }
            TypeKind::CoroutineClosure { def, upvars } => {
                h.write(&[19]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
                for &u in upvars {
                    h.write(&u.0.to_le_bytes());
                    if seen.insert(u) {
                        queue.push_back(u);
                    }
                }
            }
            TypeKind::Foreign(def) => {
                h.write(&[20]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
            }
        }
    }
}

fn compute_bounds_skeleton_hash(func: &Func, interns: &Interns) -> Hash128 {
    let sensitive_vals = compute_arena_sensitive_values(func, &interns.types);
    let mut h = Hasher128::new();
    h.write(b"mires.arena.skeleton.v1\0");
    hash_item_id(&mut h, func.item);

    let mut root_tys: Vec<TypeId> =
        Vec::with_capacity(func.sig.arguments.len() + func.values.len() + func.cells.len() + 4);
    h.write(&(func.sig.arguments.len() as u64).to_le_bytes());
    for &arg_ty in &func.sig.arguments {
        h.write(&arg_ty.0.to_le_bytes());
        root_tys.push(arg_ty);
    }
    h.write(&func.sig.result.0.to_le_bytes());
    root_tys.push(func.sig.result);

    h.write(&(func.values.len() as u64).to_le_bytes());
    for vdef in &func.values {
        h.write(&vdef.ty.0.to_le_bytes());
        h.write(&[vdef.carrier as u8]);
        root_tys.push(vdef.ty);
    }
    h.write(&(func.cells.len() as u64).to_le_bytes());
    for cdef in &func.cells {
        h.write(&cdef.ty.0.to_le_bytes());
        h.write(&[u8::from(cdef.boxed), u8::from(cdef.preserve_identity)]);
        root_tys.push(cdef.ty);
    }

    h.write(&(func.blocks.len() as u64).to_le_bytes());
    for block in &func.blocks {
        h.write(&(block.params.len() as u64).to_le_bytes());
        for p in &block.params {
            h.write(&p.0.to_le_bytes());
        }
        h.write(&(block.plain_ops.len() as u64).to_le_bytes());
        for op in &block.plain_ops {
            hash_op_skeleton(&mut h, op, interns, &sensitive_vals, &mut root_tys);
        }
        match &block.term {
            RTerm::Goto(target) => {
                h.write(&[0]);
                hash_block_target_skeleton(&mut h, target);
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                h.write(&[1]);
                h.write(&scrut.0.to_le_bytes());
                h.write(&scrut_ty.0.to_le_bytes());
                root_tys.push(*scrut_ty);
                h.write(&(cases.len() as u64).to_le_bytes());
                for case in cases {
                    h.write(&case.value.to_le_bytes());
                    hash_block_target_skeleton(&mut h, &case.target);
                }
                hash_block_target_skeleton(&mut h, default);
            }
            RTerm::Return(val) => {
                h.write(&[2]);
                hash_opt_u32_skeleton(&mut h, val.map(|v| v.0));
            }
            RTerm::Unreachable => h.write(&[3]),
            RTerm::Throw(val) => {
                h.write(&[4]);
                hash_opt_u32_skeleton(&mut h, val.map(|v| v.0));
            }
            RTerm::Invoke { op, normal, unwind } => {
                h.write(&[5]);
                hash_op_skeleton(&mut h, op, interns, &sensitive_vals, &mut root_tys);
                hash_block_target_skeleton(&mut h, normal);
                hash_block_target_skeleton(&mut h, unwind);
            }
        }
    }

    hash_reachable_types_skeleton(&mut h, &root_tys, interns);
    h.finish()
}

fn bounds_local_cache_key(fn_digest: Hash128) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.phase_c.bounds_local.v1\0");
    h.write(&crate::link::partition::cache::exe_fingerprint().to_bytes());
    h.write(&fn_digest.to_bytes());
    h.finish()
}

fn compute_fn_item_meta_digest(item: &LinkItem, is_root: bool, heap: &HeapPlan) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.arena.fn_meta.v2\0");
    h.write(&[
        u8::from(is_root),
        u8::from(item.linkage.is_root()),
        u8::from(item.linkage.is_exported()),
        u8::from(is_synthesized_item(item)),
        u8::from(heap.skips_hook(Some(item))),
        u8::from(heap.skips_drop_glue(Some(item))),
    ]);
    hash_str_lp(&mut h, &item.debug_path);
    hash_str_lp(&mut h, &item.crate_name);
    match item.jir.semantic() {
        None => h.write(&[0]),
        Some(BodySemantic::Ordinary) => h.write(&[1]),
        Some(BodySemantic::Standard(op)) => {
            h.write(&[2]);
            h.write(&(op as u16).to_le_bytes());
        }
        Some(BodySemantic::DropGlue { ty, loop_bound }) => {
            h.write(&[3]);
            h.write(&ty.0.to_le_bytes());
            match loop_bound {
                mires_object::jir::semantic::DropGlueLoop::General => h.write(&[0]),
                mires_object::jir::semantic::DropGlueLoop::BoundedStd => h.write(&[1]),
            }
        }
        Some(BodySemantic::PanicImpl) => h.write(&[4]),
        Some(BodySemantic::JsExport) => h.write(&[5]),
        Some(BodySemantic::JsExportOut) => h.write(&[6]),
        Some(BodySemantic::JsMarshalToJs) => h.write(&[7]),
        Some(BodySemantic::JsMarshalFromJs) => h.write(&[8]),
        Some(BodySemantic::JsCodecToJs) => h.write(&[9]),
        Some(BodySemantic::JsCodecFromJs) => h.write(&[10]),
        Some(BodySemantic::StdContainerDrop) => h.write(&[11]),
        Some(BodySemantic::JsExportUnchecked) => h.write(&[12]),
    }
    h.write(&(item.refs.len() as u64).to_le_bytes());
    for r in &item.refs {
        hash_str_lp(&mut h, r.as_str());
    }
    h.finish()
}

fn compute_bounds_env_digest<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.arena.env.v3\0");
    h.write(&crate::link::partition::cache::exe_fingerprint().to_bytes());
    h.write(&[
        u8::from(heap.native_vec_enabled()),
        u8::from(heap.native_string_enabled()),
        u8::from(heap.native_rc_enabled()),
        u8::from(heap.rc_alloc_slice_enabled()),
        u8::from(heap.fat_str()),
        u8::from(heap.any_native_enabled()),
        u8::from(heap.typed_heap_enabled()),
        u8::from(opts.is_optimized()),
    ]);
    h.write(&(opts.roots().len() as u64).to_le_bytes());
    for r in opts.roots() {
        hash_str_lp(&mut h, r);
    }
    h.write(&(native_bodies.len() as u64).to_le_bytes());
    for name in native_bodies.keys() {
        hash_str_lp(&mut h, name.as_str());
    }
    h.write(&(live.len() as u64).to_le_bytes());
    for name in live {
        hash_str_lp(&mut h, name.as_str());
        let Some(item) = table.get(name) else {
            h.write(&[0]);
            continue;
        };
        let is_ok_fn = item.kind == ItemKind::Fn
            && item.jir.interns().is_some()
            && funcs.get(name).is_some_and(Result::is_ok);
        if is_ok_fn {
            h.write(&[1]);
            continue;
        }
        // Hash every non-`Ok`-`Fn` live item (statics, vtables, declined/missing funcs).
        h.write(&[2, item.kind as u8, u8::from(is_synthesized_item(item))]);
        h.write(&[
            u8::from(item.linkage.is_root()),
            u8::from(item.linkage.is_exported()),
        ]);
        h.write(&(item.refs.len() as u64).to_le_bytes());
        for r in &item.refs {
            hash_str_lp(&mut h, r.as_str());
        }
        match item.kind {
            ItemKind::Static => {
                if let (Some(sb), Some(interns)) = (
                    item.jir.body().and_then(Body::as_static),
                    item.jir.interns(),
                ) {
                    h.write(&[1, u8::from(sb.mutable)]);
                    hash_item_id(&mut h, sb.item);
                    h.write(&sb.ty.0.to_le_bytes());
                    hash_const_tree_symbols(&mut h, &sb.init, interns);
                } else {
                    h.write(&[0, u8::from(item.js.contains(".buf"))]);
                }
            }
            ItemKind::Vtable => {
                let present = item.jir.body().and_then(Body::as_vtable).is_some()
                    && item.jir.interns().is_some();
                h.write(&[u8::from(present)]);
            }
            ItemKind::Fn => {
                // Declined or missing interns: hash signature/local types if decoded.
                if let Some(fn_body) = item.jir.body().and_then(Body::as_fn) {
                    h.write(&[1]);
                    hash_item_id(&mut h, fn_body.item);
                    for &ty in &fn_body.signature.arguments {
                        h.write(&ty.0.to_le_bytes());
                    }
                    h.write(&fn_body.signature.result.0.to_le_bytes());
                    for l in &fn_body.locals {
                        h.write(&l.ty.0.to_le_bytes());
                    }
                } else {
                    h.write(&[0]);
                }
            }
            _ => {}
        }
    }
    h.finish()
}

fn func_touches_any_def(
    func: &Func,
    types: &TypeTable,
    target_defs: &BTreeSet<DefinitionId>,
) -> bool {
    if target_defs.is_empty() {
        return false;
    }
    let mut seen: HashSet<TypeId> = HashSet::new();
    let mut stack: Vec<TypeId> = Vec::new();
    for ty in func
        .sig
        .arguments
        .iter()
        .copied()
        .chain(std::iter::once(func.sig.result))
        .chain(func.values.iter().map(|v| v.ty))
        .chain(func.cells.iter().map(|c| c.ty))
    {
        if seen.insert(ty) {
            stack.push(ty);
        }
    }
    while let Some(cur) = stack.pop() {
        if let Some(def) = adt_def_of(types, cur) {
            if target_defs.contains(&def) {
                return true;
            }
        }
        let Some(desc) = types.get(cur) else {
            continue;
        };
        for_each_type_child(&desc.kind, |child, _| {
            if seen.insert(child) {
                stack.push(child);
            }
        });
    }
    false
}

fn fn_reach_sig(local: &ArenaFuncLocalFacts, meta_digest: Hash128) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(&local.reach_and_shape_hash.to_bytes());
    h.write(&meta_digest.to_bytes());
    h.finish()
}

/// Cached, incremental entry point for Phase C whole-program bounds analysis.
///
/// 1. Checks [`BoundsSnapshot`] for exact whole-program reuse (`0` changed functions) or sound,
///    fail-closed O(|changed_fns|) delta reuse (`1..=64` changed functions).
/// 2. On snapshot miss, executes parallel `arena::analyze` while reusing cached per-function
///    [`ArenaFuncLocalFacts`] for all unchanged functions, then records an updated snapshot.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Phase C cached bounds entry point mirroring arena::analyze plus snapshot/delta cache"
)]
pub(crate) fn analyze_cached<F: std::borrow::Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
    fn_digest: impl Fn(&JsName) -> Option<Hash128> + Sync,
    cache: &PhaseCAnalysesMemCache,
) -> ProgramBoundsFacts {
    let env_digest = compute_bounds_env_digest(table, funcs, native_bodies, live, opts, heap);

    // Collect `(name -> (fn_digest, meta_digest))` for every live Ok function.
    let live_ok_meta_inputs: Vec<(&JsName, &LinkItem)> = live
        .iter()
        .filter_map(|name| {
            let item = table.get(name)?;
            if item.kind != ItemKind::Fn || item.jir.interns().is_none() {
                return None;
            }
            if !funcs.get(name).is_some_and(Result::is_ok) {
                return None;
            }
            Some((name, item))
        })
        .collect();
    let mut cur_fn_digests: BTreeMap<JsName, (Hash128, Hash128)> = BTreeMap::new();
    let mut all_live_have_digests = true;
    let computed_digests: Vec<Option<(&JsName, Hash128, Hash128)>> =
        if live_ok_meta_inputs.len() > 256 && crate::par::num_threads() > 1 {
            crate::par::map(&live_ok_meta_inputs, |&(name, item)| {
                let fn_d = fn_digest(name)?;
                let is_root = item.linkage.is_root()
                    || item.linkage.is_exported()
                    || opts.roots().iter().any(|r| r == name.as_str());
                let meta_d = compute_fn_item_meta_digest(item, is_root, heap);
                Some((name, fn_d, meta_d))
            })
        } else {
            live_ok_meta_inputs
                .iter()
                .map(|&(name, item)| {
                    let fn_d = fn_digest(name)?;
                    let is_root = item.linkage.is_root()
                        || item.linkage.is_exported()
                        || opts.roots().iter().any(|r| r == name.as_str());
                    let meta_d = compute_fn_item_meta_digest(item, is_root, heap);
                    Some((name, fn_d, meta_d))
                })
                .collect()
        };
    for slot in computed_digests {
        let Some((name, fn_d, meta_d)) = slot else {
            all_live_have_digests = false;
            break;
        };
        cur_fn_digests.insert(name.clone(), (fn_d, meta_d));
    }

    // Fast path: check `BoundsSnapshot`!
    if all_live_have_digests {
        if let Some(snapshot) = cache.get_bounds_snapshot(env_digest) {
            if snapshot.fn_digests.len() == cur_fn_digests.len() {
                let mut keys_match = true;
                let mut changed: Vec<(&JsName, Hash128, Hash128, Hash128)> = Vec::new();
                for ((cur_name, &(cur_fn, cur_meta)), (snap_name, &(snap_fn, snap_meta))) in
                    cur_fn_digests.iter().zip(snapshot.fn_digests.iter())
                {
                    if cur_name != snap_name {
                        keys_match = false;
                        break;
                    }
                    if cur_fn != snap_fn || cur_meta != snap_meta {
                        changed.push((cur_name, cur_fn, cur_meta, snap_meta));
                    }
                }
                if keys_match {
                    if changed.is_empty() {
                        cache.record_bounds_snapshot_hit();
                        return snapshot.facts.clone();
                    }
                    if changed.len() <= 64 {
                        let mut delta_ok = true;
                        let mut delta_locals: Vec<(&JsName, Arc<ArenaFuncLocalFacts>)> =
                            Vec::with_capacity(changed.len());
                        let changed_keys: Vec<Hash128> = changed
                            .iter()
                            .map(|&(_, fn_d, _, _)| bounds_local_cache_key(fn_d))
                            .collect();
                        let cached_changed = cache.get_bounds_local_batch(&changed_keys);
                        let mut to_insert = Vec::new();
                        for (i, &(name, _, meta_d, snap_meta)) in changed.iter().enumerate() {
                            let Some(item) = table.get(name) else {
                                delta_ok = false;
                                break;
                            };
                            let (Some(Ok(vf)), Some(interns)) =
                                (funcs.get(name), item.jir.interns())
                            else {
                                delta_ok = false;
                                break;
                            };
                            let func: &Func = vf.borrow();
                            let local = match &cached_changed[i] {
                                Some(hit) => Arc::clone(hit),
                                None => {
                                    let computed =
                                        Arc::new(extract_func_local_facts(func, interns));
                                    to_insert.push((changed_keys[i], Arc::clone(&computed)));
                                    computed
                                }
                            };
                            // Fast sound path: if item metadata AND the fail-closed arena-skeleton
                            // hash are identical (e.g. non-sensitive scalar literal, string text,
                            // or source-line/OriginId edit), NO pass in `analysis::arena` can
                            // observe any difference in `name` — even when `name` touches Stage 1
                            // or Stage 2 arena types!
                            if meta_d == snap_meta
                                && snapshot.fn_skeleton_digests.get(name)
                                    == Some(&local.bounds_skeleton_hash)
                            {
                                continue;
                            }
                            if snapshot.poisoned_all
                                || snapshot.has_nonempty_slice_adt_candidate
                                || !snapshot.facts.nonempty_adt_slice_fields.is_empty()
                                || local.touches_slice_field_adt
                                || snapshot.fn_item_ids.get(name) != Some(&local.item)
                                || snapshot.duplicate_item_ids.contains(&local.item)
                                || snapshot.fn_reach_sigs.get(name)
                                    != Some(&fn_reach_sig(&local, meta_d))
                                || snapshot.stage1_touching_fns.contains(name)
                                || !local.arena_candidates.is_empty()
                                || !local.arena_candidate_conflicts.is_empty()
                                || !local.vec_elem_defs.is_empty()
                                || snapshot.stage2_param_callees.contains(&local.item)
                                || snapshot.stage2_param_callers.contains(name)
                                || local
                                    .direct_callee_items
                                    .iter()
                                    .any(|id| snapshot.stage2_param_callees.contains(id))
                                || func_touches_any_def(
                                    func,
                                    &interns.types,
                                    &snapshot.stage1_candidate_defs,
                                )
                            {
                                delta_ok = false;
                                break;
                            }
                            delta_locals.push((name, local));
                        }
                        if !to_insert.is_empty() {
                            cache.insert_bounds_local_batch(to_insert);
                        }
                        if delta_ok {
                            cache.record_bounds_snapshot_hit();
                            let mut facts = snapshot.facts.clone();
                            for (name, local) in delta_locals {
                                if snapshot.user_item_names.contains(name) {
                                    if let Some(len) = &local.return_vec_len {
                                        facts.return_vec_len.insert(local.item, len.clone());
                                    } else {
                                        facts.return_vec_len.remove(&local.item);
                                    }
                                    if let Some(bound) = local.return_vec_elem_bound {
                                        facts.return_vec_elem_bound.insert(local.item, bound);
                                    } else {
                                        facts.return_vec_elem_bound.remove(&local.item);
                                    }
                                }
                            }
                            return facts;
                        }
                    }
                }
            }
        }
    }

    // Snapshot miss: load/compute `ArenaFuncLocalFacts` in parallel for all live Ok functions.
    let live_ok_entries: Vec<(&JsName, &Func, &Interns, Option<Hash128>)> = live
        .iter()
        .filter_map(|name| {
            let item = table.get(name)?;
            if item.kind != ItemKind::Fn {
                return None;
            }
            let interns = item.jir.interns()?;
            let func = funcs.get(name)?.as_ref().ok()?.borrow();
            let key = fn_digest(name).map(bounds_local_cache_key);
            Some((name, func, interns, key))
        })
        .collect();
    let present_keys: Vec<Hash128> = live_ok_entries
        .iter()
        .filter_map(|&(_, _, _, k)| k)
        .collect();
    let mut hit_iter = cache.get_bounds_local_batch(&present_keys).into_iter();
    let mut resolved: Vec<Option<Arc<ArenaFuncLocalFacts>>> =
        Vec::with_capacity(live_ok_entries.len());
    let mut miss_indices: Vec<usize> = Vec::new();
    for (idx, &(_, _, _, key)) in live_ok_entries.iter().enumerate() {
        let hit = if key.is_some() {
            hit_iter.next().flatten()
        } else {
            None
        };
        if hit.is_none() {
            miss_indices.push(idx);
        }
        resolved.push(hit);
    }
    if !miss_indices.is_empty() {
        let computed: Vec<(usize, Arc<ArenaFuncLocalFacts>)> =
            if miss_indices.len() > 16 && crate::par::num_threads() > 1 {
                crate::par::map(&miss_indices, |&idx| {
                    let (_, func, interns, _) = live_ok_entries[idx];
                    (idx, Arc::new(extract_func_local_facts(func, interns)))
                })
            } else {
                miss_indices
                    .iter()
                    .map(|&idx| {
                        let (_, func, interns, _) = live_ok_entries[idx];
                        (idx, Arc::new(extract_func_local_facts(func, interns)))
                    })
                    .collect()
            };
        let mut to_insert = Vec::with_capacity(computed.len());
        for (idx, local) in computed {
            if let Some(k) = live_ok_entries[idx].3 {
                to_insert.push((k, Arc::clone(&local)));
            }
            resolved[idx] = Some(local);
        }
        if !to_insert.is_empty() {
            cache.insert_bounds_local_batch(to_insert);
        }
    }
    let local_by_name: BTreeMap<JsName, Arc<ArenaFuncLocalFacts>> = live_ok_entries
        .into_iter()
        .zip(resolved)
        .map(|((name, _, _, _), slot)| {
            (
                name.clone(),
                slot.expect("invariant: every live Ok function produced ArenaFuncLocalFacts"),
            )
        })
        .collect();

    let mut facts = ProgramBoundsFacts::default();
    let mut run_meta = BoundsRunMeta::default();

    let filtered_live = filter_live_items(table, funcs, live, opts, heap, Some(&local_by_name));
    static_arrays::collect_static_array_bounds(table, &filtered_live, &mut facts);
    let program = gather_live_program(
        table,
        funcs,
        native_bodies,
        &filtered_live,
        opts,
        heap,
        Some(&local_by_name),
    );
    if !program.poisoned_defs.is_all() {
        fixpoint::analyze_arenas(&program, &mut facts, Some(&mut run_meta));
        monotone_vec::analyze_monotone_len_vecs(&program, &mut facts, Some(&mut run_meta));
    }
    return_len::analyze_return_vec_lens(&program, &mut facts);
    return_len::analyze_return_vec_elem_bounds(&program, &mut facts);
    if !program.poisoned_defs.is_all() {
        return_len::analyze_nonempty_adt_slice_fields(&program, &mut facts);
    }
    param_bounds::analyze_param_arena_indices(&program, &mut facts, Some(&mut run_meta));
    param_bounds::analyze_param_slice_eq_len(&program, &mut facts, Some(&mut run_meta));

    if all_live_have_digests {
        let mut fn_skeleton_digests = BTreeMap::new();
        let mut fn_reach_sigs = BTreeMap::new();
        let mut fn_item_ids = BTreeMap::new();
        let mut seen_ids: BTreeSet<ItemId> = BTreeSet::new();
        let mut duplicate_item_ids: BTreeSet<ItemId> = BTreeSet::new();
        let mut has_nonempty_slice_adt_candidate = false;
        for (name, &(_, meta_d)) in &cur_fn_digests {
            if let Some(local) = local_by_name.get(name) {
                if local.touches_slice_field_adt {
                    has_nonempty_slice_adt_candidate = true;
                }
                fn_skeleton_digests.insert(name.clone(), local.bounds_skeleton_hash);
                fn_reach_sigs.insert(name.clone(), fn_reach_sig(local, meta_d));
                fn_item_ids.insert(name.clone(), local.item);
                if !seen_ids.insert(local.item) {
                    duplicate_item_ids.insert(local.item);
                }
            }
        }
        let user_item_names: BTreeSet<JsName> = program
            .live_items
            .iter()
            .filter(|&&(_, _, func, _)| program.is_user_item(func.item))
            .map(|&(name, _, _, _)| name.clone())
            .collect();
        cache.insert_bounds_snapshot(
            env_digest,
            Arc::new(BoundsSnapshot {
                fn_digests: cur_fn_digests,
                fn_skeleton_digests,
                facts: facts.clone(),
                stage1_candidate_defs: run_meta.stage1_candidate_defs,
                stage1_touching_fns: run_meta.stage1_touching_fns,
                stage2_param_callees: run_meta.stage2_param_callees,
                stage2_param_callers: run_meta.stage2_param_callers,
                fn_reach_sigs,
                fn_item_ids,
                user_item_names,
                duplicate_item_ids,
                poisoned_all: program.poisoned_defs.is_all(),
                has_nonempty_slice_adt_candidate,
            }),
        );
    }

    facts
}

fn filter_live_items<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
    local_by_name: Option<&BTreeMap<JsName, Arc<ArenaFuncLocalFacts>>>,
) -> BTreeSet<JsName> {
    let mut filtered_live = heap::filter_live_for_repr(table, funcs, live, opts, heap);
    if heap.native_vec_enabled() {
        filtered_live =
            prune_dead_native_vec_drop_helpers(table, funcs, &filtered_live, opts, local_by_name);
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
    local_by_name: Option<&BTreeMap<JsName, Arc<ArenaFuncLocalFacts>>>,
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

    let mut local_facts: Option<Vec<Arc<ArenaFuncLocalFacts>>> = local_by_name.map(|map| {
        live_items
            .iter()
            .map(|&(name, _, func, interns)| {
                map.get(name)
                    .map(Arc::clone)
                    .unwrap_or_else(|| Arc::new(extract_func_local_facts(func, interns)))
            })
            .collect()
    });

    let trusted_std_bodies = compute_trusted_std_bodies(
        &live_items,
        local_facts.as_deref(),
        &std_body_items,
        &root_or_exported,
        &mut address_taken,
    );

    prune_trusted_std_only_helpers(
        &mut live_items,
        &mut local_facts,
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
        local_facts,
    }
}

/// Track address-taken functions and verify every call to a `BodySemantic::Standard` body
/// uses the matching `CallSemantic::Standard(op)`.
fn compute_trusted_std_bodies(
    live_items: &[LiveItem<'_>],
    local_facts: Option<&[Arc<ArenaFuncLocalFacts>]>,
    std_body_items: &BTreeMap<ItemId, StandardOperation>,
    root_or_exported: &BTreeSet<ItemId>,
    address_taken: &mut BTreeSet<ItemId>,
) -> BTreeSet<ItemId> {
    let mut non_standard_called_std: BTreeSet<ItemId> = BTreeSet::new();
    if let Some(locals) = local_facts {
        for local in locals {
            address_taken.extend(local.const_fn_refs.iter().copied());
            for id in &local.non_std_direct_calls {
                if std_body_items.contains_key(id) {
                    non_standard_called_std.insert(*id);
                }
            }
            for &(id, op) in &local.std_direct_calls {
                if let Some(&expected_op) = std_body_items.get(&id) {
                    if op != expected_op {
                        non_standard_called_std.insert(id);
                    }
                }
            }
        }
    } else if live_items.len() > 64 && crate::par::num_threads() > 1 {
        let partials: Vec<(BTreeSet<ItemId>, BTreeSet<ItemId>)> =
            crate::par::map(live_items, |&(_, _, func, _)| {
                let mut local_addr = BTreeSet::new();
                let mut local_non_std = BTreeSet::new();
                for block in &func.blocks {
                    for op in block.all_ops() {
                        match &op.kind {
                            OpKind::Const(tree) => collect_const_fn_refs(tree, &mut local_addr),
                            OpKind::Call {
                                callee: RCallee::Direct { item, .. },
                                semantic,
                                ..
                            } => {
                                if let Some(&expected_op) = std_body_items.get(item) {
                                    if *semantic != CallSemantic::Standard(expected_op) {
                                        local_non_std.insert(*item);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                (local_addr, local_non_std)
            });
        for (local_addr, local_non_std) in partials {
            address_taken.extend(local_addr);
            non_standard_called_std.extend(local_non_std);
        }
    } else {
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
    local_facts: Option<&'a [Arc<ArenaFuncLocalFacts>]>,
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
        if let Some(locals) = self.local_facts {
            let local = &locals[idx];
            for id in local
                .direct_callee_items
                .iter()
                .chain(local.drop_glue_items.iter())
                .chain(local.const_fn_refs.iter())
            {
                if let Some(&ci) = self.by_item_id.get(id) {
                    enqueue(ci);
                }
            }
            return;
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
    local_facts: &mut Option<Vec<Arc<ArenaFuncLocalFacts>>>,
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
            local_facts: local_facts.as_deref(),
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
    let old_locals = local_facts.take();
    let mut new_locals = old_locals.as_ref().map(|_| Vec::new());
    by_item_id.clear();
    if let Some(old_ls) = old_locals {
        for (idx, (entry, local)) in old.into_iter().zip(old_ls).enumerate() {
            if reachable_idx.contains(&idx) {
                let new_idx = live_items.len();
                by_item_id.insert(entry.2.item, new_idx);
                live_items.push(entry);
                if let Some(ls) = new_locals.as_mut() {
                    ls.push(local);
                }
            }
        }
    } else {
        for (idx, entry) in old.into_iter().enumerate() {
            if reachable_idx.contains(&idx) {
                let new_idx = live_items.len();
                by_item_id.insert(entry.2.item, new_idx);
                live_items.push(entry);
            }
        }
    }
    *local_facts = new_locals;
}

struct PruneVecDropPolicy<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    live: &'a BTreeSet<JsName>,
    local_by_name: Option<&'a BTreeMap<JsName, Arc<ArenaFuncLocalFacts>>>,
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
        if let Some(local) = self.local_by_name.and_then(|m| m.get(name)) {
            for target in local
                .direct_callee_names
                .iter()
                .chain(local.drop_glue_names.iter())
            {
                if let Some(jn) = self.live.get(target) {
                    enqueue(jn.clone());
                }
            }
        } else if let (Some(Ok(func)), Some(interns)) = (self.funcs.get(name), item.jir.interns()) {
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
    local_by_name: Option<&BTreeMap<JsName, Arc<ArenaFuncLocalFacts>>>,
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
    let mut policy = PruneVecDropPolicy {
        table,
        funcs,
        live,
        local_by_name,
    };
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
    if heap.all_global_vecs_are_native()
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
        if matches!(sem, BodySemantic::DropGlue { .. }) && heap.skips_drop_glue(Some(item)) {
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

    pub(super) fn prebuild_parallel(&mut self, tables: &[&'t TypeTable]) {
        let mut unique: Vec<(TypeTableKey<'t>, &'t TypeTable)> = Vec::new();
        let mut seen: HashSet<TypeTableKey<'t>> = HashSet::new();
        for &types in tables {
            let key = TypeTableKey::of(types);
            if !self.by_table.contains_key(&key) && seen.insert(key) {
                unique.push((key, types));
            }
        }
        if unique.is_empty() {
            return;
        }
        let candidate_defs = self.candidate_defs;
        let built: Vec<(TypeTableKey<'t>, TableReachIndex)> =
            if unique.len() > 1 && crate::par::num_threads() > 1 {
                crate::par::map_owned(unique, |(key, types)| {
                    (key, TableReachIndex::build(types, candidate_defs))
                })
            } else {
                unique
                    .into_iter()
                    .map(|(key, types)| (key, TableReachIndex::build(types, candidate_defs)))
                    .collect()
            };
        for (key, idx) in built {
            self.by_table.insert(key, idx);
        }
    }

    pub(super) fn get_prebuilt(&self, types: &'t TypeTable) -> &TableReachIndex {
        let key = TypeTableKey::of(types);
        self.by_table
            .get(&key)
            .expect("invariant: ReachIndexCache::prebuild_parallel populated all user TypeTables")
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

#[cfg(test)]
mod bounds_skeleton_tests {
    use super::*;
    use mires_jir_ssa::repr::{FuncBuilder, PreAbi};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, InlineHint, Signature};
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor,
    };

    fn mk_interns() -> (Interns, TypeId, TypeId, TypeId, TypeId, TypeId) {
        let mut ins = Interns::new();
        let u8_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let slice_u8_ty = TypeId(4);
        let ref_slice_u8_ty = TypeId(5);
        let node_ty = TypeId(6);
        let slice_node_ty = TypeId(7);
        let ref_slice_node_ty = TypeId(8);

        let nz = |n: u64| std::num::NonZeroU64::new(n).expect("non-zero");
        ins.intern_type(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, nz(1)),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(u8_ty)
            },
        });
        ins.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz(4)),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        ins.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, nz(1)),
            js: JsFacts::plain(bool_ty),
        });
        ins.intern_type(TypeDescriptor {
            id: slice_u8_ty,
            name: None,
            kind: TypeKind::Slice(u8_ty),
            layout: LayoutFacts::unsized_layout(0, nz(1)),
            js: JsFacts::plain(slice_u8_ty),
        });
        ins.intern_type(TypeDescriptor {
            id: ref_slice_u8_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_u8_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz(4)),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(ref_slice_u8_ty)
            },
        });
        let node_name = ins.intern_str("Node");
        let f_next = ins.intern_str("next");
        ins.intern_type(TypeDescriptor {
            id: node_ty,
            name: Some(node_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: node_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_next),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz(4)),
            js: JsFacts::plain(node_ty),
        });
        ins.intern_type(TypeDescriptor {
            id: slice_node_ty,
            name: None,
            kind: TypeKind::Slice(node_ty),
            layout: LayoutFacts::unsized_layout(0, nz(4)),
            js: JsFacts::plain(slice_node_ty),
        });
        ins.intern_type(TypeDescriptor {
            id: ref_slice_node_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_node_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz(4)),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(ref_slice_node_ty)
            },
        });
        (
            ins,
            u8_ty,
            u32_ty,
            bool_ty,
            ref_slice_u8_ty,
            ref_slice_node_ty,
        )
    }

    #[test]
    fn bounds_skeleton_hash_ignores_slice_hash_const_and_tracks_sensitive_casts() {
        let (ins, u8_ty, u32_ty, bool_ty, ref_slice_u8_ty, ref_slice_node_ty) = mk_interns();
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            instantiation: 1,
        };

        // 1. FNV-1a-style `fn(&[u8]) -> u32`: `((seed ^ (b as u32)).wrapping_mul(prime))`
        //    Changing `0x811c_9dc5 -> 0x811c_9dc7` MUST keep `bounds_skeleton_hash` invariant.
        let build_fnv = |seed: u128| {
            let sig = Signature {
                arguments: vec![ref_slice_u8_ty, u8_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(item_id, sig);
            let _slice = fb.param(ref_slice_u8_ty, OriginId(0));
            let byte = fb.param(u8_ty, OriginId(0));
            let c_seed = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: seed,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            let widened = fb.op(
                RBlockId(0),
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: byte,
                    from: u8_ty,
                    to: u32_ty,
                },
                u32_ty,
                OriginId(0),
            );
            let xored = fb.op(
                RBlockId(0),
                OpKind::Binary {
                    op: BinaryOp::BitXor,
                    l: c_seed,
                    r: widened,
                    ty: u32_ty,
                },
                u32_ty,
                OriginId(0),
            );
            let prime = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: 0x0100_0193,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            let prod = fb.op(
                RBlockId(0),
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l: xored,
                    r: prime,
                    ty: u32_ty,
                },
                u32_ty,
                OriginId(0),
            );
            fb.terminate(RBlockId(0), RTerm::Return(Some(prod)));
            fb.finish()
                .into_verified::<PreAbi>(&ins.types)
                .expect("valid fnv")
                .into_abi_rewritten_unchanged()
        };
        let fnv_a = build_fnv(0x811c_9dc5);
        let fnv_b = build_fnv(0x811c_9dc7);
        assert_eq!(
            compute_bounds_skeleton_hash(fnv_a.as_func(), &ins),
            compute_bounds_skeleton_hash(fnv_b.as_func(), &ins),
            "non-bounds scalar hash seed in fn(&[u8]) -> u32 must keep bounds_skeleton_hash invariant"
        );

        // 2. Cast(IntToInt) flowing into `Lt` MUST remain bounds-sensitive!
        let build_cmp = |limit: u128| {
            let sig = Signature {
                arguments: vec![u32_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(item_id, sig);
            let idx = fb.param(u32_ty, OriginId(0));
            let c_lim = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: limit,
                    width: IntWidth::W8,
                }),
                u8_ty,
                OriginId(0),
            );
            let lim32 = fb.op(
                RBlockId(0),
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: c_lim,
                    from: u8_ty,
                    to: u32_ty,
                },
                u32_ty,
                OriginId(0),
            );
            let cmp = fb.op(
                RBlockId(0),
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: idx,
                    r: lim32,
                    ty: u32_ty,
                },
                bool_ty,
                OriginId(0),
            );
            fb.terminate(RBlockId(0), RTerm::Return(Some(cmp)));
            fb.finish()
                .into_verified::<PreAbi>(&ins.types)
                .expect("valid cmp")
                .into_abi_rewritten_unchanged()
        };
        assert_ne!(
            compute_bounds_skeleton_hash(build_cmp(17).as_func(), &ins),
            compute_bounds_skeleton_hash(build_cmp(19).as_func(), &ins),
            "Cast(IntToInt) feeding Lt comparison must invalidate bounds_skeleton_hash"
        );

        // 3. `fn(&[Node]) -> u32` (ADT slice param) MUST keep Return value arena-sensitive!
        let build_arena_ret = |ret_c: u128| {
            let sig = Signature {
                arguments: vec![ref_slice_node_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(item_id, sig);
            let _nodes = fb.param(ref_slice_node_ty, OriginId(0));
            let c = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: ret_c,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            fb.terminate(RBlockId(0), RTerm::Return(Some(c)));
            fb.finish()
                .into_verified::<PreAbi>(&ins.types)
                .expect("valid arena ret")
                .into_abi_rewritten_unchanged()
        };
        assert_ne!(
            compute_bounds_skeleton_hash(build_arena_ret(0).as_func(), &ins),
            compute_bounds_skeleton_hash(build_arena_ret(1).as_func(), &ins),
            "fn(&[Node]) -> u32 return scalar must stay arena-sensitive"
        );
    }

    #[test]
    fn bounds_skeleton_hash_ignores_inlined_fnv_wrapping_add_seed_but_tracks_branch_add() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RBlockId, RTerm};
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, ConstTree, InlineHint, Signature,
        };

        let (ins, _u8_ty, u32_ty, bool_ty, _ref_slice_u8_ty, _ref_slice_node_ty) = mk_interns();

        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 2,
            },
            instantiation: 0,
        };

        // 1. Mirrors `bench_pulldown_cmark::run_once() -> u32` with `fnv1a_u32` inlined:
        //    `((seed ^ byte) * prime).wrapping_add(len * 17)` returning `u32` (non-arena-sensitive).
        //    Editing `0x811c_9dc5 -> 0x811c_9dc7` MUST keep `bounds_skeleton_hash` invariant!
        let build_run_once = |seed: u128| {
            let sig = Signature {
                arguments: vec![],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(item_id, sig);
            let c_seed = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: seed,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            let c_byte = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: 65,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            let xored = fb.op(
                RBlockId(0),
                OpKind::Binary {
                    op: BinaryOp::BitXor,
                    l: c_seed,
                    r: c_byte,
                    ty: u32_ty,
                },
                u32_ty,
                OriginId(0),
            );
            let prime = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: 0x0100_0193,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            let prod = fb.op(
                RBlockId(0),
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l: xored,
                    r: prime,
                    ty: u32_ty,
                },
                u32_ty,
                OriginId(0),
            );
            let len_term = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: 170,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            let sum = fb.op(
                RBlockId(0),
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: prod,
                    r: len_term,
                    ty: u32_ty,
                },
                u32_ty,
                OriginId(0),
            );
            fb.terminate(RBlockId(0), RTerm::Return(Some(sum)));
            fb.finish()
                .into_verified::<PreAbi>(&ins.types)
                .expect("valid run_once")
                .into_abi_rewritten_unchanged()
        };
        assert_eq!(
            compute_bounds_skeleton_hash(build_run_once(0x811c_9dc5).as_func(), &ins),
            compute_bounds_skeleton_hash(build_run_once(0x811c_9dc7).as_func(), &ins),
            "inlined fnv1a_u32 + wrapping_add returning u32 must keep bounds_skeleton_hash invariant"
        );

        // 2. BinaryOp::Add whose result flows into `Lt` MUST still mark its operand sensitive!
        let build_add_cmp = |delta: u128| {
            let sig = Signature {
                arguments: vec![u32_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(item_id, sig);
            let idx = fb.param(u32_ty, OriginId(0));
            let c_delta = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: delta,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            let bumped = fb.op(
                RBlockId(0),
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: idx,
                    r: c_delta,
                    ty: u32_ty,
                },
                u32_ty,
                OriginId(0),
            );
            let lim = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: 100,
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            );
            let cmp = fb.op(
                RBlockId(0),
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: bumped,
                    r: lim,
                    ty: u32_ty,
                },
                bool_ty,
                OriginId(0),
            );
            fb.terminate(RBlockId(0), RTerm::Return(Some(cmp)));
            fb.finish()
                .into_verified::<PreAbi>(&ins.types)
                .expect("valid add_cmp")
                .into_abi_rewritten_unchanged()
        };
        assert_ne!(
            compute_bounds_skeleton_hash(build_add_cmp(1).as_func(), &ins),
            compute_bounds_skeleton_hash(build_add_cmp(2).as_func(), &ins),
            "BinaryOp::Add feeding Lt comparison must remain bounds-sensitive"
        );
    }
}
