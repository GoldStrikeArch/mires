//! Typed SSA Loop Scalar Field Promotion (Store-Load / Register Promotion) over JIR-R SSA.
//!
//! Runs before [`super::licm`], [`super::gvn`], [`super::bce_hoist`], and [`super::range`] on
//! functions containing natural loops so frequently updated scalar fields of loop-invariant
//! `&mut Struct` / `&mut Tuple` references or local unboxed struct/tuple [`CellId`]s (such as
//! `self.pos = self.pos + 1` in a parser or scanner loop) become SSA loop-header block
//! parameters, with:
//!
//! * one preheader load (`BorrowView` + `Deref`) after proving non-null/initialized entry,
//! * in-loop reads replaced by `OpKind::Copy(cur_val)` and stores folded into SSA values,
//! * spill-before + reload-after around cold conditional barrier calls (declining loops where a
//!   barrier dominates every backedge),
//! * cold-path trap writebacks for `plain_ops` `OpKind::Assert` checks (zero hot-path stores) and
//!   split unwind-landing writebacks for disjoint `RTerm::Invoke` ops, preserving exact Rust
//!   `panic=unwind` / `catch_unwind` observability, and
//! * exit writebacks (`BorrowView` + `StoreThrough`) on every edge leaving the loop.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_object::index_vec::IndexVec;
use mires_runtime::rt_helper::EffectMask;

use crate::analysis::effects::{classify_pure_js_string_op, Purity, Summaries as EffectsSummaries};
use crate::analysis::field_effects::FieldEffects;
use crate::analysis::graph::natural_loops;
use crate::analysis::heap::is_unsafe_cell_descriptor;
use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, FuncMut, NativeMapAction, NativeRcAction, NativeVecAction,
    Op, OpKind, Proj, RBlock, RBlockId, RCallee, RTerm, Root, SoaVecAction, SwitchCase, ValueId,
};
use crate::jir::semantic::{CallSemantic, CastKind, DropGlue, StandardOperation, TypeId};
use crate::jir::types::{
    AdtKind, BoundaryKind, FieldIdx, FieldKey, IntWidth, PinnedBoundary, PointerForm,
    StructCandidate, TypeKind, TypeTable,
};
use crate::lower::semantic_ops;

use super::cfg::{build_use_sites, Cfg, UseLoc};
use super::gvn::{
    is_safe_ref_place, may_mutate_memory, normalize_place_path, peeled_desc,
    places_provably_disjoint, scan_defs_and_flags, DefsTable, OperandKey, PlaceRoot, ProjKey,
    StdReadOp, FLAG_MUTATED,
};

/// Maximum number of scalar struct/tuple fields promoted per natural loop.
const MAX_PROMOTED_PER_LOOP: usize = 4;

/// Maximum number of cold barrier ops (spill-before + reload-after) permitted inside one loop
/// for a promoted field.
const MAX_BARRIERS: usize = 2;

/// Maximum recursive depth for provenance / disjointness walks.
const MAX_PROVENANCE_DEPTH: u8 = 8;

/// Promotes eligible loop-invariant struct/tuple scalar fields to SSA block parameters across
/// natural loops in `func`. Returns `true` iff any loop was transformed.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "raw &mut Func wrapper used by unit tests and direct callers"
    )
)]
pub(crate) fn run(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| {
        run_tracked_with_all_facts(fm, table, interns, effects, None)
    });
    changed
}

/// Dirty-tracking [`FuncMut`] entry point for loop scalar field promotion.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "default-facts entry point preserved for direct optimizer callers"
    )
)]
pub(crate) fn run_tracked(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    effects: Option<&EffectsSummaries>,
) -> bool {
    run_tracked_with_all_facts(func, table, None, effects, None)
}

/// Dirty-tracking [`FuncMut`] entry point for loop scalar field promotion with optional intern
/// table, interprocedural [`EffectsSummaries`], and [`FieldEffects`].
pub(crate) fn run_tracked_with_all_facts(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    _field_effects: Option<&FieldEffects>,
) -> bool {
    if func.blocks.len() <= 1 || !has_candidate_store_through(func) {
        return false;
    }

    let mut cfg = Cfg::of(func);
    let loop_info = natural_loops(func.blocks.len(), &cfg.doms);
    if loop_info.loops.is_empty() {
        return false;
    }

    // Order natural loops innermost-first so promotions in an inner loop turn its body accesses
    // into a preheader load + exit store that an enclosing outer loop can promote in turn.
    let mut loops: Vec<(RBlockId, BTreeSet<RBlockId>)> = loop_info
        .loops
        .into_iter()
        .map(|(header, blocks)| (header, blocks.into_iter().collect()))
        .collect();
    loops.sort_by_key(|(header, blocks)| (blocks.len(), header.0));

    let mut changed = false;
    let mut idx_cache = FuncIndices::build(func);

    for loop_idx in 0..loops.len() {
        let header = loops[loop_idx].0;
        let loop_blocks = loops[loop_idx].1.clone();
        let Some(preheader_plan) = find_preheader_plan(func, &cfg, header, &loop_blocks) else {
            continue;
        };

        let promoted = {
            let cx = AnalysisCx {
                func,
                table,
                interns,
                effects,
                cfg: &cfg,
                defs: &idx_cache.defs,
                def_block: &idx_cache.def_block,
                use_sites: &idx_cache.use_sites,
                val_flags: &idx_cache.val_flags,
                addr_taken_cells: &idx_cache.addr_taken_cells,
                entry_params: &idx_cache.entry_params,
            };
            discover_loop_candidates(&cx, header, &loop_blocks)
        };
        if promoted.is_empty() {
            continue;
        }

        let added = apply_loop_promotion(
            func,
            &cfg,
            &idx_cache.moved_vals,
            header,
            &loop_blocks,
            preheader_plan,
            &promoted,
        );
        changed = true;

        // Propagate newly created blocks into enclosing outer loops before refreshing analyses.
        propagate_added_blocks_to_outer_loops(&mut loops[loop_idx + 1..], header, &added);
        cfg = Cfg::of(func);
        idx_cache = FuncIndices::build(func);
    }

    changed
}

/// Fast O(ops) pre-check: promotion always requires at least one `OpKind::StoreThrough`.
fn has_candidate_store_through(func: &Func) -> bool {
    func.blocks.iter().any(|b| {
        b.plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
    })
}

struct FuncIndices {
    defs: DefsTable,
    val_flags: IndexVec<ValueId, u8>,
    def_block: IndexVec<ValueId, Option<RBlockId>>,
    use_sites: Vec<Vec<UseLoc>>,
    moved_vals: IndexVec<ValueId, bool>,
    addr_taken_cells: IndexVec<CellId, bool>,
    entry_params: BTreeSet<ValueId>,
}

impl FuncIndices {
    fn build(func: &Func) -> Self {
        let (defs, val_flags) = scan_defs_and_flags(func);
        let mut def_block: IndexVec<ValueId, Option<RBlockId>> =
            IndexVec::from_elem(None, func.values.len());
        let mut moved_vals: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
        let mut addr_taken_cells: IndexVec<CellId, bool> =
            IndexVec::from_elem(false, func.cells.len());

        for (bb, block) in func.blocks.iter_enumerated() {
            for &param in &block.params {
                def_block[param] = Some(bb);
            }
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    def_block[res] = Some(bb);
                }
                if let Some(m) = op.kind.moved() {
                    moved_vals[m] = true;
                }
                match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => {
                        addr_taken_cells[*c] = true;
                    }
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue,
                        ..
                    } if !matches!(glue, DropGlue::None) => {
                        addr_taken_cells[*c] = true;
                    }
                    _ => {}
                }
            }
            if let RTerm::Invoke { op, normal, .. } = &block.term {
                if let Some(res) = op.result() {
                    def_block[res] = Some(normal.block);
                }
            }
        }

        let use_sites = build_use_sites(func);
        let entry_params = func.params().iter().copied().collect();
        Self {
            defs,
            val_flags,
            def_block,
            use_sites,
            moved_vals,
            addr_taken_cells,
            entry_params,
        }
    }
}

struct AnalysisCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    effects: Option<&'a EffectsSummaries>,
    cfg: &'a Cfg,
    defs: &'a DefsTable,
    def_block: &'a IndexVec<ValueId, Option<RBlockId>>,
    use_sites: &'a [Vec<UseLoc>],
    val_flags: &'a IndexVec<ValueId, u8>,
    addr_taken_cells: &'a IndexVec<CellId, bool>,
    entry_params: &'a BTreeSet<ValueId>,
}

/// Canonical root storage of a promotable scalar struct/tuple field.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum CandidateRoot {
    /// Loop-invariant `&mut S` (`PointerForm::Thin`) SSA reference value.
    MutRef(ValueId),
    /// Loop-invariant unboxed local struct/tuple storage cell.
    Cell(CellId),
}

impl CandidateRoot {
    const fn to_place_root(self) -> PlaceRoot {
        match self {
            Self::MutRef(v) => PlaceRoot::Value(v),
            Self::Cell(c) => PlaceRoot::Cell(c),
        }
    }

    const fn to_ir_root(self) -> Root {
        match self {
            Self::MutRef(v) => Root::Value(v),
            Self::Cell(c) => Root::Cell(c),
        }
    }

    fn field_path(self, field: u32, ty: TypeId) -> Vec<Proj> {
        match self {
            Self::MutRef(_) => vec![Proj::Deref, Proj::Field { field, ty }],
            Self::Cell(_) => vec![Proj::Field { field, ty }],
        }
    }

    fn field_proj_keys(self, field: u32, ty: TypeId) -> Vec<ProjKey> {
        match self {
            Self::MutRef(_) => vec![ProjKey::Deref, ProjKey::Field { field, ty }],
            Self::Cell(_) => vec![ProjKey::Field { field, ty }],
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct CandidateKey {
    root: CandidateRoot,
    field: u32,
}

#[derive(Clone, Copy, Debug)]
enum SwitchArm {
    Case(usize),
    Default,
}

#[derive(Clone, Debug)]
enum PreheaderPlan {
    /// Sole outside predecessor already terminates in `RTerm::Goto(header)`.
    ExistingGoto(RBlockId),
    /// Sole outside predecessor terminates in `RTerm::Switch` with exactly one arm targeting
    /// `header`; split that arm into a dedicated preheader block.
    SplitSingleSwitchArm { pred: RBlockId, arm: SwitchArm },
    /// Multiple outside predecessors (or multi-arm `Switch` into `header`), all terminating in
    /// non-unwind `Goto`/`Switch`; create a merged preheader block forwarding `header`'s params.
    MergeOutsidePreds(Vec<RBlockId>),
}

struct RawCandidate {
    key: CandidateKey,
    field_ty: TypeId,
    imm_view_ty: Option<TypeId>,
    mut_view_ty: Option<TypeId>,
    origin: OriginId,
}

struct CandidatePlan {
    key: CandidateKey,
    field_ty: TypeId,
    imm_view_ty: TypeId,
    mut_view_ty: TypeId,
    origin: OriginId,
    reads: BTreeMap<(RBlockId, usize), ValueId>,
    stores: BTreeMap<(RBlockId, usize), ValueId>,
    barriers: BTreeSet<(RBlockId, usize)>,
    split_asserts: BTreeSet<(RBlockId, usize)>,
    total_accesses: usize,
    needs_unwind_wb: bool,
}

enum OpClass {
    NoTouch,
    CandRead { result: ValueId },
    CandStore { val: ValueId },
    SplitAssert,
    Barrier,
    Reject,
}

struct AddedBlocks {
    preheader: Option<(RBlockId, Vec<RBlockId>)>,
    internal_from: Vec<(RBlockId, RBlockId)>,
    exit_edges: Vec<(RBlockId, RBlockId, RBlockId)>,
}

// ── Preheader & CFG Reducibility ──────────────────────────────────────────────────────────

#[inline]
fn strictly_dominates(cfg: &Cfg, a: RBlockId, b: RBlockId) -> bool {
    a != b && cfg.doms.dominates(a, b)
}

/// Validates that `(header, loop_blocks)` is a reducible, single-entry natural loop free of
/// unreachable edges into `loop_blocks` and free of `RTerm::Invoke` edges entering `header`,
/// then returns a preheader plan.
fn find_preheader_plan(
    func: &Func,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> Option<PreheaderPlan> {
    if header == RBlockId(0) {
        return None;
    }

    // Confirm reducibility: `header` must dominate every block in `loop_blocks`.
    for &b in loop_blocks {
        if !cfg.doms.dominates(header, b) {
            return None;
        }
    }

    let mut outside_preds = BTreeSet::new();
    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        if !reachable {
            // `Func::verify` checks edge arity even on unreachable blocks; fail closed if any
            // unreachable block targets a block inside `loop_blocks`.
            let mut enters_loop = false;
            block.term.for_each_succ(|succ| {
                if loop_blocks.contains(&succ) {
                    enters_loop = true;
                }
            });
            if enters_loop {
                return None;
            }
            continue;
        }
        if loop_blocks.contains(&bb) {
            continue;
        }
        let mut targets_header = false;
        let mut targets_inner = false;
        block.term.for_each_succ(|succ| {
            if succ == header {
                targets_header = true;
            } else if loop_blocks.contains(&succ) {
                targets_inner = true;
            }
        });
        if targets_inner {
            // Irreducible multi-entry loop.
            return None;
        }
        if targets_header {
            // Never touch loops entered via `RTerm::Invoke` (normal or unwind edge).
            if !matches!(block.term, RTerm::Goto(_) | RTerm::Switch { .. }) {
                return None;
            }
            outside_preds.insert(bb);
        }
    }

    if outside_preds.is_empty() {
        return None;
    }

    let preds: Vec<RBlockId> = outside_preds.into_iter().collect();
    if preds.len() == 1 {
        let pred = preds[0];
        match &func.blocks[pred].term {
            RTerm::Goto(target) if target.block == header => {
                Some(PreheaderPlan::ExistingGoto(pred))
            }
            RTerm::Switch { cases, default, .. } => {
                let mut found: Option<SwitchArm> = None;
                let mut arm_count = 0usize;
                for (ci, case) in cases.iter().enumerate() {
                    if case.target.block == header {
                        arm_count += 1;
                        found = Some(SwitchArm::Case(ci));
                    }
                }
                if default.block == header {
                    arm_count += 1;
                    found = Some(SwitchArm::Default);
                }
                if arm_count == 1 {
                    found.map(|arm| PreheaderPlan::SplitSingleSwitchArm { pred, arm })
                } else if arm_count >= 2 {
                    Some(PreheaderPlan::MergeOutsidePreds(preds))
                } else {
                    None
                }
            }
            _ => None,
        }
    } else {
        Some(PreheaderPlan::MergeOutsidePreds(preds))
    }
}

// ── Type & Place Eligibility ──────────────────────────────────────────────────────────────

/// Direct, non-indirect, non-cloning, non-ZST `Copy` scalar types eligible for SSA register
/// promotion (`u8..u64`, `i8..i64`, `f16..f128`, `bool`, `char`).
fn is_promotable_scalar_ty(table: &TypeTable, ty: TypeId) -> bool {
    if table.is_zst(ty)
        || table.is_indirect(ty)
        || table.needs_clone(ty)
        || table.crosses_transparent_union(ty)
    {
        return false;
    }
    matches!(
        peeled_desc(table, ty).map(|d| &d.kind),
        Some(
            TypeKind::Integer {
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32 | IntWidth::W64,
                ..
            } | TypeKind::Float(_)
                | TypeKind::Bool
                | TypeKind::Char
        )
    )
}

/// Returns `true` iff `s_ty` is a non-union, non-transparent, non-ZST, indirect Rust struct
/// (excluding std native/interior-mutability candidates and host-pinned/opaque boundaries) or
/// tuple.
fn is_eligible_container_ty(table: &TypeTable, interns: Option<&Interns>, s_ty: TypeId) -> bool {
    if table.is_zst(s_ty)
        || !table.is_indirect(s_ty)
        || table.crosses_transparent_union(s_ty)
        || table.transparent_field(s_ty).is_some()
        || table.unsized_tail(s_ty).is_some()
    {
        return false;
    }
    let Some(desc) = table.get(s_ty) else {
        return false;
    };
    if desc.boundary() != PinnedBoundary::None || desc.boundary_kind() == BoundaryKind::Opaque {
        return false;
    }
    if interns.is_some_and(|i| is_unsafe_cell_descriptor(desc, i)) {
        return false;
    }
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { meta, .. },
            ..
        } => meta.candidate == StructCandidate::None,
        TypeKind::Tuple(_) => true,
        _ => false,
    }
}

fn def_kind<'f>(func: &'f Func, defs: &DefsTable, v: ValueId) -> Option<&'f OpKind> {
    let (bb, oi) = defs.get(v).copied().flatten()?;
    func.blocks.get(bb)?.op(oi as usize).map(|op| &op.kind)
}

fn peel_copy_or_move(func: &Func, defs: &DefsTable, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        match def_kind(func, defs, v) {
            Some(OpKind::Copy(s) | OpKind::Move(s)) if *s != v => v = *s,
            _ => break,
        }
    }
    v
}

/// Peels `Copy`/`Move` and same-type `[Proj::Deref]` `&mut` reborrows back to the canonical thin
/// `&mut S` root value.
fn peel_thin_mut_ref(func: &Func, defs: &DefsTable, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        v = peel_copy_or_move(func, defs, v);
        match def_kind(func, defs, v) {
            Some(OpKind::BorrowView {
                root: Root::Value(inner),
                path,
                mutable: true,
            }) if path.as_slice() == [Proj::Deref]
                && func.values[*inner].ty == func.values[v].ty
                && *inner != v =>
            {
                v = *inner;
            }
            _ => break,
        }
    }
    v
}

fn proj_key(proj: Proj) -> ProjKey {
    match proj {
        Proj::Deref => ProjKey::Deref,
        Proj::Field { field, ty } => ProjKey::Field { field, ty },
        Proj::Index(v) => ProjKey::Index(OperandKey::Val(v)),
        Proj::ConstantIndex {
            offset, from_end, ..
        } => ProjKey::ConstIndex { offset, from_end },
        Proj::Subslice { from, to, from_end } => ProjKey::Subslice { from, to, from_end },
        Proj::Downcast { variant } => ProjKey::Downcast { variant },
    }
}

/// Resolves chained `BorrowView` ops (and `Copy`/`Move`) into a canonical `(PlaceRoot, path)`.
fn resolve_borrow_place(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    ptr: ValueId,
) -> Option<(PlaceRoot, Vec<ProjKey>)> {
    let ptr = peel_copy_or_move(func, defs, ptr);
    let OpKind::BorrowView { root, path, .. } = def_kind(func, defs, ptr)? else {
        return None;
    };
    let mut cur_root = match *root {
        Root::Value(v) => PlaceRoot::Value(peel_copy_or_move(func, defs, v)),
        Root::Cell(c) => PlaceRoot::Cell(c),
    };
    let mut cur_path: Vec<ProjKey> = path.iter().copied().map(proj_key).collect();
    for _ in 0..16 {
        let PlaceRoot::Value(inner) = cur_root else {
            break;
        };
        if cur_path.first() != Some(&ProjKey::Deref) {
            break;
        }
        let inner = peel_copy_or_move(func, defs, inner);
        let Some(OpKind::BorrowView {
            root: ir, path: ip, ..
        }) = def_kind(func, defs, inner)
        else {
            break;
        };
        let mut merged = Vec::with_capacity(ip.len() + cur_path.len() - 1);
        merged.extend(ip.iter().copied().map(proj_key));
        merged.extend_from_slice(&cur_path[1..]);
        cur_root = match *ir {
            Root::Value(v) => PlaceRoot::Value(peel_copy_or_move(func, defs, v)),
            Root::Cell(c) => PlaceRoot::Cell(c),
        };
        cur_path = merged;
    }
    normalize_place_path(func, table, cur_root, &mut cur_path);
    Some((cur_root, cur_path))
}

/// Resolves a `Deref` or `StoreThrough` pointer into a safe Rust reference place (rejecting raw
/// pointers, `RawView`, and transparent unions).
fn resolve_safe_deref_place(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    ptr: ValueId,
) -> Option<(PlaceRoot, Vec<ProjKey>)> {
    if let Some((root, path)) = resolve_borrow_place(func, table, defs, ptr) {
        return is_safe_ref_place(func, table, root, &path).then_some((root, path));
    }
    let ptr = peel_copy_or_move(func, defs, ptr);
    if matches!(def_kind(func, defs, ptr), Some(OpKind::RawView { .. })) {
        return None;
    }
    let ptr_ty = func.values[ptr].ty;
    if table.crosses_transparent_union(ptr_ty) {
        return None;
    }
    if matches!(
        peeled_desc(table, ptr_ty).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, .. }) if !table.crosses_transparent_union(*pointee)
    ) {
        Some((PlaceRoot::Value(ptr), vec![ProjKey::Deref]))
    } else {
        None
    }
}

/// Checks if `view_ty` is a valid real reference type matching `(field_ty, mutable)` in `table`.
fn matching_ref_view_ty(
    table: &TypeTable,
    view_ty: TypeId,
    field_ty: TypeId,
    mutable: bool,
) -> bool {
    matches!(
        peeled_desc(table, view_ty).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, mutable: m }) if *pointee == field_ty && *m == mutable
    )
}

// ── Candidate Discovery & Validation ──────────────────────────────────────────────────────

fn discover_loop_candidates(
    cx: &AnalysisCx<'_>,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> Vec<CandidatePlan> {
    let mut raw_map: BTreeMap<CandidateKey, RawCandidate> = BTreeMap::new();

    for &bb in loop_blocks {
        for op in &cx.func.blocks[bb].plain_ops {
            let OpKind::StoreThrough { ptr, v } = &op.kind else {
                continue;
            };
            let (ptr, v) = (*ptr, *v);
            let Some((root, path)) = resolve_borrow_place(cx.func, cx.table, cx.defs, ptr) else {
                continue;
            };
            let Some((cand_root, field, field_ty)) = extract_direct_field_place(root, &path) else {
                continue;
            };
            if cx.func.values[v].ty != field_ty
                || cx.func.values[v].carrier != Carrier::Baseline
                || !is_promotable_scalar_ty(cx.table, field_ty)
            {
                continue;
            }
            let ptr_ty = cx.func.values[ptr].ty;
            let mut_view_ty =
                matching_ref_view_ty(cx.table, ptr_ty, field_ty, true).then_some(ptr_ty);
            let key = CandidateKey {
                root: cand_root,
                field,
            };
            raw_map
                .entry(key)
                .and_modify(|entry| {
                    if entry.mut_view_ty.is_none() {
                        entry.mut_view_ty = mut_view_ty;
                    }
                })
                .or_insert(RawCandidate {
                    key,
                    field_ty,
                    imm_view_ty: None,
                    mut_view_ty,
                    origin: op.origin,
                });
        }
    }

    if raw_map.is_empty() {
        return Vec::new();
    }

    // Record any existing immutable reference `BorrowView` type for reuse in preheader/reloads.
    for &bb in loop_blocks {
        for op in &cx.func.blocks[bb].plain_ops {
            let (Some(res), OpKind::BorrowView { mutable: false, .. }) = (op.result, &op.kind)
            else {
                continue;
            };
            let Some((root, path)) = resolve_borrow_place(cx.func, cx.table, cx.defs, res) else {
                continue;
            };
            let Some((cand_root, field, field_ty)) = extract_direct_field_place(root, &path) else {
                continue;
            };
            if let Some(entry) = raw_map.get_mut(&CandidateKey {
                root: cand_root,
                field,
            }) {
                let res_ty = cx.func.values[res].ty;
                if entry.imm_view_ty.is_none()
                    && entry.field_ty == field_ty
                    && matching_ref_view_ty(cx.table, res_ty, field_ty, false)
                {
                    entry.imm_view_ty = Some(res_ty);
                }
            }
        }
    }

    let mut plans = Vec::new();
    for raw in raw_map.into_values() {
        if let Some(plan) = validate_candidate(cx, header, loop_blocks, raw) {
            plans.push(plan);
        }
    }

    plans.sort_by_key(|p| (Reverse(p.total_accesses), p.key));
    plans.truncate(MAX_PROMOTED_PER_LOOP);
    plans
}

fn extract_direct_field_place(
    root: PlaceRoot,
    path: &[ProjKey],
) -> Option<(CandidateRoot, u32, TypeId)> {
    match (root, path) {
        (PlaceRoot::Value(p), [ProjKey::Deref, ProjKey::Field { field, ty }]) => {
            Some((CandidateRoot::MutRef(p), *field, *ty))
        }
        (PlaceRoot::Cell(c), [ProjKey::Field { field, ty }]) => {
            Some((CandidateRoot::Cell(c), *field, *ty))
        }
        _ => None,
    }
}

fn validate_candidate(
    cx: &AnalysisCx<'_>,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    raw: RawCandidate,
) -> Option<CandidatePlan> {
    let CandidateKey { root, field } = raw.key;
    let field_ty = raw.field_ty;

    // 1. Validate root type, dominance, non-null / initialization safety, and global escape rules.
    let needs_unwind_wb = match root {
        CandidateRoot::MutRef(p) => {
            if !validate_mut_ref_root(cx, header, loop_blocks, p, field, field_ty) {
                return None;
            }
            true
        }
        CandidateRoot::Cell(c) => {
            if !validate_cell_root(cx, header, loop_blocks, c, field, field_ty) {
                return None;
            }
            cell_has_non_trivial_drop(cx.func, c)
        }
    };

    // 2. Collect same-block projection-only `s = Deref(p)` / `CellLoad(c)` bases inside the loop.
    let safe_proj_bases = collect_safe_proj_bases(cx, loop_blocks, root);

    // 3. Reject if any `BorrowView` overlapping `(root, field)` escapes to an aggregate, raw ptr,
    //    cast, stored memory slot, or loop-internal block arg.
    if has_escaping_candidate_borrow(cx, loop_blocks, root, field, field_ty) {
        return None;
    }

    // 4. Exhaustively classify every op in `loop_blocks`.
    let mut reads: BTreeMap<(RBlockId, usize), ValueId> = BTreeMap::new();
    let mut stores: BTreeMap<(RBlockId, usize), ValueId> = BTreeMap::new();
    let mut barriers: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut split_asserts: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    for &bb in loop_blocks {
        let block = &cx.func.blocks[bb];
        if let RTerm::Invoke { unwind, .. } = &block.term {
            // Fail closed if an `Invoke` catches unwinds inside the loop itself.
            if loop_blocks.contains(&unwind.block) {
                return None;
            }
        }
        let mut last_mut_idx: Option<usize> = None;
        for (op_idx, op) in block.all_ops().enumerate() {
            let is_invoke = block.is_invoke_op(op_idx);
            let cls = classify_loop_op(
                cx,
                bb,
                op_idx,
                op,
                is_invoke,
                root,
                field,
                field_ty,
                needs_unwind_wb,
                loop_blocks,
                &safe_proj_bases,
                last_mut_idx,
            );
            match cls {
                OpClass::NoTouch => {}
                OpClass::CandRead { result } => {
                    reads.insert((bb, op_idx), result);
                }
                OpClass::CandStore { val } => {
                    stores.insert((bb, op_idx), val);
                    last_mut_idx = Some(op_idx);
                }
                OpClass::SplitAssert => {
                    split_asserts.insert((bb, op_idx));
                }
                OpClass::Barrier => {
                    barriers.insert((bb, op_idx));
                    last_mut_idx = Some(op_idx);
                }
                OpClass::Reject => return None,
            }
        }
    }

    // 5. Profitability and barrier-coldness checks.
    let total_accesses = reads.len() + stores.len();
    if stores.is_empty() || total_accesses < 2 {
        return None;
    }
    if barriers.len() > MAX_BARRIERS {
        return None;
    }
    if !barriers.is_empty() {
        let barrier_blocks: BTreeSet<RBlockId> = barriers.iter().map(|&(bb, _)| bb).collect();
        if !has_barrier_free_backedge(cx.func, header, loop_blocks, &barrier_blocks) {
            return None;
        }
        let has_hot_access = reads.keys().any(|&(bb, _)| !barrier_blocks.contains(&bb))
            || stores.keys().any(|&(bb, _)| !barrier_blocks.contains(&bb));
        if !has_hot_access {
            return None;
        }
    }

    // Synthetic view fallback: `field_ty` is a direct non-pointer scalar, so `placeholder_view_ok`
    // always holds and `Func::verify` + `fuse.rs` lower it to a direct property access.
    Some(CandidatePlan {
        key: raw.key,
        field_ty,
        imm_view_ty: raw.imm_view_ty.unwrap_or(field_ty),
        mut_view_ty: raw.mut_view_ty.unwrap_or(field_ty),
        origin: raw.origin,
        reads,
        stores,
        barriers,
        split_asserts,
        total_accesses,
        needs_unwind_wb,
    })
}

fn validate_mut_ref_root(
    cx: &AnalysisCx<'_>,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    p: ValueId,
    field: u32,
    field_ty: TypeId,
) -> bool {
    let p_def = cx.func.values[p];
    if p_def.carrier != Carrier::Baseline {
        return false;
    }
    let Some(p_bb) = cx.def_block[p] else {
        return false;
    };
    if !strictly_dominates(cx.cfg, p_bb, header) {
        return false;
    }
    if (cx.val_flags[p] & FLAG_MUTATED) != 0 {
        return false;
    }

    // `p` must not be moved inside `loop_blocks` (prevents `UseAfterMove` on our emitted
    // writebacks/barriers and prevents hidden aliases `q = Move(p)` inside the loop).
    for &bb in loop_blocks {
        for op in cx.func.blocks[bb].all_ops() {
            if matches!(op.kind, OpKind::Move(src) if src == p) {
                return false;
            }
        }
    }

    let p_ty = p_def.ty;
    if cx.table.crosses_transparent_union(p_ty)
        || cx.table.pointer_form(p_ty) != Some(PointerForm::Thin)
    {
        return false;
    }
    let Some(TypeKind::Reference {
        pointee: s_ty,
        mutable: true,
    }) = peeled_desc(cx.table, p_ty).map(|d| &d.kind)
    else {
        return false;
    };
    if !is_eligible_container_ty(cx.table, cx.interns, *s_ty) {
        return false;
    }
    let Some(fdesc) = cx.table.field(*s_ty, None, FieldIdx(field)) else {
        return false;
    };
    if fdesc.ty != field_ty || matches!(fdesc.key, FieldKey::Transparent) {
        return false;
    }

    // Preheader non-null/initialized safety: `p` must be a Rust entry parameter `&mut S` OR
    // unconditionally dereferenced in `header` before any trap, branch, or mutating op.
    let non_null_ok = cx.entry_params.contains(&p)
        || root_unconditionally_dereferenced_in_header(cx, header, CandidateRoot::MutRef(p));
    if !non_null_ok {
        return false;
    }

    // Global raw-pointer / pointer-cast check across `func`: reject if `p` or `p.field` is ever
    // turned into a raw pointer or transmuted/cast to another pointer.
    !mut_ref_has_raw_or_ptr_cast(cx, p, field)
}

fn validate_cell_root(
    cx: &AnalysisCx<'_>,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    c: CellId,
    field: u32,
    field_ty: TypeId,
) -> bool {
    let cell_def = cx.func.cells[c];
    if cell_def.boxed {
        return false;
    }
    let s_ty = cell_def.ty;
    if !is_eligible_container_ty(cx.table, cx.interns, s_ty) {
        return false;
    }
    let Some(fdesc) = cx.table.field(s_ty, None, FieldIdx(field)) else {
        return false;
    };
    if fdesc.ty != field_ty || matches!(fdesc.key, FieldKey::Transparent) {
        return false;
    }

    // `CellAlloc(c)` must strictly dominate `header` so `Func::verify`'s `check_cells` accepts
    // our preheader `BorrowView(Cell(c), ..)` on every path.
    let Some(idom_header) = cx.cfg.doms.idom[header] else {
        return false;
    };
    if !cell_alloc_dominates(cx.func, cx.cfg, c, idom_header) {
        return false;
    }

    // Preheader initialization safety: `c` must be initialized before `header` OR unconditionally
    // accessed in `header` before any trap, branch, or mutating op.
    let init_ok = cell_initialized_before(cx.func, cx.cfg, c, idom_header)
        || root_unconditionally_dereferenced_in_header(cx, header, CandidateRoot::Cell(c));
    if !init_ok {
        return false;
    }

    // Global raw-address / outside-escape check on `c`.
    !cell_has_raw_or_outside_escape(cx, c, loop_blocks)
}

fn cell_alloc_dominates(func: &Func, cfg: &Cfg, cell: CellId, anchor: RBlockId) -> bool {
    let mut cur = Some(anchor);
    while let Some(bb) = cur {
        if func.blocks[bb]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::CellAlloc(c) if c == cell))
        {
            return true;
        }
        cur = cfg.doms.idom[bb];
    }
    false
}

fn cell_initialized_before(func: &Func, cfg: &Cfg, cell: CellId, anchor: RBlockId) -> bool {
    let mut cur = Some(anchor);
    while let Some(bb) = cur {
        for op in func.blocks[bb].plain_ops.iter().rev() {
            match &op.kind {
                OpKind::CellStore { cell: c, .. } if *c == cell => return true,
                OpKind::CellAlloc(c) if *c == cell => return false,
                _ => {}
            }
        }
        cur = cfg.doms.idom[bb];
    }
    false
}

fn cell_has_non_trivial_drop(func: &Func, cell: CellId) -> bool {
    func.blocks.iter().any(|b| {
        b.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                    ..
                } if c == cell
            )
        })
    })
}

/// Returns `true` iff `header.plain_ops` unconditionally reads or writes a field on `root`
/// before any potentially trapping, unwinding, or memory-mutating op (proving `root` is non-null
/// and initialized on loop entry even for 0-trip loops).
fn root_unconditionally_dereferenced_in_header(
    cx: &AnalysisCx<'_>,
    header: RBlockId,
    root: CandidateRoot,
) -> bool {
    let place_root = root.to_place_root();
    for op in &cx.func.blocks[header].plain_ops {
        match &op.kind {
            OpKind::Deref(ptr) => {
                if matches!(root, CandidateRoot::MutRef(p) if peel_thin_mut_ref(cx.func, cx.defs, *ptr) == p)
                {
                    return true;
                }
                if let Some((rr, rp)) = resolve_borrow_place(cx.func, cx.table, cx.defs, *ptr) {
                    if rr == place_root
                        && rp
                            .iter()
                            .all(|s| matches!(s, ProjKey::Deref | ProjKey::Field { .. }))
                    {
                        return true;
                    }
                }
            }
            OpKind::StoreThrough { ptr, .. } => {
                if let Some((rr, rp)) = resolve_borrow_place(cx.func, cx.table, cx.defs, *ptr) {
                    if rr == place_root
                        && rp
                            .iter()
                            .all(|s| matches!(s, ProjKey::Deref | ProjKey::Field { .. }))
                    {
                        return true;
                    }
                }
                return false;
            }
            OpKind::CellLoad(c) if matches!(root, CandidateRoot::Cell(cand_c) if *c == cand_c) => {
                return true;
            }
            _ => {}
        }
        let fx = op.kind.effects();
        if fx.may_panic_or_abort()
            || may_mutate_memory(op, cx.func, cx.table, cx.interns, cx.effects)
        {
            return false;
        }
    }
    false
}

/// Rejects if any `RawView` or pointer-casting/transmute op anywhere in `func` takes a raw
/// pointer to `p` or `p.field`.
fn mut_ref_has_raw_or_ptr_cast(cx: &AnalysisCx<'_>, p: ValueId, field: u32) -> bool {
    for block in &cx.func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    ..
                } => {
                    if value_aliases_root_or_field(cx, *v, p, field)
                        && !raw_path_is_disjoint_sibling(path, field)
                    {
                        return true;
                    }
                }
                OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerExposeProvenance
                        | CastKind::PointerWithExposedProvenance
                        | CastKind::PointerCoercion
                        | CastKind::Transmute,
                    v,
                    ..
                } if value_aliases_root_or_field(cx, *v, p, field) => {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

fn raw_path_is_disjoint_sibling(path: &[Proj], field: u32) -> bool {
    matches!(path, [Proj::Deref, Proj::Field { field: f, .. }, ..] if *f != field)
}

/// Returns `true` if `v` traces back (through `Copy`/`Move`/`BorrowView`) to whole `p` or to
/// `p.field` (as opposed to a disjoint sibling field `p.other_field`).
fn value_aliases_root_or_field(cx: &AnalysisCx<'_>, v: ValueId, p: ValueId, field: u32) -> bool {
    let peeled = peel_thin_mut_ref(cx.func, cx.defs, v);
    if peeled == p {
        return true;
    }
    if let Some((PlaceRoot::Value(rr), rp)) =
        resolve_borrow_place(cx.func, cx.table, cx.defs, peeled)
    {
        if peel_thin_mut_ref(cx.func, cx.defs, rr) == p {
            return !matches!(rp.as_slice(), [ProjKey::Deref, ProjKey::Field { field: f, .. }, ..] if *f != field);
        }
    }
    false
}

fn cell_has_raw_or_outside_escape(
    cx: &AnalysisCx<'_>,
    c: CellId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> bool {
    for (bb, block) in cx.func.blocks.iter_enumerated() {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::RawView {
                    root: Root::Cell(rc),
                    ..
                } if *rc == c => return true,
                OpKind::BorrowView {
                    root: Root::Cell(bc),
                    ..
                } if *bc == c && !loop_blocks.contains(&bb) => {
                    // Fail closed if a borrow of `c` created outside the loop escapes beyond
                    // immediate `Deref`/`StoreThrough`/no-op `Drop` uses outside the loop.
                    let Some(res) = op.result else {
                        continue;
                    };
                    if !borrow_only_direct_local_uses(cx, res) {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn borrow_only_direct_local_uses(cx: &AnalysisCx<'_>, bv: ValueId) -> bool {
    cx.use_sites[bv.0 as usize].iter().all(|&loc| match loc {
        UseLoc::Op(ubb, uoi) => cx.func.blocks[ubb]
            .op(uoi)
            .is_some_and(|uop| match &uop.kind {
                OpKind::Deref(p) => *p == bv,
                OpKind::StoreThrough { ptr, v } => *ptr == bv && *v != bv,
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } => *r == bv && path.is_empty(),
                _ => false,
            }),
        UseLoc::Term(_) => false,
    })
}

/// Collects same-block projection-only `s = Deref(p')` / `s = CellLoad(c)` ops inside
/// `loop_blocks` whose every use across `func` is a same-block `OpKind::Field { base: s,
/// variant: None, .. }` or no-op `Drop`.
fn collect_safe_proj_bases(
    cx: &AnalysisCx<'_>,
    loop_blocks: &BTreeSet<RBlockId>,
    root: CandidateRoot,
) -> BTreeMap<ValueId, (RBlockId, usize)> {
    let mut out = BTreeMap::new();
    for &bb in loop_blocks {
        for (op_idx, op) in cx.func.blocks[bb].plain_ops.iter().enumerate() {
            let Some(res) = op.result else {
                continue;
            };
            let matches_root = match (&op.kind, root) {
                (OpKind::Deref(ptr), CandidateRoot::MutRef(p)) => {
                    peel_thin_mut_ref(cx.func, cx.defs, *ptr) == p
                }
                (OpKind::CellLoad(c), CandidateRoot::Cell(cand_c)) => *c == cand_c,
                _ => false,
            };
            if !matches_root {
                continue;
            }
            let all_safe_same_block = cx.use_sites[res.0 as usize].iter().all(|&loc| match loc {
                UseLoc::Op(ubb, uoi) if ubb == bb && uoi > op_idx => cx.func.blocks[ubb]
                    .op(uoi)
                    .is_some_and(|uop| match &uop.kind {
                        OpKind::Field {
                            base,
                            variant: None,
                            ..
                        } => *base == res,
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } => *r == res && path.is_empty(),
                        _ => false,
                    }),
                _ => false,
            });
            if all_safe_same_block {
                out.insert(res, (bb, op_idx));
            }
        }
    }
    out
}

/// Returns `true` if any `BorrowView` in `func` whose resolved place overlaps `(root, field)`
/// escapes to an `Aggregate`, `Repeat`, `StoreThrough.v`, `CellStore.v`, `RawView`, `Cast`, or
/// loop-internal block argument.
fn has_escaping_candidate_borrow(
    cx: &AnalysisCx<'_>,
    loop_blocks: &BTreeSet<RBlockId>,
    root: CandidateRoot,
    field: u32,
    field_ty: TypeId,
) -> bool {
    let cand_root = root.to_place_root();
    let cand_path = root.field_proj_keys(field, field_ty);
    for block in &cx.func.blocks {
        for op in &block.plain_ops {
            let (Some(res), OpKind::BorrowView { .. }) = (op.result, &op.kind) else {
                continue;
            };
            let Some((rr, rp)) = resolve_borrow_place(cx.func, cx.table, cx.defs, res) else {
                continue;
            };
            if rr != cand_root
                || places_provably_disjoint(cx.func, cx.table, cand_root, &cand_path, rr, &rp)
            {
                continue;
            }
            if borrow_escapes_for_loop(cx, res, loop_blocks) {
                return true;
            }
        }
    }
    false
}

/// Checks whether a candidate-overlapping `BorrowView` `bv` is ever used outside safe direct
/// deref/store, barrier call/invoke args, or re-borrows (checked transitively via bounded BFS).
fn borrow_escapes_for_loop(
    cx: &AnalysisCx<'_>,
    root_bv: ValueId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut work = VecDeque::new();
    visited.insert(root_bv);
    work.push_back(root_bv);
    while let Some(v) = work.pop_front() {
        for &loc in &cx.use_sites[v.0 as usize] {
            match loc {
                UseLoc::Op(ubb, uoi) => {
                    let Some(uop) = cx.func.blocks[ubb].op(uoi) else {
                        return true;
                    };
                    match &uop.kind {
                        OpKind::Deref(p) if *p == v => {}
                        OpKind::StoreThrough { ptr, v: stored } if *ptr == v && *stored != v => {}
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } if *r == v && path.is_empty() => {}
                        OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                            if let Some(r) = uop.result {
                                if visited.insert(r) {
                                    work.push_back(r);
                                }
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            ..
                        } if *r == v => {
                            if let Some(res) = uop.result {
                                if visited.insert(res) {
                                    work.push_back(res);
                                }
                            }
                        }
                        // Passing `v` to a Call/Invoke is safe: outside `loop_blocks` the borrow
                        // ends before/after the loop (and any returned ref dereferenced in the
                        // loop fails `deref_or_store_ptr_disjoint`), and inside `loop_blocks`
                        // `classify_loop_op` treats the call as a spill+reload barrier.
                        OpKind::Call { .. } => {}
                        _ => return true,
                    }
                }
                UseLoc::Term(tbb) => {
                    // Exiting the loop with `v` is safe because exit writebacks synchronize
                    // `(root, field)` before leaving; passing `v` into a loop-internal block
                    // parameter could carry an untracked alias across iterations.
                    let mut enters_loop = false;
                    cx.func.blocks[tbb].term.for_each_target(|t| {
                        if loop_blocks.contains(&t.block) && t.args.contains(&v) {
                            enters_loop = true;
                        }
                    });
                    if enters_loop {
                        return true;
                    }
                }
            }
        }
    }
    false
}

// ── Per-Op Alias & Barrier Classification ─────────────────────────────────────────────────

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-op classifier threading block position, candidate identity, and safe projection bases"
)]
fn classify_loop_op(
    cx: &AnalysisCx<'_>,
    bb: RBlockId,
    op_idx: usize,
    op: &Op,
    is_invoke: bool,
    root: CandidateRoot,
    field: u32,
    field_ty: TypeId,
    needs_unwind_wb: bool,
    loop_blocks: &BTreeSet<RBlockId>,
    safe_proj_bases: &BTreeMap<ValueId, (RBlockId, usize)>,
    last_mut_idx: Option<usize>,
) -> OpClass {
    let cand_root = root.to_place_root();
    let cand_path = root.field_proj_keys(field, field_ty);

    match &op.kind {
        OpKind::Deref(ptr) => {
            if let Some((rr, rp)) = resolve_borrow_place(cx.func, cx.table, cx.defs, *ptr) {
                if rr == cand_root && rp == cand_path {
                    return match op.result {
                        Some(res)
                            if cx.func.values[res].ty == field_ty
                                && cx.func.values[res].carrier == Carrier::Baseline =>
                        {
                            OpClass::CandRead { result: res }
                        }
                        _ => OpClass::Reject,
                    };
                }
            }
            if matches!(root, CandidateRoot::MutRef(p) if peel_thin_mut_ref(cx.func, cx.defs, *ptr) == p)
            {
                return match op.result {
                    None => OpClass::NoTouch,
                    Some(res)
                        if cx.use_sites[res.0 as usize].is_empty()
                            || safe_proj_bases.contains_key(&res) =>
                    {
                        OpClass::NoTouch
                    }
                    _ => OpClass::Reject,
                };
            }
            if deref_or_store_ptr_disjoint(cx, root, field, field_ty, *ptr) {
                OpClass::NoTouch
            } else {
                OpClass::Reject
            }
        }

        OpKind::StoreThrough { ptr, v } => {
            if let Some((rr, rp)) = resolve_borrow_place(cx.func, cx.table, cx.defs, *ptr) {
                if rr == cand_root && rp == cand_path {
                    return if cx.func.values[*v].ty == field_ty
                        && cx.func.values[*v].carrier == Carrier::Baseline
                    {
                        OpClass::CandStore { val: *v }
                    } else {
                        OpClass::Reject
                    };
                }
            }
            if deref_or_store_ptr_disjoint(cx, root, field, field_ty, *ptr) {
                OpClass::NoTouch
            } else {
                OpClass::Reject
            }
        }

        OpKind::BorrowView { .. } => {
            // `BorrowView` computes a place/pointer handle and never loads the leaf scalar at
            // `(root, field)` (and `field_ty` is a non-pointer scalar, so no projection can step
            // through it). Candidate-overlapping escapes were ruled out by
            // `has_escaping_candidate_borrow`, and every `Deref`/`StoreThrough`/`Call` on the
            // resulting view is classified by its own arm.
            OpClass::NoTouch
        }

        OpKind::Copy(src) => {
            if !cx.table.needs_clone(cx.func.values[*src].ty)
                || all_op_operands_disjoint(cx, op, root, field)
            {
                OpClass::NoTouch
            } else {
                OpClass::Reject
            }
        }

        OpKind::Field {
            base,
            variant: None,
            field: f,
        } if safe_proj_bases.contains_key(base) => {
            if *f != field {
                return OpClass::NoTouch;
            }
            let &(def_bb, def_idx) = &safe_proj_bases[base];
            if def_bb != bb || last_mut_idx.is_some_and(|m| m > def_idx && m < op_idx) {
                return OpClass::Reject;
            }
            match op.result {
                Some(res)
                    if cx.func.values[res].ty == field_ty
                        && cx.func.values[res].carrier == Carrier::Baseline =>
                {
                    OpClass::CandRead { result: res }
                }
                _ => OpClass::Reject,
            }
        }

        OpKind::CellLoad(c) => {
            if matches!(root, CandidateRoot::Cell(cand_c) if *c == cand_c) {
                match op.result {
                    None => OpClass::NoTouch,
                    Some(res)
                        if cx.use_sites[res.0 as usize].is_empty()
                            || safe_proj_bases.contains_key(&res) =>
                    {
                        OpClass::NoTouch
                    }
                    _ => OpClass::Reject,
                }
            } else {
                OpClass::NoTouch
            }
        }

        OpKind::CellAlloc(c) | OpKind::CellStore { cell: c, .. } => match root {
            CandidateRoot::Cell(cand_c) if *c == cand_c => OpClass::Reject,
            CandidateRoot::Cell(_) => OpClass::NoTouch,
            CandidateRoot::MutRef(p) => {
                if cx.entry_params.contains(&p) || !cx.addr_taken_cells[*c] {
                    OpClass::NoTouch
                } else {
                    OpClass::Reject
                }
            }
        },

        OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
            if is_loop_local_fresh_agg(cx.func, cx.defs, loop_blocks, *base) {
                OpClass::NoTouch
            } else {
                OpClass::Reject
            }
        }

        OpKind::RawView {
            root: rv_root,
            path,
            ..
        } => match (rv_root, root) {
            (Root::Cell(rc), CandidateRoot::Cell(cc)) if *rc == cc => OpClass::Reject,
            (Root::Value(v), CandidateRoot::MutRef(p))
                if value_aliases_root_or_field(cx, *v, p, field)
                    && !raw_path_is_disjoint_sibling(path, field) =>
            {
                OpClass::Reject
            }
            _ => OpClass::NoTouch,
        },

        OpKind::Assert { cond, .. } => {
            if is_invoke || !needs_unwind_wb {
                // In `RTerm::Invoke`, the `unwind` exit edge gets an automatic split writeback
                // block; when `!needs_unwind_wb`, plain `Assert` cannot observe `root`.
                OpClass::NoTouch
            } else if matches!(cx.func.blocks[bb].term, RTerm::Unreachable) {
                OpClass::Barrier
            } else if matches!(
                peeled_desc(cx.table, cx.func.values[*cond].ty).map(|d| &d.kind),
                Some(TypeKind::Bool)
            ) {
                OpClass::SplitAssert
            } else {
                OpClass::Reject
            }
        }

        OpKind::NativeVec(nv) => classify_native_container_op(
            cx,
            op,
            nv.effects(),
            is_invoke,
            root,
            field,
            needs_unwind_wb,
        ),
        OpKind::SoaVec(soa) => classify_native_container_op(
            cx,
            op,
            soa.effects(),
            is_invoke,
            root,
            field,
            needs_unwind_wb,
        ),
        OpKind::NativeMap(nm) => classify_native_container_op(
            cx,
            op,
            nm.effects(),
            is_invoke,
            root,
            field,
            needs_unwind_wb,
        ),
        OpKind::NativeRc(rc) => classify_native_container_op(
            cx,
            op,
            rc.effects(),
            is_invoke,
            root,
            field,
            needs_unwind_wb,
        ),

        OpKind::SpillRead(_) | OpKind::SpillWrite { .. } => OpClass::Reject,

        OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. } => {
            classify_call_like_op(cx, op, is_invoke, root, field, needs_unwind_wb)
        }

        _ => {
            let fx = op.kind.effects();
            if !fx.may_mutate_memory()
                && !fx.may_panic_or_abort()
                && (!fx.reads_mem() || all_op_operands_disjoint(cx, op, root, field))
            {
                OpClass::NoTouch
            } else {
                OpClass::Reject
            }
        }
    }
}

fn classify_native_container_op(
    cx: &AnalysisCx<'_>,
    op: &Op,
    fx: mires_jir_ssa::repr::OpEffects,
    is_invoke: bool,
    root: CandidateRoot,
    field: u32,
    needs_unwind_wb: bool,
) -> OpClass {
    if fx.calls_unknown() {
        return OpClass::Barrier;
    }
    if !all_op_operands_disjoint(cx, op, root, field) {
        return OpClass::Barrier;
    }
    if !fx.may_panic_or_abort() || is_invoke || !needs_unwind_wb {
        OpClass::NoTouch
    } else {
        // Plain-op unwinding native mutation on a `MutRef` could be observed by `catch_unwind`.
        OpClass::Barrier
    }
}

fn classify_call_like_op(
    cx: &AnalysisCx<'_>,
    op: &Op,
    is_invoke: bool,
    root: CandidateRoot,
    field: u32,
    needs_unwind_wb: bool,
) -> OpClass {
    match &op.kind {
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => return OpClass::NoTouch,
        OpKind::Call {
            callee: RCallee::Nop,
            semantic: CallSemantic::Ordinary,
            ..
        } => return OpClass::NoTouch,
        OpKind::Intrinsic { name, .. } => {
            let is_pure = cx
                .interns
                .and_then(|i| i.str(*name))
                .is_some_and(is_pure_non_aliasing_intrinsic);
            if is_pure && all_op_operands_disjoint(cx, op, root, field) {
                return OpClass::NoTouch;
            }
            return OpClass::Barrier;
        }
        OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } => match semantic {
            CallSemantic::Standard(std_op) => {
                if is_readonly_non_trapping_std_op(cx, *std_op, op, args)
                    && all_op_operands_disjoint(cx, op, root, field)
                {
                    return OpClass::NoTouch;
                }
            }
            CallSemantic::Host(_) => {
                if cx.interns.is_some_and(|i| {
                    classify_pure_js_string_op(cx.func, cx.table, i, semantic, args, op.result)
                        .is_some()
                }) && all_op_operands_disjoint(cx, op, root, field)
                {
                    return OpClass::NoTouch;
                }
            }
            CallSemantic::Ordinary | CallSemantic::RawParts => {
                if let RCallee::Direct { link_name, .. } = callee {
                    if let Some(summary) = cx
                        .interns
                        .zip(cx.effects)
                        .and_then(|(i, e)| e.callee(i, *link_name))
                    {
                        let unwind_ok = (!summary.may_unwind && !summary.may_abort)
                            || is_invoke
                            || !needs_unwind_wb;
                        if unwind_ok
                            && (summary.purity == Purity::Const
                                || (summary.purity <= Purity::Read
                                    && all_op_operands_disjoint(cx, op, root, field)))
                        {
                            return OpClass::NoTouch;
                        }
                    }
                }
            }
            CallSemantic::GlobalAllocator => {}
        },
        _ => {}
    }
    OpClass::Barrier
}

fn is_readonly_non_trapping_std_op(
    cx: &AnalysisCx<'_>,
    std_op: StandardOperation,
    op: &Op,
    args: &[ValueId],
) -> bool {
    if matches!(
        std_op,
        StandardOperation::StrLen
            | StandardOperation::StrIsAscii
            | StandardOperation::NativeVecCapacity
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::VecAsMutSlice
            | StandardOperation::NativeStrLen
            | StandardOperation::NativeStrCapacity
            | StandardOperation::NativeStrAsStr
            | StandardOperation::RcDeref
            | StandardOperation::NativeRcDeref
    ) || std_op.is_type_id_cmp()
    {
        return true;
    }
    StdReadOp::from_standard(std_op).is_some()
        && semantic_ops::call_effect_mask(std_op, Some(cx.table), cx.func, op.result, args)
            .is_some_and(|m| {
                !m.writes_heap()
                    && !m.contains(EffectMask::MAY_THROW)
                    && !m.contains(EffectMask::DIVERGES)
            })
}

fn is_pure_non_aliasing_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ctlz"
            | "cttz"
            | "ctpop"
            | "bswap"
            | "bitreverse"
            | "rotate_left"
            | "rotate_right"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "saturating_add"
            | "saturating_sub"
            | "integer_min"
            | "integer_max"
            | "unchecked_add"
            | "unchecked_sub"
            | "unchecked_mul"
            | "unchecked_shl"
            | "unchecked_shr"
            | "disjoint_bitor"
            | "add_with_overflow"
            | "sub_with_overflow"
            | "mul_with_overflow"
            | "size_of"
            | "min_align_of"
            | "align_of"
            | "likely"
            | "unlikely"
            | "assume"
            | "ptr_metadata"
            | "aggregate_raw_ptr"
            | "slice_get_unchecked"
            | "fabsf32"
            | "fabsf64"
            | "sqrtf32"
            | "sqrtf64"
            | "floorf32"
            | "floorf64"
            | "ceilf32"
            | "ceilf64"
            | "truncf32"
            | "truncf64"
            | "roundf32"
            | "roundf64"
            | "copysignf32"
            | "copysignf64"
            | "minimumf32"
            | "maximumf32"
            | "minimumf64"
            | "maximumf64"
    )
}

fn is_loop_local_fresh_agg(
    func: &Func,
    defs: &DefsTable,
    loop_blocks: &BTreeSet<RBlockId>,
    v: ValueId,
) -> bool {
    let Some((bb, _)) = defs.get(v).copied().flatten() else {
        return false;
    };
    loop_blocks.contains(&bb)
        && matches!(
            def_kind(func, defs, v),
            Some(OpKind::Aggregate { .. } | OpKind::Repeat { .. })
        )
}

fn all_op_operands_disjoint(cx: &AnalysisCx<'_>, op: &Op, root: CandidateRoot, field: u32) -> bool {
    let mut ok = true;
    op.kind.for_each_use(|arg| {
        if !ok {
            return;
        }
        if is_promotable_scalar_ty(cx.table, cx.func.values[arg].ty) {
            return;
        }
        let mut visited = BTreeSet::new();
        if !val_provably_disjoint_from_cand(cx, root, field, arg, 0, &mut visited) {
            ok = false;
        }
    });
    ok
}

/// Proves that a `Deref(ptr)` or `StoreThrough { ptr, .. }` access cannot alias `(root, field)`.
/// Rejects all raw pointers (`RawPointer` / `RawView`).
fn deref_or_store_ptr_disjoint(
    cx: &AnalysisCx<'_>,
    root: CandidateRoot,
    field: u32,
    field_ty: TypeId,
    ptr: ValueId,
) -> bool {
    let Some((rr, rp)) = resolve_safe_deref_place(cx.func, cx.table, cx.defs, ptr) else {
        return false;
    };
    let cand_root = root.to_place_root();
    let cand_path = root.field_proj_keys(field, field_ty);

    // Rule 1: Identical root, disjoint non-union field/const-index, or two distinct non-deref cells.
    if places_provably_disjoint(cx.func, cx.table, cand_root, &cand_path, rr, &rp) {
        return true;
    }

    // Rule 2: Local non-deref cell vs entry-param `&mut S` (or non-addr-taken local cell).
    if let (PlaceRoot::Cell(other_c), CandidateRoot::MutRef(p)) = (rr, root) {
        if !rp.contains(&ProjKey::Deref)
            && (cx.entry_params.contains(&p) || !cx.addr_taken_cells[other_c])
        {
            return true;
        }
    }

    // Rule 3: Safe Rust reference whose root value is provably disjoint from `(root, field)`
    // (e.g. a sibling `&[u8]` field `self.input`, a distinct `&[u8]`/`&mut [u8]` entry parameter,
    // or a `Vec::as_slice` / `NativeVec::AsSlice` buffer on a sibling field/disjoint cell/param).
    if rp.first() == Some(&ProjKey::Deref) {
        if let PlaceRoot::Value(v) = rr {
            let can_trust_noalias = match root {
                CandidateRoot::MutRef(p) => cx.entry_params.contains(&p),
                CandidateRoot::Cell(_) => true,
            };
            if can_trust_noalias {
                let mut visited = BTreeSet::new();
                if val_provably_disjoint_from_cand(cx, root, field, v, 0, &mut visited) {
                    return true;
                }
            }
        }
    }

    false
}

/// Conservative backward provenance proof: returns `true` ONLY when `val` is provably independent
/// of `(root, field)` (so dereferencing or passing `val` as a safe reference/container cannot
/// read or write `(root, field)`).
fn val_provably_disjoint_from_cand(
    cx: &AnalysisCx<'_>,
    root: CandidateRoot,
    field: u32,
    val: ValueId,
    depth: u8,
    visited: &mut BTreeSet<ValueId>,
) -> bool {
    if depth >= MAX_PROVENANCE_DEPTH {
        return false;
    }
    let v = peel_copy_or_move(cx.func, cx.defs, val);
    if matches!(root, CandidateRoot::MutRef(p) if v == p) {
        return false;
    }
    if !visited.insert(v) {
        // Cycle through loop-carried phi whose other edges are being verified.
        return true;
    }

    let ok = match def_kind(cx.func, cx.defs, v) {
        None => {
            if cx.entry_params.contains(&v) {
                // Distinct entry parameter: Rust `&mut` noalias guarantees disjointness only
                // when `root` itself is an entry-param `&mut S` or a local unescaped `Cell`.
                match root {
                    CandidateRoot::MutRef(p) => cx.entry_params.contains(&p),
                    CandidateRoot::Cell(_) => true,
                }
            } else {
                // Non-entry `BlockParam`: disjoint iff every incoming edge arg is disjoint.
                block_param_disjoint_from_cand(cx, root, field, v, depth, visited)
            }
        }
        Some(OpKind::Const(_)) => match root {
            CandidateRoot::MutRef(p) => cx.entry_params.contains(&p),
            CandidateRoot::Cell(_) => true,
        },
        Some(OpKind::CellLoad(c)) => match root {
            CandidateRoot::Cell(cc) => *c != cc,
            CandidateRoot::MutRef(p) => cx.entry_params.contains(&p) || !cx.addr_taken_cells[*c],
        },
        Some(OpKind::BorrowView { .. }) => {
            if let Some((br, bp)) = resolve_borrow_place(cx.func, cx.table, cx.defs, v) {
                match (br, root) {
                    (PlaceRoot::Value(rv), CandidateRoot::MutRef(p))
                        if peel_thin_mut_ref(cx.func, cx.defs, rv) == p =>
                    {
                        // Disjoint sibling field of `p` (e.g. `&self.input` or `&mut self.out`).
                        matches!(
                            bp.as_slice(),
                            [ProjKey::Deref, ProjKey::Field { field: f, .. }, ..] if *f != field
                        )
                    }
                    (PlaceRoot::Cell(bc), CandidateRoot::Cell(cc)) if bc == cc => {
                        matches!(bp.as_slice(), [ProjKey::Field { field: f, .. }, ..] if *f != field)
                    }
                    (PlaceRoot::Cell(_), CandidateRoot::Cell(_)) => !bp.contains(&ProjKey::Deref),
                    (PlaceRoot::Cell(bc), CandidateRoot::MutRef(p)) => {
                        !bp.contains(&ProjKey::Deref)
                            && (cx.entry_params.contains(&p) || !cx.addr_taken_cells[bc])
                    }
                    (PlaceRoot::Value(rv), _) => {
                        val_provably_disjoint_from_cand(cx, root, field, rv, depth + 1, visited)
                    }
                }
            } else {
                false
            }
        }
        Some(OpKind::Field {
            base,
            variant: None,
            field: f,
        }) => {
            let is_cand_sibling_deref = match (def_kind(cx.func, cx.defs, *base), root) {
                (Some(OpKind::Deref(ptr)), CandidateRoot::MutRef(p)) => {
                    peel_thin_mut_ref(cx.func, cx.defs, *ptr) == p && *f != field
                }
                (Some(OpKind::CellLoad(c)), CandidateRoot::Cell(cc)) => *c == cc && *f != field,
                _ => false,
            };
            is_cand_sibling_deref
                || val_provably_disjoint_from_cand(cx, root, field, *base, depth + 1, visited)
        }
        Some(OpKind::Deref(ptr)) => {
            if let Some((br, bp)) = resolve_borrow_place(cx.func, cx.table, cx.defs, *ptr) {
                match (br, root) {
                    (PlaceRoot::Value(rv), CandidateRoot::MutRef(p))
                        if peel_thin_mut_ref(cx.func, cx.defs, rv) == p =>
                    {
                        matches!(
                            bp.as_slice(),
                            [ProjKey::Deref, ProjKey::Field { field: f, .. }, ..] if *f != field
                        )
                    }
                    (PlaceRoot::Cell(bc), CandidateRoot::Cell(cc)) if bc == cc => {
                        matches!(bp.as_slice(), [ProjKey::Field { field: f, .. }, ..] if *f != field)
                    }
                    _ => val_provably_disjoint_from_cand(cx, root, field, *ptr, depth + 1, visited),
                }
            } else {
                val_provably_disjoint_from_cand(cx, root, field, *ptr, depth + 1, visited)
            }
        }
        Some(OpKind::Cast {
            kind: CastKind::Subtype | CastKind::PointerCoercion,
            v: src,
            ..
        }) => val_provably_disjoint_from_cand(cx, root, field, *src, depth + 1, visited),
        Some(OpKind::SliceView { ptr, .. }) => {
            val_provably_disjoint_from_cand(cx, root, field, *ptr, depth + 1, visited)
        }
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(std_op),
            args,
            ..
        }) if args.len() == 1 && StdReadOp::from_standard(*std_op).is_some() => {
            val_provably_disjoint_from_cand(cx, root, field, args[0], depth + 1, visited)
        }
        Some(OpKind::NativeVec(nv)) => match nv.action {
            NativeVecAction::AsSlice { vec }
            | NativeVecAction::AsMutSlice { vec }
            | NativeVecAction::AsPtr { vec }
            | NativeVecAction::AsMutPtr { vec } => {
                val_provably_disjoint_from_cand(cx, root, field, vec, depth + 1, visited)
            }
            _ => false,
        },
        Some(OpKind::SoaVec(soa)) => match soa.action {
            SoaVecAction::AsSlice { vec }
            | SoaVecAction::AsMutSlice { vec }
            | SoaVecAction::AsPtr { vec }
            | SoaVecAction::AsMutPtr { vec } => {
                val_provably_disjoint_from_cand(cx, root, field, vec, depth + 1, visited)
            }
            SoaVecAction::SliceGetUnchecked { slice, .. } => {
                val_provably_disjoint_from_cand(cx, root, field, slice, depth + 1, visited)
            }
            _ => false,
        },
        Some(OpKind::NativeRc(rc)) => match &rc.action {
            NativeRcAction::Deref { recv } => {
                val_provably_disjoint_from_cand(cx, root, field, *recv, depth + 1, visited)
            }
            _ => false,
        },
        Some(OpKind::NativeMap(nm)) => match &nm.action {
            NativeMapAction::SlotReadRef { map, .. } | NativeMapAction::SlotReadVal { map, .. } => {
                val_provably_disjoint_from_cand(cx, root, field, *map, depth + 1, visited)
            }
            _ => false,
        },
        _ => false,
    };

    visited.remove(&v);
    ok
}

fn block_param_disjoint_from_cand(
    cx: &AnalysisCx<'_>,
    root: CandidateRoot,
    field: u32,
    param: ValueId,
    depth: u8,
    visited: &mut BTreeSet<ValueId>,
) -> bool {
    let Some(param_bb) = cx.def_block[param] else {
        return false;
    };
    let Some(pos) = cx.func.blocks[param_bb]
        .params
        .iter()
        .position(|&p| p == param)
    else {
        return false;
    };
    let mut saw_edge = false;
    for pred in cx.cfg.reachable_preds(param_bb) {
        for (target, args) in cx.func.blocks[pred].term.edges() {
            if target != param_bb {
                continue;
            }
            let Some(&arg) = args.get(pos) else {
                return false;
            };
            saw_edge = true;
            if !val_provably_disjoint_from_cand(cx, root, field, arg, depth + 1, visited) {
                return false;
            }
        }
    }
    saw_edge
}

/// Returns `true` iff at least one loop backedge `latch -> header` is reachable from `header`
/// inside `loop_blocks` without entering any block in `barrier_blocks`.
fn has_barrier_free_backedge(
    func: &Func,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    barrier_blocks: &BTreeSet<RBlockId>,
) -> bool {
    if barrier_blocks.contains(&header) {
        return false;
    }
    let mut visited = BTreeSet::new();
    let mut work = VecDeque::new();
    visited.insert(header);
    work.push_back(header);
    while let Some(bb) = work.pop_front() {
        let mut found_backedge = false;
        func.blocks[bb].term.for_each_succ(|succ| {
            if succ == header {
                found_backedge = true;
            } else if loop_blocks.contains(&succ)
                && !barrier_blocks.contains(&succ)
                && visited.insert(succ)
            {
                work.push_back(succ);
            }
        });
        if found_backedge {
            return true;
        }
    }
    false
}

// ── SSA Construction & Loop Rewrite ───────────────────────────────────────────────────────

fn emit_field_load(
    func: &mut FuncMut<'_>,
    ops: &mut Vec<Op>,
    cand: &CandidatePlan,
    origin: OriginId,
) -> ValueId {
    let fv = func.push_value(cand.imm_view_ty, Carrier::Baseline, origin);
    ops.push(Op {
        result: Some(fv),
        kind: OpKind::BorrowView {
            root: cand.key.root.to_ir_root(),
            path: cand.key.root.field_path(cand.key.field, cand.field_ty),
            mutable: false,
        },
        origin,
    });
    let val = func.push_value(cand.field_ty, Carrier::Baseline, origin);
    ops.push(Op {
        result: Some(val),
        kind: OpKind::Deref(fv),
        origin,
    });
    val
}

fn emit_field_store(
    func: &mut FuncMut<'_>,
    ops: &mut Vec<Op>,
    cand: &CandidatePlan,
    val: ValueId,
    origin: OriginId,
) {
    let fv = func.push_value(cand.mut_view_ty, Carrier::Baseline, origin);
    ops.push(Op {
        result: Some(fv),
        kind: OpKind::BorrowView {
            root: cand.key.root.to_ir_root(),
            path: cand.key.root.field_path(cand.key.field, cand.field_ty),
            mutable: true,
        },
        origin,
    });
    ops.push(Op {
        result: None,
        kind: OpKind::StoreThrough { ptr: fv, v: val },
        origin,
    });
}

/// Materializes the dedicated preheader block `pre_bb` so it is the sole outside predecessor of
/// `header` terminating in `RTerm::Goto(header)`.
fn materialize_preheader(
    func: &mut FuncMut<'_>,
    header: RBlockId,
    plan: PreheaderPlan,
) -> (RBlockId, Option<(RBlockId, Vec<RBlockId>)>) {
    match plan {
        PreheaderPlan::ExistingGoto(pred) => (pred, None),
        PreheaderPlan::SplitSingleSwitchArm { pred, arm } => {
            let pre_bb = RBlockId(func.blocks.len() as u32);
            let orig_target = match func.term_mut(pred) {
                RTerm::Switch { cases, default, .. } => {
                    let slot = match arm {
                        SwitchArm::Case(ci) => &mut cases[ci].target,
                        SwitchArm::Default => default,
                    };
                    std::mem::replace(slot, BlockTarget::bare(pre_bb))
                }
                _ => unreachable!("invariant: SplitSingleSwitchArm predecessor ends in Switch"),
            };
            let pushed = func.blocks_mut().push(RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Goto(orig_target),
            });
            debug_assert_eq!(pushed, pre_bb);
            (pre_bb, Some((pre_bb, vec![pred])))
        }
        PreheaderPlan::MergeOutsidePreds(outside_preds) => {
            let header_param_specs: Vec<(TypeId, Carrier, OriginId)> = func.blocks[header]
                .params
                .iter()
                .map(|&p| {
                    let def = func.values[p];
                    (def.ty, def.carrier, def.origin)
                })
                .collect();
            let mut pre_params = Vec::with_capacity(header_param_specs.len());
            for (ty, carrier, origin) in header_param_specs {
                pre_params.push(func.push_value(ty, carrier, origin));
            }
            let pre_bb = RBlockId(func.blocks.len() as u32);
            let pushed = func.blocks_mut().push(RBlock {
                params: pre_params.clone(),
                plain_ops: Vec::new(),
                term: RTerm::Goto(BlockTarget::new(header, pre_params)),
            });
            debug_assert_eq!(pushed, pre_bb);
            for &pred in &outside_preds {
                func.term_mut(pred).for_each_target_mut(|target| {
                    if target.block == header {
                        target.block = pre_bb;
                    }
                });
            }
            (pre_bb, Some((pre_bb, outside_preds)))
        }
    }
}

/// Computes minimal SSA phi placement (`{ header } ∪ IDF(def_blocks)`) restricted to
/// `loop_blocks` for each promoted candidate.
fn compute_loop_phi_blocks(
    func: &Func,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    promoted: &[CandidatePlan],
) -> (Vec<BTreeSet<RBlockId>>, BTreeMap<RBlockId, Vec<usize>>) {
    // Dominance frontier restricted to non-header join blocks inside `loop_blocks`.
    let mut df: BTreeMap<RBlockId, BTreeSet<RBlockId>> = BTreeMap::new();
    for &b in loop_blocks {
        if b == header {
            continue;
        }
        let preds: Vec<RBlockId> = cfg.reachable_preds(b).collect();
        if preds.len() < 2 {
            continue;
        }
        let Some(idom_b) = cfg.doms.idom[b] else {
            continue;
        };
        for p in preds {
            let mut runner = p;
            while runner != idom_b {
                df.entry(runner).or_default().insert(b);
                let Some(next) = cfg.doms.idom[runner] else {
                    break;
                };
                runner = next;
            }
        }
    }

    let mut invoke_reload_at: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
    let mut all_phi_blocks = Vec::with_capacity(promoted.len());

    for (c_idx, cand) in promoted.iter().enumerate() {
        let mut def_blocks: BTreeSet<RBlockId> = BTreeSet::new();
        def_blocks.insert(header);
        for &(bb, _) in cand.stores.keys() {
            def_blocks.insert(bb);
        }
        for &(bb, op_idx) in &cand.barriers {
            if op_idx == func.blocks[bb].plain_ops.len() {
                if let RTerm::Invoke { normal, .. } = &func.blocks[bb].term {
                    if loop_blocks.contains(&normal.block) {
                        invoke_reload_at
                            .entry(normal.block)
                            .or_default()
                            .push(c_idx);
                        def_blocks.insert(normal.block);
                    }
                }
            } else {
                def_blocks.insert(bb);
            }
        }

        let mut phi_blocks: BTreeSet<RBlockId> = BTreeSet::new();
        phi_blocks.insert(header);
        let mut work: Vec<RBlockId> = def_blocks.into_iter().collect();
        while let Some(x) = work.pop() {
            if let Some(frontier) = df.get(&x) {
                for &y in frontier {
                    if phi_blocks.insert(y) {
                        work.push(y);
                    }
                }
            }
        }
        all_phi_blocks.push(phi_blocks);
    }

    (all_phi_blocks, invoke_reload_at)
}

fn apply_loop_promotion(
    func: &mut FuncMut<'_>,
    cfg: &Cfg,
    moved_vals: &IndexVec<ValueId, bool>,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    preheader_plan: PreheaderPlan,
    promoted: &[CandidatePlan],
) -> AddedBlocks {
    let mut added = AddedBlocks {
        preheader: None,
        internal_from: Vec::new(),
        exit_edges: Vec::new(),
    };

    // 1. Materialize preheader and emit initial field loads.
    let (pre_bb, pre_added) = materialize_preheader(func, header, preheader_plan);
    added.preheader = pre_added;
    let mut pre_ops = Vec::with_capacity(promoted.len() * 2);
    let mut init_vals = Vec::with_capacity(promoted.len());
    for cand in promoted {
        let init_val = emit_field_load(func, &mut pre_ops, cand, cand.origin);
        init_vals.push(init_val);
    }
    func.plain_ops_mut(pre_bb).extend(pre_ops);

    // 2. Compute minimal SSA block-parameter sites and attach new `BlockParam`s.
    let (phi_blocks, invoke_reload_at) =
        compute_loop_phi_blocks(func, cfg, header, loop_blocks, promoted);

    let rpo_loop_blocks: Vec<RBlockId> = cfg
        .doms
        .rpo
        .iter()
        .copied()
        .filter(|bb| loop_blocks.contains(bb))
        .collect();

    let mut phi_map: BTreeMap<(RBlockId, usize), ValueId> = BTreeMap::new();
    for &bb in &rpo_loop_blocks {
        for (c_idx, cand) in promoted.iter().enumerate() {
            if phi_blocks[c_idx].contains(&bb) {
                let phi = func.push_value(cand.field_ty, Carrier::Baseline, cand.origin);
                func.blocks_mut()[bb].params.push(phi);
                phi_map.insert((bb, c_idx), phi);
            }
        }
    }

    // Index per-site actions across all promoted fields in this batch.
    let site_actions = build_batch_site_actions(promoted);

    // 3. Rewrite every block in `rpo_loop_blocks`, updating SSA values and splitting `Assert`s.
    let mut tail_block: BTreeMap<RBlockId, RBlockId> = BTreeMap::new();
    let mut exit_vals: BTreeMap<RBlockId, Vec<ValueId>> = BTreeMap::new();
    let mut orig_plain_lens: BTreeMap<RBlockId, usize> = BTreeMap::new();

    for &bb in &rpo_loop_blocks {
        let idom_exit_vals = cfg.doms.idom[bb].and_then(|idom_bb| exit_vals.get(&idom_bb));
        let mut cur_vals = Vec::with_capacity(promoted.len());
        for c_idx in 0..promoted.len() {
            let val = if let Some(&phi) = phi_map.get(&(bb, c_idx)) {
                phi
            } else {
                idom_exit_vals
                    .expect("invariant: non-header loop block has dominating predecessor in loop")
                    [c_idx]
            };
            cur_vals.push(val);
        }

        let orig_len = func.blocks[bb].plain_ops.len();
        orig_plain_lens.insert(bb, orig_len);

        let cur_bb = rewrite_loop_block(
            func,
            moved_vals,
            bb,
            promoted,
            &site_actions,
            invoke_reload_at.get(&bb).map(Vec::as_slice).unwrap_or(&[]),
            &mut cur_vals,
            &mut added.internal_from,
        );
        tail_block.insert(bb, cur_bb);
        exit_vals.insert(bb, cur_vals);
    }

    // 4. Patch `pre_bb -> header` edge with `init_vals`.
    match func.term_mut(pre_bb) {
        RTerm::Goto(target) if target.block == header => {
            target.args.extend(init_vals);
        }
        _ => unreachable!("invariant: materialized preheader terminates in Goto(header)"),
    }

    // 5. Patch all outgoing edges from `loop_blocks` (internal SSA args + exit writebacks).
    for &bb in &rpo_loop_blocks {
        let src = tail_block[&bb];
        let vals = &exit_vals[&bb];
        let invoke_barriers: BTreeSet<usize> = site_actions
            .barriers
            .get(&(bb, orig_plain_lens[&bb]))
            .map(|v| v.iter().copied().collect())
            .unwrap_or_default();
        patch_block_outgoing_edges(
            func,
            bb,
            src,
            vals,
            loop_blocks,
            promoted,
            &phi_map,
            &invoke_barriers,
            &mut added.exit_edges,
        );
    }

    added
}

struct BatchSiteActions {
    reads: BTreeMap<(RBlockId, usize), usize>,
    stores: BTreeMap<(RBlockId, usize), (usize, ValueId)>,
    barriers: BTreeMap<(RBlockId, usize), Vec<usize>>,
    split_asserts: BTreeMap<(RBlockId, usize), Vec<usize>>,
}

fn build_batch_site_actions(promoted: &[CandidatePlan]) -> BatchSiteActions {
    let mut reads = BTreeMap::new();
    let mut stores = BTreeMap::new();
    let mut barriers: BTreeMap<(RBlockId, usize), Vec<usize>> = BTreeMap::new();
    let mut split_asserts: BTreeMap<(RBlockId, usize), Vec<usize>> = BTreeMap::new();

    for (c_idx, cand) in promoted.iter().enumerate() {
        for &site in cand.reads.keys() {
            reads.insert(site, c_idx);
        }
        for (&site, &val) in &cand.stores {
            stores.insert(site, (c_idx, val));
        }
        for &site in &cand.barriers {
            barriers.entry(site).or_default().push(c_idx);
        }
        for &site in &cand.split_asserts {
            split_asserts.entry(site).or_default().push(c_idx);
        }
    }

    BatchSiteActions {
        reads,
        stores,
        barriers,
        split_asserts,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-block SSA rewriter threading current block cursor, candidate plans, and split-block log"
)]
fn rewrite_loop_block(
    func: &mut FuncMut<'_>,
    moved_vals: &IndexVec<ValueId, bool>,
    bb: RBlockId,
    promoted: &[CandidatePlan],
    actions: &BatchSiteActions,
    invoke_reloads: &[usize],
    cur_vals: &mut [ValueId],
    new_internal: &mut Vec<(RBlockId, RBlockId)>,
) -> RBlockId {
    let orig_plain = std::mem::take(func.plain_ops_mut(bb));
    let orig_plain_len = orig_plain.len();
    let orig_term = std::mem::replace(func.term_mut(bb), RTerm::Unreachable);
    let block_diverges = matches!(orig_term, RTerm::Unreachable);

    let mut cur_bb = bb;
    let mut out_ops: Vec<Op> = Vec::with_capacity(orig_plain_len + 4);

    // Reload promoted fields at the top of a private `Invoke` normal successor.
    for &c_idx in invoke_reloads {
        let reloaded =
            emit_field_load(func, &mut out_ops, &promoted[c_idx], promoted[c_idx].origin);
        cur_vals[c_idx] = reloaded;
    }

    for (op_idx, op) in orig_plain.into_iter().enumerate() {
        let site = (bb, op_idx);
        if let Some(&c_idx) = actions.reads.get(&site) {
            out_ops.push(Op {
                result: op.result,
                kind: OpKind::Copy(cur_vals[c_idx]),
                origin: op.origin,
            });
            continue;
        }
        if let Some(&(c_idx, val)) = actions.stores.get(&site) {
            if moved_vals.get(val).copied().unwrap_or(false) {
                let copied =
                    func.push_value(promoted[c_idx].field_ty, Carrier::Baseline, op.origin);
                out_ops.push(Op {
                    result: Some(copied),
                    kind: OpKind::Copy(val),
                    origin: op.origin,
                });
                cur_vals[c_idx] = copied;
            } else {
                cur_vals[c_idx] = val;
            }
            continue;
        }
        if let Some(wb_cands) = actions.split_asserts.get(&site) {
            let OpKind::Assert { cond, expected, .. } = &op.kind else {
                unreachable!("invariant: split_asserts only records OpKind::Assert sites");
            };
            let (cond, expected) = (*cond, *expected);
            let scrut_ty = func.values[cond].ty;
            let mut trap_ops = Vec::with_capacity(wb_cands.len() * 2 + 1);
            for &c_idx in wb_cands {
                emit_field_store(
                    func,
                    &mut trap_ops,
                    &promoted[c_idx],
                    cur_vals[c_idx],
                    op.origin,
                );
            }
            trap_ops.push(op);

            let trap_bb = RBlockId(func.blocks.len() as u32);
            let pushed_trap = func.blocks_mut().push(RBlock {
                params: Vec::new(),
                plain_ops: trap_ops,
                term: RTerm::Unreachable,
            });
            debug_assert_eq!(pushed_trap, trap_bb);

            let cont_bb = RBlockId(func.blocks.len() as u32);
            let pushed_cont = func.blocks_mut().push(RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Unreachable,
            });
            debug_assert_eq!(pushed_cont, cont_bb);
            new_internal.push((bb, cont_bb));

            *func.plain_ops_mut(cur_bb) = std::mem::take(&mut out_ops);
            let (case0, def) = if expected {
                (trap_bb, cont_bb)
            } else {
                (cont_bb, trap_bb)
            };
            *func.term_mut(cur_bb) = RTerm::Switch {
                scrut: cond,
                scrut_ty,
                cases: vec![SwitchCase::bare(0, case0)],
                default: BlockTarget::bare(def),
            };
            cur_bb = cont_bb;
            continue;
        }
        if let Some(barrier_cands) = actions.barriers.get(&site) {
            let origin = op.origin;
            for &c_idx in barrier_cands {
                emit_field_store(
                    func,
                    &mut out_ops,
                    &promoted[c_idx],
                    cur_vals[c_idx],
                    origin,
                );
            }
            out_ops.push(op);
            if !block_diverges {
                for &c_idx in barrier_cands {
                    let reloaded = emit_field_load(func, &mut out_ops, &promoted[c_idx], origin);
                    cur_vals[c_idx] = reloaded;
                }
            }
            continue;
        }
        out_ops.push(op);
    }

    // Spill before an `Invoke` barrier (ensures both callee and unwind path observe up-to-date
    // memory) or before a defensive `Return`/`Throw` inside the loop.
    match &orig_term {
        RTerm::Invoke { op, .. } => {
            if let Some(inv_cands) = actions.barriers.get(&(bb, orig_plain_len)) {
                let origin = op.origin();
                for &c_idx in inv_cands {
                    emit_field_store(
                        func,
                        &mut out_ops,
                        &promoted[c_idx],
                        cur_vals[c_idx],
                        origin,
                    );
                }
            }
        }
        RTerm::Return(_) | RTerm::Throw(_) => {
            for (c_idx, cand) in promoted.iter().enumerate() {
                emit_field_store(func, &mut out_ops, cand, cur_vals[c_idx], cand.origin);
            }
        }
        _ => {}
    }

    *func.plain_ops_mut(cur_bb) = out_ops;
    *func.term_mut(cur_bb) = orig_term;
    cur_bb
}

#[expect(
    clippy::too_many_arguments,
    reason = "outgoing edge patcher threading block context, exit values, phi map, and outer-loop log"
)]
fn patch_block_outgoing_edges(
    func: &mut FuncMut<'_>,
    orig_bb: RBlockId,
    src: RBlockId,
    vals: &[ValueId],
    loop_blocks: &BTreeSet<RBlockId>,
    promoted: &[CandidatePlan],
    phi_map: &BTreeMap<(RBlockId, usize), ValueId>,
    invoke_barriers: &BTreeSet<usize>,
    exit_edges: &mut Vec<(RBlockId, RBlockId, RBlockId)>,
) {
    let mut term = std::mem::replace(func.term_mut(src), RTerm::Unreachable);
    match &mut term {
        RTerm::Goto(target) => {
            if loop_blocks.contains(&target.block) {
                append_internal_phi_args(target, vals, promoted.len(), phi_map);
            } else {
                let mut wb_ops = Vec::with_capacity(promoted.len() * 2);
                for (c_idx, cand) in promoted.iter().enumerate() {
                    emit_field_store(func, &mut wb_ops, cand, vals[c_idx], cand.origin);
                }
                func.plain_ops_mut(src).extend(wb_ops);
            }
        }
        RTerm::Switch { cases, default, .. } => {
            let all_cands: Vec<usize> = (0..promoted.len()).collect();
            let mut dedup: Vec<(BlockTarget, RBlockId)> = Vec::new();
            for case in cases.iter_mut() {
                patch_switch_target(
                    func,
                    orig_bb,
                    &mut case.target,
                    vals,
                    loop_blocks,
                    promoted,
                    phi_map,
                    &all_cands,
                    &mut dedup,
                    exit_edges,
                );
            }
            patch_switch_target(
                func,
                orig_bb,
                default,
                vals,
                loop_blocks,
                promoted,
                phi_map,
                &all_cands,
                &mut dedup,
                exit_edges,
            );
        }
        RTerm::Invoke { normal, unwind, .. } => {
            let non_barrier_cands: Vec<usize> = (0..promoted.len())
                .filter(|c_idx| !invoke_barriers.contains(c_idx))
                .collect();
            if loop_blocks.contains(&normal.block) {
                append_internal_phi_args(normal, vals, promoted.len(), phi_map);
            } else if !non_barrier_cands.is_empty() {
                let dst = normal.block;
                let wb_bb = emit_split_exit_wb(func, normal, vals, promoted, &non_barrier_cands);
                exit_edges.push((orig_bb, dst, wb_bb));
            }
            let unwind_wb_cands: Vec<usize> = non_barrier_cands
                .into_iter()
                .filter(|&c_idx| promoted[c_idx].needs_unwind_wb)
                .collect();
            if !loop_blocks.contains(&unwind.block) && !unwind_wb_cands.is_empty() {
                let dst = unwind.block;
                let wb_bb = emit_split_exit_wb(func, unwind, vals, promoted, &unwind_wb_cands);
                exit_edges.push((orig_bb, dst, wb_bb));
            }
        }
        RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
    }
    *func.term_mut(src) = term;
}

fn append_internal_phi_args(
    target: &mut BlockTarget,
    vals: &[ValueId],
    cand_count: usize,
    phi_map: &BTreeMap<(RBlockId, usize), ValueId>,
) {
    for (c_idx, &val) in vals.iter().enumerate().take(cand_count) {
        if phi_map.contains_key(&(target.block, c_idx)) {
            target.args.push(val);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "switch-arm helper threading dedup table and exit-edge log"
)]
fn patch_switch_target(
    func: &mut FuncMut<'_>,
    orig_bb: RBlockId,
    target: &mut BlockTarget,
    vals: &[ValueId],
    loop_blocks: &BTreeSet<RBlockId>,
    promoted: &[CandidatePlan],
    phi_map: &BTreeMap<(RBlockId, usize), ValueId>,
    wb_cands: &[usize],
    dedup: &mut Vec<(BlockTarget, RBlockId)>,
    exit_edges: &mut Vec<(RBlockId, RBlockId, RBlockId)>,
) {
    if loop_blocks.contains(&target.block) {
        append_internal_phi_args(target, vals, promoted.len(), phi_map);
        return;
    }
    if let Some((_, wb_bb)) = dedup.iter().find(|(t, _)| t == target) {
        *target = BlockTarget::bare(*wb_bb);
        return;
    }
    let orig_snapshot = target.clone();
    let dst = target.block;
    let wb_bb = emit_split_exit_wb(func, target, vals, promoted, wb_cands);
    dedup.push((orig_snapshot, wb_bb));
    exit_edges.push((orig_bb, dst, wb_bb));
}

fn emit_split_exit_wb(
    func: &mut FuncMut<'_>,
    target: &mut BlockTarget,
    vals: &[ValueId],
    promoted: &[CandidatePlan],
    wb_cands: &[usize],
) -> RBlockId {
    let mut wb_ops = Vec::with_capacity(wb_cands.len() * 2);
    for &c_idx in wb_cands {
        emit_field_store(
            func,
            &mut wb_ops,
            &promoted[c_idx],
            vals[c_idx],
            promoted[c_idx].origin,
        );
    }
    let wb_bb = RBlockId(func.blocks.len() as u32);
    let orig_target = std::mem::replace(target, BlockTarget::bare(wb_bb));
    let pushed = func.blocks_mut().push(RBlock {
        params: Vec::new(),
        plain_ops: wb_ops,
        term: RTerm::Goto(orig_target),
    });
    debug_assert_eq!(pushed, wb_bb);
    wb_bb
}

fn propagate_added_blocks_to_outer_loops(
    outer_loops: &mut [(RBlockId, BTreeSet<RBlockId>)],
    inner_header: RBlockId,
    added: &AddedBlocks,
) {
    for (_, outer_blocks) in outer_loops {
        if let Some((pre_bb, preds)) = &added.preheader {
            if outer_blocks.contains(&inner_header)
                && preds.iter().all(|p| outer_blocks.contains(p))
            {
                outer_blocks.insert(*pre_bb);
            }
        }
        for &(orig_bb, cont_bb) in &added.internal_from {
            if outer_blocks.contains(&orig_bb) {
                outer_blocks.insert(cont_bb);
            }
        }
        for &(orig_bb, dst_bb, wb_bb) in &added.exit_edges {
            if outer_blocks.contains(&orig_bb) && outer_blocks.contains(&dst_bb) {
                outer_blocks.insert(wb_bb);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::interns::StrId;
    use crate::jir::origin::CallerLocation;
    use crate::jir::repr::{
        CallLikeThrowingOpKind, CarrierPolicy, FuncBuilder, NativeVecMeta, NativeVecOp,
        NativeVecStorage, RAssertMessage, TypedArrayKind,
    };
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, ConstTree, DefinitionId, ItemId, Signature, TypeId,
    };
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor,
    };

    const UNIT: TypeId = TypeId(0);
    const BOOL: TypeId = TypeId(1);
    const U8: TypeId = TypeId(2);
    const U32: TypeId = TypeId(3);
    const SLICE_U8: TypeId = TypeId(4);
    const REF_SLICE_U8: TypeId = TypeId(5);
    const REF_U8: TypeId = TypeId(6);
    const REF_U32: TypeId = TypeId(7);
    const REF_MUT_U32: TypeId = TypeId(8);
    const PARSER: TypeId = TypeId(9);
    const REF_MUT_PARSER: TypeId = TypeId(10);
    const RAW_MUT_U32: TypeId = TypeId(11);
    const UNION_PAIR: TypeId = TypeId(12);
    const REF_MUT_UNION: TypeId = TypeId(13);
    const VEC_U8: TypeId = TypeId(14);
    const REF_MUT_VEC_U8: TypeId = TypeId(15);
    const PARSER_WITH_VEC: TypeId = TypeId(16);
    const REF_MUT_PARSER_WITH_VEC: TypeId = TypeId(17);
    const O: OriginId = OriginId(0);

    fn insert_base_test_types(table: &mut TypeTable) {
        let align1 = std::num::NonZeroU64::MIN;
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");

        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, align1),
            js: JsFacts::plain(BOOL),
        });
        let mut u8_js = JsFacts::plain(U8);
        u8_js.byte_element = true;
        u8_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        table.insert(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, align1),
            js: u8_js,
        });
        let mut u32_js = JsFacts::plain(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        table.insert(TypeDescriptor {
            id: SLICE_U8,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::default(),
            js: JsFacts::plain(SLICE_U8),
        });
        for (id, pointee, form, mutable) in [
            (REF_SLICE_U8, SLICE_U8, PointerForm::FatSlice, false),
            (REF_U8, U8, PointerForm::Slot, false),
            (REF_U32, U32, PointerForm::Slot, false),
            (REF_MUT_U32, U32, PointerForm::Slot, true),
            (REF_MUT_PARSER, PARSER, PointerForm::Thin, true),
            (REF_MUT_UNION, UNION_PAIR, PointerForm::Thin, true),
            (REF_MUT_VEC_U8, VEC_U8, PointerForm::Thin, true),
            (
                REF_MUT_PARSER_WITH_VEC,
                PARSER_WITH_VEC,
                PointerForm::Thin,
                true,
            ),
        ] {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(form);
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(
                    if form == PointerForm::FatSlice { 16 } else { 8 },
                    align8,
                ),
                js,
            });
        }
        let mut raw_u32_js = JsFacts::plain(RAW_MUT_U32);
        raw_u32_js.shape = JsShape::Pointer(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: RAW_MUT_U32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, align8),
            js: raw_u32_js,
        });
    }

    fn insert_adt_test_types(table: &mut TypeTable) {
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");

        // `struct Parser { pos: u32, end: u32 }`
        let mut parser_js = JsFacts::plain(PARSER);
        parser_js.is_indirect = true;
        parser_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: PARSER,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(1),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(2)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(3)),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: parser_js,
        });

        // `union UnionPair { a: u32, b: u32 }`
        let mut union_js = JsFacts::plain(UNION_PAIR);
        union_js.is_indirect = true;
        union_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: UNION_PAIR,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: StrId(4),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(5)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(6)),
                            ty: U32,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: union_js,
        });

        // `Vec<u8, Global>` placeholder struct for `NativeVec::Push` invoke test.
        let mut vec_js = JsFacts::plain(VEC_U8);
        vec_js.is_indirect = true;
        vec_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: VEC_U8,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: vec![U8],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(7),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(crate::jir::types::HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: vec_js,
        });

        // `struct ParserWithVec { pos: u32, end: u32, out: Vec<u8> }`
        let mut pwv_js = JsFacts::plain(PARSER_WITH_VEC);
        pwv_js.is_indirect = true;
        pwv_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: PARSER_WITH_VEC,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 13,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(8),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(2)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(3)),
                            ty: U32,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(9)),
                            ty: VEC_U8,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(20, align4),
            js: pwv_js,
        });
    }

    fn test_table() -> TypeTable {
        let mut table = TypeTable::new();
        insert_base_test_types(&mut table);
        insert_adt_test_types(&mut table);
        table
    }

    fn builder(args: Vec<TypeId>, result: TypeId) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            Signature {
                arguments: args.clone(),
                result,
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    ..AbiSignature::default()
                },
            },
        )
    }

    fn count_store_through_in(func: &Func, blocks: &[RBlockId]) -> usize {
        blocks
            .iter()
            .map(|&bb| {
                func.blocks[bb]
                    .plain_ops
                    .iter()
                    .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
                    .count()
            })
            .sum()
    }

    fn count_field_derefs_in(func: &Func, blocks: &[RBlockId], ty: TypeId) -> usize {
        blocks
            .iter()
            .map(|&bb| {
                func.blocks[bb]
                    .plain_ops
                    .iter()
                    .filter(|op| {
                        matches!(op.kind, OpKind::Deref(_))
                            && op.result.is_some_and(|r| func.values[r].ty == ty)
                    })
                    .count()
            })
            .sum()
    }

    #[test]
    fn promotes_parser_pos_with_slice_index_break_and_early_return() {
        let table = test_table();
        let mut b = builder(vec![REF_MUT_PARSER, REF_SLICE_U8], U32);
        let entry = FuncBuilder::ENTRY;
        let parser = b.param(REF_MUT_PARSER, O);
        let slice = b.param(REF_SLICE_U8, O);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let stop_byte = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 34,
                width: IntWidth::W8,
            }),
            U8,
            O,
        );
        let header = b.block();
        let body = b.block();
        let step = b.block();
        let normal_exit = b.block();
        let early_ret = b.block();
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));

        // header: `if self.pos < self.end { goto body } else { goto normal_exit }`
        let pos_fv1 = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let pos1 = b.op(header, OpKind::Deref(pos_fv1), U32, O);
        let end_fv = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let end = b.op(header, OpKind::Deref(end_fv), U32, O);
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: pos1,
                r: end,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, normal_exit)],
                default: BlockTarget::bare(body),
            },
        );

        // body: `let byte = slice[self.pos]; if byte == b'"' { return pos; } goto step`
        let byte_ptr = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(slice),
                path: vec![Proj::Deref, Proj::Index(pos1)],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let byte = b.op(body, OpKind::Deref(byte_ptr), U8, O);
        let is_stop = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: byte,
                r: stop_byte,
                ty: U8,
            },
            BOOL,
            O,
        );
        b.terminate(
            body,
            RTerm::Switch {
                scrut: is_stop,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, step)],
                default: BlockTarget::bare(early_ret),
            },
        );

        // step: `self.pos = self.pos + 1; goto header`
        let pos_fv2 = b.op(
            step,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let pos2 = b.op(step, OpKind::Deref(pos_fv2), U32, O);
        let next = b.op(
            step,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: pos2,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let pos_wfv = b.op(
            step,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        b.effect(
            step,
            OpKind::StoreThrough {
                ptr: pos_wfv,
                v: next,
            },
            O,
        );
        b.terminate(step, RTerm::Goto(BlockTarget::bare(header)));

        b.terminate(normal_exit, RTerm::Return(Some(pos1)));
        b.terminate(early_ret, RTerm::Return(Some(pos1)));

        let mut func = b.finish();
        func.verify(&table).expect("initial IR verifies");

        let changed = run(&mut func, &table, None, None);
        assert!(changed, "expected self.pos to be promoted");
        func.verify(&table).expect("promoted IR verifies");

        // Header acquired a `U32` block parameter for `self.pos`.
        assert_eq!(func.blocks[header].params.len(), 1);
        assert_eq!(func.values[func.blocks[header].params[0]].ty, U32);

        // Zero `StoreThrough` ops remain inside the hot loop blocks.
        assert_eq!(count_store_through_in(&func, &[header, body, step]), 0);
        // Only the sibling `self.end` `Deref` remains in `header`; `self.pos` derefs became `Copy`.
        assert_eq!(count_field_derefs_in(&func, &[header, body, step], U32), 1);

        // Preheader loaded `self.pos` once, and both exit edges (`normal_exit` and `early_ret`)
        // were routed through writeback landing blocks.
        assert_eq!(count_field_derefs_in(&func, &[entry], U32), 1);
        let total_stores: usize = func
            .blocks
            .iter()
            .map(|blk| {
                blk.plain_ops
                    .iter()
                    .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
                    .count()
            })
            .sum();
        assert_eq!(total_stores, 2, "expected writeback on both loop exits");
    }

    #[test]
    fn spills_and_reloads_around_cold_conditional_call_keeping_hot_path_clean() {
        let table = test_table();
        let mut b = builder(vec![REF_MUT_PARSER, BOOL], U32);
        let entry = FuncBuilder::ENTRY;
        let parser = b.param(REF_MUT_PARSER, O);
        let rare = b.param(BOOL, O);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let header = b.block();
        let check_rare = b.block();
        let cold_bb = b.block();
        let merge_bb = b.block();
        let exit = b.block();
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));

        // header: `if self.pos < self.end { goto check_rare } else { goto exit }`
        let pos_fv = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let pos = b.op(header, OpKind::Deref(pos_fv), U32, O);
        let end_fv = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let end = b.op(header, OpKind::Deref(end_fv), U32, O);
        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: pos,
                r: end,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(check_rare),
            },
        );

        // check_rare: `if rare { goto cold_bb } else { goto merge_bb }`
        b.terminate(
            check_rare,
            RTerm::Switch {
                scrut: rare,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, merge_bb)],
                default: BlockTarget::bare(cold_bb),
            },
        );

        // cold_bb: `cold_call(self); goto merge_bb`
        let _ = b.op(
            cold_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 200,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(10),
                },
                args: vec![parser],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(cold_bb, RTerm::Goto(BlockTarget::bare(merge_bb)));

        // merge_bb: `self.pos = self.pos + 1; goto header`
        let pos_fv2 = b.op(
            merge_bb,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let pos2 = b.op(merge_bb, OpKind::Deref(pos_fv2), U32, O);
        let next = b.op(
            merge_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: pos2,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let pos_wfv = b.op(
            merge_bb,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        b.effect(
            merge_bb,
            OpKind::StoreThrough {
                ptr: pos_wfv,
                v: next,
            },
            O,
        );
        b.terminate(merge_bb, RTerm::Goto(BlockTarget::bare(header)));
        b.terminate(exit, RTerm::Return(Some(pos)));

        let mut func = b.finish();
        func.verify(&table).expect("initial IR verifies");

        let changed = run(&mut func, &table, None, None);
        assert!(changed, "expected promotion across cold conditional call");
        func.verify(&table).expect("promoted IR verifies");

        // Hot path blocks (`header`, `check_rare`, `merge_bb`) perform zero `StoreThrough`s.
        assert_eq!(
            count_store_through_in(&func, &[header, check_rare, merge_bb]),
            0
        );
        // Cold block spills before the call and reloads after the call.
        assert_eq!(count_store_through_in(&func, &[cold_bb]), 1);
        assert_eq!(count_field_derefs_in(&func, &[cold_bb], U32), 1);
        // Merge block received a minimal SSA `BlockParam` merging hot and reloaded values.
        assert_eq!(func.blocks[merge_bb].params.len(), 1);
    }

    #[test]
    fn writes_back_on_invoke_unwind_for_disjoint_native_vec_push() {
        let table = test_table();
        let policy = CarrierPolicy::BASELINE.with(Carrier::NativeVec);
        let mut b = builder(vec![REF_MUT_PARSER_WITH_VEC, U8], U32);
        let entry = FuncBuilder::ENTRY;
        let parser = b.param(REF_MUT_PARSER_WITH_VEC, O);
        let byte = b.param(U8, O);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let header = b.block();
        let body = b.block();
        let after_push = b.block();
        let exit = b.block();
        let cleanup = b.block();
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));

        // header: `if self.pos < self.end { goto body } else { goto exit }`
        let pos_fv = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let pos = b.op(header, OpKind::Deref(pos_fv), U32, O);
        let end_fv = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let end = b.op(header, OpKind::Deref(end_fv), U32, O);
        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: pos,
                r: end,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        // body: `self.pos = pos + 1; invoke self.out.push(byte) to after_push unwind cleanup`
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: pos,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let pos_wfv = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        b.effect(
            body,
            OpKind::StoreThrough {
                ptr: pos_wfv,
                v: next,
            },
            O,
        );
        let out_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 2,
                        ty: VEC_U8,
                    },
                ],
                mutable: true,
            },
            REF_MUT_VEC_U8,
            O,
        );
        b.invoke_effect(
            body,
            crate::jir::repr::ThrowingOpKind::NativeVec(Box::new(NativeVecOp {
                meta: NativeVecMeta {
                    vec_ty: VEC_U8,
                    elem_ty: U8,
                    storage: NativeVecStorage::TypedArray(TypedArrayKind::U8),
                    drop_is_noop: true,
                },
                action: NativeVecAction::Push {
                    vec: out_ref,
                    elem: byte,
                },
            })),
            O,
            BlockTarget::bare(after_push),
            BlockTarget::bare(cleanup),
        );
        b.terminate(after_push, RTerm::Goto(BlockTarget::bare(header)));
        b.terminate(exit, RTerm::Return(Some(pos)));
        b.terminate(cleanup, RTerm::Throw(None));

        let mut func = b.finish();
        func.verify_carriers(&table, policy)
            .expect("initial NativeVec invoke IR verifies");

        let changed = run(&mut func, &table, None, None);
        assert!(
            changed,
            "expected promotion across disjoint NativeVec::Push invoke"
        );
        func.verify_carriers(&table, policy)
            .expect("promoted NativeVec invoke IR verifies");

        // Zero hot-path stores inside the loop (`header`, `body`, `after_push`).
        assert_eq!(
            count_store_through_in(&func, &[header, body, after_push]),
            0
        );
        // The `Invoke`'s unwind target must now route through a fresh writeback block -> `cleanup`.
        let RTerm::Invoke { unwind, .. } = &func.blocks[body].term else {
            panic!("expected Invoke terminator on body");
        };
        assert_ne!(
            unwind.block, cleanup,
            "unwind edge must split for writeback"
        );
        assert_eq!(count_store_through_in(&func, &[unwind.block]), 1);
        assert!(matches!(
            func.blocks[unwind.block].term,
            RTerm::Goto(ref t) if t.block == cleanup
        ));
    }

    #[test]
    fn declines_unproven_zero_trip_dummy_ref() {
        let table = test_table();
        let mut b = builder(vec![BOOL], U32);
        let entry = FuncBuilder::ENTRY;
        let cond = b.param(BOOL, O);
        let dummy = b.op(entry, OpKind::Const(ConstTree::Unit), REF_MUT_PARSER, O);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let fv = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(dummy),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        let cur = b.op(body, OpKind::Deref(fv), U32, O);
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cur,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.effect(body, OpKind::StoreThrough { ptr: fv, v: next }, O);
        b.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        b.terminate(exit, RTerm::Return(Some(one)));
        let mut func = b.finish();
        func.verify(&table).expect("verifies");
        assert!(
            !run(&mut func, &table, None, None),
            "must not speculatively deref unproven Const::Unit ref on 0-trip loop"
        );
    }

    #[test]
    fn declines_aliasing_raw_pointer_write() {
        let table = test_table();
        let mut b = builder(vec![REF_MUT_PARSER, RAW_MUT_U32], U32);
        let entry = FuncBuilder::ENTRY;
        let parser = b.param(REF_MUT_PARSER, O);
        let raw_ptr = b.param(RAW_MUT_U32, O);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));
        let pos_fv = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        let pos = b.op(header, OpKind::Deref(pos_fv), U32, O);
        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: pos,
                r: one,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        b.effect(
            body,
            OpKind::StoreThrough {
                ptr: raw_ptr,
                v: one,
            },
            O,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: pos,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.effect(
            body,
            OpKind::StoreThrough {
                ptr: pos_fv,
                v: next,
            },
            O,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        b.terminate(exit, RTerm::Return(Some(pos)));
        let mut func = b.finish();
        func.verify(&table).expect("verifies");
        assert!(
            !run(&mut func, &table, None, None),
            "aliasing raw pointer store inside loop must fail closed"
        );
    }

    #[test]
    fn declines_union_field() {
        let table = test_table();
        let mut b = builder(vec![REF_MUT_UNION], U32);
        let entry = FuncBuilder::ENTRY;
        let u = b.param(REF_MUT_UNION, O);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));
        let fv = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(u),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        let cur = b.op(header, OpKind::Deref(fv), U32, O);
        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: cur,
                r: one,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cur,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.effect(body, OpKind::StoreThrough { ptr: fv, v: next }, O);
        b.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        b.terminate(exit, RTerm::Return(Some(cur)));
        let mut func = b.finish();
        func.verify(&table).expect("verifies");
        assert!(
            !run(&mut func, &table, None, None),
            "union field must fail closed"
        );
    }

    #[test]
    fn declines_barrier_call_dominating_latch() {
        let table = test_table();
        let mut b = builder(vec![REF_MUT_PARSER], U32);
        let entry = FuncBuilder::ENTRY;
        let parser = b.param(REF_MUT_PARSER, O);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));
        let fv = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        let cur = b.op(header, OpKind::Deref(fv), U32, O);
        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: cur,
                r: one,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let _ = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 201,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(11),
                },
                args: vec![parser],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cur,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.effect(body, OpKind::StoreThrough { ptr: fv, v: next }, O);
        b.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        b.terminate(exit, RTerm::Return(Some(cur)));
        let mut func = b.finish();
        func.verify(&table).expect("verifies");
        assert!(
            !run(&mut func, &table, None, None),
            "barrier call dominating loop latch must decline promotion"
        );
    }

    #[test]
    fn promotes_deref_field_reads_and_splits_bounds_assert_with_cold_trap_writeback() {
        let table = test_table();
        let mut b = builder(vec![REF_MUT_PARSER, REF_SLICE_U8], U32);
        let entry = FuncBuilder::ENTRY;
        let parser = b.param(REF_MUT_PARSER, O);
        let slice = b.param(REF_SLICE_U8, O);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));

        // MIR-style read: `s = Deref(parser); pos = Field(s, 0); end = Field(s, 1)`
        let s_hdr = b.op(header, OpKind::Deref(parser), PARSER, O);
        let pos = b.op(
            header,
            OpKind::Field {
                base: s_hdr,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        let end = b.op(
            header,
            OpKind::Field {
                base: s_hdr,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: pos,
                r: end,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        // Bounds-checked slice index in `body` followed by `self.pos = pos + 1`.
        let len = b.op(
            body,
            OpKind::Unary {
                op: crate::jir::semantic::UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_U8,
            },
            U32,
            O,
        );
        let in_bounds = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: pos,
                r: len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond: in_bounds,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: pos,
                },
                track_caller: CallerLocation::None,
            },
            O,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: pos,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let wfv = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        b.effect(body, OpKind::StoreThrough { ptr: wfv, v: next }, O);
        b.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        b.terminate(exit, RTerm::Return(Some(pos)));

        let mut func = b.finish();
        func.verify(&table).expect("initial IR verifies");

        let changed = run(&mut func, &table, None, None);
        assert!(changed, "expected Deref+Field promotion with Assert split");
        func.verify(&table).expect("promoted IR verifies");

        // `body` was split at `Assert` into a `Switch` routing failure to a cold trap block that
        // writes back `self.pos` before panicking, while the hot continuation has zero stores.
        let RTerm::Switch { cases, default, .. } = &func.blocks[body].term else {
            panic!("expected Switch on split Assert block");
        };
        let trap_bb = cases[0].target.block;
        let cont_bb = default.block;
        assert_eq!(count_store_through_in(&func, &[header, body, cont_bb]), 0);
        assert_eq!(count_store_through_in(&func, &[trap_bb]), 1);
        assert!(matches!(func.blocks[trap_bb].term, RTerm::Unreachable));
    }

    #[test]
    fn promotes_local_unboxed_cell_field_with_merged_multi_entry_preheader() {
        let table = test_table();
        let mut b = builder(vec![BOOL, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let branch = b.param(BOOL, O);
        let limit = b.param(U32, O);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let cell = b.cell(PARSER, false, O);
        b.effect(entry, OpKind::CellAlloc(cell), O);
        let init_agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: PARSER,
                variant: 0,
                active_field: None,
                fields: vec![zero, limit],
            },
            PARSER,
            O,
        );
        b.effect(entry, OpKind::CellStore { cell, v: init_agg }, O);
        let pre_a = b.block();
        let pre_b = b.block();
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: branch,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, pre_a)],
                default: BlockTarget::bare(pre_b),
            },
        );
        b.terminate(pre_a, RTerm::Goto(BlockTarget::bare(header)));
        b.terminate(pre_b, RTerm::Goto(BlockTarget::bare(header)));

        let pos_fv = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let pos = b.op(header, OpKind::Deref(pos_fv), U32, O);
        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: pos,
                r: limit,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: pos,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let pos_wfv = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        b.effect(
            body,
            OpKind::StoreThrough {
                ptr: pos_wfv,
                v: next,
            },
            O,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::bare(header)));
        b.terminate(exit, RTerm::Return(Some(pos)));

        let mut func = b.finish();
        func.verify(&table).expect("initial IR verifies");

        let (changed, dirty) = FuncMut::track(&mut func, |fm| run_tracked(fm, &table, None));
        assert!(
            changed && dirty,
            "expected Cell field promotion with merged preheader"
        );
        func.verify(&table).expect("promoted IR verifies");

        // Both outside predecessors now jump to a shared merged preheader block.
        let RTerm::Goto(t_a) = &func.blocks[pre_a].term else {
            panic!("expected Goto on pre_a");
        };
        let RTerm::Goto(t_b) = &func.blocks[pre_b].term else {
            panic!("expected Goto on pre_b");
        };
        assert_eq!(t_a.block, t_b.block);
        assert_ne!(t_a.block, header);
        assert_eq!(count_field_derefs_in(&func, &[t_a.block], U32), 1);
        assert_eq!(count_store_through_in(&func, &[header, body]), 0);
    }

    #[test]
    fn invokes_cold_barrier_call_spills_before_and_reloads_on_normal_path() {
        let table = test_table();
        let mut b = builder(vec![REF_MUT_PARSER, BOOL], U32);
        let entry = FuncBuilder::ENTRY;
        let parser = b.param(REF_MUT_PARSER, O);
        let rare = b.param(BOOL, O);
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let header = b.block();
        let check_rare = b.block();
        let cold_inv = b.block();
        let cold_normal = b.block();
        let merge_bb = b.block();
        let exit = b.block();
        let cleanup = b.block();
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));

        let pos_fv = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let pos = b.op(header, OpKind::Deref(pos_fv), U32, O);
        let end_fv = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let end = b.op(header, OpKind::Deref(end_fv), U32, O);
        let lt = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: pos,
                r: end,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: lt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(check_rare),
            },
        );
        b.terminate(
            check_rare,
            RTerm::Switch {
                scrut: rare,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, merge_bb)],
                default: BlockTarget::bare(cold_inv),
            },
        );
        let _ = b.invoke_op(
            cold_inv,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 202,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(12),
                },
                args: vec![parser],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
            BlockTarget::bare(cold_normal),
            BlockTarget::bare(cleanup),
        );
        b.terminate(cold_normal, RTerm::Goto(BlockTarget::bare(merge_bb)));

        let pos_fv2 = b.op(
            merge_bb,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let pos2 = b.op(merge_bb, OpKind::Deref(pos_fv2), U32, O);
        let next = b.op(
            merge_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: pos2,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let pos_wfv = b.op(
            merge_bb,
            OpKind::BorrowView {
                root: Root::Value(parser),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            O,
        );
        b.effect(
            merge_bb,
            OpKind::StoreThrough {
                ptr: pos_wfv,
                v: next,
            },
            O,
        );
        b.terminate(merge_bb, RTerm::Goto(BlockTarget::bare(header)));
        b.terminate(exit, RTerm::Return(Some(pos)));
        b.terminate(cleanup, RTerm::Throw(None));

        let mut func = b.finish();
        func.verify(&table).expect("initial IR verifies");

        let changed = run(&mut func, &table, None, None);
        assert!(changed, "expected promotion across cold Invoke barrier");
        func.verify(&table).expect("promoted IR verifies");

        // Cold invoke spills BEFORE the invoke (so unwind sees up-to-date memory without needing
        // an extra split unwind block) and reloads at the top of `cold_normal`.
        assert_eq!(count_store_through_in(&func, &[cold_inv]), 1);
        assert_eq!(count_field_derefs_in(&func, &[cold_normal], U32), 1);
        assert!(matches!(
            func.blocks[cold_inv].term,
            RTerm::Invoke { ref unwind, .. } if unwind.block == cleanup
        ));
        assert_eq!(
            count_store_through_in(&func, &[header, check_rare, merge_bb]),
            0
        );
    }
}
