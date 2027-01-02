//! Typed Loop-Invariant Code Motion (LICM) over JIR-R SSA.
//!
//! Runs before [`super::gvn`] and [`super::range`] on functions containing natural loops so
//! hoisted loop-invariant `BorrowView` (`Thin` / `FatSlice` / `Str`), `PtrMetadata`, `Field`,
//! `Discriminant`, `Deref`, `CellLoad`, read-only `StandardOperation` container queries
//! (`Vec::len`, `Vec::as_slice`, `String::len`, `String::as_str`, `str::len`, `BTreeMap::len`),
//! and pure arithmetic/cast ops land in loop preheaders where GVN deduplicates them and range
//! analysis eliminates redundant bounds checks.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::effects::{classify_pure_js_string_op, Purity, Summaries as EffectsSummaries};
use crate::analysis::field_effects::{FieldEffects, FnEffectSummary};
use crate::analysis::graph::natural_loops;
use crate::analysis::heap::is_global_vec_ty;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, FuncMut, Op, OpKind, Proj, RBlock, RBlockId, RCallee,
    RTerm, Root, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{
    AdtKind, EnumRepr, FieldIdx, PointerForm, SpecializedEnumRepr, TypeKind, TypeTable, VariantIdx,
};
use crate::lower::semantic_ops;
use mires_runtime::rt_helper::EffectMask;

use super::cfg::Cfg;
use super::dynamic_witness::{self, ClonedHelper, LicmCheckMode, LicmShadowSite, WitnessPass};
use super::gvn::{
    is_cse_result_ty, is_freeze_shared_read_place, is_move_to_copy_safe, is_pure_int_transmute,
    is_pure_str_to_bytes_cast, is_safe_ref_place, may_mutate_memory, normalize_place_path,
    peeled_desc, places_provably_disjoint, scan_defs_and_flags, DefsTable, OperandKey, PlaceRoot,
    ProjKey, StdReadOp, FLAG_EXCLUDED, FLAG_MOVED, FLAG_MUTATED, FLAG_NON_PROJ_USE, FLAG_WRITTEN,
};

#[derive(Clone, Debug)]
enum PreheaderPlan {
    /// Sole outside predecessor ends in `RTerm::Goto(header)`; append directly to its `plain_ops`.
    Existing(RBlockId),
    /// Sole outside predecessor ends in `RTerm::Switch` with exactly one arm targeting `header`;
    /// lazily split that edge into a dedicated preheader block if any op is hoisted.
    SplitSwitchEdge { pred: RBlockId, arm: SwitchArm },
    /// Multiple reachable outside predecessors (or multiple arms of one `Switch` predecessor)
    /// entering `header`, none terminating in `RTerm::Invoke`; lazily materialize a merged
    /// preheader block forwarding `header`'s `BlockParam`s 1-to-1 when at least one op hoists.
    MergePredecessors {
        idom: RBlockId,
        preds: Vec<RBlockId>,
    },
}

impl PreheaderPlan {
    const fn dom_anchor(&self) -> RBlockId {
        match *self {
            Self::Existing(pred) | Self::SplitSwitchEdge { pred, .. } => pred,
            Self::MergePredecessors { idom, .. } => idom,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum SwitchArm {
    Case(usize),
    Default,
}

type ResolvedPlace = (PlaceRoot, Vec<ProjKey>);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FreshLocalVecRoot {
    Cell(CellId),
    Value(ValueId),
}

enum StoreWrite {
    /// Direct memory store through a resolved safe place.
    Place(ResolvedPlace),
    /// Element store through a `Vec`/`NativeVec` slice (`as_mut_slice` + `Index`/`ConstIndex`, or
    /// `VecIndexMut`) with zero trailing `Deref` after the element projection: writes strictly
    /// inside `vec`'s heap element buffer without mutating `vec`'s header (`buf`/`len`) or
    /// enclosing/sibling struct fields.
    VecElem {
        elem_place: ResolvedPlace,
        vec_place: Option<ResolvedPlace>,
    },
    /// Field-specific (or whole-element when `field` is `None`) store through a
    /// `SoaVec::SliceGetUnchecked` element pointer (`&mut T` or `*mut T`) with zero trailing
    /// `Deref` after the element deref. Writing column `f_write` never mutates sibling columns
    /// `f_read != f_write` of any SoA element of `elem_ty`, any `SoaVec`/`Vec` header, or any
    /// non-`Deref` local cell / ancestor struct field of `vec_place`.
    SoaElemField {
        elem_ty: TypeId,
        elem_val: ValueId,
        field: Option<u32>,
        vec_place: Option<ResolvedPlace>,
    },
    /// Default-allocator `Vec::push` / `NativeVecPush` / `SoaVec::Push` on a specific
    /// `Vec<T, Global>` peeled `TypeId` (plus its resolved receiver place and whether it is a
    /// provably fresh non-escaping local `Vec`): only mutates that `Vec<T>`'s header and fresh
    /// tail slot, never mutating fields of disjoint non-`Vec<T>` structs, provably disjoint
    /// sibling `Vec<T>` fields, or any non-aliasing place when `fresh_local` is `Some`.
    VecPushOnly {
        vec_ty: TypeId,
        vec_place: Option<ResolvedPlace>,
        fresh_local: Option<FreshLocalVecRoot>,
    },
    /// Untracked or raw-pointer store: conservatively blocks all memory-dependent hoisting.
    Unknown,
}

enum CellWriteScope {
    /// Whole cell written, reallocated, dropped, raw-addressed, or mutated via an unsafe/empty
    /// path — blocks all reads of this cell.
    Whole,
    /// Mutated strictly through resolved safe projection paths rooted directly at this cell.
    Paths(Vec<Vec<ProjKey>>),
}

struct LoopEffects {
    has_opaque_write: bool,
    has_any_store_through: bool,
    written_cells: BTreeMap<CellId, CellWriteScope>,
    mutated_values: BTreeSet<ValueId>,
    store_through_writes: Vec<StoreWrite>,
    vec_effects: FnEffectSummary,
}

/// Read-only `NativeVec`/`NativeStr`/`VecAsMutSlice`/`RcDeref`/`NativeRcDeref` header queries
/// that only read container metadata (`buf`, `len`, `cap`, `ptr`) without mutating heap memory or
/// throwing.
const fn is_readonly_native_container_op(std_op: StandardOperation) -> bool {
    matches!(
        std_op,
        StandardOperation::NativeVecCapacity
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
    )
}

fn licm_may_mutate_memory(
    op: &Op,
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
) -> bool {
    if let OpKind::Call {
        semantic: CallSemantic::Standard(std_op),
        ..
    } = &op.kind
    {
        if is_readonly_native_container_op(*std_op) {
            return false;
        }
    }
    may_mutate_memory(op, func, table, interns, effects)
}

impl LoopEffects {
    fn is_memory_clean(&self) -> bool {
        !self.has_opaque_write && !self.has_any_store_through && self.written_cells.is_empty()
    }

    fn record_cell_whole_write(&mut self, cell: CellId) {
        self.written_cells.insert(cell, CellWriteScope::Whole);
    }

    fn record_cell_path_write(
        &mut self,
        func: &Func,
        table: &TypeTable,
        cell: CellId,
        raw_path: &[ProjKey],
    ) {
        if raw_path.is_empty() {
            self.record_cell_whole_write(cell);
            return;
        }
        let mut path = raw_path.to_vec();
        normalize_place_path(func, table, PlaceRoot::Cell(cell), &mut path);
        if !is_safe_ref_place(func, table, PlaceRoot::Cell(cell), &path) {
            self.record_cell_whole_write(cell);
            return;
        }
        match self
            .written_cells
            .entry(cell)
            .or_insert_with(|| CellWriteScope::Paths(Vec::new()))
        {
            CellWriteScope::Whole => {}
            CellWriteScope::Paths(paths) => {
                if !paths.contains(&path) {
                    paths.push(path);
                }
            }
        }
    }

    fn cell_place_readable(
        &self,
        func: &Func,
        table: &TypeTable,
        cell: CellId,
        rp: &[ProjKey],
        allow_deeper_store: bool,
    ) -> bool {
        let Some(scope) = self.written_cells.get(&cell) else {
            return true;
        };
        let CellWriteScope::Paths(written_paths) = scope else {
            return false;
        };
        let rr = PlaceRoot::Cell(cell);
        for wp in written_paths {
            if places_provably_disjoint(func, table, rr, rp, rr, wp) {
                continue;
            }
            if allow_deeper_store
                && wp.len() > rp.len()
                && wp[..rp.len()] == *rp
                && !wp[rp.len()..]
                    .iter()
                    .any(|step| matches!(step, ProjKey::Deref | ProjKey::Downcast { .. }))
            {
                continue;
            }
            return false;
        }
        true
    }
}

/// Hoists provably loop-invariant, pure or read-only operations out of natural loops into loop
/// preheaders. Returns `true` iff any op was moved.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "default-shadow LICM wrapper used by unit tests and direct callers"
    )
)]
pub fn run(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
) -> bool {
    run_with_dynamic_witness(func, table, interns, effects, dynamic_witness::enabled())
}

/// Runs LICM with explicit control over dynamic shadow witness emission
/// (`MIRES_DYNAMIC_WITNESS=1`).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "raw &mut Func LICM wrapper used by unit tests and ssa_fuzz"
    )
)]
pub(crate) fn run_with_dynamic_witness(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    emit_dynamic_witness: bool,
) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| {
        run_tracked_with_dynamic_witness(fm, table, interns, effects, emit_dynamic_witness)
    });
    changed
}

/// Dirty-tracking [`FuncMut`] entry point for LICM with explicit dynamic shadow witness control.
pub(crate) fn run_tracked_with_dynamic_witness(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    emit_dynamic_witness: bool,
) -> bool {
    run_tracked_with_field_effects(func, table, interns, effects, None, emit_dynamic_witness)
}

/// Runs LICM over `func` in place with optional whole-program [`FieldEffects`].
#[cfg(test)]
pub(crate) fn run_with_field_effects(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    field_effects: Option<&FieldEffects>,
) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| {
        run_tracked_with_field_effects(fm, table, interns, effects, field_effects, false)
    });
    changed
}

struct LicmPreheaderTables<'a> {
    defs: &'a mut DefsTable,
    def_block: &'a mut IndexVec<ValueId, Option<RBlockId>>,
    val_flags: &'a mut IndexVec<ValueId, u8>,
    use_counts: &'a mut IndexVec<ValueId, u32>,
    moved_vals: &'a mut IndexVec<ValueId, bool>,
}

/// Installs `hoisted_ops` into the existing, lazily split, or lazily merged preheader for
/// `header`, updating `cfg`, enclosing outer loop block sets, and value metadata tables.
fn install_hoisted_ops_into_preheader(
    func: &mut FuncMut<'_>,
    preheader: PreheaderPlan,
    header: RBlockId,
    hoisted_ops: Vec<Op>,
    outer_loops: &mut [(RBlockId, BTreeSet<RBlockId>)],
    cfg: &mut Cfg,
    tables: LicmPreheaderTables<'_>,
) -> RBlockId {
    match preheader {
        PreheaderPlan::Existing(pred) => {
            func.plain_ops_mut(pred).extend(hoisted_ops);
            pred
        }
        PreheaderPlan::SplitSwitchEdge { pred, arm } => {
            let new_bb = RBlockId(func.blocks.len() as u32);
            let orig_target = match func.term_mut(pred) {
                RTerm::Switch { cases, default, .. } => {
                    let slot = match arm {
                        SwitchArm::Case(ci) => &mut cases[ci].target,
                        SwitchArm::Default => default,
                    };
                    std::mem::replace(slot, BlockTarget::bare(new_bb))
                }
                _ => unreachable!("invariant: SplitSwitchEdge predecessor terminates in Switch"),
            };
            let pushed = func.blocks_mut().push(RBlock {
                params: Vec::new(),
                plain_ops: hoisted_ops,
                term: RTerm::Goto(orig_target),
            });
            debug_assert_eq!(pushed, new_bb);
            // Any enclosing outer loop that contains both `pred` and `header` also contains the
            // newly split preheader block.
            for (_, outer_blocks) in outer_loops {
                if outer_blocks.contains(&pred) && outer_blocks.contains(&header) {
                    outer_blocks.insert(new_bb);
                }
            }
            *cfg = Cfg::of(func);
            new_bb
        }
        PreheaderPlan::MergePredecessors { preds, .. } => {
            let new_bb = RBlockId(func.blocks.len() as u32);
            let header_params = func.blocks[header].params.clone();
            let mut pre_params = Vec::with_capacity(header_params.len());
            for hp in header_params {
                let def = func.values[hp];
                let q = func.values_mut().push(def);
                pre_params.push(q);
                tables.defs.push(None);
                tables.def_block.push(Some(new_bb));
                tables.val_flags.push(FLAG_NON_PROJ_USE);
                tables.use_counts.push(1);
                tables.moved_vals.push(false);
            }
            for &pred in &preds {
                match func.term_mut(pred) {
                    RTerm::Goto(target) => {
                        if target.block == header {
                            target.block = new_bb;
                        }
                    }
                    RTerm::Switch { cases, default, .. } => {
                        for case in cases.iter_mut() {
                            if case.target.block == header {
                                case.target.block = new_bb;
                            }
                        }
                        if default.block == header {
                            default.block = new_bb;
                        }
                    }
                    _ => unreachable!(
                        "invariant: MergePredecessors predecessor terminates in Goto or Switch"
                    ),
                }
            }
            let fwd_args = pre_params.clone();
            let pushed = func.blocks_mut().push(RBlock {
                params: pre_params,
                plain_ops: hoisted_ops,
                term: RTerm::Goto(BlockTarget::new(header, fwd_args)),
            });
            debug_assert_eq!(pushed, new_bb);
            for (_, outer_blocks) in outer_loops {
                if outer_blocks.contains(&header) && preds.iter().all(|p| outer_blocks.contains(p))
                {
                    outer_blocks.insert(new_bb);
                }
            }
            *cfg = Cfg::of(func);
            new_bb
        }
    }
}

/// Dirty-tracking [`FuncMut`] entry point for LICM with optional whole-program [`FieldEffects`]
/// and explicit dynamic shadow witness control.
pub(crate) fn run_tracked_with_field_effects(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    field_effects: Option<&FieldEffects>,
    emit_dynamic_witness: bool,
) -> bool {
    if func.blocks.len() <= 1 {
        return false;
    }
    let mut cfg = Cfg::of(func);
    let loop_info = natural_loops(func.blocks.len(), &cfg.doms);
    if loop_info.loops.is_empty() {
        return false;
    }

    // Order natural loops innermost-first so ops hoisted from an inner loop can immediately hoist
    // out of enclosing outer loops in the same pass.
    let mut loops: Vec<(RBlockId, BTreeSet<RBlockId>)> = loop_info
        .loops
        .into_iter()
        .map(|(header, blocks)| (header, blocks.into_iter().collect()))
        .collect();
    loops.sort_by_key(|(header, blocks)| (blocks.len(), header.0));

    let (mut defs, mut val_flags) = scan_defs_and_flags(func);
    let mut def_block = compute_def_blocks(func);

    let mut use_counts = count_value_uses(func);
    let mut moved_vals = collect_moved_values(func);
    let func_has_drop = func_has_non_trivial_drop(func);
    let entry_params: BTreeSet<ValueId> = func.params().iter().copied().collect();

    let mut changed = false;
    let mut hoisted_moved_vals: BTreeSet<ValueId> = BTreeSet::new();
    let shadow_protected = if emit_dynamic_witness {
        dynamic_witness::collect_shadow_protected(func, interns)
    } else {
        dynamic_witness::ShadowProtected::default()
    };
    let emit_shadows = emit_dynamic_witness && dynamic_witness::find_bool_ty(table).is_some();
    let mut all_shadows: Vec<LicmShadowSite> = Vec::new();
    let mut shadow_seq = 0usize;

    for loop_idx in 0..loops.len() {
        let header = loops[loop_idx].0;
        let loop_blocks = loops[loop_idx].1.clone();
        let Some(preheader) = find_preheader(func, &cfg, header, &loop_blocks) else {
            continue;
        };
        let dom_anchor = preheader.dom_anchor();
        if !cfg.doms.dominates(dom_anchor, header) {
            continue;
        }

        let loop_fx = analyze_loop_effects(
            func,
            table,
            interns,
            effects,
            field_effects,
            &defs,
            &loop_blocks,
        );
        let guaranteed_ops =
            compute_guaranteed_entry_ops(func, table, interns, effects, &cfg, header, &loop_blocks);
        let use_index = OnceCell::new();

        let rpo_loop_blocks: Vec<RBlockId> = cfg
            .doms
            .rpo
            .iter()
            .copied()
            .filter(|bb| loop_blocks.contains(bb))
            .collect();

        // Mark hoisted values with `dom_anchor` (outside `loop_blocks`) during the walk so
        // dependent ops cascade out in a single pass.
        let mut hoisted_sites: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
        let mut hoisted_ops: Vec<Op> = Vec::new();
        let mut pending_consts: Vec<(RBlockId, usize, ValueId)> = Vec::new();
        let mut loop_new_shadows: Vec<(RBlockId, usize, LicmShadowSite)> = Vec::new();

        for &bb in &rpo_loop_blocks {
            if shadow_protected.blocks.contains(&bb) {
                continue;
            }
            let guar_limit = guaranteed_ops.get(&bb).copied().unwrap_or(0);
            let op_count = func.blocks[bb].plain_ops.len();
            for op_idx in 0..op_count {
                if hoisted_sites.contains(&(bb, op_idx)) {
                    continue;
                }
                let op = &func.blocks[bb].plain_ops[op_idx];
                let Some(res) = op.result else {
                    continue;
                };
                if shadow_protected.values.contains(&res) {
                    continue;
                }
                if (val_flags[res] & FLAG_WRITTEN) != 0 {
                    continue;
                }
                let allow_imm_borrow_indirect = (val_flags[res] & FLAG_MUTATED) != 0
                    && matches!(op.kind, OpKind::Field { .. } | OpKind::Deref(_))
                    && table.is_indirect(func.values[res].ty);
                if (val_flags[res] & FLAG_MUTATED) != 0 && !allow_imm_borrow_indirect {
                    continue;
                }
                if moved_vals[res] && !is_move_to_copy_safe(table, func.values[res]) {
                    continue;
                }
                let is_guaranteed_exec = op_idx < guar_limit;

                pending_consts.clear();
                let hoist_ctx = LoopHoistCtx {
                    func,
                    table,
                    interns,
                    effects,
                    field_effects,
                    cfg: &cfg,
                    defs: &defs,
                    def_block: &def_block,
                    use_counts: &use_counts,
                    val_flags: &val_flags,
                    moved_vals: &moved_vals,
                    entry_params: &entry_params,
                    func_has_drop,
                    loop_blocks: &loop_blocks,
                    loop_fx: &loop_fx,
                    dom_anchor,
                    hoisted_sites: &hoisted_sites,
                    use_index: &use_index,
                };
                if !operands_invariant_or_single_helper(&hoist_ctx, op, &mut pending_consts) {
                    continue;
                }

                if !can_hoist_op(&hoist_ctx, op, res, is_guaranteed_exec) {
                    continue;
                }

                if emit_shadows {
                    if let Some(site) =
                        build_licm_shadow_site(&hoist_ctx, bb, op, res, &pending_consts, shadow_seq)
                    {
                        loop_new_shadows.push((bb, op_idx, site));
                        shadow_seq += 1;
                    }
                }

                for &(c_bb, c_idx, c_val) in &pending_consts {
                    if hoisted_sites.insert((c_bb, c_idx)) {
                        hoisted_ops.push(func.blocks[c_bb].plain_ops[c_idx].clone());
                        def_block[c_val] = Some(dom_anchor);
                    }
                }
                hoisted_sites.insert((bb, op_idx));
                hoisted_ops.push(op.clone());
                def_block[res] = Some(dom_anchor);
                if moved_vals[res] {
                    hoisted_moved_vals.insert(res);
                }
            }
        }

        if hoisted_ops.is_empty() {
            continue;
        }
        changed = true;

        // Remove hoisted ops from their original blocks in O(block.len()).
        let mut touched_blocks: BTreeSet<RBlockId> = BTreeSet::new();
        for &(bb, _) in &hoisted_sites {
            touched_blocks.insert(bb);
        }
        commit_loop_shadow_sites(
            &touched_blocks,
            &hoisted_sites,
            &mut all_shadows,
            loop_new_shadows,
        );
        for &bb in &touched_blocks {
            let mut keep_idx = 0usize;
            func.plain_ops_mut(bb).retain(|_| {
                let keep = !hoisted_sites.contains(&(bb, keep_idx));
                keep_idx += 1;
                keep
            });
        }

        // Install hoisted ops into the existing, lazily split, or lazily merged preheader.
        let target_pre = install_hoisted_ops_into_preheader(
            func,
            preheader,
            header,
            hoisted_ops,
            &mut loops[loop_idx + 1..],
            &mut cfg,
            LicmPreheaderTables {
                defs: &mut defs,
                def_block: &mut def_block,
                val_flags: &mut val_flags,
                use_counts: &mut use_counts,
                moved_vals: &mut moved_vals,
            },
        );
        touched_blocks.insert(target_pre);
        refresh_touched_defs(func, &touched_blocks, target_pre, &mut defs, &mut def_block);
    }

    if !hoisted_moved_vals.is_empty() {
        rewrite_hoisted_moves(func, &hoisted_moved_vals);
    }

    if !all_shadows.is_empty()
        && dynamic_witness::materialize_licm_checks(func.raw_mut(), table, interns, all_shadows)
    {
        changed = true;
    }

    changed
}

fn compute_def_blocks(func: &Func) -> IndexVec<ValueId, Option<RBlockId>> {
    let mut def_block: IndexVec<ValueId, Option<RBlockId>> =
        IndexVec::from_elem(None, func.values.len());
    for (bb, block) in func.blocks.iter_enumerated() {
        for &param in &block.params {
            if bb != RBlockId(0) {
                def_block[param] = Some(bb);
            }
        }
        for op in block.all_ops() {
            if let Some(res) = op.result {
                def_block[res] = Some(bb);
            }
        }
    }
    def_block
}

fn refresh_touched_defs(
    func: &Func,
    touched_blocks: &BTreeSet<RBlockId>,
    target_pre: RBlockId,
    defs: &mut DefsTable,
    def_block: &mut IndexVec<ValueId, Option<RBlockId>>,
) {
    // Refresh `defs` and `def_block` for all touched blocks so outer loops see exact positions.
    for &bb in touched_blocks {
        for (oi, op) in func.blocks[bb].all_ops().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some((bb, oi as u32));
                def_block[res] = Some(bb);
            }
        }
    }
    // `target_pre` may hold ops that were tentatively tagged with `dom_anchor` when split.
    for (oi, op) in func.blocks[target_pre].plain_ops.iter().enumerate() {
        if let Some(res) = op.result {
            defs[res] = Some((target_pre, oi as u32));
            def_block[res] = Some(target_pre);
        }
    }
}

fn rewrite_hoisted_moves(func: &mut FuncMut<'_>, hoisted_moved_vals: &BTreeSet<ValueId>) {
    for block in func.blocks_mut() {
        for op in &mut block.plain_ops {
            if let OpKind::Move(src) = op.kind {
                if hoisted_moved_vals.contains(&src) {
                    op.kind = OpKind::Copy(src);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IndirectUseLoc {
    PlainOp { bb: RBlockId, idx: u32 },
    InvokeOp { bb: RBlockId },
    Terminator,
}

struct IndirectUseIndex {
    uses: IndexVec<ValueId, Vec<IndirectUseLoc>>,
}

impl IndirectUseIndex {
    fn build(func: &Func) -> Self {
        let mut uses: IndexVec<ValueId, Vec<IndirectUseLoc>> =
            IndexVec::from_elem(Vec::new(), func.values.len());
        for (bb, block) in func.blocks.iter_enumerated() {
            for (idx, op) in block.plain_ops.iter().enumerate() {
                let loc = IndirectUseLoc::PlainOp {
                    bb,
                    idx: idx as u32,
                };
                op.kind.for_each_use(|u| {
                    let list = &mut uses[u];
                    if list.last().copied() != Some(loc) {
                        list.push(loc);
                    }
                });
            }
            if let Some(inv_op) = block.invoke_op() {
                let loc = IndirectUseLoc::InvokeOp { bb };
                inv_op.kind.for_each_use(|u| {
                    let list = &mut uses[u];
                    if list.last().copied() != Some(loc) {
                        list.push(loc);
                    }
                });
            }
            let term_loc = IndirectUseLoc::Terminator;
            match &block.term {
                RTerm::Goto(t) => {
                    for &u in &t.args {
                        let list = &mut uses[u];
                        if list.last().copied() != Some(term_loc) {
                            list.push(term_loc);
                        }
                    }
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    let mut record = |u: ValueId| {
                        let list = &mut uses[u];
                        if list.last().copied() != Some(term_loc) {
                            list.push(term_loc);
                        }
                    };
                    record(*scrut);
                    for c in cases {
                        for &u in &c.target.args {
                            record(u);
                        }
                    }
                    for &u in &default.args {
                        record(u);
                    }
                }
                RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) => {
                    let list = &mut uses[*u];
                    if list.last().copied() != Some(term_loc) {
                        list.push(term_loc);
                    }
                }
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
                RTerm::Invoke { normal, unwind, .. } => {
                    for &u in normal.args.iter().chain(unwind.args.iter()) {
                        let list = &mut uses[u];
                        if list.last().copied() != Some(term_loc) {
                            list.push(term_loc);
                        }
                    }
                }
            }
        }
        Self { uses }
    }
}

struct LoopHoistCtx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    effects: Option<&'a EffectsSummaries>,
    field_effects: Option<&'a FieldEffects>,
    cfg: &'a Cfg,
    defs: &'a DefsTable,
    def_block: &'a IndexVec<ValueId, Option<RBlockId>>,
    use_counts: &'a IndexVec<ValueId, u32>,
    val_flags: &'a IndexVec<ValueId, u8>,
    moved_vals: &'a IndexVec<ValueId, bool>,
    entry_params: &'a BTreeSet<ValueId>,
    func_has_drop: bool,
    loop_blocks: &'a BTreeSet<RBlockId>,
    loop_fx: &'a LoopEffects,
    dom_anchor: RBlockId,
    hoisted_sites: &'a BTreeSet<(RBlockId, usize)>,
    use_index: &'a OnceCell<IndirectUseIndex>,
}

const MAX_LICM_SHADOW_HELPERS: usize = 16;

fn cloneable_licm_helper_kind(ctx: &LoopHoistCtx<'_>, op: &Op, val: ValueId) -> Option<OpKind> {
    let val_def = ctx.func.values[val];
    if val_def.carrier != Carrier::Baseline || ctx.table.is_zst(val_def.ty) {
        return None;
    }
    match &op.kind {
        OpKind::BorrowView { mutable: false, .. }
        | OpKind::Deref(_)
        | OpKind::CellLoad(_)
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::SliceView { .. }
        | OpKind::Copy(_)
        | OpKind::Binary {
            op: BinaryOp::Offset,
            ..
        }
        | OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            ..
        }
        | OpKind::VtableEq { .. } => Some(op.kind.clone()),
        OpKind::Move(src) if is_move_to_copy_safe(ctx.table, ctx.func.values[*src]) => {
            Some(OpKind::Copy(*src))
        }
        OpKind::Cast {
            kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::Transmute,
            ..
        } => Some(op.kind.clone()),
        OpKind::Intrinsic { .. }
            if super::slice_forward::slice_view_parts(
                ctx.table,
                ctx.interns,
                &op.kind,
                val_def.ty,
            )
            .is_some() =>
        {
            Some(op.kind.clone())
        }
        OpKind::Call {
            semantic: CallSemantic::Standard(std_op),
            args,
            ..
        } if args.len() == 1
            && (StdReadOp::from_standard(*std_op).is_some()
                || is_readonly_native_container_op(*std_op)) =>
        {
            Some(op.kind.clone())
        }
        OpKind::NativeVec(nv)
            if matches!(
                nv.action,
                mires_jir_ssa::repr::NativeVecAction::Len { .. }
                    | mires_jir_ssa::repr::NativeVecAction::IsEmpty { .. }
                    | mires_jir_ssa::repr::NativeVecAction::Capacity { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
            ) =>
        {
            Some(op.kind.clone())
        }
        OpKind::SoaVec(soa)
            if matches!(
                soa.action,
                mires_jir_ssa::repr::SoaVecAction::Capacity { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
            ) =>
        {
            Some(op.kind.clone())
        }
        OpKind::Call {
            semantic: semantic @ CallSemantic::Host(_),
            args,
            ..
        } if ctx
            .interns
            .and_then(|i| {
                classify_pure_js_string_op(ctx.func, ctx.table, i, semantic, args, Some(val))
            })
            .is_some() =>
        {
            Some(op.kind.clone())
        }
        _ => None,
    }
}

fn collect_licm_shadow_helpers(
    ctx: &LoopHoistCtx<'_>,
    op: &Op,
    pending_consts: &[(RBlockId, usize, ValueId)],
) -> Vec<ClonedHelper> {
    fn visit(
        ctx: &LoopHoistCtx<'_>,
        pending_consts: &[(RBlockId, usize, ValueId)],
        val: ValueId,
        visited: &mut BTreeSet<ValueId>,
        out: &mut Vec<ClonedHelper>,
    ) {
        if out.len() >= MAX_LICM_SHADOW_HELPERS || !visited.insert(val) {
            return;
        }
        let loc = pending_consts
            .iter()
            .find(|&&(_, _, v)| v == val)
            .map(|&(bb, idx, _)| (bb, idx))
            .or_else(|| {
                let (bb, idx_u32) = ctx.defs.get(val).copied().flatten()?;
                let idx = idx_u32 as usize;
                ctx.hoisted_sites.contains(&(bb, idx)).then_some((bb, idx))
            });
        let Some((h_bb, h_idx)) = loc else {
            return;
        };
        let Some(h_op) = ctx.func.blocks[h_bb].plain_ops.get(h_idx) else {
            return;
        };
        let Some(cloned_kind) = cloneable_licm_helper_kind(ctx, h_op, val) else {
            return;
        };
        let mut deps = Vec::new();
        h_op.kind.for_each_use(|dep| deps.push(dep));
        for dep in deps {
            visit(ctx, pending_consts, dep, visited, out);
        }
        if out.len() < MAX_LICM_SHADOW_HELPERS {
            out.push(ClonedHelper {
                orig_val: val,
                kind: cloned_kind,
                ty: ctx.func.values[val].ty,
                origin: h_op.origin,
            });
        }
    }

    let mut visited = BTreeSet::new();
    let mut out = Vec::new();
    let mut roots = Vec::new();
    op.kind.for_each_use(|u| roots.push(u));
    for u in roots {
        visit(ctx, pending_consts, u, &mut visited, &mut out);
    }
    out
}

fn is_licm_slice_metadata_op(
    table: &TypeTable,
    interns: Option<&Interns>,
    op: &Op,
    res_ty: TypeId,
) -> bool {
    if !dynamic_witness::is_ptr_metadata_len_ty(table, res_ty) {
        return false;
    }
    match &op.kind {
        OpKind::SliceView { .. } => true,
        OpKind::Intrinsic { .. } => {
            super::slice_forward::slice_view_parts(table, interns, &op.kind, res_ty).is_some()
        }
        OpKind::Call {
            semantic:
                CallSemantic::Standard(
                    StandardOperation::VecAsSlice
                    | StandardOperation::NativeVecAsSlice
                    | StandardOperation::VecAsMutSlice
                    | StandardOperation::NativeVecAsMutSlice
                    | StandardOperation::StringAsStr
                    | StandardOperation::NativeStrAsStr,
                ),
            args,
            ..
        } => args.len() == 1,
        OpKind::NativeVec(nv) => matches!(
            nv.action,
            mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
        ),
        OpKind::SoaVec(soa) => matches!(
            soa.action,
            mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
        ),
        _ => false,
    }
}

fn build_licm_shadow_site(
    ctx: &LoopHoistCtx<'_>,
    bb: RBlockId,
    op: &Op,
    res: ValueId,
    pending_consts: &[(RBlockId, usize, ValueId)],
    seq: usize,
) -> Option<LicmShadowSite> {
    let func = ctx.func;
    let table = ctx.table;
    let interns = ctx.interns;
    let pass = shadow_checked_licm_pass(func, table, interns, op)?;
    let res_def = func.values[res];
    if res_def.carrier != Carrier::Baseline {
        return None;
    }
    let mode = if dynamic_witness::is_checkable_scalar_ty(table, res_def.ty) {
        LicmCheckMode::Scalar
    } else if is_licm_slice_metadata_op(table, interns, op, res_def.ty) {
        let len_ty = dynamic_witness::find_u32_ty(table)?;
        LicmCheckMode::SlicePtrMetadata { len_ty }
    } else {
        return None;
    };
    let helpers = collect_licm_shadow_helpers(ctx, op, pending_consts);
    Some(LicmShadowSite {
        pass,
        block: bb,
        insert_at: 0,
        seq,
        hoisted_val: res,
        helpers,
        read_kind: op.kind.clone(),
        ty: res_def.ty,
        mode,
        origin: op.origin,
    })
}

fn commit_loop_shadow_sites(
    touched_blocks: &BTreeSet<RBlockId>,
    hoisted_sites: &BTreeSet<(RBlockId, usize)>,
    all_shadows: &mut Vec<LicmShadowSite>,
    loop_new_shadows: Vec<(RBlockId, usize, LicmShadowSite)>,
) {
    for site in all_shadows.iter_mut() {
        if touched_blocks.contains(&site.block) {
            let removed_before = hoisted_sites
                .range((site.block, 0)..(site.block, site.insert_at))
                .count();
            site.insert_at -= removed_before;
        }
    }
    for (orig_bb, orig_idx, mut site) in loop_new_shadows {
        let removed_before = hoisted_sites
            .range((orig_bb, 0)..(orig_bb, orig_idx))
            .count();
        site.insert_at = orig_idx - removed_before;
        all_shadows.push(site);
    }
}

fn shadow_checked_licm_pass(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    op: &Op,
) -> Option<WitnessPass> {
    match &op.kind {
        OpKind::Deref(_)
        | OpKind::CellLoad(_)
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::SliceView { .. }
        | OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            ..
        } => Some(WitnessPass::Licm),
        OpKind::Intrinsic { .. }
            if op.result.is_some_and(|r| {
                super::slice_forward::slice_view_parts(table, interns, &op.kind, func.values[r].ty)
                    .is_some()
            }) =>
        {
            Some(WitnessPass::Licm)
        }
        OpKind::Call {
            semantic: CallSemantic::Standard(std_op),
            args,
            ..
        } if args.len() == 1
            && (StdReadOp::from_standard(*std_op).is_some()
                || is_readonly_native_container_op(*std_op)) =>
        {
            Some(WitnessPass::Licm)
        }
        OpKind::NativeVec(nv)
            if matches!(
                nv.action,
                mires_jir_ssa::repr::NativeVecAction::Len { .. }
                    | mires_jir_ssa::repr::NativeVecAction::IsEmpty { .. }
                    | mires_jir_ssa::repr::NativeVecAction::Capacity { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
            ) =>
        {
            Some(WitnessPass::Licm)
        }
        OpKind::SoaVec(soa)
            if matches!(
                soa.action,
                mires_jir_ssa::repr::SoaVecAction::Capacity { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
            ) =>
        {
            Some(WitnessPass::Licm)
        }
        OpKind::Call {
            semantic: semantic @ CallSemantic::Host(_),
            args,
            ..
        } if interns
            .and_then(|i| classify_pure_js_string_op(func, table, i, semantic, args, op.result))
            .is_some() =>
        {
            Some(WitnessPass::JsString)
        }
        _ => None,
    }
}

fn find_preheader(
    func: &Func,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> Option<PreheaderPlan> {
    if header == RBlockId(0) {
        return None;
    }
    let outside_preds: Vec<RBlockId> = cfg
        .reachable_preds(header)
        .filter(|pred| !loop_blocks.contains(pred))
        .collect();
    if outside_preds.is_empty() {
        return None;
    }
    if let [pred] = outside_preds.as_slice() {
        let pred = *pred;
        return match &func.blocks[pred].term {
            RTerm::Goto(target) if target.block == header => Some(PreheaderPlan::Existing(pred)),
            RTerm::Switch { cases, default, .. } => {
                let mut found: Option<SwitchArm> = None;
                let mut multi_arm = false;
                for (ci, case) in cases.iter().enumerate() {
                    if case.target.block == header {
                        if found.is_some() {
                            multi_arm = true;
                        } else {
                            found = Some(SwitchArm::Case(ci));
                        }
                    }
                }
                if default.block == header {
                    if found.is_some() {
                        multi_arm = true;
                    } else {
                        found = Some(SwitchArm::Default);
                    }
                }
                if multi_arm {
                    let idom = cfg.doms.idom[header]?;
                    if loop_blocks.contains(&idom) || !cfg.doms.dominates(idom, header) {
                        return None;
                    }
                    Some(PreheaderPlan::MergePredecessors {
                        idom,
                        preds: outside_preds,
                    })
                } else {
                    found.map(|arm| PreheaderPlan::SplitSwitchEdge { pred, arm })
                }
            }
            _ => None,
        };
    }

    // Multiple reachable outside predecessors: require an outside immediate dominator and reject
    // any outside predecessor terminating in `RTerm::Invoke` (whose `normal` edge must remain
    // private and whose `unwind` edge carries landing-pad exception state).
    let idom = cfg.doms.idom[header]?;
    if loop_blocks.contains(&idom) || !cfg.doms.dominates(idom, header) {
        return None;
    }
    for &pred in &outside_preds {
        match &func.blocks[pred].term {
            RTerm::Goto(target) if target.block == header => {}
            RTerm::Switch { cases, default, .. }
                if cases.iter().any(|c| c.target.block == header) || default.block == header => {}
            _ => return None,
        }
    }
    Some(PreheaderPlan::MergePredecessors {
        idom,
        preds: outside_preds,
    })
}

fn count_value_uses(func: &Func) -> IndexVec<ValueId, u32> {
    let mut counts = IndexVec::from_elem(0u32, func.values.len());
    for block in &func.blocks {
        block.for_each_use(|v| {
            counts[v] = counts[v].saturating_add(1);
        });
    }
    counts
}

fn collect_moved_values(func: &Func) -> IndexVec<ValueId, bool> {
    let mut moved = IndexVec::from_elem(false, func.values.len());
    for block in &func.blocks {
        for op in &block.plain_ops {
            if let OpKind::Move(src) = op.kind {
                moved[src] = true;
            }
        }
    }
    moved
}

fn func_has_non_trivial_drop(func: &Func) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                    ..
                } if !matches!((root, path.as_slice()), (Root::Cell(_), []))
            )
        })
    })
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

fn peel_copy_or_move(func: &Func, defs: &DefsTable, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        match def_kind(func, defs, v) {
            Some(OpKind::Copy(s) | OpKind::Move(s)) => v = *s,
            _ => break,
        }
    }
    v
}

/// Classifies a `StoreThrough` target derived from `SoaVec::SliceGetUnchecked` (`&mut T` or
/// `*mut T`), returning `Some(StoreWrite::SoaElemField { .. })` when the write targets a
/// specific non-union struct/tuple field (or the whole element) with zero trailing `Deref`s.
fn classify_soa_elem_store(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    ptr: ValueId,
) -> Option<StoreWrite> {
    let ptr = peel_copy_or_move(func, defs, ptr);
    let (mut cur_root, mut cur_path): (PlaceRoot, Vec<ProjKey>) = match def_kind(func, defs, ptr) {
        Some(OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) => {
            let r = match *root {
                Root::Value(v) => PlaceRoot::Value(peel_copy_or_move(func, defs, v)),
                Root::Cell(c) => PlaceRoot::Cell(c),
            };
            (r, path.iter().copied().map(proj_key).collect())
        }
        Some(OpKind::SoaVec(soa))
            if matches!(
                soa.action,
                mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
            ) =>
        {
            (PlaceRoot::Value(ptr), vec![ProjKey::Deref])
        }
        _ => return None,
    };

    for _ in 0..16 {
        let PlaceRoot::Value(inner) = cur_root else {
            break;
        };
        if cur_path.first() != Some(&ProjKey::Deref) {
            break;
        }
        let inner = peel_copy_or_move(func, defs, inner);
        let Some(
            OpKind::BorrowView {
                root: ir, path: ip, ..
            }
            | OpKind::RawView {
                root: ir, path: ip, ..
            },
        ) = def_kind(func, defs, inner)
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

    let PlaceRoot::Value(root_val) = cur_root else {
        return None;
    };
    let elem_val = peel_copy_or_move(func, defs, root_val);
    let Some(OpKind::SoaVec(soa)) = def_kind(func, defs, elem_val) else {
        return None;
    };
    let mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } = soa.action else {
        return None;
    };
    let elem_ty = soa.meta.elem_ty;
    if table.crosses_transparent_union(elem_ty)
        || !matches!(
            peeled_desc(table, elem_ty).map(|d| &d.kind),
            Some(
                TypeKind::Tuple(_)
                    | TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    }
            )
        )
    {
        return None;
    }
    if cur_path.first() != Some(&ProjKey::Deref) {
        return None;
    }
    if !cur_path[1..]
        .iter()
        .all(|step| matches!(step, ProjKey::Field { .. }))
    {
        return None;
    }
    let field = match cur_path.get(1) {
        Some(ProjKey::Field { field, .. }) => Some(*field),
        None => None,
        _ => return None,
    };

    let mut slice_v = peel_copy_or_move(func, defs, slice);
    for _ in 0..4 {
        if let Some(OpKind::BorrowView {
            root: Root::Value(inner),
            path: bp,
            ..
        }) = def_kind(func, defs, slice_v)
        {
            if bp.as_slice() == [Proj::Deref] {
                slice_v = peel_copy_or_move(func, defs, *inner);
                continue;
            }
        }
        break;
    }
    let vec_ptr = match def_kind(func, defs, slice_v) {
        Some(OpKind::SoaVec(s)) => match s.action {
            mires_jir_ssa::repr::SoaVecAction::AsMutSlice { vec }
            | mires_jir_ssa::repr::SoaVecAction::AsSlice { vec } => Some(vec),
            _ => None,
        },
        Some(OpKind::Call {
            semantic:
                CallSemantic::Standard(
                    StandardOperation::VecAsMutSlice | StandardOperation::NativeVecAsMutSlice,
                ),
            args,
            ..
        }) => args.first().copied(),
        _ => None,
    };
    let vec_place = vec_ptr.and_then(|vp| resolve_safe_deref_place(func, table, defs, vp));

    Some(StoreWrite::SoaElemField {
        elem_ty,
        elem_val,
        field,
        vec_place,
    })
}

fn classify_store_through_write(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    ptr: ValueId,
) -> StoreWrite {
    if let Some(soa_write) = classify_soa_elem_store(func, table, defs, ptr) {
        return soa_write;
    }
    let Some(elem_place) = resolve_safe_deref_place(func, table, defs, ptr) else {
        return StoreWrite::Unknown;
    };
    if let (PlaceRoot::Value(root_val), path) = &elem_place {
        // Case 1: `slice[idx].field = val` where `slice` is a `VecAsMutSlice` /
        // `NativeVecAsMutSlice` result and no `Deref` follows the element index.
        if matches!(
            path.as_slice(),
            [
                ProjKey::Deref,
                ProjKey::Index(_) | ProjKey::ConstIndex { .. },
                ..
            ]
        ) && !path[2..].contains(&ProjKey::Deref)
        {
            let mut slice_v = peel_copy_or_move(func, defs, *root_val);
            for _ in 0..4 {
                if let Some(OpKind::BorrowView {
                    root: Root::Value(inner),
                    path: bp,
                    ..
                }) = def_kind(func, defs, slice_v)
                {
                    if bp.as_slice() == [Proj::Deref] {
                        slice_v = peel_copy_or_move(func, defs, *inner);
                        continue;
                    }
                }
                break;
            }
            let mut_slice_vec_ptr = match def_kind(func, defs, slice_v) {
                Some(OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecAsMutSlice
                            | StandardOperation::NativeVecAsMutSlice,
                        ),
                    args,
                    ..
                }) => args.first().copied(),
                Some(OpKind::NativeVec(nv)) => match nv.action {
                    mires_jir_ssa::repr::NativeVecAction::AsMutSlice { vec } => Some(vec),
                    _ => None,
                },
                Some(OpKind::SoaVec(soa)) => match soa.action {
                    mires_jir_ssa::repr::SoaVecAction::AsMutSlice { vec } => Some(vec),
                    _ => None,
                },
                _ => None,
            };
            if let Some(vec_ptr) = mut_slice_vec_ptr {
                let vec_place = resolve_safe_deref_place(func, table, defs, vec_ptr);
                return StoreWrite::VecElem {
                    elem_place,
                    vec_place,
                };
            }
        }
        // Case 2: `VecIndexMut(&mut vec, idx)` followed by element field writes with no extra
        // `Deref`.
        if matches!(path.first(), Some(ProjKey::Deref)) && !path[1..].contains(&ProjKey::Deref) {
            let elem_v = peel_copy_or_move(func, defs, *root_val);
            if let Some(OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::VecIndexMut),
                args,
                ..
            }) = def_kind(func, defs, elem_v)
            {
                if let Some(&vec_ptr) = args.first() {
                    let vec_place = resolve_safe_deref_place(func, table, defs, vec_ptr);
                    return StoreWrite::VecElem {
                        elem_place,
                        vec_place,
                    };
                }
            }
        }
    }
    StoreWrite::Place(elem_place)
}

/// Whether `v` is defined directly by a freshly allocated `Vec` constructor (`NativeVec`,
/// `SoaVec`, or default-allocator `StandardOperation` `Vec::new` / `with_capacity` / etc.).
fn is_fresh_vec_ctor_val(func: &Func, defs: &DefsTable, v: ValueId) -> bool {
    let vp = peel_copy_or_move(func, defs, v);
    match def_kind(func, defs, vp) {
        Some(OpKind::NativeVec(nv)) => {
            use mires_jir_ssa::repr::NativeVecAction as A;
            matches!(
                nv.action,
                A::New
                    | A::WithCapacity { .. }
                    | A::FromElemZeroed { .. }
                    | A::FromArray { .. }
                    | A::Clone { .. }
                    | A::FromElem { .. }
                    | A::SliceToVec { .. }
            )
        }
        Some(OpKind::SoaVec(soa)) => {
            use mires_jir_ssa::repr::SoaVecAction as A;
            matches!(
                soa.action,
                A::New | A::WithCapacity { .. } | A::FromElemZeroed { .. } | A::FromArray { .. }
            )
        }
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(std_op),
            ..
        }) => matches!(
            std_op,
            StandardOperation::VecNew
                | StandardOperation::VecWithCapacity
                | StandardOperation::NativeVecNew
                | StandardOperation::NativeVecWithCapacity
                | StandardOperation::NativeVecFromElemZeroed
                | StandardOperation::NativeVecFromArray
                | StandardOperation::VecClone
                | StandardOperation::VecFromElem
                | StandardOperation::SliceToVec
        ),
        _ => false,
    }
}

/// Whether `op` uses a tracked borrow of a fresh local `Vec` strictly for non-escaping `Vec`
/// operations (never leaking a pointer/reference to the `Vec` or its elements into heap, calls,
/// or unrelated variables).
fn is_non_escaping_fresh_vec_borrow_op(op: &Op, borrows: &BTreeSet<ValueId>) -> bool {
    match &op.kind {
        OpKind::Copy(_) | OpKind::Move(_) | OpKind::Drop { .. } => true,
        OpKind::BorrowView {
            root: Root::Value(v),
            path,
            ..
        } if borrows.contains(v) && matches!(path.as_slice(), [] | [Proj::Deref]) => true,
        OpKind::NativeVec(nv) => {
            use mires_jir_ssa::repr::NativeVecAction as A;
            let allowed = matches!(
                nv.action,
                A::Len { .. }
                    | A::IsEmpty { .. }
                    | A::Capacity { .. }
                    | A::Push { .. }
                    | A::Pop { .. }
                    | A::Reserve { .. }
                    | A::ReserveExact { .. }
                    | A::TryReserve { .. }
                    | A::TryReserveExact { .. }
                    | A::ShrinkTo { .. }
                    | A::TryShrinkTo { .. }
                    | A::ShrinkToFit { .. }
                    | A::Clear { .. }
                    | A::Truncate { .. }
                    | A::GrowOne { .. }
                    | A::Resize { .. }
            );
            let mut borrow_uses = 0usize;
            op.kind.for_each_use(|u| {
                if borrows.contains(&u) {
                    borrow_uses += 1;
                }
            });
            allowed
                && borrow_uses == 1
                && nv.action.vec_recv().is_some_and(|r| borrows.contains(&r))
        }
        OpKind::SoaVec(soa) => {
            use mires_jir_ssa::repr::SoaVecAction as A;
            let allowed = matches!(
                soa.action,
                A::Capacity { .. }
                    | A::Push { .. }
                    | A::Pop { .. }
                    | A::Reserve { .. }
                    | A::ReserveExact { .. }
                    | A::TryReserve { .. }
                    | A::TryReserveExact { .. }
                    | A::ShrinkTo { .. }
                    | A::TryShrinkTo { .. }
                    | A::GrowOne { .. }
                    | A::Clear { .. }
                    | A::Truncate { .. }
                    | A::Resize { .. }
            );
            let mut borrow_uses = 0usize;
            op.kind.for_each_use(|u| {
                if borrows.contains(&u) {
                    borrow_uses += 1;
                }
            });
            allowed
                && borrow_uses == 1
                && soa.action.vec_recv().is_some_and(|r| borrows.contains(&r))
        }
        OpKind::Call {
            semantic: CallSemantic::Standard(std_op),
            args,
            ..
        } => {
            let allowed = matches!(
                std_op,
                StandardOperation::VecPush
                    | StandardOperation::NativeVecPush
                    | StandardOperation::VecLen
                    | StandardOperation::VecIsEmpty
                    | StandardOperation::VecCapacity
                    | StandardOperation::NativeVecCapacity
                    | StandardOperation::VecReserve
                    | StandardOperation::NativeVecReserve
                    | StandardOperation::VecReserveExact
                    | StandardOperation::NativeVecReserveExact
                    | StandardOperation::VecPop
                    | StandardOperation::NativeVecPop
                    | StandardOperation::VecClear
                    | StandardOperation::VecTruncate
            );
            allowed
                && args.first().is_some_and(|a| borrows.contains(a))
                && args.iter().skip(1).all(|a| !borrows.contains(a))
        }
        _ => false,
    }
}

/// Checks whether `borrows` (the set of whole-vec borrows of a fresh local `Vec`) never escape
/// through any op or terminator in `func`.
fn audit_fresh_vec_borrows(func: &Func, borrows: &mut BTreeSet<ValueId>) -> bool {
    const MAX_TRACKED_BORROWS: usize = 32;
    loop {
        let before = borrows.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if borrows.contains(&res) {
                    continue;
                }
                let derived = match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => borrows.contains(s),
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path,
                        ..
                    } => borrows.contains(s) && matches!(path.as_slice(), [] | [Proj::Deref]),
                    _ => false,
                };
                if derived {
                    borrows.insert(res);
                    if borrows.len() > MAX_TRACKED_BORROWS {
                        return false;
                    }
                }
            }
        }
        if borrows.len() == before {
            break;
        }
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            let mut touches = false;
            op.kind.for_each_use(|u| {
                if borrows.contains(&u) {
                    touches = true;
                }
            });
            if touches && !is_non_escaping_fresh_vec_borrow_op(op, borrows) {
                return false;
            }
        }
        let mut term_escapes = false;
        match &block.term {
            RTerm::Goto(t) => {
                if t.args.iter().any(|u| borrows.contains(u)) {
                    term_escapes = true;
                }
            }
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                if borrows.contains(scrut)
                    || cases
                        .iter()
                        .any(|c| c.target.args.iter().any(|u| borrows.contains(u)))
                    || default.args.iter().any(|u| borrows.contains(u))
                {
                    term_escapes = true;
                }
            }
            RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) => {
                if borrows.contains(u) {
                    term_escapes = true;
                }
            }
            RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            RTerm::Invoke { normal, unwind, .. } => {
                if normal
                    .args
                    .iter()
                    .chain(unwind.args.iter())
                    .any(|u| borrows.contains(u))
                {
                    term_escapes = true;
                }
            }
        }
        if term_escapes {
            return false;
        }
    }
    true
}

/// Proves that `vec_place` refers to a freshly allocated, strictly non-escaping local `Vec` cell
/// or SSA value whose address is never stored into heap/other cells, raw-addressed, or passed to
/// arbitrary calls.
fn detect_fresh_local_vec_root(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    vec_place: Option<&ResolvedPlace>,
) -> Option<FreshLocalVecRoot> {
    let (root, path) = vec_place?;
    if !path.is_empty() {
        return None;
    }
    match *root {
        PlaceRoot::Cell(cell) => {
            if !is_global_vec_ty(table, func.cells[cell].ty) {
                return None;
            }
            let mut saw_alloc = false;
            let mut saw_store = false;
            let mut borrows: BTreeSet<ValueId> = BTreeSet::new();
            let mut loaded_vals: BTreeSet<ValueId> = BTreeSet::new();
            for block in &func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::CellAlloc(c) if *c == cell => saw_alloc = true,
                        OpKind::CellStore { cell: c, v } if *c == cell => {
                            if !is_fresh_vec_ctor_val(func, defs, *v) {
                                return None;
                            }
                            saw_store = true;
                        }
                        OpKind::RawView {
                            root: Root::Cell(c),
                            ..
                        } if *c == cell => return None,
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path: bp,
                            ..
                        } if *c == cell => {
                            if !bp.is_empty() {
                                return None;
                            }
                            if let Some(res) = op.result {
                                borrows.insert(res);
                            }
                        }
                        OpKind::CellLoad(c) if *c == cell => {
                            if let Some(res) = op.result {
                                loaded_vals.insert(res);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !saw_alloc || !saw_store || !audit_fresh_vec_borrows(func, &mut borrows) {
                return None;
            }
            if !loaded_vals.is_empty() {
                for block in &func.blocks {
                    for op in block.all_ops() {
                        let mut touches_load = false;
                        op.kind.for_each_use(|u| {
                            if loaded_vals.contains(&u) {
                                touches_load = true;
                            }
                        });
                        if touches_load && !matches!(op.kind, OpKind::Drop { .. }) {
                            return None;
                        }
                    }
                    if !matches!(block.term, RTerm::Return(_)) {
                        let mut bad = false;
                        block.term.for_each_use(|u| {
                            if loaded_vals.contains(&u) {
                                bad = true;
                            }
                        });
                        if bad {
                            return None;
                        }
                    }
                }
            }
            Some(FreshLocalVecRoot::Cell(cell))
        }
        PlaceRoot::Value(val) => {
            if !is_global_vec_ty(table, func.values[val].ty)
                || !is_fresh_vec_ctor_val(func, defs, val)
            {
                return None;
            }
            let mut aliases: BTreeSet<ValueId> = BTreeSet::from([val]);
            loop {
                let before = aliases.len();
                for block in &func.blocks {
                    for op in block.all_ops() {
                        if let Some(res) = op.result {
                            if !aliases.contains(&res)
                                && matches!(op.kind, OpKind::Copy(s) | OpKind::Move(s) if aliases.contains(&s))
                            {
                                aliases.insert(res);
                                if aliases.len() > 16 {
                                    return None;
                                }
                            }
                        }
                    }
                }
                if aliases.len() == before {
                    break;
                }
            }
            let mut borrows: BTreeSet<ValueId> = BTreeSet::new();
            for block in &func.blocks {
                for op in block.all_ops() {
                    let mut touches = false;
                    op.kind.for_each_use(|u| {
                        if aliases.contains(&u) {
                            touches = true;
                        }
                    });
                    if !touches {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) | OpKind::Drop { .. } => {}
                        OpKind::BorrowView {
                            root: Root::Value(v),
                            path: bp,
                            ..
                        } if aliases.contains(v) && bp.is_empty() => {
                            if let Some(res) = op.result {
                                borrows.insert(res);
                            }
                        }
                        _ => return None,
                    }
                }
                if !matches!(block.term, RTerm::Return(_)) {
                    let mut bad = false;
                    block.term.for_each_use(|u| {
                        if aliases.contains(&u) {
                            bad = true;
                        }
                    });
                    if bad {
                        return None;
                    }
                }
            }
            audit_fresh_vec_borrows(func, &mut borrows).then_some(FreshLocalVecRoot::Value(val))
        }
    }
}

/// Returns `true` if `rr` may alias a proven fresh non-escaping local `Vec` root `fresh_local`.
///
/// Because `detect_fresh_local_vec_root` proved `fresh_local` never escapes into heap memory,
/// raw pointers, other cells, or arbitrary calls, any place rooted at another cell, a function
/// parameter, or a call/load independent of `fresh_local` is provably disjoint.
fn place_may_alias_fresh_local(
    func: &Func,
    defs: &DefsTable,
    rr: PlaceRoot,
    fresh_local: FreshLocalVecRoot,
) -> bool {
    match (rr, fresh_local) {
        (PlaceRoot::Cell(c), FreshLocalVecRoot::Cell(fc)) => c == fc,
        (PlaceRoot::Cell(_), FreshLocalVecRoot::Value(_)) => false,
        (PlaceRoot::Value(mut cur), fl) => {
            for _ in 0..8 {
                if fl == FreshLocalVecRoot::Value(cur) {
                    return true;
                }
                match def_kind(func, defs, cur) {
                    None
                    | Some(OpKind::Const(_) | OpKind::Call { .. } | OpKind::Aggregate { .. }) => {
                        return false;
                    }
                    Some(
                        OpKind::Copy(s)
                        | OpKind::Move(s)
                        | OpKind::Field { base: s, .. }
                        | OpKind::Deref(s)
                        | OpKind::Cast { v: s, .. },
                    ) => cur = *s,
                    Some(OpKind::BorrowView { root, .. } | OpKind::RawView { root, .. }) => {
                        match *root {
                            Root::Cell(c) => return fl == FreshLocalVecRoot::Cell(c),
                            Root::Value(v) => cur = v,
                        }
                    }
                    Some(OpKind::CellLoad(c)) => return fl == FreshLocalVecRoot::Cell(*c),
                    Some(OpKind::NativeVec(nv)) => match nv.action.vec_recv() {
                        Some(v) => cur = v,
                        None => return false,
                    },
                    Some(OpKind::SoaVec(soa)) => match soa.action.vec_recv() {
                        Some(v) => cur = v,
                        None => return false,
                    },
                    Some(_) => return true,
                }
            }
            true
        }
    }
}

fn analyze_loop_effects(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    field_effects: Option<&FieldEffects>,
    defs: &DefsTable,
    loop_blocks: &BTreeSet<RBlockId>,
) -> LoopEffects {
    let mut fx = LoopEffects {
        has_opaque_write: false,
        has_any_store_through: false,
        written_cells: BTreeMap::new(),
        mutated_values: BTreeSet::new(),
        store_through_writes: Vec::new(),
        vec_effects: if field_effects.is_some() {
            FnEffectSummary::empty()
        } else {
            FnEffectSummary::default()
        },
    };
    let allow_isolated_vec_push = field_effects.is_some_and(|fe| !fe.has_custom_allocator);
    let allow_native_carrier_vec_push = field_effects.is_none_or(|fe| !fe.has_custom_allocator);
    for &bb in loop_blocks {
        if let RTerm::Invoke { unwind, .. } = &func.blocks[bb].term {
            if loop_blocks.contains(&unwind.block) {
                fx.vec_effects = FnEffectSummary::default();
            }
        }
        for op in func.blocks[bb].all_ops() {
            if let Some(fe) = field_effects {
                fx.vec_effects
                    .join_with(&fe.op_effect_summary(func, table, interns, op));
            }
            match &op.kind {
                OpKind::CellAlloc(cell) | OpKind::CellStore { cell, .. } => {
                    fx.record_cell_whole_write(*cell);
                }
                OpKind::StoreThrough { ptr, .. } => {
                    let write = if !fx.has_opaque_write {
                        classify_store_through_write(func, table, defs, *ptr)
                    } else {
                        StoreWrite::Unknown
                    };
                    if let StoreWrite::Place((PlaceRoot::Value(base), ref path)) = write {
                        if is_loop_local_fresh_agg(func, defs, loop_blocks, base)
                            && !path.contains(&ProjKey::Deref)
                        {
                            fx.mutated_values.insert(base);
                            continue;
                        }
                    }
                    if let StoreWrite::Place((PlaceRoot::Cell(cell), ref path)) = write {
                        fx.record_cell_path_write(func, table, cell, path);
                    }
                    fx.has_any_store_through = true;
                    if !fx.has_opaque_write {
                        fx.store_through_writes.push(write);
                    }
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    fx.mutated_values.insert(*base);
                    if !is_loop_local_fresh_agg(func, defs, loop_blocks, *base) {
                        fx.has_opaque_write = true;
                    }
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable: true,
                } => match root {
                    Root::Cell(cell) => {
                        if !matches!(path.first(), Some(Proj::Deref)) {
                            let path_keys: Vec<ProjKey> =
                                path.iter().copied().map(proj_key).collect();
                            fx.record_cell_path_write(func, table, *cell, &path_keys);
                        }
                    }
                    Root::Value(v) => {
                        if !matches!(path.first(), Some(Proj::Deref)) {
                            fx.mutated_values.insert(*v);
                        }
                    }
                },
                OpKind::RawView { root, path, .. } => match root {
                    Root::Cell(cell) => {
                        if !matches!(path.first(), Some(Proj::Deref)) {
                            fx.record_cell_whole_write(*cell);
                        }
                    }
                    Root::Value(v) => {
                        if !matches!(path.first(), Some(Proj::Deref)) {
                            fx.mutated_values.insert(*v);
                        }
                    }
                },
                OpKind::Drop { root, glue, .. } if !matches!(glue, DropGlue::None) => {
                    match root {
                        Root::Cell(cell) => {
                            fx.record_cell_whole_write(*cell);
                        }
                        Root::Value(v) => {
                            fx.mutated_values.insert(*v);
                        }
                    }
                    if licm_may_mutate_memory(op, func, table, interns, effects) {
                        fx.has_opaque_write = true;
                    }
                }
                OpKind::NativeVec(nv)
                    if allow_native_carrier_vec_push
                        && matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::Push { .. }
                        ) =>
                {
                    if let mires_jir_ssa::repr::NativeVecAction::Push { vec, .. } = nv.action {
                        let ty = func.values[vec].ty;
                        let candidate = table.pointee(ty).unwrap_or(ty);
                        if is_global_vec_ty(table, candidate) {
                            let vec_ty = table.peeled(candidate);
                            let vec_place = resolve_safe_deref_place(func, table, defs, vec);
                            let fresh_local =
                                detect_fresh_local_vec_root(func, table, defs, vec_place.as_ref());
                            if let Some((PlaceRoot::Cell(cell), ref path)) = vec_place {
                                fx.record_cell_path_write(func, table, cell, path);
                            }
                            fx.has_any_store_through = true;
                            if !fx.has_opaque_write {
                                fx.store_through_writes.push(StoreWrite::VecPushOnly {
                                    vec_ty,
                                    vec_place,
                                    fresh_local,
                                });
                            }
                        } else {
                            fx.has_opaque_write = true;
                        }
                    }
                }
                OpKind::SoaVec(soa)
                    if allow_native_carrier_vec_push
                        && matches!(soa.action, mires_jir_ssa::repr::SoaVecAction::Push { .. }) =>
                {
                    if let mires_jir_ssa::repr::SoaVecAction::Push { vec, .. } = soa.action {
                        let ty = func.values[vec].ty;
                        let candidate = table.pointee(ty).unwrap_or(ty);
                        if is_global_vec_ty(table, candidate) {
                            let vec_ty = table.peeled(candidate);
                            let vec_place = resolve_safe_deref_place(func, table, defs, vec);
                            let fresh_local =
                                detect_fresh_local_vec_root(func, table, defs, vec_place.as_ref());
                            if let Some((PlaceRoot::Cell(cell), ref path)) = vec_place {
                                fx.record_cell_path_write(func, table, cell, path);
                            }
                            fx.has_any_store_through = true;
                            if !fx.has_opaque_write {
                                fx.store_through_writes.push(StoreWrite::VecPushOnly {
                                    vec_ty,
                                    vec_place,
                                    fresh_local,
                                });
                            }
                        } else {
                            fx.has_opaque_write = true;
                        }
                    }
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecPush | StandardOperation::NativeVecPush,
                        ),
                    args,
                    ..
                } if allow_isolated_vec_push => {
                    let pushed_vec = args.first().and_then(|&a| {
                        let ty = func.values[a].ty;
                        let candidate = table.pointee(ty).unwrap_or(ty);
                        is_global_vec_ty(table, candidate).then(|| table.peeled(candidate))
                    });
                    if let Some(vec_ty) = pushed_vec {
                        let vec_place = resolve_safe_deref_place(func, table, defs, args[0]);
                        let fresh_local =
                            detect_fresh_local_vec_root(func, table, defs, vec_place.as_ref());
                        if let Some((PlaceRoot::Cell(cell), ref path)) = vec_place {
                            fx.record_cell_path_write(func, table, cell, path);
                        }
                        fx.has_any_store_through = true;
                        if !fx.has_opaque_write {
                            fx.store_through_writes.push(StoreWrite::VecPushOnly {
                                vec_ty,
                                vec_place,
                                fresh_local,
                            });
                        }
                    } else {
                        fx.has_opaque_write = true;
                    }
                }
                _ => {
                    if licm_may_mutate_memory(op, func, table, interns, effects) {
                        fx.has_opaque_write = true;
                    }
                }
            }
        }
    }
    fx
}

/// Computes, for blocks unconditionally reached from `header` along straight-line `Goto` chains
/// inside `loop_blocks`, the prefix length of `plain_ops` guaranteed to execute before any
/// potentially trapping, unwinding, or mutating barrier.
fn compute_guaranteed_entry_ops(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> BTreeMap<RBlockId, usize> {
    let mut out = BTreeMap::new();
    let mut cur = header;
    let mut visited = BTreeSet::new();
    while visited.insert(cur) {
        let block = &func.blocks[cur];
        let mut limit = block.plain_ops.len();
        let mut hit_barrier = false;
        for (idx, op) in block.plain_ops.iter().enumerate() {
            if licm_may_mutate_memory(op, func, table, interns, effects) {
                limit = idx;
                hit_barrier = true;
                break;
            }
            if op_may_trap_or_diverge(op, func, table, interns, effects) {
                // `op` itself is guaranteed to execute on loop entry before any prior trap,
                // divergence, or memory mutation; no subsequent op may speculate past it.
                limit = idx + 1;
                hit_barrier = true;
                break;
            }
        }
        out.insert(cur, limit);
        if hit_barrier {
            break;
        }
        match &block.term {
            RTerm::Goto(target)
                if target.block != header
                    && loop_blocks.contains(&target.block)
                    && cfg.reachable_preds(target.block).count() == 1 =>
            {
                cur = target.block;
            }
            _ => break,
        }
    }
    out
}

/// Returns `true` iff every step in `(root, path)` is a non-trapping projection (`Deref`,
/// `Field`, optional `Downcast`, or `ConstantIndex { offset, from_end: false, .. }` applied to a
/// fixed-size `TypeKind::Array { length, .. }` with `offset < length`). Slice `ConstantIndex`,
/// `from_end: true`, `Index`, and `Subslice` always fail closed (`false`).
fn borrow_path_is_statically_inbounds(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
    allow_downcast: bool,
) -> bool {
    let mut cur_ty = match root {
        Root::Value(v) => func.values[v].ty,
        Root::Cell(c) => func.cells[c].ty,
    };
    let mut pending_variant: Option<u32> = None;
    for &step in path {
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        match step {
            Proj::Deref => {
                if pending_variant.is_some() {
                    return false;
                }
                match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => {
                        cur_ty = *pointee;
                    }
                    _ => return false,
                }
            }
            Proj::Field { ty, .. } => {
                cur_ty = ty;
                pending_variant = None;
            }
            Proj::Downcast { variant } => {
                if !allow_downcast || pending_variant.is_some() {
                    return false;
                }
                pending_variant = Some(variant);
            }
            Proj::ConstantIndex {
                offset,
                from_end: false,
                ..
            } => {
                if pending_variant.is_some() {
                    return false;
                }
                match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, length }) if offset < *length => {
                        cur_ty = *element;
                    }
                    _ => return false,
                }
            }
            Proj::ConstantIndex { from_end: true, .. } | Proj::Index(_) | Proj::Subslice { .. } => {
                return false
            }
        }
    }
    true
}

/// Same statically in-bounds fixed-array check as [`borrow_path_is_statically_inbounds`], over
/// canonical `(PlaceRoot, &[ProjKey])` paths without downcasts.
fn place_path_is_statically_inbounds(
    func: &Func,
    table: &TypeTable,
    rr: PlaceRoot,
    rp: &[ProjKey],
) -> bool {
    let mut cur_ty = match rr {
        PlaceRoot::Value(v) => func.values[v].ty,
        PlaceRoot::Cell(c) => func.cells[c].ty,
    };
    for &step in rp {
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        match step {
            ProjKey::Deref => match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Reference { pointee, .. }) => cur_ty = *pointee,
                _ => return false,
            },
            ProjKey::Field { ty, .. } => cur_ty = ty,
            ProjKey::ConstIndex {
                offset,
                from_end: false,
            } => match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Array { element, length }) if offset < *length => {
                    cur_ty = *element;
                }
                _ => return false,
            },
            ProjKey::ConstIndex { from_end: true, .. }
            | ProjKey::Index(_)
            | ProjKey::Subslice { .. }
            | ProjKey::Downcast { .. } => return false,
        }
    }
    true
}

fn op_may_trap_or_diverge(
    op: &Op,
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
) -> bool {
    let fx = op.kind.effects();
    match &op.kind {
        // Speculation-unsafe ops even when non-unwinding in base `OpEffects`:
        // `Repeat` may OOM/RangeError on huge counts; `Deref`/`StoreThrough` may touch a
        // dangling/OOB pointer on an unexecuted path.
        OpKind::Repeat { .. } | OpKind::Deref(_) | OpKind::StoreThrough { .. } => true,
        OpKind::VtableEq { fat, .. } => !matches!(
            peeled_desc(table, func.values[*fat].ty).map(|d| &d.kind),
            Some(TypeKind::Reference { .. })
        ),
        OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
            let has_indexing = path.iter().any(|step| {
                matches!(
                    step,
                    Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }
                )
            });
            has_indexing && !borrow_path_is_statically_inbounds(func, table, *root, path, true)
        }
        OpKind::Unary { op: un, .. } => {
            !matches!(un, UnaryOp::Not | UnaryOp::Neg | UnaryOp::PtrMetadata)
        }
        OpKind::Binary { op: bin, ty, .. } => match bin {
            BinaryOp::Div | BinaryOp::Rem => !matches!(
                peeled_desc(table, *ty).map(|d| &d.kind),
                Some(TypeKind::Float(_))
            ),
            BinaryOp::Offset
            | BinaryOp::AddUnchecked
            | BinaryOp::SubUnchecked
            | BinaryOp::MulUnchecked
            | BinaryOp::ShlUnchecked
            | BinaryOp::ShrUnchecked => true,
            _ => false,
        },
        OpKind::Cast { kind, from, to, .. } => {
            !fx.is_pure() && !is_pure_str_to_bytes_cast(table, *kind, *from, *to)
        }
        OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } => match semantic {
            CallSemantic::Standard(std_op) => {
                if matches!(
                    std_op,
                    StandardOperation::StrLen | StandardOperation::StrIsAscii
                ) || std_op.is_type_id_cmp()
                    || is_readonly_native_container_op(*std_op)
                {
                    return false;
                }
                !semantic_ops::call_effect_mask(*std_op, Some(table), func, op.result, args)
                    .is_some_and(|m| {
                        !m.contains(EffectMask::MAY_THROW)
                            && !m.contains(EffectMask::DIVERGES)
                            && !m.writes_heap()
                    })
            }
            CallSemantic::Ordinary | CallSemantic::RawParts => match callee {
                RCallee::Nop => false,
                RCallee::Direct { link_name, .. } => !interns
                    .zip(effects)
                    .and_then(|(i, e)| e.callee(i, *link_name))
                    .is_some_and(|s| s.purity <= Purity::Read && !s.may_unwind && !s.may_abort),
                _ => true,
            },
            CallSemantic::Host(_) => !interns.is_some_and(|i| {
                classify_pure_js_string_op(func, table, i, semantic, args, op.result).is_some()
            }),
            CallSemantic::GlobalAllocator => true,
        },
        OpKind::Intrinsic { .. } => !op.result.is_some_and(|res| {
            super::slice_forward::slice_view_parts(table, interns, &op.kind, func.values[res].ty)
                .is_some()
        }),
        // `Assert`, `NativeMap`, `Drop`, `Host`, pure/value/cell/spill ops, and any future
        // `OpKind`: fail closed whenever `OpEffects` reports unwinding, aborting, or unrefined
        // call/host effects.
        _ => fx.may_panic_or_abort() || fx.needs_context_refinement(),
    }
}

fn is_primitive_const(op: &Op) -> bool {
    matches!(
        op.kind,
        OpKind::Const(ConstTree::Unit | ConstTree::Scalar { .. })
    )
}

fn operands_invariant_or_single_helper(
    ctx: &LoopHoistCtx<'_>,
    op: &Op,
    pending_helpers: &mut Vec<(RBlockId, usize, ValueId)>,
) -> bool {
    let LoopHoistCtx {
        func,
        table,
        def_block,
        defs,
        use_counts,
        val_flags,
        moved_vals,
        loop_blocks,
        loop_fx,
        hoisted_sites,
        ..
    } = *ctx;
    // A single-use immutable `BorrowView` (e.g. a `PointerForm::Slot` field borrow) whose sole
    // consumer is `Deref(ptr)` or a single-arg shared-ref `StdReadOp` call (`RcDeref`,
    // `NativeRcDeref`, `VecLen`, `NativeVecAsSlice`, etc.) can hoist right before its consumer
    // into the preheader so `fuse.rs` folds both with zero `{$b, $o}` slot allocation.
    let single_borrow_ptr = match &op.kind {
        OpKind::Deref(ptr) => Some(*ptr),
        OpKind::Call {
            semantic: CallSemantic::Standard(std_op),
            args,
            ..
        } if args.len() == 1
            && StdReadOp::from_standard(*std_op).is_some_and(StdReadOp::is_shared_ref_read) =>
        {
            Some(args[0])
        }
        OpKind::NativeRc(rc) => match rc.action {
            mires_jir_ssa::repr::NativeRcAction::Deref { recv } => Some(recv),
            _ => None,
        },
        OpKind::NativeVec(nv) => {
            use mires_jir_ssa::repr::NativeVecAction as A;
            match nv.action {
                A::Len { vec }
                | A::IsEmpty { vec }
                | A::Capacity { vec }
                | A::AsPtr { vec }
                | A::AsSlice { vec } => Some(vec),
                _ => None,
            }
        }
        OpKind::SoaVec(soa) => {
            use mires_jir_ssa::repr::SoaVecAction as A;
            match soa.action {
                A::Capacity { vec } | A::AsPtr { vec } | A::AsSlice { vec } => Some(vec),
                _ => None,
            }
        }
        _ => None,
    };
    if let Some(ptr) = single_borrow_ptr {
        if let Some(bb) = def_block[ptr] {
            if loop_blocks.contains(&bb) {
                if use_counts[ptr] != 1 || (val_flags[ptr] & FLAG_MUTATED) != 0 || moved_vals[ptr] {
                    return false;
                }
                let Some((b_bb, b_idx_u32)) = defs[ptr] else {
                    return false;
                };
                let b_idx = b_idx_u32 as usize;
                if hoisted_sites.contains(&(b_bb, b_idx)) {
                    return false;
                }
                let Some(b_op) = func.blocks[b_bb].plain_ops.get(b_idx) else {
                    return false;
                };
                let OpKind::BorrowView {
                    root,
                    path,
                    mutable: false,
                } = &b_op.kind
                else {
                    return false;
                };
                let ptr_def = func.values[ptr];
                if ptr_def.carrier != Carrier::Baseline
                    || table.is_zst(ptr_def.ty)
                    || path.is_empty()
                    || !borrow_path_is_statically_inbounds(func, table, *root, path, false)
                {
                    return false;
                }
                let root_invariant = match root {
                    Root::Value(r) => {
                        def_block[*r].is_none_or(|rb| {
                            !loop_blocks.contains(&rb) && ctx.cfg.doms.dominates(rb, ctx.dom_anchor)
                        }) && !loop_fx.mutated_values.contains(r)
                    }
                    Root::Cell(c) => {
                        let mut path_keys: Vec<ProjKey> =
                            path.iter().copied().map(proj_key).collect();
                        normalize_place_path(func, table, PlaceRoot::Cell(*c), &mut path_keys);
                        let allow_deeper =
                            table.pointer_form(ptr_def.ty) == Some(PointerForm::Thin);
                        loop_fx.cell_place_readable(func, table, *c, &path_keys, allow_deeper)
                    }
                };
                if !root_invariant {
                    return false;
                }
                pending_helpers.push((b_bb, b_idx, ptr));
                return true;
            }
        }
    }
    // A single-use `Deref(ptr)` inside `loop_blocks` consumed solely by `Field` or `Discriminant`
    // can hoist right before that projection when `ptr` is loop-invariant.
    if let OpKind::Field { base, .. } | OpKind::Discriminant(base) = op.kind {
        if let Some(bb) = def_block[base] {
            if loop_blocks.contains(&bb) {
                if use_counts[base] != 1
                    || (val_flags[base] & (FLAG_EXCLUDED | FLAG_MUTATED | FLAG_WRITTEN)) != 0
                    || moved_vals[base]
                    || func.values[base].carrier != Carrier::Baseline
                {
                    return false;
                }
                let Some((d_bb, d_idx_u32)) = defs[base] else {
                    return false;
                };
                let d_idx = d_idx_u32 as usize;
                if hoisted_sites.contains(&(d_bb, d_idx)) {
                    return false;
                }
                let Some(d_op) = func.blocks[d_bb].plain_ops.get(d_idx) else {
                    return false;
                };
                let OpKind::Deref(ptr) = d_op.kind else {
                    return false;
                };
                if def_block[ptr].is_some_and(|pb| {
                    loop_blocks.contains(&pb) || !ctx.cfg.doms.dominates(pb, ctx.dom_anchor)
                }) || loop_fx.mutated_values.contains(&ptr)
                {
                    return false;
                }
                pending_helpers.push((d_bb, d_idx, base));
                return true;
            }
        }
    }

    let mut ok = true;
    op.kind.for_each_use(|v| {
        if !ok {
            return;
        }
        let Some(bb) = def_block[v] else {
            return;
        };
        if !loop_blocks.contains(&bb) {
            if !ctx.cfg.doms.dominates(bb, ctx.dom_anchor) {
                ok = false;
            }
            return;
        }
        // A single-use primitive `Const` inside `loop_blocks` can hoist right before its consumer
        // without introducing extra JS locals (fuse.rs inlines it directly inside the preheader).
        if use_counts[v] == 1 {
            if let Some((c_bb, c_idx_u32)) = defs[v] {
                let c_idx = c_idx_u32 as usize;
                if let Some(c_op) = func.blocks[c_bb].plain_ops.get(c_idx) {
                    if is_primitive_const(c_op)
                        && !hoisted_sites.contains(&(c_bb, c_idx))
                        && !pending_helpers
                            .iter()
                            .any(|&(b, i, _)| b == c_bb && i == c_idx)
                    {
                        pending_helpers.push((c_bb, c_idx, v));
                        return;
                    }
                }
            }
        }
        ok = false;
    });
    ok
}

fn can_hoist_op(ctx: &LoopHoistCtx<'_>, op: &Op, res: ValueId, is_guaranteed_exec: bool) -> bool {
    let LoopHoistCtx {
        func,
        table,
        interns,
        cfg,
        defs,
        val_flags,
        loop_fx,
        dom_anchor,
        ..
    } = *ctx;
    let res_def = func.values[res];
    match &op.kind {
        OpKind::Copy(v) => {
            is_move_to_copy_safe(table, res_def)
                && !loop_fx.mutated_values.contains(v)
                && ((val_flags[*v] & FLAG_WRITTEN) == 0 || loop_fx.is_memory_clean())
        }
        OpKind::Unary { op: un, v, .. } => {
            if !is_cse_result_ty(table, res_def) {
                return false;
            }
            match un {
                UnaryOp::Not | UnaryOp::Neg => true,
                UnaryOp::PtrMetadata => {
                    is_guaranteed_exec
                        || (matches!(
                            peeled_desc(table, func.values[*v].ty).map(|d| &d.kind),
                            Some(TypeKind::Reference { .. })
                        ) && value_slot_is_non_null_ref(
                            func,
                            cfg,
                            defs,
                            ctx.entry_params,
                            dom_anchor,
                            *v,
                            &[],
                            0,
                        ))
                }
            }
        }

        OpKind::Binary { op: bin, l, ty, .. } => {
            if !is_cse_result_ty(table, res_def) {
                return false;
            }
            match bin {
                BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::BitXor
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::Shl
                | BinaryOp::Shr
                | BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Cmp => true,
                BinaryOp::Div | BinaryOp::Rem => matches!(
                    peeled_desc(table, *ty).map(|d| &d.kind),
                    Some(TypeKind::Float(_))
                ),
                BinaryOp::AddUnchecked
                | BinaryOp::SubUnchecked
                | BinaryOp::MulUnchecked
                | BinaryOp::ShlUnchecked
                | BinaryOp::ShrUnchecked => is_guaranteed_exec,
                BinaryOp::Offset => is_guaranteed_exec && !loop_fx.mutated_values.contains(l),
                BinaryOp::AddWithOverflow
                | BinaryOp::SubWithOverflow
                | BinaryOp::MulWithOverflow => false,
            }
        }

        OpKind::Cast { v, kind, from, to } => {
            if !is_cse_result_ty(table, res_def) {
                return false;
            }
            match kind {
                CastKind::IntToInt
                | CastKind::FloatToFloat
                | CastKind::IntToFloat
                | CastKind::Subtype => true,
                CastKind::FloatToInt => is_guaranteed_exec,
                CastKind::Transmute | CastKind::PtrToPtr
                    if is_pure_str_to_bytes_cast(table, *kind, *from, *to) =>
                {
                    is_guaranteed_exec
                        || value_slot_is_non_null_ref(
                            func,
                            cfg,
                            defs,
                            ctx.entry_params,
                            dom_anchor,
                            *v,
                            &[],
                            0,
                        )
                }
                CastKind::Transmute if is_pure_int_transmute(table, *kind, *from, *to) => true,
                _ => false,
            }
        }

        OpKind::SliceView { ptr, .. } => {
            res_def.carrier == Carrier::Baseline
                && is_cse_result_ty(table, res_def)
                && !matches!(
                    peeled_desc(table, res_def.ty).map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: true, .. })
                )
                && (is_guaranteed_exec
                    || value_slot_is_non_null_ref(
                        func,
                        cfg,
                        defs,
                        ctx.entry_params,
                        dom_anchor,
                        *ptr,
                        &[],
                        0,
                    ))
        }

        OpKind::Intrinsic { .. }
            if super::slice_forward::slice_view_parts(table, interns, &op.kind, res_def.ty)
                .is_some() =>
        {
            let Some((ptr, _)) =
                super::slice_forward::slice_view_parts(table, interns, &op.kind, res_def.ty)
            else {
                return false;
            };
            res_def.carrier == Carrier::Baseline
                && is_cse_result_ty(table, res_def)
                && !matches!(
                    peeled_desc(table, res_def.ty).map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: true, .. })
                )
                && (is_guaranteed_exec
                    || value_slot_is_non_null_ref(
                        func,
                        cfg,
                        defs,
                        ctx.entry_params,
                        dom_anchor,
                        ptr,
                        &[],
                        0,
                    ))
        }

        OpKind::VtableEq { fat, .. } => {
            is_cse_result_ty(table, res_def)
                && !loop_fx.mutated_values.contains(fat)
                && (is_guaranteed_exec
                    || (matches!(
                        peeled_desc(table, func.values[*fat].ty).map(|d| &d.kind),
                        Some(TypeKind::Reference { .. })
                    ) && value_slot_is_non_null_ref(
                        func,
                        cfg,
                        defs,
                        ctx.entry_params,
                        dom_anchor,
                        *fat,
                        &[],
                        0,
                    )))
        }

        OpKind::Field {
            base,
            variant,
            field,
        } => can_hoist_field(ctx, res, *base, *variant, *field, is_guaranteed_exec),

        OpKind::Discriminant(base) => can_hoist_discriminant(ctx, res, *base, is_guaranteed_exec),

        OpKind::BorrowView {
            root,
            path,
            mutable,
        } => can_hoist_borrow_view(ctx, res, *root, path, *mutable, is_guaranteed_exec),

        OpKind::Deref(ptr) => can_hoist_deref(ctx, res, *ptr, is_guaranteed_exec),

        OpKind::CellLoad(cell) => {
            if !is_cse_result_ty(table, res_def) || loop_fx.written_cells.contains_key(cell) {
                return false;
            }
            if !place_readable_across_loop(
                func,
                table,
                interns,
                defs,
                val_flags,
                ctx.field_effects,
                loop_fx,
                PlaceRoot::Cell(*cell),
                &[],
                false,
                None,
            ) {
                return false;
            }
            is_guaranteed_exec || cell_initialized_before(func, cfg, *cell, dom_anchor)
        }

        OpKind::NativeMap(m) => {
            use mires_jir_ssa::repr::NativeMapAction as A;
            match &m.action {
                A::SlotIsHit { .. } => is_cse_result_ty(table, res_def),
                A::Len { .. } | A::IsEmpty { .. } | A::Has { .. } => {
                    is_cse_result_ty(table, res_def) && loop_fx.is_memory_clean()
                }
                A::Probe { .. } | A::Tier1Field { .. } => {
                    res_def.carrier == Carrier::NativeMap && loop_fx.is_memory_clean()
                }
                A::SlotReadVal { .. } => {
                    is_guaranteed_exec
                        && is_cse_result_ty(table, res_def)
                        && loop_fx.is_memory_clean()
                }
                _ => false,
            }
        }
        OpKind::NativeRc(rc) => can_hoist_native_rc(ctx, op, rc, res, is_guaranteed_exec),
        OpKind::NativeVec(nv) => can_hoist_native_vec(ctx, op, nv, res, is_guaranteed_exec),
        OpKind::SoaVec(soa) => can_hoist_soa_vec(ctx, op, soa, res, is_guaranteed_exec),
        OpKind::Call { .. } => can_hoist_call(ctx, op, res, is_guaranteed_exec),

        _ => false,
    }
}

enum FieldDerefOrigin {
    /// Peeled `0..=8` `OpKind::Field` hops back to a safe `OpKind::Deref(ptr)` place `(rr, rp)`.
    SafeDeref(PlaceRoot, Vec<ProjKey>),
    /// Peeled `0..=8` `OpKind::Field` hops back to an `OpKind::CellLoad(cell)` place.
    CellLoad(PlaceRoot, Vec<ProjKey>),
    /// Hit an unresolvable `OpKind::Deref(ptr)` or exceeded the hop limit (fail closed).
    Opaque,
    /// Reached a non-`Deref`, non-`CellLoad` root value (e.g. entry param, `Aggregate`, `Call`).
    ValueRoot(ValueId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IndirectTrackKind {
    /// Indirect object/container value (`Vec`, `HashMap`, struct).
    Value,
    /// Immutable borrow/slice/pointer view derived from the tracked indirect value.
    ReadOnlyRef,
}

enum IndirectUseOutcome {
    ReadOnlyLeaf,
    Track(ValueId, IndirectTrackKind),
    Reject,
}

fn borrow_path_uses_val(path: &[Proj], v: ValueId) -> bool {
    path.iter()
        .any(|step| matches!(step, Proj::Index(idx) if *idx == v))
}

fn is_non_capturing_scalar_ret(table: &TypeTable, func: &Func, result: Option<ValueId>) -> bool {
    result.is_none_or(|r| {
        let def = func.values[r];
        table.is_zst(def.ty)
            || (is_cse_result_ty(table, def)
                && !matches!(
                    peeled_desc(table, def.ty).map(|d| &d.kind),
                    Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                ))
    })
}

fn audit_readonly_indirect_call(
    ctx: &LoopHoistCtx<'_>,
    op: &Op,
    cur: ValueId,
    callee: &RCallee,
    semantic: &CallSemantic,
    args: &[ValueId],
) -> IndirectUseOutcome {
    let LoopHoistCtx {
        func,
        table,
        interns,
        effects,
        ..
    } = *ctx;
    match semantic {
        CallSemantic::Standard(std_op) if args.len() == 1 && args[0] == cur => match std_op {
            StandardOperation::VecLen
            | StandardOperation::VecIsEmpty
            | StandardOperation::VecCapacity
            | StandardOperation::NativeVecCapacity
            | StandardOperation::StringLen
            | StandardOperation::NativeStrLen
            | StandardOperation::StringCapacity
            | StandardOperation::NativeStrCapacity
            | StandardOperation::StrLen
            | StandardOperation::StrIsAscii
            | StandardOperation::BTreeMapLen
            | StandardOperation::BTreeMapIsEmpty => IndirectUseOutcome::ReadOnlyLeaf,
            StandardOperation::VecAsSlice
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::StringAsStr
            | StandardOperation::NativeStrAsStr
            | StandardOperation::RcDeref
            | StandardOperation::NativeRcDeref => match op.result {
                Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
                None => IndirectUseOutcome::ReadOnlyLeaf,
            },
            _ => IndirectUseOutcome::Reject,
        },
        CallSemantic::Ordinary | CallSemantic::RawParts => match callee {
            RCallee::Nop => IndirectUseOutcome::ReadOnlyLeaf,
            RCallee::Direct { link_name, .. }
                if interns
                    .zip(effects)
                    .and_then(|(i, e)| e.callee(i, *link_name))
                    .is_some_and(|s| s.purity <= Purity::Read)
                    && is_non_capturing_scalar_ret(table, func, op.result) =>
            {
                IndirectUseOutcome::ReadOnlyLeaf
            }
            _ => IndirectUseOutcome::Reject,
        },
        CallSemantic::Host(_)
            if interns.is_some_and(|i| {
                classify_pure_js_string_op(func, table, i, semantic, args, op.result).is_some()
            }) && is_non_capturing_scalar_ret(table, func, op.result) =>
        {
            IndirectUseOutcome::ReadOnlyLeaf
        }
        _ => IndirectUseOutcome::Reject,
    }
}

/// Audits a single op using `cur` (tracked as `kind`) for read-only non-escaping indirect hoisting.
fn audit_readonly_indirect_op(
    ctx: &LoopHoistCtx<'_>,
    op: &Op,
    cur: ValueId,
    kind: IndirectTrackKind,
) -> IndirectUseOutcome {
    let LoopHoistCtx {
        func,
        table,
        interns,
        ..
    } = *ctx;
    match &op.kind {
        OpKind::Field { base, .. } if *base == cur => {
            let Some(res) = op.result else {
                return IndirectUseOutcome::ReadOnlyLeaf;
            };
            let rdef = func.values[res];
            if is_cse_result_ty(table, rdef) || table.is_zst(rdef.ty) {
                IndirectUseOutcome::ReadOnlyLeaf
            } else {
                IndirectUseOutcome::Track(res, IndirectTrackKind::Value)
            }
        }
        OpKind::Discriminant(base) if *base == cur => IndirectUseOutcome::ReadOnlyLeaf,
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => IndirectUseOutcome::ReadOnlyLeaf,
        OpKind::BorrowView {
            root: Root::Value(r),
            path,
            mutable: false,
        } if *r == cur && !borrow_path_uses_val(path, cur) => match op.result {
            Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
            None => IndirectUseOutcome::ReadOnlyLeaf,
        },
        OpKind::Copy(src) if *src == cur => match op.result {
            Some(res) => IndirectUseOutcome::Track(res, kind),
            None => IndirectUseOutcome::ReadOnlyLeaf,
        },
        OpKind::Move(src) if *src == cur && kind == IndirectTrackKind::ReadOnlyRef => {
            match op.result {
                Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
                None => IndirectUseOutcome::ReadOnlyLeaf,
            }
        }
        OpKind::Deref(ptr) if *ptr == cur && kind == IndirectTrackKind::ReadOnlyRef => {
            let Some(res) = op.result else {
                return IndirectUseOutcome::ReadOnlyLeaf;
            };
            let rdef = func.values[res];
            if is_cse_result_ty(table, rdef) || table.is_zst(rdef.ty) {
                IndirectUseOutcome::ReadOnlyLeaf
            } else {
                IndirectUseOutcome::Track(res, IndirectTrackKind::Value)
            }
        }
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v,
            ..
        } if *v == cur && kind == IndirectTrackKind::ReadOnlyRef => {
            IndirectUseOutcome::ReadOnlyLeaf
        }
        OpKind::VtableEq { fat, .. } if *fat == cur && kind == IndirectTrackKind::ReadOnlyRef => {
            IndirectUseOutcome::ReadOnlyLeaf
        }
        OpKind::NativeVec(nv) => {
            use mires_jir_ssa::repr::NativeVecAction as A;
            match nv.action {
                A::Len { vec } | A::IsEmpty { vec } | A::Capacity { vec } if vec == cur => {
                    IndirectUseOutcome::ReadOnlyLeaf
                }
                A::AsPtr { vec } | A::AsSlice { vec } if vec == cur => match op.result {
                    Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
                    None => IndirectUseOutcome::ReadOnlyLeaf,
                },
                _ => IndirectUseOutcome::Reject,
            }
        }
        OpKind::SoaVec(soa) => {
            use mires_jir_ssa::repr::SoaVecAction as A;
            match soa.action {
                A::Capacity { vec } if vec == cur => IndirectUseOutcome::ReadOnlyLeaf,
                A::AsPtr { vec } | A::AsSlice { vec } if vec == cur => match op.result {
                    Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
                    None => IndirectUseOutcome::ReadOnlyLeaf,
                },
                A::SliceGetUnchecked { slice, index } if slice == cur && index != cur => {
                    match op.result {
                        Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
                        None => IndirectUseOutcome::ReadOnlyLeaf,
                    }
                }
                _ => IndirectUseOutcome::Reject,
            }
        }
        OpKind::NativeMap(nm) => {
            use mires_jir_ssa::repr::NativeMapAction as A;
            match &nm.action {
                A::Len { map } | A::IsEmpty { map } if *map == cur => {
                    IndirectUseOutcome::ReadOnlyLeaf
                }
                A::Has { .. } | A::SlotIsHit { .. } => IndirectUseOutcome::ReadOnlyLeaf,
                A::Probe { .. } | A::Tier1Field { .. } => match op.result {
                    Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
                    None => IndirectUseOutcome::ReadOnlyLeaf,
                },
                A::SlotReadVal { map, slot } if *map == cur || *slot == cur => {
                    let Some(res) = op.result else {
                        return IndirectUseOutcome::ReadOnlyLeaf;
                    };
                    let rdef = func.values[res];
                    if is_cse_result_ty(table, rdef) || table.is_zst(rdef.ty) {
                        IndirectUseOutcome::ReadOnlyLeaf
                    } else {
                        IndirectUseOutcome::Track(res, IndirectTrackKind::Value)
                    }
                }
                A::SlotReadRef {
                    map,
                    slot,
                    mutable: false,
                } if *map == cur || *slot == cur => match op.result {
                    Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
                    None => IndirectUseOutcome::ReadOnlyLeaf,
                },
                _ => IndirectUseOutcome::Reject,
            }
        }
        OpKind::NativeRc(rc) => {
            use mires_jir_ssa::repr::NativeRcAction as A;
            match &rc.action {
                A::Deref { recv } if *recv == cur => match op.result {
                    Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
                    None => IndirectUseOutcome::ReadOnlyLeaf,
                },
                A::StrongCount { recv } | A::WeakCount { recv } | A::IsUnique { recv }
                    if *recv == cur =>
                {
                    IndirectUseOutcome::ReadOnlyLeaf
                }
                A::PtrEq { .. } | A::WeakPtrEq { .. } => IndirectUseOutcome::ReadOnlyLeaf,
                _ => IndirectUseOutcome::Reject,
            }
        }
        OpKind::Cast {
            kind: cast_kind,
            v,
            from,
            to,
        } if *v == cur
            && kind == IndirectTrackKind::ReadOnlyRef
            && (matches!(cast_kind, CastKind::Subtype | CastKind::PointerCoercion)
                || is_pure_str_to_bytes_cast(table, *cast_kind, *from, *to))
            && matches!(
                peeled_desc(table, *to).map(|d| &d.kind),
                Some(TypeKind::Reference { mutable: false, .. })
            ) =>
        {
            match op.result {
                Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
                None => IndirectUseOutcome::ReadOnlyLeaf,
            }
        }
        OpKind::SliceView { ptr, len }
            if *ptr == cur
                && *len != cur
                && kind == IndirectTrackKind::ReadOnlyRef
                && op.result.is_some_and(|r| {
                    matches!(
                        peeled_desc(table, func.values[r].ty).map(|d| &d.kind),
                        Some(TypeKind::Reference { mutable: false, .. })
                    )
                }) =>
        {
            match op.result {
                Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
                None => IndirectUseOutcome::ReadOnlyLeaf,
            }
        }
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            r,
            ..
        } if *l == cur && *r != cur && kind == IndirectTrackKind::ReadOnlyRef => match op.result {
            Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
            None => IndirectUseOutcome::ReadOnlyLeaf,
        },
        OpKind::Intrinsic { .. }
            if kind == IndirectTrackKind::ReadOnlyRef
                && op.result.is_some_and(|r| {
                    super::slice_forward::slice_view_parts(
                        table,
                        interns,
                        &op.kind,
                        func.values[r].ty,
                    )
                    .is_some()
                        && matches!(
                            peeled_desc(table, func.values[r].ty).map(|d| &d.kind),
                            Some(TypeKind::Reference { mutable: false, .. })
                        )
                }) =>
        {
            match op.result {
                Some(res) => IndirectUseOutcome::Track(res, IndirectTrackKind::ReadOnlyRef),
                None => IndirectUseOutcome::ReadOnlyLeaf,
            }
        }
        OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } => audit_readonly_indirect_call(ctx, op, cur, callee, semantic, args),
        _ => IndirectUseOutcome::Reject,
    }
}

/// Returns `true` iff `val` is a non-ZST, non-union indirect `Carrier::Baseline` value whose
/// uses (and every transitive immutable borrow/projection/copy derived from it) are strictly
/// read-only and non-escaping: zero `SetField`/`SetDiscriminant`/mutable borrow/`RawView`/
/// non-trivial `Drop`/`Move`, and every non-projection consumer is a verified read-only container
/// query, immutable `BorrowView`, or non-capturing `Purity::Read` call.
fn is_readonly_indirect_val(ctx: &LoopHoistCtx<'_>, val: ValueId) -> bool {
    let val_def = ctx.func.values[val];
    let flags = ctx.val_flags[val];
    if val_def.carrier != Carrier::Baseline
        || !ctx.table.is_indirect(val_def.ty)
        || ctx.table.is_zst(val_def.ty)
        || ctx.table.crosses_transparent_union(val_def.ty)
        || (flags & (FLAG_WRITTEN | FLAG_MOVED)) != 0
    {
        return false;
    }
    if (flags & (FLAG_EXCLUDED | FLAG_MUTATED | FLAG_NON_PROJ_USE)) == 0 {
        return true;
    }
    const MAX_AUDIT_VALS: usize = 32;
    let use_idx = ctx
        .use_index
        .get_or_init(|| IndirectUseIndex::build(ctx.func));
    let mut visited: BTreeSet<ValueId> = BTreeSet::from([val]);
    let mut work: Vec<(ValueId, IndirectTrackKind)> = vec![(val, IndirectTrackKind::Value)];
    while let Some((cur, kind)) = work.pop() {
        let cur_flags = ctx.val_flags[cur];
        if (cur_flags & FLAG_WRITTEN) != 0 {
            return false;
        }
        if kind == IndirectTrackKind::Value && (cur_flags & FLAG_MOVED) != 0 {
            return false;
        }
        for &loc in &use_idx.uses[cur] {
            let op = match loc {
                IndirectUseLoc::PlainOp { bb, idx } => &ctx.func.blocks[bb].plain_ops[idx as usize],
                IndirectUseLoc::InvokeOp { bb } => {
                    let Some(inv) = ctx.func.blocks[bb].invoke_op() else {
                        return false;
                    };
                    inv.as_op()
                }
                IndirectUseLoc::Terminator => return false,
            };
            match audit_readonly_indirect_op(ctx, op, cur, kind) {
                IndirectUseOutcome::ReadOnlyLeaf => {}
                IndirectUseOutcome::Track(next_v, next_kind) => {
                    if visited.insert(next_v) {
                        if visited.len() > MAX_AUDIT_VALS {
                            return false;
                        }
                        work.push((next_v, next_kind));
                    }
                }
                IndirectUseOutcome::Reject => return false,
            }
        }
    }
    true
}

/// Peels up to 8 `OpKind::Field` hops from `base` to determine whether `base` aliases memory
/// behind an `OpKind::Deref(ptr)` or `OpKind::CellLoad(cell)` (so multi-hop chains like
/// `Deref(schema) -> Field(states) -> Field(buf) -> Field(ptr)` inherit full place readability
/// and `Freeze` proofs across opaque calls).
fn resolve_field_deref_origin(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    base: ValueId,
) -> FieldDerefOrigin {
    resolve_field_deref_origin_depth(func, table, defs, base, 0)
}

fn resolve_field_deref_origin_depth(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    base: ValueId,
    depth: u8,
) -> FieldDerefOrigin {
    if depth >= 4 {
        return FieldDerefOrigin::Opaque;
    }
    let mut hops: Vec<(Option<u32>, u32, TypeId)> = Vec::new();
    let mut cur = base;
    for _ in 0..8 {
        match def_kind(func, defs, cur) {
            Some(OpKind::Field {
                base: next,
                variant,
                field,
            }) => {
                hops.push((*variant, *field, func.values[cur].ty));
                cur = *next;
            }
            Some(OpKind::Move(next)) => {
                cur = *next;
            }
            Some(OpKind::Copy(next)) => {
                if table.is_indirect(func.values[cur].ty) {
                    return FieldDerefOrigin::Opaque;
                }
                cur = *next;
            }
            Some(OpKind::Deref(ptr)) => {
                let Some((rr, mut rp)) =
                    resolve_safe_deref_place_depth(func, table, defs, *ptr, depth + 1)
                else {
                    return FieldDerefOrigin::Opaque;
                };
                for (variant, field, ty) in hops.into_iter().rev() {
                    if let Some(v) = variant {
                        rp.push(ProjKey::Downcast { variant: v });
                    }
                    rp.push(ProjKey::Field { field, ty });
                }
                return FieldDerefOrigin::SafeDeref(rr, rp);
            }
            Some(OpKind::CellLoad(cell)) => {
                let mut rp = Vec::with_capacity(hops.len() * 2);
                for (variant, field, ty) in hops.into_iter().rev() {
                    if let Some(v) = variant {
                        rp.push(ProjKey::Downcast { variant: v });
                    }
                    rp.push(ProjKey::Field { field, ty });
                }
                return FieldDerefOrigin::CellLoad(PlaceRoot::Cell(*cell), rp);
            }
            _ => return FieldDerefOrigin::ValueRoot(cur),
        }
    }
    FieldDerefOrigin::Opaque
}

fn can_hoist_field(
    ctx: &LoopHoistCtx<'_>,
    res: ValueId,
    base: ValueId,
    variant: Option<u32>,
    field: u32,
    is_guaranteed_exec: bool,
) -> bool {
    let LoopHoistCtx {
        func,
        table,
        interns,
        cfg,
        defs,
        def_block,
        val_flags,
        field_effects,
        entry_params,
        func_has_drop,
        loop_blocks,
        loop_fx,
        dom_anchor,
        ..
    } = *ctx;
    let res_def = func.values[res];
    let is_scalar = is_cse_result_ty(table, res_def);
    let is_indirect_proj = !is_scalar && variant.is_none() && is_readonly_indirect_val(ctx, res);
    if (!is_scalar && !is_indirect_proj) || loop_fx.mutated_values.contains(&base) {
        return false;
    }
    let base_ty = func.values[base].ty;
    if table.crosses_transparent_union(base_ty) {
        return false;
    }
    let base_in_loop = def_block[base].is_some_and(|bb| loop_blocks.contains(&bb));
    let is_safe_niche_typeof_downcast = variant.is_some_and(|var_idx| {
        !base_in_loop
            && is_scalar
            && !table.is_indirect(res_def.ty)
            && matches!(
                table.enum_repr(res_def.ty),
                Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(_)))
            )
            && matches!(
                table.enum_repr(base_ty),
                Some(EnumRepr::Specialized(
                    SpecializedEnumRepr::NullNiche { some_variant, .. }
                )) if some_variant.0 == var_idx
            )
            || variant.is_some_and(|var_idx| {
                !base_in_loop
                    && is_scalar
                    && !table.is_indirect(res_def.ty)
                    && matches!(
                        table.enum_repr(res_def.ty),
                        Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(_)))
                    )
                    && matches!(
                        table.enum_repr(base_ty),
                        Some(EnumRepr::Specialized(
                            SpecializedEnumRepr::SentinelNiche {
                                some_variant,
                                some_field,
                                ..
                            }
                        )) if some_variant.0 == var_idx && some_field.0 == field
                    )
            })
    });
    match resolve_field_deref_origin(func, table, defs, base) {
        FieldDerefOrigin::Opaque => {
            if base_in_loop
                || is_indirect_proj
                || (!loop_fx.is_memory_clean() && table.is_indirect(base_ty))
            {
                return false;
            }
        }
        FieldDerefOrigin::SafeDeref(rr, mut rp) => {
            if base_in_loop
                || is_indirect_proj
                || (!loop_fx.is_memory_clean() && table.is_indirect(base_ty))
            {
                if let Some(v) = variant {
                    rp.push(ProjKey::Downcast { variant: v });
                }
                rp.push(ProjKey::Field {
                    field,
                    ty: res_def.ty,
                });
                normalize_place_path(func, table, rr, &mut rp);
                if !is_safe_ref_place(func, table, rr, &rp)
                    && !is_safe_soa_elem_place(func, table, defs, rr, &rp)
                {
                    return false;
                }
                if !loop_fx.is_memory_clean()
                    && !place_readable_across_loop(
                        func,
                        table,
                        interns,
                        defs,
                        val_flags,
                        field_effects,
                        loop_fx,
                        rr,
                        &rp,
                        false,
                        Some(res_def.ty),
                    )
                    && !mut_param_field_unwritten_in_loop(ctx, rr, &rp, is_indirect_proj)
                {
                    return false;
                }
                if variant.is_some() && !is_guaranteed_exec && !is_safe_niche_typeof_downcast {
                    return false;
                }
                if base_in_loop && !is_guaranteed_exec {
                    if let PlaceRoot::Cell(cell) = rr {
                        return cell_field_place_initialized_before(
                            func, table, cfg, cell, &rp, dom_anchor,
                        );
                    }
                    return is_guaranteed_deref_place(
                        func,
                        table,
                        cfg,
                        defs,
                        entry_params,
                        func_has_drop,
                        dom_anchor,
                        rr,
                        &rp,
                    );
                }
                return true;
            }
        }
        FieldDerefOrigin::CellLoad(rr, mut rp) => {
            if is_indirect_proj || (!loop_fx.is_memory_clean() && table.is_indirect(base_ty)) {
                if let Some(v) = variant {
                    rp.push(ProjKey::Downcast { variant: v });
                }
                rp.push(ProjKey::Field {
                    field,
                    ty: res_def.ty,
                });
                normalize_place_path(func, table, rr, &mut rp);
                if !is_safe_ref_place(func, table, rr, &rp)
                    && !is_safe_soa_elem_place(func, table, defs, rr, &rp)
                {
                    return false;
                }
                if !loop_fx.is_memory_clean()
                    && !place_readable_across_loop(
                        func,
                        table,
                        interns,
                        defs,
                        val_flags,
                        field_effects,
                        loop_fx,
                        rr,
                        &rp,
                        false,
                        Some(res_def.ty),
                    )
                {
                    return false;
                }
                return variant.is_none() || is_guaranteed_exec || is_safe_niche_typeof_downcast;
            }
        }
        FieldDerefOrigin::ValueRoot(root_v) => {
            if base_in_loop
                || (val_flags[base] & FLAG_WRITTEN) != 0
                || (val_flags[root_v] & FLAG_WRITTEN) != 0
                || loop_fx.mutated_values.contains(&root_v)
            {
                return false;
            }
            let non_null_root = entry_params.contains(&root_v)
                || matches!(def_kind(func, defs, root_v), Some(OpKind::Aggregate { .. }));
            if !loop_fx.is_memory_clean() && table.is_indirect(base_ty) {
                let imm = variant.is_none()
                    && !is_indirect_proj
                    && field_effects.is_some_and(|fe| fe.is_value_immutable(table, base_ty, field));
                let direct_readable = variant.is_none()
                    && non_null_root
                    && base == root_v
                    && place_readable_across_loop(
                        func,
                        table,
                        interns,
                        defs,
                        val_flags,
                        field_effects,
                        loop_fx,
                        PlaceRoot::Value(root_v),
                        &[ProjKey::Field {
                            field,
                            ty: res_def.ty,
                        }],
                        false,
                        Some(res_def.ty),
                    );
                if !imm && !direct_readable {
                    return false;
                }
            }
            if is_indirect_proj {
                return is_guaranteed_exec || non_null_root;
            }
        }
    }
    if (val_flags[base] & FLAG_WRITTEN) != 0
        && !loop_fx.is_memory_clean()
        && !(variant.is_none()
            && field_effects.is_some_and(|fe| fe.is_value_immutable(table, base_ty, field)))
    {
        return false;
    }
    variant.is_none() || is_guaranteed_exec || is_safe_niche_typeof_downcast
}

fn can_hoist_discriminant(
    ctx: &LoopHoistCtx<'_>,
    res: ValueId,
    base: ValueId,
    is_guaranteed_exec: bool,
) -> bool {
    let LoopHoistCtx {
        func,
        table,
        interns,
        cfg,
        defs,
        def_block,
        val_flags,
        field_effects,
        entry_params,
        func_has_drop,
        loop_blocks,
        loop_fx,
        dom_anchor,
        ..
    } = *ctx;
    let res_def = func.values[res];
    if !is_cse_result_ty(table, res_def) || loop_fx.mutated_values.contains(&base) {
        return false;
    }
    let base_ty = func.values[base].ty;
    if table.crosses_transparent_union(base_ty) {
        return false;
    }
    let base_in_loop = def_block[base].is_some_and(|bb| loop_blocks.contains(&bb));
    match resolve_field_deref_origin(func, table, defs, base) {
        FieldDerefOrigin::Opaque => {
            if base_in_loop || (!loop_fx.is_memory_clean() && table.is_indirect(base_ty)) {
                return false;
            }
        }
        FieldDerefOrigin::SafeDeref(rr, mut rp) => {
            if base_in_loop || (!loop_fx.is_memory_clean() && table.is_indirect(base_ty)) {
                normalize_place_path(func, table, rr, &mut rp);
                if !is_safe_ref_place(func, table, rr, &rp)
                    && !is_safe_soa_elem_place(func, table, defs, rr, &rp)
                {
                    return false;
                }
                if !loop_fx.is_memory_clean()
                    && !place_readable_across_loop(
                        func,
                        table,
                        interns,
                        defs,
                        val_flags,
                        field_effects,
                        loop_fx,
                        rr,
                        &rp,
                        false,
                        Some(base_ty),
                    )
                {
                    return false;
                }
                if base_in_loop && !is_guaranteed_exec {
                    if let PlaceRoot::Cell(cell) = rr {
                        return cell_field_place_initialized_before(
                            func, table, cfg, cell, &rp, dom_anchor,
                        );
                    }
                    return is_guaranteed_deref_place(
                        func,
                        table,
                        cfg,
                        defs,
                        entry_params,
                        func_has_drop,
                        dom_anchor,
                        rr,
                        &rp,
                    );
                }
                return true;
            }
        }
        FieldDerefOrigin::CellLoad(rr, mut rp) => {
            if !loop_fx.is_memory_clean() && table.is_indirect(base_ty) {
                normalize_place_path(func, table, rr, &mut rp);
                if !is_safe_ref_place(func, table, rr, &rp)
                    && !is_safe_soa_elem_place(func, table, defs, rr, &rp)
                {
                    return false;
                }
                return place_readable_across_loop(
                    func,
                    table,
                    interns,
                    defs,
                    val_flags,
                    field_effects,
                    loop_fx,
                    rr,
                    &rp,
                    false,
                    Some(base_ty),
                );
            }
        }
        FieldDerefOrigin::ValueRoot(root_v) => {
            if base_in_loop
                || (val_flags[base] & FLAG_WRITTEN) != 0
                || (val_flags[root_v] & FLAG_WRITTEN) != 0
                || loop_fx.mutated_values.contains(&root_v)
                || (!loop_fx.is_memory_clean() && table.is_indirect(base_ty))
            {
                return false;
            }
        }
    }
    (val_flags[base] & FLAG_WRITTEN) == 0 || loop_fx.is_memory_clean()
}

fn can_hoist_deref(
    ctx: &LoopHoistCtx<'_>,
    res: ValueId,
    ptr: ValueId,
    is_guaranteed_exec: bool,
) -> bool {
    let LoopHoistCtx {
        func,
        table,
        interns,
        cfg,
        defs,
        val_flags,
        field_effects,
        entry_params,
        func_has_drop,
        loop_blocks,
        loop_fx,
        dom_anchor,
        ..
    } = *ctx;
    let res_def = func.values[res];
    let place = resolve_safe_deref_place(func, table, defs, ptr);
    if !is_cse_result_ty(table, res_def) {
        // Read-only non-escaping thin or slot indirect `Deref(ptr)` (e.g. `d = Deref(r)` feeding
        // `Freeze` `Field`/`Discriminant` reads, chained indirect `Freeze` projections, or
        // read-only container queries across clean/disjoint loops).
        if !is_readonly_indirect_val(ctx, res)
            || !matches!(
                table.pointer_form(func.values[ptr].ty),
                Some(PointerForm::Thin | PointerForm::Slot)
            )
        {
            return false;
        }
        let Some((rr, rp)) = place else {
            return false;
        };
        let PlaceRoot::Value(rv) = rr else {
            return false;
        };
        if loop_fx.mutated_values.contains(&rv) {
            return false;
        }
        let has_readable_target = loop_fx.is_memory_clean()
            || place_readable_across_loop(
                func,
                table,
                interns,
                defs,
                val_flags,
                field_effects,
                loop_fx,
                rr,
                &rp,
                true,
                Some(res_def.ty),
            )
            || loop_blocks.iter().any(|&bb| {
                func.blocks[bb].plain_ops.iter().any(|op| {
                    let Some(f_res) = op.result else {
                        return false;
                    };
                    let OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } = op.kind
                    else {
                        return false;
                    };
                    if base != res {
                        return false;
                    }
                    let f_def = func.values[f_res];
                    let f_ty = f_def.ty;
                    if !is_cse_result_ty(table, f_def) && !is_readonly_indirect_val(ctx, f_res) {
                        return false;
                    }
                    let mut f_path = rp.clone();
                    f_path.push(ProjKey::Field { field, ty: f_ty });
                    normalize_place_path(func, table, rr, &mut f_path);
                    is_freeze_shared_read_place(
                        func, table, interns, defs, val_flags, rr, &f_path, f_ty,
                    )
                })
            });
        if !has_readable_target {
            return false;
        }
        return is_guaranteed_exec
            || is_guaranteed_deref_place(
                func,
                table,
                cfg,
                defs,
                entry_params,
                func_has_drop,
                dom_anchor,
                rr,
                &rp,
            );
    }
    if loop_fx.is_memory_clean() {
        if is_guaranteed_exec {
            return true;
        }
        return place.is_some_and(|(rr, rp)| {
            if let PlaceRoot::Cell(cell) = rr {
                return cell_field_place_initialized_before(
                    func, table, cfg, cell, &rp, dom_anchor,
                );
            }
            is_guaranteed_deref_place(
                func,
                table,
                cfg,
                defs,
                entry_params,
                func_has_drop,
                dom_anchor,
                rr,
                &rp,
            )
        });
    }
    let Some((rr, rp)) = place else {
        return false;
    };
    if !place_readable_across_loop(
        func,
        table,
        interns,
        defs,
        val_flags,
        field_effects,
        loop_fx,
        rr,
        &rp,
        false,
        Some(res_def.ty),
    ) {
        return false;
    }
    if is_guaranteed_exec {
        return true;
    }
    if let PlaceRoot::Cell(cell) = rr {
        return cell_field_place_initialized_before(func, table, cfg, cell, &rp, dom_anchor);
    }
    is_guaranteed_deref_place(
        func,
        table,
        cfg,
        defs,
        entry_params,
        func_has_drop,
        dom_anchor,
        rr,
        &rp,
    )
}

fn can_hoist_borrow_view(
    ctx: &LoopHoistCtx<'_>,
    res: ValueId,
    root: Root,
    path: &[Proj],
    mutable: bool,
    is_guaranteed_exec: bool,
) -> bool {
    let LoopHoistCtx {
        func,
        table,
        interns,
        cfg,
        defs,
        val_flags,
        field_effects,
        entry_params,
        func_has_drop,
        loop_fx,
        dom_anchor,
        ..
    } = *ctx;
    let res_def = func.values[res];
    if res_def.carrier != Carrier::Baseline || table.is_zst(res_def.ty) {
        return false;
    }
    let Some(pform) = table.pointer_form(res_def.ty) else {
        return false;
    };
    let form_ok = if mutable {
        pform == PointerForm::Thin
    } else {
        matches!(
            pform,
            PointerForm::Thin | PointerForm::FatSlice | PointerForm::Str
        )
    };
    if !form_ok {
        return false;
    }
    if path.is_empty() {
        let Root::Value(rv) = root else {
            return false;
        };
        if mutable
            || pform != PointerForm::Thin
            || !table.is_indirect(func.values[rv].ty)
            || (val_flags[rv] & (FLAG_WRITTEN | FLAG_MOVED)) != 0
            || loop_fx.mutated_values.contains(&rv)
        {
            return false;
        }
    } else if !borrow_path_is_statically_inbounds(func, table, root, path, false) {
        return false;
    }
    let Some((rr, rp)) = resolve_borrow_place(func, table, defs, res) else {
        return false;
    };
    let freeze_target_ty = (!mutable)
        .then(|| {
            peeled_desc(table, res_def.ty).and_then(|d| match d.kind {
                TypeKind::Reference {
                    mutable: false,
                    pointee,
                } => Some(pointee),
                _ => None,
            })
        })
        .flatten();
    if (!is_safe_ref_place(func, table, rr, &rp)
        && !is_safe_soa_elem_place(func, table, defs, rr, &rp))
        || (!place_readable_across_loop(
            func,
            table,
            interns,
            defs,
            val_flags,
            field_effects,
            loop_fx,
            rr,
            &rp,
            pform == PointerForm::Thin,
            freeze_target_ty,
        ) && !mut_param_field_unwritten_in_loop(ctx, rr, &rp, pform == PointerForm::Thin))
    {
        return false;
    }
    if is_guaranteed_exec || path.is_empty() {
        return true;
    }
    if let PlaceRoot::Cell(cell) = rr {
        let reads_cell_val = rp.contains(&ProjKey::Deref);
        return !reads_cell_val || cell_initialized_before(func, cfg, cell, dom_anchor);
    }
    is_guaranteed_deref_place(
        func,
        table,
        cfg,
        defs,
        entry_params,
        func_has_drop,
        dom_anchor,
        rr,
        &rp,
    )
}

fn can_hoist_native_vec(
    ctx: &LoopHoistCtx<'_>,
    op: &Op,
    nv: &mires_jir_ssa::repr::NativeVecOp,
    res: ValueId,
    is_guaranteed_exec: bool,
) -> bool {
    use mires_jir_ssa::repr::NativeVecAction as A;
    let recv = match nv.action {
        A::Len { vec }
        | A::IsEmpty { vec }
        | A::Capacity { vec }
        | A::AsPtr { vec }
        | A::AsMutPtr { vec }
        | A::AsSlice { vec }
        | A::AsMutSlice { vec } => vec,
        _ => return false,
    };
    can_hoist_std_read(ctx, op, nv.action.std_op(), recv, res, is_guaranteed_exec)
}

fn can_hoist_soa_vec(
    ctx: &LoopHoistCtx<'_>,
    op: &Op,
    soa: &mires_jir_ssa::repr::SoaVecOp,
    res: ValueId,
    is_guaranteed_exec: bool,
) -> bool {
    use mires_jir_ssa::repr::SoaVecAction as A;
    match soa.action {
        A::Capacity { vec }
        | A::AsPtr { vec }
        | A::AsMutPtr { vec }
        | A::AsSlice { vec }
        | A::AsMutSlice { vec } => {
            let Some(std_op) = soa.action.std_op() else {
                return false;
            };
            can_hoist_std_read(ctx, op, std_op, vec, res, is_guaranteed_exec)
        }
        A::SliceGetUnchecked { slice, .. } => {
            let res_def = ctx.func.values[res];
            is_guaranteed_exec
                && res_def.carrier == Carrier::Baseline
                && is_cse_result_ty(ctx.table, res_def)
                && !ctx.loop_fx.mutated_values.contains(&slice)
                && !matches!(
                    peeled_desc(ctx.table, res_def.ty).map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: true, .. })
                )
        }
        _ => false,
    }
}

fn can_hoist_call(ctx: &LoopHoistCtx<'_>, op: &Op, res: ValueId, is_guaranteed_exec: bool) -> bool {
    let LoopHoistCtx {
        func,
        table,
        interns,
        ..
    } = *ctx;
    let res_def = func.values[res];
    let OpKind::Call { semantic, args, .. } = &op.kind else {
        return false;
    };
    match semantic {
        CallSemantic::Host(_) => {
            is_cse_result_ty(table, res_def)
                && interns.is_some_and(|i| {
                    classify_pure_js_string_op(func, table, i, semantic, args, Some(res)).is_some()
                })
        }
        CallSemantic::Standard(std_op)
            if args.len() == 1
                && (StdReadOp::from_standard(*std_op).is_some()
                    || is_readonly_native_container_op(*std_op)) =>
        {
            can_hoist_std_read(ctx, op, *std_op, args[0], res, is_guaranteed_exec)
        }
        _ => false,
    }
}

fn can_hoist_std_read(
    ctx: &LoopHoistCtx<'_>,
    op: &Op,
    std_op: StandardOperation,
    recv: ValueId,
    res: ValueId,
    is_guaranteed_exec: bool,
) -> bool {
    let LoopHoistCtx {
        func,
        table,
        interns,
        effects,
        field_effects,
        cfg,
        defs,
        val_flags,
        entry_params,
        func_has_drop,
        loop_fx,
        dom_anchor,
        ..
    } = *ctx;
    let res_def = func.values[res];
    if !is_cse_result_ty(table, res_def)
        || licm_may_mutate_memory(op, func, table, interns, effects)
    {
        return false;
    }
    if matches!(
        std_op,
        StandardOperation::StrLen | StandardOperation::StrIsAscii
    ) {
        return is_guaranteed_exec
            || (matches!(
                peeled_desc(table, func.values[recv].ty).map(|d| &d.kind),
                Some(TypeKind::Reference { .. })
            ) && value_slot_is_non_null_ref(
                func,
                cfg,
                defs,
                entry_params,
                dom_anchor,
                recv,
                &[],
                0,
            ));
    }
    let place = resolve_safe_deref_place(func, table, defs, recv);
    if loop_fx.is_memory_clean() {
        if is_guaranteed_exec {
            return true;
        }
        return place.is_some_and(|(rr, rp)| {
            if let PlaceRoot::Cell(cell) = rr {
                return cell_field_place_initialized_before(
                    func, table, cfg, cell, &rp, dom_anchor,
                );
            }
            is_guaranteed_deref_place(
                func,
                table,
                cfg,
                defs,
                entry_params,
                func_has_drop,
                dom_anchor,
                rr,
                &rp,
            )
        });
    }
    // FieldEffects-backed Vec header hoisting: if the loop cannot call external code and
    // cannot resize `Vec<T, Global>`, then `VecLen` / `VecAsSlice` / `VecAsMutSlice` /
    // `NativeVec*` is loop-invariant as long as the `Vec` receiver slot itself is not
    // overwritten in the loop (either a pre-loop `&[mut] Vec<T>` or a slot-immutable place).
    let vec_resize_free = StdReadOp::from_standard(std_op).is_some_and(StdReadOp::is_vec_read)
        && field_effects.is_some()
        && !loop_fx.vec_effects.may_call_external
        && {
            let rty = func.values[recv].ty;
            let candidate = table.pointee(rty).unwrap_or(rty);
            is_global_vec_ty(table, candidate)
                && loop_fx
                    .vec_effects
                    .vec_resize
                    .is_disjoint_from(table.peeled(candidate))
        };
    let Some((rr, rp)) = place else {
        if vec_resize_free
            && !loop_fx.mutated_values.contains(&recv)
            && matches!(
                peeled_desc(table, func.values[recv].ty).map(|d| &d.kind),
                Some(TypeKind::Reference { .. })
            )
        {
            return is_guaranteed_exec
                || is_guaranteed_deref_place(
                    func,
                    table,
                    cfg,
                    defs,
                    entry_params,
                    func_has_drop,
                    dom_anchor,
                    PlaceRoot::Value(recv),
                    &[ProjKey::Deref],
                );
        }
        return false;
    };
    let freeze_recv_ty = StdReadOp::from_standard(std_op)
        .filter(|op| op.is_shared_ref_read())
        .and_then(|_| {
            peeled_desc(table, func.values[recv].ty).and_then(|d| match d.kind {
                TypeKind::Reference {
                    mutable: false,
                    pointee,
                } => Some(pointee),
                _ => None,
            })
        });
    let readable = if vec_resize_free {
        place_readable_across_loop(
            func,
            table,
            interns,
            defs,
            val_flags,
            field_effects,
            loop_fx,
            rr,
            &rp,
            true,
            freeze_recv_ty,
        ) || (rp == [ProjKey::Deref]
            && matches!(rr, PlaceRoot::Value(v) if !loop_fx.mutated_values.contains(&v)))
            || mut_param_field_unwritten_in_loop(ctx, rr, &rp, true)
    } else {
        place_readable_across_loop(
            func,
            table,
            interns,
            defs,
            val_flags,
            field_effects,
            loop_fx,
            rr,
            &rp,
            false,
            freeze_recv_ty,
        ) || (StdReadOp::from_standard(std_op).is_some_and(StdReadOp::is_vec_read)
            && mut_param_field_unwritten_in_loop(ctx, rr, &rp, true))
    };
    if !readable {
        return false;
    }
    if is_guaranteed_exec {
        return true;
    }
    if let PlaceRoot::Cell(cell) = rr {
        return cell_field_place_initialized_before(func, table, cfg, cell, &rp, dom_anchor);
    }
    is_guaranteed_deref_place(
        func,
        table,
        cfg,
        defs,
        entry_params,
        func_has_drop,
        dom_anchor,
        rr,
        &rp,
    )
}

fn can_hoist_native_rc(
    ctx: &LoopHoistCtx<'_>,
    op: &Op,
    rc: &mires_jir_ssa::repr::NativeRcOp,
    res: ValueId,
    is_guaranteed_exec: bool,
) -> bool {
    use mires_jir_ssa::repr::NativeRcAction as A;
    let LoopHoistCtx {
        func,
        table,
        interns,
        effects,
        field_effects,
        cfg,
        defs,
        val_flags,
        entry_params,
        func_has_drop,
        loop_fx,
        dom_anchor,
        ..
    } = *ctx;
    let res_def = func.values[res];
    if !is_cse_result_ty(table, res_def)
        || licm_may_mutate_memory(op, func, table, interns, effects)
    {
        return false;
    }
    match rc.action {
        A::Deref { recv } => {
            let place = resolve_safe_deref_place(func, table, defs, recv);
            if loop_fx.is_memory_clean() {
                if is_guaranteed_exec {
                    return true;
                }
                return place.is_some_and(|(rr, rp)| {
                    if let PlaceRoot::Cell(cell) = rr {
                        return cell_field_place_initialized_before(
                            func, table, cfg, cell, &rp, dom_anchor,
                        );
                    }
                    is_guaranteed_deref_place(
                        func,
                        table,
                        cfg,
                        defs,
                        entry_params,
                        func_has_drop,
                        dom_anchor,
                        rr,
                        &rp,
                    )
                });
            }
            let Some((rr, rp)) = place else {
                return false;
            };
            let freeze_recv_ty =
                peeled_desc(table, func.values[recv].ty).and_then(|d| match d.kind {
                    TypeKind::Reference {
                        mutable: false,
                        pointee,
                    } => Some(pointee),
                    _ => None,
                });
            if !place_readable_across_loop(
                func,
                table,
                interns,
                defs,
                val_flags,
                field_effects,
                loop_fx,
                rr,
                &rp,
                false,
                freeze_recv_ty,
            ) {
                return false;
            }
            if is_guaranteed_exec {
                return true;
            }
            if let PlaceRoot::Cell(cell) = rr {
                return cell_field_place_initialized_before(
                    func, table, cfg, cell, &rp, dom_anchor,
                );
            }
            is_guaranteed_deref_place(
                func,
                table,
                cfg,
                defs,
                entry_params,
                func_has_drop,
                dom_anchor,
                rr,
                &rp,
            )
        }
        A::PtrEq { .. } | A::WeakPtrEq { .. } => is_guaranteed_exec && loop_fx.is_memory_clean(),
        _ => false,
    }
}

fn cell_field_place_initialized_before(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    cell: CellId,
    rp: &[ProjKey],
    dom_anchor: RBlockId,
) -> bool {
    (rp.is_empty()
        || (!rp.contains(&ProjKey::Deref)
            && place_path_is_statically_inbounds(func, table, PlaceRoot::Cell(cell), rp)
            && is_safe_ref_place(func, table, PlaceRoot::Cell(cell), rp)))
        && cell_initialized_before(func, cfg, cell, dom_anchor)
}

fn licm_path_is_immutable(
    func: &Func,
    table: &TypeTable,
    val_flags: &IndexVec<ValueId, u8>,
    field_effects: Option<&FieldEffects>,
    rr: PlaceRoot,
    rp: &[ProjKey],
    require_value_immut: bool,
) -> bool {
    let Some(fe) = field_effects else {
        return false;
    };
    if !fe.closed_world || rp.is_empty() {
        return false;
    }
    let PlaceRoot::Value(v) = rr else {
        return false;
    };
    if (val_flags[v] & FLAG_MUTATED) != 0 {
        return false;
    }
    let mut cur_ty = func.values[v].ty;
    let last_idx = rp.len() - 1;
    for (i, &step) in rp.iter().enumerate() {
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        match step {
            ProjKey::Deref => {
                if require_value_immut && i == last_idx {
                    return false;
                }
                match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                    Some(TypeKind::Reference { pointee, .. }) => cur_ty = *pointee,
                    _ => return false,
                }
            }
            ProjKey::Field { field, ty } => {
                let ok = if require_value_immut && i == last_idx {
                    fe.is_value_immutable(table, cur_ty, field)
                } else {
                    fe.is_slot_immutable(table, cur_ty, field)
                };
                if !ok {
                    return false;
                }
                cur_ty = ty;
            }
            _ => return false,
        }
    }
    true
}

/// Returns `true` iff no type along `(rr, rp)` matches `pushed_vec_ty` (so a default-allocator
/// `Vec<T>::push` on `pushed_vec_ty` cannot mutate any field read by `(rr, rp)`).
fn place_disjoint_from_vec_push(
    func: &Func,
    table: &TypeTable,
    rr: PlaceRoot,
    rp: &[ProjKey],
    pushed_vec_ty: TypeId,
) -> bool {
    if !is_safe_ref_place(func, table, rr, rp) {
        return false;
    }
    let mut cur_ty = match rr {
        PlaceRoot::Value(v) => func.values[v].ty,
        PlaceRoot::Cell(c) => func.cells[c].ty,
    };
    let check_ty = |ty: TypeId| {
        let p = table.peeled(ty);
        p != pushed_vec_ty
            && table
                .pointee(ty)
                .is_none_or(|pt| table.peeled(pt) != pushed_vec_ty)
    };
    if !check_ty(cur_ty) {
        return false;
    }
    for &step in rp {
        match step {
            ProjKey::Deref => match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Reference { pointee, .. }) => cur_ty = *pointee,
                _ => return false,
            },
            ProjKey::Field { ty, .. } => cur_ty = ty,
            ProjKey::Index(_) | ProjKey::ConstIndex { .. } => {
                match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => cur_ty = *e,
                    _ => return false,
                }
            }
            ProjKey::Downcast { .. } | ProjKey::Subslice { .. } => return false,
        }
        if !check_ty(cur_ty) {
            return false;
        }
    }
    true
}

/// Whether reading `(rr, rp)` (or taking a `Thin` object address when `allow_deeper_store` is
/// `true`) is unaffected by every memory write in `loop_fx`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal LICM memory-readability query combining loop effects, Freeze, and field effects"
)]
fn place_readable_across_loop(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    defs: &DefsTable,
    val_flags: &IndexVec<ValueId, u8>,
    field_effects: Option<&FieldEffects>,
    loop_fx: &LoopEffects,
    rr: PlaceRoot,
    rp: &[ProjKey],
    allow_deeper_store: bool,
    loaded_ty: Option<TypeId>,
) -> bool {
    if let PlaceRoot::Cell(cell) = rr {
        if !loop_fx.cell_place_readable(func, table, cell, rp, allow_deeper_store) {
            return false;
        }
    }
    if licm_path_is_immutable(
        func,
        table,
        val_flags,
        field_effects,
        rr,
        rp,
        !allow_deeper_store,
    ) {
        return true;
    }
    if loaded_ty.is_some_and(|ty| {
        !matches!(rr, PlaceRoot::Value(v) if loop_fx.mutated_values.contains(&v))
            && is_freeze_shared_read_place(func, table, interns, defs, val_flags, rr, rp, ty)
    }) {
        return true;
    }
    if loop_fx.has_opaque_write {
        return false;
    }
    if !loop_fx.has_any_store_through {
        return true;
    }
    for store_write in &loop_fx.store_through_writes {
        match store_write {
            StoreWrite::Unknown => return false,
            StoreWrite::VecPushOnly {
                vec_ty,
                vec_place,
                fresh_local,
            } => {
                if let Some(fl) = *fresh_local {
                    if !place_may_alias_fresh_local(func, defs, rr, fl) {
                        continue;
                    }
                }
                if place_disjoint_from_vec_push(func, table, rr, rp, *vec_ty) {
                    continue;
                }
                if let Some((vr, vp)) = vec_place {
                    if places_provably_disjoint(func, table, rr, rp, *vr, vp) {
                        continue;
                    }
                    if allow_deeper_store
                        && *vr == rr
                        && vp.len() > rp.len()
                        && vp[..rp.len()] == *rp
                        && !vp[rp.len()..]
                            .iter()
                            .any(|step| matches!(step, ProjKey::Deref | ProjKey::Downcast { .. }))
                    {
                        continue;
                    }
                }
                return false;
            }
            StoreWrite::SoaElemField {
                elem_ty,
                elem_val,
                field: written_field,
                vec_place,
            } => {
                if let (Some(f_write), PlaceRoot::Value(rv)) = (*written_field, rr) {
                    let rv_p = peel_copy_or_move(func, defs, rv);
                    let same_soa_elem = rv_p == *elem_val
                        || matches!(
                            def_kind(func, defs, rv_p),
                            Some(OpKind::SoaVec(soa))
                                if matches!(
                                    soa.action,
                                    mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
                                ) && soa.meta.elem_ty == *elem_ty
                        );
                    if same_soa_elem {
                        if let [ProjKey::Deref, ProjKey::Field { field: f_read, .. }, rest @ ..] =
                            rp
                        {
                            if *f_read != f_write && !rest.contains(&ProjKey::Deref) {
                                continue;
                            }
                        }
                        if allow_deeper_store && rv_p == *elem_val && rp == [ProjKey::Deref] {
                            continue;
                        }
                    }
                }
                let is_header_only = rp
                    .iter()
                    .all(|step| matches!(step, ProjKey::Deref | ProjKey::Field { .. }));
                if is_header_only {
                    if matches!(rr, PlaceRoot::Cell(_)) && !rp.contains(&ProjKey::Deref) {
                        continue;
                    }
                    if let Some((vr, vp)) = vec_place {
                        if *vr == rr {
                            let common =
                                rp.iter().zip(vp.iter()).take_while(|(a, b)| a == b).count();
                            if !rp[common..].contains(&ProjKey::Deref) {
                                continue;
                            }
                        }
                    }
                }
                return false;
            }
            StoreWrite::Place((sw_r, sw_p)) => {
                if places_provably_disjoint(func, table, rr, rp, *sw_r, sw_p) {
                    continue;
                }
                if allow_deeper_store
                    && *sw_r == rr
                    && sw_p.len() > rp.len()
                    && sw_p[..rp.len()] == *rp
                    && !sw_p[rp.len()..]
                        .iter()
                        .any(|step| matches!(step, ProjKey::Deref | ProjKey::Downcast { .. }))
                {
                    continue;
                }
                return false;
            }
            StoreWrite::VecElem {
                elem_place: (er, ep),
                vec_place,
            } => {
                if places_provably_disjoint(func, table, rr, rp, *er, ep) {
                    continue;
                }
                // Writing strictly inside a `Vec`'s heap element buffer cannot mutate that `Vec`'s
                // header (`buf`/`len`), its ancestor structs, its direct non-Deref sibling fields,
                // or any non-Deref local `Cell`.
                let is_header_only = rp
                    .iter()
                    .all(|step| matches!(step, ProjKey::Deref | ProjKey::Field { .. }));
                if is_header_only {
                    if matches!(rr, PlaceRoot::Cell(_)) && !rp.contains(&ProjKey::Deref) {
                        continue;
                    }
                    if let Some((vr, vp)) = vec_place {
                        if *vr == rr {
                            let common =
                                rp.iter().zip(vp.iter()).take_while(|(a, b)| a == b).count();
                            if !rp[common..].contains(&ProjKey::Deref) {
                                continue;
                            }
                        }
                    }
                }
                return false;
            }
        }
    }
    true
}

/// Proves that a `Freeze` field prefix `(PlaceRoot::Value(root_v), [Deref, Field(f), ..])` of an
/// exclusive `&mut S` entry parameter `root_v` (non-union struct, never raw-addressed anywhere in
/// `func`) is never overwritten or resized inside `ctx.loop_blocks`, even when the loop mutates
/// disjoint sibling fields (e.g. `HashMap::insert(&mut a.extended, ...)`) or writes strictly into
/// the field's `Vec` element buffer (`a.data.buf[i] = ...`).
///
/// Fails closed on any raw pointer derived from `root_v`, any `Host`/`GlobalAllocator` call, any
/// potentially aliasing call argument (or unresolved `BlockParam`/call result), or any non-disjoint
/// `StoreThrough`.
fn mut_param_field_unwritten_in_loop(
    ctx: &LoopHoistCtx<'_>,
    rr: PlaceRoot,
    rp: &[ProjKey],
    allow_vec_elem_writes: bool,
) -> bool {
    let LoopHoistCtx {
        func,
        table,
        interns,
        effects,
        defs,
        val_flags,
        entry_params,
        loop_blocks,
        ..
    } = *ctx;
    let PlaceRoot::Value(root_v) = rr else {
        return false;
    };
    if !entry_params.contains(&root_v) || (val_flags[root_v] & (FLAG_EXCLUDED | FLAG_MUTATED)) != 0
    {
        return false;
    }
    let Some(TypeKind::Reference {
        mutable: true,
        pointee,
    }) = peeled_desc(table, func.values[root_v].ty).map(|d| &d.kind)
    else {
        return false;
    };
    if table.crosses_transparent_union(*pointee)
        || !matches!(
            peeled_desc(table, *pointee).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            })
        )
    {
        return false;
    }
    let [ProjKey::Deref, ProjKey::Field { field: _, ty: f_ty }, ..] = rp else {
        return false;
    };
    if !table.is_freeze(*f_ty) {
        return false;
    }
    let target_prefix = &rp[..2];

    // Fail closed if `root_v` is ever raw-addressed anywhere in `func`.
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::RawView {
                root: Root::Value(v),
                ..
            } = &op.kind
            {
                if may_derive_from_val(func, defs, *v, root_v, 0) {
                    return false;
                }
            }
        }
    }

    for &bb in loop_blocks {
        for op in func.blocks[bb].all_ops() {
            match &op.kind {
                OpKind::StoreThrough { ptr, .. } => {
                    match classify_store_through_write(func, table, defs, *ptr) {
                        StoreWrite::Place((sw_r, sw_p)) => {
                            if !places_provably_disjoint(
                                func,
                                table,
                                rr,
                                target_prefix,
                                sw_r,
                                &sw_p,
                            ) {
                                return false;
                            }
                        }
                        StoreWrite::VecElem {
                            elem_place: (er, ep),
                            vec_place,
                        } if allow_vec_elem_writes => {
                            let ok =
                                places_provably_disjoint(func, table, rr, target_prefix, er, &ep)
                                    || vec_place.as_ref().is_some_and(|(vr, vp)| {
                                        *vr == rr
                                            && vp.len() >= target_prefix.len()
                                            && vp[..target_prefix.len()] == *target_prefix
                                    });
                            if !ok {
                                return false;
                            }
                        }
                        StoreWrite::SoaElemField { vec_place, .. } if allow_vec_elem_writes => {
                            let ok = vec_place.as_ref().is_some_and(|(vr, vp)| {
                                *vr == rr
                                    && (places_provably_disjoint(
                                        func,
                                        table,
                                        rr,
                                        target_prefix,
                                        *vr,
                                        vp,
                                    ) || (vp.len() >= target_prefix.len()
                                        && vp[..target_prefix.len()] == *target_prefix))
                            });
                            if !ok {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    if !is_loop_local_fresh_agg(func, defs, loop_blocks, *base) {
                        return false;
                    }
                }
                OpKind::RawView {
                    root: Root::Value(v),
                    ..
                } => {
                    if may_derive_from_val(func, defs, *v, root_v, 0) {
                        return false;
                    }
                }
                OpKind::Drop { root, glue, .. } if *glue != DropGlue::None => {
                    if licm_may_mutate_memory(op, func, table, interns, effects) {
                        match root {
                            Root::Value(v) => {
                                if may_derive_from_val(func, defs, *v, root_v, 0) {
                                    return false;
                                }
                            }
                            Root::Cell(_) => {}
                        }
                    }
                }
                OpKind::Call { semantic, args, .. } => {
                    if !licm_may_mutate_memory(op, func, table, interns, effects) {
                        continue;
                    }
                    if matches!(
                        semantic,
                        CallSemantic::Host(_) | CallSemantic::GlobalAllocator
                    ) {
                        return false;
                    }
                    for &arg in args {
                        if !may_derive_from_val(func, defs, arg, root_v, 0) {
                            continue;
                        }
                        let resolved = resolve_borrow_place(func, table, defs, arg)
                            .or_else(|| resolve_safe_deref_place(func, table, defs, arg));
                        let disjoint = resolved.is_some_and(|(ar, ap)| {
                            ar == rr
                                && places_provably_disjoint(func, table, rr, target_prefix, ar, &ap)
                        });
                        if !disjoint {
                            return false;
                        }
                    }
                }
                _ => {
                    if licm_may_mutate_memory(op, func, table, interns, effects) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Conservative backward check: returns `false` ONLY when `val` is provably independent of
/// `root_v` (bounded depth <= 8). Fails closed (`true`) on unknown `Call`s, `BlockParam`s, or
/// unresolved memory loads.
fn may_derive_from_val(
    func: &Func,
    defs: &DefsTable,
    val: ValueId,
    root_v: ValueId,
    depth: u8,
) -> bool {
    if val == root_v {
        return true;
    }
    if depth >= 8 {
        return true;
    }
    match def_kind(func, defs, val) {
        None => {
            // Entry parameter != `root_v` is independent by Rust `&mut` noalias; any non-entry
            // block parameter fails closed.
            !func.blocks[RBlockId(0)].params.contains(&val)
        }
        Some(OpKind::Const(_)) => false,
        Some(
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Unary { v: src, .. }
            | OpKind::Cast { v: src, .. }
            | OpKind::Field { base: src, .. }
            | OpKind::Discriminant(src)
            | OpKind::Deref(src),
        ) => may_derive_from_val(func, defs, *src, root_v, depth + 1),
        Some(OpKind::Binary { l, r, .. }) => {
            may_derive_from_val(func, defs, *l, root_v, depth + 1)
                || may_derive_from_val(func, defs, *r, root_v, depth + 1)
        }
        Some(OpKind::BorrowView {
            root: Root::Value(r),
            ..
        })
        | Some(OpKind::RawView {
            root: Root::Value(r),
            ..
        }) => may_derive_from_val(func, defs, *r, root_v, depth + 1),
        Some(OpKind::Aggregate { fields, .. }) => fields
            .iter()
            .any(|&f| may_derive_from_val(func, defs, f, root_v, depth + 1)),
        Some(OpKind::SliceView { ptr, len }) => {
            may_derive_from_val(func, defs, *ptr, root_v, depth + 1)
                || may_derive_from_val(func, defs, *len, root_v, depth + 1)
        }
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(std_op),
            args,
            ..
        }) if StdReadOp::from_standard(*std_op).is_some()
            || is_readonly_native_container_op(*std_op) =>
        {
            args.iter()
                .any(|&a| may_derive_from_val(func, defs, a, root_v, depth + 1))
        }
        _ => true,
    }
}

/// Checks that a reference value (or a nested struct/tuple field slot described by `field_path`,
/// ordered outermost-last / innermost-first as collected while walking `OpKind::Field` upward) is
/// guaranteed non-null and initialized at `dom_anchor` — specifically, never sourced from an
/// uninitialized PEA dummy constant (`ConstTree::Unit` / `ConstTree::Aggregate([Unit, ...])` for
/// inactive `Option<&T>` / `Option<StructWithRef<'a>>` payload slots) or an unchecked enum variant
/// field.
#[expect(
    clippy::too_many_arguments,
    reason = "recursive SSA non-null reference prover threading CFG, defs, and field projection stack"
)]
fn value_slot_is_non_null_ref(
    func: &Func,
    cfg: &Cfg,
    defs: &DefsTable,
    entry_params: &BTreeSet<ValueId>,
    dom_anchor: RBlockId,
    val: ValueId,
    field_path: &[u32],
    depth: u8,
) -> bool {
    if depth >= 6 {
        return false;
    }
    let peeled = peel_copy_or_move(func, defs, val);
    if entry_params.contains(&peeled) {
        return true;
    }
    match def_kind(func, defs, peeled) {
        None => {
            let Some((param_bb, pos)) =
                func.blocks.iter_enumerated().skip(1).find_map(|(bb, blk)| {
                    blk.params
                        .iter()
                        .position(|&p| p == peeled)
                        .map(|pos| (bb, pos))
                })
            else {
                return false;
            };
            let mut saw_edge = false;
            for pred in cfg.reachable_preds(param_bb) {
                for (target, args) in func.blocks[pred].term.edges() {
                    if target != param_bb {
                        continue;
                    }
                    let Some(&arg) = args.get(pos) else {
                        return false;
                    };
                    saw_edge = true;
                    if arg == peeled {
                        continue;
                    }
                    if !value_slot_is_non_null_ref(
                        func,
                        cfg,
                        defs,
                        entry_params,
                        dom_anchor,
                        arg,
                        field_path,
                        depth + 1,
                    ) {
                        return false;
                    }
                }
            }
            saw_edge
        }
        Some(OpKind::BorrowView { root, .. }) => {
            field_path.is_empty()
                && match *root {
                    Root::Cell(c) => cell_initialized_before(func, cfg, c, dom_anchor),
                    Root::Value(_) => true,
                }
        }
        Some(OpKind::SliceView { ptr, .. }) => {
            field_path.is_empty()
                && value_slot_is_non_null_ref(
                    func,
                    cfg,
                    defs,
                    entry_params,
                    dom_anchor,
                    *ptr,
                    &[],
                    depth + 1,
                )
        }
        Some(OpKind::Field {
            base,
            variant: None,
            field,
        }) => {
            let mut next_path = Vec::with_capacity(field_path.len() + 1);
            next_path.extend_from_slice(field_path);
            next_path.push(*field);
            value_slot_is_non_null_ref(
                func,
                cfg,
                defs,
                entry_params,
                dom_anchor,
                *base,
                &next_path,
                depth + 1,
            )
        }
        Some(OpKind::Aggregate {
            variant: 0,
            active_field: None,
            fields,
            ..
        }) => {
            let Some((&outer_field, rest)) = field_path.split_last() else {
                return false;
            };
            let Some(&slot_val) = fields.get(outer_field as usize) else {
                return false;
            };
            value_slot_is_non_null_ref(
                func,
                cfg,
                defs,
                entry_params,
                dom_anchor,
                slot_val,
                rest,
                depth + 1,
            )
        }
        Some(OpKind::Deref(ptr)) => value_slot_is_non_null_ref(
            func,
            cfg,
            defs,
            entry_params,
            dom_anchor,
            *ptr,
            &[],
            depth + 1,
        ),
        Some(OpKind::CellLoad(cell)) => cell_initialized_before(func, cfg, *cell, dom_anchor),
        Some(OpKind::SoaVec(soa)) => match soa.action {
            mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } => {
                field_path.is_empty()
                    && value_slot_is_non_null_ref(
                        func,
                        cfg,
                        defs,
                        entry_params,
                        dom_anchor,
                        slice,
                        &[],
                        depth + 1,
                    )
            }
            mires_jir_ssa::repr::SoaVecAction::AsSlice { vec }
            | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { vec } => {
                field_path.is_empty()
                    && value_slot_is_non_null_ref(
                        func,
                        cfg,
                        defs,
                        entry_params,
                        dom_anchor,
                        vec,
                        &[],
                        depth + 1,
                    )
            }
            _ => false,
        },
        Some(OpKind::NativeVec(nv)) => match nv.action {
            mires_jir_ssa::repr::NativeVecAction::AsSlice { vec }
            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { vec } => {
                field_path.is_empty()
                    && value_slot_is_non_null_ref(
                        func,
                        cfg,
                        defs,
                        entry_params,
                        dom_anchor,
                        vec,
                        &[],
                        depth + 1,
                    )
            }
            _ => false,
        },
        Some(OpKind::Call { .. }) => true,
        // Fail closed on `OpKind::Const(_)` (`ConstTree::Unit` / dummy `ConstTree::Aggregate`),
        // downcast variant fields, raw-pointer casts, and unknown ops.
        Some(_) => false,
    }
}

/// Whether dereferencing `(rr, rp)` speculatively before a loop is guaranteed non-null and
/// initialized (rooted at an entry parameter or a dominating safe Rust reference value not
/// forged from raw pointers, with only non-union `Deref`, `Field`, and statically in-bounds
/// fixed-array `ConstIndex` projections).
#[expect(
    clippy::too_many_arguments,
    reason = "internal LICM speculative-deref safety check"
)]
fn is_guaranteed_deref_place(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    defs: &DefsTable,
    entry_params: &BTreeSet<ValueId>,
    func_has_drop: bool,
    dom_anchor: RBlockId,
    rr: PlaceRoot,
    rp: &[ProjKey],
) -> bool {
    let PlaceRoot::Value(root_val) = rr else {
        return false;
    };
    let Some(TypeKind::Reference { mutable, .. }) =
        peeled_desc(table, func.values[root_val].ty).map(|d| &d.kind)
    else {
        return false;
    };
    if *mutable && func_has_drop {
        return false;
    }
    let safe_root =
        value_slot_is_non_null_ref(func, cfg, defs, entry_params, dom_anchor, root_val, &[], 0);
    safe_root
        && place_path_is_statically_inbounds(func, table, rr, rp)
        && is_safe_ref_place(func, table, rr, rp)
}

/// Walks the dominator chain upward from `anchor` to check whether `cell` has a dominating
/// `CellStore` before any `CellAlloc` (proving `cell` is initialized on entry to `anchor`).
fn cell_initialized_before(func: &Func, cfg: &Cfg, cell: CellId, anchor: RBlockId) -> bool {
    let mut cur = Some(anchor);
    while let Some(bb) = cur {
        for op in func.blocks[bb].plain_ops.iter().rev() {
            match op.kind {
                OpKind::CellStore { cell: c, .. } if c == cell => return true,
                OpKind::CellAlloc(c) if c == cell => return false,
                _ => {}
            }
        }
        cur = cfg.doms.idom[bb];
    }
    false
}

fn def_kind<'f>(func: &'f Func, defs: &DefsTable, v: ValueId) -> Option<&'f OpKind> {
    let (bb, oi) = defs.get(v).copied().flatten()?;
    let block = &func.blocks[bb];
    let oi = oi as usize;
    if oi < block.plain_ops.len() {
        Some(&block.plain_ops[oi].kind)
    } else if oi == block.plain_ops.len() {
        block.invoke_op().map(|inv| &inv.kind)
    } else {
        None
    }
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

/// Returns `true` iff `(root, path)` dereferences a `SoaVec::SliceGetUnchecked` element pointer
/// (`&T`, `&mut T`, `*const T`, or `*mut T`) followed solely by non-union struct/tuple `Field`
/// projections with zero trailing `Deref`s.
fn is_safe_soa_elem_place(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    root: PlaceRoot,
    path: &[ProjKey],
) -> bool {
    let PlaceRoot::Value(rv) = root else {
        return false;
    };
    let rv_p = peel_copy_or_move(func, defs, rv);
    let Some(OpKind::SoaVec(soa)) = def_kind(func, defs, rv_p) else {
        return false;
    };
    if !matches!(
        soa.action,
        mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
    ) {
        return false;
    }
    if path.first() != Some(&ProjKey::Deref) {
        return false;
    }
    let mut cur_ty = soa.meta.elem_ty;
    for &step in &path[1..] {
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        let ProjKey::Field { field, ty } = step else {
            return false;
        };
        if !matches!(
            table.get(cur_ty).map(|d| &d.kind),
            Some(
                TypeKind::Tuple(_)
                    | TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    }
            )
        ) {
            return false;
        }
        let Some(fdesc) = table.field(cur_ty, Option::<VariantIdx>::None, FieldIdx(field)) else {
            return false;
        };
        if fdesc.ty != ty {
            return false;
        }
        cur_ty = ty;
    }
    !table.crosses_transparent_union(cur_ty)
}

fn resolve_borrow_place(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    ptr: ValueId,
) -> Option<(PlaceRoot, Vec<ProjKey>)> {
    resolve_borrow_place_depth(func, table, defs, ptr, 0)
}

fn resolve_borrow_place_depth(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    ptr: ValueId,
    depth: u8,
) -> Option<(PlaceRoot, Vec<ProjKey>)> {
    if depth >= 4 {
        return None;
    }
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
    if let PlaceRoot::Value(v) = cur_root {
        if table.is_indirect(func.values[v].ty) {
            match resolve_field_deref_origin_depth(func, table, defs, v, depth + 1) {
                FieldDerefOrigin::SafeDeref(rr, mut rp)
                | FieldDerefOrigin::CellLoad(rr, mut rp) => {
                    rp.extend(cur_path);
                    cur_root = rr;
                    cur_path = rp;
                }
                FieldDerefOrigin::Opaque | FieldDerefOrigin::ValueRoot(_) => {}
            }
        }
    }
    normalize_place_path(func, table, cur_root, &mut cur_path);
    Some((cur_root, cur_path))
}

fn resolve_safe_deref_place(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    ptr: ValueId,
) -> Option<(PlaceRoot, Vec<ProjKey>)> {
    resolve_safe_deref_place_depth(func, table, defs, ptr, 0)
}

fn resolve_safe_deref_place_depth(
    func: &Func,
    table: &TypeTable,
    defs: &DefsTable,
    ptr: ValueId,
    depth: u8,
) -> Option<(PlaceRoot, Vec<ProjKey>)> {
    if depth >= 4 {
        return None;
    }
    if let Some((root, path)) = resolve_borrow_place_depth(func, table, defs, ptr, depth) {
        return (is_safe_ref_place(func, table, root, &path)
            || is_safe_soa_elem_place(func, table, defs, root, &path))
        .then_some((root, path));
    }
    let p = peel_copy_or_move(func, defs, ptr);
    if matches!(def_kind(func, defs, p), Some(OpKind::RawView { .. })) {
        return None;
    }
    if is_safe_soa_elem_place(func, table, defs, PlaceRoot::Value(p), &[ProjKey::Deref]) {
        return Some((PlaceRoot::Value(p), vec![ProjKey::Deref]));
    }
    let ptr_ty = func.values[p].ty;
    if table.crosses_transparent_union(ptr_ty) {
        return None;
    }
    if matches!(
        peeled_desc(table, ptr_ty).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, .. }) if !table.crosses_transparent_union(*pointee)
    ) {
        Some((PlaceRoot::Value(p), vec![ProjKey::Deref]))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::interns::StrId;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{FuncBuilder, SwitchCase};
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature, TypeId};
    use crate::jir::types::{
        AdtKind, EnumMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, StructBoundaryKind, StructMeta, TypeDescriptor,
    };

    const U32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const SLICE_U32: TypeId = TypeId(3);
    const REF_SLICE_U32: TypeId = TypeId(4);
    const PAIR: TypeId = TypeId(5);
    const REF_PAIR: TypeId = TypeId(6);
    const REF_U32: TypeId = TypeId(7);
    const REF_MUT_U32: TypeId = TypeId(8);
    const ORIGIN: OriginId = OriginId(0);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts::plain(id)
    }

    fn builder(args: Vec<TypeId>, result: TypeId) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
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

    fn test_table() -> TypeTable {
        let mut table = TypeTable::new();
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");

        let mut u32_js = base_js(U32);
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
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: base_js(BOOL),
        });
        table.insert(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::default(),
            js: base_js(SLICE_U32),
        });
        for (id, pointee, form, mutable) in [
            (REF_SLICE_U32, SLICE_U32, PointerForm::FatSlice, false),
            (REF_PAIR, PAIR, PointerForm::Thin, true),
            (REF_U32, U32, PointerForm::Slot, false),
            (REF_MUT_U32, U32, PointerForm::Slot, true),
        ] {
            let mut js = base_js(id);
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
        let pair_fields = IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Name(StrId(0)),
                ty: U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(StrId(1)),
                ty: U32,
                offset: 4,
            },
        ]);
        let mut pair_js = base_js(PAIR);
        pair_js.is_indirect = true;
        pair_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(2),
                    fields: pair_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: pair_js,
        });
        table
    }

    #[test]
    fn hoists_ptr_metadata_and_pure_arith_out_of_natural_loop() {
        let table = test_table();
        let mut b = builder(vec![REF_SLICE_U32], U32);
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE_U32, ORIGIN);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );

        let header = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));

        let body = b.block();
        let exit = b.block();

        let len = b.op(
            header,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_U32,
            },
            U32,
            ORIGIN,
        );
        let one = b.op(
            header,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let limit = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: len,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: limit,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        let step = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: step,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next_i])));
        b.terminate(exit, RTerm::Return(Some(i)));

        let mut func = b.finish();
        func.verify(&table).expect("initial IR valid");
        assert!(run(&mut func, &table, None, None));
        func.verify(&table).expect("post-LICM IR valid");

        // `PtrMetadata`, its single-use `Const(1)`, and `Sub(len, 1)` moved to `entry`.
        assert!(func.blocks[entry].plain_ops.iter().any(|op| matches!(
            op.kind,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                ..
            }
        )));
        assert!(func.blocks[entry].plain_ops.iter().any(|op| matches!(
            op.kind,
            OpKind::Binary {
                op: BinaryOp::Sub,
                ..
            }
        )));
        assert!(!func.blocks[header].plain_ops.iter().any(|op| matches!(
            op.kind,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                ..
            }
        )));
    }

    #[test]
    fn hoists_disjoint_field_deref_but_blocks_aliased_field_store() {
        let table = test_table();
        let mut b = builder(vec![REF_PAIR], U32);
        let entry = FuncBuilder::ENTRY;
        let pair_ref = b.param(REF_PAIR, ORIGIN);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let a_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(pair_ref),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            ORIGIN,
        );
        let b_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(pair_ref),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            ORIGIN,
        );

        let header = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));

        let body = b.block();
        let exit = b.block();

        let ten = b.op(
            header,
            OpKind::Const(ConstTree::Scalar {
                bits: 10,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: ten,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        // `a_val` reads disjoint field 0 (`pair.a`); `b_val` reads mutated field 1 (`pair.b`).
        let a_val = b.op(body, OpKind::Deref(a_ref), U32, ORIGIN);
        let b_val = b.op(body, OpKind::Deref(b_ref), U32, ORIGIN);
        let sum = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a_val,
                r: b_val,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.effect(body, OpKind::StoreThrough { ptr: b_ref, v: sum }, ORIGIN);
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next_i])));
        b.terminate(exit, RTerm::Return(Some(i)));

        let mut func = b.finish();
        func.verify(&table).expect("initial IR valid");
        assert!(run(&mut func, &table, None, None));
        func.verify(&table).expect("post-LICM IR valid");

        // Disjoint field 0 deref hoisted to `entry`; mutated field 1 deref stays in `body`.
        assert!(func.blocks[entry]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(a_val)));
        assert!(func.blocks[body]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(b_val)));
    }

    #[test]
    fn does_not_speculatively_hoist_uninitialized_cell_load() {
        let table = test_table();
        let mut b = builder(vec![U32], U32);
        let entry = FuncBuilder::ENTRY;
        let n = b.param(U32, ORIGIN);
        let cell = b.cell(U32, false, ORIGIN);
        b.effect(entry, OpKind::CellAlloc(cell), ORIGIN);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );

        let header = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));

        let body = b.block();
        let exit = b.block();
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        // Conditional `CellLoad` of an uninitialized cell must NOT be hoisted to `entry`.
        let loaded = b.op(body, OpKind::CellLoad(cell), U32, ORIGIN);
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![loaded])));
        b.terminate(exit, RTerm::Return(Some(i)));

        let mut func = b.finish();
        func.verify(&table).expect("initial IR valid");
        assert!(!run(&mut func, &table, None, None));
    }

    #[test]
    fn hoists_moved_immutable_ref_borrow_by_converting_move_to_copy() {
        let table = test_table();
        let mut b = builder(vec![REF_SLICE_U32], U32);
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE_U32, ORIGIN);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );

        let header = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));

        let body = b.block();
        let exit = b.block();

        let len = b.op(
            header,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_U32,
            },
            U32,
            ORIGIN,
        );
        let len_moved = b.op(header, OpKind::Move(len), U32, ORIGIN);
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: len_moved,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next_i])));
        b.terminate(exit, RTerm::Return(Some(i)));

        let mut func = b.finish();
        func.verify(&table).expect("initial IR valid");
        assert!(run(&mut func, &table, None, None));
        func.verify(&table).expect("post-LICM IR valid");
        assert!(func.blocks[entry]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(len)));
        assert!(func.blocks[header].plain_ops.iter().any(
            |op| op.result == Some(len_moved) && matches!(op.kind, OpKind::Copy(v) if v == len)
        ));
    }

    #[test]
    fn hoists_str_to_bytes_transmute_slice_view_and_ignores_loop_local_set_field() {
        let mut table = test_table();
        let align1 = std::num::NonZeroU64::new(1).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        const U8: TypeId = TypeId(9);
        const STR: TypeId = TypeId(10);
        const REF_STR: TypeId = TypeId(11);
        const SLICE_U8: TypeId = TypeId(12);
        const REF_SLICE_U8: TypeId = TypeId(13);

        let mut u8_js = base_js(U8);
        u8_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        u8_js.byte_element = true;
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
        table.insert(TypeDescriptor {
            id: STR,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, align1),
            js: base_js(STR),
        });
        let mut ref_str_js = base_js(REF_STR);
        ref_str_js.shape = JsShape::Pointer(PointerForm::Str);
        table.insert(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: STR,
            },
            layout: LayoutFacts::sized(16, align8),
            js: ref_str_js,
        });
        table.insert(TypeDescriptor {
            id: SLICE_U8,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::unsized_layout(0, align1),
            js: base_js(SLICE_U8),
        });
        let mut ref_slice_u8_js = base_js(REF_SLICE_U8);
        ref_slice_u8_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        table.insert(TypeDescriptor {
            id: REF_SLICE_U8,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: SLICE_U8,
            },
            layout: LayoutFacts::sized(16, align8),
            js: ref_slice_u8_js,
        });

        // Loop with a loop-local `Pair` aggregate mutated via `SetField`, while reading
        // `transmute::<&str, &[u8]>(s)` + `PtrMetadata` + `SliceView` + `Deref(ref_pair)`.
        let mut b = builder(vec![REF_STR, REF_PAIR, REF_U32], U32);
        let entry = FuncBuilder::ENTRY;
        let s = b.param(REF_STR, ORIGIN);
        let ref_pair = b.param(REF_PAIR, ORIGIN);
        let elem_ptr = b.param(REF_U32, ORIGIN);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let header = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));

        let body = b.block();
        let exit = b.block();
        let bytes = b.op(
            header,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from: REF_STR,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            ORIGIN,
        );
        let len = b.op(
            header,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: bytes,
                ty: REF_SLICE_U8,
            },
            U32,
            ORIGIN,
        );
        let view = b.op(
            header,
            OpKind::SliceView { ptr: elem_ptr, len },
            REF_SLICE_U32,
            ORIGIN,
        );
        let view_len = b.op(
            header,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: view,
                ty: REF_SLICE_U32,
            },
            U32,
            ORIGIN,
        );
        let pair_f0_ptr = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(ref_pair),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            ORIGIN,
        );
        let pair_f0 = b.op(header, OpKind::Deref(pair_f0_ptr), U32, ORIGIN);
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: view_len,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        let local_agg = b.op(
            body,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                fields: vec![i, pair_f0],
                active_field: None,
            },
            PAIR,
            ORIGIN,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.effect(
            body,
            OpKind::SetField {
                base: local_agg,
                variant: None,
                field: 0,
                v: next_i,
            },
            ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next_i])));
        b.terminate(exit, RTerm::Return(Some(pair_f0)));

        let mut func = b.finish();
        func.verify(&table).expect("initial IR valid");
        assert!(run(&mut func, &table, None, None));
        func.verify(&table).expect("post-LICM IR valid");
        for hoisted in [bytes, len, view, view_len, pair_f0_ptr, pair_f0] {
            assert!(
                func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(hoisted)),
                "expected value {hoisted:?} to hoist into preheader across loop-local SetField"
            );
        }
    }

    mod corpus {
        use std::collections::BTreeMap;
        use std::path::{Path, PathBuf};

        use mires_interp::Value;

        use crate::jir::interns::StrId;
        use crate::jir::repr::Func;
        use crate::jir::semantic::TypeId;
        use crate::jir::TypeTable;
        use crate::lower::ssa;
        use mires_object::object;

        const SETS: usize = 32;
        const STEPS: u64 = 50_000;

        #[derive(Default)]
        struct Counts {
            functions: usize,
            changed: usize,
            agreed: usize,
            skipped: usize,
            verify_failures: Vec<String>,
            mismatches: Vec<String>,
        }

        #[test]
        fn licm_preserves_fixture_semantics() {
            std::thread::Builder::new()
                .stack_size(512 << 20)
                .spawn(run_corpus)
                .expect("spawn")
                .join()
                .expect("fixture thread");
        }

        fn run_corpus() {
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../build");
            let mut paths = Vec::new();
            walk(&root, &mut paths);
            let mut counts = Counts::default();
            for path in &paths {
                check_object(&path.display().to_string(), path, &mut counts);
            }
            eprintln!(
                "licm property: {} functions, {} changed, {} argument sets agreed, {} skipped, \
                 {} verify failures, {} mismatches",
                counts.functions,
                counts.changed,
                counts.agreed,
                counts.skipped,
                counts.verify_failures.len(),
                counts.mismatches.len(),
            );
            for failure in counts.verify_failures.iter().take(10) {
                eprintln!("  VERIFY   {failure}");
            }
            for mismatch in counts.mismatches.iter().take(10) {
                eprintln!("  MISMATCH {mismatch}");
            }
            ssa::check::require_fixtures(counts.functions, "licm property");
            assert!(counts.verify_failures.is_empty(), "verify failures");
            assert!(counts.mismatches.is_empty(), "functions changed meaning");
        }

        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            let mut entries: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
            entries.sort();
            for path in entries {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
                if path.is_dir() {
                    if matches!(
                        name.as_deref(),
                        Some("hostmacro-discover" | "sysroot-cache" | "sysroots" | "target")
                    ) {
                        continue;
                    }
                    walk(&path, out);
                } else if path.extension().is_some_and(|ext| ext == "o") {
                    out.push(path);
                }
            }
        }

        fn check_object(label: &str, path: &Path, counts: &mut Counts) {
            let Ok(bytes) = std::fs::read(path) else {
                return;
            };
            if !object::is_object(&bytes) {
                return;
            }
            let Ok(Some(object)) = object::read(&bytes) else {
                return;
            };
            let interns = object.interns().expect("object interns should decode");
            let table = &interns.types;
            let mut decoded = Vec::new();
            let mut results: BTreeMap<StrId, TypeId> = BTreeMap::new();
            for record in &object.records {
                let item = &record.summary;
                let Ok(Some((body, origins))) = object.decode_verified(item) else {
                    continue;
                };
                let Some(fn_body) = body.as_fn() else {
                    continue;
                };
                if let Some(id) = interns.str_id(item.key.link_name.as_str()) {
                    results.insert(id, fn_body.signature.result);
                }
                decoded.push((item.key.link_name.clone(), body, origins));
            }
            for (name, body, origins) in decoded {
                let Ok(before) = ssa::build(&body, Some(&origins), table, interns) else {
                    continue;
                };
                counts.functions += 1;
                let mut after = before.as_func().clone();
                if !super::super::run(&mut after, table, Some(interns), None) {
                    continue;
                }
                counts.changed += 1;
                if let Err(error) = after.verify(table) {
                    counts
                        .verify_failures
                        .push(format!("{label} {name}: {error}"));
                    continue;
                }
                let Some(sets) = ssa::check::argument_sets(
                    &before
                        .params()
                        .iter()
                        .map(|param| before.values[*param].ty)
                        .collect::<Vec<_>>(),
                    table,
                ) else {
                    continue;
                };
                for set in sets.iter().take(SETS) {
                    match compare(&before, &after, table, interns, &results, set) {
                        None => counts.agreed += 1,
                        Some(None) => counts.skipped += 1,
                        Some(Some(why)) => {
                            counts.mismatches.push(format!("{label} {name}: {why}"));
                        }
                    }
                }
            }
        }

        #[expect(
            clippy::option_option,
            reason = "distinguishes agreement (None), inconclusive (Some(None)), and divergence (Some(Some(_)))"
        )]
        fn compare(
            before: &Func,
            after: &Func,
            table: &TypeTable,
            interns: &crate::jir::interns::Interns,
            results: &BTreeMap<StrId, TypeId>,
            set: &[(Value, Option<Value>)],
        ) -> Option<Option<String>> {
            match ssa::check::compare_funcs(before, after, table, interns, results, set, STEPS) {
                ssa::check::Verdict::Agree => None,
                ssa::check::Verdict::Skipped(_) => Some(None),
                ssa::check::Verdict::Mismatch(why) => Some(Some(why)),
            }
        }
    }

    #[test]
    fn hoists_pure_js_string_len_out_of_loop_and_rejects_js_object_or_value() {
        use crate::descriptor::{Descriptor, JsOp, MemberRoot, ReturnKind};
        use crate::jir::origin::CallerLocation;
        use crate::jir::semantic::HostPayload;

        const JS_STRING: TypeId = TypeId(20);
        const JS_OBJECT: TypeId = TypeId(21);
        const JS_ARRAY: TypeId = TypeId(22);
        const JS_VALUE: TypeId = TypeId(23);

        let mut interns = Interns::new();
        interns.types = test_table();
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        for (ty_id, bk, hash) in [
            (JS_STRING, StructBoundaryKind::JsString, 100u64),
            (JS_OBJECT, StructBoundaryKind::JsObject, 101u64),
            (JS_ARRAY, StructBoundaryKind::JsArray, 102u64),
            (JS_VALUE, StructBoundaryKind::HostAny, 103u64),
        ] {
            let name = interns.intern_str("Host");
            interns.types.insert(TypeDescriptor {
                id: ty_id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: bk,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, align4),
                js: base_js(ty_id),
            });
        }
        let len_desc = Descriptor {
            op: JsOp::Get {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
            },
            name: "length".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let len_body = len_desc
            .strip_prefix(crate::descriptor::PREFIX)
            .expect("descriptor prefix");
        let len_bytes = interns.intern_bytes(len_body.as_bytes());
        let len_link = interns.intern_str("string_len");

        let build_loop = |recv_ty: TypeId| {
            let mut b = builder(vec![recv_ty, REF_MUT_U32], U32);
            let entry = FuncBuilder::ENTRY;
            let recv = b.param(recv_ty, ORIGIN);
            let out_ptr = b.param(REF_MUT_U32, ORIGIN);
            let zero = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let header = b.block();
            let i = b.block_param(header, U32, ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));

            let body = b.block();
            let exit = b.block();

            let len = b.op(
                header,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 200,
                            },
                            instantiation: 0,
                        },
                        link_name: len_link,
                    },
                    args: vec![recv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(len_bytes)),
                },
                U32,
                ORIGIN,
            );
            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: len,
                    ty: U32,
                },
                BOOL,
                ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );

            // Mutate memory inside the loop body to prove immutable JsString::len still hoists.
            b.effect(body, OpKind::StoreThrough { ptr: out_ptr, v: i }, ORIGIN);
            let one = b.op(
                body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let next_i = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next_i])));
            b.terminate(exit, RTerm::Return(Some(i)));
            (b.finish(), entry, header, len)
        };

        // Positive: `JsString::len` hoists out of the loop header into the entry preheader.
        let (mut str_func, entry, header, len_val) = build_loop(JS_STRING);
        str_func.verify(&interns.types).expect("pre-LICM verifies");
        assert!(
            run(&mut str_func, &interns.types, Some(&interns), None),
            "LICM must hoist JsString::len out of loop"
        );
        str_func.verify(&interns.types).expect("post-LICM verifies");
        assert!(
            str_func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(len_val)),
            "JsString::len must be hoisted into entry preheader"
        );
        assert!(
            !str_func.blocks[header]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(len_val)),
            "JsString::len must be removed from loop header"
        );

        // Negative: JsObject / JsArray / JsValue `get("length")` must NEVER hoist.
        for bad_ty in [JS_OBJECT, JS_ARRAY, JS_VALUE] {
            let (mut bad_func, bad_entry, bad_header, bad_len) = build_loop(bad_ty);
            bad_func.verify(&interns.types).expect("pre-LICM verifies");
            assert!(
                !run(&mut bad_func, &interns.types, Some(&interns), None),
                "LICM must NOT hoist get(\"length\") on non-JsString receiver {bad_ty:?}"
            );
            assert!(bad_func.blocks[bad_header]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(bad_len)));
            assert!(!bad_func.blocks[bad_entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(bad_len)));
        }
    }

    #[test]
    fn deref_of_non_immutable_borrow_helper_in_loop_is_not_hoisted() {
        let mut table = test_table();
        const RAW_U32: TypeId = TypeId(90);
        let mut raw_js = base_js(RAW_U32);
        raw_js.shape = JsShape::Pointer(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: RAW_U32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: raw_js,
        });

        // Case 1: single-use `Binary(Offset, base_ptr, i)` inside loop fed to `Deref(ptr)`.
        // The loop is memory-clean and `Deref` is guaranteed-exec in the header, so if
        // `operands_invariant_or_single_helper` mistakenly accepted non-`BorrowView` helpers,
        // `Deref(ptr)` would hoist ahead of its loop-variant `Offset` def!
        {
            let mut b = builder(vec![RAW_U32, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let base_ptr = b.param(RAW_U32, ORIGIN);
            let n = b.param(U32, ORIGIN);
            let zero = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let header = b.block();
            let i = b.block_param(header, U32, ORIGIN);
            let acc = b.block_param(header, U32, ORIGIN);
            b.terminate(
                entry,
                RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
            );

            let body = b.block();
            let exit = b.block();
            let ptr = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base_ptr,
                    r: i,
                    ty: RAW_U32,
                },
                RAW_U32,
                ORIGIN,
            );
            let elem = b.op(header, OpKind::Deref(ptr), U32, ORIGIN);
            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: U32,
                },
                BOOL,
                ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );

            let next_acc = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: elem,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            let one = b.op(
                body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let next_i = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
            );
            b.terminate(exit, RTerm::Return(Some(acc)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-LICM verifies");
            assert!(
                !run(&mut func, &table, None, None),
                "Deref of loop-variant Offset pointer must not hoist"
            );
            func.verify(&table).expect("post-LICM verifies");
            assert!(func.blocks[header]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(elem)));
        }

        // Case 2: single-use `BorrowView { mutable: true }` inside loop fed to `Deref(ptr)`.
        {
            let mut b = builder(vec![REF_PAIR, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let pair_ref = b.param(REF_PAIR, ORIGIN);
            let n = b.param(U32, ORIGIN);
            let zero = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let header = b.block();
            let i = b.block_param(header, U32, ORIGIN);
            let acc = b.block_param(header, U32, ORIGIN);
            b.terminate(
                entry,
                RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
            );

            let body = b.block();
            let exit = b.block();
            let mut_f0 = b.op(
                header,
                OpKind::BorrowView {
                    root: Root::Value(pair_ref),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                    mutable: true,
                },
                REF_MUT_U32,
                ORIGIN,
            );
            let val = b.op(header, OpKind::Deref(mut_f0), U32, ORIGIN);
            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: U32,
                },
                BOOL,
                ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );

            let next_acc = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: val,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            let one = b.op(
                body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let next_i = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
            );
            b.terminate(exit, RTerm::Return(Some(acc)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-LICM verifies");
            assert!(
                !run(&mut func, &table, None, None),
                "Deref of mutable BorrowView helper must not hoist without its def"
            );
            func.verify(&table).expect("post-LICM verifies");
            assert!(func.blocks[header]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(val)));
        }
    }

    fn assert_pre_loop_written_field_does_not_hoist(table: &TypeTable) {
        // 1. `OpKind::Field { base: pair, .. }` where `&mut pair.0` was taken before the loop
        //    (`FLAG_WRITTEN` on `pair`, not directly in `loop_fx.mutated_values`) and written via
        //    `StoreThrough` inside the loop (`!loop_fx.is_memory_clean()`).
        let mut b = builder(vec![U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let init = b.param(U32, ORIGIN);
        let n = b.param(U32, ORIGIN);
        let pair = b.op(
            entry,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![init, init],
            },
            PAIR,
            ORIGIN,
        );
        let f0_mut = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(pair),
                path: vec![Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            ORIGIN,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let header = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        let acc = b.block_param(header, U32, ORIGIN);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
        );

        let body = b.block();
        let exit = b.block();
        let read_f0 = b.op(
            header,
            OpKind::Field {
                base: pair,
                variant: None,
                field: 0,
            },
            U32,
            ORIGIN,
        );
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        b.effect(body, OpKind::StoreThrough { ptr: f0_mut, v: i }, ORIGIN);
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: read_f0,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let mut func = b.finish();
        func.verify(table).expect("pre-LICM verifies");
        assert!(
            !run(&mut func, table, None, None),
            "Field on pre-loop mutably borrowed value must not hoist across loop StoreThrough"
        );
        assert!(func.blocks[header]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(read_f0)));
    }

    fn assert_pre_loop_written_discriminant_does_not_hoist(
        table: &TypeTable,
        maybe_u32: TypeId,
        ref_mut_maybe: TypeId,
    ) {
        // 2. Sibling guard: `OpKind::Discriminant(val)` where `&mut val` was taken before the loop
        //    and overwritten via `StoreThrough` inside the loop.
        let mut b = builder(vec![U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let init = b.param(U32, ORIGIN);
        let n = b.param(U32, ORIGIN);
        let some_v = b.op(
            entry,
            OpKind::Aggregate {
                ty: maybe_u32,
                variant: 1,
                active_field: None,
                fields: vec![init],
            },
            maybe_u32,
            ORIGIN,
        );
        let none_v = b.op(
            entry,
            OpKind::Aggregate {
                ty: maybe_u32,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            maybe_u32,
            ORIGIN,
        );
        let mut_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(some_v),
                path: Vec::new(),
                mutable: true,
            },
            ref_mut_maybe,
            ORIGIN,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let header = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        let acc = b.block_param(header, U32, ORIGIN);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
        );

        let body = b.block();
        let exit = b.block();
        let discr = b.op(header, OpKind::Discriminant(some_v), U32, ORIGIN);
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        b.effect(
            body,
            OpKind::StoreThrough {
                ptr: mut_ref,
                v: none_v,
            },
            ORIGIN,
        );
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: discr,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let mut func = b.finish();
        func.verify(table).expect("pre-LICM verifies");
        assert!(
            !run(&mut func, table, None, None),
            "Discriminant on pre-loop mutably borrowed value must not hoist across loop StoreThrough"
        );
        assert!(func.blocks[header]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(discr)));
    }

    #[test]
    fn field_and_discriminant_of_pre_loop_written_value_do_not_hoist_past_loop_store() {
        let mut table = test_table();
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        const MAYBE_U32: TypeId = TypeId(91);
        const REF_MUT_MAYBE: TypeId = TypeId(92);
        let mut enum_js = base_js(MAYBE_U32);
        enum_js.is_indirect = true;
        enum_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: MAYBE_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 91,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        mires_object::jir::types::VariantDescriptor {
                            name: StrId(11),
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        mires_object::jir::types::VariantDescriptor {
                            name: StrId(12),
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(StrId(13)),
                                ty: U32,
                                offset: 4,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::default(),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: enum_js,
        });
        let mut ref_mut_maybe_js = base_js(REF_MUT_MAYBE);
        ref_mut_maybe_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: REF_MUT_MAYBE,
            name: None,
            kind: TypeKind::Reference {
                pointee: MAYBE_U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).expect("non-zero")),
            js: ref_mut_maybe_js,
        });

        assert_pre_loop_written_field_does_not_hoist(&table);
        assert_pre_loop_written_discriminant_does_not_hoist(&table, MAYBE_U32, REF_MUT_MAYBE);
    }

    struct LicmArenaTypes {
        table: TypeTable,
        node: TypeId,
        ref_mut_slice_node: TypeId,
        vec_node: TypeId,
        ref_mut_vec_node: TypeId,
        arena: TypeId,
        graph: TypeId,
        ref_mut_runtime: TypeId,
    }

    fn licm_arena_types() -> LicmArenaTypes {
        use crate::jir::types::{HeapAllocator, StructCandidate};
        let mut table = test_table();
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let align8 = std::num::NonZeroU64::new(8).unwrap();
        const NODE: TypeId = TypeId(120);
        const SLICE_NODE: TypeId = TypeId(121);
        const REF_MUT_SLICE_NODE: TypeId = TypeId(122);
        const VEC_NODE: TypeId = TypeId(123);
        const REF_MUT_VEC_NODE: TypeId = TypeId(124);
        const ARENA: TypeId = TypeId(125);
        const GRAPH: TypeId = TypeId(126);
        const RUNTIME: TypeId = TypeId(127);
        const REF_MUT_RUNTIME: TypeId = TypeId(128);

        table.insert(TypeDescriptor {
            id: NODE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(20),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(21)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(22)),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: base_js(NODE),
        });
        table.insert(TypeDescriptor {
            id: SLICE_NODE,
            name: None,
            kind: TypeKind::Slice(NODE),
            layout: LayoutFacts::default(),
            js: base_js(SLICE_NODE),
        });
        let mut sjs = base_js(REF_MUT_SLICE_NODE);
        sjs.shape = JsShape::Pointer(PointerForm::FatSlice);
        table.insert(TypeDescriptor {
            id: REF_MUT_SLICE_NODE,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_NODE,
                mutable: true,
            },
            layout: LayoutFacts::sized(16, align8),
            js: sjs,
        });
        table.insert(TypeDescriptor {
            id: VEC_NODE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![NODE],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(23),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: base_js(VEC_NODE),
        });
        for (id, pointee) in [(REF_MUT_VEC_NODE, VEC_NODE), (REF_MUT_RUNTIME, RUNTIME)] {
            let mut rjs = base_js(id);
            rjs.shape = JsShape::Pointer(PointerForm::Thin);
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, align8),
                js: rjs,
            });
        }
        table.insert(TypeDescriptor {
            id: ARENA,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(24),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(StrId(25)),
                        ty: VEC_NODE,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: base_js(ARENA),
        });
        table.insert(TypeDescriptor {
            id: GRAPH,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 4,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(26),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(StrId(27)),
                        ty: ARENA,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: base_js(GRAPH),
        });
        table.insert(TypeDescriptor {
            id: RUNTIME,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 5,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(28),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(StrId(29)),
                        ty: GRAPH,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: base_js(RUNTIME),
        });
        LicmArenaTypes {
            table,
            node: NODE,
            ref_mut_slice_node: REF_MUT_SLICE_NODE,
            vec_node: VEC_NODE,
            ref_mut_vec_node: REF_MUT_VEC_NODE,
            arena: ARENA,
            graph: GRAPH,
            ref_mut_runtime: REF_MUT_RUNTIME,
        }
    }

    #[test]
    fn hoists_nested_arena_native_vec_slice_and_len_across_element_writes() {
        let t = licm_arena_types();
        let mut b = builder(vec![t.ref_mut_runtime, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let rt = b.param(t.ref_mut_runtime, ORIGIN);
        let n = b.param(U32, ORIGIN);
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let c1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );

        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        let acc = b.block_param(header, U32, ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0, c0])));

        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        // Inside loop body: borrow `rt.graph.nodes.slots`, take `NativeVecAsMutSlice`, read
        // `PtrMetadata`, and write element field `slots[i].flags = i`.
        let v_slots = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(rt),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.graph,
                    },
                    Proj::Field {
                        field: 0,
                        ty: t.arena,
                    },
                    Proj::Field {
                        field: 0,
                        ty: t.vec_node,
                    },
                ],
                mutable: true,
            },
            t.ref_mut_vec_node,
            ORIGIN,
        );
        let s_mut = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![v_slots],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
            },
            t.ref_mut_slice_node,
            ORIGIN,
        );
        let len = b.op(
            body,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s_mut,
                ty: t.ref_mut_slice_node,
            },
            U32,
            ORIGIN,
        );
        let p_elem = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(s_mut),
                path: vec![
                    Proj::Deref,
                    Proj::Index(i),
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: true,
            },
            REF_MUT_U32,
            ORIGIN,
        );
        b.effect(body, OpKind::StoreThrough { ptr: p_elem, v: i }, ORIGIN);
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: len,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: c1,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let mut func = b.finish();
        func.verify(&t.table).expect("pre-LICM verifies");
        assert!(
            run(&mut func, &t.table, None, None),
            "LICM must hoist `v_slots`, `NativeVecAsMutSlice`, and `PtrMetadata` across element writes"
        );
        func.verify(&t.table).expect("post-LICM verifies");
        for (name, val) in [("v_slots", v_slots), ("s_mut", s_mut), ("len", len)] {
            assert!(
                func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(val)),
                "{name} must be hoisted into preheader `entry`"
            );
            assert!(
                !func.blocks[body]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(val)),
                "{name} must be removed from loop `body`"
            );
        }
    }

    #[test]
    fn does_not_hoist_nested_arena_across_vec_push_overwrite_or_elem_read_after_write() {
        #[derive(Clone, Copy, Debug)]
        enum Mode {
            VecPush,
            OverwriteVec,
            ElemReadAfterElemWrite,
        }
        let t = licm_arena_types();
        for mode in [
            Mode::VecPush,
            Mode::OverwriteVec,
            Mode::ElemReadAfterElemWrite,
        ] {
            let mut b = builder(vec![t.ref_mut_runtime, U32, t.node, t.vec_node], U32);
            let entry = FuncBuilder::ENTRY;
            let rt = b.param(t.ref_mut_runtime, ORIGIN);
            let n = b.param(U32, ORIGIN);
            let node_val = b.param(t.node, ORIGIN);
            let new_vec = b.param(t.vec_node, ORIGIN);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );

            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let i = b.block_param(header, U32, ORIGIN);
            let acc = b.block_param(header, U32, ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0, c0])));

            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: U32,
                },
                BOOL,
                ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );

            let v_slots = b.op(
                body,
                OpKind::BorrowView {
                    root: Root::Value(rt),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: t.graph,
                        },
                        Proj::Field {
                            field: 0,
                            ty: t.arena,
                        },
                        Proj::Field {
                            field: 0,
                            ty: t.vec_node,
                        },
                    ],
                    mutable: true,
                },
                t.ref_mut_vec_node,
                ORIGIN,
            );
            let s_mut = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Nop,
                    args: vec![v_slots],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
                },
                t.ref_mut_slice_node,
                ORIGIN,
            );
            let len = b.op(
                body,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: s_mut,
                    ty: t.ref_mut_slice_node,
                },
                U32,
                ORIGIN,
            );
            let mut elem_read: Option<ValueId> = None;
            let contrib = match mode {
                Mode::VecPush => {
                    b.effect(
                        body,
                        OpKind::Call {
                            callee: RCallee::Nop,
                            args: vec![v_slots, node_val],
                            track_caller: crate::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                        },
                        ORIGIN,
                    );
                    len
                }
                Mode::OverwriteVec => {
                    b.effect(
                        body,
                        OpKind::StoreThrough {
                            ptr: v_slots,
                            v: new_vec,
                        },
                        ORIGIN,
                    );
                    len
                }
                Mode::ElemReadAfterElemWrite => {
                    let p_w = b.op(
                        body,
                        OpKind::BorrowView {
                            root: Root::Value(s_mut),
                            path: vec![
                                Proj::Deref,
                                Proj::Index(i),
                                Proj::Field { field: 0, ty: U32 },
                            ],
                            mutable: true,
                        },
                        REF_MUT_U32,
                        ORIGIN,
                    );
                    b.effect(body, OpKind::StoreThrough { ptr: p_w, v: i }, ORIGIN);
                    let p_r = b.op(
                        body,
                        OpKind::BorrowView {
                            root: Root::Value(s_mut),
                            path: vec![
                                Proj::Deref,
                                Proj::ConstantIndex {
                                    offset: 0,
                                    min_length: 1,
                                    from_end: false,
                                },
                                Proj::Field { field: 0, ty: U32 },
                            ],
                            mutable: false,
                        },
                        REF_U32,
                        ORIGIN,
                    );
                    let r = b.op(body, OpKind::Deref(p_r), U32, ORIGIN);
                    elem_read = Some(r);
                    r
                }
            };
            let next_acc = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: contrib,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            let next_i = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
            );
            b.terminate(exit, RTerm::Return(Some(acc)));

            let mut func = b.finish();
            func.verify(&t.table).expect("pre-LICM verifies");
            let _ = run(&mut func, &t.table, None, None);
            func.verify(&t.table).expect("post-LICM verifies");
            match mode {
                Mode::VecPush | Mode::OverwriteVec => {
                    assert!(
                        func.blocks[body]
                            .plain_ops
                            .iter()
                            .any(|op| op.result == Some(s_mut))
                            && func.blocks[body]
                                .plain_ops
                                .iter()
                                .any(|op| op.result == Some(len)),
                        "{mode:?}: must NOT hoist `NativeVecAsMutSlice` or `PtrMetadata` out of loop"
                    );
                }
                Mode::ElemReadAfterElemWrite => {
                    let r = elem_read.unwrap();
                    assert!(
                        func.blocks[body]
                            .plain_ops
                            .iter()
                            .any(|op| op.result == Some(r)),
                        "element read `slots[0].flags` must NOT hoist past element write `slots[i].flags = i`"
                    );
                }
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end float Div/Rem and Viewport LICM across Vec::push with negative controls"
    )]
    fn hoists_float_div_rem_and_viewport_math_across_vec_push_while_blocking_int_div_and_target_vec_len(
    ) {
        use crate::jir::origin::CallerLocation;
        use crate::jir::types::{FloatWidth, HeapAllocator, StructCandidate};

        let mut table = test_table();
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        const F64: TypeId = TypeId(40);
        const REF_F64: TypeId = TypeId(41);
        const VIEWPORT: TypeId = TypeId(42);
        const REF_VIEWPORT: TypeId = TypeId(43);
        const VEC_U32: TypeId = TypeId(44);
        const REF_MUT_VEC_U32: TypeId = TypeId(45);
        const UNIT: TypeId = TypeId(46);

        table.insert(TypeDescriptor {
            id: F64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, align8),
            js: base_js(F64),
        });
        let mut rf64_js = base_js(REF_F64);
        rf64_js.shape = JsShape::Pointer(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: REF_F64,
            name: None,
            kind: TypeKind::Reference {
                pointee: F64,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: rf64_js,
        });
        let mut vp_js = base_js(VIEWPORT);
        vp_js.is_indirect = true;
        vp_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: VIEWPORT,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 42,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(40),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(41)),
                            ty: F64,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(42)),
                            ty: F64,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(43)),
                            ty: F64,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, align8),
            js: vp_js,
        });
        let mut rvp_js = base_js(REF_VIEWPORT);
        rvp_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: REF_VIEWPORT,
            name: None,
            kind: TypeKind::Reference {
                pointee: VIEWPORT,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: rvp_js,
        });
        let mut vu_js = base_js(VEC_U32);
        vu_js.is_indirect = true;
        vu_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: VEC_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 44,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(44),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: vu_js,
        });
        let mut rvu_js = base_js(REF_MUT_VEC_U32);
        rvu_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: REF_MUT_VEC_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: VEC_U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: rvu_js,
        });
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
            js: base_js(UNIT),
        });

        let mut b = builder(vec![REF_VIEWPORT, REF_MUT_VEC_U32, U32, U32], F64);
        let entry = FuncBuilder::ENTRY;
        let vp = b.param(REF_VIEWPORT, ORIGIN);
        let out_vec = b.param(REF_MUT_VEC_U32, ORIGIN);
        let n = b.param(U32, ORIGIN);
        let denom = b.param(U32, ORIGIN);
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let c1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let f0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W64,
            }),
            F64,
            ORIGIN,
        );

        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        let acc = b.block_param(header, F64, ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0, f0])));

        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        let px = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(vp),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: F64 }],
                mutable: false,
            },
            REF_F64,
            ORIGIN,
        );
        let vx = b.op(body, OpKind::Deref(px), F64, ORIGIN);
        let py = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(vp),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: F64 }],
                mutable: false,
            },
            REF_F64,
            ORIGIN,
        );
        let vy = b.op(body, OpKind::Deref(py), F64, ORIGIN);
        let pz = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(vp),
                path: vec![Proj::Deref, Proj::Field { field: 2, ty: F64 }],
                mutable: false,
            },
            REF_F64,
            ORIGIN,
        );
        let vz = b.op(body, OpKind::Deref(pz), F64, ORIGIN);
        let neg_x = b.op(
            body,
            OpKind::Unary {
                op: UnaryOp::Neg,
                v: vx,
                ty: F64,
            },
            F64,
            ORIGIN,
        );
        let fdiv = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Div,
                l: neg_x,
                r: vz,
                ty: F64,
            },
            F64,
            ORIGIN,
        );
        let frem = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Rem,
                l: vy,
                r: vz,
                ty: F64,
            },
            F64,
            ORIGIN,
        );
        let idiv = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Div,
                l: n,
                r: denom,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let out_len = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 100,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![out_vec],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            ORIGIN,
        );
        let push_val = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idiv,
                r: out_len,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 101,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![out_vec, push_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            ORIGIN,
        );
        let step_f = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: fdiv,
                r: frem,
                ty: F64,
            },
            F64,
            ORIGIN,
        );
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: step_f,
                ty: F64,
            },
            F64,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: c1,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let mut func = b.finish();
        func.verify(&table).expect("pre-LICM verifies");
        // Fail-closed negative control: with a custom allocator (or unknown allocator), Vec::push
        // may run arbitrary user allocator code so viewport reads MUST NOT hoist.
        let mut func_custom_alloc = func.clone();
        let mut fe_custom = FieldEffects::default();
        fe_custom.closed_world = false;
        fe_custom.has_custom_allocator = true;
        let _ =
            run_with_field_effects(&mut func_custom_alloc, &table, None, None, Some(&fe_custom));
        func_custom_alloc
            .verify(&table)
            .expect("custom-alloc post-LICM verifies");
        assert!(
            func_custom_alloc.blocks[body]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(vx)),
            "custom global allocator MUST block hoisting viewport load across Vec::push"
        );

        // Positive: with default global allocator (`has_custom_allocator == false`), viewport loads
        // and float Div/Rem hoist cleanly across `NativeVecPush`, while `idiv` and `out_len` stay!
        let mut fe_default_alloc = FieldEffects::default();
        fe_default_alloc.closed_world = false;
        fe_default_alloc.has_custom_allocator = false;
        assert!(run_with_field_effects(
            &mut func,
            &table,
            None,
            None,
            Some(&fe_default_alloc),
        ));
        func.verify(&table).expect("post-LICM verifies");

        for (name, val) in [
            ("vx", vx),
            ("vy", vy),
            ("vz", vz),
            ("neg_x", neg_x),
            ("fdiv", fdiv),
            ("frem", frem),
        ] {
            assert!(
                func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(val)),
                "{name} must hoist out of loop across Vec::push"
            );
        }
        assert!(
            func.blocks[body]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(idiv)),
            "integer Div may trap and MUST stay inside loop"
        );
        assert!(
            func.blocks[body]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(out_len)),
            "out_vec.len() mutated by Vec::push MUST stay inside loop"
        );
    }

    #[test]
    fn field_effects_hoists_slot_immutable_borrow_and_disjoint_vec_across_call_and_fails_closed() {
        use crate::analysis::field_effects::{FieldEffects, FnEffectSummary, VecResizeEffect};
        use crate::jir::origin::CallerLocation;
        use crate::jir::repr::{CallLikeThrowingOpKind, InvokeOp};

        let t = licm_arena_types();
        let mut interns = Interns::new();
        for desc in t.table.iter() {
            interns.intern_type(desc.clone());
        }
        let s_other = interns.intern_str("callee_resizes_other");
        let s_nodes = interns.intern_str("callee_resizes_nodes");
        let runtime_ty = t.table.pointee(t.ref_mut_runtime).expect("Runtime pointee");

        let mut fe = FieldEffects::default();
        fe.closed_world = true;
        fe.has_custom_allocator = false;
        fe.slot_immutable_fields.insert((runtime_ty, 0));
        fe.slot_immutable_fields.insert((t.graph, 0));
        fe.slot_immutable_fields.insert((t.arena, 0));

        let mut eff_other = FnEffectSummary::empty();
        eff_other.vec_resize = VecResizeEffect::Known(BTreeSet::from([TypeId(999)]));
        fe.fn_effects
            .insert("callee_resizes_other".to_owned().into(), eff_other);
        let mut eff_nodes = FnEffectSummary::empty();
        eff_nodes.vec_resize = VecResizeEffect::Known(BTreeSet::from([t.vec_node]));
        fe.fn_effects
            .insert("callee_resizes_nodes".to_owned().into(), eff_nodes);

        #[derive(Clone, Copy)]
        enum Mode {
            DisjointCall,
            SameVecCall,
            InLoopInvokeUnwind,
        }

        for mode in [
            Mode::DisjointCall,
            Mode::SameVecCall,
            Mode::InLoopInvokeUnwind,
        ] {
            let mut b = builder(vec![t.ref_mut_runtime, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let rt = b.param(t.ref_mut_runtime, ORIGIN);
            let n = b.param(U32, ORIGIN);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );

            let header = b.block();
            let body = b.block();
            let cont = b.block();
            let exit = b.block();
            let i = b.block_param(header, U32, ORIGIN);
            let acc = b.block_param(header, U32, ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0, c0])));

            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: U32,
                },
                BOOL,
                ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );

            let v_slots = b.op(
                body,
                OpKind::BorrowView {
                    root: Root::Value(rt),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: t.graph,
                        },
                        Proj::Field {
                            field: 0,
                            ty: t.arena,
                        },
                        Proj::Field {
                            field: 0,
                            ty: t.vec_node,
                        },
                    ],
                    mutable: true,
                },
                t.ref_mut_vec_node,
                ORIGIN,
            );
            let s_mut = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 201,
                            },
                            instantiation: 0,
                        },
                        link_name: StrId(0),
                    },
                    args: vec![v_slots],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
                },
                t.ref_mut_slice_node,
                ORIGIN,
            );
            let len = b.op(
                body,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: s_mut,
                    ty: t.ref_mut_slice_node,
                },
                U32,
                ORIGIN,
            );
            let call_name = match mode {
                Mode::DisjointCall | Mode::InLoopInvokeUnwind => s_other,
                Mode::SameVecCall => s_nodes,
            };
            let call_callee = RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 202,
                    },
                    instantiation: 0,
                },
                link_name: call_name,
            };
            if matches!(mode, Mode::InLoopInvokeUnwind) {
                let norm_blk = b.block();
                let unwind_blk = b.block();
                b.terminate(
                    body,
                    RTerm::Invoke {
                        op: Box::new(InvokeOp::call_like(
                            None,
                            ORIGIN,
                            CallLikeThrowingOpKind::Call {
                                callee: call_callee,
                                args: vec![rt],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                        )),
                        normal: BlockTarget::bare(norm_blk),
                        unwind: BlockTarget::bare(unwind_blk),
                    },
                );
                b.terminate(norm_blk, RTerm::Goto(BlockTarget::bare(cont)));
                b.terminate(unwind_blk, RTerm::Goto(BlockTarget::bare(cont)));
            } else {
                b.effect(
                    body,
                    OpKind::Call {
                        callee: call_callee,
                        args: vec![rt],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    ORIGIN,
                );
                b.terminate(body, RTerm::Goto(BlockTarget::bare(cont)));
            }

            let next_acc = b.op(
                cont,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: len,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            let next_i = b.op(
                cont,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            b.terminate(
                cont,
                RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
            );
            b.terminate(exit, RTerm::Return(Some(acc)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre-LICM verifies");
            let changed =
                run_with_field_effects(&mut func, &interns.types, Some(&interns), None, Some(&fe));
            func.verify(&interns.types).expect("post-LICM verifies");

            match mode {
                Mode::DisjointCall => {
                    assert!(changed, "disjoint callee must allow hoisting");
                    for (name, val) in [("v_slots", v_slots), ("s_mut", s_mut), ("len", len)] {
                        assert!(
                            func.blocks[entry]
                                .plain_ops
                                .iter()
                                .any(|op| op.result == Some(val)),
                            "{name} must hoist to preheader across disjoint callee"
                        );
                    }
                }
                Mode::SameVecCall | Mode::InLoopInvokeUnwind => {
                    assert!(
                        func.blocks[body]
                            .plain_ops
                            .iter()
                            .any(|op| op.result == Some(s_mut))
                            && func.blocks[body]
                                .plain_ops
                                .iter()
                                .any(|op| op.result == Some(len)),
                        "same-Vec resize or in-loop Invoke unwind MUST NOT hoist Vec slice/len"
                    );
                }
            }
        }
    }

    fn make_nested_vec_runtime_table() -> TypeTable {
        use crate::jir::types::{HeapAllocator, StructCandidate};

        const VEC_U32: TypeId = TypeId(220);
        const REF_MUT_VEC_U32: TypeId = TypeId(221);
        const REF_VEC_U32: TypeId = TypeId(222);
        const SLICE_U32: TypeId = TypeId(223);
        const REF_SLICE_U32: TypeId = TypeId(224);
        const GRAPH2: TypeId = TypeId(225);
        const REF_MUT_GRAPH2: TypeId = TypeId(226);
        const RUNTIME2: TypeId = TypeId(227);
        const RAW_MUT_VEC_U32: TypeId = TypeId(228);

        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let align8 = std::num::NonZeroU64::new(8).unwrap();
        let mut table = test_table();
        let mut vec_js = base_js(VEC_U32);
        vec_js.is_indirect = true;
        vec_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: VEC_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 1,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(40),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: vec_js,
        });
        table.insert(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::default(),
            js: base_js(SLICE_U32),
        });
        for (id, pointee, form, mutable) in [
            (REF_MUT_VEC_U32, VEC_U32, PointerForm::Thin, true),
            (REF_VEC_U32, VEC_U32, PointerForm::Thin, false),
            (REF_SLICE_U32, SLICE_U32, PointerForm::FatSlice, false),
            (REF_MUT_GRAPH2, GRAPH2, PointerForm::Thin, true),
        ] {
            let mut rjs = base_js(id);
            rjs.shape = JsShape::Pointer(form);
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(
                    if form == PointerForm::FatSlice { 16 } else { 8 },
                    align8,
                ),
                js: rjs,
            });
        }
        let mut raw_js = base_js(RAW_MUT_VEC_U32);
        raw_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: RAW_MUT_VEC_U32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: VEC_U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, align8),
            js: raw_js,
        });
        let mut graph_js = base_js(GRAPH2);
        graph_js.is_indirect = true;
        graph_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: GRAPH2,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(41),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(42)),
                            ty: VEC_U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(43)),
                            ty: VEC_U32,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, align4),
            js: graph_js,
        });
        let mut rt_js = base_js(RUNTIME2);
        rt_js.is_indirect = true;
        rt_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: RUNTIME2,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(44),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(StrId(45)),
                        ty: GRAPH2,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, align4),
            js: rt_js,
        });
        table
    }

    #[derive(Clone, Copy)]
    enum CellFieldLicmMode {
        DisjointSiblingPush,
        SameFieldPush,
        AncestorMutBorrow,
        RawViewSibling,
        WholeCellStore,
    }

    fn emit_cell_field_licm_mutation(
        b: &mut FuncBuilder,
        body: RBlockId,
        rt_cell: CellId,
        rt_init: ValueId,
        i: ValueId,
        mode: CellFieldLicmMode,
    ) {
        use crate::jir::origin::CallerLocation;

        const VEC_U32: TypeId = TypeId(220);
        const REF_MUT_VEC_U32: TypeId = TypeId(221);
        const GRAPH2: TypeId = TypeId(225);
        const REF_MUT_GRAPH2: TypeId = TypeId(226);
        const RAW_MUT_VEC_U32: TypeId = TypeId(228);

        match mode {
            CellFieldLicmMode::DisjointSiblingPush | CellFieldLicmMode::SameFieldPush => {
                let target_field = if matches!(mode, CellFieldLicmMode::DisjointSiblingPush) {
                    1
                } else {
                    0
                };
                let target_vec = b.op(
                    body,
                    OpKind::BorrowView {
                        root: Root::Cell(rt_cell),
                        path: vec![
                            Proj::Field {
                                field: 0,
                                ty: GRAPH2,
                            },
                            Proj::Field {
                                field: target_field,
                                ty: VEC_U32,
                            },
                        ],
                        mutable: true,
                    },
                    REF_MUT_VEC_U32,
                    ORIGIN,
                );
                b.effect(
                    body,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 3,
                                    local_hash: 201,
                                },
                                instantiation: 0,
                            },
                            link_name: StrId(1),
                        },
                        args: vec![target_vec, i],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                    },
                    ORIGIN,
                );
            }
            CellFieldLicmMode::AncestorMutBorrow => {
                let _graph_mut = b.op(
                    body,
                    OpKind::BorrowView {
                        root: Root::Cell(rt_cell),
                        path: vec![Proj::Field {
                            field: 0,
                            ty: GRAPH2,
                        }],
                        mutable: true,
                    },
                    REF_MUT_GRAPH2,
                    ORIGIN,
                );
            }
            CellFieldLicmMode::RawViewSibling => {
                let _raw = b.op(
                    body,
                    OpKind::RawView {
                        root: Root::Cell(rt_cell),
                        path: vec![
                            Proj::Field {
                                field: 0,
                                ty: GRAPH2,
                            },
                            Proj::Field {
                                field: 1,
                                ty: VEC_U32,
                            },
                        ],
                        mutable: true,
                    },
                    RAW_MUT_VEC_U32,
                    ORIGIN,
                );
            }
            CellFieldLicmMode::WholeCellStore => {
                b.effect(
                    body,
                    OpKind::CellStore {
                        cell: rt_cell,
                        v: rt_init,
                    },
                    ORIGIN,
                );
            }
        }
    }

    fn run_nested_vec_cell_case(
        table: &TypeTable,
        fe: &crate::analysis::field_effects::FieldEffects,
        mode: CellFieldLicmMode,
    ) {
        use crate::jir::origin::CallerLocation;

        const VEC_U32: TypeId = TypeId(220);
        const REF_VEC_U32: TypeId = TypeId(222);
        const REF_SLICE_U32: TypeId = TypeId(224);
        const GRAPH2: TypeId = TypeId(225);
        const RUNTIME2: TypeId = TypeId(227);

        let mut b = builder(vec![RUNTIME2, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let rt_init = b.param(RUNTIME2, ORIGIN);
        let n = b.param(U32, ORIGIN);
        let rt_cell = b.cell(RUNTIME2, false, ORIGIN);
        b.effect(entry, OpKind::CellAlloc(rt_cell), ORIGIN);
        b.effect(
            entry,
            OpKind::CellStore {
                cell: rt_cell,
                v: rt_init,
            },
            ORIGIN,
        );
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let c1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );

        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        let acc = b.block_param(header, U32, ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0, c0])));

        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        // Read `rt.graph.nodes` (`Field(0), Field(0)`).
        let nodes_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(rt_cell),
                path: vec![
                    Proj::Field {
                        field: 0,
                        ty: GRAPH2,
                    },
                    Proj::Field {
                        field: 0,
                        ty: VEC_U32,
                    },
                ],
                mutable: false,
            },
            REF_VEC_U32,
            ORIGIN,
        );
        let nodes_slice = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 200,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![nodes_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            REF_SLICE_U32,
            ORIGIN,
        );
        let nodes_len = b.op(
            body,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: nodes_slice,
                ty: REF_SLICE_U32,
            },
            U32,
            ORIGIN,
        );

        emit_cell_field_licm_mutation(&mut b, body, rt_cell, rt_init, i, mode);

        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: nodes_len,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: c1,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let mut func = b.finish();
        func.verify(table).expect("pre-LICM verifies");
        let changed = run_with_field_effects(&mut func, table, None, None, Some(fe));
        func.verify(table).expect("post-LICM verifies");

        match mode {
            CellFieldLicmMode::DisjointSiblingPush => {
                assert!(changed, "disjoint sibling push must allow hoisting");
                for (name, val) in [
                    ("nodes_ref", nodes_ref),
                    ("nodes_slice", nodes_slice),
                    ("nodes_len", nodes_len),
                ] {
                    assert!(
                        func.blocks[entry]
                            .plain_ops
                            .iter()
                            .any(|op| op.result == Some(val)),
                        "{name} must hoist across disjoint rt.graph.siblings.push"
                    );
                }
            }
            CellFieldLicmMode::SameFieldPush
            | CellFieldLicmMode::AncestorMutBorrow
            | CellFieldLicmMode::RawViewSibling
            | CellFieldLicmMode::WholeCellStore => {
                assert!(
                    func.blocks[body]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(nodes_ref))
                        && func.blocks[body]
                            .plain_ops
                            .iter()
                            .any(|op| op.result == Some(nodes_slice)),
                    "same-field, ancestor &mut, RawView, or CellStore MUST block hoisting"
                );
            }
        }
    }

    #[test]
    fn field_sensitive_written_cells_hoists_disjoint_sibling_vec_and_fails_closed() {
        let table = make_nested_vec_runtime_table();
        let mut fe = crate::analysis::field_effects::FieldEffects::default();
        fe.closed_world = false;
        fe.has_custom_allocator = false;
        for mode in [
            CellFieldLicmMode::DisjointSiblingPush,
            CellFieldLicmMode::SameFieldPush,
            CellFieldLicmMode::AncestorMutBorrow,
            CellFieldLicmMode::RawViewSibling,
            CellFieldLicmMode::WholeCellStore,
        ] {
            run_nested_vec_cell_case(&table, &fe, mode);
        }
    }

    struct FreezeLicmIds {
        u32_ty: TypeId,
        bool_ty: TypeId,
        unsafe_cell_u32: TypeId,
        cell_u32: TypeId,
        ref_cell_u32: TypeId,
        freeze_struct: TypeId,
        elem_struct: TypeId,
        union_with_cell: TypeId,
        rc_elem: TypeId,
        ref_u32: TypeId,
        ref_cell_val: TypeId,
        ref_unsafe_cell: TypeId,
        ref_freeze: TypeId,
        mut_ref_freeze: TypeId,
        raw_const_freeze: TypeId,
        raw_const_u32: TypeId,
        ref_elem: TypeId,
        ref_union: TypeId,
        ref_rc_elem: TypeId,
        opaque_callee: RCallee,
    }

    fn intern_freeze_licm_cells(interns: &mut Interns, ids: &FreezeLicmIds) {
        use crate::jir::types::{FieldIdx, StructCandidate, TransparentField};

        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let f_value = interns.intern_str("value");
        let f_borrow = interns.intern_str("borrow");

        let mut uc_js = base_js(ids.u32_ty);
        uc_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: ids.u32_ty,
        });
        uc_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        let uc_full = interns.intern_str("core::cell::UnsafeCell<u32>");
        let uc_short = interns.intern_str("UnsafeCell");
        interns.intern_type(TypeDescriptor {
            id: ids.unsafe_cell_u32,
            name: Some(uc_full),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 401,
                },
                args: vec![ids.u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: uc_short,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: ids.u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: uc_js,
        });

        let mut cell_js = base_js(ids.u32_ty);
        cell_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: ids.unsafe_cell_u32,
        });
        cell_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        let cell_full = interns.intern_str("core::cell::Cell<u32>");
        let cell_short = interns.intern_str("Cell");
        interns.intern_type(TypeDescriptor {
            id: ids.cell_u32,
            name: Some(cell_full),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 402,
                },
                args: vec![ids.u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: cell_short,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: ids.unsafe_cell_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: cell_js,
        });

        let mut refcell_js = base_js(ids.ref_cell_u32);
        refcell_js.is_indirect = true;
        refcell_js.needs_clone = true;
        let refcell_meta = StructMeta {
            candidate: StructCandidate::RefCell,
            ..StructMeta::default()
        };
        let refcell_name = interns.intern_str("RefCell");
        interns.intern_type(TypeDescriptor {
            id: ids.ref_cell_u32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 403,
                },
                args: vec![ids.u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: refcell_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_borrow),
                            ty: ids.cell_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_value),
                            ty: ids.unsafe_cell_u32,
                            offset: 4,
                        },
                    ]),
                    meta: refcell_meta,
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: refcell_js,
        });
    }

    fn intern_freeze_licm_structs(interns: &mut Interns, ids: &FreezeLicmIds) {
        use crate::jir::types::{HeapAllocator, StructCandidate};

        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        let f_x = interns.intern_str("x");
        let f_y = interns.intern_str("y");
        let f_cache = interns.intern_str("cache");
        let f_cell = interns.intern_str("cell");
        let f_c = interns.intern_str("c");
        let f_ptr = interns.intern_str("ptr");

        let mut fs_js = base_js(ids.freeze_struct);
        fs_js.is_indirect = true;
        fs_js.needs_clone = true;
        fs_js.is_freeze = true;
        let fs_name = interns.intern_str("FreezeStruct");
        interns.intern_type(TypeDescriptor {
            id: ids.freeze_struct,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 404,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: fs_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_x),
                            ty: ids.u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_y),
                            ty: ids.u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: fs_js,
        });

        let mut elem_js = base_js(ids.elem_struct);
        elem_js.is_indirect = true;
        elem_js.needs_clone = true;
        let elem_name = interns.intern_str("Element");
        interns.intern_type(TypeDescriptor {
            id: ids.elem_struct,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 405,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: elem_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_x),
                            ty: ids.u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_cache),
                            ty: ids.ref_cell_u32,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_cell),
                            ty: ids.cell_u32,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align4),
            js: elem_js,
        });

        let mut union_js = base_js(ids.union_with_cell);
        union_js.is_indirect = true;
        union_js.needs_clone = true;
        let union_name = interns.intern_str("CellUnion");
        interns.intern_type(TypeDescriptor {
            id: ids.union_with_cell,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 406,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: union_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_x),
                            ty: ids.u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_c),
                            ty: ids.unsafe_cell_u32,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: union_js,
        });

        let mut rc_js = base_js(ids.rc_elem);
        rc_js.is_indirect = true;
        rc_js.is_freeze = true;
        let rc_meta = StructMeta {
            candidate: StructCandidate::Rc(HeapAllocator::Global),
            ..StructMeta::default()
        };
        let rc_name = interns.intern_str("Rc");
        interns.intern_type(TypeDescriptor {
            id: ids.rc_elem,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 407,
                },
                args: vec![ids.elem_struct],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: rc_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_ptr),
                        ty: ids.ref_elem,
                        offset: 0,
                    }]),
                    meta: rc_meta,
                },
            },
            layout: LayoutFacts::sized(8, align8),
            js: rc_js,
        });
    }

    fn make_freeze_shared_licm_interns() -> (Interns, FreezeLicmIds) {
        let mut interns = Interns::new();
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        let ids = FreezeLicmIds {
            u32_ty: TypeId(401),
            bool_ty: TypeId(402),
            unsafe_cell_u32: TypeId(403),
            cell_u32: TypeId(404),
            ref_cell_u32: TypeId(405),
            freeze_struct: TypeId(406),
            elem_struct: TypeId(407),
            union_with_cell: TypeId(408),
            rc_elem: TypeId(409),
            ref_u32: TypeId(410),
            ref_cell_val: TypeId(411),
            ref_unsafe_cell: TypeId(412),
            ref_freeze: TypeId(413),
            mut_ref_freeze: TypeId(414),
            raw_const_freeze: TypeId(415),
            raw_const_u32: TypeId(416),
            ref_elem: TypeId(417),
            ref_union: TypeId(418),
            ref_rc_elem: TypeId(419),
            opaque_callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 902,
                    },
                    instantiation: 0,
                },
                link_name: interns.intern_str("opaque_loop_call"),
            },
        };

        let mut u32_js = base_js(ids.u32_ty);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        u32_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: ids.u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });

        let mut bool_js = base_js(ids.bool_ty);
        bool_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: ids.bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: bool_js,
        });

        intern_freeze_licm_cells(&mut interns, &ids);
        intern_freeze_licm_structs(&mut interns, &ids);

        for (id, pointee, form, mutable) in [
            (ids.ref_u32, ids.u32_ty, PointerForm::Slot, false),
            (ids.ref_cell_val, ids.cell_u32, PointerForm::Slot, false),
            (
                ids.ref_unsafe_cell,
                ids.unsafe_cell_u32,
                PointerForm::Slot,
                false,
            ),
            (ids.ref_freeze, ids.freeze_struct, PointerForm::Thin, false),
            (
                ids.mut_ref_freeze,
                ids.freeze_struct,
                PointerForm::Thin,
                true,
            ),
            (ids.ref_elem, ids.elem_struct, PointerForm::Thin, false),
            (ids.ref_union, ids.union_with_cell, PointerForm::Thin, false),
            (ids.ref_rc_elem, ids.rc_elem, PointerForm::Thin, false),
        ] {
            let mut js = base_js(id);
            js.shape = JsShape::Pointer(form);
            js.is_freeze = true;
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(8, align8),
                js,
            });
        }
        for (id, pointee, form) in [
            (ids.raw_const_freeze, ids.freeze_struct, PointerForm::Thin),
            (ids.raw_const_u32, ids.u32_ty, PointerForm::Slot),
        ] {
            let mut js = base_js(id);
            js.shape = JsShape::Pointer(form);
            js.is_freeze = true;
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align8),
                js,
            });
        }
        (interns, ids)
    }

    struct FreezeLicmLoop {
        b: FuncBuilder,
        p: ValueId,
        header: RBlockId,
        body: RBlockId,
        i: ValueId,
        acc: ValueId,
        c1: ValueId,
    }

    impl FreezeLicmLoop {
        fn new(t: &FreezeLicmIds, param_ty: TypeId) -> Self {
            let mut b = builder(vec![param_ty, t.u32_ty], t.u32_ty);
            let entry = FuncBuilder::ENTRY;
            let p = b.param(param_ty, ORIGIN);
            let n = b.param(t.u32_ty, ORIGIN);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t.u32_ty,
                ORIGIN,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t.u32_ty,
                ORIGIN,
            );
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let i = b.block_param(header, t.u32_ty, ORIGIN);
            let acc = b.block_param(header, t.u32_ty, ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0, c0])));
            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: t.u32_ty,
                },
                t.bool_ty,
                ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: t.bool_ty,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );
            b.terminate(exit, RTerm::Return(Some(acc)));
            Self {
                b,
                p,
                header,
                body,
                i,
                acc,
                c1,
            }
        }

        fn finish(mut self, t: &FreezeLicmIds, val: ValueId) -> Func {
            let next_acc = self.b.op(
                self.body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: self.acc,
                    r: val,
                    ty: t.u32_ty,
                },
                t.u32_ty,
                ORIGIN,
            );
            let next_i = self.b.op(
                self.body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: self.i,
                    r: self.c1,
                    ty: t.u32_ty,
                },
                t.u32_ty,
                ORIGIN,
            );
            self.b.terminate(
                self.body,
                RTerm::Goto(BlockTarget::new(self.header, vec![next_i, next_acc])),
            );
            self.b.finish()
        }
    }

    #[test]
    fn licm_hoists_freeze_shared_ref_sibling_field_and_native_rc_deref_across_opaque_call() {
        use crate::jir::origin::CallerLocation;

        let (interns, t) = make_freeze_shared_licm_interns();
        let entry = FuncBuilder::ENTRY;

        // 1. `&FreezeStruct`: `r.x` hoists across opaque `Call(r)`.
        let mut lp = FreezeLicmLoop::new(&t, t.ref_freeze);
        let px = lp.b.op(
            lp.body,
            OpKind::BorrowView {
                root: Root::Value(lp.p),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.u32_ty,
                    },
                ],
                mutable: false,
            },
            t.ref_u32,
            ORIGIN,
        );
        let vx = lp.b.op(lp.body, OpKind::Deref(px), t.u32_ty, ORIGIN);
        lp.b.effect(
            lp.body,
            OpKind::Call {
                callee: t.opaque_callee,
                args: vec![lp.p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ORIGIN,
        );
        let mut func = lp.finish(&t, vx);
        func.verify(&interns.types).expect("pre-LICM verifies");
        assert!(run(&mut func, &interns.types, Some(&interns), None));
        func.verify(&interns.types).expect("post-LICM verifies");
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(vx)),
            "r.x on &FreezeStruct must hoist across opaque call"
        );

        // 2. `&Element` (`!Freeze` struct with sibling `RefCell`/`Cell`): hoists `r.x` (`Freeze`)
        //    across opaque `Call(r)` while keeping `r.cell` (`!Freeze`) inside `body`.
        let mut lp = FreezeLicmLoop::new(&t, t.ref_elem);
        let body = lp.body;
        let px = lp.b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(lp.p),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.u32_ty,
                    },
                ],
                mutable: false,
            },
            t.ref_u32,
            ORIGIN,
        );
        let vx = lp.b.op(body, OpKind::Deref(px), t.u32_ty, ORIGIN);
        let pc = lp.b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(lp.p),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 2,
                        ty: t.cell_u32,
                    },
                ],
                mutable: false,
            },
            t.ref_cell_val,
            ORIGIN,
        );
        let vc = lp.b.op(body, OpKind::Deref(pc), t.cell_u32, ORIGIN);
        lp.b.effect(
            body,
            OpKind::Call {
                callee: t.opaque_callee,
                args: vec![lp.p, vc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ORIGIN,
        );
        let mut func = lp.finish(&t, vx);
        func.verify(&interns.types).expect("pre-LICM verifies");
        assert!(run(&mut func, &interns.types, Some(&interns), None));
        func.verify(&interns.types).expect("post-LICM verifies");
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(vx)),
            "Freeze field r.x on &Element (with sibling RefCell) must hoist across opaque call"
        );
        assert!(
            func.blocks[body]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(vc)),
            "!Freeze field r.cell on &Element must stay inside loop"
        );

        // 3. `NativeRcDeref(&rc)` AND downstream `e.x` both cascade out across opaque `Call(e)`.
        let mut lp = FreezeLicmLoop::new(&t, t.ref_rc_elem);
        let elem = lp.b.op(
            lp.body,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![lp.p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
            },
            t.ref_elem,
            ORIGIN,
        );
        let px = lp.b.op(
            lp.body,
            OpKind::BorrowView {
                root: Root::Value(elem),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.u32_ty,
                    },
                ],
                mutable: false,
            },
            t.ref_u32,
            ORIGIN,
        );
        let vx = lp.b.op(lp.body, OpKind::Deref(px), t.u32_ty, ORIGIN);
        lp.b.effect(
            lp.body,
            OpKind::Call {
                callee: t.opaque_callee,
                args: vec![elem],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ORIGIN,
        );
        let mut func = lp.finish(&t, vx);
        func.verify(&interns.types).expect("pre-LICM verifies");
        assert!(run(&mut func, &interns.types, Some(&interns), None));
        func.verify(&interns.types).expect("post-LICM verifies");
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(elem))
                && func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(vx)),
            "NativeRcDeref(&rc) and downstream Freeze field load must both hoist across opaque call"
        );
    }

    #[test]
    fn licm_freeze_shared_ref_fails_closed_on_unsafe_cell_mut_ref_raw_union_and_local_cell() {
        use crate::jir::origin::CallerLocation;

        let (interns, t) = make_freeze_shared_licm_interns();
        let entry = FuncBuilder::ENTRY;

        #[derive(Clone, Copy)]
        enum NegKind {
            UnsafeCellField,
            MutRef,
            RawConstPtr,
            UnionWithCell,
            MutatedLocalCell,
        }

        for kind in [
            NegKind::UnsafeCellField,
            NegKind::MutRef,
            NegKind::RawConstPtr,
            NegKind::UnionWithCell,
            NegKind::MutatedLocalCell,
        ] {
            let param_ty = match kind {
                NegKind::UnsafeCellField => t.ref_unsafe_cell,
                NegKind::MutRef => t.mut_ref_freeze,
                NegKind::RawConstPtr => t.raw_const_freeze,
                NegKind::UnionWithCell => t.ref_union,
                NegKind::MutatedLocalCell => t.freeze_struct,
            };
            let mut lp = FreezeLicmLoop::new(&t, param_ty);
            let body = lp.body;
            let cell = matches!(kind, NegKind::MutatedLocalCell).then(|| {
                let c = lp.b.cell(t.freeze_struct, false, ORIGIN);
                lp.b.effect(entry, OpKind::CellAlloc(c), ORIGIN);
                lp.b.effect(entry, OpKind::CellStore { cell: c, v: lp.p }, ORIGIN);
                c
            });
            let ptr = match kind {
                NegKind::RawConstPtr => lp.b.op(
                    body,
                    OpKind::RawView {
                        root: Root::Value(lp.p),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: t.u32_ty,
                            },
                        ],
                        mutable: false,
                    },
                    t.raw_const_u32,
                    ORIGIN,
                ),
                NegKind::MutatedLocalCell => lp.b.op(
                    body,
                    OpKind::BorrowView {
                        root: Root::Cell(cell.expect("cell")),
                        path: vec![Proj::Field {
                            field: 0,
                            ty: t.u32_ty,
                        }],
                        mutable: false,
                    },
                    t.ref_u32,
                    ORIGIN,
                ),
                NegKind::UnsafeCellField | NegKind::MutRef | NegKind::UnionWithCell => lp.b.op(
                    body,
                    OpKind::BorrowView {
                        root: Root::Value(lp.p),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: t.u32_ty,
                            },
                        ],
                        mutable: false,
                    },
                    t.ref_u32,
                    ORIGIN,
                ),
            };
            let val = lp.b.op(body, OpKind::Deref(ptr), t.u32_ty, ORIGIN);
            if let Some(c) = cell {
                let mut_c = lp.b.op(
                    body,
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: Vec::new(),
                        mutable: true,
                    },
                    t.mut_ref_freeze,
                    ORIGIN,
                );
                lp.b.effect(
                    body,
                    OpKind::Call {
                        callee: t.opaque_callee,
                        args: vec![mut_c],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    ORIGIN,
                );
            } else {
                lp.b.effect(
                    body,
                    OpKind::Call {
                        callee: t.opaque_callee,
                        args: vec![lp.p],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    ORIGIN,
                );
            }
            let mut func = lp.finish(&t, val);
            func.verify(&interns.types).expect("pre-LICM verifies");
            assert!(
                !run(&mut func, &interns.types, Some(&interns), None),
                "negative LICM case must not hoist any op out of loop"
            );
            func.verify(&interns.types).expect("post-LICM verifies");
            assert!(
                func.blocks[body]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(val)),
                "negative LICM case must keep Deref inside loop body"
            );
        }
    }

    #[test]
    fn licm_hoists_chained_indirect_freeze_fields_and_fails_closed_on_mut_ref() {
        use crate::jir::origin::CallerLocation;

        let (mut interns, t) = make_freeze_shared_licm_interns();
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");

        // `StatesVec { buf: u32, len: u32 }` (indirect, Freeze)
        // `Schema { states: StatesVec, cache: RefCell<u32> }` (indirect, !Freeze due to sibling RefCell)
        const STATES_VEC: TypeId = TypeId(450);
        const SCHEMA: TypeId = TypeId(451);
        const REF_SCHEMA: TypeId = TypeId(452);
        const MUT_REF_SCHEMA: TypeId = TypeId(453);

        let f_buf = interns.intern_str("buf");
        let f_len = interns.intern_str("len");
        let f_states = interns.intern_str("states");
        let f_cache = interns.intern_str("cache");
        let states_name = interns.intern_str("StatesVec");
        let schema_name = interns.intern_str("Schema");

        let mut sv_js = base_js(STATES_VEC);
        sv_js.is_indirect = true;
        sv_js.needs_clone = true;
        sv_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: STATES_VEC,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 450,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: states_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_buf),
                            ty: t.u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_len),
                            ty: t.u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: sv_js,
        });

        let mut schema_js = base_js(SCHEMA);
        schema_js.is_indirect = true;
        schema_js.needs_clone = true;
        schema_js.is_freeze = false; // sibling RefCell field makes outer Schema !Freeze
        interns.intern_type(TypeDescriptor {
            id: SCHEMA,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 451,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: schema_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_states),
                            ty: STATES_VEC,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_cache),
                            ty: t.ref_cell_u32,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align4),
            js: schema_js,
        });

        for (id, mutable) in [(REF_SCHEMA, false), (MUT_REF_SCHEMA, true)] {
            let mut js = base_js(id);
            js.shape = JsShape::Pointer(PointerForm::Thin);
            js.is_freeze = true;
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SCHEMA,
                    mutable,
                },
                layout: LayoutFacts::sized(8, align8),
                js,
            });
        }

        let entry = FuncBuilder::ENTRY;

        // Positive: `&Schema` with chained `Deref -> Field(states: indirect Freeze) -> Field(len)`
        // hoists ALL THREE ops across an opaque loop call.
        {
            let mut lp = FreezeLicmLoop::new(&t, REF_SCHEMA);
            let d = lp.b.op(lp.body, OpKind::Deref(lp.p), SCHEMA, ORIGIN);
            let states = lp.b.op(
                lp.body,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 0,
                },
                STATES_VEC,
                ORIGIN,
            );
            let len = lp.b.op(
                lp.body,
                OpKind::Field {
                    base: states,
                    variant: None,
                    field: 1,
                },
                t.u32_ty,
                ORIGIN,
            );
            lp.b.effect(
                lp.body,
                OpKind::Call {
                    callee: t.opaque_callee,
                    args: vec![lp.p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ORIGIN,
            );
            let mut func = lp.finish(&t, len);
            func.verify(&interns.types).expect("pre-LICM verifies");
            assert!(
                run(&mut func, &interns.types, Some(&interns), None),
                "chained Deref -> indirect Freeze Field -> scalar Field must hoist"
            );
            func.verify(&interns.types).expect("post-LICM verifies");
            for v in [d, states, len] {
                assert!(
                    func.blocks[entry]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(v)),
                    "expected {v:?} to hoist into preheader"
                );
            }
        }

        // Negative: `&mut Schema` with `Deref` and `Field(states)` already in preheader must STILL
        // refuse to hoist `Field(states, len)` across an opaque loop call!
        {
            let mut lp = FreezeLicmLoop::new(&t, MUT_REF_SCHEMA);
            let body = lp.body;
            let d = lp.b.op(entry, OpKind::Deref(lp.p), SCHEMA, ORIGIN);
            let states = lp.b.op(
                entry,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 0,
                },
                STATES_VEC,
                ORIGIN,
            );
            let len = lp.b.op(
                body,
                OpKind::Field {
                    base: states,
                    variant: None,
                    field: 1,
                },
                t.u32_ty,
                ORIGIN,
            );
            lp.b.effect(
                body,
                OpKind::Call {
                    callee: t.opaque_callee,
                    args: vec![lp.p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ORIGIN,
            );
            let mut func = lp.finish(&t, len);
            func.verify(&interns.types).expect("pre-LICM mut verifies");
            assert!(
                !run(&mut func, &interns.types, Some(&interns), None),
                "multi-hop Field -> Deref(&mut) must fail closed across opaque call"
            );
            func.verify(&interns.types).expect("post-LICM mut verifies");
            assert!(
                func.blocks[body]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(len)),
                "Field(states, len) from &mut Schema must remain inside loop"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "bundled Slot Freeze chain, exclusive &mut param Vec, NullNiche TypeofUnion, and dummy-ref guard tests"
    )]
    fn licm_hoists_slot_freeze_chain_exclusive_mut_param_vec_and_niche_typeof_and_fails_closed() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::semantic::StandardOperation;
        use crate::jir::types::{
            EnumMeta, EnumTagLayout, FieldIdx, HeapAllocator, SpecializedEnumRepr, StructCandidate,
            TypeofTag, TypeofUnionRepr, TypeofVariant, VariantDescriptor, VariantIdx, WireEnumRepr,
        };

        let (mut interns, t) = make_freeze_shared_licm_interns();
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");

        const STATES_VEC: TypeId = TypeId(460);
        const SCHEMA: TypeId = TypeId(461);
        const SLOT_REF_SCHEMA: TypeId = TypeId(462);
        const VEC_U32: TypeId = TypeId(463);
        const MUT_REF_VEC: TypeId = TypeId(464);
        const SLICE_U32: TypeId = TypeId(465);
        const MUT_SLICE_U32: TypeId = TypeId(466);
        const LINE: TypeId = TypeId(467);
        const MUT_REF_LINE: TypeId = TypeId(468);
        const MUT_REF_U32_F: TypeId = TypeId(469);
        const RAW_LINE: TypeId = TypeId(470);
        const KEY_ENUM: TypeId = TypeId(471);
        const OPT_KEY_ENUM: TypeId = TypeId(472);
        const TAG_ENUM: TypeId = TypeId(473);
        const OPT_TAG_ENUM: TypeId = TypeId(474);
        const REF_U32_THIN: TypeId = TypeId(475);

        let f_len = interns.intern_str("len");
        let f_states = interns.intern_str("states");
        let f_data = interns.intern_str("data");
        let f_ext = interns.intern_str("extended");
        let states_name = interns.intern_str("States");
        let schema_name = interns.intern_str("Schema");
        let vec_name = interns.intern_str("Vec");
        let line_name = interns.intern_str("BufferLine");

        let mut sv_js = base_js(STATES_VEC);
        sv_js.is_indirect = true;
        sv_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: STATES_VEC,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 460,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: states_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_len),
                        ty: t.u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: sv_js,
        });
        let mut sc_js = base_js(SCHEMA);
        sc_js.is_indirect = true;
        sc_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: SCHEMA,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 461,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: schema_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_states),
                        ty: STATES_VEC,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: sc_js,
        });
        let mut slot_ref_js = base_js(SLOT_REF_SCHEMA);
        slot_ref_js.shape = JsShape::Pointer(PointerForm::Slot);
        slot_ref_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: SLOT_REF_SCHEMA,
            name: None,
            kind: TypeKind::Reference {
                pointee: SCHEMA,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js: slot_ref_js,
        });

        // Vec<u32> + BufferLine { data: Vec<u32>, extended: u32 }
        let mut vec_js = base_js(VEC_U32);
        vec_js.is_indirect = true;
        vec_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: VEC_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 463,
                },
                args: vec![t.u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: vec_name,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(16, align8),
            js: vec_js,
        });
        for (id, pointee, mutable, form, is_raw) in [
            (MUT_REF_VEC, VEC_U32, true, PointerForm::Thin, false),
            (MUT_REF_LINE, LINE, true, PointerForm::Thin, false),
            (MUT_REF_U32_F, t.u32_ty, true, PointerForm::Slot, false),
            (RAW_LINE, LINE, true, PointerForm::Thin, true),
            (REF_U32_THIN, t.u32_ty, false, PointerForm::Thin, false),
        ] {
            let mut js = base_js(id);
            js.shape = JsShape::Pointer(form);
            js.is_freeze = true;
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: if is_raw {
                    TypeKind::RawPointer { pointee, mutable }
                } else {
                    TypeKind::Reference { pointee, mutable }
                },
                layout: LayoutFacts::sized(8, align8),
                js,
            });
        }
        interns.intern_type(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(t.u32_ty),
            layout: LayoutFacts::default(),
            js: base_js(SLICE_U32),
        });
        let mut ms_js = base_js(MUT_SLICE_U32);
        ms_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(TypeDescriptor {
            id: MUT_SLICE_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(16, align8),
            js: ms_js,
        });
        let mut line_js = base_js(LINE);
        line_js.is_indirect = true;
        line_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: LINE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 467,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: line_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_data),
                            ty: VEC_U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_ext),
                            ty: t.u32_ty,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, align8),
            js: line_js,
        });

        // TypeofUnion Key + NullNiche Option<Key>, vs Tag enum + NullNiche Option<TagEnum>
        let mk_inner_enum = |id: TypeId, hash: u64, num_name, other_name| {
            let mut js = base_js(id);
            js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: num_name,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: t.u32_ty,
                                    offset: 0,
                                }]),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: other_name,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: STATES_VEC,
                                    offset: 0,
                                }]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, align4),
                js,
            }
        };
        let num_sym = interns.intern_str("Num");
        let other_sym = interns.intern_str("Other");
        let none_sym = interns.intern_str("None");
        let some_sym = interns.intern_str("Some");
        interns.intern_type(mk_inner_enum(KEY_ENUM, 471, num_sym, other_sym));
        interns.types.set_specialized_enum_repr(
            KEY_ENUM,
            SpecializedEnumRepr::TypeofUnion(
                TypeofUnionRepr::try_new(&[
                    TypeofVariant::payload(TypeofTag::Number, FieldIdx(0)).unwrap(),
                    TypeofVariant::payload(TypeofTag::Object, FieldIdx(0)).unwrap(),
                ])
                .unwrap(),
            ),
        );
        interns.intern_type(mk_inner_enum(TAG_ENUM, 473, num_sym, other_sym));

        for (opt_id, hash, payload_ty) in [
            (OPT_KEY_ENUM, 472u64, KEY_ENUM),
            (OPT_TAG_ENUM, 474u64, TAG_ENUM),
        ] {
            let mut js = base_js(opt_id);
            js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.intern_type(TypeDescriptor {
                id: opt_id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: none_sym,
                                fields: IndexVec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: some_sym,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: payload_ty,
                                    offset: 0,
                                }]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, align4),
                js,
            });
            interns.types.set_specialized_enum_repr(
                opt_id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
        }

        let entry = FuncBuilder::ENTRY;
        let vec_len_callee = RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 490,
                },
                instantiation: 0,
            },
            link_name: interns.intern_str("vec_len"),
        };
        let vec_as_mut_callee = RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 491,
                },
                instantiation: 0,
            },
            link_name: interns.intern_str("vec_as_mut_slice"),
        };

        // 1. Positive: `PointerForm::Slot` `Deref` + `Freeze` `Field` chain hoists across opaque call.
        {
            let mut lp = FreezeLicmLoop::new(&t, SLOT_REF_SCHEMA);
            let d = lp.b.op(lp.body, OpKind::Deref(lp.p), SCHEMA, ORIGIN);
            let states = lp.b.op(
                lp.body,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 0,
                },
                STATES_VEC,
                ORIGIN,
            );
            let len = lp.b.op(
                lp.body,
                OpKind::Field {
                    base: states,
                    variant: None,
                    field: 0,
                },
                t.u32_ty,
                ORIGIN,
            );
            lp.b.effect(
                lp.body,
                OpKind::Call {
                    callee: t.opaque_callee,
                    args: vec![lp.p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ORIGIN,
            );
            let mut func = lp.finish(&t, len);
            func.verify(&interns.types).expect("pre verify slot");
            assert!(
                run(&mut func, &interns.types, Some(&interns), None),
                "Slot Deref -> Freeze Field chain must hoist across opaque call"
            );
            func.verify(&interns.types).expect("post verify slot");
            for v in [d, states, len] {
                assert!(
                    func.blocks[entry]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(v)),
                    "expected {v:?} to hoist into entry"
                );
            }
        }

        // 2. Positive + Negative: exclusive `&mut BufferLine` hoists `BorrowView(&mut a.data)` +
        //    `VecLen` + `VecAsMutSlice` across a disjoint `&mut a.extended` call, but fails closed
        //    when the call receives `&mut a.data` or `&mut a`.
        for (mode, should_hoist) in [(0u8, true), (1u8, false), (2u8, false)] {
            let mut lp = FreezeLicmLoop::new(&t, MUT_REF_LINE);
            let data_ref = lp.b.op(
                lp.body,
                OpKind::BorrowView {
                    root: Root::Value(lp.p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: VEC_U32,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_VEC,
                ORIGIN,
            );
            let vlen = lp.b.op(
                lp.body,
                OpKind::Call {
                    callee: vec_len_callee,
                    args: vec![data_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecLen),
                },
                t.u32_ty,
                ORIGIN,
            );
            let _slice = lp.b.op(
                lp.body,
                OpKind::Call {
                    callee: vec_as_mut_callee,
                    args: vec![data_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecAsMutSlice),
                },
                MUT_SLICE_U32,
                ORIGIN,
            );
            let call_arg = match mode {
                0 => lp.b.op(
                    lp.body,
                    OpKind::BorrowView {
                        root: Root::Value(lp.p),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: t.u32_ty,
                            },
                        ],
                        mutable: true,
                    },
                    MUT_REF_U32_F,
                    ORIGIN,
                ),
                1 => data_ref,
                _ => lp.p,
            };
            lp.b.effect(
                lp.body,
                OpKind::Call {
                    callee: t.opaque_callee,
                    args: vec![call_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ORIGIN,
            );
            let mut func = lp.finish(&t, vlen);
            func.verify(&interns.types).expect("pre verify mut line");
            let changed = run(&mut func, &interns.types, Some(&interns), None);
            func.verify(&interns.types).expect("post verify mut line");
            let vlen_hoisted = func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(vlen));
            assert_eq!(
                vlen_hoisted, should_hoist,
                "mode={mode}: changed={changed}, vlen_hoisted={vlen_hoisted}"
            );
        }

        // 3. Positive + Negative: NullNiche -> TypeofUnion Field + Discriminant hoists safely,
        //    whereas NullNiche -> Tag enum MUST fail closed (could throw `.TAG` on `null`).
        for (opt_ty, inner_ty, should_hoist) in [
            (OPT_KEY_ENUM, KEY_ENUM, true),
            (OPT_TAG_ENUM, TAG_ENUM, false),
        ] {
            let mut lp = FreezeLicmLoop::new(&t, opt_ty);
            let inner = lp.b.op(
                lp.body,
                OpKind::Field {
                    base: lp.p,
                    variant: Some(1),
                    field: 0,
                },
                inner_ty,
                ORIGIN,
            );
            let tag =
                lp.b.op(lp.body, OpKind::Discriminant(inner), t.u32_ty, ORIGIN);
            let mut func = lp.finish(&t, tag);
            func.verify(&interns.types)
                .expect("pre verify niche typeof");
            let changed = run(&mut func, &interns.types, Some(&interns), None);
            func.verify(&interns.types)
                .expect("post verify niche typeof");
            let tag_hoisted = func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(tag));
            assert_eq!(
                tag_hoisted, should_hoist,
                "should_hoist={should_hoist}: changed={changed}, tag_hoisted={tag_hoisted}"
            );
        }

        // 4. Negative (PEA + LICM guard): a `&u32` `BlockParam` receiving `Const(Unit)` on one
        //    edge MUST NOT speculatively hoist `Deref(param)` out of a guarded loop body!
        {
            let mut b = builder(vec![REF_U32_THIN, t.u32_ty], t.u32_ty);
            let p_ref = b.param(REF_U32_THIN, ORIGIN);
            let flag = b.param(t.u32_ty, ORIGIN);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t.u32_ty,
                ORIGIN,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t.u32_ty,
                ORIGIN,
            );
            let dummy = b.op(entry, OpKind::Const(ConstTree::Unit), REF_U32_THIN, ORIGIN);
            let pre = b.block();
            let merged_ref = b.block_param(pre, REF_U32_THIN, ORIGIN);
            let hdr = b.block();
            let i = b.block_param(hdr, t.u32_ty, ORIGIN);
            let body = b.block();
            let exit = b.block();
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: t.u32_ty,
                    cases: vec![SwitchCase::new(0, BlockTarget::new(pre, vec![dummy]))],
                    default: BlockTarget::new(pre, vec![p_ref]),
                },
            );
            b.terminate(pre, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: t.u32_ty,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let loaded = b.op(body, OpKind::Deref(merged_ref), t.u32_ty, ORIGIN);
            let next_i = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: t.u32_ty,
                },
                t.u32_ty,
                ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next_i])));
            b.terminate(exit, RTerm::Return(Some(i)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify dummy ref");
            let _ = run(&mut func, &interns.types, Some(&interns), None);
            func.verify(&interns.types).expect("post verify dummy ref");
            assert!(
                func.blocks[body]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(loaded)),
                "Deref of BlockParam with ConstTree::Unit incoming edge must NOT hoist speculatively"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers guaranteed-exec BinaryOp::Offset hoisting and conditional/post-barrier fail-closed cases"
    )]
    fn hoists_guaranteed_exec_invariant_offset_and_blocks_conditional_or_post_barrier_offset() {
        let mut table = test_table();
        let raw_u32 = TypeId(40);
        let mut raw_js = JsFacts::plain(raw_u32);
        raw_js.shape = JsShape::Pointer(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: raw_u32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: raw_js,
        });

        // 1. Positive: loop-invariant `Mul(row, stride)` + guaranteed-exec `BinaryOp::Offset`
        //    in loop header (before any trapping/mutating op) cascade out to `entry`.
        {
            let mut b = builder(vec![raw_u32, U32, U32, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let base = b.param(raw_u32, ORIGIN);
            let row = b.param(U32, ORIGIN);
            let stride = b.param(U32, ORIGIN);
            let n = b.param(U32, ORIGIN);
            let zero = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let one = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let hdr = b.block();
            let i = b.block_param(hdr, U32, ORIGIN);
            let acc = b.block_param(hdr, U32, ORIGIN);
            let body = b.block();
            let exit = b.block();
            b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![zero, zero])));
            let row_off = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l: row,
                    r: stride,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            let row_ptr = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: row_off,
                    ty: raw_u32,
                },
                raw_u32,
                ORIGIN,
            );
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: U32,
                },
                BOOL,
                ORIGIN,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );
            let elem_ptr = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: row_ptr,
                    r: i,
                    ty: raw_u32,
                },
                raw_u32,
                ORIGIN,
            );
            let v = b.op(body, OpKind::Deref(elem_ptr), U32, ORIGIN);
            let next_acc = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: v,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            let next_i = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget::new(hdr, vec![next_i, next_acc])),
            );
            b.terminate(exit, RTerm::Return(Some(acc)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-LICM verifies");
            assert!(run(&mut func, &table, None, None));
            func.verify(&table).expect("post-LICM verifies");
            assert!(
                func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(row_ptr)),
                "guaranteed-exec loop-invariant BinaryOp::Offset must hoist to preheader"
            );
            assert!(
                !func.blocks[hdr]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(row_ptr)),
                "hoisted BinaryOp::Offset must be removed from header"
            );
        }

        // 2. Negative: loop-invariant `BinaryOp::Offset` inside conditional `body` (0-trip loop)
        //    must NOT hoist speculatively.
        {
            let mut b = builder(vec![raw_u32, U32, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let base = b.param(raw_u32, ORIGIN);
            let k = b.param(U32, ORIGIN);
            let n = b.param(U32, ORIGIN);
            let zero = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let one = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let hdr = b.block();
            let i = b.block_param(hdr, U32, ORIGIN);
            let acc = b.block_param(hdr, U32, ORIGIN);
            let body = b.block();
            let exit = b.block();
            b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![zero, zero])));
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: U32,
                },
                BOOL,
                ORIGIN,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );
            let cond_off = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: k,
                    ty: raw_u32,
                },
                raw_u32,
                ORIGIN,
            );
            let v = b.op(body, OpKind::Deref(cond_off), U32, ORIGIN);
            let next_acc = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: v,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            let next_i = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget::new(hdr, vec![next_i, next_acc])),
            );
            b.terminate(exit, RTerm::Return(Some(acc)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-LICM verifies");
            assert!(
                !run(&mut func, &table, None, None),
                "conditional BinaryOp::Offset in 0-trip loop body must NOT hoist"
            );
            func.verify(&table).expect("post-LICM verifies");
            assert!(func.blocks[body]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(cond_off)));
        }

        // 3. Negative: loop-invariant `BinaryOp::Offset` AFTER a trapping `Div` barrier in the
        //    header must NOT speculate past the barrier.
        {
            let mut b = builder(vec![raw_u32, U32, U32, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let base = b.param(raw_u32, ORIGIN);
            let k = b.param(U32, ORIGIN);
            let denom = b.param(U32, ORIGIN);
            let n = b.param(U32, ORIGIN);
            let zero = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let one = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                ORIGIN,
            );
            let hdr = b.block();
            let i = b.block_param(hdr, U32, ORIGIN);
            let body = b.block();
            let exit = b.block();
            b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![zero])));
            let _q = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Div,
                    l: i,
                    r: denom,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            let after_div = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: k,
                    ty: raw_u32,
                },
                raw_u32,
                ORIGIN,
            );
            let v = b.op(hdr, OpKind::Deref(after_div), U32, ORIGIN);
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: U32,
                },
                BOOL,
                ORIGIN,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );
            let next_i = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: U32,
                },
                U32,
                ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next_i])));
            b.terminate(exit, RTerm::Return(Some(v)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-LICM verifies");
            assert!(
                !run(&mut func, &table, None, None),
                "BinaryOp::Offset after trapping Div barrier must NOT hoist past barrier"
            );
            func.verify(&table).expect("post-LICM verifies");
            assert!(
                func.blocks[hdr]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(after_div)),
                "BinaryOp::Offset after trapping Div barrier must remain in header"
            );
        }
    }

    #[test]
    fn licm_does_not_hoist_trapping_op_past_aborting_readonly_direct_callee() {
        use mires_jir_ssa::repr::{
            Carrier, CarrierPolicy, NativeRcAction, NativeRcMeta, NativeRcOp, NativeRcPointeeShape,
            NativeRcTier,
        };
        use mires_object::ident::JsName;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::{DefinitionId, ItemId};

        let mut interns = Interns::new();
        interns.types = test_table();
        let raw_u32 = TypeId(41);
        let mut raw_js = JsFacts::plain(raw_u32);
        raw_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: raw_u32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: raw_js,
        });
        let callee_sym = interns.intern_str("rc_from_raw_wrapper");
        let callee_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 77,
            },
            instantiation: 0,
        };

        // Build a direct callee containing `NativeRcAction::FromRaw` so `analysis::effects`
        // summarizes it as `{ purity: Purity::Read, may_unwind: false, may_abort: true }`.
        let mut cb = builder(vec![raw_u32], U32);
        let cp = cb.param(raw_u32, ORIGIN);
        let cres = cb.op(
            FuncBuilder::ENTRY,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: NativeRcMeta {
                    handle_ty: Some(U32),
                    pointee_ty: U32,
                    tier: NativeRcTier::Counted {
                        count_observed: true,
                        needs_raw_map: true,
                    },
                    pointee: NativeRcPointeeShape::Sized,
                    drop_is_noop: true,
                    ephemeral_weak: false,
                },
                action: NativeRcAction::FromRaw { ptr: cp },
            })),
            U32,
            ORIGIN,
        );
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cres)));
        let callee_fn = cb.finish();
        callee_fn
            .verify_carriers(
                &interns.types,
                CarrierPolicy::BASELINE.with(Carrier::NativeRc),
            )
            .expect("callee verifies");

        let callee_name = JsName::new("rc_from_raw_wrapper".to_owned());
        let funcs: BTreeMap<JsName, Result<Func, crate::jir::decline::Decline>> =
            BTreeMap::from([(callee_name.clone(), Ok(callee_fn))]);
        let interns_map = BTreeMap::from([(callee_name.clone(), &interns)]);
        let graph = crate::analysis::callgraph::build(&funcs, &interns_map);
        let summaries = crate::analysis::effects::compute(&funcs, &interns_map, &graph);
        let s = summaries
            .usable(&callee_name)
            .expect("callee summary must be usable");
        assert_eq!(s.purity, Purity::Read);
        assert!(!s.may_unwind);
        assert!(s.may_abort);

        // Loop header calls `rc_from_raw_wrapper(ptr)` (may_abort!) BEFORE a loop-invariant
        // trapping `Div(x, denom)`. LICM must treat the aborting callee as a trapping barrier and
        // MUST NOT hoist the `Div` above it (nor hoist the aborting callee itself).
        let mut b = builder(vec![raw_u32, U32, U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let ptr_arg = b.param(raw_u32, ORIGIN);
        let x = b.param(U32, ORIGIN);
        let denom = b.param(U32, ORIGIN);
        let n = b.param(U32, ORIGIN);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let hdr = b.block();
        let i = b.block_param(hdr, U32, ORIGIN);
        let body = b.block();
        let exit = b.block();
        b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![zero])));

        let _raw = b.op(
            hdr,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_item,
                    link_name: callee_sym,
                },
                args: vec![ptr_arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            ORIGIN,
        );
        let inv_div = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Div,
                l: x,
                r: denom,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let cond = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next_i])));
        b.terminate(exit, RTerm::Return(Some(inv_div)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-LICM verifies");
        assert!(
            !run(&mut func, &interns.types, Some(&interns), Some(&summaries)),
            "LICM must not hoist trapping Div past a may_abort direct callee"
        );
        func.verify(&interns.types).expect("post-LICM verifies");
        assert!(
            func.blocks[hdr]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(inv_div)),
            "trapping Div after aborting callee must remain in header"
        );
    }

    fn insert_test_dyn_trait_types(
        table: &mut TypeTable,
        dyn_trait: TypeId,
        ref_dyn_trait: TypeId,
    ) {
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        table.insert(TypeDescriptor {
            id: dyn_trait,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    DefinitionId {
                        crate_id: 9,
                        local_hash: dyn_trait.0 as u64,
                    },
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::default(),
            js: base_js(dyn_trait),
        });
        let mut ref_dyn_js = base_js(ref_dyn_trait);
        ref_dyn_js.shape = JsShape::Pointer(PointerForm::FatDyn);
        table.insert(TypeDescriptor {
            id: ref_dyn_trait,
            name: None,
            kind: TypeKind::Reference {
                pointee: dyn_trait,
                mutable: false,
            },
            layout: LayoutFacts::sized(16, align8),
            js: ref_dyn_js,
        });
    }

    fn verify_vtable_eq_hoists_out_of_multi_pred_loop(table: &TypeTable, ref_dyn_trait: TypeId) {
        // Positive: 2 outside predecessors (`entry_a`, `entry_b`) entering `header(i)` with
        // distinct initial args; `OpKind::VtableEq` inside `body` hoists into a lazily
        // materialized merged preheader forwarding `i` 1-to-1.
        let mut b = builder(vec![ref_dyn_trait, BOOL, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let fat = b.param(ref_dyn_trait, ORIGIN);
        let flag = b.param(BOOL, ORIGIN);
        let n = b.param(U32, ORIGIN);

        let entry_a = b.block();
        let entry_b = b.block();
        let header = b.block();
        let body = b.block();
        let exit = b.block();

        b.terminate(
            entry,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, entry_a)],
                default: BlockTarget::bare(entry_b),
            },
        );
        let init_a = b.op(
            entry_a,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        b.terminate(entry_a, RTerm::Goto(BlockTarget::new(header, vec![init_a])));
        let init_b = b.op(
            entry_b,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        b.terminate(entry_b, RTerm::Goto(BlockTarget::new(header, vec![init_b])));

        let i = b.block_param(header, U32, ORIGIN);
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        let vt_eq = b.op(
            body,
            OpKind::VtableEq {
                fat,
                vtable: StrId(1),
            },
            BOOL,
            ORIGIN,
        );
        let step = b.op(
            body,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: vt_eq,
                from: BOOL,
                to: U32,
            },
            U32,
            ORIGIN,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let inc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: step,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: inc,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next_i])));
        b.terminate(exit, RTerm::Return(Some(i)));

        let mut func = b.finish();
        let blocks_before = func.blocks.len();
        func.verify(table).expect("pre-LICM verifies");
        assert!(
            run(&mut func, table, None, None),
            "VtableEq must hoist out of 2-predecessor loop via merged preheader"
        );
        func.verify(table).expect("post-LICM verifies");
        assert_eq!(
            func.blocks.len(),
            blocks_before + 1,
            "exactly one merged preheader block must be materialized"
        );
        let pre_bb = RBlockId(blocks_before as u32);
        assert_eq!(
            func.blocks[pre_bb].params.len(),
            1,
            "merged preheader must forward header's BlockParam"
        );
        assert!(
            func.blocks[pre_bb]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(vt_eq)),
            "VtableEq must land in merged preheader"
        );
        assert!(
            !func.blocks[body]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(vt_eq)),
            "VtableEq must be removed from loop body"
        );
        assert!(matches!(
            &func.blocks[entry_a].term,
            RTerm::Goto(t) if t.block == pre_bb && t.args.as_slice() == [init_a]
        ));
        assert!(matches!(
            &func.blocks[entry_b].term,
            RTerm::Goto(t) if t.block == pre_bb && t.args.as_slice() == [init_b]
        ));
    }

    fn verify_vtable_eq_dummy_unit_fails_closed_lazily(table: &TypeTable, ref_dyn_trait: TypeId) {
        // Negative (lazy materialization + dummy ConstTree::Unit fail-closed):
        // A 2-predecessor loop whose conditional body runs `VtableEq` on a dummy
        // `ConstTree::Unit` fat pointer must NOT hoist it and must NOT allocate a preheader.
        let mut b = builder(vec![BOOL, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let flag = b.param(BOOL, ORIGIN);
        let n = b.param(U32, ORIGIN);
        let dummy_fat = b.op(entry, OpKind::Const(ConstTree::Unit), ref_dyn_trait, ORIGIN);

        let entry_a = b.block();
        let entry_b = b.block();
        let header = b.block();
        let body = b.block();
        let exit = b.block();

        b.terminate(
            entry,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, entry_a)],
                default: BlockTarget::bare(entry_b),
            },
        );
        let z0 = b.op(
            entry_a,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        b.terminate(entry_a, RTerm::Goto(BlockTarget::new(header, vec![z0])));
        let z1 = b.op(
            entry_b,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        b.terminate(entry_b, RTerm::Goto(BlockTarget::new(header, vec![z1])));

        let i = b.block_param(header, U32, ORIGIN);
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );
        let vt_eq = b.op(
            body,
            OpKind::VtableEq {
                fat: dummy_fat,
                vtable: StrId(1),
            },
            BOOL,
            ORIGIN,
        );
        let c1 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let add_v = b.op(
            body,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: vt_eq,
                from: BOOL,
                to: U32,
            },
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: add_v,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let next_i2 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: next_i,
                r: c1,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next_i2])));
        b.terminate(exit, RTerm::Return(Some(i)));

        let mut func = b.finish();
        let blocks_before = func.blocks.len();
        func.verify(table).expect("pre-LICM dummy verifies");
        assert!(
            !run(&mut func, table, None, None),
            "conditional VtableEq on dummy ConstTree::Unit must NOT hoist"
        );
        func.verify(table).expect("post-LICM dummy verifies");
        assert_eq!(
            func.blocks.len(),
            blocks_before,
            "merged preheader must stay unmaterialized when 0 ops hoist"
        );
    }

    #[test]
    fn licm_hoists_vtable_eq_and_multi_predecessor_preheader() {
        let mut table = test_table();
        const DYN_TRAIT: TypeId = TypeId(70);
        const REF_DYN_TRAIT: TypeId = TypeId(71);
        insert_test_dyn_trait_types(&mut table, DYN_TRAIT, REF_DYN_TRAIT);
        verify_vtable_eq_hoists_out_of_multi_pred_loop(&table, REF_DYN_TRAIT);
        verify_vtable_eq_dummy_unit_fails_closed_lazily(&table, REF_DYN_TRAIT);
    }

    fn insert_test_vec_u32_types(
        table: &mut TypeTable,
        vec_id: TypeId,
        ref_id: TypeId,
        mut_ref_id: Option<TypeId>,
        is_freeze: bool,
    ) {
        use crate::jir::types::{HeapAllocator, StructCandidate};

        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        let mut vec_js = base_js(vec_id);
        vec_js.is_indirect = true;
        vec_js.needs_clone = true;
        vec_js.is_freeze = is_freeze;
        table.insert(TypeDescriptor {
            id: vec_id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: vec_id.0 as u64,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(vec_id.0 as u32),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: vec_js,
        });
        let mut rv_js = base_js(ref_id);
        rv_js.shape = JsShape::Pointer(PointerForm::Thin);
        rv_js.is_freeze = is_freeze;
        table.insert(TypeDescriptor {
            id: ref_id,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_id,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js: rv_js,
        });
        if let Some(mref_id) = mut_ref_id {
            let mut mjs = base_js(mref_id);
            mjs.shape = JsShape::Pointer(PointerForm::Thin);
            mjs.is_freeze = is_freeze;
            table.insert(TypeDescriptor {
                id: mref_id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: vec_id,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, align8),
                js: mjs,
            });
        }
    }

    fn verify_readonly_indirect_container_field_hoist() {
        use mires_jir_ssa::repr::{
            CarrierPolicy, NativeVecAction, NativeVecMeta, NativeVecOp, NativeVecStorage,
            TypedArrayKind,
        };

        let mut table = test_table();
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        const VEC_U32: TypeId = TypeId(80);
        const REF_VEC_U32: TypeId = TypeId(81);
        const CONTAINER: TypeId = TypeId(82);
        const REF_CONTAINER: TypeId = TypeId(83);

        insert_test_vec_u32_types(&mut table, VEC_U32, REF_VEC_U32, None, true);
        let mut cont_js = base_js(CONTAINER);
        cont_js.is_indirect = true;
        cont_js.needs_clone = true;
        cont_js.is_freeze = true;
        table.insert(TypeDescriptor {
            id: CONTAINER,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 82,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(82),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(StrId(83)),
                        ty: VEC_U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: cont_js,
        });
        let mut rc_js = base_js(REF_CONTAINER);
        rc_js.shape = JsShape::Pointer(PointerForm::Thin);
        rc_js.is_freeze = true;
        table.insert(TypeDescriptor {
            id: REF_CONTAINER,
            name: None,
            kind: TypeKind::Reference {
                pointee: CONTAINER,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js: rc_js,
        });

        let mut b = builder(vec![REF_CONTAINER, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let cont_ref = b.param(REF_CONTAINER, ORIGIN);
        let n = b.param(U32, ORIGIN);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );

        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        let acc = b.block_param(header, U32, ORIGIN);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
        );
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        // `d = Deref(cont_ref); entries = Field(d, 0); entries_ref = &entries; len = NativeVec::Len(&entries)`
        let d = b.op(body, OpKind::Deref(cont_ref), CONTAINER, ORIGIN);
        let entries = b.op(
            body,
            OpKind::Field {
                base: d,
                variant: None,
                field: 0,
            },
            VEC_U32,
            ORIGIN,
        );
        let entries_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(entries),
                path: Vec::new(),
                mutable: false,
            },
            REF_VEC_U32,
            ORIGIN,
        );
        let nv_meta = NativeVecMeta {
            vec_ty: VEC_U32,
            elem_ty: U32,
            storage: NativeVecStorage::TypedArray(TypedArrayKind::U32),
            drop_is_noop: true,
        };
        let len = b.op(
            body,
            OpKind::NativeVec(Box::new(NativeVecOp {
                meta: nv_meta,
                action: NativeVecAction::Len { vec: entries_ref },
            })),
            U32,
            ORIGIN,
        );
        let slice = b.op(
            body,
            OpKind::NativeVec(Box::new(NativeVecOp {
                meta: nv_meta,
                action: NativeVecAction::AsSlice { vec: entries_ref },
            })),
            REF_SLICE_U32,
            ORIGIN,
        );
        let slen = b.op(
            body,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_U32,
            },
            U32,
            ORIGIN,
        );
        let sum_len = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len,
                r: slen,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: sum_len,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let policy = CarrierPolicy::BASELINE.with(Carrier::NativeVec);
        let mut func = b.finish();
        func.verify_carriers(&table, policy)
            .expect("pre-LICM container verifies");
        assert!(
            run(&mut func, &table, None, None),
            "read-only indirect container field + NativeVec Len/AsSlice must hoist"
        );
        func.verify_carriers(&table, policy)
            .expect("post-LICM container verifies");
        for v in [d, entries, entries_ref, len, slice, slen] {
            assert!(
                func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(v)),
                "expected {v:?} to hoist into entry preheader"
            );
        }
    }

    fn verify_in_bounds_array_const_index_vs_slice_fail_closed() {
        let mut table = test_table();
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        const ARR4_U32: TypeId = TypeId(84);
        const REF_ARR4_U32: TypeId = TypeId(85);

        let mut arr_js = base_js(ARR4_U32);
        arr_js.is_indirect = true;
        arr_js.needs_clone = true;
        arr_js.is_freeze = true;
        table.insert(TypeDescriptor {
            id: ARR4_U32,
            name: None,
            kind: TypeKind::Array {
                element: U32,
                length: 4,
            },
            layout: LayoutFacts::sized(16, align4),
            js: arr_js,
        });
        let mut rarr_js = base_js(REF_ARR4_U32);
        rarr_js.shape = JsShape::Pointer(PointerForm::Thin);
        rarr_js.is_freeze = true;
        table.insert(TypeDescriptor {
            id: REF_ARR4_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: ARR4_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js: rarr_js,
        });

        let mut b = builder(vec![REF_ARR4_U32, REF_SLICE_U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let arr_ref = b.param(REF_ARR4_U32, ORIGIN);
        let slice_ref = b.param(REF_SLICE_U32, ORIGIN);
        let n = b.param(U32, ORIGIN);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );

        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        let acc = b.block_param(header, U32, ORIGIN);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
        );
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        // Statically in-bounds `[u32; 4]` ConstantIndex(2) inside conditional body -> MUST hoist.
        let arr_elem_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(arr_ref),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 2,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            ORIGIN,
        );
        let arr_val = b.op(body, OpKind::Deref(arr_elem_ref), U32, ORIGIN);

        // Slice `&[u32]` ConstantIndex(2) inside conditional body -> MUST fail closed!
        let slice_elem_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(slice_ref),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 2,
                        min_length: 3,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            ORIGIN,
        );
        let slice_val = b.op(body, OpKind::Deref(slice_elem_ref), U32, ORIGIN);

        let sum = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: arr_val,
                r: slice_val,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: sum,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let mut func = b.finish();
        func.verify(&table).expect("pre-LICM const_index verifies");
        assert!(run(&mut func, &table, None, None));
        func.verify(&table).expect("post-LICM const_index verifies");
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(arr_val)),
            "[u32; 4] in-bounds ConstantIndex(2) must hoist"
        );
        assert!(
            func.blocks[body]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(slice_val)),
            "&[u32] slice ConstantIndex(2) must stay in loop body (fail closed)"
        );
    }

    fn verify_fresh_local_vec_push_does_not_block_unrelated_param_field() {
        use mires_jir_ssa::repr::{
            CarrierPolicy, NativeVecAction, NativeVecMeta, NativeVecOp, NativeVecStorage,
            TypedArrayKind,
        };

        let mut table = test_table();
        const VEC_U32: TypeId = TypeId(86);
        const REF_VEC_U32: TypeId = TypeId(87);
        const REF_MUT_VEC_U32: TypeId = TypeId(88);
        insert_test_vec_u32_types(
            &mut table,
            VEC_U32,
            REF_VEC_U32,
            Some(REF_MUT_VEC_U32),
            false,
        );

        // Loop pushes to a fresh local `Cell(Vec<u32>)` while reading both:
        // (1) `param_vec.len()` (SAME `Vec<u32>` type as the fresh local!) -> MUST hoist!
        // (2) `pair_ref.a` (unrelated `&mut Pair` param field, !Freeze) -> MUST hoist!
        // (3) `local_vec.len()` (the pushed local Vec itself!) -> MUST NOT hoist!
        let mut b = builder(vec![REF_VEC_U32, REF_PAIR, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let param_vec = b.param(REF_VEC_U32, ORIGIN);
        let pair_ref = b.param(REF_PAIR, ORIGIN);
        let n = b.param(U32, ORIGIN);

        let nv_meta = NativeVecMeta {
            vec_ty: VEC_U32,
            elem_ty: U32,
            storage: NativeVecStorage::TypedArray(TypedArrayKind::U32),
            drop_is_noop: true,
        };
        let local_cell = b.cell(VEC_U32, false, ORIGIN);
        b.effect(entry, OpKind::CellAlloc(local_cell), ORIGIN);
        let fresh_vec = b.op(
            entry,
            OpKind::NativeVec(Box::new(NativeVecOp {
                meta: nv_meta,
                action: NativeVecAction::New,
            })),
            VEC_U32,
            ORIGIN,
        );
        b.effect(
            entry,
            OpKind::CellStore {
                cell: local_cell,
                v: fresh_vec,
            },
            ORIGIN,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );

        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        let acc = b.block_param(header, U32, ORIGIN);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
        );
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        let param_len = b.op(
            body,
            OpKind::NativeVec(Box::new(NativeVecOp {
                meta: nv_meta,
                action: NativeVecAction::Len { vec: param_vec },
            })),
            U32,
            ORIGIN,
        );
        let pair_a_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(pair_ref),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            ORIGIN,
        );
        let pair_a = b.op(body, OpKind::Deref(pair_a_ref), U32, ORIGIN);
        let local_mut_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(local_cell),
                path: Vec::new(),
                mutable: true,
            },
            REF_MUT_VEC_U32,
            ORIGIN,
        );
        b.effect(
            body,
            OpKind::NativeVec(Box::new(NativeVecOp {
                meta: nv_meta,
                action: NativeVecAction::Push {
                    vec: local_mut_ref,
                    elem: i,
                },
            })),
            ORIGIN,
        );
        let local_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(local_cell),
                path: Vec::new(),
                mutable: false,
            },
            REF_VEC_U32,
            ORIGIN,
        );
        let local_len = b.op(
            body,
            OpKind::NativeVec(Box::new(NativeVecOp {
                meta: nv_meta,
                action: NativeVecAction::Len { vec: local_ref },
            })),
            U32,
            ORIGIN,
        );
        let t0 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: param_len,
                r: pair_a,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let t1 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: t0,
                r: local_len,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: t1,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let policy = CarrierPolicy::BASELINE.with(Carrier::NativeVec);
        let mut func = b.finish();
        func.verify_carriers(&table, policy)
            .expect("pre-LICM fresh push verifies");
        assert!(run(&mut func, &table, None, None));
        func.verify_carriers(&table, policy)
            .expect("post-LICM fresh push verifies");
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(param_len)),
            "unrelated &Vec<u32> param len must hoist across fresh local Vec<u32> push"
        );
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(pair_a)),
            "unrelated &mut Pair param field must hoist across fresh local Vec push"
        );
        assert!(
            func.blocks[body]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(local_len)),
            "pushed local Vec's own len must stay in loop body"
        );
    }

    fn verify_soa_slice_get_unchecked_sibling_field_disjointness() {
        use mires_jir_ssa::repr::{CarrierPolicy, SoaVecAction, SoaVecMeta, SoaVecOp};

        let mut table = test_table();
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        const SLICE_PAIR: TypeId = TypeId(89);
        const REF_MUT_SLICE_PAIR: TypeId = TypeId(90);
        const RAW_MUT_PAIR: TypeId = TypeId(91);

        table.insert(TypeDescriptor {
            id: SLICE_PAIR,
            name: None,
            kind: TypeKind::Slice(PAIR),
            layout: LayoutFacts::default(),
            js: base_js(SLICE_PAIR),
        });
        let mut rs_js = base_js(REF_MUT_SLICE_PAIR);
        rs_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        table.insert(TypeDescriptor {
            id: REF_MUT_SLICE_PAIR,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_PAIR,
                mutable: true,
            },
            layout: LayoutFacts::sized(16, align8),
            js: rs_js,
        });
        let mut raw_js = base_js(RAW_MUT_PAIR);
        raw_js.shape = JsShape::Pointer(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: RAW_MUT_PAIR,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: PAIR,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, align8),
            js: raw_js,
        });

        let mut b = builder(vec![REF_MUT_SLICE_PAIR, U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let slice_mut = b.param(REF_MUT_SLICE_PAIR, ORIGIN);
        let idx = b.param(U32, ORIGIN);
        let n = b.param(U32, ORIGIN);

        let soa_meta = SoaVecMeta {
            vec_ty: None,
            elem_ty: PAIR,
            has_js_ref_cols: false,
        };
        let elem_ptr = b.op(
            entry,
            OpKind::SoaVec(Box::new(SoaVecOp {
                meta: soa_meta,
                action: SoaVecAction::SliceGetUnchecked {
                    slice: slice_mut,
                    index: idx,
                },
            })),
            RAW_MUT_PAIR,
            ORIGIN,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            ORIGIN,
        );

        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, ORIGIN);
        let acc = b.block_param(header, U32, ORIGIN);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
        );

        // Header unconditionally reads sibling field 0 (`f0_val`), reads written field 1
        // (`f1_val`), and writes field 1 (`StoreThrough(f1_mut, ...)`).
        let f0_ref = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(elem_ptr),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            ORIGIN,
        );
        let f0_val = b.op(header, OpKind::Deref(f0_ref), U32, ORIGIN);
        let f1_ref = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(elem_ptr),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: false,
            },
            REF_U32,
            ORIGIN,
        );
        let f1_val = b.op(header, OpKind::Deref(f1_ref), U32, ORIGIN);
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        let f1_mut = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(elem_ptr),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: true,
            },
            REF_MUT_U32,
            ORIGIN,
        );
        let new_f1 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: f0_val,
                r: f1_val,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.effect(
            body,
            OpKind::StoreThrough {
                ptr: f1_mut,
                v: new_f1,
            },
            ORIGIN,
        );
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: new_f1,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let policy = CarrierPolicy::BASELINE.with(Carrier::SoaVec);
        let mut func = b.finish();
        func.verify_carriers(&table, policy)
            .expect("pre-LICM SoA sibling verifies");
        assert!(run(&mut func, &table, None, None));
        func.verify_carriers(&table, policy)
            .expect("post-LICM SoA sibling verifies");
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(f0_val)),
            "disjoint SoA sibling field 0 read must hoist across field 1 StoreThrough"
        );
        assert!(
            func.blocks[header]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(f1_val)),
            "written SoA field 1 read must stay inside loop"
        );
    }

    #[test]
    fn licm_hoists_readonly_indirect_container_field_in_bounds_const_index_and_soa_sibling() {
        verify_readonly_indirect_container_field_hoist();
        verify_in_bounds_array_const_index_vs_slice_fail_closed();
        verify_fresh_local_vec_push_does_not_block_unrelated_param_field();
        verify_soa_slice_get_unchecked_sibling_field_disjointness();
    }
}
