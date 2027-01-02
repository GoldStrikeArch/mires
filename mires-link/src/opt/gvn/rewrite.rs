//! Scoped GVN traversal state, operand canonicalization, and per-block / per-op rewriting.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::effects::{
    classify_pure_js_string_op, PureJsStringOp, Summaries as EffectsSummaries,
};
use crate::analysis::field_effects::{FieldEffects, FnEffectSummary};
use crate::analysis::heap::{is_direct_global_vec_ty, is_vec_len_field};
use crate::jir::interns::Interns;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, FuncMut, Op, OpKind, Proj, RAssertMessage, RBlockId,
    RCallee, RTerm, Root, ValueDef, ValueId,
};
use crate::jir::semantic::{BinaryOp, CallSemantic, ConstTree, StandardOperation, TypeId, UnaryOp};
use crate::jir::types::{AdtKind, BoundaryKind, RepresentationCandidate, TypeKind};
use crate::jir::TypeTable;

use crate::opt::dynamic_witness::{
    self, ActualSource, EmitSliceLenSpec, GvnShadowSite, SliceSource, WitnessPass,
};
use crate::opt::witness::{ClosedWitness, IntBytes};

use super::key::{
    canonical_scalar_bits, is_bool_ty, is_cse_result_ty, is_move_to_copy_safe,
    is_tagged_object_enum_ty, peeled_desc, AssertKey, DiamondKey, ExprKey, LoadKey,
    NativeMapKeyKey, OperandKey, PlaceRoot, ProjKey, PureBinOp, PureCastKind, PureUnaryOp, RecvKey,
    StdReadOp,
};
use super::memory::{
    is_safe_ref_place, is_thin_indirect_borrow_ty, may_mutate_memory, normalize_place_path,
    path_all_derefs_mutable, pure_cse_intrinsic_info, slice_elem_ty, DefsTable,
    IndirectDerefRecord, IndirectReuseState, IndirectUseIndex, PendingStores,
};
use super::scoped::{ScopedDenseMap, ScopedMap};
use super::{FLAG_EXCLUDED, FLAG_MOVED, FLAG_MUTATED, FLAG_NON_PROJ_USE, FLAG_WRITTEN};

/// Block/index/result coordinates for a plain op being value-numbered.
#[derive(Clone, Copy)]
struct OpSite {
    bb: RBlockId,
    idx: usize,
    res: ValueId,
    res_ty: TypeId,
}

/// Queued post-walk promotion hoisting a `&mut` thin field borrow to a dominating `BorrowView`
/// site so both `&T` and `&mut T` (even moved `&mut T`) share one path evaluation via `&*v`/`&mut *v`.
pub(super) struct PromotedThinBorrow {
    def_bb: RBlockId,
    root: Root,
    path: Vec<Proj>,
    mut_ty: TypeId,
    orig_mutable: bool,
    consumers: Vec<(RBlockId, ValueId, bool)>,
}

/// Source `&mut Vec<T>` handle for a promoted dominating `VecAsMutSlice` / `NativeVecAsMutSlice`.
pub(super) enum PromotedVecArg {
    /// Use the `v_dom_mut` synthesized for the corresponding entry in `promoted_thin_borrows`.
    PromotedThinBorrow(ValueId),
    /// Use an already-dominating unmoved `&mut Vec<T>` value directly.
    Existing(ValueId),
    /// Keep the dominating `VecAsMutSlice` call's own argument (used when splitting a moved `&mut [T]`).
    KeepOriginal,
}

/// Representation of a dominating `Vec` slice producer so cross-mutability promotion never
/// mixes generic `VecAsSlice` calls, legacy `NativeVecAsSlice` calls, explicit
/// `OpKind::NativeVec` ops, and explicit `OpKind::SoaVec` ops.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum VecSliceRepr {
    GenericCall,
    NativeCall,
    NativeOp,
    SoaOp,
}

/// Source representation of a `gvn_std_read` site.
#[derive(Clone, Copy, Eq, PartialEq)]
enum StdReadSource {
    Call,
    NativeVec,
    SoaVec,
}

/// Op template for materializing a promoted dominating `VecAsMutSlice` / `NativeVec::AsMutSlice` /
/// `SoaVec::AsMutSlice`.
pub(super) enum PromotedVecSliceOp {
    Call {
        callee: RCallee,
        track_caller: CallerLocation,
        semantic: CallSemantic,
    },
    NativeVec(mires_jir_ssa::repr::NativeVecMeta),
    SoaVec(mires_jir_ssa::repr::SoaVecMeta),
}

/// Queued post-walk promotion hoisting a `VecAsMutSlice` / `NativeVecAsMutSlice` call or
/// `OpKind::NativeVec(AsMutSlice)` to a dominating slice site so `&[T]` and `&mut [T]` share one
/// `.buf`/`.len` read via `&*s`/`&mut *s`.
pub(super) struct PromotedVecSlice {
    def_bb: RBlockId,
    op: PromotedVecSliceOp,
    mut_slice_ty: TypeId,
    orig_mutable: bool,
    vec_source: PromotedVecArg,
    consumers: Vec<(RBlockId, ValueId, bool)>,
}

/// Atomic rollback checkpoint bundling all scoped tables in [`GvnState`] so individual
/// undo marks cannot be transposed or partially rolled back.
#[must_use]
pub(super) struct GvnScopeMark {
    exprs: usize,
    loads: usize,
    diamond_exprs: usize,
    diamond_loads: usize,
    thin_borrows: usize,
    vec_slices: usize,
    deref_alias: usize,
    known_asserts: usize,
    known_val: usize,
    known_host_obj: usize,
    subst: usize,
}

pub(super) struct GvnState<'a> {
    pub(super) table: &'a TypeTable,
    pub(super) interns: Option<&'a Interns>,
    pub(super) effects: Option<&'a EffectsSummaries>,
    pub(super) field_effects: Option<&'a FieldEffects>,
    pub(super) func_effects: Option<FnEffectSummary>,
    pub(super) defs: DefsTable,
    /// Packed `FLAG_EXCLUDED` / `FLAG_MUTATED` / `FLAG_WRITTEN` / `FLAG_MOVED` bits per value.
    pub(super) val_flags: IndexVec<ValueId, u8>,
    /// Local cells whose address is taken by `BorrowView`, `RawView`, or non-trivial `Drop`.
    pub(super) addr_taken_cells: IndexVec<CellId, bool>,
    /// Lazy use-site index built only when `func` has at least two eligible indirect `Deref` ops.
    pub(super) indirect_uses: Option<IndirectUseIndex>,
    /// Audited metadata for recorded strictly read-only indirect `Deref` values.
    pub(super) indirect_deref_info: BTreeMap<ValueId, IndirectDerefRecord>,
    /// Function-wide (non-scoped) reuse state preventing Case 1 / Case 2 interference across
    /// sibling dominator branches or repeated hand-offs of a consumed indirect `Deref`.
    pub(super) indirect_deref_reuse: BTreeMap<ValueId, IndirectReuseState>,
    /// Tagged-object indirect enum field values already shared by `LoadKey::IndirectObjectField`
    /// CSE (must not later be handed off by an enclosing Case 2 indirect `Deref` hand-off).
    pub(super) shared_indirect_objects: BTreeSet<ValueId>,
    /// Interior indirect object values owned by a Case 2 handed-off `Deref` (must not later be
    /// shared by `LoadKey::IndirectObjectField` CSE).
    pub(super) handed_off_indirect_objects: BTreeSet<ValueId>,
    /// Dominator-tree merge epoch: incremented on entering any multi-predecessor merge block or
    /// `Invoke` unwind edge and restored on exit. Equal epochs prove every intermediate block from
    /// `def_bb` to `bb` has a single reachable predecessor, so `bb` executes at most once per
    /// dynamic execution of `def_bb`.
    pub(super) merge_epoch: u32,
    pub(super) next_merge_epoch: u32,
    pub(super) exprs: ScopedMap<ExprKey, ValueId>,
    pub(super) loads: ScopedMap<LoadKey, ValueId>,
    /// Pure (no-memory-read) 2-arm diamond merges surviving calls and stores in the dominator scope.
    pub(super) diamond_exprs: ScopedMap<DiamondKey, ValueId>,
    /// Memory-reading 2-arm diamond merges `(canon_param, cells_read)` invalidated on memory writes.
    pub(super) diamond_loads: ScopedMap<DiamondKey, (ValueId, Vec<CellId>)>,
    /// Live dominating thin indirect borrows `(root, path) -> (val, is_mutable)` for prefix
    /// re-rooting of deeper `BorrowView`s (e.g. `f.f5[c].variant.field` -> `v_kind.variant.field`).
    pub(super) thin_borrows: ScopedMap<(PlaceRoot, Vec<ProjKey>), (ValueId, bool)>,
    /// Live dominating `Vec::as_slice` / `Vec::as_mut_slice` views keyed by canonical `Vec`
    /// receiver (`recv -> (slice_val, repr, is_mut)`) for cross-mutability slice sharing.
    pub(super) vec_slices: ScopedMap<RecvKey, (ValueId, VecSliceRepr, bool)>,
    /// Live snapshot aliases `val -> (root, path)` for unmutated `val = Deref(ptr)` / `CellLoad(c)`
    /// aggregates while `(root, path)` has not been mutated since the snapshot.
    pub(super) deref_alias: ScopedMap<ValueId, (PlaceRoot, Vec<ProjKey>)>,
    /// Dominating assertions (`AssertKey`) already verified on every path to the current point.
    pub(super) known_asserts: ScopedMap<AssertKey, ()>,
    pub(super) known_val: ScopedDenseMap<(u128, IntBytes)>,
    /// Values proven to satisfy `HostIntrinsic::IsObject(v) == true` (`typeof v === "object" &&
    /// v !== null`) along the dominating path.
    pub(super) known_host_obj: ScopedDenseMap<bool>,
    pub(super) subst: ScopedDenseMap<ValueId>,
    /// Values whose `OpKind::Move(v)` uses must be normalized to `OpKind::Copy(v)` at pass exit
    /// because GVN shared `v` across multiple dominated uses.
    pub(super) promoted_moves: BTreeSet<ValueId>,
    /// Intra-block overwritten `OpKind::StoreThrough` indices queued for post-walk compaction so
    /// `self.defs` op indices stay valid across the entire dominator walk.
    pub(super) dead_stores: BTreeMap<RBlockId, Vec<usize>>,
    /// Dominating thin indirect borrows queued for post-walk `&T` -> `&mut T` / moved-`&mut`
    /// promotion (applied after `sweep_dead_stores` so `self.defs` stays valid during the walk).
    pub(super) promoted_thin_borrows: BTreeMap<ValueId, PromotedThinBorrow>,
    /// Dominating `Vec` slice calls queued for post-walk `&[T]` -> `&mut [T]` / moved-`&mut [T]`
    /// promotion.
    pub(super) promoted_vec_slices: BTreeMap<ValueId, PromotedVecSlice>,
    pub(super) emit_dynamic_witness: bool,
    pub(super) bool_ty: Option<TypeId>,
    pub(super) shadow_blocks: BTreeSet<RBlockId>,
    pub(super) shadow_vals: BTreeSet<ValueId>,
    pub(super) shadow_checks: Vec<GvnShadowSite>,
    pub(super) changed: bool,
}

impl GvnState<'_> {
    #[inline]
    pub(super) fn is_excluded(&self, v: ValueId) -> bool {
        (self.val_flags[v] & FLAG_EXCLUDED) != 0
    }

    #[inline]
    pub(super) fn is_mutated(&self, v: ValueId) -> bool {
        (self.val_flags[v] & FLAG_MUTATED) != 0
    }

    #[inline]
    pub(super) fn is_written(&self, v: ValueId) -> bool {
        (self.val_flags[v] & FLAG_WRITTEN) != 0
    }

    #[inline]
    pub(super) fn is_moved(&self, v: ValueId) -> bool {
        (self.val_flags[v] & FLAG_MOVED) != 0
    }

    /// True iff `v` is safe to record and reuse across multiple dominated uses (not mutated/excluded,
    /// and if `v` is moved, its type is guaranteed safe for `Move -> Copy` normalization).
    #[inline]
    pub(super) fn can_share_val(&self, func: &Func, v: ValueId) -> bool {
        !self.is_excluded(v)
            && (!self.is_moved(v) || is_move_to_copy_safe(self.table, func.values[v]))
    }

    /// True iff `v` is a canonical tagged-object JS enum (`{ TAG, ... }`) whose every use in `func`
    /// is strictly a read-only `Discriminant` or `Field` projection (never moved, cloned, mutated,
    /// borrowed, or passed to a call/store/terminator).
    #[inline]
    pub(super) fn can_share_indirect_enum_field(&self, func: &Func, v: ValueId) -> bool {
        (self.val_flags[v]
            & (FLAG_EXCLUDED | FLAG_MUTATED | FLAG_WRITTEN | FLAG_MOVED | FLAG_NON_PROJ_USE))
            == 0
            && is_tagged_object_enum_ty(self.table, func.values[v])
    }

    /// Records a value substitution `from -> to`, scheduling `Move(to) -> Copy(to)` normalization
    /// whenever either side was previously moved.
    #[inline]
    pub(super) fn record_subst(&mut self, func: &Func, from: ValueId, to: ValueId) {
        if from == to {
            return;
        }
        if (self.is_moved(from) || self.is_moved(to))
            && is_move_to_copy_safe(self.table, func.values[to])
        {
            self.promoted_moves.insert(to);
        }
        self.subst.insert(from, to);
    }

    pub(super) fn normalize_promoted_moves(&mut self, func: &mut FuncMut<'_>) {
        if self.promoted_moves.is_empty() {
            return;
        }
        for bb_idx in 0..func.blocks.len() {
            let bb = RBlockId(bb_idx as u32);
            let mut has_match = false;
            for op in &func.blocks[bb].plain_ops {
                if let OpKind::Move(src) = op.kind {
                    if self.promoted_moves.contains(&src) {
                        has_match = true;
                        break;
                    }
                }
            }
            if has_match {
                for op in func.plain_ops_mut(bb) {
                    if let OpKind::Move(src) = op.kind {
                        if self.promoted_moves.contains(&src) {
                            op.kind = OpKind::Copy(src);
                            self.changed = true;
                        }
                    }
                }
            }
        }
    }

    pub(super) fn mark(&self) -> GvnScopeMark {
        GvnScopeMark {
            exprs: self.exprs.mark(),
            loads: self.loads.mark(),
            diamond_exprs: self.diamond_exprs.mark(),
            diamond_loads: self.diamond_loads.mark(),
            thin_borrows: self.thin_borrows.mark(),
            vec_slices: self.vec_slices.mark(),
            deref_alias: self.deref_alias.mark(),
            known_asserts: self.known_asserts.mark(),
            known_val: self.known_val.mark(),
            known_host_obj: self.known_host_obj.mark(),
            subst: self.subst.mark(),
        }
    }

    pub(super) fn rollback(&mut self, mark: GvnScopeMark) {
        self.exprs.rollback(mark.exprs);
        self.loads.rollback(mark.loads);
        self.diamond_exprs.rollback(mark.diamond_exprs);
        self.diamond_loads.rollback(mark.diamond_loads);
        self.thin_borrows.rollback(mark.thin_borrows);
        self.vec_slices.rollback(mark.vec_slices);
        self.deref_alias.rollback(mark.deref_alias);
        self.known_asserts.rollback(mark.known_asserts);
        self.known_val.rollback(mark.known_val);
        self.known_host_obj.rollback(mark.known_host_obj);
        self.subst.rollback(mark.subst);
    }

    pub(super) fn clear_loads(&mut self) {
        self.loads.clear();
        self.diamond_loads.clear();
        self.thin_borrows.clear();
        self.vec_slices.clear();
        self.deref_alias.clear();
    }

    #[inline]
    pub(super) fn def_kind<'f>(&self, func: &'f Func, v: ValueId) -> Option<&'f OpKind> {
        let (block, idx) = self.defs.get(v).copied().flatten()?;
        func.blocks.get(block)?.op(idx as usize).map(|op| &op.kind)
    }

    #[inline]
    pub(super) fn resolve_subst(&self, mut v: ValueId) -> ValueId {
        if self.subst.is_empty() {
            return v;
        }
        for _ in 0..16 {
            let Some(next) = self.subst.get(v) else {
                break;
            };
            if next == v {
                break;
            }
            v = next;
        }
        v
    }

    /// Key-only canonical value: chases `subst` and peels direct non-cloned `Copy`/`Move` chains
    /// without ever emitting a moved value into IR.
    pub(super) fn key_val(&self, func: &Func, v: ValueId) -> ValueId {
        let mut cur = self.resolve_subst(v);
        for _ in 0..16 {
            let Some(OpKind::Copy(src) | OpKind::Move(src)) = self.def_kind(func, cur) else {
                break;
            };
            let cur_def = func.values[cur];
            let src_def = func.values[*src];
            let carrier_ok = (cur_def.carrier == Carrier::Baseline
                && src_def.carrier == Carrier::Baseline
                && is_cse_result_ty(self.table, cur_def))
                || (cur_def.carrier == Carrier::NativeMap && src_def.carrier == Carrier::NativeMap)
                || (cur_def.carrier == Carrier::NativeRc && src_def.carrier == Carrier::NativeRc)
                || (cur_def.carrier == Carrier::NativeVec && src_def.carrier == Carrier::NativeVec)
                || (cur_def.carrier == Carrier::SoaVec && src_def.carrier == Carrier::SoaVec);
            if !carrier_ok
                || cur_def.ty != src_def.ty
                || self.is_mutated(cur)
                || self.is_mutated(*src)
            {
                break;
            }
            let next = self.resolve_subst(*src);
            if next == cur {
                break;
            }
            cur = next;
        }
        cur
    }

    pub(super) fn operand_key(&self, func: &Func, v: ValueId) -> OperandKey {
        let k = self.key_val(func, v);
        let def = func.values[k];
        if is_cse_result_ty(self.table, def) {
            if let Some(OpKind::Const(ConstTree::Scalar { bits, width })) = self.def_kind(func, k) {
                return OperandKey::Const {
                    bits: canonical_scalar_bits(self.table, def.ty, *bits, width.bytes()),
                    ty: def.ty,
                };
            }
        }
        OperandKey::Val(k)
    }

    pub(super) fn proj_key(&self, func: &Func, proj: Proj) -> ProjKey {
        match proj {
            Proj::Deref => ProjKey::Deref,
            Proj::Field { field, ty } => ProjKey::Field { field, ty },
            Proj::Index(idx) => {
                let op_key = self.operand_key(func, idx);
                if let OperandKey::Const { bits, ty } = op_key {
                    if matches!(self.table.int_info(ty), Some((false, _))) {
                        if let Ok(offset) = u64::try_from(bits) {
                            return ProjKey::ConstIndex {
                                offset,
                                from_end: false,
                            };
                        }
                    }
                }
                ProjKey::Index(op_key)
            }
            Proj::ConstantIndex {
                offset, from_end, ..
            } => ProjKey::ConstIndex { offset, from_end },
            Proj::Subslice { from, to, from_end } => ProjKey::Subslice { from, to, from_end },
            Proj::Downcast { variant } => ProjKey::Downcast { variant },
        }
    }

    pub(super) fn root_key(&self, func: &Func, root: Root) -> PlaceRoot {
        match root {
            Root::Value(v) => PlaceRoot::Value(self.key_val(func, v)),
            Root::Cell(c) => PlaceRoot::Cell(c),
        }
    }

    #[inline]
    pub(super) fn can_emit_gvn_shadow(
        &self,
        func: &Func,
        actual: ValueId,
        expected: ValueId,
    ) -> bool {
        if !self.emit_dynamic_witness || actual == expected || self.bool_ty.is_none() {
            return false;
        }
        let a_def = func.values[actual];
        let e_def = func.values[expected];
        a_def.ty == e_def.ty
            && a_def.carrier == Carrier::Baseline
            && e_def.carrier == Carrier::Baseline
            && dynamic_witness::is_checkable_scalar_ty(self.table, a_def.ty)
    }

    fn record_or_subst_expr(&mut self, func: &Func, key: ExprKey, res: ValueId) -> bool {
        if let Some(&existing) = self.exprs.get(&key) {
            let target = self.resolve_subst(existing);
            self.record_subst(func, res, target);
            true
        } else {
            self.exprs.insert(key, res);
            false
        }
    }

    pub(super) fn process_block(
        &mut self,
        func: &mut FuncMut<'_>,
        bb: RBlockId,
        witnesses: &mut Vec<ClosedWitness>,
    ) {
        let mut pending_dead_stores = PendingStores::new();
        let plain_len = func.blocks[bb].plain_ops.len();
        for idx in 0..plain_len {
            if !self.subst.is_empty() {
                let mut needs_subst = false;
                func.blocks[bb].plain_ops[idx].kind.for_each_use(|v| {
                    if self.resolve_subst(v) != v {
                        needs_subst = true;
                    }
                });
                if needs_subst {
                    func.plain_ops_mut(bb)[idx].kind.visit_values_mut(|v| {
                        let r = self.resolve_subst(*v);
                        if r != *v {
                            *v = r;
                        }
                    });
                    self.changed = true;
                }
            }
            self.analyze_plain_op(func, bb, idx, &mut pending_dead_stores);
        }

        if !self.subst.is_empty() {
            let mut needs_subst = false;
            if let Some(invoke_op) = func.blocks[bb].invoke_op() {
                invoke_op.kind.for_each_use(|v| {
                    if self.resolve_subst(v) != v {
                        needs_subst = true;
                    }
                });
            }
            if needs_subst {
                if let Some(invoke_op) = func.block_mut(bb).invoke_op_mut() {
                    invoke_op.visit_values_mut(|v| {
                        let r = self.resolve_subst(*v);
                        if r != *v {
                            *v = r;
                        }
                    });
                    self.changed = true;
                }
            }
        }
        if let Some(invoke_op) = func.blocks[bb].invoke_op() {
            if (!self.loads.is_empty()
                || !self.diamond_loads.is_empty()
                || !self.deref_alias.is_empty()
                || !self.thin_borrows.is_empty()
                || !self.vec_slices.is_empty())
                && may_mutate_memory(invoke_op, func, self.table, self.interns, self.effects)
            {
                self.invalidate_for_op(func, invoke_op);
            }
        }

        if !self.subst.is_empty() {
            let mut needs_subst = false;
            func.blocks[bb].term.for_each_use(|v| {
                if self.resolve_subst(v) != v {
                    needs_subst = true;
                }
            });
            if needs_subst {
                func.term_mut(bb).visit_values_mut(|v| {
                    let r = self.resolve_subst(*v);
                    if r != *v {
                        *v = r;
                    }
                });
                self.changed = true;
            }
        }

        if !self.known_val.is_empty() {
            if let Some((target, args, witness)) = self.try_fold_switch(func, bb) {
                witnesses.push(witness);
                *func.term_mut(bb) = RTerm::Goto(BlockTarget::new(target, args));
                self.changed = true;
            }
        }
    }

    fn analyze_plain_op(
        &mut self,
        func: &mut FuncMut<'_>,
        bb: RBlockId,
        idx: usize,
        pending_dead_stores: &mut PendingStores,
    ) {
        let op_result = func.blocks[bb].plain_ops[idx].result;

        // Leave shadow re-reads and comparisons emitted by earlier passes (LICM) untouched so
        // GVN never deduplicates or forwards them against the hoisted value they verify.
        if !self.shadow_vals.is_empty() && op_result.is_some_and(|r| self.shadow_vals.contains(&r))
        {
            match func.blocks[bb].plain_ops[idx].kind {
                OpKind::Deref(ptr) => {
                    self.flush_pending_dead_stores_on_deref(func, ptr, pending_dead_stores);
                }
                OpKind::CellLoad(_) => pending_dead_stores.clear(),
                _ => {
                    let op = &func.blocks[bb].plain_ops[idx];
                    self.update_pending_dead_stores_for_other_op(func, op, pending_dead_stores);
                }
            }
            return;
        }

        if self.dispatch_special_plain_op(func, bb, idx, op_result, pending_dead_stores) {
            return;
        }
        if self.try_fold_known_host_predicate(func, bb, idx, op_result) {
            return;
        }

        let op = &func.blocks[bb].plain_ops[idx];
        self.update_pending_dead_stores_for_other_op(func, op, pending_dead_stores);

        let has_cached_loads = !self.loads.is_empty()
            || !self.diamond_loads.is_empty()
            || !self.deref_alias.is_empty()
            || !self.thin_borrows.is_empty()
            || !self.vec_slices.is_empty();
        if has_cached_loads && may_mutate_memory(op, func, self.table, self.interns, self.effects) {
            match op.kind {
                OpKind::CellStore { cell, .. } | OpKind::CellAlloc(cell)
                    if !self.addr_taken_cells[cell] =>
                {
                    self.invalidate_local_cell(cell);
                }
                _ => self.invalidate_for_op(func, op),
            }
            return;
        }

        let Some(res) = op_result else {
            return;
        };
        let res_def = func.values[res];
        self.propagate_deref_alias(func, op, res, res_def);
        if !self.is_cse_candidate_op(func, op, res, res_def, has_cached_loads) {
            return;
        }

        let site = OpSite {
            bb,
            idx,
            res,
            res_ty: res_def.ty,
        };
        match &op.kind {
            // Direct non-cloned `Copy(src)` / `Move(src)` is an exact SSA identity when neither
            // side is mutated. Preserve `Copy(param)`/`Move(param)` sentinels inserted by
            // `partial_escape`.
            OpKind::Copy(src) | OpKind::Move(src) => {
                if self.can_share_val(func, *src)
                    && !func.params().contains(src)
                    && func.values[*src].ty == res_def.ty
                {
                    let target = self.resolve_subst(*src);
                    if target != res {
                        self.record_subst(func, res, target);
                    }
                }
            }
            OpKind::Binary { .. } => self.gvn_binary(func, res, res_def.ty, &op.kind),
            OpKind::Unary { op: un, v, ty } => {
                self.gvn_unary(func, site, res_def, *un, *v, *ty);
            }
            OpKind::VtableEq { fat, vtable } => {
                let key = ExprKey::VtableEq {
                    fat: self.key_val(func, *fat),
                    vtable: *vtable,
                    res_ty: res_def.ty,
                };
                self.record_or_subst_expr(func, key, res);
            }
            OpKind::Cast { .. } => self.gvn_cast(func, res, res_def, &op.kind),
            OpKind::Intrinsic { name, args, .. } => {
                self.gvn_intrinsic(func, res, res_def.ty, *name, args);
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => self.gvn_field(func, site, *base, *variant, *field),
            OpKind::Discriminant(base) => {
                let key = LoadKey::Discriminant {
                    base: self.key_val(func, *base),
                    ty: res_def.ty,
                };
                self.record_or_subst_load(func, bb, idx, key, res);
            }
            OpKind::NativeMap(m) => self.gvn_native_map(func, site, m),
            OpKind::NativeRc(rc) => self.gvn_native_rc(func, site, rc),
            OpKind::NativeVec(nv) => {
                use mires_jir_ssa::repr::NativeVecAction as A;
                if let Some(recv_arg) = match nv.action {
                    A::Len { vec }
                    | A::IsEmpty { vec }
                    | A::Capacity { vec }
                    | A::AsPtr { vec }
                    | A::AsMutPtr { vec }
                    | A::AsSlice { vec }
                    | A::AsMutSlice { vec } => Some(vec),
                    _ => None,
                } {
                    let std_op = nv.action.std_op();
                    self.gvn_std_read(func, site, std_op, recv_arg, StdReadSource::NativeVec);
                }
            }
            OpKind::SoaVec(soa) => {
                use mires_jir_ssa::repr::SoaVecAction as A;
                match soa.action {
                    A::Capacity { vec }
                    | A::AsPtr { vec }
                    | A::AsMutPtr { vec }
                    | A::AsSlice { vec }
                    | A::AsMutSlice { vec } => {
                        if let Some(std_op) = soa.action.std_op() {
                            self.gvn_std_read(func, site, std_op, vec, StdReadSource::SoaVec);
                        }
                    }
                    A::SliceGetUnchecked { slice, index } => {
                        self.gvn_soa_slice_get_unchecked(
                            func, res, res_def.ty, soa.meta, slice, index,
                        );
                    }
                    _ => {}
                }
            }
            OpKind::Call {
                semantic: CallSemantic::Standard(std_op),
                args,
                ..
            } if args.len() == 1 => {
                let std_op = *std_op;
                let recv_arg = args[0];
                self.gvn_std_read(func, site, std_op, recv_arg, StdReadSource::Call);
            }
            OpKind::Call {
                semantic: semantic @ CallSemantic::Host(_),
                args,
                ..
            } => self.gvn_js_string_op(func, site, semantic, args),
            _ => {}
        }
    }

    /// Dispatches memory-effecting and potentially panicking plain ops (`Assert`, `StoreThrough`,
    /// `Deref`, `CellLoad`) before pure/CSE analysis. Returns `true` when handled.
    fn dispatch_special_plain_op(
        &mut self,
        func: &mut FuncMut<'_>,
        bb: RBlockId,
        idx: usize,
        op_result: Option<ValueId>,
        pending_dead_stores: &mut PendingStores,
    ) -> bool {
        enum SpecialOp {
            Assert {
                cond: ValueId,
                expected: bool,
                bounds: Option<(ValueId, ValueId)>,
            },
            StoreThrough {
                ptr: ValueId,
                v: ValueId,
            },
            Deref(ValueId),
            CellLoad(CellId),
            BorrowView {
                mutable: bool,
            },
            Other,
        }
        let special = match &func.blocks[bb].plain_ops[idx].kind {
            OpKind::Assert {
                cond,
                expected,
                msg,
                ..
            } => SpecialOp::Assert {
                cond: *cond,
                expected: *expected,
                bounds: match msg {
                    RAssertMessage::BoundsCheck { index, length } if *expected => {
                        Some((*index, *length))
                    }
                    _ => None,
                },
            },
            OpKind::StoreThrough { ptr, v } => SpecialOp::StoreThrough { ptr: *ptr, v: *v },
            OpKind::Deref(ptr) => SpecialOp::Deref(*ptr),
            OpKind::CellLoad(cell) => SpecialOp::CellLoad(*cell),
            OpKind::BorrowView { mutable, .. } => SpecialOp::BorrowView { mutable: *mutable },
            _ => SpecialOp::Other,
        };
        match special {
            // Eliminate dominated duplicate `Assert`s whose exact `(cond, expected)` or canonical
            // `(index, length)` bounds check was already enforced by a dominating `Assert`, while
            // leaving `Switch`-guarded first bounds checks for `opt::range`'s witnessed BCE.
            SpecialOp::Assert {
                cond,
                expected,
                bounds,
            } => {
                let mut bounds_key: Option<AssertKey> = None;
                if let Some((b_idx, b_len)) = bounds {
                    let b_idx_k = self.operand_key(func, b_idx);
                    let b_len_k = self.operand_key(func, b_len);
                    let cond_matches_bounds = match self.def_kind(func, self.key_val(func, cond)) {
                        Some(OpKind::Binary {
                            op: BinaryOp::Lt,
                            l,
                            r,
                            ty,
                        }) if matches!(self.table.int_info(*ty), Some((false, _))) => {
                            self.operand_key(func, *l) == b_idx_k
                                && self.operand_key(func, *r) == b_len_k
                        }
                        Some(OpKind::Binary {
                            op: BinaryOp::Gt,
                            l,
                            r,
                            ty,
                        }) if matches!(self.table.int_info(*ty), Some((false, _))) => {
                            self.operand_key(func, *r) == b_idx_k
                                && self.operand_key(func, *l) == b_len_k
                        }
                        _ => false,
                    };
                    if cond_matches_bounds {
                        bounds_key = Some(AssertKey::BoundsCheck {
                            index: b_idx_k,
                            length: b_len_k,
                        });
                    }
                }
                if is_bool_ty(self.table, func.values[cond].ty) {
                    let k = self.key_val(func, cond);
                    let cond_key = AssertKey::Cond { cond: k, expected };
                    let already_asserted = !self.emit_dynamic_witness
                        && !self.shadow_blocks.contains(&bb)
                        && (self.known_asserts.get(&cond_key).is_some()
                            || bounds_key.is_some_and(|bk| self.known_asserts.get(&bk).is_some()));
                    if already_asserted {
                        self.dead_stores.entry(bb).or_default().push(idx);
                        return true;
                    }
                    pending_dead_stores.clear();
                    self.known_asserts.insert(cond_key, ());
                    if let Some(bk) = bounds_key {
                        self.known_asserts.insert(bk, ());
                    }
                    self.record_known_value(func, k, u128::from(expected), IntBytes::B1);
                } else {
                    pending_dead_stores.clear();
                }
                true
            }
            SpecialOp::StoreThrough { ptr, v } => {
                self.analyze_store_through(func, bb, idx, ptr, v, pending_dead_stores);
                true
            }
            SpecialOp::Deref(ptr) => {
                self.analyze_deref_op(func, bb, idx, ptr, op_result, pending_dead_stores);
                true
            }
            SpecialOp::CellLoad(cell) => {
                self.analyze_cell_load_op(func, bb, idx, cell, op_result, pending_dead_stores);
                true
            }
            SpecialOp::BorrowView { mutable } => {
                let op = &func.blocks[bb].plain_ops[idx];
                self.update_pending_dead_stores_for_other_op(func, op, pending_dead_stores);
                self.analyze_borrow_view_op(func, bb, idx, op_result, mutable);
                true
            }
            SpecialOp::Other => false,
        }
    }

    /// Queues a dominating thin indirect `BorrowView` `dom_val` for post-walk promotion to a
    /// shared `&mut` thin borrow (`v_dom_mut`) when every deref along its canonical place traverses
    /// `&mut`, optionally appending a dominated consumer `(c_bb, c_val, c_mut)` that will reborrow
    /// from `v_dom_mut`.
    fn try_queue_thin_borrow_promotion(
        &mut self,
        func: &Func,
        dom_val: ValueId,
        mut_ty: TypeId,
        consumer: Option<(RBlockId, ValueId, bool)>,
    ) -> bool {
        if self.shadow_vals.contains(&dom_val)
            || self.is_excluded(dom_val)
            || func.values[dom_val].carrier != Carrier::Baseline
            || is_thin_indirect_borrow_ty(self.table, mut_ty) != Some(true)
            || self.table.pointee(func.values[dom_val].ty) != self.table.pointee(mut_ty)
        {
            return false;
        }
        // Keep field-projected `&mut` borrows on native map/set carriers intact so `mem::take` /
        // `mem::replace` can rebind the parent field in O(1) rather than going through an
        // indirect thin-borrow overwrite.
        if self
            .table
            .pointee(mut_ty)
            .and_then(|p| self.table.get(self.table.peeled(p)))
            .is_some_and(|desc| {
                matches!(
                    desc.boundary_kind(),
                    BoundaryKind::StdHashMap | BoundaryKind::StdHashSet | BoundaryKind::HostHashMap
                ) || desc.candidate() == RepresentationCandidate::BTreeMap
            })
        {
            return false;
        }
        if let Some(entry) = self.promoted_thin_borrows.get_mut(&dom_val) {
            if entry.mut_ty != mut_ty {
                return false;
            }
            if let Some(c) = consumer {
                entry.consumers.push(c);
            }
            return true;
        }
        let Some((def_bb, def_idx)) = self.defs.get(dom_val).copied().flatten() else {
            return false;
        };
        let Some(def_op) = func.blocks[def_bb].plain_ops.get(def_idx as usize) else {
            return false;
        };
        if def_op.result != Some(dom_val) {
            return false;
        }
        let OpKind::BorrowView {
            root: orig_root,
            mutable: orig_mutable,
            ..
        } = &def_op.kind
        else {
            return false;
        };
        let Some((resolved_root, resolved_path)) = self.resolve_borrow_place(func, dom_val) else {
            return false;
        };
        if resolved_path.is_empty()
            || !matches!(resolved_path.last(), Some(ProjKey::Field { .. }))
            || !is_safe_ref_place(func, self.table, resolved_root, &resolved_path)
            || !path_all_derefs_mutable(func, self.table, resolved_root, &resolved_path)
        {
            return false;
        }
        let root = match resolved_root {
            PlaceRoot::Cell(c) => Root::Cell(c),
            PlaceRoot::Value(rv) => {
                if resolved_path.first() != Some(&ProjKey::Deref)
                    || self.is_mutated(rv)
                    || rv == dom_val
                    || (self.is_moved(rv) && *orig_root != Root::Value(rv))
                {
                    return false;
                }
                Root::Value(rv)
            }
        };
        let mut projs = Vec::with_capacity(resolved_path.len());
        for &step in &resolved_path {
            match step {
                ProjKey::Deref => projs.push(Proj::Deref),
                ProjKey::Field { field, ty } => projs.push(Proj::Field { field, ty }),
                ProjKey::Downcast { variant } => projs.push(Proj::Downcast { variant }),
                ProjKey::Index(_) | ProjKey::ConstIndex { .. } | ProjKey::Subslice { .. } => {
                    return false;
                }
            }
        }
        self.promoted_thin_borrows.insert(
            dom_val,
            PromotedThinBorrow {
                def_bb,
                root,
                path: projs,
                mut_ty,
                orig_mutable: *orig_mutable,
                consumers: consumer.into_iter().collect(),
            },
        );
        true
    }

    /// CSEs and prefix-re-roots real thin indirect `BorrowView`s (e.g. `a.graph.nodes.slots` and
    /// SoA column objects `f.f5[c]`) while leaving synthetic views and `SoaElem`-ending `Index`
    /// views untouched.
    fn analyze_borrow_view_op(
        &mut self,
        func: &mut FuncMut<'_>,
        bb: RBlockId,
        idx: usize,
        op_result: Option<ValueId>,
        mutable: bool,
    ) {
        let Some(res) = op_result else {
            return;
        };
        let Some((resolved_root, resolved_path)) = self.resolve_borrow_place(func, res) else {
            return;
        };
        if resolved_path.is_empty()
            || !is_safe_ref_place(func, self.table, resolved_root, &resolved_path)
        {
            return;
        }

        let res_def = func.values[res];
        let can_share_res = self.can_share_val(func, res);
        let thin_ref_mut = if res_def.carrier == Carrier::Baseline
            && !self.is_excluded(res)
            && !self.is_mutated(res)
            && (matches!(resolved_path.last(), Some(ProjKey::Field { .. }))
                || (!mutable
                    && matches!(
                        resolved_path.last(),
                        Some(ProjKey::Index(_) | ProjKey::ConstIndex { .. })
                    ))) {
            is_thin_indirect_borrow_ty(self.table, res_def.ty)
        } else {
            None
        };

        // 1. Exact-type `ThinBorrow` CSE: strictly real `TypeKind::Reference` with
        //    `PointerForm::Thin` to an indirect pointee, ending in `ProjKey::Field` (or a shared
        //    immutable `ProjKey::Index` / `ConstIndex` element borrow, never mutable `SoaElem`).
        if thin_ref_mut.is_some() && can_share_res {
            let load_key = LoadKey::ThinBorrow {
                root: resolved_root,
                path: resolved_path.clone(),
                ty: res_def.ty,
            };
            if let Some(&existing) = self.loads.get(&load_key) {
                let target = self.resolve_subst(existing);
                if target != res && self.can_share_val(func, target) {
                    self.record_subst(func, res, target);
                    return;
                }
            }
        }

        // 1b. Cross-mutability `&T` -> `&mut T` (and moved `&mut T` -> `&mut T`) promotion:
        //     when a dominating thin indirect borrow for the exact same place exists along a
        //     mutable deref chain (e.g. `g = &b.graph.nodes.slots` followed by
        //     `l = &mut b.graph.nodes.slots`), hoist one `&mut` borrow to `g`'s site and reborrow
        //     both `&*v_dom` and `&mut *v_dom`, avoiding the redundant path reload without ever
        //     violating move semantics.
        if thin_ref_mut == Some(true) && !self.shadow_vals.contains(&res) {
            let prefix_key = (resolved_root, resolved_path.clone());
            if let Some(&(dom_val, _)) = self.thin_borrows.get(&prefix_key) {
                let target = self.resolve_subst(dom_val);
                if target != res
                    && self.try_queue_thin_borrow_promotion(
                        func,
                        target,
                        res_def.ty,
                        Some((bb, res, true)),
                    )
                {
                    return;
                }
            }
        }

        // 2. Prefix re-rooting (and shared `&*x` reborrowing from a dominating `&mut` thin
        //    borrow of the exact same place): if a live dominating `ThinBorrow` covers a prefix
        //    (or the full place with `prefix_mut && !mutable`) with compatible mutability,
        //    re-root this `BorrowView` onto it (`BorrowView(Root::Value(prefix_val), [Deref, ...])`).
        let (cur_root_val, cur_is_single_deref) = match &func.blocks[bb].plain_ops[idx].kind {
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            } => (Some(*v), matches!(path.as_slice(), [Proj::Deref])),
            _ => (None, false),
        };
        let allow_full_shared_reborrow =
            thin_ref_mut == Some(false) && can_share_res && !mutable && !cur_is_single_deref;
        let max_prefix_len = if allow_full_shared_reborrow {
            resolved_path.len()
        } else {
            resolved_path.len().saturating_sub(1)
        };
        if !self.thin_borrows.is_empty() && max_prefix_len >= 1 {
            let mut reroot: Option<(ValueId, Vec<Proj>)> = None;
            for prefix_len in (1..=max_prefix_len).rev() {
                let prefix_key = (resolved_root, resolved_path[..prefix_len].to_vec());
                let Some(&(prefix_val, prefix_mut)) = self.thin_borrows.get(&prefix_key) else {
                    continue;
                };
                if mutable && !prefix_mut {
                    continue;
                }
                if prefix_len == resolved_path.len() && !prefix_mut {
                    continue;
                }
                let target_val = self.resolve_subst(prefix_val);
                if cur_root_val == Some(target_val) || target_val == res {
                    break;
                }
                if !self.can_share_val(func, target_val) {
                    continue;
                }
                let mut tail_projs = Vec::with_capacity(resolved_path.len() - prefix_len + 1);
                tail_projs.push(Proj::Deref);
                let mut tail_ok = true;
                for &step in &resolved_path[prefix_len..] {
                    match step {
                        ProjKey::Deref => tail_projs.push(Proj::Deref),
                        ProjKey::Field { field, ty } => tail_projs.push(Proj::Field { field, ty }),
                        ProjKey::Downcast { variant } => {
                            tail_projs.push(Proj::Downcast { variant });
                        }
                        ProjKey::Index(_)
                        | ProjKey::ConstIndex { .. }
                        | ProjKey::Subslice { .. } => {
                            tail_ok = false;
                            break;
                        }
                    }
                }
                if tail_ok {
                    reroot = Some((target_val, tail_projs));
                    break;
                }
            }
            if let Some((target_val, new_path)) = reroot {
                if self.is_moved(target_val)
                    && is_move_to_copy_safe(self.table, func.values[target_val])
                {
                    self.promoted_moves.insert(target_val);
                }
                func.plain_ops_mut(bb)[idx].kind = OpKind::BorrowView {
                    root: Root::Value(target_val),
                    path: new_path,
                    mutable,
                };
                self.changed = true;
            }
        }

        // 3. Register this thin indirect field borrow for downstream exact CSE, promotion, and
        //    prefix re-rooting.
        let Some(ref_mut) = thin_ref_mut else {
            return;
        };
        if can_share_res {
            let load_key = LoadKey::ThinBorrow {
                root: resolved_root,
                path: resolved_path.clone(),
                ty: res_def.ty,
            };
            self.loads.insert(load_key, res);
        }
        let prefix_key = (resolved_root, resolved_path);
        let should_register = match self.thin_borrows.get(&prefix_key) {
            None => true,
            // Upgrade an immutable prefix entry when a mutable thin borrow for the exact same
            // place becomes available so subsequent mutable projections can also re-root.
            Some(&(_, prev_mut)) => ref_mut && !prev_mut,
        };
        if should_register {
            self.thin_borrows.insert(prefix_key, (res, ref_mut));
        }
    }

    /// Propagates whole-aggregate snapshot aliases through `Copy`/`Move` so entry
    /// `arr = Deref(state); arr[k]` shares the load cache key until `state` is mutated.
    fn propagate_deref_alias(&mut self, func: &Func, op: &Op, res: ValueId, res_def: ValueDef) {
        if res_def.carrier != Carrier::Baseline || self.is_written(res) {
            return;
        }
        if let OpKind::Copy(src) | OpKind::Move(src) = &op.kind {
            if !self.deref_alias.is_empty() && func.values[*src].ty == res_def.ty {
                let src_k = self.resolve_subst(*src);
                if let Some(place) = self
                    .deref_alias
                    .get(&src_k)
                    .or_else(|| self.deref_alias.get(src))
                    .cloned()
                {
                    self.deref_alias.insert(res, place);
                }
            }
        }
    }

    /// Fast filter: skips `is_cse_result_ty` (`TypeTable::get` lookup) for op kinds that GVN/CSE
    /// never records (`Const`, `Move`, `Aggregate`, `BorrowView`, ordinary calls).
    fn is_cse_candidate_op(
        &self,
        func: &Func,
        op: &Op,
        res: ValueId,
        res_def: ValueDef,
        has_cached_loads: bool,
    ) -> bool {
        let is_cse_op = match &op.kind {
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::VtableEq { .. }
            | OpKind::Cast { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_) => true,
            OpKind::Intrinsic { name, args, .. } => self
                .interns
                .and_then(|i| i.str(*name))
                .and_then(pure_cse_intrinsic_info)
                .is_some_and(|(arity, _)| args.len() == usize::from(arity)),
            OpKind::Call {
                semantic: CallSemantic::Standard(std_op),
                args,
                ..
            } if args.len() == 1 && StdReadOp::from_standard(*std_op).is_some() => {
                // If `has_cached_loads` was false above, verify this standard read does not mutate.
                has_cached_loads
                    || !may_mutate_memory(op, func, self.table, self.interns, self.effects)
            }
            OpKind::Call {
                semantic: semantic @ CallSemantic::Host(_),
                args,
                ..
            } => self.interns.is_some_and(|i| {
                classify_pure_js_string_op(func, self.table, i, semantic, args, Some(res)).is_some()
            }),
            OpKind::NativeMap(m) => matches!(
                m.action,
                mires_jir_ssa::repr::NativeMapAction::Len { .. }
                    | mires_jir_ssa::repr::NativeMapAction::IsEmpty { .. }
                    | mires_jir_ssa::repr::NativeMapAction::Has { .. }
                    | mires_jir_ssa::repr::NativeMapAction::Probe { .. }
                    | mires_jir_ssa::repr::NativeMapAction::SlotIsHit { .. }
                    | mires_jir_ssa::repr::NativeMapAction::SlotReadVal { .. }
                    | mires_jir_ssa::repr::NativeMapAction::SlotReadRef { mutable: false, .. }
                    | mires_jir_ssa::repr::NativeMapAction::Tier1Field { .. }
            ),
            OpKind::NativeRc(rc) => matches!(
                rc.action,
                mires_jir_ssa::repr::NativeRcAction::Deref { .. }
                    | mires_jir_ssa::repr::NativeRcAction::PtrEq { .. }
                    | mires_jir_ssa::repr::NativeRcAction::WeakPtrEq { .. }
            ),
            OpKind::NativeVec(nv) => matches!(
                nv.action,
                mires_jir_ssa::repr::NativeVecAction::Len { .. }
                    | mires_jir_ssa::repr::NativeVecAction::IsEmpty { .. }
                    | mires_jir_ssa::repr::NativeVecAction::Capacity { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
            ),
            OpKind::SoaVec(soa) => matches!(
                soa.action,
                mires_jir_ssa::repr::SoaVecAction::Capacity { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    | mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
            ),
            _ => false,
        };
        let allow_native_map_carrier = matches!(
            &op.kind,
            OpKind::NativeMap(m)
                if matches!(
                    m.action,
                    mires_jir_ssa::repr::NativeMapAction::Probe { .. }
                        | mires_jir_ssa::repr::NativeMapAction::Tier1Field { .. }
                )
        ) && res_def.carrier == Carrier::NativeMap;
        let allow_indirect_enum_field = matches!(&op.kind, OpKind::Field { variant: None, .. })
            && self.can_share_indirect_enum_field(func, res);
        // `VecAsMutSlice` / `NativeVecAsMutSlice` / `SoaVec::AsMutSlice` results (`&mut [T]`) are
        // typically moved by downstream MIR uses, so `can_share_val` is false for them; allow them
        // into `gvn_std_read` so they can reborrow from a dominating slice via `BorrowView` promotion.
        let allow_vec_slice_call = (matches!(
            &op.kind,
            OpKind::Call {
                semantic: CallSemantic::Standard(
                    StandardOperation::VecAsSlice
                        | StandardOperation::NativeVecAsSlice
                        | StandardOperation::VecAsMutSlice
                        | StandardOperation::NativeVecAsMutSlice,
                ),
                args,
                ..
            } if args.len() == 1
        ) || matches!(
            &op.kind,
            OpKind::NativeVec(nv)
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                )
        ) || matches!(
            &op.kind,
            OpKind::SoaVec(soa)
                if matches!(
                    soa.action,
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                )
        )) && !self.is_excluded(res)
            && !self.is_mutated(res)
            && is_cse_result_ty(self.table, res_def);
        is_cse_op
            && ((self.can_share_val(func, res)
                && (allow_native_map_carrier
                    || allow_indirect_enum_field
                    || is_cse_result_ty(self.table, res_def)))
                || allow_vec_slice_call)
    }

    fn gvn_intrinsic(
        &mut self,
        func: &Func,
        res: ValueId,
        res_ty: TypeId,
        name: crate::jir::interns::StrId,
        args: &[ValueId],
    ) {
        let Some(name_str) = self.interns.and_then(|i| i.str(name)) else {
            return;
        };
        let Some((arity, commutative)) = pure_cse_intrinsic_info(name_str) else {
            return;
        };
        if args.len() != usize::from(arity) {
            return;
        }
        // Never share `&mut T` results of pointer-indexing intrinsics (`slice_get_unchecked`,
        // `offset`, `arith_offset`) across dominated uses.
        if matches!(name_str, "slice_get_unchecked" | "offset" | "arith_offset")
            && matches!(
                peeled_desc(self.table, res_ty).map(|d| &d.kind),
                Some(TypeKind::Reference { mutable: true, .. })
            )
        {
            return;
        }
        let op_args = if arity == 1 {
            let a0 = self.operand_key(func, args[0]);
            [a0, a0]
        } else {
            let (mut a0, mut a1) = (
                self.operand_key(func, args[0]),
                self.operand_key(func, args[1]),
            );
            if commutative && func.values[args[0]].ty == func.values[args[1]].ty && a0 > a1 {
                std::mem::swap(&mut a0, &mut a1);
            }
            [a0, a1]
        };
        let key = ExprKey::PureIntrinsic {
            name,
            args: op_args,
            arity,
            res_ty,
        };
        self.record_or_subst_expr(func, key, res);
    }

    fn gvn_soa_slice_get_unchecked(
        &mut self,
        func: &Func,
        res: ValueId,
        res_ty: TypeId,
        meta: mires_jir_ssa::repr::SoaVecMeta,
        slice: ValueId,
        index: ValueId,
    ) {
        // Never share `&mut T` results of pointer-indexing ops (`SliceGetUnchecked`) across
        // dominated uses.
        if matches!(
            peeled_desc(self.table, res_ty).map(|d| &d.kind),
            Some(TypeKind::Reference { mutable: true, .. })
        ) {
            return;
        }
        let key = ExprKey::SoaSliceGetUnchecked {
            meta,
            slice: self.operand_key(func, slice),
            index: self.operand_key(func, index),
            res_ty,
        };
        self.record_or_subst_expr(func, key, res);
    }

    fn gvn_field(
        &mut self,
        func: &Func,
        site: OpSite,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
    ) {
        let base_k = self.key_val(func, base);
        let base_ty = func.values[base_k].ty;
        // Forward projections from an unmutated, non-union SSA `Aggregate` (such as a closure
        // capture tuple `[dir, slice, limit]`) directly to the constructing field operand,
        // unifying identical captures across distinct closure values before PEA runs.
        if !self.is_mutated(base_k) && !self.is_written(base_k) {
            if let Some(OpKind::Aggregate {
                ty: agg_ty,
                variant: agg_var,
                active_field: None,
                fields,
            }) = self.def_kind(func, base_k)
            {
                let not_union = !self.table.crosses_transparent_union(*agg_ty)
                    && !matches!(
                        peeled_desc(self.table, *agg_ty).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        }) | None
                    );
                if not_union && variant.unwrap_or(0) == *agg_var {
                    if let Some(&src) = fields.get(field as usize) {
                        let src_def = func.values[src];
                        let res_def = func.values[site.res];
                        if src_def.ty == res_def.ty
                            && src_def.carrier == res_def.carrier
                            && self.can_share_val(func, src)
                            && is_cse_result_ty(self.table, src_def)
                        {
                            let target = self.resolve_subst(src);
                            if target != site.res {
                                self.record_subst(func, site.res, target);
                                if self.can_emit_gvn_shadow(func, site.res, target) {
                                    self.changed = true;
                                    self.shadow_checks.push(GvnShadowSite {
                                        pass: WitnessPass::Gvn,
                                        block: site.bb,
                                        anchor_val: site.res,
                                        actual: ActualSource::Existing(site.res),
                                        expected: target,
                                        ty: func.values[site.res].ty,
                                        origin: func.blocks[site.bb].plain_ops[site.idx].origin,
                                    });
                                }
                                return;
                            }
                        }
                    }
                }
            }
        }
        // Projecting a field from a direct, non-indirect, unmutated SSA value (e.g. `NonZeroU32`
        // newtype unwrap or `AddWithOverflow` result tuple) is purely functional and survives
        // calls and merges in `self.exprs`.
        if !self.table.is_indirect(base_ty) && !self.is_mutated(base_k) {
            let key = ExprKey::PureField {
                base: self.operand_key(func, base),
                variant,
                field,
                res_ty: site.res_ty,
            };
            if self.record_or_subst_expr(func, key, site.res) {
                if let Some(existing) = self.subst.get(site.res) {
                    let target = self.resolve_subst(existing);
                    if self.can_emit_gvn_shadow(func, site.res, target) {
                        self.changed = true;
                        self.shadow_checks.push(GvnShadowSite {
                            pass: WitnessPass::Gvn,
                            block: site.bb,
                            anchor_val: site.res,
                            actual: ActualSource::Existing(site.res),
                            expected: target,
                            ty: func.values[site.res].ty,
                            origin: func.blocks[site.bb].plain_ops[site.idx].origin,
                        });
                    }
                }
            }
            return;
        }
        // Read-only canonical tagged-object JS enum field projection (e.g. `Node.kind` -> `f.f5[c]`
        // where every use is `Discriminant` or `Field`): share the JS object reference across
        // repeated reads and across strictly deeper subfield `StoreThrough`s into variant fields.
        if variant.is_none() && self.can_share_indirect_enum_field(func, site.res) {
            let Some((alias_root, alias_prefix)) = self.deref_alias.get(&base_k).cloned() else {
                return;
            };
            let mut full_path = Vec::with_capacity(alias_prefix.len() + 1);
            full_path.extend_from_slice(&alias_prefix);
            full_path.push(ProjKey::Field {
                field,
                ty: site.res_ty,
            });
            normalize_place_path(func, self.table, alias_root, &mut full_path);
            if !is_safe_ref_place(func, self.table, alias_root, &full_path) {
                return;
            }
            let obj_key = LoadKey::IndirectObjectField {
                root: alias_root,
                path: full_path.clone(),
                ty: site.res_ty,
            };
            if let Some(&existing) = self.loads.get(&obj_key) {
                let target = self.resolve_subst(existing);
                if target != site.res
                    && self.can_share_indirect_enum_field(func, target)
                    && !self.handed_off_indirect_objects.contains(&target)
                {
                    self.shared_indirect_objects.insert(target);
                    self.record_subst(func, site.res, target);
                }
            } else {
                self.loads.insert(obj_key, site.res);
                self.deref_alias.insert(site.res, (alias_root, full_path));
            }
            return;
        }
        // Cross-link direct `Vec<T, Global>.len` field reads (`Field(Deref(vec_ptr), len_field)`)
        // with `LoadKey::StdRead { op: StdReadOp::VecLen }` (which is also cross-linked with
        // `PtrMetadata(NativeVecAs[Mut]Slice(vec_ptr))` in `gvn_unary`).
        let vec_len_key = (variant.is_none()
            && self.interns.is_some_and(|i| {
                is_direct_global_vec_ty(self.table, base_ty)
                    && is_vec_len_field(self.table, i, base_ty, field)
            }))
        .then(|| {
            let recv = if let Some((ar, ap)) = self.deref_alias.get(&base_k) {
                if let (PlaceRoot::Value(p), [ProjKey::Deref]) = (*ar, ap.as_slice()) {
                    self.std_recv_key(func, p)
                } else {
                    RecvKey::Place {
                        root: *ar,
                        path: ap.clone(),
                    }
                }
            } else if let Some(OpKind::Deref(ptr)) = self.def_kind(func, base_k) {
                // Only link a `Deref(ptr)` whose `deref_alias` was cleared (by an intervening call
                // or merge) back to `ptr`'s place when `ptr` is guaranteed to still denote the
                // exact same `Vec` object (a plain unmutated `&Vec` reference or a closed-world
                // slot-immutable projection, never a mutable path or raw pointer).
                if let Some((root, path)) = self.resolve_safe_deref_place(func, *ptr) {
                    if let (PlaceRoot::Value(p), [ProjKey::Deref]) = (root, path.as_slice()) {
                        if (self.val_flags[p] & FLAG_MUTATED) == 0 {
                            self.std_recv_key(func, p)
                        } else {
                            RecvKey::Val(base_k)
                        }
                    } else if self.field_effects.is_some_and(|fe| {
                        super::memory::path_is_slot_immutable(
                            func,
                            self.table,
                            &self.val_flags,
                            fe,
                            root,
                            &path,
                        )
                    }) {
                        RecvKey::Place { root, path }
                    } else {
                        RecvKey::Val(base_k)
                    }
                } else {
                    RecvKey::Val(base_k)
                }
            } else {
                RecvKey::Val(base_k)
            };
            LoadKey::StdRead {
                op: StdReadOp::VecLen,
                recv,
                ty: site.res_ty,
            }
        });
        if let Some(ref vlk) = vec_len_key {
            if let Some(&existing) = self.loads.get(vlk) {
                let target = self.resolve_subst(existing);
                self.record_subst(func, site.res, target);
                if self.can_emit_gvn_shadow(func, site.res, target) {
                    self.changed = true;
                    self.shadow_checks.push(GvnShadowSite {
                        pass: WitnessPass::Gvn,
                        block: site.bb,
                        anchor_val: site.res,
                        actual: ActualSource::Existing(site.res),
                        expected: target,
                        ty: func.values[site.res].ty,
                        origin: func.blocks[site.bb].plain_ops[site.idx].origin,
                    });
                }
                return;
            }
        }
        let mut path = Vec::with_capacity(if variant.is_some() { 2 } else { 1 });
        if let Some(v) = variant {
            path.push(ProjKey::Downcast { variant: v });
        }
        path.push(ProjKey::Field {
            field,
            ty: site.res_ty,
        });
        let key = LoadKey::Place {
            root: PlaceRoot::Value(base_k),
            path,
            ty: site.res_ty,
        };
        let alias_key = self.alias_place_load_key(func, &key);
        let prev_subst = self.subst.get(site.res);
        self.record_or_subst_load_with_alias(func, site.bb, site.idx, key, alias_key, site.res);
        if self.subst.get(site.res) == prev_subst {
            if let Some(vlk) = vec_len_key {
                self.loads.insert(vlk, site.res);
            }
        }
    }

    fn native_map_key_key(
        &self,
        func: &Func,
        key: mires_jir_ssa::repr::NativeMapKey,
    ) -> NativeMapKeyKey {
        use mires_jir_ssa::repr::NativeMapKey as K;
        match key {
            K::Direct { val, is_bool } => NativeMapKeyKey::Direct {
                val: self.operand_key(func, val),
                is_bool,
            },
            K::PackedPair {
                first,
                second,
                a_bits,
                b_bits,
                a_bool,
                b_bool,
            } => NativeMapKeyKey::PackedPair {
                first: self.operand_key(func, first),
                second: self.operand_key(func, second),
                a_bits,
                b_bits,
                a_bool,
                b_bool,
            },
            K::StrRef { val } => {
                let vk = self.key_val(func, val);
                if let Some(OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::StringAsStr | StandardOperation::NativeStrAsStr,
                        ),
                    args,
                    ..
                }) = self.def_kind(func, vk)
                {
                    if let [s] = args.as_slice() {
                        let sk = self.key_val(func, *s);
                        if !self.is_mutated(sk) && !self.is_written(sk) {
                            return NativeMapKeyKey::OwnedString {
                                val: self.operand_key(func, sk),
                            };
                        }
                    }
                }
                NativeMapKeyKey::StrRef {
                    val: self.operand_key(func, val),
                }
            }
            K::OwnedString { val, .. } => NativeMapKeyKey::OwnedString {
                val: self.operand_key(func, val),
            },
            K::U16SliceRef { val } => NativeMapKeyKey::U16SliceRef {
                val: self.operand_key(func, val),
            },
            K::OwnedU16Vec { val, .. } => NativeMapKeyKey::OwnedU16Vec {
                val: self.operand_key(func, val),
            },
            K::U8SliceRef { val } => NativeMapKeyKey::U8SliceRef {
                val: self.operand_key(func, val),
            },
            K::OwnedU8Vec { val, .. } => NativeMapKeyKey::OwnedU8Vec {
                val: self.operand_key(func, val),
            },
        }
    }

    fn std_recv_key(&self, func: &Func, v: ValueId) -> RecvKey {
        match self.resolve_borrow_place(func, v) {
            Some((PlaceRoot::Value(p), path)) if path.as_slice() == [ProjKey::Deref] => {
                RecvKey::Val(self.key_val(func, p))
            }
            Some((root, path)) => RecvKey::Place { root, path },
            None => RecvKey::Val(self.key_val(func, v)),
        }
    }

    fn gvn_native_map(&mut self, func: &Func, site: OpSite, m: &mires_jir_ssa::repr::NativeMapOp) {
        use mires_jir_ssa::repr::NativeMapAction as A;
        let recv_of = |map: ValueId| self.std_recv_key(func, map);
        match &m.action {
            A::Len { map } => {
                let key = LoadKey::NativeMapLen {
                    recv: recv_of(*map),
                    ty: site.res_ty,
                };
                self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
            }
            A::IsEmpty { map } => {
                let key = LoadKey::NativeMapIsEmpty {
                    recv: recv_of(*map),
                    ty: site.res_ty,
                };
                self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
            }
            A::Has { map, key: mk } => {
                let key = LoadKey::NativeMapHas {
                    recv: recv_of(*map),
                    key: self.native_map_key_key(func, *mk),
                    ty: site.res_ty,
                };
                self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
            }
            A::Probe { map, key: mk } => {
                let key = LoadKey::NativeMapProbe {
                    recv: recv_of(*map),
                    key: self.native_map_key_key(func, *mk),
                    ty: site.res_ty,
                };
                self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
            }
            A::SlotIsHit { slot } => {
                let key = ExprKey::NativeMapSlotIsHit {
                    slot: self.key_val(func, *slot),
                    res_ty: site.res_ty,
                };
                self.record_or_subst_expr(func, key, site.res);
            }
            A::SlotReadVal { map, slot } => {
                let key = LoadKey::NativeMapSlotReadVal {
                    recv: recv_of(*map),
                    slot: self.key_val(func, *slot),
                    ty: site.res_ty,
                };
                self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
            }
            A::SlotReadRef {
                map,
                slot,
                mutable: false,
            } => {
                let key = LoadKey::NativeMapSlotReadRef {
                    recv: recv_of(*map),
                    slot: self.key_val(func, *slot),
                    ty: site.res_ty,
                };
                self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
            }
            A::Tier1Field { map, field } => {
                let key = LoadKey::NativeMapTier1Field {
                    recv: recv_of(*map),
                    field: *field,
                    ty: site.res_ty,
                };
                self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
            }
            _ => {}
        }
    }

    fn gvn_native_rc(&mut self, func: &Func, site: OpSite, rc: &mires_jir_ssa::repr::NativeRcOp) {
        use mires_jir_ssa::repr::NativeRcAction as A;
        match rc.action {
            A::Deref { recv } => {
                let key = LoadKey::StdRead {
                    op: StdReadOp::RcDeref,
                    recv: self.std_recv_key(func, recv),
                    ty: site.res_ty,
                };
                self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
            }
            A::PtrEq {
                lhs,
                rhs,
                check_meta,
            } => {
                let key = LoadKey::NativeRcPtrEq {
                    lhs: self.std_recv_key(func, lhs),
                    rhs: self.std_recv_key(func, rhs),
                    check_meta,
                    ty: site.res_ty,
                };
                self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
            }
            A::WeakPtrEq { lhs, rhs } => {
                let key = LoadKey::NativeRcWeakPtrEq {
                    lhs: self.std_recv_key(func, lhs),
                    rhs: self.std_recv_key(func, rhs),
                    ty: site.res_ty,
                };
                self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
            }
            _ => {}
        }
    }

    fn push_slice_len_shadow(
        &mut self,
        func: &Func,
        block: RBlockId,
        anchor_val: ValueId,
        source: SliceSource,
        expected_slice: ValueId,
        origin: crate::jir::OriginId,
    ) {
        if !self.emit_dynamic_witness || self.bool_ty.is_none() {
            return;
        }
        let anchor_def = func.values[anchor_val];
        if anchor_val == expected_slice
            || anchor_def.carrier != Carrier::Baseline
            || func.values[expected_slice].carrier != Carrier::Baseline
            || !dynamic_witness::is_ptr_metadata_len_ty(self.table, anchor_def.ty)
        {
            return;
        }
        let Some(len_ty) = dynamic_witness::find_u32_ty(self.table) else {
            return;
        };
        self.changed = true;
        self.shadow_checks.push(GvnShadowSite {
            pass: WitnessPass::Gvn,
            block,
            anchor_val,
            actual: ActualSource::EmitSliceLen(Box::new(EmitSliceLenSpec {
                source,
                slice_ty: anchor_def.ty,
            })),
            expected: expected_slice,
            ty: len_ty,
            origin,
        });
    }

    #[expect(
        clippy::too_many_lines,
        reason = "shared GVN read-key CSE and cross-mutability slice promotion across Call, NativeVec, and SoaVec ops"
    )]
    fn gvn_std_read(
        &mut self,
        func: &mut FuncMut<'_>,
        site: OpSite,
        std_op: StandardOperation,
        recv_arg: ValueId,
        source: StdReadSource,
    ) {
        let Some(read_op) = StdReadOp::from_standard(std_op) else {
            return;
        };
        let slice_kind = match std_op {
            StandardOperation::VecAsSlice => Some((VecSliceRepr::GenericCall, false)),
            StandardOperation::VecAsMutSlice => Some((VecSliceRepr::GenericCall, true)),
            StandardOperation::NativeVecAsSlice => Some((
                match source {
                    StdReadSource::Call => VecSliceRepr::NativeCall,
                    StdReadSource::NativeVec => VecSliceRepr::NativeOp,
                    StdReadSource::SoaVec => VecSliceRepr::SoaOp,
                },
                false,
            )),
            StandardOperation::NativeVecAsMutSlice => Some((
                match source {
                    StdReadSource::Call => VecSliceRepr::NativeCall,
                    StdReadSource::NativeVec => VecSliceRepr::NativeOp,
                    StdReadSource::SoaVec => VecSliceRepr::SoaOp,
                },
                true,
            )),
            _ => None,
        };
        let can_share_res = self.can_share_val(func, site.res);
        let recv = self.std_recv_key(func, recv_arg);
        let Some((slice_repr, is_mut)) = slice_kind else {
            if can_share_res {
                let key = LoadKey::StdRead {
                    op: read_op,
                    recv,
                    ty: site.res_ty,
                };
                self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
            }
            return;
        };

        // 1. Exact-type CSE when both producer and consumer are shareable (e.g. `&[T]` -> `&[T]`).
        let exact_key = LoadKey::StdRead {
            op: read_op,
            recv: recv.clone(),
            ty: site.res_ty,
        };
        if can_share_res && self.loads.get(&exact_key).is_some() {
            self.record_or_subst_load(func, site.bb, site.idx, exact_key, site.res);
            if let Some(existing) = self.subst.get(site.res) {
                let target = self.resolve_subst(existing);
                let origin = func.blocks[site.bb].plain_ops[site.idx].origin;
                self.push_slice_len_shadow(
                    func,
                    site.bb,
                    site.res,
                    SliceSource::Existing(site.res),
                    target,
                    origin,
                );
            }
            return;
        }

        // 2. Cross-mutability (`&[T]` <-> `&mut [T]`) and moved-`&mut [T]` slice sharing:
        //    reuse one dominating `(buf, len)` header read via `&*s` / `&mut *s` reborrows.
        if !self.shadow_vals.contains(&site.res)
            && func.values[site.res].carrier == Carrier::Baseline
        {
            if let Some(&(dom_slice, dom_repr, dom_mut)) = self.vec_slices.get(&recv) {
                let dom_s = self.resolve_subst(dom_slice);
                let elem_match = slice_elem_ty(self.table, func.values[dom_s].ty)
                    .zip(slice_elem_ty(self.table, site.res_ty))
                    .is_some_and(|(a, b)| a == b);
                if dom_repr == slice_repr
                    && elem_match
                    && dom_s != site.res
                    && !self.shadow_vals.contains(&dom_s)
                    && !self.is_excluded(dom_s)
                    && func.values[dom_s].carrier == Carrier::Baseline
                {
                    if let Some(existing) = self.promoted_vec_slices.get_mut(&dom_s) {
                        if !is_mut || existing.mut_slice_ty == site.res_ty {
                            existing.consumers.push((site.bb, site.res, is_mut));
                            return;
                        }
                    } else if dom_mut {
                        // Dominating `&mut [T]` already exists: reborrow directly if never moved,
                        // or split into `s_dom_mut = Call/NativeVec(...)` + reborrows if `dom_s` is moved.
                        if !self.is_moved(dom_s) && !self.is_mutated(dom_s) {
                            let orig_op = self
                                .emit_dynamic_witness
                                .then(|| func.blocks[site.bb].plain_ops[site.idx].clone());
                            func.plain_ops_mut(site.bb)[site.idx].kind = OpKind::BorrowView {
                                root: Root::Value(dom_s),
                                path: vec![Proj::Deref],
                                mutable: is_mut,
                            };
                            if let Some(orig_op) = orig_op {
                                self.push_slice_len_shadow(
                                    func,
                                    site.bb,
                                    site.res,
                                    SliceSource::Emit {
                                        helpers: Vec::new(),
                                        kind: orig_op.kind,
                                    },
                                    dom_s,
                                    orig_op.origin,
                                );
                            }
                            self.changed = true;
                            return;
                        }
                        if let Some((dom_bb, dom_idx)) = self.defs.get(dom_s).copied().flatten() {
                            if let Some(dom_op) =
                                func.blocks[dom_bb].plain_ops.get(dom_idx as usize)
                            {
                                if dom_op.result == Some(dom_s) {
                                    let promoted_op = match &dom_op.kind {
                                        OpKind::Call {
                                            callee,
                                            track_caller,
                                            semantic,
                                            args,
                                        } if args.len() == 1 => Some(PromotedVecSliceOp::Call {
                                            callee: *callee,
                                            track_caller: *track_caller,
                                            semantic: semantic.clone(),
                                        }),
                                        OpKind::NativeVec(nv)
                                            if matches!(
                                                nv.action,
                                                mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                                            ) =>
                                        {
                                            Some(PromotedVecSliceOp::NativeVec(nv.meta))
                                        }
                                        OpKind::SoaVec(soa)
                                            if matches!(
                                                soa.action,
                                                mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                                            ) =>
                                        {
                                            Some(PromotedVecSliceOp::SoaVec(soa.meta))
                                        }
                                        _ => None,
                                    };
                                    if let Some(op) = promoted_op {
                                        self.promoted_vec_slices.insert(
                                            dom_s,
                                            PromotedVecSlice {
                                                def_bb: dom_bb,
                                                op,
                                                mut_slice_ty: func.values[dom_s].ty,
                                                orig_mutable: true,
                                                vec_source: PromotedVecArg::KeepOriginal,
                                                consumers: vec![(site.bb, site.res, is_mut)],
                                            },
                                        );
                                        return;
                                    }
                                }
                            }
                        }
                    } else if is_mut {
                        // Dominating `&[T]` followed by `&mut [T]`: promote dominating site to
                        // `s_dom_mut = VecAsMutSlice(v_dom_mut)` when a sound `&mut Vec<T>` handle
                        // dominates `dom_s`.
                        if let Some((dom_bb, dom_idx)) = self.defs.get(dom_s).copied().flatten() {
                            let dom_v_shr = func.blocks[dom_bb]
                                .plain_ops
                                .get(dom_idx as usize)
                                .filter(|op| op.result == Some(dom_s))
                                .and_then(|op| match &op.kind {
                                    OpKind::Call {
                                        semantic:
                                            CallSemantic::Standard(
                                                StandardOperation::VecAsSlice
                                                | StandardOperation::NativeVecAsSlice,
                                            ),
                                        args,
                                        ..
                                    } if args.len() == 1 => Some(args[0]),
                                    OpKind::NativeVec(nv) => match nv.action {
                                        mires_jir_ssa::repr::NativeVecAction::AsSlice { vec } => {
                                            Some(vec)
                                        }
                                        _ => None,
                                    },
                                    OpKind::SoaVec(soa) => match soa.action {
                                        mires_jir_ssa::repr::SoaVecAction::AsSlice { vec } => {
                                            Some(vec)
                                        }
                                        _ => None,
                                    },
                                    _ => None,
                                });
                            if let Some(v_shr) = dom_v_shr {
                                let v_shr_sub = self.resolve_subst(v_shr);
                                let v_shr_k = self.key_val(func, v_shr);
                                let mut_vec_ty = func.values[recv_arg].ty;
                                let vec_source = if self
                                    .promoted_thin_borrows
                                    .get(&v_shr_sub)
                                    .is_some_and(|p| p.mut_ty == mut_vec_ty)
                                {
                                    Some(PromotedVecArg::PromotedThinBorrow(v_shr_sub))
                                } else if self
                                    .promoted_thin_borrows
                                    .get(&v_shr_k)
                                    .is_some_and(|p| p.mut_ty == mut_vec_ty)
                                {
                                    Some(PromotedVecArg::PromotedThinBorrow(v_shr_k))
                                } else if let Some(OpKind::BorrowView {
                                    root: Root::Value(p_mut),
                                    path,
                                    mutable: false,
                                }) = self.def_kind(func, v_shr_k)
                                {
                                    if path.as_slice() == [Proj::Deref]
                                        && func.values[*p_mut].ty == mut_vec_ty
                                        && !self.is_mutated(*p_mut)
                                        && !self.is_moved(*p_mut)
                                    {
                                        Some(PromotedVecArg::Existing(*p_mut))
                                    } else {
                                        None
                                    }
                                } else if self.try_queue_thin_borrow_promotion(
                                    func, v_shr_k, mut_vec_ty, None,
                                ) {
                                    Some(PromotedVecArg::PromotedThinBorrow(v_shr_k))
                                } else {
                                    None
                                };
                                if let Some(vec_source) = vec_source {
                                    let promoted_op = match &func.blocks[site.bb].plain_ops
                                        [site.idx]
                                        .kind
                                    {
                                        OpKind::Call {
                                            callee,
                                            track_caller,
                                            semantic,
                                            ..
                                        } => Some(PromotedVecSliceOp::Call {
                                            callee: *callee,
                                            track_caller: *track_caller,
                                            semantic: semantic.clone(),
                                        }),
                                        OpKind::NativeVec(nv)
                                            if matches!(
                                                nv.action,
                                                mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                                            ) =>
                                        {
                                            Some(PromotedVecSliceOp::NativeVec(nv.meta))
                                        }
                                        OpKind::SoaVec(soa)
                                            if matches!(
                                                soa.action,
                                                mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                                            ) =>
                                        {
                                            Some(PromotedVecSliceOp::SoaVec(soa.meta))
                                        }
                                        _ => None,
                                    };
                                    if let Some(op) = promoted_op {
                                        self.promoted_vec_slices.insert(
                                            dom_s,
                                            PromotedVecSlice {
                                                def_bb: dom_bb,
                                                op,
                                                mut_slice_ty: site.res_ty,
                                                orig_mutable: false,
                                                vec_source,
                                                consumers: vec![(site.bb, site.res, true)],
                                            },
                                        );
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. No dominating match: record for downstream exact CSE and cross-mutability sharing.
        if can_share_res {
            self.loads.insert(exact_key, site.res);
        }
        if !self.shadow_vals.contains(&site.res)
            && func.values[site.res].carrier == Carrier::Baseline
            && slice_elem_ty(self.table, site.res_ty).is_some()
        {
            self.vec_slices.insert(recv, (site.res, slice_repr, is_mut));
        }
    }

    /// Materializes queued thin-borrow and `Vec`-slice cross-mutability promotions after the
    /// dominator walk and dead-store sweep complete, preserving strict SSA dominance and move
    /// invariants without invalidating `self.defs` during the walk.
    pub(super) fn apply_promoted_borrows_and_slices(&mut self, func: &mut FuncMut<'_>) {
        if self.promoted_thin_borrows.is_empty() && self.promoted_vec_slices.is_empty() {
            return;
        }
        let mut thin_dom_map: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        for (dom_val, promo) in std::mem::take(&mut self.promoted_thin_borrows) {
            let Some(pos) = func.blocks[promo.def_bb].plain_ops.iter().position(|op| {
                op.result == Some(dom_val) && matches!(op.kind, OpKind::BorrowView { .. })
            }) else {
                continue;
            };
            let op_origin = func.blocks[promo.def_bb].plain_ops[pos].origin;
            let val_origin = func.values[dom_val].origin;
            let v_dom_mut = func.push_value(promo.mut_ty, Carrier::Baseline, val_origin);
            {
                let ops = func.plain_ops_mut(promo.def_bb);
                ops[pos].kind = OpKind::BorrowView {
                    root: Root::Value(v_dom_mut),
                    path: vec![Proj::Deref],
                    mutable: promo.orig_mutable,
                };
                ops.insert(
                    pos,
                    Op {
                        result: Some(v_dom_mut),
                        kind: OpKind::BorrowView {
                            root: promo.root,
                            path: promo.path,
                            mutable: true,
                        },
                        origin: op_origin,
                    },
                );
            }
            for (c_bb, c_val, c_mut) in promo.consumers {
                if let Some(c_pos) = func.blocks[c_bb]
                    .plain_ops
                    .iter()
                    .position(|op| op.result == Some(c_val))
                {
                    func.plain_ops_mut(c_bb)[c_pos].kind = OpKind::BorrowView {
                        root: Root::Value(v_dom_mut),
                        path: vec![Proj::Deref],
                        mutable: c_mut,
                    };
                }
            }
            thin_dom_map.insert(dom_val, v_dom_mut);
            self.changed = true;
        }

        for (dom_s, promo) in std::mem::take(&mut self.promoted_vec_slices) {
            let Some(pos) = func.blocks[promo.def_bb].plain_ops.iter().position(|op| {
                op.result == Some(dom_s)
                    && matches!(
                        op.kind,
                        OpKind::Call { .. } | OpKind::NativeVec(_) | OpKind::SoaVec(_)
                    )
            }) else {
                continue;
            };
            let dom_vec_arg = match promo.vec_source {
                PromotedVecArg::PromotedThinBorrow(v_key) => thin_dom_map.get(&v_key).copied(),
                PromotedVecArg::Existing(v) => Some(v),
                PromotedVecArg::KeepOriginal => {
                    match &func.blocks[promo.def_bb].plain_ops[pos].kind {
                        OpKind::Call { args, .. } => args.first().copied(),
                        OpKind::NativeVec(nv) => nv.action.vec_recv(),
                        OpKind::SoaVec(soa) => soa.action.vec_recv(),
                        _ => None,
                    }
                }
            };
            let Some(dom_vec_arg) = dom_vec_arg else {
                continue;
            };
            let op_origin = func.blocks[promo.def_bb].plain_ops[pos].origin;
            let val_origin = func.values[dom_s].origin;
            let s_dom_mut = func.push_value(promo.mut_slice_ty, Carrier::Baseline, val_origin);
            let promoted_kind = match promo.op {
                PromotedVecSliceOp::Call {
                    callee,
                    track_caller,
                    semantic,
                } => OpKind::Call {
                    callee,
                    args: vec![dom_vec_arg],
                    track_caller,
                    semantic,
                },
                PromotedVecSliceOp::NativeVec(meta) => {
                    OpKind::NativeVec(Box::new(mires_jir_ssa::repr::NativeVecOp {
                        meta,
                        action: mires_jir_ssa::repr::NativeVecAction::AsMutSlice {
                            vec: dom_vec_arg,
                        },
                    }))
                }
                PromotedVecSliceOp::SoaVec(meta) => {
                    OpKind::SoaVec(Box::new(mires_jir_ssa::repr::SoaVecOp {
                        meta,
                        action: mires_jir_ssa::repr::SoaVecAction::AsMutSlice { vec: dom_vec_arg },
                    }))
                }
            };
            {
                let ops = func.plain_ops_mut(promo.def_bb);
                ops[pos].kind = OpKind::BorrowView {
                    root: Root::Value(s_dom_mut),
                    path: vec![Proj::Deref],
                    mutable: promo.orig_mutable,
                };
                ops.insert(
                    pos,
                    Op {
                        result: Some(s_dom_mut),
                        kind: promoted_kind,
                        origin: op_origin,
                    },
                );
            }
            for (c_bb, c_val, c_mut) in promo.consumers {
                if let Some(c_pos) = func.blocks[c_bb].plain_ops.iter().position(|op| {
                    op.result == Some(c_val)
                        && matches!(
                            op.kind,
                            OpKind::Call { .. } | OpKind::NativeVec(_) | OpKind::SoaVec(_)
                        )
                }) {
                    let orig_op = self
                        .emit_dynamic_witness
                        .then(|| func.blocks[c_bb].plain_ops[c_pos].clone());
                    func.plain_ops_mut(c_bb)[c_pos].kind = OpKind::BorrowView {
                        root: Root::Value(s_dom_mut),
                        path: vec![Proj::Deref],
                        mutable: c_mut,
                    };
                    if let Some(orig_op) = orig_op {
                        self.push_slice_len_shadow(
                            func,
                            c_bb,
                            c_val,
                            SliceSource::Emit {
                                helpers: Vec::new(),
                                kind: orig_op.kind,
                            },
                            s_dom_mut,
                            orig_op.origin,
                        );
                    }
                }
            }
            self.changed = true;
        }
    }

    fn gvn_js_string_op(
        &mut self,
        func: &Func,
        site: OpSite,
        semantic: &CallSemantic,
        args: &[ValueId],
    ) {
        let Some(pure_op) = self.interns.and_then(|i| {
            classify_pure_js_string_op(func, self.table, i, semantic, args, Some(site.res))
        }) else {
            return;
        };
        let key = match pure_op {
            PureJsStringOp::Len => ExprKey::JsStringLen {
                s: self.operand_key(func, args[0]),
                res_ty: site.res_ty,
            },
            PureJsStringOp::CharCodeAt => ExprKey::JsStringCharCodeAt {
                s: self.operand_key(func, args[0]),
                idx: self.operand_key(func, args[1]),
                res_ty: site.res_ty,
            },
        };
        if self.record_or_subst_expr(func, key, site.res) {
            if let Some(existing) = self.subst.get(site.res) {
                let target = self.resolve_subst(existing);
                if self.can_emit_gvn_shadow(func, site.res, target) {
                    self.changed = true;
                    self.shadow_checks.push(GvnShadowSite {
                        pass: WitnessPass::JsString,
                        block: site.bb,
                        anchor_val: site.res,
                        actual: ActualSource::Existing(site.res),
                        expected: target,
                        ty: func.values[site.res].ty,
                        origin: func.blocks[site.bb].plain_ops[site.idx].origin,
                    });
                }
            }
        }
    }

    fn gvn_binary(&mut self, func: &Func, res: ValueId, res_ty: TypeId, kind: &OpKind) {
        let &OpKind::Binary {
            op: bin,
            l,
            r,
            ty: op_ty,
        } = kind
        else {
            return;
        };
        let Some(pure_op) = PureBinOp::from_binary_typed(self.table, bin, op_ty) else {
            return;
        };
        let same_operand_ty = func.values[l].ty == func.values[r].ty;
        let (raw_lk, raw_rk) = (self.operand_key(func, l), self.operand_key(func, r));
        // Canonicalize both commutative ops (`a + b` == `b + a`) and mirrored orderings
        // (`a > b` == `b < a`, `a >= b` == `b <= a`, sound for both integers and IEEE-754 floats
        // including NaN and ±0.0).
        let canonical_expr = |op: PureBinOp| -> (PureBinOp, OperandKey, OperandKey) {
            if same_operand_ty {
                match op {
                    PureBinOp::Gt => return (PureBinOp::Lt, raw_rk, raw_lk),
                    PureBinOp::Ge => return (PureBinOp::Le, raw_rk, raw_lk),
                    _ if op.is_commutative() && raw_lk > raw_rk => return (op, raw_rk, raw_lk),
                    _ => {}
                }
            }
            (op, raw_lk, raw_rk)
        };
        let (canon_op, lk, rk) = canonical_expr(pure_op);
        let key = ExprKey::Binary {
            op: canon_op,
            l: lk,
            r: rk,
            op_ty,
            res_ty,
        };
        if self.record_or_subst_expr(func, key, res) {
            return;
        }
        // Complementary integer comparison propagation: if `!(a < b)` is already known in Table 3
        // via `a >= b` (or vice versa), propagate the negated boolean value.
        if !self.known_val.is_empty()
            && is_bool_ty(self.table, res_ty)
            && self.table.int_info(op_ty).is_some()
        {
            if let Some(neg_op) = pure_op.negated_int_cmp() {
                let (canon_neg_op, nlk, nrk) = canonical_expr(neg_op);
                let neg_key = ExprKey::Binary {
                    op: canon_neg_op,
                    l: nlk,
                    r: nrk,
                    op_ty,
                    res_ty,
                };
                if let Some(&other) = self.exprs.get(&neg_key) {
                    let other_k = self.key_val(func, other);
                    if let Some((bits, IntBytes::B1)) = self.known_val.get(other_k) {
                        self.known_val
                            .insert(res, (u128::from(bits == 0), IntBytes::B1));
                    }
                }
            }
        }
    }

    fn gvn_unary(
        &mut self,
        func: &Func,
        site: OpSite,
        res_def: ValueDef,
        un: UnaryOp,
        v: ValueId,
        op_ty: TypeId,
    ) {
        let res = site.res;
        if un == UnaryOp::PtrMetadata {
            let mut cur = self.key_val(func, v);
            for _ in 0..4 {
                if crate::opt::slice_forward::slice_pointee_elem(self.table, func.values[cur].ty)
                    .is_none()
                {
                    break;
                }
                match self.def_kind(func, cur) {
                    Some(
                        OpKind::BorrowView {
                            root: Root::Value(inner),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(inner),
                            path,
                            ..
                        },
                    ) if path.as_slice() == [Proj::Deref] => {
                        cur = self.key_val(func, *inner);
                    }
                    _ => break,
                }
            }
            if let Some(def) = self.def_kind(func, cur) {
                if let Some((_, len)) = crate::opt::slice_forward::slice_view_parts(
                    self.table,
                    self.interns,
                    def,
                    func.values[cur].ty,
                ) {
                    let len_def = func.values[len];
                    if self.can_share_val(func, len)
                        && len_def.ty == res_def.ty
                        && len_def.carrier == res_def.carrier
                    {
                        let target = self.resolve_subst(len);
                        if target != res {
                            self.record_subst(func, res, target);
                            return;
                        }
                    }
                }
                // Cross-link `PtrMetadata(VecAsSlice(v) | VecAsMutSlice(v))` with `VecLen(v)`.
                let vec_slice_recv = match def {
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::VecAsSlice
                                | StandardOperation::NativeVecAsSlice
                                | StandardOperation::VecAsMutSlice
                                | StandardOperation::NativeVecAsMutSlice,
                            ),
                        args,
                        ..
                    } if args.len() == 1 => Some(args[0]),
                    OpKind::NativeVec(nv) => match nv.action {
                        mires_jir_ssa::repr::NativeVecAction::AsSlice { vec }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { vec } => Some(vec),
                        _ => None,
                    },
                    OpKind::SoaVec(soa) => match soa.action {
                        mires_jir_ssa::repr::SoaVecAction::AsSlice { vec }
                        | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { vec } => Some(vec),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(vec_arg) = vec_slice_recv {
                    let recv = self.std_recv_key(func, vec_arg);
                    let vec_len_key = LoadKey::StdRead {
                        op: StdReadOp::VecLen,
                        recv,
                        ty: res_def.ty,
                    };
                    if let Some(&existing) = self.loads.get(&vec_len_key) {
                        let target = self.resolve_subst(existing);
                        self.record_subst(func, res, target);
                        if self.can_emit_gvn_shadow(func, res, target) {
                            self.changed = true;
                            self.shadow_checks.push(GvnShadowSite {
                                pass: WitnessPass::Gvn,
                                block: site.bb,
                                anchor_val: res,
                                actual: ActualSource::Existing(res),
                                expected: target,
                                ty: func.values[res].ty,
                                origin: func.blocks[site.bb].plain_ops[site.idx].origin,
                            });
                        }
                        return;
                    }
                    self.loads.insert(vec_len_key, res);
                }
            }
        }
        let key = ExprKey::Unary {
            op: PureUnaryOp::from(un),
            v: self.operand_key(func, v),
            op_ty,
            res_ty: res_def.ty,
        };
        if self.record_or_subst_expr(func, key, res) {
            return;
        }
        if un == UnaryOp::Not && !self.known_val.is_empty() && is_bool_ty(self.table, op_ty) {
            let vk = self.key_val(func, v);
            if let Some((bits, IntBytes::B1)) = self.known_val.get(vk) {
                self.known_val
                    .insert(res, (u128::from(bits == 0), IntBytes::B1));
            }
        }
    }

    fn gvn_cast(&mut self, func: &Func, res: ValueId, res_def: ValueDef, op_kind: &OpKind) {
        let &OpKind::Cast { kind, v, from, to } = op_kind else {
            return;
        };
        let Some(pure_kind) = PureCastKind::from_cast_typed(self.table, kind, from, to) else {
            return;
        };
        if matches!(pure_kind, PureCastKind::IntToInt | PureCastKind::Subtype)
            && from == to
            && self.can_share_val(func, v)
            && func.values[v].ty == res_def.ty
            && func.values[v].carrier == res_def.carrier
        {
            let target = self.resolve_subst(v);
            if target != res {
                self.record_subst(func, res, target);
                return;
            }
        }
        let key = ExprKey::Cast {
            kind: pure_kind,
            v: self.operand_key(func, v),
            from,
            to,
        };
        self.record_or_subst_expr(func, key, res);
    }
}
