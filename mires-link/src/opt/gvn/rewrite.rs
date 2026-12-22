//! Scoped GVN traversal state, operand canonicalization, and per-block / per-op rewriting.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::effects::{
    classify_pure_js_string_op, PureJsStringOp, Summaries as EffectsSummaries,
};
use crate::jir::interns::Interns;
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, FuncMut, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueDef,
    ValueId,
};
use crate::jir::semantic::{CallSemantic, ConstTree, StandardOperation, TypeId, UnaryOp};
use crate::jir::TypeTable;

use crate::opt::dynamic_witness::{self, ActualSource, GvnShadowSite, WitnessPass};
use crate::opt::witness::{ClosedWitness, IntBytes};

use super::key::{
    canonical_scalar_bits, is_bool_ty, is_cse_result_ty, ExprKey, LoadKey, NativeMapKeyKey,
    OperandKey, PlaceRoot, ProjKey, PureBinOp, PureCastKind, PureUnaryOp, RecvKey, StdReadOp,
};
use super::memory::{may_mutate_memory, DefsTable, PendingStores};
use super::scoped::{ScopedDenseMap, ScopedMap};
use super::{FLAG_EXCLUDED, FLAG_MUTATED, FLAG_WRITTEN};

/// Block/index/result coordinates for a plain op being value-numbered.
#[derive(Clone, Copy)]
struct OpSite {
    bb: RBlockId,
    idx: usize,
    res: ValueId,
    res_ty: TypeId,
}

/// Atomic rollback checkpoint bundling all scoped tables in [`GvnState`] so individual
/// undo marks cannot be transposed or partially rolled back.
#[must_use]
pub(super) struct GvnScopeMark {
    exprs: usize,
    loads: usize,
    deref_alias: usize,
    known_val: usize,
    known_host_obj: usize,
    subst: usize,
}

pub(super) struct GvnState<'a> {
    pub(super) table: &'a TypeTable,
    pub(super) interns: Option<&'a Interns>,
    pub(super) effects: Option<&'a EffectsSummaries>,
    pub(super) defs: DefsTable,
    /// Packed `FLAG_EXCLUDED` / `FLAG_MUTATED` / `FLAG_WRITTEN` bits per value.
    pub(super) val_flags: IndexVec<ValueId, u8>,
    pub(super) exprs: ScopedMap<ExprKey, ValueId>,
    pub(super) loads: ScopedMap<LoadKey, ValueId>,
    /// Live snapshot aliases `val -> (root, path)` for unmutated `val = Deref(ptr)` / `CellLoad(c)`
    /// aggregates while `(root, path)` has not been mutated since the snapshot.
    pub(super) deref_alias: ScopedMap<ValueId, (PlaceRoot, Vec<ProjKey>)>,
    pub(super) known_val: ScopedDenseMap<(u128, IntBytes)>,
    /// Values proven to satisfy `HostIntrinsic::IsObject(v) == true` (`typeof v === "object" &&
    /// v !== null`) along the dominating path.
    pub(super) known_host_obj: ScopedDenseMap<bool>,
    pub(super) subst: ScopedDenseMap<ValueId>,
    /// Intra-block overwritten `OpKind::StoreThrough` indices queued for post-walk compaction so
    /// `self.defs` op indices stay valid across the entire dominator walk.
    pub(super) dead_stores: BTreeMap<RBlockId, Vec<usize>>,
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

    pub(super) fn mark(&self) -> GvnScopeMark {
        GvnScopeMark {
            exprs: self.exprs.mark(),
            loads: self.loads.mark(),
            deref_alias: self.deref_alias.mark(),
            known_val: self.known_val.mark(),
            known_host_obj: self.known_host_obj.mark(),
            subst: self.subst.mark(),
        }
    }

    pub(super) fn rollback(&mut self, mark: GvnScopeMark) {
        self.exprs.rollback(mark.exprs);
        self.loads.rollback(mark.loads);
        self.deref_alias.rollback(mark.deref_alias);
        self.known_val.rollback(mark.known_val);
        self.known_host_obj.rollback(mark.known_host_obj);
        self.subst.rollback(mark.subst);
    }

    pub(super) fn clear_loads(&mut self) {
        self.loads.clear();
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
            if cur_def.carrier != Carrier::Baseline
                || src_def.carrier != Carrier::Baseline
                || cur_def.ty != src_def.ty
                || !is_cse_result_ty(self.table, cur_def)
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

    fn record_or_subst_expr(&mut self, key: ExprKey, res: ValueId) -> bool {
        if let Some(&existing) = self.exprs.get(&key) {
            self.subst.insert(res, existing);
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
            if (!self.loads.is_empty() || !self.deref_alias.is_empty())
                && may_mutate_memory(invoke_op, func, self.table, self.interns, self.effects)
            {
                self.clear_loads();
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

        let has_cached_loads = !self.loads.is_empty() || !self.deref_alias.is_empty();
        if has_cached_loads && may_mutate_memory(op, func, self.table, self.interns, self.effects) {
            self.clear_loads();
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
            // Direct non-cloned `Copy(src)` is an exact SSA identity when neither side is moved or
            // mutated. Preserve `Copy(param)` sentinels inserted by `partial_escape` to prevent
            // `fuse.rs`/`emit.rs` from treating mutated unboxed parameter cells as read-only
            // `param_cells` (`key_val` still peels them for GVN/CSE matching).
            OpKind::Copy(src) => {
                if !self.is_excluded(*src)
                    && !func.params().contains(src)
                    && func.values[*src].ty == res_def.ty
                {
                    let target = self.resolve_subst(*src);
                    if target != res {
                        self.subst.insert(res, target);
                    }
                }
            }
            OpKind::Binary { .. } => self.gvn_binary(func, res, res_def.ty, &op.kind),
            OpKind::Unary { op: un, v, ty } => {
                self.gvn_unary(func, res, res_def, *un, *v, *ty);
            }
            OpKind::VtableEq { fat, vtable } => {
                let key = ExprKey::VtableEq {
                    fat: self.key_val(func, *fat),
                    vtable: *vtable,
                    res_ty: res_def.ty,
                };
                self.record_or_subst_expr(key, res);
            }
            OpKind::Cast { .. } => self.gvn_cast(func, res, res_def, &op.kind),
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
            OpKind::Call {
                semantic: CallSemantic::Standard(std_op),
                args,
                ..
            } if args.len() == 1 => {
                self.gvn_std_read(func, site, *std_op, args[0]);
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
            Assert { cond: ValueId, expected: bool },
            StoreThrough { ptr: ValueId, v: ValueId },
            Deref(ValueId),
            CellLoad(CellId),
            Other,
        }
        let special = match &func.blocks[bb].plain_ops[idx].kind {
            OpKind::Assert { cond, expected, .. } => SpecialOp::Assert {
                cond: *cond,
                expected: *expected,
            },
            OpKind::StoreThrough { ptr, v } => SpecialOp::StoreThrough { ptr: *ptr, v: *v },
            OpKind::Deref(ptr) => SpecialOp::Deref(*ptr),
            OpKind::CellLoad(cell) => SpecialOp::CellLoad(*cell),
            _ => SpecialOp::Other,
        };
        match special {
            // Record dominating facts from plain `Assert` guards without mutating the `Assert` so
            // `opt::range` still removes `BoundsCheck` asserts with valid witnesses.
            SpecialOp::Assert { cond, expected } => {
                pending_dead_stores.clear();
                if is_bool_ty(self.table, func.values[cond].ty) {
                    let k = self.key_val(func, cond);
                    self.record_known_value(func, k, u128::from(expected), IntBytes::B1);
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
            SpecialOp::Other => false,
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
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::VtableEq { .. }
            | OpKind::Cast { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_) => true,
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
                    | mires_jir_ssa::repr::NativeMapAction::Tier1Field { .. }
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
        is_cse_op
            && !self.is_excluded(res)
            && (allow_native_map_carrier || is_cse_result_ty(self.table, res_def))
    }

    fn gvn_field(
        &mut self,
        func: &Func,
        site: OpSite,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
    ) {
        let mut path = Vec::with_capacity(if variant.is_some() { 2 } else { 1 });
        if let Some(v) = variant {
            path.push(ProjKey::Downcast { variant: v });
        }
        path.push(ProjKey::Field {
            field,
            ty: site.res_ty,
        });
        let key = LoadKey::Place {
            root: PlaceRoot::Value(self.key_val(func, base)),
            path,
            ty: site.res_ty,
        };
        let alias_key = self.alias_place_load_key(func, &key);
        self.record_or_subst_load_with_alias(func, site.bb, site.idx, key, alias_key, site.res);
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
            K::StrRef { val } => NativeMapKeyKey::StrRef {
                val: self.operand_key(func, val),
            },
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

    fn gvn_native_map(&mut self, func: &Func, site: OpSite, m: &mires_jir_ssa::repr::NativeMapOp) {
        use mires_jir_ssa::repr::NativeMapAction as A;
        let recv_of = |map: ValueId| match self.resolve_borrow_place(func, map) {
            Some((root, path)) => RecvKey::Place { root, path },
            None => RecvKey::Val(self.key_val(func, map)),
        };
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
                self.record_or_subst_expr(key, site.res);
            }
            A::SlotReadVal { map, slot } => {
                let key = LoadKey::NativeMapSlotReadVal {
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

    fn gvn_std_read(
        &mut self,
        func: &Func,
        site: OpSite,
        std_op: StandardOperation,
        recv_arg: ValueId,
    ) {
        if let Some(read_op) = StdReadOp::from_standard(std_op) {
            let recv = match self.resolve_borrow_place(func, recv_arg) {
                Some((root, path)) => RecvKey::Place { root, path },
                None => RecvKey::Val(self.key_val(func, recv_arg)),
            };
            let key = LoadKey::StdRead {
                op: read_op,
                recv,
                ty: site.res_ty,
            };
            self.record_or_subst_load(func, site.bb, site.idx, key, site.res);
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
        if self.record_or_subst_expr(key, site.res) {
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
        let Some(pure_op) = PureBinOp::from_binary(bin) else {
            return;
        };
        let same_operand_ty = func.values[l].ty == func.values[r].ty;
        let (raw_lk, raw_rk) = (self.operand_key(func, l), self.operand_key(func, r));
        let canonical_pair = |op: PureBinOp| {
            if op.is_commutative() && same_operand_ty && raw_lk > raw_rk {
                (raw_rk, raw_lk)
            } else {
                (raw_lk, raw_rk)
            }
        };
        let (lk, rk) = canonical_pair(pure_op);
        let key = ExprKey::Binary {
            op: pure_op,
            l: lk,
            r: rk,
            op_ty,
            res_ty,
        };
        if self.record_or_subst_expr(key, res) {
            return;
        }
        // Complementary integer comparison propagation: if `!(a < b)` is already known in Table 3
        // via `a >= b` (or vice versa), propagate the negated boolean value.
        if !self.known_val.is_empty()
            && is_bool_ty(self.table, res_ty)
            && self.table.int_info(op_ty).is_some()
        {
            if let Some(neg_op) = pure_op.negated_int_cmp() {
                let (nlk, nrk) = canonical_pair(neg_op);
                let neg_key = ExprKey::Binary {
                    op: neg_op,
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
        res: ValueId,
        res_def: ValueDef,
        un: UnaryOp,
        v: ValueId,
        op_ty: TypeId,
    ) {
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
                            mutable: false,
                        }
                        | OpKind::RawView {
                            root: Root::Value(inner),
                            path,
                            mutable: false,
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
                    if !self.is_excluded(len)
                        && len_def.ty == res_def.ty
                        && len_def.carrier == res_def.carrier
                    {
                        let target = self.resolve_subst(len);
                        if target != res {
                            self.subst.insert(res, target);
                            return;
                        }
                    }
                }
            }
        }
        let key = ExprKey::Unary {
            op: PureUnaryOp::from(un),
            v: self.operand_key(func, v),
            op_ty,
            res_ty: res_def.ty,
        };
        if self.record_or_subst_expr(key, res) {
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
            && !self.is_excluded(v)
            && func.values[v].ty == res_def.ty
            && func.values[v].carrier == res_def.carrier
        {
            let target = self.resolve_subst(v);
            if target != res {
                self.subst.insert(res, target);
                return;
            }
        }
        let key = ExprKey::Cast {
            kind: pure_kind,
            v: self.operand_key(func, v),
            from,
            to,
        };
        self.record_or_subst_expr(key, res);
    }
}
