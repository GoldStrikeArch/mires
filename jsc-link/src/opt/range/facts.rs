//! [`Analysis`] initialization, fallback GVN, affine-definition collection, and fact scoping.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rcgjs_object::index_vec::IndexVec;

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::heap::is_global_vec_ty;
use crate::jir::interns::Interns;
use crate::jir::repr::{Dominators, Func, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId, UnaryOp};
use crate::jir::TypeTable;

use super::super::cfg::mask;
use super::super::witness::CmpOp;
use super::gvn::LenOrigin;
use super::iv::{width_max, Iv};
use super::metadata::is_slice_pointer;
use super::{AffineDef, Analysis, Bound, Fact, NeFact, OpSite, RangeInputs, RangeMode, Rel, Site};

fn has_any_vec_ty(func: &Func, table: &TypeTable) -> bool {
    func.cells.iter().any(|c| is_global_vec_ty(table, c.ty))
        || func.values.iter().any(|v| {
            is_global_vec_ty(table, v.ty)
                || table
                    .pointee(v.ty)
                    .is_some_and(|pt| is_global_vec_ty(table, pt))
        })
}

const fn simple_cast_tag(kind: CastKind) -> (u8, Option<u32>) {
    match kind {
        CastKind::PointerExposeProvenance => (0, None),
        CastKind::PointerWithExposedProvenance => (1, None),
        CastKind::PointerCoercion => (2, None),
        CastKind::IntToInt => (3, None),
        CastKind::FloatToInt => (4, None),
        CastKind::FloatToFloat => (5, None),
        CastKind::IntToFloat => (6, None),
        CastKind::PtrToPtr => (7, None),
        CastKind::FnPtrToPtr => (8, None),
        CastKind::Transmute => (9, None),
        CastKind::Subtype => (10, None),
        CastKind::DynUpcast { slot } => (11, slot),
    }
}

const fn simple_binop_tag(op: BinaryOp) -> u8 {
    match op {
        BinaryOp::Add => 0,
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
    }
}

const fn simple_unop_tag(op: UnaryOp) -> u8 {
    match op {
        UnaryOp::Not => 0,
        UnaryOp::Neg => 1,
        UnaryOp::PtrMetadata => 2,
    }
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum SimpleGvnKey {
    Scalar(u128, u8, TypeId),
    Binary(u8, u32, u32, TypeId),
    Unary(u8, u32, TypeId),
    Cast((u8, Option<u32>), u32, TypeId, TypeId),
}

impl Analysis {
    pub(super) fn init(
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        arena_facts: Option<&ProgramBoundsFacts>,
        effects: Option<&EffectsSummaries>,
        mode: RangeMode,
    ) -> Self {
        let n = func.values.len();
        let n_blocks = func.blocks.len();
        let doms = Dominators::of(func);

        let mut defs: IndexVec<ValueId, Option<OpSite>> = IndexVec::from_elem(None, n);
        let mut def_blocks: IndexVec<ValueId, RBlockId> = IndexVec::from_elem(RBlockId(0), n);
        for (block_id, block) in func.blocks.iter_enumerated() {
            for &param in &block.params {
                def_blocks[param] = block_id;
            }
            for (index, op) in block.all_ops().enumerate() {
                if let Some(result) = op.result {
                    defs[result] = Some(OpSite {
                        block: block_id,
                        index,
                    });
                    def_blocks[result] = block_id;
                }
            }
        }

        let mut preds: IndexVec<RBlockId, Vec<RBlockId>> =
            IndexVec::from_elem(Vec::new(), n_blocks);
        for (block_id, block) in func.blocks.iter_enumerated() {
            for successor in block.term.successors() {
                let list = &mut preds[successor];
                if !list.contains(&block_id) {
                    list.push(block_id);
                }
            }
        }

        let widths: IndexVec<ValueId, Option<u32>> = func
            .values
            .iter()
            .map(|def| match table.int_info(def.ty) {
                Some((false, bits)) => Some(bits),
                _ => None,
            })
            .collect();

        let ctx = RangeInputs {
            func,
            table,
            interns,
            arena_facts,
            effects,
        };
        let mut analysis = Self {
            doms,
            canon: IndexVec::from_fn(n, |v| v),
            defs,
            def_blocks,
            intervals: IndexVec::from_elem(None, n),
            widths,
            affine_defs: BTreeMap::new(),
            facts: Vec::new(),
            entry_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            block_assert_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            ne_facts: Vec::new(),
            entry_ne_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            block_assert_ne_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            preds,
            len_origins: BTreeMap::new(),
            downward_bounds: Vec::new(),
            local_bounded_vecs: Vec::new(),
            load_to_local_vec: BTreeMap::new(),
            arena_len_handle: BTreeMap::new(),
            arena_val_origin: BTreeMap::new(),
            ret_vec_elem_len: BTreeMap::new(),
            mode,
        };
        let no_excluded = BTreeSet::new();
        if mode.is_smi() && arena_facts.is_none() && !has_any_vec_ty(func, table) {
            analysis.number_values_without_vec_tracker(ctx);
        } else {
            analysis.number_values(ctx);
        }
        analysis.collect_affine_defs(func, table, interns);
        analysis.collect_facts(func, table, interns, &no_excluded);
        analysis.scope_facts(func);
        analysis.compute_intervals(ctx);
        analysis
    }

    /// Lightweight value numbering used in `RangeMode::SmiEstimate` when `func` has zero `Vec`
    /// types and no `ProgramBoundsFacts`: produces the bit-exact same `canon` classes while
    /// skipping `VecLenTracker` and `unify_lockstep_slice_params`.
    pub(super) fn number_values_without_vec_tracker(&mut self, ctx: RangeInputs<'_>) {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let incoming: Option<IndexVec<RBlockId, Vec<Vec<ValueId>>>> =
            (func.blocks.len() > 1).then(|| {
                let mut inc: IndexVec<RBlockId, Vec<Vec<ValueId>>> =
                    IndexVec::from_elem(Vec::new(), func.blocks.len());
                for block in &func.blocks {
                    for (target, args) in block.term.edges() {
                        inc[target].push(args.to_vec());
                    }
                }
                inc
            });
        let mut classes: HashMap<SimpleGvnKey, ValueId> = HashMap::new();
        for &block in &self.doms.rpo.clone() {
            if block.0 != 0 {
                if let Some(ref incoming) = incoming {
                    for (position, param) in func.blocks[block].params.iter().enumerate() {
                        let mut representative: Option<ValueId> = None;
                        let mut equal = true;
                        for args in &incoming[block] {
                            let Some(arg) = args.get(position).copied() else {
                                equal = false;
                                break;
                            };
                            if arg == *param {
                                continue;
                            }
                            let arg = self.canon(arg);
                            match representative {
                                None => representative = Some(arg),
                                Some(known) if known == arg => {}
                                Some(_) => {
                                    equal = false;
                                    break;
                                }
                            }
                        }
                        if equal {
                            if let Some(representative) = representative {
                                self.canon[*param] = representative;
                            }
                        }
                    }
                }
            }
            for op in func.blocks[block].all_ops() {
                let Some(result) = op.result else {
                    continue;
                };
                let ty = func.values[result].ty;
                let key = match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) => {
                        self.canon[result] = self.canon(*v);
                        continue;
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v,
                        from,
                        to,
                    } if matches!(
                        (table.int_info(*from), table.int_info(*to)),
                        (Some((false, fb)), Some((false, tb))) if fb == tb
                    ) =>
                    {
                        self.canon[result] = self.canon(*v);
                        continue;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    } if matches!(path.as_slice(), [Proj::Deref])
                        && is_slice_pointer(table, ty) =>
                    {
                        self.canon[result] = self.canon(*v);
                        continue;
                    }
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ty: operand_ty,
                    } => {
                        match self.peel_slice_source(func, table, interns, *v, self.widths[result])
                        {
                            Ok(len) => {
                                self.canon[result] = len;
                                continue;
                            }
                            Err(base) => SimpleGvnKey::Unary(
                                simple_unop_tag(UnaryOp::PtrMetadata),
                                base.0,
                                *operand_ty,
                            ),
                        }
                    }
                    OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                        SimpleGvnKey::Scalar(*bits, *bytes, ty)
                    }
                    OpKind::Binary {
                        op: binary,
                        l,
                        r,
                        ty: operand_ty,
                    } if *binary != BinaryOp::Offset => SimpleGvnKey::Binary(
                        simple_binop_tag(*binary),
                        self.canon(*l).0,
                        self.canon(*r).0,
                        *operand_ty,
                    ),
                    OpKind::Unary {
                        op: unary,
                        v,
                        ty: operand_ty,
                    } => {
                        SimpleGvnKey::Unary(simple_unop_tag(*unary), self.canon(*v).0, *operand_ty)
                    }
                    OpKind::Cast {
                        kind:
                            kind @ (CastKind::IntToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::Subtype),
                        v,
                        from,
                        to,
                    } => SimpleGvnKey::Cast(simple_cast_tag(*kind), self.canon(*v).0, *from, *to),
                    _ => continue,
                };
                let entry = classes.entry(key).or_insert(result);
                self.canon[result] = *entry;
            }
        }
    }

    /// Indexes unsigned affine `const * x`, `x << const`, and `x + const` ops once after value
    /// numbering so dominating/same-block facts on `x` can refine derived indices on demand.
    pub(super) fn collect_affine_defs(
        &mut self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
    ) {
        for &block in &self.doms.rpo {
            for op in func.blocks[block].all_ops() {
                let Some(res) = op.result else { continue };
                let Some(bits) = self.widths[res] else {
                    continue;
                };
                let max = width_max(bits);
                let const_u = |side: ValueId| match self.def_kind(func, self.canon(side)) {
                    Some(OpKind::Const(ConstTree::Scalar { bits: raw, bytes })) => {
                        Some(mask(*raw, *bytes).min(max))
                    }
                    _ => None,
                };
                let affine = match &op.kind {
                    OpKind::Binary {
                        op: BinaryOp::Mul | BinaryOp::MulUnchecked,
                        l,
                        r,
                        ty,
                    } if table.int_info(*ty) == Some((false, bits)) => {
                        match (const_u(*l), const_u(*r)) {
                            (Some(c), None) => Some(AffineDef::Scale {
                                base: *r,
                                scale: c,
                                bits,
                            }),
                            (None, Some(c)) => Some(AffineDef::Scale {
                                base: *l,
                                scale: c,
                                bits,
                            }),
                            _ => None,
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
                        l,
                        r,
                        ty,
                    } if table.int_info(*ty) == Some((false, bits)) && bits <= 128 => {
                        match self.def_kind(func, self.canon(*r)) {
                            Some(OpKind::Const(ConstTree::Scalar {
                                bits: shift_raw,
                                bytes,
                            })) => {
                                let shift = (mask(*shift_raw, *bytes) as u32) & (bits - 1);
                                if shift < 128 {
                                    Some(AffineDef::Scale {
                                        base: *l,
                                        scale: 1u128 << shift,
                                        bits,
                                    })
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Add | BinaryOp::AddUnchecked,
                        l,
                        r,
                        ty,
                    } if table.int_info(*ty) == Some((false, bits)) => {
                        match (const_u(*l), const_u(*r)) {
                            (Some(k), None) => Some(AffineDef::AddConst {
                                base: *r,
                                offset: k,
                                bits,
                            }),
                            (None, Some(k)) => Some(AffineDef::AddConst {
                                base: *l,
                                offset: k,
                                bits,
                            }),
                            _ => None,
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } if args.len() == 2 => {
                        let iname = interns.and_then(|i| i.str(*name));
                        match iname {
                            Some("wrapping_mul" | "unchecked_mul")
                                if self.widths[args[0]] == Some(bits)
                                    && self.widths[args[1]] == Some(bits) =>
                            {
                                match (const_u(args[0]), const_u(args[1])) {
                                    (Some(c), None) => Some(AffineDef::Scale {
                                        base: args[1],
                                        scale: c,
                                        bits,
                                    }),
                                    (None, Some(c)) => Some(AffineDef::Scale {
                                        base: args[0],
                                        scale: c,
                                        bits,
                                    }),
                                    _ => None,
                                }
                            }
                            Some("wrapping_add" | "unchecked_add")
                                if self.widths[args[0]] == Some(bits)
                                    && self.widths[args[1]] == Some(bits) =>
                            {
                                match (const_u(args[0]), const_u(args[1])) {
                                    (Some(k), None) => Some(AffineDef::AddConst {
                                        base: args[1],
                                        offset: k,
                                        bits,
                                    }),
                                    (None, Some(k)) => Some(AffineDef::AddConst {
                                        base: args[0],
                                        offset: k,
                                        bits,
                                    }),
                                    _ => None,
                                }
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(def) = affine {
                    self.affine_defs.insert(res, def);
                }
            }
        }
    }

    pub(super) fn intervals_for_smi(func: &Func, table: &TypeTable, interns: &Interns) -> Self {
        Self::init(
            func,
            table,
            Some(interns),
            None,
            None,
            RangeMode::SmiEstimate,
        )
    }

    pub(super) fn of(
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        arena_facts: Option<&ProgramBoundsFacts>,
        effects: Option<&EffectsSummaries>,
    ) -> Self {
        let mut analysis = Self::init(
            func,
            table,
            interns,
            arena_facts,
            effects,
            RangeMode::BoundsProof,
        );
        analysis.compute_downward_bounds(func, table);
        analysis.compute_local_bounded_vecs(func, table);
        if let Some(af) = arena_facts {
            analysis.compute_arena_origins(func, table, interns, af);
        }
        analysis
    }

    /// Recomputes guard facts, intervals, and downward-loop bounds while excluding any scheduled
    /// `Assert` deletions in `excluded`, guaranteeing non-circular proofs grounded solely in
    /// surviving asserts and branch edges.
    pub(super) fn recompute_facts_without(
        &mut self,
        ctx: RangeInputs<'_>,
        excluded: &BTreeSet<OpSite>,
    ) {
        self.facts.clear();
        self.ne_facts.clear();
        for f in &mut self.entry_facts {
            f.clear();
        }
        for f in &mut self.block_assert_facts {
            f.clear();
        }
        for f in &mut self.entry_ne_facts {
            f.clear();
        }
        for f in &mut self.block_assert_ne_facts {
            f.clear();
        }
        self.intervals.as_mut_slice().fill(None);
        self.downward_bounds.clear();
        self.collect_facts(ctx.func, ctx.table, ctx.interns, excluded);
        self.scope_facts(ctx.func);
        self.compute_intervals(ctx);
        self.compute_downward_bounds(ctx.func, ctx.table);
    }

    pub(super) fn canon(&self, v: ValueId) -> ValueId {
        self.canon[v]
    }

    pub(super) fn def_kind<'f>(&self, func: &'f Func, v: ValueId) -> Option<&'f OpKind> {
        let site = self.defs[v]?;
        func.blocks[site.block].op(site.index).map(|op| &op.kind)
    }

    pub(super) fn interval(&self, v: ValueId) -> Option<Iv> {
        self.intervals[self.canon(v)]
    }

    /// Dominance-safe interval lookup at `block`: only combines `self.intervals[self.canon(v)]`
    /// when `self.canon(v)`'s defining block dominates `block`, preventing sibling-branch facts
    /// from leaking through non-dominating value-numbering representatives.
    pub(super) fn interval_at(&self, v: ValueId, block: RBlockId) -> Option<Iv> {
        let c = self.canon(v);
        if c != v && self.doms.dominates(self.def_blocks[c], block) {
            match (self.intervals[v], self.intervals[c]) {
                (Some(a), Some(b)) => {
                    Iv::try_new(a.lo().max(b.lo()), a.hi().min(b.hi())).or(Some(b))
                }
                (a, b) => b.or(a),
            }
        } else {
            self.intervals[v]
        }
    }

    pub(super) fn exact_len_origin(&self, v: ValueId) -> Option<LenOrigin> {
        self.len_origins
            .get(&v)
            .or_else(|| self.len_origins.get(&self.canon(v)))
            .copied()
    }

    /// A comparison implied by `prefix = length - (length % nonzero)`, if this is one.
    pub(super) fn aligned_prefix_comparison(
        &self,
        func: &Func,
        table: &TypeTable,
        kind: &OpKind,
    ) -> Option<(ValueId, ValueId, CmpOp, bool)> {
        let OpKind::Binary { op, l, r, ty } = kind else {
            return None;
        };
        let cmp_op = CmpOp::from_binary(*op)?;
        if !matches!(table.int_info(*ty), Some((false, _))) {
            return None;
        }
        let zero = |value: ValueId| {
            matches!(
                self.def_kind(func, self.canon(value)),
                Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
            )
        };
        let relation = if let Some(base) = self.aligned_prefix_base(func, table, *l) {
            if self.canon(*r) == base {
                match cmp_op {
                    CmpOp::Le => Some(true),
                    CmpOp::Gt => Some(false),
                    _ => None,
                }
            } else if zero(*r) {
                match cmp_op {
                    CmpOp::Lt => Some(false),
                    CmpOp::Ge => Some(true),
                    _ => None,
                }
            } else {
                None
            }
        } else if let Some(base) = self.aligned_prefix_base(func, table, *r) {
            if self.canon(*l) == base {
                match cmp_op {
                    CmpOp::Ge => Some(true),
                    CmpOp::Lt => Some(false),
                    _ => None,
                }
            } else if zero(*l) {
                match cmp_op {
                    CmpOp::Gt => Some(false),
                    CmpOp::Le => Some(true),
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        }?;
        Some((*l, *r, cmp_op, relation))
    }

    /// The canonical length of `length - (length % nonzero)`.
    pub(super) fn aligned_prefix_base(
        &self,
        func: &Func,
        table: &TypeTable,
        value: ValueId,
    ) -> Option<ValueId> {
        let OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l: base,
            r: remainder,
            ty,
        } = self.def_kind(func, self.canon(value))?
        else {
            return None;
        };
        if !matches!(table.int_info(*ty), Some((false, _))) {
            return None;
        }
        let OpKind::Binary {
            op: BinaryOp::Rem,
            l: dividend,
            r: divisor,
            ty: remainder_ty,
        } = self.def_kind(func, self.canon(*remainder))?
        else {
            return None;
        };
        if remainder_ty != ty || self.canon(*base) != self.canon(*dividend) {
            return None;
        }
        match self.def_kind(func, self.canon(*divisor)) {
            Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) if mask(*bits, *bytes) != 0 => {
                Some(self.canon(*base))
            }
            _ => None,
        }
    }

    /// Collects the known-true comparisons: decided switch edges and executed asserts, plus
    /// `!= const` disequalities for interval refinement and sentinel guards.
    pub(super) fn collect_facts(
        &mut self,
        func: &Func,
        table: &TypeTable,
        _interns: Option<&Interns>,
        excluded_asserts: &BTreeSet<OpSite>,
    ) {
        let mut facts = Vec::new();
        let mut ne_facts = Vec::new();
        let const_val = |v: ValueId| -> Option<u128> {
            let cv = self.canon(v);
            let max = self.widths[cv].map_or(u128::MAX, width_max);
            match self.def_kind(func, cv) {
                Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) => {
                    Some(mask(*bits, *bytes).min(max))
                }
                _ => None,
            }
        };
        let normalize = |cond: ValueId,
                         positive: bool,
                         site: Site,
                         facts: &mut Vec<Fact>,
                         ne_facts: &mut Vec<NeFact>| {
            let Some(OpKind::Binary { op, l, r, ty }) = self.def_kind(func, self.canon(cond))
            else {
                return;
            };
            if !matches!(table.int_info(*ty), Some((false, _))) {
                return;
            }
            let mut push = |x: ValueId, rel: Rel, y: ValueId| {
                facts.push(Fact {
                    x: Bound::Value(x),
                    rel,
                    y: Bound::Value(y),
                    site,
                });
            };
            match (op, positive) {
                (BinaryOp::Lt, true) => push(*l, Rel::Lt, *r),
                (BinaryOp::Lt, false) => push(*r, Rel::Le, *l),
                (BinaryOp::Le, true) => push(*l, Rel::Le, *r),
                (BinaryOp::Le, false) => push(*r, Rel::Lt, *l),
                (BinaryOp::Gt, true) => push(*r, Rel::Lt, *l),
                (BinaryOp::Gt, false) => push(*l, Rel::Le, *r),
                (BinaryOp::Ge, true) => push(*r, Rel::Le, *l),
                (BinaryOp::Ge, false) => push(*l, Rel::Lt, *r),
                (BinaryOp::Eq, true) | (BinaryOp::Ne, false) => {
                    push(*l, Rel::Le, *r);
                    push(*r, Rel::Le, *l);
                }
                (BinaryOp::Ne, true) | (BinaryOp::Eq, false) => {
                    if let Some(c) = const_val(*r) {
                        ne_facts.push(NeFact { v: *l, c, site });
                    } else if let Some(c) = const_val(*l) {
                        ne_facts.push(NeFact { v: *r, c, site });
                    }
                }
                _ => {}
            }
        };

        for (block_id, block) in func.blocks.iter_enumerated() {
            for (index, op) in block.all_ops().enumerate() {
                if excluded_asserts.contains(&OpSite {
                    block: block_id,
                    index,
                }) {
                    continue;
                }
                if let OpKind::Assert { cond, expected, .. } = &op.kind {
                    normalize(
                        *cond,
                        *expected,
                        Site::Assert {
                            block: block_id,
                            index,
                            cond: *cond,
                        },
                        &mut facts,
                        &mut ne_facts,
                    );
                }
            }
        }

        for (block_id, _block) in func.blocks.iter_enumerated().skip(1) {
            // The edge fact needs every entry into the block to decide the comparison the same
            // way: exactly one predecessor, reaching it over exactly one switch edge.
            let [pred] = self.preds[block_id].as_slice() else {
                continue;
            };
            let RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &func.blocks[*pred].term
            else {
                continue;
            };
            let mut entering: Vec<Option<u128>> = cases
                .iter()
                .filter(|case| case.target.block == block_id)
                .map(|case| Some(case.value))
                .collect();
            if default.block == block_id {
                entering.push(None);
            }
            let site = Site::Edge {
                target: block_id,
                cond: *scrut,
            };
            if let [Some(c)] = entering.as_slice() {
                if !matches!(
                    self.def_kind(func, self.canon(*scrut)),
                    Some(OpKind::Binary { .. })
                ) && matches!(table.int_info(*scrut_ty), Some((false, bits)) if *c <= width_max(bits))
                    && (*c > 1 || cases.iter().any(|case| case.value > 1))
                {
                    facts.push(Fact {
                        x: Bound::Const(*c),
                        rel: Rel::Le,
                        y: Bound::Value(*scrut),
                        site,
                    });
                    facts.push(Fact {
                        x: Bound::Value(*scrut),
                        rel: Rel::Le,
                        y: Bound::Const(*c),
                        site,
                    });
                }
            }
            // Switch default edge excludes every case constant on an unsigned integer scrutinee!
            if let [None] = entering.as_slice() {
                if !matches!(
                    self.def_kind(func, self.canon(*scrut)),
                    Some(OpKind::Binary { .. })
                ) {
                    if let Some((false, bits)) = table.int_info(*scrut_ty) {
                        let max = width_max(bits);
                        for case in cases {
                            if case.value <= max {
                                ne_facts.push(NeFact {
                                    v: *scrut,
                                    c: case.value,
                                    site,
                                });
                            }
                        }
                    }
                }
            }
            let positive = match entering.as_slice() {
                // The one case edge with value 0: the condition is false.
                [Some(0)] => false,
                // The one case edge with value 1: true.
                [Some(1)] => true,
                // The default edge, with 0 the only case value: not zero, so true.
                [None] if cases.iter().all(|case| case.value == 0) => true,
                _ => continue,
            };
            normalize(*scrut, positive, site, &mut facts, &mut ne_facts);
        }

        self.facts = facts;
        self.ne_facts = ne_facts;
    }

    /// Distributes fact indices to the blocks they hold in: a fact holds at a block's entry when
    /// its site is an edge into the block or a dominator, or an assert in a strict dominator
    /// (every op of a strict dominator has run by the time the block is entered).
    pub(super) fn scope_facts(&mut self, func: &Func) {
        let n_blocks = func.blocks.len();
        let mut by_edge_target: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_elem(Vec::new(), n_blocks);
        for list in &mut self.block_assert_facts {
            list.clear();
        }
        for (index, fact) in self.facts.iter().enumerate() {
            match fact.site {
                Site::Edge { target, .. } => by_edge_target[target].push(index),
                Site::Assert { block, .. } => self.block_assert_facts[block].push(index),
            }
        }

        let mut ne_by_edge_target: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_elem(Vec::new(), n_blocks);
        for list in &mut self.block_assert_ne_facts {
            list.clear();
        }
        for (index, fact) in self.ne_facts.iter().enumerate() {
            match fact.site {
                Site::Edge { target, .. } => ne_by_edge_target[target].push(index),
                Site::Assert { block, .. } => self.block_assert_ne_facts[block].push(index),
            }
        }

        for &block in &self.doms.rpo.clone() {
            let mut list = match self.doms.idom[block] {
                Some(idom) if idom != block => {
                    let parent_entry = &self.entry_facts[idom];
                    let parent_asserts = &self.block_assert_facts[idom];
                    let edges = &by_edge_target[block];
                    let mut inherited =
                        Vec::with_capacity(parent_entry.len() + parent_asserts.len() + edges.len());
                    inherited.extend_from_slice(parent_entry);
                    inherited.extend_from_slice(parent_asserts);
                    inherited
                }
                _ => Vec::with_capacity(by_edge_target[block].len()),
            };
            list.extend_from_slice(&by_edge_target[block]);
            self.entry_facts[block] = list;

            let mut ne_list = match self.doms.idom[block] {
                Some(idom) if idom != block => {
                    let parent_entry = &self.entry_ne_facts[idom];
                    let parent_asserts = &self.block_assert_ne_facts[idom];
                    let edges = &ne_by_edge_target[block];
                    let mut inherited =
                        Vec::with_capacity(parent_entry.len() + parent_asserts.len() + edges.len());
                    inherited.extend_from_slice(parent_entry);
                    inherited.extend_from_slice(parent_asserts);
                    inherited
                }
                _ => Vec::with_capacity(ne_by_edge_target[block].len()),
            };
            ne_list.extend_from_slice(&ne_by_edge_target[block]);
            self.entry_ne_facts[block] = ne_list;
        }
    }

    /// Fact indices that hold at `block`'s terminator: everything at entry plus its own asserts.
    pub(super) fn term_facts(&self, block: RBlockId) -> Vec<usize> {
        let entry = &self.entry_facts[block];
        let local = &self.block_assert_facts[block];
        let mut list = Vec::with_capacity(entry.len() + local.len());
        list.extend_from_slice(entry);
        list.extend_from_slice(local);
        list
    }

    pub(super) fn term_ne_facts(&self, block: RBlockId) -> Vec<usize> {
        let entry = &self.entry_ne_facts[block];
        let local = &self.block_assert_ne_facts[block];
        let mut list = Vec::with_capacity(entry.len() + local.len());
        list.extend_from_slice(entry);
        list.extend_from_slice(local);
        list
    }
}
