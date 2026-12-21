//! [`Analysis`] initialization, fallback GVN, affine-definition collection, and fact scoping.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::heap::is_global_vec_ty;
use crate::jir::interns::Interns;
use crate::jir::repr::{Dominators, Func, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId, UnaryOp};
use crate::jir::types::{AllocatorIdentity, RepresentationCandidate, TypeKind};
use crate::jir::TypeTable;

use super::super::cfg::mask;
use super::super::witness::CmpOp;
use super::gvn::LenOrigin;
use super::iv::{width_max, Iv};
use super::metadata::is_slice_pointer;
use super::signed::SignedAnalysis;
use super::{
    is_bool_ty, peeled_desc, AffineDef, Analysis, Bound, Fact, MinIntrinsicFact, MinParamFact,
    NeFact, OpSite, RangeInputs, RangeMode, Rel, Site,
};
use crate::fast_hash::LookupMap;

fn inspect_val_ty(table: &TypeTable, ty: TypeId, need_vec_check: bool) -> (Option<u32>, bool) {
    let Some(raw) = table.get(ty) else {
        return (None, false);
    };
    let unsigned_bits = raw
        .js
        .int
        .and_then(|int| (!int.signed).then_some(int.bits()));
    if !need_vec_check || unsigned_bits.is_some() {
        return (unsigned_bits, false);
    }
    let peeled = if raw.js.peeled == ty {
        raw
    } else {
        let Some(d) = table.get(raw.js.peeled) else {
            return (None, false);
        };
        d
    };
    let is_vec = (peeled.candidate() == RepresentationCandidate::Vec
        && peeled.allocator() == AllocatorIdentity::Global)
        || match peeled.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                peeled_desc(table, pointee).is_some_and(|d| {
                    d.candidate() == RepresentationCandidate::Vec
                        && d.allocator() == AllocatorIdentity::Global
                })
            }
            _ => false,
        };
    (None, is_vec)
}

pub(super) const fn simple_cast_tag(kind: CastKind) -> (u8, Option<u32>) {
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

pub(super) const fn simple_binop_tag(op: BinaryOp) -> u8 {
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

pub(super) const fn simple_unop_tag(op: UnaryOp) -> u8 {
    match op {
        UnaryOp::Not => 0,
        UnaryOp::Neg => 1,
        UnaryOp::PtrMetadata => 2,
    }
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(super) enum SimpleGvnKey {
    Scalar(u128, u8, TypeId),
    Binary(u8, u32, u32, TypeId),
    Unary(u8, u32, TypeId),
    Cast((u8, Option<u32>), u32, TypeId, TypeId),
    JsStringLen(u32, TypeId),
    JsStringCharCodeAt(u32, u32, TypeId),
}

impl Analysis {
    pub(super) fn init(
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        arena_facts: Option<&ProgramBoundsFacts>,
        effects: Option<&EffectsSummaries>,
        mode: RangeMode,
    ) -> (Self, bool) {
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

        let mut has_vec = func.cells.iter().any(|c| is_global_vec_ty(table, c.ty));
        let mut has_unsigned = false;
        let mut widths: IndexVec<ValueId, Option<u32>> = IndexVec::with_capacity(n);
        let mut last_ty: Option<(TypeId, Option<u32>, bool)> = None;
        for def in &func.values {
            let (unsigned_bits, is_vec) = match last_ty {
                Some((prev_ty, prev_bits, prev_is_vec)) if prev_ty == def.ty => {
                    (prev_bits, prev_is_vec)
                }
                _ => {
                    let res = inspect_val_ty(table, def.ty, !has_vec);
                    last_ty = Some((def.ty, res.0, res.1));
                    res
                }
            };
            has_unsigned |= unsigned_bits.is_some();
            has_vec |= is_vec;
            widths.push(unsigned_bits);
        }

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
            affine_defs: None,
            facts: Vec::new(),
            entry_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            block_assert_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            ne_facts: Vec::new(),
            entry_ne_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            block_assert_ne_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            len_origins: None,
            downward_bounds: Vec::new(),
            local_bounded_vecs: Vec::new(),
            load_to_local_vec: BTreeMap::new(),
            arena_len_handle: BTreeMap::new(),
            arena_val_origin: BTreeMap::new(),
            ret_vec_elem_len: BTreeMap::new(),
            min_param_facts: Vec::new(),
            min_intrinsic_facts: Vec::new(),
            nonempty_vec_lens: BTreeSet::new(),
            mode,
        };
        let no_excluded = BTreeSet::new();
        let has_param_slice_eq_len = arena_facts
            .and_then(|af| af.param_slice_eq_len.get(&func.item))
            .is_some_and(|eqs| !eqs.is_empty());
        if !has_vec && !has_param_slice_eq_len {
            analysis.number_values_without_vec_tracker(ctx);
        } else {
            analysis.number_values(ctx);
        }
        if has_unsigned {
            analysis.collect_affine_defs(func, table, interns);
        }
        analysis.collect_facts(func, table, interns, &no_excluded);
        analysis.scope_facts(func);
        if has_unsigned {
            analysis.collect_min_param_facts(func, table, interns);
            analysis.compute_intervals_with_signed_bridge(ctx, &no_excluded);
        }
        (analysis, has_vec)
    }

    /// Lightweight value numbering used whenever `func` has zero `Vec` types and no
    /// `ParamSliceEqLen` facts: produces the bit-exact same `canon` classes while skipping
    /// `VecLenTracker` and `unify_lockstep_slice_params`.
    pub(super) fn number_values_without_vec_tracker(&mut self, ctx: RangeInputs<'_>) {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let has_non_entry_params =
            func.blocks.len() > 1 && func.blocks.iter().skip(1).any(|b| !b.params.is_empty());
        let incoming: Option<IndexVec<RBlockId, Vec<&[ValueId]>>> =
            has_non_entry_params.then(|| {
                let mut inc: IndexVec<RBlockId, Vec<&[ValueId]>> =
                    IndexVec::from_elem(Vec::new(), func.blocks.len());
                for block in &func.blocks {
                    for (target, args) in block.term.edges() {
                        if !func.blocks[target].params.is_empty() {
                            inc[target].push(args);
                        }
                    }
                }
                inc
            });
        let mut classes: LookupMap<SimpleGvnKey, ValueId> = LookupMap::new();
        for rpo_idx in 0..self.doms.rpo.len() {
            let block = self.doms.rpo[rpo_idx];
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
                    OpKind::Field {
                        base,
                        variant: None,
                        field: 0,
                    } => match self.def_kind(func, self.canon(*base)) {
                        Some(OpKind::Binary {
                            op: BinaryOp::MulWithOverflow,
                            l,
                            r,
                            ty,
                        }) if table.int_info(*ty) == Some((false, bits)) => {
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
                        Some(OpKind::Binary {
                            op: BinaryOp::AddWithOverflow,
                            l,
                            r,
                            ty,
                        }) if table.int_info(*ty) == Some((false, bits)) => {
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
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(def) = affine {
                    let table = self
                        .affine_defs
                        .get_or_insert_with(|| IndexVec::from_elem(None, func.values.len()));
                    table[res] = Some(def);
                }
            }
        }
    }

    pub(super) fn intervals_for_smi(
        func: &Func,
        table: &TypeTable,
        interns: &Interns,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> Self {
        Self::init(
            func,
            table,
            Some(interns),
            arena_facts,
            None,
            RangeMode::SmiEstimate,
        )
        .0
    }

    pub(super) fn of(
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        arena_facts: Option<&ProgramBoundsFacts>,
        effects: Option<&EffectsSummaries>,
        has_bounds_assert: bool,
    ) -> Self {
        let (mut analysis, has_vec) = Self::init(
            func,
            table,
            interns,
            arena_facts,
            effects,
            RangeMode::BoundsProof,
        );
        if has_bounds_assert {
            analysis.compute_downward_bounds(func, table);
            analysis.compute_local_bounded_vecs(func, table, has_vec);
            if let Some(af) = arena_facts {
                analysis.compute_arena_origins(func, table, interns, af);
            }
        }
        analysis
    }

    /// Recomputes guard facts, intervals, and downward-loop bounds while excluding any scheduled
    /// `Assert` deletions in `excluded`, guaranteeing non-circular proofs grounded solely in
    /// surviving asserts and branch edges.
    /// Checks whether `p` is a `0..limit` unit-stepped unsigned loop induction parameter guarded
    /// against `limit` by `site` (`p != limit` on entry to `guard_blk`):
    /// - `p` is a non-entry block parameter of `header`,
    /// - `limit` is defined in a block strictly dominating `header`,
    /// - every non-back-edge into `header` initializes `p` to `0`, and
    /// - every back-edge into `header` is dominated by `guard_blk` and advances `p` by `+1`.
    ///
    /// By induction (`0 <= limit`, and `p <= limit && p != limit => p < limit => p + 1 <= limit`),
    /// `p < limit` holds at `guard_blk` without overflow.
    fn is_unit_stepped_zero_loop_bound(
        &self,
        func: &Func,
        interns: Option<&Interns>,
        p_raw: ValueId,
        limit_raw: ValueId,
        site: Site,
        const_val: &impl Fn(ValueId) -> Option<u128>,
    ) -> bool {
        let Site::Edge {
            target: guard_blk, ..
        } = site
        else {
            return false;
        };
        let p = self.canon(p_raw);
        let limit = self.canon(limit_raw);
        if self.defs[p].is_some() {
            return false;
        }
        let header = self.def_blocks[p];
        if header.0 == 0 {
            return false;
        }
        let Some(param_pos) = func.blocks[header].params.iter().position(|&v| v == p) else {
            return false;
        };
        let limit_blk = self.def_blocks[limit];
        if limit_blk == header || !self.doms.dominates(limit_blk, header) {
            return false;
        }

        let mut saw_entry = false;
        let mut saw_back = false;
        for &pred in &self.doms.preds[header] {
            let is_back = self.doms.dominates(header, pred);
            let mut matched_edge = false;
            for (target, args) in func.blocks[pred].term.edges() {
                if target != header {
                    continue;
                }
                matched_edge = true;
                let Some(&arg) = args.get(param_pos) else {
                    return false;
                };
                if is_back {
                    if !self.doms.dominates(guard_blk, pred) {
                        return false;
                    }
                    let is_p_plus_one = match self.def_kind(func, self.canon(arg)) {
                        Some(OpKind::Binary {
                            op: BinaryOp::Add | BinaryOp::AddUnchecked,
                            l,
                            r,
                            ..
                        }) => {
                            (self.canon(*l) == p && const_val(*r) == Some(1))
                                || (self.canon(*r) == p && const_val(*l) == Some(1))
                        }
                        Some(OpKind::Field {
                            base,
                            variant: None,
                            field: 0,
                        }) => matches!(
                            self.def_kind(func, self.canon(*base)),
                            Some(OpKind::Binary {
                                op: BinaryOp::AddWithOverflow,
                                l,
                                r,
                                ..
                            }) if (self.canon(*l) == p && const_val(*r) == Some(1))
                                || (self.canon(*r) == p && const_val(*l) == Some(1))
                        ),
                        Some(OpKind::Intrinsic { name, args, .. })
                            if args.len() == 2
                                && interns.and_then(|i| i.str(*name)).is_some_and(|n| {
                                    matches!(n, "wrapping_add" | "unchecked_add")
                                }) =>
                        {
                            (self.canon(args[0]) == p && const_val(args[1]) == Some(1))
                                || (self.canon(args[1]) == p && const_val(args[0]) == Some(1))
                        }
                        _ => false,
                    };
                    if !is_p_plus_one {
                        return false;
                    }
                    saw_back = true;
                } else {
                    let valid_init = const_val(arg) == Some(0)
                        || const_val(arg)
                            .zip(const_val(limit))
                            .is_some_and(|(a, b)| a <= b);
                    if !valid_init {
                        return false;
                    }
                    saw_entry = true;
                }
            }
            if !matched_edge {
                return false;
            }
        }
        saw_entry && saw_back
    }

    pub(super) fn compute_intervals_with_signed_bridge(
        &mut self,
        ctx: RangeInputs<'_>,
        excluded: &BTreeSet<OpSite>,
    ) {
        self.compute_intervals(ctx, None);
        let mut casts: Vec<(RBlockId, ValueId, u32)> = Vec::new();
        for &block in &self.doms.rpo {
            for op in ctx.func.blocks[block].all_ops() {
                if let OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    from,
                    to,
                } = &op.kind
                {
                    if let (Some((true, _)), Some((false, to_bits))) =
                        (ctx.table.int_info(*from), ctx.table.int_info(*to))
                    {
                        casts.push((block, *v, to_bits));
                    }
                }
            }
        }
        if casts.is_empty() {
            return;
        }
        let sa = SignedAnalysis::of(ctx.func, ctx.table, self, excluded);
        let any_tight = casts.iter().any(|&(block, src, to_bits)| {
            sa.interval_in(self, src, block)
                .is_some_and(|siv| siv.lo() >= 0 && (siv.hi() as u128) <= width_max(to_bits))
        });
        if any_tight {
            self.intervals.as_mut_slice().fill(None);
            self.compute_intervals(ctx, Some(&sa));
        }
    }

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
        self.min_param_facts.clear();
        self.min_intrinsic_facts.clear();
        self.collect_facts(ctx.func, ctx.table, ctx.interns, excluded);
        self.scope_facts(ctx.func);
        self.collect_min_param_facts(ctx.func, ctx.table, ctx.interns);
        self.compute_intervals_with_signed_bridge(ctx, excluded);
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

    #[inline]
    pub(super) fn affine_def(&self, v: ValueId) -> Option<AffineDef> {
        self.affine_defs.as_ref().and_then(|defs| defs[v])
    }

    #[inline]
    pub(super) fn len_origin_raw(&self, v: ValueId) -> Option<LenOrigin> {
        self.len_origins.as_ref().and_then(|lo| lo[v])
    }

    #[inline]
    pub(super) fn exact_len_origin(&self, v: ValueId) -> Option<LenOrigin> {
        let lo = self.len_origins.as_ref()?;
        lo[v].or_else(|| lo[self.canon(v)])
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
        interns: Option<&Interns>,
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
                    synthetic_interval_only: false,
                });
                // Reverse-transfer of wrapping subtraction: if `(a - k) < C` (or `<= C`) at
                // unsigned width `W` with `0 < k` and `U + k <= 2^W - 1` (where `U = C - 1` for
                // `<` or `U = C` for `<=`), then `a < k` would wrap above `U`, so `a in [k, U + k]`.
                if let Some(c) = const_val(y) {
                    if let Some(OpKind::Binary {
                        op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                        l: sub_a,
                        r: sub_k,
                        ty: sub_ty,
                    }) = self.def_kind(func, self.canon(x))
                    {
                        if let (Some((false, bits)), Some(k)) =
                            (table.int_info(*sub_ty), const_val(*sub_k))
                        {
                            let max = width_max(bits);
                            let u = match rel {
                                Rel::Lt => c.checked_sub(1),
                                Rel::Le => Some(c),
                            };
                            if k > 0 {
                                if let Some(hi) = u.and_then(|u| u.checked_add(k)) {
                                    if hi <= max {
                                        facts.push(Fact {
                                            x: Bound::Const(k),
                                            rel: Rel::Le,
                                            y: Bound::Value(*sub_a),
                                            site,
                                            synthetic_interval_only: true,
                                        });
                                        facts.push(Fact {
                                            x: Bound::Value(*sub_a),
                                            rel: Rel::Le,
                                            y: Bound::Const(hi),
                                            site,
                                            synthetic_interval_only: true,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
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
                    } else if self.mode == RangeMode::SmiEstimate {
                        if self.is_unit_stepped_zero_loop_bound(
                            func, interns, *l, *r, site, &const_val,
                        ) {
                            push(*l, Rel::Lt, *r);
                        } else if self.is_unit_stepped_zero_loop_bound(
                            func, interns, *r, *l, site, &const_val,
                        ) {
                            push(*r, Rel::Lt, *l);
                        }
                    }
                }
                _ => {}
            }
        };

        for (block_id, block) in func.blocks.iter_enumerated() {
            for (index, op) in block.all_ops().enumerate() {
                if !excluded_asserts.is_empty()
                    && excluded_asserts.contains(&OpSite {
                        block: block_id,
                        index,
                    })
                {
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
            let [pred] = self.doms.preds[block_id].as_slice() else {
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
            let mut single: Option<Option<u128>> = None;
            let mut many = false;
            for case in cases {
                if case.target.block == block_id {
                    if single.is_some() {
                        many = true;
                        break;
                    }
                    single = Some(Some(case.value));
                }
            }
            if !many && default.block == block_id {
                if single.is_some() {
                    many = true;
                } else {
                    single = Some(None);
                }
            }
            let Some(only_edge) = (!many).then_some(single).flatten() else {
                continue;
            };
            let site = Site::Edge {
                target: block_id,
                cond: *scrut,
            };
            if let Some(c) = only_edge {
                if !matches!(
                    self.def_kind(func, self.canon(*scrut)),
                    Some(OpKind::Binary { .. })
                ) && matches!(table.int_info(*scrut_ty), Some((false, bits)) if c <= width_max(bits))
                    && (c > 1 || cases.iter().any(|case| case.value > 1))
                {
                    facts.push(Fact {
                        x: Bound::Const(c),
                        rel: Rel::Le,
                        y: Bound::Value(*scrut),
                        site,
                        synthetic_interval_only: false,
                    });
                    facts.push(Fact {
                        x: Bound::Value(*scrut),
                        rel: Rel::Le,
                        y: Bound::Const(c),
                        site,
                        synthetic_interval_only: false,
                    });
                }
            } else if !matches!(
                self.def_kind(func, self.canon(*scrut)),
                Some(OpKind::Binary { .. })
            ) {
                // Switch default edge excludes every case constant on an unsigned integer scrutinee!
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
            let positive = match only_edge {
                // The one case edge with value 0: the condition is false.
                Some(0) => false,
                // The one case edge with value 1: true.
                Some(1) => true,
                // The default edge, with 0 the only case value: not zero, so true.
                None if cases.iter().all(|case| case.value == 0) => true,
                // For `bool` scrutinees in SmiEstimate, `cases: [1]` with `default` implies false.
                None if self.mode == RangeMode::SmiEstimate
                    && !cases.is_empty()
                    && cases.iter().all(|case| case.value == 1)
                    && matches!(table.get(*scrut_ty).map(|d| &d.kind), Some(TypeKind::Bool)) =>
                {
                    false
                }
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
        let has_facts = !self.facts.is_empty();
        let has_ne_facts = !self.ne_facts.is_empty();
        if !has_facts && !has_ne_facts {
            return;
        }
        let n_blocks = func.blocks.len();
        let by_edge_target = if has_facts {
            let mut by_edge: IndexVec<RBlockId, Vec<usize>> =
                IndexVec::from_elem(Vec::new(), n_blocks);
            for list in &mut self.block_assert_facts {
                list.clear();
            }
            for (index, fact) in self.facts.iter().enumerate() {
                match fact.site {
                    Site::Edge { target, .. } => by_edge[target].push(index),
                    Site::Assert { block, .. } => self.block_assert_facts[block].push(index),
                }
            }
            Some(by_edge)
        } else {
            None
        };

        let ne_by_edge_target = if has_ne_facts {
            let mut by_edge: IndexVec<RBlockId, Vec<usize>> =
                IndexVec::from_elem(Vec::new(), n_blocks);
            for list in &mut self.block_assert_ne_facts {
                list.clear();
            }
            for (index, fact) in self.ne_facts.iter().enumerate() {
                match fact.site {
                    Site::Edge { target, .. } => by_edge[target].push(index),
                    Site::Assert { block, .. } => self.block_assert_ne_facts[block].push(index),
                }
            }
            Some(by_edge)
        } else {
            None
        };

        for rpo_idx in 0..self.doms.rpo.len() {
            let block = self.doms.rpo[rpo_idx];
            let idom = self.doms.idom[block].filter(|&i| i != block);
            if let Some(ref by_edge_target) = by_edge_target {
                let edges = &by_edge_target[block];
                let mut list = match idom {
                    Some(idom) => {
                        let parent_entry = &self.entry_facts[idom];
                        let parent_asserts = &self.block_assert_facts[idom];
                        let mut inherited = Vec::with_capacity(
                            parent_entry.len() + parent_asserts.len() + edges.len(),
                        );
                        inherited.extend_from_slice(parent_entry);
                        inherited.extend_from_slice(parent_asserts);
                        inherited
                    }
                    None => Vec::with_capacity(edges.len()),
                };
                list.extend_from_slice(edges);
                self.entry_facts[block] = list;
            }

            if let Some(ref ne_by_edge_target) = ne_by_edge_target {
                let edges = &ne_by_edge_target[block];
                let mut ne_list = match idom {
                    Some(idom) => {
                        let parent_entry = &self.entry_ne_facts[idom];
                        let parent_asserts = &self.block_assert_ne_facts[idom];
                        let mut inherited = Vec::with_capacity(
                            parent_entry.len() + parent_asserts.len() + edges.len(),
                        );
                        inherited.extend_from_slice(parent_entry);
                        inherited.extend_from_slice(parent_asserts);
                        inherited
                    }
                    None => Vec::with_capacity(edges.len()),
                };
                ne_list.extend_from_slice(edges);
                self.entry_ne_facts[block] = ne_list;
            }
        }
    }

    fn collect_min_intrinsic_facts(&mut self, func: &Func, interns: &Interns) {
        let mut intrinsic_derived: Vec<MinIntrinsicFact> = Vec::new();
        for &blk in &self.doms.rpo {
            for op in func.blocks[blk].all_ops() {
                let Some(res) = op.result else { continue };
                let Some(bits) = self.widths[res] else {
                    continue;
                };
                if let OpKind::Intrinsic { name, args, .. } = &op.kind {
                    if args.len() == 2
                        && interns.str(*name) == Some("integer_min")
                        && self.widths[args[0]] == Some(bits)
                        && self.widths[args[1]] == Some(bits)
                    {
                        intrinsic_derived.push(MinIntrinsicFact {
                            res,
                            block: blk,
                            rhs: args[0],
                        });
                        if self.canon(args[1]) != self.canon(args[0]) {
                            intrinsic_derived.push(MinIntrinsicFact {
                                res,
                                block: blk,
                                rhs: args[1],
                            });
                        }
                    }
                }
            }
        }
        for mf in intrinsic_derived {
            self.min_intrinsic_facts.push(mf);
            let fact_idx = self.facts.len();
            self.facts.push(Fact {
                x: Bound::Value(mf.res),
                rel: Rel::Le,
                y: Bound::Value(mf.rhs),
                site: Site::Edge {
                    target: mf.block,
                    cond: mf.res,
                },
                synthetic_interval_only: true,
            });
            for &b in &self.doms.rpo {
                if self.doms.dominates(mf.block, b) {
                    self.entry_facts[b].push(fact_idx);
                }
            }
        }
    }

    /// Derives `param <= rhs` facts for two-edge acyclic merge parameters `param = min(a, b)`
    /// (two-predecessor diamonds, one-sided `if` clamp diamonds, and single-predecessor 2-way
    /// `Switch` diamonds) plus unsigned `integer_min(a, b)` intrinsics (`res <= a`, `res <= b`).
    pub(super) fn collect_min_param_facts(
        &mut self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
    ) {
        if let Some(interns) = interns {
            self.collect_min_intrinsic_facts(func, interns);
        }
        if func.blocks.len() <= 1 {
            return;
        }
        let switch_edge_le_site =
            |pred: RBlockId, blk: RBlockId, lo_c: ValueId, hi_c: ValueId| -> Option<Site> {
                let RTerm::Switch {
                    scrut,
                    scrut_ty,
                    cases,
                    default,
                } = &func.blocks[pred].term
                else {
                    return None;
                };
                let mut only_edge: Option<Option<u128>> = None;
                let mut many = false;
                for c in cases {
                    if c.target.block == blk {
                        if only_edge.is_some() {
                            many = true;
                            break;
                        }
                        only_edge = Some(Some(c.value));
                    }
                }
                if !many && default.block == blk {
                    if only_edge.is_some() {
                        many = true;
                    } else {
                        only_edge = Some(None);
                    }
                }
                let positive = match (!many).then_some(only_edge).flatten()? {
                    Some(0) => false,
                    Some(1) => true,
                    None if cases.iter().all(|c| c.value == 0) => true,
                    None if is_bool_ty(table, *scrut_ty)
                        && !cases.is_empty()
                        && cases.iter().all(|c| c.value == 1) =>
                    {
                        false
                    }
                    _ => return None,
                };
                let Some(OpKind::Binary { op, l, r, ty }) = self.def_kind(func, self.canon(*scrut))
                else {
                    return None;
                };
                if !matches!(table.int_info(*ty), Some((false, _))) {
                    return None;
                }
                let pair =
                    match (*op, positive) {
                        (BinaryOp::Lt | BinaryOp::Le, true)
                        | (BinaryOp::Gt | BinaryOp::Ge, false) => (self.canon(*l), self.canon(*r)),
                        (BinaryOp::Gt | BinaryOp::Ge, true)
                        | (BinaryOp::Lt | BinaryOp::Le, false) => (self.canon(*r), self.canon(*l)),
                        _ => return None,
                    };
                (pair == (lo_c, hi_c)).then_some(Site::Edge {
                    target: blk,
                    cond: *scrut,
                })
            };
        let mut derived: Vec<(RBlockId, ValueId, ValueId, Site)> = Vec::new();
        for &blk in &self.doms.rpo {
            if blk.0 == 0 || func.blocks[blk].params.is_empty() {
                continue;
            }
            let preds = &self.doms.preds[blk];
            if preds.is_empty() || preds.len() > 2 {
                continue;
            }
            if preds.iter().any(|&p| self.doms.dominates(blk, p)) {
                continue;
            }
            let mut edges: Vec<(RBlockId, &[ValueId])> = Vec::new();
            for &pred in preds {
                for (target, args) in func.blocks[pred].term.edges() {
                    if target == blk {
                        edges.push((pred, args));
                    }
                }
            }
            if edges.len() != 2 {
                continue;
            }
            let (p0, args0) = edges[0];
            let (p1, args1) = edges[1];
            let resolve_dom_rhs = |v: ValueId, vc: ValueId| -> Option<ValueId> {
                if self.doms.dominates(self.def_blocks[v], blk) {
                    Some(v)
                } else if self.doms.dominates(self.def_blocks[vc], blk) {
                    Some(vc)
                } else {
                    None
                }
            };
            if p0 == p1 {
                // Single-predecessor 2-way `Switch` diamond passing `(a_case, a_def)` directly.
                if preds.as_slice() != [p0] {
                    continue;
                }
                let RTerm::Switch {
                    scrut,
                    scrut_ty,
                    cases,
                    default,
                } = &func.blocks[p0].term
                else {
                    continue;
                };
                if cases.len() != 1
                    || cases[0].target.block != blk
                    || default.block != blk
                    || !(cases[0].value == 0
                        || (cases[0].value == 1 && is_bool_ty(table, *scrut_ty)))
                {
                    continue;
                }
                let Some(OpKind::Binary { op, l, r, ty }) = self.def_kind(func, self.canon(*scrut))
                else {
                    continue;
                };
                if !matches!(table.int_info(*ty), Some((false, _))) {
                    continue;
                }
                let edge_le_pair = |positive: bool| -> Option<(ValueId, ValueId)> {
                    match (*op, positive) {
                        (BinaryOp::Lt | BinaryOp::Le, true)
                        | (BinaryOp::Gt | BinaryOp::Ge, false) => {
                            Some((self.canon(*l), self.canon(*r)))
                        }
                        (BinaryOp::Gt | BinaryOp::Ge, true)
                        | (BinaryOp::Lt | BinaryOp::Le, false) => {
                            Some((self.canon(*r), self.canon(*l)))
                        }
                        _ => None,
                    }
                };
                let case_pos = cases[0].value == 1;
                let (Some(case_rel), Some(def_rel)) =
                    (edge_le_pair(case_pos), edge_le_pair(!case_pos))
                else {
                    continue;
                };
                let site = Site::Edge {
                    target: blk,
                    cond: *scrut,
                };
                for (pos, &param) in func.blocks[blk].params.iter().enumerate() {
                    if self.widths[param].is_none() {
                        continue;
                    }
                    let (Some(&a_case), Some(&a_def)) =
                        (cases[0].target.args.get(pos), default.args.get(pos))
                    else {
                        continue;
                    };
                    let c_case = self.canon(a_case);
                    let c_def = self.canon(a_def);
                    if c_case == c_def {
                        continue;
                    }
                    if def_rel == (c_def, c_case) {
                        if let Some(rhs) = resolve_dom_rhs(a_case, c_case) {
                            derived.push((blk, param, rhs, site));
                        }
                    }
                    if case_rel == (c_case, c_def) {
                        if let Some(rhs) = resolve_dom_rhs(a_def, c_def) {
                            derived.push((blk, param, rhs, site));
                        }
                    }
                }
                continue;
            }
            if self.facts.is_empty() {
                continue;
            }
            let tf0 = self.term_facts(p0);
            let tf1 = self.term_facts(p1);
            for (pos, &param) in func.blocks[blk].params.iter().enumerate() {
                if self.widths[param].is_none() {
                    continue;
                }
                let (Some(&a0), Some(&a1)) = (args0.get(pos), args1.get(pos)) else {
                    continue;
                };
                let c0 = self.canon(a0);
                let c1 = self.canon(a1);
                if c0 == c1 {
                    continue;
                }
                let find_le_guard =
                    |term_facts: &[usize], lo_c: ValueId, hi_c: ValueId| -> Option<Site> {
                        term_facts.iter().find_map(|&fi| {
                            let f = &self.facts[fi];
                            if f.synthetic_interval_only {
                                return None;
                            }
                            let (Bound::Value(fx), Bound::Value(fy)) = (f.x, f.y) else {
                                return None;
                            };
                            (self.canon(fx) == lo_c && self.canon(fy) == hi_c).then_some(f.site)
                        })
                    };
                if let Some(rhs) = resolve_dom_rhs(a1, c1) {
                    if let Some(g0) =
                        find_le_guard(&tf0, c0, c1).or_else(|| switch_edge_le_site(p0, blk, c0, c1))
                    {
                        derived.push((blk, param, rhs, g0));
                    }
                }
                if let Some(rhs) = resolve_dom_rhs(a0, c0) {
                    if let Some(g1) =
                        find_le_guard(&tf1, c1, c0).or_else(|| switch_edge_le_site(p1, blk, c1, c0))
                    {
                        derived.push((blk, param, rhs, g1));
                    }
                }
            }
        }
        for (blk, param, rhs, other_guard) in derived {
            self.min_param_facts.push(MinParamFact {
                param,
                block: blk,
                rhs,
                other_guard,
            });
            let fact_idx = self.facts.len();
            self.facts.push(Fact {
                x: Bound::Value(param),
                rel: Rel::Le,
                y: Bound::Value(rhs),
                site: other_guard,
                synthetic_interval_only: true,
            });
            for &b in &self.doms.rpo {
                if self.doms.dominates(blk, b) {
                    self.entry_facts[b].push(fact_idx);
                }
            }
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
