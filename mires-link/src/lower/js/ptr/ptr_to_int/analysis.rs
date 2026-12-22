//! Typed SSA `PtrToInt` classification (alignment-mask, zero-eq, same-stride diff) and plan
//! construction.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{Dominators, Func, Op, OpKind, RBlockId, RTerm, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue, UnaryOp};
use mires_object::jir::types::{IntRepr, TypeId, TypeKind, TypeTable};

use super::super::super::value::{self, size_of};
use super::simplify::UNMINTABLE_HIGH_ADDR;

/// Canonical byte stride passed as the 2nd argument to `__rt.addr(ptr, stride)` /
/// `__rt.ptr_align_mask` / `__rt.ptr_is_null` / `__rt.addr_diff` for `pointee`.
pub(in super::super::super) fn ptr_addr_stride(table: &TypeTable, pointee: TypeId) -> u64 {
    let elem = match value::kind(table, table.peeled(pointee)) {
        Some(TypeKind::Slice(el)) => *el,
        _ => pointee,
    };
    size_of(table, elem)
        .filter(|&s| s > 0)
        .or_else(|| value::align_of(table, elem))
        .unwrap_or(1)
        .max(1)
}

fn ptr_addr_align(table: &TypeTable, pointee: TypeId) -> u64 {
    let elem = match value::kind(table, table.peeled(pointee)) {
        Some(TypeKind::Slice(el)) => *el,
        _ => pointee,
    };
    value::align_of(table, elem).unwrap_or(1).max(1)
}

/// Source pointer, byte stride, and alignment of a 32-bit `PtrToInt` SSA op
/// (`PointerExposeProvenance` or thin raw-pointer / non-boxing-ref `Transmute` to a 32-bit
/// `Number` integer).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super::super) struct PtrToIntSource {
    pub ptr: ValueId,
    pub stride: u64,
    pub align: u64,
}

/// How an SSA `PtrToInt` root op is lowered instead of eager `__rt.addr(ptr, stride)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super::super) enum PtrToIntRootPlan {
    /// Emit `__rt.ptr_align_mask(ptr, stride, mask)` in place at the `PtrToInt` site (`mask` in
    /// `{1, 3, 7, 15}`).
    AlignMask {
        source: PtrToIntSource,
        mask: u32,
        /// For inline `Intrinsic` transmutes with a downstream effect before the use site.
        eager_temp: bool,
    },
    /// Emit `typeof p === "number" ? (p >>> 0 | p | 0) : 0` in place at the `PtrToInt` site when
    /// `stride >= 2`, `stride % 2 == 0`, `align >= 2`, `align % 2 == 0`, `!raw_byte_derefs`, and
    /// every non-parity use is strictly dominated by the private odd-parity (`(v & 1) === 1`) arm.
    OddTagOnly {
        source: PtrToIntSource,
        signed: bool,
        /// For inline `Intrinsic` transmutes with a downstream effect before the use site.
        eager_temp: bool,
    },
    /// Skip emitting the `PtrToInt` op (and its pure aliases); every consumer lowers directly from
    /// `source` via `__rt.addr_diff` or `simplify_addr_zero_eq`.
    Deferred(PtrToIntSource),
}

/// Direct `__rt.addr_diff(lhs, rhs[, stride])` lowering for a 32-bit `Sub` / `wrapping_sub` /
/// `unchecked_sub` op whose operands both originate from same-stride `PtrToInt` roots.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super::super) struct AddrDiffLowering {
    pub lhs_ptr: ValueId,
    pub rhs_ptr: ValueId,
    pub stride: u64,
    pub signed: bool,
    pub eager_temp: bool,
}

/// Direct `simplify_addr_zero_eq` lowering for a 32-bit `Eq` / `Ne` comparison of a deferred
/// `PtrToInt` value against `0`, a non-16-aligned constant, or a 16-aligned constant `< 4096`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super::super) struct AddrZeroEqLowering {
    pub ptr: ValueId,
    pub stride: u64,
    pub cmp_signed: bool,
    pub const_u32: u32,
    pub negated: bool,
    pub eager_temp: bool,
}

/// Precomputed per-function typed SSA `PtrToInt` lowering plan.
#[derive(Default)]
pub(in super::super::super) struct PtrToIntAnalysis {
    pub roots: BTreeMap<ValueId, PtrToIntRootPlan>,
    pub skipped_aliases: BTreeSet<ValueId>,
    pub addr_diffs: BTreeMap<ValueId, AddrDiffLowering>,
    pub addr_zero_eqs: BTreeMap<ValueId, AddrZeroEqLowering>,
    pub switch_zero_eqs: BTreeMap<ValueId, (PtrToIntSource, bool)>,
    pub align_masked_values: BTreeMap<ValueId, u32>,
    /// Branch-guarded tagged-pointer `PtrToInt` roots/aliases deferred past a `Switch` on
    /// `(v & mask) ==/!= C` (`mask in {1, 3, 7, 15}`): `mask` lowers to `__rt.ptr_align_mask` via
    /// `rvalue::binary` and non-mask uses inside the single dominated arm emit `__rt.addr`.
    pub sunk_addrs: BTreeMap<ValueId, (PtrToIntSource, bool)>,
}

impl PtrToIntAnalysis {
    /// Whether `value` is a deferred `PtrToInt` root or skipped alias that needs no `let` binding.
    pub(in super::super::super) fn is_skipped_decl(&self, value: ValueId) -> bool {
        matches!(self.roots.get(&value), Some(PtrToIntRootPlan::Deferred(_)))
            || self.skipped_aliases.contains(&value)
    }
}

pub(in super::super) fn is_32_num_int(table: &TypeTable, ty: TypeId) -> Option<bool> {
    if table.int_repr(ty) != IntRepr::Number {
        return None;
    }
    match table.int_info(ty) {
        Some((signed, 32)) => Some(signed),
        _ => None,
    }
}

fn ptr_to_int_source(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op: &Op,
    byte_views: &BTreeMap<ValueId, super::super::super::ByteView>,
    carried_pairs: &BTreeMap<ValueId, super::super::super::rvalue::CarriedPair>,
) -> Option<(ValueId, PtrToIntSource)> {
    let result = op.result?;
    if carried_pairs.contains_key(&result) || byte_views.contains_key(&result) {
        return None;
    }
    let result_ty = func.values[result].ty;
    is_32_num_int(table, result_ty)?;
    match &op.kind {
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v,
            from,
            to,
        } => {
            is_32_num_int(table, *to)?;
            if byte_views.contains_key(v) {
                return None;
            }
            let (stride, align) = match value::pointee_of(table, *from) {
                Some(pointee) => (
                    ptr_addr_stride(table, pointee),
                    ptr_addr_align(table, pointee),
                ),
                None if matches!(value::kind(table, *from), Some(TypeKind::FnPtr { .. })) => (1, 1),
                None => return None,
            };
            Some((
                result,
                PtrToIntSource {
                    ptr: *v,
                    stride,
                    align,
                },
            ))
        }
        OpKind::Cast {
            kind: CastKind::Transmute,
            v,
            from,
            to,
        } => {
            is_32_num_int(table, *to)?;
            thin_transmute_ptr_source(table, *v, *from, byte_views).map(|src| (result, src))
        }
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 1
                && matches!(
                    interns.str(*name),
                    Some("transmute" | "transmute_unchecked")
                ) =>
        {
            let v = args[0];
            let from = func.values[v].ty;
            thin_transmute_ptr_source(table, v, from, byte_views).map(|src| (result, src))
        }
        _ => None,
    }
}

fn thin_transmute_ptr_source(
    table: &TypeTable,
    v: ValueId,
    from: TypeId,
    byte_views: &BTreeMap<ValueId, super::super::super::ByteView>,
) -> Option<PtrToIntSource> {
    if byte_views.contains_key(&v) {
        return None;
    }
    let peeled_from = table.peeled(from);
    if matches!(
        value::kind(table, peeled_from),
        Some(TypeKind::FnPtr { .. })
    ) {
        return Some(PtrToIntSource {
            ptr: v,
            stride: 1,
            align: 1,
        });
    }
    let pointee = value::pointee_of(table, from)?;
    let peeled_pointee = table.peeled(pointee);
    let thin = table
        .get(peeled_pointee)
        .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)));
    if !thin {
        return None;
    }
    // Only admit references when `unsize::ref_value_to_raw` is a pure identity (never boxes via
    // `__rt.box` or wraps via `__rt.tail_raw`), so deferring cannot change box identity.
    let raw_or_identity_ref = value::is_raw(table, from)
        || (table.unsized_tail(pointee).is_none()
            && (!value::is_slot_pointee(table, pointee) || !table.is_indirect(pointee)));
    if !raw_or_identity_ref {
        return None;
    }
    Some(PtrToIntSource {
        ptr: v,
        stride: ptr_addr_stride(table, pointee),
        align: ptr_addr_align(table, pointee),
    })
}

pub(in super::super) fn is_non_mutating_between(op: &Op, interns: &Interns) -> bool {
    match &op.kind {
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => true,
        OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(|n| {
            matches!(
                n,
                "transmute"
                    | "transmute_unchecked"
                    | "ptr_metadata"
                    | "offset"
                    | "arith_offset"
                    | "aggregate_raw_ptr"
                    | "slice_get_unchecked"
                    | "read_via_copy"
                    | "wrapping_add"
                    | "wrapping_sub"
                    | "wrapping_mul"
                    | "unchecked_add"
                    | "unchecked_sub"
                    | "unchecked_mul"
                    | "unchecked_div"
                    | "exact_div"
                    | "unchecked_rem"
                    | "unchecked_shl"
                    | "unchecked_shr"
                    | "saturating_add"
                    | "saturating_sub"
                    | "disjoint_bitor"
                    | "rotate_left"
                    | "rotate_right"
                    | "ctlz"
                    | "ctlz_nonzero"
                    | "cttz"
                    | "cttz_nonzero"
                    | "ctpop"
                    | "bswap"
                    | "bitreverse"
            )
        }),
        kind => crate::lower::fuse::op_purity(kind) != crate::lower::fuse::Purity::Effect,
    }
}

pub(in super::super) fn has_intervening_effect(
    func: &Func,
    interns: &Interns,
    block: RBlockId,
    start_idx: usize,
    end_idx: usize,
) -> bool {
    let blk = &func.blocks[block];
    for idx in (start_idx + 1)..end_idx {
        if let Some(op) = blk.op(idx) {
            if !is_non_mutating_between(op, interns) {
                return true;
            }
        }
    }
    false
}

pub(in super::super) fn const_scalar_u32(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    mut v: ValueId,
) -> Option<u32> {
    for _ in 0..8 {
        let (bi, oi) = defs.get(v).copied().flatten()?;
        let op = func.blocks[RBlockId(bi)].op(oi as usize)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                let ty = func.values[v].ty;
                if table.int_repr(ty) != IntRepr::Number {
                    return None;
                }
                let (_, width) = table.int_info(ty)?;
                if width > 32 {
                    return None;
                }
                let val = if width < 32 {
                    (*bits as u32) & ((1u32 << width) - 1)
                } else {
                    *bits as u32
                };
                return Some(val);
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

fn round_align_mask(mask: u32) -> u32 {
    if mask <= 1 {
        1
    } else if mask <= 3 {
        3
    } else if mask <= 7 {
        7
    } else {
        15
    }
}

fn is_zero_eq_const_eligible(c_u32: u32) -> bool {
    c_u32 == 0 || (c_u32 & 15) != 0 || (16..4096).contains(&c_u32) || c_u32 >= UNMINTABLE_HIGH_ADDR
}

fn match_sub_32_op(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op: &Op,
) -> Option<(ValueId, ValueId, ValueId, bool)> {
    let res = op.result?;
    let signed = is_32_num_int(table, func.values[res].ty)?;
    match &op.kind {
        OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ty,
        } => {
            is_32_num_int(table, *ty)?;
            Some((res, *l, *r, signed))
        }
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 2
                && matches!(interns.str(*name), Some("wrapping_sub" | "unchecked_sub")) =>
        {
            is_32_num_int(table, func.values[args[0]].ty)?;
            is_32_num_int(table, func.values[args[1]].ty)?;
            Some((res, args[0], args[1], signed))
        }
        _ => None,
    }
}

pub(super) struct PtrToIntCx<'a> {
    pub(super) func: &'a Func,
    pub(super) plan: &'a super::super::super::Plan,
    pub(super) table: &'a TypeTable,
    pub(super) interns: &'a Interns,
    pub(super) defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    pub(super) op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    pub(super) term_uses: IndexVec<ValueId, Vec<RBlockId>>,
}

impl PtrToIntCx<'_> {
    pub(super) fn has_effect_after_inline_def(
        &self,
        block: RBlockId,
        def_idx: usize,
        val: ValueId,
    ) -> bool {
        for &(ub, ui) in &self.op_uses[val] {
            if ub != block
                || ui <= def_idx
                || has_intervening_effect(self.func, self.interns, block, def_idx, ui)
            {
                return true;
            }
        }
        let op_count = self.func.blocks[block].plain_ops.len()
            + usize::from(matches!(self.func.blocks[block].term, RTerm::Invoke { .. }));
        for &tb in &self.term_uses[val] {
            if tb != block
                || has_intervening_effect(self.func, self.interns, block, def_idx, op_count)
            {
                return true;
            }
        }
        false
    }

    pub(super) fn const_u32(&self, v: ValueId) -> Option<u32> {
        const_scalar_u32(self.func, self.table, self.defs, v)
    }

    pub(super) fn const_bool(&self, mut v: ValueId) -> Option<bool> {
        for _ in 0..8 {
            let (bi, oi) = self.defs.get(v).copied().flatten()?;
            let op = self.func.blocks[RBlockId(bi)].op(oi as usize)?;
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. })
                    if value::is_bool(self.table, self.func.values[v].ty) =>
                {
                    return Some(*bits != 0);
                }
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                _ => return None,
            }
        }
        None
    }

    /// If `op` at `(ub, ui)` is a pure same-block 32-bit `Copy`/`Move`/`IntToInt` alias of `cur`
    /// with no intervening effect since `(root_blk, root_idx)`, returns `Ok(Some(res))`. Returns
    /// `Ok(None)` if `op` is a non-alias op (caller should inspect as leaf), or `Err(())` if an
    /// alias op fails the same-block/no-effect/32-bit check.
    pub(super) fn try_same_block_32_alias(
        &self,
        op: &Op,
        cur: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        ub: RBlockId,
        ui: usize,
    ) -> Result<Option<ValueId>, ()> {
        let is_alias = match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if *src == cur => true,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                to,
                ..
            } if *src == cur => is_32_num_int(self.table, *to).is_some(),
            _ => return Ok(None),
        };
        if !is_alias
            || ub != root_blk
            || ui <= root_idx
            || has_intervening_effect(self.func, self.interns, root_blk, root_idx, ui)
        {
            return Err(());
        }
        let res = op.result.ok_or(())?;
        is_32_num_int(self.table, self.func.values[res].ty).ok_or(())?;
        Ok(Some(res))
    }

    fn classify_align_mask_only(&self, root_v: ValueId) -> Option<(u32, Vec<ValueId>)> {
        let mut visited: BTreeMap<ValueId, bool> = BTreeMap::from([(root_v, false)]);
        let mut queue: VecDeque<(ValueId, bool)> = VecDeque::from([(root_v, false)]);
        let mut direct_aliases = vec![root_v];
        let mut union_mask = 0u32;
        let mut saw_mask_use = false;

        while let Some((cur, transformed)) = queue.pop_front() {
            if !self.term_uses[cur].is_empty() {
                return None;
            }
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        let res = op.result?;
                        if visited.insert(res, transformed).is_none() {
                            if !transformed {
                                direct_aliases.push(res);
                            }
                            queue.push_back((res, transformed));
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: src,
                        to,
                        ..
                    } if *src == cur && self.table.int_repr(*to) == IntRepr::Number => {
                        let res = op.result?;
                        let next_t = match self.table.int_info(*to) {
                            Some((_, 32)) => transformed,
                            Some((false, 8 | 16)) => true,
                            _ => return None,
                        };
                        if visited.insert(res, next_t).is_none() {
                            if !next_t {
                                direct_aliases.push(res);
                            }
                            queue.push_back((res, next_t));
                        }
                    }
                    OpKind::Unary {
                        op: UnaryOp::Neg | UnaryOp::Not,
                        v: src,
                        ty,
                    } if *src == cur && is_32_num_int(self.table, *ty).is_some() => {
                        let res = op.result?;
                        if visited.insert(res, true).is_none() {
                            queue.push_back((res, true));
                        }
                    }
                    OpKind::Binary {
                        op:
                            BinaryOp::Add
                            | BinaryOp::AddUnchecked
                            | BinaryOp::Sub
                            | BinaryOp::SubUnchecked,
                        ty,
                        ..
                    } if is_32_num_int(self.table, *ty).is_some() => {
                        let res = op.result?;
                        if visited.insert(res, true).is_none() {
                            queue.push_back((res, true));
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 2
                            && matches!(
                                self.interns.str(*name),
                                Some(
                                    "wrapping_add"
                                        | "unchecked_add"
                                        | "wrapping_sub"
                                        | "unchecked_sub"
                                )
                            )
                            && op.result.is_some_and(|r| {
                                is_32_num_int(self.table, self.func.values[r].ty).is_some()
                            }) =>
                    {
                        let res = op.result?;
                        if visited.insert(res, true).is_none() {
                            queue.push_back((res, true));
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::BitAnd,
                        l,
                        r,
                        ..
                    } if (*l == cur) ^ (*r == cur) => {
                        let res = op.result?;
                        let res_ty = self.func.values[res].ty;
                        if self.table.int_repr(res_ty) != IntRepr::Number
                            || !self.table.int_info(res_ty).is_some_and(|(_, b)| b <= 32)
                        {
                            return None;
                        }
                        let other = if *l == cur { *r } else { *l };
                        let m = self.const_u32(other)?;
                        if (m & !15) != 0 {
                            return None;
                        }
                        union_mask |= m;
                        saw_mask_use = true;
                    }
                    OpKind::Binary {
                        op: BinaryOp::Rem,
                        l,
                        r,
                        ..
                    } if *l == cur && *r != cur => {
                        let res = op.result?;
                        let res_ty = self.func.values[res].ty;
                        if self.table.int_repr(res_ty) != IntRepr::Number
                            || !self
                                .table
                                .int_info(res_ty)
                                .is_some_and(|(signed, b)| !signed && b <= 32)
                        {
                            return None;
                        }
                        let c = self.const_u32(*r)?;
                        if !matches!(c, 2 | 4 | 8 | 16) {
                            return None;
                        }
                        union_mask |= c - 1;
                        saw_mask_use = true;
                    }
                    _ => return None,
                }
            }
        }

        (saw_mask_use && union_mask > 0).then(|| (round_align_mask(union_mask), direct_aliases))
    }

    fn classify_zero_eq_only(
        &self,
        root_v: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        source: PtrToIntSource,
    ) -> Option<ZeroEqPlan> {
        let mut visited: BTreeSet<ValueId> = BTreeSet::from([root_v]);
        let mut queue: VecDeque<ValueId> = VecDeque::from([root_v]);
        let mut aliases: Vec<ValueId> = Vec::new();
        let mut cmps: Vec<(ValueId, AddrZeroEqLowering)> = Vec::new();
        let mut switches: Vec<(ValueId, bool)> = Vec::new();
        let op_count = self.func.blocks[root_blk].plain_ops.len()
            + usize::from(matches!(
                self.func.blocks[root_blk].term,
                RTerm::Invoke { .. }
            ));

        while let Some(cur) = queue.pop_front() {
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if let Some(res) = self
                    .try_same_block_32_alias(op, cur, root_blk, root_idx, ub, ui)
                    .ok()?
                {
                    if visited.insert(res) {
                        aliases.push(res);
                        queue.push_back(res);
                    }
                    continue;
                }
                let OpKind::Binary {
                    op: bin @ (BinaryOp::Eq | BinaryOp::Ne),
                    l,
                    r,
                    ..
                } = &op.kind
                else {
                    return None;
                };
                if ub != root_blk
                    || ui <= root_idx
                    || has_intervening_effect(self.func, self.interns, root_blk, root_idx, ui)
                    || !((*l == cur) ^ (*r == cur))
                {
                    return None;
                }
                let other = if *l == cur { *r } else { *l };
                let cmp_signed = is_32_num_int(self.table, self.func.values[cur].ty)?;
                let c_u32 = self.const_u32(other)?;
                if !is_zero_eq_const_eligible(c_u32) {
                    return None;
                }
                let cmp_res = op.result?;
                let eager_temp = self.plan.inline.contains(&cmp_res)
                    && self.has_effect_after_inline_def(ub, ui, cmp_res);
                cmps.push((
                    cmp_res,
                    AddrZeroEqLowering {
                        ptr: source.ptr,
                        stride: source.stride,
                        cmp_signed,
                        const_u32: c_u32,
                        negated: *bin == BinaryOp::Ne,
                        eager_temp,
                    },
                ));
            }
            for &tb in &self.term_uses[cur] {
                if tb != root_blk
                    || has_intervening_effect(self.func, self.interns, root_blk, root_idx, op_count)
                {
                    return None;
                }
                let RTerm::Switch {
                    scrut,
                    scrut_ty,
                    cases,
                    default,
                } = &self.func.blocks[tb].term
                else {
                    return None;
                };
                if *scrut != cur
                    || cases.len() != 1
                    || cases[0].target.args.contains(&cur)
                    || default.args.contains(&cur)
                {
                    return None;
                }
                let scrut_signed = is_32_num_int(self.table, *scrut_ty)?;
                let c_u32 =
                    crate::lower::plan::decode(self.table, *scrut_ty, cases[0].value) as u32;
                if !is_zero_eq_const_eligible(c_u32)
                    || (c_u32 != 0 && self.plan.inline.contains(&source.ptr))
                {
                    return None;
                }
                switches.push((cur, scrut_signed));
            }
        }

        let total = cmps.len() + switches.len();
        if total == 0 || (total > 1 && self.plan.inline.contains(&source.ptr)) {
            return None;
        }
        Some(ZeroEqPlan {
            aliases,
            cmps,
            switches,
        })
    }

    fn classify_sub_only(
        &self,
        root_v: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        source: PtrToIntSource,
    ) -> Option<SubOnlyPlan> {
        let mut visited: BTreeSet<ValueId> = BTreeSet::from([root_v]);
        let mut queue: VecDeque<ValueId> = VecDeque::from([root_v]);
        let mut aliases: Vec<ValueId> = Vec::new();
        let mut subs: Vec<(ValueId, RBlockId, usize)> = Vec::new();
        let mut operand_reads = 0usize;

        while let Some(cur) = queue.pop_front() {
            if !self.term_uses[cur].is_empty() {
                return None;
            }
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if let Some(res) = self
                    .try_same_block_32_alias(op, cur, root_blk, root_idx, ub, ui)
                    .ok()?
                {
                    if visited.insert(res) {
                        aliases.push(res);
                        queue.push_back(res);
                    }
                    continue;
                }
                let (sub_res, l, r, _) = match_sub_32_op(self.func, self.table, self.interns, op)?;
                if ub != root_blk
                    || ui <= root_idx
                    || has_intervening_effect(self.func, self.interns, root_blk, root_idx, ui)
                {
                    return None;
                }
                operand_reads += usize::from(l == cur) + usize::from(r == cur);
                if !subs.iter().any(|&(sr, _, _)| sr == sub_res) {
                    subs.push((sub_res, ub, ui));
                }
            }
        }

        if subs.is_empty() || (operand_reads > 1 && self.plan.inline.contains(&source.ptr)) {
            return None;
        }
        Some(SubOnlyPlan { aliases, subs })
    }
}

struct ZeroEqPlan {
    aliases: Vec<ValueId>,
    cmps: Vec<(ValueId, AddrZeroEqLowering)>,
    switches: Vec<(ValueId, bool)>,
}

struct SubOnlyPlan {
    aliases: Vec<ValueId>,
    subs: Vec<(ValueId, RBlockId, usize)>,
}

type PtrToIntCandidate = (ValueId, RBlockId, usize, PtrToIntSource, bool);

fn apply_sub_diff_pass(
    cx: &PtrToIntCx<'_>,
    candidates: &[PtrToIntCandidate],
    out: &mut PtrToIntAnalysis,
) {
    struct SubRootCand {
        source: PtrToIntSource,
        aliases: Vec<ValueId>,
        subs: Vec<(ValueId, RBlockId, usize)>,
    }
    let mut sub_roots: BTreeMap<ValueId, SubRootCand> = BTreeMap::new();
    let mut alias_to_root: BTreeMap<ValueId, ValueId> = BTreeMap::new();

    for &(root_v, root_blk, root_idx, source, _) in candidates {
        if out.roots.contains_key(&root_v) {
            continue;
        }
        if let Some(SubOnlyPlan { aliases, subs }) =
            cx.classify_sub_only(root_v, root_blk, root_idx, source)
        {
            alias_to_root.insert(root_v, root_v);
            for &a in &aliases {
                alias_to_root.insert(a, root_v);
            }
            sub_roots.insert(
                root_v,
                SubRootCand {
                    source,
                    aliases,
                    subs,
                },
            );
        }
    }

    // Fixpoint prune: every `Sub` fed by a deferred root must pair with a live same-stride root.
    loop {
        let drop_roots: Vec<ValueId> = sub_roots
            .iter()
            .filter_map(|(&root_v, cand)| {
                let all_valid = cand.subs.iter().all(|&(_, sb, si)| {
                    let Some(op) = cx.func.blocks[sb].op(si) else {
                        return false;
                    };
                    let Some((_, l, r, _)) = match_sub_32_op(cx.func, cx.table, cx.interns, op)
                    else {
                        return false;
                    };
                    let (Some(&rl), Some(&rr)) = (alias_to_root.get(&l), alias_to_root.get(&r))
                    else {
                        return false;
                    };
                    let (Some(cl), Some(cr)) = (sub_roots.get(&rl), sub_roots.get(&rr)) else {
                        return false;
                    };
                    cl.source.stride == cr.source.stride && cl.source.stride >= 1
                });
                (!all_valid).then_some(root_v)
            })
            .collect();
        if drop_roots.is_empty() {
            break;
        }
        for root_v in drop_roots {
            if let Some(removed) = sub_roots.remove(&root_v) {
                alias_to_root.remove(&root_v);
                for a in removed.aliases {
                    alias_to_root.remove(&a);
                }
            }
        }
    }

    for (&root_v, cand) in &sub_roots {
        out.roots
            .insert(root_v, PtrToIntRootPlan::Deferred(cand.source));
        out.skipped_aliases.extend(&cand.aliases);
        for &(sub_res, sb, si) in &cand.subs {
            if out.addr_diffs.contains_key(&sub_res) {
                continue;
            }
            let op = cx.func.blocks[sb].op(si).expect("validated sub op");
            let (_, l, r, signed) =
                match_sub_32_op(cx.func, cx.table, cx.interns, op).expect("validated sub op");
            let sl = sub_roots[&alias_to_root[&l]].source;
            let sr = sub_roots[&alias_to_root[&r]].source;
            let eager_temp = cx.plan.inline.contains(&sub_res)
                && cx.has_effect_after_inline_def(sb, si, sub_res);
            out.addr_diffs.insert(
                sub_res,
                AddrDiffLowering {
                    lhs_ptr: sl.ptr,
                    rhs_ptr: sr.ptr,
                    stride: sl.stride,
                    signed,
                    eager_temp,
                },
            );
        }
    }
}

fn apply_branch_guarded_passes(
    cx: &PtrToIntCx<'_>,
    candidates: &[PtrToIntCandidate],
    byte_views_plan: crate::analysis::byte_views::ByteViewPlan,
    out: &mut PtrToIntAnalysis,
) {
    // Pass 4a & 4b: Branch-guarded tagged-pointer lowering.
    // - Pass 4a (`OddTagOnly`): when `!byte_views_plan.raw_byte_derefs()` and `stride`/`align` are
    //   even (`>= 2`), odd-only uses dominated by `(v & 1) === 1` lower in place to
    //   `typeof p === "number" ? (p >>> 0) : 0`, eliminating `__rt.addr` completely.
    // - Pass 4b (`sunk_addrs`): general branch-guarded sinking for wider masks / raw byte derefs.
    let has_remaining = candidates
        .iter()
        .any(|&(root_v, _, _, _, _)| !out.roots.contains_key(&root_v));
    if !has_remaining || cx.func.blocks.len() <= 1 {
        return;
    }

    let doms = Dominators::of(cx.func);
    let mut preds: IndexVec<RBlockId, Vec<RBlockId>> =
        IndexVec::from_fn(cx.func.blocks.len(), |_| Vec::new());
    for (bi, block) in cx.func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for (target, _) in block.term.edges() {
            let list = &mut preds[target];
            if !list.contains(&bi) {
                list.push(bi);
            }
        }
    }
    if !byte_views_plan.raw_byte_derefs() {
        for &(root_v, root_blk, root_idx, source, is_intrinsic) in candidates {
            if out.roots.contains_key(&root_v) {
                continue;
            }
            if let Some(signed) =
                cx.classify_odd_tag_only(root_v, root_blk, root_idx, source, &doms, &preds)
            {
                let eager_temp = is_intrinsic
                    && cx.plan.inline.contains(&root_v)
                    && cx.has_effect_after_inline_def(root_blk, root_idx, root_v);
                out.roots.insert(
                    root_v,
                    PtrToIntRootPlan::OddTagOnly {
                        source,
                        signed,
                        eager_temp,
                    },
                );
            }
        }
    }
    for &(root_v, root_blk, root_idx, source, _) in candidates {
        if out.roots.contains_key(&root_v) {
            continue;
        }
        if let Some(sink) =
            cx.classify_branch_guarded_sink(root_v, root_blk, root_idx, source, &doms, &preds)
        {
            out.roots.insert(root_v, PtrToIntRootPlan::Deferred(source));
            out.sunk_addrs.insert(root_v, (source, sink.root_signed));
            for (alias_v, alias_signed) in sink.aliases {
                out.skipped_aliases.insert(alias_v);
                out.sunk_addrs.insert(alias_v, (source, alias_signed));
            }
        }
    }
}

/// Shared per-function SSA inputs for [`analyze_ptr_to_int`].
pub(in super::super::super) struct PtrToIntInputs<'a> {
    pub(in super::super::super) func: &'a Func,
    pub(in super::super::super) plan: &'a super::super::super::Plan,
    pub(in super::super::super) table: &'a TypeTable,
    pub(in super::super::super) interns: &'a Interns,
    pub(in super::super::super) defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    pub(in super::super::super) byte_views: &'a BTreeMap<ValueId, super::super::super::ByteView>,
    pub(in super::super::super) carried_pairs:
        &'a BTreeMap<ValueId, super::super::super::rvalue::CarriedPair>,
    pub(in super::super::super) byte_views_plan: crate::analysis::byte_views::ByteViewPlan,
}

/// Analyzes typed SSA `PtrToInt` producers and their consumers to lower:
/// 1. Alignment-mask-only addresses (`& mask <= 15` / unsigned `% 2|4|8|16`) directly via
///    `__rt.ptr_align_mask(ptr, stride, union_mask)`;
/// 2. Null / non-16-aligned / `< 4096` constant equality-only addresses directly via
///    `simplify_addr_zero_eq` (`__rt.ptr_is_null` / guarded `ptr_align_mask`);
/// 3. Same-stride address differences (`Sub` / `wrapping_sub` / `unchecked_sub`) directly via
///    `__rt.addr_diff(p1, p2[, stride])`.
pub(in super::super::super) fn analyze_ptr_to_int(inputs: &PtrToIntInputs<'_>) -> PtrToIntAnalysis {
    let PtrToIntInputs {
        func,
        plan,
        table,
        interns,
        defs,
        byte_views,
        carried_pairs,
        byte_views_plan,
    } = *inputs;
    let mut candidates: Vec<PtrToIntCandidate> = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            if let Some((res, source)) =
                ptr_to_int_source(func, table, interns, op, byte_views, carried_pairs)
            {
                candidates.push((
                    res,
                    bi,
                    oi,
                    source,
                    matches!(op.kind, OpKind::Intrinsic { .. }),
                ));
            }
        }
    }
    if candidates.is_empty() {
        return PtrToIntAnalysis::default();
    }

    let mut op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_fn(func.values.len(), |_| Vec::new());
    let mut term_uses: IndexVec<ValueId, Vec<RBlockId>> =
        IndexVec::from_fn(func.values.len(), |_| Vec::new());
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                let list = &mut op_uses[v];
                if list.last().copied() != Some((bi, oi)) {
                    list.push((bi, oi));
                }
            });
        }
        block.term.for_each_use(|v| {
            let list = &mut term_uses[v];
            if list.last().copied() != Some(bi) {
                list.push(bi);
            }
        });
    }

    let cx = PtrToIntCx {
        func,
        plan,
        table,
        interns,
        defs,
        op_uses,
        term_uses,
    };
    let mut out = PtrToIntAnalysis::default();

    // Pass 1: Alignment-mask-only roots (emitted in place at def(root) -> safe across blocks/calls).
    for &(root_v, root_blk, root_idx, source, is_intrinsic) in &candidates {
        if let Some((mask, direct_aliases)) = cx.classify_align_mask_only(root_v) {
            let eager_temp = is_intrinsic
                && plan.inline.contains(&root_v)
                && cx.has_effect_after_inline_def(root_blk, root_idx, root_v);
            out.roots.insert(
                root_v,
                PtrToIntRootPlan::AlignMask {
                    source,
                    mask,
                    eager_temp,
                },
            );
            for alias in direct_aliases {
                out.align_masked_values.insert(alias, mask);
            }
        }
    }

    // Pass 2: Null / non-16-aligned / `< 4096` constant equality-only roots.
    for &(root_v, root_blk, root_idx, source, _) in &candidates {
        if out.roots.contains_key(&root_v) {
            continue;
        }
        if let Some(plan_eq) = cx.classify_zero_eq_only(root_v, root_blk, root_idx, source) {
            out.roots.insert(root_v, PtrToIntRootPlan::Deferred(source));
            out.skipped_aliases.extend(plan_eq.aliases);
            out.addr_zero_eqs.extend(plan_eq.cmps);
            for (scrut_v, scrut_signed) in plan_eq.switches {
                out.switch_zero_eqs.insert(scrut_v, (source, scrut_signed));
            }
        }
    }

    // Pass 3: Same-stride `addr_diff` pairs (`Sub` / `SubUnchecked` / `wrapping_sub` / `unchecked_sub`).
    apply_sub_diff_pass(&cx, &candidates, &mut out);

    // Pass 4a & 4b: Odd-tag-only and branch-guarded sinking.
    apply_branch_guarded_passes(&cx, &candidates, byte_views_plan, &mut out);

    out
}
