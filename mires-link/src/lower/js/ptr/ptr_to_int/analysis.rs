//! Typed SSA `PtrToInt` classification (alignment-mask, zero-eq, same-stride diff) and plan
//! construction.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{Dominators, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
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

/// Resolution of a deferred `PtrToInt` equality comparison against a constant.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super::super) enum ZeroEqOutcome {
    /// Emit a runtime comparison (`__rt.ptr_is_null` / `simplify_addr_zero_eq`).
    Compare { negated: bool },
    /// Provably non-null pointer compared against `0` whose expression can be omitted without
    /// dropping side effects: fold directly to a boolean constant (`false` for `== 0`, `true` for
    /// `!= 0`) without emitting `__rt.ptr_is_null` or allocating a `{ $b, $o }` carrier.
    FoldConst(bool),
}

/// Direct `simplify_addr_zero_eq` lowering for a 32-bit `Eq` / `Ne` comparison of a deferred
/// `PtrToInt` value against `0`, a non-16-aligned constant, or a 16-aligned constant `< 4096`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super::super) struct AddrZeroEqLowering {
    pub ptr: ValueId,
    pub stride: u64,
    pub cmp_signed: bool,
    pub const_u32: u32,
    pub eager_temp: bool,
    pub outcome: ZeroEqOutcome,
}

impl AddrZeroEqLowering {
    /// Returns `Some(val)` when the comparison folds directly to a constant boolean.
    pub(in super::super::super) const fn folded_const(self) -> Option<bool> {
        match self.outcome {
            ZeroEqOutcome::FoldConst(val) => Some(val),
            ZeroEqOutcome::Compare { .. } => None,
        }
    }

    /// Whether the runtime comparison is negated (`!=`).
    pub(in super::super::super) const fn is_negated(self) -> bool {
        match self.outcome {
            ZeroEqOutcome::Compare { negated } | ZeroEqOutcome::FoldConst(negated) => negated,
        }
    }
}

/// Precomputed per-function typed SSA `PtrToInt` lowering plan.
#[derive(Default)]
pub(in super::super::super) struct PtrToIntAnalysis {
    pub roots: BTreeMap<ValueId, PtrToIntRootPlan>,
    pub skipped_aliases: BTreeSet<ValueId>,
    pub addr_diffs: BTreeMap<ValueId, AddrDiffLowering>,
    pub addr_zero_eqs: BTreeMap<ValueId, AddrZeroEqLowering>,
    /// `(source, scrut_signed, fold_non_null_zero)` for deferred `Switch` scrutinees.
    pub switch_zero_eqs: BTreeMap<ValueId, (PtrToIntSource, bool, bool)>,
    pub align_masked_values: BTreeMap<ValueId, u32>,
    /// Branch-guarded tagged-pointer `PtrToInt` roots/aliases deferred past a `Switch` on
    /// `(v & mask) ==/!= C` (`mask in {1, 3, 7, 15}`): `mask` lowers to `__rt.ptr_align_mask` via
    /// `rvalue::binary` and non-mask uses inside the single dominated arm emit `__rt.addr`.
    pub sunk_addrs: BTreeMap<ValueId, (PtrToIntSource, bool)>,
    /// `FnPtr` `PtrToInt` roots (non-intrinsic `Cast(PointerExposeProvenance | Transmute)`)
    /// whose ONLY consumers are `Eq`/`Ne` comparisons against another `FnPtr` root in this set.
    pub fn_ptr_eq_roots: BTreeSet<ValueId>,
    /// Source pointer values (`source.ptr`) whose EVERY `PointerExposeProvenance`/`Transmute` cast
    /// in this function belongs to `fn_ptr_eq_roots`. Lowered directly to the underlying JS
    /// function expression so `addr(fn_a) == addr(fn_b)` folds to `fn_a === fn_b` without
    /// emitting `__rt.addr`.
    pub fn_ptr_eq_srcs: BTreeSet<ValueId>,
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

/// Returns `true` when `path` rooted at `root` projects strictly from a live non-null Rust local
/// or reference (`&T` / `&mut T`), failing closed on any `Proj::Deref` through a `RawPointer` or
/// any `Proj::Subslice`.
fn view_path_is_provably_non_null(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
) -> bool {
    let Some(mut cur_ty) = func.root_ty(root) else {
        return false;
    };
    for proj in path {
        match proj {
            Proj::Deref => {
                if !matches!(
                    value::kind(table, table.peeled(cur_ty)),
                    Some(TypeKind::Reference { .. })
                ) {
                    return false;
                }
                let Some(pt) = value::pointee_of(table, cur_ty) else {
                    return false;
                };
                cur_ty = pt;
            }
            Proj::Field { ty, .. } => {
                cur_ty = *ty;
            }
            Proj::Downcast { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let peeled = table.peeled(cur_ty);
                cur_ty = match value::kind(table, peeled) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return false,
                };
            }
            Proj::Subslice { .. } => return false,
        }
    }
    true
}

/// Returns `true` when SSA pointer `v` is provably non-null (never address `0`), strictly failing
/// closed on raw-pointer derefs, pointer arithmetic, unknown calls, and potentially-null values.
fn is_provably_non_null_ptr(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    mut v: ValueId,
) -> bool {
    for _ in 0..8 {
        if let Some(ty) = func.ty(v) {
            if matches!(
                value::kind(table, table.peeled(ty)),
                Some(TypeKind::Reference { .. })
            ) {
                return true;
            }
        }
        let Some((bi, oi)) = defs.get(v).copied().flatten() else {
            return false;
        };
        let Some(op) = func.blocks[RBlockId(bi)].op(oi as usize) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                v: src,
                from,
                to,
            } => {
                if value::pointee_of(table, *from).is_none()
                    || value::pointee_of(table, *to).is_none()
                {
                    return false;
                }
                v = *src;
            }
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: src,
                from,
                to,
            } => {
                let (Some(fp), Some(tp)) = (
                    value::pointee_of(table, *from),
                    value::pointee_of(table, *to),
                ) else {
                    return false;
                };
                let thin_from = table
                    .get(table.peeled(fp))
                    .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)));
                let thin_to = table
                    .get(table.peeled(tp))
                    .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)));
                if !thin_from || !thin_to {
                    return false;
                }
                v = *src;
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                let src = args[0];
                let (Some(from), Some(to)) = (func.ty(src), func.ty(v)) else {
                    return false;
                };
                let (Some(fp), Some(tp)) =
                    (value::pointee_of(table, from), value::pointee_of(table, to))
                else {
                    return false;
                };
                let thin_from = table
                    .get(table.peeled(fp))
                    .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)));
                let thin_to = table
                    .get(table.peeled(tp))
                    .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)));
                if !thin_from || !thin_to {
                    return false;
                }
                v = src;
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                return view_path_is_provably_non_null(func, table, *root, path);
            }
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                return (*bits as u32) != 0;
            }
            _ => return false,
        }
    }
    false
}

/// Returns `true` when skipping `cx.expr_of(v)` drops no observable side effects: either `v` is
/// non-inlined (its defining statement already ran) or its entire inline expression tree is pure
/// and contains no dynamic index projections.
fn is_pure_to_elide_ptr_eval(
    func: &Func,
    plan: &super::super::super::Plan,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    root_v: ValueId,
) -> bool {
    let mut stack = vec![(root_v, 0u8)];
    while let Some((v, depth)) = stack.pop() {
        if !plan.inline.contains(&v) {
            continue;
        }
        if depth >= 8 {
            return false;
        }
        let Some((bi, oi)) = defs.get(v).copied().flatten() else {
            return false;
        };
        let Some(op) = func.blocks[RBlockId(bi)].op(oi as usize) else {
            return false;
        };
        match &op.kind {
            OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                if path.iter().any(|p| matches!(p, Proj::Index(_))) {
                    return false;
                }
            }
            kind if crate::lower::fuse::op_purity(kind) != crate::lower::fuse::Purity::Effect => {}
            _ => return false,
        }
        let mut ok = true;
        op.kind.for_each_use(|u| {
            if stack.len() >= 32 {
                ok = false;
            } else {
                stack.push((u, depth + 1));
            }
        });
        if !ok {
            return false;
        }
    }
    true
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
        let mut switches: Vec<(ValueId, bool, bool)> = Vec::new();
        let ptr_non_null_elidable =
            is_provably_non_null_ptr(self.func, self.table, self.interns, self.defs, source.ptr)
                && is_pure_to_elide_ptr_eval(self.func, self.plan, self.defs, source.ptr);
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
                let negated = *bin == BinaryOp::Ne;
                let outcome = if c_u32 == 0 && ptr_non_null_elidable {
                    ZeroEqOutcome::FoldConst(negated)
                } else {
                    ZeroEqOutcome::Compare { negated }
                };
                cmps.push((
                    cmp_res,
                    AddrZeroEqLowering {
                        ptr: source.ptr,
                        stride: source.stride,
                        cmp_signed,
                        const_u32: c_u32,
                        eager_temp,
                        outcome,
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
                switches.push((cur, scrut_signed, c_u32 == 0 && ptr_non_null_elidable));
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
    switches: Vec<(ValueId, bool, bool)>,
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
            for (scrut_v, scrut_signed, fold_non_null_zero) in plan_eq.switches {
                out.switch_zero_eqs
                    .insert(scrut_v, (source, scrut_signed, fold_non_null_zero));
            }
        }
    }

    // Pass 2b: `FnPtr` pair equality folding (`addr(fn_a) ==/!= addr(fn_b)` -> `fn_a ===/!== fn_b`).
    apply_fn_ptr_eq_pass(&cx, &candidates, &mut out);

    // Pass 3: Same-stride `addr_diff` pairs (`Sub` / `SubUnchecked` / `wrapping_sub` / `unchecked_sub`).
    apply_sub_diff_pass(&cx, &candidates, &mut out);

    // Pass 4a & 4b: Odd-tag-only and branch-guarded sinking.
    apply_branch_guarded_passes(&cx, &candidates, byte_views_plan, &mut out);

    out
}

/// Returns `true` iff `ptr` originates from a Rust function pointer (`TypeKind::FnPtr`) through
/// zero-cost representation-preserving steps (`Copy`, `Move`, `FnPtrToPtr`, `Subtype`, or
/// ZST-to-ZST `PtrToPtr`), guaranteeing its JS value is the underlying function object itself.
fn is_fn_ptr_origin(cx: &PtrToIntCx<'_>, mut ptr: ValueId) -> bool {
    for _ in 0..8 {
        let ty = cx.func.values[ptr].ty;
        if matches!(
            value::kind(cx.table, cx.table.peeled(ty)),
            Some(TypeKind::FnPtr { .. })
        ) {
            return true;
        }
        let Some((bi, oi)) = cx.defs[ptr] else {
            return false;
        };
        let Some(op) = cx.func.blocks[RBlockId(bi)].op(oi as usize) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => ptr = *inner,
            OpKind::Cast {
                kind: CastKind::FnPtrToPtr | CastKind::Subtype,
                v: inner,
                ..
            } => ptr = *inner,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                from,
                to,
                v: inner,
            } => {
                let both_zst = value::pointee_of(cx.table, *from)
                    .is_some_and(|p| cx.table.is_zst(p))
                    && value::pointee_of(cx.table, *to).is_some_and(|p| cx.table.is_zst(p));
                if !both_zst {
                    return false;
                }
                ptr = *inner;
            }
            _ => return false,
        }
    }
    false
}

/// Pass 2b: identifies `FnPtr`-originating `Cast(PointerExposeProvenance | Transmute)` roots
/// whose ONLY consumers are `BinaryOp::Eq` / `BinaryOp::Ne` comparisons against another surviving
/// `FnPtr` root in the same set (with zero escaping uses, zero terminator uses, and zero
/// non-`fn_ptr_eq` casts sharing the same `source.ptr`).
fn apply_fn_ptr_eq_pass(
    cx: &PtrToIntCx<'_>,
    candidates: &[PtrToIntCandidate],
    out: &mut PtrToIntAnalysis,
) {
    struct FnPtrEqCand {
        root: ValueId,
        src: ValueId,
        /// All `(lhs_val, rhs_val)` values compared against this root's aliases.
        peers: Vec<ValueId>,
    }

    let mut cands: BTreeMap<ValueId, FnPtrEqCand> = BTreeMap::new();
    let mut alias_to_root: BTreeMap<ValueId, ValueId> = BTreeMap::new();

    for &(root_v, _, _, source, is_intrinsic) in candidates {
        if is_intrinsic || out.roots.contains_key(&root_v) || !is_fn_ptr_origin(cx, source.ptr) {
            continue;
        }
        let mut queue = VecDeque::new();
        let mut seen = BTreeSet::new();
        queue.push_back(root_v);
        seen.insert(root_v);
        let mut peers = Vec::new();
        let mut valid = true;

        while let Some(v) = queue.pop_front() {
            if !cx.term_uses[v].is_empty() {
                valid = false;
                break;
            }
            for &(bi, oi) in &cx.op_uses[v] {
                let Some(op) = cx.func.blocks[bi].op(oi) else {
                    valid = false;
                    break;
                };
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(inner) | OpKind::Move(inner) if *inner == v => {
                        let Some(res) = op.result else {
                            valid = false;
                            break;
                        };
                        if seen.insert(res) {
                            queue.push_back(res);
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        l,
                        r,
                        ty,
                    } if is_32_num_int(cx.table, *ty).is_some() => {
                        if *l == v {
                            peers.push(*r);
                        }
                        if *r == v {
                            peers.push(*l);
                        }
                    }
                    _ => {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid {
                break;
            }
        }

        if !valid || peers.is_empty() {
            continue;
        }
        for alias in seen {
            alias_to_root.insert(alias, root_v);
        }
        cands.insert(
            root_v,
            FnPtrEqCand {
                root: root_v,
                src: source.ptr,
                peers,
            },
        );
    }

    if cands.is_empty() {
        return;
    }

    // Fixpoint prune:
    // 1. Every comparison peer must map to a surviving `FnPtrEqCand` root.
    // 2. Every `PointerExposeProvenance`/`Transmute` cast using `cand.src` must also be a
    //    surviving `FnPtrEqCand` root (so `fn_ptr_eq_srcs` never affects a non-eq cast of the
    //    same source pointer value).
    loop {
        let mut remove: Vec<ValueId> = Vec::new();
        for (&root_v, cand) in &cands {
            let peers_ok = cand
                .peers
                .iter()
                .all(|p| alias_to_root.get(p).is_some_and(|r| cands.contains_key(r)));
            let src_casts_ok = cx.op_uses[cand.src].iter().all(|&(bi, oi)| {
                let Some(op) = cx.func.blocks[bi].op(oi) else {
                    return false;
                };
                match &op.kind {
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance | CastKind::Transmute,
                        v,
                        ..
                    } if *v == cand.src => op.result.is_some_and(|r| cands.contains_key(&r)),
                    _ => true,
                }
            });
            if !peers_ok || !src_casts_ok {
                remove.push(root_v);
            }
        }
        if remove.is_empty() {
            break;
        }
        for r in remove {
            cands.remove(&r);
        }
    }

    for cand in cands.values() {
        out.fn_ptr_eq_roots.insert(cand.root);
        out.fn_ptr_eq_srcs.insert(cand.src);
    }
}

#[cfg(test)]
mod non_null_tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        Carrier, CellDef, Func, Op, OpKind, Proj, RBlock, RTerm, Root, ValueDef, ValueId,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, CastKind, ConstTree, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, TypeDescriptor, TypeId, TypeKind,
    };

    use super::{analyze_ptr_to_int, PtrToIntInputs, ZeroEqOutcome};
    use crate::analysis::byte_views::ByteViewPlan;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies non-null ptr_is_null folding on &union.inline / local cell and fail-closed on raw-ptr deref, offset, and null"
    )]
    fn ptr_is_null_folds_provably_non_null_borrows_and_fails_closed_on_raw_deref_or_offset() {
        let mut interns = Interns::default();
        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let union_ty = TypeId(4);
        let ref_union_ty = TypeId(5);
        let ptr_union_ty = TypeId(6);
        let ptr_u8_ty = TypeId(7);

        let ins = |interns: &mut Interns, id: TypeId, kind: TypeKind, size: u64, indirect: bool| {
            let mut js = JsFacts::plain(id);
            js.is_indirect = indirect;
            if let TypeKind::Integer { signed, width } = kind {
                js.shape = JsShape::Int(mires_object::jir::types::IntFacts { signed, width });
            }
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap()),
                js,
            });
        };
        ins(
            &mut interns,
            u8_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        );
        ins(
            &mut interns,
            usize_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        );
        ins(&mut interns, bool_ty, TypeKind::Bool, 1, false);
        let mut ufields = IndexVec::new();
        ufields.push(FieldDescriptor {
            key: FieldKey::Name(interns.intern_str("inline")),
            ty: u8_ty,
            offset: 0,
        });
        ufields.push(FieldDescriptor {
            key: FieldKey::Name(interns.intern_str("heap")),
            ty: usize_ty,
            offset: 0,
        });
        let union_name = interns.intern_str("InlineOrHeap");
        ins(
            &mut interns,
            union_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: union_name,
                    fields: ufields,
                    opaque: false,
                },
            },
            8,
            true,
        );
        interns.types.insert(TypeDescriptor {
            id: ref_union_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: union_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(ref_union_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_union_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: union_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(ptr_union_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_u8_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(ptr_u8_ty)
            },
        });

        let mk_op = |result, kind| Op {
            result,
            kind,
            origin: OriginId(0),
        };
        let mut values = IndexVec::new();
        for ty in [
            ref_union_ty, // 0: &InlineOrHeap (non-null Rust reference)
            ptr_union_ty, // 1: *const InlineOrHeap (potentially null raw pointer)
            usize_ty,     // 2: offset delta
            usize_ty,     // 3: 0u32 constant
            ptr_u8_ty,    // 4: RawView &raw const (*v0).inline
            usize_ty,     // 5: addr(v4)
            bool_ty,      // 6: v5 == 0 (MUST fold_non_null_zero = true, negated = false)
            ptr_u8_ty,    // 7: RawView of local Cell
            usize_ty,     // 8: addr(v7)
            bool_ty,      // 9: v8 != 0 (MUST fold_non_null_zero = true, negated = true)
            ptr_u8_ty,    // 10: RawView &raw const (*v1).inline off raw ptr
            usize_ty,     // 11: addr(v10)
            bool_ty,      // 12: v11 == 0 (MUST fold_non_null_zero = false!)
            ptr_u8_ty,    // 13: BinaryOp::Offset off v4
            usize_ty,     // 14: addr(v13)
            bool_ty,      // 15: v14 == 0 (MUST fold_non_null_zero = false!)
            ptr_u8_ty,    // 16: null pointer constant
            usize_ty,     // 17: addr(v16)
            bool_ty,      // 18: v17 == 0 (MUST fold_non_null_zero = false!)
        ] {
            values.push(ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
        }
        let mut cells = IndexVec::new();
        cells.push(CellDef {
            ty: u8_ty,
            boxed: false,
            preserve_identity: false,
            origin: OriginId(0),
        });

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![ref_union_ty, ptr_union_ty, usize_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            values,
            cells,
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    mk_op(
                        Some(ValueId(3)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(4)),
                        OpKind::RawView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: u8_ty,
                                },
                            ],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(ValueId(5)),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(4),
                            from: ptr_u8_ty,
                            to: usize_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(6)),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(5),
                            r: ValueId(3),
                            ty: bool_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(7)),
                        OpKind::RawView {
                            root: Root::Cell(mires_jir_ssa::repr::CellId(0)),
                            path: Vec::new(),
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(ValueId(8)),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(7),
                            from: ptr_u8_ty,
                            to: usize_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(9)),
                        OpKind::Binary {
                            op: BinaryOp::Ne,
                            l: ValueId(8),
                            r: ValueId(3),
                            ty: bool_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(10)),
                        OpKind::RawView {
                            root: Root::Value(ValueId(1)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: u8_ty,
                                },
                            ],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(ValueId(11)),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(10),
                            from: ptr_u8_ty,
                            to: usize_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(12)),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(11),
                            r: ValueId(3),
                            ty: bool_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(13)),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(4),
                            r: ValueId(2),
                            ty: ptr_u8_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(14)),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(13),
                            from: ptr_u8_ty,
                            to: usize_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(15)),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(14),
                            r: ValueId(3),
                            ty: bool_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(16)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(17)),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(16),
                            from: ptr_u8_ty,
                            to: usize_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(18)),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(17),
                            r: ValueId(3),
                            ty: bool_ty,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(6))),
            }]),
        };

        let mut defs: IndexVec<ValueId, Option<(u32, u32)>> =
            IndexVec::from(vec![None; func.values.len()]);
        for (bi, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.all_ops().enumerate() {
                if let Some(res) = op.result {
                    defs[res] = Some((bi.0, oi as u32));
                }
            }
        }
        let plan = crate::lower::plan::Plan::default();
        let byte_views = BTreeMap::new();
        let carried_pairs = BTreeMap::new();
        let analysis = analyze_ptr_to_int(&PtrToIntInputs {
            func: &func,
            plan: &plan,
            table: &interns.types,
            interns: &interns,
            defs: &defs,
            byte_views: &byte_views,
            carried_pairs: &carried_pairs,
            byte_views_plan: ByteViewPlan::default(),
        });

        let c_union_ref = analysis
            .addr_zero_eqs
            .get(&ValueId(6))
            .expect("&raw const (*ref_union).inline == 0 must classify as addr_zero_eq");
        assert_eq!(
            c_union_ref.outcome,
            ZeroEqOutcome::FoldConst(false),
            "&raw const (*ref_union).inline == null must fold non-null zero to false: {c_union_ref:?}"
        );
        let c_cell = analysis
            .addr_zero_eqs
            .get(&ValueId(9))
            .expect("&raw const local_cell != 0 must classify as addr_zero_eq");
        assert_eq!(
            c_cell.outcome,
            ZeroEqOutcome::FoldConst(true),
            "&raw const local_cell != null must fold non-null zero to true: {c_cell:?}"
        );
        let c_raw_deref = analysis
            .addr_zero_eqs
            .get(&ValueId(12))
            .expect("&raw const (*raw_ptr_union).inline == 0 must classify as addr_zero_eq");
        assert_eq!(
            c_raw_deref.outcome,
            ZeroEqOutcome::Compare { negated: false },
            "&raw const (*raw_ptr_union).inline == null must fail closed: {c_raw_deref:?}"
        );
        let c_offset = analysis
            .addr_zero_eqs
            .get(&ValueId(15))
            .expect("BinaryOp::Offset == 0 must classify as addr_zero_eq");
        assert_eq!(
            c_offset.outcome,
            ZeroEqOutcome::Compare { negated: false },
            "BinaryOp::Offset pointer == null must fail closed: {c_offset:?}"
        );
        let c_null = analysis
            .addr_zero_eqs
            .get(&ValueId(18))
            .expect("null constant == 0 must classify as addr_zero_eq");
        assert_eq!(
            c_null.outcome,
            ZeroEqOutcome::Compare { negated: false },
            "null constant == null must fail closed: {c_null:?}"
        );
    }

    #[test]
    fn fn_ptr_pair_equality_classifies_and_fails_closed_on_non_fn_or_escaping_uses() {
        let mut interns = Interns::new();
        let o = OriginId(0);
        let t_unit = TypeId(1);
        let t_usize = TypeId(2);
        let t_bool = TypeId(3);
        let t_raw_unit = TypeId(4);
        let t_fn_ptr = TypeId(5);
        let t_u8 = TypeId(6);
        let t_raw_u8 = TypeId(7);

        let mk_desc = |id: TypeId, kind: TypeKind, size: u64| {
            let mut js = JsFacts::plain(id);
            if let TypeKind::Integer { signed, width } = kind {
                js.shape = JsShape::Int(mires_object::jir::types::IntFacts { signed, width });
            }
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: if size == 0 {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::sized(size, NonZeroU64::new(size.min(4)).unwrap())
                },
                js,
            }
        };
        let sig_id = interns.intern_sig(mires_object::jir::types::SigDescriptor {
            inputs: Vec::new(),
            output: t_unit,
            abi: mires_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns
            .types
            .insert(mk_desc(t_unit, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            t_usize,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(mk_desc(t_bool, TypeKind::Bool, 1));
        interns.types.insert(mk_desc(
            t_raw_unit,
            TypeKind::RawPointer {
                pointee: t_unit,
                mutable: false,
            },
            4,
        ));
        interns
            .types
            .insert(mk_desc(t_fn_ptr, TypeKind::FnPtr { sig: sig_id }, 4));
        interns.types.insert(mk_desc(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        ));
        interns.types.insert(mk_desc(
            t_raw_u8,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: false,
            },
            4,
        ));

        let mut func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 88,
                },
                instantiation: 0,
            },
            sig: Signature {
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: Default::default(),
                },
                arguments: vec![t_fn_ptr, t_fn_ptr, t_raw_u8],
                result: t_bool,
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::new(),
        };
        let push_v = |f: &mut Func, ty: TypeId| {
            f.values.push(ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: o,
            })
        };
        let fn_a = push_v(&mut func, t_fn_ptr);
        let fn_b = push_v(&mut func, t_fn_ptr);
        let raw_data = push_v(&mut func, t_raw_u8);

        // Pair 1 (valid): `fn_addr_eq(fn_a, fn_b)` via `FnPtrToPtr -> PointerExposeProvenance -> Eq`.
        let p_a = push_v(&mut func, t_raw_unit);
        let p_b = push_v(&mut func, t_raw_unit);
        let addr_a = push_v(&mut func, t_usize);
        let addr_b = push_v(&mut func, t_usize);
        let eq_ab = push_v(&mut func, t_bool);

        // Pair 2 (invalid): `fn_a` exposed vs non-FnPtr `raw_data` -> must fail closed!
        let addr_fn_mix = push_v(&mut func, t_usize);
        let addr_data = push_v(&mut func, t_usize);
        let _eq_mix = push_v(&mut func, t_bool);

        // Pair 3 (invalid): `fn_b` exposed and used in arithmetic -> must fail closed!
        let addr_esc = push_v(&mut func, t_usize);
        let _plus_one = push_v(&mut func, t_usize);
        let c1 = push_v(&mut func, t_usize);

        let mk_cast = |res, kind, v, from, to| Op {
            result: Some(res),
            origin: o,
            kind: OpKind::Cast { kind, v, from, to },
        };
        let mk_bin = |res, op, l, r| Op {
            result: Some(res),
            origin: o,
            kind: OpKind::Binary {
                op,
                l,
                r,
                ty: t_usize,
            },
        };
        let ops = vec![
            mk_cast(p_a, CastKind::FnPtrToPtr, fn_a, t_fn_ptr, t_raw_unit),
            mk_cast(p_b, CastKind::FnPtrToPtr, fn_b, t_fn_ptr, t_raw_unit),
            mk_cast(
                addr_a,
                CastKind::PointerExposeProvenance,
                p_a,
                t_raw_unit,
                t_usize,
            ),
            mk_cast(
                addr_b,
                CastKind::PointerExposeProvenance,
                p_b,
                t_raw_unit,
                t_usize,
            ),
            mk_bin(eq_ab, BinaryOp::Eq, addr_a, addr_b),
            mk_cast(
                addr_fn_mix,
                CastKind::PointerExposeProvenance,
                fn_a,
                t_fn_ptr,
                t_usize,
            ),
            mk_cast(
                addr_data,
                CastKind::PointerExposeProvenance,
                raw_data,
                t_raw_u8,
                t_usize,
            ),
            mk_bin(_eq_mix, BinaryOp::Eq, addr_fn_mix, addr_data),
            mk_cast(addr_esc, CastKind::Transmute, fn_b, t_fn_ptr, t_usize),
            Op {
                result: Some(c1),
                origin: o,
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
            },
            mk_bin(_plus_one, BinaryOp::Add, addr_esc, c1),
        ];
        func.blocks.push(RBlock {
            params: vec![fn_a, fn_b, raw_data],
            plain_ops: ops,
            term: RTerm::Return(Some(eq_ab)),
        });

        let mut defs: IndexVec<ValueId, Option<(u32, u32)>> =
            IndexVec::from_elem(None, func.values.len());
        for (bi, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.all_ops().enumerate() {
                if let Some(res) = op.result {
                    defs[res] = Some((bi.0, oi as u32));
                }
            }
        }
        let plan = crate::lower::plan::Plan::default();
        let byte_views = BTreeMap::new();
        let carried_pairs = BTreeMap::new();
        let analysis = analyze_ptr_to_int(&PtrToIntInputs {
            func: &func,
            plan: &plan,
            table: &interns.types,
            interns: &interns,
            defs: &defs,
            byte_views: &byte_views,
            carried_pairs: &carried_pairs,
            byte_views_plan: ByteViewPlan::default(),
        });

        assert!(analysis.fn_ptr_eq_roots.contains(&addr_a));
        assert!(analysis.fn_ptr_eq_roots.contains(&addr_b));
        assert!(analysis.fn_ptr_eq_srcs.contains(&p_a));
        assert!(analysis.fn_ptr_eq_srcs.contains(&p_b));
        assert!(!analysis.fn_ptr_eq_roots.contains(&addr_fn_mix));
        assert!(!analysis.fn_ptr_eq_roots.contains(&addr_data));
        assert!(!analysis.fn_ptr_eq_roots.contains(&addr_esc));
        assert!(!analysis.fn_ptr_eq_srcs.contains(&fn_a));
        assert!(!analysis.fn_ptr_eq_srcs.contains(&fn_b));
    }
}
