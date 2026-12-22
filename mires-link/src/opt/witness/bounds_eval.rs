//! Independent unsigned/signed bound evaluators used by witness verification.

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::heap::{global_vec_elem_ty, is_vec_len_field};
use crate::jir::repr::{OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, GlobalReference, StandardOperation, TypeId,
    UnaryOp,
};
use crate::jir::types::TypeKind;

use super::super::cfg::{mask, sign_extend};
use super::anchored::{width_max, GuardPolarity, WitnessCheckCx};
use super::value_equiv::{
    peel_witness_slice_source, same_ssa_value, witness_aggregate_field_is_mutated,
    witness_peel_affine,
};

fn witness_slice_metadata_max(
    cx: &WitnessCheckCx<'_>,
    pointer: ValueId,
    bits: u32,
) -> Option<u128> {
    if bits < 2 {
        return None;
    }
    let pointee = cx.table.pointee(cx.func.values.get(pointer)?.ty)?;
    let desc = cx.table.get(cx.table.peeled(pointee))?;
    let es = match &desc.kind {
        TypeKind::Slice(element) => {
            let ed = cx.table.get(cx.table.peeled(*element))?;
            if ed.layout.is_zst() {
                return None;
            }
            ed.layout.size().unwrap_or(1).max(1)
        }
        TypeKind::Str => 1,
        _ => return None,
    };
    Some(width_max(bits - 1) / u128::from(es))
}

fn witness_vec_len_max(cx: &WitnessCheckCx<'_>, vec_ty: TypeId, bits: u32) -> Option<u128> {
    if bits < 2 {
        return None;
    }
    let elem = global_vec_elem_ty(cx.table, vec_ty)?;
    let desc = cx.table.get(cx.table.peeled(elem))?;
    if desc.layout.is_zst() {
        return None;
    }
    let es = desc.layout.size().unwrap_or(1).max(1);
    Some(width_max(bits - 1) / u128::from(es))
}

fn witness_const_lut_upper_bound(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    ptr: ValueId,
    max: u128,
) -> Option<u128> {
    let (root_val, path) = match cx.def_kind(cx.peel(ptr))? {
        OpKind::BorrowView {
            root: Root::Value(v),
            path,
            mutable: false,
        }
        | OpKind::RawView {
            root: Root::Value(v),
            path,
            mutable: false,
            ..
        } => (*v, path),
        _ => return None,
    };
    let is_deref_index = matches!(path.as_slice(), [Proj::Deref, Proj::Index(_)]);
    let is_direct_index = matches!(path.as_slice(), [Proj::Index(_)]);
    if !is_deref_index && !is_direct_index {
        return None;
    }
    let root_p = cx.peel(root_val);
    let OpKind::Const(root_tree) = cx.def_kind(root_p)? else {
        return None;
    };
    if is_deref_index
        && !matches!(
            cx.table
                .get(cx.table.peeled(cx.func.values[root_val].ty))
                .map(|d| &d.kind),
            Some(TypeKind::Reference { mutable: false, .. })
        )
    {
        return None;
    }
    let mut tree = root_tree;
    while let ConstTree::Reference(inner) = tree {
        tree = inner.as_ref();
    }
    if let Some(af) = arena_facts {
        let static_def = match tree {
            ConstTree::Global {
                target: GlobalReference::Static(stat),
                offset: 0,
            } => Some(&stat.definition),
            ConstTree::StaticSlice { target, path, .. } if path.is_empty() => {
                Some(&target.definition)
            }
            _ => None,
        };
        if let Some(def) = static_def {
            if let Some(&(_, hi)) = af.static_array_bounds.get(def) {
                return Some(hi.min(max));
            }
            if let Some(elems) = af.static_array_small_elems.get(def) {
                return elems.iter().copied().map(|e| e.min(max)).max();
            }
        }
    }
    let items = match tree {
        ConstTree::Aggregate(items) | ConstTree::Slice(items)
            if !items.is_empty() && items.len() <= 512 =>
        {
            items
        }
        _ => return None,
    };
    let mut hi = 0u128;
    for item in items {
        let ConstTree::Scalar { bits: raw, width } = item else {
            return None;
        };
        hi = hi.max(mask(*raw, width.bytes()).min(max));
    }
    Some(hi)
}

fn witness_signed_nonneg_upper_at(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    v: ValueId,
    from_bits: u32,
) -> Option<u128> {
    let p = cx.peel(v);
    let const_signed = |val: ValueId| -> Option<i128> {
        let pv = cx.peel(val);
        let OpKind::Const(ConstTree::Scalar { bits: raw, width }) = cx.def_kind(pv)? else {
            return None;
        };
        Some(sign_extend(mask(*raw, width.bytes()), from_bits))
    };
    if let Some(c) = const_signed(p) {
        return u128::try_from(c).ok();
    }
    let max_signed = if from_bits >= 128 {
        i128::MAX
    } else {
        (1i128 << (from_bits - 1)) - 1
    };
    let mut lo: Option<i128> = None;
    let mut hi: i128 = max_signed;
    if let Some(OpKind::Binary {
        op: BinaryOp::BitAnd,
        l,
        r,
        ty,
    }) = cx.def_kind(p)
    {
        if cx.table.int_info(*ty) == Some((true, from_bits)) {
            for side in [*l, *r] {
                if let Some(k) = const_signed(side).filter(|&k| k >= 0) {
                    lo = Some(lo.map_or(0, |cur| cur.max(0)));
                    hi = hi.min(k);
                }
            }
        }
    }
    let mut observe_cmp = |expected: bool, bop: BinaryOp, l: ValueId, r: ValueId, ty: TypeId| {
        if cx.table.int_info(ty) != Some((true, from_bits)) {
            return;
        }
        match (expected, bop) {
            (true, BinaryOp::Ge) | (false, BinaryOp::Lt) if same_ssa_value(cx, l, p, 0) => {
                if let Some(c) = const_signed(r) {
                    lo = Some(lo.map_or(c, |cur| cur.max(c)));
                }
            }
            (true, BinaryOp::Gt) | (false, BinaryOp::Le) if same_ssa_value(cx, l, p, 0) => {
                if let Some(c) = const_signed(r).and_then(|c| c.checked_add(1)) {
                    lo = Some(lo.map_or(c, |cur| cur.max(c)));
                }
            }
            (true, BinaryOp::Le) | (false, BinaryOp::Gt) if same_ssa_value(cx, r, p, 0) => {
                if let Some(c) = const_signed(l) {
                    lo = Some(lo.map_or(c, |cur| cur.max(c)));
                }
            }
            (true, BinaryOp::Lt) | (false, BinaryOp::Ge) if same_ssa_value(cx, r, p, 0) => {
                if let Some(c) = const_signed(l).and_then(|c| c.checked_add(1)) {
                    lo = Some(lo.map_or(c, |cur| cur.max(c)));
                }
            }
            (true, BinaryOp::Lt) | (false, BinaryOp::Ge) if same_ssa_value(cx, l, p, 0) => {
                if let Some(c) = const_signed(r).and_then(|c| c.checked_sub(1)) {
                    hi = hi.min(c);
                }
            }
            (true, BinaryOp::Le) | (false, BinaryOp::Gt) if same_ssa_value(cx, l, p, 0) => {
                if let Some(c) = const_signed(r) {
                    hi = hi.min(c);
                }
            }
            (true, BinaryOp::Gt) | (false, BinaryOp::Le) if same_ssa_value(cx, r, p, 0) => {
                if let Some(c) = const_signed(l).and_then(|c| c.checked_sub(1)) {
                    hi = hi.min(c);
                }
            }
            (true, BinaryOp::Ge) | (false, BinaryOp::Lt) if same_ssa_value(cx, r, p, 0) => {
                if let Some(c) = const_signed(l) {
                    hi = hi.min(c);
                }
            }
            (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
                let c = if same_ssa_value(cx, l, p, 0) {
                    const_signed(r)
                } else if same_ssa_value(cx, r, p, 0) {
                    const_signed(l)
                } else {
                    None
                };
                if let Some(c) = c {
                    lo = Some(lo.map_or(c, |cur| cur.max(c)));
                    hi = hi.min(c);
                }
            }
            _ => {}
        }
    };
    let mut cur = Some(block);
    while let Some(b) = cur {
        for op in cx.func.blocks[b].all_ops() {
            if let OpKind::Assert { cond, expected, .. } = &op.kind {
                if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*cond)) {
                    observe_cmp(*expected, *bop, *l, *r, *ty);
                }
            }
        }
        if b.0 != 0 {
            if let [pred] = cx.cfg().preds[b].as_slice() {
                if let RTerm::Switch { scrut, .. } = &cx.func.blocks[*pred].term {
                    if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*scrut))
                    {
                        for pol in cx.established_polarities(b, *scrut) {
                            if let GuardPolarity::Bool(expected) = pol {
                                observe_cmp(expected, *bop, *l, *r, *ty);
                            }
                        }
                    }
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }
    if lo.is_some_and(|l| l >= 0) && hi >= 0 {
        u128::try_from(hi).ok()
    } else {
        None
    }
}

/// Conservative lower-bound check for non-underflowing unsigned subtraction in `witness_upper_bound_at`
/// (dominating `>= k` / `> k` / `== k` / `!= 0` guards and non-wrapping upward loop induction params).
fn witness_lower_bound_at(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    v: ValueId,
    depth: u8,
) -> Option<u128> {
    let p = cx.peel(v);
    if let Some(c) = cx.const_unsigned(p) {
        return Some(c);
    }
    let bits = cx.unsigned_bits(p)?;
    let max = width_max(bits);
    let mut lo = 0u128;

    let mut observe_cmp = |expected: bool, bop: BinaryOp, l: ValueId, r: ValueId, ty: TypeId| {
        if !matches!(cx.table.int_info(ty), Some((false, _))) {
            return;
        }
        let bound = match (expected, bop) {
            (true, BinaryOp::Ge) | (false, BinaryOp::Lt) if same_ssa_value(cx, l, p, 0) => {
                cx.const_unsigned(r)
            }
            (true, BinaryOp::Gt) | (false, BinaryOp::Le) if same_ssa_value(cx, l, p, 0) => {
                cx.const_unsigned(r).and_then(|c| c.checked_add(1))
            }
            (true, BinaryOp::Le) | (false, BinaryOp::Gt) if same_ssa_value(cx, r, p, 0) => {
                cx.const_unsigned(l)
            }
            (true, BinaryOp::Lt) | (false, BinaryOp::Ge) if same_ssa_value(cx, r, p, 0) => {
                cx.const_unsigned(l).and_then(|c| c.checked_add(1))
            }
            (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
                if same_ssa_value(cx, l, p, 0) {
                    cx.const_unsigned(r)
                } else if same_ssa_value(cx, r, p, 0) {
                    cx.const_unsigned(l)
                } else {
                    None
                }
            }
            (true, BinaryOp::Ne) | (false, BinaryOp::Eq) => {
                let zero = (same_ssa_value(cx, l, p, 0) && cx.const_unsigned(r) == Some(0))
                    || (same_ssa_value(cx, r, p, 0) && cx.const_unsigned(l) == Some(0));
                zero.then_some(1)
            }
            _ => None,
        };
        if let Some(b) = bound {
            lo = lo.max(b.min(max));
        }
    };

    let mut cur = Some(block);
    while let Some(b) = cur {
        for op in cx.func.blocks[b].all_ops() {
            if let OpKind::Assert { cond, expected, .. } = &op.kind {
                if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*cond)) {
                    observe_cmp(*expected, *bop, *l, *r, *ty);
                }
            }
        }
        if b.0 != 0 {
            if let [pred] = cx.cfg().preds[b].as_slice() {
                if let RTerm::Switch { scrut, .. } = &cx.func.blocks[*pred].term {
                    if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*scrut))
                    {
                        for pol in cx.established_polarities(b, *scrut) {
                            if let GuardPolarity::Bool(expected) = pol {
                                observe_cmp(expected, *bop, *l, *r, *ty);
                            }
                        }
                    }
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }

    // Inductive upward non-wrapping loop parameter: every entry edge passes a constant >= min_init,
    // and every backedge passes `p + step` where `p_hi <= max - step` at the backedge block.
    if depth < 3 {
        if let Some((header, pos)) = cx.def_use().param_site(p).filter(|(h, _)| h.0 != 0) {
            if cx.cfg().doms.dominates(header, block) {
                let mut entry_min: Option<u128> = None;
                let mut saw_back = false;
                let mut ok = true;
                for &pred in &cx.cfg().preds[header] {
                    let is_back = cx.cfg().doms.dominates(header, pred);
                    for (target, args) in cx.func.blocks[pred].term.edges() {
                        if target != header {
                            continue;
                        }
                        let Some(&arg) = args.get(pos) else {
                            ok = false;
                            break;
                        };
                        if is_back {
                            saw_back = true;
                            let step = witness_add_const_of_base(cx, arg, p);
                            if let Some(k) = step.filter(|&k| k >= 1) {
                                let nonwrap = max.checked_sub(k).is_some_and(|lim| {
                                    witness_upper_bound_at_depth(
                                        cx,
                                        arena_facts,
                                        pred,
                                        p,
                                        depth + 1,
                                    )
                                    .is_some_and(|hi| hi <= lim)
                                });
                                if !nonwrap {
                                    ok = false;
                                    break;
                                }
                            } else if !same_ssa_value(cx, arg, p, 0) {
                                ok = false;
                                break;
                            }
                        } else if let Some(c) = cx.const_unsigned(arg) {
                            entry_min = Some(entry_min.map_or(c, |m| m.min(c)));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if ok && saw_back {
                    if let Some(m) = entry_min {
                        lo = lo.max(m);
                    }
                }
            }
        }
    }
    Some(lo)
}

fn witness_add_const_of_base(cx: &WitnessCheckCx<'_>, val: ValueId, base: ValueId) -> Option<u128> {
    let p = cx.peel(val);
    let (l, r, ty) = match cx.def_kind(p)? {
        OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l,
            r,
            ty,
        } => (*l, *r, *ty),
        OpKind::Field {
            base: fbase,
            variant: None,
            field: 0,
        } => match cx.def_kind(cx.peel(*fbase))? {
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l,
                r,
                ty,
            } => (*l, *r, *ty),
            _ => return None,
        },
        _ => return None,
    };
    if !matches!(cx.table.int_info(ty), Some((false, _))) {
        return None;
    }
    if same_ssa_value(cx, l, base, 0) {
        cx.const_unsigned(r)
    } else if same_ssa_value(cx, r, base, 0) {
        cx.const_unsigned(l)
    } else {
        None
    }
}

/// Conservative upper-bound check used for interval-bridged `Dominating`, `AddSubMonotone`, and
/// `HashCapacityCheckElided` witnesses.
pub(super) fn witness_upper_bound_at(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    v: ValueId,
) -> Option<u128> {
    witness_upper_bound_at_depth(cx, arena_facts, block, v, 0)
}

fn witness_upper_bound_at_depth(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    v: ValueId,
    depth: u8,
) -> Option<u128> {
    let p = cx.peel(v);
    if let Some(c) = cx.const_unsigned(p) {
        return Some(c);
    }
    let bits = cx.unsigned_bits(p)?;
    let from_def = upper_bound_from_def(cx, arena_facts, block, p, bits, depth);
    let from_doms = upper_bound_from_dominators(cx, arena_facts, block, p, depth);
    Some(from_def.min(from_doms))
}

fn upper_bound_from_def(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    p: ValueId,
    bits: u32,
    depth: u8,
) -> u128 {
    let max = width_max(bits);
    let mut hi = max;
    let recurse = |val: ValueId| -> Option<u128> {
        if depth >= 4 {
            cx.const_unsigned(val)
        } else {
            witness_upper_bound_at_depth(cx, arena_facts, block, val, depth + 1)
        }
    };

    // Unwrap `Field(0)` of `*WithOverflow` into the underlying `(BinaryOp, l, r, ty)`.
    let overflow_bin = if let Some(OpKind::Field {
        base,
        variant: None,
        field: 0,
    }) = cx.def_kind(p)
    {
        match cx.def_kind(cx.peel(*base)) {
            Some(OpKind::Binary {
                op:
                    op @ (BinaryOp::AddWithOverflow
                    | BinaryOp::SubWithOverflow
                    | BinaryOp::MulWithOverflow),
                l,
                r,
                ty,
            }) => Some((*op, *l, *r, *ty)),
            _ => None,
        }
    } else {
        None
    };

    if let Some((op, l, r, ty)) = overflow_bin {
        let mapped = match op {
            BinaryOp::AddWithOverflow => Some(BinaryOp::Add),
            BinaryOp::SubWithOverflow => Some(BinaryOp::Sub),
            BinaryOp::MulWithOverflow => Some(BinaryOp::Mul),
            _ => None,
        };
        if let Some(bin_op) = mapped {
            if cx.table.int_info(ty) == Some((false, bits)) {
                if let Some(bin_hi) = upper_bound_from_binary(
                    cx,
                    arena_facts,
                    block,
                    BinUpperOp {
                        op: bin_op,
                        l,
                        r,
                        ty,
                        bits,
                    },
                    depth,
                ) {
                    hi = hi.min(bin_hi);
                }
            }
        }
    }

    match cx.def_kind(p) {
        Some(OpKind::Binary { op, l, r, ty }) => {
            if let Some(bin_hi) = upper_bound_from_binary(
                cx,
                arena_facts,
                block,
                BinUpperOp {
                    op: *op,
                    l: *l,
                    r: *r,
                    ty: *ty,
                    bits,
                },
                depth,
            ) {
                hi = hi.min(bin_hi);
            }
        }
        Some(OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ..
        }) => {
            if let Some(m) = witness_slice_metadata_max(cx, *slice, bits) {
                hi = hi.min(m);
            }
            if let Ok(len) = peel_witness_slice_source(cx, *slice) {
                if !same_ssa_value(cx, len, p, 0) {
                    if let Some(lh) = recurse(len) {
                        hi = hi.min(lh);
                    }
                }
            }
        }
        Some(OpKind::Call { semantic, args, .. }) => match semantic {
            CallSemantic::Standard(StandardOperation::VecLen) if !args.is_empty() => {
                let vec_ty = cx
                    .table
                    .pointee(cx.func.values[args[0]].ty)
                    .unwrap_or(cx.func.values[args[0]].ty);
                if let Some(m) = witness_vec_len_max(cx, vec_ty, bits) {
                    hi = hi.min(m);
                }
            }
            CallSemantic::Standard(
                StandardOperation::StrLen
                | StandardOperation::StringLen
                | StandardOperation::NativeStrLen,
            ) if bits >= 2 => {
                hi = hi.min(width_max(bits - 1));
            }
            _ => {}
        },
        Some(OpKind::Field {
            base,
            variant,
            field,
        }) if overflow_bin.is_none() => {
            let base_p = cx.peel(*base);
            if variant.is_none()
                && cx.interns.is_some_and(|i| {
                    is_vec_len_field(cx.table, i, cx.func.values[*base].ty, *field)
                })
            {
                if let Some(m) = witness_vec_len_max(cx, cx.func.values[*base].ty, bits) {
                    hi = hi.min(m);
                }
            }
            if let Some(OpKind::Aggregate {
                variant: agg_v,
                fields,
                ..
            }) = cx.def_kind(base_p)
            {
                if variant.unwrap_or(0) == *agg_v
                    && !witness_aggregate_field_is_mutated(cx, base_p, *field)
                {
                    if let Some(&fv) = fields.get(*field as usize) {
                        if let Some(fh) = recurse(fv) {
                            hi = hi.min(fh);
                        }
                    }
                }
            }
        }
        Some(OpKind::Intrinsic { name, args, .. })
            if args.len() == 2
                && cx
                    .interns
                    .and_then(|i| i.str(*name))
                    .is_some_and(|n| n == "integer_min")
                && cx.unsigned_bits(args[0]) == Some(bits)
                && cx.unsigned_bits(args[1]) == Some(bits) =>
        {
            if let Some(ah) = recurse(args[0]) {
                hi = hi.min(ah);
            }
            if let Some(bh) = recurse(args[1]) {
                hi = hi.min(bh);
            }
        }
        Some(OpKind::Deref(ptr)) => {
            if let Some(lut_hi) = witness_const_lut_upper_bound(cx, arena_facts, *ptr, max) {
                hi = hi.min(lut_hi);
            }
        }
        Some(OpKind::Cast {
            kind: CastKind::IntToInt,
            v: src,
            from,
            ..
        }) => {
            if matches!(
                cx.table.get(cx.table.peeled(*from)).map(|d| &d.kind),
                Some(TypeKind::Bool)
            ) {
                hi = hi.min(1);
            } else if let Some((false, from_bits)) = cx.table.int_info(*from) {
                hi = hi.min(width_max(from_bits));
                if let Some(sh) = recurse(*src) {
                    if sh <= max {
                        hi = hi.min(sh);
                    }
                }
            } else if let Some((true, from_bits)) = cx.table.int_info(*from) {
                if let Some(sh) = witness_signed_nonneg_upper_at(cx, block, *src, from_bits) {
                    if sh <= max {
                        hi = hi.min(sh);
                    }
                }
            }
        }
        None if depth < 4 => {
            if let Some(param_hi) = upper_bound_from_param(cx, arena_facts, p, bits, depth) {
                hi = hi.min(param_hi);
            }
        }
        _ => {}
    }
    hi
}

#[derive(Clone, Copy)]
struct BinUpperOp {
    op: BinaryOp,
    l: ValueId,
    r: ValueId,
    ty: TypeId,
    bits: u32,
}

fn upper_bound_from_binary(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    bin: BinUpperOp,
    depth: u8,
) -> Option<u128> {
    let max = width_max(bin.bits);
    let recurse = |val: ValueId| -> Option<u128> {
        if depth >= 4 {
            cx.const_unsigned(val)
        } else {
            witness_upper_bound_at_depth(cx, arena_facts, block, val, depth + 1)
        }
    };
    let same_unsigned = cx.table.int_info(bin.ty) == Some((false, bin.bits));
    match bin.op {
        BinaryOp::BitAnd => match (recurse(bin.l), recurse(bin.r)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        },
        BinaryOp::Rem => cx.const_unsigned(bin.r).filter(|&d| d > 0).map(|d| d - 1),
        BinaryOp::Div => {
            let lh = recurse(bin.l)?;
            let d = cx.const_unsigned(bin.r).filter(|&d| d > 0)?;
            Some(lh / d)
        }
        BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            let (false, b) = cx.table.int_info(bin.ty)? else {
                return None;
            };
            let shift = cx.const_unsigned(bin.r)?;
            if shift < u128::from(b) {
                let l_hi = recurse(bin.l).unwrap_or_else(|| width_max(b));
                Some(l_hi >> shift)
            } else {
                None
            }
        }
        BinaryOp::Add | BinaryOp::AddUnchecked if same_unsigned => recurse(bin.l)?
            .checked_add(recurse(bin.r)?)
            .filter(|&s| s <= max),
        BinaryOp::Mul | BinaryOp::MulUnchecked if same_unsigned => recurse(bin.l)?
            .checked_mul(recurse(bin.r)?)
            .filter(|&m| m <= max),
        BinaryOp::Shl | BinaryOp::ShlUnchecked if same_unsigned => {
            let lh = recurse(bin.l)?;
            let shift = cx.const_unsigned(bin.r)?;
            if shift < u128::from(bin.bits) {
                lh.checked_mul(1u128 << shift).filter(|&m| m <= max)
            } else {
                None
            }
        }
        BinaryOp::Sub | BinaryOp::SubUnchecked if same_unsigned => {
            let lh = recurse(bin.l)?;
            let k = cx.const_unsigned(bin.r)?;
            witness_lower_bound_at(cx, arena_facts, block, bin.l, depth)
                .filter(|&ll| ll >= k)
                .map(|_| lh - k)
        }
        _ => None,
    }
}

fn upper_bound_from_param(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    p: ValueId,
    bits: u32,
    depth: u8,
) -> Option<u128> {
    let (pblk, pos) = cx.def_use().param_site(p).filter(|(b, _)| b.0 != 0)?;
    let preds = &cx.cfg().preds[pblk];
    if preds.is_empty() {
        return None;
    }
    if !preds.iter().any(|&pr| cx.cfg().doms.dominates(pblk, pr)) {
        // Acyclic merge block parameter: upper bound is max of incoming edges.
        let mut joined: Option<u128> = None;
        for &pr in preds {
            for (target, args) in cx.func.blocks[pr].term.edges() {
                if target != pblk {
                    continue;
                }
                let &arg = args.get(pos)?;
                let ah = witness_upper_bound_at_depth(cx, arena_facts, pr, arg, depth + 1)?;
                joined = Some(joined.map_or(ah, |m| m.max(ah)));
            }
        }
        joined
    } else {
        witness_loop_param_upper_bound(
            cx,
            arena_facts,
            LoopParamSlot {
                block: pblk,
                val: p,
                pos,
            },
            bits,
            depth,
        )
    }
}

fn upper_bound_from_dominators(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    p: ValueId,
    depth: u8,
) -> u128 {
    let mut hi = u128::MAX;
    let rhs_bound = |at_blk: RBlockId, rhs: ValueId| -> Option<u128> {
        if let Some(c) = cx.const_unsigned(rhs) {
            return Some(c);
        }
        if depth < 4 && !same_ssa_value(cx, rhs, p, 0) {
            return witness_upper_bound_at_depth(cx, arena_facts, at_blk, rhs, depth + 1);
        }
        None
    };
    let cmp_upper_bound = |at_blk: RBlockId, cond: ValueId, expected: bool| -> Option<u128> {
        let OpKind::Binary { op: bop, l, r, ty } = cx.def_kind(cx.peel(cond))? else {
            return None;
        };
        if !matches!(cx.table.int_info(*ty), Some((false, _))) {
            return None;
        }
        match (expected, bop) {
            (true, BinaryOp::Lt) | (false, BinaryOp::Ge) if same_ssa_value(cx, *l, p, 0) => {
                rhs_bound(at_blk, *r).and_then(|c| c.checked_sub(1))
            }
            (true, BinaryOp::Gt) | (false, BinaryOp::Le) if same_ssa_value(cx, *r, p, 0) => {
                rhs_bound(at_blk, *l).and_then(|c| c.checked_sub(1))
            }
            (true, BinaryOp::Le) | (false, BinaryOp::Gt) if same_ssa_value(cx, *l, p, 0) => {
                rhs_bound(at_blk, *r)
            }
            (true, BinaryOp::Ge) | (false, BinaryOp::Lt) if same_ssa_value(cx, *r, p, 0) => {
                rhs_bound(at_blk, *l)
            }
            (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
                if same_ssa_value(cx, *l, p, 0) {
                    rhs_bound(at_blk, *r)
                } else if same_ssa_value(cx, *r, p, 0) {
                    rhs_bound(at_blk, *l)
                } else {
                    None
                }
            }
            _ => None,
        }
    };

    let mut cur = Some(block);
    while let Some(b) = cur {
        for op in cx.func.blocks[b].all_ops() {
            if let OpKind::Assert { cond, expected, .. } = &op.kind {
                if let Some(bound) = cmp_upper_bound(b, *cond, *expected) {
                    hi = hi.min(bound);
                }
            }
        }
        if b.0 != 0 {
            if let [pred] = cx.cfg().preds[b].as_slice() {
                if let RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } = &cx.func.blocks[*pred].term
                {
                    let pols = cx.established_polarities(b, *scrut);
                    if matches!(cx.def_kind(cx.peel(*scrut)), Some(OpKind::Binary { .. })) {
                        for pol in pols {
                            if let GuardPolarity::Bool(expected) = pol {
                                if let Some(bound) = cmp_upper_bound(b, *scrut, expected) {
                                    hi = hi.min(bound);
                                }
                            }
                        }
                    } else if same_ssa_value(cx, *scrut, p, 0) && default.block != b {
                        if let Some(max_case) = cases
                            .iter()
                            .filter(|c| c.target.block == b)
                            .map(|c| c.value)
                            .max()
                        {
                            hi = hi.min(max_case);
                        }
                    }
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }
    hi
}

#[derive(Clone, Copy)]
struct LoopParamSlot {
    block: RBlockId,
    val: ValueId,
    pos: usize,
}

/// Inductive upper bound for an unsigned loop-header parameter `slot`:
/// if every entry edge satisfies `p <= entry_hi` and every backedge either preserves `p` or
/// steps `p + step` under a dominating guard `(p + k) </<= rhs` with `bound + max(k, step) <= max`,
/// then `p <= bound` holds inductively without wrap on every iteration.
fn witness_loop_param_upper_bound(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    slot: LoopParamSlot,
    bits: u32,
    depth: u8,
) -> Option<u128> {
    let (pblk, p, pos) = (slot.block, slot.val, slot.pos);
    let max = width_max(bits);
    let preds = &cx.cfg().preds[pblk];
    let mut entry_hi: Option<u128> = None;
    let mut backedges: Vec<(RBlockId, ValueId)> = Vec::new();
    for &pr in preds {
        let is_back = cx.cfg().doms.dominates(pblk, pr);
        for (target, args) in cx.func.blocks[pr].term.edges() {
            if target != pblk {
                continue;
            }
            let arg = *args.get(pos)?;
            if is_back {
                backedges.push((pr, arg));
            } else {
                let ah = witness_upper_bound_at_depth(cx, arena_facts, pr, arg, depth + 1)?;
                entry_hi = Some(entry_hi.map_or(ah, |m| m.max(ah)));
            }
        }
    }
    let mut bound = entry_hi?;
    if backedges.is_empty() || bound >= max {
        return None;
    }

    let extract_step = |arg: ValueId| -> Option<u128> {
        let ap = cx.peel(arg);
        let (l, r, ty) = match cx.def_kind(ap) {
            Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) => (*l, *r, *ty),
            Some(OpKind::Field {
                base,
                variant: None,
                field: 0,
            }) => match cx.def_kind(cx.peel(*base)) {
                Some(OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    r,
                    ty,
                }) => (*l, *r, *ty),
                _ => return None,
            },
            _ => return None,
        };
        if cx.table.int_info(ty) != Some((false, bits)) {
            return None;
        }
        if same_ssa_value(cx, l, p, 0) {
            cx.const_unsigned(r)
        } else if same_ssa_value(cx, r, p, 0) {
            cx.const_unsigned(l)
        } else {
            None
        }
    };

    let mut req_headroom: u128 = 0;
    for (pr, arg) in backedges {
        if same_ssa_value(cx, arg, p, 0) {
            continue;
        }
        let step = extract_step(arg)?;
        let mut best: Option<(u128, u128)> = None;
        let mut try_rel = |lhs: ValueId, rhs: ValueId, strict: bool| {
            let (lbase, lk) = witness_peel_affine(cx, lhs);
            if !same_ssa_value(cx, lbase, p, 0) || lk < 0 {
                return;
            }
            let Ok(k) = u128::try_from(lk) else { return };
            if same_ssa_value(cx, rhs, p, 0) {
                return;
            }
            let Some(rhs_hi) = witness_upper_bound_at_depth(cx, arena_facts, pr, rhs, depth + 1)
            else {
                return;
            };
            let raw_b = if strict {
                let Some(v) = rhs_hi.checked_sub(1) else {
                    return;
                };
                v
            } else {
                rhs_hi
            };
            let Some(b_hi) = raw_b.checked_sub(k) else {
                return;
            };
            let Some(stepped_hi) = b_hi.checked_add(step).filter(|&s| s <= max) else {
                return;
            };
            let headroom = k.max(step);
            if best.is_none_or(|(cur_hi, _)| stepped_hi < cur_hi) {
                best = Some((stepped_hi, headroom));
            }
        };

        let mut cur = Some(pr);
        while let Some(b) = cur {
            if b.0 != 0 {
                if let [pred] = cx.cfg().preds[b].as_slice() {
                    if let RTerm::Switch { scrut, .. } = &cx.func.blocks[*pred].term {
                        let pols = cx.established_polarities(b, *scrut);
                        if let Some(OpKind::Binary { op: bop, l, r, ty }) =
                            cx.def_kind(cx.peel(*scrut))
                        {
                            if cx.table.int_info(*ty) == Some((false, bits)) {
                                for pol in pols {
                                    let GuardPolarity::Bool(expected) = pol else {
                                        continue;
                                    };
                                    match (expected, bop) {
                                        (true, BinaryOp::Lt) | (false, BinaryOp::Ge) => {
                                            try_rel(*l, *r, true);
                                        }
                                        (true, BinaryOp::Gt) | (false, BinaryOp::Le) => {
                                            try_rel(*r, *l, true);
                                        }
                                        (true, BinaryOp::Le) | (false, BinaryOp::Gt) => {
                                            try_rel(*l, *r, false);
                                        }
                                        (true, BinaryOp::Ge) | (false, BinaryOp::Lt) => {
                                            try_rel(*r, *l, false);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cur = cx.cfg().doms.idom[b];
        }
        let (stepped_hi, headroom) = best?;
        bound = bound.max(stepped_hi);
        req_headroom = req_headroom.max(headroom);
    }

    bound.checked_add(req_headroom).filter(|&s| s <= max)?;
    Some(bound)
}
