//! Independent unsigned/signed interval bound evaluators used by witness verification.

use std::collections::BTreeSet;

use crate::analysis::arena::{
    adt_slice_field_of_len, adt_slice_field_of_slice, ProgramBoundsFacts, ReturnVecLen,
};
use crate::analysis::effects::{classify_pure_js_string_op, PureJsStringOp};
use crate::analysis::heap::{global_vec_elem_ty, is_direct_global_vec_ty, is_vec_len_field};
use crate::jir::repr::{OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, GlobalReference, StandardOperation, TypeId,
    UnaryOp,
};
use crate::jir::types::{AdtKind, EnumTagLayout, FieldIdx, TypeKind, VariantIdx};

use super::super::cfg::{mask, sign_extend};
use super::super::range;
use super::anchored::{
    width_max, BoundsMemoKey, BoundsMemoVal, GuardPolarity, MemoEnter, MemoryCheckMode, OpLoc,
    VecLenCheck, WitnessCheckCx,
};
use super::value_equiv::{
    def_op_loc, is_length_like_expr, len_snapshot_site, peel_witness_slice_source,
    resolve_container_len_origin, same_length_value, same_ssa_value, same_vec_container_root,
    vec_container_root, vec_container_root_of_ref, witness_aggregate_field_is_mutated,
    witness_peel_affine, witness_vec_len_meta, WitnessVecLen,
};

const MAX_EVAL_DEPTH: u8 = 10;

/// Decodes a masked shift count when `r` is any scalar constant (including signed `i32` literals
/// produced by Rust MIR shifts such as `x >> 1` or `b >> 4`).
fn witness_const_shift_amount(cx: &WitnessCheckCx<'_>, r: ValueId, bits: u32) -> Option<u32> {
    if bits == 0 || !bits.is_power_of_two() {
        return None;
    }
    let OpKind::Const(ConstTree::Scalar {
        bits: shift_raw,
        width,
    }) = cx.def_kind(cx.peel(r))?
    else {
        return None;
    };
    Some((mask(*shift_raw, width.bytes()) as u32) & (bits - 1))
}

#[derive(Clone, Copy)]
struct EvalCx<'a> {
    cx: &'a WitnessCheckCx<'a>,
    arena_facts: Option<&'a ProgramBoundsFacts>,
    skip_loop_param: Option<ValueId>,
    skip_all_loop_params: bool,
}

/// Conservative lower bound `[lo, _]` for an unsigned integer `v` at `block`.
pub(super) fn witness_lower_bound_at(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    v: ValueId,
) -> Option<u128> {
    witness_bounds_at_depth(
        EvalCx {
            cx,
            arena_facts,
            skip_loop_param: None,
            skip_all_loop_params: false,
        },
        block,
        v,
        0,
    )
    .map(|(lo, _)| lo)
}

/// Conservative upper bound `[_, hi]` for an unsigned integer `v` at `block`.
pub(super) fn witness_upper_bound_at(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    v: ValueId,
) -> Option<u128> {
    witness_bounds_at_depth(
        EvalCx {
            cx,
            arena_facts,
            skip_loop_param: None,
            skip_all_loop_params: false,
        },
        block,
        v,
        0,
    )
    .map(|(_, hi)| hi)
}

fn witness_bounds_at_depth(
    eval: EvalCx<'_>,
    block: RBlockId,
    v: ValueId,
    depth: u8,
) -> Option<(u128, u128)> {
    let cx = eval.cx;
    let p = cx.peel(v);
    if let Some(c) = cx.const_unsigned(p) {
        return Some((c, c));
    }
    let key = BoundsMemoKey::Unsigned {
        block,
        val: v,
        skip_loop_param: eval.skip_loop_param,
        skip_all_loop_params: eval.skip_all_loop_params,
    };
    let enter = cx.bounds_memo.borrow_mut().enter(key, depth);
    let frame_idx = match enter {
        MemoEnter::Hit(BoundsMemoVal::Unsigned(res)) => return res,
        MemoEnter::Hit(_) | MemoEnter::Cycle => return None,
        MemoEnter::Compute { frame_idx } => frame_idx,
    };
    let res = compute_unsigned_bounds_at_depth(eval, block, v, p, depth);
    cx.bounds_memo
        .borrow_mut()
        .exit(key, frame_idx, depth, BoundsMemoVal::Unsigned(res));
    res
}

fn compute_unsigned_bounds_at_depth(
    eval: EvalCx<'_>,
    block: RBlockId,
    v: ValueId,
    p: ValueId,
    depth: u8,
) -> Option<(u128, u128)> {
    let cx = eval.cx;
    let param_b = if depth < MAX_EVAL_DEPTH {
        cx.unsigned_bits(v)
            .and_then(|bits| bounds_from_param(eval, block, v, bits, depth))
    } else {
        None
    };
    let bits = cx.unsigned_bits(p)?;
    let max = width_max(bits);
    let mut def = bounds_from_def(eval, block, p, bits, depth);
    if let Some(pb) = param_b {
        def = intersect_bounds(def, pb);
    }
    if is_unsigned_nonzero_ty(cx, cx.func.values[p].ty) {
        def.0 = def.0.max(1).min(def.1);
    }
    let mut dom = bounds_from_dominators_and_ne(eval, block, p, bits, depth);
    let mut lo = def.0.max(dom.lo).min(max);
    let mut hi = def.1.min(dom.hi).min(max);
    if lo <= hi {
        apply_ne_and_sub_reverse(&mut lo, &mut hi, max, &mut dom);
    }
    if lo <= hi {
        Some((lo, hi))
    } else {
        Some(def)
    }
}

fn is_unsigned_nonzero_ty(cx: &WitnessCheckCx<'_>, ty: TypeId) -> bool {
    if !matches!(cx.table.int_info(ty), Some((false, _))) {
        return false;
    }
    let Some(interns) = cx.interns else {
        return false;
    };
    let mut cur = ty;
    for _ in 0..8 {
        let Some(desc) = cx.table.get(cur) else {
            return false;
        };
        if let Some(name) = desc.name.and_then(|id| interns.str(id)) {
            if name.starts_with("core::num::nonzero::NonZero<")
                || name.starts_with("std::num::nonzero::NonZero<")
            {
                return true;
            }
        }
        if let Some(tf) = cx.table.transparent_field(cur) {
            cur = tf.ty;
            continue;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            cur = inner;
            continue;
        }
        break;
    }
    false
}

fn niche_field_valid_range(
    cx: &WitnessCheckCx<'_>,
    enum_ty: TypeId,
    variant: Option<u32>,
    field: u32,
    bits: u32,
) -> Option<(u128, u128)> {
    let variant = variant?;
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                tag_layout: EnumTagLayout::Niche(niche),
                ..
            },
        ..
    } = &cx.table.get(enum_ty)?.kind
    else {
        return None;
    };
    if niche.untagged_variant.0 != variant {
        return None;
    }
    let first_field = *niche.niche_field.first()?;
    if first_field.0 != field {
        return None;
    }
    let mut cur_ty = variants
        .get(VariantIdx(variant))?
        .fields
        .get(FieldIdx(field))?
        .ty;
    for &step in &niche.niche_field[1..] {
        let tf = cx.table.transparent_field(cur_ty)?;
        if tf.field != step {
            return None;
        }
        cur_ty = tf.ty;
    }
    if cx.table.int_info(cur_ty) != Some((false, bits)) {
        return None;
    }
    let (lo, hi) = niche.valid_range;
    if lo <= hi && hi <= width_max(bits) {
        Some((lo, hi))
    } else {
        None
    }
}

fn niche_deref_valid_range(
    cx: &WitnessCheckCx<'_>,
    root: Root,
    path: &[Proj],
    bits: u32,
) -> Option<(u128, u128)> {
    let mut cur_ty = match root {
        Root::Cell(c) => cx.func.cells.get(c)?.ty,
        Root::Value(v) => cx.func.values.get(v)?.ty,
    };
    let mut idx = 0usize;
    while idx < path.len() {
        match path[idx] {
            Proj::Deref => {
                cur_ty = cx.table.pointee(cur_ty)?;
                idx += 1;
            }
            Proj::Field { ty, .. } => {
                cur_ty = ty;
                idx += 1;
            }
            Proj::Downcast { variant } => {
                let Proj::Field { field, ty: mut fty } = *path.get(idx + 1)? else {
                    return None;
                };
                for step in &path[idx + 2..] {
                    let Proj::Field { field: sf, ty: sty } = *step else {
                        return None;
                    };
                    let tf = cx.table.transparent_field(fty)?;
                    if tf.field.0 != sf {
                        return None;
                    }
                    fty = sty;
                }
                return niche_field_valid_range(cx, cur_ty, Some(variant), field, bits);
            }
            _ => return None,
        }
    }
    None
}

fn next_pow2_mask(v: u128) -> u128 {
    if v == 0 {
        0
    } else {
        let bits = 128 - v.leading_zeros();
        width_max(bits)
    }
}

fn intersect_bounds(a: (u128, u128), b: (u128, u128)) -> (u128, u128) {
    let lo = a.0.max(b.0);
    let hi = a.1.min(b.1);
    if lo <= hi {
        (lo, hi)
    } else {
        a
    }
}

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

fn is_unmutated_const_aggregate(cx: &WitnessCheckCx<'_>, root_val: ValueId) -> bool {
    for block in &cx.func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Value(v),
                    mutable: false,
                    ..
                } if *v == root_val => {}
                OpKind::RawView {
                    root: Root::Value(v),
                    mutable: false,
                    ..
                } if *v == root_val => {}
                OpKind::Drop { .. } => {}
                _ => {
                    let mut used = false;
                    op.kind.for_each_use(|u| {
                        if u == root_val {
                            used = true;
                        }
                    });
                    if used {
                        return false;
                    }
                }
            }
        }
        let mut used_in_term = false;
        block.term.for_each_use(|u| {
            if u == root_val {
                used_in_term = true;
            }
        });
        if used_in_term {
            return false;
        }
    }
    true
}

fn witness_const_lut_bounds(eval: EvalCx<'_>, ptr: ValueId, max: u128) -> Option<(u128, u128)> {
    let cx = eval.cx;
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
    if is_deref_index {
        if !matches!(
            cx.table
                .get(cx.table.peeled(cx.func.values[root_val].ty))
                .map(|d| &d.kind),
            Some(TypeKind::Reference { mutable: false, .. })
        ) {
            return None;
        }
    } else if root_val != root_p || !is_unmutated_const_aggregate(cx, root_val) {
        return None;
    }
    let mut tree = root_tree;
    while let ConstTree::Reference(inner) = tree {
        tree = inner.as_ref();
    }
    if let Some(af) = eval.arena_facts {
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
            if let Some(&(lo, hi)) = af.static_array_bounds.get(def) {
                let lo = lo.min(max);
                let hi = hi.min(max);
                if lo <= hi {
                    return Some((lo, hi));
                }
            }
            if let Some(elems) = af.static_array_small_elems.get(def) {
                if !elems.is_empty() {
                    let mut lo = u128::MAX;
                    let mut hi = 0u128;
                    for &e in elems {
                        let v = e.min(max);
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    return Some((lo, hi));
                }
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
    let mut lo = u128::MAX;
    let mut hi = 0u128;
    for item in items {
        let ConstTree::Scalar { bits: raw, width } = item else {
            return None;
        };
        let v = mask(*raw, width.bytes()).min(max);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    Some((lo, hi))
}

fn witness_const_lut_masked_bounds(
    eval: EvalCx<'_>,
    val: ValueId,
    mask_val: u128,
    max: u128,
) -> Option<(u128, u128)> {
    let cx = eval.cx;
    let mut cur = cx.peel(val);
    for _ in 0..3 {
        match cx.def_kind(cur)? {
            OpKind::Copy(src) | OpKind::Move(src) => cur = cx.peel(*src),
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from,
                to,
            } => {
                let (Some((false, fb)), Some((false, tb))) =
                    (cx.table.int_info(*from), cx.table.int_info(*to))
                else {
                    return None;
                };
                if tb < fb {
                    return None;
                }
                cur = cx.peel(*v);
            }
            OpKind::Deref(ptr) => {
                let (root_val, path) = match cx.def_kind(cx.peel(*ptr))? {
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
                if is_deref_index {
                    if !matches!(
                        cx.table
                            .get(cx.table.peeled(cx.func.values[root_val].ty))
                            .map(|d| &d.kind),
                        Some(TypeKind::Reference { mutable: false, .. })
                    ) {
                        return None;
                    }
                } else if root_val != root_p || !is_unmutated_const_aggregate(cx, root_val) {
                    return None;
                }
                let mut tree = root_tree;
                while let ConstTree::Reference(inner) = tree {
                    tree = inner.as_ref();
                }
                if let Some(af) = eval.arena_facts {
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
                        if let Some(elems) = af.static_array_small_elems.get(def) {
                            if !elems.is_empty() {
                                let mut lo = u128::MAX;
                                let mut hi = 0u128;
                                for &e in elems {
                                    let mv = (e & mask_val).min(max);
                                    lo = lo.min(mv);
                                    hi = hi.max(mv);
                                }
                                return Some((lo, hi));
                            }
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
                let mut lo = u128::MAX;
                let mut hi = 0u128;
                for item in items {
                    let ConstTree::Scalar { bits: raw, width } = item else {
                        return None;
                    };
                    let mv = (mask(*raw, width.bytes()) & mask_val).min(max);
                    lo = lo.min(mv);
                    hi = hi.max(mv);
                }
                return Some((lo, hi));
            }
            _ => return None,
        }
    }
    None
}

fn peel_signed_int(cx: &WitnessCheckCx<'_>, mut v: ValueId, from_bits: u32) -> ValueId {
    for _ in 0..8 {
        v = cx.peel(v);
        match cx.def_kind(v) {
            Some(OpKind::Cast {
                kind: CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype,
                v: src,
                from,
                to,
            }) if cx.table.int_info(*from) == Some((true, from_bits))
                && cx.table.int_info(*to) == Some((true, from_bits)) =>
            {
                v = *src;
            }
            _ => break,
        }
    }
    v
}

fn witness_signed_bounds_at(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    v: ValueId,
    from_bits: u32,
    depth: u8,
    skip_param: Option<ValueId>,
) -> Option<(i128, i128)> {
    if from_bits == 0 || from_bits > 128 {
        return None;
    }
    let p = cx.peel(v);
    if let Some(OpKind::Const(ConstTree::Scalar { bits: raw, width })) = cx.def_kind(p) {
        let c = sign_extend(mask(*raw, width.bytes()), from_bits);
        return Some((c, c));
    }
    let key = BoundsMemoKey::Signed {
        block,
        val: p,
        from_bits,
        skip_param,
    };
    let enter = cx.bounds_memo.borrow_mut().enter(key, depth);
    let frame_idx = match enter {
        MemoEnter::Hit(BoundsMemoVal::Signed(res)) => return res,
        MemoEnter::Hit(_) | MemoEnter::Cycle => return None,
        MemoEnter::Compute { frame_idx } => frame_idx,
    };
    let res = compute_signed_bounds_at(cx, block, p, from_bits, depth, skip_param);
    cx.bounds_memo
        .borrow_mut()
        .exit(key, frame_idx, depth, BoundsMemoVal::Signed(res));
    res
}

fn compute_signed_bounds_at(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    p: ValueId,
    from_bits: u32,
    depth: u8,
    skip_param: Option<ValueId>,
) -> Option<(i128, i128)> {
    let const_signed = |val: ValueId, bits: u32| -> Option<i128> {
        let pv = cx.peel(val);
        let OpKind::Const(ConstTree::Scalar { bits: raw, width }) = cx.def_kind(pv)? else {
            return None;
        };
        Some(sign_extend(mask(*raw, width.bytes()), bits))
    };
    let (min_signed, max_signed) = if from_bits >= 128 {
        (i128::MIN, i128::MAX)
    } else {
        let half = 1i128 << (from_bits - 1);
        (-half, half - 1)
    };
    let mut lo: i128 = min_signed;
    let mut hi: i128 = max_signed;

    // 1. Definition-based signed interval (including `Field(0)` of `*WithOverflow`, `Add`, `Sub`,
    //    `Div`, `Rem`, `BitAnd`, `Shr`, signed widening `Cast::IntToInt`, and signed block params).
    let signed_bin = match cx.def_kind(p) {
        Some(OpKind::Binary { op, l, r, ty })
            if cx.table.int_info(*ty) == Some((true, from_bits)) =>
        {
            Some((*op, *l, *r))
        }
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
            }) if cx.table.int_info(*ty) == Some((true, from_bits)) => {
                Some((BinaryOp::Add, *l, *r))
            }
            Some(OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l,
                r,
                ty,
            }) if cx.table.int_info(*ty) == Some((true, from_bits)) => {
                Some((BinaryOp::Sub, *l, *r))
            }
            _ => None,
        },
        Some(OpKind::Intrinsic { name, args, .. })
            if args.len() == 2
                && cx.table.int_info(cx.func.values[p].ty) == Some((true, from_bits)) =>
        {
            let same_args = cx.table.int_info(cx.func.values[args[0]].ty)
                == Some((true, from_bits))
                && cx.table.int_info(cx.func.values[args[1]].ty) == Some((true, from_bits));
            match cx.interns.and_then(|i| i.str(*name)) {
                Some("wrapping_add" | "unchecked_add") if same_args => {
                    Some((BinaryOp::Add, args[0], args[1]))
                }
                Some("wrapping_sub" | "unchecked_sub") if same_args => {
                    Some((BinaryOp::Sub, args[0], args[1]))
                }
                Some("unchecked_div" | "exact_div") if same_args => {
                    Some((BinaryOp::Div, args[0], args[1]))
                }
                Some("unchecked_rem") if same_args => Some((BinaryOp::Rem, args[0], args[1])),
                Some("unchecked_shr")
                    if cx.table.int_info(cx.func.values[args[0]].ty) == Some((true, from_bits)) =>
                {
                    Some((BinaryOp::Shr, args[0], args[1]))
                }
                _ => None,
            }
        }
        _ => None,
    };

    if let Some((op, l, r)) = signed_bin {
        match op {
            BinaryOp::BitAnd => {
                for side in [l, r] {
                    if let Some(k) = const_signed(side, from_bits).filter(|&k| k >= 0) {
                        lo = lo.max(0);
                        hi = hi.min(k);
                    }
                }
            }
            BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                if let Some(shift) = witness_const_shift_amount(cx, r, from_bits) {
                    if depth < MAX_EVAL_DEPTH {
                        if let Some((l_lo, l_hi)) =
                            witness_signed_bounds_at(cx, block, l, from_bits, depth + 1, skip_param)
                        {
                            lo = lo.max(l_lo >> shift);
                            hi = hi.min(l_hi >> shift);
                        }
                    }
                }
            }
            BinaryOp::Add | BinaryOp::AddUnchecked if depth < MAX_EVAL_DEPTH => {
                if let (Some((l_lo, l_hi)), Some((r_lo, r_hi))) = (
                    witness_signed_bounds_at(cx, block, l, from_bits, depth + 1, skip_param),
                    witness_signed_bounds_at(cx, block, r, from_bits, depth + 1, skip_param),
                ) {
                    if let (Some(s_lo), Some(s_hi)) =
                        (l_lo.checked_add(r_lo), l_hi.checked_add(r_hi))
                    {
                        if s_lo >= min_signed && s_hi <= max_signed {
                            lo = lo.max(s_lo);
                            hi = hi.min(s_hi);
                        }
                    }
                }
            }
            BinaryOp::Sub | BinaryOp::SubUnchecked if depth < MAX_EVAL_DEPTH => {
                if let (Some((l_lo, l_hi)), Some((r_lo, r_hi))) = (
                    witness_signed_bounds_at(cx, block, l, from_bits, depth + 1, skip_param),
                    witness_signed_bounds_at(cx, block, r, from_bits, depth + 1, skip_param),
                ) {
                    if let (Some(d_lo), Some(d_hi)) =
                        (l_lo.checked_sub(r_hi), l_hi.checked_sub(r_lo))
                    {
                        if d_lo >= min_signed && d_hi <= max_signed {
                            lo = lo.max(d_lo);
                            hi = hi.min(d_hi);
                        }
                    }
                }
            }
            BinaryOp::Rem if depth < MAX_EVAL_DEPTH => {
                if let (Some((l_lo, l_hi)), Some((r_lo, r_hi))) = (
                    witness_signed_bounds_at(cx, block, l, from_bits, depth + 1, skip_param),
                    witness_signed_bounds_at(cx, block, r, from_bits, depth + 1, skip_param),
                ) {
                    if r_lo >= 1 {
                        let max_mag = r_hi - 1;
                        let rem_lo = if l_lo >= 0 { 0 } else { (-max_mag).max(l_lo) };
                        let rem_hi = if l_hi <= 0 { 0 } else { max_mag.min(l_hi) };
                        lo = lo.max(rem_lo);
                        hi = hi.min(rem_hi);
                    }
                }
            }
            BinaryOp::Div if depth < MAX_EVAL_DEPTH => {
                if let (Some((l_lo, l_hi)), Some((r_lo, r_hi))) = (
                    witness_signed_bounds_at(cx, block, l, from_bits, depth + 1, skip_param),
                    witness_signed_bounds_at(cx, block, r, from_bits, depth + 1, skip_param),
                ) {
                    if l_lo >= 0 && r_lo >= 1 {
                        lo = lo.max(l_lo / r_hi);
                        hi = hi.min(l_hi / r_lo);
                    }
                }
            }
            _ => {}
        }
    } else if let Some(OpKind::Cast {
        kind: CastKind::IntToInt,
        v: src,
        from,
        ..
    }) = cx.def_kind(p)
    {
        if let Some((true, src_bits)) = cx.table.int_info(*from) {
            if src_bits <= from_bits && depth < MAX_EVAL_DEPTH {
                if let Some((s_lo, s_hi)) =
                    witness_signed_bounds_at(cx, block, *src, src_bits, depth + 1, skip_param)
                {
                    lo = lo.max(s_lo);
                    hi = hi.min(s_hi);
                }
            }
        } else if matches!(cx.table.int_info(*from), Some((false, _))) {
            if let Some(c) = cx.const_unsigned(*src) {
                let sv = sign_extend(c & width_max(from_bits), from_bits);
                lo = lo.max(sv);
                hi = hi.min(sv);
            }
        }
    } else if cx.def_kind(p).is_none() && depth < 6 && skip_param != Some(p) {
        if let Some((p_lo, p_hi)) = witness_signed_param_bounds(cx, block, p, from_bits, depth) {
            lo = lo.max(p_lo);
            hi = hi.min(p_hi);
        }
    }

    // 2. Dominating signed comparisons on `p`.
    refine_signed_bounds_from_dominators(
        cx, block, p, from_bits, depth, skip_param, &mut lo, &mut hi,
    );
    (lo <= hi).then_some((lo, hi))
}

#[expect(
    clippy::too_many_arguments,
    reason = "helper split out of witness_signed_bounds_at to stay under line limit"
)]
fn refine_signed_bounds_from_dominators(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    p: ValueId,
    from_bits: u32,
    depth: u8,
    skip_param: Option<ValueId>,
    lo: &mut i128,
    hi: &mut i128,
) {
    let const_signed = |val: ValueId| -> Option<i128> {
        let pv = cx.peel(val);
        let OpKind::Const(ConstTree::Scalar { bits: raw, width }) = cx.def_kind(pv)? else {
            return None;
        };
        Some(sign_extend(mask(*raw, width.bytes()), from_bits))
    };
    let other_signed = |at_blk: RBlockId, other: ValueId| -> Option<(i128, i128)> {
        if let Some(c) = const_signed(other) {
            return Some((c, c));
        }
        if depth < MAX_EVAL_DEPTH && !same_ssa_value(cx, other, p, 0) {
            return witness_signed_bounds_at(cx, at_blk, other, from_bits, depth + 1, skip_param);
        }
        None
    };
    let observe_cmp = |at_blk: RBlockId,
                       expected: bool,
                       bop: BinaryOp,
                       l: ValueId,
                       r: ValueId,
                       ty: TypeId,
                       lo: &mut i128,
                       hi: &mut i128| {
        if cx.table.int_info(ty) != Some((true, from_bits)) {
            return;
        }
        let p_base = peel_signed_int(cx, p, from_bits);
        let l_is_p = same_ssa_value(cx, peel_signed_int(cx, l, from_bits), p_base, 0);
        let r_is_p = same_ssa_value(cx, peel_signed_int(cx, r, from_bits), p_base, 0);
        match (expected, bop) {
            (true, BinaryOp::Ge) | (false, BinaryOp::Lt) if l_is_p => {
                if let Some((ol, _)) = other_signed(at_blk, r) {
                    *lo = (*lo).max(ol);
                }
            }
            (true, BinaryOp::Gt) | (false, BinaryOp::Le) if l_is_p => {
                if let Some((ol, _)) = other_signed(at_blk, r) {
                    if let Some(b) = ol.checked_add(1) {
                        *lo = (*lo).max(b);
                    }
                }
            }
            (true, BinaryOp::Le) | (false, BinaryOp::Gt) if r_is_p => {
                if let Some((ol, _)) = other_signed(at_blk, l) {
                    *lo = (*lo).max(ol);
                }
            }
            (true, BinaryOp::Lt) | (false, BinaryOp::Ge) if r_is_p => {
                if let Some((ol, _)) = other_signed(at_blk, l) {
                    if let Some(b) = ol.checked_add(1) {
                        *lo = (*lo).max(b);
                    }
                }
            }
            (true, BinaryOp::Lt) | (false, BinaryOp::Ge) if l_is_p => {
                if let Some((_, oh)) = other_signed(at_blk, r) {
                    if let Some(b) = oh.checked_sub(1) {
                        *hi = (*hi).min(b);
                    }
                }
            }
            (true, BinaryOp::Le) | (false, BinaryOp::Gt) if l_is_p => {
                if let Some((_, oh)) = other_signed(at_blk, r) {
                    *hi = (*hi).min(oh);
                }
            }
            (true, BinaryOp::Gt) | (false, BinaryOp::Le) if r_is_p => {
                if let Some((_, oh)) = other_signed(at_blk, l) {
                    if let Some(b) = oh.checked_sub(1) {
                        *hi = (*hi).min(b);
                    }
                }
            }
            (true, BinaryOp::Ge) | (false, BinaryOp::Lt) if r_is_p => {
                if let Some((_, oh)) = other_signed(at_blk, l) {
                    *hi = (*hi).min(oh);
                }
            }
            (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
                let ob = if l_is_p {
                    other_signed(at_blk, r)
                } else if r_is_p {
                    other_signed(at_blk, l)
                } else {
                    None
                };
                if let Some((ol, oh)) = ob {
                    *lo = (*lo).max(ol);
                    *hi = (*hi).min(oh);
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
                    observe_cmp(block, *expected, *bop, *l, *r, *ty, lo, hi);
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
                                observe_cmp(block, expected, *bop, *l, *r, *ty, lo, hi);
                            }
                        }
                    }
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }
}

fn expand_signed_loop_backedges(
    cx: &WitnessCheckCx<'_>,
    pblk: RBlockId,
    p: ValueId,
    backedges: Vec<(RBlockId, ValueId)>,
) -> Vec<(RBlockId, RBlockId, ValueId)> {
    let mut flat_backedges: Vec<(RBlockId, RBlockId, ValueId)> = Vec::new();
    let mut work: Vec<(RBlockId, RBlockId, ValueId)> = backedges
        .into_iter()
        .map(|(pr, arg)| (pr, pblk, arg))
        .collect();
    let mut seen_merges: BTreeSet<ValueId> = BTreeSet::new();
    let mut expansions = 0usize;
    while let Some((pr, edge_target, arg)) = work.pop() {
        let ap = cx.peel(arg);
        if same_ssa_value(cx, ap, p, 0) {
            continue;
        }
        if expansions < 16 {
            if let Some((mpblk, mpos)) = cx.def_use().param_site(ap).filter(|(b, _)| b.0 != 0) {
                let mpreds: Vec<RBlockId> = cx.cfg().preds[mpblk]
                    .iter()
                    .copied()
                    .filter(|&mpr| cx.cfg().doms.is_reachable(mpr))
                    .collect();
                if !mpreds.is_empty()
                    && !mpreds
                        .iter()
                        .any(|&mpr| cx.cfg().doms.dominates(mpblk, mpr))
                    && seen_merges.insert(ap)
                {
                    expansions += 1;
                    let mut ok = true;
                    let mut arms = Vec::new();
                    for mpr in mpreds {
                        for (t, args) in cx.func.blocks[mpr].term.edges() {
                            if t == mpblk {
                                if let Some(&ma) = args.get(mpos) {
                                    arms.push((mpr, mpblk, ma));
                                } else {
                                    ok = false;
                                }
                            }
                        }
                    }
                    if ok && !arms.is_empty() {
                        work.extend(arms);
                        continue;
                    }
                }
            }
        }
        flat_backedges.push((pr, edge_target, arg));
    }
    flat_backedges
}

fn witness_signed_param_bounds(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    p: ValueId,
    from_bits: u32,
    depth: u8,
) -> Option<(i128, i128)> {
    let (pblk, pos) = cx.def_use().param_site(p).filter(|(b, _)| b.0 != 0)?;
    let preds: Vec<RBlockId> = cx.cfg().preds[pblk]
        .iter()
        .copied()
        .filter(|&pr| cx.cfg().doms.is_reachable(pr))
        .collect();
    if preds.is_empty() {
        return None;
    }
    let const_signed = |val: ValueId| -> Option<i128> {
        let pv = cx.peel(val);
        let OpKind::Const(ConstTree::Scalar { bits: raw, width }) = cx.def_kind(pv)? else {
            return None;
        };
        Some(sign_extend(mask(*raw, width.bytes()), from_bits))
    };
    if !preds.iter().any(|&pr| cx.cfg().doms.dominates(pblk, pr)) {
        // Acyclic signed merge parameter (intersecting each incoming arm with its switch-edge
        // condition, e.g. `rem_euclid`'s `if r < 0 { r + m } else { r }`).
        let mut joined: Option<(i128, i128)> = None;
        for &pr in &preds {
            for (target, args) in cx.func.blocks[pr].term.edges() {
                if target != pblk {
                    continue;
                }
                let &arg = args.get(pos)?;
                let mut ab = witness_signed_bounds_at(cx, pr, arg, from_bits, depth + 1, Some(p))?;
                let edge_b =
                    signed_bounds_from_switch_edge(cx, pr, pblk, arg, from_bits, depth + 1);
                let ilo = ab.0.max(edge_b.0);
                let ihi = ab.1.min(edge_b.1);
                if ilo <= ihi {
                    ab = (ilo, ihi);
                }
                joined = Some(match joined {
                    None => ab,
                    Some((lo, hi)) => (lo.min(ab.0), hi.max(ab.1)),
                });
            }
        }
        return joined;
    }
    if !cx.cfg().doms.dominates(pblk, block) {
        return None;
    }
    let (min_signed, max_signed) = if from_bits >= 128 {
        (i128::MIN, i128::MAX)
    } else {
        let half = 1i128 << (from_bits - 1);
        (-half, half - 1)
    };
    let mut entry: Option<(i128, i128)> = None;
    let mut backedges: Vec<(RBlockId, ValueId)> = Vec::new();
    for &pr in &preds {
        let is_back = cx.cfg().doms.dominates(pblk, pr);
        for (target, args) in cx.func.blocks[pr].term.edges() {
            if target != pblk {
                continue;
            }
            let &arg = args.get(pos)?;
            if is_back {
                backedges.push((pr, arg));
            } else {
                let mut ab = witness_signed_bounds_at(cx, pr, arg, from_bits, depth + 1, Some(p))?;
                let edge_b =
                    signed_bounds_from_switch_edge(cx, pr, pblk, arg, from_bits, depth + 1);
                let ilo = ab.0.max(edge_b.0);
                let ihi = ab.1.min(edge_b.1);
                if ilo <= ihi {
                    ab = (ilo, ihi);
                }
                entry = Some(match entry {
                    None => ab,
                    Some((lo, hi)) => (lo.min(ab.0), hi.max(ab.1)),
                });
            }
        }
    }
    let (mut lo_bound, mut hi_bound) = entry?;
    if backedges.is_empty() {
        return None;
    }
    // Expand backedge arguments through acyclic inner-merge `BlockParam`s (keeping each arm's
    // true CFG target `edge_target` for `signed_bounds_from_switch_edge`).
    let flat_backedges = expand_signed_loop_backedges(cx, pblk, p, backedges);
    let signed_p_bounds_on_edge = |pr: RBlockId, edge_target: RBlockId| -> (i128, i128) {
        let (mut plo, mut phi) = witness_signed_bounds_at(cx, pr, p, from_bits, depth + 1, Some(p))
            .unwrap_or((min_signed, max_signed));
        let (elo, ehi) =
            signed_bounds_from_switch_edge(cx, pr, edge_target, p, from_bits, depth + 1);
        let ilo = plo.max(elo);
        let ihi = phi.min(ehi);
        if ilo <= ihi {
            plo = ilo;
            phi = ihi;
        }
        (plo, phi)
    };
    for (pr, edge_target, arg) in flat_backedges {
        let ap = peel_signed_int(cx, arg, from_bits);
        if same_ssa_value(cx, ap, p, 0) {
            continue;
        }
        // Case 1: upward signed step `p + k` (`k >= 1`) with dominating upper bound `p <= guard_hi`
        // preventing signed overflow (`guard_hi + k <= max_signed`).
        let add_pair = match cx.def_kind(ap) {
            Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) if cx.table.int_info(*ty) == Some((true, from_bits)) => Some((*l, *r)),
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
                }) if cx.table.int_info(*ty) == Some((true, from_bits)) => Some((*l, *r)),
                _ => None,
            },
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 2
                    && cx.table.int_info(cx.func.values[ap].ty) == Some((true, from_bits))
                    && cx.table.int_info(cx.func.values[args[0]].ty) == Some((true, from_bits))
                    && cx.table.int_info(cx.func.values[args[1]].ty) == Some((true, from_bits))
                    && cx
                        .interns
                        .and_then(|i| i.str(*name))
                        .is_some_and(|n| matches!(n, "wrapping_add" | "unchecked_add")) =>
            {
                Some((args[0], args[1]))
            }
            _ => None,
        };
        if let Some((l, r)) = add_pair {
            let lp = peel_signed_int(cx, l, from_bits);
            let rp = peel_signed_int(cx, r, from_bits);
            let step_val = if same_ssa_value(cx, lp, p, 0) {
                Some(r)
            } else if same_ssa_value(cx, rp, p, 0) {
                Some(l)
            } else {
                None
            };
            if let Some(step_val) = step_val {
                let step = const_signed(step_val)
                    .or_else(|| {
                        witness_signed_bounds_at(cx, pr, step_val, from_bits, depth + 1, Some(p))
                            .and_then(|(s_lo, s_hi)| (s_lo >= 1).then_some(s_hi))
                    })
                    .filter(|&k| k >= 1);
                if let Some(step) = step {
                    let (_, guard_hi) = signed_p_bounds_on_edge(pr, edge_target);
                    if let Some(next_hi) = guard_hi.checked_add(step).filter(|&s| s <= max_signed) {
                        hi_bound = hi_bound.max(next_hi);
                        continue;
                    }
                }
            }
        }
        // Case 2: downward signed step `p - k` (`k >= 1`) with dominating lower bound `p >= guard_lo`
        // preventing signed underflow (`guard_lo - k >= min_signed`).
        let sub_pair = match cx.def_kind(ap) {
            Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            }) if cx.table.int_info(*ty) == Some((true, from_bits)) => Some((*l, *r)),
            Some(OpKind::Field {
                base,
                variant: None,
                field: 0,
            }) => match cx.def_kind(cx.peel(*base)) {
                Some(OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l,
                    r,
                    ty,
                }) if cx.table.int_info(*ty) == Some((true, from_bits)) => Some((*l, *r)),
                _ => None,
            },
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 2
                    && cx.table.int_info(cx.func.values[ap].ty) == Some((true, from_bits))
                    && cx.table.int_info(cx.func.values[args[0]].ty) == Some((true, from_bits))
                    && cx.table.int_info(cx.func.values[args[1]].ty) == Some((true, from_bits))
                    && cx
                        .interns
                        .and_then(|i| i.str(*name))
                        .is_some_and(|n| matches!(n, "wrapping_sub" | "unchecked_sub")) =>
            {
                Some((args[0], args[1]))
            }
            _ => None,
        };
        if let Some((l, r)) = sub_pair {
            if same_ssa_value(cx, peel_signed_int(cx, l, from_bits), p, 0) {
                let step_bounds = const_signed(r)
                    .map(|k| (k, k))
                    .or_else(|| witness_signed_bounds_at(cx, pr, r, from_bits, depth + 1, Some(p)))
                    .filter(|&(s_lo, _)| s_lo >= 1);
                if let Some((step_lo, step_hi)) = step_bounds {
                    let (guard_lo, guard_hi) = signed_p_bounds_on_edge(pr, edge_target);
                    if let Some(next_lo) =
                        guard_lo.checked_sub(step_hi).filter(|&s| s >= min_signed)
                    {
                        lo_bound = lo_bound.min(next_lo);
                        if guard_hi < max_signed {
                            hi_bound = hi_bound.max(guard_hi.saturating_sub(step_lo));
                        } else {
                            hi_bound = max_signed;
                        }
                        continue;
                    }
                }
            }
        }
        // Case 3: constant or independently-bounded backedge (e.g. reset to `1`).
        let mut ab = witness_signed_bounds_at(cx, pr, arg, from_bits, depth + 1, Some(p))?;
        let edge_b = signed_bounds_from_switch_edge(cx, pr, edge_target, arg, from_bits, depth + 1);
        let ilo = ab.0.max(edge_b.0);
        let ihi = ab.1.min(edge_b.1);
        if ilo <= ihi {
            ab = (ilo, ihi);
        }
        if ab == (min_signed, max_signed) {
            return None;
        }
        lo_bound = lo_bound.min(ab.0);
        hi_bound = hi_bound.max(ab.1);
    }
    (lo_bound <= hi_bound && (lo_bound > min_signed || hi_bound < max_signed))
        .then_some((lo_bound, hi_bound))
}

fn signed_bounds_from_switch_edge(
    cx: &WitnessCheckCx<'_>,
    pred: RBlockId,
    target: RBlockId,
    v: ValueId,
    from_bits: u32,
    depth: u8,
) -> (i128, i128) {
    let (min_signed, max_signed) = if from_bits >= 128 {
        (i128::MIN, i128::MAX)
    } else {
        let half = 1i128 << (from_bits - 1);
        (-half, half - 1)
    };
    let RTerm::Switch {
        scrut,
        scrut_ty,
        cases,
        default,
    } = &cx.func.blocks[pred].term
    else {
        return (min_signed, max_signed);
    };
    let is_bool_scrut = matches!(
        cx.table.get(cx.table.peeled(*scrut_ty)).map(|d| &d.kind),
        Some(TypeKind::Bool)
    );
    let mut entering: Vec<Option<u128>> = cases
        .iter()
        .filter(|c| c.target.block == target)
        .map(|c| Some(c.value))
        .collect();
    if default.block == target {
        entering.push(None);
    }
    let expected = match entering.as_slice() {
        [Some(0)] => Some(false),
        [Some(1)] => Some(true),
        [None] if !cases.is_empty() && cases.iter().all(|c| c.value == 0) => Some(true),
        [None] if is_bool_scrut && !cases.is_empty() && cases.iter().all(|c| c.value == 1) => {
            Some(false)
        }
        _ => None,
    };
    let Some(expected) = expected else {
        return (min_signed, max_signed);
    };
    let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*scrut)) else {
        return (min_signed, max_signed);
    };
    if cx.table.int_info(*ty) != Some((true, from_bits)) {
        return (min_signed, max_signed);
    }
    let p = cx.peel(v);
    let other_signed = |other: ValueId| -> Option<(i128, i128)> {
        let po = cx.peel(other);
        if let Some(OpKind::Const(ConstTree::Scalar { bits: raw, width })) = cx.def_kind(po) {
            let c = sign_extend(mask(*raw, width.bytes()), from_bits);
            return Some((c, c));
        }
        if depth < MAX_EVAL_DEPTH && !same_ssa_value(cx, other, p, 0) {
            return witness_signed_bounds_at(cx, pred, other, from_bits, depth + 1, None);
        }
        None
    };
    let mut lo = min_signed;
    let mut hi = max_signed;
    match (expected, *bop) {
        (true, BinaryOp::Ge) | (false, BinaryOp::Lt) if same_ssa_value(cx, *l, p, 0) => {
            if let Some((ol, _)) = other_signed(*r) {
                lo = lo.max(ol);
            }
        }
        (true, BinaryOp::Gt) | (false, BinaryOp::Le) if same_ssa_value(cx, *l, p, 0) => {
            if let Some((ol, _)) = other_signed(*r) {
                if let Some(b) = ol.checked_add(1) {
                    lo = lo.max(b);
                }
            }
        }
        (true, BinaryOp::Le) | (false, BinaryOp::Gt) if same_ssa_value(cx, *r, p, 0) => {
            if let Some((ol, _)) = other_signed(*l) {
                lo = lo.max(ol);
            }
        }
        (true, BinaryOp::Lt) | (false, BinaryOp::Ge) if same_ssa_value(cx, *r, p, 0) => {
            if let Some((ol, _)) = other_signed(*l) {
                if let Some(b) = ol.checked_add(1) {
                    lo = lo.max(b);
                }
            }
        }
        (true, BinaryOp::Lt) | (false, BinaryOp::Ge) if same_ssa_value(cx, *l, p, 0) => {
            if let Some((_, oh)) = other_signed(*r) {
                if let Some(b) = oh.checked_sub(1) {
                    hi = hi.min(b);
                }
            }
        }
        (true, BinaryOp::Le) | (false, BinaryOp::Gt) if same_ssa_value(cx, *l, p, 0) => {
            if let Some((_, oh)) = other_signed(*r) {
                hi = hi.min(oh);
            }
        }
        (true, BinaryOp::Gt) | (false, BinaryOp::Le) if same_ssa_value(cx, *r, p, 0) => {
            if let Some((_, oh)) = other_signed(*l) {
                if let Some(b) = oh.checked_sub(1) {
                    hi = hi.min(b);
                }
            }
        }
        (true, BinaryOp::Ge) | (false, BinaryOp::Lt) if same_ssa_value(cx, *r, p, 0) => {
            if let Some((_, oh)) = other_signed(*l) {
                hi = hi.min(oh);
            }
        }
        (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
            let ob = if same_ssa_value(cx, *l, p, 0) {
                other_signed(*r)
            } else if same_ssa_value(cx, *r, p, 0) {
                other_signed(*l)
            } else {
                None
            };
            if let Some((ol, oh)) = ob {
                lo = lo.max(ol);
                hi = hi.min(oh);
            }
        }
        _ => {}
    }
    (lo, hi)
}

fn witness_signed_nonneg_bounds_at(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    v: ValueId,
    from_bits: u32,
) -> Option<(u128, u128)> {
    let (lo, hi) = witness_signed_bounds_at(cx, block, v, from_bits, 0, None)?;
    if lo >= 0 && lo <= hi {
        Some((u128::try_from(lo).ok()?, u128::try_from(hi).ok()?))
    } else {
        None
    }
}

fn witness_vec_has_dominating_push(eval: EvalCx<'_>, len_val: ValueId) -> bool {
    let cx = eval.cx;
    let key = cx.peel(len_val);
    if let Some(&cached) = cx.vec_dom_push_cache.borrow().get(&key) {
        return cached;
    }
    let res = compute_vec_has_dominating_push(eval, len_val);
    cx.vec_dom_push_cache.borrow_mut().insert(key, res);
    res
}

fn compute_vec_has_dominating_push(eval: EvalCx<'_>, len_val: ValueId) -> bool {
    let cx = eval.cx;
    let Some(read_loc) = len_snapshot_site(cx, len_val) else {
        return false;
    };
    let Some(target_root) = vec_container_root(cx, len_val) else {
        return false;
    };
    let (target_vec_ty, target_elem_def, is_plain_slice) = witness_vec_len_meta(cx, len_val);
    let check = VecLenCheck {
        allow_monotone_push: true,
        target_root: Some(&target_root),
        target_vec_ty,
        target_elem_def,
        is_plain_slice,
    };
    let mut cur = Some(read_loc.block);
    while let Some(b) = cur {
        let limit = if b == read_loc.block {
            read_loc.index
        } else {
            usize::MAX
        };
        for (oi, op) in cx.func.blocks[b].all_ops().enumerate() {
            if oi >= limit {
                break;
            }
            let pushed_vec = match &op.kind {
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecPush
                            | StandardOperation::VecPushMut
                            | StandardOperation::NativeVecPush
                            | StandardOperation::NativeVecPushMut,
                        ),
                    args,
                    ..
                } => args.first().copied(),
                OpKind::NativeVec(nv) => match nv.action {
                    mires_jir_ssa::repr::NativeVecAction::Push { vec, .. }
                    | mires_jir_ssa::repr::NativeVecAction::PushMut { vec, .. } => Some(vec),
                    _ => None,
                },
                OpKind::SoaVec(soa) => match soa.action {
                    mires_jir_ssa::repr::SoaVecAction::Push { vec, .. }
                    | mires_jir_ssa::repr::SoaVecAction::PushMut { vec, .. } => Some(vec),
                    _ => None,
                },
                _ => None,
            };
            if let Some(a0) = pushed_vec {
                if let Some(push_root) = vec_container_root_of_ref(cx, a0) {
                    if same_vec_container_root(cx, &push_root, &target_root)
                        && cx.memory_preserved_between(
                            OpLoc {
                                block: b,
                                index: oi,
                            },
                            read_loc,
                            MemoryCheckMode::VecOrSliceLen(check),
                            eval.arena_facts,
                        )
                    {
                        return true;
                    }
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }
    false
}

fn eval_return_vec_len_bounds(
    eval: EvalCx<'_>,
    block: RBlockId,
    args: &[ValueId],
    ret_len: &ReturnVecLen,
    bits: u32,
    depth: u8,
) -> (u128, u128) {
    let max = width_max(bits);
    if depth >= MAX_EVAL_DEPTH {
        return (0, max);
    }
    match ret_len {
        ReturnVecLen::Const(c) => {
            let v = (*c).min(max);
            (v, v)
        }
        ReturnVecLen::Param(pi) => args
            .get(*pi)
            .and_then(|&a| witness_bounds_at_depth(eval, block, a, depth + 1))
            .map_or((0, max), |(lo, hi)| (lo.min(max), hi.min(max))),
        ReturnVecLen::ParamSliceLen(pi) => args.get(*pi).map_or((0, max), |&s| {
            witness_slice_len_bounds_at(eval, block, s, bits, depth + 1)
        }),
        ReturnVecLen::OneShlParam { bits: sb, .. } => {
            let hi = if *sb >= 2 && *sb <= bits {
                1u128 << (*sb - 1)
            } else {
                max
            };
            (1.min(hi), hi)
        }
        ReturnVecLen::CondBoolParam {
            cond_param,
            when_true,
            when_false,
        } => {
            if let Some(&cond) = args.get(*cond_param) {
                if let Some(OpKind::Const(ConstTree::Scalar { bits: cb, .. })) =
                    eval.cx.def_kind(eval.cx.peel(cond))
                {
                    let branch = if *cb != 0 { when_true } else { when_false };
                    return eval_return_vec_len_bounds(eval, block, args, branch, bits, depth + 1);
                }
            }
            let t = eval_return_vec_len_bounds(eval, block, args, when_true, bits, depth + 1);
            let f = eval_return_vec_len_bounds(eval, block, args, when_false, bits, depth + 1);
            (t.0.min(f.0), t.1.max(f.1))
        }
    }
}

fn bounds_from_vec_origin(
    eval: EvalCx<'_>,
    block: RBlockId,
    origin: WitnessVecLen,
    bits: u32,
    depth: u8,
) -> (u128, u128) {
    let max = width_max(bits);
    match origin {
        WitnessVecLen::Const(c) => {
            let v = c.min(max);
            (v, v)
        }
        WitnessVecLen::Dynamic(n) => {
            if depth < MAX_EVAL_DEPTH {
                witness_bounds_at_depth(eval, block, n, depth + 1)
                    .map_or((0, max), |(lo, hi)| (lo.min(max), hi.min(max)))
            } else {
                (0, max)
            }
        }
        WitnessVecLen::SliceOf(s) => {
            if depth < MAX_EVAL_DEPTH {
                witness_slice_len_bounds_at(eval, block, s, bits, depth + 1)
            } else {
                (0, max)
            }
        }
        WitnessVecLen::OneShl { bits: sb, .. } => {
            let hi = if sb >= 2 && sb <= bits {
                1u128 << (sb - 1)
            } else {
                max
            };
            (1.min(hi), hi)
        }
    }
}

fn witness_vec_len_bounds_at(
    eval: EvalCx<'_>,
    block: RBlockId,
    len_val: ValueId,
    vec_ty: Option<TypeId>,
    bits: u32,
    depth: u8,
) -> (u128, u128) {
    let cx = eval.cx;
    let max = width_max(bits);
    let mut lo = 0u128;
    let mut hi = vec_ty
        .and_then(|vt| witness_vec_len_max(cx, vt, bits))
        .unwrap_or(max);

    if let Some(origin_lo) = resolve_container_len_origin(cx, eval.arena_facts, len_val, true) {
        let (olo, _) = bounds_from_vec_origin(eval, block, origin_lo, bits, depth);
        lo = lo.max(olo);
    }
    if let Some(origin_eq) = resolve_container_len_origin(cx, eval.arena_facts, len_val, false) {
        let (olo, ohi) = bounds_from_vec_origin(eval, block, origin_eq, bits, depth);
        lo = lo.max(olo);
        hi = hi.min(ohi);
    } else if let Some(af) = eval.arena_facts {
        // Handle `ReturnVecLen::CondBoolParam` when the condition isn't constant.
        if let Some(root) = vec_container_root(cx, len_val) {
            let call_and_loc: Option<(ValueId, OpLoc)> = match (root.base, root.steps.as_slice()) {
                (super::value_equiv::VecContainerBase::Value(v), []) => {
                    def_op_loc(cx, cx.peel(v)).map(|loc| (cx.peel(v), loc))
                }
                (super::value_equiv::VecContainerBase::Cell(cid), []) => {
                    let mut unique = None;
                    let mut multi = false;
                    for (bid, blk) in cx.func.blocks.iter_enumerated() {
                        for (oi, op) in blk.all_ops().enumerate() {
                            if let OpKind::CellStore { cell, v } = &op.kind {
                                if *cell == cid {
                                    if unique.is_some() {
                                        multi = true;
                                        break;
                                    }
                                    unique = Some((
                                        cx.peel(*v),
                                        OpLoc {
                                            block: bid,
                                            index: oi,
                                        },
                                    ));
                                }
                            }
                        }
                        if multi {
                            break;
                        }
                    }
                    if multi {
                        None
                    } else {
                        unique
                    }
                }
                _ => None,
            };
            if let Some((call_val, init_loc)) = call_and_loc {
                if let Some(OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    semantic: CallSemantic::Ordinary,
                    args,
                    ..
                }) = cx.def_kind(call_val)
                {
                    if let Some(ret_len) = af.return_vec_len.get(item) {
                        if let Some(read_loc) = len_snapshot_site(cx, len_val) {
                            let (tv, te, ps) = witness_vec_len_meta(cx, len_val);
                            let check_lo = VecLenCheck {
                                allow_monotone_push: true,
                                target_root: Some(&root),
                                target_vec_ty: tv,
                                target_elem_def: te,
                                is_plain_slice: ps,
                            };
                            if cx.memory_preserved_between(
                                init_loc,
                                read_loc,
                                MemoryCheckMode::VecOrSliceLen(check_lo),
                                eval.arena_facts,
                            ) {
                                let (rlo, rhi) = eval_return_vec_len_bounds(
                                    eval, block, args, ret_len, bits, depth,
                                );
                                lo = lo.max(rlo);
                                let check_eq = VecLenCheck {
                                    allow_monotone_push: false,
                                    ..check_lo
                                };
                                if cx.memory_preserved_between(
                                    init_loc,
                                    read_loc,
                                    MemoryCheckMode::VecOrSliceLen(check_eq),
                                    eval.arena_facts,
                                ) {
                                    hi = hi.min(rhi);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if lo == 0 && witness_vec_has_dominating_push(eval, len_val) {
        lo = 1;
    }
    if lo == 0 {
        if let Some(af) = eval.arena_facts {
            if !af.nonempty_adt_slice_fields.is_empty()
                && adt_slice_field_of_len(
                    cx.func,
                    cx.table,
                    cx.interns,
                    &|v| cx.def_kind(v),
                    len_val,
                )
                .is_some_and(|key| af.nonempty_adt_slice_fields.contains(&key))
            {
                lo = 1;
            }
        }
    }
    (lo.min(hi), hi)
}

fn array_pointer_length(cx: &WitnessCheckCx<'_>, ty: TypeId) -> Option<u64> {
    let pointee = cx.table.pointee(ty)?;
    match &cx.table.get(cx.table.peeled(pointee))?.kind {
        TypeKind::Array { length, .. } => Some(*length),
        _ => None,
    }
}

fn slice_explicit_len_val(
    cx: &WitnessCheckCx<'_>,
    cur: ValueId,
    cur_ty: TypeId,
) -> Option<ValueId> {
    match cx.def_kind(cur) {
        Some(OpKind::SliceView { len, .. }) if range::is_slice_pointer(cx.table, cur_ty) => {
            Some(*len)
        }
        Some(OpKind::Aggregate { ty, fields, .. })
            if fields.len() == 2 && range::is_slice_pointer(cx.table, *ty) =>
        {
            Some(fields[1])
        }
        Some(OpKind::Intrinsic { name, args, .. })
            if args.len() == 2
                && range::is_slice_pointer(cx.table, cur_ty)
                && cx
                    .interns
                    .is_some_and(|i| i.str(*name) == Some("aggregate_raw_ptr")) =>
        {
            Some(args[1])
        }
        Some(OpKind::Call {
            callee:
                RCallee::Runtime {
                    member,
                    sysroot: true,
                },
            semantic: CallSemantic::RawParts,
            args,
            ..
        }) if args.len() == 2
            && range::is_slice_pointer(cx.table, cur_ty)
            && cx
                .interns
                .is_none_or(|i| i.str(*member) == Some("slice_from_parts")) =>
        {
            Some(args[1])
        }
        _ => None,
    }
}

fn slice_param_len_bounds(
    eval: EvalCx<'_>,
    cur: ValueId,
    bits: u32,
    depth: u8,
) -> Option<(u128, u128)> {
    let cx = eval.cx;
    let (pblk, pos) = cx.def_use().param_site(cur).filter(|(b, _)| b.0 != 0)?;
    let mut joined: Option<(u128, u128)> = None;
    for &pred in &cx.cfg().preds[pblk] {
        if !cx.cfg().doms.is_reachable(pred) {
            continue;
        }
        for (target, args) in cx.func.blocks[pred].term.edges() {
            if target != pblk {
                continue;
            }
            let &arg = args.get(pos)?;
            let arg_p = cx.peel(arg);
            if arg_p == cur {
                continue;
            }
            let ab = witness_slice_len_bounds_at(eval, pred, arg_p, bits, depth + 1);
            joined = Some(match joined {
                None => ab,
                Some((lo, hi)) => (lo.min(ab.0), hi.max(ab.1)),
            });
        }
    }
    joined
}

fn witness_slice_len_bounds_at(
    eval: EvalCx<'_>,
    block: RBlockId,
    slice: ValueId,
    bits: u32,
    depth: u8,
) -> (u128, u128) {
    let cx = eval.cx;
    let key = BoundsMemoKey::SliceLen {
        block,
        slice: cx.peel(slice),
        bits,
        skip_loop_param: eval.skip_loop_param,
        skip_all_loop_params: eval.skip_all_loop_params,
    };
    let enter = cx.bounds_memo.borrow_mut().enter(key, depth);
    let frame_idx = match enter {
        MemoEnter::Hit(BoundsMemoVal::SliceLen(res)) => return res,
        MemoEnter::Hit(_) | MemoEnter::Cycle => return (0, width_max(bits)),
        MemoEnter::Compute { frame_idx } => frame_idx,
    };
    let res = compute_slice_len_bounds_at(eval, block, slice, bits, depth);
    cx.bounds_memo
        .borrow_mut()
        .exit(key, frame_idx, depth, BoundsMemoVal::SliceLen(res));
    res
}

fn compute_slice_len_bounds_at(
    eval: EvalCx<'_>,
    block: RBlockId,
    slice: ValueId,
    bits: u32,
    depth: u8,
) -> (u128, u128) {
    let cx = eval.cx;
    let max = width_max(bits);
    let mut cur = cx.peel(slice);
    let mut trim = 0u128;
    let sub_trim = |(lo, hi): (u128, u128), t: u128| {
        (lo.saturating_sub(t).min(max), hi.saturating_sub(t).min(max))
    };

    for _ in 0..8 {
        let Some(cur_ty) = cx.func.values.get(cur).map(|d| d.ty) else {
            break;
        };
        let meta_hi = witness_slice_metadata_max(cx, cur, bits).unwrap_or(max);
        if let Some(len_v) = slice_explicit_len_val(cx, cur, cur_ty) {
            let b = if depth < MAX_EVAL_DEPTH {
                witness_bounds_at_depth(eval, block, len_v, depth + 1).unwrap_or((0, meta_hi))
            } else {
                (0, meta_hi)
            };
            let (lo, hi) = sub_trim(b, trim);
            return (lo.min(meta_hi), hi.min(meta_hi));
        }
        match cx.def_kind(cur) {
            Some(OpKind::Const(ConstTree::StaticSlice { length, .. })) => {
                let v = u128::from(*length).saturating_sub(trim).min(max);
                return (v, v);
            }
            Some(OpKind::Const(ConstTree::Slice(items))) => {
                let v = (items.len() as u128).saturating_sub(trim).min(max);
                return (v, v);
            }
            Some(OpKind::Const(ConstTree::Global {
                target: GlobalReference::Static(stat),
                offset: 0,
            })) => {
                if let Some(&len) = eval
                    .arena_facts
                    .and_then(|af| af.static_array_lens.get(&stat.definition))
                {
                    let v = len.saturating_sub(trim).min(max);
                    return (v, v);
                }
                break;
            }
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 1
                    && cx.interns.is_some_and(|i| {
                        matches!(i.str(*name), Some("transmute" | "transmute_unchecked"))
                    })
                    && range::same_slice_or_str_pointer(
                        cx.table,
                        cur_ty,
                        cx.func.values[args[0]].ty,
                    ) =>
            {
                cur = cx.peel(args[0]);
            }
            Some(OpKind::Call {
                callee:
                    RCallee::Runtime {
                        member,
                        sysroot: true,
                    },
                semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
                args,
                ..
            }) if args.len() == 1
                && range::same_slice_or_str_pointer(
                    cx.table,
                    cur_ty,
                    cx.func.values[args[0]].ty,
                )
                && cx
                    .interns
                    .is_none_or(|i| i.str(*member) == Some("byte_slice_ref")) =>
            {
                cur = cx.peel(args[0]);
            }
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecAsSlice
                        | StandardOperation::NativeVecAsSlice
                        | StandardOperation::VecAsMutSlice
                        | StandardOperation::NativeVecAsMutSlice,
                    ),
                args,
                ..
            }) if !args.is_empty() => {
                let vec_ty = cx
                    .table
                    .pointee(cx.func.values[args[0]].ty)
                    .unwrap_or(cx.func.values[args[0]].ty);
                let vb =
                    witness_vec_as_slice_bounds(eval, block, cur, args[0], vec_ty, bits, depth);
                let (lo, hi) = sub_trim(vb, trim);
                return (lo.min(meta_hi), hi.min(meta_hi));
            }
            Some(OpKind::NativeVec(_) | OpKind::SoaVec(_)) => {
                let vec_arg = match cx.def_kind(cur) {
                    Some(OpKind::NativeVec(nv))
                        if matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                                | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                        ) =>
                    {
                        nv.action.vec_recv()
                    }
                    Some(OpKind::SoaVec(soa))
                        if matches!(
                            soa.action,
                            mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                                | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                        ) =>
                    {
                        soa.action.vec_recv()
                    }
                    _ => None,
                };
                if let Some(vec_arg) = vec_arg {
                    let vec_ty = cx
                        .table
                        .pointee(cx.func.values[vec_arg].ty)
                        .unwrap_or(cx.func.values[vec_arg].ty);
                    let vb =
                        witness_vec_as_slice_bounds(eval, block, cur, vec_arg, vec_ty, bits, depth);
                    let (lo, hi) = sub_trim(vb, trim);
                    return (lo.min(meta_hi), hi.min(meta_hi));
                }
                break;
            }
            Some(
                OpKind::BorrowView {
                    root: Root::Value(source),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(source),
                    path,
                    ..
                },
            ) => match path.as_slice() {
                [Proj::Deref] => cur = cx.peel(*source),
                [Proj::Deref, Proj::Subslice {
                    from,
                    to,
                    from_end: false,
                }] => {
                    let v = u128::from(to.saturating_sub(*from))
                        .saturating_sub(trim)
                        .min(max);
                    return (v, v);
                }
                [Proj::Deref, Proj::Subslice {
                    from,
                    to,
                    from_end: true,
                }] => {
                    let Some(next) = trim.checked_add(u128::from(*from) + u128::from(*to)) else {
                        return (0, max);
                    };
                    trim = next;
                    cur = cx.peel(*source);
                }
                _ => break,
            },
            Some(OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: source,
                from,
                to,
            }) if range::is_slice_pointer(cx.table, *to) => {
                if let Some(arr_len) = array_pointer_length(cx, *from) {
                    let v = u128::from(arr_len).saturating_sub(trim).min(max);
                    return (v, v);
                }
                if range::same_slice_or_str_pointer(cx.table, *to, *from) {
                    cur = cx.peel(*source);
                    continue;
                }
                break;
            }
            Some(OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::Transmute,
                v: source,
                from,
                to,
            }) if range::same_slice_or_str_pointer(cx.table, *to, *from) => {
                cur = cx.peel(*source);
            }
            Some(OpKind::Field {
                base,
                variant,
                field,
            }) if range::is_slice_pointer(cx.table, cur_ty) => {
                let base_p = cx.peel(*base);
                if let Some(OpKind::Aggregate {
                    variant: agg_v,
                    active_field: None,
                    fields,
                    ..
                }) = cx.def_kind(base_p)
                {
                    if variant.unwrap_or(0) == *agg_v
                        && !witness_aggregate_field_is_mutated(cx, base_p, *field)
                    {
                        if let Some(&fv) = fields.get(*field as usize) {
                            if range::same_slice_or_str_pointer(
                                cx.table,
                                cur_ty,
                                cx.func.values[fv].ty,
                            ) {
                                cur = cx.peel(fv);
                                continue;
                            }
                        }
                    }
                }
                break;
            }
            None if depth < 2 && range::is_slice_pointer(cx.table, cur_ty) => {
                if let Some(j) = slice_param_len_bounds(eval, cur, bits, depth) {
                    return sub_trim(j, trim);
                }
                break;
            }
            _ => break,
        }
    }

    let hi = witness_slice_metadata_max(cx, cur, bits)
        .unwrap_or(max)
        .saturating_sub(trim);
    let mut lo = 0u128;
    if trim == 0 {
        if let Some(af) = eval.arena_facts {
            if !af.nonempty_adt_slice_fields.is_empty()
                && adt_slice_field_of_slice(cx.func, cx.table, cx.interns, &|v| cx.def_kind(v), cur)
                    .is_some_and(|key| af.nonempty_adt_slice_fields.contains(&key))
            {
                lo = 1.min(hi);
            }
        }
    }
    (lo, hi)
}

fn witness_vec_as_slice_bounds(
    eval: EvalCx<'_>,
    block: RBlockId,
    slice_call: ValueId,
    vec_arg: ValueId,
    vec_ty: TypeId,
    bits: u32,
    depth: u8,
) -> (u128, u128) {
    let cx = eval.cx;
    let max = width_max(bits);
    let mut lo = 0u128;
    let mut hi = witness_vec_len_max(cx, vec_ty, bits).unwrap_or(max);
    let Some(read_loc) = def_op_loc(cx, slice_call) else {
        return (lo, hi);
    };
    let Some(root) = vec_container_root(cx, vec_arg) else {
        return (lo, hi);
    };
    let elem_def = global_vec_elem_ty(cx.table, vec_ty).and_then(|e| {
        match &cx.table.get(cx.table.peeled(e))?.kind {
            TypeKind::Adt { def, .. } => Some(*def),
            _ => None,
        }
    });
    let check_preserved = |init_loc: OpLoc, allow_monotone_push: bool| {
        cx.memory_preserved_between(
            init_loc,
            read_loc,
            MemoryCheckMode::VecOrSliceLen(VecLenCheck {
                allow_monotone_push,
                target_root: Some(&root),
                target_vec_ty: Some(vec_ty),
                target_elem_def: elem_def,
                is_plain_slice: false,
            }),
            eval.arena_facts,
        )
    };

    // Unboxed SSA Vec or unique dominating CellStore.
    let init_info: Option<(ValueId, OpLoc)> = match (root.base, root.steps.as_slice()) {
        (super::value_equiv::VecContainerBase::Value(v), []) => {
            def_op_loc(cx, cx.peel(v)).map(|loc| (cx.peel(v), loc))
        }
        (super::value_equiv::VecContainerBase::Cell(cid), []) => {
            let mut unique = None;
            let mut multi = false;
            for (bid, blk) in cx.func.blocks.iter_enumerated() {
                for (oi, op) in blk.all_ops().enumerate() {
                    if let OpKind::CellStore { cell, v } = &op.kind {
                        if *cell == cid {
                            if unique.is_some() {
                                multi = true;
                                break;
                            }
                            unique = Some((
                                cx.peel(*v),
                                OpLoc {
                                    block: bid,
                                    index: oi,
                                },
                            ));
                        }
                    }
                }
                if multi {
                    break;
                }
            }
            if multi {
                None
            } else {
                unique
            }
        }
        _ => None,
    };

    if let Some((ctor_v, init_loc)) = init_info {
        if let Some(origin) = super::value_equiv::witness_vec_ctor_len(cx, eval.arena_facts, ctor_v)
        {
            if check_preserved(init_loc, true) {
                let (olo, ohi) = bounds_from_vec_origin(eval, block, origin, bits, depth);
                lo = lo.max(olo);
                if check_preserved(init_loc, false) {
                    hi = hi.min(ohi);
                }
            }
        } else if let (
            Some(af),
            Some(OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic: CallSemantic::Ordinary,
                args,
                ..
            }),
        ) = (eval.arena_facts, cx.def_kind(ctor_v))
        {
            if let Some(ret_len) = af.return_vec_len.get(item) {
                if check_preserved(init_loc, true) {
                    let (rlo, rhi) =
                        eval_return_vec_len_bounds(eval, block, args, ret_len, bits, depth);
                    lo = lo.max(rlo);
                    if check_preserved(init_loc, false) {
                        hi = hi.min(rhi);
                    }
                }
            }
        }
    }

    // Dominating `VecPush` on the same container with no intervening shrinking mutation.
    if lo == 0 {
        let mut cur = Some(read_loc.block);
        'dom: while let Some(b) = cur {
            let limit = if b == read_loc.block {
                read_loc.index
            } else {
                usize::MAX
            };
            for (oi, op) in cx.func.blocks[b].all_ops().enumerate() {
                if oi >= limit {
                    break;
                }
                let pushed_vec = match &op.kind {
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::VecPush
                                | StandardOperation::VecPushMut
                                | StandardOperation::NativeVecPush
                                | StandardOperation::NativeVecPushMut,
                            ),
                        args,
                        ..
                    } => args.first().copied(),
                    OpKind::NativeVec(nv) => match nv.action {
                        mires_jir_ssa::repr::NativeVecAction::Push { vec, .. }
                        | mires_jir_ssa::repr::NativeVecAction::PushMut { vec, .. } => Some(vec),
                        _ => None,
                    },
                    OpKind::SoaVec(soa) => match soa.action {
                        mires_jir_ssa::repr::SoaVecAction::Push { vec, .. }
                        | mires_jir_ssa::repr::SoaVecAction::PushMut { vec, .. } => Some(vec),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(a0) = pushed_vec {
                    if let Some(pr) = vec_container_root_of_ref(cx, a0) {
                        if same_vec_container_root(cx, &pr, &root)
                            && check_preserved(
                                OpLoc {
                                    block: b,
                                    index: oi,
                                },
                                true,
                            )
                        {
                            lo = 1;
                            break 'dom;
                        }
                    }
                }
            }
            cur = cx.cfg().doms.idom[b];
        }
    }
    (lo.min(hi), hi)
}

fn bounds_from_field_op(
    eval: EvalCx<'_>,
    block: RBlockId,
    p: ValueId,
    (base, variant, field): (ValueId, Option<u32>, u32),
    bits: u32,
    depth: u8,
) -> (u128, u128) {
    let cx = eval.cx;
    let max = width_max(bits);
    let mut out = (0u128, max);
    let recurse = |val: ValueId| -> Option<(u128, u128)> {
        if depth >= MAX_EVAL_DEPTH {
            cx.const_unsigned(val).map(|c| (c, c))
        } else {
            witness_bounds_at_depth(eval, block, val, depth + 1)
        }
    };
    let base_p = cx.peel(base);
    let base_ty = cx.func.values[base].ty;
    let is_transparent_int_field = variant.is_none()
        && cx
            .table
            .transparent_field(base_ty)
            .is_some_and(|tf| tf.field.0 == field)
        && cx.unsigned_bits(base) == Some(bits);
    if is_transparent_int_field && is_unsigned_nonzero_ty(cx, base_ty) {
        out = intersect_bounds(out, (1, max));
    }
    if variant.is_none()
        && cx
            .interns
            .is_some_and(|i| is_vec_len_field(cx.table, i, base_ty, field))
    {
        out = intersect_bounds(
            out,
            witness_vec_len_bounds_at(eval, block, p, Some(base_ty), bits, depth),
        );
    }
    if let Some(niche) = niche_field_valid_range(cx, base_ty, variant, field, bits) {
        out = intersect_bounds(out, niche);
    }
    match cx.def_kind(base_p) {
        Some(OpKind::Aggregate {
            variant: agg_v,
            fields,
            ..
        }) if variant.unwrap_or(0) == *agg_v
            && !witness_aggregate_field_is_mutated(cx, base_p, field) =>
        {
            if let Some(&fv) = fields.get(field as usize) {
                if let Some(fb) = recurse(fv) {
                    out = intersect_bounds(out, fb);
                }
            }
        }
        Some(OpKind::Const(tree)) if !witness_aggregate_field_is_mutated(cx, base_p, field) => {
            let items = match (tree, variant) {
                (ConstTree::Aggregate(items), None) => Some(items.as_slice()),
                (
                    ConstTree::Variant {
                        variant: cv,
                        fields,
                    },
                    Some(v),
                ) if cv.0 == v => Some(fields.as_slice()),
                (
                    ConstTree::Variant {
                        variant: cv,
                        fields,
                    },
                    None,
                ) if cv.0 == 0 => Some(fields.as_slice()),
                _ => None,
            };
            if let Some(ConstTree::Scalar { bits: raw, width }) =
                items.and_then(|it| it.get(field as usize))
            {
                let v = mask(*raw, width.bytes()).min(max);
                out = intersect_bounds(out, (v, v));
            }
        }
        _ => {
            if is_transparent_int_field {
                if let Some(bb) = recurse(base) {
                    out = intersect_bounds(out, bb);
                }
            }
        }
    }
    out
}

fn bounds_from_deref_op(
    eval: EvalCx<'_>,
    block: RBlockId,
    p: ValueId,
    ptr: ValueId,
    bits: u32,
    depth: u8,
) -> (u128, u128) {
    let cx = eval.cx;
    let max = width_max(bits);
    let mut out = (0u128, max);
    if let Some(lut) = witness_const_lut_bounds(eval, ptr, max) {
        out = intersect_bounds(out, lut);
    }
    if let Some(OpKind::BorrowView { root, path, .. }) = cx.def_kind(cx.peel(ptr)) {
        if let Some(niche) = niche_deref_valid_range(cx, *root, path, bits) {
            out = intersect_bounds(out, niche);
        }
        if let Some(i) = cx.interns {
            if let Some((
                Proj::Field {
                    field: len_field, ..
                },
                prefix,
            )) = path.split_last()
            {
                let mut cur_ty = match *root {
                    Root::Cell(c) => cx.func.cells.get(c).map(|d| d.ty),
                    Root::Value(v) => cx.func.values.get(v).map(|d| d.ty),
                };
                for step in prefix {
                    cur_ty = match (cur_ty, step) {
                        (Some(t), Proj::Deref) => cx.table.pointee(t),
                        (Some(_), Proj::Field { ty, .. }) => Some(*ty),
                        _ => None,
                    };
                }
                if let Some(vty) = cur_ty.filter(|&t| {
                    is_direct_global_vec_ty(cx.table, t)
                        && is_vec_len_field(cx.table, i, t, *len_field)
                }) {
                    out = intersect_bounds(
                        out,
                        witness_vec_len_bounds_at(eval, block, p, Some(vty), bits, depth),
                    );
                }
            }
        }
    }
    out
}

fn bounds_from_def(
    eval: EvalCx<'_>,
    block: RBlockId,
    p: ValueId,
    bits: u32,
    depth: u8,
) -> (u128, u128) {
    let cx = eval.cx;
    let max = width_max(bits);
    let mut out = (0u128, max);
    let recurse = |val: ValueId| -> Option<(u128, u128)> {
        if depth >= MAX_EVAL_DEPTH {
            cx.const_unsigned(val).map(|c| (c, c))
        } else {
            witness_bounds_at_depth(eval, block, val, depth + 1)
        }
    };

    // Unwrap `Field(0)` of `*WithOverflow`.
    if let Some(OpKind::Field {
        base,
        variant: None,
        field: 0,
    }) = cx.def_kind(p)
    {
        if let Some(OpKind::Binary { op, l, r, ty }) = cx.def_kind(cx.peel(*base)) {
            let mapped = match op {
                BinaryOp::AddWithOverflow => Some(BinaryOp::Add),
                BinaryOp::SubWithOverflow => Some(BinaryOp::Sub),
                BinaryOp::MulWithOverflow => Some(BinaryOp::Mul),
                _ => None,
            };
            if let Some(bin_op) = mapped {
                if cx.table.int_info(*ty) == Some((false, bits)) {
                    if let Some(b) = bounds_from_binary(
                        eval,
                        block,
                        BinEvalOp {
                            op: bin_op,
                            l: *l,
                            r: *r,
                            ty: *ty,
                            bits,
                        },
                        depth,
                    ) {
                        out = intersect_bounds(out, b);
                    }
                    return out;
                }
            }
        }
    }

    match cx.def_kind(p) {
        Some(OpKind::Binary { op, l, r, ty }) => {
            if let Some(b) = bounds_from_binary(
                eval,
                block,
                BinEvalOp {
                    op: *op,
                    l: *l,
                    r: *r,
                    ty: *ty,
                    bits,
                },
                depth,
            ) {
                out = intersect_bounds(out, b);
            }
        }
        Some(OpKind::Intrinsic { name, args, .. }) => {
            if let Some(b) = bounds_from_intrinsic(eval, block, *name, args, bits, depth) {
                out = intersect_bounds(out, b);
            }
        }
        Some(OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ..
        }) => {
            let sb = witness_slice_len_bounds_at(eval, block, *slice, bits, depth);
            out = intersect_bounds(out, sb);
            if let Ok(len) = peel_witness_slice_source(cx, *slice) {
                if !same_ssa_value(cx, len, p, 0) {
                    if let Some(lb) = recurse(len) {
                        out = intersect_bounds(out, lb);
                    }
                }
            }
            let vb = witness_vec_len_bounds_at(eval, block, p, None, bits, depth);
            out = intersect_bounds(out, vb);
        }
        Some(OpKind::NativeVec(nv)) => {
            if let mires_jir_ssa::repr::NativeVecAction::Len { vec } = nv.action {
                let vec_ty = cx
                    .table
                    .pointee(cx.func.values[vec].ty)
                    .unwrap_or(cx.func.values[vec].ty);
                out = intersect_bounds(
                    out,
                    witness_vec_len_bounds_at(eval, block, p, Some(vec_ty), bits, depth),
                );
            }
        }
        Some(OpKind::Call { semantic, args, .. }) => match semantic {
            CallSemantic::Standard(StandardOperation::VecLen) if !args.is_empty() => {
                let vec_ty = cx
                    .table
                    .pointee(cx.func.values[args[0]].ty)
                    .unwrap_or(cx.func.values[args[0]].ty);
                out = intersect_bounds(
                    out,
                    witness_vec_len_bounds_at(eval, block, p, Some(vec_ty), bits, depth),
                );
            }
            CallSemantic::Standard(
                StandardOperation::StrLen
                | StandardOperation::StringLen
                | StandardOperation::NativeStrLen,
            ) if bits >= 2 => {
                out = intersect_bounds(out, (0, width_max(bits - 1)));
                if let Some(af) = eval.arena_facts {
                    if !af.nonempty_adt_slice_fields.is_empty()
                        && adt_slice_field_of_len(
                            cx.func,
                            cx.table,
                            cx.interns,
                            &|v| cx.def_kind(v),
                            p,
                        )
                        .is_some_and(|key| af.nonempty_adt_slice_fields.contains(&key))
                    {
                        out = intersect_bounds(out, (1, out.1));
                    }
                }
            }
            CallSemantic::Host(_)
                if bits >= 32
                    && cx.interns.is_some_and(|i| {
                        classify_pure_js_string_op(cx.func, cx.table, i, semantic, args, Some(p))
                            == Some(PureJsStringOp::Len)
                    }) =>
            {
                out = intersect_bounds(out, (0, width_max(bits - 1)));
            }
            _ => {}
        },
        Some(OpKind::Field {
            base,
            variant,
            field,
        }) => {
            out = intersect_bounds(
                out,
                bounds_from_field_op(eval, block, p, (*base, *variant, *field), bits, depth),
            );
        }
        Some(OpKind::Deref(ptr)) => {
            out = intersect_bounds(out, bounds_from_deref_op(eval, block, p, *ptr, bits, depth));
        }
        Some(OpKind::Cast {
            kind: kind @ (CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype),
            v: src,
            from,
            ..
        }) => {
            if matches!(kind, CastKind::Transmute | CastKind::Subtype) {
                if cx.table.int_info(*from) == Some((false, bits)) {
                    if let Some(sb) = recurse(*src) {
                        out = intersect_bounds(out, sb);
                    }
                }
            } else if matches!(
                cx.table.get(cx.table.peeled(*from)).map(|d| &d.kind),
                Some(TypeKind::Bool)
            ) {
                out = intersect_bounds(out, (0, 1u128.min(max)));
            } else if let Some((false, from_bits)) = cx.table.int_info(*from) {
                out = intersect_bounds(out, (0, width_max(from_bits).min(max)));
                if let Some((slo, shi)) = recurse(*src) {
                    if shi <= max {
                        out = intersect_bounds(out, (slo, shi));
                    }
                }
            } else if let Some((true, from_bits)) = cx.table.int_info(*from) {
                if let Some((slo, shi)) =
                    witness_signed_nonneg_bounds_at(cx, block, *src, from_bits)
                {
                    if shi <= max {
                        out = intersect_bounds(out, (slo, shi));
                    }
                }
            }
        }
        None if depth < MAX_EVAL_DEPTH => {
            if let Some(pb) = bounds_from_param(eval, block, p, bits, depth) {
                out = intersect_bounds(out, pb);
            }
        }
        _ => {}
    }
    out
}

fn bounds_from_intrinsic(
    eval: EvalCx<'_>,
    block: RBlockId,
    name: crate::jir::interns::StrId,
    args: &[ValueId],
    bits: u32,
    depth: u8,
) -> Option<(u128, u128)> {
    let cx = eval.cx;
    let max = width_max(bits);
    let iname = cx.interns.and_then(|i| i.str(name))?;
    if matches!(
        iname,
        "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "ctpop"
    ) {
        return Some((0, 128u128.min(max)));
    }
    if args.len() != 2 || cx.unsigned_bits(args[0]) != Some(bits) {
        return None;
    }
    let ty = cx.func.values[args[0]].ty;
    let mapped_bin = match iname {
        "wrapping_add" | "unchecked_add" => Some(BinaryOp::Add),
        "wrapping_sub" | "unchecked_sub" => Some(BinaryOp::Sub),
        "wrapping_mul" | "unchecked_mul" => Some(BinaryOp::Mul),
        "unchecked_div" | "exact_div" => Some(BinaryOp::Div),
        "unchecked_rem" => Some(BinaryOp::Rem),
        "unchecked_shl" => Some(BinaryOp::Shl),
        "unchecked_shr" => Some(BinaryOp::Shr),
        "disjoint_bitor" => Some(BinaryOp::BitOr),
        _ => None,
    };
    if let Some(op) = mapped_bin {
        return bounds_from_binary(
            eval,
            block,
            BinEvalOp {
                op,
                l: args[0],
                r: args[1],
                ty,
                bits,
            },
            depth,
        );
    }
    if cx.unsigned_bits(args[1]) != Some(bits) || depth >= MAX_EVAL_DEPTH {
        return None;
    }
    let (l_lo, l_hi) = witness_bounds_at_depth(eval, block, args[0], depth + 1)?;
    let (r_lo, r_hi) = witness_bounds_at_depth(eval, block, args[1], depth + 1)?;
    match iname {
        "saturating_add" => Some((
            l_lo.saturating_add(r_lo).min(max),
            l_hi.saturating_add(r_hi).min(max),
        )),
        "saturating_sub" => Some((l_lo.saturating_sub(r_hi), l_hi.saturating_sub(r_lo))),
        "integer_min" => Some((l_lo.min(r_lo), l_hi.min(r_hi))),
        "integer_max" => Some((l_lo.max(r_lo), l_hi.max(r_hi))),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct BinEvalOp {
    op: BinaryOp,
    l: ValueId,
    r: ValueId,
    ty: TypeId,
    bits: u32,
}

fn peel_wrapping_unsigned_const(cx: &WitnessCheckCx<'_>, v: ValueId, bits: u32) -> (ValueId, u128) {
    let max = width_max(bits);
    let mut cur = cx.peel(v);
    let mut off = 0u128;
    for _ in 0..8 {
        let bin = match cx.def_kind(cur) {
            Some(OpKind::Binary {
                op:
                    op @ (BinaryOp::Add
                    | BinaryOp::AddUnchecked
                    | BinaryOp::Sub
                    | BinaryOp::SubUnchecked),
                l,
                r,
                ty,
            }) if cx.table.int_info(*ty) == Some((false, bits)) => Some((*op, *l, *r)),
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
                }) if cx.table.int_info(*ty) == Some((false, bits)) => {
                    Some((BinaryOp::Add, *l, *r))
                }
                Some(OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l,
                    r,
                    ty,
                }) if cx.table.int_info(*ty) == Some((false, bits)) => {
                    Some((BinaryOp::Sub, *l, *r))
                }
                _ => None,
            },
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 2 && cx.unsigned_bits(cur) == Some(bits) =>
            {
                match cx.interns.and_then(|i| i.str(*name)) {
                    Some("wrapping_add" | "unchecked_add") => {
                        Some((BinaryOp::Add, args[0], args[1]))
                    }
                    Some("wrapping_sub" | "unchecked_sub") => {
                        Some((BinaryOp::Sub, args[0], args[1]))
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        match bin {
            Some((BinaryOp::Add | BinaryOp::AddUnchecked, l, r)) => {
                if let Some(c) = cx.const_unsigned(r) {
                    off = off.wrapping_add(c) & max;
                    cur = cx.peel(l);
                    continue;
                }
                if let Some(c) = cx.const_unsigned(l) {
                    off = off.wrapping_add(c) & max;
                    cur = cx.peel(r);
                    continue;
                }
            }
            Some((BinaryOp::Sub | BinaryOp::SubUnchecked, l, r)) => {
                if let Some(c) = cx.const_unsigned(r) {
                    off = off.wrapping_sub(c) & max;
                    cur = cx.peel(l);
                    continue;
                }
            }
            _ => {}
        }
        break;
    }
    (cur, off)
}

fn extract_wrapping_add_operands(
    cx: &WitnessCheckCx<'_>,
    v: ValueId,
    bits: u32,
) -> Option<(ValueId, ValueId)> {
    let p = cx.peel(v);
    match cx.def_kind(p) {
        Some(OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l,
            r,
            ty,
        }) if cx.table.int_info(*ty) == Some((false, bits)) => Some((*l, *r)),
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
            }) if cx.table.int_info(*ty) == Some((false, bits)) => Some((*l, *r)),
            _ => None,
        },
        Some(OpKind::Intrinsic { name, args, .. })
            if args.len() == 2
                && cx.unsigned_bits(p) == Some(bits)
                && cx
                    .interns
                    .and_then(|i| i.str(*name))
                    .is_some_and(|n| matches!(n, "wrapping_add" | "unchecked_add")) =>
        {
            Some((args[0], args[1]))
        }
        _ => None,
    }
}

fn is_even_unsigned(cx: &WitnessCheckCx<'_>, v: ValueId, depth: u8) -> bool {
    if depth >= 4 {
        return false;
    }
    let p = cx.peel(v);
    if let Some(c) = cx.const_unsigned(p) {
        return (c & 1) == 0;
    }
    match cx.def_kind(p) {
        Some(OpKind::Binary {
            op: BinaryOp::Mul | BinaryOp::MulUnchecked,
            l,
            r,
            ..
        }) => is_even_unsigned(cx, *l, depth + 1) || is_even_unsigned(cx, *r, depth + 1),
        Some(OpKind::Binary {
            op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
            r,
            ty,
            ..
        }) => cx
            .table
            .int_info(*ty)
            .and_then(|(signed, bits)| (!signed).then_some(bits))
            .and_then(|bits| witness_const_shift_amount(cx, *r, bits))
            .is_some_and(|s| s >= 1),
        Some(OpKind::Binary {
            op: BinaryOp::BitAnd,
            l,
            r,
            ..
        }) => is_even_unsigned(cx, *l, depth + 1) || is_even_unsigned(cx, *r, depth + 1),
        Some(OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked | BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ..
        }) => is_even_unsigned(cx, *l, depth + 1) && is_even_unsigned(cx, *r, depth + 1),
        _ => false,
    }
}

fn dominating_proves_le(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    lo_val: ValueId,
    hi_val: ValueId,
) -> Option<bool> {
    if same_ssa_value(cx, lo_val, hi_val, 0) {
        return Some(false);
    }
    let mut best: Option<bool> = None;
    let mut check_cmp = |expected: bool, bop: BinaryOp, l: ValueId, r: ValueId, ty: TypeId| {
        if !matches!(cx.table.int_info(ty), Some((false, _))) {
            return;
        }
        let strict = match (expected, bop) {
            (true, BinaryOp::Lt) | (false, BinaryOp::Ge)
                if same_ssa_value(cx, l, lo_val, 0) && same_ssa_value(cx, r, hi_val, 0) =>
            {
                Some(true)
            }
            (true, BinaryOp::Gt) | (false, BinaryOp::Le)
                if same_ssa_value(cx, r, lo_val, 0) && same_ssa_value(cx, l, hi_val, 0) =>
            {
                Some(true)
            }
            (true, BinaryOp::Le) | (false, BinaryOp::Gt)
                if same_ssa_value(cx, l, lo_val, 0) && same_ssa_value(cx, r, hi_val, 0) =>
            {
                Some(false)
            }
            (true, BinaryOp::Ge) | (false, BinaryOp::Lt)
                if same_ssa_value(cx, r, lo_val, 0) && same_ssa_value(cx, l, hi_val, 0) =>
            {
                Some(false)
            }
            (true, BinaryOp::Eq) | (false, BinaryOp::Ne)
                if (same_ssa_value(cx, l, lo_val, 0) && same_ssa_value(cx, r, hi_val, 0))
                    || (same_ssa_value(cx, r, lo_val, 0) && same_ssa_value(cx, l, hi_val, 0)) =>
            {
                Some(false)
            }
            _ => None,
        };
        if let Some(s) = strict {
            best = Some(best.is_some_and(|prev| prev) || s);
        }
    };
    let mut cur = Some(block);
    while let Some(b) = cur {
        for op in cx.func.blocks[b].all_ops() {
            if let OpKind::Assert { cond, expected, .. } = &op.kind {
                if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*cond)) {
                    check_cmp(*expected, *bop, *l, *r, *ty);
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
                                check_cmp(expected, *bop, *l, *r, *ty);
                            }
                        }
                    }
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }
    best
}

fn bounds_from_binary(
    eval: EvalCx<'_>,
    block: RBlockId,
    bin: BinEvalOp,
    depth: u8,
) -> Option<(u128, u128)> {
    let cx = eval.cx;
    let max = width_max(bin.bits);
    let recurse = |val: ValueId| -> Option<(u128, u128)> {
        if depth >= MAX_EVAL_DEPTH {
            cx.const_unsigned(val).map(|c| (c, c))
        } else {
            witness_bounds_at_depth(eval, block, val, depth + 1)
        }
    };
    let same_unsigned = cx.table.int_info(bin.ty) == Some((false, bin.bits));
    match bin.op {
        BinaryOp::BitAnd if same_unsigned => {
            let lb = recurse(bin.l).unwrap_or((0, max));
            let rb = recurse(bin.r).unwrap_or((0, max));
            let mut out = (0, lb.1.min(rb.1));
            let lut = match (cx.const_unsigned(bin.l), cx.const_unsigned(bin.r)) {
                (Some(m), None) => witness_const_lut_masked_bounds(eval, bin.r, m, max),
                (None, Some(m)) => witness_const_lut_masked_bounds(eval, bin.l, m, max),
                _ => None,
            };
            if let Some(lb_lut) = lut {
                out = intersect_bounds(out, lb_lut);
            }
            Some(out)
        }
        BinaryOp::BitOr if same_unsigned => {
            let (l_lo, l_hi) = recurse(bin.l)?;
            let (r_lo, r_hi) = recurse(bin.r)?;
            let lo = l_lo.max(r_lo);
            let hi = next_pow2_mask(l_hi.max(r_hi)).min(max);
            Some((lo.min(hi), hi))
        }
        BinaryOp::BitXor if same_unsigned => {
            if same_ssa_value(cx, bin.l, bin.r, 0) {
                return Some((0, 0));
            }
            let (l_lo, l_hi) = recurse(bin.l).unwrap_or((0, max));
            let (r_lo, r_hi) = recurse(bin.r).unwrap_or((0, max));
            if r_lo == 0 && r_hi == 0 {
                return Some((l_lo, l_hi));
            }
            if l_lo == 0 && l_hi == 0 {
                return Some((r_lo, r_hi));
            }
            let hi = next_pow2_mask(l_hi.max(r_hi)).min(max);
            Some((0, hi))
        }
        BinaryOp::Rem if same_unsigned => {
            let (_, l_hi) = recurse(bin.l).unwrap_or((0, max));
            let (r_lo, r_hi) = recurse(bin.r)?;
            if r_lo == 0 {
                return None;
            }
            let mut hi = (r_hi - 1).min(l_hi);
            if r_lo == r_hi && r_lo >= 2 && (r_lo & 1) == 0 && is_even_unsigned(cx, bin.l, 0) {
                hi = hi.min(r_lo - 2);
            }
            Some((0, hi))
        }
        BinaryOp::Div if same_unsigned => {
            let (l_lo, l_hi) = recurse(bin.l)?;
            let (r_lo, r_hi) = recurse(bin.r)?;
            if r_lo == 0 {
                return None;
            }
            Some((l_lo / r_hi, l_hi / r_lo))
        }
        BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            let (false, b) = cx.table.int_info(bin.ty)? else {
                return None;
            };
            let (l_lo, l_hi) = recurse(bin.l).unwrap_or((0, width_max(b)));
            if let Some(shift) = witness_const_shift_amount(cx, bin.r, b) {
                Some((l_lo >> shift, l_hi >> shift))
            } else {
                Some((0, l_hi))
            }
        }
        BinaryOp::Shl | BinaryOp::ShlUnchecked if same_unsigned => {
            if let Some(shift) = witness_const_shift_amount(cx, bin.r, bin.bits) {
                if let Some((l_lo, l_hi)) = recurse(bin.l) {
                    if l_hi <= (max >> shift) {
                        return Some((l_lo << shift, l_hi << shift));
                    }
                }
            }
            if cx.const_unsigned(bin.l) == Some(1) && bin.bits >= 2 {
                return Some((1, 1u128 << (bin.bits - 1)));
            }
            None
        }
        BinaryOp::Add | BinaryOp::AddUnchecked if same_unsigned => {
            let (l_lo, l_hi) = recurse(bin.l)?;
            let (r_lo, r_hi) = recurse(bin.r)?;
            let hi = l_hi.checked_add(r_hi).filter(|&s| s <= max)?;
            let lo = l_lo.saturating_add(r_lo).min(hi);
            Some((lo, hi))
        }
        BinaryOp::Mul | BinaryOp::MulUnchecked if same_unsigned => {
            if cx.const_unsigned(bin.l) == Some(0) || cx.const_unsigned(bin.r) == Some(0) {
                return Some((0, 0));
            }
            let (l_lo, l_hi) = recurse(bin.l)?;
            let (r_lo, r_hi) = recurse(bin.r)?;
            let hi = l_hi.checked_mul(r_hi).filter(|&m| m <= max)?;
            let lo = l_lo.saturating_mul(r_lo).min(hi);
            Some((lo, hi))
        }
        BinaryOp::Sub | BinaryOp::SubUnchecked if same_unsigned => {
            // Same-base wrapping cancellation in Z / 2^W Z: `(base + c1) - (base + c2)`.
            let (wl_base, wl_off) = peel_wrapping_unsigned_const(cx, bin.l, bin.bits);
            let (wr_base, wr_off) = peel_wrapping_unsigned_const(cx, bin.r, bin.bits);
            if same_ssa_value(cx, wl_base, wr_base, 0) {
                let diff = wl_off.wrapping_sub(wr_off) & max;
                return Some((diff, diff));
            }
            // `(r + x) - r` -> bounds(x).
            if let Some((al, ar)) = extract_wrapping_add_operands(cx, bin.l, bin.bits) {
                if same_ssa_value(cx, al, bin.r, 0) {
                    if let Some(xb) = recurse(ar) {
                        return Some(xb);
                    }
                }
                if same_ssa_value(cx, ar, bin.r, 0) {
                    if let Some(xb) = recurse(al) {
                        return Some(xb);
                    }
                }
            }
            let (l_lo, l_hi) = recurse(bin.l)?;
            let (r_lo, r_hi) = recurse(bin.r)?;
            if l_lo >= r_hi {
                return Some((l_lo - r_hi, l_hi - r_lo));
            }
            if l_hi >= r_lo {
                if let Some(strict) = dominating_proves_le(cx, block, bin.r, bin.l) {
                    let lo = if strict && l_hi > r_lo { 1 } else { 0 };
                    return Some((lo, l_hi - r_lo));
                }
            }
            None
        }
        _ => None,
    }
}

fn apply_ne_exclusions(lo: &mut u128, hi: &mut u128, ne_vals: &[u128]) {
    if ne_vals.is_empty() || *lo > *hi {
        return;
    }
    let mut excl: BTreeSet<u128> = BTreeSet::new();
    for &c in ne_vals {
        excl.insert(c);
    }
    while *lo < *hi && excl.contains(lo) {
        *lo += 1;
    }
    while *lo < *hi && excl.contains(hi) {
        *hi -= 1;
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum MinMaxKind {
    Min,
    Max,
}

/// Classifies `val` as `Some(MinMaxKind::Min)` if `val == integer_min(a, b)` with `p` as one
/// argument (`val <= p`), `Some(MinMaxKind::Max)` if `val == integer_max(a, b)` with `p` as one
/// argument (`p <= val`), or `None` otherwise.
fn witness_min_max_of(
    cx: &WitnessCheckCx<'_>,
    val: ValueId,
    p: ValueId,
    bits: u32,
) -> Option<MinMaxKind> {
    let vp = cx.peel(val);
    if cx.unsigned_bits(vp) != Some(bits) {
        return None;
    }
    let OpKind::Intrinsic { name, args, .. } = cx.def_kind(vp)? else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let kind = match cx.interns.and_then(|i| i.str(*name))? {
        "integer_min" => MinMaxKind::Min,
        "integer_max" => MinMaxKind::Max,
        _ => return None,
    };
    if same_ssa_value(cx, args[0], p, 0) || same_ssa_value(cx, args[1], p, 0) {
        Some(kind)
    } else {
        None
    }
}

struct MinMaxCmp {
    kind: MinMaxKind,
    q_on_left: bool,
    other: ValueId,
    bop: BinaryOp,
    expected: bool,
}

fn observe_min_max_cmp(
    cx: &WitnessCheckCx<'_>,
    cmp: MinMaxCmp,
    other_bounds: &impl Fn(ValueId) -> Option<(u128, u128)>,
    lo: &mut u128,
    hi: &mut u128,
) {
    let MinMaxCmp {
        kind,
        q_on_left,
        other,
        bop,
        expected,
    } = cmp;
    match kind {
        MinMaxKind::Min => match (expected, bop, q_on_left) {
            (true, BinaryOp::Ge, true)
            | (false, BinaryOp::Lt, true)
            | (true, BinaryOp::Le, false)
            | (false, BinaryOp::Gt, false)
            | (true, BinaryOp::Eq, _)
            | (false, BinaryOp::Ne, _) => {
                if let Some((ol, _)) = other_bounds(other) {
                    *lo = (*lo).max(ol);
                }
            }
            (true, BinaryOp::Gt, true)
            | (false, BinaryOp::Le, true)
            | (true, BinaryOp::Lt, false)
            | (false, BinaryOp::Ge, false) => {
                if let Some((ol, _)) = other_bounds(other) {
                    if let Some(b) = ol.checked_add(1) {
                        *lo = (*lo).max(b);
                    }
                }
            }
            (true, BinaryOp::Ne, _) | (false, BinaryOp::Eq, _)
                if cx.const_unsigned(other) == Some(0) =>
            {
                *lo = (*lo).max(1);
            }
            _ => {}
        },
        MinMaxKind::Max => match (expected, bop, q_on_left) {
            (true, BinaryOp::Le, true)
            | (false, BinaryOp::Gt, true)
            | (true, BinaryOp::Ge, false)
            | (false, BinaryOp::Lt, false)
            | (true, BinaryOp::Eq, _)
            | (false, BinaryOp::Ne, _) => {
                if let Some((_, oh)) = other_bounds(other) {
                    *hi = (*hi).min(oh);
                }
            }
            (true, BinaryOp::Lt, true)
            | (false, BinaryOp::Ge, true)
            | (true, BinaryOp::Gt, false)
            | (false, BinaryOp::Le, false) => {
                if let Some((_, oh)) = other_bounds(other) {
                    if let Some(b) = oh.checked_sub(1) {
                        *hi = (*hi).min(b);
                    }
                }
            }
            _ => {}
        },
    }
}

struct DomBoundsFacts {
    lo: u128,
    hi: u128,
    ne_vals: Vec<u128>,
    sub_lo_facts: Vec<(u128, u128)>,
    sub_ne_facts: Vec<(u128, u128)>,
}

/// Applies `!=` exclusions and deferred non-underflowing `(p - k)` lower-bound/disequality
/// reverse-transfer facts to `[lo, hi]` in a monotone fixpoint: once `lo >= k` is independently
/// established, `p - k` cannot underflow so `(p - k) >= l` implies `p >= l + k` and `(p - k) != c`
/// implies `p != c + k`.
fn apply_ne_and_sub_reverse(lo: &mut u128, hi: &mut u128, max: u128, dom: &mut DomBoundsFacts) {
    apply_ne_exclusions(lo, hi, &dom.ne_vals);
    if dom.sub_lo_facts.is_empty() && dom.sub_ne_facts.is_empty() {
        return;
    }
    let max_iters = dom.sub_lo_facts.len() + dom.sub_ne_facts.len() + 1;
    let mut applied_ne = vec![false; dom.sub_ne_facts.len()];
    for _ in 0..max_iters {
        let prev_lo = *lo;
        for &(k, sub_lo) in &dom.sub_lo_facts {
            if *lo >= k {
                if let Some(b) = sub_lo.checked_add(k).filter(|&b| b <= max) {
                    *lo = (*lo).max(b);
                }
            }
        }
        for (i, &(k, sub_ne)) in dom.sub_ne_facts.iter().enumerate() {
            if !applied_ne[i] && *lo >= k {
                applied_ne[i] = true;
                if let Some(excl) = sub_ne.checked_add(k).filter(|&e| e <= max) {
                    dom.ne_vals.push(excl);
                }
            }
        }
        if *lo > *hi {
            break;
        }
        apply_ne_exclusions(lo, hi, &dom.ne_vals);
        if *lo == prev_lo {
            break;
        }
    }
}

fn bounds_from_dominators(
    eval: EvalCx<'_>,
    block: RBlockId,
    p: ValueId,
    bits: u32,
    depth: u8,
) -> (u128, u128) {
    let max = width_max(bits);
    let mut dom = bounds_from_dominators_and_ne(eval, block, p, bits, depth);
    let mut lo = dom.lo;
    let mut hi = dom.hi;
    if lo <= hi {
        apply_ne_and_sub_reverse(&mut lo, &mut hi, max, &mut dom);
    }
    (lo, hi)
}

struct IndirectCmp {
    p: ValueId,
    p_is_len: bool,
    bits: u32,
    bop: BinaryOp,
    l: ValueId,
    r: ValueId,
    cmp_ty: TypeId,
    expected: bool,
}

fn observe_indirect_cmp(
    eval: EvalCx<'_>,
    cmp: IndirectCmp,
    other_bounds: &impl Fn(ValueId) -> Option<(u128, u128)>,
    lo: &mut u128,
    hi: &mut u128,
    sub_lo_facts: &mut Vec<(u128, u128)>,
    sub_ne_facts: &mut Vec<(u128, u128)>,
) {
    let IndirectCmp {
        p,
        p_is_len,
        bits,
        bop,
        l,
        r,
        cmp_ty,
        expected,
    } = cmp;
    let cx = eval.cx;
    if let Some(kind) = witness_min_max_of(cx, l, p, bits) {
        observe_min_max_cmp(
            cx,
            MinMaxCmp {
                kind,
                q_on_left: true,
                other: r,
                bop,
                expected,
            },
            other_bounds,
            lo,
            hi,
        );
        return;
    }
    if let Some(kind) = witness_min_max_of(cx, r, p, bits) {
        observe_min_max_cmp(
            cx,
            MinMaxCmp {
                kind,
                q_on_left: false,
                other: l,
                bop,
                expected,
            },
            other_bounds,
            lo,
            hi,
        );
        return;
    }
    // Reverse-transfer of unsigned wrapping subtraction `(p - k)` at width `bits`:
    // 1. Upper bound: if `(p - k) mod 2^bits <= u` with `k > 0` and `u + k <= 2^bits - 1`, then
    //    `p < k` would wrap to `>= 2^bits - k > u`, so unconditionally `p in [k, u + k]`.
    // 2. Lower bound / disequality: `(p - k) >= l` (or `!= c`) is recorded in `sub_lo_facts` /
    //    `sub_ne_facts` and applied ONLY after `p >= k` (no underflow) is independently proven.
    if cx.table.int_info(cmp_ty) == Some((false, bits)) {
        let max = width_max(bits);
        let p_peeled = super::value_equiv::peel_zero_offset_int(cx, p);
        let match_sub_k = |cand: ValueId| -> Option<u128> {
            let (sub_base, k, sub_bits) = super::value_equiv::extract_const_sub_peeled(cx, cand)?;
            (k > 0 && sub_bits == bits && same_ssa_value(cx, sub_base, p_peeled, 0)).then_some(k)
        };
        let check_sub_upper =
            |cand: ValueId, other: ValueId, strict: bool, lo: &mut u128, hi: &mut u128| {
                let Some(k) = match_sub_k(cand) else {
                    return;
                };
                let Some((_, oh)) = other_bounds(other) else {
                    return;
                };
                let u = if strict { oh.checked_sub(1) } else { Some(oh) };
                if let Some(sub_hi) = u.and_then(|u| u.checked_add(k)).filter(|&h| h <= max) {
                    *lo = (*lo).max(k);
                    *hi = (*hi).min(sub_hi);
                }
            };
        let check_sub_lower =
            |cand: ValueId, other: ValueId, strict: bool, sub_lo_facts: &mut Vec<(u128, u128)>| {
                let Some(k) = match_sub_k(cand) else {
                    return;
                };
                let Some((ol, _)) = other_bounds(other) else {
                    return;
                };
                let sub_lo = if strict { ol.checked_add(1) } else { Some(ol) };
                if let Some(sl) = sub_lo {
                    sub_lo_facts.push((k, sl));
                }
            };
        let check_sub_ne = |cand: ValueId, other: ValueId, sub_ne_facts: &mut Vec<(u128, u128)>| {
            let Some(k) = match_sub_k(cand) else {
                return;
            };
            if let Some(c) = cx.const_unsigned(other) {
                sub_ne_facts.push((k, c));
            }
        };
        match (expected, bop) {
            (true, BinaryOp::Lt) | (false, BinaryOp::Ge) => {
                check_sub_upper(l, r, true, lo, hi);
                check_sub_lower(r, l, true, sub_lo_facts);
            }
            (true, BinaryOp::Gt) | (false, BinaryOp::Le) => {
                check_sub_upper(r, l, true, lo, hi);
                check_sub_lower(l, r, true, sub_lo_facts);
            }
            (true, BinaryOp::Le) | (false, BinaryOp::Gt) => {
                check_sub_upper(l, r, false, lo, hi);
                check_sub_lower(r, l, false, sub_lo_facts);
            }
            (true, BinaryOp::Ge) | (false, BinaryOp::Lt) => {
                check_sub_upper(r, l, false, lo, hi);
                check_sub_lower(l, r, false, sub_lo_facts);
            }
            (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
                check_sub_upper(l, r, false, lo, hi);
                check_sub_upper(r, l, false, lo, hi);
                check_sub_lower(l, r, false, sub_lo_facts);
                check_sub_lower(r, l, false, sub_lo_facts);
            }
            (true, BinaryOp::Ne) | (false, BinaryOp::Eq) => {
                check_sub_ne(l, r, sub_ne_facts);
                check_sub_ne(r, l, sub_ne_facts);
            }
            _ => {}
        }
    }
    if !p_is_len {
        return;
    }
    for (cand, q_on_left, other) in [(l, true, r), (r, false, l)] {
        if cx.const_unsigned(cand).is_some() {
            continue;
        }
        // `same_length_value(cand, p)` certifies `cand <= p` (monotone pushes allowed between
        // snapshots), so lower bounds on `cand` transfer soundly to `p`.
        if same_length_value(cx, eval.arena_facts, cand, p) {
            observe_min_max_cmp(
                cx,
                MinMaxCmp {
                    kind: MinMaxKind::Min,
                    q_on_left,
                    other,
                    bop,
                    expected,
                },
                other_bounds,
                lo,
                hi,
            );
        }
        // `same_length_value(p, cand)` certifies `p <= cand`, so upper bounds on `cand` transfer
        // soundly to `p`.
        if same_length_value(cx, eval.arena_facts, p, cand) {
            observe_min_max_cmp(
                cx,
                MinMaxCmp {
                    kind: MinMaxKind::Max,
                    q_on_left,
                    other,
                    bop,
                    expected,
                },
                other_bounds,
                lo,
                hi,
            );
        }
    }
}

struct NonCmpSwitch<'a> {
    block: RBlockId,
    p: ValueId,
    p_zero_peeled: ValueId,
    p_is_len: bool,
    bits: u32,
    scrut: ValueId,
    cases: &'a [crate::jir::repr::SwitchCase],
    default_block: RBlockId,
}

fn observe_non_cmp_switch_arm(eval: EvalCx<'_>, sw: NonCmpSwitch<'_>, dom: &mut DomBoundsFacts) {
    let NonCmpSwitch {
        block: b,
        p,
        p_zero_peeled,
        p_is_len,
        bits,
        scrut,
        cases,
        default_block,
    } = sw;
    let cx = eval.cx;
    let max = width_max(bits);
    let case_bounds = || {
        let mut min_c = u128::MAX;
        let mut max_c = 0u128;
        let mut any = false;
        for c in cases {
            if c.target.block == b {
                min_c = min_c.min(c.value);
                max_c = max_c.max(c.value);
                any = true;
            }
        }
        any.then_some((min_c, max_c))
    };

    if same_ssa_value(cx, scrut, p, 0)
        || (cx.unsigned_bits(scrut) == Some(bits)
            && same_ssa_value(
                cx,
                super::value_equiv::peel_zero_offset_int(cx, scrut),
                p_zero_peeled,
                0,
            ))
    {
        if default_block != b {
            if let Some((min_c, max_c)) = case_bounds() {
                dom.lo = dom.lo.max(min_c);
                dom.hi = dom.hi.min(max_c);
            }
        } else if cases.iter().all(|c| c.target.block != b) {
            for c in cases {
                dom.ne_vals.push(c.value);
            }
        }
    } else if let Some((_, k, _)) = super::value_equiv::extract_const_sub_peeled(cx, scrut)
        .filter(|&(sb_v, k, sb)| k > 0 && sb == bits && same_ssa_value(cx, sb_v, p_zero_peeled, 0))
    {
        if default_block != b {
            if let Some((min_c, max_c)) = case_bounds() {
                dom.sub_lo_facts.push((k, min_c));
                if let Some(sub_hi) = max_c.checked_add(k).filter(|&h| h <= max) {
                    dom.lo = dom.lo.max(k);
                    dom.hi = dom.hi.min(sub_hi);
                }
            }
        } else if cases.iter().all(|c| c.target.block != b) {
            for c in cases {
                dom.sub_ne_facts.push((k, c.value));
            }
        }
    } else if let Some(kind) = witness_min_max_of(cx, scrut, p, bits).or_else(|| {
        (p_is_len
            && cx.const_unsigned(scrut).is_none()
            && same_length_value(cx, eval.arena_facts, scrut, p))
        .then_some(MinMaxKind::Min)
    }) {
        if default_block != b {
            if let Some((min_c, max_c)) = case_bounds() {
                match kind {
                    MinMaxKind::Min => dom.lo = dom.lo.max(min_c),
                    MinMaxKind::Max => dom.hi = dom.hi.min(max_c),
                }
            }
        } else if kind == MinMaxKind::Min && cases.iter().all(|c| c.target.block != b) {
            let mut q_lo = 0u128;
            let mut q_hi = max;
            let excl: Vec<u128> = cases.iter().map(|c| c.value).collect();
            apply_ne_exclusions(&mut q_lo, &mut q_hi, &excl);
            dom.lo = dom.lo.max(q_lo);
        }
    }
}

fn bounds_from_dominators_and_ne(
    eval: EvalCx<'_>,
    block: RBlockId,
    p: ValueId,
    bits: u32,
    depth: u8,
) -> DomBoundsFacts {
    let cx = eval.cx;
    let max = width_max(bits);
    let mut dom = DomBoundsFacts {
        lo: 0,
        hi: max,
        ne_vals: Vec::new(),
        sub_lo_facts: Vec::new(),
        sub_ne_facts: Vec::new(),
    };
    let p_is_len = is_length_like_expr(cx, p);
    let p_zero_peeled = super::value_equiv::peel_zero_offset_int(cx, p);

    let other_bounds = |at_blk: RBlockId, other: ValueId| -> Option<(u128, u128)> {
        if let Some(c) = cx.const_unsigned(other) {
            return Some((c, c));
        }
        if depth < MAX_EVAL_DEPTH && !same_ssa_value(cx, other, p, 0) {
            return witness_bounds_at_depth(eval, at_blk, other, depth + 1);
        }
        None
    };

    let observe_cmp =
        |at_blk: RBlockId, cond: ValueId, expected: bool, dom: &mut DomBoundsFacts| {
            let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(cond)) else {
                return;
            };
            if !matches!(cx.table.int_info(*ty), Some((false, _))) {
                return;
            }
            let same_width = cx.table.int_info(*ty) == Some((false, bits));
            let l_is_p = same_ssa_value(cx, *l, p, 0)
                || (same_width
                    && same_ssa_value(
                        cx,
                        super::value_equiv::peel_zero_offset_int(cx, *l),
                        p_zero_peeled,
                        0,
                    ));
            let r_is_p = !l_is_p
                && (same_ssa_value(cx, *r, p, 0)
                    || (same_width
                        && same_ssa_value(
                            cx,
                            super::value_equiv::peel_zero_offset_int(cx, *r),
                            p_zero_peeled,
                            0,
                        )));
            if !l_is_p && !r_is_p {
                observe_indirect_cmp(
                    eval,
                    IndirectCmp {
                        p,
                        p_is_len,
                        bits,
                        bop: *bop,
                        l: *l,
                        r: *r,
                        cmp_ty: *ty,
                        expected,
                    },
                    &|v| other_bounds(at_blk, v),
                    &mut dom.lo,
                    &mut dom.hi,
                    &mut dom.sub_lo_facts,
                    &mut dom.sub_ne_facts,
                );
                return;
            }
            match (expected, bop, l_is_p) {
                // Upper bounds on `p`:
                (true, BinaryOp::Lt, true) | (false, BinaryOp::Ge, true) => {
                    if let Some((_, oh)) = other_bounds(at_blk, *r) {
                        if let Some(b) = oh.checked_sub(1) {
                            dom.hi = dom.hi.min(b);
                        }
                    }
                }
                (true, BinaryOp::Gt, false) | (false, BinaryOp::Le, false) => {
                    if let Some((_, oh)) = other_bounds(at_blk, *l) {
                        if let Some(b) = oh.checked_sub(1) {
                            dom.hi = dom.hi.min(b);
                        }
                    }
                }
                (true, BinaryOp::Le, true) | (false, BinaryOp::Gt, true) => {
                    if let Some((_, oh)) = other_bounds(at_blk, *r) {
                        dom.hi = dom.hi.min(oh);
                    }
                }
                (true, BinaryOp::Ge, false) | (false, BinaryOp::Lt, false) => {
                    if let Some((_, oh)) = other_bounds(at_blk, *l) {
                        dom.hi = dom.hi.min(oh);
                    }
                }
                // Lower bounds on `p`:
                (true, BinaryOp::Ge, true) | (false, BinaryOp::Lt, true) => {
                    if let Some((ol, _)) = other_bounds(at_blk, *r) {
                        dom.lo = dom.lo.max(ol);
                    }
                }
                (true, BinaryOp::Le, false) | (false, BinaryOp::Gt, false) => {
                    if let Some((ol, _)) = other_bounds(at_blk, *l) {
                        dom.lo = dom.lo.max(ol);
                    }
                }
                (true, BinaryOp::Gt, true) | (false, BinaryOp::Le, true) => {
                    if let Some((ol, _)) = other_bounds(at_blk, *r) {
                        if let Some(b) = ol.checked_add(1) {
                            dom.lo = dom.lo.max(b);
                        }
                    }
                }
                (true, BinaryOp::Lt, false) | (false, BinaryOp::Ge, false) => {
                    if let Some((ol, _)) = other_bounds(at_blk, *l) {
                        if let Some(b) = ol.checked_add(1) {
                            dom.lo = dom.lo.max(b);
                        }
                    }
                }
                // Equality:
                (true, BinaryOp::Eq, _) | (false, BinaryOp::Ne, _) => {
                    let other = if l_is_p { *r } else { *l };
                    if let Some((ol, oh)) = other_bounds(at_blk, other) {
                        dom.lo = dom.lo.max(ol);
                        dom.hi = dom.hi.min(oh);
                    }
                }
                // Disequality:
                (true, BinaryOp::Ne, _) | (false, BinaryOp::Eq, _) => {
                    let other = if l_is_p { *r } else { *l };
                    if let Some(c) = cx.const_unsigned(other) {
                        dom.ne_vals.push(c);
                    }
                }
                _ => {}
            }
        };

    let mut cur = Some(block);
    while let Some(b) = cur {
        for op in cx.func.blocks[b].all_ops() {
            if let OpKind::Assert { cond, expected, .. } = &op.kind {
                observe_cmp(block, *cond, *expected, &mut dom);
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
                                observe_cmp(block, *scrut, expected, &mut dom);
                            }
                        }
                    } else {
                        observe_non_cmp_switch_arm(
                            eval,
                            NonCmpSwitch {
                                block: b,
                                p,
                                p_zero_peeled,
                                p_is_len,
                                bits,
                                scrut: *scrut,
                                cases,
                                default_block: default.block,
                            },
                            &mut dom,
                        );
                    }
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }

    dom.lo = dom.lo.min(max);
    dom.hi = dom.hi.min(max);
    dom
}

#[derive(Clone, Copy)]
struct LoopParamSlot {
    block: RBlockId,
    val: ValueId,
    pos: usize,
}

/// Refines unsigned bounds for `v` along a specific outgoing `Switch` edge `pred -> target`.
fn bounds_from_switch_edge(
    eval: EvalCx<'_>,
    pred: RBlockId,
    target: RBlockId,
    v: ValueId,
    bits: u32,
    depth: u8,
) -> (u128, u128) {
    let cx = eval.cx;
    let p = cx.peel(v);
    let max = width_max(bits);
    let RTerm::Switch {
        scrut,
        scrut_ty,
        cases,
        default,
    } = &cx.func.blocks[pred].term
    else {
        return (0, max);
    };
    let mut lo = 0u128;
    let mut hi = max;
    let mut ne_vals: Vec<u128> = Vec::new();
    let is_bool_scrut = matches!(
        cx.table.get(cx.table.peeled(*scrut_ty)).map(|d| &d.kind),
        Some(TypeKind::Bool)
    );
    let mut entering: Vec<Option<u128>> = cases
        .iter()
        .filter(|c| c.target.block == target)
        .map(|c| Some(c.value))
        .collect();
    if default.block == target {
        entering.push(None);
    }

    if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*scrut)) {
        if matches!(cx.table.int_info(*ty), Some((false, _))) {
            let expected = match entering.as_slice() {
                [Some(0)] => Some(false),
                [Some(1)] => Some(true),
                [None] if !cases.is_empty() && cases.iter().all(|c| c.value == 0) => Some(true),
                [None]
                    if is_bool_scrut && !cases.is_empty() && cases.iter().all(|c| c.value == 1) =>
                {
                    Some(false)
                }
                _ => None,
            };
            if let Some(expected) = expected {
                let l_is_p = same_ssa_value(cx, *l, p, 0);
                let r_is_p = !l_is_p && same_ssa_value(cx, *r, p, 0);
                if l_is_p || r_is_p {
                    let other_b = |other: ValueId| -> Option<(u128, u128)> {
                        if let Some(c) = cx.const_unsigned(other) {
                            return Some((c, c));
                        }
                        if depth < MAX_EVAL_DEPTH && !same_ssa_value(cx, other, p, 0) {
                            return witness_bounds_at_depth(eval, pred, other, depth + 1);
                        }
                        None
                    };
                    match (expected, bop, l_is_p) {
                        (true, BinaryOp::Lt, true) | (false, BinaryOp::Ge, true) => {
                            if let Some((_, oh)) = other_b(*r) {
                                if let Some(b) = oh.checked_sub(1) {
                                    hi = hi.min(b);
                                }
                            }
                        }
                        (true, BinaryOp::Gt, false) | (false, BinaryOp::Le, false) => {
                            if let Some((_, oh)) = other_b(*l) {
                                if let Some(b) = oh.checked_sub(1) {
                                    hi = hi.min(b);
                                }
                            }
                        }
                        (true, BinaryOp::Le, true) | (false, BinaryOp::Gt, true) => {
                            if let Some((_, oh)) = other_b(*r) {
                                hi = hi.min(oh);
                            }
                        }
                        (true, BinaryOp::Ge, false) | (false, BinaryOp::Lt, false) => {
                            if let Some((_, oh)) = other_b(*l) {
                                hi = hi.min(oh);
                            }
                        }
                        (true, BinaryOp::Ge, true) | (false, BinaryOp::Lt, true) => {
                            if let Some((ol, _)) = other_b(*r) {
                                lo = lo.max(ol);
                            }
                        }
                        (true, BinaryOp::Le, false) | (false, BinaryOp::Gt, false) => {
                            if let Some((ol, _)) = other_b(*l) {
                                lo = lo.max(ol);
                            }
                        }
                        (true, BinaryOp::Gt, true) | (false, BinaryOp::Le, true) => {
                            if let Some((ol, _)) = other_b(*r) {
                                if let Some(b) = ol.checked_add(1) {
                                    lo = lo.max(b);
                                }
                            }
                        }
                        (true, BinaryOp::Lt, false) | (false, BinaryOp::Ge, false) => {
                            if let Some((ol, _)) = other_b(*l) {
                                if let Some(b) = ol.checked_add(1) {
                                    lo = lo.max(b);
                                }
                            }
                        }
                        (true, BinaryOp::Eq, _) | (false, BinaryOp::Ne, _) => {
                            let other = if l_is_p { *r } else { *l };
                            if let Some((ol, oh)) = other_b(other) {
                                lo = lo.max(ol);
                                hi = hi.min(oh);
                            }
                        }
                        (true, BinaryOp::Ne, _) | (false, BinaryOp::Eq, _) => {
                            let other = if l_is_p { *r } else { *l };
                            if let Some(c) = cx.const_unsigned(other) {
                                ne_vals.push(c);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    } else if same_ssa_value(cx, *scrut, p, 0) {
        if default.block != target {
            let mut min_c = u128::MAX;
            let mut max_c = 0u128;
            let mut any = false;
            for c in cases {
                if c.target.block == target {
                    min_c = min_c.min(c.value);
                    max_c = max_c.max(c.value);
                    any = true;
                }
            }
            if any {
                lo = lo.max(min_c);
                hi = hi.min(max_c);
            }
        } else if cases.iter().all(|c| c.target.block != target) {
            for c in cases {
                ne_vals.push(c.value);
            }
        }
    }

    if !ne_vals.is_empty() && lo <= hi {
        let mut excl: BTreeSet<u128> = BTreeSet::new();
        for c in ne_vals {
            excl.insert(c);
        }
        while lo < hi && excl.contains(&lo) {
            lo += 1;
        }
        while lo < hi && excl.contains(&hi) {
            hi -= 1;
        }
    }
    (lo.min(max), hi.min(max))
}

fn bounds_from_param(
    eval: EvalCx<'_>,
    block: RBlockId,
    p: ValueId,
    bits: u32,
    depth: u8,
) -> Option<(u128, u128)> {
    if eval.skip_loop_param == Some(p) {
        return None;
    }
    let cx = eval.cx;
    let (pblk, pos) = cx.def_use().param_site(p).filter(|(b, _)| b.0 != 0)?;
    let preds: Vec<RBlockId> = cx.cfg().preds[pblk]
        .iter()
        .copied()
        .filter(|&pr| cx.cfg().doms.is_reachable(pr))
        .collect();
    if preds.is_empty() {
        return None;
    }
    if !preds.iter().any(|&pr| cx.cfg().doms.dominates(pblk, pr)) {
        // Acyclic merge block parameter: lo = min(incoming), hi = max(incoming).
        let mut joined: Option<(u128, u128)> = None;
        for &pr in &preds {
            for (target, args) in cx.func.blocks[pr].term.edges() {
                if target != pblk {
                    continue;
                }
                let &arg = args.get(pos)?;
                let edge_b = bounds_from_switch_edge(eval, pr, pblk, arg, bits, depth + 1);
                let ab =
                    intersect_bounds(witness_bounds_at_depth(eval, pr, arg, depth + 1)?, edge_b);
                joined = Some(match joined {
                    None => ab,
                    Some((lo, hi)) => (lo.min(ab.0), hi.max(ab.1)),
                });
            }
        }
        joined
    } else if !eval.skip_all_loop_params && cx.cfg().doms.dominates(pblk, block) {
        let slot = LoopParamSlot {
            block: pblk,
            val: p,
            pos,
        };
        let lo = witness_loop_param_lower_bound(eval, slot, bits, depth).unwrap_or(0);
        let hi = witness_loop_param_upper_bound(eval, slot, bits, depth)
            .or_else(|| witness_scc_param_upper_bound(eval, slot, bits, depth))
            .unwrap_or_else(|| width_max(bits));
        Some((lo.min(hi), hi))
    } else {
        None
    }
}

/// Co-inductive upper bound across a closed SCC of nested loop/merge block parameters (up to 16
/// parameters): if every incoming edge into any parameter in the SCC either copies another
/// parameter in the SCC or is independently bounded `<= bound < max` without consulting any loop
/// parameter, then every parameter in the SCC is guaranteed `<= bound`.
fn witness_scc_param_upper_bound(
    eval: EvalCx<'_>,
    slot: LoopParamSlot,
    bits: u32,
    depth: u8,
) -> Option<u128> {
    if depth >= 6 || eval.skip_all_loop_params {
        return None;
    }
    let cx = eval.cx;
    let max = width_max(bits);
    let eval_no_loops = EvalCx {
        skip_all_loop_params: true,
        ..eval
    };
    let mut scc: BTreeSet<ValueId> = BTreeSet::new();
    scc.insert(slot.val);
    let mut work: Vec<LoopParamSlot> = vec![slot];
    let mut bound = 0u128;
    let mut saw_external = false;

    while let Some(cur) = work.pop() {
        let mut any_pred = false;
        for &pr in &cx.cfg().preds[cur.block] {
            if !cx.cfg().doms.is_reachable(pr) {
                continue;
            }
            for (target, args) in cx.func.blocks[pr].term.edges() {
                if target != cur.block {
                    continue;
                }
                any_pred = true;
                let &arg = args.get(cur.pos)?;
                let ap = cx.peel(arg);
                if scc.contains(&ap) || scc.contains(&arg) {
                    continue;
                }
                let edge_hi =
                    bounds_from_switch_edge(eval_no_loops, pr, cur.block, arg, bits, depth + 1).1;
                if let Some((qblk, qpos)) = cx
                    .def_use()
                    .param_site(ap)
                    .filter(|(b, _)| b.0 != 0 && cx.unsigned_bits(ap) == Some(bits))
                {
                    if edge_hi < max {
                        bound = bound.max(edge_hi);
                        saw_external = true;
                        continue;
                    }
                    if scc.len() >= 16 {
                        return None;
                    }
                    scc.insert(ap);
                    work.push(LoopParamSlot {
                        block: qblk,
                        val: ap,
                        pos: qpos,
                    });
                    continue;
                }
                let blk_hi = witness_bounds_at_depth(eval_no_loops, pr, arg, depth + 1)
                    .map_or(max, |(_, h)| h);
                let leaf_hi = edge_hi.min(blk_hi);
                if leaf_hi >= max {
                    return None;
                }
                bound = bound.max(leaf_hi);
                saw_external = true;
            }
        }
        if !any_pred {
            return None;
        }
    }
    (saw_external && bound < max).then_some(bound)
}

fn extract_loop_const_add(
    cx: &WitnessCheckCx<'_>,
    val: ValueId,
    base: ValueId,
    bits: u32,
) -> Option<u128> {
    let (l, r) = extract_wrapping_add_operands(cx, val, bits)?;
    if same_ssa_value(cx, l, base, 0) {
        cx.const_unsigned(r)
    } else if same_ssa_value(cx, r, base, 0) {
        cx.const_unsigned(l)
    } else {
        None
    }
}

fn extract_loop_const_sub(
    cx: &WitnessCheckCx<'_>,
    val: ValueId,
    base: ValueId,
    bits: u32,
) -> Option<u128> {
    let (l, k, sb) = super::value_equiv::extract_const_sub_peeled(cx, val)?;
    if sb == bits && same_ssa_value(cx, l, super::value_equiv::peel_transparent_int(cx, base), 0) {
        Some(k)
    } else {
        None
    }
}

fn witness_loop_param_lower_bound(
    eval: EvalCx<'_>,
    slot: LoopParamSlot,
    bits: u32,
    depth: u8,
) -> Option<u128> {
    if depth >= 6 {
        return None;
    }
    let cx = eval.cx;
    let (pblk, p, pos) = (slot.block, slot.val, slot.pos);
    let max = width_max(bits);
    let mut entry_lo: Option<u128> = None;
    let mut backedges: Vec<(RBlockId, ValueId)> = Vec::new();
    for &pr in &cx.cfg().preds[pblk] {
        if !cx.cfg().doms.is_reachable(pr) {
            continue;
        }
        let is_back = cx.cfg().doms.dominates(pblk, pr);
        for (target, args) in cx.func.blocks[pr].term.edges() {
            if target != pblk {
                continue;
            }
            let &arg = args.get(pos)?;
            if is_back {
                backedges.push((pr, arg));
            } else {
                let (alo, _) = witness_bounds_at_depth(eval, pr, arg, depth + 1)?;
                entry_lo = Some(entry_lo.map_or(alo, |m| m.min(alo)));
            }
        }
    }
    let init_lo = entry_lo?;
    if backedges.is_empty() || init_lo == 0 {
        return None;
    }

    // Expand backedge arguments through acyclic inner-merge `BlockParam`s (e.g. `phi(p, v)`
    // where pass-through arms return `p` and update arms produce a value `>= 1`). Keep each
    // arm's true CFG target (`mpblk` vs `pblk`) so `bounds_from_switch_edge` queries the actual
    // switch edge rather than a sibling edge directly targeting `pblk`.
    let mut flat_backedges: Vec<(RBlockId, RBlockId, ValueId)> = Vec::new();
    let mut work: Vec<(RBlockId, RBlockId, ValueId)> = backedges
        .into_iter()
        .map(|(pr, arg)| (pr, pblk, arg))
        .collect();
    let mut seen_merges: BTreeSet<ValueId> = BTreeSet::new();
    let mut expansions = 0usize;
    while let Some((pr, edge_target, arg)) = work.pop() {
        let ap = cx.peel(arg);
        if same_ssa_value(cx, ap, p, 0) {
            continue;
        }
        if expansions < 16 {
            if let Some((mpblk, mpos)) = cx.def_use().param_site(ap).filter(|(b, _)| b.0 != 0) {
                let mpreds: Vec<RBlockId> = cx.cfg().preds[mpblk]
                    .iter()
                    .copied()
                    .filter(|&mpr| cx.cfg().doms.is_reachable(mpr))
                    .collect();
                if !mpreds.is_empty()
                    && !mpreds
                        .iter()
                        .any(|&mpr| cx.cfg().doms.dominates(mpblk, mpr))
                    && seen_merges.insert(ap)
                {
                    expansions += 1;
                    let mut ok = true;
                    let mut arms = Vec::new();
                    for mpr in mpreds {
                        for (t, args) in cx.func.blocks[mpr].term.edges() {
                            if t == mpblk {
                                if let Some(&ma) = args.get(mpos) {
                                    arms.push((mpr, mpblk, ma));
                                } else {
                                    ok = false;
                                }
                            }
                        }
                    }
                    if ok && !arms.is_empty() {
                        work.extend(arms);
                        continue;
                    }
                }
            }
        }
        flat_backedges.push((pr, edge_target, arg));
    }

    let eval_skip_p = EvalCx {
        skip_loop_param: Some(p),
        ..eval
    };
    let mut floor = init_lo;
    for (pr, edge_target, arg) in flat_backedges {
        if same_ssa_value(cx, arg, p, 0) {
            continue;
        }
        // Case 1: upward non-wrapping `p + k` (k >= 1) with `p_hi <= max - k` at `pr`.
        if let Some(k) = extract_loop_const_add(cx, arg, p, bits).filter(|&k| k >= 1) {
            let nonwrap = max.checked_sub(k).is_some_and(|lim| {
                witness_bounds_at_depth(eval_skip_p, pr, p, depth + 1)
                    .is_some_and(|(_, hi)| hi <= lim)
                    || witness_loop_param_upper_bound(eval_skip_p, slot, bits, depth + 1)
                        .is_some_and(|hi| hi <= lim)
            });
            if nonwrap {
                continue;
            }
        }
        // Case 2: doubling `p << s` (`1 <= s < bits`) with `p_hi <= max >> s` at `pr`.
        if let Some(OpKind::Binary {
            op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
            l,
            r,
            ty,
        }) = cx.def_kind(cx.peel(arg))
        {
            if cx.table.int_info(*ty) == Some((false, bits)) && same_ssa_value(cx, *l, p, 0) {
                if let Some(s) = witness_const_shift_amount(cx, *r, bits).filter(|&s| s >= 1) {
                    let lim = max >> s;
                    let nonwrap = witness_bounds_at_depth(eval_skip_p, pr, p, depth + 1)
                        .is_some_and(|(_, hi)| hi <= lim)
                        || witness_loop_param_upper_bound(eval_skip_p, slot, bits, depth + 1)
                            .is_some_and(|hi| hi <= lim);
                    if nonwrap {
                        continue;
                    }
                }
            }
        }
        // Case 3: guarded downward decrement `p - k` where `p >= b_lo >= k` at `pr`.
        if let Some(k) = extract_loop_const_sub(cx, arg, p, bits) {
            let (dom_lo, _) = bounds_from_dominators(eval_skip_p, pr, p, bits, depth + 1);
            if dom_lo >= k {
                floor = floor.min(dom_lo - k);
                if floor > 0 {
                    continue;
                }
            }
        }
        // Case 4: backedge arg itself has a dominating or edge-guarded lower bound on `pr -> edge_target`.
        let edge_lo = bounds_from_switch_edge(eval_skip_p, pr, edge_target, arg, bits, depth + 1).0;
        let blk_lo =
            witness_bounds_at_depth(eval_skip_p, pr, arg, depth + 1).map_or(0, |(alo, _)| alo);
        let alo = edge_lo.max(blk_lo);
        if alo > 0 {
            floor = floor.min(alo);
            continue;
        }
        return None;
    }
    Some(floor)
}

/// Inductive upper bound for an unsigned loop-header parameter `slot`:
/// handles upward non-wrapping steps `p + step` under dominating `(p + k) </<= rhs` AND
/// downward non-underflowing steps `p - step` with `p >= step`.
fn witness_loop_param_upper_bound(
    eval: EvalCx<'_>,
    slot: LoopParamSlot,
    bits: u32,
    depth: u8,
) -> Option<u128> {
    if depth >= 6 {
        return None;
    }
    let cx = eval.cx;
    let (pblk, p, pos) = (slot.block, slot.val, slot.pos);
    let max = width_max(bits);
    let mut entry_hi: Option<u128> = None;
    let mut backedges: Vec<(RBlockId, ValueId)> = Vec::new();
    for &pr in &cx.cfg().preds[pblk] {
        if !cx.cfg().doms.is_reachable(pr) {
            continue;
        }
        let is_back = cx.cfg().doms.dominates(pblk, pr);
        for (target, args) in cx.func.blocks[pr].term.edges() {
            if target != pblk {
                continue;
            }
            let &arg = args.get(pos)?;
            if is_back {
                backedges.push((pr, arg));
            } else {
                let edge_hi = bounds_from_switch_edge(eval, pr, pblk, arg, bits, depth + 1).1;
                let blk_hi = witness_bounds_at_depth(eval, pr, arg, depth + 1)?.1;
                let ah = edge_hi.min(blk_hi);
                entry_hi = Some(entry_hi.map_or(ah, |m| m.max(ah)));
            }
        }
    }
    let entry_hi_val = entry_hi?;
    let mut bound = entry_hi_val;
    if backedges.is_empty() || bound >= max {
        return None;
    }

    let eval_skip_p = EvalCx {
        skip_loop_param: Some(p),
        ..eval
    };
    // Expand backedge arguments through acyclic inner-merge `BlockParam`s (e.g. an outer loop
    // carried `best_len` updated via `phi(best_len, inner_match_len)`). Any leaf equal to `p`
    // itself is an inductive pass-through (`p <= bound`); every non-self leaf must satisfy the
    // bound independently or via a bounded step from `p`. Preserve each arm's true CFG target
    // (`mpblk` vs `pblk`) so switch-edge bounds query the arm's actual edge.
    let mut flat_backedges: Vec<(RBlockId, RBlockId, ValueId)> = Vec::new();
    let mut work: Vec<(RBlockId, RBlockId, ValueId)> = backedges
        .into_iter()
        .map(|(pr, arg)| (pr, pblk, arg))
        .collect();
    let mut seen_merges: BTreeSet<ValueId> = BTreeSet::new();
    let mut expansions = 0usize;
    while let Some((pr, edge_target, arg)) = work.pop() {
        let ap = cx.peel(arg);
        if same_ssa_value(cx, ap, p, 0) {
            continue;
        }
        if expansions < 16 {
            if let Some((mpblk, mpos)) = cx.def_use().param_site(ap).filter(|(b, _)| b.0 != 0) {
                let mpreds: Vec<RBlockId> = cx.cfg().preds[mpblk]
                    .iter()
                    .copied()
                    .filter(|&mpr| cx.cfg().doms.is_reachable(mpr))
                    .collect();
                if !mpreds.is_empty()
                    && !mpreds
                        .iter()
                        .any(|&mpr| cx.cfg().doms.dominates(mpblk, mpr))
                    && seen_merges.insert(ap)
                {
                    expansions += 1;
                    let mut ok = true;
                    let mut arms = Vec::new();
                    for mpr in mpreds {
                        for (t, args) in cx.func.blocks[mpr].term.edges() {
                            if t == mpblk {
                                if let Some(&ma) = args.get(mpos) {
                                    arms.push((mpr, mpblk, ma));
                                } else {
                                    ok = false;
                                }
                            }
                        }
                    }
                    if ok && !arms.is_empty() {
                        work.extend(arms);
                        continue;
                    }
                }
            }
        }
        flat_backedges.push((pr, edge_target, arg));
    }

    let mut req_headroom: u128 = 0;
    let mut ne_upper_caps: Vec<u128> = Vec::new();
    for (pr, edge_target, arg) in flat_backedges {
        if same_ssa_value(cx, arg, p, 0) {
            continue;
        }
        // Downward non-underflowing decrement `p - k` with dominating `p >= k` or inductive
        // lower bound `p >= k` preserves `bound`.
        if let Some(k) = extract_loop_const_sub(cx, arg, p, bits) {
            let (dom_lo, _) = bounds_from_dominators(eval_skip_p, pr, p, bits, depth + 1);
            if dom_lo >= k
                || witness_loop_param_lower_bound(eval_skip_p, slot, bits, depth + 1)
                    .is_some_and(|lo| lo >= k)
            {
                continue;
            }
        }
        // Monotonically non-increasing unsigned division `p / d` (`d >= 1`) or right shift `p >> s`
        // preserves `bound`.
        if let Some(OpKind::Binary { op, l, r, ty }) = cx.def_kind(cx.peel(arg)) {
            if cx.table.int_info(*ty) == Some((false, bits)) && same_ssa_value(cx, *l, p, 0) {
                let non_increasing = match op {
                    BinaryOp::Shr | BinaryOp::ShrUnchecked => true,
                    BinaryOp::Div => witness_bounds_at_depth(eval_skip_p, pr, *r, depth + 1)
                        .is_some_and(|(r_lo, _)| r_lo >= 1),
                    _ => false,
                };
                if non_increasing {
                    continue;
                }
            }
        }
        // Self-bounded backedge arg (e.g. `(pos + stride) & mask`, `x % k`, `u8 as usize`, LUT, or
        // edge-guarded `arg < c`) independently bounds the backedge without assuming `p`'s bound.
        let edge_hi = bounds_from_switch_edge(eval_skip_p, pr, edge_target, arg, bits, depth + 1).1;
        let blk_hi =
            witness_bounds_at_depth(eval_skip_p, pr, arg, depth + 1).map_or(max, |(_, h)| h);
        let self_hi = edge_hi.min(blk_hi);
        if self_hi < max {
            bound = bound.max(self_hi);
            continue;
        }
        let step = extract_loop_const_add(cx, arg, p, bits)?;
        let mut best: Option<(u128, u128, Option<u128>)> = None;
        let try_rel = |lhs: ValueId,
                       rhs: ValueId,
                       strict: bool,
                       best: &mut Option<(u128, u128, Option<u128>)>| {
            let (lbase, lk) = witness_peel_affine(cx, lhs);
            if !same_ssa_value(cx, lbase, p, 0) || lk < 0 {
                return;
            }
            let Ok(k) = u128::try_from(lk) else { return };
            if same_ssa_value(cx, rhs, p, 0) {
                return;
            }
            let Some((_, rhs_hi)) = witness_bounds_at_depth(eval_skip_p, pr, rhs, depth + 1) else {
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
            if best.is_none_or(|(cur_hi, _, _)| stepped_hi < cur_hi) {
                *best = Some((stepped_hi, headroom, None));
            }
        };
        // Unit-step (`step == 1`) disequality guard `p != N` where `N` is an exact constant
        // `>= entry_hi` (`rhs_lo == rhs_hi == N`): since `p` starts `<= N`, advances by `+1`, and
        // only reaches the backedge when `p != N`, `p <= N` is an inductive header invariant
        // provided no other backedge exceeds `N` (checked via `ne_upper_caps` below).
        let try_unit_ne =
            |lhs: ValueId, rhs: ValueId, best: &mut Option<(u128, u128, Option<u128>)>| {
                if step != 1 || !same_ssa_value(cx, lhs, p, 0) || same_ssa_value(cx, rhs, p, 0) {
                    return;
                }
                let Some((rhs_lo, rhs_hi)) =
                    witness_bounds_at_depth(eval_skip_p, pr, rhs, depth + 1)
                else {
                    return;
                };
                if rhs_lo != rhs_hi || rhs_lo == 0 || rhs_lo > max || entry_hi_val > rhs_lo {
                    return;
                }
                if best.is_none_or(|(cur_hi, _, _)| rhs_lo < cur_hi) {
                    *best = Some((rhs_lo, 0, Some(rhs_lo)));
                }
            };

        let mut observe_guard = |cond: ValueId, expected: bool| {
            if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(cond)) {
                if cx.table.int_info(*ty) == Some((false, bits)) {
                    match (expected, bop) {
                        (true, BinaryOp::Lt) | (false, BinaryOp::Ge) => {
                            try_rel(*l, *r, true, &mut best);
                        }
                        (true, BinaryOp::Gt) | (false, BinaryOp::Le) => {
                            try_rel(*r, *l, true, &mut best);
                        }
                        (true, BinaryOp::Le) | (false, BinaryOp::Gt) => {
                            try_rel(*l, *r, false, &mut best);
                        }
                        (true, BinaryOp::Ge) | (false, BinaryOp::Lt) => {
                            try_rel(*r, *l, false, &mut best);
                        }
                        (false, BinaryOp::Eq) | (true, BinaryOp::Ne) => {
                            try_unit_ne(*l, *r, &mut best);
                            try_unit_ne(*r, *l, &mut best);
                        }
                        _ => {}
                    }
                }
            }
        };

        let mut cur = Some(pr);
        while let Some(b) = cur {
            for op in cx.func.blocks[b].all_ops() {
                if let OpKind::Assert { cond, expected, .. } = &op.kind {
                    observe_guard(*cond, *expected);
                }
            }
            if b.0 != 0 {
                if let [pred] = cx.cfg().preds[b].as_slice() {
                    if let RTerm::Switch { scrut, .. } = &cx.func.blocks[*pred].term {
                        for pol in cx.established_polarities(b, *scrut) {
                            if let GuardPolarity::Bool(expected) = pol {
                                observe_guard(*scrut, expected);
                            }
                        }
                    }
                }
            }
            cur = cx.cfg().doms.idom[b];
        }
        let (stepped_hi, headroom, ne_cap) = best?;
        bound = bound.max(stepped_hi);
        req_headroom = req_headroom.max(headroom);
        if let Some(cap) = ne_cap {
            ne_upper_caps.push(cap);
        }
    }

    if ne_upper_caps.iter().any(|&cap| bound > cap) {
        return None;
    }
    bound.checked_add(req_headroom).filter(|&s| s <= max)?;
    Some(bound)
}
