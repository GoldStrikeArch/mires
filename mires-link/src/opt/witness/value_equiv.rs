//! SSA value, affine-offset, slice-source, and length equivalence helpers for witness checking.

use std::collections::BTreeMap;

use crate::analysis::arena::{find_counted_push_loop_len, ProgramBoundsFacts, ReturnVecLen};
use crate::analysis::heap::{global_vec_elem_ty, is_global_vec_ty, is_vec_len_field};
use crate::jir::repr::{CellId, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{AdtKind, TypeKind};

use super::super::range;
use super::anchored::{
    is_witness_read_only_std_op, MemoEnter, MemoryCheckMode, OpLoc, VecLenCheck, WitnessCheckCx,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum VecContainerStep {
    Deref,
    Field(u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum VecContainerBase {
    Value(ValueId),
    Cell(CellId),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct VecContainerRoot {
    pub(super) base: VecContainerBase,
    pub(super) steps: Vec<VecContainerStep>,
}

impl VecContainerRoot {
    /// `true` when this container path dereferences a pointer stored in memory (any `Deref`
    /// rooted in a local `Cell`, or any `Deref` after step 0 rooted in an SSA `Value`).
    pub(super) fn has_inner_deref(&self) -> bool {
        match self.base {
            VecContainerBase::Cell(_) => self.steps.contains(&VecContainerStep::Deref),
            VecContainerBase::Value(_) => self
                .steps
                .iter()
                .skip(1)
                .any(|s| matches!(s, VecContainerStep::Deref)),
        }
    }
}

/// Exact initial length of a freshly constructed `Vec<T, Global>` value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WitnessVecLen {
    Dynamic(ValueId),
    Const(u128),
    SliceOf(ValueId),
    OneShl { shift: ValueId, bits: u32 },
}

pub(super) fn def_op_loc(cx: &WitnessCheckCx<'_>, v: ValueId) -> Option<OpLoc> {
    let (block, index) = cx.def_use().def_site(v)?;
    Some(OpLoc { block, index })
}

pub(super) fn order_locs(cx: &WitnessCheckCx<'_>, la: OpLoc, lb: OpLoc) -> Option<(OpLoc, OpLoc)> {
    if la.block == lb.block {
        if la.index <= lb.index {
            Some((la, lb))
        } else {
            Some((lb, la))
        }
    } else if cx.cfg().doms.dominates(la.block, lb.block) {
        Some((la, lb))
    } else if cx.cfg().doms.dominates(lb.block, la.block) {
        Some((lb, la))
    } else {
        None
    }
}

fn memory_preserved_between_values(
    cx: &WitnessCheckCx<'_>,
    pa: ValueId,
    pb: ValueId,
    mode: MemoryCheckMode<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
) -> bool {
    let (Some(la), Some(lb)) = (def_op_loc(cx, pa), def_op_loc(cx, pb)) else {
        return false;
    };
    let Some((from, to)) = order_locs(cx, la, lb) else {
        return false;
    };
    cx.memory_preserved_between(from, to, mode, arena_facts)
}

/// Returns the operation location at which `v`'s length value was snapshotted from memory.
/// For `PtrMetadata(VecAs[Mut]Slice(vec))`, the snapshot occurs at the `VecAs[Mut]Slice` call,
/// not at the later `PtrMetadata` projection.
pub(super) fn len_snapshot_site(cx: &WitnessCheckCx<'_>, v: ValueId) -> Option<OpLoc> {
    let p = cx.peel(v);
    if let Some(OpKind::Unary {
        op: UnaryOp::PtrMetadata,
        v: slice,
        ..
    }) = cx.def_kind(p)
    {
        let mut cur = cx.peel(*slice);
        for _ in 0..8 {
            match cx.def_kind(cur) {
                Some(OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::VecAsMutSlice
                            | StandardOperation::NativeVecAsMutSlice,
                        ),
                    ..
                }) => return def_op_loc(cx, cur),
                Some(OpKind::NativeVec(nv))
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                    ) =>
                {
                    return def_op_loc(cx, cur);
                }
                Some(OpKind::SoaVec(soa))
                    if matches!(
                        soa.action,
                        mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    ) =>
                {
                    return def_op_loc(cx, cur);
                }
                Some(OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Subtype
                        | CastKind::Transmute,
                    v: inner,
                    ..
                }) => cur = cx.peel(*inner),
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
                ) if path.as_slice() == [Proj::Deref] => cur = cx.peel(*inner),
                _ => break,
            }
        }
    }
    if let Some(OpKind::Field { base, .. }) = cx.def_kind(p) {
        let base_p = cx.peel(*base);
        if cx
            .func
            .values
            .get(base_p)
            .is_some_and(|d| is_global_vec_ty(cx.table, d.ty))
            && matches!(cx.def_kind(base_p), Some(OpKind::Deref(_)))
        {
            return def_op_loc(cx, base_p);
        }
    }
    def_op_loc(cx, p)
}

/// Peels transparent single-field unsigned integer wrappers (e.g. `NonZeroU32`, newtypes) without
/// crossing transparent unions.
pub(super) fn peel_transparent_int(cx: &WitnessCheckCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        let vc = cx.peel(v);
        match cx.def_kind(vc) {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
            Some(OpKind::Field {
                base,
                variant: None,
                field,
            }) if cx.unsigned_bits(vc).is_some()
                && !cx.table.crosses_transparent_union(cx.func.values[*base].ty)
                && cx
                    .table
                    .transparent_field(cx.func.values[*base].ty)
                    .is_some_and(|tf| tf.field.0 == *field)
                && cx.unsigned_bits(*base) == cx.unsigned_bits(vc) =>
            {
                v = *base;
            }
            Some(OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            }) if cx.unsigned_bits(vc).is_some() && !cx.table.crosses_transparent_union(*ty) => {
                let Some(tf) = cx.table.transparent_field(*ty) else {
                    return vc;
                };
                let Some(&inner) = fields.get(tf.field.0 as usize) else {
                    return vc;
                };
                if cx.unsigned_bits(inner) != cx.unsigned_bits(vc) {
                    return vc;
                }
                v = inner;
            }
            Some(OpKind::Cast {
                kind: CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype,
                v: src,
                from,
                to,
            }) if !cx.table.crosses_transparent_union(*from)
                && !cx.table.crosses_transparent_union(*to)
                && matches!(
                    (cx.table.int_info(*from), cx.table.int_info(*to)),
                    (Some((false, fb)), Some((false, tb))) if fb == tb
                ) =>
            {
                v = *src;
            }
            _ => return vc,
        }
    }
    cx.peel(v)
}

/// Peels transparent integer wrappers AND exact algebraic zero-offset unsigned arithmetic
/// identities (`x + 0`, `0 + x`, `x - 0`, including `*Unchecked`, `*WithOverflow.0`, and
/// `wrapping_*`/`unchecked_*` intrinsics). Never crosses nonzero arithmetic that could wrap.
pub(super) fn peel_zero_offset_int(cx: &WitnessCheckCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        let vc = peel_transparent_int(cx, v);
        let Some(bits) = cx.unsigned_bits(vc) else {
            return vc;
        };
        let next = match cx.def_kind(vc) {
            Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) if cx.table.int_info(*ty) == Some((false, bits)) => {
                if cx.const_unsigned(*r) == Some(0) {
                    Some(*l)
                } else if cx.const_unsigned(*l) == Some(0) {
                    Some(*r)
                } else {
                    None
                }
            }
            Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            }) if cx.table.int_info(*ty) == Some((false, bits))
                && cx.const_unsigned(*r) == Some(0) =>
            {
                Some(*l)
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
                }) if cx.table.int_info(*ty) == Some((false, bits)) => {
                    if cx.const_unsigned(*r) == Some(0) {
                        Some(*l)
                    } else if cx.const_unsigned(*l) == Some(0) {
                        Some(*r)
                    } else {
                        None
                    }
                }
                Some(OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l,
                    r,
                    ty,
                }) if cx.table.int_info(*ty) == Some((false, bits))
                    && cx.const_unsigned(*r) == Some(0) =>
                {
                    Some(*l)
                }
                _ => None,
            },
            Some(OpKind::Intrinsic { name, args, .. }) if args.len() == 2 => {
                match cx.interns.and_then(|i| i.str(*name)) {
                    Some("wrapping_add" | "unchecked_add") => {
                        if cx.const_unsigned(args[1]) == Some(0) {
                            Some(args[0])
                        } else if cx.const_unsigned(args[0]) == Some(0) {
                            Some(args[1])
                        } else {
                            None
                        }
                    }
                    Some("wrapping_sub" | "unchecked_sub")
                        if cx.const_unsigned(args[1]) == Some(0) =>
                    {
                        Some(args[0])
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some(n) = next {
            v = n;
        } else {
            return vc;
        }
    }
    peel_transparent_int(cx, v)
}

/// Extracts `(peel_zero_offset_int(l), k, bits)` when `peel_zero_offset_int(v)` is an unsigned
/// subtraction of a nonzero scalar constant `k >= 1` (`Sub`, `SubUnchecked`,
/// `Field(SubWithOverflow, 0)`, or `wrapping_sub`/`unchecked_sub` intrinsic).
pub(super) fn extract_const_sub_peeled(
    cx: &WitnessCheckCx<'_>,
    v: ValueId,
) -> Option<(ValueId, u128, u32)> {
    let vc = peel_zero_offset_int(cx, v);
    let (l, r, ty) = match cx.def_kind(vc)? {
        OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ty,
        } => (*l, *r, *ty),
        OpKind::Field {
            base,
            variant: None,
            field: 0,
        } => match cx.def_kind(cx.peel(*base))? {
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l,
                r,
                ty,
            } => (*l, *r, *ty),
            _ => return None,
        },
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 2
                && cx
                    .interns
                    .and_then(|i| i.str(*name))
                    .is_some_and(|n| matches!(n, "wrapping_sub" | "unchecked_sub")) =>
        {
            (args[0], args[1], cx.func.values[vc].ty)
        }
        _ => return None,
    };
    let (false, bits) = cx.table.int_info(ty)? else {
        return None;
    };
    let k = cx.const_unsigned(r).filter(|&k| k >= 1)?;
    Some((peel_zero_offset_int(cx, l), k, bits))
}

pub(super) fn witness_peel_affine(cx: &WitnessCheckCx<'_>, v: ValueId) -> (ValueId, i128) {
    let mut cur = cx.peel(v);
    let mut offset: i128 = 0;
    for _ in 0..8 {
        match cx.def_kind(cur) {
            Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) if matches!(cx.table.int_info(*ty), Some((false, _))) => {
                if let Some(c) = cx.const_unsigned(*r).and_then(|u| i128::try_from(u).ok()) {
                    if let Some(next) = offset.checked_add(c) {
                        offset = next;
                        cur = cx.peel(*l);
                        continue;
                    }
                } else if let Some(c) = cx.const_unsigned(*l).and_then(|u| i128::try_from(u).ok()) {
                    if let Some(next) = offset.checked_add(c) {
                        offset = next;
                        cur = cx.peel(*r);
                        continue;
                    }
                }
            }
            Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            }) if matches!(cx.table.int_info(*ty), Some((false, _))) => {
                if let Some(c) = cx.const_unsigned(*r).and_then(|u| i128::try_from(u).ok()) {
                    if let Some(next) = offset.checked_sub(c) {
                        offset = next;
                        cur = cx.peel(*l);
                        continue;
                    }
                }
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
                }) if matches!(cx.table.int_info(*ty), Some((false, _))) => {
                    if let Some(c) = cx.const_unsigned(*r).and_then(|u| i128::try_from(u).ok()) {
                        if let Some(next) = offset.checked_add(c) {
                            offset = next;
                            cur = cx.peel(*l);
                            continue;
                        }
                    } else if let Some(c) =
                        cx.const_unsigned(*l).and_then(|u| i128::try_from(u).ok())
                    {
                        if let Some(next) = offset.checked_add(c) {
                            offset = next;
                            cur = cx.peel(*r);
                            continue;
                        }
                    }
                }
                Some(OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l,
                    r,
                    ty,
                }) if matches!(cx.table.int_info(*ty), Some((false, _))) => {
                    if let Some(c) = cx.const_unsigned(*r).and_then(|u| i128::try_from(u).ok()) {
                        if let Some(next) = offset.checked_sub(c) {
                            offset = next;
                            cur = cx.peel(*l);
                            continue;
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
        break;
    }
    (cur, offset)
}

/// Peels length-preserving slice/str wrappers (matching `opt/range/metadata.rs::peel_slice_source_at`)
/// toward either an explicit length operand (`Ok(len)`) or the innermost slice pointer (`Err(root)`).
pub(super) fn peel_witness_slice_source(
    cx: &WitnessCheckCx<'_>,
    slice: ValueId,
) -> Result<ValueId, ValueId> {
    peel_witness_slice_source_at(cx, slice, 0)
}

fn peel_witness_slice_source_at(
    cx: &WitnessCheckCx<'_>,
    slice: ValueId,
    depth: usize,
) -> Result<ValueId, ValueId> {
    let mut cur = cx.peel(slice);
    for _ in 0..8 {
        let Some(cur_ty) = cx.func.values.get(cur).map(|d| d.ty) else {
            break;
        };
        match cx.def_kind(cur) {
            Some(OpKind::SliceView { len, .. }) => return Ok(cx.peel(*len)),
            Some(OpKind::Aggregate { ty, fields, .. })
                if fields.len() == 2 && range::is_slice_pointer(cx.table, *ty) =>
            {
                return Ok(cx.peel(fields[1]));
            }
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 2
                    && range::is_slice_pointer(cx.table, cur_ty)
                    && cx
                        .interns
                        .is_some_and(|i| i.str(*name) == Some("aggregate_raw_ptr")) =>
            {
                return Ok(cx.peel(args[1]));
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
                semantic: CallSemantic::RawParts,
                args,
                ..
            }) if args.len() == 2
                && range::is_slice_pointer(cx.table, cur_ty)
                && cx
                    .interns
                    .is_none_or(|i| i.str(*member) == Some("slice_from_parts")) =>
            {
                return Ok(cx.peel(args[1]));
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
            ) if path.as_slice() == [Proj::Deref]
                && range::is_slice_pointer(cx.table, cur_ty)
                && cx
                    .func
                    .values
                    .get(*source)
                    .is_some_and(|d| range::is_slice_pointer(cx.table, d.ty)) =>
            {
                cur = cx.peel(*source);
            }
            Some(OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Subtype
                    | CastKind::Transmute,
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
                        if let Some(&fval) = fields.get(*field as usize) {
                            if range::same_slice_or_str_pointer(
                                cx.table,
                                cur_ty,
                                cx.func.values[fval].ty,
                            ) {
                                cur = cx.peel(fval);
                                continue;
                            }
                        }
                    }
                }
                break;
            }
            None if depth < 2 && range::is_slice_pointer(cx.table, cur_ty) => {
                if let Some((blk, pos)) = cx.def_use().param_site(cur).filter(|(b, _)| b.0 != 0) {
                    let edges: Vec<&[ValueId]> = cx.cfg().preds[blk]
                        .iter()
                        .flat_map(|&p| cx.func.blocks[p].term.edges())
                        .filter(|&(t, _)| t == blk)
                        .map(|(_, args)| args)
                        .collect();
                    if !edges.is_empty() {
                        let mut common_len: Option<ValueId> = None;
                        let mut all_same = true;
                        for args in &edges {
                            let Some(&arg) = args.get(pos) else {
                                all_same = false;
                                break;
                            };
                            let arg = cx.peel(arg);
                            if arg == cur {
                                continue;
                            }
                            let Ok(len) = peel_witness_slice_source_at(cx, arg, depth + 1) else {
                                all_same = false;
                                break;
                            };
                            match common_len {
                                None => common_len = Some(len),
                                Some(prev) if same_ssa_value(cx, prev, len, depth + 1) => {}
                                Some(_) => {
                                    all_same = false;
                                    break;
                                }
                            }
                        }
                        if all_same {
                            if let Some(len) = common_len {
                                return Ok(len);
                            }
                        }
                        // Check lockstep `(p_len, p_slice)` parameter pair.
                        for (li, &p_len) in cx.func.blocks[blk].params.iter().enumerate() {
                            if li == pos || cx.unsigned_bits(p_len).is_none() {
                                continue;
                            }
                            let mut any_seed = false;
                            let mut ok = true;
                            for args in &edges {
                                let (Some(&s_arg), Some(&l_arg)) = (args.get(pos), args.get(li))
                                else {
                                    ok = false;
                                    break;
                                };
                                let sa = cx.peel(s_arg);
                                let la = cx.peel(l_arg);
                                if sa == cur && la == p_len {
                                    continue;
                                }
                                if peel_witness_slice_source_at(cx, sa, depth + 1)
                                    .is_ok_and(|len| same_ssa_value(cx, len, la, depth + 1))
                                {
                                    any_seed = true;
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok && any_seed {
                                return Ok(cx.peel(p_len));
                            }
                        }
                    }
                }
                break;
            }
            _ => break,
        }
    }
    Err(cur)
}

/// Evaluates a `ReturnVecLen` summary against concrete call `args`.
pub(super) fn eval_return_vec_len(
    cx: &WitnessCheckCx<'_>,
    args: &[ValueId],
    ret_len: &ReturnVecLen,
) -> Option<WitnessVecLen> {
    let mut cur = ret_len;
    for _ in 0..8 {
        match cur {
            ReturnVecLen::Const(c) => return Some(WitnessVecLen::Const(*c)),
            ReturnVecLen::Param(pi) => return args.get(*pi).copied().map(WitnessVecLen::Dynamic),
            ReturnVecLen::ParamSliceLen(pi) => {
                let &slice_arg = args.get(*pi)?;
                return Some(match peel_witness_slice_source(cx, slice_arg) {
                    Ok(len) => WitnessVecLen::Dynamic(len),
                    Err(root) => WitnessVecLen::SliceOf(root),
                });
            }
            ReturnVecLen::OneShlParam { shift_param, bits } => {
                let &shift = args.get(*shift_param)?;
                return Some(WitnessVecLen::OneShl {
                    shift: cx.peel(shift),
                    bits: *bits,
                });
            }
            ReturnVecLen::CondBoolParam {
                cond_param,
                when_true,
                when_false,
            } => {
                let &cond = args.get(*cond_param)?;
                let OpKind::Const(ConstTree::Scalar { bits, .. }) = cx.def_kind(cx.peel(cond))?
                else {
                    return None;
                };
                cur = if *bits != 0 { when_true } else { when_false };
            }
        }
    }
    None
}

/// Returns the exact initial length of a `Vec<T, Global>` value produced by a standard constructor
/// or a direct call certified by `ProgramBoundsFacts::return_vec_len`.
///
/// NOTE: `VecWithCapacity` / `NativeVecWithCapacity` create an EMPTY `Vec` (`Const(0)`), never a
/// `Vec` of length `capacity`!
pub(super) fn witness_vec_ctor_len(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    v: ValueId,
) -> Option<WitnessVecLen> {
    let p = cx.peel(v);
    match cx.def_kind(p)? {
        OpKind::Call {
            semantic:
                CallSemantic::Standard(
                    StandardOperation::VecNew
                    | StandardOperation::NativeVecNew
                    | StandardOperation::VecWithCapacity
                    | StandardOperation::NativeVecWithCapacity,
                ),
            ..
        } => Some(WitnessVecLen::Const(0)),
        OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
            args,
            ..
        } => {
            let &a0 = args.first()?;
            let ty = cx.func.values.get(a0)?.ty;
            let arr_ty = cx.table.pointee(ty).unwrap_or(ty);
            let TypeKind::Array { length, .. } = &cx.table.get(cx.table.peeled(arr_ty))?.kind
            else {
                return None;
            };
            Some(WitnessVecLen::Const(u128::from(*length)))
        }
        OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::VecFromElem),
            args,
            ..
        } => args.get(1).copied().map(WitnessVecLen::Dynamic),
        OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed),
            args,
            ..
        } => args.first().copied().map(WitnessVecLen::Dynamic),
        OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::SliceToVec),
            args,
            ..
        } => {
            let &a0 = args.first()?;
            Some(match peel_witness_slice_source(cx, a0) {
                Ok(len) => WitnessVecLen::Dynamic(len),
                Err(root) => WitnessVecLen::SliceOf(root),
            })
        }
        OpKind::NativeVec(nv) => match nv.action {
            mires_jir_ssa::repr::NativeVecAction::New
            | mires_jir_ssa::repr::NativeVecAction::WithCapacity { .. } => {
                Some(WitnessVecLen::Const(0))
            }
            mires_jir_ssa::repr::NativeVecAction::FromArray { array } => {
                let ty = cx.func.values.get(array)?.ty;
                let arr_ty = cx.table.pointee(ty).unwrap_or(ty);
                let TypeKind::Array { length, .. } = &cx.table.get(cx.table.peeled(arr_ty))?.kind
                else {
                    return None;
                };
                Some(WitnessVecLen::Const(u128::from(*length)))
            }
            mires_jir_ssa::repr::NativeVecAction::FromElem { len, .. }
            | mires_jir_ssa::repr::NativeVecAction::FromElemZeroed { len } => {
                Some(WitnessVecLen::Dynamic(len))
            }
            mires_jir_ssa::repr::NativeVecAction::SliceToVec { slice } => {
                Some(match peel_witness_slice_source(cx, slice) {
                    Ok(len) => WitnessVecLen::Dynamic(len),
                    Err(root) => WitnessVecLen::SliceOf(root),
                })
            }
            _ => None,
        },
        OpKind::SoaVec(soa) => match soa.action {
            mires_jir_ssa::repr::SoaVecAction::New
            | mires_jir_ssa::repr::SoaVecAction::WithCapacity { .. } => {
                Some(WitnessVecLen::Const(0))
            }
            mires_jir_ssa::repr::SoaVecAction::FromArray { array } => {
                let ty = cx.func.values.get(array)?.ty;
                let arr_ty = cx.table.pointee(ty).unwrap_or(ty);
                let TypeKind::Array { length, .. } = &cx.table.get(cx.table.peeled(arr_ty))?.kind
                else {
                    return None;
                };
                Some(WitnessVecLen::Const(u128::from(*length)))
            }
            mires_jir_ssa::repr::SoaVecAction::FromElemZeroed { len } => {
                Some(WitnessVecLen::Dynamic(len))
            }
            _ => None,
        },
        OpKind::Call {
            callee: RCallee::Direct { item, .. },
            semantic: CallSemantic::Ordinary,
            args,
            ..
        } => {
            let ret_len = arena_facts?.return_vec_len.get(item)?;
            eval_return_vec_len(cx, args, ret_len)
        }
        _ => None,
    }
}

pub(super) fn is_empty_vec_ctor(cx: &WitnessCheckCx<'_>, v: ValueId) -> bool {
    matches!(
        cx.def_kind(cx.peel(v)),
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(
                StandardOperation::VecNew
                    | StandardOperation::NativeVecNew
                    | StandardOperation::VecWithCapacity
                    | StandardOperation::NativeVecWithCapacity,
            ),
            ..
        })
    ) || matches!(
        cx.def_kind(cx.peel(v)),
        Some(OpKind::NativeVec(nv))
            if matches!(
                nv.action,
                mires_jir_ssa::repr::NativeVecAction::New
                    | mires_jir_ssa::repr::NativeVecAction::WithCapacity { .. }
            )
    ) || matches!(
        cx.def_kind(cx.peel(v)),
        Some(OpKind::SoaVec(soa))
            if matches!(
                soa.action,
                mires_jir_ssa::repr::SoaVecAction::New
                    | mires_jir_ssa::repr::SoaVecAction::WithCapacity { .. }
            )
    )
}

/// Resolves pure fat-pointer slice metadata (`PtrMetadata(SliceView { len })`, etc.) without
/// assuming any mutable `Vec` length remained unchanged across memory writes.
fn resolve_pure_slice_len(cx: &WitnessCheckCx<'_>, v: ValueId) -> ValueId {
    resolve_pure_slice_len_at(cx, v, 0)
}

fn resolve_pure_slice_len_at(cx: &WitnessCheckCx<'_>, mut v: ValueId, depth: usize) -> ValueId {
    if depth >= 6 {
        return cx.peel(v);
    }
    for _ in 0..6 {
        v = cx.peel(v);
        if let Some(OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ..
        }) = cx.def_kind(v)
        {
            if let Ok(len) = peel_witness_slice_source_at(cx, *slice, depth) {
                v = len;
                continue;
            }
        }
        break;
    }
    cx.peel(v)
}

/// Extracts `(target_vec_ty, target_elem_def, is_plain_slice)` metadata for a length expression.
pub(super) fn witness_vec_len_meta(
    cx: &WitnessCheckCx<'_>,
    v: ValueId,
) -> (Option<TypeId>, Option<DefinitionId>, bool) {
    let elem_def_of_vec = |vty: TypeId| -> Option<DefinitionId> {
        let elem = global_vec_elem_ty(cx.table, vty)?;
        match &cx.table.get(cx.table.peeled(elem))?.kind {
            TypeKind::Adt { def, .. } => Some(*def),
            _ => None,
        }
    };
    let p = cx.peel(v);
    match cx.def_kind(p) {
        Some(OpKind::NativeVec(nv))
            if matches!(nv.action, mires_jir_ssa::repr::NativeVecAction::Len { .. }) =>
        {
            let vty = nv
                .action
                .vec_recv()
                .and_then(|a| cx.func.values.get(a))
                .map(|d| cx.table.pointee(d.ty).unwrap_or(d.ty))
                .filter(|&t| is_global_vec_ty(cx.table, t));
            (vty, vty.and_then(elem_def_of_vec), false)
        }
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::VecLen),
            args,
            ..
        }) => {
            let vty = args
                .first()
                .and_then(|&a| cx.func.values.get(a))
                .map(|d| cx.table.pointee(d.ty).unwrap_or(d.ty))
                .filter(|&t| is_global_vec_ty(cx.table, t));
            (vty, vty.and_then(elem_def_of_vec), false)
        }
        Some(OpKind::Field { base, .. }) => {
            let vty = cx
                .func
                .values
                .get(*base)
                .map(|d| d.ty)
                .filter(|&t| is_global_vec_ty(cx.table, t));
            (vty, vty.and_then(elem_def_of_vec), false)
        }
        Some(OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ..
        }) => {
            let mut cur = cx.peel(*slice);
            for _ in 0..8 {
                match cx.def_kind(cur) {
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
                    }) => {
                        let vty = args
                            .first()
                            .and_then(|&a| cx.func.values.get(a))
                            .map(|d| cx.table.pointee(d.ty).unwrap_or(d.ty))
                            .filter(|&t| is_global_vec_ty(cx.table, t));
                        return (vty, vty.and_then(elem_def_of_vec), false);
                    }
                    Some(OpKind::NativeVec(nv))
                        if matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                                | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                        ) =>
                    {
                        let vty = nv
                            .action
                            .vec_recv()
                            .and_then(|a| cx.func.values.get(a))
                            .map(|d| cx.table.pointee(d.ty).unwrap_or(d.ty))
                            .filter(|&t| is_global_vec_ty(cx.table, t));
                        return (vty, vty.and_then(elem_def_of_vec), false);
                    }
                    Some(OpKind::SoaVec(soa))
                        if matches!(
                            soa.action,
                            mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                                | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                        ) =>
                    {
                        let vty = soa
                            .action
                            .vec_recv()
                            .and_then(|a| cx.func.values.get(a))
                            .map(|d| cx.table.pointee(d.ty).unwrap_or(d.ty))
                            .filter(|&t| is_global_vec_ty(cx.table, t));
                        return (vty, vty.and_then(elem_def_of_vec), false);
                    }
                    Some(OpKind::Cast {
                        kind:
                            CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Subtype
                            | CastKind::Transmute,
                        v: inner,
                        ..
                    }) => cur = cx.peel(*inner),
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
                    ) if path.as_slice() == [Proj::Deref] => cur = cx.peel(*inner),
                    _ => break,
                }
            }
            (None, None, true)
        }
        Some(OpKind::Deref(ptr)) => {
            let vty =
                if let Some(OpKind::BorrowView { root, path, .. }) = cx.def_kind(cx.peel(*ptr)) {
                    let mut cur_ty = match *root {
                        Root::Cell(c) => cx.func.cells.get(c).map(|d| d.ty),
                        Root::Value(rv) => cx.func.values.get(rv).map(|d| d.ty),
                    };
                    let mut found = None;
                    for step in path {
                        if let Some(t) = cur_ty {
                            if is_global_vec_ty(cx.table, t) && matches!(step, Proj::Field { .. }) {
                                found = Some(t);
                            }
                        }
                        cur_ty = match (cur_ty, step) {
                            (Some(t), Proj::Deref) => cx.table.pointee(t),
                            (Some(_), Proj::Field { ty, .. }) => Some(*ty),
                            _ => None,
                        };
                    }
                    found
                } else {
                    None
                };
            (vty, vty.and_then(elem_def_of_vec), false)
        }
        _ => (None, None, false),
    }
}

/// Returns the shift operand `k` when `v` is proven to equal `1 << k` (either directly via an
/// unsigned `Shl` op or via a `Vec` constructed by a `ReturnVecLen::OneShlParam` callee with no
/// intervening length mutation).
pub(super) fn witness_one_shl_shift(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    v: ValueId,
) -> Option<ValueId> {
    let p = resolve_pure_slice_len(cx, v);
    if let Some(OpKind::Binary {
        op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
        l,
        r,
        ty,
    }) = cx.def_kind(p)
    {
        if matches!(cx.table.int_info(*ty), Some((false, _))) && cx.const_unsigned(*l) == Some(1) {
            return Some(cx.peel(*r));
        }
    }
    if let Some(WitnessVecLen::OneShl { shift, .. }) =
        resolve_container_len_origin(cx, arena_facts, p, false)
    {
        return Some(shift);
    }
    None
}

pub(super) fn witness_aggregate_field_is_mutated(
    cx: &WitnessCheckCx<'_>,
    base_canon: ValueId,
    target_field: u32,
) -> bool {
    let is_union = matches!(
        cx.table
            .get(cx.table.peeled(cx.func.values[base_canon].ty))
            .map(|d| &d.kind),
        Some(TypeKind::Adt {
            kind: AdtKind::Union { .. },
            ..
        })
    );
    for blk in &cx.func.blocks {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::SetField { base, field, .. } if cx.peel(*base) == base_canon => {
                    if is_union || *field == target_field {
                        return true;
                    }
                }
                OpKind::SetDiscriminant { base, .. } if cx.peel(*base) == base_canon => {
                    return true;
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: true,
                } if cx.peel(*v) == base_canon => {
                    if is_union {
                        return true;
                    }
                    let sibling_only = matches!(
                        path.first(),
                        Some(Proj::Field { field, .. }) if *field != target_field
                    );
                    if !sibling_only {
                        return true;
                    }
                }
                OpKind::RawView {
                    root: Root::Value(v),
                    ..
                } if cx.peel(*v) == base_canon => {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

fn strip_final_vec_field_proj<'a>(
    cx: &WitnessCheckCx<'_>,
    root: Root,
    path: &'a [Proj],
) -> Option<&'a [Proj]> {
    let last_idx = path.len().checked_sub(1)?;
    let mut cur = match root {
        Root::Cell(c) => cx.func.cells.get(c)?.ty,
        Root::Value(v) => cx.func.values.get(v)?.ty,
    };
    for (idx, step) in path.iter().enumerate() {
        if idx == last_idx {
            let is_len_field = match step {
                Proj::Field { field, .. } => {
                    is_global_vec_ty(cx.table, cur)
                        && cx
                            .interns
                            .is_none_or(|i| is_vec_len_field(cx.table, i, cur, *field))
                }
                _ => false,
            };
            return is_len_field.then_some(&path[..last_idx]);
        }
        match step {
            Proj::Deref => {
                cur = match cx.table.get(cx.table.peeled(cur)).map(|d| &d.kind) {
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => *pointee,
                    _ => return None,
                };
            }
            Proj::Field { ty, .. } => cur = *ty,
            _ => return None,
        }
    }
    None
}

fn is_ref_or_ptr_val(cx: &WitnessCheckCx<'_>, val: ValueId) -> bool {
    cx.func.values.get(val).is_some_and(|d| {
        matches!(
            cx.table.get(cx.table.peeled(d.ty)).map(|td| &td.kind),
            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
        )
    })
}

pub(super) fn is_safe_ref_val(cx: &WitnessCheckCx<'_>, val: ValueId) -> bool {
    cx.func.values.get(val).is_some_and(|d| {
        !cx.table.crosses_transparent_union(d.ty)
            && matches!(
                cx.table.get(cx.table.peeled(d.ty)).map(|td| &td.kind),
                Some(TypeKind::Reference { .. })
            )
    })
}

fn borrow_path_is_safe_ref_chain(cx: &WitnessCheckCx<'_>, root: Root, eff_path: &[Proj]) -> bool {
    let (mut cur_ty, start_idx) = match root {
        Root::Cell(c) => {
            let Some(decl) = cx.func.cells.get(c) else {
                return false;
            };
            (decl.ty, 0usize)
        }
        Root::Value(v) => {
            let vp = cx.peel(v);
            let Some(decl) = cx.func.values.get(vp) else {
                return false;
            };
            if matches!(eff_path.first(), Some(Proj::Deref)) {
                if cx.table.crosses_transparent_union(decl.ty) {
                    return false;
                }
                match cx.table.get(cx.table.peeled(decl.ty)).map(|d| &d.kind) {
                    Some(TypeKind::Reference { pointee, .. }) => (*pointee, 1usize),
                    Some(TypeKind::RawPointer { .. }) => return false,
                    _ if matches!(cx.def_kind(vp), Some(OpKind::BorrowView { .. })) => {
                        // Synthetic JIR-R `BorrowView` carries the pointee type directly; the
                        // enclosing loop validates `vp` on the next iteration.
                        (decl.ty, 1usize)
                    }
                    _ => return false,
                }
            } else {
                (decl.ty, 0usize)
            }
        }
    };
    for step in &eff_path[start_idx..] {
        if cx.table.crosses_transparent_union(cur_ty) {
            return false;
        }
        match step {
            Proj::Deref => {
                let Some(TypeKind::Reference { pointee, .. }) =
                    cx.table.get(cx.table.peeled(cur_ty)).map(|d| &d.kind)
                else {
                    return false;
                };
                cur_ty = *pointee;
            }
            Proj::Field { field, ty } => {
                if non_union_field_ty(cx, cur_ty, *field).is_none() {
                    return false;
                }
                cur_ty = *ty;
            }
            _ => return false,
        }
    }
    true
}

/// Phase 2 container-root canonicalizer shared by `vec_container_root`, `vec_container_root_of_ref`,
/// and `elem_ptr_container_root`.
fn canonicalize_container_path(
    cx: &WitnessCheckCx<'_>,
    mut cur: ValueId,
    mut strip_trailing_vec_field: bool,
    reject_non_place: bool,
) -> Option<VecContainerRoot> {
    let mut expect_ref = strip_trailing_vec_field
        || is_ref_or_ptr_val(cx, cur)
        || matches!(cx.def_kind(cur), Some(OpKind::BorrowView { .. }));
    let mut rev_steps: Vec<VecContainerStep> = Vec::new();
    for _ in 0..16 {
        match cx.def_kind(cur) {
            Some(OpKind::RawView { .. }) if reject_non_place => return None,
            Some(OpKind::BorrowView { root, path, .. }) if expect_ref => {
                let eff_path = if strip_trailing_vec_field {
                    let Some(trimmed) = strip_final_vec_field_proj(cx, *root, path) else {
                        if reject_non_place {
                            return None;
                        }
                        break;
                    };
                    strip_trailing_vec_field = false;
                    trimmed
                } else {
                    path.as_slice()
                };
                if !eff_path
                    .iter()
                    .all(|p| matches!(p, Proj::Deref | Proj::Field { .. }))
                {
                    if reject_non_place {
                        return None;
                    }
                    break;
                }
                if reject_non_place && !borrow_path_is_safe_ref_chain(cx, *root, eff_path) {
                    return None;
                }
                match *root {
                    Root::Cell(c) => {
                        for p in eff_path.iter().rev() {
                            match p {
                                Proj::Deref => rev_steps.push(VecContainerStep::Deref),
                                Proj::Field { field, .. } => {
                                    rev_steps.push(VecContainerStep::Field(*field));
                                }
                                _ => break,
                            }
                        }
                        rev_steps.reverse();
                        return Some(VecContainerRoot {
                            base: VecContainerBase::Cell(c),
                            steps: rev_steps,
                        });
                    }
                    Root::Value(inner) => {
                        if matches!(eff_path.first(), Some(Proj::Deref)) {
                            for p in eff_path[1..].iter().rev() {
                                match p {
                                    Proj::Deref => rev_steps.push(VecContainerStep::Deref),
                                    Proj::Field { field, .. } => {
                                        rev_steps.push(VecContainerStep::Field(*field));
                                    }
                                    _ => break,
                                }
                            }
                            cur = cx.peel(inner);
                            expect_ref = true;
                        } else {
                            for p in eff_path.iter().rev() {
                                match p {
                                    Proj::Deref => rev_steps.push(VecContainerStep::Deref),
                                    Proj::Field { field, .. } => {
                                        rev_steps.push(VecContainerStep::Field(*field));
                                    }
                                    _ => break,
                                }
                            }
                            cur = cx.peel(inner);
                            expect_ref = false;
                        }
                        continue;
                    }
                }
            }
            Some(OpKind::Deref(ptr)) if !strip_trailing_vec_field => {
                if reject_non_place && expect_ref && !is_safe_ref_val(cx, cur) {
                    return None;
                }
                if expect_ref {
                    rev_steps.push(VecContainerStep::Deref);
                }
                cur = cx.peel(*ptr);
                expect_ref = true;
                continue;
            }
            Some(OpKind::Field {
                base,
                variant: None,
                field,
            }) if !expect_ref && !strip_trailing_vec_field => {
                rev_steps.push(VecContainerStep::Field(*field));
                cur = cx.peel(*base);
                continue;
            }
            Some(OpKind::CellLoad(c)) if !strip_trailing_vec_field => {
                if reject_non_place && expect_ref && !is_safe_ref_val(cx, cur) {
                    return None;
                }
                if expect_ref {
                    rev_steps.push(VecContainerStep::Deref);
                }
                rev_steps.reverse();
                return Some(VecContainerRoot {
                    base: VecContainerBase::Cell(*c),
                    steps: rev_steps,
                });
            }
            Some(OpKind::Cast {
                kind:
                    kind @ (CastKind::PointerCoercion
                    | CastKind::PtrToPtr
                    | CastKind::Subtype
                    | CastKind::Transmute),
                v: inner,
                from,
                to,
            }) if !strip_trailing_vec_field
                && (range::same_slice_or_str_pointer(cx.table, *to, *from)
                    || *kind == CastKind::PointerCoercion) =>
            {
                cur = cx.peel(*inner);
                continue;
            }
            _ => break,
        }
    }
    if strip_trailing_vec_field && reject_non_place {
        return None;
    }
    if reject_non_place && expect_ref && !is_safe_ref_val(cx, cur) {
        return None;
    }
    if expect_ref {
        rev_steps.push(VecContainerStep::Deref);
    }
    rev_steps.reverse();
    Some(VecContainerRoot {
        base: VecContainerBase::Value(cur),
        steps: rev_steps,
    })
}

/// Canonicalizes a reference/pointer operand (such as `StoreThrough.ptr` or `VecPush.args[0]`)
/// into its [`VecContainerRoot`] when it describes a non-raw, non-indexed place path.
pub(super) fn vec_container_root_of_ref(
    cx: &WitnessCheckCx<'_>,
    ptr: ValueId,
) -> Option<VecContainerRoot> {
    canonicalize_container_path(cx, cx.peel(ptr), false, true)
}

/// For a safe indexed element pointer (`ElemPtr`), returns the [`VecContainerRoot`] of the
/// underlying slice/array/Vec container being indexed (used by `DisjointPlace`).
pub(super) fn elem_ptr_container_root(
    cx: &WitnessCheckCx<'_>,
    ptr: ValueId,
) -> Option<VecContainerRoot> {
    if !cx.ptr_is_safe_elem_ptr(ptr) {
        return None;
    }
    let mut cur = cx.peel(ptr);
    for _ in 0..8 {
        match cx.def_kind(cur) {
            Some(OpKind::Intrinsic { name, args, .. })
                if cx.interns.and_then(|i| i.str(*name)) == Some("slice_get_unchecked") =>
            {
                let &slice = args.first()?;
                return container_root_of_slice_or_vec(cx, slice);
            }
            Some(OpKind::SoaVec(soa)) => match soa.action {
                mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } => {
                    return container_root_of_slice_or_vec(cx, slice);
                }
                _ => return None,
            },
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(StandardOperation::VecIndex | StandardOperation::VecIndexMut),
                args,
                ..
            }) => {
                let &vec_ref = args.first()?;
                return vec_container_root_of_ref(cx, vec_ref);
            }
            Some(OpKind::BorrowView { root, path, .. }) => {
                if let Some(idx_pos) = path
                    .iter()
                    .position(|p| matches!(p, Proj::Index(_) | Proj::ConstantIndex { .. }))
                {
                    let prefix = &path[..idx_pos];
                    if !prefix
                        .iter()
                        .all(|p| matches!(p, Proj::Deref | Proj::Field { .. }))
                    {
                        return None;
                    }
                    match *root {
                        Root::Cell(c) => {
                            let steps = prefix
                                .iter()
                                .filter_map(|p| match p {
                                    Proj::Deref => Some(VecContainerStep::Deref),
                                    Proj::Field { field, .. } => {
                                        Some(VecContainerStep::Field(*field))
                                    }
                                    _ => None,
                                })
                                .collect();
                            return Some(VecContainerRoot {
                                base: VecContainerBase::Cell(c),
                                steps,
                            });
                        }
                        Root::Value(v) => {
                            if prefix.is_empty() || prefix == [Proj::Deref] {
                                return container_root_of_slice_or_vec(cx, v);
                            }
                            let mut base_root = vec_container_root_of_ref(cx, v)?;
                            let extra_start =
                                usize::from(matches!(prefix.first(), Some(Proj::Deref)));
                            for step in &prefix[extra_start..] {
                                match step {
                                    Proj::Deref => base_root.steps.push(VecContainerStep::Deref),
                                    Proj::Field { field, .. } => {
                                        base_root.steps.push(VecContainerStep::Field(*field));
                                    }
                                    _ => return None,
                                }
                            }
                            return Some(base_root);
                        }
                    }
                }
                match *root {
                    Root::Value(v) => cur = cx.peel(v),
                    Root::Cell(_) => return None,
                }
            }
            _ => return None,
        }
    }
    None
}

fn container_root_of_slice_or_vec(
    cx: &WitnessCheckCx<'_>,
    mut v: ValueId,
) -> Option<VecContainerRoot> {
    for _ in 0..8 {
        v = cx.peel(v);
        match cx.def_kind(v) {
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
            }) => {
                v = *args.first()?;
                continue;
            }
            Some(OpKind::NativeVec(nv))
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                ) =>
            {
                v = nv.action.vec_recv()?;
                continue;
            }
            Some(OpKind::SoaVec(soa))
                if matches!(
                    soa.action,
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                ) =>
            {
                v = soa.action.vec_recv()?;
                continue;
            }
            Some(OpKind::Cast {
                kind:
                    CastKind::PointerCoercion
                    | CastKind::PtrToPtr
                    | CastKind::Subtype
                    | CastKind::Transmute,
                v: inner,
                ..
            }) => {
                v = *inner;
                continue;
            }
            Some(OpKind::BorrowView {
                root: Root::Value(inner),
                path,
                ..
            }) if path.as_slice() == [Proj::Deref] => {
                v = *inner;
                continue;
            }
            _ => break,
        }
    }
    vec_container_root_of_ref(cx, v)
}

/// Returns `true` iff two [`VecContainerRoot`]s are provably memory-disjoint:
/// 1. Distinct stack cells with no `Deref` step.
/// 2. A local stack cell (no `Deref`) vs an entry-parameter reference with no inner `Deref`.
/// 3. Identical base diverging at distinct fields of a non-union struct/tuple, with no `Deref`
///    in either suffix past the diverging field.
pub(super) fn vec_roots_provably_disjoint(
    cx: &WitnessCheckCx<'_>,
    a: &VecContainerRoot,
    b: &VecContainerRoot,
) -> bool {
    match (a.base, b.base) {
        (VecContainerBase::Cell(ca), VecContainerBase::Cell(cb)) if ca != cb => {
            return !a.steps.contains(&VecContainerStep::Deref)
                && !b.steps.contains(&VecContainerStep::Deref);
        }
        (VecContainerBase::Cell(_), VecContainerBase::Value(vb)) => {
            return !a.steps.contains(&VecContainerStep::Deref)
                && !b.has_inner_deref()
                && cx
                    .def_use()
                    .param_site(cx.peel(vb))
                    .is_some_and(|(blk, _)| blk.0 == 0);
        }
        (VecContainerBase::Value(va), VecContainerBase::Cell(_)) => {
            return !b.steps.contains(&VecContainerStep::Deref)
                && !a.has_inner_deref()
                && cx
                    .def_use()
                    .param_site(cx.peel(va))
                    .is_some_and(|(blk, _)| blk.0 == 0);
        }
        (VecContainerBase::Cell(ca), VecContainerBase::Cell(cb)) if ca == cb => {}
        (VecContainerBase::Value(va), VecContainerBase::Value(vb))
            if same_ssa_value(cx, va, vb, 0) => {}
        _ => return false,
    }

    let mut cur_ty = match a.base {
        VecContainerBase::Cell(c) => cx.func.cells.get(c).map(|d| d.ty),
        VecContainerBase::Value(v) => cx.func.values.get(v).map(|d| d.ty),
    };
    let min_len = a.steps.len().min(b.steps.len());
    for i in 0..min_len {
        let Some(ty) = cur_ty else {
            return false;
        };
        if cx.table.crosses_transparent_union(ty) {
            return false;
        }
        if a.steps[i] == b.steps[i] {
            cur_ty = match a.steps[i] {
                VecContainerStep::Deref => cx.table.pointee(ty),
                VecContainerStep::Field(f) => non_union_field_ty(cx, ty, f),
            };
            continue;
        }
        if let (VecContainerStep::Field(fa), VecContainerStep::Field(fb)) = (a.steps[i], b.steps[i])
        {
            if fa != fb
                && non_union_field_ty(cx, ty, fa).is_some()
                && non_union_field_ty(cx, ty, fb).is_some()
                && !a.steps[i + 1..].contains(&VecContainerStep::Deref)
                && !b.steps[i + 1..].contains(&VecContainerStep::Deref)
            {
                return true;
            }
        }
        return false;
    }
    false
}

fn non_union_field_ty(cx: &WitnessCheckCx<'_>, ty: TypeId, field: u32) -> Option<TypeId> {
    let desc = cx.table.get(cx.table.peeled(ty))?;
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.get(crate::jir::types::FieldIdx(field)).map(|f| f.ty),
        TypeKind::Tuple(elems) => elems.get(field as usize).copied(),
        _ => None,
    }
}

pub(super) fn vec_container_root(cx: &WitnessCheckCx<'_>, v: ValueId) -> Option<VecContainerRoot> {
    let mut cur = cx.peel(v);
    let mut strip_trailing_vec_field = false;
    // Phase 1: peel length/slice wrappers to reach the `Vec` value or `&[mut] Vec` reference.
    for _ in 0..8 {
        match cx.def_kind(cur) {
            Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ..
            }) => {
                cur = match peel_witness_slice_source(cx, *slice) {
                    Ok(len) => len,
                    Err(root) => root,
                };
                continue;
            }
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecLen
                        | StandardOperation::VecAsSlice
                        | StandardOperation::NativeVecAsSlice
                        | StandardOperation::VecAsMutSlice
                        | StandardOperation::NativeVecAsMutSlice
                        | StandardOperation::StrLen,
                    ),
                args,
                ..
            }) => {
                cur = cx.peel(*args.first()?);
                continue;
            }
            Some(OpKind::NativeVec(nv))
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::Len { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                ) =>
            {
                cur = cx.peel(nv.action.vec_recv()?);
                continue;
            }
            Some(OpKind::SoaVec(soa))
                if matches!(
                    soa.action,
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                ) =>
            {
                cur = cx.peel(soa.action.vec_recv()?);
                continue;
            }
            Some(OpKind::Field { base, .. })
                if cx
                    .func
                    .values
                    .get(*base)
                    .is_some_and(|d| is_global_vec_ty(cx.table, d.ty)) =>
            {
                cur = cx.peel(*base);
                continue;
            }
            Some(OpKind::Deref(ptr)) if cx.unsigned_bits(cur).is_some() => {
                cur = cx.peel(*ptr);
                strip_trailing_vec_field = true;
                break;
            }
            Some(OpKind::Cast {
                kind:
                    kind @ (CastKind::PointerCoercion
                    | CastKind::PtrToPtr
                    | CastKind::Subtype
                    | CastKind::Transmute),
                v: inner,
                from,
                to,
            }) if range::same_slice_or_str_pointer(cx.table, *to, *from)
                || *kind == CastKind::PointerCoercion =>
            {
                cur = cx.peel(*inner);
                continue;
            }
            _ => break,
        }
    }
    canonicalize_container_path(cx, cur, strip_trailing_vec_field, false)
}

pub(super) fn same_vec_container_root(
    cx: &WitnessCheckCx<'_>,
    a: &VecContainerRoot,
    b: &VecContainerRoot,
) -> bool {
    if a.steps != b.steps {
        return false;
    }
    match (a.base, b.base) {
        (VecContainerBase::Cell(ca), VecContainerBase::Cell(cb)) => ca == cb,
        (VecContainerBase::Value(va), VecContainerBase::Value(vb)) => same_ssa_value(cx, va, vb, 0),
        _ => false,
    }
}

pub(super) fn same_ssa_value(
    cx: &WitnessCheckCx<'_>,
    a: ValueId,
    b: ValueId,
    depth: usize,
) -> bool {
    let pa = cx.peel(a);
    let pb = cx.peel(b);
    if pa == pb {
        return true;
    }
    if let (Some(ca), Some(cb)) = (cx.const_unsigned(pa), cx.const_unsigned(pb)) {
        if ca == cb {
            return true;
        }
    }
    if depth >= 6 {
        return false;
    }
    if matches!(
        cx.def_kind(pa),
        Some(OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            ..
        })
    ) || matches!(
        cx.def_kind(pb),
        Some(OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            ..
        })
    ) {
        let ra = resolve_pure_slice_len_at(cx, pa, depth + 1);
        let rb = resolve_pure_slice_len_at(cx, pb, depth + 1);
        if (ra != pa || rb != pb) && same_ssa_value(cx, ra, rb, depth + 1) {
            return true;
        }
    }
    match (cx.def_kind(pa), cx.def_kind(pb)) {
        (
            Some(OpKind::Unary { op: op1, v: v1, .. }),
            Some(OpKind::Unary { op: op2, v: v2, .. }),
        ) if op1 == op2 => same_ssa_value(cx, *v1, *v2, depth + 1),
        (
            Some(OpKind::Binary {
                op: op1,
                l: l1,
                r: r1,
                ty: t1,
            }),
            Some(OpKind::Binary {
                op: op2,
                l: l2,
                r: r2,
                ty: t2,
            }),
        ) if op1 == op2 && t1 == t2 => {
            same_ssa_value(cx, *l1, *l2, depth + 1) && same_ssa_value(cx, *r1, *r2, depth + 1)
        }
        (
            Some(OpKind::Cast {
                kind: k1,
                v: v1,
                from: f1,
                to: t1,
            }),
            Some(OpKind::Cast {
                kind: k2,
                v: v2,
                from: f2,
                to: t2,
            }),
        ) if k1 == k2 && f1 == f2 && t1 == t2 => same_ssa_value(cx, *v1, *v2, depth + 1),
        (
            Some(OpKind::Field {
                base: b1,
                variant: v1,
                field: f1,
            }),
            Some(OpKind::Field {
                base: b2,
                variant: v2,
                field: f2,
            }),
        ) if v1 == v2 && f1 == f2 => same_ssa_value(cx, *b1, *b2, depth + 1),
        (Some(OpKind::Deref(p1)), Some(OpKind::Deref(p2))) => {
            if !same_ssa_value(cx, *p1, *p2, depth + 1) {
                return false;
            }
            if let Some(rk) = vec_container_root_of_ref(cx, *p1).filter(|r| !r.has_inner_deref()) {
                memory_preserved_between_values(
                    cx,
                    pa,
                    pb,
                    MemoryCheckMode::DisjointPlace(&rk),
                    None,
                )
            } else {
                memory_preserved_between_values(cx, pa, pb, MemoryCheckMode::AnyWrite, None)
            }
        }
        (Some(OpKind::CellLoad(c1)), Some(OpKind::CellLoad(c2))) => {
            c1 == c2
                && memory_preserved_between_values(cx, pa, pb, MemoryCheckMode::CellLoad(*c1), None)
        }
        (
            Some(OpKind::BorrowView {
                root: r1, path: p1, ..
            }),
            Some(OpKind::BorrowView {
                root: r2, path: p2, ..
            }),
        )
        | (
            Some(OpKind::RawView {
                root: r1, path: p1, ..
            }),
            Some(OpKind::RawView {
                root: r2, path: p2, ..
            }),
        ) => {
            let roots_eq = match (r1, r2) {
                (Root::Cell(c1), Root::Cell(c2)) => c1 == c2,
                (Root::Value(v1), Root::Value(v2)) => same_ssa_value(cx, *v1, *v2, depth + 1),
                _ => false,
            };
            roots_eq && p1 == p2
        }
        (
            Some(OpKind::SliceView { ptr: p1, len: l1 }),
            Some(OpKind::SliceView { ptr: p2, len: l2 }),
        ) => same_ssa_value(cx, *p1, *p2, depth + 1) && same_ssa_value(cx, *l1, *l2, depth + 1),
        (
            Some(OpKind::Call {
                semantic: CallSemantic::Standard(op1),
                args: a1,
                ..
            }),
            Some(OpKind::Call {
                semantic: CallSemantic::Standard(op2),
                args: a2,
                ..
            }),
        ) if op1 == op2
            && is_witness_read_only_std_op(*op1)
            && a1.len() == a2.len()
            && a1
                .iter()
                .zip(a2.iter())
                .all(|(&x, &y)| same_ssa_value(cx, x, y, depth + 1)) =>
        {
            memory_preserved_between_values(cx, pa, pb, MemoryCheckMode::AnyWrite, None)
        }
        (Some(OpKind::NativeVec(a)), Some(OpKind::NativeVec(b)))
            if a.action.std_op() == b.action.std_op()
                && is_witness_read_only_std_op(a.action.std_op()) =>
        {
            let mut b1 = [ValueId(0); 3];
            let mut b2 = [ValueId(0); 3];
            let a1 = a.action.args_buf(&mut b1);
            let a2 = b.action.args_buf(&mut b2);
            a1.len() == a2.len()
                && a1
                    .iter()
                    .zip(a2.iter())
                    .all(|(&x, &y)| same_ssa_value(cx, x, y, depth + 1))
                && memory_preserved_between_values(cx, pa, pb, MemoryCheckMode::AnyWrite, None)
        }
        (Some(OpKind::SoaVec(a)), Some(OpKind::SoaVec(b)))
            if a.meta == b.meta
                && a.action.std_op() == b.action.std_op()
                && a.action.intrinsic_name() == b.action.intrinsic_name()
                && super::anchored::is_witness_read_only_soa_vec(&a.action) =>
        {
            let mut b1 = [ValueId(0); 3];
            let mut b2 = [ValueId(0); 3];
            let a1 = a.action.args_buf(&mut b1);
            let a2 = b.action.args_buf(&mut b2);
            let args_eq = a1.len() == a2.len()
                && a1
                    .iter()
                    .zip(a2.iter())
                    .all(|(&x, &y)| same_ssa_value(cx, x, y, depth + 1));
            args_eq
                && (a.effects().is_pure()
                    || memory_preserved_between_values(cx, pa, pb, MemoryCheckMode::AnyWrite, None))
        }
        (
            Some(OpKind::Call {
                semantic: s1 @ CallSemantic::Host(_),
                args: a1,
                ..
            }),
            Some(OpKind::Call {
                semantic: s2 @ CallSemantic::Host(_),
                args: a2,
                ..
            }),
        ) if a1.len() == a2.len() => {
            let Some(interns) = cx.interns else {
                return false;
            };
            let p1 = crate::analysis::effects::classify_pure_js_string_op(
                cx.func,
                cx.table,
                interns,
                s1,
                a1,
                Some(pa),
            );
            let p2 = crate::analysis::effects::classify_pure_js_string_op(
                cx.func,
                cx.table,
                interns,
                s2,
                a2,
                Some(pb),
            );
            p1.is_some()
                && p1 == p2
                && a1
                    .iter()
                    .zip(a2.iter())
                    .all(|(&x, &y)| same_ssa_value(cx, x, y, depth + 1))
        }
        _ => false,
    }
}

pub(super) fn is_length_like_expr(cx: &WitnessCheckCx<'_>, v: ValueId) -> bool {
    let p = cx.peel(v);
    match cx.def_kind(p) {
        Some(OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            ..
        }) => true,
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::VecLen | StandardOperation::StrLen),
            ..
        }) => true,
        Some(OpKind::NativeVec(nv))
            if matches!(nv.action, mires_jir_ssa::repr::NativeVecAction::Len { .. }) =>
        {
            true
        }
        Some(OpKind::Field { base, .. }) => cx
            .func
            .values
            .get(*base)
            .is_some_and(|def| is_global_vec_ty(cx.table, def.ty)),
        Some(OpKind::Deref(ptr)) => {
            matches!(
                cx.def_kind(cx.peel(*ptr)),
                Some(OpKind::BorrowView { .. } | OpKind::RawView { .. })
            )
        }
        _ => false,
    }
}

/// Resolves a length-like expression (`VecLen`, `PtrMetadata(VecAsSlice)`, `Field(vec, len)`, etc.)
/// to a known constructor / counted-push-loop length origin when memory preservation holds between
/// initialization and the length read.
///
/// - When `allow_monotone_push == false`: certifies `len_op == origin` (exact equality).
/// - When `allow_monotone_push == true`: certifies `origin <= len_op` (monotone lower bound).
pub(super) fn resolve_container_len_origin(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    len_op: ValueId,
    allow_monotone_push: bool,
) -> Option<WitnessVecLen> {
    let key = (cx.peel(len_op), allow_monotone_push);
    if let Some(&cached) = cx.container_len_origin_cache.borrow().get(&key) {
        return cached;
    }
    let res = compute_container_len_origin(cx, arena_facts, len_op, allow_monotone_push);
    cx.container_len_origin_cache.borrow_mut().insert(key, res);
    res
}

fn compute_container_len_origin(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    len_op: ValueId,
    allow_monotone_push: bool,
) -> Option<WitnessVecLen> {
    if !is_length_like_expr(cx, len_op) {
        return None;
    }
    let len_loc = len_snapshot_site(cx, len_op)?;
    let root = vec_container_root(cx, len_op)?;
    let (target_vec_ty, target_elem_def, is_plain_slice) = witness_vec_len_meta(cx, len_op);
    let check_preserved = |init_loc: OpLoc| {
        cx.memory_preserved_between(
            init_loc,
            len_loc,
            MemoryCheckMode::VecOrSliceLen(VecLenCheck {
                allow_monotone_push,
                target_root: Some(&root),
                target_vec_ty,
                target_elem_def,
                is_plain_slice,
            }),
            arena_facts,
        )
    };

    // Case 1: unboxed SSA `Vec` value.
    if root.steps.is_empty() {
        if let VecContainerBase::Value(v) = root.base {
            if let Some(ctor_len) = witness_vec_ctor_len(cx, arena_facts, v) {
                let ctor_loc = def_op_loc(cx, cx.peel(v))?;
                if check_preserved(ctor_loc) {
                    return Some(ctor_len);
                }
            }
        }
    }

    // Case 2: local `Vec` cell with a unique dominating `CellStore`.
    let cell_id = match (root.base, root.steps.as_slice()) {
        (VecContainerBase::Cell(c), []) => Some(c),
        (VecContainerBase::Value(v), [] | [VecContainerStep::Deref]) => match cx.def_kind(v) {
            Some(OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                ..
            }) if path.is_empty() => Some(*c),
            Some(OpKind::CellLoad(c)) => Some(*c),
            _ => None,
        },
        _ => None,
    }?;

    let mut unique_store: Option<(OpLoc, ValueId)> = None;
    for (bid, blk) in cx.func.blocks.iter_enumerated() {
        for (oi, op) in blk.all_ops().enumerate() {
            if let OpKind::CellStore { cell, v } = &op.kind {
                if *cell == cell_id {
                    if unique_store.is_some() {
                        return None;
                    }
                    unique_store = Some((
                        OpLoc {
                            block: bid,
                            index: oi,
                        },
                        *v,
                    ));
                }
            }
        }
    }
    let (store_loc, stored_v) = unique_store?;
    let store_doms_len = if store_loc.block == len_loc.block {
        store_loc.index < len_loc.index
    } else {
        cx.cfg().doms.dominates(store_loc.block, len_loc.block)
    };
    if !store_doms_len {
        return None;
    }

    // If initialized empty (`Vec::new` / `with_capacity`), check counted `0..N` push loop first
    // (which itself verifies single store, single unconditional push in `0..N`, zero other
    // mutations/escapes, and every post-loop read dominated by loop exit).
    if is_empty_vec_ctor(cx, stored_v) {
        if let Some(loop_n) = witness_counted_push_loop_len(cx, cell_id) {
            return Some(WitnessVecLen::Dynamic(loop_n));
        }
    }

    let ctor_len = witness_vec_ctor_len(cx, arena_facts, stored_v)?;
    if check_preserved(store_loc) {
        return Some(ctor_len);
    }
    None
}

fn witness_counted_push_loop_len(cx: &WitnessCheckCx<'_>, cid: CellId) -> Option<ValueId> {
    let n_vals = cx.func.values.len();
    let mut defs: Vec<Option<(RBlockId, usize)>> = vec![None; n_vals];
    let mut canon: Vec<ValueId> = (0..n_vals).map(|i| ValueId(i as u32)).collect();
    let mut cell_borrows: BTreeMap<ValueId, CellId> = BTreeMap::new();

    for (bid, blk) in cx.func.blocks.iter_enumerated() {
        for (oi, op) in blk.all_ops().enumerate() {
            if let Some(res) = op.result {
                defs[res.0 as usize] = Some((bid, oi));
                canon[res.0 as usize] = cx.peel(res);
                if let OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                } = &op.kind
                {
                    if path.is_empty() {
                        cell_borrows.insert(res, *c);
                    }
                }
            }
        }
    }
    for _ in 0..4 {
        let mut changed = false;
        for blk in &cx.func.blocks {
            for op in blk.all_ops() {
                let Some(res) = op.result else { continue };
                if cell_borrows.contains_key(&res) {
                    continue;
                }
                let src = match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => Some(*s),
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path,
                        ..
                    } if matches!(path.as_slice(), [] | [Proj::Deref]) => Some(*s),
                    _ => None,
                };
                if let Some(c) = src.and_then(|s| cell_borrows.get(&s).copied()) {
                    cell_borrows.insert(res, c);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    find_counted_push_loop_len(
        cx.func,
        cx.table,
        &cx.cfg().doms,
        &defs,
        &canon,
        cid,
        &cell_borrows,
    )
}

fn origin_matches_value(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    origin: WitnessVecLen,
    other: ValueId,
    origin_is_guard: bool,
    depth: u8,
) -> bool {
    match origin {
        WitnessVecLen::Dynamic(n) => {
            if same_ssa_value(cx, n, other, 0) {
                return true;
            }
            if depth < 2 {
                if origin_is_guard {
                    same_length_value_depth(cx, arena_facts, n, other, depth + 1)
                } else {
                    same_length_value_depth(cx, arena_facts, other, n, depth + 1)
                }
            } else {
                false
            }
        }
        WitnessVecLen::Const(c) => cx.const_unsigned(other) == Some(c),
        WitnessVecLen::SliceOf(slice_root) => {
            if let Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: other_slice,
                ..
            }) = cx.def_kind(cx.peel(other))
            {
                if let Err(other_root) = peel_witness_slice_source(cx, *other_slice) {
                    if same_ssa_value(cx, slice_root, other_root, 0) {
                        return true;
                    }
                }
            }
            false
        }
        WitnessVecLen::OneShl { shift, .. } => witness_one_shl_shift(cx, arena_facts, other)
            .is_some_and(|os| same_ssa_value(cx, shift, os, 0)),
    }
}

fn origins_match(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    guard_origin: WitnessVecLen,
    site_origin: WitnessVecLen,
    depth: u8,
) -> bool {
    match (guard_origin, site_origin) {
        (WitnessVecLen::Const(a), WitnessVecLen::Const(b)) => a <= b,
        (WitnessVecLen::Dynamic(a), WitnessVecLen::Dynamic(b)) => {
            same_ssa_value(cx, a, b, 0)
                || (depth < 2 && same_length_value_depth(cx, arena_facts, a, b, depth + 1))
        }
        (WitnessVecLen::SliceOf(a), WitnessVecLen::SliceOf(b)) => same_ssa_value(cx, a, b, 0),
        (
            WitnessVecLen::OneShl {
                shift: sa,
                bits: ba,
            },
            WitnessVecLen::OneShl {
                shift: sb,
                bits: bb,
            },
        ) => ba == bb && same_ssa_value(cx, sa, sb, 0),
        (WitnessVecLen::Dynamic(a), WitnessVecLen::Const(b)) => {
            cx.const_unsigned(a).is_some_and(|ca| ca <= b)
        }
        (WitnessVecLen::Const(a), WitnessVecLen::Dynamic(b)) => {
            cx.const_unsigned(b).is_some_and(|cb| a <= cb)
        }
        _ => false,
    }
}

/// Directional length relation certifying `guard_len <= site_len`.
///
/// Monotone growth (`Vec::push` / `monotone_len_vecs`) is permitted ONLY when `guard_len`'s
/// snapshot site dominates `site_len`'s snapshot site (or when `site_len` is a container whose
/// initial length matches `guard_len` with no intervening shrinking mutation).
pub(super) fn same_length_value(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    guard_len: ValueId,
    site_len: ValueId,
) -> bool {
    same_length_value_depth(cx, arena_facts, guard_len, site_len, 0)
}

fn same_length_value_depth(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    guard_len: ValueId,
    site_len: ValueId,
    depth: u8,
) -> bool {
    let ra = resolve_pure_slice_len(cx, guard_len);
    let rb = resolve_pure_slice_len(cx, site_len);
    if ra == rb {
        return true;
    }
    let key = (ra, rb);
    let enter = cx.same_length_memo.borrow_mut().enter(key, depth);
    let frame_idx = match enter {
        MemoEnter::Hit(res) => return res,
        MemoEnter::Cycle => return false,
        MemoEnter::Compute { frame_idx } => frame_idx,
    };
    let res = compute_same_length_value(cx, arena_facts, ra, rb, depth);
    cx.same_length_memo
        .borrow_mut()
        .exit(key, frame_idx, depth, res);
    res
}

fn compute_same_length_value(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    ra: ValueId,
    rb: ValueId,
    depth: u8,
) -> bool {
    if same_ssa_value(cx, ra, rb, 0) {
        return true;
    }
    let (ba, ka) = witness_peel_affine(cx, ra);
    let (bb, kb) = witness_peel_affine(cx, rb);
    if ka == kb && same_ssa_value(cx, ba, bb, 0) {
        return true;
    }

    // 1. Two length-like reads of the same container root or `ParamSliceEqLen` entry pair.
    if is_length_like_expr(cx, ra) && is_length_like_expr(cx, rb) {
        if let (Some(ca), Some(cb)) = (vec_container_root(cx, ra), vec_container_root(cx, rb)) {
            if same_vec_container_root(cx, &ca, &cb) {
                if let (Some(la), Some(lb)) = (len_snapshot_site(cx, ra), len_snapshot_site(cx, rb))
                {
                    let (target_vec_ty, target_elem_def, is_plain_a) = witness_vec_len_meta(cx, ra);
                    let (vty_b, edef_b, is_plain_b) = witness_vec_len_meta(cx, rb);
                    let is_plain_slice = is_plain_a && is_plain_b;
                    if la == lb {
                        return true;
                    }
                    let guard_doms_site = if la.block == lb.block {
                        la.index <= lb.index
                    } else {
                        cx.cfg().doms.dominates(la.block, lb.block)
                    };
                    let site_doms_guard = !guard_doms_site
                        && if la.block == lb.block {
                            lb.index <= la.index
                        } else {
                            cx.cfg().doms.dominates(lb.block, la.block)
                        };
                    let ordered = if guard_doms_site {
                        Some((la, lb, true))
                    } else if site_doms_guard {
                        Some((lb, la, false))
                    } else {
                        None
                    };
                    if let Some((from, to, allow_monotone_push)) = ordered {
                        let check = VecLenCheck {
                            allow_monotone_push,
                            target_root: Some(&ca),
                            target_vec_ty: target_vec_ty.or(vty_b),
                            target_elem_def: target_elem_def.or(edef_b),
                            is_plain_slice,
                        };
                        if cx.memory_preserved_between(
                            from,
                            to,
                            MemoryCheckMode::VecOrSliceLen(check),
                            arena_facts,
                        ) {
                            return true;
                        }
                    }
                }
            }

            // Check `ParamSliceEqLen` whole-program facts (e.g. `a.len() == b.len()` at entry).
            let direct_param_val = |r: &VecContainerRoot| match (r.base, r.steps.as_slice()) {
                (VecContainerBase::Value(v), [] | [VecContainerStep::Deref]) => Some(v),
                _ => None,
            };
            if let (Some(pa), Some(pb)) = (direct_param_val(&ca), direct_param_val(&cb)) {
                if let Some(facts) = arena_facts {
                    if let Some(eqs) = facts.param_slice_eq_len.get(&cx.func.item) {
                        let params = cx.func.params();
                        let matched_pair = eqs.iter().any(|eq| {
                            if let (Some(&va), Some(&vb)) =
                                (params.get(eq.param_a), params.get(eq.param_b))
                            {
                                (same_ssa_value(cx, pa, va, 0) && same_ssa_value(cx, pb, vb, 0))
                                    || (same_ssa_value(cx, pa, vb, 0)
                                        && same_ssa_value(cx, pb, va, 0))
                            } else {
                                false
                            }
                        });
                        if matched_pair {
                            let (vty_a, edef_a, plain_a) = witness_vec_len_meta(cx, ra);
                            let (vty_b, edef_b, plain_b) = witness_vec_len_meta(cx, rb);
                            let a_ok = plain_a
                                || len_snapshot_site(cx, ra).is_some_and(|la| {
                                    cx.memory_preserved_from_entry(
                                        la,
                                        MemoryCheckMode::VecOrSliceLen(VecLenCheck {
                                            allow_monotone_push: false,
                                            target_root: Some(&ca),
                                            target_vec_ty: vty_a,
                                            target_elem_def: edef_a,
                                            is_plain_slice: false,
                                        }),
                                        arena_facts,
                                    )
                                });
                            let b_ok = plain_b
                                || len_snapshot_site(cx, rb).is_some_and(|lb| {
                                    cx.memory_preserved_from_entry(
                                        lb,
                                        MemoryCheckMode::VecOrSliceLen(VecLenCheck {
                                            allow_monotone_push: true,
                                            target_root: Some(&cb),
                                            target_vec_ty: vty_b,
                                            target_elem_def: edef_b,
                                            is_plain_slice: false,
                                        }),
                                        arena_facts,
                                    )
                                });
                            if a_ok && b_ok {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Match a container length against a known constructor / `ReturnVecLen` / counted push loop
    //    length, preserving directional soundness (`guard_len <= site_len`).
    let guard_origin = resolve_container_len_origin(cx, arena_facts, ra, false);
    if let Some(go) = guard_origin {
        if origin_matches_value(cx, arena_facts, go, rb, true, depth) {
            return true;
        }
    }
    let site_origin = resolve_container_len_origin(cx, arena_facts, rb, true);
    if let Some(so) = site_origin {
        if origin_matches_value(cx, arena_facts, so, ra, false, depth) {
            return true;
        }
    }
    if let (Some(go), Some(so)) = (guard_origin, site_origin) {
        if origins_match(cx, arena_facts, go, so, depth) {
            return true;
        }
    }
    false
}
