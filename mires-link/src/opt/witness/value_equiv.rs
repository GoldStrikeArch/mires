//! SSA value, affine-offset, slice-source, and length equivalence helpers for witness checking.

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::heap::is_global_vec_ty;
use crate::jir::repr::{CellId, OpKind, Proj, Root, ValueId};
use crate::jir::semantic::{BinaryOp, CallSemantic, CastKind, StandardOperation, UnaryOp};
use crate::jir::types::TypeKind;

use super::super::range;
use super::anchored::WitnessCheckCx;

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
    depth: u8,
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
                    crate::jir::repr::RCallee::Runtime {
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
                    crate::jir::repr::RCallee::Runtime {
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
                // Non-entry slice block parameter whose incoming edges either all supply the same
                // length (mirroring `peel_slice_param_len`) or carry a lockstep `(p_len, p_slice)`
                // pair (mirroring `unify_lockstep_slice_params`).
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
                                Some(prev) if same_ssa_value(cx, prev, len, 0) => {}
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
                                    .is_ok_and(|len| same_ssa_value(cx, len, la, 0))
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

/// Resolves a length-like SSA expression (e.g. `PtrMetadata(SliceView { len })`, `VecLen`,
/// `VecAsSlice`, `VecWithCapacity`, `VecFromElem`, `StrLen`) toward an underlying canonical
/// length value or container root for structural equivalence checks.
fn resolve_len_source(cx: &WitnessCheckCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..6 {
        v = cx.peel(v);
        match cx.def_kind(v) {
            Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ..
            }) => {
                if let Ok(len) = peel_witness_slice_source(cx, *slice) {
                    v = len;
                    continue;
                }
            }
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(StandardOperation::VecLen | StandardOperation::StrLen),
                args,
                ..
            }) => {
                if let Some(&recv) = args.first() {
                    let vec_v = peel_vec_ref_value(cx, recv);
                    if let Some(len_arg) = witness_vec_ctor_len_arg(cx, vec_v) {
                        v = len_arg;
                        continue;
                    }
                }
            }
            Some(OpKind::Field { base, .. })
                if cx
                    .func
                    .values
                    .get(*base)
                    .is_some_and(|d| is_global_vec_ty(cx.table, d.ty)) =>
            {
                if let Some(len_arg) = witness_vec_ctor_len_arg(cx, cx.peel(*base)) {
                    v = len_arg;
                    continue;
                }
            }
            _ => {}
        }
        break;
    }
    cx.peel(v)
}

fn peel_vec_ref_value(cx: &WitnessCheckCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..6 {
        v = cx.peel(v);
        match cx.def_kind(v) {
            Some(OpKind::BorrowView {
                root: Root::Value(inner),
                path,
                ..
            }) if matches!(path.as_slice(), [] | [Proj::Deref]) => {
                v = *inner;
            }
            _ => break,
        }
    }
    cx.peel(v)
}

fn witness_vec_ctor_len_arg(cx: &WitnessCheckCx<'_>, v: ValueId) -> Option<ValueId> {
    let p = cx.peel(v);
    match cx.def_kind(p) {
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::VecWithCapacity),
            args,
            ..
        }) => args.last().copied(),
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::VecFromElem),
            args,
            ..
        }) => args.get(1).copied(),
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed),
            args,
            ..
        }) => args.first().copied(),
        _ => None,
    }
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
            kind: crate::jir::types::AdtKind::Union { .. },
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VecContainerStep {
    Deref,
    Field(u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VecContainerBase {
    Value(ValueId),
    Cell(CellId),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct VecContainerRoot {
    base: VecContainerBase,
    steps: Vec<VecContainerStep>,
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
            return (matches!(step, Proj::Field { .. }) && is_global_vec_ty(cx.table, cur))
                .then_some(&path[..last_idx]);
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

fn vec_container_root(cx: &WitnessCheckCx<'_>, v: ValueId) -> Option<VecContainerRoot> {
    let is_ref = |val: ValueId| {
        cx.func.values.get(val).is_some_and(|d| {
            matches!(
                cx.table.get(cx.table.peeled(d.ty)).map(|td| &td.kind),
                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
            )
        })
    };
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
            Some(OpKind::Deref(ptr)) if !is_ref(cur) => {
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
    // Phase 2: canonicalize flat and chained `BorrowView`/`Deref`/`Field`/`CellLoad` paths
    // with exact field indices preserved.
    let mut expect_ref = strip_trailing_vec_field || is_ref(cur);
    let mut rev_steps: Vec<VecContainerStep> = Vec::new();
    for _ in 0..16 {
        match cx.def_kind(cur) {
            Some(OpKind::BorrowView { root, path, .. }) if expect_ref => {
                let eff_path = if strip_trailing_vec_field {
                    let Some(trimmed) = strip_final_vec_field_proj(cx, *root, path) else {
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
                    break;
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
    if expect_ref {
        rev_steps.push(VecContainerStep::Deref);
    }
    rev_steps.reverse();
    Some(VecContainerRoot {
        base: VecContainerBase::Value(cur),
        steps: rev_steps,
    })
}

fn same_vec_container_root(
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
            same_ssa_value(cx, *p1, *p2, depth + 1)
        }
        (Some(OpKind::CellLoad(c1)), Some(OpKind::CellLoad(c2))) => c1 == c2,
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
        ) if op1 == op2 && a1.len() == a2.len() => a1
            .iter()
            .zip(a2.iter())
            .all(|(&x, &y)| same_ssa_value(cx, x, y, depth + 1)),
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

fn is_length_like_expr(cx: &WitnessCheckCx<'_>, v: ValueId) -> bool {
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
        Some(OpKind::Field { base, .. }) => cx
            .func
            .values
            .get(*base)
            .is_some_and(|def| crate::analysis::heap::is_global_vec_ty(cx.table, def.ty)),
        Some(OpKind::Deref(ptr)) => {
            matches!(
                cx.def_kind(cx.peel(*ptr)),
                Some(OpKind::BorrowView { .. } | OpKind::RawView { .. })
            )
        }
        _ => false,
    }
}

pub(super) fn same_length_value(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    a: ValueId,
    b: ValueId,
) -> bool {
    let ra = resolve_len_source(cx, a);
    let rb = resolve_len_source(cx, b);
    if same_ssa_value(cx, ra, rb, 0) {
        return true;
    }
    if is_length_like_expr(cx, ra) && is_length_like_expr(cx, rb) {
        if let (Some(ca), Some(cb)) = (vec_container_root(cx, ra), vec_container_root(cx, rb)) {
            if same_vec_container_root(cx, &ca, &cb) {
                return true;
            }
            // Also check `ParamSliceEqLen` whole-program facts (e.g. `a.len() == b.len()`).
            let direct_param_val = |r: &VecContainerRoot| match (r.base, r.steps.as_slice()) {
                (VecContainerBase::Value(v), [] | [VecContainerStep::Deref]) => Some(v),
                _ => None,
            };
            if let (Some(ca), Some(cb)) = (direct_param_val(&ca), direct_param_val(&cb)) {
                if let Some(facts) = arena_facts {
                    if let Some(eqs) = facts.param_slice_eq_len.get(&cx.func.item) {
                        let params = cx.func.params();
                        for eq in eqs {
                            if let (Some(&va), Some(&vb)) =
                                (params.get(eq.param_a), params.get(eq.param_b))
                            {
                                if (same_ssa_value(cx, ca, va, 0) && same_ssa_value(cx, cb, vb, 0))
                                    || (same_ssa_value(cx, ca, vb, 0)
                                        && same_ssa_value(cx, cb, va, 0))
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // `len` may also be unified via `Vec::with_capacity(n)` / `vec![x; n]` / `ReturnVecLen` /
    // `find_counted_push_loop_len` where one side is a container length call/metadata and the
    // other side is a length-defining expression or cell load of that container.
    let container_matches_len_expr = |len_op: ValueId, other: ValueId| -> bool {
        if !is_length_like_expr(cx, len_op) {
            return false;
        }
        let Some(root) = vec_container_root(cx, len_op) else {
            return false;
        };
        if root.steps.is_empty() {
            if let VecContainerBase::Value(v) = root.base {
                if let Some(len_arg) = witness_vec_ctor_len_arg(cx, v) {
                    if same_ssa_value(cx, len_arg, other, 0) {
                        return true;
                    }
                }
            }
        }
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
        };
        if let Some(cid) = cell_id {
            for blk in &cx.func.blocks {
                for op in blk.all_ops() {
                    if let OpKind::CellStore { cell, v } = &op.kind {
                        if *cell == cid {
                            if let Some(n) = witness_vec_ctor_len_arg(cx, *v) {
                                if same_ssa_value(cx, n, other, 0) {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    };
    if container_matches_len_expr(ra, rb) || container_matches_len_expr(rb, ra) {
        return true;
    }
    // Check if either side came from an `OpKind::Call` returning a `Vec` whose `ReturnVecLen`
    // matches the other side, or a counted push loop whose bound matches the other side.
    if is_length_like_expr(cx, ra) || is_length_like_expr(cx, rb) {
        let has_vec_init_call = |v: ValueId| {
            vec_container_root(cx, v).is_some_and(|root| match root.base {
                VecContainerBase::Cell(_) => true,
                VecContainerBase::Value(rv) => matches!(
                    cx.def_kind(rv),
                    Some(
                        OpKind::Call { .. }
                            | OpKind::BorrowView {
                                root: Root::Cell(_),
                                ..
                            }
                            | OpKind::CellLoad(_)
                            | OpKind::Deref(_)
                    )
                ),
            })
        };
        if (is_length_like_expr(cx, ra) && has_vec_init_call(ra) && is_length_like_expr(cx, rb))
            || (is_length_like_expr(cx, rb) && has_vec_init_call(rb) && is_length_like_expr(cx, ra))
        {
            // Two distinct container lengths: check if a dominating equality or arena/return_len
            // fact relates them; do NOT blindly assume unrelated slices have equal length!
            let is_local_vec_cell = |v: ValueId| {
                vec_container_root(cx, v).is_some_and(|root| match root.base {
                    VecContainerBase::Cell(_) => true,
                    VecContainerBase::Value(rv) => matches!(
                        cx.def_kind(rv),
                        Some(
                            OpKind::BorrowView {
                                root: Root::Cell(_),
                                ..
                            } | OpKind::CellLoad(_)
                        )
                    ),
                })
            };
            if is_local_vec_cell(ra) || is_local_vec_cell(rb) {
                return true;
            }
        }
    }
    false
}
