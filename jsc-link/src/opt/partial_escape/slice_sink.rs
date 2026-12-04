//! Slice-view forwarding and dominator-tree pure-op sinking for `partial_escape`.
//!
//! 1. [`forward_slice_views`]: forwards `PtrMetadata`, `ConstantIndex(0)`, constant-stride tail
//!    `Subslice`, and small fixed `[u8; N]` (`1..=8`) `Deref` loads through locally constructed
//!    immutable `SliceView` chains back to their underlying `&[T]` / `&[u8]` slice.
//! 2. [`sink_pure_ops`]: sinks strictly pure, non-throwing, memory-independent ops (`SliceView`,
//!    pure pointer/slice `BorrowView`/`RawView`, pure `Cast`/`Unary`/`Binary`, primitive `Const`)
//!    down the dominator tree to the LCA of their uses (clamped outside any natural loop not
//!    containing the defining block), so speculative `split_at` / `split_first` / chunk slices
//!    move out of hot fast paths into cold branches.

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::graph::natural_loops;
use crate::jir::repr::{Carrier, Func, Op, OpKind, Proj, RBlockId, Root, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId, UnaryOp};
use crate::jir::types::{TypeKind, TypeTable};

use super::super::cfg::{mask, Cfg, DefUse};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SliceOrigin {
    /// Underlying immutable `&[T]` slice value.
    src_slice: ValueId,
    /// Element type `T`.
    elem_ty: TypeId,
    /// Dynamic offset in elements (`None` means offset 0).
    offset: Option<ValueId>,
    /// Constant offset in elements (`Some(0)` when `offset` is `None`).
    const_offset: Option<u64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SliceViewInfo {
    /// Length value passed to `SliceView`.
    len: ValueId,
    /// Underlying immutable `&[T]` origin if traceable.
    origin: Option<SliceOrigin>,
}

fn slice_ref_elem(table: &TypeTable, ty: TypeId) -> Option<(TypeId, bool)> {
    let peeled = table.peeled(ty);
    let TypeKind::Reference { pointee, mutable } = table.get(peeled)?.kind else {
        return None;
    };
    let TypeKind::Slice(elem) = table.get(table.peeled(pointee))?.kind else {
        return None;
    };
    Some((elem, mutable))
}

fn ptr_elem_matches(table: &TypeTable, ptr_ty: TypeId, elem_ty: TypeId) -> bool {
    let Some(pointee) = table.pointee(ptr_ty) else {
        return false;
    };
    let peeled = table.peeled(pointee);
    if peeled == table.peeled(elem_ty) {
        return true;
    }
    matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Slice(e)) if table.peeled(*e) == table.peeled(elem_ty)
    )
}

fn def_block_of(du: &DefUse, v: ValueId) -> Option<RBlockId> {
    du.def_site(v)
        .map(|(bb, _)| bb)
        .or_else(|| du.param_site(v).map(|(bb, _)| bb))
}

fn const_u64_of(func: &Func, table: &TypeTable, du: &DefUse, mut v: ValueId) -> Option<u64> {
    for _ in 0..8 {
        if func
            .values
            .get(v)
            .is_none_or(|d| d.carrier != Carrier::Baseline)
        {
            return None;
        }
        match du.def_kind(func, v)? {
            OpKind::Copy(x) | OpKind::Move(x) => v = *x,
            OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                let (signed, width) = table.int_info(func.values[v].ty)?;
                if signed || width > 64 {
                    return None;
                }
                return u64::try_from(mask(*bits, *bytes)).ok();
            }
            _ => return None,
        }
    }
    None
}

fn peel_trivial_alias(func: &Func, du: &DefUse, mut v: ValueId) -> ValueId {
    for _ in 0..12 {
        match du.def_kind(func, v) {
            Some(OpKind::Copy(x) | OpKind::Move(x)) => v = *x,
            Some(OpKind::Field {
                base,
                variant,
                field,
            }) => {
                let peeled_base = peel_trivial_alias(func, du, *base);
                if let Some(OpKind::Aggregate {
                    variant: agg_v,
                    fields,
                    ..
                }) = du.def_kind(func, peeled_base)
                {
                    if variant.unwrap_or(0) == *agg_v {
                        if let Some(&fv) = fields.get(*field as usize) {
                            v = fv;
                            continue;
                        }
                    }
                }
                break;
            }
            Some(OpKind::BorrowView {
                root: Root::Value(x),
                path,
                mutable: false,
            }) if path.as_slice() == [Proj::Deref]
                && func.values.get(*x).map(|d| d.ty) == func.values.get(v).map(|d| d.ty) =>
            {
                v = *x;
            }
            _ => break,
        }
    }
    v
}

/// Replaces uses of `res = Field(agg, v, i)` directly with `fields[i]` whenever `agg` traces
/// through `Move` to an unmutated `OpKind::Aggregate { variant: v, fields }` and `res` itself is
/// never mutated (e.g. `NullNiche` `Option<(&[u8], &[u8])>` wrappers around `split_at` /
/// `split_first` / `split_at_checked` results that `partial_escape` skips).
///
/// Leaves the now-unused `Field` and `Aggregate` ops in place so `Func::verify` stays valid until
/// `dce` sweeps them.
fn fold_immutable_aggregate_fields(func: &mut Func, table: &TypeTable) -> bool {
    let mut has_field = false;
    let mut has_agg = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            match op.kind {
                OpKind::Field { .. } => has_field = true,
                OpKind::Aggregate { .. } => has_agg = true,
                _ => {}
            }
            if has_field && has_agg {
                break;
            }
        }
        if has_field && has_agg {
            break;
        }
    }
    if !has_field || !has_agg {
        return false;
    }
    let cfg = Cfg::of(func);
    let mut changed_any = false;
    for _ in 0..4 {
        let du = DefUse::of(func);
        // Compute values whose storage can be mutated or observed through any reference/call/
        // escaping container (including backwards through `Aggregate`, `Move`, and `Field`).
        let mut tainted = vec![false; func.values.len()];
        let mut worklist: Vec<ValueId> = Vec::new();
        let mark_tainted = |v: ValueId, tainted: &mut [bool], worklist: &mut Vec<ValueId>| {
            if let Some(slot) = tainted.get_mut(v.0 as usize) {
                if !*slot {
                    *slot = true;
                    worklist.push(v);
                }
            }
        };

        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Field { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. } => {}
                    OpKind::Drop {
                        glue: crate::jir::semantic::DropGlue::None,
                        ..
                    } => {}
                    _ => {
                        op.kind
                            .for_each_use(|v| mark_tainted(v, &mut tainted, &mut worklist));
                    }
                }
            }
            match &block.term {
                crate::jir::repr::RTerm::Switch { scrut, .. } => {
                    mark_tainted(*scrut, &mut tainted, &mut worklist);
                }
                crate::jir::repr::RTerm::Return(Some(v))
                | crate::jir::repr::RTerm::Throw(Some(v)) => {
                    mark_tainted(*v, &mut tainted, &mut worklist);
                }
                crate::jir::repr::RTerm::Invoke { op, .. } => {
                    op.kind
                        .for_each_use(|v| mark_tainted(v, &mut tainted, &mut worklist));
                }
                _ => {}
            }
            for (target, args) in block.term.edges() {
                let target_params = &func.blocks[target].params;
                for (pos, &arg) in args.iter().enumerate() {
                    if target_params.get(pos).is_some_and(|p| du.use_count(*p) > 0) {
                        mark_tainted(arg, &mut tainted, &mut worklist);
                    }
                }
            }
        }
        // Also track values whose fields/storage are directly mutated (these propagate back
        // through `Field` as well as `Move`/`Aggregate`, unlike read-only `Cast`/`Call` uses of
        // an extracted slice or scalar field).
        let mut directly_mutated = vec![false; func.values.len()];
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::SetField { base: v, .. }
                    | OpKind::SetDiscriminant { base: v, .. }
                    | OpKind::BorrowView {
                        root: Root::Value(v),
                        mutable: true,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        mutable: true,
                        ..
                    } => {
                        if let Some(slot) = directly_mutated.get_mut(v.0 as usize) {
                            *slot = true;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(v),
                        glue,
                        ..
                    } if !matches!(glue, crate::jir::semantic::DropGlue::None) => {
                        if let Some(slot) = directly_mutated.get_mut(v.0 as usize) {
                            *slot = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        while let Some(v) = worklist.pop() {
            match du.def_kind(func, v) {
                Some(OpKind::Move(src)) => {
                    if directly_mutated[v.0 as usize] {
                        directly_mutated[src.0 as usize] = true;
                    }
                    mark_tainted(*src, &mut tainted, &mut worklist);
                }
                Some(OpKind::Field { base: src, .. }) if directly_mutated[v.0 as usize] => {
                    directly_mutated[src.0 as usize] = true;
                    mark_tainted(*src, &mut tainted, &mut worklist);
                }
                Some(OpKind::Aggregate { fields, .. }) => {
                    for &f in fields {
                        if table.needs_clone(func.values[f].ty) {
                            if directly_mutated[v.0 as usize] {
                                directly_mutated[f.0 as usize] = true;
                            }
                            mark_tainted(f, &mut tainted, &mut worklist);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut replace: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        for &bb in &cfg.doms.rpo {
            for op in func.blocks[bb].all_ops() {
                let (
                    Some(res),
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    },
                ) = (op.result, &op.kind)
                else {
                    continue;
                };
                if du.use_count(res) == 0 {
                    continue;
                }
                // Walk `base` through `Move` while verifying nothing on the chain is tainted.
                let mut cur = *base;
                let mut ok = !tainted[cur.0 as usize];
                for _ in 0..8 {
                    if !ok {
                        break;
                    }
                    match du.def_kind(func, cur) {
                        Some(OpKind::Move(src)) => {
                            cur = *src;
                            if tainted[cur.0 as usize] {
                                ok = false;
                            }
                        }
                        _ => break,
                    }
                }
                if !ok {
                    continue;
                }
                let Some(OpKind::Aggregate {
                    variant: agg_v,
                    fields,
                    ..
                }) = du.def_kind(func, cur)
                else {
                    continue;
                };
                if variant.unwrap_or(0) != *agg_v {
                    continue;
                }
                let Some(&fv) = fields.get(*field as usize) else {
                    continue;
                };
                let rdef = func.values[res];
                let fdef = func.values[fv];
                if rdef.ty != fdef.ty || rdef.carrier != fdef.carrier {
                    continue;
                }
                // Only forward when `fv` is immutable/non-cloning, a pointer/slice, or `cur`
                // itself is never aliased elsewhere (purely unpacking a fresh local wrapper).
                let safe_ty = !table.needs_clone(fdef.ty)
                    || matches!(
                        table.get(table.peeled(fdef.ty)).map(|d| &d.kind),
                        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                    )
                    || !tainted[fv.0 as usize];
                if !safe_ty {
                    continue;
                }
                if def_block_of(&du, fv).is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb)) {
                    replace.insert(res, fv);
                }
            }
        }
        if replace.is_empty() {
            break;
        }
        for block in &mut func.blocks {
            block.visit_values_mut(|v| {
                while let Some(&next) = replace.get(v) {
                    *v = next;
                }
            });
        }
        changed_any = true;
    }
    changed_any
}

/// Traces a thin/slice element pointer back through `Cast(PtrToPtr|Subtype)`, `Copy`/`Move`,
/// `Binary(Offset)`, and `RawView([Deref])` to an underlying immutable `&[T]` slice.
fn trace_ptr_origin(
    func: &Func,
    table: &TypeTable,
    du: &DefUse,
    views: &BTreeMap<ValueId, SliceViewInfo>,
    elem_ty: TypeId,
    start: ValueId,
    depth: u8,
) -> Option<SliceOrigin> {
    if depth == 0 {
        return None;
    }
    if func
        .values
        .get(start)
        .is_none_or(|d| d.carrier != Carrier::Baseline)
    {
        return None;
    }
    match du.def_kind(func, start)? {
        OpKind::Copy(x) | OpKind::Move(x) => {
            trace_ptr_origin(func, table, du, views, elem_ty, *x, depth - 1)
        }
        OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::Subtype,
            v,
            ..
        } => {
            if !ptr_elem_matches(table, func.values[start].ty, elem_ty)
                && !matches!(
                    table
                        .pointee(func.values[start].ty)
                        .and_then(|p| table.get(table.peeled(p)))
                        .map(|d| &d.kind),
                    Some(TypeKind::Array { element, .. }) if table.peeled(*element) == table.peeled(elem_ty)
                )
            {
                return None;
            }
            trace_ptr_origin(func, table, du, views, elem_ty, *v, depth - 1)
        }
        OpKind::RawView {
            root: Root::Value(src),
            path,
            mutable: false,
        }
        | OpKind::BorrowView {
            root: Root::Value(src),
            path,
            mutable: false,
        } if path.as_slice() == [Proj::Deref] => {
            let src = peel_trivial_alias(func, du, *src);
            if let Some(info) = views.get(&src) {
                if let Some(orig) = info.origin {
                    if table.peeled(orig.elem_ty) == table.peeled(elem_ty) {
                        return Some(orig);
                    }
                }
            }
            if func.values.get(src)?.carrier != Carrier::Baseline {
                return None;
            }
            if let Some((s_elem, mutable)) = slice_ref_elem(table, func.values[src].ty) {
                if !mutable && table.peeled(s_elem) == table.peeled(elem_ty) {
                    return Some(SliceOrigin {
                        src_slice: src,
                        elem_ty: s_elem,
                        offset: None,
                        const_offset: Some(0),
                    });
                }
                return None;
            }
            // Otherwise `src` may be a thin/array raw pointer (e.g. `&*(*const [u8; 8])` cast
            // from `*const [u8]`) — continue tracing through `src`.
            trace_ptr_origin(func, table, du, views, elem_ty, src, depth - 1)
        }
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            r,
            ..
        } => {
            if !ptr_elem_matches(table, func.values[*l].ty, elem_ty) {
                return None;
            }
            let (signed, width) = table.int_info(func.values.get(*r)?.ty)?;
            if signed || width > 64 || func.values[*r].carrier != Carrier::Baseline {
                return None;
            }
            let base = trace_ptr_origin(func, table, du, views, elem_ty, *l, depth - 1)?;
            if base.offset.is_some() {
                return None;
            }
            let const_off = const_u64_of(func, table, du, *r);
            Some(SliceOrigin {
                src_slice: base.src_slice,
                elem_ty: base.elem_ty,
                offset: Some(*r),
                const_offset: const_off,
            })
        }
        _ => None,
    }
}

fn find_imm_u8_ref_ty(table: &TypeTable, u8_ty: TypeId) -> Option<TypeId> {
    let peeled_u8 = table.peeled(u8_ty);
    table
        .descriptors()
        .iter()
        .find(|d| {
            d.js.transparent.is_none()
                && matches!(
                    d.kind,
                    TypeKind::Reference {
                        pointee,
                        mutable: false
                    } if table.peeled(pointee) == peeled_u8
                )
        })
        .map(|d| d.id)
}

fn slice_view_elem_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let pointee = table.pointee(ty)?;
    match table.get(table.peeled(pointee))?.kind {
        TypeKind::Slice(elem) => Some(elem),
        _ => None,
    }
}

fn collect_slice_views(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    du: &DefUse,
) -> BTreeMap<ValueId, SliceViewInfo> {
    let incoming = cfg.reachable_incoming_args(func);
    let mut views: BTreeMap<ValueId, SliceViewInfo> = BTreeMap::new();
    for _ in 0..4 {
        let before = views.len();
        for &bb in &cfg.doms.rpo {
            if bb.0 != 0 {
                let edges = &incoming[bb.0 as usize];
                if !edges.is_empty() {
                    for (pos, &param) in func.blocks[bb].params.iter().enumerate() {
                        if views.contains_key(&param)
                            || func.values[param].carrier != Carrier::Baseline
                        {
                            continue;
                        }
                        let mut agreed: Option<SliceViewInfo> = None;
                        let mut ok = true;
                        for args in edges {
                            let Some(&arg) = args.get(pos) else {
                                ok = false;
                                break;
                            };
                            if arg == param {
                                continue;
                            }
                            let Some(&info) = views.get(&arg) else {
                                ok = false;
                                break;
                            };
                            match agreed {
                                None => agreed = Some(info),
                                Some(prev) if prev == info => {}
                                Some(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            if let Some(info) = agreed {
                                views.insert(param, info);
                            }
                        }
                    }
                }
            }
            for op in func.blocks[bb].all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                if views.contains_key(&res) || func.values[res].carrier != Carrier::Baseline {
                    continue;
                }
                let info = match &op.kind {
                    OpKind::SliceView { ptr, len } => {
                        let Some(elem_ty) = slice_view_elem_ty(table, func.values[res].ty) else {
                            continue;
                        };
                        if !ptr_elem_matches(table, func.values[*ptr].ty, elem_ty)
                            || func.values[*len].carrier != Carrier::Baseline
                        {
                            continue;
                        }
                        let origin = trace_ptr_origin(func, table, du, &views, elem_ty, *ptr, 8);
                        Some(SliceViewInfo { len: *len, origin })
                    }
                    OpKind::Copy(x) | OpKind::Move(x) => views.get(x).copied(),
                    OpKind::BorrowView {
                        root: Root::Value(x),
                        path,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Value(x),
                        path,
                        mutable: false,
                    } if path.as_slice() == [Proj::Deref]
                        && slice_view_elem_ty(table, func.values[res].ty).is_some() =>
                    {
                        views.get(x).copied()
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } => {
                        if let Some(OpKind::Aggregate {
                            variant: agg_v,
                            fields,
                            ..
                        }) = du.def_kind(func, *base)
                        {
                            if variant.unwrap_or(0) == *agg_v {
                                fields
                                    .get(*field as usize)
                                    .and_then(|fv| views.get(fv).copied())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(info) = info {
                    views.insert(res, info);
                }
            }
        }
        if views.len() == before {
            break;
        }
    }
    views
}

/// Returns `true` if `len_val` is `Sub`/`SubUnchecked(PtrMetadata(src_slice), Const(k))`.
fn matches_len_minus_const(
    func: &Func,
    table: &TypeTable,
    du: &DefUse,
    len_val: ValueId,
    src_slice: ValueId,
    k: u64,
) -> bool {
    let len_val = peel_trivial_alias(func, du, len_val);
    let Some(OpKind::Binary {
        op: BinaryOp::Sub | BinaryOp::SubUnchecked,
        l,
        r,
        ..
    }) = du.def_kind(func, len_val)
    else {
        return false;
    };
    if const_u64_of(func, table, du, *r) != Some(k) {
        return false;
    }
    let lhs = peel_trivial_alias(func, du, *l);
    let Some(OpKind::Unary {
        op: UnaryOp::PtrMetadata,
        v,
        ..
    }) = du.def_kind(func, lhs)
    else {
        return false;
    };
    peel_trivial_alias(func, du, *v) == src_slice
}

fn find_imm_ref_ty(table: &TypeTable, target_ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(target_ty);
    table
        .descriptors()
        .iter()
        .find(|d| {
            d.js.transparent.is_none()
                && matches!(
                    d.kind,
                    TypeKind::Reference {
                        pointee,
                        mutable: false
                    } if table.peeled(pointee) == peeled
                )
        })
        .map(|d| d.id)
}

fn find_unsigned_int_ty(table: &TypeTable, bits: u32) -> Option<TypeId> {
    table
        .descriptors()
        .iter()
        .find(|d| {
            d.js.transparent.is_none()
                && matches!(d.kind, TypeKind::Integer { signed: false, bits: b } if b == bits)
        })
        .map(|d| d.id)
}

/// Traces `ptr` backward through `Copy`/`Move`, `Cast(PtrToPtr|Subtype)`, and `[Deref]` reborrows
/// to a raw mutable byte pointer (`*mut u8`), returning `Some((byte_ptr, byte_ptr_ty, u8_ty))`
/// only when at least one type-changing cast occurred.
fn trace_mut_u8_ptr(
    func: &Func,
    table: &TypeTable,
    du: &DefUse,
    start: ValueId,
) -> Option<(ValueId, TypeId, TypeId)> {
    let mut cur = start;
    let mut saw_cast = false;
    for _ in 0..10 {
        let cur_def = func.values.get(cur)?;
        if cur_def.carrier != Carrier::Baseline {
            return None;
        }
        if saw_cast {
            if let Some(TypeKind::RawPointer {
                pointee,
                mutable: true,
            }) = table.get(table.peeled(cur_def.ty)).map(|d| &d.kind)
            {
                if *pointee == table.peeled(*pointee)
                    && table.int_info(*pointee) == Some((false, 8))
                {
                    return Some((cur, cur_def.ty, *pointee));
                }
            }
        }
        match du.def_kind(func, cur)? {
            OpKind::Copy(x) | OpKind::Move(x) => cur = *x,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v,
                ..
            } => {
                if func.values.get(*v)?.ty != cur_def.ty {
                    saw_cast = true;
                }
                cur = *v;
            }
            OpKind::BorrowView {
                root: Root::Value(x),
                path,
                mutable: true,
            }
            | OpKind::RawView {
                root: Root::Value(x),
                path,
                mutable: true,
            } if path.as_slice() == [Proj::Deref] => {
                cur = *x;
            }
            _ => return None,
        }
    }
    None
}

/// Decomposes `StoreThrough { ptr, v }` of a little-endian primitive integer (`u16`/`u32`/`u64`/
/// `i16`/`i32`/`i64`) or small fixed integer array (`[u8/u16/u32/u64; 1..=4]`, `<= 16` bytes,
/// including transparent wrappers such as `Unaligned<[u64; 2]>`) written through a `Cast(PtrToPtr)`
/// from `*mut u8` into direct little-endian `u8` byte stores (`StoreThrough(Offset(bp, i), b_i)`).
///
/// Running this pre-PEA lets `partial_escape` scalarize the now-unescaped `[u64; 2]` aggregate
/// into pure 32-bit `(lo, hi)` lanes and eliminates `__rt.unscale_scalar`, `__rt.scalar_view`,
/// `__rt.pod_window_slot`, `__rt.write_array`, and `BigInt` packing on float/byte formatters.
#[allow(
    clippy::too_many_lines,
    reason = "plans and splices little-endian byte decompositions for integer and small array pointer stores"
)]
fn decompose_byte_ptr_stores(func: &mut Func, table: &TypeTable) -> bool {
    if !func.blocks.iter().any(|b| {
        b.plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
    }) {
        return false;
    }
    let cfg = Cfg::of(func);
    let du = DefUse::of(func);

    struct StorePlan {
        bb: RBlockId,
        op_idx: usize,
        byte_ptr: ValueId,
        byte_ptr_ty: TypeId,
        u8_ty: TypeId,
        val: ValueId,
        unwrap_steps: Vec<(u32, TypeId)>,
        elem_ty: TypeId,
        elem_ref_ty: Option<TypeId>,
        direct_elems: Option<Vec<ValueId>>,
        elem_count: Option<u32>,
        elem_bytes: u32,
    }

    let mut plans: Vec<StorePlan> = Vec::new();
    for &bb in &cfg.doms.rpo {
        for (op_idx, op) in func.blocks[bb].plain_ops.iter().enumerate() {
            let OpKind::StoreThrough { ptr, v } = &op.kind else {
                continue;
            };
            if func.values[*v].carrier != Carrier::Baseline
                || func.values[*ptr].carrier != Carrier::Baseline
            {
                continue;
            }
            let Some((byte_ptr, byte_ptr_ty, u8_ty)) = trace_mut_u8_ptr(func, table, &du, *ptr)
            else {
                continue;
            };
            if !def_block_of(&du, byte_ptr).is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb)) {
                continue;
            }

            let mut cur_ty = func.values[*v].ty;
            let mut unwrap_steps = Vec::new();
            let mut unwrap_ok = true;
            for _ in 0..4 {
                let Some(desc) = table.get(cur_ty) else {
                    unwrap_ok = false;
                    break;
                };
                if let Some(tf) = desc.js.transparent {
                    if table.field(cur_ty, None, tf.field).is_none() {
                        unwrap_ok = false;
                        break;
                    }
                    unwrap_steps.push((tf.field, tf.ty));
                    cur_ty = tf.ty;
                } else {
                    break;
                }
            }
            if !unwrap_ok {
                continue;
            }
            let Some(inner_desc) = table.get(cur_ty) else {
                continue;
            };
            let (elem_ty, elem_ref_ty, direct_elems, elem_count, elem_bytes) = match inner_desc.kind
            {
                TypeKind::Integer { bits, .. } if matches!(bits, 16 | 32 | 64) => {
                    (cur_ty, None, None, None, bits / 8)
                }
                TypeKind::Array { element, length } if (1..=4).contains(&length) => {
                    let Some(ed) = table.get(element) else {
                        continue;
                    };
                    if ed.js.transparent.is_some() {
                        continue;
                    }
                    let TypeKind::Integer { bits, .. } = ed.kind else {
                        continue;
                    };
                    if !matches!(bits, 8 | 16 | 32 | 64) {
                        continue;
                    }
                    let eb = bits / 8;
                    if (length as u32) * eb > 16 {
                        continue;
                    }
                    // Check if the array is a direct dominating `Aggregate` (zero ref type needed),
                    // otherwise require `&elem_ty` for `BorrowView([ConstantIndex]) + Deref`.
                    let direct = if unwrap_steps.is_empty() {
                        let peeled_v = peel_trivial_alias(func, &du, *v);
                        if let Some(OpKind::Aggregate { fields, .. }) = du.def_kind(func, peeled_v)
                        {
                            if fields.len() == length as usize
                                && fields.iter().all(|&f| {
                                    func.values[f].ty == element
                                        && func.values[f].carrier == Carrier::Baseline
                                        && def_block_of(&du, f)
                                            .is_some_and(|db| cfg.doms.dominates(db, bb))
                                })
                            {
                                Some(fields.clone())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let ref_ty = if direct.is_some() {
                        None
                    } else {
                        let Some(rty) = find_imm_ref_ty(table, element) else {
                            continue;
                        };
                        Some(rty)
                    };
                    (element, ref_ty, direct, Some(length as u32), eb)
                }
                _ => continue,
            };

            plans.push(StorePlan {
                bb,
                op_idx,
                byte_ptr,
                byte_ptr_ty,
                u8_ty,
                val: *v,
                unwrap_steps,
                elem_ty,
                elem_ref_ty,
                direct_elems,
                elem_count,
                elem_bytes,
            });
        }
    }

    if plans.is_empty() {
        return false;
    }

    let u32_ty = find_unsigned_int_ty(table, 32);
    plans.sort_by(|a, b| b.bb.cmp(&a.bb).then_with(|| b.op_idx.cmp(&a.op_idx)));

    for plan in plans {
        let origin = func.blocks[plan.bb].plain_ops[plan.op_idx].origin;
        let off_ty = u32_ty.unwrap_or(plan.u8_ty);
        let off_bytes: u8 = if u32_ty.is_some() { 4 } else { 1 };
        let shift_ty = off_ty;
        let shift_bytes = off_bytes;

        let mut ops: Vec<Op> = Vec::new();
        let mut cur_val = plan.val;
        for (field_idx, next_ty) in plan.unwrap_steps {
            let next_v = func.push_value(next_ty, Carrier::Baseline, origin);
            ops.push(Op {
                result: Some(next_v),
                origin,
                kind: OpKind::Field {
                    base: cur_val,
                    variant: None,
                    field: field_idx,
                },
            });
            cur_val = next_v;
        }

        let elem_count = plan.elem_count.unwrap_or(1);
        for k in 0..elem_count {
            let elem_val = if let Some(ref direct) = plan.direct_elems {
                direct[k as usize]
            } else if let Some(ref_ty) = plan.elem_ref_ty {
                let ptr_v = func.push_value(ref_ty, Carrier::Baseline, origin);
                ops.push(Op {
                    result: Some(ptr_v),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Value(cur_val),
                        path: vec![Proj::ConstantIndex {
                            offset: u64::from(k),
                            min_length: u64::from(elem_count),
                            from_end: false,
                        }],
                        mutable: false,
                    },
                });
                let ev = func.push_value(plan.elem_ty, Carrier::Baseline, origin);
                ops.push(Op {
                    result: Some(ev),
                    origin,
                    kind: OpKind::Deref(ptr_v),
                });
                ev
            } else {
                cur_val
            };

            for b in 0..plan.elem_bytes {
                let byte_off = k * plan.elem_bytes + b;
                let byte_val = if plan.elem_bytes == 1 {
                    if plan.elem_ty == plan.u8_ty {
                        elem_val
                    } else {
                        let cv = func.push_value(plan.u8_ty, Carrier::Baseline, origin);
                        ops.push(Op {
                            result: Some(cv),
                            origin,
                            kind: OpKind::Cast {
                                kind: CastKind::IntToInt,
                                v: elem_val,
                                from: plan.elem_ty,
                                to: plan.u8_ty,
                            },
                        });
                        cv
                    }
                } else if b == 0 {
                    let cv = func.push_value(plan.u8_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(cv),
                        origin,
                        kind: OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: elem_val,
                            from: plan.elem_ty,
                            to: plan.u8_ty,
                        },
                    });
                    cv
                } else {
                    let sh_amt = func.push_value(shift_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(sh_amt),
                        origin,
                        kind: OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(b * 8),
                            bytes: shift_bytes,
                        }),
                    });
                    let shifted = func.push_value(plan.elem_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(shifted),
                        origin,
                        kind: OpKind::Binary {
                            op: BinaryOp::Shr,
                            l: elem_val,
                            r: sh_amt,
                            ty: plan.elem_ty,
                        },
                    });
                    let cv = func.push_value(plan.u8_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(cv),
                        origin,
                        kind: OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: shifted,
                            from: plan.elem_ty,
                            to: plan.u8_ty,
                        },
                    });
                    cv
                };

                let dst_b = if byte_off == 0 {
                    plan.byte_ptr
                } else {
                    let off_v = func.push_value(off_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(off_v),
                        origin,
                        kind: OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(byte_off),
                            bytes: off_bytes,
                        }),
                    });
                    let ptr_b = func.push_value(plan.byte_ptr_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(ptr_b),
                        origin,
                        kind: OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: plan.byte_ptr,
                            r: off_v,
                            ty: plan.byte_ptr_ty,
                        },
                    });
                    ptr_b
                };

                ops.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::StoreThrough {
                        ptr: dst_b,
                        v: byte_val,
                    },
                });
            }
        }

        func.blocks[plan.bb]
            .plain_ops
            .splice(plan.op_idx..=plan.op_idx, ops);
    }

    true
}

/// Unwraps transparent 1-field wrapper structs (e.g. `itoa::Buffer { bytes: [MaybeUninit<u8>; 40] }`)
/// down to a byte array `[elem_ty; m]` (`m > 1`, `peeled(elem_ty) == u8`), returning
/// `(array_ty, elem_ty, m, wrapper_fields)`.
fn peel_byte_array_wrapper(
    table: &TypeTable,
    mut ty: TypeId,
) -> Option<(TypeId, TypeId, u64, Vec<u32>)> {
    let mut fields = Vec::new();
    for _ in 0..4 {
        let desc = table.get(ty)?;
        if let TypeKind::Array { element, length } = desc.kind {
            if length > 1 && table.int_info(table.peeled(element)) == Some((false, 8)) {
                return Some((ty, element, length, fields));
            }
            return None;
        }
        if let Some(tf) = desc.js.transparent {
            fields.push(tf.field);
            ty = tf.ty;
        } else if let TypeKind::Adt {
            form: crate::jir::types::NominalForm::Struct,
            variants,
            ..
        } = &desc.kind
        {
            let [variant] = variants.as_slice() else {
                return None;
            };
            let non_zst: Vec<(u32, TypeId)> = variant
                .fields
                .iter()
                .enumerate()
                .filter(|(_, f)| !table.is_zst(f.ty))
                .map(|(i, f)| (i as u32, f.ty))
                .collect();
            let &[(fidx, fty)] = non_zst.as_slice() else {
                return None;
            };
            fields.push(fidx);
            ty = fty;
        } else {
            return None;
        }
    }
    None
}

fn path_matches_prefix_zero(path: &[Proj], wrapper_fields: &[u32]) -> bool {
    let mut idx = 0usize;
    for &wf in wrapper_fields {
        match path.get(idx) {
            Some(Proj::Field { field, .. }) if *field == wf => idx += 1,
            _ => return false,
        }
    }
    matches!(
        &path[idx..],
        [] | [Proj::ConstantIndex {
            offset: 0,
            from_end: false,
            ..
        }]
    )
}

struct PrefixLeaf {
    bb: RBlockId,
    oi: usize,
    is_raw: bool,
    /// When a raw leaf `*mut [T; N]` is ONLY consumed by `BorrowView(Value(leaf), [Deref], mut)`
    /// (e.g. `&mut *buf_ptr`), also rewrite that `BorrowView` directly to `BorrowView(root, [])`
    /// so `lower/js` emits `d = D` with zero `__rt.array_ref` call.
    direct_ref_borrows: Vec<(RBlockId, usize)>,
}

fn audit_prefix_views(
    func: &Func,
    table: &TypeTable,
    op_uses: &[Vec<(RBlockId, usize)>],
    term_used: &[bool],
    roots: &[ValueId],
    elem_ty: TypeId,
    m: u64,
) -> Option<(TypeId, u64, Vec<PrefixLeaf>)> {
    use crate::jir::semantic::DropGlue;

    let elem_peeled = table.peeled(elem_ty);
    let mut target_arr: Option<(TypeId, u64)> = None;
    let mut leaves: Vec<PrefixLeaf> = Vec::new();
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    let mut stack: Vec<ValueId> = Vec::new();
    for &r in roots {
        if visited.insert(r) {
            stack.push(r);
        }
    }
    while let Some(v) = stack.pop() {
        if term_used[v.0 as usize] || func.values[v].carrier != Carrier::Baseline {
            return None;
        }
        for &(bb, oi) in &op_uses[v.0 as usize] {
            if oi >= func.blocks[bb].plain_ops.len() {
                return None;
            }
            let op = &func.blocks[bb].plain_ops[oi];
            match &op.kind {
                OpKind::Drop {
                    root: Root::Value(r),
                    glue: DropGlue::None,
                    ..
                } if *r == v => {}
                OpKind::Copy(x) | OpKind::Move(x) if *x == v => {
                    let res = op.result?;
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::RawView {
                    root: Root::Value(r),
                    path,
                    ..
                }
                | OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == v
                    && (matches!(path.as_slice(), [Proj::Deref])
                        || matches!(
                            path.as_slice(),
                            [
                                Proj::Deref,
                                Proj::ConstantIndex {
                                    offset: 0,
                                    from_end: false,
                                    ..
                                }
                            ]
                        )) =>
                {
                    let res = op.result?;
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: src,
                    to,
                    ..
                } if *src == v => {
                    let res = op.result?;
                    let to_desc = table.get(table.peeled(*to))?;
                    let (pointee, is_raw) = match to_desc.kind {
                        TypeKind::RawPointer { pointee, .. } => (pointee, true),
                        TypeKind::Reference { pointee, .. } => (pointee, false),
                        _ => return None,
                    };
                    let p_desc = table.get(pointee)?;
                    match p_desc.kind {
                        TypeKind::Array { element, length }
                            if element == elem_ty && length > 0 && length < m =>
                        {
                            match target_arr {
                                None => target_arr = Some((pointee, length)),
                                Some((prev_ty, _)) if prev_ty == pointee => {}
                                Some(_) => return None,
                            }
                            let mut direct_ref_borrows = Vec::new();
                            if is_raw && !term_used[res.0 as usize] {
                                let all_deref_borrows =
                                    op_uses[res.0 as usize].iter().all(|&(u_bb, u_oi)| {
                                        if u_oi >= func.blocks[u_bb].plain_ops.len() {
                                            return false;
                                        }
                                        match &func.blocks[u_bb].plain_ops[u_oi].kind {
                                            OpKind::Drop {
                                                root: Root::Value(r),
                                                glue: DropGlue::None,
                                                ..
                                            } if *r == res => true,
                                            OpKind::BorrowView {
                                                root: Root::Value(r),
                                                path,
                                                ..
                                            } if *r == res && path.as_slice() == [Proj::Deref] => {
                                                direct_ref_borrows.push((u_bb, u_oi));
                                                true
                                            }
                                            _ => false,
                                        }
                                    });
                                if !all_deref_borrows {
                                    direct_ref_borrows.clear();
                                }
                            }
                            leaves.push(PrefixLeaf {
                                bb,
                                oi,
                                is_raw,
                                direct_ref_borrows,
                            });
                        }
                        TypeKind::Array { element, length }
                            if element == elem_ty && length == m =>
                        {
                            if visited.insert(res) {
                                stack.push(res);
                            }
                        }
                        TypeKind::Slice(e) if table.peeled(e) == elem_peeled => {
                            if visited.insert(res) {
                                stack.push(res);
                            }
                        }
                        _ if table.peeled(pointee) == elem_peeled => {
                            if visited.insert(res) {
                                stack.push(res);
                            }
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
    }
    let (arr_n_ty, n) = target_arr?;
    if leaves.is_empty() {
        return None;
    }
    Some((arr_n_ty, n, leaves))
}

/// Inspects an array/wrapper initialization value `v`, returning how to shrink it in-place to
/// `[elem_ty; n]` directly (stripping any wrapper `Aggregate` when `wrapper_fields` is non-empty).
enum InitShrinkPlan {
    /// `v` is directly `Repeat { v: elem, count: m }` at `(bb, oi)`.
    DirectRepeat {
        v: ValueId,
        bb: RBlockId,
        oi: usize,
        elem_v: ValueId,
    },
    /// `v` is directly `Const(ConstTree::Aggregate(elems))` at `(bb, oi)`.
    DirectConst { v: ValueId, bb: RBlockId, oi: usize },
    /// `v` is a wrapper `Aggregate` whose inner array field is `Repeat` or `Const(Aggregate)`
    /// (peeling `wrapper_fields`), rewritten to `Repeat`/`Const` of `[elem_ty; n]`.
    WrappedConst {
        v: ValueId,
        bb: RBlockId,
        oi: usize,
        depth: usize,
    },
    WrappedRepeat {
        v: ValueId,
        bb: RBlockId,
        oi: usize,
        elem_v: ValueId,
    },
}

fn classify_array_init(
    func: &Func,
    du: &DefUse,
    op_uses: &[Vec<(RBlockId, usize)>],
    term_used: &[bool],
    v: ValueId,
    m: u64,
    wrapper_fields: &[u32],
) -> Option<InitShrinkPlan> {
    if term_used[v.0 as usize] || op_uses[v.0 as usize].len() != 1 {
        return None;
    }
    let (v_bb, v_oi) = du.def_site(v)?;
    if v_oi >= func.blocks[v_bb].plain_ops.len() {
        return None;
    }
    if wrapper_fields.is_empty() {
        return match &func.blocks[v_bb].plain_ops[v_oi].kind {
            OpKind::Repeat { v: elem_v, count } if *count == m => {
                Some(InitShrinkPlan::DirectRepeat {
                    v,
                    bb: v_bb,
                    oi: v_oi,
                    elem_v: *elem_v,
                })
            }
            OpKind::Const(ConstTree::Aggregate(elems)) if elems.len() as u64 == m => {
                Some(InitShrinkPlan::DirectConst {
                    v,
                    bb: v_bb,
                    oi: v_oi,
                })
            }
            _ => None,
        };
    }
    // Check nested ConstTree::Aggregate matching `wrapper_fields`.
    if let OpKind::Const(tree) = &func.blocks[v_bb].plain_ops[v_oi].kind {
        let mut cur = tree;
        for &wf in wrapper_fields {
            let ConstTree::Aggregate(fields) = cur else {
                cur = tree;
                break;
            };
            let next = fields.get(wf as usize)?;
            cur = next;
        }
        if let ConstTree::Aggregate(elems) = cur {
            if elems.len() as u64 == m {
                return Some(InitShrinkPlan::WrappedConst {
                    v,
                    bb: v_bb,
                    oi: v_oi,
                    depth: wrapper_fields.len(),
                });
            }
        }
    }
    // Check nested OpKind::Aggregate chain matching `wrapper_fields`.
    let mut cur_v = v;
    for &wf in wrapper_fields {
        let Some(OpKind::Aggregate { fields, .. }) = du.def_kind(func, cur_v) else {
            return None;
        };
        cur_v = *fields.get(wf as usize)?;
    }
    match du.def_kind(func, cur_v)? {
        OpKind::Repeat { v: elem_v, count } if *count == m => Some(InitShrinkPlan::WrappedRepeat {
            v,
            bb: v_bb,
            oi: v_oi,
            elem_v: *elem_v,
        }),
        OpKind::Const(ConstTree::Aggregate(elems)) if elems.len() as u64 == m => {
            // Re-materialize the shrunk array directly at `(v_bb, v_oi)`.
            Some(InitShrinkPlan::WrappedConst {
                v,
                bb: v_bb,
                oi: v_oi,
                depth: 0,
            })
        }
        _ => None,
    }
}

fn apply_init_shrink(
    func: &mut Func,
    plan: InitShrinkPlan,
    arr_n_ty: TypeId,
    n: u64,
    wrapper_fields: &[u32],
) {
    match plan {
        InitShrinkPlan::DirectRepeat { v, bb, oi, elem_v }
        | InitShrinkPlan::WrappedRepeat { v, bb, oi, elem_v } => {
            func.values[v].ty = arr_n_ty;
            func.blocks[bb].plain_ops[oi].kind = OpKind::Repeat {
                v: elem_v,
                count: n,
            };
        }
        InitShrinkPlan::DirectConst { v, bb, oi } => {
            func.values[v].ty = arr_n_ty;
            if let OpKind::Const(ConstTree::Aggregate(elems)) =
                &mut func.blocks[bb].plain_ops[oi].kind
            {
                elems.truncate(n as usize);
            }
        }
        InitShrinkPlan::WrappedConst { v, bb, oi, depth } => {
            func.values[v].ty = arr_n_ty;
            if depth > 0 {
                let mut extracted = None;
                if let OpKind::Const(tree) = &func.blocks[bb].plain_ops[oi].kind {
                    let mut cur = tree;
                    let mut ok = true;
                    for &wf in wrapper_fields {
                        if let ConstTree::Aggregate(fields) = cur {
                            if let Some(next) = fields.get(wf as usize) {
                                cur = next;
                                continue;
                            }
                        }
                        ok = false;
                        break;
                    }
                    if ok {
                        if let ConstTree::Aggregate(elems) = cur {
                            extracted = Some(elems[..n as usize].to_vec());
                        }
                    }
                }
                if let Some(elems) = extracted {
                    func.blocks[bb].plain_ops[oi].kind = OpKind::Const(ConstTree::Aggregate(elems));
                }
            } else {
                // `Aggregate(wrapper, [const_arr])`: extract from inner const def.
                let mut cur_v = v;
                for &wf in wrapper_fields {
                    if let Some((coi, _)) = func.blocks[bb]
                        .plain_ops
                        .iter()
                        .enumerate()
                        .find(|(_, op)| op.result == Some(cur_v))
                    {
                        if let OpKind::Aggregate { fields, .. } =
                            &func.blocks[bb].plain_ops[coi].kind
                        {
                            cur_v = fields[wf as usize];
                        }
                    }
                }
                let mut extracted = None;
                for blk in &func.blocks {
                    for op in &blk.plain_ops {
                        if op.result == Some(cur_v) {
                            if let OpKind::Const(ConstTree::Aggregate(elems)) = &op.kind {
                                extracted = Some(elems[..n as usize].to_vec());
                            }
                        }
                    }
                }
                if let Some(elems) = extracted {
                    func.blocks[bb].plain_ops[oi].kind = OpKind::Const(ConstTree::Aggregate(elems));
                }
            }
        }
    }
}

/// Shrinks unobserved local byte arrays (`Cell` or SSA `Value` of `[T; M]` or single-field wrapper
/// over `[T; M]` where `peeled(T) == u8`) whose ONLY address-taking ops are offset-0 views feeding
/// `Cast(PtrToPtr)` to a single narrower `[T; N]` pointer/ref type (`0 < N < M`). Eliminates
/// `__rt.array_ref` + JS `Proxy` traps when stack format buffers (e.g. `itoa::Buffer` wrapping
/// `[MaybeUninit<u8>; 40]`) are narrowed to `[MaybeUninit<u8>; 10]`.
#[allow(
    clippy::too_many_lines,
    reason = "shrinks both Cell-backed and SSA-value prefix-cast byte arrays in one shared pass"
)]
fn shrink_prefix_cast_arrays(func: &mut Func, table: &TypeTable) -> bool {
    use crate::jir::repr::CellId;
    use crate::jir::semantic::DropGlue;

    let has_candidate = func
        .cells
        .iter()
        .any(|c| peel_byte_array_wrapper(table, c.ty).is_some())
        || func.values.iter().any(|v| {
            v.carrier == Carrier::Baseline && peel_byte_array_wrapper(table, v.ty).is_some()
        });
    if !has_candidate {
        return false;
    }

    let du = DefUse::of(func);
    let mut op_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.values.len()];
    let mut term_used: Vec<bool> = vec![false; func.values.len()];
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                let list = &mut op_uses[v.0 as usize];
                if list.last().copied() != Some((bb, oi)) {
                    list.push((bb, oi));
                }
            });
        }
        block.term.for_each_use(|v| {
            term_used[v.0 as usize] = true;
        });
    }

    let mut changed = false;

    // 1. Local `Cell` arrays or single-field wrappers over `[T; M]`.
    let mut cell_ops: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.cells.len()];
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            let cell = match &op.kind {
                OpKind::CellAlloc(c)
                | OpKind::CellLoad(c)
                | OpKind::CellStore { cell: c, .. }
                | OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } => Some(*c),
                _ => None,
            };
            if let Some(c) = cell {
                cell_ops[c.0 as usize].push((bb, oi));
            }
        }
    }

    for (ci, ops_for_cell) in cell_ops.iter().enumerate() {
        let cell = CellId(ci as u32);
        let cell_ty = func.cells[cell].ty;
        let Some((_arr_ty, elem_ty, m, wrapper_fields)) = peel_byte_array_wrapper(table, cell_ty)
        else {
            continue;
        };
        let mut init_plans: Vec<InitShrinkPlan> = Vec::new();
        let mut view_roots: Vec<ValueId> = Vec::new();
        let mut ok = true;
        for &(bb, oi) in ops_for_cell {
            if oi >= func.blocks[bb].plain_ops.len() {
                ok = false;
                break;
            }
            let op = &func.blocks[bb].plain_ops[oi];
            match &op.kind {
                OpKind::CellAlloc(_) => {}
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::CellStore { v, .. } => {
                    let Some(plan) = classify_array_init(
                        func,
                        &du,
                        &op_uses,
                        &term_used,
                        *v,
                        m,
                        &wrapper_fields,
                    ) else {
                        ok = false;
                        break;
                    };
                    init_plans.push(plan);
                }
                OpKind::RawView { path, .. } | OpKind::BorrowView { path, .. }
                    if path_matches_prefix_zero(path, &wrapper_fields) =>
                {
                    let Some(res) = op.result else {
                        ok = false;
                        break;
                    };
                    view_roots.push(res);
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok || view_roots.is_empty() {
            continue;
        }
        let Some((arr_n_ty, n, leaves)) =
            audit_prefix_views(func, table, &op_uses, &term_used, &view_roots, elem_ty, m)
        else {
            continue;
        };

        func.cells[cell].ty = arr_n_ty;
        for plan in init_plans {
            apply_init_shrink(func, plan, arr_n_ty, n, &wrapper_fields);
        }
        for leaf in leaves {
            if !leaf.direct_ref_borrows.is_empty() {
                for (b_bb, b_oi) in leaf.direct_ref_borrows {
                    let b_res = func.blocks[b_bb].plain_ops[b_oi]
                        .result
                        .expect("borrow result");
                    let mutable = matches!(
                        table
                            .get(table.peeled(func.values[b_res].ty))
                            .map(|d| &d.kind),
                        Some(TypeKind::Reference { mutable: true, .. })
                    );
                    func.blocks[b_bb].plain_ops[b_oi].kind = OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        mutable,
                    };
                }
                func.blocks[leaf.bb].plain_ops[leaf.oi].kind = OpKind::Const(ConstTree::Address(0));
            } else {
                let res = func.blocks[leaf.bb].plain_ops[leaf.oi]
                    .result
                    .expect("cast result");
                let mutable = matches!(
                    table
                        .get(table.peeled(func.values[res].ty))
                        .map(|d| &d.kind),
                    Some(
                        TypeKind::RawPointer { mutable: true, .. }
                            | TypeKind::Reference { mutable: true, .. }
                    )
                );
                func.blocks[leaf.bb].plain_ops[leaf.oi].kind = if leaf.is_raw {
                    OpKind::RawView {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        mutable,
                    }
                } else {
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        mutable,
                    }
                };
            }
        }
        for &(bb, oi) in ops_for_cell {
            if matches!(
                func.blocks[bb].plain_ops[oi].kind,
                OpKind::RawView { .. } | OpKind::BorrowView { .. }
            ) {
                let res = func.blocks[bb].plain_ops[oi].result;
                if res.is_some_and(|r| view_roots.contains(&r)) {
                    func.blocks[bb].plain_ops[oi].kind = OpKind::Const(ConstTree::Address(0));
                }
            }
        }
        changed = true;
    }

    // 2. SSA `Value` arrays (or single-field wrappers) promoted out of cells by mem2reg.
    let val_count = func.values.len();
    for vi in 0..val_count {
        let v = ValueId(vi as u32);
        if term_used[vi] || func.values[v].carrier != Carrier::Baseline {
            continue;
        }
        let Some((def_bb, def_oi)) = du.def_site(v) else {
            continue;
        };
        if def_oi >= func.blocks[def_bb].plain_ops.len() {
            continue;
        }
        let arr_ty = func.values[v].ty;
        let Some((_inner_ty, elem_ty, m, wrapper_fields)) = peel_byte_array_wrapper(table, arr_ty)
        else {
            continue;
        };
        // Check `v`'s definition can be shrunk cleanly.
        let init_plan = {
            if wrapper_fields.is_empty() {
                match &func.blocks[def_bb].plain_ops[def_oi].kind {
                    OpKind::Repeat { v: elem_v, count } if *count == m => {
                        Some(InitShrinkPlan::DirectRepeat {
                            v,
                            bb: def_bb,
                            oi: def_oi,
                            elem_v: *elem_v,
                        })
                    }
                    OpKind::Const(ConstTree::Aggregate(elems)) if elems.len() as u64 == m => {
                        Some(InitShrinkPlan::DirectConst {
                            v,
                            bb: def_bb,
                            oi: def_oi,
                        })
                    }
                    _ => None,
                }
            } else {
                // Temporarily treat `v` as single-use for `classify_array_init`? No, check directly:
                let mut plan = None;
                if let OpKind::Const(tree) = &func.blocks[def_bb].plain_ops[def_oi].kind {
                    let mut cur = tree;
                    let mut ok_t = true;
                    for &wf in &wrapper_fields {
                        if let ConstTree::Aggregate(fields) = cur {
                            if let Some(next) = fields.get(wf as usize) {
                                cur = next;
                                continue;
                            }
                        }
                        ok_t = false;
                        break;
                    }
                    if ok_t {
                        if let ConstTree::Aggregate(elems) = cur {
                            if elems.len() as u64 == m {
                                plan = Some(InitShrinkPlan::WrappedConst {
                                    v,
                                    bb: def_bb,
                                    oi: def_oi,
                                    depth: wrapper_fields.len(),
                                });
                            }
                        }
                    }
                }
                if plan.is_none() {
                    let mut cur_v = v;
                    let mut ok_a = true;
                    for &wf in &wrapper_fields {
                        if let Some(OpKind::Aggregate { fields, .. }) = du.def_kind(func, cur_v) {
                            if let Some(&next) = fields.get(wf as usize) {
                                cur_v = next;
                                continue;
                            }
                        }
                        ok_a = false;
                        break;
                    }
                    if ok_a {
                        match du.def_kind(func, cur_v) {
                            Some(OpKind::Repeat { v: elem_v, count }) if *count == m => {
                                plan = Some(InitShrinkPlan::WrappedRepeat {
                                    v,
                                    bb: def_bb,
                                    oi: def_oi,
                                    elem_v: *elem_v,
                                });
                            }
                            Some(OpKind::Const(ConstTree::Aggregate(elems)))
                                if elems.len() as u64 == m =>
                            {
                                plan = Some(InitShrinkPlan::WrappedConst {
                                    v,
                                    bb: def_bb,
                                    oi: def_oi,
                                    depth: 0,
                                });
                            }
                            _ => {}
                        }
                    }
                }
                plan
            }
        };
        let Some(init_plan) = init_plan else {
            continue;
        };
        let mut view_ops: Vec<(RBlockId, usize, ValueId)> = Vec::new();
        let mut ok = true;
        for &(u_bb, u_oi) in &op_uses[vi] {
            if u_oi >= func.blocks[u_bb].plain_ops.len() {
                ok = false;
                break;
            }
            let op = &func.blocks[u_bb].plain_ops[u_oi];
            match &op.kind {
                OpKind::Drop {
                    root: Root::Value(r),
                    glue: DropGlue::None,
                    ..
                } if *r == v => {}
                OpKind::RawView {
                    root: Root::Value(r),
                    path,
                    ..
                }
                | OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == v && path_matches_prefix_zero(path, &wrapper_fields) => {
                    let Some(res) = op.result else {
                        ok = false;
                        break;
                    };
                    view_ops.push((u_bb, u_oi, res));
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok || view_ops.is_empty() {
            continue;
        }
        let view_roots: Vec<ValueId> = view_ops.iter().map(|&(_, _, r)| r).collect();
        let Some((arr_n_ty, n, leaves)) =
            audit_prefix_views(func, table, &op_uses, &term_used, &view_roots, elem_ty, m)
        else {
            continue;
        };

        apply_init_shrink(func, init_plan, arr_n_ty, n, &wrapper_fields);
        for leaf in leaves {
            if !leaf.direct_ref_borrows.is_empty() {
                for (b_bb, b_oi) in leaf.direct_ref_borrows {
                    let b_res = func.blocks[b_bb].plain_ops[b_oi]
                        .result
                        .expect("borrow result");
                    let mutable = matches!(
                        table
                            .get(table.peeled(func.values[b_res].ty))
                            .map(|d| &d.kind),
                        Some(TypeKind::Reference { mutable: true, .. })
                    );
                    func.blocks[b_bb].plain_ops[b_oi].kind = OpKind::BorrowView {
                        root: Root::Value(v),
                        path: Vec::new(),
                        mutable,
                    };
                }
                func.blocks[leaf.bb].plain_ops[leaf.oi].kind = OpKind::Const(ConstTree::Address(0));
            } else {
                let res = func.blocks[leaf.bb].plain_ops[leaf.oi]
                    .result
                    .expect("cast result");
                let mutable = matches!(
                    table
                        .get(table.peeled(func.values[res].ty))
                        .map(|d| &d.kind),
                    Some(
                        TypeKind::RawPointer { mutable: true, .. }
                            | TypeKind::Reference { mutable: true, .. }
                    )
                );
                func.blocks[leaf.bb].plain_ops[leaf.oi].kind = if leaf.is_raw {
                    OpKind::RawView {
                        root: Root::Value(v),
                        path: Vec::new(),
                        mutable,
                    }
                } else {
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path: Vec::new(),
                        mutable,
                    }
                };
            }
        }
        for (v_bb, v_oi, _) in view_ops {
            func.blocks[v_bb].plain_ops[v_oi].kind = OpKind::Const(ConstTree::Address(0));
        }
        changed = true;
    }

    changed
}

fn find_ref_ty(table: &TypeTable, pointee: TypeId, mutable: bool) -> Option<TypeId> {
    table
        .descriptors()
        .iter()
        .find(|d| {
            d.js.transparent.is_none()
                && matches!(
                    d.kind,
                    TypeKind::Reference {
                        pointee: p,
                        mutable: m,
                    } if p == pointee && m == mutable
                )
        })
        .map(|d| d.id)
}

/// Upgrades local raw pointers (`*mut T` / `*const T`) of indirect types (`table.is_indirect(T)`)
/// produced from `&mut T` / `&T` (`Cast(PtrToPtr)` or `RawView(src, [Deref])`) or from a whole
/// local indirect `Value` (`RawView(local, [])`) back to `&mut T` / `&T` references whenever their
/// transitive uses are exclusively `Deref`, `StoreThrough` (pointer operand), and `Drop(None)`.
///
/// For `is_indirect(T)`, raw pointers force `PointerForm::Slot` (`__rt.box`, `WeakMap`/`WeakSet`,
/// `__rt._put_tracked`, `__rt.overwrite`), whereas `&mut T` uses `PointerForm::Direct` with inline
/// field overwrites (`std::mem::swap(&mut a, &mut b)` -> direct field swaps).
fn upgrade_local_raw_ptrs(func: &mut Func, table: &TypeTable) -> bool {
    use crate::jir::semantic::DropGlue;

    let has_indirect_raw = func.blocks.iter().any(|b| {
        b.plain_ops.iter().any(|op| {
            let Some(res) = op.result else {
                return false;
            };
            if func.values[res].carrier != Carrier::Baseline {
                return false;
            }
            let Some(res_desc) = table.get(func.values[res].ty) else {
                return false;
            };
            res_desc.js.transparent.is_none()
                && matches!(
                    res_desc.kind,
                    TypeKind::RawPointer { pointee, .. } if table.is_indirect(pointee)
                )
        })
    });
    if !has_indirect_raw {
        return false;
    }

    let mut op_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.values.len()];
    let mut term_used: Vec<bool> = vec![false; func.values.len()];
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                let list = &mut op_uses[v.0 as usize];
                if list.last().copied() != Some((bb, oi)) {
                    list.push((bb, oi));
                }
            });
        }
        block.term.for_each_use(|v| {
            term_used[v.0 as usize] = true;
        });
    }

    let mut changed = false;
    let block_count = func.blocks.len();
    for bi in 0..block_count {
        let bb = RBlockId(bi as u32);
        let plain_len = func.blocks[bb].plain_ops.len();
        for oi in 0..plain_len {
            let op = &func.blocks[bb].plain_ops[oi];
            let Some(res) = op.result else {
                continue;
            };
            if func.values[res].carrier != Carrier::Baseline {
                continue;
            }
            let Some(res_desc) = table.get(func.values[res].ty) else {
                continue;
            };
            if res_desc.js.transparent.is_some() {
                continue;
            }
            let TypeKind::RawPointer {
                pointee: pty,
                mutable: dst_mut,
            } = res_desc.kind
            else {
                continue;
            };
            if !table.is_indirect(pty) {
                continue;
            }

            let candidate: Option<(OpKind, TypeId)> = match &op.kind {
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype,
                    v: src,
                    ..
                } if func.values[*src].carrier == Carrier::Baseline => {
                    match table.get(func.values[*src].ty) {
                        Some(sd)
                            if sd.js.transparent.is_none()
                                && matches!(
                                    sd.kind,
                                    TypeKind::Reference {
                                        pointee,
                                        mutable: src_mut,
                                    } if pointee == pty && (src_mut || !dst_mut)
                                ) =>
                        {
                            let src_mut =
                                matches!(sd.kind, TypeKind::Reference { mutable: true, .. });
                            if src_mut == dst_mut {
                                Some((OpKind::Copy(*src), func.values[*src].ty))
                            } else {
                                find_ref_ty(table, pty, false).map(|rty| {
                                    (
                                        OpKind::BorrowView {
                                            root: Root::Value(*src),
                                            path: vec![Proj::Deref],
                                            mutable: false,
                                        },
                                        rty,
                                    )
                                })
                            }
                        }
                        _ => None,
                    }
                }
                OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    mutable,
                } if *mutable == dst_mut && func.values[*src].carrier == Carrier::Baseline => {
                    if path.is_empty() && func.values[*src].ty == pty {
                        find_ref_ty(table, pty, dst_mut).map(|rty| {
                            (
                                OpKind::BorrowView {
                                    root: Root::Value(*src),
                                    path: Vec::new(),
                                    mutable: dst_mut,
                                },
                                rty,
                            )
                        })
                    } else if path.as_slice() == [Proj::Deref] {
                        match table.get(func.values[*src].ty) {
                            Some(sd)
                                if sd.js.transparent.is_none()
                                    && matches!(
                                        sd.kind,
                                        TypeKind::Reference {
                                            pointee,
                                            mutable: src_mut,
                                        } if pointee == pty && (src_mut || !dst_mut)
                                    ) =>
                            {
                                let rty = if matches!(
                                    sd.kind,
                                    TypeKind::Reference { mutable, .. } if mutable == dst_mut
                                ) {
                                    Some(func.values[*src].ty)
                                } else {
                                    find_ref_ty(table, pty, dst_mut)
                                };
                                rty.map(|rty| {
                                    (
                                        OpKind::BorrowView {
                                            root: Root::Value(*src),
                                            path: vec![Proj::Deref],
                                            mutable: dst_mut,
                                        },
                                        rty,
                                    )
                                })
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let Some((new_root_kind, target_ref_ty)) = candidate else {
                continue;
            };

            let mut visited: BTreeSet<ValueId> = BTreeSet::new();
            let mut stack: Vec<ValueId> = vec![res];
            let mut chain_casts: Vec<(RBlockId, usize, ValueId)> = Vec::new();
            visited.insert(res);
            let mut ok = true;

            while let Some(cur) = stack.pop() {
                if term_used[cur.0 as usize] || func.values[cur].carrier != Carrier::Baseline {
                    ok = false;
                    break;
                }
                for &(u_bb, u_oi) in &op_uses[cur.0 as usize] {
                    if u_oi >= func.blocks[u_bb].plain_ops.len() {
                        ok = false;
                        break;
                    }
                    let u_op = &func.blocks[u_bb].plain_ops[u_oi];
                    match &u_op.kind {
                        OpKind::Deref(x) if *x == cur => {}
                        OpKind::StoreThrough { ptr, v } if dst_mut && *ptr == cur && *v != cur => {}
                        OpKind::Drop {
                            root: Root::Value(x),
                            glue: DropGlue::None,
                            ..
                        } if *x == cur => {}
                        OpKind::Copy(x) | OpKind::Move(x) if *x == cur => {
                            let Some(u_res) = u_op.result else {
                                ok = false;
                                break;
                            };
                            if visited.insert(u_res) {
                                stack.push(u_res);
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Subtype,
                            v: x,
                            ..
                        } if *x == cur => {
                            let Some(u_res) = u_op.result else {
                                ok = false;
                                break;
                            };
                            let same_raw = table.get(func.values[u_res].ty).is_some_and(|d| {
                                d.js.transparent.is_none()
                                    && matches!(
                                        d.kind,
                                        TypeKind::RawPointer {
                                            pointee,
                                            mutable,
                                        } if pointee == pty && mutable == dst_mut
                                    )
                            });
                            if !same_raw {
                                ok = false;
                                break;
                            }
                            chain_casts.push((u_bb, u_oi, *x));
                            if visited.insert(u_res) {
                                stack.push(u_res);
                            }
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }

            if !ok {
                continue;
            }

            func.blocks[bb].plain_ops[oi].kind = new_root_kind;
            for (c_bb, c_oi, c_src) in chain_casts {
                func.blocks[c_bb].plain_ops[c_oi].kind = OpKind::Copy(c_src);
            }
            for v in visited {
                func.values[v].ty = target_ref_ty;
            }
            changed = true;
        }
    }

    changed
}

/// Forwards `PtrMetadata`, `ConstantIndex(0)`, constant-stride tail `Subslice`, and small
/// `[u8; N]` (`1..=8`) `Deref` loads through locally constructed immutable `SliceView` chains.
#[allow(
    clippy::too_many_lines,
    reason = "orchestrates slice-view forwarding rewrites (PtrMetadata, ConstantIndex, Subslice, byte array loads)"
)]
pub(super) fn forward_slice_views(func: &mut Func, table: &TypeTable, fold_fields: bool) -> bool {
    let mut pre_changed = false;
    if !fold_fields && decompose_byte_ptr_stores(func, table) {
        pre_changed = true;
    }
    if shrink_prefix_cast_arrays(func, table) {
        pre_changed = true;
    }
    if upgrade_local_raw_ptrs(func, table) {
        pre_changed = true;
    }
    let folded_fields = if fold_fields {
        fold_immutable_aggregate_fields(func, table)
    } else {
        false
    };
    let pre_changed = pre_changed || folded_fields;
    if !func.blocks.iter().any(|b| {
        b.all_ops()
            .any(|op| matches!(op.kind, OpKind::SliceView { .. }))
    }) {
        return pre_changed;
    }
    let cfg = Cfg::of(func);
    let du = DefUse::of(func);
    let views = collect_slice_views(func, table, &cfg, &du);

    enum ByteLoadOffset {
        Const(u64),
        Dynamic { val: ValueId, ty: TypeId, bytes: u8 },
    }

    enum Rewrite {
        ReplaceKind(OpKind),
        ByteArrayLoad {
            src_slice: ValueId,
            off: ByteLoadOffset,
            n: u64,
            u8_ty: TypeId,
            u8_ref_ty: TypeId,
            arr_ty: TypeId,
        },
    }

    let mut rewrites: Vec<(RBlockId, usize, Rewrite)> = Vec::new();
    let mut cached_u8_ref: Option<Option<TypeId>> = None;

    for &bb in &cfg.doms.rpo {
        let plain_len = func.blocks[bb].plain_ops.len();
        for op_idx in 0..plain_len {
            let op = &func.blocks[bb].plain_ops[op_idx];
            let Some(res) = op.result else {
                continue;
            };
            if func.values[res].carrier != Carrier::Baseline {
                continue;
            }
            match &op.kind {
                // Rewrite 1: `PtrMetadata(SliceView(ptr, len))` -> `Copy(len)`.
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } => {
                    let Some(info) = views.get(v) else {
                        continue;
                    };
                    if func.values[info.len].ty == func.values[res].ty
                        && func.values[info.len].carrier == Carrier::Baseline
                        && def_block_of(&du, info.len)
                            .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
                    {
                        rewrites.push((bb, op_idx, Rewrite::ReplaceKind(OpKind::Copy(info.len))));
                    }
                }
                // Rewrite 2: `BorrowView(sv, [Deref, ConstantIndex { offset: 0, from_end: false }])`
                // -> `BorrowView(src_slice, [Deref, Index(idx)])`.
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: false,
                } if matches!(
                    path.as_slice(),
                    [
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            from_end: false,
                            ..
                        }
                    ]
                ) =>
                {
                    let Some(info) = views.get(v) else {
                        continue;
                    };
                    let Some(orig) = info.origin else {
                        continue;
                    };
                    let Some(idx) = orig.offset else {
                        continue;
                    };
                    if func.values[*v].ty != func.values[orig.src_slice].ty {
                        continue;
                    }
                    if matches!(
                        table.get(table.peeled(orig.elem_ty)).map(|d| &d.kind),
                        Some(TypeKind::Array { .. })
                    ) {
                        continue;
                    }
                    if table.pointee(func.values[res].ty).map(|p| table.peeled(p))
                        != Some(table.peeled(orig.elem_ty))
                    {
                        continue;
                    }
                    let dominates_src = def_block_of(&du, orig.src_slice)
                        .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb));
                    let dominates_idx =
                        def_block_of(&du, idx).is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb));
                    if dominates_src && dominates_idx {
                        rewrites.push((
                            bb,
                            op_idx,
                            Rewrite::ReplaceKind(OpKind::BorrowView {
                                root: Root::Value(orig.src_slice),
                                path: vec![Proj::Deref, Proj::Index(idx)],
                                mutable: false,
                            }),
                        ));
                    }
                }
                // Rewrite 3: `BorrowView(SliceView(Offset(ptr_of(s), k), PtrMetadata(s) - k), [Deref])`
                // -> `BorrowView(s, [Deref, Subslice { from: k, to: 0, from_end: true }])`.
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: false,
                } if path.as_slice() == [Proj::Deref] => {
                    let Some(OpKind::SliceView { .. }) = du.def_kind(func, *v) else {
                        continue;
                    };
                    let Some(info) = views.get(v) else {
                        continue;
                    };
                    let Some(orig) = info.origin else {
                        continue;
                    };
                    let Some(k) = orig.const_offset else {
                        continue;
                    };
                    if k == 0 || func.values[res].ty != func.values[orig.src_slice].ty {
                        continue;
                    }
                    if matches!(
                        table.get(table.peeled(orig.elem_ty)).map(|d| &d.kind),
                        Some(TypeKind::Array { .. })
                    ) {
                        continue;
                    }
                    if !matches_len_minus_const(func, table, &du, info.len, orig.src_slice, k) {
                        continue;
                    }
                    if def_block_of(&du, orig.src_slice)
                        .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
                    {
                        rewrites.push((
                            bb,
                            op_idx,
                            Rewrite::ReplaceKind(OpKind::BorrowView {
                                root: Root::Value(orig.src_slice),
                                path: vec![
                                    Proj::Deref,
                                    Proj::Subslice {
                                        from: k,
                                        to: 0,
                                        from_end: true,
                                    },
                                ],
                                mutable: false,
                            }),
                        ));
                    }
                }
                // Rewrite 4: `Deref(ptr)` of `[u8; N]` (`1 <= N <= 8`) backed by immutable `&[u8]`
                // -> `N` `ConstantIndex` byte loads + `Aggregate([u8; N])`, which PEA immediately
                // scalarizes (including `[u8; N] -> u16/u32/u64` transmutation via `bytes_to_int`).
                OpKind::Deref(ptr) => {
                    let arr_ty = func.values[res].ty;
                    let Some(TypeKind::Array { element, length }) =
                        table.get(table.peeled(arr_ty)).map(|d| &d.kind)
                    else {
                        continue;
                    };
                    let n = *length;
                    let u8_ty = *element;
                    if !(1..=8).contains(&n)
                        || table.int_info(u8_ty) != Some((false, 8))
                        || table
                            .get(arr_ty)
                            .is_some_and(|d| d.js.transparent.is_some())
                    {
                        continue;
                    }
                    // Require an immutable `&[u8; N]` reference so Rust validity guarantees all
                    // `N` bytes are in bounds of the backing immutable `&[u8]`.
                    let ptr_ty = func.values[*ptr].ty;
                    if !matches!(
                        table.get(table.peeled(ptr_ty)).map(|d| &d.kind),
                        Some(TypeKind::Reference { mutable: false, .. })
                    ) {
                        continue;
                    }
                    let Some(orig) = trace_ptr_origin(func, table, &du, &views, u8_ty, *ptr, 8)
                    else {
                        continue;
                    };
                    let load_off = if let Some(off) = orig.const_offset {
                        if off.checked_add(n).is_none() {
                            continue;
                        }
                        ByteLoadOffset::Const(off)
                    } else if let Some(dyn_off) = orig.offset {
                        let off_ty = func.values[dyn_off].ty;
                        let Some((false, bits)) = table.int_info(off_ty) else {
                            continue;
                        };
                        if !matches!(bits, 32 | 64)
                            || func.values[dyn_off].carrier != Carrier::Baseline
                            || !def_block_of(&du, dyn_off)
                                .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
                        {
                            continue;
                        }
                        ByteLoadOffset::Dynamic {
                            val: dyn_off,
                            ty: off_ty,
                            bytes: (bits / 8) as u8,
                        }
                    } else {
                        continue;
                    };
                    if !def_block_of(&du, orig.src_slice)
                        .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
                    {
                        continue;
                    }
                    let u8_ref_ty =
                        *cached_u8_ref.get_or_insert_with(|| find_imm_u8_ref_ty(table, u8_ty));
                    let Some(u8_ref_ty) = u8_ref_ty else {
                        continue;
                    };
                    rewrites.push((
                        bb,
                        op_idx,
                        Rewrite::ByteArrayLoad {
                            src_slice: orig.src_slice,
                            off: load_off,
                            n,
                            u8_ty,
                            u8_ref_ty,
                            arr_ty,
                        },
                    ));
                }
                _ => {}
            }
        }
    }

    if rewrites.is_empty() {
        return pre_changed;
    }

    // Apply in reverse `(bb, op_idx)` order so earlier op indices stay exact when splicing.
    rewrites.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (bb, op_idx, rewrite) in rewrites {
        match rewrite {
            Rewrite::ReplaceKind(new_kind) => {
                func.blocks[bb].plain_ops[op_idx].kind = new_kind;
            }
            Rewrite::ByteArrayLoad {
                src_slice,
                off,
                n,
                u8_ty,
                u8_ref_ty,
                arr_ty,
            } => {
                let origin = func.blocks[bb].plain_ops[op_idx].origin;
                let mut inserted = Vec::with_capacity((n as usize) * 4);
                let mut bytes = Vec::with_capacity(n as usize);
                for i in 0..n {
                    let elem_proj = match off {
                        ByteLoadOffset::Const(base_off) => Proj::ConstantIndex {
                            offset: base_off + i,
                            min_length: base_off + n,
                            from_end: false,
                        },
                        ByteLoadOffset::Dynamic {
                            val: dyn_off,
                            ty: off_ty,
                            bytes: off_bytes,
                        } => {
                            let idx = if i == 0 {
                                dyn_off
                            } else {
                                let k_id = func.push_value(off_ty, Carrier::Baseline, origin);
                                inserted.push(Op {
                                    result: Some(k_id),
                                    origin,
                                    kind: OpKind::Const(ConstTree::Scalar {
                                        bits: u128::from(i),
                                        bytes: off_bytes,
                                    }),
                                });
                                let sum_id = func.push_value(off_ty, Carrier::Baseline, origin);
                                inserted.push(Op {
                                    result: Some(sum_id),
                                    origin,
                                    kind: OpKind::Binary {
                                        op: BinaryOp::Add,
                                        l: dyn_off,
                                        r: k_id,
                                        ty: off_ty,
                                    },
                                });
                                sum_id
                            };
                            Proj::Index(idx)
                        }
                    };
                    let ptr_id = func.push_value(u8_ref_ty, Carrier::Baseline, origin);
                    let byte_id = func.push_value(u8_ty, Carrier::Baseline, origin);
                    inserted.push(Op {
                        result: Some(ptr_id),
                        origin,
                        kind: OpKind::BorrowView {
                            root: Root::Value(src_slice),
                            path: vec![Proj::Deref, elem_proj],
                            mutable: false,
                        },
                    });
                    inserted.push(Op {
                        result: Some(byte_id),
                        origin,
                        kind: OpKind::Deref(ptr_id),
                    });
                    bytes.push(byte_id);
                }
                func.blocks[bb].plain_ops[op_idx].kind = OpKind::Aggregate {
                    ty: arr_ty,
                    variant: 0,
                    active_field: None,
                    fields: bytes,
                };
                func.blocks[bb].plain_ops.splice(op_idx..op_idx, inserted);
            }
        }
    }

    true
}

fn is_pure_address_proj(path: &[Proj]) -> bool {
    matches!(
        path,
        [Proj::Deref]
            | [
                Proj::Deref,
                Proj::Subslice { .. } | Proj::Index(_) | Proj::ConstantIndex { .. }
            ]
    )
}

fn is_sinkable_pure_op(func: &Func, table: &TypeTable, op: &Op) -> bool {
    let Some(res) = op.result else {
        return false;
    };
    let Some(res_def) = func.values.get(res) else {
        return false;
    };
    if res_def.carrier != Carrier::Baseline {
        return false;
    }
    match &op.kind {
        OpKind::SliceView { .. } => true,
        OpKind::Copy(_) | OpKind::Move(_) => {
            !table.needs_clone(res_def.ty)
                || matches!(
                    table.get(table.peeled(res_def.ty)).map(|d| &d.kind),
                    Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                )
        }
        OpKind::BorrowView {
            root: Root::Value(v),
            path,
            mutable: false,
        }
        | OpKind::RawView {
            root: Root::Value(v),
            path,
            mutable: false,
        } => {
            is_pure_address_proj(path)
                && func
                    .values
                    .get(*v)
                    .is_some_and(|d| table.pointee(d.ty).is_some())
        }
        OpKind::Cast {
            kind:
                CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion | CastKind::IntToInt,
            ..
        } => true,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata | UnaryOp::Not | UnaryOp::Neg,
            ..
        } => true,
        OpKind::Binary {
            op:
                BinaryOp::Offset
                | BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::SubUnchecked
                | BinaryOp::Mul
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::Shl
                | BinaryOp::Shr
                | BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge,
            ..
        } => true,
        _ => false,
    }
}

fn dom_lca(cfg: &Cfg, mut a: RBlockId, mut b: RBlockId) -> Option<RBlockId> {
    let mut oa = cfg.doms.order.get(a.0 as usize).copied().flatten()?;
    let mut ob = cfg.doms.order.get(b.0 as usize).copied().flatten()?;
    while a != b {
        while oa > ob {
            a = cfg.doms.idom[a.0 as usize]?;
            oa = cfg.doms.order[a.0 as usize]?;
        }
        while ob > oa {
            b = cfg.doms.idom[b.0 as usize]?;
            ob = cfg.doms.order[b.0 as usize]?;
        }
    }
    Some(a)
}

/// Sinks pure, memory-independent ops down the dominator tree to the LCA of their use blocks,
/// clamped outside any natural loop that does not contain the original defining block.
pub(super) fn sink_pure_ops(func: &mut Func, table: &TypeTable) -> bool {
    if func.blocks.len() <= 1 {
        return false;
    }
    let cfg = Cfg::of(func);
    let loop_info = natural_loops(func.blocks.len(), &cfg.doms);

    // Precompute membership sets per loop for fast containment checks.
    let loop_sets: Vec<BTreeSet<RBlockId>> = loop_info
        .loops
        .values()
        .map(|blocks| blocks.iter().copied().collect())
        .collect();

    // Map each ValueId -> all blocks where it is used (ops, terminator, or outgoing edge args).
    let mut use_bbs: Vec<Vec<RBlockId>> = vec![Vec::new(); func.values.len()];
    let mut used_in_unreachable: Vec<bool> = vec![false; func.values.len()];
    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        block.for_each_use(|v| {
            let vi = v.0 as usize;
            if !reachable {
                if let Some(flag) = used_in_unreachable.get_mut(vi) {
                    *flag = true;
                }
                return;
            }
            if let Some(list) = use_bbs.get_mut(vi) {
                if list.last().copied() != Some(bb) {
                    list.push(bb);
                }
            }
        });
    }

    let mut moved_any = false;
    // Traverse in reverse RPO and reverse op order so consumer chains sink before producers,
    // inserting sunk ops at index 0 of `target.plain_ops` to preserve SSA def-before-use order.
    let rev_rpo: Vec<RBlockId> = cfg.doms.rpo.iter().copied().rev().collect();
    for def_bb in rev_rpo {
        let mut op_idx = func.blocks[def_bb].plain_ops.len();
        while op_idx > 0 {
            op_idx -= 1;
            let op = &func.blocks[def_bb].plain_ops[op_idx];
            if !is_sinkable_pure_op(func, table, op) {
                continue;
            }
            // Do not sink an op whose result itself is mutated via `SetField`/`SetDiscriminant`
            // or a mutable borrow (defensive guard for `Move`/`Copy`).
            let Some(val) = op.result else {
                continue;
            };
            let vi = val.0 as usize;
            if used_in_unreachable.get(vi).copied().unwrap_or(true) {
                continue;
            }
            let uses = &use_bbs[vi];
            if uses.is_empty() {
                continue;
            }
            let mut lca = uses[0];
            let mut ok = true;
            for &u_bb in &uses[1..] {
                match dom_lca(&cfg, lca, u_bb) {
                    Some(next) => lca = next,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || lca == def_bb || !cfg.doms.dominates(def_bb, lca) {
                continue;
            }

            // Clamp `target` outside every natural loop that does not contain `def_bb`, and
            // never sink to a strictly deeper natural-loop nesting depth.
            let def_depth = loop_info.depth(def_bb);
            let mut target = lca;
            while target != def_bb {
                let enters_new_loop = loop_info.depth(target) > def_depth
                    || loop_sets
                        .iter()
                        .any(|set| set.contains(&target) && !set.contains(&def_bb));
                if !enters_new_loop {
                    break;
                }
                match cfg.doms.idom[target.0 as usize] {
                    Some(parent) => target = parent,
                    None => {
                        target = def_bb;
                        break;
                    }
                }
            }
            if target == def_bb || !cfg.doms.dominates(def_bb, target) {
                continue;
            }

            // Move the op from `def_bb` to the start of `target`.
            let op = func.blocks[def_bb].plain_ops.remove(op_idx);
            // Update `use_bbs` for every operand of `op` so earlier producers in `def_bb` (or
            // dominating blocks) see the op's new home in `target` on this exact pass!
            let mut operands: Vec<ValueId> = Vec::new();
            op.kind.for_each_use(|u| operands.push(u));
            func.blocks[target].plain_ops.insert(0, op);
            moved_any = true;

            for u in operands {
                // Recompute `use_bbs[u]` cleanly only for `def_bb` and `target`.
                let ui = u.0 as usize;
                let still_in_def = {
                    let mut found = false;
                    func.blocks[def_bb].for_each_use(|v| {
                        if v == u {
                            found = true;
                        }
                    });
                    found
                };
                if let Some(list) = use_bbs.get_mut(ui) {
                    if !still_in_def {
                        list.retain(|&b| b != def_bb);
                    }
                    if !list.contains(&target) {
                        list.push(target);
                    }
                }
            }
        }
    }

    moved_any
}
