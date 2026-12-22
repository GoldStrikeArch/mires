//! Whole-program `FlatI64ArrayPlan` reference, element-pointer, and coerced-slice collection.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, OpKind, Proj, RBlockId, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{CastKind, DropGlue, UnaryOp};
use mires_object::jir::types::{TypeId, TypeKind, TypeTable};

use crate::plan::flat_i64_array::{FlatI64ArrayInfo, FlatI64ArrayPlan};

use super::super::super::value;
use super::flat_slice::{
    collect_flat_readonly_slice_closure, flat_is_mut_ref_ty, flat_ptr_pointee_peeled,
};
use super::worklist::{resolve_elem_ptrs, resolve_elem_ptrs_with_materialized};
use super::{
    classify_array_elem_path, flat_ref_ptr_info, is_const_pair_array_tree, ElemPtrOrigin,
    FlatRefBacking, FlatRefInfo, PairArrayAnalysis, PairArrayAnalyzeCx, PairArrayElemPtr,
    PairArrayRoot, RawArrayStep,
};

fn flat_ref_def_is_pure(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    mut v: ValueId,
) -> bool {
    for _ in 0..8 {
        let Some((bi, oi)) = defs.get(v).copied().flatten() else {
            return true;
        };
        let Some(op) = func
            .blocks
            .get(RBlockId(bi))
            .and_then(|b| b.op(oi as usize))
        else {
            return false;
        };
        match &op.kind {
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Field { .. }
            | OpKind::BorrowView { .. }
            | OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                ..
            } => return true,
            OpKind::Deref(inner) => v = *inner,
            _ => return false,
        }
    }
    false
}

fn collect_flat_elem_ptr_closure(
    cx: &PairArrayAnalyzeCx<'_>,
    ep: ValueId,
    initial_origin: ElemPtrOrigin,
    elem_ty: TypeId,
) -> Option<(BTreeMap<ValueId, ElemPtrOrigin>, usize)> {
    let peeled_elem = cx.table.peeled(elem_ty);
    let mut elem_ptrs = BTreeMap::new();
    let mut queue = vec![ep];
    elem_ptrs.insert(ep, initial_origin);
    let mut access_count = 0usize;

    while let Some(p) = queue.pop() {
        if cx.uses.term_used[p.0 as usize] {
            return None;
        }
        let origin = *elem_ptrs.get(&p)?;
        if !cx.uses.val_uses[p.0 as usize].is_empty()
            && !cx.plan.inline.contains(&p)
            && !cx.plan.names.contains_key(&p)
        {
            return None;
        }
        let next_origin = match origin {
            ElemPtrOrigin::Const(k) => ElemPtrOrigin::Const(k),
            ElemPtrOrigin::DynamicDirect(_) | ElemPtrOrigin::DynamicAlias(_) => {
                ElemPtrOrigin::DynamicAlias(p)
            }
            ElemPtrOrigin::Offset { .. } | ElemPtrOrigin::NormalOp => return None,
        };
        for &(bi, oi) in &cx.uses.val_uses[p.0 as usize] {
            let op = cx.func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == p => {
                    let res = op.result?;
                    if cx.uses.term_used[res.0 as usize] {
                        return None;
                    }
                    if elem_ptrs.insert(res, next_origin).is_none() {
                        queue.push(res);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: src,
                    to,
                    ..
                } if *src == p => {
                    if flat_ptr_pointee_peeled(cx.table, *to) != Some(peeled_elem) {
                        return None;
                    }
                    let res = op.result?;
                    if cx.uses.term_used[res.0 as usize] {
                        return None;
                    }
                    if elem_ptrs.insert(res, next_origin).is_none() {
                        queue.push(res);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == p && path.as_slice() == [Proj::Deref] => {
                    let res = op.result?;
                    if cx.uses.term_used[res.0 as usize] {
                        return None;
                    }
                    if elem_ptrs.insert(res, next_origin).is_none() {
                        queue.push(res);
                    }
                }
                OpKind::Deref(ptr) if *ptr == p => {
                    if cx.table.peeled(cx.func.values[op.result?].ty) != peeled_elem {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.as_slice() == [p] && cx.interns.str(*name) == Some("read_via_copy") =>
                {
                    if cx.table.peeled(cx.func.values[op.result?].ty) != peeled_elem {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => {
                    if cx.table.peeled(cx.func.values[*v].ty) != peeled_elem {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 2
                        && args[0] == p
                        && args[1] != p
                        && cx.interns.str(*name) == Some("write_via_move") =>
                {
                    if cx.table.peeled(cx.func.values[args[1]].ty) != peeled_elem
                        || op
                            .result
                            .is_some_and(|r| !cx.table.is_zst(cx.func.values[r].ty))
                    {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == p && path.is_empty() => {}
                _ => return None,
            }
        }
    }
    Some((elem_ptrs, access_count))
}

fn collect_flat_meta_slice_closure(
    cx: &PairArrayAnalyzeCx<'_>,
    root: ValueId,
) -> Option<BTreeSet<ValueId>> {
    let mut visited = BTreeSet::new();
    let mut queue = vec![root];
    visited.insert(root);
    while let Some(v) = queue.pop() {
        if cx.uses.term_used[v.0 as usize] {
            return None;
        }
        for &(bi, oi) in &cx.uses.val_uses[v.0 as usize] {
            let op = cx.func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: uv,
                    ..
                } if *uv == v => {}
                OpKind::Intrinsic { name, args, .. }
                    if args.as_slice() == [v] && cx.interns.str(*name) == Some("ptr_metadata") => {}
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == v && path.is_empty() => {}
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == v => {
                    let res = op.result?;
                    if visited.insert(res) {
                        queue.push(res);
                    }
                }
                _ => return None,
            }
        }
    }
    Some(visited)
}

fn collect_flat_coerced_slice(
    cx: &PairArrayAnalyzeCx<'_>,
    flat_plan: &FlatI64ArrayPlan,
    out: &mut PairArrayAnalysis,
    src_v: ValueId,
    from: TypeId,
    to: TypeId,
    res: ValueId,
) {
    if out.whole_ptrs.contains_key(&res) || out.flat_meta_slices.contains_key(&res) {
        return;
    }
    let Some(flat_info) = flat_ref_ptr_info(Some(flat_plan), cx.table, from) else {
        return;
    };
    let is_elem_slice = value::pointee_of(cx.table, cx.table.peeled(to))
        .and_then(|pt| cx.table.get(cx.table.peeled(pt)))
        .is_some_and(|d| {
            matches!(
                d.kind,
                TypeKind::Slice(el) if cx.table.peeled(el) == flat_info.elem_ty
            )
        });
    if !is_elem_slice {
        return;
    }
    if flat_is_mut_ref_ty(cx.table, to) {
        if let Some(meta_vals) = collect_flat_meta_slice_closure(cx, res) {
            for mv in meta_vals {
                out.flat_meta_slices.insert(mv, flat_info.len);
            }
        }
        return;
    }
    let Some(closure) = collect_flat_readonly_slice_closure(cx, res, flat_info) else {
        return;
    };
    if closure.elem_ptrs.is_empty() {
        for mv in closure.slice_vals {
            out.flat_meta_slices.insert(mv, flat_info.len);
        }
        out.dead_wrappers.extend(closure.dead_field_refs);
        return;
    }
    if closure.access_count > 1
        && cx.plan.inline.contains(&src_v)
        && !flat_ref_def_is_pure(cx.func, cx.defs, src_v)
    {
        return;
    }
    let Some((resolved, dyn_inits)) =
        resolve_elem_ptrs_with_materialized(cx.plan, &closure.elem_ptrs, &closure.must_materialize)
    else {
        return;
    };
    if resolved.keys().any(|p| out.elem_ptrs.contains_key(p)) {
        return;
    }
    out.flat_refs.entry(src_v).or_insert(FlatRefInfo {
        len: flat_info.len,
        elem_ty: flat_info.elem_ty,
        backing: FlatRefBacking::Value(src_v),
    });
    for mv in closure.slice_vals {
        out.flat_meta_slices.insert(mv, flat_info.len);
    }
    out.dead_wrappers.extend(closure.dead_field_refs);
    for (diff_res, a, b, is_unsigned) in closure.ptr_diffs {
        if let (Some(&ia), Some(&ib)) = (resolved.get(&a), resolved.get(&b)) {
            out.flat_ptr_diffs.insert(diff_res, (ia, ib, is_unsigned));
        }
    }
    for (cmp_res, bin_op, l, r) in closure.ptr_cmps {
        if let (Some(&il), Some(&ir)) = (resolved.get(&l), resolved.get(&r)) {
            out.flat_ptr_cmps.insert(cmp_res, (bin_op, il, ir));
        }
    }
    let root_id = PairArrayRoot::FlatRef(src_v);
    for (p, index) in resolved {
        out.elem_ptrs.insert(
            p,
            PairArrayElemPtr {
                root: root_id,
                index,
            },
        );
    }
    for (p, init) in dyn_inits {
        out.dyn_ptr_inits.insert(p, init);
    }
}

fn find_flat_borrow_index_step(
    func: &Func,
    table: &TypeTable,
    flat_plan: &FlatI64ArrayPlan,
    root: Root,
    path: &[Proj],
) -> Option<(usize, FlatI64ArrayInfo)> {
    let mut cur_ty = func.root_ty(root)?;
    for (step_idx, step) in path.iter().enumerate() {
        let peeled = table.peeled(cur_ty);
        match *step {
            Proj::Deref => {
                let TypeKind::Reference { pointee, .. } = table.get(peeled)?.kind else {
                    return None;
                };
                cur_ty = pointee;
            }
            Proj::Field { ty, .. } => cur_ty = ty,
            Proj::Downcast { .. } => {}
            Proj::Subslice { .. } => return None,
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if let Some(info) = flat_plan.info(table, cur_ty) {
                    return (step_idx + 1 == path.len()).then_some((step_idx, info));
                }
                let elem = match table.get(peeled)?.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => element,
                    _ => return None,
                };
                cur_ty = elem;
            }
        }
    }
    None
}

fn collect_flat_borrow_view(
    cx: &PairArrayAnalyzeCx<'_>,
    flat_plan: &FlatI64ArrayPlan,
    out: &mut PairArrayAnalysis,
    root: Root,
    path: &[Proj],
    ep: ValueId,
) {
    if out.elem_ptrs.contains_key(&ep) || out.whole_ptrs.contains_key(&ep) {
        return;
    }
    let Some((idx_step, flat_info)) =
        find_flat_borrow_index_step(cx.func, cx.table, flat_plan, root, path)
    else {
        return;
    };
    let Some(step) = classify_array_elem_path(
        cx.func,
        cx.table,
        cx.defs,
        flat_info.elem_ty,
        flat_info.len,
        &path[idx_step..],
    ) else {
        return;
    };
    let initial_origin = match step {
        RawArrayStep::Const(k) => ElemPtrOrigin::Const(k),
        RawArrayStep::Dynamic(idx_v) => ElemPtrOrigin::DynamicDirect(idx_v),
    };
    let Some((local_elem_ptrs, access_count)) =
        collect_flat_elem_ptr_closure(cx, ep, initial_origin, flat_info.elem_ty)
    else {
        return;
    };
    let (flat_key, backing) = match (root, idx_step) {
        (Root::Value(v), 0) => (v, FlatRefBacking::Value(v)),
        (Root::Value(p), 1) if matches!(path.first(), Some(Proj::Deref)) => {
            (p, FlatRefBacking::Value(p))
        }
        (Root::Cell(c), 0) => (ep, FlatRefBacking::Cell(c)),
        (_, prefix_len) => (
            ep,
            FlatRefBacking::PlacePrefix {
                view_val: ep,
                prefix_len,
            },
        ),
    };
    let inline_base = match backing {
        FlatRefBacking::Value(arr_v) => Some(arr_v),
        FlatRefBacking::PlacePrefix { .. } => match root {
            Root::Value(root_v) => Some(root_v),
            Root::Cell(_) => None,
        },
        FlatRefBacking::Cell(_) => None,
    };
    if let Some(base_v) = inline_base {
        if access_count > 1
            && cx.plan.inline.contains(&base_v)
            && !flat_ref_def_is_pure(cx.func, cx.defs, base_v)
        {
            return;
        }
    }
    let Some((resolved, dyn_inits)) = resolve_elem_ptrs(cx.plan, &local_elem_ptrs) else {
        return;
    };
    out.flat_refs.entry(flat_key).or_insert(FlatRefInfo {
        len: flat_info.len,
        elem_ty: flat_info.elem_ty,
        backing,
    });
    let root_id = PairArrayRoot::FlatRef(flat_key);
    for (p, index) in resolved {
        out.elem_ptrs.insert(
            p,
            PairArrayElemPtr {
                root: root_id,
                index,
            },
        );
    }
    for (p, init) in dyn_inits {
        out.dyn_ptr_inits.insert(p, init);
    }
}

fn collect_flat_store_through(
    cx: &PairArrayAnalyzeCx<'_>,
    flat_plan: &FlatI64ArrayPlan,
    out: &mut PairArrayAnalysis,
    (bi, oi): (RBlockId, usize),
    ptr: ValueId,
    src_v: ValueId,
) {
    if out.whole_ptrs.contains_key(&ptr) || out.elem_ptrs.contains_key(&ptr) {
        return;
    }
    let Some(flat_info) = flat_ref_ptr_info(Some(flat_plan), cx.table, cx.func.values[ptr].ty)
    else {
        return;
    };
    out.flat_refs.entry(ptr).or_insert(FlatRefInfo {
        len: flat_info.len,
        elem_ty: flat_info.elem_ty,
        backing: FlatRefBacking::Value(ptr),
    });
    out.flat_whole_ptrs.insert(ptr, ptr);

    // Adopt single-use pure array initializers (`Repeat`/`Aggregate`/`Const`)
    // feeding `*state = ...` directly so no intermediate `Int32Array` is allocated.
    if out.pair_array_transfers.contains_key(&src_v)
        || out.flat_pack_transfers.contains_key(&src_v)
        || out.arrays.contains_key(&PairArrayRoot::Value(src_v))
        || out.whole_val_aliases.contains_key(&src_v)
        || out.flat_refs.contains_key(&src_v)
        || out.virtual_inits.contains(&src_v)
        || cx.uses.term_used[src_v.0 as usize]
        || cx.uses.val_uses[src_v.0 as usize].len() != 1
    {
        return;
    }
    let Some((def_bi, def_oi)) = cx.defs.get(src_v).copied().flatten() else {
        return;
    };
    if RBlockId(def_bi) != bi || (def_oi as usize) >= oi {
        return;
    }
    let block = &cx.func.blocks[bi];
    let Some(def_op) = block.op(def_oi as usize) else {
        return;
    };
    let eligible = match &def_op.kind {
        OpKind::Repeat { count, .. } => *count as usize == flat_info.len,
        OpKind::Aggregate { fields, .. } => fields.len() == flat_info.len,
        OpKind::Const(tree) => is_const_pair_array_tree(tree, flat_info.len),
        _ => false,
    };
    let order_safe = eligible
        && (cx.plan.inline.contains(&src_v)
            || ((def_oi as usize) + 1..oi).all(|mid| {
                block.op(mid).is_some_and(|mid_op| match mid_op.result {
                    None => matches!(
                        mid_op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    ),
                    Some(mid_res) => {
                        cx.plan.inline.contains(&mid_res) || out.is_skipped_decl(mid_res)
                    }
                })
            }));
    if order_safe {
        out.virtual_inits.insert(src_v);
    }
}

fn collect_flat_whole_read(
    cx: &PairArrayAnalyzeCx<'_>,
    flat_plan: &FlatI64ArrayPlan,
    out: &mut PairArrayAnalysis,
    ptr: ValueId,
    res: ValueId,
) {
    if !out.arrays.contains_key(&PairArrayRoot::Value(res)) || out.whole_ptrs.contains_key(&ptr) {
        return;
    }
    let Some(flat_info) = flat_ref_ptr_info(Some(flat_plan), cx.table, cx.func.values[ptr].ty)
    else {
        return;
    };
    out.flat_refs.entry(ptr).or_insert(FlatRefInfo {
        len: flat_info.len,
        elem_ty: flat_info.elem_ty,
        backing: FlatRefBacking::Value(ptr),
    });
    out.flat_whole_ptrs.insert(ptr, ptr);
}

pub(super) fn collect_flat_i64_refs(
    cx: &PairArrayAnalyzeCx<'_>,
    flat_plan: &FlatI64ArrayPlan,
    out: &mut PairArrayAnalysis,
) {
    for (bi, block) in cx.func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::BorrowView { root, path, .. } => {
                    if let Some(ep) = op.result {
                        collect_flat_borrow_view(cx, flat_plan, out, *root, path, ep);
                    }
                }
                OpKind::StoreThrough { ptr, v } => {
                    collect_flat_store_through(cx, flat_plan, out, (bi, oi), *ptr, *v);
                }
                OpKind::Deref(ptr) => {
                    if let Some(res) = op.result {
                        collect_flat_whole_read(cx, flat_plan, out, *ptr, res);
                    }
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 1 && cx.interns.str(*name) == Some("read_via_copy") =>
                {
                    if let Some(res) = op.result {
                        collect_flat_whole_read(cx, flat_plan, out, args[0], res);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: src_v,
                    from,
                    to,
                } => {
                    if let Some(res) = op.result {
                        collect_flat_coerced_slice(cx, flat_plan, out, *src_v, *from, *to, res);
                    }
                }
                _ => {}
            }
        }
    }
}
