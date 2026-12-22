//! Whole-program ZST-erasure Stage 1 scan: erased cast targets, Pass A ref taint,
//! Pass B ZST arithmetic/un-erasure checks, and ADT carrier candidate discovery.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, CastKind, ConstTree, DropGlue, GlobalReference, ItemId, UnaryOp,
};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};

use super::super::super::value;
use super::super::use_index::{
    classify_raw_view_after_deref, collect_local_zst_adt_field_sinks, is_single_element_intrinsic,
    is_single_non_zst_wrapper_aggregate, is_thin_sized_pointee, zst_raw_pointee, OpLoc,
    PtrUseIndex, PtrUseSite, RawViewDerefStep,
};
use super::{AdtFieldKey, CandidateDiscovery, CandidateSpec, RecordedCallee, Stage1Chunk};

fn record_erased_cast_target_pair(
    table: &TypeTable,
    from_ty: TypeId,
    to_ty: TypeId,
    targets: &mut BTreeSet<TypeId>,
) {
    let (Some(from_pt), Some(to_pt)) = (
        value::pointee_of(table, from_ty),
        value::pointee_of(table, to_ty),
    ) else {
        return;
    };
    if !table.is_zst(from_pt) || table.is_zst(to_pt) {
        return;
    }
    let peeled_to = table.peeled(to_pt);
    targets.insert(peeled_to);
    if let Some(TypeKind::Slice(elem)) = value::kind(table, peeled_to) {
        let peeled_elem = table.peeled(*elem);
        if !table.is_zst(peeled_elem) {
            targets.insert(peeled_elem);
        }
    }
}

fn collect_erased_cast_target_op(
    table: &TypeTable,
    func: &Func,
    op: &Op,
    targets: &mut BTreeSet<TypeId>,
) {
    match &op.kind {
        OpKind::Cast { from, to, .. } => record_erased_cast_target_pair(table, *from, *to, targets),
        OpKind::Intrinsic { args, .. } => {
            if let (Some(&first_arg), Some(res)) = (args.first(), op.result) {
                if let (Some(from_ty), Some(to_ty)) = (func.ty(first_arg), func.ty(res)) {
                    record_erased_cast_target_pair(table, from_ty, to_ty, targets);
                }
            }
        }
        OpKind::Aggregate { ty, fields, .. }
            if matches!(
                value::kind(table, table.peeled(*ty)),
                Some(TypeKind::RawPointer { .. })
            ) =>
        {
            if let Some(&first) = fields.first() {
                if let Some(from_ty) = func.ty(first) {
                    record_erased_cast_target_pair(table, from_ty, *ty, targets);
                }
            }
        }
        _ => {}
    }
}

pub(super) fn collect_erased_cast_targets_in_func(
    table: &TypeTable,
    func: &Func,
    targets: &mut BTreeSet<TypeId>,
) {
    for block in &func.blocks {
        for op in block.all_ops() {
            collect_erased_cast_target_op(table, func, op, targets);
        }
    }
}

/// Collects peeled non-ZST target pointee types of all ZST-to-non-ZST pointer casts across
/// `funcs` (`*const/mut () -> *const/mut T` via `Cast`, single-arg `Intrinsic` transmute,
/// `aggregate_raw_ptr`, or `RawPointer` `Aggregate`).
///
/// Passed into `LowerEnv::erased_cast_info` so `__rt.note_prefix` is emitted only when at least
/// one strict offset-0 prefix field type of the erased aggregate is recovered somewhere in the
/// program.
#[cfg(test)]
pub(crate) fn compute_erased_cast_targets<'a>(
    table: &TypeTable,
    funcs: impl Iterator<Item = &'a Func>,
) -> BTreeSet<TypeId> {
    let mut targets = BTreeSet::new();
    for func in funcs {
        collect_erased_cast_targets_in_func(table, func, &mut targets);
    }
    targets
}

enum RefRawUseOutcome {
    SingleElementOrZst(Vec<(TypeId, Option<ValueId>)>),
    ArithmeticOrEscape,
}

fn analyze_ref_raw_uses(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    index: &PtrUseIndex,
    seed: ValueId,
    seed_pt: TypeId,
) -> RefRawUseOutcome {
    let mut queue = vec![seed];
    let mut seen = BTreeSet::new();
    let mut zst_erasures = Vec::new();
    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let cur_pointee = func
            .ty(cur)
            .and_then(|ty| value::pointee_of(table, table.peeled(ty)))
            .map(|pt| table.peeled(pt));
        for site in index.uses_of(func, cur) {
            match site {
                PtrUseSite::EdgeArg(param) => queue.push(param),
                PtrUseSite::Escape => return RefRawUseOutcome::ArithmeticOrEscape,
                PtrUseSite::Op(op) => match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        let Some(r) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == cur => {
                        let Some(r) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur => {
                        let Some(cur_pt) = cur_pointee else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        let peeled_to = table.peeled(*to);
                        if let Some(z) = zst_raw_pointee(table, peeled_to) {
                            zst_erasures.push((z, op.result));
                            continue;
                        }
                        if !matches!(
                            value::kind(table, peeled_to),
                            Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
                        ) {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        }
                        let Some(to_pt_raw) = value::pointee_of(table, peeled_to) else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        if table.crosses_transparent_union(to_pt_raw)
                            || !is_thin_sized_pointee(table, to_pt_raw)
                            || table.peeled(to_pt_raw) != cur_pt
                        {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        }
                        let Some(r) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        queue.push(r);
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } if is_single_non_zst_wrapper_aggregate(
                        table,
                        func,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    ) =>
                    {
                        let Some(r) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        queue.push(r);
                    }
                    OpKind::Field { base, .. } if *base == cur => {
                        let Some(r) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        if func.ty(r).is_some_and(|ty| !table.is_zst(ty)) {
                            queue.push(r);
                        }
                    }
                    OpKind::Deref(p) if *p == cur => {}
                    OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {}
                    OpKind::Intrinsic { name, args, .. }
                        if args.first() == Some(&cur) && !args[1..].contains(&cur) =>
                    {
                        let n = interns.str(*name);
                        if is_single_element_intrinsic(n) {
                            continue;
                        }
                        if matches!(n, Some("transmute" | "transmute_unchecked")) && args.len() == 1
                        {
                            if let Some(z) = op
                                .result
                                .and_then(|r| func.ty(r))
                                .and_then(|ty| zst_raw_pointee(table, ty))
                            {
                                zst_erasures.push((z, op.result));
                                continue;
                            }
                        }
                        return RefRawUseOutcome::ArithmeticOrEscape;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == cur && path.as_slice() == [Proj::Deref] => {
                        let Some(res) = op.result else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        };
                        queue.push(res);
                    }
                    OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == cur
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|pr| matches!(pr, Proj::Index(iv) if *iv == cur)) =>
                    {
                        let start_pt = func
                            .ty(cur)
                            .and_then(|ty| value::pointee_of(table, ty))
                            .unwrap_or(seed_pt);
                        if classify_raw_view_after_deref(table, start_pt, &path[1..])
                            == RawViewDerefStep::TransparentOnly
                        {
                            let Some(res) = op.result else {
                                return RefRawUseOutcome::ArithmeticOrEscape;
                            };
                            queue.push(res);
                        } else {
                            return RefRawUseOutcome::ArithmeticOrEscape;
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => return RefRawUseOutcome::ArithmeticOrEscape,
                },
            }
        }
    }
    RefRawUseOutcome::SingleElementOrZst(zst_erasures)
}

fn check_fn_ptr_transmute(
    table: &TypeTable,
    interns: &Interns,
    from_ty: TypeId,
    to_ty: TypeId,
    out: &mut Stage1Chunk,
) {
    let (Some(TypeKind::FnPtr { sig: from_sig_id }), Some(TypeKind::FnPtr { sig: to_sig_id })) = (
        value::kind(table, table.peeled(from_ty)),
        value::kind(table, table.peeled(to_ty)),
    ) else {
        return;
    };
    let (Some(from_sig), Some(to_sig)) = (interns.sig(*from_sig_id), interns.sig(*to_sig_id))
    else {
        return;
    };
    let disqualify_all_zsts = |sig: &mires_object::jir::types::SigDescriptor,
                               disqualified: &mut BTreeSet<TypeId>| {
        for &ty in &sig.inputs {
            if let Some(z) = zst_raw_pointee(table, ty) {
                disqualified.insert(z);
            }
        }
        if let Some(z) = zst_raw_pointee(table, sig.output) {
            disqualified.insert(z);
        }
    };
    if from_sig.inputs.len() != to_sig.inputs.len() {
        disqualify_all_zsts(from_sig, &mut out.disqualified_zsts);
        disqualify_all_zsts(to_sig, &mut out.disqualified_zsts);
        for &to_arg in &to_sig.inputs {
            if let Some(TypeKind::Reference { pointee: t, .. }) =
                value::kind(table, table.peeled(to_arg))
            {
                let pt = table.peeled(*t);
                if !table.is_zst(pt) {
                    out.ref_to_arith_raw_types.insert(pt);
                }
            }
        }
        return;
    }
    if table.peeled(from_sig.output) != table.peeled(to_sig.output) {
        if let Some(z) = zst_raw_pointee(table, from_sig.output) {
            out.disqualified_zsts.insert(z);
        }
        if let Some(z) = zst_raw_pointee(table, to_sig.output) {
            out.disqualified_zsts.insert(z);
        }
    }
    for (&from_arg, &to_arg) in from_sig.inputs.iter().zip(to_sig.inputs.iter()) {
        if table.peeled(from_arg) == table.peeled(to_arg) {
            continue;
        }
        // A transmute producing `fn(..., &T, ...)` from a different parameter type could smuggle
        // raw/erased pointer operations into a `&T` function pointer.
        if let Some(TypeKind::Reference { pointee: t, .. }) =
            value::kind(table, table.peeled(to_arg))
        {
            let pt = table.peeled(*t);
            if !table.is_zst(pt) {
                out.ref_to_arith_raw_types.insert(pt);
            }
        }
        if let Some(z) = zst_raw_pointee(table, from_arg) {
            out.disqualified_zsts.insert(z);
        }
        if let Some(z) = zst_raw_pointee(table, to_arg) {
            if let Some(TypeKind::Reference { pointee: t, .. }) =
                value::kind(table, table.peeled(from_arg))
            {
                if is_thin_sized_pointee(table, *t) && !table.crosses_transparent_union(*t) {
                    out.candidate_zsts.insert(z);
                    out.ref_to_zst_deps
                        .entry(table.peeled(*t))
                        .or_default()
                        .insert(z);
                    continue;
                }
            }
            out.disqualified_zsts.insert(z);
        }
    }
}

fn analyze_unerased_ptr_uses(
    func: &Func,
    interns: &Interns,
    index: &PtrUseIndex,
    (z, seed, to_pt): (TypeId, ValueId, TypeId),
    out: &mut Stage1Chunk,
) {
    let table = &interns.types;
    if !is_thin_sized_pointee(table, to_pt) || table.crosses_transparent_union(to_pt) {
        out.disqualified_zsts.insert(z);
        return;
    }
    let seed_pt = table.peeled(to_pt);
    let mut queue = vec![seed];
    let mut seen = BTreeSet::new();
    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let cur_pointee = func
            .ty(cur)
            .and_then(|ty| value::pointee_of(table, table.peeled(ty)))
            .map(|pt| table.peeled(pt));
        for site in index.uses_of(func, cur) {
            match site {
                PtrUseSite::EdgeArg(param) => queue.push(param),
                PtrUseSite::Escape => {
                    out.disqualified_zsts.insert(z);
                    return;
                }
                PtrUseSite::Op(op) => match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        let Some(r) = op.result else {
                            out.disqualified_zsts.insert(z);
                            return;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == cur => {
                        let Some(r) = op.result else {
                            out.disqualified_zsts.insert(z);
                            return;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur => {
                        let Some(cur_pt) = cur_pointee else {
                            out.disqualified_zsts.insert(z);
                            return;
                        };
                        let peeled_to = table.peeled(*to);
                        if let Some(z2) = zst_raw_pointee(table, peeled_to) {
                            if z2 != z {
                                out.zst_rev_edges.entry(z2).or_default().insert(z);
                            }
                            continue;
                        }
                        if !matches!(
                            value::kind(table, peeled_to),
                            Some(TypeKind::RawPointer { .. })
                        ) {
                            out.disqualified_zsts.insert(z);
                            return;
                        }
                        let Some(to_pt_raw) = value::pointee_of(table, peeled_to) else {
                            out.disqualified_zsts.insert(z);
                            return;
                        };
                        if table.crosses_transparent_union(to_pt_raw)
                            || !is_thin_sized_pointee(table, to_pt_raw)
                            || table.peeled(to_pt_raw) != cur_pt
                        {
                            out.disqualified_zsts.insert(z);
                            return;
                        }
                        let Some(r) = op.result else {
                            out.disqualified_zsts.insert(z);
                            return;
                        };
                        queue.push(r);
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } if is_single_non_zst_wrapper_aggregate(
                        table,
                        func,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    ) =>
                    {
                        let Some(r) = op.result else {
                            out.disqualified_zsts.insert(z);
                            return;
                        };
                        queue.push(r);
                    }
                    OpKind::Field { base, .. } if *base == cur => {
                        let Some(r) = op.result else {
                            out.disqualified_zsts.insert(z);
                            return;
                        };
                        if func.ty(r).is_some_and(|ty| !table.is_zst(ty)) {
                            queue.push(r);
                        }
                    }
                    OpKind::Deref(p) if *p == cur => {}
                    OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {}
                    OpKind::Intrinsic { name, args, .. }
                        if args.first() == Some(&cur) && !args[1..].contains(&cur) =>
                    {
                        let n = interns.str(*name);
                        if is_single_element_intrinsic(n) {
                            continue;
                        }
                        if matches!(n, Some("transmute" | "transmute_unchecked")) && args.len() == 1
                        {
                            if let Some(z2) = op
                                .result
                                .and_then(|r| func.ty(r))
                                .and_then(|ty| zst_raw_pointee(table, ty))
                            {
                                if z2 != z {
                                    out.zst_rev_edges.entry(z2).or_default().insert(z);
                                }
                                continue;
                            }
                        }
                        out.disqualified_zsts.insert(z);
                        return;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == cur
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|pr| matches!(pr, Proj::Index(iv) if *iv == cur)) =>
                    {
                        let Some(res) = op.result else {
                            out.disqualified_zsts.insert(z);
                            return;
                        };
                        let Some(TypeKind::Reference {
                            pointee: ref_pt, ..
                        }) = func
                            .ty(res)
                            .and_then(|ty| value::kind(table, table.peeled(ty)))
                        else {
                            out.disqualified_zsts.insert(z);
                            return;
                        };
                        if !is_thin_sized_pointee(table, *ref_pt)
                            || table.crosses_transparent_union(*ref_pt)
                        {
                            out.disqualified_zsts.insert(z);
                            return;
                        }
                        let peeled_ref_pt = table.peeled(*ref_pt);
                        if path.len() == 1 {
                            if peeled_ref_pt != seed_pt {
                                out.disqualified_zsts.insert(z);
                                return;
                            }
                            out.ref_to_zst_deps
                                .entry(peeled_ref_pt)
                                .or_default()
                                .insert(z);
                        } else if path[1..]
                            .iter()
                            .all(|pr| matches!(pr, Proj::Field { .. } | Proj::Downcast { .. }))
                        {
                            out.ref_to_zst_deps.entry(seed_pt).or_default().insert(z);
                            out.ref_to_zst_deps
                                .entry(peeled_ref_pt)
                                .or_default()
                                .insert(z);
                        } else {
                            out.disqualified_zsts.insert(z);
                            return;
                        }
                    }
                    OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == cur
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|pr| matches!(pr, Proj::Index(iv) if *iv == cur)) =>
                    {
                        let start_pt = func
                            .ty(cur)
                            .and_then(|ty| value::pointee_of(table, ty))
                            .unwrap_or(seed_pt);
                        if classify_raw_view_after_deref(table, start_pt, &path[1..])
                            == RawViewDerefStep::TransparentOnly
                        {
                            let Some(res) = op.result else {
                                out.disqualified_zsts.insert(z);
                                return;
                            };
                            queue.push(res);
                        } else {
                            out.disqualified_zsts.insert(z);
                            return;
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => {
                        out.disqualified_zsts.insert(z);
                        return;
                    }
                },
            }
        }
    }
}

pub(super) fn map_func_chunks<R: Send>(
    funcs: &[(&Func, &Interns)],
    f: impl Fn(&[(&Func, &Interns)]) -> R + Sync,
) -> Vec<R> {
    if funcs.is_empty() {
        return Vec::new();
    }
    let threads = crate::par::num_threads();
    if funcs.len() <= 32 || threads <= 1 {
        return vec![f(funcs)];
    }
    let n_chunks = (threads * 8).clamp(1, funcs.len());
    let chunk_size = funcs.len().div_ceil(n_chunks);
    let chunks: Vec<std::ops::Range<usize>> = (0..funcs.len())
        .step_by(chunk_size)
        .map(|start| start..(start + chunk_size).min(funcs.len()))
        .collect();
    crate::par::map(&chunks, |range| f(&funcs[range.clone()]))
}

pub(super) fn build_def_ops(func: &Func) -> IndexVec<ValueId, Option<OpLoc>> {
    let mut defs = IndexVec::from_fn(func.values.len(), |_| None);
    for (block, blk) in func.blocks.iter_enumerated() {
        for (op_idx, op) in blk.all_ops().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some(OpLoc {
                    block,
                    op_idx: op_idx as u32,
                });
            }
        }
    }
    defs
}

pub(super) fn build_cell_single_write(func: &Func) -> Vec<bool> {
    let mut writes = vec![0u32; func.cells.len()];
    let mut bad = vec![false; func.cells.len()];
    for blk in &func.blocks {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, .. } => {
                    let ci = cell.0 as usize;
                    if ci < writes.len() {
                        writes[ci] = writes[ci].saturating_add(1);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    let ci = c.0 as usize;
                    if ci < bad.len() {
                        bad[ci] = true;
                    }
                }
                _ => {}
            }
        }
    }
    writes
        .into_iter()
        .zip(bad)
        .map(|(w, is_bad)| w <= 1 && !is_bad)
        .collect()
}

pub(super) fn peel_copies(
    func: &Func,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..16 {
        let Some(loc) = def_ops.get(v).copied().flatten() else {
            break;
        };
        match &loc.op(func).kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            _ => break,
        }
    }
    v
}

fn match_ref_to_zst_sig(
    table: &TypeTable,
    from_sig: &mires_object::jir::types::SigDescriptor,
    to_sig: &mires_object::jir::types::SigDescriptor,
    expected_zst: TypeId,
) -> Option<(usize, TypeId, bool)> {
    if from_sig.inputs.len() != to_sig.inputs.len()
        || table.peeled(from_sig.output) != table.peeled(to_sig.output)
    {
        return None;
    }
    let mut matched: Option<(usize, TypeId, bool)> = None;
    for (idx, (&from_arg, &to_arg)) in from_sig.inputs.iter().zip(to_sig.inputs.iter()).enumerate()
    {
        if table.peeled(from_arg) == table.peeled(to_arg) {
            continue;
        }
        if matched.is_some() || zst_raw_pointee(table, to_arg) != Some(expected_zst) {
            return None;
        }
        let Some(TypeKind::Reference { pointee: t, .. }) =
            value::kind(table, table.peeled(from_arg))
        else {
            return None;
        };
        if table.crosses_transparent_union(*t) {
            return None;
        }
        let peeled_t = table.peeled(*t);
        let is_zst = table.is_zst(peeled_t);
        let sized_ok = if is_zst {
            table.get(peeled_t).is_some_and(|d| d.layout.is_sized())
        } else {
            is_thin_sized_pointee(table, *t)
        };
        if !sized_ok {
            return None;
        }
        matched = Some((idx, peeled_t, is_zst));
    }
    matched
}

pub(in super::super) fn trace_transmuted_fn_input_with<'a>(
    func: &'a Func,
    table: &TypeTable,
    interns: &Interns,
    mut def_of: impl FnMut(ValueId) -> Option<&'a Op>,
    fn_val: ValueId,
    expected_zst: TypeId,
) -> Option<RecordedCallee> {
    let target_ty = table.peeled(func.ty(fn_val)?);
    let Some(TypeKind::FnPtr { sig: target_sig_id }) = value::kind(table, target_ty) else {
        return None;
    };
    let target_sig = interns.sig(*target_sig_id)?;
    let mut fallback_fn_ptr: Option<(usize, TypeId, bool)> = None;
    let mut at = fn_val;
    for _ in 0..16 {
        let cur_ty = table.peeled(func.ty(at)?);
        match value::kind(table, cur_ty) {
            Some(TypeKind::FnDef {
                sig: def_sig_id,
                instance,
                ..
            }) => {
                let def_sig = interns.sig(*def_sig_id)?;
                let (param_idx, ref_pointee, ref_pointee_is_zst) =
                    match_ref_to_zst_sig(table, def_sig, target_sig, expected_zst)?;
                return Some(RecordedCallee {
                    item: instance.map(|inst| inst.item),
                    param_idx,
                    ref_pointee,
                    ref_pointee_is_zst,
                });
            }
            Some(TypeKind::Closure {
                upvars,
                fn_pointer_shim,
                ..
            }) if upvars.is_empty() => {
                if let Some((param_idx, ref_pointee, ref_pointee_is_zst)) = fallback_fn_ptr {
                    return Some(RecordedCallee {
                        item: fn_pointer_shim.map(|inst| inst.item),
                        param_idx,
                        ref_pointee,
                        ref_pointee_is_zst,
                    });
                }
            }
            Some(TypeKind::FnPtr { sig: from_sig_id }) if *from_sig_id != *target_sig_id => {
                if let Some(from_sig) = interns.sig(*from_sig_id) {
                    if let Some(m) = match_ref_to_zst_sig(table, from_sig, target_sig, expected_zst)
                    {
                        fallback_fn_ptr = Some(m);
                    }
                }
            }
            _ => {}
        }

        let Some(def_op) = def_of(at) else {
            break;
        };
        match &def_op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => at = *inner,
            OpKind::Cast {
                kind:
                    CastKind::Subtype
                    | CastKind::PointerCoercion
                    | CastKind::Transmute
                    | CastKind::FnPtrToPtr
                    | CastKind::PtrToPtr,
                v: inner,
                ..
            } => at = *inner,
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    interns.str(*name),
                    Some("transmute" | "transmute_unchecked")
                ) && args.len() == 1 =>
            {
                at = args[0];
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } if is_single_non_zst_wrapper_aggregate(
                table,
                func,
                *ty,
                *variant,
                *active_field,
                fields,
            ) =>
            {
                at = *fields
                    .iter()
                    .find(|&&f| func.ty(f).is_some_and(|t| !table.is_zst(t)))?;
            }
            OpKind::Field { base, .. }
                if func
                    .ty(*base)
                    .is_some_and(|bt| table.transparent_field(bt).is_some()) =>
            {
                at = *base;
            }
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(inst),
                offset: 0,
            }) => {
                if let Some((param_idx, ref_pointee, ref_pointee_is_zst)) = fallback_fn_ptr {
                    return Some(RecordedCallee {
                        item: Some(inst.item),
                        param_idx,
                        ref_pointee,
                        ref_pointee_is_zst,
                    });
                }
                break;
            }
            _ => break,
        }
    }
    let (param_idx, ref_pointee, ref_pointee_is_zst) = fallback_fn_ptr?;
    Some(RecordedCallee {
        item: None,
        param_idx,
        ref_pointee,
        ref_pointee_is_zst,
    })
}

pub(super) fn trace_transmuted_fn_input(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    fn_val: ValueId,
    expected_zst: TypeId,
) -> Option<RecordedCallee> {
    trace_transmuted_fn_input_with(
        func,
        table,
        interns,
        |v| def_ops.get(v).copied().flatten().map(|loc| loc.op(func)),
        fn_val,
        expected_zst,
    )
}

pub(super) fn resolve_unique_aggregate_fn_callee(
    func: &Func,
    interns: &Interns,
    def_ops: &mut Option<IndexVec<ValueId, Option<OpLoc>>>,
    ptr_fidx: usize,
    fields: &[ValueId],
    zst_pt: TypeId,
) -> Option<ItemId> {
    let table = &interns.types;
    let mut matched: Option<Option<ItemId>> = None;
    for (idx, &fn_val) in fields.iter().enumerate() {
        if idx == ptr_fidx {
            continue;
        }
        let is_fn_ptr = func
            .ty(fn_val)
            .and_then(|t| value::kind(table, table.peeled(t)))
            .is_some_and(|k| matches!(k, TypeKind::FnPtr { .. }));
        if !is_fn_ptr {
            continue;
        }
        let defs = def_ops.get_or_insert_with(|| build_def_ops(func));
        if let Some(callee) = trace_transmuted_fn_input(func, table, interns, defs, fn_val, zst_pt)
        {
            if matched.is_some() {
                return None;
            }
            matched = Some(callee.item);
        }
    }
    matched.flatten()
}

fn discover_adt_candidates_in_aggregate(
    func: &Func,
    interns: &Interns,
    def_ops: &mut Option<IndexVec<ValueId, Option<OpLoc>>>,
    ty: TypeId,
    variant: u32,
    fields: &[ValueId],
    out: &mut BTreeMap<AdtFieldKey, CandidateDiscovery>,
) {
    let table = &interns.types;
    if fields.len() < 2 || table.transparent_field(ty).is_some() {
        return;
    }
    let has_fn_ptr = fields.iter().any(|&f| {
        func.ty(f)
            .and_then(|t| value::kind(table, table.peeled(t)))
            .is_some_and(|k| matches!(k, TypeKind::FnPtr { .. }))
    });
    if !has_fn_ptr {
        return;
    }
    let adt_ty = table.peeled(ty);
    if !matches!(
        value::kind(table, adt_ty),
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
            ..
        })
    ) {
        return;
    }
    let mut ptr_fields = Vec::new();
    let mut fn_fields = Vec::new();
    for (idx, &f) in fields.iter().enumerate() {
        let Some(fty) = func.ty(f) else { continue };
        if let Some(z) = zst_raw_pointee(table, fty) {
            ptr_fields.push((idx as u32, z));
        } else if matches!(
            value::kind(table, table.peeled(fty)),
            Some(TypeKind::FnPtr { .. })
        ) {
            fn_fields.push((idx as u32, f));
        }
    }
    if ptr_fields.is_empty() || fn_fields.is_empty() {
        return;
    }
    let defs = def_ops.get_or_insert_with(|| build_def_ops(func));
    for (ptr_fidx, zst_pt) in ptr_fields {
        let mut matched_spec: Option<CandidateSpec> = None;
        let mut ambiguous = false;
        for &(fn_fidx, fn_val) in &fn_fields {
            if let Some(callee) =
                trace_transmuted_fn_input(func, table, interns, defs, fn_val, zst_pt)
            {
                let spec = CandidateSpec {
                    adt_ty,
                    variant,
                    ptr_fidx,
                    fn_fidx,
                    zst_pointee: zst_pt,
                    param_idx: callee.param_idx,
                };
                if matched_spec.is_some() {
                    ambiguous = true;
                    break;
                }
                matched_spec = Some(spec);
            }
        }
        let key = (adt_ty, variant, ptr_fidx);
        if ambiguous {
            out.entry(key)
                .and_modify(|d| d.merge(CandidateDiscovery::Conflict))
                .or_insert(CandidateDiscovery::Conflict);
        } else if let Some(spec) = matched_spec {
            let disc = CandidateDiscovery::Unique(spec);
            out.entry(key).and_modify(|d| d.merge(disc)).or_insert(disc);
        }
    }
}

#[derive(Default)]
struct Stage1FuncCaches {
    idx: Option<PtrUseIndex>,
    def_ops: Option<IndexVec<ValueId, Option<OpLoc>>>,
}

fn record_ref_zst_erasure(
    func: &Func,
    interns: &Interns,
    caches: &mut Stage1FuncCaches,
    peeled_ref_pt: TypeId,
    zst: TypeId,
    erased_res: Option<ValueId>,
    out: &mut Stage1Chunk,
) {
    let table = &interns.types;
    if let Some(res) = erased_res {
        let index = caches
            .idx
            .get_or_insert_with(|| PtrUseIndex::build(func, table, interns));
        let mut resolve_callee = |_key: AdtFieldKey, ptr_fidx: usize, fields: &[ValueId]| {
            resolve_unique_aggregate_fn_callee(
                func,
                interns,
                &mut caches.def_ops,
                ptr_fidx,
                fields,
                zst,
            )
        };
        if let Some(sinks) = collect_local_zst_adt_field_sinks(
            func,
            table,
            interns,
            index,
            res,
            zst,
            &mut resolve_callee,
        ) {
            if !sinks.is_empty() {
                out.erased_ref_deps.push((peeled_ref_pt, zst, sinks));
            }
            return;
        }
    }
    out.zst_to_ref_deps
        .entry(zst)
        .or_default()
        .insert(peeled_ref_pt);
}

struct Stage1FuncScanner<'a> {
    func: &'a Func,
    interns: &'a Interns,
    table: &'a TypeTable,
    caches: Stage1FuncCaches,
    unerase_sites: Vec<(TypeId, ValueId, TypeId)>,
    out: &'a mut Stage1Chunk,
}

impl Stage1FuncScanner<'_> {
    fn check_ref_to_raw_uses(&mut self, peeled_ref_pt: TypeId, res: ValueId, res_pt: TypeId) {
        let outcome = {
            let index = self
                .caches
                .idx
                .get_or_insert_with(|| PtrUseIndex::build(self.func, self.table, self.interns));
            analyze_ref_raw_uses(self.func, self.table, self.interns, index, res, res_pt)
        };
        match outcome {
            RefRawUseOutcome::SingleElementOrZst(zsts) => {
                for (z, erased_res) in zsts {
                    record_ref_zst_erasure(
                        self.func,
                        self.interns,
                        &mut self.caches,
                        peeled_ref_pt,
                        z,
                        erased_res,
                        self.out,
                    );
                }
            }
            RefRawUseOutcome::ArithmeticOrEscape => {
                self.out.ref_to_arith_raw_types.insert(peeled_ref_pt);
            }
        }
    }

    fn scan_raw_view(&mut self, root: Root, path: &[Proj], res: Option<ValueId>) {
        // Pass A: `&T -> *const/mut ...` raw views starting with `Proj::Deref`.
        if matches!(path.first(), Some(Proj::Deref)) {
            let ref_ty = match root {
                Root::Value(r) => self.func.ty(r),
                Root::Cell(c) => self.func.cells.get(c).map(|d| d.ty),
            };
            if let Some(TypeKind::Reference { pointee, .. }) =
                ref_ty.and_then(|ty| value::kind(self.table, self.table.peeled(ty)))
            {
                let peeled_ref_pt = self.table.peeled(*pointee);
                if !self.table.is_zst(peeled_ref_pt) {
                    let valid_res = res.and_then(|r| {
                        let raw_pt = self
                            .func
                            .ty(r)
                            .and_then(|ty| value::pointee_of(self.table, self.table.peeled(ty)))?;
                        (!self.table.crosses_transparent_union(raw_pt)
                            && is_thin_sized_pointee(self.table, raw_pt))
                        .then_some((r, self.table.peeled(raw_pt)))
                    });
                    if let Some((r, res_pt)) = valid_res {
                        self.check_ref_to_raw_uses(peeled_ref_pt, r, res_pt);
                    } else {
                        self.out.ref_to_arith_raw_types.insert(peeled_ref_pt);
                    }
                }
            }
        }
        // Pass B: deep projection through ZST raw pointer.
        if let Root::Value(r) = root {
            if path.len() > 1 {
                if let Some(z) = self
                    .func
                    .ty(r)
                    .and_then(|ty| zst_raw_pointee(self.table, ty))
                {
                    self.out.disqualified_zsts.insert(z);
                }
            }
        }
    }

    fn scan_cast(
        &mut self,
        kind: CastKind,
        v: ValueId,
        from: TypeId,
        to: TypeId,
        res: Option<ValueId>,
    ) {
        // Pass A: safe-reference conversions.
        if let Some(TypeKind::Reference {
            pointee: from_pt, ..
        }) = value::kind(self.table, self.table.peeled(from)).or_else(|| {
            self.func
                .ty(v)
                .and_then(|t| value::kind(self.table, self.table.peeled(t)))
        }) {
            let peeled_from_pt = self.table.peeled(*from_pt);
            if !self.table.is_zst(peeled_from_pt) {
                let peeled_to = self.table.peeled(to);
                if let Some(TypeKind::Reference { pointee: to_pt, .. }) =
                    value::kind(self.table, peeled_to)
                {
                    let peeled_to_pt = self.table.peeled(*to_pt);
                    if peeled_to_pt == peeled_from_pt
                        && matches!(kind, CastKind::Subtype | CastKind::PointerCoercion)
                    {
                        // Identity/lifetime ref cast.
                    } else if kind == CastKind::PointerCoercion
                        && matches!(
                            value::kind(self.table, peeled_to_pt),
                            Some(TypeKind::Slice(_))
                        )
                    {
                        // Array-to-slice unsizing.
                    } else if kind == CastKind::PointerCoercion
                        && matches!(
                            value::kind(self.table, peeled_to_pt),
                            Some(TypeKind::Dynamic { .. })
                        )
                    {
                        self.out
                            .ref_rev_edges
                            .entry(peeled_to_pt)
                            .or_default()
                            .insert(peeled_from_pt);
                    } else {
                        self.out.ref_to_arith_raw_types.insert(peeled_from_pt);
                    }
                } else if let Some(z) = zst_raw_pointee(self.table, peeled_to) {
                    record_ref_zst_erasure(
                        self.func,
                        self.interns,
                        &mut self.caches,
                        peeled_from_pt,
                        z,
                        res,
                        self.out,
                    );
                } else if let Some(TypeKind::RawPointer { pointee: to_pt, .. }) =
                    value::kind(self.table, peeled_to)
                {
                    if is_thin_sized_pointee(self.table, *to_pt)
                        && !self.table.crosses_transparent_union(*to_pt)
                        && self.table.peeled(*to_pt) == peeled_from_pt
                    {
                        if let Some(r) = res {
                            self.check_ref_to_raw_uses(peeled_from_pt, r, peeled_from_pt);
                        } else {
                            self.out.ref_to_arith_raw_types.insert(peeled_from_pt);
                        }
                    } else {
                        self.out.ref_to_arith_raw_types.insert(peeled_from_pt);
                    }
                } else {
                    self.out.ref_to_arith_raw_types.insert(peeled_from_pt);
                }
            }
        }

        // Pass B: fn-ptr transmute and ZST raw pointer casts.
        if kind == CastKind::Transmute {
            check_fn_ptr_transmute(self.table, self.interns, from, to, self.out);
        }
        if let Some(z) = zst_raw_pointee(self.table, from).or_else(|| {
            self.func
                .ty(v)
                .and_then(|ty| zst_raw_pointee(self.table, ty))
        }) {
            match kind {
                CastKind::Subtype => {}
                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute => {
                    let peeled_to = self.table.peeled(to);
                    if let Some(z2) = zst_raw_pointee(self.table, peeled_to) {
                        if z2 != z {
                            self.out.zst_rev_edges.entry(z2).or_default().insert(z);
                        }
                    } else if let Some(TypeKind::RawPointer { pointee: to_pt, .. }) =
                        value::kind(self.table, peeled_to)
                    {
                        self.out.candidate_zsts.insert(z);
                        if let Some(r) = res {
                            self.unerase_sites.push((z, r, *to_pt));
                        } else {
                            self.out.disqualified_zsts.insert(z);
                        }
                    } else {
                        self.out.disqualified_zsts.insert(z);
                    }
                }
                _ => {
                    self.out.disqualified_zsts.insert(z);
                }
            }
        }
    }

    fn scan_transmute_intrinsic(&mut self, arg: ValueId, res: Option<ValueId>) {
        // Pass A: `&T` transmute.
        if let Some(TypeKind::Reference {
            pointee: from_pt, ..
        }) = self
            .func
            .ty(arg)
            .and_then(|ty| value::kind(self.table, self.table.peeled(ty)))
        {
            let peeled_from_pt = self.table.peeled(*from_pt);
            if !self.table.is_zst(peeled_from_pt) {
                let res_and_ty = res.and_then(|r| self.func.ty(r).map(|ty| (r, ty)));
                if let Some((r, res_ty)) = res_and_ty {
                    if let Some(z) = zst_raw_pointee(self.table, res_ty) {
                        record_ref_zst_erasure(
                            self.func,
                            self.interns,
                            &mut self.caches,
                            peeled_from_pt,
                            z,
                            Some(r),
                            self.out,
                        );
                    } else if let Some(TypeKind::RawPointer { pointee: to_pt, .. }) =
                        value::kind(self.table, self.table.peeled(res_ty))
                    {
                        if is_thin_sized_pointee(self.table, *to_pt)
                            && !self.table.crosses_transparent_union(*to_pt)
                            && self.table.peeled(*to_pt) == peeled_from_pt
                        {
                            self.check_ref_to_raw_uses(peeled_from_pt, r, peeled_from_pt);
                        } else {
                            self.out.ref_to_arith_raw_types.insert(peeled_from_pt);
                        }
                    } else {
                        self.out.ref_to_arith_raw_types.insert(peeled_from_pt);
                    }
                } else {
                    self.out.ref_to_arith_raw_types.insert(peeled_from_pt);
                }
            }
        }

        // Pass B: fn-ptr transmute and ZST raw pointer transmute.
        if let (Some(from_ty), Some(r)) = (self.func.ty(arg), res) {
            if let Some(to_ty) = self.func.ty(r) {
                check_fn_ptr_transmute(self.table, self.interns, from_ty, to_ty, self.out);
                if let Some(z) = zst_raw_pointee(self.table, from_ty) {
                    if let Some(z2) = zst_raw_pointee(self.table, to_ty) {
                        if z2 != z {
                            self.out.zst_rev_edges.entry(z2).or_default().insert(z);
                        }
                    } else if let Some(TypeKind::RawPointer { pointee: to_pt, .. }) =
                        value::kind(self.table, self.table.peeled(to_ty))
                    {
                        self.out.candidate_zsts.insert(z);
                        self.unerase_sites.push((z, r, *to_pt));
                    } else {
                        self.out.disqualified_zsts.insert(z);
                    }
                }
            } else if let Some(z) = zst_raw_pointee(self.table, from_ty) {
                self.out.disqualified_zsts.insert(z);
            }
        }
    }

    fn scan_op(&mut self, op: &Op) {
        collect_erased_cast_target_op(self.table, self.func, op, &mut self.out.erased_cast_targets);
        match &op.kind {
            OpKind::Binary {
                op:
                    bin_op @ (BinaryOp::Offset
                    | BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::Cmp),
                l,
                r,
                ty,
            } => {
                let maybe_ptr = *bin_op == BinaryOp::Offset
                    || self.table.get(*ty).is_some_and(|d| {
                        d.js.pointer_form().is_some()
                            || matches!(
                                d.kind,
                                TypeKind::RawPointer { .. }
                                    | TypeKind::Adt { .. }
                                    | TypeKind::Tuple(_)
                                    | TypeKind::Closure { .. }
                                    | TypeKind::CoroutineClosure { .. }
                            )
                    });
                if maybe_ptr {
                    for cand_ty in [Some(*ty), self.func.ty(*l), self.func.ty(*r)]
                        .into_iter()
                        .flatten()
                    {
                        if let Some(z) = zst_raw_pointee(self.table, cand_ty) {
                            self.out.disqualified_zsts.insert(z);
                        }
                    }
                }
            }
            OpKind::SliceView { ptr, .. } => {
                if let Some(z) = self
                    .func
                    .ty(*ptr)
                    .and_then(|ty| zst_raw_pointee(self.table, ty))
                {
                    self.out.disqualified_zsts.insert(z);
                }
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => {
                if matches!(
                    value::kind(self.table, self.table.peeled(*ty)),
                    Some(TypeKind::RawPointer { .. })
                ) {
                    for &f in fields {
                        if let Some(z) =
                            self.func.ty(f).and_then(|t| zst_raw_pointee(self.table, t))
                        {
                            self.out.candidate_zsts.insert(z);
                            self.out.disqualified_zsts.insert(z);
                        }
                    }
                } else if active_field.is_none() {
                    discover_adt_candidates_in_aggregate(
                        self.func,
                        self.interns,
                        &mut self.caches.def_ops,
                        *ty,
                        *variant,
                        fields,
                        &mut self.out.adt_candidates,
                    );
                }
            }
            OpKind::RawView { root, path, .. } => self.scan_raw_view(*root, path, op.result),
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                ..
            } if path.len() > 1 => {
                if let Some(z) = self
                    .func
                    .ty(*r)
                    .and_then(|ty| zst_raw_pointee(self.table, ty))
                {
                    self.out.disqualified_zsts.insert(z);
                }
            }
            OpKind::Cast { kind, v, from, to } => self.scan_cast(*kind, *v, *from, *to, op.result),
            OpKind::Intrinsic { name, args, .. } => {
                let name_s = self.interns.str(*name);
                if matches!(name_s, Some("transmute" | "transmute_unchecked")) && args.len() == 1 {
                    self.scan_transmute_intrinsic(args[0], op.result);
                    return;
                }
                let is_aggregate_raw = name_s == Some("aggregate_raw_ptr");
                for &arg in args {
                    if let Some(z) = self
                        .func
                        .ty(arg)
                        .and_then(|ty| zst_raw_pointee(self.table, ty))
                    {
                        if is_aggregate_raw {
                            self.out.candidate_zsts.insert(z);
                        }
                        self.out.disqualified_zsts.insert(z);
                    }
                }
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } => {
                if let Some(z) = self
                    .func
                    .ty(*v)
                    .and_then(|ty| zst_raw_pointee(self.table, ty))
                {
                    self.out.disqualified_zsts.insert(z);
                }
            }
            OpKind::Host { .. } => {
                op.kind.for_each_use(|u| {
                    if let Some(z) = self
                        .func
                        .ty(u)
                        .and_then(|ty| zst_raw_pointee(self.table, ty))
                    {
                        self.out.disqualified_zsts.insert(z);
                    }
                });
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } if semantic.is_host() || matches!(callee, RCallee::Runtime { .. }) => {
                for &arg in args {
                    if let Some(z) = self
                        .func
                        .ty(arg)
                        .and_then(|ty| zst_raw_pointee(self.table, ty))
                    {
                        self.out.disqualified_zsts.insert(z);
                    }
                }
            }
            _ => {}
        }
    }

    fn run(mut self) {
        for block in &self.func.blocks {
            for op in block.all_ops() {
                self.scan_op(op);
            }
        }
        if !self.unerase_sites.is_empty() {
            let index = self
                .caches
                .idx
                .get_or_insert_with(|| PtrUseIndex::build(self.func, self.table, self.interns));
            for (z, res, to_pt) in self.unerase_sites {
                if self.out.disqualified_zsts.contains(&z) {
                    continue;
                }
                analyze_unerased_ptr_uses(
                    self.func,
                    self.interns,
                    index,
                    (z, res, to_pt),
                    self.out,
                );
            }
        }
    }
}

pub(in super::super) fn scan_stage1_chunk(chunk_funcs: &[(&Func, &Interns)]) -> Stage1Chunk {
    let mut out = Stage1Chunk::default();
    for &(func, interns) in chunk_funcs {
        Stage1FuncScanner {
            func,
            interns,
            table: &interns.types,
            caches: Stage1FuncCaches::default(),
            unerase_sites: Vec::new(),
            out: &mut out,
        }
        .run();
    }
    out
}
