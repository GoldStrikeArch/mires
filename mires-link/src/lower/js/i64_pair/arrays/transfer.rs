//! Transfer validation, storage selection, flat-pack zero-copy move checks, and entry points
//! for `[u64; N]` / `[i64; N]` pair-array scalarization.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use mires_jir_ssa::repr::{Carrier, CellId, Func, Op, OpKind, RBlockId, RTerm, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{CastKind, DropGlue};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};

use crate::lower::plan::Plan;
use crate::plan::flat_i64_array::FlatI64ArrayPlan;

use super::super::analyze::FuncUseIndex;
use super::flat_refs::collect_flat_i64_refs;
use super::worklist::analyze_one_pair_array;
use super::{
    flat_ref_ptr_info, is_const_pair_array_tree, op_is_mem_write_free, pair_array_ty_info,
    DirectTransferSink, FlatRefBacking, FlatRefInfo, PairArrayAnalysis, PairArrayAnalyzeCx,
    PairArrayCandidate, PairArrayElemIndex, PairArrayElemPtr, PairArrayInfo, PairArrayRoot,
    PairArrayStorage, MAX_SCALAR_ARRAY_LEN,
};

/// Returns `true` iff no write in `write_sites` can execute strictly between `(load_bi, load_oi)`
/// and `(dst_bi, dst_oi)` (and `load_bi` dominates `dst_bi` when they differ).
fn write_free_between(
    func: &Func,
    preds_cache: &mut Option<Vec<Vec<RBlockId>>>,
    write_sites: &[(RBlockId, usize)],
    (load_bi, load_oi): (RBlockId, usize),
    (dst_bi, dst_oi): (RBlockId, usize),
) -> bool {
    if load_bi == dst_bi {
        if load_oi > dst_oi {
            return false;
        }
        return !write_sites
            .iter()
            .any(|&(wb, wo)| wb == load_bi && wo > load_oi && wo < dst_oi);
    }
    if write_sites
        .iter()
        .any(|&(wb, wo)| (wb == load_bi && wo > load_oi) || (wb == dst_bi && wo < dst_oi))
    {
        return false;
    }
    let preds = preds_cache.get_or_insert_with(|| {
        let mut out = vec![Vec::new(); func.blocks.len()];
        for (bi, block) in func.blocks.iter_enumerated() {
            for (target, _) in block.term.edges() {
                if let Some(slot) = out.get_mut(target.0 as usize) {
                    if !slot.contains(&bi) {
                        slot.push(bi);
                    }
                }
            }
        }
        out
    });
    let mut visited = BTreeSet::new();
    let mut stack: Vec<RBlockId> = preds[dst_bi.0 as usize].clone();
    while let Some(b) = stack.pop() {
        if b == load_bi {
            continue;
        }
        if b.0 == 0 {
            return false;
        }
        if !visited.insert(b) {
            continue;
        }
        if b == dst_bi {
            if write_sites.iter().any(|&(wb, _)| wb == dst_bi) {
                return false;
            }
        } else if write_sites.iter().any(|&(wb, _)| wb == b) {
            return false;
        }
        for &p in &preds[b.0 as usize] {
            stack.push(p);
        }
    }
    true
}

/// Validates all outgoing whole-array reads and direct stores of `src_cand` against the currently
/// surviving `candidates`, returning `(intermediates, flat_packs)` on success.
fn validate_candidate_transfers(
    cx: &PairArrayAnalyzeCx<'_>,
    preds_cache: &mut Option<Vec<Vec<RBlockId>>>,
    candidates: &BTreeMap<PairArrayRoot, PairArrayCandidate>,
    whole_ptr_to_root: &BTreeMap<ValueId, PairArrayRoot>,
    src_cand: &PairArrayCandidate,
) -> Option<(BTreeSet<ValueId>, BTreeSet<ValueId>)> {
    for &(_bi, _oi, sink) in &src_cand.direct_sinks {
        let dst_len = match sink {
            DirectTransferSink::Cell(c) => candidates.get(&PairArrayRoot::Cell(c))?.len,
            DirectTransferSink::WholePtr(p) => {
                if let Some(&dst_root) = whole_ptr_to_root.get(&p) {
                    candidates.get(&dst_root)?.len
                } else {
                    flat_ref_ptr_info(cx.flat_i64_array, cx.table, cx.func.values[p].ty)?.len
                }
            }
        };
        if dst_len != src_cand.len {
            return None;
        }
    }
    let mut intermediates = BTreeSet::new();
    let mut flat_packs = BTreeSet::new();
    for &(load_bi, load_oi, read_v) in &src_cand.whole_reads {
        let mut queue = vec![read_v];
        let mut seen = BTreeSet::new();
        seen.insert(read_v);
        while let Some(tv) = queue.pop() {
            if let Some(dst_cand) = candidates.get(&PairArrayRoot::Value(tv)) {
                if dst_cand.len != src_cand.len {
                    return None;
                }
                let (def_bi, def_oi) = cx.defs.get(tv).copied().flatten()?;
                if !write_free_between(
                    cx.func,
                    preds_cache,
                    &src_cand.write_sites,
                    (load_bi, load_oi),
                    (RBlockId(def_bi), def_oi as usize),
                ) {
                    return None;
                }
                continue;
            }
            let mut next_children = Vec::new();
            let mut intermediate_ok = !cx.uses.term_used[tv.0 as usize];
            if intermediate_ok {
                for &(use_bi, use_oi) in &cx.uses.val_uses[tv.0 as usize] {
                    let Some(op) = cx.func.blocks[use_bi].op(use_oi) else {
                        intermediate_ok = false;
                        break;
                    };
                    match &op.kind {
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } if *r == tv && path.is_empty() => {}
                        OpKind::CellStore { cell, v } if *v == tv => {
                            let ok = candidates
                                .get(&PairArrayRoot::Cell(*cell))
                                .is_some_and(|dst| dst.len == src_cand.len)
                                && write_free_between(
                                    cx.func,
                                    preds_cache,
                                    &src_cand.write_sites,
                                    (load_bi, load_oi),
                                    (use_bi, use_oi),
                                );
                            if !ok {
                                intermediate_ok = false;
                                break;
                            }
                        }
                        OpKind::StoreThrough { ptr, v } if *v == tv && *ptr != tv => {
                            let dst_len = if let Some(&dst_root) = whole_ptr_to_root.get(ptr) {
                                candidates.get(&dst_root).map(|c| c.len)
                            } else {
                                flat_ref_ptr_info(
                                    cx.flat_i64_array,
                                    cx.table,
                                    cx.func.values[*ptr].ty,
                                )
                                .map(|i| i.len)
                            };
                            let ok = dst_len == Some(src_cand.len)
                                && write_free_between(
                                    cx.func,
                                    preds_cache,
                                    &src_cand.write_sites,
                                    (load_bi, load_oi),
                                    (use_bi, use_oi),
                                );
                            if !ok {
                                intermediate_ok = false;
                                break;
                            }
                        }
                        OpKind::Copy(src) | OpKind::Move(src) if *src == tv => {
                            let ok = op.result.is_some_and(|res| {
                                pair_array_ty_info(cx.table, cx.func.values[res].ty)
                                    .is_some_and(|(_, res_len, _)| res_len == src_cand.len)
                                    && {
                                        next_children.push(res);
                                        true
                                    }
                            });
                            if !ok {
                                intermediate_ok = false;
                                break;
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: src,
                            to,
                            ..
                        } if *src == tv => {
                            let ok = op.result.is_some_and(|res| {
                                pair_array_ty_info(cx.table, *to)
                                    .is_some_and(|(_, to_len, _)| to_len == src_cand.len)
                                    && {
                                        next_children.push(res);
                                        true
                                    }
                            });
                            if !ok {
                                intermediate_ok = false;
                                break;
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.as_slice() == [tv]
                                && matches!(
                                    cx.interns.str(*name),
                                    Some("transmute" | "transmute_unchecked")
                                ) =>
                        {
                            let ok = op.result.is_some_and(|res| {
                                pair_array_ty_info(cx.table, cx.func.values[res].ty)
                                    .is_some_and(|(_, res_len, _)| res_len == src_cand.len)
                                    && {
                                        next_children.push(res);
                                        true
                                    }
                            });
                            if !ok {
                                intermediate_ok = false;
                                break;
                            }
                        }
                        _ => {
                            intermediate_ok = false;
                            break;
                        }
                    }
                }
            }
            if intermediate_ok {
                intermediates.insert(tv);
                for res in next_children {
                    if seen.insert(res) {
                        queue.push(res);
                    }
                }
                continue;
            }
            // Escaping transfer value whose type is committed in `FlatI64ArrayPlan`: materialize
            // directly into `new Int32Array(2 * N)` with zero BigInt marshaling!
            let flat_info = cx
                .flat_i64_array
                .and_then(|fp| fp.info(cx.table, cx.func.values[tv].ty))?;
            if flat_info.len != src_cand.len {
                return None;
            }
            let (def_bi, def_oi) = cx.defs.get(tv).copied().flatten()?;
            if !write_free_between(
                cx.func,
                preds_cache,
                &src_cand.write_sites,
                (load_bi, load_oi),
                (RBlockId(def_bi), def_oi as usize),
            ) {
                return None;
            }
            flat_packs.insert(tv);
        }
    }
    Some((intermediates, flat_packs))
}

enum PairBaseKind<'a> {
    ScalarSlots(&'a BTreeSet<usize>),
    TypedArrays,
    InterleavedTypedArray,
}

fn alloc_unique_pair_base(
    preferred: &str,
    reserved: &mut HashSet<String>,
    kind: PairBaseKind<'_>,
) -> String {
    let collides = |base: &str, reserved: &HashSet<String>| match kind {
        PairBaseKind::ScalarSlots(ks) => ks.iter().any(|k| {
            reserved.contains(&format!("{base}${k}$lo"))
                || reserved.contains(&format!("{base}${k}$hi"))
        }),
        PairBaseKind::TypedArrays => {
            reserved.contains(&format!("{base}$lo")) || reserved.contains(&format!("{base}$hi"))
        }
        PairBaseKind::InterleavedTypedArray => reserved.contains(&format!("{base}$i32")),
    };
    let mut base = preferred.to_owned();
    let mut suffix = 0u32;
    while collides(&base, reserved) {
        suffix += 1;
        base = format!("{preferred}$pa{suffix}");
    }
    match kind {
        PairBaseKind::ScalarSlots(ks) => {
            for k in ks {
                reserved.insert(format!("{base}${k}$lo"));
                reserved.insert(format!("{base}${k}$hi"));
            }
        }
        PairBaseKind::TypedArrays => {
            reserved.insert(format!("{base}$lo"));
            reserved.insert(format!("{base}$hi"));
        }
        PairBaseKind::InterleavedTypedArray => {
            reserved.insert(format!("{base}$i32"));
        }
    }
    base
}

pub(in super::super) fn analyze_pair_arrays(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &FuncUseIndex,
) -> PairArrayAnalysis {
    analyze_pair_arrays_with_flat(func, plan, table, interns, defs, uses, None)
}

pub(in super::super) fn analyze_pair_arrays_with_flat(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &FuncUseIndex,
    flat_i64_array: Option<&FlatI64ArrayPlan>,
) -> PairArrayAnalysis {
    let flat_i64_array = flat_i64_array.filter(|fp| !fp.is_empty());
    let mut out = PairArrayAnalysis::default();

    let mut candidate_roots: Vec<(PairArrayRoot, usize, TypeId)> = Vec::new();
    for (ci, cell_def) in func.cells.iter().enumerate() {
        let cell = CellId(ci as u32);
        if cell_def.boxed || !plan.cell_names.contains_key(&cell) {
            continue;
        }
        if let Some((_, len, elem_ty)) = pair_array_ty_info(table, cell_def.ty) {
            candidate_roots.push((PairArrayRoot::Cell(cell), len, elem_ty));
        }
    }
    let param_set: BTreeSet<ValueId> = func.params().iter().copied().collect();
    for (vi, vdef) in func.values.iter().enumerate() {
        let v = ValueId(vi as u32);
        if param_set.contains(&v)
            || vdef.carrier != Carrier::Baseline
            || defs.get(v).copied().flatten().is_none()
        {
            continue;
        }
        if let Some((bi, oi)) = defs[v] {
            if let Some(Op {
                kind: OpKind::Move(src),
                ..
            }) = func.blocks[RBlockId(bi)].op(oi as usize)
            {
                if let Some((sbi, soi)) = defs.get(*src).copied().flatten() {
                    let src_is_read = matches!(
                        func.blocks[RBlockId(sbi)].op(soi as usize).map(|o| &o.kind),
                        Some(
                            OpKind::CellLoad(_)
                                | OpKind::Deref(_)
                                | OpKind::Cast {
                                    kind: CastKind::Transmute,
                                    ..
                                }
                                | OpKind::Intrinsic { .. }
                        )
                    );
                    if !src_is_read && pair_array_ty_info(table, func.values[*src].ty).is_some() {
                        continue;
                    }
                }
            }
        }
        if let Some((_, len, elem_ty)) = pair_array_ty_info(table, vdef.ty) {
            candidate_roots.push((PairArrayRoot::Value(v), len, elem_ty));
        }
    }

    let acx = PairArrayAnalyzeCx {
        func,
        plan,
        table,
        interns,
        defs,
        uses,
        flat_i64_array,
    };

    if !candidate_roots.is_empty() {
        let mut reserved: HashSet<String> = plan.globals.iter().cloned().collect();
        reserved.extend(plan.names.values().cloned());
        reserved.extend(plan.cell_names.values().cloned());
        reserved.extend(plan.copy_temps.iter().cloned());
        if let Some(invoke) = &plan.invoke {
            reserved.extend(invoke.all_names().map(str::to_owned));
        }

        // Pass 1: independently analyze every candidate root.
        let mut candidates: BTreeMap<PairArrayRoot, PairArrayCandidate> = BTreeMap::new();
        for (root, len, elem_ty) in candidate_roots {
            if let Some(cand) = analyze_one_pair_array(&acx, root, len, elem_ty) {
                candidates.insert(root, cand);
            }
        }
        // Drop `PairArrayRoot::Value` candidates already absorbed as `Move` aliases of another
        // surviving `PairArrayRoot::Value`.
        let absorbed_vals: BTreeSet<ValueId> = candidates
            .iter()
            .flat_map(|(&root, cand)| {
                cand.whole_vals
                    .iter()
                    .copied()
                    .filter(move |&w| root != PairArrayRoot::Value(w))
            })
            .collect();
        for v in absorbed_vals {
            candidates.remove(&PairArrayRoot::Value(v));
        }

        // Pass 2: greatest fixpoint validating whole-array transfers strictly between surviving
        // roots (and whole-program `FlatI64ArrayPlan` sinks / escaping `Int32Array(2 * N)` packs).
        let mut preds_cache: Option<Vec<Vec<RBlockId>>> = None;
        let mut verified_transfers: BTreeMap<
            PairArrayRoot,
            (BTreeSet<ValueId>, BTreeSet<ValueId>),
        > = BTreeMap::new();
        loop {
            let mut whole_ptr_to_root: BTreeMap<ValueId, PairArrayRoot> = BTreeMap::new();
            for (&root, cand) in &candidates {
                for &p in &cand.whole_ptrs {
                    whole_ptr_to_root.insert(p, root);
                }
            }
            verified_transfers.clear();
            let mut to_remove: Vec<PairArrayRoot> = Vec::new();
            for (&root, cand) in &candidates {
                match validate_candidate_transfers(
                    &acx,
                    &mut preds_cache,
                    &candidates,
                    &whole_ptr_to_root,
                    cand,
                ) {
                    Some(verified) => {
                        verified_transfers.insert(root, verified);
                    }
                    None => {
                        to_remove.push(root);
                    }
                }
            }
            if to_remove.is_empty() {
                break;
            }
            for root in to_remove {
                candidates.remove(&root);
            }
        }

        // Record verified transfers first so virtual-init adoption skips them.
        for (root, (intermediates, flat_packs)) in &verified_transfers {
            for &tv in intermediates {
                out.pair_array_transfers.insert(tv, *root);
            }
            for &pv in flat_packs {
                out.flat_pack_transfers.insert(pv, *root);
            }
        }
        let surviving_whole_ptrs: BTreeSet<ValueId> = candidates
            .values()
            .flat_map(|cand| cand.whole_ptrs.iter().copied())
            .collect();
        let roots_with_other_transfers =
            collect_roots_with_other_transfers(&acx, &candidates, &verified_transfers);

        // Pass 3: finalize storage, element pointers, aliases, and virtual initializers.
        finalize_pair_array_candidates(
            &acx,
            candidates,
            &verified_transfers,
            &surviving_whole_ptrs,
            &mut reserved,
            &mut out,
        );
        compute_flat_pack_move_ok(&acx, &roots_with_other_transfers, &mut out);
    }

    // Pass 4: register whole-program `FlatI64ArrayPlan` interleaved `Int32Array(2 * N)` roots,
    // element pointers, whole-array `Deref`/`StoreThrough` operations, and read-only coerced slices.
    if let Some(flat_plan) = flat_i64_array {
        collect_flat_i64_refs(&acx, flat_plan, &mut out);
    }
    out
}

fn finalize_pair_array_candidates(
    cx: &PairArrayAnalyzeCx<'_>,
    candidates: BTreeMap<PairArrayRoot, PairArrayCandidate>,
    verified_transfers: &BTreeMap<PairArrayRoot, (BTreeSet<ValueId>, BTreeSet<ValueId>)>,
    surviving_whole_ptrs: &BTreeSet<ValueId>,
    reserved: &mut HashSet<String>,
    out: &mut PairArrayAnalysis,
) {
    for (root, mut cand) in candidates {
        let has_outgoing_transfer = !cand.whole_reads.is_empty() || !cand.direct_sinks.is_empty();
        if has_outgoing_transfer && !cand.has_dynamic_index && cand.len <= MAX_SCALAR_ARRAY_LEN {
            for k in 0..cand.len {
                cand.const_slots.insert(k);
            }
        }
        let len = cand.len;
        let elem_ty = cand.elem_ty;
        let root_ty = match root {
            PairArrayRoot::Cell(c) => cx.func.cells[c].ty,
            PairArrayRoot::Value(v) | PairArrayRoot::FlatRef(v) => cx.func.values[v].ty,
        };
        let src_is_flat_i64 = cx
            .flat_i64_array
            .is_some_and(|fp| fp.contains(cx.table, root_ty));
        let preferred = match root {
            PairArrayRoot::Cell(c) => cx
                .plan
                .cell_names
                .get(&c)
                .cloned()
                .unwrap_or_else(|| format!("$pc{}", c.0)),
            PairArrayRoot::Value(v) | PairArrayRoot::FlatRef(v) => cx
                .plan
                .names
                .get(&v)
                .cloned()
                .unwrap_or_else(|| format!("$pa{}", v.0)),
        };
        let has_flat_pack = verified_transfers
            .get(&root)
            .is_some_and(|(_, flat_packs)| !flat_packs.is_empty());
        let storage = if !cand.has_dynamic_index && len <= MAX_SCALAR_ARRAY_LEN {
            let base = alloc_unique_pair_base(
                &preferred,
                reserved,
                PairBaseKind::ScalarSlots(&cand.const_slots),
            );
            let slots = cand
                .const_slots
                .iter()
                .map(|&k| (k, (format!("{base}${k}$lo"), format!("{base}${k}$hi"))))
                .collect();
            PairArrayStorage::ScalarSlots { slots }
        } else if has_flat_pack {
            let base =
                alloc_unique_pair_base(&preferred, reserved, PairBaseKind::InterleavedTypedArray);
            PairArrayStorage::InterleavedTypedArray {
                arr: format!("{base}$i32"),
            }
        } else {
            let base = alloc_unique_pair_base(&preferred, reserved, PairBaseKind::TypedArrays);
            PairArrayStorage::TypedArrays {
                lo_arr: format!("{base}$lo"),
                hi_arr: format!("{base}$hi"),
            }
        };

        // Adopt single-use `Deref(flat_ptr)` reads as zero-slice `FlatRef` transfers, and adopt
        // single-use pure array initializers consumed only by a whole-array store to `root`.
        adopt_pair_array_store_sources(cx, &cand, surviving_whole_ptrs, out);

        for w in cand.whole_vals {
            if root != PairArrayRoot::Value(w) {
                out.whole_val_aliases.insert(w, root);
            }
        }
        for p in cand.whole_ptrs {
            out.whole_ptrs.insert(p, root);
        }
        out.dead_wrappers.extend(cand.dead_wrappers);
        for (ep, index) in cand.resolved_elem_ptrs {
            out.elem_ptrs.insert(ep, PairArrayElemPtr { root, index });
        }
        for (ep, init) in cand.dyn_ptr_inits {
            out.dyn_ptr_inits.insert(ep, init);
        }
        out.arrays.insert(
            root,
            PairArrayInfo {
                len: cand.len,
                elem_ty,
                storage,
                skip_alloc_init: cand.skip_alloc_init,
                src_is_flat_i64,
            },
        );
    }
}

fn collect_roots_with_other_transfers(
    cx: &PairArrayAnalyzeCx<'_>,
    candidates: &BTreeMap<PairArrayRoot, PairArrayCandidate>,
    verified_transfers: &BTreeMap<PairArrayRoot, (BTreeSet<ValueId>, BTreeSet<ValueId>)>,
) -> BTreeSet<PairArrayRoot> {
    let mut blocked = BTreeSet::new();
    for (&root, (intermediates, flat_packs)) in verified_transfers {
        if flat_packs.is_empty() {
            continue;
        }
        let Some(cand) = candidates.get(&root) else {
            blocked.insert(root);
            continue;
        };
        let mut has_other = flat_packs.len() != 1
            || !cand.direct_sinks.is_empty()
            || cand
                .whole_reads
                .iter()
                .any(|&(_, _, rv)| candidates.contains_key(&PairArrayRoot::Value(rv)));
        if !has_other {
            'outer: for &tv in intermediates {
                if cx.uses.term_used[tv.0 as usize] {
                    has_other = true;
                    break;
                }
                for &(use_bi, use_oi) in &cx.uses.val_uses[tv.0 as usize] {
                    let Some(op) = cx.func.blocks[use_bi].op(use_oi) else {
                        has_other = true;
                        break 'outer;
                    };
                    let allowed_chain_op = match &op.kind {
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => true,
                        OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Cast {
                            kind: CastKind::Transmute,
                            ..
                        } => op
                            .result
                            .is_some_and(|r| !candidates.contains_key(&PairArrayRoot::Value(r))),
                        OpKind::Intrinsic { name, .. }
                            if matches!(
                                cx.interns.str(*name),
                                Some("transmute" | "transmute_unchecked")
                            ) =>
                        {
                            op.result
                                .is_some_and(|r| !candidates.contains_key(&PairArrayRoot::Value(r)))
                        }
                        _ => false,
                    };
                    if !allowed_chain_op {
                        has_other = true;
                        break 'outer;
                    }
                }
            }
        }
        if has_other {
            blocked.insert(root);
        }
    }
    blocked
}

struct FlatPackMoveQuery {
    root: PairArrayRoot,
    skip_alloc_init: bool,
    pv: ValueId,
    def_bi: RBlockId,
    def_oi: usize,
    pv_consumed_oi: Option<usize>,
}

fn compute_flat_pack_move_ok(
    cx: &PairArrayAnalyzeCx<'_>,
    roots_with_other_transfers: &BTreeSet<PairArrayRoot>,
    out: &mut PairArrayAnalysis,
) {
    let candidates: Vec<(ValueId, PairArrayRoot)> = out
        .flat_pack_transfers
        .iter()
        .map(|(&pv, &root)| (pv, root))
        .collect();
    for (pv, root) in candidates {
        let Some(info) = out.arrays.get(&root) else {
            continue;
        };
        if !matches!(info.storage, PairArrayStorage::InterleavedTypedArray { .. })
            || roots_with_other_transfers.contains(&root)
        {
            continue;
        }
        let Some((def_bi_u32, def_oi_u32)) = cx.defs.get(pv).copied().flatten() else {
            continue;
        };
        let def_bi = RBlockId(def_bi_u32);
        let def_oi = def_oi_u32 as usize;
        if cx.func.blocks.get(def_bi).is_none() {
            continue;
        }
        let pv_consumed_oi = if cx.plan.inline.contains(&pv) {
            let Some(c_oi) = resolve_inline_consumed_oi(cx, out, def_bi, def_oi, pv) else {
                continue;
            };
            Some(c_oi)
        } else {
            None
        };
        let root_vals = collect_move_root_vals(cx, out, root, pv);
        let query = FlatPackMoveQuery {
            root,
            skip_alloc_init: info.skip_alloc_init,
            pv,
            def_bi,
            def_oi,
            pv_consumed_oi,
        };
        if is_flat_pack_move_safe(cx, out, &query, &root_vals) {
            out.flat_pack_move_ok.insert(pv);
        }
    }
}

fn resolve_inline_consumed_oi(
    cx: &PairArrayAnalyzeCx<'_>,
    out: &PairArrayAnalysis,
    def_bi: RBlockId,
    def_oi: usize,
    pv: ValueId,
) -> Option<usize> {
    let def_block = cx.func.blocks.get(def_bi)?;
    let mut cur = pv;
    let mut cur_oi = def_oi;
    let mut seen = BTreeSet::new();
    seen.insert(cur);
    loop {
        if cx.uses.term_used[cur.0 as usize] {
            if !cx.uses.val_uses[cur.0 as usize].is_empty() {
                return None;
            }
            let mut in_def_term = false;
            def_block.term.for_each_use(|u| {
                if u == cur {
                    in_def_term = true;
                }
            });
            return in_def_term.then_some(def_block.op_count());
        }
        let [(use_bi, use_oi)] = cx.uses.val_uses[cur.0 as usize].as_slice() else {
            return None;
        };
        if *use_bi != def_bi || *use_oi <= cur_oi {
            return None;
        }
        let use_op = def_block.op(*use_oi)?;
        if let Some(next_res) = use_op.result {
            if cx.plan.inline.contains(&next_res) || out.virtual_inits.contains(&next_res) {
                if !seen.insert(next_res) {
                    return None;
                }
                cur = next_res;
                cur_oi = *use_oi;
                continue;
            }
        }
        return Some(*use_oi);
    }
}

fn collect_move_root_vals(
    cx: &PairArrayAnalyzeCx<'_>,
    out: &PairArrayAnalysis,
    root: PairArrayRoot,
    pv: ValueId,
) -> BTreeSet<ValueId> {
    let mut vals = BTreeSet::new();
    if let PairArrayRoot::Value(v) = root {
        if v != pv {
            vals.insert(v);
        }
    }
    for (&w, &r) in &out.whole_val_aliases {
        if r == root && w != pv {
            vals.insert(w);
        }
    }
    for (&p, &r) in &out.whole_ptrs {
        if r == root && p != pv {
            vals.insert(p);
        }
    }
    for (&ep, ep_info) in &out.elem_ptrs {
        if ep_info.root == root && ep != pv {
            vals.insert(ep);
        }
    }
    for (&tv, &r) in &out.pair_array_transfers {
        if r == root && tv != pv {
            vals.insert(tv);
        }
    }
    for (&pv2, &r) in &out.flat_pack_transfers {
        if r == root && pv2 != pv {
            vals.insert(pv2);
        }
    }
    // Include transitive `plan.inline` expressions reading `root` (e.g. lazy inlined `Deref(ep)`),
    // excluding `pv` itself so consumers of the moved array do not count as reads of `root`.
    let mut wl: Vec<ValueId> = vals.iter().copied().collect();
    if let PairArrayRoot::Cell(cell) = root {
        for &(bi, oi) in &cx.uses.cell_ops[cell.0 as usize] {
            if let Some(res) = cx.func.blocks[bi].op(oi).and_then(|o| o.result) {
                if res != pv && cx.plan.inline.contains(&res) && vals.insert(res) {
                    wl.push(res);
                }
            }
        }
    }
    while let Some(v) = wl.pop() {
        for &(ubi, uoi) in &cx.uses.val_uses[v.0 as usize] {
            if let Some(res) = cx.func.blocks[ubi].op(uoi).and_then(|o| o.result) {
                if res != pv && cx.plan.inline.contains(&res) && vals.insert(res) {
                    wl.push(res);
                }
            }
        }
    }
    vals
}

fn is_noop_for_move_check(cx: &PairArrayAnalyzeCx<'_>, out: &PairArrayAnalysis, op: &Op) -> bool {
    match &op.kind {
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => true,
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 1
                && cx.interns.str(*name) == Some("forget")
                && out.dead_wrappers.contains(&args[0]) =>
        {
            true
        }
        _ => false,
    }
}

fn op_mentions_cell(kind: &OpKind, target: CellId) -> bool {
    matches!(
        kind,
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
            } if *c == target
    )
}

fn op_uses_any(kind: &OpKind, vals: &BTreeSet<ValueId>) -> bool {
    let mut hit = false;
    kind.for_each_use(|u| {
        if vals.contains(&u) {
            hit = true;
        }
    });
    hit
}

fn term_uses_any(term: &RTerm, vals: &BTreeSet<ValueId>) -> bool {
    let mut hit = false;
    term.for_each_use(|u| {
        if vals.contains(&u) {
            hit = true;
        }
    });
    hit
}

fn store_source_touches_root(
    cx: &PairArrayAnalyzeCx<'_>,
    out: &PairArrayAnalysis,
    src_v: ValueId,
    root: PairArrayRoot,
    root_vals: &BTreeSet<ValueId>,
) -> bool {
    let mut stack = vec![src_v];
    let mut seen = BTreeSet::new();
    seen.insert(src_v);
    while let Some(v) = stack.pop() {
        if root_vals.contains(&v) {
            return true;
        }
        if !out.virtual_inits.contains(&v) && !cx.plan.inline.contains(&v) {
            continue;
        }
        let Some((bi, oi)) = cx.defs.get(v).copied().flatten() else {
            return true;
        };
        let Some(op) = cx.func.blocks[RBlockId(bi)].op(oi as usize) else {
            return true;
        };
        if let PairArrayRoot::Cell(cell) = root {
            if op_mentions_cell(&op.kind, cell) {
                return true;
            }
        }
        let mut hit = false;
        op.kind.for_each_use(|u| {
            if root_vals.contains(&u) {
                hit = true;
            } else if seen.insert(u) {
                stack.push(u);
            }
        });
        if hit {
            return true;
        }
    }
    false
}

fn is_flat_pack_move_safe(
    cx: &PairArrayAnalyzeCx<'_>,
    out: &PairArrayAnalysis,
    q: &FlatPackMoveQuery,
    root_vals: &BTreeSet<ValueId>,
) -> bool {
    let mut worklist: Vec<(RBlockId, usize, bool)> = vec![(q.def_bi, q.def_oi + 1, true)];
    let mut visited_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    while let Some((bi, start_oi, in_initial_suffix)) = worklist.pop() {
        let Some(block) = cx.func.blocks.get(bi) else {
            return false;
        };
        let mut stopped_at_realloc = false;
        let mut saw_skipped_alloc = false;
        for oi in start_oi..block.op_count() {
            let Some(op) = block.op(oi) else {
                return false;
            };
            if is_noop_for_move_check(cx, out, op) {
                continue;
            }
            let clobbers_inlined_pv =
                in_initial_suffix && q.pv_consumed_oi.is_some_and(|c_oi| oi <= c_oi);
            match q.root {
                PairArrayRoot::Cell(cell) if !q.skip_alloc_init => {
                    if matches!(op.kind, OpKind::CellAlloc(c) if c == cell) {
                        if clobbers_inlined_pv {
                            return false;
                        }
                        stopped_at_realloc = true;
                        break;
                    }
                }
                PairArrayRoot::Cell(cell) => {
                    if matches!(op.kind, OpKind::CellAlloc(c) if c == cell) {
                        saw_skipped_alloc = true;
                        continue;
                    }
                    if let OpKind::CellStore { cell: sc, v } = op.kind {
                        if sc == cell {
                            if !saw_skipped_alloc
                                || clobbers_inlined_pv
                                || store_source_touches_root(cx, out, v, q.root, root_vals)
                            {
                                return false;
                            }
                            stopped_at_realloc = true;
                            break;
                        }
                    }
                }
                PairArrayRoot::Value(v_root) => {
                    if op.result == Some(v_root) {
                        if clobbers_inlined_pv || op_uses_any(&op.kind, root_vals) {
                            return false;
                        }
                        stopped_at_realloc = true;
                        break;
                    }
                }
                PairArrayRoot::FlatRef(_) => return false,
            }
            if op.result == Some(q.pv)
                || op.result.is_some_and(|r| root_vals.contains(&r))
                || matches!(q.root, PairArrayRoot::Cell(cell) if op_mentions_cell(&op.kind, cell))
                || op_uses_any(&op.kind, root_vals)
            {
                return false;
            }
        }
        if stopped_at_realloc {
            continue;
        }
        if term_uses_any(&block.term, root_vals) {
            return false;
        }
        block.term.for_each_succ(|succ| {
            if visited_blocks.insert(succ) {
                worklist.push((succ, 0, false));
            }
        });
    }
    true
}

fn adopt_pair_array_store_sources(
    cx: &PairArrayAnalyzeCx<'_>,
    cand: &PairArrayCandidate,
    surviving_whole_ptrs: &BTreeSet<ValueId>,
    out: &mut PairArrayAnalysis,
) {
    let len = cand.len;
    for &(store_bi, store_oi, src_v) in &cand.store_sources {
        if out.pair_array_transfers.contains_key(&src_v)
            || out.flat_pack_transfers.contains_key(&src_v)
            || out.arrays.contains_key(&PairArrayRoot::Value(src_v))
            || out.whole_val_aliases.contains_key(&src_v)
        {
            continue;
        }
        if cx.uses.term_used[src_v.0 as usize] || cx.uses.val_uses[src_v.0 as usize].len() != 1 {
            continue;
        }
        let Some((def_bi, def_oi)) = cx.defs.get(src_v).copied().flatten() else {
            continue;
        };
        if RBlockId(def_bi) != store_bi || (def_oi as usize) >= store_oi {
            continue;
        }
        let Some(def_op) = cx.func.blocks[store_bi].op(def_oi as usize) else {
            continue;
        };
        let deref_or_rvc_ptr = match &def_op.kind {
            OpKind::Deref(flat_ptr) => Some(*flat_ptr),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1 && cx.interns.str(*name) == Some("read_via_copy") =>
            {
                Some(args[0])
            }
            _ => None,
        };
        if let Some(flat_ptr) = deref_or_rvc_ptr {
            if !surviving_whole_ptrs.contains(&flat_ptr) {
                if let Some(flat_info) =
                    flat_ref_ptr_info(cx.flat_i64_array, cx.table, cx.func.values[flat_ptr].ty)
                {
                    if flat_info.len == len
                        && ((def_oi as usize) + 1..store_oi).all(|mid| {
                            cx.func.blocks[store_bi]
                                .op(mid)
                                .is_some_and(op_is_mem_write_free)
                        })
                    {
                        out.flat_refs.entry(flat_ptr).or_insert(FlatRefInfo {
                            len: flat_info.len,
                            elem_ty: flat_info.elem_ty,
                            backing: FlatRefBacking::Value(flat_ptr),
                        });
                        out.flat_whole_ptrs.insert(flat_ptr, flat_ptr);
                        out.pair_array_transfers
                            .insert(src_v, PairArrayRoot::FlatRef(flat_ptr));
                        continue;
                    }
                }
            }
        }
        let eligible_init = match &def_op.kind {
            OpKind::Repeat { count, .. } => *count as usize == len,
            OpKind::Aggregate { ty, fields, .. } => {
                fields.len() == len
                    || cx.table.get(*ty).is_some_and(|d| {
                        d.js.transparent.is_some()
                            && matches!(
                                d.kind,
                                TypeKind::Adt {
                                    kind: AdtKind::Union { .. },
                                    ..
                                }
                            )
                    })
            }
            OpKind::Const(tree) => is_const_pair_array_tree(tree, len),
            OpKind::Copy(_) => cx.plan.inline.contains(&src_v),
            _ => false,
        };
        if !eligible_init {
            continue;
        }
        let order_safe = cx.plan.inline.contains(&src_v)
            || ((def_oi as usize) + 1..store_oi).all(|mid| {
                cx.func.blocks[store_bi]
                    .op(mid)
                    .is_some_and(|op| match op.result {
                        None => matches!(
                            op.kind,
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            }
                        ),
                        Some(mid_res) => {
                            cx.plan.inline.contains(&mid_res)
                                || cand.whole_ptrs.contains(&mid_res)
                                || cand.whole_vals.contains(&mid_res)
                                || matches!(
                                    cand.resolved_elem_ptrs.get(&mid_res),
                                    Some(PairArrayElemIndex::Const(_))
                                )
                        }
                    })
            });
        if order_safe {
            out.virtual_inits.insert(src_v);
        }
    }
}
