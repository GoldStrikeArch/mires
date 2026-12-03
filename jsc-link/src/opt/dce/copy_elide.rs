//! Copy/clone elision, `PtrMetadata` CSE, single-store cell forwarding, and `ref -> raw -> ref`
//! round-trip elimination.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::repr::{
    Carrier, CellId, Dominators, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId,
};
use crate::jir::semantic::{CallSemantic, Callee, CastKind, DropGlue, TypeId, UnaryOp};
use crate::jir::types::{NominalForm, PinnedBoundary, TypeKind};
use crate::jir::TypeTable;
use crate::lower::fuse::{op_purity, Purity};

use super::super::cfg::Cfg;
use super::{substitute, CfgCache};

/// Whether a by-value Rust call result of type `ty` is guaranteed to be a freshly owned value with
/// no interior references, raw pointers, unions, or transparent cloning wrappers (`UnsafeCell<T>`).
fn is_fresh_owned_call_result_ty(table: &TypeTable, ty: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    is_fresh_owned_call_result_ty_inner(table, ty, 0, &mut seen)
}

fn is_fresh_owned_call_result_ty_inner(
    table: &TypeTable,
    ty: TypeId,
    depth: usize,
    seen: &mut BTreeSet<TypeId>,
) -> bool {
    if depth > 16 {
        return false;
    }
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !desc.layout.sized
        || desc.meta.boundary != PinnedBoundary::None
        || desc.js.crosses_transparent_union
    {
        return false;
    }
    if desc.layout.zst {
        return true;
    }
    if let Some(inner) = desc.js.transparent {
        // Reject transparent wrappers over cloning aggregates (`UnsafeCell<Aggregate>`, etc.);
        // allow transparent scalar wrappers (`NonZeroU32`, `Wrapping<u32>`).
        if desc.js.needs_clone {
            return false;
        }
        return is_fresh_owned_call_result_ty_inner(table, inner.ty, depth + 1, seen);
    }
    if !seen.insert(ty) {
        return false;
    }
    let ok = match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float { .. }
        | TypeKind::Never
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. } => true,
        TypeKind::Pattern(base) => {
            is_fresh_owned_call_result_ty_inner(table, *base, depth + 1, seen)
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .all(|&e| is_fresh_owned_call_result_ty_inner(table, e, depth + 1, seen)),
        TypeKind::Array { element, .. } => {
            is_fresh_owned_call_result_ty_inner(table, *element, depth + 1, seen)
        }
        TypeKind::Adt {
            form: NominalForm::Struct | NominalForm::Enum,
            variants,
            ..
        } => variants.iter().all(|v| {
            v.fields
                .iter()
                .all(|f| is_fresh_owned_call_result_ty_inner(table, f.ty, depth + 1, seen))
        }),
        TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Adt {
            form: NominalForm::Union | NominalForm::Opaque,
            ..
        }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Opaque
        | TypeKind::Foreign(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Slice(_)
        | TypeKind::Str => false,
    };
    seen.remove(&ty);
    ok
}

fn is_fresh_owned_call_kind(kind: &OpKind, res_ty: TypeId, table: &TypeTable) -> bool {
    let OpKind::Call {
        callee,
        semantic,
        host,
        ..
    } = kind
    else {
        return false;
    };
    host.is_none()
        && matches!(
            callee,
            Callee::Direct { .. } | Callee::Indirect { .. } | Callee::Virtual { .. }
        )
        && matches!(semantic, CallSemantic::Ordinary | CallSemantic::Standard(_))
        && is_fresh_owned_call_result_ty(table, res_ty)
}

/// Computes reverse postorder of CFG blocks reachable from entry block `0`.
fn reachable_rpo(succs: &[Vec<usize>]) -> Vec<usize> {
    if succs.is_empty() {
        return Vec::new();
    }
    let mut visited = vec![false; succs.len()];
    let mut postorder = Vec::with_capacity(succs.len());
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((b, next_i)) = stack.last_mut() {
        let cur = *b;
        if *next_i < succs[cur].len() {
            let s = succs[cur][*next_i];
            *next_i += 1;
            if s < succs.len() && !visited[s] {
                visited[s] = true;
                stack.push((s, 0));
            }
        } else {
            postorder.push(cur);
            stack.pop();
        }
    }
    postorder.reverse();
    postorder
}

/// Computes which values are ONLY observed by `Discriminant` and disjoint `Field` ops (never
/// duplicated on any cloning `(variant, field)` pair and never used in terminators/Invoke ops),
/// allowing disjoint cloning fields of a fresh-owned aggregate to stay fresh-owned.
fn compute_disjoint_field_ok(func: &Func, table: &TypeTable, total_uses: &[usize]) -> Vec<bool> {
    let n_values = func.values.len();
    let mut plain_use_count = vec![0usize; n_values];
    let mut field_only_ok = vec![true; n_values];
    let mut seen_cloning_fields: Vec<Vec<(Option<u32>, u32)>> = vec![Vec::new(); n_values];
    for block in &func.blocks {
        for op in &block.plain_ops {
            let mut handled = false;
            match &op.kind {
                OpKind::Discriminant(base) => {
                    let bi = base.0 as usize;
                    if bi < n_values {
                        plain_use_count[bi] += 1;
                    }
                    handled = true;
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    let bi = base.0 as usize;
                    if bi < n_values {
                        plain_use_count[bi] += 1;
                        let needs_clone = op
                            .result
                            .is_some_and(|r| table.needs_clone(func.values[r].ty));
                        if needs_clone {
                            let key = (*variant, *field);
                            if seen_cloning_fields[bi].contains(&key) {
                                field_only_ok[bi] = false;
                            } else {
                                seen_cloning_fields[bi].push(key);
                            }
                        }
                    }
                    handled = true;
                }
                _ => {}
            }
            if !handled {
                op.kind.for_each_use(|v| {
                    let vi = v.0 as usize;
                    if vi < n_values {
                        field_only_ok[vi] = false;
                    }
                });
            }
        }
    }
    (0..n_values)
        .map(|i| {
            if !field_only_ok[i] || plain_use_count[i] == 0 || plain_use_count[i] != total_uses[i] {
                return false;
            }
            let ty = func.values[ValueId(i as u32)].ty;
            let peeled = table.peeled(ty);
            !table.crosses_transparent_union(ty)
                && !matches!(
                    table.get(peeled).map(|d| &d.kind),
                    Some(TypeKind::Adt {
                        form: NominalForm::Union,
                        ..
                    })
                )
        })
        .collect()
}

/// Rewrites redundant single-use same-block `OpKind::Copy(v1)` into `OpKind::Move(v1)` when `v1`
/// is a provably fresh, uniquely-owned value (including disjoint field projections and fresh-owned
/// merge phis), and forwards read-only / copy-only `Copy(src)` uses (both same-block and dominated
/// cross-block when `src` is provably unmodified and unmoved between the `Copy` and every use).
pub(super) fn elide_redundant_copies(func: &mut Func, table: &TypeTable) -> bool {
    let n_values = func.values.len();
    let n_blocks = func.blocks.len();
    let mut total_uses = vec![0usize; n_values];
    let mut pred_count = vec![0usize; n_blocks];
    let mut succs: Vec<Vec<usize>> = Vec::with_capacity(n_blocks);
    for block in &func.blocks {
        block.for_each_use(|v| {
            if let Some(slot) = total_uses.get_mut(v.0 as usize) {
                *slot += 1;
            }
        });
        let mut block_succs = Vec::new();
        for succ in block.term.successors() {
            let si = succ.0 as usize;
            if let Some(slot) = pred_count.get_mut(si) {
                *slot += 1;
            }
            if si < n_blocks {
                block_succs.push(si);
            }
        }
        succs.push(block_succs);
    }

    let rpo = reachable_rpo(&succs);

    // Precompute incoming `(pred_block_idx, edge_args)` for reachable blocks so fresh-owned values
    // can propagate across non-loop block-parameter merges.
    let mut incoming_edges: Vec<Vec<(usize, Vec<ValueId>)>> = vec![Vec::new(); n_blocks];
    for &b_idx in &rpo {
        let block = &func.blocks[RBlockId(b_idx as u32)];
        for (target, args) in block.term.edges() {
            let ti = target.0 as usize;
            if ti < n_blocks && !args.is_empty() {
                incoming_edges[ti].push((b_idx, args.to_vec()));
            }
        }
    }

    let disjoint_field_ok = compute_disjoint_field_ok(func, table, &total_uses);

    let mut changed = false;
    let mut fresh_owned = vec![false; n_values];
    // For every `fresh_owned[v]`, `origin_block[v] = Some(b_orig)` records the CFG block where `v`
    // is uniquely fresh-owned (same-block consumption).
    let mut origin_block: Vec<Option<usize>> = vec![None; n_values];

    // Seed `RTerm::Invoke { op: Call(..), normal: (n_blk, _) }` results into `n_blk` when `n_blk`
    // is a private non-entry continuation (`pred_count == 1`), so a single-use `Copy(call_res)` in
    // the immediate normal continuation behaves identically to a same-block `Call`.
    for (b_idx, block) in func.blocks.iter().enumerate() {
        if let RTerm::Invoke {
            op,
            normal: (n_blk, _),
            ..
        } = &block.term
        {
            let nb = n_blk.0 as usize;
            if nb != 0 && nb != b_idx && pred_count.get(nb).copied() == Some(1) {
                if let Some(res) = op.result {
                    let res_def = func.values[res];
                    if res_def.carrier == Carrier::Baseline
                        && is_fresh_owned_call_kind(&op.kind, res_def.ty, table)
                    {
                        origin_block[res.0 as usize] = Some(nb);
                        fresh_owned[res.0 as usize] = true;
                    }
                }
            }
        }
    }

    let is_unique_fresh_in_block = |v: ValueId,
                                    b_use: usize,
                                    total_uses: &[usize],
                                    fresh_owned: &[bool],
                                    origin_block: &[Option<usize>]|
     -> bool {
        let vi = v.0 as usize;
        total_uses.get(vi).copied() == Some(1)
            && fresh_owned.get(vi).copied().unwrap_or(false)
            && origin_block.get(vi).copied().flatten() == Some(b_use)
    };

    for &b_idx in &rpo {
        if b_idx > 0 && !incoming_edges[b_idx].is_empty() {
            let params: Vec<ValueId> = func.blocks[RBlockId(b_idx as u32)].params.clone();
            for (pos, param) in params.into_iter().enumerate() {
                if func.values[param].carrier != Carrier::Baseline {
                    continue;
                }
                let all_incoming_fresh = incoming_edges[b_idx].iter().all(|(pred_idx, args)| {
                    let Some(&arg) = args.get(pos) else {
                        return false;
                    };
                    arg != param
                        && is_unique_fresh_in_block(
                            arg,
                            *pred_idx,
                            &total_uses,
                            &fresh_owned,
                            &origin_block,
                        )
                });
                if all_incoming_fresh {
                    fresh_owned[param.0 as usize] = true;
                    origin_block[param.0 as usize] = Some(b_idx);
                }
            }
        }
        let block = &mut func.blocks[RBlockId(b_idx as u32)];
        for op in &mut block.plain_ops {
            let Some(res) = op.result else {
                continue;
            };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline {
                continue;
            }
            match &op.kind {
                OpKind::Copy(v1) => {
                    let v1_val = *v1;
                    let v1_def = func.values[v1_val];
                    let can_elide = table.needs_clone(res_def.ty)
                        && v1_def.ty == res_def.ty
                        && v1_def.carrier == Carrier::Baseline
                        && is_unique_fresh_in_block(
                            v1_val,
                            b_idx,
                            &total_uses,
                            &fresh_owned,
                            &origin_block,
                        );
                    if can_elide {
                        op.kind = OpKind::Move(v1_val);
                        changed = true;
                    }
                    // Either as a fresh `Copy` or a `Move` of an unaliased fresh value, `res` is fresh.
                    fresh_owned[res.0 as usize] = true;
                    origin_block[res.0 as usize] = Some(b_idx);
                }
                OpKind::Move(v1) => {
                    if is_unique_fresh_in_block(
                        *v1,
                        b_idx,
                        &total_uses,
                        &fresh_owned,
                        &origin_block,
                    ) {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(b_idx);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: v1,
                    ..
                } => {
                    if is_unique_fresh_in_block(
                        *v1,
                        b_idx,
                        &total_uses,
                        &fresh_owned,
                        &origin_block,
                    ) {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(b_idx);
                    }
                }
                OpKind::Field { base, .. } => {
                    let bi = base.0 as usize;
                    if disjoint_field_ok.get(bi).copied().unwrap_or(false)
                        && fresh_owned.get(bi).copied().unwrap_or(false)
                        && origin_block.get(bi).copied().flatten() == Some(b_idx)
                    {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(b_idx);
                    }
                }
                OpKind::Repeat { v: elem, .. } => {
                    let elem_ty = func.values[*elem].ty;
                    if !table.needs_clone(elem_ty) || table.is_zst(elem_ty) {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(b_idx);
                    }
                }
                OpKind::Aggregate {
                    active_field: None,
                    fields,
                    ..
                } => {
                    let all_fields_fresh = fields.iter().all(|f| {
                        let f_ty = func.values[*f].ty;
                        if !table.needs_clone(f_ty) || table.is_zst(f_ty) {
                            return true;
                        }
                        func.values[*f].carrier == Carrier::Baseline
                            && is_unique_fresh_in_block(
                                *f,
                                b_idx,
                                &total_uses,
                                &fresh_owned,
                                &origin_block,
                            )
                    });
                    if all_fields_fresh {
                        fresh_owned[res.0 as usize] = true;
                        origin_block[res.0 as usize] = Some(b_idx);
                    }
                }
                OpKind::Call { .. } if is_fresh_owned_call_kind(&op.kind, res_def.ty, table) => {
                    fresh_owned[res.0 as usize] = true;
                    origin_block[res.0 as usize] = Some(b_idx);
                }
                _ => {}
            }
        }
    }

    if forward_readonly_copies(func, table, &mut total_uses) {
        changed = true;
    }
    changed
}

/// Second pass of [`elide_redundant_copies`]: read-only & copy-forwarding non-mutated `Copy(src)`
/// forwarding (same-block and dominated cross-block).
fn forward_readonly_copies(func: &mut Func, table: &TypeTable, total_uses: &mut [usize]) -> bool {
    let n_values = func.values.len();
    let n_blocks = func.blocks.len();
    let mut changed = false;

    // Collect exact plain-op use locations per value; any use in a terminator or `Invoke::op` is
    // excluded from `plain_uses` so `plain_uses[v].len() < total_uses[v]` immediately disqualifies
    // `v`. Because Pass 2 only mutates `op.kind` in place, `(RBlockId, usize)` coordinates stay
    // stable across all rewrites.
    let mut plain_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); n_values];
    for block in &func.blocks {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            op.kind.for_each_use(|v| {
                if let Some(list) = plain_uses.get_mut(v.0 as usize) {
                    list.push((block.id, op_idx));
                }
            });
        }
    }

    let mut lazy_cfg: Option<Cfg> = None;
    for b_idx in 0..n_blocks {
        let def_block = RBlockId(b_idx as u32);
        let len = func.blocks[def_block].plain_ops.len();
        for def_idx in 0..len {
            let (res, src) = match (
                func.blocks[def_block].plain_ops[def_idx].result,
                &func.blocks[def_block].plain_ops[def_idx].kind,
            ) {
                (Some(res), OpKind::Copy(src)) => (res, *src),
                _ => continue,
            };
            let res_def = func.values[res];
            let src_def = func.values[src];
            if res_def.carrier != Carrier::Baseline
                || src_def.carrier != Carrier::Baseline
                || res_def.ty != src_def.ty
                || !table.needs_clone(res_def.ty)
            {
                continue;
            }
            let expected_uses = total_uses.get(res.0 as usize).copied().unwrap_or(0);
            if expected_uses == 0 || plain_uses[res.0 as usize].len() != expected_uses {
                continue;
            }

            let Some(plan) = analyze_copy_forward(
                func,
                table,
                def_block,
                def_idx,
                res,
                src,
                total_uses,
                &plain_uses,
                &mut lazy_cfg,
            ) else {
                continue;
            };

            let direct_sites = plain_uses[res.0 as usize].clone();
            for &(ub, ui) in &direct_sites {
                let op = &mut func.blocks[ub].plain_ops[ui];
                match &mut op.kind {
                    OpKind::Discriminant(v) if *v == res => *v = src,
                    OpKind::Field { base, .. } if *base == res => *base = src,
                    OpKind::Copy(v) if *v == res => *v = src,
                    OpKind::Move(v) if *v == res && plan.rewrite_move => {
                        op.kind = OpKind::Copy(src);
                    }
                    _ => {}
                }
            }
            plain_uses[res.0 as usize].clear();
            plain_uses[src.0 as usize].extend(direct_sites);
            total_uses[res.0 as usize] = 0;
            total_uses[src.0 as usize] = total_uses[src.0 as usize].saturating_add(expected_uses);
            changed = true;
        }
    }
    changed
}

struct CopyForwardPlan {
    rewrite_move: bool,
}

#[allow(
    clippy::too_many_arguments,
    reason = "copy forwarding analysis takes precomputed use tables and lazy CFG handle"
)]
fn analyze_copy_forward(
    func: &Func,
    table: &TypeTable,
    def_block: RBlockId,
    def_idx: usize,
    res: ValueId,
    src: ValueId,
    total_uses: &[usize],
    plain_uses: &[Vec<(RBlockId, usize)>],
    lazy_cfg: &mut Option<Cfg>,
) -> Option<CopyForwardPlan> {
    let mut barrier_sites: Vec<(RBlockId, usize)> = Vec::new();
    let mut derived_fields: Vec<ValueId> = Vec::new();
    let mut seen_derived: BTreeSet<ValueId> = BTreeSet::new();
    let mut move_site: Option<(RBlockId, usize)> = None;

    for &(ub, ui) in &plain_uses[res.0 as usize] {
        let op = &func.blocks[ub].plain_ops[ui];
        match &op.kind {
            OpKind::Discriminant(v) if *v == res => {
                barrier_sites.push((ub, ui));
            }
            OpKind::Copy(v) if *v == res => {
                barrier_sites.push((ub, ui));
            }
            OpKind::Move(v) if *v == res => {
                if move_site.is_some() {
                    return None;
                }
                move_site = Some((ub, ui));
                barrier_sites.push((ub, ui));
            }
            OpKind::Field { base, .. } if *base == res => {
                barrier_sites.push((ub, ui));
                let r = op.result?;
                if table.needs_clone(func.values[r].ty) && seen_derived.insert(r) {
                    derived_fields.push(r);
                }
            }
            _ => return None,
        }
    }

    // Keep `Move(res) -> Copy(src)` mutually exclusive with derived cloning `Field(res)` chains.
    if move_site.is_some() && !derived_fields.is_empty() {
        return None;
    }

    // Case 2B: any cloning `Field(res)` (and transitive cloning `Field`s) must be strictly
    // read-only or `Copy`-only, and every use of those derived fields must also be barrier-free
    // from `(def_block, def_idx)` so `src` cannot be mutated before a derived field is inspected.
    let mut derived_idx = 0usize;
    while derived_idx < derived_fields.len() {
        let fv = derived_fields[derived_idx];
        derived_idx += 1;
        let expected = total_uses.get(fv.0 as usize).copied().unwrap_or(0);
        if plain_uses[fv.0 as usize].len() != expected {
            return None;
        }
        for &(ub, ui) in &plain_uses[fv.0 as usize] {
            let op = &func.blocks[ub].plain_ops[ui];
            match &op.kind {
                OpKind::Discriminant(v) if *v == fv => {
                    barrier_sites.push((ub, ui));
                }
                OpKind::Copy(v) if *v == fv => {
                    barrier_sites.push((ub, ui));
                }
                OpKind::Field { base, .. } if *base == fv => {
                    barrier_sites.push((ub, ui));
                    let r = op.result?;
                    if table.needs_clone(func.values[r].ty) && seen_derived.insert(r) {
                        derived_fields.push(r);
                    }
                }
                _ => return None,
            }
        }
    }

    let is_barrier = |op: &Op| -> bool {
        if matches!(op.kind, OpKind::Move(v) if v == src) {
            return true;
        }
        matches!(op_purity(&op.kind), Purity::Effect)
            && !matches!(
                op.kind,
                OpKind::Assert { .. }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            )
    };

    // Fast path: all sites are in `def_block` strictly after `def_idx`.
    let all_same_block = barrier_sites.iter().all(|&(ub, _)| ub == def_block);
    if all_same_block {
        let mut max_ui = def_idx;
        for &(_, ui) in &barrier_sites {
            if ui <= def_idx {
                return None;
            }
            max_ui = max_ui.max(ui);
        }
        if func.blocks[def_block].plain_ops[def_idx + 1..max_ui]
            .iter()
            .any(is_barrier)
        {
            return None;
        }
        return Some(CopyForwardPlan {
            rewrite_move: move_site.is_some(),
        });
    }

    // Cross-block path: verify dominance and exact backward CFG barrier freedom stopping at
    // `(def_block, def_idx)`.
    let cfg = lazy_cfg.get_or_insert_with(|| Cfg::of(func));
    let doms = &cfg.doms;
    if !doms.is_reachable(def_block) {
        return None;
    }

    let n_blocks = func.blocks.len();
    let mut reach_end = vec![false; n_blocks];
    let mut reach_start = vec![false; n_blocks];
    let mut worklist: Vec<RBlockId> = Vec::new();

    for &(ub, ui) in &barrier_sites {
        if !doms.is_reachable(ub) {
            return None;
        }
        if ub == def_block {
            if ui <= def_idx {
                return None;
            }
            if func.blocks[def_block].plain_ops[def_idx + 1..ui]
                .iter()
                .any(is_barrier)
            {
                return None;
            }
        } else {
            if !doms.dominates(def_block, ub) {
                return None;
            }
            if func.blocks[ub].plain_ops[..ui].iter().any(is_barrier) {
                return None;
            }
            if !reach_start[ub.0 as usize] {
                reach_start[ub.0 as usize] = true;
                worklist.push(ub);
            }
        }
    }

    while let Some(b) = worklist.pop() {
        for pred in cfg.reachable_preds(b) {
            let p_idx = pred.0 as usize;
            if reach_end[p_idx] {
                continue;
            }
            reach_end[p_idx] = true;
            if pred == def_block {
                if func.blocks[def_block]
                    .all_ops()
                    .skip(def_idx + 1)
                    .any(is_barrier)
                {
                    return None;
                }
            } else {
                if func.blocks[pred].all_ops().any(is_barrier) {
                    return None;
                }
                if !reach_start[p_idx] {
                    reach_start[p_idx] = true;
                    worklist.push(pred);
                }
            }
        }
    }

    // Never sink `Move(res) -> Copy(src)` into a loop nested below `def_block`.
    if let Some((move_block, _)) = move_site {
        if move_block != def_block && reach_end[move_block.0 as usize] {
            return None;
        }
    }

    Some(CopyForwardPlan {
        rewrite_move: move_site.is_some(),
    })
}

/// Deduplicates dominated `UnaryOp::PtrMetadata` reads of the same fat-pointer SSA value.
///
/// Fat-pointer metadata (slice length) is an immutable field of the SSA value itself, never
/// mutable heap memory. Reusing a dominating `PtrMetadata(v)` eliminates redundant `.length` /
/// `.len` reloads after inlining (e.g. `FullSlice` byte-string helpers).
pub(super) fn cse_ptr_metadata(func: &mut Func, table: &TypeTable, cfg: &mut CfgCache) -> bool {
    let n = func.values.len();
    let mut copy_of: Vec<Option<ValueId>> = vec![None; n];
    let mut moved: Vec<bool> = vec![false; n];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(m) = op.kind.moved() {
                moved[m.0 as usize] = true;
            }
            if let Some(res) = op.result {
                if let OpKind::Copy(src) | OpKind::Move(src) = op.kind {
                    let rdef = func.values[res];
                    let sdef = func.values[src];
                    if rdef.carrier == Carrier::Baseline
                        && sdef.carrier == Carrier::Baseline
                        && rdef.ty == sdef.ty
                    {
                        copy_of[res.0 as usize] = Some(src);
                    }
                }
            }
        }
    }
    let peel = |mut v: ValueId| -> ValueId {
        for _ in 0..16 {
            let Some(next) = copy_of.get(v.0 as usize).copied().flatten() else {
                break;
            };
            if next == v {
                break;
            }
            v = next;
        }
        v
    };

    type PtrMetaDef = (RBlockId, usize, ValueId);
    let mut defs: BTreeMap<(ValueId, TypeId), Vec<PtrMetaDef>> = BTreeMap::new();
    for block in &func.blocks {
        for (op_idx, op) in block.all_ops().enumerate() {
            let Some(res) = op.result else {
                continue;
            };
            let OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } = &op.kind
            else {
                continue;
            };
            let rdef = func.values[res];
            if rdef.carrier != Carrier::Baseline {
                continue;
            }
            if !matches!(
                table.get(table.peeled(rdef.ty)).map(|d| &d.kind),
                Some(TypeKind::Integer { .. })
            ) {
                continue;
            }
            defs.entry((peel(*v), rdef.ty))
                .or_default()
                .push((block.id, op_idx, res));
        }
    }
    if defs.values().all(|list| list.len() <= 1) {
        return false;
    }

    let doms = cfg.doms(func);
    let mut repl: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for list in defs.values() {
        if list.len() <= 1 {
            continue;
        }
        for &(b2, idx2, v2) in list {
            if moved[v2.0 as usize] || !doms.dominates(RBlockId(0), b2) {
                continue;
            }
            let mut best: Option<(RBlockId, usize, ValueId)> = None;
            for &(b1, idx1, v1) in list {
                if v1 == v2 || moved[v1.0 as usize] {
                    continue;
                }
                let dominates = if b1 == b2 {
                    idx1 < idx2
                } else {
                    doms.dominates(b1, b2)
                };
                if !dominates {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((bb, bidx, _)) => {
                        if b1 == bb {
                            idx1 < bidx
                        } else {
                            doms.dominates(b1, bb)
                        }
                    }
                };
                if better {
                    best = Some((b1, idx1, v1));
                }
            }
            if let Some((_, _, dom_v)) = best {
                repl.insert(v2, dom_v);
            }
        }
    }
    if repl.is_empty() {
        return false;
    }
    // Resolve chains in case a dominating def is itself dominated by an earlier one.
    let keys: Vec<ValueId> = repl.keys().copied().collect();
    for k in keys {
        let mut cur = repl[&k];
        while let Some(&next) = repl.get(&cur) {
            if next == cur {
                break;
            }
            cur = next;
        }
        repl.insert(k, cur);
    }
    substitute(func, &repl);
    true
}

/// Forwards `CellLoad(c)` to `Copy(v)` when `c` is a direct, non-cloned cell with zero
/// `BorrowView`/`RawView`/`Drop` references, a single `CellStore { cell: c, v }` that strictly
/// dominates every `CellLoad(c)`, and `v` is never moved. Subsequent `remove_dead_ops` sweeps the
/// now-unobserved `CellStore` and `CellAlloc`.
pub(super) fn forward_single_store_cells(
    func: &mut Func,
    table: &TypeTable,
    cfg: &mut CfgCache,
) -> bool {
    if func.cells.is_empty() || func.blocks.is_empty() {
        return false;
    }
    let n_cells = func.cells.len();
    let mut disqualified = vec![false; n_cells];
    for (idx, cell) in func.cells.iter().enumerate() {
        if table.is_indirect(cell.ty) || table.needs_clone(cell.ty) {
            disqualified[idx] = true;
        }
    }
    let mut stores: Vec<Option<(RBlockId, usize, ValueId)>> = vec![None; n_cells];
    let mut loads: Vec<Vec<(RBlockId, usize, Option<ValueId>)>> = vec![Vec::new(); n_cells];
    let mut moved: BTreeSet<ValueId> = BTreeSet::new();

    for block in &func.blocks {
        for (op_idx, op) in block.all_ops().enumerate() {
            if let Some(m) = op.kind.moved() {
                moved.insert(m);
            }
            match &op.kind {
                OpKind::CellStore { cell, v } => {
                    let c = cell.0 as usize;
                    if c < n_cells && !disqualified[c] {
                        if stores[c].is_some() {
                            disqualified[c] = true;
                        } else {
                            stores[c] = Some((block.id, op_idx, *v));
                        }
                    }
                }
                OpKind::CellLoad(cell) => {
                    let c = cell.0 as usize;
                    if c < n_cells && !disqualified[c] {
                        loads[c].push((block.id, op_idx, op.result));
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    if let Some(slot) = disqualified.get_mut(cell.0 as usize) {
                        *slot = true;
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    if let Some(slot) = disqualified.get_mut(cell.0 as usize) {
                        *slot = true;
                    }
                }
                _ => {}
            }
        }
    }

    let mut candidate_cells = Vec::new();
    for c in 0..n_cells {
        if disqualified[c] || loads[c].is_empty() {
            continue;
        }
        let Some((sb, si, v)) = stores[c] else {
            continue;
        };
        let cell_ty = func.cells[CellId(c as u32)].ty;
        let v_def = func.values[v];
        if v_def.carrier != Carrier::Baseline || v_def.ty != cell_ty || moved.contains(&v) {
            continue;
        }
        candidate_cells.push((c, sb, si, v));
    }
    if candidate_cells.is_empty() {
        return false;
    }

    let doms = cfg.doms(func);
    let mut rewrites: Vec<(RBlockId, usize, ValueId)> = Vec::new();
    for (c, sb, si, v) in candidate_cells {
        if !doms.is_reachable(sb) {
            continue;
        }
        let cell_ty = func.cells[CellId(c as u32)].ty;
        let all_valid = loads[c].iter().all(|&(lb, li, res)| {
            let dom_ok = if lb == sb {
                si < li
            } else {
                doms.is_reachable(lb) && doms.dominates(sb, lb)
            };
            let ty_ok = res.is_none_or(|r| {
                let rdef = func.values[r];
                rdef.carrier == Carrier::Baseline && rdef.ty == cell_ty
            });
            dom_ok && ty_ok
        });
        if all_valid {
            for &(lb, li, _) in &loads[c] {
                rewrites.push((lb, li, v));
            }
        }
    }
    if rewrites.is_empty() {
        return false;
    }
    for (lb, li, v) in rewrites {
        if let Some(op) = func.blocks[lb].op_mut(li) {
            op.kind = OpKind::Copy(v);
        }
    }
    true
}

/// Eliminates pure `ref -> raw -> ref` round-trips over thin indirect aggregates, including through
/// unmutated single-field wrappers such as async coroutines' `core::future::ResumeTy(NonNull<Context>)`
/// across CFG merges and `Invoke` boundaries.
///
/// Rewriting the `raw -> ref` cast back to `Copy(src_ref)` / `Cast(Subtype, src_ref)` lets
/// `remove_dead_ops` and `remove_trivial_params` sweep the wrapper aggregate, its block parameters,
/// and the `ref -> raw` cast (`__rt.box(b)`), while leaving any escaping or address-observed raw
/// pointer untouched.
#[derive(Clone, Copy, Eq, PartialEq)]
enum PtrProv {
    RawOf {
        root_raw: ValueId,
        src_ref: ValueId,
        src_ty: TypeId,
        pointee: TypeId,
        /// Number of `Proj::Field { field: 0, .. }` steps taken by the originating `RawView`
        /// (0 when seeded from `Cast` or `RawView([Proj::Deref])`).
        peel_depth: u8,
    },
    Wrapped {
        root_raw: ValueId,
        src_ref: ValueId,
        src_ty: TypeId,
        pointee: TypeId,
        peel_depth: u8,
    },
}

impl PtrProv {
    fn root_raw(self) -> ValueId {
        match self {
            Self::RawOf { root_raw, .. } | Self::Wrapped { root_raw, .. } => root_raw,
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum RoundtripLat {
    Top,
    Known(PtrProv),
    Bottom,
}

impl RoundtripLat {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (Self::Known(x), Self::Known(y)) if x == y => Self::Known(x),
            _ => Self::Bottom,
        }
    }
}

struct RoundtripSeed {
    state: Vec<RoundtripLat>,
    def_pos: Vec<Option<(RBlockId, Option<usize>)>>,
    seeded: bool,
}

fn is_thin_indirect_pointee(table: &TypeTable, pt: TypeId) -> bool {
    let peeled = table.peeled(pt);
    table.is_indirect(pt)
        && table.unsized_tail(pt).is_none()
        && !matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(
                TypeKind::Array { .. }
                    | TypeKind::Slice(_)
                    | TypeKind::Str
                    | TypeKind::Dynamic { .. }
            )
        )
}

fn is_single_field_wrapper(table: &TypeTable, ty: TypeId) -> bool {
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            form: NominalForm::Struct,
            variants,
            ..
        }) => variants.len() == 1 && variants[0].fields.len() == 1,
        Some(TypeKind::Tuple(elems)) => elems.len() == 1,
        _ => false,
    }
}

fn is_deref_zero_field_path(path: &[Proj]) -> bool {
    matches!(path.first(), Some(Proj::Deref))
        && path[1..]
            .iter()
            .all(|p| matches!(p, Proj::Field { field: 0, .. }))
}

fn has_ptr_roundtrip_cast(func: &Func) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            op.result.is_some()
                && match &op.kind {
                    OpKind::Cast {
                        kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion,
                        ..
                    } => true,
                    OpKind::RawView {
                        root: Root::Value(_),
                        path,
                        ..
                    } => is_deref_zero_field_path(path),
                    _ => false,
                }
        })
    })
}

fn seed_roundtrip_lattice(func: &Func, table: &TypeTable, doms: &Dominators) -> RoundtripSeed {
    let n_values = func.values.len();
    let mut moved: BTreeSet<ValueId> = BTreeSet::new();
    let mut def_pos: Vec<Option<(RBlockId, Option<usize>)>> = vec![None; n_values];
    for block in &func.blocks {
        for &p in &block.params {
            def_pos[p.0 as usize] = Some((block.id, None));
        }
        for (op_idx, op) in block.all_ops().enumerate() {
            if let Some(m) = op.kind.moved() {
                moved.insert(m);
            }
            if let Some(res) = op.result {
                def_pos[res.0 as usize] = Some((block.id, Some(op_idx)));
            }
        }
    }

    let mut state: Vec<RoundtripLat> = vec![RoundtripLat::Bottom; n_values];
    let mut seeded = false;
    for block in &func.blocks {
        if !doms.is_reachable(block.id) {
            continue;
        }
        if block.id.0 > 0 {
            for &p in &block.params {
                if func.values[p].carrier == Carrier::Baseline {
                    state[p.0 as usize] = RoundtripLat::Top;
                }
            }
        }
        for op in block.all_ops() {
            let Some(res) = op.result else {
                continue;
            };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline {
                continue;
            }
            match &op.kind {
                OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion,
                    v: src,
                    from,
                    to,
                } => {
                    let src_def = func.values[*src];
                    if src_def.carrier != Carrier::Baseline
                        || src_def.ty != *from
                        || res_def.ty != *to
                        || moved.contains(src)
                    {
                        continue;
                    }
                    let (Some((from_pt, _, from_raw)), Some((to_pt, _, to_raw))) =
                        (table.ptr_info(*from), table.ptr_info(*to))
                    else {
                        continue;
                    };
                    let peeled_pt = table.peeled(from_pt);
                    if peeled_pt != table.peeled(to_pt) || !is_thin_indirect_pointee(table, from_pt)
                    {
                        continue;
                    }
                    if from_raw && to_raw {
                        state[res.0 as usize] = RoundtripLat::Top;
                        continue;
                    }
                    if from_raw || !to_raw {
                        continue;
                    }
                    state[res.0 as usize] = RoundtripLat::Known(PtrProv::RawOf {
                        root_raw: res,
                        src_ref: *src,
                        src_ty: *from,
                        pointee: peeled_pt,
                        peel_depth: 0,
                    });
                    seeded = true;
                }
                OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    mutable,
                } if is_deref_zero_field_path(path) => {
                    let src_def = func.values[*src];
                    if src_def.carrier != Carrier::Baseline || moved.contains(src) {
                        continue;
                    }
                    let (Some((from_pt, src_mut, false)), Some((to_pt, _, true))) =
                        (table.ptr_info(src_def.ty), table.ptr_info(res_def.ty))
                    else {
                        continue;
                    };
                    if *mutable && !src_mut {
                        continue;
                    }
                    let peeled_pt = table.peeled(from_pt);
                    if peeled_pt != table.peeled(to_pt) || !is_thin_indirect_pointee(table, from_pt)
                    {
                        continue;
                    }
                    let Ok(peel_depth) = u8::try_from(path.len().saturating_sub(1)) else {
                        continue;
                    };
                    if peel_depth > 8
                        || transparent_peel_path_steps(table, from_pt, peel_depth).as_deref()
                            != Some(path.as_slice())
                    {
                        continue;
                    }
                    state[res.0 as usize] = RoundtripLat::Known(PtrProv::RawOf {
                        root_raw: res,
                        src_ref: *src,
                        src_ty: src_def.ty,
                        pointee: peeled_pt,
                        peel_depth,
                    });
                    seeded = true;
                }
                OpKind::Copy(_) | OpKind::Move(_) => {
                    state[res.0 as usize] = RoundtripLat::Top;
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                } if fields.len() == 1 && is_single_field_wrapper(table, *ty) => {
                    state[res.0 as usize] = RoundtripLat::Top;
                }
                OpKind::Field {
                    variant: None,
                    field: 0,
                    ..
                } if table
                    .ptr_info(res_def.ty)
                    .is_some_and(|(_, _, is_raw)| is_raw) =>
                {
                    state[res.0 as usize] = RoundtripLat::Top;
                }
                _ => {}
            }
        }
    }

    RoundtripSeed {
        state,
        def_pos,
        seeded,
    }
}

/// Optimistic greatest-fixpoint propagation across `Copy`/`Move`, single-field `Aggregate`/`Field`,
/// and mutually-recursive block-parameter cycles (e.g. `while ... { fut.await }`).
fn solve_roundtrip_fixpoint(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    mut state: Vec<RoundtripLat>,
) -> Vec<Option<PtrProv>> {
    let doms = &cfg.doms;
    let incoming = cfg.reachable_incoming_args(func);
    loop {
        let mut progress = false;
        for block in &func.blocks {
            if !doms.is_reachable(block.id) {
                continue;
            }
            if block.id.0 > 0 {
                let edges = &incoming[block.id.0 as usize];
                for (pos, &param) in block.params.iter().enumerate() {
                    if func.values[param].carrier != Carrier::Baseline {
                        continue;
                    }
                    let next = if edges.is_empty() {
                        RoundtripLat::Bottom
                    } else {
                        let mut acc = RoundtripLat::Top;
                        for args in edges {
                            acc = match args.get(pos) {
                                Some(&arg) if arg == param => acc,
                                Some(&arg) => acc.meet(state[arg.0 as usize]),
                                None => RoundtripLat::Bottom,
                            };
                        }
                        acc
                    };
                    if next != state[param.0 as usize] {
                        state[param.0 as usize] = next;
                        progress = true;
                    }
                }
            }
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                let cur = state[res.0 as usize];
                if func.values[res].carrier != Carrier::Baseline {
                    continue;
                }
                let next = match &op.kind {
                    OpKind::Copy(u) | OpKind::Move(u) => state[u.0 as usize],
                    OpKind::Cast {
                        kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion,
                        v: u,
                        from,
                        to,
                    } if matches!(
                        (table.ptr_info(*from), table.ptr_info(*to)),
                        (Some((fp, _, true)), Some((tp, _, true)))
                            if table.peeled(fp) == table.peeled(tp)
                    ) =>
                    {
                        match state[u.0 as usize] {
                            RoundtripLat::Top => RoundtripLat::Top,
                            RoundtripLat::Known(p @ PtrProv::RawOf { pointee, .. })
                                if table.ptr_info(*to).is_some_and(|(tp, _, is_raw)| {
                                    is_raw && table.peeled(tp) == pointee
                                }) =>
                            {
                                RoundtripLat::Known(p)
                            }
                            _ => RoundtripLat::Bottom,
                        }
                    }
                    OpKind::Aggregate {
                        ty,
                        variant: 0,
                        active_field: None,
                        fields,
                    } if fields.len() == 1 && is_single_field_wrapper(table, *ty) => {
                        match state[fields[0].0 as usize] {
                            RoundtripLat::Top => RoundtripLat::Top,
                            RoundtripLat::Known(PtrProv::RawOf {
                                root_raw,
                                src_ref,
                                src_ty,
                                pointee,
                                peel_depth,
                            }) => RoundtripLat::Known(PtrProv::Wrapped {
                                root_raw,
                                src_ref,
                                src_ty,
                                pointee,
                                peel_depth,
                            }),
                            _ => RoundtripLat::Bottom,
                        }
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field: 0,
                    } if table
                        .ptr_info(func.values[res].ty)
                        .is_some_and(|(_, _, is_raw)| is_raw) =>
                    {
                        match state[base.0 as usize] {
                            RoundtripLat::Top => RoundtripLat::Top,
                            RoundtripLat::Known(PtrProv::Wrapped {
                                root_raw,
                                src_ref,
                                src_ty,
                                pointee,
                                peel_depth,
                            }) if table.ptr_info(func.values[res].ty).is_some_and(
                                |(pt, _, is_raw)| is_raw && table.peeled(pt) == pointee,
                            ) =>
                            {
                                RoundtripLat::Known(PtrProv::RawOf {
                                    root_raw,
                                    src_ref,
                                    src_ty,
                                    pointee,
                                    peel_depth,
                                })
                            }
                            _ => RoundtripLat::Bottom,
                        }
                    }
                    _ => cur,
                };
                if next != cur {
                    state[res.0 as usize] = next;
                    progress = true;
                }
            }
        }
        if !progress {
            break;
        }
    }

    state
        .into_iter()
        .map(|s| match s {
            RoundtripLat::Known(p) => Some(p),
            RoundtripLat::Top | RoundtripLat::Bottom => None,
        })
        .collect()
}

/// Reconstructs `[Proj::Deref, Proj::Field { field: 0, .. }, ...]` with exact `steps` field
/// projections along `js.transparent` from `from_pt`, matching the originating `RawView` path
/// depth so both the JIR interpreter and JS lowering preserve exact wrapper structure.
fn transparent_peel_path_steps(table: &TypeTable, from_pt: TypeId, steps: u8) -> Option<Vec<Proj>> {
    let mut path = Vec::with_capacity(usize::from(steps) + 1);
    path.push(Proj::Deref);
    let mut cur = from_pt;
    for _ in 0..steps {
        let tf = table.get(cur)?.js.transparent?;
        if tf.field != 0 {
            return None;
        }
        path.push(Proj::Field {
            field: tf.field,
            ty: tf.ty,
        });
        cur = tf.ty;
    }
    Some(path)
}

/// Rewrites a `raw -> ref` consumer (`Cast` or `BorrowView([Deref])`) back to a direct operation
/// on `src_ref`, preserving exact `peel_depth` field steps when seeded from a `RawView`.
fn rewrite_raw_to_ref_consumer(
    table: &TypeTable,
    src_ref: ValueId,
    src_ty: TypeId,
    pointee: TypeId,
    peel_depth: u8,
    res_ty: TypeId,
) -> Option<OpKind> {
    let (to_pt, to_mut, false) = table.ptr_info(res_ty)? else {
        return None;
    };
    if table.peeled(to_pt) != pointee {
        return None;
    }
    if peel_depth == 0 {
        return Some(if src_ty == res_ty {
            OpKind::Copy(src_ref)
        } else {
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: src_ref,
                from: src_ty,
                to: res_ty,
            }
        });
    }
    let from_pt = table.pointee(src_ty)?;
    let path = transparent_peel_path_steps(table, from_pt, peel_depth)?;
    Some(OpKind::BorrowView {
        root: Root::Value(src_ref),
        path,
        mutable: to_mut,
    })
}

/// Verifies each `root_raw` family is completely non-escaping and never written/observed as a raw
/// pointer, returning the safe `(block_idx, op_idx, replacement_kind)` rewrites for untainted roots.
fn collect_untainted_consumers(
    func: &Func,
    table: &TypeTable,
    doms: &Dominators,
    def_pos: &[Option<(RBlockId, Option<usize>)>],
    prov: &[Option<PtrProv>],
) -> Vec<(RBlockId, usize, OpKind)> {
    let dominates_op = |v: ValueId, use_block: RBlockId, use_op_idx: usize| -> bool {
        let Some((db, dop)) = def_pos.get(v.0 as usize).copied().flatten() else {
            return false;
        };
        if db == use_block {
            dop.is_none_or(|di| di < use_op_idx)
        } else {
            doms.dominates(db, use_block)
        }
    };

    let mut tainted: BTreeSet<ValueId> = BTreeSet::new();
    let mut consumers: Vec<(RBlockId, usize, ValueId, OpKind)> = Vec::new();
    for (b_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|used| {
                let Some(used_prov) = prov[used.0 as usize] else {
                    return;
                };
                let root = used_prov.root_raw();
                let res_prov = op.result.and_then(|r| prov[r.0 as usize]);
                let safe_use = match &op.kind {
                    OpKind::Copy(u) | OpKind::Move(u) if *u == used => res_prov == Some(used_prov),
                    OpKind::Aggregate {
                        variant: 0,
                        active_field: None,
                        fields,
                        ..
                    } if fields.len() == 1 && fields[0] == used => {
                        matches!(used_prov, PtrProv::RawOf { .. })
                            && matches!(res_prov, Some(PtrProv::Wrapped { root_raw, .. }) if root_raw == root)
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field: 0,
                    } if *base == used => {
                        matches!(used_prov, PtrProv::Wrapped { .. })
                            && matches!(res_prov, Some(PtrProv::RawOf { root_raw, .. }) if root_raw == root)
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion,
                        v: u,
                        to,
                        ..
                    } if *u == used => {
                        if res_prov == Some(used_prov) {
                            true
                        } else {
                            match (used_prov, op.result) {
                                (
                                    PtrProv::RawOf {
                                        src_ref,
                                        src_ty,
                                        pointee,
                                        peel_depth,
                                        ..
                                    },
                                    Some(res),
                                ) if func.values[res].carrier == Carrier::Baseline
                                    && dominates_op(src_ref, block.id, op_idx) =>
                                {
                                    if let Some(new_kind) = rewrite_raw_to_ref_consumer(
                                        table, src_ref, src_ty, pointee, peel_depth, *to,
                                    ) {
                                        consumers.push((b_id, op_idx, root, new_kind));
                                        true
                                    } else {
                                        false
                                    }
                                }
                                _ => false,
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(u),
                        path,
                        ..
                    } if *u == used && matches!(path.as_slice(), [Proj::Deref]) => {
                        match (used_prov, op.result) {
                            (
                                PtrProv::RawOf {
                                    src_ref,
                                    src_ty,
                                    pointee,
                                    peel_depth,
                                    ..
                                },
                                Some(res),
                            ) if func.values[res].carrier == Carrier::Baseline
                                && dominates_op(src_ref, block.id, op_idx) =>
                            {
                                let res_ty = func.values[res].ty;
                                if let Some(new_kind) = rewrite_raw_to_ref_consumer(
                                    table, src_ref, src_ty, pointee, peel_depth, res_ty,
                                ) {
                                    consumers.push((b_id, op_idx, root, new_kind));
                                    true
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        }
                    }
                    OpKind::Deref(u) if *u == used => match (used_prov, op.result) {
                        (
                            PtrProv::RawOf {
                                src_ref,
                                src_ty,
                                peel_depth: 0,
                                ..
                            },
                            Some(res),
                        ) if func.values[res].carrier == Carrier::Baseline
                            && table.pointee(src_ty) == Some(func.values[res].ty)
                            && dominates_op(src_ref, block.id, op_idx) =>
                        {
                            consumers.push((b_id, op_idx, root, OpKind::Deref(src_ref)));
                            true
                        }
                        _ => false,
                    },
                    OpKind::StoreThrough { ptr, v } if *ptr == used && *v != used => {
                        match used_prov {
                            PtrProv::RawOf {
                                src_ref,
                                src_ty,
                                peel_depth: 0,
                                ..
                            } if table.ptr_info(src_ty).is_some_and(|(pt, is_mut, is_raw)| {
                                !is_raw && is_mut && pt == func.values[*v].ty
                            }) && dominates_op(src_ref, block.id, op_idx) =>
                            {
                                consumers.push((
                                    b_id,
                                    op_idx,
                                    root,
                                    OpKind::StoreThrough {
                                        ptr: src_ref,
                                        v: *v,
                                    },
                                ));
                                true
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                };
                if !safe_use {
                    tainted.insert(root);
                }
            });
        }
        // Check terminator uses: only passing into a block parameter carrying the same provenance
        // is non-escaping.
        match &block.term {
            RTerm::Switch { scrut, .. } => {
                if let Some(p) = prov[scrut.0 as usize] {
                    tainted.insert(p.root_raw());
                }
            }
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                if let Some(p) = prov[v.0 as usize] {
                    tainted.insert(p.root_raw());
                }
            }
            _ => {}
        }
        for (target, args) in block.term.edges() {
            let target_params = &func.blocks[target].params;
            for (pos, &arg) in args.iter().enumerate() {
                let Some(arg_prov) = prov[arg.0 as usize] else {
                    continue;
                };
                let dst_matches = target_params
                    .get(pos)
                    .is_some_and(|dst| prov[dst.0 as usize] == Some(arg_prov));
                if !dst_matches {
                    tainted.insert(arg_prov.root_raw());
                }
            }
        }
    }

    consumers
        .into_iter()
        .filter(|(_, _, root, _)| !tainted.contains(root))
        .map(|(b_id, op_idx, _, new_kind)| (b_id, op_idx, new_kind))
        .collect()
}

pub(super) fn elide_ref_raw_roundtrips(
    func: &mut Func,
    table: &TypeTable,
    cfg: &mut CfgCache,
) -> bool {
    if func.blocks.is_empty() || !has_ptr_roundtrip_cast(func) {
        return false;
    }
    let cfg_ref = cfg.get(func);
    let seed = seed_roundtrip_lattice(func, table, &cfg_ref.doms);
    if !seed.seeded {
        return false;
    }
    let prov = solve_roundtrip_fixpoint(func, table, cfg_ref, seed.state);
    let consumers = collect_untainted_consumers(func, table, &cfg_ref.doms, &seed.def_pos, &prov);
    let changed = !consumers.is_empty();
    for (b_id, op_idx, new_kind) in consumers {
        if let Some(op) = func.blocks[b_id].op_mut(op_idx) {
            op.kind = new_kind;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::{elide_redundant_copies, elide_ref_raw_roundtrips, CfgCache};
    use crate::jir::interns::StrId;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{
        Carrier, Func, Op, OpKind, Proj, RBlock, RBlockId, RTerm, Root, ValueDef, ValueId,
    };
    use crate::jir::semantic::{AbiSignature, CastKind, DefinitionId, ItemId, Signature};
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts, NominalForm,
        TransparentField, TypeDescriptor, TypeId, TypeKind, TypeMeta, VariantDescriptor,
    };
    use crate::jir::TypeTable;
    use rcgjs_object::index_vec::IndexVec;

    fn mk_desc(id: TypeId, kind: TypeKind, size: u64, needs_clone: bool) -> TypeDescriptor {
        let int = match kind {
            TypeKind::Integer { signed, bits } => Some(IntFacts {
                signed,
                bits,
                repr: if bits > 32 {
                    IntRepr::BigInt
                } else {
                    IntRepr::Number
                },
            }),
            _ => None,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(size),
                align: Some(size.clamp(1, 8)),
                sized: true,
                zst: size == 0,
                one_zst: size == 0,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int,
                is_indirect: needs_clone,
                needs_clone,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "multi-scenario JIR fixture for disjoint-field and Cell raw-pointer copy elision"
    )]
    fn v7_track_7a_disjoint_field_fresh_owned_and_cell_raw_roundtrip() {
        let mut tbl = TypeTable::new();
        let t_u32 = TypeId(1);
        let t_inner = TypeId(2);
        let t_outer = TypeId(3);
        let t_cell = TypeId(4);
        let t_ref_cell = TypeId(5);
        let t_raw_inner = TypeId(6);
        let t_raw_mut_inner = TypeId(7);
        let t_mut_ref_inner = TypeId(8);
        let t_unit = TypeId(9);

        tbl.insert(mk_desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(
            t_inner,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: vec![],
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: StrId(1),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u32,
                        offset: 0,
                    }],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: vec![],
                }],
                niche: None,
            },
            4,
            true,
        ));
        tbl.insert(mk_desc(
            t_outer,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: vec![],
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: StrId(2),
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_inner,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: t_u32,
                            offset: 4,
                        },
                    ],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: vec![],
                }],
                niche: None,
            },
            8,
            true,
        ));
        let mut cell_desc = mk_desc(
            t_cell,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: vec![],
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: StrId(3),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_inner,
                        offset: 0,
                    }],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: vec![],
                }],
                niche: None,
            },
            4,
            true,
        );
        cell_desc.js.transparent = Some(TransparentField {
            field: 0,
            ty: t_inner,
        });
        cell_desc.js.peeled = t_inner;
        tbl.insert(cell_desc);
        tbl.insert(mk_desc(
            t_ref_cell,
            TypeKind::Reference {
                pointee: t_cell,
                mutable: false,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(
            t_raw_inner,
            TypeKind::RawPointer {
                pointee: t_inner,
                mutable: false,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(
            t_raw_mut_inner,
            TypeKind::RawPointer {
                pointee: t_inner,
                mutable: true,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(
            t_mut_ref_inner,
            TypeKind::Reference {
                pointee: t_inner,
                mutable: true,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(t_unit, TypeKind::Tuple(vec![]), 0, false));

        // 1. Positive: disjoint `OpKind::Field` of fresh-owned `Aggregate` turns `Copy(field)` -> `Move(field)`.
        let mut f_pos = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_u32],
                result: t_inner,
                abi: AbiSignature::default(),
            },
            params: vec![ValueId(0)],
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: t_u32,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_outer,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: t_inner,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(0)],
                        },
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: t_outer,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1), ValueId(0)],
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Copy(ValueId(3)),
                    },
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        };
        assert!(elide_redundant_copies(&mut f_pos, &tbl));
        assert!(matches!(
            f_pos.blocks[RBlockId(0)].plain_ops[3].kind,
            OpKind::Move(ValueId(3))
        ));

        // 2. Negative: projecting the same cloning field twice disqualifies `disjoint_field_ok`.
        let mut f_neg = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_u32],
                result: t_outer,
                abi: AbiSignature::default(),
            },
            params: vec![ValueId(0)],
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: t_u32,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_outer,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: t_inner,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(0)],
                        },
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: t_outer,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1), ValueId(0)],
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: Some(ValueId(5)),
                        origin: OriginId(0),
                        kind: OpKind::Copy(ValueId(3)),
                    },
                    Op {
                        result: Some(ValueId(6)),
                        origin: OriginId(0),
                        kind: OpKind::Copy(ValueId(4)),
                    },
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };
        assert!(!elide_redundant_copies(&mut f_neg, &tbl));

        // 3. `elide_ref_raw_roundtrips`: `&Cell<Struct>` (`RawView([Deref, Field(0)]) -> Cast(PtrToPtr) -> BorrowView([Deref]) -> StoreThrough`).
        let mut f_cell = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 102,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_ref_cell, t_inner],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            params: vec![ValueId(0), ValueId(1)],
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: t_ref_cell,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_raw_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_raw_mut_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_mut_ref_inner,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: t_inner,
                                },
                            ],
                            mutable: false,
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: t_raw_inner,
                            to: t_raw_mut_inner,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(3)),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::StoreThrough {
                            ptr: ValueId(4),
                            v: ValueId(1),
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };
        let mut cfg = CfgCache::new();
        assert!(elide_ref_raw_roundtrips(&mut f_cell, &tbl, &mut cfg));
        assert!(
            matches!(
                &f_cell.blocks[RBlockId(0)].plain_ops[2].kind,
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path,
                    mutable: true,
                } if path.as_slice() == [Proj::Deref, Proj::Field { field: 0, ty: t_inner }]
            ),
            "expected BorrowView(raw) to rewrite to transparent-peeled BorrowView(&Cell): {:?}",
            f_cell.blocks[RBlockId(0)].plain_ops[2].kind
        );
    }
}
