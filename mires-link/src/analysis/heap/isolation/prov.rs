//! Per-function empty-path alias/field-view lattice (`FnProvInfo`), intra-function pointer
//! provenance solver (`compute_func_ptr_prov`), and ADT field-origin helpers.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{
    CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, DropGlue};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};

use crate::analysis::byte_views::reachable_blocks;
use crate::analysis::dataflow::SsaFlowGraph;
use crate::analysis::graph::Lattice;
use crate::analysis::reach::InterceptedOpPolicy;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;

use super::dyn_bytes::{
    is_fieldless_enum_to_thin_raw_ptr, is_raw_alloc_producer_shim, is_raw_dealloc_or_realloc_shim,
    is_wide_to_byte_scale_cast,
};
use super::field_audit::IsolatedFieldView;
use super::{AdtField, AdtFieldBase, AdtTarget, KnownProv, PtrProv};
use crate::analysis::heap::{item_std_op, peel_ptr_pointee};

/// Precomputed per-function RPO block list, empty-path alias maps, field-view origins, and escape
/// flags used by provenance analysis, correlated refinement, and isolated-field auditing.
pub(super) struct FnProvInfo {
    pub(super) rpo_blocks: Vec<RBlockId>,
    pub(super) cell_alias: Vec<Option<CellId>>,
    pub(super) val_alias: Vec<Option<ValueId>>,
    pub(super) view_field: Vec<Option<AdtField>>,
    /// Cells whose mutable/raw view escapes past tracked in-function ops (requiring `Top` prov).
    pub(super) cell_addr_escaped: Vec<bool>,
    /// Values whose mutable/raw empty-path view escapes past tracked in-function ops.
    pub(super) val_addr_escaped: Vec<bool>,
    /// Defining `(block, op_idx)` for each SSA value defined by an op.
    pub(super) op_defs: Vec<Option<(RBlockId, usize)>>,
    /// Whether any `OpKind::SetField` mutates this SSA value in place.
    pub(super) set_field_mutated: Vec<bool>,
}

struct AliasSeedState {
    cell_state: Vec<AliasState<CellId>>,
    val_state: Vec<AliasState<ValueId>>,
    field_state: Vec<AliasState<AdtField>>,
    tracked_mut_cell: Vec<Option<(CellId, bool)>>,
    tracked_mut_val: Vec<Option<ValueId>>,
    op_defs: Vec<Option<(RBlockId, usize)>>,
    set_field_mutated: Vec<bool>,
}

impl FnProvInfo {
    pub(super) fn build(func: &Func, interns: &Interns) -> Self {
        let table = &interns.types;
        let reached = reachable_blocks(func, table);
        let rpo_blocks = SsaFlowGraph::build(func, &reached)
            .reached_blocks()
            .to_vec();
        let mut seed = seed_alias_states(func, table, &rpo_blocks);
        close_alias_fixpoint(func, table, &reached, &rpo_blocks, &mut seed);

        let cell_alias: Vec<Option<CellId>> = seed
            .cell_state
            .into_iter()
            .map(AliasState::into_option)
            .collect();
        let val_alias: Vec<Option<ValueId>> = seed
            .val_state
            .into_iter()
            .map(AliasState::into_option)
            .collect();
        let view_field: Vec<Option<AdtField>> = seed
            .field_state
            .into_iter()
            .map(AliasState::into_option)
            .collect();

        let (cell_addr_escaped, val_addr_escaped) = scan_escaped_views(
            func,
            interns,
            &rpo_blocks,
            &cell_alias,
            &val_alias,
            &seed.tracked_mut_cell,
            &seed.tracked_mut_val,
        );

        Self {
            rpo_blocks,
            cell_alias,
            val_alias,
            view_field,
            cell_addr_escaped,
            val_addr_escaped,
            op_defs: seed.op_defs,
            set_field_mutated: seed.set_field_mutated,
        }
    }
}

fn seed_view_op(
    func: &Func,
    table: &TypeTable,
    r: usize,
    root: &Root,
    path: &[Proj],
    track_mut: bool,
    seed: &mut AliasSeedState,
) {
    if path.is_empty() {
        match root {
            Root::Cell(c) => {
                seed.cell_state[r] = AliasState::Exact(*c);
                if track_mut {
                    seed.tracked_mut_cell[r] = Some((*c, true));
                }
            }
            Root::Value(v) => {
                seed.val_state[r] = AliasState::Exact(*v);
                if track_mut {
                    seed.tracked_mut_val[r] = Some(*v);
                }
            }
        }
    } else {
        if track_mut && !path.iter().any(|p| matches!(p, Proj::Deref)) {
            if let Root::Cell(c) = root {
                seed.tracked_mut_cell[r] = Some((*c, false));
            }
        }
        if let Some(af) = view_adt_field_origin(func, table, root, path) {
            seed.field_state[r] = AliasState::Exact(af);
        } else if let Root::Value(rv) = root {
            if is_same_field_reborrow(func, table, *rv, path) {
                seed.cell_state[r] = AliasState::Bot;
                seed.val_state[r] = AliasState::Bot;
                seed.field_state[r] = AliasState::Bot;
            } else if tuple_elem_reborrow_index(func, table, *rv, path).is_some() {
                seed.field_state[r] = AliasState::Bot;
            }
        }
    }
}

fn seed_alias_states(func: &Func, table: &TypeTable, rpo_blocks: &[RBlockId]) -> AliasSeedState {
    let n_vals = func.values.len();
    // Start every non-propagating SSA value at `Top` so mixed block-parameter merges
    // (`phi(field_view, non_view)`) always collapse conservatively to `Top`.
    let mut seed = AliasSeedState {
        cell_state: vec![AliasState::Top; n_vals],
        val_state: vec![AliasState::Top; n_vals],
        field_state: vec![AliasState::Top; n_vals],
        tracked_mut_cell: vec![None; n_vals],
        tracked_mut_val: vec![None; n_vals],
        op_defs: vec![None; n_vals],
        set_field_mutated: vec![false; n_vals],
    };

    // Block parameters (excluding entry function parameters) start at `Bot` and join over all
    // incoming reachable edges.
    for &b_id in rpo_blocks {
        if b_id == RBlockId(0) {
            continue;
        }
        if let Some(block) = func.blocks.get(b_id) {
            for &p in &block.params {
                let pi = p.0 as usize;
                seed.cell_state[pi] = AliasState::Bot;
                seed.val_state[pi] = AliasState::Bot;
                seed.field_state[pi] = AliasState::Bot;
            }
        }
    }

    for &b_id in rpo_blocks {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for (op_idx, op) in block.all_ops().enumerate() {
            if let OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } = &op.kind {
                if let Some(slot) = seed.set_field_mutated.get_mut(base.0 as usize) {
                    *slot = true;
                }
            }
            let Some(res) = op.result else { continue };
            let r = res.0 as usize;
            seed.op_defs[r] = Some((b_id, op_idx));
            match &op.kind {
                OpKind::BorrowView {
                    root,
                    path,
                    mutable,
                } => seed_view_op(func, table, r, root, path, *mutable, &mut seed),
                OpKind::RawView { root, path, .. } => {
                    seed_view_op(func, table, r, root, path, true, &mut seed);
                }
                OpKind::Copy(_) | OpKind::Move(_) => {
                    seed.cell_state[r] = AliasState::Bot;
                    seed.val_state[r] = AliasState::Bot;
                    seed.field_state[r] = AliasState::Bot;
                }
                OpKind::Cast { kind, from, to, .. } => {
                    if matches!(
                        kind,
                        CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype
                    ) && peel_ptr_pointee(table, *from)
                        .is_some_and(|fp| Some(fp) == peel_ptr_pointee(table, *to))
                    {
                        seed.cell_state[r] = AliasState::Bot;
                        seed.val_state[r] = AliasState::Bot;
                        seed.field_state[r] = AliasState::Bot;
                    }
                }
                // All other ops stay at conservative `Top` for empty-path alias / field-view.
                OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    seed
}

fn propagate_alias_pair(dst: usize, src: usize, seed: &mut AliasSeedState) -> bool {
    let mut changed = false;
    let cs = seed.cell_state[src];
    let vs = seed.val_state[src];
    let fs = seed.field_state[src];
    changed |= seed.cell_state[dst].join(cs);
    changed |= seed.val_state[dst].join(vs);
    changed |= seed.field_state[dst].join(fs);
    if seed.tracked_mut_cell[dst].is_none() && seed.tracked_mut_cell[src].is_some() {
        seed.tracked_mut_cell[dst] = seed.tracked_mut_cell[src];
        changed = true;
    }
    if seed.tracked_mut_val[dst].is_none() && seed.tracked_mut_val[src].is_some() {
        seed.tracked_mut_val[dst] = seed.tracked_mut_val[src];
        changed = true;
    }
    changed
}

/// Closes empty-path aliases and `view_field` to exact convergence across `Copy`/`Move`,
/// same-pointee pointer casts, `[Proj::Deref]` reborrows, and SSA block-parameter edges.
fn close_alias_fixpoint(
    func: &Func,
    table: &TypeTable,
    reached: &BTreeSet<RBlockId>,
    rpo_blocks: &[RBlockId],
    seed: &mut AliasSeedState,
) {
    loop {
        let mut changed = false;
        for &b_id in rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                let r = res.0 as usize;
                let src_opt = if let OpKind::Copy(v) | OpKind::Move(v) = &op.kind {
                    Some(*v)
                } else if let OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                    v,
                    from,
                    to,
                } = &op.kind
                {
                    peel_ptr_pointee(table, *from)
                        .is_some_and(|fp| Some(fp) == peel_ptr_pointee(table, *to))
                        .then_some(*v)
                } else if let OpKind::BorrowView {
                    root: Root::Value(rv),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(rv),
                    path,
                    ..
                } = &op.kind
                {
                    (is_same_field_reborrow(func, table, *rv, path)
                        && view_adt_field_origin(func, table, &Root::Value(*rv), path).is_none())
                    .then_some(*rv)
                } else {
                    None
                };
                if let Some(v) = src_opt {
                    changed |= propagate_alias_pair(r, v.0 as usize, seed);
                } else if let OpKind::BorrowView {
                    root: Root::Value(rv),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(rv),
                    path,
                    ..
                } = &op.kind
                {
                    if view_adt_field_origin(func, table, &Root::Value(*rv), path).is_none() {
                        if let Some(elem) = tuple_elem_reborrow_index(func, table, *rv, path) {
                            let lifted = match seed.field_state[rv.0 as usize] {
                                AliasState::Bot => AliasState::Bot,
                                AliasState::Exact(AdtField {
                                    base,
                                    tuple_elem: None,
                                }) => AliasState::Exact(AdtField::with_tuple_elem(base, elem)),
                                AliasState::Exact(_) | AliasState::Top => AliasState::Top,
                            };
                            changed |= seed.field_state[r].join(lifted);
                        }
                    }
                }
            }
            for (target, edge_args) in block.term.edges() {
                if !reached.contains(&target) {
                    continue;
                }
                let Some(tblock) = func.blocks.get(target) else {
                    continue;
                };
                for (param, arg) in tblock.params.iter().zip(edge_args) {
                    changed |= propagate_alias_pair(param.0 as usize, arg.0 as usize, seed);
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Checks whether any mutable/raw view of a local cell or value escapes to an untracked op or
/// terminator (so `compute_func_ptr_prov` fails closed with `PtrProv::Top` on it).
fn scan_escaped_views(
    func: &Func,
    interns: &Interns,
    rpo_blocks: &[RBlockId],
    cell_alias: &[Option<CellId>],
    val_alias: &[Option<ValueId>],
    tracked_mut_cell: &[Option<(CellId, bool)>],
    tracked_mut_val: &[Option<ValueId>],
) -> (Vec<bool>, Vec<bool>) {
    let table = &interns.types;
    let mut cell_addr_escaped = vec![false; func.cells.len()];
    let mut val_addr_escaped = vec![false; func.values.len()];
    for &b_id in rpo_blocks {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        let mut mark_term_escape = |u: ValueId| {
            let is_mut_or_raw = func
                .ty(u)
                .is_some_and(|t| value::is_raw(table, t) || is_mut_ptr_or_ref(table, t));
            if let Some((c, _)) = tracked_mut_cell[u.0 as usize] {
                cell_addr_escaped[c.0 as usize] = true;
            } else if is_mut_or_raw {
                if let Some(c) = cell_alias[u.0 as usize] {
                    cell_addr_escaped[c.0 as usize] = true;
                }
            }
            if let Some(v) = tracked_mut_val[u.0 as usize] {
                val_addr_escaped[v.0 as usize] = true;
            } else if is_mut_or_raw {
                if let Some(v) = val_alias[u.0 as usize] {
                    val_addr_escaped[v.0 as usize] = true;
                }
            }
        };
        match &block.term {
            RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) => mark_term_escape(*u),
            RTerm::Switch { scrut, .. } => mark_term_escape(*scrut),
            RTerm::Goto(_)
            | RTerm::Return(None)
            | RTerm::Throw(None)
            | RTerm::Unreachable
            | RTerm::Invoke { .. } => {}
        }
        for op in block.all_ops() {
            for u in op.kind.uses() {
                let is_mut_or_raw = func
                    .ty(u)
                    .is_some_and(|t| value::is_raw(table, t) || is_mut_ptr_or_ref(table, t));
                let cell_info = tracked_mut_cell[u.0 as usize].or_else(|| {
                    is_mut_or_raw
                        .then(|| cell_alias[u.0 as usize].map(|c| (c, true)))
                        .flatten()
                });
                let val_info = tracked_mut_val[u.0 as usize]
                    .or_else(|| is_mut_or_raw.then(|| val_alias[u.0 as usize]).flatten());
                if cell_info.is_none() && val_info.is_none() {
                    continue;
                }
                if view_use_is_propagated_or_readonly(func, table, interns, op, u) {
                    continue;
                }
                let safe_empty_path_write = matches!(
                    &op.kind,
                    OpKind::StoreThrough { ptr, v } if *ptr == u && *v != u
                ) || matches!(
                    &op.kind,
                    OpKind::Intrinsic { name, args, .. }
                        if interns.str(*name) == Some("typed_swap_nonoverlapping")
                            && args.len() >= 2
                            && (args[0] == u || args[1] == u)
                            && !args[2..].contains(&u)
                );
                if let Some((c, is_empty_path)) = cell_info {
                    if !(safe_empty_path_write
                        && is_empty_path
                        && cell_alias[u.0 as usize] == Some(c))
                    {
                        cell_addr_escaped[c.0 as usize] = true;
                    }
                }
                if let Some(v) = val_info {
                    if !(safe_empty_path_write && val_alias[u.0 as usize] == Some(v)) {
                        val_addr_escaped[v.0 as usize] = true;
                    }
                }
            }
        }
    }
    (cell_addr_escaped, val_addr_escaped)
}

fn view_use_is_propagated_or_readonly(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op: &Op,
    u: ValueId,
) -> bool {
    let is_propagated = matches!(
        &op.kind,
        OpKind::Copy(x) | OpKind::Move(x) if *x == u && op.result.is_some()
    ) || matches!(
        &op.kind,
        OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
            v: x,
            from,
            to,
        } if *x == u
            && op.result.is_some()
            && peel_ptr_pointee(table, *from)
                .is_some_and(|fp| Some(fp) == peel_ptr_pointee(table, *to))
    ) || matches!(
        &op.kind,
        OpKind::BorrowView {
            root: Root::Value(rv),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(rv),
            path,
            ..
        } if *rv == u
            && op.result.is_some()
            && is_same_field_reborrow(func, table, *rv, path)
    );
    if is_propagated {
        return true;
    }
    matches!(
        &op.kind,
        OpKind::Deref(ptr) if *ptr == u
    ) || matches!(
        &op.kind,
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        }
    ) || matches!(
        &op.kind,
        OpKind::Intrinsic { name, args, .. }
            if matches!(interns.str(*name), Some("read_via_copy" | "volatile_load"))
                && args.first() == Some(&u)
                && !args[1..].contains(&u)
    )
}

struct FuncProvCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    info: &'a FnProvInfo,
    link_table: &'a BTreeMap<JsName, LinkItem>,
    policy: InterceptedOpPolicy,
    func_ret_prov: &'a BTreeMap<JsName, PtrProv>,
    pod_flat: Option<&'a PodFlatPlan>,
}

/// Intra-function pointer-provenance least-fixpoint solver over RPO reachable blocks of `func`,
/// iterated to exact convergence over the finite-height [`PtrProv`] [`Lattice`].
pub(super) fn compute_func_ptr_prov(
    func: &Func,
    interns: &Interns,
    info: &FnProvInfo,
    link_table: &BTreeMap<JsName, LinkItem>,
    policy: InterceptedOpPolicy,
    func_ret_prov: &BTreeMap<JsName, PtrProv>,
    pod_flat: Option<&PodFlatPlan>,
) -> (Vec<PtrProv>, Vec<PtrProv>, PtrProv) {
    let ctx = FuncProvCtx {
        func,
        interns,
        info,
        link_table,
        policy,
        func_ret_prov,
        pod_flat,
    };
    let mut val_prov = vec![PtrProv::bottom(); func.values.len()];
    let mut cell_prov = vec![PtrProv::bottom(); func.cells.len()];

    for (idx, param) in func.params().iter().enumerate() {
        val_prov[param.0 as usize] = PtrProv::param(idx);
    }
    for (ci, &escaped) in info.cell_addr_escaped.iter().enumerate() {
        if escaped {
            cell_prov[ci] = PtrProv::Top;
        }
    }
    for (vi, &escaped) in info.val_addr_escaped.iter().enumerate() {
        if escaped {
            val_prov[vi] = PtrProv::Top;
        }
    }

    loop {
        let mut changed = false;
        for &b_id in &info.rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                changed |= apply_prov_store_effect(&ctx, op, &mut val_prov, &mut cell_prov);
                if let Some(res) = op.result {
                    let next = eval_op_prov(&ctx, op, &val_prov, &cell_prov);
                    if val_prov[res.0 as usize].join(&next) {
                        changed = true;
                    }
                }
            }
            for (target, edge_args) in block.term.edges() {
                let Some(tblock) = func.blocks.get(target) else {
                    continue;
                };
                for (param, arg) in tblock.params.iter().zip(edge_args) {
                    let p = val_prov[arg.0 as usize].clone();
                    if val_prov[param.0 as usize].join(&p) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut ret_prov = PtrProv::bottom();
    for &b_id in &info.rpo_blocks {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        if let RTerm::Return(ret) = &block.term {
            match ret {
                Some(v) => {
                    ret_prov.join(&val_prov[v.0 as usize]);
                }
                None => {
                    ret_prov.join(&PtrProv::const_or_dangling());
                }
            }
        }
    }
    (val_prov, cell_prov, ret_prov)
}

fn apply_prov_store_effect(
    ctx: &FuncProvCtx<'_>,
    op: &Op,
    val_prov: &mut [PtrProv],
    cell_prov: &mut [PtrProv],
) -> bool {
    let table = &ctx.interns.types;
    let cell_alias = &ctx.info.cell_alias;
    let val_alias = &ctx.info.val_alias;
    let view_field = &ctx.info.view_field;
    let mut changed = false;
    match &op.kind {
        OpKind::CellStore { cell, v } => {
            let p = val_prov[v.0 as usize].clone();
            changed |= cell_prov[cell.0 as usize].join(&p);
        }
        OpKind::StoreThrough { ptr, v } => {
            if let Some(c) = cell_alias[ptr.0 as usize] {
                let p = val_prov[v.0 as usize].clone();
                changed |= cell_prov[c.0 as usize].join(&p);
            }
            if let Some(base) = val_alias[ptr.0 as usize] {
                let p = val_prov[v.0 as usize].clone();
                changed |= val_prov[base.0 as usize].join(&p);
            }
        }
        OpKind::Intrinsic { name, args, .. } => {
            if ctx.interns.str(*name) == Some("typed_swap_nonoverlapping") && args.len() >= 2 {
                let pointee_prov = |ptr: ValueId, cp: &[PtrProv], vp: &[PtrProv]| -> PtrProv {
                    if let Some(af) = view_field[ptr.0 as usize] {
                        PtrProv::field(af)
                    } else if let Some(c) = cell_alias[ptr.0 as usize] {
                        cp[c.0 as usize].clone()
                    } else if let Some(v) = val_alias[ptr.0 as usize] {
                        vp[v.0 as usize].clone()
                    } else {
                        PtrProv::Top
                    }
                };
                let pa = pointee_prov(args[0], cell_prov, val_prov);
                let pb = pointee_prov(args[1], cell_prov, val_prov);
                if let Some(c) = cell_alias[args[0].0 as usize] {
                    changed |= cell_prov[c.0 as usize].join(&pb);
                }
                if let Some(v) = val_alias[args[0].0 as usize] {
                    changed |= val_prov[v.0 as usize].join(&pb);
                }
                if let Some(c) = cell_alias[args[1].0 as usize] {
                    changed |= cell_prov[c.0 as usize].join(&pa);
                }
                if let Some(v) = val_alias[args[1].0 as usize] {
                    changed |= val_prov[v.0 as usize].join(&pa);
                }
            }
        }
        OpKind::SetField { base, v, .. } => {
            if let Some(base_ty) = ctx.func.ty(*base) {
                if is_single_field_wrapper(table, base_ty) {
                    let p = val_prov[v.0 as usize].clone();
                    changed |= val_prov[base.0 as usize].join(&p);
                }
            }
        }
        // Other ops do not directly write into tracked local cells or single-field wrapper values
        // (escaped mutable/raw views already poisoned `cell_prov`/`val_prov` to `PtrProv::Top`).
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Call { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => {}
    }
    changed
}

fn eval_op_prov(
    ctx: &FuncProvCtx<'_>,
    op: &Op,
    val_prov: &[PtrProv],
    cell_prov: &[PtrProv],
) -> PtrProv {
    let table = &ctx.interns.types;
    let info = ctx.info;
    match &op.kind {
        OpKind::Const(_) => PtrProv::const_or_dangling(),
        OpKind::Copy(v) | OpKind::Move(v) => val_prov[v.0 as usize].clone(),
        OpKind::CellLoad(c) => cell_prov[c.0 as usize].clone(),
        OpKind::Deref(ptr) => {
            if let Some(af) = info.view_field[ptr.0 as usize] {
                PtrProv::field(af)
            } else if let Some(c) = info.cell_alias[ptr.0 as usize] {
                cell_prov[c.0 as usize].clone()
            } else if let Some(v) = info.val_alias[ptr.0 as usize] {
                val_prov[v.0 as usize].clone()
            } else {
                PtrProv::Top
            }
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            if let Some(base_ty) = ctx.func.ty(*base) {
                if let Some((target, is_single_wrapper)) =
                    adt_target_and_single_field(table, base_ty, *variant)
                {
                    let af = make_adt_field(target, *variant, *field);
                    if matches!(target, AdtTarget::Union(_)) && !is_single_wrapper {
                        if trace_union_active_field(ctx.func, info, *base)
                            .is_some_and(|active| active != *field)
                        {
                            PtrProv::Top
                        } else {
                            af.map_or(PtrProv::Top, PtrProv::field)
                        }
                    } else if is_single_wrapper {
                        if val_prov[base.0 as usize].is_non_empty_finite() {
                            val_prov[base.0 as usize].clone()
                        } else {
                            af.map_or(PtrProv::Top, PtrProv::field)
                        }
                    } else if matches!(target, AdtTarget::Enum(_)) {
                        if let Some(f_val) =
                            trace_immutable_aggregate_field(ctx.func, info, *base, *variant, *field)
                        {
                            val_prov[f_val.0 as usize].clone()
                        } else {
                            af.map_or(PtrProv::Top, PtrProv::field)
                        }
                    } else {
                        af.map_or(PtrProv::Top, PtrProv::field)
                    }
                } else if variant.is_none()
                    && table.peeled(base_ty) == base_ty
                    && matches!(value::kind(table, base_ty), Some(TypeKind::Tuple(_)))
                {
                    resolve_tuple_elem_prov(ctx.func, table, info, val_prov, *base, *field, 0)
                } else {
                    val_prov[base.0 as usize].clone()
                }
            } else {
                PtrProv::Top
            }
        }
        OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
            let base_prov = match root {
                Root::Cell(c) => &cell_prov[c.0 as usize],
                Root::Value(v) => &val_prov[v.0 as usize],
            };
            if path.first() == Some(&Proj::Deref)
                && !path[1..].iter().any(|p| matches!(p, Proj::Deref))
            {
                let no_field_proj = !path[1..]
                    .iter()
                    .any(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. }));
                if no_field_proj || base_prov.is_pure_const() {
                    base_prov.clone()
                } else {
                    PtrProv::Top
                }
            } else {
                PtrProv::Top
            }
        }
        OpKind::SliceView { ptr, .. } => val_prov[ptr.0 as usize].clone(),
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            ..
        } => val_prov[l.0 as usize].clone(),
        OpKind::Binary { l, r, .. } => {
            if val_prov[l.0 as usize].is_pure_const() && val_prov[r.0 as usize].is_pure_const() {
                PtrProv::const_or_dangling()
            } else {
                PtrProv::Top
            }
        }
        OpKind::Unary { v, .. } => {
            if val_prov[v.0 as usize].is_pure_const() {
                PtrProv::const_or_dangling()
            } else {
                PtrProv::Top
            }
        }
        OpKind::Aggregate { fields, .. } => {
            let non_zst: Vec<ValueId> = fields
                .iter()
                .copied()
                .filter(|f| ctx.func.ty(*f).is_none_or(|t| !table.is_zst(t)))
                .collect();
            if non_zst.is_empty() {
                PtrProv::const_or_dangling()
            } else {
                let mut acc = PtrProv::bottom();
                for f in non_zst {
                    acc.join(&val_prov[f.0 as usize]);
                }
                acc
            }
        }
        OpKind::Cast {
            kind, v, from, to, ..
        } => {
            if is_wide_to_byte_scale_cast(table, ctx.pod_flat, *kind, *from, *to) {
                PtrProv::scaled_from(&val_prov[v.0 as usize])
            } else if matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion) {
                val_prov[v.0 as usize].clone()
            } else if *kind == CastKind::Transmute {
                if peel_ptr_pointee(table, *from).is_some()
                    && peel_ptr_pointee(table, *to).is_some()
                {
                    val_prov[v.0 as usize].clone()
                } else if val_prov[v.0 as usize].is_pure_const() {
                    PtrProv::const_or_dangling()
                } else if is_fieldless_enum_to_thin_raw_ptr(table, *from, *to) {
                    PtrProv::no_prov_dangling()
                } else {
                    PtrProv::Top
                }
            } else if matches!(
                kind,
                CastKind::PointerWithExposedProvenance
                    | CastKind::IntToInt
                    | CastKind::PointerExposeProvenance
            ) && val_prov[v.0 as usize].is_pure_const()
            {
                PtrProv::const_or_dangling()
            } else {
                PtrProv::Top
            }
        }
        OpKind::Intrinsic { name, args, .. } => {
            if let Some(iname) = ctx.interns.str(*name) {
                match iname {
                    "offset" | "arith_offset" | "ptr_mask" => args
                        .first()
                        .map_or(PtrProv::Top, |a| val_prov[a.0 as usize].clone()),
                    "read_via_copy" | "volatile_load" => args
                        .first()
                        .and_then(|a| info.view_field[a.0 as usize])
                        .map_or(PtrProv::Top, PtrProv::field),
                    _ => PtrProv::Top,
                }
            } else {
                PtrProv::Top
            }
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if is_intercepted_tier_a_call(semantic, callee, ctx.interns, ctx.link_table, ctx.policy)
            {
                PtrProv::Top
            } else {
                match callee {
                    RCallee::Direct { link_name, .. } => {
                        if let Some(s) = ctx.interns.str(*link_name) {
                            if is_raw_alloc_producer_shim(s) {
                                PtrProv::raw_alloc()
                            } else if let Some(ret) = ctx.func_ret_prov.get(s) {
                                ret.substitute_params(args, val_prov)
                            } else {
                                PtrProv::Top
                            }
                        } else {
                            PtrProv::Top
                        }
                    }
                    RCallee::Foreign { symbol, .. } => {
                        if ctx
                            .interns
                            .str(*symbol)
                            .is_some_and(is_raw_alloc_producer_shim)
                        {
                            PtrProv::raw_alloc()
                        } else {
                            PtrProv::Top
                        }
                    }
                    RCallee::Indirect { .. }
                    | RCallee::Virtual { .. }
                    | RCallee::Runtime { .. }
                    | RCallee::Nop => PtrProv::Top,
                }
            }
        }
        // Fail closed to `Top` for every other value-producing or effect-only op.
        OpKind::Repeat { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellStore { .. }
        | OpKind::StoreThrough { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => PtrProv::Top,
    }
}

pub(super) fn is_single_field_wrapper(table: &TypeTable, ty: TypeId) -> bool {
    if table.peeled(ty) != ty {
        return true;
    }
    if let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
        ..
    }) = value::kind(table, ty)
    {
        fields.iter().filter(|f| !table.is_zst(f.ty)).count() == 1
    } else {
        false
    }
}

/// Whether unpeeled `ty` is a single-non-ZST-field struct wrapper (excluding unions).
pub(super) fn is_single_field_struct_wrapper(table: &TypeTable, ty: TypeId) -> bool {
    if let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = value::kind(table, ty)
    {
        fields.iter().filter(|f| !table.is_zst(f.ty)).count() == 1
    } else {
        false
    }
}

/// Returns `(target, is_single_non_zst_field_wrapper)` if unpeeled `ty` is a concrete
/// (non-transparently-peeled) struct, explicitly-variant-indexed enum, or union whose JIR `field`
/// indices address `target`'s own fields.
///
/// Returns `None` when `table.peeled(ty) != ty`: JIR `Aggregate`/`Field`/`SetField`/`Proj::Field`
/// indices on a transparent wrapper (e.g. `HashMap<K, V, ZstHasher>` whose peeled type is
/// `RawTableInner`) index the wrapper's own fields, never the peeled inner ADT's fields.
pub(super) fn adt_target_and_single_field(
    table: &TypeTable,
    ty: TypeId,
    variant: Option<u32>,
) -> Option<(AdtTarget, bool)> {
    if table.peeled(ty) != ty {
        return None;
    }
    let TypeKind::Adt { def, kind, .. } = value::kind(table, ty)? else {
        return None;
    };
    match kind {
        AdtKind::Struct { fields, .. } => {
            if variant.is_some() {
                return None;
            }
            let non_zst_count = fields.iter().filter(|f| !table.is_zst(f.ty)).count();
            Some((AdtTarget::Struct(*def), non_zst_count == 1))
        }
        AdtKind::Enum { .. } => variant.is_some().then_some((AdtTarget::Enum(ty), false)),
        AdtKind::Union { fields, .. } => {
            if variant.is_some() {
                return None;
            }
            let non_zst_count = fields.iter().filter(|f| !table.is_zst(f.ty)).count();
            Some((AdtTarget::Union(ty), non_zst_count == 1))
        }
        AdtKind::Opaque => None,
    }
}

pub(super) fn make_adt_field_base(
    target: AdtTarget,
    variant: Option<u32>,
    field: u32,
) -> Option<AdtFieldBase> {
    match (target, variant) {
        (AdtTarget::Struct(def), None) => Some(AdtFieldBase::Struct(def, field)),
        (AdtTarget::Enum(ty), Some(v)) => Some(AdtFieldBase::Enum(ty, v, field)),
        (AdtTarget::Union(ty), None) => Some(AdtFieldBase::Union(ty, field)),
        (AdtTarget::Struct(_) | AdtTarget::Union(_), Some(_)) | (AdtTarget::Enum(_), None) => None,
    }
}

pub(super) fn make_adt_field(
    target: AdtTarget,
    variant: Option<u32>,
    field: u32,
) -> Option<AdtField> {
    make_adt_field_base(target, variant, field).map(AdtField::plain)
}

/// Resolves the struct, enum-variant, or union `(adt_def, variant, field_idx[, tuple_elem])`
/// read by dereferencing a `BorrowView`/`RawView`, stepping past trailing single-non-ZST-field
/// wrapper fields (e.g. `NonNull::pointer`) and tracking one tuple element projection on tuple
/// ADT fields (e.g. `union.heap.0`).
pub(super) fn view_adt_field_origin(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> Option<AdtField> {
    let mut cur = func.root_ty(*root)?;
    let mut origin: Option<AdtField> = None;
    let mut downcast: Option<u32> = None;
    for proj in path {
        match proj {
            Proj::Deref => {
                origin = None;
                downcast = None;
                cur = value::pointee_of(table, table.peeled(cur))?;
            }
            Proj::Downcast { variant } => {
                origin = None;
                downcast = Some(*variant);
            }
            Proj::Field { field, ty } => {
                if table.peeled(cur) != cur {
                    if table.is_zst(*ty) {
                        origin = None;
                    }
                } else if let Some((target, is_single_wrapper)) =
                    adt_target_and_single_field(table, cur, downcast)
                {
                    if !(origin.is_some() && is_single_wrapper) {
                        origin = make_adt_field(target, downcast, *field);
                    }
                } else if downcast.is_none()
                    && matches!(value::kind(table, cur), Some(TypeKind::Tuple(_)))
                {
                    origin = if let Some(AdtField {
                        base,
                        tuple_elem: None,
                    }) = origin
                    {
                        Some(AdtField::with_tuple_elem(base, *field))
                    } else {
                        None
                    };
                } else {
                    origin = None;
                }
                downcast = None;
                cur = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                origin = None;
                downcast = None;
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, table.peeled(cur))
                else {
                    return None;
                };
                cur = *element;
            }
            Proj::Subslice { .. } => {
                origin = None;
                downcast = None;
            }
        }
    }
    origin
}

/// Classifies whether `path` from `root` crosses any isolated ADT field in `targets`,
/// distinguishing whole-tuple views (`&mut union.heap`) from exact tuple-element views
/// (`&mut union.heap.0`) so disjoint sibling tuple elements (`&mut union.heap.1`) stay unflagged.
pub(super) fn place_crosses_any_adt_field(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
    targets: &BTreeSet<AdtField>,
) -> IsolatedFieldView {
    let Some(mut cur) = func.root_ty(*root) else {
        return IsolatedFieldView::None;
    };
    let mut downcast: Option<u32> = None;
    let mut idx = 0usize;
    while idx < path.len() {
        match &path[idx] {
            Proj::Deref => {
                downcast = None;
                let Some(pt) = value::pointee_of(table, table.peeled(cur)) else {
                    return IsolatedFieldView::None;
                };
                cur = pt;
            }
            Proj::Downcast { variant } => {
                downcast = Some(*variant);
            }
            Proj::Field { field, ty } => {
                if let Some((target, _)) = adt_target_and_single_field(table, cur, downcast) {
                    if let Some(base) = make_adt_field_base(target, downcast, *field) {
                        let plain = AdtField::plain(base);
                        if targets.contains(&plain) {
                            return IsolatedFieldView::Exact(plain);
                        }
                        if matches!(
                            value::kind(table, table.peeled(*ty)),
                            Some(TypeKind::Tuple(_))
                        ) {
                            let has_tuple_target = targets
                                .iter()
                                .any(|t| t.base == base && t.tuple_elem.is_some());
                            if has_tuple_target {
                                if let Some(Proj::Field {
                                    field: elem,
                                    ty: elem_ty,
                                }) = path.get(idx + 1)
                                {
                                    let sub = AdtField::with_tuple_elem(base, *elem);
                                    if targets.contains(&sub) {
                                        return IsolatedFieldView::Exact(sub);
                                    }
                                    downcast = None;
                                    cur = *elem_ty;
                                    idx += 2;
                                    continue;
                                }
                                return IsolatedFieldView::WholeTuple(base);
                            }
                        }
                    }
                }
                downcast = None;
                cur = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                downcast = None;
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, table.peeled(cur))
                else {
                    return IsolatedFieldView::None;
                };
                cur = *element;
            }
            Proj::Subslice { .. } => {
                downcast = None;
            }
        }
        idx += 1;
    }
    IsolatedFieldView::None
}

pub(super) fn ty_matches_target(table: &TypeTable, cur: TypeId, target: AdtTarget) -> bool {
    let peeled = table.peeled(cur);
    match target {
        AdtTarget::Struct(def_target) => matches!(
            value::kind(table, peeled),
            Some(TypeKind::Adt { def, .. }) if *def == def_target
        ),
        AdtTarget::Enum(ty_target) | AdtTarget::Union(ty_target) => peeled == ty_target,
    }
}

/// Conservative over-approximation of `emit/places.rs::try_emit_union_field_pun`: returns `true`
/// whenever a dynamic `OpKind::Field` read of `dst_ty` on a multi-field union could reinterpret
/// another active non-ZST field `other_ty` via `try_transmute`.
pub(super) fn may_union_field_pun(table: &TypeTable, other_ty: TypeId, dst_ty: TypeId) -> bool {
    let op = table.peeled(other_ty);
    let dp = table.peeled(dst_ty);
    if op == dp {
        return true;
    }
    let (Some(os), Some(ds)) = (value::size_of(table, op), value::size_of(table, dp)) else {
        return true;
    };
    if os != ds {
        return false;
    }
    let is_multi_array = |ty: TypeId| {
        matches!(
            value::kind(table, ty),
            Some(TypeKind::Array { length, .. }) if *length != 1
        )
    };
    let is_non_fat_struct_or_tuple = |ty: TypeId| {
        matches!(
            value::kind(table, ty),
            Some(
                TypeKind::Tuple(_)
                    | TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    }
            )
        )
    };
    // `try_transmute` never converts a multi-element `[T; N]` (`N != 1`) to a pointer-bearing
    // struct/tuple (neither `transmute_structural_aggregate`, `transmute_fat_ptr_aggregate`, nor
    // `pod_transmute` matches).
    !(is_multi_array(op)
        && is_non_fat_struct_or_tuple(dp)
        && crate::analysis::heap::addr_free::ty_may_contain_ptr(table, dp))
}

pub(super) fn ty_contains_adt_by_value(table: &TypeTable, ty: TypeId, target: AdtTarget) -> bool {
    let mut found = false;
    table.visit_types(
        ty,
        mires_object::jir::types::TypeWalk::ByValue,
        &mut |cur| {
            if !found && ty_matches_target(table, cur, target) {
                found = true;
            }
        },
    );
    found
}

pub(super) fn ty_mentions_adt(table: &TypeTable, ty: TypeId, target: AdtTarget) -> bool {
    let mut found = false;
    table.visit_types(
        ty,
        mires_object::jir::types::TypeWalk::ThroughPointers,
        &mut |cur| {
            if !found && ty_matches_target(table, cur, target) {
                found = true;
            }
        },
    );
    found
}

pub(super) fn is_mut_ptr_or_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(
            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { mutable: true, .. }
        )
    )
}

pub(super) fn is_intercepted_tier_a_call(
    semantic: &CallSemantic,
    callee: &RCallee,
    interns: &Interns,
    link_table: &BTreeMap<JsName, LinkItem>,
    policy: InterceptedOpPolicy,
) -> bool {
    if let CallSemantic::Standard(op) = semantic {
        if policy.is_dead_hook_item(*op) {
            return true;
        }
    }
    if let RCallee::Direct { link_name, .. } = callee {
        if let Some(target_item) = interns.str(*link_name).and_then(|s| link_table.get(s)) {
            if item_std_op(Some(target_item)).is_some_and(|op| policy.is_dead_hook_item(op)) {
                return true;
            }
        }
    }
    false
}

/// Three-state lattice for intra-function alias / field-view propagation across SSA edges
/// (`Copy`, `Move`, same-pointee casts, `[Proj::Deref]` reborrows, and block parameters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AliasState<T: Copy + Eq> {
    Bot,
    Exact(T),
    Top,
}

impl<T: Copy + Eq> AliasState<T> {
    fn join(&mut self, other: Self) -> bool {
        match (*self, other) {
            (Self::Top, Self::Bot | Self::Exact(_) | Self::Top)
            | (Self::Bot | Self::Exact(_), Self::Bot) => false,
            (Self::Bot, x @ (Self::Exact(_) | Self::Top)) => {
                *self = x;
                true
            }
            (Self::Exact(a), Self::Exact(b)) => {
                if a == b {
                    false
                } else {
                    *self = Self::Top;
                    true
                }
            }
            (Self::Exact(_), Self::Top) => {
                *self = Self::Top;
                true
            }
        }
    }

    const fn into_option(self) -> Option<T> {
        match self {
            Self::Exact(x) => Some(x),
            Self::Bot | Self::Top => None,
        }
    }
}

/// Whether `path` on a pointer `rv` is a reborrow (`[Proj::Deref]`) or steps only through
/// single-non-ZST-field wrapper fields (e.g. `&mut (*r).pointer` on `NonNull<u8>`).
pub(super) fn is_same_field_reborrow(
    func: &Func,
    table: &TypeTable,
    rv: ValueId,
    path: &[Proj],
) -> bool {
    let Some((Proj::Deref, rest)) = path.split_first() else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    let Some(mut cur) = func
        .ty(rv)
        .and_then(|t| value::pointee_of(table, table.peeled(t)))
    else {
        return false;
    };
    for proj in rest {
        let Proj::Field { ty, .. } = proj else {
            return false;
        };
        if !is_single_field_struct_wrapper(table, cur) {
            return false;
        }
        cur = *ty;
    }
    true
}

/// If `path` on a pointer `rv` whose pointee is a `TypeKind::Tuple` projects `[Proj::Deref,
/// Proj::Field { field: elem, .. }, ...]` with only single-non-ZST-field struct wrappers after
/// the tuple element, returns `Some(elem)`.
pub(super) fn tuple_elem_reborrow_index(
    func: &Func,
    table: &TypeTable,
    rv: ValueId,
    path: &[Proj],
) -> Option<u32> {
    let (Proj::Deref, rest) = path.split_first()? else {
        return None;
    };
    let (Proj::Field { field: elem, ty }, tail) = rest.split_first()? else {
        return None;
    };
    let pt = func
        .ty(rv)
        .and_then(|t| value::pointee_of(table, table.peeled(t)))?;
    if !matches!(
        value::kind(table, table.peeled(pt)),
        Some(TypeKind::Tuple(_))
    ) {
        return None;
    }
    let mut cur = *ty;
    for proj in tail {
        let Proj::Field { ty: next_ty, .. } = proj else {
            return None;
        };
        if !is_single_field_struct_wrapper(table, cur) {
            return None;
        }
        cur = *next_ty;
    }
    Some(*elem)
}

/// Traces `v` through `Copy`/`Move` (refusing any value mutated in-place by `SetField`) to check
/// whether it was constructed by a union `OpKind::Aggregate` with a statically known `active_field`.
pub(super) fn trace_union_active_field(
    func: &Func,
    info: &FnProvInfo,
    mut v: ValueId,
) -> Option<u32> {
    for _ in 0..8 {
        if info
            .set_field_mutated
            .get(v.0 as usize)
            .copied()
            .unwrap_or(true)
        {
            return None;
        }
        let (bb, oi) = info.op_defs.get(v.0 as usize).copied().flatten()?;
        if let OpKind::Copy(x) | OpKind::Move(x) = &func.blocks[bb].op(oi)?.kind {
            v = *x;
        } else if let OpKind::Aggregate {
            active_field: Some(active),
            ..
        } = &func.blocks[bb].op(oi)?.kind
        {
            return Some(*active);
        } else {
            return None;
        }
    }
    None
}

/// Traces `base` through `Copy`/`Move` (refusing any value mutated in-place by
/// `SetField`/`SetDiscriminant` or whose mutable/raw address escaped) to a local
/// `OpKind::Aggregate` with `active_field: None` and matching variant, returning the operand
/// stored at `field`.
pub(super) fn trace_immutable_aggregate_field(
    func: &Func,
    info: &FnProvInfo,
    mut base: ValueId,
    variant: Option<u32>,
    field: u32,
) -> Option<ValueId> {
    for _ in 0..8 {
        if info
            .set_field_mutated
            .get(base.0 as usize)
            .copied()
            .unwrap_or(true)
            || info
                .val_addr_escaped
                .get(base.0 as usize)
                .copied()
                .unwrap_or(true)
        {
            return None;
        }
        let (bb, oi) = info.op_defs.get(base.0 as usize).copied().flatten()?;
        if let OpKind::Copy(x) | OpKind::Move(x) = &func.blocks[bb].op(oi)?.kind {
            base = *x;
        } else if let OpKind::Aggregate {
            variant: av,
            active_field: None,
            fields,
            ..
        } = &func.blocks[bb].op(oi)?.kind
        {
            if variant.is_none() || variant == Some(*av) {
                return fields.get(field as usize).copied();
            }
            return None;
        } else {
            return None;
        }
    }
    None
}

/// Refines a whole-tuple `PtrProv` by projecting tuple element `elem`: every `AdtField` with
/// `tuple_elem: None` becomes `tuple_elem: Some(elem)`; fails closed to `Top` if already sub-indexed.
pub(super) fn refine_prov_tuple_elem(prov: &PtrProv, elem: u32) -> PtrProv {
    match prov {
        PtrProv::Top => PtrProv::Top,
        PtrProv::Finite(known) => {
            let mut fields = BTreeSet::new();
            for &af in &known.fields {
                if af.tuple_elem.is_some() {
                    return PtrProv::Top;
                }
                fields.insert(AdtField::with_tuple_elem(af.base, elem));
            }
            let mut scaled_fields = BTreeSet::new();
            for &af in &known.scaled_fields {
                if af.tuple_elem.is_some() {
                    return PtrProv::Top;
                }
                scaled_fields.insert(AdtField::with_tuple_elem(af.base, elem));
            }
            PtrProv::Finite(KnownProv {
                flags: known.flags,
                fields,
                scaled_fields,
                params: known.params,
                scaled_params: known.scaled_params,
            })
        }
    }
}

/// Resolves the provenance of tuple element `elem` of `v` without mixing sibling tuple elements
/// (such as `len: usize` in `SmallVecData::heap: (NonNull<T>, usize)`). Fails closed to
/// `val_prov[v]` whenever `v` is mutated or does not trace cleanly to a tuple `Aggregate`/`Deref`.
pub(super) fn resolve_tuple_elem_prov(
    func: &Func,
    table: &TypeTable,
    info: &FnProvInfo,
    val_prov: &[PtrProv],
    v: ValueId,
    elem: u32,
    depth: u8,
) -> PtrProv {
    if depth >= 8
        || info
            .set_field_mutated
            .get(v.0 as usize)
            .copied()
            .unwrap_or(true)
    {
        return val_prov[v.0 as usize].clone();
    }
    if let Some((bb, oi)) = info.op_defs.get(v.0 as usize).copied().flatten() {
        if let Some(op) = func.blocks[bb].op(oi) {
            if let OpKind::Copy(x) | OpKind::Move(x) = &op.kind {
                return resolve_tuple_elem_prov(func, table, info, val_prov, *x, elem, depth + 1);
            } else if let OpKind::Aggregate {
                ty,
                active_field: None,
                fields,
                ..
            } = &op.kind
            {
                if matches!(
                    value::kind(table, table.peeled(*ty)),
                    Some(TypeKind::Tuple(_))
                ) {
                    return fields
                        .get(elem as usize)
                        .map_or(PtrProv::Top, |&f| val_prov[f.0 as usize].clone());
                }
            } else if let OpKind::Deref(ptr) = &op.kind {
                if let Some(AdtField {
                    base,
                    tuple_elem: None,
                }) = info.view_field[ptr.0 as usize]
                {
                    return PtrProv::field(AdtField::with_tuple_elem(base, elem));
                }
            }
        }
    }
    refine_prov_tuple_elem(&val_prov[v.0 as usize], elem)
}

pub(super) fn callee_is_raw_dealloc_or_realloc(callee: &RCallee, interns: &Interns) -> bool {
    match callee {
        RCallee::Direct { link_name, .. } => interns
            .str(*link_name)
            .is_some_and(is_raw_dealloc_or_realloc_shim),
        RCallee::Foreign { symbol, .. } => interns
            .str(*symbol)
            .is_some_and(is_raw_dealloc_or_realloc_shim),
        RCallee::Indirect { .. }
        | RCallee::Virtual { .. }
        | RCallee::Runtime { .. }
        | RCallee::Nop => false,
    }
}

/// Checks whether a value's provenance satisfies a sink constraint (`allow_scaled = false` for
/// `__rust_dealloc`/`__rust_realloc`/field-writes; `allow_scaled = true` for `unscale` byte
/// retypes). Records any required ADT fields and parameter demand bits; returns `Err(reason)` if
/// the provenance fails closed.
pub(super) fn check_prov_at_sink(
    prov: &PtrProv,
    allow_scaled: bool,
    caller_external: bool,
    required_fields: &mut BTreeSet<AdtField>,
    param_mask_out: &mut u64,
    context: &str,
) -> Result<(), String> {
    match prov {
        PtrProv::Top => Err(format!("{context}: Top provenance")),
        PtrProv::Finite(known) => {
            if !allow_scaled && known.has_scaled_top() {
                return Err(format!("{context}: scaled non-raw pointer"));
            }
            let effective_params = if allow_scaled {
                known.params
            } else {
                known.params | known.scaled_params
            };
            if effective_params != 0 && caller_external {
                return Err(format!("{context}: param on external/addr-taken fn"));
            }
            required_fields.extend(known.fields.iter().copied());
            if !allow_scaled {
                required_fields.extend(known.scaled_fields.iter().copied());
            }
            *param_mask_out |= effective_params;
            Ok(())
        }
    }
}
