//! Copy/clone elision, `PtrMetadata` CSE, single-store cell forwarding, and `ref -> raw -> ref`
//! round-trip elimination.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::repr::{Carrier, CellId, Dominators, Func, OpKind, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{CastKind, DropGlue, TypeId, UnaryOp};
use crate::jir::types::{NominalForm, TypeKind};
use crate::jir::TypeTable;
use crate::lower::fuse::{op_purity, Purity};

use super::super::cfg::Cfg;
use super::{substitute, CfgCache};

/// Rewrites redundant same-block chained `OpKind::Copy(v1)` into `OpKind::Move(v1)`.
///
/// When `v1` is a non-primitive (`needs_clone`) value with total syntactic use count `1`, defined
/// in the exact same basic block before `v2 = Copy(v1)`, and `v1` is already a uniquely-owned
/// fresh value (`Copy(_)` or `Aggregate` whose `needs_clone` fields are themselves single-use,
/// same-block, uniquely-owned fresh values, or `Move` of one), cloning `v1` again is redundant and
/// can never create an observable alias.
pub(super) fn elide_redundant_copies(func: &mut Func, table: &TypeTable) -> bool {
    let n_values = func.values.len();
    let mut total_uses = vec![0usize; n_values];
    for block in &func.blocks {
        block.for_each_use(|v| {
            if let Some(slot) = total_uses.get_mut(v.0 as usize) {
                *slot += 1;
            }
        });
    }

    let mut changed = false;
    let mut fresh_owned = vec![false; n_values];
    let mut def_in_block: Vec<Option<usize>> = vec![None; n_values];
    for (b_idx, block) in func.blocks.iter_mut().enumerate() {
        for op in &mut block.plain_ops {
            let Some(res) = op.result else {
                continue;
            };
            let res_def = func.values[res];
            def_in_block[res.0 as usize] = Some(b_idx);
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
                        && total_uses.get(v1_val.0 as usize).copied() == Some(1)
                        && def_in_block.get(v1_val.0 as usize).copied().flatten() == Some(b_idx)
                        && fresh_owned.get(v1_val.0 as usize).copied().unwrap_or(false);
                    if can_elide {
                        op.kind = OpKind::Move(v1_val);
                        changed = true;
                    }
                    // Either as a fresh `Copy` or a `Move` of an unaliased fresh value, `res` is fresh.
                    fresh_owned[res.0 as usize] = true;
                }
                OpKind::Move(v1) => {
                    if total_uses.get(v1.0 as usize).copied() == Some(1)
                        && def_in_block.get(v1.0 as usize).copied().flatten() == Some(b_idx)
                        && fresh_owned.get(v1.0 as usize).copied().unwrap_or(false)
                    {
                        fresh_owned[res.0 as usize] = true;
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: v1,
                    ..
                } => {
                    if total_uses.get(v1.0 as usize).copied() == Some(1)
                        && def_in_block.get(v1.0 as usize).copied().flatten() == Some(b_idx)
                        && fresh_owned.get(v1.0 as usize).copied().unwrap_or(false)
                    {
                        fresh_owned[res.0 as usize] = true;
                    }
                }
                OpKind::Repeat { v: elem, .. } => {
                    let elem_ty = func.values[*elem].ty;
                    if !table.needs_clone(elem_ty) || table.is_zst(elem_ty) {
                        fresh_owned[res.0 as usize] = true;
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
                            && total_uses.get(f.0 as usize).copied() == Some(1)
                            && def_in_block.get(f.0 as usize).copied().flatten() == Some(b_idx)
                            && fresh_owned.get(f.0 as usize).copied().unwrap_or(false)
                    });
                    if all_fields_fresh {
                        fresh_owned[res.0 as usize] = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Second pass: read-only non-mutated same-block `Copy(src)` forwarding.
    // When `res = Copy(src)` is only ever inspected inside the same block by `Discriminant(res)`
    // and scalar/non-clone `Field(res)` reads before any `Effect` op can mutate `src` (and before
    // `src` is moved), forward those reads directly to `src` so DCE deletes the redundant clone
    // (`Object.assign({}, opt)`) without moving `src`.
    for block in &mut func.blocks {
        let len = block.plain_ops.len();
        for i in 0..len {
            let (res, src) = match (block.plain_ops[i].result, &block.plain_ops[i].kind) {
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
            if expected_uses == 0 {
                continue;
            }
            let mut local_safe_uses = 0usize;
            let mut last_use_idx = i;
            let mut unsafe_found = false;
            for (offset, op) in block.plain_ops[i + 1..].iter().enumerate() {
                let mut uses_res = false;
                op.kind.for_each_use(|v| {
                    if v == res {
                        uses_res = true;
                    }
                });
                if uses_res {
                    let safe_read = match &op.kind {
                        OpKind::Discriminant(v) if *v == res => true,
                        OpKind::Field { base, .. } if *base == res => op
                            .result
                            .is_some_and(|r| !table.needs_clone(func.values[r].ty)),
                        _ => false,
                    };
                    if !safe_read {
                        unsafe_found = true;
                        break;
                    }
                    local_safe_uses += 1;
                    last_use_idx = i + 1 + offset;
                    if local_safe_uses == expected_uses {
                        break;
                    }
                }
                if matches!(op.kind, OpKind::Move(v) if v == src) {
                    unsafe_found = true;
                    break;
                }
                if matches!(op_purity(&op.kind), Purity::Effect)
                    && !matches!(op.kind, OpKind::Assert { .. })
                {
                    unsafe_found = true;
                    break;
                }
            }
            if !unsafe_found && local_safe_uses == expected_uses {
                for op in &mut block.plain_ops[i + 1..=last_use_idx] {
                    match &mut op.kind {
                        OpKind::Discriminant(v) if *v == res => *v = src,
                        OpKind::Field { base, .. } if *base == res => *base = src,
                        _ => {}
                    }
                }
                total_uses[res.0 as usize] = 0;
                total_uses[src.0 as usize] =
                    total_uses[src.0 as usize].saturating_add(local_safe_uses);
                changed = true;
            }
        }
    }
    changed
}

/// Deduplicates dominated `UnaryOp::PtrMetadata` reads of the same fat-pointer SSA value.
///
/// Fat-pointer metadata (slice length) is an immutable field of the SSA value itself, never
/// mutable heap memory. Reusing a dominating `PtrMetadata(v)` eliminates redundant `.length` /
/// `.len` reloads after inlining (e.g. `FullSlice` byte-string helpers).
pub(super) fn cse_ptr_metadata(func: &mut Func, table: &TypeTable, cfg: &mut CfgCache) -> bool {
    let n = func.values.len();
    let mut copy_of: Vec<Option<ValueId>> = vec![None; n];
    for block in &func.blocks {
        for op in block.all_ops() {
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
            if !doms.dominates(RBlockId(0), b2) {
                continue;
            }
            let mut best: Option<(RBlockId, usize, ValueId)> = None;
            for &(b1, idx1, v1) in list {
                if v1 == v2 {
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
    },
    Wrapped {
        root_raw: ValueId,
        src_ref: ValueId,
        src_ty: TypeId,
        pointee: TypeId,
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

fn has_ptr_roundtrip_cast(func: &Func) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            op.result.is_some()
                && matches!(
                    op.kind,
                    OpKind::Cast {
                        kind: CastKind::Transmute | CastKind::PtrToPtr,
                        ..
                    }
                )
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
                    kind: CastKind::Transmute | CastKind::PtrToPtr,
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
                    let (Some((from_pt, _, false)), Some((to_pt, _, true))) =
                        (table.ptr_info(*from), table.ptr_info(*to))
                    else {
                        continue;
                    };
                    let peeled_pt = table.peeled(from_pt);
                    if peeled_pt != table.peeled(to_pt) || !is_thin_indirect_pointee(table, from_pt)
                    {
                        continue;
                    }
                    state[res.0 as usize] = RoundtripLat::Known(PtrProv::RawOf {
                        root_raw: res,
                        src_ref: *src,
                        src_ty: *from,
                        pointee: peeled_pt,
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
                            }) => RoundtripLat::Known(PtrProv::Wrapped {
                                root_raw,
                                src_ref,
                                src_ty,
                                pointee,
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
                            }) if table.ptr_info(func.values[res].ty).is_some_and(
                                |(pt, _, is_raw)| is_raw && table.peeled(pt) == pointee,
                            ) =>
                            {
                                RoundtripLat::Known(PtrProv::RawOf {
                                    root_raw,
                                    src_ref,
                                    src_ty,
                                    pointee,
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
                        kind: CastKind::Transmute | CastKind::PtrToPtr,
                        v: u,
                        to,
                        ..
                    } if *u == used => match (used_prov, op.result) {
                        (
                            PtrProv::RawOf {
                                src_ref,
                                src_ty,
                                pointee,
                                ..
                            },
                            Some(res),
                        ) if func.values[res].carrier == Carrier::Baseline
                            && table.ptr_info(*to).is_some_and(|(to_pt, _, is_raw)| {
                                !is_raw && table.peeled(to_pt) == pointee
                            })
                            && dominates_op(src_ref, block.id, op_idx) =>
                        {
                            let new_kind = if src_ty == *to {
                                OpKind::Copy(src_ref)
                            } else {
                                OpKind::Cast {
                                    kind: CastKind::Subtype,
                                    v: src_ref,
                                    from: src_ty,
                                    to: *to,
                                }
                            };
                            consumers.push((b_id, op_idx, root, new_kind));
                            true
                        }
                        _ => false,
                    },
                    OpKind::Deref(u) if *u == used => match (used_prov, op.result) {
                        (
                            PtrProv::RawOf {
                                src_ref, src_ty, ..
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
