//! Copy/clone elision, `PtrMetadata` CSE, single-store cell forwarding, and `ref -> raw -> ref`
//! round-trip elimination.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::repr::{
    Carrier, CellId, Dominators, Func, OpKind, Proj, RBlockId, RTerm, Root, ValueId,
};
use crate::jir::semantic::{CastKind, DropGlue, TypeId, UnaryOp};
use crate::jir::types::{AdtKind, TypeKind};
use crate::jir::TypeTable;

use super::super::cfg::{substitute_chained, Cfg};
use super::super::copy_elide::{
    elide_same_block_fresh_and_readonly_copies_with_cache, FreshOwnedTypeCache,
};
use super::CfgCache;

/// Rewrites redundant single-use same-block `OpKind::Copy(v1)` into `OpKind::Move(v1)` when `v1`
/// is a provably fresh, uniquely-owned value, and forwards read-only / copy-only `Copy(src)` uses
/// across barrier-free dominated CFG paths.
pub(super) fn elide_redundant_copies(
    func: &mut Func,
    table: &TypeTable,
    cfg: &mut CfgCache,
    fresh_types: &mut FreshOwnedTypeCache,
) -> bool {
    elide_same_block_fresh_and_readonly_copies_with_cache(func, table, cfg, fresh_types)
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
    for (block_id, block) in func.blocks.iter_enumerated() {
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
                .push((block_id, op_idx, res));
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
    substitute_chained(func, &repl);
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

    for (block_id, block) in func.blocks.iter_enumerated() {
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
                            stores[c] = Some((block_id, op_idx, *v));
                        }
                    }
                }
                OpKind::CellLoad(cell) => {
                    let c = cell.0 as usize;
                    if c < n_cells && !disqualified[c] {
                        loads[c].push((block_id, op_idx, op.result));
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
        if let Some(op) = func.blocks[lb].plain_ops.get_mut(li) {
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
            kind: AdtKind::Struct { fields, .. },
            ..
        }) => fields.len() == 1,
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

/// Fast O(Ops) check for whether `func` contains at least one thin-indirect `ref -> raw` seed
/// (`Cast` or `RawView`) that [`seed_roundtrip_lattice`] can seed, avoiding [`Cfg::of`] on
/// functions with unrelated casts or primitive raw views.
fn has_thin_indirect_ref_to_raw_seed(func: &Func, table: &TypeTable) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            let Some(res) = op.result else {
                return false;
            };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline {
                return false;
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
                    {
                        return false;
                    }
                    let (Some((from_pt, _, false)), Some((to_pt, _, true))) =
                        (table.ptr_info(*from), table.ptr_info(*to))
                    else {
                        return false;
                    };
                    table.peeled(from_pt) == table.peeled(to_pt)
                        && is_thin_indirect_pointee(table, from_pt)
                }
                OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    mutable,
                } if is_deref_zero_field_path(path) => {
                    let src_def = func.values[*src];
                    if src_def.carrier != Carrier::Baseline {
                        return false;
                    }
                    let (Some((from_pt, src_mut, false)), Some((to_pt, _, true))) =
                        (table.ptr_info(src_def.ty), table.ptr_info(res_def.ty))
                    else {
                        return false;
                    };
                    if (*mutable && !src_mut)
                        || table.peeled(from_pt) != table.peeled(to_pt)
                        || !is_thin_indirect_pointee(table, from_pt)
                    {
                        return false;
                    }
                    u8::try_from(path.len().saturating_sub(1)).is_ok_and(|d| d <= 8)
                }
                _ => false,
            }
        })
    })
}

fn seed_roundtrip_lattice(func: &Func, table: &TypeTable, doms: &Dominators) -> RoundtripSeed {
    let n_values = func.values.len();
    let mut moved: BTreeSet<ValueId> = BTreeSet::new();
    let mut def_pos: Vec<Option<(RBlockId, Option<usize>)>> = vec![None; n_values];
    for (block_id, block) in func.blocks.iter_enumerated() {
        for &p in &block.params {
            def_pos[p.0 as usize] = Some((block_id, None));
        }
        for (op_idx, op) in block.all_ops().enumerate() {
            if let Some(m) = op.kind.moved() {
                moved.insert(m);
            }
            if let Some(res) = op.result {
                def_pos[res.0 as usize] = Some((block_id, Some(op_idx)));
            }
        }
    }

    let mut state: Vec<RoundtripLat> = vec![RoundtripLat::Bottom; n_values];
    let mut seeded = false;
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(block_id) {
            continue;
        }
        if block_id.0 > 0 {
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
        for (block_id, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(block_id) {
                continue;
            }
            if block_id.0 > 0 {
                let edges = &incoming[block_id.0 as usize];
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
                                    && dominates_op(src_ref, b_id, op_idx) =>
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
                                && dominates_op(src_ref, b_id, op_idx) =>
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
                            && dominates_op(src_ref, b_id, op_idx) =>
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
                            }) && dominates_op(src_ref, b_id, op_idx) =>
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
        block.term.for_each_target(|target| {
            let target_params = &func.blocks[target.block].params;
            for (pos, &arg) in target.args.iter().enumerate() {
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
        });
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
    if func.blocks.is_empty() || !has_thin_indirect_ref_to_raw_seed(func, table) {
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
        if let Some(op) = func.blocks[b_id].plain_ops.get_mut(op_idx) {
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
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, TransparentField,
        TypeDescriptor, TypeId, TypeKind,
    };
    use crate::jir::TypeTable;
    use rcgjs_object::index_vec::IndexVec;

    fn mk_desc(id: TypeId, kind: TypeKind, size: u64, needs_clone: bool) -> TypeDescriptor {
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js: JsFacts {
                int,
                is_indirect: needs_clone,
                needs_clone,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    #[expect(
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
                width: rcgjs_object::jir::types::IntWidth::W32,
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
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: StrId(1),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u32,
                        offset: 0,
                    }],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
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
                kind: rcgjs_object::jir::types::AdtKind::Struct {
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
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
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
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: StrId(3),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_inner,
                        offset: 0,
                    }],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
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
        let mut cfg = CfgCache::new();
        let mut fresh_cache = super::FreshOwnedTypeCache::default();
        assert!(elide_redundant_copies(
            &mut f_pos,
            &tbl,
            &mut cfg,
            &mut fresh_cache
        ));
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
        let mut cfg = CfgCache::new();
        assert!(!elide_redundant_copies(
            &mut f_neg,
            &tbl,
            &mut cfg,
            &mut fresh_cache
        ));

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

    #[test]
    fn elide_ref_raw_roundtrips_skips_cfg_when_no_thin_indirect_seed() {
        let t_u32 = TypeId(1);
        let t_raw_const = TypeId(2);
        let t_raw_mut = TypeId(3);
        let mut tbl = TypeTable::new();
        tbl.insert(mk_desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        tbl.insert(mk_desc(
            t_raw_const,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: false,
            },
            8,
            false,
        ));
        tbl.insert(mk_desc(
            t_raw_mut,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: true,
            },
            8,
            false,
        ));
        let mut func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            sig: Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![t_raw_const],
                result: t_raw_mut,
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: t_raw_const,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_raw_mut,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_raw_const,
                        to: t_raw_mut,
                    },
                }],
                term: RTerm::Return(Some(ValueId(1))),
            }]),
        };
        let mut cfg = CfgCache::new();
        assert!(!elide_ref_raw_roundtrips(&mut func, &tbl, &mut cfg));
        assert!(
            cfg.get_cached().is_none(),
            "Cfg::of must not be constructed when no thin-indirect ref->raw seed exists"
        );
    }
}
