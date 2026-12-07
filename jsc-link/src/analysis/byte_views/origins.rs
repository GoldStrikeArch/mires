//! Intra-procedural def/use maps, constant folding helpers, and scalar-origin lattice propagation.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, RBlockId, RTerm, Root, ValueId};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::semantic::{CastKind, ConstTree};
use rcgjs_object::jir::types::{TypeKind, TypeTable};

use crate::lower::js::value;

use super::flow::same_byte_ptr_sign;
use super::{ScalarOrigin, ScalarView};

pub(super) enum UseSite<'a> {
    Op(&'a Op),
    EdgeArg(ValueId),
    Return,
    /// `RTerm::Switch` whose only explicit case is `0` (`switchInt(x) { 0 => bb0, _ => bb1 }`).
    SwitchZero,
    OtherTerm,
}

pub(super) fn collect_def_map<'a>(
    func: &'a Func,
    reached: &BTreeSet<RBlockId>,
) -> IndexVec<ValueId, Option<&'a Op>> {
    let mut map = IndexVec::from_elem(None, func.values.len());
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            if let Some(res) = op.result {
                map[res] = Some(op);
            }
        }
    }
    map
}

pub(super) fn collect_zero_consts(
    func: &Func,
    reached: &BTreeSet<RBlockId>,
) -> IndexVec<ValueId, bool> {
    let mut zeros = IndexVec::from_elem(false, func.values.len());
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits: 0, .. }) => {
                    zeros[res] = true;
                }
                OpKind::Copy(v) | OpKind::Move(v) if zeros[*v] => {
                    zeros[res] = true;
                }
                _ => {}
            }
        }
    }
    zeros
}

pub(super) fn collect_unsigned_consts(
    func: &Func,
    ty_table: &TypeTable,
    reached: &BTreeSet<RBlockId>,
) -> IndexVec<ValueId, Option<u128>> {
    let mut map = IndexVec::from_elem(None, func.values.len());
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            let res_ty = func.values[res].ty;
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. })
                    if matches!(
                        value::kind(ty_table, ty_table.peeled(res_ty)),
                        Some(TypeKind::Integer { signed: false, .. })
                    ) =>
                {
                    map[res] = Some(*bits);
                }
                OpKind::Copy(v) | OpKind::Move(v) => {
                    if let Some(c) = map[*v] {
                        map[res] = Some(c);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    from,
                    to,
                } => {
                    if let (
                        Some(TypeKind::Integer {
                            signed: false,
                            width: fw,
                        }),
                        Some(TypeKind::Integer {
                            signed: false,
                            width: tw,
                        }),
                    ) = (
                        value::kind(ty_table, ty_table.peeled(*from)),
                        value::kind(ty_table, ty_table.peeled(*to)),
                    ) {
                        if tw >= fw {
                            if let Some(c) = map[*v] {
                                map[res] = Some(c);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    map
}

pub(super) struct ValueUses<'a> {
    pub(super) uses: IndexVec<ValueId, Vec<UseSite<'a>>>,
    pub(super) cell_reads: IndexVec<CellId, Vec<ValueId>>,
    pub(super) cell_has_view: IndexVec<CellId, bool>,
}

pub(super) fn collect_value_uses<'a>(
    func: &'a Func,
    reached: &BTreeSet<RBlockId>,
) -> ValueUses<'a> {
    let mut map: IndexVec<ValueId, Vec<UseSite<'a>>> =
        IndexVec::from_fn(func.values.len(), |_| Vec::new());
    let mut cell_reads: IndexVec<CellId, Vec<ValueId>> =
        IndexVec::from_elem(Vec::new(), func.cells.len());
    let mut cell_has_view: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());

    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            for used in op.kind.uses() {
                map[used].push(UseSite::Op(op));
            }
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    cell_has_view[*cell] = true;
                }
                _ => {}
            }
            if let Some(res) = op.result {
                match &op.kind {
                    OpKind::CellLoad(cell) => {
                        cell_reads[*cell].push(res);
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        ..
                    } => {
                        cell_reads[*cell].push(res);
                    }
                    _ => {}
                }
            }
        }
        match &block.term {
            RTerm::Return(Some(v)) => {
                map[*v].push(UseSite::Return);
            }
            RTerm::Throw(Some(v)) => {
                map[*v].push(UseSite::OtherTerm);
            }
            RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            RTerm::Switch { scrut, cases, .. } => {
                if cases.len() == 1 && cases[0].value == 0 {
                    map[*scrut].push(UseSite::SwitchZero);
                } else {
                    map[*scrut].push(UseSite::OtherTerm);
                }
                for (target, args) in block.term.edges() {
                    if !reached.contains(&target) {
                        continue;
                    }
                    let params = func
                        .blocks
                        .get(target)
                        .map_or(&[][..], |b| b.params.as_slice());
                    for (idx, arg) in args.iter().enumerate() {
                        if let Some(&param) = params.get(idx) {
                            map[*arg].push(UseSite::EdgeArg(param));
                        } else {
                            map[*arg].push(UseSite::OtherTerm);
                        }
                    }
                }
            }
            RTerm::Goto(_) | RTerm::Invoke { .. } => {
                for (target, args) in block.term.edges() {
                    if !reached.contains(&target) {
                        continue;
                    }
                    let params = func
                        .blocks
                        .get(target)
                        .map_or(&[][..], |b| b.params.as_slice());
                    for (idx, arg) in args.iter().enumerate() {
                        if let Some(&param) = params.get(idx) {
                            map[*arg].push(UseSite::EdgeArg(param));
                        } else {
                            map[*arg].push(UseSite::OtherTerm);
                        }
                    }
                }
            }
        }
    }
    ValueUses {
        uses: map,
        cell_reads,
        cell_has_view,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum OriginLattice {
    Bottom,
    Exact(ScalarOrigin),
    Top,
}

impl OriginLattice {
    pub(super) fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bottom, x) | (x, Self::Bottom) => x,
            (Self::Top, _) | (_, Self::Top) => Self::Top,
            (Self::Exact(a), Self::Exact(b)) if a == b => Self::Exact(a),
            (Self::Exact(_), Self::Exact(_)) => Self::Top,
        }
    }
}

/// Must-dataflow propagation of `ScalarOrigin` across simple value copies, block-param phis,
/// private cell stores/loads, and same-sign byte pointer casts.
///
/// Every non-derived value (function params, calls, ordinary `&[u8]` pointers, etc.) starts at
/// `Top`, and every block-param phi or cell takes the must-intersection (`meet`) over ALL
/// reachable incoming edges or stores. Any unknown or conflicting incoming path collapses the
/// target to `Top` (`None`).
pub(super) fn propagate_scalar_origins(
    func: &Func,
    reached: &BTreeSet<RBlockId>,
    table: &TypeTable,
    scalar_scales: &[(ValueId, ScalarView)],
) -> IndexVec<ValueId, Option<ScalarOrigin>> {
    if func.blocks.is_empty() {
        return IndexVec::from_elem(None, func.values.len());
    }

    let entry_id = RBlockId(0);

    let mut scale_map: BTreeMap<ValueId, OriginLattice> = BTreeMap::new();
    for &(val, view) in scalar_scales {
        let lat = view
            .int_or_char()
            .map_or(OriginLattice::Top, OriginLattice::Exact);
        scale_map
            .entry(val)
            .and_modify(|cur| *cur = cur.meet(lat))
            .or_insert(lat);
    }

    // Collect all reachable incoming edges per block parameter, reachable cell allocations/stores,
    // and cells whose address is taken mutably or raw (which may be written indirectly).
    let mut incoming: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    let mut alloc_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut escaped_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut cell_stores: BTreeMap<CellId, Vec<ValueId>> = BTreeMap::new();

    #[derive(Clone, Copy)]
    enum DerivedOp {
        CopyOf(ValueId),
        CellLoad(CellId),
    }
    let mut derived_ops: Vec<(ValueId, DerivedOp)> = Vec::new();

    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellAlloc(cell) => {
                    alloc_cells.insert(*cell);
                }
                OpKind::CellStore { cell, v } => {
                    cell_stores.entry(*cell).or_default().push(*v);
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    escaped_cells.insert(*cell);
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if let Some(res) = op.result {
                        if !scale_map.contains_key(&res) {
                            derived_ops.push((res, DerivedOp::CopyOf(*src)));
                        }
                    }
                }
                OpKind::Cast { v, from, to, .. } if same_byte_ptr_sign(table, *from, *to) => {
                    if let Some(res) = op.result {
                        if !scale_map.contains_key(&res) {
                            derived_ops.push((res, DerivedOp::CopyOf(*v)));
                        }
                    }
                }
                OpKind::CellLoad(cell) => {
                    if let Some(res) = op.result {
                        if !scale_map.contains_key(&res) {
                            derived_ops.push((res, DerivedOp::CellLoad(*cell)));
                        }
                    }
                }
                _ => {}
            }
        }
        for (target, args) in block.term.edges() {
            if !reached.contains(&target) {
                continue;
            }
            let params = func
                .blocks
                .get(target)
                .map_or(&[][..], |b| b.params.as_slice());
            for (idx, &param) in params.iter().enumerate() {
                if let Some(&arg) = args.get(idx) {
                    incoming.entry(param).or_default().push(arg);
                }
            }
        }
    }

    let mut val_state: IndexVec<ValueId, OriginLattice> =
        IndexVec::from_elem(OriginLattice::Top, func.values.len());
    for (&v, &lat) in &scale_map {
        if let Some(slot) = val_state.get_mut(v) {
            *slot = lat;
        }
    }
    for &(res, _) in &derived_ops {
        if let Some(slot) = val_state.get_mut(res) {
            *slot = OriginLattice::Bottom;
        }
    }
    let mut phi_params: Vec<ValueId> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) || block_id == entry_id {
            continue;
        }
        for &param in &block.params {
            if !scale_map.contains_key(&param)
                && incoming.get(&param).is_some_and(|edges| !edges.is_empty())
            {
                if let Some(slot) = val_state.get_mut(param) {
                    *slot = OriginLattice::Bottom;
                    phi_params.push(param);
                }
            }
        }
    }

    let mut cell_state: IndexVec<CellId, OriginLattice> =
        IndexVec::from_elem(OriginLattice::Top, func.cells.len());
    let mut tracked_cells: Vec<CellId> = Vec::new();
    for &cell in &alloc_cells {
        if !escaped_cells.contains(&cell) && cell_stores.get(&cell).is_some_and(|s| !s.is_empty()) {
            if let Some(slot) = cell_state.get_mut(cell) {
                *slot = OriginLattice::Bottom;
                tracked_cells.push(cell);
            }
        }
    }

    loop {
        let mut changed = false;

        for &param in &phi_params {
            let mut joined = OriginLattice::Bottom;
            if let Some(edges) = incoming.get(&param) {
                for &arg in edges {
                    let arg_lat = val_state.get(arg).copied().unwrap_or(OriginLattice::Top);
                    joined = joined.meet(arg_lat);
                }
            } else {
                joined = OriginLattice::Top;
            }
            let slot = &mut val_state[param];
            let next = slot.meet(joined);
            if next != *slot {
                *slot = next;
                changed = true;
            }
        }

        for &cell in &tracked_cells {
            let mut joined = OriginLattice::Bottom;
            if let Some(stores) = cell_stores.get(&cell) {
                for &src in stores {
                    let src_lat = val_state.get(src).copied().unwrap_or(OriginLattice::Top);
                    joined = joined.meet(src_lat);
                }
            } else {
                joined = OriginLattice::Top;
            }
            let slot = &mut cell_state[cell];
            let next = slot.meet(joined);
            if next != *slot {
                *slot = next;
                changed = true;
            }
        }

        for &(res, dop) in &derived_ops {
            let src_lat = match dop {
                DerivedOp::CopyOf(src) => val_state.get(src).copied().unwrap_or(OriginLattice::Top),
                DerivedOp::CellLoad(cell) => {
                    cell_state.get(cell).copied().unwrap_or(OriginLattice::Top)
                }
            };
            let slot = &mut val_state[res];
            let next = slot.meet(src_lat);
            if next != *slot {
                *slot = next;
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    val_state
        .into_iter()
        .map(|lat| match lat {
            OriginLattice::Exact(o) => Some(o),
            OriginLattice::Bottom | OriginLattice::Top => None,
        })
        .collect()
}
