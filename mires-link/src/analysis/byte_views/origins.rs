//! Intra-procedural def/use maps, constant folding helpers, and scalar-origin lattice propagation.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, RBlockId, RTerm, Root, ValueId};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::jir::semantic::{CastKind, ConstTree};
use mires_object::jir::types::{TypeKind, TypeTable};

use crate::analysis::graph::{Lattice, WorklistSolver};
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
                OpKind::Copy(v) | OpKind::Move(v) => {
                    if zeros[*v] {
                        zeros[res] = true;
                    }
                }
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
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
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
                OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                    if matches!(
                        value::kind(ty_table, ty_table.peeled(res_ty)),
                        Some(TypeKind::Integer { signed: false, .. })
                    ) {
                        map[res] = Some(*bits);
                    }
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
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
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
                    if let Some(res) = op.result {
                        cell_reads[*cell].push(res);
                    }
                }
                OpKind::CellLoad(cell) => {
                    if let Some(res) = op.result {
                        cell_reads[*cell].push(res);
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView {
                    root: Root::Value(_),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(_),
                    ..
                }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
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
                record_term_edge_uses(func, reached, &block.term, &mut map);
            }
            RTerm::Goto(_) | RTerm::Invoke { .. } => {
                record_term_edge_uses(func, reached, &block.term, &mut map);
            }
        }
    }
    ValueUses {
        uses: map,
        cell_reads,
        cell_has_view,
    }
}

fn record_term_edge_uses<'a>(
    func: &'a Func,
    reached: &BTreeSet<RBlockId>,
    term: &RTerm,
    map: &mut IndexVec<ValueId, Vec<UseSite<'a>>>,
) {
    for (target, args) in term.edges() {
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

impl Lattice for OriginLattice {
    fn bottom() -> Self {
        Self::Bottom
    }

    fn join(&mut self, other: &Self) -> bool {
        let next = self.meet(*other);
        if next != *self {
            *self = next;
            true
        } else {
            false
        }
    }
}

/// Unified dense node index spanning `0..num_values` (`ValueId`) followed by
/// `num_values..num_values + num_cells` (`CellId`) for [`WorklistSolver`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct OriginNode(u32);

impl Idx for OriginNode {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("OriginNode overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

impl OriginNode {
    #[inline]
    fn from_value(v: ValueId, num_values: usize) -> Option<Self> {
        let idx = v.index();
        (idx < num_values).then(|| Self::new(idx))
    }

    #[inline]
    fn from_cell(c: CellId, num_values: usize, num_cells: usize) -> Option<Self> {
        let idx = c.index();
        (idx < num_cells).then(|| Self::new(num_values + idx))
    }
}

/// Compact predecessor representation for an [`OriginNode`], avoiding a heap `Vec` for fixed seeds
/// and single-input copy/cast/load operations.
#[derive(Clone, Debug)]
enum NodeInputs {
    Fixed,
    One(OriginNode),
    Many(Vec<OriginNode>),
    Top,
}

impl NodeInputs {
    fn push(&mut self, pred: OriginNode) {
        match self {
            Self::Fixed => *self = Self::One(pred),
            Self::One(first) => *self = Self::Many(vec![*first, pred]),
            Self::Many(list) => list.push(pred),
            Self::Top => {}
        }
    }

    fn eval(&self, states: &IndexVec<OriginNode, OriginLattice>) -> OriginLattice {
        match self {
            Self::Fixed => OriginLattice::Bottom,
            Self::One(pred) => states[*pred],
            Self::Many(list) => list
                .iter()
                .fold(OriginLattice::Bottom, |acc, &pred| acc.meet(states[pred])),
            Self::Top => OriginLattice::Top,
        }
    }
}

struct OriginGraph {
    initial_states: IndexVec<OriginNode, OriginLattice>,
    inputs: IndexVec<OriginNode, NodeInputs>,
    dependents: IndexVec<OriginNode, Vec<OriginNode>>,
    active_seeds: Vec<OriginNode>,
}

impl OriginGraph {
    fn new(total_nodes: usize) -> Self {
        Self {
            initial_states: IndexVec::from_elem(OriginLattice::Top, total_nodes),
            inputs: IndexVec::from_elem(NodeInputs::Fixed, total_nodes),
            dependents: IndexVec::from_fn(total_nodes, |_| Vec::new()),
            active_seeds: Vec::new(),
        }
    }

    fn activate(&mut self, dst: OriginNode) {
        self.initial_states[dst] = OriginLattice::Bottom;
        self.active_seeds.push(dst);
    }

    fn wire_edge(&mut self, dst: OriginNode, src: Option<OriginNode>) {
        match src {
            Some(pred) => {
                self.inputs[dst].push(pred);
                self.dependents[pred].push(dst);
            }
            None => {
                self.inputs[dst] = NodeInputs::Top;
            }
        }
    }
}

fn collect_origin_graph(
    func: &Func,
    reached: &BTreeSet<RBlockId>,
    table: &TypeTable,
    scale_map: &BTreeMap<ValueId, OriginLattice>,
) -> OriginGraph {
    let entry_id = RBlockId(0);
    let num_values = func.values.len();
    let num_cells = func.cells.len();
    let total_nodes = num_values + num_cells;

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
                OpKind::Cast { v, from, to, .. } => {
                    if same_byte_ptr_sign(table, *from, *to) {
                        if let Some(res) = op.result {
                            if !scale_map.contains_key(&res) {
                                derived_ops.push((res, DerivedOp::CopyOf(*v)));
                            }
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
                OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView {
                    root: Root::Value(_),
                    ..
                }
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

    let mut graph = OriginGraph::new(total_nodes);
    for (&v, &lat) in scale_map {
        if let Some(node) = OriginNode::from_value(v, num_values) {
            graph.initial_states[node] = lat;
        }
    }

    for &(res, dop) in &derived_ops {
        let Some(dst) = OriginNode::from_value(res, num_values) else {
            continue;
        };
        graph.activate(dst);
        let src = match dop {
            DerivedOp::CopyOf(v) => OriginNode::from_value(v, num_values),
            DerivedOp::CellLoad(cell) => OriginNode::from_cell(cell, num_values, num_cells),
        };
        graph.wire_edge(dst, src);
    }

    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) || block_id == entry_id {
            continue;
        }
        for &param in &block.params {
            if scale_map.contains_key(&param) {
                continue;
            }
            let Some(edges) = incoming.get(&param).filter(|edges| !edges.is_empty()) else {
                continue;
            };
            let Some(dst) = OriginNode::from_value(param, num_values) else {
                continue;
            };
            graph.activate(dst);
            for &arg in edges {
                graph.wire_edge(dst, OriginNode::from_value(arg, num_values));
            }
        }
    }

    for &cell in &alloc_cells {
        if escaped_cells.contains(&cell) {
            continue;
        }
        let Some(stores) = cell_stores.get(&cell).filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(dst) = OriginNode::from_cell(cell, num_values, num_cells) else {
            continue;
        };
        graph.activate(dst);
        for &src in stores {
            graph.wire_edge(dst, OriginNode::from_value(src, num_values));
        }
    }

    graph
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
    let num_values = func.values.len();
    if func.blocks.is_empty() {
        return IndexVec::from_elem(None, num_values);
    }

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
    if !scale_map
        .values()
        .any(|lat| matches!(lat, OriginLattice::Exact(_)))
    {
        return IndexVec::from_elem(None, num_values);
    }

    let graph = collect_origin_graph(func, reached, table, &scale_map);
    let mut solver = WorklistSolver::with_states(graph.initial_states);
    for seed in graph.active_seeds {
        solver.enqueue(seed);
    }
    solver.solve(
        |node, states| graph.inputs[node].eval(states),
        |node, enqueue| {
            for &dep in &graph.dependents[node] {
                enqueue(dep);
            }
        },
    );

    solver
        .into_states()
        .into_vec()
        .into_iter()
        .take(num_values)
        .map(|lat| match lat {
            OriginLattice::Exact(o) => Some(o),
            OriginLattice::Bottom | OriginLattice::Top => None,
        })
        .collect()
}
