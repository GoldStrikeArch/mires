//! Per-function SSA analyses for 128-bit 4-limb lowering: benefit-driven limb selection,
//! carried 128-bit overflow tuple tracking, and monotonic forward `known_zero_limbs` dataflow.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlockId, RTerm, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, UnaryOp};
use mires_object::jir::types::{AdtKind, IntWidth, TypeId, TypeKind, TypeTable};

use super::super::rvalue::CarriedPair;
use super::super::value;
use super::{i128_signedness, is_i128};

/// Consolidated per-function `i128`/`u128` 4-limb SSA analysis built once in [`super::super::JsCx`].
#[derive(Clone, Debug, Default)]
pub(in super::super) struct I128FuncAnalysis {
    /// SSA values lowered as 4 normalized signed-`Int32` limbs `[l0, l1, l2, l3]`.
    pub limb_values: IndexVec<ValueId, bool>,
    /// Carried `(i128|u128, bool)` `AddWithOverflow`/`SubWithOverflow` tuple roots and their
    /// `Copy`/`Move` aliases lowered virtually without allocating a 2-element JS array.
    pub carried_overflow_ops: BTreeSet<ValueId>,
    /// Monotonic forward 4-bit mask per `ValueId`: bit `k` (`0..4`) is `1` iff limb `k` is
    /// statically proven to be `0` on every execution path.
    pub known_zero_limbs: IndexVec<ValueId, u8>,
    /// Set of SSA values mutated in place via `OpKind::SetField` (ineligible for limb caching).
    pub setfield_bases: BTreeSet<ValueId>,
    /// Cached `limb_values.iter().any(|&b| b)` for O(1) gate checks.
    pub has_any_limbs: bool,
}

impl I128FuncAnalysis {
    #[inline]
    pub fn zero_mask(&self, v: ValueId) -> u8 {
        self.known_zero_limbs.get(v).copied().unwrap_or(0)
    }
}

/// Extracts a 128-bit constant bit pattern from `tree` of type `ty`, peeling transparent
/// wrappers and `TypeKind::Pattern`.
pub(in super::super) fn const_u128_from_tree(
    table: &TypeTable,
    tree: &ConstTree,
    ty: TypeId,
) -> Option<u128> {
    let mut cur_ty = ty;
    let mut cur_tree = tree;
    for _ in 0..16 {
        let descriptor = table.get(cur_ty)?;
        if let Some(inner) = descriptor.js.transparent {
            if let ConstTree::Aggregate(fields) = cur_tree {
                if let TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } = &descriptor.kind
                {
                    if fields.len() == sfields.len() {
                        if let Some(sub) = fields.get(inner.field.as_usize()) {
                            cur_tree = sub;
                        }
                    }
                }
            }
            cur_ty = inner.ty;
            continue;
        }
        if let TypeKind::Pattern(base) = descriptor.kind {
            cur_ty = base;
            continue;
        }
        break;
    }
    if !is_i128(table, cur_ty) {
        return None;
    }
    match cur_tree {
        ConstTree::Scalar { bits, .. } => Some(*bits),
        ConstTree::Unit if table.crosses_transparent_union(ty) => Some(0),
        _ => None,
    }
}

/// Resolves a constant integer bit pattern through `Copy`/`Move` chains.
pub(super) fn resolve_const_u128(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    setfield_bases: &BTreeSet<ValueId>,
    mut v: ValueId,
) -> Option<u128> {
    for _ in 0..8 {
        if setfield_bases.contains(&v) {
            return None;
        }
        let (bi, oi) = defs.get(v).copied().flatten()?;
        let op = func.blocks.get(RBlockId(bi))?.op(oi as usize)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => return Some(*bits),
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

fn is_16byte_transmute_partner(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    match value::kind(table, peeled) {
        Some(TypeKind::Array { element, length }) => {
            let elem_peeled = table.peeled(*element);
            matches!(
                (length, value::kind(table, elem_peeled)),
                (
                    16,
                    Some(TypeKind::Integer {
                        width: IntWidth::W8,
                        ..
                    })
                ) | (
                    4,
                    Some(TypeKind::Integer {
                        width: IntWidth::W32,
                        ..
                    })
                )
            )
        }
        _ => false,
    }
}

fn transparent_inner_field(
    table: &TypeTable,
    ty: TypeId,
    active_field: Option<u32>,
    fields: &[ValueId],
) -> Option<ValueId> {
    let desc = table.get(ty)?;
    let inner = desc.js.transparent?;
    let is_union = matches!(
        desc.kind,
        TypeKind::Adt {
            kind: AdtKind::Union { .. },
            ..
        }
    );
    if is_union && active_field.is_some_and(|a| a != inner.field.as_u32()) {
        return None;
    }
    let idx = if is_union { 0 } else { inner.field.as_usize() };
    fields.get(idx).copied()
}

/// Runs benefit-driven `i128`/`u128` limb selection, carried overflow tuple detection, and
/// monotonic forward `known_zero_limbs` dataflow.
pub(in super::super) fn analyze_i128_function(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
) -> I128FuncAnalysis {
    let n = func.values.len();
    if n == 0 || !func.values.iter().any(|v| is_i128(table, v.ty)) {
        return I128FuncAnalysis::default();
    }

    let mut setfield_bases = BTreeSet::new();
    let mut view_results: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n);
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::SetField { base, .. } = &op.kind {
                setfield_bases.insert(*base);
            }
            if let Some(res) = op.result {
                if matches!(
                    op.kind,
                    OpKind::BorrowView { .. } | OpKind::RawView { .. } | OpKind::SliceView { .. }
                ) {
                    if let Some(slot) = view_results.get_mut(res) {
                        *slot = true;
                    }
                }
            }
        }
    }

    let mut eligible: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n);
    for (v, val) in func.values.iter_enumerated() {
        if val.carrier == Carrier::Baseline
            && is_i128(table, val.ty)
            && !view_results[v]
            && !setfield_bases.contains(&v)
        {
            eligible[v] = true;
        }
    }

    let mut carried_overflow_ops = collect_carried_i128_overflows(func, table, defs, carried_pairs);
    let cx = I128AnalyzeCx {
        func,
        table,
        interns,
        defs,
        setfield_bases: &setfield_bases,
    };
    let (limb_values, has_any_limbs) = cx.compute_limb_values(&eligible, &mut carried_overflow_ops);
    if !has_any_limbs {
        return I128FuncAnalysis::default();
    }

    let known_zero_limbs = cx.compute_known_zero_limbs();

    I128FuncAnalysis {
        limb_values,
        carried_overflow_ops,
        known_zero_limbs,
        setfield_bases,
        has_any_limbs,
    }
}

struct I128AnalyzeCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    setfield_bases: &'a BTreeSet<ValueId>,
}

impl I128AnalyzeCx<'_> {
    fn resolve_const_u128(&self, v: ValueId) -> Option<u128> {
        resolve_const_u128(self.func, self.defs, self.setfield_bases, v)
    }

    fn compute_limb_values(
        &self,
        eligible: &IndexVec<ValueId, bool>,
        carried_overflow_ops: &mut BTreeSet<ValueId>,
    ) -> (IndexVec<ValueId, bool>, bool) {
        let n = self.func.values.len();
        let mut limb_values: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n);
        let mut worklist: Vec<ValueId> = Vec::new();
        let mut seed = |v: ValueId| {
            if eligible.get(v).copied().unwrap_or(false) && !limb_values[v] {
                limb_values[v] = true;
                worklist.push(v);
            }
        };

        // 1. Seed values participating in beneficial 128-bit operations.
        for block in &self.func.blocks {
            for op in block.all_ops() {
                self.seed_op_limbs(carried_overflow_ops, op, &mut seed);
            }
        }
        if worklist.is_empty() {
            carried_overflow_ops.clear();
            return (IndexVec::new(), false);
        }

        // 2. Build bidirectional propagation graph across Copy/Move, same-width casts, transparent
        // wrappers, comparisons, and homogeneous eligible Phi edges.
        let adj = build_propagation_graph(
            self.func,
            self.table,
            self.interns,
            eligible,
            carried_overflow_ops,
        );
        while let Some(v) = worklist.pop() {
            for &next in &adj[v.0 as usize] {
                if eligible.get(next).copied().unwrap_or(false) && !limb_values[next] {
                    limb_values[next] = true;
                    worklist.push(next);
                }
            }
        }

        // 3. Drop acyclic components whose BigInt pack/unpack boundary cost outweighs their internal
        // 128-bit work (e.g. a single `a + K` taking a BigInt param and returning a BigInt).
        let has_any =
            self.prune_unprofitable_limb_components(&adj, &mut limb_values, carried_overflow_ops);
        if !has_any {
            return (IndexVec::new(), false);
        }
        (limb_values, true)
    }

    fn prune_unprofitable_limb_components(
        &self,
        prop_adj: &[Vec<ValueId>],
        limb_values: &mut IndexVec<ValueId, bool>,
        carried_overflow_ops: &mut BTreeSet<ValueId>,
    ) -> bool {
        let n = self.func.values.len();
        let mut comp_adj: Vec<Vec<ValueId>> = prop_adj.to_vec();
        let mut link = |a: ValueId, b: ValueId| {
            if a != b && limb_values[a] && limb_values[b] {
                comp_adj[a.0 as usize].push(b);
                comp_adj[b.0 as usize].push(a);
            }
        };
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    if limb_values[res] {
                        op.kind.for_each_use(|arg| link(arg, res));
                    }
                }
                if let OpKind::Field { base, field: 0, .. } = &op.kind {
                    if carried_overflow_ops.contains(base) {
                        if let (Some(res), Some((bi, oi))) =
                            (op.result, self.defs.get(*base).copied().flatten())
                        {
                            if let Some(def_op) = self
                                .func
                                .blocks
                                .get(RBlockId(bi))
                                .and_then(|b| b.op(oi as usize))
                            {
                                if let OpKind::Binary { l, r, .. } = &def_op.kind {
                                    link(*l, res);
                                    link(*r, res);
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut comp_id: Vec<u32> = vec![u32::MAX; n];
        let mut num_comps: u32 = 0;
        let mut stack: Vec<ValueId> = Vec::new();
        for idx in 0..n {
            let start = ValueId(idx as u32);
            if !limb_values[start] || comp_id[idx] != u32::MAX {
                continue;
            }
            let cid = num_comps;
            num_comps += 1;
            comp_id[idx] = cid;
            stack.push(start);
            while let Some(v) = stack.pop() {
                for &next in &comp_adj[v.0 as usize] {
                    if limb_values[next] && comp_id[next.0 as usize] == u32::MAX {
                        comp_id[next.0 as usize] = cid;
                        stack.push(next);
                    }
                }
            }
        }
        if num_comps == 0 {
            return false;
        }

        // Identify loop-header blocks via iterative DFS back-edges.
        let n_blocks = self.func.blocks.len();
        let mut in_loop_header = vec![false; n_blocks];
        if n_blocks > 0 {
            let mut color = vec![0u8; n_blocks]; // 0 = white, 1 = gray, 2 = black
            let mut dfs: Vec<(usize, usize)> = vec![(0, 0)];
            color[0] = 1;
            while let Some((b, edge_idx)) = dfs.pop() {
                let edges: Vec<RBlockId> = self.func.blocks[RBlockId(b as u32)]
                    .term
                    .edges()
                    .into_iter()
                    .map(|(t, _)| t)
                    .collect();
                if edge_idx < edges.len() {
                    dfs.push((b, edge_idx + 1));
                    let succ = edges[edge_idx].0 as usize;
                    if succ < n_blocks {
                        if color[succ] == 1 {
                            in_loop_header[succ] = true;
                        } else if color[succ] == 0 {
                            color[succ] = 1;
                            dfs.push((succ, 0));
                        }
                    }
                } else {
                    color[b] = 2;
                }
            }
        }

        let mut has_loop_phi = vec![false; num_comps as usize];
        let mut internal_ops = vec![0u32; num_comps as usize];
        let mut boundaries = vec![0u32; num_comps as usize];

        for (block_id, block) in self.func.blocks.iter_enumerated() {
            for &param in &block.params {
                let cid = comp_id[param.0 as usize];
                if cid == u32::MAX {
                    continue;
                }
                if block_id.0 == 0 {
                    boundaries[cid as usize] += 1;
                } else if in_loop_header[block_id.0 as usize] {
                    has_loop_phi[cid as usize] = true;
                }
            }
            for op in block.all_ops() {
                self.classify_op_profitability(
                    &comp_id,
                    carried_overflow_ops,
                    op,
                    &mut internal_ops,
                    &mut boundaries,
                );
            }
            if let RTerm::Return(Some(v)) = &block.term {
                let cid = comp_id[v.0 as usize];
                if cid != u32::MAX {
                    boundaries[cid as usize] += 1;
                }
            }
        }

        let keep_comp: Vec<bool> = (0..num_comps as usize)
            .map(|c| has_loop_phi[c] || boundaries[c] == 0 || internal_ops[c] >= boundaries[c])
            .collect();
        if keep_comp.iter().all(|&k| k) {
            return true;
        }

        let mut any_kept = false;
        for (idx, &cid) in comp_id.iter().enumerate() {
            let v = ValueId(idx as u32);
            if limb_values[v] {
                if cid != u32::MAX && !keep_comp[cid as usize] {
                    limb_values[v] = false;
                } else {
                    any_kept = true;
                }
            }
        }
        carried_overflow_ops.retain(|base| {
            let Some((bi, oi)) = self.defs.get(*base).copied().flatten() else {
                return false;
            };
            let Some(op) = self
                .func
                .blocks
                .get(RBlockId(bi))
                .and_then(|b| b.op(oi as usize))
            else {
                return false;
            };
            match &op.kind {
                OpKind::Binary { l, r, .. } => limb_values[*l] && limb_values[*r],
                _ => false,
            }
        });
        any_kept
    }

    fn classify_op_profitability(
        &self,
        comp_id: &[u32],
        carried_overflow_ops: &BTreeSet<ValueId>,
        op: &Op,
        internal_ops: &mut [u32],
        boundaries: &mut [u32],
    ) {
        let table = self.table;
        let cid_of = |v: ValueId| -> Option<usize> {
            let c = comp_id.get(v.0 as usize).copied().unwrap_or(u32::MAX);
            (c != u32::MAX).then_some(c as usize)
        };
        let res_cid = op.result.and_then(cid_of);
        let mut native_def = false;
        let mut native_uses_all_args = false;

        match &op.kind {
            OpKind::Const(_) => {
                native_def = true;
            }
            OpKind::Copy(_) | OpKind::Move(_) => {
                native_def = true;
                native_uses_all_args = true;
            }
            OpKind::Binary { op: bin, l, r, ty } if is_i128(table, *ty) => {
                let supported = match bin {
                    BinaryOp::Add
                    | BinaryOp::AddUnchecked
                    | BinaryOp::Sub
                    | BinaryOp::SubUnchecked
                    | BinaryOp::Mul
                    | BinaryOp::MulUnchecked
                    | BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::BitXor
                    | BinaryOp::Shl
                    | BinaryOp::ShlUnchecked
                    | BinaryOp::Shr
                    | BinaryOp::ShrUnchecked
                    | BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::Cmp => true,
                    BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow => op
                        .result
                        .is_some_and(|res| carried_overflow_ops.contains(&res)),
                    BinaryOp::Div | BinaryOp::Rem => {
                        i128_signedness(table, *ty) == Some(false)
                            && self
                                .resolve_const_u128(*r)
                                .is_some_and(|c| c > 0 && c.is_power_of_two())
                    }
                    _ => false,
                };
                if supported {
                    native_def = true;
                    native_uses_all_args = true;
                    let weight = match bin {
                        BinaryOp::Mul
                        | BinaryOp::MulUnchecked
                        | BinaryOp::AddWithOverflow
                        | BinaryOp::SubWithOverflow => 2,
                        _ => 1,
                    };
                    if let Some(c) = res_cid.or_else(|| cid_of(*l)).or_else(|| cid_of(*r)) {
                        internal_ops[c] += weight;
                    }
                }
            }
            OpKind::Unary {
                op: UnaryOp::Neg | UnaryOp::Not,
                v,
                ty,
            } if is_i128(table, *ty) => {
                native_def = true;
                native_uses_all_args = true;
                if let Some(c) = res_cid.or_else(|| cid_of(*v)) {
                    internal_ops[c] += 1;
                }
            }
            OpKind::Cast {
                kind: CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype,
                v,
                from,
                to,
            } => {
                let from_ok = is_i128(table, *from)
                    || is_narrow_scalar(table, *from)
                    || is_16byte_transmute_partner(table, *from);
                let to_ok = is_i128(table, *to)
                    || is_narrow_scalar(table, *to)
                    || is_16byte_transmute_partner(table, *to);
                if from_ok && to_ok {
                    native_def = true;
                    native_uses_all_args = true;
                    if is_i128(table, *from) != is_i128(table, *to) {
                        if let Some(c) = res_cid.or_else(|| cid_of(*v)) {
                            internal_ops[c] += 1;
                        }
                    }
                }
            }
            OpKind::Aggregate {
                ty,
                active_field,
                fields,
                ..
            } if is_i128(table, *ty)
                && transparent_inner_field(table, *ty, *active_field, fields).is_some() =>
            {
                native_def = true;
                native_uses_all_args = true;
            }
            OpKind::Field { base, field, .. }
                if (carried_overflow_ops.contains(base) && *field == 0)
                    || (!carried_overflow_ops.contains(base)
                        && is_i128(table, self.func.values[*base].ty)) =>
            {
                native_def = true;
                native_uses_all_args = true;
            }
            OpKind::Intrinsic { name, args, .. } => {
                let supported = match self.interns.str(*name) {
                    Some(
                        "rotate_left" | "rotate_right" | "ctpop" | "ctlz" | "ctlz_nonzero" | "cttz"
                        | "cttz_nonzero" | "bitreverse" | "bswap" | "saturating_add"
                        | "saturating_sub" | "integer_min" | "integer_max" | "three_way_compare",
                    ) => args
                        .first()
                        .is_some_and(|&a| is_i128(table, self.func.values[a].ty)),
                    Some("carrying_mul_add") => args
                        .first()
                        .is_some_and(|&a| is_i128(table, self.func.values[a].ty)),
                    _ => false,
                };
                if supported {
                    native_def = true;
                    native_uses_all_args = true;
                    if let Some(c) = res_cid.or_else(|| args.first().and_then(|&a| cid_of(a))) {
                        internal_ops[c] += 1;
                    }
                }
            }
            _ => {}
        }

        if let Some(c) = res_cid {
            if !native_def {
                boundaries[c] += 1;
            }
        }
        if !native_uses_all_args {
            op.kind.for_each_use(|arg| {
                if let Some(c) = cid_of(arg) {
                    boundaries[c] += 1;
                }
            });
        }
    }

    fn seed_op_limbs(
        &self,
        carried_overflow_ops: &BTreeSet<ValueId>,
        op: &Op,
        seed: &mut impl FnMut(ValueId),
    ) {
        let table = self.table;
        match &op.kind {
            OpKind::Binary { op: bin, l, r, ty } if is_i128(table, *ty) => match bin {
                BinaryOp::Add
                | BinaryOp::AddUnchecked
                | BinaryOp::Sub
                | BinaryOp::SubUnchecked
                | BinaryOp::Mul
                | BinaryOp::MulUnchecked
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor => {
                    seed(*l);
                    seed(*r);
                    if let Some(res) = op.result {
                        seed(res);
                    }
                }
                BinaryOp::Shl | BinaryOp::ShlUnchecked | BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                    seed(*l);
                    if let Some(res) = op.result {
                        seed(res);
                    }
                }
                BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow => {
                    if op
                        .result
                        .is_some_and(|res| carried_overflow_ops.contains(&res))
                    {
                        seed(*l);
                        seed(*r);
                    }
                }
                BinaryOp::Div | BinaryOp::Rem
                    if i128_signedness(table, *ty) == Some(false)
                        && self
                            .resolve_const_u128(*r)
                            .is_some_and(|c| c > 0 && c.is_power_of_two()) =>
                {
                    seed(*l);
                    if let Some(res) = op.result {
                        seed(res);
                    }
                }
                _ => {}
            },
            OpKind::Unary {
                op: UnaryOp::Neg | UnaryOp::Not,
                v,
                ty,
            } if is_i128(table, *ty) => {
                seed(*v);
                if let Some(res) = op.result {
                    seed(res);
                }
            }
            OpKind::Field {
                base,
                variant: None,
                field: 0,
            } if carried_overflow_ops.contains(base) => {
                if let Some(res) = op.result {
                    seed(res);
                }
            }
            OpKind::Cast {
                kind: CastKind::Transmute,
                v,
                from,
                to,
            } => {
                if is_i128(table, *to) && is_16byte_transmute_partner(table, *from) {
                    if let Some(res) = op.result {
                        seed(res);
                    }
                } else if is_i128(table, *from) && is_16byte_transmute_partner(table, *to) {
                    seed(*v);
                }
            }
            OpKind::Intrinsic { name, args, .. } => {
                let Some(iname) = self.interns.str(*name) else {
                    return;
                };
                match iname {
                    "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "unchecked_add"
                    | "unchecked_sub" | "unchecked_mul" | "disjoint_bitor" | "saturating_add"
                    | "saturating_sub" | "integer_min" | "integer_max"
                        if args.len() >= 2 && is_i128(table, self.func.values[args[0]].ty) =>
                    {
                        seed(args[0]);
                        seed(args[1]);
                        if let Some(res) = op.result {
                            seed(res);
                        }
                    }
                    "add_with_overflow" | "sub_with_overflow"
                        if args.len() >= 2 && is_i128(table, self.func.values[args[0]].ty) =>
                    {
                        seed(args[0]);
                        seed(args[1]);
                    }
                    "unchecked_shl" | "unchecked_shr" | "rotate_left" | "rotate_right"
                        if args.len() >= 2 && is_i128(table, self.func.values[args[0]].ty) =>
                    {
                        seed(args[0]);
                        if let Some(res) = op.result {
                            seed(res);
                        }
                    }
                    "bswap" | "bitreverse"
                        if !args.is_empty() && is_i128(table, self.func.values[args[0]].ty) =>
                    {
                        seed(args[0]);
                        if let Some(res) = op.result {
                            seed(res);
                        }
                    }
                    "ctpop" | "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero"
                        if !args.is_empty() && is_i128(table, self.func.values[args[0]].ty) =>
                    {
                        seed(args[0]);
                    }
                    "transmute" | "transmute_unchecked" if args.len() == 1 => {
                        let from = self.func.values[args[0]].ty;
                        if let Some(res) = op.result {
                            let to = self.func.values[res].ty;
                            if is_i128(table, to) && is_16byte_transmute_partner(table, from) {
                                seed(res);
                            } else if is_i128(table, from) && is_16byte_transmute_partner(table, to)
                            {
                                seed(args[0]);
                            }
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn compute_known_zero_limbs(&self) -> IndexVec<ValueId, u8> {
        let n = self.func.values.len();
        let mut masks: IndexVec<ValueId, u8> = IndexVec::from_elem(0, n);
        let mut is_entry_param: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n);
        for &p in self.func.params() {
            is_entry_param[p] = true;
        }
        for (v, val) in self.func.values.iter_enumerated() {
            if is_i128(self.table, val.ty)
                && !is_entry_param[v]
                && !self.setfield_bases.contains(&v)
            {
                masks[v] = 0x0f;
            }
        }

        let mut incoming: Vec<Vec<&[ValueId]>> = vec![Vec::new(); self.func.blocks.len()];
        for block in &self.func.blocks {
            for (target, args) in block.term.edges() {
                if let Some(slot) = incoming.get_mut(target.0 as usize) {
                    slot.push(args);
                }
            }
        }

        // Greatest-fixpoint iteration over the 4-bit zero-limb lattice (`0x0f` -> `0x00`).
        // Every update intersects with `masks[v]` so each value drops at most 4 times.
        loop {
            let mut changed = false;
            for (block_id, block) in self.func.blocks.iter_enumerated() {
                if block_id.0 > 0 {
                    let preds = &incoming[block_id.0 as usize];
                    for (pos, &param) in block.params.iter().enumerate() {
                        if !is_i128(self.table, self.func.values[param].ty) || masks[param] == 0 {
                            continue;
                        }
                        let next = if preds.is_empty() {
                            0
                        } else {
                            preds.iter().fold(0x0fu8, |acc, args| {
                                let m = args
                                    .get(pos)
                                    .and_then(|&arg| masks.get(arg).copied())
                                    .unwrap_or(0);
                                acc & m
                            })
                        };
                        let updated = masks[param] & next;
                        if updated != masks[param] {
                            masks[param] = updated;
                            changed = true;
                        }
                    }
                }
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if !is_i128(self.table, self.func.values[res].ty) || masks[res] == 0 {
                        continue;
                    }
                    let computed = self.eval_op_zero_mask(&masks, op, res);
                    let updated = masks[res] & computed;
                    if updated != masks[res] {
                        masks[res] = updated;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        masks
    }

    fn eval_op_zero_mask(&self, masks: &IndexVec<ValueId, u8>, op: &Op, res: ValueId) -> u8 {
        let m = |v: ValueId| masks.get(v).copied().unwrap_or(0);
        match &op.kind {
            OpKind::Const(tree) => const_u128_from_tree(self.table, tree, self.func.values[res].ty)
                .map_or(0, zero_mask_of_u128),
            OpKind::Copy(src) | OpKind::Move(src) => m(*src),
            OpKind::Aggregate {
                ty,
                active_field,
                fields,
                ..
            } if is_i128(self.table, *ty) => {
                transparent_inner_field(self.table, *ty, *active_field, fields).map_or(0x0f, m)
            }
            OpKind::Field { base, .. } if is_i128(self.table, self.func.values[*base].ty) => {
                m(*base)
            }
            OpKind::Cast {
                kind: CastKind::Transmute | CastKind::Subtype,
                v,
                from,
                to,
            } if is_i128(self.table, *from) && is_i128(self.table, *to) => m(*v),
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from,
                ..
            } => self.eval_int_to_i128_zero_mask(masks, *v, *from),
            OpKind::Binary { op: bin, l, r, ty } if is_i128(self.table, *ty) => {
                self.eval_binary_zero_mask(*bin, *ty, *r, m(*l), m(*r))
            }
            OpKind::Intrinsic { name, args, .. } => {
                self.eval_intrinsic_zero_mask(masks, *name, args)
            }
            _ => 0,
        }
    }

    fn eval_int_to_i128_zero_mask(
        &self,
        masks: &IndexVec<ValueId, u8>,
        src: ValueId,
        from: TypeId,
    ) -> u8 {
        if value::is_bool(self.table, from) || value::is_char(self.table, from) {
            return 0b1110;
        }
        let Some((signed, bits)) = self.table.int_info(from) else {
            return 0;
        };
        if bits == 128 {
            return masks.get(src).copied().unwrap_or(0);
        }
        if signed {
            return 0;
        }
        if bits <= 32 {
            return 0b1110;
        }
        if bits == 64 {
            if self.i64_hi_is_known_zero(src) {
                return 0b1110;
            }
            return 0b1100;
        }
        0
    }

    fn i64_hi_is_known_zero(&self, mut v: ValueId) -> bool {
        for _ in 0..8 {
            if self.setfield_bases.contains(&v) {
                return false;
            }
            let Some((bi, oi)) = self.defs.get(v).copied().flatten() else {
                return false;
            };
            let Some(op) = self
                .func
                .blocks
                .get(RBlockId(bi))
                .and_then(|b| b.op(oi as usize))
            else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                    return ((*bits as u64) >> 32) == 0;
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    from,
                    ..
                } => {
                    if value::is_bool(self.table, *from) || value::is_char(self.table, *from) {
                        return true;
                    }
                    return matches!(self.table.int_info(*from), Some((false, b)) if b <= 32);
                }
                _ => return false,
            }
        }
        false
    }

    fn eval_binary_zero_mask(&self, bin: BinaryOp, ty: TypeId, r: ValueId, ml: u8, mr: u8) -> u8 {
        match bin {
            BinaryOp::BitAnd => ml | mr,
            BinaryOp::BitOr | BinaryOp::BitXor => ml & mr,
            BinaryOp::Add | BinaryOp::AddUnchecked => add_zero_mask(ml, mr),
            BinaryOp::Sub | BinaryOp::SubUnchecked => {
                if mr == 0x0f {
                    ml
                } else {
                    0
                }
            }
            BinaryOp::Mul | BinaryOp::MulUnchecked => mul_zero_mask(ml, mr),
            BinaryOp::Shl | BinaryOp::ShlUnchecked => self
                .resolve_const_u128(r)
                .map_or(0, |k| shl_zero_mask(ml, (k as u32) & 127)),
            BinaryOp::Shr | BinaryOp::ShrUnchecked
                if i128_signedness(self.table, ty) == Some(false) =>
            {
                self.resolve_const_u128(r)
                    .map_or(0, |k| ushr_zero_mask(ml, (k as u32) & 127))
            }
            BinaryOp::Div if i128_signedness(self.table, ty) == Some(false) => self
                .resolve_const_u128(r)
                .filter(|&c| c > 0 && c.is_power_of_two())
                .map_or(0, |c| ushr_zero_mask(ml, c.trailing_zeros())),
            BinaryOp::Rem if i128_signedness(self.table, ty) == Some(false) => self
                .resolve_const_u128(r)
                .filter(|&c| c > 0 && c.is_power_of_two())
                .map_or(0, |c| ml | zero_mask_of_u128(c - 1)),
            _ => 0,
        }
    }

    fn eval_intrinsic_zero_mask(
        &self,
        masks: &IndexVec<ValueId, u8>,
        name: mires_object::jir::interns::StrId,
        args: &[ValueId],
    ) -> u8 {
        let Some(iname) = self.interns.str(name) else {
            return 0;
        };
        let m = |v: ValueId| masks.get(v).copied().unwrap_or(0);
        match iname {
            "wrapping_add" | "unchecked_add" if args.len() >= 2 => {
                add_zero_mask(m(args[0]), m(args[1]))
            }
            "wrapping_sub" | "unchecked_sub" if args.len() >= 2 => {
                if m(args[1]) == 0x0f {
                    m(args[0])
                } else {
                    0
                }
            }
            "wrapping_mul" | "unchecked_mul" if args.len() >= 2 => {
                mul_zero_mask(m(args[0]), m(args[1]))
            }
            "disjoint_bitor" if args.len() >= 2 => m(args[0]) & m(args[1]),
            "unchecked_shl" if args.len() >= 2 => self
                .resolve_const_u128(args[1])
                .map_or(0, |k| shl_zero_mask(m(args[0]), (k as u32) & 127)),
            "unchecked_shr"
                if args.len() >= 2
                    && i128_signedness(self.table, self.func.values[args[0]].ty) == Some(false) =>
            {
                self.resolve_const_u128(args[1])
                    .map_or(0, |k| ushr_zero_mask(m(args[0]), (k as u32) & 127))
            }
            "bswap" | "bitreverse" if !args.is_empty() => {
                let x = m(args[0]);
                ((x & 1) << 3) | ((x & 2) << 1) | ((x & 4) >> 1) | ((x & 8) >> 3)
            }
            "rotate_left" | "rotate_right" if args.len() >= 2 => {
                let Some(k) = self.resolve_const_u128(args[1]) else {
                    return 0;
                };
                let k = (k as u32) & 127;
                if !k.is_multiple_of(32) {
                    return 0;
                }
                let w = if iname == "rotate_left" {
                    (k / 32) & 3
                } else {
                    (4 - (k / 32)) & 3
                };
                let x = m(args[0]);
                let mut out = 0u8;
                for i in 0..4u32 {
                    let src_idx = (i + 4 - w) & 3;
                    if (x & (1 << src_idx)) != 0 {
                        out |= 1 << i;
                    }
                }
                out
            }
            _ => 0,
        }
    }
}

fn collect_carried_i128_overflows(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
) -> BTreeSet<ValueId> {
    let mut out = BTreeSet::new();
    for &root in carried_pairs.keys() {
        let Some((bi, oi)) = defs.get(root).copied().flatten() else {
            continue;
        };
        let Some(op) = func
            .blocks
            .get(RBlockId(bi))
            .and_then(|b| b.op(oi as usize))
        else {
            continue;
        };
        if matches!(
            &op.kind,
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow,
                ty,
                ..
            } if is_i128(table, *ty)
        ) {
            out.insert(root);
        }
    }
    if out.is_empty() {
        return out;
    }
    loop {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                if let (Some(res), OpKind::Copy(src) | OpKind::Move(src)) = (op.result, &op.kind) {
                    if out.contains(src) && out.insert(res) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    out
}

fn is_narrow_scalar(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Integer { width, .. }) if *width != IntWidth::W128
    ) || matches!(value::kind(table, table.peeled(ty)), Some(TypeKind::Bool))
}

fn build_propagation_graph(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    eligible: &IndexVec<ValueId, bool>,
    carried_overflow_ops: &BTreeSet<ValueId>,
) -> Vec<Vec<ValueId>> {
    let n = func.values.len();
    let mut adj: Vec<Vec<ValueId>> = vec![Vec::new(); n];
    let mut link = |a: ValueId, b: ValueId| {
        if a != b
            && eligible.get(a).copied().unwrap_or(false)
            && eligible.get(b).copied().unwrap_or(false)
        {
            adj[a.0 as usize].push(b);
            adj[b.0 as usize].push(a);
        }
    };

    let mut incoming: Vec<Vec<&[ValueId]>> = vec![Vec::new(); func.blocks.len()];
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            if let Some(slot) = incoming.get_mut(target.0 as usize) {
                slot.push(args);
            }
        }
    }
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id.0 > 0 {
            let preds = &incoming[block_id.0 as usize];
            for (pos, &param) in block.params.iter().enumerate() {
                if !eligible.get(param).copied().unwrap_or(false) || preds.is_empty() {
                    continue;
                }
                let all_eligible = preds.iter().all(|args| {
                    args.get(pos)
                        .is_some_and(|&arg| eligible.get(arg).copied().unwrap_or(false))
                });
                if all_eligible {
                    for args in preds {
                        link(param, args[pos]);
                    }
                }
            }
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if let Some(res) = op.result {
                        link(*src, res);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype,
                    v,
                    from,
                    to,
                } if is_i128(table, *from) && is_i128(table, *to) => {
                    if let Some(res) = op.result {
                        link(*v, res);
                    }
                }
                OpKind::Aggregate {
                    ty,
                    active_field,
                    fields,
                    ..
                } if is_i128(table, *ty) => {
                    if let (Some(res), Some(inner)) = (
                        op.result,
                        transparent_inner_field(table, *ty, *active_field, fields),
                    ) {
                        link(inner, res);
                    }
                }
                OpKind::Field { base, .. }
                    if !carried_overflow_ops.contains(base)
                        && is_i128(table, func.values[*base].ty) =>
                {
                    if let Some(res) = op.result {
                        link(*base, res);
                    }
                }
                OpKind::Binary {
                    op:
                        BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::Cmp,
                    l,
                    r,
                    ty,
                } if is_i128(table, *ty) => {
                    link(*l, *r);
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.len() >= 2
                        && interns.str(*name) == Some("three_way_compare")
                        && is_i128(table, func.values[args[0]].ty) =>
                {
                    link(args[0], args[1]);
                }
                _ => {}
            }
        }
    }
    adj
}

fn zero_mask_of_u128(raw: u128) -> u8 {
    let mut mask = 0u8;
    for k in 0..4u32 {
        if ((raw >> (k * 32)) as u32) == 0 {
            mask |= 1 << k;
        }
    }
    mask
}

/// Carry-aware zero-limb mask for `a + b` (monotonic on 4-bit zero masks).
fn add_zero_mask(ml: u8, mr: u8) -> u8 {
    let mut out = 0u8;
    let mut carry_possible = false;
    for k in 0..4u8 {
        let lz = (ml & (1 << k)) != 0;
        let rz = (mr & (1 << k)) != 0;
        if lz && rz && !carry_possible {
            out |= 1 << k;
        }
        let nonzero_inputs = u8::from(!lz) + u8::from(!rz) + u8::from(carry_possible);
        carry_possible = nonzero_inputs >= 2;
    }
    out
}

/// Limb-range zero mask for `a * b` (monotonic on 4-bit zero masks).
fn mul_zero_mask(ml: u8, mr: u8) -> u8 {
    if ml == 0x0f || mr == 0x0f {
        return 0x0f;
    }
    let bounds = |mask: u8| -> (usize, usize) {
        let mut lo = 4usize;
        let mut hi = 0usize;
        for k in 0..4usize {
            if (mask & (1 << k)) == 0 {
                lo = lo.min(k);
                hi = hi.max(k);
            }
        }
        (lo, hi)
    };
    let (l_min, l_max) = bounds(ml);
    let (r_min, r_max) = bounds(mr);
    let min_out = l_min + r_min;
    let max_out_excl = l_max + r_max + 2;
    let mut out = 0u8;
    for k in 0..4usize {
        if k < min_out || k >= max_out_excl {
            out |= 1 << k;
        }
    }
    out
}

fn shl_zero_mask(ml: u8, shift: u32) -> u8 {
    let w = (shift / 32) as usize;
    let b = shift % 32;
    let mut out = 0u8;
    for i in 0..4usize {
        let zero = if i < w {
            true
        } else if b == 0 {
            (ml & (1 << (i - w))) != 0
        } else {
            let cur_z = (ml & (1 << (i - w))) != 0;
            let prev_z = i == w || (ml & (1 << (i - w - 1))) != 0;
            cur_z && prev_z
        };
        if zero {
            out |= 1 << i;
        }
    }
    out
}

fn ushr_zero_mask(ml: u8, shift: u32) -> u8 {
    let w = (shift / 32) as usize;
    let b = shift % 32;
    let mut out = 0u8;
    for i in 0..4usize {
        let zero = if i + w >= 4 {
            true
        } else if b == 0 {
            (ml & (1 << (i + w))) != 0
        } else {
            let cur_z = (ml & (1 << (i + w))) != 0;
            let next_z = i + w + 1 >= 4 || (ml & (1 << (i + w + 1))) != 0;
            cur_z && next_z
        };
        if zero {
            out |= 1 << i;
        }
    }
    out
}
