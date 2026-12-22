//! Shared CFG, def-use, and scalar bit-masking helpers for the JIR-R optimizer passes.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::jir::repr::{Dominators, Func, Op, OpKind, RBlockId, RTerm, ValueId};

/// Precomputed control-flow graph structure for a [`Func`]: dominators together with the
/// deduplicated predecessor and successor adjacency lists already computed by [`Dominators::of`].
#[derive(Clone, Debug)]
pub(crate) struct Cfg {
    pub doms: Dominators,
}

impl std::ops::Deref for Cfg {
    type Target = Dominators;

    fn deref(&self) -> &Self::Target {
        &self.doms
    }
}

impl Cfg {
    /// Builds dominators and reuses its deduplicated predecessor/successor adjacency lists.
    pub(crate) fn of(func: &Func) -> Self {
        Self {
            doms: Dominators::of(func),
        }
    }

    /// Reachable predecessors of `block`, in ascending block-id order.
    pub(crate) fn reachable_preds(&self, block: RBlockId) -> impl Iterator<Item = RBlockId> + '_ {
        self.doms.preds[block]
            .iter()
            .copied()
            .filter(|&pred| self.doms.is_reachable(pred))
    }

    /// Incoming edge argument slices per block across all blocks in the function, in block and
    /// terminator edge order.
    pub(crate) fn incoming_args(func: &Func) -> Vec<Vec<&[ValueId]>> {
        let n = func.blocks.len();
        let mut incoming: Vec<Vec<&[ValueId]>> = vec![Vec::new(); n];
        for block in &func.blocks {
            for (target, args) in block.term.edges() {
                if let Some(slot) = incoming.get_mut(target.0 as usize) {
                    slot.push(args);
                }
            }
        }
        incoming
    }

    /// Incoming edge argument slices per block from reachable predecessors only, in RPO order.
    pub(crate) fn reachable_incoming_args<'a>(&self, func: &'a Func) -> Vec<Vec<&'a [ValueId]>> {
        let n = func.blocks.len();
        let mut incoming: Vec<Vec<&'a [ValueId]>> = vec![Vec::new(); n];
        for &id in &self.doms.rpo {
            for (target, args) in func.blocks[id].term.edges() {
                if let Some(slot) = incoming.get_mut(target.0 as usize) {
                    slot.push(args);
                }
            }
        }
        incoming
    }

    /// Incoming `(predecessor_block, edge_args)` pairs per block across all blocks in the
    /// function, in block and terminator edge order.
    pub(crate) fn incoming_edges(func: &Func) -> Vec<Vec<(RBlockId, &[ValueId])>> {
        let n = func.blocks.len();
        let mut incoming: Vec<Vec<(RBlockId, &[ValueId])>> = vec![Vec::new(); n];
        for (block_id, block) in func.blocks.iter_enumerated() {
            for (target, args) in block.term.edges() {
                if let Some(slot) = incoming.get_mut(target.0 as usize) {
                    slot.push((block_id, args));
                }
            }
        }
        incoming
    }

    /// The natural loop of `header`: `header` together with every block that can reach a backedge
    /// source (`pred -> header` with `header` dominating `pred`) without leaving through `header`.
    pub(crate) fn natural_loop(&self, header: RBlockId) -> BTreeSet<RBlockId> {
        crate::analysis::graph::natural_loop_of(&self.doms, header)
    }

    /// Returns a boolean mask indexed by `RBlockId` marking every block that sits on a directed
    /// cycle (i.e. can reach itself via one or more CFG edges).
    ///
    /// Computed in O(V + E) via iterative Tarjan's SCC algorithm: a vertex can reach itself iff it
    /// has a self-loop or belongs to an SCC of size >= 2.
    pub(crate) fn looping_blocks(&self) -> Vec<bool> {
        crate::analysis::graph::cyclic_nodes(self.doms.succs.len(), |v| {
            self.doms.succs[RBlockId(v as u32)]
                .iter()
                .map(|s| s.0 as usize)
        })
    }

    /// Whether the CFG contains any directed cycle.
    pub(crate) fn has_cycle(&self) -> bool {
        self.looping_blocks().into_iter().any(|in_cycle| in_cycle)
    }

    /// Lowest common ancestor of reachable blocks `a` and `b` in the dominator tree.
    pub(crate) fn dom_lca(&self, mut a: RBlockId, mut b: RBlockId) -> Option<RBlockId> {
        let mut oa = self.doms.order.get(a).copied().flatten()?;
        let mut ob = self.doms.order.get(b).copied().flatten()?;
        while a != b {
            while oa > ob {
                a = self.doms.idom[a]?;
                oa = self.doms.order[a]?;
            }
            while ob > oa {
                b = self.doms.idom[b]?;
                ob = self.doms.order[b]?;
            }
        }
        Some(a)
    }
}

/// Upper bound on blocks explored by one reachability query before returning the sound
/// conservative answer (`true`, meaning "may reach"). Only reachable inside huge cyclic SCCs.
const MAX_REACH_VISITS: usize = 2_048;

/// Precomputed SCC condensation + reusable stamp-array DFS workspace for allocation-free
/// [`CfgReach::can_reach_without`] queries bound to a single [`Cfg`].
pub(crate) struct CfgReach<'a> {
    cfg: &'a Cfg,
    /// Reverse topological SCC id for each block (`scc_id[u] >= scc_id[v]` for every edge `u -> v`).
    scc_id: IndexVec<RBlockId, u32>,
    /// Whether a block lies on at least one non-empty directed cycle in the CFG.
    in_cycle: IndexVec<RBlockId, bool>,
    /// Reusable visit stamps indexed by `RBlockId`.
    stamps: IndexVec<RBlockId, u32>,
    epoch: u32,
    /// Reusable DFS work stack.
    stack: Vec<RBlockId>,
}

impl<'a> CfgReach<'a> {
    /// Builds reverse-topological SCC IDs and cycle membership in O(V + E) via
    /// [`crate::analysis::graph::tarjan_scc`].
    pub(crate) fn new(cfg: &'a Cfg) -> Self {
        let n = cfg.doms.succs.len();
        let sccs = crate::analysis::graph::tarjan_scc(n, |v| {
            cfg.doms.succs[RBlockId(v as u32)]
                .iter()
                .map(|s| s.0 as usize)
        });
        let mut scc_id: IndexVec<RBlockId, u32> = IndexVec::from_elem(0, n);
        let mut in_cycle: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n);
        for (id, scc) in sccs.into_iter().enumerate() {
            let id = id as u32;
            let multi = scc.len() > 1;
            for w in scc {
                let wb = RBlockId(w as u32);
                scc_id[wb] = id;
                in_cycle[wb] = multi || cfg.doms.succs[wb].contains(&wb);
            }
        }
        Self {
            cfg,
            scc_id,
            in_cycle,
            stamps: IndexVec::from_elem(0, n),
            epoch: 0,
            stack: Vec::with_capacity(n.min(64)),
        }
    }

    /// Whether there exists a path starting from a successor of `from_bb` to `target_bb` that
    /// never enters `stop_bb`. Returns `true` conservatively if a giant cyclic SCC exceeds
    /// [`MAX_REACH_VISITS`].
    pub(crate) fn can_reach_without(
        &mut self,
        from_bb: RBlockId,
        target_bb: RBlockId,
        stop_bb: RBlockId,
    ) -> bool {
        if target_bb == stop_bb {
            return false;
        }
        if from_bb == target_bb && !self.in_cycle[from_bb] {
            return false;
        }
        let target_scc = self.scc_id[target_bb];
        if self.scc_id[from_bb] < target_scc {
            return false;
        }
        let from_succs = &self.cfg.doms.succs[from_bb];
        if from_succs.is_empty() {
            return false;
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamps.as_mut_slice().fill(0);
            self.epoch = 1;
        }
        let epoch = self.epoch;
        self.stack.clear();
        for &succ in from_succs {
            if succ == stop_bb {
                continue;
            }
            if succ == target_bb {
                return true;
            }
            if self.scc_id[succ] < target_scc {
                continue;
            }
            if self.stamps[succ] != epoch {
                self.stamps[succ] = epoch;
                self.stack.push(succ);
            }
        }
        let mut visited = 0usize;
        while let Some(cur) = self.stack.pop() {
            visited += 1;
            if visited > MAX_REACH_VISITS {
                return true;
            }
            for &succ in &self.cfg.doms.succs[cur] {
                if succ == stop_bb {
                    continue;
                }
                if succ == target_bb {
                    return true;
                }
                if self.scc_id[succ] < target_scc {
                    continue;
                }
                if self.stamps[succ] != epoch {
                    self.stamps[succ] = epoch;
                    self.stack.push(succ);
                }
            }
        }
        false
    }
}

/// How an SSA [`ValueId`] is defined in a [`Func`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ValueDef {
    Undefined,
    Op { block: RBlockId, index: usize },
    Param { block: RBlockId, index: usize },
}

/// Precomputed SSA def-site and use-count index for a [`Func`].
#[derive(Clone, Debug)]
pub(crate) struct DefUse {
    /// Defining site for each value (mutually exclusive: op, block parameter, or undefined).
    pub defs: IndexVec<ValueId, ValueDef>,
    /// Total operand uses (across ops and terminators) per value.
    pub use_counts: IndexVec<ValueId, u32>,
}

impl DefUse {
    /// Indexes every value definition (op or block parameter) and use count in one linear pass.
    pub(crate) fn of(func: &Func) -> Self {
        let n = func.values.len();
        let mut defs: IndexVec<ValueId, ValueDef> = IndexVec::from_elem(ValueDef::Undefined, n);
        let mut use_counts: IndexVec<ValueId, u32> = IndexVec::from_elem(0, n);
        for (block_id, block) in func.blocks.iter_enumerated() {
            for (pos, &param) in block.params.iter().enumerate() {
                if let Some(slot) = defs.get_mut(param) {
                    *slot = ValueDef::Param {
                        block: block_id,
                        index: pos,
                    };
                }
            }
            for (oi, op) in block.all_ops().enumerate() {
                if let Some(result) = op.result {
                    if let Some(slot) = defs.get_mut(result) {
                        *slot = ValueDef::Op {
                            block: block_id,
                            index: oi,
                        };
                    }
                }
                op.kind.for_each_use(|v| {
                    if let Some(count) = use_counts.get_mut(v) {
                        *count += 1;
                    }
                });
            }
            block.term.for_each_use(|v| {
                if let Some(count) = use_counts.get_mut(v) {
                    *count += 1;
                }
            });
        }
        Self { defs, use_counts }
    }

    /// How `v` is defined in the function.
    pub(crate) fn def(&self, v: ValueId) -> ValueDef {
        self.defs.get(v).copied().unwrap_or(ValueDef::Undefined)
    }

    /// The `(block, op_index)` defining `v`, if `v` is defined by an op.
    pub(crate) fn def_site(&self, v: ValueId) -> Option<(RBlockId, usize)> {
        match self.def(v) {
            ValueDef::Op { block, index } => Some((block, index)),
            ValueDef::Param { .. } | ValueDef::Undefined => None,
        }
    }

    /// The `(block, param_index)` defining `v`, if `v` is a block parameter.
    pub(crate) fn param_site(&self, v: ValueId) -> Option<(RBlockId, usize)> {
        match self.def(v) {
            ValueDef::Param { block, index } => Some((block, index)),
            ValueDef::Op { .. } | ValueDef::Undefined => None,
        }
    }

    /// The defining [`Op`] of `v`, if `v` is defined by an op.
    pub(crate) fn def_op<'a>(&self, func: &'a Func, v: ValueId) -> Option<&'a Op> {
        let (block, idx) = self.def_site(v)?;
        func.blocks.get(block)?.op(idx)
    }

    /// The defining [`OpKind`] of `v`, if `v` is defined by an op.
    pub(crate) fn def_kind<'a>(&self, func: &'a Func, v: ValueId) -> Option<&'a OpKind> {
        self.def_op(func, v).map(|op| &op.kind)
    }

    /// The block defining `v`, whether `v` is defined by an op or a block parameter.
    pub(crate) fn def_block(&self, v: ValueId) -> Option<RBlockId> {
        match self.def(v) {
            ValueDef::Op { block, .. } | ValueDef::Param { block, .. } => Some(block),
            ValueDef::Undefined => None,
        }
    }

    /// Follows a chain of `OpKind::Copy` / `OpKind::Move` definitions back to the underlying value
    /// (bounded to avoid spinning on malformed self-referential IR).
    pub(crate) fn peel_copy_move(&self, func: &Func, mut v: ValueId) -> ValueId {
        for _ in 0..16 {
            match self.def_kind(func, v) {
                Some(OpKind::Copy(inner) | OpKind::Move(inner)) if *inner != v => v = *inner,
                _ => break,
            }
        }
        v
    }

    /// Number of operand uses of `v` across ops and terminators.
    pub(crate) fn use_count(&self, v: ValueId) -> u32 {
        self.use_counts.get(v).copied().unwrap_or(0)
    }
}

/// Location of a value use in a [`Func`]: either an op (plain or `Invoke::op`) or a terminator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UseLoc {
    Op(RBlockId, usize),
    Term(RBlockId),
}

impl UseLoc {
    pub(crate) fn block(self) -> RBlockId {
        match self {
            UseLoc::Op(bb, _) | UseLoc::Term(bb) => bb,
        }
    }
}

/// Builds a deduplicated use-site index for every value in `func`.
pub(crate) fn build_use_sites(func: &Func) -> Vec<Vec<UseLoc>> {
    let mut sites: Vec<Vec<UseLoc>> = vec![Vec::new(); func.values.len()];
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                let loc = UseLoc::Op(bb, oi);
                let list = &mut sites[v.0 as usize];
                if list.last().copied() != Some(loc) {
                    list.push(loc);
                }
            });
        }
        block.term.for_each_use(|v| {
            let loc = UseLoc::Term(bb);
            let list = &mut sites[v.0 as usize];
            if list.last().copied() != Some(loc) {
                list.push(loc);
            }
        });
    }
    sites
}

/// Rewrites every operand use of a value in `map`, transitively chasing chained mappings.
pub(crate) fn substitute_chained(func: &mut Func, map: &BTreeMap<ValueId, ValueId>) {
    for block in &mut func.blocks {
        block.visit_values_mut(|v| {
            while let Some(&next) = map.get(v) {
                if next == *v {
                    break;
                }
                *v = next;
            }
        });
    }
}

/// Retargets edges around empty pass-through blocks: a block with no ops whose `Goto` passes
/// only its own parameters, each used nowhere else, adds nothing but a merge point — and the
/// merge point is exactly what stops the variant-per-path threading downstream. The callee's
/// `_0`-return merge takes this shape after a splice: both arms fed the return slot, and the
/// collapse hands each arm's value straight to the continuation, where the discriminant
/// threading can see the arm's `Aggregate`. The emptied block goes unreachable and the next dce
/// deletes it.
pub(crate) fn collapse_forwarders(func: &mut Func) {
    let n = func.blocks.len();
    if n <= 1 {
        fuse_straight_lines(func);
        return;
    }

    // Count value uses across all ops and terminators once in O(Ops + B) so forwarder
    // `used_elsewhere` checks run in O(arity) instead of scanning the entire function per block.
    let n_values = func.values.len();
    let mut op_uses = vec![0u32; n_values];
    let mut term_uses = vec![0u32; n_values];
    for block in &func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if let Some(slot) = op_uses.get_mut(v.0 as usize) {
                    *slot = slot.saturating_add(1);
                }
            });
        }
        block.term.for_each_use(|v| {
            if let Some(slot) = term_uses.get_mut(v.0 as usize) {
                *slot = slot.saturating_add(1);
            }
        });
    }

    // Identify every pass-through forwarder block `index -> (target, positions, arity)` in O(B).
    let mut forwarders: Vec<Option<(RBlockId, Vec<usize>, usize)>> = vec![None; n];
    let mut any_forwarder = false;
    for (index, slot) in forwarders.iter_mut().enumerate().skip(1) {
        let forwarder = &func.blocks[RBlockId(index as u32)];
        if !forwarder.plain_ops.is_empty() || forwarder.params.is_empty() {
            continue;
        }
        let RTerm::Goto(goto_target) = &forwarder.term else {
            continue;
        };
        let target = &goto_target.block;
        let args = &goto_target.args;
        if target.0 as usize == index {
            continue;
        }
        let params = &forwarder.params;
        let positions: Option<Vec<usize>> = args
            .iter()
            .map(|arg| params.iter().position(|param| param == arg))
            .collect();
        let Some(positions) = positions else {
            continue;
        };
        let used_elsewhere = params.iter().any(|&p| {
            let idx = p.0 as usize;
            if op_uses.get(idx).copied().unwrap_or(0) > 0 {
                return true;
            }
            let own_term_uses = args.iter().filter(|&&a| a == p).count() as u32;
            term_uses.get(idx).copied().unwrap_or(0) > own_term_uses
        });
        if used_elsewhere {
            continue;
        }
        *slot = Some((*target, positions, params.len()));
        any_forwarder = true;
    }

    if any_forwarder {
        // Retarget every non-Invoke edge straight to the end of its acyclic forwarder chain.
        let retarget = |pred: usize, t: &mut RBlockId, edge_args: &mut Vec<ValueId>| {
            let mut visited: Vec<usize> = Vec::new();
            for step in 0..n {
                let cur = t.0 as usize;
                if cur == pred {
                    break;
                }
                let Some((next_t, positions, arity)) = forwarders.get(cur).and_then(Option::as_ref)
                else {
                    break;
                };
                if edge_args.len() != *arity {
                    break;
                }
                if step >= 4 {
                    if visited.contains(&cur) {
                        break;
                    }
                    visited.push(cur);
                }
                let new_args: Vec<ValueId> = positions.iter().map(|&at| edge_args[at]).collect();
                *t = *next_t;
                *edge_args = new_args;
            }
        };
        for pred in 0..n {
            match &mut func.blocks[RBlockId(pred as u32)].term {
                RTerm::Goto(target) => retarget(pred, &mut target.block, &mut target.args),
                RTerm::Switch { cases, default, .. } => {
                    for case in cases.iter_mut() {
                        retarget(pred, &mut case.target.block, &mut case.target.args);
                    }
                    retarget(pred, &mut default.block, &mut default.args);
                }
                // Keep the private normal entry where the call result is defined.
                RTerm::Invoke { .. } | RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) => {}
            }
        }
    }
    fuse_straight_lines(func);
}

/// Fuses a block into its parameterless `Goto` successor when that successor has no other
/// predecessor: the pair is one straight line the split only exists for. The continuation of a
/// splice takes this shape when the caller kept its discriminant switch in a successor block —
/// fusing gives the switch the continuation's parameter as its own, which is the exact shape
/// the variant-per-path threading recognizes.
pub(crate) fn fuse_straight_lines(func: &mut Func) {
    let n = func.blocks.len();
    if n <= 1 {
        return;
    }
    let mut preds = vec![0u32; n];
    for block in &func.blocks {
        for target in block.term.successors() {
            if let Some(slot) = preds.get_mut(target.0 as usize) {
                *slot = slot.saturating_add(1);
            }
        }
    }
    for index in 0..n {
        let block_id = RBlockId(index as u32);
        while let RTerm::Goto(target) = &func.blocks[block_id].term {
            let target_id = target.block;
            let target_idx = target_id.0 as usize;
            if target_idx == index
                || target_idx == 0
                || target_idx >= n
                || !target.args.is_empty()
                || !func.blocks[target_id].params.is_empty()
                || preds[target_idx] != 1
            {
                break;
            }
            let ops = std::mem::take(&mut func.blocks[target_id].plain_ops);
            let term = std::mem::replace(&mut func.blocks[target_id].term, RTerm::Unreachable);
            preds[target_idx] = 0;
            func.blocks[block_id].plain_ops.extend(ops);
            func.blocks[block_id].term = term;
        }
    }
}

/// `bits` truncated to `bytes` bytes; 16 or more is the identity.
pub(crate) fn mask(bits: u128, bytes: u8) -> u128 {
    match bytes {
        0 => 0,
        1..=15 => bits & ((1u128 << (u32::from(bytes) * 8)) - 1),
        _ => bits,
    }
}

/// `bits` truncated to `width` bits; 128 or more is the identity.
pub(crate) fn mask_bits(bits: u128, width: u32) -> u128 {
    match width {
        0 => 0,
        1..=127 => bits & ((1u128 << width) - 1),
        _ => bits,
    }
}

/// Sign-extends the low `width` bits of `bits` to `i128`.
pub(crate) fn sign_extend(bits: u128, width: u32) -> i128 {
    let masked = mask_bits(bits, width);
    if width == 0 || width >= 128 {
        masked as i128
    } else {
        let shift = 128 - width;
        ((masked << shift) as i128) >> shift
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{BlockTarget, FuncBuilder, RTerm, SwitchCase};
    use crate::jir::semantic::{AbiSignature, ConstTree, DefinitionId, ItemId, Signature, TypeId};

    const I32: TypeId = TypeId(1);
    const O: OriginId = OriginId(0);

    fn builder(params: usize) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![I32; params],
                result: I32,
                abi: AbiSignature {
                    parameters: params as u16,
                    ..AbiSignature::default()
                },
            },
        )
    }

    #[test]
    fn scalar_masking_and_sign_extension() {
        assert_eq!(mask(0x1234_5678, 0), 0);
        assert_eq!(mask(0x1234_5678, 1), 0x78);
        assert_eq!(mask(0x1234_5678, 2), 0x5678);
        assert_eq!(mask(u128::MAX, 16), u128::MAX);
        assert_eq!(mask_bits(0b1111_0101, 4), 0b0101);
        assert_eq!(mask_bits(u128::MAX, 128), u128::MAX);
        assert_eq!(sign_extend(0xff, 8), -1);
        assert_eq!(sign_extend(0x7f, 8), 127);
        assert_eq!(sign_extend(0x8000_0000, 32), i128::from(i32::MIN));
    }

    #[test]
    fn cfg_loops_natural_loop_and_def_use() {
        // entry(b0) -> header(b1) <-> body(b2), header(b1) -> exit(b3), plus self-loop b4 -> b4.
        let mut b = builder(1);
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let dead_self = b.block();

        let p0 = b.param(I32, O);
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            I32,
            O,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![p0])));

        let h_param = b.block_param(header, I32, O);
        b.terminate(
            header,
            RTerm::Switch {
                scrut: h_param,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![c0])));
        b.terminate(exit, RTerm::Return(Some(h_param)));
        b.terminate(dead_self, RTerm::Goto(BlockTarget::bare(dead_self)));

        let func = b.finish();
        let cfg = Cfg::of(&func);
        assert!(cfg.has_cycle());
        assert_eq!(cfg.looping_blocks(), vec![false, true, true, false, true]);
        assert_eq!(cfg.natural_loop(header), BTreeSet::from([header, body]));
        assert_eq!(cfg.preds[header], vec![entry, body]);
        assert_eq!(
            cfg.reachable_preds(header).collect::<Vec<_>>(),
            vec![entry, body]
        );

        let du = DefUse::of(&func);
        assert_eq!(du.param_site(p0), Some((entry, 0)));
        assert_eq!(du.param_site(h_param), Some((header, 0)));
        assert_eq!(du.def_site(c0), Some((entry, 0)));
        assert_eq!(du.def_block(p0), Some(entry));
        assert_eq!(du.def_block(h_param), Some(header));
        assert_eq!(du.def_block(c0), Some(entry));
        assert_eq!(du.use_count(p0), 1);
        assert_eq!(du.use_count(h_param), 2);
        assert_eq!(du.use_count(c0), 1);

        let mut reach = CfgReach::new(&cfg);
        assert!(reach.can_reach_without(body, body, entry));
        assert!(!reach.can_reach_without(body, body, header));
        assert!(!reach.can_reach_without(exit, header, entry));
    }

    #[test]
    fn peel_copy_move_dom_lca_and_collapse_forwarders() {
        let mut b = builder(1);
        let entry = FuncBuilder::ENTRY;
        let left = b.block();
        let right = b.block();
        let fwd = b.block();
        let merge = b.block();
        let tail = b.block();

        let p0 = b.param(I32, O);
        let c1 = b.op(entry, OpKind::Copy(p0), I32, O);
        let c2 = b.op(entry, OpKind::Move(c1), I32, O);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: c2,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, left)],
                default: BlockTarget::bare(right),
            },
        );
        b.terminate(left, RTerm::Goto(BlockTarget::new(fwd, vec![p0])));
        b.terminate(right, RTerm::Goto(BlockTarget::new(merge, vec![p0])));
        let fp = b.block_param(fwd, I32, O);
        b.terminate(fwd, RTerm::Goto(BlockTarget::new(merge, vec![fp])));
        let mp = b.block_param(merge, I32, O);
        b.terminate(merge, RTerm::Goto(BlockTarget::bare(tail)));
        b.terminate(tail, RTerm::Return(Some(mp)));

        let mut func = b.finish();
        let cfg = Cfg::of(&func);
        let du = DefUse::of(&func);
        assert_eq!(du.peel_copy_move(&func, c2), p0);
        assert_eq!(cfg.dom_lca(left, right), Some(entry));

        collapse_forwarders(&mut func);
        assert_eq!(
            func.blocks[left].term,
            RTerm::Goto(BlockTarget::new(merge, vec![p0]))
        );
        assert_eq!(func.blocks[merge].term, RTerm::Return(Some(mp)));
    }

    #[test]
    fn acyclic_cfg_reports_no_cycles() {
        let mut b = builder(1);
        let entry = FuncBuilder::ENTRY;
        let left = b.block();
        let right = b.block();
        let merge = b.block();
        let x = b.param(I32, O);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: x,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, left)],
                default: BlockTarget::bare(right),
            },
        );
        b.terminate(left, RTerm::Goto(BlockTarget::new(merge, vec![x])));
        b.terminate(right, RTerm::Goto(BlockTarget::new(merge, vec![x])));
        let m = b.block_param(merge, I32, O);
        b.terminate(merge, RTerm::Return(Some(m)));

        let func = b.finish();
        let cfg = Cfg::of(&func);
        assert!(!cfg.has_cycle());
        assert_eq!(cfg.looping_blocks(), vec![false; 4]);
    }
}
