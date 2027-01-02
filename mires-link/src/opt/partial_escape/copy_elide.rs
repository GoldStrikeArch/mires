//! Cross-block redundant `OpKind::Copy` elision and duplicate block-parameter deduplication.
//!
//! 1. [`dedup_block_params`]: merges duplicate non-mutated block parameters whose incoming edge
//!    arguments are identical on every incoming edge (e.g. `BB17(v80, v81, v82)` receiving
//!    `[x, x, x]` on every predecessor).
//! 2. [`elide_readonly_copies`]: forwards read-only `Field`/`Discriminant` (and non-cloning
//!    scalar `Field`) chains through `OpKind::Copy(src)` when `src` cannot be mutated before
//!    those reads, eliminating deep clones whose sole purpose was tag/scalar inspection.
//! 3. [`elide_dead_copies_filtered`]: rewrites `OpKind::Copy(src)` -> `OpKind::Move(src)` across
//!    blocks when `src` belongs to a freshly-owned local value whose remaining uses are either
//!    purely read-only (strictly preceding / unreachable after `copy_bb` without re-defining the
//!    root), in mutually exclusive branches, or on disjoint fields of the root aggregate.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::bitset::BitSet;
use mires_object::index_vec::IndexVec;

use crate::jir::repr::{
    Carrier, Func, FuncBuilder, FuncMut, NativeMapAction, Op, OpKind, Proj, RBlockId, RTerm, Root,
    ValueId,
};
use crate::jir::semantic::{CallSemantic, CastKind, DropGlue, TypeId, UnaryOp};
use crate::jir::types::{TypeKind, TypeTable};

use super::super::cfg::{build_use_sites, substitute_chained, Cfg, CfgReach, DefUse, UseLoc};
use super::super::copy_elide::{
    check_barrier_free_from, collect_family, field_tags_overlap, has_any_clone_copy,
    is_disjoint_field_aggregate_ty, is_immutable_ref_ty, is_ptr_or_ref, is_pure_op_no_memory_write,
    trace_ownership_root, RefTypeCache,
};
use super::slice_sink::DefUseCache;
use super::{substitute_dense, PeaPresence};

/// Per-`ValueId` 2-bit memoization table for [`root_has_disjoint_fields`] across `depth in 1..=4`.
struct DisjointFieldsCache {
    /// For each `ValueId`, bits `2*(depth-1)..2*depth` store `0 = uncached`, `1 = false`, `2 = true`.
    bits: IndexVec<ValueId, u8>,
}

impl DisjointFieldsCache {
    fn new(n_values: usize) -> Self {
        Self {
            bits: IndexVec::from_elem(0u8, n_values),
        }
    }

    fn get(&self, v: ValueId, depth: u8) -> Option<bool> {
        debug_assert!((1..=4).contains(&depth));
        let shift = (depth - 1) * 2;
        match (self.bits.get(v).copied().unwrap_or(0) >> shift) & 0b11 {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        }
    }

    fn insert(&mut self, v: ValueId, depth: u8, result: bool) {
        debug_assert!((1..=4).contains(&depth));
        let shift = (depth - 1) * 2;
        if let Some(slot) = self.bits.get_mut(v) {
            *slot = (*slot & !(0b11 << shift)) | ((if result { 2 } else { 1 }) << shift);
        }
    }
}

/// Precomputed dominator-tree intervals and loop-nesting depths for `O(1)` self-reachability
/// rejection before invoking [`CfgReach::can_reach_without`] DFS.
enum DomLoopInfo {
    /// Reachable CFG has zero retreating edges (DAG): no reachable block can self-reach.
    Acyclic,
    /// General CFG containing at least one retreating edge.
    Cyclic {
        dom_tin: IndexVec<RBlockId, u32>,
        dom_tout: IndexVec<RBlockId, u32>,
        dom_depth: IndexVec<RBlockId, u32>,
        /// True when at least one retreating edge (`rpo[w] <= rpo[u]`) has both endpoints strictly
        /// dominated by this block.
        has_sub_cycle: BitSet<RBlockId>,
        /// True when the CFG contains an irreducible retreating edge (`rpo[w] <= rpo[u]` with `w`
        /// not dominating `u`).
        has_irreducible: bool,
        /// When `!has_irreducible`, maximum `dom_depth[h]` over all natural-loop headers `h` whose
        /// natural loop contains this block (`0` if not in any natural loop).
        max_loop_header_depth: IndexVec<RBlockId, u32>,
    },
}

fn cfg_has_retreating_edge(cfg: &Cfg) -> bool {
    for &u in &cfg.doms.rpo {
        let Some(ord_u) = cfg.doms.order[u] else {
            continue;
        };
        for &w in &cfg.doms.succs[u] {
            if cfg.doms.order[w].is_some_and(|ord_w| ord_w <= ord_u) {
                return true;
            }
        }
    }
    false
}

impl DomLoopInfo {
    fn build(cfg: &Cfg) -> Self {
        let n = cfg.doms.succs.len();
        if n == 0 || cfg.doms.rpo.is_empty() || !cfg_has_retreating_edge(cfg) {
            return Self::Acyclic;
        }
        let mut dom_tin: IndexVec<RBlockId, u32> = IndexVec::from_elem(0u32, n);
        let mut dom_tout: IndexVec<RBlockId, u32> = IndexVec::from_elem(0u32, n);
        let mut dom_depth: IndexVec<RBlockId, u32> = IndexVec::from_elem(0u32, n);
        let mut has_sub_cycle: BitSet<RBlockId> = BitSet::with_capacity(n);
        let mut max_loop_header_depth: IndexVec<RBlockId, u32> = IndexVec::from_elem(0u32, n);

        let mut children: IndexVec<RBlockId, Vec<RBlockId>> = IndexVec::from_elem(Vec::new(), n);
        for &b in &cfg.doms.rpo {
            if let Some(p) = cfg.doms.idom[b] {
                children[p].push(b);
            }
        }
        let root = cfg.doms.rpo[0];
        let mut postorder: Vec<RBlockId> = Vec::with_capacity(cfg.doms.rpo.len());
        let mut timer = 1u32;
        dom_tin[root] = timer;
        dom_depth[root] = 1;
        let mut stack: Vec<(RBlockId, usize)> = vec![(root, 0)];
        while let Some((u, next_child)) = stack.last_mut() {
            let u_bb = *u;
            if *next_child < children[u_bb].len() {
                let c = children[u_bb][*next_child];
                *next_child += 1;
                timer += 1;
                dom_tin[c] = timer;
                dom_depth[c] = dom_depth[u_bb] + 1;
                stack.push((c, 0));
            } else {
                dom_tout[u_bb] = timer;
                postorder.push(u_bb);
                stack.pop();
            }
        }

        let dom_raw = |a: RBlockId, b: RBlockId| -> bool {
            dom_tin[a] != 0 && dom_tin[a] <= dom_tin[b] && dom_tout[b] <= dom_tout[a]
        };

        let mut is_header: BitSet<RBlockId> = BitSet::with_capacity(n);
        let mut has_irreducible = false;
        for &u in &cfg.doms.rpo {
            let Some(ord_u) = cfg.doms.order[u] else {
                continue;
            };
            for &w in &cfg.doms.succs[u] {
                let Some(ord_w) = cfg.doms.order[w] else {
                    continue;
                };
                if ord_w > ord_u {
                    continue;
                }
                if dom_raw(w, u) {
                    is_header.insert(w);
                    if let Some(p) = cfg.doms.idom[w] {
                        has_sub_cycle.insert(p);
                    }
                } else {
                    has_irreducible = true;
                    if let Some(lca) = cfg.dom_lca(u, w) {
                        if lca != u && lca != w {
                            has_sub_cycle.insert(lca);
                        } else if let Some(p) = cfg.doms.idom[lca] {
                            has_sub_cycle.insert(p);
                        }
                    }
                }
            }
        }
        for &u in &postorder {
            if has_sub_cycle.contains(u) {
                if let Some(p) = cfg.doms.idom[u] {
                    has_sub_cycle.insert(p);
                }
            }
        }

        if !has_irreducible && !is_header.is_empty() {
            let mut headers: Vec<RBlockId> = is_header.iter().collect();
            headers.sort_unstable_by(|&a, &b| dom_depth[b].cmp(&dom_depth[a]).then(a.cmp(&b)));
            let mut uf: IndexVec<RBlockId, RBlockId> = IndexVec::from_fn(n, |b| b);
            let find = |uf: &mut IndexVec<RBlockId, RBlockId>, mut x: RBlockId| -> RBlockId {
                let mut root = x;
                while uf[root] != root {
                    root = uf[root];
                }
                while uf[x] != root {
                    let next = uf[x];
                    uf[x] = root;
                    x = next;
                }
                root
            };
            let mut stamps: IndexVec<RBlockId, u32> = IndexVec::from_elem(0u32, n);
            let mut epoch = 0u32;
            let mut work: Vec<RBlockId> = Vec::new();
            let mut body_nodes: Vec<RBlockId> = Vec::new();
            for h in headers {
                epoch += 1;
                let dh = dom_depth[h];
                max_loop_header_depth[h] = max_loop_header_depth[h].max(dh);
                work.clear();
                body_nodes.clear();
                stamps[h] = epoch;
                for pred in cfg.reachable_preds(h) {
                    if dom_raw(h, pred) {
                        let rp = find(&mut uf, pred);
                        if rp != h && stamps[rp] != epoch {
                            stamps[rp] = epoch;
                            work.push(rp);
                        }
                    }
                }
                while let Some(w) = work.pop() {
                    body_nodes.push(w);
                    max_loop_header_depth[w] = max_loop_header_depth[w].max(dh);
                    for pred in cfg.reachable_preds(w) {
                        let rp = find(&mut uf, pred);
                        if rp != h && stamps[rp] != epoch {
                            stamps[rp] = epoch;
                            work.push(rp);
                        }
                    }
                }
                for &w in &body_nodes {
                    uf[w] = h;
                }
            }
        }

        Self::Cyclic {
            dom_tin,
            dom_tout,
            dom_depth,
            has_sub_cycle,
            has_irreducible,
            max_loop_header_depth,
        }
    }

    #[cfg(test)]
    fn has_irreducible(&self) -> bool {
        match self {
            Self::Acyclic => false,
            Self::Cyclic {
                has_irreducible, ..
            } => *has_irreducible,
        }
    }

    /// Returns `true` only when `consume_bb` is provably unable to reach itself without passing
    /// through `root_bb` (never returns a false positive for `cannot_self_reach`).
    #[inline]
    fn cannot_self_reach_without(
        &self,
        cfg: &Cfg,
        consume_bb: RBlockId,
        root_bb: RBlockId,
    ) -> bool {
        if consume_bb == root_bb {
            return true;
        }
        match self {
            Self::Acyclic => cfg.doms.is_reachable(consume_bb),
            Self::Cyclic {
                dom_tin,
                dom_tout,
                dom_depth,
                has_sub_cycle,
                has_irreducible,
                max_loop_header_depth,
            } => {
                let (Some(&r_tin), Some(&c_tin)) = (dom_tin.get(root_bb), dom_tin.get(consume_bb))
                else {
                    return false;
                };
                if r_tin == 0 || r_tin > c_tin || dom_tout[consume_bb] > dom_tout[root_bb] {
                    return false;
                }
                // Any cycle containing `consume_bb` that avoids its dominator `root_bb` must stay
                // strictly inside `root_bb`'s dominance subtree and therefore use a retreating edge
                // inside it.
                if !has_sub_cycle.contains(root_bb) {
                    return true;
                }
                // In a reducible CFG, any cycle inside `root_bb`'s strict dominance subtree lies
                // inside some natural loop whose header has `dom_depth > dom_depth[root_bb]`.
                !*has_irreducible && max_loop_header_depth[consume_bb] <= dom_depth[root_bb]
            }
        }
    }
}

/// Lazily computed per-function use/freshness cache invalidated only when a sub-pass mutates
/// `func`. Shares [`DefUse`] through the caller's [`DefUseCache`].
pub(super) struct CopyElideCache {
    sites: Option<IndexVec<ValueId, Vec<UseLoc>>>,
    fresh: Option<IndexVec<ValueId, bool>>,
    disjoint: Option<DisjointFieldsCache>,
    /// Derived solely from immutable `cfg`; persists across `invalidate()`.
    dom_loop: Option<DomLoopInfo>,
}

/// Result of pre-PEA copy elision, tracking whether any scalarizable `Copy` was deferred to
/// post-PEA so post-PEA can skip completely when nothing changed and none was deferred.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct CopyElideOutcome {
    pub(super) changed: bool,
    pub(super) skipped_scalarizable: bool,
}

type IncomingEdges<'f> = IndexVec<RBlockId, Vec<(RBlockId, &'f [ValueId])>>;

impl CopyElideCache {
    pub(super) fn new() -> Self {
        Self {
            sites: None,
            fresh: None,
            disjoint: None,
            dom_loop: None,
        }
    }

    fn invalidate(&mut self, du_cache: &mut DefUseCache) {
        du_cache.invalidate();
        self.sites = None;
        self.fresh = None;
        self.disjoint = None;
    }

    fn sites(&mut self, func: &Func) -> &IndexVec<ValueId, Vec<UseLoc>> {
        self.sites
            .get_or_insert_with(|| build_use_sites(func).into())
    }

    fn du_and_sites<'a>(
        &'a mut self,
        du_cache: &'a mut DefUseCache,
        func: &Func,
    ) -> (&'a DefUse, &'a IndexVec<ValueId, Vec<UseLoc>>) {
        let du = du_cache.get(func);
        let sites = self
            .sites
            .get_or_insert_with(|| build_use_sites(func).into());
        (du, sites)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shares DefUseCache, CfgReach, RefTypeCache, and optional prebuilt incoming edges"
    )]
    fn ensure_fresh_with_incoming<'a, 'cfg>(
        &'a mut self,
        du_cache: &'a mut DefUseCache,
        func: &Func,
        table: &TypeTable,
        cfg: &'cfg Cfg,
        reach_cache: &mut Option<CfgReach<'cfg>>,
        ref_cache: &mut RefTypeCache,
        prebuilt_incoming: Option<&IncomingEdges<'_>>,
    ) -> FreshView<'a> {
        let du = du_cache.get(func);
        let sites = self
            .sites
            .get_or_insert_with(|| build_use_sites(func).into());
        if self.fresh.is_none() {
            let reach = reach_cache.get_or_insert_with(|| CfgReach::new(cfg));
            let owned_incoming: IncomingEdges<'_>;
            let incoming = match prebuilt_incoming {
                Some(inc) => inc,
                None => {
                    owned_incoming = Cfg::incoming_edges(func).into();
                    &owned_incoming
                }
            };
            let scan_ctx = FreshScanCtx {
                func,
                table,
                cfg,
                du,
                incoming,
                sites,
            };
            let mut caches = OwnershipCaches {
                reach,
                ref_cache,
                disjoint: &mut self.disjoint,
                dom_loop: &mut self.dom_loop,
            };
            self.fresh = Some(compute_fresh_owned(&scan_ctx, &mut caches));
        }
        FreshView {
            du,
            sites,
            fresh: self.fresh.as_ref().expect("fresh computed"),
            disjoint: &mut self.disjoint,
            dom_loop: &mut self.dom_loop,
        }
    }
}

struct FreshView<'a> {
    du: &'a DefUse,
    sites: &'a IndexVec<ValueId, Vec<UseLoc>>,
    fresh: &'a IndexVec<ValueId, bool>,
    disjoint: &'a mut Option<DisjointFieldsCache>,
    dom_loop: &'a mut Option<DomLoopInfo>,
}

/// Deduplicates non-mutated block parameters that receive identical incoming arguments on every
/// edge targeting the block.
fn dedup_block_params(
    func: &mut FuncMut<'_>,
    cfg: &Cfg,
    cache: &mut CopyElideCache,
    du_cache: &mut DefUseCache,
) -> bool {
    if func.blocks.len() <= 1
        || !func
            .blocks
            .iter_enumerated()
            .any(|(bb, block)| bb != FuncBuilder::ENTRY && !block.params.is_empty())
    {
        return false;
    }

    let replace_val: Vec<(ValueId, ValueId)> = {
        let incoming: IncomingEdges<'_> = Cfg::incoming_edges(func).into();
        let has_candidate = func.blocks.iter_enumerated().skip(1).any(|(bb, block)| {
            if block.params.is_empty() {
                return false;
            }
            let edges = &incoming[bb];
            if edges.is_empty() {
                return false;
            }
            if let &[(pred, args)] = edges.as_slice() {
                if pred != bb && cfg.doms.is_reachable(pred) && cfg.doms.dominates(pred, bb) {
                    return block.params.iter().enumerate().any(|(pos, &param)| {
                        args.get(pos).is_some_and(|&arg| {
                            arg != param
                                && func.values[param].ty == func.values[arg].ty
                                && func.values[param].carrier == func.values[arg].carrier
                        })
                    });
                }
            }
            let p_len = block.params.len();
            if p_len <= 1 {
                return false;
            }
            if p_len > 64 {
                return true;
            }
            let first_args = edges[0].1;
            for j in 1..p_len {
                let pj = block.params[j];
                let dj = func.values[pj];
                let Some(&first_aj) = first_args.get(j) else {
                    continue;
                };
                for (i, &pi) in block.params.iter().enumerate().take(j) {
                    let di = func.values[pi];
                    if di.ty != dj.ty || di.carrier != dj.carrier {
                        continue;
                    }
                    let Some(&first_ai) = first_args.get(i) else {
                        continue;
                    };
                    if first_ai != first_aj && !(first_ai == pi && first_aj == pj) {
                        continue;
                    }
                    if edges[1..].iter().all(|(_, args)| {
                        let (Some(&ai), Some(&aj)) = (args.get(i), args.get(j)) else {
                            return false;
                        };
                        ai == aj || (ai == pi && aj == pj)
                    }) {
                        return true;
                    }
                }
            }
            false
        });
        if !has_candidate {
            return false;
        }

        let mut mutated: BitSet<ValueId> = BitSet::with_capacity(func.values.len());
        let use_cached_sites = cache.sites.is_some();
        let mut used_fallback: BitSet<ValueId> = if use_cached_sites {
            BitSet::new()
        } else {
            BitSet::with_capacity(func.values.len())
        };
        for block in &func.blocks {
            for op in block.all_ops() {
                if !use_cached_sites {
                    op.kind.for_each_use(|v| {
                        used_fallback.insert(v);
                    });
                }
                match &op.kind {
                    OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                        mutated.insert(*base);
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        mutable: true,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        mutable: true,
                        ..
                    } => {
                        mutated.insert(*v);
                    }
                    OpKind::Drop {
                        root: Root::Value(v),
                        glue,
                        ..
                    } if !matches!(glue, DropGlue::None) => {
                        mutated.insert(*v);
                    }
                    OpKind::Move(v) => {
                        // Never forward into or out of a moved value: doing so could introduce a
                        // `UseAfterMove` on another path or turn `Move(param)` into `Move(arg)`.
                        mutated.insert(*v);
                    }
                    _ => {}
                }
            }
            if !use_cached_sites {
                block.term.for_each_use(|v| {
                    used_fallback.insert(v);
                });
            }
        }

        let is_used = |v: ValueId| -> bool {
            if let Some(ref sites) = cache.sites {
                !sites[v].is_empty()
            } else {
                used_fallback.contains(v)
            }
        };
        let mut replace_val: Vec<(ValueId, ValueId)> = Vec::new();

        for (bb, block) in func.blocks.iter_enumerated() {
            if bb == FuncBuilder::ENTRY || block.params.is_empty() {
                continue;
            }
            let edges = &incoming[bb];
            if edges.is_empty() {
                continue;
            }
            // Single-predecessor trivial block parameter forwarding: when `bb` has exactly one
            // incoming edge from a dominating predecessor `pred != bb` and neither `param` nor
            // `arg` is mutated, forward all uses of `param` directly to `arg` so
            // `forward_slice_views` and `sink_pure_ops` see through scalarized single-pred merges
            // in the very same round.
            if let &[(pred, args)] = edges.as_slice() {
                if pred != bb && cfg.doms.is_reachable(pred) && cfg.doms.dominates(pred, bb) {
                    for (pos, &param) in block.params.iter().enumerate() {
                        if !is_used(param) || mutated.contains(param) {
                            continue;
                        }
                        let Some(&arg) = args.get(pos) else {
                            continue;
                        };
                        if arg == param || mutated.contains(arg) {
                            continue;
                        }
                        let dp = func.values[param];
                        let da = func.values[arg];
                        if dp.ty == da.ty && dp.carrier == da.carrier {
                            replace_val.push((param, arg));
                        }
                    }
                    continue;
                }
            }
            if block.params.len() <= 1 {
                continue;
            }
            let mut keep_for_pos: Vec<Option<usize>> = vec![None; block.params.len()];
            for j in 1..block.params.len() {
                let pj = block.params[j];
                if !is_used(pj) || mutated.contains(pj) {
                    continue;
                }
                let dj = func.values[pj];
                for i in 0..j {
                    if keep_for_pos[i].is_some() {
                        continue;
                    }
                    let pi = block.params[i];
                    if mutated.contains(pi) {
                        continue;
                    }
                    let di = func.values[pi];
                    if di.ty != dj.ty || di.carrier != dj.carrier {
                        continue;
                    }
                    let all_match = edges.iter().all(|(_, args)| {
                        let (Some(&ai), Some(&aj)) = (args.get(i), args.get(j)) else {
                            return false;
                        };
                        ai == aj || (ai == pi && aj == pj)
                    });
                    if all_match {
                        keep_for_pos[j] = Some(i);
                        replace_val.push((pj, pi));
                        break;
                    }
                }
            }
        }
        replace_val
    };

    if replace_val.is_empty() {
        return false;
    }

    // Rewrite every operand use of merged params across the function, leaving the now-unused
    // duplicate parameter definitions in place so `Func::verify` stays valid until `dce` compacts.
    substitute_dense(func.raw_mut(), &replace_val);
    cache.invalidate(du_cache);
    true
}

struct FreshScanCtx<'a, 'f> {
    func: &'a Func,
    table: &'a TypeTable,
    cfg: &'a Cfg,
    du: &'a DefUse,
    incoming: &'a IncomingEdges<'f>,
    sites: &'a IndexVec<ValueId, Vec<UseLoc>>,
}

struct OwnershipCaches<'a, 'cfg> {
    reach: &'a mut CfgReach<'cfg>,
    ref_cache: &'a mut RefTypeCache,
    disjoint: &'a mut Option<DisjointFieldsCache>,
    dom_loop: &'a mut Option<DomLoopInfo>,
}

/// Whether `root`'s distinct fields are guaranteed disjoint (no shared mutable JS object across
/// two different field indices), memoized per `(ValueId, depth)` in `cache`.
fn root_has_disjoint_fields(
    ctx: &FreshScanCtx<'_, '_>,
    cache: &mut DisjointFieldsCache,
    root: ValueId,
    depth: u8,
) -> bool {
    let FreshScanCtx {
        func,
        table,
        cfg,
        du,
        incoming,
        ..
    } = *ctx;
    if depth == 0 {
        return false;
    }
    if let Some(cached) = cache.get(root, depth) {
        return cached;
    }
    let result = if !is_disjoint_field_aggregate_ty(table, func.values[root].ty) {
        false
    } else if let Some((bb, pos)) = du.param_site(root) {
        if bb == FuncBuilder::ENTRY {
            !is_ptr_or_ref(table, func.values[root].ty)
        } else if is_ptr_or_ref(table, func.values[root].ty) {
            false
        } else {
            let edges = &incoming[bb];
            let mut saw_other = false;
            let all_ok = edges
                .iter()
                .filter(|(pred, _)| cfg.doms.is_reachable(*pred))
                .all(|&(_, args)| {
                    let Some(&arg) = args.get(pos) else {
                        return false;
                    };
                    if arg == root {
                        return true;
                    }
                    saw_other = true;
                    root_has_disjoint_fields(ctx, cache, arg, depth - 1)
                });
            saw_other && all_ok
        }
    } else if du
        .def_site(root)
        .is_some_and(|(bb, oi)| is_taken_niche_move(func, table, du, bb, oi))
    {
        true
    } else {
        match du.def_kind(func, root) {
            Some(OpKind::Copy(_)) => true,
            Some(OpKind::Repeat { v, .. }) => {
                !table.needs_clone(func.values[*v].ty) || table.is_zst(func.values[*v].ty)
            }
            Some(OpKind::Move(src)) => root_has_disjoint_fields(ctx, cache, *src, depth - 1),
            Some(OpKind::Cast {
                kind: CastKind::Transmute,
                v,
                ..
            }) => root_has_disjoint_fields(ctx, cache, *v, depth - 1),
            Some(OpKind::Field { base, .. }) => {
                root_has_disjoint_fields(ctx, cache, *base, depth - 1)
            }
            Some(OpKind::Call {
                semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                ..
            }) => !is_ptr_or_ref(table, func.values[root].ty),
            Some(OpKind::NativeMap(m))
                if matches!(
                    m.action,
                    NativeMapAction::New
                        | NativeMapAction::WithCapacity { .. }
                        | NativeMapAction::Insert { .. }
                        | NativeMapAction::Remove { .. }
                ) =>
            {
                !is_ptr_or_ref(table, func.values[root].ty)
            }
            Some(OpKind::NativeRc(rc))
                if rc.is_alloc()
                    || matches!(
                        rc.action,
                        mires_jir_ssa::repr::NativeRcAction::NewCyclicInit { .. }
                            | mires_jir_ssa::repr::NativeRcAction::TryTake { .. }
                            | mires_jir_ssa::repr::NativeRcAction::WeakUpgrade { .. }
                    ) =>
            {
                !is_ptr_or_ref(table, func.values[root].ty)
            }
            Some(OpKind::NativeVec(nv))
                if !matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::FromRawParts { .. }
                ) =>
            {
                !is_ptr_or_ref(table, func.values[root].ty)
            }
            Some(OpKind::SoaVec(_)) => !is_ptr_or_ref(table, func.values[root].ty),
            Some(OpKind::Aggregate { fields, .. }) => {
                let mut seen = BTreeSet::new();
                fields
                    .iter()
                    .all(|&f| !table.needs_clone(func.values[f].ty) || seen.insert(f))
            }
            _ => false,
        }
    };
    cache.insert(root, depth, result);
    result
}

/// True when `other_ty` cannot be mutated through to store a leaked reference out of a call or
/// closure capture (allows immutable `&T`, plain non-pointer values, and `&mut U` whose pointee
/// contains no Rust references).
fn is_non_escaping_other_arg(
    table: &TypeTable,
    ref_cache: &mut RefTypeCache,
    other_ty: TypeId,
) -> bool {
    let peeled = table.peeled(other_ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference {
            pointee,
            mutable: true,
        }) => !ref_cache.contains_reference(table, *pointee),
        Some(TypeKind::RawPointer { .. }) => false,
        _ => true,
    }
}

fn loc_strictly_before_consume(
    reach: &mut CfgReach<'_>,
    loc: UseLoc,
    consume_loc: UseLoc,
    extra_after_bb: Option<RBlockId>,
    root_bb: RBlockId,
) -> bool {
    let consume_bb = consume_loc.block();
    match loc {
        UseLoc::Op(u_bb, u_oi) => {
            let ok_before = match consume_loc {
                UseLoc::Op(_, c_oi) if u_bb == consume_bb => u_oi < c_oi,
                UseLoc::Term(_) if u_bb == consume_bb => true,
                _ => !reach.can_reach_without(consume_bb, u_bb, root_bb),
            };
            let ok_after = extra_after_bb.is_none_or(|after_bb| {
                after_bb == root_bb
                    || (after_bb != u_bb && !reach.can_reach_without(after_bb, u_bb, root_bb))
            });
            ok_before && ok_after
        }
        UseLoc::Term(u_bb) => {
            let ok_before =
                u_bb != consume_bb && !reach.can_reach_without(consume_bb, u_bb, root_bb);
            let ok_after = extra_after_bb.is_none_or(|after_bb| {
                after_bb == root_bb
                    || (after_bb != u_bb && !reach.can_reach_without(after_bb, u_bb, root_bb))
            });
            ok_before && ok_after
        }
    }
}

#[derive(Clone, Copy)]
struct ConsumeTarget {
    consume_loc: UseLoc,
    extra_after_bb: Option<RBlockId>,
    root_bb: RBlockId,
}

/// True when `borrow_res` (an immutable `BorrowView { root: Root::Value(_), mutable: false }`)
/// only feeds short-lived read-only uses (scalar `Deref`, `Drop(None)`, local closure `Aggregate`
/// / `BorrowView` / `Unsize` envelopes, or direct Rust calls whose other `&mut` pointees cannot
/// receive references and whose pointer-carrying results are dead on every path from
/// `consume_loc`) that all execute strictly before `consume_loc`.
fn is_dead_readonly_borrow_before(
    ctx: &FreshScanCtx<'_, '_>,
    caches: &mut OwnershipCaches<'_, '_>,
    borrow_res: ValueId,
    target: ConsumeTarget,
) -> bool {
    let func = ctx.func;
    let table = ctx.table;
    let sites = ctx.sites;
    let reach = &mut *caches.reach;
    let ref_cache = &mut *caches.ref_cache;
    let ConsumeTarget {
        consume_loc,
        extra_after_bb,
        root_bb,
    } = target;
    let consume_bb = consume_loc.block();
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    let mut stack: Vec<ValueId> = vec![borrow_res];
    visited.insert(borrow_res);

    while let Some(v) = stack.pop() {
        for &loc in &sites[v] {
            if !loc_strictly_before_consume(reach, loc, consume_loc, extra_after_bb, root_bb) {
                return false;
            }
            let UseLoc::Op(u_bb, u_oi) = loc else {
                // `block.all_ops()` already visits `RTerm::Invoke::op` as a `UseLoc::Op` site;
                // accept the matching `UseLoc::Term` entry when `v` is NOT passed as an edge arg.
                let UseLoc::Term(u_bb) = loc else {
                    return false;
                };
                if matches!(
                    func.blocks[u_bb].term,
                    crate::jir::repr::RTerm::Invoke { .. }
                ) && func.blocks[u_bb]
                    .term
                    .edges()
                    .iter()
                    .all(|(_, args)| !args.contains(&v))
                {
                    continue;
                }
                return false;
            };
            let Some(u_op) = func.blocks[u_bb].op(u_oi) else {
                return false;
            };
            match &u_op.kind {
                OpKind::Copy(x) | OpKind::Move(x) if *x == v => {
                    let Some(res) = u_op.result else {
                        return false;
                    };
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Deref(x) if *x == v => {
                    if u_op
                        .result
                        .is_some_and(|r| table.needs_clone(func.values[r].ty))
                    {
                        return false;
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    if !fields.iter().all(|&f| {
                        f == v || is_non_escaping_other_arg(table, ref_cache, func.values[f].ty)
                    }) {
                        return false;
                    }
                    let Some(res) = u_op.result else {
                        return false;
                    };
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: x,
                    ..
                } if *x == v => {}
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    mutable: false,
                } if *r == v && !path.iter().any(|p| matches!(p, Proj::Index(i) if *i == v)) => {
                    let Some(res) = u_op.result else {
                        return false;
                    };
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::SliceView { ptr, len } if *ptr == v && *len != v => {
                    let Some(res) = u_op.result else {
                        return false;
                    };
                    if !is_immutable_ref_ty(table, func.values[res].ty) {
                        return false;
                    }
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Subtype,
                    v: x,
                    ..
                } if *x == v => {
                    let Some(res) = u_op.result else {
                        return false;
                    };
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct { .. },
                    args,
                    semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                    ..
                } => {
                    if let Some(res) = u_op.result {
                        if ref_cache.contains_reference(table, func.values[res].ty) {
                            // A call returning a reference is still safe if `res` is never
                            // observed on any path reaching `consume_loc`.
                            let res_dead_at_consume = sites[res].iter().all(|&rloc| match rloc {
                                UseLoc::Op(r_bb, r_oi) => {
                                    let r_op = func.blocks[r_bb].op(r_oi);
                                    let is_tag_or_nop = r_op.is_some_and(|o| {
                                        matches!(
                                            o.kind,
                                            OpKind::Discriminant(_)
                                                | OpKind::Drop {
                                                    glue: DropGlue::None,
                                                    ..
                                                }
                                        )
                                    });
                                    if is_tag_or_nop {
                                        loc_strictly_before_consume(
                                            reach,
                                            rloc,
                                            consume_loc,
                                            extra_after_bb,
                                            root_bb,
                                        )
                                    } else {
                                        r_bb != consume_bb
                                            && !reach.can_reach_without(consume_bb, r_bb, root_bb)
                                            && !reach.can_reach_without(r_bb, consume_bb, root_bb)
                                            && extra_after_bb.is_none_or(|after_bb| {
                                                after_bb == root_bb
                                                    || (after_bb != r_bb
                                                        && !reach.can_reach_without(
                                                            after_bb, r_bb, root_bb,
                                                        ))
                                            })
                                    }
                                }
                                UseLoc::Term(r_bb) => {
                                    let is_switch_only = matches!(
                                        &func.blocks[r_bb].term,
                                        crate::jir::repr::RTerm::Switch { scrut, .. }
                                            if *scrut == res
                                    );
                                    if is_switch_only {
                                        r_bb != consume_bb
                                            && !reach.can_reach_without(consume_bb, r_bb, root_bb)
                                    } else {
                                        r_bb != consume_bb
                                            && !reach.can_reach_without(consume_bb, r_bb, root_bb)
                                            && !reach.can_reach_without(r_bb, consume_bb, root_bb)
                                            && extra_after_bb.is_none_or(|after_bb| {
                                                after_bb == root_bb
                                                    || (after_bb != r_bb
                                                        && !reach.can_reach_without(
                                                            after_bb, r_bb, root_bb,
                                                        ))
                                            })
                                    }
                                }
                            });
                            if !res_dead_at_consume {
                                return false;
                            }
                        }
                    }
                    for &arg in args {
                        if arg == v {
                            continue;
                        }
                        if !is_non_escaping_other_arg(table, ref_cache, func.values[arg].ty) {
                            return false;
                        }
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

/// Core ownership-transfer predicate: returns `Some(root)` iff consuming `src` at `consume_loc`
/// (with optional `extra_after_bb` that receives the transferred value, such as a target block
/// for an edge transfer) has ZERO overlapping live uses of `src`'s ownership root `root` that can
/// execute concurrently with or after `consume_loc` on the same dynamic definition of `root`.
fn is_exclusively_consumed_at(
    ctx: &FreshScanCtx<'_, '_>,
    caches: &mut OwnershipCaches<'_, '_>,
    fresh: &IndexVec<ValueId, bool>,
    src: ValueId,
    consume_loc: UseLoc,
    extra_after_bb: Option<RBlockId>,
) -> Option<ValueId> {
    let FreshScanCtx {
        func,
        table,
        cfg,
        du,
        sites,
        ..
    } = *ctx;
    if !fresh[src] {
        return None;
    }
    let (root, consume_tag) = trace_ownership_root(func, du, fresh.as_slice(), src);
    let root_bb = du.def_block(root)?;
    let consume_bb = consume_loc.block();

    // At most one execution of `consume_bb` per dynamic definition of `root`.
    if consume_bb != root_bb {
        let dom_loop_ref = caches
            .dom_loop
            .get_or_insert_with(|| DomLoopInfo::build(cfg));
        if !dom_loop_ref.cannot_self_reach_without(cfg, consume_bb, root_bb)
            && caches
                .reach
                .can_reach_without(consume_bb, consume_bb, root_bb)
        {
            return None;
        }
    }
    if let Some(after_bb) = extra_after_bb {
        if after_bb != root_bb
            && caches
                .reach
                .can_reach_without(after_bb, consume_bb, root_bb)
        {
            return None;
        }
    }

    // Check multiplicity inside `consume_loc` itself (`src` must not appear twice in the same
    // op/terminator when we are transferring exclusive ownership).
    let mut self_count = 0usize;
    match consume_loc {
        UseLoc::Op(bb, oi) => {
            func.blocks[bb].op(oi)?.kind.for_each_use(|v| {
                if v == src {
                    self_count += 1;
                }
            });
        }
        UseLoc::Term(bb) => {
            // Count live terminator uses (ignoring edge arguments fed into dead block params left
            // behind by `dedup_block_params` before `dce` sweeps them).
            let term = &func.blocks[bb].term;
            match term {
                crate::jir::repr::RTerm::Switch { scrut, .. } if *scrut == src => {
                    self_count += 1;
                }
                crate::jir::repr::RTerm::Return(Some(v))
                | crate::jir::repr::RTerm::Throw(Some(v))
                    if *v == src =>
                {
                    self_count += 1;
                }
                crate::jir::repr::RTerm::Invoke { op, .. } => {
                    op.kind.for_each_use(|v| {
                        if v == src {
                            self_count += 1;
                        }
                    });
                }
                _ => {}
            }
            for (target, args) in term.edges() {
                let target_params = &func.blocks[target].params;
                for (pos, &arg) in args.iter().enumerate() {
                    if arg == src
                        && target_params
                            .get(pos)
                            .is_some_and(|&p| !sites[p].is_empty())
                    {
                        self_count += 1;
                    }
                }
            }
        }
    }
    if self_count != 1 {
        return None;
    }

    let disjoint_ok = consume_tag.is_some() && {
        let cache = caches
            .disjoint
            .get_or_insert_with(|| DisjointFieldsCache::new(func.values.len()));
        root_has_disjoint_fields(ctx, cache, root, 4)
    };
    let family = collect_family(func, sites.as_slice(), root);
    let target = ConsumeTarget {
        consume_loc,
        extra_after_bb,
        root_bb,
    };

    for (&member, &m_tag) in &family {
        let overlaps = if disjoint_ok {
            field_tags_overlap(consume_tag, m_tag)
        } else {
            true
        };
        if !overlaps {
            continue;
        }
        for &loc in &sites[member] {
            if loc == consume_loc {
                // Verify no *other* overlapping family member is also consumed in `consume_loc`.
                if member != src {
                    return None;
                }
                continue;
            }
            match loc {
                UseLoc::Op(u_bb, u_oi) => {
                    let u_op = func.blocks[u_bb].op(u_oi)?;
                    // Moving `src` at `consume_loc` invalidates `src` along every path leaving
                    // `consume_loc` (`Func::verify` `UseAfterMove`), so NO use of `src` itself —
                    // not even a dead `Field(src, ..)` or `Move(src)` — may execute at/after
                    // `consume_loc` without re-defining `root`.
                    if member == src {
                        let reachable_after = match consume_loc {
                            UseLoc::Op(_, c_oi) if u_bb == consume_bb => u_oi >= c_oi,
                            UseLoc::Term(_) if u_bb == consume_bb => false,
                            _ => caches.reach.can_reach_without(consume_bb, u_bb, root_bb),
                        };
                        let after_edge_reaches = extra_after_bb.is_some_and(|after_bb| {
                            after_bb != root_bb
                                && (after_bb == u_bb
                                    || caches.reach.can_reach_without(after_bb, u_bb, root_bb))
                        });
                        if reachable_after || after_edge_reaches {
                            return None;
                        }
                        // Also a `Move(src)` strictly *before* `consume_loc` would make
                        // `consume_loc` itself a `UseAfterMove`.
                        if matches!(u_op.kind, OpKind::Move(m_src) if m_src == src) {
                            let moves_before = match consume_loc {
                                UseLoc::Op(_, c_oi) if u_bb == consume_bb => u_oi < c_oi,
                                UseLoc::Term(_) if u_bb == consume_bb => true,
                                _ => caches.reach.can_reach_without(u_bb, consume_bb, root_bb),
                            };
                            if moves_before {
                                return None;
                            }
                        }
                    }
                    if let Some(res) = u_op.result {
                        if family.contains_key(&res) {
                            if matches!(u_op.kind, OpKind::Move(_)) {
                                continue;
                            }
                            if let OpKind::Field { .. } = u_op.kind {
                                if table.needs_clone(func.values[res].ty) {
                                    continue;
                                }
                            }
                        }
                    }
                    let is_readonly = match &u_op.kind {
                        OpKind::Discriminant(_) | OpKind::VtableEq { .. } => true,
                        // A preceding cloning `Copy(member)` creates an independent deep clone
                        // strictly before `consume_loc`, so promoting the final `Copy` to `Move`
                        // (e.g. `AABB { lower: p.slice(), upper: p }`) preserves value semantics.
                        OpKind::Copy(x)
                            if *x == member
                                && table.needs_clone(func.values[member].ty)
                                && u_op.result.is_some_and(|r| {
                                    func.values[r].carrier == Carrier::Baseline
                                        && func.values[r].ty == func.values[member].ty
                                }) =>
                        {
                            true
                        }
                        OpKind::Field { .. } => u_op
                            .result
                            .is_some_and(|r| !table.needs_clone(func.values[r].ty)),
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => true,
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            mutable: false,
                            ..
                        } if *r == member => u_op.result.is_some_and(|bres| {
                            is_dead_readonly_borrow_before(ctx, caches, bres, target)
                        }),
                        _ => false,
                    };
                    if is_readonly {
                        if !loc_strictly_before_consume(
                            caches.reach,
                            loc,
                            consume_loc,
                            extra_after_bb,
                            root_bb,
                        ) {
                            return None;
                        }
                    } else {
                        let ok_excl = u_bb != consume_bb
                            && !caches.reach.can_reach_without(consume_bb, u_bb, root_bb)
                            && !caches.reach.can_reach_without(u_bb, consume_bb, root_bb);
                        let ok_after = extra_after_bb.is_none_or(|after_bb| {
                            after_bb == root_bb
                                || (after_bb != u_bb
                                    && !caches.reach.can_reach_without(after_bb, u_bb, root_bb))
                        });
                        if !ok_excl || !ok_after {
                            return None;
                        }
                    }
                }
                UseLoc::Term(u_bb) => {
                    let ok_excl = u_bb != consume_bb
                        && !caches.reach.can_reach_without(consume_bb, u_bb, root_bb)
                        && !caches.reach.can_reach_without(u_bb, consume_bb, root_bb);
                    let ok_after = extra_after_bb.is_none_or(|after_bb| {
                        after_bb == root_bb
                            || (after_bb != u_bb
                                && !caches.reach.can_reach_without(after_bb, u_bb, root_bb))
                    });
                    if !ok_excl || !ok_after {
                        return None;
                    }
                }
            }
        }
    }

    Some(root)
}

/// Computes the set of freshly-owned values (guaranteed unaliased with parameters/globals/cells/
/// dereferenced heap pointers, and transferred with exclusive ownership across `Aggregate` and
/// block-parameter boundaries).
fn compute_fresh_owned(
    ctx: &FreshScanCtx<'_, '_>,
    caches: &mut OwnershipCaches<'_, '_>,
) -> IndexVec<ValueId, bool> {
    let FreshScanCtx {
        func,
        table,
        cfg,
        du,
        incoming,
        ..
    } = *ctx;
    let n = func.values.len();
    let mut fresh: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n);
    if !has_any_clone_copy(func, table) {
        return fresh;
    }
    // Owned by-value entry parameters (non-reference, non-raw-pointer) are exclusively owned by
    // the callee in Rust's calling convention.
    if let Some(entry_block) = func.blocks.get(FuncBuilder::ENTRY) {
        let entry_has_preds = !cfg.doms.preds[FuncBuilder::ENTRY].is_empty();
        if !entry_has_preds {
            for &param in &entry_block.params {
                let def = func.values[param];
                if def.carrier == Carrier::Baseline && !is_ptr_or_ref(table, def.ty) {
                    fresh[param] = true;
                }
            }
        }
    }

    let mut reachable_incoming: IndexVec<RBlockId, Vec<(RBlockId, &[ValueId])>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    for &bb in &cfg.doms.rpo {
        if bb != FuncBuilder::ENTRY && !func.blocks[bb].params.is_empty() {
            reachable_incoming[bb] = incoming[bb]
                .iter()
                .copied()
                .filter(|(pred, _)| cfg.doms.is_reachable(*pred))
                .collect();
        }
    }

    let max_iters = if func.blocks.len() >= 512 { 3 } else { 8 };
    for _ in 0..max_iters {
        let mut changed = false;
        for &bb in &cfg.doms.rpo {
            if bb != FuncBuilder::ENTRY {
                let edges = &reachable_incoming[bb];
                if !edges.is_empty() {
                    for (pos, &param) in func.blocks[bb].params.iter().enumerate() {
                        if fresh[param] || func.values[param].carrier != Carrier::Baseline {
                            continue;
                        }
                        let mut has_non_self = false;
                        let all_exclusive = edges.iter().all(|&(pred, args)| {
                            let Some(&arg) = args.get(pos) else {
                                return false;
                            };
                            if arg == param {
                                return true;
                            }
                            has_non_self = true;
                            is_exclusively_consumed_at(
                                ctx,
                                caches,
                                &fresh,
                                arg,
                                UseLoc::Term(pred),
                                Some(bb),
                            )
                            .is_some()
                        });
                        if has_non_self && all_exclusive {
                            fresh[param] = true;
                            changed = true;
                        }
                    }
                }
            }
            for (oi, op) in func.blocks[bb].all_ops().enumerate() {
                let Some(res) = op.result else {
                    continue;
                };
                if fresh[res] {
                    continue;
                }
                let def = func.values[res];
                if def.carrier != Carrier::Baseline {
                    continue;
                }
                let is_fresh = match &op.kind {
                    OpKind::Copy(_)
                    | OpKind::SliceView { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. } => true,
                    OpKind::Repeat { v: elem, .. } => {
                        !is_ptr_or_ref(table, def.ty)
                            && (!table.needs_clone(func.values[*elem].ty)
                                || table.is_zst(func.values[*elem].ty))
                    }
                    OpKind::Call {
                        semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                        ..
                    } => !is_ptr_or_ref(table, def.ty),
                    OpKind::NativeMap(m)
                        if matches!(
                            m.action,
                            NativeMapAction::New
                                | NativeMapAction::WithCapacity { .. }
                                | NativeMapAction::Insert { .. }
                                | NativeMapAction::Remove { .. }
                        ) =>
                    {
                        !is_ptr_or_ref(table, def.ty)
                    }
                    OpKind::NativeRc(rc)
                        if rc.is_alloc()
                            || matches!(
                                rc.action,
                                mires_jir_ssa::repr::NativeRcAction::NewCyclicInit { .. }
                                    | mires_jir_ssa::repr::NativeRcAction::TryTake { .. }
                                    | mires_jir_ssa::repr::NativeRcAction::WeakUpgrade { .. }
                            ) =>
                    {
                        !is_ptr_or_ref(table, def.ty)
                    }
                    OpKind::NativeVec(nv)
                        if !matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::FromRawParts { .. }
                        ) =>
                    {
                        !is_ptr_or_ref(table, def.ty)
                    }
                    OpKind::SoaVec(_) => !is_ptr_or_ref(table, def.ty),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: src,
                        ..
                    } => {
                        !is_ptr_or_ref(table, def.ty)
                            && is_exclusively_consumed_at(
                                ctx,
                                caches,
                                &fresh,
                                *src,
                                UseLoc::Op(bb, oi),
                                None,
                            )
                            .is_some()
                    }
                    OpKind::Move(src) => {
                        fresh[*src] || is_taken_niche_move(func, table, du, bb, oi)
                    }
                    OpKind::Field { base, .. } => fresh[*base],
                    OpKind::Aggregate { fields, .. } => {
                        !is_ptr_or_ref(table, def.ty)
                            && fields.iter().all(|&f| {
                                let f_ty = func.values[f].ty;
                                !table.needs_clone(f_ty)
                                    || is_ptr_or_ref(table, f_ty)
                                    || is_exclusively_consumed_at(
                                        ctx,
                                        caches,
                                        &fresh,
                                        f,
                                        UseLoc::Op(bb, oi),
                                        None,
                                    )
                                    .is_some()
                            })
                    }
                    _ => false,
                };
                if is_fresh {
                    fresh[res] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    fresh
}

fn has_candidate_clone_copy(func: &Func, table: &TypeTable, cfg: &Cfg) -> bool {
    for &bb in &cfg.doms.rpo {
        for op in &func.blocks[bb].plain_ops {
            let (Some(copy_res), OpKind::Copy(src)) = (op.result, &op.kind) else {
                continue;
            };
            let copy_ty = func.values[copy_res].ty;
            if !table.needs_clone(copy_ty)
                || func.values[copy_res].carrier != Carrier::Baseline
                || func.values[*src].carrier != Carrier::Baseline
            {
                continue;
            }
            return true;
        }
    }
    false
}

/// Returns `false` only when `src` can provably never be marked `fresh` by [`compute_fresh_owned`].
fn could_ever_be_fresh_src(func: &Func, table: &TypeTable, du: &DefUse, mut v: ValueId) -> bool {
    for _ in 0..16 {
        let def = func.values[v];
        if def.carrier != Carrier::Baseline {
            return false;
        }
        if du.param_site(v).is_some() {
            return true;
        }
        match du.def_kind(func, v) {
            Some(
                OpKind::Copy(_)
                | OpKind::SliceView { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::Move(_),
            ) => return true,
            Some(OpKind::Repeat { v: elem, .. }) => {
                return !is_ptr_or_ref(table, def.ty)
                    && (!table.needs_clone(func.values[*elem].ty)
                        || table.is_zst(func.values[*elem].ty));
            }
            Some(
                OpKind::Call {
                    semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                    ..
                }
                | OpKind::Aggregate { .. },
            ) => return !is_ptr_or_ref(table, def.ty),
            Some(OpKind::NativeMap(m))
                if matches!(
                    m.action,
                    NativeMapAction::New
                        | NativeMapAction::WithCapacity { .. }
                        | NativeMapAction::Insert { .. }
                        | NativeMapAction::Remove { .. }
                ) =>
            {
                return !is_ptr_or_ref(table, def.ty);
            }
            Some(OpKind::NativeRc(rc))
                if rc.is_alloc()
                    || matches!(
                        rc.action,
                        mires_jir_ssa::repr::NativeRcAction::NewCyclicInit { .. }
                            | mires_jir_ssa::repr::NativeRcAction::TryTake { .. }
                            | mires_jir_ssa::repr::NativeRcAction::WeakUpgrade { .. }
                    ) =>
            {
                return !is_ptr_or_ref(table, def.ty);
            }
            Some(OpKind::NativeVec(nv))
                if !matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::FromRawParts { .. }
                ) =>
            {
                return !is_ptr_or_ref(table, def.ty);
            }
            Some(OpKind::SoaVec(_)) => {
                return !is_ptr_or_ref(table, def.ty);
            }
            Some(OpKind::Cast {
                kind: CastKind::Transmute,
                v: inner,
                ..
            }) if !is_ptr_or_ref(table, def.ty) && *inner != v => {
                v = *inner;
            }
            Some(OpKind::Field { base, .. }) if *base != v => {
                v = *base;
            }
            _ => return false,
        }
    }
    true
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum RoKind {
    Value,
    ImmRef,
}

struct ReadonlyCopyScratch {
    visited_stamp: IndexVec<ValueId, u32>,
    visited_kind: IndexVec<ValueId, RoKind>,
    stamp: u32,
    queue: VecDeque<(ValueId, RoKind)>,
    leaf_locs: Vec<UseLoc>,
    all_op_locs: Vec<(RBlockId, usize)>,
}

#[derive(Clone, Copy)]
struct ReadonlyCopyCtx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    sites: &'a IndexVec<ValueId, Vec<UseLoc>>,
}

impl ReadonlyCopyScratch {
    fn new() -> Self {
        Self {
            visited_stamp: IndexVec::new(),
            visited_kind: IndexVec::new(),
            stamp: 0,
            queue: VecDeque::new(),
            leaf_locs: Vec::new(),
            all_op_locs: Vec::new(),
        }
    }

    fn reset(&mut self, value_len: usize, copy_res: ValueId) {
        if self.visited_stamp.is_empty() {
            self.visited_stamp.resize(value_len, 0);
            self.visited_kind.resize(value_len, RoKind::Value);
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.visited_stamp.as_mut_slice().fill(0);
            self.stamp = 1;
        }
        self.queue.clear();
        self.leaf_locs.clear();
        self.all_op_locs.clear();
        self.visited_stamp[copy_res] = self.stamp;
        self.visited_kind[copy_res] = RoKind::Value;
        self.queue.push_back((copy_res, RoKind::Value));
    }

    fn enqueue(&mut self, next_v: ValueId, next_k: RoKind) -> bool {
        if self.visited_stamp[next_v] == self.stamp {
            self.visited_kind[next_v] == next_k
        } else {
            self.visited_stamp[next_v] = self.stamp;
            self.visited_kind[next_v] = next_k;
            self.queue.push_back((next_v, next_k));
            true
        }
    }

    fn step_value_use(
        &mut self,
        ctx: ReadonlyCopyCtx<'_>,
        copy_res: ValueId,
        cur: ValueId,
        loc: UseLoc,
        u_op: &Op,
    ) -> bool {
        let ReadonlyCopyCtx { func, table, sites } = ctx;
        match &u_op.kind {
            OpKind::Discriminant(x) if *x == cur => {
                self.leaf_locs.push(loc);
                true
            }
            OpKind::Field { base, .. } if *base == cur => {
                let Some(f_res) = u_op.result else {
                    return false;
                };
                if !table.needs_clone(func.values[f_res].ty) || sites[f_res].is_empty() {
                    self.leaf_locs.push(loc);
                    true
                } else {
                    self.enqueue(f_res, RoKind::Value)
                }
            }
            OpKind::Move(x) if *x == cur => {
                // Never rewrite `OpKind::Move(copy_res)` into `OpKind::Move(src)`,
                // which would move `src` and break subsequent uses of `src`.
                if cur == copy_res {
                    return false;
                }
                let Some(m_res) = u_op.result else {
                    return false;
                };
                if sites[m_res].is_empty() {
                    self.leaf_locs.push(loc);
                    true
                } else {
                    self.enqueue(m_res, RoKind::Value)
                }
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == cur
                && !path
                    .iter()
                    .any(|p| matches!(p, Proj::Index(i) if *i == cur)) =>
            {
                let Some(bres) = u_op.result else {
                    return false;
                };
                if func.values[bres].carrier != Carrier::Baseline
                    || !is_immutable_ref_ty(table, func.values[bres].ty)
                {
                    return false;
                }
                if sites[bres].is_empty() {
                    self.leaf_locs.push(loc);
                    true
                } else {
                    self.enqueue(bres, RoKind::ImmRef)
                }
            }
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == cur
                && !path
                    .iter()
                    .any(|p| matches!(p, Proj::Index(i) if *i == cur)) =>
            {
                self.leaf_locs.push(loc);
                true
            }
            _ => false,
        }
    }

    fn step_imm_ref_use(
        &mut self,
        ctx: ReadonlyCopyCtx<'_>,
        cur: ValueId,
        loc: UseLoc,
        u_op: &Op,
    ) -> bool {
        let ReadonlyCopyCtx { func, table, sites } = ctx;
        match &u_op.kind {
            OpKind::Deref(x) if *x == cur => {
                let Some(d_res) = u_op.result else {
                    return false;
                };
                if !table.needs_clone(func.values[d_res].ty) || sites[d_res].is_empty() {
                    self.leaf_locs.push(loc);
                    true
                } else {
                    self.enqueue(d_res, RoKind::Value)
                }
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: x,
                ..
            } if *x == cur => {
                self.leaf_locs.push(loc);
                true
            }
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == cur
                && !path
                    .iter()
                    .any(|p| matches!(p, Proj::Index(i) if *i == cur)) =>
            {
                self.leaf_locs.push(loc);
                true
            }
            OpKind::Copy(x) | OpKind::Move(x) if *x == cur => {
                let Some(m_res) = u_op.result else {
                    return false;
                };
                if func.values[m_res].carrier != Carrier::Baseline {
                    return false;
                }
                if sites[m_res].is_empty() {
                    self.leaf_locs.push(loc);
                    true
                } else {
                    self.enqueue(m_res, RoKind::ImmRef)
                }
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == cur
                && !path
                    .iter()
                    .any(|p| matches!(p, Proj::Index(i) if *i == cur)) =>
            {
                let Some(bres) = u_op.result else {
                    return false;
                };
                if func.values[bres].carrier != Carrier::Baseline
                    || !is_immutable_ref_ty(table, func.values[bres].ty)
                {
                    return false;
                }
                if sites[bres].is_empty() {
                    self.leaf_locs.push(loc);
                    true
                } else {
                    self.enqueue(bres, RoKind::ImmRef)
                }
            }
            OpKind::SliceView { ptr, len } if *ptr == cur && *len != cur => {
                let Some(sres) = u_op.result else {
                    return false;
                };
                if func.values[sres].carrier != Carrier::Baseline
                    || !is_immutable_ref_ty(table, func.values[sres].ty)
                {
                    return false;
                }
                if sites[sres].is_empty() {
                    self.leaf_locs.push(loc);
                    true
                } else {
                    self.enqueue(sres, RoKind::ImmRef)
                }
            }
            OpKind::Cast {
                kind: CastKind::PointerCoercion | CastKind::Subtype,
                v: x,
                to,
                ..
            } if *x == cur => {
                let Some(cres) = u_op.result else {
                    return false;
                };
                if func.values[cres].carrier != Carrier::Baseline
                    || !is_immutable_ref_ty(table, *to)
                {
                    return false;
                }
                if sites[cres].is_empty() {
                    self.leaf_locs.push(loc);
                    true
                } else {
                    self.enqueue(cres, RoKind::ImmRef)
                }
            }
            _ => false,
        }
    }

    fn collect_closure(&mut self, ctx: ReadonlyCopyCtx<'_>, copy_res: ValueId) -> bool {
        self.reset(ctx.func.values.len(), copy_res);
        while let Some((cur, kind)) = self.queue.pop_front() {
            for &loc in &ctx.sites[cur] {
                let UseLoc::Op(u_bb, u_oi) = loc else {
                    return false;
                };
                let Some(u_op) = ctx.func.blocks[u_bb].op(u_oi) else {
                    return false;
                };
                self.all_op_locs.push((u_bb, u_oi));
                let ok = match kind {
                    RoKind::Value => self.step_value_use(ctx, copy_res, cur, loc, u_op),
                    RoKind::ImmRef => self.step_imm_ref_use(ctx, cur, loc, u_op),
                };
                if !ok {
                    return false;
                }
            }
        }
        !self.leaf_locs.is_empty()
    }
}

/// Forwards read-only `Field`/`Discriminant` and immutable `BorrowView` chains through
/// `OpKind::Copy(src)` when `src` cannot be mutated before those reads.
fn elide_readonly_copies<'cfg>(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &'cfg Cfg,
    reach_cache: &mut Option<CfgReach<'cfg>>,
    ref_cache: &mut RefTypeCache,
    cache: &mut CopyElideCache,
    du_cache: &mut DefUseCache,
) -> bool {
    if !has_candidate_clone_copy(func, table, cfg) {
        return false;
    }
    struct PendingFreshCopy {
        bb: RBlockId,
        oi: usize,
        copy_res: ValueId,
        src: ValueId,
        leaf_locs: Vec<UseLoc>,
    }

    let (mut rewrites, pending_fresh) = {
        let sites = cache.sites(func);
        let mut rewrites: Vec<(ValueId, ValueId)> = Vec::new();
        let mut pending_fresh: Vec<PendingFreshCopy> = Vec::new();
        let mut scratch = ReadonlyCopyScratch::new();

        for &bb in &cfg.doms.rpo {
            let plain_len = func.blocks[bb].plain_ops.len();
            for oi in 0..plain_len {
                let op = &func.blocks[bb].plain_ops[oi];
                let (Some(copy_res), OpKind::Copy(src)) = (op.result, &op.kind) else {
                    continue;
                };
                if func.values[copy_res].carrier != Carrier::Baseline
                    || func.values[*src].carrier != Carrier::Baseline
                    || func.values[copy_res].ty != func.values[*src].ty
                    || sites[copy_res].is_empty()
                    || !table.needs_clone(func.values[copy_res].ty)
                {
                    continue;
                }

                if !scratch.collect_closure(ReadonlyCopyCtx { func, table, sites }, copy_res) {
                    continue;
                }

                if check_barrier_free_from(func, cfg, bb, oi, *src, &scratch.all_op_locs).is_some()
                {
                    rewrites.push((copy_res, *src));
                } else {
                    pending_fresh.push(PendingFreshCopy {
                        bb,
                        oi,
                        copy_res,
                        src: *src,
                        leaf_locs: scratch.leaf_locs.clone(),
                    });
                }
            }
        }
        (rewrites, pending_fresh)
    };

    if !pending_fresh.is_empty() {
        let FreshView {
            du, sites, fresh, ..
        } = cache.ensure_fresh_with_incoming(
            du_cache,
            func,
            table,
            cfg,
            reach_cache,
            ref_cache,
            None,
        );
        let reach = reach_cache.get_or_insert_with(|| CfgReach::new(cfg));
        for PendingFreshCopy {
            bb,
            oi,
            copy_res,
            src,
            leaf_locs,
        } in pending_fresh
        {
            if !fresh[src] {
                continue;
            }
            let (root, _) = trace_ownership_root(func, du, fresh.as_slice(), src);
            let Some(root_bb) = du.def_block(root) else {
                continue;
            };
            let family = collect_family(func, sites.as_slice(), root);
            let mut safe = true;
            for &member in family.keys() {
                for &loc in &sites[member] {
                    let is_pure_or_after_leaves = match loc {
                        UseLoc::Op(u_bb, u_oi) => {
                            if u_bb == bb && u_oi == oi {
                                true
                            } else if let Some(u_op) = func.blocks[u_bb].op(u_oi) {
                                match &u_op.kind {
                                    OpKind::Move(m) if *m != src => true,
                                    OpKind::Discriminant(_)
                                    | OpKind::Field { .. }
                                    | OpKind::Drop {
                                        glue: DropGlue::None,
                                        ..
                                    } => true,
                                    _ => leaf_locs.iter().all(|&l| {
                                        let l_bb = l.block();
                                        if u_bb == l_bb {
                                            matches!(l, UseLoc::Op(_, l_oi) if l_oi < u_oi)
                                        } else {
                                            !reach.can_reach_without(u_bb, l_bb, root_bb)
                                        }
                                    }),
                                }
                            } else {
                                false
                            }
                        }
                        UseLoc::Term(u_bb) => leaf_locs.iter().all(|&l| {
                            let l_bb = l.block();
                            if u_bb == l_bb {
                                true
                            } else {
                                !reach.can_reach_without(u_bb, l_bb, root_bb)
                            }
                        }),
                    };
                    if !is_pure_or_after_leaves {
                        safe = false;
                        break;
                    }
                }
                if !safe {
                    break;
                }
            }
            if safe {
                rewrites.push((copy_res, src));
            }
        }
    }

    if rewrites.is_empty() {
        return false;
    }

    if rewrites.len() <= 4 {
        let map: BTreeMap<ValueId, ValueId> = rewrites.into_iter().collect();
        substitute_chained(func.raw_mut(), &map);
    } else {
        substitute_dense(func.raw_mut(), &rewrites);
    }
    cache.invalidate(du_cache);
    true
}

/// Rewrites `OpKind::Copy(src)` -> `OpKind::Move(src)` across blocks when `src` belongs to a
/// freshly-owned local value that cannot be observed after `copy_bb` or consumed concurrently.
///
/// When `only_non_scalarizable` is `true`, skips `Copy` ops whose type PEA can directly scalarize
/// (`candidates::shape` + `candidates::shape_survives_copy`) so pre-PEA elision never inhibits
/// scalarization of copy-safe structs like `{ i32, i32 }`. Returns `(changed, skipped_scalarizable)`.
#[expect(
    clippy::too_many_arguments,
    reason = "shares caller-managed CfgReach, RefTypeCache, CopyElideCache, and DefUseCache"
)]
fn elide_dead_copies_filtered<'cfg>(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &'cfg Cfg,
    reach_cache: &mut Option<CfgReach<'cfg>>,
    ref_cache: &mut RefTypeCache,
    cache: &mut CopyElideCache,
    du_cache: &mut DefUseCache,
    only_non_scalarizable: bool,
) -> (bool, bool) {
    let mut candidates: Vec<(RBlockId, usize, ValueId)> = Vec::new();
    let mut skipped_scalarizable = false;
    for &copy_bb in &cfg.doms.rpo {
        for (copy_oi, op) in func.blocks[copy_bb].plain_ops.iter().enumerate() {
            let (Some(copy_res), OpKind::Copy(src)) = (op.result, &op.kind) else {
                continue;
            };
            let copy_ty = func.values[copy_res].ty;
            if func.values[copy_res].carrier != Carrier::Baseline
                || func.values[*src].carrier != Carrier::Baseline
                || !table.needs_clone(copy_ty)
            {
                continue;
            }
            if only_non_scalarizable {
                let pea_copy_safe = super::super::candidates::scalar_shape(table, copy_ty)
                    .is_some_and(|shape| shape.survives_copy);
                if pea_copy_safe {
                    skipped_scalarizable = true;
                    continue;
                }
            }
            candidates.push((copy_bb, copy_oi, *src));
        }
    }
    if candidates.is_empty() {
        return (false, skipped_scalarizable);
    }
    {
        let du = du_cache.get(func);
        candidates.retain(|&(_, _, src)| could_ever_be_fresh_src(func, table, du, src));
    }
    if candidates.is_empty() {
        return (false, skipped_scalarizable);
    }
    let to_move: Vec<(RBlockId, usize)> = {
        let incoming: IncomingEdges<'_> = Cfg::incoming_edges(func).into();
        let FreshView {
            du,
            sites,
            fresh,
            disjoint: disjoint_cache,
            dom_loop,
        } = cache.ensure_fresh_with_incoming(
            du_cache,
            func,
            table,
            cfg,
            reach_cache,
            ref_cache,
            Some(&incoming),
        );
        let reach = reach_cache.get_or_insert_with(|| CfgReach::new(cfg));
        let scan_ctx = FreshScanCtx {
            func,
            table,
            cfg,
            du,
            incoming: &incoming,
            sites,
        };
        let mut caches = OwnershipCaches {
            reach,
            ref_cache,
            disjoint: disjoint_cache,
            dom_loop,
        };

        let mut to_move: Vec<(RBlockId, usize)> = Vec::new();
        let mut touched_roots: BitSet<ValueId> = BitSet::with_capacity(func.values.len());

        for (copy_bb, copy_oi, src) in candidates {
            if let Some(root) = is_exclusively_consumed_at(
                &scan_ctx,
                &mut caches,
                fresh,
                src,
                UseLoc::Op(copy_bb, copy_oi),
                None,
            ) {
                if touched_roots.insert(root) {
                    to_move.push((copy_bb, copy_oi));
                }
            }
        }
        to_move
    };

    if to_move.is_empty() {
        return (false, skipped_scalarizable);
    }

    for (bb, oi) in to_move {
        if let OpKind::Copy(src) = func.blocks[bb].plain_ops[oi].kind {
            func.plain_ops_mut(bb)[oi].kind = OpKind::Move(src);
        }
    }
    cache.invalidate(du_cache);
    (true, skipped_scalarizable)
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum PlaceStep {
    Deref,
    Field { variant: Option<u32>, field: u32 },
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PlaceKey {
    root: Root,
    steps: Vec<PlaceStep>,
}

/// Resolves a pointer/reference `v` to a structural `(root, steps)` place key by chasing
/// `Copy`/`Move` and chained `BorrowView`/`RawView` projections (`Deref`/`Downcast`/`Field`).
fn resolve_place_key(func: &Func, du: &DefUse, v: ValueId, depth: u8) -> Option<PlaceKey> {
    if depth == 0 {
        return None;
    }
    let v = du.peel_copy_move(func, v);
    match du.def_kind(func, v) {
        Some(OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) => {
            let mut cur_steps = Vec::new();
            let mut pending_var: Option<u32> = None;
            for proj in path {
                match *proj {
                    Proj::Deref => {
                        if pending_var.is_some() {
                            return None;
                        }
                        cur_steps.push(PlaceStep::Deref);
                    }
                    Proj::Downcast { variant } => {
                        if pending_var.is_some() {
                            return None;
                        }
                        pending_var = Some(variant);
                    }
                    Proj::Field { field, .. } => {
                        cur_steps.push(PlaceStep::Field {
                            variant: pending_var.take(),
                            field,
                        });
                    }
                    _ => return None,
                }
            }
            if pending_var.is_some() {
                return None;
            }
            if let Root::Value(inner) = *root {
                let inner_peeled = du.peel_copy_move(func, inner);
                if let Some(PlaceStep::Deref) = cur_steps.first() {
                    if let Some(mut base) = resolve_place_key(func, du, inner_peeled, depth - 1) {
                        base.steps.extend_from_slice(&cur_steps[1..]);
                        return Some(base);
                    }
                }
                return Some(PlaceKey {
                    root: Root::Value(inner_peeled),
                    steps: cur_steps,
                });
            }
            Some(PlaceKey {
                root: *root,
                steps: cur_steps,
            })
        }
        _ => Some(PlaceKey {
            root: Root::Value(v),
            steps: vec![PlaceStep::Deref],
        }),
    }
}

#[derive(Clone, Copy)]
struct SameBlockReplaceSite {
    bb: RBlockId,
    load_idx: usize,
    copy_idx: usize,
    old: ValueId,
    res: ValueId,
}

/// Checks whether `plain[load_idx]` (`Deref(p1)` or `Field(b, f)`) feeding `plain[copy_idx]`
/// (`old` -> `res`) is followed in the same block by an overwriting `StoreThrough(p2, new_val)` /
/// `SetField(b, f, new_val)` of the exact same structural place (with `new_val` independent of
/// `old`/`res` and no intervening memory writes).
fn has_overwriting_same_place_store(
    func: &Func,
    table: &TypeTable,
    du: &DefUse,
    site: SameBlockReplaceSite,
) -> bool {
    let SameBlockReplaceSite {
        bb,
        load_idx: i1,
        copy_idx: i2,
        old,
        res,
    } = site;
    enum SourcePlace {
        Place(PlaceKey),
        DirectField(ValueId, Option<u32>, u32),
    }

    let plain = &func.blocks[bb].plain_ops;
    let source_place = match &plain[i1].kind {
        OpKind::Deref(p) => {
            let p_ty = table.peeled(func.values[*p].ty);
            if !matches!(
                table.get(p_ty).map(|d| &d.kind),
                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
            ) {
                return false;
            }
            let Some(key) = resolve_place_key(func, du, *p, 6) else {
                return false;
            };
            SourcePlace::Place(key)
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            let b_peeled = du.peel_copy_move(func, *base);
            if let Some(OpKind::Deref(p_base)) = du.def_kind(func, b_peeled) {
                if let Some(mut key) = resolve_place_key(func, du, *p_base, 6) {
                    key.steps.push(PlaceStep::Field {
                        variant: *variant,
                        field: *field,
                    });
                    SourcePlace::Place(key)
                } else {
                    SourcePlace::DirectField(b_peeled, *variant, *field)
                }
            } else {
                SourcePlace::DirectField(b_peeled, *variant, *field)
            }
        }
        _ => return false,
    };

    let pure_between = |k: usize| -> bool {
        matches!(
            plain[k].kind,
            OpKind::BorrowView { .. } | OpKind::RawView { .. }
        ) || is_pure_op_no_memory_write(&plain[k].kind)
    };
    if !(i1 + 1..i2).all(pure_between) {
        return false;
    }

    let mut extra_derived: Vec<ValueId> = Vec::new();
    let is_derived = |u: ValueId, extra: &[ValueId]| u == old || u == res || extra.contains(&u);
    for (offset, cur_op) in plain[(i2 + 1)..].iter().enumerate() {
        let i3 = i2 + 1 + offset;
        let mut uses_old = false;
        cur_op.kind.for_each_use(|u| {
            if is_derived(u, &extra_derived) {
                uses_old = true;
            }
        });
        let matched = match (&source_place, &cur_op.kind) {
            (SourcePlace::Place(src_key), OpKind::StoreThrough { ptr, v }) => {
                !is_derived(*v, &extra_derived)
                    && resolve_place_key(func, du, *ptr, 6)
                        .is_some_and(|dst_key| dst_key == *src_key)
            }
            (
                SourcePlace::Place(src_key),
                OpKind::SetField {
                    base,
                    variant,
                    field,
                    v,
                },
            ) => {
                !is_derived(*v, &extra_derived)
                    && matches!(
                        src_key.steps.last(),
                        Some(PlaceStep::Field { variant: sv, field: sf })
                            if sv == variant && sf == field
                    )
                    && {
                        let b_peeled = du.peel_copy_move(func, *base);
                        if let Some(OpKind::Deref(p_base)) = du.def_kind(func, b_peeled) {
                            resolve_place_key(func, du, *p_base, 6).is_some_and(|mut k| {
                                k.steps.push(PlaceStep::Field {
                                    variant: *variant,
                                    field: *field,
                                });
                                k == *src_key
                            })
                        } else {
                            false
                        }
                    }
            }
            (
                SourcePlace::DirectField(b_root, var, fld),
                OpKind::SetField {
                    base,
                    variant,
                    field,
                    v,
                },
            ) => {
                du.peel_copy_move(func, *base) == *b_root
                    && variant == var
                    && field == fld
                    && !is_derived(*v, &extra_derived)
            }
            _ => false,
        };
        if matched {
            return true;
        }
        if !pure_between(i3) {
            return false;
        }
        if uses_old {
            if let Some(r) = cur_op.result {
                if !is_derived(r, &extra_derived) {
                    extra_derived.push(r);
                }
            }
        }
    }
    false
}

/// Returns `true` if `func.blocks[bb].plain_ops[i2]` is `Move(old)` of a non-indirect niche value
/// immediately taken out of a mutable place via `Option::take()` / `mem::replace()`.
fn is_taken_niche_move(
    func: &Func,
    table: &TypeTable,
    du: &DefUse,
    bb: RBlockId,
    i2: usize,
) -> bool {
    let Some(op) = func.blocks[bb].plain_ops.get(i2) else {
        return false;
    };
    let (Some(res), OpKind::Move(old)) = (op.result, &op.kind) else {
        return false;
    };
    let ty = func.values[res].ty;
    if table.is_indirect(ty)
        || !table.needs_clone(ty)
        || !crate::opt::copy_elide::is_disjoint_field_aggregate_ty(table, ty)
        || func.values[res].carrier != Carrier::Baseline
        || func.values[*old].carrier != Carrier::Baseline
    {
        return false;
    }
    let Some((def_bb, i1)) = du.def_site(*old) else {
        return false;
    };
    def_bb == bb
        && i1 < i2
        && has_overwriting_same_place_store(
            func,
            table,
            du,
            SameBlockReplaceSite {
                bb,
                load_idx: i1,
                copy_idx: i2,
                old: *old,
                res,
            },
        )
}

/// Checks whether `src` traces backward through `Copy`/`Move` hops to a fieldless
/// `OpKind::Aggregate` of type `ty` AND neither the aggregate nor any intermediate value (or
/// transitive `Move` alias) has any potentially mutating or escaping use.
fn unmutated_fieldless_aggregate(
    func: &Func,
    du: &DefUse,
    sites: &IndexVec<ValueId, Vec<UseLoc>>,
    src: ValueId,
    ty: TypeId,
) -> Option<(TypeId, u32, Option<u32>)> {
    let mut chain: Vec<ValueId> = Vec::with_capacity(4);
    let mut cur = src;
    let found = loop {
        if chain.len() >= 16 || chain.contains(&cur) {
            return None;
        }
        chain.push(cur);
        match du.def_kind(func, cur)? {
            OpKind::Copy(prev) | OpKind::Move(prev) => {
                cur = *prev;
            }
            OpKind::Aggregate {
                ty: agg_ty,
                variant,
                active_field,
                fields,
            } if fields.is_empty()
                && *agg_ty == ty
                && func.values[cur].ty == ty
                && func.values[cur].carrier == Carrier::Baseline =>
            {
                break (*agg_ty, *variant, *active_field);
            }
            _ => return None,
        }
    };

    // Every value on the chain and every transitive `OpKind::Move` alias shares JS object identity
    // and must only have strictly non-mutating uses. `OpKind::Copy` detaches object identity so we
    // do not need to walk into its result.
    let mut visited: Vec<ValueId> = Vec::with_capacity(chain.len() * 2);
    let mut queue: VecDeque<ValueId> = VecDeque::with_capacity(chain.len() * 2);
    for v in chain {
        if !visited.contains(&v) {
            visited.push(v);
            queue.push_back(v);
        }
    }
    while let Some(w) = queue.pop_front() {
        for &loc in &sites[w] {
            match loc {
                UseLoc::Op(u_bb, u_oi) => {
                    let u_op = func.blocks[u_bb].op(u_oi)?;
                    match &u_op.kind {
                        OpKind::Copy(_)
                        | OpKind::Discriminant(_)
                        | OpKind::VtableEq { .. }
                        | OpKind::Field { .. }
                        | OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Move(_) => {
                            let m_res = u_op.result?;
                            if !visited.contains(&m_res) {
                                if visited.len() >= 64 {
                                    return None;
                                }
                                visited.push(m_res);
                                queue.push_back(m_res);
                            }
                        }
                        _ => return None,
                    }
                }
                UseLoc::Term(u_bb) => {
                    if !matches!(func.blocks[u_bb].term, RTerm::Return(_)) {
                        return None;
                    }
                }
            }
        }
    }
    Some(found)
}

/// Elides deep clones on fieldless aggregates and same-block `Option::take()` / `mem::replace()`
/// idioms:
/// 1. `Copy(src)` of any fieldless `Aggregate` (such as `Option::None` or a fieldless enum
///    variant, including through a same-block unmutated `Deref(BorrowView(local, []))`)
///    re-materializes a fresh fieldless `Aggregate` directly at `i2`.
/// 2. For non-indirect niche-carrying values (`!table.is_indirect(ty) && table.needs_clone(ty)`,
///    e.g. `NullNiche` `Option<T>`), same-block `old = Deref(p1); w = Copy(old);
///    StoreThrough(p2, new_val)` (matching structurally equivalent `(root, path)` places, or
///    `Field(Deref(p_base), f)` / `SetField`) promotes `Copy(old)` -> `Move(old)` because writing
///    a non-indirect niche type rebinds the slot/field without mutating `old` in place.
fn elide_replace_take_copies(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &Cfg,
    cache: &mut CopyElideCache,
    du_cache: &mut DefUseCache,
) -> bool {
    let (materialize_none, to_move, dead_drops) = {
        let (du, sites) = cache.du_and_sites(du_cache, func);

        let mut materialize_none: Vec<(RBlockId, usize, TypeId, u32, Option<u32>)> = Vec::new();
        let mut to_move: Vec<(RBlockId, usize)> = Vec::new();
        let mut dead_drops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

        for &bb in &cfg.doms.rpo {
            let plain_len = func.blocks[bb].plain_ops.len();
            for i2 in 0..plain_len {
                let op = &func.blocks[bb].plain_ops[i2];
                let (Some(copy_res), OpKind::Copy(src)) = (op.result, &op.kind) else {
                    continue;
                };
                let ty = func.values[copy_res].ty;
                if func.values[copy_res].carrier != Carrier::Baseline
                    || func.values[*src].carrier != Carrier::Baseline
                {
                    continue;
                }
                let Some(ty_desc) = table.get(ty) else {
                    continue;
                };
                if !ty_desc.js.needs_clone {
                    continue;
                }
                let is_indirect = ty_desc.js.is_indirect;

                // Pattern 1a: direct fieldless Aggregate (`Option::None`, fieldless variants),
                // ONLY when no value along the `Copy`/`Move` chain (nor any transitive `Move`
                // alias) can be mutated in place (e.g. captured via `&mut` in a closure/loop).
                if let Some((agg_ty, variant, active_field)) =
                    unmutated_fieldless_aggregate(func, du, sites, *src, ty)
                {
                    materialize_none.push((bb, i2, agg_ty, variant, active_field));
                    continue;
                }
                let peeled_src = du.peel_copy_move(func, *src);
                // Pattern 1b: `u = Aggregate(fieldless); g = BorrowView(Value(u), []); t = Deref(g);
                // Copy(t)` in the same block with no intervening memory writes.
                if let Some(OpKind::Deref(ptr)) = du.def_kind(func, peeled_src) {
                    let ptr_peeled = du.peel_copy_move(func, *ptr);
                    if let Some(OpKind::BorrowView {
                        root: Root::Value(local_v),
                        path,
                        ..
                    }) = du.def_kind(func, ptr_peeled)
                    {
                        if path.is_empty() {
                            if let Some((u_bb, u_oi)) = du.def_site(*local_v) {
                                if u_bb == bb && u_oi < i2 {
                                    if let OpKind::Aggregate {
                                        ty: agg_ty,
                                        variant,
                                        active_field,
                                        fields,
                                    } = &func.blocks[bb].plain_ops[u_oi].kind
                                    {
                                        let no_writes_between = (u_oi + 1..i2).all(|k| {
                                            matches!(
                                                func.blocks[bb].plain_ops[k].kind,
                                                OpKind::BorrowView { .. } | OpKind::RawView { .. }
                                            ) || is_pure_op_no_memory_write(
                                                &func.blocks[bb].plain_ops[k].kind,
                                            )
                                        });
                                        if fields.is_empty()
                                            && *agg_ty == ty
                                            && func.values[*local_v].ty == ty
                                            && func.values[*local_v].carrier == Carrier::Baseline
                                            && no_writes_between
                                        {
                                            materialize_none.push((
                                                bb,
                                                i2,
                                                *agg_ty,
                                                *variant,
                                                *active_field,
                                            ));
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if is_indirect || !crate::opt::copy_elide::is_disjoint_field_aggregate_ty(table, ty)
                {
                    continue;
                }

                // Pattern 2: same-block `Option::take()` / `mem::replace()` on a non-indirect niche
                // type: `old = Deref(p1) / Field(base, f); w = Copy(old); StoreThrough(p2, new_val)
                // / SetField(base, f, new_val)`.
                let old = *src;
                let Some((def_bb, i1)) = du.def_site(old) else {
                    continue;
                };
                if def_bb != bb || i1 >= i2 {
                    continue;
                }
                // Verify `old` is ONLY used at `i2` and optional no-op `Drop(old, None)` ops in
                // plain blocks (which we delete so `Func::verify` never flags `UseAfterMove`).
                let mut old_drops: Vec<(RBlockId, usize)> = Vec::new();
                let mut old_uses_ok = true;
                for &loc in &sites[old] {
                    if loc == UseLoc::Op(bb, i2) {
                        continue;
                    }
                    let UseLoc::Op(d_bb, d_oi) = loc else {
                        old_uses_ok = false;
                        break;
                    };
                    if d_oi >= func.blocks[d_bb].plain_ops.len() {
                        old_uses_ok = false;
                        break;
                    }
                    if matches!(
                        func.blocks[d_bb].plain_ops[d_oi].kind,
                        OpKind::Drop {
                            root: Root::Value(r),
                            glue: DropGlue::None,
                            ..
                        } if r == old
                    ) {
                        old_drops.push((d_bb, d_oi));
                    } else {
                        old_uses_ok = false;
                        break;
                    }
                }
                if !old_uses_ok {
                    continue;
                }

                if has_overwriting_same_place_store(
                    func,
                    table,
                    du,
                    SameBlockReplaceSite {
                        bb,
                        load_idx: i1,
                        copy_idx: i2,
                        old,
                        res: copy_res,
                    },
                ) {
                    to_move.push((bb, i2));
                    dead_drops.extend(old_drops);
                }
            }
        }
        (materialize_none, to_move, dead_drops)
    };

    if materialize_none.is_empty() && to_move.is_empty() {
        return false;
    }

    for (bb, oi, agg_ty, variant, active_field) in materialize_none {
        func.plain_ops_mut(bb)[oi].kind = OpKind::Aggregate {
            ty: agg_ty,
            variant,
            active_field,
            fields: Vec::new(),
        };
    }
    for (bb, oi) in to_move {
        if let OpKind::Copy(src) = func.blocks[bb].plain_ops[oi].kind {
            func.plain_ops_mut(bb)[oi].kind = OpKind::Move(src);
        }
    }
    if !dead_drops.is_empty() {
        let mut by_block: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
        for (d_bb, d_oi) in dead_drops {
            by_block.entry(d_bb).or_default().push(d_oi);
        }
        for (d_bb, mut indices) in by_block {
            indices.sort_unstable();
            indices.dedup();
            let plain_ops = func.plain_ops_mut(d_bb);
            for d_oi in indices.into_iter().rev() {
                plain_ops.remove(d_oi);
            }
        }
    }
    cache.invalidate(du_cache);
    true
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum CopyElideScope {
    NonScalarizable,
    CrossBlock,
}

#[derive(Clone, Copy)]
pub(super) struct CopyElideOpts {
    pub(super) presence: Option<PeaPresence>,
    pub(super) post_clean_only_dead_copies: bool,
}

#[derive(Clone, Copy)]
struct CopyElideRun {
    scope: CopyElideScope,
    opts: CopyElideOpts,
}

#[expect(
    clippy::too_many_arguments,
    reason = "shares caller-managed CfgReach, RefTypeCache, CopyElideCache, and DefUseCache"
)]
fn run_copy_elide_fixpoint<'cfg>(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &'cfg Cfg,
    reach_cache: &mut Option<CfgReach<'cfg>>,
    ref_cache: &mut RefTypeCache,
    cache: &mut CopyElideCache,
    du_cache: &mut DefUseCache,
    run: CopyElideRun,
) -> CopyElideOutcome {
    let CopyElideRun { scope, opts } = run;
    let CopyElideOpts {
        presence,
        post_clean_only_dead_copies,
    } = opts;
    let mut changed = if !post_clean_only_dead_copies
        && presence.is_none_or(|p| p.has(PeaPresence::DEDUP_PARAM))
    {
        dedup_block_params(func, cfg, cache, du_cache)
    } else {
        false
    };
    let has_clone = presence.map_or_else(
        || has_any_clone_copy(func, table),
        |p| p.has(PeaPresence::CLONE_COPY),
    );
    if !has_clone {
        return CopyElideOutcome {
            changed,
            skipped_scalarizable: false,
        };
    }
    let (max_iters, only_non_scalarizable) = match scope {
        CopyElideScope::NonScalarizable => (3, true),
        CopyElideScope::CrossBlock => (5, false),
    };
    let mut skipped_scalarizable = false;
    for iter_idx in 0..max_iters {
        let mut iter_changed = false;
        let skip_already_clean = post_clean_only_dead_copies && iter_idx == 0;
        if !skip_already_clean && elide_replace_take_copies(func, table, cfg, cache, du_cache) {
            iter_changed = true;
            changed = true;
        }
        if !skip_already_clean
            && elide_readonly_copies(func, table, cfg, reach_cache, ref_cache, cache, du_cache)
        {
            iter_changed = true;
            changed = true;
        }
        let (dead_changed, skipped) = elide_dead_copies_filtered(
            func,
            table,
            cfg,
            reach_cache,
            ref_cache,
            cache,
            du_cache,
            only_non_scalarizable,
        );
        skipped_scalarizable |= skipped;
        if dead_changed {
            iter_changed = true;
            changed = true;
        }
        if !iter_changed {
            break;
        }
    }
    CopyElideOutcome {
        changed,
        skipped_scalarizable,
    }
}

/// Pre-PEA pass: promotes `Copy(src)` -> `Move(src)` ONLY for types whose `Copy` PEA cannot
/// scalarize (types containing `needs_clone` fields such as `(&[u8], &[u8])` or `Option<Token>`),
/// so `Analysis::of` sees `Move` instead of escaping both `src` and `copy_res`.
#[expect(
    clippy::too_many_arguments,
    reason = "shares caller-managed CfgReach, RefTypeCache, CopyElideCache, and DefUseCache"
)]
pub(super) fn elide_non_scalarizable_copies<'cfg>(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &'cfg Cfg,
    reach_cache: &mut Option<CfgReach<'cfg>>,
    ref_cache: &mut RefTypeCache,
    cache: &mut CopyElideCache,
    du_cache: &mut DefUseCache,
    presence: Option<PeaPresence>,
) -> CopyElideOutcome {
    run_copy_elide_fixpoint(
        func,
        table,
        cfg,
        reach_cache,
        ref_cache,
        cache,
        du_cache,
        CopyElideRun {
            scope: CopyElideScope::NonScalarizable,
            opts: CopyElideOpts {
                presence,
                post_clean_only_dead_copies: false,
            },
        },
    )
}

/// Runs duplicate-parameter elimination, read-only `Copy` forwarding, `Option::take` /
/// `mem::replace` clone elision, and cross-block dead `Copy` -> `Move` elision to a short fixpoint.
#[expect(
    clippy::too_many_arguments,
    reason = "shares caller-managed CfgReach, RefTypeCache, CopyElideCache, and DefUseCache"
)]
pub(super) fn elide_cross_block_copies<'cfg>(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &'cfg Cfg,
    reach_cache: &mut Option<CfgReach<'cfg>>,
    ref_cache: &mut RefTypeCache,
    cache: &mut CopyElideCache,
    du_cache: &mut DefUseCache,
    opts: CopyElideOpts,
) -> bool {
    run_copy_elide_fixpoint(
        func,
        table,
        cfg,
        reach_cache,
        ref_cache,
        cache,
        du_cache,
        CopyElideRun {
            scope: CopyElideScope::CrossBlock,
            opts,
        },
    )
    .changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{BlockTarget, RTerm, SwitchCase};
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};

    const I32: TypeId = TypeId(1);
    const O: OriginId = OriginId(0);

    fn builder() -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 42,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        )
    }

    fn assert_dom_loop_never_false_negative(func: &Func) {
        let cfg = Cfg::of(func);
        let dom_loop = DomLoopInfo::build(&cfg);
        let mut reach = CfgReach::new(&cfg);
        for c in 0..func.blocks.len() {
            let consume_bb = RBlockId(c as u32);
            for r in 0..func.blocks.len() {
                let root_bb = RBlockId(r as u32);
                if dom_loop.cannot_self_reach_without(&cfg, consume_bb, root_bb) {
                    assert!(
                        !reach.can_reach_without(consume_bb, consume_bb, root_bb),
                        "DomLoopInfo false negative: consume={consume_bb:?} CAN reach itself without root={root_bb:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn dom_loop_fast_path_sound_on_nested_reducible_and_irreducible_cfgs() {
        // 1. Nested reducible loops: entry -> h1 -> pre_h2 -> h2 -> b2 -> h2, h2 -> post_h2 -> h1, h1 -> exit.
        {
            let mut b = builder();
            let entry = FuncBuilder::ENTRY;
            let p0 = b.param(I32, O);
            let h1 = b.block();
            let pre_h2 = b.block();
            let h2 = b.block();
            let b2 = b.block();
            let post_h2 = b.block();
            let exit = b.block();
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(h1)));
            b.terminate(
                h1,
                RTerm::Switch {
                    scrut: p0,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(pre_h2),
                },
            );
            b.terminate(pre_h2, RTerm::Goto(BlockTarget::bare(h2)));
            b.terminate(
                h2,
                RTerm::Switch {
                    scrut: p0,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, post_h2)],
                    default: BlockTarget::bare(b2),
                },
            );
            b.terminate(b2, RTerm::Goto(BlockTarget::bare(h2)));
            b.terminate(post_h2, RTerm::Goto(BlockTarget::bare(h1)));
            b.terminate(exit, RTerm::Return(Some(p0)));

            let func = b.finish();
            assert_dom_loop_never_false_negative(&func);
            let cfg = Cfg::of(&func);
            let dom_loop = DomLoopInfo::build(&cfg);
            assert!(!dom_loop.has_irreducible());
            // `post_h2` is inside outer loop `h1`, outside inner loop `h2`, so under `root_bb = h1`
            // it cannot self-reach without `h1`!
            assert!(dom_loop.cannot_self_reach_without(&cfg, post_h2, h1));
            assert!(dom_loop.cannot_self_reach_without(&cfg, b2, h2));
            // Under `root_bb = h1`, `b2` CAN self-reach via `h2 -> b2` without touching `h1`!
            assert!(!dom_loop.cannot_self_reach_without(&cfg, b2, h1));
            // Under `root_bb = entry`, `post_h2` CAN self-reach via `h1`.
            assert!(!dom_loop.cannot_self_reach_without(&cfg, post_h2, entry));
            // `exit` is outside all loops, so cannot self-reach under `entry` or `h1`.
            assert!(dom_loop.cannot_self_reach_without(&cfg, exit, entry));
            assert!(dom_loop.cannot_self_reach_without(&cfg, exit, h1));
        }

        // 2. Irreducible 2-entry loop nested under a dominating `root_bb`:
        //    entry -> root_bb -> {a, b}, a <-> b, b -> exit.
        {
            let mut b = builder();
            let entry = FuncBuilder::ENTRY;
            let p0 = b.param(I32, O);
            let root_bb = b.block();
            let a = b.block();
            let b_blk = b.block();
            let exit = b.block();
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(root_bb)));
            b.terminate(
                root_bb,
                RTerm::Switch {
                    scrut: p0,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, a)],
                    default: BlockTarget::bare(b_blk),
                },
            );
            b.terminate(a, RTerm::Goto(BlockTarget::bare(b_blk)));
            b.terminate(
                b_blk,
                RTerm::Switch {
                    scrut: p0,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(a),
                },
            );
            b.terminate(exit, RTerm::Return(Some(p0)));

            let func = b.finish();
            assert_dom_loop_never_false_negative(&func);
            let cfg = Cfg::of(&func);
            let dom_loop = DomLoopInfo::build(&cfg);
            assert!(dom_loop.has_irreducible());
            // `a` and `b_blk` CAN reach each other without `root_bb`!
            assert!(!dom_loop.cannot_self_reach_without(&cfg, a, root_bb));
            assert!(!dom_loop.cannot_self_reach_without(&cfg, b_blk, root_bb));
        }

        // 3. Acyclic diamond CFG takes the zero-allocation `DomLoopInfo::Acyclic` fast path.
        {
            let mut b = builder();
            let entry = FuncBuilder::ENTRY;
            let p0 = b.param(I32, O);
            let left = b.block();
            let right = b.block();
            let merge = b.block();
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: p0,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, left)],
                    default: BlockTarget::bare(right),
                },
            );
            b.terminate(left, RTerm::Goto(BlockTarget::bare(merge)));
            b.terminate(right, RTerm::Goto(BlockTarget::bare(merge)));
            b.terminate(merge, RTerm::Return(Some(p0)));

            let func = b.finish();
            assert_dom_loop_never_false_negative(&func);
            let cfg = Cfg::of(&func);
            let dom_loop = DomLoopInfo::build(&cfg);
            assert!(matches!(dom_loop, DomLoopInfo::Acyclic));
            assert!(dom_loop.cannot_self_reach_without(&cfg, merge, entry));
            assert!(dom_loop.cannot_self_reach_without(&cfg, left, entry));
        }
    }

    fn typed_array_aabb_test_table(
        f64_ty: TypeId,
        arr2_ty: TypeId,
        aabb_ty: TypeId,
        ref_f64_ty: TypeId,
    ) -> TypeTable {
        use std::num::NonZeroU64;

        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::StrId;
        use mires_object::jir::semantic::DefinitionId;
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, FloatWidth, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor,
        };

        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(f64_ty),
        });
        let mut arr_js = JsFacts::plain(arr2_ty);
        arr_js.is_indirect = true;
        arr_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: arr2_ty,
            name: None,
            kind: TypeKind::Array {
                element: f64_ty,
                length: 2,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: arr_js,
        });
        let mut aabb_js = JsFacts::plain(aabb_ty);
        aabb_js.is_indirect = true;
        aabb_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: aabb_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 600,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: arr2_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: arr2_ty,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: aabb_js,
        });
        let mut ref_f64_js = JsFacts::plain(ref_f64_ty);
        ref_f64_js.shape = JsShape::Pointer(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: ref_f64_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: f64_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: ref_f64_js,
        });
        table
    }

    #[test]
    fn typed_array_repeat_multi_copy_and_readonly_borrow_elision() {
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{
            AbiSignature, ConstTree, DefinitionId, ItemId, Signature,
        };

        const O: OriginId = OriginId(0);
        const F64: TypeId = TypeId(10);
        const ARR2: TypeId = TypeId(11);
        const AABB: TypeId = TypeId(12);
        const REF_F64: TypeId = TypeId(13);

        let table = typed_array_aabb_test_table(F64, ARR2, AABB, REF_F64);

        // 1. `p = Repeat(0.0, 2); c1 = Copy(p); c2 = Copy(p); aabb = Aggregate(c1, c2)`:
        //    `c2` (final copy of fresh `Repeat`) must promote to `Move(p)`, leaving only 1 `Copy`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 601,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![F64],
                    result: AABB,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let zero = b.param(F64, O);
            let p = b.op(entry, OpKind::Repeat { v: zero, count: 2 }, ARR2, O);
            let c1 = b.op(entry, OpKind::Copy(p), ARR2, O);
            let c2 = b.op(entry, OpKind::Copy(p), ARR2, O);
            let aabb = b.op(
                entry,
                OpKind::Aggregate {
                    ty: AABB,
                    variant: 0,
                    active_field: None,
                    fields: vec![c1, c2],
                },
                AABB,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(aabb)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let cfg = Cfg::of(&func);
            let mut reach = None;
            let mut ref_cache = RefTypeCache::default();
            let mut cache = CopyElideCache::new();
            let mut du_cache = DefUseCache::new();
            let (changed, _) = FuncMut::track(&mut func, |fm| {
                elide_dead_copies_filtered(
                    fm,
                    &table,
                    &cfg,
                    &mut reach,
                    &mut ref_cache,
                    &mut cache,
                    &mut du_cache,
                    false,
                )
                .0
            });
            assert!(
                changed,
                "final Copy of Repeat [f64; 2] must promote to Move"
            );
            func.verify(&table).expect("post verify");
            assert!(matches!(func.blocks[entry].plain_ops[1].kind, OpKind::Copy(v) if v == p));
            assert!(matches!(func.blocks[entry].plain_ops[2].kind, OpKind::Move(v) if v == p));
        }

        // 2. Projected `BorrowView(Value(p), [ConstantIndex(0)], false) -> Deref` strictly before
        //    `c = Copy(p)` allows promoting `c` to `Move(p)`, while a borrow used AFTER `c` keeps
        //    `Copy(p)`.
        for read_after_copy in [false, true] {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: if read_after_copy { 603 } else { 602 },
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![F64],
                    result: ARR2,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let zero = b.param(F64, O);
            let p = b.op(entry, OpKind::Repeat { v: zero, count: 2 }, ARR2, O);
            let r = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path: vec![Proj::ConstantIndex {
                        offset: 0,
                        min_length: 2,
                        from_end: false,
                    }],
                    mutable: false,
                },
                REF_F64,
                O,
            );
            if !read_after_copy {
                let _d = b.op(entry, OpKind::Deref(r), F64, O);
            }
            let c = b.op(entry, OpKind::Copy(p), ARR2, O);
            if read_after_copy {
                let _d = b.op(entry, OpKind::Deref(r), F64, O);
            }
            b.terminate(entry, RTerm::Return(Some(c)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let cfg = Cfg::of(&func);
            let mut reach = None;
            let mut ref_cache = RefTypeCache::default();
            let mut cache = CopyElideCache::new();
            let mut du_cache = DefUseCache::new();
            let (changed, _) = FuncMut::track(&mut func, |fm| {
                elide_dead_copies_filtered(
                    fm,
                    &table,
                    &cfg,
                    &mut reach,
                    &mut ref_cache,
                    &mut cache,
                    &mut du_cache,
                    false,
                )
                .0
            });
            func.verify(&table).expect("post verify");
            assert_eq!(
                changed, !read_after_copy,
                "read_after_copy={read_after_copy}: Copy promotion mismatch"
            );
        }

        // 3. `elide_readonly_copies` forwards `BorrowView(Value(copy), [ConstantIndex(1)], false) ->
        //    Deref` directly onto `src`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 604,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![ARR2],
                    result: F64,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let src = b.param(ARR2, O);
            let _dummy = b.op(entry, OpKind::Const(ConstTree::Unit), F64, O);
            let copy = b.op(entry, OpKind::Copy(src), ARR2, O);
            let r = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(copy),
                    path: vec![Proj::ConstantIndex {
                        offset: 1,
                        min_length: 2,
                        from_end: false,
                    }],
                    mutable: false,
                },
                REF_F64,
                O,
            );
            let x = b.op(entry, OpKind::Deref(r), F64, O);
            b.terminate(entry, RTerm::Return(Some(x)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let cfg = Cfg::of(&func);
            let mut reach = None;
            let mut ref_cache = RefTypeCache::default();
            let mut cache = CopyElideCache::new();
            let mut du_cache = DefUseCache::new();
            let (changed, _) = FuncMut::track(&mut func, |fm| {
                elide_readonly_copies(
                    fm,
                    &table,
                    &cfg,
                    &mut reach,
                    &mut ref_cache,
                    &mut cache,
                    &mut du_cache,
                )
            });
            assert!(
                changed,
                "elide_readonly_copies must forward BorrowView -> Deref"
            );
            func.verify(&table).expect("post verify");
            assert!(matches!(
                func.blocks[entry].plain_ops[2].kind,
                OpKind::BorrowView {
                    root: Root::Value(v),
                    mutable: false,
                    ..
                } if v == src
            ));
        }
    }
}
