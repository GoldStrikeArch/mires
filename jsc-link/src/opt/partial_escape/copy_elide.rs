//! Cross-block redundant `OpKind::Copy` elision and duplicate block-parameter deduplication.
//!
//! 1. [`dedup_block_params`]: merges duplicate non-mutated block parameters whose incoming edge
//!    arguments are identical on every incoming edge (e.g. `BB17(v80, v81, v82)` receiving
//!    `[x, x, x]` on every predecessor).
//! 2. [`elide_readonly_copies`]: forwards read-only `Field`/`Discriminant` (and non-cloning
//!    scalar `Field`) chains through `OpKind::Copy(src)` when `src` cannot be mutated before
//!    those reads, eliminating deep clones whose sole purpose was tag/scalar inspection.
//! 3. [`elide_dead_copies_once`]: rewrites `OpKind::Copy(src)` -> `OpKind::Move(src)` across
//!    blocks when `src` belongs to a freshly-owned local value whose remaining uses are either
//!    purely read-only (strictly preceding / unreachable after `copy_bb` without re-defining the
//!    root), in mutually exclusive branches, or on disjoint fields of the root aggregate.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::jir::repr::{Carrier, Func, FuncBuilder, OpKind, Proj, RBlockId, Root, ValueId};
use crate::jir::semantic::{CallSemantic, CastKind, DropGlue, TypeId};
use crate::jir::types::{TypeKind, TypeTable};

use super::super::cfg::{Cfg, DefUse};

/// Per-`partial_escape::run` memoization table for [`ty_contains_reference`], avoiding repeated
/// walks of huge recursive `'static` AST type graphs (e.g. `sqlparser::ast::Expr`).
#[derive(Default)]
pub(super) struct RefTypeCache {
    contains_ref: HashMap<TypeId, bool>,
}

impl RefTypeCache {
    fn contains_reference(&mut self, table: &TypeTable, ty: TypeId) -> bool {
        if let Some(&cached) = self.contains_ref.get(&ty) {
            return cached;
        }
        let mut seen: HashSet<TypeId> = HashSet::new();
        let mut stack = vec![ty];
        let mut found = false;
        while let Some(current) = stack.pop() {
            if !seen.insert(current) {
                continue;
            }
            if let Some(&cached) = self.contains_ref.get(&current) {
                if cached {
                    found = true;
                    break;
                }
                continue;
            }
            let peeled = table.peeled(current);
            if let Some(desc) = table.get(peeled) {
                if matches!(
                    desc.kind,
                    TypeKind::Reference { .. } | TypeKind::Dynamic { .. }
                ) {
                    found = true;
                    break;
                }
            }
            let Some(descriptor) = table.get(current) else {
                continue;
            };
            match &descriptor.kind {
                TypeKind::Tuple(elements) => stack.extend(elements.iter().copied()),
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Pattern(element) => stack.push(*element),
                TypeKind::Reference { .. } => {
                    found = true;
                    break;
                }
                TypeKind::RawPointer { pointee, .. } => stack.push(*pointee),
                TypeKind::Adt { args, variants, .. } => {
                    for variant in variants {
                        for field in &variant.fields {
                            stack.push(field.ty);
                        }
                    }
                    stack.extend(args.iter().copied());
                }
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    stack.extend(upvars.iter().copied());
                }
                TypeKind::Coroutine {
                    upvars,
                    saved_locals,
                    variants,
                    ..
                } => {
                    for variant in variants {
                        for field in &variant.fields {
                            stack.push(field.ty);
                        }
                    }
                    for &(_, saved) in saved_locals {
                        stack.push(saved);
                    }
                    stack.extend(upvars.iter().copied());
                }
                TypeKind::Dynamic { .. } => {
                    found = true;
                    break;
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float { .. }
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Opaque
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Foreign(_) => {}
            }
        }
        if !found {
            // Every node visited in a full traversal that found no reference also reaches no
            // reference, so cache all of them at once.
            for visited_ty in seen {
                self.contains_ref.insert(visited_ty, false);
            }
        } else {
            self.contains_ref.insert(ty, true);
        }
        found
    }
}

fn is_ptr_or_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. })
    )
}

fn def_block_of(du: &DefUse, v: ValueId) -> Option<RBlockId> {
    du.def_site(v)
        .map(|(bb, _)| bb)
        .or_else(|| du.param_site(v).map(|(bb, _)| bb))
}

/// Upper bound on blocks explored by one reachability query before returning the sound
/// conservative answer (`true`, meaning "may reach"). Only reachable inside huge cyclic SCCs.
const MAX_REACH_VISITS: usize = 2_048;

/// Precomputed SCC condensation + reusable stamp-array DFS workspace for allocation-free
/// [`ReachCx::can_reach_without`] queries across a CFG.
struct ReachCx<'r> {
    /// Reverse topological SCC id for each block (`scc_id[u] >= scc_id[v]` for every edge `u -> v`).
    scc_id: Vec<u32>,
    /// Whether a block lies on at least one non-empty directed cycle in the CFG.
    in_cycle: Vec<bool>,
    /// Reusable visit stamps indexed by `RBlockId`.
    stamps: Vec<u32>,
    epoch: u32,
    /// Reusable DFS work stack.
    stack: Vec<RBlockId>,
    /// Shared per-pass cache for reference-reachability type queries.
    ref_cache: &'r mut RefTypeCache,
}

impl<'r> ReachCx<'r> {
    /// Computes SCC reverse-topological IDs and cycle membership in O(V + E) iterative Tarjan.
    fn new(cfg: &Cfg, ref_cache: &'r mut RefTypeCache) -> Self {
        let n = cfg.doms.succs.len();
        let mut index = vec![u32::MAX; n];
        let mut lowlink = vec![0u32; n];
        let mut on_stack = vec![false; n];
        let mut tarjan_stack: Vec<usize> = Vec::with_capacity(n.min(64));
        let mut call_stack: Vec<(usize, usize)> = Vec::with_capacity(n.min(64));
        let mut scc_id = vec![0u32; n];
        let mut in_cycle = vec![false; n];
        let mut next_index = 0u32;
        let mut next_scc = 0u32;

        for start in 0..n {
            if index[start] != u32::MAX {
                continue;
            }
            index[start] = next_index;
            lowlink[start] = next_index;
            next_index += 1;
            tarjan_stack.push(start);
            on_stack[start] = true;
            call_stack.push((start, 0));

            while let Some(&mut (v, ref mut cursor)) = call_stack.last_mut() {
                let succs = &cfg.doms.succs[v];
                if *cursor < succs.len() {
                    let w = succs[*cursor].0 as usize;
                    *cursor += 1;
                    if index[w] == u32::MAX {
                        index[w] = next_index;
                        lowlink[w] = next_index;
                        next_index += 1;
                        tarjan_stack.push(w);
                        on_stack[w] = true;
                        call_stack.push((w, 0));
                    } else if on_stack[w] {
                        lowlink[v] = lowlink[v].min(index[w]);
                    }
                } else {
                    call_stack.pop();
                    if let Some(&(parent, _)) = call_stack.last() {
                        lowlink[parent] = lowlink[parent].min(lowlink[v]);
                    }
                    if lowlink[v] == index[v] {
                        let id = next_scc;
                        next_scc += 1;
                        let mut root_pos = tarjan_stack.len() - 1;
                        while tarjan_stack[root_pos] != v {
                            root_pos -= 1;
                        }
                        let multi = tarjan_stack.len() - root_pos > 1;
                        for &w in &tarjan_stack[root_pos..] {
                            on_stack[w] = false;
                            scc_id[w] = id;
                            in_cycle[w] = multi || cfg.doms.succs[w].contains(&RBlockId(w as u32));
                        }
                        tarjan_stack.truncate(root_pos);
                    }
                }
            }
        }

        Self {
            scc_id,
            in_cycle,
            stamps: vec![0; n],
            epoch: 0,
            stack: Vec::with_capacity(n.min(64)),
            ref_cache,
        }
    }

    fn ty_contains_reference(&mut self, table: &TypeTable, ty: TypeId) -> bool {
        self.ref_cache.contains_reference(table, ty)
    }

    /// Whether there exists a path starting from a successor of `from_bb` to `target_bb` that
    /// never enters `stop_bb`. Returns `true` conservatively if a giant cyclic SCC exceeds
    /// [`MAX_REACH_VISITS`].
    fn can_reach_without(
        &mut self,
        cfg: &Cfg,
        from_bb: RBlockId,
        target_bb: RBlockId,
        stop_bb: RBlockId,
    ) -> bool {
        if target_bb == stop_bb {
            return false;
        }
        let from = from_bb.0 as usize;
        let target = target_bb.0 as usize;
        if from == target && !self.in_cycle[from] {
            return false;
        }
        let target_scc = self.scc_id[target];
        if self.scc_id[from] < target_scc {
            return false;
        }
        let from_succs = &cfg.doms.succs[from];
        if from_succs.is_empty() {
            return false;
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamps.fill(0);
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
            let si = succ.0 as usize;
            if self.scc_id[si] < target_scc {
                continue;
            }
            if self.stamps[si] != epoch {
                self.stamps[si] = epoch;
                self.stack.push(succ);
            }
        }
        let mut visited = 0usize;
        while let Some(cur) = self.stack.pop() {
            visited += 1;
            if visited > MAX_REACH_VISITS {
                return true;
            }
            for &succ in &cfg.doms.succs[cur.0 as usize] {
                if succ == stop_bb {
                    continue;
                }
                if succ == target_bb {
                    return true;
                }
                let si = succ.0 as usize;
                if self.scc_id[si] < target_scc {
                    continue;
                }
                if self.stamps[si] != epoch {
                    self.stamps[si] = epoch;
                    self.stack.push(succ);
                }
            }
        }
        false
    }
}

/// Deduplicates non-mutated block parameters that receive identical incoming arguments on every
/// edge targeting the block.
fn dedup_block_params(func: &mut Func) -> bool {
    if func.blocks.len() <= 1
        || !func
            .blocks
            .iter_enumerated()
            .any(|(bb, block)| bb != FuncBuilder::ENTRY && !block.params.is_empty())
    {
        return false;
    }

    let mut mutated: BTreeSet<ValueId> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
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
    }

    let incoming = Cfg::incoming_edges(func);
    let cfg = Cfg::of(func);
    let sites = build_use_sites(func);
    let mut replace_val: BTreeMap<ValueId, ValueId> = BTreeMap::new();

    for (bb, block) in func.blocks.iter_enumerated() {
        if bb == FuncBuilder::ENTRY || block.params.is_empty() {
            continue;
        }
        let edges = &incoming[bb.0 as usize];
        if edges.is_empty() {
            continue;
        }
        // Single-predecessor trivial block parameter forwarding: when `bb` has exactly one
        // incoming edge from a dominating predecessor `pred != bb` and neither `param` nor `arg`
        // is mutated, forward all uses of `param` directly to `arg` so `forward_slice_views` and
        // `sink_pure_ops` see through scalarized single-pred merges in the very same round.
        if let &[(pred, args)] = edges.as_slice() {
            if pred != bb && cfg.doms.is_reachable(pred) && cfg.doms.dominates(pred, bb) {
                for (pos, &param) in block.params.iter().enumerate() {
                    if sites[param.0 as usize].is_empty() || mutated.contains(&param) {
                        continue;
                    }
                    let Some(&arg) = args.get(pos) else {
                        continue;
                    };
                    if arg == param || mutated.contains(&arg) {
                        continue;
                    }
                    let dp = func.values[param];
                    let da = func.values[arg];
                    if dp.ty == da.ty && dp.carrier == da.carrier {
                        replace_val.insert(param, arg);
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
            if sites[pj.0 as usize].is_empty() || mutated.contains(&pj) {
                continue;
            }
            let dj = func.values[pj];
            for i in 0..j {
                if keep_for_pos[i].is_some() {
                    continue;
                }
                let pi = block.params[i];
                if mutated.contains(&pi) {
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
                    replace_val.insert(pj, pi);
                    break;
                }
            }
        }
    }

    if replace_val.is_empty() {
        return false;
    }

    // Rewrite every operand use of merged params across the function, leaving the now-unused
    // duplicate parameter definitions in place so `Func::verify` stays valid until `dce` compacts.
    for block in &mut func.blocks {
        block.visit_values_mut(|v| {
            while let Some(&next) = replace_val.get(v) {
                *v = next;
            }
        });
    }

    true
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UseLoc {
    Op(RBlockId, usize),
    Term(RBlockId),
}

impl UseLoc {
    fn block(self) -> RBlockId {
        match self {
            UseLoc::Op(bb, _) | UseLoc::Term(bb) => bb,
        }
    }
}

/// Builds a use-site index for every value in `func`.
fn build_use_sites(func: &Func) -> Vec<Vec<UseLoc>> {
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

/// Traces a value upward through `Move` and `Field` to its local ownership root, also recording
/// the outermost field index directly projected off `root` (if any) for disjoint-field checks.
fn trace_ownership_root(
    func: &Func,
    du: &DefUse,
    fresh: &[bool],
    v: ValueId,
) -> (ValueId, Option<(Option<u32>, u32)>) {
    let mut cur = v;
    let mut top_field: Option<(Option<u32>, u32)> = None;
    for _ in 0..16 {
        match du.def_kind(func, cur) {
            Some(OpKind::Move(src)) if fresh[src.0 as usize] => {
                cur = *src;
            }
            Some(OpKind::Field {
                base,
                variant,
                field,
            }) if fresh[base.0 as usize] => {
                top_field = Some((*variant, *field));
                cur = *base;
            }
            _ => break,
        }
    }
    (cur, top_field)
}

/// Collects all members of `root`'s `Move`/`Field` family, tagged with the outermost field
/// `(variant, field)` projected directly from `root` (`None` means the whole `root`).
fn collect_family(
    func: &Func,
    sites: &[Vec<UseLoc>],
    root: ValueId,
) -> BTreeMap<ValueId, Option<(Option<u32>, u32)>> {
    let mut family: BTreeMap<ValueId, Option<(Option<u32>, u32)>> = BTreeMap::new();
    let mut queue = VecDeque::new();
    family.insert(root, None);
    queue.push_back((root, None));

    while let Some((val, top_field)) = queue.pop_front() {
        for &loc in &sites[val.0 as usize] {
            let UseLoc::Op(bb, oi) = loc else {
                continue;
            };
            let Some(op) = func.blocks[bb].op(oi) else {
                continue;
            };
            let Some(res) = op.result else {
                continue;
            };
            let next_tag = match &op.kind {
                OpKind::Move(src) if *src == val => Some(top_field),
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if *base == val => Some(top_field.or(Some((*variant, *field)))),
                _ => None,
            };
            if let Some(tag) = next_tag {
                if let std::collections::btree_map::Entry::Vacant(slot) = family.entry(res) {
                    slot.insert(tag);
                    queue.push_back((res, tag));
                }
            }
        }
    }
    family
}

/// Whether two top-level field tags on the same `root` could overlap.
fn field_tags_overlap(a: Option<(Option<u32>, u32)>, b: Option<(Option<u32>, u32)>) -> bool {
    match (a, b) {
        (Some(fa), Some(fb)) => fa == fb,
        _ => true,
    }
}

/// Whether `root`'s distinct fields are guaranteed disjoint (no shared mutable JS object across
/// two different field indices).
fn root_has_disjoint_fields(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    du: &DefUse,
    incoming: &[Vec<(RBlockId, &[ValueId])>],
    root: ValueId,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    if let Some((bb, pos)) = du.param_site(root) {
        if bb == FuncBuilder::ENTRY {
            return !is_ptr_or_ref(table, func.values[root].ty);
        }
        if is_ptr_or_ref(table, func.values[root].ty) {
            return false;
        }
        let edges = &incoming[bb.0 as usize];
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
                root_has_disjoint_fields(func, table, cfg, du, incoming, arg, depth - 1)
            });
        return saw_other && all_ok;
    }
    if let Some((bb, oi)) = du.def_site(root) {
        if is_taken_niche_move(func, table, du, bb, oi) {
            return true;
        }
    }
    match du.def_kind(func, root) {
        Some(OpKind::Copy(_)) => true,
        Some(OpKind::Move(src)) => {
            root_has_disjoint_fields(func, table, cfg, du, incoming, *src, depth - 1)
        }
        Some(OpKind::Field { base, .. }) => {
            root_has_disjoint_fields(func, table, cfg, du, incoming, *base, depth - 1)
        }
        Some(OpKind::Call {
            semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
            host: None,
            ..
        }) => !is_ptr_or_ref(table, func.values[root].ty),
        Some(OpKind::Aggregate { fields, .. }) => {
            let mut seen = BTreeSet::new();
            fields
                .iter()
                .all(|&f| !table.needs_clone(func.values[f].ty) || seen.insert(f))
        }
        _ => false,
    }
}

/// True when `other_ty` cannot be mutated through to store a leaked reference out of a call or
/// closure capture (allows immutable `&T`, plain non-pointer values, and `&mut U` whose pointee
/// contains no Rust references).
fn is_non_escaping_other_arg(table: &TypeTable, reach: &mut ReachCx<'_>, other_ty: TypeId) -> bool {
    let peeled = table.peeled(other_ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference {
            pointee,
            mutable: true,
        }) => !reach.ty_contains_reference(table, *pointee),
        Some(TypeKind::RawPointer { .. }) => false,
        _ => true,
    }
}

fn loc_strictly_before_consume(
    cfg: &Cfg,
    reach: &mut ReachCx<'_>,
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
                _ => !reach.can_reach_without(cfg, consume_bb, u_bb, root_bb),
            };
            let ok_after = extra_after_bb.is_none_or(|after_bb| {
                after_bb == root_bb
                    || (after_bb != u_bb && !reach.can_reach_without(cfg, after_bb, u_bb, root_bb))
            });
            ok_before && ok_after
        }
        UseLoc::Term(u_bb) => {
            let ok_before =
                u_bb != consume_bb && !reach.can_reach_without(cfg, consume_bb, u_bb, root_bb);
            let ok_after = extra_after_bb.is_none_or(|after_bb| {
                after_bb == root_bb
                    || (after_bb != u_bb && !reach.can_reach_without(cfg, after_bb, u_bb, root_bb))
            });
            ok_before && ok_after
        }
    }
}

/// True when `borrow_res` (an immutable `BorrowView { root: Root::Value(_), mutable: false }`)
/// only feeds short-lived read-only uses (scalar `Deref`, `Drop(None)`, local closure `Aggregate`
/// / `BorrowView` / `Unsize` envelopes, or direct Rust calls whose other `&mut` pointees cannot
/// receive references and whose pointer-carrying results are dead on every path from
/// `consume_loc`) that all execute strictly before `consume_loc`.
#[allow(
    clippy::too_many_arguments,
    reason = "CFG/def-use borrow-liveness check needs function, type table, CFG, reachability, sites, and target"
)]
fn is_dead_readonly_borrow_before(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    reach: &mut ReachCx<'_>,
    sites: &[Vec<UseLoc>],
    borrow_res: ValueId,
    consume_loc: UseLoc,
    extra_after_bb: Option<RBlockId>,
    root_bb: RBlockId,
) -> bool {
    let consume_bb = consume_loc.block();
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    let mut stack: Vec<ValueId> = vec![borrow_res];
    visited.insert(borrow_res);

    while let Some(v) = stack.pop() {
        for &loc in &sites[v.0 as usize] {
            if !loc_strictly_before_consume(cfg, reach, loc, consume_loc, extra_after_bb, root_bb) {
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
                        f == v || is_non_escaping_other_arg(table, reach, func.values[f].ty)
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
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == v && (path.is_empty() || path.as_slice() == [Proj::Deref]) => {
                    let Some(res) = u_op.result else {
                        return false;
                    };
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
                    callee: crate::jir::semantic::Callee::Direct { .. },
                    args,
                    semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                    host: None,
                    ..
                } => {
                    if let Some(res) = u_op.result {
                        if reach.ty_contains_reference(table, func.values[res].ty) {
                            // A call returning a reference is still safe if `res` is never
                            // observed on any path reaching `consume_loc`.
                            let res_dead_at_consume =
                                sites[res.0 as usize].iter().all(|&rloc| match rloc {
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
                                                cfg,
                                                reach,
                                                rloc,
                                                consume_loc,
                                                extra_after_bb,
                                                root_bb,
                                            )
                                        } else {
                                            r_bb != consume_bb
                                                && !reach.can_reach_without(
                                                    cfg, consume_bb, r_bb, root_bb,
                                                )
                                                && !reach.can_reach_without(
                                                    cfg, r_bb, consume_bb, root_bb,
                                                )
                                                && extra_after_bb.is_none_or(|after_bb| {
                                                    after_bb == root_bb
                                                        || (after_bb != r_bb
                                                            && !reach.can_reach_without(
                                                                cfg, after_bb, r_bb, root_bb,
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
                                                && !reach.can_reach_without(
                                                    cfg, consume_bb, r_bb, root_bb,
                                                )
                                        } else {
                                            r_bb != consume_bb
                                                && !reach.can_reach_without(
                                                    cfg, consume_bb, r_bb, root_bb,
                                                )
                                                && !reach.can_reach_without(
                                                    cfg, r_bb, consume_bb, root_bb,
                                                )
                                                && extra_after_bb.is_none_or(|after_bb| {
                                                    after_bb == root_bb
                                                        || (after_bb != r_bb
                                                            && !reach.can_reach_without(
                                                                cfg, after_bb, r_bb, root_bb,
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
                        if !is_non_escaping_other_arg(table, reach, func.values[arg].ty) {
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

/// Core ownership-transfer predicate: returns `true` iff consuming `src` at `consume_loc`
/// (with optional `extra_after_bb` that receives the transferred value, such as a target block
/// for an edge transfer) has ZERO overlapping live uses of `src`'s ownership root `root` that can
/// execute concurrently with or after `consume_loc` on the same dynamic definition of `root`.
///
/// Specifically checks:
/// - `consume_bb` cannot loop back to itself without crossing `root_bb` (at most one execution
///   per dynamic definition of `root`).
/// - If `consume_loc` is `UseLoc::Term(bb)`, `src` is used only once in `bb.term` (e.g. not
///   passed twice to two different parameters or twice on the same edge).
/// - Every overlapping read-only use (`Discriminant`, non-cloning `Field`, no-op `Drop`) executes
///   strictly before `consume_loc` (never reachable from `consume_bb` or `extra_after_bb` without
///   crossing `root_bb`).
/// - Every other overlapping consuming use is strictly mutually exclusive with `consume_bb` (and
///   not reachable from `extra_after_bb` without crossing `root_bb`).
#[allow(
    clippy::too_many_arguments,
    reason = "ownership-transfer predicate needs function, type table, CFG, reachability, def-use, incoming edges, sites, freshness, and target"
)]
fn is_exclusively_consumed_at(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    reach: &mut ReachCx<'_>,
    du: &DefUse,
    incoming: &[Vec<(RBlockId, &[ValueId])>],
    sites: &[Vec<UseLoc>],
    fresh: &[bool],
    src: ValueId,
    consume_loc: UseLoc,
    extra_after_bb: Option<RBlockId>,
) -> Option<ValueId> {
    if !fresh[src.0 as usize] {
        return None;
    }
    let (root, consume_tag) = trace_ownership_root(func, du, fresh, src);
    let root_bb = def_block_of(du, root)?;
    let consume_bb = consume_loc.block();

    // At most one execution of `consume_bb` per dynamic definition of `root`.
    if reach.can_reach_without(cfg, consume_bb, consume_bb, root_bb) {
        return None;
    }
    if let Some(after_bb) = extra_after_bb {
        if after_bb != root_bb && reach.can_reach_without(cfg, after_bb, consume_bb, root_bb) {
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
                            .is_some_and(|p| !sites[p.0 as usize].is_empty())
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

    let disjoint_ok =
        consume_tag.is_some() && root_has_disjoint_fields(func, table, cfg, du, incoming, root, 4);
    let family = collect_family(func, sites, root);

    for (&member, &m_tag) in &family {
        let overlaps = if disjoint_ok {
            field_tags_overlap(consume_tag, m_tag)
        } else {
            true
        };
        if !overlaps {
            continue;
        }
        for &loc in &sites[member.0 as usize] {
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
                            _ => reach.can_reach_without(cfg, consume_bb, u_bb, root_bb),
                        };
                        let after_edge_reaches = extra_after_bb.is_some_and(|after_bb| {
                            after_bb != root_bb
                                && (after_bb == u_bb
                                    || reach.can_reach_without(cfg, after_bb, u_bb, root_bb))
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
                                _ => reach.can_reach_without(cfg, u_bb, consume_bb, root_bb),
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
                        OpKind::Discriminant(_) => true,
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
                            is_dead_readonly_borrow_before(
                                func,
                                table,
                                cfg,
                                reach,
                                sites,
                                bres,
                                consume_loc,
                                extra_after_bb,
                                root_bb,
                            )
                        }),
                        _ => false,
                    };
                    if is_readonly {
                        let ok_ro = match consume_loc {
                            UseLoc::Op(_, c_oi) if u_bb == consume_bb => u_oi < c_oi,
                            UseLoc::Term(_) if u_bb == consume_bb => true,
                            _ => !reach.can_reach_without(cfg, consume_bb, u_bb, root_bb),
                        };
                        let ok_after = extra_after_bb.is_none_or(|after_bb| {
                            after_bb == root_bb
                                || (after_bb != u_bb
                                    && !reach.can_reach_without(cfg, after_bb, u_bb, root_bb))
                        });
                        if !ok_ro || !ok_after {
                            return None;
                        }
                    } else {
                        let ok_excl = u_bb != consume_bb
                            && !reach.can_reach_without(cfg, consume_bb, u_bb, root_bb)
                            && !reach.can_reach_without(cfg, u_bb, consume_bb, root_bb);
                        let ok_after = extra_after_bb.is_none_or(|after_bb| {
                            after_bb == root_bb
                                || (after_bb != u_bb
                                    && !reach.can_reach_without(cfg, after_bb, u_bb, root_bb))
                        });
                        if !ok_excl || !ok_after {
                            return None;
                        }
                    }
                }
                UseLoc::Term(u_bb) => {
                    let ok_excl = u_bb != consume_bb
                        && !reach.can_reach_without(cfg, consume_bb, u_bb, root_bb)
                        && !reach.can_reach_without(cfg, u_bb, consume_bb, root_bb);
                    let ok_after = extra_after_bb.is_none_or(|after_bb| {
                        after_bb == root_bb
                            || (after_bb != u_bb
                                && !reach.can_reach_without(cfg, after_bb, u_bb, root_bb))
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
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    reach: &mut ReachCx<'_>,
    du: &DefUse,
    incoming: &[Vec<(RBlockId, &[ValueId])>],
    sites: &[Vec<UseLoc>],
) -> Vec<bool> {
    let n = func.values.len();
    let mut fresh = vec![false; n];
    // Owned by-value entry parameters (non-reference, non-raw-pointer) are exclusively owned by
    // the callee in Rust's calling convention.
    if let Some(entry_block) = func.blocks.get(FuncBuilder::ENTRY) {
        let entry_has_preds = func.blocks.iter().any(|b| {
            b.term
                .successors()
                .into_iter()
                .any(|t| t == FuncBuilder::ENTRY)
        });
        if !entry_has_preds {
            for &param in &entry_block.params {
                let def = func.values[param];
                if def.carrier == Carrier::Baseline && !is_ptr_or_ref(table, def.ty) {
                    fresh[param.0 as usize] = true;
                }
            }
        }
    }

    let max_iters = if func.blocks.len() >= 512 { 3 } else { 8 };
    for _ in 0..max_iters {
        let mut changed = false;
        for &bb in &cfg.doms.rpo {
            if bb != FuncBuilder::ENTRY {
                let edges: Vec<(RBlockId, &[ValueId])> = incoming[bb.0 as usize]
                    .iter()
                    .copied()
                    .filter(|(pred, _)| cfg.doms.is_reachable(*pred))
                    .collect();
                if !edges.is_empty() {
                    for (pos, &param) in func.blocks[bb].params.iter().enumerate() {
                        if fresh[param.0 as usize]
                            || func.values[param].carrier != Carrier::Baseline
                        {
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
                                func,
                                table,
                                cfg,
                                reach,
                                du,
                                incoming,
                                sites,
                                &fresh,
                                arg,
                                UseLoc::Term(pred),
                                Some(bb),
                            )
                            .is_some()
                        });
                        if has_non_self && all_exclusive {
                            fresh[param.0 as usize] = true;
                            changed = true;
                        }
                    }
                }
            }
            for (oi, op) in func.blocks[bb].all_ops().enumerate() {
                let Some(res) = op.result else {
                    continue;
                };
                let ri = res.0 as usize;
                if fresh[ri] {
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
                    OpKind::Call {
                        semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                        host: None,
                        ..
                    } => !is_ptr_or_ref(table, def.ty),
                    OpKind::Move(src) => {
                        fresh[src.0 as usize] || is_taken_niche_move(func, table, du, bb, oi)
                    }
                    OpKind::Field { base, .. } => fresh[base.0 as usize],
                    OpKind::Aggregate { fields, .. } => {
                        !is_ptr_or_ref(table, def.ty)
                            && fields.iter().all(|&f| {
                                let f_ty = func.values[f].ty;
                                !table.needs_clone(f_ty)
                                    || is_ptr_or_ref(table, f_ty)
                                    || is_exclusively_consumed_at(
                                        func,
                                        table,
                                        cfg,
                                        reach,
                                        du,
                                        incoming,
                                        sites,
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
                    fresh[ri] = true;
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

fn is_pure_op_no_memory_write(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Unary { .. }
            | OpKind::Binary { .. }
            | OpKind::Cast { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::Aggregate { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::CellLoad(_)
            | OpKind::BorrowView { mutable: false, .. }
            | OpKind::RawView { mutable: false, .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
    )
}

fn has_candidate_clone_copy(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    only_non_scalarizable: bool,
) -> bool {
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
            if only_non_scalarizable {
                let pea_copy_safe =
                    super::super::candidates::shape(table, copy_ty, 0).is_some_and(|fields| {
                        super::super::candidates::shape_survives_copy(table, &fields)
                    });
                if pea_copy_safe {
                    continue;
                }
            }
            return true;
        }
    }
    false
}

/// Forwards read-only `Field`/`Discriminant` chains through `OpKind::Copy(src)` when `src`
/// cannot be mutated before those reads.
fn elide_readonly_copies(
    func: &mut Func,
    table: &TypeTable,
    cfg: &Cfg,
    reach: &mut ReachCx<'_>,
) -> bool {
    if !has_candidate_clone_copy(func, table, cfg, false) {
        return false;
    }
    let rewrites: Vec<(ValueId, ValueId)> = {
        let du = DefUse::of(func);
        let sites = build_use_sites(func);
        let incoming = Cfg::incoming_edges(func);
        let fresh = compute_fresh_owned(func, table, cfg, reach, &du, &incoming, &sites);

        let mut rewrites: Vec<(ValueId, ValueId)> = Vec::new();

        for &bb in &cfg.doms.rpo {
            let plain_len = func.blocks[bb].plain_ops.len();
            for oi in 0..plain_len {
                let op = &func.blocks[bb].plain_ops[oi];
                let (Some(copy_res), OpKind::Copy(src)) = (op.result, &op.kind) else {
                    continue;
                };
                if !table.needs_clone(func.values[copy_res].ty)
                    || func.values[copy_res].carrier != Carrier::Baseline
                    || func.values[*src].carrier != Carrier::Baseline
                {
                    continue;
                }
                if sites[copy_res.0 as usize].is_empty() {
                    continue;
                }

                let mut visited: BTreeSet<ValueId> = BTreeSet::new();
                let mut queue: VecDeque<ValueId> = VecDeque::new();
                visited.insert(copy_res);
                queue.push_back(copy_res);
                let mut leaf_locs: Vec<UseLoc> = Vec::new();
                let mut all_readonly = true;

                while let Some(cur) = queue.pop_front() {
                    for &loc in &sites[cur.0 as usize] {
                        let UseLoc::Op(u_bb, u_oi) = loc else {
                            all_readonly = false;
                            break;
                        };
                        let Some(u_op) = func.blocks[u_bb].op(u_oi) else {
                            all_readonly = false;
                            break;
                        };
                        match &u_op.kind {
                            OpKind::Discriminant(x) if *x == cur => {
                                leaf_locs.push(loc);
                            }
                            OpKind::Field { base, .. } if *base == cur => {
                                let Some(f_res) = u_op.result else {
                                    all_readonly = false;
                                    break;
                                };
                                if !table.needs_clone(func.values[f_res].ty) {
                                    leaf_locs.push(loc);
                                } else if visited.insert(f_res) {
                                    queue.push_back(f_res);
                                }
                            }
                            OpKind::Move(x) if *x == cur => {
                                // Never rewrite `OpKind::Move(copy_res)` into `OpKind::Move(src)`,
                                // which would move `src` and break subsequent uses of `src`.
                                if cur == copy_res {
                                    all_readonly = false;
                                    break;
                                }
                                if let Some(m_res) = u_op.result {
                                    if visited.insert(m_res) {
                                        queue.push_back(m_res);
                                    }
                                } else {
                                    all_readonly = false;
                                    break;
                                }
                            }
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            } => {
                                leaf_locs.push(loc);
                            }
                            _ => {
                                all_readonly = false;
                                break;
                            }
                        }
                    }
                    if !all_readonly {
                        break;
                    }
                }
                if !all_readonly || leaf_locs.is_empty() {
                    continue;
                }

                let same_block_pure = leaf_locs.iter().all(|&loc| {
                    let UseLoc::Op(u_bb, u_oi) = loc else {
                        return false;
                    };
                    u_bb == bb
                        && u_oi > oi
                        && (oi + 1..u_oi).all(|k| {
                            func.blocks[bb].op(k).is_some_and(|mid| {
                                !matches!(mid.kind, OpKind::Move(m) if m == *src)
                                    && is_pure_op_no_memory_write(&mid.kind)
                            })
                        })
                });

                let fresh_unmutated = if same_block_pure {
                    true
                } else if fresh[src.0 as usize] {
                    let (root, _) = trace_ownership_root(func, &du, &fresh, *src);
                    if let Some(root_bb) = def_block_of(&du, root) {
                        let family = collect_family(func, &sites, root);
                        let mut safe = true;
                        for &member in family.keys() {
                            for &loc in &sites[member.0 as usize] {
                                let is_pure_or_after_leaves = match loc {
                                    UseLoc::Op(u_bb, u_oi) => {
                                        if u_bb == bb && u_oi == oi {
                                            true
                                        } else if let Some(u_op) = func.blocks[u_bb].op(u_oi) {
                                            match &u_op.kind {
                                                OpKind::Move(m) if *m != *src => true,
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
                                                        !reach.can_reach_without(
                                                            cfg, u_bb, l_bb, root_bb,
                                                        )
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
                                            !reach.can_reach_without(cfg, u_bb, l_bb, root_bb)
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
                        safe
                    } else {
                        false
                    }
                } else {
                    false
                };

                if fresh_unmutated {
                    rewrites.push((copy_res, *src));
                }
            }
        }
        rewrites
    };

    if rewrites.is_empty() {
        return false;
    }

    let map: BTreeMap<ValueId, ValueId> = rewrites.into_iter().collect();
    for block in &mut func.blocks {
        block.visit_values_mut(|v| {
            while let Some(&next) = map.get(v) {
                *v = next;
            }
        });
    }
    true
}

/// Rewrites `OpKind::Copy(src)` -> `OpKind::Move(src)` across blocks when `src` belongs to a
/// freshly-owned local value that cannot be observed after `copy_bb` or consumed concurrently.
///
/// When `only_non_scalarizable` is `true`, skips `Copy` ops whose type PEA can directly scalarize
/// (`candidates::shape` + `candidates::shape_survives_copy`) so pre-PEA elision never inhibits
/// scalarization of copy-safe structs like `{ i32, i32 }`.
fn elide_dead_copies_filtered(
    func: &mut Func,
    table: &TypeTable,
    cfg: &Cfg,
    reach: &mut ReachCx<'_>,
    only_non_scalarizable: bool,
) -> bool {
    if !has_candidate_clone_copy(func, table, cfg, only_non_scalarizable) {
        return false;
    }
    let to_move: Vec<(RBlockId, usize)> = {
        let du = DefUse::of(func);
        let sites = build_use_sites(func);
        let incoming = Cfg::incoming_edges(func);
        let fresh = compute_fresh_owned(func, table, cfg, reach, &du, &incoming, &sites);

        let mut to_move: Vec<(RBlockId, usize)> = Vec::new();
        let mut touched_roots: BTreeSet<ValueId> = BTreeSet::new();

        for &copy_bb in &cfg.doms.rpo {
            let plain_len = func.blocks[copy_bb].plain_ops.len();
            for copy_oi in 0..plain_len {
                let op = &func.blocks[copy_bb].plain_ops[copy_oi];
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
                if only_non_scalarizable {
                    let pea_copy_safe = super::super::candidates::shape(table, copy_ty, 0)
                        .is_some_and(|fields| {
                            super::super::candidates::shape_survives_copy(table, &fields)
                        });
                    if pea_copy_safe {
                        continue;
                    }
                }
                if let Some(root) = is_exclusively_consumed_at(
                    func,
                    table,
                    cfg,
                    reach,
                    &du,
                    &incoming,
                    &sites,
                    &fresh,
                    *src,
                    UseLoc::Op(copy_bb, copy_oi),
                    None,
                ) {
                    if touched_roots.insert(root) {
                        to_move.push((copy_bb, copy_oi));
                    }
                }
            }
        }
        to_move
    };

    if to_move.is_empty() {
        return false;
    }

    for (bb, oi) in to_move {
        if let OpKind::Copy(src) = func.blocks[bb].plain_ops[oi].kind {
            func.blocks[bb].plain_ops[oi].kind = OpKind::Move(src);
        }
    }
    true
}

fn peel_copy_move_val(func: &Func, du: &DefUse, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        match du.def_kind(func, v) {
            Some(OpKind::Copy(x) | OpKind::Move(x)) => v = *x,
            _ => break,
        }
    }
    v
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
    let v = peel_copy_move_val(func, du, v);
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
                let inner_peeled = peel_copy_move_val(func, du, inner);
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

/// Returns `true` if `func.blocks[bb].plain_ops[i2]` is `Move(old)` (or `Copy(old)`) of a
/// non-indirect niche value immediately taken out of a mutable place via `Option::take()` /
/// `mem::replace()` (`old = Deref(p1) / Field(b, f)` followed by overwriting `StoreThrough(p2, v)`
/// / `SetField(b, f, v)` of the same structural place in the same block with no intervening writes).
fn is_taken_niche_move(
    func: &Func,
    table: &TypeTable,
    du: &DefUse,
    bb: RBlockId,
    i2: usize,
) -> bool {
    let plain = &func.blocks[bb].plain_ops;
    let Some(op) = plain.get(i2) else {
        return false;
    };
    let (Some(res), OpKind::Move(old)) = (op.result, &op.kind) else {
        return false;
    };
    let ty = func.values[res].ty;
    if table.is_indirect(ty)
        || !table.needs_clone(ty)
        || func.values[res].carrier != Carrier::Baseline
        || func.values[*old].carrier != Carrier::Baseline
    {
        return false;
    }
    let Some((def_bb, i1)) = du.def_site(*old) else {
        return false;
    };
    if def_bb != bb || i1 >= i2 {
        return false;
    }
    enum SourcePlace {
        Place(PlaceKey),
        DirectField(ValueId, Option<u32>, u32),
    }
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
            let b_peeled = peel_copy_move_val(func, du, *base);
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
    let mut derived: BTreeSet<ValueId> = BTreeSet::from([*old, res]);
    for (offset, cur_op) in plain[(i2 + 1)..].iter().enumerate() {
        let i3 = i2 + 1 + offset;
        let mut uses_old = false;
        cur_op.kind.for_each_use(|u| {
            if derived.contains(&u) {
                uses_old = true;
            }
        });
        let matched = match (&source_place, &cur_op.kind) {
            (SourcePlace::Place(src_key), OpKind::StoreThrough { ptr, v }) => {
                !derived.contains(v)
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
                !derived.contains(v)
                    && matches!(
                        src_key.steps.last(),
                        Some(PlaceStep::Field { variant: sv, field: sf })
                            if sv == variant && sf == field
                    )
                    && {
                        let b_peeled = peel_copy_move_val(func, du, *base);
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
                peel_copy_move_val(func, du, *base) == *b_root
                    && variant == var
                    && field == fld
                    && !derived.contains(v)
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
                derived.insert(r);
            }
        }
    }
    false
}

/// Elides deep clones on fieldless aggregates and same-block `Option::take()` / `mem::replace()`
/// idioms:
/// 1. `Copy(src)` of any fieldless `Aggregate` (such as `Option::None` or `Yaml::BadValue`,
///    including through a same-block unmutated `Deref(BorrowView(local, []))`) re-materializes a
///    fresh fieldless `Aggregate` directly at `i2`.
/// 2. For non-indirect niche-carrying values (`!table.is_indirect(ty) && table.needs_clone(ty)`,
///    e.g. `NullNiche` `Option<T>`), same-block `old = Deref(p1); w = Copy(old);
///    StoreThrough(p2, new_val)` (matching structurally equivalent `(root, path)` places, or
///    `Field(Deref(p_base), f)` / `SetField`) promotes `Copy(old)` -> `Move(old)` because writing
///    a non-indirect niche type rebinds the slot/field without mutating `old` in place.
#[allow(
    clippy::too_many_lines,
    reason = "handles fieldless aggregate materialization and Option::take/mem::replace rewrite in one scan"
)]
fn elide_replace_take_copies(func: &mut Func, table: &TypeTable, cfg: &Cfg) -> bool {
    let du = DefUse::of(func);
    let sites = build_use_sites(func);

    let mut materialize_none: Vec<(
        RBlockId,
        usize,
        crate::jir::semantic::TypeId,
        u32,
        Option<u32>,
    )> = Vec::new();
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
            if !table.needs_clone(ty)
                || func.values[copy_res].carrier != Carrier::Baseline
                || func.values[*src].carrier != Carrier::Baseline
            {
                continue;
            }

            // Pattern 1a: direct fieldless Aggregate (`Option::None`, `Yaml::BadValue`, etc.).
            let peeled_src = peel_copy_move_val(func, &du, *src);
            if let Some(OpKind::Aggregate {
                ty: agg_ty,
                variant,
                active_field,
                fields,
            }) = du.def_kind(func, peeled_src)
            {
                if fields.is_empty()
                    && *agg_ty == ty
                    && func.values[peeled_src].ty == ty
                    && func.values[peeled_src].carrier == Carrier::Baseline
                {
                    materialize_none.push((bb, i2, *agg_ty, *variant, *active_field));
                    continue;
                }
            }
            // Pattern 1b: `u = Aggregate(fieldless); g = BorrowView(Value(u), []); t = Deref(g);
            // Copy(t)` in the same block with no intervening memory writes (e.g. `mem::swap`
            // reading a freshly initialized `Yaml::BadValue`).
            if let Some(OpKind::Deref(ptr)) = du.def_kind(func, peeled_src) {
                let ptr_peeled = peel_copy_move_val(func, &du, *ptr);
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

            if table.is_indirect(ty) {
                continue;
            }

            // Pattern 2: same-block `Option::take()` / `mem::replace()` on a non-indirect niche
            // type: `old = Deref(p1) / Field(base, f); w = Copy(old); StoreThrough(p2, new_val) /
            // SetField(base, f, new_val)`.
            let old = *src;
            let Some((def_bb, i1)) = du.def_site(old) else {
                continue;
            };
            if def_bb != bb || i1 >= i2 {
                continue;
            }
            // Verify `old` is ONLY used at `i2` and optional no-op `Drop(old, None)` ops in plain
            // blocks (which we delete so `Func::verify` never flags `UseAfterMove`).
            let mut old_drops: Vec<(RBlockId, usize)> = Vec::new();
            let mut old_uses_ok = true;
            for &loc in &sites[old.0 as usize] {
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

            enum SourcePlace {
                Place(PlaceKey),
                DirectField(ValueId, Option<u32>, u32),
            }
            let source_place = match &func.blocks[bb].plain_ops[i1].kind {
                OpKind::Deref(p) => {
                    let p_ty = table.peeled(func.values[*p].ty);
                    if !matches!(
                        table.get(p_ty).map(|d| &d.kind),
                        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                    ) {
                        continue;
                    }
                    let Some(key) = resolve_place_key(func, &du, *p, 6) else {
                        continue;
                    };
                    SourcePlace::Place(key)
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    let b_peeled = peel_copy_move_val(func, &du, *base);
                    if let Some(OpKind::Deref(p_base)) = du.def_kind(func, b_peeled) {
                        if let Some(mut key) = resolve_place_key(func, &du, *p_base, 6) {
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
                _ => continue,
            };

            let pure_between = |k: usize| -> bool {
                matches!(
                    func.blocks[bb].plain_ops[k].kind,
                    OpKind::BorrowView { .. } | OpKind::RawView { .. }
                ) || is_pure_op_no_memory_write(&func.blocks[bb].plain_ops[k].kind)
            };

            // Verify all ops between `i1` and `i2` do not write memory.
            if !(i1 + 1..i2).all(pure_between) {
                continue;
            }

            // Scan forward from `i2 + 1` for the matching overwriting store before any effect.
            let mut derived_from_old: BTreeSet<ValueId> = BTreeSet::from([old, copy_res]);
            for i3 in (i2 + 1)..plain_len {
                let cur_op = &func.blocks[bb].plain_ops[i3];
                let mut uses_old = false;
                cur_op.kind.for_each_use(|u| {
                    if derived_from_old.contains(&u) {
                        uses_old = true;
                    }
                });
                let matched_store = match (&source_place, &cur_op.kind) {
                    (SourcePlace::Place(src_key), OpKind::StoreThrough { ptr, v }) => {
                        !derived_from_old.contains(v)
                            && resolve_place_key(func, &du, *ptr, 6)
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
                        !derived_from_old.contains(v)
                            && matches!(
                                src_key.steps.last(),
                                Some(PlaceStep::Field { variant: sv, field: sf })
                                    if sv == variant && sf == field
                            )
                            && {
                                let b_peeled = peel_copy_move_val(func, &du, *base);
                                if let Some(OpKind::Deref(p_base)) = du.def_kind(func, b_peeled) {
                                    resolve_place_key(func, &du, *p_base, 6).is_some_and(|mut k| {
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
                        peel_copy_move_val(func, &du, *base) == *b_root
                            && variant == var
                            && field == fld
                            && !derived_from_old.contains(v)
                    }
                    _ => false,
                };
                if matched_store {
                    to_move.push((bb, i2));
                    dead_drops.extend(old_drops);
                    break;
                }
                if !pure_between(i3) {
                    break;
                }
                if uses_old {
                    if let Some(res) = cur_op.result {
                        derived_from_old.insert(res);
                    }
                }
            }
        }
    }

    if materialize_none.is_empty() && to_move.is_empty() {
        return false;
    }

    for (bb, oi, agg_ty, variant, active_field) in materialize_none {
        func.blocks[bb].plain_ops[oi].kind = OpKind::Aggregate {
            ty: agg_ty,
            variant,
            active_field,
            fields: Vec::new(),
        };
    }
    for (bb, oi) in to_move {
        if let OpKind::Copy(src) = func.blocks[bb].plain_ops[oi].kind {
            func.blocks[bb].plain_ops[oi].kind = OpKind::Move(src);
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
            for d_oi in indices.into_iter().rev() {
                func.blocks[d_bb].plain_ops.remove(d_oi);
            }
        }
    }
    true
}

fn has_any_clone_copy(func: &Func, table: &TypeTable) -> bool {
    func.blocks.iter().any(|b| {
        b.plain_ops.iter().any(|op| {
            matches!(op.kind, OpKind::Copy(_))
                && op.result.is_some_and(|r| {
                    func.values[r].carrier == Carrier::Baseline
                        && table.needs_clone(func.values[r].ty)
                })
        })
    })
}

/// Pre-PEA pass: promotes `Copy(src)` -> `Move(src)` ONLY for types whose `Copy` PEA cannot
/// scalarize (types containing `needs_clone` fields such as `(&[u8], &[u8])` or `Option<Token>`),
/// so `Analysis::of` sees `Move` instead of escaping both `src` and `copy_res`.
pub(super) fn elide_non_scalarizable_copies(
    func: &mut Func,
    table: &TypeTable,
    ref_cache: &mut RefTypeCache,
) -> bool {
    let mut changed = false;
    if dedup_block_params(func) {
        changed = true;
    }
    if !has_any_clone_copy(func, table) {
        return changed;
    }
    let cfg = Cfg::of(func);
    let mut reach = ReachCx::new(&cfg, ref_cache);
    for _ in 0..3 {
        let mut iter_changed = false;
        if elide_replace_take_copies(func, table, &cfg) {
            iter_changed = true;
            changed = true;
        }
        if elide_readonly_copies(func, table, &cfg, &mut reach) {
            iter_changed = true;
            changed = true;
        }
        if elide_dead_copies_filtered(func, table, &cfg, &mut reach, true) {
            iter_changed = true;
            changed = true;
        }
        if !iter_changed {
            break;
        }
    }
    changed
}

/// Runs duplicate-parameter elimination, read-only `Copy` forwarding, `Option::take` /
/// `mem::replace` clone elision, and cross-block dead `Copy` -> `Move` elision to a short fixpoint.
pub(super) fn elide_cross_block_copies(
    func: &mut Func,
    table: &TypeTable,
    ref_cache: &mut RefTypeCache,
) -> bool {
    let mut changed = false;
    if dedup_block_params(func) {
        changed = true;
    }
    if !has_any_clone_copy(func, table) {
        return changed;
    }
    let cfg = Cfg::of(func);
    let mut reach = ReachCx::new(&cfg, ref_cache);
    for _ in 0..5 {
        let mut iter_changed = false;
        if elide_replace_take_copies(func, table, &cfg) {
            iter_changed = true;
            changed = true;
        }
        if elide_readonly_copies(func, table, &cfg, &mut reach) {
            iter_changed = true;
            changed = true;
        }
        if elide_dead_copies_filtered(func, table, &cfg, &mut reach, false) {
            iter_changed = true;
            changed = true;
        }
        if !iter_changed {
            break;
        }
    }
    changed
}
