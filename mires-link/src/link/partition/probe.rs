//! Cold-build Stage 1 `&str` provenance probe target selection and execution.
//!
//! Avoids whole-program JIR decoding and SSA construction on cold builds whenever a small
//! provably-reachable subset of functions yields a self-verified `fat_str = true` witness:
//!
//! 1. Indexes `reachable` into dense `u32` IDs and runs a full-reachable S2 BFS from program
//!    roots (zero premature sink-discovery cutoff, zero `JsName` cloning across the graph) while
//!    recording direct non-stdlib `Fn` callers of every `HAS_STR_PROV_SINK` candidate.
//! 2. Classifies each reachable sink candidate's S2 `Fn` callee closure size and selects up to
//!    `MAX_PROBE_CANDIDATES` sinks via structural round-robin diversity across `(crate_name,
//!    PartitionId)` so noisy low-level crates cannot starve deeper crates' sinks.
//! 3. Builds the probe set with two-pass incremental budgeting: Pass 1 commits diverse sinks,
//!    shortest root paths, and small closures; Pass 2 round-robin samples diverse direct
//!    non-stdlib callers of small-closure sinks plus each caller's root path and tiny helper
//!    callees (capturing `&str -> &[u8]` / `&str -> *const u8` bridges into `&[u8]` sinks).
//! 4. When `any_type_id` is set, anchors up to `MAX_PROBE_TYPE_ID_ANCHORS` smallest `HAS_TYPE_ID`
//!    functions and includes the exact 6-hop 0-arg callee closure before decoding and invoking
//!    [`BaselineLowerer::probe_stage1_fat_str`], failing closed (`None`) if the hard cap is
//!    exceeded.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use mires_object::index_vec::IndexVec;
use mires_object::jir::summary::{ItemSummary, ThinFlags};
use mires_object::object::ItemKind;

use crate::diag::Sink;
use crate::item::{JsName, LinkItem};
use crate::opts::Opts;

use super::{
    collect_zero_arg_callees, decode_name_set, is_core_or_alloc_item, BaselineLowerer, EntryIdx,
    PartitionId, Stage1ProbeInput, Stage1ThinScan,
};

const MAX_PROBE_CANDIDATES: usize = 64;
const MAX_PROBE_CALLEE_CLOSURE: usize = 48;
const MAX_CALLER_OWN_CLOSURE: usize = 24;
const MAX_CALLER_TINY_CALLEE_CLOSURE: usize = 12;
const MAX_CALLERS_PER_SINK: usize = 6;
const MAX_TINY_CALLEES_PER_CALLER: usize = 12;
const MAX_SMALL_CALLEES_PER_LARGE_SINK: usize = 8;
const MAX_PROBE_SINK_BUDGET: usize = 1024;
const MAX_PROBE_TOTAL_NAMES: usize = 1800;
const MAX_PROBE_TYPE_ID_ANCHORS: usize = 16;
const HARD_PROBE_CAP: usize = 3072;

/// Executes the fast Stage 1 `fat_str = true` cold probe and returns verified minimal witness
/// function sets on success, or `None` to fail closed to full Stage 1 analysis.
pub(super) fn run_stage1_fat_str_probe<F>(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    thin_scan: &Stage1ThinScan,
    runner: &dyn BaselineLowerer,
    part_id_of: F,
) -> Option<Vec<BTreeSet<JsName>>>
where
    F: Fn(&LinkItem) -> PartitionId,
{
    let str_prov_debug = crate::env::knob_enabled(crate::env::EnvKnob::StrProvDebug);
    let Some(plan) =
        plan_stage1_probe_targets(table, reachable, opts.roots(), thin_scan, &part_id_of)
    else {
        if str_prov_debug {
            eprintln!(
                "[probe-debug] plan_stage1_probe_targets returned None (sinks={} any_type_id={})",
                thin_scan.sink_candidates.len(),
                thin_scan.any_type_id()
            );
        }
        return None;
    };

    decode_name_set(dcx, table, &plan.probe_names, opts);

    let probe_thin_type_id_fns = plan
        .probe_names
        .iter()
        .filter(|name| {
            table
                .get(*name)
                .and_then(|it| it.jir.summary())
                .and_then(ItemSummary::thin)
                .is_some_and(|t| t.flags.contains(ThinFlags::HAS_TYPE_ID))
        })
        .count();

    let res = runner.probe_stage1_fat_str(Stage1ProbeInput {
        table,
        probe_names: &plan.probe_names,
        complete_candidates: &plan.complete_candidates,
        s2_core_and_alloc_ids: &thin_scan.core_and_alloc_ids,
        need_type_id_fold: thin_scan.any_type_id(),
        total_thin_type_id_fns: thin_scan.total_type_id_fns,
        probe_thin_type_id_fns,
        opts,
    });
    if str_prov_debug {
        eprintln!(
            "[probe-debug] probe_names={} complete_cands={} probe_tid={}/{} result={}",
            plan.probe_names.len(),
            plan.complete_candidates.len(),
            probe_thin_type_id_fns,
            thin_scan.total_type_id_fns,
            res.as_ref().map_or(0, Vec::len)
        );
    }
    res
}

struct Stage1ProbePlan {
    probe_names: Vec<JsName>,
    complete_candidates: BTreeSet<JsName>,
}

struct DenseReachGraph<'a> {
    entries: IndexVec<EntryIdx, (&'a JsName, &'a LinkItem)>,
    name_to_idx: HashMap<&'a str, EntryIdx>,
    is_fn_body: IndexVec<EntryIdx, bool>,
    is_diverging: IndexVec<EntryIdx, bool>,
    op_count: IndexVec<EntryIdx, u16>,
    dist: IndexVec<EntryIdx, Option<u32>>,
    parent: IndexVec<EntryIdx, Option<EntryIdx>>,
    sink_indices: Vec<EntryIdx>,
    callers_by_sink: Vec<Vec<EntryIdx>>,
}

impl<'a> DenseReachGraph<'a> {
    fn build(
        table: &'a BTreeMap<JsName, LinkItem>,
        reachable: &[JsName],
        extra_roots: &[String],
        thin_scan: &Stage1ThinScan,
    ) -> Option<Self> {
        let mut raw_entries: Vec<(&'a JsName, &'a LinkItem)> = Vec::with_capacity(reachable.len());
        for name in reachable {
            if let Some(pair) = table.get_key_value(name) {
                raw_entries.push(pair);
            }
        }
        raw_entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        raw_entries.dedup_by(|a, b| a.0 == b.0);
        let n = raw_entries.len();
        if n == 0 || u32::try_from(n).is_err() {
            return None;
        }
        let entries: IndexVec<EntryIdx, (&'a JsName, &'a LinkItem)> = IndexVec::from(raw_entries);

        let mut name_to_idx: HashMap<&'a str, EntryIdx> = HashMap::with_capacity(n);
        let mut is_fn_body: IndexVec<EntryIdx, bool> = IndexVec::with_capacity(n);
        let mut is_diverging: IndexVec<EntryIdx, bool> = IndexVec::with_capacity(n);
        let mut is_non_std_fn_body: IndexVec<EntryIdx, bool> = IndexVec::with_capacity(n);
        let mut op_count: IndexVec<EntryIdx, u16> = IndexVec::with_capacity(n);

        for (idx, &(name, item)) in entries.iter_enumerated() {
            name_to_idx.insert(name.as_str(), idx);
            let fn_body = item.kind == ItemKind::Fn && item.jir.has_body();
            let valid_thin = item.jir.summary().and_then(ItemSummary::thin);
            is_fn_body.push(fn_body);
            is_diverging.push(
                fn_body && valid_thin.is_some_and(|t| t.flags.contains(ThinFlags::IS_DIVERGING)),
            );
            is_non_std_fn_body
                .push(fn_body && !is_core_or_alloc_item(item, &thin_scan.core_and_alloc_ids));
            let ops = valid_thin.map_or(u16::MAX, |t| t.op_count());
            op_count.push(ops);
        }

        let mut sink_slot_of: IndexVec<EntryIdx, Option<usize>> = IndexVec::from_elem(None, n);
        let mut sink_indices: Vec<EntryIdx> = Vec::new();
        for sink_name in &thin_scan.sink_candidates {
            let Some(&idx) = name_to_idx.get(sink_name.as_str()) else {
                continue;
            };
            if is_fn_body[idx] && sink_slot_of[idx].is_none() {
                let slot = sink_indices.len();
                sink_slot_of[idx] = Some(slot);
                sink_indices.push(idx);
            }
        }
        if sink_indices.is_empty() {
            return None;
        }

        let extra_root_set: BTreeSet<&str> = extra_roots.iter().map(String::as_str).collect();
        let mut dist: IndexVec<EntryIdx, Option<u32>> = IndexVec::from_elem(None, n);
        let mut parent: IndexVec<EntryIdx, Option<EntryIdx>> = IndexVec::from_elem(None, n);
        let mut queue: VecDeque<EntryIdx> = VecDeque::new();
        for (idx, &(name, item)) in entries.iter_enumerated() {
            if item.linkage.is_root() || extra_root_set.contains(name.as_str()) {
                dist[idx] = Some(0);
                queue.push_back(idx);
            }
        }
        if queue.is_empty() {
            return None;
        }

        let mut callers_by_sink: Vec<Vec<EntryIdx>> = vec![Vec::new(); sink_indices.len()];
        while let Some(cur) = queue.pop_front() {
            let cur_dist = dist[cur].expect("queued node has distance");
            let cur_is_non_std_fn = is_non_std_fn_body[cur];
            let (_, item) = entries[cur];
            for dep in &item.refs {
                let Some(&dep_idx) = name_to_idx.get(dep.as_str()) else {
                    continue;
                };
                if cur_is_non_std_fn {
                    if let Some(slot) = sink_slot_of[dep_idx] {
                        if cur != dep_idx {
                            callers_by_sink[slot].push(cur);
                        }
                    }
                }
                if dist[dep_idx].is_none() {
                    dist[dep_idx] = Some(cur_dist.saturating_add(1));
                    parent[dep_idx] = Some(cur);
                    queue.push_back(dep_idx);
                }
            }
        }

        Some(Self {
            entries,
            name_to_idx,
            is_fn_body,
            is_diverging,
            op_count,
            dist,
            parent,
            sink_indices,
            callers_by_sink,
        })
    }
}

struct ClosureScratch {
    stamp: IndexVec<EntryIdx, u32>,
    generation: u32,
    queue: VecDeque<EntryIdx>,
}

impl ClosureScratch {
    fn new(n: usize) -> Self {
        Self {
            stamp: IndexVec::from_elem(0, n),
            generation: 0,
            queue: VecDeque::new(),
        }
    }

    fn expand_s2_fn_closure(
        &mut self,
        graph: &DenseReachGraph<'_>,
        table: &BTreeMap<JsName, LinkItem>,
        seed: EntryIdx,
        limit: usize,
    ) -> Option<Vec<EntryIdx>> {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamp.as_mut_slice().fill(0);
            self.generation = 1;
        }
        let gen_id = self.generation;
        self.queue.clear();

        let mut visited = Vec::with_capacity(limit.min(16));
        self.stamp[seed] = gen_id;
        visited.push(seed);
        if visited.len() > limit {
            return None;
        }
        self.queue.push_back(seed);

        while let Some(cur) = self.queue.pop_front() {
            let (_, item) = graph.entries[cur];
            for dep in &item.refs {
                if let Some(&dep_idx) = graph.name_to_idx.get(dep.as_str()) {
                    // Skip diverging callees (`panic*`, `assert_unsafe_precondition`, etc.): a
                    // diverging function has zero `Return` terminators so its exact return-flow
                    // summary is zero, and `probe_fat_str_witness` soundly treats it as closed.
                    if !graph.is_fn_body[dep_idx] || graph.is_diverging[dep_idx] {
                        continue;
                    }
                    if self.stamp[dep_idx] != gen_id {
                        self.stamp[dep_idx] = gen_id;
                        visited.push(dep_idx);
                        if visited.len() > limit {
                            return None;
                        }
                        self.queue.push_back(dep_idx);
                    }
                } else if table
                    .get(dep)
                    .is_some_and(|it| it.kind == ItemKind::Fn && it.jir.has_body())
                {
                    return None;
                }
            }
        }
        Some(visited)
    }
}

type SinkRankKey = (bool, usize, u16, u32, EntryIdx);
type CallerRankKey = (u16, Option<u32>, EntryIdx);

#[derive(Clone, Copy)]
struct RankedSink {
    slot: usize,
    idx: EntryIdx,
    closure_len: Option<usize>,
    op_count: u16,
    dist: u32,
}

impl RankedSink {
    fn rank_key(self) -> SinkRankKey {
        (
            self.closure_len.is_none(),
            self.closure_len.unwrap_or(usize::MAX),
            self.op_count,
            self.dist,
            self.idx,
        )
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum CrateDiversityKey<'a> {
    DefCrate(u64),
    Emitting(&'a str),
}

fn defining_crate_key(item: &LinkItem) -> CrateDiversityKey<'_> {
    match item
        .jir
        .summary()
        .and_then(|s| s.key.item)
        .map(|id| id.definition.crate_id)
    {
        Some(cid) if cid != 0 => CrateDiversityKey::DefCrate(cid),
        _ => CrateDiversityKey::Emitting(item.crate_name.as_str()),
    }
}

fn select_diverse_sinks<P, F>(
    graph: &DenseReachGraph<'_>,
    table: &BTreeMap<JsName, LinkItem>,
    scratch: &mut ClosureScratch,
    part_id_of: &F,
) -> Vec<RankedSink>
where
    P: Ord,
    F: Fn(&LinkItem) -> P,
{
    let mut by_crate: BTreeMap<CrateDiversityKey<'_>, BTreeMap<P, Vec<RankedSink>>> =
        BTreeMap::new();
    for (slot, &sink_idx) in graph.sink_indices.iter().enumerate() {
        let Some(d) = graph.dist[sink_idx] else {
            continue;
        };
        let closure_len = scratch
            .expand_s2_fn_closure(graph, table, sink_idx, MAX_PROBE_CALLEE_CLOSURE)
            .map(|c| c.len());
        let (_, item) = graph.entries[sink_idx];
        let pid = part_id_of(item);
        by_crate
            .entry(defining_crate_key(item))
            .or_default()
            .entry(pid)
            .or_default()
            .push(RankedSink {
                slot,
                idx: sink_idx,
                closure_len,
                op_count: graph.op_count[sink_idx],
                dist: d,
            });
    }

    let mut crate_queues: Vec<(SinkRankKey, CrateDiversityKey<'_>, VecDeque<RankedSink>)> =
        Vec::with_capacity(by_crate.len());
    for (crate_key, part_map) in by_crate {
        let mut part_queues: Vec<(SinkRankKey, VecDeque<RankedSink>)> =
            Vec::with_capacity(part_map.len());
        for mut sinks in part_map.into_values() {
            sinks.sort_unstable_by_key(|s| s.rank_key());
            let best_key = sinks[0].rank_key();
            part_queues.push((best_key, VecDeque::from(sinks)));
        }
        part_queues.sort_unstable_by_key(|(best_key, _)| *best_key);

        let mut merged = VecDeque::new();
        loop {
            let mut any_popped = false;
            for (_, pq) in &mut part_queues {
                if let Some(sink) = pq.pop_front() {
                    merged.push_back(sink);
                    any_popped = true;
                }
            }
            if !any_popped {
                break;
            }
        }
        if let Some(&first) = merged.front() {
            crate_queues.push((first.rank_key(), crate_key, merged));
        }
    }

    // Order crates structurally by their best sink's rank so small-closure sinks are always
    // explored ahead of large-closure crates with zero alphabetical bias.
    crate_queues.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut selected = Vec::with_capacity(MAX_PROBE_CANDIDATES);
    loop {
        let mut any_popped = false;
        for (_, _, cq) in &mut crate_queues {
            if let Some(sink) = cq.pop_front() {
                selected.push(sink);
                any_popped = true;
                if selected.len() >= MAX_PROBE_CANDIDATES {
                    return selected;
                }
            }
        }
        if !any_popped {
            break;
        }
    }
    selected
}

fn rank_diverse_callers<P, F>(
    graph: &DenseReachGraph<'_>,
    raw_callers: &[EntryIdx],
    part_id_of: &F,
) -> Vec<EntryIdx>
where
    P: Ord,
    F: Fn(&LinkItem) -> P,
{
    if raw_callers.is_empty() {
        return Vec::new();
    }
    let caller_key = |c: EntryIdx| -> CallerRankKey { (graph.op_count[c], graph.dist[c], c) };

    let mut by_crate: BTreeMap<CrateDiversityKey<'_>, BTreeMap<P, Vec<EntryIdx>>> = BTreeMap::new();
    for &c in raw_callers {
        let (_, item) = graph.entries[c];
        let pid = part_id_of(item);
        by_crate
            .entry(defining_crate_key(item))
            .or_default()
            .entry(pid)
            .or_default()
            .push(c);
    }

    let mut crate_queues: Vec<(CallerRankKey, CrateDiversityKey<'_>, VecDeque<EntryIdx>)> =
        Vec::with_capacity(by_crate.len());
    for (crate_key, part_map) in by_crate {
        let mut part_queues: Vec<(CallerRankKey, VecDeque<EntryIdx>)> =
            Vec::with_capacity(part_map.len());
        for mut callers in part_map.into_values() {
            callers.sort_unstable_by_key(|&c| caller_key(c));
            let best_key = caller_key(callers[0]);
            part_queues.push((best_key, VecDeque::from(callers)));
        }
        part_queues.sort_unstable_by_key(|(best_key, _)| *best_key);

        let mut merged = VecDeque::new();
        loop {
            let mut any_popped = false;
            for (_, pq) in &mut part_queues {
                if let Some(c) = pq.pop_front() {
                    merged.push_back(c);
                    any_popped = true;
                }
            }
            if !any_popped {
                break;
            }
        }
        if let Some(&first) = merged.front() {
            crate_queues.push((caller_key(first), crate_key, merged));
        }
    }

    crate_queues.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut selected = Vec::with_capacity(MAX_CALLERS_PER_SINK);
    loop {
        let mut any_popped = false;
        for (_, _, cq) in &mut crate_queues {
            if let Some(c) = cq.pop_front() {
                selected.push(c);
                any_popped = true;
                if selected.len() >= MAX_CALLERS_PER_SINK {
                    return selected;
                }
            }
        }
        if !any_popped {
            break;
        }
    }
    selected
}

struct ProbeBudgetState {
    probe_in: IndexVec<EntryIdx, bool>,
    probe_list: Vec<EntryIdx>,
    complete_in: IndexVec<EntryIdx, bool>,
    complete_list: Vec<EntryIdx>,
    count_stamp: IndexVec<EntryIdx, u32>,
    count_gen: u32,
}

impl ProbeBudgetState {
    fn new(n: usize) -> Self {
        Self {
            probe_in: IndexVec::from_elem(false, n),
            probe_list: Vec::new(),
            complete_in: IndexVec::from_elem(false, n),
            complete_list: Vec::new(),
            count_stamp: IndexVec::from_elem(0, n),
            count_gen: 0,
        }
    }

    fn try_commit(
        &mut self,
        probe_add: &[EntryIdx],
        complete_add: &[EntryIdx],
        budget: usize,
    ) -> bool {
        self.count_gen = self.count_gen.wrapping_add(1);
        if self.count_gen == 0 {
            self.count_stamp.as_mut_slice().fill(0);
            self.count_gen = 1;
        }
        let gen_id = self.count_gen;
        let mut marginal = 0usize;
        for &idx in probe_add.iter().chain(complete_add.iter()) {
            if !self.probe_in[idx] && self.count_stamp[idx] != gen_id {
                self.count_stamp[idx] = gen_id;
                marginal += 1;
            }
        }
        if self.probe_list.len() + marginal > budget {
            return false;
        }
        for &idx in probe_add {
            if !self.probe_in[idx] {
                self.probe_in[idx] = true;
                self.probe_list.push(idx);
            }
        }
        for &idx in complete_add {
            if !self.probe_in[idx] {
                self.probe_in[idx] = true;
                self.probe_list.push(idx);
            }
            if !self.complete_in[idx] {
                self.complete_in[idx] = true;
                self.complete_list.push(idx);
            }
        }
        true
    }

    fn force_add_probe(&mut self, idx: EntryIdx) {
        if !self.probe_in[idx] {
            self.probe_in[idx] = true;
            self.probe_list.push(idx);
        }
    }
}

fn root_fn_chain(graph: &DenseReachGraph<'_>, start: EntryIdx) -> Vec<EntryIdx> {
    let mut chain = Vec::new();
    let mut cur = Some(start);
    while let Some(idx) = cur {
        if graph.is_fn_body[idx] {
            chain.push(idx);
        }
        cur = graph.parent[idx];
    }
    chain
}

#[derive(Clone, Copy)]
struct CalleeExpandLimits {
    closure_limit: usize,
    max_callees: usize,
    total_budget: usize,
}

fn expand_small_direct_callees(
    graph: &DenseReachGraph<'_>,
    table: &BTreeMap<JsName, LinkItem>,
    scratch: &mut ClosureScratch,
    budget: &mut ProbeBudgetState,
    fn_idx: EntryIdx,
    limits: CalleeExpandLimits,
) {
    let (_, item) = graph.entries[fn_idx];
    let mut callee_closures: Vec<(usize, u16, EntryIdx, Vec<EntryIdx>)> = Vec::new();
    for dep in &item.refs {
        let Some(&dep_idx) = graph.name_to_idx.get(dep.as_str()) else {
            continue;
        };
        if !graph.is_fn_body[dep_idx] || budget.complete_in[dep_idx] {
            continue;
        }
        if let Some(closure) =
            scratch.expand_s2_fn_closure(graph, table, dep_idx, limits.closure_limit)
        {
            callee_closures.push((closure.len(), graph.op_count[dep_idx], dep_idx, closure));
        }
    }
    callee_closures.sort_unstable_by_key(|&(len, ops, idx, _)| (len, ops, idx));
    let mut added = 0usize;
    for (_, _, _, closure) in callee_closures {
        if added >= limits.max_callees {
            break;
        }
        if budget.try_commit(&[], &closure, limits.total_budget) {
            added += 1;
        }
    }
}

fn plan_stage1_probe_targets<P, F>(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    extra_roots: &[String],
    thin_scan: &Stage1ThinScan,
    part_id_of: &F,
) -> Option<Stage1ProbePlan>
where
    P: Ord,
    F: Fn(&LinkItem) -> P,
{
    let graph = DenseReachGraph::build(table, reachable, extra_roots, thin_scan)?;
    let n = graph.entries.len();
    let mut scratch = ClosureScratch::new(n);

    let selected_sinks = select_diverse_sinks(&graph, table, &mut scratch, part_id_of);
    if selected_sinks.is_empty() {
        return None;
    }
    if crate::env::knob_enabled(crate::env::EnvKnob::StrProvDebug) {
        eprintln!(
            "[probe-debug] total_sinks={} selected={}",
            graph.sink_indices.len(),
            selected_sinks.len()
        );
        for (i, s) in selected_sinks.iter().take(15).enumerate() {
            let (nm, it) = graph.entries[s.idx];
            let callers = graph.callers_by_sink[s.slot].len();
            eprintln!(
                "  sink#{i}: closure={:?} ops={} dist={} callers={} crate={} name={}",
                s.closure_len,
                s.op_count,
                s.dist,
                callers,
                it.crate_name,
                nm.as_str()
            );
        }
    }

    let any_small_sink = selected_sinks.iter().any(|s| s.closure_len.is_some());
    let sink_budget = if any_small_sink {
        MAX_PROBE_SINK_BUDGET
    } else {
        MAX_PROBE_TOTAL_NAMES
    };

    let mut budget = ProbeBudgetState::new(n);
    let mut committed_small_sinks: Vec<(EntryIdx, Vec<EntryIdx>)> = Vec::new();

    // Pass 1: commit diverse sinks, their shortest root paths, and small closures first so
    // caller expansion on early sinks never starves later crates.
    for cand in selected_sinks {
        let chain = root_fn_chain(&graph, cand.idx);
        if cand.closure_len.is_some() {
            let Some(closure) =
                scratch.expand_s2_fn_closure(&graph, table, cand.idx, MAX_PROBE_CALLEE_CLOSURE)
            else {
                continue;
            };
            if budget.try_commit(&chain, &closure, sink_budget) {
                let callers =
                    rank_diverse_callers(&graph, &graph.callers_by_sink[cand.slot], part_id_of);
                if !callers.is_empty() {
                    committed_small_sinks.push((cand.idx, callers));
                }
            }
        } else if budget.try_commit(&chain, &[], sink_budget) {
            expand_small_direct_callees(
                &graph,
                table,
                &mut scratch,
                &mut budget,
                cand.idx,
                CalleeExpandLimits {
                    closure_limit: MAX_PROBE_CALLEE_CLOSURE,
                    max_callees: MAX_SMALL_CALLEES_PER_LARGE_SINK,
                    total_budget: sink_budget,
                },
            );
        }
    }

    // Pass 2: round-robin sample diverse direct non-stdlib callers of committed small-closure
    // sinks, expanding each caller's own small closure or tiny direct callees (`str::as_bytes`,
    // `str::as_ptr`, `String::as_str`, slice helpers). Track committed small-closure 1-hop
    // wrappers so Pass 3 can also sample their 2-hop callers (e.g. trait-method facades around a
    // byte-slice pointer sink).
    let mut small_wrapper_callers: Vec<EntryIdx> = Vec::new();
    for round in 0..MAX_CALLERS_PER_SINK {
        for (_, callers) in &committed_small_sinks {
            let Some(&caller_idx) = callers.get(round) else {
                continue;
            };
            let chain = root_fn_chain(&graph, caller_idx);
            let committed_own = scratch
                .expand_s2_fn_closure(&graph, table, caller_idx, MAX_CALLER_OWN_CLOSURE)
                .is_some_and(|own_closure| {
                    budget.try_commit(&chain, &own_closure, MAX_PROBE_TOTAL_NAMES)
                });
            if committed_own {
                small_wrapper_callers.push(caller_idx);
            } else if budget.try_commit(&chain, &[], MAX_PROBE_TOTAL_NAMES) {
                expand_small_direct_callees(
                    &graph,
                    table,
                    &mut scratch,
                    &mut budget,
                    caller_idx,
                    CalleeExpandLimits {
                        closure_limit: MAX_CALLER_TINY_CALLEE_CLOSURE,
                        max_callees: MAX_TINY_CALLEES_PER_CALLER,
                        total_budget: MAX_PROBE_TOTAL_NAMES,
                    },
                );
            }
        }
    }

    // Pass 3: 2-hop caller expansion for tiny complete-closure wrappers around byte-slice sinks.
    if !small_wrapper_callers.is_empty() && budget.probe_list.len() < MAX_PROBE_TOTAL_NAMES {
        small_wrapper_callers.sort_unstable();
        small_wrapper_callers.dedup();
        let mut wrapper_slot_of: IndexVec<EntryIdx, Option<usize>> = IndexVec::from_elem(None, n);
        for (slot, &w_idx) in small_wrapper_callers.iter().enumerate() {
            wrapper_slot_of[w_idx] = Some(slot);
        }
        let mut callers_by_wrapper: Vec<Vec<EntryIdx>> =
            vec![Vec::new(); small_wrapper_callers.len()];
        for (idx, &(_, item)) in graph.entries.iter_enumerated() {
            if graph.dist[idx].is_none()
                || !graph.is_fn_body[idx]
                || is_core_or_alloc_item(item, &thin_scan.core_and_alloc_ids)
            {
                continue;
            }
            for dep in &item.refs {
                let Some(&dep_idx) = graph.name_to_idx.get(dep.as_str()) else {
                    continue;
                };
                if let Some(slot) = wrapper_slot_of[dep_idx] {
                    if idx != dep_idx {
                        callers_by_wrapper[slot].push(idx);
                    }
                }
            }
        }
        let ranked_hop2: Vec<Vec<EntryIdx>> = callers_by_wrapper
            .into_iter()
            .map(|raw| rank_diverse_callers(&graph, &raw, part_id_of))
            .filter(|v| !v.is_empty())
            .collect();
        for round in 0..3 {
            for callers in &ranked_hop2 {
                let Some(&caller_idx) = callers.get(round) else {
                    continue;
                };
                if budget.probe_in[caller_idx] {
                    continue;
                }
                let chain = root_fn_chain(&graph, caller_idx);
                let committed_own = scratch
                    .expand_s2_fn_closure(&graph, table, caller_idx, MAX_CALLER_OWN_CLOSURE)
                    .is_some_and(|own_closure| {
                        budget.try_commit(&chain, &own_closure, MAX_PROBE_TOTAL_NAMES)
                    });
                if !committed_own && budget.try_commit(&chain, &[], MAX_PROBE_TOTAL_NAMES) {
                    expand_small_direct_callees(
                        &graph,
                        table,
                        &mut scratch,
                        &mut budget,
                        caller_idx,
                        CalleeExpandLimits {
                            closure_limit: MAX_CALLER_TINY_CALLEE_CLOSURE,
                            max_callees: MAX_TINY_CALLEES_PER_CALLER,
                            total_budget: MAX_PROBE_TOTAL_NAMES,
                        },
                    );
                }
            }
        }
    }

    if thin_scan.any_type_id() {
        let mut anchors: Vec<(u16, EntryIdx)> = graph
            .entries
            .indices()
            .filter_map(|idx| {
                if !graph.is_fn_body[idx] {
                    return None;
                }
                let (_, item) = graph.entries[idx];
                let thin = item.jir.summary()?.thin()?;
                thin.flags
                    .contains(ThinFlags::HAS_TYPE_ID)
                    .then_some((thin.op_count(), idx))
            })
            .collect();
        anchors.sort_unstable();
        for (_, anchor) in anchors.into_iter().take(MAX_PROBE_TYPE_ID_ANCHORS) {
            budget.force_add_probe(anchor);
        }
    }

    let mut probe_set: BTreeSet<JsName> = budget
        .probe_list
        .iter()
        .map(|&idx| graph.entries[idx].0.clone())
        .collect();
    let complete_candidates: BTreeSet<JsName> = budget
        .complete_list
        .iter()
        .map(|&idx| graph.entries[idx].0.clone())
        .collect();

    if thin_scan.any_type_id() {
        let seeds_vec: Vec<JsName> = probe_set.iter().cloned().collect();
        probe_set.extend(collect_zero_arg_callees(table, &seeds_vec));
    }

    if probe_set.is_empty() || probe_set.len() > HARD_PROBE_CAP {
        return None;
    }

    Some(Stage1ProbePlan {
        probe_names: probe_set.into_iter().collect(),
        complete_candidates,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Mutex;

    use mires_object::item::{
        AllocatorProvider, ItemKind, ItemMap, LinkJir, Linkage, OptimizationInfo,
    };
    use mires_object::jir::hash::Hash128;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId};
    use mires_object::jir::summary::{
        ItemClass, ItemSummary, ThinFlags, ThinFnSummary, ThinSummary, ThinSummaryKind,
    };

    use crate::diag::Sink;
    use crate::item::{JsName, LinkItem};
    use crate::opts::Opts;

    use super::{plan_stage1_probe_targets, run_stage1_fat_str_probe, MAX_PROBE_TYPE_ID_ANCHORS};
    use crate::link::partition::{
        partition_id_for, BaselineLowerer, ItemMetaFacts, MissBatchInput, MissBatchOutput,
        Stage1FullAnalysis, Stage1ProbeInput, Stage1ThinFlags, Stage1ThinScan,
    };

    const CORE_CRATE_ID: u64 = 1;

    struct FnSpec<'a> {
        name: &'a str,
        crate_name: &'a str,
        crate_id: u64,
        local_hash: u64,
        debug_path: &'a str,
        refs: &'a [&'a str],
        flags: ThinFlags,
        op_count: u16,
        params: u16,
        linkage: Linkage,
    }

    fn mk_fn(spec: FnSpec<'_>) -> LinkItem {
        let js_name = JsName::new(spec.name.to_owned());
        let h = Hash128::of(spec.name.as_bytes());
        let thin = ThinSummary::new(
            spec.flags,
            32,
            ThinSummaryKind::Function(ThinFnSummary {
                inline_hint: InlineHint::None,
                block_count: 1,
                op_count: spec.op_count,
                param_count: spec.params as u8,
                call_edges: Vec::new(),
                dyn_disqualified_traits: Vec::new(),
                enum_escape_types: Vec::new(),
                drop_glue_ty: None,
            }),
        );
        let summary = ItemSummary::synthetic_available(
            js_name.clone(),
            Some(ItemId {
                definition: DefinitionId {
                    crate_id: spec.crate_id,
                    local_hash: spec.local_hash,
                },
                instantiation: u128::from(spec.local_hash),
            }),
        )
        .with_hashes(h, h)
        .with_abi(Some(AbiSignature {
            parameters: spec.params,
            ..AbiSignature::default()
        }))
        .with_class(ItemClass::SCALAR_LEAF)
        .with_thin(Some(thin));
        LinkItem {
            name: js_name,
            kind: ItemKind::Fn,
            js: String::new(),
            refs: spec
                .refs
                .iter()
                .map(|r| JsName::new((*r).to_owned()))
                .collect(),
            zombies: Vec::new(),
            linkage: spec.linkage,
            debug_path: spec.debug_path.to_owned(),
            crate_name: spec.crate_name.to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: LinkJir::from_summary(summary),
        }
    }

    fn make_thin_scan(
        sink_names: &[&str],
        any_type_id: bool,
        total_type_id_fns: usize,
    ) -> Stage1ThinScan {
        let mut flags = Stage1ThinFlags::EMPTY;
        flags.set(Stage1ThinFlags::ALL_VALID_THIN, true);
        flags.set(Stage1ThinFlags::ALL_HAVE_ABI, true);
        flags.set(
            Stage1ThinFlags::ANY_NON_STD_STR_PROV_SINK,
            !sink_names.is_empty(),
        );
        flags.set(Stage1ThinFlags::ANY_TYPE_ID, any_type_id);
        Stage1ThinScan {
            core_and_alloc_ids: [CORE_CRATE_ID].into_iter().collect(),
            flags,
            total_type_id_fns,
            sink_candidates: sink_names
                .iter()
                .map(|s| JsName::new((*s).to_owned()))
                .collect(),
        }
    }

    #[test]
    fn dense_bfs_reaches_deep_crate_sinks_past_shallow_decoy_saturation() {
        let mut table = BTreeMap::new();
        let mut main_refs: Vec<String> = Vec::new();
        let mut sink_names: Vec<String> = Vec::new();

        // 60 shallow decoy sinks at distance 1 (exceeding the legacy 48-sink BFS cutoff).
        for i in 0..60u64 {
            let name = format!("decoy_{i}");
            let path = format!("decoy_crate::m{i}::sink");
            table.insert(
                JsName::new(name.clone()),
                mk_fn(FnSpec {
                    name: &name,
                    crate_name: "decoy_crate",
                    crate_id: 20,
                    local_hash: 100 + i,
                    debug_path: &path,
                    refs: &[],
                    flags: ThinFlags::HAS_STR_PROV_SINK,
                    op_count: 10,
                    params: 1,
                    linkage: Linkage::internal(),
                }),
            );
            main_refs.push(name.clone());
            sink_names.push(name);
        }

        // Deep chain (depth 9) leading to a genuine sink in another crate.
        main_refs.push("hop_0".to_owned());
        for d in 0..8u64 {
            let name = format!("hop_{d}");
            let next = if d == 7 {
                "deep_str_sink".to_owned()
            } else {
                format!("hop_{}", d + 1)
            };
            let refs = [next.as_str()];
            table.insert(
                JsName::new(name.clone()),
                mk_fn(FnSpec {
                    name: &name,
                    crate_name: "parser_crate",
                    crate_id: 30,
                    local_hash: 200 + d,
                    debug_path: &format!("parser_crate::chain::{name}"),
                    refs: &refs,
                    flags: ThinFlags::EMPTY,
                    op_count: 5,
                    params: 1,
                    linkage: Linkage::internal(),
                }),
            );
        }
        table.insert(
            JsName::new("deep_str_sink".to_owned()),
            mk_fn(FnSpec {
                name: "deep_str_sink",
                crate_name: "parser_crate",
                crate_id: 30,
                local_hash: 299,
                debug_path: "parser_crate::span::deep_str_sink",
                refs: &[],
                flags: ThinFlags::HAS_STR_PROV_SINK,
                op_count: 8,
                params: 2,
                linkage: Linkage::internal(),
            }),
        );
        sink_names.push("deep_str_sink".to_owned());

        let main_ref_strs: Vec<&str> = main_refs.iter().map(String::as_str).collect();
        table.insert(
            JsName::new("main".to_owned()),
            mk_fn(FnSpec {
                name: "main",
                crate_name: "app",
                crate_id: 10,
                local_hash: 1,
                debug_path: "app::main",
                refs: &main_ref_strs,
                flags: ThinFlags::EMPTY,
                op_count: 4,
                params: 0,
                linkage: Linkage::exported("main".into()),
            }),
        );

        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let sink_ref_strs: Vec<&str> = sink_names.iter().map(String::as_str).collect();
        let thin_scan = make_thin_scan(&sink_ref_strs, false, 0);

        let plan =
            plan_stage1_probe_targets(&table, &reachable, &[], &thin_scan, &partition_id_for)
                .expect("probe plan must succeed");
        let probe_set: BTreeSet<&str> = plan.probe_names.iter().map(JsName::as_str).collect();
        assert!(
            probe_set.contains("deep_str_sink"),
            "deep crate sink must not be starved by 60 shallow decoys"
        );
        assert!(
            plan.complete_candidates
                .contains(&JsName::new("deep_str_sink".to_owned())),
            "small-closure deep sink must enter complete_candidates"
        );
        for d in 0..8 {
            let hop = format!("hop_{d}");
            assert!(
                probe_set.contains(hop.as_str()),
                "full shortest root path node `{hop}` must be in probe_names"
            );
        }
    }

    #[test]
    fn round_robin_multi_crate_selection_prevents_noisy_crate_monopoly() {
        let mut table = BTreeMap::new();
        let mut main_refs: Vec<String> = Vec::new();
        let mut sink_names: Vec<String> = Vec::new();

        // 3 noisy crates with 25 tiny sinks each (75 sinks total > MAX_PROBE_CANDIDATES).
        for (c_idx, crate_name) in ["noisy_a", "noisy_b", "noisy_c"].iter().enumerate() {
            for i in 0..25u64 {
                let name = format!("{crate_name}_sink_{i}");
                table.insert(
                    JsName::new(name.clone()),
                    mk_fn(FnSpec {
                        name: &name,
                        crate_name,
                        crate_id: 100 + c_idx as u64,
                        local_hash: i + 1,
                        debug_path: &format!("{crate_name}::m{i}::sink"),
                        refs: &[],
                        flags: ThinFlags::HAS_STR_PROV_SINK,
                        op_count: 4,
                        params: 1,
                        linkage: Linkage::internal(),
                    }),
                );
                main_refs.push(name.clone());
                sink_names.push(name);
            }
        }

        // 10 distinct user crates each with 1 deeper sink (even with names sorting after `noisy_*`).
        for u in 0..10u64 {
            let crate_name = format!("z_crate_{u}");
            let hop_name = format!("z_hop_{u}");
            let sink_name = format!("z_sink_{u}");
            let hop_refs = [sink_name.as_str()];
            table.insert(
                JsName::new(hop_name.clone()),
                mk_fn(FnSpec {
                    name: &hop_name,
                    crate_name: &crate_name,
                    crate_id: 200 + u,
                    local_hash: 1,
                    debug_path: &format!("{crate_name}::entry::{hop_name}"),
                    refs: &hop_refs,
                    flags: ThinFlags::EMPTY,
                    op_count: 5,
                    params: 1,
                    linkage: Linkage::internal(),
                }),
            );
            table.insert(
                JsName::new(sink_name.clone()),
                mk_fn(FnSpec {
                    name: &sink_name,
                    crate_name: &crate_name,
                    crate_id: 200 + u,
                    local_hash: 2,
                    debug_path: &format!("{crate_name}::core::{sink_name}"),
                    refs: &[],
                    flags: ThinFlags::HAS_STR_PROV_SINK,
                    op_count: 6,
                    params: 2,
                    linkage: Linkage::internal(),
                }),
            );
            main_refs.push(hop_name);
            sink_names.push(sink_name);
        }

        let main_ref_strs: Vec<&str> = main_refs.iter().map(String::as_str).collect();
        table.insert(
            JsName::new("main".to_owned()),
            mk_fn(FnSpec {
                name: "main",
                crate_name: "app",
                crate_id: 10,
                local_hash: 1,
                debug_path: "app::main",
                refs: &main_ref_strs,
                flags: ThinFlags::EMPTY,
                op_count: 4,
                params: 0,
                linkage: Linkage::exported("main".into()),
            }),
        );

        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let sink_ref_strs: Vec<&str> = sink_names.iter().map(String::as_str).collect();
        let thin_scan = make_thin_scan(&sink_ref_strs, false, 0);

        let plan =
            plan_stage1_probe_targets(&table, &reachable, &[], &thin_scan, &partition_id_for)
                .expect("probe plan must succeed");
        let probe_set: BTreeSet<&str> = plan.probe_names.iter().map(JsName::as_str).collect();
        for u in 0..10 {
            let sink = format!("z_sink_{u}");
            assert!(
                probe_set.contains(sink.as_str()),
                "round-robin diversity must select `{sink}` from distinct crate z_crate_{u}"
            );
        }
    }

    #[test]
    fn caller_expansion_includes_non_std_callers_and_tiny_helpers() {
        let mut table = BTreeMap::new();

        // Build a 30-fn bloat chain so `str_caller`'s own closure exceeds `MAX_CALLER_OWN_CLOSURE`
        // and exercises tiny-callee expansion (`core_as_bytes`).
        for i in 0..30u64 {
            let name = format!("bloat_{i}");
            let next = (i + 1 < 30).then(|| format!("bloat_{}", i + 1));
            let refs: Vec<&str> = next.iter().map(String::as_str).collect();
            table.insert(
                JsName::new(name.clone()),
                mk_fn(FnSpec {
                    name: &name,
                    crate_name: "lexer",
                    crate_id: 40,
                    local_hash: 300 + i,
                    debug_path: &format!("lexer::bloat::{name}"),
                    refs: &refs,
                    flags: ThinFlags::EMPTY,
                    op_count: 10,
                    params: 1,
                    linkage: Linkage::internal(),
                }),
            );
        }

        table.insert(
            JsName::new("core_as_bytes".to_owned()),
            mk_fn(FnSpec {
                name: "core_as_bytes",
                crate_name: "core",
                crate_id: CORE_CRATE_ID,
                local_hash: 1,
                debug_path: "core::str::<impl str>::as_bytes",
                refs: &[],
                flags: ThinFlags::EMPTY,
                op_count: 2,
                params: 1,
                linkage: Linkage::internal(),
            }),
        );
        table.insert(
            JsName::new("u8_sink".to_owned()),
            mk_fn(FnSpec {
                name: "u8_sink",
                crate_name: "bytes_util",
                crate_id: 50,
                local_hash: 1,
                debug_path: "bytes_util::offset::u8_sink",
                refs: &[],
                flags: ThinFlags::HAS_STR_PROV_SINK,
                op_count: 6,
                params: 2,
                linkage: Linkage::internal(),
            }),
        );
        // BFS parent of `u8_sink` (passes Vec<u8>).
        table.insert(
            JsName::new("vec_caller".to_owned()),
            mk_fn(FnSpec {
                name: "vec_caller",
                crate_name: "bytes_util",
                crate_id: 50,
                local_hash: 2,
                debug_path: "bytes_util::vec::vec_caller",
                refs: &["u8_sink"],
                flags: ThinFlags::EMPTY,
                op_count: 12,
                params: 1,
                linkage: Linkage::internal(),
            }),
        );
        // Stdlib caller of `u8_sink` (at deeper distance than `vec_caller`) must NOT be sampled
        // as a non-stdlib caller.
        table.insert(
            JsName::new("core_entry".to_owned()),
            mk_fn(FnSpec {
                name: "core_entry",
                crate_name: "core",
                crate_id: CORE_CRATE_ID,
                local_hash: 3,
                debug_path: "core::internal::core_entry",
                refs: &["core_caller"],
                flags: ThinFlags::EMPTY,
                op_count: 1,
                params: 1,
                linkage: Linkage::internal(),
            }),
        );
        table.insert(
            JsName::new("core_caller".to_owned()),
            mk_fn(FnSpec {
                name: "core_caller",
                crate_name: "core",
                crate_id: CORE_CRATE_ID,
                local_hash: 2,
                debug_path: "core::internal::core_caller",
                refs: &["u8_sink"],
                flags: ThinFlags::EMPTY,
                op_count: 1,
                params: 1,
                linkage: Linkage::internal(),
            }),
        );
        // Second non-stdlib caller of `u8_sink` (at deeper BFS distance via `mid_dispatch`),
        // converting `&str -> &[u8]` via `core_as_bytes`.
        table.insert(
            JsName::new("mid_dispatch".to_owned()),
            mk_fn(FnSpec {
                name: "mid_dispatch",
                crate_name: "lexer",
                crate_id: 40,
                local_hash: 10,
                debug_path: "lexer::dispatch::mid_dispatch",
                refs: &["str_caller"],
                flags: ThinFlags::EMPTY,
                op_count: 8,
                params: 1,
                linkage: Linkage::internal(),
            }),
        );
        table.insert(
            JsName::new("str_caller".to_owned()),
            mk_fn(FnSpec {
                name: "str_caller",
                crate_name: "lexer",
                crate_id: 40,
                local_hash: 11,
                debug_path: "lexer::tok::str_caller",
                refs: &["u8_sink", "core_as_bytes", "bloat_0"],
                flags: ThinFlags::EMPTY,
                op_count: 15,
                params: 1,
                linkage: Linkage::internal(),
            }),
        );
        table.insert(
            JsName::new("main".to_owned()),
            mk_fn(FnSpec {
                name: "main",
                crate_name: "app",
                crate_id: 10,
                local_hash: 1,
                debug_path: "app::main",
                refs: &["vec_caller", "core_entry", "mid_dispatch"],
                flags: ThinFlags::EMPTY,
                op_count: 4,
                params: 0,
                linkage: Linkage::exported("main".into()),
            }),
        );

        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let thin_scan = make_thin_scan(&["u8_sink"], false, 0);

        let plan =
            plan_stage1_probe_targets(&table, &reachable, &[], &thin_scan, &partition_id_for)
                .expect("probe plan must succeed");
        let probe_set: BTreeSet<&str> = plan.probe_names.iter().map(JsName::as_str).collect();
        assert!(probe_set.contains("u8_sink"));
        assert!(probe_set.contains("str_caller"));
        assert!(probe_set.contains("mid_dispatch"));
        assert!(probe_set.contains("core_as_bytes"));
        assert!(
            plan.complete_candidates
                .contains(&JsName::new("core_as_bytes".to_owned())),
            "tiny callee `core_as_bytes` of sampled caller must enter complete_candidates"
        );
        assert!(
            !probe_set.contains("core_caller"),
            "stdlib callers must not be sampled as non-stdlib callers"
        );
        assert!(
            !probe_set.contains("bloat_0"),
            "large 30-fn bloat callee must not enter probe_names"
        );
    }

    struct RecordingProbeLowerer {
        captured: Mutex<Option<(usize, usize, BTreeSet<JsName>)>>,
    }

    impl BaselineLowerer for RecordingProbeLowerer {
        fn analyze_stage1_full(
            &self,
            _table: &BTreeMap<JsName, LinkItem>,
            _live: &BTreeSet<JsName>,
            _offered_names: &[JsName],
            _opts: &Opts,
        ) -> Stage1FullAnalysis {
            unreachable!("unit test invokes probe path only")
        }

        fn probe_stage1_fat_str(
            &self,
            input: Stage1ProbeInput<'_>,
        ) -> Option<Vec<BTreeSet<JsName>>> {
            let names: BTreeSet<JsName> = input.probe_names.iter().cloned().collect();
            *self.captured.lock().expect("lock poisoned") = Some((
                input.probe_thin_type_id_fns,
                input.total_thin_type_id_fns,
                names,
            ));
            Some(vec![[JsName::new("sink_fn".to_owned())]
                .into_iter()
                .collect()])
        }

        fn probe_item_meta_facts(
            &self,
            _table: &BTreeMap<JsName, LinkItem>,
            _names: &[JsName],
            _opts: &Opts,
        ) -> BTreeMap<JsName, Option<ItemMetaFacts>> {
            BTreeMap::new()
        }

        fn lower_miss_batch(&self, _input: MissBatchInput<'_>) -> MissBatchOutput {
            unreachable!("unit test invokes probe path only")
        }
    }

    #[test]
    fn type_id_anchors_and_zero_arg_callees_are_included_for_runner() {
        let mut table = BTreeMap::new();
        let mut tid_hub_refs = Vec::new();

        table.insert(
            JsName::new("sink_fn".to_owned()),
            mk_fn(FnSpec {
                name: "sink_fn",
                crate_name: "app",
                crate_id: 10,
                local_hash: 2,
                debug_path: "app::sink_fn",
                refs: &[],
                flags: ThinFlags::HAS_STR_PROV_SINK,
                op_count: 5,
                params: 1,
                linkage: Linkage::internal(),
            }),
        );
        table.insert(
            JsName::new("sink_caller".to_owned()),
            mk_fn(FnSpec {
                name: "sink_caller",
                crate_name: "app",
                crate_id: 10,
                local_hash: 3,
                debug_path: "app::sink_caller",
                refs: &["sink_fn"],
                flags: ThinFlags::EMPTY,
                op_count: 6,
                params: 1,
                linkage: Linkage::internal(),
            }),
        );
        table.insert(
            JsName::new("zero_arg_tid_leaf".to_owned()),
            mk_fn(FnSpec {
                name: "zero_arg_tid_leaf",
                crate_name: "core",
                crate_id: CORE_CRATE_ID,
                local_hash: 50,
                debug_path: "core::any::type_id_of",
                refs: &[],
                flags: ThinFlags::HAS_TYPE_ID,
                op_count: 100,
                params: 0,
                linkage: Linkage::internal(),
            }),
        );

        let total_tid_fns = MAX_PROBE_TYPE_ID_ANCHORS + 5;
        for i in 0..(total_tid_fns - 1) {
            let name = format!("tid_fn_{i}");
            let refs: &[&str] = if i == 0 { &["zero_arg_tid_leaf"] } else { &[] };
            table.insert(
                JsName::new(name.clone()),
                mk_fn(FnSpec {
                    name: &name,
                    crate_name: "app",
                    crate_id: 10,
                    local_hash: 100 + i as u64,
                    debug_path: &format!("app::tid::{name}"),
                    refs,
                    flags: ThinFlags::HAS_TYPE_ID,
                    op_count: (i as u16) + 1,
                    params: 1,
                    linkage: Linkage::internal(),
                }),
            );
            tid_hub_refs.push(name);
        }

        let tid_hub_ref_strs: Vec<&str> = tid_hub_refs.iter().map(String::as_str).collect();
        table.insert(
            JsName::new("tid_hub".to_owned()),
            mk_fn(FnSpec {
                name: "tid_hub",
                crate_name: "app",
                crate_id: 10,
                local_hash: 4,
                debug_path: "app::tid_hub",
                refs: &tid_hub_ref_strs,
                flags: ThinFlags::EMPTY,
                op_count: 30,
                params: 1,
                linkage: Linkage::internal(),
            }),
        );

        table.insert(
            JsName::new("main".to_owned()),
            mk_fn(FnSpec {
                name: "main",
                crate_name: "app",
                crate_id: 10,
                local_hash: 1,
                debug_path: "app::main",
                refs: &["sink_caller", "tid_hub"],
                flags: ThinFlags::EMPTY,
                op_count: 4,
                params: 0,
                linkage: Linkage::exported("main".into()),
            }),
        );

        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let thin_scan = make_thin_scan(&["sink_fn"], true, total_tid_fns);
        let dcx = Sink::new();
        let opts = Opts::default();
        let runner = RecordingProbeLowerer {
            captured: Mutex::new(None),
        };

        let result = run_stage1_fat_str_probe(
            &dcx,
            &mut table,
            &reachable,
            &opts,
            &thin_scan,
            &runner,
            partition_id_for,
        );
        assert!(result.is_some());

        let (probe_tid_count, seen_total, probe_names) = runner
            .captured
            .lock()
            .expect("lock poisoned")
            .clone()
            .expect("runner must have been invoked");
        assert_eq!(seen_total, total_tid_fns);
        assert_eq!(
            probe_tid_count,
            MAX_PROBE_TYPE_ID_ANCHORS + 1,
            "16 smallest anchors + pulled-in 0-arg TypeId leaf must all be counted"
        );
        assert!(probe_names.contains(&JsName::new("zero_arg_tid_leaf".to_owned())));
        assert!(probe_names.contains(&JsName::new("tid_fn_0".to_owned())));
        assert!(probe_names.contains(&JsName::new("tid_fn_15".to_owned())));
    }
}
