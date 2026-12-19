//! Phase O: interprocedural summaries, cost-guided inlining, devirtualization,
//! projection cleanup, invoke pruning, and summary-driven pure-call DCE.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::analysis::callgraph::{self, Callgraph};
use crate::analysis::effects::{self, Summaries};
use crate::analysis::type_escape::InternsKey;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::origin::OriginTable;
use crate::jir::repr::{Func, OpKind, PassResult, PreAbi, RAssertMessage, RTerm, VerifiedFunc};
use crate::jir::summary::ItemSummary;
use crate::jir::Interns;
use crate::opt::inline::{InlineConfig, Metadata};
use crate::opt::pass_config::{JirPass, PassConfig};
use crate::plan::ir_cost::estimate_inline_cost;

use super::driver::{Ctx, TableUndoLog};
use super::report::OGroup;

pub(super) fn merge_o_stats(dst: &mut OGroup, src: OGroup) {
    dst.inline.applied += src.inline.applied;
    dst.inline.cross_object_applied += src.inline.cross_object_applied;
    dst.inline.declined_budget += src.inline.declined_budget;
    for (reason, count) in src.inline.declined {
        *dst.inline.declined.entry(reason).or_default() += count;
    }
    dst.inline.bytes_before += src.inline.bytes_before;
    dst.inline.bytes_after += src.inline.bytes_after;
    dst.inline.items.extend(src.inline.items);
    dst.devirt.applied += src.devirt.applied;
    dst.devirt.items.extend(src.devirt.items);
    dst.dce_items.extend(src.dce_items);
    dst.witnesses_recorded += src.witnesses_recorded;
    dst.witnesses_failed += src.witnesses_failed;
}

/// Persistent measurement cache carried from pre-repr `o_group` into post-repr `o_group_with_mode`
/// so unchanged functions are not re-measured when only a handful of items changed in between.
pub(super) struct OGroupCache {
    round_state: InlineRoundState,
    summaries: Summaries,
    range_asserts: u64,
    range_comparisons: u64,
}

impl OGroupCache {
    pub(super) fn mark_dirty(&mut self, names: impl IntoIterator<Item = JsName>) {
        self.round_state.dirty_items.extend(names);
    }

    pub(super) fn into_effects_and_range(self) -> (Summaries, u64, u64) {
        (self.summaries, self.range_asserts, self.range_comparisons)
    }
}

/// Phase O: the interprocedural group over the whole `funcs` map.
///
/// Summaries first ([`crate::analysis::effects`]), then the inliner and the devirtualizer, then
/// `summary_check::enforce` demotes what the rewrites staled, then one dce run per func with the
/// pure-call oracle the surviving summaries answer. Every rewrite is verified and witness-checked;
/// a failure reverts that item's rewrite and the link goes on. `MIRES_JIR_PASSES` selects the
/// group's members exactly as it does the per-item passes.
pub(super) fn o_group(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ctx: &Ctx<'_>,
    live: &BTreeSet<JsName>,
    undo: Option<&mut TableUndoLog>,
) -> (OGroup, Option<OGroupCache>) {
    let mut cache = None;
    let empty_extra = BTreeSet::new();
    let group = o_group_with_cache(
        table,
        funcs,
        ctx,
        live,
        false,
        &empty_extra,
        &mut cache,
        undo,
    );
    (group, cache)
}

/// Pass toggles and immutable configuration shared across one Phase O execution.
struct OGroupCx<'a> {
    ctx: &'a Ctx<'a>,
    live: &'a BTreeSet<JsName>,
    allow_std_post_repr: bool,
    run_inline: bool,
    run_devirt: bool,
    run_dce: bool,
}

/// Cardinality of distinct live non-self referrers to one target item.
#[derive(Clone, Debug, Eq, PartialEq)]
enum ReferrerCount {
    /// Exactly one distinct live caller/item references the target.
    Single(JsName),
    /// Two or more distinct live items reference the target.
    Multiple,
}

impl ReferrerCount {
    fn record(map: &mut BTreeMap<JsName, Self>, target: JsName, referrer: &JsName) {
        map.entry(target)
            .and_modify(|entry| *entry = Self::Multiple)
            .or_insert_with(|| Self::Single(referrer.clone()));
    }

    fn sole_caller(&self) -> Option<&JsName> {
        match self {
            Self::Single(caller) => Some(caller),
            Self::Multiple => None,
        }
    }
}

/// Snapshot of round-0 inlining inputs used to restrict round-1 evaluation strictly to callers
/// whose body, callees, recursion status, or sole-referrer status changed.
struct InlineRoundSnapshot {
    referrers: BTreeMap<JsName, ReferrerCount>,
    recursive: BTreeSet<JsName>,
    recheck_callers: BTreeSet<JsName>,
    post_dirty: BTreeSet<JsName>,
    hit_program_budget: bool,
}

fn recursive_nodes(graph: &Callgraph) -> BTreeSet<JsName> {
    let mut out = BTreeSet::new();
    for scc in &graph.sccs {
        if scc.len() > 1 {
            out.extend(scc.iter().cloned());
        }
    }
    for (caller, callees) in &graph.callees {
        if callees.contains(caller) {
            out.insert(caller.clone());
        }
    }
    out
}

fn compute_round_eligible(
    prev: &InlineRoundSnapshot,
    referrers: &BTreeMap<JsName, ReferrerCount>,
    cur_recursive: &BTreeSet<JsName>,
    graph: &Callgraph,
) -> BTreeSet<JsName> {
    // Round 0 already visited the call graph bottom-up (callees before callers), so callers of
    // functions modified only during Round-0 inlining already observed the updated callee bodies.
    // Round 1 therefore only needs to revisit:
    // 1. callers that inlined a non-leaf callee or shrank (`prev.recheck_callers`),
    // 2. items modified by post-inline invoke pruning / devirt / projection (`prev.post_dirty`)
    //    and their direct callers,
    // 3. items whose recursion status changed and their direct callers, and
    // 4. callers whose callees gained or lost sole-referrer status.
    let mut eligible = prev.recheck_callers.clone();
    eligible.extend(prev.post_dirty.iter().cloned());
    let mut changed_callees = prev.post_dirty.clone();
    for name in prev.recursive.symmetric_difference(cur_recursive) {
        eligible.insert(name.clone());
        changed_callees.insert(name.clone());
    }
    for (caller, callees) in &graph.callees {
        if callees.iter().any(|c| changed_callees.contains(c)) {
            eligible.insert(caller.clone());
        }
    }
    for (callee, cur) in referrers {
        if let Some(caller) = cur.sole_caller() {
            if prev.referrers.get(callee) != Some(cur) {
                eligible.insert(caller.clone());
            }
        }
    }
    for (callee, old) in &prev.referrers {
        if let Some(caller) = old.sole_caller() {
            if referrers.get(callee) != Some(old) {
                eligible.insert(caller.clone());
            }
        }
    }
    eligible
}

/// Owned cross-object origin/summary payload edits produced for one caller by an inlining round.
enum MetadataPayload {
    Origins(OriginTable),
    Summary(ItemSummary),
    Both {
        origins: OriginTable,
        summary: ItemSummary,
    },
}

/// Owned cross-object origin/summary metadata edit for one caller item.
struct MetadataUpdate {
    name: JsName,
    payload: MetadataPayload,
}

/// Which items require re-measurement before the next inlining round.
enum DirtySet {
    /// Every item must be measured (initial state or after a global analysis change).
    All,
    /// Only the listed items have stale measurements.
    Items(BTreeSet<JsName>),
}

impl DirtySet {
    fn clear(&mut self) {
        *self = Self::Items(BTreeSet::new());
    }

    fn contains(&self, name: &JsName) -> bool {
        match self {
            Self::All => true,
            Self::Items(items) => items.contains(name),
        }
    }

    fn extend(&mut self, names: impl IntoIterator<Item = JsName>) {
        if let Self::Items(items) = self {
            items.extend(names);
        }
    }
}

/// Cached per-item measurements and rename map carried across O-group inlining rounds.
struct InlineRoundState {
    inline_renames: BTreeMap<String, String>,
    cached_sizes: BTreeMap<JsName, u64>,
    cached_refs: BTreeMap<JsName, BTreeSet<JsName>>,
    dirty_items: DirtySet,
}

impl InlineRoundState {
    fn new(
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        opts: &crate::opts::Opts,
    ) -> Self {
        let inline_renames = if !opts.minify.renames_items() {
            BTreeMap::new()
        } else {
            // Use the same reserved/public-name policy as final emission. One deterministic name map
            // is shared by every sizing estimate in this group, so symbol length cannot masquerade
            // as a body win.
            let items: Vec<_> = live.iter().filter_map(|name| table.get(name)).collect();
            let mut program = String::new();
            for item in &items {
                program.push_str(&item.js);
            }
            crate::minify::item_renames(&program, &items)
        };
        Self {
            inline_renames,
            cached_sizes: BTreeMap::new(),
            cached_refs: BTreeMap::new(),
            dirty_items: DirtySet::All,
        }
    }

    fn mark_dirty(&mut self, names: impl IntoIterator<Item = JsName>) {
        self.dirty_items.extend(names);
    }

    /// Re-measures dirty (or all initial) functions, updating `cached_sizes`/`cached_refs`, and
    /// returns the total measured program byte budget denominator.
    fn measure_dirty(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        ctx: &Ctx<'_>,
    ) -> u64 {
        let mut work: Vec<(&JsName, &VerifiedFunc<PreAbi>)> = Vec::new();
        for (name, func) in funcs {
            if !self.dirty_items.contains(name) {
                continue;
            }
            match func {
                Ok(func) => work.push((name, func)),
                Err(_) => {
                    self.cached_sizes.remove(name);
                    self.cached_refs.remove(name);
                }
            }
        }
        // Measure largest functions first so dynamic work-stealing avoids tail-straggler stalls
        // when a large function sits late in alphabetical `BTreeMap` order.
        work.sort_by_key(|(_, func)| std::cmp::Reverse(func.blocks.len()));
        let inline_renames = &self.inline_renames;
        let measured_items = crate::par::map(&work, |&(name, func)| {
            let measured = table.get(name).and_then(|item| {
                let interns = item.jir.interns()?;
                item.jir.summary()?;
                item.jir.body_ref()?;
                Some(estimate_inline_cost(
                    func.as_func(),
                    interns,
                    inline_renames,
                    ctx.opts,
                ))
            });
            (name, measured)
        });
        for (name, measured) in measured_items {
            match measured {
                Some((bytes, refs)) => {
                    self.cached_sizes.insert(name.clone(), bytes);
                    self.cached_refs.insert(name.clone(), refs);
                }
                None => {
                    self.cached_sizes.remove(name);
                    self.cached_refs.remove(name);
                }
            }
        }
        let mut program: u64 = 0;
        for name in funcs.keys() {
            if let Some(&bytes) = self.cached_sizes.get(name) {
                program += bytes;
            } else {
                program += table.get(name).map_or(0, |item| item.js.len() as u64);
            }
        }
        self.dirty_items.clear();
        program
    }

    /// Recomputes live reachability and reference counts from post-O measured refs so the
    /// sole-referrer oracle does not stay anchored to stale pre-opt `item.refs`.
    fn compute_sole_referrers(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        roots: &[String],
    ) -> BTreeMap<JsName, ReferrerCount> {
        let mut effective_live = BTreeSet::new();
        let mut work: Vec<JsName> = table
            .iter()
            .filter(|(name, item)| {
                live.contains(*name)
                    && (item.linkage.is_root() || roots.iter().any(|r| r == name.as_str()))
            })
            .map(|(name, _)| name.clone())
            .collect();
        while let Some(cur) = work.pop() {
            if !live.contains(&cur) || !effective_live.insert(cur.clone()) {
                continue;
            }
            if let Some(refs) = self.cached_refs.get(&cur) {
                work.extend(refs.iter().cloned());
            } else if let Some(item) = table.get(&cur) {
                work.extend(item.refs.iter().cloned());
            }
        }
        let mut referrers: BTreeMap<JsName, ReferrerCount> = BTreeMap::new();
        for (name, item) in table {
            if !effective_live.contains(name) {
                continue;
            }
            let refs_set = self.cached_refs.get(name).unwrap_or(&item.refs);
            for target in refs_set {
                if target == name {
                    continue;
                }
                ReferrerCount::record(&mut referrers, target.clone(), name);
            }
        }
        referrers
    }

    /// Commits shared cross-object `Arc<Interns>` universes and per-caller origin/summary edits
    /// back into `table`, recording displaced values into `undo` when supplied.
    fn apply_metadata_updates(
        table: &mut BTreeMap<JsName, LinkItem>,
        shared_interns: BTreeMap<usize, Arc<Interns>>,
        updates: Vec<MetadataUpdate>,
        mut undo: Option<&mut TableUndoLog>,
    ) {
        if !shared_interns.is_empty() {
            for item in table.values_mut() {
                let Some(uk) = item.jir.interns().map(InternsKey::of) else {
                    continue;
                };
                if let Some(shared) = shared_interns.get(&uk.as_usize()) {
                    item.jir.use_shared_interns(Arc::clone(shared));
                }
            }
        }
        for update in updates {
            let item = table
                .get_mut(&update.name)
                .expect("inlined caller remains in the item table");
            let (origins, summary) = match update.payload {
                MetadataPayload::Origins(origins) => (Some(origins), None),
                MetadataPayload::Summary(summary) => (None, Some(summary)),
                MetadataPayload::Both { origins, summary } => (Some(origins), Some(summary)),
            };
            if let Some(origins) = origins {
                let can_redecode = item.jir.can_redecode_origins_from_object();
                if let Some(prev) = item.jir.replace_origins(origins) {
                    if let Some(log) = undo.as_deref_mut() {
                        log.record_origins(&update.name, prev, can_redecode);
                    }
                }
            }
            if let Some(summary) = summary {
                if let Some(prev) = item.jir.replace_summary(summary) {
                    if let Some(log) = undo.as_deref_mut() {
                        log.record_summary(&update.name, prev);
                    }
                }
            }
        }
    }

    /// Runs one inlining round, updating `group.inline` and `table` metadata, and returning the
    /// number of inlined sites, the set of modified callers needing re-measurement, and a snapshot
    /// for incremental follow-up rounds.
    fn run_inline_round(
        &mut self,
        targets: InlineRoundTargets<'_>,
        ocx: &OGroupCx<'_>,
        graph: &Callgraph,
        prev_round: Option<&InlineRoundSnapshot>,
    ) -> (u32, BTreeSet<JsName>, InlineRoundSnapshot) {
        let InlineRoundTargets {
            table,
            funcs,
            group,
            undo,
        } = targets;
        let program = crate::profile::time("o.inline_measure_dirty", || {
            self.measure_dirty(table, funcs, ocx.ctx)
        });
        let referrers = crate::profile::time("o.inline_sole_referrers", || {
            self.compute_sole_referrers(table, ocx.live, &ocx.ctx.opts.roots)
        });
        let cur_recursive = recursive_nodes(graph);
        let eligible_callers = prev_round
            .filter(|prev| !prev.hit_program_budget)
            .map(|prev| compute_round_eligible(prev, &referrers, &cur_recursive, graph));
        let (
            applied,
            dirty,
            measurements,
            recheck_callers,
            hit_program_budget,
            shared_interns,
            updates,
        ) = {
            let sole = |callee: &JsName, caller: &JsName| -> bool {
                table
                    .get(callee)
                    .is_some_and(|item| !item.linkage.is_root())
                    && !ocx
                        .ctx
                        .opts
                        .roots
                        .iter()
                        .any(|root| root == callee.as_str())
                    && referrers.get(callee).and_then(ReferrerCount::sole_caller) == Some(caller)
            };
            let zombie_free =
                |name: &JsName| table.get(name).is_some_and(|item| item.zombies.is_empty());
            let mut metadata: BTreeMap<_, _> = table
                .iter()
                .filter_map(|(name, item)| {
                    let interns = item.jir.interns()?;
                    Some((
                        name.clone(),
                        Metadata {
                            universe: interns,
                            interns: Cow::Borrowed(interns),
                            origins: item.jir.origins().map(Cow::Borrowed),
                            header: item.jir.header(),
                            summary: item.jir.summary().map(Cow::Borrowed),
                        },
                    ))
                })
                .collect();
            let measure_imported =
                |name: &JsName, func: &VerifiedFunc<PreAbi>, metadata: &Metadata<'_>| {
                    let item = table.get(name)?;
                    item.jir.summary()?;
                    item.jir.body_ref()?;
                    Some(estimate_inline_cost(
                        func.as_func(),
                        &metadata.interns,
                        &self.inline_renames,
                        ocx.ctx.opts,
                    ))
                };
            let (round_inline, shared_interns) = crate::profile::time("o.inline_run", || {
                crate::opt::inline::run_with_shared_interns_filtered(
                    funcs,
                    &mut metadata,
                    InlineConfig {
                        graph,
                        items: ocx.ctx.items,
                        measure: &measure_imported,
                        sole_referrer: &sole,
                        zombie_free: &zombie_free,
                        program_bytes: program,
                        sizes: &self.cached_sizes,
                        allow_std_post_repr: ocx.allow_std_post_repr,
                        profile: ocx.ctx.opts.profile,
                        call_retargets: None,
                        fat_str: ocx.ctx.fat_str,
                    },
                    eligible_callers,
                )
            });
            let applied = round_inline.applied;
            let hit_program_budget = round_inline.hit_program_budget;
            let recheck_callers = round_inline.recheck_next_round;
            let dirty: BTreeSet<JsName> = round_inline
                .items
                .iter()
                .filter(|name| !round_inline.measurements.contains_key(*name))
                .cloned()
                .collect();
            let measurements = round_inline.measurements;
            group.inline.applied += round_inline.applied;
            group.inline.cross_object_applied += round_inline.cross_object_applied;
            group.inline.declined_budget += round_inline.declined_budget;
            for (reason, count) in round_inline.declined {
                *group.inline.declined.entry(reason).or_default() += count;
            }
            group.inline.bytes_before += round_inline.bytes_before;
            group.inline.bytes_after += round_inline.bytes_after;
            group.inline.witnesses_recorded += round_inline.witnesses_recorded;
            group.inline.witnesses_failed += round_inline.witnesses_failed;
            group.inline.items.extend(round_inline.items);
            let updates = extract_metadata_updates(metadata);
            (
                applied,
                dirty,
                measurements,
                recheck_callers,
                hit_program_budget,
                shared_interns,
                updates,
            )
        };
        for (name, (bytes, refs)) in measurements {
            self.cached_sizes.insert(name.clone(), bytes);
            self.cached_refs.insert(name, refs);
        }
        crate::profile::time("o.inline_apply_meta", || {
            Self::apply_metadata_updates(table, shared_interns, updates, undo);
        });
        let snapshot = InlineRoundSnapshot {
            referrers,
            recursive: cur_recursive,
            recheck_callers,
            post_dirty: BTreeSet::new(),
            hit_program_budget,
        };
        (applied, dirty, snapshot)
    }
}

/// Mutable tables and accounting targets passed into [`InlineRoundState::run_inline_round`].
struct InlineRoundTargets<'a> {
    table: &'a mut BTreeMap<JsName, LinkItem>,
    funcs: &'a mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    group: &'a mut OGroup,
    undo: Option<&'a mut TableUndoLog>,
}

fn extract_metadata_updates(metadata: BTreeMap<JsName, Metadata<'_>>) -> Vec<MetadataUpdate> {
    metadata
        .into_iter()
        .filter_map(|(name, metadata)| {
            let origins = match metadata.origins {
                Some(Cow::Owned(origins)) => Some(origins),
                _ => None,
            };
            let summary = match metadata.summary {
                Some(Cow::Owned(summary)) => Some(summary),
                _ => None,
            };
            let payload = match (origins, summary) {
                (Some(origins), Some(summary)) => MetadataPayload::Both { origins, summary },
                (Some(origins), None) => MetadataPayload::Origins(origins),
                (None, Some(summary)) => MetadataPayload::Summary(summary),
                (None, None) => return None,
            };
            Some(MetadataUpdate { name, payload })
        })
        .collect()
}

fn invoke_counts(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> BTreeMap<JsName, usize> {
    funcs
        .iter()
        .filter_map(|(name, res)| {
            let func = res.as_ref().ok()?;
            let count = func
                .blocks
                .iter()
                .filter(|b| matches!(b.term, RTerm::Invoke { .. }))
                .count();
            (count > 0).then(|| (name.clone(), count))
        })
        .collect()
}

fn diff_pruned_invokes(
    before: &BTreeMap<JsName, usize>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    dirty: &mut BTreeSet<JsName>,
) {
    for (name, &prev) in before {
        let now = funcs
            .get(name)
            .and_then(|res| res.as_ref().ok())
            .map_or(0, |f| {
                f.blocks
                    .iter()
                    .filter(|b| matches!(b.term, RTerm::Invoke { .. }))
                    .count()
            });
        if now != prev {
            dirty.insert(name.clone());
        }
    }
}

fn func_has_bounds_check(func: &Func) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::Assert {
                    expected: true,
                    msg: RAssertMessage::BoundsCheck { .. },
                    ..
                }
            )
        })
    })
}

/// Counters recorded on an accepted pre-`prune_invoke` range elision rewrite.
struct RangeElisionStats {
    asserts_removed: u32,
    comparisons_folded: u32,
}

/// Per-function outcome of a verified, witness-checked parallel JIR pass.
enum PassOutcome<Extra = ()> {
    /// Pass made no IR changes.
    Unchanged,
    /// Pass modified IR, but post-pass verification failed and the rewrite was rolled back.
    VerifyFailed { witnesses_recorded: u32 },
    /// Pass modified IR, but witness checking failed and the rewrite was rolled back.
    WitnessFailed { witnesses_recorded: u32 },
    /// Pass succeeded, verified, and passed witness checks.
    Rewritten {
        name: JsName,
        func: Box<VerifiedFunc<PreAbi>>,
        witnesses_recorded: u32,
        extra: Extra,
    },
}

/// Runs `opt/range` (with optional interprocedural `effects`), transactional witness verification,
/// and cleanup `dce` on functions containing `BoundsCheck` asserts right before `prune_invoke`, so
/// proven-safe bounds checks do not force `DirectThrow(UnwindingAssert)` and keep `RTerm::Invoke`.
fn run_pre_prune_range(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    effects: Option<&Summaries>,
    subset: Option<&BTreeSet<JsName>>,
    group: &mut OGroup,
    cache: &mut OGroupCache,
) -> BTreeSet<JsName> {
    let no_constant_params =
        !crate::opt::pass_config::JirPassMask::from_env().contains(JirPass::Constprop);
    let check_witnesses = crate::opt::witness::enabled();
    let fault = check_witnesses
        .then(crate::opt::witness::env_witness_fault)
        .flatten();
    let outcomes = {
        let work: Vec<(&JsName, &Func, &Interns)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                if subset.is_some_and(|only| !only.contains(name)) {
                    return None;
                }
                let interns = interns_map.get(name).copied()?;
                let func = res.as_ref().ok()?.as_func();
                func_has_bounds_check(func).then_some((name, func, interns))
            })
            .collect();
        if work.is_empty() {
            return BTreeSet::new();
        }
        crate::par::map(&work, |&(name, func, interns)| {
            let mut rewritten = func.clone();
            let mut range_witnesses = Vec::new();
            let range_stats = crate::opt::range::run_with_interns_facts_and_effects(
                &mut rewritten,
                &interns.types,
                interns,
                None,
                effects,
                &mut range_witnesses,
            );
            if !range_stats.changed() {
                return PassOutcome::Unchanged;
            }
            let mut witnesses_recorded = range_witnesses.len() as u32;
            let carriers = crate::opt::observed_carriers(&rewritten);
            let Ok(verified) = rewritten.into_verified_carriers::<PreAbi>(&interns.types, carriers)
            else {
                return PassOutcome::VerifyFailed { witnesses_recorded };
            };
            // Check `BoundsRemoved` witnesses before cleanup DCE renumbers blocks or values.
            if check_witnesses && !range_witnesses.is_empty() {
                if let Some(target) = fault {
                    crate::opt::pipeline::corrupt_witnesses(&mut range_witnesses, target);
                }
                if let Err(err) = crate::opt::witness::check_all_with_effects(
                    &range_witnesses,
                    &verified,
                    &interns.types,
                    Some(interns),
                    None,
                    effects,
                ) {
                    if crate::opt::witness::strict_zero_failures() {
                        eprintln!("[witness] failure ({}): {err:?}", name.as_str());
                    }
                    return PassOutcome::WitnessFailed { witnesses_recorded };
                }
            }
            let dce_options = crate::opt::dce::Options {
                no_constant_params,
                no_deletions: false,
                pure_call: None,
            };
            let mut cleanup_witnesses = Vec::new();
            let verified = match verified.try_pass(
                &interns.types,
                crate::opt::observed_carriers,
                |raw| {
                    if crate::opt::dce::run_with_interns(
                        raw,
                        &interns.types,
                        interns,
                        &dce_options,
                        &mut cleanup_witnesses,
                    ) {
                        PassResult::Changed(true)
                    } else {
                        PassResult::Unchanged(false)
                    }
                },
                |_| (),
            ) {
                Ok((verified, dce_changed)) => {
                    if dce_changed {
                        witnesses_recorded += cleanup_witnesses.len() as u32;
                        if check_witnesses && !cleanup_witnesses.is_empty() {
                            if let Some(target) = fault {
                                crate::opt::pipeline::corrupt_witnesses(
                                    &mut cleanup_witnesses,
                                    target,
                                );
                            }
                            if let Err(err) = crate::opt::witness::check_all(
                                &cleanup_witnesses,
                                &verified,
                                &interns.types,
                            ) {
                                if crate::opt::witness::strict_zero_failures() {
                                    eprintln!("[witness] failure ({}): {err:?}", name.as_str());
                                }
                                return PassOutcome::WitnessFailed { witnesses_recorded };
                            }
                        }
                    }
                    verified
                }
                Err(()) => {
                    witnesses_recorded += cleanup_witnesses.len() as u32;
                    return PassOutcome::VerifyFailed { witnesses_recorded };
                }
            };
            PassOutcome::Rewritten {
                name: name.clone(),
                func: Box::new(verified),
                witnesses_recorded,
                extra: RangeElisionStats {
                    asserts_removed: range_stats.asserts_removed,
                    comparisons_folded: range_stats.comparisons_folded,
                },
            }
        })
    };
    let mut modified = BTreeSet::new();
    for outcome in outcomes {
        match outcome {
            PassOutcome::Unchanged => {}
            PassOutcome::VerifyFailed { witnesses_recorded } => {
                group.witnesses_recorded += witnesses_recorded;
            }
            PassOutcome::WitnessFailed { witnesses_recorded } => {
                group.witnesses_recorded += witnesses_recorded;
                group.witnesses_failed += 1;
            }
            PassOutcome::Rewritten {
                name,
                func,
                witnesses_recorded,
                extra,
            } => {
                group.witnesses_recorded += witnesses_recorded;
                cache.range_asserts += u64::from(extra.asserts_removed);
                cache.range_comparisons += u64::from(extra.comparisons_folded);
                modified.insert(name.clone());
                group.dce_items.insert(name.clone());
                funcs.insert(name, Ok(*func));
            }
        }
    }
    modified
}

/// Runs post-inline range elision, invoke pruning, devirtualization, post-inline drop splicing,
/// and projection cleanup for one O-group round, refreshing `graph` when edges change.
#[expect(
    clippy::too_many_arguments,
    reason = "post-inline orchestration threads item table, funcs, O-group config, inline count, callgraph, stats, and cache"
)]
fn run_post_inline_passes(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ocx: &OGroupCx<'_>,
    inlined_callers: &BTreeSet<JsName>,
    round_inline_applied: u32,
    graph: &mut Callgraph,
    group: &mut OGroup,
    cache: &mut OGroupCache,
) -> (bool, u32, bool, BTreeSet<JsName>) {
    let mut dirty = BTreeSet::new();
    let has_inlined = !inlined_callers.is_empty();
    let any_inlined = has_inlined || round_inline_applied > 0;
    let passes = PassConfig::from_opts(ocx.ctx.opts);
    if ocx.run_dce
        && has_inlined
        && passes.ssa_range()
        && funcs
            .values()
            .any(|res| res.as_ref().is_ok_and(|f| f.has_invoke()))
    {
        let interns_map = collect_interns_map(table);
        let range_dirty = crate::profile::time("o.post_inline_range", || {
            run_pre_prune_range(
                funcs,
                &interns_map,
                None,
                Some(inlined_callers),
                group,
                cache,
            )
        });
        dirty.extend(range_dirty);
    }
    let invokes_before = if ocx.run_dce && has_inlined {
        invoke_counts(funcs)
    } else {
        BTreeMap::new()
    };
    let pruned_post_inline = if ocx.run_dce && has_inlined {
        let pruned = crate::profile::time("o.post_prune_invoke", || {
            crate::opt::prune_invoke::run_checked(table, funcs, ocx.live, &ocx.ctx.opts.roots)
        });
        group.witnesses_recorded += pruned.witnesses_recorded;
        group.witnesses_failed += pruned.witnesses_failed;
        if pruned.modified > 0 {
            diff_pruned_invokes(&invokes_before, funcs, &mut dirty);
            true
        } else {
            false
        }
    } else {
        false
    };
    if pruned_post_inline {
        let interns_map = collect_interns_map(table);
        *graph = callgraph::build(funcs, &interns_map);
        let options = effects::options_for_program(table, funcs);
        let summaries = crate::profile::time("o.effects_post_prune", || {
            effects::compute_with_options(funcs, &interns_map, graph, options)
        });
        group.summaries_items = summaries.len() as u32;
    }
    let mut round_devirt_applied = 0u32;
    if ocx.run_devirt {
        let devirt_config = crate::opt::devirtualize::DevirtConfig {
            ssa_pic: matches!(
                ocx.ctx.opts.profile,
                Some(crate::opts::Profile::ReleaseSpeed)
            ),
        };
        let post_devirt = crate::profile::time("o.post_devirt", || {
            crate::opt::devirtualize::run_with_config(
                funcs,
                table,
                ocx.ctx.vtables,
                ocx.live,
                devirt_config,
            )
        });
        round_devirt_applied = post_devirt.applied;
        dirty.extend(post_devirt.items.iter().cloned());
        group.devirt.applied += post_devirt.applied;
        group.devirt.items.extend(post_devirt.items);
        group.witnesses_recorded += post_devirt.witnesses_recorded;
        group.witnesses_failed += post_devirt.witnesses_failed;
    }
    let mut post_drop_inlined = false;
    if ocx.allow_std_post_repr
        && ocx.run_inline
        && ocx.ctx.opts.is_optimized()
        && (any_inlined || round_devirt_applied > 0)
    {
        let drop_inlined = crate::profile::time("o.post_drop_inline", || {
            crate::opt::drop_inline::run(
                table,
                funcs,
                ocx.live,
                matches!(
                    ocx.ctx.opts.profile,
                    Some(crate::opts::Profile::ReleaseSpeed)
                ),
            )
        });
        if !drop_inlined.is_empty() {
            post_drop_inlined = true;
            dirty.extend(drop_inlined.iter().cloned());
            group.dce_items.extend(drop_inlined);
        }
    }
    let interns_map = collect_interns_map(table);
    if ocx.run_dce {
        let projection = crate::profile::time("o.post_projection", || {
            crate::opt::projection::run(funcs, &interns_map)
        });
        dirty.extend(projection.items.iter().cloned());
        group.dce_items.extend(projection.items);
    }
    if any_inlined || round_devirt_applied > 0 || post_drop_inlined {
        *graph = callgraph::build(funcs, &interns_map);
    }
    (
        pruned_post_inline,
        round_devirt_applied,
        post_drop_inlined,
        dirty,
    )
}

/// Runs whole-map DCE with the summary-driven pure-call oracle (`Const`/`Read`,
/// non-unwinding, zombie-free callees with unused results are deletable), plus any extra
/// authenticated dead-only constructors (`RandomState::{new, default}`).
fn run_summary_pure_call_dce(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    summaries: &Summaries,
    extra_deletable_when_unused: &BTreeSet<JsName>,
    group: &mut OGroup,
) -> BTreeSet<JsName> {
    let no_constant_params =
        !crate::opt::pass_config::JirPassMask::from_env().contains(JirPass::Constprop);
    let check_witnesses = crate::opt::witness::enabled();
    let outcomes: Vec<PassOutcome> = {
        let work: Vec<(&JsName, &Func, &Interns)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                let interns = interns_map.get(name).copied()?;
                let func = res.as_ref().ok()?.as_func();
                Some((name, func, interns))
            })
            .collect();
        crate::par::map(&work, |&(name, func, interns)| {
            let oracle = |callee: &crate::jir::repr::RCallee| match callee {
                crate::jir::repr::RCallee::Direct { link_name, .. } => {
                    // An item with recorded zombies owes its compile-time diagnostics: deleting
                    // the call would drop the item and silence them, purity notwithstanding.
                    let diagnosed = interns
                        .str(*link_name)
                        .and_then(|callee_name| table.get(callee_name))
                        .is_some_and(|item| !item.zombies.is_empty());
                    !diagnosed
                        && (interns
                            .str(*link_name)
                            .is_some_and(|s| extra_deletable_when_unused.contains(s))
                            || summaries
                                .callee(interns, *link_name)
                                .is_some_and(effects::Summary::is_deletable_when_unused))
                }
                _ => false,
            };
            let options = crate::opt::dce::Options {
                no_constant_params,
                no_deletions: false,
                pure_call: Some(&oracle),
            };
            let mut rewritten = func.clone();
            let mut witnesses = Vec::new();
            if !crate::opt::dce::run_with_interns(
                &mut rewritten,
                &interns.types,
                interns,
                &options,
                &mut witnesses,
            ) {
                return PassOutcome::Unchanged;
            }
            let witnesses_recorded = witnesses.len() as u32;
            let carriers = crate::opt::observed_carriers(&rewritten);
            let Ok(verified) = rewritten.into_verified_carriers::<PreAbi>(&interns.types, carriers)
            else {
                return PassOutcome::VerifyFailed { witnesses_recorded };
            };
            let checked = if !check_witnesses {
                true
            } else {
                match crate::opt::witness::check_all(&witnesses, &verified, &interns.types) {
                    Ok(()) => true,
                    Err(err) => {
                        if crate::opt::witness::strict_zero_failures() {
                            eprintln!("[witness] failure ({}): {err:?}", name.as_str());
                        }
                        false
                    }
                }
            };
            if !checked {
                return PassOutcome::WitnessFailed { witnesses_recorded };
            }
            PassOutcome::Rewritten {
                name: name.clone(),
                func: Box::new(verified),
                witnesses_recorded,
                extra: (),
            }
        })
    };
    let mut modified = BTreeSet::new();
    for outcome in outcomes {
        match outcome {
            PassOutcome::Unchanged => {}
            PassOutcome::VerifyFailed { witnesses_recorded } => {
                group.witnesses_recorded += witnesses_recorded;
            }
            PassOutcome::WitnessFailed { witnesses_recorded } => {
                group.witnesses_recorded += witnesses_recorded;
                group.witnesses_failed += 1;
            }
            PassOutcome::Rewritten {
                name,
                func,
                witnesses_recorded,
                extra: (),
            } => {
                group.witnesses_recorded += witnesses_recorded;
                modified.insert(name.clone());
                group.dce_items.insert(name.clone());
                funcs.insert(name, Ok(*func));
            }
        }
    }
    modified
}

fn run_pre_inline_atomic_switch_collapse(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    group: &mut OGroup,
) -> BTreeSet<JsName> {
    let check_witnesses = crate::opt::witness::enabled();
    let outcomes: Vec<PassOutcome> = {
        let work: Vec<(&JsName, &Func, &Interns)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                let interns = interns_map.get(name).copied()?;
                let func = res.as_ref().ok()?.as_func();
                crate::opt::dce::func_has_switch_and_atomic_intrinsic(func, interns)
                    .then_some((name, func, interns))
            })
            .collect();
        if work.is_empty() {
            return BTreeSet::new();
        }
        crate::par::map(&work, |&(name, func, interns)| {
            let mut rewritten = func.clone();
            let mut witnesses = Vec::new();
            if !crate::opt::dce::pre_inline_collapse_atomic_switches(
                &mut rewritten,
                &interns.types,
                interns,
                &mut witnesses,
            ) {
                return PassOutcome::Unchanged;
            }
            let witnesses_recorded = witnesses.len() as u32;
            let carriers = crate::opt::observed_carriers(&rewritten);
            let Ok(verified) = rewritten.into_verified_carriers::<PreAbi>(&interns.types, carriers)
            else {
                return PassOutcome::VerifyFailed { witnesses_recorded };
            };
            if check_witnesses && !witnesses.is_empty() {
                if let Err(err) =
                    crate::opt::witness::check_all(&witnesses, &verified, &interns.types)
                {
                    if crate::opt::witness::strict_zero_failures() {
                        eprintln!("[witness] failure ({}): {err:?}", name.as_str());
                    }
                    return PassOutcome::WitnessFailed { witnesses_recorded };
                }
            }
            PassOutcome::Rewritten {
                name: name.clone(),
                func: Box::new(verified),
                witnesses_recorded,
                extra: (),
            }
        })
    };
    let mut modified = BTreeSet::new();
    for outcome in outcomes {
        match outcome {
            PassOutcome::Unchanged => {}
            PassOutcome::VerifyFailed { witnesses_recorded } => {
                group.witnesses_recorded += witnesses_recorded;
            }
            PassOutcome::WitnessFailed { witnesses_recorded } => {
                group.witnesses_recorded += witnesses_recorded;
                group.witnesses_failed += 1;
            }
            PassOutcome::Rewritten {
                name,
                func,
                witnesses_recorded,
                extra: (),
            } => {
                group.witnesses_recorded += witnesses_recorded;
                modified.insert(name.clone());
                group.dce_items.insert(name.clone());
                funcs.insert(name, Ok(*func));
            }
        }
    }
    modified
}

fn collect_interns_map(table: &BTreeMap<JsName, LinkItem>) -> BTreeMap<JsName, &Interns> {
    table
        .iter()
        .filter_map(|(name, item)| Some((name.clone(), item.jir.interns()?)))
        .collect()
}

#[cfg(test)]
pub(super) fn o_group_with_mode(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ctx: &Ctx<'_>,
    live: &BTreeSet<JsName>,
    allow_std_post_repr: bool,
) -> OGroup {
    let mut cache = None;
    let empty_extra = BTreeSet::new();
    o_group_with_cache(
        table,
        funcs,
        ctx,
        live,
        allow_std_post_repr,
        &empty_extra,
        &mut cache,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Phase O driver threads persistent inline cache, undo log, and authenticated dead-only constructors"
)]
pub(super) fn o_group_with_cache(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ctx: &Ctx<'_>,
    live: &BTreeSet<JsName>,
    allow_std_post_repr: bool,
    extra_deletable_when_unused: &BTreeSet<JsName>,
    cache: &mut Option<OGroupCache>,
    mut undo: Option<&mut TableUndoLog>,
) -> OGroup {
    let mut group = OGroup::default();
    let passes = PassConfig::from_opts(ctx.opts);
    let ocx = OGroupCx {
        ctx,
        live,
        allow_std_post_repr,
        run_inline: passes.jir_pass(JirPass::Inline),
        run_devirt: passes.jir_pass(JirPass::Devirt),
        run_dce: passes.jir_pass(JirPass::Dce),
    };
    if !(ocx.run_inline || ocx.run_devirt || ocx.run_dce) {
        return group;
    }
    let mut pre_dirty = BTreeSet::new();
    if ocx.run_dce {
        let track = cache.is_some();
        let invokes_before = if track {
            invoke_counts(funcs)
        } else {
            BTreeMap::new()
        };
        let pruned = crate::profile::time("o.prune_invoke_pre", || {
            crate::opt::prune_invoke::run_checked(table, funcs, live, &ctx.opts.roots)
        });
        group.witnesses_recorded += pruned.witnesses_recorded;
        group.witnesses_failed += pruned.witnesses_failed;
        if track && pruned.modified > 0 {
            diff_pruned_invokes(&invokes_before, funcs, &mut pre_dirty);
        }
        if ctx.opts.is_optimized() {
            let interns_map = collect_interns_map(table);
            let atomic_collapsed = crate::profile::time("o.pre_atomic_switch_collapse", || {
                run_pre_inline_atomic_switch_collapse(funcs, &interns_map, &mut group)
            });
            pre_dirty.extend(atomic_collapsed);
        }
    }
    if allow_std_post_repr && ocx.run_devirt && ctx.opts.is_optimized() {
        let devirt_config = crate::opt::devirtualize::DevirtConfig {
            ssa_pic: matches!(ctx.opts.profile, Some(crate::opts::Profile::ReleaseSpeed)),
        };
        let pre_devirt = crate::profile::time("o.pre_devirt", || {
            crate::opt::devirtualize::run_with_config(
                funcs,
                table,
                ctx.vtables,
                live,
                devirt_config,
            )
        });
        pre_dirty.extend(pre_devirt.items.iter().cloned());
        group.devirt.applied += pre_devirt.applied;
        group.devirt.items.extend(pre_devirt.items);
        group.witnesses_recorded += pre_devirt.witnesses_recorded;
        group.witnesses_failed += pre_devirt.witnesses_failed;
    }
    if allow_std_post_repr && ocx.run_inline && ctx.opts.is_optimized() {
        let drop_inlined = crate::profile::time("o.pre_drop_inline", || {
            crate::opt::drop_inline::run(
                table,
                funcs,
                live,
                matches!(ctx.opts.profile, Some(crate::opts::Profile::ReleaseSpeed)),
            )
        });
        pre_dirty.extend(drop_inlined.iter().cloned());
        group.dce_items.extend(drop_inlined);
    }
    let mut graph = {
        let interns_map = collect_interns_map(table);
        let graph =
            crate::profile::time("o.callgraph_pre", || callgraph::build(funcs, &interns_map));
        let options = effects::options_for_program(table, funcs);
        let summaries = crate::profile::time("o.effects_pre", || {
            effects::compute_with_options(funcs, &interns_map, &graph, options)
        });
        group.summaries_items = summaries.len() as u32;
        graph
    };

    let speed_post_repr = allow_std_post_repr && ctx.opts.is_optimized();
    let mut active_cache = match cache.take() {
        Some(mut existing) => {
            existing.mark_dirty(pre_dirty);
            existing
        }
        None => OGroupCache {
            round_state: crate::profile::time("o.inline_state_new", || {
                InlineRoundState::new(table, live, ctx.opts)
            }),
            summaries: Summaries::default(),
            range_asserts: 0,
            range_comparisons: 0,
        },
    };
    let max_rounds = if speed_post_repr && ocx.run_inline {
        2
    } else {
        1
    };
    let mut prev_round: Option<InlineRoundSnapshot> = None;
    for round in 0..max_rounds {
        let (round_inline_applied, mut round_dirty, mut snapshot) = if ocx.run_inline {
            let (a, d, s) = active_cache.round_state.run_inline_round(
                InlineRoundTargets {
                    table,
                    funcs,
                    group: &mut group,
                    undo: undo.as_deref_mut(),
                },
                &ocx,
                &graph,
                prev_round.as_ref(),
            );
            (a, d, Some(s))
        } else {
            (0, BTreeSet::new(), None)
        };
        let (pruned_post_inline, round_devirt_applied, post_drop_inlined, post_dirty) =
            run_post_inline_passes(
                table,
                funcs,
                &ocx,
                &round_dirty,
                round_inline_applied,
                &mut graph,
                &mut group,
                &mut active_cache,
            );
        if let Some(snap) = snapshot.as_mut() {
            snap.post_dirty = post_dirty.clone();
        }
        round_dirty.extend(post_dirty);
        active_cache.round_state.mark_dirty(round_dirty);
        prev_round = snapshot;
        if round + 1 < max_rounds
            && (round_inline_applied > 0
                || round_devirt_applied > 0
                || pruned_post_inline
                || post_drop_inlined)
        {
            continue;
        }
        break;
    }

    let interns_map = collect_interns_map(table);
    // Recompute summaries directly after inline/devirt rewrites.
    let graph = crate::profile::time("o.callgraph_post", || callgraph::build(funcs, &interns_map));
    let options = effects::options_for_program(table, funcs);
    let summaries = crate::profile::time("o.effects_post", || {
        effects::compute_with_options(funcs, &interns_map, &graph, options)
    });
    group.summaries_validated = summaries.len() as u32;
    group.summaries_top = summaries.iter().filter(|(_, s)| s.is_top()).count() as u32;

    if ocx.run_dce {
        if !extra_deletable_when_unused.is_empty() {
            let rs_dirty = crate::profile::time("o.random_state_dce", || {
                crate::plan::native_types::eliminate_dead_random_state_calls(
                    table,
                    funcs,
                    extra_deletable_when_unused,
                    &BTreeMap::new(),
                )
            });
            group.dce_items.extend(rs_dirty.iter().cloned());
            active_cache.mark_dirty(rs_dirty);
        }
        let dce_dirty = crate::profile::time("o.summary_dce", || {
            run_summary_pure_call_dce(
                table,
                funcs,
                &interns_map,
                &summaries,
                extra_deletable_when_unused,
                &mut group,
            )
        });
        active_cache.mark_dirty(dce_dirty);
        if passes.ssa_range()
            && funcs
                .values()
                .any(|res| res.as_ref().is_ok_and(|f| f.has_invoke()))
        {
            let range_dirty = crate::profile::time("o.pre_prune_range", || {
                run_pre_prune_range(
                    funcs,
                    &interns_map,
                    Some(&summaries),
                    None,
                    &mut group,
                    &mut active_cache,
                )
            });
            active_cache.mark_dirty(range_dirty);
        }
        if funcs
            .values()
            .any(|res| res.as_ref().is_ok_and(|f| f.has_invoke()))
        {
            let invokes_before = invoke_counts(funcs);
            let pruned = crate::profile::time("o.prune_invoke_post", || {
                crate::opt::prune_invoke::run_checked(table, funcs, live, &ctx.opts.roots)
            });
            group.witnesses_recorded += pruned.witnesses_recorded;
            group.witnesses_failed += pruned.witnesses_failed;
            if pruned.modified > 0 {
                let mut post_dirty = BTreeSet::new();
                diff_pruned_invokes(&invokes_before, funcs, &mut post_dirty);
                active_cache.mark_dirty(post_dirty);
            }
        }
    }
    active_cache.summaries = summaries;
    *cache = Some(active_cache);
    // The `MIRES_REPR_DEBUG_FUNC` precedent, for the group's rewrites.
    if let Ok(filter) = std::env::var("MIRES_O_DEBUG_FUNC") {
        for (name, func) in funcs.iter() {
            if name.as_str().contains(&filter) {
                if let Ok(func) = func {
                    eprintln!("o-func: {} = {func:#?}", name.as_str());
                }
            }
        }
    }
    group
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::{ItemKind, ItemMap, Linkage};
    use crate::opts::{MinifyMode, Opts};

    fn dummy_item(name: &str) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: format!("function {name}() {{ return 1; }}\n"),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: format!("test::{name}"),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        }
    }

    #[test]
    fn inline_round_state_skips_item_renames_when_item_minification_is_disabled() {
        let item_name = JsName::new("helper$h0123456789abcdef".to_owned());
        let table = BTreeMap::from([(item_name.clone(), dummy_item(item_name.as_str()))]);
        let live = BTreeSet::from([item_name.clone()]);

        let opts_off = Opts {
            minify: MinifyMode::Off,
            ..Opts::default()
        };
        let opts_locals = Opts {
            minify: MinifyMode::Locals,
            ..Opts::default()
        };
        let opts_all = Opts {
            minify: MinifyMode::All,
            ..Opts::default()
        };

        let state_off = InlineRoundState::new(&table, &live, &opts_off);
        let state_locals = InlineRoundState::new(&table, &live, &opts_locals);
        let state_all = InlineRoundState::new(&table, &live, &opts_all);

        assert!(state_all.inline_renames.contains_key(item_name.as_str()));
        assert!(state_off.inline_renames.is_empty());
        assert!(state_locals.inline_renames.is_empty());
    }
}
