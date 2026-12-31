//! Phase O: interprocedural summaries, cost-guided inlining, devirtualization,
//! projection cleanup, invoke pruning, and summary-driven pure-call DCE.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::analysis::callgraph::{self, Callgraph};
use crate::analysis::effects::{self, Summaries};
use crate::analysis::func_table::{AtEpoch, FuncTable};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::origin::OriginTable;
use crate::jir::repr::{Func, OpKind, PreAbi, RAssertMessage, RTerm, VerifiedFunc};
use crate::jir::summary::ItemSummary;
use crate::jir::Interns;
use crate::opt::inline::{InlineConfig, Metadata};
use crate::opt::pass_config::{JirPass, PassConfig};
use crate::plan::ir_cost::estimate_inline_cost;
use crate::ptr_key::InternsKey;

use super::fat_region::TableTxn;
use super::phase_c::Ctx;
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

/// Persistent measurement cache carried from pre-repr `o_group` into post-repr `o_group_with_cache`
/// so unchanged functions are not re-measured when only a handful of items changed in between.
pub(super) struct OGroupCache {
    round_state: InlineRoundState,
    summaries: Option<AtEpoch<Summaries>>,
    range_asserts: u64,
    range_comparisons: u64,
}

impl OGroupCache {
    pub(super) fn mark_dirty(&mut self, names: impl IntoIterator<Item = JsName>) {
        self.round_state.dirty_items.extend(names);
    }

    pub(super) fn into_effects_and_range(self) -> (Option<AtEpoch<Summaries>>, u64, u64) {
        (self.summaries, self.range_asserts, self.range_comparisons)
    }
}

/// Phase O: the interprocedural group over the whole [`FuncTable`].
///
/// Summaries first ([`crate::analysis::effects`]), then the inliner and the devirtualizer, then
/// `summary_check::enforce` demotes what the rewrites staled, then one dce run per func with the
/// pure-call oracle the surviving summaries answer. Every rewrite is verified and witness-checked;
/// a failure reverts that item's rewrite and the link goes on. `MIRES_JIR_PASSES` selects the
/// group's members exactly as it does the per-item passes.
pub(super) fn o_group(
    txn: &mut TableTxn<'_>,
    funcs: &mut FuncTable<PreAbi>,
    ctx: &Ctx<'_>,
    live: &BTreeSet<JsName>,
) -> (OGroup, Option<OGroupCache>) {
    let mut cache = None;
    let empty_extra = BTreeSet::new();
    let group = o_group_with_cache(
        txn,
        funcs,
        OGroupInputs {
            ctx,
            live,
            allow_std_post_repr: false,
            extra_deletable_when_unused: &empty_extra,
        },
        &mut cache,
    );
    (group, cache)
}

/// Immutable per-invocation parameters for [`o_group_with_cache`].
pub(super) struct OGroupInputs<'a> {
    pub(super) ctx: &'a Ctx<'a>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) allow_std_post_repr: bool,
    pub(super) extra_deletable_when_unused: &'a BTreeSet<JsName>,
}

/// Enabled Phase O sub-pass bitflags derived from [`PassConfig`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct OGroupPasses(u8);

impl OGroupPasses {
    const INLINE: u8 = 1 << 0;
    const DEVIRT: u8 = 1 << 1;
    const DCE: u8 = 1 << 2;

    fn from_config(passes: &PassConfig) -> Self {
        let mut bits = 0;
        if passes.jir_pass(JirPass::Inline) {
            bits |= Self::INLINE;
        }
        if passes.jir_pass(JirPass::Devirt) {
            bits |= Self::DEVIRT;
        }
        if passes.jir_pass(JirPass::Dce) {
            bits |= Self::DCE;
        }
        Self(bits)
    }

    const fn is_empty(self) -> bool {
        self.0 == 0
    }

    const fn inline(self) -> bool {
        (self.0 & Self::INLINE) != 0
    }

    const fn devirt(self) -> bool {
        (self.0 & Self::DEVIRT) != 0
    }

    const fn dce(self) -> bool {
        (self.0 & Self::DCE) != 0
    }
}

/// Pass toggles and immutable configuration shared across one Phase O execution.
struct OGroupCx<'a> {
    ctx: &'a Ctx<'a>,
    live: &'a BTreeSet<JsName>,
    allow_std_post_repr: bool,
    passes: OGroupPasses,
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
        let inline_renames = if !opts.minify().renames_items() {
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
    /// back into `txn`, recording displaced values for transactional rollback automatically.
    fn apply_metadata_updates(
        txn: &mut TableTxn<'_>,
        shared_interns: BTreeMap<usize, Arc<Interns>>,
        updates: Vec<MetadataUpdate>,
    ) {
        if !shared_interns.is_empty() {
            for item in txn.table_mut().values_mut() {
                let Some(uk) = item.jir.interns().map(InternsKey::of) else {
                    continue;
                };
                if let Some(shared) = shared_interns.get(&uk.as_usize()) {
                    item.jir.use_shared_interns(Arc::clone(shared));
                }
            }
        }
        for update in updates {
            let (origins, summary) = match update.payload {
                MetadataPayload::Origins(origins) => (Some(origins), None),
                MetadataPayload::Summary(summary) => (None, Some(summary)),
                MetadataPayload::Both { origins, summary } => (Some(origins), Some(summary)),
            };
            if let Some(origins) = origins {
                txn.replace_origins(&update.name, origins);
            }
            if let Some(summary) = summary {
                txn.replace_summary(&update.name, summary);
            }
        }
    }

    /// Runs one inlining round, updating `group.inline` and `txn` metadata, and returning the
    /// number of inlined sites, the set of modified callers needing re-measurement, and a snapshot
    /// for incremental follow-up rounds.
    fn run_inline_round(
        &mut self,
        targets: InlineRoundTargets<'_, '_>,
        ocx: &OGroupCx<'_>,
        graph: &Callgraph,
        prev_round: Option<&InlineRoundSnapshot>,
    ) -> (u32, BTreeSet<JsName>, InlineRoundSnapshot) {
        let InlineRoundTargets { txn, funcs, group } = targets;
        let program = crate::profile::time("o.inline_measure_dirty", || {
            self.measure_dirty(txn.table(), funcs.as_map(), ocx.ctx)
        });
        let referrers = crate::profile::time("o.inline_sole_referrers", || {
            self.compute_sole_referrers(txn.table(), ocx.live, ocx.ctx.opts.roots())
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
            let table = txn.table();
            let sole = |callee: &JsName, caller: &JsName| -> bool {
                table
                    .get(callee)
                    .is_some_and(|item| !item.linkage.is_root())
                    && !ocx
                        .ctx
                        .opts
                        .roots()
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
            let mut inline_out = None;
            funcs.mutate_batch(|func_map, touched| {
                let (round_inline, shared_interns) = crate::profile::time("o.inline_run", || {
                    crate::opt::inline::run_with_shared_interns_filtered(
                        func_map,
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
                            profile: ocx.ctx.opts.profile(),
                            call_retargets: None,
                            fat_str: ocx.ctx.fat_str,
                        },
                        eligible_callers,
                    )
                });
                let changed = round_inline.applied > 0 || !round_inline.items.is_empty();
                touched.extend(round_inline.items.iter().cloned());
                inline_out = Some((round_inline, shared_interns));
                changed
            });
            let (round_inline, shared_interns) =
                inline_out.expect("invariant: mutate_batch closure ran");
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
            Self::apply_metadata_updates(txn, shared_interns, updates);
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
struct InlineRoundTargets<'a, 't> {
    txn: &'a mut TableTxn<'t>,
    funcs: &'a mut FuncTable<PreAbi>,
    group: &'a mut OGroup,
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
    funcs: &mut FuncTable<PreAbi>,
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
        let work: Vec<(&JsName, &VerifiedFunc<PreAbi>, &Interns)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                if subset.is_some_and(|only| !only.contains(name))
                    || !crate::opt::bisect::enabled("range", name.as_str())
                {
                    return None;
                }
                let interns = interns_map.get(name).copied()?;
                let vf = res.as_ref().ok()?;
                func_has_bounds_check(vf.as_func()).then_some((name, vf, interns))
            })
            .collect();
        if work.is_empty() {
            return BTreeSet::new();
        }
        crate::par::map(&work, |&(name, vf, interns)| {
            let mut range_witnesses = crate::opt::witness::WitnessBatch::new();
            let range_res = vf.clone().try_pass_tracked_with_interns(interns, |fm| {
                crate::opt::range::run_tracked_with_dynamic_witnesses(
                    fm,
                    &interns.types,
                    interns,
                    None,
                    effects,
                    &mut range_witnesses,
                    None,
                )
            });
            let mut witnesses_recorded = range_witnesses.len() as u32;
            let (verified, range_stats) = match range_res {
                Ok((_, stats, false)) if !stats.changed() => return PassOutcome::Unchanged,
                Ok((verified, stats, _)) => {
                    if !stats.changed() {
                        return PassOutcome::Unchanged;
                    }
                    (verified, stats)
                }
                Err(_) => {
                    return PassOutcome::VerifyFailed { witnesses_recorded };
                }
            };
            // Check `BoundsRemoved` witnesses before cleanup DCE renumbers blocks or values.
            if check_witnesses && !range_witnesses.is_empty() {
                if let Some(target) = fault {
                    range_witnesses.corrupt(target);
                }
                if let Err(err) = range_witnesses.check_with_effects(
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
            let verified = if crate::opt::bisect::enabled("dce", name.as_str()) {
                let dce_options = crate::opt::dce::Options {
                    no_constant_params: no_constant_params
                        || !crate::opt::bisect::enabled("constprop", name.as_str()),
                    no_deletions: false,
                    pure_call: None,
                };
                let mut cleanup_witnesses = Vec::new();
                match verified.try_pass_tracked_with_interns(interns, |fm| {
                    crate::opt::dce::run_tracked_with_interns(
                        fm,
                        &interns.types,
                        interns,
                        &dce_options,
                        &mut cleanup_witnesses,
                    )
                }) {
                    Ok((verified, dce_changed, _)) => {
                        if dce_changed {
                            witnesses_recorded += cleanup_witnesses.len() as u32;
                            if check_witnesses && !cleanup_witnesses.is_empty() {
                                if let Some(target) = fault {
                                    crate::opt::witness::corrupt_closed(
                                        &mut cleanup_witnesses,
                                        target,
                                    );
                                }
                                if let Err(err) = crate::opt::witness::check_closed(
                                    &cleanup_witnesses,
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
                    Err(_) => {
                        witnesses_recorded += cleanup_witnesses.len() as u32;
                        return PassOutcome::VerifyFailed { witnesses_recorded };
                    }
                }
            } else {
                verified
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
                funcs.replace_ok(name, *func);
            }
        }
    }
    modified
}

struct PostInlineRoundInput<'a> {
    ocx: &'a OGroupCx<'a>,
    inlined_callers: &'a BTreeSet<JsName>,
    round_inline_applied: u32,
}

/// Runs post-inline range elision, invoke pruning, devirtualization, post-inline drop splicing,
/// and projection cleanup for one O-group round, refreshing `graph` when edges change.
fn run_post_inline_passes(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut FuncTable<PreAbi>,
    input: PostInlineRoundInput<'_>,
    graph: &mut AtEpoch<Callgraph>,
    group: &mut OGroup,
    cache: &mut OGroupCache,
) -> (bool, u32, bool, BTreeSet<JsName>) {
    let PostInlineRoundInput {
        ocx,
        inlined_callers,
        round_inline_applied,
    } = input;
    let mut dirty = BTreeSet::new();
    let has_inlined = !inlined_callers.is_empty();
    let any_inlined = has_inlined || round_inline_applied > 0;
    let passes = PassConfig::from_opts(ocx.ctx.opts);
    if ocx.passes.dce()
        && has_inlined
        && passes.ssa_range()
        && funcs
            .as_map()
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
    let invokes_before = if ocx.passes.dce() && has_inlined {
        invoke_counts(funcs.as_map())
    } else {
        BTreeMap::new()
    };
    let pruned_post_inline = if ocx.passes.dce() && has_inlined {
        let mut pruned_out = None;
        funcs.mutate_batch(|func_map, touched| {
            let pruned = crate::profile::time("o.post_prune_invoke", || {
                crate::opt::prune_invoke::run_checked(
                    table,
                    func_map,
                    ocx.live,
                    ocx.ctx.opts.roots(),
                )
            });
            let modified = pruned.modified > 0;
            if modified {
                diff_pruned_invokes(&invokes_before, func_map, touched);
            }
            pruned_out = Some(pruned);
            modified
        });
        let pruned = pruned_out.expect("invariant: mutate_batch closure ran");
        group.witnesses_recorded += pruned.witnesses_recorded;
        group.witnesses_failed += pruned.witnesses_failed;
        if pruned.modified > 0 {
            diff_pruned_invokes(&invokes_before, funcs.as_map(), &mut dirty);
            true
        } else {
            false
        }
    } else {
        false
    };
    if pruned_post_inline {
        let interns_map = collect_interns_map(table);
        let epoch = funcs.epoch();
        *graph = AtEpoch::new(epoch, callgraph::build(funcs.as_map(), &interns_map));
        let options = effects::options_for_program(table, funcs.as_map());
        let summaries = crate::profile::time("o.effects_post_prune", || {
            effects::compute_with_options(
                funcs.as_map(),
                &interns_map,
                graph.expect_fresh(funcs.epoch(), "o.effects_post_prune.callgraph"),
                options,
            )
        });
        group.summaries_items = summaries.len() as u32;
    }
    let mut round_devirt_applied = 0u32;
    if ocx.passes.devirt() {
        let whole_program_devirt = ocx.ctx.devirt_policy.allows_whole_program();
        let devirt_config = crate::opt::devirtualize::DevirtConfig {
            ssa_pic: whole_program_devirt
                && matches!(
                    ocx.ctx.opts.profile(),
                    Some(crate::opts::Profile::ReleaseSpeed)
                ),
        };
        let mut devirt_out = None;
        funcs.mutate_batch(|func_map, touched| {
            let post_devirt = crate::profile::time("o.post_devirt", || {
                if whole_program_devirt {
                    crate::opt::devirtualize::run_with_config(
                        func_map,
                        table,
                        ocx.ctx.vtables,
                        ocx.live,
                        devirt_config,
                    )
                } else {
                    crate::opt::devirtualize::run_with_world_and_config(
                        func_map,
                        table,
                        ocx.ctx.vtables,
                        &crate::opt::devirtualize::WorldClosure::Open,
                        None,
                        devirt_config,
                    )
                }
            });
            let changed = post_devirt.applied > 0 || !post_devirt.items.is_empty();
            touched.extend(post_devirt.items.iter().cloned());
            devirt_out = Some(post_devirt);
            changed
        });
        let post_devirt = devirt_out.expect("invariant: mutate_batch closure ran");
        round_devirt_applied = post_devirt.applied;
        dirty.extend(post_devirt.items.iter().cloned());
        group.devirt.applied += post_devirt.applied;
        group.devirt.items.extend(post_devirt.items);
        group.witnesses_recorded += post_devirt.witnesses_recorded;
        group.witnesses_failed += post_devirt.witnesses_failed;
    }
    let mut post_drop_inlined = false;
    if ocx.allow_std_post_repr
        && ocx.passes.inline()
        && ocx.ctx.opts.is_optimized()
        && (any_inlined || round_devirt_applied > 0)
    {
        let mut drop_inlined = BTreeSet::new();
        funcs.mutate_batch(|func_map, touched| {
            let di = crate::profile::time("o.post_drop_inline", || {
                crate::opt::drop_inline::run(
                    table,
                    func_map,
                    ocx.live,
                    matches!(
                        ocx.ctx.opts.profile(),
                        Some(crate::opts::Profile::ReleaseSpeed)
                    ),
                )
            });
            let changed = !di.is_empty();
            touched.extend(di.iter().cloned());
            drop_inlined = di;
            changed
        });
        if !drop_inlined.is_empty() {
            post_drop_inlined = true;
            dirty.extend(drop_inlined.iter().cloned());
            group.dce_items.extend(drop_inlined);
        }
    }
    let interns_map = collect_interns_map(table);
    if ocx.passes.dce() {
        let mut proj_items = BTreeSet::new();
        funcs.mutate_batch(|func_map, touched| {
            let projection = crate::profile::time("o.post_projection", || {
                crate::opt::projection::run(func_map, &interns_map)
            });
            let changed = !projection.items.is_empty();
            touched.extend(projection.items.iter().cloned());
            proj_items = projection.items;
            changed
        });
        dirty.extend(proj_items.iter().cloned());
        group.dce_items.extend(proj_items);
    }
    if any_inlined || round_devirt_applied > 0 || post_drop_inlined {
        *graph = AtEpoch::new(
            funcs.epoch(),
            callgraph::build(funcs.as_map(), &interns_map),
        );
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
    funcs: &mut FuncTable<PreAbi>,
    interns_map: &BTreeMap<JsName, &Interns>,
    summaries: &Summaries,
    extra_deletable_when_unused: &BTreeSet<JsName>,
    group: &mut OGroup,
) -> BTreeSet<JsName> {
    let no_constant_params =
        !crate::opt::pass_config::JirPassMask::from_env().contains(JirPass::Constprop);
    let check_witnesses = crate::opt::witness::enabled();
    let outcomes: Vec<PassOutcome> = {
        let work: Vec<(&JsName, &VerifiedFunc<PreAbi>, &Interns)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                if !crate::opt::bisect::enabled("dce", name.as_str()) {
                    return None;
                }
                let interns = interns_map.get(name).copied()?;
                let vf = res.as_ref().ok()?;
                Some((name, vf, interns))
            })
            .collect();
        crate::par::map(&work, |&(name, vf, interns)| {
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
                no_constant_params: no_constant_params
                    || !crate::opt::bisect::enabled("constprop", name.as_str()),
                no_deletions: false,
                pure_call: Some(&oracle),
            };
            let mut witnesses = Vec::new();
            let pass_res = vf.clone().try_pass_tracked_with_interns(interns, |fm| {
                crate::opt::dce::run_tracked_with_interns(
                    fm,
                    &interns.types,
                    interns,
                    &options,
                    &mut witnesses,
                )
            });
            let witnesses_recorded = witnesses.len() as u32;
            let verified = match pass_res {
                Ok((_, false, _)) => return PassOutcome::Unchanged,
                Ok((verified, true, _)) => verified,
                Err(_) => return PassOutcome::VerifyFailed { witnesses_recorded },
            };
            let checked = if !check_witnesses {
                true
            } else {
                match crate::opt::witness::check_closed(&witnesses, &interns.types) {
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
                funcs.replace_ok(name, *func);
            }
        }
    }
    modified
}

fn run_pre_inline_atomic_switch_collapse(
    funcs: &mut FuncTable<PreAbi>,
    interns_map: &BTreeMap<JsName, &Interns>,
    group: &mut OGroup,
) -> BTreeSet<JsName> {
    let check_witnesses = crate::opt::witness::enabled();
    let outcomes: Vec<PassOutcome> = {
        let work: Vec<(&JsName, &VerifiedFunc<PreAbi>, &Interns)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                if !crate::opt::bisect::enabled("dce", name.as_str()) {
                    return None;
                }
                let interns = interns_map.get(name).copied()?;
                let vf = res.as_ref().ok()?;
                crate::opt::dce::func_has_switch_and_atomic_intrinsic(vf.as_func(), interns)
                    .then_some((name, vf, interns))
            })
            .collect();
        if work.is_empty() {
            return BTreeSet::new();
        }
        crate::par::map(&work, |&(name, vf, interns)| {
            let mut witnesses = Vec::new();
            let pass_res = vf.clone().try_pass_tracked_with_interns(interns, |fm| {
                crate::opt::dce::pre_inline_collapse_atomic_switches(
                    fm.raw_mut(),
                    &interns.types,
                    interns,
                    &mut witnesses,
                )
            });
            let witnesses_recorded = witnesses.len() as u32;
            let verified = match pass_res {
                Ok((_, false, _)) => return PassOutcome::Unchanged,
                Ok((verified, true, _)) => verified,
                Err(_) => return PassOutcome::VerifyFailed { witnesses_recorded },
            };
            if check_witnesses && !witnesses.is_empty() {
                if let Err(err) = crate::opt::witness::check_closed(&witnesses, &interns.types) {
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
                funcs.replace_ok(name, *func);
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
    let mut txn = TableTxn::new(table);
    let mut func_table = FuncTable::from_map(std::mem::take(funcs));
    let mut cache = None;
    let empty_extra = BTreeSet::new();
    let group = o_group_with_cache(
        &mut txn,
        &mut func_table,
        OGroupInputs {
            ctx,
            live,
            allow_std_post_repr,
            extra_deletable_when_unused: &empty_extra,
        },
        &mut cache,
    );
    let _ = txn.commit();
    *funcs = func_table.into_map();
    group
}

pub(super) fn o_group_with_cache(
    txn: &mut TableTxn<'_>,
    funcs: &mut FuncTable<PreAbi>,
    inputs: OGroupInputs<'_>,
    cache: &mut Option<OGroupCache>,
) -> OGroup {
    let OGroupInputs {
        ctx,
        live,
        allow_std_post_repr,
        extra_deletable_when_unused,
    } = inputs;
    let mut group = OGroup::default();
    let passes = PassConfig::from_opts(ctx.opts);
    let ocx = OGroupCx {
        ctx,
        live,
        allow_std_post_repr,
        passes: OGroupPasses::from_config(&passes),
    };
    if ocx.passes.is_empty() {
        return group;
    }
    let mut pre_dirty = BTreeSet::new();
    if ocx.passes.dce() {
        let track = cache.is_some();
        let invokes_before = if track {
            invoke_counts(funcs.as_map())
        } else {
            BTreeMap::new()
        };
        let mut pruned_out = None;
        funcs.mutate_batch(|func_map, touched| {
            let pruned = crate::profile::time("o.prune_invoke_pre", || {
                crate::opt::prune_invoke::run_checked(txn.table(), func_map, live, ctx.opts.roots())
            });
            let modified = pruned.modified > 0;
            if track && modified {
                diff_pruned_invokes(&invokes_before, func_map, touched);
            }
            pruned_out = Some(pruned);
            modified
        });
        let pruned = pruned_out.expect("invariant: mutate_batch closure ran");
        group.witnesses_recorded += pruned.witnesses_recorded;
        group.witnesses_failed += pruned.witnesses_failed;
        if track && pruned.modified > 0 {
            diff_pruned_invokes(&invokes_before, funcs.as_map(), &mut pre_dirty);
        }
        if ctx.opts.is_optimized() {
            let interns_map = collect_interns_map(txn.table());
            let atomic_collapsed = crate::profile::time("o.pre_atomic_switch_collapse", || {
                run_pre_inline_atomic_switch_collapse(funcs, &interns_map, &mut group)
            });
            pre_dirty.extend(atomic_collapsed);
        }
    }
    if allow_std_post_repr && ocx.passes.devirt() && ctx.opts.is_optimized() {
        let whole_program_devirt = ctx.devirt_policy.allows_whole_program();
        let devirt_config = crate::opt::devirtualize::DevirtConfig {
            ssa_pic: whole_program_devirt
                && matches!(ctx.opts.profile(), Some(crate::opts::Profile::ReleaseSpeed)),
        };
        let mut devirt_out = None;
        funcs.mutate_batch(|func_map, touched| {
            let pre_devirt = crate::profile::time("o.pre_devirt", || {
                if whole_program_devirt {
                    crate::opt::devirtualize::run_with_config(
                        func_map,
                        txn.table_mut(),
                        ctx.vtables,
                        live,
                        devirt_config,
                    )
                } else {
                    crate::opt::devirtualize::run_with_world_and_config(
                        func_map,
                        txn.table_mut(),
                        ctx.vtables,
                        &crate::opt::devirtualize::WorldClosure::Open,
                        None,
                        devirt_config,
                    )
                }
            });
            let changed = pre_devirt.applied > 0 || !pre_devirt.items.is_empty();
            touched.extend(pre_devirt.items.iter().cloned());
            devirt_out = Some(pre_devirt);
            changed
        });
        let pre_devirt = devirt_out.expect("invariant: mutate_batch closure ran");
        pre_dirty.extend(pre_devirt.items.iter().cloned());
        group.devirt.applied += pre_devirt.applied;
        group.devirt.items.extend(pre_devirt.items);
        group.witnesses_recorded += pre_devirt.witnesses_recorded;
        group.witnesses_failed += pre_devirt.witnesses_failed;
    }
    if allow_std_post_repr && ocx.passes.inline() && ctx.opts.is_optimized() {
        let mut drop_inlined = BTreeSet::new();
        funcs.mutate_batch(|func_map, touched| {
            let di = crate::profile::time("o.pre_drop_inline", || {
                crate::opt::drop_inline::run(
                    txn.table_mut(),
                    func_map,
                    live,
                    matches!(ctx.opts.profile(), Some(crate::opts::Profile::ReleaseSpeed)),
                )
            });
            let changed = !di.is_empty();
            touched.extend(di.iter().cloned());
            drop_inlined = di;
            changed
        });
        pre_dirty.extend(drop_inlined.iter().cloned());
        group.dce_items.extend(drop_inlined);
    }
    let mut graph = {
        let table = txn.table();
        let interns_map = collect_interns_map(table);
        let graph = AtEpoch::new(
            funcs.epoch(),
            crate::profile::time("o.callgraph_pre", || {
                callgraph::build(funcs.as_map(), &interns_map)
            }),
        );
        let options = effects::options_for_program(table, funcs.as_map());
        let summaries = crate::profile::time("o.effects_pre", || {
            effects::compute_with_options(
                funcs.as_map(),
                &interns_map,
                graph.expect_fresh(funcs.epoch(), "o.effects_pre.callgraph"),
                options,
            )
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
                InlineRoundState::new(txn.table(), live, ctx.opts)
            }),
            summaries: None,
            range_asserts: 0,
            range_comparisons: 0,
        },
    };
    let max_rounds = if speed_post_repr && ocx.passes.inline() && passes.multi_round_inline() {
        2
    } else {
        1
    };
    let mut prev_round: Option<InlineRoundSnapshot> = None;
    for round in 0..max_rounds {
        let (round_inline_applied, mut round_dirty, mut snapshot) = if ocx.passes.inline() {
            // `projection` cleanup at the end of a previous round does not alter call edges, so
            // `graph.as_conservative_stale()` remains exact for call-graph reachability.
            let (a, d, s) = active_cache.round_state.run_inline_round(
                InlineRoundTargets {
                    txn,
                    funcs,
                    group: &mut group,
                },
                &ocx,
                graph.as_conservative_stale(),
                prev_round.as_ref(),
            );
            (a, d, Some(s))
        } else {
            (0, BTreeSet::new(), None)
        };
        let (pruned_post_inline, round_devirt_applied, post_drop_inlined, post_dirty) =
            run_post_inline_passes(
                txn.table_mut(),
                funcs,
                PostInlineRoundInput {
                    ocx: &ocx,
                    inlined_callers: &round_dirty,
                    round_inline_applied,
                },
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

    let table = txn.table();
    let interns_map = collect_interns_map(table);
    // Recompute summaries directly after inline/devirt rewrites.
    let graph = AtEpoch::new(
        funcs.epoch(),
        crate::profile::time("o.callgraph_post", || {
            callgraph::build(funcs.as_map(), &interns_map)
        }),
    );
    let options = effects::options_for_program(table, funcs.as_map());
    let summaries = AtEpoch::new(
        funcs.epoch(),
        crate::profile::time("o.effects_post", || {
            effects::compute_with_options(
                funcs.as_map(),
                &interns_map,
                graph.expect_fresh(funcs.epoch(), "o.effects_post.callgraph"),
                options,
            )
        }),
    );
    let summaries_ref = summaries.expect_fresh(funcs.epoch(), "o.effects_post.summaries");
    group.summaries_validated = summaries_ref.len() as u32;
    group.summaries_top = summaries_ref.iter().filter(|(_, s)| s.is_top()).count() as u32;

    if ocx.passes.dce() {
        run_post_o_cleanup(
            funcs,
            PostOCleanupCx {
                table,
                interns_map: &interns_map,
                live,
                roots: ctx.opts.roots(),
                run_range: passes.ssa_range(),
                summaries: summaries.as_conservative_stale(),
                extra_deletable_when_unused,
            },
            &mut group,
            &mut active_cache,
        );
    }
    // The trailing DCE / range / invoke-prune steps above are strictly monotone (they only delete
    // dead calls, fold proven-safe checks, or strip unreachable unwind edges), so `summaries`
    // remains a sound effects upper bound stamped at the post-O `FuncTable` epoch.
    active_cache.summaries = Some(AtEpoch::new(funcs.epoch(), summaries.into_inner()));
    *cache = Some(active_cache);
    // The `MIRES_REPR_DEBUG_FUNC` precedent, for the group's rewrites.
    if let Some(filter) = crate::env::read_knob(crate::env::EnvKnob::ODebugFunc) {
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

struct PostOCleanupCx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    interns_map: &'a BTreeMap<JsName, &'a Interns>,
    live: &'a BTreeSet<JsName>,
    roots: &'a [String],
    run_range: bool,
    summaries: &'a Summaries,
    extra_deletable_when_unused: &'a BTreeSet<JsName>,
}

/// Monotone post-O cleanup: dead `RandomState` call removal, summary-driven pure-call DCE,
/// range-based invoke elision, and unreachable unwind-edge pruning.
fn run_post_o_cleanup(
    funcs: &mut FuncTable<PreAbi>,
    cx: PostOCleanupCx<'_>,
    group: &mut OGroup,
    active_cache: &mut OGroupCache,
) {
    let PostOCleanupCx {
        table,
        interns_map,
        live,
        roots,
        run_range,
        summaries,
        extra_deletable_when_unused,
    } = cx;
    if !extra_deletable_when_unused.is_empty() {
        let mut rs_dirty = BTreeSet::new();
        funcs.mutate_batch(|func_map, touched| {
            let d = crate::profile::time("o.random_state_dce", || {
                crate::plan::native_types::eliminate_dead_random_state_calls(
                    table,
                    func_map,
                    extra_deletable_when_unused,
                    &BTreeMap::new(),
                )
            });
            let changed = !d.is_empty();
            touched.extend(d.iter().cloned());
            rs_dirty = d;
            changed
        });
        group.dce_items.extend(rs_dirty.iter().cloned());
        active_cache.mark_dirty(rs_dirty);
    }
    let dce_dirty = crate::profile::time("o.summary_dce", || {
        run_summary_pure_call_dce(
            table,
            funcs,
            interns_map,
            summaries,
            extra_deletable_when_unused,
            group,
        )
    });
    active_cache.mark_dirty(dce_dirty);
    if run_range
        && funcs
            .as_map()
            .values()
            .any(|res| res.as_ref().is_ok_and(|f| f.has_invoke()))
    {
        let range_dirty = crate::profile::time("o.pre_prune_range", || {
            run_pre_prune_range(
                funcs,
                interns_map,
                Some(summaries),
                None,
                group,
                active_cache,
            )
        });
        active_cache.mark_dirty(range_dirty);
    }
    if funcs
        .as_map()
        .values()
        .any(|res| res.as_ref().is_ok_and(|f| f.has_invoke()))
    {
        let invokes_before = invoke_counts(funcs.as_map());
        let mut pruned_out = None;
        funcs.mutate_batch(|func_map, touched| {
            let pruned = crate::profile::time("o.prune_invoke_post", || {
                crate::opt::prune_invoke::run_checked(table, func_map, live, roots)
            });
            let modified = pruned.modified > 0;
            if modified {
                diff_pruned_invokes(&invokes_before, func_map, touched);
            }
            pruned_out = Some(pruned);
            modified
        });
        let pruned = pruned_out.expect("invariant: mutate_batch closure ran");
        group.witnesses_recorded += pruned.witnesses_recorded;
        group.witnesses_failed += pruned.witnesses_failed;
        if pruned.modified > 0 {
            let mut post_dirty = BTreeSet::new();
            diff_pruned_invokes(&invokes_before, funcs.as_map(), &mut post_dirty);
            active_cache.mark_dirty(post_dirty);
        }
    }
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

        let opts_off = Opts::default().with_minify(MinifyMode::Off);
        let opts_locals = Opts::default().with_minify(MinifyMode::Locals);
        let opts_all = Opts::default().with_minify(MinifyMode::All);

        let state_off = InlineRoundState::new(&table, &live, &opts_off);
        let state_locals = InlineRoundState::new(&table, &live, &opts_locals);
        let state_all = InlineRoundState::new(&table, &live, &opts_all);

        assert!(state_all.inline_renames.contains_key(item_name.as_str()));
        assert!(state_off.inline_renames.is_empty());
        assert!(state_locals.inline_renames.is_empty());
    }
}
