//! Per-caller site preparation, splicing, cost acceptance, and verification worker.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use rcgjs_object::index_vec::IndexVec;

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{Func, OpKind, PreAbi, RBlockId, ValueId, VerifiedFunc};

use super::super::cfg::Cfg;
use super::super::observed_carriers;
use super::cost::{BudgetTicket, CostModel, SiteCostInput};
use super::driver::{
    AcceptedUpdate, CallSiteAbi, CallerState, CallerWorkResult, ImportBackend, InlinedBatch,
    SiteLookup,
};
use super::eligibility::{
    bind_caller_location_param, bounded_iterator_step, callee_always_diverges,
    callee_is_inline_leaf, clean_candidate, cold_diverging_blocks, count_item_refs,
    is_optional_assert, rewrite_forwarded_track_caller, site_has_str_derived_byte_slice_arg,
    strip_unused_last_param, trivial_pure_leaf, try_import_assert_panic_dep,
    unused_caller_location, virtualizable, Criterion, SENTINEL_ASSERT_ORIGIN,
};
use super::remap::{InternsDelta, InternsPool, Metadata, UniverseKey};
use super::sites::SiteCollector;
use super::splice::splice;
use super::{
    debug_func_filter, is_repr_unlocking_sole_leaf, is_speed_tiny_exempt, InlineConfig,
    InlineDecline, InlineStats, Measurement, SameCalleeBatchCx, Site, SiteCapQuery,
    SpeedBatchOutcome, MIN_SITE_CHARGE, SHARED_CALLEE_FOOTPRINT, SPEED_CALLER_CAP,
    SPEED_COLD_DIVERGING_CALLER_CAP, SPEED_HOT_LOOP_CALLER_CAP, SPEED_INLINE_ALWAYS_FOOTPRINT,
    SPEED_INLINE_HINT_FOOTPRINT, SPEED_LOOP_CALLEE_FOOTPRINT, SPEED_REPR_SOLE_CALLEE_FOOTPRINT,
    SPEED_REPR_SOLE_CALLER_CAP, SPEED_SHARED_CALLEE_FOOTPRINT, SPEED_SMALL_SOLE_CALLER_CAP,
    SPEED_TRACK_CALLER_SHARED_FOOTPRINT, TRACK_CALLER_SHARED_FOOTPRINT,
};

/// Per-caller execution context shared by sequential runs and parallel wavefront workers.
pub(super) struct CallerWorker<'a, 'w, 'p> {
    pub(super) config: &'a InlineConfig<'a>,
    pub(super) sizes: &'a BTreeMap<JsName, u64>,
    pub(super) committed_universes: &'a BTreeSet<UniverseKey>,
    pub(super) recursive: &'a HashSet<JsName>,
    pub(super) base_mutual_callees: &'a BTreeSet<JsName>,
    pub(super) cost: CostModel,
    pub(super) backend: ImportBackend<'a, 'w, 'p>,
    pub(super) stats: InlineStats,
    pub(super) mutual_inlined: Vec<JsName>,
}

impl CallerWorker<'_, '_, '_> {
    #[inline]
    fn size_of(&self, lookup: SiteLookup<'_, '_>, name: &JsName) -> Option<u64> {
        lookup.size(self.sizes, name)
    }

    #[inline]
    fn is_cross_object(
        caller_universe: &Interns,
        lookup: SiteLookup<'_, '_>,
        callee: &JsName,
        provider: &Metadata<'_>,
    ) -> bool {
        let orig = lookup.orig_universe(callee).unwrap_or(provider.universe);
        !std::ptr::eq(caller_universe, orig)
    }

    #[inline]
    fn site_is_cold_diverging(
        state: &CallerState<'_, '_>,
        site: &Site,
        callee_func: &Func,
    ) -> bool {
        state.is_cold_diverging(site.block) || callee_always_diverges(callee_func)
    }

    #[inline]
    fn commit_ticket(&mut self, state: &mut CallerState<'_, '_>, ticket: BudgetTicket) {
        self.cost.commit_tracked(
            ticket,
            state.start_growth,
            &mut state.peak_budget_checked_delta,
        );
    }

    pub(super) fn measure_with_pool(
        &self,
        name: &JsName,
        func: &VerifiedFunc<PreAbi>,
        meta: &Metadata<'_>,
    ) -> Option<Measurement> {
        let view = Metadata {
            universe: meta.universe,
            interns: Cow::Borrowed(self.backend.caller_interns(meta)),
            origins: meta.origins.as_deref().map(Cow::Borrowed),
            header: meta.header,
            summary: meta.summary.as_deref().map(Cow::Borrowed),
        };
        (self.config.measure)(name, func, &view)
    }

    pub(super) fn collect_sites_silent(
        &self,
        caller: &JsName,
        func: &Func,
        caller_metadata: &Metadata<'_>,
        lookup: SiteLookup<'_, '_>,
    ) -> Vec<Site> {
        let collector = SiteCollector {
            config: self.config,
            policy: self.cost.policy,
            resolver: self.backend.resolver(caller_metadata),
            recursive: self.recursive,
            base_mutual_callees: self.base_mutual_callees,
            local_mutual_callees: &self.mutual_inlined,
        };
        collector.collect_sites(caller, func, caller_metadata, lookup, None)
    }

    fn order_sites_for_caller(
        &self,
        state: &CallerState<'_, '_>,
        sites: &[Site],
        processed: &[bool],
        lookup: SiteLookup<'_, '_>,
    ) -> (Vec<usize>, usize, usize) {
        // Back to front within each block, so an earlier splice never moves a later site in
        // the same block (splicing only splits `site.block` and appends new blocks). Under
        // speed-first mode, prioritize:
        //   Tier 0: hot loop blocks (repr-sole-bearing loop blocks first),
        //   Tier 1: cold blocks carrying `repr_sole_exempt` sites (so block-0 sole-caller
        //           aggregate helpers like `[u64; 16]` are never starved by regular cold sites),
        //   Tier 2: remaining cold blocks.
        // Every tier key is strictly per-block so within any block sites stay in descending `op`
        // order.
        let mut block_has_repr_sole: BTreeSet<RBlockId> = BTreeSet::new();
        if self.cost.is_speed() {
            for (idx, site) in sites.iter().enumerate() {
                if !processed[idx] && self.site_is_repr_sole_exempt(state, site, lookup) {
                    block_has_repr_sole.insert(site.block);
                }
            }
        }
        let mut site_order: Vec<usize> = (0..sites.len()).rev().collect();
        if self.cost.is_speed() {
            site_order.sort_by_key(|&idx| {
                let s = &sites[idx];
                let in_loop = state.is_looping(s.block);
                let has_repr = block_has_repr_sole.contains(&s.block);
                let tier = if in_loop {
                    0u8
                } else if has_repr {
                    1u8
                } else {
                    2u8
                };
                (
                    tier,
                    !has_repr,
                    std::cmp::Reverse(s.block),
                    std::cmp::Reverse(s.op),
                )
            });
        }
        let first_cold = if self.cost.is_speed() {
            site_order
                .iter()
                .position(|&idx| !state.is_looping(sites[idx].block))
                .unwrap_or(site_order.len())
        } else {
            0
        };
        let cold_regular_start = if self.cost.is_speed() {
            first_cold
                + site_order[first_cold..]
                    .iter()
                    .position(|&idx| !block_has_repr_sole.contains(&sites[idx].block))
                    .unwrap_or(site_order.len() - first_cold)
        } else {
            0
        };
        (site_order, first_cold, cold_regular_start)
    }

    pub(super) fn process_caller<'m>(
        mut self,
        caller: &JsName,
        func: &VerifiedFunc<PreAbi>,
        current_metadata: Metadata<'m>,
        sites: &[Site],
        lookup: SiteLookup<'_, 'm>,
    ) -> CallerWorkResult<'m> {
        let start_growth = self.cost.growth;
        let looping: IndexVec<RBlockId, bool> = IndexVec::from(Cfg::of(func).looping_blocks());
        let cold_diverging: IndexVec<RBlockId, bool> = cold_diverging_blocks(func, &looping);
        let criteria: Vec<Option<Criterion>> = sites
            .iter()
            .map(|site| self.qualifies_on(caller, func, &current_metadata, &looping, site, lookup))
            .collect();
        let mut processed = vec![false; sites.len()];
        let mut any_qualifies = false;
        for (idx, crit) in criteria.iter().enumerate() {
            if crit.is_none() {
                processed[idx] = true;
                self.stats.decline(InlineDecline::CostNoOpportunity);
            } else {
                any_qualifies = true;
            }
        }
        if !any_qualifies {
            return CallerWorkResult {
                accepted: None,
                entry_bytes: 0,
                net_growth_charged: 0,
                peak_budget_checked_delta: None,
                max_rejected_budget_delta: 0,
                stats: self.stats,
                mutual_inlined: self.mutual_inlined,
            };
        }
        let entry_bytes = match self.size_of(lookup, caller) {
            Some(bytes) => bytes,
            None => {
                // Ensure the baseline probe candidate is post-`clean_candidate` before calling
                // `measure`, matching all post-splice calls (`measure_inline_item_precleaned`).
                let table = &self.backend.caller_interns(&current_metadata).types;
                let cleaned = clean_candidate(func.as_func().clone(), table, None).ok();
                let probe_func = cleaned.as_ref().unwrap_or(func);
                match self.measure_with_pool(caller, probe_func, &current_metadata) {
                    Some((bytes, _)) => bytes,
                    None => {
                        return CallerWorkResult {
                            accepted: None,
                            entry_bytes: 0,
                            net_growth_charged: 0,
                            peak_budget_checked_delta: None,
                            max_rejected_budget_delta: 0,
                            stats: self.stats,
                            mutual_inlined: self.mutual_inlined,
                        };
                    }
                }
            }
        };
        let current = func.as_func().clone();
        let mut state = CallerState {
            caller,
            current,
            initial_metadata: current_metadata,
            entry_bytes,
            limit: self.cost.caller_limit(entry_bytes),
            looping,
            cold_diverging,
            probes: 0,
            start_growth,
            peak_budget_checked_delta: None,
            max_rejected_budget_delta: 0,
            accepted: None,
        };
        let (site_order, first_cold, cold_regular_start) =
            self.order_sites_for_caller(&state, sites, &processed, lookup);
        let mut batch_failed_callees: BTreeSet<JsName> = BTreeSet::new();
        let mut sole_full_batch_tried: BTreeSet<JsName> = BTreeSet::new();
        let empty_blocked = BTreeSet::new();
        // Under ReleaseSpeed, batch cap- and budget-exempt tiny leaf sites inside loops first,
        // then pack remaining `speed_budget_free` hot-loop leaf sites into headroom-bounded chunks
        // so giant parser loops inline in 1-2 probes instead of N serial probes.
        if self.cost.is_speed() && first_cold >= 2 {
            let mut hot_deferred = self.try_speed_exempt_batch(
                &mut state,
                sites,
                &site_order[..first_cold],
                &mut processed,
                lookup,
            );
            self.try_speed_hot_loop_leaf_batches(
                &mut state,
                sites,
                &site_order[..first_cold],
                &mut processed,
                &mut hot_deferred,
                lookup,
            );
        }
        // Process remaining hot loop sites with exact per-site / same-callee precision.
        for pos in 0..first_cold {
            let site_idx = site_order[pos];
            if processed[site_idx] {
                continue;
            }
            if self.try_same_callee_batch_at(
                &mut state,
                sites,
                &criteria,
                &site_order[pos..first_cold],
                SameCalleeBatchCx {
                    processed: &mut processed,
                    failed_callees: &mut batch_failed_callees,
                    sole_full_batch_tried: &mut sole_full_batch_tried,
                    pre_blocked_blocks: &empty_blocked,
                },
                lookup,
            ) {
                continue;
            }
            processed[site_idx] = true;
            let criterion = criteria[site_idx].expect("unprocessed site qualified");
            if self.try_inline_site(&mut state, &sites[site_idx], criterion, lookup) {
                sole_full_batch_tried.remove(&sites[site_idx].callee);
            }
        }
        // Under ReleaseSpeed, process `repr_sole_exempt`-bearing cold blocks ahead of regular cold
        // batches so sole-caller aggregate helpers (e.g. `[u64; 16]`) are never starved by earlier
        // cold blocks.
        for &site_idx in &site_order[first_cold..cold_regular_start] {
            if processed[site_idx] {
                continue;
            }
            processed[site_idx] = true;
            let criterion = criteria[site_idx].expect("unprocessed site qualified");
            if self.try_inline_site(&mut state, &sites[site_idx], criterion, lookup) {
                sole_full_batch_tried.remove(&sites[site_idx].callee);
            }
        }
        // Under ReleaseSpeed, resolve repeated cold callees first (committing or
        // fast-declining them in O(1) lowerings instead of bisecting heterogeneous chunks
        // full of one rejecting callee), then batch remaining heterogeneous cold sites.
        let cold_len = site_order.len().saturating_sub(cold_regular_start);
        if self.cost.is_speed() && cold_len >= 2 {
            let cold_slice = &site_order[cold_regular_start..];
            if cold_len >= 4 {
                let mut cold_counts: BTreeMap<&JsName, usize> = BTreeMap::new();
                for &idx in cold_slice {
                    if !processed[idx] {
                        *cold_counts.entry(&sites[idx].callee).or_default() += 1;
                    }
                }
                let mut pre_blocked: BTreeSet<RBlockId> = BTreeSet::new();
                for pos in 0..cold_slice.len() {
                    let site_idx = cold_slice[pos];
                    if processed[site_idx] {
                        continue;
                    }
                    let site = &sites[site_idx];
                    if !pre_blocked.contains(&site.block)
                        && cold_counts.get(&site.callee).copied().unwrap_or(0) >= 4
                        && self.try_same_callee_batch_at(
                            &mut state,
                            sites,
                            &criteria,
                            &cold_slice[pos..],
                            SameCalleeBatchCx {
                                processed: &mut processed,
                                failed_callees: &mut batch_failed_callees,
                                sole_full_batch_tried: &mut sole_full_batch_tried,
                                pre_blocked_blocks: &pre_blocked,
                            },
                            lookup,
                        )
                    {
                        continue;
                    }
                    if !processed[site_idx] {
                        pre_blocked.insert(site.block);
                    }
                }
            }
            self.try_speed_cold_batches(&mut state, sites, cold_slice, &mut processed, lookup);
        }
        for pos in cold_regular_start..site_order.len() {
            let site_idx = site_order[pos];
            if processed[site_idx] {
                continue;
            }
            if self.try_same_callee_batch_at(
                &mut state,
                sites,
                &criteria,
                &site_order[pos..],
                SameCalleeBatchCx {
                    processed: &mut processed,
                    failed_callees: &mut batch_failed_callees,
                    sole_full_batch_tried: &mut sole_full_batch_tried,
                    pre_blocked_blocks: &empty_blocked,
                },
                lookup,
            ) {
                continue;
            }
            processed[site_idx] = true;
            let criterion = criteria[site_idx].expect("unprocessed site qualified");
            if self.try_inline_site(&mut state, &sites[site_idx], criterion, lookup) {
                sole_full_batch_tried.remove(&sites[site_idx].callee);
            }
        }

        self.try_sole_caller_batches(&mut state, sites, &sole_full_batch_tried, lookup);

        CallerWorkResult {
            accepted: state.accepted,
            entry_bytes: state.entry_bytes,
            net_growth_charged: self.cost.growth - start_growth,
            peak_budget_checked_delta: state.peak_budget_checked_delta,
            max_rejected_budget_delta: state.max_rejected_budget_delta,
            stats: self.stats,
            mutual_inlined: self.mutual_inlined,
        }
    }

    /// Multi-site sole-caller batching: when a callee has `K > 1` sites in its sole referrer and
    /// intermediate sites left `removed == 0` with `net > 0`, tries splicing all remaining sites to
    /// that callee as one atomic transaction.
    pub(super) fn try_sole_caller_batches<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        sole_full_batch_tried: &BTreeSet<JsName>,
        lookup: SiteLookup<'_, 'm>,
    ) {
        let mut sole_site_counts: BTreeMap<JsName, usize> = BTreeMap::new();
        for site in sites {
            if !site.host_boundary
                && !sole_full_batch_tried.contains(&site.callee)
                && (self.config.sole_referrer)(&site.callee, state.caller)
            {
                *sole_site_counts.entry(site.callee.clone()).or_default() += 1;
            }
        }
        let batch_callees: Vec<JsName> = sole_site_counts
            .into_iter()
            .filter_map(|(callee, count)| (count > 1).then_some(callee))
            .collect();
        let sole_batch_limit = state.limit.max(16_384).saturating_add(512);
        if batch_callees.is_empty()
            || state.bytes() > sole_batch_limit
            || state.probe_budget_exhausted()
        {
            return;
        }
        if let Some(acc) = state.accepted.as_ref() {
            state.current = acc.func.as_func().clone();
        }
        let mut cached_sites =
            self.collect_sites_silent(state.caller, &state.current, state.metadata(), lookup);
        for (idx, callee) in batch_callees.iter().enumerate() {
            if state.bytes() > sole_batch_limit || state.probe_budget_exhausted() {
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
                continue;
            }
            let remaining: Vec<Site> = cached_sites
                .iter()
                .filter(|site| site.callee == *callee)
                .map(|site| Site {
                    block: site.block,
                    op: site.op,
                    callee: site.callee.clone(),
                    has_track_caller: site.has_track_caller,
                    host_boundary: site.host_boundary,
                })
                .collect();
            if remaining.len() <= 1
                || remaining.iter().any(|site| site.host_boundary)
                || count_item_refs(
                    &state.current,
                    self.backend.caller_interns(state.metadata()),
                    callee.as_str(),
                ) != remaining.len()
            {
                continue;
            }
            let Some(callee_func) = lookup.func(callee) else {
                continue;
            };
            if self.cost.is_speed()
                && state.bytes() > SPEED_COLD_DIVERGING_CALLER_CAP
                && (callee_always_diverges(callee_func)
                    || remaining
                        .iter()
                        .all(|site| state.is_cold_diverging(site.block)))
            {
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
                continue;
            }
            let Some(provider) = lookup.metadata(callee) else {
                continue;
            };
            match crate::profile::time("inline.sole_batch", || {
                self.try_inline_sole_caller_batch(
                    state,
                    callee,
                    &remaining,
                    callee_func,
                    provider,
                    lookup,
                )
            }) {
                Ok(batch) => {
                    self.stats.cross_object_applied += batch.cross_object;
                    let current = batch.candidate.as_func().clone();
                    state.record_accepted(AcceptedUpdate {
                        current,
                        func: batch.candidate,
                        metadata: batch.metadata,
                        bytes: batch.after_bytes,
                        refs: batch.refs,
                        sites_applied: batch.sites_applied,
                        used_pool_interns: batch.used_pool_interns,
                        inlined_non_leaf: !callee_is_inline_leaf(callee_func),
                    });
                    if idx + 1 < batch_callees.len() {
                        cached_sites = self.collect_sites_silent(
                            state.caller,
                            &state.current,
                            state.metadata(),
                            lookup,
                        );
                    }
                }
                Err(reason) => {
                    if reason == InlineDecline::CostRejected {
                        self.stats.declined_budget += 1;
                    }
                    self.stats.decline(reason);
                }
            }
        }
    }

    /// Under `ReleaseSpeed`, commits all cap- and budget-exempt `speed_tiny_exempt` sites in
    /// `slice_order` in one shot (bisecting only on rare verification failures), respecting
    /// same-block descending `op` ordering. Returns the blocks deferred by bisection.
    pub(super) fn try_speed_exempt_batch<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        slice_order: &[usize],
        processed: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
    ) -> BTreeSet<RBlockId> {
        let mut deferred_blocks: BTreeSet<RBlockId> = BTreeSet::new();
        if state.probe_budget_exhausted() {
            return deferred_blocks;
        }
        let exempt_headroom = state.speed_exempt_limit().saturating_sub(state.bytes());
        if exempt_headroom == 0 {
            return deferred_blocks;
        }
        let mut exempt: Vec<usize> = Vec::new();
        let mut blocked_blocks: BTreeSet<RBlockId> = BTreeSet::new();
        let mut est_bytes = 0u64;
        for &idx in slice_order {
            if processed[idx] {
                continue;
            }
            let site = &sites[idx];
            let cb = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
            let is_small_sole = state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                && cb <= 512
                && (self.config.sole_referrer)(&site.callee, state.caller);
            let ok_exempt = !site.host_boundary
                && !self.recursive.contains(&site.callee)
                && !blocked_blocks.contains(&site.block)
                && lookup.func(&site.callee).is_some_and(|cf| {
                    let cold_div_blocked = state.bytes().saturating_add(est_bytes)
                        > SPEED_COLD_DIVERGING_CALLER_CAP
                        && Self::site_is_cold_diverging(state, site, cf);
                    !cold_div_blocked
                        && (is_small_sole || is_speed_tiny_exempt(cf, cb, trivial_pure_leaf(cf)))
                });
            if ok_exempt && est_bytes.saturating_add(cb) <= exempt_headroom {
                est_bytes = est_bytes.saturating_add(cb);
                exempt.push(idx);
            } else {
                blocked_blocks.insert(site.block);
            }
        }
        if exempt.len() >= 2 {
            self.apply_speed_exempt_bisect(
                state,
                sites,
                &exempt,
                processed,
                &mut deferred_blocks,
                lookup,
            );
        }
        deferred_blocks
    }

    /// Under `ReleaseSpeed`, packs `speed_budget_free` hot-loop leaf sites (`in_loop &&
    /// callee_is_leaf && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT`) into headroom-bounded
    /// chunks against `state.limit.max(SPEED_HOT_LOOP_CALLER_CAP)` and commits each chunk in one
    /// probe (bisecting on overflow/failure).
    pub(super) fn try_speed_hot_loop_leaf_batches<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        hot_order: &[usize],
        processed: &mut [bool],
        deferred_blocks: &mut BTreeSet<RBlockId>,
        lookup: SiteLookup<'_, 'm>,
    ) {
        if state.probe_budget_exhausted() {
            return;
        }
        let max_hot_limit = state.limit.max(SPEED_HOT_LOOP_CALLER_CAP);
        if state.bytes() >= max_hot_limit {
            return;
        }
        let mut hot_leaves: Vec<usize> = Vec::new();
        {
            let mut blocked_blocks = deferred_blocks.clone();
            for &idx in hot_order {
                if processed[idx] {
                    continue;
                }
                let site = &sites[idx];
                let cb = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
                let ok_hot_leaf = !site.host_boundary
                    && !self.recursive.contains(&site.callee)
                    && !blocked_blocks.contains(&site.block)
                    && cb <= SPEED_LOOP_CALLEE_FOOTPRINT
                    && lookup
                        .func(&site.callee)
                        .is_some_and(|cf| callee_is_inline_leaf(cf) && !callee_always_diverges(cf))
                    && !self.site_is_repr_sole_exempt(state, site, lookup);
                if ok_hot_leaf {
                    hot_leaves.push(idx);
                } else {
                    blocked_blocks.insert(site.block);
                }
            }
        }
        if hot_leaves.len() < 2 {
            return;
        }
        let mut cursor = 0usize;
        while cursor < hot_leaves.len() {
            if state.probe_budget_exhausted() {
                break;
            }
            let headroom = max_hot_limit.saturating_sub(state.bytes());
            if headroom == 0 {
                break;
            }
            if deferred_blocks.contains(&sites[hot_leaves[cursor]].block) {
                cursor += 1;
                continue;
            }
            let mut end = cursor;
            let mut est = 0u64;
            while end < hot_leaves.len() && end - cursor < 64 {
                let s = &sites[hot_leaves[end]];
                if deferred_blocks.contains(&s.block) {
                    break;
                }
                let cb = self.size_of(lookup, &s.callee).unwrap_or(u64::MAX);
                if end > cursor
                    && sites[hot_leaves[end - 1]].block != s.block
                    && est.saturating_add(cb) > headroom
                {
                    break;
                }
                est = est.saturating_add(cb);
                end += 1;
            }
            let slice = &hot_leaves[cursor..end];
            if slice.len() >= 2 {
                self.apply_speed_hot_leaf_bisect(
                    state,
                    sites,
                    slice,
                    processed,
                    deferred_blocks,
                    lookup,
                );
            } else {
                for &idx in slice {
                    deferred_blocks.insert(sites[idx].block);
                }
            }
            cursor = end.max(cursor + 1);
        }
    }

    fn apply_speed_hot_leaf_bisect<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        slice: &[usize],
        processed: &mut [bool],
        deferred_blocks: &mut BTreeSet<RBlockId>,
        lookup: SiteLookup<'_, 'm>,
    ) {
        if slice.len() < 2
            || state.probe_budget_exhausted()
            || slice
                .iter()
                .any(|&idx| deferred_blocks.contains(&sites[idx].block))
        {
            for &idx in slice {
                deferred_blocks.insert(sites[idx].block);
            }
            return;
        }
        if matches!(
            self.try_commit_speed_slice(state, sites, slice, processed, lookup, false),
            SpeedBatchOutcome::Committed
        ) {
            return;
        }
        if slice.len() < 4 || state.probe_budget_exhausted() {
            for &idx in slice {
                deferred_blocks.insert(sites[idx].block);
            }
            return;
        }
        let mid = split_slice_mid(sites, slice);
        self.apply_speed_hot_leaf_bisect(
            state,
            sites,
            &slice[..mid],
            processed,
            deferred_blocks,
            lookup,
        );
        self.apply_speed_hot_leaf_bisect(
            state,
            sites,
            &slice[mid..],
            processed,
            deferred_blocks,
            lookup,
        );
    }

    /// Under `ReleaseSpeed`, batches cold sites in callers with `>= 2` cold sites: first commits
    /// all cap-exempt tiny leaf sites in one shot (bisecting only on rare verification failures),
    /// then packs non-exempt cold sites into headroom-bounded chunks and stops re-lowering once
    /// the caller's hard size cap is saturated.
    pub(super) fn try_speed_cold_batches<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        cold_order: &[usize],
        processed: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
    ) {
        // Phase 1: commit all cold `speed_tiny_exempt` sites (no caller-cap or global-budget
        // limit), respecting same-block descending `op` ordering.
        let mut deferred_blocks =
            self.try_speed_exempt_batch(state, sites, cold_order, processed, lookup);

        // Phase 2: pack remaining cold non-exempt sites into headroom-bounded chunks against the
        // exact upper bound on `size_limit` for any cold non-exempt site in `evaluate_site`.
        let mut cold_capped: Vec<usize> = Vec::new();
        {
            let mut blocked_blocks = deferred_blocks.clone();
            for &idx in cold_order {
                if processed[idx] {
                    continue;
                }
                let site = &sites[idx];
                let Some(callee_func) = lookup.func(&site.callee) else {
                    blocked_blocks.insert(site.block);
                    continue;
                };
                if site.host_boundary
                    || self.recursive.contains(&site.callee)
                    || blocked_blocks.contains(&site.block)
                    || (state.bytes() > SPEED_COLD_DIVERGING_CALLER_CAP
                        && Self::site_is_cold_diverging(state, site, callee_func))
                {
                    blocked_blocks.insert(site.block);
                    continue;
                }
                cold_capped.push(idx);
            }
        }
        if cold_capped.len() < 2 {
            return;
        }
        let max_cold_limit = state.limit.max(SPEED_HOT_LOOP_CALLER_CAP);
        let mut cursor = 0usize;
        let mut cap_saturated = state.bytes() > max_cold_limit.saturating_add(512);
        while cursor < cold_capped.len() {
            if state.probe_budget_exhausted() {
                for &idx in &cold_capped[cursor..] {
                    if self.site_is_repr_sole_exempt(state, &sites[idx], lookup) {
                        continue;
                    }
                    processed[idx] = true;
                    self.stats.declined_budget += 1;
                    self.stats.decline(InlineDecline::CostRejected);
                }
                break;
            }
            let headroom = max_cold_limit.saturating_sub(state.bytes());
            if cap_saturated {
                let idx = cold_capped[cursor];
                let cb = self.size_of(lookup, &sites[idx].callee).unwrap_or(u64::MAX);
                let is_small_sole = state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                    && cb <= 512
                    && (self.config.sole_referrer)(&sites[idx].callee, state.caller);
                let is_repr_sole = self.site_is_repr_sole_exempt(state, &sites[idx], lookup);
                if !is_small_sole && !is_repr_sole && cb > headroom.saturating_add(128) {
                    processed[idx] = true;
                    self.stats.declined_budget += 1;
                    self.stats.decline(InlineDecline::CostRejected);
                } else {
                    deferred_blocks.insert(sites[idx].block);
                }
                cursor += 1;
                continue;
            }
            if deferred_blocks.contains(&sites[cold_capped[cursor]].block) {
                cursor += 1;
                continue;
            }
            let first_cb = self
                .size_of(lookup, &sites[cold_capped[cursor]].callee)
                .unwrap_or(u64::MAX);
            if headroom == 0 || first_cb > headroom.saturating_add(128) {
                let mut end = cursor;
                while end < cold_capped.len() && end - cursor < 32 {
                    let s = &sites[cold_capped[end]];
                    let cb = self.size_of(lookup, &s.callee).unwrap_or(u64::MAX);
                    let is_small_sole = state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                        && cb <= 512
                        && (self.config.sole_referrer)(&s.callee, state.caller);
                    let is_repr_sole = self.site_is_repr_sole_exempt(state, s, lookup);
                    if deferred_blocks.contains(&s.block)
                        || is_small_sole
                        || is_repr_sole
                        || cb <= headroom.saturating_add(128)
                    {
                        break;
                    }
                    end += 1;
                }
                let slice = &cold_capped[cursor..end];
                if slice.len() >= 4 {
                    match self.try_commit_speed_slice(state, sites, slice, processed, lookup, false)
                    {
                        SpeedBatchOutcome::Committed => {}
                        SpeedBatchOutcome::CapOverflow => {
                            cap_saturated = true;
                            for &idx in slice {
                                processed[idx] = true;
                                self.stats.declined_budget += 1;
                                self.stats.decline(InlineDecline::CostRejected);
                            }
                        }
                        SpeedBatchOutcome::Failed => {
                            for &idx in slice {
                                deferred_blocks.insert(sites[idx].block);
                            }
                        }
                    }
                } else {
                    for &idx in slice {
                        deferred_blocks.insert(sites[idx].block);
                    }
                }
                cursor = end.max(cursor + 1);
                continue;
            }

            // Pack a chunk whose estimated callee bytes fit within `headroom`, keeping same-block
            // sites together so a failed prefix never leaves an earlier op unprocessed.
            let mut end = cursor;
            let mut est = 0u64;
            while end < cold_capped.len() && end - cursor < 64 {
                let s = &sites[cold_capped[end]];
                if deferred_blocks.contains(&s.block) {
                    break;
                }
                let cb = self.size_of(lookup, &s.callee).unwrap_or(u64::MAX);
                if end > cursor
                    && sites[cold_capped[end - 1]].block != s.block
                    && est.saturating_add(cb) > headroom
                {
                    break;
                }
                est = est.saturating_add(cb);
                end += 1;
            }
            let slice = &cold_capped[cursor..end];
            if slice.len() >= 2 {
                self.apply_speed_capped_bisect(
                    state,
                    sites,
                    slice,
                    processed,
                    &mut deferred_blocks,
                    &mut cap_saturated,
                    max_cold_limit,
                    lookup,
                );
            } else {
                for &idx in slice {
                    deferred_blocks.insert(sites[idx].block);
                }
            }
            cursor = end.max(cursor + 1);
        }
    }

    pub(super) fn apply_speed_exempt_bisect<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        slice: &[usize],
        processed: &mut [bool],
        deferred_blocks: &mut BTreeSet<RBlockId>,
        lookup: SiteLookup<'_, 'm>,
    ) {
        if slice.len() < 2
            || state.probe_budget_exhausted()
            || slice
                .iter()
                .any(|&idx| deferred_blocks.contains(&sites[idx].block))
        {
            for &idx in slice {
                deferred_blocks.insert(sites[idx].block);
            }
            return;
        }
        if matches!(
            self.try_commit_speed_slice(state, sites, slice, processed, lookup, true),
            SpeedBatchOutcome::Committed
        ) {
            return;
        }
        if slice.len() < 4 || state.probe_budget_exhausted() {
            for &idx in slice {
                deferred_blocks.insert(sites[idx].block);
            }
            return;
        }
        let mid = split_slice_mid(sites, slice);
        self.apply_speed_exempt_bisect(
            state,
            sites,
            &slice[..mid],
            processed,
            deferred_blocks,
            lookup,
        );
        self.apply_speed_exempt_bisect(
            state,
            sites,
            &slice[mid..],
            processed,
            deferred_blocks,
            lookup,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "recursive bisection shares mutable caller state, processed mask, and cap saturation flag"
    )]
    pub(super) fn apply_speed_capped_bisect<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        slice: &[usize],
        processed: &mut [bool],
        deferred_blocks: &mut BTreeSet<RBlockId>,
        cap_saturated: &mut bool,
        max_cold_limit: u64,
        lookup: SiteLookup<'_, 'm>,
    ) {
        if slice.len() < 2
            || state.probe_budget_exhausted()
            || slice
                .iter()
                .any(|&idx| deferred_blocks.contains(&sites[idx].block))
        {
            for &idx in slice {
                deferred_blocks.insert(sites[idx].block);
            }
            return;
        }
        match self.try_commit_speed_slice(state, sites, slice, processed, lookup, false) {
            SpeedBatchOutcome::Committed => return,
            SpeedBatchOutcome::CapOverflow => {
                let headroom = max_cold_limit.saturating_sub(state.bytes());
                if slice.iter().all(|&idx| {
                    let cb = self.size_of(lookup, &sites[idx].callee).unwrap_or(u64::MAX);
                    let is_small_sole = state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                        && cb <= 512
                        && (self.config.sole_referrer)(&sites[idx].callee, state.caller);
                    let is_repr_sole = self.site_is_repr_sole_exempt(state, &sites[idx], lookup);
                    !is_small_sole && !is_repr_sole && cb > headroom.saturating_add(128)
                }) {
                    *cap_saturated = true;
                    for &idx in slice {
                        processed[idx] = true;
                        self.stats.declined_budget += 1;
                        self.stats.decline(InlineDecline::CostRejected);
                    }
                    return;
                }
            }
            SpeedBatchOutcome::Failed => {}
        }
        if slice.len() < 4 || state.probe_budget_exhausted() {
            for &idx in slice {
                deferred_blocks.insert(sites[idx].block);
            }
            return;
        }
        let mid = split_slice_mid(sites, slice);
        self.apply_speed_capped_bisect(
            state,
            sites,
            &slice[..mid],
            processed,
            deferred_blocks,
            cap_saturated,
            max_cold_limit,
            lookup,
        );
        self.apply_speed_capped_bisect(
            state,
            sites,
            &slice[mid..],
            processed,
            deferred_blocks,
            cap_saturated,
            max_cold_limit,
            lookup,
        );
    }

    pub(super) fn try_commit_speed_slice<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        slice: &[usize],
        processed: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
        all_exempt: bool,
    ) -> SpeedBatchOutcome {
        let caller_uk = InternsPool::universe_key(state.metadata());
        let caller_universe = state.metadata().universe;
        let current_bytes = state.bytes();
        let mut trial_spliced = state.current.clone();
        let mut trial_meta = state.metadata().clone();
        let mut sentinel_origin: Option<OriginId> = None;
        let mut batch_used_pool = state.used_pool_interns();
        let mut sum_effective: u64 = 0;
        let mut all_tiny_leaf = true;
        let mut all_budget_free = true;
        let mut all_sole = true;
        let mut any_non_leaf = false;
        let mut cross_count = 0u32;
        let mut sole_callees: BTreeMap<JsName, u64> = BTreeMap::new();

        for &idx in slice {
            let site = &sites[idx];
            let Some(callee_func) = lookup.func(&site.callee) else {
                return SpeedBatchOutcome::Failed;
            };
            if self.cost.is_speed()
                && current_bytes > SPEED_COLD_DIVERGING_CALLER_CAP
                && Self::site_is_cold_diverging(state, site, callee_func)
            {
                return SpeedBatchOutcome::Failed;
            }
            let Some(provider) = lookup.metadata(&site.callee) else {
                return SpeedBatchOutcome::Failed;
            };
            let callee_bytes = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
            let is_sole = (self.config.sole_referrer)(&site.callee, state.caller);
            if is_sole {
                sole_callees
                    .entry(site.callee.clone())
                    .or_insert(callee_bytes);
            }
            all_sole &= is_sole && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT;
            let callee_is_leaf = callee_is_inline_leaf(callee_func);
            any_non_leaf |= !callee_is_leaf;
            let trivial_leaf = trivial_pure_leaf(callee_func);
            let speed_tiny_exempt = is_speed_tiny_exempt(callee_func, callee_bytes, trivial_leaf);
            let speed_hot_loop = state.is_looping(site.block)
                && callee_is_leaf
                && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT;
            let speed_tiny_leaf = speed_tiny_exempt
                || (callee_is_leaf
                    && (callee_bytes <= 180
                        || ((callee_func.sig.abi.inline.wants_inline() || site.has_track_caller)
                            && callee_bytes <= 384)));
            all_tiny_leaf &= speed_tiny_leaf;
            all_budget_free &= speed_tiny_leaf || speed_hot_loop;
            sum_effective = sum_effective.saturating_add(callee_bytes.saturating_add(96));

            let Some(call_op) = trial_spliced.blocks[site.block].op(site.op) else {
                return SpeedBatchOutcome::Failed;
            };
            let origin = call_op.origin;
            let (site_args_len, site_track_caller) = match &call_op.kind {
                OpKind::Call {
                    args, track_caller, ..
                } => (args.len(), *track_caller),
                _ => return SpeedBatchOutcome::Failed,
            };
            let site_abi = CallSiteAbi {
                args_len: site_args_len,
                caller_caller_location: trial_spliced.sig.abi.caller_location,
                track_caller: site_track_caller,
            };
            let Ok((prepared, next_meta, site_sentinel, site_cross)) =
                crate::profile::time("inline.prepare_callee", || {
                    self.prepare_callee_for_site(
                        &trial_meta,
                        provider,
                        lookup.delta(&site.callee),
                        callee_func,
                        origin,
                        site_abi,
                    )
                })
            else {
                return SpeedBatchOutcome::Failed;
            };
            batch_used_pool |= site_cross || self.committed_universes.contains(&caller_uk);
            cross_count += u32::from(Self::is_cross_object(
                caller_universe,
                lookup,
                &site.callee,
                provider,
            ));
            if sentinel_origin.is_none() {
                sentinel_origin = site_sentinel;
            }
            splice(&mut trial_spliced, site.block, site.op, &prepared);
            trial_meta = next_meta;
        }

        let max_growth_bound = current_bytes.saturating_add(sum_effective);
        let size_limit = if all_exempt {
            state
                .limit
                .max(SPEED_HOT_LOOP_CALLER_CAP)
                .max(max_growth_bound)
                .min(state.speed_exempt_limit())
        } else if all_budget_free {
            state.limit.max(SPEED_HOT_LOOP_CALLER_CAP)
        } else if all_sole {
            state.limit.max(SPEED_CALLER_CAP)
        } else {
            state.limit
        };

        let table = &self.backend.caller_interns(&trial_meta).types;
        if crate::profile::time("inline.splice_verify", || {
            trial_spliced
                .verify_carriers(table, observed_carriers(&trial_spliced))
                .is_err()
        }) {
            return SpeedBatchOutcome::Failed;
        }
        let Ok(candidate) = crate::profile::time("inline.clean_candidate", || {
            clean_candidate(trial_spliced.clone(), table, sentinel_origin)
        }) else {
            return SpeedBatchOutcome::Failed;
        };
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(state.caller, &candidate, &trial_meta)
        }) else {
            return SpeedBatchOutcome::Failed;
        };
        let removed: u64 = sole_callees
            .iter()
            .filter(|(callee, _)| !refs.contains(*callee))
            .map(|(_, bytes)| *bytes)
            .sum();
        let delta = after as i64 - current_bytes as i64;
        let net = delta.saturating_sub(removed.min(i64::MAX as u64) as i64);
        let charge = net.max(0);
        let ticket = self
            .cost
            .try_batch_ticket(charge, all_tiny_leaf, all_budget_free);
        let rej_delta = (self.cost.growth - state.start_growth) + charge;
        if ticket.is_none() {
            self.stats.hit_program_budget = true;
            state.record_rejected_budget_delta(rej_delta);
        } else if !all_budget_free && (after > size_limit || after > max_growth_bound) {
            state.record_rejected_budget_delta(rej_delta);
        }
        if after <= size_limit && after <= max_growth_bound {
            if let Some(ticket) = ticket {
                let count = slice.len() as u32;
                for &idx in slice {
                    processed[idx] = true;
                }
                self.commit_ticket(state, ticket);
                self.stats.cross_object_applied += cross_count;
                state.record_accepted(AcceptedUpdate {
                    current: trial_spliced,
                    func: candidate,
                    metadata: trial_meta,
                    bytes: after,
                    refs,
                    sites_applied: count,
                    used_pool_interns: batch_used_pool,
                    inlined_non_leaf: any_non_leaf,
                });
                return SpeedBatchOutcome::Committed;
            }
        }
        let max_cold_limit = state.limit.max(SPEED_HOT_LOOP_CALLER_CAP);
        if !all_exempt && after > max_cold_limit && after > current_bytes {
            SpeedBatchOutcome::CapOverflow
        } else {
            SpeedBatchOutcome::Failed
        }
    }

    /// Attempts atomic same-callee batch splicing when `remaining_order[0]` is part of a multi-site
    /// group calling the same non-recursive, non-host-boundary callee with no same-block ordering
    /// hazard. Returns `true` when `remaining_order[0]` was fully handled (committed or fast-declined).
    #[expect(
        clippy::too_many_lines,
        reason = "atomic batch collect, pre-check, splice, clean, measure, cost-check, and fast-decline"
    )]
    pub(super) fn try_same_callee_batch_at<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        criteria: &[Option<Criterion>],
        remaining_order: &[usize],
        batch_cx: SameCalleeBatchCx<'_>,
        lookup: SiteLookup<'_, 'm>,
    ) -> bool {
        let SameCalleeBatchCx {
            processed,
            failed_callees: batch_failed_callees,
            sole_full_batch_tried,
            pre_blocked_blocks,
        } = batch_cx;
        let first_idx = remaining_order[0];
        let first = &sites[first_idx];
        if first.host_boundary
            || self.recursive.contains(&first.callee)
            || batch_failed_callees.contains(&first.callee)
            || pre_blocked_blocks.contains(&first.block)
        {
            return false;
        }
        let callee = &first.callee;
        let is_sole = (self.config.sole_referrer)(callee, state.caller);
        let first_in_loop = state.is_looping(first.block);
        let mut blocked_blocks: BTreeSet<RBlockId> = pre_blocked_blocks.clone();
        let mut batch_indices: Vec<usize> = Vec::new();
        for &idx in remaining_order {
            if processed[idx] {
                continue;
            }
            let s = &sites[idx];
            let s_in_loop = state.is_looping(s.block);
            if s.callee != *callee || s.host_boundary || s_in_loop != first_in_loop {
                blocked_blocks.insert(s.block);
                continue;
            }
            if blocked_blocks.contains(&s.block) {
                continue;
            }
            batch_indices.push(idx);
        }
        let min_batch = if is_sole { 2 } else { 3 };
        if batch_indices.len() < min_batch {
            return false;
        }
        let Some(callee_func) = lookup.func(callee) else {
            return false;
        };
        let Some(provider) = lookup.metadata(callee) else {
            return false;
        };
        let callee_bytes = self.size_of(lookup, callee).unwrap_or(u64::MAX);
        let trivial_leaf = trivial_pure_leaf(callee_func);
        let all_cold_diverging = callee_always_diverges(callee_func)
            || batch_indices
                .iter()
                .all(|&idx| state.is_cold_diverging(sites[idx].block));
        // Fast pre-splice cap and probe-budget check matching `evaluate_site`: reject the
        // entire same-callee batch in O(1) without cloning/lowering oversized callers.
        let all_track_caller = batch_indices.iter().all(|&idx| sites[idx].has_track_caller);
        let blocked_by_cap = self.site_blocked_by_cap(
            state,
            &SiteCapQuery {
                callee_func,
                callee_bytes,
                is_sole,
                in_loop: first_in_loop,
                has_track_caller: all_track_caller,
                trivial_leaf,
                repr_sole_exempt: false,
                cold_diverging: all_cold_diverging,
            },
        );
        if blocked_by_cap || state.probe_budget_exhausted() {
            for &idx in &batch_indices {
                processed[idx] = true;
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
            }
            return true;
        }
        let caller_uk = InternsPool::universe_key(state.metadata());
        let caller_universe = state.metadata().universe;
        let current_bytes = state.bytes();
        let mut trial_spliced = state.current.clone();
        let mut trial_meta = state.metadata().clone();
        let mut sentinel_origin: Option<OriginId> = None;
        let mut batch_used_pool = state.used_pool_interns();
        for &idx in &batch_indices {
            let site = &sites[idx];
            let Some(call_op) = trial_spliced.blocks[site.block].op(site.op) else {
                batch_failed_callees.insert(callee.clone());
                return false;
            };
            let origin = call_op.origin;
            let (site_args_len, site_track_caller) = match &call_op.kind {
                OpKind::Call {
                    args, track_caller, ..
                } => (args.len(), *track_caller),
                _ => {
                    batch_failed_callees.insert(callee.clone());
                    return false;
                }
            };
            let site_abi = CallSiteAbi {
                args_len: site_args_len,
                caller_caller_location: trial_spliced.sig.abi.caller_location,
                track_caller: site_track_caller,
            };
            let Ok((prepared, next_meta, site_sentinel, site_cross)) =
                crate::profile::time("inline.prepare_callee", || {
                    self.prepare_callee_for_site(
                        &trial_meta,
                        provider,
                        lookup.delta(callee),
                        callee_func,
                        origin,
                        site_abi,
                    )
                })
            else {
                batch_failed_callees.insert(callee.clone());
                return false;
            };
            batch_used_pool |= site_cross || self.committed_universes.contains(&caller_uk);
            if sentinel_origin.is_none() {
                sentinel_origin = site_sentinel;
            }
            splice(&mut trial_spliced, site.block, site.op, &prepared);
            trial_meta = next_meta;
        }
        let table = &self.backend.caller_interns(&trial_meta).types;
        let splice_ok = crate::profile::time("inline.splice_verify", || {
            trial_spliced
                .verify_carriers(table, observed_carriers(&trial_spliced))
                .is_ok()
        });
        if !splice_ok {
            batch_failed_callees.insert(callee.clone());
            return false;
        }
        let Ok(candidate) = crate::profile::time("inline.clean_candidate", || {
            clean_candidate(trial_spliced.clone(), table, sentinel_origin)
        }) else {
            batch_failed_callees.insert(callee.clone());
            return false;
        };
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(state.caller, &candidate, &trial_meta)
        }) else {
            batch_failed_callees.insert(callee.clone());
            return false;
        };
        let delta = after as i64 - current_bytes as i64;
        let removed = if is_sole && !refs.contains(callee) {
            callee_bytes
        } else {
            0
        };
        let net = delta.saturating_sub(removed.min(i64::MAX as u64) as i64);
        let k = batch_indices.len() as u64;
        let per_site_cap = if self.cost.is_speed() {
            callee_bytes.saturating_add(96)
        } else {
            callee_bytes
        };
        let max_growth_bound = current_bytes.saturating_add(k.saturating_mul(per_site_cap));
        let batch_ticket = if self.cost.is_speed() {
            let callee_is_leaf = callee_is_inline_leaf(callee_func);
            let all_track_caller = batch_indices.iter().all(|&idx| sites[idx].has_track_caller);
            let speed_tiny_exempt = is_speed_tiny_exempt(callee_func, callee_bytes, trivial_leaf);
            let speed_hot_loop =
                first_in_loop && callee_is_leaf && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT;
            let speed_tiny_leaf = speed_tiny_exempt
                || (callee_is_leaf
                    && (callee_bytes <= 180
                        || ((callee_func.sig.abi.inline.wants_inline() || all_track_caller)
                            && callee_bytes <= 384)));
            let speed_budget_free = speed_hot_loop || speed_tiny_leaf;
            let size_limit = if speed_tiny_exempt {
                state
                    .limit
                    .max(SPEED_HOT_LOOP_CALLER_CAP)
                    .max(max_growth_bound)
            } else if speed_budget_free {
                state.limit.max(SPEED_HOT_LOOP_CALLER_CAP)
            } else if is_sole && (net <= 0 || callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT) {
                state.limit.max(SPEED_CALLER_CAP)
            } else {
                state.limit
            };
            let charge = net.max(0);
            let ticket = self
                .cost
                .try_batch_ticket(charge, speed_tiny_leaf, speed_budget_free);
            let rej_delta = (self.cost.growth - state.start_growth) + charge;
            if ticket.is_none() {
                self.stats.hit_program_budget = true;
                state.record_rejected_budget_delta(rej_delta);
            } else if !speed_budget_free && (after > size_limit || after > max_growth_bound) {
                state.record_rejected_budget_delta(rej_delta);
            }
            if after <= size_limit && after <= max_growth_bound {
                ticket
            } else {
                None
            }
        } else {
            let size_limit = if is_sole && net <= 0 {
                state.limit.max(16_384)
            } else {
                state.limit
            };
            if net <= 0 && after <= size_limit && after <= max_growth_bound {
                self.cost.try_batch_ticket(0, true, true)
            } else {
                None
            }
        };
        if let Some(ticket) = batch_ticket {
            let count = batch_indices.len() as u32;
            let cross = count
                * u32::from(Self::is_cross_object(
                    caller_universe,
                    lookup,
                    callee,
                    provider,
                ));
            for &idx in &batch_indices {
                processed[idx] = true;
            }
            self.commit_ticket(state, ticket);
            self.stats.cross_object_applied += cross;
            state.record_accepted(AcceptedUpdate {
                current: trial_spliced,
                func: candidate,
                metadata: trial_meta,
                bytes: after,
                refs,
                sites_applied: count,
                used_pool_interns: batch_used_pool,
                inlined_non_leaf: !callee_is_inline_leaf(callee_func),
            });
            return true;
        }

        // If this batch already evaluated ALL remaining references to a sole-caller callee and
        // violated `try_inline_sole_caller_batch`'s acceptance rule, skip re-probing it at the
        // end of `process_caller`.
        if is_sole
            && (net > 0
                || after > state.limit.max(16_384)
                || after > current_bytes.saturating_add(callee_bytes))
            && count_item_refs(
                &state.current,
                self.backend.caller_interns(state.metadata()),
                callee.as_str(),
            ) == batch_indices.len()
        {
            sole_full_batch_tried.insert(callee.clone());
        }

        // Batch grew: for large cold callers with many calls to a growing callee, probe one
        // representative site; if it also fails cost rejection, avoid re-lowering the entire
        // giant caller O(K) times.
        batch_failed_callees.insert(callee.clone());
        let allow_fast_decline = if self.cost.is_speed() {
            !first_in_loop
                && !is_speed_tiny_exempt(callee_func, callee_bytes, trivial_leaf)
                && batch_indices.len() >= 4
                && state.current.blocks.len() >= 32
                && delta > 0
        } else {
            !is_sole
                && !first_in_loop
                && !trivial_leaf
                && callee_bytes > 36
                && batch_indices.len() >= 4
                && state.current.blocks.len() >= 64
                && delta > 0
        };
        if allow_fast_decline {
            let before_applied = state.applied_here();
            processed[first_idx] = true;
            let criterion = criteria[first_idx].expect("batch head site qualified");
            if self.try_inline_site(state, first, criterion, lookup) {
                sole_full_batch_tried.remove(callee);
            }
            if state.applied_here() == before_applied {
                for &idx in &batch_indices[1..] {
                    processed[idx] = true;
                    self.stats.declined_budget += 1;
                    self.stats.decline(InlineDecline::CostRejected);
                }
            }
            return true;
        }
        false
    }

    /// Whether `site` is a non-recursive, single-callsite (`call_count == 1`), sole-caller small
    /// leaf returning an indirect fixed-size scalar array or small scalar struct/tuple under
    /// `ReleaseSpeed`, eligible to bypass `SPEED_SMALL_SOLE_CALLER_CAP` up to
    /// [`SPEED_REPR_SOLE_CALLER_CAP`].
    pub(super) fn site_is_repr_sole_exempt(
        &self,
        state: &CallerState<'_, '_>,
        site: &Site,
        lookup: SiteLookup<'_, '_>,
    ) -> bool {
        if !self.cost.is_speed()
            || site.host_boundary
            || self.recursive.contains(&site.callee)
            || state.bytes() > SPEED_REPR_SOLE_CALLER_CAP
        {
            return false;
        }
        let callee_bytes = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
        if callee_bytes > SPEED_REPR_SOLE_CALLEE_FOOTPRINT
            || !(self.config.sole_referrer)(&site.callee, state.caller)
        {
            return false;
        }
        let (Some(callee_func), Some(provider)) =
            (lookup.func(&site.callee), lookup.metadata(&site.callee))
        else {
            return false;
        };
        is_repr_unlocking_sole_leaf(
            callee_func,
            self.backend
                .callee_view(provider, lookup.delta(&site.callee))
                .base_types(),
        ) && count_item_refs(
            &state.current,
            self.backend.caller_interns(state.metadata()),
            site.callee.as_str(),
        ) == 1
    }

    /// Exact pre-splice size-cap check matching [`CostModel::evaluate_site`], rejecting oversized
    /// sites before cloning, cleaning, and lowering the caller.
    pub(super) fn site_blocked_by_cap(
        &self,
        state: &CallerState<'_, '_>,
        q: &SiteCapQuery<'_>,
    ) -> bool {
        let speed = self.cost.is_speed();
        let current_bytes = state.bytes();
        if speed && q.cold_diverging && current_bytes > SPEED_COLD_DIVERGING_CALLER_CAP {
            return true;
        }
        if speed && q.repr_sole_exempt {
            return current_bytes > SPEED_REPR_SOLE_CALLER_CAP;
        }
        let speed_tiny_exempt =
            speed && is_speed_tiny_exempt(q.callee_func, q.callee_bytes, q.trivial_leaf);
        let small_sole_exempt = speed
            && q.is_sole
            && q.callee_bytes <= 512
            && current_bytes <= SPEED_SMALL_SOLE_CALLER_CAP;
        if speed_tiny_exempt || small_sole_exempt {
            return current_bytes > state.speed_exempt_limit();
        }
        let max_size_limit = if speed {
            let callee_is_leaf = callee_is_inline_leaf(q.callee_func);
            let speed_hot_loop =
                q.in_loop && callee_is_leaf && q.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT;
            let speed_tiny_leaf = callee_is_leaf
                && (q.callee_bytes <= 180
                    || ((q.callee_func.sig.abi.inline.wants_inline() || q.has_track_caller)
                        && q.callee_bytes <= 384));
            let speed_sole_loop = q.is_sole
                && ((q.in_loop && q.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT)
                    || (self.recursive.contains(state.caller) && q.callee_bytes <= 1_024));
            if speed_hot_loop || speed_tiny_leaf || speed_sole_loop {
                state.limit.max(SPEED_HOT_LOOP_CALLER_CAP)
            } else if q.is_sole {
                state.limit.max(SPEED_CALLER_CAP)
            } else {
                state.limit
            }
        } else if q.is_sole {
            state.limit.max(16_384)
        } else {
            state.limit
        };
        current_bytes > max_size_limit.saturating_add(512)
    }

    /// Evaluates, splices, cleans, measures, and cost-checks one candidate call site.
    ///
    /// Leaves `state` untouched on any decline so no manual rollback is needed. Returns `true`
    /// iff the site was accepted and committed.
    pub(super) fn try_inline_site<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        site: &Site,
        criterion: Criterion,
        lookup: SiteLookup<'_, 'm>,
    ) -> bool {
        let is_sole = (self.config.sole_referrer)(&site.callee, state.caller);
        if site.host_boundary
            && count_item_refs(
                &state.current,
                self.backend.caller_interns(state.metadata()),
                site.callee.as_str(),
            ) != 1
        {
            self.stats.decline(InlineDecline::HostBoundary);
            return false;
        }
        let Some(callee_func) = lookup.func(&site.callee) else {
            return false;
        };
        let callee_bytes = self.size_of(lookup, &site.callee).unwrap_or(u64::MAX);
        let trivial_leaf = trivial_pure_leaf(callee_func);
        let in_loop = state.is_looping(site.block);
        let cold_diverging = Self::site_is_cold_diverging(state, site, callee_func);
        let repr_sole_exempt =
            !cold_diverging && self.site_is_repr_sole_exempt(state, site, lookup);
        // Fast pre-splice cap and probe-budget check: if this site is over the exact
        // `size_limit` `evaluate_site` can grant (leaving 512 B headroom in case constant folding
        // shrinks the caller below the cap), or if a large caller exhausted its probe budget
        // (exempting `repr_sole_exempt` sites), reject immediately without cloning, cleaning,
        // lowering, and pretty-printing the caller.
        let over_cap = self.site_blocked_by_cap(
            state,
            &SiteCapQuery {
                callee_func,
                callee_bytes,
                is_sole,
                in_loop,
                has_track_caller: site.has_track_caller,
                trivial_leaf,
                repr_sole_exempt,
                cold_diverging,
            },
        );
        if over_cap || (!repr_sole_exempt && state.probe_budget_exhausted()) {
            self.stats.declined_budget += 1;
            self.stats.decline(InlineDecline::CostRejected);
            return false;
        }
        let iterator_step = lookup.metadata(&site.callee).is_some_and(|meta| {
            bounded_iterator_step(
                callee_func,
                self.backend
                    .callee_view(meta, lookup.delta(&site.callee))
                    .base_types(),
            )
        });
        let Some(provider) = lookup.metadata(&site.callee) else {
            return false;
        };
        let Some(call_op) = state.current.blocks[site.block].op(site.op) else {
            return false;
        };
        let origin = call_op.origin;
        let (site_args_len, site_track_caller) = match &call_op.kind {
            OpKind::Call {
                args, track_caller, ..
            } => (args.len(), *track_caller),
            _ => return false,
        };
        let site_abi = CallSiteAbi {
            args_len: site_args_len,
            caller_caller_location: state.current.sig.abi.caller_location,
            track_caller: site_track_caller,
        };
        let (callee_func, imported, sentinel_assert_origin, cross_universe) =
            match crate::profile::time("inline.prepare_callee", || {
                self.prepare_callee_for_site(
                    state.metadata(),
                    provider,
                    lookup.delta(&site.callee),
                    callee_func,
                    origin,
                    site_abi,
                )
            }) {
                Ok(value) => value,
                Err(reason) => {
                    self.stats.decline(reason);
                    return false;
                }
            };
        let table = &self.backend.caller_interns(&imported).types;
        let mut spliced = state.current.clone();
        let splice_ok = crate::profile::time("inline.splice_verify", || {
            splice(&mut spliced, site.block, site.op, &callee_func);
            spliced
                .verify_carriers(table, observed_carriers(&spliced))
                .is_ok()
        });
        if !splice_ok {
            self.stats.decline(InlineDecline::SpliceInvalid);
            return false;
        }
        // Clean a clone so the remaining collected sites keep their block/op positions.
        // Price and retain the same verified shape, including merges, cell unboxing, and DCE cleanup.
        let candidate = match crate::profile::time("inline.clean_candidate", || {
            clean_candidate(spliced.clone(), table, sentinel_assert_origin)
        }) {
            Ok(candidate) => candidate,
            Err(reason) => {
                self.stats.decline(reason);
                return false;
            }
        };
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(state.caller, &candidate, &imported)
        }) else {
            self.stats.decline(InlineDecline::CostUnavailable);
            return false;
        };
        if site.host_boundary && refs.contains(&site.callee) {
            self.stats.decline(InlineDecline::HostBoundary);
            return false;
        }
        // The sole-referrer oracle excludes public and explicitly rooted items. Credit deletion
        // only after the emitted caller also lost every reference to the callee, including
        // function-pointer constants and retained indirect uses in this caller.
        let removed = if is_sole && !refs.contains(&site.callee) {
            self.size_of(lookup, &site.callee).unwrap_or_default()
        } else {
            0
        };
        let current_bytes = state.bytes();
        let ticket = match self.cost.evaluate_site(&SiteCostInput {
            caller: state.caller,
            site,
            criterion,
            is_sole,
            caller_recursive: self.recursive.contains(state.caller),
            in_loop: state.is_looping(site.block),
            limit: state.limit,
            bytes: current_bytes,
            after,
            callee_bytes,
            removed,
            trivial_leaf,
            iterator_step,
            repr_sole_exempt: repr_sole_exempt && !refs.contains(&site.callee),
            cold_diverging,
            callee_func: &callee_func,
        }) {
            Ok(ticket) => ticket,
            Err(reason) => {
                // `cost.budget`: the whole site is reverted, never a partial inline.
                let delta = after as i64 - current_bytes as i64;
                let rej_delta =
                    (self.cost.growth - state.start_growth) + delta.max(MIN_SITE_CHARGE);
                state.record_rejected_budget_delta(rej_delta);
                if self.cost.growth + delta.max(MIN_SITE_CHARGE) > self.cost.budget as i64 {
                    self.stats.hit_program_budget = true;
                }
                self.stats.declined_budget += 1;
                self.stats.decline(reason);
                return false;
            }
        };
        self.commit_ticket(state, ticket);
        if self.recursive.contains(&site.callee) {
            self.mutual_inlined.push(site.callee.clone());
        }
        self.stats.cross_object_applied += u32::from(Self::is_cross_object(
            state.metadata().universe,
            lookup,
            &site.callee,
            provider,
        ));
        let caller_uk = InternsPool::universe_key(state.metadata());
        let used_pool = cross_universe || self.committed_universes.contains(&caller_uk);
        state.record_accepted(AcceptedUpdate {
            current: spliced,
            func: candidate,
            metadata: imported,
            bytes: after,
            refs,
            sites_applied: 1,
            used_pool_interns: used_pool,
            inlined_non_leaf: !callee_is_inline_leaf(&callee_func),
        });
        true
    }

    /// Atomically splices all `remaining` sites of sole-caller `callee` into a cloned trial copy
    /// of `state`, returning [`InlinedBatch`] only if verification, cleanup, and cost all pass.
    pub(super) fn try_inline_sole_caller_batch<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        callee: &JsName,
        remaining: &[Site],
        callee_func: &Func,
        provider: &Metadata<'m>,
        lookup: SiteLookup<'_, 'm>,
    ) -> Result<InlinedBatch<'m>, InlineDecline> {
        let callee_bytes = self.size_of(lookup, callee).unwrap_or(u64::MAX);
        let current_bytes = state.bytes();
        let caller_universe = state.metadata().universe;
        let mut trial_func = state.current.clone();
        let mut trial_meta = state.metadata().clone();
        let mut sentinel_origin: Option<OriginId> = None;
        let caller_uk = InternsPool::universe_key(state.metadata());
        let mut batch_used_pool = state.used_pool_interns();

        for site in remaining.iter().rev() {
            let Some(call_op) = trial_func.blocks[site.block].op(site.op) else {
                return Err(InlineDecline::SpliceInvalid);
            };
            let origin = call_op.origin;
            let (site_args_len, site_track_caller) = match &call_op.kind {
                OpKind::Call {
                    args, track_caller, ..
                } => (args.len(), *track_caller),
                _ => return Err(InlineDecline::SpliceInvalid),
            };
            let site_abi = CallSiteAbi {
                args_len: site_args_len,
                caller_caller_location: trial_func.sig.abi.caller_location,
                track_caller: site_track_caller,
            };
            let (prepared, next_meta, site_sentinel, site_cross) = self.prepare_callee_for_site(
                &trial_meta,
                provider,
                lookup.delta(callee),
                callee_func,
                origin,
                site_abi,
            )?;
            batch_used_pool |= site_cross || self.committed_universes.contains(&caller_uk);
            if sentinel_origin.is_none() {
                sentinel_origin = site_sentinel;
            }
            splice(&mut trial_func, site.block, site.op, &prepared);
            trial_meta = next_meta;
        }
        if trial_func
            .verify_carriers(
                &self.backend.caller_interns(&trial_meta).types,
                observed_carriers(&trial_func),
            )
            .is_err()
        {
            return Err(InlineDecline::SpliceInvalid);
        }

        let candidate = clean_candidate(
            trial_func,
            &self.backend.caller_interns(&trial_meta).types,
            sentinel_origin,
        )?;
        state.probes = state.probes.saturating_add(1);
        let (after, refs) = self
            .measure_with_pool(state.caller, &candidate, &trial_meta)
            .ok_or(InlineDecline::CostUnavailable)?;
        let delta = after as i64 - current_bytes as i64;
        let removed = if !refs.contains(callee) {
            callee_bytes
        } else {
            0
        };
        let net = delta.saturating_sub(removed.min(i64::MAX as u64) as i64);
        let size_limit = state.limit.max(16_384);
        if debug_func_filter().is_some_and(|filter| state.caller.as_str().contains(filter)) {
            eprintln!(
                "inline-batch {:?} <- {callee:?} ({} sites): before={current_bytes}, after={after}, callee={callee_bytes}, delta={delta}, removed={removed}, net={net}, limit={size_limit}",
                state.caller,
                remaining.len(),
            );
        }
        if net > 0 || after > size_limit || after > current_bytes.saturating_add(callee_bytes) {
            return Err(InlineDecline::CostRejected);
        }
        let cross_object = (remaining.len() as u32)
            * u32::from(Self::is_cross_object(
                caller_universe,
                lookup,
                callee,
                provider,
            ));
        Ok(InlinedBatch {
            candidate,
            metadata: trial_meta,
            after_bytes: after,
            refs,
            sites_applied: remaining.len() as u32,
            cross_object,
            used_pool_interns: batch_used_pool,
        })
    }

    /// Prepares an imported callee for splicing at a call site, resolving any `#[track_caller]`
    /// location substitution, importing panic lang-item dependencies for non-optional `Assert` ops
    /// into the caller's summary when unambiguous, and tagging any still-unresolved callee `Assert`
    /// ops with a sentinel origin so any assert surviving DCE rejects inlining.
    pub(super) fn prepare_callee_for_site<'m>(
        &mut self,
        current_metadata: &Metadata<'m>,
        provider: &Metadata<'_>,
        provider_delta: Option<&InternsDelta>,
        callee_func: &Func,
        origin: OriginId,
        site_abi: CallSiteAbi,
    ) -> Result<(Func, Metadata<'m>, Option<OriginId>, bool), InlineDecline> {
        let (mut callee_func, mut imported, cross_universe) = self.backend.import(
            current_metadata,
            provider,
            provider_delta,
            callee_func,
            origin,
        )?;
        let mut sentinel_assert_origin = None;
        if callee_func.sig.abi.caller_location
            && callee_func.params().len() == site_abi.args_len + 1
        {
            for block in &mut callee_func.blocks {
                for mut op in block.all_ops_mut() {
                    let needs_sentinel = match &op.kind {
                        OpKind::Assert { msg, .. } if !is_optional_assert(&op.kind) => {
                            !try_import_assert_panic_dep(&mut imported, provider, msg)
                        }
                        _ => false,
                    };
                    if needs_sentinel {
                        *op.origin_mut() = SENTINEL_ASSERT_ORIGIN;
                        sentinel_assert_origin = Some(SENTINEL_ASSERT_ORIGIN);
                    }
                }
            }
            if let Some(site_fact) = site_abi.track_caller.site() {
                let imported_interns = self.backend.caller_interns(&imported);
                rewrite_forwarded_track_caller(
                    &mut callee_func,
                    site_fact,
                    self.config.items,
                    imported_interns,
                );
                if !unused_caller_location(&callee_func) {
                    bind_caller_location_param(
                        &mut callee_func,
                        site_fact,
                        imported_interns,
                        origin,
                    )?;
                }
            }
            strip_unused_last_param(&mut callee_func);
        } else {
            for block in &callee_func.blocks {
                for op in block.all_ops() {
                    if let OpKind::Assert { msg, .. } = &op.kind {
                        if !is_optional_assert(&op.kind) {
                            let _ = try_import_assert_panic_dep(&mut imported, provider, msg);
                        }
                    }
                }
            }
        }
        Ok((
            callee_func,
            imported,
            sentinel_assert_origin,
            cross_universe,
        ))
    }

    /// The criterion one located site meets, if any (the checks that need the graph and interns
    /// were made when the site was collected). The loop shape is checked first: it is the one that
    /// may grow, so a site meeting it and a size criterion keeps the wider allowance.
    pub(super) fn qualifies_on(
        &self,
        caller: &JsName,
        func: &Func,
        metadata: &Metadata<'_>,
        looping: &IndexVec<RBlockId, bool>,
        site: &Site,
        lookup: SiteLookup<'_, '_>,
    ) -> Option<Criterion> {
        let callee = &site.callee;
        let table = &self.backend.caller_interns(metadata).types;
        let speed = self.cost.is_speed();
        if site.host_boundary {
            return (self.config.sole_referrer)(callee, caller).then_some(Criterion::SoleCaller);
        }
        let callee_bytes = self.size_of(lookup, callee).unwrap_or(u64::MAX);
        if speed {
            // Check loop sites BEFORE `#[inline]` hints so hot-loop helpers (e.g. `Ord::min`,
            // `Vec::len`, `Vec::index`, `Range::into_iter`, `compare$closure_1`) receive the wider
            // `LoopVirtualizable` budget and slack instead of being shadowed by `InlineHint`.
            if looping.get(site.block).copied().unwrap_or(false)
                && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT
            {
                return Some(Criterion::LoopVirtualizable);
            }
            if let Some(callee_func) = lookup.func(callee) {
                if (callee_func.sig.abi.inline.is_always()
                    && callee_bytes <= SPEED_INLINE_ALWAYS_FOOTPRINT)
                    || (callee_func.sig.abi.inline.is_hint()
                        && callee_bytes <= SPEED_INLINE_HINT_FOOTPRINT)
                {
                    return Some(Criterion::InlineHint);
                }
            }
        }
        let loop_shape = || -> bool {
            if !looping.get(site.block).copied().unwrap_or(false) {
                return false;
            }
            let ty_of = |v: ValueId| func.values[v].ty;
            let Some(op) = func
                .blocks
                .get(site.block)
                .and_then(|block| block.op(site.op))
            else {
                return false;
            };
            let OpKind::Call { args, .. } = &op.kind else {
                return false;
            };
            args.iter()
                .map(|arg| ty_of(*arg))
                .chain(op.result.map(ty_of))
                .any(|ty| virtualizable(table, ty))
        };
        if loop_shape() {
            return Some(Criterion::LoopVirtualizable);
        }
        if (self.config.sole_referrer)(callee, caller) {
            return Some(Criterion::SoleCaller);
        }
        // A small callee at a shared site duplicates its body per site. The raw bytes can still
        // shrink, but the *compressed* program grows: N identical call sites are nearly free under
        // brotli, N copies of a body are not — measured on the idiomatic FingerprintJS bundle,
        // where accepting these sites cost ~500 brotli bytes while the minified count fell. So the
        // small-callee criterion only stands where the duplication is degenerate: a body at or
        // under the call's own post-minify footprint, or a trivial 1..=3 op pure scalar wrapper.
        let footprint_limit = match (speed, site.has_track_caller) {
            (true, true) => SPEED_TRACK_CALLER_SHARED_FOOTPRINT,
            (true, false) => SPEED_SHARED_CALLEE_FOOTPRINT,
            (false, true) => TRACK_CALLER_SHARED_FOOTPRINT,
            (false, false) => SHARED_CALLEE_FOOTPRINT,
        };
        if callee_bytes <= footprint_limit
            || lookup.func(callee).is_some_and(|f| trivial_pure_leaf(f))
        {
            return Some(Criterion::SmallCallee);
        }
        // Under `ReleaseSpeed` + `js-str=bytes`, inline leaf callees (up to the `#[inline(always)]`
        // footprint, e.g. `Vec<u8>::extend_from_slice`) at sites passing a `&str`-derived `&[u8]`
        // (`s.as_bytes()`), exposing `copy_nonoverlapping` to `ByteView` so `__rt.bstr_bytes(s)`
        // collapses directly into `__rt.bstr_copy_to(s, ...)`. Cold literal `&[u8; N]` sites stay
        // outlined.
        if speed
            && self.config.allow_std_post_repr
            && !self.config.fat_str
            && self.config.str_repr == crate::opts::StrRepr::Bytes
            && callee_bytes <= SPEED_INLINE_ALWAYS_FOOTPRINT
            && lookup
                .func(callee)
                .is_some_and(|f| callee_is_inline_leaf(f))
            && site_has_str_derived_byte_slice_arg(func, table, site)
        {
            return Some(Criterion::InlineHint);
        }
        None
    }
}

/// Chooses a bisection split point near `slice.len() / 2`, preferring a block boundary when `slice`
/// spans multiple blocks so same-block ops stay together whenever possible.
fn split_slice_mid(sites: &[Site], slice: &[usize]) -> usize {
    let mid = slice.len() / 2;
    if sites[slice[mid - 1]].block != sites[slice[mid]].block {
        return mid;
    }
    for delta in 1..mid {
        if mid + delta < slice.len()
            && sites[slice[mid + delta - 1]].block != sites[slice[mid + delta]].block
        {
            return mid + delta;
        }
        if mid > delta && sites[slice[mid - delta - 1]].block != sites[slice[mid - delta]].block {
            return mid - delta;
        }
    }
    mid
}
