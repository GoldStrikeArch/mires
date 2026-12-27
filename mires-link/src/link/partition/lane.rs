//! Shared partition cache acceptance, parallel lookup, hit splicing, extra-ref discovery,
//! and Stage 3 global helper installation unified across partitioned baseline and ThinLTO lanes.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::ops::Bound;

use mires_object::index_vec::IndexVec;
use mires_object::jir::hash::Hash128;

use crate::diag::Sink;
use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage, Zombie};
use crate::jir::summary::ItemClass;
use crate::lower::bigint::BigIntNames;
use crate::opts::Opts;

use super::cache::{CachedPartition, FullKey, ItemLexFacts, PartitionCache};
use super::{is_offered_item, PartIdx};

fn str_range_from(prefix: &str) -> (Bound<&str>, Bound<&str>) {
    (Bound::Included(prefix), Bound::Unbounded)
}

pub(crate) fn is_partition_hoist_name(name: &str) -> bool {
    name.starts_with("$ht_h")
        || name.starts_with("$hc_h")
        || name.starts_with("$fn_h")
        || name.starts_with("$hu_h")
}

pub(crate) struct PreparedCachedItem {
    pub(crate) name: JsName,
    pub(crate) js: String,
    pub(crate) refs: BTreeSet<JsName>,
    pub(crate) map: ItemMap,
    pub(crate) dts: Option<crate::dts::Dts>,
    pub(crate) zombies: Vec<Zombie>,
    pub(crate) refs_changed: bool,
    pub(crate) needs_box_sym_non_enum: bool,
    pub(crate) lex_facts: ItemLexFacts,
}

pub(crate) struct PreparedCachedSynth {
    pub(crate) name: JsName,
    pub(crate) kind: ItemKind,
    pub(crate) js: String,
    pub(crate) refs: BTreeSet<JsName>,
    pub(crate) map: ItemMap,
    pub(crate) debug_path: String,
    pub(crate) root_item_id: Option<crate::jir::ItemId>,
    pub(crate) lex_facts: ItemLexFacts,
}

pub(crate) struct PreparedCachedPartition {
    pub(crate) items: Vec<Option<PreparedCachedItem>>,
    pub(crate) hoisted_consts: Vec<PreparedCachedSynth>,
    pub(crate) bigints: BTreeSet<String>,
    pub(crate) witnesses_recorded: u32,
    pub(crate) spills_used: u32,
    pub(crate) uses_sentinel_err: bool,
}

pub(crate) struct HitSpliceState<O> {
    pub(crate) outcomes: BTreeMap<JsName, O>,
    pub(crate) lex_facts: BTreeMap<JsName, ItemLexFacts>,
    pub(crate) root_item_ids: BTreeMap<JsName, crate::jir::ItemId>,
    pub(crate) all_bigints: BTreeSet<String>,
    pub(crate) hit_synth_names: BTreeSet<JsName>,
    pub(crate) hit_hoist_synth_names: BTreeSet<JsName>,
    pub(crate) hit_extra_refs: Vec<JsName>,
    /// Pre-splice S2 `LinkItem::refs` displaced by cache-hit `item_cache.refs` when misses exist.
    pub(crate) hit_pre_splice_refs: Vec<(JsName, BTreeSet<JsName>)>,
    pub(crate) miss_indices: Vec<PartIdx>,
    pub(crate) witnesses_recorded: u64,
    pub(crate) max_spills: u32,
    pub(crate) any_sentinel_err: bool,
    pub(crate) added_items: bool,
    pub(crate) any_needs_box_sym_non_enum: bool,
}

/// Live-set tracker threaded through hit splicing and extra-ref discovery so 100%-hit builds avoid
/// cloning the full `reachable` vector into a `BTreeSet`.
pub(crate) struct HitLiveTracker<'a> {
    pub(crate) initial_live: &'a HashSet<&'a str>,
    pub(crate) extra_live: &'a mut HashSet<JsName>,
    pub(crate) extra_reachable: &'a mut Vec<JsName>,
}

/// Lane-specific projection plugged into the single canonical partition-acceptance, parallel cache
/// lookup, and hit-splice implementation shared across partitioned baseline (`link::partition`)
/// and ThinLTO (`link::thin_lto::stage2`).
pub(crate) trait PartitionLane {
    type Partition: Sync;
    type ItemOutcome;

    fn full_key(part: &Self::Partition) -> FullKey;
    fn offered_items(part: &Self::Partition) -> &[JsName];
    fn read_profile_label() -> &'static str;
    fn make_applied_outcome(
        class: ItemClass,
        bytes_jir: usize,
        refs_changed: bool,
    ) -> Self::ItemOutcome;
}

/// Validates a deserialized [`CachedPartition`] against `offered_items` and converts its items and
/// hoisted constants into ready-to-splice [`PreparedCachedPartition`] payloads.
pub(crate) fn accept_cached_partition(
    cached: CachedPartition,
    offered_items: &[JsName],
) -> Option<PreparedCachedPartition> {
    if cached.declined_any
        || cached.witnesses_failed > 0
        || cached.items.len() != offered_items.len()
    {
        return None;
    }
    let names_match = cached
        .items
        .iter()
        .zip(offered_items)
        .all(|(c, expected)| &c.name == expected);
    if !names_match {
        return None;
    }
    let mut bigints: BTreeSet<String> = BTreeSet::new();
    let items: Vec<Option<PreparedCachedItem>> = cached
        .items
        .into_iter()
        .map(|item_cache| {
            bigints.extend(item_cache.bigints);
            Some(PreparedCachedItem {
                name: item_cache.name,
                js: item_cache.js,
                refs: item_cache.refs.into_iter().collect(),
                map: item_cache.map,
                dts: item_cache.dts,
                zombies: item_cache.zombies.into_iter().map(Into::into).collect(),
                refs_changed: item_cache.refs_changed,
                needs_box_sym_non_enum: item_cache.needs_box_sym_non_enum,
                lex_facts: item_cache.lex_facts,
            })
        })
        .collect();
    let hoisted_consts: Vec<PreparedCachedSynth> = cached
        .hoisted_consts
        .into_iter()
        .map(|synth| PreparedCachedSynth {
            name: synth.name,
            kind: synth.kind,
            js: synth.js,
            refs: synth.refs.into_iter().collect(),
            map: synth.map,
            debug_path: synth.debug_path,
            root_item_id: synth.root_item_id,
            lex_facts: synth.lex_facts,
        })
        .collect();
    Some(PreparedCachedPartition {
        items,
        hoisted_consts,
        bigints,
        witnesses_recorded: cached.witnesses_recorded,
        spills_used: cached.spills_used,
        uses_sentinel_err: cached.uses_sentinel_err,
    })
}

/// Reads and validates every non-empty partition from `cache` in parallel.
pub(crate) fn lookup_cached_partitions<L: PartitionLane>(
    cache: &PartitionCache,
    partitions: &IndexVec<PartIdx, L::Partition>,
) -> IndexVec<PartIdx, Option<PreparedCachedPartition>> {
    crate::profile::time(L::read_profile_label(), || {
        IndexVec::from(crate::par::map(partitions.as_slice(), |part| {
            let offered = L::offered_items(part);
            if offered.is_empty() {
                return None;
            }
            let cached = cache.read_partition(L::full_key(part))?;
            accept_cached_partition(cached, offered)
        }))
    })
}

/// Reads and validates every non-empty partition from `cache` in parallel, mixing
/// `str_region_digest` into each partition's [`FullKey`] for whole-program B1 cache lookups.
pub(crate) fn lookup_cached_partitions_with_str_region_digest<L: PartitionLane>(
    cache: &PartitionCache,
    partitions: &IndexVec<PartIdx, L::Partition>,
    str_region_digest: Hash128,
) -> IndexVec<PartIdx, Option<PreparedCachedPartition>> {
    crate::profile::time(L::read_profile_label(), || {
        IndexVec::from(crate::par::map(partitions.as_slice(), |part| {
            let offered = L::offered_items(part);
            if offered.is_empty() {
                return None;
            }
            let cached = cache
                .read_partition(L::full_key(part).with_str_region_digest(str_region_digest))?;
            accept_cached_partition(cached, offered)
        }))
    })
}

/// Splices all cache-hit partitions directly into `table` in one sorted merge-join pass, records
/// all cache-miss partition indices, and inserts cached synthesized hoisted-constant items.
pub(crate) fn splice_hit_partitions<L: PartitionLane>(
    table: &mut BTreeMap<JsName, LinkItem>,
    initial_live: &HashSet<&str>,
    extra_live: &mut HashSet<JsName>,
    partitions: &IndexVec<PartIdx, L::Partition>,
    mut part_lookups: IndexVec<PartIdx, Option<PreparedCachedPartition>>,
) -> HitSpliceState<L::ItemOutcome> {
    let mut state = HitSpliceState {
        outcomes: BTreeMap::new(),
        lex_facts: BTreeMap::new(),
        root_item_ids: BTreeMap::new(),
        all_bigints: BTreeSet::new(),
        hit_synth_names: BTreeSet::new(),
        hit_hoist_synth_names: BTreeSet::new(),
        hit_extra_refs: Vec::new(),
        hit_pre_splice_refs: Vec::new(),
        miss_indices: Vec::new(),
        witnesses_recorded: 0,
        max_spills: 0,
        any_sentinel_err: false,
        added_items: false,
        any_needs_box_sym_non_enum: false,
    };

    let total_hits: usize = part_lookups
        .iter()
        .flatten()
        .map(|part| part.items.len())
        .sum();
    let mut sorted_hits: Vec<(PartIdx, u32)> = Vec::with_capacity(total_hits);

    for idx in partitions.indices() {
        if L::offered_items(&partitions[idx]).is_empty() {
            continue;
        }
        match &mut part_lookups[idx] {
            Some(cached) => {
                state.witnesses_recorded += u64::from(cached.witnesses_recorded);
                state.max_spills = state.max_spills.max(cached.spills_used);
                state.any_sentinel_err |= cached.uses_sentinel_err;
                state
                    .all_bigints
                    .extend(std::mem::take(&mut cached.bigints));
                for item_idx in 0..cached.items.len() {
                    let item_u32 =
                        u32::try_from(item_idx).expect("invariant: partition items fit in u32");
                    sorted_hits.push((idx, item_u32));
                }
            }
            None => state.miss_indices.push(idx),
        }
    }

    if !sorted_hits.is_empty() {
        sorted_hits.sort_by(|&(pa, ia), &(pb, ib)| {
            let a = &part_lookups[pa]
                .as_ref()
                .expect("invariant: hit partition present")
                .items[ia as usize]
                .as_ref()
                .expect("invariant: hit item populated")
                .name;
            let b = &part_lookups[pb]
                .as_ref()
                .expect("invariant: hit partition present")
                .items[ib as usize]
                .as_ref()
                .expect("invariant: hit item populated")
                .name;
            a.cmp(b)
        });

        let mut seen_non_live: HashSet<JsName> = HashSet::new();
        let mut hit_pre_splice_refs: Vec<(JsName, BTreeSet<JsName>)> =
            Vec::with_capacity(sorted_hits.len());
        let mut outcomes_vec: Vec<(JsName, L::ItemOutcome)> = Vec::with_capacity(sorted_hits.len());
        let mut lex_facts_vec: Vec<(JsName, ItemLexFacts)> = Vec::with_capacity(sorted_hits.len());
        let mut hit_cursor = 0usize;

        for (table_key, item) in table.iter_mut() {
            while hit_cursor < sorted_hits.len() {
                let (p_idx, i_idx) = sorted_hits[hit_cursor];
                let slot = &mut part_lookups[p_idx]
                    .as_mut()
                    .expect("invariant: hit partition present")
                    .items[i_idx as usize];
                let hit_name = &slot.as_ref().expect("invariant: hit item populated").name;
                match hit_name.cmp(table_key) {
                    std::cmp::Ordering::Less => {
                        hit_cursor += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        let item_cache = slot.take().expect("invariant: hit item populated");
                        state.any_needs_box_sym_non_enum |= item_cache.needs_box_sym_non_enum;
                        let class = item.jir.summary().map(|s| s.class()).unwrap_or_default();
                        let bytes_jir = item_cache.js.len();
                        for r in &item_cache.refs {
                            if !initial_live.contains(r.as_str())
                                && !extra_live.contains(r)
                                && !seen_non_live.contains(r)
                            {
                                seen_non_live.insert(r.clone());
                                state.hit_extra_refs.push(r.clone());
                            }
                        }
                        item.js = item_cache.js;
                        let old_refs = std::mem::replace(&mut item.refs, item_cache.refs);
                        hit_pre_splice_refs.push((item_cache.name.clone(), old_refs));
                        item.map = item_cache.map;
                        if item_cache.dts.is_some() {
                            item.dts = item_cache.dts;
                        }
                        item.zombies = item_cache.zombies;
                        lex_facts_vec.push((item_cache.name.clone(), item_cache.lex_facts));
                        outcomes_vec.push((
                            item_cache.name,
                            L::make_applied_outcome(class, bytes_jir, item_cache.refs_changed),
                        ));
                        hit_cursor += 1;
                        break;
                    }
                    std::cmp::Ordering::Greater => break,
                }
            }
            if hit_cursor >= sorted_hits.len() {
                break;
            }
        }
        state.outcomes = outcomes_vec.into_iter().collect();
        state.lex_facts = lex_facts_vec.into_iter().collect();
        state.hit_pre_splice_refs = hit_pre_splice_refs;
    }

    let mut seen_synth_extra: HashSet<JsName> = HashSet::new();
    for cached in part_lookups.into_iter().flatten() {
        for synth in cached.hoisted_consts {
            state.hit_synth_names.insert(synth.name.clone());
            extra_live.insert(synth.name.clone());
            if !table.contains_key(&synth.name) {
                if is_partition_hoist_name(synth.name.as_str()) {
                    state.hit_hoist_synth_names.insert(synth.name.clone());
                }
                for r in &synth.refs {
                    if !initial_live.contains(r.as_str())
                        && !extra_live.contains(r)
                        && !seen_synth_extra.contains(r)
                    {
                        seen_synth_extra.insert(r.clone());
                        state.hit_extra_refs.push(r.clone());
                    }
                }
                state.lex_facts.insert(synth.name.clone(), synth.lex_facts);
                if let Some(root_item_id) = synth.root_item_id {
                    state.root_item_ids.insert(synth.name.clone(), root_item_id);
                }
                table.insert(
                    synth.name.clone(),
                    LinkItem {
                        name: synth.name,
                        kind: synth.kind,
                        js: synth.js,
                        refs: synth.refs,
                        zombies: Vec::new(),
                        linkage: Linkage::internal(),
                        debug_path: synth.debug_path,
                        crate_name: "generated".to_owned(),
                        synthesized: None,
                        map: synth.map,
                        dts: None,
                        optimization: Default::default(),
                        allocator_provider: Default::default(),
                        jir: Default::default(),
                    },
                );
                state.added_items = true;
            }
        }
    }
    if state.miss_indices.is_empty() && state.hit_extra_refs.is_empty() {
        if state.hit_pre_splice_refs.len() > 256 && crate::par::num_threads() > 1 {
            crate::par::for_each_mut(&mut state.hit_pre_splice_refs, |(_, refs)| refs.clear());
        }
        state.hit_pre_splice_refs.clear();
    }
    state
}

/// Read-only pre-splice check for atomic `WholeProgramB1` cache restoration: returns `true` if
/// splicing `part_lookups` together with `extra_items` would discover any initially-unreachable
/// offered item in `table` not already covered by the cached batch.
///
/// Running this check *before* [`splice_hit_partitions`] ensures a `WholeProgramB1` run that
/// discovers extra offered misses falls back cleanly to a 100%-miss whole-program rebuild without
/// partially mutating `table` or running extra items under an incompatible incremental ABI.
pub(crate) fn hit_batch_has_extra_offered_miss<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    initial_live: &HashSet<&str>,
    part_lookups: &'a IndexVec<PartIdx, Option<PreparedCachedPartition>>,
    extra_items: &'a [super::cache::CachedSynthesizedItem],
    opts: &Opts,
) -> bool {
    fn enqueue<'a>(
        r: &'a JsName,
        table: &'a BTreeMap<JsName, LinkItem>,
        initial_live: &HashSet<&str>,
        visited: &mut HashSet<&'a str>,
        queue: &mut VecDeque<&'a str>,
    ) {
        let s = r.as_str();
        if !initial_live.contains(s) && table.contains_key(r) && visited.insert(s) {
            queue.push_back(s);
        }
    }

    let mut covered: HashSet<&'a str> = HashSet::new();
    let mut visited: HashSet<&'a str> = HashSet::new();

    for slot in part_lookups.iter().flatten() {
        for item in slot.items.iter().flatten() {
            covered.insert(item.name.as_str());
        }
        for synth in &slot.hoisted_consts {
            covered.insert(synth.name.as_str());
            if !initial_live.contains(synth.name.as_str()) {
                visited.insert(synth.name.as_str());
            }
        }
    }
    for synth in extra_items {
        covered.insert(synth.name.as_str());
        if !initial_live.contains(synth.name.as_str()) {
            visited.insert(synth.name.as_str());
        }
    }

    let mut queue: VecDeque<&'a str> = VecDeque::new();
    for slot in part_lookups.iter().flatten() {
        for item in slot.items.iter().flatten() {
            for r in &item.refs {
                enqueue(r, table, initial_live, &mut visited, &mut queue);
            }
        }
        for synth in &slot.hoisted_consts {
            for r in &synth.refs {
                enqueue(r, table, initial_live, &mut visited, &mut queue);
            }
        }
    }
    for synth in extra_items {
        for r in &synth.refs {
            enqueue(r, table, initial_live, &mut visited, &mut queue);
        }
    }

    while let Some(name) = queue.pop_front() {
        let Some(item) = table.get(name) else {
            continue;
        };
        if is_offered_item(item, opts) && !covered.contains(name) {
            return true;
        }
        for dep in &item.refs {
            enqueue(dep, table, initial_live, &mut visited, &mut queue);
        }
    }
    false
}

/// Follows any table item referenced by a cache HIT that was absent from initial S2 reachability
/// (for example a `#[js_export(default = "...")]` helper referenced by a non-exported codec) and
/// returns the sorted, deduplicated list of newly discovered offered items that must be lowered.
pub(crate) fn collect_extra_hit_misses<O>(
    table: &BTreeMap<JsName, LinkItem>,
    live_tracker: &mut HitLiveTracker<'_>,
    outcomes: &BTreeMap<JsName, O>,
    hit_extra_refs: Vec<JsName>,
    opts: &Opts,
) -> Vec<JsName> {
    let mut extra_miss_offered: Vec<JsName> = Vec::new();
    let mut extra_queue: VecDeque<JsName> = hit_extra_refs
        .into_iter()
        .filter(|r| {
            !live_tracker.initial_live.contains(r.as_str())
                && !live_tracker.extra_live.contains(r)
                && table.contains_key(r)
                && live_tracker.extra_live.insert(r.clone())
        })
        .collect();
    while let Some(name) = extra_queue.pop_front() {
        live_tracker.extra_reachable.push(name.clone());
        if let Some(item) = table.get(&name) {
            if is_offered_item(item, opts) && !outcomes.contains_key(&name) {
                extra_miss_offered.push(name.clone());
            }
            for dep in &item.refs {
                if !live_tracker.initial_live.contains(dep.as_str())
                    && !live_tracker.extra_live.contains(dep)
                    && table.contains_key(dep)
                    && live_tracker.extra_live.insert(dep.clone())
                {
                    extra_queue.push_back(dep.clone());
                }
            }
        }
    }
    extra_miss_offered.sort();
    extra_miss_offered.dedup();
    extra_miss_offered
}

/// Installs global ES2018 `BigInt` support and constant items during Stage 3 when all partitions
/// hit the cache (no miss batch ran to install them).
pub(crate) fn install_global_bigints_on_all_hit(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    opts: &Opts,
    bigint_names: Option<&BigIntNames>,
    all_bigints: &BTreeSet<String>,
    added_items: &mut bool,
) {
    let Some(names) = bigint_names else {
        return;
    };
    if all_bigints.is_empty() {
        return;
    }
    for constant in names.support(opts).into_iter().chain(
        all_bigints
            .iter()
            .filter_map(|digits| names.item(digits, opts)),
    ) {
        match table.entry(constant.name.clone()) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(constant);
                *added_items = true;
            }
            std::collections::btree_map::Entry::Occupied(slot) => {
                dcx.err(format!(
                    "mires: the BigInt constant hoist allocated the \
                     name `{}`, which the program already defines; this is a \
                     compiler bug, please report it",
                    slot.key().as_str()
                ));
            }
        }
    }
}

/// Installs any missing `i64_pair` helper items referenced across HIT and MISS items in `table`.
pub(crate) fn install_needed_i64_pair_helpers(
    table: &mut BTreeMap<JsName, LinkItem>,
    added_items: &mut bool,
) {
    const I64_HELPER_PREFIX: &str = "$__mires_";
    debug_assert!(crate::lower::js::i64_pair::HELPER_NAMES
        .iter()
        .all(|name| name.starts_with(I64_HELPER_PREFIX)));
    let helper_count = crate::lower::js::i64_pair::HELPER_NAMES.len();
    let mut referenced: BTreeSet<JsName> = BTreeSet::new();
    for item in table.values() {
        if item.refs.is_empty() {
            continue;
        }
        for r in item
            .refs
            .range::<str, _>(str_range_from(I64_HELPER_PREFIX))
            .take_while(|r| r.as_str().starts_with(I64_HELPER_PREFIX))
        {
            if !referenced.contains(r)
                && crate::lower::js::i64_pair::HELPER_NAMES.contains(&r.as_str())
            {
                referenced.insert(r.clone());
            }
        }
        if referenced.len() == helper_count {
            break;
        }
    }
    if referenced.is_empty() {
        return;
    }
    let existing: BTreeSet<JsName> = crate::lower::js::i64_pair::HELPER_NAMES
        .iter()
        .filter(|&&name| table.contains_key(name))
        .map(|&name| JsName::new(name.to_owned()))
        .collect();
    let helper_items = crate::lower::js::i64_pair::needed_helper_items(&referenced, &existing);
    if !helper_items.is_empty() {
        *added_items = true;
        for helper in helper_items {
            if let std::collections::btree_map::Entry::Vacant(slot) =
                table.entry(helper.name.clone())
            {
                slot.insert(helper);
            }
        }
    }
}
