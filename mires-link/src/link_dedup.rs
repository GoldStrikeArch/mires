//! Link-time duplicate item merge: one emitted body per distinct piece of JavaScript.
//!
//! Rust monomorphizes; JavaScript is type erased. Two instantiations of one generic function that
//! differ only in a type parameter therefore print the *same* body under two names, and a whole
//! program is full of them: `Filter::count` per predicate type, a closure shim per closure type, a
//! searcher per haystack type. Nothing earlier in the pipeline can see it, because the two bodies
//! are codegenned from two different `Instance`s, possibly in two different crates.
//!
//! The link step can. It holds every item's printed text, so "these two print the same code" is a
//! string comparison, and it holds every item's references, so redirecting one name to another is
//! a rewrite of the items that name it.
//!
//! # What "the same code" means
//!
//! Two bodies are the same when they differ **only** in the item's own name. That name appears in
//! the declaration (`function NAME(..)`) and in any self-recursive call, and both spell the *same*
//! thing in both items, so replacing it by a hole leaves texts that are equal exactly when the
//! bodies mean the same thing:
//!
//! * a self-recursive body keeps its self-reference, which after the merge is the surviving item;
//! * a body that calls a *different* item keeps that item's name in the text, so a call to the twin
//!   and a call to oneself never compare equal. That is what stops a body which calls its twin from
//!   being merged onto a body which calls itself;
//! * two mutually recursive pairs (`a -> b`, `a' -> b'`) keep the callee names, which differ, so
//!   they simply do not merge. The opportunity is given up; nothing unsound is committed.
//!
//! The hole is not a sentinel string spliced into the text, which some verbatim `js!{}` block could
//! in principle spell. It is a split: the body is cut at every occurrence of its own name and the
//! remaining pieces are compared as a list. Two lists are equal only when the pieces and the number
//! of cuts both agree.
//!
//! One round of merging can expose the next: two bodies that differed only in which twin they
//! called become identical once that twin is merged. So the pass repeats until a round merges
//! nothing, which terminates because every round removes at least one item.
//!
//! # What is never merged away
//!
//! The surviving item of a group is the lexicographically smallest name in it, which makes the
//! choice a function of the program alone. Every other member is merged away unless something
//! outside the item graph names it: a fixed name (`#[no_mangle]`, `#[export_name]`), an export, a
//! dead-code-elimination root, a `view!` cloner whose declaration order is observable, or an item
//! whose native representation late lowering already committed to.
//!
//! Redirected references are rewritten through [`crate::minify::apply_renames_mapped`], which
//! rebases each caller's source-map column offsets in lockstep with the text so deduplication
//! stays active when source maps are enabled.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use mires_object::index_vec::{Idx, IndexVec};

use crate::fast_hash::{LookupMap, LookupSet};

use crate::item::{ItemKind, ItemMap, JsName, LinkItem, LinkJir};
use crate::jir::conflict::{self, ConflictRecord, ConflictRelation};
use crate::jir::summary::{merge_aliases, MergeDecision, Side};
use crate::opt::pass_config::PassConfig;

/// Identity hasher for keys that are already well-mixed 64-bit body digests.
#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = 0u64;
        for &b in bytes {
            h = h.rotate_left(8) ^ u64::from(b);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

type IdentityBuildHasher = BuildHasherDefault<IdentityHasher>;
type IdentityMap<V> = HashMap<u64, V, IdentityBuildHasher>;

/// Streaming 64-bit body hasher (zero heap allocations, identical output across fast/fallback
/// body-splitting paths). Used purely as an ephemeral in-memory bucket pre-filter; every bucket
/// match is verified by exact [`BodyView`] equality.
struct BodyHasher {
    state: u64,
    pieces: u64,
}

impl BodyHasher {
    #[inline]
    fn new() -> Self {
        Self {
            state: 0x9e37_79b9_7f4a_7c15,
            pieces: 0,
        }
    }

    #[inline]
    fn mix_u64(&mut self, word: u64) {
        self.state = (self.state ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_piece(&mut self, piece: &str) {
        self.pieces += 1;
        self.mix_u64(piece.len() as u64);
        let (chunks, rem) = piece.as_bytes().as_chunks::<8>();
        for &chunk in chunks {
            self.mix_u64(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix_u64(tail);
        }
    }

    #[inline]
    fn finish(mut self) -> u64 {
        self.mix_u64(self.pieces);
        let mut h = self.state;
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    }
}

/// How many merge rounds are run before the pass stops looking for more.
///
/// Every round removes at least one item, so the fixed point is reached with or without this; the
/// bound is what keeps a pathological call graph from spending the whole link step here.
const MAX_ROUNDS: usize = 8;

/// One surviving item and the duplicates it absorbed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DedupRecord {
    pub(crate) winner: JsName,
    pub(crate) merged: BTreeSet<JsName>,
    /// What the merged bodies contributed before the link-time item rename, which is the same
    /// measure the report's `dropped_pre_rename_bytes` uses.
    pub(crate) bytes_saved: usize,
}

/// What the merge did: the report's evidence, and the linker's signal to walk the graph again.
#[derive(Clone, Debug, Default)]
pub(crate) struct DedupSummary {
    records: BTreeMap<JsName, DedupRecord>,
    rewritten_items: BTreeSet<JsName>,
}

impl DedupSummary {
    /// Whether some item's references were rewritten, which is what makes the linker re-reach.
    pub(crate) fn references_changed(&self) -> bool {
        !self.records.is_empty()
    }

    pub(crate) fn records(&self) -> impl Iterator<Item = &DedupRecord> + '_ {
        self.records.values()
    }

    /// Items whose JS or `refs` were rewritten during duplicate merging.
    pub(crate) fn rewritten_items(&self) -> &BTreeSet<JsName> {
        &self.rewritten_items
    }

    /// Drops records whose surviving item the final reachability pass removed.
    pub(crate) fn retain_reachable(&mut self, reachable: &[JsName]) {
        let mut live: LookupSet<&str> = LookupSet::with_capacity(reachable.len());
        for name in reachable {
            live.insert(name.as_str());
        }
        self.records
            .retain(|winner, _| live.contains(winner.as_str()));
    }
}

/// One group of items that print the same body, and which of them survives.
#[cfg(test)]
struct Group {
    winner: JsName,
    victims: Vec<JsName>,
}

/// Dense index into the sorted live-item table (ascending index order equals ascending
/// lexicographical [`JsName`] order).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct LiveId(u32);

impl Idx for LiveId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("LiveId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Compact per-live-item state flags packed into one byte inside [`LiveItemState`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct LiveItemFlags(u8);

impl LiveItemFlags {
    const IS_FN: Self = Self(1 << 0);
    const MERGEABLE: Self = Self(1 << 1);
    const ALIVE: Self = Self(1 << 2);
    const IS_FAST_BODY: Self = Self(1 << 3);

    #[inline]
    const fn new(is_fn: bool, mergeable: bool) -> Self {
        let mut bits = Self::ALIVE.0;
        if is_fn {
            bits |= Self::IS_FN.0;
        }
        if mergeable {
            bits |= Self::MERGEABLE.0;
        }
        Self(bits)
    }

    #[inline]
    const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    #[inline]
    fn set(&mut self, flag: Self, enabled: bool) {
        if enabled {
            self.0 |= flag.0;
        } else {
            self.0 &= !flag.0;
        }
    }
}

/// Per-live-item metadata and incremental dedup working state kept together in one
/// `IndexVec<LiveId, LiveItemState<'a>>` so parallel arrays cannot drift out of sync.
struct LiveItemState<'a> {
    name: &'a JsName,
    fn_hash: u64,
    visited_gen: u32,
    flags: LiveItemFlags,
}

impl LiveItemState<'_> {
    #[inline]
    const fn is_fn(&self) -> bool {
        self.flags.contains(LiveItemFlags::IS_FN)
    }

    #[inline]
    const fn mergeable(&self) -> bool {
        self.flags.contains(LiveItemFlags::MERGEABLE)
    }

    #[inline]
    const fn alive(&self) -> bool {
        self.flags.contains(LiveItemFlags::ALIVE)
    }

    #[inline]
    const fn is_fast_body(&self) -> bool {
        self.flags.contains(LiveItemFlags::IS_FAST_BODY)
    }

    #[inline]
    fn mark_dead(&mut self) {
        self.flags.set(LiveItemFlags::ALIVE, false);
    }

    #[inline]
    fn set_fast_body(&mut self, is_fast: bool) {
        self.flags.set(LiveItemFlags::IS_FAST_BODY, is_fast);
    }
}

/// Dense-index merge group where `winner` and every `victims` entry index the sorted live-item
/// table (so ascending index order equals ascending lexicographical `JsName` order).
struct IdGroup {
    winner: LiveId,
    victims: Vec<LiveId>,
}

enum BucketEntry {
    Single(LiveId),
    Many(Vec<LiveId>),
}

/// Per-caller rewrite result produced in parallel and applied back to `table`.
struct RewrittenCaller {
    cid: LiveId,
    js: String,
    map: ItemMap,
    replaced_refs: Vec<(LiveId, LiveId)>,
    js_changed: bool,
}

/// Exact normalized body representation that avoids `Vec<&str>` heap allocation for non-recursive
/// functions while agreeing identically with [`body`] on equality.
#[derive(Eq, Ord, PartialEq, PartialOrd)]
enum BodyView<'a> {
    Fast(&'a str),
    Pieces(Vec<&'a str>),
}

/// Reverse caller index (`mergeable callee id -> live caller ids`), built once in CSR form and
/// extended sparsely as later rounds redirect references onto surviving mergeable winners.
struct CallerGraph {
    offsets: Vec<u32>,
    edges: Vec<LiveId>,
    extra: LookupMap<LiveId, Vec<LiveId>>,
}

impl CallerGraph {
    fn build(
        live_items: &IndexVec<LiveId, &LinkItem>,
        items: &IndexVec<LiveId, LiveItemState<'_>>,
    ) -> Self {
        let _prof = crate::profile::scope("link.dedup.rev_graph");
        let n_live = live_items.len();
        let mergeable_count = items.iter().filter(|st| st.mergeable()).count();
        let mut name_to_id: LookupMap<&str, LiveId> = LookupMap::with_capacity(mergeable_count);
        for (id, st) in items.iter_enumerated() {
            if st.mergeable() {
                name_to_id.insert(st.name.as_str(), id);
            }
        }

        let workers = crate::par::num_threads();
        let edge_chunks: Vec<Vec<(LiveId, LiveId)>> = if n_live > 256 && workers > 1 {
            let n_chunks = (workers * 4).clamp(1, n_live);
            let chunk_size = n_live.div_ceil(n_chunks).max(1);
            let slices: Vec<(usize, &[&LinkItem])> = live_items
                .as_slice()
                .chunks(chunk_size)
                .enumerate()
                .map(|(chunk_idx, slice)| (chunk_idx * chunk_size, slice))
                .collect();
            crate::par::map(&slices, |&(base, slice)| {
                let mut local = Vec::new();
                for (offset, &item) in slice.iter().enumerate() {
                    let caller_id = LiveId::new(base + offset);
                    for referenced in &item.refs {
                        if let Some(&callee_id) = name_to_id.get(referenced.as_str()) {
                            local.push((callee_id, caller_id));
                        }
                    }
                }
                local
            })
        } else {
            let mut local = Vec::new();
            for (caller_id, &item) in live_items.iter_enumerated() {
                for referenced in &item.refs {
                    if let Some(&callee_id) = name_to_id.get(referenced.as_str()) {
                        local.push((callee_id, caller_id));
                    }
                }
            }
            vec![local]
        };

        let mut counts: IndexVec<LiveId, u32> = IndexVec::from_elem(0u32, n_live);
        let mut total_edges = 0usize;
        for chunk in &edge_chunks {
            total_edges += chunk.len();
            for &(callee_id, _) in chunk {
                counts[callee_id] += 1;
            }
        }
        let mut offsets = Vec::with_capacity(n_live + 1);
        let mut sum = 0u32;
        for &count in &counts {
            offsets.push(sum);
            sum += count;
        }
        offsets.push(sum);

        let mut cursor: IndexVec<LiveId, u32> = IndexVec::from(offsets[..n_live].to_vec());
        let mut edges = vec![LiveId(0); total_edges];
        for chunk in edge_chunks {
            for (callee_id, caller_id) in chunk {
                let slot = &mut cursor[callee_id];
                edges[*slot as usize] = caller_id;
                *slot += 1;
            }
        }

        Self {
            offsets,
            edges,
            extra: LookupMap::default(),
        }
    }

    #[inline]
    fn add_edge(&mut self, callee_id: LiveId, caller_id: LiveId) {
        self.extra.entry(callee_id).or_default().push(caller_id);
    }

    #[inline]
    fn for_each_caller(&self, callee_id: LiveId, mut f: impl FnMut(LiveId)) {
        let idx = callee_id.index();
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        for &caller_id in &self.edges[start..end] {
            f(caller_id);
        }
        if let Some(extra) = self.extra.get(&callee_id) {
            for &caller_id in extra {
                f(caller_id);
            }
        }
    }
}

/// Stateful incremental deduplication session owning live-item state, body-hash buckets, and the
/// reverse caller graph across merge rounds.
struct DedupState<'a> {
    items: IndexVec<LiveId, LiveItemState<'a>>,
    hash_buckets: IdentityMap<BucketEntry>,
    caller_graph: CallerGraph,
    cur_gen: u32,
    dirty_hashes: Vec<u64>,
}

impl<'a> DedupState<'a> {
    fn build(
        table: &BTreeMap<JsName, LinkItem>,
        reachable: &'a [JsName],
        pinned: &BTreeSet<JsName>,
        extra_roots: &[String],
    ) -> Option<(Self, Vec<IdGroup>)> {
        let _prof = crate::profile::scope("link.dedup.index");
        let mut reach_map: LookupMap<&str, &'a JsName> = LookupMap::with_capacity(reachable.len());
        for name in reachable {
            reach_map.entry(name.as_str()).or_insert(name);
        }
        let mut extra_roots_set: LookupSet<&str> = LookupSet::with_capacity(extra_roots.len());
        for root in extra_roots {
            extra_roots_set.insert(root.as_str());
        }

        let cap = reach_map.len();
        let mut items: IndexVec<LiveId, LiveItemState<'a>> = IndexVec::with_capacity(cap);
        let mut live_items: IndexVec<LiveId, &LinkItem> = IndexVec::with_capacity(cap);
        let mut fn_ids: Vec<LiveId> = Vec::with_capacity(cap);

        // Single linear walk over the already-sorted `table`, giving every live item a dense ID
        // whose numeric order equals lexicographical `JsName` order with zero `JsName` clones.
        for (name, item) in table {
            let Some(&reach_name) = reach_map.get(name.as_str()) else {
                continue;
            };
            let item_is_fn = item.kind == ItemKind::Fn;
            let mergeable = item_is_fn && is_mergeable(item, name, pinned, &extra_roots_set);
            let id = items.push(LiveItemState {
                name: reach_name,
                fn_hash: 0,
                visited_gen: 0,
                flags: LiveItemFlags::new(item_is_fn, mergeable),
            });
            let live_id = live_items.push(item);
            debug_assert_eq!(id, live_id);
            if item_is_fn {
                fn_ids.push(id);
            }
        }
        if fn_ids.len() < 2 {
            return None;
        }

        let fn_digests = hash_fn_ids(&fn_ids, &live_items);
        let mut hash_buckets: IdentityMap<BucketEntry> =
            IdentityMap::with_capacity_and_hasher(fn_ids.len(), IdentityBuildHasher::default());
        let mut dirty_hashes: Vec<u64> = Vec::new();
        for (id, digest, is_fast) in fn_digests {
            let st = &mut items[id];
            st.fn_hash = digest;
            st.set_fast_body(is_fast);
            insert_into_bucket(&mut hash_buckets, digest, id, &mut dirty_hashes, false);
        }
        if dirty_hashes.is_empty() {
            return None;
        }

        let groups = groups_from_buckets(&dirty_hashes, &mut hash_buckets, &items, |id, _| {
            Some(live_items[id])
        });
        if groups.is_empty() {
            return None;
        }

        let caller_graph = CallerGraph::build(&live_items, &items);
        dirty_hashes.clear();
        Some((
            Self {
                items,
                hash_buckets,
                caller_graph,
                cur_gen: 0,
                dirty_hashes,
            },
            groups,
        ))
    }

    /// Folds each group's victims into its winner, redirects only affected live callers using the
    /// reverse caller graph, and returns the dense IDs of live functions whose JS text changed.
    fn commit_round(
        &mut self,
        table: &mut BTreeMap<JsName, LinkItem>,
        groups: &[IdGroup],
        summary: &mut DedupSummary,
        conflicts: Option<&mut Vec<ConflictRecord>>,
    ) -> Vec<LiveId> {
        let _prof = crate::profile::scope("link.dedup.commit");
        let victim_count: usize = groups.iter().map(|group| group.victims.len()).sum();
        let mut survivor: LookupMap<&'a str, (LiveId, LiveId)> =
            LookupMap::with_capacity(victim_count);
        let mut min_victim_len = usize::MAX;
        let mut max_victim_len = 0usize;
        for group in groups {
            for &victim_id in &group.victims {
                let st = &mut self.items[victim_id];
                st.mark_dead();
                let vname = st.name.as_str();
                min_victim_len = min_victim_len.min(vname.len());
                max_victim_len = max_victim_len.max(vname.len());
                survivor.insert(vname, (victim_id, group.winner));
            }
        }

        self.prune_dead_from_buckets(groups);
        self.fold_groups_into_winners(table, groups, summary, conflicts);

        let to_rewrite_ids = self.collect_affected_callers(groups);
        if to_rewrite_ids.is_empty() {
            return Vec::new();
        }
        let rewritten = self.rewrite_callers(
            table,
            &to_rewrite_ids,
            &survivor,
            min_victim_len,
            max_victim_len,
        );

        let mut rewritten_fn_ids: Vec<LiveId> = Vec::new();
        for entry in rewritten {
            let caller_name = self.items[entry.cid].name;
            if let Some(item) = table.get_mut(caller_name) {
                item.js = entry.js;
                item.map = entry.map;
                summary.rewritten_items.insert(caller_name.clone());
                for (victim_id, winner_id) in entry.replaced_refs {
                    item.refs.remove(self.items[victim_id].name);
                    item.refs.insert(self.items[winner_id].name.clone());
                    if self.items[winner_id].mergeable() {
                        self.caller_graph.add_edge(winner_id, entry.cid);
                    }
                }
                if entry.js_changed && self.items[entry.cid].is_fn() {
                    rewritten_fn_ids.push(entry.cid);
                }
            }
        }
        rewritten_fn_ids
    }

    fn prune_dead_from_buckets(&mut self, groups: &[IdGroup]) {
        for group in groups {
            let digest = self.items[group.winner].fn_hash;
            prune_bucket(&mut self.hash_buckets, digest, |id| self.items[id].alive());
        }
    }

    fn fold_groups_into_winners(
        &self,
        table: &mut BTreeMap<JsName, LinkItem>,
        groups: &[IdGroup],
        summary: &mut DedupSummary,
        mut conflicts: Option<&mut Vec<ConflictRecord>>,
    ) {
        for group in groups {
            let winner_name = self.items[group.winner].name;
            let mut bytes_saved = 0usize;
            // Temporarily move the survivor out of `table` so we can read every victim in place
            // and move the winning victim's JIR body without cloning `LinkItem` or `LinkJir`.
            let (winner_key, mut winner) = table
                .remove_entry(winner_name)
                .expect("a merge group's surviving item is in the table");
            // Track the winning alias JIR by victim ID so a group with N victims performs zero
            // `LinkJir::clone()`s and moves only the winning victim's JIR body into `winner`.
            let mut best_jir_victim: Option<LiveId> = None;
            for &victim_id in &group.victims {
                let Some(duplicate) = table.get(self.items[victim_id].name) else {
                    continue;
                };
                bytes_saved += duplicate.js.len();
                let cur_jir = match best_jir_victim {
                    Some(best_id) => &table[self.items[best_id].name].jir,
                    None => &winner.jir,
                };
                if decide_alias_body(&winner, cur_jir, duplicate, conflicts.as_deref_mut()) {
                    best_jir_victim = Some(victim_id);
                }
                winner.optimization.merge(&duplicate.optimization);
                winner.allocator_provider = winner
                    .allocator_provider
                    .merge(duplicate.allocator_provider);
                absorb_zombies(&mut winner, duplicate);
            }
            if let Some(best_id) = best_jir_victim {
                if let Some(duplicate) = table.get_mut(self.items[best_id].name) {
                    winner.jir = std::mem::take(&mut duplicate.jir);
                }
            }
            winner.optimization.apply("link-dedup");
            table.insert(winner_key, winner);

            let record = summary
                .records
                .entry(winner_name.clone())
                .or_insert_with(|| DedupRecord {
                    winner: winner_name.clone(),
                    merged: BTreeSet::new(),
                    bytes_saved: 0,
                });
            record
                .merged
                .extend(group.victims.iter().map(|&id| self.items[id].name.clone()));
            record.bytes_saved += bytes_saved;
        }
    }

    fn collect_affected_callers(&mut self, groups: &[IdGroup]) -> Vec<LiveId> {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            for st in &mut self.items {
                st.visited_gen = 0;
            }
            self.cur_gen = 1;
        }
        let gen = self.cur_gen;
        let mut to_rewrite_ids: Vec<LiveId> = Vec::new();
        for group in groups {
            for &victim_id in &group.victims {
                self.caller_graph.for_each_caller(victim_id, |caller_id| {
                    let st = &mut self.items[caller_id];
                    if st.alive() && st.visited_gen != gen {
                        st.visited_gen = gen;
                        to_rewrite_ids.push(caller_id);
                    }
                });
            }
        }
        to_rewrite_ids.sort_unstable();
        to_rewrite_ids
    }

    fn rewrite_callers(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        to_rewrite_ids: &[LiveId],
        survivor: &LookupMap<&str, (LiveId, LiveId)>,
        min_victim_len: usize,
        max_victim_len: usize,
    ) -> Vec<RewrittenCaller> {
        let to_rewrite: Vec<(LiveId, &LinkItem)> = to_rewrite_ids
            .iter()
            .filter_map(|&cid| table.get(self.items[cid].name).map(|item| (cid, item)))
            .collect();

        let rewrite_one = |cid: LiveId, item: &LinkItem| -> Option<RewrittenCaller> {
            let mut replaced_refs: Vec<(LiveId, LiveId)> = Vec::new();
            for referenced in &item.refs {
                if let Some(&(victim_id, winner_id)) = survivor.get(referenced.as_str()) {
                    replaced_refs.push((victim_id, winner_id));
                }
            }
            if replaced_refs.is_empty() {
                return None;
            }
            let (js, map) = crate::minify::apply_renames_mapped_with(&item.js, &item.map, |id| {
                let len = id.len();
                if len < min_victim_len || len > max_victim_len {
                    return None;
                }
                survivor
                    .get(id)
                    .map(|&(_, winner_id)| self.items[winner_id].name.as_str())
            });
            let js_changed = js != item.js;
            Some(RewrittenCaller {
                cid,
                js,
                map,
                replaced_refs,
                js_changed,
            })
        };

        let workers = crate::par::num_threads();
        if to_rewrite.len() > 64 && workers > 1 {
            let n_chunks = (workers * 4).clamp(1, to_rewrite.len());
            let chunk_size = to_rewrite.len().div_ceil(n_chunks).max(1);
            let chunks: Vec<&[(LiveId, &LinkItem)]> = to_rewrite.chunks(chunk_size).collect();
            crate::par::map(&chunks, |chunk| {
                chunk
                    .iter()
                    .filter_map(|&(cid, item)| rewrite_one(cid, item))
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect()
        } else {
            to_rewrite
                .iter()
                .filter_map(|&(cid, item)| rewrite_one(cid, item))
                .collect()
        }
    }

    /// Re-hashes only the functions whose JS text changed in the previous round, updates their
    /// bucket membership, and discovers newly exposed duplicate groups in O(changed functions).
    fn rehash_and_find_groups(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        rewritten_fn_ids: &[LiveId],
    ) -> Vec<IdGroup> {
        let _prof = crate::profile::scope("link.dedup.rehash");
        let dirty_items: Vec<(LiveId, &LinkItem)> = rewritten_fn_ids
            .iter()
            .filter_map(|&cid| table.get(self.items[cid].name).map(|item| (cid, item)))
            .collect();
        let rehashed = hash_item_pairs(&dirty_items);

        self.dirty_hashes.clear();
        for (cid, new_hash, is_fast) in rehashed {
            self.items[cid].set_fast_body(is_fast);
            let old_hash = self.items[cid].fn_hash;
            if new_hash == old_hash {
                if matches!(self.hash_buckets.get(&old_hash), Some(BucketEntry::Many(_))) {
                    self.dirty_hashes.push(old_hash);
                }
                continue;
            }
            prune_bucket(&mut self.hash_buckets, old_hash, |id| id != cid);
            self.items[cid].fn_hash = new_hash;
            insert_into_bucket(
                &mut self.hash_buckets,
                new_hash,
                cid,
                &mut self.dirty_hashes,
                true,
            );
        }
        if self.dirty_hashes.is_empty() {
            return Vec::new();
        }
        self.dirty_hashes.sort_unstable();
        self.dirty_hashes.dedup();
        groups_from_buckets(
            &self.dirty_hashes,
            &mut self.hash_buckets,
            &self.items,
            |_, name| table.get(name),
        )
    }
}

fn hash_fn_ids(
    fn_ids: &[LiveId],
    live_items: &IndexVec<LiveId, &LinkItem>,
) -> Vec<(LiveId, u64, bool)> {
    let workers = crate::par::num_threads();
    if fn_ids.len() > 256 && workers > 1 {
        let n_chunks = (workers * 8).clamp(1, fn_ids.len());
        let chunk_size = fn_ids.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[LiveId]> = fn_ids.chunks(chunk_size).collect();
        crate::par::map(&chunks, |chunk| {
            chunk
                .iter()
                .map(|&id| {
                    let (digest, is_fast) = hash_item_body(live_items[id]);
                    (id, digest, is_fast)
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        fn_ids
            .iter()
            .map(|&id| {
                let (digest, is_fast) = hash_item_body(live_items[id]);
                (id, digest, is_fast)
            })
            .collect()
    }
}

fn hash_item_pairs(dirty_items: &[(LiveId, &LinkItem)]) -> Vec<(LiveId, u64, bool)> {
    let workers = crate::par::num_threads();
    if dirty_items.len() > 256 && workers > 1 {
        let n_chunks = (workers * 4).clamp(1, dirty_items.len());
        let chunk_size = dirty_items.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[(LiveId, &LinkItem)]> = dirty_items.chunks(chunk_size).collect();
        crate::par::map(&chunks, |chunk| {
            chunk
                .iter()
                .map(|&(cid, item)| {
                    let (digest, is_fast) = hash_item_body(item);
                    (cid, digest, is_fast)
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        dirty_items
            .iter()
            .map(|&(cid, item)| {
                let (digest, is_fast) = hash_item_body(item);
                (cid, digest, is_fast)
            })
            .collect()
    }
}

fn insert_into_bucket(
    hash_buckets: &mut IdentityMap<BucketEntry>,
    digest: u64,
    id: LiveId,
    dirty_hashes: &mut Vec<u64>,
    push_on_many: bool,
) {
    match hash_buckets.entry(digest) {
        std::collections::hash_map::Entry::Vacant(entry) => {
            entry.insert(BucketEntry::Single(id));
        }
        std::collections::hash_map::Entry::Occupied(mut entry) => match entry.get_mut() {
            BucketEntry::Single(first) => {
                let first_id = *first;
                *entry.get_mut() = BucketEntry::Many(vec![first_id, id]);
                dirty_hashes.push(digest);
            }
            BucketEntry::Many(vec) => {
                vec.push(id);
                if push_on_many {
                    dirty_hashes.push(digest);
                }
            }
        },
    }
}

fn prune_bucket(
    hash_buckets: &mut IdentityMap<BucketEntry>,
    digest: u64,
    mut keep: impl FnMut(LiveId) -> bool,
) {
    let action = match hash_buckets.get_mut(&digest) {
        Some(BucketEntry::Many(vec)) => {
            vec.retain(|&id| keep(id));
            if vec.is_empty() {
                Some(None)
            } else if vec.len() == 1 {
                Some(Some(vec[0]))
            } else {
                None
            }
        }
        Some(BucketEntry::Single(id)) if !keep(*id) => Some(None),
        _ => None,
    };
    if let Some(replacement) = action {
        match replacement {
            Some(single) => {
                hash_buckets.insert(digest, BucketEntry::Single(single));
            }
            None => {
                hash_buckets.remove(&digest);
            }
        }
    }
}

/// Merges every reachable function that prints another one's body, and redirects the references.
///
/// `pinned` names items that must survive under their own name whatever their text says. Late
/// lowering's committed native items are the case: the artifact's representation identity is
/// written out of exactly those names.
pub(crate) fn merge_duplicates(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    pinned: &BTreeSet<JsName>,
    opts: &crate::opts::Opts,
    mut conflicts: Option<&mut Vec<ConflictRecord>>,
) -> DedupSummary {
    let mut summary = DedupSummary::default();
    if !PassConfig::from_opts(opts).link_dedup() || reachable.len() < 2 {
        return summary;
    }

    let Some((mut state, mut groups)) = DedupState::build(table, reachable, pinned, opts.roots())
    else {
        return summary;
    };

    for group in &groups {
        if let Some(item) = table.get_mut(state.items[group.winner].name) {
            item.optimization.select(
                "link-dedup",
                "merged-duplicate-bodies",
                format!(
                    "{} further reachable items print this body under another name",
                    group.victims.len()
                ),
            );
        }
    }

    for round in 0..MAX_ROUNDS {
        let rewritten_fn_ids =
            state.commit_round(table, &groups, &mut summary, conflicts.as_deref_mut());
        if round + 1 == MAX_ROUNDS || rewritten_fn_ids.is_empty() {
            break;
        }
        groups = state.rehash_and_find_groups(table, &rewritten_fn_ids);
        if groups.is_empty() {
            break;
        }
    }
    summary
}

/// Resolves exact body groups for every hash bucket in `dirty_hashes`, returning groups sorted
/// deterministically by ascending `winner` ID (`JsName` order).
fn groups_from_buckets<'a>(
    dirty_hashes: &[u64],
    hash_buckets: &mut IdentityMap<BucketEntry>,
    items: &IndexVec<LiveId, LiveItemState<'_>>,
    mut get_item: impl FnMut(LiveId, &JsName) -> Option<&'a LinkItem>,
) -> Vec<IdGroup> {
    let mut groups = Vec::new();
    for &digest in dirty_hashes {
        let Some(BucketEntry::Many(ids)) = hash_buckets.get_mut(&digest) else {
            continue;
        };
        if ids.len() < 2 {
            continue;
        }
        // Keep bucket IDs strictly ascending so `ids[0]` is always the smallest `JsName`.
        if !ids.windows(2).all(|w| w[0] < w[1]) {
            ids.sort_unstable();
        }
        let mut views: Vec<(LiveId, BodyView<'a>)> = Vec::with_capacity(ids.len());
        for &id in ids.iter() {
            let st = &items[id];
            if let Some(item) = get_item(id, st.name) {
                views.push((id, body_view(item, st.is_fast_body())));
            }
        }
        if views.len() < 2 {
            continue;
        }
        let all_equal = views[1..].iter().all(|(_, view)| view == &views[0].1);
        if all_equal {
            let winner = views[0].0;
            let victims: Vec<LiveId> = views[1..]
                .iter()
                .map(|&(id, _)| id)
                .filter(|&id| items[id].mergeable())
                .collect();
            if !victims.is_empty() {
                groups.push(IdGroup { winner, victims });
            }
            continue;
        }
        // Exact tie-break for true 64-bit hash collisions: partition by full `BodyView`.
        let mut exact: BTreeMap<BodyView<'a>, Vec<LiveId>> = BTreeMap::new();
        for (id, view) in views {
            exact.entry(view).or_default().push(id);
        }
        for members in exact.into_values() {
            if members.len() < 2 {
                continue;
            }
            let winner = members[0];
            let victims: Vec<LiveId> = members[1..]
                .iter()
                .copied()
                .filter(|&id| items[id].mergeable())
                .collect();
            if !victims.is_empty() {
                groups.push(IdGroup { winner, victims });
            }
        }
    }
    groups.sort_unstable_by_key(|group| group.winner);
    groups
}

/// Decides whether `duplicate.jir` replaces the winner's current `cur_jir` under [`merge_aliases`]
/// (and records any alias conflict for the autopsy) without eagerly cloning intermediate bodies.
fn decide_alias_body(
    winner: &LinkItem,
    cur_jir: &LinkJir,
    duplicate: &LinkItem,
    conflicts: Option<&mut Vec<ConflictRecord>>,
) -> bool {
    let (Some(left), Some(right)) = (cur_jir.summary(), duplicate.jir.summary()) else {
        return !cur_jir.has_body() && duplicate.jir.has_body();
    };
    let take_right = match merge_aliases(left, right) {
        MergeDecision::Merge | MergeDecision::Available(Side::Left) | MergeDecision::Error(_) => {
            false
        }
        MergeDecision::Available(Side::Right) => true,
        MergeDecision::Choose { keep, .. } => {
            if let Some(conflicts) = conflicts {
                conflicts.push(alias_conflict_with_jir(winner, cur_jir, duplicate));
            }
            keep == Side::Right
        }
    };
    take_right || (!cur_jir.has_body() && duplicate.jir.has_body())
}

/// Folds each group's duplicates into its survivor and points every remaining item at it.
#[cfg(test)]
fn commit(
    table: &mut BTreeMap<JsName, LinkItem>,
    groups: &[Group],
    live: &mut BTreeSet<JsName>,
    summary: &mut DedupSummary,
    mut conflicts: Option<&mut Vec<ConflictRecord>>,
) {
    let victim_count: usize = groups.iter().map(|group| group.victims.len()).sum();
    let mut survivor: LookupMap<&str, &JsName> = LookupMap::with_capacity(victim_count);
    for group in groups {
        for victim in &group.victims {
            survivor.insert(victim.as_str(), &group.winner);
        }
    }

    for group in groups {
        let mut bytes_saved = 0;
        // Temporarily move the survivor out of `table` so each victim can be borrowed mutably
        // in place without cloning `LinkItem` or its decoded `LinkJir` body.
        let (winner_key, mut winner) = table
            .remove_entry(&group.winner)
            .expect("a merge group's surviving item is in the table");
        for victim in &group.victims {
            debug_assert_ne!(victim, &winner_key);
            let Some(duplicate) = table.get_mut(victim) else {
                continue;
            };
            bytes_saved += duplicate.js.len();
            // These two are **not** one item: their type arguments differ, so their JIR bodies
            // differ for good reason, and the proof that merging them is sound is the printed text
            // this pass has already compared. Choose one deterministic alias body for the survivor
            // instead of running the same-name duplicate merge, which would treat distinct generic
            // instantiations as a conflict and drop late-IR availability.
            if decide_alias_body(&winner, &winner.jir, duplicate, conflicts.as_deref_mut()) {
                winner.jir = std::mem::take(&mut duplicate.jir);
            }
            // The analyses that produced their metadata ran in two compilation contexts and may
            // have found different facts; the union is what is kept.
            winner.merge_duplicate_metadata(duplicate);
            absorb_zombies(&mut winner, duplicate);
        }
        winner.optimization.apply("link-dedup");
        table.insert(winner_key, winner);

        let record = summary
            .records
            .entry(group.winner.clone())
            .or_insert_with(|| DedupRecord {
                winner: group.winner.clone(),
                merged: BTreeSet::new(),
                bytes_saved: 0,
            });
        record.merged.extend(group.victims.iter().cloned());
        record.bytes_saved += bytes_saved;
    }

    let to_rewrite: Vec<&LinkItem> = live
        .iter()
        .filter(|name| !survivor.contains_key(name.as_str()))
        .filter_map(|name| table.get(name))
        .filter(|item| {
            item.refs
                .iter()
                .any(|referenced| survivor.contains_key(referenced.as_str()))
        })
        .collect();

    let rewritten: Vec<(JsName, String, ItemMap, BTreeSet<JsName>)> = to_rewrite
        .iter()
        .map(|&item| {
            let (js, map) = crate::minify::apply_renames_mapped_with(&item.js, &item.map, |id| {
                survivor.get(id).map(|winner| winner.as_str())
            });
            let refs: BTreeSet<JsName> = item
                .refs
                .iter()
                .map(|referenced| match survivor.get(referenced.as_str()) {
                    Some(winner) => (*winner).clone(),
                    None => referenced.clone(),
                })
                .collect();
            (item.name.clone(), js, map, refs)
        })
        .collect();
    drop(to_rewrite);

    for (name, js, map, refs) in rewritten {
        if let Some(item) = table.get_mut(&name) {
            item.js = js;
            item.map = map;
            item.refs = refs;
        }
    }

    for group in groups {
        for victim in &group.victims {
            live.remove(victim);
        }
    }
}

/// The autopsy record for two aliases whose bodies differ. Their bodies are already decoded — this
/// pass runs after the reachable ones were — so nothing is inflated here.
fn alias_conflict_with_jir(
    winner: &LinkItem,
    winner_jir: &LinkJir,
    duplicate: &LinkItem,
) -> ConflictRecord {
    let entry = |item: &LinkItem, jir: &LinkJir| conflict::ConflictEntry {
        origin: item.crate_name.clone(),
        path: item.debug_path.clone(),
        hashes: jir.summary().and_then(|summary| {
            conflict::BodyHashes::from_options(summary.body_hash(), summary.semantic_hash())
        }),
    };
    let entries = vec![entry(winner, winner_jir), entry(duplicate, &duplicate.jir)];
    let name = winner.name.as_str().to_owned();
    let normalized = |jir: &LinkJir| {
        let body = jir.body()?;
        let interns = jir.interns()?;
        Some(crate::jir::summary::NormalizedBody::of(body, interns))
    };
    match (normalized(winner_jir), normalized(&duplicate.jir)) {
        (Some(left), Some(right)) => {
            let origins = winner_jir.origins().zip(duplicate.jir.origins());
            ConflictRecord::of(&name, ConflictRelation::Alias, &left, &right, origins)
                .with_entries(entries)
        }
        _ => ConflictRecord::undecodable(
            name,
            ConflictRelation::Alias,
            "a body was not decoded",
            entries,
        ),
    }
}

/// Adds the duplicate's unlowered constructs to the item that now stands for it.
///
/// A zombie is only an error when the program can reach it, and both items were reachable a moment
/// ago, so the union is what keeps the same set reported.
fn absorb_zombies(winner: &mut LinkItem, duplicate: &LinkItem) {
    for zombie in &duplicate.zombies {
        let known = winner
            .zombies
            .iter()
            .any(|known| known.loc == zombie.loc && known.message == zombie.message);
        if !known {
            winner.zombies.push(zombie.clone());
        }
    }
}

#[inline]
fn fast_non_recursive_rest<'a>(code: &'a str, name: &str) -> Option<&'a str> {
    let rest = code
        .strip_prefix("function ")
        .and_then(|s| s.strip_prefix(name))?;
    if rest.starts_with('(')
        && crate::jslex::is_ascii_ident(name)
        && name != "function"
        && (rest.len() < name.len() || !rest.contains(name))
    {
        Some(rest)
    } else {
        None
    }
}

fn hash_item_body(item: &LinkItem) -> (u64, bool) {
    let code = item.code();
    let name = item.name.as_str();
    let mut hasher = BodyHasher::new();
    if let Some(rest) = fast_non_recursive_rest(code, name) {
        hasher.write_piece("function ");
        hasher.write_piece(rest);
        return (hasher.finish(), true);
    }
    let mut cursor = 0;
    crate::minify::for_each_ident(code, |at, ident| {
        if ident == name {
            hasher.write_piece(&code[cursor..at]);
            cursor = at + ident.len();
        }
    });
    hasher.write_piece(&code[cursor..]);
    (hasher.finish(), false)
}

fn body_view(item: &LinkItem, known_fast: bool) -> BodyView<'_> {
    let code = item.code();
    let name = item.name.as_str();
    if known_fast {
        return BodyView::Fast(&code["function ".len() + name.len()..]);
    }
    let pieces = body(item);
    if pieces.len() == 2 && pieces[0] == "function " {
        BodyView::Fast(pieces[1])
    } else {
        BodyView::Pieces(pieces)
    }
}

/// Reference round-by-round group finder kept for unit tests and parity verification.
#[cfg(test)]
fn duplicate_groups(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    pinned: &BTreeSet<JsName>,
    extra_roots: &[String],
) -> Vec<Group> {
    let mut buckets: BTreeMap<Vec<&str>, Vec<(&JsName, &LinkItem)>> = BTreeMap::new();
    for name in live {
        let Some((name, item)) = table.get_key_value(name) else {
            continue;
        };
        if item.kind != ItemKind::Fn {
            continue;
        }
        buckets.entry(body(item)).or_default().push((name, item));
    }
    let mut extra_roots_set: LookupSet<&str> = LookupSet::with_capacity(extra_roots.len());
    for root in extra_roots {
        extra_roots_set.insert(root.as_str());
    }
    let mut groups = Vec::new();
    for members in buckets.into_values() {
        if members.len() < 2 {
            continue;
        }
        let winner = members[0].0.clone();
        let victims: Vec<JsName> = members[1..]
            .iter()
            .filter(|&&(name, item)| is_mergeable(item, name, pinned, &extra_roots_set))
            .map(|&(name, _)| name.clone())
            .collect();
        if victims.is_empty() {
            continue;
        }
        groups.push(Group { winner, victims });
    }
    groups.sort_by(|a, b| a.winner.cmp(&b.winner));
    groups
}

/// The item's code cut at every occurrence of its own name.
///
/// Joining the pieces with the name reconstructs the code, so two items whose pieces are equal
/// print the same body under two names and nothing else.
fn body(item: &LinkItem) -> Vec<&str> {
    let code = item.code();
    let name = item.name.as_str();
    if let Some(rest) = fast_non_recursive_rest(code, name) {
        return vec!["function ", rest];
    }
    let mut pieces = Vec::new();
    let mut cursor = 0;
    crate::minify::for_each_ident(code, |at, ident| {
        if ident == name {
            pieces.push(&code[cursor..at]);
            cursor = at + ident.len();
        }
    });
    pieces.push(&code[cursor..]);
    pieces
}

/// Whether an item may lose its name to an identical one.
fn is_mergeable(
    item: &LinkItem,
    name: &JsName,
    pinned: &BTreeSet<JsName>,
    extra_roots: &LookupSet<&str>,
) -> bool {
    item.linkage.is_internal() && !pinned.contains(name) && !extra_roots.contains(name.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::{ItemMap, Linkage};

    fn item(name: &str, js: &str) -> LinkItem {
        let mut refs = BTreeSet::new();
        crate::minify::for_each_ident(js, |_, ident| {
            if ident != name && ident.contains("$h") {
                refs.insert(JsName::new(ident.to_owned()));
            }
        });
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: js.to_owned(),
            refs,
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        }
    }

    fn table(items: Vec<LinkItem>) -> BTreeMap<JsName, LinkItem> {
        items
            .into_iter()
            .map(|item| (item.name.clone(), item))
            .collect()
    }

    fn live(table: &BTreeMap<JsName, LinkItem>) -> BTreeSet<JsName> {
        table.keys().cloned().collect()
    }

    fn merged(groups: &[Group]) -> Vec<(String, Vec<String>)> {
        groups
            .iter()
            .map(|group| {
                (
                    group.winner.as_str().to_owned(),
                    group
                        .victims
                        .iter()
                        .map(|victim| victim.as_str().to_owned())
                        .collect(),
                )
            })
            .collect()
    }

    #[test]
    fn a_body_is_cut_at_its_own_name_and_nowhere_else() {
        let self_call = item(
            "count$ha",
            "function count$ha(n) { return n ? count$ha(n - 1) : other$hz(n); }\n",
        );
        assert_eq!(
            body(&self_call),
            [
                "function ",
                "(n) { return n ? ",
                "(n - 1) : other$hz(n); }\n"
            ]
        );

        // A comment naming the item is stripped with the header, and a string spelling it is text.
        let commented = item(
            "count$ha",
            "\n// crate::count\nfunction count$ha() { return \"count$ha\"; }\n",
        );
        assert_eq!(
            body(&commented),
            ["function ", "() { return \"count$ha\"; }\n"]
        );
    }

    #[test]
    fn identical_bodies_merge_into_the_smallest_name() {
        let duplicate = "function z_dup$h2(x) { return x + 1; }\n";
        let mut table = table(vec![
            item("z_dup$h2", duplicate),
            item("a_dup$h1", "function a_dup$h1(x) { return x + 1; }\n"),
            item("m_other$h3", "function m_other$h3(x) { return x + 2; }\n"),
            item(
                "caller$h0",
                "function caller$h0(x) { return z_dup$h2(x) + m_other$h3(x); }\n",
            ),
        ]);
        let live = live(&table);
        let groups = duplicate_groups(&table, &live, &BTreeSet::new(), &[]);
        assert_eq!(
            merged(&groups),
            [("a_dup$h1".to_owned(), vec!["z_dup$h2".to_owned()])]
        );

        let mut live = live;
        let mut summary = DedupSummary::default();
        commit(&mut table, &groups, &mut live, &mut summary, None);

        let caller = &table[&JsName::new("caller$h0".to_owned())];
        assert!(
            caller.js.contains("return a_dup$h1(x) + m_other$h3(x)"),
            "{}",
            caller.js
        );
        assert_eq!(
            caller.refs,
            BTreeSet::from([
                JsName::new("a_dup$h1".to_owned()),
                JsName::new("m_other$h3".to_owned()),
            ])
        );
        assert!(!live.contains(&JsName::new("z_dup$h2".to_owned())));
        assert!(table[&JsName::new("a_dup$h1".to_owned())]
            .optimization
            .applied
            .contains("link-dedup"));
        let records: Vec<_> = summary.records().collect();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].winner.as_str(), "a_dup$h1");
        assert_eq!(
            records[0].merged,
            BTreeSet::from([JsName::new("z_dup$h2".to_owned())])
        );
        assert_eq!(records[0].bytes_saved, duplicate.len());
    }

    #[test]
    fn a_self_recursive_duplicate_merges_and_keeps_calling_itself() {
        let mut table = table(vec![
            item(
                "down_b$h2",
                "function down_b$h2(n) { return n ? down_b$h2(n - 1) : 0; }\n",
            ),
            item(
                "down_a$h1",
                "function down_a$h1(n) { return n ? down_a$h1(n - 1) : 0; }\n",
            ),
        ]);
        let mut live = live(&table);
        let groups = duplicate_groups(&table, &live, &BTreeSet::new(), &[]);
        assert_eq!(
            merged(&groups),
            [("down_a$h1".to_owned(), vec!["down_b$h2".to_owned()])]
        );
        commit(
            &mut table,
            &groups,
            &mut live,
            &mut DedupSummary::default(),
            None,
        );
        assert_eq!(
            table[&JsName::new("down_a$h1".to_owned())].js,
            "function down_a$h1(n) { return n ? down_a$h1(n - 1) : 0; }\n"
        );
    }

    /// A body that calls itself and a body that calls the twin are not the same code: merging them
    /// would turn a terminating call into an unbounded recursion.
    #[test]
    fn a_call_to_a_twin_never_merges_with_a_call_to_oneself() {
        let table = table(vec![
            item(
                "leaf$h1",
                "function leaf$h1(n) { return n ? leaf$h1(n - 1) : 0; }\n",
            ),
            item(
                "hop$h2",
                "function hop$h2(n) { return n ? leaf$h1(n - 1) : 0; }\n",
            ),
        ]);
        assert!(duplicate_groups(&table, &live(&table), &BTreeSet::new(), &[]).is_empty());
    }

    /// Mutual recursion keeps the callee's name in the text, so two such pairs never compare equal.
    #[test]
    fn mutually_recursive_pairs_are_left_alone() {
        let table = table(vec![
            item(
                "even_a$h1",
                "function even_a$h1(n) { return odd_a$h2(n); }\n",
            ),
            item(
                "odd_a$h2",
                "function odd_a$h2(n) { return even_a$h1(n); }\n",
            ),
            item(
                "even_b$h3",
                "function even_b$h3(n) { return odd_b$h4(n); }\n",
            ),
            item(
                "odd_b$h4",
                "function odd_b$h4(n) { return even_b$h3(n); }\n",
            ),
        ]);
        assert!(duplicate_groups(&table, &live(&table), &BTreeSet::new(), &[]).is_empty());
    }

    /// Merging a callee makes two callers that differed only in which twin they named identical,
    /// which is the whole reason the pass runs to a fixed point.
    #[test]
    fn a_later_round_merges_what_the_first_one_exposed() {
        let mut table = table(vec![
            item("leaf_a$h1", "function leaf_a$h1(x) { return x + 1; }\n"),
            item("leaf_b$h2", "function leaf_b$h2(x) { return x + 1; }\n"),
            item(
                "use_a$h3",
                "function use_a$h3(x) { return leaf_a$h1(x) * 2; }\n",
            ),
            item(
                "use_b$h4",
                "function use_b$h4(x) { return leaf_b$h2(x) * 2; }\n",
            ),
            item(
                "root$h0",
                "function root$h0(x) { return use_a$h3(x) + use_b$h4(x); }\n",
            ),
        ]);
        let mut live = live(&table);
        let mut summary = DedupSummary::default();
        let mut groups = duplicate_groups(&table, &live, &BTreeSet::new(), &[]);
        let mut rounds = 0;
        while !groups.is_empty() && rounds < MAX_ROUNDS {
            commit(&mut table, &groups, &mut live, &mut summary, None);
            groups = duplicate_groups(&table, &live, &BTreeSet::new(), &[]);
            rounds += 1;
        }

        assert_eq!(rounds, 2);
        let winners: Vec<&str> = summary
            .records()
            .map(|record| record.winner.as_str())
            .collect();
        assert_eq!(winners, ["leaf_a$h1", "use_a$h3"]);
        assert!(
            table[&JsName::new("root$h0".to_owned())]
                .js
                .contains("return use_a$h3(x) + use_a$h3(x)"),
            "{}",
            table[&JsName::new("root$h0".to_owned())].js
        );
    }

    #[test]
    fn a_named_item_survives_and_absorbs_the_others() {
        let mut exported = item("dup_z$h2", "function dup_z$h2(x) { return x; }\n");
        exported.linkage = Linkage::exported("dup_z$h2".into());
        let mut rooted = item("dup_y$h3", "function dup_y$h3(x) { return x; }\n");
        rooted.linkage = Linkage::rooted("dup_y$h3".into());
        let table = table(vec![
            exported,
            rooted,
            item("dup_a$h1", "function dup_a$h1(x) { return x; }\n"),
        ]);

        // The smallest name wins, and neither named item may be merged away.
        let groups = duplicate_groups(&table, &live(&table), &BTreeSet::new(), &[]);
        assert!(groups.is_empty());

        // With a mergeable member the group forms, and the named ones still stay.
        let mut with_plain = table;
        let plain = item("dup_b$h4", "function dup_b$h4(x) { return x; }\n");
        with_plain.insert(plain.name.clone(), plain);
        let groups = duplicate_groups(&with_plain, &live(&with_plain), &BTreeSet::new(), &[]);
        assert_eq!(
            merged(&groups),
            [("dup_a$h1".to_owned(), vec!["dup_b$h4".to_owned()])]
        );
    }

    #[test]
    fn a_pinned_item_keeps_its_own_name() {
        let table = table(vec![
            item("dup_a$h1", "function dup_a$h1(x) { return x; }\n"),
            item("dup_b$h2", "function dup_b$h2(x) { return x; }\n"),
        ]);
        let pinned = BTreeSet::from([JsName::new("dup_b$h2".to_owned())]);
        assert!(duplicate_groups(&table, &live(&table), &pinned, &[]).is_empty());
    }

    #[test]
    fn a_string_that_spells_an_item_is_never_redirected() {
        let mut table = table(vec![
            item("dup_a$h1", "function dup_a$h1(x) { return x; }\n"),
            item("dup_b$h2", "function dup_b$h2(x) { return x; }\n"),
            item(
                "caller$h0",
                "function caller$h0(x) { return dup_b$h2(x) + \"dup_b$h2\".length + x.dup_b$h2; }\n",
            ),
        ]);
        let mut live = live(&table);
        let groups = duplicate_groups(&table, &live, &BTreeSet::new(), &[]);
        commit(
            &mut table,
            &groups,
            &mut live,
            &mut DedupSummary::default(),
            None,
        );

        assert_eq!(
            table[&JsName::new("caller$h0".to_owned())].js,
            "function caller$h0(x) { return dup_a$h1(x) + \"dup_b$h2\".length + x.dup_b$h2; }\n"
        );
    }

    #[test]
    fn merge_duplicates_runs_with_source_maps_and_rebases_columns() {
        let mut caller = item(
            "caller$h0",
            "function caller$h0(x) {\n  const first = very_long_duplicate_name$h2(x) + z$h4(x) + 1;\n  return z$h4(first) + 2;\n}\n",
        );
        let line1 = caller.js.lines().nth(1).unwrap();
        let line2 = caller.js.lines().nth(2).unwrap();
        let col_const = line1.find("const").unwrap() as u32;
        let col_long_call = line1.find("very_long_duplicate_name$h2").unwrap() as u32;
        let col_mid_plus = line1.find("+ z$h4").unwrap() as u32;
        let col_short_call = line1.find("z$h4").unwrap() as u32;
        let col_tail_one = line1.find("+ 1;").unwrap() as u32;
        let col_line2_call = line2.find("z$h4").unwrap() as u32;
        let col_line2_two = line2.find("+ 2;").unwrap() as u32;
        let seg = |line, col, src_line, src_col| crate::item::MapSegment {
            line,
            col,
            source: 0,
            src_line,
            src_col,
            name: Some(0),
        };
        caller.map = ItemMap {
            sources: vec!["src/lib.rs".to_owned()],
            names: vec!["caller".to_owned()],
            segments: vec![
                seg(1, col_const, 10, 0),
                seg(1, col_long_call, 10, 8),
                seg(1, col_mid_plus, 10, 16),
                seg(1, col_short_call, 10, 20),
                seg(1, col_tail_one, 10, 28),
                seg(2, col_line2_call, 11, 4),
                seg(2, col_line2_two, 11, 12),
            ],
        };

        let mut table = table(vec![
            item("a$h1", "function a$h1(x) { return x + 1; }\n"),
            item(
                "very_long_duplicate_name$h2",
                "function very_long_duplicate_name$h2(x) { return x + 1; }\n",
            ),
            item(
                "long_winner_name$h3",
                "function long_winner_name$h3(x) { return x + 2; }\n",
            ),
            item("z$h4", "function z$h4(x) { return x + 2; }\n"),
            caller,
        ]);
        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_source_map(true);

        let summary = merge_duplicates(&mut table, &reachable, &BTreeSet::new(), &opts, None);
        assert!(summary.references_changed());
        assert_eq!(summary.records().count(), 2);

        let caller = &table[&JsName::new("caller$h0".to_owned())];
        assert_eq!(
            caller.js,
            "function caller$h0(x) {\n  const first = a$h1(x) + long_winner_name$h3(x) + 1;\n  return long_winner_name$h3(first) + 2;\n}\n"
        );
        let rewritten_lines: Vec<&str> = caller.js.lines().collect();
        let expected_tokens = [
            (1usize, "const"),
            (1, "a$h1"),
            (1, "+ long_winner_name$h3"),
            (1, "long_winner_name$h3"),
            (1, "+ 1;"),
            (2, "long_winner_name$h3"),
            (2, "+ 2;"),
        ];
        assert_eq!(caller.map.segments.len(), expected_tokens.len());
        for (segment, &(expected_line, expected_prefix)) in
            caller.map.segments.iter().zip(&expected_tokens)
        {
            assert_eq!(segment.line as usize, expected_line);
            let col = segment.col as usize;
            assert!(
                rewritten_lines[segment.line as usize][col..].starts_with(expected_prefix),
                "line {} col {} points at `{}` instead of `{expected_prefix}`",
                segment.line,
                segment.col,
                &rewritten_lines[segment.line as usize][col..]
            );
        }
    }

    #[test]
    fn commit_moves_decoded_jir_body_from_victim_without_losing_victim_js() {
        use crate::jir::interns::{Interns, StrId};
        use crate::jir::origin::OriginTable;
        use crate::jir::semantic::{
            AbiSignature, BasicBlock, Body, BodySemantic, DefinitionId, FnBody, ItemId, Signature,
            Terminator,
        };
        use crate::jir::summary::ItemSummary;
        use crate::jir::types::TypeId;
        use mires_object::index_vec::IndexVec;
        use std::sync::Arc;

        let shared = Arc::new(Interns::default());
        let id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 7,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(0),
                abi: AbiSignature::default(),
            },
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let summary = ItemSummary::synthetic_available(JsName::from("dup_b$h2"), Some(id))
            .with_hashes(hash, hash);

        let winner = item("dup_a$h1", "function dup_a$h1(x) { return x + 1; }\n");
        let victim_js = "function dup_b$h2(x) { return x + 1; }\n";
        let mut victim = item("dup_b$h2", victim_js);
        victim.jir = LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), shared);

        let mut table = table(vec![winner, victim]);
        let mut live = live(&table);
        let groups = duplicate_groups(&table, &live, &BTreeSet::new(), &[]);
        let mut dedup_summary = DedupSummary::default();
        commit(&mut table, &groups, &mut live, &mut dedup_summary, None);

        let winner_after = &table[&JsName::new("dup_a$h1".to_owned())];
        let victim_after = &table[&JsName::new("dup_b$h2".to_owned())];
        assert!(winner_after.jir.body().is_some());
        assert!(
            victim_after.jir.body().is_none(),
            "victim's decoded JIR body must be moved rather than cloned"
        );
        assert_eq!(
            victim_after.js, victim_js,
            "victim JS stays intact in table for dropped-bytes reporting"
        );
    }

    #[test]
    fn parallel_dedup_groups_and_commit_match_sequential_reference() {
        // Exercises parallel thresholds (`fn_items.len() > 256`, `to_rewrite.len() > 64`),
        // non-recursive fast-path `body()`, self-recursive fallback `body()`, string literals,
        // property accesses, and source-map column rebasing.
        let mut items: Vec<LinkItem> = Vec::with_capacity(420);
        // 80 duplicate pairs (160 items) + 80 unique items + 100 callers referencing victims
        // + 80 self-recursive pairs (160 items).
        for g in 0..80usize {
            let a = format!("dup_a_{g:03}$h{g:016x}");
            let b = format!("dup_b_{g:03}$h{:016x}", g + 1000);
            items.push(item(
                &a,
                &format!("function {a}(x) {{ return x + {g}; }}\n"),
            ));
            items.push(item(
                &b,
                &format!("function {b}(x) {{ return x + {g}; }}\n"),
            ));
        }
        for g in 0..40usize {
            let a = format!("rec_a_{g:03}$h{:016x}", g + 2000);
            let b = format!("rec_b_{g:03}$h{:016x}", g + 3000);
            items.push(item(
                &a,
                &format!("function {a}(n) {{ return n ? {a}(n - 1) + {g} : 0; }}\n"),
            ));
            items.push(item(
                &b,
                &format!("function {b}(n) {{ return n ? {b}(n - 1) + {g} : 0; }}\n"),
            ));
        }
        for c in 0..100usize {
            let g = c % 80;
            let victim = format!("dup_b_{g:03}$h{:016x}", g + 1000);
            let rec_victim = format!("rec_b_{:03}$h{:016x}", c % 40, (c % 40) + 3000);
            let name = format!("caller_{c:03}$h{:016x}", c + 4000);
            let js = format!(
                "function {name}(x) {{\n  return {victim}(x) + {rec_victim}(x) + \"{victim}\".length + x.{victim} + {c};\n}}\n"
            );
            let mut caller = item(&name, &js);
            if c % 5 == 0 {
                let line1 = js.lines().nth(1).unwrap();
                let col_v = line1.find(&victim).unwrap() as u32;
                let col_r = line1.find(&rec_victim).unwrap() as u32;
                caller.map = ItemMap {
                    sources: vec!["src/lib.rs".to_owned()],
                    names: vec![name],
                    segments: vec![
                        crate::item::MapSegment {
                            line: 1,
                            col: col_v,
                            source: 0,
                            src_line: 10,
                            src_col: 0,
                            name: Some(0),
                        },
                        crate::item::MapSegment {
                            line: 1,
                            col: col_r,
                            source: 0,
                            src_line: 10,
                            src_col: 12,
                            name: None,
                        },
                    ],
                };
            }
            items.push(caller);
        }

        // Verify `body()` fast path equals full-lexer body split on every item.
        for it in &items {
            let code = it.code();
            let name = it.name.as_str();
            let mut ref_pieces = Vec::new();
            let mut cursor = 0;
            crate::minify::for_each_ident(code, |at, ident| {
                if ident == name {
                    ref_pieces.push(&code[cursor..at]);
                    cursor = at + ident.len();
                }
            });
            ref_pieces.push(&code[cursor..]);
            assert_eq!(body(it), ref_pieces, "body mismatch for {}", it.name);
        }

        let mut tbl = table(items);
        let reachable: Vec<JsName> = tbl.keys().cloned().collect();
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_source_map(true);

        let summary = merge_duplicates(&mut tbl, &reachable, &BTreeSet::new(), &opts, None);
        assert_eq!(summary.records().count(), 120);
        for c in 0..100usize {
            let g = c % 80;
            let winner = format!("dup_a_{g:03}$h{g:016x}");
            let victim = format!("dup_b_{g:03}$h{:016x}", g + 1000);
            let rec_winner = format!("rec_a_{:03}$h{:016x}", c % 40, (c % 40) + 2000);
            let name = JsName::new(format!("caller_{c:03}$h{:016x}", c + 4000));
            let caller = &tbl[&name];
            assert_eq!(
                caller.js,
                format!(
                    "function {name}(x) {{\n  return {winner}(x) + {rec_winner}(x) + \"{victim}\".length + x.{victim} + {c};\n}}\n"
                )
            );
            assert!(caller.refs.contains(winner.as_str()));
            assert!(caller.refs.contains(rec_winner.as_str()));
            assert!(!caller.refs.contains(victim.as_str()));
            if c % 5 == 0 {
                let line1 = caller.js.lines().nth(1).unwrap();
                assert!(line1[caller.map.segments[0].col as usize..].starts_with(&winner));
                assert!(line1[caller.map.segments[1].col as usize..].starts_with(&rec_winner));
            }
        }
    }

    #[test]
    fn incremental_merge_duplicates_matches_round_by_round_oracle_across_cascading_rounds() {
        // 4 cascading merge layers, self-recursion, string-literal self-name occurrences,
        // pinned/exported non-mergeable survivors, static callers, and duplicate `reachable` names.
        let mut items: Vec<LinkItem> = Vec::new();
        let mut pinned = BTreeSet::new();

        for g in 0..70usize {
            // Layer 0: 3-way leaf duplicates (some with exported/pinned variants).
            let l0 = format!("l0_a_{g:03}$h{g:016x}");
            let l1 = format!("l0_b_{g:03}$h{:016x}", g + 100);
            let l2 = format!("l0_c_{g:03}$h{:016x}", g + 200);
            items.push(item(&l0, &format!("function {l0}(x){{return x+{g};}}\n")));
            items.push(item(&l1, &format!("function {l1}(x){{return x+{g};}}\n")));
            let mut l2_item = item(&l2, &format!("function {l2}(x){{return x+{g};}}\n"));
            if g % 7 == 0 {
                l2_item.linkage = Linkage::exported(JsName::new(l2));
            } else if g % 7 == 1 {
                pinned.insert(JsName::new(l2));
            }
            items.push(l2_item);

            // Layer 1: callers of l0/l1 become identical after round 0!
            let m0 = format!("l1_a_{g:03}$h{:016x}", g + 300);
            let m1 = format!("l1_b_{g:03}$h{:016x}", g + 400);
            let mut m0_item = item(&m0, &format!("function {m0}(x){{return {l0}(x)+1;}}\n"));
            // Make some layer-1 winners non-mergeable while their victims stay mergeable.
            if g % 5 == 0 {
                m0_item.linkage = Linkage::rooted(JsName::new(m0.clone()));
            }
            items.push(m0_item);
            items.push(item(
                &m1,
                &format!("function {m1}(x){{return {l1}(x)+1;}}\n"),
            ));

            // Layer 2: callers of m0/m1 become identical after round 1!
            let t0 = format!("l2_a_{g:03}$h{:016x}", g + 500);
            let t1 = format!("l2_b_{g:03}$h{:016x}", g + 600);
            items.push(item(
                &t0,
                &format!("function {t0}(x){{return {m0}(x)*2;}}\n"),
            ));
            items.push(item(
                &t1,
                &format!("function {t1}(x){{return {m1}(x)*2;}}\n"),
            ));

            // Layer 3: callers of t0/t1 become identical after round 2!
            let u0 = format!("l3_a_{g:03}$h{:016x}", g + 700);
            let u1 = format!("l3_b_{g:03}$h{:016x}", g + 800);
            items.push(item(
                &u0,
                &format!("function {u0}(x){{return {t0}(x)-3;}}\n"),
            ));
            items.push(item(
                &u1,
                &format!("function {u1}(x){{return {t1}(x)-3;}}\n"),
            ));
        }

        // Static caller referencing victims across multiple rounds (`ItemKind::Static`).
        let mut static_caller = item(
            "vtable$h9999",
            "const vtable$h9999 = [l0_b_000$h0000000000000064, l1_b_000$h0000000000000190, l3_b_000$h0000000000000320];\n",
        );
        static_caller.kind = ItemKind::Static;
        items.push(static_caller);

        // Self-name inside string literal (must hash identically to fast path).
        let str_self_a = item(
            "str_a$h1",
            "function str_a$h1(x){return \"str_a$h1\" + x;}\n",
        );
        let str_self_b = item(
            "str_b$h2",
            "function str_b$h2(x){return \"str_a$h1\" + x;}\n",
        );
        assert_eq!(hash_item_body(&str_self_a).0, hash_item_body(&str_self_b).0);
        items.push(str_self_a);
        items.push(str_self_b);

        let mut fast_table = table(items);
        let mut ref_table = fast_table.clone();

        let mut reachable: Vec<JsName> = fast_table.keys().cloned().collect();
        // Include a duplicate entry in `reachable` to verify deduplication parity.
        reachable.push(reachable[0].clone());

        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_roots(vec!["l0_c_002$h00000000000000ca".to_owned()]);

        let fast_summary = merge_duplicates(&mut fast_table, &reachable, &pinned, &opts, None);

        // Run the reference round-by-round oracle on `ref_table`.
        let mut ref_summary = DedupSummary::default();
        let mut ref_live: BTreeSet<JsName> = reachable.iter().cloned().collect();
        let mut ref_groups = duplicate_groups(&ref_table, &ref_live, &pinned, opts.roots());
        for group in &ref_groups {
            if let Some(item) = ref_table.get_mut(&group.winner) {
                item.optimization.select(
                    "link-dedup",
                    "merged-duplicate-bodies",
                    format!(
                        "{} further reachable items print this body under another name",
                        group.victims.len()
                    ),
                );
            }
        }
        for _ in 0..MAX_ROUNDS {
            if ref_groups.is_empty() {
                break;
            }
            commit(
                &mut ref_table,
                &ref_groups,
                &mut ref_live,
                &mut ref_summary,
                None,
            );
            ref_groups = duplicate_groups(&ref_table, &ref_live, &pinned, opts.roots());
        }

        assert_eq!(fast_summary.records, ref_summary.records);
        assert_eq!(fast_table.len(), ref_table.len());
        for (name, ref_item) in &ref_table {
            let fast_item = &fast_table[name];
            assert_eq!(fast_item.js, ref_item.js, "js mismatch for {name}");
            assert_eq!(fast_item.refs, ref_item.refs, "refs mismatch for {name}");
            assert_eq!(fast_item.map, ref_item.map, "map mismatch for {name}");
            assert_eq!(
                fast_item.optimization.applied, ref_item.optimization.applied,
                "applied mismatch for {name}"
            );
            assert_eq!(
                fast_item.optimization.selections, ref_item.optimization.selections,
                "selections mismatch for {name}"
            );
        }
    }
}
