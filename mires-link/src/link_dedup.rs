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
use crate::jir::summary::{
    merge_aliases, MergeDecision, PhysicalValueFacts, Side, ThinFlags, PHYSICAL_SUMMARY_FORMAT,
};
use crate::jir::types::TypeId;
use crate::jslex::{Lexer, Token, TokenKind};
use crate::opt::pass_config::{LinkDedupMode, PassConfig};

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

/// Shape-compatibility equivalence class used by [`LinkDedupMode::ShapeSafe`] (`ReleaseSpeed`).
///
/// Two live functions with identical normalized JS bodies may merge under `ShapeSafe` iff their
/// `ShapeClass` values are equal. Keeping `Universal` (cold or IC-oblivious) disjoint from
/// `ExactTypes` (hot shape-sensitive) guarantees that cold distinct-shape functions can merge with
/// each other without ever polluting a hot function's monomorphic V8 inline caches.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum ShapeClass {
    /// Cold (diverging, non-loop drop glue, or cold-only callers) or provably free of
    /// parameter/allocation/IC-sensitive operations: merges freely with body-identical twins in
    /// this class.
    Universal,
    /// Hot shape-sensitive function keyed by its exact Rust semantic type signature
    /// (`PhysicalSummary` parameters + result `TypeId`s, eliding a provably unused `RustCall`
    /// closure environment parameter).
    ExactTypes { params: Vec<TypeId>, result: TypeId },
    /// Hot shape-sensitive function without a valid `PhysicalSummary`: fails closed by keying
    /// uniquely on its own [`LiveId`].
    Unique(LiveId),
}

/// Call-site execution context for one outgoing reference from a live caller.
///
/// Ordered `Cold < Normal < Loop` so taking the maximum over multiple occurrences of the same
/// callee inside one caller merges contexts soundly.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum RefContext {
    /// Referenced only inside `catch` handlers or `throw <expr>` statements.
    Cold,
    /// Referenced on a normal (non-loop, non-cold) execution path.
    Normal,
    /// Referenced inside a `for`/`while`/`do` loop (outside `catch`/`throw`).
    Loop,
}

/// Compact lexical IC/allocation summary of one JS function body for [`LinkDedupMode::ShapeSafe`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct JsBodyIcProfile {
    /// Whether the body unconditionally throws at top level (no `return`, no loops).
    always_throws: bool,
    /// Whether the body performs any operation whose V8 IC or `AllocationSite` could become
    /// polymorphic across distinct caller parameter/return types.
    has_shape_sensitive_ic: bool,
}

/// Whole-program coldness/hotness context for [`LinkDedupMode::ShapeSafe`], paired with a lazy
/// per-function [`ShapeClass`] cache populated only for functions in multi-member duplicate
/// buckets.
struct ShapeSafeContext {
    may_be_hot: IndexVec<LiveId, bool>,
    cache: LookupMap<LiveId, ShapeClass>,
}

impl ShapeSafeContext {
    fn build(
        live_items: &IndexVec<LiveId, &LinkItem>,
        items: &IndexVec<LiveId, LiveItemState<'_>>,
        pinned: &BTreeSet<JsName>,
        extra_roots: &LookupSet<&str>,
    ) -> Self {
        let _prof = crate::profile::scope("link.dedup.shape_safe");
        let n = live_items.len();
        let mut name_to_id: LookupMap<&str, LiveId> = LookupMap::with_capacity(n);
        for (id, st) in items.iter_enumerated() {
            name_to_id.insert(st.name.as_str(), id);
        }

        let mut is_diverging = IndexVec::from_elem(false, n);
        let mut is_drop_glue = IndexVec::from_elem(false, n);
        for (id, &item) in live_items.iter_enumerated() {
            if item.kind != ItemKind::Fn {
                continue;
            }
            let thin = item.jir.summary().and_then(|summary| summary.thin());
            is_diverging[id] = match thin {
                Some(t) => t.flags.contains(ThinFlags::IS_DIVERGING),
                None => item.code().contains("throw") && analyze_js_body_ic(item).always_throws,
            };
            is_drop_glue[id] = thin.is_some_and(|t| t.drop_glue_ty().is_some());
        }

        let caller_refs = scan_all_caller_ref_contexts(live_items, &name_to_id);

        // Propagate loop reachability iteratively along non-cold edges of non-diverging items so
        // drop glues invoked inside (or transitively from) a loop stay protected as hot.
        let mut in_loop = IndexVec::from_elem(false, n);
        let mut loop_worklist: Vec<LiveId> = Vec::new();
        for (u, refs) in caller_refs.iter_enumerated() {
            if is_diverging[u] {
                continue;
            }
            for &(v, ctx) in refs {
                if ctx == RefContext::Loop && !is_diverging[v] && !in_loop[v] {
                    in_loop[v] = true;
                    loop_worklist.push(v);
                }
            }
        }
        while let Some(u) = loop_worklist.pop() {
            for &(v, ctx) in &caller_refs[u] {
                if ctx != RefContext::Cold && !is_diverging[v] && !in_loop[v] {
                    in_loop[v] = true;
                    loop_worklist.push(v);
                }
            }
        }

        let mut inherently_cold = IndexVec::from_elem(false, n);
        for (id, &item) in live_items.iter_enumerated() {
            inherently_cold[id] = is_diverging[id]
                || (is_drop_glue[id]
                    && !in_loop[id]
                    && !crate::minify::js_contains_loop_keyword(item.code()));
        }

        let mut in_degree = IndexVec::from_elem(0u32, n);
        for (u, &item) in live_items.iter_enumerated() {
            for referenced in &item.refs {
                if let Some(&v) = name_to_id.get(referenced.as_str()) {
                    if v != u {
                        in_degree[v] = in_degree[v].saturating_add(1);
                    }
                }
            }
        }

        // Forward reachability of potentially non-cold items from external roots, exports, pinned
        // items, and unreferenced entries; anything unreached is provably cold-only.
        let mut may_be_hot = IndexVec::from_elem(false, n);
        let mut hot_worklist: Vec<LiveId> = Vec::new();
        for (id, &item) in live_items.iter_enumerated() {
            if inherently_cold[id] {
                continue;
            }
            let name = items[id].name;
            let is_root = !item.linkage.is_internal()
                || pinned.contains(name)
                || extra_roots.contains(name.as_str())
                || in_degree[id] == 0;
            if is_root {
                may_be_hot[id] = true;
                hot_worklist.push(id);
            }
        }
        if hot_worklist.is_empty() {
            // Fail closed on unrooted synthetic cycles: treat all non-inherently-cold items as hot.
            for id in live_items.indices() {
                if !inherently_cold[id] {
                    may_be_hot[id] = true;
                    hot_worklist.push(id);
                }
            }
        }
        while let Some(u) = hot_worklist.pop() {
            for &(v, ctx) in &caller_refs[u] {
                if ctx != RefContext::Cold && !inherently_cold[v] && !may_be_hot[v] {
                    may_be_hot[v] = true;
                    hot_worklist.push(v);
                }
            }
        }

        Self {
            may_be_hot,
            cache: LookupMap::default(),
        }
    }

    fn shape_class(&mut self, id: LiveId, item: &LinkItem) -> &ShapeClass {
        self.cache.entry(id).or_insert_with(|| {
            if !self.may_be_hot[id] {
                return ShapeClass::Universal;
            }
            let ic = analyze_js_body_ic(item);
            if ic.always_throws || !ic.has_shape_sensitive_ic {
                return ShapeClass::Universal;
            }
            exact_types_shape_class(id, item)
        })
    }
}

fn physical_value_has_mir_use(facts: &PhysicalValueFacts) -> bool {
    facts.field_reads > 0
        || facts.field_writes > 0
        || facts.whole_forwards > 0
        || facts.escapes
        || facts.retained
        || facts.identity_observed
        || facts.address_observed
}

fn exact_types_shape_class(id: LiveId, item: &LinkItem) -> ShapeClass {
    let Some(summary) = item.jir.summary() else {
        return ShapeClass::Unique(id);
    };
    let Some(phys) = summary.physical().filter(|phys| {
        phys.format == PHYSICAL_SUMMARY_FORMAT
            && Some(phys.semantic_hash) == summary.semantic_hash()
    }) else {
        return ShapeClass::Unique(id);
    };
    // Non-capturing `RustCall` closures have a unique anonymous closure-env `TypeId` in
    // `parameters[0]` even when the environment is completely unused in MIR (every capture read in
    // MIR projects through `parameters[0]` and increments `field_reads`/`field_writes`). Drop that
    // unused env `TypeId` and key on the spread argument tuple `TypeId` + result `TypeId`.
    let skip_unused_closure_env = summary.abi().is_some_and(|abi| abi.spread.is_some())
        && phys.parameters.len() == 2
        && !physical_value_has_mir_use(&phys.parameters[0]);
    let params = if skip_unused_closure_env {
        vec![phys.parameters[1].ty]
    } else {
        phys.parameters.iter().map(|p| p.ty).collect()
    };
    ShapeClass::ExactTypes {
        params,
        result: phys.result.ty,
    }
}

fn scan_all_caller_ref_contexts(
    live_items: &IndexVec<LiveId, &LinkItem>,
    name_to_id: &LookupMap<&str, LiveId>,
) -> IndexVec<LiveId, Vec<(LiveId, RefContext)>> {
    let n = live_items.len();
    let workers = crate::par::num_threads();
    let raw: Vec<_> = if n > 256 && workers > 1 {
        let n_chunks = (workers * 4).clamp(1, n);
        let chunk_size = n.div_ceil(n_chunks).max(1);
        let chunks: Vec<&[&LinkItem]> = live_items.as_slice().chunks(chunk_size).collect();
        crate::par::map(&chunks, |chunk| {
            chunk
                .iter()
                .map(|&item| scan_item_ref_contexts(item, name_to_id))
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        live_items
            .iter()
            .map(|&item| scan_item_ref_contexts(item, name_to_id))
            .collect()
    };
    IndexVec::from(raw)
}

fn normal_ref_contexts(
    item: &LinkItem,
    name_to_id: &LookupMap<&str, LiveId>,
) -> Vec<(LiveId, RefContext)> {
    item.refs
        .iter()
        .filter_map(|referenced| {
            name_to_id
                .get(referenced.as_str())
                .map(|&id| (id, RefContext::Normal))
        })
        .collect()
}

fn scan_item_ref_contexts(
    item: &LinkItem,
    name_to_id: &LookupMap<&str, LiveId>,
) -> Vec<(LiveId, RefContext)> {
    if item.refs.is_empty() {
        return Vec::new();
    }
    if item.kind != ItemKind::Fn {
        return normal_ref_contexts(item, name_to_id);
    }
    let code = item.code();
    // Fast path: if none of the loop/cold keywords (or Unicode escapes) appear anywhere in the
    // function source, every outgoing reference is unconditionally in `RefContext::Normal`.
    if !code.contains("for")
        && !code.contains("while")
        && !code.contains("do")
        && !code.contains("catch")
        && !code.contains("throw")
        && !code.contains("\\u")
    {
        return normal_ref_contexts(item, name_to_id);
    }
    scan_fn_ref_contexts(item, code, name_to_id)
        .unwrap_or_else(|| normal_ref_contexts(item, name_to_id))
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ScopeEntry {
    Normal,
    Obj,
    Loop,
    DoLoop,
    Catch,
    NestedFn,
}

fn current_ref_context(
    scope_stack: &[ScopeEntry],
    throw_stmt_depth: Option<(usize, usize)>,
    in_nested_arrow_expr: bool,
    in_loop_header: bool,
    braceless_loops: &[(usize, usize)],
) -> RefContext {
    if !in_nested_arrow_expr {
        let mut nested_fn_seen = false;
        for &entry in scope_stack.iter().rev() {
            match entry {
                ScopeEntry::NestedFn => {
                    nested_fn_seen = true;
                    break;
                }
                ScopeEntry::Catch => return RefContext::Cold,
                ScopeEntry::Normal | ScopeEntry::Obj | ScopeEntry::Loop | ScopeEntry::DoLoop => {}
            }
        }
        if !nested_fn_seen && throw_stmt_depth.is_some() {
            return RefContext::Cold;
        }
    }
    if in_loop_header
        || !braceless_loops.is_empty()
        || scope_stack
            .iter()
            .any(|e| matches!(e, ScopeEntry::Loop | ScopeEntry::DoLoop))
    {
        RefContext::Loop
    } else {
        RefContext::Normal
    }
}

fn collect_code_tokens_with_newlines(code: &str) -> Vec<(Token, bool)> {
    let mut tokens = Vec::new();
    let mut saw_newline = false;
    for tok in Lexer::new(code) {
        if tok.kind == TokenKind::Newline {
            saw_newline = true;
            continue;
        }
        if tok.is_trivia() {
            continue;
        }
        tokens.push((tok, saw_newline));
        saw_newline = false;
    }
    tokens
}

fn parse_fn_body_span<'a>(
    tokens: &[(Token, bool)],
    code: &'a str,
    name: &str,
) -> Option<(Vec<&'a str>, usize, usize)> {
    if tokens.len() < 5 {
        return None;
    }
    if tokens[0].0.kind != TokenKind::Ident || tokens[0].0.text(code) != "function" {
        return None;
    }
    if tokens[1].0.kind != TokenKind::Ident || tokens[1].0.text(code) != name {
        return None;
    }
    if tokens[2].0.kind != TokenKind::Punct || tokens[2].0.text(code) != "(" {
        return None;
    }
    let mut params = Vec::new();
    let mut i = 3;
    let mut expect_param = true;
    while i < tokens.len() {
        let tok = tokens[i].0;
        let text = tok.text(code);
        if tok.kind == TokenKind::Punct && text == ")" {
            i += 1;
            break;
        }
        if expect_param {
            if tok.kind != TokenKind::Ident {
                return None;
            }
            params.push(text);
            expect_param = false;
        } else if tok.kind == TokenKind::Punct && text == "," {
            expect_param = true;
        } else {
            return None;
        }
        i += 1;
    }
    let open = tokens.get(i)?.0;
    let close = tokens.last()?.0;
    if open.kind != TokenKind::Punct
        || open.text(code) != "{"
        || close.kind != TokenKind::Punct
        || close.text(code) != "}"
        || i + 1 >= tokens.len()
    {
        return None;
    }
    Some((params, i + 1, tokens.len() - 1))
}

fn prev_is_member_dot(body: &[(Token, bool)], idx: usize, code: &str) -> bool {
    idx > 0
        && body[idx - 1].0.kind == TokenKind::Punct
        && matches!(body[idx - 1].0.text(code), "." | "?.")
}

fn is_object_literal_brace(
    body: &[(Token, bool)],
    idx: usize,
    code: &str,
    in_obj_or_paren: bool,
) -> bool {
    if idx == 0 {
        return false;
    }
    let prev = body[idx - 1].0;
    let prev_text = prev.text(code);
    match prev.kind {
        TokenKind::Punct if matches!(prev_text, ")" | "{" | "}" | ";") => false,
        TokenKind::Ident if matches!(prev_text, "else" | "try" | "finally" | "do") => false,
        TokenKind::Punct if prev_text == ":" => {
            if in_obj_or_paren || idx < 2 || body[idx - 2].0.kind != TokenKind::Ident {
                return true;
            }
            if idx == 2 {
                return false;
            }
            let before_label = body[idx - 3].0;
            let before_text = before_label.text(code);
            let is_stmt_label = (before_label.kind == TokenKind::Punct
                && matches!(before_text, "{" | "}" | ";" | ":" | ")"))
                || (before_label.kind == TokenKind::Ident && matches!(before_text, "else" | "do"));
            !is_stmt_label
        }
        _ => true,
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PendingHeader {
    None,
    Loop,
    DoWhile,
    Catch,
    NestedFn,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PendingBody {
    None,
    Loop,
    DoLoop,
    Catch,
    NestedFn,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum HeaderParenKind {
    Loop,
    DoWhile,
    Catch,
    NestedFn,
}

struct RefContextScanner {
    scope_stack: Vec<ScopeEntry>,
    paren_depth: usize,
    pending_header: PendingHeader,
    header_paren: Option<(HeaderParenKind, usize)>,
    pending_body: PendingBody,
    braceless_loops: Vec<(usize, usize)>,
    nested_arrow_expr_depth: Option<(usize, usize)>,
    throw_stmt: Option<(usize, usize, usize)>,
}

impl RefContextScanner {
    fn new() -> Self {
        Self {
            scope_stack: Vec::new(),
            paren_depth: 0,
            pending_header: PendingHeader::None,
            header_paren: None,
            pending_body: PendingBody::None,
            braceless_loops: Vec::new(),
            nested_arrow_expr_depth: None,
            throw_stmt: None,
        }
    }

    fn current_context(&self) -> RefContext {
        let in_loop_header = matches!(
            self.header_paren,
            Some((HeaderParenKind::Loop | HeaderParenKind::DoWhile, _))
        );
        current_ref_context(
            &self.scope_stack,
            self.throw_stmt.map(|(bd, pd, _)| (bd, pd)),
            self.nested_arrow_expr_depth.is_some(),
            in_loop_header,
            &self.braceless_loops,
        )
    }

    fn settle_pending_before_token(&mut self, i: usize, tok: Token, text: &str, newline: bool) {
        if let Some((t_bd, t_pd, throw_idx)) = self.throw_stmt {
            if newline
                && i > throw_idx + 1
                && self.scope_stack.len() == t_bd
                && self.paren_depth == t_pd
            {
                self.throw_stmt = None;
            }
        }
        if let Some((a_bd, a_pd)) = self.nested_arrow_expr_depth {
            if self.scope_stack.len() == a_bd
                && self.paren_depth == a_pd
                && tok.kind == TokenKind::Punct
                && matches!(text, "," | ";" | ")" | "]" | "}")
            {
                self.nested_arrow_expr_depth = None;
            }
        }
        let is_lbrace = tok.kind == TokenKind::Punct && text == "{";
        match self.pending_body {
            PendingBody::Loop | PendingBody::DoLoop if !is_lbrace => {
                self.braceless_loops
                    .push((self.scope_stack.len(), self.paren_depth));
                self.pending_body = PendingBody::None;
            }
            PendingBody::NestedFn if !is_lbrace => {
                self.nested_arrow_expr_depth = Some((self.scope_stack.len(), self.paren_depth));
                self.pending_body = PendingBody::None;
            }
            PendingBody::Catch if !is_lbrace => {
                self.pending_body = PendingBody::None;
            }
            _ => {}
        }
        if self.pending_header == PendingHeader::Catch
            && !(tok.kind == TokenKind::Punct && matches!(text, "(" | "{"))
        {
            self.pending_header = PendingHeader::None;
        }
    }

    fn handle_punct(&mut self, body: &[(Token, bool)], i: usize, code: &str, text: &str) {
        let in_obj_brace = matches!(self.scope_stack.last(), Some(ScopeEntry::Obj));
        match text {
            "(" => {
                if self.header_paren.is_none() {
                    let kind = match self.pending_header {
                        PendingHeader::Loop => Some(HeaderParenKind::Loop),
                        PendingHeader::DoWhile => Some(HeaderParenKind::DoWhile),
                        PendingHeader::Catch => Some(HeaderParenKind::Catch),
                        PendingHeader::NestedFn => Some(HeaderParenKind::NestedFn),
                        PendingHeader::None => None,
                    };
                    if let Some(kind) = kind {
                        self.header_paren = Some((kind, self.paren_depth));
                        self.pending_header = PendingHeader::None;
                    }
                }
                self.paren_depth += 1;
            }
            ")" => {
                self.paren_depth = self.paren_depth.saturating_sub(1);
                if let Some((kind, depth)) = self.header_paren {
                    if depth == self.paren_depth {
                        self.header_paren = None;
                        self.pending_body = match kind {
                            HeaderParenKind::Loop => PendingBody::Loop,
                            HeaderParenKind::DoWhile => PendingBody::None,
                            HeaderParenKind::Catch => PendingBody::Catch,
                            HeaderParenKind::NestedFn => PendingBody::NestedFn,
                        };
                    }
                }
            }
            "=>" => {
                self.pending_body = PendingBody::NestedFn;
            }
            "{" => {
                let entry = if self.pending_body == PendingBody::Catch
                    || self.pending_header == PendingHeader::Catch
                {
                    self.pending_body = PendingBody::None;
                    self.pending_header = PendingHeader::None;
                    ScopeEntry::Catch
                } else if self.pending_body == PendingBody::DoLoop {
                    self.pending_body = PendingBody::None;
                    ScopeEntry::DoLoop
                } else if self.pending_body == PendingBody::Loop {
                    self.pending_body = PendingBody::None;
                    ScopeEntry::Loop
                } else if self.pending_body == PendingBody::NestedFn {
                    self.pending_body = PendingBody::None;
                    ScopeEntry::NestedFn
                } else if is_object_literal_brace(
                    body,
                    i,
                    code,
                    in_obj_brace || self.paren_depth > 0,
                ) {
                    ScopeEntry::Obj
                } else {
                    ScopeEntry::Normal
                };
                self.scope_stack.push(entry);
            }
            "}" => {
                let closed = self.scope_stack.pop();
                let cur_bd = self.scope_stack.len();
                if closed == Some(ScopeEntry::DoLoop)
                    && body.get(i + 1).is_some_and(|(next, _)| {
                        next.kind == TokenKind::Ident && next.text(code) == "while"
                    })
                {
                    self.pending_header = PendingHeader::DoWhile;
                }
                if let Some((t_bd, t_pd, _)) = self.throw_stmt {
                    if cur_bd < t_bd || (cur_bd == t_bd && self.paren_depth == t_pd) {
                        self.throw_stmt = None;
                    }
                }
                if let Some((a_bd, _)) = self.nested_arrow_expr_depth {
                    if cur_bd < a_bd {
                        self.nested_arrow_expr_depth = None;
                    }
                }
                self.pop_finished_braceless_loops(body, i, code, closed != Some(ScopeEntry::Obj));
            }
            ";" => {
                let cur_bd = self.scope_stack.len();
                if let Some((t_bd, t_pd, _)) = self.throw_stmt {
                    if cur_bd == t_bd && self.paren_depth == t_pd {
                        self.throw_stmt = None;
                    }
                }
                self.pop_finished_braceless_loops(body, i, code, true);
            }
            _ => {}
        }
    }

    fn pop_finished_braceless_loops(
        &mut self,
        body: &[(Token, bool)],
        i: usize,
        code: &str,
        can_finish_at_same_depth: bool,
    ) {
        let cur_bd = self.scope_stack.len();
        let next_continues = body.get(i + 1).is_some_and(|(next, _)| {
            next.kind == TokenKind::Ident
                && matches!(next.text(code), "else" | "catch" | "finally" | "while")
        });
        while let Some(&(bd, pd)) = self.braceless_loops.last() {
            if cur_bd < bd
                || (can_finish_at_same_depth
                    && cur_bd == bd
                    && self.paren_depth == pd
                    && !next_continues)
            {
                self.braceless_loops.pop();
            } else {
                break;
            }
        }
    }
}

fn scan_fn_ref_contexts(
    item: &LinkItem,
    code: &str,
    name_to_id: &LookupMap<&str, LiveId>,
) -> Option<Vec<(LiveId, RefContext)>> {
    let tokens = collect_code_tokens_with_newlines(code);
    let (_, body_start, body_end) = parse_fn_body_span(&tokens, code, item.name.as_str())?;
    let body = &tokens[body_start..body_end];

    let mut out: BTreeMap<LiveId, RefContext> = BTreeMap::new();
    let mut scanner = RefContextScanner::new();

    for (i, &(tok, preceded_by_newline)) in body.iter().enumerate() {
        let text = tok.text(code);
        scanner.settle_pending_before_token(i, tok, text, preceded_by_newline);

        let is_prop_name = prev_is_member_dot(body, i, code);
        let in_obj_brace = matches!(scanner.scope_stack.last(), Some(ScopeEntry::Obj));
        let is_obj_key = in_obj_brace
            && tok.kind == TokenKind::Ident
            && body
                .get(i + 1)
                .is_some_and(|(next, _)| next.kind == TokenKind::Punct && next.text(code) == ":");

        if tok.kind == TokenKind::Ident && !is_prop_name && !is_obj_key {
            match text {
                "for" => scanner.pending_header = PendingHeader::Loop,
                "while" => {
                    if scanner.pending_header != PendingHeader::DoWhile {
                        scanner.pending_header = PendingHeader::Loop;
                    }
                }
                "do" => scanner.pending_body = PendingBody::DoLoop,
                "catch" => scanner.pending_header = PendingHeader::Catch,
                "function" => scanner.pending_header = PendingHeader::NestedFn,
                "throw" => {
                    if scanner.throw_stmt.is_none() {
                        scanner.throw_stmt =
                            Some((scanner.scope_stack.len(), scanner.paren_depth, i));
                    }
                }
                _ => {
                    if item.refs.contains(text) {
                        if let Some(&callee_id) = name_to_id.get(text) {
                            let ctx = scanner.current_context();
                            out.entry(callee_id)
                                .and_modify(|prev| *prev = (*prev).max(ctx))
                                .or_insert(ctx);
                        }
                    }
                }
            }
            continue;
        }

        if tok.kind == TokenKind::Punct {
            scanner.handle_punct(body, i, code, text);
        }
    }

    Some(out.into_iter().collect())
}

fn is_fixed_singleton_receiver(name: &str) -> bool {
    matches!(
        name,
        "__rt" | "Math" | "BigInt" | "Number" | "Object" | "Array"
    )
}

fn is_safe_singleton_method(receiver: &str, method: &str) -> bool {
    match receiver {
        "__rt" | "Math" | "Number" => true,
        "BigInt" => matches!(method, "asIntN" | "asUintN"),
        "Object" => method == "is",
        "Array" => method == "isArray",
        _ => false,
    }
}

fn is_direct_builtin_callee(name: &str) -> bool {
    matches!(
        name,
        "BigInt" | "Number" | "Boolean" | "String" | "isNaN" | "isFinite"
    )
}

fn is_non_call_keyword_before_paren(name: &str) -> bool {
    matches!(
        name,
        "if" | "while"
            | "for"
            | "switch"
            | "catch"
            | "with"
            | "return"
            | "throw"
            | "typeof"
            | "void"
            | "delete"
            | "case"
            | "in"
            | "instanceof"
            | "new"
            | "else"
            | "do"
            | "yield"
            | "await"
            | "of"
    )
}

fn is_array_literal_bracket(body: &[(Token, bool)], idx: usize, code: &str) -> bool {
    if idx == 0 {
        return true;
    }
    let prev = body[idx - 1].0;
    let prev_text = prev.text(code);
    match prev.kind {
        TokenKind::Number
        | TokenKind::String
        | TokenKind::TemplateNoSub
        | TokenKind::TemplateTail
        | TokenKind::Regex => false,
        TokenKind::Punct => !matches!(prev_text, ")" | "]" | "}"),
        TokenKind::Ident => is_non_call_keyword_before_paren(prev_text),
        _ => true,
    }
}

fn is_oddball_equality(body: &[(Token, bool)], idx: usize, code: &str) -> bool {
    let is_nullish_ident = |pos: usize| -> bool {
        body.get(pos).is_some_and(|(tok, _)| {
            tok.kind == TokenKind::Ident
                && matches!(tok.text(code), "null" | "undefined")
                && !prev_is_member_dot(body, pos, code)
        })
    };
    let is_void_zero = |start: usize| -> bool {
        body.get(start).is_some_and(|(t0, _)| {
            t0.kind == TokenKind::Ident
                && t0.text(code) == "void"
                && !prev_is_member_dot(body, start, code)
        }) && body
            .get(start + 1)
            .is_some_and(|(t1, _)| t1.kind == TokenKind::Number && t1.text(code) == "0")
    };
    (idx > 0 && is_nullish_ident(idx - 1))
        || is_nullish_ident(idx + 1)
        || is_void_zero(idx + 1)
        || (idx >= 2 && is_void_zero(idx - 2))
}

fn is_fixed_singleton_dot(
    body: &[(Token, bool)],
    dot_idx: usize,
    code: &str,
    params: &[&str],
) -> Option<&'static str> {
    if dot_idx == 0 {
        return None;
    }
    let recv_tok = body[dot_idx - 1].0;
    if recv_tok.kind != TokenKind::Ident {
        return None;
    }
    if dot_idx >= 2
        && body[dot_idx - 2].0.kind == TokenKind::Punct
        && matches!(body[dot_idx - 2].0.text(code), "." | "?." | ")" | "]")
    {
        return None;
    }
    let recv_text = recv_tok.text(code);
    if params.contains(&recv_text) || !is_fixed_singleton_receiver(recv_text) {
        return None;
    }
    let prop_tok = body.get(dot_idx + 1)?.0;
    if prop_tok.kind != TokenKind::Ident {
        return None;
    }
    match recv_text {
        "__rt" => Some("__rt"),
        "Math" => Some("Math"),
        "BigInt" => Some("BigInt"),
        "Number" => Some("Number"),
        "Object" => Some("Object"),
        "Array" => Some("Array"),
        _ => None,
    }
}

/// Classifies a JS function body for V8 IC / `AllocationSite` sensitivity under
/// [`LinkDedupMode::ShapeSafe`]. Fails closed (`has_shape_sensitive_ic = true`) on any syntax
/// outside ordinary `function NAME(p0, p1, ...) { ... }` declarations.
fn analyze_js_body_ic(item: &LinkItem) -> JsBodyIcProfile {
    let code = item.code();
    let tokens = collect_code_tokens_with_newlines(code);
    let Some((params, body_start, body_end)) =
        parse_fn_body_span(&tokens, code, item.name.as_str())
    else {
        return JsBodyIcProfile {
            always_throws: false,
            has_shape_sensitive_ic: true,
        };
    };
    let body = &tokens[body_start..body_end];
    let has_params = !params.is_empty();

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum OpenKind {
        Paren,
        StmtBrace,
        ObjBrace,
    }

    let mut open_stack: Vec<OpenKind> = Vec::new();
    let mut has_loop = false;
    let mut has_return = false;
    let mut has_top_level_unconditional_throw = false;
    let mut has_shape_sensitive_ic = false;

    for (i, &(tok, _)) in body.iter().enumerate() {
        let text = tok.text(code);
        let is_prop_name = prev_is_member_dot(body, i, code);
        let is_obj_key = matches!(open_stack.last(), Some(OpenKind::ObjBrace))
            && tok.kind == TokenKind::Ident
            && body
                .get(i + 1)
                .is_some_and(|(next, _)| next.kind == TokenKind::Punct && next.text(code) == ":");

        if tok.kind == TokenKind::Ident && !is_prop_name && !is_obj_key {
            match text {
                "for" | "while" | "do" => has_loop = true,
                "return" => has_return = true,
                "throw" => {
                    let top_level_stmt = open_stack.is_empty()
                        && (i == 0
                            || (body[i - 1].0.kind == TokenKind::Punct
                                && matches!(body[i - 1].0.text(code), ";" | "}")));
                    if top_level_stmt {
                        has_top_level_unconditional_throw = true;
                    }
                }
                "new" | "function" | "class" | "arguments" | "this" | "eval" | "with" | "super"
                | "yield" | "await" => {
                    has_shape_sensitive_ic = true;
                }
                "typeof" | "instanceof" | "in" | "delete" if has_params => {
                    has_shape_sensitive_ic = true;
                }
                _ => {}
            }
            continue;
        }

        if tok.kind != TokenKind::Punct {
            continue;
        }

        match text {
            "[" => {
                if has_params || is_array_literal_bracket(body, i, code) {
                    has_shape_sensitive_ic = true;
                }
            }
            "=>" => {
                has_shape_sensitive_ic = true;
            }
            "{" => {
                let in_obj_or_paren = matches!(
                    open_stack.last(),
                    Some(OpenKind::ObjBrace | OpenKind::Paren)
                );
                if is_object_literal_brace(body, i, code, in_obj_or_paren) {
                    has_shape_sensitive_ic = true;
                    open_stack.push(OpenKind::ObjBrace);
                } else {
                    open_stack.push(OpenKind::StmtBrace);
                }
            }
            "}" => {
                open_stack.pop();
            }
            "(" => {
                if has_params && i > 0 {
                    let prev = body[i - 1].0;
                    let prev_text = prev.text(code);
                    if prev.kind == TokenKind::Punct && matches!(prev_text, ")" | "]" | "}") {
                        has_shape_sensitive_ic = true;
                    } else if prev.kind == TokenKind::Ident
                        && !is_non_call_keyword_before_paren(prev_text)
                    {
                        if prev_is_member_dot(body, i - 1, code) {
                            let safe_member = i >= 2
                                && body[i - 2].0.text(code) == "."
                                && is_fixed_singleton_dot(body, i - 2, code, &params)
                                    .is_some_and(|recv| is_safe_singleton_method(recv, prev_text));
                            if !safe_member {
                                has_shape_sensitive_ic = true;
                            }
                        } else {
                            let is_direct = !params.contains(&prev_text)
                                && (prev_text == item.name.as_str()
                                    || item.refs.contains(prev_text)
                                    || is_direct_builtin_callee(prev_text));
                            if !is_direct {
                                has_shape_sensitive_ic = true;
                            }
                        }
                    }
                }
                open_stack.push(OpenKind::Paren);
            }
            ")" => {
                if matches!(open_stack.last(), Some(OpenKind::Paren)) {
                    open_stack.pop();
                }
            }
            "?." => {
                if has_params {
                    has_shape_sensitive_ic = true;
                }
            }
            "." => {
                if has_params && is_fixed_singleton_dot(body, i, code, &params).is_none() {
                    has_shape_sensitive_ic = true;
                }
            }
            "===" | "!==" | "==" | "!=" if has_params => {
                if !is_oddball_equality(body, i, code) {
                    has_shape_sensitive_ic = true;
                }
            }
            "<" | "<=" | ">" | ">=" | "+" | "+=" | "-" | "-=" | "*" | "*=" | "/" | "/=" | "%"
            | "%=" | "**" | "**=" | "&" | "&=" | "|" | "|=" | "^" | "^=" | "<<" | "<<=" | ">>"
            | ">>=" | ">>>" | ">>>=" | "~" | "++" | "--"
                if has_params =>
            {
                has_shape_sensitive_ic = true;
            }
            _ => {}
        }
    }

    JsBodyIcProfile {
        always_throws: has_top_level_unconditional_throw && !has_return && !has_loop,
        has_shape_sensitive_ic,
    }
}

/// Stateful incremental deduplication session owning live-item state, body-hash buckets, and the
/// reverse caller graph across merge rounds.
struct DedupState<'a> {
    items: IndexVec<LiveId, LiveItemState<'a>>,
    hash_buckets: IdentityMap<BucketEntry>,
    caller_graph: CallerGraph,
    shape_ctx: Option<ShapeSafeContext>,
    cur_gen: u32,
    dirty_hashes: Vec<u64>,
}

impl<'a> DedupState<'a> {
    fn build(
        table: &BTreeMap<JsName, LinkItem>,
        reachable: &'a [JsName],
        pinned: &BTreeSet<JsName>,
        extra_roots: &[String],
        mode: LinkDedupMode,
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

        let mut shape_ctx = match mode {
            LinkDedupMode::ShapeSafe => Some(ShapeSafeContext::build(
                &live_items,
                &items,
                pinned,
                &extra_roots_set,
            )),
            LinkDedupMode::Full | LinkDedupMode::Off => None,
        };

        let groups = groups_from_buckets(
            &dirty_hashes,
            &mut hash_buckets,
            &items,
            shape_ctx.as_mut(),
            |id, _| Some(live_items[id]),
        );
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
                shape_ctx,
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
            self.shape_ctx.as_mut(),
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
    let mode = PassConfig::from_opts(opts).link_dedup_mode();
    if mode == LinkDedupMode::Off || reachable.len() < 2 {
        return summary;
    }

    if let Some((mut state, mut groups)) =
        DedupState::build(table, reachable, pinned, opts.roots(), mode)
    {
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
    }

    merge_structural_duplicates(
        table,
        reachable,
        pinned,
        opts.roots(),
        mode,
        &mut summary,
        conflicts,
    );
    summary
}

/// Resolves exact body groups for every hash bucket in `dirty_hashes`, returning groups sorted
/// deterministically by ascending `winner` ID (`JsName` order).
///
/// When `shape_ctx` is `Some` (`LinkDedupMode::ShapeSafe`), each duplicate body bucket is further
/// partitioned by [`ShapeClass`] so hot functions operating on distinct V8 object shapes remain
/// monomorphic while cold, IC-oblivious, and same-shape functions merge cleanly.
fn groups_from_buckets<'a>(
    dirty_hashes: &[u64],
    hash_buckets: &mut IdentityMap<BucketEntry>,
    items: &IndexVec<LiveId, LiveItemState<'_>>,
    mut shape_ctx: Option<&mut ShapeSafeContext>,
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
        if let Some(ctx) = shape_ctx.as_deref_mut() {
            let mut views: Vec<(LiveId, BodyView<'a>, ShapeClass)> = Vec::with_capacity(ids.len());
            for &id in ids.iter() {
                let st = &items[id];
                if let Some(item) = get_item(id, st.name) {
                    let view = body_view(item, st.is_fast_body());
                    let shape = ctx.shape_class(id, item).clone();
                    views.push((id, view, shape));
                }
            }
            if views.len() < 2 {
                continue;
            }
            let all_equal = views[1..]
                .iter()
                .all(|(_, view, shape)| view == &views[0].1 && shape == &views[0].2);
            if all_equal {
                let winner = views[0].0;
                let victims: Vec<LiveId> = views[1..]
                    .iter()
                    .map(|&(id, _, _)| id)
                    .filter(|&id| items[id].mergeable())
                    .collect();
                if !victims.is_empty() {
                    groups.push(IdGroup { winner, victims });
                }
                continue;
            }
            let mut exact: BTreeMap<(BodyView<'a>, ShapeClass), Vec<LiveId>> = BTreeMap::new();
            for (id, view, shape) in views {
                exact.entry((view, shape)).or_default().push(id);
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
            continue;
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

// -------------------------------------------------------------------------------------------------
// Structural link deduplication: alpha-equivalence (`let`-order + param/local/label normalization)
// and mutually-recursive 2-cycle canonicalization.
// -------------------------------------------------------------------------------------------------

/// Binary length-prefixed canonical token stream for alpha-equivalent function comparison.
#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
struct CanonBody(Vec<u8>);

impl CanonBody {
    fn hash64(&self) -> u64 {
        let mut h = BodyHasher::new();
        // Mix in 8-byte chunks deterministically without allocating.
        h.mix_u64(self.0.len() as u64);
        let (chunks, rem) = self.0.as_chunks::<8>();
        for &chunk in chunks {
            h.mix_u64(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h.mix_u64(tail);
        }
        h.finish()
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum AlphaBraceKind {
    Stmt,
    Obj,
    TemplateExpr,
}

struct AlphaDeclScope {
    start: usize,
    end: usize,
    is_uninit_top_let: bool,
}

struct AlphaScopeAnalysis<'a> {
    params: Vec<&'a str>,
    body_start: usize,
    body_end: usize,
    hoisted_let_end: usize,
    local_scopes: BTreeMap<&'a str, Vec<AlphaDeclScope>>,
    label_positions: BTreeSet<usize>,
    in_obj_brace_tok: Vec<bool>,
}

fn find_matching_token_delim(
    body: &[(Token, bool)],
    code: &str,
    open_idx: usize,
    open: &str,
    close: &str,
) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, &(tok, _)) in body.iter().enumerate().skip(open_idx) {
        if tok.kind != TokenKind::Punct {
            continue;
        }
        let text = tok.text(code);
        if text == open {
            depth += 1;
        } else if text == close {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn find_for_stmt_end(body: &[(Token, bool)], code: &str, for_idx: usize) -> Option<usize> {
    let open_paren = for_idx + 1;
    if body
        .get(open_paren)
        .is_none_or(|(t, _)| t.kind != TokenKind::Punct || t.text(code) != "(")
    {
        return None;
    }
    let close_paren = find_matching_token_delim(body, code, open_paren, "(", ")")?;
    let body_tok = close_paren + 1;
    let &(first, _) = body.get(body_tok)?;
    if first.kind == TokenKind::Punct && first.text(code) == "{" {
        return find_matching_token_delim(body, code, body_tok, "{", "}");
    }
    // Braceless single-statement `for` body: scan to top-level `;`, failing closed on nested
    // control structures.
    let mut depth = 0usize;
    for (idx, &(tok, _)) in body.iter().enumerate().skip(body_tok) {
        let text = tok.text(code);
        if depth == 0 {
            if tok.kind == TokenKind::Punct && text == ";" {
                return Some(idx);
            }
            if tok.kind == TokenKind::Ident
                && matches!(text, "if" | "for" | "while" | "do" | "switch" | "try")
            {
                return None;
            }
        }
        match (tok.kind, text) {
            (TokenKind::TemplateHead, _) | (TokenKind::Punct, "(" | "[" | "{") => depth += 1,
            (TokenKind::TemplateTail, _) | (TokenKind::Punct, ")" | "]" | "}") => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    None
}

fn is_forbidden_alpha_ident(name: &str) -> bool {
    matches!(
        name,
        "eval"
            | "with"
            | "arguments"
            | "this"
            | "super"
            | "function"
            | "class"
            | "var"
            | "import"
            | "export"
            | "yield"
            | "await"
    )
}

fn is_js_reserved_keyword(name: &str) -> bool {
    matches!(
        name,
        "break"
            | "case"
            | "catch"
            | "class"
            | "const"
            | "continue"
            | "debugger"
            | "default"
            | "delete"
            | "do"
            | "else"
            | "enum"
            | "export"
            | "extends"
            | "false"
            | "finally"
            | "for"
            | "function"
            | "if"
            | "import"
            | "in"
            | "instanceof"
            | "let"
            | "new"
            | "null"
            | "return"
            | "super"
            | "switch"
            | "this"
            | "throw"
            | "true"
            | "try"
            | "typeof"
            | "var"
            | "void"
            | "while"
            | "with"
            | "yield"
            | "await"
    )
}

struct AlphaBraceLayout {
    stmt_block_close: Vec<Option<usize>>,
    in_obj_brace_tok: Vec<bool>,
    enclosing_stmt_block: Vec<(usize, usize)>,
}

fn classify_alpha_braces(body: &[(Token, bool)], code: &str) -> Option<AlphaBraceLayout> {
    let n = body.len();
    let mut brace_stack: Vec<(AlphaBraceKind, usize)> = Vec::new();
    let mut stmt_block_close: Vec<Option<usize>> = vec![None; n];
    let mut in_obj_brace_tok: Vec<bool> = vec![false; n];
    let mut paren_depth = 0usize;

    for (i, &(tok, _)) in body.iter().enumerate() {
        let text = tok.text(code);
        let in_obj = matches!(brace_stack.last(), Some((AlphaBraceKind::Obj, _)));
        in_obj_brace_tok[i] = in_obj;
        match (tok.kind, text) {
            (TokenKind::TemplateHead, _) => brace_stack.push((AlphaBraceKind::TemplateExpr, i)),
            (TokenKind::TemplateTail, _) => {
                if matches!(brace_stack.last(), Some((AlphaBraceKind::TemplateExpr, _))) {
                    brace_stack.pop();
                } else {
                    return None;
                }
            }
            (TokenKind::Punct, "(") => paren_depth += 1,
            (TokenKind::Punct, ")") => paren_depth = paren_depth.saturating_sub(1),
            (TokenKind::Punct, "{") => {
                let kind = if is_object_literal_brace(body, i, code, in_obj || paren_depth > 0) {
                    AlphaBraceKind::Obj
                } else {
                    AlphaBraceKind::Stmt
                };
                brace_stack.push((kind, i));
            }
            (TokenKind::Punct, "}") => {
                let (kind, open_idx) = brace_stack.pop()?;
                if kind == AlphaBraceKind::Stmt {
                    stmt_block_close[open_idx] = Some(i);
                }
            }
            _ => {}
        }
    }
    if !brace_stack.is_empty() || paren_depth != 0 {
        return None;
    }

    let mut enclosing_stmt_block: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut active_stmt_blocks: Vec<(usize, usize)> = vec![(0, n)];
    for (i, &(tok, _)) in body.iter().enumerate() {
        let text = tok.text(code);
        if tok.kind == TokenKind::Punct
            && text == "}"
            && active_stmt_blocks
                .last()
                .is_some_and(|&(_, close)| close == i)
        {
            active_stmt_blocks.pop();
        }
        enclosing_stmt_block.push(*active_stmt_blocks.last()?);
        if tok.kind == TokenKind::Punct && text == "{" {
            if let Some(close) = stmt_block_close[i] {
                active_stmt_blocks.push((i, close));
            }
        }
    }

    Some(AlphaBraceLayout {
        stmt_block_close,
        in_obj_brace_tok,
        enclosing_stmt_block,
    })
}

fn peel_leading_uninit_lets<'a>(
    body: &[(Token, bool)],
    code: &'a str,
    param_set: &BTreeSet<&'a str>,
    self_name: &str,
    partner_name: Option<&str>,
    local_scopes: &mut BTreeMap<&'a str, Vec<AlphaDeclScope>>,
) -> Option<usize> {
    let n = body.len();
    let mut hoisted_let_end = 0usize;
    while hoisted_let_end < n
        && body[hoisted_let_end].0.kind == TokenKind::Ident
        && body[hoisted_let_end].0.text(code) == "let"
    {
        let mut cur = hoisted_let_end + 1;
        let mut names = Vec::new();
        let mut ok = true;
        loop {
            let Some(&(t, _)) = body.get(cur) else {
                ok = false;
                break;
            };
            if t.kind != TokenKind::Ident {
                ok = false;
                break;
            }
            let name = t.text(code);
            if is_forbidden_alpha_ident(name)
                || is_js_reserved_keyword(name)
                || param_set.contains(name)
                || name == self_name
                || partner_name == Some(name)
                || name.contains("\\u")
            {
                ok = false;
                break;
            }
            names.push(name);
            cur += 1;
            let Some(&(sep, _)) = body.get(cur) else {
                ok = false;
                break;
            };
            if sep.kind == TokenKind::Punct && sep.text(code) == "," {
                cur += 1;
                continue;
            }
            if sep.kind == TokenKind::Punct && sep.text(code) == ";" {
                cur += 1;
                break;
            }
            ok = false;
            break;
        }
        if !ok || names.is_empty() {
            break;
        }
        for name in names {
            if local_scopes.contains_key(name) {
                return None;
            }
            local_scopes.insert(
                name,
                vec![AlphaDeclScope {
                    start: 0,
                    end: n,
                    is_uninit_top_let: true,
                }],
            );
        }
        hoisted_let_end = cur;
    }
    Some(hoisted_let_end)
}

struct AlphaScanEnv<'b, 'a> {
    body: &'b [(Token, bool)],
    code: &'a str,
    hoisted_let_end: usize,
    layout: &'b AlphaBraceLayout,
    param_set: &'b BTreeSet<&'a str>,
    self_name: &'b str,
    partner_name: Option<&'b str>,
}

fn scan_alpha_decls_and_labels<'b, 'a>(
    env: &AlphaScanEnv<'b, 'a>,
    local_scopes: &mut BTreeMap<&'a str, Vec<AlphaDeclScope>>,
) -> Option<BTreeSet<usize>> {
    let AlphaScanEnv {
        body,
        code,
        hoisted_let_end,
        layout,
        param_set,
        self_name,
        partner_name,
    } = *env;
    let n = body.len();
    let mut labels: BTreeSet<&'a str> = BTreeSet::new();
    let mut label_positions: BTreeSet<usize> = BTreeSet::new();
    let mut i = hoisted_let_end;
    while i < n {
        let (tok, preceded_by_nl) = body[i];
        let text = tok.text(code);
        if tok.kind == TokenKind::Punct && text == "=>" {
            return None;
        }
        if tok.kind != TokenKind::Ident {
            i += 1;
            continue;
        }
        let is_prop = prev_is_member_dot(body, i, code);
        let in_obj = layout.in_obj_brace_tok[i];
        let next_punct = body
            .get(i + 1)
            .filter(|(t, _)| t.kind == TokenKind::Punct)
            .map(|(t, _)| t.text(code));
        if is_prop || (in_obj && next_punct == Some(":")) {
            i += 1;
            continue;
        }
        if text.contains("\\u") || is_forbidden_alpha_ident(text) {
            return None;
        }

        // Statement label definition `lbl:` (never a JS keyword such as `default:`).
        if !in_obj && !is_js_reserved_keyword(text) && next_punct == Some(":") {
            let at_stmt_start = i == 0
                || (body[i - 1].0.kind == TokenKind::Punct
                    && matches!(body[i - 1].0.text(code), "{" | "}" | ";" | ":" | ")"))
                || (body[i - 1].0.kind == TokenKind::Ident
                    && matches!(body[i - 1].0.text(code), "else" | "do"));
            if at_stmt_start {
                if !labels.insert(text) {
                    return None;
                }
                label_positions.insert(i);
                i += 2;
                continue;
            }
        }
        // `break lbl` / `continue lbl`.
        if !preceded_by_nl
            && i > 0
            && body[i - 1].0.kind == TokenKind::Ident
            && matches!(body[i - 1].0.text(code), "break" | "continue")
            && !prev_is_member_dot(body, i - 1, code)
        {
            if !labels.contains(text) {
                return None;
            }
            label_positions.insert(i);
            i += 1;
            continue;
        }

        if matches!(text, "let" | "const") {
            let is_for_head = i >= 2
                && body[i - 1].0.kind == TokenKind::Punct
                && body[i - 1].0.text(code) == "("
                && body[i - 2].0.kind == TokenKind::Ident
                && body[i - 2].0.text(code) == "for";
            let (scope_start, scope_end) = if is_for_head {
                (i - 2, find_for_stmt_end(body, code, i - 2)? + 1)
            } else {
                layout.enclosing_stmt_block[i]
            };
            let mut cur = i + 1;
            loop {
                let &(decl_tok, _) = body.get(cur)?;
                if decl_tok.kind != TokenKind::Ident {
                    return None;
                }
                let name = decl_tok.text(code);
                if is_forbidden_alpha_ident(name)
                    || is_js_reserved_keyword(name)
                    || param_set.contains(name)
                    || name == self_name
                    || partner_name == Some(name)
                    || name.contains("\\u")
                {
                    return None;
                }
                let entry = local_scopes.entry(name).or_default();
                if entry
                    .iter()
                    .any(|s| !(scope_end <= s.start || scope_start >= s.end))
                {
                    return None;
                }
                entry.push(AlphaDeclScope {
                    start: scope_start,
                    end: scope_end,
                    is_uninit_top_let: false,
                });
                cur += 1;
                let mut depth = 0usize;
                let mut more = false;
                while cur < n {
                    let t = body[cur].0;
                    let tx = t.text(code);
                    if depth == 0 {
                        if t.kind == TokenKind::Punct && tx == "," {
                            more = true;
                            cur += 1;
                            break;
                        }
                        if (t.kind == TokenKind::Punct && matches!(tx, ";" | ")"))
                            || (t.kind == TokenKind::Ident && matches!(tx, "in" | "of"))
                        {
                            break;
                        }
                    }
                    match (t.kind, tx) {
                        (TokenKind::TemplateHead, _) | (TokenKind::Punct, "(" | "[" | "{") => {
                            depth += 1;
                        }
                        (TokenKind::TemplateTail, _) | (TokenKind::Punct, ")" | "]" | "}") => {
                            depth = depth.saturating_sub(1);
                        }
                        _ => {}
                    }
                    cur += 1;
                }
                if !more {
                    break;
                }
            }
            i += 1;
            continue;
        }

        if text == "catch"
            && i + 4 < n
            && body[i + 1].0.kind == TokenKind::Punct
            && body[i + 1].0.text(code) == "("
            && body[i + 2].0.kind == TokenKind::Ident
            && body[i + 3].0.kind == TokenKind::Punct
            && body[i + 3].0.text(code) == ")"
            && body[i + 4].0.kind == TokenKind::Punct
            && body[i + 4].0.text(code) == "{"
        {
            let name = body[i + 2].0.text(code);
            let close = layout.stmt_block_close[i + 4]?;
            if is_forbidden_alpha_ident(name)
                || is_js_reserved_keyword(name)
                || param_set.contains(name)
                || name == self_name
                || partner_name == Some(name)
                || name.contains("\\u")
            {
                return None;
            }
            let scope_start = i + 2;
            let scope_end = close + 1;
            let entry = local_scopes.entry(name).or_default();
            if entry
                .iter()
                .any(|s| !(scope_end <= s.start || scope_start >= s.end))
            {
                return None;
            }
            entry.push(AlphaDeclScope {
                start: scope_start,
                end: scope_end,
                is_uninit_top_let: false,
            });
            i += 3;
            continue;
        }

        i += 1;
    }
    Some(label_positions)
}

fn analyze_alpha_scopes<'a>(
    tokens: &[(Token, bool)],
    code: &'a str,
    self_name: &str,
    partner_name: Option<&str>,
) -> Option<AlphaScopeAnalysis<'a>> {
    let (params, body_start, body_end) = parse_fn_body_span(tokens, code, self_name)?;
    let mut param_set: BTreeSet<&'a str> = BTreeSet::new();
    for &p in &params {
        if is_forbidden_alpha_ident(p)
            || is_js_reserved_keyword(p)
            || p == self_name
            || partner_name == Some(p)
            || p.contains("\\u")
            || !param_set.insert(p)
        {
            return None;
        }
    }

    let body = &tokens[body_start..body_end];
    let layout = classify_alpha_braces(body, code)?;
    let mut local_scopes: BTreeMap<&'a str, Vec<AlphaDeclScope>> = BTreeMap::new();
    let hoisted_let_end = peel_leading_uninit_lets(
        body,
        code,
        &param_set,
        self_name,
        partner_name,
        &mut local_scopes,
    )?;
    let scan_env = AlphaScanEnv {
        body,
        code,
        hoisted_let_end,
        layout: &layout,
        param_set: &param_set,
        self_name,
        partner_name,
    };
    let label_positions = scan_alpha_decls_and_labels(&scan_env, &mut local_scopes)?;

    // Verify no bound local/param is used as an object shorthand property `{ x }` and no
    // non-property identifier matching a local name ever appears outside its declared lexical
    // scope (which would mean an outer/global reference of the same name).
    for (idx, &(tok, _)) in body.iter().enumerate().skip(hoisted_let_end) {
        if tok.kind != TokenKind::Ident || label_positions.contains(&idx) {
            continue;
        }
        let is_prop = prev_is_member_dot(body, idx, code);
        let in_obj = layout.in_obj_brace_tok[idx];
        let next_punct = body
            .get(idx + 1)
            .filter(|(t, _)| t.kind == TokenKind::Punct)
            .map(|(t, _)| t.text(code));
        if is_prop || (in_obj && next_punct == Some(":")) {
            continue;
        }
        let text = tok.text(code);
        let is_bound = param_set.contains(text) || local_scopes.contains_key(text);
        if is_bound && in_obj {
            let prev_punct = idx
                .checked_sub(1)
                .filter(|&p| body[p].0.kind == TokenKind::Punct)
                .map(|p| body[p].0.text(code));
            if matches!(prev_punct, Some("{" | ",")) && matches!(next_punct, Some("," | "}")) {
                return None;
            }
        }
        if let Some(scopes) = local_scopes.get(text) {
            if !scopes.iter().any(|s| idx >= s.start && idx < s.end) {
                return None;
            }
        }
    }

    Some(AlphaScopeAnalysis {
        params,
        body_start,
        body_end,
        hoisted_let_end,
        local_scopes,
        label_positions,
        in_obj_brace_tok: layout.in_obj_brace_tok,
    })
}

fn token_kind_tag(kind: TokenKind) -> u8 {
    match kind {
        TokenKind::Ident => 0x10,
        TokenKind::Number => 0x11,
        TokenKind::String => 0x12,
        TokenKind::Regex => 0x13,
        TokenKind::TemplateNoSub => 0x14,
        TokenKind::TemplateHead => 0x15,
        TokenKind::TemplateMiddle => 0x16,
        TokenKind::TemplateTail => 0x17,
        TokenKind::Punct => 0x18,
        TokenKind::Whitespace
        | TokenKind::Newline
        | TokenKind::LineComment
        | TokenKind::BlockComment => 0x1f,
    }
}

fn needs_asi_newline_marker(
    body: &[(Token, bool)],
    idx: usize,
    code: &str,
    hoisted_let_end: usize,
) -> bool {
    if idx <= hoisted_let_end || !body[idx].1 {
        return false;
    }
    let prev = body[idx - 1].0;
    let prev_text = prev.text(code);
    if prev.kind == TokenKind::Ident
        && matches!(
            prev_text,
            "return" | "throw" | "break" | "continue" | "yield"
        )
    {
        return true;
    }
    if prev.kind == TokenKind::Punct && matches!(prev_text, "++" | "--") {
        return true;
    }
    let prev_continues = prev.kind == TokenKind::Punct
        && matches!(
            prev_text,
            ";" | "{" | "}" | "," | "(" | "[" | ":" | "=" | "?"
        );
    let cur = body[idx].0;
    let cur_continues =
        cur.kind == TokenKind::Punct && matches!(cur.text(code), ";" | "}" | ")" | "]" | ",");
    !prev_continues && !cur_continues
}

/// Canonicalizes a plain `function NAME(p0, p1, ...) { ... }` body modulo alpha-renaming of
/// parameters, block-scoped locals (`let`/`const`/`catch`), leading uninitialized `let` ordering
/// (and unused uninitialized `let` slots), statement labels, self-recursion (`self_name`), and
/// optional mutually-recursive partner (`partner_name`).
///
/// Fails closed (`None`) on any dynamic or non-trivial construct (`eval`, `with`, `arguments`,
/// nested `function`/`class`/`=>`, `var`, destructuring, shadowing, shorthand bindings, or outer
/// references sharing a local's name).
fn canonicalize_fn_alpha(
    code: &str,
    self_name: &str,
    partner_name: Option<&str>,
) -> Option<CanonBody> {
    let tokens = collect_code_tokens_with_newlines(code);
    let info = analyze_alpha_scopes(&tokens, code, self_name, partner_name)?;
    let body = &tokens[info.body_start..info.body_end];

    let param_index: LookupMap<&str, u32> = info
        .params
        .iter()
        .enumerate()
        .map(|(idx, &p)| (p, idx as u32))
        .collect();

    let mut local_ids: LookupMap<(&str, usize), u32> = LookupMap::default();
    let mut used_uninit_top_let_ids: Vec<u32> = Vec::new();
    let mut label_ids: LookupMap<&str, u32> = LookupMap::default();
    let mut body_bytes: Vec<u8> = Vec::with_capacity(code.len());

    for (idx, &(tok, _)) in body.iter().enumerate().skip(info.hoisted_let_end) {
        if needs_asi_newline_marker(body, idx, code, info.hoisted_let_end) {
            body_bytes.push(0x06);
        }
        let text = tok.text(code);
        if tok.kind == TokenKind::Ident {
            if info.label_positions.contains(&idx) {
                let next_id = label_ids.len() as u32;
                let lid = *label_ids.entry(text).or_insert(next_id);
                body_bytes.push(0x03);
                body_bytes.extend_from_slice(&lid.to_le_bytes());
                continue;
            }
            let is_prop = prev_is_member_dot(body, idx, code);
            let is_obj_key = info.in_obj_brace_tok[idx]
                && body
                    .get(idx + 1)
                    .is_some_and(|(n, _)| n.kind == TokenKind::Punct && n.text(code) == ":");
            if !is_prop && !is_obj_key {
                if text == self_name {
                    body_bytes.push(0x04);
                    continue;
                }
                if partner_name == Some(text) {
                    body_bytes.push(0x05);
                    continue;
                }
                if let Some(&pid) = param_index.get(text) {
                    body_bytes.push(0x01);
                    body_bytes.extend_from_slice(&pid.to_le_bytes());
                    continue;
                }
                if let Some(scopes) = info.local_scopes.get(text) {
                    let scope_idx = scopes.iter().position(|s| idx >= s.start && idx < s.end)?;
                    let key = (text, scope_idx);
                    let lid = match local_ids.get(&key) {
                        Some(&existing) => existing,
                        None => {
                            let fresh = local_ids.len() as u32;
                            local_ids.insert(key, fresh);
                            if scopes[scope_idx].is_uninit_top_let {
                                used_uninit_top_let_ids.push(fresh);
                            }
                            fresh
                        }
                    };
                    body_bytes.push(0x02);
                    body_bytes.extend_from_slice(&lid.to_le_bytes());
                    continue;
                }
            }
        }
        body_bytes.push(token_kind_tag(tok.kind));
        body_bytes.extend_from_slice(&(text.len() as u32).to_le_bytes());
        body_bytes.extend_from_slice(text.as_bytes());
    }

    let mut out = Vec::with_capacity(10 + used_uninit_top_let_ids.len() * 5 + body_bytes.len());
    out.push(0x08);
    out.extend_from_slice(&(info.params.len() as u32).to_le_bytes());
    for lid in used_uninit_top_let_ids {
        out.push(0x07);
        out.extend_from_slice(&lid.to_le_bytes());
    }
    out.push(0x09);
    out.extend_from_slice(&body_bytes);
    Some(CanonBody(out))
}

fn find_alpha_groups(
    table: &BTreeMap<JsName, LinkItem>,
    items: &IndexVec<LiveId, LiveItemState<'_>>,
    mut shape_ctx: Option<&mut ShapeSafeContext>,
) -> Vec<IdGroup> {
    let fn_ids: Vec<(LiveId, &LinkItem)> = items
        .iter_enumerated()
        .filter(|(_, st)| st.alive() && st.is_fn())
        .filter_map(|(id, st)| table.get(st.name).map(|item| (id, item)))
        .collect();
    if fn_ids.len() < 2 {
        return Vec::new();
    }

    let workers = crate::par::num_threads();
    let canon_entries: Vec<(LiveId, u64, CanonBody)> = if fn_ids.len() > 256 && workers > 1 {
        let n_chunks = (workers * 4).clamp(1, fn_ids.len());
        let chunk_size = fn_ids.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[(LiveId, &LinkItem)]> = fn_ids.chunks(chunk_size).collect();
        crate::par::map(&chunks, |chunk| {
            chunk
                .iter()
                .filter_map(|&(id, item)| {
                    let canon = canonicalize_fn_alpha(item.code(), item.name.as_str(), None)?;
                    let digest = canon.hash64();
                    Some((id, digest, canon))
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        fn_ids
            .iter()
            .filter_map(|&(id, item)| {
                let canon = canonicalize_fn_alpha(item.code(), item.name.as_str(), None)?;
                let digest = canon.hash64();
                Some((id, digest, canon))
            })
            .collect()
    };

    let mut buckets: IdentityMap<Vec<(LiveId, CanonBody)>> =
        IdentityMap::with_capacity_and_hasher(canon_entries.len(), IdentityBuildHasher::default());
    let mut multi_hashes: Vec<u64> = Vec::new();
    for (id, digest, canon) in canon_entries {
        let entry = buckets.entry(digest).or_default();
        if entry.len() == 1 {
            multi_hashes.push(digest);
        }
        entry.push((id, canon));
    }
    if multi_hashes.is_empty() {
        return Vec::new();
    }

    let mut groups = Vec::new();
    for digest in multi_hashes {
        let Some(mut members) = buckets.remove(&digest) else {
            continue;
        };
        if members.len() < 2 {
            continue;
        }
        members.sort_unstable_by_key(|(id, _)| *id);
        if let Some(ctx) = shape_ctx.as_deref_mut() {
            let mut exact: BTreeMap<(CanonBody, ShapeClass), Vec<LiveId>> = BTreeMap::new();
            for (id, canon) in members {
                if let Some(item) = table.get(items[id].name) {
                    let shape = ctx.shape_class(id, item).clone();
                    exact.entry((canon, shape)).or_default().push(id);
                }
            }
            for ids in exact.into_values() {
                if ids.len() < 2 {
                    continue;
                }
                let winner = ids[0];
                let victims: Vec<LiveId> = ids[1..]
                    .iter()
                    .copied()
                    .filter(|&id| items[id].mergeable())
                    .collect();
                if !victims.is_empty() {
                    groups.push(IdGroup { winner, victims });
                }
            }
        } else {
            let mut exact: BTreeMap<CanonBody, Vec<LiveId>> = BTreeMap::new();
            for (id, canon) in members {
                exact.entry(canon).or_default().push(id);
            }
            for ids in exact.into_values() {
                if ids.len() < 2 {
                    continue;
                }
                let winner = ids[0];
                let victims: Vec<LiveId> = ids[1..]
                    .iter()
                    .copied()
                    .filter(|&id| items[id].mergeable())
                    .collect();
                if !victims.is_empty() {
                    groups.push(IdGroup { winner, victims });
                }
            }
        }
    }
    groups.sort_unstable_by_key(|g| g.winner);
    groups
}

/// Finds identical mutually-recursive 2-cycles `(a <-> b)` and `(c <-> d)` modulo alpha-renaming
/// and partner symmetry, returning atomic merge groups `(c -> a, d -> b)` for non-overlapping
/// mergeable victim pairs.
fn find_mutual_pair_groups(
    table: &BTreeMap<JsName, LinkItem>,
    items: &IndexVec<LiveId, LiveItemState<'_>>,
    mut shape_ctx: Option<&mut ShapeSafeContext>,
) -> Vec<IdGroup> {
    let mut name_to_id: LookupMap<&str, LiveId> = LookupMap::with_capacity(items.len());
    for (id, st) in items.iter_enumerated() {
        if st.alive() && st.is_fn() {
            name_to_id.insert(st.name.as_str(), id);
        }
    }

    let mut pairs: Vec<(LiveId, LiveId)> = Vec::new();
    for (a_id, st) in items.iter_enumerated() {
        if !st.alive() || !st.is_fn() {
            continue;
        }
        let Some(a_item) = table.get(st.name) else {
            continue;
        };
        for ref_name in &a_item.refs {
            let Some(&b_id) = name_to_id.get(ref_name.as_str()) else {
                continue;
            };
            if b_id <= a_id {
                continue;
            }
            if let Some(b_item) = table.get(items[b_id].name) {
                if b_item.refs.contains(st.name) {
                    pairs.push((a_id, b_id));
                }
            }
        }
    }
    if pairs.len() < 2 {
        return Vec::new();
    }

    type PairKey = (CanonBody, CanonBody, Option<(ShapeClass, ShapeClass)>);
    let mut by_key: BTreeMap<PairKey, Vec<(LiveId, LiveId)>> = BTreeMap::new();
    for (a_id, b_id) in pairs {
        let (Some(a_item), Some(b_item)) =
            (table.get(items[a_id].name), table.get(items[b_id].name))
        else {
            continue;
        };
        let (Some(ca), Some(cb)) = (
            canonicalize_fn_alpha(
                a_item.code(),
                a_item.name.as_str(),
                Some(b_item.name.as_str()),
            ),
            canonicalize_fn_alpha(
                b_item.code(),
                b_item.name.as_str(),
                Some(a_item.name.as_str()),
            ),
        ) else {
            continue;
        };
        let (shape_ab, shape_ba) = match shape_ctx.as_deref_mut() {
            Some(ctx) => {
                let sa = ctx.shape_class(a_id, a_item).clone();
                let sb = ctx.shape_class(b_id, b_item).clone();
                (Some((sa.clone(), sb.clone())), Some((sb, sa)))
            }
            None => (None, None),
        };
        let fwd_key: PairKey = (ca.clone(), cb.clone(), shape_ab);
        let rev_key: PairKey = (cb, ca, shape_ba);
        if fwd_key <= rev_key {
            by_key.entry(fwd_key).or_default().push((a_id, b_id));
        } else {
            by_key.entry(rev_key).or_default().push((b_id, a_id));
        }
    }

    let mut claimed: BTreeSet<LiveId> = BTreeSet::new();
    let mut winner_victims: BTreeMap<LiveId, Vec<LiveId>> = BTreeMap::new();
    for mut members in by_key.into_values() {
        if members.len() < 2 {
            continue;
        }
        members.sort_unstable();
        let Some(&(w0, w1)) = members
            .iter()
            .find(|&&(a, b)| !claimed.contains(&a) && !claimed.contains(&b))
        else {
            continue;
        };
        let mut absorbed_any = false;
        for &(v0, v1) in &members {
            if (v0, v1) == (w0, w1) {
                continue;
            }
            if v0 == w0
                || v0 == w1
                || v1 == w0
                || v1 == w1
                || claimed.contains(&v0)
                || claimed.contains(&v1)
                || !items[v0].mergeable()
                || !items[v1].mergeable()
            {
                continue;
            }
            claimed.insert(v0);
            claimed.insert(v1);
            winner_victims.entry(w0).or_default().push(v0);
            winner_victims.entry(w1).or_default().push(v1);
            absorbed_any = true;
        }
        if absorbed_any {
            claimed.insert(w0);
            claimed.insert(w1);
        }
    }

    winner_victims
        .into_iter()
        .map(|(winner, mut victims)| {
            victims.sort_unstable();
            IdGroup { winner, victims }
        })
        .collect()
}

/// Runs post-exact structural deduplication (alpha-equivalence with `let`-order canonicalization,
/// plus mutually-recursive 2-cycle merging) over remaining live functions, respecting
/// [`LinkDedupMode::ShapeSafe`] and source-map column rebasing.
fn merge_structural_duplicates(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    pinned: &BTreeSet<JsName>,
    extra_roots: &[String],
    mode: LinkDedupMode,
    summary: &mut DedupSummary,
    mut conflicts: Option<&mut Vec<ConflictRecord>>,
) {
    let _prof = crate::profile::scope("link.dedup.structural");
    let mut dead_names: LookupSet<&str> = LookupSet::default();
    for rec in summary.records() {
        for merged in &rec.merged {
            dead_names.insert(merged.as_str());
        }
    }
    let mut reach_map: LookupMap<&str, &JsName> = LookupMap::with_capacity(reachable.len());
    for name in reachable {
        if !dead_names.contains(name.as_str()) {
            reach_map.entry(name.as_str()).or_insert(name);
        }
    }
    let mut extra_roots_set: LookupSet<&str> = LookupSet::with_capacity(extra_roots.len());
    for root in extra_roots {
        extra_roots_set.insert(root.as_str());
    }

    let cap = reach_map.len();
    let mut items: IndexVec<LiveId, LiveItemState<'_>> = IndexVec::with_capacity(cap);
    let mut live_items: IndexVec<LiveId, &LinkItem> = IndexVec::with_capacity(cap);
    let mut fn_count = 0usize;
    for (name, item) in table.iter() {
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
            fn_count += 1;
        }
    }
    if fn_count < 2 {
        return;
    }

    let mut shape_ctx = match mode {
        LinkDedupMode::ShapeSafe => Some(ShapeSafeContext::build(
            &live_items,
            &items,
            pinned,
            &extra_roots_set,
        )),
        LinkDedupMode::Full | LinkDedupMode::Off => None,
    };
    drop(live_items);

    let mut caller_graph: Option<CallerGraph> = None;
    let mut cur_gen = 0u32;

    for _round in 0..MAX_ROUNDS {
        let mut groups = find_alpha_groups(table, &items, shape_ctx.as_mut());
        let kind_reason = if !groups.is_empty() {
            "merged-alpha-equivalent-bodies"
        } else {
            groups = find_mutual_pair_groups(table, &items, shape_ctx.as_mut());
            "merged-mutual-recursive-pairs"
        };
        if groups.is_empty() {
            break;
        }

        if caller_graph.is_none() {
            let cur_live: IndexVec<LiveId, &LinkItem> =
                items.iter().map(|st| &table[st.name]).collect();
            caller_graph = Some(CallerGraph::build(&cur_live, &items));
        }
        let graph = caller_graph.as_mut().expect("caller graph initialized");
        let any_fn_changed = commit_structural_round(
            table,
            &mut items,
            graph,
            &mut cur_gen,
            &groups,
            kind_reason,
            summary,
            conflicts.as_deref_mut(),
        );
        if !any_fn_changed {
            break;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared structural dedup commit step threading live-item state, caller graph, summary, and conflict recorder"
)]
fn commit_structural_round(
    table: &mut BTreeMap<JsName, LinkItem>,
    items: &mut IndexVec<LiveId, LiveItemState<'_>>,
    graph: &mut CallerGraph,
    cur_gen: &mut u32,
    groups: &[IdGroup],
    kind_reason: &'static str,
    summary: &mut DedupSummary,
    mut conflicts: Option<&mut Vec<ConflictRecord>>,
) -> bool {
    for group in groups {
        if let Some(item) = table.get_mut(items[group.winner].name) {
            item.optimization.select(
                "link-dedup",
                kind_reason,
                format!(
                    "{} further reachable items have structurally equivalent bodies",
                    group.victims.len()
                ),
            );
        }
    }

    let victim_count: usize = groups.iter().map(|g| g.victims.len()).sum();
    let mut survivor: LookupMap<&str, (LiveId, LiveId)> = LookupMap::with_capacity(victim_count);
    let mut min_victim_len = usize::MAX;
    let mut max_victim_len = 0usize;
    for group in groups {
        for &victim_id in &group.victims {
            let st = &mut items[victim_id];
            st.mark_dead();
            let vname = st.name.as_str();
            min_victim_len = min_victim_len.min(vname.len());
            max_victim_len = max_victim_len.max(vname.len());
            survivor.insert(vname, (victim_id, group.winner));
        }
    }

    for group in groups {
        let winner_name = items[group.winner].name;
        let mut bytes_saved = 0usize;
        let (winner_key, mut winner) = table
            .remove_entry(winner_name)
            .expect("a merge group's surviving item is in the table");
        let mut best_jir_victim: Option<LiveId> = None;
        for &victim_id in &group.victims {
            let Some(duplicate) = table.get(items[victim_id].name) else {
                continue;
            };
            bytes_saved += duplicate.js.len();
            let cur_jir = match best_jir_victim {
                Some(best_id) => &table[items[best_id].name].jir,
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
            if let Some(duplicate) = table.get_mut(items[best_id].name) {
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
            .extend(group.victims.iter().map(|&id| items[id].name.clone()));
        record.bytes_saved += bytes_saved;
    }

    *cur_gen = cur_gen.wrapping_add(1);
    if *cur_gen == 0 {
        for st in items.iter_mut() {
            st.visited_gen = 0;
        }
        *cur_gen = 1;
    }
    let gen = *cur_gen;
    let mut to_rewrite_ids: Vec<LiveId> = Vec::new();
    for group in groups {
        for &victim_id in &group.victims {
            graph.for_each_caller(victim_id, |caller_id| {
                let st = &mut items[caller_id];
                if st.alive() && st.visited_gen != gen {
                    st.visited_gen = gen;
                    to_rewrite_ids.push(caller_id);
                }
            });
        }
    }
    to_rewrite_ids.sort_unstable();
    if to_rewrite_ids.is_empty() {
        return false;
    }

    let to_rewrite: Vec<(LiveId, &LinkItem)> = to_rewrite_ids
        .iter()
        .filter_map(|&cid| table.get(items[cid].name).map(|item| (cid, item)))
        .collect();
    let rewritten: Vec<RewrittenCaller> = to_rewrite
        .iter()
        .filter_map(|&(cid, item)| {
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
                    .map(|&(_, winner_id)| items[winner_id].name.as_str())
            });
            let js_changed = js != item.js;
            Some(RewrittenCaller {
                cid,
                js,
                map,
                replaced_refs,
                js_changed,
            })
        })
        .collect();
    drop(to_rewrite);

    let mut any_fn_changed = false;
    for entry in rewritten {
        let caller_name = items[entry.cid].name;
        if let Some(item) = table.get_mut(caller_name) {
            item.js = entry.js;
            item.map = entry.map;
            summary.rewritten_items.insert(caller_name.clone());
            for (victim_id, winner_id) in entry.replaced_refs {
                item.refs.remove(items[victim_id].name);
                item.refs.insert(items[winner_id].name.clone());
                if items[winner_id].mergeable() {
                    graph.add_edge(winner_id, entry.cid);
                }
            }
            if entry.js_changed && items[entry.cid].is_fn() {
                any_fn_changed = true;
            }
        }
    }
    any_fn_changed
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

    fn make_phys_val(ty: u128) -> PhysicalValueFacts {
        PhysicalValueFacts {
            ty: TypeId(ty),
            field_reads: 0,
            field_writes: 0,
            whole_forwards: 0,
            escapes: false,
            retained: false,
            identity_observed: false,
            address_observed: false,
            mutability: crate::jir::summary::MutabilityFacts::Immutable,
            sequence: crate::jir::summary::SequenceShape::None,
        }
    }

    fn with_summary(
        mut it: LinkItem,
        param_tys: &[u128],
        result_ty: u128,
        flags: ThinFlags,
        drop_glue_ty: Option<u128>,
        spread_arity: Option<u16>,
    ) -> LinkItem {
        use crate::jir::hash::Hash128;
        use crate::jir::semantic::{
            AbiSignature, DefinitionId, InlineHint, ItemId, LocalId, SpreadArgument,
        };
        use crate::jir::summary::{
            ItemSummary, PhysicalBoundaryFacts, PhysicalSummary, ThinFnSummary, ThinSummary,
            ThinSummaryKind,
        };

        let id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let hash = Hash128 { lo: 1, hi: 0 };
        let abi = AbiSignature {
            parameters: spread_arity.map_or(param_tys.len() as u16, |arity| arity + 1),
            spread: spread_arity.map(|arity| SpreadArgument {
                local: LocalId(2),
                arity,
            }),
            caller_location: false,
            inline: InlineHint::None,
        };
        let phys = PhysicalSummary {
            format: PHYSICAL_SUMMARY_FORMAT,
            item: id,
            semantic_hash: hash,
            parameters: param_tys.iter().copied().map(make_phys_val).collect(),
            result: make_phys_val(result_ty),
            calls: Vec::new(),
            boundary: PhysicalBoundaryFacts::default(),
        };
        let thin = ThinSummary::new(
            flags,
            it.js.len() as u32,
            ThinSummaryKind::Function(ThinFnSummary {
                inline_hint: InlineHint::None,
                block_count: 1,
                op_count: 1,
                param_count: param_tys.len() as u8,
                call_edges: Vec::new(),
                dyn_disqualified_traits: Vec::new(),
                enum_escape_types: Vec::new(),
                drop_glue_ty: drop_glue_ty.map(TypeId),
            }),
        );
        let summary = ItemSummary::synthetic_available(it.name.clone(), Some(id))
            .with_hashes(hash, hash)
            .with_abi(Some(abi))
            .with_physical(Some(phys))
            .with_thin(Some(thin));
        it.jir = LinkJir::from_summary(summary);
        it
    }

    #[test]
    fn release_speed_keeps_distinct_hidden_class_hot_accessors_separate_while_release_size_merges()
    {
        let mut entry = item(
            "entry$h0",
            "function entry$h0(p, r, s1, s2, f1, f2, x) {\n  return sum_point$h1(p) + sum_rect$h2(r) + slot_u32$h3(s1) + slot_node$h4(s2) + vec_i32$h5().length + vec_node$h6().length + apply_a$h7(f1, x) + apply_b$h8(f2, x) + raw_a$h9(p) + raw_b$ha(r);\n}\n",
        );
        entry.linkage = Linkage::exported(JsName::new("entry$h0".to_owned()));

        let base_items = vec![
            entry,
            // Distinct struct HiddenClasses (`Point2D { x, y }` vs `Rect { x, y, w, h }`).
            with_summary(
                item(
                    "sum_point$h1",
                    "function sum_point$h1(a){return a.x+a.y|0;}\n",
                ),
                &[101],
                10,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item(
                    "sum_rect$h2",
                    "function sum_rect$h2(a){return a.x+a.y|0;}\n",
                ),
                &[102],
                10,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            // Distinct slot backing ElementsKinds (`*const u32` vs `*const Node`).
            with_summary(
                item(
                    "slot_u32$h3",
                    "function slot_u32$h3(a){return a.$b[a.$o];}\n",
                ),
                &[201],
                10,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item(
                    "slot_node$h4",
                    "function slot_node$h4(a){return a.$b[a.$o];}\n",
                ),
                &[202],
                20,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            // Distinct AllocationSite return types (`Vec<i32>::new` vs `Vec<Node>::new`).
            with_summary(
                item("vec_i32$h5", "function vec_i32$h5(){return [];}\n"),
                &[],
                301,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("vec_node$h6", "function vec_node$h6(){return [];}\n"),
                &[],
                302,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            // Distinct indirect CallIC targets (`FnOnce` / `fn` wrappers).
            with_summary(
                item("apply_a$h7", "function apply_a$h7(f,x){return f(x);}\n"),
                &[401, 10],
                10,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("apply_b$h8", "function apply_b$h8(f,x){return f(x);}\n"),
                &[402, 10],
                10,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            // Summary-less hot property accessors must fail closed under `ReleaseSpeed`.
            item("raw_a$h9", "function raw_a$h9(a){return a.z;}\n"),
            item("raw_b$ha", "function raw_b$ha(a){return a.z;}\n"),
        ];

        // Under `ReleaseSpeed` (`ShapeSafe`): ZERO distinct-shape hot pairs merge.
        let mut speed_tbl = table(base_items.clone());
        let speed_reach: Vec<JsName> = speed_tbl.keys().cloned().collect();
        let speed_opts = crate::opts::Opts::for_profile(crate::opts::Profile::ReleaseSpeed);
        let speed_summary = merge_duplicates(
            &mut speed_tbl,
            &speed_reach,
            &BTreeSet::new(),
            &speed_opts,
            None,
        );
        assert!(
            !speed_summary.references_changed(),
            "distinct-shape hot functions must stay monomorphic under ReleaseSpeed: {:?}",
            speed_summary.records().collect::<Vec<_>>()
        );

        // Under `ReleaseSize` (`Full`): ALL 5 identical-body pairs still merge aggressively.
        let mut size_tbl = table(base_items);
        let size_reach: Vec<JsName> = size_tbl.keys().cloned().collect();
        let size_opts = crate::opts::Opts::for_profile(crate::opts::Profile::ReleaseSize);
        let size_summary = merge_duplicates(
            &mut size_tbl,
            &size_reach,
            &BTreeSet::new(),
            &size_opts,
            None,
        );
        assert_eq!(size_summary.records().count(), 5);
    }

    #[test]
    fn release_speed_merges_same_shape_hot_functions_and_non_capturing_closures() {
        let mut entry = item(
            "entry$h0",
            "function entry$h0(p, r) {\n  return same_a$h1(p) + same_b$h2(p) + clos_same_a$h3(p) + clos_same_b$h4(p) + clos_diff_c$h5(r);\n}\n",
        );
        entry.linkage = Linkage::exported(JsName::new("entry$h0".to_owned()));

        let mut tbl = table(vec![
            entry,
            // Same concrete Rust parameter + return TypeIds (`&Point2D -> i32`).
            with_summary(
                item("same_a$h1", "function same_a$h1(a){return a.x+a.y|0;}\n"),
                &[101],
                10,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("same_b$h2", "function same_b$h2(a){return a.x+a.y|0;}\n"),
                &[101],
                10,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            // Two non-capturing `RustCall` closures with distinct closure-env TypeIds (901 vs 902)
            // but identical spread argument tuple TypeId (501 = `(&Point2D,)`) -> MERGE!
            with_summary(
                item(
                    "clos_same_a$h3",
                    "function clos_same_a$h3(a){return a.id;}\n",
                ),
                &[901, 501],
                10,
                ThinFlags::EMPTY,
                None,
                Some(1),
            ),
            with_summary(
                item(
                    "clos_same_b$h4",
                    "function clos_same_b$h4(a){return a.id;}\n",
                ),
                &[902, 501],
                10,
                ThinFlags::EMPTY,
                None,
                Some(1),
            ),
            // Non-capturing `RustCall` closure over a DIFFERENT spread argument tuple (`(&Rect,)`).
            with_summary(
                item(
                    "clos_diff_c$h5",
                    "function clos_diff_c$h5(a){return a.id;}\n",
                ),
                &[903, 502],
                10,
                ThinFlags::EMPTY,
                None,
                Some(1),
            ),
        ]);
        let reachable: Vec<JsName> = tbl.keys().cloned().collect();
        let speed_opts = crate::opts::Opts::for_profile(crate::opts::Profile::ReleaseSpeed);
        let summary = merge_duplicates(&mut tbl, &reachable, &BTreeSet::new(), &speed_opts, None);

        let winners: Vec<(&str, Vec<&str>)> = summary
            .records()
            .map(|rec| {
                (
                    rec.winner.as_str(),
                    rec.merged.iter().map(JsName::as_str).collect(),
                )
            })
            .collect();
        assert_eq!(
            winners,
            vec![
                ("clos_same_a$h3", vec!["clos_same_b$h4"]),
                ("same_a$h1", vec!["same_b$h2"]),
            ]
        );
        // `clos_diff_c$h5` (`&Rect`) stays distinct from `clos_same_a$h3` (`&Point2D`).
        let entry_js = &tbl[&JsName::new("entry$h0".to_owned())].js;
        assert!(entry_js.contains("clos_diff_c$h5(r)"), "{entry_js}");
        assert!(!entry_js.contains("clos_same_b$h4"), "{entry_js}");
    }

    #[test]
    fn release_speed_merges_cold_drops_panics_and_transitive_cold_helpers_but_protects_hot_loops() {
        let mut entry = item(
            "entry$h0",
            "function entry$h0(a, b, c, d, n) {\n  if (!a) { panic_a$h1(a); }\n  if (!b) { panic_b$h2(b); }\n  drop_rc_a$h3(a);\n  drop_rc_b$h4(b);\n  for (let i = 0; i < n; i++) {\n    try {\n      drop_hot_a$h7(c);\n      drop_hot_b$h8(d);\n      drop_loop_a$h9(c);\n      drop_loop_b$ha(d);\n    } catch (e) {\n      unwind_a$hb(a);\n      unwind_b$hc(b);\n      throw e;\n    }\n  }\n  return hot_x$hd(a) + throw_a$hf(a) + throw_b$h10(b) + cond_throw_a$h11(a) + cond_throw_b$h12(b);\n}\n",
        );
        entry.linkage = Linkage::exported(JsName::new("entry$h0".to_owned()));

        let mut tbl = table(vec![
            entry,
            // 1. `IS_DIVERGING` panic wrappers over distinct error TypeIds -> MERGE.
            with_summary(
                item(
                    "panic_a$h1",
                    "function panic_a$h1(a){__rt.panic_fmt(a.msg);}\n",
                ),
                &[11],
                0,
                ThinFlags::IS_DIVERGING,
                None,
                None,
            ),
            with_summary(
                item(
                    "panic_b$h2",
                    "function panic_b$h2(a){__rt.panic_fmt(a.msg);}\n",
                ),
                &[12],
                0,
                ThinFlags::IS_DIVERGING,
                None,
                None,
            ),
            // 2. Cold (non-loop) `DropGlue`s calling `drop_slow_a` / `drop_slow_b`:
            //    Round 0 merges `drop_slow_*` (transitive cold), Round 1 merges `drop_rc_*`!
            with_summary(
                item(
                    "drop_rc_a$h3",
                    "function drop_rc_a$h3(a){if(--a.$c===0)drop_slow_a$h5(a);}\n",
                ),
                &[21],
                0,
                ThinFlags::EMPTY,
                Some(21),
                None,
            ),
            with_summary(
                item(
                    "drop_rc_b$h4",
                    "function drop_rc_b$h4(a){if(--a.$c===0)drop_slow_b$h6(a);}\n",
                ),
                &[22],
                0,
                ThinFlags::EMPTY,
                Some(22),
                None,
            ),
            with_summary(
                item(
                    "drop_slow_a$h5",
                    "function drop_slow_a$h5(a){a.$v=null;__rt.dealloc(a);}\n",
                ),
                &[21],
                0,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item(
                    "drop_slow_b$h6",
                    "function drop_slow_b$h6(a){a.$v=null;__rt.dealloc(a);}\n",
                ),
                &[22],
                0,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            // 3. Hot loop-called `DropGlue`s over distinct TypeIds -> MUST NOT MERGE.
            with_summary(
                item("drop_hot_a$h7", "function drop_hot_a$h7(a){a.x=0;}\n"),
                &[31],
                0,
                ThinFlags::EMPTY,
                Some(31),
                None,
            ),
            with_summary(
                item("drop_hot_b$h8", "function drop_hot_b$h8(a){a.x=0;}\n"),
                &[32],
                0,
                ThinFlags::EMPTY,
                Some(32),
                None,
            ),
            // 4. Self-looping `DropGlue`s (`drop_in_place::<[T]>`) -> MUST NOT MERGE.
            with_summary(
                item(
                    "drop_loop_a$h9",
                    "function drop_loop_a$h9(a){for(let i=0;i<a.$l;i++)a.$b[i].x=0;}\n",
                ),
                &[41],
                0,
                ThinFlags::EMPTY,
                Some(41),
                None,
            ),
            with_summary(
                item(
                    "drop_loop_b$ha",
                    "function drop_loop_b$ha(a){for(let i=0;i<a.$l;i++)a.$b[i].x=0;}\n",
                ),
                &[42],
                0,
                ThinFlags::EMPTY,
                Some(42),
                None,
            ),
            // 5. Helpers ONLY called inside `catch` unwind pads inside a hot loop -> MERGE.
            with_summary(
                item("unwind_a$hb", "function unwind_a$hb(a){a.clean=1;}\n"),
                &[51],
                0,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("unwind_b$hc", "function unwind_b$hc(a){a.clean=1;}\n"),
                &[52],
                0,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            // 6. Cold twin (`cold_x$he`, called only from `panic_a`) must NEVER pollute hot twin
            //    (`hot_x$hd`) that shares the exact same `.val` body over a different TypeId.
            with_summary(
                item("hot_x$hd", "function hot_x$hd(a){return a.val;}\n"),
                &[61],
                10,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("cold_x$he", "function cold_x$he(a){return a.val;}\n"),
                &[62],
                10,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            // 7. Summary-less unconditional top-level `throw` -> MERGE, whereas conditional `if`
            //    `throw` (which can return `undefined` on the fast path) -> MUST NOT MERGE.
            item(
                "throw_a$hf",
                "function throw_a$hf(a){const e=a.err;throw e;}\n",
            ),
            item(
                "throw_b$h10",
                "function throw_b$h10(a){const e=a.err;throw e;}\n",
            ),
            item(
                "cond_throw_a$h11",
                "function cond_throw_a$h11(a){if(a.bad)throw a.err;}\n",
            ),
            item(
                "cond_throw_b$h12",
                "function cond_throw_b$h12(a){if(a.bad)throw a.err;}\n",
            ),
        ]);
        // Wire `panic_a` -> `cold_x` so `cold_x` is reachable only from a diverging caller.
        let panic_a = tbl.get_mut(&JsName::new("panic_a$h1".to_owned())).unwrap();
        panic_a.js = "function panic_a$h1(a){__rt.panic_fmt(cold_x$he(a));}\n".to_owned();
        panic_a.refs.insert(JsName::new("cold_x$he".to_owned()));
        let panic_b = tbl.get_mut(&JsName::new("panic_b$h2".to_owned())).unwrap();
        panic_b.js = "function panic_b$h2(a){__rt.panic_fmt(cold_x$he(a));}\n".to_owned();
        panic_b.refs.insert(JsName::new("cold_x$he".to_owned()));

        let reachable: Vec<JsName> = tbl.keys().cloned().collect();
        let speed_opts = crate::opts::Opts::for_profile(crate::opts::Profile::ReleaseSpeed);
        let summary = merge_duplicates(&mut tbl, &reachable, &BTreeSet::new(), &speed_opts, None);

        let winners: Vec<(&str, Vec<&str>)> = summary
            .records()
            .map(|rec| {
                (
                    rec.winner.as_str(),
                    rec.merged.iter().map(JsName::as_str).collect(),
                )
            })
            .collect();
        assert_eq!(
            winners,
            vec![
                ("drop_rc_a$h3", vec!["drop_rc_b$h4"]),
                ("drop_slow_a$h5", vec!["drop_slow_b$h6"]),
                ("panic_a$h1", vec!["panic_b$h2"]),
                ("throw_a$hf", vec!["throw_b$h10"]),
                ("unwind_a$hb", vec!["unwind_b$hc"]),
            ]
        );
    }

    #[test]
    fn release_speed_merges_ic_oblivious_functions_even_when_hot_and_respects_opt_out() {
        let mut entry = item(
            "entry$h0",
            "function entry$h0(a, b, n) {\n  let s = 0;\n  for (let i = 0; i < n; i++) {\n    noop_a$h1(a); noop_b$h2(b);\n    id_a$h3(a); id_b$h4(b);\n    null_a$h5(a); null_b$h6(b);\n    fwd_a$h7(a); fwd_b$h8(b);\n    rt_a$h9(a); rt_b$ha(b);\n    s += const_a$hb() + const_b$hc();\n  }\n  return s;\n}\n",
        );
        entry.linkage = Linkage::exported(JsName::new("entry$h0".to_owned()));

        let base_items = vec![
            entry,
            item("shared$hz", "function shared$hz(x){return x;}\n"),
            with_summary(
                item("noop_a$h1", "function noop_a$h1(a){}\n"),
                &[101],
                0,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("noop_b$h2", "function noop_b$h2(a){}\n"),
                &[102],
                0,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("id_a$h3", "function id_a$h3(a){return a;}\n"),
                &[201],
                201,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("id_b$h4", "function id_b$h4(a){return a;}\n"),
                &[202],
                202,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("null_a$h5", "function null_a$h5(a){return a!==null;}\n"),
                &[301],
                1,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("null_b$h6", "function null_b$h6(a){return a!==null;}\n"),
                &[302],
                1,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("fwd_a$h7", "function fwd_a$h7(a){return shared$hz(a);}\n"),
                &[401],
                401,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("fwd_b$h8", "function fwd_b$h8(a){return shared$hz(a);}\n"),
                &[402],
                402,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item(
                    "rt_a$h9",
                    "function rt_a$h9(a){return __rt.dealloc(a,16,4);}\n",
                ),
                &[501],
                0,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item(
                    "rt_b$ha",
                    "function rt_b$ha(a){return __rt.dealloc(a,16,4);}\n",
                ),
                &[502],
                0,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("const_a$hb", "function const_a$hb(){return 16;}\n"),
                &[],
                601,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item("const_b$hc", "function const_b$hc(){return 16;}\n"),
                &[],
                602,
                ThinFlags::EMPTY,
                None,
                None,
            ),
        ];

        // All 6 IC-oblivious pairs merge under `ReleaseSpeed` even inside a hot loop.
        let mut speed_tbl = table(base_items.clone());
        let speed_reach: Vec<JsName> = speed_tbl.keys().cloned().collect();
        let speed_opts = crate::opts::Opts::for_profile(crate::opts::Profile::ReleaseSpeed);
        let speed_summary = merge_duplicates(
            &mut speed_tbl,
            &speed_reach,
            &BTreeSet::new(),
            &speed_opts,
            None,
        );
        assert_eq!(speed_summary.records().count(), 6);

        // Explicit `-link-dedup` on top of `ReleaseSpeed` disables deduplication completely.
        let mut raw = speed_opts.to_raw();
        raw.optimizer_passes = raw
            .optimizer_passes
            .without(crate::opts::OptimizerPass::LinkDedup);
        let opt_out_opts = raw.validate().unwrap();
        let mut opt_out_tbl = table(base_items);
        let opt_out_reach: Vec<JsName> = opt_out_tbl.keys().cloned().collect();
        let opt_out_summary = merge_duplicates(
            &mut opt_out_tbl,
            &opt_out_reach,
            &BTreeSet::new(),
            &opt_out_opts,
            None,
        );
        assert!(!opt_out_summary.references_changed());
    }

    #[test]
    fn alpha_equivalent_and_mutual_pair_dedup_merges_soundly_and_fails_closed() {
        let mut tbl = table(vec![
            // 1. Alpha-equivalent functions differing in param names, local names, leading
            //    uninitialized `let` order, dead uninitialized `let`, labels, and `catch` binding.
            item(
                "alpha_a$h1",
                "function alpha_a$h1($p0, $p1) {\n  let $l2, $l1;\n  $L0: for (let i = 0; i < $p1; i++) {\n    try { $l1 = $p0.val + i; if ($l1 > 10) break $L0; } catch ($e0) { $l2 = $e0; }\n  }\n  return $l1;\n}\n",
            ),
            item(
                "alpha_b$h2",
                "function alpha_b$h2(x, n) {\n  let dead, acc, err;\n  outer: for (let j = 0; j < n; j++) {\n    try { acc = x.val + j; if (acc > 10) break outer; } catch (ex) { err = ex; }\n  }\n  return acc;\n}\n",
            ),
            // 2. Fail-closed negative controls:
            //    (a) distinct property access (`x.val` vs `x.other`) must NOT merge.
            item(
                "diff_prop$h3",
                "function diff_prop$h3(x, n) {\n  let acc, err;\n  outer: for (let j = 0; j < n; j++) {\n    try { acc = x.other + j; if (acc > 10) break outer; } catch (ex) { err = ex; }\n  }\n  return acc;\n}\n",
            ),
            //    (b) object shorthand `{ a }` vs `{ b }` must NOT merge (renaming changes key!).
            item("short_a$h4", "function short_a$h4(a) { return { a }; }\n"),
            item("short_b$h5", "function short_b$h5(b) { return { b }; }\n"),
            //    (c) block-local shadowing an outer global read must NOT merge.
            item(
                "outer_a$h6",
                "function outer_a$h6(c) { if (c) { let x = 1; return x; } return x; }\n",
            ),
            item(
                "outer_b$h7",
                "function outer_b$h7(c) { if (c) { let y = 1; return y; } return y; }\n",
            ),
            //    (d) `eval` must fail closed.
            item("eval_a$h8", "function eval_a$h8(a) { return eval(a); }\n"),
            item("eval_b$h9", "function eval_b$h9(b) { return eval(b); }\n"),
            // 3. Mutually-recursive 2-cycle twins (with alpha-renamed params/locals!).
            item(
                "even_a$ha",
                "function even_a$ha(n) { return n === 0 ? 1 : odd_a$hb(n - 1); }\n",
            ),
            item(
                "odd_a$hb",
                "function odd_a$hb(n) { return n === 0 ? 0 : even_a$ha(n - 1); }\n",
            ),
            item(
                "even_b$hc",
                "function even_b$hc(k) { return k === 0 ? 1 : odd_b$hd(k - 1); }\n",
            ),
            item(
                "odd_b$hd",
                "function odd_b$hd(k) { return k === 0 ? 0 : even_b$hc(k - 1); }\n",
            ),
            // 4. Caller calling all merged victims.
            item(
                "caller$h0",
                "function caller$h0(o, n) { return alpha_b$h2(o, n) + even_b$hc(n) + odd_b$hd(n) + diff_prop$h3(o, n) + short_a$h4(n).a + short_b$h5(n).b + outer_a$h6(n) + outer_b$h7(n) + eval_a$h8(n) + eval_b$h9(n); }\n",
            ),
        ]);
        let reachable: Vec<JsName> = tbl.keys().cloned().collect();
        let full_opts = crate::opts::Opts::for_profile(crate::opts::Profile::ReleaseSize);
        let summary = merge_duplicates(&mut tbl, &reachable, &BTreeSet::new(), &full_opts, None);

        let winners: Vec<(&str, Vec<&str>)> = summary
            .records()
            .map(|r| {
                (
                    r.winner.as_str(),
                    r.merged.iter().map(JsName::as_str).collect(),
                )
            })
            .collect();
        assert_eq!(
            winners,
            vec![
                ("alpha_a$h1", vec!["alpha_b$h2"]),
                ("even_a$ha", vec!["even_b$hc"]),
                ("odd_a$hb", vec!["odd_b$hd"]),
            ]
        );
        let caller_js = &tbl[&JsName::new("caller$h0".to_owned())].js;
        assert!(caller_js.contains("alpha_a$h1(o, n)"), "{caller_js}");
        assert!(caller_js.contains("even_a$ha(n)"), "{caller_js}");
        assert!(caller_js.contains("odd_a$hb(n)"), "{caller_js}");
        assert!(!caller_js.contains("alpha_b$h2"), "{caller_js}");
        assert!(!caller_js.contains("even_b$hc"), "{caller_js}");
        assert!(!caller_js.contains("odd_b$hd"), "{caller_js}");
    }

    #[test]
    fn alpha_dedup_respects_shape_safe_monomorphism_under_release_speed() {
        let mut entry = item(
            "entry$h0",
            "function entry$h0(a, b, n) { let s = 0; for (let i = 0; i < n; i++) { s += hot_a$h1(a) + hot_b$h2(b) + cold_ok_a$h3(a) + cold_ok_b$h4(b); } return s; }\n",
        );
        entry.linkage = Linkage::exported(JsName::new("entry$h0".to_owned()));

        let mut tbl = table(vec![
            entry,
            // Hot alpha-equivalent pair over DISTINCT TypeIds with property IC -> MUST NOT merge.
            with_summary(
                item(
                    "hot_a$h1",
                    "function hot_a$h1(a) { let x = a.val; return x + 1; }\n",
                ),
                &[101],
                1,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item(
                    "hot_b$h2",
                    "function hot_b$h2(p) { let q = p.val; return q + 1; }\n",
                ),
                &[102],
                1,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            // Hot alpha-equivalent pair over SAME TypeId -> MUST merge cleanly!
            with_summary(
                item(
                    "cold_ok_a$h3",
                    "function cold_ok_a$h3(a) { let x = a.val; return x + 2; }\n",
                ),
                &[201],
                1,
                ThinFlags::EMPTY,
                None,
                None,
            ),
            with_summary(
                item(
                    "cold_ok_b$h4",
                    "function cold_ok_b$h4(p) { let q = p.val; return q + 2; }\n",
                ),
                &[201],
                1,
                ThinFlags::EMPTY,
                None,
                None,
            ),
        ]);
        let reachable: Vec<JsName> = tbl.keys().cloned().collect();
        let speed_opts = crate::opts::Opts::for_profile(crate::opts::Profile::ReleaseSpeed);
        let summary = merge_duplicates(&mut tbl, &reachable, &BTreeSet::new(), &speed_opts, None);

        let winners: Vec<(&str, Vec<&str>)> = summary
            .records()
            .map(|r| {
                (
                    r.winner.as_str(),
                    r.merged.iter().map(JsName::as_str).collect(),
                )
            })
            .collect();
        assert_eq!(winners, vec![("cold_ok_a$h3", vec!["cold_ok_b$h4"])]);
    }
}
